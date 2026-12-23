"""Strict CPU FP32 Exactness Unit Test for 2-Level Differentiable Prefix-Tree (`src/prefix_tree_q.py`).

Builds a miniature hybrid 2-layer `Qwen3_5ForCausalLM` (1 GDN + 1 FullAttn) with unfrozen `dt_bias`
and verifies that `compute_prefix_tree_loss` matches running `B * K` completely independent full
`[Trunk + Stem_b + Leaf_{b,k}]` sequences through stock HF `Qwen3_5ForCausalLM`:
  - Loss difference `< 1e-5`
  - Max parameter gradient difference across ALL backbone params (GDN + FullAttn + MLP + dt_bias + embed) `< 1e-5`!
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.prefix_tree_q import PrefixTreeBatch, TreeAuxHeads, compute_prefix_tree_loss


class TestPrefixTreeExactness(unittest.TestCase):
    def test_2level_tree_exact_loss_and_grad_equivalence(self) -> None:
        torch.manual_seed(42)
        cfg = Qwen3_5TextConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=True,
        )
        m_ref = Qwen3_5ForCausalLM(cfg).float()
        m_tree = Qwen3_5ForCausalLM(cfg).float()
        m_tree.load_state_dict(m_ref.state_dict())
        m_ref.train()
        m_tree.train()

        # Construct B=2 states with DIFFERENT stem lengths (11 and 17!) and DIFFERENT K (3 and 4!)
        trunk = torch.randint(5, 250, (1, 14), dtype=torch.long)
        stems = [
            torch.randint(5, 250, (1, 11), dtype=torch.long),
            torch.randint(5, 250, (1, 17), dtype=torch.long),
        ]
        # Include right-padding (-100 labels) on leaves to verify exact pad masking!
        lf0 = torch.randint(5, 250, (3, 7), dtype=torch.long)
        lbl0 = lf0.clone()
        lbl0[1, 5:] = -100
        lbl0[2, 4:] = -100

        lf1 = torch.randint(5, 250, (4, 6), dtype=torch.long)
        lbl1 = lf1.clone()
        lbl1[0, 5:] = -100
        lbl1[3, 3:] = -100

        p0 = torch.tensor([0.55, 0.30, 0.15], dtype=torch.float32)
        p1 = torch.tensor([0.10, 0.50, 0.25, 0.15], dtype=torch.float32)

        batch = PrefixTreeBatch(
            trunk_ids=trunk,
            stem_ids=stems,
            leaf_ids=[lf0, lf1],
            leaf_labels=[lbl0, lbl1],
            leaf_target_probs=[p0, p1],
            best_leaf_idx=[0, 1],
        )

        # 1) Tree forward + backward
        m_tree.zero_grad(set_to_none=True)
        loss_tree, metrics = compute_prefix_tree_loss(
            m_tree.model, m_tree.lm_head, batch, w_kl=1.0, w_sft=0.5, student_temp=1.0
        )
        loss_tree.backward()

        # 2) Independent full-sequence reference forward + backward through stock HF Qwen3_5ForCausalLM
        m_ref.zero_grad(set_to_none=True)
        kl_refs = []
        sft_refs = []
        for b in range(2):
            P0 = trunk.shape[1]
            Lb = stems[b].shape[1]
            kb, sb = batch.leaf_ids[b].shape
            logps = []
            mean_nlls = []
            for k in range(kb):
                full_ids = torch.cat([trunk, stems[b], batch.leaf_ids[b][k : k + 1]], dim=1)
                logits = m_ref(input_ids=full_ids, use_cache=False).logits[0]  # [P0+Lb+sb, V]
                # Positions predicting leaf tokens: P0+Lb-1 .. P0+Lb+sb-2
                leaf_logits = logits[P0 + Lb - 1 : P0 + Lb + sb - 1]
                lbl = batch.leaf_labels[b][k]
                valid = lbl != -100
                nll = F.cross_entropy(leaf_logits[valid], lbl[valid], reduction="none")
                logps.append(-nll.sum())
                mean_nlls.append(nll.mean())
            logp_k = torch.stack(logps, dim=0)
            pt = batch.leaf_target_probs[b]
            log_q = F.log_softmax(logp_k, dim=0)
            kl_refs.append((pt * (pt.log() - log_q)).sum())
            sft_refs.append(mean_nlls[batch.best_leaf_idx[b]])

        loss_ref = torch.stack(kl_refs).mean() + 0.5 * torch.stack(sft_refs).mean()
        loss_ref.backward()

        loss_diff = abs(float(loss_tree.item()) - float(loss_ref.item()))
        max_grad_diff = 0.0
        worst_name = ""
        for (n1, p1_param), (_, p2_param) in zip(m_tree.named_parameters(), m_ref.named_parameters()):
            if p1_param.grad is None and p2_param.grad is None:
                continue
            assert p1_param.grad is not None and p2_param.grad is not None, f"Missing grad on {n1}"
            d = float((p1_param.grad - p2_param.grad).abs().max().item())
            if d > max_grad_diff:
                max_grad_diff = d
                worst_name = n1

        print(f"[test_prefix_tree_q] loss_diff={loss_diff:.2e} | max_grad_diff={max_grad_diff:.2e} (worst={worst_name}) | metrics={metrics}")
        self.assertLess(loss_diff, 1e-5)
        self.assertLess(max_grad_diff, 1e-5)

        # 3) Also smoke-test auxiliary HL-Gauss Value + Physics heads!
        aux = TreeAuxHeads(64).float()
        batch.state_values = torch.tensor([3.2, -0.5])
        batch.state_value_mask = torch.tensor([True, True])
        batch.leaf_log_scores = [torch.tensor([3.1, 2.5, 1.8]), torch.tensor([0.0, 0.0, 0.0, 0.0])]
        batch.leaf_score_masks = [torch.tensor([True, True, True]), torch.tensor([False, False, False, False])]
        batch.leaf_clears = [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 0.0, 0.0])]
        m_tree.zero_grad(set_to_none=True)
        loss_aux, m_aux = compute_prefix_tree_loss(m_tree.model, m_tree.lm_head, batch, aux_heads=aux)
        loss_aux.backward()
        self.assertIn("loss_val", m_aux)
        self.assertIn("loss_phys_score", m_aux)
        self.assertIn("loss_phys_clear", m_aux)
        print(f"[test_prefix_tree_q] aux_metrics={m_aux}")


if __name__ == "__main__":
    unittest.main()
