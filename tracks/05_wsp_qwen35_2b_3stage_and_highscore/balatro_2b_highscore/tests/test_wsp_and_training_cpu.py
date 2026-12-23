"""Fast (<5s) deterministic CPU unit tests for WSP, LoRA-Null, local SFT/CF-DPO, and KnOTS-TIES.

Verifies:
  1. `py_compile` clean compilation of all 4 scripts.
  2. `BaseWeightStore` zero-drift FP32->BF16 management, compact `.pt` I/O, and forbidden-param guardrails.
  3. `AlphaEdit` Dual/Primal equivalence, rank-k null-space orthogonality, `Steer2Edit` rank-1 fold,
     depth-separated Shop/Blind routing, `Dormant-SwiGLU` surgical rule compiler (`0` extra params),
     and matched-norm null-space random controls.
  4. `LoRA-Null` orthogonality (via `U_m`, `K0`, `cov_0`; `svd_w` & `random_orth`; rank-limited edge case)
     and end-to-end PEFT `lora_A` freezing + zero forgetting even AFTER SGD updates on `lora_B`.
  5. `KnOTS-TIES` exact reconstruction (dense SVD vs fast low-rank QR-SVD `<1e-5`), anchor-relative
     zero-cross-term superiority over naive A/B averaging, depth-disjoint direct sum, SLERP,
     SVD denoising, and PEFT LoRA export + live `PeftModel.from_pretrained` forward-pass equivalence.
  6. Completion-only `lm_head` loss & gradient equivalence to full-sequence `lm_head` loss (`<1e-5`),
     global-mean per-example sample weighting, length-bucketed batching, and `dt_bias` ablation gating.
  7. Counterfactual DPO reference logp precomputation, loss math, and strict `pref_acc >= 0.72`
     early-stopping guardrail.
"""

from __future__ import annotations

import math
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

PROJ_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJ_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import knots_ties_soup as kts
import train_cfdpo_local as cfdpo
import train_lora_local as tll
import wsp_toolkit as wsp


# ---------------------------------------------------------------------------
# Lightweight Toy Qwen3.5 Hybrid Model (CPU-Only, Instant Forward/Backward)
# ---------------------------------------------------------------------------
class ToyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyGQA(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model // 2, bias=False)
        self.v_proj = nn.Linear(d_model, d_model // 2, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x))


class ToyGDN(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(d_model, d_model * 2, bias=False)
        self.in_proj_z = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        # Forbidden recurrence parameters (mirroring Qwen3.5 GDN)
        self.in_proj_a = nn.Linear(d_model, 4, bias=False)
        self.in_proj_b = nn.Linear(d_model, 4, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=2, groups=d_model, bias=False)
        self.A_log = nn.Parameter(torch.zeros(4))
        self.dt_bias = nn.Parameter(torch.zeros(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.in_proj_qkv(x)[..., : x.shape[-1]]
        z = torch.sigmoid(self.in_proj_z(x))
        return self.out_proj(qkv * z)


class ToyLayer(nn.Module):
    def __init__(self, layer_idx: int, d_model: int, d_mlp: int, is_gqa: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_gqa = is_gqa
        if is_gqa:
            self.self_attn = ToyGQA(d_model)
        else:
            self.linear_attn = ToyGDN(d_model)
        self.mlp = ToyMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(x) if self.is_gqa else self.linear_attn(x)
        x = x + 0.1 * attn_out
        x = x + 0.1 * self.mlp(x)
        return x


class ToyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, d_mlp: int = 64, n_layers: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [ToyLayer(i, d_model, d_mlp, is_gqa=(i % 2 == 1)) for i in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        h = self.embed_tokens(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        for blk in self.layers:
            h = blk(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, d_mlp: int = 64, n_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            tie_word_embeddings=True,
            model_type="qwen3_5",
        )
        self.model = ToyBackbone(vocab_size=vocab_size, d_model=d_model, d_mlp=d_mlp, n_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        **_kwargs: Any,
    ) -> Any:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        logits = self.lm_head(out.last_hidden_state)
        return SimpleNamespace(logits=logits, last_hidden_state=out.last_hidden_state)

    def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}


class TestWSPAndTrainingCPU(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    # 1. Syntax & Compilation Check
    def test_py_compile_all_four_scripts(self) -> None:
        scripts = [
            SRC_DIR / "wsp_toolkit.py",
            SRC_DIR / "train_lora_local.py",
            SRC_DIR / "train_cfdpo_local.py",
            SRC_DIR / "knots_ties_soup.py",
        ]
        for script in scripts:
            self.assertTrue(script.exists(), f"Missing script: {script}")
            py_compile.compile(str(script), doraise=True)

    # 2. BaseWeightStore & Guardrails
    def test_base_weight_store_zero_drift_and_guardrails(self) -> None:
        model = ToyCausalLM(vocab_size=64, d_model=32, d_mlp=64, n_layers=4).to(dtype=torch.bfloat16)
        store = wsp.BaseWeightStore(model, layers=[0, 1, 2, 3], include_gqa_in=True)

        # Forbidden params MUST always raise ValueError
        forbidden_names = [
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.dt_bias",
            "lm_head.weight",
            "model.embed_tokens.weight",
        ]
        for bad in forbidden_names:
            with self.assertRaises(ValueError):
                wsp.assert_allowed_wsp_param(bad)
            with self.assertRaises(ValueError):
                store.apply_deltas(model, {bad: torch.zeros(1)})

        # Repeated tiny BF16-sub-ULP additions accumulate cleanly in FP32 with zero drift
        pname = "model.layers.2.mlp.gate_proj.weight"
        orig_bf16 = model.model.layers[2].mlp.gate_proj.weight.detach().clone()
        tiny_step = torch.full((64, 32), 1e-4, dtype=torch.float32)
        for _ in range(20):
            store.add_deltas_on_top(model, {pname: tiny_step}, scale=1.0)
        extracted = store.extract_current_deltas(model, exact_fp32=True)
        expected = tiny_step * 20.0
        self.assertLess(float((extracted[pname] - expected).abs().max().item()), 1e-6)

        # Compact .pt round-trip
        with tempfile.TemporaryDirectory() as td:
            pt_path = Path(td) / "delta.pt"
            wsp.save_deltas_compact(extracted, pt_path, metadata={"tag": "unit"}, dtype=torch.float32)
            loaded, meta = wsp.load_deltas_compact(pt_path)
            self.assertEqual(meta["tag"], "unit")
            self.assertLess(float((loaded[pname] - expected).abs().max().item()), 1e-6)

        # Exact bit-for-bit restoration
        store.restore(model)
        self.assertTrue(torch.equal(model.model.layers[2].mlp.gate_proj.weight.detach(), orig_bf16))

    # 3. AlphaEdit Dual/Primal, Rank-k Null-Space, Steer2Edit, Depth-Separated Routing
    def test_alphaedit_steer2edit_and_depth_routing(self) -> None:
        d_in, d_out, m = 48, 32, 16
        Q_full, _ = torch.linalg.qr(torch.randn(d_in, m), mode="reduced")
        U_m = Q_full  # [48, 16] orthonormal

        # Dual (N <= d_in) vs Primal (N > d_in)
        K_small = torch.randn(d_in, 24)
        R_small = torch.randn(d_out, 24)
        dW_dual = wsp.alphaedit_closed_form_write(K_small, R_small, U_m=U_m, lam_ratio=0.1)
        leak_dual = wsp.verify_nullspace_orthogonality(dW_dual, U_m)
        self.assertLess(leak_dual["rel_leak"], 1e-5)

        K_big = torch.randn(d_in, 80)
        R_big = torch.randn(d_out, 80)
        dW_primal = wsp.alphaedit_closed_form_write(K_big, R_big, U_m=U_m, lam_ratio=0.1)
        leak_primal = wsp.verify_nullspace_orthogonality(dW_primal, U_m)
        self.assertLess(leak_primal["rel_leak"], 1e-5)

        # Verify Dual and Primal solve the exact same objective on N == d_in
        K_eq = torch.randn(d_in, d_in)
        R_eq = torch.randn(d_out, d_in)
        dW_d_eq = wsp.alphaedit_closed_form_write(K_eq, R_eq, U_m=U_m, lam_ratio=0.2)
        # Recompute explicit primal formula directly
        Kt = K_eq - U_m @ (U_m.T @ K_eq)
        C = Kt @ Kt.T
        lam = 0.2 * float((C.trace() / d_in).item())
        C.diagonal().add_(lam)
        dW_p_ref = (torch.linalg.solve(C, Kt @ R_eq.T)).T
        self.assertLess(float((dW_d_eq - dW_p_ref).abs().max().item()), 1e-4)

        # Rank-k null-space update preserves rank <= k AND dW_k U_m == 0
        dW_rk = wsp.compute_rank_k_nullspace_update(K_small, R_small, U_m=U_m, rank_k=4, lam_ratio=0.2)
        svs = torch.linalg.svdvals(dW_rk)
        self.assertLess(float(svs[4].item()), 1e-5 * float(svs[0].item()))
        self.assertLess(wsp.verify_nullspace_orthogonality(dW_rk, U_m)["rel_leak"], 1e-5)

        # Steer2Edit rank-1 fold
        k_steer = torch.randn(d_in)
        v_steer = torch.randn(d_out)
        dW_s2e = wsp.steer2edit_rank1_fold(k_steer, v_steer, U_m=U_m, scale=1.5)
        self.assertLess(wsp.verify_nullspace_orthogonality(dW_s2e, U_m)["rel_leak"], 1e-5)
        svs_s2e = torch.linalg.svdvals(dW_s2e)
        self.assertLess(float(svs_s2e[1].item()), 1e-5 * float(svs_s2e[0].item()))
        k_tilde = k_steer - U_m @ (U_m.T @ k_steer)
        self.assertLess(float((dW_s2e @ k_tilde - 1.5 * v_steer).norm().item()), 1e-4)

        # Depth-separated routing accepts L10 gate_proj + L10 in_proj_z + L20 down_proj and rejects out_proj
        shop_K = {
            "model.layers.10.mlp.gate_proj.weight": K_small,
            "model.layers.10.linear_attn.in_proj_z.weight": K_small,
        }
        shop_R = {
            "model.layers.10.mlp.gate_proj.weight": R_small,
            "model.layers.10.linear_attn.in_proj_z.weight": R_small,
        }
        blind_K = {"model.layers.20.mlp.down_proj.weight": K_small}
        blind_R = {"model.layers.20.mlp.down_proj.weight": R_small}
        deltas, ranks = wsp.compute_depth_separated_wsp_deltas(
            shop_K=shop_K, shop_R=shop_R, blind_K=blind_K, blind_R=blind_R, shop_rank_k=3
        )
        self.assertEqual(len(deltas), 3)
        self.assertEqual(ranks["model.layers.10.mlp.gate_proj.weight"], 3)
        self.assertIsNone(ranks["model.layers.20.mlp.down_proj.weight"])

        with self.assertRaises(ValueError):
            wsp.compute_depth_separated_wsp_deltas(
                shop_K={"model.layers.10.linear_attn.out_proj.weight": K_small},
                shop_R={"model.layers.10.linear_attn.out_proj.weight": R_small},
            )

    # 4. Dormant-SwiGLU & Matched-Norm Random Control
    def test_dormant_swiglu_and_matched_norm_random_control(self) -> None:
        d_model, d_mlp = 32, 64
        # Create cleanly separated trigger vs non-trigger activations with shared positive bias direction
        base_dir = F.normalize(torch.ones(d_model), dim=0)
        sig_dir = F.normalize(torch.cat([torch.ones(16), -torch.ones(16)]), dim=0)
        X_pos = base_dir.unsqueeze(1) * 2.0 + sig_dir.unsqueeze(1) * 1.5 + 0.15 * torch.randn(d_model, 40)
        X_neg = base_dir.unsqueeze(1) * 2.0 - sig_dir.unsqueeze(1) * 1.5 + 0.15 * torch.randn(d_model, 40)
        payload = F.normalize(torch.randn(d_model), dim=0) * 2.0

        Wg = 0.01 * torch.randn(d_mlp, d_model)
        Wu = 0.01 * torch.randn(d_mlp, d_model)
        Wd = 0.01 * torch.randn(d_model, d_mlp)
        neurons = [5, 17, 42]

        deltas, diag = wsp.compile_surgical_rule_patch(
            layer_idx=20,
            X_pos=X_pos,
            X_neg=X_neg,
            payload_vec=payload,
            neuron_indices=neurons,
            W_gate_base=Wg,
            W_up_base=Wu,
            W_down_base=Wd,
            rule_name="no_sell_baron",
        )
        self.assertEqual(diag["extra_params"], 0)
        self.assertGreater(diag["mean_fire_pos"], 1.0)
        self.assertLess(abs(diag["mean_fire_neg"]), 0.25)

        # Verify strict sparsity: ONLY `neurons` touched
        dWg = deltas["model.layers.20.mlp.gate_proj.weight"]
        dWd = deltas["model.layers.20.mlp.down_proj.weight"]
        active_rows = (dWg.abs().sum(dim=1) > 0).nonzero(as_tuple=True)[0].tolist()
        active_cols = (dWd.abs().sum(dim=0) > 0).nonzero(as_tuple=True)[0].tolist()
        self.assertEqual(active_rows, neurons)
        self.assertEqual(active_cols, neurons)

        # Matched-norm random control preserves exact Frobenius norm & sparse mask
        rand_sparse = wsp.make_matched_norm_random_control(deltas, preserve_sparsity=True, seed=99)
        for k, dW in deltas.items():
            self.assertAlmostEqual(float(rand_sparse[k].norm().item()), float(dW.norm().item()), places=5)
        rand_rows = (rand_sparse["model.layers.20.mlp.gate_proj.weight"].abs().sum(dim=1) > 0).nonzero(as_tuple=True)[0].tolist()
        self.assertEqual(rand_rows, neurons)

        # Matched-norm random control on dense null-space + rank-k delta
        U_m, _ = torch.linalg.qr(torch.randn(d_model, 10), mode="reduced")
        dW_dense = wsp.compute_rank_k_nullspace_update(
            torch.randn(d_model, 12), torch.randn(d_mlp, 12), U_m=U_m, rank_k=3
        )
        pname = "model.layers.12.mlp.gate_proj.weight"
        rand_dense = wsp.make_matched_norm_random_control(
            {pname: dW_dense},
            nullspace_bases={pname: U_m},
            ranks_by_param={pname: 3},
            preserve_sparsity=False,
            seed=77,
        )
        self.assertAlmostEqual(float(rand_dense[pname].norm().item()), float(dW_dense.norm().item()), places=5)
        self.assertLess(wsp.verify_nullspace_orthogonality(rand_dense[pname], U_m)["rel_leak"], 1e-5)
        svs_r = torch.linalg.svdvals(rand_dense[pname])
        self.assertLess(float(svs_r[3].item()), 1e-5 * float(svs_r[0].item()))

    # 5. LoRA-Null Orthogonality & End-to-End Zero Forgetting Under SGD
    def test_lora_null_orthogonality_and_peft_freeze(self) -> None:
        d_out, d_in, m, r = 64, 48, 20, 8
        W_base = torch.randn(d_out, d_in)
        K0 = torch.randn(d_in, m)  # rank-m preserved activations
        cov_0 = K0 @ K0.T
        U_m, _, _ = torch.linalg.svd(K0, full_matrices=False)

        # Test U_m, K0, and cov_0 inputs + both svd_w and random_orth modes
        for mode in ("svd_w", "random_orth"):
            A1, st1 = wsp.compute_lora_null_factor(W_base, r=r, U_m=U_m, mode=mode)
            A2, st2 = wsp.compute_lora_null_factor(W_base, r=r, K0=K0, tau=1.0, mode=mode)
            A3, st3 = wsp.compute_lora_null_factor(W_base, r=r, cov_0=cov_0, tau=1.0, mode=mode)
            for A_mat, st in ((A1, st1), (A2, st2), (A3, st3)):
                self.assertEqual(tuple(A_mat.shape), (r, d_in))
                self.assertEqual(st["r_effective"], r)
                self.assertLess(float((A_mat @ U_m).norm().item()), 1e-5)
                self.assertLess(float((A_mat @ K0).norm().item()), 1e-4)
                # ANY arbitrary trained B preserves exact zero forgetting!
                B_rand = torch.randn(d_out, r)
                self.assertLess(float(((B_rand @ A_mat) @ U_m).norm().item()), 1e-4)

        # Edge case: null_dim (d_in - m = 4) < r (8) must STILL keep ||A U_m|| == 0!
        U_tight, _ = torch.linalg.qr(torch.randn(d_in, d_in - 4), mode="reduced")
        A_tight, st_tight = wsp.compute_lora_null_factor(W_base, r=8, U_m=U_tight, mode="svd_w")
        self.assertEqual(st_tight["r_effective"], 4)
        self.assertLess(float((A_tight @ U_tight).norm().item()), 1e-5)

        # End-to-end PEFT test: apply_lora_null_init -> freeze A -> train B -> verify zero leakage!
        toy = ToyCausalLM(vocab_size=64, d_model=32, d_mlp=64, n_layers=4)
        lora_cfg = LoraConfig(
            r=6,
            lora_alpha=12,
            target_modules=["gate_proj", "up_proj", "down_proj", "in_proj_z"],
            layers_to_transform=[0, 2],
            layers_pattern="layers",
        )
        pm = get_peft_model(toy, lora_cfg)
        ns_bases: dict[str, torch.Tensor] = {}
        for l in (0, 2):
            for mod_sub, dim_in in (
                ("mlp.gate_proj", 32),
                ("mlp.up_proj", 32),
                ("mlp.down_proj", 64),
                ("linear_attn.in_proj_z", 32),
            ):
                Q, _ = torch.linalg.qr(torch.randn(dim_in, 12), mode="reduced")
                ns_bases[f"model.layers.{l}.{mod_sub}.weight"] = Q

        rep = wsp.apply_lora_null_init(pm, ns_bases, mode="svd_w", freeze_a=True)
        self.assertEqual(rep["n_initialized"], 8)
        self.assertEqual(rep["n_frozen_a"], 8)
        self.assertLess(rep["max_rel_orth_err"], 1e-5)
        self.assertGreater(rep["trainable_param_reduction_pct"], 30.0)

        for n, p in pm.named_parameters():
            if "lora_A" in n:
                self.assertFalse(p.requires_grad, f"{n} must be frozen under LoRA-Null")
            if "lora_B" in n:
                self.assertTrue(p.requires_grad, f"{n} must remain trainable under LoRA-Null")
                self.assertEqual(float(p.abs().max().item()), 0.0)

        # Run 2 real SGD steps updating lora_B and confirm delta stays strictly orthogonal to U_m!
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-2)
        inp = torch.randint(0, 64, (2, 10))
        lbl = inp.clone()
        lbl[:, :5] = -100
        for _ in range(2):
            opt.zero_grad()
            loss, _ = tll.compute_completion_only_lm_loss(pm.base_model.model.model, pm.base_model.model.lm_head, inp, None, lbl)
            loss.backward()
            opt.step()

        for mod_name, mod in pm.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
                canon = wsp.canonicalize_param_name(mod_name + ".weight")
                dW = 2.0 * (mod.lora_B["default"].weight.detach() @ mod.lora_A["default"].weight.detach())
                self.assertGreater(float(dW.norm().item()), 1e-4)
                self.assertLess(wsp.verify_nullspace_orthogonality(dW, ns_bases[canon])["rel_leak"], 1e-5)

    # 6. KnOTS-TIES Exact Reconstruction, Fast QR-SVD Equivalence, Direct Sum & PEFT Roundtrip
    def test_knots_ties_direct_sum_and_peft_export(self) -> None:
        m, n, r = 48, 32, 6
        B1, A1 = torch.randn(m, r), torch.randn(r, n)
        B2, A2 = torch.randn(m, r), torch.randn(r, n)
        dW1 = B1 @ A1
        dW2 = B2 @ A2

        # Exact single-delta and identical-delta reconstruction (<1e-5)
        rec_single = kts.knots_ties_matrix([dW1], weights=[1.0], density=1.0)
        self.assertLess(float((rec_single - dW1).norm().item()), 1e-4)

        rec_ident = kts.knots_ties_matrix([dW1, dW1.clone()], weights=[1.0, 1.0], density=1.0)
        self.assertLess(float((rec_ident - dW1).norm().item()), 1e-4)

        # Fast low-rank QR-SVD KnOTS-TIES MUST match dense SVD KnOTS-TIES to <1e-5!
        out_dense = kts.knots_ties_matrix([dW1, dW2], weights=[0.7, 1.3], density=0.6, seed=123)
        out_qr = kts.knots_ties_from_factors([(B1, A1), (B2, A2)], weights=[0.7, 1.3], density=0.6, seed=123)
        rel_diff = float((out_dense - out_qr).norm().item() / max(1e-8, float(out_dense.norm().item())))
        self.assertLess(rel_diff, 1e-5)

        # Verify naive separate A/B averaging injects huge cross-terms while exact delta avg does not
        true_avg = 0.5 * (dW1 + dW2)
        naive_ab = (0.5 * (B1 + B2)) @ (0.5 * (A1 + A2))
        self.assertGreater(float((naive_ab - true_avg).norm().item()), 1.0)
        ta_exact, _ = kts.task_arithmetic_deltas([{"model.layers.0.mlp.gate_proj.weight": dW1}, {"model.layers.0.mlp.gate_proj.weight": dW2}], weights=[0.5, 0.5])
        self.assertLess(float((ta_exact["model.layers.0.mlp.gate_proj.weight"] - true_avg).norm().item()), 1e-5)

        # Anchor-relative KnOTS-TIES preserves anchor exactly when relative deltas are 0
        anc = {"model.layers.1.mlp.down_proj.weight": torch.randn(32, 64)}
        kt_anc, _ = kts.merge_knots_ties_deltas([anc, anc], anchor=anc, density=0.6)
        self.assertLess(float((kt_anc["model.layers.1.mlp.down_proj.weight"] - anc["model.layers.1.mlp.down_proj.weight"]).abs().max().item()), 1e-5)

        # Depth-disjoint direct sum vs collision detection + hybrid resolution
        k_shop = "model.layers.0.mlp.gate_proj.weight"
        k_exec = "model.layers.3.mlp.down_proj.weight"
        d_shop = {k_shop: torch.randn(64, 32)}
        d_exec = {k_exec: torch.randn(32, 64)}
        ds_out, ds_st = kts.merge_disjoint_direct_sum([d_shop, d_exec], weights=[0.8, 1.2], strict_disjoint=True)
        self.assertEqual(ds_st["num_overlap_keys"], 0)
        self.assertLess(float((ds_out[k_shop] - 0.8 * d_shop[k_shop]).abs().max().item()), 1e-5)
        self.assertLess(float((ds_out[k_exec] - 1.2 * d_exec[k_exec]).abs().max().item()), 1e-5)

        with self.assertRaises(ValueError):
            kts.merge_disjoint_direct_sum([d_shop, {k_shop: torch.randn(64, 32)}], strict_disjoint=True)

        hyb_out, hyb_st = kts.merge_disjoint_direct_sum(
            [d_shop, {k_shop: torch.randn(64, 32), k_exec: d_exec[k_exec]}],
            strict_disjoint=False,
            overlap_method="knots_ties",
        )
        self.assertEqual(hyb_st["num_overlap_keys"], 1)
        self.assertEqual(hyb_st["num_disjoint_keys"], 1)
        self.assertIn(k_shop, hyb_out)

        # SLERP boundary invariants
        s0, _ = kts.slerp_deltas(d_shop, {k_shop: torch.randn(64, 32)}, t=0.0)
        self.assertLess(float((s0[k_shop] - d_shop[k_shop]).abs().max().item()), 1e-5)

        # Exact SVD factorization + PEFT LoRA export + live PeftModel.from_pretrained forward equivalence!
        toy = ToyCausalLM(vocab_size=64, d_model=32, d_mlp=64, n_layers=4)
        # Construct exact rank-4 deltas on disjoint layers (L0 gate_proj & L3 down_proj)
        rank4_deltas = {
            "model.layers.0.mlp.gate_proj.weight": torch.randn(64, 4) @ torch.randn(4, 32) * 0.05,
            "model.layers.3.mlp.down_proj.weight": torch.randn(32, 4) @ torch.randn(4, 64) * 0.05,
        }
        A_f, B_f, f_st = kts.factorize_delta_to_lora(rank4_deltas[k_shop], r=4, lora_alpha=8)
        self.assertLess(f_st["rel_recon_err"], 1e-5)
        self.assertLess(float((2.0 * (B_f @ A_f) - rank4_deltas[k_shop]).norm().item()), 1e-5)

        with tempfile.TemporaryDirectory() as td:
            peft_dir = Path(td) / "exported_lora"
            rep = kts.export_deltas_to_peft_lora(rank4_deltas, peft_dir, r=4, lora_alpha=8, dtype=torch.float32)
            self.assertEqual(rep["num_modules"], 2)
            self.assertLess(rep["max_rel_recon_err"], 1e-5)

            # Compare out-of-place merged forward vs PeftModel.from_pretrained forward
            x_test = torch.randint(0, 64, (2, 12))
            store = wsp.BaseWeightStore(toy, layers=[0, 1, 2, 3])
            store.apply_deltas(toy, rank4_deltas, restore_first=True)
            with torch.no_grad():
                logits_merged = toy(x_test).logits.clone()
            store.restore(toy)

            peft_loaded = PeftModel.from_pretrained(toy, str(peft_dir))
            peft_loaded.eval()
            with torch.no_grad():
                logits_peft = peft_loaded(x_test).logits
            self.assertLess(float((logits_merged - logits_peft).abs().max().item()), 1e-4)

    # 7. Completion-Only lm_head Loss & Gradient Equivalence (<1e-5) + Weighting + Bucketing
    def test_completion_only_lm_loss_equivalence_and_weighting(self) -> None:
        vocab, d_model, d_mlp = 128, 32, 64
        m1 = ToyCausalLM(vocab_size=vocab, d_model=d_model, d_mlp=d_mlp, n_layers=2)
        m2 = ToyCausalLM(vocab_size=vocab, d_model=d_model, d_mlp=d_mlp, n_layers=2)
        m2.load_state_dict(m1.state_dict())

        # Batch of 3 variable-length examples with right padding & prompt masks (-100)
        B, T = 3, 24
        input_ids = torch.randint(1, vocab, (B, T))
        attention_mask = torch.ones((B, T), dtype=torch.long)
        labels = torch.full((B, T), -100, dtype=torch.long)
        # Example 0: prompt 0..9, comp 10..23
        labels[0, 10:24] = input_ids[0, 10:24]
        # Example 1: prompt 0..7, comp 8..17, pad 18..23
        labels[1, 8:18] = input_ids[1, 8:18]
        attention_mask[1, 18:] = 0
        # Example 2: prompt 0..14, comp 15..20, pad 21..23
        labels[2, 15:21] = input_ids[2, 15:21]
        attention_mask[2, 21:] = 0

        # Path 1: Mandatory completion-only lm_head slicing
        loss_comp, n_valid = tll.compute_completion_only_lm_loss(
            m1.model, m1.lm_head, input_ids, attention_mask, labels
        )
        loss_comp.backward()

        # Path 2: Full-sequence lm_head logits + F.cross_entropy(ignore_index=-100)
        full_logits = m2(input_ids=input_ids, attention_mask=attention_mask).logits.float()
        loss_full = F.cross_entropy(
            full_logits[:, :-1, :].reshape(-1, vocab),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        loss_full.backward()

        self.assertEqual(n_valid, int((labels[:, 1:] != -100).sum().item()))
        self.assertLess(abs(float(loss_comp.item()) - float(loss_full.item())), 1e-5)

        # Verify exact parameter gradient equivalence (<1e-5) across ALL parameters!
        for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            if p1.grad is None and p2.grad is None:
                continue
            self.assertIsNotNone(p1.grad, f"Missing grad on {n1}")
            self.assertIsNotNone(p2.grad, f"Missing ref grad on {n1}")
            max_gdiff = float((p1.grad - p2.grad).abs().max().item())
            self.assertLess(max_gdiff, 1e-5, f"Grad mismatch on {n1}: {max_gdiff}")

        # Verify per-example sample weighting matches manual weighted token CE exactly
        sw = torch.tensor([0.5, 1.0, 4.5], dtype=torch.float32)
        m1.zero_grad()
        loss_w, _ = tll.compute_completion_only_lm_loss(
            m1.model, m1.lm_head, input_ids, attention_mask, labels, sample_weights=sw, weight_norm="global_mean"
        )
        with torch.no_grad():
            per_tok = F.cross_entropy(
                full_logits[:, :-1, :].reshape(-1, vocab),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(B, T - 1)
            vm = labels[:, 1:] != -100
            expected_w_loss = (per_tok[vm] * sw.unsqueeze(1).expand(B, T - 1)[vm]).mean()
        self.assertLess(abs(float(loss_w.item()) - float(expected_w_loss.item())), 1e-5)

        # Length-bucketed mini-batching covers all indices exactly once (4 short + 6 long -> even clusters)
        lengths = [120, 640, 140, 590, 130, 610, 115, 625, 605, 600]
        batches = tll.build_length_bucketed_batches(lengths, batch_size=2, mega_mult=5, seed=42)
        flat = sorted(idx for b in batches for idx in b)
        self.assertEqual(flat, list(range(len(lengths))))
        # Every length-bucketed pair should group short-with-short and long-with-long!
        for b in batches:
            if len(b) == 2:
                self.assertLess(abs(lengths[b[0]] - lengths[b[1]]), 50)

        # dt_bias ablation unfreezing + 0.5x GDN LR param groups
        for p in m1.parameters():
            p.requires_grad_(False)
        unfrozen = tll.apply_unfreeze_dt_bias(m1, layers=[0])
        self.assertEqual(len(unfrozen), 1)
        tll.assert_no_forbidden_trainable_params(m1, allow_dt_bias=True)
        with self.assertRaises(ValueError):
            tll.assert_no_forbidden_trainable_params(m1, allow_dt_bias=False)
        pgs = tll.build_param_groups(m1, base_lr=1e-4, gdn_lr_mult=0.5)
        self.assertEqual(len(pgs), 1)
        self.assertAlmostEqual(pgs[0]["lr"], 5e-5, places=10)
        self.assertEqual(pgs[0]["weight_decay"], 0.0)

    # 8. Counterfactual DPO Reference Cache, Loss Math & pref_acc >= 0.72 Guardrail
    def test_cfdpo_loss_and_pref_acc_early_stopping(self) -> None:
        toy = ToyCausalLM(vocab_size=64, d_model=32, d_mlp=64, n_layers=2)
        pairs = [
            cfdpo.TokenizedPrefPair(
                prompt_ids=[1, 2, 3, 4, 5, 6],
                chosen_ids=[10, 11, 12, 13],
                rejected_ids=[20, 21, 22],
                weight=2.0,
            ),
            cfdpo.TokenizedPrefPair(
                prompt_ids=[2, 3, 4, 5, 6, 7],
                chosen_ids=[14, 15, 16],
                rejected_ids=[24, 25, 26, 27],
                weight=1.0,
            ),
        ]
        wall = cfdpo.precompute_reference_logps(toy, pairs, device="cpu", margin_mode="avg_scaled")
        self.assertGreaterEqual(wall, 0.0)
        self.assertLess(pairs[0].ref_chosen_logp, 0.0)
        self.assertLess(pairs[0].ref_rejected_logp, 0.0)

        # At initialization (pol == ref), margin == 0 and dpo_loss == log(2)
        pol_c, ce_c, _ = cfdpo.compute_sequence_logp(
            toy.model, toy.lm_head, pairs[0].prompt_ids, pairs[0].chosen_ids, device="cpu"
        )
        pol_r, _, _ = cfdpo.compute_sequence_logp(
            toy.model, toy.lm_head, pairs[0].prompt_ids, pairs[0].rejected_ids, device="cpu"
        )
        tot_l, dpo_l, margin = cfdpo.compute_cfdpo_pair_loss(
            pol_c, pol_r, pairs[0].ref_chosen_logp, pairs[0].ref_rejected_logp, ce_c,
            beta=0.20, sft_weight=0.35, pair_weight=2.0, margin_scale=40.0,
        )
        self.assertLess(abs(float(margin.item())), 1e-5)
        self.assertLess(abs(float(dpo_l.item()) - math.log(2.0)), 1e-5)
        self.assertLess(abs(float(tot_l.item()) - 2.0 * (math.log(2.0) + 0.35 * float(ce_c.item()))), 1e-5)

        # Positive shift in chosen logp reduces DPO loss monotonically
        _, dpo_better, m_better = cfdpo.compute_cfdpo_pair_loss(
            pol_c + 0.05, pol_r, pairs[0].ref_chosen_logp, pairs[0].ref_rejected_logp, ce_c,
            beta=0.20, sft_weight=0.35, pair_weight=1.0, margin_scale=40.0,
        )
        self.assertGreater(float(m_better.item()), 0.0)
        self.assertLess(float(dpo_better.item()), float(dpo_l.item()))

        # Strict pref_acc >= 0.72 early-stopping guardrail
        stopper = cfdpo.PrefAccEarlyStopper(max_pref_acc=0.72, min_steps=2, min_pairs=8, window_size=8)
        # 5 positive margins at step 1 -> NOT stopped yet (both min_steps and min_pairs protect it)
        for _ in range(5):
            stopper.record(0.5)
        stop1, acc1 = stopper.should_stop(opt_step=1)
        self.assertFalse(stop1)
        self.assertAlmostEqual(acc1, 1.0)

        # Add 3 negative margins -> window [1,1,1,1,1,0,0,0] = 5/8 = 0.625 < 0.72 at step 2 -> NOT stopped
        for _ in range(3):
            stopper.record(-0.2)
        stop2, acc2 = stopper.should_stop(opt_step=2)
        self.assertFalse(stop2)
        self.assertAlmostEqual(acc2, 0.625)

        # Push 6 more positives so the 3 negatives slide out -> window hits 7/8 = 0.875 >= 0.72 -> STOP!
        for _ in range(6):
            stopper.record(0.4)
        stop3, acc3 = stopper.should_stop(opt_step=3)
        self.assertTrue(stop3)
        self.assertGreaterEqual(acc3, 0.72)


if __name__ == "__main__":
    unittest.main(verbosity=2)
