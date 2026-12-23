"""Fast (<5s), single-threaded, 100% CPU deterministic unit tests for grad-ot-balatro-wsp."""

from __future__ import annotations

import json
import py_compile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import common
import grad_sketch
import ot_math
import run_block_b_stage0_diagnostic as block_b
import run_block_c_stage1_edits as block_c


class _ToyCausalLM(nn.Module):
    """Minimal CPU CausalLM matching Qwen3.5's `.model` + `.lm_head` + `.config` interface."""

    def __init__(self, vocab: int = 64, d_model: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_model)
        self.emb = nn.Embedding(vocab, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

        parent = self

        class _Backbone(nn.Module):
            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
                h = torch.tanh(parent.proj(parent.emb(input_ids)))
                return SimpleNamespace(last_hidden_state=h)

        self.model = _Backbone()


class TestOTMath(unittest.TestCase):
    def test_chordal_is_metric_and_cosine_violates_triangle(self) -> None:
        u = np.array([[1.0, 0.0]])
        w = np.array([[np.sqrt(0.5), np.sqrt(0.5)]])
        v = np.array([[0.0, 1.0]])
        # Cosine cost violates triangle inequality: 1.0 > 2 - sqrt(2) ~= 0.5858
        c_uv = ot_math.cosine_cost_matrix(u, v)[0, 0]
        c_uw = ot_math.cosine_cost_matrix(u, w)[0, 0]
        c_wv = ot_math.cosine_cost_matrix(w, v)[0, 0]
        self.assertGreater(c_uv, c_uw + c_wv + 0.3)

        # Chordal distance satisfies triangle inequality strictly on random unit vectors
        rng = np.random.default_rng(7)
        pts = ot_math.l2_normalize_rows(rng.normal(size=(25, 32)))
        D = ot_math.chordal_distance_matrix(pts, pts)
        np.testing.assert_allclose(D, D.T, atol=1e-10)
        np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-10)
        # Triangle inequality for all triples
        viol = np.max(D[:, :, None] - (D[:, None, :] + D[None, :, :]))
        self.assertLessEqual(viol, 1e-10)

    def test_exact_w1_primal_dual_lipschitz_and_antisymmetry(self) -> None:
        rng = np.random.default_rng(11)
        mu = ot_math.l2_normalize_rows(rng.normal(size=(1, 32)))
        pos = ot_math.l2_normalize_rows(rng.normal(scale=0.35, size=(18, 32)) + 0.6 * mu)
        neg = ot_math.l2_normalize_rows(rng.normal(scale=0.35, size=(22, 32)) - 0.6 * mu)
        test_pts = ot_math.l2_normalize_rows(rng.normal(size=(30, 32)))

        mdl = ot_math.fit_exact_w1_dual(pos, neg)
        # 1. Exact primal = dual identity
        dual_val = float(np.mean(mdl.score(pos)) - np.mean(mdl.score(neg)))
        self.assertAlmostEqual(dual_val, mdl.w1_distance, places=5)

        # 2. Global 1-Lipschitz property across held-out points
        s_te = mdl.score(test_pts)
        D_te = ot_math.chordal_distance_matrix(test_pts, test_pts)
        lip_viol = np.max(np.abs(s_te[:, None] - s_te[None, :]) - D_te)
        self.assertLessEqual(lip_viol, 1e-6)

        # 3. Strict antisymmetry when flipping pos <-> neg
        mdl_flip = ot_math.fit_exact_w1_dual(neg, pos)
        self.assertAlmostEqual(mdl.w1_distance, mdl_flip.w1_distance, places=5)
        np.testing.assert_allclose(mdl.score(test_pts), -mdl_flip.score(test_pts), atol=1e-5)

    def test_sinkhorn_marginals_antisymmetry_and_w1_bound(self) -> None:
        rng = np.random.default_rng(19)
        pos = ot_math.l2_normalize_rows(rng.normal(size=(15, 24)) + 0.5)
        neg = ot_math.l2_normalize_rows(rng.normal(size=(20, 24)) - 0.5)
        test_pts = ot_math.l2_normalize_rows(rng.normal(size=(20, 24)))

        w1_m = ot_math.fit_exact_w1_dual(pos, neg)
        sk_lo = ot_math.fit_sinkhorn_dual(pos, neg, eps=0.05, cost_type="chordal")
        sk_hi = ot_math.fit_sinkhorn_dual(pos, neg, eps=0.50, cost_type="chordal")

        # Marginals match 1/m and 1/n
        np.testing.assert_allclose(sk_lo.coupling.sum(axis=1), np.full(15, 1.0 / 15), atol=1e-4)
        np.testing.assert_allclose(sk_lo.coupling.sum(axis=0), np.full(20, 1.0 / 20), atol=1e-4)

        # Entropic cost >= exact W1 and decreases toward W1 as eps shrinks
        self.assertGreaterEqual(sk_lo.sinkhorn_cost + 1e-5, w1_m.w1_distance)
        self.assertGreaterEqual(sk_hi.sinkhorn_cost + 1e-5, sk_lo.sinkhorn_cost)

        # Label-flip antisymmetry
        sk_flip = ot_math.fit_sinkhorn_dual(neg, pos, eps=0.2, cost_type="chordal")
        sk_orig = ot_math.fit_sinkhorn_dual(pos, neg, eps=0.2, cost_type="chordal")
        np.testing.assert_allclose(sk_orig.score(test_pts), -sk_flip.score(test_pts), atol=1e-5)

    def test_cv_catches_in_sample_memorization_in_512d_noise(self) -> None:
        rng = np.random.default_rng(42)
        X_noise = ot_math.l2_normalize_rows(rng.normal(size=(60, 512)))
        y_rand = np.array([1] * 30 + [0] * 30, dtype=np.int64)
        groups = np.repeat(np.arange(10), 6)
        res = ot_math.evaluate_scorers_cv(
            X_noise, y_rand, groups, n_splits=5, seed=42, sinkhorn_eps_list=(0.2,)
        )
        # Exact W1 in-sample memorizes pure 512D noise (~1.00), while OOF CV stays near chance!
        self.assertGreater(res["exact_w1_chordal_dual"]["in_sample_auroc_mean"], 0.98)
        self.assertLess(res["exact_w1_chordal_dual"]["oof_auroc"], 0.72)

    def test_kantorovich_margin_weights_damp_outliers(self) -> None:
        # Close boundary pair (pos[0] near neg[0]) vs distant outlier pair (pos[1] opposite neg[1])
        pos = np.array([[1.0, 0.1, 0.0], [0.0, 0.0, 1.0]])
        neg = np.array([[1.0, -0.1, 0.0], [0.0, 0.0, -1.0]])
        alpha, beta, diag = ot_math.compute_kantorovich_margin_weights(pos, neg, eps=0.1, temperature=0.5)
        self.assertAlmostEqual(float(np.sum(alpha)), 1.0, places=9)
        self.assertAlmostEqual(float(np.sum(beta)), 1.0, places=9)
        self.assertGreater(alpha[0], alpha[1])
        self.assertGreater(beta[0], beta[1])
        self.assertGreater(diag["ess_pos"], 1.0)


class TestGradSketchAndMasks(unittest.TestCase):
    def test_countsketch_preserves_cosine_and_is_param_distinct(self) -> None:
        rng = np.random.default_rng(123)
        u = torch.tensor(rng.normal(size=20000), dtype=torch.float32)
        v = 0.75 * u + 0.25 * torch.tensor(rng.normal(size=20000), dtype=torch.float32)
        proj = grad_sketch.GPUCountSketchProjector(sketch_dim=512, device="cpu")
        su = torch.zeros(512, dtype=torch.float32)
        sv = torch.zeros(512, dtype=torch.float32)
        su2 = torch.zeros(512, dtype=torch.float32)
        proj.project_into(u, "model.layers.13.mlp.gate_proj.weight", su)
        proj.project_into(v, "model.layers.13.mlp.gate_proj.weight", sv)
        proj.project_into(u, "model.layers.14.mlp.gate_proj.weight", su2)

        true_cos = float(F.cosine_similarity(u.unsqueeze(0), v.unsqueeze(0)).item())
        sk_cos = float(F.cosine_similarity(su.unsqueeze(0), sv.unsqueeze(0)).item())
        self.assertLess(abs(true_cos - sk_cos), 0.08)
        # Different parameter name -> distinct sketch
        diff_cos = abs(float(F.cosine_similarity(su.unsqueeze(0), su2.unsqueeze(0)).item()))
        self.assertLess(diff_cos, 0.25)

    def test_sliced_logprob_exact_gradient_parity(self) -> None:
        torch.manual_seed(0)
        mdl = _ToyCausalLM(vocab=48, d_model=16)
        p_ids = [1, 5, 9, 12, 3]
        c_ids = [7, 14, 2, 19, 25]
        c_mask = [False, True, True, False, True]

        # Reference full-sequence forward + masked CE
        full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
        labels = torch.full_like(full_ids, -100)
        for k, keep in enumerate(c_mask):
            if keep:
                labels[0, len(p_ids) + k] = c_ids[k]
        h_full = mdl.model(input_ids=full_ids).last_hidden_state
        logits_full = mdl.lm_head(h_full)[:, :-1, :].reshape(-1, 48)
        ref_loss = F.cross_entropy(logits_full, labels[:, 1:].reshape(-1), ignore_index=-100)
        ref_logp = -ref_loss
        ref_logp.backward()
        ref_grad = mdl.proj.weight.grad.detach().clone()

        # Our sliced implementation
        mdl.zero_grad()
        sl_logp, h_comp, h_prompt = grad_sketch.compute_sliced_completion_logprob(
            mdl, p_ids, c_ids, c_mask, device=torch.device("cpu")
        )
        sl_logp.backward()
        sl_grad = mdl.proj.weight.grad.detach().clone()

        self.assertAlmostEqual(float(ref_logp.item()), float(sl_logp.item()), places=5)
        self.assertLess(float((ref_grad - sl_grad).abs().max().item()), 1e-5)
        self.assertEqual(tuple(h_comp.shape), (16,))
        self.assertEqual(tuple(h_prompt.shape), (16,))

    def test_decision_token_mask_on_real_qwen_tokenizer_and_cal_data(self) -> None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True)
        cal_lines = []
        with common.CAL_JSONL_PATH.open("r", encoding="utf-8") as f:
            for _ in range(15):
                cal_lines.append(json.loads(f.readline()))

        # Test shop open_booster (has args), next_round (empty args), and play_hand (card list)
        shop_ratios = []
        for rec in cal_lines:
            tc = rec["target_tool_call"]
            c_ids, mask, used_fb = grad_sketch.build_completion_token_mask(tok, tc, decision_only=True)
            self.assertFalse(used_fb, f"Unexpected fallback on valid tool call: {tc}")
            kept_txt = tok.decode([cid for cid, m in zip(c_ids, mask) if m])
            self.assertIn(rec["tool_name"], kept_txt)
            self.assertNotIn("<tool_call>", kept_txt)
            self.assertNotIn("</tool_call>", kept_txt)
            if rec["phase"] == "shop":
                shop_ratios.append(sum(mask) / len(mask))
        # Shop boilerplate is >50% of completion, so decision_only keeps <50% of tokens!
        self.assertTrue(len(shop_ratios) > 0)
        self.assertLess(float(np.mean(shop_ratios)), 0.50)

        # Malformed generation gracefully triggers fallback without crashing or empty mask
        bad_ids, bad_mask, bad_fb = grad_sketch.build_completion_token_mask(tok, "buy card zero please", decision_only=True)
        self.assertTrue(bad_fb)
        self.assertTrue(all(bad_mask) and len(bad_ids) > 0)


class TestNullspaceKillGateAndHygiene(unittest.TestCase):
    def test_nullspace_projection_norm_matching_and_random_control(self) -> None:
        rng = np.random.default_rng(99)
        Q, _ = np.linalg.qr(rng.normal(size=(64, 24)))
        U_m = torch.tensor(Q, dtype=torch.float32)  # [64, 24] orthonormal
        dW = torch.randn(32, 64, dtype=torch.float32)
        dW_proj = common.project_right_nullspace(dW, U_m)
        # Exact orthogonality: dW_proj @ U_m == 0
        self.assertLess(float((dW_proj @ U_m).norm().item()), 1e-4)

        tgt = {"p0": 1.25}
        scaled = common.scale_deltas_to_target_norms({"p0": dW_proj}, tgt)
        self.assertAlmostEqual(float(scaled["p0"].norm().item()), 1.25, places=5)
        self.assertLess(float((scaled["p0"] @ U_m).norm().item()), 1e-4)

        rand_ctrl = common.make_nullspace_random_deltas({"p0": (32, 64)}, tgt, {"p0": U_m}, seed=2026)
        self.assertAlmostEqual(float(rand_ctrl["p0"].norm().item()), 1.25, places=5)
        self.assertLess(float((rand_ctrl["p0"] @ U_m).norm().item()), 1e-4)

    def test_joint_kill_gate_catches_zero_legality_low_kl(self) -> None:
        # Reproduces stage1_wsp_s4_dev20 trap: KL=0.00096 (<0.002) yet 0% legality -> MUST KILL!
        bad = common.check_joint_kill_gate(
            neutral_ppl=8.66, stock_ppl=8.678, neutral_kl=0.00096, bg_clear=0.0, bg_legal=0.0
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["status"], "KILL")

        good = common.check_joint_kill_gate(
            neutral_ppl=8.65, stock_ppl=8.678, neutral_kl=0.00115, bg_clear=0.96, bg_legal=0.95
        )
        self.assertTrue(good["passed"])
        self.assertEqual(good["status"], "PASS")

    def test_seed_folds_and_unpaired_ante_matching_zero_leakage(self) -> None:
        groups = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
        folds = ot_math.make_seed_group_folds(groups, n_splits=3, seed=42)
        for tr, te in folds:
            self.assertEqual(len(set(groups[tr].tolist()) & set(groups[te].tolist())), 0)

        # Unpaired ante-matched splits share 0 states and match (phase, ante) counts exactly
        pairs = [
            {"phase": "shop", "ante": 1}, {"phase": "shop", "ante": 1},
            {"phase": "shop", "ante": 2}, {"phase": "shop", "ante": 2},
            {"phase": "selecting_hand", "ante": 1}, {"phase": "selecting_hand", "ante": 1},
            {"phase": "selecting_hand", "ante": 3},
        ]
        pos_i, neg_i = block_b.build_unpaired_ante_matched_indices(pairs, seed=7)
        self.assertEqual(len(set(pos_i) & set(neg_i)), 0)
        self.assertEqual(len(pos_i), 3)
        self.assertEqual(len(neg_i), 3)
        pos_hist = sorted((pairs[i]["phase"], pairs[i]["ante"]) for i in pos_i)
        neg_hist = sorted((pairs[i]["phase"], pairs[i]["ante"]) for i in neg_i)
        self.assertEqual(pos_hist, neg_hist)

    def test_all_src_modules_compile_cleanly(self) -> None:
        py_files = sorted(SRC_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 6)
        for f in py_files:
            py_compile.compile(str(f), doraise=True)

    def test_research_upgrades_erank_scalar_baseline_null_and_z_ratio(self) -> None:
        # 1. Effective rank differentiates rank-1 vs isotropic clouds
        rng = np.random.default_rng(5)
        u = ot_math.l2_normalize_rows(rng.normal(size=(1, 64)))
        low_rank = ot_math.l2_normalize_rows(rng.normal(scale=0.05, size=(40, 64)) + np.linspace(-1, 1, 40)[:, None] * u)
        iso = ot_math.l2_normalize_rows(rng.normal(size=(40, 64)))
        r_low = ot_math.compute_cloud_effective_rank(low_rank)
        r_iso = ot_math.compute_cloud_effective_rank(iso)
        self.assertLess(r_low["erank"], r_iso["erank"] * 0.5)

        # 2. Dumb scalar baseline catches informative scalar without fold leakage
        y = np.array([1, 0] * 25, dtype=np.int64)
        g = np.repeat(np.arange(10), 5)
        s_feat = np.column_stack([y + rng.normal(scale=0.3, size=50), rng.normal(size=50)])
        sb = ot_math.evaluate_scalar_baseline_cv(s_feat, y, g, n_splits=5, seed=42)
        self.assertGreater(sb["oof_auroc"], 0.90)

        # 3. Label-permutation null sits near 0.50 on pure noise
        X_n = ot_math.l2_normalize_rows(rng.normal(size=(40, 64)))
        y_n = np.array([1, 0] * 20, dtype=np.int64)
        g_n = np.repeat(np.arange(10), 4)
        null_res = ot_math.run_label_permutation_null(X_n, y_n, g_n, n_trials=4, n_splits=5, seed=7)
        self.assertGreater(null_res["exact_w1_chordal_dual"]["null_oof_mean"], 0.25)
        self.assertLess(null_res["exact_w1_chordal_dual"]["null_oof_mean"], 0.75)

        # 4. in_proj_z gets 0.40x relative norm of gate_proj
        bn = {"model.layers.13.mlp.gate_proj.weight": 10.0, "model.layers.13.linear_attn.in_proj_z.weight": 10.0}
        tn = block_c.compute_module_target_norms(bn, gate_rel_norm=0.01, z_ratio=0.40)
        self.assertAlmostEqual(tn["model.layers.13.mlp.gate_proj.weight"], 0.10, places=6)
        self.assertAlmostEqual(tn["model.layers.13.linear_attn.in_proj_z.weight"], 0.04, places=6)


if __name__ == "__main__":
    unittest.main()
