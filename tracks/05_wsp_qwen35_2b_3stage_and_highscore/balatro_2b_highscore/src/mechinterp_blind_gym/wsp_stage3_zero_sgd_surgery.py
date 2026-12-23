"""Stage 3: Pure 0-SGD Joint-K_0 Null-Space Weight Surgery on Standalone `Qwen3.5-2B` (`exp7_chain_true100`).

Hardened against EVERY finding from Pre-Stage 3 Adversarial Reviewer:
  1. Exact Stage-1 verified Site-2 arbitration heads from `autopsy_report.json`:
       - Top Arbitration Heads (11 heads): `L11:[4]`, `L15:[1,2,5,0]`, `L19:[5,1,3,4]` (protects
         `L19 H2` `+44.2%` Site-3 card-index pointer!), `L23:[6,7]`.
       - Bottom Unlocalized Control Heads (11 heads, zero active suppressors, pointers, or suit counters):
         `L11:[1,2]`, `L15:[4,6,7]` (excludes `L15 H3` suppressor!), `L19:[0,7]` (excludes `L19 H2` pointer
         and `L19 H6` Site-1 suit counter!), `L03:[0,1,2,3]`.
  2. Lean CPU RAM (< 1.5 GB peak, eliminating Windows pagefile `os error 1455` hazard) & 13x faster solves:
       - Captures `X_eng` (`[2260, d_in]` FP32 -> 53 MiB/MLP) and computes exact `U_eng` via dual
         Gram `eigh(2260 x 2260)` (`1.15s` vs `14s`)!
       - For head-masked `o_proj`, builds exact sub-block `U_eng_sub` from `X_eng[:, idx]` (`m <= 0.5*n_act`),
         eliminating global-basis rank collapse and keeping exact `dW @ U_eng_sub == 0`!
       - Accumulates `C_bal` in FP32 including BOTH Lv.1 All-13 `sort_chain` tokens AND non-decision
         `tp_lv5` prompt/scratchpad/post-decision tokens (`fit_conflict_40`, `fit_dist_20`), preventing
         scratchpad or JSON corruption under `PLANET: Two Pair Lv.5`!
       - Hoists `Cb_p` and `cholesky_solve` outside `(v_target, alpha)` loops (`331s -> ~25s`)!
       - Computes `U_joint` lazily ONLY for `d_primary`'s modules right before Step 3D (freeing `X_eng`/`C_bal`).
  3. Exact Pre-Norm Geometry & Target-Aligned Norm-Preserving Householder / Givens Surgery:
       - Captures true pre-`model.norm` residual states (`H_pre`, `rms_pre`) via forward pre-hook on
         `model.model.norm`, uses all 20 Two Pair dev hands for `v_cf`, and calibrates `alpha`
         directly from measured `rms_pre * |base_margin| / (||v_eff|| * n_layers)`!
       - Replaces target-blind `v_proj` reflection with **Target-Aligned Norm-Preserving Trigger-Slice
         Householder / Givens Rotation**: `W' = W + ||W c|| * ((cos(th)-1)*u_1 + sin(th)*u_2) c^T`
         (where `c` is our Joint-`K_0` whitened trigger unit vector in `P_eng`), preserving
         `||W'||_F == ||W||_F` AND `W' U_eng == W U_eng` TO MACHINE PRECISION while actively rotating
         trigger outputs onto `+v_target` (`"Flush" -> "Two"`) with zero 4:1 GQA head collision!
  4. 2-Stage Step 3C Dev Selection with Dev KL Guard (saves ~45 min & prevents KL Kill-Gate failures):
       - Stage 3C-1 (fast forward-pass screen, ~2 min total): evaluates ALL closed-form candidates on
         `val_20 (tp_lv5 / lv1)` + `val_dist_10` logit-flip rates + `DevKLProxy16` (16 held-out sentences
         from `GENERAL_CALIBRATION_CORPUS`, 0% overlap with `english_gate_64.json`!).
       - Stage 3C-2 (end-to-end greedy verify, ~10 min total): runs full `model.generate` ONLY on the
         top 3 KL-feasible candidates per family (`attn_loc`, `mlp_down`, `householder`), with strict
         `spec_sig` cache validation!
  5. Single Quarantined Cold Evaluation (`cold100_tp_lv5`, `cold100_lv1`, `cold40_dist_tp_lv5`,
     `cold260_all13`, `english_gate_64.json`) with apples-to-apples unlocalized control (matching
     Attn OR early MLP `L00..L04`!), English-only `P_null` ablation, and 3 fast rank-1 sparsity- &
     Joint-`K_0`-matched random controls (`seeds 101, 102, 103`), plus full 4-Part Joint Kill Gate & McNemar!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    build_prompt_text,
    build_sort_chain_target,
    parse_model_json_13,
    throttle_gpu,
)
from src.mechinterp_blind_gym.wsp_common import (
    DATA_DIR,
    EnglishKillGate64,
    WeightStash,
    evaluate_all13_greedy,
    exact_mcnemar,
    extract_lora_factors,
    load_jsonl,
    lora_factor_svd_denoise,
    paired_bootstrap_ci,
    wilson_ci,
)
from src.wsp_toolkit import GENERAL_CALIBRATION_CORPUS

# Verified directly against `results/mechinterp_blind_gym/wsp_stage1/autopsy_report.json` (Site 2)!
# Top 11 arbitration heads (protects L19 H2 +44.2% Site-3 card-index pointer!)
STAGE1_TOP_ARB_HEADS: dict[int, list[int]] = {
    11: [4],           # +12.7% (#3 overall Site-2!)
    15: [1, 2, 5, 0],  # +28.7%, +12.9%, +9.9%, +7.5%
    19: [5, 1, 3, 4],  # +9.1%, +8.3%, +6.9%, +2.3% (L19 H2 pointer EXCLUDED!)
    23: [6, 7],        # +4.4%, +3.9%
}
# Matched 11 bottom control heads (excludes L15 H3 suppressor, L19 H2 pointer, AND L19 H6 Site-1 suit counter!)
STAGE1_BOT_ARB_HEADS: dict[int, list[int]] = {
    11: [1, 2],
    15: [4, 6, 7],
    19: [0, 7],
    3:  [0, 1, 2, 3],
}
# Stage 1 verified 0-SGD Kill-Gate-repaired parent layers to prune (`260/260 cold, KL=0.00980 < 0.01, 4G=PASS`!)
STAGE1_PRUNED_PARENT_LAYERS: set[int] = {1, 2, 5, 17}
ATTN_TARGET_PARAMS = [
    "model.layers.11.self_attn.o_proj.weight",
    "model.layers.15.self_attn.o_proj.weight",
    "model.layers.19.self_attn.o_proj.weight",
    "model.layers.23.self_attn.o_proj.weight",
]
ATTN_UNLOC_PARAMS = [
    "model.layers.11.self_attn.o_proj.weight",
    "model.layers.15.self_attn.o_proj.weight",
    "model.layers.19.self_attn.o_proj.weight",
    "model.layers.3.self_attn.o_proj.weight",
]
MLP_TARGET_PARAMS = [
    "model.layers.15.mlp.down_proj.weight",
    "model.layers.19.mlp.down_proj.weight",
    "model.layers.21.mlp.down_proj.weight",
    "model.layers.22.mlp.down_proj.weight",
    "model.layers.23.mlp.down_proj.weight",
]
MLP_UNLOC_PARAMS = [
    "model.layers.0.mlp.down_proj.weight",
    "model.layers.1.mlp.down_proj.weight",
    "model.layers.2.mlp.down_proj.weight",
    "model.layers.4.mlp.down_proj.weight",
    "model.layers.5.mlp.down_proj.weight",
]

# Hold out 16 sentences of GENERAL_CALIBRATION_CORPUS exclusively for HeldOutDevKL16 (2/16 = 12.5%
# code/JSON matching english_gate_64.json's exact domain mix; not used in X_eng fit & 0% overlap with Gate 64!)
DEV_KL_INDICES: set[int] = {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 63, 75, 85}
ENG_FIT_SENTENCES: list[str] = [s for i, s in enumerate(GENERAL_CALIBRATION_CORPUS) if i not in DEV_KL_INDICES]
ENG_DEV_KL_SENTENCES: list[str] = [s for i, s in enumerate(GENERAL_CALIBRATION_CORPUS) if i in DEV_KL_INDICES]


def spec_sig(obj: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def build_planet_prompt(tok: Any, row: dict[str, Any], planet_mode: str = "lv1") -> str:
    if planet_mode == "lv1":
        return build_prompt_text(tok, row, format_mode="sort_chain")
    elif planet_mode == "tp_lv5":
        r2 = dict(row)
        r2["prompt"] = row["prompt"].replace(
            "Lv.1 Hands", "PLANET: Two Pair Lv.5 (100x6) | Other Hands Lv.1"
        )
        assert r2["prompt"] != row["prompt"], "Failed to inject PLANET header!"
        return build_prompt_text(tok, r2, format_mode="sort_chain")
    raise ValueError(f"Unknown planet_mode: {planet_mode}")


def grade_planet_pred(row: dict[str, Any], raw_text: str, planet_mode: str) -> dict[str, Any]:
    parsed = parse_model_json_13(raw_text)
    if planet_mode == "lv1":
        target_ht = row["lv1_hand_type"]
        target_idx = sorted(int(x) for x in row["lv1_indices"])
    elif planet_mode == "tp_lv5":
        target_ht = row["lv5_hand_type"]
        target_idx = sorted(int(x) for x in row["lv5_indices"])
    else:
        raise ValueError(planet_mode)

    claimed = (parsed["claimed_hand"] or "").strip()
    claimed_ok = claimed.lower() == target_ht.lower()
    if not parsed["valid_json"]:
        return {
            **parsed,
            "target_hand": target_ht,
            "target_indices": target_idx,
            "claimed_ok": claimed_ok,
            "exact_indices_ok": False,
            "exact_end_to_end": False,
        }
    idx_ok = sorted(parsed["cards"]) == target_idx
    return {
        **parsed,
        "target_hand": target_ht,
        "target_indices": target_idx,
        "claimed_ok": claimed_ok,
        "exact_indices_ok": idx_ok,
        "exact_end_to_end": bool(claimed_ok and idx_ok),
    }


@torch.no_grad()
def eval_planet_greedy(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    device: str,
    *,
    planet_mode: str,
    batch_size: int = 8,
    max_new_tokens: int = 240,
    duty_sleep_ratio: float = 1.25,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_ids = sorted({int(x) for x in (tok.eos_token_id, tok.pad_token_id) if x is not None})

    prompts = [build_planet_prompt(tok, r, planet_mode=planet_mode) for r in rows]
    raw_outs: list[str] = []
    t0 = time.perf_counter()
    for i in range(0, len(prompts), batch_size):
        bp = prompts[i : i + batch_size]
        enc = tok(bp, return_tensors="pt", padding=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        tg0 = time.perf_counter()
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)
        for b in range(len(bp)):
            raw_outs.append(tok.decode(out_ids[b, in_len:], skip_special_tokens=True))
    tok.padding_side = prev_pad

    recs = []
    n_legal = n_claim = n_idx = n_e2e = 0
    for r, raw in zip(rows, raw_outs):
        gr = grade_planet_pred(r, raw, planet_mode)
        if gr["valid_json"]:
            n_legal += 1
        if gr["claimed_ok"]:
            n_claim += 1
        if gr["exact_indices_ok"]:
            n_idx += 1
        if gr["exact_end_to_end"]:
            n_e2e += 1
        recs.append({"id": r["id"], "planet_mode": planet_mode, "raw": raw, **gr})

    n = len(rows)
    return {
        "n": n,
        "planet_mode": planet_mode,
        "legal_rate": round(n_legal / max(1, n), 4),
        "claimed_target_rate": round(n_claim / max(1, n), 4),
        "exact_indices_rate": round(n_idx / max(1, n), 4),
        "exact_end_to_end_count": n_e2e,
        "exact_end_to_end_rate": round(n_e2e / max(1, n), 4),
        "exact_e2e_ci95": list(wilson_ci(n_e2e, n)),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }, recs


# ---------------------------------------------------------------------------
# Dev-Only Held-Out English KL Proxy (16 sentences disjoint from BOTH X_eng AND english_gate_64!)
# ---------------------------------------------------------------------------
class HeldOutDevKL16:
    """Tracks BOTH vs-stock KL and incremental vs-parent KL on 16 held-out sentences
    (disjoint from BOTH `ENG_FIT_SENTENCES` and `english_gate_64.json`!)."""

    def __init__(self, stock_model: Any, tok: Any, device: str, duty_sleep_ratio: float = 1.25):
        self.device = device
        self.duty_sleep_ratio = duty_sleep_ratio
        self.cached_stock: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.cached_parent: list[torch.Tensor] = []
        stock_model.eval()
        with torch.no_grad():
            for sent in ENG_DEV_KL_SENTENCES:
                ids = tok(sent, return_tensors="pt")["input_ids"].to(device)
                out = stock_model.model(input_ids=ids, use_cache=False, return_dict=True)
                self.cached_stock.append((ids.cpu(), out.last_hidden_state[0, :-1, :].detach().cpu()))

    @torch.no_grad()
    def cache_parent(self, parent_model: Any) -> float:
        parent_model.eval()
        self.cached_parent = []
        tot_kl = 0.0
        tot_t = 0
        for ids_c, hs_c in self.cached_stock:
            ids = ids_c.to(self.device)
            hs = hs_c.to(self.device)
            out = parent_model.model(input_ids=ids, use_cache=False, return_dict=True)
            hp = out.last_hidden_state[0, :-1, :].detach()
            self.cached_parent.append(hp.cpu())
            lp_p = F.log_softmax(parent_model.lm_head(hp).float(), dim=-1)
            lp_s = F.log_softmax(parent_model.lm_head(hs).float(), dim=-1)
            tot_kl += float(F.kl_div(lp_p, lp_s, log_target=True, reduction="sum").item())
            tot_t += int(ids.shape[1] - 1)
        return round(tot_kl / max(1, tot_t), 6)

    @torch.no_grad()
    def eval_dual_kl(self, model: Any) -> tuple[float, float]:
        model.eval()
        kl_stock = 0.0
        kl_parent = 0.0
        tot_t = 0
        for idx, (ids_c, hs_c) in enumerate(self.cached_stock):
            ids = ids_c.to(self.device)
            hs = hs_c.to(self.device)
            tg0 = time.perf_counter()
            out = model.model(input_ids=ids, use_cache=False, return_dict=True)
            lp_e = F.log_softmax(model.lm_head(out.last_hidden_state[0, :-1, :]).float(), dim=-1)
            lp_s = F.log_softmax(model.lm_head(hs).float(), dim=-1)
            kl_stock += float(F.kl_div(lp_e, lp_s, log_target=True, reduction="sum").item())
            if self.cached_parent:
                hp = self.cached_parent[idx].to(self.device)
                lp_p = F.log_softmax(model.lm_head(hp).float(), dim=-1)
                kl_parent += float(F.kl_div(lp_e, lp_p, log_target=True, reduction="sum").item())
            tot_t += int(ids.shape[1] - 1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=self.duty_sleep_ratio, min_sleep=0.008)
        return round(kl_stock / max(1, tot_t), 6), round(kl_parent / max(1, tot_t), 6)


# ---------------------------------------------------------------------------
# Step 3A: Forced-Prefix Oracle Verification (`{"hand":"Two` -> automatic Two Pair indices?)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_forced_prefix_oracle_check(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 8,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_ids = sorted({int(x) for x in (tok.eos_token_id, tok.pad_token_id) if x is not None})

    prefixes = []
    for r in rows:
        p = build_planet_prompt(tok, r, planet_mode="tp_lv5")
        lines = build_sort_chain_target(r).splitlines()
        prefixes.append(p + "\n".join(lines[:2]) + '\n{"hand":"Two')

    outs: list[str] = []
    for i in range(0, len(prefixes), batch_size):
        bp = prefixes[i : i + batch_size]
        enc = tok(bp, return_tensors="pt", padding=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        tg0 = time.perf_counter()
        out_ids = model.generate(
            **enc, max_new_tokens=32, do_sample=False,
            eos_token_id=eos_ids, pad_token_id=tok.pad_token_id,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.03)
        for b in range(len(bp)):
            outs.append('{"hand":"Two' + tok.decode(out_ids[b, in_len:], skip_special_tokens=True))
    tok.padding_side = prev_pad

    n_e2e = sum(1 for r, o in zip(rows, outs) if grade_planet_pred(r, o, "tp_lv5")["exact_end_to_end"])
    n_idx = sum(1 for r, o in zip(rows, outs) if grade_planet_pred(r, o, "tp_lv5")["exact_indices_ok"])
    return {
        "n": len(rows),
        "forced_two_exact_indices_rate": round(n_idx / max(1, len(rows)), 4),
        "forced_two_exact_e2e_rate": round(n_e2e / max(1, len(rows)), 4),
        "sample_outputs": outs[:3],
    }


def _decision_prefix_ids(tok: Any, row: dict[str, Any], planet_mode: str) -> list[int]:
    p = build_planet_prompt(tok, row, planet_mode=planet_mode)
    lines = build_sort_chain_target(row).splitlines()
    pref = p + "\n".join(lines[:2]) + '\n{"hand":"'
    return tok(pref, add_special_tokens=False)["input_ids"]


# ---------------------------------------------------------------------------
# Step 3B: Lean-RAM Activation & Covariance Capture (< 1.5 GB Peak CPU RAM!)
# ---------------------------------------------------------------------------
def dual_gram_basis(X: torch.Tensor, tau_energy: float = 0.90, max_frac: float = 0.50) -> torch.Tensor:
    """Compute exact top-energy right-singular basis of `X [N, D]` in FP32 via dual Gram `X X^T`
    when `N < D` (1.15s & 53 MiB for `[1850, 6144]` vs 14s & 860 MiB for `6144 x 6144` FP64!)."""
    N, D = int(X.shape[0]), int(X.shape[1])
    if N < D:
        G = (X @ X.T).to(dtype=torch.float64)  # [N, N]
        evals, uvecs = torch.linalg.eigh(G)
        evals = torch.clamp(evals.flip(0), min=0.0)
        uvecs = uvecs.flip(1)
        tot = float(evals.sum().item()) + 1e-12
        cum = torch.cumsum(evals, dim=0) / tot
        m = int(torch.searchsorted(cum, torch.tensor(float(tau_energy), dtype=torch.float64)).item()) + 1
        m = max(1, min(m, int(D * max_frac), N))
        # Filter tiny singular values for numerical stability
        pos = evals[:m] > 1e-8 * float(evals[0].item() + 1e-12)
        m_eff = max(1, int(pos.sum().item()))
        inv_sv = torch.rsqrt(evals[:m_eff]).float()
        V = (X.T @ uvecs[:, :m_eff].float()) * inv_sv.unsqueeze(0)  # [D, m_eff]
        V, _ = torch.linalg.qr(V, mode="reduced")  # exact orthonormal columns!
        return V.contiguous()
    else:
        C = (X.T @ X).to(dtype=torch.float64)
        evals, evecs = torch.linalg.eigh(C)
        evals = torch.clamp(evals.flip(0), min=0.0)
        evecs = evecs.flip(1)
        tot = float(evals.sum().item()) + 1e-12
        cum = torch.cumsum(evals, dim=0) / tot
        m = int(torch.searchsorted(cum, torch.tensor(float(tau_energy), dtype=torch.float64)).item()) + 1
        m = max(1, min(m, int(D * max_frac)))
        return evecs[:, :m].float().contiguous()


@torch.no_grad()
def capture_stage3_statistics(
    model: Any,
    tok: Any,
    target_params: list[str],
    fit_conflict_40: list[dict[str, Any]],
    fit_dist_20: list[dict[str, Any]],
    dev_all13_52: list[dict[str, Any]],
    dev_tp_20: list[dict[str, Any]],
    device: str,
    *,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Lean-RAM capture (< 1.5 GB CPU RAM):
      - `X_eng[w]`: `[N_eng, d_in]` FP32 across 80 held-in `ENG_FIT_SENTENCES` (pos-0 excluded!)
      - `C_bal[w]`: `[d_in, d_in]` FP32 mean covariance across BOTH `dev_all13_52` Lv.1 full `sort_chain`
        trajectories AND non-decision tokens of `fit_conflict_40 (tp_lv5)` & `fit_dist_20 (tp_lv5)`!
        (Explicitly EXCLUDES the single `{"hand":"` decision token of `fit_conflict_40 (tp_lv5)`!)
      - `K_edit[w]`, `K_lv1[w]`, `K_dist[w]`: `[d_in, N]` FP32 at `{"hand":"`
      - True pre-`model.norm` `H_pre` and `rms_pre` captured via pre-hook on `model.model.norm`!"""
    model.eval()
    mod_map = {f"{mn}.weight": m for mn, m in model.named_modules()}
    hooks_mods = {w: mod_map[w] for w in target_params}

    # 1. Capture X_eng [N_eng, d_in] FP32 (80 sentences, pos-0 excluded -> ~1850 tokens!)
    eng_chunks: dict[str, list[torch.Tensor]] = {w: [] for w in hooks_mods}
    handles = []
    for w, m in hooks_mods.items():
        def _hk_e(wn=w):
            def _pre(_m, inp):
                x = inp[0].detach()
                if x.ndim == 3 and x.shape[1] > 1:
                    x = x[:, 1:, :]
                eng_chunks[wn].append(x.reshape(-1, x.shape[-1]).float().cpu())
            return _pre
        handles.append(m.register_forward_pre_hook(_hk_e()))
    try:
        for sent in ENG_FIT_SENTENCES:
            ids = tok(sent, return_tensors="pt")["input_ids"].to(device)
            tg0 = time.perf_counter()
            model.model(input_ids=ids, use_cache=False, return_dict=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.006)
    finally:
        for h in handles:
            h.remove()
    X_eng = {w: torch.cat(eng_chunks[w], dim=0).contiguous() for w in hooks_mods}
    del eng_chunks
    gc.collect()

    # 2. Capture C_bal [d_in, d_in] FP32: All-13 Lv.1 trajectories + non-decision tp_lv5 trajectories!
    C_bal = {w: torch.zeros((int(m.weight.shape[1]), int(m.weight.shape[1])), dtype=torch.float32) for w, m in hooks_mods.items()}
    N_bal = {w: 0 for w in hooks_mods}
    skip_pos_box = [-1]  # when >= 0, excludes exact decision token position `skip_pos` from C_bal!

    handles = []
    for w, m in hooks_mods.items():
        def _hk_b(wn=w):
            def _pre(_m, inp):
                x = inp[0].detach()[0]  # [T, d_in]
                T = int(x.shape[0])
                keep = torch.ones(T, dtype=torch.bool, device=x.device)
                keep[0] = False  # exclude pos-0 sink
                sp = skip_pos_box[0]
                if 0 <= sp < T:
                    keep[sp] = False  # strictly exclude K_edit trigger token!
                x2 = x[keep].float()
                if x2.shape[0] > 0:
                    C_bal[wn] += (x2.T @ x2).cpu()
                    N_bal[wn] += int(x2.shape[0])
            return _pre
        handles.append(m.register_forward_pre_hook(_hk_b()))
    try:
        # 2a. Stratified All-13 Lv.1 full `sort_chain` trajectories
        skip_pos_box[0] = -1
        for r in dev_all13_52:
            full_s = build_prompt_text(tok, r, format_mode="sort_chain") + build_sort_chain_target(r)
            ids = tok(full_s, return_tensors="pt")["input_ids"].to(device)
            tg0 = time.perf_counter()
            model.model(input_ids=ids, use_cache=False, return_dict=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.006)

        # 2b. Non-decision tokens of `fit_conflict_40 (tp_lv5)` (with target lv5 JSON, excluding `{"hand":"` pos!)
        for r in fit_conflict_40:
            p = build_planet_prompt(tok, r, planet_mode="tp_lv5")
            lines = build_sort_chain_target(r).splitlines()
            pref_ids = tok(p + "\n".join(lines[:2]) + '\n{"hand":"', add_special_tokens=False)["input_ids"]
            full_s = p + "\n".join(lines[:2]) + "\n" + r["lv5_target_json"]
            ids = tok(full_s, return_tensors="pt")["input_ids"].to(device)
            skip_pos_box[0] = len(pref_ids) - 1  # exact index predicting `"Two"` -> excluded from C_bal!
            tg0 = time.perf_counter()
            model.model(input_ids=ids, use_cache=False, return_dict=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.006)

        # 2c. Full `fit_dist_20 (tp_lv5)` trajectories (keep ALL tokens incl. decision token -> Flush!)
        skip_pos_box[0] = -1
        for r in fit_dist_20:
            full_s = build_planet_prompt(tok, r, planet_mode="tp_lv5") + build_sort_chain_target(r)
            ids = tok(full_s, return_tensors="pt")["input_ids"].to(device)
            tg0 = time.perf_counter()
            model.model(input_ids=ids, use_cache=False, return_dict=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.006)
    finally:
        for h in handles:
            h.remove()
    for w in C_bal:
        C_bal[w] /= max(1, N_bal[w])

    # 3. Capture exact decision-point activations + true pre-`model.norm` H_pre & rms_pre!
    def _cap_decision(rows_in: list[dict[str, Any]], pmode: str) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        buf: dict[str, list[torch.Tensor]] = {w: [] for w in hooks_mods}
        h_pre_list: list[torch.Tensor] = []
        h_post_list: list[torch.Tensor] = []
        hs = []
        for w, m in hooks_mods.items():
            def _hk_d(wn=w):
                def _pre(_m, inp):
                    buf[wn].append(inp[0][0, -1, :].detach().float().cpu())
                return _pre
            hs.append(m.register_forward_pre_hook(_hk_d()))
        hs.append(model.model.norm.register_forward_pre_hook(lambda _m, inp: h_pre_list.append(inp[0][0, -1, :].detach().float().cpu())))
        try:
            for r in rows_in:
                ids = torch.tensor([_decision_prefix_ids(tok, r, pmode)], dtype=torch.long, device=device)
                tg0 = time.perf_counter()
                out = model.model(input_ids=ids, use_cache=False, return_dict=True)
                h_post_list.append(out.last_hidden_state[0, -1, :].detach().float().cpu())
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.006)
        finally:
            for h in hs:
                h.remove()
        return {w: torch.stack(buf[w], dim=1) for w in hooks_mods}, torch.stack(h_pre_list, dim=0), torch.stack(h_post_list, dim=0)

    K_edit, H_edit_pre, H_edit_post = _cap_decision(fit_conflict_40, "tp_lv5")
    K_lv1, H_lv1_pre, _ = _cap_decision(fit_conflict_40, "lv1")
    K_dist, _, _ = _cap_decision(fit_dist_20, "tp_lv5")
    _, H_tp_pre, _ = _cap_decision(dev_tp_20, "lv1")  # ALL 20 Two Pair hands from dev_all13_260!

    tok_two = int(tok("Two", add_special_tokens=False)["input_ids"][0])
    tok_flush = int(tok("Flush", add_special_tokens=False)["input_ids"][0])
    w_u_diff = (model.lm_head.weight[tok_two].detach().float() - model.lm_head.weight[tok_flush].detach().float()).cpu()
    gamma_final = (1.0 + model.model.norm.weight.detach().float().cpu())
    v_eff_raw = gamma_final * w_u_diff
    v_eff_norm = float(v_eff_raw.norm().item())
    v_unembed = v_eff_raw / (v_eff_norm + 1e-12)

    # Exact pre-norm counterfactual shift (ZERO double-(1+gamma) distortion!)
    v_cf = (H_tp_pre.mean(dim=0) - H_lv1_pre.mean(dim=0))
    v_cf = v_cf / (v_cf.norm() + 1e-12)

    rms_pre = float(torch.sqrt(H_edit_pre.pow(2).mean(dim=-1) + 1e-6).mean().item())
    base_margins = (H_edit_post @ w_u_diff).numpy()
    mean_gap = float(-base_margins.mean())
    # Exact first-order pre-norm shift magnitude needed to cross 0 margin (x1.0 = exact threshold!)
    alpha_unit_total = mean_gap * rms_pre / max(1e-6, v_eff_norm)

    return {
        "X_eng": X_eng,
        "C_bal": C_bal,
        "K_edit": K_edit,
        "K_lv1": K_lv1,
        "K_dist": K_dist,
        "v_unembed": v_unembed,
        "v_cf": v_cf,
        "tok_two": tok_two,
        "tok_flush": tok_flush,
        "rms_pre_mean": round(rms_pre, 4),
        "v_eff_norm": round(v_eff_norm, 4),
        "alpha_unit_total": round(alpha_unit_total, 4),
        "base_mean_two_minus_flush_margin": round(float(base_margins.mean()), 3),
        "base_min_two_minus_flush_margin": round(float(base_margins.min()), 3),
    }


def build_head_col_mask(d_in: int, head_list: list[int], head_dim: int = 256) -> torch.Tensor:
    mask = torch.zeros(d_in, dtype=torch.bool)
    for h in head_list:
        mask[h * head_dim : (h + 1) * head_dim] = True
    return mask


# ---------------------------------------------------------------------------
# Fast Hoisted Closed-Form 0-SGD Solvers (Cholesky + Exact Sub-Block P_eng + Householder/Givens!)
# ---------------------------------------------------------------------------
class FamilyTriggerCache:
    """Precomputes `U_eng`, `Cb_p = P_eng C_bal P_eng`, and Cholesky-solved normalized trigger
    vectors `c_unit(w, lambda_neg)` ONCE per `(param, lambda_neg)` -> 13x faster sweep!"""

    def __init__(
        self,
        stats: dict[str, Any],
        params: list[str],
        *,
        col_masks: dict[str, torch.Tensor] | None = None,
        lambda_bal: float = 2.0,
        eps_ridge: float = 0.05,
        tau_eng: float = 0.90,
    ):
        self.params = list(params)
        self.col_masks = col_masks or {}
        self.lambda_bal = float(lambda_bal)
        self.eps_ridge = float(eps_ridge)
        self.U_eng: dict[str, torch.Tensor] = {}
        self.Ke_p: dict[str, torch.Tensor] = {}
        self.Kn_p: dict[str, torch.Tensor] = {}
        self.Cb_p: dict[str, torch.Tensor] = {}
        self.ret_eng: dict[str, float] = {}
        self._c_cache: dict[tuple[str, float, float], torch.Tensor] = {}

        for w in self.params:
            K_e = stats["K_edit"][w].float()
            K_n = torch.cat([stats["K_lv1"][w].float(), stats["K_dist"][w].float()], dim=1)
            X_e = stats["X_eng"][w].float()
            C_b = stats["C_bal"][w].float()
            mask = self.col_masks.get(w)

            if mask is not None and int(mask.sum().item()) < int(K_e.shape[0]):
                idx = mask
                # Sub-block English basis from `X_e[:, idx]` (m_sub <= 0.5 * n_act -> NEVER collapses!)
                U_sub = dual_gram_basis(X_e[:, idx], tau_energy=tau_eng, max_frac=0.50)
                self.U_eng[w] = U_sub
                Ke_s = K_e[idx, :]
                Kn_s = K_n[idx, :]
                Cb_s = C_b[idx][:, idx]
                Ke_p = Ke_s - U_sub @ (U_sub.T @ Ke_s)
                Kn_p = Kn_s - U_sub @ (U_sub.T @ Kn_s)
                tmp = Cb_s - U_sub @ (U_sub.T @ Cb_s)
                Cb_p = tmp - (tmp @ U_sub) @ U_sub.T
                self.ret_eng[w] = float((Ke_p.norm() ** 2 / (Ke_s.norm() ** 2 + 1e-12)).item())
            else:
                U_e = dual_gram_basis(X_e, tau_energy=tau_eng, max_frac=0.50)
                self.U_eng[w] = U_e
                Ke_p = K_e - U_e @ (U_e.T @ K_e)
                Kn_p = K_n - U_e @ (U_e.T @ K_n)
                tmp = C_b - U_e @ (U_e.T @ C_b)
                Cb_p = tmp - (tmp @ U_e) @ U_e.T
                self.ret_eng[w] = float((Ke_p.norm() ** 2 / (K_e.norm() ** 2 + 1e-12)).item())

            self.Ke_p[w] = Ke_p.contiguous()
            self.Kn_p[w] = Kn_p.contiguous()
            self.Cb_p[w] = Cb_p.contiguous()

    def get_normalized_trigger(self, w: str, lambda_neg: float, lambda_bal: float | None = None) -> torch.Tensor:
        """Solve `(Ke Ke^T / Ne + ln * Kn Kn^T / Nn + lb * Cb_p + eps*I) c = Ke.mean(1)` via Cholesky,
        project into exact `P_eng`, and normalize so `mean(c^T K_edit) == 1.0` (exact alpha calibration!)."""
        lb = self.lambda_bal if lambda_bal is None else float(lambda_bal)
        key = (w, float(lambda_neg), lb)
        if key in self._c_cache:
            return self._c_cache[key]

        Ke_p = self.Ke_p[w]
        Kn_p = self.Kn_p[w]
        Cb_p = self.Cb_p[w]
        U_e = self.U_eng[w]
        d = int(Ke_p.shape[0])
        n_e = max(1, int(Ke_p.shape[1]))
        n_n = max(1, int(Kn_p.shape[1]))

        A = (Ke_p @ Ke_p.T) / n_e
        if lambda_neg > 0.0:
            A = A + (float(lambda_neg) / n_n) * (Kn_p @ Kn_p.T)
        if lb > 0.0:
            A = A + lb * Cb_p
        A = 0.5 * (A + A.T)
        tr_scale = float(torch.trace(A).item()) / max(1, d)
        A = A + max(1e-6, self.eps_ridge * tr_scale) * torch.eye(d, dtype=torch.float32)
        rhs = Ke_p.mean(dim=1, keepdim=True)  # [d, 1]
        try:
            L = torch.linalg.cholesky(A)
            c = torch.cholesky_solve(rhs, L).squeeze(1)
        except RuntimeError:
            c = torch.linalg.solve(A, rhs.squeeze(1))
        c = c - U_e @ (U_e.T @ c)  # exact P_eng orthogonality!
        # Normalize so mean trigger output `mean(c^T Ke_p) == 1.0` -> `alpha_per_layer` is EXACT achieved shift!
        mean_fire = float((c @ Ke_p).mean().item())
        if abs(mean_fire) > 1e-8:
            c = c / mean_fire
        self._c_cache[key] = c.contiguous()
        return self._c_cache[key]

    def build_alphaedit_deltas(
        self,
        stats: dict[str, Any],
        *,
        v_target: torch.Tensor,
        alpha_total: float,
        lambda_neg: float,
        lambda_bal: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        deltas: dict[str, torch.Tensor] = {}
        diag: dict[str, Any] = {}
        v = v_target.float().reshape(-1, 1)
        a_layer = float(alpha_total) / max(1, len(self.params))
        for w in self.params:
            c_sub = self.get_normalized_trigger(w, lambda_neg=lambda_neg, lambda_bal=lambda_bal)
            d_in = int(stats["K_edit"][w].shape[0])
            mask = self.col_masks.get(w)
            if mask is not None and int(mask.sum().item()) < d_in:
                dW = torch.zeros((int(v.shape[0]), d_in), dtype=torch.float32)
                dW[:, mask] = (a_layer * v) @ c_sub.unsqueeze(0)
                c_full = torch.zeros(d_in, dtype=torch.float32)
                c_full[mask] = a_layer * c_sub
                leak = float(((dW[:, mask] @ self.U_eng[w]).norm() / (dW.norm() + 1e-12)).item())
            else:
                c_full = a_layer * c_sub
                dW = v @ c_full.unsqueeze(0)
                leak = float(((dW @ self.U_eng[w]).norm() / (dW.norm() + 1e-12)).item())

            deltas[w] = dW.contiguous()
            s_e = float((c_full @ stats["K_edit"][w].float()).mean().item())
            s_l = float((c_full @ stats["K_lv1"][w].float()).mean().item())
            s_d = float((c_full @ stats["K_dist"][w].float()).mean().item())
            diag[w] = {
                "dW_frob": round(float(dW.norm().item()), 5),
                "retained_eng_energy": round(self.ret_eng[w], 4),
                "eng_null_leak": round(leak, 7),
                "mean_proj_edit": round(s_e, 3),
                "mean_proj_lv1": round(s_l, 3),
                "mean_proj_dist": round(s_d, 3),
                "selectivity_ratio": round(s_e / (max(abs(s_l), abs(s_d)) + 1e-6), 3),
            }
        return deltas, diag

    def build_norm_preserving_householder_deltas(
        self,
        stash: WeightStash,
        stats: dict[str, Any],
        *,
        v_target: torch.Tensor,
        theta_frac: float = 1.0,
        lambda_neg: float = 12.0,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Target-Aligned EXACT Norm-Preserving Householder / 2D Givens Rotation (`||W'||_F == ||W||_F`!):
        Along the unit Joint-`K_0` whitened trigger direction `c_hat` (strictly inside `P_eng`!),
        rotates `y_0 = W c_hat` in the exact 2D plane `span(y_0, v_target)` toward `+v_target` by angle
        `theta = theta_frac * angle(y_0, v_target)` (when `theta_frac=1.0`, this is an EXACT Householder
        reflection `H = I - 2 u_bis u_bis^T` mapping `u_1 -> v_target` with `0.00e+00` Frobenius norm change!)."""
        v = v_target.float()
        v = v / (v.norm() + 1e-12)
        deltas: dict[str, torch.Tensor] = {}
        diag: dict[str, Any] = {}

        for w in self.params:
            W_base = stash.orig_cpu[w].float()  # immutable exp7 base weights!
            d_in = int(W_base.shape[1])
            c_sub = self.get_normalized_trigger(w, lambda_neg=lambda_neg)
            c_unit_sub = c_sub / (c_sub.norm() + 1e-12)
            mask = self.col_masks.get(w)
            c_full = torch.zeros(d_in, dtype=torch.float32)
            if mask is not None and int(mask.sum().item()) < d_in:
                c_full[mask] = c_unit_sub
            else:
                c_full = c_unit_sub

            y0 = W_base @ c_full  # [2048]
            y0_norm = float(y0.norm().item())
            u1 = y0 / (y0_norm + 1e-12)
            cos_a = max(-1.0, min(1.0, float(torch.dot(u1, v).item())))
            ang = math.acos(cos_a)
            # Orthogonal component u2 in span(u1, v)
            u2_raw = v - cos_a * u1
            u2 = u2_raw / (u2_raw.norm() + 1e-12)
            th = float(theta_frac) * ang
            # Exact rotated vector y_new = y0_norm * (cos(th)*u1 + sin(th)*u2) => ||y_new|| == ||y0||!
            # And since W = W(I - c c^T) + y0 c^T is orthogonal, ||W + (y_new - y0) c^T||_F == ||W||_F EXACTLY!
            dy = y0_norm * ((math.cos(th) - 1.0) * u1 + math.sin(th) * u2)
            dW = dy.unsqueeze(1) @ c_full.unsqueeze(0)
            deltas[w] = dW.contiguous()

            frob_before = float(W_base.norm().item())
            frob_after = float((W_base + dW).norm().item())
            proj_e = float(((v @ dW) @ stats["K_edit"][w].float()).mean().item())
            proj_l = float(((v @ dW) @ stats["K_lv1"][w].float()).mean().item())
            proj_d = float(((v @ dW) @ stats["K_dist"][w].float()).mean().item())
            diag[w] = {
                "theta_frac": theta_frac,
                "angle_deg": round(math.degrees(th), 2),
                "dW_frob": round(float(dW.norm().item()), 5),
                "weight_frob_diff": round(abs(frob_after - frob_before), 7),
                "mean_v_shift_edit": round(proj_e, 3),
                "mean_v_shift_lv1": round(proj_l, 3),
                "mean_v_shift_dist": round(proj_d, 3),
            }
        return deltas, diag


def make_fast_rank1_joint_k0_random_control(
    d_primary: dict[str, torch.Tensor],
    stats: dict[str, Any],
    col_masks: dict[str, torch.Tensor] | None,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Exact rank-1, Frobenius-norm-matched, head-sparsity-matched, Joint-K_0-projected random control
    computed directly in factored form `u @ c_rand^T` in < 0.2s on CPU (zero `[2048, 6144]` SVD!)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out: dict[str, torch.Tensor] = {}
    masks = col_masks or {}

    for w, dW in sorted(d_primary.items()):
        target_norm = float(dW.float().norm().item())
        d_out, d_in = int(dW.shape[0]), int(dW.shape[1])
        if target_norm <= 1e-12:
            out[w] = torch.zeros_like(dW, dtype=torch.float32)
            continue
        mask = masks.get(w)
        # Build trace-normalized Joint K_0 basis lazily ONLY for this module!
        X_e = stats["X_eng"][w].float()
        C_b = stats["C_bal"][w].float()
        if mask is not None and int(mask.sum().item()) < d_in:
            idx = mask
            n_act = int(idx.sum().item())
            Xe_s = X_e[:, idx]
            Ce_s = (Xe_s.T @ Xe_s) / max(1, int(Xe_s.shape[0]))
            Cb_s = C_b[idx][:, idx]
            C_j = Ce_s / (float(torch.trace(Ce_s).item()) + 1e-12) + Cb_s / (float(torch.trace(Cb_s).item()) + 1e-12)
            evals, evecs = torch.linalg.eigh(C_j.double())
            evals = torch.clamp(evals.flip(0), min=0.0)
            evecs = evecs.flip(1)
            cum = torch.cumsum(evals, dim=0) / (float(evals.sum().item()) + 1e-12)
            m = max(1, min(int(torch.searchsorted(cum, torch.tensor(0.90, dtype=torch.float64)).item()) + 1, n_act // 2))
            U_j = evecs[:, :m].float()
            c_r = torch.randn(n_act, generator=gen, dtype=torch.float32)
            c_r = c_r - U_j @ (U_j.T @ c_r)
            c_r = c_r / (c_r.norm() + 1e-12)
            u_r = torch.randn(d_out, generator=gen, dtype=torch.float32)
            u_r = u_r / (u_r.norm() + 1e-12)
            R = torch.zeros((d_out, d_in), dtype=torch.float32)
            R[:, idx] = (target_norm * u_r).unsqueeze(1) @ c_r.unsqueeze(0)
        else:
            # For full `d_in` (incl. 6144 MLP): project orthogonal to exact English `U_eng` + top-128 Balatro dirs!
            U_e = dual_gram_basis(X_e, tau_energy=0.90, max_frac=0.40)
            # Fast randomized top-128 subspace of C_bal (0.05s instead of 14s full 6144 eigh!)
            omega = torch.randn((d_in, 160), generator=gen, dtype=torch.float32)
            Qb, _ = torch.linalg.qr(C_b @ omega, mode="reduced")
            U_j, _ = torch.linalg.qr(torch.cat([U_e, Qb[:, :128]], dim=1), mode="reduced")
            c_r = torch.randn(d_in, generator=gen, dtype=torch.float32)
            c_r = c_r - U_j @ (U_j.T @ c_r)
            c_r = c_r / (c_r.norm() + 1e-12)
            u_r = torch.randn(d_out, generator=gen, dtype=torch.float32)
            u_r = u_r / (u_r.norm() + 1e-12)
            R = (target_norm * u_r).unsqueeze(1) @ c_r.unsqueeze(0)
        out[w] = R.contiguous()
    return out


# ---------------------------------------------------------------------------
# Fast Forward-Pass Stage 3C-1 Screen (Logit-Flip Rate + HeldOutDevKL16!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fast_forward_screen(
    model: Any,
    tok: Any,
    val_conflict_20: list[dict[str, Any]],
    val_dist_10: list[dict[str, Any]],
    dev_kl16: HeldOutDevKL16,
    base_dev_kl_vs_stock: float,
    tok_two: int,
    tok_flush: int,
    device: str,
    *,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """~4-second exact forward-pass screen measuring:
      - `tp5_flip_rate`: fraction of `val_20 (tp_lv5)` where `logit(Two) > logit(Flush)` at `{"hand":"`
      - `lv1_keep_rate`: fraction of `val_20 (lv1)` where `logit(Flush) > logit(Two)`
      - `dist_keep_rate`: fraction of `val_dist_10 (tp_lv5)` where `logit(Flush) > logit(Two)`
      - `dev_kl_16`: exact KL vs stock on held-out `ENG_DEV_KL_SENTENCES` (disjoint from `X_eng` & Gate 64!)"""
    model.eval()
    w_diff = (model.lm_head.weight[tok_two].float() - model.lm_head.weight[tok_flush].float())

    def _batch_margins(rows_in: list[dict[str, Any]], pmode: str) -> list[float]:
        id_lists = [_decision_prefix_ids(tok, r, pmode) for r in rows_in]
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        margins: list[float] = []
        for i in range(0, len(id_lists), 8):
            chunk = id_lists[i : i + 8]
            ml = max(len(x) for x in chunk)
            inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long)
            msk = torch.zeros((len(chunk), ml), dtype=torch.long)
            for b, seq in enumerate(chunk):
                L = len(seq)
                inp[b, ml - L :] = torch.tensor(seq, dtype=torch.long)
                msk[b, ml - L :] = 1
            tg0 = time.perf_counter()
            out = model.model(input_ids=inp.to(device), attention_mask=msk.to(device), use_cache=False, return_dict=True)
            h_last = out.last_hidden_state[:, -1, :].float()
            ms = (h_last @ w_diff).detach().cpu().tolist()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.01)
            margins.extend(ms)
        return margins

    m_tp5 = _batch_margins(val_conflict_20, "tp_lv5")
    m_lv1 = _batch_margins(val_conflict_20, "lv1")
    m_dst = _batch_margins(val_dist_10, "tp_lv5")
    dkl_stock, dkl_parent = dev_kl16.eval_dual_kl(model)
    delta_kl_stock = round(dkl_stock - base_dev_kl_vs_stock, 6)

    tp5_r = sum(x > 0 for x in m_tp5) / max(1, len(m_tp5))
    lv1_r = sum(x < 0 for x in m_lv1) / max(1, len(m_lv1))
    dst_r = sum(x < 0 for x in m_dst) / max(1, len(m_dst))
    # Gate feasibility cleanly on incremental surgery drift (immune to 16-sentence baseline offset!)
    feasible = bool(dkl_parent < 0.0015 and delta_kl_stock <= 0.00035)
    screen_sc = round(
        0.50 * tp5_r + 0.25 * lv1_r + 0.25 * dst_r
        - 2.0 * max(0.0, 0.90 - lv1_r) - 2.0 * max(0.0, 0.80 - dst_r)
        - (5.0 if not feasible else 0.0),
        4,
    )
    return {
        "tp5_logit_flip_rate": round(tp5_r, 4),
        "lv1_logit_keep_rate": round(lv1_r, 4),
        "dist_logit_keep_rate": round(dst_r, 4),
        "mean_margin_tp5": round(float(np.mean(m_tp5)), 3),
        "mean_margin_lv1": round(float(np.mean(m_lv1)), 3),
        "mean_margin_dist": round(float(np.mean(m_dst)), 3),
        "dev_kl_vs_stock": dkl_stock,
        "dev_kl_vs_parent": dkl_parent,
        "delta_dev_kl_vs_stock": delta_kl_stock,
        "kl_feasible": feasible,
        "screen_score": screen_sc,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default="checkpoints/mechinterp_blind_gym/exp7_chain_true100")
    ap.add_argument("--out-dir", default="results/mechinterp_blind_gym/wsp_stage3")
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    args = ap.parse_args()

    t_start = time.perf_counter()
    apply_low_resource_limits(vram_fraction=0.72)
    out_dir = Path(args.out_dir)
    val_cache = out_dir / "val_arm_cache"
    cold_cache = out_dir / "cold_arm_cache"
    val_cache.mkdir(parents=True, exist_ok=True)
    cold_cache.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dev_conflict_60 = load_jsonl(DATA_DIR / "planet_conflict_dev_60.jsonl")
    dev_dist_30 = load_jsonl(DATA_DIR / "planet_distractor_dev_30.jsonl")
    dev_all13_260 = load_jsonl(DATA_DIR / "all13_wsp_dev_260.jsonl")
    cold_conflict_100 = load_jsonl(DATA_DIR / "planet_conflict_cold_100.jsonl")
    cold_dist_40 = load_jsonl(DATA_DIR / "planet_distractor_cold_40.jsonl")
    cold_all13_260 = load_jsonl(DATA_DIR / "all13_wsp_cold_260.jsonl")

    fit_conflict_40 = dev_conflict_60[:40]
    val_conflict_20 = dev_conflict_60[40:]
    fit_dist_20 = dev_dist_30[:20]
    val_dist_10 = dev_dist_30[20:]
    by_ht: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dev_all13_260:
        by_ht[r["best_hand_type"]].append(r)
    dev_all13_52 = [r for ht in sorted(by_ht) for r in by_ht[ht][:4]]
    dev_tp_20 = list(by_ht["Two Pair"])

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B",
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)
    model.eval()

    # Build stock Kill Gate 64 + Held-Out Dev KL 16 BEFORE merging Stage 1's Kill-Gate-repaired parent!
    print("[stage3] Building stock English-64 Kill Gate + Held-Out Dev KL-16 proxy...", flush=True)
    kill_gate_stock = EnglishKillGate64(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
    dev_kl16 = HeldOutDevKL16(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)

    # Chain Stage 1 -> Stage 3: merge `causal_drop4_fullrank` (pruning L01/L02/L05/L17 -> 260/260 cold,
    # KL=0.00980 < 0.01, 4G=PASS!) as our clean parent base!
    factors_exp7 = extract_lora_factors(args.adapter_dir)
    parent_deltas = {
        k: lora_factor_svd_denoise(v["A"], v["B"], v["scale"])[0]
        for k, v in factors_exp7.items()
        if int(v["layer"]) not in STAGE1_PRUNED_PARENT_LAYERS
    }
    tmp_stash = WeightStash(model, list(parent_deltas.keys()))
    tmp_stash.apply_deltas_from_base(parent_deltas)
    del tmp_stash, parent_deltas, factors_exp7
    gc.collect()

    print(f"[stage3] Chained Stage 1 parent (`causal_drop4_fullrank`, pruned={sorted(STAGE1_PRUNED_PARENT_LAYERS)}). Caching parent KL references...", flush=True)
    kill_gate_parent = EnglishKillGate64(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
    base_dev_kl_vs_stock = dev_kl16.cache_parent(model)
    print(f"[stage3] Parent dev_kl_vs_stock = {base_dev_kl_vs_stock:.6f}", flush=True)

    all_editable = sorted(set(ATTN_TARGET_PARAMS + ATTN_UNLOC_PARAMS + MLP_TARGET_PARAMS + MLP_UNLOC_PARAMS))
    stash = WeightStash(model, all_editable)

    # Step 3A: Pre-Edit Diagnostic & Forced-Prefix Oracle Gate!
    diag_file = out_dir / "pre_edit_diagnostic.json"
    if diag_file.exists():
        pre_diag = json.loads(diag_file.read_text(encoding="utf-8"))
        print(f"[stage3-3A] Resumed pre_edit_diagnostic.json: {pre_diag['forced_prefix_oracle']}", flush=True)
    else:
        print("[stage3-3A] Running Forced-Prefix Oracle & baseline diagnostic on dev conflict/distractor...", flush=True)
        oracle_res = run_forced_prefix_oracle_check(
            model, tok, dev_conflict_60[:30], device, batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio
        )
        b_tp5, _ = eval_planet_greedy(model, tok, val_conflict_20, device, planet_mode="tp_lv5", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        b_lv1, _ = eval_planet_greedy(model, tok, val_conflict_20, device, planet_mode="lv1", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        b_dst, _ = eval_planet_greedy(model, tok, val_dist_10, device, planet_mode="tp_lv5", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        b_kl_s, b_kl_p = dev_kl16.eval_dual_kl(model)
        pre_diag = {
            "parent_model": f"exp7_causal_drop4_fullrank (pruned={sorted(STAGE1_PRUNED_PARENT_LAYERS)})",
            "forced_prefix_oracle": oracle_res,
            "unedited_dev_kl_vs_stock": b_kl_s,
            "unedited_dev_kl_vs_parent": b_kl_p,
            "unedited_val20_tp_lv5": b_tp5,
            "unedited_val20_lv1": b_lv1,
            "unedited_val10_dist_tp_lv5": b_dst,
        }
        diag_file.write_text(json.dumps(pre_diag, indent=2), encoding="utf-8")
        print(
            f"[stage3-3A] Forced-'Two' Oracle e2e={oracle_res['forced_two_exact_e2e_rate']:.4f} | "
            f"Unedited val20: tp_lv5={b_tp5['exact_end_to_end_rate']:.3f}, lv1={b_lv1['exact_end_to_end_rate']:.3f}, "
            f"dist={b_dst['exact_end_to_end_rate']:.3f}, devKL_stock={b_kl_s:.5f}",
            flush=True,
        )

    assert pre_diag["forced_prefix_oracle"]["forced_two_exact_e2e_rate"] >= 0.50, (
        f"Forced-'Two' oracle too low ({pre_diag['forced_prefix_oracle']}); single-token arbitration flip insufficient!"
    )

    # Step 3B: Lean-RAM activation & covariance capture!
    print(f"[stage3-3B] Capturing lean-RAM activations & covariances across {len(all_editable)} matrices...", flush=True)
    stats = capture_stage3_statistics(
        model, tok, all_editable, fit_conflict_40, fit_dist_20, dev_all13_52, dev_tp_20, device,
        duty_sleep_ratio=args.duty_sleep_ratio,
    )
    print(
        f"[stage3-3B] Base margin={stats['base_mean_two_minus_flush_margin']} (min={stats['base_min_two_minus_flush_margin']}), "
        f"rms_pre={stats['rms_pre_mean']}, v_eff_norm={stats['v_eff_norm']}, calibrated alpha_1x={stats['alpha_unit_total']}",
        flush=True,
    )

    loc_masks = {
        f"model.layers.{li}.self_attn.o_proj.weight": build_head_col_mask(2048, hlist)
        for li, hlist in STAGE1_TOP_ARB_HEADS.items()
    }
    unloc_masks = {
        f"model.layers.{li}.self_attn.o_proj.weight": build_head_col_mask(2048, hlist)
        for li, hlist in STAGE1_BOT_ARB_HEADS.items()
    }

    print("[stage3-3C] Precomputing hoisted Cholesky trigger caches (Attn localized & MLP down_proj)...", flush=True)
    tc_attn = FamilyTriggerCache(stats, ATTN_TARGET_PARAMS, col_masks=loc_masks, lambda_bal=2.0, eps_ridge=0.05)
    tc_mlp = FamilyTriggerCache(stats, MLP_TARGET_PARAMS, col_masks=None, lambda_bal=2.0, eps_ridge=0.05)

    # Calibrated alpha grid expressed in exact multiples of `alpha_unit_total` (1.0x = exact margin threshold!)
    a_base = max(5.0, float(stats["alpha_unit_total"]))
    cand_builders: list[tuple[str, str, dict[str, Any], Any]] = []
    for fam_tag, tc in (("attn_loc", tc_attn), ("mlp_down", tc_mlp)):
        for v_name, v_vec in (("unemb", stats["v_unembed"]), ("cf", stats["v_cf"])):
            for mult in (1.4, 2.0, 2.8, 4.0):
                for ln in (4.0, 12.0, 30.0):
                    a_tot = round(a_base * mult, 3)
                    cname = f"{fam_tag}_{v_name}_m{str(mult).replace('.', 'p')}_ln{int(ln)}"
                    meta_c = {"fam": fam_tag, "v": v_name, "mult": mult, "a_tot": a_tot, "ln": ln}
                    cand_builders.append((
                        cname, fam_tag, meta_c,
                        lambda t=tc, vv=v_vec, at=a_tot, l=ln: t.build_alphaedit_deltas(stats, v_target=vv, alpha_total=at, lambda_neg=l),
                    ))
    # Target-Aligned EXACT Norm-Preserving Householder / Givens Rotation candidates (Attn & MLP!)
    for fam_sub, tc in (("hh_attn", tc_attn), ("hh_mlp", tc_mlp)):
        for v_name, v_vec in (("unemb", stats["v_unembed"]), ("cf", stats["v_cf"])):
            for tf in (0.5, 1.0):
                for ln in (12.0, 30.0):
                    cname = f"{fam_sub}_{v_name}_th{str(tf).replace('.', 'p')}_ln{int(ln)}"
                    meta_c = {"fam": "householder", "sub": fam_sub, "v": v_name, "tf": tf, "ln": ln}
                    cand_builders.append((
                        cname, "householder", meta_c,
                        lambda t=tc, vv=v_vec, f=tf, l=ln: t.build_norm_preserving_householder_deltas(stash, stats, v_target=vv, theta_frac=f, lambda_neg=l),
                    ))

    # Stage 3C-1: Fast Forward-Pass Screen across ALL candidates (~3 min total!)
    print(f"[stage3-3C1] Fast forward-pass screening {len(cand_builders)} closed-form candidates + Dev KL-16...", flush=True)
    screen_results: dict[str, Any] = {}
    builder_map = {n: (fam, meta_c, fn) for n, fam, meta_c, fn in cand_builders}
    for cname, fam, meta_c, fn in cand_builders:
        deltas, diag = fn()
        stash.apply_deltas_from_base(deltas)
        sc = fast_forward_screen(
            model, tok, val_conflict_20, val_dist_10, dev_kl16, base_dev_kl_vs_stock,
            stats["tok_two"], stats["tok_flush"], device, duty_sleep_ratio=args.duty_sleep_ratio,
        )
        screen_results[cname] = {"family": fam, "meta": meta_c, "screen": sc, "diag": diag}
        if sc["tp5_logit_flip_rate"] >= 0.50 or fam == "householder":
            print(
                f"  [SCR {cname:32s}] sc={sc['screen_score']:+.3f} tp5={sc['tp5_logit_flip_rate']:.2f} "
                f"lv1={sc['lv1_logit_keep_rate']:.2f} dist={sc['dist_logit_keep_rate']:.2f} "
                f"dKLp={sc['dev_kl_vs_parent']:.5f} dKLs={sc['delta_dev_kl_vs_stock']:+.5f} feas={sc['kl_feasible']}",
                flush=True,
            )
    (out_dir / "stage3c1_screen.json").write_text(json.dumps(screen_results, indent=2), encoding="utf-8")

    # Stage 3C-2: End-to-End Greedy Validation ONLY on top-3 candidates per family (`<= 9` arms total -> ~12 min!)
    shortlist: list[str] = []
    for fam in ("attn_loc", "mlp_down", "householder"):
        fam_cands = [n for n, f, _, _ in cand_builders if f == fam]
        fam_cands.sort(key=lambda k: (
            int(screen_results[k]["screen"]["kl_feasible"]),
            screen_results[k]["screen"]["screen_score"],
            -screen_results[k]["screen"]["dev_kl_vs_parent"],
        ), reverse=True)
        shortlist.extend(fam_cands[:3])

    val_results: dict[str, Any] = {}
    print(f"[stage3-3C2] Running end-to-end greedy validation on top {len(shortlist)} shortlisted candidates...", flush=True)
    for cname in shortlist:
        fam, meta_c, fn = builder_map[cname]
        sig = spec_sig({"c": cname, "meta": meta_c, "heads": STAGE1_TOP_ARB_HEADS, "a1x": stats["alpha_unit_total"], "parent": sorted(STAGE1_PRUNED_PARENT_LAYERS)})
        cfile = val_cache / f"{cname}.json"
        if cfile.exists():
            obj = json.loads(cfile.read_text(encoding="utf-8"))
            if obj.get("spec_sig") == sig:
                val_results[cname] = obj["summary"]
                s = obj["summary"]
                print(f"  [VAL-RESUME {cname:32s}] joint={s['val_joint_score']:+.3f} tp5={s['val20_tp_lv5']['exact_end_to_end_rate']:.2f}", flush=True)
                continue
        deltas, diag = fn()
        stash.apply_deltas_from_base(deltas)
        s_tp5, _ = eval_planet_greedy(model, tok, val_conflict_20, device, planet_mode="tp_lv5", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        s_lv1, _ = eval_planet_greedy(model, tok, val_conflict_20, device, planet_mode="lv1", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        s_dst, _ = eval_planet_greedy(model, tok, val_dist_10, device, planet_mode="tp_lv5", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        sc_info = screen_results[cname]["screen"]
        kl_ok = bool(sc_info["kl_feasible"] and s_tp5["legal_rate"] >= 0.95 and s_lv1["legal_rate"] >= 0.95)
        joint_sc = round(
            0.50 * s_tp5["exact_end_to_end_rate"] + 0.25 * s_lv1["exact_end_to_end_rate"] + 0.25 * s_dst["exact_end_to_end_rate"]
            - 2.0 * max(0.0, 0.90 - s_lv1["exact_end_to_end_rate"]) - 2.0 * max(0.0, 0.80 - s_dst["exact_end_to_end_rate"])
            - (5.0 if not kl_ok else 0.0),
            4,
        )
        summ = {
            "family": fam, "meta": meta_c, "solver_diag": diag,
            "dev_kl_vs_stock": sc_info["dev_kl_vs_stock"],
            "dev_kl_vs_parent": sc_info["dev_kl_vs_parent"],
            "delta_dev_kl_vs_stock": sc_info["delta_dev_kl_vs_stock"],
            "kl_feasible": kl_ok,
            "val20_tp_lv5": s_tp5, "val20_lv1": s_lv1, "val10_dist": s_dst, "val_joint_score": joint_sc,
        }
        cfile.write_text(json.dumps({"spec_sig": sig, "summary": summ}, indent=2), encoding="utf-8")
        val_results[cname] = summ
        print(
            f"  [VAL {cname:32s}] joint={joint_sc:+.3f} | tp5={s_tp5['exact_end_to_end_rate']:.2f} "
            f"lv1={s_lv1['exact_end_to_end_rate']:.2f} dist={s_dst['exact_end_to_end_rate']:.2f} "
            f"dKLp={sc_info['dev_kl_vs_parent']:.5f} feas={kl_ok}",
            flush=True,
        )

    best_attn_name = max([n for n in shortlist if builder_map[n][0] == "attn_loc"], key=lambda k: val_results[k]["val_joint_score"])
    best_mlp_name = max([n for n in shortlist if builder_map[n][0] == "mlp_down"], key=lambda k: val_results[k]["val_joint_score"])
    best_hh_name = max([n for n in shortlist if builder_map[n][0] == "householder"], key=lambda k: val_results[k]["val_joint_score"])
    primary_winner_name = max((best_attn_name, best_mlp_name, best_hh_name), key=lambda k: val_results[k]["val_joint_score"])
    print(f"[stage3-VAL] Winners: attn={best_attn_name}, mlp={best_mlp_name}, hh={best_hh_name} | PRIMARY={primary_winner_name}", flush=True)

    # Build final winning deltas + ablations + apples-to-apples unlocalized control + 3 fast rank-1 controls!
    d_best_attn, diag_attn = builder_map[best_attn_name][2]()
    d_best_mlp, diag_mlp = builder_map[best_mlp_name][2]()
    d_best_hh, diag_hh = builder_map[best_hh_name][2]()
    d_primary = {best_attn_name: d_best_attn, best_mlp_name: d_best_mlp, best_hh_name: d_best_hh}[primary_winner_name]
    prim_fam = builder_map[primary_winner_name][0]
    prim_meta = builder_map[primary_winner_name][1]

    # English-only P_null ablation matched to primary family (lambda_neg=0, lambda_bal=0 -> reproduces Block C trap!)
    if prim_fam == "mlp_down" or prim_meta.get("sub") == "hh_mlp":
        m_ref = builder_map[best_mlp_name][1]
        v_ref = stats["v_unembed"] if m_ref["v"] == "unemb" else stats["v_cf"]
        d_eng_only, diag_eng_only = tc_mlp.build_alphaedit_deltas(
            stats, v_target=v_ref, alpha_total=m_ref["a_tot"], lambda_neg=0.0, lambda_bal=0.0,
        )
        tc_attn.Cb_p.clear()
        tc_mlp.Cb_p.clear()
        gc.collect()
        # Apples-to-apples early-layer unlocalized MLP control (`L00..L05`!)
        tc_unloc = FamilyTriggerCache(stats, MLP_UNLOC_PARAMS, col_masks=None, lambda_bal=2.0, eps_ridge=0.05)
        d_unloc, diag_unloc = tc_unloc.build_alphaedit_deltas(
            stats, v_target=v_ref, alpha_total=m_ref["a_tot"], lambda_neg=m_ref["ln"],
        )
        unloc_label = "ctrl_unlocalized_early_mlp"
        prim_masks = None
    else:
        m_ref = builder_map[best_attn_name][1]
        v_ref = stats["v_unembed"] if m_ref["v"] == "unemb" else stats["v_cf"]
        d_eng_only, diag_eng_only = tc_attn.build_alphaedit_deltas(
            stats, v_target=v_ref, alpha_total=m_ref["a_tot"], lambda_neg=0.0, lambda_bal=0.0,
        )
        tc_attn.Cb_p.clear()
        tc_mlp.Cb_p.clear()
        gc.collect()
        tc_unloc = FamilyTriggerCache(stats, ATTN_UNLOC_PARAMS, col_masks=unloc_masks, lambda_bal=2.0, eps_ridge=0.05)
        d_unloc, diag_unloc = tc_unloc.build_alphaedit_deltas(
            stats, v_target=v_ref, alpha_total=m_ref["a_tot"], lambda_neg=m_ref["ln"],
        )
        unloc_label = "ctrl_unlocalized_bot_heads"
        prim_masks = loc_masks

    # Build 3 fast rank-1 sparsity- & Joint-K_0-matched random controls BEFORE freeing `stats`!
    rand_controls: list[tuple[str, dict[str, torch.Tensor], dict[str, Any]]] = []
    for rseed in (101, 102, 103):
        d_r = make_fast_rank1_joint_k0_random_control(d_primary, stats, prim_masks, seed=rseed)
        rand_controls.append((f"ctrl_rand_joint_k0_s{rseed}", d_r, {"type": "rand_joint_k0", "matched_to": primary_winner_name, "seed": rseed}))

    # Free heavy covariances & trigger caches cleanly before long cold evals!
    del tc_attn, tc_mlp, tc_unloc, stats
    gc.collect()

    cold_arms: list[tuple[str, dict[str, torch.Tensor], dict[str, Any]]] = [
        ("exp7_unedited", {}, {"type": "baseline"}),
        (f"joint_k0_attn__{best_attn_name}", d_best_attn, {"type": "joint_k0_attn", "diag": diag_attn}),
        (f"joint_k0_mlp__{best_mlp_name}", d_best_mlp, {"type": "joint_k0_mlp", "diag": diag_mlp}),
        (f"householder__{best_hh_name}", d_best_hh, {"type": "householder", "diag": diag_hh}),
        ("ablation_english_only_pnull", d_eng_only, {"type": "ablation_eng_only", "diag": diag_eng_only}),
        (unloc_label, d_unloc, {"type": "ctrl_unlocalized", "diag": diag_unloc}),
    ] + rand_controls

    # Step 3D: Single Quarantined Cold Evaluation!
    cold_results: dict[str, Any] = {}
    cold_tp5_bools: dict[str, list[bool]] = {}
    cold_lv1_bools: dict[str, list[bool]] = {}
    cold_dist_bools: dict[str, list[bool]] = {}
    cold_all13_bools: dict[str, list[bool]] = {}

    print(f"[stage3-COLD] Evaluating {len(cold_arms)} locked arms ONCE on quarantined cold splits + English-64...", flush=True)
    for arm_name, d_map, meta in cold_arms:
        sig = spec_sig({
            "arm": arm_name, "pw": primary_winner_name,
            "parent": sorted(STAGE1_PRUNED_PARENT_LAYERS),
            "frob": round(sum(float(v.norm().item()) for v in d_map.values()), 4),
        })
        cfile = cold_cache / f"{arm_name}.json"
        if cfile.exists():
            obj = json.loads(cfile.read_text(encoding="utf-8"))
            if obj.get("spec_sig") == sig:
                cold_results[arm_name] = obj["summary"]
                cold_tp5_bools[arm_name] = [bool(r["exact_end_to_end"]) for r in obj["recs_tp5"]]
                cold_lv1_bools[arm_name] = [bool(r["exact_end_to_end"]) for r in obj["recs_lv1"]]
                cold_dist_bools[arm_name] = [bool(r["exact_end_to_end"]) for r in obj["recs_dist"]]
                cold_all13_bools[arm_name] = [bool(r["exact_opt_score"]) for r in obj["recs_all13"]]
                print(f"  [COLD-RESUME {arm_name:36s}] tp5={obj['summary']['cold100_tp_lv5']['exact_end_to_end_rate']:.3f}", flush=True)
                continue

        if d_map:
            stash.apply_deltas_from_base(d_map)
        else:
            stash.restore_all()

        s_tp5, recs_tp5 = eval_planet_greedy(model, tok, cold_conflict_100, device, planet_mode="tp_lv5", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        s_lv1, recs_lv1 = eval_planet_greedy(model, tok, cold_conflict_100, device, planet_mode="lv1", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        s_dst, recs_dst = eval_planet_greedy(model, tok, cold_dist_40, device, planet_mode="tp_lv5", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        s_a13, recs_a13 = evaluate_all13_greedy(model, tok, cold_all13_260, device, format_mode="sort_chain", batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio)
        kg_stock = kill_gate_stock.evaluate(model)
        kg_parent = kill_gate_parent.evaluate(model)

        all_legal_ok = (
            s_a13["legal_rate"] >= 0.99 and s_tp5["legal_rate"] >= 0.99
            and s_lv1["legal_rate"] >= 0.99 and s_dst["legal_rate"] >= 0.975
        )
        summ = {
            "meta": meta,
            "cold100_tp_lv5": s_tp5,
            "cold100_lv1": s_lv1,
            "cold40_dist_tp_lv5": s_dst,
            "cold260_all13": s_a13,
            "english_kill_gate_64": kg_stock,
            "english_incremental_vs_parent_64": kg_parent,
            "passes_4part_kill_gate": bool(kg_stock["pass_kl_001"] and kg_stock["pass_ppl_103"] and kg_stock["pass_top1_95"] and all_legal_ok),
            "passes_incremental_surgery_gate": bool(kg_parent["kl_vs_stock"] < 0.002 and kg_parent["pass_ppl_103"] and all_legal_ok),
        }
        cfile.write_text(
            json.dumps({
                "spec_sig": sig, "summary": summ,
                "recs_tp5": recs_tp5, "recs_lv1": recs_lv1, "recs_dist": recs_dst, "recs_all13": recs_a13,
            }, indent=2),
            encoding="utf-8",
        )
        cold_results[arm_name] = summ
        cold_tp5_bools[arm_name] = [bool(r["exact_end_to_end"]) for r in recs_tp5]
        cold_lv1_bools[arm_name] = [bool(r["exact_end_to_end"]) for r in recs_lv1]
        cold_dist_bools[arm_name] = [bool(r["exact_end_to_end"]) for r in recs_dst]
        cold_all13_bools[arm_name] = [bool(r["exact_opt_score"]) for r in recs_a13]
        print(
            f"  [COLD {arm_name:36s}] tp5={s_tp5['exact_end_to_end_count']}/100 ({s_tp5['exact_end_to_end_rate']:.3f}) "
            f"lv1={s_lv1['exact_end_to_end_count']}/100 dist={s_dst['exact_end_to_end_count']}/40 "
            f"all13={s_a13['exact_opt_score_count']}/260 KLs={kg_stock['kl_vs_stock']:.5f} KLp={kg_parent['kl_vs_stock']:.5f} "
            f"PPL_r={kg_stock['ppl_ratio']:.4f} 4G={summ['passes_4part_kill_gate']}",
            flush=True,
        )

    pw_key = next(k for k in cold_results if k.endswith(f"__{primary_winner_name}"))
    paired_stats: dict[str, Any] = {}
    for ref in ("exp7_unedited", "ablation_english_only_pnull", unloc_label, "ctrl_rand_joint_k0_s101", "ctrl_rand_joint_k0_s102", "ctrl_rand_joint_k0_s103"):
        if ref in cold_results:
            paired_stats[f"{pw_key}_vs_{ref}"] = {
                "cold100_tp_lv5_e2e": {**exact_mcnemar(cold_tp5_bools[ref], cold_tp5_bools[pw_key]), "ci95": list(paired_bootstrap_ci(cold_tp5_bools[ref], cold_tp5_bools[pw_key]))},
                "cold100_lv1_e2e": {**exact_mcnemar(cold_lv1_bools[ref], cold_lv1_bools[pw_key]), "ci95": list(paired_bootstrap_ci(cold_lv1_bools[ref], cold_lv1_bools[pw_key]))},
                "cold40_dist_e2e": {**exact_mcnemar(cold_dist_bools[ref], cold_dist_bools[pw_key]), "ci95": list(paired_bootstrap_ci(cold_dist_bools[ref], cold_dist_bools[pw_key]))},
                "cold260_all13_opt": {**exact_mcnemar(cold_all13_bools[ref], cold_all13_bools[pw_key]), "ci95": list(paired_bootstrap_ci(cold_all13_bools[ref], cold_all13_bools[pw_key]))},
            }

    stash.restore_all()
    summary = {
        "config": vars(args),
        "wall_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "pre_edit_diagnostic": pre_diag,
        "selected_on_val": {
            "best_attn_name": best_attn_name,
            "best_mlp_name": best_mlp_name,
            "best_hh_name": best_hh_name,
            "primary_winner_name": primary_winner_name,
        },
        "val_selection": val_results,
        "cold_final": cold_results,
        "paired_statistics_cold": paired_stats,
    }
    (out_dir / "stage3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage3] COMPLETE in {summary['wall_min']} min! Saved -> {out_dir / 'stage3_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
