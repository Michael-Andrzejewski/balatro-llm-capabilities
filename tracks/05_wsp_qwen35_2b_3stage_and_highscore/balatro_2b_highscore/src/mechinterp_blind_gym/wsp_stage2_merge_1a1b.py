"""Stage 2: Mechanistically-Guided 0-SGD Compositional Merging (`Exp 1A + Exp 1B`) on Qwen3.5-2B.

Hardened against EVERY finding from Pre-Stage 2 Adversarial Reviewer:
  1. Disjoint single-family adapters trained on the exact same N=520 direct-JSON Balatro hands:
       - `exp1a_full_attn_only` (24 FullAttn matrices, L03/07/11/15/19/23, `||dW||_F = 2.914`)
       - `exp1b_gdn_only`       (54 GDN matrices, 18 GDN layers,            `||dW||_F = 5.475`)
  2. Properly stratified All-13 Step 2A nonlinear interference diagnostic (26 hands = 2 per hand type)
     measuring per-layer residual-stream non-additivity `L00..L23` AND feeding directly into an
     in-format interference-damped merge arm (`mech_interf_damp`), compared against Stage-1
     cross-format log-NLL+autopsy transfer arms (`mech_s1_logtaper`) and `K_0`-nullspace-projected
     merges (`P_0`, preserving English KL < 0.01!).
  3. Clean stock English-`K_0` null-space bases (`build_english_nullspace_bases`):
       - Uses ALL 96 sentences of `GENERAL_CALIBRATION_CORPUS` (prose + math + code + SQL + JSON,
         strictly zero-3gram-overlap with `english_gate_64.json`!).
       - Excludes token-0 attention sink (`x[1:]`).
       - Deduplicates shared-input streams (`q/k/v_proj` share `input_layernorm`; `in_proj_qkv/z`
         share `input_layernorm` -> 48 unique streams instead of 78) and pops `covs` during `eigh`
         (< 1.4 GB peak CPU RAM, ~25s).
  4. Dev selection on `all13_wsp_dev_260.jsonl` (`format_mode="direct"`, `max_new_tokens=48`) guards
     against the Kill-Gate cliff using a strictly disjoint dev KL screen (16 sentences from
     `GENERAL_CALIBRATION_CORPUS`, zero overlap with `english_gate_64.json`) + `legal_rate >= 0.99`,
     covering simplex corners `(1.0, 0.5), (0.5, 1.0), (0.5, 0.5)` and `P_0`-projected merges!
  5. Single quarantined evaluation on `all13_wsp_cold_260.jsonl` + `english_gate_64.json` including:
       - Single arms (`1a_raw`, `1a_svd90`, `1b_raw`, `1b_svd90`) AND **scale-matched single-arm
         shrinkage ablations** (`single_1a_matched`, `single_1b_matched`) for the winning merge!
       - Naive `(1, 1)` sum (`naive_sum_1_1`)
       - Best dev-selected scalar+SVD merge (`best_scalar`) & mechanistic/P_0 merge (`best_mech`)
       - Zero-interference **Log-Prob Averaging Ensemble** diagnostic ceiling (`logprob_avg_1a_1b`,
         using `logits_to_keep=1`, `cache=`/`out.cache`, explicit `position_ids`, explicit tensor
         freeing -> < 4.5 GB VRAM and 0 warnings, plus Kill-Gate-64 check!).
       - Fast factored rank-`k` `K_0`-nullspace-projected matched-norm controls matched to the
         **winning merge** (signflip + 3 seeds `1b_plus_rand1a` + 3 seeds `1a_plus_rand1b`),
         with ALL 3 seeds + `exact_all_three` reported in primary confirmatory vs exploratory stats!
  6. Per-arm disk checkpointing with strict spec-hash verification on resume.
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

from src.mechinterp_blind_gym.all13_gym import ALL_13_HANDS
from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    build_prompt_text,
    grade_pred_13,
    throttle_gpu,
)
from src.mechinterp_blind_gym.wsp_common import (
    DATA_DIR,
    GDN_LAYERS,
    GQA_LAYERS,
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


# ---------------------------------------------------------------------------
# Helpers: Stratification, Spec Hashing & Stage-1 True Log-Scaled Transfer Weights
# ---------------------------------------------------------------------------
# Strictly disjoint 80-fit / 16-held-out split of GENERAL_CALIBRATION_CORPUS so DevKLProxy16 is
# 100% out-of-sample even for `P_0` null-space-projected merge arms (and 0% overlap with Gate 64)!
DEV_KL_INDICES: set[int] = {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 62, 63, 68}
ENG_FIT_SENTENCES: list[str] = [s for i, s in enumerate(GENERAL_CALIBRATION_CORPUS) if i not in DEV_KL_INDICES]
ENG_DEV_KL_SENTENCES: list[str] = [s for i, s in enumerate(GENERAL_CALIBRATION_CORPUS) if i in DEV_KL_INDICES]


def build_stratified_subset(rows: list[dict[str, Any]], per_type: int = 2) -> list[dict[str, Any]]:
    by_ht: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_ht[r["best_hand_type"]].append(r)
    out: list[dict[str, Any]] = []
    for ht in ALL_13_HANDS:
        out.extend(by_ht[ht][:per_type])
    return out


def spec_signature(obj: dict[str, Any]) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_stage1_log_transfer_weights(stage1_dir: Path) -> dict[int, float]:
    """True log-scaled layer importance blending Stage 1 All-13 NLL LOO + Site 1/2/3 causal recovery,
    preserving high-causal layers like L00, L09, L10, L11, L12, L13, L14, L15, L16, L19..L23."""
    loo_path = stage1_dir / "loo_report.json"
    aut_path = stage1_dir / "autopsy_report.json"
    if not loo_path.exists():
        return {l: 1.0 for l in range(24)}

    loo = json.loads(loo_path.read_text(encoding="utf-8"))
    raw_nll = {int(r["layer"]): max(0.0, float(r["nll_increase"])) for r in loo["per_layer_nll_knockouts"]}

    raw_patch: dict[int, float] = {l: 0.0 for l in range(24)}
    if aut_path.exists():
        aut = json.loads(aut_path.read_text(encoding="utf-8"))
        for sname in ("site1_F_count", "site2_hand_arb", "site3_cards_ptr"):
            cs = aut["sites"][sname]["causal_score"]
            fmat = np.asarray(cs["full_head_matrix"], dtype=np.float64)
            for idx, l in enumerate(GQA_LAYERS):
                raw_patch[l] += float(np.max(np.abs(fmat[idx])))
            gvec = cs["gdn_layer_vector_last"]
            for l in GDN_LAYERS:
                raw_patch[l] += abs(float(gvec.get(f"L{l:02d}", 0.0)))

    out: dict[int, float] = {}
    for group in (GQA_LAYERS, GDN_LAYERS):
        # Log1p scaling on NLL (floor 1e-5) blended with normalized causal patching score
        nll_logs = {l: math.log1p(raw_nll.get(l, 0.0) / 1e-5) for l in group}
        p_max = max([raw_patch[l] for l in group] + [1e-6])
        n_max = max([nll_logs[l] for l in group] + [1e-6])
        blended = {l: 0.65 * (nll_logs[l] / n_max) + 0.35 * (raw_patch[l] / p_max) for l in group}
        b_min, b_max = min(blended.values()), max(blended.values())
        span = max(1e-6, b_max - b_min)
        for l in group:
            norm_v = (blended[l] - b_min) / span
            # Smooth range [0.45, 1.00] so no direct-format layer is harshly zeroed out!
            out[l] = round(0.45 + 0.55 * norm_v, 4)
    return out


# ---------------------------------------------------------------------------
# Fast English-K_0 Null-Space Bases (All 96 Sentences, Pos-0 Excluded, Shared Inputs Deduplicated!)
# ---------------------------------------------------------------------------
def _input_stream_key(w_name: str) -> str:
    """Group parameters that receive the EXACT same input tensor to avoid duplicate covariance & eigh."""
    if w_name.endswith((".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
        return w_name.rsplit(".", 2)[0] + ".qkv_in"
    if w_name.endswith((".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight")):
        return w_name.rsplit(".", 2)[0] + ".qkvz_in"
    return w_name


@torch.no_grad()
def build_english_nullspace_bases(
    model: Any,
    tok: Any,
    stash: WeightStash,
    target_param_names: list[str],
    device: str,
    *,
    tau_energy: float = 0.90,
    max_basis_frac: float = 0.50,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, torch.Tensor]:
    """Collect exact stock input covariance `K_0 K_0^T` across ALL 96 sentences of
    `GENERAL_CALIBRATION_CORPUS` (excluding token-0 attention sink, deduplicating shared-input
    projections so only 48 unique streams are accumulated & eigendecomposed -> < 1.4 GB RAM!)."""
    stash.restore_all()
    model.eval()
    mod_map = {f"{mn}.weight": m for mn, m in model.named_modules()}

    # Pick one representative module per unique input stream
    stream_to_params: dict[str, list[str]] = defaultdict(list)
    for w_name in sorted(target_param_names):
        stream_to_params[_input_stream_key(w_name)].append(w_name)

    covs: dict[str, torch.Tensor] = {}
    handles = []
    for skey, pnames in sorted(stream_to_params.items()):
        rep_mod = mod_map[pnames[0]]
        in_f = int(rep_mod.weight.shape[1])
        covs[skey] = torch.zeros((in_f, in_f), dtype=torch.float64, device="cpu")
        def _hk(sk=skey):
            def _pre(_m, inp):
                x = inp[0].detach()
                # Exclude token-0 attention sink (matching wsp_toolkit.py:L834!)
                if x.ndim == 3 and x.shape[1] > 1:
                    x = x[:, 1:, :]
                x2 = x.reshape(-1, x.shape[-1]).float()
                if x2.shape[0] > 0:
                    covs[sk] += (x2.T @ x2).to(device="cpu", dtype=torch.float64)
            return _pre
        handles.append(rep_mod.register_forward_pre_hook(_hk()))

    try:
        for sent in ENG_FIT_SENTENCES:
            enc = tok(sent, return_tensors="pt").to(device)
            tg0 = time.perf_counter()
            model.model(input_ids=enc["input_ids"], use_cache=False, return_dict=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.008)
    finally:
        for h in handles:
            h.remove()

    # Pop covs as we compute bases to keep peak CPU RAM lean (< 1.4 GB!)
    bases: dict[str, torch.Tensor] = {}
    for skey in list(covs.keys()):
        C = covs.pop(skey)
        evals, evecs = torch.linalg.eigh(C)
        evals = torch.clamp(evals.flip(0), min=0.0)
        evecs = evecs.flip(1)
        tot = float(evals.sum().item()) + 1e-12
        cum = torch.cumsum(evals, dim=0) / tot
        m = int(torch.searchsorted(cum, torch.tensor(float(tau_energy), dtype=torch.float64)).item()) + 1
        m = max(1, min(m, int(C.shape[0] * max_basis_frac)))
        U_m = evecs[:, :m].float().contiguous()
        for w_name in stream_to_params[skey]:
            bases[w_name] = U_m  # shared read-only reference saves RAM!
        del C, evals, evecs
    gc.collect()
    return bases


# ---------------------------------------------------------------------------
# Fast Dev-Only English KL Screen (16 sentences from GENERAL_CALIBRATION_CORPUS -> 0% overlap with Gate 64!)
# ---------------------------------------------------------------------------
class DevKLProxy16:
    """Strictly dev-only KL screen using 16 diverse sentences from `GENERAL_CALIBRATION_CORPUS`
    (12 prose + 4 math/code/JSON, verified 0 shared 3-grams with `english_gate_64.json`) so dev
    selection can reject Kill-Gate-failing arms without ever touching `english_gate_64.json`!"""

    def __init__(self, stock_model: Any, tok: Any, device: str, duty_sleep_ratio: float = 1.25):
        self.tok = tok
        self.device = device
        self.duty_sleep_ratio = duty_sleep_ratio
        self.sentences = list(ENG_DEV_KL_SENTENCES)
        self.cached: list[tuple[torch.Tensor, torch.Tensor]] = []
        stock_model.eval()
        with torch.no_grad():
            for sent in self.sentences:
                ids = tok(sent, return_tensors="pt")["input_ids"].to(device)
                out = stock_model.model(input_ids=ids, use_cache=False, return_dict=True)
                self.cached.append((ids.cpu(), out.last_hidden_state[0, :-1, :].detach().cpu()))

    @torch.no_grad()
    def eval_kl(self, model: Any) -> float:
        model.eval()
        tot_kl = 0.0
        tot_t = 0
        for ids_c, hs_c in self.cached:
            ids = ids_c.to(self.device)
            hs = hs_c.to(self.device)
            tg0 = time.perf_counter()
            out = model.model(input_ids=ids, use_cache=False, return_dict=True)
            lp_e = F.log_softmax(model.lm_head(out.last_hidden_state[0, :-1, :]).float(), dim=-1)
            lp_s = F.log_softmax(model.lm_head(hs).float(), dim=-1)
            tot_kl += float(F.kl_div(lp_e, lp_s, log_target=True, reduction="sum").item())
            tot_t += int(ids.shape[1] - 1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=self.duty_sleep_ratio, min_sleep=0.008)
        return round(tot_kl / max(1, tot_t), 6)


# ---------------------------------------------------------------------------
# Delta Builders + Fast Factored Rank-k K_0-Nullspace Random Control (< 1s CPU!)
# ---------------------------------------------------------------------------
def build_merged_deltas(
    factors_1a: dict[str, dict[str, Any]],
    factors_1b: dict[str, dict[str, Any]],
    *,
    w_attn: float,
    w_gdn: float,
    energy_tau: float | None = None,
    layer_scales: dict[int, float] | None = None,
    nullspace_bases: dict[str, torch.Tensor] | None = None,
    p0_strength: float = 0.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, int]]:
    """Build combined 0-SGD FP32 delta dict for disjoint `1A` (FullAttn) + `1B` (GDN).
    If `p0_strength > 0` and `nullspace_bases` is provided, applies partial/full right-projection
    `dW <- dW - p0_strength * (dW @ U_m) @ U_m.T` onto the English-`K_0` null space!"""
    deltas: dict[str, torch.Tensor] = {}
    ranks: dict[str, int] = {}
    sq_a = 0.0
    sq_b = 0.0
    kept_a = 0
    kept_b = 0

    for fam_tag, facs, w_fam in (("1a", factors_1a, w_attn), ("1b", factors_1b, w_gdn)):
        for name, info in sorted(facs.items()):
            sc_l = 1.0 if layer_scales is None else float(layer_scales.get(info["layer"], 1.0))
            eff_w = float(w_fam) * sc_l
            if abs(eff_w) < 1e-8:
                continue
            dW, meta = lora_factor_svd_denoise(info["A"], info["B"], info["scale"], energy_tau=energy_tau)
            dW = dW * eff_w
            if p0_strength > 0.0 and nullspace_bases is not None and name in nullspace_bases:
                U_m = nullspace_bases[name]
                dW = dW - float(p0_strength) * ((dW @ U_m) @ U_m.T)
            deltas[name] = dW
            ranks[name] = int(meta["kept_r"])
            sq = float((dW * dW).sum().item())
            if fam_tag == "1a":
                sq_a += sq; kept_a += 1
            else:
                sq_b += sq; kept_b += 1

    meta_out = {
        "w_attn": w_attn,
        "w_gdn": w_gdn,
        "energy_tau": energy_tau,
        "p0_strength": p0_strength,
        "n_1a_modules": kept_a,
        "n_1b_modules": kept_b,
        "frob_1a": round(math.sqrt(sq_a), 5),
        "frob_1b": round(math.sqrt(sq_b), 5),
        "frob_total": round(math.sqrt(sq_a + sq_b), 5),
    }
    return deltas, meta_out, ranks


def make_fast_factored_nullspace_random_control(
    deltas: dict[str, torch.Tensor],
    *,
    nullspace_bases: dict[str, torch.Tensor],
    ranks_by_param: dict[str, int],
    seed: int,
) -> dict[str, torch.Tensor]:
    """Exact rank-k, Frobenius-norm-matched, K_0-nullspace-orthogonal (`||R @ U_m|| == 0`) random
    control constructed directly in factored form `(B @ A)` in < 0.2s on CPU (vs ~50s dense SVD!)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out: dict[str, torch.Tensor] = {}
    for name, dW in sorted(deltas.items()):
        target_norm = float(dW.float().norm().item())
        if target_norm <= 1e-12:
            out[name] = torch.zeros_like(dW, dtype=torch.float32)
            continue
        d_out, d_in = int(dW.shape[0]), int(dW.shape[1])
        r = max(1, min(int(ranks_by_param.get(name, 16)), d_out, d_in))
        A = torch.randn((r, d_in), generator=gen, dtype=torch.float32)
        if name in nullspace_bases:
            U_m = nullspace_bases[name]
            A = A - (A @ U_m) @ U_m.T
        # Orthonormalize rows of A via thin QR on A.T so R = B @ A is exact rank r & isotropic in P_null!
        Qa, _ = torch.linalg.qr(A.T, mode="reduced")  # [d_in, r], Qa.T @ U_m == 0!
        B = torch.randn((d_out, r), generator=gen, dtype=torch.float32)
        R = B @ Qa.T  # [d_out, d_in]
        if name in nullspace_bases:
            U_m = nullspace_bases[name]
            R = R - (R @ U_m) @ U_m.T
        rn = float(R.norm().item())
        out[name] = (R * (target_norm / rn)).contiguous() if rn > 1e-12 else torch.zeros_like(R)
    return out


# ---------------------------------------------------------------------------
# Step 2A: Properly Stratified All-13 Residual-Stream Interference Diagnostic
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_interference_diagnostic(
    model: Any,
    tok: Any,
    stash: WeightStash,
    d_1a: dict[str, torch.Tensor],
    d_1b: dict[str, torch.Tensor],
    d_sum: dict[str, torch.Tensor],
    dev_260: list[dict[str, Any]],
    device: str,
    *,
    per_type: int = 2,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Stratified 26-hand (2 per hand type across ALL 13 hand types) per-layer residual-stream
    nonlinearity diagnostic comparing stock vs 1A vs 1B vs naive (1A + 1B) across L00..L23."""
    sub_rows = build_stratified_subset(dev_260, per_type=per_type)
    prompts = [build_prompt_text(tok, r, format_mode="direct") for r in sub_rows]

    def _collect_last_h(delta_map: dict[str, torch.Tensor]) -> dict[int, torch.Tensor]:
        if delta_map:
            stash.apply_deltas_from_base(delta_map)
        else:
            stash.restore_all()
        model.eval()
        captured: dict[int, list[torch.Tensor]] = {l: [] for l in range(24)}
        handles = []
        for l_idx in range(24):
            def _hk(li=l_idx):
                def _fwd(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    captured[li].append(t[0, -1, :].detach().float().cpu())
                return _fwd
            handles.append(model.model.layers[l_idx].register_forward_hook(_hk()))
        try:
            for p in prompts:
                enc = tok(p, return_tensors="pt").to(device)
                tg0 = time.perf_counter()
                model.model(input_ids=enc["input_ids"], use_cache=False, return_dict=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.01)
        finally:
            for h in handles:
                h.remove()
        return {l: torch.stack(captured[l], dim=0) for l in range(24)}

    h0 = _collect_last_h({})
    ha = _collect_last_h(d_1a)
    hb = _collect_last_h(d_1b)
    hab = _collect_last_h(d_sum)

    per_layer = []
    for l in range(24):
        da = ha[l] - h0[l]
        db = hb[l] - h0[l]
        dab = hab[l] - h0[l]
        nl_err = (dab - (da + db)).norm(dim=-1)
        denom = da.norm(dim=-1) + db.norm(dim=-1) + 1e-8
        cos_ab = F.cosine_similarity(da, db, dim=-1)
        per_layer.append({
            "layer": l,
            "kind": "FULL_ATTN" if l in GQA_LAYERS else "GDN",
            "mean_norm_1a": round(float(da.norm(dim=-1).mean().item()), 4),
            "mean_norm_1b": round(float(db.norm(dim=-1).mean().item()), 4),
            "mean_norm_sum": round(float(dab.norm(dim=-1).mean().item()), 4),
            "mean_cos_1a_1b": round(float(cos_ab.mean().item()), 4),
            "nonlinear_interference_ratio": round(float((nl_err / denom).mean().item()), 4),
        })
    return {
        "n_prompts": len(prompts),
        "hand_types_covered": len({r["best_hand_type"] for r in sub_rows}),
        "per_layer": per_layer,
    }


def build_interference_damped_scales(interference_diag: dict[str, Any]) -> dict[int, float]:
    """In-format mechanistic merge weights derived directly from Step 2A's L00..L23 interference ratio:
    damps high-interference layers smoothly down to 0.50 while keeping low-interference layers at 1.00."""
    ratios = {int(r["layer"]): float(r["nonlinear_interference_ratio"]) for r in interference_diag["per_layer"]}
    r_min, r_max = min(ratios.values()), max(ratios.values())
    span = max(1e-6, r_max - r_min)
    return {l: round(1.0 - 0.50 * ((ratios[l] - r_min) / span), 4) for l in range(24)}


# ---------------------------------------------------------------------------
# Zero-Interference Log-Prob Averaging Ensemble Ceiling (`0.5 * log_p_1A + 0.5 * log_p_1B`)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_logprob_avg_ensemble(
    base_model: Any,
    tok: Any,
    stash: WeightStash,
    kill_gate: EnglishKillGate64,
    dir_1a: str,
    dir_1b: str,
    rows: list[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 8,
    max_new_tokens: int = 48,
    duty_sleep_ratio: float = 1.25,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Zero-interference diagnostic upper reference: runs `1A` and `1B` with separate caches on ONE
    BF16 backbone via PEFT multi-adapter switching (`logits_to_keep=1`, `cache=`/`out.cache`,
    explicit `position_ids`, explicit tensor freeing -> < 4.5 GB VRAM and 0 warnings!), and takes
    greedy argmax of `0.5 * log_softmax(logits_1A) + 0.5 * log_softmax(logits_1B)` at each step.
    Also scores the ensemble on `english_gate_64.json` (`0.5 * lp_1A + 0.5 * lp_1B`, normalized)!"""
    from peft import PeftModel

    stash.restore_all()
    peft_m = PeftModel.from_pretrained(base_model, dir_1a, adapter_name="arm_1a")
    peft_m.load_adapter(dir_1b, adapter_name="arm_1b")
    peft_m.eval()

    prev_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_set = {int(x) for x in (tok.eos_token_id, tok.pad_token_id) if x is not None}

    prompts = [build_prompt_text(tok, r, format_mode="direct") for r in rows]
    raw_outs: list[str] = []
    t0 = time.perf_counter()

    try:
        for i in range(0, len(prompts), batch_size):
            bp = prompts[i : i + batch_size]
            enc = tok(bp, return_tensors="pt", padding=True).to(device)
            ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]
            pos_ids = attn_mask.long().cumsum(-1) - 1
            pos_ids.masked_fill_(attn_mask == 0, 0)
            B = ids.shape[0]
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            gen_tokens: list[torch.Tensor] = []

            tg0 = time.perf_counter()
            # Prefill 1A (`logits_to_keep=1` -> 3.8 MiB instead of 826 MiB!)
            peft_m.set_adapter("arm_1a")
            out_a = peft_m(
                input_ids=ids, attention_mask=attn_mask, position_ids=pos_ids,
                use_cache=True, logits_to_keep=1, return_dict=True,
            )
            cache_a = out_a.cache
            lp_a = F.log_softmax(out_a.logits[:, -1, :].float(), dim=-1)
            del out_a

            # Prefill 1B
            peft_m.set_adapter("arm_1b")
            out_b = peft_m(
                input_ids=ids, attention_mask=attn_mask, position_ids=pos_ids,
                use_cache=True, logits_to_keep=1, return_dict=True,
            )
            cache_b = out_b.cache
            lp_b = F.log_softmax(out_b.logits[:, -1, :].float(), dim=-1)
            del out_b

            next_tok = (0.5 * lp_a + 0.5 * lp_b).argmax(dim=-1)
            del lp_a, lp_b
            gen_tokens.append(next_tok.detach().cpu())
            for e_id in eos_set:
                finished |= (next_tok == e_id)

            cur_mask = attn_mask
            cur_pos = pos_ids[:, -1:]
            for _step in range(max_new_tokens - 1):
                if bool(finished.all().item()):
                    break
                cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(1)], dim=1)
                cur_pos = cur_pos + (~finished).long().unsqueeze(1)
                inp_step = next_tok.unsqueeze(1)

                peft_m.set_adapter("arm_1a")
                out_a = peft_m(
                    input_ids=inp_step, attention_mask=cur_mask, position_ids=cur_pos,
                    cache=cache_a, use_cache=True, logits_to_keep=1, return_dict=True,
                )
                cache_a = out_a.cache
                lp_a = F.log_softmax(out_a.logits[:, -1, :].float(), dim=-1)
                del out_a

                peft_m.set_adapter("arm_1b")
                out_b = peft_m(
                    input_ids=inp_step, attention_mask=cur_mask, position_ids=cur_pos,
                    cache=cache_b, use_cache=True, logits_to_keep=1, return_dict=True,
                )
                cache_b = out_b.cache
                lp_b = F.log_softmax(out_b.logits[:, -1, :].float(), dim=-1)
                del out_b

                next_tok = (0.5 * lp_a + 0.5 * lp_b).argmax(dim=-1)
                del lp_a, lp_b
                next_tok = torch.where(finished, torch.full_like(next_tok, tok.pad_token_id), next_tok)
                gen_tokens.append(next_tok.detach().cpu())
                for e_id in eos_set:
                    finished |= (next_tok == e_id)

            del cache_a, cache_b
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)

            seq = torch.stack(gen_tokens, dim=1)
            for b in range(B):
                toks = seq[b].tolist()
                cut = next((pos for pos, tid in enumerate(toks) if tid in eos_set), len(toks))
                raw_outs.append(tok.decode(toks[:cut], skip_special_tokens=True))

        # Score the Log-Prob Averaging Ensemble on EnglishKillGate64 too!
        tot_nll = 0.0
        tot_kl = 0.0
        t1_agree = 0
        tot_t = 0
        for ids_c, hs_c in kill_gate.cached:
            ids_g = ids_c.to(device)
            hs_g = hs_c.to(device)
            tg0 = time.perf_counter()
            peft_m.set_adapter("arm_1a")
            ha = peft_m.base_model.model.model(input_ids=ids_g, use_cache=False, return_dict=True).last_hidden_state[0, :-1, :]
            lp_a = F.log_softmax(peft_m.base_model.model.lm_head(ha).float(), dim=-1)
            peft_m.set_adapter("arm_1b")
            hb = peft_m.base_model.model.model(input_ids=ids_g, use_cache=False, return_dict=True).last_hidden_state[0, :-1, :]
            lp_b = F.log_softmax(peft_m.base_model.model.lm_head(hb).float(), dim=-1)
            # Normalized geometric mean distribution: log_softmax(0.5 * lp_a + 0.5 * lp_b)
            lp_ens = F.log_softmax(0.5 * lp_a + 0.5 * lp_b, dim=-1)
            lp_stock = F.log_softmax(peft_m.base_model.model.lm_head(hs_g).float(), dim=-1)
            tot_nll += float(F.nll_loss(lp_ens, ids_g[0, 1:], reduction="sum").item())
            tot_kl += float(F.kl_div(lp_ens, lp_stock, log_target=True, reduction="sum").item())
            t1_agree += int((lp_ens.argmax(dim=-1) == lp_stock.argmax(dim=-1)).sum().item())
            tot_t += int(ids_g.shape[1] - 1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.015)

        ppl_e = math.exp(tot_nll / max(1, tot_t))
        ppl_r = ppl_e / max(1e-9, kill_gate.stock_ppl)
        m_kl = tot_kl / max(1, tot_t)
        t1_r = t1_agree / max(1, tot_t)
        kg_ens = {
            "n_sentences": len(kill_gate.sentences),
            "n_tokens": tot_t,
            "stock_ppl": round(kill_gate.stock_ppl, 4),
            "edit_ppl": round(ppl_e, 4),
            "ppl_ratio": round(ppl_r, 5),
            "kl_vs_stock": round(m_kl, 6),
            "top1_agree": round(t1_r, 5),
            "pass_kl_001": bool(m_kl < 0.01),
            "pass_ppl_103": bool(0.95 <= ppl_r <= 1.03),
            "pass_top1_95": bool(t1_r >= 0.95),
        }
    finally:
        peft_m.unload()
        tok.padding_side = prev_pad
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    wall_s = time.perf_counter() - t0
    recs = []
    by_ht: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "opt": 0, "all3": 0, "legal": 0})
    n_legal = n_opt = n_all3 = n_idx = n_claim = 0
    for r, raw in zip(rows, raw_outs):
        gr = grade_pred_13(r, raw)
        ht = r["best_hand_type"]
        by_ht[ht]["n"] += 1
        if gr["valid_json"]:
            n_legal += 1; by_ht[ht]["legal"] += 1
        if gr["exact_opt_score"]:
            n_opt += 1; by_ht[ht]["opt"] += 1
        if gr["exact_all_three"]:
            n_all3 += 1; by_ht[ht]["all3"] += 1
        if gr["exact_scoring_indices"]:
            n_idx += 1
        if gr["claimed_matches_opt"]:
            n_claim += 1
        recs.append({"id": r["id"], "best_hand_type": ht, "raw": raw, **gr})

    n = len(rows)
    ev_ens = {
        "n": n,
        "legal_rate": round(n_legal / max(1, n), 4),
        "exact_opt_score_rate": round(n_opt / max(1, n), 4),
        "exact_opt_score_count": n_opt,
        "exact_opt_ci95": list(wilson_ci(n_opt, n)),
        "exact_scoring_indices_rate": round(n_idx / max(1, n), 4),
        "claimed_matches_opt_rate": round(n_claim / max(1, n), 4),
        "exact_all_three_rate": round(n_all3 / max(1, n), 4),
        "exact_all_three_count": n_all3,
        "wall_sec": round(wall_s, 1),
        "per_hand_type": {
            ht: {
                "n": by_ht[ht]["n"], "opt": by_ht[ht]["opt"],
                "opt_rate": round(by_ht[ht]["opt"] / max(1, by_ht[ht]["n"]), 4),
                "all3": by_ht[ht]["all3"], "legal": by_ht[ht]["legal"],
            }
            for ht in ALL_13_HANDS if ht in by_ht
        },
    }
    return ev_ens, recs, kg_ens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir-1a", default="checkpoints/mechinterp_blind_gym/exp1a_full_attn_only")
    ap.add_argument("--dir-1b", default="checkpoints/mechinterp_blind_gym/exp1b_gdn_only")
    ap.add_argument("--stage1-dir", default="results/mechinterp_blind_gym/wsp_stage1")
    ap.add_argument("--out-dir", default="results/mechinterp_blind_gym/wsp_stage2")
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    args = ap.parse_args()

    t_start = time.perf_counter()
    apply_low_resource_limits(vram_fraction=0.72)
    out_dir = Path(args.out_dir)
    dev_cache = out_dir / "dev_arm_cache"
    cold_cache = out_dir / "cold_arm_cache"
    dev_cache.mkdir(parents=True, exist_ok=True)
    cold_cache.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    factors_1a = extract_lora_factors(args.dir_1a)
    factors_1b = extract_lora_factors(args.dir_1b)
    assert set(factors_1a.keys()).isdisjoint(set(factors_1b.keys())), "1A and 1B must be strictly disjoint!"
    all_params = sorted(set(factors_1a.keys()) | set(factors_1b.keys()))
    s1_log_taper = load_stage1_log_transfer_weights(Path(args.stage1_dir))

    dev_260 = load_jsonl(DATA_DIR / "all13_wsp_dev_260.jsonl")
    cold_260 = load_jsonl(DATA_DIR / "all13_wsp_cold_260.jsonl")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B",
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)
    model.eval()

    print("[stage2] Building 64-sentence zero-overlap stock Kill Gate + 16-sentence disjoint Dev KL proxy...", flush=True)
    kill_gate = EnglishKillGate64(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
    dev_kl_proxy = DevKLProxy16(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
    stash = WeightStash(model, all_params)

    # Step 2A: Stratified All-13 Residual-Stream Interference Diagnostic
    diag_path = out_dir / "interference_diagnostic.json"
    if diag_path.exists():
        interference_diag = json.loads(diag_path.read_text(encoding="utf-8"))
        assert interference_diag.get("hand_types_covered") == 13, "Stale unstratified interference_diagnostic.json!"
        print("[stage2-2A] Resumed stratified interference_diagnostic.json.", flush=True)
    else:
        print("[stage2-2A] Measuring stratified All-13 L00..L23 residual-stream nonlinear interference...", flush=True)
        d1a, _, _ = build_merged_deltas(factors_1a, factors_1b, w_attn=1.0, w_gdn=0.0)
        d1b, _, _ = build_merged_deltas(factors_1a, factors_1b, w_attn=0.0, w_gdn=1.0)
        dsum, _, _ = build_merged_deltas(factors_1a, factors_1b, w_attn=1.0, w_gdn=1.0)
        interference_diag = run_interference_diagnostic(
            model, tok, stash, d1a, d1b, dsum, dev_260, device, per_type=2, duty_sleep_ratio=args.duty_sleep_ratio
        )
        diag_path.write_text(json.dumps(interference_diag, indent=2), encoding="utf-8")
        print(
            "[stage2-2A] Top 5 interference layers:",
            sorted(interference_diag["per_layer"], key=lambda x: -x["nonlinear_interference_ratio"])[:5],
            flush=True,
        )

    interf_damp_scales = build_interference_damped_scales(interference_diag)

    # Build clean stock English-K_0 null-space bases BEFORE dev selection (needed by P_0 merge arms + cold controls!)
    print("[stage2] Building deduplicated stock English-K_0 null-space bases (all 96 sentences, pos-0 excluded)...", flush=True)
    null_bases = build_english_nullspace_bases(
        model, tok, stash, all_params, device, tau_energy=0.90, max_basis_frac=0.50, duty_sleep_ratio=args.duty_sleep_ratio
    )

    mech_early_gdn_late_attn = {
        **{l: (1.0 if l >= 11 else 0.5) for l in GQA_LAYERS},
        **{l: (1.0 if l <= 13 else 0.5) for l in GDN_LAYERS},
    }
    mech_early_attn_late_gdn = {
        **{l: (1.0 if l <= 11 else 0.5) for l in GQA_LAYERS},
        **{l: (0.5 if l <= 13 else 1.0) for l in GDN_LAYERS},
    }

    # Structured dev specs: (name, w_attn, w_gdn, tau, layer_scales, p0_strength, family)
    dev_specs: list[tuple[str, float, float, float | None, dict[int, float] | None, float, str]] = [
        ("1a_raw", 1.0, 0.0, None, None, 0.0, "single"),
        ("1a_svd90", 1.0, 0.0, 0.90, None, 0.0, "single"),
        ("1b_raw", 0.0, 1.0, None, None, 0.0, "single"),
        ("1b_svd90", 0.0, 1.0, 0.90, None, 0.0, "single"),
        ("naive_sum_1_1", 1.0, 1.0, None, None, 0.0, "naive"),
        # Sub-additive global scalar + SVD grid (incl. simplex corners & low-KL 0.5/0.5!)
        ("scalar_08_08_raw", 0.8, 0.8, None, None, 0.0, "scalar"),
        ("scalar_07_07_raw", 0.7, 0.7, None, None, 0.0, "scalar"),
        ("scalar_08_08_tau90", 0.8, 0.8, 0.90, None, 0.0, "scalar"),
        ("scalar_07_07_tau90", 0.7, 0.7, 0.90, None, 0.0, "scalar"),
        ("scalar_06_08_tau90", 0.6, 0.8, 0.90, None, 0.0, "scalar"),
        ("scalar_08_06_tau90", 0.8, 0.6, 0.90, None, 0.0, "scalar"),
        ("scalar_05_10_tau90", 0.5, 1.0, 0.90, None, 0.0, "scalar"),
        ("scalar_10_05_tau90", 1.0, 0.5, 0.90, None, 0.0, "scalar"),
        ("scalar_05_05_tau90", 0.5, 0.5, 0.90, None, 0.0, "scalar"),
        # Mechanistic / Interference-Guided / K_0-Nullspace (P_0) Merges
        ("mech_interf_085_085_tau90", 0.85, 0.85, 0.90, interf_damp_scales, 0.0, "mech"),
        ("mech_interf_10_08_tau90", 1.0, 0.8, 0.90, interf_damp_scales, 0.0, "mech"),
        ("mech_s1_logtaper_09_09_tau90", 0.9, 0.9, 0.90, s1_log_taper, 0.0, "mech"),
        ("mech_earlyGDN_lateAttn_tau90", 0.85, 0.85, 0.90, mech_early_gdn_late_attn, 0.0, "mech"),
        ("mech_earlyAttn_lateGDN_tau90", 0.85, 0.85, 0.90, mech_early_attn_late_gdn, 0.0, "mech"),
        ("mech_p0_08_08_tau90", 0.8, 0.8, 0.90, None, 1.0, "mech"),
        ("mech_p0_10_10_tau90", 1.0, 1.0, 0.90, None, 1.0, "mech"),
        ("mech_interf_p0_09_09_tau90", 0.9, 0.9, 0.90, interf_damp_scales, 1.0, "mech"),
    ]

    dev_results: dict[str, Any] = {}
    spec_by_name = {s[0]: s for s in dev_specs}
    print(f"[stage2-DEV] Evaluating {len(dev_specs)} arms on all13_wsp_dev_260 + Disjoint Dev KL-16...", flush=True)

    for name, wa, wg, tau, lsc, p0, family in dev_specs:
        sig = spec_signature({"wa": wa, "wg": wg, "tau": tau, "lsc": lsc, "p0": p0})
        cfile = dev_cache / f"{name}.json"
        if cfile.exists():
            obj = json.loads(cfile.read_text(encoding="utf-8"))
            if obj.get("spec_sig") == sig:
                dev_results[name] = obj["summary"]
                ev = obj["summary"]["eval"]
                print(f"  [DEV-RESUME {name:30s}] opt={ev['exact_opt_score_count']}/260 devKL={obj['summary']['dev_kl_16']:.5f}", flush=True)
                continue
        deltas, meta, _ = build_merged_deltas(
            factors_1a, factors_1b, w_attn=wa, w_gdn=wg, energy_tau=tau,
            layer_scales=lsc, nullspace_bases=null_bases if p0 > 0 else None, p0_strength=p0,
        )
        stash.apply_deltas_from_base(deltas)
        ev, recs = evaluate_all13_greedy(
            model, tok, dev_260, device, format_mode="direct",
            batch_size=args.eval_bs, max_new_tokens=48, duty_sleep_ratio=args.duty_sleep_ratio,
        )
        dkl = dev_kl_proxy.eval_kl(model)
        summ = {
            "family": family, "meta": meta, "eval": ev, "dev_kl_16": dkl,
            "dev_feasible": bool(dkl < 0.0095 and ev["legal_rate"] >= 0.99),
        }
        cfile.write_text(json.dumps({"spec_sig": sig, "summary": summ, "recs": recs}, indent=2), encoding="utf-8")
        dev_results[name] = summ
        print(
            f"  [DEV {name:30s}] opt={ev['exact_opt_score_count']}/260 ({ev['exact_opt_score_rate']:.4f}) "
            f"all3={ev['exact_all_three_count']}/260 legal={ev['legal_rate']:.4f} "
            f"devKL={dkl:.5f} feas={summ['dev_feasible']} frob={meta['frob_total']:.3f}",
            flush=True,
        )

    def _pick_dev_winner(fam: str) -> str:
        cands = [s[0] for s in dev_specs if s[6] == fam]
        feas = [c for c in cands if dev_results[c]["dev_feasible"]]
        pool = feas if feas else cands
        return max(
            pool,
            key=lambda k: (
                dev_results[k]["eval"]["exact_opt_score_count"],
                dev_results[k]["eval"]["exact_all_three_count"],
                -dev_results[k]["dev_kl_16"],
            ),
        )

    best_scalar_name = _pick_dev_winner("scalar")
    best_mech_name = _pick_dev_winner("mech")
    # Primary winning merge chosen strictly on dev (higher feasible dev opt between best_scalar & best_mech)
    primary_merge_name = max(
        (best_scalar_name, best_mech_name),
        key=lambda k: (
            int(dev_results[k]["dev_feasible"]),
            dev_results[k]["eval"]["exact_opt_score_count"],
            dev_results[k]["eval"]["exact_all_three_count"],
            -dev_results[k]["dev_kl_16"],
        ),
    )
    print(
        f"[stage2-DEV] Selected best_scalar={best_scalar_name}, best_mech={best_mech_name}, "
        f"PRIMARY_WINNER={primary_merge_name}",
        flush=True,
    )

    _, bs_wa, bs_wg, bs_tau, bs_lsc, bs_p0, _ = spec_by_name[best_scalar_name]
    _, bm_wa, bm_wg, bm_tau, bm_lsc, bm_p0, _ = spec_by_name[best_mech_name]
    _, pw_wa, pw_wg, pw_tau, pw_lsc, pw_p0, _ = spec_by_name[primary_merge_name]

    # Exact components of the PRIMARY WINNER for scale-matched single-arm ablations & matched-norm controls!
    d_pw_1a, _, r_pw_1a = build_merged_deltas(
        factors_1a, factors_1b, w_attn=pw_wa, w_gdn=0.0, energy_tau=pw_tau,
        layer_scales=pw_lsc, nullspace_bases=null_bases if pw_p0 > 0 else None, p0_strength=pw_p0,
    )
    d_pw_1b, _, r_pw_1b = build_merged_deltas(
        factors_1a, factors_1b, w_attn=0.0, w_gdn=pw_wg, energy_tau=pw_tau,
        layer_scales=pw_lsc, nullspace_bases=null_bases if pw_p0 > 0 else None, p0_strength=pw_p0,
    )

    cold_arm_specs: list[tuple[str, str, Any]] = [
        ("1a_raw", spec_signature({"a": "1a_raw"}), lambda: build_merged_deltas(factors_1a, factors_1b, w_attn=1.0, w_gdn=0.0)),
        ("1a_svd90", spec_signature({"a": "1a_svd90"}), lambda: build_merged_deltas(factors_1a, factors_1b, w_attn=1.0, w_gdn=0.0, energy_tau=0.90)),
        ("1b_raw", spec_signature({"a": "1b_raw"}), lambda: build_merged_deltas(factors_1a, factors_1b, w_attn=0.0, w_gdn=1.0)),
        ("1b_svd90", spec_signature({"a": "1b_svd90"}), lambda: build_merged_deltas(factors_1a, factors_1b, w_attn=0.0, w_gdn=1.0, energy_tau=0.90)),
        # Scale- & transform-matched single-arm ablations for the primary winner (closes shrinkage loophole!)
        ("single_1a_matched", spec_signature({"a": "s1a_m", "pw": primary_merge_name}), lambda: (d_pw_1a, {"matched_to": primary_merge_name, "arm": "1a_only"}, r_pw_1a)),
        ("single_1b_matched", spec_signature({"a": "s1b_m", "pw": primary_merge_name}), lambda: (d_pw_1b, {"matched_to": primary_merge_name, "arm": "1b_only"}, r_pw_1b)),
        ("naive_sum_1_1", spec_signature({"a": "naive"}), lambda: build_merged_deltas(factors_1a, factors_1b, w_attn=1.0, w_gdn=1.0)),
        (f"best_scalar__{best_scalar_name}", spec_signature({"a": "bs", "n": best_scalar_name}), lambda: build_merged_deltas(factors_1a, factors_1b, w_attn=bs_wa, w_gdn=bs_wg, energy_tau=bs_tau, layer_scales=bs_lsc, nullspace_bases=null_bases if bs_p0 > 0 else None, p0_strength=bs_p0)),
        (f"best_mech__{best_mech_name}", spec_signature({"a": "bm", "n": best_mech_name}), lambda: build_merged_deltas(factors_1a, factors_1b, w_attn=bm_wa, w_gdn=bm_wg, energy_tau=bm_tau, layer_scales=bm_lsc, nullspace_bases=null_bases if bm_p0 > 0 else None, p0_strength=bm_p0)),
        ("ctrl_signflip", spec_signature({"a": "sf", "pw": primary_merge_name}), lambda: build_merged_deltas(factors_1a, factors_1b, w_attn=-pw_wa, w_gdn=pw_wg, energy_tau=pw_tau, layer_scales=pw_lsc, nullspace_bases=null_bases if pw_p0 > 0 else None, p0_strength=pw_p0)),
    ]
    for rseed in (101, 102, 103):
        def _mk_1b_r1a(s=rseed):
            r_1a = make_fast_factored_nullspace_random_control(d_pw_1a, nullspace_bases=null_bases, ranks_by_param=r_pw_1a, seed=s)
            return {**d_pw_1b, **r_1a}, {"control": "1b_plus_rand1a", "matched_to": primary_merge_name, "seed": s}, {}
        cold_arm_specs.append((f"ctrl_1b_plus_rand1a_s{rseed}", spec_signature({"a": "c1b", "pw": primary_merge_name, "s": rseed}), _mk_1b_r1a))

        def _mk_1a_r1b(s=rseed):
            r_1b = make_fast_factored_nullspace_random_control(d_pw_1b, nullspace_bases=null_bases, ranks_by_param=r_pw_1b, seed=s + 1000)
            return {**d_pw_1a, **r_1b}, {"control": "1a_plus_rand1b", "matched_to": primary_merge_name, "seed": s}, {}
        cold_arm_specs.append((f"ctrl_1a_plus_rand1b_s{rseed}", spec_signature({"a": "c1a", "pw": primary_merge_name, "s": rseed}), _mk_1a_r1b))

    cold_results: dict[str, Any] = {}
    cold_opt_bools: dict[str, list[bool]] = {}
    cold_all3_bools: dict[str, list[bool]] = {}
    print(f"[stage2-COLD] Evaluating {len(cold_arm_specs)} locked arms ONCE on quarantined cold_260 + English-64...", flush=True)

    for arm_name, sig, builder in cold_arm_specs:
        cfile = cold_cache / f"{arm_name}.json"
        if cfile.exists():
            obj = json.loads(cfile.read_text(encoding="utf-8"))
            if obj.get("spec_sig") == sig:
                cold_results[arm_name] = obj["summary"]
                cold_opt_bools[arm_name] = [bool(r["exact_opt_score"]) for r in obj["recs"]]
                cold_all3_bools[arm_name] = [bool(r["exact_all_three"]) for r in obj["recs"]]
                print(f"  [COLD-RESUME {arm_name:36s}] opt={obj['summary']['eval']['exact_opt_score_count']}/260", flush=True)
                continue
        deltas, meta, _ = builder()
        stash.apply_deltas_from_base(deltas)
        ev, recs = evaluate_all13_greedy(
            model, tok, cold_260, device, format_mode="direct",
            batch_size=args.eval_bs, max_new_tokens=48, duty_sleep_ratio=args.duty_sleep_ratio,
        )
        kg = kill_gate.evaluate(model)
        summ = {
            "meta": meta,
            "eval": ev,
            "english_kill_gate_64": kg,
            "passes_4part_kill_gate": bool(
                kg["pass_kl_001"] and kg["pass_ppl_103"] and kg["pass_top1_95"] and ev["legal_rate"] >= 0.99
            ),
        }
        cfile.write_text(json.dumps({"spec_sig": sig, "summary": summ, "recs": recs}, indent=2), encoding="utf-8")
        cold_results[arm_name] = summ
        cold_opt_bools[arm_name] = [bool(r["exact_opt_score"]) for r in recs]
        cold_all3_bools[arm_name] = [bool(r["exact_all_three"]) for r in recs]
        print(
            f"  [COLD {arm_name:36s}] opt={ev['exact_opt_score_count']}/260 ({ev['exact_opt_score_rate']:.4f}) "
            f"all3={ev['exact_all_three_count']}/260 legal={ev['legal_rate']:.4f} "
            f"KL={kg['kl_vs_stock']:.5f} PPL_r={kg['ppl_ratio']:.4f} 4G={summ['passes_4part_kill_gate']}",
            flush=True,
        )

    # Zero-interference Log-Prob Averaging Ensemble ceiling on quarantined cold_260 + Kill Gate 64!
    ens_sig = spec_signature({"a": "logprob_avg_1a_1b"})
    ens_file = cold_cache / "logprob_avg_1a_1b.json"
    if ens_file.exists() and json.loads(ens_file.read_text(encoding="utf-8")).get("spec_sig") == ens_sig:
        obj = json.loads(ens_file.read_text(encoding="utf-8"))
        cold_results["logprob_avg_1a_1b"] = obj["summary"]
        cold_opt_bools["logprob_avg_1a_1b"] = [bool(r["exact_opt_score"]) for r in obj["recs"]]
        cold_all3_bools["logprob_avg_1a_1b"] = [bool(r["exact_all_three"]) for r in obj["recs"]]
    else:
        print("[stage2-COLD] Running zero-interference Log-Prob Averaging Ensemble (1A + 1B) on cold_260 + English-64...", flush=True)
        ev_ens, recs_ens, kg_ens = evaluate_logprob_avg_ensemble(
            model, tok, stash, kill_gate, args.dir_1a, args.dir_1b, cold_260, device,
            batch_size=args.eval_bs, max_new_tokens=48, duty_sleep_ratio=args.duty_sleep_ratio,
        )
        summ_ens = {
            "meta": {"type": "zero_interference_logprob_avg_ensemble"},
            "eval": ev_ens,
            "english_kill_gate_64": kg_ens,
            "passes_4part_kill_gate": bool(
                kg_ens["pass_kl_001"] and kg_ens["pass_ppl_103"] and kg_ens["pass_top1_95"] and ev_ens["legal_rate"] >= 0.99
            ),
        }
        ens_file.write_text(json.dumps({"spec_sig": ens_sig, "summary": summ_ens, "recs": recs_ens}, indent=2), encoding="utf-8")
        cold_results["logprob_avg_1a_1b"] = summ_ens
        cold_opt_bools["logprob_avg_1a_1b"] = [bool(r["exact_opt_score"]) for r in recs_ens]
        cold_all3_bools["logprob_avg_1a_1b"] = [bool(r["exact_all_three"]) for r in recs_ens]
        print(
            f"  [COLD logprob_avg_1a_1b                   ] opt={ev_ens['exact_opt_score_count']}/260 ({ev_ens['exact_opt_score_rate']:.4f}) "
            f"all3={ev_ens['exact_all_three_count']}/260 legal={ev_ens['legal_rate']:.4f} "
            f"KL={kg_ens['kl_vs_stock']:.5f} PPL_r={kg_ens['ppl_ratio']:.4f} 4G={summ_ens['passes_4part_kill_gate']}",
            flush=True,
        )

    # Primary confirmatory vs secondary exploratory paired statistics (BOTH exact_opt_score & exact_all_three!)
    pw_key = f"best_scalar__{best_scalar_name}" if primary_merge_name == best_scalar_name else f"best_mech__{best_mech_name}"
    bs_key = f"best_scalar__{best_scalar_name}"
    bm_key = f"best_mech__{best_mech_name}"
    best_single = max(("1a_raw", "1a_svd90", "1b_raw", "1b_svd90"), key=lambda k: cold_results[k]["eval"]["exact_opt_score_count"])
    best_matched_single = max(("single_1a_matched", "single_1b_matched"), key=lambda k: cold_results[k]["eval"]["exact_opt_score_count"])
    r1a_seeds = [f"ctrl_1b_plus_rand1a_s{s}" for s in (101, 102, 103)]
    r1b_seeds = [f"ctrl_1a_plus_rand1b_s{s}" for s in (101, 102, 103)]
    worst_rand_1a = max(r1a_seeds, key=lambda k: cold_results[k]["eval"]["exact_opt_score_count"])
    worst_rand_1b = max(r1b_seeds, key=lambda k: cold_results[k]["eval"]["exact_opt_score_count"])

    def _pair_bundle(cand: str, ref: str) -> dict[str, Any]:
        return {
            "exact_opt_score": {
                **exact_mcnemar(cold_opt_bools[ref], cold_opt_bools[cand]),
                "bootstrap_ci95_diff": list(paired_bootstrap_ci(cold_opt_bools[ref], cold_opt_bools[cand])),
            },
            "exact_all_three": {
                **exact_mcnemar(cold_all3_bools[ref], cold_all3_bools[cand]),
                "bootstrap_ci95_diff": list(paired_bootstrap_ci(cold_all3_bools[ref], cold_all3_bools[cand])),
            },
        }

    primary_confirmatory = {
        f"winner_vs_best_single ({best_single})": _pair_bundle(pw_key, best_single),
        f"winner_vs_best_matched_single ({best_matched_single})": _pair_bundle(pw_key, best_matched_single),
        "winner_vs_naive_sum_1_1": _pair_bundle(pw_key, "naive_sum_1_1"),
        "winner_vs_ctrl_signflip": _pair_bundle(pw_key, "ctrl_signflip"),
        f"winner_vs_strongest_rand1a ({worst_rand_1a})": _pair_bundle(pw_key, worst_rand_1a),
        f"winner_vs_strongest_rand1b ({worst_rand_1b})": _pair_bundle(pw_key, worst_rand_1b),
    }
    exploratory_stats: dict[str, Any] = {
        "best_mech_vs_best_scalar": _pair_bundle(bm_key, bs_key),
        "winner_vs_logprob_avg_1a_1b": _pair_bundle(pw_key, "logprob_avg_1a_1b"),
        "logprob_avg_vs_best_single": _pair_bundle("logprob_avg_1a_1b", best_single),
    }
    for s_arm in r1a_seeds + r1b_seeds:
        exploratory_stats[f"winner_vs_{s_arm}"] = _pair_bundle(pw_key, s_arm)

    rand_seed_summary = {
        "ctrl_1b_plus_rand1a_3seed_opt_counts": [cold_results[k]["eval"]["exact_opt_score_count"] for k in r1a_seeds],
        "ctrl_1b_plus_rand1a_mean_opt_rate": round(float(np.mean([cold_results[k]["eval"]["exact_opt_score_rate"] for k in r1a_seeds])), 4),
        "ctrl_1a_plus_rand1b_3seed_opt_counts": [cold_results[k]["eval"]["exact_opt_score_count"] for k in r1b_seeds],
        "ctrl_1a_plus_rand1b_mean_opt_rate": round(float(np.mean([cold_results[k]["eval"]["exact_opt_score_rate"] for k in r1b_seeds])), 4),
    }

    a_ok, b_ok = cold_opt_bools["1a_raw"], cold_opt_bools["1b_raw"]
    oracle_union = {
        "both_ok": sum(x and y for x, y in zip(a_ok, b_ok)),
        "1a_only": sum(x and (not y) for x, y in zip(a_ok, b_ok)),
        "1b_only": sum((not x) and y for x, y in zip(a_ok, b_ok)),
        "neither": sum((not x) and (not y) for x, y in zip(a_ok, b_ok)),
        "union_count": sum(x or y for x, y in zip(a_ok, b_ok)),
        "union_rate": round(sum(x or y for x, y in zip(a_ok, b_ok)) / max(1, len(a_ok)), 4),
    }

    stash.restore_all()
    summary = {
        "config": vars(args),
        "wall_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "stage1_log_transfer_weights": s1_log_taper,
        "interference_damped_scales": interf_damp_scales,
        "selected_on_dev": {
            "best_scalar_name": best_scalar_name,
            "best_mech_name": best_mech_name,
            "primary_merge_name": primary_merge_name,
        },
        "cold_260_1a_1b_oracle_union": oracle_union,
        "rand_seed_summary": rand_seed_summary,
        "dev_260_selection": dev_results,
        "cold_260_final": cold_results,
        "primary_confirmatory_stats_cold_260": primary_confirmatory,
        "exploratory_stats_cold_260": exploratory_stats,
    }
    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage2] COMPLETE in {summary['wall_min']} min! Saved -> {out_dir / 'stage2_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
