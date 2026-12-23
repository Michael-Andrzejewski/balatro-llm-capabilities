"""Shared paths, read-only loaders, joint kill gates, and norm-matching helpers for grad-ot-balatro-wsp."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\grad-ot-balatro-wsp")
WSP_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
RL_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl")

RESULTS_ROOT = PROJECT_ROOT / "results"
CACHED_NULLSPACE_PATH = WSP_ROOT / "balatro_2b_highscore" / "cache" / "neutral_nullspace_L08_23.pt"
BEST_PURE_WSP_PATH = WSP_ROOT / "results" / "best_pure_wsp_delta.pt"
REF_LOGITS_PATH = WSP_ROOT / "results" / "stock_2b_neutral_ref.pt"
CAL_JSONL_PATH = WSP_ROOT / "data" / "exp12_cal_turns.jsonl"
V3_SFT_LORA_DIR = RL_ROOT / "runs" / "qwen35_2b_ambition30k_v3_gdn_sft" / "lora"

GQA_LAYERS: set[int] = {3, 7, 11, 15, 19, 23}
DECISION_LAYERS: list[int] = list(range(13, 22))  # L13..L21
BLIND_LAYERS: list[int] = list(range(19, 24))     # L19..L23


def ensure_wsp_src_on_path() -> None:
    s = str(WSP_ROOT / "src")
    if s not in sys.path:
        sys.path.insert(0, s)


def slice_nullspace_basis(ns_cache: dict[str, Any], param_name: str, tau: float) -> torch.Tensor:
    """Slice neutral subspace basis U_m [d_in, m] FP32 capturing variance fraction `tau`."""
    U_all = ns_cache["U"][param_name]
    if tau <= 0.0:
        return torch.empty((U_all.shape[0], 0), dtype=torch.float32)
    cumvar = ns_cache["cumvar"][param_name]
    idx = torch.searchsorted(cumvar, torch.tensor(float(tau)))
    m = int(min(U_all.shape[1], max(1, int(idx.item()) + 1)))
    return U_all[:, :m].to(dtype=torch.float32)


@torch.no_grad()
def project_right_nullspace(dW: torch.Tensor, U_m: torch.Tensor | None) -> torch.Tensor:
    """Exact right null-space projection: dW_proj = dW (I - U_m U_m^T) in FP32 on CPU."""
    M = dW.detach().to(device="cpu", dtype=torch.float32)
    if U_m is None or U_m.numel() == 0 or U_m.shape[1] == 0:
        return M.contiguous()
    U = U_m.detach().to(device="cpu", dtype=torch.float32)
    return (M - (M @ U) @ U.T).contiguous()


@torch.no_grad()
def scale_deltas_to_target_norms(
    deltas: dict[str, torch.Tensor],
    target_norms: dict[str, float],
) -> dict[str, torch.Tensor]:
    """Rescale each parameter delta to match an exact per-parameter target Frobenius norm."""
    out: dict[str, torch.Tensor] = {}
    for name, dW in deltas.items():
        M = dW.detach().to(device="cpu", dtype=torch.float32)
        tgt = float(target_norms.get(name, 0.0))
        cur = float(M.norm().item())
        if tgt <= 1e-12 or cur <= 1e-12:
            out[name] = torch.zeros_like(M)
        else:
            out[name] = (M * (tgt / cur)).contiguous()
    return out


@torch.no_grad()
def make_nullspace_random_deltas(
    target_shapes: dict[str, tuple[int, ...]],
    target_norms: dict[str, float],
    nullspace_bases: dict[str, torch.Tensor],
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """Generate i.i.d. Gaussian deltas projected into exact right null space and matched to target norms."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out: dict[str, torch.Tensor] = {}
    for name, shape in target_shapes.items():
        tgt = float(target_norms.get(name, 0.0))
        if tgt <= 1e-12:
            out[name] = torch.zeros(shape, dtype=torch.float32)
            continue
        R = torch.randn(shape, generator=gen, dtype=torch.float32)
        R = project_right_nullspace(R, nullspace_bases.get(name))
        nrm = float(R.norm().item())
        out[name] = (R * (tgt / nrm)).contiguous() if nrm > 1e-12 else torch.zeros(shape, dtype=torch.float32)
    return out


def check_joint_kill_gate(
    neutral_ppl: float,
    stock_ppl: float,
    neutral_kl: float,
    bg_clear: float | None = None,
    bg_legal: float | None = None,
    max_dppl_pct: float = 10.0,
    max_kl: float = 0.05,
    min_bg_clear: float = 0.70,
    min_bg_legal: float = 0.75,
) -> dict[str, Any]:
    """Joint collateral-damage kill gate: neutral_ppl + neutral_kl + Balatro blind_gym + legality.

    Prevents the `stage1_wsp_s4_dev20` failure mode where KL_vs_stock was 0.00096 while Balatro
    legality collapsed to 0.0%.
    """
    dppl_pct = 100.0 * (float(neutral_ppl) - float(stock_ppl)) / max(1e-8, float(stock_ppl))
    kl_val = float(neutral_kl)
    reasons: list[str] = []
    if dppl_pct > max_dppl_pct:
        reasons.append(f"dppl_pct={dppl_pct:.2f}%>{max_dppl_pct}%")
    if kl_val > max_kl:
        reasons.append(f"kl={kl_val:.5f}>{max_kl}")
    if bg_clear is not None and float(bg_clear) < min_bg_clear:
        reasons.append(f"bg_clear={100*bg_clear:.1f}%<{100*min_bg_clear:.1f}%")
    if bg_legal is not None and float(bg_legal) < min_bg_legal:
        reasons.append(f"bg_legal={100*bg_legal:.1f}%<{100*min_bg_legal:.1f}%")
    passed = len(reasons) == 0
    return {
        "status": "PASS" if passed else "KILL",
        "passed": passed,
        "reasons": reasons,
        "dppl_pct": round(dppl_pct, 3),
        "kl_vs_stock": round(kl_val, 6),
        "bg_clear": round(float(bg_clear), 4) if bg_clear is not None else None,
        "bg_legal": round(float(bg_legal), 4) if bg_legal is not None else None,
    }


def evaluate_dual_mode(
    model: Any,
    tokenizer: Any,
    stock_ppl: float,
    seed_start: int = 10000,
    bg_episodes: int = 50,
    fr_episodes: int = 20,
    batch_size: int = 4,
    max_new_tokens: int = 128,
    device: str = "cuda",
    run_terminate: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate an in-memory model on neutral_ppl + blind_gym + full_run in BOTH fallback and strict terminate."""
    ensure_wsp_src_on_path()
    import eval_harness as eh

    t0 = time.perf_counter()
    np_res = eh.evaluate_neutral_ppl(
        model=model,
        tokenizer=tokenizer,
        device=device,
        ref_logits_path=REF_LOGITS_PATH,
    )
    runner = eh.InMemoryQwenRunner(
        model=model,
        tokenizer=tokenizer,
        device=device,
        enable_thinking=False,
        max_new_tokens=max_new_tokens,
        greedy=True,
    )

    out: dict[str, Any] = {
        "seed_start": seed_start,
        "neutral_ppl": round(float(np_res["perplexity"]), 4),
        "neutral_kl": round(float(np_res.get("mean_kl_from_stock") or 0.0), 6),
        "suites": {},
    }

    if bg_episodes > 0:
        bg_fb = eh.evaluate_balatro_suite(
            runner=runner,
            mode="blind_gym",
            num_episodes=bg_episodes,
            seed_start=seed_start,
            batch_size=batch_size,
            invalid_action_mode="fallback",
            collect_samples=False,
            verbose=verbose,
        )
        out["suites"]["blind_gym_fallback"] = _compact_suite(bg_fb)

    if fr_episodes > 0:
        fr_fb = eh.evaluate_balatro_suite(
            runner=runner,
            mode="full_run",
            num_episodes=fr_episodes,
            seed_start=seed_start,
            batch_size=batch_size,
            invalid_action_mode="fallback",
            collect_samples=False,
            verbose=verbose,
        )
        out["suites"]["full_run_fallback"] = _compact_suite(fr_fb)

        if run_terminate:
            fr_term = eh.evaluate_balatro_suite(
                runner=runner,
                mode="full_run",
                num_episodes=fr_episodes,
                seed_start=seed_start,
                batch_size=batch_size,
                invalid_action_mode="terminate",
                collect_samples=False,
                verbose=verbose,
            )
            out["suites"]["full_run_terminate"] = _compact_suite(fr_term)

    bg_s = out["suites"].get("blind_gym_fallback", {})
    out["kill_gate"] = check_joint_kill_gate(
        neutral_ppl=out["neutral_ppl"],
        stock_ppl=stock_ppl,
        neutral_kl=out["neutral_kl"],
        bg_clear=bg_s.get("skill", {}).get("blind_clear_rate") if bg_s else None,
        bg_legal=bg_s.get("tool_use", {}).get("legal_action_rate") if bg_s else None,
    )
    out["wall_sec"] = round(time.perf_counter() - t0, 1)
    return out


def _compact_suite(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep full per-episode metrics for paired bootstrap while dropping bulky text samples."""
    return {
        "mode": raw["mode"],
        "invalid_action_mode": raw["invalid_action_mode"],
        "num_episodes": raw["num_episodes"],
        "seed_range": raw["seed_range"],
        "skill": raw["skill"],
        "tool_use": raw["tool_use"],
        "phase_breakdown": raw["phase_breakdown"],
        "speed": raw["speed"],
        "per_episode": [
            {
                "seed": ep["seed"],
                "blinds_beaten": ep["blinds_beaten"],
                "ante": ep["ante"],
                "blind_cleared": ep["blind_cleared"],
                "won": ep["won"],
                "invalid_count": ep["invalid_count"],
                "turns": ep["turns"],
            }
            for ep in raw.get("per_episode", [])
        ],
    }


def extract_episode_blinds(suite_dict: dict[str, Any]) -> np.ndarray:
    return np.asarray([float(ep["blinds_beaten"]) for ep in suite_dict["per_episode"]], dtype=np.float64)


@torch.no_grad()
def compute_output_subspace_capture(
    delta_test: torch.Tensor,
    delta_ref: torch.Tensor,
    top_k: int = 16,
) -> dict[str, float]:
    """Fraction of `delta_test`'s Frobenius energy captured by top-k left singular subspace U of `delta_ref`.

    Avoids raw Frobenius cosine zeros caused by LoRA's random A basis while measuring true motor-output overlap.
    """
    A = delta_test.detach().to(device="cpu", dtype=torch.float32)
    B = delta_ref.detach().to(device="cpu", dtype=torch.float32)
    a_sq = float(A.square().sum().item())
    b_sq = float(B.square().sum().item())
    if a_sq <= 1e-12 or b_sq <= 1e-12:
        return {"capture_energy": 0.0, "random_baseline": 0.0, "enrichment": 0.0, "raw_cos": 0.0}
    U_ref, _, _ = torch.linalg.svd(B, full_matrices=False)
    k = min(int(top_k), U_ref.shape[1])
    Uk = U_ref[:, :k]
    proj_sq = float((Uk.T @ A).square().sum().item())
    cap = proj_sq / a_sq
    rand_base = float(k) / float(A.shape[0])
    raw_cos = float((A * B).sum().item() / (np.sqrt(a_sq * b_sq) + 1e-12))
    return {
        "capture_energy": round(cap, 5),
        "random_baseline": round(rand_base, 5),
        "enrichment": round(cap / max(1e-12, rand_base), 2),
        "raw_cos": round(raw_cos, 5),
    }


def load_v3_sft_lora_deltas(target_param_names: list[str]) -> dict[str, torch.Tensor]:
    """Load exact FP32 (B @ A) * (alpha / r) deltas from local v3 GDN SFT LoRA for subspace alignment."""
    cfg_path = V3_SFT_LORA_DIR / "adapter_config.json"
    st_path = V3_SFT_LORA_DIR / "adapter_model.safetensors"
    if not cfg_path.exists() or not st_path.exists():
        return {}
    from safetensors.torch import load_file

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", 32))
    r = float(cfg.get("r", 16))
    scale = alpha / max(1.0, r)
    sd = load_file(str(st_path), device="cpu")
    out: dict[str, torch.Tensor] = {}
    for pname in target_param_names:
        stem = pname[:-len(".weight")] if pname.endswith(".weight") else pname
        kA = f"base_model.model.{stem}.lora_A.weight"
        kB = f"base_model.model.{stem}.lora_B.weight"
        if kA in sd and kB in sd:
            A = sd[kA].float()
            B = sd[kB].float()
            out[pname] = (B @ A) * scale
    return out
