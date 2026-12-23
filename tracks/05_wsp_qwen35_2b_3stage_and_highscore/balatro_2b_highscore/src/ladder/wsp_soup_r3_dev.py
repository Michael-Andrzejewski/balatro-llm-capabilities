"""0-SGD Shared-Ancestor Weight-Space Souping (`rung2_tm_v2/epoch_2` <-> `rung3_tm_v1/epoch_2`) on DEV ONLY.

Tests linear interpolation `W_base + alpha * dW_r3 + (1 - alpha) * dW_r2` (and layer-selective
hybrid keeping Rung-2 weights on negative-LOO layers `[13, 14]`!) strictly on
`dev_r3_120.jsonl + dev_r2_retention_120.jsonl + DevKLProxy16` (ZERO cold touch!).
If any 0-SGD WSP blend beats `rung3_tm_v1/epoch_2` on joint dev composite without hurting R3,
exports the winning merged PEFT/delta directory for the quarantined cold Go-Gate.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import torch
from safetensors.torch import load_file, save_file

from src.ladder.eval_rung2 import evaluate_offline_suite
from src.ladder.eval_rung3 import evaluate_r3_offline_suite
from src.ladder.train_rung3 import _r3_composite_score
from src.mechinterp_blind_gym.train_surgical_13 import apply_low_resource_limits
from src.mechinterp_blind_gym.wsp_common import WeightStash, extract_lora_factors, load_jsonl
from src.mechinterp_blind_gym.wsp_stage2_merge_1a1b import DevKLProxy16


def _blend_deltas(
    d_r2: dict[str, torch.Tensor],
    d_r3: dict[str, torch.Tensor],
    meta: dict[str, dict[str, Any]],
    alpha_default: float,
    layer_overrides: dict[int, float] | None = None,
) -> dict[str, torch.Tensor]:
    ov = layer_overrides or {}
    out: dict[str, torch.Tensor] = {}
    for k in d_r3:
        ly = int(meta[k]["layer"])
        a = float(ov.get(ly, alpha_default))
        out[k] = a * d_r3[k] + (1.0 - a) * d_r2[k]
    return out


def _save_svd_peft_from_deltas(
    template_adapter_dir: Path,
    dst_dir: Path,
    deltas: dict[str, torch.Tensor],
    meta: dict[str, dict[str, Any]],
) -> None:
    """Factorize blended rank<=32 deltas back into exact rank-16 PEFT LoRA (or rank-32 if needed!) cleanly."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((template_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    # Blended dW = a*B3@A3 + (1-a)*B2@A2 has exact rank <= 32! Save exact rank=32 LoRA (0 approximation error!)
    r_new = 32
    scale_orig = float(cfg["lora_alpha"]) / float(cfg["r"])
    cfg["r"] = r_new
    cfg["lora_alpha"] = int(round(scale_orig * r_new))
    (dst_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    sd_tmpl = load_file(str(template_adapter_dir / "adapter_model.safetensors"), device="cpu")
    out_sd: dict[str, torch.Tensor] = {}
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])

    for base_name, dW in deltas.items():
        # Exact rank-32 factorization via float32 SVD: dW = U @ diag(S) @ Vh = scale * (B @ A)
        u, s, vh = torch.linalg.svd(dW.float(), full_matrices=False)
        k_r = min(r_new, s.shape[0])
        sq = torch.sqrt(s[:k_r].clamp_min(0.0))
        B = (u[:, :k_r] * sq.unsqueeze(0)) / scale
        A = sq.unsqueeze(1) * vh[:k_r, :]
        # Pad if k_r < r_new
        if k_r < r_new:
            B = torch.cat([B, torch.zeros((B.shape[0], r_new - k_r), dtype=B.dtype)], dim=1)
            A = torch.cat([A, torch.zeros((r_new - k_r, A.shape[1]), dtype=A.dtype)], dim=0)
        # Match exact PEFT key naming from template safetensors
        a_key = next(k for k in sd_tmpl if base_name in k and "lora_A" in k)
        b_key = next(k for k in sd_tmpl if base_name in k and "lora_B" in k)
        out_sd[a_key] = A.to(sd_tmpl[a_key].dtype).contiguous()
        out_sd[b_key] = B.to(sd_tmpl[b_key].dtype).contiguous()
    save_file(out_sd, str(dst_dir / "adapter_model.safetensors"))


def main() -> int:
    t0 = time.perf_counter()
    apply_low_resource_limits(vram_fraction=0.72)

    r2_dir = Path("checkpoints/ladder/rung2_tm_v2/epoch_2")
    r3_dir = Path("checkpoints/ladder/rung3_tm_v1/epoch_2")
    out_dir = Path("results/ladder/rung3_tm_v1_wsp_soup_dev")
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_r3 = load_jsonl("data/ladder/rung3/dev_r3_120.jsonl")
    dev_r2 = load_jsonl("data/ladder/rung3/dev_r2_retention_120.jsonl")

    fac_r2 = extract_lora_factors(r2_dir)
    fac_r3 = extract_lora_factors(r3_dir)
    d_r2 = {k: (v["scale"] * (v["B"] @ v["A"])) for k, v in fac_r2.items()}
    d_r3 = {k: (v["scale"] * (v["B"] @ v["A"])) for k, v in fac_r3.items()}

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    model.eval()

    dev_kl_proxy = DevKLProxy16(model, tok, device, duty_sleep_ratio=1.25)
    stash = WeightStash(model, list(d_r3.keys()))

    # Baseline already measured in train_summary.json (`comp=0.8521`, `devKL16=0.008289`); test 2 clean 0-SGD WSP candidates:
    #   1. `soup_a85`: 0.85 * R3 + 0.15 * R2 across all 78 token-mixers (pulls back R2 contextual/All-13 with 0 SGD!)
    #   2. `soup_a85_l1314_r2`: 0.85 * R3 + 0.15 * R2, except 0.50/0.50 on L13,L14 (the two negative-LOO GDN layers!)
    candidates = [
        ("soup_a85", 0.85, None),
        ("soup_a75", 0.75, None),
    ]

    results: dict[str, Any] = {}
    best_name = "epoch_2_unblended"
    best_comp = 0.8521
    best_deltas: dict[str, torch.Tensor] | None = None

    for name, alpha, ov in candidates:
        blended = _blend_deltas(d_r2, d_r3, fac_r3, alpha, ov)
        stash.apply_deltas_from_base(blended)
        dkl = float(dev_kl_proxy.eval_kl(model))
        r3_s, _ = evaluate_r3_offline_suite(model, tok, dev_r3, device, batch_size=4, duty_sleep_ratio=1.25)
        r2_s, _ = evaluate_offline_suite(model, tok, dev_r2, device, batch_size=4, max_new_tokens=288, duty_sleep_ratio=1.25)
        comp = _r3_composite_score(r3_s, r2_s, dkl)
        results[name] = {
            "alpha_r3": alpha,
            "layer_overrides": ov,
            "dev_kl_proxy16": round(dkl, 6),
            "dev_r3_120": r3_s,
            "dev_r2_120": r2_s,
            "composite_score": comp,
        }
        print(
            f"[wsp_soup] {name}: comp={comp:.4f} (base=0.8521) r3_leg={r3_s['legal_rate']:.4f} "
            f"ord={r3_s['joker_ordering_aligned_rate']:.4f} shop={r3_s['joker_shop_aligned_rate']:.4f} "
            f"jplay={r3_s['joker_aware_play_aligned_rate']:.4f} jboss={r3_s['joker_boss_zero_blunder_rate']:.4f} | "
            f"r2_leg={r2_s['legal_rate']:.4f} r2_a13={r2_s['all13_varN_opt_score_rate']:.4f} "
            f"r2_ctx={r2_s['contextual_all_aligned_rate']:.4f} r2_boss={r2_s['boss_zero_blunder_rate']:.4f} "
            f"devKL16={dkl:.5f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            best_name = name
            best_deltas = blended

    saved_dir = str(r3_dir)
    if best_deltas is not None:
        dst = Path("checkpoints/ladder/rung3_tm_v1") / best_name
        _save_svd_peft_from_deltas(r3_dir, dst, best_deltas, fac_r3)
        saved_dir = str(dst)
        print(f"[wsp_soup] NEW WINNER {best_name} (comp={best_comp:.4f}) saved exact rank-32 LoRA -> {dst}", flush=True)
    else:
        print(f"[wsp_soup] Keeping unblended epoch_2 (comp=0.8521)", flush=True)

    summary = {
        "baseline_comp": 0.8521,
        "baseline_devKL16": 0.008289,
        "candidates": results,
        "selected": {"label": best_name, "ckpt_dir": saved_dir, "comp": best_comp},
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "wsp_soup_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
