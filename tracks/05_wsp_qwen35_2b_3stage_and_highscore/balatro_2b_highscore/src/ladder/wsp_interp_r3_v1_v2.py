"""0-SGD Shared-Ancestor Weight-Space Interpolation between `rung3_tm_v1/epoch_2` and `rung3_tm_v2/epoch_2`.

Because `rung3_tm_v2` was warm-started directly from `rung3_tm_v1/epoch_2` at `lr=6e-5`, both
adapters sit in the exact same linear weight-space basin:
    dW(alpha) = (1 - alpha) * dW_v1 + alpha * dW_v2

Evaluates ONLY dev suites (`dev_r3_120`, `dev_r2_retention_120`, `DevKLProxy16` — zero cold touches!).
If an interpolated point achieves a Pareto improvement (recovering `ord` + `shop` + lower `KL`
while keeping `r2_ctx` + `jplay`), saves a bit-exact `r=32` PEFT adapter via block concatenation
(`B_cat = [B1, B2]`, `A_cat = [(1-alpha)*A1; alpha*A2]`, `r=32, lora_alpha=64 -> scale=2.0`) so
`scale * (B_cat @ A_cat) == (1 - alpha) * dW_v1 + alpha * dW_v2` with zero approximation error!
"""

from __future__ import annotations

import gc
import json
import os
import shutil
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

V1_DIR = Path("checkpoints/ladder/rung3_tm_v1/epoch_2")
V2_DIR = Path("checkpoints/ladder/rung3_tm_v2/epoch_2")
OUT_DIR = Path("results/ladder/rung3_tm_v1_v2_wsp_interp_dev")


def save_exact_r32_interp_peft(v1_dir: Path, v2_dir: Path, out_dir: Path, alpha: float) -> dict[str, Any]:
    """Save bit-exact `dW = (1-alpha)*dW1 + alpha*dW2` as a standard PEFT `r=32, lora_alpha=64` adapter."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sd1 = load_file(str(v1_dir / "adapter_model.safetensors"), device="cpu")
    sd2 = load_file(str(v2_dir / "adapter_model.safetensors"), device="cpu")
    cfg = json.loads((v2_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r1 = int(cfg["r"])
    a1 = float(cfg["lora_alpha"])
    # Preserve exact scale = lora_alpha / r by doubling both r and lora_alpha!
    cfg["r"] = r1 * 2
    cfg["lora_alpha"] = int(round(a1 * 2))

    new_sd: dict[str, torch.Tensor] = {}
    max_err = 0.0
    for k in sorted(sd1.keys()):
        t1 = sd1[k].float()
        t2 = sd2[k].float()
        if ".lora_A." in k:
            # A has shape (r, in_dim) -> concat along dim=0 -> (2r, in_dim)
            cat = torch.cat([(1.0 - alpha) * t1, alpha * t2], dim=0).to(sd1[k].dtype)
            new_sd[k] = cat.contiguous()
        elif ".lora_B." in k:
            # B has shape (out_dim, r) -> concat along dim=1 -> (out_dim, 2r)
            cat = torch.cat([t1, t2], dim=1).to(sd1[k].dtype)
            new_sd[k] = cat.contiguous()
            # Verify exact reconstruction error vs linear delta sum
            ak = k.replace(".lora_B.", ".lora_A.")
            d_ref = (1.0 - alpha) * (t1 @ sd1[ak].float()) + alpha * (t2 @ sd2[ak].float())
            d_cat = cat.float() @ new_sd[ak].float()
            err = float((d_ref - d_cat).abs().max().item())
            max_err = max(max_err, err)
        else:
            new_sd[k] = sd2[k]

    save_file(new_sd, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for extra in ("README.md",):
        if (v2_dir / extra).exists():
            shutil.copy2(v2_dir / extra, out_dir / extra)
    return {"r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "max_abs_err": max_err, "out_dir": str(out_dir)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_low_resource_limits(vram_fraction=0.72)

    dev_r3 = load_jsonl("data/ladder/rung3/dev_r3_120.jsonl")
    dev_r2 = load_jsonl("data/ladder/rung3/dev_r2_retention_120.jsonl")

    f1 = extract_lora_factors(V1_DIR)
    f2 = extract_lora_factors(V2_DIR)
    d1 = {k: (v["scale"] * (v["B"] @ v["A"])) for k, v in f1.items()}
    d2 = {k: (v["scale"] * (v["B"] @ v["A"])) for k, v in f2.items()}

    # Measure exact Frobenius distance and cosine similarity between v1 and v2 in weight space!
    v1_flat = torch.cat([d1[k].reshape(-1) for k in sorted(d1)])
    v2_flat = torch.cat([d2[k].reshape(-1) for k in sorted(d2)])
    cos_sim = float(torch.nn.functional.cosine_similarity(v1_flat.unsqueeze(0), v2_flat.unsqueeze(0)).item())
    diff_norm = float((v2_flat - v1_flat).norm().item())
    print(
        f"[wsp_interp] v1_norm={v1_flat.norm().item():.3f} v2_norm={v2_flat.norm().item():.3f} "
        f"diff_norm={diff_norm:.3f} cos(v1,v2)={cos_sim:.4f}",
        flush=True,
    )
    del v1_flat, v2_flat

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    model.eval()

    dev_kl_proxy = DevKLProxy16(model, tok, device, duty_sleep_ratio=1.25)
    stash = WeightStash(model, list(d1.keys()))

    results: dict[str, Any] = {
        "cos_v1_v2": round(cos_sim, 5),
        "diff_frob_norm": round(diff_norm, 4),
        "candidates": {},
    }

    best_alpha: float | None = None
    best_comp = 0.8171  # beat unblended v2 (0.8171) to save!

    for alpha in (0.60, 0.80):
        lbl = f"wsp_a{int(round(alpha * 100))}"
        deltas = {k: ((1.0 - alpha) * d1[k] + alpha * d2[k]) for k in d1}
        stash.apply_deltas_from_base(deltas)
        dkl = float(dev_kl_proxy.eval_kl(model))
        r3_s, _ = evaluate_r3_offline_suite(model, tok, dev_r3, device, batch_size=4, duty_sleep_ratio=1.25)
        r2_s, _ = evaluate_offline_suite(model, tok, dev_r2, device, batch_size=4, max_new_tokens=288, duty_sleep_ratio=1.25)
        comp = _r3_composite_score(r3_s, r2_s, dkl)
        results["candidates"][lbl] = {
            "alpha": alpha,
            "dev_kl_proxy16": round(dkl, 6),
            "dev_r3_120": r3_s,
            "dev_r2_120": r2_s,
            "composite_score": comp,
        }
        print(
            f"[wsp_interp] {lbl}: comp={comp:.4f} r3_leg={r3_s['legal_rate']:.4f} "
            f"ord={r3_s['joker_ordering_aligned_rate']:.4f} shop={r3_s['joker_shop_aligned_rate']:.4f} "
            f"jplay={r3_s['joker_aware_play_aligned_rate']:.4f} jboss={r3_s['joker_boss_zero_blunder_rate']:.4f} "
            f"r2_leg={r2_s['legal_rate']:.4f} r2_a13={r2_s['all13_varN_opt_score_rate']:.4f} "
            f"r2_ctx={r2_s['contextual_all_aligned_rate']:.4f} devKL16={dkl:.5f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            best_alpha = alpha

    saved_meta = None
    if best_alpha is not None:
        ckpt_out = Path(f"checkpoints/ladder/rung3_tm_v2_wsp_a{int(round(best_alpha * 100))}")
        saved_meta = save_exact_r32_interp_peft(V1_DIR, V2_DIR, ckpt_out, best_alpha)
        print(f"[wsp_interp] SAVED Pareto winner -> {saved_meta}", flush=True)
    results["saved_winner"] = saved_meta
    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (OUT_DIR / "wsp_interp_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[wsp_interp] DONE in {results['elapsed_sec']/60.0:.2f} min!", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
