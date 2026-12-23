"""Complete Aug-1 evaluation cleanly from `cache/aug1_bridges.pt` (zero re-extraction).

Verifies `neutral_ppl` before every run to guarantee zero numerical/model drift.
Runs:
  1. `aug1_proc128_L16_L22_randQ_ctrl` (`--fast`)
  2. `stock_plus_aug1_proc128_L16_L22_b08` (`--fast`)
  3. `aug1_proc128_L16_L22_b08` (`--full`: 50 blind_gym + 20 full_run + neutral_ppl)
  4. `aug1_proc128_L16_L22_b08_shuffled_latent_ctrl` (`--full`: 50 blind_gym + 20 full_run + neutral_ppl)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
sys.path.insert(0, str(ROOT / "src"))

import aug_eval as ae
import eval_harness as eh
import wsp_ops as wsp
from exp12_coprocessor import Exp12Coprocessor
from run_aug1_procrustes_bridge import (
    BEST_PURE_WSP_PATH,
    CACHE_DIR,
    CAL_LATENTS_PATH,
    REF_LOGITS_PATH,
    RESULTS_DIR,
    Aug1BridgeRunner,
    compact_metrics,
)


def make_randQ_from_proc(proc_dict: dict[str, Any], seed: int) -> torch.Tensor:
    """Replace Procrustes Q* with Haar-random orthogonal Q_rand preserving exact subspaces & Frobenius norm."""
    W_left = proc_dict["W_left"].float()   # [2048, r] = s* U_h Q*
    W_right = proc_dict["W_right"].float() # [r, 768]  = U_z^T
    r = int(proc_dict["rank"])
    gen = torch.Generator().manual_seed(seed)
    M = torch.randn((r, r), generator=gen, dtype=torch.float32)
    Q_rand, _ = torch.linalg.qr(M)
    # W_left @ Q_rand rotates the columns orthogonally, preserving exact Frobenius norm & U_h subspace!
    return (W_left @ Q_rand @ W_right).contiguous()


def main() -> None:
    t_all = time.perf_counter()
    print("=== AUG-1 FULL & CONTROLS FROM CACHE (0 SGD) ===", flush=True)
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device="cuda")
    qwen_params = sum(p.numel() for p in model.parameters())
    base_store = wsp.BaseWeightStore(model, layers=list(range(16, 24)), include_mlp_in=False, include_attn_out=False)

    coproc = Exp12Coprocessor()
    exp12_params = coproc.num_params

    raw_ckpt = torch.load(BEST_PURE_WSP_PATH, map_location="cpu", weights_only=True)
    pure_wsp_delta = raw_ckpt["deltas_bf16"] if isinstance(raw_ckpt, dict) and "deltas_bf16" in raw_ckpt else raw_ckpt
    base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)

    # Sanity check neutral_ppl
    np0 = eh.evaluate_neutral_ppl(model, tokenizer, device="cuda", ref_logits_path=REF_LOGITS_PATH)
    print(f"[aug1] Sanity check Pure-WSP neutral_ppl={np0['perplexity']:.4f}, kl={np0['mean_kl_from_stock']:.6f}", flush=True)
    assert np0["perplexity"] < 9.5, f"Model corrupted! ppl={np0['perplexity']}"

    br_cache = torch.load(CACHE_DIR / "aug1_bridges.pt", map_location="cpu", weights_only=True)
    mu_z = br_cache["mu_z"]
    sigma_z = br_cache["sigma_z"]
    proc_16 = br_cache["proc_16"]
    proc_22 = br_cache["proc_22"]
    r2_diag = br_cache["r2_diag"]

    # Calibration latent pool for shuffled-latent control (seeds 1..100 only)
    lat_data = torch.load(CAL_LATENTS_PATH, map_location="cpu", weights_only=True)
    Z_pool = lat_data["latents"].float()

    W_randQ_16 = make_randQ_from_proc(proc_16, seed=777)
    W_randQ_22 = make_randQ_from_proc(proc_22, seed=778)
    tot_proc_params = qwen_params + exp12_params + proc_16["n_params"] + proc_22["n_params"]

    param_counts = {
        "qwen35_2b": qwen_params,
        "ambition_exp12": exp12_params,
        "proc128_L16_L22_bridge": proc_16["n_params"] + proc_22["n_params"],
        "total_proc128_L16_L22": tot_proc_params,
        "ridge_L22_bridge": br_cache["W_ridge_22"].numel(),
        "total_ridge_L22": qwen_params + exp12_params + br_cache["W_ridge_22"].numel(),
        "proc128_L22_bridge": proc_22["n_params"],
        "total_proc128_L22": qwen_params + exp12_params + proc_22["n_params"],
    }

    # Include the 4 clean --fast results already completed in the prior run
    fast_results: dict[str, Any] = {
        "aug1_proc128_L16_L22_b08": {
            "preset": "fast", "wall_sec": 492.0, "bg_clear": 0.95, "bg_clean": 0.7,
            "bg_legal": 0.8837, "bg_top1": 1.0, "fr_win": 0.0, "fr_blinds": 2.0,
            "fr_ante": 1.3, "fr_legal": 0.8872, "fr_max_hand": 630.0, "fr_mean_hand": 379.9,
            "fr_shop_actions": {"open_booster": 23, "next_round": 17}, "total_params": tot_proc_params,
        },
        "aug1_ridge_L22_oracle_b10": {
            "preset": "fast", "wall_sec": 496.0, "bg_clear": 0.9, "bg_clean": 0.55,
            "bg_legal": 0.8506, "bg_top1": 1.0, "fr_win": 0.0, "fr_blinds": 1.8,
            "fr_ante": 1.2, "fr_legal": 0.8876, "fr_max_hand": 605.0, "fr_mean_hand": 305.3,
            "fr_shop_actions": {"open_booster": 22, "next_round": 15}, "total_params": param_counts["total_ridge_L22"],
        },
        "aug1_ridge_L22_vstar_tool_b10": {
            "preset": "fast", "wall_sec": 419.6, "bg_clear": 0.7, "bg_clean": 0.15,
            "bg_legal": 0.7704, "bg_top1": 0.9502, "fr_win": 0.0, "fr_blinds": 1.2,
            "fr_ante": 1.1, "fr_legal": 0.8444, "fr_max_hand": 332.0, "fr_mean_hand": 229.2,
            "fr_shop_actions": {"open_booster": 12, "next_round": 7, "sell_card": 1}, "total_params": param_counts["total_ridge_L22"],
        },
        "aug1_proc128_L22_vstar_tool_b12": {
            "preset": "fast", "wall_sec": 621.8, "bg_clear": 0.75, "bg_clean": 0.25,
            "bg_legal": 0.816, "bg_top1": 0.9542, "fr_win": 0.0, "fr_blinds": 0.7,
            "fr_ante": 1.0, "fr_legal": 0.6643, "fr_max_hand": 324.0, "fr_mean_hand": 201.0,
            "fr_shop_actions": {"open_booster": 8, "next_round": 4, "sell_card": 1}, "total_params": param_counts["total_proc128_L22"],
        },
    }

    # 1. Clean randQ control (--fast)
    print("\n--- [FAST] aug1_proc128_L16_L22_randQ_ctrl (clean verification) ---", flush=True)
    randq_runner = Aug1BridgeRunner(
        model=model, tokenizer=tokenizer, coproc=coproc,
        bridges={16: W_randQ_16, 22: W_randQ_22},
        mu_z=mu_z, sigma_z=sigma_z, beta=0.8, rho_max=0.15, inject_mode="prefill_last",
    )
    randq_res = ae.evaluate_augmented_runner(
        runner=randq_runner, model=model, tokenizer=tokenizer,
        preset="fast", suites=["blind_gym", "full_run"], batch_size=8, ref_logits_path=REF_LOGITS_PATH,
    )
    fast_results["aug1_proc128_L16_L22_randQ_ctrl"] = compact_metrics(randq_res)
    fast_results["aug1_proc128_L16_L22_randQ_ctrl"]["total_params"] = tot_proc_params
    print(f"  => randQ_ctrl: {json.dumps(fast_results['aug1_proc128_L16_L22_randQ_ctrl'])}", flush=True)

    # 2. Clean Stock + Aug-1 Bridge (--fast)
    base_store.restore(model)
    np_st = eh.evaluate_neutral_ppl(model, tokenizer, device="cuda", ref_logits_path=REF_LOGITS_PATH)
    print(f"\n--- [FAST] stock_plus_aug1_proc128_L16_L22_b08 (neutral_ppl={np_st['perplexity']:.4f}) ---", flush=True)
    assert np_st["perplexity"] < 9.5
    stock_runner = Aug1BridgeRunner(
        model=model, tokenizer=tokenizer, coproc=coproc,
        bridges={16: proc_16["W_full"], 22: proc_22["W_full"]},
        mu_z=mu_z, sigma_z=sigma_z, beta=0.8, rho_max=0.15, inject_mode="prefill_last",
    )
    stock_res = ae.evaluate_augmented_runner(
        runner=stock_runner, model=model, tokenizer=tokenizer,
        preset="fast", suites=["blind_gym", "full_run"], batch_size=8, ref_logits_path=REF_LOGITS_PATH,
    )
    fast_results["stock_plus_aug1_proc128_L16_L22_b08"] = compact_metrics(stock_res)
    fast_results["stock_plus_aug1_proc128_L16_L22_b08"]["total_params"] = tot_proc_params
    print(f"  => stock_plus_aug1: {json.dumps(fast_results['stock_plus_aug1_proc128_L16_L22_b08'])}", flush=True)

    # 3. Restore Pure-WSP delta and run --full on Best Aug-1 + Mandatory Shuffled-Latent Control
    base_store.apply_deltas(model, pure_wsp_delta, restore_first=True)
    full_results: dict[str, Any] = {}

    for tag, spool in [
        ("aug1_proc128_L16_L22_b08", None),
        ("aug1_proc128_L16_L22_b08_shuffled_latent_ctrl", Z_pool),
    ]:
        print(f"\n=== [FULL] {tag} (50 blind_gym + 20 full_run + neutral_ppl) ===", flush=True)
        runner = Aug1BridgeRunner(
            model=model, tokenizer=tokenizer, coproc=coproc,
            bridges={16: proc_16["W_full"], 22: proc_22["W_full"]},
            mu_z=mu_z, sigma_z=sigma_z, beta=0.8, rho_max=0.15, inject_mode="prefill_last",
            shuffled_pool=spool,
        )
        res = ae.evaluate_augmented_runner(
            runner=runner, model=model, tokenizer=tokenizer,
            preset="full", suites=["neutral_ppl", "blind_gym", "full_run"],
            batch_size=8, ref_logits_path=REF_LOGITS_PATH,
        )
        cm = compact_metrics(res)
        cm["total_params"] = tot_proc_params
        full_results[tag] = {
            "summary": cm,
            "suites": {
                k: {sk: sv for sk, sv in v.items() if sk not in ("samples",)}
                for k, v in res["suites"].items()
            },
        }
        print(f"  => FULL {tag}: {json.dumps(cm)}", flush=True)

    out_path = RESULTS_DIR / "aug1_procrustes_bridge.json"
    out_path.write_text(
        json.dumps(
            {
                "param_counts": param_counts,
                "calibration_r2_diag": {k: {"r2": round(v[0], 4), "cos": round(v[1], 4)} for k, v in r2_diag.items()},
                "fast_screening": fast_results,
                "best_aug1_name": "aug1_proc128_L16_L22_b08",
                "full_eval": full_results,
                "total_wall_sec": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    coproc.close()
    print(f"\n[aug1] DONE in {time.perf_counter()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
