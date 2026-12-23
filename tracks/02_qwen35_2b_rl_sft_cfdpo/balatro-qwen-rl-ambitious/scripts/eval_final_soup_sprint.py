"""Final 5-Eval Grand Exact-Delta SFT Basin Soup + Single Untouched COLD TEST50.

Pre-seeded with verified champion Soup_075_090 (VAL50=44.0%, 22/50, blinds=19.42):
  Eval 1 (no abort): Standalone C (Stage 0.95 final) on VAL50
  Eval 2 (lossless abort): 3-Way Basin Soup 1/3*(A + B + C) on VAL50
  Eval 3 (lossless abort): 2-Way Fresh-Branch Soup 1/2*(A + C) on VAL50
  Eval 4 (lossless abort): Adaptive 4th slot on VAL50:
      - if C >= 36% or 3-way beat 44%: 4-Way SWA-Basin Soup 1/4*(A + B + C300 + C)
      - else: 3-Way Anti-Overfit Soup 1/3*(A + B + C300)
  Eval 5: Single final untouched COLD TEST50 (20000..20049) on overall VAL50 champion,
          export exact stacked PEFT + soup_manifest.json, and sync to Drive.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.eval_lora_soup import _export_stacked_peft, _load_lora_pairs, _sync_soup_weights
from scripts.train_ambitious_rft import AmbitiousVLLMEngine, play_games_rolling


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    p.add_argument("--lora-a", type=Path, required=True, help="Stage 0.75 LoRA")
    p.add_argument("--lora-b", type=Path, required=True, help="Stage 0.90 LoRA")
    p.add_argument("--lora-c", type=Path, required=True, help="Stage 0.95 final LoRA")
    p.add_argument("--lora-c300", type=Path, required=True, help="Stage 0.95 upd300 LoRA")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drive-sync-dir", type=Path, default=None)
    p.add_argument("--seed-wr", type=float, default=0.44)
    p.add_argument("--seed-blinds", type=float, default=19.42)
    p.add_argument("--val-seed-start", type=int, default=15000)
    p.add_argument("--val-seeds", type=int, default=50)
    p.add_argument("--test-seed-start", type=int, default=20000)
    p.add_argument("--test-seeds", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--gpu-mem-util", type=float, default=0.80)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--total-budget-sec", type=float, default=3240.0)
    args = p.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, tuple[Path, dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict[str, Any]]] = {}
    for tag, lp in [("A", args.lora_a), ("B", args.lora_b), ("C", args.lora_c), ("C300", args.lora_c300)]:
        assert (lp / "adapter_model.safetensors").exists(), f"Missing adapter for {tag}: {lp}"
        pairs, cfg = _load_lora_pairs(lp)
        loaded[tag] = (lp, pairs, cfg)
    target_wkeys = set(loaded["A"][1].keys())
    for tag in ("B", "C", "C300"):
        assert set(loaded[tag][1].keys()) == target_wkeys, f"Key mismatch on {tag}!"

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    hf_base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False
    )
    base_target_weights = {k: v.detach().cpu().clone() for k, v in hf_base.state_dict().items() if k in target_wkeys}
    assert len(base_target_weights) == len(target_wkeys), (
        f"Base key mismatch: {len(base_target_weights)} vs {len(target_wkeys)}"
    )
    del hf_base
    gc.collect()

    engine = AmbitiousVLLMEngine(
        args.model,
        gpu_mem_util=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs,
        max_model_len=1280,
        max_num_batched_tokens=32768,
    )
    print(f"[FinalSoup] Ready in {time.perf_counter()-t_start:.1f}s | retained {len(base_target_weights)} base tensors.", flush=True)

    val_seeds = list(range(args.val_seed_start, args.val_seed_start + args.val_seeds))
    test_seeds = list(range(args.test_seed_start, args.test_seed_start + args.test_seeds))

    # Pre-seeded champion: verified Soup_075_090 = 0.5*(A + B)
    best_name = "Soup_2way_AB"
    best_tags = ["A", "B"]
    best_key = (float(args.seed_wr), float(args.seed_blinds))
    best_val: dict[str, Any] = {"win_rate": args.seed_wr, "mean_blinds": args.seed_blinds, "pre_seeded": True}
    val_history: list[dict[str, Any]] = []

    def _run_val(name: str, tags: list[str], use_abort: bool = True) -> dict[str, Any]:
        nonlocal best_name, best_tags, best_key, best_val
        t0 = time.perf_counter()
        _sync_soup_weights(engine, base_target_weights, [loaded[t][1] for t in tags])
        max_deaths_allow = None
        if use_abort:
            best_wins_int = int(round(best_key[0] * len(val_seeds)))
            max_deaths_allow = max(0, len(val_seeds) - best_wins_int)
        res = play_games_rolling(
            engine, tokenizer, val_seeds,
            shop_temp=0.0, hand_temp=0.0,
            max_new_tokens=args.max_new_tokens,
            invalid_action_mode="terminate",
            max_concurrent=len(val_seeds),
            record_traces=False,
            max_deaths_abort=max_deaths_allow,
        )
        aborted = bool(res.get("aborted", False))
        wins = sum(1 for x in res["per_seed"] if x["won"])
        tmo = sum(1 for x in res["per_seed"] if isinstance(x.get("death"), dict) and x["death"].get("timeout"))
        ill = sum(1 for x in res["per_seed"] if isinstance(x.get("death"), dict) and x["death"].get("illegal"))
        key = (float(res["win_rate"]), float(res["mean_blinds"]))
        promoted = (not aborted) and (key > best_key)
        if promoted:
            best_name = name
            best_tags = list(tags)
            best_key = key
            best_val = {
                "win_rate": res["win_rate"], "wins": wins,
                "mean_blinds": res["mean_blinds"], "legal_rate": res["legal_rate"],
                "timeouts": tmo, "illegal_deaths": ill,
            }
        rec = {
            "name": name, "tags": tags, "aborted": aborted, "promoted": promoted,
            "win_rate": res["win_rate"], "wins": wins, "n_completed": len(res["per_seed"]),
            "mean_blinds": res["mean_blinds"], "legal_rate": res["legal_rate"],
            "timeouts": tmo, "illegal_deaths": ill, "wall_sec": round(time.perf_counter() - t0, 1),
        }
        val_history.append(rec)
        (args.out_dir / "val_history.json").write_text(
            json.dumps({"best_name": best_name, "best_tags": best_tags, "best_val": best_val, "history": val_history}, indent=2),
            encoding="utf-8",
        )
        flag = " [NEW CHAMPION!]" if promoted else (" [ABORTED]" if aborted else "")
        print(
            f"  [VAL50 {name}{flag}] WR={res['win_rate']:.1%} ({wins}/{len(res['per_seed'])}) | "
            f"blinds={res['mean_blinds']:.2f} | legal={res['legal_rate']:.2%} | tmo={tmo} ill={ill} | t={rec['wall_sec']}s",
            flush=True,
        )
        return rec

    # Eval 1: Standalone C (Stage 0.95 final) — no abort so we get full signal
    r_c = _run_val("Single_C_095", ["C"], use_abort=False)
    est_val_sec = max(500.0, float(r_c["wall_sec"]))
    cold_reserve = max(1080.0, 1.35 * est_val_sec + 120.0)

    def _has_budget_for_another_val() -> bool:
        rem = args.total_budget_sec - (time.perf_counter() - t_start)
        return rem >= (cold_reserve + est_val_sec * 0.75)

    # Eval 2: Flagship 3-Way Basin Soup 1/3*(A + B + C)
    r_abc = _run_val("Soup_3way_ABC", ["A", "B", "C"], use_abort=True)

    # Eval 3: Unanchored 2-Way Parallel-Branch Soup 1/2*(B + C) = A + 0.5*(B-A) + 0.5*(C-A)
    r_bc: dict[str, Any] = {"promoted": False}
    if _has_budget_for_another_val():
        r_bc = _run_val("Soup_2way_BC", ["B", "C"], use_abort=True)
    else:
        print("[FinalSoup] Wall-clock guard: skipping Eval 3 to guarantee COLD TEST50!", flush=True)

    # Eval 4: Adaptive 4th slot
    if _has_budget_for_another_val():
        if r_c["win_rate"] >= 0.36 or r_abc["promoted"] or r_bc["promoted"]:
            _run_val("Soup_4way_SWA_AB_C300_C", ["A", "B", "C300", "C"], use_abort=True)
        else:
            _run_val("Soup_3way_AntiOverfit_AB_C300", ["A", "B", "C300"], use_abort=True)
    else:
        print("[FinalSoup] Wall-clock guard: skipping Eval 4 to guarantee COLD TEST50!", flush=True)

    print(
        f"\n[FinalSoup] SELECTED CHAMPION ON VAL50: {best_name} ({best_tags}) "
        f"-> WR={best_key[0]:.1%} | blinds={best_key[1]:.2f}",
        flush=True,
    )

    # Eval 5: Single untouched COLD TEST50 (20000..20049)
    t_test = time.perf_counter()
    _sync_soup_weights(engine, base_target_weights, [loaded[t][1] for t in best_tags])
    cold_res = play_games_rolling(
        engine, tokenizer, test_seeds,
        shop_temp=0.0, hand_temp=0.0,
        max_new_tokens=args.max_new_tokens,
        invalid_action_mode="terminate",
        max_concurrent=len(test_seeds),
        record_traces=False,
    )
    c_wins = sum(1 for x in cold_res["per_seed"] if x["won"])
    c_tmo = sum(1 for x in cold_res["per_seed"] if isinstance(x.get("death"), dict) and x["death"].get("timeout"))
    c_ill = sum(1 for x in cold_res["per_seed"] if isinstance(x.get("death"), dict) and x["death"].get("illegal"))
    cold_summary = {
        "win_rate": cold_res["win_rate"], "wins": c_wins, "n": len(test_seeds),
        "mean_blinds": cold_res["mean_blinds"], "legal_rate": cold_res["legal_rate"],
        "timeouts": c_tmo, "illegal_deaths": c_ill, "wall_sec": round(time.perf_counter() - t_test, 1),
    }
    (args.out_dir / "cold_test50_per_seed.json").write_text(json.dumps(cold_res["per_seed"], indent=2), encoding="utf-8")
    print(
        f"\n=== [OFFICIAL FINAL COLD TEST50 (20000..20049) — {best_name}] ===\n"
        f"WR={cold_res['win_rate']:.1%} ({c_wins}/{len(test_seeds)}) | "
        f"blinds={cold_res['mean_blinds']:.2f} | legal={cold_res['legal_rate']:.2%} | "
        f"tmo={c_tmo} ill={c_ill} | t={cold_summary['wall_sec']}s",
        flush=True,
    )

    manifest = {
        "init_lora": "None",
        "champion_name": best_name,
        "champion_tags": best_tags,
        "selected_checkpoints": [str(loaded[t][0]) for t in best_tags],
        "val50_champion": best_val,
        "val50_history": val_history,
        "cold_test50_champion": cold_summary,
        "total_wall_sec": round(time.perf_counter() - t_start, 1),
    }
    _export_stacked_peft(
        args.out_dir,
        [loaded[t][0] for t in best_tags],
        [loaded[t][1] for t in best_tags],
        loaded[best_tags[0]][2],
        manifest,
    )
    if args.drive_sync_dir:
        dst = args.drive_sync_dir / args.out_dir.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(args.out_dir, dst, dirs_exist_ok=True)
        print(f"[FinalSoup] Synced final champion stacked PEFT + manifest -> {dst}", flush=True)


if __name__ == "__main__":
    main()
