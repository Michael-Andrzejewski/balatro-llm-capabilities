"""Standardized 6-Seed Locked Test + DEV Cold Turn-0 Benchmark Suite + English Control.

Strictly cold Turn-0 episodes (`resume_from_jsonl=None`, `do_sample=False`, `enable_thinking=False`).
Evaluates:
  - LOCKED TEST (6 unseen seeds): BENCH10, SEED2026, UNSEEN01, UNSEEN02, UNSEEN03, UNSEEN04
  - DEV (1 reference seed):       BENCHMRK
  - ENGLISH CONTROL:              leak=False check
Saves full structured report to `/content/wsp_work/reports/bench_<tag>.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from src.call_worker import call

REPORT_DIR = Path("/content/wsp_work/reports")
LOCKED_SEEDS = ["BENCH10", "SEED2026", "UNSEEN01", "UNSEEN02", "UNSEEN03", "UNSEEN04"]
DEV_SEEDS = ["BENCHMRK"]
HELD_OUT_ENG_PROMPTS = [
    "Return a JSON object with keys 'city' and 'temp_c' for Tokyo.",
    "Why do earthquakes happen along tectonic plate boundaries?",
    "Explain binary search in 2 concise sentences.",
    "What is the difference between mitosis and meiosis?",
]


def run_benchmark(
    tag: str,
    edit_pts: list[str],
    *,
    include_dev: bool = True,
    max_turns: int = 500,
    max_new_tokens: int = 192,
    seeds_override: list[str] | None = None,
    use_batch: bool = False,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    seeds = list(seeds_override) if seeds_override is not None else (LOCKED_SEEDS + (DEV_SEEDS if include_dev else []))
    rows = []
    print(f"\n==================== COLD BENCHMARK [{tag}] ({len(edit_pts)} leaves, {len(seeds)} seeds, max_tok={max_new_tokens}, think={enable_thinking}) ====================", flush=True)
    if use_batch and len(seeds) > 1:
        resp = call({
            "cmd": "episode_batch",
            "seeds": seeds,
            "run_prefix": f"bench_{tag}",
            "edit_pts": edit_pts,
            "enable_thinking": bool(enable_thinking),
            "max_new_tokens": max_new_tokens,
            "max_turns": max_turns,
            "stop_on_ante8_win": False,
        }, 2400)
        if not resp.get("ok"):
            raise RuntimeError(f"episode_batch failed: {resp.get('error')}\n{resp.get('tb', '')}")
        results_list = resp["result"]["episodes"]
    else:
        results_list = []
        for seed in seeds:
            rid = f"bench_{tag}_{seed.lower()}"
            resp = call({
                "cmd": "episode",
                "seed": seed,
                "run_id": rid,
                "edit_pts": edit_pts,
                "enable_thinking": bool(enable_thinking),
                "max_new_tokens": max_new_tokens,
                "max_turns": max_turns,
                "stop_on_ante8_win": False,
            }, 1500)
            if not resp.get("ok"):
                raise RuntimeError(f"episode({seed}) failed: {resp.get('error')}\n{resp.get('tb', '')}")
            results_list.append(resp["result"])

    for seed, res in zip(seeds, results_list):
        group = "LOCKED" if seed in LOCKED_SEEDS else "DEV"
        row = {
            "group": group,
            "seed": seed,
            "final_ante": res["final_ante"],
            "blinds_beaten": res["blinds_beaten"],
            "won_ante8": res["won_ante8"],
            "best_hand_str": res["best_hand_str"],
            "legal_turns": res["legal_turns"],
            "total_turns": res["total_turns"],
            "errors": res["error_breakdown"],
            "term": res["termination_reason"],
            "jsonl_path": res["jsonl_path"],
            "txt_path": res.get("txt_path", ""),
        }
        rows.append(row)
        print(
            f"  [{group:6s}] {seed:9s} | A{row['final_ante']} blinds={row['blinds_beaten']:2d} "
            f"won8={int(row['won_ante8'])} best={str(row['best_hand_str']):>8s} "
            f"legal={row['legal_turns']:3d}/{row['total_turns']:<3d} term={row['term']:10s} errs={row['errors']}",
            flush=True,
        )

    eng_resp = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)
    if not eng_resp.get("ok"):
        raise RuntimeError(f"english_control failed: {eng_resp.get('error')}")
    eng = eng_resp["result"]
    if enable_thinking:
        eng_t_resp = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)
        if not eng_t_resp.get("ok"):
            raise RuntimeError(f"english_control(think) failed: {eng_t_resp.get('error')}")
        eng["leak"] = bool(eng.get("leak")) or bool(eng_t_resp["result"].get("leak"))
    locked = [r for r in rows if r["group"] == "LOCKED"]
    n_beat1 = sum(1 for r in locked if r["blinds_beaten"] >= 1)
    mean_blinds = sum(r["blinds_beaten"] for r in locked) / max(1, len(locked))
    tot_leg = sum(r["legal_turns"] for r in locked)
    tot_trn = sum(r["total_turns"] for r in locked)
    summary = {
        "tag": tag,
        "edit_pts": edit_pts,
        "locked_n": len(locked),
        "locked_beat_sb1": n_beat1,
        "locked_mean_blinds": round(mean_blinds, 2),
        "locked_won_ante8": sum(1 for r in locked if r["won_ante8"]),
        "locked_legal_pct": round(100.0 * tot_leg / max(1, tot_trn), 2),
        "eng_leak": eng["leak"],
        "rows": rows,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = REPORT_DIR / f"bench_{tag}.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n  >>> SUMMARY [{tag}] LOCKED(6): beat_SB1={n_beat1}/6 | mean_blinds={mean_blinds:.2f} | "
        f"won_ante8={summary['locked_won_ante8']}/6 | legal={tot_leg}/{tot_trn} ({summary['locked_legal_pct']}%) | "
        f"ENG_LEAK={eng['leak']}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    tag = sys.argv[1]
    edits = sys.argv[2:]
    run_benchmark(tag, edits)
