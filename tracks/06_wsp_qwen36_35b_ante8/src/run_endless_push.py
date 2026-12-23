"""Endless & naneinf (1e308) Cold Turn-0 Runner + Drive Milestone Sync for Qwen3.6-35B-A3B 0-SGD WSP.

Runs cold Turn-0 episodes (`stop_on_ante8_win=False`, `max_turns=2500`, `do_sample=False`,
`enable_thinking=False`) across locked unseen seeds (`BENCH10`, `SEED2026`, `UNSEEN01..04`)
plus `BENCHMRK`, prints Ante-by-Ante scaling milestones (`1e4 -> 1e6 -> 1e12 -> 1e50 -> naneinf`),
verifies `ENG_LEAK=False`, and syncs checkpoints + transcripts to Drive `workspace/milestone_<tag>/`.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS, LOCKED_SEEDS

DRIVE_WS = Path("/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace")


def run_endless_milestone(
    tag: str,
    edit_pts: list[str],
    *,
    seeds: list[str] | None = None,
    max_turns: int = 2500,
    use_batch: bool = True,
) -> dict:
    seeds = seeds or (LOCKED_SEEDS + ["BENCHMRK"])
    rows = []
    print(f"\n==================== ENDLESS / NANEINF RUN [{tag}] ({len(edit_pts)} leaves, max_turns={max_turns}, batch={use_batch}) ====================", flush=True)
    if use_batch and len(seeds) > 1:
        resp = call({
            "cmd": "episode_batch",
            "seeds": seeds,
            "run_prefix": f"endless_{tag}",
            "edit_pts": edit_pts,
            "enable_thinking": False,
            "max_new_tokens": 192,
            "max_turns": max_turns,
            "stop_on_ante8_win": False,
        }, 7200)
        if not resp.get("ok"):
            raise RuntimeError(f"episode_batch failed: {resp.get('error')}\n{resp.get('tb', '')}")
        results_list = resp["result"]["episodes"]
    else:
        results_list = []
        for seed in seeds:
            rid = f"endless_{tag}_{seed.lower()}"
            resp = call({
                "cmd": "episode",
                "seed": seed,
                "run_id": rid,
                "edit_pts": edit_pts,
                "enable_thinking": False,
                "max_new_tokens": 192,
                "max_turns": max_turns,
                "stop_on_ante8_win": False,
            }, 4800)
            if not resp.get("ok"):
                raise RuntimeError(f"episode({seed}) failed: {resp.get('error')}\n{resp.get('tb', '')}")
            results_list.append(resp["result"])

    for seed, res in zip(seeds, results_list):
        rows.append(res)
        print(
            f"  [{seed:9s}] A{res['final_ante']:2d} blinds={res['blinds_beaten']:2d} won8={int(res['won_ante8'])} "
            f"best={str(res['best_hand_str']):>12s} legal={res['legal_turns']:4d}/{res['total_turns']:<4d} "
            f"term={res['termination_reason']} errs={res['error_breakdown']}",
            flush=True,
        )

    eng_resp = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64}, 180)
    if not eng_resp.get("ok"):
        raise RuntimeError(f"english_control failed: {eng_resp.get('error')}")
    eng = eng_resp["result"]
    summary = {
        "tag": tag,
        "edit_pts": edit_pts,
        "eng_leak": eng["leak"],
        "rows": rows,
    }

    # Sync milestone checkpoints & transcripts cleanly to Drive!
    m_dir = DRIVE_WS / f"milestone_{tag}"
    m_dir.mkdir(parents=True, exist_ok=True)
    (m_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ck_dir = m_dir / "checkpoints"
    ck_dir.mkdir(exist_ok=True)
    for ep in edit_pts:
        src = Path(ep)
        if src.exists():
            shutil.copy2(src, ck_dir / src.name)
    tr_dir = m_dir / "transcripts"
    tr_dir.mkdir(exist_ok=True)
    for r in rows:
        for k in ("jsonl_path", "txt_path"):
            p = Path(str(r.get(k) or ""))
            if p.exists():
                shutil.copy2(p, tr_dir / p.name)
    print(f"SYNCED MILESTONE -> {m_dir} | ENG_LEAK={eng['leak']}", flush=True)
    return summary


if __name__ == "__main__":
    tag = sys.argv[1]
    pts = sys.argv[2:]
    run_endless_milestone(tag, pts)
