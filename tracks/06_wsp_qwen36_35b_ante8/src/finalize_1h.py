"""1-Hour Speedrun Milestone Consolidation, Cold Verification, Held-Out Seeds & Drive Sync.

Usage (on Colab /content/wsp_work):
  python3 -m src.finalize_1h <json_spec_or_path>
  Spec keys:
    edit_pts: list[str]
    seeds_unseen: list[str] (default ["SEED2026", "UNSEEN01", "UNSEEN02"])
    run_tag: str (default "milestone_1h")
    max_turns: int (default 350)
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.call_worker import call
from src.wsp_ops import merge_edits, summarize_ep

DRIVE_WS = Path("/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace")
CKPT_DIR = Path("/content/wsp_work/checkpoints")


def run_finalize(spec: dict) -> dict:
    t0 = time.perf_counter()
    edit_pts = list(spec["edit_pts"])
    run_tag = str(spec.get("run_tag", "milestone_1h"))
    unseen_seeds = list(spec.get("seeds_unseen", ["SEED2026", "UNSEEN01", "UNSEEN02"]))
    max_turns = int(spec.get("max_turns", 350))
    stop_on_ante8 = bool(spec.get("stop_on_ante8_win", True))

    merged_pt = str(CKPT_DIR / f"combined_{run_tag}_wsp.pt")
    merge_edits(merged_pt, edit_pts, desc=f"Consolidated 0-SGD WSP checkpoint ({run_tag})")

    # 1. Clean English fluency control check
    print("\n=== [1/4] ENGLISH CONTROL CHECK ===", flush=True)
    r_eng = call({"cmd": "english_control", "edit_pts": [merged_pt], "max_new_tokens": 48}, 180)
    eng_res = r_eng["result"]
    print("ENG_CTRL:", json.dumps(eng_res, indent=2), flush=True)

    # 2. Cold Turn-0 primary BENCHMRK episode
    print("\n=== [2/4] COLD TURN-0 PRIMARY BENCHMRK EPISODE ===", flush=True)
    r_pri = call({
        "cmd": "episode",
        "seed": "BENCHMRK",
        "run_id": f"{run_tag}_BENCHMRK_cold",
        "edit_pts": [merged_pt],
        "enable_thinking": False,
        "max_new_tokens": 96,
        "max_turns": max_turns,
        "stop_on_ante8_win": stop_on_ante8,
    }, 600)
    pri_res = r_pri["result"]
    print("PRIMARY:", json.dumps(pri_res, indent=2), flush=True)
    summarize_ep(pri_res["jsonl_path"])

    # 3. Held-out unseen seeds (cold Turn-0)
    unseen_res = {}
    if unseen_seeds:
        print(f"\n=== [3/4] HELD-OUT UNSEEN SEEDS ({unseen_seeds}) ===", flush=True)
        for sd in unseen_seeds:
            r_u = call({
                "cmd": "episode",
                "seed": sd,
                "run_id": f"{run_tag}_{sd}_cold",
                "edit_pts": [merged_pt],
                "enable_thinking": False,
                "max_new_tokens": 96,
                "max_turns": max_turns,
                "stop_on_ante8_win": stop_on_ante8,
            }, 480)
            ur = r_u["result"]
            unseen_res[sd] = ur
            print(
                f"  UNSEEN {sd}: ante={ur['final_ante']} blinds={ur['blinds_beaten']} "
                f"won8={ur['won_ante8']} best={ur['best_hand_str']} legal={ur['legal_turns']}/{ur['total_turns']} "
                f"term={ur['termination_reason']} errs={ur['error_breakdown']}",
                flush=True,
            )

    # 4. Sync checkpoints + transcripts + summary to Drive
    print("\n=== [4/4] SYNCING ARTIFACTS TO GOOGLE DRIVE ===", flush=True)
    out_local = Path(f"/content/wsp_work/{run_tag}_bundle")
    out_local.mkdir(parents=True, exist_ok=True)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_tag": run_tag,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "merged_checkpoint": merged_pt,
        "source_leaves": edit_pts,
        "english_control": eng_res,
        "primary_BENCHMRK": pri_res,
        "unseen_seeds": unseen_res,
    }
    (out_local / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Copy merged checkpoint, source leaves, and transcripts
    for src_p in [merged_pt] + edit_pts:
        p = Path(src_p)
        if p.exists():
            shutil.copy2(p, out_local / p.name)
    for ep_r in [pri_res] + list(unseen_res.values()):
        for k in ("jsonl_path", "txt_path"):
            p = Path(ep_r[k])
            if p.exists():
                shutil.copy2(p, out_local / p.name)

    drive_dest = DRIVE_WS / run_tag
    if DRIVE_WS.exists():
        drive_dest.mkdir(parents=True, exist_ok=True)
        copied = []
        for f in out_local.iterdir():
            if f.is_file():
                shutil.copy2(f, drive_dest / f.name)
                copied.append(f.name)
        print(f"SYNCED {len(copied)} files -> {drive_dest}: {copied}", flush=True)
    else:
        print(f"WARNING: Drive workspace not found at {DRIVE_WS}; saved locally at {out_local}", flush=True)

    return summary


if __name__ == "__main__":
    arg = sys.argv[1]
    sp = json.loads(Path(arg).read_text(encoding="utf-8")) if Path(arg).is_file() else json.loads(arg)
    run_finalize(sp)
