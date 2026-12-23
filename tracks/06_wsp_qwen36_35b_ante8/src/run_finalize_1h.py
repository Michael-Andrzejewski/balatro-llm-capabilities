"""1-Hour Speedrun Milestone Consolidation, Cold Verification, Unseen Seeds & Drive Sync.
DOES NOT shut down or unassign Colab (keeps worker35b alive for post-1h Ante 8 -> naneinf push).
"""

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from src.call_worker import call
from src.wsp_ops import merge_edits, summarize_ep

t0 = time.perf_counter()
CKPT_DIR = Path("/content/wsp_work/checkpoints")
EP_DIR = Path("/content/wsp_work/results/episodes")
DRIVE_WS = Path("/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace")

# Verified 100%-legal Ante-3 champion stack from 1-hour sprint (ep6_jolly: 54/54 legal, Ante 3, 6 blinds, best=858)
best_leaves = [
    str(CKPT_DIR / "edit01_no_blind_tool.pt"),
    str(CKPT_DIR / "edit02_card5_close.pt"),
    str(CKPT_DIR / "edit05_shop_open_booster.pt"),
    str(CKPT_DIR / "edit06_pick_jolly.pt"),
]
extra_leaves = [
    str(CKPT_DIR / "edit05_v2_buffoon_only.pt"),
    str(CKPT_DIR / "edit07_no_broke_reroll.pt"),
    str(CKPT_DIR / "edit10_legal_buy1.pt"),
    str(CKPT_DIR / "edit12_pick_mercury_pair.pt"),
]

merged_pt = str(CKPT_DIR / "combined_1h_wsp.pt")
merge_edits(merged_pt, best_leaves, desc="1-Hour Milestone 0-SGD WSP Consolidated Checkpoint (Qwen3.6-35B-A3B)")

print("\n=== [1/4] ENGLISH CONTROL CHECK (combined_1h_wsp.pt) ===", flush=True)
eng_res = call({"cmd": "english_control", "edit_pts": [merged_pt], "max_new_tokens": 48}, 180)["result"]
print("ENG_CTRL:", json.dumps(eng_res, indent=2), flush=True)

print("\n=== [2/4] COLD TURN-0 PRIMARY BENCHMRK EPISODE ===", flush=True)
pri_res = call({
    "cmd": "episode",
    "seed": "BENCHMRK",
    "run_id": "milestone_1h_BENCHMRK_cold",
    "edit_pts": [merged_pt],
    "enable_thinking": False,
    "max_new_tokens": 96,
    "max_turns": 350,
    "stop_on_ante8_win": True,
}, 480)["result"]
print("PRIMARY:", json.dumps(pri_res, indent=2), flush=True)
summarize_ep(pri_res["jsonl_path"])

print("\n=== [3/4] HELD-OUT UNSEEN SEEDS (COLD TURN-0) ===", flush=True)
unseen_res = {}
for sd in ("SEED2026", "UNSEEN01"):
    ur = call({
        "cmd": "episode",
        "seed": sd,
        "run_id": f"milestone_1h_{sd}_cold",
        "edit_pts": [merged_pt],
        "enable_thinking": False,
        "max_new_tokens": 96,
        "max_turns": 200,
        "stop_on_ante8_win": True,
    }, 360)["result"]
    unseen_res[sd] = ur
    print(
        f"  UNSEEN {sd}: ante={ur['final_ante']} blinds={ur['blinds_beaten']} "
        f"won8={ur['won_ante8']} best={ur['best_hand_str']} legal={ur['legal_turns']}/{ur['total_turns']} "
        f"term={ur['termination_reason']} errs={ur['error_breakdown']}",
        flush=True,
    )

print("\n=== [4/4] SYNCING 1-HOUR MILESTONE BUNDLE TO DRIVE ===", flush=True)
bundle_local = Path("/content/wsp_work/milestone_1h_bundle")
bundle_local.mkdir(parents=True, exist_ok=True)

import torch
merged_meta = torch.load(merged_pt, map_location="cpu", weights_only=False)["meta"]

summary = {
    "milestone": "1_hour_speedrun_checkpoint",
    "speedrun_start_utc": "2026-12-19T13:21:33Z",
    "speedrun_deadline_utc": "2026-12-19T14:21:33Z",
    "completed_utc": datetime.now(timezone.utc).isoformat(),
    "finalize_elapsed_sec": round(time.perf_counter() - t0, 2),
    "model_id": "Qwen/Qwen3.6-35B-A3B",
    "merged_checkpoint": merged_pt,
    "merged_meta": merged_meta,
    "english_control": eng_res,
    "primary_BENCHMRK_cold": pri_res,
    "unseen_seeds_cold": unseen_res,
}
(bundle_local / "milestone_1h_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Copy checkpoints
for p_str in [merged_pt] + best_leaves + extra_leaves:
    p = Path(p_str)
    if p.exists():
        shutil.copy2(p, bundle_local / p.name)

# Copy key transcripts (baseline + milestone cold runs)
ep_files = [
    EP_DIR / "base0_nothink.jsonl",
    EP_DIR / "base0_nothink.txt",
    EP_DIR / "ep1_v1.jsonl",
    EP_DIR / "ep6_coupon.jsonl",
    EP_DIR / "ep8c_nohc_legalbuy1.jsonl",
]
for ep_r in [pri_res] + list(unseen_res.values()):
    ep_files.append(Path(ep_r["jsonl_path"]))
    ep_files.append(Path(ep_r["txt_path"]))
for p in ep_files:
    if p.exists():
        shutil.copy2(p, bundle_local / p.name)

drive_dest = DRIVE_WS / "milestone_1h"
drive_dest.mkdir(parents=True, exist_ok=True)
copied = []
for f in sorted(bundle_local.iterdir()):
    if f.is_file():
        shutil.copy2(f, drive_dest / f.name)
        copied.append(f.name)

print(f"SYNCED {len(copied)} files -> {drive_dest}", flush=True)
print("FILES:", copied, flush=True)
print("SUMMARY_JSON:", json.dumps({
    "completed_utc": summary["completed_utc"],
    "total_frob": merged_meta["total_frob"],
    "n_tensors": merged_meta["n_tensors"],
    "eng_leak": eng_res["leak"],
    "primary": {k: pri_res[k] for k in ("final_ante", "blinds_beaten", "won_ante8", "best_hand_str", "legal_turns", "total_turns", "termination_reason", "error_breakdown")},
    "unseen": {sd: {k: ur[k] for k in ("final_ante", "blinds_beaten", "won_ante8", "best_hand_str", "legal_turns", "total_turns", "termination_reason")} for sd, ur in unseen_res.items()},
}, indent=2), flush=True)
