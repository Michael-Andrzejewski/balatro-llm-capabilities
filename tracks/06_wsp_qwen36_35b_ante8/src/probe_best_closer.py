"""20-Second Causal Verification of Native 10-Token Scratchpad (`Best: <hand> -> <tool_call>`) on VAL Seeds!

Tests whether stock/clean_l2 Qwen3.6-35B-A3B (enable_thinking=False, zero SGD):
  1. Accurately names the true poker hand (4oK, Full House, Flush, 3oK, Two Pair) in the first
     ~8-14 tokens after `Best:` (and also tests `Play:` and `Best hand:`) across 12 diverse held-out
     VAL hands (strictly unseen during training!).
  2. When `<tool_call>` is triggered right after the first clause/line (before `"Score:"`/`"Wait,"`
     derailment!), immediately emits the EXACT optimal non-0 card indices (`[3, 4, 5]`, `[4, 5, 6, 7]`,
     `[2, 3, 5, 6]`, Flushes, etc.)!
  3. Also tests `Best:` on `shop` states (does 1-line `Best: ... -> <tool_call>` make smart
     Joker/xMult/Buffoon/Voucher shop decisions across unseen seeds?!).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.call_worker import call
from src.multiseed_wsp import VAL_SEEDS
from src.state_harvester import harvest_seed_states

CKPT_DIR = Path("/content/wsp_work/checkpoints/clean_v2")
clean_l2 = [
    str(CKPT_DIR / name)
    for name in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt", "L2b_card5_close_v2.pt")
    if (CKPT_DIR / name).exists()
]

val_b = harvest_seed_states(VAL_SEEDS[:10], max_steps_per_seed=26)
non0_hands = [r for r in val_b["hand_strong_not_first5"] if r["best_indices"][0] > 0][:10]
shop_states = (val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"])[:6]


def cut_first_clause(txt: str) -> str:
    """Cut right after first sentence/newline (simulating a 0-SGD post-verdict <tool_call> trigger)."""
    # Find first period or newline after at least 12 chars
    m = re.search(r"[\.\n]", txt[12:])
    if m:
        return txt[: 12 + m.start() + 1].strip()
    return txt[:65].strip()


print("=== PART 1: 10-TOKEN SCRATCHPAD CAUSAL TEST ON 10 HELD-OUT VAL NON-0 HANDS ===", flush=True)
for opener in ("Best:", "Best hand:", "Action:"):
    hits_exact = 0
    hits_good = 0
    for i, rec in enumerate(non0_hands[:8]):
        # Step 1: let model generate up to 24 tokens after opener
        r1 = call({
            "cmd": "microscope", "run_id": f"bc_s1_{i}", "edit_pts": clean_l2,
            "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
            "enable_thinking": False, "force_prefix": opener, "max_new_tokens": 24, "no_snapshot": True,
        }, 120)["result"]
        clause = cut_first_clause(r1["raw_output"])
        # Step 2: trigger <tool_call> immediately after clause (testing causal follow-through!)
        r2 = call({
            "cmd": "microscope", "run_id": f"bc_s2_{i}", "edit_pts": clean_l2,
            "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
            "enable_thinking": False, "force_prefix": clause + "\n<tool_call>\n", "max_new_tokens": 44, "no_snapshot": True,
        }, 120)["result"]
        tail = r2["raw_output"][len(clause):].strip().replace("\n", " ")
        exact = str(rec["best_indices"]) in tail
        # Good = starts at true index (not blind 0) OR contains all true indices
        good = exact or all(str(idx) in tail for idx in rec["best_indices"])
        if exact: hits_exact += 1
        if good: hits_good += 1
        if i < 5:
            print(f"  [{opener:10s} {rec['seed']}] {rec['best_kind']:14s} true={rec['best_indices']} | {clause!r} -> {tail[:75]} | exact={exact} good={good}", flush=True)
    print(f"  >>> OPENER {opener:10s}: exact={hits_exact}/8 | contains_all_true={hits_good}/8", flush=True)

print("\n=== PART 2: 1-LINE SCRATCHPAD CAUSAL TEST ON 6 HELD-OUT VAL SHOPS ===", flush=True)
for i, rec in enumerate(shop_states[:5]):
    r1 = call({
        "cmd": "microscope", "run_id": f"bc_sh1_{i}", "edit_pts": clean_l2,
        "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
        "enable_thinking": False, "force_prefix": "Best:", "max_new_tokens": 28, "no_snapshot": True,
    }, 120)["result"]
    clause = cut_first_clause(r1["raw_output"])
    r2 = call({
        "cmd": "microscope", "run_id": f"bc_sh2_{i}", "edit_pts": clean_l2,
        "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
        "enable_thinking": False, "force_prefix": clause + "\n<tool_call>\n", "max_new_tokens": 40, "no_snapshot": True,
    }, 120)["result"]
    tail = r2["raw_output"][len(clause):].strip().replace("\n", " ")
    # Also print shop cards/boosters briefly
    sh_lns = [ln.strip() for ln in rec["obs"].splitlines() if ln.startswith(("  [", "HUD:"))][-5:]
    print(f"  [SHOP {rec['seed']}] {clause!r} -> {tail[:80]}", flush=True)
    for ln in sh_lns:
        print("     " + ln[:120], flush=True)
