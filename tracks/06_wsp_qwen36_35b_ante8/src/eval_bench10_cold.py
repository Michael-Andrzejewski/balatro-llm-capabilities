"""Cold Turn-0 BENCH10 generalization & ablation benchmark:
Runs 3 cold Turn-0 episodes on unseen seed BENCH10 (plus SEED2026 & UNSEEN01 quick check on base_general vs elist26):
  1. stock_bench10:   edit_pts=[] (raw stock Qwen3.6-35B-A3B BF16)
  2. general_bench10: syntax/legality-only edits (edit01, 01c_v2, 01d, 02, 07, 10)
  3. full26_bench10:  full current Cycle-26 stack (elist26, trained on BENCHMRK)
  4. full25_bench10:  Cycle-25 stack (edit20_v1 instead of edit20_v2)
Prints full turn-by-turn diagnostic transcripts for BENCH10 so we can spot every failure mode & overfit!
"""

import json
from pathlib import Path

from src.call_worker import call
from src.wsp_ops import summarize_ep

CKPT_DIR = Path("/content/wsp_work/checkpoints")

ck01    = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck01cv2 = str(CKPT_DIR / "edit01c_v2_ban_select.pt")
ck01d   = str(CKPT_DIR / "edit01d_no_shop_tool.pt")
ck02    = str(CKPT_DIR / "edit02_card5_close.pt")
ck05v2  = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
ck06    = str(CKPT_DIR / "edit06_pick_jolly.pt")
ck07    = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
ck10    = str(CKPT_DIR / "edit10_legal_buy1.pt")
ck11v2  = str(CKPT_DIR / "edit11_v2_buy_egg.pt")
ck12    = str(CKPT_DIR / "edit12_pick_mercury_pair.pt")
ck13    = str(CKPT_DIR / "edit13_open_celestial_over_tarot.pt")
ck15b   = str(CKPT_DIR / "edit15b_sell_idx1_lusty.pt")
ck16v3  = str(CKPT_DIR / "edit16_v3_legal_buy0_5of5.pt")
ck17v2  = str(CKPT_DIR / "edit17_v2_buy_burglar.pt")
ck19b   = str(CKPT_DIR / "edit19b_v2_sell_lusty3_jolly0.pt")
ck20v1  = str(CKPT_DIR / "edit20_unified_sell_guard.pt")
ck20v2  = str(CKPT_DIR / "edit20_v2_unified_sell_guard.pt")

base_general = [p for p in [ck01, ck01cv2, ck01d, ck02, ck07, ck10] if Path(p).exists()]
base_clean = [p for p in [
    ck01, ck01cv2, ck01d, ck02, ck05v2, ck06, ck07,
    ck10, ck11v2, ck12, ck13, ck15b, ck16v3, ck17v2, ck19b
] if Path(p).exists()]
elist25 = base_clean + ([ck20v1] if Path(ck20v1).exists() else [])
elist26 = base_clean + ([ck20v2] if Path(ck20v2).exists() else [])


def dump_compact(jsonl_path: str, tag: str, max_turns_detail: int = 80):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    print(f"\n--- TRANSCRIPT [{tag}] ({len(turns)} turns) ---", flush=True)
    for i, r in enumerate(turns[:max_turns_detail]):
        pr = r["parse_result"]
        sd = r.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        err = f" ERR={pr.get('error_type')}" if not r.get("legal") else ""
        print(
            f"  T{i:03d} A{r['ante']} R{r['round']} {r['phase']:14s} ${r['dollars']:3d} "
            f"ok={int(bool(r.get('legal')))} {pr['tool_name']} {pr['arguments']}{sc}{err}",
            flush=True,
        )
        # Show compact state highlights for shops, packs, blind_select, errors, or first hand of each blind
        obs = r.get("prompt_observation", "")
        if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal"):
            for ln in obs.splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "LEGAL", "ERROR")):
                    print("      " + ln[:150], flush=True)
        elif r["phase"] == "selecting_hand":
            for ln in obs.splitlines():
                if ln.startswith(("HUD:", "HAND (", "JOKERS")):
                    print("      " + ln[:150], flush=True)
    if len(turns) > max_turns_detail:
        print(f"  ... ({len(turns) - max_turns_detail} more turns omitted; showing last 20)", flush=True)
        for i, r in enumerate(turns[-20:], start=len(turns) - 20):
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            err = f" ERR={pr.get('error_type')}" if not r.get("legal") else ""
            print(
                f"  T{i:03d} A{r['ante']} R{r['round']} {r['phase']:14s} ${r['dollars']:3d} "
                f"ok={int(bool(r.get('legal')))} {pr['tool_name']} {pr['arguments']}{sc}{err}",
                flush=True,
            )


configs = [
    ("general_bench10", "BENCH10", base_general, False, 96, 600),
    ("full26_bench10",  "BENCH10", elist26,      False, 96, 600),
    ("full25_bench10",  "BENCH10", elist25,      False, 96, 600),
]

summary_rows = []
for run_id, seed, edits, think, mtok, mturns in configs:
    print(f"\n==================== {run_id} (seed={seed}, n_edits={len(edits)}, think={think}) ====================", flush=True)
    res = call({
        "cmd": "episode",
        "seed": seed,
        "run_id": run_id,
        "edit_pts": edits,
        "enable_thinking": think,
        "max_new_tokens": mtok,
        "max_turns": mturns,
        "stop_on_ante8_win": False,
    }, 600)["result"]
    print("RESULT:", json.dumps(res), flush=True)
    summarize_ep(res["jsonl_path"])
    dump_compact(res["jsonl_path"], run_id, max_turns_detail=90)
    summary_rows.append((
        run_id, seed, len(edits), think,
        res["final_ante"], res["blinds_beaten"], res["best_hand_str"],
        res["legal_turns"], res["total_turns"], res["error_breakdown"], res["won_ante8"],
    ))

# Quick cross-seed matrix on SEED2026, UNSEEN01, UNSEEN02 (stock vs general vs full26, nothink)
for extra_seed in ("SEED2026", "UNSEEN01", "UNSEEN02"):
    for tag, edits in (("stock", []), ("general", base_general), ("full26", elist26)):
        rid = f"{tag}_{extra_seed.lower()}"
        res = call({
            "cmd": "episode",
            "seed": extra_seed,
            "run_id": rid,
            "edit_pts": edits,
            "enable_thinking": False,
            "max_new_tokens": 96,
            "max_turns": 400,
            "stop_on_ante8_win": False,
        }, 420)["result"]
        summary_rows.append((
            rid, extra_seed, len(edits), False,
            res["final_ante"], res["blinds_beaten"], res["best_hand_str"],
            res["legal_turns"], res["total_turns"], res["error_breakdown"], res["won_ante8"],
        ))
        print(f"  [XSEED] {rid:20s} ante={res['final_ante']} blinds={res['blinds_beaten']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} errs={res['error_breakdown']}", flush=True)

# Now test enable_thinking=True on cold BENCH10 (stock vs general) to measure true reasoning ceiling!
for run_id, edits in (("stock_bench10_think", []), ("general_bench10_think", base_general)):
    print(f"\n==================== {run_id} (seed=BENCH10, n_edits={len(edits)}, think=True) ====================", flush=True)
    res = call({
        "cmd": "episode",
        "seed": "BENCH10",
        "run_id": run_id,
        "edit_pts": edits,
        "enable_thinking": True,
        "max_new_tokens": 768,
        "max_turns": 45,
        "stop_on_ante8_win": False,
    }, 600)["result"]
    print("RESULT:", json.dumps(res), flush=True)
    summarize_ep(res["jsonl_path"])
    dump_compact(res["jsonl_path"], run_id, max_turns_detail=50)
    summary_rows.append((
        run_id, "BENCH10", len(edits), True,
        res["final_ante"], res["blinds_beaten"], res["best_hand_str"],
        res["legal_turns"], res["total_turns"], res["error_breakdown"], res["won_ante8"],
    ))

print("\n==================== SUMMARY TABLE ====================", flush=True)
for row in summary_rows:
    print(row, flush=True)
