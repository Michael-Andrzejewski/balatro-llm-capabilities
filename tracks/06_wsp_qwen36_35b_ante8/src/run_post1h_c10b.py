"""Post-1h Cycle 10b: Run cold Turn-0 ep10_egg_swash_mercury with hand-protected edit11_v2_buy_egg + edit12_pick_mercury_pair,
check english_control, and dump SEED2026/UNSEEN01 traces for unseen-seed diagnosis!"""

import json
from pathlib import Path

from src.call_worker import call
from src.wsp_ops import summarize_ep

CKPT_DIR = Path("/content/wsp_work/checkpoints")
ck01 = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck02 = str(CKPT_DIR / "edit02_card5_close.pt")
ck05v2 = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
ck06 = str(CKPT_DIR / "edit06_pick_jolly.pt")
ck07 = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
ck10 = str(CKPT_DIR / "edit10_legal_buy1.pt")
ck11v2 = str(CKPT_DIR / "edit11_v2_buy_egg.pt")
ck12 = str(CKPT_DIR / "edit12_pick_mercury_pair.pt")

elist10 = [ck01, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12]

print("==================== RUNNING ep10_egg_swash_mercury (COLD T0) ====================", flush=True)
r10 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep10_egg_swash_mercury",
    "edit_pts": elist10, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 450, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP10", json.dumps(r10, indent=2), flush=True)
summarize_ep(r10["jsonl_path"])

recs = [json.loads(l) for l in open(r10["jsonl_path"], encoding="utf-8") if l.strip()]
turns = [x for x in recs if x.get("type") == "turn"]
for i, r in enumerate(turns):
    if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal") or int(r.get("ante", 1)) >= max(3, int(r10["final_ante"])):
        pr = r["parse_result"]
        sd = r.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
        for ln in r["prompt_observation"].splitlines():
            if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                print("    ", ln)

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist10, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])

for sd in ("SEED2026", "UNSEEN01"):
    p = Path(f"/content/wsp_work/results/episodes/milestone_1h_{sd}_cold.jsonl")
    if p.exists():
        print(f"\n=== UNSEEN TRACE: {sd} ===")
        summarize_ep(str(p))
        urecs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        uturns = [x for x in urecs if x.get("type") == "turn"]
        for i, r in enumerate(uturns):
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("HAND (", "HUD:", "ERROR")):
                    print(f"    T{i:02d}: {ln}")
