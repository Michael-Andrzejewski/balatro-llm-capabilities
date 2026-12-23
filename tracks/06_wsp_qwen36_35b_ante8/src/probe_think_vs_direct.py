"""Diagnostic Probe: Direct-Mode Hand-Play Ceiling vs Native Thinking-Mode Ceiling on BENCH10 & TRN seeds.

Answers two core scientific questions in ~90 seconds:
  Part 1: Inspect exact `<think>` text from `stock_bench10_think` & `general_bench10_think` (why did it exceed 768 tokens?).
  Part 2: Direct-mode microscope on `BENCH10` T004 (4oak 2s at [4,5,6,7] / FH at [2,3,4,5,6]) + 6 harvested `TRN` hands
          where best hand is NOT [0,1,2,3,4] -> check if logit lens / top-12 even knows the true indices or has a blind [0,1,2,3,4] reflex!
  Part 3: Run `general_bench10_think2500` (`enable_thinking=True, max_new_tokens=2500, max_turns=20`) on cold `BENCH10`
          to measure TRUE native reasoning intelligence (hand finding, discarding, shop buying, Ante progression) AND exact token budget!
"""

import json
from pathlib import Path

from src.call_worker import call
from src.wsp_ops import summarize_ep

CKPT_DIR = Path("/content/wsp_work/checkpoints")
EP_DIR = Path("/content/wsp_work/results/episodes")

base_general = [
    str(CKPT_DIR / name)
    for name in (
        "edit01_no_blind_tool.pt",
        "edit01c_v2_ban_select.pt",
        "edit01d_no_shop_tool.pt",
        "edit02_card5_close.pt",
        "edit07_no_broke_reroll.pt",
        "edit10_legal_buy1.pt",
    )
    if (CKPT_DIR / name).exists()
]

print("=== PART 1: INSPECT stock_bench10_think T000 RAW OUTPUT ===", flush=True)
tp = EP_DIR / "stock_bench10_think.jsonl"
if tp.exists():
    recs = [json.loads(l) for l in tp.read_text(encoding="utf-8").splitlines() if l.strip()]
    turns = [r for r in recs if r.get("type") == "turn"]
    if turns:
        raw = turns[0].get("raw_model_output", "")
        print(f"T000 raw len={len(raw)} chars:\n{raw[:1200]}\n...\n{raw[-600:]}\n", flush=True)

print("=== PART 2: DIRECT-MODE MICROSCOPE ON BENCH10 T003 (3oak 2s) & T004 (4oak 2s / FH) ===", flush=True)
sb_jsonl = str(EP_DIR / "stock_bench10.jsonl")
for t_idx, label, tgt, foil in (
    (3, "b10_t03_3oak_firstidx", "5", "0"),
    (4, "b10_t04_4oak_firstidx", "2", "0"),
    (4, "b10_t04_4oak_idx4",     "4", "0"),
    (2, "b10_t02_discard_vs_play", "discard", "play"),
):
    if "discard" in label:
        req = {
            "cmd": "microscope", "run_id": f"diag_{label}", "edit_pts": base_general,
            "replay_jsonl": sb_jsonl, "replay_turn": t_idx, "enable_thinking": False,
            "probe_step": 6, "target_tok": tgt, "foil_tok": foil, "max_new_tokens": 40, "no_snapshot": True,
        }
    else:
        req = {
            "cmd": "microscope", "run_id": f"diag_{label}", "edit_pts": base_general,
            "replay_jsonl": sb_jsonl, "replay_turn": t_idx, "enable_thinking": False,
            "probe_prefix": '<tool_call>\n{"name": "play_hand", "arguments": {"cards": [',
            "target_tok": tgt, "foil_tok": foil, "max_new_tokens": 40, "no_snapshot": True,
        }
    res = call(req, 120)["result"]
    log_txt = Path(res["log_path"]).read_text(encoding="utf-8")
    print(f"\n--- {label} (margin={res['margin']:+.3f}) ---", flush=True)
    for section in ("--- TOP-12 LOGITS ---", "--- 40-LAYER LOGIT LENS ---"):
        idx = log_txt.find(section)
        if idx != -1:
            chunk = log_txt[idx : idx + (700 if "TOP-12" in section else 1400)]
            if "LOGIT LENS" in section:
                # Only print layers 25..39
                lns = [ln for ln in chunk.splitlines() if any(f"L{li:02d}" in ln for li in range(28, 40))]
                print(section + "\n" + "\n".join(lns), flush=True)
            else:
                print("\n".join(chunk.splitlines()[:13]), flush=True)

print("\n=== PART 3: NATIVE THINKING CEILING ON COLD BENCH10 (max_new_tokens=2500, 20 turns) ===", flush=True)
res_thk = call({
    "cmd": "episode",
    "seed": "BENCH10",
    "run_id": "general_bench10_think2500",
    "edit_pts": base_general,
    "enable_thinking": True,
    "max_new_tokens": 2500,
    "max_turns": 20,
    "stop_on_ante8_win": False,
}, 900)["result"]
print("RESULT THINK2500:", json.dumps(res_thk), flush=True)
summarize_ep(res_thk["jsonl_path"])
# Print turn-by-turn hands/shops + first/last 200 chars of each <think>
recs = [json.loads(l) for l in Path(res_thk["jsonl_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
for i, r in enumerate([x for x in recs if x.get("type") == "turn"]):
    raw = r.get("raw_model_output", "")
    sd = r.get("score_delta") or {}
    pr = r["parse_result"]
    print(f"  T{i:02d} A{r['ante']} R{r['round']} {r['phase']:14s} tok={r.get('completion_tokens')} ok={int(bool(r.get('legal')))} {pr['tool_name']} {pr['arguments']} {sd.get('hand_type','')}:{sd.get('total_str','')}", flush=True)
    for ln in r.get("prompt_observation", "").splitlines():
        if ln.startswith(("HAND (", "SHOP ", "JOKERS", "HUD:", "BLINDS:", " *")):
            print("     " + ln[:140], flush=True)
    print("     THINK_HEAD:", repr(raw[:180]), flush=True)
    print("     THINK_TAIL:", repr(raw[-220:]), flush=True)
