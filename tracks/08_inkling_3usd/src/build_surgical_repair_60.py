"""Build 60 surgical repair rows in stage1b's EXACT `Suits:/Pairs:` format ($0.00).

Targets the exact 3 verified failure modes of stage1b_dimuon_35e4:
  - 20 Flush plays (Suits count >=5 -> exact 5 Flush indices, never [0,1,2,3,4])
  - 20 Multi-pair / Trips / Full House plays (exact pair indices)
  - 20 <=5-card Discards (including 10 explicit `discard requires 'cards' list of 1..5 ints` retries)
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inkling_balatro_core import DATA_DIR, render_balatro_prompt


def main():
    src_path = DATA_DIR / "stage1_comp_scratchpad.jsonl"
    raw = [json.loads(ln) for ln in src_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    flushes, multipairs, discards = [], [], []
    for r in raw:
        if r["phase"] != "selecting_hand":
            continue
        p = r["prompt"]
        m = re.search(r"Never play or discard more than 5 cards\.\n\n(.*)\n</human>", p, re.DOTALL)
        obs = m.group(1) if m else p
        comp = r["completion"].replace("\n</solen>", "\nEND")
        m_tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", comp, re.DOTALL)
        if not m_tc:
            continue
        tc = json.loads(m_tc.group(1))
        tool, args = tc["name"], tc.get("arguments", {})
        cards = args.get("cards") or []

        if tool == "play_hand" and cards != [0, 1, 2, 3, 4]:
            if re.search(r"[SHCD]=\[[^\]]+\]\([5-9]\)", comp) and len(cards) == 5:
                flushes.append({"prompt": render_balatro_prompt(obs), "completion": comp})
            elif len(re.findall(r"[AKQJT2-9]=\[[^\]]+\]\([2-4]\)", comp)) >= 2 and len(cards) >= 4:
                multipairs.append({"prompt": render_balatro_prompt(obs), "completion": comp})
        elif tool == "discard" and 1 <= len(cards) <= 5:
            discards.append({"obs": obs, "completion": comp, "is_retry": bool(r.get("is_retry"))})

    rng = random.Random(20261221)
    rng.shuffle(flushes)
    rng.shuffle(multipairs)
    rng.shuffle(discards)

    out = []
    out.extend(flushes[:20])
    out.extend(multipairs[:20])
    for i, d in enumerate(discards[:20]):
        obs = d["obs"]
        comp = d["completion"]
        if i < 10:
            # Explicit 8-card -> <=5-card discard retry repair (cures VAL01/VAL06 forfeit!)
            obs = re.sub(r"\n\nERROR:.*", "", obs, flags=re.DOTALL)
            obs = obs.rstrip() + "\n\nERROR: Invalid action (discard requires 'cards' list of 1..5 ints). State unchanged; choose a legal action."
            if not comp.startswith("ERROR recovery:"):
                comp = "ERROR recovery: previous move illegal; check LEGAL TOOLS. " + comp
        out.append({"prompt": render_balatro_prompt(obs), "completion": comp})

    rng.shuffle(out)
    out_path = DATA_DIR / "surgical_repair_60.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[repair60] Saved {len(out)} surgical repair rows (flushes={min(20,len(flushes))}, multipairs={min(20,len(multipairs))}, discards={min(20,len(discards))}) -> {out_path}")


if __name__ == "__main__":
    main()
