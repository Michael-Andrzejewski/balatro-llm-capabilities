"""Build Cycle 13 Curated No-Think Poker-Mastery + Zero-Skip + xMult-Pivot SFT dataset.

Strips `<think>...</think>` from curated V3 specialist slices (strictly BHT* seeds,
ZERO BHS7*/BHS8*/BHS9*, ZERO `skip_blind` turns!) and builds a dense 3,600-turn
No-Think SFT curriculum directly targeting Qwen3.5-2B's empirically proven weaknesses:
  - ~750 Made Flushes (non-adjacent suit recognition!)
  - ~700 Made Straights (gap straight recognition!)
  - ~350 Full House / 4oK / Straight Flush
  - ~350 Pair / Two Pair / 3oK / High Card (natural Ante 1-8 play)
  - ~450 True Strategic Discards (complement draw-keeping!)
  - ~350 Zero-Skip `select_blind` (Ante 1-6)
  - ~650 Strategic Shop / xMult Buy / Sell Pivot / Voucher / Pack / Consumable / Reorder
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_builder import is_quarantined_seed
from src.human_balatro_env import build_system_prompt

RANKS = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13, "A": 14}


def strip_think_to_toolcall(completion: str) -> str | None:
    m = re.search(r"<tool_call>.*?</tool_call>", completion, re.DOTALL)
    if not m:
        return None
    return m.group(0).strip()


def parse_hand(obs: str) -> list[tuple[int, str, str]]:
    for ln in obs.splitlines():
        if ln.startswith("HAND ("):
            return [(int(i), r, s) for i, r, s in re.findall(r"\[(\d+)\]\s+(10|[2-9JQKA])([SHCD])", ln)]
    return []


def classify_played(cards: list[tuple[int, str, str]], idxs: list[int]) -> str:
    sub = [c for c in cards if c[0] in idxs]
    if not sub:
        return "empty"
    suits = Counter(s for _, _, s in sub)
    rc = Counter(r for _, r, _ in sub)
    vals = sorted(rc.values(), reverse=True)
    is_fl = len(sub) == 5 and len(suits) == 1
    rset = sorted(set(RANKS[r] for _, r, _ in sub))
    is_st = len(sub) == 5 and len(rset) == 5 and (rset[-1] - rset[0] == 4 or rset == [2, 3, 4, 5, 14])
    if is_fl and is_st:
        return "SF"
    if vals[0] >= 4:
        return "4K"
    if len(vals) >= 2 and vals[0] == 3 and vals[1] == 2:
        return "FH"
    if is_fl:
        return "Flush"
    if is_st:
        return "Straight"
    if vals[0] == 3:
        return "3K"
    if len(vals) >= 2 and vals[0] == 2 and vals[1] == 2:
        return "2P"
    if vals[0] == 2:
        return "Pair"
    return "HighCard"


def extract_tool(tc_str: str) -> tuple[str, dict[str, Any]] | None:
    m = re.search(r"\{.*\}", tc_str, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return str(obj.get("name") or ""), dict(obj.get("arguments") or {})
    except Exception:
        return None


def main() -> None:
    rng = random.Random(1313)
    sys_prompt = build_system_prompt(enable_macros=True)

    buckets: dict[str, list[dict[str, Any]]] = {
        "flush": [],
        "straight": [],
        "fh_4k_sf": [],
        "natural_play": [],
        "discard": [],
        "select_blind": [],
        "shop_buy_sell_voucher": [],
        "pack_consumable": [],
        "reorder": [],
        "next_round_reroll": [],
    }
    seen: set[tuple[str, str]] = set()

    sources = [
        "data/specialists_v3_curated/spec_poker_drills_think.jsonl",
        "data/specialists_v3_curated/spec_shop_pivots_think.jsonl",
        "data/specialists_v3_curated/spec_endless_exec_think.jsonl",
        "data/specialists_v3/spec_hand_math.jsonl",
        "data/specialists_v3/spec_shop_econ.jsonl",
        "data/sft_highscore_v3.jsonl",
    ]

    for rel in sources:
        p = PROJECT_ROOT / rel
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                seed = str(r.get("seed") or "")
                if is_quarantined_seed(seed):
                    continue
                tc_str = strip_think_to_toolcall(str(r.get("completion") or ""))
                if not tc_str:
                    continue
                et = extract_tool(tc_str)
                if not et:
                    continue
                tname, targs = et
                if tname == "skip_blind":
                    continue  # ZERO skip_blind turns!
                prompt = str(r.get("prompt") or "")
                if not prompt:
                    continue
                key = (prompt[:240], tc_str)
                if key in seen:
                    continue
                seen.add(key)

                rec = {
                    "system": sys_prompt,
                    "prompt": prompt,
                    "completion": tc_str,
                    "weight": float(r.get("weight") or 1.0),
                    "seed": seed,
                    "ante": int(r.get("ante") or 1),
                    "phase": str(r.get("phase") or ""),
                    "tool_name": tname,
                }

                if tname == "play_hand":
                    cards = parse_hand(prompt)
                    idxs = [int(x) for x in (targs.get("cards") or [])]
                    if not cards or not idxs:
                        continue
                    ht = classify_played(cards, idxs)
                    if ht == "Flush":
                        rec["weight"] = 1.6
                        buckets["flush"].append(rec)
                    elif ht == "Straight":
                        rec["weight"] = 1.6
                        buckets["straight"].append(rec)
                    elif ht in ("FH", "4K", "SF"):
                        rec["weight"] = 1.4
                        buckets["fh_4k_sf"].append(rec)
                    elif ht in ("2P", "3K", "Pair", "HighCard"):
                        rec["weight"] = 1.0
                        buckets["natural_play"].append(rec)
                elif tname == "discard":
                    rec["weight"] = 1.2
                    buckets["discard"].append(rec)
                elif tname == "select_blind":
                    if rec["ante"] <= 8:
                        rec["weight"] = 1.3
                        buckets["select_blind"].append(rec)
                elif tname in ("buy_card", "buy_and_use", "sell_card", "redeem_voucher"):
                    rec["weight"] = 1.3
                    buckets["shop_buy_sell_voucher"].append(rec)
                elif tname in ("open_booster", "pick_pack", "skip_pack", "use_consumable"):
                    rec["weight"] = 1.1
                    buckets["pack_consumable"].append(rec)
                elif tname in ("reorder_jokers", "swap_joker", "reorder_hand", "swap_hand"):
                    rec["weight"] = 1.3
                    buckets["reorder"].append(rec)
                elif tname in ("next_round", "reroll"):
                    rec["weight"] = 1.0
                    buckets["next_round_reroll"].append(rec)

    quotas = {
        "flush": 750,
        "straight": 700,
        "fh_4k_sf": 350,
        "natural_play": 360,
        "discard": 420,
        "select_blind": 300,
        "shop_buy_sell_voucher": 420,
        "pack_consumable": 240,
        "reorder": 160,
        "next_round_reroll": 140,
    }

    selected: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}
    for bname, cap in quotas.items():
        items = buckets[bname]
        # Prefer Ante 1-8 and non-[0..4] indices slightly by shuffling within Ante<=8 first
        a18 = [x for x in items if x["ante"] <= 8]
        a9p = [x for x in items if x["ante"] > 8]
        rng.shuffle(a18)
        rng.shuffle(a9p)
        ordered = a18 + a9p
        take = ordered[:cap]
        bucket_counts[bname] = len(take)
        selected.extend(take)

    rng.shuffle(selected)
    out_path = PROJECT_ROOT / "data" / "micro_cycles" / "cycle13_poker_mastery_3840.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in selected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "out_path": str(out_path),
        "total": len(selected),
        "available_per_bucket": {k: len(v) for k, v in buckets.items()},
        "selected_per_bucket": bucket_counts,
        "quarantined_seeds_found": sum(1 for r in selected if is_quarantined_seed(r["seed"])),
        "skip_blind_count": sum(1 for r in selected if r["tool_name"] == "skip_blind"),
        "seed_prefixes": dict(Counter(str(r["seed"])[:3] for r in selected)),
    }
    (PROJECT_ROOT / "audits" / "c13_poker_mastery_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
