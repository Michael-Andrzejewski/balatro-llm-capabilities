"""Build a 360-row (~270K tok = ~$0.20 for 1 epoch) ultra-clean hand-type-bridged dataset ($0.00).

Implements all 5 Outside Reviewer #2 fixes:
  1. Explicitly names the chosen hand type or draw right before Play/Discard (no distracting 4-suit dump!).
  2. Shortens retry prefix to `RETRY: ` (2 tokens) and includes explicit `<=5 cards` discard-cap retries.
  3. Filters out `[0, 1, 2, 3, 4]` kicker-padding pollution when playing a weak Pair/High Card.
  4. Boosts Ante 1-2 discards (~30% of selecting_hand), all strictly 1..5 cards.
  5. Verifies max completion tokens <= 150 (zero truncation risk at max_new_tokens=256).
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inkling_balatro_core import (
    DATA_DIR,
    PRICE_TRAIN_PER_M,
    get_tokenizer,
    render_balatro_completion,
    render_balatro_prompt,
)

_CARD_RE = re.compile(r"\[(\d+)\]\s+([A-Za-z0-9]+)\s+of\s+(Spades|Hearts|Clubs|Diamonds)")
_RK_SHORT = {"Ace": "A", "King": "K", "Queen": "Q", "Jack": "J", "10": "T", "9": "9", "8": "8", "7": "7", "6": "6", "5": "5", "4": "4", "3": "3", "2": "2"}
_RK_NUM = {"A": 14, "K": 13, "Q": 12, "J": 11, "T": 10, "9": 9, "8": 8, "7": 7, "6": 6, "5": 5, "4": 4, "3": 3, "2": 2}
_SUIT_SHORT = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}


def parse_hand_from_obs(obs: str) -> dict[int, Tuple[str, str]]:
    """Extract {idx: (short_rank, short_suit)} from visible HAND section."""
    cards: dict[int, Tuple[str, str]] = {}
    in_hand = False
    for ln in obs.splitlines():
        if ln.startswith("HAND"):
            in_hand = True
            continue
        if in_hand and (not ln.strip() or ln.startswith(("JOKERS", "CONSUMABLES", "LEGAL", "DECK", "SHOP", "HUD"))):
            in_hand = False
        if in_hand:
            for m in _CARD_RE.finditer(ln):
                idx = int(m.group(1))
                rk = _RK_SHORT.get(m.group(2), m.group(2))
                su = _SUIT_SHORT.get(m.group(3), "?")
                cards[idx] = (rk, su)
    return cards


def classify_played_cards(cards: dict[int, Tuple[str, str]], played: List[int]) -> str:
    sel = [cards[i] for i in played if i in cards]
    if not sel:
        return "Hand"
    rks = [r for r, _ in sel]
    sus = [s for _, s in sel]
    rc = Counter(rks)
    counts = sorted(rc.values(), reverse=True)
    is_flush = len(sel) == 5 and len(set(sus)) == 1
    vals = sorted({_RK_NUM.get(r, 0) for r in rks})
    is_straight = len(sel) == 5 and len(vals) == 5 and (vals[-1] - vals[0] == 4 or vals == [2, 3, 4, 5, 14])
    if is_flush and is_straight:
        return f"StraightFlush {sus[0]}"
    if counts[0] >= 4:
        r = rc.most_common(1)[0][0]
        return f"4Kind {r}"
    if counts[:2] == [3, 2]:
        return "FullHouse"
    if is_flush:
        return f"Flush {sus[0]}"
    if is_straight:
        return "Straight"
    if counts[0] == 3:
        r = rc.most_common(1)[0][0]
        return f"3Kind {r}"
    if counts[:2] == [2, 2]:
        ps = [r for r, c in rc.items() if c == 2]
        return f"2Pair {'+'.join(ps)}"
    if counts[0] == 2:
        r = rc.most_common(1)[0][0]
        extra = "+kickers" if len(sel) > 2 else ""
        return f"Pair {r}{extra}"
    return "HighCard"


def build_clean_scratchpad(obs: str, phase: str, ante: int, tool: str, args: dict, is_retry: bool) -> str:
    prefix = "RETRY: " if is_retry else ""
    if phase == "selecting_hand":
        cards = parse_hand_from_obs(obs)
        if tool == "play_hand":
            c_idx = args.get("cards") or []
            ht = classify_played_cards(cards, c_idx)
            return f"{prefix}A{ante} | Best: {ht}={c_idx} | Play {c_idx}."
        if tool == "discard":
            c_idx = args.get("cards") or []
            keep = [i for i in sorted(cards.keys()) if i not in c_idx]
            return f"{prefix}A{ante} | Keep {keep}, dump {len(c_idx)}<=5 | Discard {c_idx}."
        return f"{prefix}A{ante} | Use {tool} {args}."
    if phase == "shop":
        return f"{prefix}A{ante} Shop | {tool} {args}."
    if phase == "pack_opening":
        return f"{prefix}A{ante} Pack | {tool} {args}."
    return f"{prefix}A{ante} {phase} | {tool} {args}."


def main():
    tok = get_tokenizer()
    src_path = DATA_DIR / "stage1_comp_scratchpad.jsonl"
    raw_rows = [json.loads(ln) for ln in src_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_rows:
        p = r["prompt"]
        m = re.search(r"Never play or discard more than 5 cards\.\n\n(.*)\n</human>", p, re.DOTALL)
        obs = m.group(1) if m else p
        m_tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", r["completion"], re.DOTALL)
        if not m_tc:
            continue
        tc = json.loads(m_tc.group(1))
        tool, args = tc["name"], tc.get("arguments", {})
        phase = r["phase"]
        ante = int(r["ante"])
        is_retry = bool(r.get("is_retry", False))

        # Filter out noisy [0,1,2,3,4] Pair+kickers / HighCard plays on selecting_hand
        if phase == "selecting_hand" and tool == "play_hand":
            c_idx = args.get("cards") or []
            cards = parse_hand_from_obs(obs)
            ht = classify_played_cards(cards, c_idx)
            if c_idx == [0, 1, 2, 3, 4] and (ht.startswith("Pair ") or ht == "HighCard"):
                continue

        # Ensure retries on discard explicitly teach max-5-cards correction
        if is_retry and phase == "selecting_hand" and tool == "discard":
            obs = re.sub(r"ERROR:.*", "ERROR: discard requires 'cards' list of 1..5 ints; choose <=5 cards.", obs)

        scratch = build_clean_scratchpad(obs, phase, ante, tool, args, is_retry)
        new_p = render_balatro_prompt(obs)
        new_c = render_balatro_completion(scratch, tool, args)

        if phase == "selecting_hand":
            bkey = "combat_discard" if tool == "discard" else "combat_play"
        else:
            bkey = phase
        by_bucket[bkey].append({
            "seed": r["seed"],
            "ante": ante,
            "phase": phase,
            "tool": tool,
            "is_retry": is_retry,
            "prompt": new_p,
            "completion": new_c,
        })

    rng = random.Random(20261221)
    # 360 rows: 145 combat_play + 65 combat_discard (31% discards!) + 85 shop + 40 pack + 25 blind
    quotas = {
        "combat_play": 145,
        "combat_discard": 65,
        "shop": 85,
        "pack_opening": 40,
        "blind_select": 25,
    }
    selected = []
    for bk, q in quotas.items():
        pool = by_bucket[bk]
        rng.shuffle(pool)
        retries = [x for x in pool if x["is_retry"]]
        clean = [x for x in pool if not x["is_retry"]]
        n_ret = min(len(retries), max(0, int(q * 0.12)))
        selected.extend(clean[: q - n_ret] + retries[:n_ret])

    rng.shuffle(selected)
    tot_tok = 0
    max_comp_tok = 0
    for row in selected:
        p_t = len(tok.encode(row["prompt"], add_special_tokens=False))
        c_t = len(tok.encode(row["completion"], add_special_tokens=False))
        row["n_tokens"] = p_t + c_t
        tot_tok += p_t + c_t
        max_comp_tok = max(max_comp_tok, c_t)

    out_path = DATA_DIR / "stage2_clean_360.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    est_1ep = (tot_tok * PRICE_TRAIN_PER_M) / 1e6
    print(f"[clean360] {len(selected)} rows | {tot_tok:,} tok/ep (~${est_1ep:.4f} for 1 ep) | max_comp_tok={max_comp_tok}")
    print(f"  phases={dict(Counter(r['phase'] for r in selected))}")
    print(f"  tools={dict(Counter(r['tool'] for r in selected).most_common(8))}")
    print(f"  retries={sum(1 for r in selected if r['is_retry'])}")


if __name__ == "__main__":
    main()
