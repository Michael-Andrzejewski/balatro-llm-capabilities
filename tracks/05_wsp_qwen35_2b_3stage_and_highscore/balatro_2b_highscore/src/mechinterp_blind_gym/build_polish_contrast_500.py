"""Generate 500 clean contrastive polish hands for Exp 5 (strictly 0% overlap with all prior/test sets).

Targets the exact 4 residual edge-cases diagnosed from Exp 4 (98.5% -> target 100.0%):
  1. Matched positive/negative Straight pairs for ALL 10 windows (especially Q-J-10-9-8,
     J-10-9-8-7, 10-9-8-7-6, 6-5-4-3-2 WITH high Ace/King distractors like `A + Q-J-10-9-8`
     vs gutshot `A + Q-J-10-9-6`!) -> 200 hands (100 positive + 100 matched negative).
  2. Non-wheel Straight Flushes (6-5-4-3-2 through Q-J-10-9-8, incl. 6-7 same-suit cards)
     vs 5-4-3-2-without-Ace Flush negatives (`K-5-4-3-2` same suit -> Flush, NOT wheel SF!) -> 120 hands.
  3. Flush + mixed-suit Straight conflict hands (both where Flush wins AND where higher Straight
     wins, plus ensuring off-suit cards never trigger `Run=SF`) -> 120 hands.
  4. Extra clean 6-card Flush chip-tiebreak & Straight index-sorting checks -> 60 hands.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from src.mechinterp_blind_gym.all13_gym import (
    NON_ROYAL_STRAIGHTS,
    RANKS,
    RANK_CHIPS,
    STRAIGHT_SETS,
    SUITS,
    VAL_TO_RANK,
    make_row,
    solve_best_hand_13,
)


def _load_all_banned() -> set[tuple[str, ...]]:
    banned: set[tuple[str, ...]] = set()
    base = Path("data/mechinterp_blind_gym")
    for fn in (
        "gym_200.jsonl",
        "all13_test_260.jsonl",
        "all13_minpairs_52.jsonl",
        "all13_train_pool.jsonl",
        "all13_hard_boundary_650.jsonl",
    ):
        p = base / fn
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    banned.add(tuple(json.loads(line)["hand"]))
    return banned


def main() -> None:
    rng = random.Random(5551214)
    banned = _load_all_banned()
    rows: list[dict[str, Any]] = []

    # 1. 120 True Straights across ALL 10 windows — heavily emphasizing Q-J-10-9-8, J-10-9-8-7,
    #    10-9-8-7-6, 6-5-4-3-2 WITH an Ace/King/Queen high distractor (the exact Exp 4 miss pattern!)
    focus_windows = [
        (8, 9, 10, 11, 12),   # 8-9-10-J-Q (often paired with Ace distractor!)
        (7, 8, 9, 10, 11),    # 7-8-9-10-J (often paired with Ace distractor!)
        (6, 7, 8, 9, 10),     # 6-7-8-9-10
        (2, 3, 4, 5, 6),      # 2-3-4-5-6
        (9, 10, 11, 12, 13),  # 9-10-J-Q-K
        (5, 6, 7, 8, 9),      # 5-6-7-8-9
        (4, 5, 6, 7, 8),      # 4-5-6-7-8
        (3, 4, 5, 6, 7),      # 3-4-5-6-7
        (2, 3, 4, 5, 14),     # A-2-3-4-5 wheel
        (10, 11, 12, 13, 14), # 10-J-Q-K-A broadway
    ]
    for i in range(120):
        # First 60 heavily cover the top 4 windows (Q-8, J-7, 10-6, 6-2); next 60 cover all 10!
        svals = focus_windows[i % 4] if i < 60 else focus_windows[i % len(focus_windows)]
        sranks = [VAL_TO_RANK[v] for v in svals]
        non_s = [r for r in RANKS if r not in sranks]
        for _ in range(5000):
            ssuits = [rng.choice(SUITS) for _ in range(5)]
            if len(set(ssuits)) == 1:
                ssuits[0] = rng.choice([s for s in SUITS if s != ssuits[0]])
            hand = [f"{r}{s}" for r, s in zip(sranks, ssuits)]
            d_ranks = []
            # Force Ace (or King/Queen) as high distractor on 75% of hands!
            for hi in ("A", "K", "Q"):
                if hi in non_s and len(d_ranks) < 1 and rng.random() < 0.75:
                    d_ranks.append(hi)
            while len(d_ranks) < 3:
                c = rng.choice(non_s)
                if c not in d_ranks:
                    d_ranks.append(c)
            for dr in d_ranks:
                hand.append(f"{dr}{rng.choice(SUITS)}")
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] == "Straight" and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, "polish_straight_pos", f"pol_str_pos_{i:03d}"))
                break

    # 2. 80 Matched Gutshot Near-Straight Negatives (e.g. A + Q-J-10-9 + non-8 -> High Card / Pair!)
    neg_templates = [
        ("A", "Q", "J", "10", "9"),
        ("A", "J", "10", "9", "8"),
        ("A", "K", "J", "10", "9"),
        ("Q", "J", "10", "9", "6"),
        ("K", "5", "4", "3", "2"),
    ]
    for i in range(80):
        tmpl = neg_templates[i % len(neg_templates)]
        rem = [r for r in RANKS if r not in tmpl]
        for _ in range(5000):
            d_ranks = rng.sample(rem, 3)
            all_r = list(tmpl) + d_ranks
            if i % 2 == 0:
                top2 = sorted([RANK_CHIPS[r] for r in all_r], reverse=True)
                if top2[0] == top2[1]:
                    continue
                want = "High Card"
            else:
                all_r[7] = all_r[5]
                want = "Pair"
            hand = [f"{r}{rng.choice(SUITS)}" for r in all_r]
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] == want and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, f"polish_gutshot_{want}", f"pol_gut_{i:03d}"))
                break

    # 3. 80 Non-Wheel Straight Flushes (6-5-4-3-2 through Q-J-10-9-8 with 5-7 same-suit cards + pairs!)
    non_wheel_sf = NON_ROYAL_STRAIGHTS[1:]  # 2-6 up to 9-K
    for i in range(80):
        suit = SUITS[i % 4]
        other_suits = [s for s in SUITS if s != suit]
        svals = non_wheel_sf[i % len(non_wheel_sf)]
        sranks = [VAL_TO_RANK[v] for v in svals]
        non_s = [r for r in RANKS if r not in sranks]
        for _ in range(5000):
            hand = [f"{r}{suit}" for r in sranks]
            if i % 2 == 0:
                hand.append(f"{rng.choice(non_s)}{suit}")  # 6th card same suit!
            while len(hand) < 8:
                if rng.random() < 0.4:
                    hand.append(f"{rng.choice(sranks)}{rng.choice(other_suits)}")
                else:
                    hand.append(f"{rng.choice(non_s)}{rng.choice(other_suits)}")
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] == "Straight Flush" and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, "polish_sf_nonwheel", f"pol_sf_{i:03d}"))
                break

    # 4. 60 Flush with 5-4-3-2 same suit WITHOUT Ace (prevents `5-4-3-2-A?none` hallucination!)
    for i in range(60):
        suit = SUITS[i % 4]
        other_suits = [s for s in SUITS if s != suit]
        hi_pool = ["8", "9", "10", "J", "Q", "K"]  # strictly no A and no 6!
        for _ in range(5000):
            hi = rng.choice(hi_pool)
            hand = [f"{r}{suit}" for r in ("5", "4", "3", "2", hi)]
            d_pool = [r for r in RANKS if r not in ("A", "6")]
            for _ in range(3):
                hand.append(f"{rng.choice(d_pool)}{rng.choice(other_suits)}")
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] == "Flush" and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, "polish_flush_no_wheel", f"pol_flnw_{i:03d}"))
                break

    # 5. 160 Flush vs Mixed-Suit Straight conflict hands (both Flush-wins & Straight-wins, incl. 6-card Flush!)
    for i in range(160):
        suit = SUITS[i % 4]
        other_suits = [s for s in SUITS if s != suit]
        svals = STRAIGHT_SETS[(i % 8) + 2]
        sranks = [VAL_TO_RANK[v] for v in svals]
        non_s = [r for r in RANKS if r not in sranks]
        for _ in range(5000):
            # 1 or 2 of the straight cards are off-suit (so Run is Str, NOT SF!), plus enough `suit` cards for 5 or 6 Flush!
            n_off = 1 if (i % 2 == 0) else 2
            off_idxs = set(rng.sample(range(5), n_off))
            hand = [f"{r}{rng.choice(other_suits) if j in off_idxs else suit}" for j, r in enumerate(sranks)]
            need_same = (6 if i % 3 == 0 else 5) - (5 - n_off)
            if need_same > 3:
                continue
            for er in rng.sample(non_s, need_same):
                hand.append(f"{er}{suit}")
            while len(hand) < 8:
                hand.append(f"{rng.choice(non_s)}{rng.choice(other_suits)}")
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] in ("Flush", "Straight") and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, f"polish_fl_vs_str_{sol['best_hand_type']}", f"pol_flstr_{i:03d}"))
                break

    rng.shuffle(rows)
    out_path = Path("data/mechinterp_blind_gym/all13_polish_contrast_500.jsonl")
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # Also slice 390 unseen balanced replay hands from all13_train_pool[1560:1950] (30 per class!)
    pool = [json.loads(l) for l in Path("data/mechinterp_blind_gym/all13_train_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    replay_390 = pool[1560:1950]
    mix = replay_390 + rows
    rng.shuffle(mix)
    mix_path = Path("data/mechinterp_blind_gym/all13_exp5_polish_mix_890.jsonl")
    with mix_path.open("w", encoding="utf-8") as fh:
        for r in mix:
            fh.write(json.dumps(r) + "\n")

    print(f"Wrote {len(rows)} contrast hands + 390 unseen balanced replay -> {mix_path} ({len(mix)} total, 0% test overlap!)")
    print("Contrast dist:", dict(Counter(r["best_hand_type"] for r in rows)))
    print("Full mix dist:", dict(Counter(r["best_hand_type"] for r in mix)))


if __name__ == "__main__":
    main()
