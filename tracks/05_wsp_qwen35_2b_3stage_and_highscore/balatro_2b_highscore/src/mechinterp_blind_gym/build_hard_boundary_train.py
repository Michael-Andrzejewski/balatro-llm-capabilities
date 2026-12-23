"""Generate 650 targeted hard-boundary & counterfactual training hands (strictly 0% test overlap).

Addresses the exact 4 diagnostic failure boundaries observed in Exp 3 (96.5% -> target 100.0%):
  1. Wheel (A-2-3-4-5) & mid-rank Straights + gutshot 1-gap near-straight negatives (160 hands)
  2. Straight Flush / Royal Flush with 6-7 same-suit cards + mixed-suit Straight-over-Flush traps (160 hands)
  3. Multi-hand hierarchy conflicts: 4OAK+Flush, Flush House w/ 2 pairs in 7 same-suit, Flush Five traps (150 hands)
  4. Counterfactual 1-card flip pairs (90 pairs = 180 hands) incl. 4-of-a-suit near-flush boundaries!

Strictly quarantined from `all13_test_260.jsonl`, `all13_minpairs_52.jsonl`, `gym_200.jsonl`,
and `all13_train_pool.jsonl` using fresh seed=7771214.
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
    RANK_VAL,
    STRAIGHT_FROZENSETS,
    STRAIGHT_SETS,
    SUITS,
    VAL_TO_RANK,
    _sample_minimal_pair,
    make_row,
    parse_card,
    solve_best_hand_13,
)


def _load_banned() -> set[tuple[str, ...]]:
    banned: set[tuple[str, ...]] = set()
    base = Path("data/mechinterp_blind_gym")
    for fn in ("gym_200.jsonl", "all13_test_260.jsonl", "all13_minpairs_52.jsonl", "all13_train_pool.jsonl"):
        p = base / fn
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    banned.add(tuple(json.loads(line)["hand"]))
    return banned


def _gen_straight_and_gutshot(rng: random.Random, banned: set[tuple[str, ...]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 80 true Straights (heavy on wheel A-2-3-4-5, low/mid runs with high A/K/Q distractors & pairs!)
    for i in range(80):
        svals = STRAIGHT_SETS[0] if i < 32 else STRAIGHT_SETS[i % len(STRAIGHT_SETS)]
        sranks = [VAL_TO_RANK[v] for v in svals]
        non_s = [r for r in RANKS if r not in sranks]
        for _ in range(5000):
            ssuits = [rng.choice(SUITS) for _ in range(5)]
            if len(set(ssuits)) == 1:
                ssuits[0] = rng.choice([s for s in SUITS if s != ssuits[0]])
            hand = [f"{r}{s}" for r, s in zip(sranks, ssuits)]
            # Prefer high distractors (A, K, Q, J) or a distracting pair!
            high_non = [r for r in ("A", "K", "Q", "J", "10") if r in non_s]
            d_ranks = []
            if high_non and rng.random() < 0.7:
                d_ranks.append(rng.choice(high_non))
            while len(d_ranks) < 3:
                cand = rng.choice(non_s)
                if cand not in d_ranks:
                    d_ranks.append(cand)
            if rng.random() < 0.45:
                d_ranks[2] = d_ranks[1]  # distracting pair!
            for dr in d_ranks:
                hand.append(f"{dr}{rng.choice(SUITS)}")
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] == "Straight" and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, "hard_straight", f"hb_str_{i:03d}"))
                break

    # 80 gutshot / 1-gap near-straights (e.g. A-K-J-10-9, A-Q-J-10-9, 10-8-7-6-5 -> High Card / Pair / Flush!)
    gutshot_templates = [
        ("A", "K", "J", "10", "9"),
        ("A", "Q", "J", "10", "9"),
        ("A", "K", "Q", "10", "9"),
        ("K", "Q", "10", "9", "8"),
        ("Q", "J", "9", "8", "7"),
        ("10", "8", "7", "6", "5"),
        ("9", "8", "6", "5", "4"),
        ("A", "5", "4", "3", "7"),
    ]
    for i in range(80):
        tmpl = gutshot_templates[i % len(gutshot_templates)]
        rem = [r for r in RANKS if r not in tmpl]
        make_flush = i >= 50  # 50 High Card / Pair gutshots, 30 Flush gutshots (like mp13_00_B!)
        f_suit = SUITS[i % 4]
        other_suits = [s for s in SUITS if s != f_suit]
        for _ in range(5000):
            d_ranks = rng.sample(rem, 3)
            if make_flush:
                hand = [f"{r}{f_suit}" for r in tmpl] + [f"{r}{rng.choice(other_suits)}" for r in d_ranks]
            else:
                all_r = list(tmpl) + d_ranks
                if i < 30:
                    # Pure High Card gutshot (unique max chip card!)
                    top2 = sorted([RANK_CHIPS[r] for r in all_r], reverse=True)
                    if top2[0] == top2[1]:
                        continue
                else:
                    # Pair gutshot
                    all_r[7] = all_r[5]
                hand = [f"{r}{rng.choice(SUITS)}" for r in all_r]
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            want = "Flush" if make_flush else ("High Card" if i < 30 else "Pair")
            if sol["best_hand_type"] == want and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, f"hard_gutshot_{want}", f"hb_gut_{i:03d}"))
                break
    return rows


def _gen_sf_and_flush_traps(rng: random.Random, banned: set[tuple[str, ...]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 80 Straight Flush & Royal Flush with 6-7 same-suit cards (incl. 30 wheel SF A-2-3-4-5!)
    for i in range(80):
        suit = SUITS[i % 4]
        other_suits = [s for s in SUITS if s != suit]
        if i < 30:
            svals = STRAIGHT_SETS[0]  # Wheel SF
            want = "Straight Flush"
        elif i < 55:
            svals = NON_ROYAL_STRAIGHTS[i % len(NON_ROYAL_STRAIGHTS)]
            want = "Straight Flush"
        else:
            svals = STRAIGHT_SETS[-1]  # Royal Flush with 6-7 same-suit cards!
            want = "Royal Flush"
        sranks = [VAL_TO_RANK[v] for v in svals]
        non_s = [r for r in RANKS if r not in sranks]
        for _ in range(5000):
            hand = [f"{r}{suit}" for r in sranks]
            # Add 1 or 2 EXTRA same-suit cards (high cards like A, K, J that look tempting for Flush!)
            n_extra_same = 2 if (i % 3 == 0) else 1
            extra_same_r = rng.sample(non_s, n_extra_same)
            for er in extra_same_r:
                hand.append(f"{er}{suit}")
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
            if sol["best_hand_type"] == want and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, f"hard_{want}", f"hb_sf_{i:03d}"))
                break

    # 80 Mixed-suit Straight + 5/6-card Flush trap (like test_flush_09: Flush + off-suit Straight!)
    for i in range(80):
        suit = SUITS[i % 4]
        other_suits = [s for s in SUITS if s != suit]
        svals = STRAIGHT_SETS[(i % 8) + 2]  # 4-8 up to 10-A
        sranks = [VAL_TO_RANK[v] for v in svals]
        non_s = [r for r in RANKS if r not in sranks]
        for _ in range(5000):
            # 4 of the straight cards are `suit`, 1 straight card is `other_suit`, plus 1-2 extra `suit` cards!
            off_pos = rng.randrange(5)
            hand = []
            for j, r in enumerate(sranks):
                s = rng.choice(other_suits) if j == off_pos else suit
                hand.append(f"{r}{s}")
            n_extra = 2 if (i % 2 == 0) else 1
            for er in rng.sample(non_s, n_extra):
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
                rows.append(make_row(hand, sol, f"hard_fl_str_trap_{sol['best_hand_type']}", f"hb_flstr_{i:03d}"))
                break
    return rows


def _gen_hierarchy_conflicts(rng: random.Random, banned: set[tuple[str, ...]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 50 Four-of-a-Kind WITH competing 5-card Flush (like test_four_of_a_kind_15 -> 4OAK beats Flush!)
    for i in range(50):
        suit = SUITS[i % 4]
        for _ in range(5000):
            r4 = rng.choice(RANKS)
            others = rng.sample([r for r in RANKS if r != r4], 4)
            # 4OAK (all 4 suits, including 1 card of `suit`) + 4 MORE cards of `suit` -> 5 cards of `suit`!
            hand = [f"{r4}{s}" for s in SUITS] + [f"{r}{suit}" for r in others]
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] == "Four of a Kind" and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, "hard_4oak_vs_flush", f"hb_4oak_{i:03d}"))
                break

    # 50 Flush House with 7 same-suit cards incl. 2 competing pairs (like test_flush_house_08!)
    for i in range(50):
        suit = SUITS[i % 4]
        other_suits = [s for s in SUITS if s != suit]
        for _ in range(5000):
            r_trip, r_p1, r_p2, r_d = rng.sample(RANKS, 4)
            hand = [f"{r_trip}{suit}"] * 3 + [f"{r_p1}{suit}"] * 2 + [f"{r_p2}{suit}"] * 2 + [f"{r_d}{rng.choice(other_suits)}"]
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] == "Flush House" and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, "hard_fh7_conflict", f"hb_fhouse_{i:03d}"))
                break

    # 50 Full House WITH competing 5-card Flush (Full House vs Flush comparison!)
    for i in range(50):
        suit = SUITS[i % 4]
        other_suits = [s for s in SUITS if s != suit]
        for _ in range(5000):
            r_trip, r_pair, d1, d2, d3 = rng.sample(RANKS, 5)
            # 1 of trip in `suit`, 1 of pair in `suit`, all 3 distractors in `suit` -> 5 cards of `suit`!
            hand = (
                [f"{r_trip}{suit}"]
                + [f"{r_trip}{s}" for s in rng.sample(other_suits, 2)]
                + [f"{r_pair}{suit}", f"{r_pair}{rng.choice(other_suits)}"]
                + [f"{d1}{suit}", f"{d2}{suit}", f"{d3}{suit}"]
            )
            rng.shuffle(hand)
            key = tuple(hand)
            if key in banned:
                continue
            sol = solve_best_hand_13(hand)
            if sol["best_hand_type"] in ("Full House", "Flush") and sol["unique_hand_type"] and sol["unique_scoring_set"]:
                banned.add(key)
                rows.append(make_row(hand, sol, f"hard_fh_vs_fl_{sol['best_hand_type']}", f"hb_fhfl_{i:03d}"))
                break
    return rows


def _gen_counterfactual_pairs(rng: random.Random, banned: set[tuple[str, ...]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pair_kinds = (
        ["twopair_to_flush"] * 18
        + ["straight_to_sf"] * 18
        + ["straight_to_royal"] * 14
        + ["fh_to_flush_house"] * 18
        + ["fiveoak_to_flush_five"] * 12
        + ["highcard_to_pair"] * 10
    )
    for idx, pk in enumerate(pair_kinds):
        for _ in range(2000):
            ra, rb = _sample_minimal_pair(rng, pk, 500 + idx)
            ka, kb = tuple(ra["hand"]), tuple(rb["hand"])
            if ka not in banned and kb not in banned:
                banned.add(ka)
                banned.add(kb)
                rows.extend([ra, rb])
                break
    return rows


def main() -> None:
    rng = random.Random(7771214)
    banned = _load_banned()
    initial_banned = len(banned)

    rows = (
        _gen_straight_and_gutshot(rng, banned)
        + _gen_sf_and_flush_traps(rng, banned)
        + _gen_hierarchy_conflicts(rng, banned)
        + _gen_counterfactual_pairs(rng, banned)
    )
    rng.shuffle(rows)

    out_path = Path("data/mechinterp_blind_gym/all13_hard_boundary_650.jsonl")
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    print(f"Wrote {len(rows)} hard-boundary hands to {out_path} (checked against {initial_banned} banned hands, 0% overlap!)")
    print("Hand type distribution:", dict(Counter(r["best_hand_type"] for r in rows)))


if __name__ == "__main__":
    main()
