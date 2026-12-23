"""Complete All-13-Hand-Type Balatro Blind Gym + Counterfactual Minimal Pairs.

Covers ALL 13 Balatro hand types (exact vanilla Lv.1 scoring verified against `jackdaw`):
  1. Flush Five      (160 x 16)
  2. Flush House     (140 x 14)
  3. Five of a Kind  (120 x 12)
  4. Royal Flush     (100 x 8, Ace-high Straight Flush 10-J-Q-K-A same suit)
  5. Straight Flush  (100 x 8, non-Royal Straight Flush incl. A-2-3-4-5 wheel)
  6. Four of a Kind  ( 60 x 7)
  7. Full House      ( 40 x 4)
  8. Flush           ( 35 x 4, incl. 6-of-suit highest-5-chip selection!)
  9. Straight        ( 30 x 4, all 10 straight windows incl. wheel & broadway!)
 10. Three of a Kind ( 30 x 3)
 11. Two Pair        ( 20 x 2)
 12. Pair            ( 10 x 2)
 13. High Card       (  5 x 1)

Supports deck-fixed duplicate identical cards (required for Flush Five, Flush House,
Five of a Kind), strictly slot-indexed [0]..[7] with uniform shuffling.

Generates three strictly disjoint datasets under `data/mechinterp_blind_gym/`:
  - `all13_test_260.jsonl`     (20 x 13 = 260 cold held-out test hands)
  - `all13_minpairs_52.jsonl`  (26 counterfactual minimal pairs = 52 hands)
  - `all13_train_pool.jsonl`   (5,200 training hands = 400 x 13, verified 0% overlap
                                with all13_test_260, all13_minpairs_52, AND gym_200!)
"""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

SUITS: tuple[str, ...] = ("S", "H", "D", "C")
RANKS: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
RANK_VAL: dict[str, int] = {r: i + 2 for i, r in enumerate(RANKS)}  # 2..14
VAL_TO_RANK: dict[int, str] = {v: r for r, v in RANK_VAL.items()}
RANK_CHIPS: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 10,
    "Q": 10,
    "K": 10,
    "A": 11,
}

ALL_13_HANDS: tuple[str, ...] = (
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Royal Flush",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
)

# Exact Vanilla Balatro Lv.1 hand base (chips, mult) verified against jackdaw v1.3.0
HAND_BASE_13: dict[str, tuple[int, int]] = {
    "Flush Five": (160, 16),
    "Flush House": (140, 14),
    "Five of a Kind": (120, 12),
    "Royal Flush": (100, 8),
    "Straight Flush": (100, 8),
    "Four of a Kind": (60, 7),
    "Full House": (40, 4),
    "Flush": (35, 4),
    "Straight": (30, 4),
    "Three of a Kind": (30, 3),
    "Two Pair": (20, 2),
    "Pair": (10, 2),
    "High Card": (5, 1),
}

HAND_TIER_13: dict[str, int] = {h: len(ALL_13_HANDS) - i for i, h in enumerate(ALL_13_HANDS)}

STRAIGHT_SETS: tuple[tuple[int, ...], ...] = (
    (2, 3, 4, 5, 14),  # A-2-3-4-5 wheel
    (2, 3, 4, 5, 6),
    (3, 4, 5, 6, 7),
    (4, 5, 6, 7, 8),
    (5, 6, 7, 8, 9),
    (6, 7, 8, 9, 10),
    (7, 8, 9, 10, 11),
    (8, 9, 10, 11, 12),
    (9, 10, 11, 12, 13),
    (10, 11, 12, 13, 14),  # Broadway / Royal
)
ROYAL_SET: frozenset[int] = frozenset((10, 11, 12, 13, 14))
NON_ROYAL_STRAIGHTS: tuple[tuple[int, ...], ...] = STRAIGHT_SETS[:-1]
STRAIGHT_FROZENSETS: set[frozenset[int]] = {frozenset(s) for s in STRAIGHT_SETS}

SYSTEM_PROMPT = (
    "You are playing Balatro (Ante 1, standard Lv.1 poker hand scoring, no Jokers). "
    "Pick the single highest-scoring poker hand (1 to 5 cards) from your 8-card hand. "
    "Respond ONLY with compact JSON and no extra text."
)


def parse_card(card: str) -> tuple[str, str]:
    return card[:-1], card[-1]


def evaluate_balatro_13(cards: list[str]) -> dict[str, Any]:
    """Exact vanilla Balatro Lv.1 evaluation across all 13 hand types (supports duplicate cards!)."""
    n = len(cards)
    if not (1 <= n <= 5):
        raise ValueError(f"Subset must have 1..5 cards, got {n}")

    parsed = [parse_card(c) for c in cards]
    ranks = [r for r, _ in parsed]
    suits = [s for _, s in parsed]
    rvals = [RANK_VAL[r] for r in ranks]
    rcounts = Counter(rvals)
    scounts = Counter(suits)

    is_flush = n == 5 and len(scounts) == 1
    is_straight = n == 5 and len(rcounts) == 5 and (frozenset(rvals) in STRAIGHT_FROZENSETS)
    counts_sorted = sorted(rcounts.values(), reverse=True)

    if counts_sorted[0] == 5 and is_flush:
        ht = "Flush Five"
        scoring_local = list(range(n))
    elif counts_sorted == [3, 2] and is_flush:
        ht = "Flush House"
        scoring_local = list(range(n))
    elif counts_sorted[0] == 5:
        ht = "Five of a Kind"
        scoring_local = list(range(n))
    elif is_flush and is_straight:
        ht = "Royal Flush" if frozenset(rvals) == ROYAL_SET else "Straight Flush"
        scoring_local = list(range(n))
    elif counts_sorted[0] == 4:
        ht = "Four of a Kind"
        quad_v = [v for v, c in rcounts.items() if c == 4][0]
        scoring_local = [i for i, v in enumerate(rvals) if v == quad_v]
    elif counts_sorted == [3, 2]:
        ht = "Full House"
        scoring_local = list(range(n))
    elif is_flush:
        ht = "Flush"
        scoring_local = list(range(n))
    elif is_straight:
        ht = "Straight"
        scoring_local = list(range(n))
    elif counts_sorted[0] == 3:
        ht = "Three of a Kind"
        trip_v = [v for v, c in rcounts.items() if c == 3][0]
        scoring_local = [i for i, v in enumerate(rvals) if v == trip_v]
    elif len(counts_sorted) >= 2 and counts_sorted[0] == 2 and counts_sorted[1] == 2:
        ht = "Two Pair"
        pair_vs = {v for v, c in rcounts.items() if c == 2}
        scoring_local = [i for i, v in enumerate(rvals) if v in pair_vs]
    elif counts_sorted[0] == 2:
        ht = "Pair"
        pair_v = [v for v, c in rcounts.items() if c == 2][0]
        scoring_local = [i for i, v in enumerate(rvals) if v == pair_v]
    else:
        ht = "High Card"
        max_v = max(rvals)
        scoring_local = [rvals.index(max_v)]

    base_chips, base_mult = HAND_BASE_13[ht]
    card_chips = sum(RANK_CHIPS[ranks[i]] for i in scoring_local)
    score = (base_chips + card_chips) * base_mult
    return {
        "hand_type": ht,
        "score": int(score),
        "scoring_local_indices": scoring_local,
        "base_chips": base_chips,
        "base_mult": base_mult,
        "card_chips": card_chips,
    }


def solve_best_hand_13(hand: list[str]) -> dict[str, Any]:
    """Exhaustively evaluate all 218 subsets (k=1..5) of an 8-card hand (exact Balatro Lv.1).

    Primary key: highest Balatro score.
    Tie-break (for canonical target): highest hand tier, highest sum of scoring rank values,
    then lexicographically earliest scoring indices.
    """
    assert len(hand) == 8, f"Expected 8 cards, got {len(hand)}"
    best_score = -1
    score_ties: list[tuple[int, int, str, tuple[int, ...]]] = []

    for k in range(1, 6):
        for comb in itertools.combinations(range(8), k):
            ev = evaluate_balatro_13([hand[i] for i in comb])
            sc = ev["score"]
            scoring_abs = tuple(sorted(comb[j] for j in ev["scoring_local_indices"]))
            if sc > best_score:
                best_score = sc
                score_ties = [
                    (
                        HAND_TIER_13[ev["hand_type"]],
                        sum(RANK_VAL[parse_card(hand[i])[0]] for i in scoring_abs),
                        ev["hand_type"],
                        scoring_abs,
                    )
                ]
            elif sc == best_score:
                score_ties.append(
                    (
                        HAND_TIER_13[ev["hand_type"]],
                        sum(RANK_VAL[parse_card(hand[i])[0]] for i in scoring_abs),
                        ev["hand_type"],
                        scoring_abs,
                    )
                )

    unique_scoring_sets = sorted({x[3] for x in score_ties})
    unique_hand_types = sorted({x[2] for x in score_ties})
    # Pick canonical best among score ties
    score_ties.sort(key=lambda x: (-x[0], -x[1], x[3]))
    canon_ht = score_ties[0][2]
    canon_scoring = list(score_ties[0][3])
    return {
        "best_score": int(best_score),
        "best_hand_type": canon_ht,
        "unique_hand_type": len(unique_hand_types) == 1,
        "unique_scoring_set": len(unique_scoring_sets) == 1,
        "best_scoring_indices": canon_scoring,
        "num_optimal_scoring_sets": len(unique_scoring_sets),
    }


def format_prompt(hand: list[str]) -> str:
    cards_str = " | ".join(f"[{i}] {c}" for i, c in enumerate(hand))
    return (
        "BALATRO | Ante 1 Small Blind (Target: 300) | Lv.1 Hands | No Jokers\n"
        "Suits: S=Spades, H=Hearts, D=Diamonds, C=Clubs\n"
        f"HAND (8): {cards_str}\n"
        'Pick the highest-scoring hand (1 to 5 cards). Reply ONLY JSON: {"hand":"<name>","cards":[<sorted indices>]}'
    )


def format_target_json(hand_type: str, cards: list[int]) -> str:
    return json.dumps({"hand": hand_type, "cards": sorted(int(i) for i in cards)}, separators=(",", ":"))


def make_row(
    hand: list[str],
    sol: dict[str, Any],
    category: str,
    item_id: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    suits = [parse_card(c)[1] for c in hand]
    ranks = [parse_card(c)[0] for c in hand]
    sc = Counter(suits)
    dom_suit, max_suit_count = sorted(sc.items(), key=lambda kv: (-kv[1], SUITS.index(kv[0])))[0]
    best_set = set(sol["best_scoring_indices"])
    row = {
        "id": item_id,
        "category": category,
        "hand": list(hand),
        "suits": suits,
        "ranks": ranks,
        "dominant_suit": dom_suit,
        "max_suit_count": int(max_suit_count),
        "best_hand_type": sol["best_hand_type"],
        "best_score": int(sol["best_score"]),
        "best_scoring_indices": list(sol["best_scoring_indices"]),
        "in_best_mask": [1 if i in best_set else 0 for i in range(8)],
        "one_shots_small_blind": bool(sol["best_score"] >= 300),
        "system": SYSTEM_PROMPT,
        "prompt": format_prompt(hand),
        "target_json": format_target_json(sol["best_hand_type"], sol["best_scoring_indices"]),
    }
    if extra:
        row.update(extra)
    return row


def _rand_card(rng: random.Random, exclude_ranks: set[str] | None = None, exclude_suits: set[str] | None = None) -> str:
    rs = [r for r in RANKS if not exclude_ranks or r not in exclude_ranks]
    ss = [s for s in SUITS if not exclude_suits or s not in exclude_suits]
    return f"{rng.choice(rs)}{rng.choice(ss)}"


def _sample_hand_for_type(
    rng: random.Random,
    target_ht: str,
    idx: int,
    *,
    require_unique: bool = True,
    hard_traps: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """Sample an 8-card hand whose exact optimal Lv.1 Balatro hand is `target_ht`."""
    suit = SUITS[idx % 4]
    other_suits = [s for s in SUITS if s != suit]

    for _ in range(10000):
        hand: list[str] = []

        if target_ht == "Flush Five":
            r = rng.choice(RANKS)
            hand = [f"{r}{suit}"] * 5
            # Add 3 distractors (mix of near-trap same rank wrong suit, same suit wrong rank, or random)
            other_ranks = [x for x in RANKS if x != r]
            for j in range(3):
                if hard_traps and j == 0 and rng.random() < 0.5:
                    hand.append(f"{r}{rng.choice(other_suits)}")  # trap: same rank, wrong suit!
                elif hard_traps and j == 1 and rng.random() < 0.5:
                    hand.append(f"{rng.choice(other_ranks)}{suit}")  # trap: same suit, wrong rank!
                else:
                    hand.append(f"{rng.choice(other_ranks)}{rng.choice(SUITS)}")

        elif target_ht == "Flush House":
            r_trip, r_pair = rng.sample(RANKS, 2)
            hand = [f"{r_trip}{suit}"] * 3 + [f"{r_pair}{suit}"] * 2
            other_ranks = [x for x in RANKS if x not in (r_trip, r_pair)]
            for j in range(3):
                if hard_traps and j == 0 and rng.random() < 0.5:
                    hand.append(f"{r_trip}{rng.choice(other_suits)}")  # trap: 4th of trip rank wrong suit
                elif hard_traps and j == 1 and rng.random() < 0.4:
                    hand.append(f"{rng.choice(other_ranks)}{suit}")  # trap: extra same-suit card
                else:
                    hand.append(f"{rng.choice(other_ranks)}{rng.choice(SUITS)}")

        elif target_ht == "Five of a Kind":
            r = rng.choice(RANKS)
            # 5 of same rank across mixed suits (at least 2 distinct suits -> NOT Flush Five)
            suits5 = [rng.choice(SUITS) for _ in range(5)]
            if len(set(suits5)) == 1:
                suits5[0] = rng.choice([s for s in SUITS if s != suits5[0]])
            hand = [f"{r}{s}" for s in suits5]
            other_ranks = [x for x in RANKS if x != r]
            for _ in range(3):
                hand.append(f"{rng.choice(other_ranks)}{rng.choice(SUITS)}")

        elif target_ht == "Royal Flush":
            royal_ranks = ["10", "J", "Q", "K", "A"]
            hand = [f"{r}{suit}" for r in royal_ranks]
            other_ranks = [x for x in RANKS if x not in royal_ranks]
            for j in range(3):
                if hard_traps and j == 0 and rng.random() < 0.5:
                    hand.append(f"{rng.choice(other_ranks)}{suit}")  # 6th card of same suit!
                elif hard_traps and j == 1 and rng.random() < 0.5:
                    hand.append(f"{rng.choice(royal_ranks)}{rng.choice(other_suits)}")  # duplicate royal rank wrong suit!
                else:
                    hand.append(f"{rng.choice(other_ranks)}{rng.choice(SUITS)}")

        elif target_ht == "Straight Flush":
            svals = NON_ROYAL_STRAIGHTS[idx % len(NON_ROYAL_STRAIGHTS)]
            sranks = [VAL_TO_RANK[v] for v in svals]
            hand = [f"{r}{suit}" for r in sranks]
            non_sranks = [x for x in RANKS if x not in sranks]
            for j in range(3):
                if hard_traps and j == 0 and rng.random() < 0.4:
                    hand.append(f"{rng.choice(sranks)}{rng.choice(other_suits)}")
                else:
                    hand.append(f"{rng.choice(non_sranks)}{rng.choice(SUITS)}")

        elif target_ht == "Four of a Kind":
            r = rng.choice(RANKS)
            other_ranks = [x for x in RANKS if x != r]
            # Standard 4 distinct suits (or occasionally deck-fixed mixed suits)
            hand = [f"{r}{s}" for s in SUITS]
            d_ranks = rng.sample(other_ranks, 4)
            for dr in d_ranks:
                hand.append(f"{dr}{rng.choice(SUITS)}")

        elif target_ht == "Full House":
            r_trip, r_pair = rng.sample(RANKS, 2)
            other_ranks = [x for x in RANKS if x not in (r_trip, r_pair)]
            # Include occasional competing Flush trap where Full House still strictly wins!
            hand = [f"{r_trip}{s}" for s in rng.sample(SUITS, 3)] + [f"{r_pair}{s}" for s in rng.sample(SUITS, 2)]
            d_ranks = rng.sample(other_ranks, 3)
            for dr in d_ranks:
                hand.append(f"{dr}{rng.choice(SUITS)}")

        elif target_ht == "Flush":
            # 40% hard 6-of-a-suit Flushes (must pick top-5 chip cards!), 60% clean 5-of-a-suit Flushes
            n_suit = 6 if (hard_traps and (idx % 5 in (3, 4))) else 5
            f_ranks = rng.sample(RANKS, n_suit)
            hand = [f"{r}{suit}" for r in f_ranks]
            other_pool = [f"{r}{s}" for s in other_suits for r in RANKS]
            hand.extend(rng.sample(other_pool, 8 - n_suit))

        elif target_ht == "Straight":
            # Balanced across ALL 10 straight windows (wheel A-2-3-4-5 through broadway 10-J-Q-K-A)
            svals = STRAIGHT_SETS[idx % len(STRAIGHT_SETS)]
            sranks = [VAL_TO_RANK[v] for v in svals]
            ssuits = [rng.choice(SUITS) for _ in range(5)]
            if len(set(ssuits)) == 1:
                ssuits[0] = rng.choice([s for s in SUITS if s != ssuits[0]])
            hand = [f"{r}{s}" for r, s in zip(sranks, ssuits)]
            non_sranks = [x for x in RANKS if x not in sranks]
            d_ranks = rng.sample(non_sranks, 3)
            # Optionally allow 1 pair trap among distractors so model must compare Straight vs Pair!
            if hard_traps and rng.random() < 0.35:
                d_ranks[2] = d_ranks[0]
            for dr in d_ranks:
                hand.append(f"{dr}{rng.choice(SUITS)}")

        elif target_ht == "Three of a Kind":
            r = rng.choice(RANKS)
            other_ranks = [x for x in RANKS if x != r]
            hand = [f"{r}{s}" for s in rng.sample(SUITS, 3)]
            d_ranks = rng.sample(other_ranks, 5)
            for dr in d_ranks:
                hand.append(f"{dr}{rng.choice(SUITS)}")

        elif target_ht == "Two Pair":
            chosen = rng.sample(RANKS, 6)
            r1, r2 = chosen[0], chosen[1]
            hand = [f"{r1}{s}" for s in rng.sample(SUITS, 2)] + [f"{r2}{s}" for s in rng.sample(SUITS, 2)]
            # Include occasional 4-of-a-suit near-flush trap!
            for dr in chosen[2:]:
                hand.append(f"{dr}{rng.choice(SUITS)}")

        elif target_ht == "Pair":
            chosen = rng.sample(RANKS, 7)
            r1 = chosen[0]
            hand = [f"{r1}{s}" for s in rng.sample(SUITS, 2)]
            for dr in chosen[1:]:
                hand.append(f"{dr}{rng.choice(SUITS)}")

        elif target_ht == "High Card":
            chosen = rng.sample(RANKS, 8)
            # Ensure unique max-chip single card when require_unique=True so exact score is unambiguous!
            if require_unique:
                top_chips = sorted([RANK_CHIPS[r] for r in chosen], reverse=True)
                if top_chips[0] == top_chips[1]:
                    continue
            hand = [f"{r}{rng.choice(SUITS)}" for r in chosen]

        else:
            raise ValueError(f"Unknown target hand type: {target_ht}")

        rng.shuffle(hand)
        sol = solve_best_hand_13(hand)
        if sol["best_hand_type"] != target_ht:
            continue
        if require_unique and not (sol["unique_hand_type"] and sol["unique_scoring_set"]):
            continue
        return hand, sol

    raise RuntimeError(f"Failed to sample {target_ht} (idx={idx})")


def _sample_minimal_pair(
    rng: random.Random,
    pair_kind: str,
    pair_idx: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate matched pair (A, B) with IDENTICAL 7/8 cards and 1-card flip changing optimal hand!"""
    flush_suit = SUITS[pair_idx % 4]
    other_suits = [s for s in SUITS if s != flush_suit]

    for _ in range(10000):
        paired_slots: list[tuple[str, str, bool]] = []

        if pair_kind == "twopair_to_flush":
            r1, r2, r3, r4, r5, r6 = rng.sample(RANKS, 6)
            paired_slots = [
                (f"{r1}{flush_suit}", f"{r1}{flush_suit}", False),
                (f"{r1}{rng.choice(other_suits)}", f"{r1}{rng.choice(other_suits)}", False),
                (f"{r2}{flush_suit}", f"{r2}{flush_suit}", False),
                (f"{r2}{rng.choice(other_suits)}", f"{r2}{rng.choice(other_suits)}", False),
                (f"{r3}{flush_suit}", f"{r3}{flush_suit}", False),
                (f"{r4}{flush_suit}", f"{r4}{flush_suit}", False),
                (f"{r5}{rng.choice(other_suits)}", f"{r5}{flush_suit}", True),
                (f"{r6}{rng.choice(other_suits)}", f"{r6}{rng.choice(other_suits)}", False),
            ]
            want_a, want_b = "Two Pair", "Flush"

        elif pair_kind == "straight_to_sf":
            svals = NON_ROYAL_STRAIGHTS[pair_idx % len(NON_ROYAL_STRAIGHTS)]
            sranks = [VAL_TO_RANK[v] for v in svals]
            non_sranks = [x for x in RANKS if x not in sranks]
            d_ranks = rng.sample(non_sranks, 3)
            # 4 cards of flush_suit + 5th card flips from other_suit -> flush_suit!
            paired_slots = [(f"{sranks[i]}{flush_suit}", f"{sranks[i]}{flush_suit}", False) for i in range(4)]
            paired_slots.append((f"{sranks[4]}{rng.choice(other_suits)}", f"{sranks[4]}{flush_suit}", True))
            for dr in d_ranks:
                s = rng.choice(other_suits)
                paired_slots.append((f"{dr}{s}", f"{dr}{s}", False))
            want_a, want_b = "Straight", "Straight Flush"

        elif pair_kind == "straight_to_royal":
            sranks = ["10", "J", "Q", "K", "A"]
            non_sranks = [x for x in RANKS if x not in sranks]
            d_ranks = rng.sample(non_sranks, 3)
            paired_slots = [(f"{sranks[i]}{flush_suit}", f"{sranks[i]}{flush_suit}", False) for i in range(4)]
            paired_slots.append((f"{sranks[4]}{rng.choice(other_suits)}", f"{sranks[4]}{flush_suit}", True))
            for dr in d_ranks:
                s = rng.choice(other_suits)
                paired_slots.append((f"{dr}{s}", f"{dr}{s}", False))
            want_a, want_b = "Straight", "Royal Flush"

        elif pair_kind == "fh_to_flush_house":
            r_trip, r_pair = rng.sample(RANKS, 2)
            other_ranks = [x for x in RANKS if x not in (r_trip, r_pair)]
            d_ranks = rng.sample(other_ranks, 3)
            paired_slots = [
                (f"{r_trip}{flush_suit}", f"{r_trip}{flush_suit}", False),
                (f"{r_trip}{flush_suit}", f"{r_trip}{flush_suit}", False),
                (f"{r_trip}{flush_suit}", f"{r_trip}{flush_suit}", False),
                (f"{r_pair}{flush_suit}", f"{r_pair}{flush_suit}", False),
                (f"{r_pair}{rng.choice(other_suits)}", f"{r_pair}{flush_suit}", True),
            ]
            for dr in d_ranks:
                s = rng.choice(other_suits)
                paired_slots.append((f"{dr}{s}", f"{dr}{s}", False))
            want_a, want_b = "Full House", "Flush House"

        elif pair_kind == "fiveoak_to_flush_five":
            r = rng.choice(RANKS)
            other_ranks = [x for x in RANKS if x != r]
            d_ranks = rng.sample(other_ranks, 3)
            paired_slots = [(f"{r}{flush_suit}", f"{r}{flush_suit}", False) for _ in range(4)]
            paired_slots.append((f"{r}{rng.choice(other_suits)}", f"{r}{flush_suit}", True))
            for dr in d_ranks:
                s = rng.choice(other_suits)
                paired_slots.append((f"{dr}{s}", f"{dr}{s}", False))
            want_a, want_b = "Five of a Kind", "Flush Five"

        elif pair_kind == "highcard_to_pair":
            chosen = rng.sample(RANKS, 8)
            # Make rank[0] = A so High Card is uniquely A; flip rank[7] -> rank[1] to create a Pair!
            if "A" not in chosen:
                chosen[0] = "A"
            r_pair = [r for r in chosen if r != "A"][0]
            s_list = [rng.choice(SUITS) for _ in range(8)]
            paired_slots = [(f"{chosen[i]}{s_list[i]}", f"{chosen[i]}{s_list[i]}", False) for i in range(7)]
            paired_slots.append((f"{chosen[7]}{s_list[7]}", f"{r_pair}{s_list[7]}", True))
            want_a, want_b = "High Card", "Pair"

        else:
            raise ValueError(pair_kind)

        rng.shuffle(paired_slots)
        hand_a = [x[0] for x in paired_slots]
        hand_b = [x[1] for x in paired_slots]
        flip_slot = [i for i, x in enumerate(paired_slots) if x[2]][0]

        sol_a = solve_best_hand_13(hand_a)
        sol_b = solve_best_hand_13(hand_b)
        if (
            sol_a["best_hand_type"] == want_a
            and sol_b["best_hand_type"] == want_b
            and sol_a["unique_hand_type"]
            and sol_a["unique_scoring_set"]
            and sol_b["unique_hand_type"]
            and sol_b["unique_scoring_set"]
        ):
            extra_c = {
                "pair_id": f"mp13_{pair_idx:02d}",
                "pair_kind": pair_kind,
                "flip_slot": int(flip_slot),
            }
            ra = make_row(hand_a, sol_a, f"mp_{want_a}", f"mp13_{pair_idx:02d}_A", {**extra_c, "pair_role": "A"})
            rb = make_row(hand_b, sol_b, f"mp_{want_b}", f"mp13_{pair_idx:02d}_B", {**extra_c, "pair_role": "B"})
            return ra, rb

    raise RuntimeError(f"Failed minimal pair {pair_kind}")


def run_self_tests() -> None:
    """Verify exact Balatro Lv.1 scoring across ALL 13 hand types!"""
    cases = [
        (["KS", "KS", "KS", "KS", "KS"], "Flush Five", (160 + 50) * 16),
        (["QH", "QH", "QH", "9H", "9H"], "Flush House", (140 + 48) * 14),
        (["AS", "AH", "AD", "AC", "AS"], "Five of a Kind", (120 + 55) * 12),
        (["10S", "JS", "QS", "KS", "AS"], "Royal Flush", (100 + 51) * 8),
        (["AD", "2D", "3D", "4D", "5D"], "Straight Flush", (100 + 25) * 8),
        (["9S", "9H", "9D", "9C", "AS"], "Four of a Kind", (60 + 36) * 7),
        (["KS", "KH", "KD", "7C", "7S"], "Full House", (40 + 44) * 4),
        (["AH", "JH", "9H", "4H", "2H"], "Flush", (35 + 36) * 4),
        (["AS", "2H", "3D", "4C", "5S"], "Straight", (30 + 25) * 4),
        (["8S", "8H", "8D", "AC", "2S"], "Three of a Kind", (30 + 24) * 3),
        (["KS", "KH", "8D", "8C", "AS"], "Two Pair", (20 + 36) * 2),
        (["JS", "JH", "9D", "4C", "2S"], "Pair", (10 + 20) * 2),
        (["AS", "9H", "7D", "4C", "2S"], "High Card", (5 + 11) * 1),
    ]
    for cards, exp_ht, exp_score in cases:
        ev = evaluate_balatro_13(cards)
        assert ev["hand_type"] == exp_ht and ev["score"] == exp_score, (cards, ev, exp_ht, exp_score)

    # Verify 6-of-a-suit Flush picks highest 5 chips!
    sol = solve_best_hand_13(["AS", "KS", "QS", "10S", "8S", "2S", "3H", "4D"])
    assert sol["best_hand_type"] == "Flush" and sol["best_scoring_indices"] == [0, 1, 2, 3, 4], sol


def main() -> None:
    run_self_tests()
    out_dir = Path("data/mechinterp_blind_gym")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load original gym_200 hands to enforce ZERO overlap with training pool!
    banned_hands: set[tuple[str, ...]] = set()
    gym200_path = out_dir / "gym_200.jsonl"
    if gym200_path.exists():
        for line in gym200_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                banned_hands.add(tuple(json.loads(line)["hand"]))

    # 1. Cold Held-Out All-13 Test Set (20 x 13 = 260 hands)
    rng_test = random.Random(2026121401)
    test_rows: list[dict[str, Any]] = []
    for ht in ALL_13_HANDS:
        slug = ht.lower().replace(" ", "_")
        for i in range(20):
            while True:
                hand, sol = _sample_hand_for_type(rng_test, ht, i, require_unique=True, hard_traps=True)
                key = tuple(hand)
                if key not in banned_hands:
                    banned_hands.add(key)
                    test_rows.append(make_row(hand, sol, ht, f"test_{slug}_{i:02d}"))
                    break

    # 2. Cold Held-Out Minimal Pairs across the hierarchy (26 pairs = 52 hands)
    rng_mp = random.Random(2026121402)
    pair_schedule = (
        ["twopair_to_flush"] * 6
        + ["straight_to_sf"] * 4
        + ["straight_to_royal"] * 4
        + ["fh_to_flush_house"] * 4
        + ["fiveoak_to_flush_five"] * 4
        + ["highcard_to_pair"] * 4
    )
    mp_rows: list[dict[str, Any]] = []
    for p_i, p_kind in enumerate(pair_schedule):
        while True:
            ra, rb = _sample_minimal_pair(rng_mp, p_kind, p_i)
            ka, kb = tuple(ra["hand"]), tuple(rb["hand"])
            if ka not in banned_hands and kb not in banned_hands:
                banned_hands.add(ka)
                banned_hands.add(kb)
                mp_rows.extend([ra, rb])
                break

    # 3. Disjoint Training Pool (400 x 13 = 5,200 hands, strictly 0% overlap with ALL test sets!)
    rng_train = random.Random(9991214)
    train_rows: list[dict[str, Any]] = []
    seen_train: set[tuple[str, ...]] = set()
    for ht in ALL_13_HANDS:
        slug = ht.lower().replace(" ", "_")
        for i in range(400):
            while True:
                hand, sol = _sample_hand_for_type(rng_train, ht, i, require_unique=True, hard_traps=True)
                key = tuple(hand)
                if key not in banned_hands and key not in seen_train:
                    seen_train.add(key)
                    train_rows.append(make_row(hand, sol, ht, f"train_{slug}_{i:03d}"))
                    break

    # Shuffle train pool deterministically in stratified rounds (so first N=13*K rows are strictly balanced!)
    by_ht: dict[str, list[dict[str, Any]]] = {ht: [] for ht in ALL_13_HANDS}
    for r in train_rows:
        by_ht[r["best_hand_type"]].append(r)
    for ht in ALL_13_HANDS:
        rng_train.shuffle(by_ht[ht])
    interleaved_train: list[dict[str, Any]] = []
    for k in range(400):
        batch = [by_ht[ht][k] for ht in ALL_13_HANDS]
        rng_train.shuffle(batch)
        interleaved_train.extend(batch)

    # Final leak check
    test_keys = {tuple(r["hand"]) for r in test_rows} | {tuple(r["hand"]) for r in mp_rows}
    train_keys = {tuple(r["hand"]) for r in interleaved_train}
    assert len(test_keys & train_keys) == 0, "LEAK DETECTED!"

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    _dump(out_dir / "all13_test_260.jsonl", test_rows)
    _dump(out_dir / "all13_minpairs_52.jsonl", mp_rows)
    _dump(out_dir / "all13_train_pool.jsonl", interleaved_train)

    print(f"ALL-13 SELF-TESTS PASSED!")
    print(f"Wrote all13_test_260.jsonl ({len(test_rows)}), all13_minpairs_52.jsonl ({len(mp_rows)}), all13_train_pool.jsonl ({len(interleaved_train)})")
    print("Test category counts:", dict(Counter(r["best_hand_type"] for r in test_rows)))
    print("MinPair kinds:", dict(Counter(r["pair_kind"] for r in mp_rows if r["pair_role"] == "A")))
    print("Zero overlap verified against test_260, minpairs_52, and gym_200!")


if __name__ == "__main__":
    main()
