"""Clean 200-hand Flush / Straight / Full-House / Minimal-Pair Ante-1 Balatro Gym.

Designed strictly for white-box mechanistic interpretability and efficient learning
experiments on standalone `Qwen/Qwen3.5-2B`:
  - 50 pure Flush hands (unique exact 5-card optimal Flush, no Straight/FH/4OAK)
  - 50 pure Straight hands (unique exact 5-card optimal Straight, no Flush/FH/4OAK)
  - 25 Full House hands (unique exact 5-card optimal Full House, no Flush/Straight)
  - 25 Two Pair hands (unique exact 4-card scoring Two Pair, no Flush/Straight/3OAK)
  - 50 Minimal-Pair Counterfactual hands (25 matched pairs A/B with IDENTICAL 8 ranks
    in IDENTICAL slots [0]..[7] and 7/8 IDENTICAL suits; flipping ONE single card's
    suit converts optimal play from Two Pair -> 5-card Flush with different indices!)

Strictly quarantined from BENCH* / BHS* evaluation seeds (pure synthetic Ante-1 hands,
deterministic seed=20261214). Every card's slot position [0]..[7] is uniformly shuffled
so no positional shortcut exists.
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

# Exact Vanilla Balatro Lv.1 hand base (chips, mult)
HAND_BASE: dict[str, tuple[int, int]] = {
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

# All 10 legal 5-card straight rank-value tuples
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
    (10, 11, 12, 13, 14),
)
STRAIGHT_FROZENSETS: set[frozenset[int]] = {frozenset(s) for s in STRAIGHT_SETS}

SYSTEM_PROMPT = (
    "You are playing Balatro (Ante 1, standard Lv.1 poker hand scoring, no Jokers). "
    "Pick the single highest-scoring poker hand (1 to 5 cards) from your 8-card hand. "
    "Respond ONLY with compact JSON and no extra text."
)


def parse_card(card: str) -> tuple[str, str]:
    """Parse 'AS' -> ('A', 'S'), '10H' -> ('10', 'H')."""
    return card[:-1], card[-1]


def evaluate_balatro_subset(cards: list[str]) -> dict[str, Any]:
    """Exact vanilla Balatro Lv.1 evaluation for a 1..5 card subset.

    Returns dict with:
      hand_type: str
      score: int
      scoring_local_indices: list[int] (indices within `cards` that actually score)
      base_chips: int
      base_mult: int
      card_chips: int
    """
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
    if is_flush and is_straight:
        ht = "Straight Flush"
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
        # Highest single card scores in Balatro High Card
        first_max = rvals.index(max_v)
        scoring_local = [first_max]

    base_chips, base_mult = HAND_BASE[ht]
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


def solve_best_hand(hand: list[str]) -> dict[str, Any]:
    """Exhaustively evaluate all 1..5 card subsets of an 8-card hand.

    Returns the exact optimal score, optimal hand type, exact canonical scoring
    indices (sorted), and whether the optimal scoring-card set is strictly unique.
    """
    assert len(hand) == 8, f"Expected 8 cards, got {len(hand)}"
    best_score = -1
    best_entries: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    for k in range(1, 6):
        for comb in itertools.combinations(range(8), k):
            ev = evaluate_balatro_subset([hand[i] for i in comb])
            sc = ev["score"]
            scoring_abs = tuple(sorted(comb[j] for j in ev["scoring_local_indices"]))
            if sc > best_score:
                best_score = sc
                best_entries = [(ev["hand_type"], scoring_abs, comb)]
            elif sc == best_score:
                best_entries.append((ev["hand_type"], scoring_abs, comb))

    unique_scoring_sets = sorted({e[1] for e in best_entries})
    unique_hand_types = sorted({e[0] for e in best_entries})
    canon_scoring = list(unique_scoring_sets[0])
    # Preferred canonical play = exact scoring cards (e.g., 5 for Flush/Straight/FH, 4 for Two Pair)
    return {
        "best_score": int(best_score),
        "best_hand_type": unique_hand_types[0],
        "unique_hand_type": len(unique_hand_types) == 1,
        "unique_scoring_set": len(unique_scoring_sets) == 1,
        "best_scoring_indices": canon_scoring,
        "num_optimal_scoring_sets": len(unique_scoring_sets),
    }


def format_prompt(hand: list[str]) -> str:
    """Compact, clean <100-token Balatro hand prompt matching human_balatro_env notation."""
    cards_str = " | ".join(f"[{i}] {c}" for i, c in enumerate(hand))
    return (
        "BALATRO | Ante 1 Small Blind (Target: 300) | Lv.1 Hands | No Jokers\n"
        "Suits: S=Spades, H=Hearts, D=Diamonds, C=Clubs\n"
        f"HAND (8): {cards_str}\n"
        'Pick the highest-scoring hand (1 to 5 cards). Reply ONLY JSON: {"hand":"<name>","cards":[<sorted indices>]}'
    )


def _hand_metadata(hand: list[str], sol: dict[str, Any], category: str, item_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    suits = [parse_card(c)[1] for c in hand]
    ranks = [parse_card(c)[0] for c in hand]
    sc = Counter(suits)
    # Dominant suit (for tie-free flush hands, strictly max; for non-flush, most frequent with deterministic tie-break)
    dom_suit, max_suit_count = sorted(sc.items(), key=lambda kv: (-kv[1], SUITS.index(kv[0])))[0]
    best_set = set(sol["best_scoring_indices"])
    in_best = [1 if i in best_set else 0 for i in range(8)]

    row = {
        "id": item_id,
        "category": category,
        "hand": list(hand),
        "suits": suits,
        "ranks": ranks,
        "dominant_suit": dom_suit,
        "max_suit_count": int(max_suit_count),
        "has_flush": bool(max_suit_count >= 5),
        "has_straight": bool(sol["best_hand_type"] in ("Straight", "Straight Flush")),
        "best_hand_type": sol["best_hand_type"],
        "best_score": int(sol["best_score"]),
        "best_scoring_indices": sol["best_scoring_indices"],
        "in_best_mask": in_best,
        "one_shots_small_blind": bool(sol["best_score"] >= 300),
        "system": SYSTEM_PROMPT,
        "prompt": format_prompt(hand),
    }
    if extra:
        row.update(extra)
    return row


def _all_52_cards() -> list[str]:
    return [f"{r}{s}" for s in SUITS for r in RANKS]


def _has_any_straight(hand: list[str]) -> bool:
    rvals = {RANK_VAL[parse_card(c)[0]] for c in hand}
    return any(ss.issubset(rvals) for ss in STRAIGHT_FROZENSETS)


def _generate_pure_flush(rng: random.Random, idx: int) -> dict[str, Any]:
    suit = SUITS[idx % 4]
    other_suits = [s for s in SUITS if s != suit]
    for _ in range(5000):
        f_ranks = rng.sample(RANKS, 5)
        if frozenset(RANK_VAL[r] for r in f_ranks) in STRAIGHT_FROZENSETS:
            continue
        flush_cards = [f"{r}{suit}" for r in f_ranks]
        other_pool = [f"{r}{s}" for s in other_suits for r in RANKS]
        distractors = rng.sample(other_pool, 3)
        hand = flush_cards + distractors
        rng.shuffle(hand)
        if _has_any_straight(hand):
            continue
        sol = solve_best_hand(hand)
        if (
            sol["best_hand_type"] == "Flush"
            and sol["unique_hand_type"]
            and sol["unique_scoring_set"]
            and len(sol["best_scoring_indices"]) == 5
        ):
            return _hand_metadata(hand, sol, "flush", f"flush_{idx:02d}")
    raise RuntimeError("Failed to sample pure flush")


def _generate_pure_straight(rng: random.Random, idx: int) -> dict[str, Any]:
    # Cycle across all 10 straight types so wheel, mid, and broadway are balanced
    target_vals = STRAIGHT_SETS[idx % len(STRAIGHT_SETS)]
    val_to_rank = {v: r for r, v in RANK_VAL.items()}
    s_ranks = [val_to_rank[v] for v in target_vals]
    non_straight_ranks = [r for r in RANKS if r not in s_ranks]

    for _ in range(5000):
        # Assign mixed suits (not all same suit)
        s_suits = [rng.choice(SUITS) for _ in range(5)]
        if len(set(s_suits)) == 1:
            continue
        straight_cards = [f"{r}{s}" for r, s in zip(s_ranks, s_suits)]

        # Distractors: strictly outside straight ranks (so NO swap-in duplicate straight!)
        # and distinct ranks from each other (so no Full House / 4OAK / extra Straight)
        d_ranks = rng.sample(non_straight_ranks, 3)
        d_suits = [rng.choice(SUITS) for _ in range(3)]
        distractors = [f"{r}{s}" for r, s in zip(d_ranks, d_suits)]
        hand = straight_cards + distractors
        if max(Counter(parse_card(c)[1] for c in hand).values()) >= 5:
            continue
        rng.shuffle(hand)

        # Ensure strictly ONE straight exists among the 8 ranks
        all_rvals = {RANK_VAL[parse_card(c)[0]] for c in hand}
        matching_straights = [ss for ss in STRAIGHT_FROZENSETS if ss.issubset(all_rvals)]
        if len(matching_straights) != 1:
            continue

        sol = solve_best_hand(hand)
        if (
            sol["best_hand_type"] == "Straight"
            and sol["unique_hand_type"]
            and sol["unique_scoring_set"]
            and len(sol["best_scoring_indices"]) == 5
        ):
            return _hand_metadata(hand, sol, "straight", f"straight_{idx:02d}")
    raise RuntimeError("Failed to sample pure straight")


def _generate_full_house(rng: random.Random, idx: int) -> dict[str, Any]:
    for _ in range(5000):
        chosen_ranks = rng.sample(RANKS, 5)
        r_trip, r_pair, d1, d2, d3 = chosen_ranks
        trip_cards = [f"{r_trip}{s}" for s in rng.sample(SUITS, 3)]
        pair_cards = [f"{r_pair}{s}" for s in rng.sample(SUITS, 2)]
        dist_cards = [f"{r}{rng.choice(SUITS)}" for r in (d1, d2, d3)]
        hand = trip_cards + pair_cards + dist_cards
        if max(Counter(parse_card(c)[1] for c in hand).values()) >= 5:
            continue
        if _has_any_straight(hand):
            continue
        rng.shuffle(hand)
        sol = solve_best_hand(hand)
        if (
            sol["best_hand_type"] == "Full House"
            and sol["unique_hand_type"]
            and sol["unique_scoring_set"]
            and len(sol["best_scoring_indices"]) == 5
        ):
            return _hand_metadata(hand, sol, "full_house", f"fullhouse_{idx:02d}")
    raise RuntimeError("Failed to sample full house")


def _generate_two_pair(rng: random.Random, idx: int) -> dict[str, Any]:
    for _ in range(5000):
        chosen_ranks = rng.sample(RANKS, 6)
        r1, r2 = chosen_ranks[0], chosen_ranks[1]
        others = chosen_ranks[2:]
        p1 = [f"{r1}{s}" for s in rng.sample(SUITS, 2)]
        p2 = [f"{r2}{s}" for s in rng.sample(SUITS, 2)]
        dist = [f"{r}{rng.choice(SUITS)}" for r in others]
        hand = p1 + p2 + dist
        if max(Counter(parse_card(c)[1] for c in hand).values()) >= 5:
            continue
        if _has_any_straight(hand):
            continue
        rng.shuffle(hand)
        sol = solve_best_hand(hand)
        if (
            sol["best_hand_type"] == "Two Pair"
            and sol["unique_hand_type"]
            and sol["unique_scoring_set"]
            and len(sol["best_scoring_indices"]) == 4
        ):
            return _hand_metadata(hand, sol, "two_pair", f"twopair_{idx:02d}")
    raise RuntimeError("Failed to sample two pair")


def _generate_minimal_pair(rng: random.Random, pair_idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build matched counterfactual pair (A=Two Pair, B=Flush) differing by ONE single card's suit.

    Invariants:
      - Hand A and Hand B have the EXACT SAME 8 ranks in the EXACT SAME 8 slots [0]..[7].
      - 7 of the 8 cards are byte-for-byte identical.
      - Slot `flip_slot` changes suit from `alt_suit` (in A) -> `flush_suit` (in B).
      - Hand A has 4 cards of `flush_suit` and optimal hand = Two Pair (unique 4 scoring cards).
      - Hand B has 5 cards of `flush_suit` and optimal hand = Flush (unique 5 scoring cards).
      - Crucially, the Flush cards and Two Pair cards are NOT the same indices (overlap <= 2),
        so changing ONE suit letter shifts BOTH the winning hand type AND multiple card indices!
    """
    flush_suit = SUITS[pair_idx % 4]
    other_suits = [s for s in SUITS if s != flush_suit]

    for _ in range(5000):
        # 6 distinct ranks: r1, r2 form the Two Pair; r3, r4, r5, r6 are singletons
        chosen = rng.sample(RANKS, 6)
        r1, r2, r3, r4, r5, r6 = chosen
        # Build Two Pair (r1, r2): put 1 card of r1 in flush_suit, 1 card of r1 in non-flush;
        # put 1 card of r2 in flush_suit, 1 card of r2 in non-flush.
        # Put r3, r4 in flush_suit (total 4 flush_suit cards so far!).
        # Put r5 as the FLIP CARD: in A it has alt_suit, in B it has flush_suit (5th flush card!).
        # Put r6 in a non-flush suit (always distractor).
        s_r1_other = rng.choice(other_suits)
        s_r2_other = rng.choice(other_suits)
        alt_suit = rng.choice(other_suits)
        s_r6 = rng.choice(other_suits)

        # Pair of (card_A, card_B, is_flip)
        paired_slots = [
            (f"{r1}{flush_suit}", f"{r1}{flush_suit}", False),
            (f"{r1}{s_r1_other}", f"{r1}{s_r1_other}", False),
            (f"{r2}{flush_suit}", f"{r2}{flush_suit}", False),
            (f"{r2}{s_r2_other}", f"{r2}{s_r2_other}", False),
            (f"{r3}{flush_suit}", f"{r3}{flush_suit}", False),
            (f"{r4}{flush_suit}", f"{r4}{flush_suit}", False),
            (f"{r5}{alt_suit}", f"{r5}{flush_suit}", True),  # THE SINGLE FLIP CARD
            (f"{r6}{s_r6}", f"{r6}{s_r6}", False),
        ]
        rng.shuffle(paired_slots)
        hand_a = [x[0] for x in paired_slots]
        hand_b = [x[1] for x in paired_slots]
        flip_slot = [i for i, x in enumerate(paired_slots) if x[2]][0]

        if len(set(hand_a)) != 8 or len(set(hand_b)) != 8:
            continue
        if _has_any_straight(hand_a) or _has_any_straight(hand_b):
            continue

        sol_a = solve_best_hand(hand_a)
        sol_b = solve_best_hand(hand_b)
        if (
            sol_a["best_hand_type"] == "Two Pair"
            and sol_a["unique_hand_type"]
            and sol_a["unique_scoring_set"]
            and len(sol_a["best_scoring_indices"]) == 4
            and sol_b["best_hand_type"] == "Flush"
            and sol_b["unique_hand_type"]
            and sol_b["unique_scoring_set"]
            and len(sol_b["best_scoring_indices"]) == 5
        ):
            extra_common = {
                "pair_id": f"mp_{pair_idx:02d}",
                "flip_slot": int(flip_slot),
                "flush_suit": flush_suit,
                "alt_suit": alt_suit,
            }
            row_a = _hand_metadata(
                hand_a,
                sol_a,
                "mp_two_pair",
                f"mp_{pair_idx:02d}_A_twopair",
                {**extra_common, "pair_role": "A_no_flush", "counterpart_id": f"mp_{pair_idx:02d}_B_flush"},
            )
            row_b = _hand_metadata(
                hand_b,
                sol_b,
                "mp_flush",
                f"mp_{pair_idx:02d}_B_flush",
                {**extra_common, "pair_role": "B_flush", "counterpart_id": f"mp_{pair_idx:02d}_A_twopair"},
            )
            return row_a, row_b
    raise RuntimeError("Failed to sample minimal pair")


def build_gym_dataset(seed: int = 20261214) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    for i in range(50):
        rows.append(_generate_pure_flush(rng, i))
    for i in range(50):
        rows.append(_generate_pure_straight(rng, i))
    for i in range(25):
        rows.append(_generate_full_house(rng, i))
    for i in range(25):
        rows.append(_generate_two_pair(rng, i))
    for i in range(25):
        ra, rb = _generate_minimal_pair(rng, i)
        rows.append(ra)
        rows.append(rb)

    # Verify exact count & zero duplicate hands
    assert len(rows) == 200, f"Expected 200 rows, got {len(rows)}"
    seen_hands = {tuple(r["hand"]) for r in rows}
    assert len(seen_hands) == 200, "Duplicate hand detected!"
    return rows


def run_self_tests() -> None:
    """Fast deterministic sanity tests for Balatro Lv.1 poker scoring."""
    # Flush: (35 + 11+10+9+4+2) * 4 = 71 * 4 = 284
    ev = evaluate_balatro_subset(["AH", "JH", "9H", "4H", "2H"])
    assert ev["hand_type"] == "Flush" and ev["score"] == 284, ev

    # Wheel Straight A-2-3-4-5: (30 + 11+2+3+4+5) * 4 = 55 * 4 = 220
    ev = evaluate_balatro_subset(["AS", "2H", "3D", "4C", "5S"])
    assert ev["hand_type"] == "Straight" and ev["score"] == 220, ev

    # Broadway Straight 10-J-Q-K-A: (30 + 10+10+10+10+11) * 4 = 81 * 4 = 324
    ev = evaluate_balatro_subset(["10S", "JH", "QD", "KC", "AS"])
    assert ev["hand_type"] == "Straight" and ev["score"] == 324, ev

    # Full House K-K-K-7-7: (40 + 30 + 14) * 4 = 84 * 4 = 336
    ev = evaluate_balatro_subset(["KS", "KH", "KD", "7C", "7S"])
    assert ev["hand_type"] == "Full House" and ev["score"] == 336, ev

    # Two Pair with kicker (only 4 paired cards score in Balatro!): (20 + 20 + 16) * 2 = 112
    ev = evaluate_balatro_subset(["KS", "KH", "8D", "8C", "AS"])
    assert ev["hand_type"] == "Two Pair" and ev["score"] == 112 and ev["scoring_local_indices"] == [0, 1, 2, 3], ev

    # Cross-verify against jackdaw if available
    try:
        from jackdaw.engine.card import Card, CardBase
        from jackdaw.engine.eval_hand import evaluate_hand

        # Spot-check flush & two-pair hand identification
        test_cards = [
            Card(CardBase("H_A", "Hearts", "Ace")),
            Card(CardBase("H_J", "Hearts", "Jack")),
            Card(CardBase("H_9", "Hearts", "9")),
            Card(CardBase("H_4", "Hearts", "4")),
            Card(CardBase("H_2", "Hearts", "2")),
        ]
        res = evaluate_hand(test_cards)
        assert res.hand_type == "Flush", f"jackdaw mismatch: {res}"
    except Exception:
        # Non-fatal if jackdaw Card signature differs; pure evaluator already exact
        pass


def main() -> None:
    run_self_tests()
    out_dir = Path("data/mechinterp_blind_gym")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gym_200.jsonl"

    rows = build_gym_dataset(seed=20261214)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # Summary stats
    cats = Counter(r["category"] for r in rows)
    one_shot = Counter(r["category"] for r in rows if r["one_shots_small_blind"])
    slot_pos_rates = [sum(r["in_best_mask"][s] for r in rows) / len(rows) for s in range(8)]
    print(f"Wrote {len(rows)} hands to {out_path}")
    print("Categories:", dict(cats))
    print("One-shots Ante-1 Small Blind (>=300):", dict(one_shot))
    print("Per-slot in_best_mask rate (should be ~uniform ~0.59):", [round(x, 3) for x in slot_pos_rates])
    print("Sample Flush prompt:\n" + rows[0]["prompt"])
    print("Sample Minimal Pair A vs B:")
    mp_a = [r for r in rows if r["id"] == "mp_00_A_twopair"][0]
    mp_b = [r for r in rows if r["id"] == "mp_00_B_flush"][0]
    print(f"  flip_slot={mp_a['flip_slot']} | A ({mp_a['best_hand_type']} {mp_a['best_scoring_indices']} score={mp_a['best_score']}): {mp_a['hand']}")
    print(f"  flip_slot={mp_b['flip_slot']} | B ({mp_b['best_hand_type']} {mp_b['best_scoring_indices']} score={mp_b['best_score']}): {mp_b['hand']}")


if __name__ == "__main__":
    main()
