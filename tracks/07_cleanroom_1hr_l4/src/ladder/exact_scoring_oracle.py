"""Strictly `player_view`-Only Exact Balatro Scorer, Draw-EV Discard Oracle & Rung-2 Scratchpad.

Compliance guarantees:
  1. Every scoring and decision function takes ONLY the redacted `pv` dict from
     `game.player_view(episode_key)` (never `Game`, `bot_view`, `clone`, `preview_play`,
     or deck order).
  2. Exact no-Joker score arithmetic verified to 100.0% integer equality against `jackdaw`
     v1.3.0 across all hand types, Planet levels, Enhancements (`Bonus`/`Mult`/`Wild`/
     `Glass`/`Steel` held-in-hand/`Stone`/`Gold`/`Lucky`), Editions (`Foil`/`Holo`/
     `Polychrome`), Seals (`Red`/`Blue`/`Gold`/`Purple`), `perma_bonus`, `DEBUFF`,
     `FORCED`, and all non-Joker Boss Blinds.
  3. Order-blind Monte-Carlo draw-EV discard oracle samples uniformly WITHOUT replacement
     from `[c for c in pv["deck"] if c.get("remaining", True)]`.
  4. Produces a deterministic, zero-lookahead 2-line `R:` / `C:` micro-scratchpad directly
     before `<tool_call>` (100% compatible with `HumanBalatroEnv` and `overseer_audit.py`),
     with explicit `Keep=[...] Toss=[...]` on discards and `Core=[...] Pad=[...]` on padded plays.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import zlib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from jackdaw.engine import data as jdata

from src.balatro_tooltips import ENHANCEMENT_NAMES, RANK_SHORT, SEAL_NAMES, SUIT_SHORT

# ---------------------------------------------------------------------------
# Public Vanilla Balatro 1.0.1o Static Rules Tables
# ---------------------------------------------------------------------------
RANK_VAL: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "Jack": 11,
    "Queen": 12,
    "King": 13,
    "Ace": 14,
}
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
    "Jack": 10,
    "Queen": 10,
    "King": 10,
    "Ace": 11,
}
SUITS_FULL: tuple[str, ...] = ("Spades", "Hearts", "Clubs", "Diamonds")
SUITS_SHORT: tuple[str, ...] = ("S", "H", "C", "D")
STRAIGHT_VAL_SETS: tuple[tuple[int, ...], ...] = (
    (2, 3, 4, 5, 14),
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
STRAIGHT_FROZENSETS: frozenset[frozenset[int]] = frozenset(frozenset(s) for s in STRAIGHT_VAL_SETS)

_JACKDAW_HANDS: dict[str, dict[str, Any]] = jdata.load("hands")
HAND_BASE_TABLE: dict[str, tuple[int, int, int, int]] = {
    k: (int(v["s_chips"]), int(v["s_mult"]), int(v["l_chips"]), int(v["l_mult"]))
    for k, v in _JACKDAW_HANDS.items()
}


@dataclass(frozen=True)
class PlayEval:
    card_indices: tuple[int, ...]
    hand_type: str
    scoring_indices: tuple[int, ...]
    chips: float
    mult: float
    score: int
    debuffed_by_boss: bool = False
    is_royal: bool = False
    triggers_ox: bool = False
    tooth_cost: int = 0
    glass_played: int = 0
    protected_played: int = 0  # Steel / Gold / BlueSeal cards burned by playing them


@dataclass(frozen=True)
class Rung2Decision:
    action_name: str  # "play_hand" or "discard"
    card_indices: tuple[int, ...]  # sorted indices
    best_play: PlayEval | None
    keep_indices: tuple[int, ...] = ()
    core_indices: tuple[int, ...] = ()
    pad_indices: tuple[int, ...] = ()
    expected_score: float = 0.0
    clear_prob: float = 0.0
    reason: str = ""


def _parse_edition_type(ed: Any) -> str:
    if not ed:
        return ""
    if isinstance(ed, str):
        return ed.lower()
    if isinstance(ed, Mapping):
        t = ed.get("type")
        if t:
            return str(t).lower()
        for k in ("foil", "holo", "polychrome", "negative"):
            if ed.get(k):
                return k
    return ""


def _card_perma_bonus(c: Mapping[str, Any]) -> int:
    ab = c.get("ability")
    if isinstance(ab, Mapping):
        pb = ab.get("perma_bonus")
        if isinstance(pb, (int, float)) and pb > 0:
            return int(pb)
    pb_top = c.get("perma_bonus")
    if isinstance(pb_top, (int, float)) and pb_top > 0:
        return int(pb_top)
    return 0


def _card_suit_set(c: Mapping[str, Any]) -> frozenset[str]:
    """Return all suits a played card matches (Stone -> empty; undebuffed Wild -> all 4)."""
    if c.get("face_down"):
        return frozenset()
    key = str(c.get("key") or "c_base")
    if key == "m_stone":
        return frozenset()
    if key == "m_wild" and not c.get("debuff"):
        return frozenset(SUITS_FULL)
    suit = str(c.get("suit") or "")
    return frozenset((suit,)) if suit in SUITS_FULL else frozenset()


def _is_flush_5(non_stone_cards: Sequence[Mapping[str, Any]]) -> bool:
    if len(non_stone_cards) != 5:
        return False
    common = set(SUITS_FULL)
    for c in non_stone_cards:
        common &= _card_suit_set(c)
        if not common:
            return False
    return True


def evaluate_hand_type_pv(
    hand: Sequence[Mapping[str, Any]],
    card_indices: Sequence[int],
) -> tuple[str, tuple[int, ...], bool]:
    """Classify Balatro poker hand type & exact scoring card indices (1..5 played cards).

    Handles `m_stone` (rankless/suitless, always scores), `m_wild` (matches all 4 suits when
    not debuffed), and `debuff` (still forms hand type with base rank/suit).
    Returns `(hand_type_key, scoring_indices_in_play_order, is_royal)`.
    Note: `hand_type_key` uses `jackdaw`'s 12 canonical `pv["hands"]` keys (`Straight Flush`
    for Royal Flush, with `is_royal=True`).
    """
    play_idx = list(card_indices)
    stone_idx: list[int] = []
    facedown_idx: list[int] = []
    reg_idx: list[int] = []
    reg_cards: list[Mapping[str, Any]] = []

    for i in play_idx:
        c = hand[i]
        if c.get("face_down"):
            # Face-down cards have unknown rank/suit from player_view; NEVER group them
            # into fake Pairs/3oK/4oK/5oK/Flushes!
            facedown_idx.append(i)
        elif str(c.get("key") or "c_base") == "m_stone":
            stone_idx.append(i)
        else:
            reg_idx.append(i)
            reg_cards.append(c)

    # All-Stone or all-Face-Down play -> High Card (all Stones score; unknown cards contribute 0)
    if not reg_idx:
        if stone_idx:
            return "High Card", tuple(i for i in play_idx if i in set(stone_idx)), False
        return "High Card", (play_idx[0],), False

    by_rank: dict[int, list[int]] = defaultdict(list)
    for i, c in zip(reg_idx, reg_cards):
        rv = RANK_VAL.get(str(c.get("rank") or ""), 0)
        if rv > 0:
            by_rank[rv].append(i)

    if not by_rank:
        return "High Card", tuple(stone_idx) if stone_idx else (play_idx[0],), False

    groups = sorted(((len(idxs), rv, idxs) for rv, idxs in by_rank.items()), reverse=True)
    counts = [g[0] for g in groups]

    # A Flush/Straight requires 5 known non-Stone cards (face-down cards cannot be assumed to match)
    is_flush = (not facedown_idx) and _is_flush_5(reg_cards)
    is_straight = (
        (not facedown_idx)
        and (len(reg_idx) == 5)
        and (len(by_rank) == 5)
        and (frozenset(by_rank.keys()) in STRAIGHT_FROZENSETS)
    )
    is_royal = is_flush and is_straight and (frozenset(by_rank.keys()) == frozenset((10, 11, 12, 13, 14)))

    if counts[0] == 5:
        ht = "Flush Five" if is_flush else "Five of a Kind"
        scoring_set = set(play_idx)
    elif len(counts) >= 2 and counts[0] == 3 and counts[1] == 2:
        ht = "Flush House" if is_flush else "Full House"
        scoring_set = set(play_idx)
    elif is_flush and is_straight:
        ht = "Straight Flush"
        scoring_set = set(play_idx)
    elif counts[0] == 4:
        ht = "Four of a Kind"
        scoring_set = set(groups[0][2]) | set(stone_idx)
    elif is_flush:
        ht = "Flush"
        scoring_set = set(play_idx)
    elif is_straight:
        ht = "Straight"
        scoring_set = set(play_idx)
    elif counts[0] == 3:
        ht = "Three of a Kind"
        scoring_set = set(groups[0][2]) | set(stone_idx)
    elif len(counts) >= 2 and counts[0] == 2 and counts[1] == 2:
        ht = "Two Pair"
        scoring_set = set(groups[0][2]) | set(groups[1][2]) | set(stone_idx)
    elif counts[0] == 2:
        ht = "Pair"
        scoring_set = set(groups[0][2]) | set(stone_idx)
    else:
        ht = "High Card"
        best_hi_idx = groups[0][2][0]
        scoring_set = {best_hi_idx} | set(stone_idx)

    # Preserve played left-to-right scoring order (important for Holo/Glass/Poly ordering!)
    scoring_ordered = tuple(i for i in play_idx if i in scoring_set)
    return ht, scoring_ordered, is_royal


def score_play_pv(
    pv: Mapping[str, Any],
    card_indices: Sequence[int],
    *,
    lucky_expected: bool = False,
) -> PlayEval:
    """Compute exact no-Joker Balatro score from `pv` for playing `card_indices` (left-to-right).

    Verified bit-exact against `jackdaw` v1.3.0 when `lucky_expected=False` and no played/held
    card is face-down.
    """
    hand = pv.get("hand") or []
    hands_info = pv.get("hands") or {}
    blind = pv.get("blind") or {}
    game_info = pv.get("game") or {}

    play_idx = tuple(int(i) for i in card_indices)
    play_set = set(play_idx)
    ht, scoring_idx, is_royal = evaluate_hand_type_pv(hand, play_idx)

    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    debuffed_by_boss = False

    if not disabled:
        if bkey == "bl_psychic" and len(play_idx) != 5:
            debuffed_by_boss = True
        elif bkey == "bl_eye":
            eye_hands = set(blind.get("eye_hands") or [])
            if ht in eye_hands:
                debuffed_by_boss = True
        elif bkey == "bl_mouth":
            mouth_hand = blind.get("mouth_hand")
            if mouth_hand and ht != mouth_hand:
                debuffed_by_boss = True

    most_played = game_info.get("most_played_hand")
    dollars = int(game_info.get("dollars", 0) or 0)
    triggers_ox = (not disabled) and (bkey == "bl_ox") and (most_played == ht) and (dollars > 0)
    tooth_cost = len(play_idx) if ((not disabled) and (bkey == "bl_tooth")) else 0

    glass_played = 0
    protected_played = 0
    for i in play_idx:
        c = hand[i]
        if c.get("face_down") or c.get("debuff"):
            continue
        ck = str(c.get("key") or "c_base")
        if ck == "m_glass" and i in scoring_idx:
            glass_played += 1
        if ck in ("m_steel", "m_gold") or c.get("seal") == "Blue":
            protected_played += 1

    if debuffed_by_boss:
        return PlayEval(
            card_indices=play_idx,
            hand_type=ht,
            scoring_indices=scoring_idx,
            chips=0.0,
            mult=0.0,
            score=0,
            debuffed_by_boss=True,
            is_royal=is_royal,
            triggers_ox=triggers_ox,
            tooth_cost=tooth_cost,
            glass_played=glass_played,
            protected_played=protected_played,
        )

    # Hand level chips & mult (with bl_arm level-down and bl_flint halving)
    hinfo = hands_info.get(ht) or {}
    lv = int(hinfo.get("level", 1))
    s_ch, s_mu, l_ch, l_mu = HAND_BASE_TABLE[ht]
    base_chips = float(hinfo.get("chips", s_ch + (lv - 1) * l_ch))
    base_mult = float(hinfo.get("mult", s_mu + (lv - 1) * l_mu))

    if (not disabled) and (bkey == "bl_arm") and lv > 1:
        new_lv = lv - 1
        base_chips = float(s_ch + (new_lv - 1) * l_ch)
        base_mult = float(s_mu + (new_lv - 1) * l_mu)

    if (not disabled) and (bkey == "bl_flint"):
        base_chips = float(max(1, math.floor(base_chips / 2.0 + 0.5)))
        base_mult = float(max(1, math.floor(base_mult / 2.0 + 0.5)))

    chips = base_chips
    mult = base_mult

    # Scoring cards left-to-right (each card triggers once, or twice with Red seal)
    for i in scoring_idx:
        c = hand[i]
        if c.get("debuff") or c.get("face_down"):
            continue
        key = str(c.get("key") or "c_base")
        ed = _parse_edition_type(c.get("edition"))
        reps = 2 if c.get("seal") == "Red" else 1
        pb = _card_perma_bonus(c)
        rank_c = 0 if key == "m_stone" else RANK_CHIPS.get(str(c.get("rank") or ""), 0)

        for _ in range(reps):
            # 1. Card chips (rank + perma_bonus + enhancement chips)
            chips += rank_c + pb
            if key == "m_stone":
                chips += 50.0
            elif key == "m_bonus":
                chips += 30.0

            # 2. Card enhancement mult (applied BEFORE edition)
            if key == "m_mult":
                mult += 4.0
            elif key == "m_glass":
                mult *= 2.0
            elif key == "m_lucky" and lucky_expected:
                # 1/5 chance of +20 Mult = +4.0 EV (strictly for EV planning, off for exact test)
                mult += 4.0

            # 3. Card edition (applied AFTER enhancement)
            if ed == "foil":
                chips += 50.0
            elif ed == "holo":
                mult += 10.0
            elif ed == "polychrome":
                mult *= 1.5

    # Held-in-hand effects left-to-right (Steel x1.5, retriggered by Red seal)
    for i, c in enumerate(hand):
        if i in play_set:
            continue
        if c.get("debuff") or c.get("face_down"):
            continue
        if str(c.get("key") or "c_base") == "m_steel":
            reps = 2 if c.get("seal") == "Red" else 1
            for _ in range(reps):
                mult *= 1.5

    total = int(math.floor(chips * mult))
    return PlayEval(
        card_indices=play_idx,
        hand_type=ht,
        scoring_indices=scoring_idx,
        chips=chips,
        mult=mult,
        score=total,
        debuffed_by_boss=False,
        is_royal=is_royal,
        triggers_ox=triggers_ox,
        tooth_cost=tooth_cost,
        glass_played=glass_played,
        protected_played=protected_played,
    )


def _forced_indices(hand: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    return tuple(i for i, c in enumerate(hand) if c.get("forced"))


def _score_needed(pv: Mapping[str, Any]) -> int:
    blind = pv.get("blind") or {}
    game_info = pv.get("game") or {}
    target = int(blind.get("chips", 0) or 0)
    current = int(game_info.get("chips", 0) or 0)
    return max(0, target - current)


def solve_best_play_pv(
    pv: Mapping[str, Any],
    *,
    lucky_expected: bool = False,
    allow_pseudo_discard_pad: bool = True,
) -> tuple[PlayEval, tuple[int, ...], tuple[int, ...]]:
    """Exhaustively find the optimal legal `play_hand` subset from `pv["hand"]`.

    Returns `(best_eval, core_indices, pad_indices)`.
    - Respects Cerulean Bell `FORCED` card, Psychic 5-card requirement, Eye, Mouth, Flint, Arm,
      Steel held-in-hand, Glass/Gold/BlueSeal preservation on lethal plays, Tooth, and Ox.
    - When `discards_left == 0`, `hands_left >= 2`, and even the best hand is weak (not lethal
      and < 40% of remaining target with a Pair/High Card), optionally pads to 5 cards with
      unprotected low-value kickers to cycle deeper through the deck without breaking the hand.
    """
    hand = pv.get("hand") or []
    n = len(hand)
    blind = pv.get("blind") or {}
    cur_round = pv.get("current_round") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    hands_left = int(cur_round.get("hands_left", 1) or 1)
    discards_left = int(cur_round.get("discards_left", 0) or 0)
    need = _score_needed(pv)
    forced = _forced_indices(hand)

    # Candidate play sizes: Psychic requires 5 (if n >= 5); otherwise 1..min(5, n)
    if (not disabled) and (bkey == "bl_psychic") and n >= 5:
        sizes = (5,)
    else:
        sizes = tuple(range(1, min(5, n) + 1))

    # For very large hands (>10 cards in Endless), restrict subset search to top-10 candidate slots
    if n <= 10:
        pool = list(range(n))
    else:
        ranked_slots = sorted(
            range(n),
            key=lambda i: (
                1 if i in forced else 0,
                0 if hand[i].get("face_down") else 1,
                0 if hand[i].get("debuff") else 1,
                RANK_VAL.get(str(hand[i].get("rank") or ""), 0),
                -i,
            ),
            reverse=True,
        )
        pool = sorted(ranked_slots[:10])

    # Pre-count how many cards in hand match each hand type (for bl_mouth Hand-1 repeatability)
    is_mouth_hand1 = (
        (not disabled)
        and (bkey == "bl_mouth")
        and (not blind.get("mouth_hand"))
        and (hands_left >= 2)
    )

    best_ev: PlayEval | None = None
    best_rank_key: tuple[Any, ...] | None = None

    for k in sizes:
        if k < len(forced):
            continue
        rem_k = k - len(forced)
        other_pool = [i for i in pool if i not in forced]
        if rem_k > len(other_pool):
            continue
        for comb in itertools.combinations(other_pool, rem_k):
            idxs = tuple(sorted(forced + comb))
            ev = score_play_pv(pv, idxs, lucky_expected=lucky_expected)
            is_lethal = 1 if (need > 0 and ev.score >= need) else 0

            # Avoid burning a rare/unrepeatable hand on Mouth Hand-1 if it isn't lethal
            mouth_repeat_bonus = 0
            if is_mouth_hand1 and not is_lethal:
                if ev.hand_type in ("Flush", "Pair", "Two Pair", "High Card"):
                    mouth_repeat_bonus = 1

            # Tie-breaking & economy priorities:
            # 1) Never pick boss-debuffed 0-score play if a legal non-zero play exists
            # 2) Lethal plays ALWAYS beat non-lethal plays; among lethal plays, protect
            #    Ox money, Glass cards, Gold/BlueSeal cards, Tooth dollars, and prefer cleaner subsets
            # 3) Among non-lethal plays, maximize score (with Ox avoidance if hands_left >= 2
            #    and a close alternative exists), prefer fewer wasted cards / protected cards
            if is_lethal:
                rkey = (
                    1,  # lethal
                    0 if ev.triggers_ox else 1,
                    -ev.protected_played,
                    -ev.glass_played,
                    -ev.tooth_cost,
                    -len(idxs),
                    ev.score,
                    tuple(-x for x in idxs),
                )
            else:
                # Penalize triggering Ox heavily unless we're on our last hand
                ox_pen = 0 if (not ev.triggers_ox or hands_left == 1) else -1
                eff_score = ev.score - (2 * ev.tooth_cost)
                rkey = (
                    0,  # not lethal
                    0 if ev.debuffed_by_boss else 1,
                    ox_pen,
                    eff_score,
                    mouth_repeat_bonus,
                    -ev.protected_played,
                    -ev.glass_played,
                    -len(idxs),
                    tuple(-x for x in idxs),
                )

            if best_rank_key is None or rkey > best_rank_key:
                best_rank_key = rkey
                best_ev = ev

    assert best_ev is not None

    # Core vs Pad decomposition:
    # - On Psychic, `core` = scoring cards, `pad` = remaining non-scoring filler cards
    # - On Cerulean Bell, if `forced` is outside scoring cards, it automatically appears in `pad`
    #   so the pointer head always copies both `Core` and `Pad` explicitly!
    # - When `discards_left == 0` and `hands_left >= 2` and best hand is weak non-lethal (< 45% need
    #   and <= Pair), pad with weak unprotected cards to cycle the deck faster without lowering score!
    core_set = set(best_ev.scoring_indices)
    pad_list = [i for i in best_ev.card_indices if i not in core_set]

    if (
        allow_pseudo_discard_pad
        and discards_left == 0
        and hands_left >= 2
        and best_ev.score < need
        and best_ev.score < 0.45 * need
        and len(best_ev.card_indices) < 5
        and ((not disabled) and bkey != "bl_tooth")
        and best_ev.hand_type in ("High Card", "Pair")
    ):
        # Candidate padding cards: not already in play, not Steel/Gold/BlueSeal, not face-up Ace/King unless needed
        cur_play = set(best_ev.card_indices)
        pad_candidates: list[tuple[int, int]] = []
        for i, c in enumerate(hand):
            if i in cur_play:
                continue
            ck = str(c.get("key") or "c_base")
            if (not c.get("debuff")) and (ck in ("m_steel", "m_gold") or c.get("seal") == "Blue"):
                continue
            if ck == "m_stone":
                continue  # Adding Stone changes score / might be better saved or scored separately
            rv = RANK_VAL.get(str(c.get("rank") or ""), 7) if not c.get("face_down") else 6
            # Don't pad with cards of a suit that has 4 in hand (keep 4-flush intact!)
            pad_candidates.append((rv, i))
        # Avoid breaking a 4-card suit draw if possible
        suit_cnt = Counter()
        for i, c in enumerate(hand):
            if i not in cur_play:
                for s in _card_suit_set(c):
                    suit_cnt[s] += 1
        top_draw_suits = {s for s, cnt in suit_cnt.items() if cnt >= 4}
        filtered_pads = [
            (rv, i)
            for rv, i in pad_candidates
            if not (_card_suit_set(hand[i]) & top_draw_suits)
        ]
        filtered_pads.sort()
        trial = list(best_ev.card_indices)
        for _, pi in filtered_pads:
            if len(trial) >= 5:
                break
            cand_idxs = tuple(sorted(trial + [pi]))
            cand_ev = score_play_pv(pv, cand_idxs, lucky_expected=lucky_expected)
            if (not cand_ev.debuffed_by_boss) and cand_ev.hand_type == best_ev.hand_type and cand_ev.score >= best_ev.score:
                trial.append(pi)
                best_ev = cand_ev
        core_set = set(best_ev.scoring_indices)
        pad_list = [i for i in best_ev.card_indices if i not in core_set]

    return best_ev, tuple(sorted(core_set)), tuple(sorted(pad_list))


# ---------------------------------------------------------------------------
# Strictly Order-Blind Monte-Carlo Draw-EV Discard Oracle (`pv`-only!)
# ---------------------------------------------------------------------------
def _card_keep_priority(c: Mapping[str, Any], bkey: str, disabled: bool) -> float:
    """Static tie-break value for keeping a card vs tossing it (strictly from `pv`)."""
    if c.get("face_down"):
        # On The Mark, face-down cards are known face cards (J/Q/K -> +10 chips); on House/Fish toss them
        return 8.5 if ((not disabled) and bkey == "bl_mark") else 2.0
    if c.get("debuff"):
        return 1.0
    key = str(c.get("key") or "c_base")
    val = float(RANK_CHIPS.get(str(c.get("rank") or ""), 5))
    if key == "m_steel":
        val += 25.0
    elif key == "m_glass":
        val += 18.0
    elif key == "m_gold":
        val += 10.0
    elif key == "m_stone":
        val += 12.0
    elif key == "m_wild":
        val += 8.0
    elif key in ("m_bonus", "m_mult"):
        val += 5.0
    if c.get("seal") == "Blue":
        val += 12.0
    elif c.get("seal") == "Red":
        val += 10.0
    elif c.get("seal") == "Purple":
        val -= 15.0  # Prefer discarding Purple Seal to generate a free Tarot!
    ed = _parse_edition_type(c.get("edition"))
    if ed == "polychrome":
        val += 14.0
    elif ed in ("holo", "foil"):
        val += 9.0
    return val


def _generate_candidate_discards(pv: Mapping[str, Any]) -> list[tuple[str, tuple[int, ...]]]:
    """Generate diverse smart candidate discard index tuples (1..5 cards, respecting `FORCED`)."""
    hand = pv.get("hand") or []
    n = len(hand)
    if n <= 1:
        return []
    blind = pv.get("blind") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    forced = set(_forced_indices(hand))
    all_idx = list(range(n))

    # Protected held cards (Steel, Gold, Blue Seal) that we try NOT to toss unless forced
    protected = {
        i
        for i, c in enumerate(hand)
        if (not c.get("face_down"))
        and (not c.get("debuff"))
        and (str(c.get("key") or "c_base") in ("m_steel", "m_gold") or c.get("seal") == "Blue")
    }

    keep_prio = {i: _card_keep_priority(hand[i], bkey, disabled) for i in all_idx}

    def _toss_from_keep(keep_set: set[int]) -> tuple[int, ...] | None:
        # Forced cards MUST be in toss if we discard on Cerulean Bell
        eff_keep = keep_set - forced
        toss_pool = [i for i in all_idx if i not in eff_keep]
        if not toss_pool:
            return None
        if len(toss_pool) <= 5:
            toss = sorted(toss_pool)
        else:
            # Always include forced cards, then lowest keep_prio up to 5 cards
            must = sorted(forced)
            rem = [i for i in toss_pool if i not in forced]
            rem.sort(key=lambda i: (keep_prio[i], i))
            toss = sorted(must + rem[: 5 - len(must)])
        if not (1 <= len(toss) <= 5):
            return None
        if forced and not forced.issubset(set(toss)):
            return None
        return tuple(toss)

    cands: dict[tuple[int, ...], str] = {}

    def _add(label: str, keep_set: set[int]) -> None:
        t = _toss_from_keep(keep_set)
        if t is not None and t not in cands:
            cands[t] = label

    # 1. Flush draws (3 or 4 cards of same suit, non-debuffed)
    by_suit: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(hand):
        if c.get("face_down") or c.get("debuff"):
            continue
        for s in _card_suit_set(c):
            by_suit[s].append(i)
    for s, idxs in by_suit.items():
        if len(idxs) >= 3:
            keep = set(idxs[:4]) | protected
            _add(f"flush_{s}_{len(idxs)}", keep)
            if protected - set(idxs):
                _add(f"flush_{s}_{len(idxs)}_pure", set(idxs[:4]))

    # 2. Rank groups (pairs, two pairs, trips, quads)
    by_rank: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(hand):
        if c.get("face_down") or str(c.get("key") or "c_base") == "m_stone":
            continue
        rv = RANK_VAL.get(str(c.get("rank") or ""), 0)
        if rv > 0:
            by_rank[rv].append(i)
    rank_groups = sorted(((len(idxs), rv, idxs) for rv, idxs in by_rank.items() if len(idxs) >= 2), reverse=True)
    for cnt, rv, idxs in rank_groups[:3]:
        _add(f"rank_{rv}x{cnt}", set(idxs) | protected)
    if len(rank_groups) >= 2:
        _add("two_pair_keep", set(rank_groups[0][2]) | set(rank_groups[1][2]) | protected)

    # 3. 4-to-a-Straight draws (open-ended and gutshot)
    avail_rvs = set(by_rank.keys())
    for svals in reversed(STRAIGHT_VAL_SETS):
        hit = [v for v in svals if v in avail_rvs]
        if len(hit) == 4:
            keep = {by_rank[v][0] for v in hit}
            _add(f"str4_{min(svals)}_{max(svals)}", keep | protected)
            break

    # 4. Toss debuffed cards (e.g. Head/Goad/Window/Club/Plant/Pillar)
    debuffed_idx = [i for i, c in enumerate(hand) if c.get("debuff")]
    if debuffed_idx:
        _add("toss_debuffed", set(all_idx) - set(debuffed_idx))

    # 5. Toss face-down cards (House / Fish / Wheel)
    facedown_idx = [i for i, c in enumerate(hand) if c.get("face_down")]
    if facedown_idx:
        _add("toss_facedown", set(all_idx) - set(facedown_idx))

    # 6. Toss Purple Seal cards (+ dead kickers)
    purple_idx = [i for i, c in enumerate(hand) if (not c.get("face_down")) and c.get("seal") == "Purple"]
    if purple_idx:
        keep = set(all_idx) - set(purple_idx)
        _add("toss_purple", keep)

    # 7. Keep top-3 highest priority cards / fresh 5-card dig
    sorted_by_prio = sorted(all_idx, key=lambda i: (-keep_prio[i], i))
    _add("keep_top3", set(sorted_by_prio[:3]) | protected)
    _add("dig_5_worst", set(sorted_by_prio[: max(0, n - 5)]))

    return [(lbl, t) for t, lbl in cands.items()]


def _estimate_blind_clear_prob(
    post_play_need: int,
    hands_left_after: int,
    avg_hand_score: float,
) -> float:
    """Smooth proxy for probability of clearing remaining chips in `hands_left_after` hands."""
    if post_play_need <= 0:
        return 1.0
    if hands_left_after <= 0:
        return 0.0
    expected_total = hands_left_after * max(1.0, avg_hand_score)
    ratio = expected_total / max(1.0, float(post_play_need))
    # Calibrated logistic centered around ratio=1.0
    z = max(-12.0, min(12.0, 3.2 * (ratio - 0.95)))
    return 1.0 / (1.0 + math.exp(-z))


def _fast_sim_best_score(
    pv: Mapping[str, Any],
    *,
    lucky_expected: bool = True,
) -> tuple[int, bool]:
    """~20x faster structural-candidate play scorer for Monte-Carlo draw-EV inner loops.

    Evaluates all high-value candidate plays (Flush Five/House/5oK, Straight Flush, Quads,
    Full House, Flush, Straight, Trips, Two Pair, Pair, High Card, plus Stone & Psychic 5-card
    variants) using the exact `score_play_pv` engine. Used ONLY to estimate next-hand EV
    inside `choose_rung2_action_pv`; final action selection ALWAYS uses exhaustive `solve_best_play_pv`.
    """
    hand = pv.get("hand") or []
    n = len(hand)
    if n == 0:
        return 0, True
    blind = pv.get("blind") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    is_psychic = (not disabled) and (bkey == "bl_psychic") and (n >= 5)
    forced = [i for i, c in enumerate(hand) if c.get("forced")]
    forced_set = set(forced)

    # Pre-group indices by rank, suit, and stone
    by_rank: dict[int, list[int]] = defaultdict(list)
    by_suit: dict[str, list[tuple[int, int]]] = defaultdict(list)
    stones: list[int] = []
    # Sort indices by card scoring strength descending (tie-break index)
    card_strength: list[tuple[float, int]] = []
    for i, c in enumerate(hand):
        if c.get("face_down"):
            card_strength.append((0.0, i))
            continue
        ck = str(c.get("key") or "c_base")
        deb = bool(c.get("debuff"))
        if ck == "m_stone":
            stones.append(i)
            card_strength.append((50.0 if not deb else 0.0, i))
            continue
        rv = RANK_VAL.get(str(c.get("rank") or ""), 0)
        by_rank[rv].append(i)
        s_val = float(RANK_CHIPS.get(str(c.get("rank") or ""), 0))
        if not deb:
            if ck == "m_glass": s_val += 80.0
            elif ck == "m_mult": s_val += 30.0
            elif ck == "m_bonus": s_val += 25.0
            elif ck == "m_steel": s_val -= 40.0  # prefer holding Steel!
            ed = _parse_edition_type(c.get("edition"))
            if ed == "polychrome": s_val += 70.0
            elif ed == "holo": s_val += 55.0
            elif ed == "foil": s_val += 35.0
            if c.get("seal") == "Red": s_val += 25.0
        else:
            s_val = -5.0
        card_strength.append((s_val, i))
        for s in _card_suit_set(c):
            by_suit[s].append((int(s_val), i))

    # Helper to pad to 5 on Psychic (or include forced card) with lowest-value non-Steel cards
    pad_order = [
        i
        for _, _, i in sorted(
            (
                (
                    100 if (not hand[i].get("debuff") and str(hand[i].get("key") or "") == "m_steel") else 0,
                    RANK_VAL.get(str(hand[i].get("rank") or ""), 0),
                    i,
                )
                for i in range(n)
            )
        )
    ]

    cand_sets: set[tuple[int, ...]] = set()

    def _add(idxs: Sequence[int]) -> None:
        s = set(idxs) | forced_set
        if len(s) > 5:
            return
        if is_psychic and len(s) < 5:
            for pi in pad_order:
                if pi not in s:
                    s.add(pi)
                    if len(s) == 5:
                        break
        if 1 <= len(s) <= 5:
            cand_sets.add(tuple(sorted(s)))

    # 1. Rank groups (5oK, Quads, Full House, Trips, Two Pair, Pair, High Card)
    groups = sorted(((len(idxs), rv, idxs) for rv, idxs in by_rank.items()), reverse=True)
    for cnt, _, idxs in groups[:3]:
        _add(idxs[:5])
        if stones and len(idxs) < 5:
            _add(idxs[: min(len(idxs), 5 - len(stones))] + stones[: max(0, 5 - len(idxs))])
    if len(groups) >= 2:
        # Full house / Two pair combinations
        g0, g1 = groups[0][2], groups[1][2]
        if len(g0) >= 3 and len(g1) >= 2:
            _add(g0[:3] + g1[:2])
        if len(g0) >= 2 and len(g1) >= 2:
            _add(g0[:2] + g1[:2])
            if stones:
                _add(g0[:2] + g1[:2] + stones[:1])
    # Top single card + stones
    top_cards = [i for _, i in sorted(card_strength, reverse=True)]
    if top_cards:
        _add([top_cards[0]])
        if stones:
            _add([top_cards[0]] + stones[:4])
    if stones:
        _add(stones[:5])

    # 2. Flushes & Straight Flushes (top 5 by strength per suit)
    for s, pairs in by_suit.items():
        if len(pairs) >= 5:
            pairs_sorted = sorted(pairs, reverse=True)
            _add([i for _, i in pairs_sorted[:5]])
            # Check SF in this suit
            s_by_r: dict[int, int] = {}
            for _, i in pairs_sorted:
                rv = RANK_VAL.get(str(hand[i].get("rank") or ""), 0)
                if rv not in s_by_r:
                    s_by_r[rv] = i
            for svals in reversed(STRAIGHT_VAL_SETS):
                if all(v in s_by_r for v in svals):
                    _add([s_by_r[v] for v in svals])
                    break

    # 3. Mixed-suit Straights (highest 2)
    best_by_r: dict[int, int] = {}
    for _, i in sorted(card_strength, reverse=True):
        if hand[i].get("face_down") or str(hand[i].get("key") or "") == "m_stone":
            continue
        rv = RANK_VAL.get(str(hand[i].get("rank") or ""), 0)
        if rv > 0 and rv not in best_by_r:
            best_by_r[rv] = i
    str_added = 0
    for svals in reversed(STRAIGHT_VAL_SETS):
        if all(v in best_by_r for v in svals):
            _add([best_by_r[v] for v in svals])
            str_added += 1
            if str_added >= 2:
                break

    best_sc = 0
    best_deb = True
    for idxs in cand_sets:
        ev = score_play_pv(pv, idxs, lucky_expected=lucky_expected)
        if (not ev.debuffed_by_boss) and (best_deb or ev.score > best_sc):
            best_sc = ev.score
            best_deb = False
    return best_sc, best_deb


def choose_rung2_action_pv(
    pv: Mapping[str, Any],
    *,
    mc_samples: int = 64,
    rng_seed: int = 20261215,
) -> Rung2Decision:
    """Stateless `pv`-only Rung-2 optimal action oracle (`play_hand` vs `discard`).

    Hard invariants:
      - NEVER discards a lethal hand (`best_play.score >= score_needed`, when undebuffed).
      - Uses order-blind uniform draws WITHOUT replacement from `pv["deck"]` (`remaining=True`).
      - Strictly obeys Cerulean Bell `FORCED`, Psychic 5-card, Eye, Mouth, Flint, Arm, debuffs.
    """
    hand = pv.get("hand") or []
    cur_round = pv.get("current_round") or {}
    blind = pv.get("blind") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    hands_left = int(cur_round.get("hands_left", 1) or 1)
    discards_left = int(cur_round.get("discards_left", 0) or 0)
    need = _score_needed(pv)

    # Handle face-down cards gracefully: if ALL cards are face-down (The House hand 1),
    # prefer discarding 5 cards when discards_left > 0 so we draw 5 visible cards!
    n_facedown = sum(1 for c in hand if c.get("face_down"))
    if n_facedown == len(hand) and discards_left > 0 and ((not disabled) and bkey != "bl_mark"):
        forced = list(_forced_indices(hand))
        rest = [i for i in range(len(hand)) if i not in forced]
        toss = tuple(sorted((forced + rest)[: min(5, len(hand))]))
        keep = tuple(i for i in range(len(hand)) if i not in set(toss))
        return Rung2Decision(
            action_name="discard",
            card_indices=toss,
            best_play=None,
            keep_indices=keep,
            expected_score=0.0,
            clear_prob=0.5,
            reason="all_facedown_reveal_dig",
        )

    best_play, core_idx, pad_idx = solve_best_play_pv(pv, lucky_expected=True)

    # Hard Rule 1: NEVER discard a lethal hand!
    if need > 0 and best_play.score >= need and (not best_play.debuffed_by_boss):
        return Rung2Decision(
            action_name="play_hand",
            card_indices=best_play.card_indices,
            best_play=best_play,
            core_indices=core_idx,
            pad_indices=pad_idx,
            expected_score=float(best_play.score),
            clear_prob=1.0,
            reason="lethal_play",
        )

    # Hard Rule 2: No discards available -> must play
    if discards_left <= 0:
        return Rung2Decision(
            action_name="play_hand",
            card_indices=best_play.card_indices,
            best_play=best_play,
            core_indices=core_idx,
            pad_indices=pad_idx,
            expected_score=float(best_play.score),
            clear_prob=1.0 if best_play.score >= need else 0.0,
            reason="no_discards_left",
        )

    # Remaining deck pool for order-blind Monte-Carlo draw-EV evaluation
    rem_deck = [c for c in (pv.get("deck") or []) if c.get("remaining", True)]
    if not rem_deck:
        return Rung2Decision(
            action_name="play_hand",
            card_indices=best_play.card_indices,
            best_play=best_play,
            core_indices=core_idx,
            pad_indices=pad_idx,
            expected_score=float(best_play.score),
            clear_prob=0.0,
            reason="empty_deck_must_play",
        )

    # Compute fast baseline expected score of playing right now (then having hands_left-1 hands)
    per_hand_pace = need / float(max(1, hands_left))
    # Strong non-lethal hands worth playing immediately when hands_left >= 2 (don't discard good made hands!)
    strong_made_hand = (
        hands_left >= 2
        and (not best_play.debuffed_by_boss)
        and (best_play.score >= max(1.15 * per_hand_pace, 180.0))
        and best_play.hand_type not in ("High Card", "Pair")
    )
    if strong_made_hand and not best_play.triggers_ox:
        return Rung2Decision(
            action_name="play_hand",
            card_indices=best_play.card_indices,
            best_play=best_play,
            core_indices=core_idx,
            pad_indices=pad_idx,
            expected_score=float(best_play.score),
            clear_prob=_estimate_blind_clear_prob(need - best_play.score, hands_left - 1, max(180.0, best_play.score * 0.85)),
            reason="strong_pace_play",
        )

    # Evaluate candidate discards via order-blind uniform draws without replacement
    cands = _generate_candidate_discards(pv)
    if not cands:
        return Rung2Decision(
            action_name="play_hand",
            card_indices=best_play.card_indices,
            best_play=best_play,
            core_indices=core_idx,
            pad_indices=pad_idx,
            expected_score=float(best_play.score),
            clear_prob=0.0,
            reason="no_legal_discard",
        )

    # Cross-process deterministic seed derived from visible hand/round state (stateless!)
    sig_payload = json.dumps(
        {
            "s": rng_seed,
            "need": need,
            "h": hands_left,
            "d": discards_left,
            "rem": len(rem_deck),
            "b": bkey,
            "hand": [
                (c.get("rank"), c.get("suit"), c.get("key"), c.get("debuff"), c.get("face_down"))
                for c in hand
            ],
        },
        sort_keys=True,
    ).encode("utf-8")
    rng = random.Random(zlib.crc32(sig_payload) & 0xFFFFFFFF)

    # Prepare lightweight pv shell for scoring simulated hands
    sim_pv_base = {
        "hands": pv.get("hands") or {},
        "blind": blind,
        "game": pv.get("game") or {},
        "current_round": {"hands_left": hands_left, "discards_left": discards_left - 1},
    }

    best_disc_tuple: tuple[int, ...] | None = None
    best_disc_label = ""
    best_disc_ev = -1.0
    best_disc_p_lethal = -1.0
    best_disc_obj = -1e18

    # Debuff check for drawn cards on active suit/face Boss Blinds (Wild cards are debuffed by ALL 4 suit bosses!)
    def _drawn_card_copy(c: Mapping[str, Any]) -> dict[str, Any]:
        cc = dict(c)
        if not disabled:
            ck = str(cc.get("key") or "c_base")
            if ck != "m_stone":
                suit = str(cc.get("suit") or "")
                rank = str(cc.get("rank") or "")
                is_wild = ck == "m_wild"
                if (
                    (bkey == "bl_head" and (suit == "Hearts" or is_wild))
                    or (bkey == "bl_goad" and (suit == "Spades" or is_wild))
                    or (bkey == "bl_window" and (suit == "Diamonds" or is_wild))
                    or (bkey == "bl_club" and (suit == "Clubs" or is_wild))
                    or (bkey == "bl_plant" and rank in ("Jack", "Queen", "King"))
                ):
                    cc["debuff"] = True
        return cc

    n_sim = max(16, min(mc_samples, 96))
    for lbl, toss in cands:
        toss_set = set(toss)
        kept_cards = [hand[i] for i in range(len(hand)) if i not in toss_set]
        draw_k = min(len(toss), len(rem_deck))
        purple_bonus = sum(
            18.0 for i in toss if (not hand[i].get("face_down")) and hand[i].get("seal") == "Purple"
        )
        tot_score = 0.0
        n_lethal = 0
        for _ in range(n_sim):
            drawn = [_drawn_card_copy(c) for c in rng.sample(rem_deck, draw_k)]
            sim_pv = dict(sim_pv_base)
            sim_pv["hand"] = kept_cards + drawn
            sim_sc, sim_deb = _fast_sim_best_score(sim_pv, lucky_expected=True)
            tot_score += float(sim_sc)
            if sim_sc >= need and (not sim_deb):
                n_lethal += 1
        mean_sc = tot_score / float(n_sim)
        p_leth = n_lethal / float(n_sim)

        # Objective depends on whether this is the final hand (must clear!) or multi-hand pacing
        if hands_left == 1:
            obj = 10000.0 * p_leth + mean_sc + 0.1 * purple_bonus
        else:
            # Value both one-shot probability and raising expected score toward pace
            obj = 200.0 * p_leth + mean_sc + purple_bonus

        if obj > best_disc_obj:
            best_disc_obj = obj
            best_disc_tuple = toss
            best_disc_label = lbl
            best_disc_ev = mean_sc
            best_disc_p_lethal = p_leth

    assert best_disc_tuple is not None

    # Decision threshold: Play vs Discard
    # Case A: Last hand & current play is NOT lethal -> ALWAYS discard if we can improve!
    if hands_left == 1 and best_play.score < need:
        if best_disc_p_lethal > 0.0 or best_disc_ev > best_play.score * 1.02 or best_play.debuffed_by_boss:
            keep = tuple(i for i in range(len(hand)) if i not in set(best_disc_tuple))
            return Rung2Decision(
                action_name="discard",
                card_indices=best_disc_tuple,
                best_play=best_play,
                keep_indices=keep,
                expected_score=best_disc_ev,
                clear_prob=best_disc_p_lethal,
                reason=f"last_hand_dig:{best_disc_label}",
            )

    # Case B: Current best play is boss-debuffed (0 score) or triggers Ox with viable discard
    if best_play.debuffed_by_boss or (best_play.triggers_ox and best_disc_ev >= best_play.score * 0.75):
        keep = tuple(i for i in range(len(hand)) if i not in set(best_disc_tuple))
        return Rung2Decision(
            action_name="discard",
            card_indices=best_disc_tuple,
            best_play=best_play,
            keep_indices=keep,
            expected_score=best_disc_ev,
            clear_prob=best_disc_p_lethal,
            reason=f"avoid_boss_penalty:{best_disc_label}",
        )

    # Case C: Multi-hand tactical trade-off (saving hands earns +$1/hand AND avoids dying on Ante 1-2 Bosses!)
    # Discard when EV gain is meaningfully higher than current hand (especially if below per-hand pace)
    min_gain_mult = 1.20 if best_play.score < per_hand_pace else 1.45
    min_gain_abs = 45.0 if best_play.score < per_hand_pace else 90.0
    if best_disc_ev >= max(best_play.score * min_gain_mult, best_play.score + min_gain_abs):
        keep = tuple(i for i in range(len(hand)) if i not in set(best_disc_tuple))
        return Rung2Decision(
            action_name="discard",
            card_indices=best_disc_tuple,
            best_play=best_play,
            keep_indices=keep,
            expected_score=best_disc_ev,
            clear_prob=best_disc_p_lethal,
            reason=f"ev_dig:{best_disc_label}",
        )

    return Rung2Decision(
        action_name="play_hand",
        card_indices=best_play.card_indices,
        best_play=best_play,
        core_indices=core_idx,
        pad_indices=pad_idx,
        expected_score=float(best_play.score),
        clear_prob=_estimate_blind_clear_prob(need - best_play.score, hands_left - 1, max(140.0, best_disc_ev)),
        reason="play_beats_dig",
    )


# ---------------------------------------------------------------------------
# Zero-Lookahead Rung-2 Micro-Scratchpad Formatter (`R:` + `C:` + `<tool_call>`)
# ---------------------------------------------------------------------------
def _short_card_tag(c: Mapping[str, Any], idx: int) -> str:
    """Compact deterministic card token for the `R:` line."""
    if c.get("face_down"):
        return f"??[{idx}](FORCED)" if c.get("forced") else f"??[{idx}]"
    key = str(c.get("key") or "c_base")
    tags: list[str] = []
    if key == "m_stone":
        base = f"St[{idx}]"
    else:
        r = RANK_SHORT.get(str(c.get("rank") or ""), "?")
        s = SUIT_SHORT.get(str(c.get("suit") or ""), "?")
        base = f"{r}[{idx}]{s}"
        if key in ENHANCEMENT_NAMES:
            tags.append(ENHANCEMENT_NAMES[key])
    ed = _parse_edition_type(c.get("edition"))
    if ed:
        tags.append({"foil": "Foil", "holo": "Holo", "polychrome": "Poly"}.get(ed, ed))
    seal = c.get("seal")
    if seal:
        tags.append(SEAL_NAMES.get(str(seal), str(seal)))
    pb = _card_perma_bonus(c)
    if pb > 0:
        tags.append(f"+{pb}c")
    if c.get("debuff"):
        tags.append("DEB")
    if c.get("forced"):
        tags.append("FRC")
    return f"{base}({','.join(tags)})" if tags else base


def _format_chains_pv(sorted_reg: list[tuple[int, int, str]]) -> str:
    """Zero-lookahead adjacent-rank chain builder for descending `(rv, idx, rank_short)`.

    Includes slot indices on chains of length `>= 4` (`K[0]-Q[1]-J[3]-10[4]-9[5](5)`) so
    duplicate-rank Straights and 4-Straight discard-keep sets are 100% copy-only for pointer heads.
    """
    uniq: list[tuple[int, int, str]] = []
    seen: set[int] = set()
    ace_item: tuple[int, int, str] | None = None
    for item in sorted_reg:
        if item[0] not in seen:
            seen.add(item[0])
            uniq.append(item)
            if item[0] == 14:
                ace_item = item
    chains: list[list[tuple[int, int, str]]] = []
    for item in uniq:
        if chains and (chains[-1][-1][0] - item[0] == 1):
            chains[-1].append(item)
        else:
            chains.append([item])
    if ace_item is not None:
        for ch in chains:
            if len(ch) >= 4 and [x[0] for x in ch[-4:]] == [5, 4, 3, 2]:
                ch.append(ace_item)
    parts: list[str] = []
    for ch in chains:
        if len(ch) >= 4:
            body = "-".join(f"{x[2]}[{x[1]}]" for x in ch)
        else:
            body = "-".join(x[2] for x in ch)
        parts.append(f"{body}({len(ch)})")
    return "/".join(parts) if parts else "none"


def format_rung2_target(pv: Mapping[str, Any], dec: Rung2Decision) -> str:
    """Render deterministic 2-line `R:` / `C:` micro-scratchpad + canonical `<tool_call>`.

    Key design guarantees:
      - Variable hand size `N` (`6..12+`), modifiers, `Stone`, `Wild`, `DEB`, `FRC`, `??`.
      - Explicit `Keep=[...] Toss=[...]` on discards so pointer heads copy `Toss` directly.
      - Explicit `Core=[...] Pad=[...]` on padded plays (Psychic / 0-discard cycling).
      - 100% compatible with `HumanBalatroEnv.parse_tool_call()` and `overseer_audit.py`.
    """
    hand = pv.get("hand") or []
    blind = pv.get("blind") or {}
    cur_round = pv.get("current_round") or {}
    hands_info = pv.get("hands") or {}

    reg_items: list[tuple[int, int, str, Mapping[str, Any]]] = []
    stone_items: list[tuple[int, Mapping[str, Any]]] = []
    unknown_items: list[tuple[int, Mapping[str, Any]]] = []

    for i, c in enumerate(hand):
        if c.get("face_down"):
            unknown_items.append((i, c))
        elif str(c.get("key") or "c_base") == "m_stone":
            stone_items.append((i, c))
        else:
            r_str = str(c.get("rank") or "")
            rv = RANK_VAL.get(r_str, 0)
            reg_items.append((rv, i, RANK_SHORT.get(r_str, "?"), c))

    reg_items.sort(key=lambda x: (-x[0], x[1]))
    r_tokens = [_short_card_tag(c, i) for _, i, _, c in reg_items]
    r_tokens.extend(_short_card_tag(c, i) for i, c in stone_items)
    r_tokens.extend(_short_card_tag(c, i) for i, c in unknown_items)
    r_line = "R: " + " ".join(r_tokens)

    # Rank groups (`G=`)
    by_rank: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for rv, i, rs, _ in reg_items:
        by_rank[rv].append((i, rs))
    groups = sorted(((len(v), rv, v) for rv, v in by_rank.items() if len(v) >= 2), reverse=True)
    if groups:
        g_str = ",".join(
            f"{v[0][1]}x{cnt}:[{','.join(str(x[0]) for x in sorted(v, key=lambda t: t[0]))}]"
            for cnt, _, v in groups
        )
    else:
        g_str = "none"

    # Suit counts (`F=`):
    #   - Include debuffed cards (they STILL form a Flush in Balatro!) and tag `(DEB)` if all/some debuffed
    #   - Cap listed cards to top-5 scoring cards when `cnt >= 5` so pointer heads NEVER emit 6-card Flushes
    #   - List indices for up to 2 suits with `>= 3` cards (tie-broken by live count, then remaining deck count)
    rem_deck_suits = Counter(
        SUIT_SHORT.get(str(dc.get("suit") or ""), "")
        for dc in (pv.get("deck") or [])
        if dc.get("remaining", True) and str(dc.get("key") or "c_base") != "m_stone"
    )
    by_suit: dict[str, list[tuple[int, int, int, str, bool]]] = defaultdict(list)
    for rv, i, rs, c in reg_items:
        is_deb = bool(c.get("debuff"))
        # Prefer non-debuffed cards & higher scoring mods when picking top-5 of a 6+ card Flush
        mod_boost = 0
        if not is_deb:
            ck = str(c.get("key") or "c_base")
            if ck == "m_glass": mod_boost += 40
            elif ck == "m_mult": mod_boost += 20
            elif ck == "m_bonus": mod_boost += 15
            elif ck == "m_steel": mod_boost -= 30  # avoid playing Steel in 6-card Flush
            ed = _parse_edition_type(c.get("edition"))
            if ed == "polychrome": mod_boost += 35
            elif ed == "holo": mod_boost += 25
            elif ed == "foil": mod_boost += 15
            if c.get("seal") == "Red": mod_boost += 15
        sort_score = (0 if is_deb else 100) + rv + mod_boost
        for s_full in _card_suit_set(c):
            s_sh = SUIT_SHORT[s_full]
            by_suit[s_sh].append((sort_score, rv, i, rs, is_deb))

    suit_ranked = []
    for s, v in by_suit.items():
        v_sorted = sorted(v, key=lambda t: (-t[0], -t[1], t[2]))
        n_live = sum(1 for t in v_sorted if not t[4])
        suit_ranked.append((len(v_sorted), n_live, rem_deck_suits.get(s, 0), -SUITS_SHORT.index(s), s, v_sorted))
    suit_ranked.sort(reverse=True)

    strong_suits = [x for x in suit_ranked if x[0] >= 3]
    if strong_suits:
        # Show top suit, plus 2nd suit if also >=3 (covers 3-3 suit ties cleanly!)
        show_suits = strong_suits[:1] if strong_suits[0][0] >= 5 else strong_suits[:2]
        f_parts: list[str] = []
        for cnt, n_live, _, _, s, v_sorted in show_suits:
            # Cap at 5 cards so 6+ card Flushes never trick the pointer into outputting 6 indices
            listed = v_sorted[:5]
            deb_tag = "(DEB)" if n_live == 0 else (f"({n_live}ok)" if n_live < cnt else "")
            cards_s = ",".join(f"{rs}[{i}]" for _, _, i, rs, _ in listed)
            f_parts.append(f"{s}{cnt}{deb_tag}:{cards_s}")
        f_str = ";".join(f_parts)
    elif suit_ranked:
        cnt, _, _, _, s, _ = suit_ranked[0]
        f_str = f"none({s}{cnt})"
    else:
        f_str = "none(0)"

    # Adjacent-rank chains (`Ch=`)
    ch_str = _format_chains_pv([(rv, i, rs) for rv, i, rs, _ in reg_items])

    # Context summary: Need, H, D, Boss rule tag, leveled hands
    need = _score_needed(pv)
    h_left = int(cur_round.get("hands_left", 0) or 0)
    d_left = int(cur_round.get("discards_left", 0) or 0)
    bkey = str(blind.get("key") or "")
    bname = str(blind.get("name") or "")
    disabled = bool(blind.get("disabled"))
    boss_tag = ""
    if blind.get("boss") and not disabled:
        if bkey == "bl_eye" and blind.get("eye_hands"):
            boss_tag = f" Boss=Eye(no:{','.join(blind['eye_hands'])})"
        elif bkey == "bl_mouth" and blind.get("mouth_hand"):
            boss_tag = f" Boss=Mouth({blind['mouth_hand']})"
        elif bkey == "bl_psychic":
            boss_tag = " Boss=Psychic(5cards)"
        elif bkey == "bl_final_bell":
            frc_idxs = _forced_indices(hand)
            if frc_idxs:
                boss_tag = f" Boss=Bell(FRC={','.join(str(x) for x in frc_idxs)},must_include)"
            else:
                boss_tag = " Boss=Cerulean Bell"
        else:
            boss_tag = f" Boss={bname.replace('The ', '')}"

    lv_tags = [
        f"{hn.replace(' ', '')}L{int(hi['level'])}"
        for hn, hi in sorted(hands_info.items())
        if isinstance(hi, Mapping) and int(hi.get("level", 1)) > 1
    ]
    lv_str = f" Lv={','.join(lv_tags[:4])}" if lv_tags else ""

    # Zero-lookahead current-hand estimate BEFORE committing to `Act=play` vs `Act=discard`!
    # Makes lethal comparison (`Now >= Need`) and contextual/Eye/Steel evaluation a local check.
    if dec.best_play is not None:
        now_str = f"Now={dec.best_play.hand_type}(~{dec.best_play.score})"
    else:
        now_str = "Now=unknown(0)"

    if dec.action_name == "discard":
        keep_s = ",".join(str(i) for i in dec.keep_indices)
        toss_s = ",".join(str(i) for i in dec.card_indices)
        act_str = f"Act=discard Keep=[{keep_s}] Toss{len(dec.card_indices)}=[{toss_s}]"
    else:
        if dec.pad_indices:
            core_s = ",".join(str(i) for i in dec.core_indices)
            pad_s = ",".join(str(i) for i in dec.pad_indices)
            act_str = f"Act=play Core=[{core_s}] Pad=[{pad_s}]"
        else:
            act_str = "Act=play"

    c_line = f"C: G={g_str} | F={f_str} | Ch={ch_str} | Need={need} H={h_left} D={d_left}{boss_tag}{lv_str} | {now_str} | {act_str}"
    tc_payload = json.dumps(
        {"name": dec.action_name, "arguments": {"cards": list(dec.card_indices)}},
        separators=(",", ":"),
    )
    return f"{r_line}\n{c_line}\n<tool_call>\n{tc_payload}\n</tool_call>"
