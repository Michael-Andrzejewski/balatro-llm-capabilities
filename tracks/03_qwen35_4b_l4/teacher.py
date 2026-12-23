"""Human-View Algorithmic Teacher & Parallel SFT Dataset Miner for Balatro (Red Deck, White Stake).

Strictly consumes `env.get_player_view()` and `env.legal_actions()` only:
- Zero RNG peeking, zero deck-order inspection, zero face-down card reads, zero `snapshot()` calls.
- Zero exploits (no Crimson Bean reload, no multi-Chicot Manacle bug, no save-scum).
- Implements legitimate Red Deck White Stake Routes A/B/C:
  * Route A: Baron + Mime + Red Seal Steel Kings + Blueprint/Brainstorm + DNA + Burglar + The Serpent (e80-e170+, naneinf w/ 6-7 copies)
  * Route B: Perkeo + Cryptid (via Sixth Sense/Seance) + Baron/Mime (e150-naneinf) or Observatory fallback
  * Route C: Idol / Triboulet + Sock & Buskin + Red Seal Polychrome Glass Flush Five (e18-e35)
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import config
from env_wrapper import HumanViewBalatroEnv

# ---------------------------------------------------------------------------
# Constants & Canonical Balatro 1.0.1o Tables (Pure Static Game Knowledge)
# ---------------------------------------------------------------------------

RANK_ORDER: Dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}

RANK_CHIPS: Dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "T": 10,
    "J": 10,
    "Q": 10,
    "K": 10,
    "A": 11,
}

FACE_RANKS = frozenset({"J", "Q", "K"})
HACK_RANKS = frozenset({"2", "3", "4", "5"})
FIB_RANKS = frozenset({"A", "2", "3", "5", "8"})
EVEN_RANKS = frozenset({"2", "4", "6", "8", "10", "T"})
ODD_RANKS = frozenset({"A", "3", "5", "7", "9"})

# Base (chips, mult) at Level 1 for vanilla Balatro 1.0.1o
BASE_HAND_SCORES: Dict[str, Tuple[float, float]] = {
    "Flush Five": (160.0, 16.0),
    "Flush House": (140.0, 14.0),
    "Five of a Kind": (120.0, 12.0),
    "Straight Flush": (100.0, 8.0),
    "Four of a Kind": (60.0, 7.0),
    "Full House": (40.0, 4.0),
    "Flush": (35.0, 4.0),
    "Straight": (30.0, 4.0),
    "Three of a Kind": (30.0, 3.0),
    "Two Pair": (20.0, 2.0),
    "Pair": (10.0, 2.0),
    "High Card": (5.0, 1.0),
}

# Joker strategic tiers (normalized lowercase names)
COPY_JOKERS = frozenset({"blueprint", "brainstorm"})
S_PLUS_JOKERS = frozenset({"blueprint", "brainstorm", "invisible joker", "showman", "perkeo"})
S_CORE_BARON = frozenset({"baron", "mime", "dna", "burglar"})
S_CORE_IDOL = frozenset({"the idol", "idol", "triboulet", "sock and buskin", "dusk", "hack"})
A_ECON_JOKERS = frozenset({
    "mail-in rebate",
    "golden ticket",
    "reserved parking",
    "trading card",
    "sixth sense",
    "rocket",
    "cloud 9",
    "to the moon",
    "business card",
    "faceless joker",
    "golden joker",
    "egg",
    "gift card",
})
B_BRIDGE_JOKERS = frozenset({
    "hanging chad",
    "photograph",
    "gros michel",
    "cavendish",
    "abstract joker",
    "half joker",
    "bloodstone",
    "oops! all 6s",
    "dusk",
    "ancient joker",
    "hologram",
    "constellation",
    "yorick",
    "canio",
    "campfire",
    "mystic summit",
    "raised fist",
    "smiley face",
    "scary face",
    "fibonacci",
    "even steven",
    "odd todd",
    "scholar",
    "blackboard",
    "card sharp",
    "acrobat",
    "stuntman",
    "bull",
    "bootstraps",
})

VOUCHER_PRIORITY: Dict[str, float] = {
    "director's cut": 100.0,
    "retcon": 110.0,
    "overstock": 92.0,
    "overstock plus": 95.0,
    "blank": 88.0,
    "antimatter": 108.0,
    "paint brush": 94.0,
    "palette": 98.0,
    "reroll surplus": 90.0,
    "reroll glut": 93.0,
    "grabber": 86.0,
    "nacho tong": 91.0,
    "seed money": 84.0,
    "money tree": 89.0,
    "crystal ball": 76.0,
    "omen globe": 87.0,
    "telescope": 72.0,
    "observatory": 74.0,  # boosted to 115.0 if Perkeo owned
    "wasteful": 68.0,
    "recyclomancy": 70.0,
    "clearance sale": 75.0,
    "liquidation": 78.0,
    "tarot merchant": 62.0,
    "tarot tycoon": 66.0,
    "hone": 55.0,
    "glow up": 60.0,
    "hieroglyph": 45.0,
    "petroglyph": 40.0,
}

SPECTRAL_PRIORITY: Dict[str, float] = {
    "the soul": 120.0,
    "soul": 120.0,
    "deja vu": 105.0,
    "immolate": 95.0,
    "cryptid": 92.0,  # boosted to 115.0 if Perkeo owned
    "aura": 86.0,
    "ectoplasm": 82.0,  # capped at <=2 uses to protect hand size
    "trance": 74.0,
    "medium": 78.0,
    "ankh": 45.0,
    "hex": 40.0,
    "talisman": 68.0,
    "wraith": 30.0,
    "ouija": 20.0,
    "ectoplasm_extra": -20.0,
}

TAROT_PRIORITY: Dict[str, float] = {
    "death": 100.0,
    "the hanged man": 92.0,
    "hanged man": 92.0,
    "the hermit": 88.0,
    "hermit": 88.0,
    "temperance": 86.0,
    "the fool": 84.0,
    "fool": 84.0,
    "the chariot": 80.0,
    "chariot": 80.0,
    "the devil": 76.0,
    "devil": 76.0,
    "justice": 74.0,
    "strength": 72.0,
    "the wheel of fortune": 55.0,
    "wheel of fortune": 55.0,
    "the emperor": 65.0,
    "emperor": 65.0,
    "the high priestess": 50.0,
    "high priestess": 50.0,
    "the sun": 46.0,
    "the star": 46.0,
    "the moon": 46.0,
    "the world": 46.0,
    "the magician": 52.0,
    "the empress": 44.0,
    "the hierophant": 42.0,
    "judgement": 40.0,
    "the lovers": 35.0,
    "the tower": 10.0,
}


# ---------------------------------------------------------------------------
# Defensive Accessors for player_view() (dict or dataclass/object agnostic)
# ---------------------------------------------------------------------------

def _get(obj: Any, *keys: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] is not None:
                return obj[k]
        return default
    for k in keys:
        if hasattr(obj, k):
            val = getattr(obj, k)
            if val is not None:
                return val
    return default


def _norm(name: Any) -> str:
    if name is None:
        return ""
    return str(name).strip().lower()


def _parse_rank(card: Any) -> str:
    if _get(card, "face_down", "flipped", default=False):
        return "?"
    r = _get(card, "rank", "value", default="?")
    s = str(r).strip().upper()
    if s in {"10", "T", "TEN"}:
        return "10"
    if s in {"KING", "K"}:
        return "K"
    if s in {"QUEEN", "Q"}:
        return "Q"
    if s in {"JACK", "J"}:
        return "J"
    if s in {"ACE", "A"}:
        return "A"
    return s if s in RANK_ORDER else "?"


def _parse_suit(card: Any) -> str:
    if _get(card, "face_down", "flipped", default=False):
        return "?"
    su = str(_get(card, "suit", default="?")).strip().upper()
    if su.startswith("S") or "♠" in su:
        return "S"
    if su.startswith("H") or "♥" in su:
        return "H"
    if su.startswith("C") or "♣" in su:
        return "C"
    if su.startswith("D") or "♦" in su:
        return "D"
    return "?"


def _card_enh(card: Any) -> str:
    if _get(card, "face_down", "flipped", default=False):
        return ""
    return _norm(_get(card, "enhancement", "enh", default=""))


def _card_seal(card: Any) -> str:
    if _get(card, "face_down", "flipped", default=False):
        return ""
    return _norm(_get(card, "seal", default=""))


def _card_edition(card: Any) -> str:
    if _get(card, "face_down", "flipped", default=False):
        return ""
    return _norm(_get(card, "edition", default=""))


def _card_debuffed(card: Any) -> bool:
    return bool(_get(card, "debuffed", "debuff", default=False))


def _joker_name(joker: Any) -> str:
    if _get(joker, "face_down", "flipped", default=False):
        return "unknown"
    return _norm(_get(joker, "name", "key", "id", default=""))


def _joker_edition(joker: Any) -> str:
    return _norm(_get(joker, "edition", default=""))


def _joker_sell_value(joker: Any) -> int:
    try:
        return int(_get(joker, "sell_value", "sell_cost", default=1))
    except (TypeError, ValueError):
        return 1


def _card_quality_score(card: Any, target_rank: str, target_suit: str, archetype: str) -> float:
    """Scalar value of a playing card for keeping/cloning (higher = better engine card)."""
    rank = _parse_rank(card)
    if rank == "?":
        return 0.0
    suit = _parse_suit(card)
    enh = _card_enh(card)
    seal = _card_seal(card)
    ed = _card_edition(card)

    score = 0.0
    if rank == target_rank:
        score += 30.0
    elif rank == "Q":
        score += 6.0  # Strength -> K
    if suit == target_suit:
        score += 8.0

    if "red" in seal:
        score += 45.0
    elif "blue" in seal:
        score += 18.0
    elif "purple" in seal:
        score += 16.0
    elif "gold" in seal:
        score += 12.0

    if "polychrome" in ed:
        score += 22.0 if archetype == "IDOL_SOCK" else 10.0
    elif "holo" in ed:
        score += 5.0
    elif "foil" in ed:
        score += 4.0

    if "steel" in enh:
        score += 32.0 if archetype in {"BARON_MIME", "PERKEO_CRYPTID"} else 12.0
    elif "gold" in enh:
        score += 18.0
    elif "glass" in enh:
        score += 28.0 if archetype == "IDOL_SOCK" else 14.0
    elif "lucky" in enh:
        score += 6.0
    elif "mult" in enh or "bonus" in enh:
        score += 3.0

    return score


# ---------------------------------------------------------------------------
# Visible-Only 1-Step Hand Evaluator (Strictly player_view() Arithmetic)
# ---------------------------------------------------------------------------

def _classify_hand(played: Sequence[Any]) -> Tuple[str, List[int]]:
    """Return (hand_name, scoring_indices_within_played)."""
    n = len(played)
    if n == 0:
        return "High Card", []

    ranks: List[str] = []
    suits: List[str] = []
    is_stone: List[bool] = []
    is_wild: List[bool] = []
    for c in played:
        enh = _card_enh(c)
        stone = "stone" in enh
        is_stone.append(stone)
        is_wild.append("wild" in enh and not _card_debuffed(c))
        ranks.append("?" if stone else _parse_rank(c))
        suits.append("?" if stone else _parse_suit(c))

    non_stone_idx = [i for i in range(n) if not is_stone[i] and ranks[i] != "?"]
    stone_idx = [i for i in range(n) if is_stone[i]]

    if not non_stone_idx:
        return "High Card", stone_idx

    rank_counts = Counter(ranks[i] for i in non_stone_idx)
    groups = sorted(rank_counts.items(), key=lambda kv: (kv[1], RANK_ORDER.get(kv[0], 0)), reverse=True)

    # Flush check (5 cards, all non-stone or wild matching one suit)
    is_flush = False
    if len(non_stone_idx) == 5:
        concrete_suits = {suits[i] for i in non_stone_idx if not is_wild[i] and suits[i] != "?"}
        if len(concrete_suits) <= 1 and all(suits[i] != "?" or is_wild[i] for i in non_stone_idx):
            is_flush = True

    # Straight check (5 distinct non-stone ranks)
    is_straight = False
    if len(non_stone_idx) == 5 and len(rank_counts) == 5:
        vals = sorted(RANK_ORDER[r] for r in rank_counts)
        if vals[-1] - vals[0] == 4:
            is_straight = True
        elif vals == [2, 3, 4, 5, 14]:  # Wheel A-2-3-4-5
            is_straight = True

    top_rank, top_cnt = groups[0]
    sec_rank, sec_cnt = groups[1] if len(groups) > 1 else ("", 0)

    if top_cnt == 5:
        name = "Flush Five" if is_flush else "Five of a Kind"
        return name, list(range(n))
    if top_cnt == 3 and sec_cnt == 2:
        name = "Flush House" if is_flush else "Full House"
        return name, list(range(n))
    if is_flush and is_straight:
        return "Straight Flush", list(range(n))
    if top_cnt == 4:
        scoring = [i for i in non_stone_idx if ranks[i] == top_rank] + stone_idx
        return "Four of a Kind", scoring
    if is_flush:
        return "Flush", list(range(n))
    if is_straight:
        return "Straight", list(range(n))
    if top_cnt == 3:
        scoring = [i for i in non_stone_idx if ranks[i] == top_rank] + stone_idx
        return "Three of a Kind", scoring
    if top_cnt == 2 and sec_cnt == 2:
        scoring = [i for i in non_stone_idx if ranks[i] in (top_rank, sec_rank)] + stone_idx
        return "Two Pair", scoring
    if top_cnt == 2:
        scoring = [i for i in non_stone_idx if ranks[i] == top_rank] + stone_idx
        return "Pair", scoring

    best_i = max(non_stone_idx, key=lambda i: RANK_ORDER.get(ranks[i], 0))
    return "High Card", [best_i] + stone_idx


def _resolve_joker_copies(jokers: Sequence[Any]) -> List[Tuple[str, Any]]:
    """Resolve Blueprint (copies right) and Brainstorm (copies leftmost) without cycles."""
    names = [_joker_name(j) for j in jokers]
    n = len(jokers)
    resolved: List[Tuple[str, Any]] = []
    for idx in range(n):
        cur = idx
        seen = set()
        while cur not in seen and 0 <= cur < n:
            seen.add(cur)
            nm = names[cur]
            if nm == "blueprint" and cur + 1 < n:
                cur = cur + 1
            elif nm == "brainstorm" and cur != 0:
                cur = 0
            else:
                break
        if cur in seen and names[cur] in COPY_JOKERS:
            resolved.append(("noop", jokers[idx]))
        else:
            resolved.append((names[cur], jokers[cur]))
    return resolved


def eval_visible_play(
    played: Sequence[Any],
    held: Sequence[Any],
    jokers: Sequence[Any],
    hand_levels: Dict[str, Any],
    boss_name: str = "",
    hands_left: int = 1,
    discards_left: int = 0,
    dollars: int = 0,
) -> float:
    """Estimate hand score using ONLY visible player_view() state (no RNG peeking)."""
    if not played:
        return 0.0

    hand_name, scoring_indices = _classify_hand(played)
    scoring_set = set(scoring_indices)

    # Base chips & mult from visible hand_levels
    chips, mult = BASE_HAND_SCORES.get(hand_name, (5.0, 1.0))
    lvl_entry = hand_levels.get(hand_name) or hand_levels.get(hand_name.lower())
    if isinstance(lvl_entry, dict):
        chips = float(_get(lvl_entry, "chips", default=chips))
        mult = float(_get(lvl_entry, "mult", default=mult))
    elif isinstance(lvl_entry, (tuple, list)) and len(lvl_entry) >= 2:
        chips, mult = float(lvl_entry[0]), float(lvl_entry[1])

    boss_l = _norm(boss_name)
    if "flint" in boss_l:
        chips = max(1.0, math.floor(chips * 0.5 + 0.5))
        mult = max(1.0, math.floor(mult * 0.5 + 0.5))

    resolved = _resolve_joker_copies(jokers)
    resolved_names = [nm for nm, _ in resolved]

    # Count retrigger & per-card triggers
    chad_cnt = sum(1 for nm in resolved_names if nm == "hanging chad")
    sock_cnt = sum(1 for nm in resolved_names if nm == "sock and buskin")
    hack_cnt = sum(1 for nm in resolved_names if nm == "hack")
    dusk_cnt = sum(1 for nm in resolved_names if nm == "dusk") if hands_left == 1 else 0
    mime_cnt = sum(1 for nm in resolved_names if nm == "mime")
    baron_cnt = sum(1 for nm in resolved_names if nm == "baron")
    photo_cnt = sum(1 for nm in resolved_names if nm == "photograph")
    trib_cnt = sum(1 for nm in resolved_names if nm == "triboulet")
    idol_jokers = [j for nm, j in resolved if nm in {"the idol", "idol"}]
    blood_cnt = sum(1 for nm in resolved_names if nm == "bloodstone")
    oops_cnt = sum(1 for nm in resolved_names if nm == "oops! all 6s")
    smiley_cnt = sum(1 for nm in resolved_names if nm == "smiley face")
    scary_cnt = sum(1 for nm in resolved_names if nm == "scary face")
    fib_cnt = sum(1 for nm in resolved_names if nm == "fibonacci")
    even_cnt = sum(1 for nm in resolved_names if nm == "even steven")
    odd_cnt = sum(1 for nm in resolved_names if nm == "odd todd")
    scholar_cnt = sum(1 for nm in resolved_names if nm == "scholar")
    shoot_moon_cnt = sum(1 for nm in resolved_names if nm == "shoot the moon")

    first_scoring_seen = False
    first_face_seen = False

    # 1. Scored cards (left-to-right)
    for idx, c in enumerate(played):
        if idx not in scoring_set or _card_debuffed(c):
            continue
        rank = _parse_rank(c)
        if rank == "?":
            continue
        suit = _parse_suit(c)
        enh = _card_enh(c)
        seal = _card_seal(c)
        ed = _card_edition(c)

        triggers = 1
        if "red" in seal:
            triggers += 1
        if not first_scoring_seen:
            triggers += 2 * chad_cnt
            first_scoring_seen = True
        if rank in FACE_RANKS:
            triggers += sock_cnt
        if rank in HACK_RANKS:
            triggers += hack_cnt
        triggers += dusk_cnt

        is_first_face = False
        if rank in FACE_RANKS and not first_face_seen:
            is_first_face = True
            first_face_seen = True

        for _ in range(triggers):
            if "stone" in enh:
                chips += 50.0
            else:
                chips += float(RANK_CHIPS.get(rank, 0))
            if "bonus" in enh:
                chips += 30.0
            elif "mult" in enh:
                mult += 4.0
            elif "glass" in enh:
                mult *= 2.0
            elif "lucky" in enh:
                # Conservative expected contribution (1/5 * 20 = +4 mult)
                mult += 4.0

            if "foil" in ed:
                chips += 50.0
            elif "holo" in ed:
                mult += 10.0
            elif "polychrome" in ed:
                mult *= 1.5

            if rank in FACE_RANKS:
                if scary_cnt:
                    chips += 30.0 * scary_cnt
                if smiley_cnt:
                    mult += 5.0 * smiley_cnt
                if is_first_face and photo_cnt:
                    mult *= 2.0 ** photo_cnt
            if rank in {"K", "Q"} and trib_cnt:
                mult *= 2.0 ** trib_cnt
            if idol_jokers:
                for ij in idol_jokers:
                    ir = str(_get(ij, "target_rank", "rank", default="")).upper()
                    isu = str(_get(ij, "target_suit", "suit", default="")).upper()[:1]
                    if ir == rank and (not isu or isu == suit or "wild" in enh):
                        mult *= 2.0
            if blood_cnt and (suit == "H" or "wild" in enh):
                # With Oops! All 6s, Bloodstone is guaranteed 100%
                p_blood = min(1.0, (2 ** oops_cnt) * 0.5)
                mult *= (1.5 ** (blood_cnt * p_blood))
            if fib_cnt and rank in FIB_RANKS:
                mult += 8.0 * fib_cnt
            if even_cnt and rank in EVEN_RANKS:
                mult += 4.0 * even_cnt
            if odd_cnt and rank in ODD_RANKS:
                chips += 31.0 * odd_cnt
            if scholar_cnt and rank == "A":
                chips += 20.0 * scholar_cnt
                mult += 4.0 * scholar_cnt

    # 2. Held-in-hand cards (left-to-right)
    for c in held:
        if _card_debuffed(c):
            continue
        rank = _parse_rank(c)
        if rank == "?":
            continue
        enh = _card_enh(c)
        seal = _card_seal(c)

        triggers = 1 + mime_cnt + (1 if "red" in seal else 0)
        for _ in range(triggers):
            if rank == "Q" and shoot_moon_cnt:
                mult += 13.0 * shoot_moon_cnt
            if "steel" in enh:
                mult *= 1.5
            if rank == "K" and baron_cnt:
                mult *= 1.5 ** baron_cnt
            if mult >= config.NANEINF_SCORE:
                return config.NANEINF_SCORE

    # 3. Independent Joker effects (left-to-right)
    for (nm, j_ref), raw_j in zip(resolved, jokers):
        ed = _joker_edition(raw_j)
        if "foil" in ed:
            chips += 50.0
        elif "holo" in ed:
            mult += 10.0

        # Live scaling values exposed on joker hover
        live_chips = float(_get(j_ref, "chips", "extra_chips", default=0.0) or 0.0)
        live_mult = float(_get(j_ref, "mult", "extra_mult", default=0.0) or 0.0)
        live_xmult = float(_get(j_ref, "x_mult", "xmult", default=1.0) or 1.0)

        if live_chips > 0:
            chips += live_chips
        if live_mult > 0:
            mult += live_mult

        if nm == "gros michel":
            mult += 15.0
        elif nm == "cavendish":
            mult *= 3.0
        elif nm == "half joker" and len(played) <= 3:
            mult += 20.0
        elif nm == "abstract joker":
            mult += 3.0 * len(jokers)
        elif nm == "mystic summit" and discards_left == 0:
            mult += 15.0
        elif nm == "stuntman":
            chips += 250.0
        elif nm == "bull":
            chips += 2.0 * max(0, dollars)
        elif nm == "bootstraps":
            mult += 2.0 * (max(0, dollars) // 5)
        elif nm == "acrobat" and hands_left == 1:
            mult *= 3.0
        elif nm == "blackboard":
            if all(_parse_suit(c) in {"S", "C"} or "wild" in _card_enh(c) for c in held if _parse_rank(c) != "?"):
                mult *= 3.0

        if live_xmult > 1.0:
            mult *= live_xmult

        if "polychrome" in ed:
            mult *= 1.5

        if mult >= config.NANEINF_SCORE:
            return config.NANEINF_SCORE

    total = chips * mult
    return config.sanitize_best_hand(total)


# ---------------------------------------------------------------------------
# Human-View Algorithmic Teacher
# ---------------------------------------------------------------------------

class HumanViewTeacher:
    """Strictly human-equivalent algorithmic teacher for Red Deck White Stake.

    Uses only `env.get_player_view()` and `env.legal_actions()`.
    """

    def __init__(self, temperature: float = 0.0, rng_seed: int = 0) -> None:
        self.temperature = max(0.0, float(temperature))
        self.rng = random.Random(rng_seed)
        self.reset()

    def reset(self) -> None:
        self.archetype: str = "ECON_BRIDGE"
        self.target_rank: str = "K"
        self.target_suit: str = "H"
        self.ectoplasm_used: int = 0
        self.rerolls_this_shop: int = 0
        self.last_phase: str = ""
        self.last_joker_reorder_sig: str = ""
        self.last_hand_reorder_sig: str = ""
        self.dna_used_this_round: bool = False
        self.last_round_num: int = -1
        self.current_plan_note: str = "Ante1 econ rush to $25; target Red Seal Kings"

    # ------------------------------------------------------------------
    # Public Entry Point
    # ------------------------------------------------------------------

    def act(self, env: HumanViewBalatroEnv) -> Tuple[str, str, str]:
        """Choose `(action_str, mode, plan_note)` strictly from visible state."""
        pv = env.get_player_view()
        legal = env.legal_actions()
        if not legal:
            return "NEXT_ROUND", "FAST", self.current_plan_note

        phase = _norm(_get(pv, "phase", "state", default=""))
        ante = int(_get(pv, "ante", default=1) or 1)
        round_num = int(_get(pv, "round_num", "round", default=1) or 1)

        if round_num != self.last_round_num:
            self.dna_used_this_round = False
            self.last_round_num = round_num
            self.last_joker_reorder_sig = ""
            self.last_hand_reorder_sig = ""
        if phase != self.last_phase:
            if "shop" in phase:
                self.rerolls_this_shop = 0
            self.last_joker_reorder_sig = ""
            self.last_phase = phase

        self._update_archetype_and_target(pv)

        if len(legal) == 1:
            return legal[0], "FAST", self.current_plan_note

        if "blind" in phase and "select" in phase:
            action, mode, note = self._act_blind_select(pv, legal, ante)
        elif "shop" in phase:
            action, mode, note = self._act_shop(pv, legal, ante)
        elif "pack" in phase or "booster" in phase:
            action, mode, note = self._act_pack(pv, legal, ante)
        elif "cash" in phase or "eval" in phase or "round_eval" in phase:
            action = self._pick_matching(legal, ("CASH_OUT", "NEXT_ROUND"))
            mode, note = "FAST", self.current_plan_note
        else:
            action, mode, note = self._act_play_phase(pv, legal, ante)

        # Final safety clamp: ensure action is valid against legal_actions if exact
        action = self._ensure_valid_action(action, legal)
        note = self._clean_plan_note(note)
        self.current_plan_note = note
        return action, mode, note

    # ------------------------------------------------------------------
    # Archetype & Target Suit Tracking (Strictly from player_view())
    # ------------------------------------------------------------------

    def _update_archetype_and_target(self, pv: Any) -> None:
        jokers = _get(pv, "jokers", default=[]) or []
        j_names = {_joker_name(j) for j in jokers}
        cons = _get(pv, "consumables", default=[]) or []
        c_names = {_norm(_get(c, "name", "key", default="")) for c in cons}
        ante = int(_get(pv, "ante", default=1) or 1)

        # Determine best suit for Kings from visible deck histogram / hand
        deck_hist = _get(pv, "deck_histogram", "deck", default={}) or {}
        suit_counts = _get(deck_hist, "suits", default=None)
        if isinstance(suit_counts, dict) and suit_counts:
            best_s = max(
                (("H", int(suit_counts.get("H", suit_counts.get("Hearts", 0)))),
                 ("S", int(suit_counts.get("S", suit_counts.get("Spades", 0)))),
                 ("D", int(suit_counts.get("D", suit_counts.get("Diamonds", 0)))),
                 ("C", int(suit_counts.get("C", suit_counts.get("Clubs", 0))))),
                key=lambda kv: kv[1],
            )[0]
            self.target_suit = best_s

        if "perkeo" in j_names and ("cryptid" in c_names or "baron" in j_names or "mime" in j_names):
            self.archetype = "PERKEO_CRYPTID"
        elif "baron" in j_names or ("mime" in j_names and ante >= 3):
            self.archetype = "BARON_MIME"
        elif ("triboulet" in j_names or "the idol" in j_names or "idol" in j_names) and (
            "sock and buskin" in j_names or "dusk" in j_names
        ):
            self.archetype = "IDOL_SOCK"
        elif ante <= 4 and "baron" not in j_names:
            self.archetype = "ECON_BRIDGE"

    def _is_serpent_mode(self, pv: Any, ante: int) -> bool:
        blind_name = _norm(_get(pv, "blind_name", "blind", default=""))
        if "serpent" not in blind_name:
            return False
        jokers = _get(pv, "jokers", default=[]) or []
        j_names = [_joker_name(j) for j in jokers]
        has_baron = "baron" in j_names
        has_mime = "mime" in j_names
        has_copy = any(nm in COPY_JOKERS for nm in j_names)
        return has_baron and has_mime and has_copy and ante >= 12

    def _count_red_seal_steel_kings(self, pv: Any) -> int:
        deck_hist = _get(pv, "deck_histogram", "deck", default={}) or {}
        direct = _get(deck_hist, "red_seal_steel_kings", default=None)
        if direct is not None:
            return int(direct)
        # Fallback estimate from seals/enhancements/ranks in histogram
        ranks = _get(deck_hist, "ranks", default={}) or {}
        seals = _get(deck_hist, "seals", default={}) or {}
        enhs = _get(deck_hist, "enhancements", default={}) or {}
        k_cnt = int(ranks.get("K", 0))
        red_cnt = int(seals.get("Red", seals.get("red", 0)))
        steel_cnt = int(enhs.get("Steel", enhs.get("steel", 0)))
        return min(k_cnt, red_cnt, steel_cnt)

    # ------------------------------------------------------------------
    # Closed-Form Dynamic Joker Ordering
    # ------------------------------------------------------------------

    def _desired_joker_perm(self, pv: Any, purpose: str) -> Optional[List[int]]:
        """Return 1-indexed permutation if jokers should be reordered, else None."""
        jokers = _get(pv, "jokers", default=[]) or []
        n = len(jokers)
        if n <= 1:
            return None
        names = [_joker_name(j) for j in jokers]
        if any(nm == "unknown" for nm in names):
            return None  # Amber Acorn flipped jokers

        blueprints = [i for i, nm in enumerate(names) if nm == "blueprint"]
        brainstorms = [i for i, nm in enumerate(names) if nm == "brainstorm"]
        copies = blueprints + brainstorms
        others = [i for i in range(n) if i not in copies]

        def build_order(slot1: Optional[int], bp_targets: List[int]) -> List[int]:
            """Place slot1 leftmost (for Brainstorm), Blueprints directly left of targets."""
            placed: List[int] = []
            used = set()
            bp_queue = list(blueprints)

            # Attach blueprints to specific target indices
            bp_for: Dict[int, List[int]] = {}
            for t in bp_targets:
                if bp_queue:
                    bp_for.setdefault(t, []).append(bp_queue.pop(0))

            if slot1 is not None and slot1 not in used:
                # Note: Brainstorm copies slot 0; so slot1 must be at index 0!
                # Any Blueprints copying slot1 go *after* Brainstorm? No, Blueprint copies right,
                # so if Blueprint is at index 0, Brainstorm copies Blueprint which copies slot1!
                # Placing Blueprint(s) for slot1 immediately left of slot1 works for BOTH!
                for bp in bp_for.get(slot1, []):
                    placed.append(bp)
                    used.add(bp)
                placed.append(slot1)
                used.add(slot1)

            for idx in others:
                if idx in used:
                    continue
                for bp in bp_for.get(idx, []):
                    placed.append(bp)
                    used.add(bp)
                placed.append(idx)
                used.add(idx)

            for bp in bp_queue:
                if bp not in used:
                    placed.append(bp)
                    used.add(bp)
            for bs in brainstorms:
                if bs not in used:
                    placed.append(bs)
                    used.add(bs)
            return [i + 1 for i in placed]

        if purpose == "BURGLAR":
            burg = [i for i in others if names[i] == "burglar"]
            if burg and copies:
                perm = build_order(burg[0], [burg[0]] * len(blueprints))
                return perm if perm != list(range(1, n + 1)) else None
            return None

        if purpose == "DNA":
            dna = [i for i in others if names[i] == "dna"]
            if dna and copies:
                perm = build_order(dna[0], [dna[0]] * len(blueprints))
                return perm if perm != list(range(1, n + 1)) else None
            return None

        if purpose == "REBATE":
            reb = [i for i in others if names[i] == "mail-in rebate"]
            if reb and copies:
                perm = build_order(reb[0], [reb[0]] * len(blueprints))
                return perm if perm != list(range(1, n + 1)) else None
            return None

        if purpose == "PERKEO":
            perk = [i for i in others if names[i] == "perkeo"]
            if perk and copies:
                perm = build_order(perk[0], [perk[0]] * len(blueprints))
                return perm if perm != list(range(1, n + 1)) else None
            return None

        if purpose == "SERPENT_SUPPRESS":
            # Park all copies on a non-scoring utility joker so draw-up hands don't clear blind
            non_score = [
                i for i in others
                if names[i] in {"burglar", "mail-in rebate", "dna", "showman", "perkeo", "trading card"}
            ]
            if non_score and copies:
                perm = build_order(non_score[0], [non_score[0]] * len(blueprints))
                return perm if perm != list(range(1, n + 1)) else None
            return None

        # Default: SCORING
        barons = [i for i in others if names[i] == "baron"]
        mimes = [i for i in others if names[i] == "mime"]
        idols = [i for i in others if names[i] in {"the idol", "idol", "triboulet"}]
        retriggers = [i for i in others if names[i] in {"sock and buskin", "hack", "dusk"}]
        photos = [i for i in others if names[i] == "photograph"]
        chads = [i for i in others if names[i] == "hanging chad"]

        C = len(copies)
        if barons and mimes and C > 0:
            # Exact closed form for Red Seal Steel Kings: target_B = (2 + C + 1) // 2
            target_b = (len(barons) + len(mimes) + C + 1) // 2
            need_b_copies = max(0, target_b - len(barons))
            slot1 = barons[0] if need_b_copies >= len(brainstorms) and len(brainstorms) > 0 else (
                mimes[0] if len(brainstorms) > 0 else barons[0]
            )
            rem_b = need_b_copies - (len(brainstorms) if slot1 == barons[0] else 0)
            bp_targets = [barons[0]] * max(0, min(len(blueprints), rem_b))
            bp_targets += [mimes[0]] * (len(blueprints) - len(bp_targets))
            perm = build_order(slot1, bp_targets)
            return perm if perm != list(range(1, n + 1)) else None

        if idols and retriggers and C > 0:
            target_i = (len(idols) + len(retriggers) + C + 1) // 2
            need_i = max(0, target_i - len(idols))
            slot1 = idols[0] if need_i >= len(brainstorms) and len(brainstorms) > 0 else (
                retriggers[0] if len(brainstorms) > 0 else idols[0]
            )
            rem_i = need_i - (len(brainstorms) if slot1 == idols[0] else 0)
            bp_targets = [idols[0]] * max(0, min(len(blueprints), rem_i))
            bp_targets += [retriggers[0]] * (len(blueprints) - len(bp_targets))
            perm = build_order(slot1, bp_targets)
            return perm if perm != list(range(1, n + 1)) else None

        if photos and chads and C > 0:
            target_p = (len(photos) + len(chads) + C + 1) // 2
            need_p = max(0, target_p - len(photos))
            slot1 = photos[0] if need_p >= len(brainstorms) and len(brainstorms) > 0 else (
                chads[0] if len(brainstorms) > 0 else photos[0]
            )
            rem_p = need_p - (len(brainstorms) if slot1 == photos[0] else 0)
            bp_targets = [photos[0]] * max(0, min(len(blueprints), rem_p))
            bp_targets += [chads[0]] * (len(blueprints) - len(bp_targets))
            perm = build_order(slot1, bp_targets)
            return perm if perm != list(range(1, n + 1)) else None

        # General ordering: +Chips -> +Mult -> xMult (copies on strongest xMult)
        def joker_sort_key(idx: int) -> Tuple[int, float]:
            j = jokers[idx]
            nm = names[idx]
            xm = float(_get(j, "x_mult", "xmult", default=1.0) or 1.0)
            is_xm = xm > 1.0 or nm in {
                "baron", "photograph", "triboulet", "the idol", "idol", "cavendish",
                "bloodstone", "blackboard", "acrobat", "card sharp", "campfire",
                "hologram", "constellation", "yorick", "canio",
            }
            if is_xm:
                return (2, xm)
            return (1, float(_get(j, "mult", default=0.0) or 0.0))

        ordered_others = sorted(others, key=joker_sort_key)
        if copies and ordered_others:
            best_target = ordered_others[-1]
            # Put best_target at slot 1 if Brainstorm exists, else leave right of Blueprint
            if brainstorms:
                perm = build_order(best_target, [best_target] * len(blueprints))
            else:
                placed: List[int] = []
                for idx in ordered_others:
                    if idx == best_target:
                        placed.extend(blueprints)
                    placed.append(idx)
                perm = [i + 1 for i in placed]
            return perm if perm != list(range(1, n + 1)) else None

        perm = [i + 1 for i in ordered_others]
        return perm if perm != list(range(1, n + 1)) else None

    def _maybe_reorder_jokers(self, pv: Any, legal: List[str], purpose: str) -> Optional[str]:
        phase = _norm(_get(pv, "phase", "state", default=""))
        jokers = _get(pv, "jokers", default=[]) or []
        if len(jokers) < 2:
            return None
        # env_wrapper.py allows REORDER_JOKERS in SHOP and SELECTING_HAND
        can_reorder = (
            any(a.startswith("REORDER_JOKERS") for a in legal)
            or phase in {"shop", "selecting_hand", "play_hand", "hand"}
        )
        if not can_reorder:
            return None
        perm = self._desired_joker_perm(pv, purpose)
        if not perm:
            return None
        sig = f"{purpose}:{perm}"
        if sig == self.last_joker_reorder_sig:
            return None
        self.last_joker_reorder_sig = sig
        return f"REORDER_JOKERS [{', '.join(str(x) for x in perm)}]"

    # ------------------------------------------------------------------
    # Phase 1: Blind Select
    # ------------------------------------------------------------------

    @staticmethod
    def _boss_ahead_name(pv: Any) -> str:
        ba = _get(pv, "boss_ahead", "boss_blind", "next_boss", default="")
        if isinstance(ba, dict):
            return _norm(ba.get("name", ""))
        return _norm(ba)

    def _act_blind_select(self, pv: Any, legal: List[str], ante: int) -> Tuple[str, str, str]:
        boss_ahead = self._boss_ahead_name(pv)
        cur_blind = _norm(_get(pv, "blind_type", "current_blind_type", default=""))
        skip_tag = _norm(_get(pv, "skip_tag", default=""))
        if not skip_tag:
            blinds = _get(pv, "blinds", default={}) or {}
            if isinstance(blinds, dict) and cur_blind in blinds and isinstance(blinds[cur_blind], dict):
                skip_tag = _norm(blinds[cur_blind].get("tag", ""))
        jokers = _get(pv, "jokers", default=[]) or []
        j_names = {_joker_name(j) for j in jokers}
        dollars = int(_get(pv, "money", "dollars", default=0) or 0)
        vouchers = {_norm(v) for v in (_get(pv, "vouchers", default=[]) or [])}

        # 1. Counter The Plant immediately if we have boss reroll
        face_dependent = bool(
            j_names & {"baron", "photograph", "triboulet", "sock and buskin", "smiley face", "scary face"}
        ) or self.archetype in {"BARON_MIME", "PERKEO_CRYPTID", "IDOL_SOCK"}
        if "plant" in boss_ahead and face_dependent and "REROLL_BOSS" in legal:
            return "REROLL_BOSS", "PLAN", f"A{ante} Counter The Plant via boss reroll"

        # 2. Serpent hunting with Retcon once Route A is online
        if (
            "retcon" in vouchers
            and "serpent" not in boss_ahead
            and ante >= 14
            and {"baron", "mime", "burglar"} <= j_names
            and self._count_red_seal_steel_kings(pv) >= 18
            and dollars >= 20
            and "REROLL_BOSS" in legal
        ):
            return "REROLL_BOSS", "PLAN", f"A{ante} Retcon reroll hunting The Serpent for Baron+Mime+Burglar nuke"

        # 3. Copy Burglar before entering blind
        if "burglar" in j_names:
            reord = self._maybe_reorder_jokers(pv, legal, "BURGLAR")
            if reord:
                return reord, "PLAN", f"A{ante} Copy Burglar before blind start for max hands"

        # 4. Ante 1 Investment Tag skip ($25 jumpstart)
        if ante == 1 and "small" in cur_blind and "investment" in skip_tag and "SKIP_BLIND" in legal:
            return "SKIP_BLIND", "PLAN", "A1 Skip Small Blind for $25 Investment Tag econ jumpstart"

        act = self._pick_matching(legal, ("SELECT_BLIND", "PLAY_BLIND"))
        return act, "FAST", self.current_plan_note

    # ------------------------------------------------------------------
    # Phase 2: Play / Discard
    # ------------------------------------------------------------------

    def _act_play_phase(self, pv: Any, legal: List[str], ante: int) -> Tuple[str, str, str]:
        hand = _get(pv, "hand", "cards", default=[]) or []
        jokers = _get(pv, "jokers", default=[]) or []
        cons = _get(pv, "consumables", default=[]) or []
        hands_left = int(_get(pv, "hands_left", "hands", default=1) or 1)
        discards_left = int(_get(pv, "discards_left", "discards", default=0) or 0)
        dollars = int(_get(pv, "money", "dollars", default=0) or 0)
        score = float(_get(pv, "round_chips", "score", "chips", default=0.0) or 0.0)
        target = float(_get(pv, "blind_target", "target", "blind_chips", default=300.0) or 300.0)
        remaining = max(0.0, target - score)
        boss_name = str(_get(pv, "blind_name", "boss_name", "blind", default=""))
        boss_l = _norm(boss_name)
        hand_levels = _get(pv, "hand_levels", default={}) or {}
        j_names = {_joker_name(j) for j in jokers}
        serpent_mode = self._is_serpent_mode(pv, ante)
        forced_0 = [i for i, c in enumerate(hand) if bool(_get(c, "forced", default=False))]

        # 0. Emergency Luchador sell on The Plant
        if "plant" in boss_l and "luchador" in j_names:
            for idx, j in enumerate(jokers, start=1):
                if _joker_name(j) == "luchador" and f"SELL_JOKER {idx}" in legal:
                    return f"SELL_JOKER {idx}", "PLAN", f"A{ante} Sell Luchador to disable The Plant"

        # 1. Use high-value consumables in hand (Cryptid on Red Seal Steel King, Death, Hanged Man, Chariot, etc.)
        cons_act = self._maybe_use_consumable_in_hand(pv, legal, hand, cons, ante, serpent_mode, hands_left)
        if cons_act:
            return cons_act

        # 2. DNA Hand 1 cloning (non-Psychic, hands_left > 1, not yet used this round)
        if (
            "dna" in j_names
            and not self.dna_used_this_round
            and hands_left > 1
            and "psychic" not in boss_l
            and not serpent_mode
            and hand
        ):
            best_idx = max(
                range(len(hand)),
                key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
            )
            if _card_quality_score(hand[best_idx], self.target_rank, self.target_suit, self.archetype) >= 60.0:
                reord = self._maybe_reorder_jokers(pv, legal, "DNA")
                if reord:
                    return reord, "PLAN", f"A{ante} Copy DNA on Hand 1 to clone Red Seal King"
                self.dna_used_this_round = True
                return f"PLAY [{best_idx + 1}]", "PLAN", f"A{ante} DNA Hand 1 solo play to clone best King"

        # 3. Serpent + Burglar Mega-Turn (Route A)
        if serpent_mode and hand:
            deck_left = int(_get(_get(pv, "deck_histogram", "deck", default={}), "remaining", default=0) or 0)
            if hands_left > 1 and deck_left > 0:
                reord = self._maybe_reorder_jokers(pv, legal, "SERPENT_SUPPRESS")
                if reord:
                    return reord, "PLAN", f"A{ante} Serpent draw-up: park copies off Baron/Mime to avoid early clear"
                # Play single lowest-quality card (net +2 hand size)
                throw_i = min(
                    range(len(hand)),
                    key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
                )
                return f"PLAY [{throw_i + 1}]", "FAST", self.current_plan_note
            else:
                # Final hand or deck empty -> swap all copies to optimal Baron/Mime & fire nuke!
                reord = self._maybe_reorder_jokers(pv, legal, "SCORING")
                if reord:
                    return reord, "PLAN", f"A{ante} Serpent nuke ready ({len(hand)} cards): optimal Baron/Mime split"
                throw_i = min(
                    range(len(hand)),
                    key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
                )
                return f"PLAY [{throw_i + 1}]", "PLAN", f"A{ante} Fire Serpent Baron+Mime mega-hand"

        # 4. Mail-In Rebate & Purple Seal / Digging Discards
        if discards_left > 0 and any(a.startswith("DISCARD") for a in legal) and hand and not forced_0:
            disc_res = self._choose_discard(pv, legal, hand, jokers, remaining, hands_left, ante)
            if disc_res is not None:
                return disc_res

        # 5. Optimal Joker Ordering before Scoring Play
        reord = self._maybe_reorder_jokers(pv, legal, "SCORING")
        if reord:
            return reord, "PLAN", f"A{ante} Optimize joker order for {self.archetype} scoring"

        # 6. Evaluate Legal Play Subsets (strictly visible cards)
        min_cards = 5 if ("psychic" in boss_l and len(hand) >= 5) else 1
        max_cards = min(5, len(hand))
        candidates = self._generate_play_candidates(hand, min_cards, max_cards, forced_0)

        scored_plays: List[Tuple[float, float, List[int]]] = []
        for subset in candidates:
            ordered = self._order_played_cards(subset, hand)
            played_cards = [hand[i] for i in ordered]
            held_cards = [hand[i] for i in range(len(hand)) if i not in subset]
            est = eval_visible_play(
                played_cards, held_cards, jokers, hand_levels, boss_name, hands_left, discards_left, dollars
            )
            # Retention bonus for keeping Gold Kings & Blue Seals on easy Ante 1-11 lethals
            retain_val = sum(
                (15.0 if "gold" in _card_enh(c) else 0.0) + (12.0 if "blue" in _card_seal(c) else 0.0)
                for c in held_cards
            )
            scored_plays.append((est, retain_val, ordered))

        if not scored_plays:
            return legal[0], "FAST", self.current_plan_note

        lethals = [item for item in scored_plays if item[0] >= remaining]
        if lethals:
            if ante >= 12 or self.archetype in {"BARON_MIME", "PERKEO_CRYPTID", "IDOL_SOCK"} and ante >= 9:
                # Push Best Hand score!
                best_play = max(lethals, key=lambda x: x[0])
            else:
                # Ante 1-11: take lethal that preserves Gold/Blue seals (tie-break by higher score)
                best_play = max(lethals, key=lambda x: (x[1], x[0]))
        else:
            if self.temperature > 0.0 and len(scored_plays) > 1:
                best_play = self._softmax_pick(scored_plays, key_fn=lambda x: config.score_to_log10(x[0]))
            else:
                best_play = max(scored_plays, key=lambda x: x[0])

        indices_1 = [i + 1 for i in best_play[2]]
        return f"PLAY [{', '.join(str(i) for i in indices_1)}]", "FAST", self.current_plan_note

    def _choose_discard(
        self,
        pv: Any,
        legal: List[str],
        hand: Sequence[Any],
        jokers: Sequence[Any],
        remaining: float,
        hands_left: int,
        ante: int,
    ) -> Optional[Tuple[str, str, str]]:
        j_names = [_joker_name(j) for j in jokers]
        # A. Mail-In Rebate econ farming
        for j in jokers:
            if _joker_name(j) == "mail-in rebate":
                reb_rank = str(_get(j, "target_rank", "rank", default="")).upper()
                matches = [
                    i for i, c in enumerate(hand)
                    if _parse_rank(c) == reb_rank and "red" not in _card_seal(c) and "steel" not in _card_enh(c)
                ]
                if not matches and ante <= 10:
                    matches = [i for i, c in enumerate(hand) if _parse_rank(c) == reb_rank]
                if matches:
                    reord = self._maybe_reorder_jokers(pv, legal, "REBATE")
                    if reord:
                        return reord, "PLAN", f"A{ante} Copy Mail-In Rebate before discarding {reb_rank}s"
                    pick = matches[:5]
                    return (
                        f"DISCARD [{', '.join(str(i + 1) for i in pick)}]",
                        "FAST",
                        self.current_plan_note,
                    )

        # B. Purple Seal discard (free Tarots)
        purple_idx = [i for i, c in enumerate(hand) if "purple" in _card_seal(c)]
        if purple_idx:
            # Also toss up to (5 - len) junk cards alongside Purple Seals
            junk = sorted(
                [i for i in range(len(hand)) if i not in purple_idx],
                key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
            )
            toss = (purple_idx + [i for i in junk if _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype) < 20.0])[:5]
            return f"DISCARD [{', '.join(str(i + 1) for i in toss)}]", "FAST", self.current_plan_note

        # C. Digging for Kings (Baron+Mime) or Flush/Full House (Ante 1-3)
        if self.archetype in {"BARON_MIME", "PERKEO_CRYPTID"}:
            non_kings = [
                i for i, c in enumerate(hand)
                if _parse_rank(c) != self.target_rank and "blue" not in _card_seal(c)
            ]
            if len(non_kings) >= 2:
                toss = non_kings[:5]
                return f"DISCARD [{', '.join(str(i + 1) for i in toss)}]", "FAST", self.current_plan_note
        elif ante <= 3:
            # Check if we already have a strong 5-card hand (Flush/Full House/Straight)
            suit_cnt = Counter(_parse_suit(c) for c in hand if _parse_suit(c) != "?")
            best_suit, best_suit_n = suit_cnt.most_common(1)[0] if suit_cnt else ("?", 0)
            if 3 <= best_suit_n <= 4:
                off_suit = [i for i, c in enumerate(hand) if _parse_suit(c) != best_suit]
                if off_suit:
                    toss = off_suit[:5]
                    return f"DISCARD [{', '.join(str(i + 1) for i in toss)}]", "FAST", self.current_plan_note

        return None

    def _generate_play_candidates(
        self, hand: Sequence[Any], min_k: int, max_k: int, forced_0: Sequence[int] = ()
    ) -> List[Tuple[int, ...]]:
        n = len(hand)
        if n == 0:
            return []
        forced_set = set(forced_0)
        if n <= 9:
            out: List[Tuple[int, ...]] = []
            for k in range(min_k, min(max_k, n) + 1):
                for comb in itertools.combinations(range(n), k):
                    if forced_set and not forced_set.issubset(comb):
                        continue
                    out.append(comb)
            return out

        # Large hand (10-80+ cards in DNA/Serpent/Cryptid): fast O(n) heuristic shortlist
        ranked = sorted(
            range(n),
            key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
        )
        out = []
        if min_k == 1:
            if forced_0:
                out.append(tuple(forced_0[:max_k]))
            else:
                out.append((ranked[0],))  # lowest-value High Card (keeps all Steel Kings held!)
                out.append((ranked[-1],))
        if max_k >= 5 and n >= 5:
            if forced_0:
                rest_hi = [i for i in reversed(ranked) if i not in forced_set]
                rest_lo = [i for i in ranked if i not in forced_set]
                out.append(tuple((list(forced_0) + rest_hi)[:5]))
                out.append(tuple((list(forced_0) + rest_lo)[:5]))
            else:
                out.append(tuple(ranked[-5:]))  # best 5-card (Flush Five)
                out.append(tuple(ranked[:5]))   # throwaway 5-card (The Psychic w/ Baron+Mime!)
        return out

    def _order_played_cards(self, subset: Sequence[int], hand: Sequence[Any]) -> List[int]:
        """Order played cards left-to-right: best Red Seal Glass/Poly Face first (Chad/Photo), +Mult before xMult."""
        def play_priority(idx: int) -> Tuple[int, float]:
            c = hand[idx]
            rank = _parse_rank(c)
            enh = _card_enh(c)
            seal = _card_seal(c)
            ed = _card_edition(c)
            is_face = rank in FACE_RANKS
            is_xmult = ("glass" in enh) or ("polychrome" in ed)
            is_plus_mult = "mult" in enh or "holo" in ed
            # Slot 0: best Red Seal / Glass / Poly face card for Hanging Chad + Photograph
            if is_face and ("red" in seal or is_xmult):
                return (0, -_card_quality_score(c, self.target_rank, self.target_suit, self.archetype))
            if is_plus_mult and not is_xmult:
                return (1, -RANK_ORDER.get(rank, 0))
            if is_xmult:
                return (3, -RANK_ORDER.get(rank, 0))
            return (2, -RANK_ORDER.get(rank, 0))

        return sorted(subset, key=play_priority)

    # ------------------------------------------------------------------
    # Consumables in Hand
    # ------------------------------------------------------------------

    def _maybe_use_consumable_in_hand(
        self,
        pv: Any,
        legal: List[str],
        hand: Sequence[Any],
        cons: Sequence[Any],
        ante: int,
        serpent_mode: bool,
        hands_left: int,
    ) -> Optional[Tuple[str, str, str]]:
        if not cons or not any(a.startswith("USE_CONS") for a in legal):
            return None
        j_names = {_joker_name(j) for j in (_get(pv, "jokers", default=[]) or [])}

        for idx, c in enumerate(cons, start=1):
            nm = _norm(_get(c, "name", "key", default=""))
            # Hold 1 Cryptid if Perkeo is owned so Perkeo keeps duping it!
            if nm == "cryptid":
                cryptid_cnt = sum(1 for x in cons if _norm(_get(x, "name", "key", default="")) == "cryptid")
                if "perkeo" in j_names and cryptid_cnt <= 1 and not (serpent_mode and hands_left == 1):
                    continue
                if hand:
                    best_i = max(
                        range(len(hand)),
                        key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
                    )
                    if _card_quality_score(hand[best_i], self.target_rank, self.target_suit, self.archetype) >= 60.0:
                        return f"USE_CONS {idx} TARGETS [{best_i + 1}]", "PLAN", f"A{ante} Cryptid clone Red Seal Steel King"
            elif nm == "death" and len(hand) >= 2:
                best_i = max(
                    range(len(hand)),
                    key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
                )
                worst_i = min(
                    (i for i in range(len(hand)) if i != best_i),
                    key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
                )
                if (
                    _card_quality_score(hand[best_i], self.target_rank, self.target_suit, self.archetype)
                    - _card_quality_score(hand[worst_i], self.target_rank, self.target_suit, self.archetype)
                    >= 20.0
                ):
                    return (
                        f"USE_CONS {idx} Death(destroy={worst_i + 1}, copy={best_i + 1})",
                        "PLAN",
                        f"A{ante} Death convert junk card {worst_i + 1} into best King {best_i + 1}",
                    )
            elif nm in {"the hanged man", "hanged man"} and len(hand) >= 2:
                worst = sorted(
                    range(len(hand)),
                    key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype),
                )[:2]
                if all(_card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype) < 25.0 for i in worst):
                    return (
                        f"USE_CONS {idx} TARGETS [{worst[0] + 1}, {worst[1] + 1}]",
                        "FAST",
                        self.current_plan_note,
                    )
            elif nm in {"the chariot", "chariot"} and hand:
                # Steel onto best King without Steel
                cands = [
                    i for i, card in enumerate(hand)
                    if _parse_rank(card) == self.target_rank and "steel" not in _card_enh(card)
                ]
                if cands:
                    best_i = max(cands, key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype))
                    return f"USE_CONS {idx} TARGETS [{best_i + 1}]", "FAST", self.current_plan_note
            elif nm in {"the devil", "devil"} and hand and ante <= 9:
                cands = [
                    i for i, card in enumerate(hand)
                    if _parse_rank(card) == self.target_rank and "steel" not in _card_enh(card) and "gold" not in _card_enh(card)
                ]
                if cands:
                    best_i = max(cands, key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype))
                    return f"USE_CONS {idx} TARGETS [{best_i + 1}]", "FAST", self.current_plan_note
            elif nm == "justice" and hand and self.archetype == "IDOL_SOCK":
                cands = [
                    i for i, card in enumerate(hand)
                    if _parse_rank(card) == self.target_rank and "glass" not in _card_enh(card)
                ]
                if cands:
                    best_i = max(cands, key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype))
                    return f"USE_CONS {idx} TARGETS [{best_i + 1}]", "FAST", self.current_plan_note
            elif nm == "strength" and hand:
                queens = [i for i, card in enumerate(hand) if _parse_rank(card) == "Q"][:2]
                if queens:
                    return (
                        f"USE_CONS {idx} TARGETS [{', '.join(str(i + 1) for i in queens)}]",
                        "FAST",
                        self.current_plan_note,
                    )
            elif nm in {"the hermit", "hermit", "temperance", "pluto", "eris"}:
                if f"USE_CONS {idx}" in legal:
                    return f"USE_CONS {idx}", "FAST", self.current_plan_note
        return None

    # ------------------------------------------------------------------
    # Phase 3: Shop
    # ------------------------------------------------------------------

    def _joker_buy_value(self, item: Any, pv: Any, ante: int) -> float:
        nm = _norm(_get(item, "name", "key", default=""))
        ed = _norm(_get(item, "edition", default=""))
        jokers = _get(pv, "jokers", default=[]) or []
        j_names = [_joker_name(j) for j in jokers]
        vouchers = {_norm(v) for v in (_get(pv, "vouchers", default=[]) or [])}
        boss_ahead = self._boss_ahead_name(pv)

        # Exploit guard: never buy a second Chicot (multi-Chicot Manacle bug)
        if nm == "chicot" and "chicot" in j_names:
            return -100.0

        val = 0.0
        if nm in S_PLUS_JOKERS:
            val = 120.0
            if nm == "showman" and ante < 5:
                val = 45.0
        elif nm == "baron":
            val = 115.0
        elif nm == "mime":
            val = 110.0
        elif nm == "dna":
            val = 102.0 if ante >= 3 else 70.0
        elif nm == "burglar":
            val = 104.0 if ("baron" in j_names and "mime" in j_names and ("retcon" in vouchers or ante >= 9)) else 30.0
        elif nm in {"the idol", "idol"}:
            val = 96.0 if ante >= 6 else 40.0
        elif nm == "sock and buskin":
            val = 92.0 if (self.archetype == "IDOL_SOCK" or "triboulet" in j_names or "photograph" in j_names) else 48.0
        elif nm == "luchador" and "plant" in boss_ahead and "director's cut" not in vouchers and "retcon" not in vouchers:
            val = 130.0  # life-saver
        elif nm in A_ECON_JOKERS:
            val = 88.0 if nm == "mail-in rebate" else 76.0
            if ante >= 12 and nm != "mail-in rebate":
                val = 30.0
        elif nm in B_BRIDGE_JOKERS:
            if nm in {"hanging chad", "photograph"}:
                val = 84.0 if ante <= 9 else 35.0
            else:
                val = 66.0 if ante <= 4 else 25.0

        if "negative" in ed:
            val += 35.0
        elif "polychrome" in ed:
            val += 14.0
        elif "holo" in ed or "foil" in ed:
            val += 6.0

        return val

    def _econ_floor(self, pv: Any, ante: int) -> int:
        vouchers = {_norm(v) for v in (_get(pv, "vouchers", default=[]) or [])}
        cap = 100 if "money tree" in vouchers else (50 if "seed money" in vouchers else 25)
        if ante <= 2:
            return 25
        if ante <= 7:
            return cap
        return min(cap, 25)

    def _act_shop(self, pv: Any, legal: List[str], ante: int) -> Tuple[str, str, str]:
        dollars = int(_get(pv, "dollars", "money", default=0) or 0)
        jokers = _get(pv, "jokers", default=[]) or []
        joker_limit = int(_get(pv, "joker_slots", "joker_limit", default=5) or 5)
        j_names = {_joker_name(j) for j in jokers}
        shop_cards = _get(pv, "shop_cards", "shop_items", default=[]) or []
        shop_vouchers = _get(pv, "shop_vouchers", "vouchers_shop", default=[]) or []
        shop_packs = _get(pv, "shop_packs", "packs", default=[]) or []
        reroll_cost = int(_get(pv, "reroll_cost", default=5) or 5)
        floor = self._econ_floor(pv, ante)

        # 0. Use Hermit/Temperance/Pluto/Eris in consumables immediately
        cons = _get(pv, "consumables", default=[]) or []
        for idx, c in enumerate(cons, start=1):
            nm = _norm(_get(c, "name", "key", default=""))
            if nm in {"the hermit", "hermit", "temperance", "pluto", "eris"} and f"USE_CONS {idx}" in legal:
                return f"USE_CONS {idx}", "FAST", self.current_plan_note

        # 1. Sell Invisible Joker once ready (2/2) after clearing junk if needed
        for idx, j in enumerate(jokers, start=1):
            if _joker_name(j) == "invisible joker":
                rounds_held = int(_get(j, "rounds", "progress", "extra", default=0) or 0)
                if rounds_held >= 2 and f"SELL_JOKER {idx}" in legal:
                    return f"SELL_JOKER {idx}", "PLAN", f"A{ante} Trigger Invisible Joker to duplicate core joker"

        # 2. Buy S-tier Vouchers
        best_v = None
        for idx, v in enumerate(shop_vouchers, start=1):
            v_act = f"BUY_VOUCHER {idx}"
            if v_act not in legal:
                continue
            v_nm = _norm(_get(v, "name", "key", default=""))
            cost = int(_get(v, "cost", "price", default=10) or 10)
            prio = VOUCHER_PRIORITY.get(v_nm, 20.0)
            if v_nm == "observatory" and "perkeo" in j_names:
                prio = 115.0
            if prio >= 80.0 and (dollars - cost >= floor or prio >= 95.0):
                if best_v is None or prio > best_v[0]:
                    best_v = (prio, v_act, v_nm)
        if best_v is not None:
            return best_v[1], "PLAN", f"A{ante} Buy high-priority voucher {best_v[2]}"

        # 3. Evaluate Shop Cards (Jokers, Planets, Tarots)
        best_card = None
        for idx, item in enumerate(shop_cards, start=1):
            buy_act = f"BUY_SHOP {idx}"
            if buy_act not in legal:
                continue
            kind = _norm(_get(item, "kind", "card_type", "type", default="joker"))
            nm = _norm(_get(item, "name", "key", default=""))
            cost = int(_get(item, "cost", "price", default=5) or 5)
            ed = _norm(_get(item, "edition", default=""))

            if "joker" in kind:
                val = self._joker_buy_value(item, pv, ante)
                if val < 60.0:
                    continue
                if dollars - cost < floor and val < 95.0 and not (ante <= 2 and len(jokers) == 0 and val >= 65.0):
                    continue
                # If joker slots full and not Negative, check if we can sell a strictly weaker joker
                if len(jokers) >= joker_limit and "negative" not in ed:
                    weak_idx, weak_val = self._weakest_joker(jokers, pv, ante)
                    if weak_idx is not None and val >= weak_val + 20.0:
                        sell_act = f"SELL_JOKER {weak_idx}"
                        if sell_act in legal:
                            return sell_act, "PLAN", f"A{ante} Sell weaker joker slot {weak_idx} to buy {nm}"
                    continue
                if best_card is None or val > best_card[0]:
                    best_card = (val, buy_act, nm)
            elif nm in {"pluto", "eris", "death", "the hanged man", "hanged man", "the hermit", "hermit", "temperance", "the fool", "fool"}:
                prio = 85.0 if nm in {"death", "the hermit", "hermit", "temperance"} else 72.0
                if dollars - cost >= floor or nm in {"the hermit", "hermit", "temperance"}:
                    if best_card is None or prio > best_card[0]:
                        best_card = (prio, buy_act, nm)

        if best_card is not None:
            return best_card[1], "PLAN", f"A{ante} Buy {best_card[2]} ({self.archetype})"

        # 4. Buy Spectral / Arcana / Celestial Packs
        best_pack = None
        for idx, p in enumerate(shop_packs, start=1):
            p_act = f"BUY_PACK {idx}"
            if p_act not in legal:
                continue
            p_nm = _norm(_get(p, "name", "kind", "type", default=""))
            cost = int(_get(p, "cost", "price", default=4) or 4)
            prio = 0.0
            if "spectral" in p_nm:
                prio = 96.0
            elif "arcana" in p_nm:
                prio = 84.0
            elif "celestial" in p_nm:
                prio = 65.0
            elif "buffoon" in p_nm and ante <= 3 and len(jokers) < 3:
                prio = 70.0
            if prio >= 65.0 and (dollars - cost >= floor or ("spectral" in p_nm and ante >= 2)):
                if best_pack is None or prio > best_pack[0]:
                    best_pack = (prio, p_act, p_nm)
        if best_pack is not None:
            return best_pack[1], "PLAN", f"A{ante} Open {best_pack[2]} for deck-fixing/seals"

        # 5. Aggressive Rerolls when above econ floor
        max_rerolls = 2 if ante <= 3 else (6 if ante <= 7 else 14)
        if (
            "REROLL_SHOP" in legal
            and self.rerolls_this_shop < max_rerolls
            and dollars - reroll_cost >= floor
            and reroll_cost <= 20
        ):
            self.rerolls_this_shop += 1
            return "REROLL_SHOP", "FAST", self.current_plan_note

        # 6. Before leaving shop: copy Perkeo (for extra Negative copies on exit) OR Burglar (for next blind entry)
        if "perkeo" in j_names:
            reord = self._maybe_reorder_jokers(pv, legal, "PERKEO")
            if reord:
                return reord, "PLAN", f"A{ante} Copy Perkeo before exiting shop for extra Negative Cryptids"
        elif "burglar" in j_names:
            reord = self._maybe_reorder_jokers(pv, legal, "BURGLAR")
            if reord:
                return reord, "PLAN", f"A{ante} Copy Burglar before leaving shop for max hands on next blind"

        leave = self._pick_matching(legal, ("NEXT_ROUND", "LEAVE_SHOP"))
        return leave, "FAST", self.current_plan_note

    def _weakest_joker(self, jokers: Sequence[Any], pv: Any, ante: int) -> Tuple[Optional[int], float]:
        best_idx: Optional[int] = None
        best_val = 1e9
        for idx, j in enumerate(jokers, start=1):
            if "negative" in _joker_edition(j):
                continue
            v = self._joker_buy_value(j, pv, ante)
            if v < best_val:
                best_val = v
                best_idx = idx
        return best_idx, best_val

    # ------------------------------------------------------------------
    # Phase 4: Booster Pack
    # ------------------------------------------------------------------

    def _act_pack(self, pv: Any, legal: List[str], ante: int) -> Tuple[str, str, str]:
        pack_cards = _get(pv, "pack_cards", "pack_options", default=[]) or []
        hand = _get(pv, "hand", "cards", default=[]) or []
        j_names = {_joker_name(j) for j in (_get(pv, "jokers", default=[]) or [])}

        scored: List[Tuple[float, str, str]] = []
        for idx, item in enumerate(pack_cards, start=1):
            nm = _norm(_get(item, "name", "key", default=""))
            kind = _norm(_get(item, "kind", "card_type", "type", default=""))

            if "joker" in kind:
                prio = self._joker_buy_value(item, pv, ante)
                act = f"PICK_PACK {idx}"
                scored.append((prio, act, nm))
                continue

            prio = SPECTRAL_PRIORITY.get(nm, TAROT_PRIORITY.get(nm, 0.0))
            if nm == "cryptid" and "perkeo" in j_names:
                prio = 115.0
            if nm == "ectoplasm" and self.ectoplasm_used >= 2:
                prio = -20.0
            if nm == "pluto":
                prio = 85.0 if self.archetype in {"BARON_MIME", "PERKEO_CRYPTID"} else 55.0
            elif nm == "eris":
                prio = 85.0 if self.archetype == "IDOL_SOCK" else 40.0

            act = self._build_pack_action(idx, nm, hand)
            scored.append((prio, act, nm))

        if scored:
            if self.temperature > 0.0 and len(scored) > 1:
                best = self._softmax_pick(scored, key_fn=lambda x: x[0] / 25.0)
            else:
                best = max(scored, key=lambda x: x[0])
            if best[0] > 0.0:
                if best[2] == "ectoplasm":
                    self.ectoplasm_used += 1
                return best[1], "PLAN", f"A{ante} Pack pick: {best[2]}"

        skip = self._pick_matching(legal, ("SKIP_PACK", "PICK_PACK 1"))
        return skip, "FAST", self.current_plan_note

    def _build_pack_action(self, idx: int, nm: str, hand: Sequence[Any]) -> str:
        if not hand:
            return f"PICK_PACK {idx}"
        if nm == "death" and len(hand) >= 2:
            best_i = max(range(len(hand)), key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype))
            worst_i = min((i for i in range(len(hand)) if i != best_i), key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype))
            return f"PICK_PACK {idx} Death(destroy={worst_i + 1}, copy={best_i + 1})"
        if nm in {"the hanged man", "hanged man"} and len(hand) >= 2:
            worst = sorted(range(len(hand)), key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype))[:2]
            return f"PICK_PACK {idx} TARGETS [{worst[0] + 1}, {worst[1] + 1}]"
        if nm in {"deja vu", "aura", "trance", "medium", "talisman", "cryptid", "the chariot", "chariot", "the devil", "devil", "justice"}:
            # Target best King (or best card)
            cands = [i for i, c in enumerate(hand) if _parse_rank(c) == self.target_rank] or list(range(len(hand)))
            best_i = max(cands, key=lambda i: _card_quality_score(hand[i], self.target_rank, self.target_suit, self.archetype))
            return f"PICK_PACK {idx} TARGETS [{best_i + 1}]"
        if nm == "strength":
            queens = [i for i, c in enumerate(hand) if _parse_rank(c) == "Q"][:2]
            if not queens:
                queens = [i for i, c in enumerate(hand) if _parse_rank(c) == "J"][:2]
            if queens:
                return f"PICK_PACK {idx} TARGETS [{', '.join(str(i + 1) for i in queens)}]"
        return f"PICK_PACK {idx}"

    # ------------------------------------------------------------------
    # Helpers & Safety Clamping
    # ------------------------------------------------------------------

    def _softmax_pick(self, items: Sequence[Any], key_fn) -> Any:
        scores = [float(key_fn(x)) for x in items]
        mx = max(scores)
        t = max(1e-3, self.temperature)
        weights = [math.exp(max(-30.0, (s - mx) / t)) for s in scores]
        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        for item, w in zip(items, weights):
            acc += w
            if r <= acc:
                return item
        return items[-1]

    @staticmethod
    def _pick_matching(legal: List[str], prefixes: Tuple[str, ...]) -> str:
        for pref in prefixes:
            for act in legal:
                if act == pref or act.startswith(pref):
                    return act
        return legal[0]

    @staticmethod
    def _ensure_valid_action(action: str, legal: List[str]) -> str:
        if action in legal:
            return action
        # Allow atomic parameterized actions (REORDER_JOKERS/REORDER_HAND aren't enumerated in legal_actions)
        head = action.split(" ", 1)[0]
        if head in {"REORDER_JOKERS", "REORDER_HAND"}:
            return action
        if head in {"PLAY", "DISCARD", "USE_CONS", "PICK_PACK"}:
            if any(a.startswith(head) for a in legal):
                return action
        return legal[0]

    @staticmethod
    def _clean_plan_note(note: str) -> str:
        clean = re.sub(r"[\r\n]+", " ", str(note)).strip()
        return clean[:140]


# ---------------------------------------------------------------------------
# Parallel 12-vCPU SFT Dataset Mining (Zero Pre-Clock Execution)
# ---------------------------------------------------------------------------

@dataclass
class EpisodeRecord:
    seed: str
    best_hand: float
    log10_score: float
    max_ante: int
    steps: List[Dict[str, Any]] = field(default_factory=list)


def _run_teacher_episode(seed_str: str, temperature: float, rng_seed: int) -> EpisodeRecord:
    """Run one complete human-view episode on Jackdaw and collect chat-format turns."""
    env = HumanViewBalatroEnv(seed=seed_str, allow_training_snapshots=False)
    teacher = HumanViewTeacher(temperature=temperature, rng_seed=rng_seed)

    steps: List[Dict[str, Any]] = []
    best_hand = 0.0
    max_ante = 1
    plan_note = ""

    for _ in range(config.MAX_STEPS_PER_EPISODE):
        obs = env.format_observation(plan_note=plan_note)
        action, mode, new_note = teacher.act(env)
        if mode == "PLAN":
            assistant_text = f"PLAN: {new_note}\nACT: {action}"
        else:
            assistant_text = f"ACT: {action}"

        res = env.step_text(action)
        best_hand = max(best_hand, config.sanitize_best_hand(res.best_hand))
        max_ante = max(max_ante, int(res.ante))

        steps.append({
            "ante": int(res.ante),
            "phase": str(res.phase),
            "mode": mode,
            "user": obs,
            "assistant": assistant_text,
        })
        plan_note = new_note

        if res.done:
            break

    return EpisodeRecord(
        seed=seed_str,
        best_hand=best_hand,
        log10_score=config.score_to_log10(best_hand),
        max_ante=max_ante,
        steps=steps,
    )


def _worker_run_task(task: Tuple[int, str, int]) -> EpisodeRecord:
    """Worker entrypoint: supports greedy, perturbed, and K=4 within-seed relative filtering."""
    seed_int, kind, k_trials = task
    seed_str = f"SEED_{seed_int}"
    if kind == "greedy":
        return _run_teacher_episode(seed_str, temperature=0.0, rng_seed=seed_int)
    if kind == "perturbed":
        return _run_teacher_episode(seed_str, temperature=0.25, rng_seed=seed_int * 31 + 7)
    # Within-seed K=4 relative filtering (eliminates survivorship bias)
    best_ep: Optional[EpisodeRecord] = None
    for trial in range(k_trials):
        temp = 0.0 if trial == 0 else 0.25
        ep = _run_teacher_episode(seed_str, temperature=temp, rng_seed=seed_int * 101 + trial)
        if best_ep is None or ep.log10_score > best_ep.log10_score:
            best_ep = ep
    assert best_ep is not None
    return best_ep


def _to_chat_example(step: Dict[str, Any], ep: EpisodeRecord) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": step["user"]},
            {"role": "assistant", "content": step["assistant"]},
        ],
        "meta": {
            "seed": ep.seed,
            "ante": step["ante"],
            "phase": step["phase"],
            "mode": step["mode"],
            "best_hand": ep.best_hand,
            "log10_score": round(ep.log10_score, 3),
        },
    }


def mine_sft_dataset(
    num_seeds: int = 12_000,
    num_workers: int = 10,
    out_dir: str | Path = config.SHARDS_DIR,
    seed_start: int = config.SEED_RANGES["teacher_train"][0],
    max_seconds: float = 1400.0,
    target_examples: int = 350_000,
) -> Dict[str, Any]:
    """Generate stratified, de-biased SFT datasets (`sft_epoch1.jsonl`, `sft_epoch2.jsonl`) on CPU.

    - 70% greedy / 30% perturbed (`T=0.25`), with 15% of seeds using K=4 within-seed relative filtering.
    - Stratifies output turns: 35% e5-e12 / 45% e12-e40 / 20% e40-e308 (upweighting Ante 6+ on monsters).
    """
    t0 = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[int, str, int]] = []
    for i in range(num_seeds):
        s = seed_start + i
        r = i % 20
        if r < 3:  # 15%: within-seed K=4 relative filtering
            tasks.append((s, "relative_k4", 4))
        elif r < 9:  # 30%: perturbed exploration
            tasks.append((s, "perturbed", 1))
        else:  # 55%: greedy
            tasks.append((s, "greedy", 1))

    # Stratified buckets by log10(Best Hand)
    bucket_mid: List[Dict[str, Any]] = []   # e5 - e12
    bucket_high: List[Dict[str, Any]] = []  # e12 - e40
    bucket_tail: List[Dict[str, Any]] = []  # e40 - e308 (naneinf)
    bucket_low: List[Dict[str, Any]] = []   # fallback (< e5)

    all_scores: List[float] = []
    naneinf_ct = 0
    episodes_done = 0

    with mp.Pool(processes=max(1, num_workers)) as pool:
        for ep in pool.imap_unordered(_worker_run_task, tasks, chunksize=8):
            episodes_done += 1
            all_scores.append(ep.best_hand)
            if ep.best_hand >= config.NANEINF_SCORE:
                naneinf_ct += 1

            L = ep.log10_score
            for st in ep.steps:
                # For monster e40-e308 runs, upweight Ante 6+ turns to prevent Ante 1 lottery bias
                if L >= 40.0 and st["ante"] < 6 and st["mode"] == "FAST":
                    continue
                ex = _to_chat_example(st, ep)
                if L >= 40.0:
                    bucket_tail.append(ex)
                elif L >= 12.0:
                    bucket_high.append(ex)
                elif L >= 5.0:
                    bucket_mid.append(ex)
                elif len(bucket_low) < 25_000:
                    bucket_low.append(ex)

            if (time.time() - t0) >= max_seconds:
                pool.terminate()
                break

    rng = random.Random(42)
    for b in (bucket_mid, bucket_high, bucket_tail, bucket_low):
        rng.shuffle(b)

    # Target stratification: 35% e5-e12, 45% e12-e40, 20% e40-e308
    n_mid = int(target_examples * 0.35)
    n_high = int(target_examples * 0.45)
    n_tail = int(target_examples * 0.20)

    def sample_with_cap(bucket: List[Dict[str, Any]], quota: int, max_upsample: int = 4) -> List[Dict[str, Any]]:
        if not bucket:
            return []
        if len(bucket) >= quota:
            return bucket[:quota]
        # Bounded upsampling (<= max_upsample x) for ultra-rare e40-e308 tail turns
        reps = min(max_upsample, math.ceil(quota / len(bucket)))
        out = (bucket * reps)[:quota]
        return out

    epoch1_rows = (
        sample_with_cap(bucket_mid, n_mid, max_upsample=2)
        + sample_with_cap(bucket_high, n_high, max_upsample=3)
        + sample_with_cap(bucket_tail, n_tail, max_upsample=4)
    )
    if len(epoch1_rows) < int(target_examples * 0.25) and bucket_low:
        epoch1_rows.extend(bucket_low[: max(0, target_examples - len(epoch1_rows))])
    rng.shuffle(epoch1_rows)

    # Epoch 2: upweight Ante 4+ pivots, PLAN turns, joker swaps, boss prep, and e40-e308 endgames
    epoch2_rows = [
        ex for ex in epoch1_rows
        if ex["meta"]["ante"] >= 4 or ex["meta"]["mode"] == "PLAN" or ex["meta"]["log10_score"] >= 12.0
    ]
    epoch2_rows.extend(sample_with_cap(bucket_tail, n_tail, max_upsample=4))
    rng.shuffle(epoch2_rows)

    e1_path = out_path / "sft_epoch1.jsonl"
    e2_path = out_path / "sft_epoch2.jsonl"
    with e1_path.open("w", encoding="utf-8") as f:
        for row in epoch1_rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    with e2_path.open("w", encoding="utf-8") as f:
        for row in epoch2_rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    elapsed = time.time() - t0
    stats = {
        "episodes_done": episodes_done,
        "elapsed_sec": round(elapsed, 2),
        "arith_mean_best_hand": config.compute_arithmetic_mean(all_scores),
        "naneinf_count": naneinf_ct,
        "max_log10": max((config.score_to_log10(s) for s in all_scores), default=0.0),
        "raw_bucket_counts": {
            "lt_e5": len(bucket_low),
            "e5_e12": len(bucket_mid),
            "e12_e40": len(bucket_high),
            "e40_e308": len(bucket_tail),
        },
        "sft_epoch1_rows": len(epoch1_rows),
        "sft_epoch2_rows": len(epoch2_rows),
        "sft_epoch1_path": str(e1_path),
        "sft_epoch2_path": str(e2_path),
    }
    (out_path / "mine_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mine de-biased Balatro SFT dataset on CPU.")
    p.add_argument("--num-seeds", type=int, default=12_000)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--out-dir", type=str, default=str(config.SHARDS_DIR))
    p.add_argument("--seed-start", type=int, default=config.SEED_RANGES["teacher_train"][0])
    p.add_argument("--max-seconds", type=float, default=1400.0)
    p.add_argument("--target-examples", type=int, default=350_000)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = mine_sft_dataset(
        num_seeds=args.num_seeds,
        num_workers=args.num_workers,
        out_dir=args.out_dir,
        seed_start=args.seed_start,
        max_seconds=args.max_seconds,
        target_examples=args.target_examples,
    )
    print(json.dumps(summary, indent=2))
