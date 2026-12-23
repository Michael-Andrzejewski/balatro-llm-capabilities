"""Human-View High-Score Balatro Expert Teacher (DrSpectred / Balatro University Meta).

Strictly for generating overseer-verified, exploit-free high-score training
trajectories for `Qwen/Qwen3.5-2B` (NEVER used at evaluation time!).

Compliance guarantees:
  1. The policy (`DrSpectredTeacher.act`) consumes EXCLUSIVELY the redacted
     `player_view` dict from `game.player_view(episode_key)` plus `legal_actions`
     (`Legality.VANILLA`). It NEVER touches `Game`, `preview_play`, `bot_view`,
     `to_dict`, `clone`, deck order, RNG state, or face-down cards/jokers.
  2. Zero exploits: never duplicates `j_chicot` (and sells any accidental 2nd
     Chicot before a Boss Blind), zero Crimson Bean reloads, zero save-scumming,
     zero mid-animation tricks.
  3. Implements our Red Deck White Stake + Multi-Stake (White -> Gold) unified
     "One Econ Engine -> Four Escalating High-Score Payoffs" architecture:
       - Phase 1 (Antes 1-8): Lean 1-2 slot survival + 3-4 slot Econ Explosion
         ($300-$5,000+ via Mail-In Rebate, Golden Ticket, Gold Cards + Mime,
         Trading Card, Reserved Parking, Cloud 9, Rocket, To the Moon, Egg/Gift
         Card -> $50 Temperance, Hermit, Purple Seals, Blue Seals, Diet Cola).
       - Mandatory High-Score Vouchers & Trap Avoidance (no Planet Merchant,
         no early Hone/Glow Up before Ectoplasm, no Wheel of Fortune on clean
         core Jokers).
       - Exact `swap_hand`/`reorder_hand` for Death (left-into-right) and
         Photochad/Glass play ordering, plus 5-phase `swap_joker`/`reorder_jokers`
         (Perkeo on shop exit -> Burglar on blind entry -> DNA on Hand 1 ->
         Mail-In Rebate on discards -> Golden Ticket/Sock money hands -> exact
         optimal scoring split, plus Serpent 0-score dig suppression).
       - Tier A (e8-e25): Photochad + Copiers + Sock/Dusk + Glass, Bloodstone +
         Oops! All 6s, Ancient Joker + Retriggers, Mime + Steel.
       - Tier S- (e20-e64): Triboulet / The Idol + Sock/Dusk + Copiers + Glass
         Red Seal Flush Five; Baron + Mime + DNA.
       - Tier S / S+ (e82-e308 naneinf): Baron + Mime + Copiers + Burglar +
         Retcon -> The Serpent (+ Skip-to-Serpent ladder), AND Perkeo +
         Sixth Sense Spectral Pool Blocking -> Cryptid -> 1e308 naneinf!
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import random
import statistics
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act

from src.human_balatro_env import (
    DECIMAL_PREC,
    NANEINF_CAP,
    NANEINF_FLOAT,
    HumanBalatroEnv,
    format_decimal_exact,
    sanitize_hand_score_decimal,
)

# ---------------------------------------------------------------------------
# Static Vanilla Balatro 1.0.1o Knowledge Tables (100% Public Game Rules)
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

RANK_CHIPS: dict[str, float] = {
    "2": 2.0,
    "3": 3.0,
    "4": 4.0,
    "5": 5.0,
    "6": 6.0,
    "7": 7.0,
    "8": 8.0,
    "9": 9.0,
    "10": 10.0,
    "Jack": 10.0,
    "Queen": 10.0,
    "King": 10.0,
    "Ace": 11.0,
}

FACE_RANKS = frozenset({"Jack", "Queen", "King"})
HACK_RANKS = frozenset({"2", "3", "4", "5"})
FIB_RANKS = frozenset({"Ace", "2", "3", "5", "8"})
EVEN_RANKS = frozenset({"2", "4", "6", "8", "10"})
ODD_RANKS = frozenset({"Ace", "3", "5", "7", "9"})

SUIT_TAROT_MAP: dict[str, str] = {
    "Hearts": "c_sun",
    "Spades": "c_world",
    "Diamonds": "c_star",
    "Clubs": "c_moon",
}

PLANET_HAND_MAP: dict[str, str] = {
    "c_pluto": "High Card",
    "c_mercury": "Pair",
    "c_uranus": "Two Pair",
    "c_venus": "Three of a Kind",
    "c_saturn": "Straight",
    "c_jupiter": "Flush",
    "c_earth": "Full House",
    "c_mars": "Four of a Kind",
    "c_neptune": "Straight Flush",
    "c_planet_x": "Five of a Kind",
    "c_ceres": "Flush House",
    "c_eris": "Flush Five",
}
HAND_TO_PLANET: dict[str, str] = {v: k for k, v in PLANET_HAND_MAP.items()}

BASE_HAND_SCORES: dict[str, tuple[float, float]] = {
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

# Uncommon jokers (for Baseball Card x1.5 accurate calculation)
UNCOMMON_JOKERS: frozenset[str] = frozenset(
    {
        "j_acrobat", "j_arrowhead", "j_astronomer", "j_blackboard", "j_bloodstone",
        "j_bootstraps", "j_bull", "j_burglar", "j_card_sharp", "j_cartomancer",
        "j_castle", "j_ceremonial", "j_certificate", "j_cloud_9", "j_constellation",
        "j_diet_cola", "j_dusk", "j_erosion", "j_fibonacci", "j_flash",
        "j_flower_pot", "j_four_fingers", "j_gift", "j_glass", "j_hack",
        "j_hiker", "j_hologram", "j_idol", "j_loyalty_card", "j_luchador",
        "j_lucky_cat", "j_madness", "j_marble", "j_matador", "j_merry_andy",
        "j_midas_mask", "j_mime", "j_mr_bones", "j_onyx_agate", "j_oops",
        "j_pareidolia", "j_ramen", "j_ring_master", "j_rocket", "j_rough_gem",
        "j_satellite", "j_seance", "j_seeing_double", "j_selzer", "j_shortcut",
        "j_sixth_sense", "j_smeared", "j_sock_and_buskin", "j_space", "j_steel_joker",
        "j_stencil", "j_stone", "j_throwback", "j_to_the_moon", "j_trading",
        "j_troubadour", "j_trousers", "j_turtle_bean", "j_vampire",
    }
)

COPY_JOKERS = frozenset({"j_blueprint", "j_brainstorm"})

# Jokers Blueprint/Brainstorm CANNOT copy in vanilla Balatro 1.0.1o
INCOMPATIBLE_COPY_JOKERS = frozenset(
    {
        "j_chicot", "j_mr_bones", "j_invisible", "j_diet_cola", "j_luchador",
        "j_oops", "j_four_fingers", "j_shortcut", "j_smeared", "j_pareidolia",
        "j_splash", "j_credit_card", "j_chaos", "j_ring_master", "j_juggler",
        "j_drunkard", "j_troubadour", "j_merry_andy", "j_turtle_bean",
        "j_astronomer", "j_egg", "j_gift", "j_golden", "j_cloud_9", "j_rocket",
        "j_to_the_moon", "j_delayed_grat", "j_satellite", "j_trading",
        "j_sixth_sense", "j_seance", "j_midas_mask", "j_matador", "j_showman",
    }
)

# Clean permanent core Jokers that must stay edition-free before Ectoplasm
ECTO_PROTECTED_JOKERS = frozenset(
    {
        "j_blueprint", "j_brainstorm", "j_baron", "j_mime", "j_perkeo",
        "j_triboulet", "j_idol", "j_sock_and_buskin", "j_dna", "j_burglar",
        "j_photograph", "j_hanging_chad", "j_dusk", "j_bloodstone", "j_oops",
        "j_ancient",
    }
)

# Jokers acceptable to buy Eternal on Black/Gold Stake (real Ante-8 carries & permanent engines!)
ETERNAL_OK_JOKERS = frozenset(
    {
        "j_blueprint", "j_brainstorm", "j_baron", "j_mime", "j_perkeo",
        "j_triboulet", "j_idol", "j_sock_and_buskin", "j_photograph",
        "j_hanging_chad", "j_dusk", "j_bloodstone", "j_oops", "j_ancient",
        "j_hologram", "j_constellation", "j_cavendish", "j_card_sharp",
        "j_blackboard", "j_drivers_license", "j_baseball", "j_yorick",
        "j_caino", "j_lucky_cat", "j_steel_joker", "j_glass", "j_supernova",
        "j_green_joker", "j_ride_the_bus", "j_trousers", "j_stuntman",
        "j_mail", "j_ticket", "j_rocket", "j_trading",
        "j_acrobat", "j_duo", "j_smiley", "j_scary_face", "j_blue_joker",
        "j_banner", "j_abstract", "j_bull", "j_flash", "j_fortune_teller",
        "j_swashbuckler", "j_mystic_summit", "j_half", "j_fibonacci",
        "j_scholar", "j_arrowhead", "j_onyx_agate", "j_golden", "j_cloud_9",
        "j_to_the_moon", "j_reserved_parking", "j_burnt", "j_cartomancer",
        "j_wee", "j_square", "j_castle", "j_bootstraps", "j_erosion", "j_chicot",
    }
)

# Consumables requiring 0 / 1 / 1-2 / 2 / 1-3 hand targets
ZERO_TARGET_CONS = frozenset(
    {
        "c_fool", "c_high_priestess", "c_emperor", "c_hermit",
        "c_wheel_of_fortune", "c_temperance", "c_judgement",
        "c_familiar", "c_grim", "c_incantation", "c_wraith", "c_sigil",
        "c_ouija", "c_ectoplasm", "c_immolate", "c_ankh", "c_hex",
        "c_soul", "c_black_hole",
    }
    | frozenset(PLANET_HAND_MAP.keys())
)

SINGLE_TARGET_CONS = frozenset(
    {
        "c_lovers", "c_chariot", "c_justice", "c_devil", "c_tower",
        "c_talisman", "c_aura", "c_deja_vu", "c_trance", "c_medium",
        "c_cryptid",
    }
)

FINISHER_BOSSES = frozenset(
    {"bl_final_acorn", "bl_final_bell", "bl_final_heart", "bl_final_leaf", "bl_final_vessel"}
)

FACE_DEBUFF_OR_THREAT_BOSSES = frozenset({"bl_plant"})

# Voucher static priority (base)
VOUCHER_BASE_PRIORITY: dict[str, float] = {
    "v_retcon": 135.0,
    "v_antimatter": 132.0,
    "v_directors_cut": 122.0,
    "v_overstock_plus": 116.0,
    "v_overstock_norm": 112.0,
    "v_palette": 115.0,
    "v_paint_brush": 110.0,
    "v_liquidation": 112.0,
    "v_clearance_sale": 108.0,
    "v_nacho_tong": 108.0,
    "v_grabber": 104.0,
    "v_reroll_glut": 106.0,
    "v_reroll_surplus": 102.0,
    "v_money_tree": 104.0,
    "v_seed_money": 98.0,
    "v_blank": 96.0,
    "v_omen_globe": 96.0,
    "v_crystal_ball": 90.0,
    "v_recyclomancy": 88.0,
    "v_wasteful": 84.0,
    "v_tarot_merchant": 82.0,
    "v_telescope": 76.0,
    "v_observatory": 74.0,  # boosted to 128 if Perkeo owned
    "v_tarot_tycoon": 35.0,  # caution: dilutes late Rare pool
    "v_hieroglyph": 25.0,   # situational: boosted if Perkeo or desperate
    "v_petroglyph": 20.0,
    "v_hone": 15.0,         # AVOID before 2 Ectoplasms!
    "v_glow_up": 15.0,
    "v_magic_trick": -30.0,
    "v_illusion": -30.0,
    "v_planet_merchant": -50.0,  # HARD AVOID
    "v_planet_tycoon": -60.0,    # HARD AVOID
}


# ---------------------------------------------------------------------------
# Tool-Call Decision Dataclass
# ---------------------------------------------------------------------------

@dataclass
class TeacherDecision:
    tool_name: str
    arguments: dict[str, Any]
    plan_note: str = ""

    def to_tool_call(self) -> str:
        payload = json.dumps(
            {"name": self.tool_name, "arguments": self.arguments},
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return f"<tool_call>\n{payload}\n</tool_call>"


# ---------------------------------------------------------------------------
# Pure Human-Visible Card & Deck Utilities (ZERO Hidden State Access!)
# ---------------------------------------------------------------------------

def _card_rank(c: Mapping[str, Any]) -> str:
    if c.get("face_down"):
        return "?"
    if c.get("key") == "m_stone":
        return "STONE"
    r = c.get("rank")
    return str(r) if r else "?"


def _card_suit(c: Mapping[str, Any]) -> str:
    if c.get("face_down"):
        return "?"
    if c.get("key") == "m_stone":
        return "STONE"
    s = c.get("suit")
    return str(s) if s else "?"


def _card_enh(c: Mapping[str, Any]) -> str:
    if c.get("face_down"):
        return ""
    k = str(c.get("key") or "")
    return k if k.startswith("m_") else ""


def _card_ed(c: Mapping[str, Any]) -> str:
    if c.get("face_down"):
        return ""
    ed = c.get("edition")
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


def _card_seal(c: Mapping[str, Any]) -> str:
    if c.get("face_down"):
        return ""
    s = c.get("seal")
    return str(s) if s else ""


def _joker_key(j: Mapping[str, Any]) -> str:
    if j.get("face_down"):
        return "unknown"
    return str(j.get("key") or "")


def _joker_ed(j: Mapping[str, Any]) -> str:
    if j.get("face_down"):
        return ""
    return _card_ed(j)


def _stickers(item: Mapping[str, Any]) -> Mapping[str, Any]:
    st = item.get("stickers")
    return st if isinstance(st, Mapping) else {}


def _safe_float(x: Any, default: float = 0.0) -> float:
    if x is None or isinstance(x, bool):
        return default
    try:
        v = float(x)
        return default if math.isnan(v) else v
    except (TypeError, ValueError):
        return default


def _extra_num(ab: Mapping[str, Any], key: str | None = None, default: float = 0.0) -> float:
    ex = ab.get("extra")
    if isinstance(ex, (int, float)) and not isinstance(ex, bool):
        return float(ex)
    if isinstance(ex, Mapping) and key is not None:
        return _safe_float(ex.get(key), default)
    return default


def _is_face(rank: str, has_pareidolia: bool) -> bool:
    if rank in ("?", "STONE"):
        return False
    return has_pareidolia or (rank in FACE_RANKS)


def _suit_matches(suit: str, target_suit: str, enh: str, debuff: bool, has_smeared: bool) -> bool:
    if suit in ("?", "STONE"):
        return False
    if enh == "m_wild" and not debuff:
        return True
    if suit == target_suit:
        return True
    if has_smeared:
        red = {"Hearts", "Diamonds"}
        blk = {"Spades", "Clubs"}
        if suit in red and target_suit in red:
            return True
        if suit in blk and target_suit in blk:
            return True
    return False


# ---------------------------------------------------------------------------
# Pure Human-Visible Hand Classifier & Exact Analytical Scoring Math
# ---------------------------------------------------------------------------

def classify_visible_hand(
    played: Sequence[Mapping[str, Any]],
    has_four_fingers: bool = False,
    has_shortcut: bool = False,
    has_smeared: bool = False,
    has_splash: bool = False,
) -> tuple[str, list[int]]:
    """Classify poker hand strictly from visible card fields. Returns (hand_type, scoring_indices)."""
    n = len(played)
    if n == 0:
        return "High Card", []

    ranks: list[str] = []
    suits: list[str] = []
    is_stone: list[bool] = []
    is_wild: list[bool] = []
    for c in played:
        enh = _card_enh(c)
        stone = enh == "m_stone"
        is_stone.append(stone)
        is_wild.append(enh == "m_wild" and not bool(c.get("debuff")))
        ranks.append("STONE" if stone else _card_rank(c))
        suits.append("STONE" if stone else _card_suit(c))

    valid_idx = [i for i in range(n) if not is_stone[i] and ranks[i] != "?"]
    stone_idx = [i for i in range(n) if is_stone[i]]

    if not valid_idx:
        # All face-down or Stone
        scoring = list(range(n)) if (has_splash or stone_idx) else [0]
        return "High Card", sorted(set(scoring))

    # Rank groups
    rank_counts = Counter(ranks[i] for i in valid_idx)
    groups = sorted(rank_counts.items(), key=lambda kv: (kv[1], RANK_VAL.get(kv[0], 0)), reverse=True)
    top_r, top_c = groups[0]
    sec_r, sec_c = groups[1] if len(groups) > 1 else ("", 0)

    # Flush check (needs 5, or 4 with Four Fingers)
    flush_req = 4 if has_four_fingers else 5
    is_flush = False
    flush_indices: list[int] = []
    if len(valid_idx) >= flush_req:
        suit_buckets = ("Spades", "Hearts", "Clubs", "Diamonds")
        best_fl: list[int] = []
        for tgt in suit_buckets:
            matched = [
                i for i in valid_idx
                if _suit_matches(suits[i], tgt, "m_wild" if is_wild[i] else "", False, has_smeared)
            ]
            if len(matched) > len(best_fl):
                best_fl = matched
        if len(best_fl) >= flush_req:
            is_flush = True
            flush_indices = best_fl

    # Straight check (needs 5 distinct ranks, or 4 with Four Fingers; Shortcut allows gap<=2)
    str_req = 4 if has_four_fingers else 5
    max_gap = 2 if has_shortcut else 1
    is_straight = False
    straight_indices: list[int] = []
    if len(rank_counts) >= str_req:
        val_to_idxs: dict[int, list[int]] = {}
        for i in valid_idx:
            v = RANK_VAL.get(ranks[i], 0)
            if v > 0:
                val_to_idxs.setdefault(v, []).append(i)
                if v == 14:
                    val_to_idxs.setdefault(1, []).append(i)
        uniq_vals = sorted(val_to_idxs.keys())
        # Sliding sequence of length str_req with adjacent diffs <= max_gap
        best_seq: list[int] | None = None
        for start in range(len(uniq_vals) - str_req + 1):
            seq = [uniq_vals[start]]
            for k in range(start + 1, len(uniq_vals)):
                if uniq_vals[k] - seq[-1] <= max_gap:
                    seq.append(uniq_vals[k])
                    if len(seq) == str_req:
                        # Ensure Ace not used as both 1 and 14
                        if not (1 in seq and 14 in seq):
                            best_seq = seq
                        break
                else:
                    break
        if best_seq is not None:
            is_straight = True
            seen_i: set[int] = set()
            for v in best_seq:
                for idx in val_to_idxs[v]:
                    if idx not in seen_i:
                        straight_indices.append(idx)
                        seen_i.add(idx)
                        break

    def finalize(hand_type: str, core: list[int]) -> tuple[str, list[int]]:
        if has_splash:
            return hand_type, list(range(n))
        return hand_type, sorted(set(core) | set(stone_idx))

    if top_c == 5:
        return finalize("Flush Five" if is_flush else "Five of a Kind", valid_idx)
    if top_c == 3 and sec_c == 2:
        return finalize("Flush House" if is_flush else "Full House", valid_idx)
    if is_flush and is_straight:
        return finalize("Straight Flush", sorted(set(flush_indices) | set(straight_indices)))
    if top_c == 4:
        return finalize("Four of a Kind", [i for i in valid_idx if ranks[i] == top_r])
    if is_flush:
        return finalize("Flush", flush_indices)
    if is_straight:
        return finalize("Straight", straight_indices)
    if top_c == 3:
        return finalize("Three of a Kind", [i for i in valid_idx if ranks[i] == top_r])
    if top_c == 2 and sec_c == 2:
        return finalize("Two Pair", [i for i in valid_idx if ranks[i] in (top_r, sec_r)])
    if top_c == 2:
        return finalize("Pair", [i for i in valid_idx if ranks[i] == top_r])
    best_hi = max(valid_idx, key=lambda i: RANK_VAL.get(ranks[i], 0))
    return finalize("High Card", [best_hi])


def resolve_jokers_visible(jokers: Sequence[Mapping[str, Any]]) -> list[tuple[str, Mapping[str, Any], Mapping[str, Any]]]:
    """Resolve Blueprint (right) & Brainstorm (slot 0) strictly on visible jokers.

    Returns list of `(effective_key, effective_joker_dict, physical_joker_dict)`.
    """
    n = len(jokers)
    keys = [_joker_key(j) for j in jokers]
    debuffs = [bool(j.get("debuff")) or bool(j.get("face_down")) for j in jokers]
    out: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for idx in range(n):
        if debuffs[idx]:
            out.append(("debuffed", jokers[idx], jokers[idx]))
            continue
        cur = idx
        seen: set[int] = set()
        valid_copy = True
        while cur not in seen and 0 <= cur < n:
            seen.add(cur)
            k = keys[cur]
            if k == "j_blueprint":
                if cur + 1 < n:
                    cur = cur + 1
                else:
                    valid_copy = False
                    break
            elif k == "j_brainstorm":
                if cur != 0:
                    cur = 0
                else:
                    valid_copy = False
                    break
            else:
                break
        if not valid_copy or cur in seen and keys[cur] in COPY_JOKERS:
            out.append(("noop", jokers[idx], jokers[idx]))
        elif cur != idx and (debuffs[cur] or keys[cur] in INCOMPATIBLE_COPY_JOKERS or keys[cur] == "unknown"):
            out.append(("noop", jokers[idx], jokers[idx]))
        else:
            out.append((keys[cur], jokers[cur], jokers[idx]))
    return out


def _mul_log_safe(mult: float, log_extra: float, factor: float) -> tuple[float, float]:
    """Multiply mult by factor safely even beyond float64 (1e308), tracking log10 overflow."""
    if factor <= 0.0:
        return 0.0, 0.0
    if mult == 0.0:
        return 0.0, 0.0
    if log_extra > 0.0 or mult > 1e150:
        # Keep mult normalized in [1, 1e10] and push exponent into log_extra
        if mult > 1e10:
            shift = math.log10(mult)
            log_extra += shift
            mult = 1.0
        log_extra += math.log10(factor)
        return mult, log_extra
    new_m = mult * factor
    if new_m > 1e150 or math.isinf(new_m):
        log_extra += math.log10(mult) + math.log10(factor)
        return 1.0, log_extra
    return new_m, log_extra


def _hand_contains(hand_type: str, target: str) -> bool:
    if hand_type == target:
        return True
    if target == "Pair":
        return hand_type in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five")
    if target == "Two Pair":
        return hand_type in ("Two Pair", "Full House", "Flush House")
    if target == "Three of a Kind":
        return hand_type in ("Three of a Kind", "Full House", "Four of a Kind", "Five of a Kind", "Flush House", "Flush Five")
    if target == "Four of a Kind":
        return hand_type in ("Four of a Kind", "Five of a Kind", "Flush Five")
    if target == "Flush":
        return hand_type in ("Flush", "Straight Flush", "Flush House", "Flush Five")
    if target == "Straight":
        return hand_type in ("Straight", "Straight Flush")
    return False


def eval_visible_play_log10(
    played: Sequence[Mapping[str, Any]],
    held: Sequence[Mapping[str, Any]],
    jokers: Sequence[Mapping[str, Any]],
    pv: Mapping[str, Any],
    *,
    conservative_rng: bool = False,
    assume_combat_triggers: bool = False,
) -> tuple[float, str, float]:
    """Evaluate a candidate play strictly on human-visible `player_view` state.

    Returns `(score_float_clamped_1e308, hand_type, log10_score)`.
    Uses log-overflow tracking so `> 1e308` plays still compare accurately!
    """
    if not played:
        return 0.0, "High Card", 0.0

    game = pv.get("game") or {}
    cur = pv.get("current_round") or {}
    blind = pv.get("blind") or {}
    hands_tbl = pv.get("hands") or {}
    deck = pv.get("deck") or []
    cons = pv.get("consumables") or []
    vouchers = set(pv.get("vouchers") or [])

    boss_key = str(blind.get("key") or "") if not blind.get("disabled") else ""
    hands_left = int(cur.get("hands_left", 1) or 1)
    discards_left = int(cur.get("discards_left", 0) or 0)
    dollars = int(game.get("dollars", 0) or 0)
    joker_slots = int(game.get("joker_slots", 5) or 5)
    prob_mult = max(1, int(game.get("probabilities_normal", 1) or 1))

    resolved = resolve_jokers_visible(jokers)
    eff_keys = [k for k, _, _ in resolved]
    phys_active_keys = {_joker_key(j) for j in jokers if not j.get("debuff") and not j.get("face_down")}

    has_four_fingers = "j_four_fingers" in phys_active_keys
    has_shortcut = "j_shortcut" in phys_active_keys
    has_smeared = "j_smeared" in phys_active_keys
    has_splash = "j_splash" in phys_active_keys
    has_pareidolia = "j_pareidolia" in phys_active_keys

    hand_type, scoring_indices = classify_visible_hand(
        played,
        has_four_fingers=has_four_fingers,
        has_shortcut=has_shortcut,
        has_smeared=has_smeared,
        has_splash=has_splash,
    )

    # Boss hard-debuff hand checks (0 score!)
    if boss_key == "bl_psychic" and len(played) < 5:
        return 0.0, hand_type, 0.0
    if boss_key == "bl_eye":
        eye_hands = set(blind.get("eye_hands") or [])
        if hand_type in eye_hands:
            return 0.0, hand_type, 0.0
    if boss_key == "bl_mouth":
        mouth_hand = blind.get("mouth_hand")
        if mouth_hand and hand_type != mouth_hand:
            return 0.0, hand_type, 0.0

    # Base chips and mult from visible hand_levels
    h_info = hands_tbl.get(hand_type) or {}
    base_c, base_m = BASE_HAND_SCORES.get(hand_type, (5.0, 1.0))
    chips = _safe_float(h_info.get("chips"), base_c)
    mult = _safe_float(h_info.get("mult"), base_m)
    if boss_key == "bl_arm" and int(h_info.get("level", 1) or 1) > 1:
        # The Arm decreases played hand level by 1 BEFORE scoring!
        lvl = int(h_info.get("level", 1) or 1)
        chips = max(base_c, chips - (chips - base_c) / max(1, lvl - 1))
        mult = max(base_m, mult - (mult - base_m) / max(1, lvl - 1))
    if boss_key == "bl_flint":
        chips = max(1.0, math.floor(chips * 0.5 + 0.5))
        mult = max(1.0, math.floor(mult * 0.5 + 0.5))

    log_extra = 0.0
    scoring_set = set(scoring_indices)

    # Count retrigger triggers from resolved jokers (NOTE: scoring/held effects run in exact left-to-right `resolved` order!)
    chad_cnt = eff_keys.count("j_hanging_chad")
    sock_cnt = eff_keys.count("j_sock_and_buskin")
    hack_cnt = eff_keys.count("j_hack")
    dusk_raw_cnt = eff_keys.count("j_dusk")
    dusk_cnt = dusk_raw_cnt if (hands_left == 1 and not assume_combat_triggers) else 0
    selzer_cnt = eff_keys.count("j_selzer")
    mime_cnt = eff_keys.count("j_mime")
    raised_fist_cnt = eff_keys.count("j_raised_fist")

    idol_card = cur.get("idol_card") or {}
    idol_rank = str(idol_card.get("rank") or "")
    idol_suit = str(idol_card.get("suit") or "")
    ancient_suit = str((cur.get("ancient_card") or {}).get("suit") or "")

    # Pre-filter active on-card and held-in-hand joker keys preserving exact LEFT-TO-RIGHT joker order!
    _ON_CARD_KEYS = {
        "j_hiker", "j_scary_face", "j_smiley", "j_photograph", "j_triboulet",
        "j_idol", "j_bloodstone", "j_ancient", "j_fibonacci", "j_even_steven",
        "j_odd_todd", "j_scholar", "j_walkie_talkie", "j_greedy_joker",
        "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
        "j_arrowhead", "j_onyx_agate",
    }
    _HELD_KEYS = {"j_raised_fist", "j_shoot_the_moon", "j_baron"}
    on_card_seq = [k for k, _, _ in resolved if k in _ON_CARD_KEYS]
    held_seq = [k for k, _, _ in resolved if k in _HELD_KEYS]

    # Public deck King/Queen face fractions (ONLY used on bl_mark where public Boss rule guarantees face-down = J/Q/K!)
    deck_kings = sum(1 for dc in deck if dc.get("rank") == "King")
    deck_queens = sum(1 for dc in deck if dc.get("rank") == "Queen")
    deck_faces = deck_kings + deck_queens + sum(1 for dc in deck if dc.get("rank") == "Jack")
    mark_p_king = (deck_kings / deck_faces) if deck_faces > 0 else (1.0 / 3.0)
    mark_p_queen = (deck_queens / deck_faces) if deck_faces > 0 else (1.0 / 3.0)
    mark_p_kq = min(1.0, mark_p_king + mark_p_queen)

    # 1. Scored playing cards (left-to-right, with exact left-to-right joker order per trigger!)
    first_scoring_seen = False
    first_face_seen = False
    scoring_suits: set[str] = set()
    wild_scoring_cnt = 0

    # On The Mark (bl_mark), ALL face-down cards are guaranteed J/Q/K! If playing >=2 face-down cards,
    # compute expected scoring face cards (Pair/3oK/Full House/4oK across J/Q/K) instead of only 1 High Card!
    mark_fd_scoring_set = set(scoring_set)
    if boss_key == "bl_mark":
        fd_in_play = [idx for idx, c in enumerate(played) if c.get("face_down") and not c.get("debuff")]
        if len(fd_in_play) >= 2:
            # Expected matching faces out of k J/Q/K cards: k=2->2 (if pair/2), k=3->2, k=4->3, k=5->4 (conservative!)
            exp_score_n = {2: 2, 3: 2, 4: 3, 5: 4}.get(len(fd_in_play), len(fd_in_play))
            for fdi in fd_in_play[:exp_score_n]:
                mark_fd_scoring_set.add(fdi)
            # Also upgrade expected base hand_type when playing 4-5 guaranteed J/Q/K cards on The Mark!
            if len(fd_in_play) >= 4 and hand_type == "High Card":
                hand_type = "Two Pair"
                h_info = hands_tbl.get("Two Pair") or {}
                chips = _safe_float(h_info.get("chips"), 20.0)
                mult = _safe_float(h_info.get("mult"), 2.0)
            elif len(fd_in_play) >= 2 and hand_type == "High Card":
                hand_type = "Pair"
                h_info = hands_tbl.get("Pair") or {}
                chips = _safe_float(h_info.get("chips"), 10.0)
                mult = _safe_float(h_info.get("mult"), 2.0)

    for idx, c in enumerate(played):
        if idx not in mark_fd_scoring_set:
            continue
        if c.get("debuff"):
            if not first_scoring_seen:
                first_scoring_seen = True
            continue
        if c.get("face_down"):
            # On The Mark (bl_mark), vanilla public Boss rule guarantees ALL face-down cards are face cards (J/Q/K)!
            if boss_key == "bl_mark":
                triggers = 1 + sock_cnt + dusk_cnt + selzer_cnt
                if not first_scoring_seen:
                    triggers += 2 * chad_cnt
                    first_scoring_seen = True
                is_first_face = not first_face_seen
                first_face_seen = True
                for _ in range(triggers):
                    chips += 10.0
                    for ok in on_card_seq:
                        if ok == "j_hiker":
                            chips += 5.0
                        elif ok == "j_scary_face":
                            chips += 30.0
                        elif ok == "j_smiley":
                            if log_extra == 0.0:
                                mult += 5.0
                        elif ok == "j_photograph":
                            if is_first_face:
                                mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
                        elif ok == "j_triboulet":
                            f_t = 1.0 + (mark_p_kq * (0.75 if conservative_rng else 1.0))
                            mult, log_extra = _mul_log_safe(mult, log_extra, f_t)
            else:
                if not first_scoring_seen:
                    first_scoring_seen = True
            continue

        rank = _card_rank(c)
        suit = _card_suit(c)
        enh = _card_enh(c)
        seal = _card_seal(c)
        ed = _card_ed(c)
        perma = _safe_float((c.get("ability") or {}).get("perma_bonus"), 0.0)

        if enh == "m_wild":
            wild_scoring_cnt += 1
        elif suit not in ("?", "STONE"):
            scoring_suits.add(suit)

        triggers = 1
        if seal == "Red":
            triggers += 1
        if not first_scoring_seen:
            triggers += 2 * chad_cnt
            first_scoring_seen = True
        is_fc = _is_face(rank, has_pareidolia)
        if is_fc:
            triggers += sock_cnt
        if rank in HACK_RANKS:
            triggers += hack_cnt
        triggers += dusk_cnt + selzer_cnt

        is_first_face = False
        if is_fc and not first_face_seen:
            is_first_face = True
            first_face_seen = True

        for _ in range(triggers):
            if enh == "m_stone":
                chips += 50.0 + perma
            else:
                chips += RANK_CHIPS.get(rank, 0.0) + perma

            if enh == "m_bonus":
                chips += 30.0
            elif enh == "m_mult":
                if log_extra == 0.0:
                    mult += 4.0
            elif enh == "m_glass":
                mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
            elif enh == "m_lucky":
                if not conservative_rng and log_extra == 0.0:
                    p_l = min(1.0, prob_mult / 5.0)
                    mult += 20.0 * p_l

            if ed == "foil":
                chips += 50.0
            elif ed == "holo":
                if log_extra == 0.0:
                    mult += 10.0
            elif ed == "polychrome":
                mult, log_extra = _mul_log_safe(mult, log_extra, 1.5)

            # On-card joker effects in EXACT left-to-right joker order!
            for ok in on_card_seq:
                if ok == "j_hiker":
                    chips += 5.0
                elif ok == "j_scary_face":
                    if is_fc:
                        chips += 30.0
                elif ok == "j_smiley":
                    if is_fc and log_extra == 0.0:
                        mult += 5.0
                elif ok == "j_photograph":
                    if is_fc and is_first_face:
                        mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
                elif ok == "j_triboulet":
                    if rank in ("King", "Queen"):
                        mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
                elif ok == "j_idol":
                    if idol_rank and rank == idol_rank and _suit_matches(suit, idol_suit, enh, False, has_smeared):
                        mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
                elif ok == "j_bloodstone":
                    if _suit_matches(suit, "Hearts", enh, False, has_smeared):
                        p_b = min(1.0, prob_mult / 2.0)
                        if p_b >= 1.0:
                            factor = 1.5
                        elif conservative_rng:
                            factor = 1.15
                        else:
                            factor = 1.0 + 0.5 * p_b
                        mult, log_extra = _mul_log_safe(mult, log_extra, factor)
                elif ok == "j_ancient":
                    if ancient_suit and _suit_matches(suit, ancient_suit, enh, False, has_smeared):
                        mult, log_extra = _mul_log_safe(mult, log_extra, 1.5)
                elif ok == "j_fibonacci":
                    if rank in FIB_RANKS and log_extra == 0.0:
                        mult += 8.0
                elif ok == "j_even_steven":
                    if rank in EVEN_RANKS and log_extra == 0.0:
                        mult += 4.0
                elif ok == "j_odd_todd":
                    if rank in ODD_RANKS:
                        chips += 31.0
                elif ok == "j_scholar":
                    if rank == "Ace":
                        chips += 20.0
                        if log_extra == 0.0:
                            mult += 4.0
                elif ok == "j_walkie_talkie":
                    if rank in ("10", "4"):
                        chips += 10.0
                        if log_extra == 0.0:
                            mult += 4.0
                elif ok == "j_greedy_joker":
                    if _suit_matches(suit, "Diamonds", enh, False, has_smeared) and log_extra == 0.0:
                        mult += 3.0
                elif ok == "j_lusty_joker":
                    if _suit_matches(suit, "Hearts", enh, False, has_smeared) and log_extra == 0.0:
                        mult += 3.0
                elif ok == "j_wrathful_joker":
                    if _suit_matches(suit, "Spades", enh, False, has_smeared) and log_extra == 0.0:
                        mult += 3.0
                elif ok == "j_gluttenous_joker":
                    if _suit_matches(suit, "Clubs", enh, False, has_smeared) and log_extra == 0.0:
                        mult += 3.0
                elif ok == "j_arrowhead":
                    if _suit_matches(suit, "Spades", enh, False, has_smeared):
                        chips += 50.0
                elif ok == "j_onyx_agate":
                    if _suit_matches(suit, "Clubs", enh, False, has_smeared) and log_extra == 0.0:
                        mult += 7.0

    # 2. Held-in-hand cards (left-to-right, card's Steel first then jokers left-to-right!)
    # Determine Raised Fist trigger card (rightmost lowest-rank non-stone visible held card)
    rf_idx = -1
    rf_bonus = 0.0
    if raised_fist_cnt and held:
        min_v = 999
        for i, c in enumerate(held):
            r = _card_rank(c)
            v = RANK_VAL.get(r, 999)
            if v < 999 and v <= min_v:
                min_v = v
                rf_idx = i
                rf_bonus = 2.0 * RANK_CHIPS.get(r, 0.0)

    for i, c in enumerate(held):
        if c.get("debuff"):
            continue
        if c.get("face_down"):
            # Under The Mark (bl_mark), face-down held cards are guaranteed J/Q/K -> credit Baron/Shoot-the-Moon expectation!
            if boss_key == "bl_mark" and held_seq:
                triggers = 1 + mime_cnt
                for _ in range(triggers):
                    for hk in held_seq:
                        if hk == "j_shoot_the_moon" and log_extra == 0.0:
                            mult += 13.0 * mark_p_queen
                        elif hk == "j_baron":
                            mult, log_extra = _mul_log_safe(mult, log_extra, 1.0 + 0.5 * mark_p_king)
            continue
        rank = _card_rank(c)
        enh = _card_enh(c)
        seal = _card_seal(c)
        triggers = 1 + mime_cnt + (1 if seal == "Red" else 0)
        for _ in range(triggers):
            if enh == "m_steel":
                mult, log_extra = _mul_log_safe(mult, log_extra, 1.5)
            for hk in held_seq:
                if hk == "j_raised_fist":
                    if i == rf_idx and log_extra == 0.0:
                        mult += rf_bonus
                elif hk == "j_shoot_the_moon":
                    if rank == "Queen" and log_extra == 0.0:
                        mult += 13.0
                elif hk == "j_baron":
                    if rank == "King":
                        mult, log_extra = _mul_log_safe(mult, log_extra, 1.5)

    # 3. Independent Joker effects (left-to-right!)
    deck_remaining = sum(1 for dc in deck if dc.get("remaining"))
    total_deck = len(deck)
    enhanced_in_deck = sum(1 for dc in deck if str(dc.get("key") or "").startswith("m_"))
    steel_in_deck = sum(1 for dc in deck if dc.get("key") == "m_steel")
    stone_in_deck = sum(1 for dc in deck if dc.get("key") == "m_stone")
    baseball_cnt = sum(1 for ek, _, _ in resolved if ek == "j_baseball")
    blackboard_ok = all(
        c.get("face_down") is not True
        and _card_rank(c) != "STONE"
        and (
            _card_suit(c) in ("Spades", "Clubs")
            or (_card_enh(c) == "m_wild" and not c.get("debuff"))
        )
        for c in held
    )
    seeing_double_ok = (
        ("Clubs" in scoring_suits or wild_scoring_cnt >= 1)
        and (len(scoring_suits - {"Clubs"}) + max(0, wild_scoring_cnt - (0 if "Clubs" in scoring_suits else 1)) >= 1)
    )
    flower_pot_ok = (len(scoring_suits) + wild_scoring_cnt) >= 4
    played_cnt_total = int(h_info.get("played", 0) or 0)
    played_this_rd = int(h_info.get("played_this_round", 0) or 0)
    empty_joker_slots = max(0, joker_slots - len(jokers)) + sum(1 for j in jokers if _joker_key(j) == "j_stencil")

    for eff_k, eff_j, phys_j in resolved:
        phys_ed = _joker_ed(phys_j)
        if not phys_j.get("debuff"):
            if phys_ed == "foil":
                chips += 50.0
            elif phys_ed == "holo" and log_extra == 0.0:
                mult += 10.0

        ab = eff_j.get("ability") or {}
        if eff_k in ("noop", "debuffed", "unknown"):
            pass
        elif eff_k == "j_joker":
            if log_extra == 0.0:
                mult += 4.0
        elif eff_k == "j_gros_michel":
            if log_extra == 0.0:
                mult += 15.0
        elif eff_k == "j_half":
            if len(played) <= 3 and log_extra == 0.0:
                mult += 20.0
        elif eff_k == "j_abstract":
            if log_extra == 0.0:
                mult += 3.0 * len(jokers)
        elif eff_k == "j_mystic_summit":
            if (discards_left == 0 or assume_combat_triggers) and log_extra == 0.0:
                mult += 9.0 if assume_combat_triggers else 15.0
        elif eff_k == "j_jolly":
            if _hand_contains(hand_type, "Pair") and log_extra == 0.0:
                mult += 8.0
        elif eff_k == "j_zany":
            if _hand_contains(hand_type, "Three of a Kind") and log_extra == 0.0:
                mult += 12.0
        elif eff_k == "j_mad":
            if _hand_contains(hand_type, "Two Pair") and log_extra == 0.0:
                mult += 10.0
        elif eff_k == "j_crazy":
            if _hand_contains(hand_type, "Straight") and log_extra == 0.0:
                mult += 12.0
        elif eff_k == "j_droll":
            if _hand_contains(hand_type, "Flush") and log_extra == 0.0:
                mult += 10.0
        elif eff_k == "j_sly":
            if _hand_contains(hand_type, "Pair"):
                chips += 50.0
        elif eff_k == "j_wily":
            if _hand_contains(hand_type, "Three of a Kind"):
                chips += 100.0
        elif eff_k == "j_clever":
            if _hand_contains(hand_type, "Two Pair"):
                chips += 80.0
        elif eff_k == "j_devious":
            if _hand_contains(hand_type, "Straight"):
                chips += 100.0
        elif eff_k == "j_crafty":
            if _hand_contains(hand_type, "Flush"):
                chips += 80.0
        elif eff_k == "j_stuntman":
            chips += 250.0
        elif eff_k == "j_blue_joker":
            chips += 2.0 * deck_remaining
        elif eff_k == "j_banner":
            chips += 30.0 * discards_left
        elif eff_k == "j_bull":
            chips += 2.0 * max(0, dollars)
        elif eff_k == "j_stone":
            chips += 25.0 * stone_in_deck
        elif eff_k in ("j_ice_cream", "j_square", "j_runner", "j_wee", "j_castle"):
            c_val = _safe_float(ab.get("t_chips"), 0.0)
            if c_val <= 0.0:
                c_val = _extra_num(ab, "chips", 0.0)
            if eff_k == "j_square" and len(played) == 4:
                c_val += 4.0
            elif eff_k == "j_runner" and _hand_contains(hand_type, "Straight"):
                c_val += 15.0
            chips += max(0.0, c_val)
        elif eff_k == "j_supernova":
            if log_extra == 0.0:
                mult += float(played_cnt_total + 1)
        elif eff_k == "j_bootstraps":
            if log_extra == 0.0:
                mult += 2.0 * (max(0, dollars) // 5)
        elif eff_k == "j_erosion":
            if log_extra == 0.0:
                mult += 4.0 * max(0, 52 - total_deck)
        elif eff_k == "j_swashbuckler":
            if log_extra == 0.0:
                sv_sum = sum(int(oj.get("sell_cost", 0) or 0) for oj in jokers if oj is not eff_j)
                mult += float(max(0, sv_sum))
        elif eff_k == "j_misprint":
            if log_extra == 0.0:
                mult += 6.0 if conservative_rng else 11.5
        elif eff_k in ("j_green_joker", "j_ride_the_bus", "j_red_card", "j_trousers", "j_flash", "j_fortune_teller", "j_popcorn", "j_ceremonial"):
            if log_extra == 0.0:
                m_val = _safe_float(ab.get("mult"), 0.0)
                if m_val <= 0.0:
                    m_val = _safe_float(ab.get("t_mult"), 0.0)
                if m_val <= 0.0 and eff_k == "j_popcorn":
                    m_val = _extra_num(ab, None, 20.0)
                if eff_k == "j_green_joker":
                    m_val += 1.0  # gains +1 on hand played
                elif eff_k == "j_trousers" and _hand_contains(hand_type, "Two Pair"):
                    m_val += 2.0
                elif eff_k == "j_ride_the_bus":
                    has_scoring_face = any(_is_face(_card_rank(played[i]), has_pareidolia) for i in scoring_indices if not played[i].get("debuff"))
                    m_val = 0.0 if has_scoring_face else (m_val + 1.0)
                mult += max(0.0, m_val)
        elif eff_k == "j_cavendish":
            mult, log_extra = _mul_log_safe(mult, log_extra, 3.0)
        elif eff_k == "j_acrobat":
            if hands_left == 1 and not assume_combat_triggers:
                mult, log_extra = _mul_log_safe(mult, log_extra, 3.0)
            elif assume_combat_triggers:
                # Fires on 1 of 4 hands -> realistic per-hand average (1+1+1+3)/4 = 1.5x (conservative 1.45x)
                mult, log_extra = _mul_log_safe(mult, log_extra, 1.45)
        elif eff_k == "j_card_sharp":
            if played_this_rd >= 1 and not assume_combat_triggers:
                mult, log_extra = _mul_log_safe(mult, log_extra, 3.0)
            elif assume_combat_triggers:
                # Fires on hands 2-4 -> realistic per-hand average ~2.2x
                mult, log_extra = _mul_log_safe(mult, log_extra, 2.2)
        elif eff_k == "j_blackboard":
            if blackboard_ok and not assume_combat_triggers:
                mult, log_extra = _mul_log_safe(mult, log_extra, 3.0)
            elif assume_combat_triggers:
                mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
        elif eff_k == "j_drivers_license":
            if enhanced_in_deck >= 16:
                mult, log_extra = _mul_log_safe(mult, log_extra, 3.0)
        elif eff_k == "j_seeing_double":
            if seeing_double_ok:
                mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
        elif eff_k == "j_flower_pot":
            if flower_pot_ok:
                mult, log_extra = _mul_log_safe(mult, log_extra, 3.0)
        elif eff_k == "j_duo":
            if _hand_contains(hand_type, "Pair"):
                mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
        elif eff_k == "j_trio":
            if _hand_contains(hand_type, "Three of a Kind"):
                mult, log_extra = _mul_log_safe(mult, log_extra, 3.0)
        elif eff_k == "j_family":
            if _hand_contains(hand_type, "Four of a Kind"):
                mult, log_extra = _mul_log_safe(mult, log_extra, 4.0)
        elif eff_k == "j_order":
            if _hand_contains(hand_type, "Straight"):
                mult, log_extra = _mul_log_safe(mult, log_extra, 3.0)
        elif eff_k == "j_tribe":
            if _hand_contains(hand_type, "Flush"):
                mult, log_extra = _mul_log_safe(mult, log_extra, 2.0)
        elif eff_k == "j_stencil":
            xm = max(1.0, float(empty_joker_slots))
            mult, log_extra = _mul_log_safe(mult, log_extra, xm)
        elif eff_k == "j_baseball":
            # Baseball Card triggers x1.5 on each physical Uncommon Joker at that Joker's own slot!
            pass
        elif eff_k == "j_steel_joker":
            xm = max(1.0, _safe_float(ab.get("x_mult"), 1.0), 1.0 + 0.2 * steel_in_deck)
            mult, log_extra = _mul_log_safe(mult, log_extra, xm)
        elif eff_k == "j_caino":
            xm = max(1.0, _safe_float(ab.get("caino_xmult"), 1.0), _safe_float(ab.get("x_mult"), 1.0))
            mult, log_extra = _mul_log_safe(mult, log_extra, xm)
        elif eff_k in (
            "j_hologram", "j_constellation", "j_campfire", "j_glass",
            "j_lucky_cat", "j_obelisk", "j_ramen", "j_throwback",
            "j_yorick", "j_vampire", "j_madness", "j_hit_the_road",
        ):
            xm = max(1.0, _safe_float(ab.get("x_mult"), 1.0))
            if eff_k == "j_obelisk" and hand_type == game.get("most_played_hand"):
                xm = 1.0
            mult, log_extra = _mul_log_safe(mult, log_extra, xm)
        elif eff_k == "j_loyalty_card":
            rem = ab.get("loyalty_remaining")
            if rem == 0:
                mult, log_extra = _mul_log_safe(mult, log_extra, 4.0)

        if not phys_j.get("debuff") and phys_ed == "polychrome":
            mult, log_extra = _mul_log_safe(mult, log_extra, 1.5)
        if baseball_cnt > 0 and (not phys_j.get("debuff")) and (_joker_key(phys_j) in UNCOMMON_JOKERS):
            mult, log_extra = _mul_log_safe(mult, log_extra, 1.5 ** baseball_cnt)

    # Modest per-hand average credit for Dusk when evaluating shop boards (final hand only -> ~1.28x per-hand average!)
    if assume_combat_triggers and dusk_raw_cnt > 0:
        mult, log_extra = _mul_log_safe(mult, log_extra, 1.28 ** dusk_raw_cnt)

    # 4. Observatory Voucher (x1.5 per held matching Planet)
    if "v_observatory" in vouchers and cons:
        matching_planet = HAND_TO_PLANET.get(hand_type)
        if matching_planet:
            p_cnt = sum(1 for cc in cons if cc.get("key") == matching_planet)
            if p_cnt > 0:
                mult, log_extra = _mul_log_safe(mult, log_extra, 1.5 ** p_cnt)

    if chips <= 0.0 or mult <= 0.0:
        return 0.0, hand_type, 0.0

    if log_extra == 0.0:
        prod = chips * mult
        if prod < 1e15:
            floored = float(math.floor(prod))
            if floored <= 0.0:
                return 0.0, hand_type, 0.0
            return floored, hand_type, math.log10(floored)

    log10_tot = math.log10(chips) + math.log10(mult) + log_extra
    if log10_tot >= 308.0:
        return NANEINF_FLOAT, hand_type, log10_tot
    return min(NANEINF_FLOAT, 10.0 ** log10_tot), hand_type, log10_tot


# ---------------------------------------------------------------------------
# DrSpectred Human-View High-Score Expert Teacher
# ---------------------------------------------------------------------------

class DrSpectredTeacher:
    """Strictly human-view algorithmic Balatro high-score expert (Red Deck, Stakes 1-8)."""

    def __init__(
        self,
        *,
        use_macros: bool = True,
        temperature: float = 0.0,
        rng_seed: int = 0,
    ) -> None:
        self.use_macros = bool(use_macros)
        self.temperature = max(0.0, float(temperature))
        self.rng = random.Random(rng_seed)
        self.reset()

    def reset(self) -> None:
        self.archetype: str = "ECON_SURVIVAL"
        self.target_rank: str = "King"
        self.target_suit: str = "Spades"
        self.ectoplasm_used: int = 0
        self.rerolls_this_shop: int = 0
        self.shop_actions_this_shop: int = 0
        self.boss_rerolls_this_ante: int = 0
        self.last_ante: int = -1
        self.last_round: int = -1
        self.last_phase: str = ""
        self.consecutive_reorders: int = 0
        self.last_joker_order_sig: str = ""
        self.last_hand_order_sig: str = ""
        self.serpent_nuke_ready: bool = False
        self.perkeo_blockers_seen: set[str] = set()
        # 100% human-equivalent memory of our OWN jokers seen in previous player_view turns (used ONLY when Amber Acorn flips them face-down!)
        self.remembered_jokers: list[dict[str, Any]] = []
        self.sold_this_shop: set[str] = set()

    # ------------------------------------------------------------------
    # Public Entrypoint (Consumes ONLY `player_view` + `legal_actions`)
    # ------------------------------------------------------------------

    def act(self, pv: Mapping[str, Any], legal_actions: Sequence[Any]) -> TeacherDecision:
        if not legal_actions:
            return TeacherDecision("next_round", {}, "No legal actions")

        phase = str(pv.get("phase") or "")
        game = pv.get("game") or {}
        ante = int(game.get("ante", 1) or 1)
        round_num = int(game.get("round", 0) or 0)

        if ante != self.last_ante:
            self.boss_rerolls_this_ante = 0
            self.last_ante = ante
        if round_num != self.last_round:
            self.last_round = round_num
            self.last_joker_order_sig = ""
            self.last_hand_order_sig = ""
            self.serpent_nuke_ready = False
        if phase != self.last_phase:
            if phase == "shop":
                self.rerolls_this_shop = 0
                self.shop_actions_this_shop = 0
                self.sold_this_shop = set()
            self.last_joker_order_sig = ""
            self.last_hand_order_sig = ""
            self.consecutive_reorders = 0
            self.last_phase = phase

        # Record our own visible jokers from player_view (100% human memory before Amber Acorn flips them!)
        pv_jokers = pv.get("jokers") or []
        if pv_jokers and not any(j.get("face_down") for j in pv_jokers):
            self.remembered_jokers = [dict(j) for j in pv_jokers]
        elif not pv_jokers:
            self.remembered_jokers = []

        stats = self._analyze_deck_and_board(pv)
        self._update_archetype(pv, stats, ante)

        # Emergency anti-exploit guard: NEVER hold >=2 Chicots!
        chicot_idxs = [i for i, j in enumerate(pv.get("jokers") or []) if _joker_key(j) == "j_chicot"]
        if len(chicot_idxs) >= 2:
            for ci in reversed(chicot_idxs[1:]):
                if act.SellCard("jokers", ci) in legal_actions:
                    return self._emit(TeacherDecision("sell_card", {"area": "jokers", "index": ci}, "Anti-exploit: sell duplicate Chicot"))

        if phase == "round_eval":
            return self._emit(TeacherDecision("cash_out", {}, "Cash out"))
        if phase == "blind_select":
            dec = self._act_blind_select(pv, legal_actions, stats, ante)
        elif phase == "shop":
            dec = self._act_shop(pv, legal_actions, stats, ante)
        elif phase == "pack_opening":
            dec = self._act_pack(pv, legal_actions, stats, ante)
        else:
            dec = self._act_selecting_hand(pv, legal_actions, stats, ante)

        return self._emit(dec)

    def _emit(self, dec: TeacherDecision) -> TeacherDecision:
        if dec.tool_name in ("swap_joker", "swap_hand", "sort_hand", "reorder_jokers", "reorder_hand"):
            self.consecutive_reorders += 1
        else:
            self.consecutive_reorders = 0
        if self.last_phase == "shop":
            self.shop_actions_this_shop += 1
        return dec

    # ------------------------------------------------------------------
    # Deck & Board Telemetry (Strictly from Order-Blind `pv["deck"]`)
    # ------------------------------------------------------------------

    def _effective_jokers(self, pv: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        """Return visible jokers, or our own remembered pre-blind roster ONLY when Amber Acorn flipped them face-down."""
        jokers = list(pv.get("jokers") or [])
        if jokers and any(j.get("face_down") for j in jokers) and len(self.remembered_jokers) == len(jokers):
            return list(self.remembered_jokers)
        return jokers

    def _analyze_deck_and_board(self, pv: Mapping[str, Any]) -> dict[str, Any]:
        deck = pv.get("deck") or []
        jokers = self._effective_jokers(pv)
        cons = pv.get("consumables") or []
        vouchers = set(pv.get("vouchers") or [])
        stake = int((pv.get("run") or {}).get("stake", 1) or 1)

        total_deck = len(deck)
        remaining_deck = sum(1 for c in deck if c.get("remaining"))
        rank_cnt = Counter(str(c.get("rank") or "") for c in deck if c.get("key") != "m_stone")
        suit_cnt = Counter(str(c.get("suit") or "") for c in deck if c.get("key") != "m_stone")
        king_suits = Counter(str(c.get("suit") or "") for c in deck if c.get("rank") == "King")
        rs_king_suits = Counter(
            str(c.get("suit") or "") for c in deck if c.get("rank") == "King" and c.get("seal") == "Red"
        )
        king_cnt = rank_cnt["King"]
        queen_cnt = rank_cnt["Queen"]
        six_cnt = rank_cnt["6"]
        face_cnt = rank_cnt["King"] + rank_cnt["Queen"] + rank_cnt["Jack"]
        nine_cnt = rank_cnt["9"]

        red_seals = sum(1 for c in deck if c.get("seal") == "Red")
        purple_seals = sum(1 for c in deck if c.get("seal") == "Purple")
        blue_seals = sum(1 for c in deck if c.get("seal") == "Blue")
        gold_cards = sum(1 for c in deck if c.get("key") == "m_gold")
        steel_cards = sum(1 for c in deck if c.get("key") == "m_steel")
        glass_cards = sum(1 for c in deck if c.get("key") == "m_glass")
        lucky_cards = sum(1 for c in deck if c.get("key") == "m_lucky")
        enhanced_cards = sum(1 for c in deck if str(c.get("key") or "").startswith("m_"))
        rs_kings = sum(1 for c in deck if c.get("rank") == "King" and c.get("seal") == "Red")
        rs_steel_kings = sum(1 for c in deck if c.get("rank") == "King" and c.get("seal") == "Red" and c.get("key") == "m_steel")
        rs_gold_kings = sum(1 for c in deck if c.get("rank") == "King" and c.get("seal") == "Red" and c.get("key") == "m_gold")
        poly_kings = sum(1 for c in deck if c.get("rank") == "King" and _card_ed(c) == "polychrome")
        steel_kings = sum(1 for c in deck if c.get("rank") == "King" and c.get("key") == "m_steel")
        glass_kings = sum(1 for c in deck if c.get("rank") == "King" and c.get("key") == "m_glass")

        # Purity of top single (rank, suit) card (for The Idol!)
        rs_pair_cnt = Counter(
            (str(c.get("rank") or ""), str(c.get("suit") or ""))
            for c in deck if c.get("key") != "m_stone"
        )
        top_card_pair, top_card_n = rs_pair_cnt.most_common(1)[0] if rs_pair_cnt else (("King", "Spades"), 0)
        idol_purity = (top_card_n / total_deck) if total_deck > 0 else 0.0

        j_keys = [_joker_key(j) for j in jokers]
        j_set = set(j_keys)
        copier_cnt = sum(1 for k in j_keys if k in COPY_JOKERS)
        baron_cnt = j_keys.count("j_baron")
        mime_cnt = j_keys.count("j_mime")
        sell_val_sum = sum(int(j.get("sell_cost", 0) or 0) for j in jokers)
        has_clean_core = any(
            _joker_key(j) in ECTO_PROTECTED_JOKERS and not _joker_ed(j)
            for j in jokers
        )
        clean_joker_cnt = sum(1 for j in jokers if not _joker_ed(j) and not j.get("face_down"))
        joker_slots = int((pv.get("game") or {}).get("joker_slots", 5) or 5)
        free_joker_slots = joker_slots - len(jokers)
        cons_slots = int((pv.get("game") or {}).get("consumable_slots", 2) or 2)
        free_cons_slots = cons_slots - len(cons)

        # Choose target suit deterministically from visible deck composition
        if "j_bloodstone" in j_set and rs_king_suits["Hearts"] >= max(rs_king_suits.values(), default=0):
            tgt_suit = "Hearts"
        elif rs_king_suits:
            tgt_suit = max(("Spades", "Hearts", "Diamonds", "Clubs"), key=lambda s: (rs_king_suits[s], king_suits[s], suit_cnt[s]))
        elif king_suits:
            tgt_suit = max(("Spades", "Hearts", "Diamonds", "Clubs"), key=lambda s: (king_suits[s], suit_cnt[s]))
        else:
            tgt_suit = max(("Spades", "Hearts", "Diamonds", "Clubs"), key=lambda s: suit_cnt[s])
        self.target_suit = tgt_suit

        # Primary poker hand for Planet leveling (focus ONE consistent hand!)
        hands_tbl = pv.get("hands") or {}
        if self.archetype in ("PERKEO_CRYPTID", "BARON_SERPENT"):
            main_hand = "High Card"
        elif self.archetype == "IDOL_TRIB":
            main_hand = "Flush Five" if hands_tbl.get("Flush Five", {}).get("visible") else "Pair"
        elif self.archetype in ("BLOODSTONE", "ANCIENT"):
            main_hand = "Flush Five" if (hands_tbl.get("Flush Five", {}).get("visible") and king_suits[tgt_suit] >= 12) else "Flush"
        elif self.archetype == "PHOTOCHAD":
            if hands_tbl.get("Flush Five", {}).get("visible") and king_suits[tgt_suit] >= 12:
                main_hand = "Flush Five"
            else:
                main_hand = "Pair"
        else:
            fl_lvl = int((hands_tbl.get("Flush") or {}).get("level", 1) or 1)
            main_hand = "Flush" if (fl_lvl >= 4 and "j_tribe" in j_set) else "Pair"

        # 3-Axis Scoring Telemetry (Only count REAL reliable active +Mult / +Chips / xMult!)
        plus_mult_keys = {
            "j_gros_michel", "j_abstract", "j_half", "j_mystic_summit",
            "j_supernova", "j_green_joker", "j_ride_the_bus",
            "j_trousers", "j_flash", "j_fortune_teller", "j_popcorn",
            "j_swashbuckler", "j_bootstraps", "j_erosion", "j_smiley", "j_fibonacci",
            "j_onyx_agate",
        }
        chips_keys = {
            "j_stuntman", "j_blue_joker", "j_banner", "j_bull", "j_ice_cream",
            "j_square", "j_wee", "j_castle", "j_stone", "j_scary_face",
            "j_odd_todd", "j_arrowhead", "j_hiker",
        }
        # Note: naked Photograph without Chad/Sock/Smiley/Lv5+ only doubles base 2 Mult (+2 Mult!) — don't count as full xMult!
        photo_real = "j_photograph" in j_set and (
            "j_hanging_chad" in j_set or "j_sock_and_buskin" in j_set or "j_smiley" in j_set or max((int((v or {}).get("level", 1) or 1) for v in hands_tbl.values()), default=1) >= 5
        )
        xmult_keys = {
            "j_baron", "j_triboulet", "j_idol", "j_bloodstone",
            "j_ancient", "j_cavendish", "j_hologram", "j_constellation",
            "j_card_sharp", "j_blackboard", "j_acrobat", "j_duo",
            "j_baseball", "j_ramen", "j_steel_joker", "j_glass", "j_lucky_cat",
            "j_drivers_license", "j_yorick", "j_caino", "j_blueprint", "j_brainstorm",
        }
        if photo_real:
            xmult_keys.add("j_photograph")
        if king_cnt / max(1, total_deck) >= 0.22:
            xmult_keys |= {"j_trio", "j_family"}
        if max(suit_cnt.values(), default=0) / max(1, total_deck) >= 0.36:
            xmult_keys.add("j_tribe")
        econ_util_keys = {
            "j_mail", "j_ticket", "j_trading", "j_egg", "j_gift", "j_rocket",
            "j_cloud_9", "j_to_the_moon", "j_reserved_parking", "j_business",
            "j_golden", "j_chaos", "j_delayed_grat", "j_faceless", "j_hallucination",
            "j_cartomancer", "j_certificate", "j_sixth_sense", "j_ring_master",
            "j_diet_cola", "j_burglar", "j_dna", "j_burnt", "j_midas_mask",
            "j_perkeo", "j_invisible", "j_luchador",
        }
        max_hand_lvl = max((int((v or {}).get("level", 1) or 1) for v in hands_tbl.values()), default=1)
        plus_mult_cnt = sum(1 for j in jokers if (_joker_key(j) in plus_mult_keys or _joker_ed(j) == "holo") and not j.get("debuff"))
        chips_cnt = sum(1 for j in jokers if (_joker_key(j) in chips_keys or _joker_ed(j) == "foil") and not j.get("debuff"))
        has_plus_mult = (plus_mult_cnt >= 1) or (max_hand_lvl >= 5)
        has_chips = (chips_cnt >= 1) or (max_hand_lvl >= 4)
        xmult_cnt = sum(1 for j in jokers if (_joker_key(j) in xmult_keys or _joker_ed(j) == "polychrome") and not j.get("debuff"))
        econ_cnt = sum(1 for j in jokers if _joker_key(j) in econ_util_keys and _joker_ed(j) != "negative")
        uncommon_cnt = sum(1 for j in jokers if _joker_key(j) in UNCOMMON_JOKERS and not j.get("debuff"))

        max_suit_cnt = max(suit_cnt.values(), default=0)
        suit_density = (max_suit_cnt / total_deck) if total_deck > 0 else 0.0

        # Locked Observatory Planet (for Perkeo + v_observatory infinite x1.5^N engine!)
        obs_planet = ""
        if "v_observatory" in vouchers:
            if "j_baron" in j_set or self.archetype in ("PERKEO_CRYPTID", "BARON_SERPENT"):
                obs_planet = "c_pluto"
            elif hands_tbl.get("Flush Five", {}).get("visible") and self.archetype in ("IDOL_TRIB", "PHOTOCHAD"):
                obs_planet = "c_eris"
            else:
                # Pick highest-level repeatable hand between Pair and High Card (never get purged as junk!)
                p_lv = int((hands_tbl.get("Pair") or {}).get("level", 1) or 1)
                hc_lv = int((hands_tbl.get("High Card") or {}).get("level", 1) or 1)
                obs_planet = "c_mercury" if p_lv >= hc_lv else "c_pluto"

        return {
            "stake": stake,
            "total_deck": total_deck,
            "remaining_deck": remaining_deck,
            "suit_density": suit_density,
            "king_cnt": king_cnt,
            "queen_cnt": queen_cnt,
            "six_cnt": six_cnt,
            "nine_cnt": nine_cnt,
            "face_cnt": face_cnt,
            "red_seals": red_seals,
            "purple_seals": purple_seals,
            "blue_seals": blue_seals,
            "gold_cards": gold_cards,
            "steel_cards": steel_cards,
            "glass_cards": glass_cards,
            "lucky_cards": lucky_cards,
            "enhanced_cards": enhanced_cards,
            "rs_kings": rs_kings,
            "rs_steel_kings": rs_steel_kings,
            "rs_gold_kings": rs_gold_kings,
            "poly_kings": poly_kings,
            "steel_kings": steel_kings,
            "glass_kings": glass_kings,
            "target_suit_kings": king_suits.get(tgt_suit, 0),
            "obs_planet": obs_planet,
            "idol_purity": idol_purity,
            "top_card_pair": top_card_pair,
            "king_frac": (king_cnt / total_deck) if total_deck > 0 else 0.0,
            "j_keys": j_keys,
            "j_set": j_set,
            "copier_cnt": copier_cnt,
            "baron_cnt": baron_cnt,
            "mime_cnt": mime_cnt,
            "sell_val_sum": sell_val_sum,
            "has_clean_core": has_clean_core,
            "clean_joker_cnt": clean_joker_cnt,
            "joker_slots": joker_slots,
            "free_joker_slots": free_joker_slots,
            "cons_slots": cons_slots,
            "free_cons_slots": free_cons_slots,
            "vouchers": vouchers,
            "main_hand": main_hand,
            "cons_keys": [str(c.get("key") or "") for c in cons],
            "has_plus_mult": has_plus_mult,
            "has_chips": has_chips,
            "plus_mult_cnt": plus_mult_cnt,
            "chips_cnt": chips_cnt,
            "xmult_cnt": xmult_cnt,
            "econ_cnt": econ_cnt,
            "uncommon_cnt": uncommon_cnt,
            "max_hand_lvl": max_hand_lvl,
        }

    def _update_archetype(self, pv: Mapping[str, Any], stats: dict[str, Any], ante: int) -> None:
        j_set = stats["j_set"]
        # Only enter PERKEO_CRYPTID combat mode once Baron or Mime+Steel or Cryptid stockpile is online;
        # otherwise let Perkeo ride Photochad / Idol / Econ_Survival so it doesn't waste discards digging for Kings without Baron!
        if "j_perkeo" in j_set and ("j_baron" in j_set or "c_cryptid" in stats["cons_keys"] or ("j_mime" in j_set and stats["steel_kings"] >= 4)):
            self.archetype = "PERKEO_CRYPTID"
        elif "j_baron" in j_set and (stats["king_cnt"] >= 6 or "j_mime" in j_set or ante >= 6):
            self.archetype = "BARON_SERPENT"
        elif "j_mime" in j_set and (stats["steel_cards"] >= 6 or (stats["king_cnt"] >= 10 and ante >= 6)):
            self.archetype = "BARON_SERPENT"
        elif "j_triboulet" in j_set or ("j_idol" in j_set and stats["idol_purity"] >= 0.45):
            self.archetype = "IDOL_TRIB"
        elif "j_photograph" in j_set and "j_hanging_chad" in j_set:
            self.archetype = "PHOTOCHAD"
        elif "j_bloodstone" in j_set and ("j_oops" in j_set or "j_sock_and_buskin" in j_set or "j_dusk" in j_set):
            self.archetype = "BLOODSTONE"
        elif "j_ancient" in j_set and ("j_sock_and_buskin" in j_set or "j_dusk" in j_set or stats["copier_cnt"] >= 1):
            self.archetype = "ANCIENT"
        else:
            self.archetype = "ECON_SURVIVAL"

    def _card_quality(self, c: Mapping[str, Any], stats: dict[str, Any], ante: int) -> float:
        """Scalar quality of a playing card for keeping/cloning (higher = better engine card)."""
        if c.get("face_down"):
            return 0.0
        rank = _card_rank(c)
        suit = _card_suit(c)
        enh = _card_enh(c)
        seal = _card_seal(c)
        ed = _card_ed(c)

        # Protect 6s when Perkeo is still hunting Cryptid!
        perkeo_needs_cryptid = (
            "j_perkeo" in stats["j_set"]
            and "c_cryptid" not in stats["cons_keys"]
            and stats["six_cnt"] <= 8
        )
        if perkeo_needs_cryptid and rank == "6":
            return 55.0

        s = 0.0
        if rank == "King":
            s += 32.0
        elif rank == "Queen":
            s += 30.0 if "j_triboulet" in stats["j_set"] else (16.0 if "j_shoot_the_moon" in stats["j_set"] else 8.0)
        elif rank == "Jack":
            s += 4.0
        elif rank == "9" and "j_cloud_9" in stats["j_set"] and ante <= 7:
            s += 14.0

        if suit == self.target_suit:
            s += 7.0
            if rank == "King" or (rank == "Queen" and "j_triboulet" in stats["j_set"]):
                s += 6.0

        # Seals: Purple is viral early; Red Seal is #1 endgame!
        if seal == "Red":
            s += 68.0 if (rank == "King" or (rank == "Queen" and "j_triboulet" in stats["j_set"])) else 48.0
        elif seal == "Purple":
            if stats["purple_seals"] < 3 and stats["rs_kings"] == 0 and ante <= 10:
                s += 58.0  # Viral early Tarot printer!
            else:
                s += 34.0 if (stats["purple_seals"] < 5 and ante <= 12) else 14.0
        elif seal == "Blue":
            s += 28.0 if (stats["blue_seals"] <= 2 and ante <= 10) else 10.0
        elif seal == "Gold":
            s += 14.0 if ante <= 8 else 6.0

        # Enhancements (sharpen Endless DNA/Death targets: Steel King for Baron, Glass King of target_suit for Triboulet/Idol!)
        if enh == "m_steel":
            s += 58.0 if (self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID") or "j_baron" in stats["j_set"]) else 20.0
        elif enh == "m_gold":
            s += 28.0 if (ante <= 12 and not (self.archetype == "IDOL_TRIB" and ante >= 9)) else 14.0
        elif enh == "m_glass":
            if self.archetype in ("IDOL_TRIB", "PHOTOCHAD", "BLOODSTONE", "ANCIENT"):
                s += 64.0 if (rank == "King" and suit == self.target_suit) else 52.0
            else:
                s += 18.0
        elif enh == "m_lucky":
            s += 7.0 if "j_lucky_cat" in stats["j_set"] else 3.0
        elif enh == "m_mult" or enh == "m_bonus":
            s += 2.0
        elif enh == "m_stone":
            s -= 4.0

        # Editions
        if ed == "polychrome":
            s += 36.0 if self.archetype in ("IDOL_TRIB", "PHOTOCHAD", "BLOODSTONE", "ANCIENT") else 12.0
        elif ed == "holo":
            s += 5.0
        elif ed == "foil":
            s += 4.0

        return s

    def _estimate_board_log10(
        self,
        pv: Mapping[str, Any],
        stats: dict[str, Any],
        test_jokers: Sequence[Mapping[str, Any]] | None = None,
    ) -> float:
        """Realistic conservative estimate of our REPEATABLE 1-hand log10 score (strictly from visible deck+jokers).

        Uses median-rank repeatable hands (Pair, Two Pair, median-rank Flush scaled by suit density,
        expected King count for Baron) so we NEVER overestimate a naked board by pretending we draw
        an A-A-A-K-K Full House every hand!
        """
        deck = pv.get("deck") or []
        jokers = list(test_jokers) if test_jokers is not None else list(pv.get("jokers") or [])
        hand_size = int((pv.get("game") or {}).get("hand_size", 8) or 8)
        if not deck:
            return 1.8

        j_keys = [_joker_key(j) for j in jokers]
        j_set = set(j_keys)
        if ("j_blueprint" in j_set or "j_brainstorm" in j_set) and len(jokers) >= 2 and not any(j.get("face_down") for j in jokers):
            prio_copy = [
                "j_baron", "j_triboulet", "j_idol", "j_photograph", "j_sock_and_buskin",
                "j_hanging_chad", "j_mime", "j_bloodstone", "j_ancient", "j_cavendish",
                "j_hologram", "j_constellation", "j_card_sharp", "j_blackboard",
                "j_acrobat", "j_duo", "j_trio", "j_family", "j_yorick", "j_caino",
                "j_stuntman", "j_gros_michel", "j_half", "j_abstract",
            ]
            t_idx = None
            for pk in prio_copy:
                for i, k in enumerate(j_keys):
                    if k == pk and not jokers[i].get("debuff"):
                        t_idx = i
                        break
                if t_idx is not None:
                    break
            if t_idx is not None:
                bps = [i for i, k in enumerate(j_keys) if k == "j_blueprint" and not jokers[i].get("debuff")]
                ord_c = self._build_copy_order(jokers, t_idx, [t_idx] * len(bps))
                jokers = [jokers[i] for i in ord_c]

        best_l10 = 1.6
        non_stone = [c for c in deck if c.get("key") != "m_stone"]
        if not non_stone:
            return 1.8
        n_deck = max(1, len(deck))

        # Representative dummy held cards (for Blackboard/Raised Fist/Baron realism: pick mixed suits!)
        def sample_held(exclude_ids: set[int], k: int = 5) -> list[Mapping[str, Any]]:
            rem = [c for idx, c in enumerate(non_stone) if idx not in exclude_ids]
            # Spread across list so held has realistic mix of suits (not all Spades!)
            if len(rem) <= k:
                return rem
            step = max(1, len(rem) // k)
            return [rem[i * step] for i in range(k)]

        # 1. Held-in-hand Baron / Mime / Steel (expected kings in hand, including +copier_cnt bonus hand size from Discard-before-DNA Hand 1!)
        if "j_baron" in j_set or "j_mime" in j_set or stats.get("steel_cards", 0) >= 4:
            kings = [c for c in non_stone if c.get("rank") == "King" or c.get("key") == "m_steel"]
            k_frac = len(kings) / n_deck
            dna_extra_hs = (stats["copier_cnt"] if ("j_dna" in j_set and "j_baron" in j_set and "j_mime" in j_set and k_frac >= 0.25) else 0)
            eff_hs = hand_size + dna_extra_hs
            # Realistic held count after Discard-before-DNA
            n_held = min(len(kings) + dna_extra_hs, max(0, min(eff_hs - 1, int(math.floor((eff_hs - 1) * min(0.96, k_frac * 1.48))))))
            if n_held >= 1:
                kings_sorted = sorted(kings, key=lambda c: (c.get("seal") == "Red", c.get("key") == "m_steel", c.get("rank") == "King"), reverse=True)
                # Add +dna_extra_hs copies of our best King (which DNA adds directly into hand!)
                if dna_extra_hs > 0 and kings_sorted:
                    kings_pool = [kings_sorted[0]] * dna_extra_hs + kings_sorted
                else:
                    kings_pool = kings_sorted
                start_i = min(max(0, (len(kings_pool) - n_held) // 3), max(0, len(kings_pool) - n_held))
                held = kings_pool[start_i : start_i + n_held]
                played = [non_stone[0]]
                _, _, l10 = eval_visible_play_log10(played, held, jokers, pv, conservative_rng=True, assume_combat_triggers=True)
                best_l10 = max(best_l10, l10)

        by_suit: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
        by_rank: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
        for idx, c in enumerate(non_stone):
            by_suit.setdefault(str(c.get("suit") or ""), []).append((idx, c))
            by_rank.setdefault(str(c.get("rank") or ""), []).append((idx, c))

        # 2. Repeatable Pair (Face pair if >= 10 faces in deck, else mid-rank pair!)
        face_pair_cands = [by_rank[r] for r in ("King", "Queen", "Jack") if len(by_rank.get(r, [])) >= 2]
        mid_pair_cands = [cards for r, cards in by_rank.items() if len(cards) >= 2 and r not in ("King", "Queen", "Jack")]
        for grp in (face_pair_cands[:1] + mid_pair_cands[:1]):
            p_idxs = {grp[0][0], grp[1][0]}
            p_cards = [grp[0][1], grp[1][1]]
            _, _, l10 = eval_visible_play_log10(p_cards, sample_held(p_idxs, 5), jokers, pv, conservative_rng=True, assume_combat_triggers=True)
            best_l10 = max(best_l10, l10)

        # 3. Repeatable Two Pair (when >= 2 distinct pairs exist, slight reliability discount on unfixed deck)
        if len(by_rank) >= 2:
            top2 = sorted(by_rank.values(), key=len, reverse=True)
            if len(top2[0]) >= 2 and len(top2[1]) >= 2:
                tp_idxs = {top2[0][0][0], top2[0][1][0], top2[1][0][0], top2[1][1][0]}
                tp_cards = [top2[0][0][1], top2[0][1][1], top2[1][0][1], top2[1][1][1]]
                _, _, l10 = eval_visible_play_log10(tp_cards, sample_held(tp_idxs, 4), jokers, pv, conservative_rng=True, assume_combat_triggers=True)
                best_l10 = max(best_l10, l10 - 0.08)

        # 4. Repeatable Flush / Flush Five (discount heavily on unfixed 4-suit deck!)
        for su, pairs in by_suit.items():
            s_frac = len(pairs) / n_deck
            if len(pairs) >= 5 and s_frac >= 0.24:
                s_sorted = sorted(
                    pairs,
                    key=lambda ic: (
                        ic[1].get("rank") == "King",
                        ic[1].get("seal") == "Red",
                        ic[1].get("key") == "m_glass",
                        _card_ed(ic[1]) == "polychrome",
                        RANK_VAL.get(str(ic[1].get("rank") or ""), 0),
                    ),
                    reverse=True,
                )
                offset = max(0, (len(s_sorted) - 5) // 2) if s_frac < 0.45 else 0
                pick5 = s_sorted[offset : offset + 5]
                p_idxs = {ic[0] for ic in pick5}
                p_cards = [ic[1] for ic in pick5]
                _, _, l10 = eval_visible_play_log10(p_cards, sample_held(p_idxs, 3), jokers, pv, conservative_rng=True, assume_combat_triggers=True)
                reliability_pen = 0.0 if s_frac >= 0.48 else (0.12 if s_frac >= 0.34 else 0.24)
                best_l10 = max(best_l10, l10 - reliability_pen)

        # 5. Repeatable 4oK / 5oK / Flush Five (ONLY when deck actually has high rank density!)
        for rk, pairs in by_rank.items():
            n_r = len(pairs)
            r_frac = n_r / n_deck
            if n_r >= 10 and r_frac >= 0.28:
                k = 5
            elif n_r >= 7 and r_frac >= 0.16:
                k = 4
            else:
                continue
            r_sorted = sorted(
                pairs,
                key=lambda ic: (ic[1].get("seal") == "Red", ic[1].get("key") == "m_glass", _card_ed(ic[1]) == "polychrome"),
                reverse=True,
            )[:k]
            p_idxs = {ic[0] for ic in r_sorted}
            p_cards = [ic[1] for ic in r_sorted]
            _, _, l10 = eval_visible_play_log10(p_cards, sample_held(p_idxs, 3), jokers, pv, conservative_rng=True, assume_combat_triggers=True)
            best_l10 = max(best_l10, l10 - (0.0 if r_frac >= 0.35 else 0.12))

        return best_l10

    def _upcoming_boss_info(self, pv: Mapping[str, Any]) -> tuple[str, float]:
        blinds = pv.get("blinds") or {}
        boss = blinds.get("Boss") or {}
        b_key = str(boss.get("key") or "")
        chips = _safe_float(boss.get("chips"), 600.0)
        return b_key, chips

    def _is_scoring_safe(self, pv: Mapping[str, Any], stats: dict[str, Any], ante: int) -> tuple[bool, float, float]:
        """Return `(scoring_safe, board_l10, boss_l10)` using realistic repeatable 1-hand power."""
        board_l10 = self._estimate_board_log10(pv, stats)
        boss_key, boss_chips = self._upcoming_boss_info(pv)
        boss_l10 = math.log10(max(1.0, boss_chips)) if not math.isnan(boss_chips) else 309.0
        # Account for boss-specific effective scoring penalties in Endless (Ante 9+ only so v2's proven 43% A1-8 WR stays intact!)
        if ante >= 9:
            if boss_key == "bl_flint":
                board_l10 -= 0.45
            elif boss_key == "bl_pillar":
                board_l10 -= 0.20
            elif boss_key == "bl_needle":
                board_l10 -= 0.25
            elif boss_key == "bl_water" and self.archetype in ("IDOL_TRIB", "BLOODSTONE"):
                board_l10 -= 0.20
        # Exclude flaky/weak early commons from counting as reliable carries past Ante 1!
        flaky = {
            "j_shoot_the_moon", "j_wrathful_joker", "j_greedy_joker", "j_lusty_joker",
            "j_gluttenous_joker", "j_flower_pot", "j_order", "j_runner", "j_raised_fist",
            "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
            "j_sly", "j_wily", "j_clever", "j_crafty", "j_devious", "j_misprint",
            "j_even_steven", "j_odd_todd", "j_scholar", "j_walkie_talkie",
        }
        n_scoring = max(0, len(stats["j_keys"]) - stats["econ_cnt"])
        n_reliable = sum(1 for k in stats["j_keys"] if k not in flaky and k not in {
            "j_mail", "j_ticket", "j_trading", "j_egg", "j_gift", "j_rocket",
            "j_cloud_9", "j_to_the_moon", "j_reserved_parking", "j_business",
            "j_golden", "j_chaos", "j_delayed_grat", "j_faceless", "j_hallucination",
            "j_cartomancer", "j_certificate", "j_sixth_sense", "j_ring_master",
            "j_diet_cola", "j_burglar", "j_dna", "j_burnt", "j_midas_mask",
            "j_perkeo", "j_invisible", "j_luchador",
        })
        if ante == 1:
            req_l10 = math.log10(1350.0) - 0.20
            return (n_scoring >= 1 and board_l10 >= req_l10), board_l10, boss_l10
        if ante == 2:
            if stats["stake"] >= 3:
                req_l10 = math.log10(max(boss_chips * 1.60, 3600.0)) - 0.14
            else:
                req_l10 = math.log10(max(boss_chips * 1.45, 2800.0)) - 0.16
            return ((n_reliable >= 2 or board_l10 >= math.log10(4200.0)) and board_l10 >= req_l10), board_l10, boss_l10
        if ante <= 7:
            stake_mult = 1.50 if stats["stake"] >= 3 else 1.38
            req_l10 = math.log10(max(1.0, boss_chips * stake_mult)) - (0.13 if stats["stake"] >= 3 else 0.14)
            is_exp_arch = self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID", "IDOL_TRIB", "PHOTOCHAD", "BLOODSTONE")
            need_xm = 2 if (ante >= 5 and not is_exp_arch) else (1 if ante >= 4 else 0)
            has_x_or_crush = (stats["xmult_cnt"] >= need_xm) or (is_exp_arch and board_l10 >= boss_l10 + 0.05) or (board_l10 >= boss_l10 + 0.16)
            hands_pv = pv.get("hands") or {}
            max_hlv = max((int((hands_pv.get(h) or {}).get("level", 1) or 1) for h in ("Pair", "High Card", "Flush", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind", "Flush Five")), default=1)
            has_mult_base = (
                (ante < 4)
                or stats["has_plus_mult"]
                or max_hlv >= 5
                or is_exp_arch
                or board_l10 >= boss_l10 + 0.25
            )
            return (n_reliable >= 2 and has_x_or_crush and has_mult_base and board_l10 >= req_l10), board_l10, boss_l10
        if ante == 8:
            req_l10 = boss_l10 - 0.12
            return (board_l10 >= req_l10), board_l10, boss_l10
        req_l10 = boss_l10 - 0.15
        return (board_l10 >= req_l10), board_l10, boss_l10

    def _next_blind_target(self, pv: Mapping[str, Any]) -> tuple[str, str, float, str]:
        """Return `(slot_name, blind_key, chips, skip_tag)` for the blind currently on deck."""
        game = pv.get("game") or {}
        blinds = pv.get("blinds") or {}
        slot = str(game.get("blind_on_deck") or "Small")
        info = blinds.get(slot) or {}
        b_key = str(info.get("key") or "")
        raw_chips = info.get("chips")
        if isinstance(raw_chips, float) and math.isnan(raw_chips):
            chips = float("nan")
        else:
            chips = _safe_float(raw_chips, 300.0)
        tag = str(info.get("tag") or "")
        return slot, b_key, chips, tag

    def _can_serpent_engine(self, pv: Mapping[str, Any], stats: dict[str, Any], ante: int) -> bool:
        """True if our board is a Baron+Mime Serpent engine (with or without Burglar)."""
        j_set = stats["j_set"]
        if "j_baron" not in j_set or "j_mime" not in j_set:
            return False
        if stats["copier_cnt"] == 0 and "j_burglar" not in j_set:
            return False
        if stats["king_cnt"] < 10:
            return False
        return ante >= 10

    def _is_serpent_combat(self, pv: Mapping[str, Any], stats: dict[str, Any], ante: int) -> bool:
        blind = pv.get("blind") or {}
        if blind.get("key") != "bl_serpent" or blind.get("disabled"):
            return False
        return "j_baron" in stats["j_set"] and "j_mime" in stats["j_set"] and stats["king_cnt"] >= 8

    # ------------------------------------------------------------------
    # Dynamic Joker Reordering (Primitive or Macro, Strictly Verified)
    # ------------------------------------------------------------------

    def _joker_reorder_action(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        target_order: list[int],
        sig: str,
        note: str,
    ) -> TeacherDecision | None:
        jokers = pv.get("jokers") or []
        n = len(jokers)
        if n < 2 or len(target_order) != n or target_order == list(range(n)):
            return None
        if self.consecutive_reorders >= 10:
            return None
        if sig == self.last_joker_order_sig:
            return None
        if not any(isinstance(a, (act.SwapJokersLeft, act.SwapJokersRight)) for a in legal_actions):
            return None
        if any(j.get("face_down") for j in jokers):
            return None  # Amber Acorn

        # Check if a single adjacent swap suffices
        diffs = [i for i in range(n) if target_order[i] != i]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and target_order[diffs[0]] == diffs[1]:
            self.last_joker_order_sig = sig
            return TeacherDecision("swap_joker", {"index": diffs[0], "direction": "right"}, note)

        if self.use_macros:
            self.last_joker_order_sig = sig
            return TeacherDecision("reorder_jokers", {"order": target_order}, note)

        # Primitive fallback: emit first swap toward target_order
        for slot, desired_idx in enumerate(target_order):
            if desired_idx != slot:
                # Move desired_idx left by 1
                if desired_idx > slot:
                    return TeacherDecision("swap_joker", {"index": desired_idx, "direction": "left"}, note)
        return None

    def _build_copy_order(
        self,
        jokers: Sequence[Mapping[str, Any]],
        slot0_target: int | None,
        bp_targets: Sequence[int],
    ) -> list[int]:
        """Build 0-based permutation placing Brainstorm copies on slot0_target and Blueprints immediately left of targets."""
        n = len(jokers)
        keys = [_joker_key(j) for j in jokers]
        bps = [i for i, k in enumerate(keys) if k == "j_blueprint" and not jokers[i].get("debuff")]
        bss = [i for i, k in enumerate(keys) if k == "j_brainstorm" and not jokers[i].get("debuff")]
        copies = set(bps) | set(bss)
        others = [i for i in range(n) if i not in copies]

        bp_for: dict[int, list[int]] = {}
        bp_q = list(bps)
        for t in bp_targets:
            if bp_q and t in others:
                bp_for.setdefault(t, []).append(bp_q.pop(0))

        placed: list[int] = []
        used: set[int] = set()

        if slot0_target is not None and slot0_target in others:
            # Blueprint(s) copying slot0_target go at index 0 -> Brainstorm ALSO copies Blueprint -> slot0_target!
            for bp in bp_for.get(slot0_target, []):
                placed.append(bp)
                used.add(bp)
            placed.append(slot0_target)
            used.add(slot0_target)

        # Sort remaining non-copy jokers: +Chips/+Mult before xMult
        def noncopy_key(idx: int) -> tuple[int, float]:
            k = keys[idx]
            ab = jokers[idx].get("ability") or {}
            ed = _joker_ed(jokers[idx])
            xm = _safe_float(ab.get("x_mult"), 1.0)
            is_xm = xm > 1.0 or ed == "polychrome" or k in {
                "j_baron", "j_photograph", "j_triboulet", "j_idol", "j_cavendish",
                "j_bloodstone", "j_ancient", "j_blackboard", "j_acrobat",
                "j_card_sharp", "j_campfire", "j_hologram", "j_constellation",
                "j_yorick", "j_caino", "j_duo", "j_trio", "j_family", "j_order",
                "j_tribe", "j_drivers_license", "j_baseball", "j_stencil",
            }
            return (1 if is_xm else 0, xm)

        for idx in sorted(others, key=noncopy_key):
            if idx in used:
                continue
            for bp in bp_for.get(idx, []):
                placed.append(bp)
                used.add(bp)
            placed.append(idx)
            used.add(idx)

        for bp in bp_q:
            if bp not in used:
                placed.append(bp)
                used.add(bp)
        for bs in bss:
            if bs not in used:
                placed.append(bs)
                used.add(bs)

        # Append any remaining untouched indices defensively
        for i in range(n):
            if i not in used:
                placed.append(i)
        return placed

    def _order_copies_noop(self, pv: Mapping[str, Any]) -> list[int] | None:
        """Park ALL Blueprint/Brainstorm copies onto ZERO-effect positions for Serpent dig-hand suppression!

        In vanilla Balatro:
        - `j_brainstorm` at slot 0 copies itself -> NOOP!
        - `j_blueprint` at the rightmost slot (nothing to its right!) -> NOOP!
        This lets even a pure `[Baron, Mime, Blueprint, Brainstorm]` board dig 10+ Serpent hands without clearing early!
        """
        jokers = pv.get("jokers") or []
        n = len(jokers)
        if n < 2 or any(j.get("face_down") for j in jokers):
            return None
        keys = [_joker_key(j) for j in jokers]
        bps = [i for i, k in enumerate(keys) if k == "j_blueprint" and not jokers[i].get("debuff")]
        bss = [i for i, k in enumerate(keys) if k == "j_brainstorm" and not jokers[i].get("debuff")]
        if not bps and not bss:
            return None
        others = [i for i in range(n) if i not in bps and i not in bss]
        # Place Brainstorms at slot 0 (copying themselves = NOOP!), then non-copiers, then Blueprints at the far right (copying nothing = NOOP!)
        order = bss + others + bps
        return order if order != list(range(n)) else None

    def _order_all_copies_on(self, pv: Mapping[str, Any], target_keys: Sequence[str]) -> list[int] | None:
        jokers = pv.get("jokers") or []
        if len(jokers) < 2 or any(j.get("face_down") for j in jokers):
            return None
        keys = [_joker_key(j) for j in jokers]
        bps = [i for i, k in enumerate(keys) if k == "j_blueprint" and not jokers[i].get("debuff")]
        bss = [i for i, k in enumerate(keys) if k == "j_brainstorm" and not jokers[i].get("debuff")]
        if not bps and not bss:
            return None
        t_idx = None
        for tk in target_keys:
            for i, k in enumerate(keys):
                if k == tk and not jokers[i].get("debuff"):
                    t_idx = i
                    break
            if t_idx is not None:
                break
        if t_idx is None:
            return None
        order = self._build_copy_order(jokers, t_idx, [t_idx] * len(bps))
        return order if order != list(range(len(jokers))) else None

    def _optimal_scoring_joker_order(
        self,
        pv: Mapping[str, Any],
        played: Sequence[Mapping[str, Any]],
        held: Sequence[Mapping[str, Any]],
    ) -> tuple[list[int] | None, float]:
        """Find provably optimal Joker permutation via exact visible analytical scoring!"""
        jokers = pv.get("jokers") or []
        n = len(jokers)
        if n < 2 or any(j.get("face_down") for j in jokers):
            _, _, cur_l10 = eval_visible_play_log10(played, held, jokers, pv)
            return None, cur_l10

        _, _, cur_l10 = eval_visible_play_log10(played, held, jokers, pv)
        keys = [_joker_key(j) for j in jokers]
        bps = [i for i, k in enumerate(keys) if k == "j_blueprint" and not jokers[i].get("debuff")]
        bss = [i for i, k in enumerate(keys) if k == "j_brainstorm" and not jokers[i].get("debuff")]

        candidates: list[list[int]] = []
        if not bps and not bss:
            # Simple +Chips/+Mult before xMult check
            base_ord = self._build_copy_order(jokers, None, [])
            if base_ord != list(range(n)):
                candidates.append(base_ord)
        else:
            # Deduplicate copy-eligible targets by (key, x_mult, mult) so search is tiny (<16 combos!)
            seen_sig: set[tuple[str, float, float]] = set()
            eligible: list[int] = []
            for i, j in enumerate(jokers):
                k = keys[i]
                if k in COPY_JOKERS or k in INCOMPATIBLE_COPY_JOKERS or j.get("debuff"):
                    continue
                ab = j.get("ability") or {}
                sig = (k, round(_safe_float(ab.get("x_mult"), 1.0), 2), round(_safe_float(ab.get("mult"), 0.0), 1))
                if sig not in seen_sig:
                    seen_sig.add(sig)
                    eligible.append(i)
            # Limit eligible targets to top 5 scoring candidates
            if len(eligible) > 5:
                priority_set = {
                    "j_baron", "j_mime", "j_triboulet", "j_idol", "j_sock_and_buskin",
                    "j_photograph", "j_hanging_chad", "j_dusk", "j_hack", "j_selzer",
                    "j_bloodstone", "j_ancient", "j_cavendish", "j_hologram",
                    "j_constellation", "j_card_sharp", "j_blackboard", "j_acrobat",
                }
                eligible = sorted(eligible, key=lambda i: (keys[i] in priority_set, _safe_float((jokers[i].get("ability") or {}).get("x_mult"), 1.0)), reverse=True)[:5]

            if eligible:
                # Enumerate (slot0_target, sorted multiset of bp_targets)
                s0_opts = eligible if bss else [None]
                bp_combos = list(itertools.combinations_with_replacement(eligible, len(bps))) if bps else [()]
                for s0 in s0_opts:
                    for bpc in bp_combos:
                        ord_c = self._build_copy_order(jokers, s0, bpc)
                        candidates.append(ord_c)

        best_ord: list[int] | None = None
        best_l10 = cur_l10
        seen_ords: set[tuple[int, ...]] = {tuple(range(n))}
        for ord_c in candidates:
            t_ord = tuple(ord_c)
            if t_ord in seen_ords:
                continue
            seen_ords.add(t_ord)
            perm_j = [jokers[i] for i in ord_c]
            _, _, l10 = eval_visible_play_log10(played, held, perm_j, pv)
            if l10 > best_l10 + 0.01:  # strictly > ~2.3% better
                best_l10 = l10
                best_ord = ord_c

        return best_ord, best_l10

    # ------------------------------------------------------------------
    # Phase 1: Blind Select (Boss Scouting, Retcon, Skip-to-Serpent, Burglar)
    # ------------------------------------------------------------------

    def _act_blind_select(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        stats: dict[str, Any],
        ante: int,
    ) -> TeacherDecision:
        game = pv.get("game") or {}
        dollars = int(game.get("dollars", 0) or 0)
        slot, b_key, blind_chips, skip_tag = self._next_blind_target(pv)
        boss_key, boss_chips = self._upcoming_boss_info(pv)
        j_set = stats["j_set"]
        vouchers = stats["vouchers"]
        tags = list(pv.get("tags") or [])
        double_tags = tags.count("tag_double")

        can_reroll_boss = act.RerollBoss() in legal_actions
        can_skip = act.SkipBlind() in legal_actions

        # 1. Counter lethal Bosses (The Plant for face builds, The Water/Needle/Eye/Ox when risky)
        face_dependent = bool(
            j_set & {"j_baron", "j_photograph", "j_triboulet", "j_sock_and_buskin", "j_smiley", "j_scary_face"}
        ) or self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID", "IDOL_TRIB", "PHOTOCHAD")

        if can_reroll_boss and self.boss_rerolls_this_ante < 28:
            # Always reroll The Plant if face-dependent, OR The Psychic if Baron+Mime in Endless (forces 5-card play = -4 held Kings = -1e8 score!)
            if boss_key == "bl_plant" and face_dependent:
                self.boss_rerolls_this_ante += 1
                return TeacherDecision("reroll_boss", {}, f"A{ante} Reroll The Plant to save face-card engine")
            if boss_key == "bl_psychic" and "j_baron" in j_set and "j_mime" in j_set and ante >= 11:
                self.boss_rerolls_this_ante += 1
                return TeacherDecision("reroll_boss", {}, f"A{ante} Reroll The Psychic to protect Baron+Mime hand size")

            # Reroll suit-debuff boss matching our target suit if Idol/Bloodstone/Flush Five!
            suit_boss_map = {"Spades": "bl_goad", "Hearts": "bl_head", "Diamonds": "bl_window", "Clubs": "bl_club"}
            if boss_key == suit_boss_map.get(self.target_suit) and self.archetype in ("IDOL_TRIB", "BLOODSTONE"):
                self.boss_rerolls_this_ante += 1
                return TeacherDecision("reroll_boss", {}, f"A{ante} Reroll suit-debuff boss {boss_key}")

            # Retcon Serpent Hunt! (Non-finisher Bosses only! Finisher bosses can NEVER roll Serpent!)
            # CRITICAL VANILLA RULE: Once beaten, The Serpent leaves the Boss pool until ~22 other bosses rotate!
            # NEVER waste Retcon cash/Serpent pool slot on a Boss we ALREADY comfortably beat — ONLY hunt Serpent
            # when we NEED Serpent to survive OR when Burglar + Copiers + $240+ is ready for a 1e50-1e308 mega-nuke!
            if (
                "v_retcon" in vouchers
                and slot == "Boss"
                and boss_key not in FINISHER_BOSSES
                and boss_key != "bl_serpent"
                and self._can_serpent_engine(pv, stats, ante)
                and dollars >= 10
            ):
                board_l10 = self._estimate_board_log10(pv, stats)
                target_l10 = math.log10(max(1.0, boss_chips)) if not math.isnan(boss_chips) else 309.0
                need_serpent = board_l10 < target_l10 + 0.15
                burglar_mega_nuke = ("j_burglar" in j_set and stats["copier_cnt"] >= 1 and dollars >= 240 and ante >= 14 and stats["king_cnt"] >= 16)
                if need_serpent or burglar_mega_nuke:
                    self.boss_rerolls_this_ante += 1
                    return TeacherDecision("reroll_boss", {}, f"A{ante} Retcon hunting The Serpent for Baron+Mime mega-hand")

            # Reroll Violet Vessel or Verdant Leaf on Finisher Ante if dangerous
            if boss_key in ("bl_final_vessel", "bl_final_leaf") and slot == "Boss" and self.boss_rerolls_this_ante < 3:
                board_l10 = self._estimate_board_log10(pv, stats)
                target_l10 = math.log10(max(1.0, boss_chips)) if not math.isnan(boss_chips) else 309.0
                if boss_key == "bl_final_vessel" and (board_l10 < target_l10 + (0.18 if dollars >= 20 else -0.05)):
                    self.boss_rerolls_this_ante += 1
                    return TeacherDecision("reroll_boss", {}, f"A{ante} Reroll Violet Vessel")
                if boss_key == "bl_final_leaf":
                    _, weak_v = self._weakest_sellable_joker(pv, stats, ante, allow_negative=True)
                    if weak_v >= 100.0:
                        self.boss_rerolls_this_ante += 1
                        return TeacherDecision("reroll_boss", {}, f"A{ante} Reroll Verdant Leaf to protect all core jokers")

        # 2. Skip-Blind Policy (Default NEVER skip; high-EV DrSpectred + Red/Black/Gold Stake exceptions!)
        if can_skip and slot in ("Small", "Big"):
            # Exception A: Ante 1 Investment Tag ($25 jumpstart! Huge on ALL stakes!)
            if ante == 1 and skip_tag == "tag_investment":
                return TeacherDecision("skip_blind", {}, f"A1 Skip {slot} for $25 Investment Tag econ jumpstart")
            # Exception A2: On Red+ Stake (stake >= 2), Small Blind gives $0 base reward!
            # Skip Ante 1 Small Blind ONLY for guaranteed immediate value tags (Coupon/Holo/Polychrome) — NOT Uncommon/Rare which leave 0 jokers on A1 Boss!
            if ante == 1 and slot == "Small" and stats["stake"] >= 2 and skip_tag in ("tag_coupon", "tag_holo", "tag_polychrome"):
                return TeacherDecision("skip_blind", {}, f"A1 Red+ Stake ($0 Small Blind): Skip for {skip_tag}")

            # Exception B: Stacked Diet Cola Double Tags on Voucher Tag (aggressive Retcon/Antimatter hunt from Ante 4+!)
            missing_s_vouchers = len({"v_retcon", "v_antimatter", "v_overstock_plus", "v_palette", "v_nacho_tong"} - vouchers)
            if skip_tag == "tag_voucher" and double_tags >= 2 and missing_s_vouchers >= 2:
                return TeacherDecision("skip_blind", {}, f"A{ante} Cash {double_tags} Double Tags on Voucher Tag")
            if skip_tag == "tag_voucher" and double_tags >= 1 and ("v_retcon" not in vouchers or "v_antimatter" not in vouchers) and ante >= 4:
                return TeacherDecision("skip_blind", {}, f"A{ante} Cash Double Tag on Voucher Tag hunting Retcon/Antimatter")
            if skip_tag == "tag_negative" and double_tags >= 3 and ante >= 10:
                return TeacherDecision("skip_blind", {}, f"A{ante} Cash {double_tags} Double Tags on Negative Tag")
            if skip_tag == "tag_juggle" and double_tags >= 1 and self._can_serpent_engine(pv, stats, ante) and ante >= 14:
                return TeacherDecision("skip_blind", {}, f"A{ante} Cash Double Tags on Juggle Tag for giant hand")

            # Exception C: Skip-to-Serpent Ladder (Antes 13-31 non-finisher Antes whenever Small/Big is risky or unbeatable!)
            if (
                ante >= 13
                and ante % 8 != 0  # NEVER skip on Finisher Antes (16, 24, 32) because Boss cannot be Serpent!
                and "v_retcon" in vouchers
                and self._can_serpent_engine(pv, stats, ante)
                and dollars >= 10
                and not math.isnan(blind_chips)
            ):
                board_l10 = self._estimate_board_log10(pv, stats)
                target_l10 = math.log10(max(1.0, blind_chips))
                # Guaranteed death on Small/Big (< target - 0.45): ALWAYS skip to Serpent if dollars >= $10
                # Marginal/unbeatable Small/Big (< target + 0.10): skip cleanly when dollars >= $35 (never skip easy Small/Big shops that hold Blueprint/Burglar + DNA Kings!)
                if (board_l10 < target_l10 - 0.45) or (dollars >= 35 and board_l10 < target_l10 + 0.10):
                    return TeacherDecision("skip_blind", {}, f"A{ante} Skip-to-Serpent ({slot} target 1e{target_l10:.1f} vs board 1e{board_l10:.1f})")

        # 3. Pre-Blind Copier Shift: copy Burglar (or Certificate/Cartomancer) BEFORE SelectBlind!
        if "j_burglar" in j_set:
            ord_b = self._order_all_copies_on(pv, ["j_burglar"])
            if ord_b:
                dec = self._joker_reorder_action(pv, legal_actions, ord_b, f"BURG:{ord_b}", f"A{ante} Copy Burglar before blind entry")
                if dec:
                    return dec
        elif "j_cartomancer" in j_set and stats["free_cons_slots"] >= 1:
            ord_c = self._order_all_copies_on(pv, ["j_cartomancer"])
            if ord_c:
                dec = self._joker_reorder_action(pv, legal_actions, ord_c, f"CART:{ord_c}", f"A{ante} Copy Cartomancer before blind entry")
                if dec:
                    return dec
        elif "j_certificate" in j_set and ante <= 8 and stats["red_seals"] < 2:
            ord_c = self._order_all_copies_on(pv, ["j_certificate"])
            if ord_c:
                dec = self._joker_reorder_action(pv, legal_actions, ord_c, f"CERT:{ord_c}", f"A{ante} Copy Certificate before blind entry")
                if dec:
                    return dec

        return TeacherDecision("select_blind", {}, f"A{ante} Select {slot} Blind")

    # ------------------------------------------------------------------
    # Phase 2: Selecting Hand (Consumables, Sixth Sense, DNA, Serpent, Discards, Play)
    # ------------------------------------------------------------------

    def _act_selecting_hand(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        stats: dict[str, Any],
        ante: int,
    ) -> TeacherDecision:
        hand = pv.get("hand") or []
        raw_jokers = pv.get("jokers") or []
        jokers = self._effective_jokers(pv)
        cons = pv.get("consumables") or []
        game = pv.get("game") or {}
        cur = pv.get("current_round") or {}
        blind = pv.get("blind") or {}

        hands_left = int(cur.get("hands_left", 1) or 1)
        hands_played = int(cur.get("hands_played", 0) or 0)
        discards_left = int(cur.get("discards_left", 0) or 0)
        discards_used = int(cur.get("discards_used", 0) or 0)
        dollars = int(game.get("dollars", 0) or 0)
        boss_key = str(blind.get("key") or "") if not blind.get("disabled") else ""

        raw_chips = game.get("chips", 0)
        raw_target = blind.get("chips", 300)
        target_is_nan = isinstance(raw_target, float) and math.isnan(raw_target)
        score_now = 0.0 if (isinstance(raw_chips, float) and math.isnan(raw_chips)) else _safe_float(raw_chips, 0.0)
        target = NANEINF_FLOAT if target_is_nan else _safe_float(raw_target, 300.0)
        remaining = max(0.0, target - score_now)

        j_set = stats["j_set"]
        forced = [i for i, c in enumerate(hand) if c.get("forced")]
        serpent_combat = self._is_serpent_combat(pv, stats, ante)

        # 0a. Emergency Luchador sell on dangerous Bosses (The Plant, Verdant Leaf, Violet Vessel if lethal, The Water/Needle/Psychic)
        if "j_luchador" in j_set and boss_key in ("bl_plant", "bl_psychic", "bl_final_leaf", "bl_final_vessel", "bl_needle", "bl_head", "bl_goad", "bl_window", "bl_club"):
            for i, j in enumerate(jokers):
                if _joker_key(j) == "j_luchador" and act.SellCard("jokers", i) in legal_actions:
                    return TeacherDecision("sell_card", {"area": "jokers", "index": i}, f"A{ante} Sell Luchador to disable {boss_key}")

        # 0b. Verdant Leaf (all cards debuffed until 1 joker sold) — NEVER die refusing to sell an econ joker!
        if boss_key == "bl_final_leaf" and not blind.get("disabled") and len(jokers) >= 2:
            best_deb_sc, _, _ = self._best_visible_play_now(pv, hand, jokers, boss_key, forced)
            if best_deb_sc * max(1, hands_left) < remaining * 1.1:
                # Choose least painful sellable joker (strongly prefer econ/utility over core scoring multipliers!)
                econ_pref = {"j_ticket", "j_mail", "j_trading", "j_egg", "j_gift", "j_golden", "j_rocket", "j_cloud_9", "j_to_the_moon", "j_reserved_parking", "j_business", "j_chaos", "j_hallucination", "j_cartomancer", "j_certificate", "j_dna", "j_burnt"}
                best_vi = None
                best_vscore = 1e9
                for i, j in enumerate(jokers):
                    if _stickers(j).get("eternal") or not j.get("sellable", True):
                        continue
                    if act.SellCard("jokers", i) not in legal_actions:
                        continue
                    jk = _joker_key(j)
                    jv = self._joker_value(j, pv, stats, ante, is_owned=True)
                    if jk in econ_pref:
                        jv -= 90.0  # Strongly sacrifice econ slot before core Triboulet/Baron/Photochad!
                    if jv < best_vscore:
                        best_vscore = jv
                        best_vi = i
                if best_vi is not None:
                    return TeacherDecision("sell_card", {"area": "jokers", "index": best_vi}, f"A{ante} Sell {_joker_key(jokers[best_vi])} to clear Verdant Leaf debuff!")

        # 1. Use Consumables in Hand (Cryptid nuke / Death w/ swap_hand / Hanged Man / Chariot / Devil / Justice / Strength / Hermit / Temperance)
        cons_dec = self._maybe_use_consumable_in_hand(pv, legal_actions, stats, ante, serpent_combat, hands_left, remaining)
        if cons_dec is not None:
            return cons_dec

        # 2. Sixth Sense Hand 1 (play single 6 -> spawns Spectral right into tray! Mandatory for Perkeo->Cryptid!)
        if (
            "j_sixth_sense" in j_set
            and hands_played == 0
            and hands_left >= 2
            and stats["free_cons_slots"] >= 1
            and boss_key not in ("bl_psychic", "bl_needle")
            and not serpent_combat
            and (not forced or (len(forced) == 1 and _card_rank(hand[forced[0]]) == "6"))
        ):
            # Only spend Hand 1 on Sixth Sense if Perkeo needs Cryptid OR our remaining hands comfortably clear blind!
            board_l10 = self._estimate_board_log10(pv, stats)
            rem_l10 = math.log10(max(1.0, remaining))
            perkeo_hunt = "j_perkeo" in j_set and "c_cryptid" not in stats["cons_keys"]
            safe_for_sixth = perkeo_hunt or (board_l10 + math.log10(max(1, hands_left - 1)) >= rem_l10 + 0.15)
            six_idxs = [i for i, c in enumerate(hand) if _card_rank(c) == "6" and not c.get("face_down")]
            if six_idxs and safe_for_sixth:
                best_six = min(six_idxs, key=lambda i: self._card_quality(hand[i], stats, ante))
                if not forced or best_six == forced[0]:
                    return TeacherDecision("play_hand", {"cards": [best_six]}, f"A{ante} Sixth Sense: destroy single 6 for tray Spectral")

        # 3. DNA Hand 1 cloning (non-Psychic, non-Needle, hands_left >= 2, hands_played == 0)
        # CRITICAL DR. SPECTRED MECHANIC:
        #   - On Baron+Mime (non-Serpent), DISCARD non-Kings FIRST (while len(hand) == base_hand_size),
        #     so our hand is 100% Red Seal Steel Kings BEFORE DNA expands hand size from H -> H + copiers!
        #     (Discarding AFTER DNA shrinks H + copiers right back down to H, throwing away 10,000x-1,000,000x score!)
        #   - NEVER trigger DNA Hand 1 on The Ox (bl_ox) if High Card is most_played_hand and dollars >= 25!
        ox_dna_trap = (boss_key == "bl_ox" and str(game.get("most_played_hand") or "") == "High Card" and dollars >= 25)
        should_discard_before_dna = False
        if (
            "j_dna" in j_set
            and hands_played == 0
            and not serpent_combat
            and discards_left > 0
            and any(isinstance(a, act.Discard) for a in legal_actions)
            and not forced
            and not ox_dna_trap
            and "j_baron" in j_set
            and "j_mime" in j_set
            and ante >= 10
            and stats["copier_cnt"] >= 1
        ):
            non_st_k = [
                i for i, c in enumerate(hand)
                if not (boss_key == "bl_mark" and c.get("face_down"))
                and _card_seal(c) != "Blue"
                and (
                    _card_rank(c) != "King"
                    or (_card_enh(c) != "m_steel" and _card_seal(c) != "Red" and stats["steel_kings"] >= 10 and ante >= 12)
                )
            ]
            if non_st_k:
                should_discard_before_dna = True

        if (
            "j_dna" in j_set
            and hands_played == 0
            and hands_left >= 2
            and boss_key not in ("bl_psychic", "bl_needle", "bl_mouth")
            and not ox_dna_trap
            and not should_discard_before_dna
            and hand
        ):
            board_l10 = self._estimate_board_log10(pv, stats)
            rem_l10 = math.log10(max(1.0, remaining))
            cands = forced if forced else list(range(len(hand)))
            if len(cands) >= 1 and (not forced or len(forced) == 1):
                best_i = max(cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                best_q = self._card_quality(hand[best_i], stats, ante)
                is_endless_dna_boost = (ante >= 8 and best_q >= 65.0 and bool(j_set & {"j_baron", "j_triboulet", "j_idol", "j_mime"}))
                safe_for_dna = is_endless_dna_boost or (board_l10 + math.log10(max(1, hands_left - 1)) >= rem_l10 + 0.08)
                min_q = 34.0 if stats["purple_seals"] < 4 else 45.0
                if serpent_combat:
                    # On The Serpent: ONLY fire DNA Hand 1 if cloning a King (>=62 quality) AND copying DNA won't prematurely clear the blind!
                    ord_dna = self._order_all_copies_on(pv, ["j_dna"])
                    dna_j = [raw_jokers[i] for i in ord_dna] if ord_dna else raw_jokers
                    sc_dna, _, _ = eval_visible_play_log10([hand[best_i]], [hand[i] for i in range(len(hand)) if i != best_i], dna_j, pv)
                    safe_for_dna = (best_q >= 62.0) and (sc_dna < remaining * 0.85)
                if safe_for_dna and best_q >= min_q:
                    ord_dna = self._order_all_copies_on(pv, ["j_dna"])
                    if ord_dna:
                        dec = self._joker_reorder_action(pv, legal_actions, ord_dna, f"DNA:{ord_dna}", f"A{ante} Copy DNA on Hand 1 (+{1+stats['copier_cnt']} copies to hand!)")
                        if dec:
                            return dec
                    return TeacherDecision("play_hand", {"cards": [best_i]}, f"A{ante} DNA Hand 1 clone best card")

        # 4. THE SERPENT MEGA-ENGINE (Baron + Mime + Dig-Up + Nuke!)
        if serpent_combat and hand:
            serp_dec = self._act_serpent_combat(pv, legal_actions, stats, ante, hands_left, discards_left, remaining, forced)
            if serp_dec is not None:
                return serp_dec

        # 5. Strategic Discards (Mail-In Rebate, Trading Card, Burnt Joker, Purple Seals, Archetype Digging)
        # CRITICAL DNA PROTECTION: If DNA ALREADY expanded our hand ABOVE base hand_size (e.g. 8 -> 10 or 10 -> 12),
        # NEVER discard and shrink our hand back down to base hand_size when we're holding mostly Kings!
        base_hs = int(game.get("hand_size", 8) or 8)
        dna_expanded_kings = (
            len(hand) > base_hs
            and "j_baron" in j_set
            and "j_mime" in j_set
            and sum(1 for c in hand if _card_rank(c) == "King") >= base_hs - 1
        )
        if discards_left > 0 and any(isinstance(a, act.Discard) for a in legal_actions) and hand and not dna_expanded_kings:
            disc_dec = self._choose_discard(pv, legal_actions, stats, ante, hands_left, discards_left, discards_used, remaining, forced, boss_key)
            if disc_dec is not None:
                return disc_dec

        # 6. Golden Ticket Money Hands (when hands_left >= 2, we have Golden Ticket + Gold cards, and aren't threatened!)
        # NEVER burn Gold Kings on bl_water (0 discards!) or huge Endless blinds when we need those Kings to assemble 5oK/Flush Five!
        if (
            "j_ticket" in j_set
            and hands_left >= 2
            and boss_key not in ("bl_needle", "bl_eye", "bl_mouth", "bl_tooth", "bl_water")
            and (discards_left >= 1 or remaining < 1e10)
            and ante <= 17
        ):
            gold_idxs = [
                i for i, c in enumerate(hand)
                if _card_enh(c) == "m_gold" and not c.get("debuff")
                and not ((self.archetype == "IDOL_TRIB" or "j_triboulet" in j_set) and remaining >= 1e11 and _card_rank(c) == "King")
            ]
            has_retrig_gold = any(_card_seal(hand[i]) == "Red" or ("j_hanging_chad" in j_set) or ("j_sock_and_buskin" in j_set and _card_rank(hand[i]) in FACE_RANKS) for i in gold_idxs)
            if (len(gold_idxs) >= 2 or (len(gold_idxs) >= 1 and has_retrig_gold)) and (not forced or all(f in gold_idxs for f in forced)):
                board_l10 = self._estimate_board_log10(pv, stats)
                rem_l10 = math.log10(max(1.0, remaining))
                margin_tk = 1.40 if remaining >= 1e12 else 0.35
                if board_l10 >= rem_l10 + margin_tk:
                    # Prefer playing a 5-card Gold Flush Five or Gold cards with copiers on Ticket/Sock!
                    pick_g = gold_idxs[:5]
                    if boss_key == "bl_psychic" and len(pick_g) < 5:
                        pad = [i for i in range(len(hand)) if i not in pick_g][: 5 - len(pick_g)]
                        pick_g = sorted(pick_g + pad)
                    # Check if copying Ticket/Sock makes big cash
                    ord_tk = self._order_all_copies_on(pv, ["j_ticket", "j_sock_and_buskin"])
                    if ord_tk:
                        dec = self._joker_reorder_action(pv, legal_actions, ord_tk, f"TICKET:{ord_tk}", f"A{ante} Copy Golden Ticket for money hand")
                        if dec:
                            return dec
                    return TeacherDecision("play_hand", {"cards": sorted(pick_g)}, f"A{ante} Golden Ticket money hand ({len(gold_idxs)} Gold cards)")

        # 7. Evaluate Legal Play Subsets Strictly on Visible Cards
        min_k = 5 if (boss_key == "bl_psychic" and len(hand) >= 5) else 1
        max_k = min(5, len(hand))
        candidates = self._generate_play_candidates(hand, stats, ante, min_k, max_k, forced)
        if not candidates:
            return TeacherDecision("play_hand", {"cards": forced or [0]}, "Fallback legal play")

        # Score all candidates with current jokers (fast!)
        scored: list[tuple[float, float, float, str, list[int]]] = []
        # tuple: (score_clamped, log10_score, retention_val, hand_type, sorted_subset)
        most_played = str(game.get("most_played_hand") or "")
        for sub in candidates:
            sub_list = list(sub)
            played_cards = [hand[i] for i in sub_list]
            held_cards = [hand[i] for i in range(len(hand)) if i not in sub_list]
            sc, ht, l10 = eval_visible_play_log10(played_cards, held_cards, jokers, pv)

            # Penalize breaking Glass cards unnecessarily on easy early blinds!
            glass_played = sum(1 for c in played_cards if _card_enh(c) == "m_glass")
            # Retention bonus for Gold cards, Blue Seals, Reserved Parking faces held in hand!
            retain = 0.0
            has_held_blue = False
            for c in held_cards:
                if _card_enh(c) == "m_gold":
                    retain += 22.0
                if _card_seal(c) == "Blue":
                    retain += 48.0
                    has_held_blue = True
                if _card_seal(c) == "Purple":
                    retain += 6.0
                if "j_reserved_parking" in j_set and _card_rank(c) in FACE_RANKS:
                    retain += 6.0
            # CRITICAL Blue Seal synergy: Blue Seal creates the Planet of the EXACT winning hand played!
            if has_held_blue and ht == stats["main_hand"]:
                retain += 28.0
            if ante <= 11:
                retain -= 75.0 * glass_played
            # Unlock Flush Five (Eris) ASAP on Triboulet/Idol builds whenever we draw 5 suited Kings/Queens!
            if self.archetype == "IDOL_TRIB" and ht == "Flush Five" and not ((pv.get("hands") or {}).get("Flush Five") or {}).get("visible"):
                retain += 120.0
            if boss_key == "bl_ox" and ht == most_played and dollars >= 25:
                retain -= 200.0
            # Protect Ride the Bus from resetting accumulated +Mult on face cards!
            if "j_ride_the_bus" in j_set and "j_pareidolia" not in j_set:
                rtb_m = max((_safe_float((j.get("ability") or {}).get("mult"), 0.0) for j in jokers if _joker_key(j) == "j_ride_the_bus"), default=0.0)
                if rtb_m >= 3.0 and any(_card_rank(c) in FACE_RANKS for c in played_cards):
                    retain -= 95.0
                    if sc < remaining:
                        l10 -= 0.32
            # Consistent hand scaling bias for Supernova / Green Joker / Ride the Bus / Trousers / Square
            if hands_left >= 2 and sc < remaining:
                if bool(j_set & {"j_supernova", "j_green_joker", "j_ride_the_bus"}) and (ht == stats["main_hand"] or ht == "Pair"):
                    l10 += 0.08
                if "j_trousers" in j_set and _hand_contains(ht, "Two Pair"):
                    l10 += 0.14
                if "j_square" in j_set and len(sub_list) == 4:
                    l10 += 0.10
            # On The Mouth Hand 1, NEVER lock into a non-repeatable hand unless it 1-shots!
            if boss_key == "bl_mouth" and not blind.get("mouth_hand") and sc < remaining:
                if ht in ("High Card", "Pair", stats["main_hand"]):
                    retain += 35.0
                elif ht in ("Three of a Kind", "Straight", "Full House", "Straight Flush", "Four of a Kind") and stats["king_frac"] < 0.35:
                    l10 -= 0.75
                    sc *= 0.15
            # Card Sharp priming on Hand 1: strongly prefer repeatable Pair / High Card / main_hand so Hands 2-4 get x3!
            if "j_card_sharp" in j_set and hands_played == 0 and sc < remaining and hands_left >= 2:
                if ht == stats["main_hand"] or ht in ("Pair", "High Card"):
                    l10 += 0.44
            scored.append((sc, l10, retain, ht, sub_list))

        # Check if we have a lethal play (or near-lethal with optimal joker ordering!)
        lethals = [x for x in scored if x[0] >= remaining]
        push_peak = (ante >= 10) or (self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID", "IDOL_TRIB") and ante >= 8)

        if lethals:
            if push_peak:
                best = max(lethals, key=lambda x: (x[1], x[2]))
            else:
                # Ante 1-9: take lethal that maximizes Gold/Blue Seal retention & saves Glass!
                best = max(lethals, key=lambda x: (x[2], x[1]))
        else:
            best = max(scored, key=lambda x: (x[1], x[2]))

        best_sub = best[4]
        best_ht = best[3]

        # Endless Dusk Hold-Back: if Dusk is owned and we have hands_left >= 2 and CANNOT lethal now,
        # avoid burning Glass/Red Seal Kings early — play a 1-card throwaway to reach hands_left == 1 for Dusk x2 triggers!
        if (
            not lethals
            and "j_dusk" in j_set
            and hands_left >= 2
            and ante >= 10
            and not forced
            and boss_key not in ("bl_mouth", "bl_psychic")
            and best[0] < remaining * 0.65
            and any(_card_enh(hand[i]) == "m_glass" or _card_seal(hand[i]) == "Red" for i in best_sub)
        ):
            throw_cands = [i for i in range(len(hand)) if _card_enh(hand[i]) != "m_glass" and _card_seal(hand[i]) != "Red"]
            if throw_cands:
                throw_i = min(throw_cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                return TeacherDecision("play_hand", {"cards": [throw_i]}, f"A{ante} Dusk hold-back: play 1 throwaway to save Glass/Red Seals for final hand")

        # CRITICAL ENDLESS DIG-HAND ENGINE: ONLY when repeating our current best play across ALL remaining hands STILL cannot beat the blind!
        # 1) Baron+Mime (>=10 Kings): DO NOT burn 1 junk card per hand while 15 Steel Kings sit in deck — play 5 non-King junk cards to draw 5 fresh cards!
        # 2) Triboulet/Idol: DO NOT burn your 2-3 Kings on a worthless Pair against a 58T Boss (bl_water!) — hold Kings & throw 5 non-Kings to dig for 5oK/Flush Five!
        if (
            not lethals
            and discards_left == 0
            and hands_left >= 2
            and boss_key not in ("bl_mouth", "bl_needle", "bl_eye")
            and not forced
            and stats["remaining_deck"] >= 3
        ):
            if ("j_baron" in j_set and "j_mime" in j_set and stats["king_cnt"] >= 10) and (best[0] * hands_left < remaining * 0.80):
                dig_cands = [
                    i for i, c in enumerate(hand)
                    if not (boss_key == "bl_mark" and c.get("face_down"))
                    and _card_rank(c) != "King"
                    and _card_enh(c) != "m_steel"
                    and _card_seal(c) not in ("Blue", "Red")
                ]
                if len(dig_cands) >= 2 and (boss_key != "bl_psychic" or len(dig_cands) >= 5):
                    dig_cands.sort(key=lambda i: self._card_quality(hand[i], stats, ante))
                    dig_sub = sorted(dig_cands[:5])
                    return TeacherDecision("play_hand", {"cards": dig_sub}, f"A{ante} Baron 5-card dig (hold Kings, cycle {len(dig_sub)} junk)")
            elif (self.archetype == "IDOL_TRIB" or "j_triboulet" in j_set or "j_idol" in j_set) and (best[0] * hands_left < remaining * 0.70) and best_ht not in ("Four of a Kind", "Five of a Kind", "Flush Five", "Flush House"):
                # Keep all Kings (and Glass/Red Seal Queens); throw up to 5 non-King/non-Glass junk cards to dig for Flush Five / 5oK!
                dig_cands = [
                    i for i, c in enumerate(hand)
                    if not (boss_key == "bl_mark" and c.get("face_down"))
                    and _card_rank(c) != "King"
                    and not (_card_rank(c) == "Queen" and (_card_enh(c) == "m_glass" or _card_seal(c) == "Red"))
                    and _card_enh(c) != "m_glass"
                    and _card_seal(c) != "Blue"
                ]
                if len(dig_cands) >= 2 and (boss_key != "bl_psychic" or len(dig_cands) >= 5):
                    dig_cands.sort(key=lambda i: self._card_quality(hand[i], stats, ante))
                    dig_sub = sorted(dig_cands[:5])
                    return TeacherDecision("play_hand", {"cards": dig_sub}, f"A{ante} Triboulet 5-card dig (hold Kings, cycle {len(dig_sub)} junk)")

        # CRITICAL FIX: If ALL played cards are face-down (e.g., bl_house / bl_fish w/ 0 discards)
        # OR we're out of discards with a weak High Card/Pair on hands_left >= 2 -> PAD TO 5 CARDS to cycle deck!
        all_fd = all(c.get("face_down") for c in hand)
        if all_fd and len(hand) >= 5 and len(best_sub) < 5 and "j_half" not in j_set:
            rest_fd = [i for i in range(len(hand)) if i not in best_sub][: 5 - len(best_sub)]
            best_sub = sorted(best_sub + rest_fd)
        elif (
            not lethals
            and discards_left == 0
            and hands_left >= 2
            and best_ht in ("High Card", "Pair")
            and best[0] < remaining * 0.55
            and len(best_sub) < 5
            and len(hand) >= 5
            and "j_half" not in j_set
            and "j_blackboard" not in j_set
            and self.archetype not in ("BARON_SERPENT", "PERKEO_CRYPTID")
        ):
            # Pad with dead non-scoring cards to dig 5 cards deep for Flush/Full House/Straight!
            # Protect Kings, Steel, Gold, Glass, Seals, and our dominant 3+ suit cards.
            vis_suits = Counter(_card_suit(c) for c in hand if _card_suit(c) not in ("?", "STONE"))
            prot_suit = vis_suits.most_common(1)[0][0] if (vis_suits and vis_suits.most_common(1)[0][1] >= 3) else ""
            used_ranks = {_card_rank(hand[i]) for i in best_sub}
            pad_cands = []
            for i in range(len(hand)):
                if i in best_sub:
                    continue
                c = hand[i]
                if c.get("face_down"):
                    pad_cands.append((0.0, i))
                    continue
                rk = _card_rank(c)
                su = _card_suit(c)
                if _card_enh(c) in ("m_steel", "m_gold", "m_glass") or _card_seal(c):
                    continue
                if rk == "King" and ante >= 3:
                    continue
                if su == prot_suit and best_ht == "High Card":
                    continue
                # Avoid accidentally pairing up a different rank unless fine
                pad_cands.append((RANK_VAL.get(rk, 0) + (20.0 if su == prot_suit else 0.0), i))
            pad_cands.sort(key=lambda x: x[0])
            # Add padding cards ensuring we keep at least the same score (don't downgrade)
            cur_sub = list(best_sub)
            for _, pi in pad_cands:
                if len(cur_sub) >= 5:
                    break
                test_sub = sorted(cur_sub + [pi])
                tp = [hand[x] for x in test_sub]
                th = [hand[x] for x in range(len(hand)) if x not in test_sub]
                sc_t, ht_t, _ = eval_visible_play_log10(tp, th, jokers, pv)
                if sc_t >= best[0] * 0.95 and (boss_key != "bl_mouth" or not blind.get("mouth_hand") or ht_t == blind.get("mouth_hand")):
                    cur_sub = test_sub
            best_sub = cur_sub

        best_played = [hand[i] for i in best_sub]
        best_held = [hand[i] for i in range(len(hand)) if i not in best_sub]

        # 8. Optimal Hand Reordering BEFORE Play (Photochad: best Red Seal/Glass/Poly Face Card leftmost!)
        hand_dec = self._maybe_reorder_hand_for_play(pv, legal_actions, hand, best_sub, jokers, stats, ante)
        if hand_dec is not None:
            return hand_dec

        # 9. Optimal Joker Ordering BEFORE Play!
        # Bonus DrSpectred move: whenever copying Mime with Gold cards / Blue Seals STILL clears remaining comfortably,
        # copy Mime AND DO NOT let `_optimal_scoring_joker_order` undo it before playing the winning hand! (+$60-$180/blind!)
        mime_econ_locked = False
        if (
            ante <= 18
            and "j_mime" in j_set
            and stats["copier_cnt"] >= 1
            and (
                sum(1 for c in best_held if _card_enh(c) == "m_gold") >= 1
                or (not push_peak and any(_card_seal(c) == "Blue" for c in best_held))
            )
            and not (ante >= 13 and remaining >= 1e14 and sum(1 for c in best_held if _card_enh(c) == "m_gold") < 2)
        ):
            ord_mime = self._order_all_copies_on(pv, ["j_mime"])
            perm_j = [raw_jokers[i] for i in ord_mime] if ord_mime else raw_jokers
            sc_m, _, _ = eval_visible_play_log10(best_played, best_held, perm_j, pv, conservative_rng=True)
            if sc_m >= remaining * 1.15:
                mime_econ_locked = True
                if ord_mime:
                    dec = self._joker_reorder_action(pv, legal_actions, ord_mime, f"MIME_ECON:{ord_mime}", f"A{ante} Copy Mime on winning hand for extra Gold/Blue triggers")
                    if dec:
                        return dec

        if not mime_econ_locked:
            opt_ord, opt_l10 = self._optimal_scoring_joker_order(pv, best_played, best_held)
            if opt_ord is not None:
                dec = self._joker_reorder_action(pv, legal_actions, opt_ord, f"SCORE:{opt_ord}", f"A{ante} Optimize joker order for {self.archetype} (est 1e{opt_l10:.1f})")
                if dec:
                    return dec

        return TeacherDecision("play_hand", {"cards": best_sub}, f"A{ante} Play {best[3]} (est 1e{best[1]:.1f})")

    def _act_serpent_combat(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        stats: dict[str, Any],
        ante: int,
        hands_left: int,
        discards_left: int,
        remaining: float,
        forced: list[int],
    ) -> TeacherDecision | None:
        """Execute DrSpectred Baron+Mime Serpent dig-up -> full copier nuke!"""
        hand = pv.get("hand") or []
        jokers = pv.get("jokers") or []
        deck_rem = stats["remaining_deck"]

        # Choose 1 lowest-quality throwaway card to play/discard (net +2 hand size per action!)
        if forced:
            throw_idx = forced[0]
        else:
            throw_idx = min(range(len(hand)), key=lambda i: self._card_quality(hand[i], stats, ante))

        # Step A: If discards left AND deck has cards, discard 1 lowest-quality card (net +2 hand size, 0 score!)
        if discards_left > 0 and deck_rem > 0 and any(isinstance(a, act.Discard) for a in legal_actions) and len(forced) <= 1:
            return TeacherDecision("discard", {"cards": [throw_idx]}, f"A{ante} Serpent 1-card discard dig (hand={len(hand)} -> {len(hand)+2})")

        # Step B: Check if we still have dig hands AND cards left in deck
        if hands_left > 1 and deck_rem > 0:
            # First check what our suppressed-copier 1-card dig hand would score!
            # Prefer parking copiers on non-scoring utility joker, OR pure NOOP slots (Brainstorm@0, Blueprint@end)!
            non_score_keys = ["j_burglar", "j_dna", "j_mail", "j_ring_master", "j_perkeo", "j_trading", "j_diet_cola", "j_turtle_bean", "j_egg", "j_gift", "j_sixth_sense"]
            ord_sup = self._order_all_copies_on(pv, non_score_keys)
            if ord_sup is None:
                ord_sup = self._order_copies_noop(pv)
            sup_jokers = [jokers[i] for i in ord_sup] if ord_sup else jokers
            played_1 = [hand[throw_idx]]
            held_rest = [hand[i] for i in range(len(hand)) if i != throw_idx]
            sc_sup, _, l10_sup = eval_visible_play_log10(played_1, held_rest, sup_jokers, pv)

            # CRITICAL CHECK: If even a SUPPRESSED 1-card dig would clear the blind right now,
            # DO NOT clear with suppressed copiers — switch to FULL optimal Baron/Mime split and FIRE NUKE NOW!
            if sc_sup < remaining * 0.90:
                if ord_sup is not None:
                    dec = self._joker_reorder_action(pv, legal_actions, ord_sup, f"SERP_SUP:{ord_sup}", f"A{ante} Serpent dig: park copiers off Baron/Mime (hand={len(hand)})")
                    if dec:
                        return dec
                return TeacherDecision("play_hand", {"cards": [throw_idx]}, f"A{ante} Serpent 1-card dig (hand={len(hand)}, est 1e{l10_sup:.1f})")
            # Else: we are about to clear the blind on THIS hand -> fall through to FULL NUKE!

        # Step C: Final hand OR deck exhausted OR dig would already clear -> FULL BARON/MIME NUKE!
        # First pop any held Cryptids onto our best Red Seal Steel King if we're launching the nuke!
        cons = pv.get("consumables") or []
        cryptid_idxs = [i for i, c in enumerate(cons) if c.get("key") == "c_cryptid"]
        if cryptid_idxs:
            # Keep 1 non-Negative Cryptid only if Perkeo owned AND we aren't already hitting naneinf or Ante >= 22
            keep_one = ("j_perkeo" in stats["j_set"]) and (ante < 22) and (len(cryptid_idxs) <= 1)
            if not keep_one:
                best_k = max(range(len(hand)), key=lambda i: self._card_quality(hand[i], stats, ante))
                # Pick a Negative Cryptid first if available
                use_ci = next((i for i in cryptid_idxs if _card_ed(cons[i]) == "negative"), cryptid_idxs[0])
                if any(isinstance(a, act.UseConsumable) and a.card_index == use_ci for a in legal_actions):
                    return TeacherDecision("use_consumable", {"index": use_ci, "targets": [best_k]}, f"A{ante} Pop Cryptid on Serpent mega-hand ({len(hand)} cards)")

        played_1 = [hand[throw_idx]]
        held_rest = [hand[i] for i in range(len(hand)) if i != throw_idx]
        opt_ord, opt_l10 = self._optimal_scoring_joker_order(pv, played_1, held_rest)
        if opt_ord is not None:
            dec = self._joker_reorder_action(pv, legal_actions, opt_ord, f"SERP_NUKE:{opt_ord}", f"A{ante} Serpent NUKE ready ({len(hand)} cards -> est 1e{opt_l10:.1f})")
            if dec:
                return dec
        return TeacherDecision("play_hand", {"cards": [throw_idx]}, f"A{ante} FIRE SERPENT NUKE ({len(hand)} cards, est 1e{opt_l10:.1f})")

    def _maybe_reorder_hand_for_play(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        hand: Sequence[Mapping[str, Any]],
        subset: list[int],
        jokers: Sequence[Mapping[str, Any]],
        stats: dict[str, Any],
        ante: int,
    ) -> TeacherDecision | None:
        if len(subset) < 2 or len(hand) > 12 or self.consecutive_reorders >= 8:
            return None
        if not any(isinstance(a, (act.SwapHandLeft, act.SwapHandRight)) for a in legal_actions):
            return None
        if any(hand[i].get("face_down") for i in subset):
            return None

        j_set = stats["j_set"]
        # Only reorder hand if order actually matters (Chad, Photograph, Glass/Poly + Mult, or Shoot the Moon/Raised Fist + Steel)
        has_play_order_dep = bool(j_set & {"j_hanging_chad", "j_photograph"}) or (
            any(_card_enh(hand[i]) in ("m_glass",) or _card_ed(hand[i]) == "polychrome" for i in subset)
            and any(_card_enh(hand[i]) == "m_mult" or _card_ed(hand[i]) == "holo" for i in subset)
        )
        if not has_play_order_dep:
            return None

        played_cur = [hand[i] for i in subset]
        held = [hand[i] for i in range(len(hand)) if i not in subset]
        _, _, cur_l10 = eval_visible_play_log10(played_cur, held, jokers, pv)

        # Ideal order for played subset: best Red Seal / Glass / Poly Face Card FIRST if Chad/Photo, else +Mult before Glass/Poly
        def play_prio(idx: int) -> tuple[int, float]:
            c = hand[idx]
            rk = _card_rank(c)
            enh = _card_enh(c)
            ed = _card_ed(c)
            seal = _card_seal(c)
            is_fc = rk in FACE_RANKS or "j_pareidolia" in j_set
            is_xm = (enh == "m_glass") or (ed == "polychrome")
            is_pm = (enh == "m_mult") or (ed == "holo")
            if bool(j_set & {"j_hanging_chad", "j_photograph"}):
                if is_fc:
                    bonus = (40.0 if enh == "m_glass" else 0.0) + (30.0 if seal == "Red" else 0.0) + (20.0 if ed == "polychrome" else 0.0) + (5.0 if is_pm else 0.0)
                    return (0, -bonus)
                if is_pm:
                    return (1, -RANK_VAL.get(rk, 0))
                if is_xm:
                    return (3, -RANK_VAL.get(rk, 0))
                return (2, -RANK_VAL.get(rk, 0))
            if is_pm and not is_xm:
                return (0, -RANK_VAL.get(rk, 0))
            if is_xm:
                return (2, -RANK_VAL.get(rk, 0))
            return (1, -RANK_VAL.get(rk, 0))

        desired_sub = sorted(subset, key=play_prio)
        if desired_sub == subset:
            return None

        played_new = [hand[i] for i in desired_sub]
        _, _, new_l10 = eval_visible_play_log10(played_new, held, jokers, pv)
        if new_l10 <= cur_l10 + 0.03:  # must gain > ~7% score
            return None

        # Build full hand permutation placing desired_sub in the exact slots currently occupied by subset
        target_order = list(range(len(hand)))
        for slot_pos, orig_idx in zip(subset, desired_sub):
            target_order[slot_pos] = orig_idx
        sig = f"HAND_PLAY:{target_order}"
        if sig == self.last_hand_order_sig:
            return None

        # Single adjacent swap?
        diffs = [i for i in range(len(hand)) if target_order[i] != i]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and target_order[diffs[0]] == diffs[1]:
            self.last_hand_order_sig = sig
            return TeacherDecision("swap_hand", {"index": diffs[0], "direction": "right"}, f"A{ante} Swap card left for Photochad/xMult order")

        if self.use_macros:
            self.last_hand_order_sig = sig
            return TeacherDecision("reorder_hand", {"order": target_order}, f"A{ante} Order hand for Photochad/xMult (1e{cur_l10:.1f}->1e{new_l10:.1f})")

        # Primitive fallback: move first element of desired_sub left by 1
        first_want = desired_sub[0]
        if first_want > subset[0]:
            return TeacherDecision("swap_hand", {"index": first_want, "direction": "left"}, f"A{ante} Move best card left for Photochad")
        return None

    def _choose_discard(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        stats: dict[str, Any],
        ante: int,
        hands_left: int,
        discards_left: int,
        discards_used: int,
        remaining: float,
        forced: list[int],
        boss_key: str,
    ) -> TeacherDecision | None:
        hand = pv.get("hand") or []
        jokers = self._effective_jokers(pv)
        j_set = stats["j_set"]
        cur = pv.get("current_round") or {}

        # 0. CRITICAL FACE-DOWN FIX (The House, The Fish, The Wheel — NEVER discard face-down cards on The Mark!):
        # On The Mark (bl_mark), face-down cards ARE face cards (J/Q/K) — KEEP them for Photochad/Triboulet/Baron!
        fd_idxs = [i for i, c in enumerate(hand) if c.get("face_down")]
        if boss_key == "bl_mark":
            face_dep_m = bool(j_set & {"j_baron", "j_photograph", "j_triboulet", "j_sock_and_buskin", "j_smiley", "j_scary_face"}) or self.archetype in ("PHOTOCHAD", "IDOL_TRIB", "BARON_SERPENT")
            if face_dep_m and not forced:
                fu_idxs = [i for i, c in enumerate(hand) if not c.get("face_down")]
                if len(fd_idxs) < 2 and len(fu_idxs) >= 2:
                    return TeacherDecision("discard", {"cards": sorted(fu_idxs[:5])}, f"A{ante} The Mark: discard face-up non-faces to draw face cards")
        elif fd_idxs and (not forced or all(f in fd_idxs for f in forced)):
            if len(fd_idxs) >= 4 or (len(fd_idxs) >= 2 and not self._has_easy_lethal_now(pv, hand, jokers, remaining, boss_key, forced)):
                toss_fd = sorted(fd_idxs[:5])
                return TeacherDecision("discard", {"cards": toss_fd}, f"A{ante} Discard {len(toss_fd)} face-down cards to draw face-up")

        # Delayed Gratification pays $2/discard only if 0 discards used — respect ONLY if we already have easy lethal!
        if "j_delayed_grat" in j_set and discards_used == 0 and ante <= 4 and "j_mail" not in j_set and "j_trading" not in j_set:
            if self._has_easy_lethal_now(pv, hand, jokers, remaining, boss_key, forced):
                return None

        # Check current best visible play BEFORE discarding so we NEVER discard away a winning hand!
        best_now_sc, best_now_ht, best_now_sub = self._best_visible_play_now(pv, hand, jokers, boss_key, forced)
        has_lethal_now = best_now_sc >= remaining

        # A. Trading Card on 1st discard (discard 1 worst junk card -> DESTROY + $3!)
        if "j_trading" in j_set and discards_used == 0 and len(forced) <= 1:
            cands = forced if forced else [i for i in range(len(hand)) if not hand[i].get("face_down") and (not has_lethal_now or i not in best_now_sub)]
            if cands:
                worst = min(cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                if self._card_quality(hand[worst], stats, ante) < 28.0:
                    return TeacherDecision("discard", {"cards": [worst]}, f"A{ante} Trading Card destroy junk card + $3")

        # B. Burnt Joker on 1st discard (level main hand!)
        if "j_burnt" in j_set and discards_used == 0 and len(forced) <= 1:
            if stats["main_hand"] == "High Card" or self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID"):
                cands = forced if forced else [i for i in range(len(hand)) if not has_lethal_now or i not in best_now_sub]
                if cands:
                    worst = min(cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                    ord_b = self._order_all_copies_on(pv, ["j_burnt"])
                    if ord_b:
                        dec = self._joker_reorder_action(pv, legal_actions, ord_b, f"BURNT:{ord_b}", f"A{ante} Copy Burnt Joker on first discard")
                        if dec:
                            return dec
                    return TeacherDecision("discard", {"cards": [worst]}, f"A{ante} Burnt Joker level High Card")
            elif stats["main_hand"] == "Pair" and not forced:
                by_r: dict[str, list[int]] = {}
                for i, c in enumerate(hand):
                    r = _card_rank(c)
                    if r not in ("?", "STONE"):
                        by_r.setdefault(r, []).append(i)
                pairs = [idxs[:2] for r, idxs in by_r.items() if len(idxs) >= 2 and r != "King"]
                if pairs:
                    ord_b = self._order_all_copies_on(pv, ["j_burnt"])
                    if ord_b:
                        dec = self._joker_reorder_action(pv, legal_actions, ord_b, f"BURNT:{ord_b}", f"A{ante} Copy Burnt Joker on Pair discard")
                        if dec:
                            return dec
                    return TeacherDecision("discard", {"cards": pairs[0]}, f"A{ante} Burnt Joker level Pair")

        # C. Mail-In Rebate econ printing ($5 * cards * (1 + copiers)!)
        if "j_mail" in j_set and not forced:
            reb_rank = str((cur.get("mail_card") or {}).get("rank") or "")
            if reb_rank:
                protect_steel_k = (ante >= 11 and (self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID") or "j_baron" in j_set)) or remaining >= 1e11
                protect_all_k = protect_steel_k and reb_rank == "King" and (discards_left <= 1 or stats["remaining_deck"] <= 20)
                if not protect_all_k:
                    matches = [
                        i for i, c in enumerate(hand)
                        if _card_rank(c) == reb_rank
                        and not (protect_steel_k and _card_enh(c) == "m_steel")
                        and not (protect_steel_k and _card_seal(c) == "Red" and _card_rank(c) == "King")
                    ]
                    if not matches and ante <= 10:
                        matches = [i for i, c in enumerate(hand) if _card_rank(c) == reb_rank]
                    # Don't wreck our only lethal hand on last hand!
                    if matches and (hands_left >= 2 or not has_lethal_now or all(m not in best_now_sub for m in matches)):
                        ord_r = self._order_all_copies_on(pv, ["j_mail"])
                        if ord_r:
                            dec = self._joker_reorder_action(pv, legal_actions, ord_r, f"REBATE:{ord_r}", f"A{ante} Copy Mail-In Rebate for {reb_rank}s")
                            if dec:
                                return dec
                        return TeacherDecision("discard", {"cards": matches[:5]}, f"A{ante} Mail-In Rebate discard {len(matches[:5])}x {reb_rank}")

        # D. Purple Seal discard (free Tarots whenever consumable slot open!)
        purple_idxs = [i for i, c in enumerate(hand) if _card_seal(c) == "Purple"]
        if purple_idxs and stats["free_cons_slots"] >= 1 and (not forced or all(f in purple_idxs for f in forced)):
            if hands_left >= 2 or not has_lethal_now or all(p not in best_now_sub for p in purple_idxs):
                junk = sorted(
                    [i for i in range(len(hand)) if i not in purple_idxs and (not has_lethal_now or i not in best_now_sub) and self._card_quality(hand[i], stats, ante) < 22.0],
                    key=lambda i: self._card_quality(hand[i], stats, ante),
                )
                toss = sorted((purple_idxs + junk)[:5])
                return TeacherDecision("discard", {"cards": toss}, f"A{ante} Discard Purple Seal(s) for free Tarots")

        # D1. Yorick Fueling (+1x EVERY 23 cards discarded! Always discard 3-5 safe non-lethal cards to scale Yorick to x6-x15!)
        if "j_yorick" in j_set and not forced and "j_green_joker" not in j_set and "j_ramen" not in j_set:
            safe_toss = [
                i for i, c in enumerate(hand)
                if not (has_lethal_now and i in best_now_sub)
                and _card_seal(c) != "Blue"
                and not (boss_key == "bl_mark" and c.get("face_down"))
                and not (_card_rank(c) == "King" and _card_enh(c) in ("m_steel", "m_gold", "m_glass"))
            ]
            if len(safe_toss) >= 3:
                safe_toss.sort(key=lambda i: self._card_quality(hand[i], stats, ante))
                return TeacherDecision("discard", {"cards": sorted(safe_toss[:5])}, f"A{ante} Feed Yorick ({len(safe_toss[:5])} cards discarded)")

        # If we ALREADY hold a lethal hand (and we aren't trying to peak-push in Endless Baron/Mime), STOP discarding and PLAY IT!
        if has_lethal_now and not (ante >= 10 and self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID")):
            return None

        # D2. Blackboard Active Suit Filtering: discard Hearts/Diamonds/Stone so held hand is 100% Spades/Clubs (x3 / x27 with copiers)!
        if "j_blackboard" in j_set and not forced and not has_lethal_now:
            red_blockers = [
                i for i, c in enumerate(hand)
                if not c.get("face_down")
                and (
                    _card_enh(c) == "m_stone"
                    or (_card_enh(c) != "m_wild" and _card_suit(c) in ("Hearts", "Diamonds"))
                )
            ]
            # Discard red blockers whenever there are 1..5 of them (keep core Red Seal Kings only if desperate)
            if red_blockers and (len(red_blockers) <= 5 or discards_left >= 2):
                red_blockers.sort(key=lambda i: self._card_quality(hand[i], stats, ante))
                return TeacherDecision("discard", {"cards": sorted(red_blockers[:5])}, f"A{ante} Blackboard: discard {len(red_blockers[:5])} Hearts/Diamonds to activate x3")

        # E. Archetype digging!
        # FIRST: NEVER burn discards (or melt Ramen/Banner/Green Joker!) if we ALREADY hold a strong play!
        # On Ante 1 R1, NEVER throw away a >=200-chip Flush/Full House/Straight chasing a 300 1-shot!
        want_1shot_r1 = (ante == 1 and remaining <= 300.0 and hands_left == 4 and discards_left >= 2 and best_now_sc < 200.0)
        if hands_left > 1 and bool(j_set & {"j_green_joker", "j_ramen", "j_banner"}) and best_now_sc >= remaining / max(1.0, hands_left - 0.55) and not want_1shot_r1:
            return None

        if self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID") and not forced:
            non_kings = [
                i for i, c in enumerate(hand)
                if not (boss_key == "bl_mark" and c.get("face_down"))
                and _card_rank(c) != "King"
                and _card_seal(c) != "Blue"
                and _card_enh(c) != "m_steel"
            ]
            # On Baron+Mime, replacing EVEN 1 non-King with a Steel/Red-Seal King multiplies score by 10x-1000x!
            min_nk = 1 if ("j_baron" in j_set and "j_mime" in j_set and (ante >= 9 or not has_lethal_now)) else 2
            if len(non_kings) >= min_nk:
                non_kings.sort(key=lambda i: self._card_quality(hand[i], stats, ante))
                return TeacherDecision("discard", {"cards": sorted(non_kings[:5])}, f"A{ante} Dig for Kings (Baron+Mime)")
            # Even if all cards are Kings, if facing a massive Endless blind without lethal and we have non-Steel non-Red-Seal Kings while deck has >=6 Steel Kings, upgrade!
            if "j_baron" in j_set and "j_mime" in j_set and ante >= 12 and not has_lethal_now and stats["steel_kings"] >= 8:
                plain_k = [i for i, c in enumerate(hand) if _card_rank(c) == "King" and _card_enh(c) != "m_steel" and _card_seal(c) != "Red"]
                if plain_k:
                    return TeacherDecision("discard", {"cards": sorted(plain_k[:5])}, f"A{ante} Upgrade plain Kings -> Steel/Red-Seal Kings")

        if self.archetype in ("IDOL_TRIB", "PHOTOCHAD", "BLOODSTONE", "ANCIENT") and not forced:
            # Stop digging if we already comfortably clear in hands_left - 0.8 hands!
            if best_now_sc < remaining / max(1.0, hands_left - 0.85):
                if self.archetype == "BLOODSTONE":
                    non_h = [i for i, c in enumerate(hand) if _card_suit(c) != "Hearts" and _card_enh(c) != "m_wild" and _card_seal(c) != "Blue"]
                    if non_h:
                        return TeacherDecision("discard", {"cards": sorted(non_h[:5])}, f"A{ante} Dig for Hearts (Bloodstone)")
                elif self.archetype == "ANCIENT":
                    anc_s = str((cur.get("ancient_card") or {}).get("suit") or "")
                    non_a = [i for i, c in enumerate(hand) if _card_suit(c) != anc_s and _card_enh(c) != "m_wild" and _card_seal(c) != "Blue"]
                    if anc_s and non_a:
                        return TeacherDecision("discard", {"cards": sorted(non_a[:5])}, f"A{ante} Dig for {anc_s} (Ancient)")
                else:
                    # CRITICAL: NEVER discard face-down cards on The Mark, NEVER discard Blue Seals, and NEVER discard plain J/Q/K face cards unless we already hold >=2 better face cards!
                    good_faces = sum(1 for c in hand if (_card_rank(c) in FACE_RANKS or (boss_key == "bl_mark" and c.get("face_down"))) and not c.get("debuff"))
                    junk = [
                        i for i, c in enumerate(hand)
                        if not (boss_key == "bl_mark" and c.get("face_down"))
                        and _card_seal(c) != "Blue"
                        and not (_card_rank(c) in FACE_RANKS and not c.get("debuff") and (good_faces <= 3 or self.archetype == "IDOL_TRIB"))
                        and self._card_quality(hand[i], stats, ante) < 28.0
                    ]
                    if len(junk) >= 2:
                        junk.sort(key=lambda i: self._card_quality(hand[i], stats, ante))
                        return TeacherDecision("discard", {"cards": sorted(junk[:5])}, f"A{ante} Dig for {self.archetype} core cards")

        # F. Smart Ante 1-8 General Digging (4-Flush > 3oK/2Pair > 4-Straight > High Pair > 3-Flush)!
        # Demand clearing with real margin (`hands_left - 1.1` hands) instead of playing weak 3,000-chip hands and dying!
        strong_enough = (best_now_sc >= remaining / max(1.0, hands_left - 1.1)) and not want_1shot_r1
        if hands_left == 1 and best_now_sc < remaining:
            strong_enough = False  # Last hand (or The Needle): MUST use discards to dig for lethal!
        if not strong_enough and not forced:
            def _protect_card(c: Mapping[str, Any]) -> bool:
                if _card_seal(c) == "Blue":
                    return True
                if boss_key == "bl_mark" and c.get("face_down"):
                    return True
                if "j_photograph" in j_set and _card_rank(c) in FACE_RANKS and not c.get("debuff"):
                    return True
                return False

            vis = [i for i, c in enumerate(hand) if not c.get("face_down") and _card_rank(c) != "STONE"]
            if len(vis) >= 4:
                # 1. Check 4-to-a-Flush (skip if Half Joker is owned — Half requires <= 3 cards!)
                by_s: dict[str, list[int]] = {}
                for i in vis:
                    su = _card_suit(hand[i])
                    by_s.setdefault(su, []).append(i)
                best_s, best_s_idxs = max(by_s.items(), key=lambda kv: (len(kv[1]), sum(RANK_CHIPS.get(_card_rank(hand[x]), 0) for x in kv[1])))
                if len(best_s_idxs) == 4 and "j_half" not in j_set:
                    toss = [i for i in range(len(hand)) if i not in best_s_idxs and _card_enh(hand[i]) != "m_wild" and not _protect_card(hand[i])]
                    if toss:
                        return TeacherDecision("discard", {"cards": sorted(toss[:5])}, f"A{ante} Dig 4-Flush ({best_s})")

                # 2. Check 3-of-a-Kind or Two Pair -> keep pair/trips, discard kickers for Full House/4oK!
                by_r: dict[str, list[int]] = {}
                for i in vis:
                    by_r.setdefault(_card_rank(hand[i]), []).append(i)
                r_groups = sorted(by_r.items(), key=lambda kv: (len(kv[1]), RANK_VAL.get(kv[0], 0)), reverse=True)
                if r_groups and len(r_groups[0][1]) == 3 and "j_half" not in j_set:
                    keep = set(r_groups[0][1])
                    toss = [i for i in range(len(hand)) if i not in keep and not _protect_card(hand[i])]
                    if toss:
                        return TeacherDecision("discard", {"cards": sorted(toss[:5])}, f"A{ante} Dig from 3oK {r_groups[0][0]}s for Full House/4oK")
                if len(r_groups) >= 2 and len(r_groups[0][1]) == 2 and len(r_groups[1][1]) == 2 and "j_half" not in j_set:
                    keep = set(r_groups[0][1]) | set(r_groups[1][1])
                    toss = [i for i in range(len(hand)) if i not in keep and not _protect_card(hand[i])]
                    if toss:
                        return TeacherDecision("discard", {"cards": sorted(toss[:5])}, f"A{ante} Dig from Two Pair for Full House")

                # 3. Check 4-to-an-open-Straight!
                val_map: dict[int, int] = {}
                for i in vis:
                    v = RANK_VAL.get(_card_rank(hand[i]), 0)
                    if v > 0 and v not in val_map:
                        val_map[v] = i
                uvals = sorted(val_map.keys())
                open_str_keep: list[int] | None = None
                for st in range(len(uvals) - 3):
                    if uvals[st + 3] - uvals[st] == 3:
                        open_str_keep = [val_map[uvals[st + k]] for k in range(4)]
                if open_str_keep is not None and "j_half" not in j_set:
                    toss = [i for i in range(len(hand)) if i not in open_str_keep and not _protect_card(hand[i])]
                    if toss:
                        return TeacherDecision("discard", {"cards": sorted(toss[:5])}, f"A{ante} Dig 4-Straight")

                # 4. Compare 3-to-a-Flush vs High Pair (skip 3-Flush if Half Joker owned or Onyx Agate off-suit!)
                has_high_pair = r_groups and len(r_groups[0][1]) == 2 and RANK_VAL.get(r_groups[0][0], 0) >= 10
                if len(best_s_idxs) == 3 and not has_high_pair and "j_half" not in j_set and not ("j_onyx_agate" in j_set and best_s != "Clubs"):
                    toss = [i for i in range(len(hand)) if i not in best_s_idxs and _card_enh(hand[i]) != "m_wild" and not _protect_card(hand[i])]
                    if toss:
                        return TeacherDecision("discard", {"cards": sorted(toss[:5])}, f"A{ante} Dig 3-Flush ({best_s})")
                if r_groups and len(r_groups[0][1]) == 2:
                    keep = set(r_groups[0][1])
                    toss = sorted(
                        [i for i in range(len(hand)) if i not in keep and not _protect_card(hand[i])],
                        key=lambda i: RANK_VAL.get(_card_rank(hand[i]), 0),
                    )
                    if toss:
                        return TeacherDecision("discard", {"cards": sorted(toss[:5])}, f"A{ante} Dig around Pair of {r_groups[0][0]}s")

                # 5. Pure junk hand: discard up to 5 lowest unprotected cards!
                low_toss = sorted([i for i in vis if not _protect_card(hand[i])], key=lambda i: RANK_VAL.get(_card_rank(hand[i]), 0))[:5]
                if low_toss:
                    return TeacherDecision("discard", {"cards": sorted(low_toss)}, f"A{ante} Discard {len(low_toss)} lowest cards to dig")

        return None

    def _best_visible_play_now(
        self,
        pv: Mapping[str, Any],
        hand: Sequence[Mapping[str, Any]],
        jokers: Sequence[Mapping[str, Any]],
        boss_key: str,
        forced: list[int],
    ) -> tuple[float, str, list[int]]:
        """Evaluate ALL legal plays for current hand (no broken [:60] truncation!)."""
        min_k = 5 if (boss_key == "bl_psychic" and len(hand) >= 5) else 1
        cands = self._generate_play_candidates(hand, {}, 1, min_k, min(5, len(hand)), forced)
        best_sc = -1.0
        best_ht = "High Card"
        best_sub: list[int] = forced or [0]
        for sub in cands:
            played = [hand[i] for i in sub]
            held = [hand[i] for i in range(len(hand)) if i not in sub]
            sc, ht, _ = eval_visible_play_log10(played, held, jokers, pv, conservative_rng=True)
            if sc > best_sc:
                best_sc = sc
                best_ht = ht
                best_sub = list(sub)
        return best_sc, best_ht, best_sub

    def _has_easy_lethal_now(
        self,
        pv: Mapping[str, Any],
        hand: Sequence[Mapping[str, Any]],
        jokers: Sequence[Mapping[str, Any]],
        remaining: float,
        boss_key: str,
        forced: list[int],
    ) -> bool:
        sc, _, _ = self._best_visible_play_now(pv, hand, jokers, boss_key, forced)
        return sc >= remaining

    def _generate_play_candidates(
        self,
        hand: Sequence[Mapping[str, Any]],
        stats: dict[str, Any],
        ante: int,
        min_k: int,
        max_k: int,
        forced: Sequence[int],
    ) -> list[tuple[int, ...]]:
        n = len(hand)
        if n == 0:
            return []
        f_set = set(forced)
        if len(f_set) > max_k:
            return [tuple(sorted(forced[:max_k]))]
        if n <= 10:
            out: list[tuple[int, ...]] = []
            for k in range(max(min_k, len(f_set)), min(max_k, n) + 1):
                for comb in itertools.combinations(range(n), k):
                    if f_set and not f_set.issubset(comb):
                        continue
                    out.append(comb)
            return out

        # Large hand (11-100+ cards in DNA/Serpent/Cryptid/Juggler): fast O(n) shortlist covering ALL archetypes!
        ranked = sorted(range(n), key=lambda i: self._card_quality(hand[i], stats, ante) if stats else RANK_VAL.get(_card_rank(hand[i]), 0))
        out_set: set[tuple[int, ...]] = set()
        if min_k == 1:
            if f_set:
                out_set.add(tuple(sorted(f_set)))
            else:
                # Lowest-quality 1-card throwaways (for Baron+Mime!) + top 4 high-quality/face singletons (for Photochad!)
                out_set.add((ranked[0],))
                if n >= 2:
                    out_set.add((ranked[1],))
                for idx_hi in ranked[-4:]:
                    out_set.add((idx_hi,))
                # Best face-up non-King if on The Mark
                for i in ranked:
                    if not hand[i].get("face_down") and _card_rank(hand[i]) != "King":
                        out_set.add((i,))
                        break
        # Best Pairs & 2-5 card hands (Pair, Flush, Full House, 4oK, 5oK, Flush Five)
        rest_lo = [i for i in ranked if i not in f_set]
        rest_hi = [i for i in reversed(ranked) if i not in f_set]
        by_r: dict[str, list[int]] = {}
        by_s: dict[str, list[int]] = {}
        by_rs: dict[tuple[str, str], list[int]] = {}
        for i in rest_hi:
            rk = _card_rank(hand[i])
            su = _card_suit(hand[i])
            by_r.setdefault(rk, []).append(i)
            if su not in ("?", "STONE"):
                by_s.setdefault(su, []).append(i)
                by_rs.setdefault((rk, su), []).append(i)
        if min_k <= 2 and max_k >= 2:
            for grp in by_r.values():
                need2 = 2 - len(f_set)
                if need2 >= 1 and len(grp) >= need2:
                    out_set.add(tuple(sorted(list(f_set) + grp[:need2])))
        if max_k >= 5 and n >= 5:
            need = 5 - len(f_set)
            out_set.add(tuple(sorted(list(f_set) + rest_lo[:need])))
            out_set.add(tuple(sorted(list(f_set) + rest_hi[:need])))
            for grp in by_rs.values():
                if len(grp) >= need:
                    out_set.add(tuple(sorted(list(f_set) + grp[:need])))
                    break
            for grp in by_r.values():
                if len(grp) >= need:
                    out_set.add(tuple(sorted(list(f_set) + grp[:need])))
                    break
            for grp in by_s.values():
                if len(grp) >= need:
                    out_set.add(tuple(sorted(list(f_set) + grp[:need])))
                    break
            # Best Full House (3 + 2)
            r_sorted = sorted(by_r.values(), key=len, reverse=True)
            if len(r_sorted) >= 2 and len(r_sorted[0]) >= 3 and len(r_sorted[1]) >= 2 and len(f_set) == 0:
                out_set.add(tuple(sorted(r_sorted[0][:3] + r_sorted[1][:2])))
        return list(out_set)

    # ------------------------------------------------------------------
    # Consumables in Hand (Including Perkeo Cryptid Nuke & Death swap_hand!)
    # ------------------------------------------------------------------

    def _death_action_or_swap(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        hand: Sequence[Mapping[str, Any]],
        stats: dict[str, Any],
        ante: int,
        action_kind: str,  # "use_consumable" or "pick_pack"
        card_index: int,
        min_gain: float = 18.0,
    ) -> TeacherDecision | None:
        """Execute Death (`left` becomes copy of `right`), using `swap_hand` if best sits left of worst!"""
        if len(hand) < 2:
            return None
        vis = [i for i, c in enumerate(hand) if not c.get("face_down")]
        if len(vis) < 2:
            return None

        quals = {i: self._card_quality(hand[i], stats, ante) for i in vis}
        # If Perkeo + Sixth Sense is hunting Cryptid and running out of 6s (<= 2 left!), clone a 6 so Sixth Sense keeps firing!
        need_six_clone = (
            "j_perkeo" in stats["j_set"]
            and "j_sixth_sense" in stats["j_set"]
            and "c_cryptid" not in stats["cons_keys"]
            and stats["six_cnt"] <= 2
        )
        if need_six_clone:
            six_vis = [i for i in vis if _card_rank(hand[i]) == "6"]
            junk_vis = [i for i in vis if _card_rank(hand[i]) not in ("6", "King") and quals[i] < 28.0]
            if six_vis and junk_vis:
                best_i = six_vis[0]
                best_q = 60.0
                quals[best_i] = 60.0
            else:
                best_i = max(vis, key=lambda i: quals[i])
                best_q = quals[best_i]
        else:
            best_i = max(vis, key=lambda i: quals[i])
            best_q = quals[best_i]
        if best_q < 25.0:
            return None

        # First check if there is already a great sacrifice card TO THE LEFT of best_i (0 swaps!)
        left_cands = [i for i in vis if i < best_i and best_q - quals[i] >= min_gain]
        if left_cands:
            worst_left = min(left_cands, key=lambda i: quals[i])
            return TeacherDecision(
                action_kind,
                {"index": card_index, "targets": [worst_left, best_i]},
                f"A{ante} Death: convert [{worst_left}] into copy of [{best_i}]",
            )

        # Otherwise find globally worst card (must be to the right of best_i) and swap so worst < best!
        other_cands = [i for i in vis if i != best_i and best_q - quals[i] >= min_gain]
        if not other_cands:
            return None
        worst_i = min(other_cands, key=lambda i: quals[i])
        # Here best_i < worst_i -> we need best_i to move right of worst_i (or worst_i left of best_i)
        if self.consecutive_reorders >= 10:
            return None
        if not any(isinstance(a, (act.SwapHandLeft, act.SwapHandRight)) for a in legal_actions):
            return None
        if worst_i == best_i + 1:
            return TeacherDecision("swap_hand", {"index": best_i, "direction": "right"}, f"A{ante} Swap [{best_i}] right of [{worst_i}] for Death")
        if self.use_macros and len(hand) <= 14:
            order = list(range(len(hand)))
            # Swap best_i and worst_i positions in hand
            order[best_i], order[worst_i] = order[worst_i], order[best_i]
            return TeacherDecision("reorder_hand", {"order": order}, f"A{ante} Reorder hand so [{worst_i}] sits left of [{best_i}] for Death")
        return TeacherDecision("swap_hand", {"index": best_i, "direction": "right"}, f"A{ante} Shift [{best_i}] right for Death")

    def _maybe_use_consumable_in_hand(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        stats: dict[str, Any],
        ante: int,
        serpent_combat: bool,
        hands_left: int,
        remaining: float,
    ) -> TeacherDecision | None:
        cons = pv.get("consumables") or []
        hand = pv.get("hand") or []
        jokers = pv.get("jokers") or []
        j_set = stats["j_set"]
        if not cons:
            return None
        legal_use_idxs = {a.card_index for a in legal_actions if isinstance(a, act.UseConsumable)}
        if not legal_use_idxs:
            return None
        # Cerulean Bell guard: when a card is forced-selected, targeted consumables MUST include forced!
        forced_hand = [i for i, c in enumerate(hand) if c.get("forced")]

        # Check Perkeo Cryptid Nuke Readiness!
        cryptid_idxs = [i for i, c in enumerate(cons) if c.get("key") == "c_cryptid"]
        if cryptid_idxs and hand and (not forced_hand or len(forced_hand) == 1):
            cands_k = forced_hand if forced_hand else list(range(len(hand)))
            best_k = max(cands_k, key=lambda i: self._card_quality(hand[i], stats, ante))
            best_q = self._card_quality(hand[best_k], stats, ante)
            has_perkeo = "j_perkeo" in j_set
            # Compute how many Cryptids needed for 1e308 naneinf with current board
            baron_tot = stats["baron_cnt"]
            mime_tot = stats["mime_cnt"]
            cop = stats["copier_cnt"]
            best_tr = 0
            if baron_tot > 0 and mime_tot > 0:
                is_rs = 1 if _card_seal(hand[best_k]) == "Red" else 0
                is_st = 1 if _card_enh(hand[best_k]) == "m_steel" else 0
                for b_add in range(cop + 1):
                    m_add = cop - b_add
                    tr = (baron_tot + b_add + is_st) * (1 + is_rs + mime_tot + m_add)
                    if tr > best_tr:
                        best_tr = tr
            kings_for_naneinf = math.ceil(305.0 / (best_tr * math.log10(1.5))) if best_tr > 0 else 9999
            cur_good_kings = sum(1 for c in hand if _card_rank(c) == "King" and _card_enh(c) == "m_steel")
            cryptids_needed = max(1, math.ceil(max(0, kings_for_naneinf - cur_good_kings) / 2))
            usable_cryptids = len(cryptid_idxs) - (1 if has_perkeo else 0)

            # Should we fire Cryptids RIGHT NOW?
            fire_now = False
            if best_q >= 62.0:  # Red Seal Steel/Gold King or Steel/Glass King!
                if usable_cryptids >= cryptids_needed:
                    fire_now = True  # NANEINF READY!
                elif not has_perkeo and (serpent_combat or hands_left == 1 or ante >= 14):
                    fire_now = True
                elif has_perkeo and usable_cryptids >= 1 and hands_left <= 2:
                    if not self._has_easy_lethal_now(pv, hand, self._effective_jokers(pv), remaining, "", []):
                        fire_now = True
            elif best_q >= 36.0 and hands_left == 1 and usable_cryptids >= 1:
                if not self._has_easy_lethal_now(pv, hand, self._effective_jokers(pv), remaining, "", []):
                    fire_now = True
            if fire_now:
                # Use Negative copy first so Perkeo always keeps a base copy if needed
                use_ci = next((i for i in cryptid_idxs if _card_ed(cons[i]) == "negative" and i in legal_use_idxs), None)
                if use_ci is None:
                    use_ci = next((i for i in cryptid_idxs if i in legal_use_idxs), None)
                if use_ci is not None:
                    return TeacherDecision("use_consumable", {"index": use_ci, "targets": [best_k]}, f"A{ante} Cryptid clone Red Seal Steel King ({len(cryptid_idxs)} held)")

        # Non-Cryptid consumables in hand
        perkeo_blocking = ("j_perkeo" in j_set) and ("c_cryptid" not in stats["cons_keys"])
        # If Perkeo is owned and we have NO Cryptid yet, keep 1 high-value Tarot (Hermit/Temperance/Death/Chariot)
        # in our tray so Perkeo prints a FREE Negative copy of it EVERY shop! Use Negative copies freely!
        perkeo_farm_keep_key: str | None = None
        if perkeo_blocking:
            for fk in ("c_temperance", "c_hermit", "c_death", "c_chariot"):
                if any(str(c.get("key") or "") == fk and _card_ed(c) != "negative" for c in cons):
                    perkeo_farm_keep_key = fk
                    break

        for idx, c in enumerate(cons):
            if idx not in legal_use_idxs:
                continue
            ck = str(c.get("key") or "")
            ed = _card_ed(c)

            # NEVER use/consume Negative Spectral blockers held for Perkeo Sixth Sense narrowing!
            if perkeo_blocking and ck in ("c_aura", "c_hex", "c_wraith", "c_ouija", "c_sigil", "c_grim", "c_familiar", "c_incantation", "c_talisman", "c_trance", "c_medium", "c_ankh", "c_immolate"):
                continue
            # Keep 1 base copy of our Perkeo farming Tarot (use Negative copies freely!)
            if perkeo_farm_keep_key and ck == perkeo_farm_keep_key and ed != "negative":
                same_base_cnt = sum(1 for x in cons if str(x.get("key") or "") == ck and _card_ed(x) != "negative")
                if same_base_cnt <= 1:
                    continue
            # NEVER consume Observatory Planets held for Perkeo!
            if stats.get("obs_planet") and ck == stats["obs_planet"]:
                continue
            if ck == "c_cryptid":
                continue
            # Under Cerulean Bell (forced_hand non-empty), skip targeted consumables (use zero-target Hermit/Temperance/Planets safely!)
            if forced_hand and ck not in ZERO_TARGET_CONS:
                continue

            if ck == "c_death" and len(hand) >= 2:
                dec = self._death_action_or_swap(pv, legal_actions, hand, stats, ante, "use_consumable", idx, min_gain=18.0)
                if dec:
                    return dec
            elif ck == "c_hanged_man" and len(hand) >= 2:
                cands = [i for i, card in enumerate(hand) if not card.get("face_down") and self._card_quality(card, stats, ante) < 24.0]
                if cands:
                    cands.sort(key=lambda i: self._card_quality(hand[i], stats, ante))
                    tgs = sorted(cands[:2])
                    return TeacherDecision("use_consumable", {"index": idx, "targets": tgs}, f"A{ante} Hanged Man thin {len(tgs)} junk cards")
            elif ck == "c_chariot" and hand:
                # DrSpectred Gold-Before-Steel: keep Gold Kings printing $100+/rd in A4-11; overwrite Gold -> Steel only at A12+ or $500+ or emergency!
                d_now = int((pv.get("game") or {}).get("dollars", 0) or 0)
                allow_overwrite_gold = (ante >= 12) or (d_now >= 500) or (ante >= 10 and remaining >= 1e8 and stats["steel_kings"] < 4)
                cands = [
                    i for i, card in enumerate(hand)
                    if not card.get("face_down") and _card_rank(card) == "King" and _card_enh(card) != "m_steel"
                    and not (_card_enh(card) == "m_gold" and not allow_overwrite_gold)
                ]
                if not cands:
                    cands = [i for i, card in enumerate(hand) if not card.get("face_down") and _card_enh(card) not in ("m_steel", "m_gold", "m_glass")]
                if cands:
                    best_i = max(cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                    return TeacherDecision("use_consumable", {"index": idx, "targets": [best_i]}, f"A{ante} Chariot -> Steel on [{best_i}]")
            elif ck == "c_devil" and hand:
                cands = [
                    i for i, card in enumerate(hand)
                    if not card.get("face_down") and _card_enh(card) not in ("m_steel", "m_gold", "m_glass")
                ]
                if cands:
                    best_i = max(cands, key=lambda i: (_card_rank(hand[i]) == "King", _card_seal(hand[i]) == "Red", self._card_quality(hand[i], stats, ante)))
                    return TeacherDecision("use_consumable", {"index": idx, "targets": [best_i]}, f"A{ante} Devil -> Gold on [{best_i}]")
            elif ck == "c_justice" and hand:
                cands = [
                    i for i, card in enumerate(hand)
                    if not card.get("face_down") and _card_enh(card) not in ("m_steel", "m_glass")
                ]
                if cands:
                    best_i = max(
                        cands,
                        key=lambda i: (
                            _card_seal(hand[i]) == "Red" and _card_rank(hand[i]) in FACE_RANKS,
                            _card_ed(hand[i]) == "polychrome" and _card_rank(hand[i]) in FACE_RANKS,
                            _card_rank(hand[i]) == "King" and _card_suit(hand[i]) == self.target_suit,
                            _card_rank(hand[i]) == "King",
                            _card_rank(hand[i]) == "Queen",
                            _card_rank(hand[i]) in FACE_RANKS,
                            _card_seal(hand[i]) == "Red",
                            self._card_quality(hand[i], stats, ante),
                        ),
                    )
                    return TeacherDecision("use_consumable", {"index": idx, "targets": [best_i]}, f"A{ante} Justice -> Glass on [{best_i}]")
            elif ck == "c_strength" and hand:
                # 5->6 if Perkeo needs 6s, else promote ANY Red Seal non-King (Ace, 2..Q!) -> King, then Q->K, J->Q, 10->J!
                if perkeo_blocking and "j_sixth_sense" in j_set and stats["six_cnt"] < 8:
                    fives = [i for i, card in enumerate(hand) if _card_rank(card) == "5"][:2]
                    if fives:
                        return TeacherDecision("use_consumable", {"index": idx, "targets": fives}, f"A{ante} Strength 5->6 for Perkeo+Sixth Sense")
                rs_non_k = [i for i, card in enumerate(hand) if _card_seal(card) == "Red" and _card_rank(card) not in ("King", "?", "STONE")]
                rs_non_k.sort(key=lambda i: RANK_VAL.get(_card_rank(hand[i]), 0), reverse=True)
                qs = [i for i, card in enumerate(hand) if _card_rank(card) == "Queen" and i not in rs_non_k]
                js = [i for i, card in enumerate(hand) if _card_rank(card) == "Jack" and i not in rs_non_k]
                ts = [i for i, card in enumerate(hand) if _card_rank(card) == "10" and i not in rs_non_k]
                picks = (rs_non_k + qs + js + ts)[:2]
                if picks:
                    return TeacherDecision("use_consumable", {"index": idx, "targets": sorted(picks)}, f"A{ante} Strength funnel toward Red Seal Kings")
            elif ck == "c_deja_vu" and hand:
                cands = [i for i, card in enumerate(hand) if not card.get("face_down") and _card_seal(card) != "Red"]
                if cands:
                    best_i = max(cands, key=lambda i: (_card_rank(hand[i]) == "King", _card_suit(hand[i]) == self.target_suit, _card_enh(hand[i]) in ("m_steel", "m_gold", "m_glass"), self._card_quality(hand[i], stats, ante)))
                    return TeacherDecision("use_consumable", {"index": idx, "targets": [best_i]}, f"A{ante} Deja Vu -> Red Seal on [{best_i}]")
            elif ck == "c_medium" and hand:
                cands = [i for i, card in enumerate(hand) if not card.get("face_down") and not _card_seal(card)]
                if cands:
                    best_i = min(cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                    return TeacherDecision("use_consumable", {"index": idx, "targets": [best_i]}, f"A{ante} Medium -> Purple Seal")
            elif ck == "c_trance" and hand:
                cands = [i for i, card in enumerate(hand) if not card.get("face_down") and not _card_seal(card)]
                if cands:
                    best_i = min(cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                    return TeacherDecision("use_consumable", {"index": idx, "targets": [best_i]}, f"A{ante} Trance -> Blue Seal")
            elif ck in ("c_sun", "c_world", "c_star", "c_moon") and hand:
                want_suit = {v: k for k, v in SUIT_TAROT_MAP.items()}[ck]
                if want_suit == self.target_suit:
                    cands = [
                        i for i, card in enumerate(hand)
                        if not card.get("face_down") and _card_rank(card) != "STONE" and _card_suit(card) != want_suit
                    ]
                    if cands:
                        cands.sort(key=lambda i: (_card_rank(hand[i]) == "King", _card_seal(hand[i]) == "Red"), reverse=True)
                        return TeacherDecision("use_consumable", {"index": idx, "targets": sorted(cands[:3])}, f"A{ante} Convert cards to {want_suit}")
            elif ck in ("c_hermit", "c_temperance"):
                dollars = int((pv.get("game") or {}).get("dollars", 0) or 0)
                if ck == "c_hermit" and dollars >= 15:
                    return TeacherDecision("use_consumable", {"index": idx}, f"A{ante} Use Hermit")
                if ck == "c_temperance" and stats["sell_val_sum"] >= 10:
                    return TeacherDecision("use_consumable", {"index": idx}, f"A{ante} Use Temperance")
            elif ck in PLANET_HAND_MAP:
                # Past Ante 11, don't overwrite a good Fool target with random Planets!
                last_tp = str((pv.get("game") or {}).get("last_tarot_planet") or "")
                if ante <= 11 or last_tp not in ("c_hermit", "c_temperance", "c_death", "c_hanged_man"):
                    return TeacherDecision("use_consumable", {"index": idx}, f"A{ante} Use Planet {ck}")
            elif ck == "c_empress" or ck == "c_heirophant" or ck == "c_magician":
                cands = [i for i, card in enumerate(hand) if not card.get("face_down") and not _card_enh(card)]
                if cands and ante <= 8:
                    tgs = sorted(cands[:2])
                    return TeacherDecision("use_consumable", {"index": idx, "targets": tgs}, f"A{ante} Enhance early cards with {ck}")
            elif ck == "c_ectoplasm":
                hand_size = int((pv.get("game") or {}).get("hand_size", 8) or 8)
                if self._should_use_ectoplasm(stats, hand_size, ante):
                    self.ectoplasm_used += 1
                    return TeacherDecision("use_consumable", {"index": idx}, f"A{ante} Pop Ectoplasm #{self.ectoplasm_used}")
            elif ck == "c_fool":
                last_tp = str((pv.get("game") or {}).get("last_tarot_planet") or "")
                if last_tp in ("c_hermit", "c_temperance", "c_death", "c_hanged_man", "c_chariot", "c_devil", "c_justice", "c_pluto", "c_eris", "c_mars", "c_mercury"):
                    return TeacherDecision("use_consumable", {"index": idx}, f"A{ante} Use Fool -> {last_tp}")
            elif ck == "c_emperor" and stats["free_cons_slots"] >= 0:
                return TeacherDecision("use_consumable", {"index": idx}, f"A{ante} Use Emperor")
        return None

    def _should_use_ectoplasm(self, stats: dict[str, Any], hand_size: int, ante: int) -> bool:
        if not stats["has_clean_core"]:
            return False
        if self.ectoplasm_used == 0:
            return hand_size >= 6
        if self.ectoplasm_used == 1:
            return hand_size >= 7 and ante >= 8 and stats["copier_cnt"] >= 1
        if self.ectoplasm_used == 2:
            # 3rd Ecto (-3 hs -> total -6) ONLY late when launching 9-slot Serpent naneinf!
            return hand_size >= 7 and ante >= 18 and "j_baron" in stats["j_set"] and "j_mime" in stats["j_set"] and "v_retcon" in stats["vouchers"]
        return False

    # ------------------------------------------------------------------
    # Phase 3: Shop (Econ Explosion, Vouchers, Core Pivots, Rerolls, Perkeo Exit)
    # ------------------------------------------------------------------

    def _econ_floor(self, pv: Mapping[str, Any], stats: dict[str, Any], ante: int) -> int:
        vouchers = stats["vouchers"]
        cap = 100 if "v_money_tree" in vouchers else (50 if "v_seed_money" in vouchers else 25)
        if ante <= 2:
            return 25
        if ante <= 9:
            return cap
        # Past Ante 10: preserve Retcon boss-reroll warchest ($120-$220) when Retcon/Baron active!
        if "v_retcon" in vouchers and "j_baron" in stats["j_set"]:
            return max(cap, 200 if ante >= 14 else 120)
        return cap

    def _joker_value(
        self,
        item: Mapping[str, Any],
        pv: Mapping[str, Any],
        stats: dict[str, Any],
        ante: int,
        *,
        is_owned: bool = False,
    ) -> float:
        """Dynamic strategic value of a Joker given current Ante, Deck, Route, and Stake stickers."""
        k = _joker_key(item)
        if k == "unknown":
            return 50.0
        if item.get("debuff") and is_owned:
            # Expired Perishable joker -> sell immediately!
            return -50.0

        ed = _joker_ed(item)
        st = _stickers(item)
        is_eternal = bool(st.get("eternal"))
        is_perish = bool(st.get("perishable"))
        is_rental = bool(st.get("rental"))

        j_set = stats["j_set"]
        vouchers = stats["vouchers"]
        boss_key, boss_chips = self._upcoming_boss_info(pv)
        dollars = int((pv.get("game") or {}).get("dollars", 0) or 0)
        scoring_safe, board_l10, boss_l10 = self._is_scoring_safe(pv, stats, ante)
        safe_margin = 0.26 if ante <= 7 else 0.20
        need_survival = (ante <= 10) and (not scoring_safe)
        desperate_early = (ante <= 3) and (not scoring_safe)

        # Anti-exploit: NEVER buy 2nd Chicot!
        if k == "j_chicot" and "j_chicot" in j_set and not is_owned:
            return -200.0

        # Hard Traps (NEVER buy!)
        if k in ("j_vampire", "j_madness", "j_troubadour"):
            return -40.0
        if k == "j_ceremonial" and not desperate_early:
            return -30.0
        if k == "j_midas_mask" and (stats["steel_cards"] >= 3 or stats["glass_cards"] >= 3 or ante >= 10):
            return -30.0 if not is_owned else 5.0  # Sell once making Steel/Glass!

        val = 10.0

        # --- TIER S+ (Always Buy / Run-Defining!) ---
        if k == "j_perkeo":
            val = 185.0
        elif k in ("j_blueprint", "j_brainstorm"):
            val = 175.0 if ("j_baron" in j_set or "j_perkeo" in j_set or "j_triboulet" in j_set or "j_photograph" in j_set or ante >= 3) else 155.0
        elif k == "j_triboulet":
            val = 160.0 if "j_baron" not in j_set else 95.0
        elif k == "j_invisible":
            has_s_target = bool(j_set & {"j_blueprint", "j_brainstorm", "j_baron", "j_mime", "j_perkeo", "j_triboulet", "j_idol", "j_sock_and_buskin", "j_photograph", "j_hanging_chad"})
            if ante >= 10 and not scoring_safe and not is_owned:
                val = 30.0  # Never buy dead 2-round Invisible Joker when about to die in Endless!
            else:
                val = 152.0 if (has_s_target and (not need_survival or ante >= 6)) else (95.0 if not need_survival and ante >= 4 else 45.0)
        elif k == "j_ring_master":  # Showman
            if "j_perkeo" in j_set and "c_cryptid" not in stats["cons_keys"]:
                val = -40.0 if not is_owned else 5.0
            elif dollars >= 150 and (stats["copier_cnt"] >= 1 or "j_baron" in j_set or "j_idol" in j_set) and not need_survival:
                val = 132.0
            elif ante >= 9 and dollars >= 80 and not need_survival:
                val = 102.0
            else:
                val = 25.0

        # --- TIER S (Core Exponential Engines) ---
        elif k == "j_baron":
            # Never sabotage an active Triboulet build with naked Baron unless Mime + >=14 RS Steel Kings ready!
            if "j_triboulet" in j_set and not ("j_mime" in j_set and stats["rs_steel_kings"] >= 14):
                val = 30.0
            elif "j_perkeo" in j_set and "c_cryptid" in stats["cons_keys"]:
                val = 192.0  # Cryptid stockpile ready -> Baron+Mime = INSTANT 1e308 naneinf!
            elif "j_perkeo" in j_set and "j_mime" not in j_set and stats["steel_kings"] < 4 and ante <= 11:
                # Don't let naked Baron (0 Steel Kings, no Mime) evict Photochad/Sock survival while Perkeo+Sixth Sense hunts Cryptid!
                val = 114.0 if not need_survival else 42.0
            elif "j_perkeo" in j_set or "j_mime" in j_set or stats["king_cnt"] >= 8 or (ante >= 6 and not need_survival):
                val = 172.0
            elif ante >= 4 and not need_survival:
                val = 132.0
            elif ante <= 3 and need_survival:
                val = 32.0  # NEVER buy naked Baron in Ante 1-3 while dying!
            else:
                val = 96.0
        elif k == "j_mime":
            if "j_triboulet" in j_set and "j_baron" not in j_set and stats["steel_kings"] < 10:
                val = 45.0
            elif "j_perkeo" in j_set and "c_cryptid" in stats["cons_keys"]:
                val = 192.0
            elif "j_baron" in j_set or "j_perkeo" in j_set:
                val = 172.0
            elif stats["gold_cards"] >= 4 or stats["steel_cards"] >= 4 or stats["blue_seals"] >= 2 or (stats["king_cnt"] >= 8 and not need_survival):
                val = 134.0
            elif ante >= 6 and not need_survival:
                val = 110.0
            else:
                val = 45.0
        elif k == "j_dna":
            if ("j_baron" in j_set or "j_triboulet" in j_set or stats["rs_kings"] >= 1 or stats["purple_seals"] >= 1 or stats["steel_kings"] >= 1 or stats.get("glass_kings", 0) >= 1) and (not need_survival or ante >= 7):
                if ante >= 20 and stats["king_cnt"] >= 62 and "j_burglar" in j_set:
                    val = 45.0
                else:
                    val = 154.0 if ("j_baron" in j_set or "j_triboulet" in j_set) else 144.0
            elif ante >= 4 and not need_survival:
                val = 105.0
            else:
                val = 50.0
        elif k == "j_burglar":
            if "j_burglar" in j_set and not is_owned:
                val = 20.0  # Never buy a 2nd Burglar via Showman (1 Burglar + Copiers = +9..+15 hands!)
            elif "j_baron" in j_set and "j_mime" in j_set and ("v_retcon" in vouchers or ante >= 10):
                val = 164.0 if (stats["joker_slots"] >= 6 or "v_retcon" in vouchers) else 138.0
            elif bool(j_set & {"j_banner", "j_mail", "j_yorick", "j_burnt", "j_trading", "j_delayed_grat"}):
                val = -30.0  # Burglar destroys all discards (bricks Banner/Mail/Yorick/Burnt/Trading!)
            elif ante <= 6 and not need_survival:
                val = 62.0
            else:
                val = 25.0
        elif k == "j_idol":
            if stats["idol_purity"] >= 0.60:
                val = 150.0 if "j_baron" not in j_set else 115.0
            elif stats["idol_purity"] >= 0.38 and ante >= 6:
                val = 118.0
            elif ante >= 8 and stats["king_frac"] >= 0.35 and not need_survival:
                val = 88.0
            else:
                val = 20.0
        elif k == "j_sock_and_buskin":
            baron_pivot_sb = ("j_baron" in j_set and "j_mime" in j_set and ante >= 10 and (stats["steel_kings"] >= 8 or stats["king_cnt"] >= 16))
            if "j_triboulet" in j_set or self.archetype == "IDOL_TRIB":
                val = 158.0
            elif baron_pivot_sb and not ("j_ticket" in j_set and dollars < 400 and ante <= 12):
                val = 42.0
            elif self.archetype == "PHOTOCHAD" or "j_ticket" in j_set or "j_photograph" in j_set or "j_bloodstone" in j_set:
                val = 144.0
            elif ante <= 3 and need_survival:
                val = 42.0
            else:
                val = 96.0 if ante <= 12 else 50.0
        elif k == "j_dusk":
            baron_pivot_dk = ("j_baron" in j_set and "j_mime" in j_set and ante >= 10 and (stats["steel_kings"] >= 8 or stats["king_cnt"] >= 16))
            if "j_triboulet" in j_set or self.archetype == "IDOL_TRIB":
                val = 144.0
            elif baron_pivot_dk:
                val = 38.0
            elif self.archetype in ("PHOTOCHAD", "BLOODSTONE", "ANCIENT") or "j_photograph" in j_set:
                val = 140.0
            elif ante <= 9 and not need_survival:
                val = 78.0
            else:
                val = 35.0

        # --- PERKEO MANDATORY HELPER ---
        elif k == "j_sixth_sense":
            if "j_perkeo" in j_set and "c_cryptid" not in stats["cons_keys"]:
                # TOP PRIORITY once survival is safe or slot is free — NEVER sell our only Ante 4-7 carry to die!
                if not need_survival or stats["free_joker_slots"] >= 1 or is_owned:
                    val = 180.0
                else:
                    val = 58.0
            elif "j_perkeo" in j_set and "c_cryptid" in stats["cons_keys"]:
                val = 5.0
            elif ante >= 3 and ante <= 9 and stats["six_cnt"] >= 2 and not need_survival and stats["econ_cnt"] < 2:
                val = 82.0
            else:
                val = 15.0

        # --- BOSS LIFE-SAVER & VOUCHER TAG PRINTER ---
        elif k == "j_luchador":
            face_dep = bool(j_set & {"j_baron", "j_photograph", "j_triboulet", "j_sock_and_buskin"}) or self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID", "IDOL_TRIB", "PHOTOCHAD")
            suit_boss_m = {"Spades": "bl_goad", "Hearts": "bl_head", "Diamonds": "bl_window", "Clubs": "bl_club"}
            suit_lethal = (boss_key == suit_boss_m.get(self.target_suit)) and (self.archetype in ("IDOL_TRIB", "BLOODSTONE") or "j_triboulet" in j_set)
            psychic_lethal = (boss_key == "bl_psychic" and "j_baron" in j_set and "j_mime" in j_set and ante >= 11)
            no_boss_rr = "v_directors_cut" not in vouchers and "v_retcon" not in vouchers and "j_chicot" not in j_set
            if ((boss_key == "bl_plant" and face_dep) or suit_lethal or psychic_lethal) and no_boss_rr:
                val = 190.0  # Mandatory Plant / Target-Suit / Endless Psychic Boss counter!
            elif boss_key in ("bl_final_vessel", "bl_final_leaf") and need_survival:
                val = 135.0
            else:
                val = 20.0
        elif k == "j_diet_cola":
            if is_owned:
                val = 1.0  # Sell immediately for Double Tag!
            elif stats["free_joker_slots"] >= 1 and dollars >= 12 and (not need_survival or ante >= 4):
                val = 128.0
            elif ante >= 5 and not need_survival and ("v_retcon" not in vouchers or "v_antimatter" not in vouchers) and dollars >= 25:
                val = 112.0  # Worth cycling a weak filler slot to stack Double Tags for Voucher Tag -> Retcon/Antimatter!
            else:
                val = 30.0
        elif k == "j_turtle_bean":
            if "j_baron" in j_set and "j_mime" in j_set and ante >= 15:
                val = 135.0 if ed == "negative" else 112.0
            elif ante <= 4 and not need_survival:
                val = 55.0
            else:
                val = 25.0

        # --- TIER A: TIER-A HIGH-SCORE RETRIGGER ENGINES (e8 - e25!) ---
        # CRITICAL ENDLESS PIVOT: Once Baron+Mime with >=6 Steel Kings / >=14 Kings is online at Ante 10+,
        # Photochad (+0.6 log10) MUST yield its slots to Copiers/Burglar/DNA/Showman/Mail (+10..+80 log10)!
        elif k == "j_photograph":
            if "j_baron" in j_set and "j_mime" in j_set and (stats["steel_kings"] >= 6 or stats["king_cnt"] >= 14) and ante >= 10:
                val = 42.0
            elif "j_triboulet" in j_set and ante >= 10:
                val = 62.0  # On Triboulet 5-card Flush Five, Dusk/Sock/Copiers/Idol/DNA scale ALL 5 cards (e20-e64)!
            elif "j_triboulet" in j_set and ante >= 8:
                val = 92.0
            elif "j_hanging_chad" in j_set:
                val = 148.0 if ante <= 14 else 102.0
            elif "j_sock_and_buskin" in j_set or "j_smiley" in j_set or stats["max_hand_lvl"] >= 5:
                val = 114.0 if ante <= 10 else 65.0
            elif ante <= 8:
                val = 80.0
            else:
                val = 50.0
        elif k == "j_hanging_chad":
            if "j_baron" in j_set and "j_mime" in j_set and (stats["steel_kings"] >= 6 or stats["king_cnt"] >= 14) and ante >= 10:
                val = 42.0
            elif "j_triboulet" in j_set and ante >= 10:
                val = 82.0  # Prefer Dusk/Sock/Copiers/DNA over Chad once 5-card Triboulet Flush Five is online
            elif "j_photograph" in j_set or "j_triboulet" in j_set or "j_ticket" in j_set or "j_bloodstone" in j_set or "j_ancient" in j_set:
                val = 148.0 if ante <= 14 else 102.0
            elif ante <= 10:
                val = 106.0
            else:
                val = 58.0
        elif k == "j_bloodstone":
            if "j_baron" in j_set and "j_mime" in j_set and ante >= 10:
                val = 20.0
            elif "j_oops" in j_set:
                val = 140.0 if ante <= 14 else 95.0
            elif ante <= 10:
                val = 104.0
            else:
                val = 45.0
        elif k == "j_oops":
            if "j_bloodstone" in j_set or "j_lucky_cat" in j_set:
                val = 142.0 if ante <= 14 else 90.0
            elif "j_reserved_parking" in j_set or "j_business" in j_set:
                val = 84.0 if (ante <= 9 and not need_survival) else 35.0
            else:
                val = 48.0 if not need_survival else 20.0
        elif k == "j_ancient":
            if "j_baron" in j_set and "j_mime" in j_set and ante >= 10:
                val = 20.0  # NEVER evict Golden Ticket/Mail/DNA for Ancient on Baron+Mime!
            elif "j_sock_and_buskin" in j_set or "j_dusk" in j_set or "j_hanging_chad" in j_set or stats["copier_cnt"] >= 1:
                val = 122.0 if ante <= 13 else 75.0
            elif ante <= 9:
                val = 100.0
            else:
                val = 40.0
        elif k == "j_selzer":
            if self.archetype in ("IDOL_TRIB", "PHOTOCHAD", "BLOODSTONE", "ANCIENT") and ante >= 6:
                val = 112.0
            else:
                val = 45.0
        elif k == "j_hack":
            val = 62.0 if (ante <= 7 and not need_survival) else 25.0

        # --- TIER S / A: DRSPECTRED ECON ENGINES ($300 -> $5,000+!) ---
        # Protect Mail-In Rebate & Golden Ticket while building bankroll, BUT once in Endless (Ante 11+)
        # with $150+ banked and facing lethal (`not scoring_safe`), let a real scoring multiplier replace them!
        elif k == "j_mail":
            if ante >= 11 and not scoring_safe and dollars >= 160:
                val = 40.0  # Have real Endless warchest — convert slot to scoring multiplier to survive!
            elif 5 <= ante <= 10 and not scoring_safe and stats["king_frac"] < 0.25 and is_owned:
                val = 84.0
            elif ante <= 18:
                base_e = 152.0 if (stats["king_frac"] >= 0.25 and dollars < 600) else (138.0 if stats["king_frac"] >= 0.25 else 122.0)
                val = base_e if (is_owned or not need_survival or stats["econ_cnt"] < 1) else 76.0
            else:
                val = 55.0
        elif k == "j_ticket":
            if ante >= 11 and not scoring_safe and dollars >= 160:
                val = 40.0
            elif stats["gold_cards"] >= 4:
                base_t = 152.0 if (ante <= 16 and dollars < 600) else (138.0 if ante <= 18 else 75.0)
                val = base_t if (is_owned or not need_survival or stats["econ_cnt"] < 2) else 78.0
            elif stats["gold_cards"] >= 1:
                val = (114.0 if ante <= 14 else 55.0) if (is_owned or not need_survival) else 55.0
            else:
                val = 30.0
        elif k == "j_trading":
            if stats["total_deck"] >= 35 and ante <= 13:
                val = 120.0 if (is_owned or not need_survival or stats["econ_cnt"] < 1) else 65.0
            elif ante <= 15:
                val = 88.0 if not need_survival else 45.0
            else:
                val = 25.0
        elif k == "j_gift":
            if stats["sell_val_sum"] >= 48:
                val = 12.0 if is_owned else 15.0
            elif ante <= 11 and not need_survival and stats["econ_cnt"] < 2:
                val = 100.0
            else:
                val = 30.0
        elif k == "j_egg":
            if stats["sell_val_sum"] >= 48:
                val = 18.0 if is_owned else 15.0
            elif ante <= 8 and not need_survival and stats["econ_cnt"] < 2:
                val = 90.0
            else:
                val = 25.0
        elif k == "j_rocket":
            # Rocket scales +$2/ante forever — S-tier Ante 1-4 econ (is_super!)
            if ante <= 4:
                val = 118.0 if (is_owned or stats["econ_cnt"] < 2) else 72.0
            elif ante <= 8:
                val = 96.0 if (is_owned or (not need_survival and stats["econ_cnt"] < 2)) else 45.0
            else:
                val = 35.0
        elif k == "j_to_the_moon":
            val = (108.0 if ("v_money_tree" in vouchers or "v_seed_money" in vouchers) and ante <= 12 else (96.0 if ante <= 8 else 30.0)) if (is_owned or (not need_survival and stats["econ_cnt"] < 2)) else 40.0
        elif k == "j_cloud_9":
            val = (106.0 if (ante <= 5 and stats["nine_cnt"] >= 4) else 25.0) if (is_owned or (stats["econ_cnt"] < 2 and (not need_survival or stats["free_joker_slots"] > 0))) else 45.0
        elif k == "j_reserved_parking":
            val = (112.0 if ("j_mime" in j_set and ante <= 14) else (98.0 if ante <= 8 else 30.0)) if (is_owned or (stats["econ_cnt"] < 2 and (not need_survival or stats["free_joker_slots"] > 0))) else 45.0
        elif k == "j_business":
            val = (96.0 if (ante <= 8 and ("j_hanging_chad" in j_set or "j_sock_and_buskin" in j_set)) else (86.0 if ante <= 5 else 25.0)) if (is_owned or (not need_survival and stats["econ_cnt"] < 2)) else 42.0
        elif k == "j_golden":
            early_e = 110.0 if (ante <= 3 and stats["stake"] >= 2) else (104.0 if ante <= 3 else (74.0 if ante <= 6 else 15.0))
            val = early_e if (is_owned or ((not need_survival or stats["free_joker_slots"] > 0) and stats["econ_cnt"] < 2)) else 35.0
        elif k == "j_chaos":
            val = 82.0 if (ante <= 8 and not need_survival and stats["econ_cnt"] < 2) else 25.0
        elif k == "j_delayed_grat":
            val = 76.0 if (ante <= 4 and not need_survival and stats["econ_cnt"] < 2) else 15.0
        elif k == "j_faceless":
            val = 70.0 if (ante <= 5 and not need_survival and stats["econ_cnt"] < 2) else 15.0
        elif k == "j_burnt":
            # Burnt Joker gives FREE +1 main_hand level EVERY SINGLE ROUND (huge A1-7 carry, but yield slot to Perkeo/unsafe A5+!)
            if "j_perkeo" in j_set and ante >= 6:
                val = 42.0
            elif not is_owned and need_survival and ante >= 5:
                val = 45.0
            else:
                val = 136.0 if (ante <= 8 and (is_owned or stats["econ_cnt"] < 2)) else (82.0 if ante <= 11 else 30.0)
        elif k == "j_cartomancer":
            val = 92.0 if (ante <= 10 and not need_survival and stats["econ_cnt"] < 2) else 35.0
        elif k == "j_certificate":
            val = 90.0 if (ante <= 8 and stats["red_seals"] < 2 and not need_survival) else 22.0
        elif k == "j_vagabond":
            val = 68.0 if (ante <= 5 and dollars <= 6 and not need_survival) else 12.0
        elif k == "j_hallucination":
            val = 72.0 if (ante <= 7 and not need_survival and stats["econ_cnt"] < 2) else 18.0
        elif k == "j_midas_mask":
            val = 86.0 if (ante <= 7 and stats["gold_cards"] < 6 and not need_survival) else 15.0
        elif k == "j_riff_raff":
            val = 92.0 if (ante <= 2 and len(stats["j_keys"]) <= 2) else 15.0

        # --- TIER B: REAL, ACTIVE ANTE 1-9 SURVIVAL BRIDGES (Zero Fake x1.0 Traps!) ---
        elif k in ("j_yorick", "j_caino"):
            val = 132.0 if ante <= 11 else 72.0
        elif k == "j_chicot":
            val = 108.0
        elif k == "j_cavendish":
            val = 126.0 if ante <= 10 else 65.0
        elif k == "j_gros_michel":
            val = 108.0 if ante <= 3 else (88.0 if ante <= 5 else 22.0)
        elif k in ("j_hologram", "j_constellation"):
            xm = _safe_float((item.get("ability") or {}).get("x_mult"), 1.0)
            if is_owned:
                val = (100.0 + min(34.0, (xm - 1.0) * 14.0)) if ante <= 10 else (42.0 + min(26.0, (xm - 1.0) * 5.0))
            elif ante <= 6 or (ante <= 8 and xm >= 1.5):
                x_need_b = 32.0 if (ante >= 3 and stats["xmult_cnt"] == 0) else (20.0 if ante >= 3 and stats["xmult_cnt"] == 1 else 0.0)
                val = 104.0 + x_need_b
            else:
                val = 28.0  # Never buy fresh x1.0 Constellation/Hologram at Ante 9-10!
        elif k in ("j_card_sharp", "j_blackboard", "j_acrobat", "j_duo", "j_ramen"):
            x_need_b = 34.0 if (ante >= 3 and stats["xmult_cnt"] == 0) else (22.0 if ante >= 3 and stats["xmult_cnt"] == 1 else 0.0)
            if ante <= 9:
                val = (108.0 if need_survival else 92.0) + x_need_b
            else:
                val = 38.0
        elif k == "j_trio":
            # 3oK is unreliable on an unfixed 52-card deck! Only high-value if deck is fixed or desperate.
            if stats["king_frac"] >= 0.22 or stats["total_deck"] <= 42:
                val = 104.0 if ante <= 9 else 40.0
            elif ante <= 7 and need_survival and stats["free_joker_slots"] > 0:
                val = 74.0
            else:
                val = 48.0
        elif k == "j_family":
            if stats["king_frac"] >= 0.28 or stats["total_deck"] <= 38:
                val = 112.0 if ante <= 10 else 45.0
            else:
                val = 36.0
        elif k == "j_tribe":
            if stats.get("suit_density", 0.25) >= 0.36:
                val = 94.0 if ante <= 8 else 32.0
            elif ante <= 6 and need_survival and stats["free_joker_slots"] > 0:
                val = 66.0
            else:
                val = 42.0
        elif k == "j_drivers_license":
            if stats["enhanced_cards"] >= 14:
                val = (116.0 if ante <= 10 else 50.0)
            else:
                val = 22.0  # Dead x1.0 until 16 enhanced cards!
        elif k == "j_baseball":
            if stats["uncommon_cnt"] >= 2:
                val = (100.0 + 10.0 * min(4, stats["uncommon_cnt"])) if ante <= 10 else 45.0
            else:
                val = 28.0
        elif k == "j_steel_joker":
            if stats["steel_cards"] >= 4:
                val = (96.0 + min(28.0, stats["steel_cards"] * 4.0)) if ante <= 10 else 45.0
            else:
                val = 22.0
        elif k == "j_glass":
            xm = _safe_float((item.get("ability") or {}).get("x_mult"), 1.0)
            if xm >= 1.75 or stats["glass_cards"] >= 4:
                val = (102.0 + min(25.0, (xm - 1.0) * 10.0)) if ante <= 10 else 45.0
            else:
                val = 22.0
        elif k == "j_lucky_cat":
            xm = _safe_float((item.get("ability") or {}).get("x_mult"), 1.0)
            if xm >= 1.5 or stats["lucky_cards"] >= 4:
                val = (98.0 + min(25.0, (xm - 1.0) * 10.0)) if ante <= 10 else 40.0
            else:
                val = 22.0
        elif k == "j_tribe":
            val = (92.0 if (ante <= 7 and stats["main_hand"] == "Flush") else 35.0)
        elif k == "j_stencil":
            val = (92.0 if (ante <= 4 and stats["free_joker_slots"] >= 2) else 18.0)
        elif k == "j_seeing_double":
            val = 62.0 if (ante <= 6 and need_survival) else 22.0
        elif k == "j_pareidolia":
            face_syn = bool(j_set & {"j_photograph", "j_sock_and_buskin", "j_smiley", "j_scary_face", "j_caino"})
            val = 96.0 if (face_syn and ante <= 9 and boss_key != "bl_plant") else 20.0
        elif k == "j_smeared":
            suit_syn = bool(j_set & {"j_bloodstone", "j_ancient"})
            val = 76.0 if (suit_syn and ante <= 9) else 20.0
        elif k == "j_juggler":
            if "j_baron" in j_set and "j_mime" in j_set and ante >= 10:
                val = 108.0 if ed == "negative" else 84.0
            else:
                val = 26.0
        elif k == "j_drunkard":
            val = 74.0 if ("j_yorick" in j_set and ante <= 9) else 24.0
        elif k == "j_space":
            val = 70.0 if (ante <= 3 and not need_survival) else 20.0
        elif k in ("j_todo_list", "j_rough_gem"):
            val = 66.0 if (ante <= 3 and stats["econ_cnt"] == 0 and not need_survival) else 18.0
        elif k in ("j_flower_pot", "j_obelisk", "j_campfire", "j_red_card", "j_order", "j_runner", "j_crazy", "j_devious"):
            # Unreliable / un-fed / Straight traps -> NEVER clog slots!
            val = 18.0
        elif k in ("j_stuntman", "j_blue_joker", "j_supernova", "j_half", "j_abstract", "j_mystic_summit", "j_fibonacci", "j_onyx_agate", "j_arrowhead", "j_smiley", "j_scary_face"):
            # True Ante-8 Workhorse +Chips / +Mult carries! (Penalize redundant 2nd/3rd flat joker so xMult replaces it!)
            is_c = k in ("j_stuntman", "j_blue_joker", "j_arrowhead", "j_scary_face")
            only_c = is_c and (not stats["has_chips"] or (is_owned and stats.get("chips_cnt", 0) <= 1))
            only_m = (not is_c) and (not stats["has_plus_mult"] or (is_owned and stats.get("plus_mult_cnt", 0) <= 1))
            redundant_pen = -18.0 if (is_owned and ((is_c and stats.get("chips_cnt", 0) >= 2) or ((not is_c) and stats.get("plus_mult_cnt", 0) >= 2))) else 0.0
            axis_b = (20.0 if only_c else 0.0) + (24.0 if only_m else 0.0)
            face_synergy = 16.0 if (k in ("j_smiley", "j_scary_face") and bool(j_set & {"j_photograph", "j_hanging_chad", "j_sock_and_buskin", "j_triboulet"})) else 0.0
            stunt_b = 18.0 if (k == "j_stuntman" and ante <= 7 and "j_baron" not in j_set) else 0.0
            if ante <= 4:
                val = 90.0 + axis_b + face_synergy + stunt_b + redundant_pen
            elif ante <= 6:
                val = (84.0 if need_survival else 72.0) + (axis_b * 0.8) + face_synergy + stunt_b + redundant_pen
            elif ante <= 8:
                val = (72.0 if need_survival else 46.0) + (axis_b * 0.5) + face_synergy + redundant_pen
            else:
                val = 15.0  # Always upgrade out of flat +Chips/+Mult by Ante 9+!
        elif k in ("j_bull", "j_bootstraps", "j_swashbuckler", "j_erosion", "j_flash", "j_fortune_teller"):
            # Conditional scalers: STRICTLY check real active value (NEVER buy +0 Mult Erosion on 52-card deck!)
            ab = item.get("ability") or {}
            is_c = k == "j_bull"
            real_ok = (
                (k == "j_bull" and dollars >= 22)
                or (k == "j_bootstraps" and dollars >= 25)
                or (k == "j_swashbuckler" and stats["sell_val_sum"] >= 12)
                or (k == "j_erosion" and stats["total_deck"] <= 48)
                or (k == "j_flash" and (_safe_float(ab.get("mult"), 0.0) >= 6.0 or (ante <= 4 and dollars >= 25)))
                or (k == "j_fortune_teller" and (_safe_float(ab.get("mult"), 0.0) >= 6.0 or ante <= 3))
            )
            axis_b = (18.0 if (is_c and (not stats["has_chips"] or is_owned)) else 0.0) + (22.0 if (not is_c and (not stats["has_plus_mult"] or is_owned)) else 0.0)
            if ante <= 7 and real_ok:
                val = 86.0 + axis_b
            else:
                val = 16.0  # Dead +0 scaler -> NEVER buy!
        elif k in ("j_green_joker", "j_ride_the_bus", "j_trousers", "j_square", "j_wee", "j_castle"):
            # Elite Ante 1-3 permanent scalers — ALWAYS buy early (even dipping below $25!) so they reach +30..+50 Mult / +150 Chips!
            ab = item.get("ability") or {}
            cur_scale = max(_safe_float(ab.get("mult"), 0.0), _safe_float(ab.get("t_chips"), 0.0) / 4.0)
            is_c = k in ("j_square", "j_wee", "j_castle")
            need_ax = (is_c and not stats["has_chips"]) or ((not is_c) and not stats["has_plus_mult"])
            axis_b = 20.0 if (need_ax or is_owned) else 4.0
            if is_owned:
                val = (84.0 + min(42.0, cur_scale * 1.4)) if ante <= 8 else 18.0
            elif ante <= 3:
                val = 96.0 + axis_b  # >=116 when missing axis -> instant buy in A1-3!
            elif ante <= 5 and k in ("j_green_joker", "j_ride_the_bus", "j_trousers") and need_ax:
                val = 84.0 + axis_b
            else:
                val = 20.0  # Never buy fresh +0 scaler at Ante 6-10!
        elif k in ("j_shoot_the_moon", "j_raised_fist", "j_popcorn", "j_ice_cream", "j_banner", "j_even_steven", "j_odd_todd", "j_scholar", "j_walkie_talkie", "j_jolly", "j_zany", "j_mad", "j_droll", "j_sly", "j_wily", "j_clever", "j_crafty", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_joker", "j_misprint"):
            # Temporary Early Ante 1-3 Survival Bridges ONLY — NEVER is_super, quickly evicted by Ante 4-6!
            is_c = k in ("j_ice_cream", "j_odd_todd", "j_banner", "j_sly", "j_wily", "j_clever", "j_crafty")
            axis_b = (10.0 if (is_c and not stats["has_chips"]) else 0.0) + (12.0 if (not is_c and not stats["has_plus_mult"]) else 0.0)
            if ante <= 2:
                val = (74.0 if need_survival else 50.0) + axis_b
            elif ante <= 4:
                val = (58.0 if need_survival else 30.0) + (axis_b * 0.4)
            elif ante <= 6:
                val = (42.0 if need_survival else 16.0)
            else:
                val = 10.0
        else:
            val = 30.0 if desperate_early else 14.0

        # --- Symmetric Mild Marginal Tiebreak (NO asymmetric +58 shop churn!) ---
        # Exact replacement scoring is handled cleanly in `_best_swap_victim`!
        if not is_owned and ante <= 10 and need_survival and stats["free_joker_slots"] > 0:
            jokers_cur = list(pv.get("jokers") or [])
            after_l10 = self._estimate_board_log10(pv, stats, test_jokers=jokers_cur + [item])
            delta_l10 = after_l10 - board_l10
            if delta_l10 >= 0.12:
                val += min(28.0, delta_l10 * 50.0)

        # Cap a 2nd early econ joker in A1-4 before we own a single reliable +Mult carry!
        if not is_owned and ante <= 4 and stats["econ_cnt"] >= 1 and not stats["has_plus_mult"] and k in (
            "j_mail", "j_ticket", "j_trading", "j_egg", "j_gift", "j_rocket",
            "j_cloud_9", "j_to_the_moon", "j_reserved_parking", "j_business",
            "j_golden", "j_chaos", "j_delayed_grat", "j_faceless", "j_hallucination",
        ):
            val = min(val, 45.0)

        # --- Edition Bonuses ---
        if ed == "negative":
            # Free slot + permanent Rare/Uncommon pool thinning!
            val = max(val + 50.0, 96.0)
        elif ed == "polychrome":
            val += 18.0 if ante <= 10 else 8.0
        elif ed == "holo":
            val += 14.0 if ante <= 6 else 3.0
        elif ed == "foil":
            val += 10.0 if ante <= 5 else 2.0

        # --- Multi-Stake Sticker Adjustments (Black/Orange/Gold Stake!) ---
        if not is_owned:
            if is_eternal:
                if k in ETERNAL_OK_JOKERS:
                    val -= 3.0 if ante <= 8 else 8.0
                elif k in (
                    "j_diet_cola", "j_luchador", "j_invisible", "j_egg", "j_gift",
                    "j_sixth_sense", "j_turtle_bean", "j_selzer", "j_gros_michel",
                    "j_popcorn", "j_ice_cream", "j_ramen", "j_riff_raff", "j_midas_mask",
                    "j_joker", "j_jolly", "j_sly", "j_greedy_joker", "j_lusty_joker",
                    "j_wrathful_joker", "j_gluttenous_joker", "j_droll", "j_clever",
                    "j_wily", "j_crafty", "j_zany", "j_mad", "j_crazy", "j_devious",
                ):
                    val -= 120.0  # Never permanently lock slot on disposable/weak Eternal trap!
                else:
                    val -= 36.0
            if is_perish:
                if k in ("j_diet_cola", "j_luchador"):
                    pass
                elif k in ("j_blueprint", "j_brainstorm", "j_baron", "j_mime", "j_perkeo", "j_triboulet", "j_dna", "j_hologram", "j_constellation", "j_rocket"):
                    val -= 35.0
                else:
                    val -= 10.0
            if is_rental:
                if k in ("j_diet_cola", "j_luchador"):
                    val += 0.0  # $1 Rental Diet Cola sold for $1 = FREE Double Tag!
                elif k in ("j_mail", "j_ticket", "j_rocket", "j_blueprint", "j_brainstorm", "j_baron", "j_mime", "j_perkeo"):
                    val -= 4.0
                elif dollars < 20:
                    val -= 26.0
                else:
                    val -= 16.0
        else:
            # Owned Eternal jokers cannot be sold
            if is_eternal:
                val += 500.0

        return val

    def _weakest_sellable_joker(
        self,
        pv: Mapping[str, Any],
        stats: dict[str, Any],
        ante: int,
        *,
        allow_negative: bool = False,
    ) -> tuple[int | None, float]:
        jokers = pv.get("jokers") or []
        best_idx: int | None = None
        best_val = 1e9
        for i, j in enumerate(jokers):
            if _stickers(j).get("eternal") or not j.get("sellable", True):
                continue
            if _joker_ed(j) == "negative" and not allow_negative:
                continue
            v = self._joker_value(j, pv, stats, ante, is_owned=True)
            if v < best_val:
                best_val = v
                best_idx = i
        return best_idx, best_val

    def _best_swap_victim(
        self,
        pv: Mapping[str, Any],
        stats: dict[str, Any],
        ante: int,
        new_item: Mapping[str, Any],
        new_val: float,
        scoring_safe: bool,
        board_l10: float,
        boss_l10: float,
        legal_actions: Sequence[Any],
        *,
        extra_cost: int = 0,
    ) -> tuple[float, int, str] | None:
        """Directly evaluate replacing each sellable joker with `new_item` via exact `swap_l10`!

        Breaks Ante 4-8 swap gridlock by upgrading weak early commons into real xMult/engines
        whenever `swap_l10` beats `board_l10` OR strategic value clearly wins without crippling survival.
        """
        jokers = pv.get("jokers") or []
        game = pv.get("game") or {}
        dollars = int(game.get("dollars", 0) or 0)
        bankrupt_at = int(game.get("bankrupt_at", 0) or 0)
        new_k = _joker_key(new_item)
        safe_margin = 0.24 if ante <= 7 else 0.18

        best: tuple[float, int, str] | None = None
        for i, j in enumerate(jokers):
            if _stickers(j).get("eternal") or not j.get("sellable", True):
                continue
            if _joker_ed(j) == "negative":
                continue
            if act.SellCard("jokers", i) not in legal_actions:
                continue
            sell_refund = int(j.get("sell_cost", 0) or 0)
            if extra_cost > 0 and (dollars + sell_refund - extra_cost < bankrupt_at):
                continue

            old_k = _joker_key(j)
            if old_k == new_k and "j_ring_master" not in stats["j_set"]:
                continue
            old_v = self._joker_value(j, pv, stats, ante, is_owned=True)

            test_j = [oj for oi, oj in enumerate(jokers) if oi != i] + [new_item]
            swap_l10 = self._estimate_board_log10(pv, stats, test_jokers=test_j)
            gain_l10 = swap_l10 - board_l10

            # Never break an active S/S+ core or high-priority econ engine just for a tiny early bump
            protected = old_v >= 122.0 and old_k in (
                "j_perkeo", "j_blueprint", "j_brainstorm", "j_baron", "j_mime",
                "j_triboulet", "j_idol", "j_mail", "j_ticket", "j_dna", "j_invisible",
                "j_sixth_sense", "j_sock_and_buskin", "j_photograph", "j_hanging_chad",
            )
            cripples = (
                ante <= 11
                and scoring_safe
                and swap_l10 < boss_l10 - safe_margin - 0.08
                and new_k not in ("j_perkeo", "j_blueprint", "j_brainstorm")
            )
            # CRITICAL: When ALREADY unsafe (`not scoring_safe`) in Endless (ante >= 9), NEVER suicide by dropping scoring for econ/utility!
            # In Antes 1-8, ONLY block dropping scoring for pure econ/utility jokers when unsafe (never block real xMult upgrades!).
            pure_non_score_new = new_k in {
                "j_mail", "j_ticket", "j_trading", "j_egg", "j_gift", "j_rocket",
                "j_cloud_9", "j_to_the_moon", "j_reserved_parking", "j_business",
                "j_golden", "j_chaos", "j_delayed_grat", "j_faceless", "j_hallucination",
                "j_cartomancer", "j_certificate", "j_sixth_sense", "j_ring_master",
                "j_burglar", "j_dna", "j_burnt", "j_midas_mask",
            }
            unsafe_suicide = (
                (not scoring_safe)
                and gain_l10 < -0.10
                and (ante >= 9 or pure_non_score_new)
                and not (new_k in ("j_blueprint", "j_brainstorm", "j_perkeo") and swap_l10 >= boss_l10 - 0.35)
            )
            # Never break an active Photochad combo by selling Photograph while keeping Hanging Chad unless strictly stronger!
            breaks_photochad = (
                old_k == "j_photograph"
                and "j_hanging_chad" in stats["j_set"]
                and old_v >= 100.0
                and gain_l10 < 0.05
                and not ("j_baron" in stats["j_set"] and "j_mime" in stats["j_set"] and ante >= 10)
                and not ("j_triboulet" in stats["j_set"] and ante >= 10)
            )
            if cripples or unsafe_suicide or breaks_photochad:
                continue

            swap_score = -1.0
            # Case A: Strict immediate scoring upgrade (>= 1.45x higher repeatable hand!)
            if gain_l10 >= 0.16 and not protected and new_val >= old_v - 10.0:
                swap_score = gain_l10 * 140.0 + max(0.0, new_val - old_v)
            # Case B: Clear strategic / exponential / econ upgrade (strict >= +20 gap prevents churn!)
            elif new_val >= old_v + 20.0 and (gain_l10 >= -0.04 or new_val >= 122.0):
                swap_score = (new_val - old_v) + gain_l10 * 50.0

            if swap_score > 0.0:
                if best is None or swap_score > best[0]:
                    best = (swap_score, i, f"Sell {old_k} for {new_k} (d_l10={gain_l10:+.2f})")
        return best

    def _act_shop(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        stats: dict[str, Any],
        ante: int,
    ) -> TeacherDecision:
        game = pv.get("game") or {}
        cur = pv.get("current_round") or {}
        shop = pv.get("shop") or {}
        jokers = pv.get("jokers") or []
        cons = pv.get("consumables") or []
        dollars = int(game.get("dollars", 0) or 0)
        bankrupt_at = int(game.get("bankrupt_at", 0) or 0)
        reroll_cost = int(cur.get("reroll_cost", 5) or 5)
        free_rerolls = int(cur.get("free_rerolls", 0) or 0)
        eff_reroll = 0 if free_rerolls > 0 else reroll_cost
        floor = self._econ_floor(pv, stats, ante)
        j_set = stats["j_set"]
        vouchers = stats["vouchers"]
        last_tp = str(game.get("last_tarot_planet") or "")
        protect_fool = last_tp in ("c_hermit", "c_temperance", "c_death", "c_hanged_man")

        # Hard shop stall guard (always well below 250!)
        if self.shop_actions_this_shop >= 195:
            return self._leave_shop_with_perkeo_or_burglar(pv, legal_actions, stats, ante)

        # 0. Immediately sell Diet Cola (Double Tag!), expired Perishables, Negative/regular Stuntman on Baron+Mime (-2 hand size = 16,000x loss!), or ready Invisible Joker!
        for i, j in enumerate(jokers):
            jk = _joker_key(j)
            if jk == "j_diet_cola" and act.SellCard("jokers", i) in legal_actions:
                return TeacherDecision("sell_card", {"area": "jokers", "index": i}, f"A{ante} Sell Diet Cola for Double Tag")
            if jk == "j_stuntman" and "j_baron" in j_set and "j_mime" in j_set and ante >= 9 and act.SellCard("jokers", i) in legal_actions:
                return TeacherDecision("sell_card", {"area": "jokers", "index": i}, f"A{ante} Sell Stuntman (-2 hand size destroys Baron+Mime!)")
            if j.get("debuff") and _stickers(j).get("perishable") and act.SellCard("jokers", i) in legal_actions:
                return TeacherDecision("sell_card", {"area": "jokers", "index": i}, f"A{ante} Sell expired Perishable joker")
            if jk == "j_invisible":
                invis_r = int((j.get("ability") or {}).get("invis_rounds", 0) or 0)
                if invis_r >= 2 and act.SellCard("jokers", i) in legal_actions:
                    # Before popping Invisible Joker, sell any disposable weak junk joker if we have an S+ target!
                    has_s = bool(j_set & {"j_blueprint", "j_brainstorm", "j_baron", "j_mime", "j_perkeo", "j_triboulet", "j_idol", "j_sock_and_buskin"})
                    if has_s:
                        for wi, wj in enumerate(jokers):
                            if wi == i or _stickers(wj).get("eternal"):
                                continue
                            wk = _joker_key(wj)
                            if wk not in ECTO_PROTECTED_JOKERS and self._joker_value(wj, pv, stats, ante, is_owned=True) < 85.0:
                                if act.SellCard("jokers", wi) in legal_actions:
                                    return TeacherDecision("sell_card", {"area": "jokers", "index": wi}, f"A{ante} Clear weak joker {wk} before popping Invisible Joker")
                    return TeacherDecision("sell_card", {"area": "jokers", "index": i}, f"A{ante} Pop Invisible Joker (2/2) to duplicate core joker!")

        # 0b. STRICT Perkeo Tray Curation (100% Bug-Free Sixth Sense Pool Blocking + Observatory + Hermit/Temperance -> Cryptid!)
        SPECTRAL_POOL_BLOCKERS = {
            "c_familiar", "c_grim", "c_incantation", "c_talisman", "c_aura", "c_wraith",
            "c_sigil", "c_ouija", "c_ectoplasm", "c_immolate", "c_ankh", "c_deja_vu",
            "c_hex", "c_trance", "c_medium",
        }
        hunting_cryptid_shop = False
        if "j_perkeo" in j_set:
            has_cryptid_tray = "c_cryptid" in stats["cons_keys"]
            obs_planet_p = stats.get("obs_planet") or ""
            hunting_cryptid = ("j_sixth_sense" in j_set) and (not has_cryptid_tray)
            hunting_cryptid_shop = hunting_cryptid
            seen_neg_spec: set[str] = set()

            if has_cryptid_tray and "j_sixth_sense" in j_set:
                for i, j in enumerate(jokers):
                    if _joker_key(j) == "j_sixth_sense" and act.SellCard("jokers", i) in legal_actions:
                        return TeacherDecision("sell_card", {"area": "jokers", "index": i}, f"A{ante} Cryptid secured! Sell Sixth Sense")

            keep_farm = {"c_hermit", "c_temperance", "c_death"}
            if obs_planet_p:
                keep_farm.add(obs_planet_p)
            has_obs_in_tray = bool(obs_planet_p) and any(str(c.get("key") or "") == obs_planet_p for c in cons)
            has_farm_target = any(str(c.get("key") or "") in keep_farm for c in cons)

            for ci, c in enumerate(cons):
                ck = str(c.get("key") or "")
                ed = _card_ed(c)
                if act.SellCard("consumables", ci) not in legal_actions:
                    continue
                if has_cryptid_tray:
                    # Once Cryptid is secured, sell EVERY non-Cryptid consumable (BOTH Negative and non-Negative!) -> 100% Cryptid!
                    if ck != "c_cryptid":
                        return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Purge {ck} ({ed or 'base'}) so Perkeo clones 100% Cryptid")
                else:
                    # Keep AT MOST 1 unique Negative SPECTRAL blocker while Sixth Sense is actively hunting Cryptid!
                    # CRITICAL: NEVER sell a base Spectral blocker BEFORE Perkeo has created its Negative copy!
                    if hunting_cryptid and ck in SPECTRAL_POOL_BLOCKERS:
                        if ed == "negative" and ck not in seen_neg_spec:
                            seen_neg_spec.add(ck)
                            continue
                        if ed != "negative" and any(str(x.get("key") or "") == ck and _card_ed(x) == "negative" for x in cons):
                            return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Perkeo pool-block: sell base {ck}, keep 1 Neg Spectral blocker")
                        if ed == "negative" and ck in seen_neg_spec:
                            return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Perkeo: sell duplicate Neg {ck}")
                        continue
                    # NEVER purge our locked Observatory Planet (base OR Negative)!
                    if obs_planet_p and ck == obs_planet_p:
                        continue
                    # Once Observatory + obs_planet is in tray (and not hunting Cryptid), purge ALL non-obs_planet base Tarots so Perkeo clones 100% obs_planet!
                    if has_obs_in_tray and not hunting_cryptid and ed != "negative" and ck != obs_planet_p and ck not in ("c_hermit", "c_temperance"):
                        return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Perkeo+Observatory focus: purge base {ck} so 100% clones {obs_planet_p}")
                    # Purge ANY junk Negative Tarot/Planet immediately so Perkeo NEVER multiplies garbage!
                    if ck not in keep_farm and ck not in ("c_chariot", "c_devil", "c_justice", "c_hanged_man", "c_fool", "c_emperor", "c_high_priestess", "c_deja_vu", "c_ectoplasm"):
                        return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Perkeo purge junk {ck} ({ed or 'base'})")
                    if has_farm_target and ck not in keep_farm and ed == "negative":
                        return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Perkeo purge Neg filler {ck} to focus Hermit/Temp/Death/Obs")

            # Keep >=1 open consumable slot while Sixth Sense is hunting Cryptid — ONLY sell non-Spectral base consumables!
            # (NEVER evict a newly spawned base Spectral before Perkeo clones it into a Negative blocker!)
            if hunting_cryptid and stats["free_cons_slots"] <= 0:
                for ci, c in enumerate(cons):
                    ck = str(c.get("key") or "")
                    if _card_ed(c) != "negative" and ck not in SPECTRAL_POOL_BLOCKERS and ck != obs_planet_p and act.SellCard("consumables", ci) in legal_actions:
                        return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Free non-Spectral slot ({ck}) for Sixth Sense Spectral hunt")

        # 0c. Use held instant-value consumables in shop (Hermit, Temperance, Fool, Emperor, High Priestess, safe Planets) & UNJAM TRAY!
        perkeo_farm = ("j_perkeo" in j_set) and ("c_cryptid" not in stats["cons_keys"])
        legal_use = {a.card_index for a in legal_actions if isinstance(a, act.UseConsumable)}
        for ci, c in enumerate(cons):
            if ci not in legal_use:
                continue
            ck = str(c.get("key") or "")
            ed = _card_ed(c)
            if perkeo_farm and ed != "negative" and ck in ("c_hermit", "c_temperance"):
                base_cnt = sum(1 for x in cons if str(x.get("key") or "") == ck and _card_ed(x) != "negative")
                if base_cnt <= 1:
                    continue  # Keep 1 base Hermit/Temperance so Perkeo prints Negative copies every shop!
            if ck == "c_hermit" and dollars >= 10:
                return TeacherDecision("use_consumable", {"index": ci}, f"A{ante} Use held Hermit (+${min(20, dollars)})")
            if ck == "c_temperance" and stats["sell_val_sum"] >= 8:
                return TeacherDecision("use_consumable", {"index": ci}, f"A{ante} Use held Temperance (+${min(50, stats['sell_val_sum'])})")
            if ck == "c_fool" and last_tp in ("c_hermit", "c_temperance", "c_death", "c_hanged_man", "c_chariot", "c_devil", "c_justice"):
                return TeacherDecision("use_consumable", {"index": ci}, f"A{ante} Use held Fool -> {last_tp}")
            if ck == "c_emperor" and not ("j_perkeo" in j_set and "c_cryptid" in stats["cons_keys"]):
                return TeacherDecision("use_consumable", {"index": ci}, f"A{ante} Use held Emperor")
            if ck == "c_high_priestess" and not ("j_perkeo" in j_set and "c_cryptid" in stats["cons_keys"]):
                return TeacherDecision("use_consumable", {"index": ci}, f"A{ante} Use held High Priestess")
            if ck in PLANET_HAND_MAP and not (stats.get("obs_planet") and ck == stats["obs_planet"]):
                if ante <= 11 or not protect_fool:
                    return TeacherDecision("use_consumable", {"index": ci}, f"A{ante} Use held Planet {ck}")

        # 0d. UNJAM CONSUMABLE TRAY: sell dead/junk non-Negative Tarots (c_tower, c_lovers, off-suit, late c_empress/c_heirophant/c_magician) so slots stay open for Death/Chariot/Devil/Justice/Purple/Blue Seals!
        junk_cons_always = {"c_tower", "c_lovers"}
        if stats["has_clean_core"]:
            junk_cons_always.add("c_wheel_of_fortune")
        if stats["free_joker_slots"] <= 0:
            junk_cons_always.add("c_judgement")
        want_suit_tarot = SUIT_TAROT_MAP.get(self.target_suit, "")
        for ci, c in enumerate(cons):
            if _card_ed(c) == "negative":
                continue
            ck = str(c.get("key") or "")
            if act.SellCard("consumables", ci) not in legal_actions:
                continue
            is_off_suit = ck in ("c_sun", "c_world", "c_star", "c_moon") and ck != want_suit_tarot
            is_late_weak = ante >= 7 and (
                ck in ("c_empress", "c_heirophant", "c_magician")
                or (ck in ("c_sun", "c_world", "c_star", "c_moon") and not (ck == want_suit_tarot and self.archetype in ("IDOL_TRIB", "BLOODSTONE")))
            )
            if ck in junk_cons_always or is_off_suit or is_late_weak:
                return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Sell junk {ck} to keep consumable tray open")

        # 1. Check Scoring Safety & Buy ONLY Immediate S-Tier Vouchers BEFORE Shop Jokers!
        # (Non-urgent vouchers wait until AFTER we inspect Shop Jokers & survival Buffoon packs so we NEVER starve Ante 1-7 survival!)
        scoring_safe, board_l10_shop, boss_l10_shop = self._is_scoring_safe(pv, stats, ante)
        boss_key_v, _ = self._upcoming_boss_info(pv)
        face_dep_v = bool(j_set & {"j_baron", "j_photograph", "j_triboulet", "j_sock_and_buskin"}) or self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID", "IDOL_TRIB", "PHOTOCHAD")

        shop_vouchers = shop.get("vouchers") or []
        deferred_v: tuple[float, int, str] | None = None
        for idx, v in enumerate(shop_vouchers):
            if act.RedeemVoucher(card_index=idx) not in legal_actions:
                continue
            vk = str(v.get("key") or "")
            cost = int(v.get("cost", 10) or 10)
            prio = VOUCHER_BASE_PRIORITY.get(vk, 20.0)
            if vk == "v_observatory" and "j_perkeo" in j_set:
                prio = 128.0
            if vk == "v_telescope" and "j_perkeo" in j_set:
                prio = 105.0
            if vk == "v_hieroglyph" and "j_perkeo" in j_set:
                prio = 105.0
            if vk in ("v_hone", "v_glow_up") and self.ectoplasm_used >= 2:
                prio = 65.0
            if vk == "v_tarot_merchant" and ante >= 14:
                prio = 45.0

            # Immediate must-buy vouchers (even before shop cards): Retcon, Antimatter, Clearance/Liquidation ($16+ saves money!), Plant-saving Director's Cut, Perkeo Observatory
            urgent_v = (
                vk in ("v_retcon", "v_antimatter")
                or (vk == "v_observatory" and "j_perkeo" in j_set)
                or (vk == "v_directors_cut" and boss_key_v == "bl_plant" and face_dep_v)
                or (vk in ("v_clearance_sale", "v_liquidation") and dollars >= 16 and (scoring_safe or dollars >= 22))
            )
            if urgent_v and dollars - cost >= max(bankrupt_at, 0):
                return TeacherDecision("redeem_voucher", {"index": idx}, f"A{ante} Redeem S-Voucher {vk}")

            # Non-urgent vouchers: strictly require scoring_safe (or ante >= 9) AND healthy post-purchase cash cushion!
            if vk == "v_blank" and (not scoring_safe or dollars - cost < floor + 5):
                continue
            if not scoring_safe and ante <= 8:
                continue
            min_after = max(floor, 15 if ante <= 5 else floor)
            if prio >= 112.0 and dollars - cost >= min(min_after, 12):
                if deferred_v is None or prio > deferred_v[0]:
                    deferred_v = (prio, idx, vk)
            elif prio >= 95.0 and dollars - cost >= min_after:
                if deferred_v is None or prio > deferred_v[0]:
                    deferred_v = (prio, idx, vk)
            elif prio >= 74.0 and dollars - cost >= floor + (10 if ante <= 6 else 0):
                if deferred_v is None or prio > deferred_v[0]:
                    deferred_v = (prio, idx, vk)

        # 2. Evaluate Shop Cards (Jokers, Tarots, Planets) — ALWAYS BEFORE non-urgent Vouchers!
        shop_cards = shop.get("jokers") or []
        best_buy: tuple[float, str, int, str] | None = None
        pending_sell: tuple[float, int, str] | None = None
        legal_buy_use = {a.shop_index for a in legal_actions if isinstance(a, act.BuyAndUse)}

        for idx, item in enumerate(shop_cards):
            ik = str(item.get("key") or "")
            cost = int(item.get("cost", 5) or 5)
            ed = _joker_ed(item)
            can_buy = act.BuyCard(shop_index=idx) in legal_actions
            can_bu = idx in legal_buy_use

            if ik.startswith("j_"):
                if ik in self.sold_this_shop:
                    continue  # Never re-buy a joker we literally just sold in this same shop!
                val = self._joker_value(item, pv, stats, ante, is_owned=False)
                # Empty-slot threshold: NEVER fight Ante 1-8 OR Endless with an empty joker slot when a real multiplier/utility is sitting right there!
                if stats["free_joker_slots"] > 0:
                    min_buy_val = 48.0 if (not scoring_safe and ante <= 8) else (44.0 if ante >= 9 else 64.0)
                else:
                    min_buy_val = 68.0
                if val < min_buy_val:
                    continue
                # Never miss S/A core carries, A1-3 permanent scalers, OR filling an empty slot with a real carry in A1-5!
                is_super = val >= 104.0 or ed == "negative"
                is_survival_need = (not scoring_safe and ante <= 9 and val >= (52.0 if stats["free_joker_slots"] > 0 else 80.0))
                allow_empty_fill = (stats["free_joker_slots"] > 0 and ante <= 5 and val >= 82.0 and dollars - cost >= (4 if ante <= 2 else 8))
                if not is_super and not is_survival_need and not allow_empty_fill and (dollars - cost < floor):
                    continue
                if dollars - cost < bankrupt_at:
                    continue

                if stats["free_joker_slots"] <= 0 and ed != "negative":
                    cand_sw = self._best_swap_victim(
                        pv, stats, ante, item, val, scoring_safe, board_l10_shop, boss_l10_shop, legal_actions, extra_cost=cost
                    )
                    if cand_sw is not None:
                        if pending_sell is None or cand_sw[0] > pending_sell[0]:
                            pending_sell = cand_sw
                    continue

                if can_buy:
                    if best_buy is None or val > best_buy[0]:
                        best_buy = (val, "buy_card", idx, ik)

            elif ik.startswith("c_"):
                if ik == "c_wheel_of_fortune" and stats["has_clean_core"]:
                    continue
                prio = 0.0
                use_bu = False
                # While Perkeo + Sixth Sense is hunting Cryptid, NEVER clog the tray with filler Tarots —
                # EXCEPT allow c_strength/c_death when free_cons_slots >= 2 and six_cnt <= 3 so Sixth Sense NEVER runs out of 6s!
                obs_p_lock = bool(stats.get("obs_planet")) and ("j_perkeo" in j_set) and any(str(c.get("key") or "") == stats["obs_planet"] for c in cons)
                six_fuel_ok = hunting_cryptid_shop and stats["free_cons_slots"] >= 2 and stats["six_cnt"] <= 3 and ik in ("c_strength", "c_death")
                can_store_cons = can_buy and (stats["free_cons_slots"] >= 1) and ((not hunting_cryptid_shop) or six_fuel_ok) and (not obs_p_lock)
                # Also while Perkeo is actively farming Temperance/Hermit with <$450 (no Cryptid yet), don't dilute tray with extra Tarots!
                perkeo_econ_focus = perkeo_farm and (not hunting_cryptid_shop) and dollars < 450 and any(str(c.get("key") or "") in ("c_temperance", "c_hermit") and _card_ed(c) != "negative" for c in cons)
                if ik == "c_hermit" and dollars >= 10:
                    if perkeo_farm and not hunting_cryptid_shop and can_store_cons and not any(c.get("key") == "c_hermit" for c in cons):
                        prio, use_bu = 144.0, False  # Store in tray for Perkeo to clone!
                    elif can_bu:
                        prio, use_bu = 135.0, True
                elif ik == "c_temperance" and stats["sell_val_sum"] >= cost + 5:
                    if perkeo_farm and not hunting_cryptid_shop and can_store_cons and not any(c.get("key") == "c_temperance" for c in cons):
                        prio, use_bu = 146.0, False
                    elif can_bu:
                        prio, use_bu = 134.0, True
                elif ik == "c_fool" and last_tp in ("c_hermit", "c_temperance", "c_death", "c_hanged_man", "c_chariot", "c_devil", "c_justice") and can_bu and stats["free_cons_slots"] >= (2 if hunting_cryptid_shop else 1):
                    prio, use_bu = 122.0, True
                elif ik == "c_death" and can_store_cons and not perkeo_econ_focus:
                    prio = 122.0 if (stats["rs_kings"] >= 1 or stats["purple_seals"] >= 1 or stats["steel_kings"] >= 1 or stats.get("glass_kings", 0) >= 1 or perkeo_farm) else 94.0
                elif ik == "c_hanged_man" and can_store_cons and not perkeo_econ_focus:
                    prio = 108.0 if stats["total_deck"] >= 30 else 82.0
                elif ik == "c_chariot" and can_store_cons and not perkeo_econ_focus:
                    prio = 134.0 if (self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID") or "j_baron" in j_set) else (108.0 if not scoring_safe else (98.0 if ante >= 7 else 76.0))
                elif ik == "c_devil" and can_store_cons and not perkeo_econ_focus and ante <= 13:
                    # Gold-Before-Steel: build 10-15 Gold Kings in A4-11 so Mime+Copiers print $100-$300/rd!
                    if ("j_mime" in j_set or "j_ticket" in j_set or "j_baron" in j_set) and dollars < 450 and stats["gold_cards"] < 14 and ante <= 11:
                        prio = 136.0
                    elif "j_ticket" in j_set or "j_mime" in j_set or ("j_baron" in j_set and dollars < 200):
                        prio = 116.0
                    else:
                        prio = 94.0
                elif ik == "c_justice" and can_store_cons and not perkeo_econ_focus:
                    if self.archetype == "IDOL_TRIB" and stats.get("glass_kings", 0) < 15:
                        prio = 142.0  # Triboulet/Idol MUST build Glass Kings for e20-e64 Flush Five!
                    elif self.archetype in ("PHOTOCHAD", "BLOODSTONE", "ANCIENT") and stats["glass_cards"] < 12:
                        prio = 132.0
                    else:
                        prio = 114.0 if not scoring_safe else 88.0
                elif ik in ("c_empress", "c_heirophant") and can_store_cons and not scoring_safe and ante <= 6:
                    prio = 96.0
                elif ik == "c_strength" and can_store_cons and not perkeo_econ_focus:
                    prio = 96.0 if (stats["red_seals"] > stats["rs_kings"] or stats["queen_cnt"] >= 2 or (hunting_cryptid_shop and stats["six_cnt"] < 6)) else 60.0
                elif ik == SUIT_TAROT_MAP.get(self.target_suit) and can_store_cons and not perkeo_econ_focus and self.archetype in ("IDOL_TRIB", "BLOODSTONE"):
                    prio = 96.0 if self.archetype == "IDOL_TRIB" else 86.0
                elif ik == "c_emperor" and can_bu and stats["free_cons_slots"] >= (2 if hunting_cryptid_shop else 1) and not ("j_perkeo" in j_set and "c_cryptid" in stats["cons_keys"]):
                    prio, use_bu = 88.0, True
                elif ik == "c_high_priestess" and can_bu and "j_perkeo" in j_set and "v_observatory" in vouchers and not obs_p_lock and stats["free_cons_slots"] >= 1:
                    prio, use_bu = 114.0, True  # Fish obs_planet directly into Perkeo's tray!
                elif ik in PLANET_HAND_MAP:
                    p_hand = PLANET_HAND_MAP[ik]
                    can_4ok_pl = (stats["king_frac"] >= 0.24) or bool(((pv.get("hands") or {}).get("Flush Five") or {}).get("visible"))
                    if stats.get("obs_planet") and ik == stats["obs_planet"] and "j_perkeo" in j_set and can_store_cons and not any(c.get("key") == ik for c in cons):
                        prio, use_bu = 152.0, False  # Store locked Observatory planet for Perkeo x1.5^N engine!
                    elif p_hand == stats["main_hand"] and can_bu and (ante <= 11 or not protect_fool):
                        prio, use_bu = (114.0 if (not scoring_safe or "j_photograph" in j_set or "j_constellation" in j_set) else 96.0), True
                    elif ("j_constellation" in j_set and ante <= 10 and can_bu and not protect_fool):
                        prio, use_bu = 104.0, True
                    elif p_hand in ("High Card", "Pair", "Flush", "Two Pair") and ante <= 7 and can_bu:
                        prio, use_bu = (90.0 if not scoring_safe else 75.0), True
                    elif p_hand in ("Four of a Kind", "Flush Five") and can_4ok_pl and ante <= 10 and can_bu:
                        prio, use_bu = 94.0, True

                if prio >= 74.0:
                    if prio >= 110.0 or (not scoring_safe and prio >= 86.0 and dollars - cost >= 6) or (dollars - cost >= floor):
                        if best_buy is None or prio > best_buy[0]:
                            best_buy = (prio, "buy_and_use" if use_bu else "buy_card", idx, ik)

        if best_buy is not None:
            return TeacherDecision(best_buy[1], {"index": best_buy[2]}, f"A{ante} {best_buy[1]} {best_buy[3]}")
        if pending_sell is not None:
            if pending_sell[1] < len(jokers):
                self.sold_this_shop.add(_joker_key(jokers[pending_sell[1]]))
            return TeacherDecision("sell_card", {"area": "jokers", "index": pending_sell[1]}, f"A{ante} {pending_sell[2]}")

        # 2b. Redeem deferred High-Score Vouchers now that Shop Jokers are evaluated!
        if deferred_v is not None:
            return TeacherDecision("redeem_voucher", {"index": deferred_v[1]}, f"A{ante} Redeem Voucher {deferred_v[2]}")

        # 3. Open Booster Packs! (With strict Early Interest Discipline in A1-3 & 65% Bankroll Reserve!)
        boosters = shop.get("boosters") or []
        best_pack: tuple[float, int, str] | None = None
        for idx, b in enumerate(boosters):
            if act.OpenBooster(card_index=idx) not in legal_actions:
                continue
            bk = str(b.get("key") or "")
            cost = int(b.get("cost", 4) or 4)
            prio = 0.0
            if "spectral" in bk:
                prio = 128.0 if (scoring_safe or ante >= 3) else 94.0
            elif "arcana" in bk:
                if scoring_safe and dollars >= 16:
                    prio = 116.0
                elif ante >= 3 and dollars >= 14:
                    prio = 96.0
                elif ante >= 4 and not scoring_safe and dollars >= 8:
                    prio = 88.0
            elif "buffoon" in bk:
                if not scoring_safe and ante <= 8:
                    prio = 132.0 if (stats["free_joker_slots"] > 0 or ante >= 3) else 96.0
                elif ante <= 4 and len(jokers) < 3 and dollars >= 8:
                    prio = 108.0
                elif "j_perkeo" in j_set and "c_cryptid" not in stats["cons_keys"] and "j_sixth_sense" not in j_set and scoring_safe:
                    prio = 112.0
                elif dollars >= max(floor + 35, 70):
                    prio = 82.0
            elif "celestial" in bk:
                if len(jokers) == 0 and ante <= 2:
                    prio = 0.0  # NEVER buy a Celestial Pack when holding 0 jokers in Ante 1-2!
                elif "v_observatory" in vouchers and "j_perkeo" in j_set and "c_cryptid" not in stats["cons_keys"]:
                    prio = 104.0
                elif "j_constellation" in j_set and ante <= 10 and dollars >= 20:
                    prio = 116.0  # Actively charge Constellation (+0.1x per Planet!)
                elif (not scoring_safe or "j_photograph" in j_set or "j_half" in j_set) and ante >= 2 and ante <= 9 and dollars >= 14:
                    prio = 110.0  # Level main hand for massive Pair/Photochad scaling!
                elif ante <= 9 and (not protect_fool or ante <= 6) and dollars >= max(floor + 8, 30):
                    prio = 92.0 if "v_telescope" in vouchers else 84.0
            elif "standard" in bk:
                if "j_hologram" in j_set and ante <= 7 and not bool(j_set & {"j_baron", "j_triboulet", "j_perkeo"}) and dollars >= 14:
                    prio = 122.0  # Charge Hologram in A1-7 only (NEVER bloat Endless Baron/Triboulet decks!)
                elif scoring_safe and stats["rs_kings"] == 0 and ante >= 5 and ante <= 13 and dollars >= max(floor + 10, 45) and bool(j_set & {"j_baron", "j_triboulet", "j_mime", "j_perkeo", "j_dna"}):
                    prio = 115.0  # Hunt first Red Seal King/Face for DNA/Death factory!
                elif scoring_safe and dollars >= max(floor + 12, 35) and (stats["rs_kings"] == 0 or stats["purple_seals"] < 2 or stats["blue_seals"] < 2):
                    prio = 98.0 if ante >= 2 else 74.0
                elif dollars >= max(floor + 80, 140) and ante <= 12:
                    prio = 78.0

            if prio >= 76.0:
                # Bankroll compounding reserve: when safe in A4-10 with <$400, save 65% of cash from non-S packs!
                comp_floor = max(floor, int(dollars * 0.65)) if (scoring_safe and 4 <= ante <= 10 and dollars < 400 and prio < 112.0) else floor
                allow_dip = (
                    (prio >= 122.0 and dollars - cost >= max(bankrupt_at, 0))
                    or (not scoring_safe and prio >= 104.0 and dollars - cost >= (4 if ante <= 2 and stats["stake"] >= 2 else 2))
                    or (prio >= 112.0 and dollars - cost >= min(floor, 18))
                )
                if allow_dip or (dollars - cost >= comp_floor):
                    if best_pack is None or prio > best_pack[0]:
                        best_pack = (prio, idx, bk)

        if best_pack is not None:
            return TeacherDecision("open_booster", {"index": best_pack[1]}, f"A{ante} Open {best_pack[2]}")

        # 4. Dynamic Econ-Proportional Shop Rerolling! ("Save 65%, Spend 35%" when safe; ROLL DOWN HARD when facing lethal!)
        if act.Reroll() in legal_actions and self.shop_actions_this_shop < 180:
            if eff_reroll == 0 and self.rerolls_this_shop < 40:
                self.rerolls_this_shop += 1
                return TeacherDecision("reroll", {}, f"A{ante} Free reroll")

            boss_key_sh, _ = self._upcoming_boss_info(pv)
            face_dep_sh = bool(j_set & {"j_baron", "j_photograph", "j_triboulet", "j_sock_and_buskin"}) or self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID", "IDOL_TRIB", "PHOTOCHAD")
            suit_boss_sh = {"Spades": "bl_goad", "Hearts": "bl_head", "Diamonds": "bl_window", "Clubs": "bl_club"}
            suit_em_sh = (boss_key_sh == suit_boss_sh.get(self.target_suit)) and (self.archetype in ("IDOL_TRIB", "BLOODSTONE") or "j_triboulet" in j_set)
            psychic_em_sh = (boss_key_sh == "bl_psychic" and "j_baron" in j_set and "j_mime" in j_set and ante >= 11)
            no_boss_rr_sh = "v_directors_cut" not in vouchers and "v_retcon" not in vouchers and "j_chicot" not in j_set and "j_luchador" not in j_set
            plant_emergency = ((boss_key_sh == "bl_plant" and face_dep_sh) or suit_em_sh or psychic_em_sh) and no_boss_rr_sh

            next_slot_sh, _, _, _ = self._next_blind_target(pv)
            boss_imminent = (next_slot_sh == "Boss")

            if plant_emergency:
                # Hunt Luchador / non-face backup!
                max_rr = 18
                max_cost = 25
                min_keep = 6
            elif not scoring_safe and ante <= 10:
                if len(jokers) == 0 and ante >= 2:
                    # Emergency: NEVER enter Ante 2 with 0 jokers while sitting on $11!
                    max_rr = 3
                    max_cost = 7
                    min_keep = 5
                elif ante <= 2:
                    max_rr = 2 if boss_imminent else 1
                    max_cost = 7
                    min_keep = 8 if boss_imminent else 18
                elif ante <= 5:
                    max_rr = 6 if boss_imminent else 2
                    max_cost = 12 if boss_imminent else 8
                    min_keep = 6 if boss_imminent else min(floor, 18)
                elif ante <= 8:
                    # Proven v2 Ante 6-8 survival roll-down (preserves 43%+ White WR & 12%+ Black WR!)
                    max_rr = 14 if (boss_imminent or "j_perkeo" in j_set) else 6
                    max_cost = 20 if (boss_imminent or "j_perkeo" in j_set) else 12
                    min_keep = 6 if boss_imminent else min(floor, 18)
                else:
                    # Ante 9-10 Unsafe: roll down decisively!
                    max_rr = 18 if (boss_imminent or "j_perkeo" in j_set) else 10
                    max_cost = 26 if (boss_imminent or "j_perkeo" in j_set) else 15
                    min_keep = 8 if boss_imminent else min(floor, 14)
            elif not scoring_safe and ante >= 11:
                # IRONCLAD RETCON WARCHEST: when Baron+Mime+Retcon is online on a non-Finisher Ante, NEVER blow our
                # Serpent boss-reroll warchest down to $25 on shop rerolls — $160-$220 in pocket IS a guaranteed Serpent win!
                retcon_serpent_live = (
                    "v_retcon" in vouchers
                    and self._can_serpent_engine(pv, stats, ante)
                    and (ante % 8 != 0)
                )
                if retcon_serpent_live:
                    retcon_reserve = 200 if ante >= 14 else 145
                    max_rr = min(40, max(0, (dollars - retcon_reserve) // 12))
                    max_cost = 45
                    min_keep = retcon_reserve
                else:
                    # ENDLESS EMERGENCY ROLL-DOWN: NEVER die with $200 unspent! Roll for Baron/Mime/Sock/Dusk/BP/BS/Glass!
                    max_rr = 55
                    max_cost = 80
                    min_keep = 25 if "v_retcon" in vouchers else 8
            elif "j_perkeo" in j_set and dollars >= 130 and ante >= 7:
                # Rich Perkeo run: actively dig for Sixth Sense / Baron / Mime / Copiers while bankroll compounds!
                max_rr = min(28, 8 + (dollars - floor) // 18)
                max_cost = 32
                min_keep = max(floor, int(dollars * 0.54))
            elif ante <= 2:
                max_rr = 0
                max_cost = 5
                min_keep = floor
            elif ante <= 5:
                max_rr = 2 if dollars >= floor + 25 else 0
                max_cost = 7
                min_keep = max(floor, int(dollars * 0.72))
            elif ante <= 8:
                # Proven v2 Ante 6-8 safe shopping ("Save 65%, Spend 35%") -> preserves 43%+ Ante-8 WR while compounding bankroll!
                surplus = max(0, dollars - floor)
                max_rr = min(14, 2 + surplus // 25)
                max_cost = 18 if dollars < 160 else 28
                min_keep = max(floor, int(dollars * 0.65))
            elif ante <= 10:
                # Balanced A9-10 pivot: roll steadily while protecting bankroll toward $250-$600!
                surplus = max(0, dollars - floor)
                max_rr = min(26, 5 + surplus // 22)
                max_cost = 22 if dollars < 250 else 40
                min_keep = max(floor, int(dollars * (0.64 if ante == 9 else 0.56)))
            else:
                surplus = max(0, dollars - floor)
                max_rr = min(90, 12 + surplus // 18)
                max_cost = 36 if dollars < 350 else (70 if dollars < 1000 else 140)
                min_keep = max(floor, int(dollars * 0.48))

            if (
                self.rerolls_this_shop < max_rr
                and eff_reroll <= max_cost
                and dollars - eff_reroll >= min_keep
            ):
                self.rerolls_this_shop += 1
                return TeacherDecision("reroll", {}, f"A{ante} Reroll #{self.rerolls_this_shop} (${dollars}, cost ${eff_reroll})")

        # 5. Exit Shop cleanly (moving copiers to Perkeo FIRST if owned!)
        return self._leave_shop_with_perkeo_or_burglar(pv, legal_actions, stats, ante)

    def _leave_shop_with_perkeo_or_burglar(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        stats: dict[str, Any],
        ante: int,
    ) -> TeacherDecision:
        j_set = stats["j_set"]
        cons = pv.get("consumables") or []
        dollars = int((pv.get("game") or {}).get("dollars", 0) or 0)
        vouchers = stats["vouchers"]
        if "j_perkeo" in j_set and cons:
            # STRICT PERKEO TRAY CURATION: purge weak non-Negative consumables so Perkeo + Copiers ONLY clone S-tier targets!
            non_neg = [(i, str(c.get("key") or "")) for i, c in enumerate(cons) if _card_ed(c) != "negative"]
            has_cryptid = any(ck == "c_cryptid" for _, ck in non_neg) or ("c_cryptid" in stats["cons_keys"])
            has_top_farm = any(ck in ("c_hermit", "c_temperance", "c_death") for _, ck in non_neg)
            obs_planet = stats.get("obs_planet") or ""
            if has_cryptid:
                for ci, ck in non_neg:
                    if ck != "c_cryptid" and act.SellCard("consumables", ci) in legal_actions:
                        return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Purge {ck} so Perkeo copies 100% Cryptid")
            elif has_top_farm:
                # Keep Hermit/Temperance/Death + active deck-fixers + base Spectral blockers waiting for Perkeo — ONLY purge filler junk!
                keep_set = {
                    "c_hermit", "c_temperance", "c_death", "c_chariot", "c_devil", "c_justice",
                    "c_hanged_man", "c_fool", "c_deja_vu", "c_ectoplasm",
                    "c_familiar", "c_grim", "c_incantation", "c_talisman", "c_aura", "c_wraith",
                    "c_sigil", "c_ouija", "c_immolate", "c_ankh", "c_hex", "c_trance", "c_medium",
                }
                if obs_planet:
                    keep_set.add(obs_planet)
                for ci, ck in non_neg:
                    if ck not in keep_set and act.SellCard("consumables", ci) in legal_actions:
                        return TeacherDecision("sell_card", {"area": "consumables", "index": ci}, f"A{ante} Purge filler {ck} so Perkeo dupes Hermit/Temp/Death")
                # Also if holding Sixth Sense without Cryptid and all non-Neg slots full, free a non-Spectral slot!
                if "j_sixth_sense" in j_set and stats["free_cons_slots"] <= 0 and len(non_neg) >= 2:
                    spec_b = {"c_familiar", "c_grim", "c_incantation", "c_talisman", "c_aura", "c_wraith", "c_sigil", "c_ouija", "c_ectoplasm", "c_immolate", "c_ankh", "c_deja_vu", "c_hex", "c_trance", "c_medium"}
                    drop_cands = [ci for ci, ck in non_neg if ck not in spec_b and ck != obs_planet]
                    if drop_cands and act.SellCard("consumables", drop_cands[-1]) in legal_actions:
                        return TeacherDecision("sell_card", {"area": "consumables", "index": drop_cands[-1]}, f"A{ante} Keep 1 tray slot open for Sixth Sense Spectral hunt")
            ord_p = self._order_all_copies_on(pv, ["j_perkeo"])
            if ord_p:
                dec = self._joker_reorder_action(pv, legal_actions, ord_p, f"PERKEO:{ord_p}", f"A{ante} Copy Perkeo before exiting shop!")
                if dec:
                    return dec
        elif "j_burglar" in j_set:
            ord_b = self._order_all_copies_on(pv, ["j_burglar"])
            if ord_b:
                dec = self._joker_reorder_action(pv, legal_actions, ord_b, f"BURG_SHOP:{ord_b}", f"A{ante} Copy Burglar before leaving shop")
                if dec:
                    return dec
        return TeacherDecision("next_round", {}, f"A{ante} Next round")

    # ------------------------------------------------------------------
    # Phase 4: Booster Pack Opening (Soul, Ectoplasm, Deja Vu, Death w/ swap_hand, Standard Seals!)
    # ------------------------------------------------------------------

    def _act_pack(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
        stats: dict[str, Any],
        ante: int,
    ) -> TeacherDecision:
        pack = pv.get("pack") or {}
        pack_cards = pack.get("cards") or []
        pack_kind = str(pack.get("kind") or "")
        hand = pv.get("hand") or []
        jokers = pv.get("jokers") or []
        game = pv.get("game") or {}
        dollars = int(game.get("dollars", 0) or 0)
        hand_size = int(game.get("hand_size", 8) or 8)
        j_set = stats["j_set"]
        last_tp = str(game.get("last_tarot_planet") or "")
        legal_pick_idxs = {a.card_index for a in legal_actions if isinstance(a, act.PickPackCard)}

        # 0. Check if THE SOUL is inside this pack! If joker slots full, sell weakest joker RIGHT NOW!
        for idx, item in enumerate(pack_cards):
            if str(item.get("key") or "") == "c_soul":
                if stats["free_joker_slots"] <= 0:
                    weak_i, _ = self._weakest_sellable_joker(pv, stats, ante)
                    if weak_i is not None and act.SellCard("jokers", weak_i) in legal_actions:
                        return TeacherDecision("sell_card", {"area": "jokers", "index": weak_i}, f"A{ante} Sell weakest joker to open slot for THE SOUL!")
                if idx in legal_pick_idxs:
                    return TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Pick THE SOUL (Legendary hunt -> Perkeo/Triboulet!)")

        # 1. Check if ECTOPLASM is inside this pack & we want it -> clean disposable clean jokers first!
        for idx, item in enumerate(pack_cards):
            if str(item.get("key") or "") == "c_ectoplasm" and idx in legal_pick_idxs:
                if self._should_use_ectoplasm(stats, hand_size, ante):
                    # Sell any weak non-core clean joker so Ectoplasm hits Blueprint/Brainstorm/Baron/Mime/Perkeo!
                    for wi, wj in enumerate(jokers):
                        wk = _joker_key(wj)
                        if _joker_ed(wj) or _stickers(wj).get("eternal"):
                            continue
                        if wk not in ECTO_PROTECTED_JOKERS and self._joker_value(wj, pv, stats, ante, is_owned=True) < 88.0:
                            if act.SellCard("jokers", wi) in legal_actions:
                                return TeacherDecision("sell_card", {"area": "jokers", "index": wi}, f"A{ante} Sell disposable clean {wk} before popping Ectoplasm")
                    self.ectoplasm_used += 1
                    return TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Pick Ectoplasm #{self.ectoplasm_used} (+1 core Joker slot!)")

        # 2. Score every card in the opened pack
        best_opt: tuple[float, TeacherDecision] | None = None
        need_sell_for_joker: tuple[float, int, str] | None = None

        for idx, item in enumerate(pack_cards):
            ik = str(item.get("key") or "")

            # --- Buffoon Pack (Jokers) ---
            if ik.startswith("j_"):
                p_safe, p_bl10, p_boss_l10 = self._is_scoring_safe(pv, stats, ante)
                val = self._joker_value(item, pv, stats, ante, is_owned=False)
                min_p_val = 38.0 if (not p_safe and stats["free_joker_slots"] > 0 and ante <= 8) else 54.0
                if val < min_p_val:
                    continue
                ed = _joker_ed(item)
                if stats["free_joker_slots"] <= 0 and ed != "negative":
                    cand_sw = self._best_swap_victim(
                        pv, stats, ante, item, val, p_safe, p_bl10, p_boss_l10, legal_actions, extra_cost=0
                    )
                    if cand_sw is not None:
                        if need_sell_for_joker is None or cand_sw[0] > need_sell_for_joker[0]:
                            need_sell_for_joker = cand_sw
                    continue
                if idx in legal_pick_idxs:
                    dec = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Buffoon pick {ik}")
                    if best_opt is None or val > best_opt[0]:
                        best_opt = (val, dec)
                continue

            # --- Standard Pack (Playing Cards: Seals & Polychrome Kings ONLY! Skip vanilla junk!) ---
            if pack_kind == "Standard" or (item.get("rank") is not None and not ik.startswith("c_")):
                if idx not in legal_pick_idxs:
                    continue
                rk = _card_rank(item)
                su = _card_suit(item)
                seal = _card_seal(item)
                ed = _card_ed(item)
                enh = _card_enh(item)
                prio = 0.0
                if seal == "Red":
                    prio = 140.0 if rk == "King" else (126.0 if rk in ("Queen", "Jack", "10") else 112.0)
                elif seal == "Blue":
                    prio = 132.0 if stats["blue_seals"] < 2 else 68.0
                elif seal == "Purple":
                    prio = 124.0 if stats["purple_seals"] < 4 else 82.0
                elif seal == "Gold":
                    prio = 82.0 if ante <= 7 else 30.0
                elif ed == "polychrome" and rk in ("King", "Queen"):
                    prio = 104.0
                elif rk == "6" and "j_perkeo" in j_set and "j_sixth_sense" in j_set and "c_cryptid" not in stats["cons_keys"] and stats["six_cnt"] < 6:
                    prio = 114.0  # Fuel Sixth Sense Spectral hunt!
                elif rk == "King" and enh in ("m_steel", "m_gold", "m_glass"):
                    prio = 92.0 if su == self.target_suit else 80.0
                elif "j_hologram" in j_set and ante <= 7 and not bool(j_set & {"j_baron", "j_triboulet", "j_perkeo"}):
                    prio = 92.0 if (rk in FACE_RANKS or ed or enh) else 80.0  # Charge Hologram in A1-7 only!
                if prio >= 75.0:
                    dec = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Standard pick {rk} of {su} ({seal or ed or enh})")
                    if best_opt is None or prio > best_opt[0]:
                        best_opt = (prio, dec)
                continue

            # --- Celestial Pack (Planets) ---
            if ik in PLANET_HAND_MAP:
                if idx not in legal_pick_idxs:
                    continue
                p_hand = PLANET_HAND_MAP[ik]
                can_4ok_pl = (stats["king_frac"] >= 0.24) or bool(((pv.get("hands") or {}).get("Flush Five") or {}).get("visible"))
                if p_hand == stats["main_hand"]:
                    prio = 110.0
                elif p_hand in ("High Card", "Pair", "Flush", "Two Pair"):
                    prio = 85.0 if ante <= 8 else 50.0
                elif p_hand in ("Four of a Kind", "Flush Five") and can_4ok_pl:
                    prio = 92.0
                else:
                    prio = 38.0 if ante <= 6 else 10.0
                dec = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Celestial pick {ik} ({p_hand})")
                if best_opt is None or prio > best_opt[0]:
                    best_opt = (prio, dec)
                continue

            # --- Arcana / Spectral Pack (Tarots & Spectrals) ---
            if idx not in legal_pick_idxs:
                continue

            if ik == "c_wheel_of_fortune" and stats["has_clean_core"]:
                continue  # NEVER pollute clean core jokers!

            dec_cand: TeacherDecision | None = None
            prio = 0.0

            if ik == "c_deja_vu" and hand:
                cands = [i for i, c in enumerate(hand) if not c.get("face_down") and _card_seal(c) != "Red"]
                if cands:
                    bi = max(cands, key=lambda i: (_card_rank(hand[i]) == "King", _card_suit(hand[i]) == self.target_suit, _card_enh(hand[i]) in ("m_steel", "m_gold", "m_glass"), self._card_quality(hand[i], stats, ante)))
                    prio = 135.0
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Deja Vu -> Red Seal on [{bi}]")
            elif ik == "c_cryptid" and hand:
                bi = max(range(len(hand)), key=lambda i: self._card_quality(hand[i], stats, ante))
                prio = 118.0 if self._card_quality(hand[bi], stats, ante) >= 45.0 else 85.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Cryptid clone [{bi}]")
            elif ik == "c_immolate":
                prio = 116.0 if (ante <= 8 or stats["king_frac"] < 0.50) else 25.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Immolate ($20 + thin 5 cards)")
            elif ik == "c_medium" and hand:
                cands = [i for i, c in enumerate(hand) if not c.get("face_down") and not _card_seal(c)]
                if cands:
                    bi = min(cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                    prio = 126.0 if stats["purple_seals"] < 3 else (106.0 if stats["purple_seals"] < 5 else 68.0)
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Medium -> Purple Seal")
            elif ik == "c_trance" and hand:
                cands = [i for i, c in enumerate(hand) if not c.get("face_down") and not _card_seal(c)]
                if cands:
                    bi = min(cands, key=lambda i: self._card_quality(hand[i], stats, ante))
                    prio = 132.0 if stats["blue_seals"] < 2 else 68.0
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Trance -> Blue Seal")
            elif ik == "c_aura" and hand:
                cands = [i for i, c in enumerate(hand) if not c.get("face_down") and not _card_ed(c)]
                if cands:
                    bi = max(cands, key=lambda i: (_card_rank(hand[i]) == "King", _card_seal(hand[i]) == "Red", self._card_quality(hand[i], stats, ante)))
                    prio = 96.0 if self.archetype in ("IDOL_TRIB", "PHOTOCHAD", "BLOODSTONE", "ANCIENT") else 78.0
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Aura on [{bi}]")
            elif ik == "c_talisman" and hand:
                cands = [i for i, c in enumerate(hand) if not c.get("face_down") and not _card_seal(c)]
                if cands:
                    bi = max(cands, key=lambda i: (_card_rank(hand[i]) == "King", self._card_quality(hand[i], stats, ante)))
                    prio = 82.0 if ante <= 7 else 45.0
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Talisman -> Gold Seal")
            elif ik == "c_black_hole":
                prio = 106.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Black Hole (+1 all hands)")
            elif ik == "c_wraith" and dollars <= 12 and stats["free_joker_slots"] >= 1:
                prio = 90.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Early Wraith (free Rare)")
            elif ik == "c_ankh" and len(jokers) == 1 and _joker_key(jokers[0]) in ("j_blueprint", "j_brainstorm", "j_baron", "j_triboulet", "j_perkeo") and stats["free_joker_slots"] >= 1:
                prio = 130.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Solo Ankh duplicate {_joker_key(jokers[0])}!")
            elif ik == "c_death" and len(hand) >= 2:
                d_dec = self._death_action_or_swap(pv, legal_actions, hand, stats, ante, "pick_pack", idx, min_gain=16.0)
                if d_dec is not None:
                    prio = 136.0 if (stats["rs_kings"] >= 1 or stats["purple_seals"] >= 1 or stats["steel_kings"] >= 1 or stats["glass_cards"] >= 1) else 108.0
                    dec_cand = d_dec
            elif ik == "c_hanged_man" and len(hand) >= 2:
                cands = [i for i, c in enumerate(hand) if not c.get("face_down") and self._card_quality(c, stats, ante) < 28.0]
                if cands:
                    cands.sort(key=lambda i: self._card_quality(hand[i], stats, ante))
                    tgs = sorted(cands[:2])
                    prio = 114.0 if stats["total_deck"] >= 30 else 86.0
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": tgs}, f"A{ante} Hanged Man thin {len(tgs)} cards")
            elif ik == "c_hermit":
                prio = 120.0 if dollars >= 16 else (96.0 if dollars >= 8 else 50.0)
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Hermit (+${min(20, dollars)})")
            elif ik == "c_temperance":
                sv = stats["sell_val_sum"]
                prio = 122.0 if sv >= 20 else (100.0 if sv >= 10 else 45.0)
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Temperance (+${min(50, sv)})")
            elif ik == "c_fool" and stats["free_cons_slots"] >= 1 and last_tp in ("c_hermit", "c_temperance", "c_death", "c_hanged_man", "c_chariot", "c_devil", "c_justice", "c_strength"):
                prio = 110.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Fool -> {last_tp}")
            elif ik == "c_chariot" and hand:
                allow_ov_g = (ante >= 12) or (dollars >= 500) or (ante >= 10 and stats["steel_kings"] < 4 and "j_baron" in j_set and "j_mime" in j_set)
                cands = [
                    i for i, c in enumerate(hand)
                    if not c.get("face_down") and _card_enh(c) != "m_steel"
                    and not (_card_enh(c) == "m_gold" and not allow_ov_g)
                ]
                if cands:
                    bi = max(cands, key=lambda i: (_card_rank(hand[i]) == "King", _card_seal(hand[i]) == "Red", self._card_quality(hand[i], stats, ante)))
                    prio = 130.0 if (self.archetype in ("BARON_SERPENT", "PERKEO_CRYPTID") or "j_baron" in j_set) else (108.0 if _card_rank(hand[bi]) == "King" else 82.0)
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Chariot -> Steel on [{bi}]")
            elif ik == "c_devil" and hand:
                cands = [i for i, c in enumerate(hand) if not c.get("face_down") and _card_enh(c) not in ("m_steel", "m_gold", "m_glass")]
                if cands:
                    bi = max(cands, key=lambda i: (_card_rank(hand[i]) == "King", _card_seal(hand[i]) == "Red", self._card_quality(hand[i], stats, ante)))
                    if ("j_mime" in j_set or "j_ticket" in j_set or "j_baron" in j_set) and dollars < 450 and stats["gold_cards"] < 14 and ante <= 11:
                        prio = 134.0
                    else:
                        prio = 112.0 if ("j_ticket" in j_set or "j_mime" in j_set or ante <= 12) else 68.0
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Devil -> Gold on [{bi}]")
            elif ik == "c_justice" and hand:
                # On Triboulet/Idol (ante >= 6), allow upgrading Gold/Lucky Kings into Glass Kings!
                allow_ov_g_j = (self.archetype == "IDOL_TRIB" or "j_triboulet" in j_set) and (ante >= 6 or stats.get("glass_kings", 0) < 6)
                cands = [
                    i for i, c in enumerate(hand)
                    if not c.get("face_down") and _card_enh(c) not in ("m_steel", "m_glass")
                    and not (_card_enh(c) == "m_gold" and not allow_ov_g_j)
                ]
                if cands:
                    bi = max(
                        cands,
                        key=lambda i: (
                            _card_seal(hand[i]) == "Red" and _card_rank(hand[i]) == "King" and _card_suit(hand[i]) == self.target_suit,
                            _card_seal(hand[i]) == "Red" and _card_rank(hand[i]) in FACE_RANKS,
                            _card_ed(hand[i]) == "polychrome" and _card_rank(hand[i]) in FACE_RANKS,
                            _card_rank(hand[i]) == "King" and _card_suit(hand[i]) == self.target_suit,
                            _card_rank(hand[i]) == "King",
                            _card_rank(hand[i]) == "Queen",
                            _card_rank(hand[i]) in FACE_RANKS,
                            _card_seal(hand[i]) == "Red",
                            self._card_quality(hand[i], stats, ante),
                        ),
                    )
                    if self.archetype == "IDOL_TRIB" or "j_triboulet" in j_set:
                        prio = 142.0 if stats.get("glass_kings", 0) < 18 else 118.0
                    elif self.archetype in ("PHOTOCHAD", "BLOODSTONE", "ANCIENT"):
                        prio = 132.0 if stats["glass_cards"] < 12 else 108.0
                    else:
                        prio = 84.0
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": [bi]}, f"A{ante} Justice -> Glass on [{bi}]")
            elif ik == "c_strength" and hand:
                perkeo_6 = ("j_perkeo" in j_set and "j_sixth_sense" in j_set and "c_cryptid" not in stats["cons_keys"] and stats["six_cnt"] < 8)
                if perkeo_6:
                    fives = [i for i, c in enumerate(hand) if _card_rank(c) == "5"][:2]
                    if fives:
                        prio = 122.0
                        dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": fives}, f"A{ante} Strength 5->6 for Perkeo")
                if dec_cand is None:
                    # Promote ANY Red Seal non-King (including Ace -> 2 -> ... -> King!) toward King!
                    rs_non_k = [i for i, c in enumerate(hand) if _card_seal(c) == "Red" and _card_rank(c) != "King"]
                    rs_non_k.sort(key=lambda i: RANK_VAL.get(_card_rank(hand[i]), 0) if _card_rank(hand[i]) != "Ace" else 1, reverse=True)
                    qs = [i for i, c in enumerate(hand) if _card_rank(c) == "Queen" and i not in rs_non_k]
                    js = [i for i, c in enumerate(hand) if _card_rank(c) == "Jack" and i not in rs_non_k]
                    ts = [i for i, c in enumerate(hand) if _card_rank(c) == "10" and i not in rs_non_k]
                    picks = sorted((rs_non_k + qs + js + ts)[:2])
                    if picks:
                        prio = 124.0 if rs_non_k else (98.0 if qs else 78.0)
                        dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": picks}, f"A{ante} Strength -> Red Seal Kings")
            elif ik in ("c_sun", "c_world", "c_star", "c_moon") and hand:
                want_suit = {v: k for k, v in SUIT_TAROT_MAP.items()}[ik]
                if want_suit == self.target_suit:
                    cands = [i for i, c in enumerate(hand) if not c.get("face_down") and _card_rank(c) != "STONE" and _card_suit(c) != want_suit]
                    if cands:
                        cands.sort(key=lambda i: (_card_rank(hand[i]) == "King", _card_seal(hand[i]) == "Red"), reverse=True)
                        prio = 92.0 if self.archetype in ("IDOL_TRIB", "BLOODSTONE") else 74.0
                        dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": sorted(cands[:3])}, f"A{ante} Suit convert -> {want_suit}")
            elif ik == "c_emperor" and stats["free_cons_slots"] >= 1 and not ("j_perkeo" in j_set and "c_cryptid" in stats["cons_keys"]):
                prio = 82.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Emperor (+2 Tarots)")
            elif ik == "c_high_priestess" and stats["free_cons_slots"] >= 1 and ante <= 9:
                prio = 68.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} High Priestess")
            elif ik == "c_judgement" and stats["free_joker_slots"] >= 1 and ante <= 5:
                prio = 74.0
                dec_cand = TeacherDecision("pick_pack", {"index": idx}, f"A{ante} Judgement (free Joker)")
            elif ik in ("c_magician", "c_empress", "c_heirophant") and hand and ante <= 7:
                cands = [i for i, c in enumerate(hand) if not c.get("face_down") and not _card_enh(c)]
                if cands:
                    prio = 64.0 if ik == "c_magician" else 56.0
                    dec_cand = TeacherDecision("pick_pack", {"index": idx, "targets": sorted(cands[:2])}, f"A{ante} Early enhance {ik}")

            if dec_cand is not None and prio > 0.0:
                if best_opt is None or prio > best_opt[0]:
                    best_opt = (prio, dec_cand)

        if best_opt is not None and best_opt[0] >= 50.0:
            return best_opt[1]
        if need_sell_for_joker is not None:
            return TeacherDecision("sell_card", {"area": "jokers", "index": need_sell_for_joker[1]}, f"A{ante} {need_sell_for_joker[2]}")
        if best_opt is not None:
            return best_opt[1]

        if act.SkipPack() in legal_actions:
            return TeacherDecision("skip_pack", {}, f"A{ante} Skip {pack_kind} pack (avoid bloat/traps)")
        # Defensive fallback if skip not legal
        first_pick = next(iter(legal_pick_idxs), 0)
        return TeacherDecision("pick_pack", {"index": first_pick}, "Mandatory pack pick")


# ---------------------------------------------------------------------------
# Episode Runner & Parallel 24-Core CPU Benchmark Suite
# ---------------------------------------------------------------------------

def run_teacher_episode(
    seed: str,
    *,
    stake: int = 1,
    back: str = "b_red",
    endless: bool = True,
    max_turns: int = 2500,
    use_macros: bool = True,
    transcript_path: str | Path | None = None,
    run_id: str = "drspectred_teacher_bench",
) -> dict[str, Any]:
    """Run one complete strictly human-view episode inside `HumanBalatroEnv`."""
    env = HumanBalatroEnv(
        back=back,
        stake=stake,
        endless=endless,
        max_turns=max_turns,
        invalid_action_mode="retry_then_forfeit",
        enable_macros=use_macros,
        auto_advance_cashout=True,
    )
    env.reset(
        seed,
        run_id=run_id,
        model_id="DrSpectredTeacher-v3",
        decoding={"temperature": 0.0, "unconstrained": True},
    )
    teacher = DrSpectredTeacher(use_macros=use_macros)

    peak_dollars = 0
    perkeo_seen = False
    baron_seen = False
    serpent_fought = False
    final_jokers: list[str] = []
    final_vouchers: list[str] = []
    final_archetype = "ECON_SURVIVAL"

    while not env.done:
        pv = env.player_view
        legal = env.legal_actions
        d = int((pv.get("game") or {}).get("dollars", 0) or 0)
        if d > peak_dollars:
            peak_dollars = d
        jk = [_joker_key(j) for j in (pv.get("jokers") or [])]
        if "j_perkeo" in jk:
            perkeo_seen = True
        if "j_baron" in jk:
            baron_seen = True
        if (pv.get("blind") or {}).get("key") == "bl_serpent":
            serpent_fought = True
        final_jokers = jk
        final_vouchers = list(pv.get("vouchers") or [])

        dec = teacher.act(pv, legal)
        final_archetype = teacher.archetype
        out = env.step(dec.to_tool_call())
        if not out.legal_ok:
            # Should NEVER happen — if it does, fallback cleanly on next retry with first legal primitive
            if not env.done:
                la = env.legal_actions
                fb = _primitive_fallback(la, env.player_view)
                env.step(fb.to_tool_call())

    summary = env.finalize_episode(transcript_path=transcript_path)
    return {
        "seed": seed,
        "stake": stake,
        "best_hand_str": summary.best_hand_str,
        "best_hand_graded": summary.best_hand_graded,
        "best_hand_log10": float(summary.best_hand_decimal.log10()) if summary.best_hand_decimal > 0 else 0.0,
        "naneinf_achieved": summary.naneinf_achieved,
        "won_ante8": summary.won_ante8,
        "final_ante": summary.final_ante,
        "blinds_beaten": summary.blinds_beaten,
        "termination_reason": summary.termination_reason,
        "total_turns": summary.total_model_turns,
        "invalid_turns": summary.invalid_turns,
        "clean_episode": summary.clean_episode,
        "wall_sec": summary.wall_sec,
        "peak_dollars": peak_dollars,
        "perkeo_seen": perkeo_seen,
        "baron_seen": baron_seen,
        "serpent_fought": serpent_fought,
        "final_archetype": final_archetype,
        "final_jokers": final_jokers,
        "final_vouchers": final_vouchers,
        "error_breakdown": summary.error_breakdown,
    }


def _primitive_fallback(legal_actions: Sequence[Any], pv: Mapping[str, Any]) -> TeacherDecision:
    hand = pv.get("hand") or []
    forced = [i for i, c in enumerate(hand) if c.get("forced")]
    for a in legal_actions:
        if isinstance(a, act.SelectBlind):
            return TeacherDecision("select_blind", {})
        if isinstance(a, act.NextRound):
            return TeacherDecision("next_round", {})
        if isinstance(a, act.SkipPack):
            return TeacherDecision("skip_pack", {})
        if isinstance(a, act.CashOut):
            return TeacherDecision("cash_out", {})
    for a in legal_actions:
        if isinstance(a, act.PlayHand):
            blind_k = str((pv.get("blind") or {}).get("key") or "")
            if blind_k == "bl_psychic" and len(hand) >= 5:
                rest = [i for i in range(len(hand)) if i not in forced][: 5 - len(forced)]
                return TeacherDecision("play_hand", {"cards": sorted(forced + rest)})
            return TeacherDecision("play_hand", {"cards": forced or [0]})
        if isinstance(a, act.PickPackCard):
            return TeacherDecision("pick_pack", {"index": a.card_index})
    return TeacherDecision("next_round", {})


def compute_exact_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact `Decimal(prec=60)` arithmetic mean & full companion statistics."""
    n = len(records)
    if n == 0:
        return {}
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        decs = [sanitize_hand_score_decimal(r["best_hand_str"]) for r in records]
        mean_dec = sum(decs, Decimal(0)) / Decimal(n)
        mean_log10 = float(mean_dec.log10()) if mean_dec > 0 else 0.0
        sorted_decs = sorted(decs)

    def pct(p: float) -> Decimal:
        idx = min(n - 1, max(0, int(math.floor(p * (n - 1)))))
        return sorted_decs[idx]

    l10s = [float(r["best_hand_log10"]) for r in records]
    antes = [int(r["final_ante"]) for r in records]
    thresholds = [1e6, 1e8, 1e10, 1e12, 1e15, 1e20, 1e30, 1e50, 1e100, 1e308]
    thresh_counts = {}
    for t in thresholds:
        t_dec = Decimal(f"{t:.0e}")
        label = f">={t:.0e}".replace("e+0", "e").replace("e+", "e")
        thresh_counts[label] = sum(1 for d in decs if d >= t_dec)

    return {
        "n_seeds": n,
        "arith_mean_str": f"{mean_dec:.6e}",
        "arith_mean_log10": round(mean_log10, 4),
        "geo_mean_log10": round(statistics.mean(l10s), 4),
        "p50_str": f"{pct(0.50):.4e}",
        "p90_str": f"{pct(0.90):.4e}",
        "p98_str": f"{pct(0.98):.4e}",
        "max_str": f"{sorted_decs[-1]:.6e}",
        "max_log10": round(max(l10s), 4),
        "ante8_win_rate": round(sum(1 for r in records if r["won_ante8"]) / n, 4),
        "ante8_wins": sum(1 for r in records if r["won_ante8"]),
        "mean_ante": round(statistics.mean(antes), 2),
        "max_ante": max(antes),
        "mean_peak_dollars": round(statistics.mean(r["peak_dollars"] for r in records), 1),
        "max_peak_dollars": max(r["peak_dollars"] for r in records),
        "clean_episode_rate": round(sum(1 for r in records if r["clean_episode"]) / n, 4),
        "total_invalid_turns": sum(int(r["invalid_turns"]) for r in records),
        "naneinf_count": sum(1 for r in records if r["naneinf_achieved"]),
        "perkeo_seen_count": sum(1 for r in records if r["perkeo_seen"]),
        "baron_seen_count": sum(1 for r in records if r["baron_seen"]),
        "serpent_fought_count": sum(1 for r in records if r["serpent_fought"]),
        "threshold_counts": thresh_counts,
        "mean_turns": round(statistics.mean(r["total_turns"] for r in records), 1),
        "archetype_counts": dict(Counter(r["final_archetype"] for r in records)),
    }


def _worker_episode(args: tuple[str, int, str, int, bool, str | None]) -> dict[str, Any]:
    seed, stake, back, max_turns, use_macros, tx_dir = args
    tx_path = str(Path(tx_dir) / f"seed_{seed}_stake{stake}.jsonl") if tx_dir else None
    return run_teacher_episode(
        seed,
        stake=stake,
        back=back,
        endless=True,
        max_turns=max_turns,
        use_macros=use_macros,
        transcript_path=tx_path,
    )


def benchmark_teacher(
    seeds: Sequence[str],
    *,
    stake: int = 1,
    back: str = "b_red",
    max_turns: int = 2500,
    workers: int = 16,
    use_macros: bool = True,
    transcript_dir: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tx_str = str(transcript_dir) if transcript_dir else None
    if transcript_dir:
        Path(transcript_dir).mkdir(parents=True, exist_ok=True)
    tasks = [(s, stake, back, max_turns, use_macros, tx_str) for s in seeds]
    if workers <= 1:
        records = [_worker_episode(t) for t in tasks]
    else:
        with mp.Pool(processes=workers) as pool:
            cs = 1 if len(tasks) <= 32 else 2
            records = list(pool.map(_worker_episode, tasks, chunksize=cs))
    wall = time.perf_counter() - t0
    metrics = compute_exact_metrics(records)
    metrics["wall_sec"] = round(wall, 2)
    metrics["stake"] = stake
    metrics["back"] = back
    metrics["workers"] = workers
    top10 = sorted(records, key=lambda r: r["best_hand_log10"], reverse=True)[:10]
    return {
        "metrics": metrics,
        "top10": top10,
        "per_seed": records,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark DrSpectred Human-View Teacher v3 on CPU.")
    p.add_argument("--seed-prefix", type=str, default="BHT")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--seeds", type=str, default=None, help="Optional comma-separated explicit seed list (strictly BHT*)")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-turns", type=int, default=2500)
    p.add_argument("--no-macros", action="store_true")
    p.add_argument("--transcript-dir", type=str, default=None)
    p.add_argument("--out", type=str, default="results/teacher_v3_cpu_bench.json")
    args = p.parse_args()

    # Safety guard: NEVER touch quarantined eval/val/holdout seeds!
    if args.seeds:
        seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [f"{args.seed_prefix}{args.seed_start + i:05d}" for i in range(args.n_seeds)]
    for s in seeds:
        if s.startswith("BHS"):
            raise ValueError(f"Refusing to run teacher benchmark on quarantined eval/val/holdout seed {s}!")

    res = benchmark_teacher(
        seeds,
        stake=args.stake,
        max_turns=args.max_turns,
        workers=args.workers,
        use_macros=not args.no_macros,
        transcript_dir=args.transcript_dir,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["metrics"], indent=2))
    print("\n=== TOP 10 RUNS ===")
    for r in res["top10"]:
        print(
            f"  {r['seed']} | best={r['best_hand_str']} (1e{r['best_hand_log10']:.2f}) | "
            f"A{r['final_ante']} | ${r['peak_dollars']} | {r['final_archetype']} | "
            f"inv={r['invalid_turns']} | {r['final_jokers']}"
        )


if __name__ == "__main__":
    main()
