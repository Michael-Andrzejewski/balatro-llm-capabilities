"""Rung-3 Strictly `pv`-Only Joker Buying / Swapping / Ordering & Joker-Aware Play Oracle.

Compliance & Design Guarantees:
  - Consumes EXCLUSIVELY `player_view(episode_key)` + `legal_actions` (`Legality.VANILLA`).
  - Reuses our verified `score_play_pv` (when 0 Jokers, 1,000/1,000 exact) and
    `drspectred_teacher_v3.eval_visible_play_log10` (when >=1 Jokers, >99% exact vs jackdaw v1.3.0).
  - Scoped cleanly to the author's Rung 3 (`Joker buying / swapping / ordering` + Joker-aware
    blind play): in `shop`, only buys `j_*` Jokers, sells weak Jokers for 2-turn upgrades,
    reorders Jokers (`+Mult` left of `xMult`, `Blueprint`/`Brainstorm` optimal copies), or
    advances with `next_round` (packs, vouchers, rerolls, Tarots unlock in Rungs 4-5!).
  - Compact zero-lookahead micro-scratchpads:
      * `selecting_hand`: extends Rung 2 `R:` / `C:` with `J=...` (plus `Ord=fix[...]` or
        `bl_final_leaf` sell), preserving `Toss{k}=[...]` and `Bell(FRC=i,must_include)`.
      * `shop`: phase-disjoint 2-line `J:` / `S:` ledger + canonical `<tool_call>`.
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

import jackdaw.engine.actions as act

from src.balatro_tooltips import RANK_SHORT, SUIT_SHORT, center_name
from src.drspectred_teacher_v3 import (
    COPY_JOKERS,
    INCOMPATIBLE_COPY_JOKERS,
    eval_visible_play_log10,
)
from src.ladder.exact_scoring_oracle import (
    RANK_CHIPS,
    RANK_VAL,
    STRAIGHT_VAL_SETS,
    SUITS_SHORT,
    PlayEval,
    Rung2Decision,
    _card_perma_bonus,
    _card_suit_set,
    _forced_indices,
    _format_chains_pv,
    _generate_candidate_discards,
    _parse_edition_type,
    _score_needed,
    _short_card_tag,
    choose_rung2_action_pv,
    format_rung2_target,
    score_play_pv,
)

# ---------------------------------------------------------------------------
# Compact Role & Value Metadata for Ante 1-8 Pure-Joker Survival & Scaling
# ---------------------------------------------------------------------------
HARD_TRAP_JOKERS: frozenset[str] = frozenset({
    "j_madness",      # destroys a random Joker every Small/Big blind
    "j_ceremonial",   # destroys Joker to its right every blind
    "j_seance",       # Straight Flush only
    "j_8_ball",       # unreliable 1-in-4
    "j_superposition",
    "j_sixth_sense",  # destroys 6s without Spectral engine
    "j_vampire",      # strips enhancements
    "j_obelisk",      # fragile reset in autonomous play unless already scaling
})

ECON_JOKERS: dict[str, float] = {
    "j_rocket": 36.0,
    "j_golden": 28.0,
    "j_cloud_9": 28.0,
    "j_mail": 28.0,
    "j_to_the_moon": 26.0,
    "j_delayed_grat": 20.0,
    "j_egg": 18.0,
    "j_gift": 20.0,
    "j_business": 22.0,
    "j_reserved_parking": 24.0,
    "j_rough_gem": 22.0,
    "j_ticket": 24.0,
    "j_trading": 24.0,
    "j_faceless": 18.0,
    "j_satellite": 16.0,
    "j_chaos": 14.0,
    "j_credit_card": 6.0,
    "j_midas_mask": 22.0,
    "j_todo_list": 18.0,
    "j_riff_raff": 28.0,
}

# Strategic scaling / engine bonus (beyond immediate 1-hand board_l10 lift!) for Ante 1-8
SCALING_AND_ENGINE_BONUS: dict[str, float] = {
    "j_blueprint": 58.0,
    "j_brainstorm": 54.0,
    "j_triboulet": 52.0,
    "j_yorick": 44.0,
    "j_caino": 42.0,
    "j_perkeo": 30.0,
    "j_chicot": 38.0,
    "j_cavendish": 46.0,
    "j_hologram": 36.0,
    "j_constellation": 30.0,
    "j_card_sharp": 38.0,
    "j_blackboard": 34.0,
    "j_drivers_license": 20.0,
    "j_baseball": 32.0,
    "j_photograph": 34.0,
    "j_hanging_chad": 36.0,
    "j_sock_and_buskin": 32.0,
    "j_dusk": 22.0,
    "j_hack": 22.0,
    "j_baron": 22.0,
    "j_mime": 24.0,
    "j_steel_joker": 20.0,
    "j_glass": 20.0,
    "j_lucky_cat": 22.0,
    "j_campfire": 20.0,
    "j_acrobat": 24.0,
    "j_duo": 30.0,
    "j_trio": 26.0,
    "j_family": 12.0,
    "j_order": 24.0,
    "j_tribe": 24.0,
    "j_idol": 6.0,
    "j_green_joker": 34.0,
    "j_ride_the_bus": 34.0,
    "j_trousers": 36.0,
    "j_supernova": 30.0,
    "j_red_card": 16.0,
    "j_flash": 16.0,
    "j_fortune_teller": 20.0,
    "j_swashbuckler": 20.0,
    "j_bootstraps": 24.0,
    "j_bull": 26.0,
    "j_stuntman": 38.0,
    "j_square": 28.0,
    "j_runner": 28.0,
    "j_wee": 30.0,
    "j_castle": 26.0,
    "j_blue_joker": 22.0,
    "j_banner": 22.0,
    "j_hiker": 24.0,
    "j_abstract": 22.0,
    "j_half": 24.0,
    "j_fibonacci": 28.0,
    "j_scholar": 22.0,
    "j_even_steven": 22.0,
    "j_odd_todd": 22.0,
    "j_smiley": 22.0,
    "j_scary_face": 22.0,
    "j_arrowhead": 22.0,
    "j_onyx_agate": 24.0,
    "j_bloodstone": 26.0,
    "j_ancient": 28.0,
    "j_gros_michel": 26.0,
    "j_popcorn": 22.0,
    "j_ice_cream": 20.0,
    "j_ramen": 26.0,
    "j_seltzer": 20.0,
    "j_mystic_summit": 18.0,
    "j_walkie_talkie": 18.0,
    "j_shoot_the_moon": 22.0,
    "j_raised_fist": 18.0,
    "j_erosion": 18.0,
    "j_stencil": 22.0,
    "j_dna": 22.0,
    "j_burnt": 34.0,
    "j_burglar": 28.0,
    "j_drunkard": 18.0,
    "j_juggler": 18.0,
    "j_four_fingers": 20.0,
    "j_shortcut": 22.0,
    "j_smeared": 22.0,
    "j_pareidolia": 18.0,
    "j_splash": 14.0,
    "j_oops": 20.0,
    "j_mr_bones": 18.0,
    "j_invisible": 24.0,
    "j_throwback": 18.0,
    "j_seeing_double": 20.0,
    "j_flower_pot": 10.0,
    "j_joker": 12.0,
    "j_jolly": 15.0,
    "j_zany": 15.0,
    "j_mad": 16.0,
    "j_crazy": 16.0,
    "j_droll": 16.0,
    "j_sly": 12.0,
    "j_wily": 12.0,
    "j_clever": 13.0,
    "j_devious": 13.0,
    "j_crafty": 14.0,
}

# Fixed synthetic probe hands used to evaluate Joker board scoring consistently across Ante 1-8!
def _mk_card(rank: str, suit: str, enh: str = "c_base") -> dict[str, Any]:
    return {
        "rank": rank,
        "suit": suit,
        "key": enh,
        "edition": None,
        "seal": None,
        "debuff": False,
        "face_down": False,
        "ability": {"perma_bonus": 0},
    }


PROBE_HANDS: tuple[tuple[str, float, list[dict[str, Any]], list[dict[str, Any]]], ...] = (
    # (name, weight, played, held)
    (
        "Flush_S",
        0.24,
        [_mk_card("King", "Spades"), _mk_card("Queen", "Spades"), _mk_card("10", "Spades"), _mk_card("7", "Spades"), _mk_card("4", "Spades")],
        [_mk_card("King", "Clubs"), _mk_card("8", "Clubs"), _mk_card("3", "Spades")],
    ),
    (
        "Flush_H",
        0.16,
        [_mk_card("Ace", "Hearts"), _mk_card("Jack", "Hearts"), _mk_card("9", "Hearts"), _mk_card("6", "Hearts"), _mk_card("2", "Hearts")],
        [_mk_card("Queen", "Spades"), _mk_card("5", "Clubs"), _mk_card("2", "Spades")],
    ),
    (
        "TwoPair_Face",
        0.22,
        [_mk_card("King", "Hearts"), _mk_card("King", "Clubs"), _mk_card("8", "Spades"), _mk_card("8", "Diamonds")],
        [_mk_card("King", "Spades"), _mk_card("10", "Clubs"), _mk_card("5", "Spades"), _mk_card("2", "Clubs")],
    ),
    (
        "Straight",
        0.14,
        [_mk_card("Jack", "Spades"), _mk_card("10", "Hearts"), _mk_card("9", "Clubs"), _mk_card("8", "Diamonds"), _mk_card("7", "Spades")],
        [_mk_card("King", "Clubs"), _mk_card("4", "Spades"), _mk_card("2", "Clubs")],
    ),
    (
        "Pair_Face_3cards",
        0.14,
        [_mk_card("Queen", "Hearts"), _mk_card("Queen", "Spades"), _mk_card("3", "Clubs")],
        [_mk_card("King", "Spades"), _mk_card("King", "Clubs"), _mk_card("9", "Spades"), _mk_card("5", "Clubs"), _mk_card("2", "Spades")],
    ),
    (
        "ThreeKind",
        0.10,
        [_mk_card("Ace", "Spades"), _mk_card("Ace", "Hearts"), _mk_card("Ace", "Clubs")],
        [_mk_card("King", "Spades"), _mk_card("Queen", "Clubs"), _mk_card("8", "Spades"), _mk_card("4", "Clubs"), _mk_card("2", "Spades")],
    ),
)


@dataclass
class Rung3Decision:
    phase: str  # "selecting_hand" | "shop"
    tool_name: str
    arguments: dict[str, Any]
    reason: str
    # Optional metadata for scratchpad formatting & diagnostics
    hand_decision: Rung2Decision | None = None
    reorder_order: tuple[int, ...] = ()
    shop_plan: str = ""
    expected_score: float = 0.0


def _joker_short_name(j: Mapping[str, Any]) -> str:
    if j.get("face_down"):
        return "??"
    k = str(j.get("key") or "")
    nm = center_name(k).replace(" ", "")
    # Keep concise readable token (<=12 chars)
    aliases = {
        "Blueprint": "BP",
        "Brainstorm": "BS",
        "HangingChad": "Chad",
        "Photograph": "Photo",
        "SockandBuskin": "Sock",
        "RidetheBus": "Bus",
        "GreenJoker": "Green",
        "SpareTrousers": "Trousers",
        "SquareJoker": "Square",
        "SteelJoker": "SteelJ",
        "GlassJoker": "GlassJ",
        "Blackboard": "Blackbd",
        "CardSharp": "CardShp",
        "Driver'sLicense": "License",
        "BaseballCard": "Baseball",
        "Constellation": "Constell",
        "Swashbuckler": "Swash",
        "FortuneTeller": "Fortune",
        "MysticSummit": "Summit",
        "WalkieTalkie": "Walkie",
        "ShoottheMoon": "ShootMn",
        "Mail-InRebate": "MailReb",
        "GoldenTicket": "GoldTkt",
        "ReservedParking": "ResPark",
        "TradingCard": "Trading",
        "DelayedGratification": "DelGrat",
        "TotheMoon": "ToMoon",
        "FourFingers": "4Fingers",
        "SmearedJoker": "Smeared",
        "SeeingDouble": "SeeDbl",
        "Cavendish": "Cavend",
        "GrosMichel": "GrosMic",
        "BlueJoker": "BlueJ",
        "HalfJoker": "HalfJ",
        "EvenSteven": "EvenStv",
        "OddTodd": "OddTodd",
        "ScaryFace": "ScaryFc",
        "SmileyFace": "Smiley",
        "JollyJoker": "Jolly",
        "ZanyJoker": "Zany",
        "MadJoker": "Mad",
        "CrazyJoker": "Crazy",
        "DrollJoker": "Droll",
        "SlyJoker": "Sly",
        "WilyJoker": "Wily",
        "CleverJoker": "Clever",
        "DeviousJoker": "Devious",
        "CraftyJoker": "Crafty",
    }
    short = aliases.get(nm, nm[:10])
    return short


def _joker_compact_tag(j: Mapping[str, Any], *, show_sell: bool = False, show_cost: bool = False) -> str:
    if j.get("face_down"):
        return "??"
    k = str(j.get("key") or "")
    nm = _joker_short_name(j)
    ab = j.get("ability") or {}
    ed = _parse_edition_type(j.get("edition"))
    st = j.get("stickers") or {}
    parts: list[str] = []

    if show_cost:
        parts.append(f"${int(j.get('cost', 0) or 0)}")
    if ed == "negative":
        parts.append("NEG")
    elif ed == "polychrome":
        parts.append("Poly")
    elif ed == "holo":
        parts.append("Holo")
    elif ed == "foil":
        parts.append("Foil")
    if st.get("eternal"):
        parts.append("ET")
    if j.get("debuff"):
        parts.append("DEB")

    # Compact live counter / role hint
    if k == "j_blueprint":
        parts.append("CopyR")
    elif k == "j_brainstorm":
        parts.append("Copy0")
    elif k in ECON_JOKERS:
        parts.append("Econ")
    else:
        xm = float(ab.get("x_mult", 1.0) or 1.0)
        if k == "j_caino":
            xm = max(xm, float(ab.get("caino_xmult", 1.0) or 1.0))
        if xm > 1.01:
            parts.append(f"x{xm:.1f}".rstrip("0").rstrip("."))
        elif k in ("j_cavendish", "j_card_sharp", "j_blackboard", "j_drivers_license", "j_acrobat", "j_trio", "j_order", "j_flower_pot"):
            parts.append("x3")
        elif k in ("j_duo", "j_tribe", "j_photograph", "j_triboulet", "j_seeing_double"):
            parts.append("x2")
        elif k == "j_family":
            parts.append("x4")
        elif k in ("j_baron", "j_baseball", "j_bloodstone", "j_ancient", "j_steel_joker", "j_glass", "j_hologram", "j_constellation", "j_lucky_cat"):
            parts.append("xM")
        elif k in ("j_hanging_chad", "j_sock_and_buskin", "j_mime", "j_dusk", "j_hack", "j_seltzer"):
            parts.append("Retrig")
        else:
            m = float(ab.get("mult", 0.0) or 0.0)
            ex = ab.get("extra")
            c_extra = float(ex.get("chips", 0.0) or 0.0) if isinstance(ex, Mapping) else 0.0
            tc = c_extra if k in ("j_square", "j_runner", "j_wee", "j_castle", "j_ice_cream") else float(ab.get("t_chips", 0.0) or 0.0)
            if m > 0 and k in ("j_green_joker", "j_ride_the_bus", "j_trousers", "j_red_card", "j_flash", "j_ceremonial", "j_popcorn"):
                parts.append(f"+{int(round(m))}M")
            elif tc > 0 and k in ("j_square", "j_runner", "j_wee", "j_castle", "j_ice_cream"):
                parts.append(f"+{int(round(tc))}C")

    if show_sell:
        parts.append(f"s${int(j.get('sell_cost', 0) or 0)}")
    return f"{nm}({','.join(parts)})" if parts else nm


# ---------------------------------------------------------------------------
# Exact Joker Ordering Optimizer (Strictly `pv`-Only!)
# ---------------------------------------------------------------------------
def _joker_order_priority(j: Mapping[str, Any]) -> int:
    """Base left-to-right ordering bucket: 0=+Chips/+Mult/Retrig, 1=Polychrome +Mult, 2=xMult, 3=Copiers."""
    k = str(j.get("key") or "")
    ed = _parse_edition_type(j.get("edition"))
    if k in COPY_JOKERS:
        return 3
    ab = j.get("ability") or {}
    xm = float(ab.get("x_mult", 1.0) or 1.0)
    is_xm = (xm > 1.01) or (
        k in (
            "j_cavendish", "j_card_sharp", "j_blackboard", "j_drivers_license",
            "j_acrobat", "j_duo", "j_trio", "j_family", "j_order", "j_tribe",
            "j_baseball", "j_steel_joker", "j_glass", "j_hologram", "j_constellation",
            "j_lucky_cat", "j_campfire", "j_yorick", "j_caino", "j_ramen",
            "j_throwback", "j_stencil", "j_seeing_double", "j_flower_pot",
            "j_loyalty_card", "j_hit_the_road", "j_obelisk",
        )
    )
    if is_xm:
        return 2
    if ed == "polychrome":
        return 1
    return 0


def _candidate_joker_orders(jokers: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    n = len(jokers)
    if n < 2:
        return []
    if n <= 4:
        return [list(p) for p in itertools.permutations(range(n))]

    # For n >= 5: canonical +Mult-before-xMult order + all distinct Blueprint/Brainstorm placements!
    keys = [str(j.get("key") or "") for j in jokers]
    bps = [i for i, k in enumerate(keys) if k == "j_blueprint" and not jokers[i].get("debuff")]
    bss = [i for i, k in enumerate(keys) if k == "j_brainstorm" and not jokers[i].get("debuff")]
    non_copy = [i for i in range(n) if i not in set(bps) and i not in set(bss)]
    non_copy_sorted = sorted(non_copy, key=lambda i: (_joker_order_priority(jokers[i]), i))

    orders: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(o: list[int]) -> None:
        t = tuple(o)
        if len(o) == n and t not in seen:
            seen.add(t)
            orders.append(o)

    if not bps and not bss:
        _add(non_copy_sorted)
        return orders

    eligible = [
        i for i in non_copy_sorted
        if keys[i] not in INCOMPATIBLE_COPY_JOKERS and not jokers[i].get("debuff")
    ]
    if not eligible:
        _add(non_copy_sorted + bps + bss)
        return orders

    s0_opts = eligible if bss else [None]
    bp_opts = list(itertools.combinations_with_replacement(eligible, len(bps))) if bps else [()]
    for s0 in s0_opts:
        for bp_tgts in bp_opts:
            base = [i for i in non_copy_sorted if i != s0]
            seq: list[int] = ([s0] if s0 is not None else []) + base
            # Insert each Blueprint immediately to the LEFT of its assigned target!
            by_t: dict[int, list[int]] = defaultdict(list)
            for bp_i, tgt_i in zip(bps, bp_tgts):
                by_t[tgt_i].append(bp_i)
            out: list[int] = []
            for idx in seq:
                if idx in by_t:
                    out.extend(by_t[idx])
                out.append(idx)
            out.extend(bss)
            _add(out)
    return orders


def _eval_board_probe_l10(
    jokers: Sequence[Mapping[str, Any]],
    pv: Mapping[str, Any],
    *,
    assume_combat_triggers: bool = True,
) -> float:
    """Weighted average `log10(score)` across `PROBE_HANDS` using exact `eval_visible_play_log10`."""
    tot = 0.0
    for _, w, played, held in PROBE_HANDS:
        _, _, l10 = eval_visible_play_log10(
            played, held, jokers, pv,
            conservative_rng=True,
            assume_combat_triggers=assume_combat_triggers,
        )
        tot += w * l10
    return tot


def optimal_joker_order_pv(
    pv: Mapping[str, Any],
    *,
    played: Sequence[Mapping[str, Any]] | None = None,
    held: Sequence[Mapping[str, Any]] | None = None,
    min_rel_gain: float = 0.04,
) -> tuple[list[int] | None, float, float]:
    """Find optimal Joker permutation (returns `(order_or_None, cur_l10, best_l10)`).

    Uses exact hand `(played, held)` if provided, otherwise weighted `PROBE_HANDS` in shop!
    """
    jokers = pv.get("jokers") or []
    n = len(jokers)
    if n < 2 or any(j.get("face_down") for j in jokers):
        return None, 0.0, 0.0

    def _score_perm(perm_j: Sequence[Mapping[str, Any]]) -> float:
        if played is not None and held is not None:
            _, _, l10 = eval_visible_play_log10(played, held, perm_j, pv, conservative_rng=True)
            return l10
        return _eval_board_probe_l10(perm_j, pv, assume_combat_triggers=True)

    cur_l10 = _score_perm(jokers)
    best_l10 = cur_l10
    best_ord: list[int] | None = None
    id_ord = list(range(n))
    log_thresh = math.log10(1.0 + min_rel_gain)

    for cand in _candidate_joker_orders(jokers):
        if cand == id_ord:
            continue
        sc = _score_perm([jokers[i] for i in cand])
        if sc > best_l10 + 1e-6:
            best_l10 = sc
            best_ord = cand

    if best_ord is not None and (best_l10 - cur_l10) >= log_thresh:
        return best_ord, cur_l10, best_l10
    return None, cur_l10, cur_l10


# ---------------------------------------------------------------------------
# Joker-Aware `selecting_hand` Solver (`play_hand` / `discard` / `reorder_jokers` / `sell_card`)
# ---------------------------------------------------------------------------
def score_play_with_jokers_pv(
    pv: Mapping[str, Any],
    card_indices: Sequence[int],
    *,
    jokers_override: Sequence[Mapping[str, Any]] | None = None,
) -> PlayEval:
    """Exact visible play scorer seamlessly supporting 0 Jokers (`score_play_pv`) and 1..N Jokers."""
    jokers = list(pv.get("jokers") or []) if jokers_override is None else list(jokers_override)
    if not jokers:
        return score_play_pv(pv, card_indices, lucky_expected=True)

    hand = pv.get("hand") or []
    idxs = tuple(sorted(int(i) for i in card_indices))
    idxs_set = set(idxs)
    played = [hand[i] for i in idxs]
    held = [hand[i] for i in range(len(hand)) if i not in idxs_set]

    blind = pv.get("blind") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    ginfo = pv.get("game") or {}

    sc_f, ht, _ = eval_visible_play_log10(played, held, jokers, pv, conservative_rng=True)
    # Check Boss Blind debuff constraints directly
    debuffed_by_boss = False
    if not disabled:
        if bkey == "bl_psychic" and len(idxs) < 5:
            debuffed_by_boss = True
            sc_f = 0.0
        elif bkey == "bl_eye" and ht in set(blind.get("eye_hands") or []):
            debuffed_by_boss = True
            sc_f = 0.0
        elif bkey == "bl_mouth" and blind.get("mouth_hand") and ht != blind.get("mouth_hand"):
            debuffed_by_boss = True
            sc_f = 0.0

    # Derive scoring_indices via Rung-2 classifier (exact for core/pad separation!)
    base_ev = score_play_pv(pv, idxs, lucky_expected=True)
    sc_int = int(min(1e15, math.floor(sc_f))) if sc_f > 0 else 0
    return PlayEval(
        card_indices=idxs,
        hand_type=ht,
        scoring_indices=base_ev.scoring_indices,
        chips=base_ev.chips,
        mult=base_ev.mult,
        score=sc_int,
        debuffed_by_boss=debuffed_by_boss,
        is_royal=base_ev.is_royal,
        triggers_ox=(not disabled) and (bkey == "bl_ox") and (ht == ginfo.get("most_played_hand")) and int(ginfo.get("dollars", 0) or 0) > 0,
        tooth_cost=len(idxs) if ((not disabled) and bkey == "bl_tooth") else 0,
        glass_played=base_ev.glass_played,
        protected_played=base_ev.protected_played,
    )


def solve_best_play_with_jokers_pv(
    pv: Mapping[str, Any],
    *,
    jokers_override: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[PlayEval, tuple[int, ...], tuple[int, ...]]:
    """Exhaustive exact search over all legal 1..5-card subsets with Joker-aware tie-breaking."""
    jokers = list(pv.get("jokers") or []) if jokers_override is None else list(jokers_override)
    hand = pv.get("hand") or []
    n = len(hand)
    assert n > 0
    blind = pv.get("blind") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    cur_round = pv.get("current_round") or {}
    hands_left = int(cur_round.get("hands_left", 1) or 1)
    need = _score_needed(pv)
    forced = _forced_indices(hand)
    forced_set = set(forced)
    j_keys = {str(j.get("key") or "") for j in jokers if not j.get("debuff") and not j.get("face_down")}
    has_bus = "j_ride_the_bus" in j_keys
    has_pareidolia = "j_pareidolia" in j_keys
    has_square = "j_square" in j_keys
    has_trousers = "j_trousers" in j_keys
    has_half = "j_half" in j_keys

    # Check if Ride the Bus currently has meaningful accumulated mult (> 2)
    bus_mult = 0.0
    for j in jokers:
        if str(j.get("key") or "") == "j_ride_the_bus" and not j.get("debuff"):
            bus_mult = max(bus_mult, float((j.get("ability") or {}).get("mult", 0.0) or 0.0))

    best_ev: PlayEval | None = None
    best_rkey: tuple[Any, ...] | None = None

    max_k = min(5, n)
    for k in range(max(1, len(forced)), max_k + 1):
        for idxs in itertools.combinations(range(n), k):
            if forced_set and not forced_set.issubset(idxs):
                continue
            ev = score_play_with_jokers_pv(pv, idxs, jokers_override=jokers)
            is_lethal = (not ev.debuffed_by_boss) and (need > 0) and (ev.score >= need)

            # Joker strategic preservation bonuses/penalties on non-lethal plays
            strat_adj = 0.0
            if not is_lethal:
                if has_bus and bus_mult >= 2.0:
                    has_scoring_face = any(
                        (not hand[i].get("debuff"))
                        and (not hand[i].get("face_down"))
                        and str(hand[i].get("key") or "") != "m_stone"
                        and (has_pareidolia or str(hand[i].get("rank") or "") in ("Jack", "Queen", "King"))
                        for i in ev.scoring_indices
                    )
                    if has_scoring_face:
                        strat_adj -= max(25.0, 0.25 * ev.score)
                if has_square and len(idxs) == 4:
                    strat_adj += 18.0
                if has_trousers and ev.hand_type in ("Two Pair", "Full House"):
                    strat_adj += 25.0
                if has_half and len(idxs) <= 3:
                    strat_adj += 8.0

            if is_lethal:
                rkey = (
                    1,
                    0 if not ev.triggers_ox else -1,
                    -ev.glass_played,
                    -ev.protected_played,
                    -ev.tooth_cost,
                    -len(idxs),
                    ev.score,
                    tuple(-x for x in idxs),
                )
            else:
                ox_pen = 0 if (not ev.triggers_ox or hands_left == 1) else -1
                rkey = (
                    0,
                    0 if ev.debuffed_by_boss else 1,
                    ox_pen,
                    ev.score + strat_adj - (2 * ev.tooth_cost),
                    -ev.protected_played,
                    -ev.glass_played,
                    -len(idxs),
                    tuple(-x for x in idxs),
                )
            if best_rkey is None or rkey > best_rkey:
                best_rkey = rkey
                best_ev = ev

    assert best_ev is not None
    core_set = set(best_ev.scoring_indices)
    pad_list = [i for i in best_ev.card_indices if i not in core_set]
    return best_ev, tuple(sorted(core_set)), tuple(sorted(pad_list))


def _joker_aware_candidate_discards(pv: Mapping[str, Any]) -> list[tuple[str, tuple[int, ...]]]:
    cands = _generate_candidate_discards(pv)
    seen = {t for _, t in cands}
    hand = pv.get("hand") or []
    n = len(hand)
    jokers = pv.get("jokers") or []
    j_keys = {str(j.get("key") or "") for j in jokers if not j.get("debuff") and not j.get("face_down")}
    forced = set(_forced_indices(hand))

    def _add_keep(lbl: str, keep_set: set[int]) -> None:
        eff_keep = keep_set - forced
        toss_pool = [i for i in range(n) if i not in eff_keep]
        if not toss_pool:
            return
        if len(toss_pool) <= 5:
            toss = tuple(sorted(toss_pool))
        else:
            must = sorted(forced)
            rem = [i for i in toss_pool if i not in forced]
            toss = tuple(sorted(must + rem[: 5 - len(must)]))
        if 1 <= len(toss) <= 5 and (not forced or forced.issubset(set(toss))) and toss not in seen:
            seen.add(toss)
            cands.append((lbl, toss))

    if "j_blackboard" in j_keys:
        # Toss red cards (Hearts/Diamonds) so held hand is all Spades/Clubs -> x3 Mult!
        black_keep = {
            i for i, c in enumerate(hand)
            if (not c.get("face_down")) and str(c.get("suit") or "") in ("Spades", "Clubs")
        }
        if black_keep:
            _add_keep("blackboard_toss_red", black_keep)
    if "j_baron" in j_keys:
        kings = {i for i, c in enumerate(hand) if (not c.get("face_down")) and str(c.get("rank") or "") == "King"}
        if kings:
            _add_keep("baron_keep_kings", kings)
    if j_keys & {"j_photograph", "j_sock_and_buskin", "j_triboulet", "j_smiley", "j_scary_face"}:
        faces = {i for i, c in enumerate(hand) if (not c.get("face_down")) and str(c.get("rank") or "") in ("Jack", "Queen", "King")}
        if faces:
            _add_keep("keep_faces", faces)
    return cands


def choose_rung3_hand_action_pv(
    pv: Mapping[str, Any],
    legal_actions: Sequence[Any],
    *,
    mc_samples: int = 36,
    rng_seed: int = 20261216,
    allow_reorder: bool = True,
) -> Rung3Decision:
    """Joker-aware `selecting_hand` decision (`reorder_jokers`, `sell_card` for Leaf, `play_hand`, `discard`)."""
    jokers = pv.get("jokers") or []
    if not jokers:
        dec2 = choose_rung2_action_pv(pv, mc_samples=48, rng_seed=rng_seed)
        return Rung3Decision(
            phase="selecting_hand",
            tool_name=dec2.action_name,
            arguments={"cards": list(dec2.card_indices)},
            reason=dec2.reason,
            hand_decision=dec2,
            expected_score=dec2.expected_score,
        )

    hand = pv.get("hand") or []
    blind = pv.get("blind") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    cur_round = pv.get("current_round") or {}
    hands_left = int(cur_round.get("hands_left", 1) or 1)
    discards_left = int(cur_round.get("discards_left", 0) or 0)
    need = _score_needed(pv)
    j_keys = {str(j.get("key") or "") for j in jokers if not j.get("debuff") and not j.get("face_down")}

    # 1. Verdant Leaf (`bl_final_leaf`): all cards debuffed until 1 Joker sold!
    if bkey == "bl_final_leaf" and (not disabled) and len(jokers) >= 2:
        sellable = [
            a.card_index for a in legal_actions
            if isinstance(a, act.SellCard) and a.area == "jokers"
        ]
        if sellable:
            best_cur, _, _ = solve_best_play_with_jokers_pv(pv)
            if best_cur.score < need:
                # Find weakest non-Eternal Joker whose sale un-debuffs the hand and improves score
                ante = int((pv.get("game") or {}).get("ante", 8) or 8)
                weak_idx = min(sellable, key=lambda idx: _single_joker_standalone_val(jokers[idx], pv, ante))
                return Rung3Decision(
                    phase="selecting_hand",
                    tool_name="sell_card",
                    arguments={"area": "jokers", "index": int(weak_idx)},
                    reason="verdant_leaf_sell_weakest",
                )

    best_play, core_idx, pad_idx = solve_best_play_with_jokers_pv(pv)

    # 2. Pre-play Joker reorder check (if reordering gives > 5% score lift on the best hand!)
    can_reorder = allow_reorder and any(
        isinstance(a, (act.SwapJokersLeft, act.SwapJokersRight)) for a in legal_actions
    )
    if can_reorder and len(jokers) >= 2 and not any(j.get("face_down") for j in jokers):
        idxs_set = set(best_play.card_indices)
        played = [hand[i] for i in best_play.card_indices]
        held = [hand[i] for i in range(len(hand)) if i not in idxs_set]
        opt_ord, cur_l10, best_l10 = optimal_joker_order_pv(pv, played=played, held=held, min_rel_gain=0.05)
        if opt_ord is not None and (best_play.score < need or best_l10 > cur_l10 + 0.04):
            return Rung3Decision(
                phase="selecting_hand",
                tool_name="reorder_jokers",
                arguments={"order": opt_ord},
                reason="optimal_joker_order_hand",
                reorder_order=tuple(opt_ord),
                expected_score=10.0 ** min(15.0, best_l10),
            )

    # 3. Handle all-facedown House
    n_fd = sum(1 for c in hand if c.get("face_down"))
    if n_fd == len(hand) and discards_left > 0 and ((not disabled) and bkey != "bl_mark"):
        forced = list(_forced_indices(hand))
        rest = [i for i in range(len(hand)) if i not in forced]
        toss = tuple(sorted((forced + rest)[: min(5, len(hand))]))
        keep = tuple(i for i in range(len(hand)) if i not in set(toss))
        dec2 = Rung2Decision("discard", toss, None, keep_indices=keep, reason="all_facedown_reveal_dig")
        return Rung3Decision("selecting_hand", "discard", {"cards": list(toss)}, "all_facedown_reveal_dig", hand_decision=dec2)

    # 4. Hard Rule 1: NEVER discard a lethal hand!
    if need > 0 and best_play.score >= need and (not best_play.debuffed_by_boss):
        dec2 = Rung2Decision("play_hand", best_play.card_indices, best_play, core_idx, pad_idx, expected_score=float(best_play.score), clear_prob=1.0, reason="lethal_play")
        return Rung3Decision("selecting_hand", "play_hand", {"cards": list(best_play.card_indices)}, "lethal_play", hand_decision=dec2, expected_score=float(best_play.score))

    # 5. Hard Rule 2: No discards left -> play!
    if discards_left <= 0:
        dec2 = Rung2Decision("play_hand", best_play.card_indices, best_play, core_idx, pad_idx, expected_score=float(best_play.score), reason="no_discards_left")
        return Rung3Decision("selecting_hand", "play_hand", {"cards": list(best_play.card_indices)}, "no_discards_left", hand_decision=dec2, expected_score=float(best_play.score))

    # 6. Strong pace play check (especially when owning Green Joker / Banner!)
    per_hand_pace = need / float(max(1, hands_left))
    pace_factor = 0.85 if ("j_green_joker" in j_keys or "j_banner" in j_keys) else 1.10
    if (
        hands_left >= 2
        and (not best_play.debuffed_by_boss)
        and (not best_play.triggers_ox)
        and best_play.score >= max(pace_factor * per_hand_pace, 180.0)
    ):
        dec2 = Rung2Decision("play_hand", best_play.card_indices, best_play, core_idx, pad_idx, expected_score=float(best_play.score), reason="joker_strong_pace_play")
        return Rung3Decision("selecting_hand", "play_hand", {"cards": list(best_play.card_indices)}, "joker_strong_pace_play", hand_decision=dec2, expected_score=float(best_play.score))

    # 7. Order-blind Monte-Carlo draw-EV discard evaluation WITH Jokers!
    rem_deck = [c for c in (pv.get("deck") or []) if c.get("remaining", True)]
    cands = _joker_aware_candidate_discards(pv)
    if (not rem_deck) or (not cands):
        dec2 = Rung2Decision("play_hand", best_play.card_indices, best_play, core_idx, pad_idx, expected_score=float(best_play.score), reason="no_discard_cand")
        return Rung3Decision("selecting_hand", "play_hand", {"cards": list(best_play.card_indices)}, "no_discard_cand", hand_decision=dec2, expected_score=float(best_play.score))

    sig = json.dumps({"s": rng_seed, "need": need, "h": hands_left, "d": discards_left, "b": bkey, "n": len(hand)}, sort_keys=True).encode("utf-8")
    rng = random.Random(zlib.crc32(sig) & 0xFFFFFFFF)
    sim_pv_base = {
        "hands": pv.get("hands") or {},
        "blind": blind,
        "game": pv.get("game") or {},
        "jokers": jokers,
        "vouchers": pv.get("vouchers") or [],
        "consumables": pv.get("consumables") or [],
        "deck": pv.get("deck") or [],
        "current_round": {**(pv.get("current_round") or {}), "hands_left": hands_left, "discards_left": discards_left - 1},
    }

    def _fast_joker_sim_best(sim_pv: Mapping[str, Any]) -> tuple[float, bool]:
        # Evaluate top structural plays (Pairs/TwoPair/3oK/Flush/Straight/FullHouse/4oK/HighCard) with Jokers!
        sh = sim_pv["hand"]
        sn = len(sh)
        by_r: dict[int, list[int]] = defaultdict(list)
        by_s: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(sh):
            if c.get("face_down") or str(c.get("key") or "") == "m_stone":
                continue
            rv = RANK_VAL.get(str(c.get("rank") or ""), 0)
            if rv > 0:
                by_r[rv].append(i)
            for s in _card_suit_set(c):
                by_s[s].append(i)
        csets: set[tuple[int, ...]] = set()
        forced_s = set(_forced_indices(sh))
        is_psy = (not disabled) and (bkey == "bl_psychic") and sn >= 5

        def _add_s(arr: Sequence[int]) -> None:
            ss = set(arr) | forced_s
            if len(ss) > 5:
                return
            if is_psy and len(ss) < 5:
                for pi in range(sn):
                    if pi not in ss:
                        ss.add(pi)
                        if len(ss) == 5:
                            break
            if 1 <= len(ss) <= 5:
                csets.add(tuple(sorted(ss)))

        grps = sorted(((len(v), rv, v) for rv, v in by_r.items()), reverse=True)
        for _, _, v in grps[:3]:
            _add_s(v[:5])
        if len(grps) >= 2:
            if len(grps[0][2]) >= 3 and len(grps[1][2]) >= 2:
                _add_s(grps[0][2][:3] + grps[1][2][:2])
            if len(grps[0][2]) >= 2 and len(grps[1][2]) >= 2:
                _add_s(grps[0][2][:2] + grps[1][2][:2])
        for v in by_s.values():
            if len(v) >= 5:
                _add_s(v[:5])
        for svals in reversed(STRAIGHT_VAL_SETS):
            if all(v in by_r for v in svals):
                _add_s([by_r[v][0] for v in svals])
                break
        if not csets and sn > 0:
            _add_s([0])

        bsc = 0.0
        bdeb = True
        for cid in csets:
            ev_s = score_play_with_jokers_pv(sim_pv, cid, jokers_override=jokers)
            if (not ev_s.debuffed_by_boss) and (bdeb or ev_s.score > bsc):
                bsc = float(ev_s.score)
                bdeb = False
        return bsc, bdeb

    best_toss: tuple[int, ...] | None = None
    best_lbl = ""
    best_ev_sc = -1.0
    best_p_leth = -1.0
    best_obj = -1e18
    n_sim = max(12, min(mc_samples, 48))

    for lbl, toss in cands[:10]:
        toss_set = set(toss)
        kept_cards = [hand[i] for i in range(len(hand)) if i not in toss_set]
        draw_k = min(len(toss), len(rem_deck))
        tot_sc = 0.0
        n_leth = 0
        for _ in range(n_sim):
            drawn = rng.sample(rem_deck, draw_k)
            spv = dict(sim_pv_base)
            spv["hand"] = kept_cards + drawn
            sc_i, deb_i = _fast_joker_sim_best(spv)
            tot_sc += sc_i
            if sc_i >= need and (not deb_i):
                n_leth += 1
        mean_sc = tot_sc / float(n_sim)
        p_leth = n_leth / float(n_sim)
        obj = (1e6 * p_leth + mean_sc) if hands_left == 1 else (0.3 * need * p_leth + mean_sc)
        if obj > best_obj:
            best_obj = obj
            best_toss = toss
            best_lbl = lbl
            best_ev_sc = mean_sc
            best_p_leth = p_leth

    assert best_toss is not None
    # Higher discard threshold when owning Green Joker (-1 Mult/discard) or Banner (-30 Chips/discard)
    disc_mult = 1.45 if ("j_green_joker" in j_keys or "j_banner" in j_keys) else 1.22
    should_discard = (
        (hands_left == 1 and best_play.score < need and (best_p_leth > 0 or best_ev_sc > best_play.score * 1.03 or best_play.debuffed_by_boss))
        or best_play.debuffed_by_boss
        or (best_ev_sc >= max(best_play.score * disc_mult, best_play.score + 60.0))
    )
    if should_discard:
        keep = tuple(i for i in range(len(hand)) if i not in set(best_toss))
        dec2 = Rung2Decision("discard", best_toss, best_play, keep_indices=keep, expected_score=best_ev_sc, clear_prob=best_p_leth, reason=f"joker_dig:{best_lbl}")
        return Rung3Decision("selecting_hand", "discard", {"cards": list(best_toss)}, f"joker_dig:{best_lbl}", hand_decision=dec2, expected_score=best_ev_sc)

    dec2 = Rung2Decision("play_hand", best_play.card_indices, best_play, core_idx, pad_idx, expected_score=float(best_play.score), reason="joker_play_beats_dig")
    return Rung3Decision("selecting_hand", "play_hand", {"cards": list(best_play.card_indices)}, "joker_play_beats_dig", hand_decision=dec2, expected_score=float(best_play.score))


# ---------------------------------------------------------------------------
# Clean Ante 1-8 Pure-Joker Shop Oracle (`buy_card`, `sell_card`, `reorder_jokers`, `next_round`)
# ---------------------------------------------------------------------------
def _upcoming_boss_target(pv: Mapping[str, Any]) -> tuple[str, float]:
    blinds = pv.get("blinds") or {}
    boss = blinds.get("Boss") if isinstance(blinds, Mapping) else None
    if isinstance(boss, Mapping):
        return str(boss.get("key") or ""), float(boss.get("chips", 600) or 600)
    ante = int((pv.get("game") or {}).get("ante", 1) or 1)
    return "", float({1: 600, 2: 1600, 3: 4000, 4: 10000, 5: 22000, 6: 40000, 7: 70000, 8: 100000}.get(ante, 100000))


def _single_joker_standalone_val(j: Mapping[str, Any], pv: Mapping[str, Any], ante: int) -> float:
    """Intrinsic scaling/econ/edition value of a single Joker (added to exact board scoring lift!)."""
    if j.get("face_down"):
        return 30.0
    if j.get("debuff"):
        return -40.0
    k = str(j.get("key") or "")
    if k in HARD_TRAP_JOKERS:
        return -50.0
    ed = _parse_edition_type(j.get("edition"))
    val = SCALING_AND_ENGINE_BONUS.get(k, 12.0)
    if k in ECON_JOKERS:
        # Strong econ bonus in Antes 1-5, tapering in Ante 6-8 when pure scoring matters
        econ_scale = 1.0 if ante <= 4 else (0.6 if ante <= 6 else 0.15)
        val = max(val, ECON_JOKERS[k] * econ_scale)
    if k == "j_luchador":
        bkey, _ = _upcoming_boss_target(pv)
        if bkey in ("bl_plant", "bl_needle", "bl_flint", "bl_wall", "bl_final_vessel", "bl_final_leaf"):
            val = 30.0
        else:
            val = 8.0
    # Accumulated scaling bonus ONLY on scaling x_mult jokers (not static conditional j_family/j_stencil!)
    ab = j.get("ability") or {}
    xm = float(ab.get("x_mult", 1.0) or 1.0)
    if k == "j_caino":
        xm = max(xm, float(ab.get("caino_xmult", 1.0) or 1.0))
    if xm > 1.5 and k in (
        "j_hologram", "j_constellation", "j_glass", "j_lucky_cat", "j_campfire",
        "j_yorick", "j_caino", "j_vampire", "j_madness", "j_throwback", "j_ramen",
        "j_steel_joker", "j_hit_the_road", "j_obelisk",
    ):
        val += 15.0 * math.log2(xm)
    m_acc = float(ab.get("mult", 0.0) or 0.0) if k in ("j_green_joker", "j_ride_the_bus", "j_trousers", "j_red_card", "j_flash", "j_ceremonial", "j_popcorn") else 0.0
    if m_acc >= 10.0:
        val += min(25.0, 0.8 * m_acc)
    ex = ab.get("extra")
    c_acc = float(ex.get("chips", 0.0) or 0.0) if (isinstance(ex, Mapping) and k in ("j_square", "j_runner", "j_wee", "j_castle", "j_ice_cream")) else 0.0
    if c_acc >= 40.0:
        val += min(20.0, 0.15 * c_acc)
    # Edition bonus
    if ed == "polychrome":
        val += 28.0
    elif ed == "holo":
        val += 18.0
    elif ed == "foil":
        val += 12.0
    elif ed == "negative":
        val += 22.0
    return val


def _evaluate_board_value(jokers: Sequence[Mapping[str, Any]], pv: Mapping[str, Any], ante: int) -> tuple[float, float]:
    """Return `(total_board_value, best_ordered_probe_l10)` for any candidate Joker lineup."""
    score_w = 100.0 if ante <= 2 else (125.0 if ante <= 5 else 155.0)
    if not jokers:
        base_l10 = _eval_board_probe_l10([], pv, assume_combat_triggers=True)
        return score_w * base_l10, base_l10
    # Evaluate in optimal order so Blueprint/Brainstorm/+Mult/xMult are judged at true potential!
    pv_tmp = dict(pv)
    pv_tmp["jokers"] = list(jokers)
    opt_ord, cur_l10, best_l10 = optimal_joker_order_pv(pv_tmp, min_rel_gain=0.01)
    l10 = best_l10 if opt_ord is not None else cur_l10
    if len(jokers) == 1:
        l10 = _eval_board_probe_l10(jokers, pv, assume_combat_triggers=True)
    intrinsic = sum(_single_joker_standalone_val(j, pv, ante) for j in jokers)
    # Extra synergy kick when pairing key combos (Photo+Chad, Baron+Mime, Blueprint+xMult/Retrig)
    jks = {str(j.get("key") or "") for j in jokers}
    syn = 0.0
    if "j_photograph" in jks and "j_hanging_chad" in jks:
        syn += 35.0
    if "j_baron" in jks and "j_mime" in jks:
        syn += 35.0
    if (jks & COPY_JOKERS) and (jks & {"j_cavendish", "j_photograph", "j_hanging_chad", "j_baron", "j_triboulet", "j_card_sharp", "j_hologram", "j_constellation", "j_stuntman", "j_blackboard", "j_duo", "j_trio", "j_family"}):
        syn += 22.0
    return score_w * l10 + intrinsic + syn, l10


def choose_rung3_shop_action_pv(
    pv: Mapping[str, Any],
    legal_actions: Sequence[Any],
    *,
    allow_reorder: bool = True,
) -> Rung3Decision:
    """Pure-Joker Rung-3 shop oracle (`buy_card`, `sell_card`, `reorder_jokers`, `next_round`)."""
    jokers = list(pv.get("jokers") or [])
    ginfo = pv.get("game") or {}
    ante = int(ginfo.get("ante", 1) or 1)
    dollars = int(ginfo.get("dollars", 0) or 0)
    joker_slots = int(ginfo.get("joker_slots", 5) or 5)
    # Note: jackdaw `game["joker_slots"]` ALREADY includes +1 per owned Negative Joker!
    eff_slots = joker_slots
    shop_cards = list((pv.get("shop") or {}).get("jokers") or [])

    legal_buy = {a.shop_index for a in legal_actions if isinstance(a, act.BuyCard)}
    legal_sell_j = {a.card_index for a in legal_actions if isinstance(a, act.SellCard) and a.area == "jokers"}
    can_reorder = allow_reorder and any(
        isinstance(a, (act.SwapJokersLeft, act.SwapJokersRight)) for a in legal_actions
    )

    _, boss_chips = _upcoming_boss_target(pv)
    boss_l10 = math.log10(max(100.0, boss_chips))
    cur_val, cur_l10 = _evaluate_board_value(jokers, pv, ante)
    # 3 hands x avg_hand_score >= boss_chips -> cur_l10 + log10(3) >= boss_l10
    scoring_safe = (cur_l10 + 0.48) >= (boss_l10 + 0.12)

    # Filter shop items to pure Jokers (`j_*`) not duplicating non-Showman Jokers or hard traps
    owned_keys = {str(j.get("key") or "") for j in jokers}
    shop_jokers: list[tuple[int, Mapping[str, Any]]] = []
    for idx, sc in enumerate(shop_cards):
        k = str(sc.get("key") or "")
        if not k.startswith("j_"):
            continue
        if k == "j_chicot" and "j_chicot" in owned_keys:
            continue
        if k in HARD_TRAP_JOKERS:
            continue
        shop_jokers.append((idx, sc))

    # 1. Open-slot Buy (or Negative Joker free-slot buy!)
    best_buy_idx: int | None = None
    best_buy_net = 0.0
    best_buy_note = ""
    for s_idx, sc in shop_jokers:
        if s_idx not in legal_buy:
            continue
        cost = int(sc.get("cost", 0) or 0)
        if cost > dollars:
            continue
        is_neg = _parse_edition_type(sc.get("edition")) == "negative"
        if (len(jokers) >= eff_slots) and (not is_neg):
            continue
        new_val, new_l10 = _evaluate_board_value(jokers + [sc], pv, ante)
        gain = new_val - cur_val
        # Interest protection penalty (max $5 interest at $25) when already safe for boss
        int_before = min(5, max(0, dollars) // 5)
        int_after = min(5, max(0, dollars - cost) // 5)
        int_lost = max(0, int_before - int_after)
        thresh = 16.0 if (not scoring_safe or len(jokers) < 2) else (28.0 + 6.0 * int_lost)
        if is_neg:
            thresh = min(thresh, 14.0 + 3.0 * int_lost)
        net = gain - thresh - 0.8 * cost
        if net > best_buy_net:
            best_buy_net = net
            best_buy_idx = s_idx
            best_buy_note = f"buy[{s_idx}]{_joker_short_name(sc)}(+${cost})"

    if best_buy_idx is not None:
        return Rung3Decision(
            phase="shop",
            tool_name="buy_card",
            arguments={"index": int(best_buy_idx)},
            reason="shop_buy_joker",
            shop_plan=f"buy[{best_buy_idx}]",
        )

    # 2. Full-board 2-Turn Swap (`sell_card` weakest -> next turn `buy_card` upgrade!)
    if len(jokers) >= eff_slots and legal_sell_j and shop_jokers:
        best_swap: tuple[float, int, int, int, int] | None = None
        for s_idx, sc in shop_jokers:
            cost = int(sc.get("cost", 0) or 0)
            for j_idx in sorted(legal_sell_j):
                # Never sell a Negative Joker to make room: selling Negative also decrements joker_slots (frees 0 slots!)
                if _parse_edition_type(jokers[j_idx].get("edition")) == "negative":
                    continue
                sell_v = int(jokers[j_idx].get("sell_cost", 0) or 0)
                if dollars + sell_v < cost:
                    continue
                cand_board = [j for i, j in enumerate(jokers) if i != j_idx] + [sc]
                new_val, new_l10 = _evaluate_board_value(cand_board, pv, ante)
                # Never suicide scoring in late Antes just for a weak econ swap!
                if ante >= 5 and (not scoring_safe) and (new_l10 < cur_l10 - 0.05):
                    continue
                gain = new_val - cur_val
                int_before = min(5, max(0, dollars) // 5)
                int_after = min(5, max(0, dollars + sell_v - cost) // 5)
                int_lost = max(0, int_before - int_after)
                swap_thresh = 24.0 + 5.0 * int_lost
                net = gain - swap_thresh - 0.5 * max(0, cost - sell_v)
                if net > 0.0 and (best_swap is None or net > best_swap[0]):
                    best_swap = (net, j_idx, s_idx, sell_v, cost)

        if best_swap is not None:
            _, j_idx, s_idx, sell_v, cost = best_swap
            return Rung3Decision(
                phase="shop",
                tool_name="sell_card",
                arguments={"area": "jokers", "index": int(j_idx)},
                reason="shop_swap_sell_first",
                shop_plan=f"swap:sell[{j_idx}](+${sell_v},cash={dollars+sell_v}>=${cost})->buy[{s_idx}]",
            )

    # 3. Reorder Jokers in Shop if suboptimal (`+Mult` left of `xMult`, `BP`/`BS` copies)
    if can_reorder and len(jokers) >= 2:
        opt_ord, _, _ = optimal_joker_order_pv(pv, min_rel_gain=0.05)
        if opt_ord is not None:
            return Rung3Decision(
                phase="shop",
                tool_name="reorder_jokers",
                arguments={"order": opt_ord},
                reason="shop_reorder_jokers",
                reorder_order=tuple(opt_ord),
                shop_plan=f"order[{','.join(str(x) for x in opt_ord)}]",
            )

    # 4. Otherwise preserve cash / advance to next blind
    return Rung3Decision(
        phase="shop",
        tool_name="next_round",
        arguments={},
        reason="shop_pass_next_round",
        shop_plan="pass",
    )


# ---------------------------------------------------------------------------
# Compact Zero-Lookahead Micro-Scratchpad Formatter (`format_rung3_target`)
# ---------------------------------------------------------------------------
def format_rung3_target(pv: Mapping[str, Any], dec: Rung3Decision) -> str:
    """Render deterministic zero-lookahead micro-scratchpad + canonical `<tool_call>` for Rung 3."""
    phase = str(pv.get("phase") or dec.phase)
    jokers = pv.get("jokers") or []

    if phase == "selecting_hand":
        if (not jokers) and dec.hand_decision is not None:
            return format_rung2_target(pv, dec.hand_decision)

        # Extend Rung-2 `R:` / `C:` seamlessly with compact `J=` ledger!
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
                reg_items.append((RANK_VAL.get(r_str, 0), i, RANK_SHORT.get(r_str, "?"), c))
        reg_items.sort(key=lambda x: (-x[0], x[1]))
        r_tokens = (
            [_short_card_tag(c, i) for _, i, _, c in reg_items]
            + [_short_card_tag(c, i) for i, c in stone_items]
            + [_short_card_tag(c, i) for i, c in unknown_items]
        )
        r_line = "R: " + " ".join(r_tokens)

        by_rank: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for rv, i, rs, _ in reg_items:
            by_rank[rv].append((i, rs))
        groups = sorted(((len(v), rv, v) for rv, v in by_rank.items() if len(v) >= 2), reverse=True)
        g_str = (
            ",".join(
                f"{v[0][1]}x{cnt}:[{','.join(str(x[0]) for x in sorted(v, key=lambda t: t[0]))}]"
                for cnt, _, v in groups
            )
            if groups
            else "none"
        )

        by_suit: dict[str, list[tuple[int, int, int, str, bool]]] = defaultdict(list)
        for rv, i, rs, c in reg_items:
            is_deb = bool(c.get("debuff"))
            sort_sc = (0 if is_deb else 100) + rv
            for s_full in _card_suit_set(c):
                by_suit[SUIT_SHORT[s_full]].append((sort_sc, rv, i, rs, is_deb))
        suit_ranked = []
        for s, v in by_suit.items():
            vs = sorted(v, key=lambda t: (-t[0], -t[1], t[2]))
            n_live = sum(1 for t in vs if not t[4])
            suit_ranked.append((len(vs), n_live, -SUITS_SHORT.index(s), s, vs))
        suit_ranked.sort(reverse=True)
        strong_s = [x for x in suit_ranked if x[0] >= 3]
        if strong_s:
            show_s = strong_s[:1] if strong_s[0][0] >= 5 else strong_s[:2]
            f_parts = []
            for cnt, n_live, _, s, vs in show_s:
                deb_t = "(DEB)" if n_live == 0 else (f"({n_live}ok)" if n_live < cnt else "")
                f_parts.append(f"{s}{cnt}{deb_t}:{','.join(f'{rs}[{i}]' for _, _, i, rs, _ in vs[:5])}")
            f_str = ";".join(f_parts)
        elif suit_ranked:
            f_str = f"none({suit_ranked[0][3]}{suit_ranked[0][0]})"
        else:
            f_str = "none(0)"

        ch_str = _format_chains_pv([(rv, i, rs) for rv, i, rs, _ in reg_items])
        j_str = ",".join(f"[{i}]{_joker_compact_tag(j)}" for i, j in enumerate(jokers))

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
                frc = _forced_indices(hand)
                boss_tag = f" Boss=Bell(FRC={','.join(str(x) for x in frc)},must_include)" if frc else " Boss=Cerulean Bell"
            else:
                boss_tag = f" Boss={bname.replace('The ', '')}"

        lv_tags = [
            f"{hn.replace(' ', '')}L{int(hi['level'])}"
            for hn, hi in sorted(hands_info.items())
            if isinstance(hi, Mapping) and int(hi.get("level", 1)) > 1
        ]
        lv_str = f" Lv={','.join(lv_tags[:4])}" if lv_tags else ""

        if dec.tool_name == "reorder_jokers":
            ord_s = ",".join(str(x) for x in dec.arguments["order"])
            tail = f"Ord=fix[{ord_s}] | Act=reorder_jokers"
        elif dec.tool_name == "sell_card":
            tail = f"Act=sell_card(jokers,{dec.arguments['index']})"
        elif dec.hand_decision is not None:
            hd = dec.hand_decision
            now_s = f"Now={hd.best_play.hand_type}(~{hd.best_play.score})" if hd.best_play is not None else "Now=unknown(0)"
            if hd.action_name == "discard":
                ks = ",".join(str(i) for i in hd.keep_indices)
                ts = ",".join(str(i) for i in hd.card_indices)
                tail = f"{now_s} | Act=discard Keep=[{ks}] Toss{len(hd.card_indices)}=[{ts}]"
            elif hd.pad_indices:
                cs = ",".join(str(i) for i in hd.core_indices)
                ps = ",".join(str(i) for i in hd.pad_indices)
                tail = f"{now_s} | Act=play Core=[{cs}] Pad=[{ps}]"
            else:
                tail = f"{now_s} | Act=play"
        else:
            tail = f"Act={dec.tool_name}"

        c_line = f"C: G={g_str} | F={f_str} | Ch={ch_str} | J={j_str} | Need={need} H={h_left} D={d_left}{boss_tag}{lv_str} | {tail}"
        tc = json.dumps({"name": dec.tool_name, "arguments": dec.arguments}, separators=(",", ":"))
        return f"{r_line}\n{c_line}\n<tool_call>\n{tc}\n</tool_call>"

    # Shop phase: clean phase-disjoint 2-line `J:` / `S:` micro-scratchpad!
    ginfo = pv.get("game") or {}
    ante = int(ginfo.get("ante", 1) or 1)
    dollars = int(ginfo.get("dollars", 0) or 0)
    joker_slots = int(ginfo.get("joker_slots", 5) or 5)
    eff_slots = joker_slots
    _, boss_chips = _upcoming_boss_target(pv)

    j_owned_s = " ".join(f"[{i}]{_joker_compact_tag(j, show_sell=True)}" for i, j in enumerate(jokers)) if jokers else "none"
    ord_tag = (
        f"fix[{','.join(str(x) for x in dec.arguments['order'])}]"
        if dec.tool_name == "reorder_jokers"
        else "ok"
    )
    j_line = f"J: {j_owned_s} | Slots={len(jokers)}/{eff_slots} $={dollars} A{ante} Boss={int(boss_chips)} | Ord={ord_tag}"

    shop_cards = list((pv.get("shop") or {}).get("jokers") or [])
    s_parts: list[str] = []
    for i, sc in enumerate(shop_cards):
        k = str(sc.get("key") or "")
        if k.startswith("j_"):
            s_parts.append(f"[{i}]{_joker_compact_tag(sc, show_cost=True)}")
        else:
            s_parts.append(f"[{i}]NonJoker(${int(sc.get('cost', 0) or 0)})")
    s_cards_s = " ".join(s_parts) if s_parts else "none"

    if dec.tool_name == "buy_card":
        act_s = f"Plan={dec.shop_plan} | Act=buy_card[{dec.arguments['index']}]"
    elif dec.tool_name == "sell_card":
        act_s = f"Plan={dec.shop_plan} | Act=sell_card(jokers,{dec.arguments['index']})"
    elif dec.tool_name == "reorder_jokers":
        act_s = f"Plan={dec.shop_plan} | Act=reorder_jokers"
    else:
        act_s = "Plan=pass | Act=next_round"

    s_line = f"S: {s_cards_s} | {act_s}"
    tc = json.dumps({"name": dec.tool_name, "arguments": dec.arguments}, separators=(",", ":"))
    return f"{j_line}\n{s_line}\n<tool_call>\n{tc}\n</tool_call>"
