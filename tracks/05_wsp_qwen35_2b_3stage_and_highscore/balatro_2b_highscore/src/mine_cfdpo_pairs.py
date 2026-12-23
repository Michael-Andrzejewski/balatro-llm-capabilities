"""Fast CPU Counterfactual Preference-Pair Miner for Local CF-DPO (`src/train_cfdpo_local.py`).

Reads Qwen rollout transcript directories (from `eval_highscore.py` or
`selfplay_rest_em.py`), reconstructs exact `HumanBalatroEnv` states by
replaying each seed's recorded primitive action tape from `Game.new` (strictly
exposing ONLY `game.player_view(episode_key)` + `Legality.VANILLA` to the
teacher), identifies high-leverage mistakes across four target categories:

  (a) `death_blind`    - last 1-4 clean turns before game-over / forfeit
  (b) `pivot_shop`     - skipping/leaving affordable S-tier Joker/Voucher/Pack/Consumable
                         or buying known trap items (`Wheel of Fortune` on clean core
                         Jokers, `Planet Merchant`, selling core S-tier Jokers)
  (c) `hand_suboptimal` / `illegal_action` - suboptimal `selecting_hand` decisions or
                         any malformed/illegal turn
  (d) `ordering_error` - Joker or hand ordering mistakes when `Blueprint`,
                         `Brainstorm`, or `Photograph` is active

Runs lightweight CPU 1-step engine verification on a cloned replay state for
every `chosen` action (and compares exact `Decimal` chips scored whenever both
`chosen` and `rejected` are `play_hand`, keeping ONLY strictly superior plays).
Outputs deduplicated, per-episode-capped preference pairs JSONL directly ready
for `src/train_cfdpo_local.py`, plus a comprehensive stats JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.core import Game, IllegalActionError, Legality

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_builder import (
    REORDER_TOOLS,
    ante_to_band,
    discover_transcript_files,
    extract_tool_from_turn,
    format_tool_call,
    is_quarantined_seed,
    parse_episodes_from_jsonl,
    write_jsonl,
)
from src.human_balatro_env import (
    build_system_prompt,
    format_decimal_exact,
    parse_tool_call,
    sanitize_hand_score_decimal,
)

# ---------------------------------------------------------------------------
# High-Leverage Balatro Key Tables (Vanilla 1.0.1o Keys, Strictly Public Rules)
# ---------------------------------------------------------------------------
S_TIER_JOKER_KEYS: frozenset[str] = frozenset(
    {
        "j_blueprint",
        "j_brainstorm",
        "j_baron",
        "j_mime",
        "j_perkeo",
        "j_triboulet",
        "j_idol",
        "j_photograph",
        "j_hanging_chad",
        "j_sock_and_buskin",
        "j_dusk",
        "j_burglar",
        "j_dna",
        "j_invisible",
        "j_mail",
        "j_ticket",
        "j_trading",
        "j_reserved_parking",
        "j_cloud_9",
        "j_rocket",
        "j_to_the_moon",
        "j_diet_cola",
        "j_bloodstone",
        "j_oops",
        "j_ancient",
        "j_turtle_bean",
        "j_sixth_sense",
        "j_constellation",
        "j_hologram",
        "j_yorick",
        "j_caino",
        "j_chicot",
        "j_luchador",
        "j_ring_master",
        "j_hack",
        "j_selzer",
        "j_cavendish",
        "j_card_sharp",
        "j_baseball",
        "j_steel_joker",
        "j_glass",
    }
)

CORE_PROTECTED_JOKER_KEYS: frozenset[str] = frozenset(
    {
        "j_blueprint",
        "j_brainstorm",
        "j_baron",
        "j_mime",
        "j_perkeo",
        "j_triboulet",
        "j_idol",
        "j_photograph",
        "j_hanging_chad",
        "j_sock_and_buskin",
        "j_dusk",
        "j_burglar",
        "j_dna",
    }
)

HIGH_VALUE_VOUCHER_KEYS: frozenset[str] = frozenset(
    {
        "v_directors_cut",
        "v_retcon",
        "v_blank",
        "v_antimatter",
        "v_overstock_norm",
        "v_overstock_plus",
        "v_clearance_sale",
        "v_liquidation",
        "v_reroll_surplus",
        "v_reroll_glut",
        "v_seed_money",
        "v_money_tree",
        "v_grabber",
        "v_nacho_tong",
        "v_wasteful",
        "v_recyclomancy",
        "v_paint_brush",
        "v_palette",
        "v_observatory",
        "v_telescope",
        "v_omen_globe",
        "v_crystal_ball",
        "v_tarot_merchant",
        "v_tarot_tycoon",
    }
)

HIGH_VALUE_CONSUMABLE_KEYS: frozenset[str] = frozenset(
    {
        "c_death",
        "c_hanged_man",
        "c_chariot",
        "c_devil",
        "c_justice",
        "c_strength",
        "c_fool",
        "c_hermit",
        "c_temperance",
        "c_emperor",
        "c_cryptid",
        "c_deja_vu",
        "c_trance",
        "c_talisman",
        "c_medium",
        "c_ectoplasm",
        "c_immolate",
        "c_aura",
        "c_soul",
        "c_wraith",
        "c_ankh",
    }
)

TRAP_VOUCHER_KEYS: frozenset[str] = frozenset(
    {
        "v_planet_merchant",
        "v_planet_tycoon",
        "v_magic_trick",
        "v_illusion",
    }
)

ORDER_SENSITIVE_JOKER_KEYS: frozenset[str] = frozenset(
    {
        "j_blueprint",
        "j_brainstorm",
        "j_photograph",
    }
)


# ---------------------------------------------------------------------------
# Pluggable Teacher Interface & Adapter
# ---------------------------------------------------------------------------
class TeacherAdapter:
    """Normalizes any callable or `.act(pv, legal)` teacher object into a uniform interface."""

    def __init__(self, impl: Any, *, use_macros: bool = True) -> None:
        self._impl = impl
        self.use_macros = bool(use_macros)

    def reset(self) -> None:
        reset_fn = getattr(self._impl, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def decide(
        self,
        pv: Mapping[str, Any],
        legal_actions: Sequence[Any],
    ) -> tuple[str, dict[str, Any], str] | None:
        """Query teacher strictly on `(pv, legal_actions)` and validate legality."""
        if hasattr(self._impl, "act") and callable(self._impl.act):
            raw = self._impl.act(pv, legal_actions)
        elif callable(self._impl):
            raw = self._impl(pv, legal_actions)
        else:
            raise TypeError(f"Teacher object {type(self._impl)} is neither callable nor has .act()")

        if raw is None:
            return None

        if isinstance(raw, str):
            raw_str = raw
        elif hasattr(raw, "to_tool_call") and callable(raw.to_tool_call):
            raw_str = str(raw.to_tool_call())
        elif hasattr(raw, "tool_name") and hasattr(raw, "arguments"):
            raw_str = format_tool_call(str(raw.tool_name), dict(raw.arguments or {}))
        elif isinstance(raw, tuple) and len(raw) == 2:
            raw_str = format_tool_call(str(raw[0]), dict(raw[1] or {}))
        elif isinstance(raw, Mapping) and "name" in raw:
            raw_str = format_tool_call(str(raw["name"]), dict(raw.get("arguments") or {}))
        else:
            return None

        parsed = parse_tool_call(raw_str, pv, list(legal_actions), enable_macros=self.use_macros)
        if not parsed.legal_ok or not parsed.tool_name or not parsed.vanilla_actions:
            return None
        canon_str = format_tool_call(parsed.tool_name, parsed.arguments or {})
        return parsed.tool_name, dict(parsed.arguments or {}), canon_str


DEFAULT_TEACHER_CANDIDATES: tuple[str, ...] = (
    "src.drspectred_teacher_v2:DrSpectredTeacher",
    "src.drspectred_teacher:DrSpectredTeacher",
)


def load_teacher_adapter(
    teacher: Any = None,
    *,
    teacher_module: str | None = None,
    use_macros: bool = True,
) -> TeacherAdapter:
    """Resolve an injected teacher, `--teacher-module pkg.mod:Symbol`, or default `DrSpectredTeacher` (v2 -> v1)."""
    if teacher is not None:
        if isinstance(teacher, TeacherAdapter):
            return teacher
        return TeacherAdapter(teacher, use_macros=use_macros)

    candidates = [teacher_module] if teacher_module else list(DEFAULT_TEACHER_CANDIDATES)
    last_exc: Exception | None = None
    mod = None
    attr_name = "DrSpectredTeacher"
    mod_name = ""
    for spec in candidates:
        if ":" in spec:
            mod_name, attr_name = spec.split(":", 1)
        else:
            mod_name, attr_name = spec, "DrSpectredTeacher"
        try:
            cand_mod = importlib.import_module(mod_name)
            if hasattr(cand_mod, attr_name):
                mod = cand_mod
                break
            last_exc = AttributeError(f"Teacher module {mod_name!r} has no attribute {attr_name!r}")
        except Exception as exc:
            last_exc = exc
            if teacher_module:
                raise ImportError(
                    f"Could not import teacher module {mod_name!r}: {exc}. "
                    "Pass --teacher-module <module>:<callable_or_class> or inject `teacher=`."
                ) from exc

    if mod is None:
        if isinstance(last_exc, AttributeError):
            raise last_exc
        raise ImportError(
            f"Could not import any default teacher module ({candidates}): {last_exc}. "
            "Pass --teacher-module <module>:<callable_or_class> or inject `teacher=`."
        ) from last_exc

    sym = getattr(mod, attr_name)
    if inspect.isclass(sym):
        sig = inspect.signature(sym.__init__)
        if "use_macros" in sig.parameters:
            inst = sym(use_macros=use_macros)
        else:
            inst = sym()
        return TeacherAdapter(inst, use_macros=use_macros)

    if callable(sym):
        sig = inspect.signature(sym)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        # 2-arg callable is a direct policy fn(pv, legal); 0/1-arg is a factory returning a teacher
        if len(params) >= 2:
            return TeacherAdapter(sym, use_macros=use_macros)
        if "use_macros" in sig.parameters:
            return TeacherAdapter(sym(use_macros=use_macros), use_macros=use_macros)
        return TeacherAdapter(sym(), use_macros=use_macros)

    return TeacherAdapter(sym, use_macros=use_macros)


# ---------------------------------------------------------------------------
# Mistake Classifiers (Pure `player_view` Inspection)
# ---------------------------------------------------------------------------
def _joker_has_edition(joker: Mapping[str, Any]) -> bool:
    ed = joker.get("edition")
    if not ed:
        return False
    if isinstance(ed, str):
        return ed.lower() not in ("", "none", "base")
    if isinstance(ed, Mapping):
        if ed.get("type"):
            return True
        return any(bool(ed.get(k)) for k in ("foil", "holo", "polychrome", "negative"))
    return False


def _is_affordable(cost: Any, dollars: int, bankrupt_at: int) -> bool:
    if cost is None:
        return True
    try:
        c = int(cost)
    except Exception:
        return False
    return (dollars - c) >= bankrupt_at


def _analyze_pivot_shop_mistake(
    pv: Mapping[str, Any],
    model_tool: str | None,
    model_args: Mapping[str, Any],
    teacher_tool: str,
    teacher_args: Mapping[str, Any],
) -> tuple[bool, float, str]:
    """Detect high-leverage pivot-shop / pack-opening / trap-buy mistakes strictly from `pv`."""
    phase = str(pv.get("phase") or "")
    if phase not in ("shop", "pack_opening"):
        return False, 0.0, ""

    game_info = pv.get("game") or {}
    dollars = int(game_info.get("dollars", 0) or 0)
    bankrupt_at = int(game_info.get("bankrupt_at", 0) or 0)
    jokers = pv.get("jokers") or []
    shop = pv.get("shop") or {}
    pack = pv.get("pack") or {}

    shop_cards = shop.get("jokers") or []
    shop_vouchers = shop.get("vouchers") or []
    shop_boosters = shop.get("boosters") or []
    pack_cards = pack.get("cards") or []

    # 1. Selling a core S-tier Joker when teacher does NOT sell it
    if model_tool == "sell_card" and model_args.get("area") == "jokers":
        idx = model_args.get("index")
        if isinstance(idx, int) and 0 <= idx < len(jokers):
            jkey = str(jokers[idx].get("key") or "")
            if jkey in CORE_PROTECTED_JOKER_KEYS and teacher_tool != "sell_card":
                return True, 3.8, f"sold_core_joker:{jkey}"

    # 2. Trap purchases: Wheel of Fortune on clean core Jokers or trap Vouchers
    if model_tool in ("buy_card", "buy_and_use"):
        idx = model_args.get("index")
        if isinstance(idx, int) and 0 <= idx < len(shop_cards):
            ckey = str(shop_cards[idx].get("key") or "")
            if ckey == "c_wheel_of_fortune":
                has_clean_core = any(
                    str(j.get("key") or "") in CORE_PROTECTED_JOKER_KEYS and not _joker_has_edition(j)
                    for j in jokers
                    if not j.get("face_down")
                )
                if has_clean_core:
                    return True, 3.4, "trap_wheel_of_fortune_on_clean_core"
    if model_tool == "pick_pack":
        idx = model_args.get("index")
        if isinstance(idx, int) and 0 <= idx < len(pack_cards):
            ckey = str(pack_cards[idx].get("key") or "")
            if ckey == "c_wheel_of_fortune":
                has_clean_core = any(
                    str(j.get("key") or "") in CORE_PROTECTED_JOKER_KEYS and not _joker_has_edition(j)
                    for j in jokers
                    if not j.get("face_down")
                )
                if has_clean_core:
                    return True, 3.4, "trap_wheel_of_fortune_pack"
    if model_tool == "redeem_voucher":
        idx = model_args.get("index")
        if isinstance(idx, int) and 0 <= idx < len(shop_vouchers):
            vkey = str(shop_vouchers[idx].get("key") or "")
            if vkey in TRAP_VOUCHER_KEYS:
                return True, 3.2, f"trap_voucher:{vkey}"

    # 3. Missed affordable S-tier Joker / Voucher / Consumable / Booster recommended by teacher
    if teacher_tool in ("buy_card", "buy_and_use"):
        t_idx = teacher_args.get("index")
        if isinstance(t_idx, int) and 0 <= t_idx < len(shop_cards):
            item = shop_cards[t_idx]
            ikey = str(item.get("key") or "")
            if _is_affordable(item.get("cost"), dollars, bankrupt_at):
                if ikey in S_TIER_JOKER_KEYS:
                    bonus = 3.6 if model_tool in ("next_round", "reroll") else 2.8
                    return True, bonus, f"missed_s_tier_joker:{ikey}"
                if ikey in HIGH_VALUE_CONSUMABLE_KEYS:
                    bonus = 2.8 if model_tool in ("next_round", "reroll") else 2.2
                    return True, bonus, f"missed_pivot_consumable:{ikey}"
                if model_tool == "next_round":
                    return True, 2.0, f"left_shop_missed_buy:{ikey}"

    if teacher_tool == "redeem_voucher":
        t_idx = teacher_args.get("index")
        if isinstance(t_idx, int) and 0 <= t_idx < len(shop_vouchers):
            item = shop_vouchers[t_idx]
            vkey = str(item.get("key") or "")
            if _is_affordable(item.get("cost"), dollars, bankrupt_at):
                if vkey in HIGH_VALUE_VOUCHER_KEYS:
                    return True, 3.5, f"missed_high_value_voucher:{vkey}"
                if model_tool == "next_round":
                    return True, 2.2, f"left_shop_missed_voucher:{vkey}"

    if teacher_tool == "open_booster":
        t_idx = teacher_args.get("index")
        if isinstance(t_idx, int) and 0 <= t_idx < len(shop_boosters):
            item = shop_boosters[t_idx]
            bkey = str(item.get("key") or "")
            if _is_affordable(item.get("cost"), dollars, bankrupt_at) and model_tool in ("next_round", "reroll"):
                return True, 2.4, f"skipped_booster:{bkey}"

    if teacher_tool == "pick_pack":
        t_idx = teacher_args.get("index")
        if isinstance(t_idx, int) and 0 <= t_idx < len(pack_cards):
            item = pack_cards[t_idx]
            pkey = str(item.get("key") or "")
            if pkey in S_TIER_JOKER_KEYS or pkey in HIGH_VALUE_CONSUMABLE_KEYS:
                bonus = 3.2 if model_tool == "skip_pack" else 2.5
                return True, bonus, f"missed_pack_pivot:{pkey}"
            if model_tool == "skip_pack":
                return True, 2.2, f"skipped_useful_pack:{pkey}"

    return False, 0.0, ""


def _analyze_ordering_mistake(
    pv: Mapping[str, Any],
    model_tool: str | None,
    model_args: Mapping[str, Any],
    teacher_tool: str,
    teacher_args: Mapping[str, Any],
) -> tuple[bool, float, str]:
    """Detect Joker/hand ordering errors when `Blueprint`, `Brainstorm`, or `Photograph` is active."""
    jokers = pv.get("jokers") or []
    visible_jkeys = {str(j.get("key") or "") for j in jokers if not j.get("face_down")}
    active_sensitive = visible_jkeys & ORDER_SENSITIVE_JOKER_KEYS
    if not active_sensitive:
        return False, 0.0, ""

    if teacher_tool in REORDER_TOOLS and (model_tool != teacher_tool or model_args != teacher_args):
        return True, 3.0, f"missed_reorder:{','.join(sorted(active_sensitive))}"

    if (
        teacher_tool == "play_hand"
        and model_tool == "play_hand"
        and "j_photograph" in active_sensitive
    ):
        t_cards = teacher_args.get("cards") or []
        m_cards = model_args.get("cards") or []
        if t_cards != m_cards and sorted(t_cards) == sorted(m_cards):
            return True, 2.8, "photograph_play_card_order"

    return False, 0.0, ""


def _actions_equivalent(
    t_tool: str,
    t_args: Mapping[str, Any],
    m_tool: str | None,
    m_args: Mapping[str, Any],
) -> bool:
    if t_tool != m_tool:
        return False
    if dict(t_args) == dict(m_args):
        return True
    if t_tool == "discard":
        return sorted(t_args.get("cards") or []) == sorted(m_args.get("cards") or [])
    return False


# ---------------------------------------------------------------------------
# Lightweight CPU 1-Step Clone Verification
# ---------------------------------------------------------------------------
def _step_actions_on_clone(
    game: Game,
    vanilla_actions: Sequence[Any],
    episode_key: int,
) -> dict[str, Any]:
    """Execute `vanilla_actions` on a cloned replay state and return score + blind outcome."""
    g_clone = game.clone()
    try:
        for a in vanilla_actions:
            g_clone.step(a)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "chips": Decimal(0), "beat_blind": False}

    pv_after = g_clone.player_view(episode_key)
    ls = pv_after.get("last_score")
    chips = sanitize_hand_score_decimal(ls.get("total")) if isinstance(ls, Mapping) else Decimal(0)
    phase_after = str(pv_after.get("phase") or "")
    beat_blind = phase_after in ("round_eval", "shop")
    return {
        "ok": True,
        "error": None,
        "chips": chips,
        "beat_blind": beat_blind,
        "phase_after": phase_after,
    }


_FACE_RANKS: frozenset[str] = frozenset({"King", "Queen", "Jack", "K", "Q", "J"})
_ECON_HAND_JOKER_KEYS: frozenset[str] = frozenset({"j_ticket", "j_reserved_parking", "j_business"})


def _detect_strategic_low_chip_play_exemption(
    pv: Mapping[str, Any],
    chosen_cards: Sequence[int],
    rejected_cards: Sequence[int],
    *,
    chosen_beat_blind: bool,
    rejected_beat_blind: bool,
) -> str | None:
    """Return a non-empty strategic tag when a lower-chip 1-step teacher `play_hand` should be KEPT.

    Protects multi-hand endless / scaling / economy mechanics where optimal Balatro play
    intentionally scores fewer chips on the current hand:
      - `DNA` active on Hand 1 with a 1-card play (copying a Red-Seal Steel King)
      - `The Serpent` active boss blind with `hands_left > 1` (digging +3 cards per hand)
      - `Sixth Sense` active on Hand 1 playing a single `6` (Spectral generation)
      - `Ride the Bus`, `Green Joker`, `Obelisk`, `Square Joker`, or econ-hand Jokers
      - Gold Seal play, Purple Seal hold, or Steel / Gold / Baron-King held-in-hand preservation
    Never exempts a play that throws away the run on the final hand (`hands_left <= 1` when
    `rejected` would have beaten the blind and `chosen` does not).
    """
    cur_round = pv.get("current_round") or {}
    hands_played = int(cur_round.get("hands_played", 0) or 0)
    hands_left = int(cur_round.get("hands_left", 0) or 0)
    if hands_left <= 1 and rejected_beat_blind and not chosen_beat_blind:
        return None

    blind = pv.get("blind") or {}
    blind_key = str(blind.get("key") or "")
    blind_disabled = bool(blind.get("disabled", False))
    jokers = pv.get("jokers") or []
    active_jokers = {
        str(j.get("key") or "")
        for j in jokers
        if not j.get("debuff") and not j.get("face_down")
    }
    hand = pv.get("hand") or []

    c_idxs = [int(i) for i in chosen_cards if 0 <= int(i) < len(hand)]
    r_idxs = [int(i) for i in rejected_cards if 0 <= int(i) < len(hand)]
    c_set = set(c_idxs)
    r_set = set(r_idxs)
    played_c = [hand[i] for i in c_idxs]
    played_r = [hand[i] for i in r_idxs]
    held_c = [hand[i] for i in range(len(hand)) if i not in c_set]
    held_r = [hand[i] for i in range(len(hand)) if i not in r_set]

    # 1. DNA Hand-1 1-card copy
    if "j_dna" in active_jokers and hands_played == 0 and len(c_idxs) == 1:
        return "strategic_exempt:dna_hand1_copy"

    # 2. The Serpent multi-hand dig (+3 draw per play)
    if blind_key == "bl_serpent" and not blind_disabled and hands_left > 1 and not chosen_beat_blind:
        return "strategic_exempt:serpent_dig"

    # 3. Sixth Sense Hand-1 single-6 Spectral trigger
    if (
        "j_sixth_sense" in active_jokers
        and hands_played == 0
        and len(c_idxs) == 1
        and str(hand[c_idxs[0]].get("rank") or "") == "6"
    ):
        return "strategic_exempt:sixth_sense_6"

    # 4. Scaling & econ preservation Jokers
    if "j_ride_the_bus" in active_jokers:
        c_has_face = any(str(c.get("rank") or "") in _FACE_RANKS for c in played_c)
        r_has_face = any(str(c.get("rank") or "") in _FACE_RANKS for c in played_r)
        if not c_has_face and r_has_face:
            return "strategic_exempt:ride_the_bus_preserve"

    if hands_left > 1:
        if "j_obelisk" in active_jokers:
            return "strategic_exempt:obelisk_preserve"
        if "j_green_joker" in active_jokers and not rejected_beat_blind:
            return "strategic_exempt:green_joker_scale"
        if "j_square" in active_jokers and len(c_idxs) == 4 and len(r_idxs) != 4:
            return "strategic_exempt:square_joker_4card"
        if (active_jokers & _ECON_HAND_JOKER_KEYS) and not rejected_beat_blind:
            return "strategic_exempt:econ_joker_hand"

        # 5. Gold Seal played, Purple Seal held, or Steel / Gold / Baron-King held preservation
        c_gold_seals = sum(1 for c in played_c if c.get("seal") == "Gold")
        r_gold_seals = sum(1 for c in played_r if c.get("seal") == "Gold")
        if c_gold_seals > r_gold_seals:
            return "strategic_exempt:gold_seal_play"

        c_purple_held = sum(1 for c in held_c if c.get("seal") == "Purple")
        r_purple_held = sum(1 for c in held_r if c.get("seal") == "Purple")
        if c_purple_held > r_purple_held:
            return "strategic_exempt:purple_seal_hold"

        c_steel_held = sum(1 for c in held_c if c.get("key") in ("m_steel", "m_gold"))
        r_steel_held = sum(1 for c in held_r if c.get("key") in ("m_steel", "m_gold"))
        if c_steel_held > r_steel_held:
            return "strategic_exempt:steel_hand_preserve"

        if "j_baron" in active_jokers:
            c_kings_held = sum(1 for c in held_c if str(c.get("rank") or "") in ("King", "K"))
            r_kings_held = sum(1 for c in held_r if str(c.get("rank") or "") in ("King", "K"))
            if c_kings_held > r_kings_held:
                return "strategic_exempt:baron_king_hold"

    return None


def verify_chosen_vs_rejected_one_step(
    game: Game,
    pv: Mapping[str, Any],
    legal_actions: Sequence[Any],
    *,
    chosen_str: str,
    rejected_str: str,
    chosen_tool: str,
    rejected_tool: str | None,
    rejected_was_legal: bool,
    enable_macros: bool,
    episode_key: int,
    min_chip_ratio: float = 1.0,
) -> dict[str, Any]:
    """Verify `chosen` executes cleanly and, for `play_hand` vs `play_hand`, strictly outscores `rejected`
    unless a verified multi-hand strategic exemption applies (DNA Hand 1, The Serpent, Sixth Sense,
    scaling/econ Jokers, Gold/Purple Seals, or Steel/Baron held-card preservation)."""
    parsed_c = parse_tool_call(chosen_str, pv, list(legal_actions), enable_macros=enable_macros)
    if not parsed_c.legal_ok or not parsed_c.vanilla_actions:
        return {"keep": False, "verified_play_compare": False, "reason": "chosen_not_legal"}

    res_c = _step_actions_on_clone(game, parsed_c.vanilla_actions, episode_key)
    if not res_c["ok"]:
        return {"keep": False, "verified_play_compare": False, "reason": f"chosen_step_failed:{res_c['error']}"}

    # For selecting_hand `play_hand` vs `play_hand`, require strict superiority in chips (or blind clear)
    # unless a verified multi-hand strategic low-chip play exemption applies!
    if chosen_tool == "play_hand" and rejected_tool == "play_hand" and rejected_was_legal:
        parsed_r = parse_tool_call(rejected_str, pv, list(legal_actions), enable_macros=enable_macros)
        if not parsed_r.legal_ok or not parsed_r.vanilla_actions:
            return {
                "keep": True,
                "verified_play_compare": True,
                "chosen_chips": res_c["chips"],
                "rejected_chips": Decimal(0),
                "chosen_beat_blind": res_c["beat_blind"],
                "rejected_beat_blind": False,
                "bonus_weight": 1.2,
                "reason": "rejected_play_illegal_on_replay",
            }
        res_r = _step_actions_on_clone(game, parsed_r.vanilla_actions, episode_key)
        c_chips: Decimal = res_c["chips"]
        r_chips: Decimal = res_r["chips"] if res_r["ok"] else Decimal(0)
        c_beat = bool(res_c["beat_blind"])
        r_beat = bool(res_r["beat_blind"]) if res_r["ok"] else False

        strictly_better = (c_beat and not r_beat) or (
            c_chips > r_chips and c_chips >= r_chips * Decimal(str(min_chip_ratio))
        )
        if not strictly_better:
            chosen_cards = list((parsed_c.arguments or {}).get("cards") or [])
            rejected_cards = list((parsed_r.arguments or {}).get("cards") or [])
            exempt_tag = _detect_strategic_low_chip_play_exemption(
                pv,
                chosen_cards,
                rejected_cards,
                chosen_beat_blind=c_beat,
                rejected_beat_blind=r_beat,
            )
            if exempt_tag is not None:
                return {
                    "keep": True,
                    "verified_play_compare": True,
                    "chosen_chips": c_chips,
                    "rejected_chips": r_chips,
                    "chosen_beat_blind": c_beat,
                    "rejected_beat_blind": r_beat,
                    "bonus_weight": 1.15,
                    "strategic_exemption": exempt_tag,
                    "reason": exempt_tag,
                }
            return {
                "keep": False,
                "verified_play_compare": True,
                "chosen_chips": c_chips,
                "rejected_chips": r_chips,
                "reason": "chosen_not_strictly_better_chips",
            }

        bonus = 1.0
        if c_beat and not r_beat:
            bonus = 1.45
        elif r_chips > 0 and c_chips >= r_chips * Decimal("2"):
            bonus = 1.30
        elif r_chips > 0 and c_chips >= r_chips * Decimal("1.25"):
            bonus = 1.15

        return {
            "keep": True,
            "verified_play_compare": True,
            "chosen_chips": c_chips,
            "rejected_chips": r_chips,
            "chosen_beat_blind": c_beat,
            "rejected_beat_blind": r_beat,
            "bonus_weight": bonus,
            "reason": "verified_superior_play_hand",
        }

    return {
        "keep": True,
        "verified_play_compare": False,
        "chosen_chips": res_c["chips"] if chosen_tool == "play_hand" else None,
        "rejected_chips": None,
        "bonus_weight": 1.0,
        "reason": "verified_chosen_legal",
    }


# ---------------------------------------------------------------------------
# Episode Replay & Counterfactual Mining Core
# ---------------------------------------------------------------------------
def _select_episode_pairs_capped(
    candidates: list[dict[str, Any]],
    max_per_episode: int,
) -> list[dict[str, Any]]:
    """Cap pairs per episode while preserving diversity across mistake categories."""
    if max_per_episode <= 0 or len(candidates) <= max_per_episode:
        return list(candidates)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_cat[str(c["category"])].append(c)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda x: (-float(x["weight"]), int(x["turn_idx"])))

    # Round-robin across categories ordered by max weight in each category
    cat_order = sorted(by_cat.keys(), key=lambda k: float(by_cat[k][0]["weight"]), reverse=True)
    selected: list[dict[str, Any]] = []
    while len(selected) < max_per_episode and cat_order:
        next_order: list[str] = []
        for cat in cat_order:
            if len(selected) >= max_per_episode:
                break
            if by_cat[cat]:
                selected.append(by_cat[cat].pop(0))
                if by_cat[cat]:
                    next_order.append(cat)
        cat_order = next_order
    return selected


def mine_pairs_from_episode(
    ep: Any,
    teacher: TeacherAdapter,
    *,
    max_pairs_per_episode: int = 12,
    death_window: int = 4,
    min_chip_ratio: float = 1.0,
    min_weight: float = 0.2,
    max_weight: float = 6.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Replay one episode from `Game.new` and mine verified counterfactual preference pairs."""
    stats = Counter()
    header = ep.header
    seed = ep.seed
    deck = ep.deck
    stake = int(ep.stake)
    enable_macros = bool(ep.enable_macros)
    auto_advance_cashout = bool(ep.auto_advance_cashout)
    strict_sole_cashout = bool(ep.strict_sole_cashout)

    sys_prompt = build_system_prompt(
        back=deck,
        stake=stake,
        enable_macros=enable_macros,
        auto_advance_cashout=auto_advance_cashout and not strict_sole_cashout,
    )

    episode_key = random.SystemRandom().getrandbits(64) or 1
    game = Game.new(back=deck, stake=stake, seed=seed)
    init_hash = str(header.get("initial_state_hash") or "")
    if init_hash and game.state_hash() != init_hash:
        stats["replay_init_hash_mismatch"] += 1
        return [], dict(stats)

    teacher.reset()

    # Pre-identify death-window turn indices (last `death_window` clean turns before death/forfeit)
    death_turn_idxs: set[int] = set()
    if ep.termination_reason in ("game_over", "forfeit"):
        clean_turn_idxs = [
            int(t.get("turn_idx", i))
            for i, t in enumerate(ep.turns)
            if int(t.get("retry_idx", 0) or 0) == 0
        ]
        death_turn_idxs.update(clean_turn_idxs[-int(death_window) :])
        clean_hand_idxs = [
            int(t.get("turn_idx", i))
            for i, t in enumerate(ep.turns)
            if int(t.get("retry_idx", 0) or 0) == 0 and str(t.get("phase") or "") == "selecting_hand"
        ]
        death_turn_idxs.update(clean_hand_idxs[-int(death_window) :])

    candidates: list[dict[str, Any]] = []

    for rec in ep.all_records:
        rtype = rec.get("type")
        if rtype == "episode_header" or rtype == "episode_footer":
            continue

        if rtype == "auto_cashout":
            try:
                game.step(act.CashOut())
            except Exception:
                stats["replay_step_error"] += 1
                break
            continue

        if rtype != "turn":
            continue

        h_before = game.state_hash()
        expected_before = rec.get("state_hash_before")
        if expected_before and expected_before != h_before:
            stats["replay_hash_mismatch"] += 1
            break

        retry_idx = int(rec.get("retry_idx", 0) or 0)
        turn_idx = int(rec.get("turn_idx", 0) or 0)
        prompt_obs = str(rec.get("prompt_observation") or "")
        model_legal = bool(rec.get("legal", False))
        raw_model_out = str(rec.get("raw_model_output") or "").strip()

        # Pull strict human-equivalent player_view + legal_actions BEFORE stepping
        pv = game.player_view(episode_key)
        legal = game.legal_actions(Legality.VANILLA)
        phase = str(pv.get("phase") or rec.get("phase") or "unknown")
        ante = int((pv.get("game") or {}).get("ante", rec.get("ante", 1)) or 1)

        if retry_idx == 0 and prompt_obs and "ERROR: Invalid action" not in prompt_obs and legal:
            stats["clean_turns_inspected"] += 1
            decision = teacher.decide(pv, legal)
            if decision is not None:
                t_tool, t_args, chosen_str = decision
                parsed_model = extract_tool_from_turn(rec) if model_legal else None
                m_tool = parsed_model[0] if parsed_model else None
                m_args = parsed_model[1] if parsed_model else {}
                rejected_str = format_tool_call(m_tool, m_args) if (model_legal and m_tool) else raw_model_out

                if rejected_str and rejected_str != chosen_str and not _actions_equivalent(t_tool, t_args, m_tool, m_args):
                    # Classify whether this turn is a high-leverage target mistake
                    category: str | None = None
                    base_weight = 1.0
                    reason = ""

                    is_pivot, pivot_w, pivot_reason = _analyze_pivot_shop_mistake(
                        pv, m_tool, m_args, t_tool, t_args
                    )
                    is_order, order_w, order_reason = _analyze_ordering_mistake(
                        pv, m_tool, m_args, t_tool, t_args
                    )

                    if not model_legal:
                        category = "death_blind" if turn_idx in death_turn_idxs else "illegal_action"
                        base_weight = 3.0 if category == "death_blind" else 2.4
                        reason = f"illegal_model_action:{(rec.get('parse_result') or {}).get('error_type', 'invalid')}"
                    elif is_pivot:
                        category = "pivot_shop"
                        base_weight = pivot_w
                        reason = pivot_reason
                    elif is_order:
                        category = "ordering_error"
                        base_weight = order_w
                        reason = order_reason
                    elif turn_idx in death_turn_idxs:
                        category = "death_blind"
                        base_weight = 2.8 if phase == "selecting_hand" else 2.3
                        reason = f"pre_death_turn:{phase}"
                    elif phase == "selecting_hand":
                        category = "hand_suboptimal"
                        base_weight = 1.8
                        reason = f"selecting_hand_diff:{t_tool}_vs_{m_tool}"

                    if category is not None:
                        ver = verify_chosen_vs_rejected_one_step(
                            game=game,
                            pv=pv,
                            legal_actions=legal,
                            chosen_str=chosen_str,
                            rejected_str=rejected_str,
                            chosen_tool=t_tool,
                            rejected_tool=m_tool,
                            rejected_was_legal=model_legal,
                            enable_macros=enable_macros,
                            episode_key=episode_key,
                            min_chip_ratio=min_chip_ratio,
                        )
                        if ver["verified_play_compare"]:
                            stats["play_hand_1step_checked"] += 1
                        if ver["keep"]:
                            if ver["verified_play_compare"]:
                                stats["play_hand_1step_kept"] += 1
                            if ver.get("strategic_exemption"):
                                stats["play_hand_strategic_exempt_kept"] += 1
                            w = base_weight * float(ver.get("bonus_weight", 1.0))
                            if ante >= 7:
                                w *= 1.15
                            if stake > 1:
                                w *= 1.15
                            w = round(max(float(min_weight), min(float(max_weight), w)), 4)

                            candidates.append(
                                {
                                    "system": sys_prompt,
                                    "prompt": prompt_obs,
                                    "chosen_action": chosen_str,
                                    "rejected_action": rejected_str,
                                    "weight": w,
                                    "category": category,
                                    "seed": seed,
                                    "stake": stake,
                                    "turn_idx": turn_idx,
                                    "ante": ante,
                                    "ante_band": ante_to_band(ante),
                                    "phase": phase,
                                    "teacher_tool": t_tool,
                                    "model_tool": m_tool,
                                    "verified_1step": bool(ver["verified_play_compare"]),
                                    "chosen_chips": format_decimal_exact(ver["chosen_chips"])
                                    if ver.get("chosen_chips") is not None
                                    else None,
                                    "rejected_chips": format_decimal_exact(ver["rejected_chips"])
                                    if ver.get("rejected_chips") is not None
                                    else None,
                                    "strategic_exemption": ver.get("strategic_exemption"),
                                    "reason": f"{reason}|{ver['reason']}",
                                }
                            )
                        else:
                            stats["dropped_by_verification"] += 1

        # Advance replay engine strictly along the recorded vanilla actions
        if model_legal:
            vacts = rec.get("vanilla_actions") or []
            step_failed = False
            for enc in vacts:
                try:
                    prim = act.decode_action(enc)
                    game.step(prim)
                except Exception:
                    stats["replay_step_error"] += 1
                    step_failed = True
                    break
            if step_failed:
                break

    capped = _select_episode_pairs_capped(candidates, max_pairs_per_episode)
    stats["candidates_before_cap"] += len(candidates)
    stats["pairs_after_cap"] += len(capped)
    return capped, dict(stats)


def mine_cfdpo_pairs(
    inputs: Sequence[str | Path],
    *,
    out_jsonl: str | Path,
    out_stats: str | Path | None = None,
    teacher: Any = None,
    teacher_module: str | None = None,
    max_pairs_per_episode: int = 12,
    max_pairs: int | None = None,
    death_window: int = 4,
    min_chip_ratio: float = 1.0,
    min_weight: float = 0.2,
    max_weight: float = 6.0,
    allow_eval_seeds: bool = False,
    use_macros: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Mine deduplicated, 1-step-verified CF-DPO pairs across transcript inputs."""
    t0 = time.perf_counter()
    adapter = load_teacher_adapter(teacher=teacher, teacher_module=teacher_module, use_macros=use_macros)
    files = discover_transcript_files(inputs)

    episodes_scanned = 0
    quarantined_skipped = 0
    agg_stats: Counter[str] = Counter()
    dedup_seen: set[tuple[str, str, str]] = set()
    all_pairs: list[dict[str, Any]] = []
    duplicates_removed = 0

    for jf in files:
        for ep in parse_episodes_from_jsonl(jf):
            episodes_scanned += 1
            if is_quarantined_seed(ep.seed) and not allow_eval_seeds:
                quarantined_skipped += 1
                continue

            ep_pairs, ep_stats = mine_pairs_from_episode(
                ep,
                adapter,
                max_pairs_per_episode=int(max_pairs_per_episode),
                death_window=int(death_window),
                min_chip_ratio=float(min_chip_ratio),
                min_weight=float(min_weight),
                max_weight=float(max_weight),
            )
            agg_stats.update(ep_stats)

            for pair in ep_pairs:
                p_hash = hashlib.sha256(pair["prompt"].encode("utf-8")).hexdigest()
                dedup_key = (p_hash, pair["chosen_action"], pair["rejected_action"])
                if dedup_key in dedup_seen:
                    duplicates_removed += 1
                    continue
                dedup_seen.add(dedup_key)
                all_pairs.append(pair)

    # Optional global cap keeping highest-leverage pairs, then deterministic shuffle
    if max_pairs is not None and len(all_pairs) > int(max_pairs):
        all_pairs.sort(key=lambda x: (-float(x["weight"]), str(x["seed"]), int(x["turn_idx"])))
        all_pairs = all_pairs[: int(max_pairs)]

    rng = random.Random(int(seed))
    rng.shuffle(all_pairs)
    out_path = write_jsonl(all_pairs, out_jsonl)

    weights = [float(p["weight"]) for p in all_pairs]
    stats_report = {
        "inputs": [str(x) for x in inputs],
        "out_jsonl": str(out_path),
        "files_scanned": len(files),
        "episodes_scanned": episodes_scanned,
        "quarantined_episodes_skipped": quarantined_skipped,
        "pairs_written": len(all_pairs),
        "duplicates_removed": duplicates_removed,
        "by_category": dict(Counter(str(p["category"]) for p in all_pairs)),
        "by_phase": dict(Counter(str(p["phase"]) for p in all_pairs)),
        "by_ante_band": dict(Counter(str(p["ante_band"]) for p in all_pairs)),
        "by_stake": {str(k): v for k, v in sorted(Counter(int(p["stake"]) for p in all_pairs).items())},
        "unique_seeds": len({(str(p["seed"]), int(p["stake"])) for p in all_pairs}),
        "weight_stats": {
            "min": round(min(weights), 4) if weights else 0.0,
            "mean": round(sum(weights) / len(weights), 4) if weights else 0.0,
            "max": round(max(weights), 4) if weights else 0.0,
        },
        "replay_and_verification": dict(agg_stats),
        "wall_sec": round(time.perf_counter() - t0, 3),
    }

    stats_path = Path(out_stats) if out_stats is not None else out_path.with_suffix(".stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(stats_report, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    stats_report["stats_path"] = str(stats_path)
    return stats_report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Mine 1-step-verified counterfactual DPO preference pairs from Qwen Balatro transcripts."
    )
    ap.add_argument("--inputs", type=str, nargs="+", required=True, help="Transcript dirs or .jsonl files")
    ap.add_argument("--out-jsonl", type=str, required=True, help="Output CF-DPO pairs JSONL path")
    ap.add_argument("--out-stats", type=str, default=None, help="Output stats JSON path")
    ap.add_argument(
        "--teacher-module",
        type=str,
        default=None,
        help="Optional pluggable teacher 'pkg.mod:ClassOrFn' (defaults to src.drspectred_teacher_v2:DrSpectredTeacher with fallback to v1)",
    )
    ap.add_argument("--max-pairs-per-episode", type=int, default=12)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--death-window", type=int, default=4, help="Last N clean turns before death to target")
    ap.add_argument("--min-chip-ratio", type=float, default=1.0, help="Minimum chosen/rejected chip ratio for play_hand")
    ap.add_argument("--min-weight", type=float, default=0.2)
    ap.add_argument("--max-weight", type=float, default=6.0)
    ap.add_argument("--no-macros", action="store_true")
    ap.add_argument("--allow-eval-seeds", action="store_true", help="Diagnostic override: allow BHS7/8/9 seeds")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = mine_cfdpo_pairs(
        inputs=args.inputs,
        out_jsonl=args.out_jsonl,
        out_stats=args.out_stats,
        teacher_module=args.teacher_module,
        max_pairs_per_episode=int(args.max_pairs_per_episode),
        max_pairs=args.max_pairs,
        death_window=int(args.death_window),
        min_chip_ratio=float(args.min_chip_ratio),
        min_weight=float(args.min_weight),
        max_weight=float(args.max_weight),
        allow_eval_seeds=bool(args.allow_eval_seeds),
        use_macros=not bool(args.no_macros),
        seed=int(args.seed),
    )
    print(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
