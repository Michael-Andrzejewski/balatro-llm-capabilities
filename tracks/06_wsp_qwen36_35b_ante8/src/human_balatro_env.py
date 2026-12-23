"""Canonical 100% Human-Equivalent Endless Balatro Environment (`jackdaw` v1.3.0).

Compliance guarantees:
  1. Reads EXCLUSIVELY from `game.player_view(episode_key)` using a private
     per-episode 64-bit random `episode_key`. Never calls `bot_view()`,
     `to_dict()`, `from_dict()`, `replace_state()`, `clone()`, `preview_play()`,
     or reads raw `game.hand` / `game.jokers` / `game.deck`.
  2. Uses `Legality.VANILLA` across all phases (`blind_select`, `selecting_hand`,
     `shop`, `pack_opening`, plus `round_eval` if `auto_advance_cashout=False`).
  3. True Endless Mode past Ante 8 (`won` never terminates the episode when
     `endless=True`, `max_turns=2500`), supporting Red Deck White Stake
     (`stake=1`) through Gold Stake (`stake=8`).
  4. Strict `retry_then_forfeit` invalid-action handling (zero fallback auto-play,
     unchanged state hash on errors, hard caps on consecutive/total errors,
     shop actions, and consecutive reorders).
  5. Pure neutral vanilla Balatro tooltips (zero coaching hints, zero synthetic
     role tags) plus a compact <40-token bottom HUD recap immediately before
     `LEGAL TOOLS` to mitigate GatedDeltaNet prompt forgetting.
  6. Overflow-safe `Decimal(prec=60)` score tracking (`NaN`/`inf`/`>=1e308`
     clamped to `Decimal("1e308")`) and complete turn-by-turn JSONL transcripts
     with every primitive vanilla action recorded for bit-exact `Game.new` replay.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import random
import re
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.core import Game, IllegalActionError, Legality

from src.balatro_tooltips import (
    EDITION_NAMES,
    ENHANCEMENT_NAMES,
    RANK_ORDER,
    RANK_SHORT,
    SEAL_NAMES,
    SUIT_SHORT,
    blind_name,
    blind_rule,
    center_name,
    center_tooltip,
    deck_name,
    stake_name,
    tag_name,
    tag_tooltip,
)

# ---------------------------------------------------------------------------
# Overflow-safe Decimal(prec=60) grading arithmetic
# ---------------------------------------------------------------------------
DECIMAL_PREC = 60
NANEINF_CAP = Decimal("1e308")
NANEINF_FLOAT = 1e308


def is_naneinf_score(raw: float | int | Decimal | str | None) -> bool:
    """Return True if a raw hand score represents naneinf (`NaN`, `+inf`, or `>= 1e308`)."""
    if raw is None:
        return False
    if isinstance(raw, Decimal):
        return raw.is_nan() or (raw.is_infinite() and raw > 0) or raw >= NANEINF_CAP
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and (math.isnan(raw) or (math.isinf(raw) and raw > 0)):
            return True
        if isinstance(raw, float) and math.isinf(raw) and raw < 0:
            return False
        try:
            with localcontext() as ctx:
                ctx.prec = DECIMAL_PREC
                return Decimal(str(raw)) >= NANEINF_CAP
        except InvalidOperation:
            return True
    try:
        s = str(raw).strip().lower()
        if s in ("nan", "inf", "+inf", "infinity", "+infinity", "naneinf"):
            return True
        if s in ("-inf", "-infinity"):
            return False
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return Decimal(s) >= NANEINF_CAP
    except InvalidOperation:
        return False


def sanitize_hand_score_decimal(raw: float | int | Decimal | str | None) -> Decimal:
    """Convert any raw hand score into an overflow-safe `Decimal` in `[0, 1e308]`."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        if raw is None:
            return Decimal(0)
        if isinstance(raw, Decimal):
            if raw.is_nan() or (raw.is_infinite() and raw > 0):
                return NANEINF_CAP
            if raw.is_infinite() and raw < 0:
                return Decimal(0)
            if raw < 0:
                return Decimal(0)
            return NANEINF_CAP if raw >= NANEINF_CAP else raw
        if isinstance(raw, int):
            if raw <= 0:
                return Decimal(0)
            d = Decimal(raw)
            return NANEINF_CAP if d >= NANEINF_CAP else d
        if isinstance(raw, float):
            if math.isnan(raw) or (math.isinf(raw) and raw > 0):
                return NANEINF_CAP
            if math.isinf(raw) and raw < 0:
                return Decimal(0)
            if raw <= 0.0:
                return Decimal(0)
            if raw >= NANEINF_FLOAT:
                return NANEINF_CAP
            d = Decimal(str(raw))
            return NANEINF_CAP if d >= NANEINF_CAP else d
        s = str(raw).strip().lower()
        if not s:
            return Decimal(0)
        if s in ("nan", "inf", "+inf", "infinity", "+infinity", "naneinf"):
            return NANEINF_CAP
        if s in ("-inf", "-infinity"):
            return Decimal(0)
        try:
            d = Decimal(s)
        except InvalidOperation:
            return Decimal(0)
        if d.is_nan() or (d.is_infinite() and d > 0):
            return NANEINF_CAP
        if d <= 0:
            return Decimal(0)
        return NANEINF_CAP if d >= NANEINF_CAP else d


def sanitize_hand_score(raw: float | int | Decimal | str | None) -> float:
    """Convert any raw hand score into a sanitized finite float in `[0.0, 1e308]`."""
    return float(sanitize_hand_score_decimal(raw))


def format_score_compact(raw: float | int | Decimal | None, *, is_target: bool = False) -> str:
    """Human-readable compact formatter safe for Ante 39 `nan` and `naneinf`/`inf`."""
    if raw is None:
        return "0"
    if isinstance(raw, float) and math.isnan(raw):
        return "nan (Ante 39)" if is_target else "naneinf (1e308)"
    if isinstance(raw, Decimal) and raw.is_nan():
        return "nan (Ante 39)" if is_target else "naneinf (1e308)"
    if is_naneinf_score(raw):
        return "inf (Ante 39)" if is_target else "naneinf (1e308)"
    d = sanitize_hand_score_decimal(raw)
    if d == 0:
        return "0"
    if d < Decimal("10000000"):
        iv = int(d)
        if d == iv:
            return f"{iv:,}"
        return f"{float(d):,.1f}"
    return f"{d:.3e}".replace("e+", "e")


def format_decimal_exact(d: Decimal) -> str:
    """Format a sanitized Decimal score losslessly for JSONL serialization (`Decimal(s) == d`)."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        d = sanitize_hand_score_decimal(d)
        if d == 0:
            return "0"
        if d < Decimal("1e25") and d == int(d):
            return str(int(d))
        return str(d)


def get_jackdaw_version() -> str:
    try:
        return importlib.metadata.version("jackdaw")
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Strategy-free canonical SYSTEM_PROMPT
# ---------------------------------------------------------------------------
def build_system_prompt(
    back: str = "b_red",
    stake: int = 1,
    *,
    enable_macros: bool = True,
    auto_advance_cashout: bool = True,
) -> str:
    """Return the neutral, strategy-free system prompt for the chosen deck/stake."""
    d_name = deck_name(back)
    s_name = stake_name(stake)
    macro_joker = ', reorder_jokers {"order":[...]}' if enable_macros else ""
    macro_hand = ', reorder_hand {"order":[...]}' if enable_macros else ""
    round_eval_line = "" if auto_advance_cashout else '\n- round_eval: cash_out {}, sell_card {"area":"jokers"|"consumables","index":i}, swap_joker {"index":i,"direction":"left"|"right"}, use_consumable {"index":i,"targets":[...]}'

    return (
        f"You are playing Balatro ({d_name}, {s_name}, Endless Mode enabled).\n"
        "Your goal is to achieve the highest possible single-hand score in the run (up to naneinf = 1e308) while surviving blinds.\n"
        "Use only the visible game state provided. Choose the single best legal action.\n"
        "Respond with exactly one valid JSON tool call inside <tool_call>...</tool_call> tags:\n"
        "<tool_call>\n"
        '{"name": "<tool_name>", "arguments": { ... }}\n'
        "</tool_call>\n\n"
        "Tools (all indices are 0-based):\n"
        f'- blind_select: select_blind {{}}, skip_blind {{}}, reroll_boss {{}}, swap_joker {{"index":i,"direction":"left"|"right"}}{macro_joker}, sell_card {{"area":"jokers"|"consumables","index":i}}, use_consumable {{"index":i,"targets":[...]}}\n'
        f'- selecting_hand: play_hand {{"cards":[i,...]}}, discard {{"cards":[i,...]}}, swap_hand {{"index":i,"direction":"left"|"right"}}{macro_hand}, sort_hand {{"by":"rank"|"suit"}}, swap_joker {{"index":i,"direction":"left"|"right"}}{macro_joker}, use_consumable {{"index":i,"targets":[...]}}, sell_card {{"area":"jokers"|"consumables","index":i}}\n'
        f'- shop: buy_card {{"index":i}}, buy_and_use {{"index":i,"targets":[...]}}, open_booster {{"index":i}}, redeem_voucher {{"index":i}}, reroll {{}}, next_round {{}}, swap_joker {{"index":i,"direction":"left"|"right"}}{macro_joker}, use_consumable {{"index":i,"targets":[...]}}, sell_card {{"area":"jokers"|"consumables","index":i}}\n'
        f'- pack_opening: pick_pack {{"index":i,"targets":[...]}}, skip_pack {{}}, swap_hand {{"index":i,"direction":"left"|"right"}}{macro_hand}, swap_joker {{"index":i,"direction":"left"|"right"}}{macro_joker}, sell_card {{"area":"jokers"|"consumables","index":i}}, use_consumable {{"index":i,"targets":[...]}}{round_eval_line}\n\n'
        "Only output legal actions."
    )


SYSTEM_PROMPT = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)

VALID_PRIMITIVE_TOOLS: frozenset[str] = frozenset(
    {
        "select_blind",
        "skip_blind",
        "reroll_boss",
        "play_hand",
        "discard",
        "swap_hand",
        "sort_hand",
        "swap_joker",
        "use_consumable",
        "sell_card",
        "buy_card",
        "buy_and_use",
        "open_booster",
        "redeem_voucher",
        "reroll",
        "next_round",
        "pick_pack",
        "skip_pack",
        "cash_out",
    }
)

VALID_MACRO_TOOLS: frozenset[str] = frozenset({"reorder_jokers", "reorder_hand"})
REORDER_TOOL_NAMES: frozenset[str] = frozenset(
    {"swap_joker", "swap_hand", "sort_hand", "reorder_jokers", "reorder_hand"}
)


# ---------------------------------------------------------------------------
# Pure `player_view` formatting helpers (ZERO Game object access!)
# ---------------------------------------------------------------------------
def _fmt_edition(ed: Any) -> str:
    if not ed:
        return ""
    if isinstance(ed, str):
        return EDITION_NAMES.get(ed.lower(), ed)
    if isinstance(ed, Mapping):
        t = ed.get("type")
        if t:
            return EDITION_NAMES.get(str(t).lower(), str(t))
        for k in ("foil", "holo", "polychrome", "negative"):
            if ed.get(k):
                return EDITION_NAMES[k]
    return ""


def _fmt_stickers(stickers: Any) -> list[str]:
    if not isinstance(stickers, Mapping):
        return []
    out: list[str] = []
    if stickers.get("eternal"):
        out.append("Eternal")
    if stickers.get("perishable"):
        tally = stickers.get("perish_tally")
        out.append(f"Perish:{tally}" if tally is not None else "Perish")
    if stickers.get("rental"):
        out.append("Rental")
    if stickers.get("pinned"):
        out.append("Pinned")
    return out


def _fmt_playing_card(card: Mapping[str, Any], idx: int | None = None) -> str:
    prefix = f"[{idx}] " if idx is not None else ""
    if card.get("face_down"):
        forced = "(FORCED)" if card.get("forced") else ""
        return f"{prefix}??{forced}"

    key = str(card.get("key") or "c_base")
    tags: list[str] = []
    if key == "m_stone":
        # Vanilla Balatro Stone Cards have no visible rank or suit.
        base = "Stone"
    else:
        rank = RANK_SHORT.get(str(card.get("rank") or ""), str(card.get("rank") or "?"))
        suit = SUIT_SHORT.get(str(card.get("suit") or ""), str(card.get("suit") or "?"))
        base = f"{rank}{suit}"
        if key in ENHANCEMENT_NAMES:
            tags.append(ENHANCEMENT_NAMES[key])

    ed = _fmt_edition(card.get("edition"))
    if ed:
        tags.append(ed)
    seal = card.get("seal")
    if seal:
        tags.append(SEAL_NAMES.get(str(seal), f"{seal}Seal"))

    ab = card.get("ability")
    if isinstance(ab, Mapping):
        pb = ab.get("perma_bonus")
        if isinstance(pb, (int, float)) and pb > 0:
            tags.append(f"+{int(pb)}c")

    if card.get("debuff"):
        tags.append("DEBUFF")
    if card.get("forced"):
        tags.append("FORCED")

    if tags:
        return f"{prefix}{base}({','.join(tags)})"
    return f"{prefix}{base}"


def _fmt_joker_live_counter(
    key: str,
    ability: Mapping[str, Any] | None,
    current_round: Mapping[str, Any],
) -> list[str]:
    """Extract live player-visible accumulated counters & active round targets."""
    if not isinstance(ability, Mapping):
        return []
    notes: list[str] = []

    xm = ability.get("x_mult")
    caino_xm = ability.get("caino_xmult") if key == "j_caino" else None
    if isinstance(caino_xm, (int, float)) and not math.isnan(caino_xm) and caino_xm > 1.0 + 1e-9:
        xm = caino_xm
    if isinstance(xm, (int, float)) and not math.isnan(xm) and xm > 1.0 + 1e-9:
        # Don't duplicate static Xmult on non-scaling jokers unless meaningful
        if key not in ("j_joker",):
            xm_str = f"{xm:.2f}".rstrip("0").rstrip(".")
            notes.append(f"now:x{xm_str}M")

    # Accumulated +Mult on scaling / variable jokers
    mult_val = ability.get("mult")
    if (not isinstance(mult_val, (int, float)) or mult_val <= 0) and key == "j_popcorn":
        if isinstance(ability.get("extra"), (int, float)) and ability["extra"] > 0:
            mult_val = ability["extra"]
    if isinstance(mult_val, (int, float)) and mult_val > 0 and key in {
        "j_green_joker",
        "j_ride_the_bus",
        "j_red_card",
        "j_trousers",
        "j_flash",
        "j_ceremonial",
        "j_swashbuckler",
        "j_popcorn",
        "j_abstract",
        "j_bootstraps",
        "j_erosion",
        "j_fortune_teller",
        "j_supernova",
    }:
        notes.append(f"now:+{int(mult_val) if mult_val == int(mult_val) else mult_val}M")

    extra = ability.get("extra")
    if isinstance(extra, Mapping):
        if "chips" in extra and key in ("j_runner", "j_square", "j_wee", "j_castle", "j_ice_cream"):
            ch = extra.get("chips")
            if isinstance(ch, (int, float)) and ch > 0:
                notes.append(f"now:+{int(ch)}C")
        if key == "j_turtle_bean" and "h_size" in extra:
            notes.append(f"now:+{extra['h_size']} hand")
        if key == "j_rocket" and "dollars" in extra:
            notes.append(f"now:${extra['dollars']}/rd")
    elif isinstance(extra, (int, float)):
        if key == "j_selzer":
            notes.append(f"now:{int(extra)} hands left")
        elif key == "j_invisible":
            inv_r = ability.get("invis_rounds", 0)
            notes.append(f"now:{int(inv_r)}/{int(extra)} rds")

    if key == "j_yorick" and ability.get("yorick_discards") is not None:
        notes.append(f"{ability['yorick_discards']}d to +x1M")
    if key == "j_loyalty_card" and ability.get("loyalty_remaining") is not None:
        rem = ability["loyalty_remaining"]
        notes.append("ACTIVE" if rem == 0 else f"{rem} hands left")
    if key == "j_todo_list" and ability.get("to_do_poker_hand"):
        notes.append(f"hand:{ability['to_do_poker_hand']}")

    # Dynamic round targets (strictly for matching visible Joker!)
    if key == "j_idol":
        ic = current_round.get("idol_card")
        if isinstance(ic, Mapping) and ic.get("rank") and ic.get("suit"):
            r = RANK_SHORT.get(str(ic["rank"]), str(ic["rank"]))
            s = SUIT_SHORT.get(str(ic["suit"]), str(ic["suit"]))
            notes.append(f"target:{r}{s}")
    elif key == "j_mail":
        mc = current_round.get("mail_card")
        if isinstance(mc, Mapping) and mc.get("rank"):
            r = RANK_SHORT.get(str(mc["rank"]), str(mc["rank"]))
            notes.append(f"target:{r}")
    elif key == "j_ancient":
        ac = current_round.get("ancient_card")
        if isinstance(ac, Mapping) and ac.get("suit"):
            notes.append(f"target:{ac['suit']}")
    elif key == "j_castle":
        cc = current_round.get("castle_card")
        if isinstance(cc, Mapping) and cc.get("suit"):
            notes.append(f"target:{cc['suit']}")

    return notes


def _fmt_joker(joker: Mapping[str, Any], idx: int, current_round: Mapping[str, Any]) -> str:
    if joker.get("face_down"):
        return f"  [{idx}] ?? (face-down)"
    key = str(joker.get("key") or "")
    name = center_name(key)
    tags: list[str] = []
    ed = _fmt_edition(joker.get("edition"))
    if ed:
        tags.append(ed)
    tags.extend(_fmt_stickers(joker.get("stickers")))
    if joker.get("debuff"):
        tags.append("DEBUFF")
    live = _fmt_joker_live_counter(key, joker.get("ability"), current_round)
    tag_str = f" [{' '.join(tags)}]" if tags else ""
    live_str = f" ({', '.join(live)})" if live else ""
    tip = center_tooltip(key)
    sell = joker.get("sell_cost")
    sell_str = f" [sell:${sell}]" if sell is not None else ""
    tip_str = f" - {tip}" if tip else ""
    return f"  [{idx}] {name}{tag_str}{live_str}{tip_str}{sell_str}"


def _fmt_consumable(card: Mapping[str, Any], idx: int) -> str:
    if card.get("face_down"):
        return f"  [{idx}] ?? (face-down)"
    key = str(card.get("key") or "")
    name = center_name(key)
    ed = _fmt_edition(card.get("edition"))
    ed_str = f" [{ed}]" if ed else ""
    tip = center_tooltip(key)
    sell = card.get("sell_cost")
    sell_str = f" [sell:${sell}]" if sell is not None else ""
    tip_str = f" - {tip}" if tip else ""
    return f"  [{idx}] {name}{ed_str}{tip_str}{sell_str}"


def _fmt_shop_or_pack_card(card: Mapping[str, Any], idx: int, *, show_cost: bool) -> str:
    if card.get("face_down"):
        return f"  [{idx}] ?? (face-down)"
    cost = card.get("cost")
    cost_str = f" ${cost}" if (show_cost and cost is not None) else ""
    # Playing cards inside Standard Packs or Magic Trick shop
    if card.get("front") or card.get("rank") or card.get("suit"):
        pc = _fmt_playing_card(card, idx=None)
        return f"  [{idx}] {pc}{cost_str}"
    key = str(card.get("key") or "")
    name = center_name(key)
    tags: list[str] = []
    ed = _fmt_edition(card.get("edition"))
    if ed:
        tags.append(ed)
    tags.extend(_fmt_stickers(card.get("stickers")))
    tag_str = f" [{' '.join(tags)}]" if tags else ""
    tip = center_tooltip(key)
    tip_str = f" - {tip}" if tip else ""
    return f"  [{idx}] {name}{tag_str}{cost_str}{tip_str}"


def _render_deck_summary(deck: list[Mapping[str, Any]]) -> list[str]:
    """Order-blind remaining deck summary matching Balatro's native Deck View."""
    total = len(deck)
    rem_cards = [c for c in deck if c.get("remaining", True)]
    rem = len(rem_cards)

    suit_counts = Counter()
    rank_counts = Counter()
    enh_counts = Counter()
    ed_counts = Counter()
    seal_counts = Counter()
    cluster_counts: Counter[str] = Counter()

    for c in rem_cards:
        key = str(c.get("key") or "c_base")
        if key in ENHANCEMENT_NAMES:
            enh_name = ENHANCEMENT_NAMES[key]
            enh_counts[enh_name] += 1
        else:
            enh_name = ""

        if key == "m_stone":
            suit_counts["Stone"] += 1
            rank_short = "Stone"
        else:
            suit = SUIT_SHORT.get(str(c.get("suit") or ""), "?")
            suit_counts[suit] += 1
            if key == "m_wild":
                suit_counts["Wild"] += 1
            rank_short = RANK_SHORT.get(str(c.get("rank") or ""), "?")
            rank_counts[rank_short] += 1

        ed_name = _fmt_edition(c.get("edition"))
        if ed_name:
            ed_counts[ed_name] += 1

        seal_raw = c.get("seal")
        seal_name = SEAL_NAMES.get(str(seal_raw), f"{seal_raw}Seal") if seal_raw else ""
        if seal_name:
            seal_counts[seal_name] += 1

        if enh_name or ed_name or seal_name:
            parts = [p for p in (seal_name, ed_name, enh_name, rank_short) if p]
            cluster_counts[" ".join(parts)] += 1

    suit_parts = [f"{s}:{suit_counts[s]}" for s in ("S", "H", "C", "D")]
    if suit_counts["Wild"]:
        suit_parts.append(f"Wild:{suit_counts['Wild']}")
    if suit_counts["Stone"]:
        suit_parts.append(f"Stone:{suit_counts['Stone']}")

    rank_parts = [f"{r}:{rank_counts[r]}" for r in RANK_ORDER if rank_counts[r] > 0]

    lines = [
        f"DECK ({rem}/{total} left): {' '.join(suit_parts)} | Ranks: {' '.join(rank_parts)}"
    ]
    mod_segments: list[str] = []
    if enh_counts:
        mod_segments.append("Enh:" + ",".join(f"{k}:{v}" for k, v in enh_counts.most_common()))
    if ed_counts:
        mod_segments.append("Ed:" + ",".join(f"{k}:{v}" for k, v in ed_counts.most_common()))
    if seal_counts:
        mod_segments.append("Seals:" + ",".join(f"{k}:{v}" for k, v in seal_counts.most_common()))
    if cluster_counts:
        top_cl = ",".join(f"{k}:{v}" for k, v in cluster_counts.most_common(4))
        mod_segments.append(f"Special:[{top_cl}]")
    if rem < total:
        # Also expose full-deck enhancement totals (visible in vanilla Balatro Deck View)
        # so scaling Jokers (Driver's License, Steel/Stone Joker, Cloud 9) are fully observable.
        full_enh = Counter()
        for c in deck:
            ck = str(c.get("key") or "c_base")
            if ck in ENHANCEMENT_NAMES:
                full_enh[ENHANCEMENT_NAMES[ck]] += 1
        if full_enh and full_enh != enh_counts:
            mod_segments.append("FullDeckEnh:" + ",".join(f"{k}:{v}" for k, v in full_enh.most_common()))
    if mod_segments:
        lines.append("DECK MODS: " + " | ".join(mod_segments))
    return lines


def _format_legal_tools(
    legal_actions: list[Any],
    *,
    phase: str,
    hand_len: int,
    joker_len: int,
    enable_macros: bool,
) -> str:
    """Format concise clickable tool affordances derived strictly from `legal_actions`."""
    parts: list[str] = []
    has_play = any(isinstance(a, act.PlayHand) for a in legal_actions)
    has_discard = any(isinstance(a, act.Discard) for a in legal_actions)
    has_select = any(isinstance(a, act.SelectBlind) for a in legal_actions)
    has_skip_blind = any(isinstance(a, act.SkipBlind) for a in legal_actions)
    has_reroll_boss = any(isinstance(a, act.RerollBoss) for a in legal_actions)
    has_reroll = any(isinstance(a, act.Reroll) for a in legal_actions)
    has_next = any(isinstance(a, act.NextRound) for a in legal_actions)
    has_skip_pack = any(isinstance(a, act.SkipPack) for a in legal_actions)
    has_cash_out = any(isinstance(a, act.CashOut) for a in legal_actions)

    if has_select:
        parts.append("select_blind{}")
    if has_skip_blind:
        parts.append("skip_blind{}")
    if has_reroll_boss:
        parts.append("reroll_boss{}")
    if has_cash_out:
        parts.append("cash_out{}")

    if has_play:
        parts.append(f"play_hand(cards 0..{max(0, hand_len - 1)})")
    if has_discard:
        parts.append(f"discard(cards 0..{max(0, hand_len - 1)})")

    buy_idxs = sorted({a.shop_index for a in legal_actions if isinstance(a, act.BuyCard)})
    if buy_idxs:
        parts.append(f"buy_card{buy_idxs}")
    bau_idxs = sorted({a.shop_index for a in legal_actions if isinstance(a, act.BuyAndUse)})
    if bau_idxs:
        parts.append(f"buy_and_use{bau_idxs}")
    bst_idxs = sorted({a.card_index for a in legal_actions if isinstance(a, act.OpenBooster)})
    if bst_idxs:
        parts.append(f"open_booster{bst_idxs}")
    vch_idxs = sorted({a.card_index for a in legal_actions if isinstance(a, act.RedeemVoucher)})
    if vch_idxs:
        parts.append(f"redeem_voucher{vch_idxs}")
    if has_reroll:
        parts.append("reroll{}")
    if has_next:
        parts.append("next_round{}")

    pick_idxs = sorted({a.card_index for a in legal_actions if isinstance(a, act.PickPackCard)})
    if pick_idxs:
        parts.append(f"pick_pack{pick_idxs}")
    if has_skip_pack:
        parts.append("skip_pack{}")

    cons_idxs = sorted({a.card_index for a in legal_actions if isinstance(a, act.UseConsumable)})
    if cons_idxs:
        parts.append(f"use_consumable{cons_idxs}")

    sell_j = sorted({a.card_index for a in legal_actions if isinstance(a, act.SellCard) and a.area == "jokers"})
    sell_c = sorted({a.card_index for a in legal_actions if isinstance(a, act.SellCard) and a.area == "consumables"})
    if sell_j:
        parts.append(f"sell_card(jokers:{sell_j})")
    if sell_c:
        parts.append(f"sell_card(consumables:{sell_c})")

    can_swap_hand = any(isinstance(a, (act.SwapHandLeft, act.SwapHandRight)) for a in legal_actions)
    if can_swap_hand:
        parts.append("swap_hand")
        if enable_macros and hand_len >= 2:
            parts.append("reorder_hand")
    if any(isinstance(a, act.SortHand) for a in legal_actions):
        parts.append("sort_hand(rank|suit)")

    can_swap_joker = any(isinstance(a, (act.SwapJokersLeft, act.SwapJokersRight)) for a in legal_actions)
    if can_swap_joker:
        parts.append("swap_joker")
        if enable_macros and joker_len >= 2:
            parts.append("reorder_jokers")

    return ", ".join(parts) if parts else "none"


def render_player_view(
    pv: Mapping[str, Any],
    legal_actions: list[Any],
    *,
    best_hand_score: Decimal = Decimal(0),
    enable_macros: bool = True,
    error_feedback: str | None = None,
) -> str:
    """Render a 100% pure human-equivalent state prompt strictly from `player_view`.

    NEVER accepts a `Game` object. Every rendered field is drawn solely from `pv`,
    `legal_actions`, observed `best_hand_score`, and static neutral tooltip tables.
    Includes a compact <40-token bottom HUD recap immediately before `LEGAL TOOLS`
    to counter GatedDeltaNet prompt forgetting without adding any hidden info.
    """
    phase = str(pv.get("phase") or "unknown")
    run_info = pv.get("run") or {}
    game_info = pv.get("game") or {}
    cur_round = pv.get("current_round") or {}
    active_blind = pv.get("blind")
    blinds = pv.get("blinds") or {}
    jokers = pv.get("jokers") or []
    consumables = pv.get("consumables") or []
    hand = pv.get("hand") or []
    deck = pv.get("deck") or []
    hands_info = pv.get("hands") or {}
    vouchers = pv.get("vouchers") or []
    tags = pv.get("tags") or []
    shop = pv.get("shop")
    pack = pv.get("pack")
    last_score = pv.get("last_score")

    d_name = deck_name(run_info.get("back"))
    s_name = stake_name(int(run_info.get("stake", 1)))
    ante = int(game_info.get("ante", 1))
    rnd = int(game_info.get("round", 0))
    dollars = int(game_info.get("dollars", 0))
    interest_cap = int(game_info.get("interest_cap", 25))
    bankrupt_at = int(game_info.get("bankrupt_at", 0))
    hand_size = int(game_info.get("hand_size", 8))
    joker_slots = int(game_info.get("joker_slots", 5))
    cons_slots = int(game_info.get("consumable_slots", 2))
    probs = int(game_info.get("probabilities_normal", 1))
    hands_left = int(cur_round.get("hands_left", 0))
    discards_left = int(cur_round.get("discards_left", 0))
    reroll_cost = int(cur_round.get("reroll_cost", 5))
    free_rerolls = int(cur_round.get("free_rerolls", 0))
    round_chips = game_info.get("chips", 0)

    lines: list[str] = []
    lines.append(f"BALATRO | {d_name} | {s_name} | Ante {ante} R{rnd} | PHASE: {phase}")

    # Economy & Round HUD line
    money_str = f"${dollars} (cap:${interest_cap}"
    if bankrupt_at < 0:
        money_str += f", debt:-${abs(bankrupt_at)}"
    money_str += ")"

    target_raw = active_blind.get("chips") if isinstance(active_blind, Mapping) else None
    target_str = format_score_compact(target_raw, is_target=True) if target_raw is not None else "-"
    chips_str = format_score_compact(round_chips)
    best_str = format_score_compact(best_hand_score)

    hud_parts = [
        f"Money: {money_str}",
        f"Hands: {hands_left} Discards: {discards_left} HandSize: {hand_size}",
    ]
    if target_raw is not None:
        hud_parts.append(f"Score: {chips_str}/{target_str}")
    hud_parts.append(f"BestHand: {best_str}")
    if probs > 1:
        hud_parts.append(f"Odds: {probs}x")
    if phase == "shop":
        rr = f"${reroll_cost}" + (f"(free:{free_rerolls})" if free_rerolls > 0 else "")
        hud_parts.append(f"Reroll: {rr}")
    lines.append(" | ".join(hud_parts))

    # Blinds / Active Boss / Upcoming Boss
    boss_info = blinds.get("Boss") if isinstance(blinds, Mapping) else None
    boss_key = str(boss_info.get("key") or "") if isinstance(boss_info, Mapping) else ""
    boss_nm = blind_name(boss_key) if boss_key else "None"
    boss_rl = blind_rule(boss_key) if boss_key else ""
    boss_tgt = format_score_compact(boss_info.get("chips"), is_target=True) if isinstance(boss_info, Mapping) else "-"

    if phase == "blind_select":
        lines.append("BLINDS:")
        for slot in ("Small", "Big", "Boss"):
            bi = blinds.get(slot)
            if not isinstance(bi, Mapping):
                continue
            bkey = str(bi.get("key") or "")
            st = str(bi.get("state") or "")
            tgt = format_score_compact(bi.get("chips"), is_target=True)
            bname = blind_name(bkey)
            extra_info = ""
            if slot == "Boss":
                rl = blind_rule(bkey)
                if rl:
                    extra_info = f": {rl}"
            else:
                tk = bi.get("tag")
                if tk:
                    t_nm = tag_name(str(tk))
                    t_tip = tag_tooltip(str(tk), bi.get("orbital_hand"))
                    extra_info = f" | SkipTag: {t_nm} ({t_tip})"
            marker = "*" if st == "Select" else " "
            lines.append(f" {marker}{slot} [{st}]: {bname} ({tgt}){extra_info}")
    elif phase == "selecting_hand" and isinstance(active_blind, Mapping):
        akey = str(active_blind.get("key") or "")
        aname = str(active_blind.get("name") or blind_name(akey))
        arl = blind_rule(akey)
        b_extra: list[str] = []
        if arl:
            b_extra.append(arl)
        if active_blind.get("disabled"):
            b_extra.append("DISABLED")
        eye_hands = active_blind.get("eye_hands") or []
        if eye_hands:
            b_extra.append(f"Eye played:{','.join(str(x) for x in eye_hands)}")
        mouth_hand = active_blind.get("mouth_hand")
        if mouth_hand:
            b_extra.append(f"Mouth locked:{mouth_hand}")
        suffix = f": {' | '.join(b_extra)}" if b_extra else ""
        lines.append(f"ACTIVE BLIND: {aname} ({target_str}){suffix}")
    elif phase in ("shop", "pack_opening"):
        rule_part = f": {boss_rl}" if boss_rl else ""
        lines.append(f"UPCOMING BOSS: {boss_nm} ({boss_tgt}){rule_part}")
    elif phase == "round_eval":
        co = int(cur_round.get("cash_out", 0))
        lines.append(f"ROUND COMPLETE: Cash Out +${co}")

    # Pending Skip Tags & Owned Vouchers
    if tags:
        tag_strs = [f"{tag_name(str(tk))} ({tag_tooltip(str(tk))})" for tk in tags]
        lines.append(f"TAGS: {', '.join(tag_strs)}")
    if vouchers:
        v_strs = [f"{center_name(str(vk))} ({center_tooltip(str(vk))})" for vk in vouchers]
        lines.append(f"VOUCHERS ({len(vouchers)}): {', '.join(v_strs)}")

    # Order-blind Remaining Deck Summary (placed above JOKERS/SHOP/HAND for GDN slot recency!)
    if deck:
        lines.extend(_render_deck_summary(deck))

    # Hand Levels (never drop any lv > 1 hand; show played_this_round for Card Sharp)
    leveled_hands: list[tuple[int, int, str, Mapping[str, Any]]] = []
    played_lv1_hands: list[tuple[int, int, str, Mapping[str, Any]]] = []
    for hname, hinfo in hands_info.items():
        if not isinstance(hinfo, Mapping):
            continue
        lv = int(hinfo.get("level", 1))
        pl = int(hinfo.get("played", 0))
        if lv > 1:
            leveled_hands.append((lv, pl, str(hname), hinfo))
        elif pl > 0:
            played_lv1_hands.append((lv, pl, str(hname), hinfo))
    leveled_hands.sort(key=lambda x: (-x[0], -x[1], x[2]))
    played_lv1_hands.sort(key=lambda x: (-x[1], x[2]))
    interesting_hands = leveled_hands + played_lv1_hands[: max(0, 8 - len(leveled_hands))]
    if interesting_hands:
        hl_items: list[str] = []
        for lv, pl, hn, hi in interesting_hands:
            ptr = int(hi.get("played_this_round", 0) or 0)
            r_tag = f",r:{ptr}" if ptr > 0 else ""
            hl_items.append(f"{hn} Lv{lv}({int(hi.get('chips', 0))}x{int(hi.get('mult', 0))},p:{pl}{r_tag})")
        mp = game_info.get("most_played_hand")
        mp_str = f" | MostPlayed:{mp}" if mp else ""
        lines.append(f"HAND LEVELS: {', '.join(hl_items)}{mp_str}")

    # Last Play score breakdown
    if isinstance(last_score, Mapping):
        l_ht = last_score.get("hand_type", "?")
        l_ch = format_score_compact(last_score.get("chips", 0))
        l_mu = format_score_compact(last_score.get("mult", 0))
        l_tot = format_score_compact(last_score.get("total", 0))
        l_dol = int(last_score.get("dollars", 0) or 0)
        dol_str = f" +${l_dol}" if l_dol else ""
        deb_str = " DEBUFFED" if last_score.get("debuffed") else ""
        lines.append(f"LAST PLAY: {l_ht} ({l_ch} x {l_mu} = {l_tot}){dol_str}{deb_str}")

    # Consumables
    last_tp = game_info.get("last_tarot_planet")
    last_tp_str = f" | LastTarot/Planet: {center_name(str(last_tp))}" if last_tp else ""
    lines.append(
        f"CONSUMABLES ({len(consumables)}/{cons_slots}){last_tp_str}:"
        + (" none" if not consumables else "")
    )
    for i, c in enumerate(consumables):
        lines.append(_fmt_consumable(c, i))

    # Shop Vouchers & Boosters (placed above JOKERS & SHOP CARDS for Rung 3/4 recency)
    if phase == "shop" and isinstance(shop, Mapping):
        s_vouchers = shop.get("vouchers") or []
        s_boosters = shop.get("boosters") or []
        if s_vouchers:
            lines.append("SHOP VOUCHERS:")
            for i, v in enumerate(s_vouchers):
                lines.append(_fmt_shop_or_pack_card(v, i, show_cost=True))
        if s_boosters:
            lines.append("SHOP BOOSTERS:")
            for i, b in enumerate(s_boosters):
                lines.append(_fmt_shop_or_pack_card(b, i, show_cost=True))

    # Jokers placed directly above SHOP CARDS / PACK / HAND for GDN slot-recency preservation
    lines.append(f"JOKERS ({len(jokers)}/{joker_slots}):" + (" none" if not jokers else ""))
    for i, j in enumerate(jokers):
        lines.append(_fmt_joker(j, i, cur_round))

    # Shop Cards (directly above HUD in shop!)
    if phase == "shop" and isinstance(shop, Mapping):
        s_jokers = shop.get("jokers") or []
        lines.append("SHOP CARDS:" + (" none" if not s_jokers else ""))
        for i, c in enumerate(s_jokers):
            lines.append(_fmt_shop_or_pack_card(c, i, show_cost=True))

    # Booster Pack contents (directly above HAND/HUD in pack_opening!)
    if phase == "pack_opening" and isinstance(pack, Mapping):
        p_kind = pack.get("kind") or "Booster"
        picks_left = pack.get("choices_remaining", 1)
        p_cards = pack.get("cards") or []
        lines.append(f"PACK ({p_kind}, picks_left={picks_left}):")
        for i, c in enumerate(p_cards):
            lines.append(_fmt_shop_or_pack_card(c, i, show_cost=False))

    # Hand cards placed directly above HUD/LEGAL TOOLS for GDN slot-recency preservation
    if hand:
        hand_tokens = [_fmt_playing_card(c, i) for i, c in enumerate(hand)]
        lines.append(f"HAND ({len(hand)}): " + " | ".join(hand_tokens))

    # GDN Prompt-Forgetting Countermeasure: compact <40-token bottom HUD recap
    # Strictly preserves face_down redaction (Amber Acorn jokers render as "??")!
    joker_recap_names: list[str] = []
    for j in jokers[:6]:
        if j.get("face_down"):
            joker_recap_names.append("??")
        else:
            joker_recap_names.append(center_name(str(j.get("key") or "")))
    if len(jokers) > 6:
        joker_recap_names.append(f"+{len(jokers) - 6}")
    jokers_recap = ",".join(joker_recap_names) if joker_recap_names else "none"
    score_recap = f"{chips_str}/{target_str}" if target_raw is not None else "-"
    lines.append(
        f"HUD: {phase} | A{ante} | ${dollars} | H:{hands_left} D:{discards_left} | "
        f"{score_recap} | Boss:{boss_nm} | Jokers:{jokers_recap}"
    )

    # Legal tools affordances
    tools_str = _format_legal_tools(
        legal_actions,
        phase=phase,
        hand_len=len(hand),
        joker_len=len(jokers),
        enable_macros=enable_macros,
    )
    lines.append(f"LEGAL TOOLS: {tools_str}")

    if error_feedback:
        lines.append(error_feedback)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool-call parser & 1-to-1 macro compiler
# ---------------------------------------------------------------------------
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def strip_thinking_segments(
    raw_text: str,
    *,
    expect_thinking: bool = False,
) -> tuple[str, bool]:
    """Strip Qwen3.5 `<think>...</think>` segments and detect unclosed thinking (Audit L2).

    Handles both:
      - Full explicit `<think>...</think>` blocks inside `raw_text`, AND
      - Implicit leading `...</think>` continuations produced by Qwen3.5's chat template
        when `enable_thinking=True` appends `<|im_start|>assistant\\n<think>\\n` to the prompt.

    Returns `(outside_thinking_text, truncated_in_think)`.
    Any text inside an unclosed thinking region (including draft `<tool_call>` blocks)
    is stripped and NEVER returned in `outside_thinking_text`.
    """
    text = str(raw_text)
    first_open = text.find("<think>")
    first_close = text.find("</think>")

    if expect_thinking:
        if not text.lstrip().startswith("<think>"):
            text = "<think>\n" + text
    elif first_close != -1 and (first_open == -1 or first_close < first_open):
        text = "<think>\n" + text

    cleaned = _THINK_BLOCK_RE.sub("", text)
    unclosed_idx = cleaned.find("<think>")
    if unclosed_idx != -1:
        return cleaned[:unclosed_idx], True
    return cleaned, False


@dataclass
class ParseResult:
    format_ok: bool
    tool_exists: bool
    legal_ok: bool
    tool_name: str | None
    arguments: dict[str, Any] | None
    vanilla_actions: list[Any]
    error_type: str | None
    error_msg: str | None
    truncated_in_think: bool = False


def _to_int_list(val: Any) -> list[int] | None:
    if val is None:
        return None
    if not isinstance(val, list):
        return None
    out: list[int] = []
    for x in val:
        if isinstance(x, bool) or not isinstance(x, int):
            return None
        out.append(x)
    return out


def _compile_permutation_swaps(order: list[int], n: int, swap_left_cls: type[Any]) -> list[Any] | None:
    """Compile a valid target permutation `order` of `0..n-1` into exact Swap*Left primitives.

    `order[k]` is the current 0-based index of the item desired at new slot `k`.
    Returns None if `order` is not a valid non-identity permutation of `0..n-1`.
    """
    if n < 2 or len(order) != n:
        return None
    if sorted(order) != list(range(n)):
        return None
    if order == list(range(n)):
        return None  # Reject identity no-op to prevent stalls
    cur = list(range(n))
    swaps: list[Any] = []
    for target_slot, desired_orig_idx in enumerate(order):
        pos = cur.index(desired_orig_idx)
        while pos > target_slot:
            swaps.append(swap_left_cls(idx=pos))
            cur[pos - 1], cur[pos] = cur[pos], cur[pos - 1]
            pos -= 1
    assert cur == order
    return swaps


def parse_tool_call(
    raw_text: str,
    pv: Mapping[str, Any],
    legal_actions: list[Any],
    *,
    enable_macros: bool = True,
    expect_thinking: bool = False,
) -> ParseResult:
    """Parse raw LLM completion into a list of primitive vanilla Jackdaw actions.

    Does NOT touch the `Game` object directly (uses only `pv` and `legal_actions`).
    Engine-level rule validation (e.g. Boss constraints like Psychic/Eye/Mouth/Bell,
    target counts for Tarot/Spectral) is performed atomically by `game.step(...)`.
    """
    cleaned, truncated_in_think = strip_thinking_segments(
        raw_text,
        expect_thinking=expect_thinking,
    )
    matches = _TOOL_CALL_RE.findall(cleaned)
    if not matches:
        err_type = "truncated_in_think" if truncated_in_think else "no_tool_call"
        err_msg = (
            "Output truncated inside <think> block before </think>"
            if truncated_in_think
            else "Missing <tool_call>...</tool_call> block"
        )
        return ParseResult(
            format_ok=False,
            tool_exists=False,
            legal_ok=False,
            tool_name=None,
            arguments=None,
            vanilla_actions=[],
            error_type=err_type,
            error_msg=err_msg,
            truncated_in_think=truncated_in_think,
        )

    raw_json = matches[-1].strip()
    try:
        obj = json.loads(raw_json)
    except Exception as exc:
        return ParseResult(
            format_ok=False,
            tool_exists=False,
            legal_ok=False,
            tool_name=None,
            arguments=None,
            vanilla_actions=[],
            error_type="bad_json",
            error_msg=f"Malformed JSON inside <tool_call>: {exc}",
            truncated_in_think=truncated_in_think,
        )

    if not isinstance(obj, dict) or "name" not in obj:
        return ParseResult(
            format_ok=False,
            tool_exists=False,
            legal_ok=False,
            tool_name=None,
            arguments=None,
            vanilla_actions=[],
            error_type="bad_schema",
            error_msg='JSON must be an object with "name" and "arguments"',
            truncated_in_think=truncated_in_think,
        )

    name = str(obj.get("name") or "").strip()
    args = obj.get("arguments", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return ParseResult(
            format_ok=True,
            tool_exists=(name in VALID_PRIMITIVE_TOOLS) or (enable_macros and name in VALID_MACRO_TOOLS),
            legal_ok=False,
            tool_name=name,
            arguments=None,
            vanilla_actions=[],
            error_type="bad_args",
            error_msg='"arguments" must be a JSON object',
            truncated_in_think=truncated_in_think,
        )

    allowed_tools = VALID_PRIMITIVE_TOOLS | (VALID_MACRO_TOOLS if enable_macros else frozenset())
    if name not in allowed_tools:
        return ParseResult(
            format_ok=True,
            tool_exists=False,
            legal_ok=False,
            tool_name=name,
            arguments=args,
            vanilla_actions=[],
            error_type="unknown_tool",
            error_msg=f"Unknown tool: {name}",
            truncated_in_think=truncated_in_think,
        )

    actions, err_type, err_msg = _build_vanilla_actions(name, args, pv, legal_actions)
    return ParseResult(
        format_ok=True,
        tool_exists=True,
        legal_ok=actions is not None,
        tool_name=name,
        arguments=args,
        vanilla_actions=actions or [],
        error_type=err_type,
        error_msg=err_msg,
        truncated_in_think=truncated_in_think,
    )


def _build_vanilla_actions(
    name: str,
    args: dict[str, Any],
    pv: Mapping[str, Any],
    legal: list[Any],
) -> tuple[list[Any] | None, str | None, str | None]:
    hand_len = len(pv.get("hand") or [])
    joker_len = len(pv.get("jokers") or [])

    if name == "select_blind":
        a = act.SelectBlind()
        return ([a], None, None) if a in legal else (None, "illegal_action", "select_blind not legal now")

    if name == "skip_blind":
        a = act.SkipBlind()
        return ([a], None, None) if a in legal else (None, "illegal_action", "skip_blind not legal now")

    if name == "reroll_boss":
        a = act.RerollBoss()
        return ([a], None, None) if a in legal else (None, "illegal_action", "reroll_boss not legal now")

    if name == "cash_out":
        a = act.CashOut()
        return ([a], None, None) if a in legal else (None, "illegal_action", "cash_out not legal now")

    if name == "reroll":
        a = act.Reroll()
        return ([a], None, None) if a in legal else (None, "illegal_action", "reroll not legal now")

    if name == "next_round":
        a = act.NextRound()
        return ([a], None, None) if a in legal else (None, "illegal_action", "next_round not legal now")

    if name == "skip_pack":
        a = act.SkipPack()
        return ([a], None, None) if a in legal else (None, "illegal_action", "skip_pack not legal now")

    if name in ("play_hand", "discard"):
        cards = _to_int_list(args.get("cards"))
        if cards is None or not (1 <= len(cards) <= 5):
            return None, "bad_args", f"{name} requires 'cards' list of 1..5 ints"
        if len(set(cards)) != len(cards) or any(c < 0 or c >= hand_len for c in cards):
            return None, "bad_args", f"{name} card indices out of range 0..{hand_len - 1} or duplicated"
        if name == "play_hand":
            if not any(isinstance(x, act.PlayHand) for x in legal):
                return None, "illegal_action", "play_hand not legal in current phase"
            return [act.PlayHand(card_indices=tuple(cards))], None, None
        else:
            if not any(isinstance(x, act.Discard) for x in legal):
                return None, "illegal_action", "discard not legal now (check discards left / phase)"
            return [act.Discard(card_indices=tuple(cards))], None, None

    if name == "swap_hand":
        idx = args.get("index")
        direction = args.get("direction")
        if isinstance(idx, bool) or not isinstance(idx, int) or direction not in ("left", "right"):
            return None, "bad_args", "swap_hand requires int 'index' and direction ('left'|'right')"
        a = act.SwapHandLeft(idx=idx) if direction == "left" else act.SwapHandRight(idx=idx)
        return ([a], None, None) if a in legal else (None, "illegal_action", f"swap_hand({idx},{direction}) not legal")

    if name == "sort_hand":
        mode = args.get("by", args.get("mode"))
        if mode not in ("rank", "suit"):
            return None, "bad_args", "sort_hand requires by='rank'|'suit'"
        a = act.SortHand(mode=mode)
        return ([a], None, None) if a in legal else (None, "illegal_action", f"sort_hand({mode}) not legal")

    if name == "swap_joker":
        idx = args.get("index")
        direction = args.get("direction")
        if isinstance(idx, bool) or not isinstance(idx, int) or direction not in ("left", "right"):
            return None, "bad_args", "swap_joker requires int 'index' and direction ('left'|'right')"
        a = act.SwapJokersLeft(idx=idx) if direction == "left" else act.SwapJokersRight(idx=idx)
        return ([a], None, None) if a in legal else (None, "illegal_action", f"swap_joker({idx},{direction}) not legal")

    if name == "reorder_jokers":
        if not any(isinstance(x, (act.SwapJokersLeft, act.SwapJokersRight)) for x in legal):
            return None, "illegal_action", "reorder_jokers not legal now"
        order = _to_int_list(args.get("order"))
        if order is None:
            return None, "bad_args", "reorder_jokers requires 'order' list of ints"
        swaps = _compile_permutation_swaps(order, joker_len, act.SwapJokersLeft)
        if swaps is None:
            return None, "bad_args", f"reorder_jokers 'order' must be a non-identity permutation of 0..{joker_len - 1}"
        # Pre-validate against pinned/locked jokers so invalid reorders fail atomically (zero partial mutation)
        jokers_pv = pv.get("jokers") or []
        pinned_slots = {
            i for i, j in enumerate(jokers_pv) if bool((j.get("stickers") or {}).get("pinned"))
        }
        for p_idx in pinned_slots:
            if order[p_idx] != p_idx:
                return None, "illegal_action", f"reorder_jokers cannot move pinned joker at slot {p_idx}"
        legal_swap_left = {x for x in legal if isinstance(x, act.SwapJokersLeft)}
        if not all(sw in legal_swap_left for sw in swaps):
            return None, "illegal_action", "reorder_jokers cannot move or swap across a pinned/locked joker"
        return swaps, None, None

    if name == "reorder_hand":
        if not any(isinstance(x, (act.SwapHandLeft, act.SwapHandRight)) for x in legal):
            return None, "illegal_action", "reorder_hand not legal now"
        order = _to_int_list(args.get("order"))
        if order is None:
            return None, "bad_args", "reorder_hand requires 'order' list of ints"
        swaps = _compile_permutation_swaps(order, hand_len, act.SwapHandLeft)
        if swaps is None:
            return None, "bad_args", f"reorder_hand 'order' must be a non-identity permutation of 0..{hand_len - 1}"
        return swaps, None, None

    if name == "buy_card":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "buy_card requires int 'index'"
        a = act.BuyCard(shop_index=idx)
        return ([a], None, None) if a in legal else (None, "illegal_action", f"buy_card({idx}) not legal")

    if name == "buy_and_use":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "buy_and_use requires int 'index'"
        raw_t = args.get("targets")
        targets: tuple[int, ...] | None = None
        if raw_t is not None:
            t_list = _to_int_list(raw_t)
            if t_list is None:
                return None, "bad_args", "buy_and_use 'targets' must be a list of ints"
            if len(set(t_list)) != len(t_list) or any(c < 0 or c >= hand_len for c in t_list):
                return None, "bad_args", f"buy_and_use targets out of range 0..{max(0, hand_len - 1)} or duplicated"
            targets = tuple(t_list) if t_list else None
        if not any(isinstance(x, act.BuyAndUse) and x.shop_index == idx for x in legal):
            return None, "illegal_action", f"buy_and_use({idx}) not legal"
        return [act.BuyAndUse(shop_index=idx, target_indices=targets)], None, None

    if name == "open_booster":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "open_booster requires int 'index'"
        a = act.OpenBooster(card_index=idx)
        return ([a], None, None) if a in legal else (None, "illegal_action", f"open_booster({idx}) not legal")

    if name == "redeem_voucher":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "redeem_voucher requires int 'index'"
        a = act.RedeemVoucher(card_index=idx)
        return ([a], None, None) if a in legal else (None, "illegal_action", f"redeem_voucher({idx}) not legal")

    if name == "pick_pack":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "pick_pack requires int 'index'"
        raw_t = args.get("targets")
        targets = None
        if raw_t is not None:
            t_list = _to_int_list(raw_t)
            if t_list is None:
                return None, "bad_args", "pick_pack 'targets' must be a list of ints"
            if len(set(t_list)) != len(t_list) or any(c < 0 or c >= hand_len for c in t_list):
                return None, "bad_args", f"pick_pack targets out of range 0..{max(0, hand_len - 1)} or duplicated"
            targets = tuple(t_list) if t_list else None
        if not any(isinstance(x, act.PickPackCard) and x.card_index == idx for x in legal):
            return None, "illegal_action", f"pick_pack({idx}) not legal"
        return [act.PickPackCard(card_index=idx, target_indices=targets)], None, None

    if name == "use_consumable":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "use_consumable requires int 'index'"
        raw_t = args.get("targets")
        targets = None
        if raw_t is not None:
            t_list = _to_int_list(raw_t)
            if t_list is None:
                return None, "bad_args", "use_consumable 'targets' must be a list of ints"
            if len(set(t_list)) != len(t_list) or any(c < 0 or c >= hand_len for c in t_list):
                return None, "bad_args", f"use_consumable targets out of range 0..{max(0, hand_len - 1)} or duplicated"
            targets = tuple(t_list) if t_list else None
        if not any(isinstance(x, act.UseConsumable) and x.card_index == idx for x in legal):
            return None, "illegal_action", f"use_consumable({idx}) not legal"
        return [act.UseConsumable(card_index=idx, target_indices=targets)], None, None

    if name == "sell_card":
        area = args.get("area")
        idx = args.get("index")
        if area not in ("jokers", "consumables") or isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "sell_card requires area ('jokers'|'consumables') and int 'index'"
        a = act.SellCard(area=area, card_index=idx)
        return ([a], None, None) if a in legal else (None, "illegal_action", f"sell_card({area},{idx}) not legal")

    return None, "unknown_tool", f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# Canonical Human-Equivalent Endless Balatro Environment
# ---------------------------------------------------------------------------
@dataclass
class StepOutcome:
    observation: str
    done: bool
    legal_ok: bool
    parse_result: ParseResult
    vanilla_actions_encoded: list[Any]
    hand_score: Decimal | None
    best_hand_score: Decimal
    termination_reason: str | None
    state_hash_before: str
    state_hash_after: str
    record: dict[str, Any]


@dataclass
class EpisodeSummary:
    seed: str
    deck: str
    stake: int
    termination_reason: str
    won_ante8: bool
    final_ante: int
    blinds_beaten: int
    best_hand_decimal: Decimal
    best_hand_graded: float
    best_hand_str: str
    naneinf_achieved: bool
    best_hand_turn_idx: int | None
    total_model_turns: int
    legal_turns: int
    invalid_turns: int
    clean_episode: bool
    final_state_hash: str
    wall_sec: float
    error_breakdown: dict[str, int] = field(default_factory=dict)


class HumanBalatroEnv:
    """100% Human-Equivalent Endless Balatro environment wrapping `jackdaw` v1.3.0.

    Strictly uses `game.player_view(episode_key)` with a private 64-bit random
    `episode_key`, `Legality.VANILLA`, `retry_then_forfeit` invalid-action
    handling, and full JSONL transcript logging for exact `Game.new` replay.
    """

    def __init__(
        self,
        *,
        back: str = "b_red",
        stake: int = 1,
        endless: bool = True,
        max_turns: int = 2500,
        max_actions_per_shop: int = 250,
        max_consecutive_reorders: int = 20,
        invalid_action_mode: str = "retry_then_forfeit",
        max_consecutive_errors: int = 3,
        max_total_errors: int = 20,
        auto_advance_cashout: bool = True,
        strict_sole_cashout: bool = False,
        enable_macros: bool = True,
        enable_thinking: bool = False,
    ) -> None:
        if invalid_action_mode not in ("retry_then_forfeit", "terminate"):
            raise ValueError(
                f"invalid_action_mode must be 'retry_then_forfeit' or 'terminate' (got {invalid_action_mode!r}); "
                "fallback auto-play is strictly banned."
            )
        if not (1 <= int(stake) <= 8):
            raise ValueError(f"stake must be in 1..8 (got {stake})")

        self.back = back
        self.stake = int(stake)
        self.endless = bool(endless)
        self.max_turns = int(max_turns)
        self.max_actions_per_shop = int(max_actions_per_shop)
        self.max_consecutive_reorders = int(max_consecutive_reorders)
        self.invalid_action_mode = invalid_action_mode
        self.max_consecutive_errors = int(max_consecutive_errors)
        self.max_total_errors = int(max_total_errors)
        self.auto_advance_cashout = bool(auto_advance_cashout)
        self.strict_sole_cashout = bool(strict_sole_cashout)
        self.enable_macros = bool(enable_macros)
        self.enable_thinking = bool(enable_thinking)
        self._expect_thinking: bool = self.enable_thinking

        self.system_prompt = build_system_prompt(
            back=self.back,
            stake=self.stake,
            enable_macros=self.enable_macros,
            auto_advance_cashout=self.auto_advance_cashout and not self.strict_sole_cashout,
        )
        self.system_prompt_sha256 = hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()

        # Private per-episode runtime state
        self._game: Game | None = None
        self._episode_key: int = 1
        self._seed: str = ""
        self._pv: dict[str, Any] = {}
        self._legal: list[Any] = []
        self._obs: str = ""
        self._done: bool = False
        self._termination_reason: str | None = None
        self._start_time: float = 0.0

        # Metrics & counters
        self.total_model_turns: int = 0
        self.legal_turns: int = 0
        self.invalid_turns: int = 0
        self.consecutive_errors: int = 0
        self.consecutive_reorders: int = 0
        self.shop_actions: int = 0
        self.blinds_beaten: int = 0
        self.won_ante8: bool = False
        self.best_hand_decimal: Decimal = Decimal(0)
        self.naneinf_achieved: bool = False
        self.best_hand_turn_idx: int | None = None
        self.error_breakdown: Counter[str] = Counter()
        self._last_error_feedback: str | None = None

        # Transcript buffers (written line-by-line or exported)
        self.action_tape: list[Any] = []
        self.transcript_records: list[dict[str, Any]] = []
        self._header_meta: dict[str, Any] = {}

    @property
    def done(self) -> bool:
        return self._done

    @property
    def observation(self) -> str:
        return self._obs

    @property
    def player_view(self) -> dict[str, Any]:
        """Return the latest redacted `player_view(episode_key)` snapshot."""
        return self._pv

    @property
    def legal_actions(self) -> list[Any]:
        return list(self._legal)

    @property
    def phase(self) -> str:
        return str(self._pv.get("phase") or "unknown")

    @property
    def ante(self) -> int:
        return int((self._pv.get("game") or {}).get("ante", 1))

    @property
    def state_hash(self) -> str:
        assert self._game is not None
        return self._game.state_hash()

    def reset(
        self,
        seed: str,
        *,
        run_id: str = "manual",
        model_id: str = "unknown",
        checkpoint_path: str | None = None,
        checkpoint_sha256: str | None = None,
        decoding: dict[str, Any] | None = None,
    ) -> str:
        """Start a fresh episode on `seed` with a brand-new 64-bit private `episode_key`."""
        self._seed = str(seed)
        self._episode_key = random.SystemRandom().getrandbits(64) or 1
        self._expect_thinking = self.enable_thinking or bool((decoding or {}).get("enable_thinking", False))
        self._game = Game.new(back=self.back, stake=self.stake, seed=self._seed)
        self._start_time = time.perf_counter()

        self.total_model_turns = 0
        self.legal_turns = 0
        self.invalid_turns = 0
        self.consecutive_errors = 0
        self.consecutive_reorders = 0
        self.shop_actions = 0
        self.blinds_beaten = 0
        self.won_ante8 = False
        self.best_hand_decimal = Decimal(0)
        self.naneinf_achieved = False
        self.best_hand_turn_idx = None
        self.error_breakdown = Counter()
        self._last_error_feedback = None
        self._done = False
        self._termination_reason = None
        self.action_tape = []
        self.transcript_records = []

        init_hash = self._game.state_hash()
        header = {
            "type": "episode_header",
            "schema_version": "balatro_eval_v1",
            "run_id": run_id,
            "seed": self._seed,
            "deck": self.back,
            "stake": self.stake,
            "endless": self.endless,
            "model_id": model_id,
            "checkpoint_path": checkpoint_path,
            "checkpoint_sha256": checkpoint_sha256,
            "decoding": decoding
            or {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 64, "unconstrained": True},
            "system_prompt_sha256": self.system_prompt_sha256,
            "jackdaw_version": get_jackdaw_version(),
            "legality_mode": Legality.VANILLA.value,
            "invalid_action_mode": self.invalid_action_mode,
            "enable_macros": self.enable_macros,
            "auto_advance_cashout": self.auto_advance_cashout,
            "strict_sole_cashout": self.strict_sole_cashout,
            "initial_state_hash": init_hash,
        }
        self._header_meta = header
        self.transcript_records.append(header)

        self._refresh_view_and_obs()
        return self._obs

    def _bind_existing_game_for_testing(self, game: Game, seed: str = "TESTSNAP") -> str:
        """Bind an already-constructed `Game` (strictly for CPU unit tests of boss/Ante-39 states)."""
        self._seed = seed
        self._episode_key = random.SystemRandom().getrandbits(64) or 1
        self._game = game
        self._start_time = time.perf_counter()
        self.total_model_turns = 0
        self.legal_turns = 0
        self.invalid_turns = 0
        self.consecutive_errors = 0
        self.consecutive_reorders = 0
        self.shop_actions = 0
        self.blinds_beaten = 0
        self.won_ante8 = bool((game.player_view(self._episode_key).get("run") or {}).get("won", False))
        self.best_hand_decimal = Decimal(0)
        self.naneinf_achieved = False
        self.best_hand_turn_idx = None
        self.error_breakdown = Counter()
        self._last_error_feedback = None
        self._done = False
        self._termination_reason = None
        self.action_tape = []
        self.transcript_records = [
            {
                "type": "episode_header",
                "schema_version": "balatro_eval_v1",
                "run_id": "unit_test",
                "seed": seed,
                "deck": self.back,
                "stake": self.stake,
                "endless": self.endless,
                "model_id": "unit_test",
                "checkpoint_path": None,
                "checkpoint_sha256": None,
                "decoding": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 64, "unconstrained": True},
                "system_prompt_sha256": self.system_prompt_sha256,
                "jackdaw_version": get_jackdaw_version(),
                "legality_mode": Legality.VANILLA.value,
                "invalid_action_mode": self.invalid_action_mode,
                "enable_macros": self.enable_macros,
                "auto_advance_cashout": self.auto_advance_cashout,
                "strict_sole_cashout": self.strict_sole_cashout,
                "initial_state_hash": game.state_hash(),
            }
        ]
        self._refresh_view_and_obs()
        return self._obs

    def _refresh_view_and_obs(self) -> None:
        """Pull fresh `player_view(episode_key)` & `legal_actions(VANILLA)`, handling `game_over` / empty action guards."""
        assert self._game is not None
        self._pv = self._game.player_view(self._episode_key)
        self._legal = self._game.legal_actions(Legality.VANILLA)

        run_info = self._pv.get("run") or {}
        phase = str(self._pv.get("phase") or "")
        # Guard vanilla Balatro / jackdaw G260 quirk: G.GAME.won flips True before the Ante 8 Boss
        # game-over check, so losing the Ante 8 Boss sets run.won=True with phase=="game_over".
        # Only count a true win when run.won is True on a non-game-over state (e.g. round_eval / Ante 9+).
        if run_info.get("won") and phase != "game_over":
            self.won_ante8 = True

        if phase == "game_over" or not self._legal:
            self._done = True
            if self._termination_reason is None:
                self._termination_reason = "game_over"
        elif not self.endless and self.won_ante8:
            self._done = True
            if self._termination_reason is None:
                self._termination_reason = "won"

        self._obs = render_player_view(
            self._pv,
            self._legal,
            best_hand_score=self.best_hand_decimal,
            enable_macros=self.enable_macros,
            error_feedback=self._last_error_feedback,
        )

    def _maybe_auto_advance_cashout(self) -> None:
        """Auto-step `CashOut()` in `round_eval` ONLY (never `blind_select`), recording explicitly to tape."""
        assert self._game is not None
        if not self.auto_advance_cashout or self._done:
            return
        for _ in range(4):
            pv = self._game.player_view(self._episode_key)
            if str(pv.get("phase") or "") != "round_eval":
                break
            legal = self._game.legal_actions(Legality.VANILLA)
            cashout = act.CashOut()
            if cashout not in legal:
                break
            if self.strict_sole_cashout and len(legal) != 1:
                break
            h_before = self._game.state_hash()
            self._game.step(cashout)
            h_after = self._game.state_hash()
            enc = act.encode_action(cashout)
            self.action_tape.append(enc)
            self.transcript_records.append(
                {
                    "type": "auto_cashout",
                    "turn_idx": self.total_model_turns,
                    "jackdaw_action": enc,
                    "vanilla_actions": [enc],
                    "state_hash_before": h_before,
                    "state_hash_after": h_after,
                }
            )
            self.shop_actions = 0
            self.consecutive_reorders = 0

    def step(
        self,
        raw_model_output: str,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> StepOutcome:
        """Execute one model turn, strictly enforcing `Legality.VANILLA` and `retry_then_forfeit`."""
        assert self._game is not None, "Call reset(seed) before step()"
        if self._done:
            raise RuntimeError(f"Episode already terminated ({self._termination_reason})")

        turn_idx = self.total_model_turns
        retry_idx = self.consecutive_errors
        prompt_obs = self._obs
        pv_before = self._pv
        phase_before = str(pv_before.get("phase") or "")
        game_before = pv_before.get("game") or {}
        cur_before = pv_before.get("current_round") or {}
        blind_before = pv_before.get("blind") or {}
        hand_before = pv_before.get("hand") or []
        jokers_before = pv_before.get("jokers") or []
        face_down_hand_count = sum(1 for c in hand_before if c.get("face_down"))
        face_down_joker_count = sum(1 for j in jokers_before if j.get("face_down"))
        h_before = self._game.state_hash()

        parse = parse_tool_call(
            raw_model_output,
            pv_before,
            self._legal,
            enable_macros=self.enable_macros,
            expect_thinking=self._expect_thinking,
        )

        # Enforce consecutive reorder stall cap before mutating state
        if parse.legal_ok and parse.tool_name in REORDER_TOOL_NAMES:
            if self.consecutive_reorders >= self.max_consecutive_reorders:
                parse = ParseResult(
                    format_ok=parse.format_ok,
                    tool_exists=parse.tool_exists,
                    legal_ok=False,
                    tool_name=parse.tool_name,
                    arguments=parse.arguments,
                    vanilla_actions=[],
                    error_type="reorder_limit",
                    error_msg=f"Exceeded max consecutive reorders ({self.max_consecutive_reorders}); take a non-reorder action",
                    truncated_in_think=parse.truncated_in_think,
                )

        # Attempt atomic execution on Jackdaw engine (zero clone/lookahead!)
        executed_actions: list[Any] = []
        if parse.legal_ok and parse.vanilla_actions:
            try:
                for prim_action in parse.vanilla_actions:
                    self._game.step(prim_action)
                    executed_actions.append(prim_action)
            except IllegalActionError as exc:
                # Jackdaw guarantees single-step atomicity; macros validate Swap* legality upfront.
                assert not executed_actions, f"Unexpected mid-macro IllegalActionError: {exc}"
                parse = ParseResult(
                    format_ok=parse.format_ok,
                    tool_exists=parse.tool_exists,
                    legal_ok=False,
                    tool_name=parse.tool_name,
                    arguments=parse.arguments,
                    vanilla_actions=[],
                    error_type="illegal_action",
                    error_msg=f"engine rejected {parse.tool_name}: {exc}",
                    truncated_in_think=parse.truncated_in_think,
                )

        h_after_action = self._game.state_hash()
        self.total_model_turns += 1

        hand_score_dec: Decimal | None = None
        score_delta_rec: dict[str, Any] | None = None
        encoded_actions: list[Any] = [act.encode_action(a) for a in executed_actions]

        if parse.legal_ok and executed_actions:
            self.legal_turns += 1
            self.consecutive_errors = 0
            self._last_error_feedback = None
            self.action_tape.extend(encoded_actions)

            if parse.tool_name in REORDER_TOOL_NAMES:
                self.consecutive_reorders += 1
            else:
                self.consecutive_reorders = 0

            if phase_before == "shop":
                self.shop_actions += 1
            elif phase_before in ("blind_select", "selecting_hand", "round_eval"):
                self.shop_actions = 0

            pv_post = self._game.player_view(self._episode_key)
            phase_post = str(pv_post.get("phase") or "")
            if (pv_post.get("run") or {}).get("won") and phase_post != "game_over":
                self.won_ante8 = True

            # Track hand score strictly from observed player_view["last_score"] on PlayHand
            if any(isinstance(a, act.PlayHand) for a in executed_actions):
                ls = pv_post.get("last_score")
                if isinstance(ls, Mapping):
                    raw_tot = ls.get("total")
                    hand_score_dec = sanitize_hand_score_decimal(raw_tot)
                    hit_naneinf = is_naneinf_score(raw_tot)
                    if hit_naneinf:
                        self.naneinf_achieved = True
                    if hand_score_dec > self.best_hand_decimal or (
                        hand_score_dec == self.best_hand_decimal and self.best_hand_turn_idx is None and hand_score_dec > 0
                    ):
                        self.best_hand_decimal = hand_score_dec
                        self.best_hand_turn_idx = turn_idx
                    score_delta_rec = {
                        "hand_type": ls.get("hand_type"),
                        "chips": sanitize_hand_score(ls.get("chips")),
                        "mult": sanitize_hand_score(ls.get("mult")),
                        "total": float(hand_score_dec),
                        "total_str": format_decimal_exact(hand_score_dec),
                        "naneinf": hit_naneinf,
                        "dollars": int(ls.get("dollars", 0) or 0),
                        "debuffed": bool(ls.get("debuffed", False)),
                    }

            # Detect blind defeat transition (selecting_hand -> round_eval)
            if phase_before == "selecting_hand" and phase_post == "round_eval":
                self.blinds_beaten += 1
        else:
            # Strict retry_then_forfeit: ZERO fallback auto-play, state hash unchanged!
            assert h_after_action == h_before, "State hash mutated on illegal action!"
            self.invalid_turns += 1
            self.consecutive_errors += 1
            self.error_breakdown[parse.error_type or "unknown"] += 1
            self._last_error_feedback = (
                f"ERROR: Invalid action ({parse.error_msg}). State unchanged; choose a legal action."
            )
            if (
                self.invalid_action_mode == "terminate"
                or self.consecutive_errors >= self.max_consecutive_errors
                or self.invalid_turns >= self.max_total_errors
            ):
                self._done = True
                self._termination_reason = "forfeit"

        # Sanitize blind target for JSON serialization (JSON cannot emit bare NaN cleanly)
        raw_bt = blind_before.get("chips") if isinstance(blind_before, Mapping) else None
        bt_json: float | str | None
        if isinstance(raw_bt, float) and (math.isnan(raw_bt) or math.isinf(raw_bt)):
            bt_json = "nan" if math.isnan(raw_bt) else "inf"
        else:
            bt_json = raw_bt

        raw_rc = game_before.get("chips", 0)
        rc_json: float | str
        if isinstance(raw_rc, float) and (math.isnan(raw_rc) or math.isinf(raw_rc)):
            rc_json = "nan" if math.isnan(raw_rc) else "inf"
        else:
            rc_json = raw_rc

        turn_record: dict[str, Any] = {
            "type": "turn",
            "turn_idx": turn_idx,
            "retry_idx": retry_idx,
            "phase": phase_before,
            "ante": int(game_before.get("ante", 1)),
            "round": int(game_before.get("round", 0)),
            "dollars": int(game_before.get("dollars", 0)),
            "hands_left": int(cur_before.get("hands_left", 0)),
            "discards_left": int(cur_before.get("discards_left", 0)),
            "hand_size": int(game_before.get("hand_size", 8)),
            "blind_key": blind_before.get("key") if isinstance(blind_before, Mapping) else None,
            "blind_target": bt_json,
            "round_chips": rc_json,
            "best_hand_so_far": float(self.best_hand_decimal),
            "best_hand_so_far_str": format_decimal_exact(self.best_hand_decimal),
            "face_down_hand_count": face_down_hand_count,
            "face_down_joker_count": face_down_joker_count,
            "prompt_observation": prompt_obs,
            "raw_model_output": raw_model_output,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "truncated_in_think": parse.truncated_in_think,
            "parse_result": {
                "format_ok": parse.format_ok,
                "tool_exists": parse.tool_exists,
                "legal_ok": parse.legal_ok,
                "tool_name": parse.tool_name,
                "arguments": parse.arguments,
                "error_type": parse.error_type,
                "error_msg": parse.error_msg,
            },
            "parsed_tool": {"name": parse.tool_name, "arguments": parse.arguments} if parse.tool_name else None,
            "jackdaw_action": encoded_actions[0] if len(encoded_actions) == 1 else (encoded_actions if encoded_actions else None),
            "vanilla_actions": encoded_actions,
            "legal": bool(parse.legal_ok and executed_actions),
            "hand_score": float(hand_score_dec) if hand_score_dec is not None else None,
            "hand_score_str": format_decimal_exact(hand_score_dec) if hand_score_dec is not None else None,
            "best_hand_score": float(self.best_hand_decimal),
            "best_hand_score_str": format_decimal_exact(self.best_hand_decimal),
            "score_delta": score_delta_rec,
            "state_hash_before": h_before,
            "state_hash_after": h_after_action,
        }
        self.transcript_records.append(turn_record)

        # Auto-advance mandatory CashOut in round_eval (after logging turn record!)
        if parse.legal_ok and executed_actions and not self._done:
            self._maybe_auto_advance_cashout()

        # Check turn / shop stall caps
        if not self._done:
            if self.shop_actions > self.max_actions_per_shop:
                self._done = True
                self._termination_reason = "shop_limit"
            elif self.total_model_turns >= self.max_turns:
                self._done = True
                self._termination_reason = "max_turns"

        self._refresh_view_and_obs()

        return StepOutcome(
            observation=self._obs,
            done=self._done,
            legal_ok=bool(parse.legal_ok and executed_actions),
            parse_result=parse,
            vanilla_actions_encoded=encoded_actions,
            hand_score=hand_score_dec,
            best_hand_score=self.best_hand_decimal,
            termination_reason=self._termination_reason,
            state_hash_before=h_before,
            state_hash_after=h_after_action,
            record=turn_record,
        )

    def finalize_episode(self, transcript_path: str | Path | None = None) -> EpisodeSummary:
        """Append `episode_footer`, optionally persist BOM-free JSONL transcript, and return summary."""
        assert self._game is not None
        wall_sec = time.perf_counter() - self._start_time
        final_hash = self._game.state_hash()
        term = self._termination_reason or ("game_over" if self._done else "stopped")

        footer = {
            "type": "episode_footer",
            "seed": self._seed,
            "deck": self.back,
            "stake": self.stake,
            "termination_reason": term,
            "won_ante8": self.won_ante8,
            "final_ante": self.ante,
            "blinds_beaten": self.blinds_beaten,
            "best_hand_raw": float(self.best_hand_decimal),
            "best_hand_graded": float(self.best_hand_decimal),
            "best_hand_str": format_decimal_exact(self.best_hand_decimal),
            "naneinf_achieved": self.naneinf_achieved,
            "best_hand_turn_idx": self.best_hand_turn_idx,
            "total_model_turns": self.total_model_turns,
            "legal_turns": self.legal_turns,
            "invalid_turns": self.invalid_turns,
            "clean_episode": self.invalid_turns == 0,
            "error_breakdown": dict(self.error_breakdown),
            "final_state_hash": final_hash,
            "wall_sec": round(wall_sec, 4),
        }
        if not self.transcript_records or self.transcript_records[-1].get("type") != "episode_footer":
            self.transcript_records.append(footer)
        else:
            self.transcript_records[-1] = footer

        if transcript_path is not None:
            tp = Path(transcript_path)
            tp.parent.mkdir(parents=True, exist_ok=True)
            with tp.open("w", encoding="utf-8", newline="\n") as fh:
                for rec in self.transcript_records:
                    fh.write(json.dumps(rec, allow_nan=False, ensure_ascii=False) + "\n")

        return EpisodeSummary(
            seed=self._seed,
            deck=self.back,
            stake=self.stake,
            termination_reason=term,
            won_ante8=self.won_ante8,
            final_ante=self.ante,
            blinds_beaten=self.blinds_beaten,
            best_hand_decimal=self.best_hand_decimal,
            best_hand_graded=float(self.best_hand_decimal),
            best_hand_str=format_decimal_exact(self.best_hand_decimal),
            naneinf_achieved=self.naneinf_achieved,
            best_hand_turn_idx=self.best_hand_turn_idx,
            total_model_turns=self.total_model_turns,
            legal_turns=self.legal_turns,
            invalid_turns=self.invalid_turns,
            clean_episode=self.invalid_turns == 0,
            final_state_hash=final_hash,
            wall_sec=wall_sec,
            error_breakdown=dict(self.error_breakdown),
        )
