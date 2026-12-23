"""Compact, player-view Balatro text renderer and structured tool-call parser for LLMs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.core import Game
from jackdaw.engine import data as jdata

_CENTERS: dict[str, dict[str, Any]] | None = None
_BLINDS: dict[str, dict[str, Any]] | None = None
_TAGS: dict[str, dict[str, Any]] | None = None

SUIT_SYMBOL = {
    "Spades": "S",
    "Hearts": "H",
    "Clubs": "C",
    "Diamonds": "D",
}

RANK_SHORT = {
    "Ace": "A",
    "King": "K",
    "Queen": "Q",
    "Jack": "J",
    "10": "10",
    "9": "9",
    "8": "8",
    "7": "7",
    "6": "6",
    "5": "5",
    "4": "4",
    "3": "3",
    "2": "2",
}

SYSTEM_PROMPT = """Play Balatro (Red Deck, White Stake). Output ONLY one legal tool call inside <tool_call>...</tool_call> valid JSON:
<tool_call>
{"name": "<tool>", "arguments": {...}}
</tool_call>
Args: play_hand/discard {"cards":[i,..]}; buy_card/buy_and_use/open_booster/redeem_voucher {"index":i}; use_consumable/pick_pack {"index":i,"targets":[j,..]}; sell_card {"area":"jokers"|"consumables","index":i}; swap_joker {"index":i,"direction":"left"|"right"}; select_blind/skip_blind/reroll_boss/reroll/next_round/skip_pack {}."""


def _load_tables() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    global _CENTERS, _BLINDS, _TAGS
    if _CENTERS is None:
        _CENTERS = jdata.load("centers")
        _BLINDS = jdata.load("blinds")
        _TAGS = jdata.load("tags")
    return _CENTERS, _BLINDS, _TAGS


def center_name(key: str) -> str:
    centers, _, _ = _load_tables()
    c = centers.get(key)
    if c and "name" in c:
        return str(c["name"])
    return key


_XMULT_KEYS = {
    "j_blueprint", "j_brainstorm", "j_card_sharp", "j_campfire", "j_photograph", "j_baron",
    "j_cavendish", "j_hologram", "j_constellation", "j_steel_joker", "j_glass", "j_throwback",
    "j_hit_the_road", "j_trio", "j_duo", "j_family", "j_order", "j_tribe", "j_acrobat",
    "j_blackboard", "j_drivers_license", "j_flower_pot", "j_obelisk", "j_vampire", "j_ramen",
    "j_seeing_double", "j_baseball", "j_ancient", "j_idol", "j_bloodstone", "j_triboulet",
    "j_yorick", "j_canio", "j_caino", "j_lucky_cat", "j_madness", "j_stencil", "j_loyalty_card",
}
_RETRIG_KEYS = {
    "j_dusk", "j_hack", "j_hanging_chad", "j_mime", "j_selzer", "j_sock_and_buskin",
}
_PLUS_MULT_KEYS = {
    "j_green_joker", "j_gros_michel", "j_ride_the_bus", "j_red_card", "j_trousers",
    "j_bootstraps", "j_erosion", "j_even_steven", "j_fortune_teller", "j_onyx_agate",
    "j_scholar", "j_shoot_the_moon", "j_smiley", "j_walkie_talkie", "j_flash",
    "j_supernova", "j_abstract", "j_swashbuckler", "j_ceremonial", "j_raised_fist",
    "j_mystic_summit", "j_fibonacci", "j_popcorn", "j_misprint", "j_half",
    "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll", "j_greedy_joker",
    "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
}
_PLUS_CHIPS_KEYS = {
    "j_arrowhead", "j_blue_joker", "j_bull", "j_castle", "j_hiker", "j_ice_cream",
    "j_odd_todd", "j_runner", "j_scary_face", "j_square", "j_stone", "j_stuntman",
    "j_wee", "j_banner", "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty",
}
_ECON_KEYS = {
    "j_golden", "j_delayed_grat", "j_cloud_9", "j_rocket", "j_to_the_moon", "j_mail",
    "j_faceless", "j_egg", "j_gift", "j_business", "j_reserved_parking", "j_rough_gem",
    "j_satellite", "j_chaos", "j_credit_card", "j_riff_raff", "j_midas_mask",
    "j_matador", "j_todo_list", "j_trading", "j_astronomer",
}

# Exact 3-6 word player-visible Boss Blind rules for all 28 Balatro Bosses (no future RNG)
_BOSS_RULES: dict[str, str] = {
    "bl_arm": "Decreases level of played hand",
    "bl_club": "All Club cards are debuffed",
    "bl_eye": "No repeat hand types this round",
    "bl_fish": "Cards drawn face down after play",
    "bl_flint": "Base Chips and Mult are halved",
    "bl_goad": "All Spade cards are debuffed",
    "bl_head": "All Heart cards are debuffed",
    "bl_hook": "Discards 2 random cards per play",
    "bl_house": "First hand is drawn face down",
    "bl_manacle": "-1 Hand Size",
    "bl_mark": "All face cards drawn face down",
    "bl_mouth": "Play only 1 hand type this round",
    "bl_needle": "Play only 1 hand",
    "bl_ox": "Playing most-played hand sets $ to $0",
    "bl_pillar": "Cards played earlier this Ante debuffed",
    "bl_plant": "All face cards are debuffed",
    "bl_psychic": "Must play 5 cards",
    "bl_serpent": "Always draw 3 cards after play/discard",
    "bl_tooth": "Lose $1 per card played",
    "bl_wall": "Extra large blind (4x)",
    "bl_water": "Start with 0 discards",
    "bl_wheel": "1 in 7 cards drawn face down",
    "bl_window": "All Diamond cards are debuffed",
    "bl_final_acorn": "Flips and shuffles all Jokers",
    "bl_final_bell": "Forces 1 card to always be selected",
    "bl_final_heart": "1 random Joker disabled every hand",
    "bl_final_leaf": "All cards debuffed until 1 Joker sold",
    "bl_final_vessel": "Very large blind (6x)",
}


_BOSS_NAME_TO_RULE: dict[str, str] | None = None


def blind_rule(key_or_name: str) -> str:
    if not key_or_name:
        return ""
    if key_or_name in _BOSS_RULES:
        return _BOSS_RULES[key_or_name]
    global _BOSS_NAME_TO_RULE
    if _BOSS_NAME_TO_RULE is None:
        _, blinds, _ = _load_tables()
        _BOSS_NAME_TO_RULE = {
            str(b.get("name", "")): _BOSS_RULES[k]
            for k, b in blinds.items()
            if k in _BOSS_RULES and b.get("name")
        }
    return _BOSS_NAME_TO_RULE.get(key_or_name, "")


def joker_role_tag(key: str) -> str:
    """Explicit player-visible scoring role tag for Jokers: [xM], [Retrig], [+M], [+C], [Econ], or [Util]."""
    centers, _, _ = _load_tables()
    c = centers.get(key)
    if not c or c.get("set") != "Joker":
        return ""
    eff = str(c.get("effect") or "").lower()
    cfg = c.get("config") or {}
    ex = cfg.get("extra") if isinstance(cfg, dict) else None
    if key in _XMULT_KEYS or (isinstance(cfg, dict) and (cfg.get("Xmult") or cfg.get("x_mult"))) or (
        isinstance(ex, dict) and (ex.get("Xmult") or ex.get("x_mult"))
    ) or any(w in eff for w in ("xmult", "x mult", "times mult")):
        return "[xM]"
    if key in _RETRIG_KEYS:
        return "[Retrig]"
    if key in _ECON_KEYS or "dollar" in eff or "money" in eff or "reroll" in eff:
        return "[Econ]"
    if key in _PLUS_MULT_KEYS or "mult" in eff or (isinstance(cfg, dict) and any(k in cfg for k in ("mult", "t_mult"))) or (
        isinstance(ex, dict) and any(k in ex for k in ("mult", "mult_mod", "hand_add"))
    ):
        return "[+M]"
    if key in _PLUS_CHIPS_KEYS or "chip" in eff or (isinstance(cfg, dict) and any(k in cfg for k in ("chips", "t_chips"))) or (
        isinstance(ex, dict) and any(k in ex for k in ("chips", "chip_mod"))
    ):
        return "[+C]"
    return "[Util]"


_RARITY_TAG = {1: "[C]", 2: "[U]", 3: "[R]", 4: "[L]"}

_TAROT_TIPS: dict[str, str] = {
    "c_fool": "Copy last Tarot/Planet [targets:0]",
    "c_magician": "2 cards -> Lucky [targets:1..2]",
    "c_high_priestess": "Create 2 Planets [targets:0]",
    "c_empress": "2 cards -> Mult(+4M) [targets:1..2]",
    "c_emperor": "Create 2 Tarots [targets:0]",
    "c_heirophant": "2 cards -> Bonus(+30C) [targets:1..2]",
    "c_lovers": "1 card -> Wild [targets:1]",
    "c_chariot": "1 card -> Steel(x1.5M held) [targets:1]",
    "c_justice": "1 card -> Glass(x2M) [targets:1]",
    "c_hermit": "Double $ (max +$20) [targets:0]",
    "c_wheel_of_fortune": "1/4 Foil/Holo/Poly Joker [targets:0]",
    "c_strength": "+1 rank to 2 cards [targets:1..2]",
    "c_hanged_man": "Destroy up to 2 cards [targets:1..2]",
    "c_death": "Turn left card into right [targets:2]",
    "c_temperance": "Gain Joker sell $ (max $50) [targets:0]",
    "c_devil": "1 card -> Gold(+$3 held) [targets:1]",
    "c_tower": "1 card -> Stone(+50C) [targets:1]",
    "c_star": "3 cards -> Diamonds [targets:1..3]",
    "c_moon": "3 cards -> Clubs [targets:1..3]",
    "c_sun": "3 cards -> Hearts [targets:1..3]",
    "c_world": "3 cards -> Spades [targets:1..3]",
    "c_judgement": "Create random Joker [targets:0]",
    "c_familiar": "Destroy 1 rand, add 3 enhanced face [targets:0]",
    "c_grim": "Destroy 1 rand, add 2 enhanced Aces [targets:0]",
    "c_incantation": "Destroy 1 rand, add 4 enhanced num [targets:0]",
    "c_talisman": "Gold Seal on 1 card [targets:1]",
    "c_aura": "Foil/Holo/Poly on 1 card [targets:1]",
    "c_wraith": "Create Rare Joker, set $ to $0 [targets:0]",
    "c_sigil": "All hand cards -> 1 rand suit [targets:0]",
    "c_ouija": "All hand cards -> 1 rand rank, -1 hand size [targets:0]",
    "c_ectoplasm": "Negative on rand Joker, -1 hand size [targets:0]",
    "c_immolate": "Destroy 5 rand cards, gain $20 [targets:0]",
    "c_ankh": "Copy rand Joker, destroy others [targets:0]",
    "c_deja_vu": "Red Seal on 1 card [targets:1]",
    "c_hex": "Polychrome rand Joker, destroy others [targets:0]",
    "c_trance": "Blue Seal on 1 card [targets:1]",
    "c_medium": "Purple Seal on 1 card [targets:1]",
    "c_cryptid": "Create 2 copies of 1 card [targets:1]",
    "c_soul": "Create Legendary Joker [targets:0]",
    "c_black_hole": "+1Lv to ALL hands [targets:0]",
}

_VOUCHER_TIPS: dict[str, str] = {
    "v_overstock_norm": "+1 shop slot",
    "v_overstock_plus": "+1 shop slot",
    "v_clearance_sale": "25% off shop",
    "v_liquidation": "50% off shop",
    "v_hone": "2x Foil/Holo/Poly rate",
    "v_glow_up": "4x Foil/Holo/Poly rate",
    "v_reroll_surplus": "Rerolls -$2",
    "v_reroll_glut": "Rerolls -$2 more",
    "v_crystal_ball": "+1 consumable slot",
    "v_omen_globe": "Spectrals in Arcana",
    "v_telescope": "Celestial has top hand",
    "v_observatory": "Held Planets x1.5M",
    "v_grabber": "+1 hand/round",
    "v_nacho_tong": "+1 hand/round",
    "v_wasteful": "+1 discard/round",
    "v_recyclomancy": "+1 discard/round",
    "v_tarot_merchant": "2x Tarots in shop",
    "v_tarot_tycoon": "4x Tarots in shop",
    "v_planet_merchant": "2x Planets in shop",
    "v_planet_tycoon": "4x Planets in shop",
    "v_seed_money": "Interest cap $50(+$10)",
    "v_money_tree": "Interest cap $100(+$20)",
    "v_blank": "Does nothing",
    "v_antimatter": "+1 Joker slot",
    "v_magic_trick": "Playing cards in shop",
    "v_illusion": "Enhanced cards in shop",
    "v_hieroglyph": "-1 Ante, -1 hand/round",
    "v_petroglyph": "-1 Ante, -1 discard/round",
    "v_directors_cut": "Reroll Boss ($10)",
    "v_retcon": "Unlimited Boss rerolls",
    "v_paint_brush": "+1 hand size",
    "v_palette": "+1 hand size",
}

_JOKER_RULE_TIPS: dict[str, str] = {
    "j_green_joker": "+1M/play -1M/disc",
    "j_ride_the_bus": "+1M/no-face hand (resets on face)",
    "j_card_sharp": "x3M if hand played this round",
    "j_blackboard": "x3M if all held are S/C",
    "j_blueprint": "Copies Joker to right",
    "j_brainstorm": "Copies leftmost Joker",
    "j_baseball": "x1.5M per Uncommon Joker",
    "j_supernova": "+M = times hand played",
    "j_trousers": "+2M per Two Pair",
    "j_square": "+4C per 4-card hand",
    "j_wee": "+8C per 2 scored",
    "j_constellation": "+x0.1M per Planet used",
    "j_hologram": "+x0.25M per card added",
    "j_vampire": "+x0.1M removes enhancements",
    "j_campfire": "+x0.25M/card sold (resets Boss)",
    "j_obelisk": "+x0.2M/non-top hand (resets)",
    "j_ramen": "x2M (-x0.01/card discarded)",
    "j_acrobat": "x3M on final hand",
    "j_cavendish": "x3M (1/1000 break)",
    "j_photograph": "x2M first face scored",
    "j_hanging_chad": "Retrigger first card 2x",
    "j_baron": "x1.5M per King held",
    "j_mime": "Retrigger held-in-hand",
    "j_sock_and_buskin": "Retrigger all face cards",
    "j_hack": "Retrigger 2/3/4/5",
    "j_dusk": "Retrigger all on final hand",
    "j_steel_joker": "+x0.2M per Steel in deck",
    "j_glass": "+x0.75M per Glass destroyed",
    "j_drivers_license": "x3M if >=16 enhanced",
    "j_stuntman": "+250C, -2 hand size",
    "j_runner": "+15C per Straight",
    "j_blue_joker": "+2C per card in deck",
    "j_bull": "+2C per $1 owned",
    "j_bootstraps": "+2M per $5 owned",
    "j_abstract": "+3M per Joker",
    "j_stencil": "x1M per empty Joker slot",
    "j_half": "+20M if <=3 cards",
    "j_erosion": "+4M per card below 52",
    "j_red_card": "+3M per skipped pack",
    "j_fortune_teller": "+1M per Tarot used",
    "j_throwback": "+x0.25M per Blind skipped",
    "j_flash": "+2M per shop reroll",
    "j_lucky_cat": "+x0.25M per Lucky trigger",
    "j_triboulet": "x2M per K/Q scored",
    "j_idol": "x2M specific rank+suit",
    "j_bloodstone": "1/2 x1.5M per Heart",
    "j_ancient": "x1.5M suit changes/round",
    "j_seeing_double": "x2M if Club + other suit",
    "j_flower_pot": "x3M if all 4 suits score",
    "j_ceremonial": "HAZARD: destroys Joker to right on blind select, +2x sell as +M",
    "j_madness": "HAZARD: destroys random Joker on Small/Big Blind, +x0.5M",
    "j_luchador": "Sell to disable current Boss Blind",
    "j_chicot": "Disables every Boss Blind",
    "j_dna": "First 1-card hand adds permanent copy to deck",
    "j_burnt": "Upgrade first discarded hand type each round",
    "j_invisible": "After 2 rounds, sell to duplicate random Joker",
    "j_vagabond": "Create Tarot if hand played with <=$4",
    "j_trading": "First 1-card discard destroys it +$3",
    "j_caino": "+x1M per face card destroyed",
    "j_perkeo": "Creates Negative copy of 1 consumable after shop",
}


def center_tooltip(key: str) -> str:
    """Compact 3-6 word player-visible tooltip from Jackdaw centers.json + exact rules (no future RNG)."""
    if key in _TAROT_TIPS:
        return _TAROT_TIPS[key]
    if key in _VOUCHER_TIPS:
        return _VOUCHER_TIPS[key]
    centers, _, _ = _load_tables()
    c = centers.get(key)
    if not c:
        return ""
    cset = c.get("set")
    cfg = c.get("config") or {}
    if cset == "Planet" and isinstance(cfg, dict) and cfg.get("hand_type"):
        return f"+1Lv {cfg['hand_type']}"
    role = joker_role_tag(key)
    rar = _RARITY_TAG.get(c.get("rarity"), "") if cset == "Joker" else ""
    prefix = f"{role}{rar}" if (role and rar) else (role or rar)
    if key in _JOKER_RULE_TIPS:
        return f"{prefix} {_JOKER_RULE_TIPS[key]}".strip()
    eff = str(c.get("effect") or "").strip()
    parts: list[str] = []
    if isinstance(cfg, dict):
        if cfg.get("hand_type"):
            parts.append(str(cfg["hand_type"]))
        if cfg.get("type") and isinstance(cfg["type"], str):
            parts.append(cfg["type"])
        if cfg.get("t_mult"):
            parts.append(f"+{cfg['t_mult']}M")
        if cfg.get("t_chips"):
            parts.append(f"+{cfg['t_chips']}C")
        if cfg.get("mult"):
            parts.append(f"+{cfg['mult']}M")
        if cfg.get("Xmult") or cfg.get("x_mult"):
            xm = cfg.get("Xmult") or cfg.get("x_mult")
            if isinstance(xm, (int, float)) and xm > 1:
                parts.append(f"x{xm}M")
        ex = cfg.get("extra")
        if isinstance(ex, dict):
            if ex.get("mult"):
                parts.append(f"+{ex['mult']}M")
            if ex.get("chips"):
                parts.append(f"+{ex['chips']}C")
            if ex.get("Xmult"):
                parts.append(f"x{ex['Xmult']}M")
            if ex.get("size"):
                parts.append(f"<={ex['size']}cards")
    tag = " ".join(parts[:3])
    body = f"{eff}:{tag}" if (eff and tag) else (eff or tag)
    if prefix and body:
        return f"{prefix} {body}"
    return prefix or body


def blind_name(key: str) -> str:
    _, blinds, _ = _load_tables()
    b = blinds.get(key)
    if b and "name" in b:
        return str(b["name"])
    return key


def _format_card(card: Any, idx: int) -> str:
    if getattr(card, "face_down", False):
        return f"[{idx}] ??"
    rank = RANK_SHORT.get(str(card.rank), str(card.rank))
    suit = SUIT_SYMBOL.get(str(card.suit), str(card.suit))
    mods: list[str] = []
    if card.key and card.key != "c_base":
        mods.append(center_name(card.key))
    if card.edition:
        mods.append(str(card.edition))
    if card.seal:
        mods.append(f"{card.seal}Seal")
    if getattr(card, "debuff", False):
        mods.append("DEBUFF")
    ability = getattr(card, "ability", None)
    if ability:
        if ability.get("forced_selection"):
            mods.append("FORCED")
        perma = ability.get("perma_bonus", 0)
        if perma:
            mods.append(f"+{int(perma)}c")
    mod_str = f"({','.join(mods)})" if mods else ""
    return f"[{idx}] {rank}{suit}{mod_str}"


def _format_joker(card: Any, idx: int) -> str:
    if getattr(card, "face_down", False):
        return f"[{idx}] ?? (face down, sell:${card.sell_cost})"
    name = center_name(card.key)
    extras: list[str] = []
    tip = center_tooltip(card.key)
    if tip:
        extras.append(tip)
    if card.edition:
        extras.append(str(card.edition))
    if getattr(card, "debuff", False):
        extras.append("DEBUFF")
    if getattr(card, "eternal", False):
        extras.append("Eternal")
    if getattr(card, "perishable", False):
        extras.append(f"Perish:{card.perish_tally}")
    if getattr(card, "rental", False):
        extras.append("Rental")
    ab = getattr(card, "ability", None)
    if ab:
        xm = ab.get("x_mult", 1)
        m = ab.get("mult", 0)
        t_c = ab.get("t_chips", 0)
        ex = ab.get("extra")
        if isinstance(ex, dict):
            ex_xm = ex.get("Xmult", ex.get("x_mult", 1))
            if isinstance(ex_xm, (int, float)) and ex_xm > xm:
                xm = ex_xm
            ex_m = ex.get("mult", 0)
            if isinstance(ex_m, (int, float)) and ex_m > m:
                m = ex_m
            ex_c = ex.get("chips", ex.get("chip_mod", 0))
            if isinstance(ex_c, (int, float)) and ex_c > t_c:
                t_c = ex_c
        elif isinstance(ex, (int, float)) and ex > 0:
            # Many scaling Jokers (e.g. Constellation, Hologram, Ride the Bus, Wee) store live scalar in extra
            if card.key in _XMULT_KEYS and ex > xm:
                xm = ex
            elif card.key in _PLUS_MULT_KEYS and ex > m:
                m = ex
            elif card.key in _PLUS_CHIPS_KEYS and ex > t_c:
                t_c = ex
        if isinstance(xm, (int, float)) and xm > 1:
            extras.append(f"now:x{xm:.2g}M")
        if isinstance(m, (int, float)) and m > 0:
            extras.append(f"now:+{m:.2g}M")
        if isinstance(t_c, (int, float)) and t_c > 0:
            extras.append(f"now:+{int(t_c)}C")
    extras.append(f"sell:${card.sell_cost}")
    return f"[{idx}] {name} ({', '.join(extras)})"


def _format_consumable(card: Any, idx: int) -> str:
    name = center_name(card.key)
    parts: list[str] = []
    tip = center_tooltip(card.key)
    if tip:
        parts.append(tip)
    if card.edition:
        parts.append(str(card.edition))
    parts.append(f"sell:${card.sell_cost}")
    return f"[{idx}] {name} ({', '.join(parts)})"


def _deck_summary(game: Game) -> str:
    deck = game.deck
    if not deck:
        return "Deck: 0 cards"
    suits = {"S": 0, "H": 0, "C": 0, "D": 0}
    ranks: dict[str, int] = {}
    for c in deck:
        s = SUIT_SYMBOL.get(str(c.suit), "?")
        if s in suits:
            suits[s] += 1
        r = RANK_SHORT.get(str(c.rank), str(c.rank))
        ranks[r] = ranks.get(r, 0) + 1
    suit_s = " ".join(f"{k}:{v}" for k, v in suits.items())
    top_ranks = sorted(ranks.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    rank_s = " ".join(f"{k}:{v}" for k, v in top_ranks)
    return f"Deck({len(deck)}): {suit_s} | TopRanks: {rank_s}"


def _hand_levels_summary(game: Game) -> str:
    leveled = [
        f"{name} Lv{hl.level}({hl.chips}x{hl.mult})"
        for name, hl in game.hand_levels.items()
        if hl.level > 1
    ]
    most_played = sorted(
        [(name, int(getattr(hl, "played", 0))) for name, hl in game.hand_levels.items() if int(getattr(hl, "played", 0)) > 0],
        key=lambda kv: -kv[1],
    )
    mp_s = f" | MostPlayed: {most_played[0][0]}({most_played[0][1]})" if most_played else ""
    if not leveled:
        return f"HandLevels: all Lv1{mp_s}"
    return "HandLevels(>1): " + ", ".join(leveled[:6]) + mp_s


def _top_plays_summary(
    game: Game,
    target_need: int,
    played_this_round: set[str] | None = None,
) -> tuple[list[str], tuple[int, ...] | None, float]:
    """Player-legal Balatro Calculator: exact top play per distinct hand type (Boss-filtered!)."""
    from itertools import combinations

    hand = game.hand
    n = len(hand)
    if n == 0:
        return [], None, 0.0
    blind = game.blind
    bkey = str(blind.key) if (blind is not None and blind.boss and not getattr(blind, "disabled", False)) else ""
    played = played_this_round or set()
    forced = [i for i, c in enumerate(hand) if (getattr(c, "ability", None) or {}).get("forced_selection")]
    face_down_idx = {i for i, c in enumerate(hand) if getattr(c, "face_down", False)}
    min_k = 5 if (bkey == "bl_psychic" and n >= 5) else 1
    best_by_type: dict[str, tuple[float, tuple[int, ...]]] = {}
    for k in range(min_k, min(5, n) + 1):
        for comb in combinations(range(n), k):
            if forced and any(f not in comb for f in forced):
                continue
            if face_down_idx and any(i in face_down_idx for i in comb):
                continue
            try:
                prev = game.preview_play(list(comb))
                sc = float(prev.total)
                ht = str(prev.hand_type)
            except Exception:
                continue
            if bkey == "bl_eye" and ht in played:
                continue
            if bkey == "bl_mouth" and played and ht not in played:
                continue
            cur = best_by_type.get(ht)
            if cur is None or sc > cur[0]:
                best_by_type[ht] = (sc, comb)
    if not best_by_type:
        return [], None, 0.0
    ranked = sorted(best_by_type.items(), key=lambda kv: -kv[1][0])[:4]
    out = ["TOP PLAYS (exact):"]
    for ri, (ht, (sc, comb)) in enumerate(ranked, 1):
        clear_tag = " [CLEARS]" if (target_need > 0 and sc >= target_need) else ""
        out.append(f"  {ri}) {ht} {list(comb)} -> {int(sc):,}{clear_tag}")
    best_sc, best_comb = ranked[0][1]
    return out, best_comb, best_sc


def _draw_outs_summary(game: Game) -> str:
    """Player-legal draw outs from remaining deck counts (zero future RNG)."""
    hand = game.hand
    deck = game.deck
    if not hand or not deck:
        return ""
    deck_suits: dict[str, int] = {"S": 0, "H": 0, "C": 0, "D": 0}
    deck_ranks: dict[str, int] = {}
    for c in deck:
        s = SUIT_SYMBOL.get(str(c.suit), "")
        if s in deck_suits:
            deck_suits[s] += 1
        r = RANK_SHORT.get(str(c.rank), str(c.rank))
        deck_ranks[r] = deck_ranks.get(r, 0) + 1

    hand_suits: dict[str, list[int]] = {}
    hand_ranks: dict[str, list[int]] = {}
    for i, c in enumerate(hand):
        if getattr(c, "face_down", False):
            continue
        s = SUIT_SYMBOL.get(str(c.suit), "")
        r = RANK_SHORT.get(str(c.rank), str(c.rank))
        if s:
            hand_suits.setdefault(s, []).append(i)
        if r:
            hand_ranks.setdefault(r, []).append(i)

    outs: list[str] = []
    n_deck = len(deck)
    for s, idxs in sorted(hand_suits.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) == 4 and deck_suits.get(s, 0) > 0:
            outs.append(f"4{s} {idxs} ({deck_suits[s]}/{n_deck} {s} left)")
    for r, idxs in sorted(hand_ranks.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) >= 2 and deck_ranks.get(r, 0) > 0:
            lbl = "Trips" if len(idxs) == 3 else "Pair"
            outs.append(f"{lbl} {r} {idxs} ({deck_ranks[r]}/{n_deck} {r} left)")
            if len(outs) >= 3:
                break
    return ("OUTS: " + "; ".join(outs[:3])) if outs else ""


def _joker_order_hint(game: Game, best_comb: tuple[int, ...] | None, base_score: float) -> str:
    """Player-legal adjacent Joker swap check via clone + preview_play (<1ms, zero future RNG)."""
    if best_comb is None or base_score <= 0 or len(game.jokers) < 2 or len(game.jokers) > 6:
        return ""
    best_gain = 0.0
    best_idx = -1
    comb_list = list(best_comb)
    for i in range(len(game.jokers) - 1):
        try:
            g2 = game.clone()
            g2.step(act.SwapJokersRight(idx=i))
            sc2 = float(g2.preview_play(comb_list).total)
            if sc2 - base_score > best_gain:
                best_gain = sc2 - base_score
                best_idx = i
        except Exception:
            continue
    if best_idx >= 0 and best_gain >= max(20.0, 0.05 * base_score):
        return f"JOKER ORDER TIP: swap_joker({best_idx}, right) -> +{int(best_gain):,} chips"
    return ""


def render_state(
    game: Game,
    include_legal_hint: bool = True,
    include_boss_rules: bool = True,
    include_top_plays: bool = True,
) -> str:
    """Render player-view Balatro state into a compact ~250-450 token string."""
    bv = game.bot_view()
    phase = str(game.phase)
    rnd = bv.get("round", {}) or {}
    lines: list[str] = []

    # Header
    blind = game.blind
    if phase == "selecting_hand" and blind is not None:
        bname = blind_name(blind.key)
        is_disabled = bool(getattr(blind, "disabled", False))
        b_tag = " [BOSS-DISABLED]" if (blind.boss and is_disabled) else (" [BOSS]" if blind.boss else "")
        b_rule = (
            f" ({blind_rule(blind.key)})"
            if (include_boss_rules and blind.boss and not is_disabled and blind_rule(blind.key))
            else ""
        )
        lines.append(
            f"PHASE: {phase} | Ante {game.ante}/8 | Round {game.round} | "
            f"Money: ${game.dollars} | Hands: {game.hands_left} | Discards: {game.discards_left}"
        )
        lines.append(
            f"BLIND: {bname}{b_tag}{b_rule} | Score: {int(game.chips):,} / {int(blind.chips):,} "
            f"(Need: {max(0, int(blind.chips - game.chips)):,})"
        )
    else:
        lines.append(
            f"PHASE: {phase} | Ante {game.ante}/8 | Round {game.round} | "
            f"Money: ${game.dollars} | Reroll: ${rnd.get('reroll_cost', 5)}"
        )
        if include_boss_rules and phase == "shop":
            boss_bi = (bv.get("blinds") or {}).get("boss")
            if boss_bi and boss_bi.get("name"):
                br = blind_rule(str(boss_bi.get("key") or "")) or blind_rule(str(boss_bi.get("name") or ""))
                br_s = f" ({br})" if br else ""
                lines.append(f"UPCOMING BOSS: {boss_bi['name']}{br_s} (Target {int(boss_bi.get('score', 0)):,})")

    # Jokers & Consumables
    joker_lim = (bv.get("jokers") or {}).get("limit", 5)
    if game.jokers:
        j_str = "; ".join(_format_joker(j, i) for i, j in enumerate(game.jokers))
        lines.append(f"JOKERS ({len(game.jokers)}/{joker_lim}): {j_str}")
    else:
        lines.append(f"JOKERS (0/{joker_lim}): none")

    cons_lim = (bv.get("consumables") or {}).get("limit", 2)
    if game.consumables:
        c_str = "; ".join(_format_consumable(c, i) for i, c in enumerate(game.consumables))
        lines.append(f"CONSUMABLES ({len(game.consumables)}/{cons_lim}): {c_str}")

    lines.append(_hand_levels_summary(game))

    # Phase-specific body
    if phase == "blind_select":
        blinds_info = bv.get("blinds") or {}
        for slot in ("small", "big", "boss"):
            bi = blinds_info.get(slot)
            if not bi:
                continue
            tag = f" | SkipTag: {bi['tag_name']}" if bi.get("tag_name") else ""
            br_s = ""
            if include_boss_rules and slot == "boss":
                br = blind_rule(str(bi.get("key") or "")) or blind_rule(str(bi.get("name") or ""))
                if br:
                    br_s = f" | Rule: {br}"
            lines.append(
                f"  {slot.upper()} [{bi.get('status', '')}]: {bi.get('name', slot)} "
                f"(Target {int(bi.get('score', 0)):,}{tag}{br_s})"
            )

    elif phase == "selecting_hand":
        played_set = {
            str(ht)
            for ht, hinfo in (bv.get("hands") or {}).items()
            if isinstance(hinfo, dict) and int(hinfo.get("played_this_round", 0)) > 0
        }
        if played_set:
            lines.append("PLAYED THIS ROUND: " + ", ".join(sorted(played_set)))
        hand_str = " ".join(_format_card(c, i) for i, c in enumerate(game.hand))
        lines.append(f"HAND ({len(game.hand)}): {hand_str}")
        best_comb, best_sc = None, 0.0
        if include_top_plays and blind is not None:
            tp_lines, best_comb, best_sc = _top_plays_summary(
                game, max(0, int(blind.chips - game.chips)), played_this_round=played_set
            )
            lines.extend(tp_lines)
        j_tip = _joker_order_hint(game, best_comb, best_sc)
        if j_tip:
            lines.append(j_tip)
        outs_s = _draw_outs_summary(game)
        if outs_s:
            lines.append(outs_s)
        lines.append(_deck_summary(game))

    elif phase == "shop":
        used_v = set(bv.get("used_vouchers") or [])
        cap_dollars = 100 if "v_money_tree" in used_v else (50 if "v_seed_money" in used_v else 25)
        cap_int = cap_dollars // 5
        interest = min(cap_int, max(0, int(game.dollars) // 5))
        lines.append(f"ECON: interest +${interest}/{cap_int} (${cap_dollars} cap)")
        shop_j = game.shop_jokers
        if shop_j:
            items = []
            for i, c in enumerate(shop_j):
                ed = f", {c.edition}" if c.edition else ""
                tip = center_tooltip(c.key)
                tip_s = f", {tip}" if tip else ""
                items.append(f"[{i}] {center_name(c.key)} (${c.cost}{ed}{tip_s})")
            lines.append("SHOP CARDS: " + "; ".join(items))
        else:
            lines.append("SHOP CARDS: empty")

        if game.shop_vouchers:
            v_items = []
            for i, c in enumerate(game.shop_vouchers):
                tip = center_tooltip(c.key)
                tip_s = f", {tip}" if tip else ""
                v_items.append(f"[{i}] {center_name(c.key)} (${c.cost}{tip_s})")
            lines.append("VOUCHERS: " + "; ".join(v_items))

        if game.shop_boosters:
            p_items = [f"[{i}] {center_name(c.key)} (${c.cost})" for i, c in enumerate(game.shop_boosters)]
            lines.append("BOOSTERS: " + "; ".join(p_items))

    elif phase == "pack_opening":
        p_cards = game.pack_cards
        if p_cards:
            p_items = []
            for i, c in enumerate(p_cards):
                if c.key == "c_base" or (c.rank and c.suit and c.key.startswith("m_")):
                    p_items.append(_format_card(c, i))
                else:
                    ed = f" ({c.edition})" if c.edition else ""
                    tip = center_tooltip(c.key)
                    tip_s = f" [{tip}]" if tip else ""
                    p_items.append(f"[{i}] {center_name(c.key)}{ed}{tip_s}")
            lines.append("PACK OPTIONS: " + "; ".join(p_items))
        if game.hand:
            hand_str = " ".join(_format_card(c, i) for i, c in enumerate(game.hand))
            lines.append(f"HAND ({len(game.hand)}): {hand_str}")

    if include_legal_hint:
        legal = game.legal_actions()
        hints = _summarize_legal_tools(legal)
        lines.append(f"LEGAL TOOLS: {hints}")

    return "\n".join(lines)


def _summarize_legal_tools(legal_actions: list[Any]) -> str:
    tools: list[str] = []
    seen: set[str] = set()
    for a in legal_actions:
        if isinstance(a, act.SelectBlind):
            t = "select_blind"
        elif isinstance(a, act.SkipBlind):
            t = "skip_blind"
        elif isinstance(a, act.RerollBoss):
            t = "reroll_boss"
        elif isinstance(a, act.PlayHand):
            t = "play_hand"
        elif isinstance(a, act.Discard):
            t = "discard"
        elif isinstance(a, act.BuyCard):
            t = f"buy_card({a.shop_index})"
        elif isinstance(a, act.BuyAndUse):
            t = f"buy_and_use({a.shop_index})"
        elif isinstance(a, act.OpenBooster):
            t = f"open_booster({a.card_index})"
        elif isinstance(a, act.RedeemVoucher):
            t = f"redeem_voucher({a.card_index})"
        elif isinstance(a, act.Reroll):
            t = "reroll"
        elif isinstance(a, act.NextRound):
            t = "next_round"
        elif isinstance(a, act.PickPackCard):
            t = f"pick_pack({a.card_index})"
        elif isinstance(a, act.SkipPack):
            t = "skip_pack"
        elif isinstance(a, act.SellCard):
            t = f"sell_card({a.area},{a.card_index})"
        elif isinstance(a, act.UseConsumable):
            t = f"use_consumable({a.card_index})"
        elif isinstance(a, (act.SwapJokersLeft, act.SwapJokersRight)):
            t = "swap_joker"
        else:
            continue
        if t not in seen:
            seen.add(t)
            tools.append(t)
    return ", ".join(tools)


@dataclass
class ParseResult:
    format_ok: bool
    tool_exists: bool
    legal_ok: bool
    action: Any | None
    tool_name: str | None
    error_type: str | None
    error_msg: str | None


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_JSON_OBJ_RE = re.compile(r"\{[^{}]*\"name\"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)

VALID_TOOL_NAMES = {
    "select_blind",
    "skip_blind",
    "reroll_boss",
    "play_hand",
    "discard",
    "buy_card",
    "buy_and_use",
    "open_booster",
    "redeem_voucher",
    "reroll",
    "next_round",
    "pick_pack",
    "skip_pack",
    "sell_card",
    "use_consumable",
    "swap_joker",
}


def _strip_think(text: str) -> str:
    # Remove completed or unclosed <think>...</think> reasoning blocks before parsing
    if "</think>" in text:
        return text.split("</think>", 1)[1]
    return text


def _extract_json_call(text: str) -> tuple[dict[str, Any] | None, bool, str | None]:
    cleaned = _strip_think(text).strip()
    m = _TOOL_CALL_RE.search(cleaned)
    strict_tag = m is not None
    raw = m.group(1) if m else None
    if raw is None:
        m2 = _JSON_OBJ_RE.search(cleaned)
        if m2 is None:
            return None, False, "no_tool_call"
        raw = m2.group(0)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None, False, "bad_json"
    if not isinstance(obj, dict) or "name" not in obj:
        return None, False, "bad_schema"
    return obj, strict_tag, None


def _to_int_tuple(val: Any) -> tuple[int, ...] | None:
    if val is None:
        return None
    if not isinstance(val, list):
        return None
    out: list[int] = []
    for x in val:
        if isinstance(x, bool) or not isinstance(x, int):
            return None
        out.append(x)
    return tuple(out)


def _validate_and_build(
    name: str, args: dict[str, Any], game: Game
) -> tuple[Any | None, str | None, str | None]:
    legal = game.legal_actions()

    if name == "select_blind":
        a = act.SelectBlind()
        return (a, None, None) if a in legal else (None, "illegal_action", "select_blind not legal")

    if name == "skip_blind":
        a = act.SkipBlind()
        return (a, None, None) if a in legal else (None, "illegal_action", "skip_blind not legal")

    if name == "reroll_boss":
        a = act.RerollBoss()
        return (a, None, None) if a in legal else (None, "illegal_action", "reroll_boss not legal")

    if name in ("play_hand", "discard"):
        cls = act.PlayHand if name == "play_hand" else act.Discard
        if not any(isinstance(x, cls) for x in legal):
            return None, "illegal_action", f"{name} not legal in current state"
        cards = _to_int_tuple(args.get("cards"))
        if cards is None or len(cards) < 1 or len(cards) > 5:
            return None, "bad_args", f"{name} requires 1..5 integer card indices"
        n_hand = len(game.hand)
        if len(set(cards)) != len(cards) or any(i < 0 or i >= n_hand for i in cards):
            return None, "bad_args", f"card indices out of range 0..{n_hand - 1} or duplicated"
        # Check Cerulean Bell forced card if any
        for i, c in enumerate(game.hand):
            ab = getattr(c, "ability", None)
            if ab and ab.get("forced_selection") and i not in cards:
                return None, "illegal_action", f"forced card {i} must be included"
        a = cls(card_indices=cards)
        # Dry-check on a clone so we guarantee 100% legality
        try:
            test_g = game.clone()
            test_g.step(a)
        except Exception as exc:
            return None, "illegal_action", f"engine rejected {name}: {exc}"
        return a, None, None

    if name == "buy_card":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "buy_card requires int index"
        a = act.BuyCard(shop_index=idx)
        return (a, None, None) if a in legal else (None, "illegal_action", f"buy_card({idx}) not legal")

    if name == "buy_and_use":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "buy_and_use requires int index"
        targets = _to_int_tuple(args.get("targets"))
        if not game.hand:
            targets = None
        a = act.BuyAndUse(shop_index=idx, target_indices=targets)
        if any(isinstance(x, act.BuyAndUse) and x.shop_index == idx for x in legal):
            try:
                game.clone().step(a)
                return a, None, None
            except Exception as exc:
                return None, "illegal_action", f"engine rejected buy_and_use: {exc}"
        return None, "illegal_action", f"buy_and_use({idx}) not legal"

    if name == "open_booster":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "open_booster requires int index"
        a = act.OpenBooster(card_index=idx)
        return (a, None, None) if a in legal else (None, "illegal_action", f"open_booster({idx}) not legal")

    if name == "redeem_voucher":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "redeem_voucher requires int index"
        a = act.RedeemVoucher(card_index=idx)
        return (a, None, None) if a in legal else (None, "illegal_action", f"redeem_voucher({idx}) not legal")

    if name == "reroll":
        a = act.Reroll()
        return (a, None, None) if a in legal else (None, "illegal_action", "reroll not legal")

    if name == "next_round":
        a = act.NextRound()
        return (a, None, None) if a in legal else (None, "illegal_action", "next_round not legal")

    if name == "skip_pack":
        a = act.SkipPack()
        return (a, None, None) if a in legal else (None, "illegal_action", "skip_pack not legal")

    if name == "pick_pack":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "pick_pack requires int index"
        targets = _to_int_tuple(args.get("targets"))
        if not game.hand:
            targets = None
        a = act.PickPackCard(card_index=idx, target_indices=targets)
        if any(isinstance(x, act.PickPackCard) and x.card_index == idx for x in legal):
            try:
                game.clone().step(a)
                return a, None, None
            except Exception as exc:
                return None, "illegal_action", f"engine rejected pick_pack: {exc}"
        return None, "illegal_action", f"pick_pack({idx}) not legal"

    if name == "sell_card":
        area = args.get("area")
        idx = args.get("index")
        if area not in ("jokers", "consumables") or isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "sell_card requires area ('jokers'|'consumables') and int index"
        a = act.SellCard(area=area, card_index=idx)
        return (a, None, None) if a in legal else (None, "illegal_action", f"sell_card({area},{idx}) not legal")

    if name == "use_consumable":
        idx = args.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None, "bad_args", "use_consumable requires int index"
        targets = _to_int_tuple(args.get("targets"))
        if not game.hand:
            targets = None
        a = act.UseConsumable(card_index=idx, target_indices=targets)
        if any(isinstance(x, act.UseConsumable) and x.card_index == idx for x in legal):
            try:
                game.clone().step(a)
                return a, None, None
            except Exception as exc:
                return None, "illegal_action", f"engine rejected use_consumable: {exc}"
        return None, "illegal_action", f"use_consumable({idx}) not legal"

    if name == "swap_joker":
        idx = args.get("index")
        direction = args.get("direction")
        if isinstance(idx, bool) or not isinstance(idx, int) or direction not in ("left", "right"):
            return None, "bad_args", "swap_joker requires int index and direction ('left'|'right')"
        a = act.SwapJokersLeft(idx=idx) if direction == "left" else act.SwapJokersRight(idx=idx)
        return (a, None, None) if a in legal else (None, "illegal_action", f"swap_joker({idx},{direction}) not legal")

    return None, "unknown_tool", f"unknown tool {name}"


def parse_action(text: str, game: Game) -> ParseResult:
    """Parse LLM output into a verified legal Jackdaw action with detailed diagnostics."""
    obj, strict_tag, err = _extract_json_call(text)
    if obj is None:
        return ParseResult(
            format_ok=False,
            tool_exists=False,
            legal_ok=False,
            action=None,
            tool_name=None,
            error_type=err,
            error_msg=f"Failed to parse tool call ({err})",
        )

    name = str(obj.get("name", "")).strip()
    args = obj.get("arguments", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return ParseResult(
            format_ok=strict_tag,
            tool_exists=name in VALID_TOOL_NAMES,
            legal_ok=False,
            action=None,
            tool_name=name,
            error_type="bad_args",
            error_msg="arguments must be a JSON object",
        )

    if name not in VALID_TOOL_NAMES:
        return ParseResult(
            format_ok=strict_tag,
            tool_exists=False,
            legal_ok=False,
            action=None,
            tool_name=name,
            error_type="unknown_tool",
            error_msg=f"Unknown tool: {name}",
        )

    action, err_type, err_msg = _validate_and_build(name, args, game)
    return ParseResult(
        format_ok=strict_tag,
        tool_exists=True,
        legal_ok=action is not None,
        action=action,
        tool_name=name,
        error_type=err_type,
        error_msg=err_msg,
    )


def auto_advance_trivial(game: Game) -> None:
    """Step through mandatory zero-choice states (CashOut in round_eval, or 1-legal-action Boss select_blind)."""
    for _ in range(10):
        if game.phase == "round_eval":
            legal = game.legal_actions()
            if act.CashOut() in legal:
                game.step(act.CashOut())
                continue
        elif game.phase == "blind_select":
            legal = game.legal_actions()
            if len(legal) == 1:
                game.step(legal[0])
                continue
        break
