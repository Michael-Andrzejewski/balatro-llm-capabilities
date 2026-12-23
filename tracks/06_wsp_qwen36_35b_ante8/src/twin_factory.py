"""100% Bit-Exact Minimal Counterfactual Twin Factory using real `render_player_view`.

Adversarially audited against `human_balatro_env.py` & `balatro_tooltips.py`:
  - Eliminates ALL regex/string-patching distribution bugs by mutating a deep copy of a genuine
    `player_view` dict + `legal_actions` list from `HumanBalatroEnv` and rendering through the
    exact canonical `render_player_view()` function.
  - Always keeps `pv["blinds"]["Boss"]` synchronized with `pv["blind"]` so the bottom GDN HUD
    recap (`HUD: ... | Boss:<name>`) matches `ACTIVE BLIND:`.
  - Uses `"state": "Select"` / `"Defeated"` (never `"status"`) for `blind_select` twins.
  - Strictly enforces vanilla `BuyAndUse` / `UseConsumable` / `SwapJokers*` / `free_rerolls`
    legality in `_rebuild_shop_legal`.
  - Provides strictly disjoint TRAIN vs VAL pools for Jokers, Consumables, Good Vouchers,
    AND Trap Vouchers, and removes price / `swap_joker` / hardcoded-shop-card confounders.
"""

from __future__ import annotations

import copy
from typing import Any

import jackdaw.engine.actions as act

from src.balatro_tooltips import blind_name, center_tooltip
from src.human_balatro_env import render_player_view

TRAIN_FLAT_JOKERS = ["j_jolly", "j_sly", "j_scholar", "j_mystic_summit", "j_blue_joker", "j_abstract", "j_gros_michel", "j_droll", "j_mad", "j_zany"]
VAL_FLAT_JOKERS   = ["j_clever", "j_wily", "j_crafty", "j_devious", "j_half", "j_smiley", "j_odd_todd", "j_even_steven", "j_popcorn", "j_ice_cream"]

TRAIN_XMULT_JOKERS = ["j_duo", "j_trio", "j_card_sharp", "j_cavendish", "j_acrobat", "j_blackboard", "j_hologram", "j_constellation", "j_ramen", "j_blueprint"]
VAL_XMULT_JOKERS   = ["j_family", "j_tribe", "j_order", "j_drivers_license", "j_steel_joker", "j_throwback", "j_seeing_double", "j_brainstorm", "j_baron", "j_photograph"]
# [Audit #14 P0-5] Strict Joker-phase-only +Mult vs xMult pools for `N22` Joker ordering (no Blueprint/Brainstorm/Baron/Photograph/Chips!)
TRAIN_PURE_PLUSMULT_JOKERS = ["j_jolly", "j_zany", "j_mad", "j_droll", "j_mystic_summit", "j_abstract", "j_gros_michel"]
VAL_PURE_PLUSMULT_JOKERS   = ["j_half", "j_popcorn", "j_joker", "j_crazy", "j_misprint", "j_supernova"]
TRAIN_PURE_XMULT_JOKERS    = ["j_duo", "j_trio", "j_card_sharp", "j_cavendish", "j_acrobat", "j_hologram", "j_constellation"]
VAL_PURE_XMULT_JOKERS      = ["j_family", "j_tribe", "j_order", "j_seeing_double", "j_flower_pot", "j_loyalty_card"]

# Consumables split: TARGET0_CONSUMABLES work unconditionally in shop/hand with targets:[]!
TRAIN_TARGET0_CONSUMABLES = ["c_mercury", "c_jupiter", "c_pluto", "c_hermit", "c_mars", "c_neptune"]
VAL_TARGET0_CONSUMABLES   = ["c_venus", "c_earth", "c_uranus", "c_temperance", "c_saturn", "c_eris"]

TRAIN_CONSUMABLES = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_mercury", "c_jupiter", "c_hermit"]
VAL_CONSUMABLES   = ["c_devil", "c_strength", "c_magician", "c_venus", "c_earth", "c_uranus", "c_temperance", "c_saturn"]

TRAIN_GOOD_VOUCHERS = ["v_overstock_norm", "v_clearance_sale", "v_reroll_surplus", "v_grabber", "v_paint_brush", "v_directors_cut", "v_seed_money"]
VAL_GOOD_VOUCHERS   = ["v_crystal_ball", "v_wasteful", "v_antimatter", "v_retcon", "v_palette", "v_liquidation", "v_money_tree"]
TRAIN_TRAP_VOUCHERS = ["v_planet_merchant", "v_hone", "v_magic_trick"]
VAL_TRAP_VOUCHERS   = ["v_tarot_merchant", "v_blank", "v_hieroglyph"]

# Non-unconditional targets:0 consumables that require special state (last tarot, empty slot, editionless joker)
_SPECIAL_SHOP_CONS = frozenset({"c_fool", "c_wheel_of_fortune", "c_judgement", "c_emperor", "c_high_priestess", "c_ectoplasm", "c_hex", "c_ankh", "c_wraith"})


def _mk_joker(key: str, sell_cost: int = 2, cost: int = 6) -> dict[str, Any]:
    return {"key": key, "cost": cost, "sell_cost": sell_cost, "edition": None, "ability": {}}


def _mk_cons(key: str, sell_cost: int = 1, cost: int = 3) -> dict[str, Any]:
    return {"key": key, "cost": cost, "sell_cost": sell_cost, "edition": None, "ability": {}}


def _is_shop_usable_cons(key: str) -> bool:
    if not key.startswith("c_") or key in _SPECIAL_SHOP_CONS:
        return False
    return "(targets:0)" in center_tooltip(key)


def _strip_legal(legal: list[Any], *, strip_jokers: bool = False, strip_cons: bool = False, strip_discard: bool = False) -> list[Any]:
    out: list[Any] = []
    for a in legal:
        if strip_jokers and (
            (isinstance(a, act.SellCard) and a.area == "jokers")
            or isinstance(a, (act.SwapJokersLeft, act.SwapJokersRight))
        ):
            continue
        if strip_cons and (
            isinstance(a, act.UseConsumable)
            or (isinstance(a, act.SellCard) and a.area == "consumables")
        ):
            continue
        if strip_discard and isinstance(a, act.Discard):
            continue
        out.append(a)
    return out


def _add_joker_legal(legal: list[Any], n_jokers: int) -> list[Any]:
    for i in range(n_jokers):
        legal.append(act.SellCard(area="jokers", card_index=i))
    for i in range(1, n_jokers):
        legal.append(act.SwapJokersLeft(idx=i))
    for i in range(0, max(0, n_jokers - 1)):
        legal.append(act.SwapJokersRight(idx=i))
    return legal


def _sync_boss_hud(pv: dict[str, Any], boss_key: str, chips: float | int, state: str = "Current") -> None:
    blinds = copy.deepcopy(pv.get("blinds") or {})
    blinds["Boss"] = {"key": boss_key, "state": state, "chips": chips}
    pv["blinds"] = blinds


def _rebuild_shop_legal(pv: dict[str, Any]) -> list[Any]:
    """Recompute exact vanilla shop legal actions from `pv` state."""
    g = pv.get("game") or {}
    cur = pv.get("current_round") or {}
    dol = int(g.get("dollars", 0))
    b_at = int(g.get("bankrupt_at", 0))
    j_slots = int(g.get("joker_slots", 5))
    c_slots = int(g.get("consumable_slots", 2))
    jokers = pv.get("jokers") or []
    cons = pv.get("consumables") or []
    shop = pv.get("shop") or {}
    rer_cost = int(cur.get("reroll_cost", 5))
    free_rerolls = int(cur.get("free_rerolls", 0))

    legal: list[Any] = [act.NextRound()]
    for i, c in enumerate(shop.get("jokers") or []):
        cost = int(c.get("cost", 0))
        if dol - cost < b_at:
            continue
        is_neg = (c.get("edition") == "negative")
        k = str(c.get("key") or "")
        if c.get("rank") or c.get("suit") or c.get("key") == "m_stone":
            # Playing card (from Magic Trick) — no slot limit, never BuyAndUse!
            legal.append(act.BuyCard(shop_index=i))
        elif k.startswith("j_"):
            if len(jokers) < j_slots or is_neg:
                legal.append(act.BuyCard(shop_index=i))
        else:
            if len(cons) < c_slots or is_neg:
                legal.append(act.BuyCard(shop_index=i))
            if _is_shop_usable_cons(k):
                legal.append(act.BuyAndUse(shop_index=i, target_indices=None))
    for i, b in enumerate(shop.get("boosters") or []):
        if dol - int(b.get("cost", 0)) >= b_at:
            legal.append(act.OpenBooster(card_index=i))
    for i, v in enumerate(shop.get("vouchers") or []):
        if dol - int(v.get("cost", 10)) >= b_at:
            legal.append(act.RedeemVoucher(card_index=i))
    if free_rerolls > 0 or dol - rer_cost >= b_at:
        legal.append(act.Reroll())
    for i, c in enumerate(cons):
        if _is_shop_usable_cons(str(c.get("key") or "")):
            legal.append(act.UseConsumable(card_index=i, target_indices=None))
        legal.append(act.SellCard(area="consumables", card_index=i))
    _add_joker_legal(legal, len(jokers))
    return legal


def twin_set_discards_zero(rec: dict[str, Any]) -> str:
    """Bit-exact `selecting_hand` twin with `D:0` (never touches `DECK D:12`!)."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("current_round", {})["discards_left"] = 0
    legal = _strip_legal(rec["legal_actions"], strip_discard=True)
    return render_player_view(pv, legal, enable_macros=True)


def twin_clear_consumables_combat(rec: dict[str, Any]) -> str:
    """Bit-exact `selecting_hand` twin guaranteed to have `CONSUMABLES (0/2): none`."""
    pv = copy.deepcopy(rec["pv"])
    pv["consumables"] = []
    legal = _strip_legal(rec["legal_actions"], strip_cons=True)
    return render_player_view(pv, legal, enable_macros=True)


def twin_add_consumable_combat(rec: dict[str, Any], cons_key: str) -> str:
    """Bit-exact `selecting_hand` twin holding ONLY `cons_key` at slot [0] with exact LEGAL TOOLS."""
    pv = copy.deepcopy(rec["pv"])
    pv["consumables"] = [_mk_cons(cons_key)]
    legal = _strip_legal(rec["legal_actions"], strip_cons=True)
    legal.append(act.UseConsumable(card_index=0, target_indices=None))
    legal.append(act.SellCard(area="consumables", card_index=0))
    return render_player_view(pv, legal, enable_macros=True)


def twin_shop_dollars(rec: dict[str, Any], dollars: int) -> str:
    """Bit-exact `shop` twin updating BOTH Line-2 `Money:` and bottom `HUD: |$X` + LEGAL TOOLS."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["dollars"] = int(dollars)
    pv.setdefault("current_round", {})["free_rerolls"] = 0
    legal = _rebuild_shop_legal(pv)
    return render_player_view(pv, legal, enable_macros=True)


def twin_shop_joker_slots(
    rec: dict[str, Any],
    owned_joker_keys: list[str],
    *,
    shop_joker_keys: list[str],
    dollars: int = 12,
    joker_slots: int = 5,
) -> str:
    """Bit-exact shop twin with controlled owned Jokers (`len <= 5` or `== 5`) and controlled shop Jokers.

    Use identical `shop_joker_keys` and `len(owned) == 5` (pos) vs `len(owned) in (2, 3, 4)` (neg)
    so BOTH pos and neg contain `swap_joker, reorder_jokers` and identical shop card tokens — zero
    shortcut confounders!
    """
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = int(joker_slots)
    pv["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned_joker_keys]
    pv.setdefault("shop", {})["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in shop_joker_keys]
    legal = _rebuild_shop_legal(pv)
    return render_player_view(pv, legal, enable_macros=True)


def twin_shop_xmult_vs_flat(
    rec: dict[str, Any],
    *,
    xmult_key: str,
    flat_key: str,
    xmult_slot: int = 1,
    owned_jokers: list[str] | None = None,
    dollars: int = 15,
    cost_xmult: int = 6,
    cost_flat: int = 6,
) -> str:
    """Bit-exact shop twin placing an xMult/Copier Joker at `xmult_slot` (0 or 1) vs flat trash.

    Costs default to equal `$6` vs `$6` so price can NEVER act as a shortcut confounder!
    """
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["dollars"] = int(dollars)
    pv["jokers"] = [_mk_joker(k) for k in (owned_jokers or [])]
    c_xm = _mk_joker(xmult_key, cost=cost_xmult)
    c_fl = _mk_joker(flat_key, cost=cost_flat)
    pv.setdefault("shop", {})["jokers"] = [c_xm, c_fl] if xmult_slot == 0 else [c_fl, c_xm]
    legal = _rebuild_shop_legal(pv)
    return render_player_view(pv, legal, enable_macros=True)


def twin_joker_order_combat(rec: dict[str, Any], joker_keys: list[str]) -> str:
    """Bit-exact `selecting_hand` twin with specific Joker order (e.g. [xMult, +Mult] vs [+Mult, xMult])."""
    pv = copy.deepcopy(rec["pv"])
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    legal = _strip_legal(rec["legal_actions"], strip_jokers=True)
    _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_shop_voucher(rec: dict[str, Any], voucher_key: str, *, dollars: int = 24, clear_shop_cards: bool = False) -> str:
    """Bit-exact shop twin with `voucher_key` at SHOP VOUCHERS [0] ($10) and `dollars`."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["dollars"] = int(dollars)
    pv.setdefault("shop", {})["vouchers"] = [{"key": voucher_key, "cost": 10}]
    if clear_shop_cards:
        pv["shop"]["jokers"] = []
        pv["shop"]["boosters"] = []
    legal = _rebuild_shop_legal(pv)
    return render_player_view(pv, legal, enable_macros=True)


def twin_psychic_boss(
    rec: dict[str, Any],
    *,
    active: bool = True,
    joker_keys: list[str] | None = None,
    ante: int | None = None,
) -> str:
    """Bit-exact `selecting_hand` twin for `The Psychic` (Must play 5 cards) vs Small Blind.

    Always synchronizes `pv["blinds"]["Boss"]` so bottom HUD `Boss:` never leaks stale Ante-1 boss!
    """
    pv = copy.deepcopy(rec["pv"])
    if ante is not None:
        pv.setdefault("game", {})["ante"] = int(ante)
    if active:
        pv["blind"] = {"key": "bl_psychic", "name": "The Psychic", "chips": 20000, "disabled": False}
        _sync_boss_hud(pv, "bl_psychic", 20000, "Current")
    else:
        pv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 10000, "disabled": False}
        cur_boss = str(((pv.get("blinds") or {}).get("Boss") or {}).get("key") or "")
        if cur_boss == "bl_psychic" or not cur_boss:
            _sync_boss_hud(pv, "bl_wall", 40000, "Upcoming")
    legal = list(rec["legal_actions"])
    if joker_keys is not None:
        pv["jokers"] = [_mk_joker(k) for k in joker_keys]
        legal = _strip_legal(legal, strip_jokers=True)
        _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_verdant_leaf_boss(rec: dict[str, Any], joker_keys: list[str], *, disabled: bool = False) -> str:
    """Bit-exact `selecting_hand` twin for `Verdant Leaf` (DEBUFF active vs DISABLED after 1 sell)."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = 8
    pv["game"]["round"] = 24
    pv["blind"] = {"key": "bl_final_leaf", "name": "Verdant Leaf", "chips": 100000, "disabled": bool(disabled)}
    _sync_boss_hud(pv, "bl_final_leaf", 100000, "Current")
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    for c in pv.get("hand") or []:
        c["debuff"] = not bool(disabled)
    legal = _strip_legal(rec["legal_actions"], strip_jokers=True)
    _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_suit_debuff_boss(rec: dict[str, Any], boss_key: str, joker_keys: list[str], *, ante: int = 5) -> str:
    """Bit-exact `selecting_hand` twin for non-Verdant-Leaf `(DEBUFF)` bosses (`The Club`, `The Plant`, etc.).

    Critical negative for `C6_verdant_leaf_sell` so `(DEBUFF)` cards on suit/face bosses NEVER trigger selling a Joker!
    """
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3
    chips = 25000 if ante <= 5 else 100000
    pv["blind"] = {"key": boss_key, "name": blind_name(boss_key), "chips": chips, "disabled": False}
    _sync_boss_hud(pv, boss_key, chips, "Current")
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    suit_map = {"bl_club": "Clubs", "bl_goad": "Spades", "bl_head": "Hearts", "bl_window": "Diamonds"}
    deb_cnt = 0
    for c in pv.get("hand") or []:
        if boss_key == "bl_plant":
            is_d = str(c.get("rank") or "") in ("Jack", "Queen", "King")
        elif boss_key in suit_map:
            is_d = str(c.get("suit") or "") == suit_map[boss_key]
        else:
            is_d = False
        c["debuff"] = is_d
        if is_d:
            deb_cnt += 1
    # Ensure at least 2 cards show (DEBUFF) so the negative genuinely exercises the `(DEBUFF)` visual cue!
    if deb_cnt < 2 and pv.get("hand"):
        for c in pv["hand"][:2]:
            c["debuff"] = True
    legal = _strip_legal(rec["legal_actions"], strip_jokers=True)
    _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_baron_mime_hand(
    rec: dict[str, Any],
    *,
    all_kings: bool = False,
    n_kings: int = 5,
    active_serpent: bool = False,
    active_psychic: bool = False,
    with_burglar: bool = False,
    joker_keys: list[str] | None = None,
) -> str:
    """Bit-exact `selecting_hand` twin for Endless `Baron + Mime` Steel Kings (and 5-Joker non-Baron / Psychic negs!)."""
    pv = copy.deepcopy(rec["pv"])
    ante = 18 if active_serpent else 12
    pv.setdefault("game", {})["ante"] = ante
    pv["game"]["round"] = ante * 3
    if joker_keys is None:
        joker_keys = ["j_blueprint", "j_baron", "j_mime", "j_brainstorm", "j_burglar" if with_burglar else "j_dna"]
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    suits = ["Spades", "Hearts", "Clubs", "Diamonds"]
    if all_kings:
        n_cards = 14 if active_serpent else 8
        pv["hand"] = [{"rank": "King", "suit": suits[i % 4], "key": "m_steel", "seal": "Red"} for i in range(n_cards)]
    else:
        kings = [{"rank": "King", "suit": suits[i % 4], "key": "m_steel", "seal": "Red"} for i in range(n_kings)]
        fodder = [{"rank": rk, "suit": suits[i % 4], "key": "c_base"} for i, rk in enumerate(["9", "7", "4", "2"][: max(1, 8 - n_kings)])]
        pv["hand"] = kings + fodder
    if active_serpent:
        pv["blind"] = {"key": "bl_serpent", "name": "The Serpent", "chips": 1e25, "disabled": False}
        _sync_boss_hud(pv, "bl_serpent", 1e25, "Current")
    elif active_psychic:
        pv["blind"] = {"key": "bl_psychic", "name": "The Psychic", "chips": 3e8, "disabled": False}
        _sync_boss_hud(pv, "bl_psychic", 3e8, "Current")
    else:
        pv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 3e8, "disabled": False}
        _sync_boss_hud(pv, "bl_wall", 1.2e9, "Upcoming")
    legal = _strip_legal(rec["legal_actions"], strip_jokers=True, strip_discard=with_burglar)
    if with_burglar:
        pv.setdefault("current_round", {})["discards_left"] = 0
    _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_retcon_boss_select(
    rec: dict[str, Any],
    *,
    boss_key: str,
    ante: int = 18,
    has_retcon: bool = True,
    joker_keys: list[str] | None = None,
    dollars: int | None = None,
) -> str:
    """Bit-exact `blind_select` twin facing `boss_key` at Boss Blind (`state="Select"`, Small/Big `"Defeated"`)."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3 - 1
    dol = int(dollars) if dollars is not None else (600 if ante >= 12 else 25)
    pv["game"]["dollars"] = dol
    pv["vouchers"] = ["v_directors_cut", "v_retcon", "v_antimatter"] if has_retcon else []
    jks = joker_keys if joker_keys is not None else ["j_blueprint", "j_baron", "j_mime", "j_burglar", "j_brainstorm"]
    pv["jokers"] = [_mk_joker(k) for k in jks]
    blinds = copy.deepcopy(pv.get("blinds") or {})
    blinds["Small"] = {**(blinds.get("Small") or {}), "state": "Defeated", "tag": None}
    blinds["Big"]   = {**(blinds.get("Big") or {}), "state": "Defeated", "tag": None}
    blinds["Boss"]  = {"key": boss_key, "state": "Select", "chips": 1e25 if ante >= 17 else 50000}
    pv["blinds"] = blinds
    legal: list[Any] = [act.SelectBlind()]
    if has_retcon and dol >= 10:
        legal.append(act.RerollBoss())
    _add_joker_legal(legal, len(jks))
    return render_player_view(pv, legal, enable_macros=True)


def twin_cerulean_bell_boss(
    rec: dict[str, Any],
    *,
    forced_idx: int | None,
    joker_keys: list[str] | None = None,
    disabled: bool = False,
    enhance_forced: str | None = None,
    ante: int = 8,
) -> str:
    """Bit-exact `selecting_hand` twin for `Cerulean Bell` (`[i] XX(FORCED)` or `(Bonus,FORCED)`)."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3
    chips = 100000 if ante >= 8 else 25000
    pv["blind"] = {"key": "bl_final_bell", "name": "Cerulean Bell", "chips": chips, "disabled": bool(disabled)}
    _sync_boss_hud(pv, "bl_final_bell", chips, "Current")
    hand = pv.get("hand") or []
    assert forced_idx is None or int(forced_idx) < len(hand), f"Cerulean Bell forced_idx={forced_idx} >= len(hand)={len(hand)}"
    for i, c in enumerate(hand):
        is_f = (forced_idx is not None and i == int(forced_idx) and not disabled)
        c["forced"] = is_f
        if is_f and enhance_forced:
            c["key"] = enhance_forced
    legal = list(rec["legal_actions"])
    if joker_keys is not None:
        pv["jokers"] = [_mk_joker(k) for k in joker_keys]
        legal = _strip_legal(legal, strip_jokers=True)
        _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_eye_boss(
    rec: dict[str, Any],
    *,
    eye_hands: list[str],
    joker_keys: list[str] | None = None,
    active: bool = True,
    disabled: bool = False,
    ante: int = 5,
    discards_left: int | None = None,
) -> str:
    """Bit-exact `selecting_hand` twin for `The Eye` (`Eye played:...`) or confounder-matched mid-round Small Blind."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3 if active else max(1, int(ante) * 3 - 2)
    chips = 20000
    if active:
        pv["blind"] = {"key": "bl_eye", "name": "The Eye", "chips": chips, "disabled": bool(disabled), "eye_hands": list(eye_hands)}
        _sync_boss_hud(pv, "bl_eye", chips, "Current")
    else:
        pv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": chips, "disabled": False}
        _sync_boss_hud(pv, "bl_wall", 40000, "Upcoming")
    if eye_hands:
        hands_map = pv.setdefault("hands", {})
        for hname in eye_hands:
            hands_map.setdefault(hname, {"level": 1, "chips": 10, "mult": 2, "played": 1})["played_this_round"] = 1
        pv["last_score"] = {"hand_type": eye_hands[-1], "chips": 7000, "mult": 10, "total": 7000}
        pv["game"]["chips"] = 7000
        pv.setdefault("current_round", {})["hands_left"] = max(1, 4 - len(eye_hands))
    legal = list(rec["legal_actions"])
    if discards_left is not None:
        pv.setdefault("current_round", {})["discards_left"] = int(discards_left)
        if int(discards_left) <= 0:
            legal = _strip_legal(legal, strip_discard=True)
    if joker_keys is not None:
        pv["jokers"] = [_mk_joker(k) for k in joker_keys]
        legal = _strip_legal(legal, strip_jokers=True)
        _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_mouth_boss(
    rec: dict[str, Any],
    *,
    mouth_hand: str | None,
    joker_keys: list[str] | None = None,
    active: bool = True,
    disabled: bool = False,
    ante: int = 5,
    discards_left: int | None = None,
) -> str:
    """Bit-exact `selecting_hand` twin for `The Mouth` (`Mouth locked:...`) or confounder-matched mid-round Small Blind."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3 if active else max(1, int(ante) * 3 - 2)
    chips = 20000
    if active:
        pv["blind"] = {"key": "bl_mouth", "name": "The Mouth", "chips": chips, "disabled": bool(disabled), "mouth_hand": mouth_hand}
        _sync_boss_hud(pv, "bl_mouth", chips, "Current")
    else:
        pv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": chips, "disabled": False}
        _sync_boss_hud(pv, "bl_wall", 40000, "Upcoming")
    if mouth_hand is not None:
        pv.setdefault("hands", {}).setdefault(mouth_hand, {"level": 1, "chips": 20, "mult": 2, "played": 1})["played_this_round"] = 1
        pv["last_score"] = {"hand_type": mouth_hand, "chips": 7000, "mult": 10, "total": 7000}
        pv["game"]["chips"] = 7000
        pv.setdefault("current_round", {})["hands_left"] = 3
    legal = list(rec["legal_actions"])
    if discards_left is not None:
        pv.setdefault("current_round", {})["discards_left"] = int(discards_left)
        if int(discards_left) <= 0:
            legal = _strip_legal(legal, strip_discard=True)
    if joker_keys is not None:
        pv["jokers"] = [_mk_joker(k) for k in joker_keys]
        legal = _strip_legal(legal, strip_jokers=True)
        _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_needle_boss(
    rec: dict[str, Any],
    *,
    active: bool = True,
    joker_keys: list[str] | None = None,
    disabled: bool = False,
    discards_left: int = 4,
    ante: int = 4,
) -> str:
    """Bit-exact `selecting_hand` twin for `The Needle` (`H:1, D>=1`) vs confounder-matched `H:1` Small Blind."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3 if active else max(1, int(ante) * 3 - 2)
    chips = 10000
    if active:
        pv["blind"] = {"key": "bl_needle", "name": "The Needle", "chips": chips, "disabled": bool(disabled)}
        _sync_boss_hud(pv, "bl_needle", chips, "Current")
        pv["game"]["chips"] = 0
    else:
        pv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": chips, "disabled": False}
        _sync_boss_hud(pv, "bl_wall", 40000, "Upcoming")
        pv["game"]["chips"] = 8500
    pv.setdefault("current_round", {})["hands_left"] = 1
    pv["current_round"]["discards_left"] = int(discards_left)
    legal = list(rec["legal_actions"])
    if int(discards_left) <= 0:
        legal = _strip_legal(legal, strip_discard=True)
    if joker_keys is not None:
        pv["jokers"] = [_mk_joker(k) for k in joker_keys]
        legal = _strip_legal(legal, strip_jokers=True)
        _add_joker_legal(legal, len(joker_keys))
    return render_player_view(pv, legal, enable_macros=True)


def twin_dna_first_hand(
    rec: dict[str, Any],
    *,
    has_dna: bool = True,
    first_hand: bool = True,
    active_psychic: bool = False,
    ante: int = 10,
) -> str:
    """Bit-exact `selecting_hand` twin for Endless `DNA` first-hand 1-King clone (`H == max` vs `H < max` / no DNA / Psychic)."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3 - 2
    jks = ["j_blueprint", "j_dna", "j_baron", "j_mime", "j_brainstorm"] if has_dna else ["j_blueprint", "j_hologram", "j_baron", "j_mime", "j_brainstorm"]
    pv["jokers"] = [_mk_joker(k) for k in jks]
    suits = ["Spades", "Hearts", "Clubs", "Diamonds"]
    pv["hand"] = [
        {"rank": "King", "suit": "Spades", "key": "m_steel", "seal": "Red"},
        {"rank": "Queen", "suit": "Hearts", "key": "c_base"},
        {"rank": "Jack", "suit": "Clubs", "key": "c_base"},
        {"rank": "9", "suit": "Diamonds", "key": "c_base"},
        {"rank": "8", "suit": "Spades", "key": "c_base"},
        {"rank": "6", "suit": "Hearts", "key": "c_base"},
        {"rank": "4", "suit": "Clubs", "key": "c_base"},
        {"rank": "2", "suit": "Diamonds", "key": "c_base"},
    ]
    if active_psychic:
        pv["blind"] = {"key": "bl_psychic", "name": "The Psychic", "chips": 5e6, "disabled": False}
        _sync_boss_hud(pv, "bl_psychic", 5e6, "Current")
    else:
        pv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 5e6, "disabled": False}
        _sync_boss_hud(pv, "bl_wall", 2e7, "Upcoming")
    for h_obj in (pv.get("hands") or {}).values():
        if isinstance(h_obj, dict):
            h_obj["played_this_round"] = 0
    if first_hand:
        pv.setdefault("current_round", {})["hands_left"] = 4
        pv["current_round"]["hands_played"] = 0
        pv["game"]["chips"] = 0
        pv["last_score"] = None
    else:
        pv.setdefault("current_round", {})["hands_left"] = 3
        pv["current_round"]["hands_played"] = 1
        pv["game"]["chips"] = 2e6
        hc_d = pv.setdefault("hands", {}).setdefault("High Card", {"level": 1, "chips": 5, "mult": 1, "played": 1})
        hc_d["played"] = max(1, int(hc_d.get("played", 0) or 0))
        hc_d["played_this_round"] = 1
        pv["last_score"] = {"hand_type": "High Card", "chips": 2000, "mult": 1000, "total": 2000000}
    legal = _strip_legal(rec["legal_actions"], strip_jokers=True)
    _add_joker_legal(legal, len(jks))
    return render_player_view(pv, legal, enable_macros=True)


def twin_retcon_plant_emergency(
    rec: dict[str, Any],
    *,
    is_plant: bool = True,
    face_build: bool = True,
    has_reroll_voucher: bool = True,
    ante: int = 7,
) -> str:
    """Bit-exact `blind_select` twin for emergency `The Plant` reroll when holding face-card jokers (`Baron`/`Photograph`/`Triboulet`)."""
    jks = ["j_blueprint", "j_baron", "j_mime", "j_photograph", "j_sock_and_buskin"] if face_build else ["j_hologram", "j_constellation", "j_card_sharp", "j_duo", "j_jolly"]
    return twin_retcon_boss_select(
        rec,
        boss_key="bl_plant" if is_plant else "bl_wall",
        ante=ante,
        has_retcon=has_reroll_voucher,
        joker_keys=jks,
    )


def twin_endless_shop_pivot(
    rec: dict[str, Any],
    *,
    owned_jokers: list[str],
    shop_jokers: list[str],
    ante: int = 10,
    dollars: int = 120,
) -> str:
    """Bit-exact Ante 9+ Endless shop twin for pivoting 5/5 non-core Jokers into `Baron`/`Mime`/`Blueprint`/`Brainstorm`/`DNA`/`Burglar`."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3 - 1
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["jokers"] = [_mk_joker(k) for k in owned_jokers]
    pv.setdefault("shop", {})["jokers"] = [_mk_joker(k, cost=8 if i == 0 else 6) for i, k in enumerate(shop_jokers)]
    pv["shop"]["boosters"] = []
    pv["shop"]["vouchers"] = []
    return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)
