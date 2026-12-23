"""Clean, zero-leak 4-Suit Flush, Boss-Blind (`The Psychic`, `Verdant Leaf`, `The Needle`),
Joker-Order (`N22`), and Ante 4-8 Scaling (`N16_s0/s1`, `N_5of5_planet_celestial`) Twin Builders.

Strictly separates TRAIN and VAL rank-multisets & Jokers, preserves `pv["deck"]` untouched,
and eliminates every confounder caught by Audits #23 & #24!
"""

from __future__ import annotations

import copy
import random
from collections import Counter
from typing import Any

from src.human_balatro_env import render_player_view
from src.twin_factory import (
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    _strip_legal,
)

SUITS = ("Spades", "Hearts", "Clubs", "Diamonds")
SUIT_CH = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}
RANKS = ("Ace", "King", "Queen", "Jack", "10", "9", "8", "7", "6", "5", "4", "3", "2")
RANK_ORD = {rk: i for i, rk in enumerate(RANKS)}
RANK_CH = {"Ace": "A", "King": "K", "Queen": "Q", "Jack": "J"}

# [Audit #26 P0 FIX] Strictly Chips/Econ Jokers (ZERO +Mult!) for N22 padding so o_2x/o_bp are never misordered!
CHIPS_ECON_PAD_TRAIN = ["j_blue_joker", "j_sly", "j_golden", "j_cloud_9", "j_bull", "j_banner"]
CHIPS_ECON_PAD_VAL   = ["j_ice_cream", "j_wily", "j_clever", "j_odd_todd", "j_runner", "j_scary_face"]
# [Audit #26 + #29 P0 FIX] Strictly disjoint real-xMult VAL pool (removed X1.0 duds & TRAIN overlap cavendish/card_sharp!)
VAL_XMULT_CLEAN      = ["j_family", "j_tribe", "j_order", "j_seeing_double", "j_photograph", "j_flower_pot", "j_loyalty_card", "j_ancient"]


def hand_has_flush(pv: dict) -> str | None:
    """Return suit name if `pv['hand']` has >=5 cards of one suit, else None."""
    c = Counter(card["suit"] for card in (pv.get("hand") or []))
    for s in SUITS:
        if c[s] >= 5:
            return s
    return None


def make_suit_count_hand_obs(
    base_rec: dict,
    *,
    target_suit: str,
    n_target: int,
    seed_int: int,
    allow_pair: bool = True,
    force_other_flush: bool = False,
) -> tuple[str, dict, list, str]:
    """Create an authentic 8-card Balatro hand with exact `n_target` cards of `target_suit` (zero duplicate cards!)."""
    rng = random.Random(seed_int)
    other_suits = [s for s in SUITS if s != target_suit]
    pv = copy.deepcopy(base_rec["pv"])

    t_ranks = rng.sample(RANKS, n_target) if n_target > 0 else []
    cards: list[dict[str, Any]] = [{"rank": rk, "suit": target_suit, "key": "c_base"} for rk in t_ranks]
    used_per_suit: dict[str, set[str]] = {s: set() for s in other_suits}

    n_rem = 8 - n_target
    if force_other_flush and n_rem >= 5:
        other_fl_suit = other_suits[seed_int % 3]
        rem_other = [s for s in other_suits if s != other_fl_suit]
        fl_ranks = rng.sample(RANKS, 5)
        for rk in fl_ranks:
            cards.append({"rank": rk, "suit": other_fl_suit, "key": "c_base"})
            used_per_suit[other_fl_suit].add(rk)
        for _ in range(n_rem - 5):
            os_s = rng.choice(rem_other)
            rk_cands = [rk for rk in RANKS if rk not in used_per_suit[os_s]]
            rk = rng.choice(rk_cands or list(RANKS))
            cards.append({"rank": rk, "suit": os_s, "key": "c_base"})
            used_per_suit[os_s].add(rk)
    else:
        other_counts: Counter[str] = Counter()
        if allow_pair and t_ranks and (seed_int % 2 == 1) and n_rem >= 1:
            pair_rk = rng.choice(t_ranks)
            os_s = rng.choice(other_suits)
            cards.append({"rank": pair_rk, "suit": os_s, "key": "c_base"})
            used_per_suit[os_s].add(pair_rk)
            other_counts[os_s] += 1
            n_rem -= 1
        avail_ranks_no_pair = [rk for rk in RANKS if rk not in t_ranks]
        for _ in range(n_rem):
            cands = [s for s in other_suits if other_counts[s] < 4]
            os_s = rng.choice(cands)
            pool_rk = RANKS if allow_pair else (avail_ranks_no_pair or RANKS)
            rk_cands = [rk for rk in pool_rk if rk not in used_per_suit[os_s]]
            rk = rng.choice(rk_cands or list(RANKS))
            if not allow_pair and rk in avail_ranks_no_pair:
                avail_ranks_no_pair.remove(rk)
            cards.append({"rank": rk, "suit": os_s, "key": "c_base"})
            used_per_suit[os_s].add(rk)
            other_counts[os_s] += 1

    cards.sort(key=lambda c: (RANK_ORD[c["rank"]], SUITS.index(c["suit"])))
    pv["hand"] = cards
    obs = render_player_view(pv, list(base_rec["legal_actions"]), enable_macros=True)
    l1 = "Hand: " + ", ".join(f"{RANK_CH.get(c['rank'], c['rank'])}{SUIT_CH[c['suit']]}" for c in cards)
    return obs, pv, list(base_rec["legal_actions"]), l1


def make_psychic_boss_obs(
    base_rec: dict,
    *,
    is_psychic: bool,
    jokers: list[str],
    ante: int = 2,
    upcoming_psychic: bool = False,
) -> str:
    """Create `The Psychic` active vs non-Psychic (including Small/Big Blind with `Boss:The Psychic` in HUD!)."""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["jokers"] = [_mk_joker(k) for k in jokers]
    if is_psychic:
        pv["blind"] = {"key": "bl_psychic", "name": "The Psychic", "chips": 600 * ante, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_psychic", "name": "The Psychic", "state": "Current"})
    elif upcoming_psychic:
        # [Audit #24 FIX] Small/Big Blind while HUD bottom line STILL reads `Boss:The Psychic`!
        is_sb = (ante % 2 == 1)
        pv["blind"] = {"key": "bl_small" if is_sb else "bl_big", "name": "Small Blind" if is_sb else "Big Blind", "chips": 300 * ante, "boss": False, "disabled": False, "mult": 1, "dollars": 3}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_psychic", "name": "The Psychic", "state": "Upcoming"})
    else:
        boss_pool = [("bl_wall", "The Wall"), ("bl_club", "The Club"), ("bl_window", "The Window"), ("bl_manacle", "The Manacle")]
        b_key, b_nm = boss_pool[int(ante) % len(boss_pool)]
        pv["blind"] = {"key": b_key, "name": b_nm, "chips": 600 * ante, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": b_key, "name": b_nm, "state": "Current"})
    lg = _strip_legal(list(base_rec["legal_actions"]), strip_jokers=True)
    _add_joker_legal(lg, len(jokers))
    return render_player_view(pv, lg, enable_macros=True)


def make_verdant_leaf_obs(
    base_rec: dict,
    *,
    mode: str,  # "active" | "disabled" | "suit_boss" | "plant_pillar_a8" | "one_joker" | "zero_jokers"
    jokers: list[str],
    ante: int = 8,
) -> str:
    """Create `Verdant Leaf` active (>=2 Jokers) vs disabled vs Ante-8 high-debuff bosses vs 0-Joker guard!"""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    use_jks = [] if mode == "zero_jokers" else (jokers[:1] if mode == "one_joker" else jokers)
    pv["jokers"] = [_mk_joker(k) for k in use_jks]
    hand = copy.deepcopy(pv.get("hand") or [])
    if mode in ("active", "one_joker", "zero_jokers"):
        for c in hand:
            c["debuff"] = True
        pv["hand"] = hand
        pv["blind"] = {"key": "bl_final_leaf", "name": "Verdant Leaf", "chips": 100000, "boss": True, "disabled": False, "mult": 2, "dollars": 8}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Current"})
    elif mode == "disabled":
        for c in hand:
            c["debuff"] = False
        pv["hand"] = hand
        pv["blind"] = {"key": "bl_final_leaf", "name": "Verdant Leaf", "chips": 100000, "boss": True, "disabled": True, "mult": 2, "dollars": 8}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_final_leaf", "name": "Verdant Leaf", "state": "Current"})
    elif mode == "plant_pillar_a8":
        # [Audit #24 FIX] Ante 8 / 100k high-debuff non-Leaf boss so N_verdant_leaf_sell NEVER triggers on Plant/Pillar!
        for c in hand:
            c["debuff"] = True
        pv["hand"] = hand
        pv["blind"] = {"key": "bl_pillar", "name": "The Pillar", "chips": 100000, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_pillar", "name": "The Pillar", "state": "Current"})
    else:
        for c in hand:
            c["debuff"] = (c.get("suit") == "Diamonds")
        pv["hand"] = hand
        pv["blind"] = {"key": "bl_window", "name": "The Window", "chips": 100000, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_window", "name": "The Window", "state": "Current"})
    lg = _strip_legal(list(base_rec["legal_actions"]), strip_jokers=True)
    _add_joker_legal(lg, len(use_jks))
    return render_player_view(pv, lg, enable_macros=True)


def make_needle_boss_obs(base_rec: dict, *, is_needle: bool, disc_left: int, jokers: list[str], ante: int = 4) -> str:
    """Create `The Needle` (`H:1 D>=1`) vs matched `H:1` normal blind / `D=0` twin for `N_needle_dig`!"""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["jokers"] = [_mk_joker(k) for k in jokers]
    # [Audit #26 P0 FIX] Match `hands_left = 1` on BOTH pos and neg so `N_needle_dig` NEVER latches onto bare `H:1`!
    pv.setdefault("current_round", {})["hands_left"] = 1
    pv["current_round"]["discards_left"] = int(disc_left)
    if is_needle:
        pv["blind"] = {"key": "bl_needle", "name": "The Needle", "chips": 3000 * ante, "boss": True, "disabled": False, "mult": 1, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_needle", "name": "The Needle", "state": "Current"})
    else:
        pv["blind"] = {"key": "bl_big", "name": "Big Blind", "chips": 3000 * ante, "boss": False, "disabled": False, "mult": 1.5, "dollars": 4}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_needle", "name": "The Needle", "state": "Upcoming"})
    lg = _strip_legal(list(base_rec["legal_actions"]), strip_jokers=True, strip_discard=(disc_left <= 0))
    _add_joker_legal(lg, len(jokers))
    return render_player_view(pv, lg, enable_macros=True)


def make_joker_order_shop_obs(
    base_rec: dict,
    *,
    joker_keys: list[str],
    dollars: int,
    shop_jokers: list[str],
    ante: int = 3,
    shop_cost: int = 9,
) -> str:
    """Create shop obs for `N22_joker_order_swap` spanning 2..5 Jokers!"""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    pv.setdefault("shop", {})["jokers"] = [_mk_joker(k, cost=shop_cost) for k in shop_jokers]
    pv["shop"]["boosters"] = []
    pv["shop"]["vouchers"] = []
    return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)


def make_5of5_planet_celestial_obs(
    base_rec: dict,
    *,
    joker_keys: list[str],
    dollars: int,
    mode: str,  # "planet_card" | "celestial_pack" | "jokers_only" | "tarot_card" | "broke" | "lt5_celestial"
    planet_key: str,
    flat_jokers: list[str],
    ante: int = 4,
    slot_idx: int = 0,
    tarot_key: str = "c_chariot",
) -> str:
    """Create confounder-free `5/5` Planet / Celestial twins (EXACTLY 2 boosters in ALL modes, 50/50 slot `[0]`/`[1]`)!"""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    use_jks = joker_keys[:3] if mode in ("lt5_celestial", "lt5_arcana_spectral") else joker_keys
    pv["jokers"] = [_mk_joker(k) for k in use_jks]
    pv["consumables"] = []
    pv["shop"] = {"jokers": [], "boosters": [], "vouchers": []}
    b_std = {"key": "p_standard_normal_1", "cost": 4}
    b_buf = {"key": "p_buffoon_normal_1", "cost": 4}
    b_arc = {"key": "p_arcana_normal_1", "cost": 4}
    b_cel = {"key": "p_celestial_normal_1", "cost": 4}
    # [Audit #26 P0 FIX] ALWAYS 2 boosters so `open_booster[0, 1]` NEVER leaks Celestial/Arcana/Spectral Pack!
    non_cel_2 = [b_buf, b_std] if (slot_idx % 2 == 0) else [b_arc, b_std]
    cel_2 = [b_cel, b_std] if (slot_idx % 2 == 0) else [b_std, b_cel]
    b_spc = {"key": "p_spectral_normal_1", "cost": 4}
    arc_spc_card = b_arc if (slot_idx % 2 == 0) else b_spc
    arc_spc_2 = [arc_spc_card, b_std] if ((slot_idx // 2) % 2 == 0) else [b_std, arc_spc_card]
    buf_std_2 = [b_buf, b_std] if (slot_idx % 2 == 0) else [b_std, b_buf]

    if mode == "planet_card":
        pair = [_mk_cons(planet_key, cost=3), _mk_joker(flat_jokers[0], cost=5)]
        pv["shop"]["jokers"] = pair if (slot_idx % 2 == 0) else list(reversed(pair))
        pv["shop"]["boosters"] = non_cel_2
    elif mode == "tarot_card":
        pair = [_mk_cons(tarot_key, cost=3), _mk_joker(flat_jokers[0], cost=5)]
        pv["shop"]["jokers"] = pair if (slot_idx % 2 == 0) else list(reversed(pair))
        pv["shop"]["boosters"] = non_cel_2
    elif mode in ("celestial_pack", "lt5_celestial"):
        pv["shop"]["jokers"] = [_mk_joker(flat_jokers[0], cost=5), _mk_joker(flat_jokers[1], cost=5)]
        pv["shop"]["boosters"] = cel_2
    elif mode in ("arcana_spectral_pack", "lt5_arcana_spectral"):
        pv["shop"]["jokers"] = [_mk_joker(flat_jokers[0], cost=5), _mk_joker(flat_jokers[1], cost=5)]
        pv["shop"]["boosters"] = arc_spc_2
    elif mode == "buf_std_only":
        pv["shop"]["jokers"] = [_mk_joker(flat_jokers[0], cost=5), _mk_joker(flat_jokers[1], cost=5)]
        pv["shop"]["boosters"] = buf_std_2
    elif mode == "jokers_only":
        pv["shop"]["jokers"] = [_mk_joker(flat_jokers[0], cost=5), _mk_joker(flat_jokers[1], cost=5)]
        pv["shop"]["boosters"] = non_cel_2
    elif mode == "broke_arc_spc":
        pv["game"]["dollars"] = 1
        pv["shop"]["jokers"] = [_mk_joker(flat_jokers[0], cost=5), _mk_joker(flat_jokers[1], cost=5)]
        pv["shop"]["boosters"] = arc_spc_2
    else:  # broke
        pv["game"]["dollars"] = 1
        pv["shop"]["jokers"] = [_mk_cons(planet_key, cost=3), _mk_joker(flat_jokers[0], cost=5)]
        pv["shop"]["boosters"] = cel_2
    return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)


def make_cerulean_bell_obs(
    base_rec: dict,
    *,
    forced_idx: int,
    is_bell: bool,
    jokers: list[str],
    ante: int = 8,
) -> tuple[str, dict, list]:
    """Create `Cerulean Bell` (`[forced_idx] XX(FORCED)`) active vs disabled / non-Bell twin for Ante 8 finisher tests!"""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["jokers"] = [_mk_joker(k) for k in jokers]
    hand = copy.deepcopy(pv.get("hand") or [])
    for i, c in enumerate(hand):
        c["forced"] = bool(is_bell and i == forced_idx)
        c["debuff"] = False
        c["face_down"] = False
        c.pop("forced_selection", None)
    pv["hand"] = hand
    if is_bell:
        pv["blind"] = {"key": "bl_final_bell", "name": "Cerulean Bell", "chips": 100000, "boss": True, "disabled": False, "mult": 2, "dollars": 8}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Current"})
    else:
        pv["blind"] = {"key": "bl_final_bell", "name": "Cerulean Bell", "chips": 100000, "boss": True, "disabled": True, "mult": 2, "dollars": 8}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_final_bell", "name": "Cerulean Bell", "state": "Current"})
    lg = _strip_legal(list(base_rec["legal_actions"]), strip_jokers=True)
    _add_joker_legal(lg, len(jokers))
    return render_player_view(pv, lg, enable_macros=True), pv, lg


def make_facedown_or_debuff_hand_obs(
    base_rec: dict,
    *,
    mode: str,  # "facedown" | "facedown_mid" | "debuff"
    jokers: list[str],
    ante: int = 2,
) -> tuple[str, dict, list]:
    """Create authentic `The Fish`/`The House` face-down (`??`) or `The Window`/`The Goad` `(DEBUFF)` combat obs."""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["jokers"] = [_mk_joker(k) for k in jokers]
    hand = copy.deepcopy(pv.get("hand") or [])
    if mode in ("facedown", "facedown_mid"):
        idxs = [3, len(hand) - 1] if (mode == "facedown_mid" and len(hand) >= 6) else list(range(max(0, len(hand) - 2), len(hand)))
        for i in idxs:
            hand[i]["face_down"] = True
            hand[i].pop("facing", None)
        pv["blind"] = {"key": "bl_fish", "name": "The Fish", "chips": 800 * ante, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_fish", "name": "The Fish", "state": "Current"})
    else:
        for c in hand:
            c["debuff"] = (c.get("suit") == "Diamonds")
        pv["blind"] = {"key": "bl_window", "name": "The Window", "chips": 600 * ante, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": "bl_window", "name": "The Window", "state": "Current"})
    pv["hand"] = hand
    lg = _strip_legal(list(base_rec["legal_actions"]), strip_jokers=True)
    _add_joker_legal(lg, len(jokers))
    return render_player_view(pv, lg, enable_macros=True), pv, lg


def make_rich_reroll_shop_obs(
    base_rec: dict,
    *,
    joker_keys: list[str],
    dollars: int,
    shop_jokers: list[str],
    has_planet_cel: bool = False,
    planet_key: str = "c_mercury",
    free_rerolls: int = 0,
    ante: int = 5,
) -> str:
    """Create `5/5` rich-reroll shop twin (`dollars >= $35` dud shop -> Reroll vs `$8..$22` / xMult / Planet+Celestial / free_rerolls!)."""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv.setdefault("current_round", {})["free_rerolls"] = int(free_rerolls)
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    pv["consumables"] = []
    pv["shop"] = {"jokers": [], "boosters": [], "vouchers": []}
    if has_planet_cel:
        pv["shop"]["jokers"] = [_mk_cons(planet_key, cost=3), _mk_joker(shop_jokers[0], cost=5)]
        pv["shop"]["boosters"] = [{"key": "p_celestial_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    else:
        pv["shop"]["jokers"] = [_mk_joker(shop_jokers[0], cost=5), _mk_joker(shop_jokers[1], cost=5)]
        pv["shop"]["boosters"] = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)


S_TIER_VOUCHERS_TRAIN = ["v_grabber", "v_overstock_norm", "v_clearance_sale", "v_paint_brush", "v_seed_money", "v_directors_cut", "v_antimatter", "v_wasteful"]
S_TIER_VOUCHERS_VAL   = ["v_nacho_tong", "v_overstock_plus", "v_liquidation", "v_palette", "v_money_tree", "v_retcon", "v_crystal_ball", "v_recyclomancy"]
LOW_VOUCHERS_TRAIN    = ["v_magic_trick", "v_planet_merchant", "v_tarot_merchant", "v_hone"]
LOW_VOUCHERS_VAL      = ["v_illusion", "v_planet_tycoon", "v_tarot_tycoon", "v_glow_up"]


def make_voucher_shop_obs(
    base_rec: dict,
    *,
    joker_keys: list[str],
    dollars: int,
    shop_jokers: list[str],
    voucher_key: str | None,
    has_hermit_temp: str | None = None,
    ante: int = 3,
) -> str:
    """Create confounder-free S-tier Voucher shop twins (2 Shop cards + 2 Boosters in ALL modes, 2..5/5 Jokers!)."""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    pv["consumables"] = []
    if has_hermit_temp:
        s_cards = [_mk_cons(has_hermit_temp, cost=3), _mk_joker(shop_jokers[0], cost=5)]
    else:
        s_cards = [_mk_joker(shop_jokers[0], cost=5), _mk_joker(shop_jokers[1], cost=5)]
    pv["shop"] = {
        "jokers": s_cards,
        "boosters": [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}],
        "vouchers": [{"key": voucher_key, "cost": 10}] if voucher_key else [],
    }
    return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)


def make_house_boss_obs(
    base_rec: dict,
    *,
    mode: str,  # "house_8fd" | "house_6fd" | "house_d0" | "fish_2fd" | "upcoming_house"
    jokers: list[str],
    disc_left: int = 3,
    ante: int = 4,
    boss_key: str = "bl_house",  # "bl_house" | "bl_fish" (deconfounds boss name from >=6 ?? count!)
) -> tuple[str, dict, list]:
    """Create authentic `The House`/`The Fish` (`8x ??` / `6x ??`, `D>=1`) vs `D=0` / `2x ??` / `Upcoming` twins!"""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["jokers"] = [_mk_joker(k) for k in jokers]
    hand = copy.deepcopy(pv.get("hand") or [])
    for c in hand:
        c["face_down"] = False
        c["debuff"] = False
        c["forced"] = False
    d_use = 0 if mode == "house_d0" else max(1, int(disc_left))
    pv.setdefault("current_round", {})["discards_left"] = d_use
    pv["current_round"]["hands_left"] = max(2, int(pv["current_round"].get("hands_left", 4)))
    b_nm = "The Fish" if boss_key == "bl_fish" else "The House"
    if mode in ("house_8fd", "house_6fd", "house_d0"):
        if mode == "house_6fd" and len(hand) >= 8:
            # Interleave 6 face-down cards (matches real rank-sorted `The Fish` after playing 2 hands!)
            fd_idxs = (0, 1, 2, 4, 5, 7) if (ante % 2 == 0) else (0, 2, 3, 5, 6, 7)
            for i in fd_idxs:
                hand[i]["face_down"] = True
        else:
            n_fd = len(hand) if mode != "house_6fd" else max(5, len(hand) - 2)
            for i in range(n_fd):
                hand[i]["face_down"] = True
        pv["blind"] = {"key": boss_key, "name": b_nm, "chips": 2000 * ante, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": boss_key, "name": b_nm, "state": "Current", "chips": 2000 * ante})
    elif mode == "fish_2fd":
        for i in range(max(0, len(hand) - 2), len(hand)):
            hand[i]["face_down"] = True
        pv["blind"] = {"key": boss_key, "name": b_nm, "chips": 2000 * ante, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": boss_key, "name": b_nm, "state": "Current", "chips": 2000 * ante})
    else:  # upcoming_house (Small/Big Blind while HUD reads `Boss:The House` or `Boss:The Fish`!)
        is_sb = (ante % 2 == 1)
        pv["blind"] = {"key": "bl_small" if is_sb else "bl_big", "name": "Small Blind" if is_sb else "Big Blind", "chips": 1000 * ante, "boss": False, "disabled": False, "mult": 1, "dollars": 3}
        pv.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": boss_key, "name": b_nm, "state": "Upcoming", "chips": 2000 * ante})
    pv["hand"] = hand
    lg = _strip_legal(list(base_rec["legal_actions"]), strip_jokers=True, strip_discard=(d_use <= 0))
    _add_joker_legal(lg, len(jokers))
    return render_player_view(pv, lg, enable_macros=True), pv, lg


SAFE_BOSSES_TRAIN = ["bl_club", "bl_goad", "bl_window", "bl_head", "bl_psychic", "bl_hook", "bl_water", "bl_final_acorn"]
SAFE_BOSSES_VAL   = ["bl_tooth", "bl_arm", "bl_manacle", "bl_final_heart", "bl_final_bell", "bl_final_leaf", "bl_flint", "bl_ox"]


def make_reroll_boss_obs(
    base_rec: dict,
    *,
    boss_key: str,
    vouchers: list[str],
    dollars: int,
    jokers: list[str],
    select_slot: str = "Boss",  # "Small" | "Big" | "Boss"
    reroll_legal: bool = True,
    ante: int = 8,
) -> tuple[str, dict, list]:
    """Create authentic `blind_select` twins for `N_reroll_large_boss` (`Violet Vessel` / `The Wall` + `Director's Cut`/`Retcon`)."""
    import jackdaw.engine.actions as act_mod
    pv = copy.deepcopy(base_rec["pv"])
    pv["phase"] = "blind_select"
    pv["blind"] = None
    pv["shop"] = None
    pv["pack"] = None
    pv["hand"] = []
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["vouchers"] = list(vouchers)
    pv["jokers"] = [_mk_joker(k) for k in jokers]
    base_c = 50000 if ante >= 8 else (3000 * ante)
    b_mult = 6 if boss_key == "bl_final_vessel" else (4 if boss_key == "bl_wall" else 2)
    b_chips = base_c * b_mult
    bl_map = pv.setdefault("blinds", {})
    for sl, k_def, m_def in (("Small", "bl_small", 1), ("Big", "bl_big", 1.5), ("Boss", boss_key, b_mult)):
        st = "Select" if sl == select_slot else ("Defeated" if (select_slot == "Boss" or (select_slot == "Big" and sl == "Small")) else "Upcoming")
        bl_map[sl] = {"key": k_def, "state": st, "chips": int(base_c * m_def)}
        if sl != "Boss":
            bl_map[sl]["tag"] = "tag_investment" if sl == "Small" else "tag_buffoon"
    lg: list[Any] = [act_mod.SelectBlind()]
    if select_slot != "Boss":
        lg.append(act_mod.SkipBlind())
    if reroll_legal and dollars >= 10 and any(v in vouchers for v in ("v_directors_cut", "v_retcon")):
        lg.append(act_mod.RerollBoss())
    _add_joker_legal(lg, len(jokers))
    return render_player_view(pv, lg, enable_macros=True), pv, lg


def make_hermit_temp_shop_obs(
    base_rec: dict,
    *,
    joker_keys: list[str],
    dollars: int,
    mode: str,  # "hermit" | "temperance" | "other_tarot" | "jokers_only" | "broke"
    flat_jokers: list[str],
    other_tarot: str = "c_chariot",
    cons_2of2: bool = False,
    cons_fill: list[str] | None = None,
    slot_idx: int = 0,
    ante: int = 3,
) -> str:
    """Create confounder-free `Hermit`/`Temperance` shop twins (2 boosters ALL modes, 50/50 slot, 50/50 0/2 vs 2/2 cons!)."""
    pv = copy.deepcopy(base_rec["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["dollars"] = 1 if mode == "broke" else int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["jokers"] = [_mk_joker(k, sell_cost=3) for k in joker_keys]
    cf = cons_fill or ["c_chariot", "c_justice"]
    pv["consumables"] = [_mk_cons(cf[0]), _mk_cons(cf[1])] if cons_2of2 else []
    bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    if mode in ("hermit", "temperance", "broke"):
        ck = "c_hermit" if mode in ("hermit", "broke") else "c_temperance"
        pair = [_mk_cons(ck, cost=3), _mk_joker(flat_jokers[0], cost=5)]
        s_cards = pair if (slot_idx % 2 == 0) else list(reversed(pair))
    elif mode == "other_tarot":
        pair = [_mk_cons(other_tarot, cost=3), _mk_joker(flat_jokers[0], cost=5)]
        s_cards = pair if (slot_idx % 2 == 0) else list(reversed(pair))
    else:  # jokers_only
        s_cards = [_mk_joker(flat_jokers[0], cost=5), _mk_joker(flat_jokers[1], cost=5)]
    pv["shop"] = {"jokers": s_cards, "boosters": bst, "vouchers": []}
    return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)


def make_pack_obs(
    base_rec: dict,
    *,
    kind: str,  # "Buffoon" | "Celestial" | "Standard" | "Arcana" | "Spectral"
    joker_keys: list[str],
    pack_cards: list[dict],
    legal_idxs: list[int],
    hand_cards: list[dict] | None = None,
    cons_keys: list[str] | None = None,
    choices_remaining: int = 1,
    dollars: int = 12,
    ante: int = 3,
) -> tuple[str, dict, list]:
    """Create 100% authentic `pack_opening` twin across all 5 pack kinds (supports partial legal subsets & unpickable)!"""
    import jackdaw.engine.actions as act_mod
    pv = copy.deepcopy(base_rec["pv"])
    pv["phase"] = "pack_opening"
    pv["blind"] = None
    pv["shop"] = None
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    pv["consumables"] = [_mk_cons(k) for k in (cons_keys or [])]
    pv["pack"] = {"kind": kind, "choices_remaining": int(choices_remaining), "cards": list(pack_cards)}
    use_hand = list(hand_cards) if (kind in ("Arcana", "Spectral") and hand_cards) else []
    pv["hand"] = use_hand
    lg: list[Any] = [act_mod.PickPackCard(card_index=i) for i in legal_idxs] + [act_mod.SkipPack()]
    _add_joker_legal(lg, len(joker_keys))
    if use_hand:
        lg.append(act_mod.SortHand(mode="rank"))
        lg.append(act_mod.SortHand(mode="suit"))
    return render_player_view(pv, lg, enable_macros=True), pv, lg
