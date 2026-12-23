"""Offline Pure-CPU Balatro Ante-8 Solver STRICTLY for `TRAIN_SEEDS` trajectory harvesting (c148 STaR Rationalization).

NEVER used on BENCHMRK or VAL_SEEDS, and NEVER used at evaluation time.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from typing import Any

import jackdaw.engine.actions as act

from src.human_balatro_env import HumanBalatroEnv

RANK_VAL = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14}
RANK_CHIPS = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "Jack": 10, "Queen": 10, "King": 10, "Ace": 11}
BASE_HANDS = {
    "Straight Flush": (100, 8), "Four of a Kind": (60, 7), "Full House": (40, 4),
    "Flush": (35, 4), "Straight": (30, 4), "Three of a Kind": (30, 3),
    "Two Pair": (20, 2), "Pair": (10, 2), "High Card": (5, 1),
}
FIVE_CARD_HANDS = frozenset({"Straight Flush", "Four of a Kind", "Full House", "Flush", "Straight"})
HOLD_KEYS = frozenset({"m_steel", "m_gold"})

XMULT_JOKERS = frozenset({
    "j_blueprint", "j_brainstorm", "j_cavendish", "j_hologram", "j_constellation", "j_card_sharp",
    "j_drivers_license", "j_baron", "j_mime", "j_photograph", "j_hanging_chad", "j_duo", "j_trio",
    "j_family", "j_tribe", "j_order", "j_ramen", "j_acrobat", "j_blackboard", "j_steel_joker",
    "j_seeing_double", "j_throwback", "j_flower_pot", "j_loyalty_card", "j_ancient", "j_bloodstone",
    "j_yorick", "j_triboulet", "j_caino", "j_perkeo", "j_glass", "j_lucky_cat", "j_campfire", "j_obelisk",
})
SCALING_JOKERS = frozenset({
    "j_supernova", "j_green_joker", "j_ride_the_bus", "j_trousers", "j_red_card", "j_flash",
    "j_fortune_teller", "j_runner", "j_square", "j_wee", "j_bull", "j_bootstraps", "j_abstract",
    "j_gros_michel", "j_fibonacci", "j_scholar", "j_swashbuckler", "j_blue_joker", "j_ice_cream",
    "j_popcorn", "j_golden", "j_rocket", "j_cloud_9", "j_mail", "j_egg", "j_erosion",
})
FLAT_JOKERS = frozenset({
    "j_half", "j_jolly", "j_zany", "j_mad", "j_droll", "j_crazy", "j_sly", "j_wily", "j_clever",
    "j_devious", "j_crafty", "j_smiley", "j_odd_todd", "j_even_steven", "j_mystic_summit",
    "j_banner", "j_scary_face", "j_walkie_talkie", "j_joker", "j_misprint", "j_shoot_the_moon",
})
S_TIER_VOUCHERS = frozenset({
    "v_grabber", "v_nacho_tong", "v_wasteful", "v_recyclomancy", "v_overstock_norm", "v_overstock_plus",
    "v_seed_money", "v_money_tree", "v_crystal_ball", "v_telescope", "v_observatory", "v_antimatter",
    "v_paint_brush", "v_palette", "v_clearance_sale", "v_liquidation", "v_directors_cut", "v_retcon",
})
PLANET_HAND_MAP = {
    "c_pluto": "High Card", "c_mercury": "Pair", "c_uranus": "Two Pair", "c_venus": "Three of a Kind",
    "c_saturn": "Straight", "c_jupiter": "Flush", "c_earth": "Full House", "c_mars": "Four of a Kind",
    "c_neptune": "Straight Flush",
}
ARCANA_SPEC_RANK = {
    "c_soul": 100, "c_hermit": 95, "c_temperance": 92, "c_immolate": 90, "c_deja_vu": 88,
    "c_cryptid": 85, "c_chariot": 82, "c_justice": 80, "c_empress": 76, "c_heirophant": 74,
    "c_death": 72, "c_hanged_man": 70, "c_high_priestess": 68, "c_devil": 65, "c_strength": 60,
    "c_ectoplasm": 58, "c_talisman": 56, "c_aura": 55, "c_magician": 50, "c_star": 40, "c_moon": 40,
    "c_sun": 40, "c_world": 40, "c_lovers": 35,
}
TARGET_COUNTS = {
    "c_chariot": (1, 1), "c_justice": (1, 1), "c_devil": (1, 1), "c_tower": (1, 1), "c_lovers": (1, 1),
    "c_deja_vu": (1, 1), "c_talisman": (1, 1), "c_aura": (1, 1), "c_trance": (1, 1), "c_medium": (1, 1),
    "c_cryptid": (1, 1), "c_empress": (1, 2), "c_heirophant": (1, 2), "c_magician": (1, 2),
    "c_strength": (1, 2), "c_hanged_man": (1, 2), "c_death": (2, 2),
    "c_star": (1, 3), "c_moon": (1, 3), "c_sun": (1, 3), "c_world": (1, 3),
}


def _joker_tier(j: dict[str, Any]) -> int:
    k = str(j.get("key") or "")
    ed = str(j.get("edition") or "").lower()
    ed_b = 20 if "poly" in ed else (12 if "holo" in ed else (8 if "foil" in ed else 0))
    if k in ("j_blueprint", "j_brainstorm"):
        return 130 + ed_b
    if k in XMULT_JOKERS:
        return 105 + ed_b
    if k in SCALING_JOKERS:
        return 72 + ed_b
    if k in FLAT_JOKERS:
        return 48 + ed_b
    return 25 + ed_b


def _joker_role(j: dict[str, Any]) -> int:
    k = str(j.get("key") or "")
    ed = str(j.get("edition") or "").lower()
    if k in XMULT_JOKERS or "poly" in ed:
        return 2
    if k in ("j_runner", "j_blue_joker", "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty", "j_ice_cream", "j_banner", "j_bull", "j_square", "j_wee", "j_golden", "j_rocket", "j_cloud_9", "j_mail", "j_egg"):
        return 0
    return 1


def _optimal_joker_order(jokers: list[dict[str, Any]]) -> list[int]:
    n = len(jokers)
    if n < 2:
        return list(range(n))
    idxs = list(range(n))
    bps = [i for i in idxs if jokers[i].get("key") == "j_blueprint"]
    bss = [i for i in idxs if jokers[i].get("key") == "j_brainstorm"]
    rest = [i for i in idxs if i not in bps and i not in bss]
    rest.sort(key=lambda i: (_joker_role(jokers[i]), _joker_tier(jokers[i])))
    order = (rest[:-1] + bps + [rest[-1]]) if (rest and bps) else (rest + bps)
    if bss and order:
        best_i = max(order, key=lambda i: (_joker_role(jokers[i]), _joker_tier(jokers[i])))
        if _joker_role(jokers[best_i]) == 2:
            order.remove(best_i)
            order = [best_i] + order + bss
        else:
            order = order + bss
    return order


def _classify_and_scoring(hand: list[dict], idxs: tuple[int, ...]) -> tuple[str, list[int]]:
    non_stone = [i for i in idxs if hand[i].get("key") != "m_stone" and not hand[i].get("face_down")]
    stones = [i for i in idxs if hand[i].get("key") == "m_stone"]
    if not non_stone:
        return "High Card", list(stones)
    rvals = [(i, RANK_VAL.get(str(hand[i].get("rank", "")), 0)) for i in non_stone]
    rc = Counter(v for _, v in rvals)
    groups = sorted(rc.items(), key=lambda kv: (-kv[1], -kv[0]))
    is_flush = False
    if len(non_stone) == 5:
        wilds = sum(1 for i in non_stone if hand[i].get("key") == "m_wild" and not hand[i].get("debuff"))
        sc = Counter(hand[i].get("suit") for i in non_stone if hand[i].get("key") != "m_wild")
        is_flush = (not sc) or (sc.most_common(1)[0][1] + wilds >= 5)
    uvals = sorted({v for _, v in rvals})
    is_straight = (len(non_stone) == 5 and len(uvals) == 5 and (uvals[-1] - uvals[0] == 4 or uvals == [2, 3, 4, 5, 14]))
    if is_flush and is_straight:
        return "Straight Flush", list(non_stone) + stones
    if groups[0][1] >= 4:
        return "Four of a Kind", [i for i, v in rvals if v == groups[0][0]] + stones
    if groups[0][1] == 3 and len(groups) > 1 and groups[1][1] >= 2:
        return "Full House", list(non_stone) + stones
    if is_flush:
        return "Flush", list(non_stone) + stones
    if is_straight:
        return "Straight", list(non_stone) + stones
    if groups[0][1] == 3:
        return "Three of a Kind", [i for i, v in rvals if v == groups[0][0]] + stones
    if groups[0][1] == 2 and len(groups) > 1 and groups[1][1] == 2:
        return "Two Pair", [i for i, v in rvals if v in (groups[0][0], groups[1][0])] + stones
    if groups[0][1] == 2:
        return "Pair", [i for i, v in rvals if v == groups[0][0]] + stones
    return "High Card", [max(rvals, key=lambda iv: iv[1])[0]] + stones


def _score_subset(hand: list[dict], idxs: tuple[int, ...], pv: dict[str, Any]) -> tuple[str, float, float]:
    htype, scoring = _classify_and_scoring(hand, idxs)
    h_info = (pv.get("hands") or {}).get(htype) or {}
    b_chips, b_mult = BASE_HANDS[htype]
    chips, mult = float(h_info.get("chips", b_chips)), float(h_info.get("mult", b_mult))
    bl = pv.get("blind") or {}
    if bl.get("key") == "bl_flint" and not bl.get("disabled"):
        chips, mult = max(1.0, chips / 2.0), max(1.0, mult / 2.0)
    jks = [str(j.get("key") or "") for j in (pv.get("jokers") or [])]
    has_mime, has_baron = ("j_mime" in jks), ("j_baron" in jks)
    has_chad, has_photo = ("j_hanging_chad" in jks), ("j_photograph" in jks)
    photo_used = False
    for pos_i, i in enumerate(scoring):
        c = hand[i]
        if c.get("debuff") or c.get("face_down"):
            continue
        reps = (2 if c.get("seal") == "Red" else 1) + (2 if (has_chad and pos_i == 0) else 0)
        rk = str(c.get("rank", ""))
        for _ in range(reps):
            k = str(c.get("key") or "c_base")
            chips += 50.0 if k == "m_stone" else float(RANK_CHIPS.get(rk, 0))
            if k == "m_bonus":
                chips += 30.0
            elif k == "m_mult":
                mult += 4.0
            elif k == "m_glass":
                mult *= 2.0
            if has_photo and not photo_used and rk in ("Jack", "Queen", "King"):
                mult *= 2.0
                photo_used = True
            ed = str(c.get("edition") or "").lower()
            if "foil" in ed:
                chips += 50.0
            elif "holo" in ed:
                mult += 10.0
            elif "poly" in ed:
                mult *= 1.5
    played_set = set(idxs)
    gold_held = 0
    for i, c in enumerate(hand):
        if i in played_set or c.get("debuff") or c.get("face_down"):
            continue
        reps = (2 if c.get("seal") == "Red" else 1) + (1 if has_mime else 0)
        if str(c.get("key") or "") == "m_steel":
            mult *= (1.5 ** reps)
        if has_baron and str(c.get("rank") or "") == "King":
            mult *= (1.5 ** reps)
        if str(c.get("key") or "") == "m_gold":
            gold_held += 1
    for j in (pv.get("jokers") or []):
        jk, ab = str(j.get("key") or ""), (j.get("ability") or {})
        if jk == "j_jolly" and htype in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind"):
            mult += 8.0
        elif jk == "j_mad" and htype in ("Two Pair", "Full House"):
            mult += 10.0
        elif jk == "j_zany" and htype in ("Three of a Kind", "Full House", "Four of a Kind"):
            mult += 12.0
        elif jk == "j_droll" and htype in ("Flush", "Straight Flush"):
            mult += 10.0
        elif jk == "j_crazy" and htype in ("Straight", "Straight Flush"):
            mult += 12.0
        elif jk == "j_half" and len(idxs) <= 3:
            mult += 20.0
        elif jk == "j_gros_michel":
            mult += 15.0
        elif jk == "j_duo" and htype in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind"):
            mult *= 2.0
        elif jk == "j_trio" and htype in ("Three of a Kind", "Full House", "Four of a Kind"):
            mult *= 3.0
        elif jk == "j_family" and htype == "Four of a Kind":
            mult *= 4.0
        elif jk == "j_tribe" and htype in ("Flush", "Straight Flush"):
            mult *= 2.0
        elif jk == "j_order" and htype in ("Straight", "Straight Flush"):
            mult *= 3.0
        elif jk == "j_cavendish":
            mult *= 3.0
        elif jk == "j_card_sharp" and h_info.get("played_this_round"):
            mult *= 3.0
        elif jk == "j_acrobat" and int((pv.get("current_round") or {}).get("hands_left", 4)) == 1:
            mult *= 3.0
        else:
            if isinstance(ab.get("mult"), (int, float)) and ab["mult"] > 0:
                mult += float(ab["mult"])
            if isinstance(ab.get("x_mult"), (int, float)) and ab["x_mult"] > 1.0:
                mult *= float(ab["x_mult"])
        ed = str(j.get("edition") or "").lower()
        if "foil" in ed:
            chips += 50.0
        elif "holo" in ed:
            mult += 10.0
        elif "poly" in ed:
            mult *= 1.5
    sc = chips * mult
    return htype, sc, sc + gold_held * 0.05


def _best_discard_plan(hand: list[dict], best_ht: str, best_idxs: list[int], forced_idx: int | None, has_baron: bool) -> list[int]:
    hold = {i for i, c in enumerate(hand) if not c.get("debuff") and (str(c.get("key") or "") in HOLD_KEYS or (has_baron and c.get("rank") == "King"))}
    sc = Counter(c.get("suit") for c in hand if not c.get("face_down") and c.get("key") != "m_stone")
    if sc and sc.most_common(1)[0][1] == 4:
        s0 = sc.most_common(1)[0][0]
        disc = [i for i in range(len(hand)) if i not in (hold | {j for j, c in enumerate(hand) if c.get("suit") == s0})][:5]
        if disc:
            return disc
    r_by_val = {}
    for i, c in enumerate(hand):
        v = RANK_VAL.get(str(c.get("rank", "")), 0)
        if v and v not in r_by_val:
            r_by_val[v] = i
    vals = sorted(r_by_val)
    for j in range(len(vals) - 3):
        if vals[j + 3] - vals[j] <= 4:
            disc = [i for i in range(len(hand)) if i not in (hold | {r_by_val[v] for v in vals[j:j + 4]})][:5]
            if disc:
                return disc
    keep = hold | (set(best_idxs) if best_ht in ("Two Pair", "Pair", "Three of a Kind") else set())
    cands = [i for i in range(len(hand)) if i not in keep]
    cands.sort(key=lambda i: (0 if hand[i].get("debuff") else 1, RANK_VAL.get(str(hand[i].get("rank", "")), 0)))
    disc = sorted(cands[:5]) or [len(hand) - 1]
    if forced_idx is not None and forced_idx not in disc and len(disc) < 5:
        disc = sorted(disc + [forced_idx])
    return disc


def _pick_targets(ckey: str, hand: list[dict]) -> list[int]:
    lo, hi = TARGET_COUNTS.get(ckey, (0, 0))
    if hi == 0 or not hand:
        return []
    ranked = sorted(range(len(hand)), key=lambda i: (0 if hand[i].get("key") == "c_base" else 1, -RANK_VAL.get(str(hand[i].get("rank", "")), 0)))
    if ckey == "c_death" and len(hand) >= 2:
        weak = min(range(len(hand)), key=lambda i: (0 if hand[i].get("key") == "c_base" else 1, RANK_VAL.get(str(hand[i].get("rank", "")), 0)))
        strong = max((i for i in range(len(hand)) if i != weak), key=lambda i: (1 if hand[i].get("key") in ("m_steel", "m_glass") else 0, RANK_VAL.get(str(hand[i].get("rank", "")), 0)))
        return [weak, strong]
    if ckey == "c_hanged_man":
        lows = sorted(range(len(hand)), key=lambda i: RANK_VAL.get(str(hand[i].get("rank", "")), 0))
        return lows[:min(hi, len(lows))]
    return ranked[:min(hi, len(ranked))]


def _choose_action(pv: dict[str, Any], legal: list[Any], shop_state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    phase = str(pv.get("phase") or "")
    g = pv.get("game") or {}
    dollars, ante = int(g.get("dollars", 0)), int(g.get("ante", 1))
    jokers = pv.get("jokers") or []
    cons = pv.get("consumables") or []
    j_slots = int(g.get("joker_slots", 5))

    if phase == "blind_select":
        return "select_blind", {}

    if phase == "selecting_hand":
        bl = pv.get("blind") or {}
        if bl.get("key") == "bl_final_leaf" and not bl.get("disabled") and len(jokers) >= 2:
            wi = min(range(len(jokers)), key=lambda i: _joker_tier(jokers[i]))
            return "sell_card", {"area": "jokers", "index": wi}
        for a in legal:
            if isinstance(a, act.UseConsumable):
                ck = str(cons[a.card_index].get("key") or "")
                if ck in PLANET_HAND_MAP or ck in ("c_hermit", "c_temperance"):
                    return "use_consumable", {"index": a.card_index, "targets": []}
                if ck in ("c_chariot", "c_justice", "c_empress", "c_heirophant", "c_devil") and (pv.get("hand") or []):
                    tgts = _pick_targets(ck, pv["hand"])
                    if tgts:
                        return "use_consumable", {"index": a.card_index, "targets": tgts}
        hand = pv.get("hand") or []
        cur = pv.get("current_round") or {}
        h_left, d_left = int(cur.get("hands_left", 1)), int(cur.get("discards_left", 0))
        need = max(0.0, float(bl.get("chips", 300)) - float(g.get("chips", 0)))
        bl_key, bl_dis = str(bl.get("key") or ""), bool(bl.get("disabled"))
        must_5 = (bl_key == "bl_psychic" and not bl_dis and len(hand) >= 5)
        forced_idx = next((i for i, c in enumerate(hand) if c.get("forced")), None)
        eye_ban = {k for k, v in (pv.get("hands") or {}).items() if isinstance(v, dict) and v.get("played_this_round")} if (bl_key == "bl_eye" and not bl_dis) else set()
        mouth_lock = bl.get("mouth_hand") if (bl_key == "bl_mouth" and not bl_dis) else None
        best_key, best_ht, best_sc, best_idxs = (-1e18, 0), "High Card", 0.0, [0]
        for k in ([5] if must_5 else range(1, min(5, len(hand)) + 1)):
            for idxs in itertools.combinations(range(len(hand)), k):
                if forced_idx is not None and forced_idx not in idxs:
                    continue
                ht, sc, ev = _score_subset(hand, idxs, pv)
                if ht in eye_ban or (mouth_lock and ht != mouth_lock):
                    sc, ev = 0.0, -1.0
                if (ev, -len(idxs)) > best_key:
                    best_key, best_ht, best_sc, best_idxs = (ev, -len(idxs)), ht, sc, list(idxs)
        pace = need / max(1, h_left)
        can_disc = any(isinstance(a, act.Discard) for a in legal)
        if can_disc and d_left >= 1 and best_sc < need and best_ht not in FIVE_CARD_HANDS and (best_sc < pace * 0.85 or best_ht == "High Card"):
            disc = _best_discard_plan(hand, best_ht, best_idxs, forced_idx, any(j.get("key") == "j_baron" for j in jokers))
            return "discard", {"cards": disc}
        return "play_hand", {"cards": best_idxs}

    if phase == "shop":
        if len(jokers) >= 2 and not shop_state.get("reordered"):
            opt_ord = _optimal_joker_order(jokers)
            if opt_ord != list(range(len(jokers))):
                shop_state["reordered"] = True
                return "reorder_jokers", {"order": opt_ord}
        for a in legal:
            if isinstance(a, act.UseConsumable):
                ck = str(cons[a.card_index].get("key") or "")
                if ck in PLANET_HAND_MAP or ck in ("c_hermit", "c_temperance"):
                    return "use_consumable", {"index": a.card_index, "targets": []}
        shop = pv.get("shop") or {}
        s_cards, s_bst, s_vch = shop.get("jokers") or [], shop.get("boosters") or [], shop.get("vouchers") or []
        buy_idxs = {a.shop_index for a in legal if isinstance(a, act.BuyCard)}
        bau_idxs = {a.shop_index for a in legal if isinstance(a, act.BuyAndUse)}
        open_idxs = {a.card_index for a in legal if isinstance(a, act.OpenBooster)}
        vch_idxs = {a.card_index for a in legal if isinstance(a, act.RedeemVoucher)}
        for i in sorted(bau_idxs):
            ck = str(s_cards[i].get("key") or "")
            if ck == "c_hermit" and dollars >= 6:
                return "buy_and_use", {"index": i, "targets": []}
            if ck == "c_temperance" and sum(int(j.get("sell_cost", 2)) for j in jokers) >= 5:
                return "buy_and_use", {"index": i, "targets": []}
            if ck in ("c_jupiter", "c_saturn", "c_earth", "c_uranus", "c_mercury", "c_venus") and dollars >= 10:
                return "buy_and_use", {"index": i, "targets": []}
        # 4. Always buy Negative Jokers or high-tier Jokers if slot open
        cand_j = []
        for i in buy_idxs:
            c = s_cards[i]
            if not str(c.get("key") or "").startswith("j_"):
                continue
            is_neg = "neg" in str(c.get("edition") or "").lower()
            cand_j.append((i, _joker_tier(c) + (150 if is_neg else 0)))
        cand_j.sort(key=lambda x: -x[1])
        min_tier = 25 if (ante <= 2 and len(jokers) < 3) else (48 if len(jokers) < j_slots else 95)
        if cand_j and cand_j[0][1] >= min_tier:
            shop_state["reordered"] = False
            return "buy_card", {"index": cand_j[0][0]}
        if len(jokers) >= j_slots:
            xm_shop = [c for c in s_cards if str(c.get("key") or "").startswith("j_") and _joker_tier(c) >= 100]
            if xm_shop:
                wi = min(range(len(jokers)), key=lambda i: _joker_tier(jokers[i]))
                if _joker_tier(jokers[wi]) <= 75 and dollars + int(jokers[wi].get("sell_cost", 2)) >= int(xm_shop[0].get("cost", 6)):
                    shop_state["reordered"] = False
                    return "sell_card", {"area": "jokers", "index": wi}
        for i in sorted(vch_idxs):
            if str(s_vch[i].get("key") or "") in S_TIER_VOUCHERS and (dollars >= 14 or ante >= 2):
                return "redeem_voucher", {"index": i}
        for i in sorted(open_idxs):
            bk = str(s_bst[i].get("key") or "")
            if "buffoon" in bk and len(jokers) < j_slots:
                shop_state["reordered"] = False
                return "open_booster", {"index": i}
            if any(t in bk for t in ("celestial", "arcana", "spectral")) and (dollars >= 14 or (ante >= 3 and dollars >= 8)):
                return "open_booster", {"index": i}
        n_xm = sum(1 for j in jokers if _joker_tier(j) >= 100)
        if any(isinstance(a, act.Reroll) for a in legal) and shop_state.get("rerolls", 0) < 5 and (dollars >= 35 or (dollars >= 28 and n_xm < 2)):
            shop_state["rerolls"] = shop_state.get("rerolls", 0) + 1
            return "reroll", {}
        return "next_round", {}

    if phase == "pack_opening":
        pk = pv.get("pack") or {}
        kind, cards, hand = str(pk.get("kind") or ""), pk.get("cards") or [], pv.get("hand") or []
        pick_idxs = [a.card_index for a in legal if isinstance(a, act.PickPackCard)]
        if not pick_idxs:
            return "skip_pack", {}
        if kind == "Buffoon":
            bi = max(pick_idxs, key=lambda i: _joker_tier(cards[i]))
            if len(jokers) >= j_slots and _joker_tier(cards[bi]) < 100:
                return "skip_pack", {}
            return "pick_pack", {"index": bi, "targets": []}
        if kind == "Celestial":
            hands_d = pv.get("hands") or {}
            pref = {"c_jupiter": 9, "c_saturn": 8, "c_earth": 7, "c_uranus": 6, "c_mercury": 5, "c_venus": 4}
            def _pl_score(i: int) -> float:
                ck = str(cards[i].get("key") or "")
                ht = PLANET_HAND_MAP.get(ck, "")
                hi = hands_d.get(ht) or {}
                return float(hi.get("level", 1)) * 10.0 + float(hi.get("played", 0)) * 3.0 + pref.get(ck, 1)
            bi = max(pick_idxs, key=_pl_score)
            return "pick_pack", {"index": bi, "targets": []}
        if kind in ("Arcana", "Spectral"):
            cands = sorted(pick_idxs, key=lambda i: -ARCANA_SPEC_RANK.get(str(cards[i].get("key") or ""), 10))
            for i in cands:
                ck = str(cards[i].get("key") or "")
                lo, hi = TARGET_COUNTS.get(ck, (0, 0))
                if hi == 0:
                    return "pick_pack", {"index": i, "targets": []}
                tgts = _pick_targets(ck, hand)
                if lo <= len(tgts) <= hi:
                    return "pick_pack", {"index": i, "targets": tgts}
            return "skip_pack", {}
        return "pick_pack", {"index": pick_idxs[0], "targets": []}

    return "next_round", {}


def solve_train_seed_to_ante8(seed: str, *, max_turns: int = 450, stop_ante: int = 9) -> dict[str, Any]:
    """Run CPU solver on one `TRAIN_SEEDS` seed, returning trajectory `(obs, tool, args, ante, blinds)`."""
    env = HumanBalatroEnv(back="b_red", stake=1, endless=True, max_turns=max_turns, enable_thinking=False)
    obs = env.reset(seed)
    traj: list[dict[str, Any]] = []
    shop_state: dict[str, Any] = {}
    last_phase = ""
    while not env._done:
        pv, legal = env._pv, list(env._legal)
        phase = str(pv.get("phase") or "")
        ante = int((pv.get("game") or {}).get("ante", 1))
        if ante >= stop_ante:
            break
        if phase != last_phase:
            shop_state = {"reordered": False, "rerolls": 0}
            last_phase = phase
        tool, args = _choose_action(pv, legal, shop_state)
        raw = f"<tool_call>\n{json.dumps({'name': tool, 'arguments': args})}\n</tool_call>"
        out = env.step(raw)
        if not out.legal_ok:
            fb_tool, fb_args = ("skip_pack", {}) if phase == "pack_opening" else (("next_round", {}) if phase == "shop" else ("play_hand", {"cards": [0]}))
            out = env.step(f"<tool_call>\n{json.dumps({'name': fb_tool, 'arguments': fb_args})}\n</tool_call>")
            tool, args = fb_tool, fb_args
        if out.legal_ok:
            traj.append({"seed": seed, "phase": phase, "ante": ante, "obs": obs, "tool": tool, "args": args})
        obs = out.observation
    summ = env.finalize_episode()
    return {
        "seed": seed,
        "final_ante": int(summ.final_ante),
        "blinds_beaten": int(summ.blinds_beaten),
        "won_ante8": bool(summ.won_ante8),
        "best_hand": str(summ.best_hand_str),
        "traj": traj,
    }
