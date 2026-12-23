"""Self-contained CPU Ante-8 Winning Trajectory Harvester (ported from `exp12_rulebot_v3`).

Strictly for offline `TRAIN_SEEDS` STaR Rationalization harvesting (NEVER `BENCHMRK` / `VAL_SEEDS`,
NEVER used at eval time). Runs on `HumanBalatroEnv(back="b_red", stake=1, endless=True, enable_thinking=False)`
and returns ONLY turns from games where `summ.won_ante8 == True`.
"""

from __future__ import annotations

import itertools
import json
import time
from collections import Counter
from typing import Any

import jackdaw.engine.actions as act

from src.human_balatro_env import HumanBalatroEnv

RANK_VAL: dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "10": 10, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
}

PAIR_SCALERS = frozenset({
    "j_supernova", "j_green_joker", "j_card_sharp", "j_duo",
    "j_jolly", "j_sly", "j_ride_the_bus", "j_half",
})
TWOPAIR_SCALERS = frozenset({"j_trousers", "j_mad", "j_clever"})

CHIPS_JOKERS = frozenset({
    "j_stuntman", "j_blue_joker", "j_banner", "j_ice_cream", "j_sly",
    "j_odd_todd", "j_scary_face", "j_clever", "j_bull", "j_square",
    "j_wee", "j_castle", "j_hiker", "j_walkie_talkie", "j_stone",
})

COPY_JOKERS = frozenset({"j_blueprint", "j_brainstorm"})

_SCALING_MULT = frozenset({
    "j_ceremonial", "j_flash", "j_fortune_teller", "j_green_joker", "j_trousers",
    "j_red_card", "j_ride_the_bus", "j_supernova", "j_swashbuckler", "j_abstract",
    "j_bootstraps", "j_erosion",
})

_ECON_JOKERS = frozenset({
    "j_business", "j_cloud_9", "j_delayed_grat", "j_egg", "j_faceless",
    "j_gift", "j_golden", "j_mail", "j_matador", "j_midas_mask",
    "j_reserved_parking", "j_rocket", "j_rough_gem", "j_satellite",
    "j_to_the_moon", "j_todo_list", "j_trading", "j_ticket", "j_chaos",
    "j_credit_card", "j_diet_cola", "j_bull", "j_bootstraps",
})

RELIABLE_XMULT = frozenset({
    "j_card_sharp", "j_duo", "j_cavendish", "j_constellation", "j_ramen",
    "j_seeing_double", "j_blackboard", "j_drivers_license", "j_steel_joker",
    "j_glass", "j_baseball", "j_photograph", "j_triboulet", "j_canio",
    "j_caino", "j_yorick", "j_hologram", "j_lucky_cat", "j_campfire", "j_baron",
})

TRAP_JOKERS = frozenset({
    "j_red_card", "j_throwback", "j_ceremonial", "j_madness", "j_order", "j_trio",
    "j_family", "j_tribe", "j_droll", "j_crafty", "j_crazy", "j_devious", "j_zany",
    "j_wily", "j_runner", "j_vampire", "j_acrobat", "j_bloodstone", "j_ancient",
    "j_arrowhead", "j_onyx_agate", "j_rough_gem", "j_hit_the_road", "j_seance",
    "j_superposition", "j_obelisk", "j_stencil", "j_credit_card", "j_loyalty_card",
    "j_8_ball", "j_matador", "j_luchador", "j_diet_cola", "j_mr_bones", "j_invisible",
    "j_showman", "j_pareidolia", "j_shortcut", "j_four_fingers", "j_smeared",
    "j_splash", "j_juggler", "j_drunkard", "j_troubadour", "j_merry_andy", "j_oops",
    "j_flower_pot", "j_idol", "j_midas_mask", "j_certificate", "j_sock_and_buskin",
    "j_turtle_bean", "j_egg", "j_to_do_list", "j_delayed_grat", "j_faceless", "j_space",
})

S_TIER_VOUCHERS = frozenset({
    "v_grabber", "v_nacho_tong", "v_wasteful", "v_recyclomancy", "v_overstock_norm",
    "v_overstock_plus", "v_seed_money", "v_money_tree", "v_crystal_ball", "v_telescope",
    "v_observatory", "v_antimatter", "v_paint_brush", "v_palette", "v_clearance_sale",
    "v_liquidation", "v_directors_cut", "v_retcon",
})

ECON_TAROT_PRIORITY = [
    "c_hermit", "c_temperance", "c_wheel_of_fortune", "c_fool", "c_high_priestess", "c_emperor",
]

ENHANCE_TAROT_PRIORITY = [
    "c_justice", "c_chariot", "c_empress", "c_heirophant", "c_hierophant",
    "c_magician", "c_devil", "c_death", "c_strength",
]

TARGET_COUNTS: dict[str, tuple[int, int]] = {
    "c_chariot": (1, 1), "c_justice": (1, 1), "c_devil": (1, 1), "c_tower": (1, 1),
    "c_lovers": (1, 1), "c_deja_vu": (1, 1), "c_talisman": (1, 1), "c_aura": (1, 1),
    "c_trance": (1, 1), "c_medium": (1, 1), "c_cryptid": (1, 1), "c_empress": (1, 2),
    "c_heirophant": (1, 2), "c_hierophant": (1, 2), "c_magician": (1, 2),
    "c_strength": (1, 2), "c_hanged_man": (1, 2), "c_death": (2, 2),
    "c_star": (1, 3), "c_moon": (1, 3), "c_sun": (1, 3), "c_world": (1, 3),
}

PLANET_KEYS = frozenset({
    "c_pluto", "c_mercury", "c_uranus", "c_venus", "c_saturn",
    "c_jupiter", "c_earth", "c_mars", "c_neptune", "c_planet_x", "c_ceres", "c_eris",
})


def joker_role(key: str, edition: Any = None, ability: dict[str, Any] | None = None) -> str:
    ed = str(edition).lower() if edition else ""
    if "polychrome" in ed or "poly" in ed:
        return "xmult"
    if key in COPY_JOKERS:
        return "copy"
    if key in RELIABLE_XMULT:
        return "xmult"
    if ability and float(ability.get("x_mult", 1.0) or 1.0) > 1.01 and key not in TRAP_JOKERS:
        return "xmult"
    if key in _SCALING_MULT:
        return "scaling_mult"
    if key in CHIPS_JOKERS:
        return "chips"
    if key in _ECON_JOKERS:
        return "econ"
    return "flat_mult"


def is_xmult_joker(j: dict[str, Any]) -> bool:
    return joker_role(str(j.get("key") or ""), j.get("edition"), j.get("ability")) in ("xmult", "copy")


def _base_joker_score(key: str, ante: int) -> float:
    if key in TRAP_JOKERS:
        return -8.0
    if key in COPY_JOKERS:
        return 14.0
    if key in ("j_card_sharp", "j_cavendish", "j_duo", "j_constellation", "j_ramen", "j_hologram"):
        return 13.0 if ante >= 3 else 11.0
    if key in RELIABLE_XMULT:
        return 11.0 if ante >= 3 else 7.5
    if key in PAIR_SCALERS or key in TWOPAIR_SCALERS:
        return 10.5 if ante <= 4 else 8.5
    if key in _SCALING_MULT:
        return 9.5 if ante <= 4 else 7.5
    if key in CHIPS_JOKERS:
        return 8.0 if ante <= 4 else 6.0
    if key in _ECON_JOKERS:
        return 7.0 if ante <= 3 else 1.5
    if key in ("j_gros_michel", "j_popcorn", "j_abstract", "j_fibonacci", "j_scholar", "j_smiley", "j_even_steven", "j_mystic_summit"):
        return 8.5 if ante <= 3 else 4.5
    return 4.5 if ante <= 2 else 2.5


def card_hold_value(card: dict[str, Any]) -> float:
    val = 0.0
    k = str(card.get("key") or "c_base")
    if k == "m_steel":
        val += 8.0
    elif k == "m_gold":
        val += 6.0
    elif k == "m_glass":
        val += 3.0
    elif k != "c_base":
        val += 1.5
    seal = card.get("seal")
    if seal:
        s = str(seal).lower()
        if s == "blue":
            val += 7.0
        elif s == "purple":
            val -= 4.0
        elif s in ("red", "gold"):
            val += 3.0
    if card.get("edition"):
        val += 2.5
    return val


def find_best_straight_draw(hand: list[dict[str, Any]]) -> set[int]:
    by_val: dict[int, int] = {}
    for idx, c in enumerate(hand):
        if c.get("face_down"):
            continue
        v = RANK_VAL.get(str(c.get("rank") or ""), 0)
        if v and v not in by_val:
            by_val[v] = idx
    vals = sorted(by_val.keys())
    if len(vals) < 4:
        return set()
    best_span, best_set = 99, set()
    for i in range(len(vals) - 3):
        span = vals[i + 3] - vals[i]
        if span <= 4 and span < best_span:
            best_span = span
            best_set = {by_val[vals[k]] for k in range(i, i + 4)}
    return best_set


def _pick_tarot_targets(ckey: str, hand: list[dict[str, Any]]) -> list[int]:
    lo, hi = TARGET_COUNTS.get(ckey, (0, 0))
    if hi == 0 or not hand:
        return []
    if ckey == "c_death" and len(hand) >= 2:
        weak = min(range(len(hand)), key=lambda i: (0 if hand[i].get("key") == "c_base" else 1, RANK_VAL.get(str(hand[i].get("rank") or ""), 0)))
        strong = max((i for i in range(len(hand)) if i != weak), key=lambda i: (card_hold_value(hand[i]), RANK_VAL.get(str(hand[i].get("rank") or ""), 0)))
        return [weak, strong]
    if ckey == "c_hanged_man":
        lows = sorted(range(len(hand)), key=lambda i: (card_hold_value(hand[i]), RANK_VAL.get(str(hand[i].get("rank") or ""), 0)))
        return lows[:min(hi, len(lows))]
    ranked = sorted(range(len(hand)), key=lambda i: (0 if (not hand[i].get("key") or hand[i].get("key") == "c_base") else 1, -RANK_VAL.get(str(hand[i].get("rank") or ""), 0)))
    return ranked[:min(hi, len(ranked))]


class RuleBotV3Harvester:
    """Port of `Exp12RuleBotV3` onto `HumanBalatroEnv` for offline `TRAIN_SEEDS` harvesting."""

    def __init__(self) -> None:
        self.reset_episode()

    def reset_episode(self) -> None:
        self.shop_swaps = 0
        self.shop_rerolls = 0
        self.last_phase: str | None = None
        self.pending_buy_key: str | None = None
        self.round_played_types: set[str] = set()

    def _build_counts(self, jokers: list[dict[str, Any]]) -> Counter[str]:
        return Counter(joker_role(str(j.get("key") or ""), j.get("edition"), j.get("ability")) for j in jokers)

    def dynamic_keep_value(self, j: dict[str, Any], ante: int, counts: Counter[str]) -> float:
        key = str(j.get("key") or "")
        role = joker_role(key, j.get("edition"), j.get("ability"))
        a = j.get("ability") or {}
        base = _base_joker_score(key, ante)
        ed = str(j.get("edition") or "").lower()
        if "negative" in ed:
            base += 25.0
        elif "poly" in ed:
            base += 11.0
        elif "holo" in ed:
            base += 5.0
        elif "foil" in ed:
            base += 3.5

        if key == "j_popcorn":
            cur_m = float(a.get("mult", 20.0) or 0.0)
            if cur_m <= 8.0:
                base -= 12.0
            elif cur_m <= 12.0:
                base -= 5.0
        elif key == "j_ice_cream":
            ex = a.get("extra")
            cur_c = float(ex.get("chips", 100.0)) if isinstance(ex, dict) else 100.0
            if cur_c <= 40.0:
                base -= 10.0
            elif cur_c <= 65.0:
                base -= 4.5
        elif key == "j_ramen":
            if float(a.get("x_mult", 2.0) or 1.0) <= 1.35:
                base -= 12.0
        elif key == "j_gros_michel" and ante >= 6:
            base -= 3.0

        cur_m = float(a.get("mult", 0.0) or 0.0)
        cur_x = float(a.get("x_mult", 1.0) or 1.0)
        if role == "scaling_mult" and cur_m >= 15.0:
            base += min(12.0, (cur_m - 10.0) * 0.4)
        if role == "xmult" and cur_x >= 1.75:
            base += min(14.0, (cur_x - 1.0) * 5.5)

        if ante >= 4:
            if role in ("xmult", "copy"):
                base += 10.0
            elif role == "scaling_mult":
                base += 4.5
            elif role == "chips" and counts["chips"] == 1:
                base += 3.5
            elif role == "econ" and ante >= 5:
                base -= 6.0
            elif role == "flat_mult" and counts["flat_mult"] >= 2:
                base -= 4.0

        if key in TRAP_JOKERS and "negative" not in ed:
            base -= 14.0
        return base

    def shop_joker_value(self, item: dict[str, Any], ante: int, counts: Counter[str]) -> float:
        key = str(item.get("key") or "")
        role = joker_role(key, item.get("edition"), item.get("ability"))
        base = _base_joker_score(key, ante)
        ed = str(item.get("edition") or "").lower()
        if "negative" in ed:
            base += 20.0
        elif "poly" in ed:
            base += 11.0
        elif "holo" in ed:
            base += 5.0
        elif "foil" in ed:
            base += 3.5
        if key in TRAP_JOKERS and "negative" not in ed:
            return base - 16.0

        n_mult = counts["flat_mult"] + counts["scaling_mult"]
        n_chips = counts["chips"]
        n_xm = counts["xmult"] + counts["copy"]
        if ante <= 2:
            if n_mult == 0 and role in ("flat_mult", "scaling_mult"):
                base += 9.0
            if n_chips == 0 and role == "chips":
                base += 6.0
            if role in ("xmult", "copy"):
                if key in ("j_card_sharp", "j_cavendish", "j_duo", "j_ramen", "j_blueprint", "j_brainstorm", "j_constellation"):
                    base += 5.0
                elif n_mult == 0:
                    base -= 4.0
        else:
            if n_mult == 0 and role in ("flat_mult", "scaling_mult"):
                base += 7.0
            if n_chips == 0 and role == "chips":
                base += 4.5
            if role in ("xmult", "copy"):
                base += 11.0 if n_xm == 0 else (8.5 if n_xm == 1 else (5.5 if n_xm == 2 else 2.0))
            elif role == "scaling_mult" and counts["scaling_mult"] == 0 and ante <= 5:
                base += 5.0
            elif role == "flat_mult" and n_mult >= 2:
                base -= 4.5
            elif role == "chips" and n_chips >= 2:
                base -= 4.5
            elif role == "econ" and ante >= 5:
                base -= 7.0
        return base

    def _pick_consumable_use(self, pv: dict[str, Any], legal: list[Any]) -> tuple[str, dict[str, Any]] | None:
        cons = pv.get("consumables") or []
        hand = pv.get("hand") or []
        best_act, best_sc = None, -1e9
        for a in legal:
            if not isinstance(a, act.UseConsumable):
                continue
            idx = a.card_index
            if not (0 <= idx < len(cons)):
                continue
            ckey = str(cons[idx].get("key") or "")
            lo, hi = TARGET_COUNTS.get(ckey, (0, 0))
            tgts = _pick_tarot_targets(ckey, hand) if hi > 0 else []
            if hi > 0 and not (lo <= len(tgts) <= hi):
                continue
            sc = -1e9
            if ckey in ("c_mercury", "c_uranus"):
                sc = 100.0
            elif ckey in ECON_TAROT_PRIORITY:
                sc = 90.0 - ECON_TAROT_PRIORITY.index(ckey) * 5.0
            elif ckey in ENHANCE_TAROT_PRIORITY and tgts:
                avg_r = sum(RANK_VAL.get(str(hand[t].get("rank") or ""), 5) for t in tgts) / len(tgts)
                unenh = sum(1 for t in tgts if not hand[t].get("key") or hand[t].get("key") == "c_base")
                sc = 60.0 - ENHANCE_TAROT_PRIORITY.index(ckey) * 4.0 + avg_r + unenh * 3.0
            elif ckey in PLANET_KEYS:
                sc = 40.0
            if sc > best_sc:
                best_sc = sc
                best_act = ("use_consumable", {"index": idx, "targets": tgts})
        return best_act if best_sc > 0 else None

    def choose_action(self, env: HumanBalatroEnv) -> tuple[str, dict[str, Any]]:
        pv = env._pv
        legal = list(env._legal)
        phase = str(pv.get("phase") or "")

        if phase != self.last_phase:
            if phase == "shop":
                self.shop_swaps = 0
                self.shop_rerolls = 0
                self.pending_buy_key = None
            elif phase == "blind_select":
                self.round_played_types = set()
            self.last_phase = phase

        if phase == "blind_select":
            return "select_blind", {}
        if phase == "round_eval":
            return "cash_out", {}
        if phase == "selecting_hand":
            return self._choose_selecting_hand(env, pv, legal)
        if phase == "shop":
            return self._choose_shop(pv, legal)
        if phase == "pack_opening":
            return self._choose_pack(pv, legal)
        return "next_round", {}

    def _choose_selecting_hand(self, env: HumanBalatroEnv, pv: dict[str, Any], legal: list[Any]) -> tuple[str, dict[str, Any]]:
        bl = pv.get("blind") or {}
        jokers = pv.get("jokers") or []
        g_info = pv.get("game") or {}
        ante = int(g_info.get("ante", 1))
        if bl.get("key") == "bl_final_leaf" and not bl.get("disabled") and len(jokers) >= 2:
            counts = self._build_counts(jokers)
            sellable = [a.card_index for a in legal if isinstance(a, act.SellCard) and a.area == "jokers"]
            if sellable:
                wi = min(sellable, key=lambda i: self.dynamic_keep_value(jokers[i], ante, counts))
                return "sell_card", {"area": "jokers", "index": wi}

        cons_use = self._pick_consumable_use(pv, legal)
        if cons_use is not None:
            return cons_use

        hand = pv.get("hand") or []
        cur = pv.get("current_round") or {}
        hands_left = max(1, int(cur.get("hands_left", 1)))
        discards_left = int(cur.get("discards_left", 0))
        rem_chips = max(1.0, float(bl.get("chips", 300)) - float(g_info.get("chips", 0)))
        owned_keys = {str(j.get("key") or "") for j in jokers}
        has_pair_scaler = bool(owned_keys & PAIR_SCALERS)
        has_twopair_scaler = bool(owned_keys & TWOPAIR_SCALERS)
        has_card_sharp = "j_card_sharp" in owned_keys
        has_ramen = "j_ramen" in owned_keys

        bl_key, bl_dis = str(bl.get("key") or ""), bool(bl.get("disabled"))
        must_5 = (bl_key == "bl_psychic" and not bl_dis and len(hand) >= 5)
        forced_idx = next((i for i, c in enumerate(hand) if c.get("forced")), None)
        can_discard = any(isinstance(a, act.Discard) for a in legal) and discards_left > 0

        game = env._game
        assert game is not None
        scored_plays: list[tuple[tuple[int, ...], str, float]] = []
        max_raw_score = 0.0
        for k in ([5] if must_5 else range(1, min(5, len(hand)) + 1)):
            for ct in itertools.combinations(range(len(hand)), k):
                if forced_idx is not None and forced_idx not in ct:
                    continue
                try:
                    sc = game.preview_play(ct)
                    tot, htype = float(sc.total), str(sc.hand_type)
                except Exception:
                    continue
                if tot > max_raw_score:
                    max_raw_score = tot
                scored_plays.append((ct, htype, tot))

        if not scored_plays:
            return "play_hand", {"cards": [0]}

        best_ct, best_util, best_ht, best_score = scored_plays[0][0], -1e18, "High Card", 0.0
        for ct, htype, tot in scored_plays:
            clears = tot >= rem_chips
            sel_hold_pen = sum(card_hold_value(hand[idx]) for idx in ct)
            splash_bonus = 0.015 * len(ct) if not clears else 0.0
            scale_bonus = 0.0
            if has_card_sharp and not clears and not self.round_played_types:
                if htype == "Pair" and tot >= 0.45 * max_raw_score:
                    scale_bonus += 0.35 * max_raw_score
            if htype == "Pair" and has_pair_scaler and (clears or tot >= 0.85 * max_raw_score):
                scale_bonus += 0.14 * max_raw_score
            elif htype == "Two Pair" and has_twopair_scaler and (clears or tot >= 0.85 * max_raw_score):
                scale_bonus += 0.14 * max_raw_score

            if clears:
                util = 1e9 + scale_bonus - 500.0 * sel_hold_pen + tot * 1e-4
            else:
                util = tot + scale_bonus - 0.03 * max(1.0, max_raw_score) * sel_hold_pen + splash_bonus * max(1.0, max_raw_score)
            if util > best_util:
                best_util, best_ct, best_ht, best_score = util, ct, htype, tot

        best_ratio = max_raw_score / rem_chips
        best_clears = max_raw_score >= rem_chips
        pace = rem_chips / hands_left

        want_discard = False
        if can_discard:
            if best_clears:
                want_discard = False
            elif hands_left == 1:
                want_discard = True
            elif has_ramen and best_ht != "High Card" and best_score >= 0.85 * pace:
                want_discard = False
            elif ante >= 4:
                if best_ht == "High Card":
                    want_discard = True
                elif best_score < 0.70 * pace and not has_pair_scaler:
                    want_discard = True
            else:
                if best_ht == "High Card" or best_score < 1.05 * pace:
                    want_discard = True
                elif hands_left >= 3 and discards_left >= 2 and best_ratio < 0.50:
                    if not (best_ht == "Pair" and has_pair_scaler):
                        want_discard = True

        if not want_discard:
            self.round_played_types.add(best_ht)
            return "play_hand", {"cards": list(best_ct)}

        rank_counts = Counter(str(c.get("rank") or "") for c in hand)
        suit_counts = Counter(str(c.get("suit") or "") for c in hand if not c.get("face_down"))
        dom_suit = suit_counts.most_common(1)[0][0] if suit_counts else None
        chasing_flush = (ante <= 2 and not has_pair_scaler and dom_suit is not None and suit_counts[dom_suit] >= 4 and best_ht in ("High Card", "Pair"))
        straight_draw = find_best_straight_draw(hand) if (not chasing_flush and ante <= 2 and not has_pair_scaler and best_ht == "High Card") else set()

        def disc_score(idx: int) -> float:
            c = hand[idx]
            sc = 0.0
            if str(c.get("seal") or "").lower() == "purple":
                sc += 14.0
            if c.get("debuff"):
                sc += 8.0
            if chasing_flush:
                sc += -14.0 if c.get("suit") == dom_suit else 6.0
            elif straight_draw:
                sc += -12.0 if idx in straight_draw else 6.0
            else:
                rk = str(c.get("rank") or "")
                if rank_counts[rk] >= 2:
                    sc -= 10.0 * rank_counts[rk]
            sc -= 2.0 * card_hold_value(c)
            sc += (15.0 - RANK_VAL.get(str(c.get("rank") or ""), 7)) * 0.35
            return sc

        ranked_d = sorted(range(len(hand)), key=lambda i: -disc_score(i))
        best_d, best_dv = [ranked_d[0]], -1e18
        for n_d in range(1, min(5, len(hand)) + 1):
            cand = ranked_d[:n_d]
            if forced_idx is not None and forced_idx not in cand:
                cand = (cand + [forced_idx]) if n_d < 5 else (cand[:4] + [forced_idx])
            sb = 1.5 if 3 <= len(cand) <= 5 else (-2.0 if len(cand) == 1 else 0.0)
            v = sum(disc_score(idx) for idx in cand) + sb
            if v > best_dv:
                best_dv, best_d = v, sorted(set(cand))[:5]
        return "discard", {"cards": best_d}

    def _choose_shop(self, pv: dict[str, Any], legal: list[Any]) -> tuple[str, dict[str, Any]]:
        cons_use = self._pick_consumable_use(pv, legal)
        if cons_use is not None:
            return cons_use

        jokers = pv.get("jokers") or []
        if self.shop_swaps < 8 and len(jokers) >= 2:
            swap_l = {a.idx for a in legal if isinstance(a, act.SwapJokersLeft)}
            for idx in range(1, len(jokers)):
                if idx in swap_l and jokers[idx - 1].get("key") != "j_blueprint" and is_xmult_joker(jokers[idx - 1]) and not is_xmult_joker(jokers[idx]):
                    self.shop_swaps += 1
                    return "swap_joker", {"index": idx, "direction": "left"}

        g_info = pv.get("game") or {}
        cur = pv.get("current_round") or {}
        dollars = int(g_info.get("dollars", 0))
        ante = int(g_info.get("ante", 1))
        reroll_cost = int(cur.get("reroll_cost", 5))
        n_jokers = len(jokers)
        j_slots = int(g_info.get("joker_slots", 5))
        counts = self._build_counts(jokers)
        n_xmult = counts["xmult"] + counts["copy"]
        n_scoring = counts["flat_mult"] + counts["scaling_mult"] + counts["chips"] + n_xmult

        if ante == 8:
            interest_floor = 0
        elif ante == 7 and n_xmult < 2:
            interest_floor = 5
        elif ante == 6 and n_xmult < 2:
            interest_floor = 10
        elif ante == 1:
            interest_floor = 0 if n_scoring < 2 else 15
        elif ante == 2 and n_scoring < 2:
            interest_floor = 0
        else:
            interest_floor = 25

        shop = pv.get("shop") or {}
        s_cards = shop.get("jokers") or []
        s_bst = shop.get("boosters") or []
        s_vch = shop.get("vouchers") or []

        bau_idxs = [a.shop_index for a in legal if isinstance(a, act.BuyAndUse)]
        best_bu, best_bu_sc = None, -1e9
        for et in bau_idxs:
            if not (0 <= et < len(s_cards)):
                continue
            item = s_cards[et]
            key, cost = str(item.get("key") or ""), int(item.get("cost", 3))
            sc = -1e9
            if key == "c_mercury":
                sc = 100.0
            elif key == "c_uranus":
                sc = 90.0
            elif key == "c_hermit" and (dollars - cost) >= 5:
                sc = 95.0
            elif key == "c_temperance" and sum(int(j.get("sell_cost", 2)) for j in jokers) > cost + 2:
                sc = 92.0
            elif key in ("c_wheel_of_fortune", "c_emperor", "c_high_priestess", "c_fool") and (dollars - cost >= interest_floor or ante >= 7):
                sc = 70.0
            if sc > best_bu_sc and (key in ("c_hermit", "c_temperance") or dollars - cost >= interest_floor or (key == "c_mercury" and dollars >= 10)):
                best_bu_sc, best_bu = sc, et
        if best_bu is not None and best_bu_sc > 0:
            return "buy_and_use", {"index": best_bu, "targets": []}

        buy_idxs = [a.shop_index for a in legal if isinstance(a, act.BuyCard)]
        best_buy, best_val = None, -1e9
        for et in buy_idxs:
            if not (0 <= et < len(s_cards)):
                continue
            item = s_cards[et]
            key = str(item.get("key") or "")
            if not key.startswith("j_"):
                continue
            val = self.shop_joker_value(item, ante, counts)
            cost = int(item.get("cost", 5))
            if self.pending_buy_key == key:
                thresh = -5.0
            elif ante <= 2 and n_scoring < 2:
                thresh = 2.0
            elif n_jokers < 4:
                thresh = 7.0
            else:
                thresh = 9.5
            breaks_floor = (dollars >= interest_floor and (dollars - cost) < interest_floor)
            if breaks_floor and val < 15.0 and not (ante <= 2 and n_scoring < 2):
                continue
            if val >= thresh and val > best_val:
                best_val, best_buy = val, et
        if best_buy is not None:
            self.pending_buy_key = None
            return "buy_card", {"index": best_buy}

        has_joker_buy = any(0 <= et < len(s_cards) and str(s_cards[et].get("key") or "").startswith("j_") for et in buy_idxs)
        sell_j = [a.card_index for a in legal if isinstance(a, act.SellCard) and a.area == "jokers"]
        if sell_j and not has_joker_buy and n_jokers >= j_slots and self.pending_buy_key is None:
            sellable = sorted((self.dynamic_keep_value(jokers[et], ante, counts), et, jokers[et]) for et in sell_j if 0 <= et < n_jokers)
            if sellable:
                worst_keep, worst_idx, worst_j = sellable[0]
                best_cand, best_gain = None, 2.0
                for item in s_cards:
                    if not str(item.get("key") or "").startswith("j_"):
                        continue
                    cost = int(item.get("cost", 6))
                    if dollars + int(worst_j.get("sell_cost", 2)) < cost:
                        continue
                    adj = Counter(counts)
                    adj[joker_role(str(worst_j.get("key") or ""), worst_j.get("edition"), worst_j.get("ability"))] -= 1
                    gain = self.shop_joker_value(item, ante, adj) - worst_keep
                    if (dollars + int(worst_j.get("sell_cost", 2)) - cost) < interest_floor and gain < 6.0 and ante < 6:
                        continue
                    if gain > best_gain:
                        best_gain, best_cand = gain, str(item.get("key") or "")
                if best_cand is not None:
                    self.pending_buy_key = best_cand
                    return "sell_card", {"area": "jokers", "index": worst_idx}

        for a in legal:
            if isinstance(a, act.RedeemVoucher) and 0 <= a.card_index < len(s_vch):
                vk = str(s_vch[a.card_index].get("key") or "")
                vc = int(s_vch[a.card_index].get("cost", 10))
                if vk in S_TIER_VOUCHERS and (dollars - vc >= interest_floor or (ante >= 6 and dollars >= vc)):
                    return "redeem_voucher", {"index": a.card_index}

        open_idxs = [a.card_index for a in legal if isinstance(a, act.OpenBooster)]
        best_b, best_bm = None, -1e9
        for et in open_idxs:
            if not (0 <= et < len(s_bst)):
                continue
            b = s_bst[et]
            bk, cost = str(b.get("key") or ""), int(b.get("cost", 4))
            is_cel, is_buf, is_arc = "celestial" in bk, "buffoon" in bk, "arcana" in bk
            if not (is_cel or is_buf or is_arc):
                continue
            bm = 10.0 if is_cel else (8.0 if (is_buf and n_jokers < j_slots) else (6.0 if is_arc else 2.0))
            can_open = (dollars - cost >= interest_floor) or (ante <= 2 and n_scoring < 2 and is_buf) or (is_cel and dollars - cost >= max(15, interest_floor - 5))
            if can_open and bm > best_bm:
                best_bm, best_b = bm, et
        if best_b is not None:
            return "open_booster", {"index": best_b}

        if any(isinstance(a, act.Reroll) for a in legal) and self.shop_rerolls < 8:
            if dollars - reroll_cost >= interest_floor and (ante >= 2 or n_scoring == 0):
                self.shop_rerolls += 1
                return "reroll", {}

        return "next_round", {}

    def _choose_pack(self, pv: dict[str, Any], legal: list[Any]) -> tuple[str, dict[str, Any]]:
        pick_idxs = [a.card_index for a in legal if isinstance(a, act.PickPackCard)]
        if not pick_idxs:
            return "skip_pack", {}
        pk = pv.get("pack") or {}
        pack_cards = pk.get("cards") or []
        hand = pv.get("hand") or []
        ante = int((pv.get("game") or {}).get("ante", 1))
        counts = self._build_counts(pv.get("jokers") or [])

        best_act, best_sc = ("skip_pack", {}), -1e9
        for et in pick_idxs:
            if not (0 <= et < len(pack_cards)):
                continue
            c = pack_cards[et]
            key = str(c.get("key") or "")
            lo, hi = TARGET_COUNTS.get(key, (0, 0))
            tgts = _pick_tarot_targets(key, hand) if hi > 0 else []
            if hi > 0 and not (lo <= len(tgts) <= hi):
                continue
            sc = 0.0
            if key == "c_mercury":
                sc = 1000.0
            elif key == "c_uranus":
                sc = 900.0
            elif key == "c_pluto":
                sc = 500.0
            elif key in ECON_TAROT_PRIORITY:
                sc = 850.0 - ECON_TAROT_PRIORITY.index(key) * 40.0
            elif key in ENHANCE_TAROT_PRIORITY:
                bonus = (sum(RANK_VAL.get(str(hand[t].get("rank") or ""), 5) for t in tgts) / max(1, len(tgts)) + 3.0 * sum(1 for t in tgts if not hand[t].get("key") or hand[t].get("key") == "c_base")) if tgts else 0.0
                sc = 720.0 - ENHANCE_TAROT_PRIORITY.index(key) * 35.0 + bonus
            elif key.startswith("j_"):
                sc = 200.0 + self.shop_joker_value(c, ante, counts) * 10.0
            elif key in PLANET_KEYS:
                sc = 110.0
            else:
                sc = RANK_VAL.get(str(c.get("rank") or ""), 5) + card_hold_value(c) * 3.0
            if sc > best_sc:
                best_sc = sc
                best_act = ("pick_pack", {"index": et, "targets": tgts})
        return best_act


def harvest_won_ante8_turns(
    seeds: list[str],
    *,
    target_wins: int = 30,
    max_turns_per_seed: int = 600,
) -> dict[str, Any]:
    """Harvest offline `TRAIN_SEEDS` turns ONLY from episodes with `summ.won_ante8 == True`."""
    t0 = time.perf_counter()
    bot = RuleBotV3Harvester()
    won_turns: list[dict[str, Any]] = []
    wins, played = 0, 0

    for seed in seeds:
        if wins >= target_wins:
            break
        played += 1
        env = HumanBalatroEnv(back="b_red", stake=1, endless=True, max_turns=max_turns_per_seed, enable_thinking=False)
        obs = env.reset(str(seed))
        bot.reset_episode()
        ep_turns: list[dict[str, Any]] = []

        while not env._done and not env.won_ante8:
            pv = env._pv
            phase = str(pv.get("phase") or "")
            ante = int((pv.get("game") or {}).get("ante", 1))
            tool, args = bot.choose_action(env)
            out = env.step(f"<tool_call>\n{json.dumps({'name': tool, 'arguments': args})}\n</tool_call>")
            if out.legal_ok:
                ep_turns.append({"seed": str(seed), "phase": phase, "ante": ante, "obs": obs, "tool": tool, "args": args})
            elif not env._done:
                fb_t, fb_a = ("skip_pack", {}) if phase == "pack_opening" else (("next_round", {}) if phase == "shop" else ("play_hand", {"cards": [0]}))
                out = env.step(f"<tool_call>\n{json.dumps({'name': fb_t, 'arguments': fb_a})}\n</tool_call>")
            obs = out.observation

        summ = env.finalize_episode()
        if summ.won_ante8:
            wins += 1
            won_turns.extend(ep_turns)

    elapsed = time.perf_counter() - t0
    wr = 100.0 * wins / max(1, played)
    print(f"[RuleBotV3Harvester] {wins}/{played} Ante-8 wins ({wr:.1f}%) | {len(won_turns)} won turns | {elapsed:.1f}s ({played/max(elapsed,1e-6):.2f} seeds/s)", flush=True)
    return {"wins": wins, "played": played, "win_rate": round(wr, 2), "elapsed_sec": round(elapsed, 2), "turns": won_turns}
