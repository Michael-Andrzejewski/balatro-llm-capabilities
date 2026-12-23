"""Pure-Python, Zero-GPU Balatro Rule-Bot v2 distilled via Mechinterp on Ambition-exp12.

Upgrades over v1 (23.3% / 13.62 blinds) driven directly by exp12 divergence autopsy:
1. Dynamic Joker Power & Build-Role Valuation:
   - Reads live j.ability (decaying Popcorn/Ice Cream/Ramen vs scaled Supernova/Green/Trousers/Constellation)
   - Balances build slots (+Chips, +Mult/Scaler, xMult) with strong marginal bonus for 1st/2nd xMult
   - Active SwapBuy lifecycle matching exp12's 2.33 upgrades/run
2. Ante 1-2 Survival & Smart Discard Logic:
   - Buys cheap survival +Mult/+Chips in Ante 1-2 instead of dying with $15 and 0 Jokers
   - Matches exp12's exact Play/Discard curve (ratio >= 0.50 in Ante 1-3; Pair/Two Pair >= 0.25 in Ante 4-8)
   - Chases 4-to-a-Flush in Ante 1-2 when holding no strong pair/scaler
3. Ante 6-8 Survival Spend-Down:
   - Preserves $25 interest engine in Antes 2-5, then spends down in Antes 6-8 when lacking xMult
4. Full Pack & Consumable Handling:
   - Picks & uses Mercury/Uranus, Econ Tarots, and Glass/Steel/Mult Tarots on high cards

Zero neural network, zero GPU, 100% deterministic CPU execution on jackdaw.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

BALATRO_BOT_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
EXP12_ANALYSIS_DIR = Path(
    r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\exp12_analysis"
)
OUT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-rulebot-mechinterp")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BALATRO_BOT_ROOT))

from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from src.center_meta import _ECON_JOKERS, _SCALING_MULT, _SCALING_XMULT, _XMULT_JOKERS

AT_PLAY = int(ActionType.PlayHand)
AT_DISCARD = int(ActionType.Discard)
AT_SELECT_BLIND = int(ActionType.SelectBlind)
AT_SKIP_BLIND = int(ActionType.SkipBlind)
AT_CASH_OUT = int(ActionType.CashOut)
AT_REROLL = int(ActionType.Reroll)
AT_NEXT_ROUND = int(ActionType.NextRound)
AT_SKIP_PACK = int(ActionType.SkipPack)
AT_BUY_CARD = int(ActionType.BuyCard)
AT_SELL_JOKER = int(ActionType.SellJoker)
AT_SELL_CONS = int(ActionType.SellConsumable)
AT_USE_CONS = int(ActionType.UseConsumable)
AT_REDEEM_VOUCHER = int(ActionType.RedeemVoucher)
AT_OPEN_BOOSTER = int(ActionType.OpenBooster)
AT_PICK_PACK = int(ActionType.PickPackCard)
AT_SWAP_JOKER_L = int(ActionType.SwapJokersLeft)
AT_SWAP_JOKER_R = int(ActionType.SwapJokersRight)
AT_BUY_AND_USE = int(ActionType.BuyAndUse)

RANK_VAL = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "10": 10, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
}

PAIR_SCALERS = {
    "j_supernova", "j_green_joker", "j_card_sharp", "j_duo",
    "j_jolly", "j_sly", "j_ride_the_bus", "j_half",
}
TWOPAIR_SCALERS = {"j_trousers", "j_mad", "j_clever"}

CHIPS_JOKERS = {
    "j_stuntman", "j_blue_joker", "j_banner", "j_ice_cream", "j_sly",
    "j_odd_todd", "j_scary_face", "j_crafty", "j_clever", "j_bull",
    "j_runner", "j_square", "j_wee", "j_castle", "j_hiker", "j_walkie_talkie",
    "j_arrow_head", "j_wily", "j_devious", "j_stone",
}

COPY_JOKERS = {"j_blueprint", "j_brainstorm"}

XMULT_KEYS = set(_XMULT_JOKERS) | set(_SCALING_XMULT) | {
    "j_card_sharp", "j_duo", "j_cavendish", "j_constellation", "j_hologram",
    "j_ramen", "j_seeing_double", "j_acrobat", "j_blackboard", "j_drivers_license",
    "j_steel_joker", "j_glass", "j_campfire", "j_baseball", "j_vampire",
    "j_throwback", "j_obelisk", "j_photograph", "j_baron", "j_triboulet",
    "j_canio", "j_yorick", "j_lucky_cat", "j_ancient", "j_idol",
    "j_trio", "j_family", "j_order", "j_tribe", "j_flower_pot",
    "j_stencil", "j_madness", "j_hit_the_road", "j_bloodstone",
}

AVOID_JOKERS = {
    "j_ceremonial", "j_madness", "j_seance", "j_superposition", "j_obelisk",
    "j_stencil", "j_credit_card", "j_loyalty_card", "j_8_ball", "j_matador",
    "j_luchador", "j_diet_cola", "j_mr_bones", "j_invisible", "j_showman",
    "j_pareidolia", "j_shortcut", "j_four_fingers", "j_smeared", "j_splash",
    "j_juggler", "j_drunkard", "j_troubadour", "j_merry_andy", "j_oops",
}

ECON_TAROT_PRIORITY = [
    "c_hermit",
    "c_temperance",
    "c_wheel_of_fortune",
    "c_fool",
    "c_high_priestess",
    "c_emperor",
]

ENHANCE_TAROT_PRIORITY = [
    "c_justice",     # Glass (x2!)
    "c_chariot",     # Steel (x1.5!)
    "c_empress",     # +4 Mult
    "c_hierophant",  # +30 Chips
    "c_magician",    # Lucky
    "c_devil",       # Gold
    "c_death",       # Copy card
    "c_strength",    # Rank up
]


def load_extracted_tables() -> dict[str, Any]:
    jr = json.loads((EXP12_ANALYSIS_DIR / "joker_rankings.json").read_text(encoding="utf-8"))
    return {
        "joker_buy_a2": {x["key"]: float(x["buy_margin_a2"]) for x in jr["jokers_by_buy_margin"]},
        "joker_buy_a5": {x["key"]: float(x["buy_margin_a5"]) for x in jr["jokers_by_buy_margin"]},
        "joker_keep": {x["key"]: float(x["keep_margin"]) for x in jr["jokers_by_buy_margin"]},
        "booster_margin": {x["key"]: float(x["buy_margin"]) for x in jr["boosters"]},
        "tarot_margin": {x["key"]: float(x["buy_margin"]) for x in jr["tarots"]},
        "planet_margin": {x["key"]: float(x["buy_margin"]) for x in jr["planets"]},
        "spectral_margin": {x["key"]: float(x["buy_margin"]) for x in jr["spectrals"]},
    }


def joker_role(key: str, edition=None, ability=None) -> str:
    ed = str(edition).lower() if edition else ""
    if "polychrome" in ed:
        return "xmult"
    if key in COPY_JOKERS:
        return "copy"
    if key in XMULT_KEYS:
        return "xmult"
    if ability:
        if float(ability.get("x_mult", 1.0) or 1.0) > 1.01:
            return "xmult"
    if key in _SCALING_MULT or key in ("j_supernova", "j_green_joker", "j_trousers", "j_ride_the_bus", "j_abstract", "j_swashbuckler", "j_flash", "j_red_card", "j_fortune_teller", "j_bootstraps"):
        return "scaling_mult"
    if key in CHIPS_JOKERS:
        return "chips"
    if key in _ECON_JOKERS:
        return "econ"
    return "flat_mult"


def is_xmult_joker(joker) -> bool:
    return joker_role(joker.key, joker.edition, joker.ability) in ("xmult", "copy")


def card_hold_value(card) -> float:
    val = 0.0
    if card.key == "m_steel":
        val += 8.0
    elif card.key == "m_gold":
        val += 6.0
    elif card.key == "m_glass":
        val += 3.0
    elif card.key and card.key != "c_base":
        val += 1.5
    if card.seal:
        s = str(card.seal).lower()
        if s == "blue":
            val += 7.0
        elif s == "purple":
            val -= 4.0
        elif s in ("red", "gold"):
            val += 3.0
    if card.edition:
        val += 2.5
    return val


def _extract_numeric_extra(extra) -> float | None:
    if isinstance(extra, (int, float)):
        return float(extra)
    if isinstance(extra, dict):
        for k in ("x_mult", "Xmult", "mult", "chips", "s_mult"):
            if k in extra and isinstance(extra[k], (int, float)):
                return float(extra[k])
    return None


class Exp12RuleBotV2:
    """Mechinterp-upgraded pure-Python rule-bot (v2)."""

    def __init__(self, tables: dict[str, Any]):
        self.t = tables
        self.shop_swaps = 0
        self.shop_rerolls = 0
        self.last_phase = None
        self.pending_buy_key: str | None = None

    def reset_episode(self):
        self.shop_swaps = 0
        self.shop_rerolls = 0
        self.last_phase = None
        self.pending_buy_key = None

    def _base_joker_score(self, key: str, ante: int) -> float:
        if ante <= 3:
            return self.t["joker_buy_a2"].get(key, 0.0)
        return self.t["joker_buy_a5"].get(key, 0.0)

    def _build_counts(self, jokers) -> dict[str, int]:
        counts = Counter()
        for j in jokers:
            counts[joker_role(j.key, j.edition, j.ability)] += 1
        return counts

    def dynamic_keep_value(self, j, ante: int, counts: dict[str, int]) -> float:
        """Estimate live value of an owned Joker accounting for decay, scaling, edition, and build role."""
        key = j.key
        role = joker_role(key, j.edition, j.ability)
        a = j.ability or {}
        base = 0.5 * self.t["joker_keep"].get(key, 0.0) + 0.5 * self._base_joker_score(key, ante)

        # Edition bonus
        ed = str(j.edition).lower() if j.edition else ""
        if "polychrome" in ed:
            base += 10.0
        elif "holographic" in ed:
            base += 5.0
        elif "foil" in ed:
            base += 3.5
        elif "negative" in ed:
            base += 20.0  # Free slot! Never sell Negative!

        # Live decay penalties (matching exp12's 140 SwapBuy upgrades!)
        if key == "j_popcorn":
            cur_m = float(a.get("mult", 20.0) or 0.0)
            if cur_m <= 8.0:
                base -= 10.0
            elif cur_m <= 12.0:
                base -= 4.0
        elif key == "j_ice_cream":
            ex = a.get("extra")
            cur_c = float(ex.get("chips", 100.0)) if isinstance(ex, dict) else 100.0
            if cur_c <= 40.0:
                base -= 9.0
            elif cur_c <= 65.0:
                base -= 4.0
        elif key == "j_ramen":
            cur_x = float(a.get("x_mult", 2.0) or 1.0)
            if cur_x <= 1.35:
                base -= 10.0
        elif key == "j_turtle_bean":
            base -= 8.0
        elif key == "j_egg":
            # Egg is good for Temperance/Swashbuckler early, weak late if no xMult
            base -= 5.0 if ante >= 5 else 1.0

        # Live scaling bonuses
        cur_m = float(a.get("mult", 0.0) or 0.0)
        cur_x = float(a.get("x_mult", 1.0) or 1.0)
        if role == "scaling_mult" and cur_m >= 15.0:
            base += min(10.0, (cur_m - 10.0) * 0.35)
        if role == "xmult" and cur_x >= 1.75:
            base += min(12.0, (cur_x - 1.0) * 5.0)

        # Role value in late game (Ante 4+)
        if ante >= 4:
            if role in ("xmult", "copy"):
                base += 8.5
            elif role == "scaling_mult":
                base += 4.0
            elif role == "chips" and counts["chips"] == 1:
                base += 3.0
            elif role == "econ" and ante >= 6:
                base -= 5.0
            elif role == "flat_mult" and counts["flat_mult"] >= 2:
                base -= 3.5

        if key in AVOID_JOKERS:
            base -= 8.0

        return base

    def shop_joker_value(self, item, ante: int, counts: dict[str, int], n_jokers: int) -> float:
        """Estimate marginal value of buying a shop/pack Joker given current lineup."""
        key = item.key
        role = joker_role(key, item.edition, item.ability)
        base = self._base_joker_score(key, ante)

        ed = str(item.edition).lower() if item.edition else ""
        if "negative" in ed:
            base += 18.0
        elif "polychrome" in ed:
            base += 10.0
        elif "holographic" in ed:
            base += 5.0
        elif "foil" in ed:
            base += 3.5

        if key in AVOID_JOKERS and "negative" not in ed:
            base -= 10.0

        # Build-composition synergy bonuses!
        n_mult = counts["flat_mult"] + counts["scaling_mult"]
        n_chips = counts["chips"]
        n_xm = counts["xmult"] + counts["copy"]

        if n_mult == 0 and role in ("flat_mult", "scaling_mult"):
            base += 8.0  # Desperately need first +Mult in Ante 1-2!
        if n_chips == 0 and role == "chips":
            base += 5.0
        if role in ("xmult", "copy"):
            if n_xm == 0:
                base += 10.0 if ante >= 3 else 6.0
            elif n_xm == 1:
                base += 8.0 if ante >= 4 else 4.0
            elif n_xm == 2:
                base += 5.0 if ante >= 5 else 2.0
        elif role == "scaling_mult" and counts["scaling_mult"] == 0 and ante <= 5:
            base += 5.0
        elif role == "flat_mult" and n_mult >= 2 and ante >= 4:
            base -= 4.0
        elif role == "chips" and n_chips >= 2:
            base -= 4.0
        elif role == "econ" and ante >= 6:
            base -= 6.0

        return base

    def choose_action(self, env: BalatroGymnasiumEnv) -> int:
        g = env.game
        actions = env._action_table
        phase = g.phase

        if phase != self.last_phase:
            if phase == "shop":
                self.shop_swaps = 0
                self.shop_rerolls = 0
                self.pending_buy_key = None
            self.last_phase = phase

        if phase == "blind_select":
            for i, a in enumerate(actions):
                if a.action_type == AT_SELECT_BLIND:
                    return i
            return 0

        if phase == "round_eval":
            for i, a in enumerate(actions):
                if a.action_type == AT_CASH_OUT:
                    return i
            return 0

        if phase == "selecting_hand":
            return self._choose_selecting_hand(g, actions)

        if phase == "shop":
            return self._choose_shop(g, actions)

        if phase == "pack_opening":
            return self._choose_pack(g, actions)

        return 0

    def _choose_selecting_hand(self, g, actions) -> int:
        # 0. Use any helpful consumable in hand (Planet, Econ Tarot, or Glass/Steel/Mult Tarot)
        use_indices = [i for i, a in enumerate(actions) if a.action_type == AT_USE_CONS]
        if use_indices:
            best_u = self._pick_best_consumable_use(g, actions, use_indices)
            if best_u is not None:
                return best_u

        play_indices = [i for i, a in enumerate(actions) if a.action_type == AT_PLAY]
        discard_indices = [i for i, a in enumerate(actions) if a.action_type == AT_DISCARD]
        if not play_indices:
            return 0

        rem_chips = max(1.0, float(g.blind.chips) - float(g.chips))
        owned_keys = {j.key for j in g.jokers}
        has_pair_scaler = bool(owned_keys & PAIR_SCALERS)
        has_twopair_scaler = bool(owned_keys & TWOPAIR_SCALERS)
        hand = list(g.hand)

        scored_plays = []
        max_raw_score = 0.0
        for i in play_indices:
            ct = actions[i].card_target
            sc = g.preview_play(ct)
            tot = float(sc.total)
            if tot > max_raw_score:
                max_raw_score = tot
            scored_plays.append((i, ct, sc.hand_type, tot))

        best_play_idx = play_indices[0]
        best_play_utility = -1e18
        best_hand_type = "High Card"

        for i, ct, htype, tot in scored_plays:
            clears = tot >= rem_chips
            sel_hold_penalty = sum(card_hold_value(hand[idx]) for idx in ct)
            n_sel = len(ct)
            splash_bonus = 0.015 * n_sel if not clears else 0.0

            scale_bonus = 0.0
            if htype == "Pair" and has_pair_scaler and (clears or tot >= 0.85 * max_raw_score):
                scale_bonus += 0.14 * max_raw_score
            elif htype == "Two Pair" and has_twopair_scaler and (clears or tot >= 0.85 * max_raw_score):
                scale_bonus += 0.14 * max_raw_score

            if clears:
                util = 1e9 + scale_bonus - 500.0 * sel_hold_penalty + tot * 1e-4
            else:
                util = (
                    tot
                    + scale_bonus
                    - 0.03 * max(1.0, max_raw_score) * sel_hold_penalty
                    + splash_bonus * max(1.0, max_raw_score)
                )

            if util > best_play_utility:
                best_play_utility = util
                best_play_idx = i
                best_hand_type = htype

        best_ratio = max_raw_score / rem_chips
        best_clears = max_raw_score >= rem_chips

        # Rule SH-1 (v2): Match exp12's exact empirical Play vs Discard curve!
        want_discard = False
        if discard_indices and g.discards_left > 0:
            if best_clears:
                want_discard = False
            elif g.hands_left == 1:
                # Last hand and doesn't clear -> MUST discard to fish for a clear!
                want_discard = True
            elif g.ante >= 4:
                # Ante 4-8: exp12 plays Pair/Two Pair 88-89%, discards High Card 78%
                if best_hand_type == "High Card":
                    want_discard = True
                elif best_ratio < 0.22 and not has_pair_scaler:
                    want_discard = True
            else:
                # Ante 1-3: exp12 Play rate jumps from 25.8% -> 52.3% at ratio=0.50
                if best_ratio < 0.50:
                    # Exception: if we already have Pair scalers and have a Pair with ratio >= 0.35, play it!
                    if not (best_hand_type == "Pair" and has_pair_scaler and best_ratio >= 0.35):
                        want_discard = True

        if not want_discard:
            return best_play_idx

        # Rule SH-3 (v2): Smart Discard (Flush draw in Ante 1-2, keep pairs/high cards/enhanced)
        rank_counts = Counter(c.rank for c in hand)
        suit_counts = Counter(c.suit for c in hand)
        dominant_suit = suit_counts.most_common(1)[0][0] if suit_counts else None
        # Chase 4-to-a-flush in Ante 1-2 if we don't have a Pair scaler or Two Pair
        chasing_flush = (
            g.ante <= 2
            and not has_pair_scaler
            and dominant_suit is not None
            and suit_counts[dominant_suit] >= 4
            and best_hand_type in ("High Card", "Pair")
        )

        def discard_card_desirability(idx: int) -> float:
            c = hand[idx]
            score = 0.0
            if c.seal and str(c.seal).lower() == "purple":
                score += 14.0
            if chasing_flush:
                if c.suit == dominant_suit:
                    score -= 14.0
                else:
                    score += 6.0
            else:
                if rank_counts[c.rank] >= 2:
                    score -= 10.0 * rank_counts[c.rank]
            score -= 2.0 * card_hold_value(c)
            score += (15.0 - RANK_VAL.get(c.rank, 7)) * 0.35
            return score

        best_disc_idx = discard_indices[0]
        best_disc_val = -1e18
        for i in discard_indices:
            ct = actions[i].card_target
            n_d = len(ct)
            size_bonus = 1.5 if 3 <= n_d <= 5 else (-2.0 if n_d == 1 else 0.0)
            val = sum(discard_card_desirability(idx) for idx in ct) + size_bonus
            if val > best_disc_val:
                best_disc_val = val
                best_disc_idx = i
        return best_disc_idx

    def _pick_best_consumable_use(self, g, actions, use_indices) -> int | None:
        hand = list(g.hand)
        best_i = None
        best_sc = -1e9
        for i in use_indices:
            a = actions[i]
            et = a.entity_target
            if et is None or et >= len(g.consumables):
                continue
            ckey = g.consumables[et].key
            sc = -1e9
            if ckey in ("c_mercury", "c_uranus"):
                sc = 100.0
            elif ckey in ECON_TAROT_PRIORITY:
                sc = 90.0 - ECON_TAROT_PRIORITY.index(ckey) * 5.0
            elif ckey in ENHANCE_TAROT_PRIORITY and a.card_target:
                # Apply Glass/Steel/Mult/Bonus to highest-rank unenhanced cards!
                targets = [hand[idx] for idx in a.card_target if 0 <= idx < len(hand)]
                if targets:
                    avg_r = sum(RANK_VAL.get(c.rank, 5) for c in targets) / len(targets)
                    unenh = sum(1 for c in targets if not c.key or c.key == "c_base")
                    sc = 60.0 - ENHANCE_TAROT_PRIORITY.index(ckey) * 4.0 + avg_r + unenh * 3.0
            elif ckey.startswith("c_") and ckey in self.t["planet_margin"]:
                # Use any planet card sitting in consumables
                sc = 40.0
            if sc > best_sc:
                best_sc = sc
                best_i = i
        return best_i if best_sc > 0 else None

    def _choose_shop(self, g, actions) -> int:
        by_type: dict[int, list[int]] = {}
        for i, a in enumerate(actions):
            by_type.setdefault(a.action_type, []).append(i)

        # 0. Use helpful consumables
        if AT_USE_CONS in by_type:
            best_u = self._pick_best_consumable_use(g, actions, by_type[AT_USE_CONS])
            if best_u is not None:
                return best_u

        # 1. Joker ordering: +Chips / +Mult left of xMult (and Blueprint/Brainstorm next to best xMult!)
        if AT_SWAP_JOKER_L in by_type and self.shop_swaps < 8 and len(g.jokers) >= 2:
            for idx in range(1, len(g.jokers)):
                left_j = g.jokers[idx - 1]
                cur_j = g.jokers[idx]
                if is_xmult_joker(left_j) and not is_xmult_joker(cur_j):
                    for i in by_type[AT_SWAP_JOKER_L]:
                        if actions[i].entity_target == idx:
                            self.shop_swaps += 1
                            return i

        dollars = int(g.dollars)
        ante = int(g.ante)
        reroll_cost = int(g.to_dict().get("current_round", {}).get("reroll_cost", 5))
        n_jokers = len(g.jokers)
        counts = self._build_counts(g.jokers)
        n_xmult = counts["xmult"] + counts["copy"]

        # Dynamic interest floor: protect $25 in Antes 2-5, spend down in Ante 6-8 if lacking xMult!
        if ante == 8:
            interest_floor = 0
        elif ante >= 6 and n_xmult < 2:
            interest_floor = 10
        elif ante == 1:
            interest_floor = 0 if n_jokers < 2 else 15
        else:
            interest_floor = 25

        # 2. BuyAndUse Mercury / Uranus / top Econ Tarots
        if AT_BUY_AND_USE in by_type:
            best_bu = None
            best_bu_score = -1e9
            for i in by_type[AT_BUY_AND_USE]:
                et = actions[i].entity_target
                if et is None or et >= len(g.shop_jokers):
                    continue
                item = g.shop_jokers[et]
                key = item.key
                cost = int(item.cost)
                sc = -1e9
                if key == "c_mercury":
                    sc = 100.0
                elif key == "c_uranus":
                    sc = 90.0
                elif key == "c_hermit" and (dollars - cost) >= 5:
                    sc = 95.0  # Net positive money!
                elif key == "c_temperance":
                    total_sell = sum(int(j.sell_cost) for j in g.jokers)
                    if total_sell > cost + 2:
                        sc = 92.0
                elif key in ("c_wheel_of_fortune", "c_emperor", "c_high_priestess", "c_fool"):
                    if dollars - cost >= interest_floor or ante >= 7:
                        sc = 70.0
                if sc > best_bu_score:
                    # Don't break $25 floor for planets unless Ante >= 6 or Mercury when rich
                    if key in ("c_hermit", "c_temperance") or dollars - cost >= interest_floor or (key == "c_mercury" and dollars >= 10):
                        best_bu_score = sc
                        best_bu = i
            if best_bu is not None and best_bu_score > 0:
                return best_bu

        # 3. BuyCard (Jokers) using dynamic build-aware shop_joker_value!
        if AT_BUY_CARD in by_type:
            best_buy = None
            best_val = -1e9
            for i in by_type[AT_BUY_CARD]:
                et = actions[i].entity_target
                if et is None or et >= len(g.shop_jokers):
                    continue
                item = g.shop_jokers[et]
                if not item.key.startswith("j_"):
                    continue
                val = self.shop_joker_value(item, ante, counts, n_jokers)
                cost = int(item.cost)
                # Thresholds: Ante 1-2 survival is much looser when n_jokers < 2!
                if self.pending_buy_key == item.key:
                    thresh = -5.0
                elif ante <= 2 and n_jokers < 2:
                    thresh = 2.0
                elif n_jokers < 4:
                    thresh = 7.0
                else:
                    thresh = 9.5

                breaks_floor = (dollars >= interest_floor and (dollars - cost) < interest_floor)
                # Allow breaking interest floor for survival in Ante 1-2 or S-tier / xMult jokers (val >= 14.0)
                if breaks_floor and val < 14.0 and not (ante <= 2 and n_jokers < 2):
                    continue
                if val >= thresh and val > best_val:
                    best_val = val
                    best_buy = i
            if best_buy is not None:
                self.pending_buy_key = None
                return best_buy

        # 3b. Active SwapBuyJoker (via SellJoker) when slots are full!
        # Matches exp12's 2.33 swaps/run: replace decayed Popcorn/Ice Cream or weak flat Mult with xMult/scalers
        has_joker_buy_slot = any(
            actions[i].entity_target is not None
            and actions[i].entity_target < len(g.shop_jokers)
            and g.shop_jokers[actions[i].entity_target].key.startswith("j_")
            for i in by_type.get(AT_BUY_CARD, [])
        )
        if AT_SELL_JOKER in by_type and not has_joker_buy_slot and n_jokers >= 5 and self.pending_buy_key is None:
            sellable = []
            for i in by_type[AT_SELL_JOKER]:
                et = actions[i].entity_target
                if et is not None and 0 <= et < n_jokers and not g.jokers[et].eternal:
                    j = g.jokers[et]
                    kv = self.dynamic_keep_value(j, ante, counts)
                    sellable.append((kv, i, j))
            if sellable:
                sellable.sort(key=lambda x: x[0])
                worst_keep, worst_sell_action, worst_j = sellable[0]
                best_cand = None
                best_gain = 2.5  # Require clear upgrade margin
                for item in g.shop_jokers:
                    if not item.key.startswith("j_"):
                        continue
                    cost = int(item.cost)
                    if dollars + int(worst_j.sell_cost) < cost:
                        continue
                    # Compute marginal value assuming worst_j is removed
                    adj_counts = Counter(counts)
                    adj_counts[joker_role(worst_j.key, worst_j.edition, worst_j.ability)] -= 1
                    new_val = self.shop_joker_value(item, ante, adj_counts, n_jokers - 1)
                    gain = new_val - worst_keep
                    # Don't break $25 floor unless huge upgrade (gain >= 6.0) or Ante >= 6
                    if (dollars + int(worst_j.sell_cost) - cost) < interest_floor and gain < 6.0 and ante < 6:
                        continue
                    if gain > best_gain:
                        best_gain = gain
                        best_cand = item.key
                if best_cand is not None:
                    self.pending_buy_key = best_cand
                    return worst_sell_action

        # 4. OpenBooster (Celestial, Buffoon, Arcana)
        if AT_OPEN_BOOSTER in by_type:
            best_b = None
            best_bm = -1e9
            for i in by_type[AT_OPEN_BOOSTER]:
                et = actions[i].entity_target
                if et is None or et >= len(g.shop_boosters):
                    continue
                b = g.shop_boosters[et]
                bm = self.t["booster_margin"].get(b.key, 0.0)
                cost = int(b.cost)
                is_celestial = "celestial" in b.key
                is_buffoon = "buffoon" in b.key
                is_arcana = "arcana" in b.key
                if not (is_celestial or is_buffoon or is_arcana):
                    continue
                # Respect interest floor except early Buffoon when < 2 jokers or Ante 6+ spend-down
                can_open = (
                    (dollars - cost >= interest_floor)
                    or (ante <= 2 and n_jokers < 2 and is_buffoon)
                    or (is_celestial and dollars - cost >= max(15, interest_floor - 5))
                )
                if can_open and bm > best_bm:
                    best_bm = bm
                    best_b = i
            if best_b is not None:
                return best_b

        # 5. Reroll excess cash above interest_floor (cap at 6 per shop)
        if AT_REROLL in by_type and self.shop_rerolls < 6:
            if dollars - reroll_cost >= interest_floor:
                # In Ante 1, don't burn rerolls if we haven't built econ yet unless 0 jokers
                if ante >= 2 or n_jokers == 0:
                    self.shop_rerolls += 1
                    return by_type[AT_REROLL][0]

        # 6. NextRound
        if AT_NEXT_ROUND in by_type:
            return by_type[AT_NEXT_ROUND][0]
        return 0

    def _choose_pack(self, g, actions) -> int:
        pick_indices = [i for i, a in enumerate(actions) if a.action_type == AT_PICK_PACK]
        if not pick_indices:
            return 0

        ante = int(g.ante)
        pack_cards = list(g.pack_cards)
        hand = list(g.hand)
        counts = self._build_counts(g.jokers)
        n_jokers = len(g.jokers)

        best_i = pick_indices[0]
        best_sc = -1e9
        for i in pick_indices:
            a = actions[i]
            et = a.entity_target
            if et is None or et >= len(pack_cards):
                continue
            c = pack_cards[et]
            key = c.key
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
                # Score card-targeted Tarots (Justice Glass, Chariot Steel, Empress, Hierophant)
                bonus = 0.0
                if a.card_target:
                    targets = [hand[idx] for idx in a.card_target if 0 <= idx < len(hand)]
                    if targets:
                        bonus = sum(RANK_VAL.get(t.rank, 5) for t in targets) / len(targets)
                        bonus += 3.0 * sum(1 for t in targets if not t.key or t.key == "c_base")
                sc = 720.0 - ENHANCE_TAROT_PRIORITY.index(key) * 35.0 + bonus
            elif key.startswith("j_"):
                sc = 200.0 + self.shop_joker_value(c, ante, counts, n_jokers) * 10.0
            elif key in self.t["planet_margin"]:
                sc = 100.0 + self.t["planet_margin"][key]
            elif key in self.t["tarot_margin"]:
                sc = 100.0 + self.t["tarot_margin"][key]
            elif key in self.t["spectral_margin"]:
                sc = 100.0 + self.t["spectral_margin"][key]
            else:
                sc = RANK_VAL.get(c.rank, 5) + card_hold_value(c) * 3.0
            if sc > best_sc:
                best_sc = sc
                best_i = i
        return best_i


def benchmark_bot(bot_cls, seeds: list[int], label: str) -> dict[str, Any]:
    tables = load_extracted_tables()
    bot = bot_cls(tables)
    t0 = time.perf_counter()
    results = []
    wins = 0
    total_blinds = 0
    total_antes = 0

    for s in seeds:
        env = BalatroGymnasiumEnv(
            adapter_factory=DirectAdapter,
            reward_fn=ShapedReward(loss=0.0),
            max_steps=2500,
            end_on_win=True,
        )
        env.reset(seed=s)
        bot.reset_episode()
        steps = 0
        done = False
        while not done and steps < 2500:
            act = bot.choose_action(env)
            _, _, terminated, truncated, _ = env.step(act)
            done = terminated or truncated
            steps += 1
        g = env.game
        won = bool(g.won)
        blinds = int(g.round) - (0 if won else 1)
        ante = int(g.ante)
        wins += int(won)
        total_blinds += blinds
        total_antes += ante
        results.append({
            "seed": s,
            "won": won,
            "blinds": blinds,
            "ante": ante,
            "steps": steps,
            "dollars": int(g.dollars),
            "jokers": [j.key for j in g.jokers],
        })

    elapsed = time.perf_counter() - t0
    n = len(seeds)
    summary = {
        "label": label,
        "n_seeds": n,
        "wins": wins,
        "win_rate": round(100.0 * wins / n, 2),
        "mean_blinds": round(total_blinds / n, 2),
        "mean_ante": round(total_antes / n, 2),
        "wall_sec": round(elapsed, 2),
        "seeds_per_sec": round(n / max(elapsed, 1e-6), 2),
        "episodes": results,
    }
    print(
        f"[{label}] {n} seeds in {elapsed:.1f}s ({summary['seeds_per_sec']:.2f} seeds/s) | "
        f"Win Rate: {wins}/{n} ({summary['win_rate']:.1f}%) | "
        f"Mean Blinds: {summary['mean_blinds']:.2f} | Mean Ante: {summary['mean_ante']:.2f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    seeds_60 = list(range(3_000_000, 3_000_060))
    summary = benchmark_bot(Exp12RuleBotV2, seeds_60, "rulebot_v2")
    out_path = OUT_DIR / "rulebot_v2_60seeds.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
