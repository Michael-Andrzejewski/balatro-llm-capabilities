"""Pure-Python, Zero-GPU Balatro Rule-Bot v1 distilled from Ambition-exp12.

Uses ONLY the static rules and item rankings extracted in:
  weight-space programming experiments/exp12_analysis/exp12_rules_and_heuristics.md
  weight-space programming experiments/exp12_analysis/joker_rankings.json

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
from src.center_meta import _SCALING_MULT, _SCALING_XMULT, _XMULT_JOKERS

# Ground-truth action type constants imported directly from jackdaw.env.ActionType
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

PAIR_SCALERS = {"j_supernova", "j_green_joker", "j_card_sharp", "j_duo", "j_jolly", "j_sly", "j_ride_the_bus"}
TWOPAIR_SCALERS = {"j_trousers", "j_mad", "j_clever"}

ECON_TAROT_PRIORITY = [
    "c_hermit",
    "c_wheel_of_fortune",
    "c_temperance",
    "c_fool",
    "c_high_priestess",
    "c_emperor",
]


def load_extracted_tables() -> dict[str, Any]:
    jr = json.loads((EXP12_ANALYSIS_DIR / "joker_rankings.json").read_text(encoding="utf-8"))
    joker_buy_a2 = {x["key"]: float(x["buy_margin_a2"]) for x in jr["jokers_by_buy_margin"]}
    joker_buy_a5 = {x["key"]: float(x["buy_margin_a5"]) for x in jr["jokers_by_buy_margin"]}
    joker_keep = {x["key"]: float(x["keep_margin"]) for x in jr["jokers_by_buy_margin"]}
    booster_margin = {x["key"]: float(x["buy_margin"]) for x in jr["boosters"]}
    tarot_margin = {x["key"]: float(x["buy_margin"]) for x in jr["tarots"]}
    planet_margin = {x["key"]: float(x["buy_margin"]) for x in jr["planets"]}
    spectral_margin = {x["key"]: float(x["buy_margin"]) for x in jr["spectrals"]}
    return {
        "joker_buy_a2": joker_buy_a2,
        "joker_buy_a5": joker_buy_a5,
        "joker_keep": joker_keep,
        "booster_margin": booster_margin,
        "tarot_margin": tarot_margin,
        "planet_margin": planet_margin,
        "spectral_margin": spectral_margin,
    }


def is_xmult_joker(joker) -> bool:
    if joker.key in _XMULT_JOKERS or joker.key in _SCALING_XMULT:
        return True
    a = joker.ability or {}
    if float(a.get("x_mult", 1.0) or 1.0) > 1.01:
        return True
    if joker.edition and "polychrome" in str(joker.edition).lower():
        return True
    return False


def is_plus_mult_joker(joker) -> bool:
    if is_xmult_joker(joker):
        return False
    a = joker.ability or {}
    if float(a.get("mult", 0.0) or 0.0) > 0.5 or joker.key in _SCALING_MULT:
        return True
    return True  # Default non-xmult left of xmult


def card_hold_value(card) -> float:
    """Higher value = prefer keeping in hand rather than splashing or discarding."""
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
            val -= 4.0  # Purple seal wants to be discarded!
        elif s in ("red", "gold"):
            val += 3.0
    if card.edition:
        val += 2.5
    return val


class Exp12RuleBotV1:
    """First-pass pure-Python rule-bot directly encoding exp12_rules_and_heuristics.md."""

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

    def joker_buy_score(self, key: str, ante: int) -> float:
        if ante <= 3:
            return self.t["joker_buy_a2"].get(key, 0.0)
        return self.t["joker_buy_a5"].get(key, 0.0)

    def joker_keep_score(self, key: str) -> float:
        return self.t["joker_keep"].get(key, 0.0)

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

        # 1. blind_select: Rule BS-1 (100% SelectBlind)
        if phase == "blind_select":
            for i, a in enumerate(actions):
                if a.action_type == AT_SELECT_BLIND:
                    return i
            return 0

        # 2. round_eval: Always CashOut
        if phase == "round_eval":
            for i, a in enumerate(actions):
                if a.action_type == AT_CASH_OUT:
                    return i
            return 0

        # 3. selecting_hand: Rules SH-1, SH-2, SH-3
        if phase == "selecting_hand":
            return self._choose_selecting_hand(g, actions)

        # 4. shop: Rules SP-1, SP-2, SP-3
        if phase == "shop":
            return self._choose_shop(g, actions)

        # 5. pack_opening: Rules PK-1, PK-2
        if phase == "pack_opening":
            return self._choose_pack(g, actions)

        return 0

    def _choose_selecting_hand(self, g, actions) -> int:
        play_indices = [i for i, a in enumerate(actions) if a.action_type == AT_PLAY]
        discard_indices = [i for i, a in enumerate(actions) if a.action_type == AT_DISCARD]

        if not play_indices:
            return 0

        rem_chips = max(1.0, float(g.blind.chips) - float(g.chips))
        owned_keys = {j.key for j in g.jokers}
        has_pair_scaler = bool(owned_keys & PAIR_SCALERS)
        has_twopair_scaler = bool(owned_keys & TWOPAIR_SCALERS)
        hand = list(g.hand)

        best_play_idx = play_indices[0]
        best_play_raw_score = -1.0
        best_play_utility = -1e18
        best_hand_type = "High Card"

        # Evaluate all legal PlayHand actions via jackdaw preview_play
        scored_plays = []
        max_raw_score = 0.0
        for i in play_indices:
            ct = actions[i].card_target
            sc = g.preview_play(ct)
            tot = float(sc.total)
            if tot > max_raw_score:
                max_raw_score = tot
            scored_plays.append((i, ct, sc.hand_type, tot))

        for i, ct, htype, tot in scored_plays:
            clears = tot >= rem_chips
            # Base utility = score
            # If clears, prefer preserving Steel/Gold/Blue Seal held cards & feeding Pair scalers
            held_set = set(range(len(hand))) - set(ct)
            sel_hold_penalty = sum(card_hold_value(hand[idx]) for idx in ct)
            # Splash bonus: playing extra junk cards cycles deck like a mini-discard
            n_sel = len(ct)
            splash_bonus = 0.015 * n_sel if not clears else 0.0

            # Pair / Two Pair scaling tie-break when score is close (>= 85% of max or clears)
            scale_bonus = 0.0
            if htype == "Pair" and has_pair_scaler and (clears or tot >= 0.85 * max_raw_score):
                scale_bonus += 0.12 * max_raw_score
            elif htype == "Two Pair" and has_twopair_scaler and (clears or tot >= 0.85 * max_raw_score):
                scale_bonus += 0.12 * max_raw_score

            # If multiple plays clear the blind, prefer clearing with Pair/Two Pair scaler + preserving hold-value cards
            if clears:
                util = 1e9 + scale_bonus - 500.0 * sel_hold_penalty + tot * 1e-4
            else:
                util = tot + scale_bonus - 0.03 * max(1.0, max_raw_score) * sel_hold_penalty + splash_bonus * max(1.0, max_raw_score)

            if util > best_play_utility:
                best_play_utility = util
                best_play_idx = i
                best_play_raw_score = tot
                best_hand_type = htype

        best_ratio = max_raw_score / rem_chips
        best_clears = max_raw_score >= rem_chips

        # Rule SH-1: Play vs Discard
        want_discard = False
        if discard_indices and g.discards_left > 0:
            if g.ante >= 4:
                if best_hand_type == "High Card":
                    want_discard = True
            else:
                # Ante 1..3: play if ratio >= 0.47 (or clears with < 3 discards left)
                if best_ratio < 0.47:
                    want_discard = True

        if not want_discard:
            return best_play_idx

        # Rule SH-3: Discard 3-5 non-scoring junk cards, keeping pairs, high cards, enhanced/sealed
        rank_counts = Counter(c.rank for c in hand)
        suit_counts = Counter(c.suit for c in hand)
        dominant_suit = suit_counts.most_common(1)[0][0] if suit_counts else None
        chasing_flush = (g.ante <= 2 and dominant_suit is not None and suit_counts[dominant_suit] >= 4)

        def discard_card_desirability(idx: int) -> float:
            c = hand[idx]
            score = 0.0
            if c.seal and str(c.seal).lower() == "purple":
                score += 12.0  # Purple seal gives Tarot on discard!
            # Penalize discarding cards that form pairs
            if rank_counts[c.rank] >= 2:
                score -= 10.0 * rank_counts[c.rank]
            if chasing_flush and c.suit == dominant_suit:
                score -= 8.0
            # Penalize discarding Steel/Gold/Blue seal/edition cards
            score -= 2.0 * card_hold_value(c)
            # Prefer discarding lower ranks
            score += (15.0 - RANK_VAL.get(c.rank, 7)) * 0.35
            return score

        best_disc_idx = discard_indices[0]
        best_disc_val = -1e18
        for i in discard_indices:
            ct = actions[i].card_target
            # Prefer discarding 3-5 cards (mean 3.78 in exp12)
            n_d = len(ct)
            size_bonus = 1.5 if 3 <= n_d <= 5 else (-2.0 if n_d == 1 else 0.0)
            val = sum(discard_card_desirability(idx) for idx in ct) + size_bonus
            if val > best_disc_val:
                best_disc_val = val
                best_disc_idx = i
        return best_disc_idx

    def _choose_shop(self, g, actions) -> int:
        by_type: dict[int, list[int]] = {}
        for i, a in enumerate(actions):
            by_type.setdefault(a.action_type, []).append(i)

        # 0. Use any helpful consumable in hand (Hermit, Temperance, Wheel, Emperor, Fool, High Priestess, Mercury, Uranus)
        if AT_USE_CONS in by_type:
            for i in by_type[AT_USE_CONS]:
                et = actions[i].entity_target
                if et is not None and 0 <= et < len(g.consumables):
                    ckey = g.consumables[et].key
                    if ckey in ("c_mercury", "c_uranus", "c_hermit", "c_temperance", "c_wheel_of_fortune", "c_emperor", "c_high_priestess", "c_fool"):
                        return i

        # 1. Rule SP-3: Joker ordering (+Mult/+Chips left of xMult)
        if AT_SWAP_JOKER_L in by_type and self.shop_swaps < 6 and len(g.jokers) >= 2:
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

        # 2. Rule SP-2.1: BuyAndUse Mercury / Uranus or top econ Tarots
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
                elif key in ECON_TAROT_PRIORITY:
                    # Only buy Hermit/Temperance if profitable or safe
                    if key == "c_hermit" and dollars - cost < 4:
                        sc = -1.0
                    else:
                        sc = 80.0 - ECON_TAROT_PRIORITY.index(key) * 5.0
                if sc > best_bu_score:
                    # Respect $25 floor slightly for non-Mercury/Hermit if we're hovering right at 25..28
                    if key in ("c_mercury", "c_uranus", "c_hermit", "c_temperance") or dollars - cost >= 25 or dollars < 25:
                        best_bu_score = sc
                        best_bu = i
            if best_bu is not None and best_bu_score > 0:
                return best_bu

        # 3. Rule SP-2.2: BuyCard (Jokers)
        if AT_BUY_CARD in by_type:
            best_buy = None
            best_buy_margin = -1e9
            for i in by_type[AT_BUY_CARD]:
                et = actions[i].entity_target
                if et is None or et >= len(g.shop_jokers):
                    continue
                item = g.shop_jokers[et]
                if not item.key.startswith("j_"):
                    continue
                margin = self.joker_buy_score(item.key, ante)
                cost = int(item.cost)
                # Threshold: buy strong jokers; be looser when we have < 4 jokers
                thresh = 3.5 if n_jokers < 3 else (6.0 if n_jokers < 5 else 10.0)
                if self.pending_buy_key == item.key:
                    thresh = -5.0  # Just sold a joker to buy this one!
                # Respect $25 interest floor unless joker is Tier-1 (>= 10.0) or we have < 3 jokers
                breaks_interest = (dollars >= 25 and (dollars - cost) < 25)
                if breaks_interest and margin < 10.0 and n_jokers >= 3:
                    continue
                if margin >= thresh and margin > best_buy_margin:
                    best_buy_margin = margin
                    best_buy = i
            if best_buy is not None:
                self.pending_buy_key = None
                return best_buy

        # 3b. SwapBuyJoker via SellJoker when slots are full (n_jokers >= 5 and no AT_BUY_CARD for jokers)
        if AT_SELL_JOKER in by_type and n_jokers >= 5 and self.pending_buy_key is None:
            # Find best affordable (after sell) shop joker
            sellable = []
            for i in by_type[AT_SELL_JOKER]:
                et = actions[i].entity_target
                if et is not None and 0 <= et < n_jokers and not g.jokers[et].eternal:
                    j = g.jokers[et]
                    sellable.append((self.joker_keep_score(j.key), i, j))
            if sellable:
                sellable.sort(key=lambda x: x[0])
                worst_keep, worst_sell_action, worst_j = sellable[0]
                for item in g.shop_jokers:
                    if not item.key.startswith("j_"):
                        continue
                    if dollars + int(worst_j.sell_cost) < int(item.cost):
                        continue
                    bm = self.joker_buy_score(item.key, ante)
                    if bm >= 10.0 and bm > worst_keep + 3.5:
                        self.pending_buy_key = item.key
                        return worst_sell_action

        # 4. Rule SP-2.3: OpenBooster (Celestial, Buffoon, Arcana)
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
                # Prefer Celestial, Buffoon, Arcana
                is_core_pack = any(tag in b.key for tag in ("celestial", "buffoon", "arcana"))
                if not is_core_pack and bm < 2.0:
                    continue
                # Money check matching exp12: open aggressively when dollars >= 22, or early ante >= 8, or need jokers
                can_open = (
                    (dollars - cost >= 20)
                    or (ante <= 2 and dollars >= 8)
                    or (n_jokers < 3 and "buffoon" in b.key)
                    or ("celestial" in b.key and dollars - cost >= 15)
                )
                if can_open and bm > best_bm:
                    best_bm = bm
                    best_b = i
            if best_b is not None:
                return best_b

        # 5. Rule SP-2.4: Skip Vouchers (99.6% skipped in exp12)

        # 6. Rule SP-1: Reroll above $25 interest cap
        if AT_REROLL in by_type and self.shop_rerolls < 6:
            if dollars - reroll_cost >= 25:
                self.shop_rerolls += 1
                return by_type[AT_REROLL][0]

        # 7. NextRound
        if AT_NEXT_ROUND in by_type:
            return by_type[AT_NEXT_ROUND][0]
        return 0

    def _choose_pack(self, g, actions) -> int:
        pick_indices = [i for i, a in enumerate(actions) if a.action_type == AT_PICK_PACK]
        if not pick_indices:
            return 0

        best_i = pick_indices[0]
        best_sc = -1e9
        ante = int(g.ante)
        pack_cards = list(g.pack_cards)

        for i in pick_indices:
            et = actions[i].entity_target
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
                sc = 800.0 - ECON_TAROT_PRIORITY.index(key) * 50.0
            elif key.startswith("j_"):
                sc = 200.0 + self.joker_buy_score(key, ante) * 10.0
            elif key in self.t["planet_margin"]:
                sc = 100.0 + self.t["planet_margin"][key]
            elif key in self.t["tarot_margin"]:
                sc = 100.0 + self.t["tarot_margin"][key]
            elif key in self.t["spectral_margin"]:
                sc = 100.0 + self.t["spectral_margin"][key]
            else:
                # Playing card from Standard pack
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
    summary = benchmark_bot(Exp12RuleBotV1, seeds_60, "rulebot_v1")
    out_path = OUT_DIR / "rulebot_v1_60seeds.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")
