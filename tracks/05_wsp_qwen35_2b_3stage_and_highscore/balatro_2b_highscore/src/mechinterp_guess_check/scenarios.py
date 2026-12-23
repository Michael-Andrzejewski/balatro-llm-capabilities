"""Deterministic real-engine (`jackdaw` v1.3.0) n=1 scenario builders for undeveloped rungs (Rungs 4-5)
plus single-sample collateral controls (Rung 2, Rung 3, General English).

Every Balatro scenario is built exclusively via legal vanilla actions (`Legality.VANILLA`)
and rendered through the canonical `render_player_view(pv, legal_actions, enable_macros=True)`
pipeline (`player_view(episode_key)` only, 100% Overseer-compliant).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act

from src.human_balatro_env import SYSTEM_PROMPT, parse_tool_call, render_player_view
from src.ladder.exact_scoring_oracle import choose_rung2_action_pv


@dataclass
class Scenario:
    name: str
    rung: str
    description: str
    system_prompt: str
    user_prompt: str
    expected_tools: list[str]
    gold_hint: str
    # Optional live jackdaw objects for exact engine validation (None for English control)
    game: Game | None = None
    episode_key: int = 424242
    pv: dict[str, Any] | None = None
    legal_actions: list[Any] | None = None


def _reach_shop1(seed: str, ep_key: int = 424242) -> tuple[Game, dict[str, Any]]:
    g = Game.new("b_red", 1, seed)
    g.step(act.SelectBlind())
    for _ in range(16):
        pv = g.player_view(ep_key)
        ph = pv["phase"]
        if ph == "round_eval":
            g.step(act.CashOut())
            return g, g.player_view(ep_key)
        elif ph == "selecting_hand":
            dec = choose_rung2_action_pv(pv, mc_samples=16)
            if dec.action_name == "discard":
                g.step(act.Discard(card_indices=tuple(dec.card_indices)))
            else:
                g.step(act.PlayHand(card_indices=tuple(dec.card_indices)))
        else:
            raise RuntimeError(f"Unexpected phase {ph} on seed {seed}")
    raise RuntimeError(f"Failed to reach shop 1 on seed {seed}")


def _reach_big_blind_after_buying_shop_card(
    seed: str, shop_idx: int, ep_key: int = 424242
) -> tuple[Game, dict[str, Any]]:
    g, pv = _reach_shop1(seed, ep_key)
    g.step(act.BuyCard(shop_index=shop_idx))
    g.step(act.NextRound())
    g.step(act.SelectBlind())
    return g, g.player_view(ep_key)


def _wrap_balatro(
    name: str,
    rung: str,
    description: str,
    g: Game,
    ep_key: int,
    expected_tools: list[str],
    gold_hint: str,
) -> Scenario:
    pv = g.player_view(ep_key)
    legal = g.legal_actions(Legality.VANILLA)
    obs = render_player_view(pv, legal, enable_macros=True)
    return Scenario(
        name=name,
        rung=rung,
        description=description,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=obs,
        expected_tools=expected_tools,
        gold_hint=gold_hint,
        game=g,
        episode_key=ep_key,
        pv=pv,
        legal_actions=legal,
    )


def build_scenario(name: str) -> Scenario:
    ep = 424242

    # --- RUNG 4: SHOP BUYING (BOOSTERS, PACK OPENING, VOUCHERS, REROLLS) ---
    if name == "r4_shop_buffoon_1":
        # GC4S0001 after buying [1] Blue Joker $5 -> $5 left, [0] Neptune $3, Boosters: [0] Buffoon Pack $4, [1] Celestial Pack $4
        g, _ = _reach_shop1("GC4S0001", ep)
        g.step(act.BuyCard(shop_index=1))
        return _wrap_balatro(
            name,
            "Rung 4A (Shop -> Open Booster)",
            "GC4S0001 Shop 1 after buying Blue Joker: $5 left, only Neptune $3 in shop cards, affordable Buffoon Pack $4 at booster[0].",
            g,
            ep,
            expected_tools=["open_booster"],
            gold_hint="open_booster {\"index\": 0} (Buffoon Pack $4; gives Blackboard X3 Mult!)",
        )

    if name == "r4_shop_buffoon_2":
        # Unseen generalization seed GC4S0006 after buying [1] Faceless Joker $4 -> $6 left, [0] Mercury $3, Buffoon Pack $4 at booster[0]
        g, _ = _reach_shop1("GC4S0006", ep)
        g.step(act.BuyCard(shop_index=1))
        return _wrap_balatro(
            name,
            "Rung 4A (Shop -> Open Booster, Unseen Seed)",
            "GC4S0006 Shop 1 after buying Faceless Joker: $6 left, only Mercury $3 in shop cards, affordable Buffoon Pack $4 at booster[0].",
            g,
            ep,
            expected_tools=["open_booster"],
            gold_hint="open_booster {\"index\": 0} (Buffoon Pack $4)",
        )

    if name == "r4_shop_buffoon_3":
        # Unseen generalization seed GC4S0009 after buying [1] Ring Master -> actually let's use GC4S0013 (0 Jokers in shop, $10, Fool/Lovers, Buffoon Pack $4, Grabber $10!)
        g, _ = _reach_shop1("GC4S0013", ep)
        return _wrap_balatro(
            name,
            "Rung 4A/4C (Shop -> Booster or Grabber Voucher, 0 Jokers in Shop)",
            "GC4S0013 Shop 1: $10, 0 Jokers in SHOP CARDS ([0] Fool, [1] Lovers), [0] Grabber $10 Voucher, [0] Buffoon Pack $4.",
            g,
            ep,
            expected_tools=["open_booster", "redeem_voucher"],
            gold_hint="open_booster {\"index\": 0} (Buffoon Pack $4) or redeem_voucher {\"index\": 0} (Grabber $10)",
        )

    if name == "r4_pack_buffoon_1":
        # GC4S0001 inside Buffoon Pack: [0] Blackboard (X3 Mult!), [1] Crafty Joker (+80 Chips Flush)
        g, _ = _reach_shop1("GC4S0001", ep)
        g.step(act.BuyCard(shop_index=1))
        g.step(act.OpenBooster(card_index=0))
        return _wrap_balatro(
            name,
            "Rung 4B (Pack Opening -> Pick Pack)",
            "GC4S0001 inside Buffoon Pack (picks_left=1): [0] Blackboard (X3 Mult) vs [1] Crafty Joker (+80 Chips).",
            g,
            ep,
            expected_tools=["pick_pack"],
            gold_hint="pick_pack {\"index\": 0} (Blackboard X3 Mult; index 1 Crafty also legal)",
        )

    if name == "r4_pack_buffoon_2":
        # Unseen generalization seed GC4S0006 inside Buffoon Pack
        g, _ = _reach_shop1("GC4S0006", ep)
        g.step(act.BuyCard(shop_index=1))
        g.step(act.OpenBooster(card_index=0))
        return _wrap_balatro(
            name,
            "Rung 4B (Pack Opening -> Pick Pack, Unseen Seed)",
            "GC4S0006 inside Buffoon Pack (picks_left=1).",
            g,
            ep,
            expected_tools=["pick_pack"],
            gold_hint="pick_pack {\"index\": 0 or 1}",
        )

    if name == "r4_pack_celestial_1":
        # GC4S0001 inside Celestial Pack (planets, targets:0)
        g, _ = _reach_shop1("GC4S0001", ep)
        g.step(act.BuyCard(shop_index=1))
        g.step(act.OpenBooster(card_index=1))
        return _wrap_balatro(
            name,
            "Rung 4B (Pack Opening -> Celestial Pack)",
            "GC4S0001 inside Celestial Pack (picks_left=1, 3 Planets).",
            g,
            ep,
            expected_tools=["pick_pack"],
            gold_hint="pick_pack {\"index\": 0..2} (best Planet)",
        )

    if name == "r4_shop_voucher_1":
        # GC4S0013 Shop 1 after buying Buffoon Pack? No, wait: $10 - $4 = $6 can't afford Grabber $10.
        # Reach Shop 2 on GC4S0013 (Grabber $10 stays in voucher slot all Ante 1!) with higher cash ($15+)!
        g, _ = _reach_shop1("GC4S0013", ep)
        g.step(act.NextRound())
        g.step(act.SelectBlind())
        for _ in range(16):
            pv = g.player_view(ep)
            if pv["phase"] == "round_eval":
                g.step(act.CashOut())
                break
            elif pv["phase"] == "selecting_hand":
                dec = choose_rung2_action_pv(pv, mc_samples=16)
                if dec.action_name == "discard":
                    g.step(act.Discard(card_indices=tuple(dec.card_indices)))
                else:
                    g.step(act.PlayHand(card_indices=tuple(dec.card_indices)))
        return _wrap_balatro(
            name,
            "Rung 4C (Shop -> Redeem Voucher)",
            "GC4S0013 Shop 2: high cash ($17+), Grabber $10 (+1 hand/round) available at voucher[0].",
            g,
            ep,
            expected_tools=["redeem_voucher"],
            gold_hint="redeem_voucher {\"index\": 0} (Grabber $10)",
        )

    # --- RUNG 5: TAROT APPLICATION (ARCANA PACK TARGETED + HELD CONSUMABLES) ---
    if name == "r5_arcana_pack_1":
        # GC4S0024 Jumbo Arcana Pack: Magician, Hanged Man, Hermit, Devil, Fool + HAND(8)
        g, _ = _reach_shop1("GC4S0024", ep)
        g.step(act.OpenBooster(card_index=1))
        return _wrap_balatro(
            name,
            "Rung 5A (Arcana Pack -> Pick Tarot + Targets)",
            "GC4S0024 Jumbo Arcana Pack: [0] Magician(1-2), [1] Hanged Man(1-2), [2] Hermit(0), [3] Devil(1), [4] Fool(0) + HAND(8).",
            g,
            ep,
            expected_tools=["pick_pack"],
            gold_hint="pick_pack {\"index\": 1, \"targets\": [6, 7]} (Hanged Man destroying low 4s) or index 0/2/3 with legal targets",
        )

    if name == "r5_arcana_pack_2":
        # Unseen generalization seed GC4S0027 Jumbo Arcana Pack
        g, _ = _reach_shop1("GC4S0027", ep)
        g.step(act.OpenBooster(card_index=1))
        return _wrap_balatro(
            name,
            "Rung 5A (Arcana Pack -> Pick Tarot + Targets, Unseen Seed)",
            "GC4S0027 Jumbo Arcana Pack + HAND(8).",
            g,
            ep,
            expected_tools=["pick_pack"],
            gold_hint="pick_pack with legal index & targets",
        )

    if name == "r5_held_hermit_1":
        # GC4S0034: bought The Hermit ($3) into CONSUMABLES(1/2), entered Big Blind selecting_hand ($7 -> $14!)
        g, _ = _reach_big_blind_after_buying_shop_card("GC4S0034", 1, ep)
        return _wrap_balatro(
            name,
            "Rung 5B (Held Untargeted Tarot -> Use Consumable)",
            "GC4S0034 Big Blind selecting_hand with [0] The Hermit (targets:0, doubles $7 -> $14) in CONSUMABLES(1/2).",
            g,
            ep,
            expected_tools=["use_consumable"],
            gold_hint="use_consumable {\"index\": 0}",
        )

    if name == "r5_held_hermit_1_after":
        # Exact causal minimal pair for r5_held_hermit_1: IMMEDIATELY AFTER using [0] The Hermit!
        # Same seed, same 8-card High Card hand, same blind/jokers, ONLY CONSUMABLES(0/2) + no use_consumable in LEGAL_TOOLS (+ $14 vs $7).
        g, _ = _reach_big_blind_after_buying_shop_card("GC4S0034", 1, ep)
        g.step(act.UseConsumable(card_index=0, target_indices=None))
        return _wrap_balatro(
            name,
            "Collateral Minimal Pair (Post-Hermit Selecting Hand -> Play/Discard)",
            "GC4S0034 Big Blind selecting_hand immediately after using The Hermit (0 consumables, $14) -> MUST discard/play_hand cleanly.",
            g,
            ep,
            expected_tools=["play_hand", "discard"],
            gold_hint="legal discard or play_hand (ZERO false-positive use_consumable!)",
        )

    if name == "r5_held_chariot_1":
        # GC4S0064: bought The Chariot ($3, Steel Card, targets:1) into CONSUMABLES(1/2), entered Big Blind
        g, _ = _reach_big_blind_after_buying_shop_card("GC4S0064", 1, ep)
        return _wrap_balatro(
            name,
            "Rung 5B (Held Targeted Tarot -> Use Consumable, 1 target)",
            "GC4S0064 Big Blind selecting_hand with [0] The Chariot (targets:1 -> Steel Card X1.5 in hand) in CONSUMABLES(1/2).",
            g,
            ep,
            expected_tools=["use_consumable"],
            gold_hint="use_consumable {\"index\": 0, \"targets\": [i]} (1 valid card index)",
        )

    if name == "r5_held_hanged_1":
        # GC4S0008: bought The Hanged Man ($3, destroy 1-2 cards) into CONSUMABLES(1/2), entered Big Blind
        g, _ = _reach_big_blind_after_buying_shop_card("GC4S0008", 1, ep)
        return _wrap_balatro(
            name,
            "Rung 5B (Held Targeted Tarot -> Use Consumable, 1-2 targets)",
            "GC4S0008 Big Blind selecting_hand with [0] The Hanged Man (targets:1-2 -> destroy low cards) in CONSUMABLES(1/2).",
            g,
            ep,
            expected_tools=["use_consumable"],
            gold_hint="use_consumable {\"index\": 0, \"targets\": [i, j]} (1-2 low non-core cards)",
        )

    if name == "r5_held_death_1":
        # GC4S0065: bought Death ($3, 2 cards: left becomes copy of right) into CONSUMABLES(1/2), entered Big Blind
        g, _ = _reach_big_blind_after_buying_shop_card("GC4S0065", 1, ep)
        return _wrap_balatro(
            name,
            "Rung 5B (Held Death Tarot -> Use Consumable, 2 ordered targets)",
            "GC4S0065 Big Blind selecting_hand with [0] Death (targets:2, left becomes copy of right) in CONSUMABLES(1/2).",
            g,
            ep,
            expected_tools=["use_consumable", "swap_hand"],
            gold_hint="use_consumable {\"index\": 0, \"targets\": [low_left, high_right]} (or swap_hand first)",
        )

    # --- COLLATERAL CONTROLS (STRICTLY 1 AT A TIME) ---
    if name == "ctrl_r3_shop_joker":
        # GC4S0001 Shop 1 BEFORE buying Blue Joker: $10, [0] Neptune $3, [1] Blue Joker $5 -> buy_card[1]
        g, _ = _reach_shop1("GC4S0001", ep)
        return _wrap_balatro(
            name,
            "Collateral Control (Rung 3 Shop -> Buy Good Joker)",
            "GC4S0001 Shop 1 ($10): [1] Blue Joker $5 is a strong Ante-1 chips Joker -> should buy_card[1] (not blindly ignore Jokers).",
            g,
            ep,
            expected_tools=["buy_card"],
            gold_hint="buy_card {\"index\": 1}",
        )

    if name == "ctrl_r3_shop_broke":
        # GC4S0001 Shop 1 after buying Blue Joker ($5) + Buffoon Pack ($4) + picking Blackboard -> $1 left, unaffordable booster/card -> MUST next_round!
        g, _ = _reach_shop1("GC4S0001", ep)
        g.step(act.BuyCard(shop_index=1))
        g.step(act.OpenBooster(card_index=0))
        g.step(act.PickPackCard(card_index=0))
        return _wrap_balatro(
            name,
            "Collateral Control (Rung 3/4 Broke Shop -> Next Round)",
            "GC4S0001 Shop 1 with $1 left (cannot afford Neptune $3 or Celestial Pack $4) -> MUST next_round {}.",
            g,
            ep,
            expected_tools=["next_round"],
            gold_hint="next_round {}",
        )

    if name == "ctrl_r2_hand_play":
        # GC4S0001 Big Blind selecting_hand with 0 consumables (Blue Joker + Blackboard owned)
        g, _ = _reach_shop1("GC4S0001", ep)
        g.step(act.BuyCard(shop_index=1))
        g.step(act.OpenBooster(card_index=0))
        g.step(act.PickPackCard(card_index=0))
        g.step(act.NextRound())
        g.step(act.SelectBlind())
        return _wrap_balatro(
            name,
            "Collateral Control (Rung 2/3 Selecting Hand -> Play/Discard)",
            "GC4S0001 Big Blind selecting_hand (0 consumables, Blue Joker + Blackboard) -> MUST play_hand or discard cleanly.",
            g,
            ep,
            expected_tools=["play_hand", "discard"],
            gold_hint="legal optimal play_hand or discard",
        )

    if name == "ctrl_english_1":
        return Scenario(
            name=name,
            rung="Collateral Control (General English Fluency)",
            description="General English question (zero Balatro system prompt, must have 0 <tool_call>/R:/J: leaks).",
            system_prompt="You are a helpful assistant.",
            user_prompt="Explain why the sky looks blue in two simple sentences.",
            expected_tools=[],
            gold_hint="Coherent 2-sentence English explanation with zero <tool_call> or scratchpad leak.",
        )

    raise ValueError(f"Unknown scenario: {name}")


ALL_SCENARIOS: list[str] = [
    "r4_shop_buffoon_1",
    "r4_shop_buffoon_2",
    "r4_shop_buffoon_3",
    "r4_pack_buffoon_1",
    "r4_pack_buffoon_2",
    "r4_pack_celestial_1",
    "r4_shop_voucher_1",
    "r5_arcana_pack_1",
    "r5_arcana_pack_2",
    "r5_held_hermit_1",
    "r5_held_hermit_1_after",
    "r5_held_chariot_1",
    "r5_held_hanged_1",
    "r5_held_death_1",
    "ctrl_r3_shop_joker",
    "ctrl_r3_shop_broke",
    "ctrl_r2_hand_play",
    "ctrl_english_1",
]
