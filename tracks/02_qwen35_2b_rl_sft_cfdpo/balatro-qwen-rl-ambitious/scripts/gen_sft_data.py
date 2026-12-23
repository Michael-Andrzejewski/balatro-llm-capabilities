"""Generate concise Short-CoT (<think> + <tool_call>) Balatro SFT traces from training seeds.

Strictly uses seeds 1..5000 (disjoint from held-out evaluation seeds 10000+).
Produces ~40-80 token grounded reasoning traces across selecting_hand, shop,
pack_opening, and blind_select phases.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.cli.smart_agent import smart_agent
from jackdaw.core import Game

from scripts.benchmark import _action_to_tool_json
from src.balatro_text import (
    RANK_SHORT,
    SUIT_SYMBOL,
    auto_advance_trivial,
    center_name,
    render_state,
)


def _best_hand_preview(game: Game) -> tuple[str, tuple[int, ...], int]:
    """Find highest-scoring legal play in current hand for grounded reasoning."""
    n = len(game.hand)
    if n == 0:
        return "None", (), 0
    forced = [
        i
        for i, c in enumerate(game.hand)
        if getattr(c, "ability", None) and c.ability.get("forced_selection")
    ]
    best_score = -1
    best_type = "High Card"
    best_idx: tuple[int, ...] = tuple(forced) if forced else (0,)
    # Check 5-card combos first, plus smaller combos for pairs/trips/4oak
    for k in range(min(5, n), 0, -1):
        for comb in combinations(range(n), k):
            if forced and not all(f in comb for f in forced):
                continue
            sc = game.preview_play(comb)
            tot = int(getattr(sc, "total", 0))
            if tot > best_score:
                best_score = tot
                best_type = str(getattr(sc, "hand_type", "High Card"))
                best_idx = comb
    return best_type, best_idx, best_score


def _explain_selecting_hand(game: Game, action: Any) -> str:
    need = max(0, int(game.blind.chips - game.chips)) if game.blind else 300
    suits = Counter(SUIT_SYMBOL.get(str(c.suit), "?") for c in game.hand)
    ranks = Counter(RANK_SHORT.get(str(c.rank), str(c.rank)) for c in game.hand)
    top_suit, top_suit_n = suits.most_common(1)[0] if suits else ("?", 0)
    top_rank, top_rank_n = ranks.most_common(1)[0] if ranks else ("?", 0)

    if isinstance(action, act.PlayHand):
        sc = game.preview_play(action.card_indices)
        ht = str(getattr(sc, "hand_type", "Hand"))
        tot = int(getattr(sc, "total", 0))
        idxs = list(action.card_indices)
        return (
            f"Need {need}. Top suit {top_suit}:{top_suit_n}, top rank {top_rank}:{top_rank_n}. "
            f"Play {ht} {idxs} (~{tot} chips)."
        )
    if isinstance(action, act.Discard):
        idxs = list(action.card_indices)
        keep = [i for i in range(len(game.hand)) if i not in idxs]
        return (
            f"Need {need}, {game.discards_left} discards left. "
            f"Top suit {top_suit}:{top_suit_n}, top rank {top_rank}:{top_rank_n}. "
            f"Keep {keep} and discard {idxs} to improve hand."
        )
    if isinstance(action, act.UseConsumable):
        cname = center_name(game.consumables[action.card_index].key)
        return f"Use consumable [{action.card_index}] {cname} before playing."
    if isinstance(action, act.SellCard):
        return f"Sell {action.area}[{action.card_index}] for money/space."
    return f"Need {need}. Take best tactical action."


def _explain_shop_or_other(game: Game, action: Any) -> str:
    phase = str(game.phase)
    if isinstance(action, act.SelectBlind):
        bname = game.blind.key if game.blind else "blind"
        return f"Ante {game.ante}, ${game.dollars}. Select blind ({bname}) to earn money and shop."
    if isinstance(action, act.SkipBlind):
        return f"Ante {game.ante}. Skip blind for the tag reward."
    if isinstance(action, act.BuyCard):
        c = game.shop_jokers[action.shop_index]
        return f"Money ${game.dollars}, Jokers {len(game.jokers)}. Buy [{action.shop_index}] {center_name(c.key)} (${c.cost})."
    if isinstance(action, act.BuyAndUse):
        c = game.shop_jokers[action.shop_index]
        return f"Money ${game.dollars}. Buy and use [{action.shop_index}] {center_name(c.key)} (${c.cost})."
    if isinstance(action, act.OpenBooster):
        c = game.shop_boosters[action.card_index]
        return f"Money ${game.dollars}. Open booster [{action.card_index}] {center_name(c.key)} (${c.cost})."
    if isinstance(action, act.RedeemVoucher):
        c = game.shop_vouchers[action.card_index]
        return f"Money ${game.dollars}. Redeem voucher [{action.card_index}] {center_name(c.key)} (${c.cost})."
    if isinstance(action, act.Reroll):
        return f"Money ${game.dollars}. Reroll shop to look for stronger jokers."
    if isinstance(action, act.NextRound):
        return f"Money ${game.dollars}. Save money/interest and proceed to next round."
    if isinstance(action, act.PickPackCard):
        c = game.pack_cards[action.card_index]
        return f"Pack opening: pick [{action.card_index}] {center_name(c.key)}."
    if isinstance(action, act.SkipPack):
        return "Pack opening: skip remaining pack options."
    if isinstance(action, act.UseConsumable):
        c = game.consumables[action.card_index]
        return f"Use consumable [{action.card_index}] {center_name(c.key)}."
    if isinstance(action, act.SellCard):
        return f"Sell {action.area}[{action.card_index}] for cash or slot."
    return f"Phase {phase}: take best legal action."


def _choose_teacher_action(game: Game) -> Any:
    """Use smart_agent, upgraded with exact best-hand check in selecting_hand."""
    legal = game.legal_actions()
    if not legal:
        return None
    if game.phase == "selecting_hand":
        a = smart_agent(game, legal)
        # If smart_agent chooses PlayHand, verify against exact best hand (occasionally smart_agent is sub-optimal)
        if isinstance(a, act.PlayHand):
            _, best_idx, best_sc = _best_hand_preview(game)
            cur_sc = int(getattr(game.preview_play(a.card_indices), "total", 0))
            if best_sc > cur_sc and best_idx:
                return act.PlayHand(card_indices=best_idx)
        return a
    return smart_agent(game, legal)


def generate_dataset(
    out_path: str,
    target_hand: int = 1050,
    target_other: int = 450,
    seed_start: int = 1,
    seed_end: int = 4000,
) -> None:
    rng = random.Random(42)
    hand_examples: list[dict[str, str]] = []
    other_examples: list[dict[str, str]] = []

    seeds = list(range(seed_start, seed_end))
    rng.shuffle(seeds)

    for s in seeds:
        if len(hand_examples) >= target_hand and len(other_examples) >= target_other:
            break
        g = Game.new(back="b_red", stake=1, seed=f"SFT{s:06d}")
        for _ in range(90):
            auto_advance_trivial(g)
            if g.phase == "game_over" or g.won:
                break
            legal = g.legal_actions()
            if not legal:
                break
            obs = render_state(g)
            action = _choose_teacher_action(g)
            if action is None:
                break

            # Skip trivial non-tool actions if any
            if isinstance(action, (act.SortHand, act.SwapHandLeft, act.SwapHandRight)):
                g.step(action)
                continue

            tool_str = _action_to_tool_json(action)
            if g.phase == "selecting_hand":
                if len(hand_examples) < target_hand and rng.random() < 0.45:
                    think = _explain_selecting_hand(g, action)
                    hand_examples.append(
                        {
                            "phase": "selecting_hand",
                            "state": obs,
                            "completion": f"<think>\n{think}\n</think>\n{tool_str}",
                        }
                    )
            else:
                if len(other_examples) < target_other and rng.random() < 0.45:
                    think = _explain_shop_or_other(g, action)
                    other_examples.append(
                        {
                            "phase": str(g.phase),
                            "state": obs,
                            "completion": f"<think>\n{think}\n</think>\n{tool_str}",
                        }
                    )

            g.step(action)

    all_ex = hand_examples + other_examples
    rng.shuffle(all_ex)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ex in all_ex:
            f.write(json.dumps(ex) + "\n")

    phase_counts = Counter(ex["phase"] for ex in all_ex)
    print(f"Generated {len(all_ex)} Short-CoT examples -> {p.resolve()}")
    print("Phase breakdown:", dict(phase_counts))
    print("\n=== Sample selecting_hand completion ===")
    print(hand_examples[0]["completion"])
    if other_examples:
        print("\n=== Sample shop/other completion ===")
        print(other_examples[0]["completion"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/shortcot_sft_1500.jsonl")
    ap.add_argument("--target-hand", type=int, default=1050)
    ap.add_argument("--target-other", type=int, default=450)
    args = ap.parse_args()
    generate_dataset(args.out, args.target_hand, args.target_other)


if __name__ == "__main__":
    main()
