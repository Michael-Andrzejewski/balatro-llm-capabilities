"""Generate rich, index-grouped CoT Balatro traces (fixing Flush/Straight blindness + shop voucher trap).

Key upgrades over v1 Short-CoT:
1. Explicitly lists suit index groups (e.g. H:[0,2,4,5,7]) and rank pair/trip index groups
   (e.g. K:[1,3], 9:[4,6]) inside <think> so Qwen3.5-2B never misses a 5-card Flush or Full House.
2. Upgrades shop teacher to prioritize +Mult / xMult / Chips Jokers and Planet scaling over
   early utility vouchers (Director's Cut, Telescope, etc.) when Joker slots are empty.
3. Filters to high-performing runs (>=6 blinds beaten) strictly on training seeds 1..9000.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.cli.smart_agent import smart_agent
from jackdaw.core import Game
from jackdaw.engine import data as jdata

from scripts.benchmark import _action_to_tool_json
from src.balatro_text import (
    RANK_SHORT,
    SUIT_SYMBOL,
    auto_advance_trivial,
    center_name,
    center_tooltip,
    render_state,
)

_CENTERS = jdata.load("centers")


def _hand_groups(game: Game) -> tuple[str, str]:
    by_suit: dict[str, list[int]] = defaultdict(list)
    by_rank: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(game.hand):
        if getattr(c, "face_down", False):
            continue
        by_suit[SUIT_SYMBOL.get(str(c.suit), "?")].append(i)
        by_rank[RANK_SHORT.get(str(c.rank), str(c.rank))].append(i)
    suit_parts = [
        f"{s}:{idxs}" for s, idxs in sorted(by_suit.items(), key=lambda kv: -len(kv[1])) if len(idxs) >= 3
    ]
    rank_parts = [
        f"{r}:{idxs}" for r, idxs in sorted(by_rank.items(), key=lambda kv: -len(kv[1])) if len(idxs) >= 2
    ]
    return (
        " ".join(suit_parts) if suit_parts else "none>=3",
        " ".join(rank_parts) if rank_parts else "none>=2",
    )


def _best_hand_preview(game: Game) -> tuple[str, tuple[int, ...], int]:
    n = len(game.hand)
    if n == 0:
        return "None", (), 0
    forced = [
        i for i, c in enumerate(game.hand)
        if getattr(c, "ability", None) and c.ability.get("forced_selection")
    ]
    best_sc, best_type, best_idx = -1, "High Card", tuple(forced) if forced else (0,)
    for k in range(min(5, n), 0, -1):
        for comb in combinations(range(n), k):
            if forced and not all(f in comb for f in forced):
                continue
            sc = game.preview_play(comb)
            tot = int(getattr(sc, "total", 0))
            if tot > best_sc:
                best_sc = tot
                best_type = str(getattr(sc, "hand_type", "High Card"))
                best_idx = comb
    return best_type, best_idx, best_sc


def _is_scoring_joker(key: str) -> bool:
    c = _CENTERS.get(key, {})
    if c.get("set") != "Joker":
        return False
    eff = str(c.get("effect") or "").lower()
    cfg = c.get("config") or {}
    if any(w in eff for w in ("mult", "chip", "xmult", "retrigger", "copy")):
        return True
    if isinstance(cfg, dict) and any(k in cfg for k in ("mult", "t_mult", "t_chips", "Xmult", "x_mult")):
        return True
    return False


def _choose_upgraded_teacher(game: Game) -> Any:
    """Upgraded teacher: exact best-hand scoring + scoring-Joker priority over early vouchers."""
    legal = game.legal_actions()
    if not legal:
        return None

    if game.phase == "selecting_hand":
        need = max(0, int(game.blind.chips - game.chips)) if game.blind else 300
        ht, best_idx, best_sc = _best_hand_preview(game)
        # If best hand clears the blind right now, ALWAYS play it!
        if best_sc >= need and best_idx:
            return act.PlayHand(card_indices=best_idx)
        # If we have a Flush, Straight, Full House, Four of a Kind, or >=50% of blind, play it
        if ht in ("Flush", "Straight", "Full House", "Four of a Kind", "Straight Flush", "Five of a Kind") or best_sc >= 0.45 * need:
            return act.PlayHand(card_indices=best_idx)
        # Otherwise if discards left, chase 4-card Flush or keep pairs/trips
        if game.discards_left > 0 and any(isinstance(a, act.Discard) for a in legal):
            by_suit: dict[str, list[int]] = defaultdict(list)
            by_rank: dict[str, list[int]] = defaultdict(list)
            for i, c in enumerate(game.hand):
                by_suit[SUIT_SYMBOL.get(str(c.suit), "?")].append(i)
                by_rank[RANK_SHORT.get(str(c.rank), str(c.rank))].append(i)
            top_suit, suit_idxs = max(by_suit.items(), key=lambda kv: len(kv[1]))
            if len(suit_idxs) == 4:
                disc = tuple(i for i in range(len(game.hand)) if i not in suit_idxs)[:5]
                if disc:
                    return act.Discard(card_indices=disc)
            keep_ranks = [i for r, idxs in by_rank.items() if len(idxs) >= 2 for i in idxs]
            if keep_ranks and len(keep_ranks) <= 4:
                disc = tuple(i for i in range(len(game.hand)) if i not in keep_ranks)[:5]
                if disc:
                    return act.Discard(card_indices=disc)
        return act.PlayHand(card_indices=best_idx)

    if game.phase == "shop":
        # Prioritize buying affordable scoring Jokers when we have open Joker slots!
        if len(game.jokers) < 5:
            for a in legal:
                if isinstance(a, act.BuyCard):
                    c = game.shop_jokers[a.shop_index]
                    if _is_scoring_joker(c.key):
                        return a
        # Avoid blowing $10 on early utility vouchers when we have < 2 scoring jokers!
        scoring_j_count = sum(1 for j in game.jokers if _is_scoring_joker(j.key))
        a = smart_agent(game, legal)
        if isinstance(a, act.RedeemVoucher) and scoring_j_count < 2 and game.ante <= 2:
            # Prefer Buffoon/Celestial pack or saving for interest/jokers
            for opt in legal:
                if isinstance(opt, act.OpenBooster):
                    pk = game.shop_boosters[opt.card_index].key
                    if "buffoon" in pk or "celestial" in pk:
                        return opt
            if act.NextRound() in legal:
                return act.NextRound()
        return a

    return smart_agent(game, legal)


def _explain_rich(game: Game, action: Any) -> str:
    phase = str(game.phase)
    if phase == "selecting_hand":
        need = max(0, int(game.blind.chips - game.chips)) if game.blind else 300
        suit_s, rank_s = _hand_groups(game)
        if isinstance(action, act.PlayHand):
            sc = game.preview_play(action.card_indices)
            ht = str(getattr(sc, "hand_type", "Hand"))
            tot = int(getattr(sc, "total", 0))
            return (
                f"Need {need} ({game.hands_left}H/{game.discards_left}D). "
                f"Suits({suit_s}) | Pairs/Trips({rank_s}). "
                f"Best play is {ht} at indices {list(action.card_indices)} (~{tot} chips). Play it."
            )
        if isinstance(action, act.Discard):
            disc = list(action.card_indices)
            keep = [i for i in range(len(game.hand)) if i not in disc]
            return (
                f"Need {need} ({game.hands_left}H/{game.discards_left}D). "
                f"Suits({suit_s}) | Pairs/Trips({rank_s}). "
                f"Keep {keep} and discard {disc} to draw into a Flush or stronger rank combo."
            )
        return f"Need {need}. Take best tactical action."

    if isinstance(action, act.SelectBlind):
        return f"Ante {game.ante}, ${game.dollars}, {len(game.jokers)} Jokers. Play blind for cash and shop."
    if isinstance(action, act.SkipBlind):
        return f"Ante {game.ante}. Skip blind for strong tag value."
    if isinstance(action, act.BuyCard):
        c = game.shop_jokers[action.shop_index]
        tip = center_tooltip(c.key)
        return f"Money ${game.dollars}, Jokers {len(game.jokers)}/5. Buy [{action.shop_index}] {center_name(c.key)} (${c.cost}, {tip}) to boost scoring."
    if isinstance(action, act.OpenBooster):
        c = game.shop_boosters[action.card_index]
        return f"Money ${game.dollars}. Open [{action.card_index}] {center_name(c.key)} (${c.cost}) for jokers/planets."
    if isinstance(action, act.RedeemVoucher):
        c = game.shop_vouchers[action.card_index]
        return f"Money ${game.dollars}, Jokers {len(game.jokers)}/5. Redeem [{action.card_index}] {center_name(c.key)} (${c.cost})."
    if isinstance(action, act.NextRound):
        return f"Money ${game.dollars}, Jokers {len(game.jokers)}/5. Hold cash for interest and advance."
    if isinstance(action, act.PickPackCard):
        c = game.pack_cards[action.card_index]
        return f"Pack: pick [{action.card_index}] {center_name(c.key)} ({center_tooltip(c.key)})."
    if isinstance(action, act.SkipPack):
        return "Pack: skip remaining cards."
    return f"Phase {phase}: take best legal move."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/rich_cot_2500.jsonl")
    ap.add_argument("--target", type=int, default=2500)
    ap.add_argument("--min-blinds", type=int, default=6)
    args = ap.parse_args()

    rng = random.Random(2026)
    seeds = list(range(1, 9000))
    rng.shuffle(seeds)

    all_examples: list[dict[str, str]] = []
    ante_counts: Counter[int] = Counter()
    accepted, total = 0, 0

    for s in seeds:
        if len(all_examples) >= args.target:
            break
        total += 1
        g = Game.new(back="b_red", stake=1, seed=f"RICH{s:06d}")
        trace: list[dict[str, Any]] = []
        blinds = 0
        for _ in range(200):
            auto_advance_trivial(g)
            if g.phase == "game_over" or g.won:
                break
            action = _choose_upgraded_teacher(g)
            if action is None:
                break
            if isinstance(action, (act.SortHand, act.SwapHandLeft, act.SwapHandRight)):
                g.step(action)
                continue
            phase = str(g.phase)
            obs = render_state(g)
            think = _explain_rich(g, action)
            tool = _action_to_tool_json(action)
            trace.append(
                {
                    "phase": phase,
                    "ante": int(g.ante),
                    "state": obs,
                    "completion": f"<think>\n{think}\n</think>\n{tool}",
                }
            )
            g.step(action)
            if phase == "selecting_hand" and g.phase == "round_eval":
                blinds += 1
        if blinds < args.min_blinds:
            continue
        accepted += 1
        rng.shuffle(trace)
        for item in trace[:40]:
            if len(all_examples) >= args.target:
                break
            all_examples.append(
                {"phase": item["phase"], "state": item["state"], "completion": item["completion"]}
            )
            ante_counts[item["ante"]] += 1

    rng.shuffle(all_examples)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Generated {len(all_examples)} Rich-CoT examples from {accepted}/{total} runs (>={args.min_blinds} blinds)")
    print("Phase breakdown:", dict(Counter(e["phase"] for e in all_examples)))
    print("Ante breakdown:", dict(sorted(ante_counts.items())))


if __name__ == "__main__":
    main()
