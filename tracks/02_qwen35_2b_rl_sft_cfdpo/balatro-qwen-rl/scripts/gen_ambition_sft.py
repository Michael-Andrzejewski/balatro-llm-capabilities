"""Generate 10,000+ winning Ante 1-8 Rich-CoT SFT trajectories from Ambition (exp20, 50.5% A8 win rate).

Runs on CPU (leaves local GPU free) using the exact same Jackdaw 1.3.0 simulator,
strictly on disjoint training seeds 1..9000 (never touching held-out 10000+).
Only keeps FULL WINNING RUNS (won == True, Ante 8 beaten!) and verifies every
emitted <tool_call> via balatro_text.parse_action() for 100% schema/legality parity.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Import Ambition from balatro-bot first (both repos have a `src` package)
import importlib.util

BALATRO_BOT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
BALATRO_QWEN_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl")
sys.path.insert(0, str(BALATRO_BOT_DIR))

import numpy as np
import jackdaw.engine.actions as act
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward, factored_to_engine_action

from src.arena_agent import ArenaPureRLAgent

def _load_mod(name: str, filepath: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(filepath))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_bt = _load_mod("balatro_text_qwen", BALATRO_QWEN_DIR / "src" / "balatro_text.py")
RANK_SHORT = _bt.RANK_SHORT
SUIT_SYMBOL = _bt.SUIT_SYMBOL
center_name = _bt.center_name
center_tooltip = _bt.center_tooltip
joker_role_tag = _bt.joker_role_tag
parse_action = _bt.parse_action
render_state = _bt.render_state


def _action_to_tool_json(action: Any) -> str:
    if isinstance(action, act.PlayHand):
        obj = {"name": "play_hand", "arguments": {"cards": list(action.card_indices)}}
    elif isinstance(action, act.Discard):
        obj = {"name": "discard", "arguments": {"cards": list(action.card_indices)}}
    elif isinstance(action, act.SelectBlind):
        obj = {"name": "select_blind", "arguments": {}}
    elif isinstance(action, act.SkipBlind):
        obj = {"name": "skip_blind", "arguments": {}}
    elif isinstance(action, act.RerollBoss):
        obj = {"name": "reroll_boss", "arguments": {}}
    elif isinstance(action, act.BuyCard):
        obj = {"name": "buy_card", "arguments": {"index": int(action.shop_index)}}
    elif isinstance(action, act.BuyAndUse):
        obj = {"name": "buy_and_use", "arguments": {"index": int(action.shop_index)}}
    elif isinstance(action, act.OpenBooster):
        obj = {"name": "open_booster", "arguments": {"index": int(action.card_index)}}
    elif isinstance(action, act.RedeemVoucher):
        obj = {"name": "redeem_voucher", "arguments": {"index": int(action.card_index)}}
    elif isinstance(action, act.Reroll):
        obj = {"name": "reroll", "arguments": {}}
    elif isinstance(action, act.NextRound):
        obj = {"name": "next_round", "arguments": {}}
    elif isinstance(action, act.UseConsumable):
        args_d: dict[str, Any] = {"index": int(action.card_index)}
        t = getattr(action, "target_indices", None)
        if t:
            args_d["targets"] = list(t)
        obj = {"name": "use_consumable", "arguments": args_d}
    elif isinstance(action, act.SellCard):
        obj = {"name": "sell_card", "arguments": {"area": str(action.area), "index": int(action.card_index)}}
    elif isinstance(action, act.SwapJokersLeft):
        obj = {"name": "swap_joker", "arguments": {"index": int(action.idx), "direction": "left"}}
    elif isinstance(action, act.SwapJokersRight):
        obj = {"name": "swap_joker", "arguments": {"index": int(action.idx), "direction": "right"}}
    elif isinstance(action, act.PickPackCard):
        args_d = {"index": int(action.card_index)}
        t = getattr(action, "target_indices", None)
        if t:
            args_d["targets"] = list(t)
        obj = {"name": "pick_pack", "arguments": args_d}
    elif isinstance(action, act.SkipPack):
        obj = {"name": "skip_pack", "arguments": {}}
    else:
        return ""
    return f"<tool_call>\n{json.dumps(obj)}\n</tool_call>"


def _hand_groups(game: Any) -> tuple[str, str]:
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


def _explain_ambition(game: Any, action: Any, compact: bool = False) -> str:
    phase = str(game.phase)
    if compact:
        if phase == "selecting_hand":
            need = max(0, int(game.blind.chips - game.chips)) if game.blind else 300
            if isinstance(action, act.PlayHand):
                sc = game.preview_play(action.card_indices)
                ht = str(getattr(sc, "hand_type", "Hand"))
                tot = int(getattr(sc, "total", 0))
                tag = " clears" if tot >= need else ""
                return f"Play {ht} {list(action.card_indices)} (~{tot:,}/{need:,}{tag})."
            if isinstance(action, act.Discard):
                return f"Need {need:,} ({game.hands_left}H/{game.discards_left}D). Discard {list(action.card_indices)}."
        if isinstance(action, act.SelectBlind):
            return f"A{game.ante} ${game.dollars}: play blind."
        if isinstance(action, act.SkipBlind):
            return f"A{game.ante} ${game.dollars}: skip for tag."
        if isinstance(action, act.RerollBoss):
            return f"A{game.ante}: reroll boss."
        if isinstance(action, act.BuyCard):
            c = game.shop_jokers[action.shop_index]
            return f"A{game.ante} ${game.dollars}: buy [{action.shop_index}] {center_name(c.key)} (${c.cost})."
        if isinstance(action, act.BuyAndUse):
            c = game.shop_jokers[action.shop_index]
            return f"A{game.ante} ${game.dollars}: buy+use [{action.shop_index}] {center_name(c.key)}."
        if isinstance(action, act.OpenBooster):
            c = game.shop_boosters[action.card_index]
            return f"A{game.ante} ${game.dollars}: open [{action.card_index}] {center_name(c.key)}."
        if isinstance(action, act.RedeemVoucher):
            c = game.shop_vouchers[action.card_index]
            return f"A{game.ante} ${game.dollars}: redeem [{action.card_index}] {center_name(c.key)}."
        if isinstance(action, act.Reroll):
            return f"A{game.ante} ${game.dollars}: reroll shop."
        if isinstance(action, act.NextRound):
            return f"A{game.ante} ${game.dollars}: next blind."
        if isinstance(action, act.SellCard):
            arr = game.jokers if action.area == "jokers" else game.consumables
            c = arr[action.card_index]
            return f"Sell {action.area}[{action.card_index}] {center_name(c.key)}."
        if isinstance(action, act.UseConsumable):
            c = game.consumables[action.card_index]
            t_str = f" on {list(action.target_indices)}" if getattr(action, "target_indices", None) else ""
            return f"Use [{action.card_index}] {center_name(c.key)}{t_str}."
        if isinstance(action, (act.SwapJokersLeft, act.SwapJokersRight)):
            c = game.jokers[action.idx]
            d = "left" if isinstance(action, act.SwapJokersLeft) else "right"
            return f"Swap [{action.idx}] {center_name(c.key)} {d}."
        if isinstance(action, act.PickPackCard):
            c = game.pack_cards[action.card_index]
            t_str = f" on {list(action.target_indices)}" if getattr(action, "target_indices", None) else ""
            return f"Pick [{action.card_index}] {center_name(c.key)}{t_str}."
        if isinstance(action, act.SkipPack):
            return "Skip pack."
        return f"Phase {phase}: best move."

    if phase == "selecting_hand":
        need = max(0, int(game.blind.chips - game.chips)) if game.blind else 300
        suit_s, rank_s = _hand_groups(game)
        if isinstance(action, act.PlayHand):
            sc = game.preview_play(action.card_indices)
            ht = str(getattr(sc, "hand_type", "Hand"))
            tot = int(getattr(sc, "total", 0))
            return (
                f"Ante {game.ante}, need {need} ({game.hands_left}H/{game.discards_left}D). "
                f"Suits({suit_s}) | Pairs/Trips({rank_s}). "
                f"Play {ht} at indices {list(action.card_indices)} (~{tot} chips)."
            )
        if isinstance(action, act.Discard):
            disc = list(action.card_indices)
            keep = [i for i in range(len(game.hand)) if i not in disc]
            return (
                f"Ante {game.ante}, need {need} ({game.hands_left}H/{game.discards_left}D). "
                f"Suits({suit_s}) | Pairs/Trips({rank_s}). "
                f"Keep {keep} and discard {disc} to dig for stronger scoring cards."
            )
        if isinstance(action, act.UseConsumable):
            c = game.consumables[action.card_index]
            t_str = f" on {list(action.target_indices)}" if getattr(action, "target_indices", None) else ""
            return f"Use consumable [{action.card_index}] {center_name(c.key)} ({center_tooltip(c.key)}){t_str}."
        if isinstance(action, act.SellCard):
            arr = game.jokers if action.area == "jokers" else game.consumables
            c = arr[action.card_index]
            return f"Sell {action.area} [{action.card_index}] {center_name(c.key)} for cash/slot."
        if isinstance(action, (act.SwapJokersLeft, act.SwapJokersRight)):
            c = game.jokers[action.idx]
            d = "left" if isinstance(action, act.SwapJokersLeft) else "right"
            return f"Reorder joker [{action.idx}] {center_name(c.key)} {d} to optimize +Chips/+Mult/xMult order."
        return f"Ante {game.ante}, need {need}. Take best tactical action."

    if isinstance(action, act.SelectBlind):
        return f"Ante {game.ante}, ${game.dollars}, {len(game.jokers)}/5 Jokers. Play blind for cash and shop."
    if isinstance(action, act.SkipBlind):
        return f"Ante {game.ante}, ${game.dollars}. Skip blind for high-value tag."
    if isinstance(action, act.RerollBoss):
        return f"Ante {game.ante}. Reroll dangerous Boss Blind."
    if isinstance(action, act.BuyCard):
        c = game.shop_jokers[action.shop_index]
        tip = center_tooltip(c.key)
        return f"Ante {game.ante}, ${game.dollars}, Jokers {len(game.jokers)}/5. Buy [{action.shop_index}] {center_name(c.key)} (${c.cost}, {tip}) to scale build."
    if isinstance(action, act.BuyAndUse):
        c = game.shop_jokers[action.shop_index]
        tip = center_tooltip(c.key)
        return f"Ante {game.ante}, ${game.dollars}. Buy and immediately use [{action.shop_index}] {center_name(c.key)} (${c.cost}, {tip})."
    if isinstance(action, act.OpenBooster):
        c = game.shop_boosters[action.card_index]
        return f"Ante {game.ante}, ${game.dollars}. Open [{action.card_index}] {center_name(c.key)} (${c.cost}) for scaling."
    if isinstance(action, act.RedeemVoucher):
        c = game.shop_vouchers[action.card_index]
        return f"Ante {game.ante}, ${game.dollars}, Jokers {len(game.jokers)}/5. Redeem voucher [{action.card_index}] {center_name(c.key)} (${c.cost})."
    if isinstance(action, act.Reroll):
        return f"Ante {game.ante}, ${game.dollars} (interest cap $25). Reroll shop to hunt stronger Jokers/Planets."
    if isinstance(action, act.NextRound):
        return f"Ante {game.ante}, ${game.dollars}, Jokers {len(game.jokers)}/5. Save cash for interest and advance to next blind."
    if isinstance(action, act.SellCard):
        arr = game.jokers if action.area == "jokers" else game.consumables
        c = arr[action.card_index]
        return f"Ante {game.ante}, ${game.dollars}. Sell {action.area} [{action.card_index}] {center_name(c.key)} to free slot/economy."
    if isinstance(action, act.UseConsumable):
        c = game.consumables[action.card_index]
        t_str = f" on {list(action.target_indices)}" if getattr(action, "target_indices", None) else ""
        return f"Ante {game.ante}. Use consumable [{action.card_index}] {center_name(c.key)} ({center_tooltip(c.key)}){t_str}."
    if isinstance(action, (act.SwapJokersLeft, act.SwapJokersRight)):
        c = game.jokers[action.idx]
        d = "left" if isinstance(action, act.SwapJokersLeft) else "right"
        return f"Reorder joker [{action.idx}] {center_name(c.key)} {d} (+Chips -> +Mult -> xMult)."
    if isinstance(action, act.PickPackCard):
        c = game.pack_cards[action.card_index]
        t_str = f" on {list(action.target_indices)}" if getattr(action, "target_indices", None) else ""
        return f"Pack: pick [{action.card_index}] {center_name(c.key)} ({center_tooltip(c.key)}){t_str}."
    if isinstance(action, act.SkipPack):
        return "Pack: skip remaining cards."
    return f"Phase {phase}: take best legal move."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=str,
        default=str(BALATRO_BOT_DIR / "runs" / "exp20_ambition_v111_consolidate_real_40M" / "best_winrate.pt"),
    )
    ap.add_argument("--out", type=str, default=str(BALATRO_QWEN_DIR / "data" / "ambition_win_10k.jsonl"))
    ap.add_argument("--target", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-per-run", type=int, default=140)
    ap.add_argument("--min-ante", type=int, default=8, help="Keep runs that win (ante>=9 or won) or reach >= min-ante")
    ap.add_argument("--wins-only", action="store_true", default=True)
    ap.add_argument("--compact-v5", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[Ambition-SFT] Loading {args.ckpt} on CPU...", flush=True)
    agent = ArenaPureRLAgent(args.ckpt, device="cpu", deterministic=True)

    rng = random.Random(20261210)
    seed_pool = list(range(1, 9000))
    rng.shuffle(seed_pool)
    seed_iter = iter(seed_pool)

    all_examples: list[dict[str, str]] = []
    ante_counts: Counter[int] = Counter()
    phase_counts: Counter[str] = Counter()
    total_runs = 0
    won_runs = 0
    skipped_unparsed = 0

    # Parallel env slots for fast CPU batched inference
    envs = [
        BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=600)
        for _ in range(args.batch)
    ]
    obs_list = []
    traces: list[list[dict[str, Any]]] = [[] for _ in range(args.batch)]
    steps_in_ep = [0] * args.batch

    for i, env in enumerate(envs):
        s = next(seed_iter)
        obs, _ = env.reset(seed=s)
        obs_list.append(obs)

    while len(all_examples) < args.target:
        obs_batch = {k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_list[0].keys()}
        masks = np.zeros((args.batch, 1), dtype=np.bool_)
        actions = agent.choose_factored(envs, obs_batch, masks)

        for i, (env, fa) in enumerate(zip(envs, actions)):
            vg = env.view_game()
            phase = str(vg.phase)
            eng_act = factored_to_engine_action(fa, vg)

            # Record non-trivial decision phases
            if phase in ("selecting_hand", "shop", "pack_opening", "blind_select") and not isinstance(
                eng_act, (act.SortHand, act.SwapHandLeft, act.SwapHandRight, act.CashOut)
            ):
                tool_json = _action_to_tool_json(eng_act)
                if tool_json:
                    parsed = parse_action(tool_json, vg)
                    if parsed.legal_ok:
                        state_txt = render_state(vg)
                        think_txt = _explain_ambition(vg, eng_act, compact=args.compact_v5)
                        traces[i].append(
                            {
                                "phase": phase,
                                "ante": int(vg.ante),
                                "state": state_txt,
                                "completion": f"<think>\n{think_txt}\n</think>\n{tool_json}",
                            }
                        )
                        # Bit-exact Joker-ordering augmentation: if [xM] is right of [+M], clone + swap left once
                        # to create a genuine mis-ordered state whose exact optimal fix is swap_joker(right)!
                        if phase in ("shop", "selecting_hand") and len(vg.jokers) >= 2 and rng.random() < 0.20:
                            tags = [joker_role_tag(j.key) for j in vg.jokers]
                            for ji in range(1, len(tags)):
                                if tags[ji] == "[xM]" and tags[ji - 1] == "[+M]":
                                    try:
                                        gc = vg.clone()
                                        gc.step(act.SwapJokersLeft(idx=ji))
                                        fix_act = act.SwapJokersRight(idx=ji - 1)
                                        fix_tool = _action_to_tool_json(fix_act)
                                        if parse_action(fix_tool, gc).legal_ok:
                                            xm_name = center_name(gc.jokers[ji - 1].key)
                                            pm_name = center_name(gc.jokers[ji].key)
                                            fix_think = (
                                                f"Ante {gc.ante}: [xM] {xm_name} is at [{ji - 1}] left of [+M] {pm_name} at [{ji}]. "
                                                f"Move {xm_name} right so +Mult triggers before xMult."
                                            )
                                            traces[i].append(
                                                {
                                                    "phase": "joker_order",
                                                    "ante": int(gc.ante),
                                                    "state": render_state(gc),
                                                    "completion": f"<think>\n{fix_think}\n</think>\n{fix_tool}",
                                                }
                                            )
                                    except Exception:
                                        pass
                                    break
                    else:
                        skipped_unparsed += 1

            try:
                obs, _rew, term, trunc, info = env.step_factored(fa)
            except Exception:
                # Rare SwapBuyJoker queued-buy edge case: cleanly discard trace and reset slot
                traces[i] = []
                steps_in_ep[i] = 0
                agent._queued_buy.pop(id(env), None)
                s = next(seed_iter)
                obs_list[i], _ = env.reset(seed=s)
                continue
            obs_list[i] = obs
            steps_in_ep[i] += 1

            if term or trunc or steps_in_ep[i] >= 500:
                total_runs += 1
                won = bool(info.get("balatro/won", False) or int(info.get("balatro/ante_reached", 1)) >= 9)
                keep = won if args.wins_only else (won or int(info.get("balatro/ante_reached", 1)) >= args.min_ante)
                if keep and traces[i]:
                    won_runs += 1
                    tr = traces[i]
                    if len(tr) > args.max_per_run:
                        # Preserve all Antes evenly while sampling
                        rng.shuffle(tr)
                        tr = tr[: args.max_per_run]
                    for item in tr:
                        if len(all_examples) >= args.target:
                            break
                        all_examples.append(
                            {"phase": item["phase"], "state": item["state"], "completion": item["completion"]}
                        )
                        ante_counts[item["ante"]] += 1
                        phase_counts[item["phase"]] += 1

                    if won_runs % 10 == 0 or len(all_examples) >= args.target:
                        el = time.perf_counter() - t0
                        print(
                            f"  [Ambition-SFT] {len(all_examples):5d}/{args.target} examples | "
                            f"wins={won_runs}/{total_runs} ({100*won_runs/max(1,total_runs):.1f}%) | "
                            f"unparsed_skip={skipped_unparsed} | {el:.1f}s",
                            flush=True,
                        )

                # Reset slot with next disjoint training seed
                traces[i] = []
                steps_in_ep[i] = 0
                try:
                    s = next(seed_iter)
                except StopIteration:
                    break
                obs_list[i], _ = env.reset(seed=s)

    rng.shuffle(all_examples)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex) + "\n")

    el = time.perf_counter() - t0
    print(f"\nDONE! Saved {len(all_examples)} winning Ante 1-8 examples to {out_path} in {el:.1f}s")
    print(f"Teacher wins: {won_runs}/{total_runs} ({100*won_runs/max(1,total_runs):.1f}%) | unparsed_skip={skipped_unparsed}")
    print("Phase breakdown:", dict(phase_counts))
    print("Ante breakdown:", dict(sorted(ante_counts.items())))


if __name__ == "__main__":
    main()
