"""Benchmark speed, tool-use accuracy, and Balatro skill for stock/RL Qwen3.5-2B & baselines."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.cli.smart_agent import smart_agent

from src.balatro_text import ParseResult, auto_advance_trivial, render_state
from src.skill_envs import BalatroSkillEnv


def _action_to_tool_json(action: Any) -> str:
    """Convert a Jackdaw Action into our canonical <tool_call> JSON string (for baselines)."""
    if isinstance(action, act.SelectBlind):
        name, args = "select_blind", {}
    elif isinstance(action, act.SkipBlind):
        name, args = "skip_blind", {}
    elif isinstance(action, act.RerollBoss):
        name, args = "reroll_boss", {}
    elif isinstance(action, act.PlayHand):
        name, args = "play_hand", {"cards": list(action.card_indices)}
    elif isinstance(action, act.Discard):
        name, args = "discard", {"cards": list(action.card_indices)}
    elif isinstance(action, act.BuyCard):
        name, args = "buy_card", {"index": action.shop_index}
    elif isinstance(action, act.BuyAndUse):
        args = {"index": action.shop_index}
        if action.target_indices is not None:
            args["targets"] = list(action.target_indices)
        name = "buy_and_use"
    elif isinstance(action, act.OpenBooster):
        name, args = "open_booster", {"index": action.card_index}
    elif isinstance(action, act.RedeemVoucher):
        name, args = "redeem_voucher", {"index": action.card_index}
    elif isinstance(action, act.Reroll):
        name, args = "reroll", {}
    elif isinstance(action, act.NextRound):
        name, args = "next_round", {}
    elif isinstance(action, act.PickPackCard):
        args = {"index": action.card_index}
        if action.target_indices is not None:
            args["targets"] = list(action.target_indices)
        name = "pick_pack"
    elif isinstance(action, act.SkipPack):
        name, args = "skip_pack", {}
    elif isinstance(action, act.SellCard):
        name, args = "sell_card", {"area": action.area, "index": action.card_index}
    elif isinstance(action, act.UseConsumable):
        args = {"index": action.card_index}
        if action.target_indices is not None:
            args["targets"] = list(action.target_indices)
        name = "use_consumable"
    elif isinstance(action, act.SwapJokersLeft):
        name, args = "swap_joker", {"index": action.idx, "direction": "left"}
    elif isinstance(action, act.SwapJokersRight):
        name, args = "swap_joker", {"index": action.idx, "direction": "right"}
    else:
        name, args = "next_round", {}
    payload = json.dumps({"name": name, "arguments": args})
    return f"<tool_call>\n{payload}\n</tool_call>"


def _random_policy_text(env: BalatroSkillEnv, rng: random.Random) -> str:
    g = env.game
    assert g is not None
    legal = g.legal_actions()
    if g.phase == "selecting_hand":
        choices = []
        if any(isinstance(a, act.PlayHand) for a in legal):
            choices.append("play")
        if any(isinstance(a, act.Discard) for a in legal):
            choices.append("discard")
        pick = rng.choice(choices) if choices else "play"
        forced = [
            i for i, c in enumerate(g.hand)
            if getattr(c, "ability", None) and c.ability.get("forced_selection")
        ]
        k = rng.randint(1, min(5, len(g.hand)))
        others = [i for i in range(len(g.hand)) if i not in forced]
        rng.shuffle(others)
        cards = tuple(sorted((forced + others)[:k]))
        a = act.PlayHand(card_indices=cards) if pick == "play" else act.Discard(card_indices=cards)
        return _action_to_tool_json(a)
    non_swap = [a for a in legal if not isinstance(a, (act.SwapHandLeft, act.SwapHandRight, act.SortHand))]
    a = rng.choice(non_swap or legal)
    return _action_to_tool_json(a)


def run_benchmark(
    agent_type: str,
    mode: str = "blind_gym",
    num_episodes: int = 50,
    seed_start: int = 10000,
    batch_size: int = 8,
    invalid_action_mode: str = "fallback",
    model_id: str = "Qwen/Qwen3.5-2B",
    lora_path: str | None = None,
    enable_thinking: bool = False,
    max_new_tokens: int = 128,
    greedy: bool = True,
    out_json: str | None = None,
) -> dict[str, Any]:
    qwen = None
    if agent_type == "qwen":
        from src.qwen_agent import QwenBalatroAgent

        qwen = QwenBalatroAgent(
            model_id=model_id,
            lora_path=lora_path,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            do_sample=not greedy,
            temperature=0.6 if enable_thinking else 0.7,
        )

    all_rewards: list[float] = []
    all_blinds: list[int] = []
    all_cleared: list[int] = []
    all_antes: list[int] = []
    all_wins: list[int] = []
    all_best_log10: list[float] = []
    all_turns: list[int] = []

    total_turns = 0
    total_format_ok = 0
    total_tool_exists = 0
    total_legal_ok = 0
    error_counts: Counter[str] = Counter()

    total_gen_tokens = 0
    total_gen_sec = 0.0
    t_wall_start = time.perf_counter()

    rng = random.Random(12345)

    for b_start in range(0, num_episodes, batch_size):
        b_end = min(num_episodes, b_start + batch_size)
        envs = [
            BalatroSkillEnv(mode=mode, invalid_action_mode=invalid_action_mode)
            for _ in range(b_start, b_end)
        ]
        obs_list = [env.reset(seed_start + b_start + i) for i, env in enumerate(envs)]
        ep_rewards = [0.0] * len(envs)

        while True:
            active_idx = [i for i, e in enumerate(envs) if not e.done]
            if not active_idx:
                break

            if agent_type == "qwen":
                assert qwen is not None
                stats = qwen.generate_batch([obs_list[i] for i in active_idx])
                texts = stats.texts
                total_gen_tokens += stats.total_completion_tokens
                total_gen_sec += stats.elapsed_sec
            elif agent_type == "smart":
                t0 = time.perf_counter()
                texts = []
                for i in active_idx:
                    g = envs[i].game
                    assert g is not None
                    a = smart_agent(g, g.legal_actions())
                    texts.append(_action_to_tool_json(a))
                total_gen_sec += time.perf_counter() - t0
            else:
                t0 = time.perf_counter()
                texts = [_random_policy_text(envs[i], rng) for i in active_idx]
                total_gen_sec += time.perf_counter() - t0

            for idx, txt in zip(active_idx, texts):
                out = envs[idx].step(txt)
                obs_list[idx] = out.observation
                ep_rewards[idx] += out.reward
                total_turns += 1
                if out.parse.format_ok:
                    total_format_ok += 1
                if out.parse.tool_exists:
                    total_tool_exists += 1
                if out.parse.legal_ok:
                    total_legal_ok += 1
                elif out.parse.error_type:
                    error_counts[out.parse.error_type] += 1

        for i, env in enumerate(envs):
            info = env._episode_info()
            all_rewards.append(ep_rewards[i])
            all_blinds.append(info["blinds_beaten"])
            all_cleared.append(1 if info["blind_cleared"] else 0)
            all_antes.append(info["ante"])
            all_wins.append(1 if info["won"] else 0)
            all_best_log10.append(info["best_hand_log10"])
            all_turns.append(info["turns"])

        print(
            f"  [{b_end:3d}/{num_episodes}] clear={100*sum(all_cleared)/len(all_cleared):5.1f}% "
            f"| blinds={statistics.mean(all_blinds):.2f} "
            f"| legal={100*total_legal_ok/max(1,total_turns):5.1f}% "
            f"| fmt={100*total_format_ok/max(1,total_turns):5.1f}% "
            f"| tok/s={total_gen_tokens/max(1e-6,total_gen_sec):6.1f}",
            flush=True,
        )

    wall_sec = time.perf_counter() - t_wall_start
    summary = {
        "agent": agent_type,
        "model_id": model_id if agent_type == "qwen" else None,
        "lora_path": lora_path,
        "enable_thinking": enable_thinking if agent_type == "qwen" else None,
        "mode": mode,
        "invalid_action_mode": invalid_action_mode,
        "num_episodes": num_episodes,
        "seed_range": [seed_start, seed_start + num_episodes - 1],
        "skill": {
            "blind_clear_rate": sum(all_cleared) / max(1, num_episodes),
            "mean_blinds_beaten": statistics.mean(all_blinds),
            "mean_ante": statistics.mean(all_antes),
            "win_rate": sum(all_wins) / max(1, num_episodes),
            "mean_reward": statistics.mean(all_rewards),
            "mean_best_hand_log10": statistics.mean(all_best_log10),
            "max_best_hand_log10": max(all_best_log10) if all_best_log10 else 0.0,
            "max_best_hand_score": (
                10 ** max(all_best_log10) if (all_best_log10 and max(all_best_log10) < 308.0) else (f"1e{max(all_best_log10):.2f}" if all_best_log10 else 0.0)
            ),
        },
        "tool_use": {
            "total_turns": total_turns,
            "format_valid_rate": total_format_ok / max(1, total_turns),
            "tool_exists_rate": total_tool_exists / max(1, total_turns),
            "legal_action_rate": total_legal_ok / max(1, total_turns),
            "error_breakdown": dict(error_counts),
        },
        "speed": {
            "wall_sec": wall_sec,
            "gen_sec": total_gen_sec,
            "total_completion_tokens": total_gen_tokens,
            "tokens_per_sec": total_gen_tokens / max(1e-6, total_gen_sec),
            "avg_tokens_per_turn": total_gen_tokens / max(1, total_turns),
            "avg_sec_per_turn": total_gen_sec / max(1, total_turns),
            "avg_sec_per_episode": wall_sec / max(1, num_episodes),
            "mean_turns_per_episode": statistics.mean(all_turns),
        },
    }

    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved results to {p.resolve()}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["random", "smart", "qwen"], default="qwen")
    ap.add_argument("--mode", choices=["one_hand_gym", "blind_gym", "shop_gym", "full_run"], default="blind_gym")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--invalid-mode", choices=["terminate", "fallback"], default="fallback")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--lora-path", type=str, default=None)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    run_benchmark(
        agent_type=args.agent,
        mode=args.mode,
        num_episodes=args.episodes,
        seed_start=args.seed_start,
        batch_size=args.batch_size,
        invalid_action_mode=args.invalid_mode,
        model_id=args.model_id,
        lora_path=args.lora_path,
        enable_thinking=args.thinking,
        max_new_tokens=args.max_new_tokens,
        greedy=not args.sample,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
