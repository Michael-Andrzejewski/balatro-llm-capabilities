"""Replay unseen seeds 10000..10019 with greedy Qwen3.5-2B, capture winning Ante-8 trace + full death autopsy."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.core import Game

from src.balatro_text import auto_advance_trivial, center_name, parse_action, render_state
from src.qwen_agent import QwenBalatroAgent
from src.skill_envs import BalatroSkillEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-path", type=str, default="runs/qwen35_2b_ambition10k_sft/lora")
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--out-json", type=str, default="runs/qwen35_2b_ambition10k_sft/autopsy_full20.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    agent = QwenBalatroAgent(lora_path=args.lora_path, enable_thinking=False)

    all_summaries: list[dict[str, Any]] = []
    winning_traces: list[dict[str, Any]] = []

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    for b0 in range(0, len(seeds), args.batch_size):
        batch_seeds = seeds[b0 : b0 + args.batch_size]
        envs = [BalatroSkillEnv(mode="full_run", invalid_action_mode="fallback") for _ in batch_seeds]
        obs_list = [e.reset(s) for e, s in zip(envs, batch_seeds)]
        done = [False] * len(envs)
        traces: list[list[dict[str, Any]]] = [[] for _ in envs]
        discards_used = [0] * len(envs)
        plays_used = [0] * len(envs)
        buys_used = [0] * len(envs)
        rerolls_used = [0] * len(envs)
        illegal_errs: list[list[str]] = [[] for _ in envs]
        last_blind_name = [""] * len(envs)
        last_blind_chips = [0] * len(envs)

        while not all(done):
            active = [i for i, d in enumerate(done) if not d]
            prompts = [obs_list[i] for i in active]
            stats = agent.generate_batch(prompts, max_new_tokens=args.max_new_tokens, do_sample=False)
            texts = stats.texts
            for idx, raw_text in zip(active, texts):
                env = envs[idx]
                g = env.game
                phase = str(g.phase)
                ante = int(g.ante)
                dollars = int(g.dollars)
                jokers_now = [center_name(j.key) for j in g.jokers]
                if g.blind is not None:
                    last_blind_name[idx] = f"A{ante} {getattr(g.blind, 'name', '') or getattr(g.blind, 'kind', '')}"
                    last_blind_chips[idx] = int(getattr(g.blind, "chips", 0))

                parsed = parse_action(raw_text, g)
                if not parsed.legal_ok:
                    illegal_errs[idx].append(f"A{ante}/{phase}:{parsed.error_type}")
                else:
                    if isinstance(parsed.action, act.Discard):
                        discards_used[idx] += 1
                    elif isinstance(parsed.action, act.PlayHand):
                        plays_used[idx] += 1
                    elif isinstance(parsed.action, (act.BuyCard, act.BuyAndUse)):
                        buys_used[idx] += 1
                    elif isinstance(parsed.action, act.Reroll):
                        rerolls_used[idx] += 1

                traces[idx].append(
                    {
                        "turn": len(traces[idx]) + 1,
                        "ante": ante,
                        "phase": phase,
                        "dollars": dollars,
                        "jokers": jokers_now,
                        "blind": last_blind_name[idx],
                        "raw": raw_text,
                        "legal": parsed.legal_ok,
                        "err": parsed.error_type,
                    }
                )
                out = env.step(raw_text)
                obs_list[idx] = out.observation
                done[idx] = out.done

        for i, (s, env) in enumerate(zip(batch_seeds, envs)):
            g = env.game
            jokers_end = [center_name(j.key) for j in g.jokers]
            rec = {
                "seed": s,
                "won": bool(g.won or int(g.ante) >= 9),
                "ante_reached": int(g.ante),
                "blinds_beaten": int(env.blinds_beaten),
                "max_hand_score": float(env.best_hand_score),
                "final_dollars": int(g.dollars),
                "final_jokers": jokers_end,
                "num_jokers": len(jokers_end),
                "death_blind": "WON" if (g.won or int(g.ante) >= 9) else last_blind_name[i],
                "death_blind_chips": last_blind_chips[i],
                "turns": len(traces[i]),
                "plays": plays_used[i],
                "discards": discards_used[i],
                "buys": buys_used[i],
                "rerolls": rerolls_used[i],
                "illegal_count": len(illegal_errs[i]),
                "illegal_details": illegal_errs[i],
            }
            all_summaries.append(rec)
            print(
                f"  seed={s} | {'WIN!' if rec['won'] else 'LOSS'} | blinds={rec['blinds_beaten']:2d} A{rec['ante_reached']} "
                f"| max={rec['max_hand_score']:8.0f} | ${rec['final_dollars']:3d} | jokers={rec['final_jokers']} "
                f"| end={rec['death_blind']} | P={rec['plays']} D={rec['discards']} B={rec['buys']} R={rec['rerolls']} err={rec['illegal_count']}",
                flush=True,
            )
            if rec["won"]:
                winning_traces.append({"summary": rec, "trace": traces[i]})

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summaries": all_summaries, "winning_traces": winning_traces}, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
