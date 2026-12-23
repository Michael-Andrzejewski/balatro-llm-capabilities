"""Strict Out-of-Sample 200-Seed CPU Benchmark (seeds 4,000,000..4,000,199).

Verifies rulebot_v1 vs rulebot_v3 on 200 completely unseen Jackdaw red-1 seeds
(never inspected during v1/v2/v3 development) using 4 CPU workers (zero GPU).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from exp12_rulebot_v1 import Exp12RuleBotV1, load_extracted_tables
from exp12_rulebot_v3 import Exp12RuleBotV3
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward

OUT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-rulebot-mechinterp")


def _run_chunk(args):
    version, seeds = args
    tables = load_extracted_tables()
    bot = Exp12RuleBotV1(tables) if version == "v1" else Exp12RuleBotV3(tables)
    out = []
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
            _, _, term, trunc, _ = env.step(act)
            done = term or trunc
            steps += 1
        g = env.game
        won = bool(g.won)
        blinds = int(g.round) - (0 if won else 1)
        out.append((s, won, blinds, int(g.ante), steps))
    return out


def eval_parallel(version: str, seeds: list[int], workers: int = 4) -> dict:
    t0 = time.perf_counter()
    chunks = [seeds[i::workers] for i in range(workers)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_run_chunk, [(version, ch) for ch in chunks]):
            rows.extend(part)
    elapsed = time.perf_counter() - t0
    n = len(rows)
    wins = sum(1 for r in rows if r[1])
    mean_blinds = sum(r[2] for r in rows) / n
    mean_ante = sum(r[3] for r in rows) / n
    res = {
        "version": version,
        "n_seeds": n,
        "seed_range": [seeds[0], seeds[-1]],
        "wins": wins,
        "win_rate": round(100.0 * wins / n, 2),
        "mean_blinds": round(mean_blinds, 2),
        "mean_ante": round(mean_ante, 2),
        "wall_sec": round(elapsed, 2),
        "seeds_per_sec": round(n / max(elapsed, 1e-6), 2),
    }
    print(
        f"[OOS-200 {version}] {n} fresh seeds in {elapsed:.1f}s ({res['seeds_per_sec']:.2f} seeds/s) | "
        f"Win Rate: {wins}/{n} ({res['win_rate']:.1f}%) | "
        f"Mean Blinds: {res['mean_blinds']:.2f} | Mean Ante: {res['mean_ante']:.2f}",
        flush=True,
    )
    return res


if __name__ == "__main__":
    fresh_200 = list(range(4_000_000, 4_000_200))
    r1 = eval_parallel("v1", fresh_200, workers=4)
    r3 = eval_parallel("v3", fresh_200, workers=4)
    out = {"fresh_200_v1": r1, "fresh_200_v3": r3}
    p = OUT_DIR / "oos_200_benchmark.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {p}")
