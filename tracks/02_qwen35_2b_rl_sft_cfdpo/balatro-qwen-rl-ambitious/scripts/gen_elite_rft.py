"""Generate Rejection-Sampled Elite Multi-Ante CoT traces (only runs beating >=6 blinds).

Strictly uses training seeds 1..9000 (disjoint from held-out seeds 10000+).
Includes player-visible Joker/Consumable tooltips and balances phases across Antes 1-5+.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
from jackdaw.core import Game

from scripts.benchmark import _action_to_tool_json
from scripts.gen_sft_data import (
    _choose_teacher_action,
    _explain_selecting_hand,
    _explain_shop_or_other,
)
from src.balatro_text import auto_advance_trivial, render_state


def generate_elite_dataset(
    out_path: str,
    target_total: int = 2000,
    min_blinds: int = 6,
    seed_start: int = 1,
    seed_end: int = 9000,
) -> None:
    rng = random.Random(777)
    seeds = list(range(seed_start, seed_end))
    rng.shuffle(seeds)

    accepted_runs = 0
    total_runs = 0
    all_examples: list[dict[str, str]] = []
    ante_counts: Counter[int] = Counter()

    for s in seeds:
        if len(all_examples) >= target_total:
            break
        total_runs += 1
        g = Game.new(back="b_red", stake=1, seed=f"ELITE{s:06d}")
        run_trace: list[dict[str, Any]] = []
        blinds_beaten = 0

        for _ in range(180):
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
            if isinstance(action, (act.SortHand, act.SwapHandLeft, act.SwapHandRight)):
                g.step(action)
                continue

            phase = str(g.phase)
            ante = int(g.ante)
            tool_str = _action_to_tool_json(action)
            think = (
                _explain_selecting_hand(g, action)
                if phase == "selecting_hand"
                else _explain_shop_or_other(g, action)
            )
            run_trace.append(
                {
                    "phase": phase,
                    "ante": ante,
                    "state": obs,
                    "completion": f"<think>\n{think}\n</think>\n{tool_str}",
                }
            )
            prev_phase = phase
            g.step(action)
            if prev_phase == "selecting_hand" and g.phase == "round_eval":
                blinds_beaten += 1

        if blinds_beaten < min_blinds:
            continue

        accepted_runs += 1
        # Sample up to 35 diverse turns from each elite run (prioritizing Ante >= 2 and shops/packs)
        rng.shuffle(run_trace)
        kept = 0
        for item in run_trace:
            if len(all_examples) >= target_total or kept >= 35:
                break
            keep_p = 0.85 if (item["ante"] >= 2 or item["phase"] != "selecting_hand") else 0.45
            if rng.random() < keep_p:
                all_examples.append(
                    {
                        "phase": item["phase"],
                        "state": item["state"],
                        "completion": item["completion"],
                    }
                )
                ante_counts[item["ante"]] += 1
                kept += 1

    rng.shuffle(all_examples)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex) + "\n")

    phase_counts = Counter(ex["phase"] for ex in all_examples)
    print(
        f"Generated {len(all_examples)} Elite RFT examples from {accepted_runs}/{total_runs} "
        f"runs (>={min_blinds} blinds) -> {p.resolve()}"
    )
    print("Phase breakdown:", dict(phase_counts))
    print("Ante breakdown:", dict(sorted(ante_counts.items())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/elite_rft_2000.jsonl")
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--min-blinds", type=int, default=6)
    args = ap.parse_args()
    generate_elite_dataset(args.out, args.target, args.min_blinds)


if __name__ == "__main__":
    main()
