"""Run a live turn-by-turn cold-seed Balatro playthrough and print Qwen's <think> + actions."""

from __future__ import annotations

import argparse
import time

import jackdaw.engine.actions as act
from jackdaw.core import Game

from src.balatro_text import auto_advance_trivial, center_name, parse_action, render_state
from src.qwen_agent import QwenBalatroAgent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-path", type=str, default="runs/qwen35_2b_overnight_fullrun_grpo_v6/latest_lora")
    ap.add_argument("--seed", type=str, default="COLD2026")
    ap.add_argument("--max-turns", type=int, default=120)
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()

    agent = QwenBalatroAgent(
        model_id="Qwen/Qwen3.5-2B",
        lora_path=args.lora_path,
        enable_thinking=False,
        max_new_tokens=1024,
        do_sample=args.sample,
        temperature=0.7,
    )

    g = Game.new(back="b_red", stake=1, seed=args.seed)
    auto_advance_trivial(g)

    blinds_beaten = 0
    best_hand = 0.0
    legal_ok = 0
    total_turns = 0
    total_tokens = 0
    t0 = time.perf_counter()

    print(f"=== COLD SEED PLAYTHROUGH: seed={args.seed} | model={args.lora_path} ===\n", flush=True)

    for turn in range(1, args.max_turns + 1):
        auto_advance_trivial(g)
        if g.phase == "game_over" or g.won:
            break
        obs = render_state(g)
        stats = agent.generate_batch([obs])
        raw = stats.texts[0]
        total_tokens += stats.completion_tokens[0]
        total_turns += 1

        res = parse_action(raw, g)
        if res.legal_ok:
            legal_ok += 1

        # Extract concise think line
        think = ""
        if "<think>" in raw and "</think>" in raw:
            think = raw.split("<think>", 1)[1].split("</think>", 1)[0].strip().replace("\n", " ")

        prev_phase = str(g.phase)
        prev_chips = float(g.chips)
        ante = int(g.ante)
        dollars = int(g.dollars)
        jokers_s = ", ".join(center_name(j.key) for j in g.jokers) if g.jokers else "none"

        if not res.legal_ok or res.action is None:
            print(f"[T{turn:02d} A{ante} {prev_phase} ${dollars}] ILLEGAL ({res.error_type}): {raw[:120]}", flush=True)
            break

        g.step(res.action)
        extra = ""
        if isinstance(res.action, act.PlayHand):
            ls = getattr(g, "last_score", None)
            sc = float(getattr(ls, "total", max(0.0, float(g.chips) - prev_chips))) if ls is not None else max(0.0, float(g.chips) - prev_chips)
            ht = getattr(ls, "hand_type", "?") if ls is not None else "?"
            best_hand = max(best_hand, sc)
            extra = f" -> {ht}: +{int(sc):,} chips (total {int(g.chips):,})"
        if prev_phase == "selecting_hand" and g.phase == "round_eval":
            blinds_beaten += 1
            extra += " [BLIND CLEARED!]"

        print(
            f"[T{turn:02d} A{ante} {prev_phase:14s} ${dollars:2d} | J:{jokers_s}] "
            f"{res.tool_name}({res.action}) {extra}\n"
            f"     think: {think}",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    print("\n=== FINAL COLD-SEED SUMMARY ===")
    print(f"Seed: {args.seed}")
    print(f"Won: {bool(g.won)} | Final Ante: {int(g.ante)} | Blinds Beaten: {blinds_beaten} | Best Hand: {int(best_hand):,}")
    print(f"Final Jokers: {[center_name(j.key) for j in g.jokers]}")
    print(f"Turns: {total_turns} | Legal: {legal_ok}/{total_turns} ({100*legal_ok/max(1,total_turns):.1f}%)")
    print(f"Speed: {total_tokens/max(1e-6,elapsed):.1f} tok/s | Avg tok/turn: {total_tokens/max(1,total_turns):.1f} | Wall: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
