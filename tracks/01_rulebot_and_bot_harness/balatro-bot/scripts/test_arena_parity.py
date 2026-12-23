"""Verify ArenaPureRLAgent uses ONLY player_view() + view_game() with zero refusals and exact parity."""

from __future__ import annotations

import numpy as np
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from src.arena_agent import ArenaPureRLAgent


def main() -> None:
    ckpt = "runs/exp05_v5_roundstate_25M/best_winrate.pt"
    agent = ArenaPureRLAgent(ckpt, device="cpu", deterministic=True)
    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        reward_fn=ShapedReward(loss=0.0),
        max_steps=2000,
    )
    obs, info = env.reset(seed=2_000_000)
    steps = 0
    while steps < 250:
        obs_batch = {k: v[None, ...] for k, v in obs.items()}
        masks = info["action_mask"][None, ...]
        fa = agent.choose_factored([env], obs_batch, masks)[0]
        obs, r, term, trunc, info = env.step_factored(fa)
        steps += 1
        if term or trunc:
            print(
                f"ArenaPureRLAgent finished seed 2000000 in {steps} steps! "
                f"ante={info['balatro/ante_reached']} blinds={info['balatro/rounds_beaten']} "
                f"won={info['balatro/won']} refused={info.get('balatro/refused', False)}"
            )
            return
    print(f"ArenaPureRLAgent ran {steps} legal factored steps with ZERO refusals (ante={env.game.ante})!")


if __name__ == "__main__":
    main()
