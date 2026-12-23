"""End-to-end CPU smoke test for Ambition (v8): atomic SwapBuyJoker, Deck feats,
Endless Frontier Go-Explore, Combo-Seed Curriculum, and lossless warm-start from exp07."""

from __future__ import annotations

import time
import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.observation import encode_observation

from src.action_pack import (
    MAX_PACK_ACTIONS,
    SWAP_BUY_ATYPE,
    ParallelBalatroVecEnv,
    append_swap_buy_actions,
    compute_deck_feats,
    pack_action_table_row,
    step_env_with_swap_buy,
)
from src.evaluate import _pack_obs_dict, evaluate_policy
from src.model import BalatroEntityActionNet, ModelConfig
import src.train_ppo  # noqa: F401


def test_atomic_swap_buy() -> None:
    # Play cleanly with our trained model until a real 5/5 full-slot Shop appears, then test SwapBuyJoker!
    ckpt = torch.load("runs/exp07_v7_bossfix_meta_goexplore_30M/best_winrate.pt", map_location="cpu", weights_only=False)
    mcfg = ModelConfig(use_swap_buy=True, use_endless_feats=True)
    model = BalatroEntityActionNet(mcfg)
    model.load_weights_flexible(ckpt["model_state_dict"])
    model.eval()

    env = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), end_on_win=False)
    obs, _ = env.reset(seed=1_000_000)
    obs_row = np.empty(614, dtype=np.float32)
    apack = np.zeros(MAX_PACK_ACTIONS, dtype=np.int32)
    df = np.zeros((1, 10), dtype=np.float32)
    rp = np.zeros((1, 12), dtype=np.float32)

    tested = False
    for _ in range(300):
        _pack_obs_dict(obs, obs_row)
        n_prim = pack_action_table_row(env._core.action_table(), apack)
        g = env.game
        n_tot = append_swap_buy_actions(g, obs_row, apack, n_prim) if obs_row[3] > 0.5 else n_prim
        if n_tot > n_prim:
            pw = int(apack[n_prim])
            sell_j = ((pw >> 12) & 0x1F) - 1
            buy_s = (pw & 0xFFF) - 1
            old_keys = [j.key for j in g.jokers]
            target_key = g.shop_jokers[buy_s].key
            o2, r2, tm2, tr2, inf2 = step_env_with_swap_buy(env, n_prim, pw, n_prim)
            new_keys = [j.key for j in env.game.jokers]
            assert target_key in new_keys, f"Expected {target_key} in {new_keys}!"
            assert len(new_keys) == len(old_keys), f"Joker count changed: {old_keys} -> {new_keys}"
            print(
                f"Atomic SwapBuyJoker VERIFIED LIVE! Sold slot {sell_j} ({old_keys[sell_j]}) -> "
                f"Bought {target_key}! ({n_tot - n_prim} SwapBuy options available)"
            )
            tested = True
            break
        compute_deck_feats(g, df[0])
        with torch.no_grad():
            logits, _ = model(
                torch.from_numpy(obs_row[None, :]),
                torch.from_numpy(apack[None, :max(1, n_tot)]),
                round_played=torch.from_numpy(rp),
                deck_feats=torch.from_numpy(df),
            )
        a_idx = int(logits[0].argmax().item())
        obs, _, tm, tr, _ = step_env_with_swap_buy(env, a_idx, int(apack[a_idx]), n_prim)
        if tm or tr:
            obs, _ = env.reset(seed=1_000_001)
    assert tested, "Never encountered a full-slot shop with affordable joker!"


def test_vec_env() -> None:
    env = ParallelBalatroVecEnv(
        num_envs=16,
        num_workers=4,
        env_threads_per_worker=1,
        seed=808,
        late_ante_workers=2,
        snap_min_ante=1,
        snap_max_ante=12,
        use_swap_buy=True,
        use_deck_feats=True,
        end_on_win=False,
        combo_seeds_path="data/combo_seeds.json",
        combo_seed_prob=0.5,
    )
    try:
        obs, ap, al, rp, df = env.reset()
        assert obs.shape == (16, 614) and df.shape == (16, 10)
        assert float(df[:, 0].mean()) > 0.05, f"Expected non-zero king_frac in deck_feats, got {df[0]}"
        t0 = time.perf_counter()
        for _ in range(25):
            a0 = np.zeros(8, dtype=np.int64)
            a1 = np.zeros(8, dtype=np.int64)
            env.start_step_half(0, a0)
            env.start_step_half(1, a1)
            env.finish_step_half(0)
            env.finish_step_half(1)
        dt = time.perf_counter() - t0
        print(
            f"VecEnv Endless+SwapBuy+DeckFeats+ComboSeeds 25 steps OK in {dt:.2f}s | "
            f"deck_feats[0][:5]={np.round(df[0, :5], 3).tolist()} | snaps={env.snap_pool_counts()}"
        )
    finally:
        env.close()


def test_benchmrk_warmstart() -> None:
    ckpt = torch.load("runs/exp07_v7_bossfix_meta_goexplore_30M/best_winrate.pt", map_location="cpu", weights_only=False)
    mcfg = ModelConfig(use_swap_buy=True, use_endless_feats=True)
    model = BalatroEntityActionNet(mcfg)
    model.load_weights_flexible(ckpt["model_state_dict"])
    ev = evaluate_policy(model, ["BENCHMRK"], torch.device("cpu"), deterministic=True, end_on_win=False, max_steps=3000)
    print(
        f"Ambition v8 Step-0 blind on BENCHMRK (Endless): ante={ev.max_ante}, blinds={ev.mean_blinds:.0f}, "
        f"won_base={ev.wins>0}, best_hand=10^{ev.max_best_log10:.2f}, swap_buys={ev.swap_buys}"
    )


def main() -> None:
    test_atomic_swap_buy()
    test_vec_env()
    test_benchmrk_warmstart()
    print("ALL AMBITION V8 SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
