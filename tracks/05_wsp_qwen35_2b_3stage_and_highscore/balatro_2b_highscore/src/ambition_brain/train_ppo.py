"""Fast GPU-accelerated vectorized PPO trainer for Ambition (v8) Pure-RL Balatro Policy.

Ambition v8 upgrades:
  - Atomic `SwapBuyJoker(sell_j, buy_s)` ("take-and-sell") action (`--use-swap-buy`), scoring
    dropped joker + bought shop joker jointly in one pass and executing `SellJoker` + `BuyCard`.
  - Full-Deck Composition (10 dims) + Exact Endless Retrigger Physics (Baron, Mime, Red Seal,
    Hanging Chad, Photograph, Sock & Buskin, Dusk, Blueprint, Brainstorm, Triboulet) +
    Consumable-Target features (`Death` polarity, `Strength`, `Chariot`, `Justice`, `Hanged Man`).
  - Endless Mode (`--endless` -> `end_on_win=False`) with Endless Ante rewards + strictly-new
    episode-peak `log10(hand_score)` exponent rewards + Endless Frontier Go-Explore Pool
    (Antes 4..18+) + Natural Combo-Seed Curriculum (`data/combo_seeds.json`).
  - Retains all v6/v7 refinements: Critic Warmup, Async Double-Buffering, Streak Penalty,
    Watchdog, CUDA `empty_cache()`, and lossless warm-start from v7 (`exp07`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from jackdaw.env.rust_gym import OBS_LEN
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    class SummaryWriter:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None: pass
        def add_scalar(self, *args: Any, **kwargs: Any) -> None: pass
        def close(self) -> None: pass


def _set_below_normal_priority() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass

from src.ambition_brain.action_pack import DECK_FEAT_DIM, MAX_PACK_ACTIONS, SWAP_BUY_ATYPE, ParallelBalatroVecEnv
from src.ambition_brain.evaluate import VAL_SEEDS, evaluate_policy
from src.ambition_brain.model import (
    BalatroEntityActionNet,
    ModelConfig,
    OBS_PACK_END,
    compute_drspectred_potential_torch,
    compute_obs_synergy_potential,
)

_ACTION_BUCKETS = (32, 64, 128, 256, 384, 500)


def bucket_actions(max_a: int) -> int:
    for b in _ACTION_BUCKETS:
        if max_a <= b:
            return b
    return MAX_PACK_ACTIONS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--run-dir", type=str, default="runs")
    p.add_argument("--total-steps", type=int, default=40_000_000)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--env-threads", type=int, default=2)
    p.add_argument("--n-steps", type=int, default=64)
    p.add_argument("--n-epochs", type=int, default=2)
    p.add_argument("--minibatch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--lr-end", type=float, default=2.0e-5)
    p.add_argument("--gamma", type=float, default=0.9988)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--huber-vf-delta", type=float, default=0.0, help="If >0, use Huber loss with this delta for value head")
    p.add_argument("--split-adv-norm", action="store_true", help="Normalize GAE advantages separately for full-run vs late/Endless envs")
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--ent-coef-end", type=float, default=0.003)
    p.add_argument("--aux-score-coef", type=float, default=0.25)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=808)
    p.add_argument("--eval-freq", type=int, default=983_040)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--eval-batch-size", type=int, default=100)
    p.add_argument("--resume", type=str, default=None, help="Load model + optimizer state")
    p.add_argument("--init-weights", type=str, default=None, help="Lossless warm-start model weights")

    # v6/v8 Process & Ambition flags
    p.add_argument("--critic-warmup-updates", type=int, default=0)
    p.add_argument("--critic-warmup-lr", type=float, default=3e-4)
    p.add_argument("--late-ante-workers", type=int, default=0)
    p.add_argument("--snap-min-ante", type=int, default=4)
    p.add_argument("--snap-max-ante", type=int, default=18)
    p.add_argument("--snap-pool-per-ante", type=int, default=128)
    p.add_argument("--no-async-rollout", action="store_true")
    p.add_argument("--use-swap-buy", action="store_true", help="Enable atomic SwapBuyJoker(sell_j, buy_s)")
    p.add_argument("--use-endless-feats", action="store_true", help="Enable Deck feats + Baron/Mime/Chad/Death physics")
    p.add_argument("--use-shop-synergy-feats", action="store_true", help="Enable analytic Joker/Shop marginal synergy features")
    p.add_argument("--use-drspectred-v9", action="store_true", help="Enable DrSpectred v9 18d deck/draw-pile + Voucher/Pack/Digging/Tarot features")
    p.add_argument("--use-stier-shop-prior", action="store_true", help="Add learnable 2-param S-tier shop Joker Buy/Swap exploration prior")
    p.add_argument("--init-stier-buy-prior", type=float, default=0.0, help="Initial learnable BuyCard logit prior for S-tier Jokers (warm-start unlock)")
    p.add_argument("--init-stier-swap-prior", type=float, default=0.0, help="Initial learnable SwapBuy logit prior for S-tier Jokers (warm-start unlock)")
    p.add_argument("--use-death-order-feats", action="store_true", help="Add 3 asymmetric left/right selected card quality features for exact Death ordering")
    p.add_argument("--use-death-pack-prior", action="store_true", help="Add learnable 1-param Death pack exploration prior when right_val > left_val")
    p.add_argument("--init-death-prior", type=float, default=0.0, help="Initial learnable Death pack logit prior (warm-start unlock)")
    p.add_argument("--gym-workers", type=int, default=0, help="Number of dedicated Focused Gym workers (Joker Synergy + Tarot Deck-Fixing)")
    p.add_argument("--gym-stage", type=str, default="stage1", help="Focused Gym curriculum stage: stage1 (A1+B1), stage2 (A2+B2), stage3 (A2+B2+C), mixed, or A1/A2/B1/B2/C")
    p.add_argument("--gym-tarot-packs-1b", type=int, default=25, help="Mega Arcana/Spectral packs per 1-blind Tarot Gym episode (25=50 picks)")
    p.add_argument("--gym-tarot-packs-2b", type=int, default=18, help="Mega Arcana/Spectral packs per wave in 2-blind Tarot Gym")
    p.add_argument("--endless", action="store_true", help="Continue playing past Ante 8 (end_on_win=False)")
    p.add_argument("--combo-seeds", type=str, default=None, help="Path to combo_seeds.json curriculum")
    p.add_argument("--combo-seed-prob", type=float, default=0.0, help="Fraction of full-run resets from combo seeds")
    p.add_argument("--archetype-snaps", type=str, default=None, help="Path to archetype_snaps.json curriculum")
    p.add_argument("--archetype-prob", type=float, default=0.0, help="Fraction of late-worker resets from archetype snaps")

    # Model architecture options
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--d-action", type=int, default=96)
    p.add_argument("--no-subset-feats", action="store_true")
    p.add_argument("--no-held-pool", action="store_true")
    p.add_argument("--no-type-gate", action="store_true")
    p.add_argument("--no-pack-center", action="store_true")
    p.add_argument("--no-boss-emb", action="store_true")
    p.add_argument("--no-slot-pos", action="store_true")
    p.add_argument("--no-joker-score", action="store_true")
    p.add_argument("--no-center-meta", action="store_true")
    p.add_argument("--no-aux-score", action="store_true")
    p.add_argument("--no-round-state", action="store_true")

    # Clean typed ShapedReward flags
    p.add_argument("--r-step", type=float, default=0.0005)
    p.add_argument("--r-shop-step", type=float, default=0.0005)
    p.add_argument("--r-blind", type=float, default=0.30)
    p.add_argument("--r-boss", type=float, default=0.35)
    p.add_argument("--r-hands", type=float, default=0.015)
    p.add_argument("--r-score", type=float, default=0.03)
    p.add_argument("--r-win", type=float, default=8.0)
    p.add_argument("--r-loss", type=float, default=0.0)

    # Shaping, Endless & Anti-Spam flags
    p.add_argument("--free-move-penalty", type=float, default=0.045)
    p.add_argument("--free-streak-penalty", type=float, default=0.035)
    p.add_argument("--aux-money-coef", type=float, default=0.008)
    p.add_argument("--aux-joker-coef", type=float, default=0.0)
    p.add_argument("--aux-ante-exp", type=float, default=0.50)
    p.add_argument("--aux-blind-const", type=float, default=0.0)
    p.add_argument("--aux-endless-ante", type=float, default=0.0, help="Bonus per Endless Ante >= 9 reached")
    p.add_argument("--aux-endless-blind", type=float, default=0.0, help="Bonus per Endless Blind cleared at Ante >= 9")
    p.add_argument("--aux-log10-score", type=float, default=0.0, help="Bonus per new peak log10(hand) above 5.0 (1e5)")
    p.add_argument("--aux-blind-log10", type=float, default=0.0, help="Once-per-blind-clear bonus for blind peak log10 > 5.0")
    p.add_argument("--pbrs-synergy-coef", type=float, default=0.0, help="Ng-Harada-Russell PBRS coef on lineup_log2_synergy")
    p.add_argument("--pbrs-drspectred-coef", type=float, default=0.0, help="Ng-Harada-Russell PBRS coef on full DrSpectred v9 potential (Vouchers+Deck+Seals+Synergy+Jokers)")
    return p.parse_args()


def _set_critic_only_mode(model: nn.Module, critic_only: bool) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("value_head.") if critic_only else True


def main() -> None:
    args = parse_args()
    _set_below_normal_priority()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.70, 0)
    use_bf16 = device.type == "cuda"
    use_async = (not args.no_async_rollout) and (args.num_workers >= 2)
    end_on_win = not args.endless

    run_dir = Path(args.run_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    reward_cfg: dict[str, Any] = {
        "step_cost": args.r_step,
        "shop_step_cost": args.r_shop_step,
        "blind_beaten": args.r_blind,
        "boss_beaten": args.r_boss,
        "hands_left": args.r_hands,
        "score_progress": args.r_score,
        "win": args.r_win,
        "loss": args.r_loss,
    }
    use_aux_head = (not args.no_aux_score) and (args.aux_score_coef > 0.0)
    mcfg = ModelConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_action=args.d_action,
        use_subset_poker_feats=not args.no_subset_feats,
        use_held_card_pool=not args.no_held_pool,
        use_type_subset_gate=not args.no_type_gate,
        use_pack_center_emb=not args.no_pack_center,
        use_boss_blind_emb=not args.no_boss_emb,
        use_slot_pos_emb=not args.no_slot_pos,
        use_joker_score_feats=not args.no_joker_score,
        use_center_meta=not args.no_center_meta,
        use_aux_score_head=use_aux_head,
        use_round_state=not args.no_round_state,
        use_swap_buy=args.use_swap_buy,
        use_endless_feats=args.use_endless_feats,
        use_shop_synergy_feats=args.use_shop_synergy_feats,
        use_drspectred_v9=args.use_drspectred_v9,
        use_stier_shop_prior=args.use_stier_shop_prior,
        use_death_order_feats=args.use_death_order_feats,
        use_death_pack_prior=args.use_death_pack_prior,
        deck_feat_dim=DECK_FEAT_DIM if args.use_drspectred_v9 else 10,
    )
    enrich_pv = mcfg.use_pack_center_emb or mcfg.use_boss_blind_emb
    use_rs = mcfg.use_round_state
    use_ef = mcfg.use_endless_feats

    config = {**vars(args), "model_config": asdict(mcfg), "reward_cfg": reward_cfg}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    model = BalatroEntityActionNet(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{args.run_name}] device={device} params={n_params:,} bf16={use_bf16} "
        f"endless={args.endless} swap_buy={args.use_swap_buy} endless_feats={use_ef} "
        f"late_workers={args.late_ante_workers}/{args.num_workers} combo_p={args.combo_seed_prob} "
        f"critic_warmup={args.critic_warmup_updates}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4, fused=use_bf16
    )

    best_blinds = -1.0
    best_wr_key = (-1.0, -1.0)
    best_endless_key = (-1, -1.0, -1.0)
    val_seeds = VAL_SEEDS[: args.eval_episodes]
    eval_history: list[dict[str, Any]] = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_weights_flexible(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        print(f"Resumed model+opt from {args.resume}", flush=True)
    elif args.init_weights:
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        missing, expanded = model.load_weights_flexible(ckpt["model_state_dict"])
        print(
            f"Warm-started weights from {args.init_weights} (expanded={expanded}, new_zero_init={missing})",
            flush=True,
        )
        if model.stier_shop_prior is not None and (args.init_stier_buy_prior != 0.0 or args.init_stier_swap_prior != 0.0):
            with torch.no_grad():
                model.stier_shop_prior[0] = args.init_stier_buy_prior
                model.stier_shop_prior[1] = args.init_stier_swap_prior
            print(
                f"Initialized learnable stier_shop_prior = [{args.init_stier_buy_prior:+.2f}, {args.init_stier_swap_prior:+.2f}]",
                flush=True,
            )
        if model.death_pack_prior is not None and args.init_death_prior != 0.0:
            with torch.no_grad():
                model.death_pack_prior[0] = args.init_death_prior
            print(f"Initialized learnable death_pack_prior = [{args.init_death_prior:+.2f}]", flush=True)
        ev0 = evaluate_policy(
            model,
            val_seeds,
            device,
            deterministic=True,
            batch_size=args.eval_batch_size,
            max_steps=args.max_steps,
            enrich_pv=enrich_pv,
            end_on_win=end_on_win,
        )
        print(
            f"  [EVAL STEP-0 ZERO-SHOT {ev0.num_episodes} seeds ({'endless' if args.endless else 'base'})] "
            f"blinds={ev0.mean_blinds:.2f} +/- {ev0.se_blinds:.2f} | "
            f"ante={ev0.mean_ante:.2f} (max {ev0.max_ante}) | "
            f"wins={ev0.wins}/{ev0.num_episodes} ({100*ev0.win_rate:.1f}%) | "
            f"best_hand=10^{ev0.max_best_log10:.2f} (mean 10^{ev0.mean_best_log10:.2f}) | "
            f"sb={ev0.swap_buys} len={ev0.mean_length:.1f} ({ev0.elapsed_sec:.1f}s)",
            flush=True,
        )
        rec0 = {"step": 0, **asdict(ev0)}
        eval_history.append(rec0)
        (run_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2) + "\n")
        best_blinds = ev0.mean_blinds
        best_wr_key = (ev0.win_rate, ev0.mean_blinds)
        best_endless_key = (ev0.max_ante, ev0.max_best_log10, ev0.mean_best_log10)
        ckpt0 = {
            "step": 0,
            "model_config": asdict(mcfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "eval": rec0,
            "args": vars(args),
        }
        torch.save(ckpt0, run_dir / "best_model.pt")
        torch.save(ckpt0, run_dir / "best_winrate.pt")
        torch.save(ckpt0, run_dir / "best_endless.pt")

    env = ParallelBalatroVecEnv(
        num_envs=args.num_envs,
        num_workers=args.num_workers,
        env_threads_per_worker=args.env_threads,
        seed=args.seed,
        max_steps=args.max_steps,
        reward_cfg=reward_cfg,
        enrich_pv=enrich_pv,
        late_ante_workers=args.late_ante_workers,
        snap_min_ante=args.snap_min_ante,
        snap_max_ante=args.snap_max_ante,
        snap_pool_per_ante=args.snap_pool_per_ante,
        use_swap_buy=args.use_swap_buy,
        use_deck_feats=use_ef,
        end_on_win=end_on_win,
        combo_seeds_path=args.combo_seeds,
        combo_seed_prob=args.combo_seed_prob,
        archetype_snaps_path=args.archetype_snaps,
        archetype_prob=args.archetype_prob,
        gym_workers=args.gym_workers,
        gym_stage=args.gym_stage,
        gym_tarot_packs_1b=args.gym_tarot_packs_1b,
        gym_tarot_packs_2b=args.gym_tarot_packs_2b,
    )

    T = args.n_steps
    N = args.num_envs
    batch_size = T * N
    num_updates = max(1, args.total_steps // batch_size)
    is_late_env = env.is_late_env
    is_gym_env = env.is_gym_env

    buf_obs = np.empty((T, N, OBS_LEN), dtype=np.float32)
    buf_apack = np.empty((T, N, MAX_PACK_ACTIONS), dtype=np.int32)
    buf_alen = np.empty((T, N), dtype=np.int32)
    buf_rplay = np.empty((T, N, 12), dtype=np.float32)
    buf_deckf = np.empty((T, N, DECK_FEAT_DIM), dtype=np.float32)
    buf_act = np.empty((T, N), dtype=np.int64)
    buf_logp = np.empty((T, N), dtype=np.float32)
    buf_val = np.empty((T, N), dtype=np.float32)
    buf_rew = np.empty((T, N), dtype=np.float32)
    buf_done = np.empty((T, N), dtype=np.bool_)
    buf_aux_play = np.empty((T, N), dtype=np.bool_)
    buf_aux_sc_mask = np.empty((T, N), dtype=np.bool_)
    buf_aux_sc_tgt = np.empty((T, N), dtype=np.float32)
    buf_aux_clr_tgt = np.empty((T, N), dtype=np.float32)

    pin_roll_obs = torch.empty((N, OBS_LEN), dtype=torch.float32, pin_memory=use_bf16)
    pin_roll_act = torch.empty((N, MAX_PACK_ACTIONS), dtype=torch.int32, pin_memory=use_bf16)
    pin_roll_rp = torch.empty((N, 12), dtype=torch.float32, pin_memory=use_bf16)
    pin_roll_df = torch.empty((N, DECK_FEAT_DIM), dtype=torch.float32, pin_memory=use_bf16)

    obs_flat, act_packed, act_len, round_played, deck_feats = env.reset()
    prev_dollars_log = obs_flat[:, 12].copy()
    prev_jokers = obs_flat[:, OBS_PACK_END + 1].copy()
    prev_ante = (obs_flat[:, 10] * 8.0).round().copy()
    prev_round = (obs_flat[:, 11] * 30.0).round().copy()
    prev_prog = obs_flat[:, 19].copy()
    ep_len_cur = np.zeros((N,), dtype=np.int32)
    free_streak = np.zeros((N,), dtype=np.int32)
    ep_peak_log10 = np.full((N,), 5.0, dtype=np.float32)  # peak log10(hand) above 1e5
    blind_peak_log10 = np.full((N,), 5.0, dtype=np.float32)  # per-blind peak log10 above 1e5
    if args.pbrs_drspectred_coef != 0.0:
        prev_phi = (
            args.pbrs_drspectred_coef
            * compute_drspectred_potential_torch(
                torch.from_numpy(obs_flat), torch.from_numpy(deck_feats)
            ).numpy()
        ).astype(np.float32)
    elif args.pbrs_synergy_coef != 0.0:
        prev_phi = (
            args.pbrs_synergy_coef
            * np.minimum(
                compute_obs_synergy_potential(
                    torch.from_numpy(obs_flat), torch.from_numpy(deck_feats)
                ).numpy(),
                75.0,
            )
        ).astype(np.float32)
    else:
        prev_phi = np.zeros((N,), dtype=np.float32)

    recent_full_blinds: list[int] = []
    recent_full_antes: list[int] = []
    recent_full_wins: list[int] = []
    recent_full_lens: list[int] = []
    recent_late_wins: list[int] = []
    recent_late_antes: list[int] = []
    recent_gym_a_l10: list[float] = []
    recent_gym_b_l10: list[float] = []
    recent_gym_c_l10: list[float] = []
    recent_gym_b1_surv: list[int] = []
    alltime_max_ante = 0
    alltime_max_log10 = 0.0

    next_eval_step = args.eval_freq
    t_start = time.perf_counter()
    global_step = 0
    peak_sps = 0.0
    critic_only_active = False

    sl0 = env.half_slice(0)
    sl1 = env.half_slice(1)
    n0 = sl0.stop - sl0.start
    n1 = sl1.stop - sl1.start
    ar_full = np.arange(N)
    ar_h0 = np.arange(n0)
    ar_h1 = np.arange(n1)

    def _infer_slice(
        t: int,
        sl: slice,
        ar_local: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int, int, int]:
        obs_s = obs_flat[sl]
        ap_s = act_packed[sl]
        al_s = act_len[sl]
        rp_s = round_played[sl]
        df_s = deck_feats[sl]

        buf_obs[t, sl] = obs_s
        buf_apack[t, sl] = ap_s
        buf_alen[t, sl] = al_s
        buf_rplay[t, sl] = rp_s
        if use_ef:
            buf_deckf[t, sl] = df_s
        max_a = bucket_actions(int(al_s.max()))

        pin_roll_obs[sl].copy_(torch.from_numpy(obs_s))
        pin_roll_act[sl, :max_a].copy_(torch.from_numpy(ap_s[:, :max_a]))
        if use_rs:
            pin_roll_rp[sl].copy_(torch.from_numpy(rp_s))
        if use_ef:
            pin_roll_df[sl].copy_(torch.from_numpy(df_s))

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            g_obs = pin_roll_obs[sl].to(device, non_blocking=True)
            g_act = pin_roll_act[sl, :max_a].to(device, non_blocking=True)
            g_rp = pin_roll_rp[sl].to(device, non_blocking=True) if use_rs else None
            g_df = pin_roll_df[sl].to(device, non_blocking=True) if use_ef else None
            logits, values = model(g_obs, g_act, round_played=g_rp, deck_feats=g_df)
            dist = torch.distributions.Categorical(logits=logits)
            actions_t = dist.sample()
            logp_t = dist.log_prob(actions_t)

        actions_np = actions_t.cpu().numpy()
        chosen_types = (ap_s[ar_local, actions_np] >> 17) & 0x3F
        is_play = chosen_types == 0
        is_free = (chosen_types >= 15) & (chosen_types <= 20)
        is_sb = chosen_types == SWAP_BUY_ATYPE

        buf_act[t, sl] = actions_np
        buf_logp[t, sl] = logp_t.cpu().numpy()
        buf_val[t, sl] = values.cpu().numpy()
        return (
            actions_np,
            is_play,
            is_free,
            int(is_free.sum()),
            int(is_play.sum()),
            int((chosen_types == 1).sum()),
            int(((chosen_types == 8) | (chosen_types == 13) | (chosen_types == 22)).sum()),
            int((chosen_types == 5).sum()),
            int(is_sb.sum()),
        )

    def _postprocess_slice(
        t: int,
        sl: slice,
        is_play: np.ndarray,
        is_free: np.ndarray,
    ) -> None:
        nonlocal alltime_max_ante, alltime_max_log10
        obs_s = obs_flat[sl]
        rew_s = env.rewards[sl]
        done_s = env.dones[sl]
        won_s = env.ep_won[sl]
        ante_s = env.ep_ante[sl]
        blinds_s = env.ep_blinds[sl]
        hl10_s = env.hand_log10[sl]
        late_s = is_late_env[sl]
        gym_s = is_gym_env[sl]
        not_gym = (~gym_s).astype(np.float32)

        ep_len_cur[sl] += 1

        next_prog = obs_s[:, 19]
        entered_cashout = obs_s[:, 2] > 0.5
        won_step = done_s & won_s & (~gym_s)
        cleared = is_play & (((~done_s) & entered_cashout) | won_step)
        sc_delta = np.where(
            cleared,
            np.clip(1.0 - prev_prog[sl], 0.0, 1.0),
            np.clip(next_prog - prev_prog[sl], 0.0, 1.0),
        )
        buf_aux_play[t, sl] = is_play & (~gym_s)
        buf_aux_sc_mask[t, sl] = is_play & (~gym_s) & ((~done_s) | won_step)
        buf_aux_sc_tgt[t, sl] = sc_delta.astype(np.float32)
        buf_aux_clr_tgt[t, sl] = cleared.astype(np.float32)

        step_r = np.nan_to_num(rew_s, nan=0.0, posinf=60.0, neginf=-10.0).copy()
        fs = np.where(is_free, free_streak[sl] + 1, 0)
        if args.free_move_penalty != 0.0:
            step_r -= args.free_move_penalty * is_free.astype(np.float32) * not_gym
        if args.free_streak_penalty != 0.0:
            extra_streak = np.maximum(fs - 1, 0).astype(np.float32)
            step_r -= np.minimum(0.12, args.free_streak_penalty * extra_streak) * not_gym
        free_streak[sl] = np.where(done_s, 0, fs)

        cur_dollars_log = obs_s[:, 12]
        cur_jokers = obs_s[:, OBS_PACK_END + 1]
        cur_ante = (obs_s[:, 10] * 8.0).round()
        cur_round = (obs_s[:, 11] * 30.0).round()
        alive = (~done_s).astype(np.float32) * not_gym

        if args.aux_money_coef != 0.0:
            d_cap = 8.0 if args.endless else 4.75
            d_cap_cur = np.minimum(cur_dollars_log, d_cap)
            d_cap_prev = np.minimum(prev_dollars_log[sl], d_cap)
            step_r += args.aux_money_coef * (d_cap_cur - d_cap_prev) * alive
        if args.aux_joker_coef != 0.0:
            step_r += args.aux_joker_coef * (cur_jokers - prev_jokers[sl]) * alive
        if args.aux_ante_exp != 0.0:
            ante_up = np.maximum(cur_ante - prev_ante[sl], 0.0) * alive
            step_r += args.aux_ante_exp * ante_up * np.minimum((cur_ante / 8.0) ** 2, 4.0)
        if args.aux_endless_ante != 0.0:
            ante_up_e = np.maximum(cur_ante - prev_ante[sl], 0.0) * alive * (cur_ante >= 9.0).astype(np.float32)
            step_r += args.aux_endless_ante * ante_up_e * (1.0 + 0.25 * np.maximum(cur_ante - 9.0, 0.0))
        if args.aux_blind_const != 0.0:
            round_up = np.maximum(cur_round - prev_round[sl], 0.0) * alive
            step_r += args.aux_blind_const * round_up

        # Strictly-new episode-peak log10(hand_score) exponent bonus (real Balatro streams only!)
        if (is_play & (~gym_s)).any():
            max_h = float(hl10_s[is_play & (~gym_s)].max())
            if max_h > alltime_max_log10:
                alltime_max_log10 = max_h
        if args.aux_log10_score != 0.0:
            new_peak = np.maximum(ep_peak_log10[sl], hl10_s)
            delta_e = np.clip(new_peak - ep_peak_log10[sl], 0.0, 20.0)
            step_r += args.aux_log10_score * delta_e * is_play.astype(np.float32) * not_gym
            ep_peak_log10[sl] = np.where(done_s, 5.0, new_peak)
        else:
            ep_peak_log10[sl] = np.where(done_s, 5.0, ep_peak_log10[sl])

        if args.aux_blind_log10 != 0.0 or args.aux_endless_blind != 0.0:
            b_peak = np.where(is_play, np.maximum(blind_peak_log10[sl], hl10_s), blind_peak_log10[sl])
            if args.aux_blind_log10 != 0.0:
                b_bonus = np.clip(b_peak - 5.0, 0.0, 45.0)
                step_r += args.aux_blind_log10 * b_bonus * cleared.astype(np.float32) * not_gym
            if args.aux_endless_blind != 0.0:
                step_r += args.aux_endless_blind * (prev_ante[sl] >= 9.0).astype(np.float32) * cleared.astype(np.float32) * not_gym
            blind_peak_log10[sl] = np.where(cleared | done_s, 5.0, b_peak)

        # Ng-Harada-Russell Potential-Based Reward Shaping (PBRS â€” full/late Balatro only; Gym uses pure score!)
        if args.pbrs_drspectred_coef != 0.0 or args.pbrs_synergy_coef != 0.0:
            if args.pbrs_drspectred_coef != 0.0:
                phi_cur = (
                    args.pbrs_drspectred_coef
                    * compute_drspectred_potential_torch(
                        torch.from_numpy(obs_s), torch.from_numpy(deck_feats[sl])
                    ).numpy()
                ).astype(np.float32)
            else:
                phi_cur = (
                    args.pbrs_synergy_coef
                    * np.minimum(
                        compute_obs_synergy_potential(
                            torch.from_numpy(obs_s), torch.from_numpy(deck_feats[sl])
                        ).numpy(),
                        75.0,
                    )
                ).astype(np.float32)
            pbrs_r = np.where(done_s, -prev_phi[sl], args.gamma * phi_cur - prev_phi[sl]) * not_gym
            step_r += pbrs_r
            prev_phi[sl] = phi_cur * not_gym

        if (~gym_s).any():
            max_cur_a = int(cur_ante[~gym_s].max())
            if max_cur_a > alltime_max_ante:
                alltime_max_ante = max_cur_a

        prev_dollars_log[sl] = cur_dollars_log
        prev_jokers[sl] = cur_jokers
        prev_ante[sl] = cur_ante
        prev_round[sl] = cur_round
        prev_prog[sl] = next_prog

        buf_rew[t, sl] = step_r
        buf_done[t, sl] = done_s

        if done_s.any():
            idx = np.flatnonzero(done_s)
            for j in idx:
                if gym_s[j]:
                    g_l10 = float(ante_s[j]) / 100.0
                    g_mode = int(blinds_s[j])
                    if g_mode in (1, 2):
                        recent_gym_a_l10.append(g_l10)
                    elif g_mode in (3, 4):
                        recent_gym_b_l10.append(g_l10)
                    else:
                        recent_gym_c_l10.append(g_l10)
                    if g_mode in (2, 4, 5):
                        recent_gym_b1_surv.append(int(won_s[j]))
                    continue
                a_end = int(ante_s[j])
                if a_end > alltime_max_ante:
                    alltime_max_ante = a_end
                if late_s[j]:
                    recent_late_wins.append(int(won_s[j]))
                    recent_late_antes.append(a_end)
                else:
                    recent_full_blinds.append(int(blinds_s[j]))
                    recent_full_antes.append(a_end)
                    recent_full_wins.append(int(won_s[j]))
                    recent_full_lens.append(int(ep_len_cur[sl][j]))
            ep_len_cur[sl][idx] = 0
            if len(recent_full_blinds) > 500:
                del recent_full_blinds[:-500]
                del recent_full_antes[:-500]
                del recent_full_wins[:-500]
                del recent_full_lens[:-500]
            if len(recent_late_wins) > 500:
                del recent_late_wins[:-500]
                del recent_late_antes[:-500]
            for gl in (recent_gym_a_l10, recent_gym_b_l10, recent_gym_c_l10, recent_gym_b1_surv):
                if len(gl) > 500:
                    del gl[:-500]

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for update in range(1, num_updates + 1):
            in_critic_warmup = update <= args.critic_warmup_updates
            if in_critic_warmup != critic_only_active:
                _set_critic_only_mode(model, in_critic_warmup)
                critic_only_active = in_critic_warmup
                if not in_critic_warmup:
                    print(
                        f"  [CRITIC WARMUP COMPLETE @ upd {update-1} / step {global_step:,}] "
                        f"Unfreezing full Ambition policy+trunk! snap_pool={env.snap_pool_counts()}",
                        flush=True,
                    )

            if in_critic_warmup:
                lr_now = args.critic_warmup_lr
                ent_coef = 0.0
            else:
                eff_u = update - args.critic_warmup_updates
                eff_total = max(1, num_updates - args.critic_warmup_updates)
                frac = (eff_u - 1) / max(1, eff_total - 1)
                lr_now = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * frac))
                ent_coef = args.ent_coef + (args.ent_coef_end - args.ent_coef) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            cnt_free = cnt_disc = cnt_buy = cnt_reroll = cnt_play = cnt_sb = 0

            # --- 1. Rollout collection ---
            model.eval()
            t_roll = time.perf_counter()
            if use_async:
                pend0: tuple[np.ndarray, np.ndarray] | None = None
                pend1: tuple[np.ndarray, np.ndarray] | None = None
                for t in range(T):
                    if pend0 is not None:
                        env.finish_step_half(0)
                        _postprocess_slice(t - 1, sl0, pend0[0], pend0[1])
                    a0, ip0, if0, cf, cp, cd, cb, cr, csb = _infer_slice(t, sl0, ar_h0)
                    cnt_free += cf
                    cnt_play += cp
                    cnt_disc += cd
                    cnt_buy += cb
                    cnt_reroll += cr
                    cnt_sb += csb
                    env.start_step_half(0, a0)
                    pend0 = (ip0, if0)

                    if pend1 is not None:
                        env.finish_step_half(1)
                        _postprocess_slice(t - 1, sl1, pend1[0], pend1[1])
                    a1, ip1, if1, cf, cp, cd, cb, cr, csb = _infer_slice(t, sl1, ar_h1)
                    cnt_free += cf
                    cnt_play += cp
                    cnt_disc += cd
                    cnt_buy += cb
                    cnt_reroll += cr
                    cnt_sb += csb
                    env.start_step_half(1, a1)
                    pend1 = (ip1, if1)

                assert pend0 is not None and pend1 is not None
                env.finish_step_half(0)
                _postprocess_slice(T - 1, sl0, pend0[0], pend0[1])
                env.finish_step_half(1)
                _postprocess_slice(T - 1, sl1, pend1[0], pend1[1])
            else:
                sl_all = slice(0, N)
                for t in range(T):
                    act_all, ip_all, if_all, cf, cp, cd, cb, cr, csb = _infer_slice(t, sl_all, ar_full)
                    cnt_free += cf
                    cnt_play += cp
                    cnt_disc += cd
                    cnt_buy += cb
                    cnt_reroll += cr
                    cnt_sb += csb
                    env.step(act_all)
                    _postprocess_slice(t, sl_all, ip_all, if_all)

            dt_roll = time.perf_counter() - t_roll
            global_step += batch_size

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pin_roll_obs.copy_(torch.from_numpy(obs_flat))
                g_rp_last = None
                g_df_last = None
                if use_rs:
                    pin_roll_rp.copy_(torch.from_numpy(round_played))
                    g_rp_last = pin_roll_rp.to(device, non_blocking=True)
                if use_ef:
                    pin_roll_df.copy_(torch.from_numpy(deck_feats))
                    g_df_last = pin_roll_df.to(device, non_blocking=True)
                _, _, next_val_t, _, _, _, _ = model.encode_state(
                    pin_roll_obs.to(device, non_blocking=True),
                    round_played=g_rp_last,
                    deck_feats=g_df_last,
                )
            next_val = next_val_t.float().cpu().numpy()

            # --- 2. GAE(lambda) ---
            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros((N,), dtype=np.float32)
            for t in reversed(range(T)):
                non_term = 1.0 - buf_done[t].astype(np.float32)
                nv = next_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + args.gamma * nv * non_term - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
                adv[t] = last_gae
            returns = adv + buf_val
            if args.split_adv_norm:
                # Normalize full-run, late/Endless, and Focused Gym advantages independently
                # so high-scale Endless or Gym log10 returns never squash cold Ante-1..8 gradients!
                m_full = (~is_late_env) & (~is_gym_env)
                for m_stream in (m_full, is_late_env, is_gym_env):
                    if m_stream.any():
                        as_t = adv[:, m_stream]
                        adv[:, m_stream] = (as_t - as_t.mean()) / (as_t.std() + 1e-8)

            flat_obs = buf_obs.reshape(batch_size, OBS_LEN)
            flat_apack = buf_apack.reshape(batch_size, MAX_PACK_ACTIONS)
            flat_alen = buf_alen.reshape(batch_size)
            flat_rplay = buf_rplay.reshape(batch_size, 12)
            flat_deckf = buf_deckf.reshape(batch_size, DECK_FEAT_DIM)
            flat_act = buf_act.reshape(batch_size)
            flat_logp = buf_logp.reshape(batch_size)
            flat_val = buf_val.reshape(batch_size)
            flat_adv = adv.reshape(batch_size)
            flat_ret = returns.reshape(batch_size)
            flat_aux_play = buf_aux_play.reshape(batch_size)
            flat_aux_scm = buf_aux_sc_mask.reshape(batch_size)
            flat_aux_sc = buf_aux_sc_tgt.reshape(batch_size)
            flat_aux_clr = buf_aux_clr_tgt.reshape(batch_size)

            # --- 3. Clean Unbiased Minibatched PPO + Aux Score Supervision ---
            model.train()
            t_opt = time.perf_counter()
            pg_losses, vf_losses, aux_losses, entropies, approx_kls = [], [], [], [], []
            inds = np.arange(batch_size)

            for _epoch in range(args.n_epochs):
                np.random.shuffle(inds)
                for s in range(0, batch_size, args.minibatch_size):
                    mb = inds[s : s + args.minibatch_size]
                    s_obs = torch.from_numpy(flat_obs[mb]).to(device, non_blocking=True)
                    s_rp = torch.from_numpy(flat_rplay[mb]).to(device, non_blocking=True) if use_rs else None
                    s_df = torch.from_numpy(flat_deckf[mb]).to(device, non_blocking=True) if use_ef else None
                    s_ret = torch.from_numpy(flat_ret[mb]).to(device, non_blocking=True)
                    s_old_val = torch.from_numpy(flat_val[mb]).to(device, non_blocking=True)

                    if in_critic_warmup:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            _, _, new_val, _, _, _, _ = model.encode_state(
                                s_obs, round_played=s_rp, deck_feats=s_df
                            )
                            v_clipped = s_old_val + torch.clamp(
                                new_val - s_old_val, -args.clip_range, args.clip_range
                            )
                            if args.huber_vf_delta > 0.0:
                                vl1 = F.huber_loss(new_val.float(), s_ret.float(), delta=args.huber_vf_delta, reduction="none")
                                vl2 = F.huber_loss(v_clipped.float(), s_ret.float(), delta=args.huber_vf_delta, reduction="none")
                                vf_loss = torch.max(vl1, vl2).mean()
                            else:
                                vf_loss = 0.5 * torch.max((new_val - s_ret) ** 2, (v_clipped - s_ret) ** 2).mean()
                            loss = args.vf_coef * vf_loss

                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.value_head.parameters(), args.max_grad_norm)
                        optimizer.step()

                        pg_losses.append(0.0)
                        vf_losses.append(vf_loss.item())
                        aux_losses.append(0.0)
                        entropies.append(0.0)
                        approx_kls.append(0.0)
                        continue

                    max_a = bucket_actions(int(flat_alen[mb].max()))
                    s_apack = torch.from_numpy(flat_apack[mb, :max_a]).to(device, non_blocking=True)
                    s_adv = torch.from_numpy(flat_adv[mb]).to(device, non_blocking=True)
                    s_adv = (s_adv - s_adv.mean()) / (s_adv.std() + 1e-8)
                    s_old_logp = torch.from_numpy(flat_logp[mb]).to(device, non_blocking=True)
                    s_act = torch.from_numpy(flat_act[mb]).to(device, non_blocking=True)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if use_aux_head:
                            logits, new_val, aux_preds = model(
                                s_obs, s_apack, chosen_act=s_act, round_played=s_rp, deck_feats=s_df
                            )
                        else:
                            logits, new_val = model(
                                s_obs, s_apack, round_played=s_rp, deck_feats=s_df
                            )
                            aux_preds = None

                        dist = torch.distributions.Categorical(logits=logits)
                        new_logp = dist.log_prob(s_act)
                        entropy = dist.entropy().mean()

                        log_ratio = new_logp - s_old_logp
                        ratio = log_ratio.exp()
                        pg1 = -s_adv * ratio
                        pg2 = -s_adv * torch.clamp(ratio, 1.0 - args.clip_range, 1.0 + args.clip_range)
                        pg_loss = torch.max(pg1, pg2).mean()

                        v_clipped = s_old_val + torch.clamp(
                            new_val - s_old_val, -args.clip_range, args.clip_range
                        )
                        if args.huber_vf_delta > 0.0:
                            vl1 = F.huber_loss(new_val.float(), s_ret.float(), delta=args.huber_vf_delta, reduction="none")
                            vl2 = F.huber_loss(v_clipped.float(), s_ret.float(), delta=args.huber_vf_delta, reduction="none")
                            vf_loss = torch.max(vl1, vl2).mean()
                        else:
                            vf_loss = 0.5 * torch.max((new_val - s_ret) ** 2, (v_clipped - s_ret) ** 2).mean()

                        aux_loss_val = 0.0
                        loss = pg_loss + args.vf_coef * vf_loss - ent_coef * entropy

                        if aux_preds is not None:
                            s_play_m = torch.from_numpy(flat_aux_play[mb]).to(device, non_blocking=True)
                            s_sc_m = torch.from_numpy(flat_aux_scm[mb]).to(device, non_blocking=True)
                            s_sc_t = torch.from_numpy(flat_aux_sc[mb]).to(device, non_blocking=True)
                            s_clr_t = torch.from_numpy(flat_aux_clr[mb]).to(device, non_blocking=True)
                            aux_loss = torch.zeros((), device=device, dtype=torch.float32)
                            if s_sc_m.any():
                                pred_sc = torch.sigmoid(aux_preds[s_sc_m, 0])
                                aux_loss = aux_loss + F.mse_loss(pred_sc, s_sc_t[s_sc_m])
                            if s_play_m.any():
                                aux_loss = aux_loss + 0.5 * F.binary_cross_entropy_with_logits(
                                    aux_preds[s_play_m, 1], s_clr_t[s_play_m]
                                )
                            loss = loss + args.aux_score_coef * aux_loss
                            aux_loss_val = float(aux_loss.item())

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    pg_losses.append(pg_loss.item())
                    vf_losses.append(vf_loss.item())
                    aux_losses.append(aux_loss_val)
                    entropies.append(entropy.item())
                    approx_kls.append(approx_kl)

            dt_opt = time.perf_counter() - t_opt
            sps = batch_size / (dt_roll + dt_opt)
            if not in_critic_warmup and update > args.critic_warmup_updates + 5:
                peak_sps = max(peak_sps, sps)

            if update == 1 or update % 10 == 0 or update == num_updates:
                mb_b = float(np.mean(recent_full_blinds)) if recent_full_blinds else 0.0
                mb_a = float(np.mean(recent_full_antes)) if recent_full_antes else 0.0
                mb_w = 100.0 * float(np.mean(recent_full_wins)) if recent_full_wins else 0.0
                mb_l = float(np.mean(recent_full_lens)) if recent_full_lens else 0.0
                late_w = 100.0 * float(np.mean(recent_late_wins)) if recent_late_wins else 0.0
                late_a = float(np.mean(recent_late_antes)) if recent_late_antes else 0.0
                free_pct = 100.0 * cnt_free / batch_size
                disc_pct = 100.0 * cnt_disc / max(1, cnt_play + cnt_disc)
                buy_pct = 100.0 * cnt_buy / batch_size
                reroll_pct = 100.0 * cnt_reroll / batch_size
                sb_pct = 100.0 * cnt_sb / batch_size
                mean_vf = float(np.mean(vf_losses))
                mean_aux = float(np.mean(aux_losses))
                mean_ent = float(np.mean(entropies))
                mean_kl = float(np.mean(approx_kls))
                elapsed = time.perf_counter() - t_start

                vram_gb = 0.0
                if device.type == "cuda":
                    vram_gb = torch.cuda.max_memory_allocated(device) / 1e9
                    torch.cuda.reset_peak_memory_stats(device)

                alerts: list[str] = []
                if not in_critic_warmup:
                    if free_pct > 6.0:
                        alerts.append(f"HIGH_FREE={free_pct:.1f}%")
                    if mean_kl > 0.030:
                        alerts.append(f"HIGH_KL={mean_kl:.4f}")
                    if peak_sps > 0 and sps < 0.55 * peak_sps:
                        alerts.append(f"SLOW_SPS={sps:.0f}<{0.55*peak_sps:.0f}")
                if vram_gb > 6.2:
                    alerts.append(f"HIGH_VRAM={vram_gb:.2f}GB")

                tag = " [WARMUP]" if in_critic_warmup else ""
                late_str = (
                    f" | late a={late_a:.1f} w={late_w:.1f}% pool={env.snap_pool_size()}(A{env.max_snap_ante()})"
                    if args.late_ante_workers > 0
                    else ""
                )
                if args.gym_workers > 0:
                    ga = float(np.mean(recent_gym_a_l10)) if recent_gym_a_l10 else 0.0
                    gb = float(np.mean(recent_gym_b_l10)) if recent_gym_b_l10 else 0.0
                    gc = float(np.mean(recent_gym_c_l10)) if recent_gym_c_l10 else 0.0
                    gb1 = 100.0 * float(np.mean(recent_gym_b1_surv)) if recent_gym_b1_surv else 0.0
                    gym_str = f" | gym A={ga:.2f} B={gb:.2f}" + (f" C={gc:.2f}" if recent_gym_c_l10 else "") + (f" b1={gb1:.0f}%" if recent_gym_b1_surv else "")
                else:
                    gym_str = ""
                sb_str = f" sb={sb_pct:.2f}%" if args.use_swap_buy else ""
                end_str = f" | peak A{alltime_max_ante} 10^{alltime_max_log10:.2f}" if args.endless else ""
                alert_str = f" [WATCHDOG: {', '.join(alerts)}]" if alerts else ""

                print(
                    f"upd {update:4d}/{num_updates}{tag} | step {global_step:9,d} | "
                    f"sps {sps:5,.0f} (r {dt_roll:.2f}s o {dt_opt:.2f}s) | "
                    f"full b={mb_b:.2f} a={mb_a:.2f} w={mb_w:.1f}% L={mb_l:.0f}{late_str}{gym_str}{end_str} | "
                    f"free={free_pct:.1f}% disc={disc_pct:.0f}% buy={buy_pct:.1f}% rer={reroll_pct:.1f}%{sb_str} | "
                    f"vf={mean_vf:.4f} aux={mean_aux:.3f} ent={mean_ent:.2f} kl={mean_kl:.4f} vram={vram_gb:.2f}G | t={elapsed/60:.1f}m{alert_str}",
                    flush=True,
                )
                writer.add_scalar("rollout/blinds_beaten", mb_b, global_step)
                writer.add_scalar("rollout/ante_reached", mb_a, global_step)
                writer.add_scalar("rollout/win_rate", mb_w / 100.0, global_step)
                writer.add_scalar("rollout/peak_log10_hand", alltime_max_log10, global_step)
                writer.add_scalar("rollout/peak_ante", alltime_max_ante, global_step)
                writer.add_scalar("behavior/swap_buy_pct", sb_pct, global_step)
                writer.add_scalar("behavior/free_move_pct", free_pct, global_step)
                writer.add_scalar("train/vf_loss", mean_vf, global_step)
                writer.add_scalar("train/aux_loss", mean_aux, global_step)
                writer.add_scalar("train/entropy", mean_ent, global_step)
                writer.add_scalar("train/approx_kl", mean_kl, global_step)
                writer.add_scalar("perf/sps", sps, global_step)

            if update % 30 == 0 and not in_critic_warmup:
                torch.save(
                    {
                        "step": global_step,
                        "model_config": asdict(mcfg),
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "args": vars(args),
                    },
                    run_dir / "latest_model.pt",
                )

            if global_step >= next_eval_step or update == num_updates:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                ev = evaluate_policy(
                    model,
                    val_seeds,
                    device,
                    deterministic=True,
                    batch_size=args.eval_batch_size,
                    max_steps=args.max_steps,
                    enrich_pv=enrich_pv,
                    end_on_win=end_on_win,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(
                    f"  [EVAL greedy {ev.num_episodes} seeds @ {global_step:,} ({'endless' if args.endless else 'base'})] "
                    f"blinds={ev.mean_blinds:.2f} +/- {ev.se_blinds:.2f} | "
                    f"ante={ev.mean_ante:.2f} (max {ev.max_ante}) | "
                    f"wins={ev.wins}/{ev.num_episodes} ({100*ev.win_rate:.1f}%) | "
                    f"best_hand=10^{ev.max_best_log10:.2f} (mean 10^{ev.mean_best_log10:.2f}) | "
                    f"sb={ev.swap_buys} len={ev.mean_length:.1f} ({ev.elapsed_sec:.1f}s)",
                    flush=True,
                )
                writer.add_scalar("eval/blinds_beaten", ev.mean_blinds, global_step)
                writer.add_scalar("eval/ante_reached", ev.mean_ante, global_step)
                writer.add_scalar("eval/max_ante", ev.max_ante, global_step)
                writer.add_scalar("eval/win_rate", ev.win_rate, global_step)
                writer.add_scalar("eval/max_best_log10", ev.max_best_log10, global_step)
                writer.add_scalar("eval/mean_best_log10", ev.mean_best_log10, global_step)

                rec = {"step": global_step, **asdict(ev)}
                eval_history.append(rec)
                (run_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2) + "\n")

                ckpt_obj = {
                    "step": global_step,
                    "model_config": asdict(mcfg),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "eval": rec,
                    "args": vars(args),
                }
                torch.save(ckpt_obj, run_dir / "latest_model.pt")
                if ev.mean_blinds > best_blinds:
                    best_blinds = ev.mean_blinds
                    torch.save(ckpt_obj, run_dir / "best_model.pt")
                    print(f"  [NEW BEST BLINDS] blinds={best_blinds:.2f} (wins={ev.wins}) -> best_model.pt", flush=True)
                wr_key = (ev.win_rate, ev.mean_blinds)
                if wr_key > best_wr_key:
                    best_wr_key = wr_key
                    torch.save(ckpt_obj, run_dir / "best_winrate.pt")
                    print(
                        f"  [NEW BEST WINRATE] wins={ev.wins}/{ev.num_episodes} ({100*ev.win_rate:.1f}%, blinds={ev.mean_blinds:.2f}) -> best_winrate.pt",
                        flush=True,
                    )
                end_key = (ev.max_ante, ev.max_best_log10, ev.mean_best_log10)
                if end_key > best_endless_key:
                    best_endless_key = end_key
                    torch.save(ckpt_obj, run_dir / "best_endless.pt")
                    print(
                        f"  [NEW BEST ENDLESS] max_ante={ev.max_ante}, best_hand=10^{ev.max_best_log10:.2f} -> best_endless.pt",
                        flush=True,
                    )

                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

    finally:
        env.close()
        writer.close()
        total_min = (time.perf_counter() - t_start) / 60.0
        print(
            f"[{args.run_name}] Done in {total_min:.2f} min. "
            f"Best blinds={best_blinds:.2f}, best winrate={100*best_wr_key[0]:.1f}%, "
            f"best endless=A{best_endless_key[0]} (10^{best_endless_key[1]:.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
