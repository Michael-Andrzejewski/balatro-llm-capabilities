"""Fixed-seed batched GPU evaluator for Balatro RL agents (v8 Ambition: supports SwapBuyJoker,
deck_feats, Endless Mode peak ante & log10(best_hand), and BENCHMRK seed evaluation)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN

from src.ambition_brain.action_pack import (
    DECK_FEAT_DIM,
    MAX_PACK_ACTIONS,
    SWAP_BUY_ATYPE,
    append_swap_buy_actions,
    compute_deck_feats,
    enrich_obs_row_from_game,
    pack_action_table_row,
    read_hand_played_counts,
    read_last_hand_log10,
    step_env_with_swap_buy,
)
from src.ambition_brain.model import BalatroEntityActionNet, ModelConfig

VAL_SEEDS = list(range(1_000_000, 1_000_200))  # 200 fixed in-loop validation seeds
PROMO_SEEDS = list(range(2_000_000, 2_000_500))  # 500 disjoint promotion validation seeds (Â±1.8% SE)
TEST_SEEDS = list(range(10_000_000, 10_001_000))  # 1000 Jackdaw benchmark held-out test seeds


@dataclass
class EvalSummary:
    num_episodes: int
    mean_ante: float
    max_ante: int
    mean_blinds: float
    se_blinds: float
    win_rate: float
    wins: int
    mean_reward: float
    mean_length: float
    truncated_rate: float
    refused_count: int
    elapsed_sec: float
    ante_hist: dict[str, int]
    mean_best_log10: float = 0.0
    max_best_log10: float = 0.0
    swap_buys: int = 0


def _pack_obs_dict(obs: dict[str, np.ndarray], out_row: np.ndarray) -> None:
    o = 0
    for k in ("global", "hand_card", "joker", "consumable", "shop_item", "pack_card", "entity_counts"):
        arr = obs[k].reshape(-1)
        n = arr.shape[0]
        out_row[o : o + n] = arr
        o += n


@torch.no_grad()
def evaluate_policy(
    model: BalatroEntityActionNet,
    seeds: list[int | str],
    device: torch.device,
    *,
    deterministic: bool = True,
    batch_size: int = 100,
    max_steps: int = 2500,
    use_bf16: bool = True,
    enrich_pv: bool = True,
    end_on_win: bool = True,
) -> EvalSummary:
    """Evaluate a pure-RL policy on an exact list of Red Deck White Stake seeds."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    t0 = time.perf_counter()
    use_rs = getattr(model.cfg, "use_round_state", False)
    use_sb = getattr(model.cfg, "use_swap_buy", False)
    use_ef = getattr(model.cfg, "use_endless_feats", False)

    all_antes: list[int] = []
    all_blinds: list[int] = []
    all_wins: list[bool] = []
    all_rewards: list[float] = []
    all_lengths: list[int] = []
    all_truncs: list[bool] = []
    all_best_l10: list[float] = []
    refused_count = 0
    total_swap_buys = 0

    for start in range(0, len(seeds), batch_size):
        chunk = seeds[start : start + batch_size]
        n = len(chunk)

        envs = [
            BalatroGymnasiumEnv(
                adapter_factory=DirectAdapter,
                reward_fn=ShapedReward(loss=0.0),
                max_steps=max_steps,
                end_on_win=end_on_win,
            )
            for _ in chunk
        ]
        obs_list = []
        for idx_c, (e, s) in enumerate(zip(envs, chunk)):
            if isinstance(s, str):
                e._n_actions = e._core.reset_into(
                    "b_red", 1, s, None, 12345 + idx_c, e._obs_buffer, e._mask_bytes
                )
                e._episode_max_ante = 1
                e._episode_blinds_beaten = 0
                obs_list.append({k: v.copy() for k, v in e._obs_views.items()})
            else:
                obs_list.append(e.reset(seed=s)[0])

        totals = [0.0] * n
        lengths = [0] * n
        best_l10 = [0.0] * n
        active = list(range(n))

        obs_buf = np.empty((n, OBS_LEN), dtype=np.float32)
        apack_buf = np.zeros((n, MAX_PACK_ACTIONS), dtype=np.int32)
        n_prim_buf = np.zeros((n,), dtype=np.int32)
        rplay_buf = np.zeros((n, 12), dtype=np.float32)
        rplay_state = np.zeros((n, 12), dtype=np.float32)
        deckf_buf = np.zeros((n, DECK_FEAT_DIM), dtype=np.float32)
        deckf_state = np.zeros((n, DECK_FEAT_DIM), dtype=np.float32)
        deckf_dirty = [True] * n
        round_start_counts = np.zeros((n, 12), dtype=np.int32)
        cached_ante = [-1] * n
        cached_boss = [0.0] * n
        results_chunk: dict[int, tuple[int, int, bool, float, int, bool, bool, float]] = {}

        while active:
            m = len(active)
            max_a = 1
            for row, i in enumerate(active):
                _pack_obs_dict(obs_list[i], obs_buf[row])
                np.nan_to_num(obs_buf[row], copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
                if enrich_pv:
                    cur_a = int(round(float(obs_buf[row, 10]) * 8.0))
                    if obs_buf[row, 2] > 0.5:
                        cached_ante[i] = -1
                        enrich_obs_row_from_game(
                            obs_buf[row], lambda e=envs[i]: e.game, cached_boss=cached_boss[i]
                        )
                    elif cur_a != cached_ante[i]:
                        cached_boss[i] = enrich_obs_row_from_game(
                            obs_buf[row], lambda e=envs[i]: e.game, cached_boss=None
                        )
                        cached_ante[i] = cur_a
                    else:
                        enrich_obs_row_from_game(
                            obs_buf[row], lambda e=envs[i]: e.game, cached_boss=cached_boss[i]
                        )
                if use_rs:
                    rplay_buf[row] = rplay_state[i]
                if use_ef:
                    if deckf_dirty[i]:
                        compute_deck_feats(envs[i].game, deckf_state[i])
                        deckf_dirty[i] = False
                    deckf_buf[row] = deckf_state[i]
                tbl = envs[i]._core.action_table()
                k_prim = pack_action_table_row(tbl, apack_buf[row])
                n_prim_buf[row] = k_prim
                if use_sb and obs_buf[row, 3] > 0.5:
                    k = append_swap_buy_actions(envs[i].game, obs_buf[row], apack_buf[row], k_prim)
                else:
                    k = k_prim
                if k > max_a:
                    max_a = k

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                rp_t = torch.from_numpy(rplay_buf[:m]).to(device, non_blocking=True) if use_rs else None
                df_t = torch.from_numpy(deckf_buf[:m]).to(device, non_blocking=True) if use_ef else None
                logits, _ = model(
                    torch.from_numpy(obs_buf[:m]).to(device, non_blocking=True),
                    torch.from_numpy(apack_buf[:m, :max_a]).to(device, non_blocking=True),
                    round_played=rp_t,
                    deck_feats=df_t,
                )
            if deterministic:
                chosen = logits.argmax(dim=-1).cpu().numpy()
            else:
                chosen = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()

            next_active: list[int] = []
            for row, i in enumerate(active):
                a_idx = int(chosen[row])
                pw = int(apack_buf[row, a_idx])
                atype = (pw >> 17) & 0x3F
                if atype == SWAP_BUY_ATYPE:
                    total_swap_buys += 1
                o, r, term, trunc, info = step_env_with_swap_buy(envs[i], a_idx, pw, int(n_prim_buf[row]))
                totals[i] += float(r)
                lengths[i] += 1
                if atype == 0:
                    hl10 = read_last_hand_log10(envs[i].game)
                    if hl10 > best_l10[i]:
                        best_l10[i] = hl10
                if term or trunc:
                    refused = bool(info.get("balatro/refused", False))
                    results_chunk[i] = (
                        0 if refused else int(info["balatro/ante_reached"]),
                        0 if refused else int(info["balatro/rounds_beaten"]),
                        False if refused else bool(info["balatro/won"]),
                        totals[i],
                        lengths[i],
                        bool(trunc),
                        refused,
                        best_l10[i],
                    )
                else:
                    if atype == 21:
                        cached_ante[i] = -1
                    if atype in (0, 8, 11, 14, 22, SWAP_BUY_ATYPE):
                        deckf_dirty[i] = True
                    if use_rs:
                        if atype == 2:
                            rplay_state[i].fill(0.0)
                            round_start_counts[i] = read_hand_played_counts(envs[i].game)
                        elif atype == 0 and o["global"][1] > 0.5:
                            cur_c = read_hand_played_counts(envs[i].game)
                            rplay_state[i] = (cur_c > round_start_counts[i]).astype(np.float32)
                        elif o["global"][1] < 0.5:
                            rplay_state[i].fill(0.0)
                    obs_list[i] = o
                    next_active.append(i)
            active = next_active

        for i in range(n):
            ante, blinds, won, rew, ln, trunc, ref, bl10 = results_chunk[i]
            all_antes.append(ante)
            all_blinds.append(blinds)
            all_wins.append(won)
            all_rewards.append(rew)
            all_lengths.append(ln)
            all_truncs.append(trunc)
            all_best_l10.append(bl10)
            if ref:
                refused_count += 1

    if device.type == "cuda":
        torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    hist: dict[str, int] = {}
    for a in sorted(set(all_antes)):
        hist[str(a)] = int(sum(1 for x in all_antes if x == a))

    return EvalSummary(
        num_episodes=len(seeds),
        mean_ante=float(np.mean(all_antes)),
        max_ante=int(np.max(all_antes)),
        mean_blinds=float(np.mean(all_blinds)),
        se_blinds=float(np.std(all_blinds) / np.sqrt(len(all_blinds))),
        win_rate=float(np.mean(all_wins)),
        wins=int(sum(all_wins)),
        mean_reward=float(np.mean(all_rewards)),
        mean_length=float(np.mean(all_lengths)),
        truncated_rate=float(np.mean(all_truncs)),
        refused_count=refused_count,
        elapsed_sec=dt,
        ante_hist=hist,
        mean_best_log10=float(np.mean(all_best_l10)),
        max_best_log10=float(np.max(all_best_l10)),
        swap_buys=total_swap_buys,
    )


def load_model_from_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> tuple[BalatroEntityActionNet, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = dict(ckpt["model_config"])
    mc.setdefault("use_pack_center_emb", False)
    mc.setdefault("use_boss_blind_emb", False)
    mc.setdefault("use_slot_pos_emb", False)
    mc.setdefault("use_joker_score_feats", False)
    mc.setdefault("use_center_meta", False)
    mc.setdefault("use_aux_score_head", False)
    mc.setdefault("use_round_state", False)
    mc.setdefault("use_swap_buy", False)
    mc.setdefault("use_endless_feats", False)
    mc.setdefault("use_shop_synergy_feats", False)
    mc.setdefault("use_drspectred_v9", False)
    mc.setdefault("use_stier_shop_prior", False)
    mc.setdefault("use_death_order_feats", False)
    mc.setdefault("use_death_pack_prior", False)
    mc.setdefault("deck_feat_dim", 10)
    mcfg = ModelConfig(**mc)
    model = BalatroEntityActionNet(mcfg).to(device)
    model.load_weights_flexible(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=str)
    p.add_argument("--split", choices=["val", "promo", "test", "benchmrk"], default="val")
    p.add_argument("--endless", action="store_true", help="Keep playing past Ante 8 into Endless")
    p.add_argument("--sampled", action="store_true")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(args.checkpoint, device)
    if args.split == "val":
        seeds: list[int | str] = VAL_SEEDS
    elif args.split == "promo":
        seeds = PROMO_SEEDS
    elif args.split == "test":
        seeds = TEST_SEEDS
    else:
        seeds = ["BENCHMRK"]
    enrich_pv = model.cfg.use_pack_center_emb or model.cfg.use_boss_blind_emb
    res = evaluate_policy(
        model,
        seeds,
        device,
        deterministic=not args.sampled,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        enrich_pv=enrich_pv,
        end_on_win=not args.endless,
    )
    print(
        f"[{args.split} | {'endless' if args.endless else 'base'} | {'sampled' if args.sampled else 'greedy'} | {res.num_episodes} eps | {res.elapsed_sec:.1f}s] "
        f"ante={res.mean_ante:.2f} (max {res.max_ante}), "
        f"blinds={res.mean_blinds:.2f} +/- {res.se_blinds:.2f}, "
        f"wins={res.wins}/{res.num_episodes} ({100*res.win_rate:.1f}%), "
        f"best_hand=10^{res.max_best_log10:.2f} (mean 10^{res.mean_best_log10:.2f}), "
        f"swap_buys={res.swap_buys}, len={res.mean_length:.1f}"
    )
    print("ante_hist:", res.ante_hist)
    if args.out:
        Path(args.out).write_text(json.dumps(asdict(res), indent=2) + "\n")


if __name__ == "__main__":
    main()
