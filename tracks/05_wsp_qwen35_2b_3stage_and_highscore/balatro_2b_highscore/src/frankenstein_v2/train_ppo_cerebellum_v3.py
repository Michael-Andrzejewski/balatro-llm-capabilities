"""Stage F3B: On-Policy PPO RL Fine-Tuning of `BalatroCerebellum-v3` (8.87M Transformer + CompiledPokerV3).

Starts directly from our verified `59,309` BENCH50 (`18%` A8 WR) / `306,662` val50 (`10.64M` max)
`BalatroCerebellum-v3` checkpoint, eliminating behavioral-cloning compounding error via true on-policy
PPO RL inside `jackdaw` (strictly `player_view(episode_key)` + `Legality.VANILLA`, strictly disjoint
`BHR70000..` seeds — ZERO `BHS*`, ZERO `BENCH*`, ZERO `BHT*`).

Dual Objective:
  - Push **Ante-8 Survival Win Rate** sharply upward (`18% -> 35-65%+`)
  - Push **Endless Best Hand** (`1e6 -> 1e9+`) via super-linear `>1e6` log10 peak reward!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.pv_featurizer import build_legal_mask, key_to_id
from src.frankenstein_v2.train_cerebellum_v3 import (
    BalatroCerebellumV3,
    evaluate_v3_standalone,
    featurize_pv_v3,
)
from src.frankenstein_v2.train_ppo_compiled import FastBalatroPPOEnv
from src.run_judge_50 import parse_seeds_input


def _v3_logits(model: BalatroCerebellumV3, pid: int, batch: dict[str, torch.Tensor], enc: dict[str, torch.Tensor]) -> torch.Tensor:
    if pid == 0:
        return model.forward_hand(batch, enc)
    if pid == 1:
        return model.forward_shop(enc)
    if pid == 2:
        return model.forward_pack(enc)
    return model.forward_blind(enc)


def train_ppo_cerebellum_v3(
    init_ckpt: Path,
    out_dir: Path,
    *,
    n_envs: int = 12,
    rollout_steps: int = 256,
    total_updates: int = 45,
    critic_warmup: int = 3,
    ppo_epochs: int = 3,
    minibatch_size: int = 96,
    gamma: float = 0.993,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.14,
    kl_coef: float = 0.025,
    ent_coef: float = 0.004,
    action_temp: float = 0.70,
    eval_every: int = 8,
    device: str = "cuda",
    seed: int = 2031,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.70, 0)
        torch.set_float32_matmul_precision("high")
    else:
        device = "cpu"

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "cerebellum_v3_ppo_best.pt"
    latest_ckpt = out_dir / "cerebellum_v3_ppo_latest.pt"

    raw = torch.load(init_ckpt, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    model = BalatroCerebellumV3(
        d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0
    ).to(device)
    model.load_state_dict(raw["state_dict"], strict=True)

    # Separate RL Value Critic on shared `ctx` (keeps `model.state_dict()` 100% compatible with evaluate_v3_standalone!)
    rl_critic = nn.Sequential(
        nn.Linear(cfg["d_ctx"], cfg["d_ctx"]),
        nn.LayerNorm(cfg["d_ctx"]),
        nn.SiLU(),
        nn.Linear(cfg["d_ctx"], cfg["d_ctx"] // 2),
        nn.SiLU(),
        nn.Linear(cfg["d_ctx"] // 2, 1),
    ).to(device)

    prior_model = copy.deepcopy(model).to(device)
    prior_model.eval()
    for p in prior_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PPO-CerebV3] params={n_params:,} | init={init_ckpt.name} | device={device} | {n_envs}x{rollout_steps}={n_envs*rollout_steps}/upd", flush=True)

    opt_critic = torch.optim.AdamW(rl_critic.parameters(), lr=6.0e-4, weight_decay=1e-4)
    opt_all = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": 4.5e-5, "weight_decay": 1e-4},
            {"params": list(rl_critic.parameters()), "lr": 4.5e-4, "weight_decay": 1e-4},
        ]
    )

    envs = [FastBalatroPPOEnv(i, seed_base=70000 + seed * 10, multi_stake=False) for i in range(n_envs)]
    states = [e._advance_auto() for e in envs]

    # Measure starting baseline composite score on dev20!
    best_eval_score = -1.0
    t0 = time.perf_counter()

    def _save_policy(path: Path, upd_idx: int, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "arch": "BalatroCerebellumV3",
            "config": cfg,
            "param_count": n_params,
            "ppo_update": upd_idx,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    for upd in range(1, total_updates + 1):
        model.eval()
        rl_critic.eval()
        buf_feats: list[list[dict[str, np.ndarray]]] = [[] for _ in range(n_envs)]
        buf_masks: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        buf_pids = np.zeros((n_envs, rollout_steps), dtype=np.int64)
        buf_acts = np.zeros((n_envs, rollout_steps), dtype=np.int64)
        buf_logp = np.zeros((n_envs, rollout_steps), dtype=np.float32)
        buf_vals = np.zeros((n_envs, rollout_steps), dtype=np.float32)
        buf_rews = np.zeros((n_envs, rollout_steps), dtype=np.float32)
        buf_dones = np.zeros((n_envs, rollout_steps), dtype=np.float32)
        ep_infos: list[dict[str, Any]] = []

        for t in range(rollout_steps):
            by_pid: dict[int, list[int]] = {}
            step_feats: list[dict[str, np.ndarray]] = [None] * n_envs  # type: ignore[list-item]
            step_masks: list[np.ndarray] = [None] * n_envs  # type: ignore[list-item]
            for ei in range(n_envs):
                pv, legal, pid = states[ei]
                if pid < 0 or not legal:
                    pv, legal, pid = envs[ei].reset()
                    states[ei] = (pv, legal, pid)
                f = featurize_pv_v3(pv)
                m = build_legal_mask(pid, pv, legal)
                if envs[ei].swap_streak >= 8:
                    if pid == 0:
                        m[2 * 637 + 16 :] = False
                    elif pid == 1:
                        m[36:42] = False
                if envs[ei].shop_streak >= 50 and pid == 1 and m[43]:
                    m[:] = False
                    m[43] = True
                if not bool(m.any()):
                    m = build_legal_mask(pid, pv, legal)
                step_feats[ei] = f
                step_masks[ei] = m
                by_pid.setdefault(pid, []).append(ei)

            chosen_aids = [0] * n_envs
            chosen_logp = [0.0] * n_envs
            chosen_vals = [0.0] * n_envs
            chosen_tprobs: list[np.ndarray | None] = [None] * n_envs

            with torch.no_grad():
                for pid, e_idxs in by_pid.items():
                    keys = [k for k in step_feats[e_idxs[0]].keys() if k != "phase_id"]
                    b = {k: torch.from_numpy(np.stack([step_feats[ei][k] for ei in e_idxs], axis=0)).to(device) for k in keys}
                    mt = torch.from_numpy(np.stack([step_masks[ei] for ei in e_idxs], axis=0)).to(device)
                    enc = model.encode_state(b)
                    vals = rl_critic(enc["ctx"]).squeeze(-1)
                    logits = (_v3_logits(model, pid, b, enc) / float(action_temp)).masked_fill(~mt, -1e9)
                    dist = torch.distributions.Categorical(logits=logits)
                    acts = dist.sample()
                    lps = dist.log_prob(acts)

                    for li, ei in enumerate(e_idxs):
                        aid = int(acts[li].item())
                        chosen_aids[ei] = aid
                        chosen_logp[ei] = float(lps[li].item())
                        chosen_vals[ei] = float(vals[li].item())
                        pv = states[ei][0]
                        item_kid = 0
                        if pid == 2 and aid < 5:
                            pc = list((pv.get("pack") or {}).get("cards") or [])
                            if aid < len(pc):
                                item_kid = key_to_id(pc[aid].get("key"))
                        elif (pid == 0 and 2 * 637 <= aid < 2 * 637 + 4) or (pid == 1 and 32 <= aid < 36) or (pid == 3 and 15 <= aid < 19):
                            cidx = (aid - 2 * 637) if pid == 0 else ((aid - 32) if pid == 1 else (aid - 15))
                            cc = list(pv.get("consumables") or [])
                            if cidx < len(cc):
                                item_kid = key_to_id(cc[cidx].get("key"))
                        if item_kid > 0:
                            single_enc = {k: v[li : li + 1] for k, v in enc.items()}
                            chosen_tprobs[ei] = torch.sigmoid(
                                model.forward_targets(single_enc, torch.tensor([item_kid], dtype=torch.long, device=device))[0]
                            ).cpu().numpy()

            for ei in range(n_envs):
                pv, legal, pid = states[ei]
                rew, done, nxt_pv, nxt_legal, nxt_pid, info = envs[ei].step_action(
                    pid, chosen_aids[ei], chosen_tprobs[ei], pv, legal,
                )
                buf_feats[ei].append(step_feats[ei])
                buf_masks[ei].append(step_masks[ei])
                buf_pids[ei, t] = pid
                buf_acts[ei, t] = chosen_aids[ei]
                buf_logp[ei, t] = chosen_logp[ei]
                buf_vals[ei, t] = chosen_vals[ei]
                buf_rews[ei, t] = rew
                buf_dones[ei, t] = 1.0 if done else 0.0
                states[ei] = (nxt_pv, nxt_legal, nxt_pid)
                if done and info:
                    ep_infos.append(info)

        # Bootstrap last values
        with torch.no_grad():
            f_last = [featurize_pv_v3(states[ei][0]) for ei in range(n_envs)]
            keys = [k for k in f_last[0].keys() if k != "phase_id"]
            b_last = {k: torch.from_numpy(np.stack([f[k] for f in f_last], axis=0)).to(device) for k in keys}
            last_vals = rl_critic(model.encode_state(b_last)["ctx"]).squeeze(-1).cpu().numpy()

        adv = np.zeros((n_envs, rollout_steps), dtype=np.float32)
        for ei in range(n_envs):
            gae = 0.0
            for t in reversed(range(rollout_steps)):
                nv = last_vals[ei] if t == rollout_steps - 1 else buf_vals[ei, t + 1]
                nd = 1.0 - buf_dones[ei, t]
                delta = buf_rews[ei, t] + gamma * nv * nd - buf_vals[ei, t]
                gae = delta + gamma * gae_lambda * nd * gae
                adv[ei, t] = gae
        rets = adv + buf_vals

        # Split-phase advantage normalization
        adv_norm = adv.copy()
        for pid in range(4):
            pm = buf_pids == pid
            if int(pm.sum()) >= 8:
                vp = adv_norm[pm]
                adv_norm[pm] = (vp - vp.mean()) / (vp.std() + 1e-6)

        by_phase_idx: dict[int, list[tuple[int, int]]] = {0: [], 1: [], 2: [], 3: []}
        for ei in range(n_envs):
            for t in range(rollout_steps):
                by_phase_idx[int(buf_pids[ei, t])].append((ei, t))

        is_warmup = (upd <= critic_warmup)
        model.train(not is_warmup)
        rl_critic.train()
        opt = opt_critic if is_warmup else opt_all
        pg_losses, vf_losses, kl_vals, ent_vals = [], [], [], []

        for _ in range(ppo_epochs):
            mb_schedule: list[tuple[int, list[tuple[int, int]]]] = []
            for pid, items in by_phase_idx.items():
                if len(items) < 8:
                    continue
                random.shuffle(items)
                for s in range(0, len(items), minibatch_size):
                    chunk = items[s : s + minibatch_size]
                    if len(chunk) >= 8:
                        mb_schedule.append((pid, chunk))
            random.shuffle(mb_schedule)

            for mb_i, (pid, chunk) in enumerate(mb_schedule):
                keys = [k for k in buf_feats[chunk[0][0]][chunk[0][1]].keys() if k != "phase_id"]
                b = {k: torch.from_numpy(np.stack([buf_feats[ei][t][k] for ei, t in chunk], axis=0)).to(device) for k in keys}
                mt = torch.from_numpy(np.stack([buf_masks[ei][t] for ei, t in chunk], axis=0)).to(device)
                a_t = torch.tensor([buf_acts[ei, t] for ei, t in chunk], dtype=torch.long, device=device)
                old_lp = torch.tensor([buf_logp[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)
                adv_t = torch.tensor([adv_norm[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)
                ret_t = torch.tensor([rets[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)

                if is_warmup:
                    with torch.no_grad():
                        enc = model.encode_state(b)
                    v_pred = rl_critic(enc["ctx"].detach()).squeeze(-1)
                    v_loss = F.huber_loss(v_pred, ret_t, delta=2.0)
                    loss = v_loss
                    pg_l = kl_v = ent_v = 0.0
                else:
                    enc = model.encode_state(b)
                    v_pred = rl_critic(enc["ctx"]).squeeze(-1)
                    v_loss = F.huber_loss(v_pred, ret_t, delta=2.0)

                    logits = (_v3_logits(model, pid, b, enc) / float(action_temp)).masked_fill(~mt, -1e9)
                    logp_all = F.log_softmax(logits, dim=-1)
                    probs = logp_all.exp()
                    new_lp = logp_all.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)
                    ent = -(probs * logp_all.clamp_min(-30.0)).sum(dim=-1).mean()

                    ratio = (new_lp - old_lp).clamp(-10.0, 10.0).exp()
                    pg_loss = -torch.min(ratio * adv_t, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t).mean()

                    with torch.no_grad():
                        ref_enc = prior_model.encode_state(b)
                        ref_logits = (_v3_logits(prior_model, pid, b, ref_enc) / float(action_temp)).masked_fill(~mt, -1e9)
                        ref_logp = F.log_softmax(ref_logits, dim=-1)
                    kl = (probs * (logp_all.clamp_min(-30.0) - ref_logp.clamp_min(-30.0))).sum(dim=-1).mean().clamp_min(0.0)

                    loss = pg_loss + 0.5 * v_loss + kl_coef * kl - ent_coef * ent
                    pg_l = float(pg_loss.item()); kl_v = float(kl.item()); ent_v = float(ent.item())

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(rl_critic.parameters()), 1.0)
                opt.step()
                pg_losses.append(pg_l); vf_losses.append(float(v_loss.item())); kl_vals.append(kl_v); ent_vals.append(ent_v)
                if (mb_i + 1) % 10 == 0:
                    time.sleep(0.01)

        y_var = float(np.var(rets))
        ev = 1.0 - float(np.var(rets - buf_vals)) / max(1e-6, y_var)
        n_ep = len(ep_infos)
        wr = sum(1 for x in ep_infos if x["won_a8"]) / max(1, n_ep)
        m_ante = sum(x["final_ante"] for x in ep_infos) / max(1, n_ep)
        m_lg = sum(x["best_log10"] for x in ep_infos) / max(1, n_ep)
        max_lg = max((x["best_log10"] for x in ep_infos), default=0.0)

        print(
            f"[PPO-V3 upd {upd:02d}/{total_updates}{' WARM' if is_warmup else ''}] eps={n_ep:2d} A8={100*wr:4.1f}% "
            f"mAnte={m_ante:.2f} geo={10**m_lg:,.0f} max=1e{max_lg:.2f} | "
            f"vf={np.mean(vf_losses):.3f} EV={ev:.2f} kl={np.mean(kl_vals):.4f} ent={np.mean(ent_vals):.3f} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        _save_policy(latest_ckpt, upd)

        if upd % eval_every == 0 or upd == total_updates:
            ev_res = evaluate_v3_standalone(
                latest_ckpt,
                seeds=list(SEED_SUITES["dev20"]["seeds"]),
                run_id=f"cereb_v3_ppo_upd{upd:02d}_dev20",
                deck="b_red",
                stake=1,
                device=device,
            )
            comp_sc = (
                4.5 * float(ev_res["ante8_win_rate"])
                + 0.35 * float(ev_res["mean_ante"])
                + 0.65 * math.log10(max(1.0, float(ev_res["geo_mean"])))
                + 0.45 * math.log10(max(1.0, float(Decimal(ev_res["arith_mean_str"]))))
            )
            print(
                f"  >>> [DEV20 EVAL upd={upd:02d}] A8={100*ev_res['ante8_win_rate']:.1f}% mAnte={ev_res['mean_ante']:.2f} "
                f"arith={ev_res['arith_mean_compact']} geo={ev_res['geo_mean']:,.1f} max={ev_res['max_hand_str']} "
                f"| score={comp_sc:.3f} (best={best_eval_score:.3f})",
                flush=True,
            )
            if comp_sc > best_eval_score:
                best_eval_score = comp_sc
                _save_policy(best_ckpt, upd, extra={"dev20_summary": ev_res})
                print(f"  >>> NEW BEST CEREB-V3-PPO CHECKPOINT SAVED -> {best_ckpt}", flush=True)

        time.sleep(0.25)

    print(f"[PPO-CerebV3] DONE! Best checkpoint -> {best_ckpt}", flush=True)
    return best_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_v3_8m.pt")
    ap.add_argument("--out-dir", type=str, default="checkpoints/frankenstein_v2/cerebellum_v3_ppo")
    ap.add_argument("--n-envs", type=int, default=12)
    ap.add_argument("--rollout-steps", type=int, default=256)
    ap.add_argument("--updates", type=int, default=45)
    ap.add_argument("--critic-warmup", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--run-final-eval", action="store_true")
    args = ap.parse_args()

    best = train_ppo_cerebellum_v3(
        PROJECT_ROOT / args.init_ckpt,
        PROJECT_ROOT / args.out_dir,
        n_envs=args.n_envs,
        rollout_steps=args.rollout_steps,
        total_updates=args.updates,
        critic_warmup=args.critic_warmup,
        eval_every=args.eval_every,
        device=args.device,
    )
    if args.run_final_eval and best.exists():
        for s in ("dev20", "val50", "black10", "gold10", "holdout50"):
            spec = SEED_SUITES[s]
            evaluate_v3_standalone(
                best, seeds=list(spec["seeds"]), run_id=f"cereb_v3_ppo_best_{s}",
                deck=str(spec["deck"]), stake=int(spec["stake"]), device=args.device,
            )
        seeds_b = parse_seeds_input(seeds_file="results/michael_cold_judge_50_seeds.txt")
        evaluate_v3_standalone(
            best, seeds=seeds_b, run_id="cereb_v3_ppo_best_bench50",
            deck="b_red", stake=1, device=args.device,
        )


if __name__ == "__main__":
    main()
