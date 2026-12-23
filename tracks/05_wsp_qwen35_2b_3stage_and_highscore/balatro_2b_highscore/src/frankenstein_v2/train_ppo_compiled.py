"""Stage F3: Fast On-Policy PPO RL on `CompiledFullRulebotNet` (Dual Objective: Ante-8 Survival + Endless Best Hand).

Strictly human-equivalent (`game.player_view(episode_key)` + `Legality.VANILLA` ONLY — ZERO `bot_view`,
ZERO `preview_play`, ZERO hidden-state leaks) and strictly seed-quarantined (`BHR50000..` ONLY — ZERO
`BHS*`, ZERO `BENCH*`).

Key RL stabilization techniques (incorporating lessons from `Ambition-exp12` + Endless high-score scaling):
  1. Warm Critic Burn-in (`critic_warmup_updates=3`): fits `V(s)` first before moving policy weights so
     noisy initial returns never destabilize our compiled neural prior!
  2. Dual-Objective Reward:
       - Strong Blind-Clear & Ante-8 Win bonus (`+8.0` on Ante 8 clear, `-2.5*(1 - ante/10)` early death)
       - Incremental + Super-linear Endless `log10(best_hand)` peak bonus (`+0.90/decade` up to 1e6,
         `+2.60/decade` for EVERY order of magnitude above 1e6 -> `e7 -> e12 -> e308`!)
       - Clean cashout interest shaping (`+0.03 * min(5, dollars // 5)`) + anti-swap-loop guard.
  3. Split-Phase Advantage Normalization + Huber Critic Loss (`delta=2.0`) + Gentle KL-to-Prior Anchor
     (`kl_coef=0.012`) + Learnable Temperature (`action_temp`) + Differential LR (compiled rule weights
     `1.5e-4`, zero-init residual policy heads `3.5e-4`, critic `6.0e-4`).
  4. Periodic deterministic `dev20` checkpoint selection saving `compiled_rulebot_ppo_best.pt` strictly on
     verified `HumanBalatroEnv` eval!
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

import jackdaw.engine.actions as act
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from jackdaw.core import Game, Legality

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_builder import is_quarantined_seed
from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.compiled_full_rulebot import (
    CompiledFullRulebotNet,
    evaluate_compiled_rulebot,
    featurize_pv_compiled,
)
from src.frankenstein_v2.pv_featurizer import (
    MAX_CONS_SLOTS,
    PHASE_TO_ID,
    build_legal_mask,
    decode_action_to_tool_call,
)
from src.human_balatro_env import parse_tool_call
from src.run_judge_50 import parse_seeds_input


def _phase_logits(model: CompiledFullRulebotNet, pid: int, batch: dict[str, torch.Tensor], h_res: torch.Tensor) -> torch.Tensor:
    if pid == 0:
        return model.forward_hand(batch, h_res)
    if pid == 1:
        return model.forward_shop(batch, h_res)
    if pid == 2:
        return model.forward_pack(batch, h_res)
    return model.forward_blind(batch, h_res)


class FastBalatroPPOEnv:
    """Lightweight strictly `player_view`-only Endless Balatro env for high-throughput on-policy PPO rollouts."""

    def __init__(self, env_id: int, seed_base: int = 50000, multi_stake: bool = False) -> None:
        self.env_id = int(env_id)
        self.seed_counter = int(seed_base + env_id * 10000)
        self.multi_stake = bool(multi_stake)
        self.game: Any = None
        self.ep_key: int = 1
        self.seed: str = ""
        self.stake: int = 1
        self.swap_streak = 0
        self.shop_streak = 0
        self.turns = 0
        self.prev_round = 1
        self.prev_ante = 1
        self.prev_chips = 0.0
        self.best_log10 = 0.0
        self.won_a8 = False
        self.reset()

    def reset(self) -> tuple[dict[str, Any], list[Any], int]:
        self.seed_counter += 1
        self.seed = f"BHR{self.seed_counter:06d}"
        if is_quarantined_seed(self.seed) or self.seed.upper().startswith(("BHS", "BENCH", "BHT")):
            raise RuntimeError(f"Quarantine violation on PPO seed: {self.seed}")
        # 88% White Stake (core metric), 8% Black Stake, 4% Gold Stake (if multi_stake enabled)
        if self.multi_stake:
            r = self.seed_counter % 25
            self.stake = 1 if r < 22 else (4 if r < 24 else 8)
        else:
            self.stake = 1
        self.game = Game.new("b_red", self.stake, self.seed)
        self.ep_key = (self.seed_counter * 1315423911) % (1 << 30) + 1
        self.swap_streak = 0
        self.shop_streak = 0
        self.turns = 0
        self.prev_round = 1
        self.prev_ante = 1
        self.prev_chips = 0.0
        self.best_log10 = 0.0
        self.won_a8 = False
        return self._advance_auto()

    def _advance_auto(self) -> tuple[dict[str, Any], list[Any], int]:
        for _ in range(32):
            pv = self.game.player_view(self.ep_key)
            ph = str(pv.get("phase") or "")
            if ph == "round_eval":
                try:
                    self.game.step(act.CashOut())
                except Exception:
                    break
                continue
            pid = PHASE_TO_ID.get(ph, -1)
            legal = list(self.game.legal_actions(Legality.VANILLA)) if pid >= 0 else []
            return pv, legal, pid
        pv = self.game.player_view(self.ep_key)
        return pv, [], -1

    def step_action(
        self,
        pid: int,
        aid: int,
        t_probs: np.ndarray | None,
        pv: dict[str, Any],
        legal: list[Any],
    ) -> tuple[float, bool, dict[str, Any], list[Any], int, dict[str, Any]]:
        tname, targs = decode_action_to_tool_call(pid, aid, t_probs, pv, legal)
        tc = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
        parsed = parse_tool_call(tc, pv, legal, enable_macros=True)

        reward = 0.0
        done = False
        info: dict[str, Any] = {}

        if not parsed.legal_ok or not parsed.vanilla_actions:
            return -1.0, True, pv, [], -1, {"final_ante": self.prev_ante, "won_a8": self.won_a8, "best_log10": self.best_log10}

        pre_chips = float((pv.get("game") or {}).get("chips") or 0.0)
        pre_ante = int((pv.get("game") or {}).get("ante") or 1)
        pre_round = int((pv.get("game") or {}).get("round") or 1)
        pre_blind_key = str((pv.get("blind") or {}).get("key") or "")
        was_selecting = (pid == 0)

        try:
            for va in parsed.vanilla_actions:
                self.game.step(va)
        except Exception:
            return -1.0, True, pv, [], -1, {"final_ante": pre_ante, "won_a8": self.won_a8, "best_log10": self.best_log10}

        self.turns += 1
        if tname in ("swap_joker", "swap_hand"):
            self.swap_streak += 1
            if self.swap_streak >= 4:
                reward -= 0.04
        else:
            self.swap_streak = 0
        self.shop_streak = (self.shop_streak + 1) if pid == 1 else 0

        # Check immediate hand score delta BEFORE auto-cashout resets chips!
        pv_post_raw = self.game.player_view(self.ep_key)
        post_ph_raw = str(pv_post_raw.get("phase") or "")
        post_chips_raw = float((pv_post_raw.get("game") or {}).get("chips") or 0.0)
        if was_selecting and tname == "play_hand":
            delta_c = max(0.0, post_chips_raw - pre_chips)
            if delta_c >= 1.0:
                lg = min(308.0, math.log10(delta_c))
                if lg > self.best_log10:
                    # Strong incremental + super-linear Endless scaling reward above 1e6!
                    prev_lg = self.best_log10
                    low_gain = max(0.0, min(lg, 6.0) - min(prev_lg, 6.0))
                    high_gain = max(0.0, lg - max(6.0, prev_lg))
                    reward += 0.90 * low_gain + 2.60 * high_gain
                    self.best_log10 = lg

        # Reward clearing a blind (entering round_eval!)
        if post_ph_raw == "round_eval":
            is_boss = pre_blind_key not in ("", "bl_small", "bl_big")
            if is_boss:
                reward += 1.25 + 0.28 * min(12, pre_ante)
                if pre_ante == 8 and not self.won_a8:
                    self.won_a8 = True
                    reward += 8.5  # Huge Ante-8 win survival milestone!
            else:
                reward += 0.65 + 0.14 * min(12, pre_ante)
            # Mild interest shaping (encourages reaching $25 cap cleanly)
            dols = float((pv_post_raw.get("game") or {}).get("dollars") or 0.0)
            reward += 0.03 * min(5.0, max(0.0, math.floor(dols / 5.0)))

        nxt_pv, nxt_legal, nxt_pid = self._advance_auto()
        nxt_ante = int((nxt_pv.get("game") or {}).get("ante") or pre_ante)
        self.prev_ante = max(self.prev_ante, nxt_ante)

        if nxt_pid < 0 or not nxt_legal or self.turns >= 650:
            done = True
            if not self.won_a8:
                # Penalty for dying before Ante 8 (smoothly smaller the further you survive!)
                reward -= 2.4 * max(0.15, 1.0 - (self.prev_ante - 1) / 8.5)
            info = {
                "final_ante": self.prev_ante,
                "won_a8": self.won_a8,
                "best_log10": self.best_log10,
                "turns": self.turns,
            }
            nxt_pv, nxt_legal, nxt_pid = self.reset()

        return reward, done, nxt_pv, nxt_legal, nxt_pid, info


def train_ppo_compiled(
    out_dir: Path,
    *,
    init_ckpt: Path | None = None,
    n_envs: int = 12,
    rollout_steps: int = 256,
    total_updates: int = 40,
    critic_warmup: int = 3,
    ppo_epochs: int = 3,
    minibatch_size: int = 128,
    gamma: float = 0.992,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.14,
    kl_coef: float = 0.045,
    ent_coef: float = 0.001,
    action_temp: float = 0.35,
    eval_every: int = 5,
    device: str = "cuda",
    seed: int = 2029,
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
    best_ckpt = out_dir / "compiled_rulebot_ppo_best.pt"
    latest_ckpt = out_dir / "compiled_rulebot_ppo_latest.pt"

    model = CompiledFullRulebotNet(d_res=160, enable_residual=True).to(device)
    if init_ckpt is not None and init_ckpt.exists():
        raw = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(raw["state_dict"], strict=True)
    # Start residual scale tiny (0.05) during PPO so gradients flow cleanly into res_* heads from Update 4!
    with torch.no_grad():
        if float(model.res_scale.item()) == 0.0:
            model.res_scale.fill_(0.05)

    # Frozen reference copy of compiled prior for KL regularization
    prior_model = copy.deepcopy(model).to(device)
    prior_model.eval()
    for p in prior_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PPO-Compiled] params={n_params:,} | device={device} | n_envs={n_envs} x {rollout_steps} = {n_envs*rollout_steps} steps/upd", flush=True)

    # Separate parameter groups: gentle LR on compiled tables/thresholds, higher LR on residual policy & critic!
    critic_params = list(model.state_enc.parameters()) + list(model.value_head.parameters())
    critic_ids = {id(p) for p in critic_params}
    res_params = (
        list(model.res_hand_play.parameters())
        + list(model.res_hand_disc.parameters())
        + list(model.res_hand_aux.parameters())
        + list(model.res_shop.parameters())
        + list(model.res_pack.parameters())
        + list(model.res_blind.parameters())
        + [model.res_scale]
    )
    res_ids = {id(p) for p in res_params}
    compiled_params = [p for p in model.parameters() if p.requires_grad and id(p) not in critic_ids and id(p) not in res_ids]

    opt_critic = torch.optim.AdamW(critic_params, lr=6.0e-4, weight_decay=1e-4)
    opt_all = torch.optim.AdamW(
        [
            {"params": compiled_params, "lr": 1.4e-4, "weight_decay": 5e-5},
            {"params": res_params, "lr": 3.2e-4, "weight_decay": 1e-4},
            {"params": critic_params, "lr": 4.5e-4, "weight_decay": 1e-4},
        ]
    )

    envs = [FastBalatroPPOEnv(i, seed_base=50000 + seed * 10, multi_stake=False) for i in range(n_envs)]
    states = [e._advance_auto() for e in envs]  # list of (pv, legal, pid)

    best_eval_score = -1.0
    t0 = time.perf_counter()

    for upd in range(1, total_updates + 1):
        model.eval()
        # Rollout storage per env [n_envs][rollout_steps]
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
            # Group active envs by phase_id for fast batched forward passes!
            by_pid: dict[int, list[int]] = {}
            step_feats: list[dict[str, np.ndarray]] = [None] * n_envs  # type: ignore[list-item]
            step_masks: list[np.ndarray] = [None] * n_envs  # type: ignore[list-item]
            for ei in range(n_envs):
                pv, legal, pid = states[ei]
                if pid < 0 or not legal:
                    pv, legal, pid = envs[ei].reset()
                    states[ei] = (pv, legal, pid)
                f = featurize_pv_compiled(pv)
                m = build_legal_mask(pid, pv, legal)
                if envs[ei].swap_streak >= 6:
                    if pid == 0:
                        m[2 * 637 + 16 :] = False
                    elif pid == 1:
                        m[36:42] = False
                if envs[ei].shop_streak >= 45 and pid == 1 and m[43]:
                    m[:] = False
                    m[43] = True
                if not bool(m.any()):
                    m = build_legal_mask(pid, pv, legal)
                step_feats[ei] = f
                step_masks[ei] = m
                by_pid.setdefault(pid, []).append(ei)

            # Batched policy + value inference per phase
            chosen_aids = [0] * n_envs
            chosen_logp = [0.0] * n_envs
            chosen_vals = [0.0] * n_envs
            chosen_tprobs: list[np.ndarray | None] = [None] * n_envs

            with torch.no_grad():
                for pid, e_idxs in by_pid.items():
                    keys = [k for k in step_feats[e_idxs[0]].keys() if k != "phase_id"]
                    b = {k: torch.from_numpy(np.stack([step_feats[ei][k] for ei in e_idxs], axis=0)).to(device) for k in keys}
                    mt = torch.from_numpy(np.stack([step_masks[ei] for ei in e_idxs], axis=0)).to(device)
                    h_res = model.encode_residual(b)
                    vals = model.predict_value(h_res)
                    logits = _phase_logits(model, pid, b, h_res) / float(action_temp)
                    logits = logits.masked_fill(~mt, -1e9)
                    dist = torch.distributions.Categorical(logits=logits)
                    # Sample stochastically during rollout (slightly sharper on critic warmup)
                    acts = dist.sample()
                    lps = dist.log_prob(acts)

                    for li, ei in enumerate(e_idxs):
                        aid = int(acts[li].item())
                        chosen_aids[ei] = aid
                        chosen_logp[ei] = float(lps[li].item())
                        chosen_vals[ei] = float(vals[li].item())
                        tmode = 0
                        if pid == 2 and aid < 5:
                            tmode = int(step_feats[ei]["c_pack_tmode"][aid])
                        elif (pid == 0 and 2 * 637 <= aid < 2 * 637 + 4) or (pid == 1 and 32 <= aid < 36) or (pid == 3 and 15 <= aid < 19):
                            cidx = (aid - 2 * 637) if pid == 0 else ((aid - 32) if pid == 1 else (aid - 15))
                            if cidx < MAX_CONS_SLOTS:
                                tmode = int(step_feats[ei]["c_cons_tmode"][cidx])
                        if tmode > 0:
                            single_b = {k: v[li : li + 1] for k, v in b.items()}
                            chosen_tprobs[ei] = model.forward_targets_compiled(single_b, tmode)[0].cpu().numpy()

            # Step all environments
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

        # Bootstrap last values for GAE
        last_vals = np.zeros(n_envs, dtype=np.float32)
        with torch.no_grad():
            f_last = [featurize_pv_compiled(states[ei][0]) for ei in range(n_envs)]
            keys = [k for k in f_last[0].keys() if k != "phase_id"]
            b_last = {k: torch.from_numpy(np.stack([f[k] for f in f_last], axis=0)).to(device) for k in keys}
            last_vals = model.predict_value(model.encode_residual(b_last)).cpu().numpy()

        # Compute GAE advantages & returns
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

        # Split-phase advantage normalization (Ambition-exp12 `splitadv` trick!)
        adv_norm = adv.copy()
        for pid in range(4):
            pm = buf_pids == pid
            if int(pm.sum()) >= 8:
                vals_p = adv_norm[pm]
                adv_norm[pm] = (vals_p - vals_p.mean()) / (vals_p.std() + 1e-6)

        # Group transitions by phase for fast vectorized PPO updates
        by_phase_idx: dict[int, list[tuple[int, int]]] = {0: [], 1: [], 2: [], 3: []}
        for ei in range(n_envs):
            for t in range(rollout_steps):
                by_phase_idx[int(buf_pids[ei, t])].append((ei, t))

        # PPO optimization
        model.train()
        is_warmup = (upd <= critic_warmup)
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

            for pid, chunk in mb_schedule:
                keys = [k for k in buf_feats[chunk[0][0]][chunk[0][1]].keys() if k != "phase_id"]
                b = {k: torch.from_numpy(np.stack([buf_feats[ei][t][k] for ei, t in chunk], axis=0)).to(device) for k in keys}
                mt = torch.from_numpy(np.stack([buf_masks[ei][t] for ei, t in chunk], axis=0)).to(device)
                a_t = torch.tensor([buf_acts[ei, t] for ei, t in chunk], dtype=torch.long, device=device)
                old_lp = torch.tensor([buf_logp[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)
                adv_t = torch.tensor([adv_norm[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)
                ret_t = torch.tensor([rets[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)

                h_res = model.encode_residual(b)
                v_pred = model.predict_value(h_res)
                v_loss = F.huber_loss(v_pred, ret_t, delta=2.0)

                if is_warmup:
                    loss = v_loss
                    pg_l = 0.0; kl_v = 0.0; ent_v = 0.0
                else:
                    logits = (_phase_logits(model, pid, b, h_res) / float(action_temp)).masked_fill(~mt, -1e9)
                    logp_all = F.log_softmax(logits, dim=-1)
                    probs = logp_all.exp()
                    new_lp = logp_all.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)
                    ent = -(probs * logp_all.clamp_min(-30.0)).sum(dim=-1).mean()

                    ratio = (new_lp - old_lp).clamp(-10.0, 10.0).exp()
                    s1 = ratio * adv_t
                    s2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                    pg_loss = -torch.min(s1, s2).mean()

                    with torch.no_grad():
                        h_ref = prior_model.encode_residual(b)
                        ref_logits = (_phase_logits(prior_model, pid, b, h_ref) / float(action_temp)).masked_fill(~mt, -1e9)
                        ref_logp = F.log_softmax(ref_logits, dim=-1)
                    kl = (probs * (logp_all.clamp_min(-30.0) - ref_logp.clamp_min(-30.0))).sum(dim=-1).mean().clamp_min(0.0)

                    loss = pg_loss + 0.5 * v_loss + kl_coef * kl - ent_coef * ent
                    pg_l = float(pg_loss.item()); kl_v = float(kl.item()); ent_v = float(ent.item())

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
                opt.step()
                with torch.no_grad():
                    model.p_play_score.clamp_(min=2.5, max=10.0)
                    model.res_scale.clamp_(min=-0.5, max=0.5)
                pg_losses.append(pg_l); vf_losses.append(float(v_loss.item())); kl_vals.append(kl_v); ent_vals.append(ent_v)

        # Explained variance & episode telemetry
        y_var = float(np.var(rets))
        ev = 1.0 - float(np.var(rets - buf_vals)) / max(1e-6, y_var)
        n_ep = len(ep_infos)
        wr = sum(1 for x in ep_infos if x["won_a8"]) / max(1, n_ep)
        m_ante = sum(x["final_ante"] for x in ep_infos) / max(1, n_ep)
        m_lg = sum(x["best_log10"] for x in ep_infos) / max(1, n_ep)
        max_lg = max((x["best_log10"] for x in ep_infos), default=0.0)

        print(
            f"[PPO upd {upd:02d}/{total_updates}{' WARM' if is_warmup else ''}] eps={n_ep:2d} A8={100*wr:4.1f}% "
            f"mAnte={m_ante:.2f} geo={10**m_lg:,.0f} max=1e{max_lg:.2f} | "
            f"vf={np.mean(vf_losses):.3f} EV={ev:.2f} kl={np.mean(kl_vals):.4f} ent={np.mean(ent_vals):.3f} "
            f"res_sc={float(model.res_scale.item()):.3f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        # Save latest checkpoint
        torch.save(
            {
                "arch": "CompiledFullRulebotNet",
                "update": upd,
                "param_count": n_params,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            },
            latest_ckpt,
        )

        # Periodic deterministic dev20 eval!
        if upd % eval_every == 0 or upd == total_updates:
            ev_res = evaluate_compiled_rulebot(
                latest_ckpt,
                seeds=list(SEED_SUITES["dev20"]["seeds"]),
                run_id=f"compiled_ppo_upd{upd:02d}_dev20",
                deck="b_red",
                stake=1,
                device="cpu",
            )
            # Composite score: rewards BOTH Ante-8 WR and geometric + log10 arithmetic mean!
            comp_sc = (
                4.0 * float(ev_res["ante8_win_rate"])
                + 0.35 * float(ev_res["mean_ante"])
                + 0.60 * math.log10(max(1.0, float(ev_res["geo_mean"])))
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
                torch.save(
                    {
                        "arch": "CompiledFullRulebotNet",
                        "update": upd,
                        "param_count": n_params,
                        "dev20_summary": ev_res,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    },
                    best_ckpt,
                )
                print(f"  >>> NEW BEST PPO CHECKPOINT SAVED -> {best_ckpt}", flush=True)

        # Tiny host breather between updates
        time.sleep(0.25)

    print(f"[PPO-Compiled] DONE! Best checkpoint -> {best_ckpt}", flush=True)
    return best_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="checkpoints/frankenstein_v2/compiled_ppo")
    ap.add_argument("--init-ckpt", type=str, default=None)
    ap.add_argument("--n-envs", type=int, default=12)
    ap.add_argument("--rollout-steps", type=int, default=256)
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--critic-warmup", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--run-final-eval", action="store_true")
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / args.out_dir
    init_p = PROJECT_ROOT / args.init_ckpt if args.init_ckpt else None
    best = train_ppo_compiled(
        out_dir,
        init_ckpt=init_p,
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
            evaluate_compiled_rulebot(
                best, seeds=list(spec["seeds"]), run_id=f"compiled_ppo_best_{s}",
                deck=str(spec["deck"]), stake=int(spec["stake"]), device="cpu",
            )
        seeds_b = parse_seeds_input(seeds_file="results/michael_cold_judge_50_seeds.txt")
        evaluate_compiled_rulebot(
            best, seeds=seeds_b, run_id="compiled_ppo_best_bench50",
            deck="b_red", stake=1, device="cpu",
        )


if __name__ == "__main__":
    main()
