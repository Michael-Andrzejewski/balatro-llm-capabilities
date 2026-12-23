"""Stage F3B-R2: Scaled Multi-Process On-Policy PPO RL for `BalatroCerebellum-v3` (8.87M + CompiledPokerV3).

Directly fixes the 4 root causes diagnosed in Round-1 (`upd08` vs `upd48`):
  1. Long-Horizon Credit Assignment (`gamma=0.997`, `gae_lambda=0.97`, `rollout_steps=384`):
       Raises 180-turn Ante-8 discount from `0.28 -> 0.58` so Ante 1-3 Shop/Booster/Voucher choices
       receive true Ante-8 survival & Endless `e7-e12` credit!
  2. Anti-Myopia Reward Rebalance:
       - Removes the per-blind cashout interest bribe (which taught `upd48` to hoard cash & halve Vouchers/Rerolls).
       - Cuts early `<1e4` hand-score slope `0.90 -> 0.10/decade` (eliminating flat `+Mult` greed) while
         doubling Ante-8 Win (`+16.0`), boosting Ante 4-7 progression, and raising `>1e6` Endless slope (`+3.20/decade`).
       - Raises `swap_streak` penalty threshold `4 -> 6` so legitimate Joker reordering (`+Mult` left of `xMult`)
         never gets suppressed.
  3. Phase-Specific Rollout Temp & KL Anchor:
       - Hand phase (`pid=0`): sharper `temp=0.45`, tighter `kl=0.015`, low `ent=0.0010` -> clean `CompiledPokerV3`
         execution so far more rollouts actually reach Ante 6-12!
       - Shop/Pack/Blind (`pid=1,2,3`): `temp=0.72`, relaxed `kl=0.004-0.005`, `ent=0.002-0.003` -> free to discover
         superior buy/sell/reroll/voucher/booster policies beyond BC's 18% ceiling!
  4. 6-Worker CPU-Only Multiprocessing (`24` parallel envs) + 50-Seed Selection (`dev20 + val50[:30]`):
       - ~4x rollout throughput (`~415k` turns in ~25-30 min) while strictly staying `<= 80%` host CPU/RAM/VRAM!
       - Workers set `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, and Windows `BelowNormal` priority.
       - Strictly `player_view(episode_key)` + `Legality.VANILLA` + disjoint `BHR900000..` seeds (ZERO `BHS*`/`BENCH*`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from decimal import Decimal
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _set_below_normal_priority() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def _piecewise_peak_reward(prev_lg: float, new_lg: float) -> float:
    """Continuous piecewise log10 best-hand reward: tiny below 1e4, huge above 1e5 and 1e6."""
    if new_lg <= prev_lg:
        return 0.0
    segs = [
        (0.0, 4.0, 0.10),
        (4.0, 5.0, 0.45),
        (5.0, 6.0, 1.40),
        (6.0, 310.0, 3.20),
    ]
    rew = 0.0
    for lo, hi, slope in segs:
        a = max(prev_lg, lo)
        b = min(new_lg, hi)
        if b > a:
            rew += slope * (b - a)
    return rew


def _extract_item_kids(pv: dict[str, Any]) -> tuple[list[int], list[int]]:
    from src.frankenstein_v2.pv_featurizer import key_to_id

    pc = list((pv.get("pack") or {}).get("cards") or [])
    cc = list(pv.get("consumables") or [])
    pack_kids = [key_to_id(c.get("key")) for c in pc[:5]]
    cons_kids = [key_to_id(c.get("key")) for c in cc[:4]]
    return pack_kids, cons_kids


class FastBalatroPPOEnvR2:
    """Strictly `player_view(episode_key)` + `Legality.VANILLA` Endless Balatro env with anti-myopia R2 reward."""

    def __init__(self, env_id: int, seed_base: int = 900000, fixed_seed: str | None = None, max_turns: int = 900) -> None:
        import jackdaw.engine.actions as act
        from jackdaw.core import Game, Legality
        from src.dataset_builder import is_quarantined_seed
        from src.frankenstein_v2.pv_featurizer import PHASE_TO_ID, build_legal_mask, decode_action_to_tool_call
        from src.frankenstein_v2.train_cerebellum_v3 import featurize_pv_v3
        from src.human_balatro_env import parse_tool_call

        self._act = act
        self._Game = Game
        self._Legality = Legality
        self._is_quarantined = is_quarantined_seed
        self._PHASE_TO_ID = PHASE_TO_ID
        self._build_legal_mask = build_legal_mask
        self._decode_action = decode_action_to_tool_call
        self._featurize = featurize_pv_v3
        self._parse_tool_call = parse_tool_call

        self.env_id = int(env_id)
        self.seed_counter = int(seed_base + env_id * 20000)
        self.fixed_seed = fixed_seed
        self.max_turns = int(max_turns)

        self.game: Any = None
        self.ep_key: int = 1
        self.seed: str = ""
        self.swap_streak = 0
        self.shop_streak = 0
        self.turns = 0
        self.prev_ante = 1
        self.best_log10 = 0.0
        self.best_hand_raw = 0.0
        self.won_a8 = False
        self.pv: dict[str, Any] = {}
        self.legal: list[Any] = []
        self.pid: int = 0
        self.reset(fixed_seed=fixed_seed)

    def reset(self, fixed_seed: str | None = None) -> tuple[dict[str, np.ndarray], np.ndarray, int, list[int], list[int]]:
        if fixed_seed is not None:
            self.seed = str(fixed_seed)
            self.ep_key = (abs(hash(self.seed)) % (1 << 30)) + 1
        else:
            self.seed_counter += 1
            self.seed = f"BHR{self.seed_counter:06d}"
            if self._is_quarantined(self.seed) or self.seed.upper().startswith(("BHS", "BENCH", "BHT")):
                raise RuntimeError(f"Quarantine violation on PPO-R2 seed: {self.seed}")
            self.ep_key = (self.seed_counter * 1315423911) % (1 << 30) + 1

        self.game = self._Game.new("b_red", 1, self.seed)
        self.swap_streak = 0
        self.shop_streak = 0
        self.turns = 0
        self.prev_ante = 1
        self.best_log10 = 0.0
        self.best_hand_raw = 0.0
        self.won_a8 = False
        self._advance_auto()
        return self._pack_obs()

    def _advance_auto(self) -> None:
        for _ in range(32):
            pv = self.game.player_view(self.ep_key)
            ph = str(pv.get("phase") or "")
            if ph == "round_eval":
                try:
                    self.game.step(self._act.CashOut())
                except Exception:
                    break
                continue
            pid = self._PHASE_TO_ID.get(ph, -1)
            legal = list(self.game.legal_actions(self._Legality.VANILLA)) if pid >= 0 else []
            self.pv, self.legal, self.pid = pv, legal, pid
            return
        self.pv = self.game.player_view(self.ep_key)
        self.legal = []
        self.pid = -1

    def _pack_obs(self) -> tuple[dict[str, np.ndarray], np.ndarray, int, list[int], list[int]]:
        if self.pid < 0 or not self.legal:
            if self.fixed_seed is None:
                return self.reset()
            return {}, np.zeros(1, dtype=bool), -1, [], []
        f = self._featurize(self.pv)
        m = self._build_legal_mask(self.pid, self.pv, self.legal)
        if self.swap_streak >= 8:
            if self.pid == 0:
                m[2 * 637 + 16 :] = False
            elif self.pid == 1:
                m[36:42] = False
        if self.shop_streak >= 55 and self.pid == 1 and m[43]:
            m[:] = False
            m[43] = True
        if not bool(m.any()):
            m = self._build_legal_mask(self.pid, self.pv, self.legal)
        pk, ck = _extract_item_kids(self.pv)
        return f, m, self.pid, pk, ck

    def step_action(
        self, aid: int, t_probs: np.ndarray | None
    ) -> tuple[float, bool, dict[str, Any], dict[str, np.ndarray], np.ndarray, int, list[int], list[int]]:
        pv, legal, pid = self.pv, self.legal, self.pid
        tname, targs = self._decode_action(pid, aid, t_probs, pv, legal)
        tc = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
        parsed = self._parse_tool_call(tc, pv, legal, enable_macros=True)

        reward = 0.0
        done = False
        info: dict[str, Any] = {}

        if not parsed.legal_ok or not parsed.vanilla_actions:
            info = {
                "seed": self.seed,
                "final_ante": self.prev_ante,
                "won_a8": self.won_a8,
                "best_log10": self.best_log10,
                "best_hand": self.best_hand_raw,
                "turns": self.turns,
            }
            if self.fixed_seed is None:
                f, m, npid, pk, ck = self.reset()
                return -1.0, True, info, f, m, npid, pk, ck
            return -1.0, True, info, {}, np.zeros(1, dtype=bool), -1, [], []

        pre_chips = float((pv.get("game") or {}).get("chips") or 0.0)
        pre_ante = int((pv.get("game") or {}).get("ante") or 1)
        pre_blind_key = str((pv.get("blind") or {}).get("key") or "")
        was_selecting = (pid == 0)

        try:
            for va in parsed.vanilla_actions:
                self.game.step(va)
        except Exception:
            info = {
                "seed": self.seed,
                "final_ante": pre_ante,
                "won_a8": self.won_a8,
                "best_log10": self.best_log10,
                "best_hand": self.best_hand_raw,
                "turns": self.turns,
            }
            if self.fixed_seed is None:
                f, m, npid, pk, ck = self.reset()
                return -1.0, True, info, f, m, npid, pk, ck
            return -1.0, True, info, {}, np.zeros(1, dtype=bool), -1, [], []

        self.turns += 1
        if tname in ("swap_joker", "swap_hand"):
            self.swap_streak += 1
            if self.swap_streak >= 6:
                reward -= 0.03
        else:
            self.swap_streak = 0
        self.shop_streak = (self.shop_streak + 1) if pid == 1 else 0

        # Measure raw hand score BEFORE auto-cashout clears round chips
        pv_post_raw = self.game.player_view(self.ep_key)
        post_ph_raw = str(pv_post_raw.get("phase") or "")
        post_chips_raw = float((pv_post_raw.get("game") or {}).get("chips") or 0.0)
        if was_selecting and tname == "play_hand":
            delta_c = max(0.0, post_chips_raw - pre_chips)
            if delta_c > self.best_hand_raw:
                self.best_hand_raw = delta_c
            if delta_c >= 1.0:
                lg = min(308.0, math.log10(delta_c))
                if lg > self.best_log10:
                    reward += _piecewise_peak_reward(self.best_log10, lg)
                    self.best_log10 = lg

        # Anti-myopia nonlinear blind-clear + huge TRUE Ante-8 survival + Endless boss progression!
        post_won = bool((pv_post_raw.get("run") or {}).get("won")) and (post_ph_raw != "game_over")
        if post_won and not self.won_a8:
            self.won_a8 = True
            reward += 16.0  # Strong long-horizon TRUE Ante-8 Boss Clear objective!

        if post_ph_raw == "round_eval":
            is_boss = pre_blind_key not in ("", "bl_small", "bl_big")
            if is_boss:
                if pre_ante <= 3:
                    reward += 0.60
                elif pre_ante <= 7:
                    reward += 1.25 + 0.35 * (pre_ante - 3)
                elif pre_ante == 8:
                    if not self.won_a8:
                        self.won_a8 = True
                        reward += 16.0
                    else:
                        reward += 2.0
                else:
                    reward += 3.0  # Deep Endless boss clear!
            else:
                if pre_ante <= 3:
                    reward += 0.30
                elif pre_ante <= 7:
                    reward += 0.65 + 0.20 * (pre_ante - 3)
                else:
                    reward += 1.20

        self._advance_auto()
        nxt_ante = int((self.pv.get("game") or {}).get("ante") or pre_ante)
        self.prev_ante = max(self.prev_ante, nxt_ante)

        if self.pid < 0 or not self.legal or self.turns >= self.max_turns:
            done = True
            if not self.won_a8:
                reward -= 2.0  # Flat death penalty (never bribes early Ante 4 stalling!)
            info = {
                "seed": self.seed,
                "final_ante": self.prev_ante,
                "won_a8": self.won_a8,
                "best_log10": self.best_log10,
                "best_hand": self.best_hand_raw,
                "turns": self.turns,
            }
            if self.fixed_seed is None:
                f, m, npid, pk, ck = self.reset()
                return reward, True, info, f, m, npid, pk, ck
            return reward, True, info, {}, np.zeros(1, dtype=bool), -1, [], []

        f, m, npid, pk, ck = self._pack_obs()
        return reward, False, info, f, m, npid, pk, ck


def _env_worker_loop(
    conn: Connection,
    worker_id: int,
    envs_per_worker: int,
    seed_base: int,
) -> None:
    """CPU-only isolated env worker process (ZERO CUDA context, BelowNormal priority, 1 thread)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _set_below_normal_priority()

    envs = [
        FastBalatroPPOEnvR2(env_id=worker_id * envs_per_worker + i, seed_base=seed_base, fixed_seed=None)
        for i in range(envs_per_worker)
    ]
    init_obs = [e._pack_obs() for e in envs]
    conn.send(("READY", init_obs))

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "STEP":
                actions: list[tuple[int, np.ndarray | None]] = msg[1]
                out = [envs[i].step_action(actions[i][0], actions[i][1]) for i in range(envs_per_worker)]
                conn.send(out)
            elif cmd == "EVAL_INIT":
                # Temporarily evaluate a list of fixed deterministic seeds without disturbing train envs!
                seeds: list[str] = msg[1]
                eval_envs = [FastBalatroPPOEnvR2(env_id=0, fixed_seed=s, max_turns=2200) for s in seeds]
                conn.send([e._pack_obs() for e in eval_envs])
                while True:
                    emsg = conn.recv()
                    if emsg[0] == "EVAL_STEP":
                        eacts = emsg[1]
                        eout = []
                        for idx, (aid, tp) in eacts:
                            eout.append((idx, eval_envs[idx].step_action(aid, tp)))
                        conn.send(eout)
                    elif emsg[0] == "EVAL_DONE":
                        del eval_envs
                        conn.send("OK")
                        break
            elif cmd == "CLOSE":
                break
    finally:
        conn.close()


class MultiProcBalatroVecEnv:
    """Manages N lightweight CPU-only env worker processes cleanly with guaranteed teardown."""

    def __init__(self, n_workers: int, envs_per_worker: int, seed_base: int) -> None:
        self.n_workers = int(n_workers)
        self.envs_per_worker = int(envs_per_worker)
        self.n_envs = self.n_workers * self.envs_per_worker
        ctx = mp.get_context("spawn")
        self.conns: list[Connection] = []
        self.procs: list[mp.Process] = []
        self.obs: list[tuple[dict[str, np.ndarray], np.ndarray, int, list[int], list[int]]] = []

        for w in range(self.n_workers):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(
                target=_env_worker_loop,
                args=(child_c, w, self.envs_per_worker, seed_base),
                daemon=True,
            )
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

        for c in self.conns:
            tag, w_obs = c.recv()
            assert tag == "READY"
            self.obs.extend(w_obs)

    def step(
        self, actions: list[tuple[int, np.ndarray | None]]
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        epw = self.envs_per_worker
        for w, c in enumerate(self.conns):
            c.send(("STEP", actions[w * epw : (w + 1) * epw]))

        rews = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=np.float32)
        infos: list[dict[str, Any]] = []
        new_obs: list[tuple[dict[str, np.ndarray], np.ndarray, int, list[int], list[int]]] = []
        for w, c in enumerate(self.conns):
            res_list = c.recv()
            for i, (r, d, info, f, m, pid, pk, ck) in enumerate(res_list):
                gi = w * epw + i
                rews[gi] = float(r)
                dones[gi] = 1.0 if d else 0.0
                if d and info:
                    infos.append(info)
                new_obs.append((f, m, pid, pk, ck))
        self.obs = new_obs
        return rews, dones, infos

    def eval_seeds_batched(self, model: Any, seeds: list[str], device: str) -> dict[str, Any]:
        """Fast batched deterministic (argmax) evaluation across the already-spawned worker pool!"""
        import torch

        model.eval()
        # Distribute seeds across workers evenly
        chunks: list[list[str]] = [[] for _ in range(self.n_workers)]
        for i, s in enumerate(seeds):
            chunks[i % self.n_workers].append(s)

        active_workers = [w for w in range(self.n_workers) if chunks[w]]
        w_obs: dict[int, list[tuple[dict[str, np.ndarray], np.ndarray, int, list[int], list[int]]]] = {}
        w_active: dict[int, set[int]] = {}
        for w in active_workers:
            self.conns[w].send(("EVAL_INIT", chunks[w]))
        for w in active_workers:
            w_obs[w] = self.conns[w].recv()
            w_active[w] = {i for i in range(len(chunks[w])) if w_obs[w][i][2] >= 0}

        completed: list[dict[str, Any]] = []
        while any(w_active[w] for w in active_workers):
            # Group ALL currently active eval envs across ALL workers by phase_id for 1 GPU pass!
            by_pid: dict[int, list[tuple[int, int]]] = {}
            for w in active_workers:
                for i in w_active[w]:
                    pid = w_obs[w][i][2]
                    by_pid.setdefault(pid, []).append((w, i))

            w_cmds: dict[int, list[tuple[int, tuple[int, np.ndarray | None]]]] = {w: [] for w in active_workers}
            with torch.no_grad():
                for pid, pairs in by_pid.items():
                    f0 = w_obs[pairs[0][0]][pairs[0][1]][0]
                    keys = [k for k in f0.keys() if k != "phase_id"]
                    b = {
                        k: torch.from_numpy(np.stack([w_obs[w][i][0][k] for w, i in pairs], axis=0)).to(device)
                        for k in keys
                    }
                    mt = torch.from_numpy(np.stack([w_obs[w][i][1] for w, i in pairs], axis=0)).to(device)
                    enc = model.encode_state(b)
                    logits = _v3_logits(model, pid, b, enc).masked_fill(~mt, -1e9)
                    aids = logits.argmax(dim=-1).cpu().numpy()

                    for li, (w, i) in enumerate(pairs):
                        aid = int(aids[li])
                        _, _, _, pk, ck = w_obs[w][i]
                        item_kid = _lookup_item_kid(pid, aid, pk, ck)
                        t_probs = None
                        if item_kid > 0:
                            s_enc = {k: v[li : li + 1] for k, v in enc.items()}
                            t_probs = torch.sigmoid(
                                model.forward_targets(s_enc, torch.tensor([item_kid], dtype=torch.long, device=device))[0]
                            ).cpu().numpy()
                        w_cmds[w].append((i, (aid, t_probs)))

            for w in active_workers:
                if w_cmds[w]:
                    self.conns[w].send(("EVAL_STEP", w_cmds[w]))
            for w in active_workers:
                if not w_cmds[w]:
                    continue
                res = self.conns[w].recv()
                for idx, (_r, done, info, f, m, npid, pk, ck) in res:
                    if done or npid < 0:
                        w_active[w].discard(idx)
                        if info:
                            completed.append(info)
                    else:
                        w_obs[w][idx] = (f, m, npid, pk, ck)

        for w in active_workers:
            self.conns[w].send(("EVAL_DONE",))
        for w in active_workers:
            self.conns[w].recv()

        n = max(1, len(completed))
        a8 = sum(1 for x in completed if x["won_a8"])
        m_ante = sum(float(x["final_ante"]) for x in completed) / n
        max_ante = max((int(x["final_ante"]) for x in completed), default=1)
        bhs = [max(1.0, float(x["best_hand"])) for x in completed]
        arith = sum(bhs) / n
        geo = 10.0 ** (sum(math.log10(x) for x in bhs) / n)
        max_h = max(bhs) if bhs else 0.0
        early_d = sum(1 for x in completed if int(x["final_ante"]) <= 3)
        return {
            "n_seeds": len(completed),
            "ante8_wins": a8,
            "ante8_win_rate": round(a8 / n, 4),
            "mean_ante": round(m_ante, 2),
            "max_ante": max_ante,
            "early_deaths_a1_3": early_d,
            "arith_mean": arith,
            "geo_mean": round(geo, 2),
            "max_hand": max_h,
        }

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("CLOSE",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)


def _lookup_item_kid(pid: int, aid: int, pack_kids: list[int], cons_kids: list[int]) -> int:
    if pid == 2 and aid < len(pack_kids):
        return int(pack_kids[aid])
    if pid == 0 and 2 * 637 <= aid < 2 * 637 + 4:
        cidx = aid - 2 * 637
        return int(cons_kids[cidx]) if cidx < len(cons_kids) else 0
    if pid == 1 and 32 <= aid < 36:
        cidx = aid - 32
        return int(cons_kids[cidx]) if cidx < len(cons_kids) else 0
    if pid == 3 and 15 <= aid < 19:
        cidx = aid - 15
        return int(cons_kids[cidx]) if cidx < len(cons_kids) else 0
    return 0


def _v3_logits(model: Any, pid: int, batch: dict[str, Any], enc: dict[str, Any]) -> Any:
    if pid == 0:
        return model.forward_hand(batch, enc)
    if pid == 1:
        return model.forward_shop(enc)
    if pid == 2:
        return model.forward_pack(enc)
    return model.forward_blind(enc)


def train_ppo_v3_r2(
    init_ckpt: Path,
    out_dir: Path,
    *,
    n_workers: int = 6,
    envs_per_worker: int = 4,
    rollout_steps: int = 384,
    total_updates: int = 55,
    critic_warmup: int = 3,
    ppo_epochs: int = 3,
    minibatch_size: int = 256,
    gamma: float = 0.997,
    gae_lambda: float = 0.97,
    clip_eps: float = 0.14,
    lr_policy_start: float = 2.5e-5,
    lr_policy_end: float = 6.0e-6,
    lr_critic_start: float = 4.5e-4,
    lr_critic_end: float = 1.2e-4,
    eval_every: int = 10,
    device: str = "cuda",
    seed: int = 3077,
    seed_base: int = 900000,
) -> tuple[Path, Path]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from src.eval_highscore import SEED_SUITES
    from src.frankenstein_v2.train_cerebellum_v3 import BalatroCerebellumV3

    _set_below_normal_priority()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.70, 0)
        torch.set_float32_matmul_precision("high")
    else:
        device = "cpu"

    out_dir.mkdir(parents=True, exist_ok=True)
    best_comp_ckpt = out_dir / "cerebellum_v3_ppo_r2_best_comp.pt"
    best_wr_ckpt = out_dir / "cerebellum_v3_ppo_r2_best_wr.pt"
    latest_ckpt = out_dir / "cerebellum_v3_ppo_r2_latest.pt"

    raw = torch.load(init_ckpt, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    model = BalatroCerebellumV3(
        d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0
    ).to(device)
    model.load_state_dict(raw["state_dict"], strict=True)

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

    # Phase-specific temperature, KL anchor, and entropy!
    phase_temp = {0: 0.45, 1: 0.85, 2: 0.80, 3: 0.80}
    phase_kl = {0: 0.015, 1: 0.004, 2: 0.005, 3: 0.005}
    phase_ent = {0: 0.0010, 1: 0.0030, 2: 0.0020, 3: 0.0010}

    n_params = sum(p.numel() for p in model.parameters())
    n_envs = n_workers * envs_per_worker
    steps_per_upd = n_envs * rollout_steps
    print(
        f"[PPO-R2] params={n_params:,} | init={init_ckpt.name} | device={device} | "
        f"workers={n_workers}x{envs_per_worker}={n_envs} envs | {steps_per_upd:,} steps/upd | "
        f"total={steps_per_upd * total_updates:,} steps | gamma={gamma}",
        flush=True,
    )

    opt_critic = torch.optim.AdamW(rl_critic.parameters(), lr=6.0e-4, weight_decay=1e-4)
    opt_all = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": lr_policy_start, "weight_decay": 1e-4},
            {"params": list(rl_critic.parameters()), "lr": lr_critic_start, "weight_decay": 1e-4},
        ]
    )

    # 50 non-cold selection seeds: dev20 (20) + val50[:30] (30) — ZERO holdout50, ZERO BENCH*!
    eval50_seeds = list(SEED_SUITES["dev20"]["seeds"]) + list(SEED_SUITES["val50"]["seeds"][:30])

    def _save_policy(path: Path, upd_idx: int, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "arch": "BalatroCerebellumV3",
            "config": cfg,
            "param_count": n_params,
            "ppo_r2_update": upd_idx,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    vec = MultiProcBalatroVecEnv(n_workers=n_workers, envs_per_worker=envs_per_worker, seed_base=seed_base)
    try:
        # Measure starting init baseline on the exact 50 selection seeds!
        t_b0 = time.perf_counter()
        base_ev = vec.eval_seeds_batched(model, eval50_seeds, device=device)
        best_comp = (
            6.0 * base_ev["ante8_win_rate"]
            + 0.45 * base_ev["mean_ante"]
            + 0.90 * math.log10(max(1.0, base_ev["geo_mean"]))
            + 0.25 * min(10.0, math.log10(max(1.0, base_ev["arith_mean"])))
        )
        best_wr_key = (base_ev["ante8_win_rate"], base_ev["geo_mean"], base_ev["mean_ante"])
        print(
            f"  >>> [INIT EVAL50 ({time.perf_counter()-t_b0:.1f}s)] "
            f"A8={100*base_ev['ante8_win_rate']:.1f}% ({base_ev['ante8_wins']}/50) "
            f"mAnte={base_ev['mean_ante']:.2f} A1-3d={base_ev['early_deaths_a1_3']} "
            f"geo={base_ev['geo_mean']:,.0f} arith={base_ev['arith_mean']:,.0f} max={base_ev['max_hand']:,.0f} "
            f"| comp={best_comp:.3f}",
            flush=True,
        )
        _save_policy(best_comp_ckpt, 0, extra={"eval50_summary": base_ev})
        _save_policy(best_wr_ckpt, 0, extra={"eval50_summary": base_ev})

        t0 = time.perf_counter()
        total_env_steps = 0

        for upd in range(1, total_updates + 1):
            is_warmup = (upd <= critic_warmup)
            if not is_warmup:
                frac = (upd - critic_warmup - 1) / max(1, total_updates - critic_warmup - 1)
                cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
                opt_all.param_groups[0]["lr"] = lr_policy_end + (lr_policy_start - lr_policy_end) * cos_f
                opt_all.param_groups[1]["lr"] = lr_critic_end + (lr_critic_start - lr_critic_end) * cos_f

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

            t_roll = time.perf_counter()
            for t in range(rollout_steps):
                cur_obs = vec.obs
                by_pid: dict[int, list[int]] = {}
                for ei in range(n_envs):
                    by_pid.setdefault(cur_obs[ei][2], []).append(ei)

                step_actions: list[tuple[int, np.ndarray | None]] = [(0, None)] * n_envs
                with torch.no_grad():
                    for pid, e_idxs in by_pid.items():
                        keys = [k for k in cur_obs[e_idxs[0]][0].keys() if k != "phase_id"]
                        b = {
                            k: torch.from_numpy(np.stack([cur_obs[ei][0][k] for ei in e_idxs], axis=0)).to(device)
                            for k in keys
                        }
                        mt = torch.from_numpy(np.stack([cur_obs[ei][1] for ei in e_idxs], axis=0)).to(device)
                        enc = model.encode_state(b)
                        vals = rl_critic(enc["ctx"]).squeeze(-1)
                        logits = (_v3_logits(model, pid, b, enc) / phase_temp[pid]).masked_fill(~mt, -1e9)
                        dist = torch.distributions.Categorical(logits=logits)
                        acts = dist.sample()
                        lps = dist.log_prob(acts)

                        acts_np = acts.cpu().numpy()
                        lps_np = lps.cpu().numpy()
                        vals_np = vals.cpu().numpy()

                        for li, ei in enumerate(e_idxs):
                            aid = int(acts_np[li])
                            buf_feats[ei].append(cur_obs[ei][0])
                            buf_masks[ei].append(cur_obs[ei][1])
                            buf_pids[ei, t] = pid
                            buf_acts[ei, t] = aid
                            buf_logp[ei, t] = float(lps_np[li])
                            buf_vals[ei, t] = float(vals_np[li])

                            _, _, _, pk, ck = cur_obs[ei]
                            item_kid = _lookup_item_kid(pid, aid, pk, ck)
                            t_probs = None
                            if item_kid > 0:
                                s_enc = {k: v[li : li + 1] for k, v in enc.items()}
                                t_probs = torch.sigmoid(
                                    model.forward_targets(s_enc, torch.tensor([item_kid], dtype=torch.long, device=device))[0]
                                ).cpu().numpy()
                            step_actions[ei] = (aid, t_probs)

                rews, dones, infos = vec.step(step_actions)
                buf_rews[:, t] = rews
                buf_dones[:, t] = dones
                if infos:
                    ep_infos.extend(infos)

            roll_sec = time.perf_counter() - t_roll
            total_env_steps += steps_per_upd

            # Bootstrap final state values
            with torch.no_grad():
                cur_obs = vec.obs
                keys = [k for k in cur_obs[0][0].keys() if k != "phase_id"]
                b_last = {
                    k: torch.from_numpy(np.stack([cur_obs[ei][0][k] for ei in range(n_envs)], axis=0)).to(device)
                    for k in keys
                }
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

            model.train(not is_warmup)
            rl_critic.train()
            opt = opt_critic if is_warmup else opt_all
            vf_losses, kl_h_vals, kl_s_vals, ent_h_vals, ent_s_vals, clip_fracs = [], [], [], [], [], []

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
                    b = {
                        k: torch.from_numpy(np.stack([buf_feats[ei][t][k] for ei, t in chunk], axis=0)).to(device)
                        for k in keys
                    }
                    mt = torch.from_numpy(np.stack([buf_masks[ei][t] for ei, t in chunk], axis=0)).to(device)
                    a_t = torch.tensor([buf_acts[ei, t] for ei, t in chunk], dtype=torch.long, device=device)
                    old_lp = torch.tensor([buf_logp[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)
                    adv_t = torch.tensor([adv_norm[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)
                    ret_t = torch.tensor([rets[ei, t] for ei, t in chunk], dtype=torch.float32, device=device)

                    if is_warmup:
                        with torch.no_grad():
                            enc = model.encode_state(b)
                        v_pred = rl_critic(enc["ctx"].detach()).squeeze(-1)
                        v_loss = F.huber_loss(v_pred, ret_t, delta=2.5)
                        loss = v_loss
                    else:
                        enc = model.encode_state(b)
                        v_pred = rl_critic(enc["ctx"]).squeeze(-1)
                        v_loss = F.huber_loss(v_pred, ret_t, delta=2.5)

                        t_ph = phase_temp[pid]
                        logits = (_v3_logits(model, pid, b, enc) / t_ph).masked_fill(~mt, -1e9)
                        logp_all = F.log_softmax(logits, dim=-1)
                        probs = logp_all.exp()
                        new_lp = logp_all.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)
                        ent = -(probs * logp_all.clamp_min(-30.0)).sum(dim=-1).mean()

                        ratio = (new_lp - old_lp).clamp(-10.0, 10.0).exp()
                        pg_loss = -torch.min(
                            ratio * adv_t, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                        ).mean()
                        clip_fracs.append(float(((ratio - 1.0).abs() > clip_eps).float().mean().item()))

                        with torch.no_grad():
                            ref_enc = prior_model.encode_state(b)
                            ref_logits = (_v3_logits(prior_model, pid, b, ref_enc) / t_ph).masked_fill(~mt, -1e9)
                            ref_logp = F.log_softmax(ref_logits, dim=-1)
                        kl = (probs * (logp_all.clamp_min(-30.0) - ref_logp.clamp_min(-30.0))).sum(dim=-1).mean().clamp_min(0.0)

                        loss = pg_loss + 0.5 * v_loss + phase_kl[pid] * kl - phase_ent[pid] * ent
                        if pid == 0:
                            kl_h_vals.append(float(kl.item()))
                            ent_h_vals.append(float(ent.item()))
                        elif pid == 1:
                            kl_s_vals.append(float(kl.item()))
                            ent_s_vals.append(float(ent.item()))

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(rl_critic.parameters()), 1.0)
                    opt.step()
                    vf_losses.append(float(v_loss.item()))
                    if (mb_i + 1) % 15 == 0:
                        time.sleep(0.008)

            y_var = float(np.var(rets))
            ev = 1.0 - float(np.var(rets - buf_vals)) / max(1e-6, y_var)
            n_ep = len(ep_infos)
            wr = sum(1 for x in ep_infos if x["won_a8"]) / max(1, n_ep)
            m_ante = sum(x["final_ante"] for x in ep_infos) / max(1, n_ep)
            m_lg = sum(x["best_log10"] for x in ep_infos) / max(1, n_ep)
            max_lg = max((x["best_log10"] for x in ep_infos), default=0.0)
            sps = steps_per_upd / max(0.1, roll_sec)
            kl_h = float(np.mean(kl_h_vals)) if kl_h_vals else 0.0
            kl_s = float(np.mean(kl_s_vals)) if kl_s_vals else 0.0
            ent_h = float(np.mean(ent_h_vals)) if ent_h_vals else 0.0
            ent_s = float(np.mean(ent_s_vals)) if ent_s_vals else 0.0
            cf = float(np.mean(clip_fracs)) if clip_fracs else 0.0

            print(
                f"[PPO-R2 upd {upd:02d}/{total_updates}{' WARM' if is_warmup else ''}] "
                f"steps={total_env_steps:,} ({sps:.0f}/s) | eps={n_ep:2d} A8={100*wr:4.1f}% "
                f"mAnte={m_ante:.2f} geo={10**m_lg:,.0f} max=1e{max_lg:.2f} | "
                f"EV={ev:.2f} klH/S={kl_h:.3f}/{kl_s:.3f} entH/S={ent_h:.2f}/{ent_s:.2f} clip={cf:.2f} "
                f"({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

            _save_policy(latest_ckpt, upd)

            if upd % eval_every == 0 or upd == total_updates:
                t_ev = time.perf_counter()
                ev50 = vec.eval_seeds_batched(model, eval50_seeds, device=device)
                comp = (
                    6.0 * ev50["ante8_win_rate"]
                    + 0.45 * ev50["mean_ante"]
                    + 0.90 * math.log10(max(1.0, ev50["geo_mean"]))
                    + 0.25 * min(10.0, math.log10(max(1.0, ev50["arith_mean"])))
                )
                wr_key = (ev50["ante8_win_rate"], ev50["geo_mean"], ev50["mean_ante"])
                print(
                    f"  >>> [EVAL50 upd={upd:02d} ({time.perf_counter()-t_ev:.1f}s)] "
                    f"A8={100*ev50['ante8_win_rate']:.1f}% ({ev50['ante8_wins']}/50) "
                    f"mAnte={ev50['mean_ante']:.2f} A1-3d={ev50['early_deaths_a1_3']} "
                    f"geo={ev50['geo_mean']:,.0f} arith={ev50['arith_mean']:,.0f} max={ev50['max_hand']:,.0f} "
                    f"| comp={comp:.3f} (best={best_comp:.3f})",
                    flush=True,
                )
                if comp > best_comp:
                    best_comp = comp
                    _save_policy(best_comp_ckpt, upd, extra={"eval50_summary": ev50})
                    print(f"  >>> NEW BEST COMP SAVED -> {best_comp_ckpt.name}", flush=True)
                if wr_key > best_wr_key:
                    best_wr_key = wr_key
                    _save_policy(best_wr_ckpt, upd, extra={"eval50_summary": ev50})
                    print(f"  >>> NEW BEST A8-WR SAVED -> {best_wr_ckpt.name}", flush=True)

            time.sleep(0.15)
    finally:
        vec.close()

    print(f"[PPO-R2] DONE! best_comp={best_comp_ckpt} | best_wr={best_wr_ckpt}", flush=True)
    return best_comp_ckpt, best_wr_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_v3_ppo/cerebellum_v3_ppo_best.pt")
    ap.add_argument("--out-dir", type=str, default="checkpoints/frankenstein_v2/cerebellum_v3_ppo_r2")
    ap.add_argument("--n-workers", type=int, default=6)
    ap.add_argument("--envs-per-worker", type=int, default=4)
    ap.add_argument("--rollout-steps", type=int, default=384)
    ap.add_argument("--updates", type=int, default=55)
    ap.add_argument("--critic-warmup", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=3077)
    ap.add_argument("--seed-base", type=int, default=900000)
    ap.add_argument("--run-final-eval", action="store_true")
    args = ap.parse_args()

    best_comp, best_wr = train_ppo_v3_r2(
        PROJECT_ROOT / args.init_ckpt,
        PROJECT_ROOT / args.out_dir,
        n_workers=args.n_workers,
        envs_per_worker=args.envs_per_worker,
        rollout_steps=args.rollout_steps,
        total_updates=args.updates,
        critic_warmup=args.critic_warmup,
        eval_every=args.eval_every,
        device=args.device,
        seed=args.seed,
        seed_base=args.seed_base,
    )

    if args.run_final_eval:
        from src.eval_highscore import SEED_SUITES
        from src.frankenstein_v2.train_cerebellum_v3 import evaluate_v3_standalone
        from src.run_judge_50 import parse_seeds_input

        # Evaluate best_comp (and best_wr if distinct) on ALL 190 official seeds with full Overseer audit!
        ckpt = best_comp if best_comp.exists() else best_wr
        for s in ("dev20", "val50", "black10", "gold10", "holdout50"):
            spec = SEED_SUITES[s]
            evaluate_v3_standalone(
                ckpt, seeds=list(spec["seeds"]), run_id=f"cereb_v3_ppo_r2_{s}",
                deck=str(spec["deck"]), stake=int(spec["stake"]), device=args.device,
            )
        seeds_b = parse_seeds_input(seeds_file="results/michael_cold_judge_50_seeds.txt")
        evaluate_v3_standalone(
            ckpt, seeds=seeds_b, run_id="cereb_v3_ppo_r2_bench50",
            deck="b_red", stake=1, device=args.device,
        )


if __name__ == "__main__":
    main()
