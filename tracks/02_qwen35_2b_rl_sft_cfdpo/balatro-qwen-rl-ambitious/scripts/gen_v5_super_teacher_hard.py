"""Generate Clean Zero-swap_joker 'Super-Teacher' Hard-Seed Pack on Local CPU (disjoint seeds 100000..105000).

1) Screens seeds with deterministic ArenaPureRLAgent (32 parallel envs) to find genuinely HARD seeds
   where the ~53% WR deterministic teacher FAILS.
2) Solves those exact hard seeds with 16-slot stochastic pass@16 (early-stopping on win).
3) Renders high-signal v5 action-only turns (blind_select, shop, pack_opening, Boss/<=2-hand selecting_hand),
   stripping SwapJokersLeft/Right, applying exact-clear polish, and deduplicating identical states.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

BALATRO_BOT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
AMBITIOUS_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl-ambitious")
DEFAULT_MODEL = BALATRO_BOT_DIR / "runs" / "exp20_ambition_v111_consolidate_real_40M" / "best_winrate.pt"
sys.path.insert(0, str(BALATRO_BOT_DIR))

import numpy as np
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from src.arena_agent import ArenaPureRLAgent


def _load_mod(name: str, filepath: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(filepath))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_cnr = _load_mod("cpu_nemesis_mod", AMBITIOUS_DIR / "scripts" / "cpu_nemesis_rescue.py")
solve_single_seed = _cnr.solve_single_seed
_BQLStartShim = _cnr._BQLStartShim


def find_det_failed_seeds(agent_det: Any, seed_start: int, n_screen: int, batch: int = 32) -> list[int]:
    envs = []
    for _ in range(batch):
        e = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=600)
        e._starts = _BQLStartShim()
        envs.append(e)

    failed: list[int] = []
    next_s = seed_start
    end_s = seed_start + n_screen
    cur_s = [0] * batch
    active = [False] * batch
    obs_list: list[Any] = [None] * batch

    def _reset_i(i: int) -> None:
        nonlocal next_s
        qb = getattr(agent_det, "_queued_buy", None)
        if isinstance(qb, dict):
            qb.pop(id(envs[i]), None)
        if next_s >= end_s:
            active[i] = False
            return
        cur_s[i] = next_s
        next_s += 1
        ob, _ = envs[i].reset(seed=cur_s[i])
        obs_list[i] = ob
        active[i] = True

    for i in range(batch):
        _reset_i(i)

    wins = 0
    done = 0
    while any(active):
        live = [i for i in range(batch) if active[i]]
        ob_b = {k: np.stack([obs_list[i][k] for i in live], axis=0) for k in obs_list[live[0]].keys()}
        acts = agent_det.choose_factored([envs[i] for i in live], ob_b, np.zeros((len(live), 1), dtype=np.bool_))
        for i, fa in zip(live, acts):
            try:
                ob, _r, term, trunc, inf = envs[i].step_factored(fa)
            except Exception:
                failed.append(cur_s[i])
                done += 1
                _reset_i(i)
                continue
            obs_list[i] = ob
            if term or trunc:
                done += 1
                won = bool(inf.get("balatro/won", False) or int(inf.get("balatro/ante_reached", 1)) >= 9)
                if won:
                    wins += 1
                else:
                    failed.append(cur_s[i])
                _reset_i(i)

    print(f"[SuperTeacher] Screened {done} seeds (100000+): det_wins={wins} ({100*wins/max(1,done):.1f}%) | hard_det_fails={len(failed)}", flush=True)
    return failed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=AMBITIOUS_DIR / "data" / "v5_super_teacher_hard.jsonl.gz")
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--n-screen", type=int, default=180)
    p.add_argument("--target-turns", type=int, default=5000)
    p.add_argument("--n-slots", type=int, default=16)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()

    t0 = time.perf_counter()
    agent_det = ArenaPureRLAgent(str(args.model), device="cpu", deterministic=True)
    agent_sto = ArenaPureRLAgent(str(args.model), device="cpu", deterministic=False)

    hard_seeds = find_det_failed_seeds(agent_det, args.seed_start, args.n_screen, batch=32)
    all_turns: list[dict[str, Any]] = []
    solved = 0
    phase_counts: Counter[str] = Counter()

    for idx, s in enumerate(hard_seeds, 1):
        if len(all_turns) >= args.target_turns:
            break
        ts = time.perf_counter()
        turns = solve_single_seed(s, agent_det, agent_sto, n_slots=args.n_slots, max_rounds=1, max_steps=600)
        if turns:
            solved += 1
            all_turns.extend(turns)
            for t in turns:
                phase_counts[t["phase"]] += 1
            if solved % 5 == 0 or len(all_turns) >= args.target_turns:
                print(
                    f"[SuperTeacher] solved={solved}/{idx} | turns={len(all_turns)}/{args.target_turns} "
                    f"| last=BQL{s:06d} (+{len(turns)}, {time.perf_counter()-ts:.1f}s) | elapsed={time.perf_counter()-t0:.0f}s",
                    flush=True,
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for row in all_turns:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"[SuperTeacher] SAVED {len(all_turns)} clean hard-seed turns ({solved} hard wins) -> {args.out} "
        f"| phases={dict(phase_counts)} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
