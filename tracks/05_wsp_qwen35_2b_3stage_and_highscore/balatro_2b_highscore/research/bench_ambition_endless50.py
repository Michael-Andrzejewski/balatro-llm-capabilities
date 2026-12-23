"""CPU-only 50-seed Endless Red Deck White Stake benchmark (seeds 50000..50049)
comparing Ambition checkpoints: exp09, exp12, exp13, exp18, exp19, exp20.

Strictly read-only on balatro-bot; writes JSON output only under research/.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

BALATRO_BOT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
OUT_JSON = Path(
    r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments"
    r"\balatro_2b_highscore\research\bench_ambition_endless50_results.json"
)
sys.path.insert(0, str(BALATRO_BOT_DIR))

import numpy as np
import torch

torch.set_num_threads(8)

from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN
from src.action_pack import (
    DECK_FEAT_DIM,
    MAX_PACK_ACTIONS,
    append_swap_buy_actions,
    compute_deck_feats,
    enrich_obs_row_from_game,
    pack_action_table_row,
    read_hand_played_counts,
    step_env_with_swap_buy,
)
from src.evaluate import _pack_obs_dict, load_model_from_checkpoint

SEEDS = list(range(50000, 50050))

CHECKPOINTS: list[tuple[str, str]] = [
    ("exp09_baronmime", r"runs\exp09_ambition_v81_baronmime_40M\best_winrate.pt"),
    ("exp12_v84_champ", r"runs\exp12_ambition_v84_huber_splitadv_40M\best_winrate.pt"),
    ("exp13_drspectred", r"runs\exp13_ambition_v9_drspectred_40M\best_endless.pt"),
    ("exp18_v102_consolidate", r"runs\exp18_ambition_v102_consolidate_real_40M\best_winrate.pt"),
    ("exp19_v11_explabs_best_endless", r"runs\exp19_ambition_v11_exponential_labs_40M\best_endless.pt"),
    ("exp20_v111_consolidate_real", r"runs\exp20_ambition_v111_consolidate_real_40M\best_winrate.pt"),
]


def read_exact_last_score(game: Any) -> float:
    ls = getattr(game, "last_score", None)
    if ls is None:
        return 0.0
    val = float(getattr(ls, "total", 0.0))
    if math.isnan(val) or math.isinf(val) or val >= 1e308:
        return 1e308
    return max(0.0, val)


def eval_checkpoint_cpu(label: str, rel_ckpt: str, seeds: list[int], batch_size: int = 25) -> dict[str, Any]:
    ckpt_path = BALATRO_BOT_DIR / rel_ckpt
    device = torch.device("cpu")
    model, ckpt_meta = load_model_from_checkpoint(ckpt_path, device)
    model.eval()

    use_rs = getattr(model.cfg, "use_round_state", False)
    use_sb = getattr(model.cfg, "use_swap_buy", False)
    use_ef = getattr(model.cfg, "use_endless_feats", False)

    t0 = time.perf_counter()
    per_seed: list[dict[str, Any]] = []

    for start in range(0, len(seeds), batch_size):
        chunk = seeds[start : start + batch_size]
        n = len(chunk)
        envs = [
            BalatroGymnasiumEnv(
                adapter_factory=DirectAdapter,
                reward_fn=ShapedReward(loss=0.0),
                max_steps=4000,
                end_on_win=False,
            )
            for _ in chunk
        ]
        obs_list = [e.reset(seed=s)[0] for e, s in zip(envs, chunk)]
        obs_buf = np.zeros((n, OBS_LEN), dtype=np.float32)
        apack_buf = np.zeros((n, MAX_PACK_ACTIONS), dtype=np.int32)
        rplay_buf = np.zeros((n, 12), dtype=np.float32)
        deckf_buf = np.zeros((n, DECK_FEAT_DIM), dtype=np.float32)
        rs_counts = [np.zeros((12,), dtype=np.int32) for _ in range(n)]
        cached_ante = [-1] * n
        cached_boss = [0.0] * n
        best_score = [0.0] * n
        best_jokers: list[list[str]] = [[] for _ in range(n)]
        done_flags = [False] * n
        final_ante = [1] * n
        final_blinds = [0] * n
        final_won = [False] * n
        final_jokers: list[list[str]] = [[] for _ in range(n)]
        k_prims = [1] * n

        while not all(done_flags):
            active = [i for i in range(n) if not done_flags[i]]
            valid_active: list[int] = []
            max_k = 1
            for i in active:
                j = len(valid_active)
                _pack_obs_dict(obs_list[i], obs_buf[j])
                np.nan_to_num(obs_buf[j], copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
                ca = int(round(float(obs_buf[j, 10]) * 8.0))
                if obs_buf[j, 2] > 0.5:
                    cached_ante[i] = -1
                    enrich_obs_row_from_game(obs_buf[j], lambda e=envs[i]: e.game, cached_boss=cached_boss[i])
                elif ca != cached_ante[i]:
                    cached_boss[i] = enrich_obs_row_from_game(obs_buf[j], lambda e=envs[i]: e.game, cached_boss=None)
                    cached_ante[i] = ca
                else:
                    enrich_obs_row_from_game(obs_buf[j], lambda e=envs[i]: e.game, cached_boss=cached_boss[i])
                if use_ef:
                    compute_deck_feats(envs[i].game, deckf_buf[j])
                apack_buf[j].fill(0)
                kp = pack_action_table_row(envs[i]._core.action_table(), apack_buf[j])
                k_prims[i] = kp
                if kp <= 0:
                    done_flags[i] = True
                    final_ante[i] = int(envs[i].game.ante)
                    final_blinds[i] = int(getattr(envs[i], "_episode_blinds_beaten", 0))
                    final_won[i] = bool(envs[i].game.won)
                    final_jokers[i] = [jk.key for jk in envs[i].game.jokers]
                    continue
                kt = (
                    append_swap_buy_actions(envs[i].game, obs_buf[j], apack_buf[j], kp)
                    if (use_sb and obs_buf[j, 3] > 0.5)
                    else kp
                )
                valid_active.append(i)
                if kt > max_k:
                    max_k = kt
            if not valid_active:
                break
            m = len(valid_active)

            with torch.no_grad():
                ot = torch.from_numpy(obs_buf[:m])
                at = torch.from_numpy(apack_buf[:m, :max_k])
                rp = torch.from_numpy(rplay_buf[valid_active]) if use_rs else None
                df = torch.from_numpy(deckf_buf[:m]) if use_ef else None
                logits, _ = model(ot, at, round_played=rp, deck_feats=df)
                acts = logits.argmax(dim=-1).numpy()

            for j, i in enumerate(valid_active):
                a_idx = int(acts[j])
                pw = int(apack_buf[j, a_idx])
                atype = (pw >> 17) & 0x3F
                obs_n, _, term, trunc, info = step_env_with_swap_buy(envs[i], a_idx, pw, k_prims[i])
                if atype == 0:
                    sc = read_exact_last_score(envs[i].game)
                    if sc > best_score[i]:
                        best_score[i] = sc
                        best_jokers[i] = [jk.key for jk in envs[i].game.jokers]
                    cur_c = read_hand_played_counts(envs[i].game)
                    rplay_buf[i] = (cur_c > rs_counts[i]).astype(np.float32)
                elif atype == 2:
                    rplay_buf[i].fill(0.0)
                    rs_counts[i] = read_hand_played_counts(envs[i].game)
                elif atype == 21:
                    cached_ante[i] = -1
                if term or trunc:
                    done_flags[i] = True
                    final_ante[i] = int(info.get("balatro/ante_reached", envs[i].game.ante))
                    final_blinds[i] = int(info.get("balatro/rounds_beaten", 0))
                    final_won[i] = bool(info.get("balatro/won", False))
                    final_jokers[i] = [jk.key for jk in envs[i].game.jokers]
                else:
                    obs_list[i] = obs_n

        for idx, s in enumerate(chunk):
            per_seed.append(
                {
                    "seed": s,
                    "ante": final_ante[idx],
                    "blinds": final_blinds[idx],
                    "won": final_won[idx],
                    "best_hand": best_score[idx],
                    "best_log10": math.log10(best_score[idx]) if best_score[idx] > 1.0 else 0.0,
                    "best_hand_jokers": best_jokers[idx],
                    "final_jokers": final_jokers[idx],
                }
            )
        for e in envs:
            e.close()

    elapsed = time.perf_counter() - t0
    scores = np.array([r["best_hand"] for r in per_seed], dtype=np.float64)
    l10s = np.array([r["best_log10"] for r in per_seed], dtype=np.float64)
    antes = np.array([r["ante"] for r in per_seed], dtype=np.float64)
    blinds = np.array([r["blinds"] for r in per_seed], dtype=np.float64)
    wins = np.array([r["won"] for r in per_seed], dtype=np.float64)
    best_idx = int(np.argmax(scores))
    hist = {str(int(a)): int((antes == a).sum()) for a in sorted(set(int(x) for x in antes))}

    summary = {
        "label": label,
        "checkpoint": str(ckpt_path),
        "ckpt_step": ckpt_meta.get("step"),
        "n_seeds": len(seeds),
        "seed_range": f"{seeds[0]}..{seeds[-1]}",
        "elapsed_sec": round(elapsed, 2),
        "win_rate": float(wins.mean()),
        "wins": int(wins.sum()),
        "mean_blinds": float(blinds.mean()),
        "mean_base_blinds": float(np.minimum(blinds, 24.0).mean()),
        "mean_ante": float(antes.mean()),
        "max_ante": int(antes.max()),
        "arith_mean_best_hand": float(scores.mean()),
        "median_best_hand": float(np.median(scores)),
        "p90_best_hand": float(np.percentile(scores, 90)),
        "geom_mean_best_hand": float(10.0 ** l10s.mean()),
        "mean_best_log10": float(l10s.mean()),
        "max_best_hand": float(scores[best_idx]),
        "max_best_log10": float(l10s[best_idx]),
        "max_hand_seed": int(per_seed[best_idx]["seed"]),
        "max_hand_ante": int(per_seed[best_idx]["ante"]),
        "max_hand_jokers": per_seed[best_idx]["best_hand_jokers"],
        "ante_hist": hist,
        "per_seed": per_seed,
    }
    print(
        f"[{label:30s} | {elapsed:5.1f}s] WR={100*summary['win_rate']:5.1f}% ({summary['wins']:2d}/50) | "
        f"blinds={summary['mean_blinds']:5.2f} | ante={summary['mean_ante']:4.2f} (max {summary['max_ante']:2d}) | "
        f"arith_mean={summary['arith_mean_best_hand']:10,.0f} | med={summary['median_best_hand']:8,.0f} | "
        f"max={summary['max_best_hand']:10,.0f} (10^{summary['max_best_log10']:.2f}, seed={summary['max_hand_seed']}, "
        f"jokers={summary['max_hand_jokers']})",
        flush=True,
    )
    return summary


def main() -> None:
    print(f"Benchmarking {len(CHECKPOINTS)} Ambition checkpoints on {len(SEEDS)} Endless Red Deck White Stake seeds ({SEEDS[0]}..{SEEDS[-1]}) [CPU-only]...")
    results = []
    for label, rel_ckpt in CHECKPOINTS:
        results.append(eval_checkpoint_cpu(label, rel_ckpt, SEEDS, batch_size=25))
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
