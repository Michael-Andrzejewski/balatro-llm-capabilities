"""Fast 1,000-seed untouched random Endless benchmark reporting every stat [AUTHOR] asked for:
  - Win rate (Ante 8+), Base blinds (capped 24), Endless blinds
  - Average Ante, Highest Ante, Ante histogram
  - Average Highest Hand (arithmetic mean, median, geometric mean 10^mean_log10, p90, p99)
  - Highest Highest Hand (exact score, log10, seed, ante)
"""
import os, sys, time, math, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN
from src.evaluate import load_model_from_checkpoint, _pack_obs_dict, TEST_SEEDS
from src.action_pack import (
    DECK_FEAT_DIM, MAX_PACK_ACTIONS,
    append_swap_buy_actions, compute_deck_feats, enrich_obs_row_from_game,
    pack_action_table_row, read_hand_played_counts, read_last_hand_log10,
    step_env_with_swap_buy,
)

def main():
    ckpt = sys.argv[1]
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    use_gpu = (len(sys.argv) <= 4 or sys.argv[4] != "cpu") and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    use_bf16 = device.type == "cuda"

    model, _ = load_model_from_checkpoint(ckpt, device)
    model.eval()
    use_rs = getattr(model.cfg, "use_round_state", False)
    use_sb = getattr(model.cfg, "use_swap_buy", False)
    use_ef = getattr(model.cfg, "use_endless_feats", False)

    seeds = TEST_SEEDS[:n_seeds]
    t0 = time.perf_counter()

    all_antes = []
    all_blinds = []
    all_wins = []
    all_best_l10 = []
    all_seeds = []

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
        best_l10 = [0.0] * n
        done_flags = [False] * n
        final_ante = [1] * n
        final_blinds = [0] * n
        final_won = [False] * n
        k_prims = [1] * n

        while not all(done_flags):
            active = [i for i in range(n) if not done_flags[i]]
            valid_active = []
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
                    continue
                kt = append_swap_buy_actions(envs[i].game, obs_buf[j], apack_buf[j], kp) if (use_sb and obs_buf[j, 3] > 0.5) else kp
                valid_active.append(i)
                if kt > max_k:
                    max_k = kt
            if not valid_active:
                break
            m = len(valid_active)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ot = torch.from_numpy(obs_buf[:m]).to(device)
                at = torch.from_numpy(apack_buf[:m, :max_k]).to(device)
                rp = torch.from_numpy(rplay_buf[valid_active]).to(device) if use_rs else None
                df = torch.from_numpy(deckf_buf[:m]).to(device) if use_ef else None
                logits, _ = model(ot, at, round_played=rp, deck_feats=df)
                acts = logits.argmax(dim=-1).cpu().numpy()

            for j, i in enumerate(valid_active):
                a_idx = int(acts[j])
                pw = int(apack_buf[j, a_idx])
                atype = (pw >> 17) & 0x3F
                obs_n, _, term, trunc, info = step_env_with_swap_buy(envs[i], a_idx, pw, k_prims[i])
                if atype == 0:
                    hl = read_last_hand_log10(envs[i].game)
                    if hl > best_l10[i]:
                        best_l10[i] = hl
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
                else:
                    obs_list[i] = obs_n

        for e in envs:
            e.close()
        all_antes.extend(final_ante)
        all_blinds.extend(final_blinds)
        all_wins.extend(final_won)
        all_best_l10.extend(best_l10)
        all_seeds.extend(chunk)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        done_n = len(all_antes)
        if done_n % 200 == 0 or done_n == n_seeds:
            print(
                f"  [{done_n:4d}/{n_seeds}] ({time.perf_counter()-t0:.1f}s) "
                f"win={100*np.mean(all_wins):.1f}% ante={np.mean(all_antes):.2f} (max {max(all_antes)}) "
                f"blinds={np.mean(all_blinds):.2f} max_hand=10^{max(all_best_l10):.2f}",
                flush=True,
            )

    antes = np.array(all_antes, dtype=np.float64)
    blinds = np.array(all_blinds, dtype=np.float64)
    base_blinds = np.minimum(blinds, 24.0)
    wins = np.array(all_wins, dtype=np.float64)
    l10s = np.array(all_best_l10, dtype=np.float64)
    scores = np.power(10.0, np.minimum(l10s, 300.0))

    best_i = int(np.argmax(l10s))
    hist = {int(a): int((antes == a).sum()) for a in sorted(set(all_antes))}

    print("\n================ 1,000 RANDOM SEEDS (ENDLESS) REPORT ================")
    print(f"Checkpoint          : {ckpt}")
    print(f"Seeds               : TEST_SEEDS[:{n_seeds}] ({n_seeds} untouched cold seeds, Red Deck White Stake, Endless)")
    print(f"Elapsed             : {time.perf_counter()-t0:.1f}s ({device})")
    print(f"Win Rate (Ante 8+)  : {int(wins.sum())}/{n_seeds} ({100*wins.mean():.2f}% +/- {100*wins.std()/math.sqrt(n_seeds):.2f}%)")
    print(f"Average Blinds      : {blinds.mean():.2f} +/- {blinds.std()/math.sqrt(n_seeds):.2f} (base-capped /24: {base_blinds.mean():.2f})")
    print(f"Average Ante        : {antes.mean():.2f} +/- {antes.std()/math.sqrt(n_seeds):.2f}")
    print(f"Highest Ante        : {int(antes.max())} (runs hitting A10+: {int((antes>=10).sum())}, A11+: {int((antes>=11).sum())}, A12+: {int((antes>=12).sum())})")
    print(f"Avg Highest Hand    : {scores.mean():,.0f} (arithmetic mean) | {np.median(scores):,.0f} (median) | {10**l10s.mean():,.0f} (geom mean = 10^{l10s.mean():.3f})")
    print(f"Percentiles         : p75={np.percentile(scores,75):,.0f} | p90={np.percentile(scores,90):,.0f} | p95={np.percentile(scores,95):,.0f} | p99={np.percentile(scores,99):,.0f}")
    print(f"Highest Highest Hand: {scores[best_i]:,.0f} (10^{l10s[best_i]:.2f}) on seed {all_seeds[best_i]} (reached Ante {all_antes[best_i]})")
    print(f"Hand Thresholds     : >=10^5: {int((l10s>=5).sum())}/{n_seeds} | >=10^6: {int((l10s>=6).sum())}/{n_seeds} | >=10^7: {int((l10s>=7).sum())}/{n_seeds} | >=10^10: {int((l10s>=10).sum())}/{n_seeds}")
    print(f"Ante Histogram      : {hist}")

if __name__ == "__main__":
    main()
