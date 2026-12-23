"""Deep Failure-Mode Autopsy for Balatro RL Policies.

Instead of just aggregate action counts, inspects losing & winning runs across fixed
validation seeds and diagnoses:
  1. PlayHand Scoring Regret: exact score of played hand vs best legal hand (via preview_play)
  2. Boss Blind Mortality: which Boss Blinds cause the most losses
  3. Joker Build & Ordering Regret: avg xMult jokers at death, mis-ordered (+Mult right of xMult)
  4. Economy & Resource Waste: unspent dollars at death, unused consumables, hands/discards left
  5. Ante-by-Ante survival funnel (Ante 1 -> Win)
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN

from src.action_pack import (
    MAX_PACK_ACTIONS,
    enrich_obs_row_from_game,
    pack_action_table_row,
    read_hand_played_counts,
)
from src.evaluate import VAL_SEEDS, _pack_obs_dict, load_model_from_checkpoint


def _check_joker_order_suboptimal(game) -> bool:
    """True if an xMult joker sits to the LEFT of a pure +Mult joker."""
    seen_xmult = False
    for j in game.jokers:
        a = j.ability or {}
        xm = float(a.get("x_mult", 1.0) or 1.0)
        pm = float(a.get("mult", 0.0) or 0.0)
        if xm > 1.01 and pm <= 0.01:
            seen_xmult = True
        elif seen_xmult and pm > 1.0 and xm <= 1.01:
            return True
    return False


def _count_xmult_jokers(game) -> int:
    cnt = 0
    for j in game.jokers:
        a = j.ability or {}
        xm = float(a.get("x_mult", 1.0) or 1.0)
        if xm > 1.01 or j.key in {
            "j_duo", "j_trio", "j_family", "j_order", "j_tribe", "j_card_sharp",
            "j_acrobat", "j_blackboard", "j_photograph", "j_baron", "j_steel_joker",
            "j_constellation", "j_hologram", "j_cavendish", "j_drivers_license",
            "j_ramen", "j_campfire", "j_baseball", "j_blueprint", "j_brainstorm",
            "j_obelisk", "j_lucky_cat", "j_vampire", "j_madness", "j_stencil",
            "j_glass", "j_canio", "j_triboulet", "j_yorick", "j_hit_the_road",
            "j_seeing_double", "j_flower_pot", "j_idol", "j_ancient", "j_bloodstone",
        }:
            cnt += 1
    return cnt


@torch.no_grad()
def run_autopsy(ckpt_path: str, n_seeds: int = 100, check_regret: bool = True) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(ckpt_path, device)
    enrich_pv = model.cfg.use_pack_center_emb or model.cfg.use_boss_blind_emb
    use_rs = getattr(model.cfg, "use_round_state", False)
    seeds = VAL_SEEDS[:n_seeds]

    envs = [
        BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=2000)
        for _ in seeds
    ]
    obs_list = [e.reset(seed=s)[0] for e, s in zip(envs, seeds)]
    active = list(range(len(seeds)))
    obs_buf = np.empty((len(seeds), OBS_LEN), dtype=np.float32)
    apack_buf = np.zeros((len(seeds), MAX_PACK_ACTIONS), dtype=np.int32)
    rplay_buf = np.zeros((len(seeds), 12), dtype=np.float32)
    rplay_state = np.zeros((len(seeds), 12), dtype=np.float32)
    round_start_counts = np.zeros((len(seeds), 12), dtype=np.int32)
    cached_ante = [-1] * len(seeds)
    cached_boss = [0.0] * len(seeds)

    # Metrics
    death_blinds = Counter()
    death_bosses = Counter()
    late_deaths = 0  # Ante 5-8 losses
    late_no_xmult = 0
    late_misordered = 0
    late_unused_cons = 0
    late_dollars = []
    late_jokers = []
    late_xmult_cnt = []
    win_xmult_cnt = []
    win_dollars = []

    play_regret_ratios = []  # chosen_score / best_legal_score (sampled on Ante >= 3 plays)
    play_exact_opt = 0
    play_checked = 0

    all_antes, all_blinds, all_wins = [], [], []
    step_counts = [0] * len(seeds)

    while active:
        m = len(active)
        max_a = 1
        tbls = []
        for row, i in enumerate(active):
            _pack_obs_dict(obs_list[i], obs_buf[row])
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
            tbl = envs[i]._core.action_table()
            tbls.append(tbl)
            k = pack_action_table_row(tbl, apack_buf[row])
            if k > max_a:
                max_a = k

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            rp_t = torch.from_numpy(rplay_buf[:m]).to(device, non_blocking=True) if use_rs else None
            logits, _ = model(
                torch.from_numpy(obs_buf[:m]).to(device, non_blocking=True),
                torch.from_numpy(apack_buf[:m, :max_a]).to(device, non_blocking=True),
                round_played=rp_t,
            )
        chosen = logits.argmax(dim=-1).cpu().numpy()

        next_active = []
        for row, i in enumerate(active):
            a_idx = int(chosen[row])
            fa = tbls[row][a_idx]
            step_counts[i] += 1

            # Sample PlayHand exact scoring regret on every 5th PlayHand in Ante >= 2
            if check_regret and fa[0] == 0 and (step_counts[i] % 5 == 0):
                g = envs[i].game
                if g.ante >= 2:
                    try:
                        chosen_sc = float(g.preview_play(list(fa[2])).total)
                        best_sc = chosen_sc
                        for t, _, c in tbls[row]:
                            if t == 0 and c is not None:
                                sc = float(g.preview_play(list(c)).total)
                                if sc > best_sc:
                                    best_sc = sc
                        if best_sc > 0:
                            ratio = chosen_sc / best_sc
                            play_regret_ratios.append(ratio)
                            if ratio >= 0.999:
                                play_exact_opt += 1
                            play_checked += 1
                    except Exception:
                        pass

            o, _, term, trunc, info = envs[i].step(a_idx)
            if term or trunc:
                g = envs[i].game
                ante = int(info["balatro/ante_reached"])
                blinds = int(info["balatro/rounds_beaten"])
                won = bool(info["balatro/won"])
                all_antes.append(ante)
                all_blinds.append(blinds)
                all_wins.append(won)
                xmc = _count_xmult_jokers(g)
                if won:
                    win_xmult_cnt.append(xmc)
                    win_dollars.append(g.dollars)
                else:
                    bkey = g.blind.key or "unknown"
                    death_blinds[bkey] += 1
                    if g.blind.boss:
                        death_bosses[bkey] += 1
                    if ante >= 5:
                        late_deaths += 1
                        if xmc == 0:
                            late_no_xmult += 1
                        if _check_joker_order_suboptimal(g):
                            late_misordered += 1
                        if len(g.consumables) > 0:
                            late_unused_cons += 1
                        late_dollars.append(g.dollars)
                        late_jokers.append(len(g.jokers))
                        late_xmult_cnt.append(xmc)
            else:
                if fa[0] == 21:
                    cached_ante[i] = -1
                if use_rs:
                    if fa[0] == 2:
                        rplay_state[i].fill(0.0)
                        round_start_counts[i] = read_hand_played_counts(envs[i].game)
                    elif fa[0] == 0 and o["global"][1] > 0.5:
                        cur_c = read_hand_played_counts(envs[i].game)
                        rplay_state[i] = (cur_c > round_start_counts[i]).astype(np.float32)
                    elif o["global"][1] < 0.5:
                        rplay_state[i].fill(0.0)
                obs_list[i] = o
                next_active.append(i)
        active = next_active

    print(f"================ BALATRO FAILURE-MODE AUTOPSY ({n_seeds} val seeds) ================")
    print(f"Checkpoint : {ckpt_path}")
    print(
        f"Overall    : blinds={np.mean(all_blinds):.2f} +/- {np.std(all_blinds)/np.sqrt(n_seeds):.2f} | "
        f"ante={np.mean(all_antes):.2f} | wins={sum(all_wins)}/{n_seeds} ({100*np.mean(all_wins):.1f}%)"
    )
    print("Survival funnel:")
    for a in range(1, 9):
        pct = 100.0 * sum(1 for x in all_antes if x >= a) / n_seeds
        print(f"  Reached Ante {a}: {pct:5.1f}%")
    print(f"  Won Run (8+)  : {100.0 * np.mean(all_wins):5.1f}%")

    if play_checked > 0:
        print(f"\nPlayHand Exact Scoring Quality (n={play_checked} sampled hands, Ante >= 2):")
        print(f"  Mean chosen/optimal score ratio : {100*np.mean(play_regret_ratios):.1f}%")
        print(f"  Exact optimal hand chosen       : {100*play_exact_opt/play_checked:.1f}%")
        print(f"  10th percentile score ratio     : {100*np.percentile(play_regret_ratios, 10):.1f}%")

    if late_deaths > 0:
        print(f"\nLate-Game Deaths (Ante 5-8 losses, n={late_deaths}):")
        print(f"  Avg jokers at death             : {np.mean(late_jokers):.2f}")
        print(f"  Avg xMult jokers at death       : {np.mean(late_xmult_cnt):.2f}  ({100*late_no_xmult/late_deaths:.1f}% had ZERO xMult!)")
        print(f"  Mis-ordered jokers (xM left +M) : {100*late_misordered/late_deaths:.1f}%")
        print(f"  Died holding unused consumables : {100*late_unused_cons/late_deaths:.1f}%")
        print(f"  Avg unspent dollars at death    : ${np.mean(late_dollars):.1f}")
    if win_xmult_cnt:
        print(f"\nWinning Runs (n={len(win_xmult_cnt)}): avg xMult jokers={np.mean(win_xmult_cnt):.2f}, avg dollars=${np.mean(win_dollars):.1f}")

    print("\nTop Killer Blinds:", ", ".join(f"{k}:{v}" for k, v in death_blinds.most_common(10)))
    print("Top Killer Bosses:", ", ".join(f"{k}:{v}" for k, v in death_bosses.most_common(10)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--no-regret", action="store_true")
    args = p.parse_args()
    run_autopsy(args.checkpoint, n_seeds=args.n_seeds, check_regret=not args.no_regret)
