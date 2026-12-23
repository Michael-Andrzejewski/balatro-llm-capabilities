"""CPU-Only Mechinterp & Divergence Analysis on Ambition-exp12.

Part A: Extract exact empirical decision boundaries from exp12's 60-seed unseen rollouts
        (rollout_decisions.json) — especially:
        1. Dollar / interest-building curve by Ante (how exp12 actually reaches $25!)
        2. Shop buy/open/reroll/next_round rates conditioned on (dollars, ante, n_jokers)
        3. Play vs Discard exact boundary conditioned on (ante, hands_left, discards_left, best_ratio, best_hand_type)
        4. Winning vs Losing exp12 run anatomy (Jokers, hand levels, dollars, packs opened)

Part B: Goodfire-style Functional Sparsity Pruning on Ambition-exp12 (100% CPU, zero GPU!)
        Ablates the weakest p% of activations in exp12's Transformer FFN + Action-Scorer MLP
        and measures win rate & mean blinds on 20 unseen seeds (3_000_000..3_000_019).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

BALATRO_BOT_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
EXP12_ANALYSIS_DIR = Path(
    r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\exp12_analysis"
)
OUT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-rulebot-mechinterp")
CKPT_PATH = BALATRO_BOT_ROOT / "runs" / "exp12_ambition_v84_huber_splitadv_40M" / "best_winrate.pt"

sys.path.insert(0, str(BALATRO_BOT_ROOT))


def analyze_rollout_decisions():
    rd = json.loads((EXP12_ANALYSIS_DIR / "rollout_decisions.json").read_text(encoding="utf-8"))
    print("rollout_decisions keys:", list(rd.keys()))
    shop = rd.get("shop", [])
    sh = rd.get("selecting_hand", [])
    pk = rd.get("pack", [])
    eps = rd.get("episodes", {})
    print(f"Counts: shop={len(shop)}, selecting_hand={len(sh)}, pack={len(pk)}, episodes={len(eps)}")

    # 1. Shop action distribution by (ante_bucket, dollars_bucket)
    print("\n=== SHOP ACTIONS BY DOLLARS BUCKET (exp12) ===")
    dbuckets = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 29), (30, 44), (45, 999)]
    for lo, hi in dbuckets:
        sub = [x for x in shop if lo <= x.get("dollars", 0) <= hi]
        if not sub:
            continue
        c = Counter(x["chosen_atype"] for x in sub)
        tot = len(sub)
        top_str = ", ".join(f"{k}:{100*v/tot:.1f}%" for k, v in c.most_common(6))
        print(f"  ${lo:>2}..${hi:<3} (n={tot:>4}): {top_str}")

    # 2. When dollars < 25, what does exp12 actually spend money on vs NextRound?
    print("\n=== SHOP SPENDING WHEN DOLLARS < 25 BY ANTE ===")
    for ante in range(1, 9):
        sub = [x for x in shop if x.get("ante") == ante and x.get("dollars", 0) < 25]
        if not sub:
            continue
        c = Counter(x["chosen_atype"] for x in sub)
        tot = len(sub)
        nr = 100 * c.get("NextRound", 0) / tot
        buy = 100 * (c.get("BuyCard", 0) + c.get("SwapBuyJoker", 0)) / tot
        bu = 100 * c.get("BuyAndUse", 0) / tot
        pack = 100 * c.get("OpenBooster", 0) / tot
        rr = 100 * c.get("Reroll", 0) / tot
        avg_d = np.mean([x["dollars"] for x in sub])
        print(f"  Ante {ante} (n={tot:>3}, avg$={avg_d:>4.1f}): Next={nr:>4.1f}% BuyJ={buy:>4.1f}% BuyUse={bu:>4.1f}% Pack={pack:>4.1f}% Reroll={rr:>4.1f}%")

    # 3. Mean dollars on NextRound by Ante (shows the exact econ ramp!)
    print("\n=== EXP12 ECON RAMP: DOLLARS ON NextRound BY ANTE ===")
    for ante in range(1, 9):
        sub = [x["dollars"] for x in shop if x.get("ante") == ante and x.get("chosen_atype") == "NextRound"]
        if sub:
            print(f"  Ante {ante} (n={len(sub):>3}): median=${np.median(sub):>4.1f}, mean=${np.mean(sub):>4.1f}, p25=${np.percentile(sub,25):>4.1f}, p75=${np.percentile(sub,75):>4.1f}")

    # 4. What Jokers & Boosters does exp12 actually buy when dollars < 25?
    print("\n=== TOP ITEMS BOUGHT/OPENED BY EXP12 (ALL DOLLARS) ===")
    bought_j = Counter(x.get("item_key") for x in shop if x["chosen_atype"] in ("BuyCard", "SwapBuyJoker") and x.get("item_key"))
    print("  Top 20 Bought Jokers:", bought_j.most_common(20))
    opened_b = Counter(x.get("item_key") for x in shop if x["chosen_atype"] == "OpenBooster" and x.get("item_key"))
    print("  Top 10 Opened Boosters:", opened_b.most_common(10))
    bought_low = Counter(x.get("item_key") for x in shop if x["chosen_atype"] in ("BuyCard", "SwapBuyJoker") and x.get("dollars", 0) < 20 and x.get("item_key"))
    print("  Top 15 Bought Jokers when $<20:", bought_low.most_common(15))
    buy_d_after = [x["dollars_after"] for x in shop if x["chosen_atype"] == "BuyCard" and x.get("dollars_after") is not None]
    pack_d_after = [x["dollars_after"] for x in shop if x["chosen_atype"] == "OpenBooster" and x.get("dollars_after") is not None]
    if buy_d_after:
        print(f"  BuyCard dollars_after: median=${np.median(buy_d_after):.1f}, p25=${np.percentile(buy_d_after,25):.1f}")
    if pack_d_after:
        print(f"  OpenBooster dollars_after: median=${np.median(pack_d_after):.1f}, p25=${np.percentile(pack_d_after,25):.1f}")

    # 5. Play vs Discard detailed breakdown by (ante_group, best_ht, best_play_rem_ratio)
    print("\n=== PLAY RATE BY (ANTE <= 3 vs >= 4) AND BEST_HAND_TYPE (when discards > 0) ===")
    for ag_name, cond in [("Ante 1-3", lambda x: x.get("ante", 1) <= 3), ("Ante 4-8", lambda x: x.get("ante", 1) >= 4)]:
        print(f"  --- {ag_name} ---")
        by_ht = defaultdict(list)
        for x in sh:
            if not cond(x) or x.get("discards_left", 0) <= 0:
                continue
            by_ht[x.get("best_ht", "?")].append(1 if x["chosen_atype"] == "PlayHand" else 0)
        for ht, vals in sorted(by_ht.items(), key=lambda kv: -len(kv[1])):
            if len(vals) >= 10:
                print(f"    {ht:<16} (n={len(vals):>4}): Play={100*np.mean(vals):>5.1f}%")

    print("\n=== PLAY RATE BY (ANTE, BEST_RATIO BUCKET) when discards > 0 ===")
    rbuckets = [(0.0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 999.0)]
    for ag_name, cond in [("Ante 1-3", lambda x: x.get("ante", 1) <= 3), ("Ante 4-8", lambda x: x.get("ante", 1) >= 4)]:
        print(f"  --- {ag_name} ---")
        for lo, hi in rbuckets:
            sub = [x for x in sh if cond(x) and x.get("discards_left", 0) > 0 and lo <= x.get("best_play_rem_ratio", 0.0) < hi]
            if sub:
                pr = 100 * np.mean([1 if x["chosen_atype"] == "PlayHand" else 0 for x in sub])
                print(f"    ratio [{lo:>4.2f}, {hi:<5.2f}) (n={len(sub):>4}): Play={pr:>5.1f}%")


@torch.no_grad()
def run_goodfire_sparsity_test():
    """Goodfire-style functional sparsity test on Ambition-exp12 (100% CPU, zero GPU)."""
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

    device = torch.device("cpu")
    model, _ = load_model_from_checkpoint(str(CKPT_PATH), device=device)
    model.eval()
    print("\n=== GOODFIRE FUNCTIONAL SPARSITY TEST ON EXP12 (20 UNSEEN SEEDS, 100% CPU) ===")
    # Inspect MLP / FFN modules in exp12
    relu_gelu_mods = []
    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.GELU, torch.nn.ReLU, torch.nn.SiLU)):
            relu_gelu_mods.append((name, mod))
    print("Activation modules in exp12:", [n for n, _ in relu_gelu_mods])

    seeds = list(range(3_000_000, 3_000_020))

    def eval_with_sparsity(prune_frac: float):
        handles = []
        if prune_frac > 0.0:
            def make_hook(p):
                def hook(_mod, _inp, out):
                    if out.numel() == 0:
                        return out
                    flat = out.abs().reshape(-1, out.shape[-1])
                    k = max(1, int(round(flat.shape[-1] * p)))
                    if k >= flat.shape[-1]:
                        return torch.zeros_like(out)
                    thresh = torch.kthvalue(flat, k, dim=-1).values.unsqueeze(-1)
                    mask = (out.abs().reshape(-1, out.shape[-1]) > thresh).reshape_as(out)
                    return out * mask.to(out.dtype)
                return hook
            for _n, m in relu_gelu_mods:
                handles.append(m.register_forward_hook(make_hook(prune_frac)))

        t0 = time.perf_counter()
        n = len(seeds)
        envs = [
            BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=2500, end_on_win=True)
            for _ in seeds
        ]
        obs_list = [e.reset(seed=s)[0] for e, s in zip(envs, seeds)]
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
        wins = 0
        blinds_list = []

        while active:
            m = len(active)
            max_a = 1
            for row, i in enumerate(active):
                _pack_obs_dict(obs_list[i], obs_buf[row])
                np.nan_to_num(obs_buf[row], copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
                cur_a = int(round(float(obs_buf[row, 10]) * 8.0))
                if obs_buf[row, 2] > 0.5:
                    cached_ante[i] = -1
                    enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=cached_boss[i])
                elif cur_a != cached_ante[i]:
                    cached_boss[i] = enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=None)
                    cached_ante[i] = cur_a
                else:
                    enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=cached_boss[i])
                rplay_buf[row] = rplay_state[i]
                if deckf_dirty[i]:
                    compute_deck_feats(envs[i].game, deckf_state[i])
                    deckf_dirty[i] = False
                deckf_buf[row] = deckf_state[i]
                tbl = envs[i]._core.action_table()
                k_prim = pack_action_table_row(tbl, apack_buf[row])
                n_prim_buf[row] = k_prim
                if obs_buf[row, 3] > 0.5:
                    na = append_swap_buy_actions(envs[i].game, obs_buf[row], apack_buf[row], k_prim)
                else:
                    na = k_prim
                if na > max_a:
                    max_a = na

            obs_t = torch.from_numpy(obs_buf[:m])
            ap_t = torch.from_numpy(apack_buf[:m, :max_a])
            rp_t = torch.from_numpy(rplay_buf[:m])
            df_t = torch.from_numpy(deckf_buf[:m])
            logits, _ = model(obs_t, ap_t, round_played=rp_t, deck_feats=df_t)
            acts = logits.argmax(dim=-1).tolist()

            next_active = []
            for row, i in enumerate(active):
                a_idx = acts[row]
                n_prim = int(n_prim_buf[row])
                prev_phase = envs[i].game.phase
                o, _, term, trunc, _ = step_env_with_swap_buy(envs[i], a_idx, int(apack_buf[row, a_idx]), n_prim)
                obs_list[i] = o
                if prev_phase in ("shop", "pack_opening"):
                    deckf_dirty[i] = True
                if envs[i].game.phase == "blind_select":
                    round_start_counts[i] = read_hand_played_counts(envs[i].game)
                    rplay_state[i] = 0.0
                elif envs[i].game.phase == "selecting_hand":
                    rplay_state[i] = np.clip(read_hand_played_counts(envs[i].game) - round_start_counts[i], 0, 10) / 4.0
                if term or trunc:
                    won = bool(envs[i].game.won)
                    wins += int(won)
                    blinds_list.append(int(envs[i].game.round) - (0 if won else 1))
                else:
                    next_active.append(i)
            active = next_active

        for h in handles:
            h.remove()
        elapsed = time.perf_counter() - t0
        print(
            f"  prune={int(prune_frac*100):>2}% weakest activations | "
            f"Win: {wins:>2}/{n} ({100*wins/n:>5.1f}%) | Mean Blinds: {np.mean(blinds_list):>5.2f} | {elapsed:.1f}s CPU",
            flush=True,
        )

    for p in (0.0, 0.50, 0.70, 0.80, 0.90):
        eval_with_sparsity(p)


if __name__ == "__main__":
    analyze_rollout_decisions()
    run_goodfire_sparsity_test()
