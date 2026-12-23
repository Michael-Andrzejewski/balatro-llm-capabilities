"""Fast batched behavioral diagnostics for a trained Balatro RL policy (runs 100 seeds in ~3s)."""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN

from src.action_pack import MAX_PACK_ACTIONS, enrich_obs_row_from_game, pack_action_table_row
from src.evaluate import VAL_SEEDS, _pack_obs_dict, load_model_from_checkpoint

ACTION_NAMES = [
    "PlayHand", "Discard", "SelectBlind", "SkipBlind", "CashOut",
    "Reroll", "NextRound", "SkipPack", "BuyCard", "SellJoker",
    "SellConsumable", "UseConsumable", "RedeemVoucher", "OpenBooster",
    "PickPackCard", "SwapJokersL", "SwapJokersR", "SwapHandL",
    "SwapHandR", "SortRank", "SortSuit", "RerollBoss", "BuyAndUse",
]


@torch.no_grad()
def diagnose(ckpt_path: str, n_seeds: int = 100, deterministic: bool = True) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(ckpt_path, device)
    enrich_pv = model.cfg.use_pack_center_emb or model.cfg.use_boss_blind_emb
    seeds = VAL_SEEDS[:n_seeds]

    act_counts = Counter()
    shop_acts = Counter()
    blind_acts = Counter()
    play_acts = Counter()
    pack_acts = Counter()
    joker_counts = Counter()

    end_jokers, end_dollars, end_blinds, end_antes, end_wins, end_hl = [], [], [], [], [], []

    envs = [
        BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=2000)
        for _ in seeds
    ]
    obs_list = [e.reset(seed=s)[0] for e, s in zip(envs, seeds)]
    active = list(range(len(seeds)))
    obs_buf = np.empty((len(seeds), OBS_LEN), dtype=np.float32)
    apack_buf = np.zeros((len(seeds), MAX_PACK_ACTIONS), dtype=np.int32)

    while active:
        m = len(active)
        max_a = 1
        tbls = []
        for row, i in enumerate(active):
            _pack_obs_dict(obs_list[i], obs_buf[row])
            if enrich_pv:
                enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game)
            tbl = envs[i]._core.action_table()
            tbls.append(tbl)
            k = pack_action_table_row(tbl, apack_buf[row])
            if k > max_a:
                max_a = k

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(
                torch.from_numpy(obs_buf[:m]).to(device, non_blocking=True),
                torch.from_numpy(apack_buf[:m, :max_a]).to(device, non_blocking=True),
            )
        if deterministic:
            chosen = logits.argmax(dim=-1).cpu().numpy()
        else:
            chosen = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()

        next_active = []
        for row, i in enumerate(active):
            a_idx = int(chosen[row])
            atype = tbls[row][a_idx][0]
            aname = ACTION_NAMES[atype] if atype < len(ACTION_NAMES) else str(atype)
            act_counts[aname] += 1
            phase = int(np.argmax(obs_list[i]["global"][:6]))
            if phase == 0:
                blind_acts[aname] += 1
            elif phase == 1:
                play_acts[aname] += 1
            elif phase == 3:
                shop_acts[aname] += 1
            elif phase == 4:
                pack_acts[aname] += 1

            o, _, term, trunc, info = envs[i].step(a_idx)
            if term or trunc:
                g = envs[i].game
                end_jokers.append(len(g.jokers))
                for j in g.jokers:
                    joker_counts[j.key] += 1
                end_dollars.append(g.dollars)
                end_blinds.append(int(info["balatro/rounds_beaten"]))
                end_antes.append(int(info["balatro/ante_reached"]))
                end_wins.append(bool(info["balatro/won"]))
                end_hl.append(sum(max(0, hl.level - 1) for hl in g.hand_levels.values()))
            else:
                obs_list[i] = o
                next_active.append(i)
        active = next_active

    print(f"=== Batched Diagnostics ({n_seeds} val seeds) ===")
    print(
        f"Blinds: {np.mean(end_blinds):.2f} +/- {np.std(end_blinds)/np.sqrt(n_seeds):.2f} | "
        f"Ante: {np.mean(end_antes):.2f} (max {np.max(end_antes)}) | "
        f"Wins: {sum(end_wins)}/{n_seeds} ({100*np.mean(end_wins):.1f}%)"
    )
    print(
        f"At run end: jokers={np.mean(end_jokers):.2f}, dollars=${np.mean(end_dollars):.1f}, "
        f"planet_upgrades={np.mean(end_hl):.2f}"
    )
    hist = {a: sum(1 for x in end_antes if x == a) for a in sorted(set(end_antes))}
    print(f"Ante hist: {hist}")

    def _fmt(title: str, c: Counter) -> None:
        tot = sum(c.values()) or 1
        top = ", ".join(f"{k}:{v} ({100*v/tot:.1f}%)" for k, v in c.most_common(8))
        print(f"  {title:12s}: {top}")

    _fmt("BlindSelect", blind_acts)
    _fmt("Playing", play_acts)
    _fmt("Shop", shop_acts)
    _fmt("Pack", pack_acts)
    print("  Top jokers  :", ", ".join(f"{k}:{v}" for k, v in joker_counts.most_common(10)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--sampled", action="store_true")
    args = p.parse_args()
    diagnose(args.checkpoint, n_seeds=args.n_seeds, deterministic=not args.sampled)
