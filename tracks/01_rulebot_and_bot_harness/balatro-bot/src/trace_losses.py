"""Compact Ante 6-8 Loss Transcript Dumper (Process Refinement #4).

Plays validation seeds on CPU (zero GPU VRAM!) and prints compact, human-readable
transcripts of N losing Ante 6-8 runs: every Shop visit (money, jokers, shop offers,
exact buy/sell/reroll/booster decisions) and the final lethal Blind (boss, hands played,
scores vs target) so we can *see* real strategic mistakes directly!
"""

from __future__ import annotations

import argparse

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
from src.diagnose import ACTION_NAMES
from src.evaluate import PROMO_SEEDS, VAL_SEEDS, _pack_obs_dict, load_model_from_checkpoint


@torch.no_grad()
def trace_losses(
    ckpt_path: str, max_losses: int = 5, min_ante: int = 7, max_seeds: int = 80, split: str = "val"
) -> None:
    device = torch.device("cpu")
    model, _ = load_model_from_checkpoint(ckpt_path, device)
    enrich_pv = model.cfg.use_pack_center_emb or model.cfg.use_boss_blind_emb
    use_rs = getattr(model.cfg, "use_round_state", False)

    found = 0
    obs_buf = np.empty((1, OBS_LEN), dtype=np.float32)
    apack_buf = np.zeros((1, MAX_PACK_ACTIONS), dtype=np.int32)
    seed_list = PROMO_SEEDS if split == "promo" else VAL_SEEDS

    for s in seed_list[:max_seeds]:
        env = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=2000)
        obs, _ = env.reset(seed=s)
        rplay = np.zeros((1, 12), dtype=np.float32)
        round_start = np.zeros((12,), dtype=np.int32)
        cached_ante = -1
        cached_boss = 0.0
        log_lines: list[str] = []

        while True:
            _pack_obs_dict(obs, obs_buf[0])
            if enrich_pv:
                cur_a = int(round(float(obs_buf[0, 10]) * 8.0))
                if obs_buf[0, 2] > 0.5:
                    cached_ante = -1
                    enrich_obs_row_from_game(obs_buf[0], lambda: env.game, cached_boss=cached_boss)
                elif cur_a != cached_ante:
                    cached_boss = enrich_obs_row_from_game(obs_buf[0], lambda: env.game, cached_boss=None)
                    cached_ante = cur_a
                else:
                    enrich_obs_row_from_game(obs_buf[0], lambda: env.game, cached_boss=cached_boss)
            tbl = env._core.action_table()
            k = pack_action_table_row(tbl, apack_buf[0])
            rp_t = torch.from_numpy(rplay) if use_rs else None
            logits, _ = model(torch.from_numpy(obs_buf), torch.from_numpy(apack_buf[:, :max(1, k)]), round_played=rp_t)
            a_idx = int(logits[0].argmax().item())
            atype, aent, acards = tbl[a_idx]
            aname = ACTION_NAMES[atype] if atype < len(ACTION_NAMES) else str(atype)

            g = env.game
            if g.ante >= min_ante - 1:
                phase = int(np.argmax(obs["global"][:6]))
                if phase == 3 and aname != "NextRound":
                    shop_keys = [c.key for c in g.shop_jokers] + [c.key for c in g.shop_vouchers] + [c.key for c in g.shop_boosters]
                    jkeys = [j.key for j in g.jokers]
                    log_lines.append(
                        f"  A{g.ante} SHOP (${g.dollars}) j={jkeys} shop={shop_keys} -> {aname}(ent={aent})"
                    )
                elif phase == 4:
                    pkeys = [c.key for c in g.pack_cards]
                    log_lines.append(f"  A{g.ante} PACK {pkeys} -> {aname}(ent={aent})")
                elif phase == 1 and atype == 0:
                    sc = 0
                    try:
                        sc = int(g.preview_play(list(acards)).total)
                    except Exception:
                        pass
                    log_lines.append(
                        f"  A{g.ante} PLAY {g.blind.key} ({int(g.chips)}/{int(g.blind.chips)}, H={g.hands_left}, D={g.discards_left}) -> Play {acards} est={sc:,}"
                    )

            obs, _, term, trunc, info = env.step(a_idx)
            if term or trunc:
                ante = int(info["balatro/ante_reached"])
                won = bool(info["balatro/won"])
                if (not won) and ante >= min_ante:
                    found += 1
                    g = env.game
                    jkeys = [(j.key, j.edition) for j in g.jokers]
                    hl_top = sorted([(k, v.level) for k, v in g.hand_levels.items() if v.level > 1], key=lambda x: -x[1])[:4]
                    print(f"\n=== LOSS #{found} | seed={s} | Died A{ante} on {g.blind.key} ({int(g.chips):,}/{int(g.blind.chips):,}) | ${g.dollars} ===")
                    print(f"  Final Jokers: {jkeys}")
                    print(f"  Top Hand Levels: {hl_top}")
                    for ln in log_lines[-18:]:
                        print(ln)
                break
            else:
                if atype == 21:
                    cached_ante = -1
                if use_rs:
                    if atype == 2:
                        rplay.fill(0.0)
                        round_start = read_hand_played_counts(env.game)
                    elif atype == 0 and obs["global"][1] > 0.5:
                        cur_c = read_hand_played_counts(env.game)
                        rplay[0] = (cur_c > round_start).astype(np.float32)
                    elif obs["global"][1] < 0.5:
                        rplay.fill(0.0)
        if found >= max_losses:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--max-losses", type=int, default=5)
    p.add_argument("--min-ante", type=int, default=7)
    p.add_argument("--split", choices=["val", "promo"], default="val")
    args = p.parse_args()
    trace_losses(args.checkpoint, max_losses=args.max_losses, min_ante=args.min_ante, split=args.split)
