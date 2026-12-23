"""Zero-VRAM CPU diagnostic audit for Ambition v8.2 checkpoints.
Checks:
1) Behavior on B2/B3/B4/G2 archetype snapshots: does Ambition keep or sell Blueprint/Baron/Mime?
   Why hasn't peak crossed A17 yet?
2) Blind BENCHMRK Endless trajectory
3) Joker & SwapBuy adoption across 30 untouched Promo seeds
"""
import argparse, json, math, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import BalatroEntityActionNet, ModelConfig
from src.action_pack import (
    DECK_FEAT_DIM,
    MAX_PACK_ACTIONS,
    SWAP_BUY_ATYPE,
    SnapshotAdapter,
    append_swap_buy_actions,
    compute_deck_feats,
    enrich_obs_row_from_game,
    pack_action_table_row,
    pack_factored_table_row,
    read_hand_played_counts,
    read_last_hand_log10,
    step_env_with_swap_buy,
)


def _pack_obs_dict(obs: dict, out_row: np.ndarray) -> None:
    o = 0
    for k in ("global", "hand_card", "joker", "consumable", "shop_item", "pack_card", "entity_counts"):
        arr = obs[k].reshape(-1)
        n = arr.shape[0]
        out_row[o : o + n] = arr
        o += n


from src.evaluate import load_model_from_checkpoint


def load_model(ckpt_path: str):
    model, ckpt = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
    return model, model.cfg


def run_episode(model, env, max_steps=150, trace_sells=True, seed_str=None):
    use_rs = getattr(model.cfg, "use_round_state", False)
    use_sb = getattr(model.cfg, "use_swap_buy", False)
    use_ef = getattr(model.cfg, "use_endless_feats", False)

    if seed_str is not None and hasattr(env, "_core") and env._core is not None:
        env._n_actions = env._core.reset_into(
            "b_red", 1, seed_str, None, 12345, env._obs_buffer, env._mask_bytes
        )
        env._episode_max_ante = 1
        env._episode_blinds_beaten = 0
        obs_dict = {k: v.copy() for k, v in env._obs_views.items()}
    else:
        obs_dict, _ = env.reset()

    obs_row = np.zeros((OBS_LEN,), dtype=np.float32)
    apack = np.zeros((MAX_PACK_ACTIONS,), dtype=np.int32)
    rplay = np.zeros((12,), dtype=np.float32)
    deckf = np.zeros((DECK_FEAT_DIM,), dtype=np.float32)
    round_start_counts = np.zeros((12,), dtype=np.int32)
    cached_ante = -1
    cached_boss = 0.0

    start_ante = int(env.game.ante)
    start_jokers = [j.key for j in env.game.jokers]
    peak_l10 = 0.0
    max_ante = start_ante
    sells = []
    swaps = []
    rerolls = 0
    seen_jokers = set(start_jokers)
    end_reason = "max_steps"

    for step in range(max_steps):
        g = env.game
        if int(g.ante) > max_ante:
            max_ante = int(g.ante)
        _pack_obs_dict(obs_dict, obs_row)
        np.nan_to_num(obs_row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
        cur_a = int(round(float(obs_row[10]) * 8.0))
        if obs_row[2] > 0.5:
            cached_ante = -1
            enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=cached_boss)
        elif cur_a != cached_ante:
            cached_boss = enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=None)
            cached_ante = cur_a
        else:
            enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=cached_boss)
        if use_ef:
            compute_deck_feats(g, deckf)

        if hasattr(env, "_core") and env._core is not None:
            tbl = env._core.action_table()
            k_prim = pack_action_table_row(tbl, apack)
        else:
            tbl = env._action_table
            k_prim = pack_factored_table_row(tbl, apack)
        if use_sb and obs_row[3] > 0.5:
            k = append_swap_buy_actions(g, obs_row, apack, k_prim)
        else:
            k = k_prim

        with torch.no_grad():
            rp_t = torch.from_numpy(rplay[None]) if use_rs else None
            df_t = torch.from_numpy(deckf[None]) if use_ef else None
            logits, val = model(
                torch.from_numpy(obs_row[None]),
                torch.from_numpy(apack[None, :k]),
                round_played=rp_t,
                deck_feats=df_t,
            )
            probs = torch.softmax(logits[0], dim=-1)
            a_idx = int(logits[0].argmax().item())
            prob = float(probs[a_idx].item())
            v = float(val[0].item())

        pw = int(apack[a_idx])
        atype = (pw >> 17) & 0x3F
        ent = ((pw >> 12) & 0x1F) - 1
        j_before = [j.key for j in g.jokers]
        shop_before = [c.key for c in g.shop_jokers]
        phase_str = str(g.phase).split(".")[-1]

        if atype == 9:  # SellJoker
            jk = j_before[ent] if 0 <= ent < len(j_before) else f"?{ent}"
            sells.append((step, int(g.ante), phase_str, jk, prob, v))
        elif atype == 5:  # Reroll
            rerolls += 1
        elif atype == SWAP_BUY_ATYPE:
            buy_s = (pw & 0xFFF) - 1
            jf = j_before[ent] if 0 <= ent < len(j_before) else f"?{ent}"
            jt = shop_before[buy_s] if 0 <= buy_s < len(shop_before) else f"s{buy_s}"
            swaps.append((step, int(g.ante), jf, jt, prob, v))

        obs_dict, rew, term, trunc, info = step_env_with_swap_buy(env, a_idx, pw, k_prim)
        for j in env.game.jokers:
            seen_jokers.add(j.key)
        if atype == 0:
            hl10 = read_last_hand_log10(env.game)
            if hl10 > peak_l10:
                peak_l10 = hl10
        if atype == 21:
            cached_ante = -1
        if use_rs:
            if atype == 2:
                rplay.fill(0.0)
                round_start_counts = read_hand_played_counts(env.game)
            elif atype == 0 and obs_dict["global"][1] > 0.5:
                cur_c = read_hand_played_counts(env.game)
                rplay = (cur_c > round_start_counts).astype(np.float32)
            elif obs_dict["global"][1] < 0.5:
                rplay.fill(0.0)

        if term or trunc:
            bkey = getattr(env.game.blind, "key", "?") if hasattr(env.game, "blind") else "?"
            end_reason = f"{'TRUNC' if trunc else 'LOSS'}@A{env.game.ante}({bkey}) hands={env.game.hands_left} chips={env.game.chips:.2e}"
            break

    return {
        "start_ante": start_ante,
        "max_ante": max(max_ante, int(env.game.ante)),
        "peak_l10": peak_l10,
        "start_jokers": start_jokers,
        "end_jokers": [j.key for j in env.game.jokers],
        "seen_jokers": seen_jokers,
        "sells": sells,
        "swaps": swaps,
        "rerolls": rerolls,
        "end_reason": end_reason,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--snaps", default="data/archetype_snaps.json")
    ap.add_argument("--n-seeds", type=int, default=30)
    args = ap.parse_args()

    model, _ = load_model(args.ckpt)
    print(f"Loaded {args.ckpt}")

    # 1. Archetype snapshot audit
    with open(args.snaps, "r") as f:
        raw = json.load(f)
    snaps = raw["snapshots"] if isinstance(raw, dict) and "snapshots" in raw else raw
    by_stage = {}
    for s in snaps:
        st = s.get("stage", s.get("archetype", "unk"))
        by_stage.setdefault(st, []).append(s)

    print("\n=== 1. ARCHETYPE SNAPSHOT AUDIT (B2, B3, B4, B5, G2) ===")
    for stage in ["B2", "B3", "B4", "B5", "G2"]:
        items = by_stage.get(stage, [])[:3]
        if not items:
            continue
        print(f"\n--- Stage {stage} (first {len(items)} snaps) ---")
        for i, snap in enumerate(items):
            sjson = snap["snap"]
            env = BalatroGymnasiumEnv(
                adapter_factory=lambda sj=sjson: SnapshotAdapter(lambda: sj),
                reward_fn=ShapedReward(loss=0.0),
                max_steps=180,
                end_on_win=False,
            )
            res = run_episode(model, env, max_steps=180)
            print(
                f"  [{stage}#{i}] A{res['start_ante']}->A{res['max_ante']} | peak=10^{res['peak_l10']:.2f} | "
                f"jokers {len(res['start_jokers'])}->{len(res['end_jokers'])} | sells={len(res['sells'])} swaps={len(res['swaps'])} | {res['end_reason']}"
            )
            if res["sells"]:
                s_str = " ; ".join(f"s{x[0]}@A{x[1]}({x[2]}):{x[3]}(p={x[4]:.2f},V={x[5]:.1f})" for x in res["sells"][:5])
                print(f"    SELLS: {s_str}")
            if res["swaps"]:
                w_str = " ; ".join(f"s{x[0]}@A{x[1]}:{x[2]}->{x[3]}(p={x[4]:.2f})" for x in res["swaps"][:5])
                print(f"    SWAPS: {w_str}")
            print(f"    END_JOKERS: {res['end_jokers']}")

    # 2. Blind BENCHMRK
    print("\n=== 2. BLIND BENCHMRK (Endless) ===")
    env_b = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        reward_fn=ShapedReward(loss=0.0),
        max_steps=2500,
        end_on_win=False,
    )
    rb = run_episode(model, env_b, max_steps=2500, seed_str="BENCHMRK")
    print(f"  BENCHMRK: MaxAnte={rb['max_ante']} | PeakHand=10^{rb['peak_l10']:.2f} ({10**rb['peak_l10']:,.0f}) | sells={len(rb['sells'])} swaps={len(rb['swaps'])} rerolls={rb['rerolls']}")
    print(f"  End Jokers: {rb['end_jokers']}")
    if rb["swaps"]:
        print("  Swaps:", [(x[1], f"{x[2]}->{x[3]}") for x in rb["swaps"][:12]])

    # 3. 30 Untouched Promo Seeds (joker & SwapBuy audit)
    print(f"\n=== 3. PROMO[:{args.n_seeds}] JOKER & SWAP-BUY AUDIT ===")
    joker_counts = {}
    swap_from = {}
    swap_to = {}
    antes, l10s, n_swaps, n_rerolls, wins = [], [], 0, 0, 0
    for s in range(2_000_000, 2_000_000 + args.n_seeds):
        env_p = BalatroGymnasiumEnv(
            adapter_factory=DirectAdapter,
            reward_fn=ShapedReward(loss=0.0),
            max_steps=2500,
            end_on_win=False,
        )
        r = run_episode(model, env_p, max_steps=2500, seed_str=str(s))
        antes.append(r["max_ante"])
        l10s.append(r["peak_l10"])
        if r["max_ante"] >= 9:
            wins += 1
        n_swaps += len(r["swaps"])
        n_rerolls += r["rerolls"]
        for jk in r["seen_jokers"]:
            joker_counts[jk] = joker_counts.get(jk, 0) + 1
        for x in r["swaps"]:
            swap_from[x[2]] = swap_from.get(x[2], 0) + 1
            swap_to[x[3]] = swap_to.get(x[3], 0) + 1
    print(f"  MeanAnte={np.mean(antes):.2f} MaxAnte={max(antes)} BaseWins={wins}/{args.n_seeds} MeanLog10={np.mean(l10s):.2f} MaxHand=10^{max(l10s):.2f} Swaps={n_swaps} Rerolls={n_rerolls}")
    print("  Top SwapBuy TARGETS:", sorted(swap_to.items(), key=lambda x: -x[1])[:12])
    print("  Top SwapBuy DROPPED:", sorted(swap_from.items(), key=lambda x: -x[1])[:12])
    key_jokers = ["j_baron", "j_mime", "j_blueprint", "j_brainstorm", "j_hanging_chad", "j_photograph", "j_sock_and_buskin", "j_triboulet", "j_dna", "j_dusk", "j_hologram", "j_constellation", "j_steel_joker", "j_glass", "j_cavendish", "j_card_sharp"]
    print("  Key Scaling/Endless Jokers held:", {k: joker_counts.get(k, 0) for k in key_jokers if joker_counts.get(k, 0) > 0})


if __name__ == "__main__":
    main()
