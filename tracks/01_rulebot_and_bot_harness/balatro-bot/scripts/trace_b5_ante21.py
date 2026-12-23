"""Trace Ambition's deepest B5 Endless rollout (Ante 16-18 -> Ante 20-21, 10^46-10^56+)
and log EVERY SINGLE DECISION (phase, action, cards played/discarded/kept, score, dollars, jokers, deck)
for visual charting & transparent analysis!
"""
import json, math, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate import load_model_from_checkpoint, _pack_obs_dict
from src.action_pack import (
    DECK_FEAT_DIM, MAX_PACK_ACTIONS, SWAP_BUY_ATYPE, SnapshotAdapter,
    append_swap_buy_actions, compute_deck_feats, enrich_obs_row_from_game,
    pack_factored_table_row, read_hand_played_counts, read_last_hand_log10,
    step_env_with_swap_buy,
)

ATYPE_NAMES = {
    0: "PlayHand", 1: "Discard", 2: "SelectBlind", 3: "SkipBlind", 4: "CashOut",
    5: "Reroll", 6: "NextRound", 7: "SkipPack", 8: "BuyCard", 9: "SellJoker",
    10: "SellCons", 11: "UseCons", 12: "RedeemVoucher", 13: "OpenBooster",
    14: "PickPackCard", 15: "SwapJokerL", 16: "SwapJokerR", 17: "SwapHandL",
    18: "SwapHandR", 19: "SortRank", 20: "SortSuit", 21: "RerollBoss",
    22: "BuyAndUse", 23: "SwapBuyJoker",
}


def fmt_card(c):
    r = (c.rank or "?")[:1] if c.rank != "10" else "10"
    s = (c.suit or "?")[:1]
    tags = []
    if c.seal:
        tags.append(str(c.seal)[0].upper() + "S")
    if c.key and c.key != "c_base":
        tags.append(c.key.replace("m_", "")[:2].upper())
    return f"{r}{s}" + (f"[{','.join(tags)}]" if tags else "")


def run_trace(model, snap_json, deterministic=True, seed_torch=42, max_steps=260):
    torch.manual_seed(seed_torch)
    use_rs = getattr(model.cfg, "use_round_state", False)
    use_sb = getattr(model.cfg, "use_swap_buy", False)
    use_ef = getattr(model.cfg, "use_endless_feats", False)

    env = BalatroGymnasiumEnv(
        adapter_factory=lambda: SnapshotAdapter(lambda: snap_json),
        reward_fn=ShapedReward(loss=0.0),
        max_steps=max_steps,
        end_on_win=False,
    )
    obs_dict, _ = env.reset()
    obs_row = np.zeros((OBS_LEN,), dtype=np.float32)
    apack = np.zeros((MAX_PACK_ACTIONS,), dtype=np.int32)
    rplay = np.zeros((12,), dtype=np.float32)
    deckf = np.zeros((DECK_FEAT_DIM,), dtype=np.float32)
    rs_counts = np.zeros((12,), dtype=np.int32)
    cached_ante = -1
    cached_boss = 0.0

    g0 = env.game
    start_info = {
        "start_ante": int(g0.ante),
        "start_blind": getattr(g0.blind, "key", "?"),
        "start_dollars": int(g0.dollars),
        "start_hand_size": len(g0.hand),
        "start_deck_size": len(g0.deck) + len(g0.hand) + len(g0.discard_pile),
        "start_jokers": [f"{j.key}{'(Neg)' if j.edition and str(j.edition).lower()=='negative' else ''}" for j in g0.jokers],
        "start_hand": [fmt_card(c) for c in g0.hand],
    }

    events = []
    peak_l10 = 0.0
    max_ante = int(g0.ante)
    blinds_cleared = 0

    for step in range(max_steps):
        g = env.game
        ante = int(g.ante)
        if ante > max_ante:
            max_ante = ante
        _pack_obs_dict(obs_dict, obs_row)
        np.nan_to_num(obs_row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
        ca = int(round(float(obs_row[10]) * 8.0))
        if obs_row[2] > 0.5:
            cached_ante = -1
            enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=cached_boss)
        elif ca != cached_ante:
            cached_boss = enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=None)
            cached_ante = ca
        else:
            enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=cached_boss)
        if use_ef:
            compute_deck_feats(g, deckf)

        tbl = env._action_table
        k_prim = pack_factored_table_row(tbl, apack)
        k = append_swap_buy_actions(g, obs_row, apack, k_prim) if (use_sb and obs_row[3] > 0.5) else k_prim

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
            if deterministic:
                a_idx = int(logits[0].argmax().item())
            else:
                a_idx = int(torch.distributions.Categorical(logits=logits[0]).sample().item())
            prob = float(probs[a_idx].item())
            v_est = float(val[0].item())

        pw = int(apack[a_idx])
        at = (pw >> 17) & 0x3F
        ent = ((pw >> 12) & 0x1F) - 1
        phase_str = str(g.phase).split(".")[-1]
        bkey = getattr(g.blind, "key", "")
        bchips = float(getattr(g.blind, "chips", 0) or 0)
        bchips_l10 = math.log10(bchips) if bchips > 1 else 0.0
        dollars_before = int(g.dollars)
        hand_before = list(g.hand)
        jokers_before = [j.key for j in g.jokers]

        # Build human-readable detail of chosen action
        detail = ""
        fa = tbl[a_idx] if a_idx < len(tbl) else None
        if at in (0, 1) and fa is not None and fa.card_target:
            played_str = [fmt_card(hand_before[i]) for i in fa.card_target if i < len(hand_before)]
            kept_n = len(hand_before) - len(fa.card_target)
            detail = f"cards={played_str} (kept {kept_n}/{len(hand_before)} in hand)"
        elif at in (8, 22):
            sj = getattr(g, "shop_jokers", [])
            detail = sj[ent].key if 0 <= ent < len(sj) else f"shop[{ent}]"
        elif at == 9:
            detail = jokers_before[ent] if 0 <= ent < len(jokers_before) else f"j[{ent}]"
        elif at == 12:
            vs = getattr(g, "shop_vouchers", [])
            nj = len(getattr(g, "shop_jokers", []))
            vi = ent - nj
            detail = vs[vi].key if 0 <= vi < len(vs) else (vs[0].key if vs else f"v[{ent}]")
        elif at == 13:
            bs = getattr(g, "shop_boosters", [])
            nj = len(getattr(g, "shop_jokers", []))
            nv = len(getattr(g, "shop_vouchers", []))
            bi = ent - nj - nv
            detail = bs[bi].key if 0 <= bi < len(bs) else (bs[0].key if bs else f"pack[{ent}]")
        elif at == 14:
            ps = getattr(g, "pack_cards", [])
            detail = ps[ent].key if 0 <= ent < len(ps) else f"p[{ent}]"
            if fa is not None and fa.card_target:
                detail += f" on {[fmt_card(hand_before[i]) for i in fa.card_target if i < len(hand_before)]}"
        elif at == 11:
            cs = getattr(g, "consumables", [])
            detail = cs[ent].key if 0 <= ent < len(cs) else f"c[{ent}]"
        elif at == SWAP_BUY_ATYPE:
            buy_s = (pw & 0xFFF) - 1
            sj = getattr(g, "shop_jokers", [])
            jf = jokers_before[ent] if 0 <= ent < len(jokers_before) else f"j[{ent}]"
            jt = sj[buy_s].key if 0 <= buy_s < len(sj) else f"s[{buy_s}]"
            detail = f"{jf} -> {jt}"
        elif at in (15, 16):
            detail = jokers_before[ent] if 0 <= ent < len(jokers_before) else f"j[{ent}]"

        obs_dict, rew, term, trunc, info = step_env_with_swap_buy(env, a_idx, pw, k_prim)
        hl10 = 0.0
        if at == 0:
            hl10 = read_last_hand_log10(env.game)
            if hl10 > peak_l10:
                peak_l10 = hl10
            if obs_dict["global"][2] > 0.5:
                blinds_cleared += 1
        if at == 21:
            cached_ante = -1
        if use_rs:
            if at == 2:
                rplay.fill(0.0)
                rs_counts = read_hand_played_counts(env.game)
            elif at == 0 and obs_dict["global"][1] > 0.5:
                rplay = (read_hand_played_counts(env.game) > rs_counts).astype(np.float32)
            elif obs_dict["global"][1] < 0.5:
                rplay.fill(0.0)

        events.append({
            "step": step,
            "ante": ante,
            "blind": bkey,
            "blind_l10": round(bchips_l10, 2),
            "phase": phase_str,
            "action": ATYPE_NAMES.get(at, str(at)),
            "detail": detail,
            "prob": round(prob, 2),
            "value": round(v_est, 1),
            "hand_l10": round(hl10, 2),
            "dollars": int(env.game.dollars),
            "hands_left": int(env.game.hands_left),
            "hand_size": len(hand_before),
            "n_jokers": len(env.game.jokers),
            "cleared": bool(at == 0 and obs_dict["global"][2] > 0.5),
            "done": bool(term or trunc),
        })
        if term or trunc:
            break

    return {
        "start": start_info,
        "max_ante": max(max_ante, int(env.game.ante)),
        "peak_l10": round(peak_l10, 2),
        "blinds_cleared": blinds_cleared,
        "end_jokers": [j.key for j in env.game.jokers],
        "events": events,
    }


def main():
    ckpt = "runs/exp12_ambition_v84_huber_splitadv_40M/best_winrate.pt"
    model, _ = load_model_from_checkpoint(ckpt, torch.device("cpu"))
    snaps = json.load(open("data/archetype_snaps_v83.json"))
    b5 = [s for s in snaps if s["stage"] == "B5"]

    best = None
    best_meta = None
    # Scan all 16 B5 snaps greedy + a few sampled rolls to capture a real Ante 20-21 / 10^50+ run!
    for idx, item in enumerate(b5):
        tr = run_trace(model, item["snap"], deterministic=True)
        if best is None or (tr["max_ante"], tr["peak_l10"], tr["blinds_cleared"]) > (best["max_ante"], best["peak_l10"], best["blinds_cleared"]):
            best = tr
            best_meta = f"B5#{idx} (greedy, start A{item['ante']})"
    for idx in range(min(8, len(b5))):
        for sd in (1, 2, 3):
            tr = run_trace(model, b5[idx]["snap"], deterministic=False, seed_torch=100 * idx + sd)
            if (tr["max_ante"], tr["peak_l10"], tr["blinds_cleared"]) > (best["max_ante"], best["peak_l10"], best["blinds_cleared"]):
                best = tr
                best_meta = f"B5#{idx} (sampled seed={100*idx+sd}, start A{b5[idx]['ante']})"

    print(f"=== BEST TRACE: {best_meta} ===")
    print(f"Start: {json.dumps(best['start'])}")
    print(f"Result: MaxAnte={best['max_ante']} | PeakHand=10^{best['peak_l10']:.2f} | BlindsCleared={best['blinds_cleared']} | TotalSteps={len(best['events'])}")
    print(f"End Jokers: {best['end_jokers']}")
    out_p = "runs/exp12_ambition_v84_huber_splitadv_40M/best_ante21_trace.json"
    with open(out_p, "w") as f:
        json.dump({"meta": best_meta, **best}, f, indent=2)
    print(f"Saved full trace -> {out_p}\n")
    for e in best["events"]:
        sc_s = f" -> SCORE 10^{e['hand_l10']:.2f}{' [CLEARED!]' if e['cleared'] else ''}" if e["action"] == "PlayHand" else ""
        print(f"s{e['step']:3d} | A{e['ante']:2d} {e['blind']:15s} (req 10^{e['blind_l10']:5.2f}) | {e['phase']:14s} | {e['action']:13s} p={e['prob']:.2f} V={e['value']:5.1f} | ${e['dollars']:3d} | {e['detail']}{sc_s}")


if __name__ == "__main__":
    main()
