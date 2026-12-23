"""Behavioral rollout logger + counterfactual perturbation probes for Ambition-exp12.

Runs exp12 (best_winrate.pt) on 60 unseen Balatro seeds (3_000_000..3_000_059) in jackdaw
(strictly read-only), logging phase-by-phase decisions, exact PlayHand oracle ratios,
value estimates V(s), and running systematic counterfactual sweeps on real states.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

BALATRO_BOT_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
sys.path.insert(0, str(BALATRO_BOT_ROOT))

from jackdaw.engine.data import load as jd_load
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.observation import center_key_id
from jackdaw.env.rust_gym import OBS_LEN
from src.action_pack import (
    BLIND_KEY_TO_ID,
    DECK_FEAT_DIM,
    HAND_ORDER,
    MAX_PACK_ACTIONS,
    SWAP_BUY_ATYPE,
    append_swap_buy_actions,
    compute_deck_feats,
    enrich_obs_row_from_game,
    pack_action_table_row,
    read_hand_played_counts,
    step_env_with_swap_buy,
)
from src.center_meta import _ECON_JOKERS, _SCALING_MULT, _SCALING_XMULT, _XMULT_JOKERS
from src.evaluate import _pack_obs_dict, load_model_from_checkpoint

CKPT_PATH = BALATRO_BOT_ROOT / "runs" / "exp12_ambition_v84_huber_splitadv_40M" / "best_winrate.pt"
OUT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\exp12_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNSEEN_SEEDS = list(range(3_000_000, 3_000_060))  # 60 completely unseen seeds

ATYPE_NAMES = {
    0: "PlayHand", 1: "Discard", 2: "SelectBlind", 3: "SkipBlind",
    4: "CashOut", 5: "NextRound", 6: "Reroll", 7: "SortHand",
    8: "BuyCard", 9: "SellJoker", 10: "SellConsumable", 11: "UseConsumable",
    12: "RedeemVoucher", 13: "OpenBooster", 14: "PickPackCard",
    15: "SwapJokersLeft", 16: "SwapJokersRight", 17: "SwapHandLeft",
    18: "SwapHandRight", 19: "SkipPack", 22: "BuyAndUse", 23: "SwapBuyJoker",
}


def get_phase_name(obs_row: np.ndarray) -> str:
    p = int(np.argmax(obs_row[:6]))
    return ["blind_select", "selecting_hand", "round_eval", "shop", "pack_opening", "other"][p]


def _card_info_summary(game, indices):
    hand = list(game.hand)
    sel = [hand[i] for i in indices if 0 <= i < len(hand)]
    held = [hand[i] for i in range(len(hand)) if i not in set(indices)]
    held_steel = sum(1 for c in held if c.key == "m_steel")
    held_gold = sum(1 for c in held if c.key == "m_gold")
    held_blue = sum(1 for c in held if c.seal and str(c.seal).lower() == "blue")
    held_kings = sum(1 for c in held if c.rank == "King")
    sel_purple = sum(1 for c in sel if c.seal and str(c.seal).lower() == "purple")
    sel_glass = sum(1 for c in sel if c.key == "m_glass")
    sel_junk = sum(1 for c in sel if (not c.key or c.key == "c_base") and not c.seal and not c.edition and c.rank not in ("King", "Queen", "Jack", "Ace"))
    return {
        "n_sel": len(sel),
        "held_steel": held_steel,
        "held_gold": held_gold,
        "held_blue": held_blue,
        "held_kings": held_kings,
        "sel_purple": sel_purple,
        "sel_glass": sel_glass,
        "sel_junk": sel_junk,
    }


def _check_joker_order_suboptimal(game) -> bool:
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


@torch.no_grad()
def run_rollouts_and_log(model, device):
    t0 = time.perf_counter()
    centers = jd_load("centers")
    n = len(UNSEEN_SEEDS)
    envs = [
        BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=2500, end_on_win=True)
        for _ in UNSEEN_SEEDS
    ]
    obs_list = [e.reset(seed=s)[0] for e, s in zip(envs, UNSEEN_SEEDS)]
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
    rerolls_in_shop = [0] * n
    step_in_ep = [0] * n

    # Logged decisions by phase
    blind_select_logs = []
    selecting_hand_logs = []
    shop_logs = []
    pack_logs = []
    consumable_logs = []
    joker_swap_logs = []
    value_samples = []  # for V(s) feature regression

    # Saved raw tensors for counterfactual sweeps (up to 120 states per phase)
    cf_bank = {"shop": [], "selecting_hand": [], "blind_select": []}

    ep_results = {}

    while active:
        m = len(active)
        max_a = 1
        tbls = []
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
            tbls.append(tbl)
            k_prim = pack_action_table_row(tbl, apack_buf[row])
            n_prim_buf[row] = k_prim
            if obs_buf[row, 3] > 0.5:
                k = append_swap_buy_actions(envs[i].game, obs_buf[row], apack_buf[row], k_prim)
            else:
                k = k_prim
            if k > max_a:
                max_a = k

        obs_t = torch.from_numpy(obs_buf[:m]).to(device, non_blocking=True)
        ap_t = torch.from_numpy(apack_buf[:m, :max_a]).to(device, non_blocking=True)
        rp_t = torch.from_numpy(rplay_buf[:m]).to(device, non_blocking=True)
        df_t = torch.from_numpy(deckf_buf[:m]).to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, values = model(obs_t, ap_t, round_played=rp_t, deck_feats=df_t)

        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        vals = values.float().cpu().numpy()
        chosen = logits.argmax(dim=-1).cpu().numpy()

        next_active = []
        for row, i in enumerate(active):
            a_idx = int(chosen[row])
            pw = int(apack_buf[row, a_idx])
            atype = (pw >> 17) & 0x3F
            aent = ((pw >> 12) & 0x1F) - 1
            raw_low = pw & 0xFFF
            k_tot = int(np.sum((apack_buf[row, :max_a] >> 23) != 0))
            p_row = probs[row, :k_tot]
            ent = float(-np.sum(p_row * np.log(np.clip(p_row, 1e-12, 1.0))))
            top1_p = float(p_row[a_idx]) if a_idx < k_tot else 0.0
            v_est = float(vals[row])
            phase = get_phase_name(obs_buf[row])
            g = envs[i].game
            step_in_ep[i] += 1

            # Collect counterfactual bank snapshots (diverse seeds & antes)
            if phase in cf_bank and len(cf_bank[phase]) < 120 and k_tot > 1 and (step_in_ep[i] % 7 == 0):
                cf_bank[phase].append({
                    "obs": obs_buf[row].copy(),
                    "apack": apack_buf[row, :k_tot].copy(),
                    "rplay": rplay_buf[row].copy(),
                    "deckf": deckf_buf[row].copy(),
                    "ante": int(g.ante),
                    "dollars": int(g.dollars),
                })

            # Collect V(s) regression sample every 4 steps
            if step_in_ep[i] % 4 == 0:
                j_keys = [j.key for j in g.jokers]
                n_xmult = sum(1 for jk in j_keys if jk in _XMULT_JOKERS)
                n_econ = sum(1 for jk in j_keys if jk in _ECON_JOKERS)
                n_scale_m = sum(1 for jk in j_keys if jk in _SCALING_MULT or jk in _SCALING_XMULT)
                max_hl = max((int(g.hand_levels[h].level) for h in HAND_ORDER), default=1)
                value_samples.append({
                    "seed": UNSEEN_SEEDS[i],
                    "phase": phase,
                    "ante": int(g.ante),
                    "blinds_beaten": int(envs[i]._episode_blinds_beaten),
                    "dollars": int(g.dollars),
                    "n_jokers": len(j_keys),
                    "n_xmult": n_xmult,
                    "n_econ": n_econ,
                    "n_scaling": n_scale_m,
                    "max_hand_lvl": max_hl,
                    "hands_left": int(g.hands_left),
                    "discards_left": int(g.discards_left),
                    "score_ratio": float(obs_buf[row, 19]),
                    "v_est": round(v_est, 4),
                })

            # Phase-specific logging
            if phase == "blind_select" and k_tot >= 2:
                # Check if SkipBlind (3) is legal
                atypes_avail = [(int(apack_buf[row, j]) >> 17) & 0x3F for j in range(k_tot)]
                if 3 in atypes_avail:
                    pv = g.player_view(0)
                    b_on = pv.get("blind_on_deck", "")
                    tag_key = ""
                    blinds_pv = pv.get("blinds") or {}
                    if b_on in blinds_pv and isinstance(blinds_pv[b_on], dict):
                        tag_key = str(blinds_pv[b_on].get("tag_key") or blinds_pv[b_on].get("tag") or "")
                    skip_idx = atypes_avail.index(3)
                    blind_select_logs.append({
                        "seed": UNSEEN_SEEDS[i],
                        "ante": int(g.ante),
                        "blind_slot": str(b_on),
                        "tag_key": tag_key,
                        "dollars": int(g.dollars),
                        "n_jokers": len(g.jokers),
                        "chose_skip": int(atype == 3),
                        "p_skip": round(float(p_row[skip_idx]), 4),
                        "v_est": round(v_est, 4),
                    })

            elif phase == "selecting_hand" and k_tot >= 2:
                atypes_avail = np.array([(int(apack_buf[row, j]) >> 17) & 0x3F for j in range(k_tot)])
                p_play = float(p_row[atypes_avail == 0].sum())
                p_disc = float(p_row[atypes_avail == 1].sum())
                p_cons = float(p_row[atypes_avail == 11].sum())
                has_discard = bool(np.any(atypes_avail == 1))
                has_cons = bool(np.any(atypes_avail == 11))

                # Evaluate best legal PlayHand via preview_play (exact scoring oracle!)
                target_chips = float(g.blind.chips or 1.0)
                cur_chips = float(g.chips or 0.0)
                rem_chips = max(1.0, target_chips - cur_chips)
                best_sc = 0.0
                best_ht = ""
                chosen_sc = 0.0
                chosen_ht = ""
                for idx_a, fa in enumerate(tbls[row]):
                    if fa[0] == 0 and fa[2] is not None:
                        try:
                            pr = g.preview_play(list(fa[2]))
                            sc = float(pr.total)
                            if sc > best_sc:
                                best_sc = sc
                                best_ht = str(pr.hand_type)
                            if idx_a == a_idx:
                                chosen_sc = sc
                                chosen_ht = str(pr.hand_type)
                        except Exception:
                            pass

                csum = {}
                if atype in (0, 1) and a_idx < len(tbls[row]) and tbls[row][a_idx][2] is not None:
                    csum = _card_info_summary(g, list(tbls[row][a_idx][2]))

                selecting_hand_logs.append({
                    "seed": UNSEEN_SEEDS[i],
                    "ante": int(g.ante),
                    "is_boss": int(bool(g.blind.boss)),
                    "boss_key": str(g.blind.key or ""),
                    "hands_left": int(g.hands_left),
                    "discards_left": int(g.discards_left),
                    "score_ratio": round(cur_chips / target_chips, 4),
                    "best_play_rem_ratio": round(best_sc / rem_chips, 4),
                    "best_clears": int(best_sc >= rem_chips - 1e-3),
                    "best_ht": best_ht,
                    "chosen_atype": ATYPE_NAMES.get(atype, str(atype)),
                    "chosen_ht": chosen_ht,
                    "oracle_ratio": round(chosen_sc / best_sc, 4) if (atype == 0 and best_sc > 0) else -1.0,
                    "has_discard": int(has_discard),
                    "has_cons": int(has_cons),
                    "p_play": round(p_play, 4),
                    "p_disc": round(p_disc, 4),
                    "p_cons": round(p_cons, 4),
                    "entropy": round(ent, 4),
                    "v_est": round(v_est, 4),
                    **csum,
                })

            elif phase == "shop" and k_tot >= 2:
                atypes_avail = [(int(apack_buf[row, j]) >> 17) & 0x3F for j in range(k_tot)]
                # Inspect shop items
                shop_jokers = list(g.shop_jokers) if hasattr(g, "shop_jokers") else []
                shop_vouchers = list(g.shop_vouchers) if hasattr(g, "shop_vouchers") else []
                shop_boosters = list(g.shop_boosters) if hasattr(g, "shop_boosters") else []
                all_shop = shop_jokers + shop_vouchers + shop_boosters

                item_key = ""
                item_set = ""
                item_cost = 0
                sold_key = ""
                if atype in (8, 12, 13, 22) and 0 <= aent < len(all_shop):
                    it = all_shop[aent]
                    item_key = str(it.key or "")
                    item_set = str(centers.get(item_key, {}).get("set", ""))
                    item_cost = int(getattr(it, "cost", 0) or 0)
                elif atype == 9 and 0 <= aent < len(g.jokers):
                    sold_key = str(g.jokers[aent].key or "")
                elif atype == SWAP_BUY_ATYPE:
                    if 0 <= aent < len(g.jokers):
                        sold_key = str(g.jokers[aent].key or "")
                    buy_slot = raw_low - 1
                    if 0 <= buy_slot < len(all_shop):
                        it = all_shop[buy_slot]
                        item_key = str(it.key or "")
                        item_set = str(centers.get(item_key, {}).get("set", ""))
                        item_cost = int(getattr(it, "cost", 0) or 0)

                pv_shop = g.player_view(0)
                rr_cost = int(pv_shop.get("reroll_cost", 5) or 5)
                j_limit = int(round(float(obs_buf[row, 17]) * 10.0))
                can_buy_joker = any(
                    (it.key in centers and centers[it.key].get("set") == "Joker" and int(getattr(it, "cost", 99)) <= g.dollars)
                    for it in shop_jokers
                )
                can_buy_xmult = any(
                    (it.key in _XMULT_JOKERS and int(getattr(it, "cost", 99)) <= g.dollars)
                    for it in shop_jokers
                )
                can_open_pack = 13 in atypes_avail
                can_redeem_voucher = 12 in atypes_avail
                can_reroll = 6 in atypes_avail
                can_swap_buy = SWAP_BUY_ATYPE in atypes_avail

                shop_logs.append({
                    "seed": UNSEEN_SEEDS[i],
                    "ante": int(g.ante),
                    "dollars": int(g.dollars),
                    "n_jokers": len(g.jokers),
                    "joker_limit": j_limit,
                    "reroll_cost": rr_cost,
                    "rerolls_so_far": rerolls_in_shop[i],
                    "can_buy_joker": int(can_buy_joker),
                    "can_buy_xmult": int(can_buy_xmult),
                    "can_open_pack": int(can_open_pack),
                    "can_redeem_voucher": int(can_redeem_voucher),
                    "can_reroll": int(can_reroll),
                    "can_swap_buy": int(can_swap_buy),
                    "chosen_atype": ATYPE_NAMES.get(atype, str(atype)),
                    "item_key": item_key,
                    "item_set": item_set,
                    "item_cost": item_cost,
                    "sold_key": sold_key,
                    "dollars_after": int(g.dollars) - (rr_cost if atype == 6 else item_cost),
                    "top1_p": round(top1_p, 4),
                    "entropy": round(ent, 4),
                    "v_est": round(v_est, 4),
                })

                if atype == 6:
                    rerolls_in_shop[i] += 1
                elif atype == 5:
                    rerolls_in_shop[i] = 0

                if atype in (15, 16):
                    joker_swap_logs.append({
                        "seed": UNSEEN_SEEDS[i],
                        "ante": int(g.ante),
                        "jokers_before": [str(j.key) for j in g.jokers],
                        "action": ATYPE_NAMES[atype],
                        "slot": aent,
                    })

            elif phase == "pack_opening" and k_tot >= 2:
                pack_cards = list(g.pack_cards) if hasattr(g, "pack_cards") else []
                picked_key = ""
                picked_set = ""
                avail_keys = [str(c.key or "") for c in pack_cards]
                if atype == 14 and 0 <= aent < len(pack_cards):
                    picked_key = str(pack_cards[aent].key or "")
                    picked_set = str(centers.get(picked_key, {}).get("set", "PlayingCard"))
                pack_logs.append({
                    "seed": UNSEEN_SEEDS[i],
                    "ante": int(g.ante),
                    "dollars": int(g.dollars),
                    "n_jokers": len(g.jokers),
                    "chose_skip": int(atype == 19),
                    "picked_key": picked_key,
                    "picked_set": picked_set,
                    "avail_keys": avail_keys,
                    "top1_p": round(top1_p, 4),
                    "v_est": round(v_est, 4),
                })

            if atype == 11 and 0 <= aent < len(g.consumables):
                ckey = str(g.consumables[aent].key or "")
                consumable_logs.append({
                    "seed": UNSEEN_SEEDS[i],
                    "phase": phase,
                    "ante": int(g.ante),
                    "key": ckey,
                    "set": str(centers.get(ckey, {}).get("set", "")),
                    "dollars": int(g.dollars),
                })

            # Step env
            o, r, term, trunc, info = step_env_with_swap_buy(envs[i], a_idx, pw, int(n_prim_buf[row]))
            if term or trunc:
                ep_results[i] = {
                    "seed": UNSEEN_SEEDS[i],
                    "ante": int(info["balatro/ante_reached"]),
                    "blinds": int(info["balatro/rounds_beaten"]),
                    "won": bool(info["balatro/won"]),
                    "final_dollars": int(envs[i].game.dollars),
                    "final_jokers": [str(j.key) for j in envs[i].game.jokers],
                    "misordered_end": _check_joker_order_suboptimal(envs[i].game),
                    "steps": step_in_ep[i],
                }
            else:
                if atype == 21:
                    cached_ante[i] = -1
                if atype in (0, 8, 11, 14, 22, SWAP_BUY_ATYPE):
                    deckf_dirty[i] = True
                if atype == 2:
                    rplay_state[i].fill(0.0)
                    round_start_counts[i] = read_hand_played_counts(envs[i].game)
                elif atype == 0 and o["global"][1] > 0.5:
                    cur_c = read_hand_played_counts(envs[i].game)
                    rplay_state[i] = (cur_c > round_start_counts[i]).astype(np.float32)
                elif o["global"][1] < 0.5:
                    rplay_state[i].fill(0.0)
                obs_list[i] = o
                next_active.append(i)
        active = next_active

    dt = time.perf_counter() - t0
    print(f"Finished 60 unseen seeds in {dt:.1f}s!")
    wins = sum(1 for r in ep_results.values() if r["won"])
    mean_blinds = np.mean([r["blinds"] for r in ep_results.values()])
    mean_ante = np.mean([r["ante"] for r in ep_results.values()])
    misord_rate = np.mean([r["misordered_end"] for r in ep_results.values()])
    print(f"Unseen 60-seed perf: WinRate={wins}/{n} ({100*wins/n:.1f}%), MeanBlinds={mean_blinds:.2f}, MeanAnte={mean_ante:.2f}, EndMisordered={100*misord_rate:.1f}%")

    return {
        "episodes": [ep_results[i] for i in range(n)],
        "blind_select": blind_select_logs,
        "selecting_hand": selecting_hand_logs,
        "shop": shop_logs,
        "pack": pack_logs,
        "consumables": consumable_logs,
        "joker_swaps": joker_swap_logs,
        "value_samples": value_samples,
    }, cf_bank


@torch.no_grad()
def run_counterfactuals(model, cf_bank, device):
    """Run controlled counterfactual perturbation sweeps on real rollout states."""
    results = {}

    def eval_batch(obs_arr, apack_list, rplay_arr, deckf_arr):
        B = len(apack_list)
        max_a = max(len(a) for a in apack_list)
        ap_pad = np.zeros((B, max_a), dtype=np.int32)
        for i, a in enumerate(apack_list):
            ap_pad[i, :len(a)] = a
        obs_t = torch.from_numpy(obs_arr).to(device)
        ap_t = torch.from_numpy(ap_pad).to(device)
        rp_t = torch.from_numpy(rplay_arr).to(device)
        df_t = torch.from_numpy(deckf_arr).to(device)
        logits, vals = model(obs_t, ap_t, round_played=rp_t, deck_feats=df_t)
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        return probs, vals.float().cpu().numpy()

    # 1. Shop Money Sweep ($0 .. $100) — tests interest-cap ($25) discipline & reroll/buy thresholds
    shop_states = cf_bank["shop"][:100]
    money_levels = [0, 5, 10, 15, 20, 25, 30, 35, 45, 60, 100]
    money_sweep = []
    if shop_states:
        base_obs = np.stack([s["obs"] for s in shop_states])
        ap_list = [s["apack"] for s in shop_states]
        rp_arr = np.stack([s["rplay"] for s in shop_states])
        df_arr = np.stack([s["deckf"] for s in shop_states])
        for dol in money_levels:
            obs_m = base_obs.copy()
            obs_m[:, 11] = min(dol / 100.0, 1.0)
            obs_m[:, 12] = math.log2(dol + 1.0) / 10.0
            probs, vals = eval_batch(obs_m, ap_list, rp_arr, df_arr)
            p_nr, p_rr, p_buy, p_pack = [], [], [], []
            for idx, ap in enumerate(ap_list):
                ats = (ap >> 17) & 0x3F
                pr = probs[idx, :len(ap)]
                if np.any(ats == 5):
                    p_nr.append(float(pr[ats == 5].sum()))
                if np.any(ats == 6):
                    p_rr.append(float(pr[ats == 6].sum()))
                if np.any(ats == 8):
                    p_buy.append(float(pr[ats == 8].sum()))
                if np.any(ats == 13):
                    p_pack.append(float(pr[ats == 13].sum()))
            money_sweep.append({
                "dollars": dol,
                "mean_v": round(float(np.mean(vals)), 4),
                "p_next_round": round(float(np.mean(p_nr)) if p_nr else 0.0, 4),
                "p_reroll": round(float(np.mean(p_rr)) if p_rr else 0.0, 4),
                "p_buy_card": round(float(np.mean(p_buy)) if p_buy else 0.0, 4),
                "p_open_pack": round(float(np.mean(p_pack)) if p_pack else 0.0, 4),
            })
    results["shop_money_sweep"] = money_sweep

    # 2. SelectingHand: Hands Left sweep (1..4) & Discards Left sweep (0..3) & Score Progress sweep
    sh_states = [s for s in cf_bank["selecting_hand"] if np.any(((s["apack"] >> 17) & 0x3F) == 1)][:100]
    if sh_states:
        base_obs = np.stack([s["obs"] for s in sh_states])
        ap_list = [s["apack"] for s in sh_states]
        rp_arr = np.stack([s["rplay"] for s in sh_states])
        df_arr = np.stack([s["deckf"] for s in sh_states])

        hands_sweep = []
        for h_left in [1, 2, 3, 4]:
            obs_h = base_obs.copy()
            obs_h[:, 14] = h_left / 4.0
            probs, vals = eval_batch(obs_h, ap_list, rp_arr, df_arr)
            p_pl, p_di = [], []
            for idx, ap in enumerate(ap_list):
                ats = (ap >> 17) & 0x3F
                pr = probs[idx, :len(ap)]
                p_pl.append(float(pr[ats == 0].sum()))
                p_di.append(float(pr[ats == 1].sum()))
            hands_sweep.append({
                "hands_left": h_left,
                "mean_v": round(float(np.mean(vals)), 4),
                "p_play": round(float(np.mean(p_pl)), 4),
                "p_discard": round(float(np.mean(p_di)), 4),
            })
        results["hands_left_sweep"] = hands_sweep

        score_sweep = []
        for frac in [0.0, 0.25, 0.50, 0.75, 0.90, 0.98]:
            obs_s = base_obs.copy()
            obs_s[:, 19] = frac
            probs, vals = eval_batch(obs_s, ap_list, rp_arr, df_arr)
            p_pl, p_di = [], []
            for idx, ap in enumerate(ap_list):
                ats = (ap >> 17) & 0x3F
                pr = probs[idx, :len(ap)]
                p_pl.append(float(pr[ats == 0].sum()))
                p_di.append(float(pr[ats == 1].sum()))
            score_sweep.append({
                "score_frac": frac,
                "mean_v": round(float(np.mean(vals)), 4),
                "p_play": round(float(np.mean(p_pl)), 4),
                "p_discard": round(float(np.mean(p_di)), 4),
            })
        results["score_progress_sweep"] = score_sweep

    # 3. Owned Joker Injection Counterfactual on real Shop states (adding iconic Joker to open slot)
    open_slot_shop = [s for s in cf_bank["shop"] if s["obs"][609 + 1] < 4.5][:80]
    joker_cf = []
    if open_slot_shop:
        base_obs = np.stack([s["obs"] for s in open_slot_shop])
        ap_list = [s["apack"] for s in open_slot_shop]
        rp_arr = np.stack([s["rplay"] for s in open_slot_shop])
        df_arr = np.stack([s["deckf"] for s in open_slot_shop])
        _, v_base = eval_batch(base_obs, ap_list, rp_arr, df_arr)
        v_base_mean = float(np.mean(v_base))

        probe_jokers = [
            ("j_blueprint", "Blueprint", 0, 1.0, 0),
            ("j_brainstorm", "Brainstorm", 0, 1.0, 0),
            ("j_cavendish", "Cavendish (x3)", 0, 3.0, 0),
            ("j_hologram", "Hologram (x3)", 0, 3.0, 0),
            ("j_constellation", "Constellation (x2.5)", 0, 2.5, 0),
            ("j_card_sharp", "Card Sharp", 0, 1.0, 0),
            ("j_photograph", "Photograph", 0, 1.0, 0),
            ("j_hanging_chad", "Hanging Chad", 0, 1.0, 0),
            ("j_baron", "Baron", 0, 1.0, 0),
            ("j_mime", "Mime", 0, 1.0, 0),
            ("j_duo", "The Duo (x2)", 0, 2.0, 0),
            ("j_golden", "Golden Joker", 0, 1.0, 0),
            ("j_rocket", "Rocket", 0, 1.0, 0),
            ("j_joker", "Joker (+4M)", 4, 1.0, 0),
            ("j_jolly", "Jolly (+8M Pair)", 8, 1.0, 0),
            ("j_abstract", "Abstract (+12M)", 12, 1.0, 0),
            ("j_stuntman", "Stuntman (+250C)", 0, 1.0, 250),
        ]
        for jkey, jname, mult_v, xm_v, chips_v in probe_jokers:
            cid = center_key_id(jkey)
            obs_j = base_obs.copy()
            for row_i in range(len(open_slot_shop)):
                slot = int(round(obs_j[row_i, 609 + 1]))
                if slot < 5:
                    off = 355 + slot * 15
                    obs_j[row_i, off + 0] = cid / 299.0
                    obs_j[row_i, off + 1] = 3.0 / 20.0
                    obs_j[row_i, off + 10] = math.log2(mult_v + 1.0)
                    obs_j[row_i, off + 11] = xm_v
                    obs_j[row_i, off + 12] = math.log2(chips_v + 1.0)
                    obs_j[row_i, 609 + 1] = float(slot + 1)
            _, vj = eval_batch(obs_j, ap_list, rp_arr, df_arr)
            joker_cf.append({
                "key": jkey,
                "name": jname,
                "delta_v": round(float(np.mean(vj)) - v_base_mean, 4),
            })
        joker_cf.sort(key=lambda x: x["delta_v"], reverse=True)
    results["joker_injection_cf"] = joker_cf

    return results


def summarize_behavior(logs):
    summary = {}

    # 1. Blind Select
    bs = logs["blind_select"]
    skip_rate = float(np.mean([r["chose_skip"] for r in bs])) if bs else 0.0
    by_ante = {}
    for a in sorted(set(r["ante"] for r in bs)):
        sub = [r for r in bs if r["ante"] == a]
        by_ante[str(a)] = {"n": len(sub), "skip_rate": round(float(np.mean([r["chose_skip"] for r in sub])), 4)}
    by_tag = {}
    for t in sorted(set(r["tag_key"] for r in bs)):
        sub = [r for r in bs if r["tag_key"] == t]
        if len(sub) >= 3:
            by_tag[t or "unknown"] = {
                "n": len(sub),
                "skip_rate": round(float(np.mean([r["chose_skip"] for r in sub])), 4),
                "mean_p_skip": round(float(np.mean([r["p_skip"] for r in sub])), 4),
            }
    summary["blind_select"] = {
        "n_decisions": len(bs),
        "overall_skip_rate": round(skip_rate, 4),
        "by_ante": by_ante,
        "by_tag": dict(sorted(by_tag.items(), key=lambda x: x[1]["skip_rate"], reverse=True)),
    }

    # 2. Selecting Hand
    sh = logs["selecting_hand"]
    at_cnt = Counter(r["chosen_atype"] for r in sh)
    plays = [r for r in sh if r["chosen_atype"] == "PlayHand"]
    discs = [r for r in sh if r["chosen_atype"] == "Discard"]
    oracle_ratios = [r["oracle_ratio"] for r in plays if r["oracle_ratio"] >= 0]
    exact_opt = sum(1 for x in oracle_ratios if x >= 0.999)
    near_opt = sum(1 for x in oracle_ratios if x >= 0.95)

    # Play vs Discard conditioned on best_clears and hands_left
    pvd_sub = [r for r in sh if r["has_discard"] == 1 and r["chosen_atype"] in ("PlayHand", "Discard")]
    clear_yes = [r for r in pvd_sub if r["best_clears"] == 1]
    clear_no = [r for r in pvd_sub if r["best_clears"] == 0]

    # Hand type distribution
    ht_cnt = Counter(r["chosen_ht"] for r in plays if r["chosen_ht"])

    summary["selecting_hand"] = {
        "n_decisions": len(sh),
        "action_counts": dict(at_cnt),
        "play_oracle_mean_ratio": round(float(np.mean(oracle_ratios)), 4) if oracle_ratios else 0.0,
        "play_exact_opt_rate": round(exact_opt / max(1, len(oracle_ratios)), 4),
        "play_near_opt_95_rate": round(near_opt / max(1, len(oracle_ratios)), 4),
        "when_best_clears_play_rate": round(float(np.mean([r["chosen_atype"] == "PlayHand" for r in clear_yes])), 4) if clear_yes else 0.0,
        "when_best_clears_n": len(clear_yes),
        "when_not_clears_discard_rate": round(float(np.mean([r["chosen_atype"] == "Discard" for r in clear_no])), 4) if clear_no else 0.0,
        "when_not_clears_n": len(clear_no),
        "mean_cards_discarded": round(float(np.mean([r.get("n_sel", 0) for r in discs])), 2) if discs else 0.0,
        "mean_cards_played": round(float(np.mean([r.get("n_sel", 0) for r in plays])), 2) if plays else 0.0,
        "played_hand_types": dict(ht_cnt.most_common()),
    }

    # 3. Shop
    sp = logs["shop"]
    sp_at = Counter(r["chosen_atype"] for r in sp)
    rerolls = [r for r in sp if r["chosen_atype"] == "Reroll"]
    buys = [r for r in sp if r["chosen_atype"] in ("BuyCard", "BuyAndUse", "SwapBuyJoker")]
    packs_opened = [r for r in sp if r["chosen_atype"] == "OpenBooster"]
    vouchers_bought = [r for r in sp if r["chosen_atype"] == "RedeemVoucher"]
    next_rounds = [r for r in sp if r["chosen_atype"] == "NextRound"]

    # Interest cap discipline: fraction of Rerolls that keep dollars_after >= 25
    rr_keep_25 = float(np.mean([r["dollars_after"] >= 25 for r in rerolls])) if rerolls else 0.0
    rr_median_dol = float(np.median([r["dollars"] for r in rerolls])) if rerolls else 0.0
    nr_median_dol = float(np.median([r["dollars"] for r in next_rounds])) if next_rounds else 0.0

    # Voucher buy rate when available
    v_avail = [r for r in sp if r["can_redeem_voucher"] == 1]
    v_rate = float(np.mean([r["chosen_atype"] == "RedeemVoucher" for r in v_avail])) if v_avail else 0.0

    # Top bought items by set
    bought_jokers = Counter(r["item_key"] for r in buys if r["item_set"] == "Joker")
    bought_planets = Counter(r["item_key"] for r in buys if r["item_set"] == "Planet")
    bought_tarots = Counter(r["item_key"] for r in buys if r["item_set"] == "Tarot")
    opened_packs = Counter(r["item_key"] for r in packs_opened)
    redeemed_vouchers = Counter(r["item_key"] for r in vouchers_bought)
    sold_jokers = Counter(r["sold_key"] for r in sp if r["sold_key"])

    summary["shop"] = {
        "n_decisions": len(sp),
        "action_counts": dict(sp_at),
        "reroll_median_dollars": rr_median_dol,
        "reroll_keeps_25_cap_rate": round(rr_keep_25, 4),
        "next_round_median_dollars": nr_median_dol,
        "voucher_buy_rate_when_avail": round(v_rate, 4),
        "top_bought_jokers": dict(bought_jokers.most_common(15)),
        "top_bought_planets": dict(bought_planets.most_common(10)),
        "top_bought_tarots": dict(bought_tarots.most_common(10)),
        "top_opened_packs": dict(opened_packs.most_common(10)),
        "top_redeemed_vouchers": dict(redeemed_vouchers.most_common(10)),
        "top_sold_jokers": dict(sold_jokers.most_common(10)),
    }

    # 4. Pack opening
    pk = logs["pack"]
    pk_skip = float(np.mean([r["chose_skip"] for r in pk])) if pk else 0.0
    pk_sets = Counter(r["picked_set"] for r in pk if not r["chose_skip"])
    pk_keys = Counter(r["picked_key"] for r in pk if not r["chose_skip"] and r["picked_key"])
    summary["pack"] = {
        "n_decisions": len(pk),
        "skip_rate": round(pk_skip, 4),
        "picked_sets": dict(pk_sets.most_common()),
        "top_picked_keys": dict(pk_keys.most_common(15)),
    }

    # 5. Value function linear R^2 & standardized feature weights
    vs = logs["value_samples"]
    if len(vs) > 50:
        feats = ["ante", "blinds_beaten", "dollars", "n_jokers", "n_xmult", "n_econ", "n_scaling", "max_hand_lvl", "hands_left", "score_ratio"]
        X = np.array([[r[f] for f in feats] for r in vs], dtype=np.float64)
        y = np.array([r["v_est"] for r in vs], dtype=np.float64)
        X_mean, X_std = X.mean(axis=0), X.std(axis=0) + 1e-8
        Xn = (X - X_mean) / X_std
        Xb = np.column_stack([np.ones(len(Xn)), Xn])
        coef, _, _, _ = np.linalg.lstsq(Xb, y, rcond=None)
        pred = Xb @ coef
        r2 = 1.0 - float(np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
        summary["value_regression"] = {
            "n_samples": len(vs),
            "r2_linear": round(r2, 4),
            "std_betas": {f: round(float(c), 4) for f, c in zip(feats, coef[1:])},
            "correlations": {f: round(float(np.corrcoef(X[:, idx], y)[0, 1]), 4) for idx, f in enumerate(feats)},
        }

    return summary


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(str(CKPT_PATH), device)
    model.eval()

    logs, cf_bank = run_rollouts_and_log(model, device)
    summary = summarize_behavior(logs)
    cf_results = run_counterfactuals(model, cf_bank, device)

    with open(OUT_DIR / "phase_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_DIR / "counterfactuals.json", "w", encoding="utf-8") as f:
        json.dump(cf_results, f, indent=2)
    with open(OUT_DIR / "rollout_decisions.json", "w", encoding="utf-8") as f:
        json.dump(logs, f)

    print("\n=== BEHAVIORAL SUMMARY ===")
    print("BlindSelect:", json.dumps(summary["blind_select"]["overall_skip_rate"]), "by_ante:", summary["blind_select"]["by_ante"])
    print("SelectingHand:", json.dumps(summary["selecting_hand"], indent=2))
    print("Shop reroll median $:", summary["shop"]["reroll_median_dollars"], "keeps $25:", summary["shop"]["reroll_keeps_25_cap_rate"])
    print("Shop actions:", summary["shop"]["action_counts"])
    print("Pack skip rate:", summary["pack"]["skip_rate"])
    print("Value R^2:", summary["value_regression"]["r2_linear"], "std betas:", summary["value_regression"]["std_betas"])
    print("\n=== COUNTERFACTUAL MONEY SWEEP ===")
    for row in cf_results["shop_money_sweep"]:
        print(f"  ${row['dollars']:3d}: V={row['mean_v']:6.3f}  P(Next)={row['p_next_round']:.3f}  P(Reroll)={row['p_reroll']:.3f}  P(Buy)={row['p_buy_card']:.3f}  P(Pack)={row['p_open_pack']:.3f}")
    print("\n=== COUNTERFACTUAL JOKER INJECTION ΔV ===")
    for row in cf_results["joker_injection_cf"][:12]:
        print(f"  {row['name']:22s}: dV={row['delta_v']:+.4f}")


if __name__ == "__main__":
    main()
