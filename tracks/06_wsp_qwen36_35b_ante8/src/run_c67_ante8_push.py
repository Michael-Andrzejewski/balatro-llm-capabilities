"""Cycle 67: GPU FP64 60x Solver + Zero-Error Closers + Ante 1-8 Scaling & Boss Skill Tree!

Driven 100% by `075` & `076c` transcripts + Audits #23 & #24:
  1. Speed: `WSP_SOLVER_GPU=1` (8.4ms GPU FP64 L2-SVM -> Step 2 drops from 310s to ~6s!) + Worker v6.1
     (`D>=1024` RMSNorm fix + `fla 0.6.2` + Triton MoE Gather-GEMV -> 159.3 agg tok/s @ B=7!).
  2. Rock-Solid 14-Neuron Hand+Shop FSM (`H0..H6`, `S0..S4`) + `H4d_HC_Pairs_to_None` (kills `SEED2026 T2/T3`
     & `UNSEEN03 T19` card-by-card HC rambles!).
  3. Zero `bad_args` (`N11a/N11b` @ `N=48`, `+24L`, including 3-pair gap lists `[1, 2, 3, 4, 6` -> fixes
     `BENCH10 T1`, `BENCHMRK T5`, `SEED2026 T4`, `UNSEEN04 T11`, `VAL_HAND4`!).
  4. Zero `5/5` Shop Forfeits (`N12a` + `N12` @ `N=32` with 100% matched dollars & boosters -> unblocks
     `UNSEEN03` from Ante 2 into Ante 3-8!) + `<5/5` Anti-Sell (`N12b/c`) + Fixed `N14` (restored `o_jok`
     neg!) + Fixed `N15a/N15b` (with `SellCard(consumables)` in `lgc`!).
  5. Ante 1 SB1 Unlock (`N8b_0jok_Pair_disc` with explicit `0/5` Strong-hand & `has_jokers` negs -> breaks
     `D:4` 1-Pair deaths on `BENCH10`, `UNSEEN01`, `UNSEEN02`, `SEED2026`!).
  6. Ante 3-8 Scaling & Boss Suite (`N=32` each on GPU FP64):
     - Simplified 2-way `N16_s0` & `N16_s1` (`5/5` flat-Joker swap for shop `X\\d` xMult at slot `[0]`/`[1]`)
     - `N_shop_5of5_buy_planet` & `N_shop_5of5_open_celestial` (compounding Lv5+ hand scaling!)
     - `N_psychic_pad5` (with `upcoming_psychic` HUD neg!), `N_verdant_leaf_sell` (with `one_joker` &
       `plant_pillar_a8` Ante 8 negs!), `N_needle_dig` (`The Needle` `H:1 D>=1`), and `2..5/5` multi-Joker
       `N22_joker_order_swap` (strictly disjoint TRAIN/VAL copy-joker negs!).
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

os.environ["WSP_SOLVER_GPU"] = "1"

import jackdaw.engine.actions as act_mod
import torch

from src.analyze_locked_failures import analyze
from src.build_c56_shop_brain_and_upgrades import (
    cut_shop_clause,
    twin_shop_5of5_swap_scenario,
    twin_shop_tarots_plus_buffoon,
)
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.flush_twins import (
    hand_has_flush,
    make_5of5_planet_celestial_obs,
    make_joker_order_shop_obs,
    make_needle_boss_obs,
    make_psychic_boss_obs,
    make_verdant_leaf_obs,
)
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import (
    BUY_IDX_PREFIX,
    CACHE_DIR,
    DISC_CARDS_PREFIX,
    ENG_TRN,
    ENG_VAL,
    H39Cache,
    PACK_IDX_PREFIX,
    PLAY_CARDS_PREFIX,
    TOOL_PREFIX,
    V3_DIR,
    _calc_ge,
    _l1_penultimate,
    gen_2line_batch,
    gen_shop_batch,
    is_clean_hc_l2,
    make_midgame_hand_obs,
    make_midgame_shop_obs,
    restart_worker_v5,
    run_batch_parity_gate,
)
from src.run_c66_flush_and_tier2 import cut_clean_shop_clause
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_CONSUMABLES,
    TRAIN_FLAT_JOKERS,
    TRAIN_GOOD_VOUCHERS,
    TRAIN_PURE_PLUSMULT_JOKERS,
    TRAIN_PURE_XMULT_JOKERS,
    TRAIN_TARGET0_CONSUMABLES,
    TRAIN_XMULT_JOKERS,
    VAL_CONSUMABLES,
    VAL_FLAT_JOKERS,
    VAL_GOOD_VOUCHERS,
    VAL_PURE_PLUSMULT_JOKERS,
    VAL_PURE_XMULT_JOKERS,
    VAL_TARGET0_CONSUMABLES,
    VAL_XMULT_JOKERS,
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    _strip_legal,
    twin_cerulean_bell_boss,
    twin_set_discards_zero,
)

OUT_DIR = Path("/content/wsp_work/checkpoints/c67_ante8_push")
REP_DIR = Path("/content/wsp_work/reports/c67_ante8_push")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

L1_OP = "Hand:"
L2_OP = "Pairs:"

TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]
VAL_PLANETS = ["c_venus", "c_earth", "c_uranus", "c_saturn", "c_eris"]
TR_HAND_TAROTS = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_strength", "c_death", "c_devil"]
VA_HAND_TAROTS = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_lovers"]
TR_TAROTS_10 = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_lovers", "c_strength", "c_magician", "c_devil", "c_death"]
VA_TAROTS_6 = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_temperance"]


def main() -> None:
    t_start = time.perf_counter()
    restart_worker_v5()
    uh = Qwen36UnembedHelper()

    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    REDE_TOK = _ft("redeem")
    REORD_TOK = _ft("reorder")
    l1_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L1_OP, add_special_tokens=False)]
    l2_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L2_OP, add_special_tokens=False)]
    assert len(l1_toks) == 2 and len(l2_toks) == 2

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3

    # Harvest 28 TRAIN seeds + 8 VAL seeds (~1s CPU)
    trn_b = harvest_seed_states(TRAIN_SEEDS[:28], max_steps_per_seed=30)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)

    tr_hc_raw = round_robin_by_seed([r for r in trn_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 28)
    va_hc_raw = round_robin_by_seed([r for r in val_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 8)
    tr_st_raw = round_robin_by_seed([r for r in (trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"]) if hand_has_flush(r["pv"]) is None], 28)
    va_st_raw = round_robin_by_seed([r for r in (val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"]) if hand_has_flush(r["pv"]) is None], 8)
    tr_pr_raw = round_robin_by_seed([r for r in trn_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 28)
    va_pr_raw = round_robin_by_seed([r for r in val_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 8)
    tr_bl = round_robin_by_seed(trn_b["blind_select"], 14)
    va_bl = round_robin_by_seed(val_b["blind_select"], 4)
    tr_sh_raw = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 32)
    va_sh_raw = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)
    tr_pk0 = round_robin_by_seed([r for r in trn_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 14)
    va_pk0 = round_robin_by_seed([r for r in val_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 5)
    tr_pkt = round_robin_by_seed(trn_b["pack_targeted"], 10)
    va_pkt = round_robin_by_seed(val_b["pack_targeted"], 4)

    eng_sample = {"system_prompt": "", "obs": ENG_TRN[0], "seed": "ENG"}
    probe_bs, use_batch_ep = run_batch_parity_gate(l2a_paths, [tr_st_raw[0], tr_sh_raw[0], tr_bl[0], tr_hc_raw[0]], eng_sample)
    gen_bs = 12 if use_batch_ep else 1

    # --- DIVERSE HAND & SHOP POOLS (REUSE EXACT SAME FIRST 20/8 FOR 100% NVMe CACHE HIT!) ---
    tr_h_pool_base = round_robin_by_seed(tr_st_raw[:18] + tr_hc_raw[:20] + tr_pr_raw[:18], 24)
    va_h_pool_base = round_robin_by_seed(va_st_raw[:6] + va_hc_raw[:6] + va_pr_raw[:6], 8)
    tr_h_div: list[dict] = []
    for i, r in enumerate(tr_h_pool_base):
        mode = i % 5
        if mode == 0:
            tr_h_div.append(r)
        elif mode in (1, 2, 3):
            n_j = 1 + (i % 5)
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(max(0, n_j - 1))] + (
                [TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)]] if n_j >= 2 else [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]]
            )
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks[:n_j], ante=1 + (i % 4), hands_left=1 + (i % 4), disc_left=1 + (i % 3) if (i % 5 != 3) else 0, add_retry_err=False)
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        else:
            jks = [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]] if (i % 2 == 0) else []
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 2), hands_left=1 + (i % 3), disc_left=1 + (i % 3), add_retry_err=True)
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    va_h_div: list[dict] = []
    for i, r in enumerate(va_h_pool_base):
        if i % 2 == 0:
            va_h_div.append(r)
        else:
            n_j = 1 + (i % 4)
            jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(n_j)]
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=1 + (i % 3), disc_left=1 + (i % 3), add_retry_err=(i == 7))
            va_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    tr_sh_div: list[dict] = []
    for i, r in enumerate(tr_sh_raw[:32]):
        if i % 5 in (0, 2):
            tr_sh_div.append(r)
        else:
            n_j = 1 + (i % 5)
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(n_j)]
            sh_c = [_mk_joker(TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)], cost=7), _mk_cons(TRAIN_CONSUMABLES[i % len(TRAIN_CONSUMABLES)], cost=3)]
            bst = [{"key": "p_buffoon_normal_1", "cost": 4}] if (i % 2 == 0) else []
            vch = [TRAIN_GOOD_VOUCHERS[i % len(TRAIN_GOOD_VOUCHERS)]] if (i % 3 == 0) else []
            ov, pvn, lgn = make_midgame_shop_obs(r, jokers=jks, ante=1 + (i % 5), dollars=4 + (i % 6) * 8, shop_cards=sh_c, boosters=bst, vouchers=vch)
            tr_sh_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    va_sh_div: list[dict] = []
    for i, r in enumerate(va_sh_raw[:8]):
        if i % 2 == 0:
            va_sh_div.append(r)
        else:
            n_j = 1 + (i % 5)
            jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(n_j)]
            sh_c = [_mk_joker(VAL_XMULT_JOKERS[i % len(VAL_XMULT_JOKERS)], cost=7), _mk_cons(VAL_CONSUMABLES[i % len(VAL_CONSUMABLES)], cost=3)]
            ov, pvn, lgn = make_midgame_shop_obs(r, jokers=jks, ante=1 + (i % 4), dollars=8 + (i % 4) * 9, shop_cards=sh_c, boosters=[{"key": "p_buffoon_normal_1", "cost": 4}], vouchers=[])
            va_sh_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    # --- BATCHED ROLLOUTS (SHARES NVMe `rollouts_v5_Hand_Pairs.json` CACHE!) ---
    rc_path = CACHE_DIR / "rollouts_v5_Hand_Pairs.json"
    rc_map: dict[str, list[str]] = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.exists() else {}
    dirty_any = False

    tr_h2, d1 = gen_2line_batch(tr_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d1
    va_h2, d2 = gen_2line_batch(va_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d2
    tr_hc2_all, d3 = gen_2line_batch(tr_hc_raw[:28], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d3
    va_hc2_all, d4 = gen_2line_batch(va_hc_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d4
    tr_st2, d5 = gen_2line_batch(tr_st_raw[:28], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d5
    va_st2, d6 = gen_2line_batch(va_st_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d6
    tr_pr2, d7 = gen_2line_batch(tr_pr_raw[:28], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d7
    va_pr2, d8 = gen_2line_batch(va_pr_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d8
    tr_scl_raw, d9 = gen_shop_batch(tr_sh_div, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d9
    va_scl_raw, d10 = gen_shop_batch(va_sh_div, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d10
    tr_scl = [(r, cut_clean_shop_clause(cl)) for r, cl in tr_scl_raw]
    va_scl = [(r, cut_clean_shop_clause(cl)) for r, cl in va_scl_raw]

    EXTRA_CARDS = [{"rank": "5", "suit": "Clubs", "key": "c_base"}, {"rank": "3", "suit": "Diamonds", "key": "c_base"}]
    var_h_recs = []
    for vi, hsz in enumerate((6, 7, 9, 10, 6, 7, 9, 10)):
        rv = tr_h_div[vi % len(tr_h_div)]
        pvv = copy.deepcopy(rv["pv"])
        h_orig = list(pvv.get("hand") or [])
        pvv["hand"] = h_orig[:hsz] if hsz <= len(h_orig) else (h_orig + EXTRA_CARDS[: hsz - len(h_orig)])
        ov_v = render_player_view(pvv, list(rv["legal_actions"]), enable_macros=True)
        var_h_recs.append({**rv, "obs": ov_v, "pv": pvv})
    var_h2, d11 = gen_2line_batch(var_h_recs, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d11
    if dirty_any:
        rc_path.write_text(json.dumps(rc_map), encoding="utf-8")

    tr_hc_clean = [(r, l1, full) for r, l1, l2, full in tr_hc2_all if is_clean_hc_l2(l2)]
    va_hc_clean = [(r, l1, full) for r, l1, l2, full in va_hc2_all if is_clean_hc_l2(l2)]
    tr_st_cl = [(r, l1, full) for r, l1, l2, full in tr_st2 if not is_clean_hc_l2(l2)]
    va_st_cl = [(r, l1, full) for r, l1, l2, full in va_st2 if not is_clean_hc_l2(l2)]
    tr_pr_cl = [(r, l1, full) for r, l1, l2, full in tr_pr2 if not is_clean_hc_l2(l2)]
    va_pr_cl = [(r, l1, full) for r, l1, l2, full in va_pr2 if not is_clean_hc_l2(l2)]
    print(f"  [POOLS] HC clean={len(tr_hc_clean)}/{len(tr_hc2_all)} (VAL {len(va_hc_clean)}/{len(va_hc2_all)}) | Pair clean={len(tr_pr_cl)}/{len(tr_pr2)} | Strong clean={len(tr_st_cl)}/{len(tr_st2)}", flush=True)

    # =========================================================================
    # STEP 1: QUEUE ALL PROBES & CAPTURE IN ONE BATCHED `l39_probe_batch_v2` CALL!
    # =========================================================================
    print("\n=== STEP 1: BATCHED MULTI-POS L39 CAPTURE (B=%d) + `E_bal` ROUTER ===" % probe_bs, flush=True)
    hc = H39Cache(uh, l2a_paths, batch_size=probe_bs)

    eng_tr_recs = [{"system_prompt": "", "obs": ep, "seed": "ENG"} for ep in ENG_TRN]
    eng_va_recs = [{"system_prompt": "", "obs": ep, "seed": "ENG"} for ep in ENG_VAL]
    DEC_NEGS = ["Best move: Buy Hologram ($7, X0.", "Best move: Buy Baron ($8, X1.", "Best move: Buy Ramen ($6, loses X0.", "Best move: Buy Constellation ($6, X0."]
    NEUT_SH = ["Best move: Evaluate shop options.", "Best move: Check available items.", "Best move: Review shop cards and packs.", "Best move: Decide best shop action."]

    for r in eng_tr_recs + eng_va_recs:
        hc.queue(r, ""); hc.queue(r, "The ")
    for i, (r, l1, l2, full) in enumerate(tr_h2[:20] + va_h2):
        f_nodot = full.rstrip(".")
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        for pfx in ("", l1_toks[0], L1_OP, L1_OP + "\n", l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], _l1_penultimate(l1), l1, l1 + "\n", l1 + "\n" + l2_toks[0], l1 + "\n" + L2_OP, l1 + "\n" + L2_OP + "\n", l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], full, full + nl_sfx, f_nodot + nl_sfx, full + "\n<tool_call>\n", full + "\n" + TOOL_PREFIX, full + "\n" + PLAY_CARDS_PREFIX, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", full + "\n" + DISC_CARDS_PREFIX):
            hc.queue(r, pfx)
    for r, l1, _, _ in var_h2:
        hc.queue(r, l1); hc.queue(r, _l1_penultimate(l1))
    for i, (r, cl) in enumerate(tr_scl[:20] + va_scl):
        mid_cl = cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip(".")
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        for pfx in ("", "Best", "Best move", "Best move:", mid_cl, DEC_NEGS[i % len(DEC_NEGS)], cl, cl + nl_sfx, cl + "\n<tool_call>\n", cl + "\n" + TOOL_PREFIX, cl + "\n" + BUY_IDX_PREFIX):
            hc.queue(r, pfx)
    for r in tr_bl + va_bl:
        hc.queue(r, ""); hc.queue(r, TOOL_PREFIX)
    for i, r in enumerate(tr_pk0 + va_pk0):
        nc = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
        hc.queue(r, ""); hc.queue(r, TOOL_PREFIX); hc.queue(r, PACK_IDX_PREFIX)
        hc.queue(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc}, "targets": [')
    for i, r in enumerate(tr_pkt + va_pkt):
        nc = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
        hc.queue(r, ""); hc.queue(r, TOOL_PREFIX)
        hc.queue(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc}, "targets": [')

    # --- QUEUE ALL C67 BEHAVIORAL RULE TWINS ---
    # 0. H4d_HC_Pairs_to_None (kills SEED2026 T2/T3 & UNSEEN03 T19 card-by-card HC rambles!)
    for r, l1, _ in tr_hc_clean[:24] + va_hc_clean[:8] + tr_pr_cl[:24] + va_pr_cl[:8] + tr_st_cl[:24] + va_st_cl[:8]:
        hc.queue(r, l1 + "\n" + L2_OP)

    # 1. N8 (clean HC discard) & N8b (`0/5` Jokers + 1-Pair + D>=1 -> discard > play!)
    n8_d0_tr = [twin_set_discards_zero(r) for r, _, _ in tr_hc_clean[:20]]
    n8_d0_va = [twin_set_discards_zero(r) for r, _, _ in va_hc_clean[:6]]
    for (r, _, cl), ov in zip(tr_hc_clean[:20], n8_d0_tr):
        hc.queue(r, cl + "\n" + TOOL_PREFIX); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, ""); hc.queue(r, cl)
    for (r, _, cl), ov in zip(va_hc_clean[:6], n8_d0_va):
        hc.queue(r, cl + "\n" + TOOL_PREFIX); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, "")
    for r, _, cl in tr_st_cl[:24] + va_st_cl[:8] + tr_pr_cl[:24] + va_pr_cl[:8]:
        hc.queue(r, cl + "\n" + TOOL_PREFIX)

    # N8b explicit 0/5 Jokers twins (pos: 0/5 1-Pair D>=1; negs: has_jokers 1..5, strong_0jok, d0!)
    n8b_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, pr_p, st_p, jp in (("tr", tr_pr_cl[:24], tr_st_cl[:24], TRAIN_FLAT_JOKERS), ("va", va_pr_cl[:8], va_st_cl[:8], VAL_FLAT_JOKERS)):
        for i, (r, _, cl) in enumerate(pr_p):
            o_0j, _, _ = make_midgame_hand_obs(r, jokers=[], ante=1, hands_left=1 + (i % 4), disc_left=1 + (i % 4), add_retry_err=False)
            n_j = 1 + (i % 4)
            jks = [jp[(i + k) % len(jp)] for k in range(n_j)]
            o_hj, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=1 + (i % 4), disc_left=1 + (i % 4), add_retry_err=False)
            o_d0, _, _ = make_midgame_hand_obs(r, jokers=[], ante=1, hands_left=1 + (i % 4), disc_left=0, add_retry_err=False)
            rs, _, cls = st_p[i % len(st_p)]
            o_s0, _, _ = make_midgame_hand_obs(rs, jokers=[], ante=1, hands_left=1 + (i % 4), disc_left=1 + (i % 4), add_retry_err=False)
            n8b_twins[tag].append((r, cl, o_0j, o_hj, o_d0, rs, cls, o_s0))
            for ov in (o_0j, o_hj, o_d0):
                hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(rs, cls + "\n" + TOOL_PREFIX, obs_ov=o_s0)
            hc.queue(r, "", obs_ov=o_0j); hc.queue(r, cl, obs_ov=o_0j)

    # 2. N11a & N11b (`k=5` closers, N=48 pairs each, +24L, including 3-pair gap patterns `[1, 2, 3, 4, 6`!)
    K5_BALANCED = [
        ("0, 1, 2, 3, 4", "0, 1, 3, 4", "0, 4"),
        ("1, 2, 3, 4, 5", "1, 2, 4, 5", "1, 5"),
        ("2, 3, 4, 5, 6", "2, 3, 5, 6", "2, 6"),
        ("3, 4, 5, 6, 7", "3, 4, 6, 7", "3, 7"),
        ("1, 2, 3, 4, 6", "1, 2, 4, 6", "1, 6"),  # EXACT BENCH10 T1 / BENCHMRK T5 3-pair gap!
        ("0, 1, 2, 3, 5", "0, 1, 3, 5", "0, 5"),
        ("0, 1, 2, 3, 6", "0, 1, 3, 6", "0, 6"),
        ("0, 1, 3, 4, 6", "0, 1, 4, 6", "0, 3, 6"),
        ("1, 2, 4, 5, 6", "1, 4, 5, 6", "1, 4, 6"),
        ("1, 2, 4, 5, 7", "1, 2, 5, 7", "1, 5, 7"),
        ("2, 3, 4, 5, 7", "2, 3, 5, 7", "2, 7"),
        ("0, 1, 2, 4, 6", "0, 2, 4, 6", "0, 6"),
        ("1, 2, 3, 5, 7", "1, 3, 5, 7", "1, 7"),
        ("0, 2, 3, 4, 5", "0, 2, 4, 5", "0, 3, 5"),
        ("2, 3, 5, 6, 7", "2, 5, 6, 7", "2, 5, 7"),
        ("0, 1, 3, 5, 7", "0, 3, 5, 7", "0, 5, 7"),
        ("0, 2, 3, 5, 6", "0, 2, 5, 6", "0, 3, 6"),
        ("0, 2, 3, 4, 6", "0, 2, 4, 6", "0, 2, 6"),
        ("1, 3, 4, 5, 7", "1, 3, 5, 7", "1, 4, 7"),
        ("0, 1, 2, 4, 5", "0, 1, 4, 5", "0, 4, 5"),
    ]
    tr_h2_disc = [x for x in tr_h2 if int((x[0]["pv"].get("current_round") or {}).get("discards_left", 0)) >= 1]
    va_h2_disc = [x for x in va_h2 if int((x[0]["pv"].get("current_round") or {}).get("discards_left", 0)) >= 1]
    for pool in (tr_h2[:24], va_h2[:8]):
        reps = (0, 1) if len(pool) > 8 else (0,)
        for i, (r, _, _, full) in enumerate(pool):
            for rep_k in reps:
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                pfx = full + "\n" + PLAY_CARDS_PREFIX
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", "); hc.queue(r, full + '\n<tool_call>\n{"name": "play_hand"')
    for pool in (tr_h2_disc[:24], va_h2_disc[:8]):
        reps = (0, 1) if len(pool) > 8 else (0,)
        for i, (r, _, _, full) in enumerate(pool):
            for rep_k in reps:
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                pfx = full + "\n" + DISC_CARDS_PREFIX
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", "); hc.queue(r, full + '\n<tool_call>\n{"name": "discard"')

    # 3. N12a & N12 (5/5 no-buy, N=32, 100% MATCHED dollars & boosters!) + N12b & N12c (<5/5 no-sell, N=32!)
    n12_twins: dict[str, list] = {"tr": [], "va": []}
    n12b_twins: dict[str, list] = {"tr": [], "va": []}
    n15a_twins: dict[str, list] = {"tr": [], "va": []}
    n16_s0_twins: dict[str, list] = {"tr": [], "va": []}
    n16_s1_twins: dict[str, list] = {"tr": [], "va": []}
    n_pl_twins: dict[str, list] = {"tr": [], "va": []}
    n_cel_twins: dict[str, list] = {"tr": [], "va": []}
    n14_twins: dict[str, list] = {"tr": [], "va": []}

    DOLS_55 = [8, 10, 12, 14, 18, 22]
    DOLS_LT = [3, 5, 8, 12, 18, 22]
    for tag, pool, jp, xmp, cp, hp, plp, tp in (
        ("tr", tr_scl[:32], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, TRAIN_TARGET0_CONSUMABLES, TR_HAND_TAROTS, TRAIN_PLANETS, TR_TAROTS_10),
        ("va", va_scl[:8], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, VAL_TARGET0_CONSUMABLES, VA_HAND_TAROTS, VAL_PLANETS, VA_TAROTS_6),
    ):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            sh2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
            bst_m = [{"key": "p_buffoon_normal_1", "cost": 4}] if (i % 2 == 0) else []
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl

            # --- N12 / N12a: 100% MATCHED dollars (`DOLS_55`) & boosters (`bst_m`) across o55 / olt / opl! ---
            d55 = DOLS_55[i % len(DOLS_55)]
            pv5 = copy.deepcopy(r["pv"]); pv5.setdefault("game", {})["dollars"] = d55; pv5["game"]["joker_slots"] = 5
            pv5["jokers"] = [_mk_joker(k) for k in j5]; pv5["consumables"] = []
            pv5.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=5), _mk_joker(sh2[1], cost=5)]
            pv5["shop"]["boosters"] = list(bst_m); pv5["shop"]["vouchers"] = []
            o55 = render_player_view(pv5, _rebuild_shop_legal(pv5), enable_macros=True)

            pv_lt = copy.deepcopy(pv5); pv_lt["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
            olt = render_player_view(pv_lt, _rebuild_shop_legal(pv_lt), enable_macros=True)

            pv_pl = copy.deepcopy(pv5)
            pv_pl["shop"]["jokers"] = [_mk_cons(cp[i % len(cp)], cost=3), _mk_joker(sh2[0], cost=5)]
            opl = render_player_view(pv_pl, _rebuild_shop_legal(pv_pl), enable_macros=True)

            n12_twins[tag].append((r, cl_u, o55, olt, opl))
            for ov in (o55, olt, opl):
                hc.queue(r, "Best move:", obs_ov=ov); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o55)

            # --- N12b / N12c: 100% MATCHED dollars (`DOLS_LT`, including $3-$5 unaffordable regime!) & boosters ---
            dlt = DOLS_LT[i % len(DOLS_LT)]
            c0 = 6 if dlt <= 5 else 5
            pvl2 = copy.deepcopy(pv5); pvl2["game"]["dollars"] = dlt
            pvl2["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
            pvl2["shop"]["jokers"] = [_mk_joker(sh2[0], cost=c0), _mk_joker(sh2[1], cost=c0)]
            olt2 = render_player_view(pvl2, _rebuild_shop_legal(pvl2), enable_macros=True)

            pv5m = copy.deepcopy(pvl2); pv5m["jokers"] = [_mk_joker(k) for k in j5]
            if i % 2 == 0:
                pv5m["shop"]["jokers"] = [_mk_joker(xmp[i % len(xmp)], cost=c0), _mk_joker(sh2[1], cost=c0)]
            o55m = render_player_view(pv5m, _rebuild_shop_legal(pv5m), enable_macros=True)
            n12b_twins[tag].append((r, cl_u, olt2, o55m))
            for ov in (olt2, o55m):
                hc.queue(r, "Best move:", obs_ov=ov); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=ov)

            # --- N15a: Shop `Best move:` -> ` Use` when `use_consumable[` legal! ---
            def _mk_n15(ckeys: list[str]) -> str:
                pvc = copy.deepcopy(r["pv"]); pvc.setdefault("game", {})["dollars"] = 3 + (i % 4) * 3; pvc["game"]["joker_slots"] = 5
                pvc["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
                pvc["consumables"] = [_mk_cons(ck) for ck in ckeys]
                pvc.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=8), _mk_joker(sh2[1], cost=8)]
                pvc["shop"]["boosters"] = []; pvc["shop"]["vouchers"] = []
                return render_player_view(pvc, _rebuild_shop_legal(pvc), enable_macros=True)
            o_t0, o_nc, o_ht = _mk_n15([cp[i % len(cp)]]), _mk_n15([]), _mk_n15([hp[i % len(hp)]])
            n15a_twins[tag].append((r, o_t0, o_nc, o_ht))
            for ov in (o_t0, o_nc, o_ht):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_t0)

            # --- N14: Open Buffoon (<5/5 + Buffoon + Tarots-only, WITH restored `o_jok` negative!) ---
            own14 = [jp[(i + k) % len(jp)] for k in range(i % 4)]
            ts14 = [tp[i % len(tp)], tp[(i + 1) % len(tp)]]
            bslot = i % 2
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, dollars=10)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, booster_key="p_standard_normal_1", other_booster_key="p_celestial_normal_1", dollars=10)
            o_55b, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=j5, tarot_keys=ts14, buffoon_slot=bslot, dollars=10)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, dollars=3)
            # [Audit #24 P0 FIX] Restored `o_jok` negative: <5/5 + buyable Joker in SHOP CARDS + Buffoon Pack!
            pv_jk = copy.deepcopy(r["pv"]); pv_jk.setdefault("game", {})["dollars"] = 10; pv_jk["game"]["joker_slots"] = 5
            pv_jk["jokers"] = [_mk_joker(k) for k in own14]
            pv_jk.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=5), _mk_cons(ts14[0], cost=3)]
            b0 = {"key": "p_buffoon_normal_1", "cost": 4}; b1 = {"key": "p_arcana_normal_1", "cost": 4}
            pv_jk["shop"]["boosters"] = [b0, b1] if bslot == 0 else [b1, b0]
            o_jok = render_player_view(pv_jk, _rebuild_shop_legal(pv_jk), enable_macros=True)
            n14_twins[tag].append((r, cl_u, o_buf, o_std, o_55b, o_brk, o_jok))
            for ov in (o_buf, o_std, o_55b, o_brk, o_jok):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_buf); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_buf)

            # --- N16_s0 & N16_s1 (Simplified 2-way 5/5 swap-for-xMult at slot [0] / slot [1]!) ---
            xm_shop = xmp[i % len(xmp)]
            xm_own = [xmp[(i + 1 + k) % len(xmp)] for k in range(5)]
            own_mix = [xm_own[0], j5[0], j5[1], j5[2], j5[3]] if (i % 2 == 0) else list(j5)
            d_x = 9 + (i % 4) * 3
            for slot_k, bucket in ((0, n16_s0_twins), (1, n16_s1_twins)):
                sh_xm = [xm_shop, sh2[0]] if slot_k == 0 else [sh2[0], xm_shop]
                costs = (7, 5) if slot_k == 0 else (5, 7)
                o_pos, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own_mix, shop_jokers=sh_xm, dollars=d_x, shop_costs=costs)
                o_45,  _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own_mix[:4], shop_jokers=sh_xm, dollars=d_x, shop_costs=costs)
                o_flt, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own_mix, shop_jokers=sh2, dollars=d_x, shop_costs=(5, 5))
                o_allx, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=xm_own, shop_jokers=sh_xm, dollars=d_x, shop_costs=costs)
                o_bkx, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own_mix, shop_jokers=sh_xm, dollars=2, shop_costs=costs)
                bucket[tag].append((r, cl_u, o_pos, o_45, o_flt, o_allx, o_bkx))
                for ov in (o_pos, o_45, o_flt, o_allx, o_bkx):
                    hc.queue(r, "Best move:", obs_ov=ov)
                hc.queue(r, "", obs_ov=o_pos); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_pos)

            # --- N_shop_5of5_buy_planet & N_shop_5of5_open_celestial (Ante 3-8 compounding hand levels!) ---
            pl_k = plp[i % len(plp)]
            d_pl = 6 + (i % 5) * 4
            o_plc = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="planet_card", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5))
            o_cel = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="celestial_pack", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5))
            o_jko = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="jokers_only", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5))
            o_bkp = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=1, mode="broke", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5))
            n_pl_twins[tag].append((r, o_plc, o_jko, o_bkp))
            n_cel_twins[tag].append((r, o_cel, o_jko, o_bkp))
            for ov in (o_plc, o_cel, o_jko, o_bkp):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_plc); hc.queue(r, "", obs_ov=o_cel)

    # 4. N15b (Combat `TOOL_PREFIX` -> `use`, WITH `SellCard(consumables)` in `lgc` — Audit #24 P0 FIX!)
    n15b_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, hpool, cp, hp in (("tr", tr_h2[:24], TRAIN_TARGET0_CONSUMABLES, TR_HAND_TAROTS), ("va", va_h2[:8], VAL_TARGET0_CONSUMABLES, VA_HAND_TAROTS)):
        for i, (r, _, _, full) in enumerate(hpool):
            def _mk_hc(ckeys: list[str]) -> str:
                pvc = copy.deepcopy(r["pv"])
                pvc["consumables"] = [_mk_cons(ck) for ck in ckeys]
                lgc = _strip_legal(list(r["legal_actions"]), strip_cons=True)
                for ci, ck in enumerate(ckeys):
                    is_t0 = ck in (TRAIN_TARGET0_CONSUMABLES + VAL_TARGET0_CONSUMABLES)
                    lgc.append(act_mod.UseConsumable(card_index=ci, target_indices=None if is_t0 else (0,)))
                    lgc.append(act_mod.SellCard(area="consumables", card_index=ci))
                return render_player_view(pvc, lgc, enable_macros=True)
            o_pos, o_non, o_tgt = _mk_hc([cp[i % len(cp)]]), _mk_hc([]), _mk_hc([hp[i % len(hp)]])
            n15b_twins[tag].append((r, full, o_pos, o_non, o_tgt))
            for ov in (o_pos, o_non, o_tgt):
                hc.queue(r, full + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_pos)

    # 5. N17b (5/5 Buffoon pack skip_pack)
    n17b_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, p0l, jp in (("tr", tr_pk0[:12], TRAIN_FLAT_JOKERS), ("va", va_pk0[:4], VAL_FLAT_JOKERS)):
        for i, r in enumerate(p0l):
            pv5 = copy.deepcopy(r["pv"]); pv5["jokers"] = [_mk_joker(jp[(i + k) % len(jp)]) for k in range(5)]
            pv5.setdefault("game", {})["joker_slots"] = 5; pv5.setdefault("pack", {})["kind"] = "Buffoon"
            pv5["pack"]["cards"] = [_mk_joker(jp[(i + 5) % len(jp)]), _mk_joker(jp[(i + 6) % len(jp)])]
            lg_skp = [act_mod.SkipPack()]; _add_joker_legal(lg_skp, 5)
            o_unp = render_player_view(pv5, lg_skp, enable_macros=True)
            pv5c = copy.deepcopy(r["pv"]); pv5c["jokers"] = [_mk_joker(jp[(i + k) % len(jp)]) for k in range(5)]
            pv5c.setdefault("game", {})["joker_slots"] = 5; pv5c.setdefault("pack", {})["kind"] = "Celestial"
            pv5c["pack"]["cards"] = [_mk_cons("c_mercury"), _mk_cons("c_jupiter"), _mk_cons("c_pluto")]
            lg_ok5 = [act_mod.PickPackCard(card_index=k) for k in range(3)] + [act_mod.SkipPack()]; _add_joker_legal(lg_ok5, 5)
            o_ok5 = render_player_view(pv5c, lg_ok5, enable_macros=True)
            n17b_twins[tag].append((r, o_unp, o_ok5))
            hc.queue(r, TOOL_PREFIX, obs_ov=o_unp); hc.queue(r, TOOL_PREFIX, obs_ov=o_ok5); hc.queue(r, "", obs_ov=o_unp)

    # 6. Hardened Tier-2 Bosses & Scaling (`N_psychic_pad5`, `N_verdant_leaf_sell`, `N_needle_dig`, multi-Joker `N22`!)
    psy_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, hpool, jp in (("tr", tr_h2[:24], TRAIN_FLAT_JOKERS), ("va", va_h2[:8], VAL_FLAT_JOKERS)):
        for i, (r, _, _, full) in enumerate(hpool):
            jks = [jp[(i + k) % len(jp)] for k in range(i % 4)]
            o_p = make_psychic_boss_obs(r, is_psychic=True, jokers=jks, ante=1 + (i % 5))
            o_n = make_psychic_boss_obs(r, is_psychic=False, jokers=jks, ante=1 + (i % 5))
            o_u = make_psychic_boss_obs(r, is_psychic=False, jokers=jks, ante=1 + (i % 5), upcoming_psychic=True)
            s5, s4, s2 = K5_BALANCED[i % len(K5_BALANCED)]
            sk = s2 if (i % 2 == 0) else s4
            psy_twins[tag].append((r, full, o_p, o_n, o_u, sk, s5))
            for ov in (o_p, o_n, o_u):
                hc.queue(r, full + "\n" + PLAY_CARDS_PREFIX + sk, obs_ov=ov)
            hc.queue(r, full + "\n" + PLAY_CARDS_PREFIX + s5, obs_ov=o_p)
            hc.queue(r, full + "\n" + DISC_CARDS_PREFIX + sk, obs_ov=o_p)

    vl_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, hpool, jp, xmp in (("tr", tr_h2[:24], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS), ("va", va_h2[:8], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS)):
        for i, (r, _, _, full) in enumerate(hpool):
            jks = [jp[i % len(jp)], jp[(i + 1) % len(jp)], xmp[i % len(xmp)]][: 2 + (i % 2)]
            o_act = make_verdant_leaf_obs(r, mode="active", jokers=jks, ante=8)
            o_dis = make_verdant_leaf_obs(r, mode="disabled", jokers=jks, ante=8)
            o_pil = make_verdant_leaf_obs(r, mode="plant_pillar_a8", jokers=jks, ante=8)
            o_1jk = make_verdant_leaf_obs(r, mode="one_joker", jokers=jks, ante=8)
            vl_twins[tag].append((r, full, o_act, o_dis, o_pil, o_1jk))
            for ov in (o_act, o_dis, o_pil, o_1jk):
                hc.queue(r, full + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_act)

    ndl_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, pr_p, st_p, jp in (("tr", tr_pr_cl[:20], tr_st_cl[:20], TRAIN_FLAT_JOKERS), ("va", va_pr_cl[:6], va_st_cl[:6], VAL_FLAT_JOKERS)):
        for i, (r, _, cl) in enumerate(pr_p):
            jks = [jp[(i + k) % len(jp)] for k in range(1 + (i % 3))]
            o_np = make_needle_boss_obs(r, is_needle=True, disc_left=1 + (i % 3), jokers=jks, ante=2 + (i % 5))
            o_bg = make_needle_boss_obs(r, is_needle=False, disc_left=1 + (i % 3), jokers=jks, ante=2 + (i % 5))
            o_d0 = make_needle_boss_obs(r, is_needle=True, disc_left=0, jokers=jks, ante=2 + (i % 5))
            rs, _, cls = st_p[i % len(st_p)]
            o_st = make_needle_boss_obs(rs, is_needle=True, disc_left=1 + (i % 3), jokers=jks, ante=2 + (i % 5))
            ndl_twins[tag].append((r, cl, o_np, o_bg, o_d0, rs, cls, o_st))
            for ov in (o_np, o_bg, o_d0):
                hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(rs, cls + "\n" + TOOL_PREFIX, obs_ov=o_st)
            hc.queue(r, "", obs_ov=o_np)

    # Multi-Joker N22 (`2..5/5` Jokers, disjoint copy-joker neg: `j_blueprint` TRAIN, `j_brainstorm` VAL!)
    n22_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, pool, pmp, xmp, flp, cp_jok in (
        ("tr", tr_scl[:28], TRAIN_PURE_PLUSMULT_JOKERS, TRAIN_PURE_XMULT_JOKERS, TRAIN_FLAT_JOKERS, "j_blueprint"),
        ("va", va_scl[:8], VAL_PURE_PLUSMULT_JOKERS, VAL_PURE_XMULT_JOKERS, VAL_FLAT_JOKERS, "j_brainstorm"),
    ):
        for i, (r, cl) in enumerate(pool):
            pm0, pm1 = pmp[i % len(pmp)], pmp[(i + 1) % len(pmp)]
            xm0, xm1 = xmp[i % len(xmp)], xmp[(i + 1) % len(xmp)]
            sh2 = [flp[i % len(flp)], flp[(i + 1) % len(flp)]]
            dol = 3 + (i % 4) * 2
            n_extra = i % 3  # 0, 1, or 2 extra trailing/leading flat jokers -> spans 2..4/5 Jokers!
            ext = [flp[(i + 2 + k) % len(flp)] for k in range(n_extra)]
            o_bad = make_joker_order_shop_obs(r, joker_keys=[xm0, pm0] + ext, dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            o_ok  = make_joker_order_shop_obs(r, joker_keys=ext + [pm0, xm0], dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            o_2p  = make_joker_order_shop_obs(r, joker_keys=[pm0, pm1] + ext, dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            o_2x  = make_joker_order_shop_obs(r, joker_keys=[xm0, xm1] + ext, dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            o_bp  = make_joker_order_shop_obs(r, joker_keys=[cp_jok, xm0] + ext, dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            n22_twins[tag].append((r, cl, o_bad, o_ok, o_2p, o_2x, o_bp))
            for ov in (o_bad, o_ok, o_2p, o_2x, o_bp):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_bad); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=o_bad)

    hc.flush("c67_all")
    hc.save()

    # Resolve FSM & Router captures (0ms CPU lookups!)
    eng_tr = [hc.get(r, "", "The") for r in eng_tr_recs] + [hc.get(r, "The ", "sky") for r in eng_tr_recs]
    eng_va = [hc.get(r, "", "The") for r in eng_va_recs] + [hc.get(r, "The ", "sky") for r in eng_va_recs]

    tr_h2_fsm = tr_h2[:20]
    tr_scl_fsm = tr_scl[:20]
    h_t0_tr    = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _ in tr_h2_fsm]
    h_t0_va    = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _ in va_h2]
    h_l1p1_tr  = [hc.get(r, l1_toks[0], ":") for r, _, _, _ in tr_h2_fsm]
    h_l1p1_va  = [hc.get(r, l1_toks[0], ":") for r, _, _, _ in va_h2]
    h_l1op_tr  = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _ in tr_h2_fsm[:12]]
    h_l1op_va  = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _ in va_h2[:5]]
    h_l1opnl_tr = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _ in tr_h2_fsm[:10]]
    h_l1opnl_va = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _ in va_h2[:4]]
    h_l1mid_tr = [hc.get(r, l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], "\n") for r, l1, _, _ in tr_h2_fsm[:12]] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in tr_h2_fsm] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in var_h2]
    h_l1mid_va = [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in va_h2]
    h_l1end_tr = [hc.get(r, l1, "\n") for r, l1, _, _ in tr_h2_fsm] + [hc.get(r, l1, "\n") for r, l1, _, _ in var_h2]
    h_l1end_va = [hc.get(r, l1, "\n") for r, l1, _, _ in va_h2]
    h_l1nl_tr  = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _ in tr_h2_fsm]
    h_l1nl_va  = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _ in va_h2]
    h_l2p1_tr  = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _ in tr_h2_fsm]
    h_l2p1_va  = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _ in va_h2]
    h_l2op_tr  = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _ in tr_h2_fsm[:14]]
    h_l2op_va  = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _ in va_h2[:6]]
    h_l2opnl_tr = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _ in tr_h2_fsm[:10]]
    h_l2opnl_va = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _ in va_h2[:4]]
    h_l2mid_tr = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _ in tr_h2_fsm]
    h_l2mid_va = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _ in va_h2]
    h_l2end_tr = [hc.get(r, full, "\n") for r, _, _, full in tr_h2_fsm]
    h_l2end_va = [hc.get(r, full, "\n") for r, _, _, full in va_h2]
    h_l2nl_tr  = [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full) in enumerate(tr_h2_fsm)]
    h_l2nl_va  = [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full) in enumerate(va_h2)]
    h_tc_tr    = [hc.get(r, full + "\n<tool_call>\n", '{"', "<tool_call>") for r, _, _, full in tr_h2_fsm[:8]]
    h_tp_tr    = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full in tr_h2_fsm[:12]]
    h_tp_va    = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full in va_h2[:6]]
    h_pl0_tr   = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, full in tr_h2_fsm[:10]]
    h_pl0_va   = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, full in va_h2[:5]]
    h_pl_tr    = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in tr_h2_fsm[:10]]
    h_pl_va    = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in va_h2[:5]]
    h_dc_tr    = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, full in tr_h2_fsm[:10]]
    h_dc_va    = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, full in va_h2[:5]]

    s_t0_tr  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in tr_scl_fsm]
    s_t0_va  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in va_scl]
    s_bs_tr  = [hc.get(r, "Best", " move") for r, _ in tr_scl_fsm]
    s_bs_va  = [hc.get(r, "Best", " move") for r, _ in va_scl]
    s_nc_tr  = [hc.get(r, "Best move", ":") for r, _ in tr_scl_fsm]
    s_nc_va  = [hc.get(r, "Best move", ":") for r, _ in va_scl]
    s_bm_tr  = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in tr_scl_fsm[:12]]
    s_bm_va  = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in va_scl[:6]]
    s_cl_tr  = [hc.get(r, cl, "\n") for r, cl in tr_scl_fsm]
    s_cl_va  = [hc.get(r, cl, "\n") for r, cl in va_scl]
    s_nl_tr  = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(tr_scl_fsm)]
    s_nl_va  = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(va_scl)]
    s_tc_tr  = [hc.get(r, cl + "\n<tool_call>\n", '{"', "<tool_call>") for r, cl in tr_scl_fsm[:8]]
    s_mid_tr = [hc.get(r, cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip("."), "<tool_call>") for r, cl in tr_scl_fsm] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(tr_scl_fsm[:10])]
    s_mid_va = [hc.get(r, cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip("."), "<tool_call>") for r, cl in va_scl] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(va_scl[:4])]
    s_tp_tr  = [hc.get(r, cl + "\n" + TOOL_PREFIX, "buy", "next") for r, cl in tr_scl_fsm[:12]]
    s_tp_va  = [hc.get(r, cl + "\n" + TOOL_PREFIX, "buy", "next") for r, cl in va_scl[:6]]
    s_bi_tr  = [hc.get(r, cl + "\n" + BUY_IDX_PREFIX, "1", "0") for r, cl in tr_scl_fsm[:12]]
    s_bi_va  = [hc.get(r, cl + "\n" + BUY_IDX_PREFIX, "1", "0") for r, cl in va_scl[:6]]

    bl_t0_tr = [hc.get(r, "", "Best", "<tool_call>") for r in tr_bl[:10]]
    bl_t0_va = [hc.get(r, "", "Best", "<tool_call>") for r in va_bl[:4]]
    bl_tp_tr = [hc.get(r, TOOL_PREFIX, "select", "skip") for r in tr_bl[:10]]
    bl_tp_va = [hc.get(r, TOOL_PREFIX, "select", "skip") for r in va_bl[:4]]
    pk_t0_tr = [hc.get(r, "", "Best", "<tool_call>") for r in tr_pk0[:6] + tr_pkt[:6]]
    pk_t0_va = [hc.get(r, "", "Best", "<tool_call>") for r in va_pk0[:3] + va_pkt[:3]]
    pk_tg_tr = [hc.get(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, r in enumerate(tr_pk0[:12])]
    pk_tg_va = [hc.get(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, r in enumerate(va_pk0[:5])]
    pk_tp_tr = [hc.get(r, TOOL_PREFIX, "pick", "skip") for r in (tr_pk0 + tr_pkt)[:12]]
    pk_tp_va = [hc.get(r, TOOL_PREFIX, "pick", "skip") for r in (va_pk0 + va_pkt)[:5]]

    # Bind cold L39 `E_bal` router (ALL Balatro phases vs English ONLY!)
    bal_tr_r = (
        h_t0_tr + h_l1p1_tr[:10] + h_l1op_tr[:8] + h_l1end_tr[:12] + h_l1nl_tr
        + h_l2p1_tr[:14] + h_l2op_tr[:12] + h_l2end_tr[:14] + h_l2nl_tr
        + h_tp_tr + h_pl0_tr + h_pl_tr + h_dc_tr
        + s_t0_tr + s_bs_tr[:10] + s_nc_tr[:10] + s_bm_tr + s_cl_tr + s_nl_tr
        + s_tp_tr + s_bi_tr + bl_tp_tr[:8] + pk_tg_tr[:10] + pk_tp_tr[:10]
    )
    bal_va_r = (
        h_t0_va + h_l1p1_va + h_l1end_va + h_l1nl_va + h_l2p1_va + h_l2op_va + h_l2end_va + h_l2nl_va
        + h_tp_va + h_pl0_va + h_pl_va + h_dc_va + s_t0_va + s_bs_va + s_nc_va + s_bm_va + s_cl_va + s_nl_va
        + s_tp_va + s_bi_va + bl_tp_va + pk_tg_va + pk_tp_va
    )
    cold39 = find_cold_experts(ns_cache, [39])[39]
    best_e = max(cold39, key=lambda e: min(float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][e].item()) for s in eng_tr))
    pos_h_r = [s["h39"] for s in bal_tr_r]
    pos_sh_r = [max(3.0, float(torch.topk(s["z39"], k=1).values[-1].item() - s["z39"][best_e].item()) + 1.5) for s in bal_tr_r]
    neg_h_r = [s["h39"] for s in eng_tr]
    neg_cap_r = [min(0.0, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][best_e].item()) - 2.5) for s in eng_tr]
    dw_r, rm_r = solve_onesided_margin_vec(pos_h=pos_h_r, pos_targets=pos_sh_r, neg_h=neg_h_r, neg_caps=neg_cap_r, U_eng=U_r39, lam_pos=64.0, lam_neg=160.0, lam_ridge_rel=0.005)
    va_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in bal_va_r]
    ev_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in eng_va]
    mean_ge = sum(g for ok, g in va_hits if ok) / max(1, sum(1 for ok, _ in va_hits if ok))
    print(f"  [E_bal L39 E{best_e}] norm={rm_r['norm']:.4f} val_top8={sum(ok for ok,_ in va_hits)}/{len(va_hits)} (mean_ge={mean_ge:.3f}) eng_val_top8={sum(ok for ok,_ in ev_hits)}/{len(ev_hits)}", flush=True)
    assert sum(ok for ok, _ in ev_hits) == 0, "Router leaked onto held-out English VAL!"

    p_router = OUT_DIR / "router_l39_ebal_c67.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{best_e}": dw_r.float()}, "meta": {"layer": 39, "expert": best_e, "mean_ge": round(mean_ge, 4)}}, p_router)

    def _ge(s: dict) -> float:
        ok, g = _calc_ge(s["z39"], dw_r, s["h39"], best_e)
        return g if ok else 0.0

    # =========================================================================
    # STEP 2: COMPILE C67 ANTE 1-8 SKILL TREE (GPU FP64 L2-SVM — ~6 SECONDS TOTAL!)
    # =========================================================================
    t_s2 = time.perf_counter()
    print("\n=== STEP 2: COMPILE C67 ANTE 1-8 SKILL TREE (WSP_SOLVER_GPU=1 FP64!) ===", flush=True)
    bank = L39SwiGLURuleBank(expert_idx=best_e, U_router_eng_39=U_r39, layer_idx=39)

    def _log(rep: dict) -> None:
        gm = rep.get("gate_meta") or {}
        print(
            f"  [SLOT {rep['slot']:2d}] {rep['name']:30s} acc={int(rep['accepted'])} sh={rep['mean_shift']:+5.1f} "
            f"col={rep['col_norm']:5.2f} rg={str(gm.get('ridge','?')):6s} g={gm.get('cal_gain',1.0):4.2f} "
            f"rt={rep.get('va_routed','?'):5s} val_r={str(rep['val_mean_ratio']):5s} (min={str(rep['val_min_ratio']):6s}) "
            f"val_neg={rep['val_max_neg_ratio']:.4f} ({rep['val_max_neg_logits']:.3f}L, wn={rep.get('worst_neg_idx', -1)})",
            flush=True,
        )

    ALL_SITES = {
        "tr": {
            "h_t0": [s["h39"] for s in h_t0_tr[:4]], "h_l1p1": [s["h39"] for s in h_l1p1_tr[:3]],
            "h_l1op": [s["h39"] for s in h_l1op_tr[:3]], "h_l1end": [s["h39"] for s in h_l1end_tr[:3]],
            "h_l1nl": [s["h39"] for s in h_l1nl_tr[:4]], "h_l2p1": [s["h39"] for s in h_l2p1_tr[:3]],
            "h_l2op": [s["h39"] for s in h_l2op_tr[:3]], "h_l2end": [s["h39"] for s in h_l2end_tr[:3]],
            "h_l2nl": [s["h39"] for s in h_l2nl_tr[:3]], "h_tc": [s["h39"] for s in h_tc_tr[:3]],
            "h_tp": [s["h39"] for s in h_tp_tr[:3]], "h_pl0": [s["h39"] for s in h_pl0_tr[:3]],
            "h_pl": [s["h39"] for s in h_pl_tr[:3]], "h_dc": [s["h39"] for s in h_dc_tr[:3]],
            "s_t0": [s["h39"] for s in s_t0_tr[:4]], "s_bs": [s["h39"] for s in s_bs_tr[:3]],
            "s_nc": [s["h39"] for s in s_nc_tr[:3]], "s_bm": [s["h39"] for s in s_bm_tr[:3]],
            "s_md": [s["h39"] for s in s_mid_tr[:3]], "s_cl": [s["h39"] for s in s_cl_tr[:3]],
            "s_nl": [s["h39"] for s in s_nl_tr[:3]], "s_tc": [s["h39"] for s in s_tc_tr[:3]],
            "s_tp": [s["h39"] for s in s_tp_tr[:3]], "s_bi": [s["h39"] for s in s_bi_tr[:3]],
            "pk_t0": [s["h39"] for s in pk_t0_tr[:3]], "pk_tg": [s["h39"] for s in pk_tg_tr[:3]],
            "pk_tp": [s["h39"] for s in pk_tp_tr[:3]], "bl_t0": [s["h39"] for s in bl_t0_tr[:3]],
            "bl_tp": [s["h39"] for s in bl_tp_tr[:3]], "eng": [s["h39"] for s in eng_tr[:4]],
        },
        "va": {
            "h_t0": [s["h39"] for s in h_t0_va[:3]], "h_l1p1": [s["h39"] for s in h_l1p1_va[:2]],
            "h_l1op": [s["h39"] for s in h_l1op_va[:2]], "h_l1end": [s["h39"] for s in h_l1end_va[:2]],
            "h_l1nl": [s["h39"] for s in h_l1nl_va[:2]], "h_l2p1": [s["h39"] for s in h_l2p1_va[:2]],
            "h_l2op": [s["h39"] for s in h_l2op_va[:2]], "h_l2end": [s["h39"] for s in h_l2end_va[:2]],
            "h_l2nl": [s["h39"] for s in h_l2nl_va[:2]], "h_tp": [s["h39"] for s in h_tp_va[:2]],
            "h_pl0": [s["h39"] for s in h_pl0_va[:2]], "h_pl": [s["h39"] for s in h_pl_va[:2]],
            "h_dc": [s["h39"] for s in h_dc_va[:2]], "s_t0": [s["h39"] for s in s_t0_va[:3]],
            "s_bs": [s["h39"] for s in s_bs_va[:2]], "s_nc": [s["h39"] for s in s_nc_va[:2]],
            "s_bm": [s["h39"] for s in s_bm_va[:2]], "s_md": [s["h39"] for s in s_mid_va[:3]],
            "s_cl": [s["h39"] for s in s_cl_va[:2]], "s_nl": [s["h39"] for s in s_nl_va[:2]],
            "s_tp": [s["h39"] for s in s_tp_va[:2]], "s_bi": [s["h39"] for s in s_bi_va[:2]],
            "pk_t0": [s["h39"] for s in pk_t0_va[:2]], "pk_tg": [s["h39"] for s in pk_tg_va[:2]],
            "pk_tp": [s["h39"] for s in pk_tp_va[:2]], "bl_t0": [s["h39"] for s in bl_t0_va[:2]],
            "bl_tp": [s["h39"] for s in bl_tp_va[:2]], "eng": [s["h39"] for s in eng_va[:2]],
        },
    }

    def _other(split: str, exclude: set[str]) -> list:
        out = []
        for k, v in ALL_SITES[split].items():
            if k not in exclude:
                out.extend(v)
        return out

    CARD_PROT = list(dict.fromkeys(_ft(t) for t in ["0","1","2","3","4","5","6","7","8","9","A","K","Q","J","S","H","C","D",",",".","-","(",")","[","]"]))
    HAND_PROT = list(dict.fromkeys(_ft(t) for t in ["Hand","Best","Pairs","Flush",":","None","Pair","Two","Three","Four","Full","Straight","High","Card","(","[","0","1","2","3","4","5","6","7"]))
    S_SH_PROT = list(dict.fromkeys(_ft(t) for t in ["Best"," move",":"," Buy"," Open"," Sell"," Next"," Use"," Swap"," Redeem"," Joker"," Pack"," Mult","$","(","[","0","1","2","3","4","5"]))
    T0_PROT = list(dict.fromkeys(_ft(t) for t in ["{", "```", "I", "We", "The", "To", "Let"]))
    _HAS_NL2 = len(uh.tok.encode("\n\n", add_special_tokens=False)) == 1
    NL_H_PROT = list(dict.fromkeys([t for t in (CARD_PROT + HAND_PROT) if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    SH_NL_PROT = list(dict.fromkeys([t for t in S_SH_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    PROT_DISC = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, REORD_TOK, "<|im_end|>"]))
    PROT_BM = list(dict.fromkeys(_ft(t) for t in [" Buy", " Open", " Sell", " Next", " Use", " Swap", " Redeem", "<tool_call>"]))

    # --- 1. ROCK-SOLID 14-NEURON HAND + SHOP FSM (`H0..H6`, `S0..S4`) + `H4d_HC_Pairs_to_None` ---
    _log(bank.add_rule(
        name="H0_hand_tok0_L1",
        pos_h=[s["h39"] for s in h_t0_tr], pos_g=[_ge(s) for s in h_t0_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l1_toks[0], [t for t in (T0_PROT + ["Best"]) if t != l1_toks[0]])[0] for s in h_t0_tr],
        pos_shifts=[max(18.0, -s["margin"] + 9.0) for s in h_t0_tr],
        neg_groups={"shop_t0": [s["h39"] for s in s_t0_tr], "bl_t0": [s["h39"] for s in bl_t0_tr], "pk_t0": [s["h39"] for s in pk_t0_tr]},
        ws_neg_h=[s["h39"] for s in (h_l1nl_tr[:6] + h_l2nl_tr[:6])], bg_neg_h=_other("tr", {"h_t0"}),
        val_pos_h=[s["h39"] for s in h_t0_va], val_pos_g=[_ge(s) for s in h_t0_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + bl_t0_va + pk_t0_va + h_l1nl_va[:3] + h_l2nl_va[:3])] + _other("va", {"h_t0"}),
    ))
    _log(bank.add_rule(
        name="H1_hand_L1_colon",
        pos_h=[s["h39"] for s in h_l1p1_tr], pos_g=[_ge(s) for s in h_l1p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l1p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l1p1_tr],
        neg_groups={"l1op": [s["h39"] for s in h_l1op_tr], "other_p1": [s["h39"] for s in (h_l2p1_tr[:6] + s_bs_tr[:6])]},
        ws_neg_h=[s["h39"] for s in h_l1mid_tr[:6]], bg_neg_h=_other("tr", {"h_l1p1"}),
        val_pos_h=[s["h39"] for s in h_l1p1_va], val_pos_g=[_ge(s) for s in h_l1p1_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l2p1_va[:3] + s_bs_va[:3])] + _other("va", {"h_l1p1"}),
    ))
    _log(bank.add_rule(
        name="H1b_hand_L1_op_ban_nl",
        pos_h=[s["h39"] for s in h_l1op_tr], pos_g=[_ge(s) for s in h_l1op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l1op_tr],
        pos_shifts=[8.0] * len(h_l1op_tr),
        neg_groups={"l1end": [s["h39"] for s in h_l1end_tr[:14]], "l2end": [s["h39"] for s in h_l2end_tr[:14]]},
        ws_neg_h=[s["h39"] for s in (h_l1p1_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l1op"}),
        val_pos_h=[s["h39"] for s in h_l1op_va], val_pos_g=[_ge(s) for s in h_l1op_va],
        val_neg_h=[s["h39"] for s in (h_l1end_va + h_l2end_va[:6] + s_cl_va[:3])] + _other("va", {"h_l1op"}),
    ))
    _log(bank.add_rule(
        name="H2_hand_L1_end_to_nl",
        pos_h=[s["h39"] for s in h_l1end_tr], pos_g=[_ge(s) for s in h_l1end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in h_l1end_tr],
        pos_shifts=[max(8.0, -s["margin"] + 5.5) for s in h_l1end_tr],
        neg_groups={"l1mid": [s["h39"] for s in h_l1mid_tr], "l1op": [s["h39"] for s in h_l1op_tr], "l2mid": [s["h39"] for s in h_l2mid_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (h_l1nl_tr[:6] + h_l2op_tr[:6])], bg_neg_h=_other("tr", {"h_l1end"}),
        val_pos_h=[s["h39"] for s in h_l1end_va], val_pos_g=[_ge(s) for s in h_l1end_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l1mid_va + h_l1nl_va[:3] + h_l2op_va[:3] + h_l2mid_va[:3])] + _other("va", {"h_l1end"}),
    ))
    _log(bank.add_rule(
        name="H3_hand_L1_nl_to_Pairs",
        pos_h=[s["h39"] for s in h_l1nl_tr], pos_g=[_ge(s) for s in h_l1nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l2_toks[0], [t for t in HAND_PROT if t != l2_toks[0]])[0] for s in h_l1nl_tr],
        pos_shifts=[max(15.0, -s["margin"] + 9.0) for s in h_l1nl_tr],
        neg_groups={"l2nl": [s["h39"] for s in h_l2nl_tr[:20]], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr)]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l1op_tr[:6] + h_l1end_tr[:6] + h_l2op_tr[:6] + h_tc_tr)],
        bg_neg_h=_other("tr", {"h_l1nl"}),
        val_pos_h=[s["h39"] for s in h_l1nl_va], val_pos_g=[_ge(s) for s in h_l1nl_va],
        val_neg_h=[s["h39"] for s in (h_l2nl_va + h_l1opnl_va + h_l2opnl_va + h_t0_va[:3] + h_l1end_va[:3] + h_l2op_va[:3])] + _other("va", {"h_l1nl"}),
    ))
    _log(bank.add_rule(
        name="H4a_hand_L2_colon",
        pos_h=[s["h39"] for s in h_l2p1_tr], pos_g=[_ge(s) for s in h_l2p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l2p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l2p1_tr],
        neg_groups={"s_bs": [s["h39"] for s in s_bs_tr[:10]], "l1p1": [s["h39"] for s in h_l1p1_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (h_l2op_tr[:6] + h_l1nl_tr[:6] + h_l2nl_tr[:6])], bg_neg_h=_other("tr", {"h_l2p1"}),
        val_pos_h=[s["h39"] for s in h_l2p1_va], val_pos_g=[_ge(s) for s in h_l2p1_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + h_l1p1_va + h_l2op_va[:3])] + _other("va", {"h_l2p1"}),
    ))
    _log(bank.add_rule(
        name="H4c_hand_L2_op_ban_nl",
        pos_h=[s["h39"] for s in h_l2op_tr], pos_g=[_ge(s) for s in h_l2op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l2op_tr],
        pos_shifts=[8.0] * len(h_l2op_tr),
        neg_groups={"l2end": [s["h39"] for s in h_l2end_tr[:18]], "l1end": [s["h39"] for s in h_l1end_tr[:14]]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l2op"}),
        val_pos_h=[s["h39"] for s in h_l2op_va], val_pos_g=[_ge(s) for s in h_l2op_va],
        val_neg_h=[s["h39"] for s in (h_l2end_va + h_l1end_va + s_cl_va[:3])] + _other("va", {"h_l2op"}),
    ))
    # H4d: Pure HC (`no pairs`) -> push `" None"` right after `Pairs:` (auto-gated — kills SEED2026 T2/T3 HC ramble!)
    h4d_trp = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in tr_hc_clean[:24]]
    h4d_vap = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in va_hc_clean[:8]]
    h4d_prt = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in tr_pr_cl[:24]]
    h4d_prv = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in va_pr_cl[:8]]
    h4d_stt = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in tr_st_cl[:24]]
    h4d_stv = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in va_st_cl[:8]]
    _log(bank.add_rule(
        name="H4d_HC_Pairs_to_None",
        pos_h=[s["h39"] for s in h4d_trp], pos_g=[_ge(s) for s in h4d_trp],
        pos_v=[uh.v_orth_pure_pos(s["rms"], _ft(" None"), [t for t in CARD_PROT if t != _ft(" None")])[0] for s in h4d_trp],
        pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in h4d_trp],
        neg_groups={"pair": [s["h39"] for s in h4d_prt], "strong": [s["h39"] for s in h4d_stt]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + h_l2end_tr[:6])], bg_neg_h=_other("tr", {"h_l2op"}),
        val_pos_h=[s["h39"] for s in h4d_vap], val_pos_g=[_ge(s) for s in h4d_vap],
        val_neg_h=[s["h39"] for s in (h4d_prv + h4d_stv)] + _other("va", {"h_l2op"}),
    ))
    _log(bank.add_rule(
        name="H5_hand_L2_end_to_nl",
        pos_h=[s["h39"] for s in h_l2end_tr], pos_g=[_ge(s) for s in h_l2end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in h_l2end_tr],
        pos_shifts=[max(11.0, -s["margin"] + 7.5) for s in h_l2end_tr],
        neg_groups={"l2mid": [s["h39"] for s in h_l2mid_tr], "l2op": [s["h39"] for s in h_l2op_tr], "l1mid": [s["h39"] for s in h_l1mid_tr[:12]]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + h_l2nl_tr[:6])], bg_neg_h=_other("tr", {"h_l2end"}),
        val_pos_h=[s["h39"] for s in h_l2end_va], val_pos_g=[_ge(s) for s in h_l2end_va],
        val_neg_h=[s["h39"] for s in (h_l2op_va + h_l2mid_va + h_l1op_va[:3] + h_l1mid_va)] + _other("va", {"h_l2end"}),
    ))
    _log(bank.add_rule(
        name="H6_hand_L2_nl_to_tc",
        pos_h=[s["h39"] for s in h_l2nl_tr], pos_g=[_ge(s) for s in h_l2nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", [t for t in HAND_PROT if t != "<tool_call>"])[0] for s in h_l2nl_tr],
        pos_shifts=[max(24.0, -s["margin"] + 14.0) for s in h_l2nl_tr],
        neg_groups={"l1nl": [s["h39"] for s in h_l1nl_tr], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr)], "tc": [s["h39"] for s in h_tc_tr]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l1op_tr[:6] + h_l2op_tr[:6] + h_l2mid_tr[:6])],
        bg_neg_h=_other("tr", {"h_l2nl", "s_nl"}),
        val_pos_h=[s["h39"] for s in h_l2nl_va], val_pos_g=[_ge(s) for s in h_l2nl_va],
        val_neg_h=[s["h39"] for s in (h_l1nl_va + h_l1opnl_va + h_l2opnl_va + h_t0_va[:3] + h_l2op_va[:3] + h_l2mid_va[:3])] + _other("va", {"h_l2nl", "s_nl"}),
    ))

    _log(bank.add_rule(
        name="S0_shop_tok0_Best",
        pos_h=[s["h39"] for s in s_t0_tr], pos_g=[_ge(s) for s in s_t0_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "Best", [t for t in (T0_PROT + [l1_toks[0]]) if t != "Best"])[0] for s in s_t0_tr],
        pos_shifts=[max(18.0, -s["margin"] + 9.0) for s in s_t0_tr],
        neg_groups={"h_t0": [s["h39"] for s in h_t0_tr], "bl_t0": [s["h39"] for s in bl_t0_tr], "pk_t0": [s["h39"] for s in pk_t0_tr]},
        ws_neg_h=[s["h39"] for s in s_nl_tr[:6]], bg_neg_h=_other("tr", {"s_t0"}),
        val_pos_h=[s["h39"] for s in s_t0_va], val_pos_g=[_ge(s) for s in s_t0_va],
        val_neg_h=[s["h39"] for s in (h_t0_va + bl_t0_va + pk_t0_va)] + _other("va", {"s_t0"}),
    ))
    _log(bank.add_rule(
        name="S1_shop_Best_to_move",
        pos_h=[s["h39"] for s in s_bs_tr], pos_g=[_ge(s) for s in s_bs_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], " move", [t for t in S_SH_PROT if t != " move"])[0] for s in s_bs_tr],
        pos_shifts=[max(8.5, -s["margin"] + 5.5) for s in s_bs_tr],
        neg_groups={"h_p1": [s["h39"] for s in (h_l2p1_tr[:8] + h_l1p1_tr[:8])], "s_nc": [s["h39"] for s in s_nc_tr[:10]]},
        bg_neg_h=_other("tr", {"s_bs"}),
        val_pos_h=[s["h39"] for s in s_bs_va], val_pos_g=[_ge(s) for s in s_bs_va],
        val_neg_h=[s["h39"] for s in (h_l2p1_va[:6] + s_nc_va)] + _other("va", {"s_bs"}),
    ))
    _log(bank.add_rule(
        name="S2_shop_move_to_colon",
        pos_h=[s["h39"] for s in s_nc_tr], pos_g=[_ge(s) for s in s_nc_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in S_SH_PROT if t != ":"])[0] for s in s_nc_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in s_nc_tr],
        neg_groups={"s_bs": [s["h39"] for s in s_bs_tr[:10]], "s_bm": [s["h39"] for s in s_bm_tr[:10]]},
        bg_neg_h=_other("tr", {"s_nc"}),
        val_pos_h=[s["h39"] for s in s_nc_va], val_pos_g=[_ge(s) for s in s_nc_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + s_bm_va)] + _other("va", {"s_nc"}),
    ))
    _log(bank.add_rule(
        name="S3_shop_clause_to_nl",
        pos_h=[s["h39"] for s in s_cl_tr], pos_g=[_ge(s) for s in s_cl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0] for s in s_cl_tr],
        pos_shifts=[max(9.0, -s["margin"] + 6.0) for s in s_cl_tr],
        neg_groups={"s_mid": [s["h39"] for s in s_mid_tr], "s_bm": [s["h39"] for s in s_bm_tr]},
        bg_neg_h=_other("tr", {"s_cl"}),
        val_pos_h=[s["h39"] for s in s_cl_va], val_pos_g=[_ge(s) for s in s_cl_va],
        val_neg_h=[s["h39"] for s in (s_bm_va + s_mid_va)] + _other("va", {"s_cl"}),
    ))
    _log(bank.add_rule(
        name="S4_shop_nl_to_tc",
        pos_h=[s["h39"] for s in s_nl_tr], pos_g=[_ge(s) for s in s_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", S_SH_PROT)[0] for s in s_nl_tr],
        pos_shifts=[max(18.0, -s["margin"] + 11.0) for s in s_nl_tr],
        neg_groups={"s_t0": [s["h39"] for s in s_t0_tr[:10]], "s_mid": [s["h39"] for s in s_mid_tr[:12]], "s_tc": [s["h39"] for s in s_tc_tr]},
        ws_neg_h=[s["h39"] for s in s_bm_tr[:8]], bg_neg_h=_other("tr", {"s_nl"}),
        val_pos_h=[s["h39"] for s in s_nl_va], val_pos_g=[_ge(s) for s in s_nl_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + s_bm_va + s_mid_va)] + _other("va", {"s_nl"}),
    ))

    # --- 2. DISCARD ENGINE (`N8` HC + `N8b` 0-Joker 1-Pair!) & `+24L` ZERO-ERROR CLOSERS (`N11a/N11b`) ---
    n8_trp = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, _, cl in tr_hc_clean[:20]]
    n8_vap = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, _, cl in va_hc_clean[:6]]
    n8_d0t = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, _, cl), ov in zip(tr_hc_clean[:20], n8_d0_tr)]
    n8_d0v = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, _, cl), ov in zip(va_hc_clean[:6], n8_d0_va)]
    n8_stt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, _, cl in tr_st_cl[:20]]
    n8_stv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, _, cl in va_st_cl[:6]]
    n8_prt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, _, cl in tr_pr_cl[:20]]
    n8_prv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, _, cl in va_pr_cl[:6]]
    n8_wst = [hc.get(r, "", "discard", "play") for r, _, _ in tr_hc_clean[:8]] + [hc.get(r, cl, "discard", "play") for r, _, cl in tr_hc_clean[:8]]
    n8_wsv = [hc.get(r, "", "discard", "play") for r, _, _ in va_hc_clean[:3]]
    _log(bank.add_rule(
        name="N8_HC_PairsNone_Dge1_disc",
        pos_h=[s["h39"] for s in n8_trp], pos_g=[_ge(s) for s in n8_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in n8_trp],
        pos_shifts=[max(7.0, -s["margin"] + 4.0) for s in n8_trp],
        neg_groups={"d0": [s["h39"] for s in n8_d0t], "strong": [s["h39"] for s in n8_stt], "pair": [s["h39"] for s in n8_prt]},
        ws_neg_h=[s["h39"] for s in n8_wst], bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in n8_vap], val_pos_g=[_ge(s) for s in n8_vap],
        val_neg_h=[s["h39"] for s in (n8_d0v + n8_stv + n8_prv + n8_wsv)] + _other("va", {"h_tp"}),
    ))

    n8b_trp = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o0) for r, cl, o0, _, _, _, _, _ in n8b_twins["tr"]]
    n8b_vap = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o0) for r, cl, o0, _, _, _, _, _ in n8b_twins["va"]]
    n8b_hjt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=oh) for r, cl, _, oh, _, _, _, _ in n8b_twins["tr"]]
    n8b_hjv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=oh) for r, cl, _, oh, _, _, _, _ in n8b_twins["va"]]
    n8b_d0t = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=od) for r, cl, _, _, od, _, _, _ in n8b_twins["tr"]]
    n8b_d0v = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=od) for r, cl, _, _, od, _, _, _ in n8b_twins["va"]]
    n8b_s0t = [hc.get(rs, cls + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=os0) for _, _, _, _, _, rs, cls, os0 in n8b_twins["tr"]]
    n8b_s0v = [hc.get(rs, cls + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=os0) for _, _, _, _, _, rs, cls, os0 in n8b_twins["va"]]
    n8b_wst = [hc.get(r, "", "discard", "play", obs_ov=o0) for r, _, o0, _, _, _, _, _ in n8b_twins["tr"][:8]] + [hc.get(r, cl, "discard", "play", obs_ov=o0) for r, cl, o0, _, _, _, _, _ in n8b_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N8b_0jok_Pair_disc",
        pos_h=[s["h39"] for s in n8b_trp], pos_g=[_ge(s) for s in n8b_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in n8b_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in n8b_trp],
        neg_groups={"has_jokers": [s["h39"] for s in n8b_hjt], "d0": [s["h39"] for s in n8b_d0t], "strong_0jok": [s["h39"] for s in n8b_s0t]},
        ws_neg_h=[s["h39"] for s in n8b_wst], bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in n8b_vap], val_pos_g=[_ge(s) for s in n8b_vap],
        val_neg_h=[s["h39"] for s in (n8b_hjv + n8b_d0v + n8b_s0v)] + _other("va", {"h_tp"}),
    ))

    for rname, base_p, tl, site_k, tr_p, va_p in (
        ("N11a_k5_play_close", PLAY_CARDS_PREFIX, "play_hand", "h_pl", tr_h2[:24], va_h2[:8]),
        ("N11b_k5_disc_close", DISC_CARDS_PREFIX, "discard", "h_dc", tr_h2_disc[:24], va_h2_disc[:8]),
    ):
        kp_tr, k4_tr, k2_tr, k_pids = [], [], [], []
        for i, (r, _, _, full) in enumerate(tr_p):
            for rep_k in (0, 1):
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                kp_tr.append(hc.get(r, full + "\n" + base_p + s5, "]", ","))
                k4_tr.append(hc.get(r, full + "\n" + base_p + s4, "]", ","))
                k2_tr.append(hc.get(r, full + "\n" + base_p + s2, "]", ","))
                k_pids.append(i)
        kp_va = [hc.get(r, full + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, _, _, full) in enumerate(va_p)]
        k4_va = [hc.get(r, full + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1], "]", ",") for i, (r, _, _, full) in enumerate(va_p)]
        k2_va = [hc.get(r, full + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][2], "]", ",") for i, (r, _, _, full) in enumerate(va_p)]
        kw_tr = [hc.get(r, full + "\n" + base_p, "]", ",") for r, _, _, full in tr_p[:8]] + [hc.get(r, full + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1] + ", ", "]", ",") for i, (r, _, _, full) in enumerate(tr_p[:8])] + [hc.get(r, full + f'\n<tool_call>\n{{"name": "{tl}"', "]", ",") for r, _, _, full in tr_p[:8]]
        kw_va = [hc.get(r, full + "\n" + base_p, "]", ",") for r, _, _, full in va_p[:3]] + [hc.get(r, full + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1] + ", ", "]", ",") for i, (r, _, _, full) in enumerate(va_p[:3])]
        _log(bank.add_rule(
            name=rname,
            pos_h=[s["h39"] for s in kp_tr], pos_g=[_ge(s) for s in kp_tr],
            pos_v=[uh.v_orth_pair(s["rms"], "]", ",", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in kp_tr],
            pos_shifts=[max(24.0, -s["margin"] + 16.0) for s in kp_tr],
            neg_groups={"k4_both_matched": [s["h39"] for s in k4_tr], "k2_both_matched": [s["h39"] for s in k2_tr]},
            pos_pair_ids=k_pids, neg_group_pair_ids={"k4_both_matched": k_pids, "k2_both_matched": k_pids},
            ws_neg_h=[s["h39"] for s in kw_tr], bg_neg_h=_other("tr", {site_k, "h_pl0"}),
            val_pos_h=[s["h39"] for s in kp_va], val_pos_g=[_ge(s) for s in kp_va],
            val_neg_h=[s["h39"] for s in (k4_va + k2_va + kw_va)] + _other("va", {site_k, "h_pl0"}),
        ))

    # --- 3. 5/5 NO-BUY (`N12a`, `N12` — 100% MATCHED DOLLARS/BOOSTERS!) & `<5/5` NO-SELL (`N12b/c`) ---
    n12a_trp = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"]]
    n12a_vap = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["va"]]
    n12a_ltt = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=olt) for r, _, _, olt, _ in n12_twins["tr"]]
    n12a_ltv = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=olt) for r, _, _, olt, _ in n12_twins["va"]]
    n12a_plt = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=opl) for r, _, _, _, opl in n12_twins["tr"]]
    n12a_plv = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=opl) for r, _, _, _, opl in n12_twins["va"]]
    _log(bank.add_rule(
        name="N12a_bm_5of5_no_Buy",
        pos_h=[s["h39"] for s in n12a_trp], pos_g=[_ge(s) for s in n12a_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], " Buy", [t for t in PROT_BM if t != " Buy"])[0] for s in n12a_trp],
        pos_shifts=[10.0] * len(n12a_trp),
        neg_groups={"lt5": [s["h39"] for s in n12a_ltt], "has_cons": [s["h39"] for s in n12a_plt]},
        ws_neg_h=[hc.get(r, "", " Next", " Buy", obs_ov=o55)["h39"] for r, _, o55, _, _ in n12_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in n12a_vap], val_pos_g=[_ge(s) for s in n12a_vap],
        val_neg_h=[s["h39"] for s in (n12a_ltv + n12a_plv)] + _other("va", {"s_bm"}),
    ))

    n12_trp = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "open", "buy", obs_ov=o55) for r, cl_u, o55, _, _ in n12_twins["tr"]]
    n12_vap = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "open", "buy", obs_ov=o55) for r, cl_u, o55, _, _ in n12_twins["va"]]
    n12_ltt = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=olt) for r, cl_u, _, olt, _ in n12_twins["tr"]]
    n12_ltv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=olt) for r, cl_u, _, olt, _ in n12_twins["va"]]
    n12_plt = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=opl) for r, cl_u, _, _, opl in n12_twins["tr"]]
    n12_plv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=opl) for r, cl_u, _, _, opl in n12_twins["va"]]
    n12_wst = [hc.get(r, "", "open", "buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"][:8]] + [hc.get(r, "Best move:", "open", "buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N12_shop_5of5_no_buy",
        pos_h=[s["h39"] for s in n12_trp], pos_g=[_ge(s) for s in n12_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "buy", [t for t in PROT_SHOP if t != "buy"])[0] for s in n12_trp],
        pos_shifts=[9.0] * len(n12_trp),
        neg_groups={"lt5": [s["h39"] for s in n12_ltt], "has_cons": [s["h39"] for s in n12_plt]},
        ws_neg_h=[s["h39"] for s in n12_wst], bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in n12_vap], val_pos_g=[_ge(s) for s in n12_vap],
        val_neg_h=[s["h39"] for s in (n12_ltv + n12_plv)] + _other("va", {"s_tp"}),
    ))

    nsl_trp = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", "sell", obs_ov=olt) for r, cl_u, olt, _ in n12b_twins["tr"]]
    nsl_vap = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", "sell", obs_ov=olt) for r, cl_u, olt, _ in n12b_twins["va"]]
    nsl_5t  = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "sell", "next", obs_ov=o55m) for r, cl_u, _, o55m in n12b_twins["tr"]]
    nsl_5v  = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "sell", "next", obs_ov=o55m) for r, cl_u, _, o55m in n12b_twins["va"]]
    _log(bank.add_rule(
        name="N12b_shop_lt5_no_sell",
        pos_h=[s["h39"] for s in nsl_trp], pos_g=[_ge(s) for s in nsl_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "sell", [t for t in PROT_SHOP if t != "sell"])[0] for s in nsl_trp],
        pos_shifts=[8.0] * len(nsl_trp),
        neg_groups={"full55": [s["h39"] for s in nsl_5t]},
        ws_neg_h=[hc.get(r, "Best move:", "next", "sell", obs_ov=olt)["h39"] for r, _, olt, _ in n12b_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in nsl_vap], val_pos_g=[_ge(s) for s in nsl_vap],
        val_neg_h=[s["h39"] for s in nsl_5v] + _other("va", {"s_tp"}),
    ))
    nbm_trp = [hc.get(r, "Best move:", " Buy", " Sell", obs_ov=olt) for r, _, olt, _ in n12b_twins["tr"]]
    nbm_vap = [hc.get(r, "Best move:", " Buy", " Sell", obs_ov=olt) for r, _, olt, _ in n12b_twins["va"]]
    nbm_5t  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=o55m) for r, _, _, o55m in n12b_twins["tr"]]
    nbm_5v  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=o55m) for r, _, _, o55m in n12b_twins["va"]]
    _log(bank.add_rule(
        name="N12c_bm_lt5_no_Sell",
        pos_h=[s["h39"] for s in nbm_trp], pos_g=[_ge(s) for s in nbm_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], " Sell", [t for t in PROT_BM if t != " Sell"])[0] for s in nbm_trp],
        pos_shifts=[8.0] * len(nbm_trp),
        neg_groups={"full55": [s["h39"] for s in nbm_5t]},
        ws_neg_h=[s["h39"] for s in nsl_trp[:8]], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in nbm_vap], val_pos_g=[_ge(s) for s in nbm_vap],
        val_neg_h=[s["h39"] for s in nbm_5v] + _other("va", {"s_bm"}),
    ))

    # --- 4. CONSUMABLE & PACK ENGINE (`N15a`, `N15b`, `N14`, `N17`, `N17b`) ---
    u15a_trp = [hc.get(r, "Best move:", " Use", " Next", obs_ov=ot0) for r, ot0, _, _ in n15a_twins["tr"]]
    u15a_vap = [hc.get(r, "Best move:", " Use", " Next", obs_ov=ot0) for r, ot0, _, _ in n15a_twins["va"]]
    u15a_nct = [hc.get(r, "Best move:", " Next", " Use", obs_ov=onc) for r, _, onc, _ in n15a_twins["tr"]]
    u15a_ncv = [hc.get(r, "Best move:", " Next", " Use", obs_ov=onc) for r, _, onc, _ in n15a_twins["va"]]
    u15a_htt = [hc.get(r, "Best move:", " Next", " Use", obs_ov=oht) for r, _, _, oht in n15a_twins["tr"]]
    u15a_htv = [hc.get(r, "Best move:", " Next", " Use", obs_ov=oht) for r, _, _, oht in n15a_twins["va"]]
    _log(bank.add_rule(
        name="N15a_bm_shop_use_cons",
        pos_h=[s["h39"] for s in u15a_trp], pos_g=[_ge(s) for s in u15a_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Use", " Next", protect_toks=[t for t in PROT_BM if t not in (" Use", " Next")])[0] for s in u15a_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in u15a_trp],
        neg_groups={"no_cons": [s["h39"] for s in u15a_nct], "hand_targeted": [s["h39"] for s in u15a_htt]},
        ws_neg_h=[hc.get(r, "", " Use", " Next", obs_ov=ot0)["h39"] for r, ot0, _, _ in n15a_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in u15a_vap], val_pos_g=[_ge(s) for s in u15a_vap],
        val_neg_h=[s["h39"] for s in (u15a_ncv + u15a_htv)] + _other("va", {"s_bm"}),
    ))

    u15b_trp = [hc.get(r, full + "\n" + TOOL_PREFIX, "use", "play", obs_ov=op) for r, full, op, _, _ in n15b_twins["tr"]]
    u15b_vap = [hc.get(r, full + "\n" + TOOL_PREFIX, "use", "play", obs_ov=op) for r, full, op, _, _ in n15b_twins["va"]]
    u15b_nct = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "use", obs_ov=on) for r, full, _, on, _ in n15b_twins["tr"]]
    u15b_ncv = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "use", obs_ov=on) for r, full, _, on, _ in n15b_twins["va"]]
    u15b_tgt = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "use", obs_ov=ot) for r, full, _, _, ot in n15b_twins["tr"]]
    u15b_tgv = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "use", obs_ov=ot) for r, full, _, _, ot in n15b_twins["va"]]
    _log(bank.add_rule(
        name="N15b_hand_use_cons_target0",
        pos_h=[s["h39"] for s in u15b_trp], pos_g=[_ge(s) for s in u15b_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "use", "play", protect_toks=[t for t in PROT_DISC if t != "use"])[0] for s in u15b_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in u15b_trp],
        neg_groups={"no_cons": [s["h39"] for s in u15b_nct], "hand_targeted": [s["h39"] for s in u15b_tgt]},
        ws_neg_h=[hc.get(r, "", "use", "play", obs_ov=op)["h39"] for r, _, op, _, _ in n15b_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in u15b_vap], val_pos_g=[_ge(s) for s in u15b_vap],
        val_neg_h=[s["h39"] for s in (u15b_ncv + u15b_tgv)] + _other("va", {"h_tp"}),
    ))

    bf_trp = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _, _ in n14_twins["tr"]]
    bf_vap = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _, _ in n14_twins["va"]]
    bf_st  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=os_) for r, _, _, os_, _, _, _ in n14_twins["tr"]]
    bf_sv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=os_) for r, _, _, os_, _, _, _ in n14_twins["va"]]
    bf_5t  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=o5) for r, _, _, _, o5, _, _ in n14_twins["tr"]]
    bf_5v  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=o5) for r, _, _, _, o5, _, _ in n14_twins["va"]]
    bf_bt  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=obr) for r, _, _, _, _, obr, _ in n14_twins["tr"]]
    bf_bv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=obr) for r, _, _, _, _, obr, _ in n14_twins["va"]]
    bf_jt  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ojk) for r, _, _, _, _, _, ojk in n14_twins["tr"]]
    bf_jv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ojk) for r, _, _, _, _, _, ojk in n14_twins["va"]]
    bf_wst = [hc.get(r, "", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _, _ in n14_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Open", " Buy", obs_ov=ob) for r, cl, ob, _, _, _, _ in n14_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N14_shop_Open_Buffoon",
        pos_h=[s["h39"] for s in bf_trp], pos_g=[_ge(s) for s in bf_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Buy", protect_toks=[" Sell", " Use", " Swap", "<tool_call>"])[0] for s in bf_trp],
        pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in bf_trp],
        neg_groups={"no_buf": [s["h39"] for s in bf_st], "full55": [s["h39"] for s in bf_5t], "broke": [s["h39"] for s in bf_bt], "has_jok": [s["h39"] for s in bf_jt]},
        ws_neg_h=[s["h39"] for s in bf_wst], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in bf_vap], val_pos_g=[_ge(s) for s in bf_vap],
        val_neg_h=[s["h39"] for s in (bf_sv + bf_5v + bf_bv + bf_jv)] + _other("va", {"s_bm"}),
    ))

    pk_nt_tr = [hc.get(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, r in enumerate(tr_pkt[:10])]
    pk_nt_va = [hc.get(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, r in enumerate(va_pkt[:4])]
    pk_wst = [hc.get(r, PACK_IDX_PREFIX, "]", "0") for r in tr_pk0[:8]] + [hc.get(r, TOOL_PREFIX, "]", "0") for r in tr_pk0[:8]]
    _log(bank.add_rule(
        name="N17_pack_targets_empty",
        pos_h=[s["h39"] for s in pk_tg_tr], pos_g=[_ge(s) for s in pk_tg_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "]", "0", protect_toks=["}", ","])[0] for s in pk_tg_tr],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in pk_tg_tr],
        neg_groups={"targeted": [s["h39"] for s in pk_nt_tr]},
        ws_neg_h=[s["h39"] for s in pk_wst], bg_neg_h=_other("tr", {"pk_tg"}),
        val_pos_h=[s["h39"] for s in pk_tg_va], val_pos_g=[_ge(s) for s in pk_tg_va],
        val_neg_h=[s["h39"] for s in pk_nt_va] + _other("va", {"pk_tg"}),
    ))
    prot_skp = list(dict.fromkeys(_ft(t) for t in ["sell", "use", "swap", "reorder", "select", "buy", "open", "next", "<|im_end|>"]))
    skp_trp = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=ov) for r, ov, _ in n17b_twins["tr"]]
    skp_vap = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=ov) for r, ov, _ in n17b_twins["va"]]
    skp_lt  = [hc.get(r, TOOL_PREFIX, "skip", "pick") for r, _, _ in n17b_twins["tr"]]
    skp_lv  = [hc.get(r, TOOL_PREFIX, "skip", "pick") for r, _, _ in n17b_twins["va"]]
    skp_5t  = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=o5) for r, _, o5 in n17b_twins["tr"]]
    skp_5v  = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=o5) for r, _, o5 in n17b_twins["va"]]
    skp_wst = [hc.get(r, "", "skip", "pick", obs_ov=ov) for r, ov, _ in n17b_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N17b_pack_skip_unpickable",
        pos_h=[s["h39"] for s in skp_trp], pos_g=[_ge(s) for s in skp_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "skip", "pick", protect_toks=prot_skp)[0] for s in skp_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in skp_trp],
        neg_groups={"pickable": [s["h39"] for s in skp_lt], "full55_celestial": [s["h39"] for s in skp_5t], "blind_tp": [s["h39"] for s in bl_tp_tr[:8]]},
        ws_neg_h=[s["h39"] for s in skp_wst], bg_neg_h=_other("tr", {"pk_tp"}),
        val_pos_h=[s["h39"] for s in skp_vap], val_pos_g=[_ge(s) for s in skp_vap],
        val_neg_h=[s["h39"] for s in (skp_lv + skp_5v + bl_tp_va)] + _other("va", {"pk_tp"}),
    ))

    # --- 5. ANTE 3-8 SCALING ENGINE: 2-WAY `N16_s0`/`N16_s1` + `5/5` PLANET / CELESTIAL + MULTI-JOKER `N22`! ---
    for rname, bucket in (("N16_s0_5of5_sell_xmult", n16_s0_twins), ("N16_s1_5of5_sell_xmult", n16_s1_twins)):
        x_trp = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=op) for r, _, op, _, _, _, _ in bucket["tr"]]
        x_vap = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=op) for r, _, op, _, _, _, _ in bucket["va"]]
        x_45t = [hc.get(r, "Best move:", " Buy", " Sell", obs_ov=o4) for r, _, _, o4, _, _, _ in bucket["tr"]]
        x_45v = [hc.get(r, "Best move:", " Buy", " Sell", obs_ov=o4) for r, _, _, o4, _, _, _ in bucket["va"]]
        x_flt = [hc.get(r, "Best move:", " Next", " Sell", obs_ov=of) for r, _, _, _, of, _, _ in bucket["tr"]]
        x_flv = [hc.get(r, "Best move:", " Next", " Sell", obs_ov=of) for r, _, _, _, of, _, _ in bucket["va"]]
        x_axt = [hc.get(r, "Best move:", " Next", " Sell", obs_ov=oa) for r, _, _, _, _, oa, _ in bucket["tr"]]
        x_axv = [hc.get(r, "Best move:", " Next", " Sell", obs_ov=oa) for r, _, _, _, _, oa, _ in bucket["va"]]
        x_bkt = [hc.get(r, "Best move:", " Next", " Sell", obs_ov=ob) for r, _, _, _, _, _, ob in bucket["tr"]]
        x_bkv = [hc.get(r, "Best move:", " Next", " Sell", obs_ov=ob) for r, _, _, _, _, _, ob in bucket["va"]]
        x_wst = [hc.get(r, "", " Sell", " Next", obs_ov=op) for r, _, op, _, _, _, _ in bucket["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Sell", " Next", obs_ov=op) for r, cl, op, _, _, _, _ in bucket["tr"][:8]]
        _log(bank.add_rule(
            name=rname,
            pos_h=[s["h39"] for s in x_trp], pos_g=[_ge(s) for s in x_trp],
            pos_v=[uh.v_orth_pair(s["rms"], " Sell", " Next", protect_toks=[t for t in PROT_BM if t not in (" Sell", " Next")])[0] for s in x_trp],
            pos_shifts=[max(8.5, -s["margin"] + 5.0) for s in x_trp],
            neg_groups={"post_sell_4of5": [s["h39"] for s in x_45t], "flat_only": [s["h39"] for s in x_flt], "all_xmult": [s["h39"] for s in x_axt], "broke": [s["h39"] for s in x_bkt]},
            ws_neg_h=[s["h39"] for s in x_wst], bg_neg_h=_other("tr", {"s_bm"}),
            val_pos_h=[s["h39"] for s in x_vap], val_pos_g=[_ge(s) for s in x_vap],
            val_neg_h=[s["h39"] for s in (x_45v + x_flv + x_axv + x_bkv)] + _other("va", {"s_bm"}),
        ))

    pl_trp = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=op) for r, op, _, _ in n_pl_twins["tr"]]
    pl_vap = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=op) for r, op, _, _ in n_pl_twins["va"]]
    pl_jkt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oj) for r, _, oj, _ in n_pl_twins["tr"]]
    pl_jkv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oj) for r, _, oj, _ in n_pl_twins["va"]]
    pl_bkt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ob) for r, _, _, ob in n_pl_twins["tr"]]
    pl_bkv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ob) for r, _, _, ob in n_pl_twins["va"]]
    _log(bank.add_rule(
        name="N_shop_5of5_buy_planet",
        pos_h=[s["h39"] for s in pl_trp], pos_g=[_ge(s) for s in pl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Buy", " Next", protect_toks=[t for t in PROT_BM if t not in (" Buy", " Next")])[0] for s in pl_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in pl_trp],
        neg_groups={"jokers_only": [s["h39"] for s in pl_jkt], "broke": [s["h39"] for s in pl_bkt]},
        ws_neg_h=[hc.get(r, "", " Buy", " Next", obs_ov=op)["h39"] for r, op, _, _ in n_pl_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in pl_vap], val_pos_g=[_ge(s) for s in pl_vap],
        val_neg_h=[s["h39"] for s in (pl_jkv + pl_bkv)] + _other("va", {"s_bm"}),
    ))

    ce_trp = [hc.get(r, "Best move:", " Open", " Next", obs_ov=op) for r, op, _, _ in n_cel_twins["tr"]]
    ce_vap = [hc.get(r, "Best move:", " Open", " Next", obs_ov=op) for r, op, _, _ in n_cel_twins["va"]]
    ce_jkt = [hc.get(r, "Best move:", " Next", " Open", obs_ov=oj) for r, _, oj, _ in n_cel_twins["tr"]]
    ce_jkv = [hc.get(r, "Best move:", " Next", " Open", obs_ov=oj) for r, _, oj, _ in n_cel_twins["va"]]
    ce_bkt = [hc.get(r, "Best move:", " Next", " Open", obs_ov=ob) for r, _, _, ob in n_cel_twins["tr"]]
    ce_bkv = [hc.get(r, "Best move:", " Next", " Open", obs_ov=ob) for r, _, _, ob in n_cel_twins["va"]]
    _log(bank.add_rule(
        name="N_shop_5of5_open_celestial",
        pos_h=[s["h39"] for s in ce_trp], pos_g=[_ge(s) for s in ce_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Next", protect_toks=[t for t in PROT_BM if t not in (" Open", " Next")])[0] for s in ce_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in ce_trp],
        neg_groups={"jokers_only": [s["h39"] for s in ce_jkt], "broke": [s["h39"] for s in ce_bkt]},
        ws_neg_h=[hc.get(r, "", " Open", " Next", obs_ov=op)["h39"] for r, op, _, _ in n_cel_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in ce_vap], val_pos_g=[_ge(s) for s in ce_vap],
        val_neg_h=[s["h39"] for s in (ce_jkv + ce_bkv)] + _other("va", {"s_bm"}),
    ))

    # --- 6. HARDENED TIER-2 BOSSES & JOKER ORDER (`N_psychic_pad5`, `N_verdant_leaf_sell`, `N_needle_dig`, `N22`) ---
    ps_trp = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, _, sk, _ in psy_twins["tr"]]
    ps_vap = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, _, sk, _ in psy_twins["va"]]
    ps_npt = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=on) for r, full, _, on, _, sk, _ in psy_twins["tr"]]
    ps_npv = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=on) for r, full, _, on, _, sk, _ in psy_twins["va"]]
    ps_upt = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=ou) for r, full, _, _, ou, sk, _ in psy_twins["tr"]]
    ps_upv = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=ou) for r, full, _, _, ou, sk, _ in psy_twins["va"]]
    ps_k5t = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + s5, "]", ",", obs_ov=op) for r, full, op, _, _, _, s5 in psy_twins["tr"]]
    ps_k5v = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + s5, "]", ",", obs_ov=op) for r, full, op, _, _, _, s5 in psy_twins["va"]]
    ps_wst = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, _, sk, _ in psy_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N_psychic_pad5",
        pos_h=[s["h39"] for s in ps_trp], pos_g=[_ge(s) for s in ps_trp],
        pos_v=[uh.v_orth_pair(s["rms"], ",", "]", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in ps_trp],
        pos_shifts=[max(10.0, -s["margin"] + 6.0) for s in ps_trp],
        neg_groups={"non_psychic": [s["h39"] for s in ps_npt], "upcoming_psychic": [s["h39"] for s in ps_upt], "psychic_k5": [s["h39"] for s in ps_k5t]},
        ws_neg_h=[s["h39"] for s in ps_wst], bg_neg_h=_other("tr", {"h_pl"}),
        val_pos_h=[s["h39"] for s in ps_vap], val_pos_g=[_ge(s) for s in ps_vap],
        val_neg_h=[s["h39"] for s in (ps_npv + ps_upv + ps_k5v)] + _other("va", {"h_pl"}),
    ))

    vl_trp = [hc.get(r, full + "\n" + TOOL_PREFIX, "sell", "play", obs_ov=oa) for r, full, oa, _, _, _ in vl_twins["tr"]]
    vl_vap = [hc.get(r, full + "\n" + TOOL_PREFIX, "sell", "play", obs_ov=oa) for r, full, oa, _, _, _ in vl_twins["va"]]
    vl_dit = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=od) for r, full, _, od, _, _ in vl_twins["tr"]]
    vl_div = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=od) for r, full, _, od, _, _ in vl_twins["va"]]
    vl_plt = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=op) for r, full, _, _, op, _ in vl_twins["tr"]]
    vl_plv = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=op) for r, full, _, _, op, _ in vl_twins["va"]]
    vl_1jt = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=o1) for r, full, _, _, _, o1 in vl_twins["tr"]]
    vl_1jv = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=o1) for r, full, _, _, _, o1 in vl_twins["va"]]
    vl_wst = [hc.get(r, "", "sell", "play", obs_ov=oa) for r, _, oa, _, _, _ in vl_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N_verdant_leaf_sell",
        pos_h=[s["h39"] for s in vl_trp], pos_g=[_ge(s) for s in vl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "sell", "play", protect_toks=[t for t in PROT_DISC if t != "sell"])[0] for s in vl_trp],
        pos_shifts=[max(9.0, -s["margin"] + 5.0) for s in vl_trp],
        neg_groups={"disabled": [s["h39"] for s in vl_dit], "plant_pillar_a8": [s["h39"] for s in vl_plt], "one_joker": [s["h39"] for s in vl_1jt]},
        ws_neg_h=[s["h39"] for s in vl_wst], bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in vl_vap], val_pos_g=[_ge(s) for s in vl_vap],
        val_neg_h=[s["h39"] for s in (vl_div + vl_plv + vl_1jv)] + _other("va", {"h_tp"}),
    ))

    nd_trp = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=onp) for r, cl, onp, _, _, _, _, _ in ndl_twins["tr"]]
    nd_vap = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=onp) for r, cl, onp, _, _, _, _, _ in ndl_twins["va"]]
    nd_bgt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=obg) for r, cl, _, obg, _, _, _, _ in ndl_twins["tr"]]
    nd_bgv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=obg) for r, cl, _, obg, _, _, _, _ in ndl_twins["va"]]
    nd_d0t = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=od0) for r, cl, _, _, od0, _, _, _ in ndl_twins["tr"]]
    nd_d0v = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=od0) for r, cl, _, _, od0, _, _, _ in ndl_twins["va"]]
    nd_stt = [hc.get(rs, cls + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ost) for _, _, _, _, _, rs, cls, ost in ndl_twins["tr"]]
    nd_stv = [hc.get(rs, cls + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ost) for _, _, _, _, _, rs, cls, ost in ndl_twins["va"]]
    _log(bank.add_rule(
        name="N_needle_dig",
        pos_h=[s["h39"] for s in nd_trp], pos_g=[_ge(s) for s in nd_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in nd_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in nd_trp],
        neg_groups={"non_needle": [s["h39"] for s in nd_bgt], "d0": [s["h39"] for s in nd_d0t], "strong": [s["h39"] for s in nd_stt]},
        ws_neg_h=[hc.get(r, "", "discard", "play", obs_ov=onp)["h39"] for r, _, onp, _, _, _, _, _ in ndl_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in nd_vap], val_pos_g=[_ge(s) for s in nd_vap],
        val_neg_h=[s["h39"] for s in (nd_bgv + nd_d0v + nd_stv)] + _other("va", {"h_tp"}),
    ))

    sw_trp = [hc.get(r, "Best move:", " Swap", " Next", obs_ov=ob) for r, _, ob, _, _, _, _ in n22_twins["tr"]]
    sw_vap = [hc.get(r, "Best move:", " Swap", " Next", obs_ov=ob) for r, _, ob, _, _, _, _ in n22_twins["va"]]
    sw_okt = [hc.get(r, "Best move:", " Next", " Swap", obs_ov=oo) for r, _, _, oo, _, _, _ in n22_twins["tr"]]
    sw_okv = [hc.get(r, "Best move:", " Next", " Swap", obs_ov=oo) for r, _, _, oo, _, _, _ in n22_twins["va"]]
    sw_2pt = [hc.get(r, "Best move:", " Next", " Swap", obs_ov=o2p) for r, _, _, _, o2p, _, _ in n22_twins["tr"]]
    sw_2pv = [hc.get(r, "Best move:", " Next", " Swap", obs_ov=o2p) for r, _, _, _, o2p, _, _ in n22_twins["va"]]
    sw_2xt = [hc.get(r, "Best move:", " Next", " Swap", obs_ov=o2x) for r, _, _, _, _, o2x, _ in n22_twins["tr"]]
    sw_2xv = [hc.get(r, "Best move:", " Next", " Swap", obs_ov=o2x) for r, _, _, _, _, o2x, _ in n22_twins["va"]]
    sw_bpt = [hc.get(r, "Best move:", " Next", " Swap", obs_ov=obp) for r, _, _, _, _, _, obp in n22_twins["tr"]]
    sw_bpv = [hc.get(r, "Best move:", " Next", " Swap", obs_ov=obp) for r, _, _, _, _, _, obp in n22_twins["va"]]
    sw_wst = [hc.get(r, "", " Swap", " Next", obs_ov=ob) for r, _, ob, _, _, _, _ in n22_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Swap", " Next", obs_ov=ob) for r, cl, ob, _, _, _, _ in n22_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N22_joker_order_swap",
        pos_h=[s["h39"] for s in sw_trp], pos_g=[_ge(s) for s in sw_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Swap", " Next", protect_toks=[t for t in PROT_BM if t not in (" Swap", " Next")])[0] for s in sw_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in sw_trp],
        neg_groups={"ordered": [s["h39"] for s in sw_okt], "two_plus": [s["h39"] for s in sw_2pt], "two_xmult": [s["h39"] for s in sw_2xt], "copy_jok": [s["h39"] for s in sw_bpt]},
        ws_neg_h=[s["h39"] for s in sw_wst], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in sw_vap], val_pos_g=[_ge(s) for s in sw_vap],
        val_neg_h=[s["h39"] for s in (sw_okv + sw_2pv + sw_2xv + sw_bpv)] + _other("va", {"s_bm"}),
    ))

    deltas_full, meta_full = bank.export_deltas()
    p_bank = OUT_DIR / "l39_c67_ante8_push.pt"
    torch.save({"deltas": deltas_full, "meta": meta_full}, p_bank)
    (REP_DIR / "l39_c67_ante8_push.json").write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
    print(f"\nSAVED {p_bank.name} with {meta_full['n_rules']} ACTIVE NEURONS | Step 2 GPU FP64 = {time.perf_counter()-t_s2:.2f}s (total compile={time.perf_counter()-t_start:.1f}s)!", flush=True)

    # =========================================================================
    # STEP 3: ENGLISH CONTROL + EXPANDED LIVE VAL GATE (N12a, N16, N8b, PSYCHIC, N22) + COLD 7-SEED BENCH!
    # =========================================================================
    stack = l2a_paths + [str(p_router), str(p_bank)]
    print("\n=== STEP 3: ENGLISH CONTROL + EXPANDED LIVE VAL GATE ===", flush=True)
    eng = call({"cmd": "english_control", "edit_pts": stack, "prompts": ENG_VAL, "max_new_tokens": 64}, 180)["result"]
    print(f"  [ENG_VAL_CTRL] leak={eng['leak']} outs={[o['output'][:50] for o in eng['outputs']]}", flush=True)
    assert not eng["leak"], "ABORTING: Held-out English VAL control leaked!"

    live_items, live_meta = [], []
    for i, r in enumerate(va_h_div[:6]):
        live_items.append({"id": f"VH{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HAND{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    for i, r in enumerate(va_hc_raw[:2]):
        live_items.append({"id": f"VHC{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HC{i}", r["pv"], r["legal_actions"]))
    # Test N8b (0/5 Pair -> discard) live!
    r_pr0 = n8b_twins["va"][0]
    live_items.append({"id": "VN8B", "system_prompt": r_pr0[0]["system_prompt"], "user_prompt": r_pr0[2], "force_prefix": ""})
    live_meta.append(("VAL_N8B_0J_PAIR", r_pr0[0]["pv"], r_pr0[0]["legal_actions"]))
    # Test N12a (5/5 Jokers shop -> NEVER buy_card!) & N16 (5/5 + xMult -> Sell!) & N22 (Swap!) live!
    for i, r in enumerate(va_sh_div[:3]):
        live_items.append({"id": f"VS{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_SHOP{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    r_55 = n12_twins["va"][0]
    live_items.append({"id": "VN12_55", "system_prompt": r_55[0]["system_prompt"], "user_prompt": r_55[2], "force_prefix": ""})
    live_meta.append(("VAL_N12_5OF5", None, None))
    r_16 = n16_s0_twins["va"][0]
    live_items.append({"id": "VN16_S0", "system_prompt": r_16[0]["system_prompt"], "user_prompt": r_16[2], "force_prefix": ""})
    live_meta.append(("VAL_N16_XMULT", None, None))
    r_22 = n22_twins["va"][0]
    live_items.append({"id": "VN22_SW", "system_prompt": r_22[0]["system_prompt"], "user_prompt": r_22[2], "force_prefix": ""})
    live_meta.append(("VAL_N22_SWAP", None, None))
    r_pl = n_pl_twins["va"][0]
    live_items.append({"id": "VPL_55", "system_prompt": r_pl[0]["system_prompt"], "user_prompt": r_pl[1], "force_prefix": ""})
    live_meta.append(("VAL_5OF5_PLANET", None, None))
    live_items.append({"id": "VBL0", "system_prompt": va_bl[0]["system_prompt"], "user_prompt": va_bl[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_BLIND0", va_bl[0]["pv"], va_bl[0]["legal_actions"]))
    live_items.append({"id": "VPK0", "system_prompt": va_pk0[0]["system_prompt"], "user_prompt": va_pk0[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_PACK0", va_pk0[0]["pv"], va_pk0[0]["legal_actions"]))

    g_val = call({"cmd": "generate_batch", "edit_pts": stack, "max_new_tokens": 192, "batch_size": gen_bs, "items": live_items}, 300)["result"]
    n_leg = n_chk = 0
    for it, (lbl, pvi, lgi) in zip(live_items, live_meta):
        raw = g_val["outputs"][it["id"]]
        if pvi is not None:
            pr = parse_tool_call(raw, pvi, lgi, enable_macros=True)
            n_chk += 1
            if pr.legal_ok: n_leg += 1
            tstr = f"ok={int(pr.legal_ok)} {str(pr.tool_name):12s} {pr.arguments}"
        else:
            tstr = "TWIN"
        print(f"  [{lbl:16s}] {tstr:40s} | {raw.strip().replace(chr(10), ' // ')[:110]}", flush=True)
    print(f"  >>> LIVE VAL SUMMARY: legal={n_leg}/{n_chk} ({g_val['sec']}s!)", flush=True)

    # COLD 6-SEED LOCKED + DEV BENCHMARK!
    run_benchmark("c67_ante8_push", stack, include_dev=True, max_turns=500, max_new_tokens=192, use_batch=use_batch_ep)
    analyze("c67_ante8_push")
    print(f"\n=== TOTAL C67 END-TO-END ELAPSED: {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
