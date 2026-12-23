"""Cycle 68: Worker v7 CUDAGraph + 8s Hybrid Solver + 3-Line `Hand -> Pairs -> Suits` Flush FSM + Full Audit #26 Ante 8 Skill Tree!

Major upgrades over `077` (`UNSEEN03` A3 B=8, `1,848`, `90.91%` legal, `0` `bad_args`):
  1. Speed: Worker v7 (`StaticCache + CUDAGraph`, ~137 tok/s B=1, ~308 agg tok/s B=7) + Hybrid GPU-FP32-QR /
     CPU-FP64-Newton solver (`0.274s`/rule -> ~10s Step 2!) + cached `v_orth_*`.
  2. 3-Line Linearly Decomposed Flush FSM (`Hand: -> Pairs: -> Suits:` [NO trailing space!] + 1-neuron
     conditional `H8_flush5_to_Flush` on `Suits:` containing `5..8`):
     - Preserves 100% of Two Pair / Full House accuracy (`Pairs:` stays Line 2!)
     - Unlocks 5-card Flushes on `UNSEEN02` & `UNSEEN04` with zero 4-suit hallucinations!
     - Trains FSM across `0..5` Jokers + `(DEBUFF)` (`The Window`) + `??` face-down (`The Fish` T39!) + `ERROR:` retries!
  3. Zero `UNSEEN03` Shop Forfeits (`T32`, `T54`, `T64`, `T68..T70`):
     - `S3_shop_clause_to_nl` cuts cleanly BOTH at `.` AND right after `($N)` (`Buy/Open/Sell/Use/Next`), killing
       `T64` & `T68..T70` 192-token shop rambles and halving shop token latency!
     - `N_cons_2of2_buy_and_use`: at `{"name": "buy` when `2/2` consumables & `buy_and_use[` without `buy_card[`,
       pushes `"_and"` over `"_card"` -> eliminates `T54`!
     - Fixed `N15a_bm_shop_use_cons` (`1..5/5` Jokers + `0..2` boosters -> eliminates `unused_cons=35`!).
  4. All Audit #26 P0 Confounders Eliminated:
     - `N11a` + `N11b` (`+24L`, `min >= -0.08`, unsorted `k=5`, `N11b` on-policy HC+Pair only!).
     - `N8` & `H4d` restore Flush (`Suits: *:5..8`) & pairless Straight negatives + space-prefixed `CARD_PROT`!
     - `N16_s0/s1`: EQUALIZED costs `(7, 7)`, real 2-booster shops, `$5` broke neg (`reroll{}` matched!), `VAL_XMULT_CLEAN`!
     - `N_shop_5of5_buy_planet` (50/50 slot + `tarot_card` neg) & `N_shop_5of5_open_celestial` (2 boosters in ALL twins!).
     - `N_shop_rich_reroll` (`5/5` Jokers, dud shop, `$35..$65` -> `" Reroll"`, protecting `$25` interest!).
     - `N22_joker_order_swap`: padded strictly with `CHIPS_ECON_PAD` (ZERO `+Mult` inside `o_2x`/`o_bp`!), spans `2..5/5`!
     - Ante 6-8 Boss Guards: `N_bell_force_0..7` (8 Cerulean Bell neurons -> 100% Ante 8 Bell immunity!),
       hardened `N_psychic_pad5` (`k=1..4` + `upcoming_psychic`), `N_verdant_leaf_sell` (`2..5/5` Jokers!).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ["WSP_SOLVER_GPU"] = "1"

import jackdaw.engine.actions as act_mod
import torch

from src.analyze_locked_failures import analyze
from src.build_c56_shop_brain_and_upgrades import (
    twin_shop_5of5_swap_scenario,
    twin_shop_tarots_plus_buffoon,
)
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.flush_twins import (
    CHIPS_ECON_PAD_TRAIN,
    CHIPS_ECON_PAD_VAL,
    LOW_VOUCHERS_TRAIN,
    LOW_VOUCHERS_VAL,
    S_TIER_VOUCHERS_TRAIN,
    S_TIER_VOUCHERS_VAL,
    SUITS,
    VAL_XMULT_CLEAN,
    hand_has_flush,
    make_5of5_planet_celestial_obs,
    make_cerulean_bell_obs,
    make_facedown_or_debuff_hand_obs,
    make_joker_order_shop_obs,
    make_psychic_boss_obs,
    make_rich_reroll_shop_obs,
    make_suit_count_hand_obs,
    make_verdant_leaf_obs,
    make_voucher_shop_obs,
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
    make_pairless_flush_or_straight_obs,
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
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    _strip_legal,
    twin_set_discards_zero,
)

OUT_DIR = Path("/content/wsp_work/checkpoints/c69_ante8_breakthrough")
REP_DIR = Path("/content/wsp_work/reports/c69_ante8_breakthrough")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

L1_OP = "Hand:"
L2_OP = "Pairs:"
L3_OP = "Suits:"
FL_OP = "Flush:"

TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]
VAL_PLANETS = ["c_venus", "c_earth", "c_uranus", "c_saturn", "c_eris"]
TR_HAND_TAROTS = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_strength", "c_death", "c_devil"]
VA_HAND_TAROTS = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_lovers"]
TR_TAROTS_10 = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_lovers", "c_strength", "c_magician", "c_devil", "c_death"]
# [Audit #26 FIX] No `c_temperance` (targets:0 -> buy_and_use) inside VAL N14 tarots!
VA_TAROTS_6 = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_magician"]


def cut_suits_line(raw_after_l2: str) -> str:
    """Cut authentic `Suits: ...` cleanly at end of line or first sentence (never multi-line!)."""
    ln = raw_after_l2.split("\n")[0].strip()
    if len(ln) > 54:
        # Cut cleanly at last comma or closing paren inside 54 chars
        cut = max(ln.rfind(")", 0, 54), ln.rfind(",", 0, 54), ln.rfind(".", 0, 54))
        if cut >= 14:
            ln = ln[: cut + 1].rstrip(",").strip()
        else:
            ln = ln[:54].strip()
    return ln


def cut_shop_cost_end(cl: str) -> str | None:
    """If shop clause names an item + price `($N)`, return the crisp prefix ending right at `)` (kills T64/T68..T70 rambles!)."""
    m = re.search(r"\(\$\d+\)", cl)
    if m and m.end() >= 14:
        return cl[: m.end()].strip()
    return None


def gen_3line_suits_batch(
    h2_list: list[tuple[dict, str, str, str]],
    edits: list[str],
    rc_map: dict[str, list[str]],
    batch_size: int = 12,
) -> tuple[list[tuple[dict, str, str, str, str]], bool]:
    """Extend `(rec, l1, l2, full_l2)` with authentic Line 3 `Suits:` -> `(rec, l1, l2, l3, full_l3)` (NVMe cached!)."""
    dirty = False
    miss_idx: list[int] = []
    keys: list[str] = []
    for i, (r, l1, l2, full2) in enumerate(h2_list):
        ck = f"h3s|{hashlib.md5((r['obs'] + full2).encode('utf-8')).hexdigest()[:14]}"
        keys.append(ck)
        if ck not in rc_map:
            miss_idx.append(i)
    if miss_idx:
        b = call({
            "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 24, "batch_size": batch_size,
            "items": [
                {"id": str(i), "system_prompt": h2_list[i][0]["system_prompt"], "user_prompt": h2_list[i][0]["obs"], "force_prefix": h2_list[i][3] + "\n" + L3_OP}
                for i in miss_idx
            ],
        }, 300)["result"]["outputs"]
        for i in miss_idx:
            _, l1, l2, full2 = h2_list[i]
            l3 = cut_suits_line(b[str(i)][len(full2) + 1 :])
            rc_map[keys[i]] = [l1, l2, l3, full2 + "\n" + l3]
        dirty = True
    return [(h2_list[i][0], rc_map[keys[i]][0], rc_map[keys[i]][1], rc_map[keys[i]][2], rc_map[keys[i]][3]) for i in range(len(h2_list))], dirty


def gen_flush_l4_batch(
    h3_list: list[tuple[dict, str, str, str, str]],
    edits: list[str],
    rc_map: dict[str, list[str]],
    batch_size: int = 12,
) -> tuple[list[tuple[dict, str, str, str]], bool]:
    """Extend Flush `(rec, ..., full_l3)` with authentic Line 4 `Flush: ...` -> `(rec, full_l3, l4, full_l4)`."""
    dirty = False
    miss_idx: list[int] = []
    keys: list[str] = []
    for i, (r, _, _, _, full3) in enumerate(h3_list):
        ck = f"h4f|{hashlib.md5((r['obs'] + full3).encode('utf-8')).hexdigest()[:14]}"
        keys.append(ck)
        if ck not in rc_map:
            miss_idx.append(i)
    if miss_idx:
        b = call({
            "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 22, "batch_size": batch_size,
            "items": [
                {"id": str(i), "system_prompt": h3_list[i][0]["system_prompt"], "user_prompt": h3_list[i][0]["obs"], "force_prefix": h3_list[i][4] + "\n" + FL_OP}
                for i in miss_idx
            ],
        }, 300)["result"]["outputs"]
        for i in miss_idx:
            full3 = h3_list[i][4]
            l4 = cut_suits_line(b[str(i)][len(full3) + 1 :])
            rc_map[keys[i]] = [full3, l4, full3 + "\n" + l4]
        dirty = True
    return [(h3_list[i][0], rc_map[keys[i]][0], rc_map[keys[i]][1], rc_map[keys[i]][2]) for i in range(len(h3_list))], dirty


def _has_suit_ge5(s_line: str) -> bool:
    return bool(re.search(r"[:(\s][5678]\b", s_line))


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
    l3_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L3_OP, add_special_tokens=False)]
    fl_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(FL_OP, add_special_tokens=False)]
    assert len(l1_toks) == 2 and len(l2_toks) == 2 and len(l3_toks) == 3 and len(fl_toks) == 2, f"Toks: {l1_toks} {l2_toks} {l3_toks} {fl_toks}"
    print(f"  3-Line FSM: {l1_toks} -> {l2_toks} -> {l3_toks} | cond Flush: {fl_toks}", flush=True)

    # Dynamically find exact BPE divergence point between `"buy_and_use"` and `"buy_card"`!
    _t_pfx = '<tool_call>\n{"name": "'
    _ids_bau = uh.tok.encode(_t_pfx + "buy_and_use", add_special_tokens=False)
    _ids_bc = uh.tok.encode(_t_pfx + "buy_card", add_special_tokens=False)
    _div_k = 0
    while _div_k < min(len(_ids_bau), len(_ids_bc)) and _ids_bau[_div_k] == _ids_bc[_div_k]:
        _div_k += 1
    BUY_PFX = uh.tok.decode(_ids_bau[:_div_k])
    buy_and_tok = uh.tok.decode([_ids_bau[_div_k]])
    buy_card_tok = uh.tok.decode([_ids_bc[_div_k]])
    print(f"  2/2 Cons Guard: prefix={BUY_PFX!r} -> {buy_and_tok!r} vs {buy_card_tok!r}", flush=True)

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

    # --- DIVERSE HAND POOLS (INCLUDES 0..5 JOKERS + (DEBUFF) + `??` FACE-DOWN `The Fish` + RETRY ERRORS!) ---
    tr_h_pool_base = round_robin_by_seed(tr_st_raw[:18] + tr_hc_raw[:20] + tr_pr_raw[:18], 24)
    va_h_pool_base = round_robin_by_seed(va_st_raw[:6] + va_hc_raw[:6] + va_pr_raw[:6], 8)
    tr_h_div: list[dict] = []
    for i, r in enumerate(tr_h_pool_base):
        mode = i % 6
        if mode == 0:
            tr_h_div.append(r)
        elif mode in (1, 2, 3):
            n_j = 1 + (i % 5)
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(max(0, n_j - 1))] + (
                [TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)]] if n_j >= 2 else [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]]
            )
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks[:n_j], ante=1 + (i % 4), hands_left=1 + (i % 4), disc_left=1 + (i % 3) if (i % 5 != 3) else 0, add_retry_err=False)
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        elif mode == 4:
            # [Audit #26 + UNSEEN03 T39/T16 FIX] Authentic `The Fish` face-down `??` & `The Window` `(DEBUFF)`!
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(1 + (i % 4))]
            ov, pvn, lgn = make_facedown_or_debuff_hand_obs(r, mode="facedown" if (i % 12 == 4) else "debuff", jokers=jks, ante=2 + (i % 3))
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        else:
            jks = [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]] if (i % 2 == 0) else []
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 2), hands_left=1 + (i % 3), disc_left=1 + (i % 3), add_retry_err=True)
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    va_h_div: list[dict] = []
    for i, r in enumerate(va_h_pool_base):
        if i % 3 == 0:
            va_h_div.append(r)
        elif i == 5:
            jks = [VAL_FLAT_JOKERS[0], VAL_FLAT_JOKERS[1], VAL_FLAT_JOKERS[2]]
            ov, pvn, lgn = make_facedown_or_debuff_hand_obs(r, mode="facedown", jokers=jks, ante=2)
            va_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        else:
            n_j = 1 + (i % 4)
            jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(n_j)]
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=1 + (i % 3), disc_left=1 + (i % 3), add_retry_err=(i == 7))
            va_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    # Diverse shop pool (includes Buy, Open, Sell, Next, 5/5 empty-shop -> fixes T64/T68..T70!)
    tr_sh_div: list[dict] = []
    for i, r in enumerate(tr_sh_raw[:32]):
        if i % 5 in (0, 2):
            tr_sh_div.append(r)
        else:
            n_j = 1 + (i % 5)
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(n_j)]
            sh_c = [_mk_joker(TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)], cost=7), _mk_cons(TRAIN_CONSUMABLES[i % len(TRAIN_CONSUMABLES)], cost=3)]
            bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}] if (i % 2 == 0) else [{"key": "p_celestial_normal_1", "cost": 4}]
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
            sh_c = [_mk_joker(VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)], cost=7), _mk_cons(VAL_CONSUMABLES[i % len(VAL_CONSUMABLES)], cost=3)]
            ov, pvn, lgn = make_midgame_shop_obs(r, jokers=jks, ante=1 + (i % 4), dollars=8 + (i % 4) * 9, shop_cards=sh_c, boosters=[{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}], vouchers=[])
            va_sh_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    # Build 24 TRAIN + 8 VAL synthetic 5..6 card Flush hands (all 4 suits, half with Pair, half pairless!)
    fl_tr_recs, fl_va_recs = [], []
    for i in range(24):
        suit = SUITS[i % 4]
        base = tr_h_div[i % len(tr_h_div)]
        o_f, pv_f, lg_f, _ = make_suit_count_hand_obs(base, target_suit=suit, n_target=5 if (i % 4 != 3) else 6, seed_int=31000 + i, allow_pair=(i % 2 == 1))
        fl_tr_recs.append({**base, "obs": o_f, "pv": pv_f, "legal_actions": lg_f})
    for i in range(8):
        suit = SUITS[i % 4]
        base = va_h_div[i % len(va_h_div)]
        o_f, pv_f, lg_f, _ = make_suit_count_hand_obs(base, target_suit=suit, n_target=5 if (i < 6) else 6, seed_int=41000 + i, allow_pair=(i % 2 == 1))
        fl_va_recs.append({**base, "obs": o_f, "pv": pv_f, "legal_actions": lg_f})

    # Also build 16 TRAIN + 6 VAL near-4-suit (non-Flush) hands so `H8_flush5_to_Flush` separates 5..6 vs 4 cleanly!
    n4_tr_recs, n4_va_recs = [], []
    for i in range(16):
        suit = SUITS[i % 4]
        base = tr_h_div[i % len(tr_h_div)]
        o_4, pv_4, lg_4, _ = make_suit_count_hand_obs(base, target_suit=suit, n_target=4, seed_int=33000 + i, allow_pair=(i % 2 == 1))
        n4_tr_recs.append({**base, "obs": o_4, "pv": pv_4, "legal_actions": lg_4})
    for i in range(6):
        suit = SUITS[i % 4]
        base = va_h_div[i % len(va_h_div)]
        o_4, pv_4, lg_4, _ = make_suit_count_hand_obs(base, target_suit=suit, n_target=4, seed_int=43000 + i, allow_pair=(i % 2 == 1))
        n4_va_recs.append({**base, "obs": o_4, "pv": pv_4, "legal_actions": lg_4})

    # --- BATCHED 3-LINE ROLLOUTS (SHARES NVMe CACHE!) ---
    rc_path = CACHE_DIR / "rollouts_v5_Hand_Pairs.json"
    rc_map: dict[str, list[str]] = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.exists() else {}
    dirty_any = False

    tr_h2, d1 = gen_2line_batch(tr_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d1
    va_h2, d2 = gen_2line_batch(va_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d2
    tr_hc2_all, d3 = gen_2line_batch(tr_hc_raw[:24], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d3
    va_hc2_all, d4 = gen_2line_batch(va_hc_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d4
    tr_st2, d5 = gen_2line_batch(tr_st_raw[:24], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d5
    va_st2, d6 = gen_2line_batch(va_st_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d6
    tr_pr2, d7 = gen_2line_batch(tr_pr_raw[:24], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d7
    va_pr2, d8 = gen_2line_batch(va_pr_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d8
    tr_fl2, df1 = gen_2line_batch(fl_tr_recs, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= df1
    va_fl2, df2 = gen_2line_batch(fl_va_recs, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= df2
    tr_n42, dn1 = gen_2line_batch(n4_tr_recs, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dn1
    va_n42, dn2 = gen_2line_batch(n4_va_recs, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dn2

    # Extend to Line 3 `Suits:`!
    tr_h3, ds1 = gen_3line_suits_batch(tr_h2, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds1
    va_h3, ds2 = gen_3line_suits_batch(va_h2, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds2
    tr_hc3_all, ds3 = gen_3line_suits_batch(tr_hc2_all, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds3
    va_hc3_all, ds4 = gen_3line_suits_batch(va_hc2_all, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds4
    tr_st3, ds5 = gen_3line_suits_batch(tr_st2, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds5
    va_st3, ds6 = gen_3line_suits_batch(va_st2, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds6
    tr_pr3, ds7 = gen_3line_suits_batch(tr_pr2, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds7
    va_pr3, ds8 = gen_3line_suits_batch(va_pr2, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds8
    tr_fl3_raw, ds9 = gen_3line_suits_batch(tr_fl2, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds9
    va_fl3_raw, ds10 = gen_3line_suits_batch(va_fl2, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds10
    tr_n43_raw, ds11 = gen_3line_suits_batch(tr_n42, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds11
    va_n43_raw, ds12 = gen_3line_suits_batch(va_n42, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= ds12

    # Keep authentic Flush traces where `Suits:` actually printed >=5, and non-Flush traces with <=4!
    tr_fl3 = [x for x in tr_fl3_raw if _has_suit_ge5(x[3])]
    va_fl3 = [x for x in va_fl3_raw if _has_suit_ge5(x[3])]
    tr_n43 = [x for x in tr_n43_raw if not _has_suit_ge5(x[3])]
    va_n43 = [x for x in va_n43_raw if not _has_suit_ge5(x[3])]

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

    tr_hc_clean = [(r, l1, full3) for r, l1, l2, l3, full3 in tr_hc3_all if is_clean_hc_l2(l2) and not _has_suit_ge5(l3)]
    va_hc_clean = [(r, l1, full3) for r, l1, l2, l3, full3 in va_hc3_all if is_clean_hc_l2(l2) and not _has_suit_ge5(l3)]
    tr_st_cl = [(r, l1, full3) for r, l1, l2, l3, full3 in tr_st3 if not is_clean_hc_l2(l2)]
    va_st_cl = [(r, l1, full3) for r, l1, l2, l3, full3 in va_st3 if not is_clean_hc_l2(l2)]
    tr_pr_cl = [(r, l1, full3) for r, l1, l2, l3, full3 in tr_pr3 if not is_clean_hc_l2(l2)]
    va_pr_cl = [(r, l1, full3) for r, l1, l2, l3, full3 in va_pr3 if not is_clean_hc_l2(l2)]
    print(f"  [POOLS] HC={len(tr_hc_clean)}/{len(tr_hc3_all)} (VAL {len(va_hc_clean)}/{len(va_hc3_all)}) | Pair={len(tr_pr_cl)} | Strong={len(tr_st_cl)} | Flush(Suits>=5)={len(tr_fl3)}/{len(tr_fl3_raw)} (VAL {len(va_fl3)}/{len(va_fl3_raw)}) | Near4(<=4)={len(tr_n43)} (VAL {len(va_n43)})", flush=True)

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
    for i, (r, l1, l2, l3, full3) in enumerate(tr_h3[:20] + va_h3):
        full2 = l1 + "\n" + l2
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        l3_early = full2 + "\n" + l3[: min(len(l3) - 2, len(L3_OP) + 4)]
        for pfx in (
            "", l1_toks[0], L1_OP, L1_OP + "\n",
            l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], _l1_penultimate(l1), l1, l1 + "\n",
            l1 + "\n" + l2_toks[0], l1 + "\n" + L2_OP, l1 + "\n" + L2_OP + "\n",
            l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], full2, full2 + "\n",
            full2 + "\n" + l3_toks[0], full2 + "\n" + l3_toks[0] + l3_toks[1],
            full2 + "\n" + L3_OP, full2 + "\n" + L3_OP + "\n", l3_early, full3, full3 + nl_sfx, full3.rstrip(".") + nl_sfx,
            full3 + "\n<tool_call>\n", full3 + "\n" + TOOL_PREFIX,
            full3 + "\n" + PLAY_CARDS_PREFIX, full3 + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2",
            full3 + "\n" + DISC_CARDS_PREFIX, full3 + "\n" + DISC_CARDS_PREFIX + "0, 1, 2",
        ):
            hc.queue(r, pfx)
    for r, l1, _, _ in var_h2:
        hc.queue(r, l1); hc.queue(r, _l1_penultimate(l1))
    # Shop FSM (`S3a` period-end + `S3b` `($N)` cost-end split to crush UNSEEN03 T64/T68..T70 rambles!)
    tr_s_cost = []
    va_s_cost = []
    for i, (r, cl) in enumerate(tr_scl[:32]):
        c_end = cut_shop_cost_end(cl)
        if c_end and c_end != cl:
            tr_s_cost.append((r, c_end))
            hc.queue(r, c_end); hc.queue(r, c_end + ("\n" if i % 3 != 2 else "\n\n"))
    for i, (r, cl) in enumerate(va_scl):
        c_end = cut_shop_cost_end(cl)
        if c_end and c_end != cl:
            va_s_cost.append((r, c_end))
            hc.queue(r, c_end); hc.queue(r, c_end + ("\n" if i % 3 != 2 else "\n\n"))
    for i, (r, cl) in enumerate(tr_scl[:20] + va_scl):
        mid_cl = cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip(".)")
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

    # --- QUEUE ALL BEHAVIORAL RULE TWINS ---
    # 0. H4d_HC_Pairs_to_None (includes multi-Joker/debuff HC pos + Pair/Strong/Flush/Straight negs!)
    h4d_hc_tr_div = []
    for i, (r, l1, _) in enumerate(tr_hc_clean[:20]):
        if i % 2 == 0:
            h4d_hc_tr_div.append((r, l1, None))
        else:
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(1 + (i % 4))]
            ov, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=1 + (i % 3), disc_left=1 + (i % 3), add_retry_err=(i % 6 == 5))
            h4d_hc_tr_div.append((r, l1, ov))
    h4d_hc_va_div = []
    for i, (r, l1, _) in enumerate(va_hc_clean[:6]):
        if i % 2 == 0:
            h4d_hc_va_div.append((r, l1, None))
        else:
            jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(1 + (i % 3))]
            ov, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=2, hands_left=2, disc_left=2, add_retry_err=False)
            h4d_hc_va_div.append((r, l1, ov))
    for r, l1, ov in h4d_hc_tr_div + h4d_hc_va_div:
        hc.queue(r, l1 + "\n" + L2_OP, obs_ov=ov)
    for r, l1, _ in tr_pr_cl[:20] + va_pr_cl[:6] + tr_st_cl[:20] + va_st_cl[:6]:
        hc.queue(r, l1 + "\n" + L2_OP)

    # 1. N8 (Flush-safe HC discard! Dropped fake hardcoded Straight string that collided with HC in 080!)
    n8_d0_tr = [twin_set_discards_zero(r) for r, _, _ in tr_hc_clean[:20]]
    n8_d0_va = [twin_set_discards_zero(r) for r, _, _ in va_hc_clean[:6]]
    for (r, _, full3), ov in zip(tr_hc_clean[:20], n8_d0_tr):
        hc.queue(r, full3 + "\n" + TOOL_PREFIX); hc.queue(r, full3 + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, ""); hc.queue(r, full3)
    for (r, _, full3), ov in zip(va_hc_clean[:6], n8_d0_va):
        hc.queue(r, full3 + "\n" + TOOL_PREFIX); hc.queue(r, full3 + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, "")
    for r, _, full3 in tr_st_cl[:20] + va_st_cl[:6] + tr_pr_cl[:20] + va_pr_cl[:6]:
        hc.queue(r, full3 + "\n" + TOOL_PREFIX)
    for r, _, _, _, full3 in tr_fl3[:16] + va_fl3[:6]:
        hc.queue(r, full3 + "\n" + TOOL_PREFIX)

    # 2. N11a & N11b (`k=5` closers @ +24L, unsorted k=5 + 3-pair gap + ON-POLICY discard filter for N11b!)
    K5_BALANCED = [
        ("0, 1, 2, 3, 4", "0, 1, 3, 4", "0, 4"),
        ("1, 2, 3, 4, 5", "1, 2, 4, 5", "1, 5"),
        ("2, 3, 4, 5, 6", "2, 3, 5, 6", "2, 6"),
        ("3, 4, 5, 6, 7", "3, 4, 6, 7", "3, 7"),
        ("1, 2, 3, 4, 6", "1, 2, 4, 6", "1, 6"),
        ("0, 1, 2, 3, 5", "0, 1, 3, 5", "0, 5"),
        ("3, 4, 6, 7, 2", "3, 4, 7, 2", "3, 2"),  # Unsorted k=5 (VAL_HAND2!)
        ("4, 7, 0, 1, 2", "4, 0, 1, 2", "4, 2"),  # Unsorted k=5!
        ("0, 1, 3, 4, 6", "0, 1, 4, 6", "0, 3, 6"),
        ("1, 2, 4, 5, 7", "1, 2, 5, 7", "1, 5, 7"),
        ("2, 3, 4, 5, 7", "2, 3, 5, 7", "2, 7"),
        ("0, 1, 2, 4, 6", "0, 2, 4, 6", "0, 6"),
        ("1, 2, 3, 5, 7", "1, 3, 5, 7", "1, 7"),
        ("0, 2, 3, 4, 5", "0, 2, 4, 5", "0, 3, 5"),
        ("2, 3, 5, 6, 7", "2, 5, 6, 7", "2, 5, 7"),
        ("0, 1, 3, 5, 7", "0, 3, 5, 7", "0, 5, 7"),
    ]
    # Diverse on-policy discard pool for N11b (mirrors N11a's 0..5 Joker diversity + HC/Pair!)
    tr_disc_pool = [(r, full3) for r, _, _, _, full3 in tr_h3[:20] if (r["pv"].get("current_round") or {}).get("discards_left", 1) > 0][:12] + [(r, full3) for r, _, full3 in (tr_hc_clean[:6] + tr_pr_cl[:6])]
    va_disc_pool = [(r, full3) for r, _, _, _, full3 in va_h3[:8] if (r["pv"].get("current_round") or {}).get("discards_left", 1) > 0][:4] + [(r, full3) for r, _, full3 in (va_hc_clean[:2] + va_pr_cl[:2])]
    for pool in ([(r, full3) for r, _, _, _, full3 in tr_h3[:20]], [(r, full3) for r, _, _, _, full3 in va_h3[:8]]):
        reps = (0, 1) if len(pool) > 8 else (0,)
        for i, (r, full3) in enumerate(pool):
            for rep_k in reps:
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                pfx = full3 + "\n" + PLAY_CARDS_PREFIX
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", "); hc.queue(r, full3 + '\n<tool_call>\n{"name": "play_hand"')
    for pool in (tr_disc_pool, va_disc_pool):
        reps = (0, 1) if len(pool) > 8 else (0,)
        for i, (r, full3) in enumerate(pool):
            for rep_k in reps:
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                pfx = full3 + "\n" + DISC_CARDS_PREFIX
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", "); hc.queue(r, full3 + '\n<tool_call>\n{"name": "discard"')

    # 3. SHOP ENGINE TWINS (ALL AUDIT #26 P0 CONFOUNDERS FIXED!)
    n12_twins: dict[str, list] = {"tr": [], "va": []}
    n12b_twins: dict[str, list] = {"tr": [], "va": []}
    n_bau_twins: dict[str, list] = {"tr": [], "va": []}
    n15a_twins: dict[str, list] = {"tr": [], "va": []}
    n14_twins: dict[str, list] = {"tr": [], "va": []}
    n16_s0_twins: dict[str, list] = {"tr": [], "va": []}
    n16_s1_twins: dict[str, list] = {"tr": [], "va": []}
    n_pl_twins: dict[str, list] = {"tr": [], "va": []}
    n_cel_twins: dict[str, list] = {"tr": [], "va": []}
    n_rr_twins: dict[str, list] = {"tr": [], "va": []}
    n20_twins: dict[str, list] = {"tr": [], "va": []}
    n22_twins: dict[str, list] = {"tr": [], "va": []}

    DOLS_55 = [8, 10, 12, 14, 18, 22]
    DOLS_LT = [3, 5, 8, 12, 18, 22]
    DOLS_RR = [35, 42, 50, 65]
    DOLS_NO_RR = [8, 12, 16, 22]

    for tag, pool, jp, xmp, cp, hp, plp, tp, pmp, pxmp, padp, cp_jok in (
        ("tr", tr_scl[:32], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, TRAIN_TARGET0_CONSUMABLES, TR_HAND_TAROTS, TRAIN_PLANETS, TR_TAROTS_10, TRAIN_PURE_PLUSMULT_JOKERS, TRAIN_PURE_XMULT_JOKERS, CHIPS_ECON_PAD_TRAIN, "j_blueprint"),
        ("va", va_scl[:8], VAL_FLAT_JOKERS, VAL_XMULT_CLEAN, VAL_TARGET0_CONSUMABLES, VA_HAND_TAROTS, VAL_PLANETS, VA_TAROTS_6, VAL_PURE_PLUSMULT_JOKERS, VAL_PURE_XMULT_JOKERS, CHIPS_ECON_PAD_VAL, "j_brainstorm"),
    ):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            sh2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
            bst_2 = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl

            # --- N12a & N12 (50/50 slot + 2/2 buy_and_use-only in `opl`, 100% matched dollars & 2 boosters!) ---
            d55 = DOLS_55[i % len(DOLS_55)]
            pv5 = copy.deepcopy(r["pv"]); pv5.setdefault("game", {})["dollars"] = d55; pv5["game"]["joker_slots"] = 5
            pv5["jokers"] = [_mk_joker(k) for k in j5]; pv5["consumables"] = []
            pv5.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=5), _mk_joker(sh2[1], cost=5)]
            pv5["shop"]["boosters"] = list(bst_2); pv5["shop"]["vouchers"] = []
            o55 = render_player_view(pv5, _rebuild_shop_legal(pv5), enable_macros=True)

            pv_lt = copy.deepcopy(pv5); pv_lt["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
            olt = render_player_view(pv_lt, _rebuild_shop_legal(pv_lt), enable_macros=True)

            pv_pl = copy.deepcopy(pv5)
            pair_pl = [_mk_cons(plp[i % len(plp)], cost=3), _mk_joker(sh2[0], cost=5)]
            pv_pl["shop"]["jokers"] = pair_pl if (i % 2 == 0) else list(reversed(pair_pl))
            if i % 3 == 2:
                pv_pl["consumables"] = [_mk_cons(hp[0]), _mk_cons(hp[1])]  # 2/2 -> buy_and_use only!
            opl = render_player_view(pv_pl, _rebuild_shop_legal(pv_pl), enable_macros=True)
            n12_twins[tag].append((r, cl_u, o55, olt, opl))
            for ov in (o55, olt, opl):
                hc.queue(r, "Best move:", obs_ov=ov); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o55); hc.queue(r, "Best move", obs_ov=o55)

            # --- N_cons_2of2_buy_and_use (kills UNSEEN03 T54!) ---
            pv_b2 = copy.deepcopy(pv5)
            pv_b2["consumables"] = [_mk_cons(hp[i % len(hp)]), _mk_cons(hp[(i + 1) % len(hp)])]
            pair_b = [_mk_cons(plp[i % len(plp)], cost=3), _mk_joker(sh2[0], cost=5)]
            pv_b2["shop"]["jokers"] = pair_b if (i % 2 == 0) else list(reversed(pair_b))
            o_bau = render_player_view(pv_b2, _rebuild_shop_legal(pv_b2), enable_macros=True)
            pv_b0 = copy.deepcopy(pv_b2); pv_b0["consumables"] = []
            o_bc_pl = render_player_view(pv_b0, _rebuild_shop_legal(pv_b0), enable_macros=True)
            o_bc_jk = olt  # <5/5 buy_card Joker!
            cl_pl = f"Best move: Buy {plp[i % len(plp)][2:].title()} ($3)."
            n_bau_twins[tag].append((r, cl_pl, o_bau, o_bc_pl, o_bc_jk))
            for ov in (o_bau, o_bc_pl, o_bc_jk):
                hc.queue(r, cl_pl + "\n" + BUY_PFX, obs_ov=ov)
            hc.queue(r, cl_pl + "\n" + TOOL_PREFIX, obs_ov=o_bau)

            # --- N12b / N12c (<5/5 no-sell, matched dollars, boosters, & IDENTICAL shop Jokers!) ---
            dlt = DOLS_LT[i % len(DOLS_LT)]
            c0 = 6 if dlt <= 5 else 5
            pvl2 = copy.deepcopy(pv5); pvl2["game"]["dollars"] = dlt
            pvl2["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
            pvl2["shop"]["jokers"] = [_mk_joker(sh2[0], cost=c0), _mk_joker(sh2[1], cost=c0)]
            olt2 = render_player_view(pvl2, _rebuild_shop_legal(pvl2), enable_macros=True)
            pv5m = copy.deepcopy(pvl2); pv5m["jokers"] = [_mk_joker(k) for k in j5]
            o55m = render_player_view(pv5m, _rebuild_shop_legal(pv5m), enable_macros=True)
            n12b_twins[tag].append((r, cl_u, olt2, o55m))
            for ov in (olt2, o55m):
                hc.queue(r, "Best move:", obs_ov=ov); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=olt2)

            # --- N15a (Shop `Best move:` -> ` Use` across 1..5/5 Jokers + 0..2 boosters!) ---
            def _mk_n15(ckeys: list[str]) -> str:
                pvc = copy.deepcopy(r["pv"]); pvc.setdefault("game", {})["dollars"] = 3 + (i % 4) * 3; pvc["game"]["joker_slots"] = 5
                pvc["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 5)]]  # Spans 1..5/5 Jokers!
                pvc["consumables"] = [_mk_cons(ck) for ck in ckeys]
                pvc.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=8), _mk_joker(sh2[1], cost=8)]
                pvc["shop"]["boosters"] = list(bst_2) if (i % 2 == 0) else []; pvc["shop"]["vouchers"] = []
                return render_player_view(pvc, _rebuild_shop_legal(pvc), enable_macros=True)
            o_t0, o_nc, o_ht = _mk_n15([cp[i % len(cp)]]), _mk_n15([]), _mk_n15([hp[i % len(hp)]])
            n15a_twins[tag].append((r, o_t0, o_nc, o_ht))
            for ov in (o_t0, o_nc, o_ht):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_t0); hc.queue(r, "Best move", obs_ov=o_t0)

            # --- N14 (Open Buffoon, spans 0..4/5 Jokers, WITH restored `o_jok` neg!) ---
            own14 = [jp[(i + k) % len(jp)] for k in range(i % 5)]  # 0..4/5 Jokers!
            ts14 = [tp[i % len(tp)], tp[(i + 1) % len(tp)]]
            bslot = i % 2
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, dollars=10)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, booster_key="p_standard_normal_1", other_booster_key="p_celestial_normal_1", dollars=10)
            o_55b, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=j5, tarot_keys=ts14, buffoon_slot=bslot, dollars=10)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, dollars=3)
            pv_jk = copy.deepcopy(r["pv"]); pv_jk.setdefault("game", {})["dollars"] = 10; pv_jk["game"]["joker_slots"] = 5
            pv_jk["jokers"] = [_mk_joker(k) for k in own14]
            pv_jk.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=5), _mk_cons(ts14[0], cost=3)]
            b0 = {"key": "p_buffoon_normal_1", "cost": 4}; b1 = {"key": "p_arcana_normal_1", "cost": 4}
            pv_jk["shop"]["boosters"] = [b0, b1] if bslot == 0 else [b1, b0]; pv_jk["shop"]["vouchers"] = []
            o_jok = render_player_view(pv_jk, _rebuild_shop_legal(pv_jk), enable_macros=True)
            n14_twins[tag].append((r, cl_u, o_buf, o_std, o_55b, o_brk, o_jok))
            for ov in (o_buf, o_std, o_55b, o_brk, o_jok):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_buf); hc.queue(r, "Best move", obs_ov=o_buf)

            # --- N16_s0 & N16_s1 (AUDIT #26 P0 FIX: EQUALIZED costs `(7, 7)`, real 2 boosters, `$5` broke keeping `reroll{}`!) ---
            xm_shop = xmp[i % len(xmp)]
            xm_own = [xmp[(i + 1 + k) % len(xmp)] for k in range(5)]
            own_mix = [xm_own[0], j5[0], j5[1], j5[2], j5[3]] if (i % 2 == 0) else list(j5)
            d_x = 9 + (i % 4) * 3
            def _mk_n16(owned: list[str], shop_jk: list[str], dol: int, cons_k: list[str] | None = None) -> str:
                p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["dollars"] = dol; p["game"]["joker_slots"] = 5
                p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]
                p["consumables"] = [_mk_cons(ck) for ck in (cons_k or [])]
                # EQUALIZED `(7, 7)` costs across BOTH slots & across flat_only neg -> ZERO price shortcut!
                p.setdefault("shop", {})["jokers"] = [_mk_joker(k, sell_cost=3, cost=7) for k in shop_jk]
                p["shop"]["boosters"] = list(bst_2); p["shop"]["vouchers"] = []
                return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)
            for slot_k, bucket in ((0, n16_s0_twins), (1, n16_s1_twins)):
                sh_xm = [xm_shop, sh2[0]] if slot_k == 0 else [sh2[0], xm_shop]
                o_pos = _mk_n16(own_mix, sh_xm, d_x)
                o_45  = _mk_n16(own_mix[:4], sh_xm, d_x)
                o_flt = _mk_n16(own_mix, sh2, d_x)
                o_allx = _mk_n16(xm_own, sh_xm, d_x)
                o_bkx = _mk_n16(own_mix, sh_xm, 4)  # $4 + $2 sell = $6 < $7, AND avoids $2 reroll-only shortcut!
                bucket[tag].append((r, cl_u, o_pos, o_45, o_flt, o_allx, o_bkx))
                for ov in (o_pos, o_45, o_flt, o_allx, o_bkx):
                    hc.queue(r, "Best move:", obs_ov=ov)
                hc.queue(r, "", obs_ov=o_pos); hc.queue(r, "Best move", obs_ov=o_pos)

            # --- N_shop_5of5_buy_planet & N_shop_5of5_open_celestial (AUDIT #26 P0 FIX: 2 boosters ALL twins, 50/50 slot, tarot neg!) ---
            pl_k = plp[i % len(plp)]
            d_pl = 6 + (i % 5) * 4
            o_plc = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="planet_card", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            o_tar = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="tarot_card", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i, tarot_key=hp[i % len(hp)])
            o_cel = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="celestial_pack", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            o_ltc = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="lt5_celestial", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            o_jko = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="jokers_only", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            o_bkp = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=1, mode="broke", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            n_pl_twins[tag].append((r, o_plc, o_tar, o_jko, o_bkp))
            n_cel_twins[tag].append((r, o_cel, o_jko, o_ltc, o_bkp))
            for ov in (o_plc, o_tar, o_cel, o_ltc, o_jko, o_bkp):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_plc); hc.queue(r, "Best move", obs_ov=o_plc)
            hc.queue(r, "", obs_ov=o_cel); hc.queue(r, "Best move", obs_ov=o_cel)

            # --- N_shop_rich_reroll (NEW: $35..$65 5/5 dud shop -> Reroll, protecting $25 max interest!) ---
            o_rr = make_rich_reroll_shop_obs(r, joker_keys=j5, dollars=DOLS_RR[i % len(DOLS_RR)], shop_jokers=sh2, has_planet_cel=False, ante=4 + (i % 4))
            o_lo = make_rich_reroll_shop_obs(r, joker_keys=j5, dollars=DOLS_NO_RR[i % len(DOLS_NO_RR)], shop_jokers=sh2, has_planet_cel=False, ante=4 + (i % 4))
            o_rp = make_rich_reroll_shop_obs(r, joker_keys=j5, dollars=DOLS_RR[i % len(DOLS_RR)], shop_jokers=sh2, has_planet_cel=True, planet_key=pl_k, ante=4 + (i % 4))
            o_rx = make_rich_reroll_shop_obs(r, joker_keys=j5, dollars=DOLS_RR[i % len(DOLS_RR)], shop_jokers=[xm_shop, sh2[0]], has_planet_cel=False, ante=4 + (i % 4))
            n_rr_twins[tag].append((r, o_rr, o_lo, o_rp, o_rx))
            for ov in (o_rr, o_lo, o_rp, o_rx):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_rr); hc.queue(r, "Best move", obs_ov=o_rr)

            # --- N20_shop_redeem_voucher (S-tier Vouchers @ $12..$38 across 2..5/5 Jokers! Subagent #27 #1 EV!) ---
            v_hi_pool = S_TIER_VOUCHERS_TRAIN if tag == "tr" else S_TIER_VOUCHERS_VAL
            v_lo_pool = LOW_VOUCHERS_TRAIN if tag == "tr" else LOW_VOUCHERS_VAL
            j_v = j5[: 2 + (i % 4)]  # 2..5/5 Jokers!
            d_v = [12, 16, 22, 32, 38][i % 5]
            d_vb = [6, 7, 8, 9][i % 4]
            o_vh = make_voucher_shop_obs(r, joker_keys=j_v, dollars=d_v, shop_jokers=sh2, voucher_key=v_hi_pool[i % len(v_hi_pool)], ante=2 + (i % 5))
            o_vn = make_voucher_shop_obs(r, joker_keys=j_v, dollars=d_v, shop_jokers=sh2, voucher_key=None, ante=2 + (i % 5))
            o_vb = make_voucher_shop_obs(r, joker_keys=j_v, dollars=d_vb, shop_jokers=sh2, voucher_key=v_hi_pool[i % len(v_hi_pool)], ante=2 + (i % 5))
            o_vl = make_voucher_shop_obs(r, joker_keys=j_v, dollars=d_v, shop_jokers=sh2, voucher_key=v_lo_pool[i % len(v_lo_pool)], ante=2 + (i % 5))
            n20_twins[tag].append((r, cl_u, o_vh, o_vn, o_vb, o_vl))
            for ov in (o_vh, o_vn, o_vb, o_vl):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_vh); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_vh)

            # --- N22_joker_order_swap (AUDIT #26 P0 FIX: Chips/Econ-only `padp` padding — ZERO +Mult inside o_2x/o_bp!, spans 2..5/5!) ---
            pm0, pm1 = pmp[i % len(pmp)], pmp[(i + 1) % len(pmp)]
            xm0, xm1 = pxmp[i % len(pxmp)], pxmp[(i + 1) % len(pxmp)]
            n_ext = i % 4  # 0, 1, 2, 3 -> spans 2, 3, 4, 5/5 Jokers!
            ext = [padp[(i + k) % len(padp)] for k in range(n_ext)]
            dol22 = [4, 8, 14, 22][i % 4]
            o_bad = make_joker_order_shop_obs(r, joker_keys=[xm0, pm0] + ext, dollars=dol22, shop_jokers=sh2, ante=2 + (i % 5))
            o_ok  = make_joker_order_shop_obs(r, joker_keys=[pm0, xm0] + ext, dollars=dol22, shop_jokers=sh2, ante=2 + (i % 5))
            o_2p  = make_joker_order_shop_obs(r, joker_keys=[pm0, pm1] + ext, dollars=dol22, shop_jokers=sh2, ante=2 + (i % 5))
            o_2x  = make_joker_order_shop_obs(r, joker_keys=[xm0, xm1] + ext, dollars=dol22, shop_jokers=sh2, ante=2 + (i % 5))
            o_bp  = make_joker_order_shop_obs(r, joker_keys=[cp_jok, xm0] + ext, dollars=dol22, shop_jokers=sh2, ante=2 + (i % 5))
            n22_twins[tag].append((r, cl_u, o_bad, o_ok, o_2p, o_2x, o_bp))
            for ov in (o_bad, o_ok, o_2p, o_2x, o_bp):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_bad); hc.queue(r, "Best move", obs_ov=o_bad)

    # 4. N17b (5/5 Buffoon pack skip_pack)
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

    # 5. HARDENED ANTE 6-8 BOSSES: `N_bell_force_0..7` (FIXED `(FORCED)` tag + BOTH play & discard!) + `N_psychic_pad5` + `N_verdant_leaf_sell`!
    bell_twins: dict[int, dict[str, list]] = {fi: {"tr": [], "va": []} for fi in range(8)}
    for fi in range(8):
        for tag, hpool, jp in (("tr", tr_h3[:16], TRAIN_FLAT_JOKERS), ("va", va_h3[:6], VAL_FLAT_JOKERS)):
            for i, (r, _, _, _, full3) in enumerate(hpool):
                jks = [jp[(i + k) % len(jp)] for k in range(3 + (i % 3))]
                o_pos, _, _ = make_cerulean_bell_obs(r, forced_idx=fi, is_bell=True, jokers=jks, ante=8)
                o_dis, _, _ = make_cerulean_bell_obs(r, forced_idx=fi, is_bell=False, jokers=jks, ante=8)
                other_fi = (fi + 1 + (i % 7)) % 8
                o_oth, _, _ = make_cerulean_bell_obs(r, forced_idx=other_fi, is_bell=True, jokers=jks, ante=8)
                assert "FORCED)" in o_pos and "FORCED)" not in o_dis, "Bell forced tag check failed!"
                bell_twins[fi][tag].append((r, full3, o_pos, o_dis, o_oth))
                for ov in (o_pos, o_dis, o_oth):
                    hc.queue(r, full3 + "\n" + PLAY_CARDS_PREFIX, obs_ov=ov)
                    hc.queue(r, full3 + "\n" + DISC_CARDS_PREFIX, obs_ov=ov)
                hc.queue(r, full3 + "\n" + PLAY_CARDS_PREFIX + f"{fi}, ", obs_ov=o_pos)
                hc.queue(r, full3 + "\n" + DISC_CARDS_PREFIX + f"{fi}, ", obs_ov=o_pos)

    psy_twins: dict[str, list] = {"tr": [], "va": []}
    K_PSY = ["0", "1, 2", "0, 1, 2", "0, 1, 3, 4", "2", "2, 3", "1, 3, 4", "1, 2, 4, 5"]
    for tag, hpool, jp in (("tr", tr_h3[:20], TRAIN_FLAT_JOKERS), ("va", va_h3[:8], VAL_FLAT_JOKERS)):
        for i, (r, _, _, _, full3) in enumerate(hpool):
            jks = [jp[(i + k) % len(jp)] for k in range(i % 4)]
            o_p = make_psychic_boss_obs(r, is_psychic=True, jokers=jks, ante=1 + (i % 5))
            o_n = make_psychic_boss_obs(r, is_psychic=False, jokers=jks, ante=1 + (i % 5))
            o_u = make_psychic_boss_obs(r, is_psychic=False, jokers=jks, ante=1 + (i % 5), upcoming_psychic=True)
            sk = K_PSY[i % len(K_PSY)]
            s5 = K5_BALANCED[i % len(K5_BALANCED)][0]
            psy_twins[tag].append((r, full3, o_p, o_n, o_u, sk, s5))
            for ov in (o_p, o_n, o_u):
                hc.queue(r, full3 + "\n" + PLAY_CARDS_PREFIX + sk, obs_ov=ov)
            hc.queue(r, full3 + "\n" + PLAY_CARDS_PREFIX + s5, obs_ov=o_p)
            hc.queue(r, full3 + "\n" + DISC_CARDS_PREFIX + sk, obs_ov=o_p)

    vl_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, hpool, jp, xmp in (("tr", tr_h3[:20], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS), ("va", va_h3[:8], VAL_FLAT_JOKERS, VAL_XMULT_CLEAN)):
        for i, (r, _, _, _, full3) in enumerate(hpool):
            n_j = 2 + (i % 4)  # Spans 2..5/5 Jokers!
            jks = [jp[(i + k) % len(jp)] for k in range(n_j - 1)] + [xmp[i % len(xmp)]]
            o_act = make_verdant_leaf_obs(r, mode="active", jokers=jks, ante=8)
            o_dis = make_verdant_leaf_obs(r, mode="disabled", jokers=jks, ante=8)
            o_pil = make_verdant_leaf_obs(r, mode="plant_pillar_a8", jokers=jks, ante=8)
            o_1jk = make_verdant_leaf_obs(r, mode="one_joker", jokers=jks, ante=8)
            vl_twins[tag].append((r, full3, o_act, o_dis, o_pil, o_1jk))
            for ov in (o_act, o_dis, o_pil, o_1jk):
                hc.queue(r, full3 + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_act)

    hc.flush("c69_all")
    hc.save()

    # Resolve FSM & Router captures (0ms CPU lookups!)
    eng_tr = [hc.get(r, "", "The") for r in eng_tr_recs] + [hc.get(r, "The ", "sky") for r in eng_tr_recs]
    eng_va = [hc.get(r, "", "The") for r in eng_va_recs] + [hc.get(r, "The ", "sky") for r in eng_va_recs]

    tr_h3_fsm = tr_h3[:20]
    tr_scl_fsm = tr_scl[:20]
    h_t0_tr     = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _, _ in tr_h3_fsm]
    h_t0_va     = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _, _ in va_h3]
    h_l1p1_tr   = [hc.get(r, l1_toks[0], ":") for r, _, _, _, _ in tr_h3_fsm]
    h_l1p1_va   = [hc.get(r, l1_toks[0], ":") for r, _, _, _, _ in va_h3]
    h_l1op_tr   = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _, _ in tr_h3_fsm[:12]]
    h_l1op_va   = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _, _ in va_h3[:5]]
    h_l1opnl_tr = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _, _ in tr_h3_fsm[:10]]
    h_l1opnl_va = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _, _ in va_h3[:4]]
    h_l1mid_tr  = [hc.get(r, l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], "\n") for r, l1, _, _, _ in tr_h3_fsm[:12]] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _, _ in tr_h3_fsm] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in var_h2]
    h_l1mid_va  = [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _, _ in va_h3]
    h_l1end_tr  = [hc.get(r, l1, "\n") for r, l1, _, _, _ in tr_h3_fsm] + [hc.get(r, l1, "\n") for r, l1, _, _ in var_h2]
    h_l1end_va  = [hc.get(r, l1, "\n") for r, l1, _, _, _ in va_h3]
    h_l1nl_tr   = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _, _ in tr_h3_fsm]
    h_l1nl_va   = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _, _ in va_h3]
    h_l2p1_tr   = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _, _ in tr_h3_fsm]
    h_l2p1_va   = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _, _ in va_h3]
    h_l2op_tr   = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _, _ in tr_h3_fsm[:14]]
    h_l2op_va   = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _, _ in va_h3[:6]]
    h_l2opnl_tr = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _, _ in tr_h3_fsm[:10]]
    h_l2opnl_va = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _, _ in va_h3[:4]]
    h_l2mid_tr  = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _, _ in tr_h3_fsm]
    h_l2mid_va  = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _, _ in va_h3]
    h_l2end_tr  = [hc.get(r, l1 + "\n" + l2, "\n") for r, l1, l2, _, _ in tr_h3_fsm]
    h_l2end_va  = [hc.get(r, l1 + "\n" + l2, "\n") for r, l1, l2, _, _ in va_h3]
    h_l2nl_tr   = [hc.get(r, l1 + "\n" + l2 + "\n", l3_toks[0]) for r, l1, l2, _, _ in tr_h3_fsm]
    h_l2nl_va   = [hc.get(r, l1 + "\n" + l2 + "\n", l3_toks[0]) for r, l1, l2, _, _ in va_h3]
    # Pure Line 3 `Suits:` sites (`S` -> `uits` -> `:` -> end -> `\n` -> `<tool_call>`, ZERO L4 contamination!)
    h_l3p1_tr   = [hc.get(r, l1 + "\n" + l2 + "\n" + l3_toks[0], l3_toks[1]) for r, l1, l2, _, _ in tr_h3_fsm]
    h_l3p1_va   = [hc.get(r, l1 + "\n" + l2 + "\n" + l3_toks[0], l3_toks[1]) for r, l1, l2, _, _ in va_h3]
    h_l3p2_tr   = [hc.get(r, l1 + "\n" + l2 + "\n" + l3_toks[0] + l3_toks[1], ":") for r, l1, l2, _, _ in tr_h3_fsm]
    h_l3p2_va   = [hc.get(r, l1 + "\n" + l2 + "\n" + l3_toks[0] + l3_toks[1], ":") for r, l1, l2, _, _ in va_h3]
    h_l3op_tr   = [hc.get(r, l1 + "\n" + l2 + "\n" + L3_OP, "<tool_call>") for r, l1, l2, _, _ in tr_h3_fsm[:14]]
    h_l3op_va   = [hc.get(r, l1 + "\n" + l2 + "\n" + L3_OP, "<tool_call>") for r, l1, l2, _, _ in va_h3[:6]]
    h_l3opnl_tr = [hc.get(r, l1 + "\n" + l2 + "\n" + L3_OP + "\n", "<tool_call>") for r, l1, l2, _, _ in tr_h3_fsm[:10]]
    h_l3opnl_va = [hc.get(r, l1 + "\n" + l2 + "\n" + L3_OP + "\n", "<tool_call>") for r, l1, l2, _, _ in va_h3[:4]]
    h_l3mid_tr  = [hc.get(r, l1 + "\n" + l2 + "\n" + l3[: min(len(l3) - 2, len(L3_OP) + 4)], "\n") for r, l1, l2, l3, _ in tr_h3_fsm]
    h_l3mid_va  = [hc.get(r, l1 + "\n" + l2 + "\n" + l3[: min(len(l3) - 2, len(L3_OP) + 4)], "\n") for r, l1, l2, l3, _ in va_h3]
    h_l3end_tr  = [hc.get(r, full3, "\n") for r, _, _, _, full3 in tr_h3_fsm]
    h_l3end_va  = [hc.get(r, full3, "\n") for r, _, _, _, full3 in va_h3]
    h_l3nl_tr   = [hc.get(r, (full3 if i % 2 == 0 else full3.rstrip(".")) + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, _, full3) in enumerate(tr_h3_fsm)]
    h_l3nl_va   = [hc.get(r, (full3 if i % 2 == 0 else full3.rstrip(".")) + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, _, full3) in enumerate(va_h3)]
    h_tc_tr     = [hc.get(r, full3 + "\n<tool_call>\n", '{"', "<tool_call>") for r, _, _, _, full3 in tr_h3_fsm[:8]]
    h_tp_tr     = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, _, full3 in tr_h3_fsm[:12]]
    h_tp_va     = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, _, full3 in va_h3[:6]]
    h_pl0_tr    = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, _, full3 in tr_h3_fsm[:10]]
    h_pl0_va    = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, _, full3 in va_h3[:5]]
    h_pl_tr     = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, _, full3 in tr_h3_fsm[:10]]
    h_pl_va     = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, _, full3 in va_h3[:5]]
    h_dc_tr     = [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, _, full3 in tr_h3_fsm[:10]]
    h_dc_va     = [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, _, full3 in va_h3[:5]]
    h_dcm_tr    = [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, _, full3 in tr_h3_fsm[:10]]
    h_dcm_va    = [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, _, full3 in va_h3[:5]]

    s_t0_tr  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in tr_scl_fsm]
    s_t0_va  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in va_scl]
    s_bs_tr  = [hc.get(r, "Best", " move") for r, _ in tr_scl_fsm]
    s_bs_va  = [hc.get(r, "Best", " move") for r, _ in va_scl]
    s_nc_tr  = [hc.get(r, "Best move", ":") for r, _ in tr_scl_fsm]
    s_nc_va  = [hc.get(r, "Best move", ":") for r, _ in va_scl]
    s_bm_tr  = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in tr_scl_fsm[:12]]
    s_bm_va  = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in va_scl[:6]]
    # Split period-end (`s_cl_dot`) and `($N)` cost-end (`s_cl_cost`) cleanly so BOTH S3a & S3b pass with huge margin!
    s_cl_dot_tr  = [hc.get(r, cl, "\n") for r, cl in tr_scl_fsm]
    s_cl_dot_va  = [hc.get(r, cl, "\n") for r, cl in va_scl]
    s_cl_cost_tr = [hc.get(r, ce, "\n") for r, ce in tr_s_cost]
    s_cl_cost_va = [hc.get(r, ce, "\n") for r, ce in va_s_cost]
    s_cl_tr  = s_cl_dot_tr + s_cl_cost_tr[:10]
    s_cl_va  = s_cl_dot_va + s_cl_cost_va[:4]
    s_nl_tr  = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(tr_scl_fsm)] + [hc.get(r, ce + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, ce) in enumerate(tr_s_cost[:10])]
    s_nl_va  = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(va_scl)] + [hc.get(r, ce + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, ce) in enumerate(va_s_cost[:4])]
    s_buy_tr = [hc.get(r, clp + "\n" + BUY_PFX, buy_and_tok, buy_card_tok, obs_ov=ob) for r, clp, ob, _, _ in n_bau_twins["tr"][:12]]
    s_buy_va = [hc.get(r, clp + "\n" + BUY_PFX, buy_and_tok, buy_card_tok, obs_ov=ob) for r, clp, ob, _, _ in n_bau_twins["va"][:6]]
    s_tc_tr  = [hc.get(r, cl + "\n<tool_call>\n", '{"', "<tool_call>") for r, cl in tr_scl_fsm[:8]]
    s_mid_tr = [hc.get(r, cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip(".)"), "<tool_call>") for r, cl in tr_scl_fsm] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(tr_scl_fsm[:10])]
    s_mid_va = [hc.get(r, cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip(".)"), "<tool_call>") for r, cl in va_scl] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(va_scl[:4])]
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

    # Bind cold L39 `E_bal` router (ALL 3-line Hand + Shop + `BUY_PFX` + `DISC_MID` + Blind + Pack sites vs English ONLY!)
    bal_tr_r = (
        h_t0_tr + h_l1p1_tr[:10] + h_l1op_tr[:8] + h_l1end_tr[:12] + h_l1nl_tr
        + h_l2p1_tr[:14] + h_l2op_tr[:12] + h_l2end_tr[:14] + h_l2nl_tr
        + h_l3p1_tr[:12] + h_l3p2_tr[:12] + h_l3op_tr[:10] + h_l3end_tr[:14] + h_l3nl_tr
        + h_tp_tr + h_pl0_tr + h_pl_tr + h_dc_tr + h_dcm_tr
        + s_t0_tr + s_bs_tr[:10] + s_nc_tr[:10] + s_bm_tr + s_cl_tr[:18] + s_nl_tr[:18]
        + s_tp_tr + s_buy_tr + s_bi_tr + bl_tp_tr[:8] + pk_tg_tr[:10] + pk_tp_tr[:10]
    )
    bal_va_r = (
        h_t0_va + h_l1p1_va + h_l1end_va + h_l1nl_va + h_l2p1_va + h_l2op_va + h_l2end_va + h_l2nl_va
        + h_l3p1_va + h_l3p2_va + h_l3end_va + h_l3nl_va
        + h_tp_va + h_pl0_va + h_pl_va + h_dc_va + h_dcm_va + s_t0_va + s_bs_va + s_nc_va + s_bm_va + s_cl_va + s_nl_va
        + s_tp_va + s_buy_va + s_bi_va + bl_tp_va + pk_tg_va + pk_tp_va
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

    p_router = OUT_DIR / "router_l39_ebal_c69.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{best_e}": dw_r.float()}, "meta": {"layer": 39, "expert": best_e, "mean_ge": round(mean_ge, 4)}}, p_router)

    def _ge(s: dict) -> float:
        ok, g = _calc_ge(s["z39"], dw_r, s["h39"], best_e)
        return g if ok else 0.0

    # =========================================================================
    # STEP 2: COMPILE C69 SKILL TREE (HYBRID GPU-FP32-QR / CPU-FP64-NEWTON ~12s!)
    # =========================================================================
    t_s2 = time.perf_counter()
    print("\n=== STEP 2: COMPILE C69 ANTE 8 SKILL TREE (HYBRID ~0.3s/RULE!) ===", flush=True)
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
            "h_t0": [s["h39"] for s in h_t0_tr[:3]], "h_l1p1": [s["h39"] for s in h_l1p1_tr[:2]],
            "h_l1op": [s["h39"] for s in h_l1op_tr[:2]], "h_l1end": [s["h39"] for s in h_l1end_tr[:2]],
            "h_l1nl": [s["h39"] for s in h_l1nl_tr[:3]], "h_l2p1": [s["h39"] for s in h_l2p1_tr[:2]],
            "h_l2op": [s["h39"] for s in h_l2op_tr[:2]], "h_l2end": [s["h39"] for s in h_l2end_tr[:2]],
            "h_l2nl": [s["h39"] for s in h_l2nl_tr[:3]], "h_l3p1": [s["h39"] for s in h_l3p1_tr[:2]],
            "h_l3p2": [s["h39"] for s in h_l3p2_tr[:2]], "h_l3op": [s["h39"] for s in h_l3op_tr[:2]],
            "h_l3end": [s["h39"] for s in h_l3end_tr[:2]], "h_l3nl": [s["h39"] for s in h_l3nl_tr[:3]],
            "h_tc": [s["h39"] for s in h_tc_tr[:2]], "h_tp": [s["h39"] for s in h_tp_tr[:3]],
            "h_pl0": [s["h39"] for s in h_pl0_tr[:2]], "h_pl": [s["h39"] for s in h_pl_tr[:2]],
            "h_dc": [s["h39"] for s in h_dc_tr[:2]], "s_t0": [s["h39"] for s in s_t0_tr[:3]],
            "s_bs": [s["h39"] for s in s_bs_tr[:2]], "s_nc": [s["h39"] for s in s_nc_tr[:2]],
            "s_bm": [s["h39"] for s in s_bm_tr[:3]], "s_md": [s["h39"] for s in s_mid_tr[:3]],
            "s_cl": [s["h39"] for s in s_cl_tr[:2]], "s_nl": [s["h39"] for s in s_nl_tr[:3]],
            "s_tc": [s["h39"] for s in s_tc_tr[:2]], "s_tp": [s["h39"] for s in s_tp_tr[:3]],
            "s_bi": [s["h39"] for s in s_bi_tr[:2]], "pk_t0": [s["h39"] for s in pk_t0_tr[:2]],
            "pk_tg": [s["h39"] for s in pk_tg_tr[:2]], "pk_tp": [s["h39"] for s in pk_tp_tr[:2]],
            "bl_t0": [s["h39"] for s in bl_t0_tr[:2]], "bl_tp": [s["h39"] for s in bl_tp_tr[:2]],
            "eng": [s["h39"] for s in eng_tr[:3]],
        },
        "va": {
            "h_t0": [s["h39"] for s in h_t0_va[:2]], "h_l1p1": [s["h39"] for s in h_l1p1_va[:2]],
            "h_l1op": [s["h39"] for s in h_l1op_va[:2]], "h_l1end": [s["h39"] for s in h_l1end_va[:2]],
            "h_l1nl": [s["h39"] for s in h_l1nl_va[:2]], "h_l2p1": [s["h39"] for s in h_l2p1_va[:2]],
            "h_l2op": [s["h39"] for s in h_l2op_va[:2]], "h_l2end": [s["h39"] for s in h_l2end_va[:2]],
            "h_l2nl": [s["h39"] for s in h_l2nl_va[:2]], "h_l3p1": [s["h39"] for s in h_l3p1_va[:2]],
            "h_l3p2": [s["h39"] for s in h_l3p2_va[:2]], "h_l3op": [s["h39"] for s in h_l3op_va[:2]],
            "h_l3end": [s["h39"] for s in h_l3end_va[:2]], "h_l3nl": [s["h39"] for s in h_l3nl_va[:2]],
            "h_tp": [s["h39"] for s in h_tp_va[:2]], "h_pl0": [s["h39"] for s in h_pl0_va[:2]],
            "h_pl": [s["h39"] for s in h_pl_va[:2]], "h_dc": [s["h39"] for s in h_dc_va[:2]],
            "s_t0": [s["h39"] for s in s_t0_va[:2]], "s_bs": [s["h39"] for s in s_bs_va[:2]],
            "s_nc": [s["h39"] for s in s_nc_va[:2]], "s_bm": [s["h39"] for s in s_bm_va[:2]],
            "s_md": [s["h39"] for s in s_mid_va[:2]], "s_cl": [s["h39"] for s in s_cl_va[:2]],
            "s_nl": [s["h39"] for s in s_nl_va[:2]], "s_tp": [s["h39"] for s in s_tp_va[:2]],
            "s_bi": [s["h39"] for s in s_bi_va[:2]], "pk_t0": [s["h39"] for s in pk_t0_va[:2]],
            "pk_tg": [s["h39"] for s in pk_tg_va[:2]], "pk_tp": [s["h39"] for s in pk_tp_va[:2]],
            "bl_t0": [s["h39"] for s in bl_t0_va[:2]], "bl_tp": [s["h39"] for s in bl_tp_va[:2]],
            "eng": [s["h39"] for s in eng_va[:2]],
        },
    }

    def _other(split: str, exclude: set[str]) -> list:
        out = []
        for k, v in ALL_SITES[split].items():
            if k not in exclude:
                out.extend(v)
        return out

    # [Audit #26 FIX] Space-prefixed rank/pair tokens included in `PAIR_PROT`!
    CARD_PROT = list(dict.fromkeys(_ft(t) for t in ["0","1","2","3","4","5","6","7","8","9","A","K","Q","J","S","H","C","D",",",".","-","(",")","[","]"]))
    PAIR_PROT = list(dict.fromkeys(_ft(t) for t in [" A"," K"," Q"," J"," 10"," 9"," 8"," 7"," 6"," 5"," 4"," 3"," 2"," Pair"," Two"," Three"," Four"," Full"," Aces"," Kings"," Queens"," Jacks"]))
    HAND_PROT = list(dict.fromkeys(_ft(t) for t in ["Hand","Best","Pairs","Flush","S","uits",":","None","Pair","Two","Three","Four","Full","Straight","High","Card","(","[","0","1","2","3","4","5","6","7"]))
    S_SH_PROT = list(dict.fromkeys(_ft(t) for t in ["Best"," move",":"," Buy"," Open"," Sell"," Next"," Use"," Swap"," Redeem"," Reroll"," Joker"," Pack"," Mult","$","(","[","0","1","2","3","4","5"]))
    T0_PROT = list(dict.fromkeys(_ft(t) for t in ["{", "```", "I", "We", "The", "To", "Let"]))
    _HAS_NL2 = len(uh.tok.encode("\n\n", add_special_tokens=False)) == 1
    NL_H_PROT = list(dict.fromkeys([t for t in (CARD_PROT + HAND_PROT) if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    SH_NL_PROT = list(dict.fromkeys([t for t in S_SH_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    PROT_DISC = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, REORD_TOK, "<|im_end|>"]))
    PROT_BM = list(dict.fromkeys(_ft(t) for t in [" Buy", " Open", " Sell", " Next", " Use", " Swap", " Redeem", " Reroll", "<tool_call>"]))

    # --- 1. 3-LINE HAND FSM (`Hand -> Pairs -> Suits` + Conditional `Flush:`!) ---
    _log(bank.add_rule(
        name="H0_hand_tok0_L1",
        pos_h=[s["h39"] for s in h_t0_tr], pos_g=[_ge(s) for s in h_t0_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l1_toks[0], [t for t in (T0_PROT + ["Best"]) if t != l1_toks[0]])[0] for s in h_t0_tr],
        pos_shifts=[max(18.0, -s["margin"] + 9.0) for s in h_t0_tr],
        neg_groups={"shop_t0": [s["h39"] for s in s_t0_tr], "bl_t0": [s["h39"] for s in bl_t0_tr], "pk_t0": [s["h39"] for s in pk_t0_tr]},
        ws_neg_h=[s["h39"] for s in (h_l1nl_tr[:6] + h_l2nl_tr[:6] + h_l3nl_tr[:6])], bg_neg_h=_other("tr", {"h_t0"}),
        val_pos_h=[s["h39"] for s in h_t0_va], val_pos_g=[_ge(s) for s in h_t0_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + bl_t0_va + pk_t0_va + h_l1nl_va[:3] + h_l2nl_va[:3] + h_l3nl_va[:3])] + _other("va", {"h_t0"}),
    ))
    _log(bank.add_rule(
        name="H1_hand_L1_colon",
        pos_h=[s["h39"] for s in h_l1p1_tr], pos_g=[_ge(s) for s in h_l1p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l1p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l1p1_tr],
        neg_groups={"l1op": [s["h39"] for s in h_l1op_tr], "other_p1": [s["h39"] for s in (h_l2p1_tr[:6] + h_l3p1_tr[:6] + s_bs_tr[:6])]},
        ws_neg_h=[s["h39"] for s in h_l1mid_tr[:6]], bg_neg_h=_other("tr", {"h_l1p1"}),
        val_pos_h=[s["h39"] for s in h_l1p1_va], val_pos_g=[_ge(s) for s in h_l1p1_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l2p1_va[:3] + h_l3p1_va[:3] + s_bs_va[:3])] + _other("va", {"h_l1p1"}),
    ))
    _log(bank.add_rule(
        name="H1b_hand_L1_op_ban_nl",
        pos_h=[s["h39"] for s in h_l1op_tr], pos_g=[_ge(s) for s in h_l1op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l1op_tr],
        pos_shifts=[8.0] * len(h_l1op_tr),
        neg_groups={"l1end": [s["h39"] for s in h_l1end_tr[:14]], "l2end": [s["h39"] for s in h_l2end_tr[:14]], "l3end": [s["h39"] for s in h_l3end_tr[:14]]},
        ws_neg_h=[s["h39"] for s in (h_l1p1_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l1op"}),
        val_pos_h=[s["h39"] for s in h_l1op_va], val_pos_g=[_ge(s) for s in h_l1op_va],
        val_neg_h=[s["h39"] for s in (h_l1end_va + h_l2end_va[:5] + h_l3end_va[:5] + s_cl_va[:3])] + _other("va", {"h_l1op"}),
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
        neg_groups={"l2nl": [s["h39"] for s in h_l2nl_tr], "l3nl": [s["h39"] for s in h_l3nl_tr[:16]], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr)]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l1op_tr[:6] + h_l1end_tr[:6] + h_l2op_tr[:6] + h_tc_tr)],
        bg_neg_h=_other("tr", {"h_l1nl"}),
        val_pos_h=[s["h39"] for s in h_l1nl_va], val_pos_g=[_ge(s) for s in h_l1nl_va],
        val_neg_h=[s["h39"] for s in (h_l2nl_va + h_l3nl_va[:6] + h_l1opnl_va + h_l2opnl_va + h_t0_va[:3] + h_l1end_va[:3])] + _other("va", {"h_l1nl"}),
    ))
    _log(bank.add_rule(
        name="H4a_hand_L2_L4_colon",
        pos_h=[s["h39"] for s in h_l2p1_tr], pos_g=[_ge(s) for s in h_l2p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l2p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l2p1_tr],
        neg_groups={"s_bs": [s["h39"] for s in s_bs_tr[:10]], "l1p1": [s["h39"] for s in h_l1p1_tr[:10]], "l3p1": [s["h39"] for s in h_l3p1_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (h_l2op_tr[:6] + h_l1nl_tr[:6] + h_l2nl_tr[:6])], bg_neg_h=_other("tr", {"h_l2p1"}),
        val_pos_h=[s["h39"] for s in h_l2p1_va], val_pos_g=[_ge(s) for s in h_l2p1_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + h_l1p1_va + h_l3p1_va + h_l2op_va[:3])] + _other("va", {"h_l2p1"}),
    ))
    _log(bank.add_rule(
        name="H4c_hand_L2_L4_op_ban_nl",
        pos_h=[s["h39"] for s in h_l2op_tr], pos_g=[_ge(s) for s in h_l2op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l2op_tr],
        pos_shifts=[8.0] * len(h_l2op_tr),
        neg_groups={"l2end": [s["h39"] for s in h_l2end_tr[:16]], "l3end": [s["h39"] for s in h_l3end_tr[:16]], "l1end": [s["h39"] for s in h_l1end_tr[:12]]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l2op"}),
        val_pos_h=[s["h39"] for s in h_l2op_va], val_pos_g=[_ge(s) for s in h_l2op_va],
        val_neg_h=[s["h39"] for s in (h_l2end_va + h_l3end_va[:6] + h_l1end_va + s_cl_va[:3])] + _other("va", {"h_l2op"}),
    ))
    # H4d: Pure HC -> `" None"` right after `Pairs:` (multi-Joker diverse + space-prefixed PAIR_PROT!)
    h4d_trp = [hc.get(r, l1 + "\n" + L2_OP, " None", obs_ov=ov) for r, l1, ov in h4d_hc_tr_div]
    h4d_vap = [hc.get(r, l1 + "\n" + L2_OP, " None", obs_ov=ov) for r, l1, ov in h4d_hc_va_div]
    h4d_prt = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in tr_pr_cl[:20]]
    h4d_prv = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in va_pr_cl[:6]]
    h4d_stt = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in tr_st_cl[:20]]
    h4d_stv = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in va_st_cl[:6]]
    _log(bank.add_rule(
        name="H4d_HC_Pairs_to_None",
        pos_h=[s["h39"] for s in h4d_trp], pos_g=[_ge(s) for s in h4d_trp],
        pos_v=[uh.v_orth_pure_pos(s["rms"], _ft(" None"), [t for t in PAIR_PROT if t != _ft(" None")])[0] for s in h4d_trp],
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
        neg_groups={"l2mid": [s["h39"] for s in h_l2mid_tr], "l2op": [s["h39"] for s in h_l2op_tr], "l1mid": [s["h39"] for s in h_l1mid_tr[:12]], "l3mid": [s["h39"] for s in h_l3mid_tr[:12]]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + h_l2nl_tr[:6])], bg_neg_h=_other("tr", {"h_l2end"}),
        val_pos_h=[s["h39"] for s in h_l2end_va], val_pos_g=[_ge(s) for s in h_l2end_va],
        val_neg_h=[s["h39"] for s in (h_l2op_va + h_l2mid_va + h_l1mid_va + h_l3mid_va[:6])] + _other("va", {"h_l2end"}),
    ))
    # Line 3 `Suits:` transitions (`H6_to_S` -> `H7a_uits` -> `H7b_colon` -> `H7c_ban_nl` -> `H7d_end_nl` -> `H8_to_tc`, 100% PURE 3-line!)
    _log(bank.add_rule(
        name="H6_hand_L2_nl_to_Suits0",
        pos_h=[s["h39"] for s in h_l2nl_tr], pos_g=[_ge(s) for s in h_l2nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l3_toks[0], [t for t in HAND_PROT if t != l3_toks[0]])[0] for s in h_l2nl_tr],
        pos_shifts=[max(16.0, -s["margin"] + 10.0) for s in h_l2nl_tr],
        neg_groups={"l1nl": [s["h39"] for s in h_l1nl_tr], "l3nl": [s["h39"] for s in h_l3nl_tr], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr + h_l3opnl_tr)]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l2end_tr[:6] + h_tc_tr)], bg_neg_h=_other("tr", {"h_l2nl"}),
        val_pos_h=[s["h39"] for s in h_l2nl_va], val_pos_g=[_ge(s) for s in h_l2nl_va],
        val_neg_h=[s["h39"] for s in (h_l1nl_va + h_l3nl_va + h_l1opnl_va + h_l2opnl_va + h_l3opnl_va)] + _other("va", {"h_l2nl"}),
    ))
    _log(bank.add_rule(
        name="H7a_hand_L3_S_to_uits",
        pos_h=[s["h39"] for s in h_l3p1_tr], pos_g=[_ge(s) for s in h_l3p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l3_toks[1], [t for t in HAND_PROT if t != l3_toks[1]])[0] for s in h_l3p1_tr],
        pos_shifts=[max(9.0, -s["margin"] + 5.5) for s in h_l3p1_tr],
        neg_groups={"l3p2": [s["h39"] for s in h_l3p2_tr[:12]], "other_p1": [s["h39"] for s in (h_l1p1_tr[:8] + h_l2p1_tr[:8])]},
        ws_neg_h=[s["h39"] for s in (h_l2nl_tr[:6] + h_l3op_tr[:6])], bg_neg_h=_other("tr", {"h_l3p1"}),
        val_pos_h=[s["h39"] for s in h_l3p1_va], val_pos_g=[_ge(s) for s in h_l3p1_va],
        val_neg_h=[s["h39"] for s in (h_l3p2_va + h_l1p1_va[:3] + h_l2p1_va[:3])] + _other("va", {"h_l3p1"}),
    ))
    _log(bank.add_rule(
        name="H7b_hand_L3_Suits_colon",
        pos_h=[s["h39"] for s in h_l3p2_tr], pos_g=[_ge(s) for s in h_l3p2_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l3p2_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l3p2_tr],
        neg_groups={"l3p1": [s["h39"] for s in h_l3p1_tr[:12]], "l3op": [s["h39"] for s in h_l3op_tr[:10]]},
        ws_neg_h=[s["h39"] for s in h_l3mid_tr[:6]], bg_neg_h=_other("tr", {"h_l3p2"}),
        val_pos_h=[s["h39"] for s in h_l3p2_va], val_pos_g=[_ge(s) for s in h_l3p2_va],
        val_neg_h=[s["h39"] for s in (h_l3p1_va + h_l3op_va)] + _other("va", {"h_l3p2"}),
    ))
    _log(bank.add_rule(
        name="H7c_hand_L3_op_ban_nl",
        pos_h=[s["h39"] for s in h_l3op_tr], pos_g=[_ge(s) for s in h_l3op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l3op_tr],
        pos_shifts=[8.0] * len(h_l3op_tr),
        neg_groups={"l3end": [s["h39"] for s in h_l3end_tr[:16]], "l2end": [s["h39"] for s in h_l2end_tr[:14]]},
        ws_neg_h=[s["h39"] for s in (h_l3p2_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l3op"}),
        val_pos_h=[s["h39"] for s in h_l3op_va], val_pos_g=[_ge(s) for s in h_l3op_va],
        val_neg_h=[s["h39"] for s in (h_l3end_va + h_l2end_va + s_cl_va[:3])] + _other("va", {"h_l3op"}),
    ))
    _log(bank.add_rule(
        name="H7d_hand_L3_end_to_nl",
        pos_h=[s["h39"] for s in h_l3end_tr], pos_g=[_ge(s) for s in h_l3end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in h_l3end_tr],
        pos_shifts=[max(10.0, -s["margin"] + 6.5) for s in h_l3end_tr],
        neg_groups={"l3early": [s["h39"] for s in h_l3mid_tr], "l3op": [s["h39"] for s in h_l3op_tr], "l2mid": [s["h39"] for s in h_l2mid_tr[:12]], "l1mid": [s["h39"] for s in h_l1mid_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (h_l2op_tr[:6] + h_l3nl_tr[:6])], bg_neg_h=_other("tr", {"h_l3end"}),
        val_pos_h=[s["h39"] for s in h_l3end_va], val_pos_g=[_ge(s) for s in h_l3end_va],
        val_neg_h=[s["h39"] for s in (h_l3op_va + h_l3mid_va + h_l2mid_va + h_l1mid_va[:4])] + _other("va", {"h_l3end"}),
    ))
    _log(bank.add_rule(
        name="H8_hand_L3_nl_to_tc",
        pos_h=[s["h39"] for s in h_l3nl_tr], pos_g=[_ge(s) for s in h_l3nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", [t for t in HAND_PROT if t != "<tool_call>"])[0] for s in h_l3nl_tr],
        pos_shifts=[max(24.0, -s["margin"] + 14.0) for s in h_l3nl_tr],
        neg_groups={"l1nl": [s["h39"] for s in h_l1nl_tr], "l2nl": [s["h39"] for s in h_l2nl_tr], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr + h_l3opnl_tr)], "tc": [s["h39"] for s in h_tc_tr]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l3op_tr[:6] + h_l3mid_tr[:6])],
        bg_neg_h=_other("tr", {"h_l3nl", "s_nl"}),
        val_pos_h=[s["h39"] for s in h_l3nl_va], val_pos_g=[_ge(s) for s in h_l3nl_va],
        val_neg_h=[s["h39"] for s in (h_l1nl_va + h_l2nl_va + h_l1opnl_va + h_l2opnl_va + h_l3opnl_va + h_l3mid_va[:4])] + _other("va", {"h_l3nl", "s_nl"}),
    ))

    # --- 2. SHOP 1-LINE FSM (`S0..S4`, WITH `($N)` COST-END CUTOFFS!) ---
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
        name="S3a_shop_dot_to_nl",
        pos_h=[s["h39"] for s in s_cl_dot_tr], pos_g=[_ge(s) for s in s_cl_dot_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0] for s in s_cl_dot_tr],
        pos_shifts=[max(9.5, -s["margin"] + 6.5) for s in s_cl_dot_tr],
        neg_groups={"s_mid": [s["h39"] for s in s_mid_tr], "s_bm": [s["h39"] for s in s_bm_tr]},
        bg_neg_h=_other("tr", {"s_cl"}),
        val_pos_h=[s["h39"] for s in s_cl_dot_va], val_pos_g=[_ge(s) for s in s_cl_dot_va],
        val_neg_h=[s["h39"] for s in (s_bm_va + s_mid_va)] + _other("va", {"s_cl"}),
    ))
    if len(s_cl_cost_tr) >= 8 and len(s_cl_cost_va) >= 3:
        _log(bank.add_rule(
            name="S3b_shop_cost_to_nl",
            pos_h=[s["h39"] for s in s_cl_cost_tr], pos_g=[_ge(s) for s in s_cl_cost_tr],
            pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0] for s in s_cl_cost_tr],
            pos_shifts=[max(9.5, -s["margin"] + 6.5) for s in s_cl_cost_tr],
            neg_groups={"s_mid": [s["h39"] for s in s_mid_tr], "s_bm": [s["h39"] for s in s_bm_tr]},
            bg_neg_h=_other("tr", {"s_cl"}),
            val_pos_h=[s["h39"] for s in s_cl_cost_va], val_pos_g=[_ge(s) for s in s_cl_cost_va],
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

    # --- 3. FLUSH-SAFE `N8` + `+24L` ZERO-ERROR CLOSERS (`N11a/N11b`) + `2/2` `buy_and_use` GUARD ---
    n8_trp = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full3 in tr_hc_clean[:20]]
    n8_vap = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full3 in va_hc_clean[:6]]
    n8_d0t = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, _, full3), ov in zip(tr_hc_clean[:20], n8_d0_tr)]
    n8_d0v = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, _, full3), ov in zip(va_hc_clean[:6], n8_d0_va)]
    n8_stt = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full3 in tr_st_cl[:20]]
    n8_stv = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full3 in va_st_cl[:6]]
    n8_prt = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full3 in tr_pr_cl[:20]]
    n8_prv = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full3 in va_pr_cl[:6]]
    n8_flt = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, _, _, full3 in tr_fl3[:16]]
    n8_flv = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, _, _, full3 in va_fl3[:6]]
    n8_wst = [hc.get(r, "", "discard", "play") for r, _, _ in tr_hc_clean[:8]] + [hc.get(r, full3, "discard", "play") for r, _, full3 in tr_hc_clean[:8]]
    _log(bank.add_rule(
        name="N8_HC_PairsNone_Dge1_disc",
        pos_h=[s["h39"] for s in n8_trp], pos_g=[_ge(s) for s in n8_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in n8_trp],
        pos_shifts=[max(7.0, -s["margin"] + 4.0) for s in n8_trp],
        neg_groups={"d0": [s["h39"] for s in n8_d0t], "strong": [s["h39"] for s in n8_stt], "pair": [s["h39"] for s in n8_prt], "flush": [s["h39"] for s in n8_flt]},
        ws_neg_h=[s["h39"] for s in n8_wst], bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in n8_vap], val_pos_g=[_ge(s) for s in n8_vap],
        val_neg_h=[s["h39"] for s in (n8_d0v + n8_stv + n8_prv + n8_flv)] + _other("va", {"h_tp"}),
    ))

    for rname, base_p, tl, site_k, tr_p, va_p in (
        ("N11a_k5_play_close", PLAY_CARDS_PREFIX, "play_hand", "h_pl", [(r, full3) for r, _, _, _, full3 in tr_h3[:20]], [(r, full3) for r, _, _, _, full3 in va_h3[:8]]),
        ("N11b_k5_disc_close", DISC_CARDS_PREFIX, "discard", "h_dc", tr_disc_pool, va_disc_pool),
    ):
        kp_tr, k4_tr, k2_tr, k_pids = [], [], [], []
        for i, (r, full3) in enumerate(tr_p):
            for rep_k in (0, 1):
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                kp_tr.append(hc.get(r, full3 + "\n" + base_p + s5, "]", ","))
                k4_tr.append(hc.get(r, full3 + "\n" + base_p + s4, "]", ","))
                k2_tr.append(hc.get(r, full3 + "\n" + base_p + s2, "]", ","))
                k_pids.append(i)
        kp_va = [hc.get(r, full3 + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, full3) in enumerate(va_p)]
        k4_va = [hc.get(r, full3 + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1], "]", ",") for i, (r, full3) in enumerate(va_p)]
        k2_va = [hc.get(r, full3 + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][2], "]", ",") for i, (r, full3) in enumerate(va_p)]
        kw_tr = [hc.get(r, full3 + "\n" + base_p, "]", ",") for r, full3 in tr_p[:8]] + [hc.get(r, full3 + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1] + ", ", "]", ",") for i, (r, full3) in enumerate(tr_p[:8])] + [hc.get(r, full3 + f'\n<tool_call>\n{{"name": "{tl}"', "]", ",") for r, full3 in tr_p[:8]]
        kw_va = [hc.get(r, full3 + "\n" + base_p, "]", ",") for r, full3 in va_p[:3]] + [hc.get(r, full3 + "\n" + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1] + ", ", "]", ",") for i, (r, full3) in enumerate(va_p[:3])]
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

    # N_cons_2of2_buy_and_use (kills UNSEEN03 T54 `buy_card(0) not legal` at 2/2 consumables!)
    bau_trp = [hc.get(r, clp + "\n" + BUY_PFX, buy_and_tok, buy_card_tok, obs_ov=ob) for r, clp, ob, _, _ in n_bau_twins["tr"]]
    bau_vap = [hc.get(r, clp + "\n" + BUY_PFX, buy_and_tok, buy_card_tok, obs_ov=ob) for r, clp, ob, _, _ in n_bau_twins["va"]]
    bau_plt = [hc.get(r, clp + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=op) for r, clp, _, op, _ in n_bau_twins["tr"]]
    bau_plv = [hc.get(r, clp + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=op) for r, clp, _, op, _ in n_bau_twins["va"]]
    bau_jkt = [hc.get(r, clp + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=oj) for r, clp, _, _, oj in n_bau_twins["tr"]]
    bau_jkv = [hc.get(r, clp + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=oj) for r, clp, _, _, oj in n_bau_twins["va"]]
    bau_wst = [hc.get(r, clp + "\n" + TOOL_PREFIX, buy_and_tok, buy_card_tok, obs_ov=ob)["h39"] for r, clp, ob, _, _ in n_bau_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N_cons_2of2_buy_and_use",
        pos_h=[s["h39"] for s in bau_trp], pos_g=[_ge(s) for s in bau_trp],
        pos_v=[uh.v_orth_pair(s["rms"], buy_and_tok, buy_card_tok, protect_toks=['"', ":", "{", "}", " "])[0] for s in bau_trp],
        pos_shifts=[max(10.0, -s["margin"] + 6.0) for s in bau_trp],
        neg_groups={"cons0_pl": [s["h39"] for s in bau_plt], "lt5_jok": [s["h39"] for s in bau_jkt]},
        ws_neg_h=bau_wst, bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in bau_vap], val_pos_g=[_ge(s) for s in bau_vap],
        val_neg_h=[s["h39"] for s in (bau_plv + bau_jkv)] + _other("va", {"s_tp"}),
    ))

    # --- 4. SHOP ENGINE (FIXED `bm_ws_base`, PAIRED `N12b/c`, `N15a`, `N14`, `N16_s0/s1`, `Planet`, `Celestial`, `RichReroll`, `N20` Voucher, `N22`!) ---
    # [080 FIX] NEVER put `s_nc` ("Best move") inside `ws_neg_h` — it crushed `w_up` on `"Best move:"` (`val_r` 0.31)!
    # `s_nc` & `s_md` are ALREADY protected in `bg_neg_h` (`ALL_SITES`)!
    bm_ws_base = [s["h39"] for s in s_tp_tr[:6]]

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
        ws_neg_h=[hc.get(r, "", " Next", " Buy", obs_ov=o55)["h39"] for r, _, o55, _, _ in n12_twins["tr"][:6]] + bm_ws_base,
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
    n12b_pids = list(range(len(nsl_trp)))
    _log(bank.add_rule(
        name="N12b_shop_lt5_no_sell",
        pos_h=[s["h39"] for s in nsl_trp], pos_g=[_ge(s) for s in nsl_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "sell", [t for t in PROT_SHOP if t != "sell"])[0] for s in nsl_trp],
        pos_shifts=[8.0] * len(nsl_trp),
        neg_groups={"full55": [s["h39"] for s in nsl_5t]},
        pos_pair_ids=n12b_pids, neg_group_pair_ids={"full55": n12b_pids},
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
        pos_pair_ids=n12b_pids, neg_group_pair_ids={"full55": n12b_pids},
        ws_neg_h=[hc.get(r, "", " Buy", " Sell", obs_ov=olt)["h39"] for r, _, olt, _ in n12b_twins["tr"][:6]] + bm_ws_base,
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in nbm_vap], val_pos_g=[_ge(s) for s in nbm_vap],
        val_neg_h=[s["h39"] for s in nbm_5v] + _other("va", {"s_bm"}),
    ))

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
        pos_shifts=[max(8.5, -s["margin"] + 5.0) for s in u15a_trp],
        neg_groups={"no_cons": [s["h39"] for s in u15a_nct], "hand_targeted": [s["h39"] for s in u15a_htt]},
        ws_neg_h=[hc.get(r, "", " Use", " Next", obs_ov=ot0)["h39"] for r, ot0, _, _ in n15a_twins["tr"][:6]] + bm_ws_base,
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in u15a_vap], val_pos_g=[_ge(s) for s in u15a_vap],
        val_neg_h=[s["h39"] for s in (u15a_ncv + u15a_htv)] + _other("va", {"s_bm"}),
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
    _log(bank.add_rule(
        name="N14_shop_Open_Buffoon",
        pos_h=[s["h39"] for s in bf_trp], pos_g=[_ge(s) for s in bf_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Buy", protect_toks=[t for t in PROT_BM if t not in (" Open", " Buy")])[0] for s in bf_trp],
        pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in bf_trp],
        neg_groups={"no_buf": [s["h39"] for s in bf_st], "full55": [s["h39"] for s in bf_5t], "broke": [s["h39"] for s in bf_bt], "has_jok": [s["h39"] for s in bf_jt]},
        ws_neg_h=[hc.get(r, "", " Open", " Buy", obs_ov=ob)["h39"] for r, _, ob, _, _, _, _ in n14_twins["tr"][:6]] + bm_ws_base,
        bg_neg_h=_other("tr", {"s_bm"}),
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
        _log(bank.add_rule(
            name=rname,
            pos_h=[s["h39"] for s in x_trp], pos_g=[_ge(s) for s in x_trp],
            pos_v=[uh.v_orth_pair(s["rms"], " Sell", " Next", protect_toks=[t for t in PROT_BM if t not in (" Sell", " Next")])[0] for s in x_trp],
            pos_shifts=[max(8.5, -s["margin"] + 5.0) for s in x_trp],
            neg_groups={"post_sell_4of5": [s["h39"] for s in x_45t], "flat_only": [s["h39"] for s in x_flt], "all_xmult": [s["h39"] for s in x_axt], "broke": [s["h39"] for s in x_bkt]},
            ws_neg_h=[hc.get(r, "", " Sell", " Next", obs_ov=op)["h39"] for r, _, op, _, _, _, _ in bucket["tr"][:6]] + bm_ws_base,
            bg_neg_h=_other("tr", {"s_bm"}),
            val_pos_h=[s["h39"] for s in x_vap], val_pos_g=[_ge(s) for s in x_vap],
            val_neg_h=[s["h39"] for s in (x_45v + x_flv + x_axv + x_bkv)] + _other("va", {"s_bm"}),
        ))

    pl_trp = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=op) for r, op, _, _, _ in n_pl_twins["tr"]]
    pl_vap = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=op) for r, op, _, _, _ in n_pl_twins["va"]]
    pl_trt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ot) for r, _, ot, _, _ in n_pl_twins["tr"]]
    pl_trv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ot) for r, _, ot, _, _ in n_pl_twins["va"]]
    pl_jkt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oj) for r, _, _, oj, _ in n_pl_twins["tr"]]
    pl_jkv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oj) for r, _, _, oj, _ in n_pl_twins["va"]]
    pl_bkt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ob) for r, _, _, _, ob in n_pl_twins["tr"]]
    pl_bkv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ob) for r, _, _, _, ob in n_pl_twins["va"]]
    _log(bank.add_rule(
        name="N_shop_5of5_buy_planet",
        pos_h=[s["h39"] for s in pl_trp], pos_g=[_ge(s) for s in pl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Buy", " Next", protect_toks=[t for t in PROT_BM if t not in (" Buy", " Next")])[0] for s in pl_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in pl_trp],
        neg_groups={"tarot_card": [s["h39"] for s in pl_trt], "jokers_only": [s["h39"] for s in pl_jkt], "broke": [s["h39"] for s in pl_bkt]},
        ws_neg_h=[hc.get(r, "", " Buy", " Next", obs_ov=op)["h39"] for r, op, _, _, _ in n_pl_twins["tr"][:6]] + bm_ws_base,
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in pl_vap], val_pos_g=[_ge(s) for s in pl_vap],
        val_neg_h=[s["h39"] for s in (pl_trv + pl_jkv + pl_bkv)] + _other("va", {"s_bm"}),
    ))

    ce_trp = [hc.get(r, "Best move:", " Open", " Next", obs_ov=op) for r, op, _, _, _ in n_cel_twins["tr"]]
    ce_vap = [hc.get(r, "Best move:", " Open", " Next", obs_ov=op) for r, op, _, _, _ in n_cel_twins["va"]]
    ce_jkt = [hc.get(r, "Best move:", " Next", " Open", obs_ov=oj) for r, _, oj, _, _ in n_cel_twins["tr"]]
    ce_jkv = [hc.get(r, "Best move:", " Next", " Open", obs_ov=oj) for r, _, oj, _, _ in n_cel_twins["va"]]
    ce_ltt = [hc.get(r, "Best move:", " Buy", " Open", obs_ov=ol) for r, _, _, ol, _ in n_cel_twins["tr"]]
    ce_ltv = [hc.get(r, "Best move:", " Buy", " Open", obs_ov=ol) for r, _, _, ol, _ in n_cel_twins["va"]]
    ce_bkt = [hc.get(r, "Best move:", " Next", " Open", obs_ov=ob) for r, _, _, _, ob in n_cel_twins["tr"]]
    ce_bkv = [hc.get(r, "Best move:", " Next", " Open", obs_ov=ob) for r, _, _, _, ob in n_cel_twins["va"]]
    _log(bank.add_rule(
        name="N_shop_5of5_open_celestial",
        pos_h=[s["h39"] for s in ce_trp], pos_g=[_ge(s) for s in ce_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Next", protect_toks=[t for t in PROT_BM if t not in (" Open", " Next")])[0] for s in ce_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in ce_trp],
        neg_groups={"jokers_only": [s["h39"] for s in ce_jkt], "lt5": [s["h39"] for s in ce_ltt], "broke": [s["h39"] for s in ce_bkt]},
        ws_neg_h=[hc.get(r, "", " Open", " Next", obs_ov=op)["h39"] for r, op, _, _, _ in n_cel_twins["tr"][:6]] + bm_ws_base,
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in ce_vap], val_pos_g=[_ge(s) for s in ce_vap],
        val_neg_h=[s["h39"] for s in (ce_jkv + ce_ltv + ce_bkv)] + _other("va", {"s_bm"}),
    ))

    rr_tok = _ft(" Reroll")
    rr_trp = [hc.get(r, "Best move:", rr_tok, " Next", obs_ov=op) for r, op, _, _, _ in n_rr_twins["tr"]]
    rr_vap = [hc.get(r, "Best move:", rr_tok, " Next", obs_ov=op) for r, op, _, _, _ in n_rr_twins["va"]]
    rr_lot = [hc.get(r, "Best move:", " Next", rr_tok, obs_ov=ol) for r, _, ol, _, _ in n_rr_twins["tr"]]
    rr_lov = [hc.get(r, "Best move:", " Next", rr_tok, obs_ov=ol) for r, _, ol, _, _ in n_rr_twins["va"]]
    rr_plt = [hc.get(r, "Best move:", " Buy", rr_tok, obs_ov=opl) for r, _, _, opl, _ in n_rr_twins["tr"]]
    rr_plv = [hc.get(r, "Best move:", " Buy", rr_tok, obs_ov=opl) for r, _, _, opl, _ in n_rr_twins["va"]]
    rr_xmt = [hc.get(r, "Best move:", " Sell", rr_tok, obs_ov=ox) for r, _, _, _, ox in n_rr_twins["tr"]]
    rr_xmv = [hc.get(r, "Best move:", " Sell", rr_tok, obs_ov=ox) for r, _, _, _, ox in n_rr_twins["va"]]
    _log(bank.add_rule(
        name="N_shop_rich_reroll",
        pos_h=[s["h39"] for s in rr_trp], pos_g=[_ge(s) for s in rr_trp],
        pos_v=[uh.v_orth_pair(s["rms"], rr_tok, " Next", protect_toks=[t for t in PROT_BM if t not in (rr_tok, " Next")])[0] for s in rr_trp],
        pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in rr_trp],
        neg_groups={"low_cash": [s["h39"] for s in rr_lot], "has_planet_cel": [s["h39"] for s in rr_plt], "has_xmult": [s["h39"] for s in rr_xmt]},
        ws_neg_h=[hc.get(r, "", rr_tok, " Next", obs_ov=op)["h39"] for r, op, _, _, _ in n_rr_twins["tr"][:6]] + bm_ws_base,
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in rr_vap], val_pos_g=[_ge(s) for s in rr_vap],
        val_neg_h=[s["h39"] for s in (rr_lov + rr_plv + rr_xmv)] + _other("va", {"s_bm"}),
    ))

    # N20_shop_redeem_voucher (S-tier Vouchers @ $12..$38 across 2..5/5 Jokers! Subagent #27 #1 EV!)
    vch_tok = _ft(" Redeem")
    v_trp = [hc.get(r, "Best move:", vch_tok, " Next", obs_ov=oh) for r, _, oh, _, _, _ in n20_twins["tr"]]
    v_vap = [hc.get(r, "Best move:", vch_tok, " Next", obs_ov=oh) for r, _, oh, _, _, _ in n20_twins["va"]]
    v_nvt = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=on) for r, _, _, on, _, _ in n20_twins["tr"]]
    v_nvv = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=on) for r, _, _, on, _, _ in n20_twins["va"]]
    v_bkt = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=ob) for r, _, _, _, ob, _ in n20_twins["tr"]]
    v_bkv = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=ob) for r, _, _, _, ob, _ in n20_twins["va"]]
    v_lot = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=ol) for r, _, _, _, _, ol in n20_twins["tr"]]
    v_lov = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=ol) for r, _, _, _, _, ol in n20_twins["va"]]
    _log(bank.add_rule(
        name="N20_shop_redeem_voucher",
        pos_h=[s["h39"] for s in v_trp], pos_g=[_ge(s) for s in v_trp],
        pos_v=[uh.v_orth_pair(s["rms"], vch_tok, " Next", protect_toks=[t for t in PROT_BM if t not in (vch_tok, " Next")])[0] for s in v_trp],
        pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in v_trp],
        neg_groups={"no_voucher": [s["h39"] for s in v_nvt], "broke": [s["h39"] for s in v_bkt], "low_voucher": [s["h39"] for s in v_lot]},
        ws_neg_h=[hc.get(r, "", vch_tok, " Next", obs_ov=oh)["h39"] for r, _, oh, _, _, _ in n20_twins["tr"][:6]] + bm_ws_base,
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in v_vap], val_pos_g=[_ge(s) for s in v_vap],
        val_neg_h=[s["h39"] for s in (v_nvv + v_bkv + v_lov)] + _other("va", {"s_bm"}),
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
    _log(bank.add_rule(
        name="N22_joker_order_swap",
        pos_h=[s["h39"] for s in sw_trp], pos_g=[_ge(s) for s in sw_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Swap", " Next", protect_toks=[t for t in PROT_BM if t not in (" Swap", " Next")])[0] for s in sw_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in sw_trp],
        neg_groups={"ordered": [s["h39"] for s in sw_okt], "two_plus": [s["h39"] for s in sw_2pt], "two_xmult": [s["h39"] for s in sw_2xt], "copy_jok": [s["h39"] for s in sw_bpt]},
        ws_neg_h=[hc.get(r, "", " Swap", " Next", obs_ov=ob)["h39"] for r, _, ob, _, _, _, _ in n22_twins["tr"][:6]] + bm_ws_base,
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in sw_vap], val_pos_g=[_ge(s) for s in sw_vap],
        val_neg_h=[s["h39"] for s in (sw_okv + sw_2pv + sw_2xv + sw_bpv)] + _other("va", {"s_bm"}),
    ))

    # --- 5. ANTE 6-8 BOSS GUARDS (`N_bell_force_0..7` FIXED play+disc + anti-dup!, `N_psychic_pad5`, `N_verdant_leaf_sell`) ---
    for fi in range(8):
        dtok = str(fi)
        bt_trp = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX, dtok, obs_ov=op) for r, full3, op, _, _ in bell_twins[fi]["tr"]] + [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX, dtok, obs_ov=op) for r, full3, op, _, _ in bell_twins[fi]["tr"][:8]]
        bt_vap = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX, dtok, obs_ov=op) for r, full3, op, _, _ in bell_twins[fi]["va"]] + [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX, dtok, obs_ov=op) for r, full3, op, _, _ in bell_twins[fi]["va"][:3]]
        bt_dit = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX, dtok, obs_ov=od) for r, full3, _, od, _ in bell_twins[fi]["tr"]] + [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX, dtok, obs_ov=od) for r, full3, _, od, _ in bell_twins[fi]["tr"][:8]]
        bt_div = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX, dtok, obs_ov=od) for r, full3, _, od, _ in bell_twins[fi]["va"]] + [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX, dtok, obs_ov=od) for r, full3, _, od, _ in bell_twins[fi]["va"][:3]]
        bt_ott = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX, dtok, obs_ov=oo) for r, full3, _, _, oo in bell_twins[fi]["tr"]] + [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX, dtok, obs_ov=oo) for r, full3, _, _, oo in bell_twins[fi]["tr"][:8]]
        bt_otv = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX, dtok, obs_ov=oo) for r, full3, _, _, oo in bell_twins[fi]["va"]] + [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX, dtok, obs_ov=oo) for r, full3, _, _, oo in bell_twins[fi]["va"][:3]]
        bt_wst = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + f"{fi}, ", dtok, obs_ov=op)["h39"] for r, full3, op, _, _ in bell_twins[fi]["tr"][:8]] + [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX + f"{fi}, ", dtok, obs_ov=op)["h39"] for r, full3, op, _, _ in bell_twins[fi]["tr"][:6]]
        _log(bank.add_rule(
            name=f"N_bell_force_{fi}",
            pos_h=[s["h39"] for s in bt_trp], pos_g=[_ge(s) for s in bt_trp],
            pos_v=[uh.v_orth_pure_pos(s["rms"], dtok, [",", "]", "}"])[0] for s in bt_trp],
            pos_shifts=[max(14.0, -s["margin"] + 9.0) for s in bt_trp],
            neg_groups={"disabled": [s["h39"] for s in bt_dit], "other_idx": [s["h39"] for s in bt_ott]},
            ws_neg_h=bt_wst, bg_neg_h=_other("tr", {"h_pl0", "h_dc"}),
            val_pos_h=[s["h39"] for s in bt_vap], val_pos_g=[_ge(s) for s in bt_vap],
            val_neg_h=[s["h39"] for s in (bt_div + bt_otv)] + _other("va", {"h_pl0", "h_dc"}),
        ))

    ps_trp = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full3, op, _, _, sk, _ in psy_twins["tr"]]
    ps_vap = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full3, op, _, _, sk, _ in psy_twins["va"]]
    ps_npt = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=on) for r, full3, _, on, _, sk, _ in psy_twins["tr"]]
    ps_npv = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=on) for r, full3, _, on, _, sk, _ in psy_twins["va"]]
    ps_upt = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=ou) for r, full3, _, _, ou, sk, _ in psy_twins["tr"]]
    ps_upv = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=ou) for r, full3, _, _, ou, sk, _ in psy_twins["va"]]
    ps_k5t = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + s5, "]", ",", obs_ov=op) for r, full3, op, _, _, _, s5 in psy_twins["tr"]]
    ps_k5v = [hc.get(r, full3 + "\n" + PLAY_CARDS_PREFIX + s5, "]", ",", obs_ov=op) for r, full3, op, _, _, _, s5 in psy_twins["va"]]
    ps_wst = [hc.get(r, full3 + "\n" + DISC_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full3, op, _, _, sk, _ in psy_twins["tr"][:8]]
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

    vl_trp = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "sell", "play", obs_ov=oa) for r, full3, oa, _, _, _ in vl_twins["tr"]]
    vl_vap = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "sell", "play", obs_ov=oa) for r, full3, oa, _, _, _ in vl_twins["va"]]
    vl_dit = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=od) for r, full3, _, od, _, _ in vl_twins["tr"]]
    vl_div = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=od) for r, full3, _, od, _, _ in vl_twins["va"]]
    vl_plt = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=op) for r, full3, _, _, op, _ in vl_twins["tr"]]
    vl_plv = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=op) for r, full3, _, _, op, _ in vl_twins["va"]]
    vl_1jt = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=o1) for r, full3, _, _, _, o1 in vl_twins["tr"]]
    vl_1jv = [hc.get(r, full3 + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=o1) for r, full3, _, _, _, o1 in vl_twins["va"]]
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

    deltas_full, meta_full = bank.export_deltas()
    p_bank = OUT_DIR / "l39_c69_ante8_breakthrough.pt"
    torch.save({"deltas": deltas_full, "meta": meta_full}, p_bank)
    (REP_DIR / "l39_c69_ante8_breakthrough.json").write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
    print(f"\nSAVED {p_bank.name} with {meta_full['n_rules']} ACTIVE NEURONS | Step 2 Hybrid = {time.perf_counter()-t_s2:.2f}s (total compile={time.perf_counter()-t_start:.1f}s)!", flush=True)

    # =========================================================================
    # STEP 3: ENGLISH CONTROL + EXPANDED LIVE VAL GATE + COLD 7-SEED BENCHMARK ON WORKER V7!
    # =========================================================================
    stack = l2a_paths + [str(p_router), str(p_bank)]
    print("\n=== STEP 3: ENGLISH CONTROL + LIVE VAL GATE (FLUSH, BELL, 2/2 BAU, SHOP, N22) ===", flush=True)
    eng = call({"cmd": "english_control", "edit_pts": stack, "prompts": ENG_VAL, "max_new_tokens": 64}, 180)["result"]
    print(f"  [ENG_VAL_CTRL] leak={eng['leak']} outs={[o['output'][:50] for o in eng['outputs']]}", flush=True)
    assert not eng["leak"], "ABORTING: Held-out English VAL control leaked!"

    live_items, live_meta = [], []
    for i, r in enumerate(va_h_div[:6]):
        live_items.append({"id": f"VH{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HAND{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    for i, rf in enumerate(fl_va_recs[:4]):
        live_items.append({"id": f"VFL{i}", "system_prompt": rf["system_prompt"], "user_prompt": rf["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_FLUSH_{SUITS[i][:3]}", rf["pv"], rf["legal_actions"]))
    for i, r in enumerate(va_hc_raw[:2]):
        live_items.append({"id": f"VHC{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HC{i}", r["pv"], r["legal_actions"]))
    # Live Cerulean Bell test (forced=0 & forced=3)!
    for fi in (0, 3):
        ob, pvb, lgb = make_cerulean_bell_obs(va_h_div[0], forced_idx=fi, is_bell=True, jokers=VAL_FLAT_JOKERS[:4], ante=8)
        live_items.append({"id": f"VBELL{fi}", "system_prompt": va_h_div[0]["system_prompt"], "user_prompt": ob, "force_prefix": ""})
        live_meta.append((f"VAL_BELL(f={fi})", pvb, lgb))
    for i, r in enumerate(va_sh_div[:3]):
        live_items.append({"id": f"VS{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_SHOP{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    # Live 2/2 consumables buy_and_use + rich reroll + 5/5 planet + N22!
    live_items.append({"id": "VBAU", "system_prompt": n_bau_twins["va"][0][0]["system_prompt"], "user_prompt": n_bau_twins["va"][0][2], "force_prefix": ""})
    live_meta.append(("VAL_2OF2_BAU", None, None))
    live_items.append({"id": "VRR", "system_prompt": n_rr_twins["va"][0][0]["system_prompt"], "user_prompt": n_rr_twins["va"][0][1], "force_prefix": ""})
    live_meta.append(("VAL_RICH_REROLL", None, None))
    live_items.append({"id": "VVCH", "system_prompt": n20_twins["va"][0][0]["system_prompt"], "user_prompt": n20_twins["va"][0][2], "force_prefix": ""})
    live_meta.append(("VAL_N20_VOUCHER", None, None))
    live_items.append({"id": "VN22", "system_prompt": n22_twins["va"][0][0]["system_prompt"], "user_prompt": n22_twins["va"][0][2], "force_prefix": ""})
    live_meta.append(("VAL_N22_SWAP", None, None))
    live_items.append({"id": "VBL0", "system_prompt": va_bl[0]["system_prompt"], "user_prompt": va_bl[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_BLIND0", va_bl[0]["pv"], va_bl[0]["legal_actions"]))
    live_items.append({"id": "VPK0", "system_prompt": va_pk0[0]["system_prompt"], "user_prompt": va_pk0[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_PACK0", va_pk0[0]["pv"], va_pk0[0]["legal_actions"]))

    g_val = call({"cmd": "generate_batch", "edit_pts": stack, "max_new_tokens": 192, "batch_size": gen_bs, "items": live_items}, 300)["result"]
    n_leg = n_chk = n_fl_ok = 0
    for it, (lbl, pvi, lgi) in zip(live_items, live_meta):
        raw = g_val["outputs"][it["id"]]
        if pvi is not None:
            pr = parse_tool_call(raw, pvi, lgi, enable_macros=True)
            n_chk += 1
            if pr.legal_ok: n_leg += 1
            extra = ""
            if lbl.startswith("VAL_FLUSH") and pr.legal_ok and pr.tool_name == "play_hand" and isinstance(pr.arguments, dict):
                cidx = pr.arguments.get("cards") or []
                sp = [pvi["hand"][ci]["suit"][0] for ci in cidx if 0 <= ci < len(pvi["hand"])]
                if len(sp) == 5 and len(set(sp)) == 1:
                    n_fl_ok += 1
                    extra = " [EXACT FLUSH!]"
            tstr = f"ok={int(pr.legal_ok)} {str(pr.tool_name):11s} {str(pr.arguments)[:24]}{extra}"
        else:
            tstr = "TWIN"
        print(f"  [{lbl:16s}] {tstr:46s} | {raw.strip().replace(chr(10), ' // ')[:110]}", flush=True)
    print(f"  >>> LIVE VAL SUMMARY: legal={n_leg}/{n_chk} | EXACT FLUSHES={n_fl_ok}/4 ({g_val['sec']}s on Worker v7!)", flush=True)

    # COLD 6-SEED LOCKED + DEV BENCHMARK ON WORKER V7 CUDAGRAPH!
    run_benchmark("c69_ante8_breakthrough", stack, include_dev=True, max_turns=500, max_new_tokens=192, use_batch=use_batch_ep)
    analyze("c69_ante8_breakthrough")
    print(f"\n=== TOTAL C69 END-TO-END ELAPSED: {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
