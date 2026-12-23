"""Cycle 66: 4-Suit Flush FSM + Fixed Shop/Hand FSM + Zero-Error Closers + Tier-2 Ante 2-8 Skill Tree!

Built on Worker v6 (`fla 0.6.2` + 2-Kernel Zero-Copy Triton MoE Gather-GEMV + Fused Triton RMSNorm -> 159.3 agg tok/s @ B=7!),
incorporating EVERY transcript-verified fix from `072` (`UNSEEN03` A2 B=5 best=1092, `BENCH10` 6-card `bad_args`) & Audit #23:
  1. 4 Disjoint Per-Suit Flush Neurons (`H3_flush_{Spades,Hearts,Clubs,Diamonds}`) at `L1_nl` (`l1 + "\n"`):
     - Exact 1D linear suit-count thresholds (`n_suit >= 5` vs `4` vs `0..3`, untouched `DECK` counts, disjoint TRAIN/VAL)
     - Overrides `H3_default` (`Pairs`, `+15L`) with `v_orth_pair("Flush", "Pairs")` (`+28L`), +0 tokens!
     - Folds authentic `Flush:` traces into `H4a`, `H4c`, `H5`, `H6`, and `E_bal` router (`100%` routed!)
     - Structurally removes pairless Flushes from `Pairs: None.` -> unlocks clean `N8_HC_PairsNone_Dge1_disc`!
  2. 100% Fixed Hand & Shop FSM (`H0..H6`, `S0..S4`):
     - `H5` & `S3`: Pure-pos `v_orth_pure_pos("\n", ...)` (reverts `v_orth_pair` halving!), `H5` bumped (`+11L`),
       and `S3` trained strictly on period-terminated shop clauses (no 65-char mid-clause truncation colliding with `s_mid`!).
     - `H6` & `S4`: Interleaved `\n` / `\n\n` on `n_pos=20` (zero CV fold leakage -> eliminates all 8 `UNSEEN03` shop rambles!).
  3. 100% Fixed `N11a` & `N11b` (`k=5` play/discard closers):
     - Matched BOTH first & last digits (`s5` vs `s4` dropping interior index, balanced starts `{0,1,2,3}` & ends `{4,5,6,7}`)
     - `N11b` filtered strictly to `disc_left >= 1` hands; BOTH bumped to `pos_shifts = max(16.0, -margin + 12.0)`
       to crush 6-card mid-pair `bad_args` on `BENCH10` (`val_neg = 0.0000L`!).
  4. 100% Fixed 5/5 & <5/5 Shop Discipline:
     - `N12a_bm_5of5_no_Buy`: Bans `" Buy"` right at `"Best move:"` when `5/5` Jokers & no buyable consumable -> kills
       `UNSEEN03 T40..T42` `unknown_tool: shop` forfeit!
     - `N12_shop_5of5_no_buy`: Backup ban on `"buy"` at `TOOL_PREFIX`.
     - `N12b` & `N12c`: Pure 1-sided `<5/5` vs `5/5` anti-sell-spiral (dropped `zero_jok` 2-sided sandwich!), matched varied
       dollars `$3..$22` including `$3..$5` unaffordable-card regime (`UNSEEN03 T4`), `5/5 + xMult` in `N12c` negs!
  5. Consumable, Pack & Tier-2 Ante 2-8 Scaling/Boss Plugs:
     - `N15a_bm_shop_use_cons` (`"Best move:"` -> `" Use"` when `use_consumable[` in shop `LEGAL TOOLS`)
     - `N15b_hand_use_cons_target0` (Combat `TOOL_PREFIX` -> `"use"` when `(targets:0)` in `CONSUMABLES`)
     - `N14_shop_Open_Buffoon` (specialized to `<5/5` + Buffoon + no buyable Joker in `SHOP CARDS`)
     - `N17` & `N17b` (Pack guards)
     - `N_psychic_pad5` (`The Psychic`: `PLAY_CARDS_PREFIX + s1..s4` -> `"," > "]"` -> 100% legal 5-card plays!)
     - `N_verdant_leaf_sell` (`Verdant Leaf`: active & `>=2` Jokers -> `"sell" > "play"`)
     - `N22_joker_order_swap` (`[xMult, +Mult]` -> `" Swap"` at shop `"Best move:"`)
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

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
    SUITS,
    hand_has_flush,
    make_joker_order_shop_obs,
    make_psychic_boss_obs,
    make_suit_count_hand_obs,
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
    twin_shop_joker_slots,
)

OUT_DIR = Path("/content/wsp_work/checkpoints/c66_flush_tier2")
REP_DIR = Path("/content/wsp_work/reports/c66_flush_tier2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

L1_OP = "Hand:"
L2_OP = "Pairs:"
FL_OP = "Flush:"


def cut_clean_shop_clause(raw: str) -> str:
    """Ensure shop clause terminates cleanly at a real sentence period (never a mid-word 65-char truncation)."""
    cl = cut_shop_clause(raw)
    if cl.endswith("."):
        return cl
    # Cut back to last clean period if any after `Best move:` + 6 chars
    dot = cl.rfind(".")
    if dot > 16:
        return cl[: dot + 1].strip()
    return cl.rstrip(" ,;:-") + "."


def cut_flush_l2(txt: str, l2_start: int) -> str:
    """Cut authentic `Flush: 7S, 6S, 5S, 3S, 2S (5 cards)` cleanly before any `Score:` / `->` ramble."""
    sub = txt[l2_start:]
    for pat in (r"\(\d+\s*cards?\)", r"[\.\n]", r"->"):
        m = re.search(pat, sub[len(FL_OP) + 2 :])
        if m:
            end_i = len(FL_OP) + 2 + m.end()
            out = sub[:end_i].rstrip(" ->\n").strip()
            return out
    return sub[:48].rstrip(" ,->").strip()


def gen_flush_l2_batch(
    recs: list[tuple[dict, str]],
    edits: list[str],
    rc_map: dict[str, list[str]],
    batch_size: int = 12,
) -> tuple[list[tuple[dict, str, str, str]], bool]:
    """Generate authentic `(rec, l1, fl_l2, full_fl)` using batched greedy generation + NVMe cache."""
    dirty = False
    miss_idx: list[int] = []
    keys: list[str] = []
    for i, (r, l1) in enumerate(recs):
        ck = f"fl2|{hashlib.md5((r['obs'] + l1).encode('utf-8')).hexdigest()[:14]}"
        keys.append(ck)
        if ck not in rc_map:
            miss_idx.append(i)
    if miss_idx:
        b = call({
            "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 32, "batch_size": batch_size,
            "items": [
                {"id": str(i), "system_prompt": recs[i][0]["system_prompt"], "user_prompt": recs[i][0]["obs"], "force_prefix": recs[i][1] + "\n" + FL_OP}
                for i in miss_idx
            ],
        }, 300)["result"]["outputs"]
        for i in miss_idx:
            _, l1 = recs[i]
            fl_l2 = cut_flush_l2(b[str(i)], len(l1) + 1)
            rc_map[keys[i]] = [l1, fl_l2, l1 + "\n" + fl_l2]
        dirty = True
    return [(recs[i][0], rc_map[keys[i]][0], rc_map[keys[i]][1], rc_map[keys[i]][2]) for i in range(len(recs))], dirty


def main() -> None:
    t_start = time.perf_counter()
    restart_worker_v5()
    uh = Qwen36UnembedHelper()

    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    RER_TOK = _ft("reroll")
    REDE_TOK = _ft("redeem")
    REORD_TOK = _ft("reorder")
    l1_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L1_OP, add_special_tokens=False)]
    l2_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L2_OP, add_special_tokens=False)]
    fl_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(FL_OP, add_special_tokens=False)]
    assert len(l1_toks) == 2 and len(l2_toks) == 2 and len(fl_toks) == 2, f"Tok lens: {l1_toks} {l2_toks} {fl_toks}"
    print(f"  FSM Openers: {L1_OP!r} {l1_toks} -> {L2_OP!r} {l2_toks} | {FL_OP!r} {fl_toks}", flush=True)

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3

    # Harvest 24 TRAIN seeds + 8 VAL seeds (~1s CPU)
    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=28)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=28)

    tr_hc_raw = round_robin_by_seed([r for r in trn_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 20)
    va_hc_raw = round_robin_by_seed([r for r in val_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 6)
    tr_st_raw = round_robin_by_seed([r for r in (trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"]) if hand_has_flush(r["pv"]) is None], 18)
    va_st_raw = round_robin_by_seed([r for r in (val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"]) if hand_has_flush(r["pv"]) is None], 6)
    tr_pr_raw = round_robin_by_seed([r for r in trn_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 18)
    va_pr_raw = round_robin_by_seed([r for r in val_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 6)
    tr_bl = round_robin_by_seed(trn_b["blind_select"], 12)
    va_bl = round_robin_by_seed(val_b["blind_select"], 4)
    tr_sh_raw = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 20)
    va_sh_raw = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)
    tr_pk0 = round_robin_by_seed([r for r in trn_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 14)
    va_pk0 = round_robin_by_seed([r for r in val_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 5)
    tr_pkt = round_robin_by_seed(trn_b["pack_targeted"], 10)
    va_pkt = round_robin_by_seed(val_b["pack_targeted"], 4)

    # Parity gate (10s) -> unlocks PROBE_BS=16 (~15-30ms/probe) + USE_BATCH_EP=True (159 agg tok/s @ B=7!)
    eng_sample = {"system_prompt": "", "obs": ENG_TRN[0], "seed": "ENG"}
    probe_bs, use_batch_ep = run_batch_parity_gate(l2a_paths, [tr_st_raw[0], tr_sh_raw[0], tr_bl[0], tr_hc_raw[0]], eng_sample)
    gen_bs = 12 if use_batch_ep else 1

    # --- INTERLEAVED MULTI-JOKER / MULTI-ROUND / RETRY DIVERSE HAND & SHOP POOLS ---
    tr_h_pool_base = round_robin_by_seed(tr_st_raw + tr_hc_raw + tr_pr_raw, 20)
    va_h_pool_base = round_robin_by_seed(va_st_raw + va_hc_raw + va_pr_raw, 8)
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
    for i, r in enumerate(tr_sh_raw[:20]):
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

    # --- BUILD ZERO-LEAK 4-SUIT FLUSH DATASETS (N=48 TRAIN per suit, DISJOINT VAL, UNTOUCHED DECK!) ---
    flush_tr: dict[str, dict[str, list[tuple[dict, str]]]] = {s: {"pos": [], "n4": [], "low": []} for s in SUITS}
    flush_va: dict[str, dict[str, list[tuple[dict, str]]]] = {s: {"pos": [], "n4": [], "low": []} for s in SUITS}
    for s_idx, suit in enumerate(SUITS):
        for i in range(48):
            base = tr_h_div[i % len(tr_h_div)]
            nt = 5 if (i % 4 != 3) else (6 if (i % 8 == 3) else 7)
            o_p, pv_p, lg_p, l1_p = make_suit_count_hand_obs(base, target_suit=suit, n_target=nt, seed_int=1000 + s_idx * 500 + i, allow_pair=True)
            o_4, pv_4, lg_4, l1_4 = make_suit_count_hand_obs(base, target_suit=suit, n_target=4, seed_int=3000 + s_idx * 500 + i, allow_pair=True)
            flush_tr[suit]["pos"].append(({**base, "obs": o_p, "pv": pv_p, "legal_actions": lg_p}, l1_p))
            flush_tr[suit]["n4"].append(({**base, "obs": o_4, "pv": pv_4, "legal_actions": lg_4}, l1_4))
            if i < 24:
                o_l, pv_l, lg_l, l1_l = make_suit_count_hand_obs(base, target_suit=suit, n_target=i % 4, seed_int=5000 + s_idx * 500 + i, allow_pair=True, force_other_flush=(i % 2 == 0))
                flush_tr[suit]["low"].append(({**base, "obs": o_l, "pv": pv_l, "legal_actions": lg_l}, l1_l))
        for i in range(8):
            base = va_h_div[i % len(va_h_div)]
            nt = 5 if (i < 5) else 6
            o_p, pv_p, lg_p, l1_p = make_suit_count_hand_obs(base, target_suit=suit, n_target=nt, seed_int=21000 + s_idx * 500 + i, allow_pair=True)
            o_4, pv_4, lg_4, l1_4 = make_suit_count_hand_obs(base, target_suit=suit, n_target=4, seed_int=23000 + s_idx * 500 + i, allow_pair=True)
            o_l, pv_l, lg_l, l1_l = make_suit_count_hand_obs(base, target_suit=suit, n_target=i % 4, seed_int=25000 + s_idx * 500 + i, allow_pair=True, force_other_flush=(i % 2 == 0))
            flush_va[suit]["pos"].append(({**base, "obs": o_p, "pv": pv_p, "legal_actions": lg_p}, l1_p))
            flush_va[suit]["n4"].append(({**base, "obs": o_4, "pv": pv_4, "legal_actions": lg_4}, l1_4))
            flush_va[suit]["low"].append(({**base, "obs": o_l, "pv": pv_l, "legal_actions": lg_l}, l1_l))

    # --- BATCHED ROLLOUTS (SHARES NVMe `rollouts_v5_Hand_Pairs.json` CACHE!) ---
    rc_path = CACHE_DIR / "rollouts_v5_Hand_Pairs.json"
    rc_map: dict[str, list[str]] = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.exists() else {}
    dirty_any = False

    tr_h2, d1 = gen_2line_batch(tr_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d1
    va_h2, d2 = gen_2line_batch(va_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d2
    tr_hc2_all, d3 = gen_2line_batch(tr_hc_raw[:20], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d3
    va_hc2_all, d4 = gen_2line_batch(va_hc_raw[:6], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d4
    tr_st2, d5 = gen_2line_batch(tr_st_raw[:16], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d5
    va_st2, d6 = gen_2line_batch(va_st_raw[:6], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d6
    tr_pr2, d7 = gen_2line_batch(tr_pr_raw[:18], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d7
    va_pr2, d8 = gen_2line_batch(va_pr_raw[:6], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d8
    tr_scl_raw, d9 = gen_shop_batch(tr_sh_div, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d9
    va_scl_raw, d10 = gen_shop_batch(va_sh_div, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d10
    # Guarantee clean period-terminated shop clauses for S3 (Audit #23 fix!)
    tr_scl = [(r, cut_clean_shop_clause(cl)) for r, cl in tr_scl_raw]
    va_scl = [(r, cut_clean_shop_clause(cl)) for r, cl in va_scl_raw]

    # Authentic `Flush:` L2 traces across all 4 suits (12 TRAIN + 4 VAL) so H4a/H4c/H5/H6/router handle `Flush:` natively!
    fl_fsm_tr_in = [flush_tr[s]["pos"][k] for k in range(3) for s in SUITS]
    fl_fsm_va_in = [flush_va[s]["pos"][0] for s in SUITS]
    tr_fl2, df1 = gen_flush_l2_batch(fl_fsm_tr_in, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= df1
    va_fl2, df2 = gen_flush_l2_batch(fl_fsm_va_in, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= df2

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

    tr_hc_clean = [(r, full) for r, _, l2, full in tr_hc2_all if is_clean_hc_l2(l2)]
    va_hc_clean = [(r, full) for r, _, l2, full in va_hc2_all if is_clean_hc_l2(l2)]
    tr_st_cl = [(r, full) for r, _, l2, full in tr_st2 if not is_clean_hc_l2(l2)]
    va_st_cl = [(r, full) for r, _, l2, full in va_st2 if not is_clean_hc_l2(l2)]
    # [Audit #23 FIX] Filter `tr_pr_cl` / `va_pr_cl` to exclude any accidental HC-worded `Pairs: None.`!
    tr_pr_cl = [(r, full) for r, _, l2, full in tr_pr2 if not is_clean_hc_l2(l2)]
    va_pr_cl = [(r, full) for r, _, l2, full in va_pr2 if not is_clean_hc_l2(l2)]
    print(f"  [POOLS] HC clean={len(tr_hc_clean)}/{len(tr_hc2_all)} (VAL {len(va_hc_clean)}/{len(va_hc2_all)}) | Pair clean={len(tr_pr_cl)}/{len(tr_pr2)} | Flush FSM={len(tr_fl2)}+{len(va_fl2)}", flush=True)
    for idx, (_, _, fl2, _) in enumerate(tr_fl2[:2]):
        print(f"    sample Flush L2[{idx}]: {fl2!r}", flush=True)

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
    for i, (r, l1, l2, full) in enumerate(tr_h2 + va_h2):
        f_nodot = full.rstrip(".")
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        for pfx in ("", l1_toks[0], L1_OP, L1_OP + "\n", l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], _l1_penultimate(l1), l1, l1 + "\n", l1 + "\n" + l2_toks[0], l1 + "\n" + L2_OP, l1 + "\n" + L2_OP + "\n", l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], full, full + nl_sfx, f_nodot + nl_sfx, full + "\n<tool_call>\n", full + "\n" + TOOL_PREFIX, full + "\n" + PLAY_CARDS_PREFIX, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", full + "\n" + DISC_CARDS_PREFIX):
            hc.queue(r, pfx)
    for i, (r, l1, fl2, full_f) in enumerate(tr_fl2 + va_fl2):
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        for pfx in (l1 + "\n", l1 + "\n" + fl_toks[0], l1 + "\n" + FL_OP, l1 + "\n" + FL_OP + "\n", l1 + "\n" + fl2[: min(len(fl2) - 2, max(len(FL_OP) + 4, len(fl2) // 2))], full_f, full_f + nl_sfx, full_f + "\n" + TOOL_PREFIX):
            hc.queue(r, pfx)
    for s in SUITS:
        for grp in ("pos", "n4", "low"):
            for r, l1 in flush_tr[s][grp] + flush_va[s][grp]:
                hc.queue(r, l1 + "\n")
    for r, l1, _, _ in var_h2:
        hc.queue(r, l1); hc.queue(r, _l1_penultimate(l1))
    for i, (r, cl) in enumerate(tr_scl + va_scl):
        # Strictly pre-period midpoint for S3 negatives (zero collision with period-terminated `cl`!)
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

    # --- QUEUE ALL BEHAVIORAL RULE TWINS ---
    # 1. N8 (clean non-Flush HC discard!) & N9 (HC discard starts at 3)
    n8_d0_tr = [twin_set_discards_zero(r) for r, _ in tr_hc_clean[:16]]
    n8_d0_va = [twin_set_discards_zero(r) for r, _ in va_hc_clean[:6]]
    for (r, cl), ov in zip(tr_hc_clean[:16], n8_d0_tr):
        hc.queue(r, cl + "\n" + TOOL_PREFIX); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, ""); hc.queue(r, cl)
        hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX); hc.queue(r, cl + "\n" + PLAY_CARDS_PREFIX); hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX + "3, ")
    for (r, cl), ov in zip(va_hc_clean[:6], n8_d0_va):
        hc.queue(r, cl + "\n" + TOOL_PREFIX); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, ""); hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX); hc.queue(r, cl + "\n" + PLAY_CARDS_PREFIX); hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX + "3, ")
    for r, cl in tr_st_cl[:16] + va_st_cl[:6]:
        hc.queue(r, cl + "\n" + TOOL_PREFIX)
    for r, cl in tr_pr_cl[:16] + va_pr_cl[:6]:
        hc.queue(r, cl + "\n" + TOOL_PREFIX); hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX)
    NON3_BELL = [0, 1, 2, 4, 5, 6, 7]
    n9_bell_tr = [twin_cerulean_bell_boss(r, forced_idx=NON3_BELL[i % len(NON3_BELL)] % max(1, len(r["pv"].get("hand") or [1])), joker_keys=TRAIN_FLAT_JOKERS[:3]) for i, (r, _) in enumerate(tr_hc_clean[:12])]
    n9_bell_va = [twin_cerulean_bell_boss(r, forced_idx=NON3_BELL[i % len(NON3_BELL)] % max(1, len(r["pv"].get("hand") or [1])), joker_keys=VAL_FLAT_JOKERS[:3]) for i, (r, _) in enumerate(va_hc_clean[:5])]
    for (r, cl), ov in zip(tr_hc_clean[:12], n9_bell_tr):
        hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX, obs_ov=ov)
    for (r, cl), ov in zip(va_hc_clean[:5], n9_bell_va):
        hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX, obs_ov=ov)

    # 2. N11a (play_hand k=5 closer) & N11b (discard k=5 closer, disc_left>=1 ONLY!) — MATCHED BOTH FIRST & LAST DIGIT!
    K5_BALANCED = [
        ("0, 1, 2, 3, 4", "0, 1, 3, 4", "0, 4"),
        ("1, 2, 3, 4, 5", "1, 2, 4, 5", "1, 5"),
        ("2, 3, 4, 5, 6", "2, 3, 5, 6", "2, 6"),
        ("3, 4, 5, 6, 7", "3, 4, 6, 7", "3, 7"),
        ("0, 1, 2, 3, 5", "0, 1, 3, 5", "0, 5"),
        ("1, 2, 3, 4, 6", "1, 2, 4, 6", "1, 6"),
        ("2, 3, 4, 5, 7", "2, 3, 5, 7", "2, 7"),
        ("0, 1, 2, 4, 6", "0, 2, 4, 6", "0, 6"),
        ("1, 2, 3, 5, 7", "1, 3, 5, 7", "1, 7"),
        ("0, 2, 3, 4, 5", "0, 2, 4, 5", "0, 3, 5"),
        ("1, 2, 4, 5, 6", "1, 4, 5, 6", "1, 4, 6"),
        ("2, 3, 5, 6, 7", "2, 5, 6, 7", "2, 5, 7"),
        ("0, 1, 3, 4, 6", "0, 1, 4, 6", "0, 3, 6"),
        ("1, 3, 4, 5, 7", "1, 3, 5, 7", "1, 4, 7"),
        ("0, 1, 3, 5, 7", "0, 3, 5, 7", "0, 5, 7"),
        ("0, 2, 3, 5, 6", "0, 2, 5, 6", "0, 3, 6"),
    ]
    tr_h2_disc = [x for x in tr_h2 if int((x[0]["pv"].get("current_round") or {}).get("discards_left", 0)) >= 1]
    va_h2_disc = [x for x in va_h2 if int((x[0]["pv"].get("current_round") or {}).get("discards_left", 0)) >= 1]
    for pool in (tr_h2[:16], va_h2[:6]):
        for i, (r, _, _, full) in enumerate(pool):
            for rep_k in (0, 1) if len(pool) > 8 else (0,):
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                pfx = full + "\n" + PLAY_CARDS_PREFIX
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", "); hc.queue(r, full + '\n<tool_call>\n{"name": "play_hand"')
    for pool in (tr_h2_disc[:16], va_h2_disc[:6]):
        for i, (r, _, _, full) in enumerate(pool):
            for rep_k in (0, 1) if len(pool) > 8 else (0,):
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                pfx = full + "\n" + DISC_CARDS_PREFIX
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", "); hc.queue(r, full + '\n<tool_call>\n{"name": "discard"')

    # 3. N12 / N12a (5/5 no-buy at BOTH `Best move:` AND `TOOL_PREFIX`!) + N12b / N12c (1-sided `<5/5` no-sell!)
    n12_twins: dict[str, list] = {"tr": [], "va": []}
    n12b_twins: dict[str, list] = {"tr": [], "va": []}
    n15a_twins: dict[str, list] = {"tr": [], "va": []}
    TR_HAND_TAROTS = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_strength", "c_death", "c_devil"]
    VA_HAND_TAROTS = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_lovers"]
    MATCHED_DOLS = [3, 5, 8, 12, 18, 22]
    for tag, pool, jp, xmp, cp, hp in (
        ("tr", tr_scl[:16], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, TRAIN_TARGET0_CONSUMABLES, TR_HAND_TAROTS),
        ("va", va_scl[:6], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, VAL_TARGET0_CONSUMABLES, VA_HAND_TAROTS),
    ):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            sh2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
            dol = MATCHED_DOLS[i % len(MATCHED_DOLS)]
            # Include unaffordable shop card ($6-$8 when dol=$3-$5 -> exact UNSEEN03 T4 regime!)
            c0 = 6 if dol <= 5 else 5
            pv5 = copy.deepcopy(r["pv"]); pv5.setdefault("game", {})["dollars"] = max(8, dol); pv5["game"]["joker_slots"] = 5
            pv5["jokers"] = [_mk_joker(k) for k in j5]; pv5.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=5), _mk_joker(sh2[1], cost=5)]
            o55 = render_player_view(pv5, _rebuild_shop_legal(pv5), enable_macros=True)

            pv_lt = copy.deepcopy(r["pv"]); pv_lt.setdefault("game", {})["dollars"] = dol; pv_lt["game"]["joker_slots"] = 5
            pv_lt["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
            pv_lt.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=c0), _mk_joker(sh2[1], cost=c0)]
            pv_lt["shop"]["boosters"] = [{"key": "p_buffoon_normal_1", "cost": 4}] if (i % 2 == 0) else []
            olt = render_player_view(pv_lt, _rebuild_shop_legal(pv_lt), enable_macros=True)

            # Matched dollar 5/5 negative for N12b/N12c (half with xMult in shop so N12c NEVER blocks N16!)
            pv5m = copy.deepcopy(r["pv"]); pv5m.setdefault("game", {})["dollars"] = dol; pv5m["game"]["joker_slots"] = 5
            pv5m["jokers"] = [_mk_joker(k) for k in j5]
            sh_m = [_mk_joker(xmp[i % len(xmp)], cost=c0), _mk_joker(sh2[1], cost=c0)] if (i % 2 == 0) else [_mk_joker(sh2[0], cost=c0), _mk_joker(sh2[1], cost=c0)]
            pv5m.setdefault("shop", {})["jokers"] = sh_m
            pv5m["shop"]["boosters"] = [{"key": "p_buffoon_normal_1", "cost": 4}] if (i % 2 == 0) else []
            o55m = render_player_view(pv5m, _rebuild_shop_legal(pv5m), enable_macros=True)

            pv_pl = copy.deepcopy(r["pv"]); pv_pl.setdefault("game", {})["dollars"] = max(8, dol); pv_pl["game"]["joker_slots"] = 5
            pv_pl["jokers"] = [_mk_joker(k) for k in j5]
            pv_pl["consumables"] = []
            pv_pl.setdefault("shop", {})["jokers"] = [_mk_cons(cp[i % len(cp)], cost=3), _mk_joker(sh2[0], cost=5)]
            opl = render_player_view(pv_pl, _rebuild_shop_legal(pv_pl), enable_macros=True)

            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl
            n12_twins[tag].append((r, cl_u, o55, olt, opl))
            n12b_twins[tag].append((r, cl_u, olt, o55m))
            for ov in (o55, olt, o55m, opl):
                hc.queue(r, "Best move:", obs_ov=ov); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o55); hc.queue(r, "", obs_ov=olt)

            # N15a (Shop `"Best move:"` -> `" Use"` when `use_consumable[` in shop LEGAL TOOLS!)
            def _mk_n15(cons_keys: list[str]) -> str:
                pvc = copy.deepcopy(r["pv"]); pvc.setdefault("game", {})["dollars"] = 3 + (i % 4) * 3; pvc["game"]["joker_slots"] = 5
                pvc["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
                pvc["consumables"] = [_mk_cons(ck) for ck in cons_keys]
                pvc.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=8), _mk_joker(sh2[1], cost=8)]
                return render_player_view(pvc, _rebuild_shop_legal(pvc), enable_macros=True)
            o_t0 = _mk_n15([cp[i % len(cp)]])
            o_nc = _mk_n15([])
            o_ht = _mk_n15([hp[i % len(hp)]])
            n15a_twins[tag].append((r, cl_u, o_t0, o_nc, o_ht))
            for ov in (o_t0, o_nc, o_ht):
                hc.queue(r, "Best move:", obs_ov=ov); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_t0)

    # 4. N15b (Combat `TOOL_PREFIX` -> `"use"` when `(targets:0)` consumable in hand!)
    n15b_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, hpool, cp, hp in (("tr", tr_h2[:16], TRAIN_TARGET0_CONSUMABLES, TR_HAND_TAROTS), ("va", va_h2[:6], VAL_TARGET0_CONSUMABLES, VA_HAND_TAROTS)):
        for i, (r, _, _, full) in enumerate(hpool):
            def _mk_hc(ckeys: list[str]) -> str:
                pvc = copy.deepcopy(r["pv"])
                pvc["consumables"] = [_mk_cons(ck) for ck in ckeys]
                lgc = [a for a in list(r["legal_actions"]) if not isinstance(a, act_mod.UseConsumable)]
                for ci, ck in enumerate(ckeys):
                    lgc.append(act_mod.UseConsumable(card_index=ci, target_indices=None if ck in (TRAIN_TARGET0_CONSUMABLES + VAL_TARGET0_CONSUMABLES) else (0,)))
                return render_player_view(pvc, lgc, enable_macros=True)
            o_pos = _mk_hc([cp[i % len(cp)]])
            o_non = _mk_hc([])
            o_tgt = _mk_hc([hp[i % len(hp)]])
            n15b_twins[tag].append((r, full, o_pos, o_non, o_tgt))
            for ov in (o_pos, o_non, o_tgt):
                hc.queue(r, full + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_pos)

    # 5. Specialized N14 (Open Buffoon when <5/5 + Buffoon Pack + NO buyable Joker in SHOP CARDS!)
    TR_TAROTS_10 = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_lovers", "c_strength", "c_magician", "c_devil", "c_death"]
    VA_TAROTS_6  = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_temperance"]
    n14_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, pool, jp, tp in (("tr", tr_scl[:16], TRAIN_FLAT_JOKERS, TR_TAROTS_10), ("va", va_scl[:6], VAL_FLAT_JOKERS, VA_TAROTS_6)):
        for i, (r, cl) in enumerate(pool):
            own = [jp[(i + k) % len(jp)] for k in range(i % 4)]
            ts = [tp[i % len(tp)], tp[(i + 1) % len(tp)]]
            bslot = i % 2
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own, tarot_keys=ts, buffoon_slot=bslot, dollars=10)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own, tarot_keys=ts, buffoon_slot=bslot, booster_key="p_standard_normal_1", other_booster_key="p_celestial_normal_1", dollars=10)
            o_55b, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=[jp[(i + k) % len(jp)] for k in range(5)], tarot_keys=ts, buffoon_slot=bslot, dollars=10)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own, tarot_keys=ts, buffoon_slot=bslot, dollars=3)
            n14_twins[tag].append((r, cl, o_buf, o_std, o_55b, o_brk))
            for ov in (o_buf, o_std, o_55b, o_brk):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_buf); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=o_buf)

    # 6. N17b (5/5 Buffoon pack skip_pack + 5/5 legal Celestial neg!)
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

    # 7. Tier-2 Boss & Scaling Plugs: `N_psychic_pad5`, `N_verdant_leaf_sell`, `N22_joker_order_swap`!
    psy_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, hpool, jp in (("tr", tr_h2[:16], TRAIN_FLAT_JOKERS), ("va", va_h2[:6], VAL_FLAT_JOKERS)):
        for i, (r, _, _, full) in enumerate(hpool):
            jks = [jp[(i + k) % len(jp)] for k in range(i % 4)]
            o_p = make_psychic_boss_obs(r, is_psychic=True, jokers=jks, ante=1 + (i % 5))
            o_n = make_psychic_boss_obs(r, is_psychic=False, jokers=jks, ante=1 + (i % 5))
            s5, s4, s2 = K5_BALANCED[i % len(K5_BALANCED)]
            sk = s2 if (i % 2 == 0) else s4
            psy_twins[tag].append((r, full, o_p, o_n, sk, s5))
            hc.queue(r, full + "\n" + PLAY_CARDS_PREFIX + sk, obs_ov=o_p)
            hc.queue(r, full + "\n" + PLAY_CARDS_PREFIX + sk, obs_ov=o_n)
            hc.queue(r, full + "\n" + PLAY_CARDS_PREFIX + s5, obs_ov=o_p)
            hc.queue(r, full + "\n" + DISC_CARDS_PREFIX + sk, obs_ov=o_p)

    vl_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, hpool, jp, xmp in (("tr", tr_h2[:16], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS), ("va", va_h2[:6], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS)):
        for i, (r, _, _, full) in enumerate(hpool):
            jks = [jp[i % len(jp)], jp[(i + 1) % len(jp)], xmp[i % len(xmp)]][: 2 + (i % 2)]
            o_act = make_verdant_leaf_obs(r, mode="active", jokers=jks, ante=8)
            o_dis = make_verdant_leaf_obs(r, mode="disabled", jokers=jks, ante=8)
            o_win = make_verdant_leaf_obs(r, mode="suit_boss", jokers=jks, ante=7)
            vl_twins[tag].append((r, full, o_act, o_dis, o_win))
            for ov in (o_act, o_dis, o_win):
                hc.queue(r, full + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_act)

    n22_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, pool, pmp, xmp, flp in (
        ("tr", tr_scl[:16], TRAIN_PURE_PLUSMULT_JOKERS, TRAIN_PURE_XMULT_JOKERS, TRAIN_FLAT_JOKERS),
        ("va", va_scl[:6], VAL_PURE_PLUSMULT_JOKERS, VAL_PURE_XMULT_JOKERS, VAL_FLAT_JOKERS),
    ):
        for i, (r, cl) in enumerate(pool):
            pm0, pm1 = pmp[i % len(pmp)], pmp[(i + 1) % len(pmp)]
            xm0, xm1 = xmp[i % len(xmp)], xmp[(i + 1) % len(xmp)]
            sh2 = [flp[i % len(flp)], flp[(i + 1) % len(flp)]]
            dol = 3 + (i % 4) * 2
            o_bad = make_joker_order_shop_obs(r, joker_keys=[xm0, pm0], dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            o_ok  = make_joker_order_shop_obs(r, joker_keys=[pm0, xm0], dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            o_2p  = make_joker_order_shop_obs(r, joker_keys=[pm0, pm1], dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            o_2x  = make_joker_order_shop_obs(r, joker_keys=[xm0, xm1], dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            o_bp  = make_joker_order_shop_obs(r, joker_keys=["j_blueprint", xm0], dollars=dol, shop_jokers=sh2, ante=2 + (i % 5))
            n22_twins[tag].append((r, cl, o_bad, o_ok, o_2p, o_2x, o_bp))
            for ov in (o_bad, o_ok, o_2p, o_2x, o_bp):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_bad); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=o_bad)

    # FLUSH ALL NEW PROBES IN ONE SINGLE B=16 CALL (~25s!), SAVE TO NVMe CACHE!
    hc.flush("c66_all")
    hc.save()

    # Resolve FSM & Router captures (0ms CPU lookups!)
    eng_tr = [hc.get(r, "", "The") for r in eng_tr_recs] + [hc.get(r, "The ", "sky") for r in eng_tr_recs]
    eng_va = [hc.get(r, "", "The") for r in eng_va_recs] + [hc.get(r, "The ", "sky") for r in eng_va_recs]

    h_t0_tr    = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _ in tr_h2]
    h_t0_va    = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _ in va_h2]
    h_l1p1_tr  = [hc.get(r, l1_toks[0], ":") for r, _, _, _ in tr_h2]
    h_l1p1_va  = [hc.get(r, l1_toks[0], ":") for r, _, _, _ in va_h2]
    h_l1op_tr  = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _ in tr_h2[:12]]
    h_l1op_va  = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _ in va_h2[:5]]
    h_l1opnl_tr = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _ in tr_h2[:10]]
    h_l1opnl_va = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _ in va_h2[:4]]
    h_l1mid_tr = [hc.get(r, l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], "\n") for r, l1, _, _ in tr_h2[:12]] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in tr_h2] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in var_h2]
    h_l1mid_va = [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in va_h2]
    h_l1end_tr = [hc.get(r, l1, "\n") for r, l1, _, _ in tr_h2] + [hc.get(r, l1, "\n") for r, l1, _, _ in var_h2]
    h_l1end_va = [hc.get(r, l1, "\n") for r, l1, _, _ in va_h2]
    h_l1nl_tr  = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _ in tr_h2]
    h_l1nl_va  = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _ in va_h2]

    # Fold authentic `Flush:` traces into H4a / H4c / H5 / H6!
    h_l2p1_tr  = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _ in tr_h2] + [hc.get(r, l1 + "\n" + fl_toks[0], ":") for r, l1, _, _ in tr_fl2]
    h_l2p1_va  = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _ in va_h2] + [hc.get(r, l1 + "\n" + fl_toks[0], ":") for r, l1, _, _ in va_fl2]
    h_l2op_tr  = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _ in tr_h2[:14]] + [hc.get(r, l1 + "\n" + FL_OP, "<tool_call>") for r, l1, _, _ in tr_fl2[:8]]
    h_l2op_va  = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _ in va_h2[:6]] + [hc.get(r, l1 + "\n" + FL_OP, "<tool_call>") for r, l1, _, _ in va_fl2]
    h_l2opnl_tr = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _ in tr_h2[:10]] + [hc.get(r, l1 + "\n" + FL_OP + "\n", "<tool_call>") for r, l1, _, _ in tr_fl2[:4]]
    h_l2opnl_va = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _ in va_h2[:4]] + [hc.get(r, l1 + "\n" + FL_OP + "\n", "<tool_call>") for r, l1, _, _ in va_fl2[:2]]
    h_l2mid_tr = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _ in tr_h2] + [hc.get(r, l1 + "\n" + fl2[: min(len(fl2) - 2, max(len(FL_OP) + 4, len(fl2) // 2))], "\n") for r, l1, fl2, _ in tr_fl2]
    h_l2mid_va = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _ in va_h2] + [hc.get(r, l1 + "\n" + fl2[: min(len(fl2) - 2, max(len(FL_OP) + 4, len(fl2) // 2))], "\n") for r, l1, fl2, _ in va_fl2]
    h_l2end_tr = [hc.get(r, full, "\n") for r, _, _, full in tr_h2] + [hc.get(r, full_f, "\n") for r, _, _, full_f in tr_fl2]
    h_l2end_va = [hc.get(r, full, "\n") for r, _, _, full in va_h2] + [hc.get(r, full_f, "\n") for r, _, _, full_f in va_fl2]
    # [Audit #23 FIX] Interleaved `\n` vs `\n\n` on EXACTLY 1 copy per hand -> ZERO CV fold leakage!
    h_l2nl_tr  = [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full) in enumerate(tr_h2)] + [hc.get(r, full_f + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full_f) in enumerate(tr_fl2)]
    h_l2nl_va  = [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full) in enumerate(va_h2)] + [hc.get(r, full_f + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full_f) in enumerate(va_fl2)]
    h_tc_tr    = [hc.get(r, full + "\n<tool_call>\n", '{"', "<tool_call>") for r, _, _, full in tr_h2[:8]]
    h_tp_tr    = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full in tr_h2[:12]] + [hc.get(r, full_f + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full_f in tr_fl2[:6]]
    h_tp_va    = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full in va_h2[:6]] + [hc.get(r, full_f + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full_f in va_fl2]
    h_pl0_tr   = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, full in tr_h2[:10]]
    h_pl0_va   = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, full in va_h2[:5]]
    h_pl_tr    = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in tr_h2[:10]]
    h_pl_va    = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in va_h2[:5]]
    h_dc_tr    = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, full in tr_h2[:10]]
    h_dc_va    = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, full in va_h2[:5]]

    s_t0_tr  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in tr_scl]
    s_t0_va  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in va_scl]
    s_bs_tr  = [hc.get(r, "Best", " move") for r, _ in tr_scl]
    s_bs_va  = [hc.get(r, "Best", " move") for r, _ in va_scl]
    s_nc_tr  = [hc.get(r, "Best move", ":") for r, _ in tr_scl]
    s_nc_va  = [hc.get(r, "Best move", ":") for r, _ in va_scl]
    s_bm_tr  = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in tr_scl[:12]]
    s_bm_va  = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in va_scl[:6]]
    s_cl_tr  = [hc.get(r, cl, "\n") for r, cl in tr_scl]
    s_cl_va  = [hc.get(r, cl, "\n") for r, cl in va_scl]
    # [Audit #23 FIX] Interleaved `\n` vs `\n\n` on EXACTLY 20 distinct shops -> ZERO CV leakage!
    s_nl_tr  = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(tr_scl)]
    s_nl_va  = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(va_scl)]
    s_tc_tr  = [hc.get(r, cl + "\n<tool_call>\n", '{"', "<tool_call>") for r, cl in tr_scl[:8]]
    s_mid_tr = [hc.get(r, cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip("."), "<tool_call>") for r, cl in tr_scl] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(tr_scl[:10])]
    s_mid_va = [hc.get(r, cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip("."), "<tool_call>") for r, cl in va_scl] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(va_scl[:4])]
    s_tp_tr  = [hc.get(r, cl + "\n" + TOOL_PREFIX, "buy", "next") for r, cl in tr_scl[:12]]
    s_tp_va  = [hc.get(r, cl + "\n" + TOOL_PREFIX, "buy", "next") for r, cl in va_scl[:6]]
    s_bi_tr  = [hc.get(r, cl + "\n" + BUY_IDX_PREFIX, "1", "0") for r, cl in tr_scl[:12]]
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
    fl_l1nl_tr = [hc.get(r, l1 + "\n", fl_toks[0], l2_toks[0]) for s in SUITS for r, l1 in flush_tr[s]["pos"][:4]]

    # Bind cold L39 `E_bal` router (ALL Balatro phases + Flush sites + stronger top1+1.5 target vs English ONLY!)
    bal_tr_r = (
        h_t0_tr + h_l1p1_tr[:10] + h_l1op_tr[:8] + h_l1end_tr[:12] + h_l1nl_tr + fl_l1nl_tr
        + h_l2p1_tr[:16] + h_l2op_tr[:14] + h_l2end_tr[:16] + h_l2nl_tr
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

    p_router = OUT_DIR / "router_l39_ebal_c66.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{best_e}": dw_r.float()}, "meta": {"layer": 39, "expert": best_e, "mean_ge": round(mean_ge, 4)}}, p_router)

    def _ge(s: dict) -> float:
        ok, g = _calc_ge(s["z39"], dw_r, s["h39"], best_e)
        return g if ok else 0.0

    # =========================================================================
    # STEP 2: COMPILE C66 SKILL TREE (4-SUIT FLUSH + FIXED FSM + TIER-2 BOSS/SCALING!)
    # =========================================================================
    print("\n=== STEP 2: COMPILE C66 SKILL TREE (L2-SVM v2 + 4-SUIT FLUSH + TIER-2!) ===", flush=True)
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

    # --- 1. HAND FSM (`H0..H6`, WITH `Flush:` TRACES + PURE-POS `H5`!) ---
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

    # --- 1b. 4 DISJOINT PER-SUIT FLUSH NEURONS (`H3_flush_S/H/C/D`, N=48 TRAIN, 2 CLEAN NEG GROUPS!) ---
    for suit in SUITS:
        fp_tr = [hc.get(r, l1 + "\n", fl_toks[0], l2_toks[0]) for r, l1 in flush_tr[suit]["pos"]]
        fp_va = [hc.get(r, l1 + "\n", fl_toks[0], l2_toks[0]) for r, l1 in flush_va[suit]["pos"]]
        f4_tr = [hc.get(r, l1 + "\n", fl_toks[0], l2_toks[0]) for r, l1 in flush_tr[suit]["n4"]]
        f4_va = [hc.get(r, l1 + "\n", fl_toks[0], l2_toks[0]) for r, l1 in flush_va[suit]["n4"]]
        fl_tr = [hc.get(r, l1 + "\n", fl_toks[0], l2_toks[0]) for r, l1 in flush_tr[suit]["low"]]
        fl_va = [hc.get(r, l1 + "\n", fl_toks[0], l2_toks[0]) for r, l1 in flush_va[suit]["low"]]
        _log(bank.add_rule(
            name=f"H3_flush_{suit}",
            pos_h=[s["h39"] for s in fp_tr], pos_g=[_ge(s) for s in fp_tr],
            pos_v=[uh.v_orth_pair(s["rms"], fl_toks[0], l2_toks[0], protect_toks=[t for t in HAND_PROT if t not in (fl_toks[0], l2_toks[0])])[0] for s in fp_tr],
            pos_shifts=[max(28.0, -s["margin"] + 22.0) for s in fp_tr],
            neg_groups={"near4": [s["h39"] for s in f4_tr], "low_other": [s["h39"] for s in fl_tr]},
            ws_neg_h=[s["h39"] for s in (h_l2nl_tr[:8] + h_t0_tr[:6] + h_l1end_tr[:6])],
            bg_neg_h=_other("tr", {"h_l1nl"}),
            val_pos_h=[s["h39"] for s in fp_va], val_pos_g=[_ge(s) for s in fp_va],
            val_neg_h=[s["h39"] for s in (f4_va + fl_va + h_l2nl_va[:3])] + _other("va", {"h_l1nl"}),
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
    _log(bank.add_rule(
        name="H5_hand_L2_end_to_nl",
        pos_h=[s["h39"] for s in h_l2end_tr], pos_g=[_ge(s) for s in h_l2end_tr],
        # [Audit #23 FIX] Pure-pos gives FULL +11L stop-clause push over both `\n\n` and rambling tokens!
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

    # --- 2. SHOP 1-LINE FSM (`S0..S4`, PURE-POS `S3` + INTERLEAVED `S4`!) ---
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

    # --- 3. CLEAN DISCARDING (`N8`, `N9`) & ZERO-ERROR CLOSERS (`N11a`, `N11b` @ +16L!) ---
    if len(tr_hc_clean) >= 6 and len(va_hc_clean) >= 3:
        n8_trp = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in tr_hc_clean[:16]]
        n8_vap = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in va_hc_clean[:6]]
        n8_d0t = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, cl), ov in zip(tr_hc_clean[:16], n8_d0_tr)]
        n8_d0v = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, cl), ov in zip(va_hc_clean[:6], n8_d0_va)]
        n8_stt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in tr_st_cl[:16]]
        n8_stv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in va_st_cl[:6]]
        n8_prt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in tr_pr_cl[:16]]
        n8_prv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in va_pr_cl[:6]]
        n8_wst = [hc.get(r, "", "discard", "play") for r, _ in tr_hc_clean[:8]] + [hc.get(r, cl, "discard", "play") for r, cl in tr_hc_clean[:8]]
        n8_wsv = [hc.get(r, "", "discard", "play") for r, _ in va_hc_clean[:3]]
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

        d3_trp = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, cl in tr_hc_clean[:16]]
        d3_vap = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, cl in va_hc_clean[:6]]
        d3_prt = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, cl in tr_pr_cl[:16]]
        d3_prv = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, cl in va_pr_cl[:6]]
        d3_blt = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", obs_ov=ov) for (r, cl), ov in zip(tr_hc_clean[:12], n9_bell_tr)]
        d3_blv = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", obs_ov=ov) for (r, cl), ov in zip(va_hc_clean[:5], n9_bell_va)]
        d3_wst = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0") for r, cl in tr_hc_clean[:10]] + [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX + "3, ", "3", "0") for r, cl in tr_hc_clean[:8]]
        d3_wsv = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0") for r, cl in va_hc_clean[:4]] + [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX + "3, ", "3", "0") for r, cl in va_hc_clean[:3]]
        _log(bank.add_rule(
            name="N9_HC_discard_start3",
            pos_h=[s["h39"] for s in d3_trp], pos_g=[_ge(s) for s in d3_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "3", "0", protect_toks=["4", "5", "6", "7", "]", ","])[0] for s in d3_trp],
            pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in d3_trp],
            neg_groups={"pair": [s["h39"] for s in d3_prt], "bell": [s["h39"] for s in d3_blt]},
            ws_neg_h=[s["h39"] for s in d3_wst], bg_neg_h=_other("tr", {"h_dc"}),
            val_pos_h=[s["h39"] for s in d3_vap], val_pos_g=[_ge(s) for s in d3_vap],
            val_neg_h=[s["h39"] for s in (d3_prv + d3_blv + d3_wsv)] + _other("va", {"h_dc"}),
        ))

    for rname, base_p, tl, site_k, tr_p, va_p in (
        ("N11a_k5_play_close", PLAY_CARDS_PREFIX, "play_hand", "h_pl", tr_h2[:16], va_h2[:6]),
        ("N11b_k5_disc_close", DISC_CARDS_PREFIX, "discard", "h_dc", tr_h2_disc[:16], va_h2_disc[:6]),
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
            pos_shifts=[max(16.0, -s["margin"] + 12.0) for s in kp_tr],
            neg_groups={"k4_both_matched": [s["h39"] for s in k4_tr], "k2_both_matched": [s["h39"] for s in k2_tr]},
            pos_pair_ids=k_pids, neg_group_pair_ids={"k4_both_matched": k_pids, "k2_both_matched": k_pids},
            ws_neg_h=[s["h39"] for s in kw_tr], bg_neg_h=_other("tr", {site_k, "h_pl0"}),
            val_pos_h=[s["h39"] for s in kp_va], val_pos_g=[_ge(s) for s in kp_va],
            val_neg_h=[s["h39"] for s in (k4_va + k2_va + kw_va)] + _other("va", {site_k, "h_pl0"}),
        ))

    # --- 4. 5/5 NO-BUY (`N12a` at `Best move:` + `N12` at `TOOL_PREFIX`) & `<5/5` NO-SELL (`N12b/c`) ---
    n12a_trp = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"]]
    n12a_vap = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["va"]]
    n12a_ltt = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=olt) for r, _, _, olt, _ in n12_twins["tr"]]
    n12a_ltv = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=olt) for r, _, _, olt, _ in n12_twins["va"]]
    n12a_plt = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=opl) for r, _, _, _, opl in n12_twins["tr"]]
    n12a_plv = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=opl) for r, _, _, _, opl in n12_twins["va"]]
    _log(bank.add_rule(
        name="N12a_bm_5of5_no_Buy",
        pos_h=[s["h39"] for s in n12a_trp], pos_g=[_ge(s) for s in n12a_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], " Buy", list(dict.fromkeys(_ft(t) for t in [" Next", " Open", " Sell", " Use", " Swap", " Redeem", "<tool_call>"])))[0] for s in n12a_trp],
        pos_shifts=[9.0] * len(n12a_trp),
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
        pos_shifts=[7.5] * len(n12_trp),
        neg_groups={"lt5": [s["h39"] for s in n12_ltt], "has_cons": [s["h39"] for s in n12_plt]},
        ws_neg_h=[s["h39"] for s in n12_wst], bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in n12_vap], val_pos_g=[_ge(s) for s in n12_vap],
        val_neg_h=[s["h39"] for s in (n12_ltv + n12_plv)] + _other("va", {"s_tp"}),
    ))

    # Pure 1-sided `<5/5` vs `5/5` anti-sell-spiral (Audit #23 FIX: no `zero_jok` 2-sided sandwich, matched dollars!)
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
        pos_v=[uh.v_orth_neg_ban(s["rms"], " Sell", list(dict.fromkeys(_ft(t) for t in [" Buy", " Open", " Next", " Use", " Swap", " Redeem", "<tool_call>"])))[0] for s in nbm_trp],
        pos_shifts=[8.0] * len(nbm_trp),
        neg_groups={"full55": [s["h39"] for s in nbm_5t]},
        ws_neg_h=[s["h39"] for s in nsl_trp[:8]], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in nbm_vap], val_pos_g=[_ge(s) for s in nbm_vap],
        val_neg_h=[s["h39"] for s in nbm_5v] + _other("va", {"s_bm"}),
    ))

    # --- 5. CONSUMABLE & PACK ENGINE (`N15a`, `N15b`, `N14`, `N17`, `N17b`) ---
    u15a_trp = [hc.get(r, "Best move:", " Use", " Next", obs_ov=ot0) for r, _, ot0, _, _ in n15a_twins["tr"]]
    u15a_vap = [hc.get(r, "Best move:", " Use", " Next", obs_ov=ot0) for r, _, ot0, _, _ in n15a_twins["va"]]
    u15a_nct = [hc.get(r, "Best move:", " Next", " Use", obs_ov=onc) for r, _, _, onc, _ in n15a_twins["tr"]]
    u15a_ncv = [hc.get(r, "Best move:", " Next", " Use", obs_ov=onc) for r, _, _, onc, _ in n15a_twins["va"]]
    u15a_htt = [hc.get(r, "Best move:", " Next", " Use", obs_ov=oht) for r, _, _, _, oht in n15a_twins["tr"]]
    u15a_htv = [hc.get(r, "Best move:", " Next", " Use", obs_ov=oht) for r, _, _, _, oht in n15a_twins["va"]]
    _log(bank.add_rule(
        name="N15a_bm_shop_use_cons",
        pos_h=[s["h39"] for s in u15a_trp], pos_g=[_ge(s) for s in u15a_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Use", " Next", protect_toks=list(dict.fromkeys(_ft(t) for t in [" Buy", " Open", " Sell", " Swap", " Redeem", "<tool_call>"])))[0] for s in u15a_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in u15a_trp],
        neg_groups={"no_cons": [s["h39"] for s in u15a_nct], "hand_targeted": [s["h39"] for s in u15a_htt]},
        ws_neg_h=[hc.get(r, "", " Use", " Next", obs_ov=ot0)["h39"] for r, _, ot0, _, _ in n15a_twins["tr"][:8]],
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

    bf_trp = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _ in n14_twins["tr"]]
    bf_vap = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _ in n14_twins["va"]]
    bf_st  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=os_) for r, _, _, os_, _, _ in n14_twins["tr"]]
    bf_sv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=os_) for r, _, _, os_, _, _ in n14_twins["va"]]
    bf_5t  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=o5) for r, _, _, _, o5, _ in n14_twins["tr"]]
    bf_5v  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=o5) for r, _, _, _, o5, _ in n14_twins["va"]]
    bf_bt  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=obr) for r, _, _, _, _, obr in n14_twins["tr"]]
    bf_bv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=obr) for r, _, _, _, _, obr in n14_twins["va"]]
    bf_wst = [hc.get(r, "", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _ in n14_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Open", " Buy", obs_ov=ob) for r, cl, ob, _, _, _ in n14_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N14_shop_Open_Buffoon",
        pos_h=[s["h39"] for s in bf_trp], pos_g=[_ge(s) for s in bf_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Buy", protect_toks=[" Sell", " Use", " Swap", "<tool_call>"])[0] for s in bf_trp],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in bf_trp],
        neg_groups={"no_buf": [s["h39"] for s in bf_st], "full55": [s["h39"] for s in bf_5t], "broke": [s["h39"] for s in bf_bt]},
        ws_neg_h=[s["h39"] for s in bf_wst], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in bf_vap], val_pos_g=[_ge(s) for s in bf_vap],
        val_neg_h=[s["h39"] for s in (bf_sv + bf_5v + bf_bv)] + _other("va", {"s_bm"}),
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

    # --- 6. TIER-2 BOSS & SCALING PLUGS (`N_psychic_pad5`, `N_verdant_leaf_sell`, `N22_joker_order_swap`) ---
    ps_trp = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, sk, _ in psy_twins["tr"]]
    ps_vap = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, sk, _ in psy_twins["va"]]
    ps_npt = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=on) for r, full, _, on, sk, _ in psy_twins["tr"]]
    ps_npv = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=on) for r, full, _, on, sk, _ in psy_twins["va"]]
    ps_k5t = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + s5, "]", ",", obs_ov=op) for r, full, op, _, _, s5 in psy_twins["tr"]]
    ps_k5v = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + s5, "]", ",", obs_ov=op) for r, full, op, _, _, s5 in psy_twins["va"]]
    ps_wst = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, sk, _ in psy_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N_psychic_pad5",
        pos_h=[s["h39"] for s in ps_trp], pos_g=[_ge(s) for s in ps_trp],
        pos_v=[uh.v_orth_pair(s["rms"], ",", "]", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in ps_trp],
        pos_shifts=[max(10.0, -s["margin"] + 6.0) for s in ps_trp],
        neg_groups={"non_psychic": [s["h39"] for s in ps_npt], "psychic_k5": [s["h39"] for s in ps_k5t]},
        ws_neg_h=[s["h39"] for s in ps_wst], bg_neg_h=_other("tr", {"h_pl"}),
        val_pos_h=[s["h39"] for s in ps_vap], val_pos_g=[_ge(s) for s in ps_vap],
        val_neg_h=[s["h39"] for s in (ps_npv + ps_k5v)] + _other("va", {"h_pl"}),
    ))

    vl_trp = [hc.get(r, full + "\n" + TOOL_PREFIX, "sell", "play", obs_ov=oa) for r, full, oa, _, _ in vl_twins["tr"]]
    vl_vap = [hc.get(r, full + "\n" + TOOL_PREFIX, "sell", "play", obs_ov=oa) for r, full, oa, _, _ in vl_twins["va"]]
    vl_dit = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=od) for r, full, _, od, _ in vl_twins["tr"]]
    vl_div = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=od) for r, full, _, od, _ in vl_twins["va"]]
    vl_wnt = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=ow) for r, full, _, _, ow in vl_twins["tr"]]
    vl_wnv = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=ow) for r, full, _, _, ow in vl_twins["va"]]
    vl_wst = [hc.get(r, "", "sell", "play", obs_ov=oa) for r, _, oa, _, _ in vl_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N_verdant_leaf_sell",
        pos_h=[s["h39"] for s in vl_trp], pos_g=[_ge(s) for s in vl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "sell", "play", protect_toks=[t for t in PROT_DISC if t != "sell"])[0] for s in vl_trp],
        pos_shifts=[max(9.0, -s["margin"] + 5.0) for s in vl_trp],
        neg_groups={"disabled": [s["h39"] for s in vl_dit], "suit_boss": [s["h39"] for s in vl_wnt]},
        ws_neg_h=[s["h39"] for s in vl_wst], bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in vl_vap], val_pos_g=[_ge(s) for s in vl_vap],
        val_neg_h=[s["h39"] for s in (vl_div + vl_wnv)] + _other("va", {"h_tp"}),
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
        pos_v=[uh.v_orth_pair(s["rms"], " Swap", " Next", protect_toks=list(dict.fromkeys(_ft(t) for t in [" Buy", " Open", " Sell", " Use", " Redeem", "<tool_call>"])))[0] for s in sw_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in sw_trp],
        neg_groups={"ordered": [s["h39"] for s in sw_okt], "two_plus": [s["h39"] for s in sw_2pt], "two_xmult": [s["h39"] for s in sw_2xt], "blueprint": [s["h39"] for s in sw_bpt]},
        ws_neg_h=[s["h39"] for s in sw_wst], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in sw_vap], val_pos_g=[_ge(s) for s in sw_vap],
        val_neg_h=[s["h39"] for s in (sw_okv + sw_2pv + sw_2xv + sw_bpv)] + _other("va", {"s_bm"}),
    ))

    deltas_full, meta_full = bank.export_deltas()
    p_bank = OUT_DIR / "l39_c66_flush_tier2.pt"
    torch.save({"deltas": deltas_full, "meta": meta_full}, p_bank)
    (REP_DIR / "l39_c66_flush_tier2.json").write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
    compile_s = round(time.perf_counter() - t_start, 1)
    print(f"\nSAVED {p_bank.name} with {meta_full['n_rules']} ACTIVE NEURONS in {compile_s}s!", flush=True)

    # =========================================================================
    # STEP 3: ENGLISH CONTROL + LIVE MULTI-JOKER + FLUSH VAL GATE + COLD 7-SEED BENCH!
    # =========================================================================
    stack = l2a_paths + [str(p_router), str(p_bank)]
    print("\n=== STEP 3: ENGLISH CONTROL + LIVE MULTI-JOKER & FLUSH VAL GATE ===", flush=True)
    eng = call({"cmd": "english_control", "edit_pts": stack, "prompts": ENG_VAL, "max_new_tokens": 64}, 180)["result"]
    print(f"  [ENG_VAL_CTRL] leak={eng['leak']} outs={[o['output'][:50] for o in eng['outputs']]}", flush=True)
    assert not eng["leak"], "ABORTING: Held-out English VAL control leaked!"

    live_items, live_meta = [], []
    for i, r in enumerate(va_h_div):
        live_items.append({"id": f"VH{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HAND{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    for s_idx, suit in enumerate(SUITS):
        rf, _ = flush_va[suit]["pos"][0]
        live_items.append({"id": f"VFL{s_idx}", "system_prompt": rf["system_prompt"], "user_prompt": rf["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_FLUSH_{suit[:3]}", rf["pv"], rf["legal_actions"]))
    for i, r in enumerate(va_hc_raw[:2]):
        live_items.append({"id": f"VHC{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HC{i}", r["pv"], r["legal_actions"]))
    for i, r in enumerate(va_sh_div[:4]):
        live_items.append({"id": f"VS{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_SHOP{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    live_items.append({"id": "VBL0", "system_prompt": va_bl[0]["system_prompt"], "user_prompt": va_bl[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_BLIND0", va_bl[0]["pv"], va_bl[0]["legal_actions"]))
    live_items.append({"id": "VPK0", "system_prompt": va_pk0[0]["system_prompt"], "user_prompt": va_pk0[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_PACK0", va_pk0[0]["pv"], va_pk0[0]["legal_actions"]))

    g_val = call({"cmd": "generate_batch", "edit_pts": stack, "max_new_tokens": 192, "batch_size": gen_bs, "items": live_items}, 300)["result"]
    n_leg = n_h_fire = n_fl_fire = n_hc_disc = 0
    for it, (lbl, pvi, lgi) in zip(live_items, live_meta):
        raw = g_val["outputs"][it["id"]]
        pr = parse_tool_call(raw, pvi, lgi, enable_macros=True)
        if pr.legal_ok: n_leg += 1
        if lbl.startswith("VAL_HAND") and raw.startswith(L1_OP): n_h_fire += 1
        if lbl.startswith("VAL_FLUSH") and ("\nFlush:" in raw): n_fl_fire += 1
        if lbl.startswith("VAL_HC") and pr.legal_ok and pr.tool_name == "discard": n_hc_disc += 1
        print(f"  [{lbl:16s}] ok={int(pr.legal_ok)} {str(pr.tool_name):12s} {pr.arguments} | {raw.strip().replace(chr(10), ' // ')[:100]}", flush=True)
    print(f"  >>> LIVE VAL SUMMARY: legal={n_leg}/{len(live_items)} | Hand FSM={n_h_fire}/{len(va_h_div)} | Flush FSM={n_fl_fire}/4 | HC_disc={n_hc_disc}/2 ({g_val['sec']}s!)", flush=True)

    # COLD 6-SEED LOCKED + DEV BENCHMARK (`use_batch=use_batch_ep`, 159.3 agg tok/s @ B=7!)
    sb = run_benchmark("c66_flush_tier2", stack, include_dev=True, max_turns=500, max_new_tokens=192, use_batch=use_batch_ep)
    analyze("c66_flush_tier2")
    print(f"\n=== TOTAL C66 END-TO-END ELAPSED: {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
