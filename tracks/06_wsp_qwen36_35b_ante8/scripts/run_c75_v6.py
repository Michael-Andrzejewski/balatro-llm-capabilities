"""Cycle 75 (093): General-Principle `<think>`-Mode Ante 8 WSP — Zero-Readout-Hijack Token-0 Strategic Anchors + Anti-Rambling + Legality!

Strict 100% 0-SGD Weight-Space Programming (`do_sample=False`, zero `LogitsProcessor`, `ENG_LEAK=False` in direct & thinking modes):
  - Plan A (Anti-Rambling & Real-Trace Legality in cold `E107`):
      * `T1_commit_close`: post-decision `</think>` commit after concrete action/index commit.
      * `T2_loop_break`: suppresses 2nd+ Wait/recheck OR repeated card re-scan loops.
      * `G0_post_think_toolcall`: forces `<tool_call>` right after `</think>\\n` (kills post-think prose!).
      * `G1a/b`, `G2`, `G3`, `G4a..d`: hard legality guardrails trained on REAL `<think>` rollouts.
  - Plan B (Zero-Readout-Hijack `<think>` Token-0 Strategic Anchors in cold `E107`):
      * `S1_weak_hand_discard`: tok-0 `"Discard"` on weak HC/1-Pair with `D>=1` (neg: Strong hands, `D=0`).
      * `S2a_econ_interest_hold`: tok-0 `"Interest"` on `$10..$27` dud shop with `>=2` jokers (neg: `$>=30`, xMult in shop).
      * `S2b_5of5_sell_flat_for_xmult`: tok-0 `"Sell"` on `5/5` shop with flat owned + affordable xMult (neg: all-xMult, flat-only shop).
      * `S2c_joker_order_fix`: tok-0 `"Reorder"` on `[xMult, +Mult]` inversion (neg: `[+Mult, xMult]`).
      * `S3_boss_rule_alert`: tok-0 `"Boss"` on Psychic / Verdant Leaf / Needle Boss Blind (neg: Small/Big Blind).
  - Optional 15s `P1` Goodfire `L31_E208_N47` (`poker_combinations_eval`, 0.0% Eng, native BF16) gain probe.
  - Live VAL A/B gate (`A_only` vs `A+B`) -> Cold 6-Seed Locked + DEV `<think>` Benchmark!
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.analyze_locked_failures import analyze
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.flush_twins import (
    CHIPS_ECON_PAD_TRAIN,
    CHIPS_ECON_PAD_VAL,
    VAL_XMULT_CLEAN,
    hand_has_flush,
    make_joker_order_shop_obs,
    make_needle_boss_obs,
    make_psychic_boss_obs,
    make_rich_reroll_shop_obs,
    make_verdant_leaf_obs,
)
from src.human_balatro_env import render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import (
    CACHE_DIR,
    DISC_CARDS_PREFIX,
    ENG_TRN,
    ENG_VAL,
    PLAY_CARDS_PREFIX,
    TOOL_PREFIX,
    _calc_ge,
    make_midgame_hand_obs,
    restart_worker_v5,
)
from src.run_c74_think_wsp import (
    DECISION_PAT,
    MATH_SANITY_PROMPTS,
    WAIT_PAT,
    ThinkH39Cache,
    _build_val_eval_suite,
    _extract_think_mining_sites,
    _load_tensor_from_model,
    _resolve_model_dir,
    _score_think_item,
)
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_FLAT_JOKERS,
    TRAIN_PURE_PLUSMULT_JOKERS,
    TRAIN_PURE_XMULT_JOKERS,
    TRAIN_XMULT_JOKERS,
    VAL_FLAT_JOKERS,
    VAL_PURE_PLUSMULT_JOKERS,
    VAL_PURE_XMULT_JOKERS,
    _mk_joker,
    _rebuild_shop_legal,
    twin_set_discards_zero,
)

OUT_DIR = Path("/content/wsp_work/checkpoints/c75_think_ante8")
REP_DIR = Path("/content/wsp_work/reports/c75_think_ante8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

RESCAN_PAT = re.compile(r"(?:Looking at (?:the |my )?(?:cards|hand)|Let's (?:check|re-?check|look at) (?:the |my )?(?:cards|hand)|^Cards:|^Hand:)", re.IGNORECASE | re.MULTILINE)


def _extract_sites_v2(raw: str) -> dict[str, list[str]]:
    m = _extract_think_mining_sites(raw)
    th = raw.split("</think>")[0] if "</think>" in raw else raw
    # Also mine 2nd+ repeated hand/card re-scans into wait2_pfx!
    scans = list(RESCAN_PAT.finditer(th))
    for si, sm in enumerate(scans):
        if si >= 1 and sm.start() >= 120:
            pfx = th[: sm.start()]
            if pfx.endswith(" "):
                pfx = pfx[:-1]
            if len(m["wait2_pfx"]) < 4:
                m["wait2_pfx"].append(pfx)
    return m


def _build_shop_5of5_twins(sh_recs: list[dict], xm_pool: list[str], fl_pool: list[str], n: int = 12) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    bst2 = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    pos, neg = [], []
    for i in range(min(n, len(sh_recs))):
        r = sh_recs[i]
        xm_own = [xm_pool[(i + 2) % len(xm_pool)]]
        fl_own = [fl_pool[(i + k) % len(fl_pool)] for k in range(4)]
        xm_sh = xm_pool[i % len(xm_pool)]
        fl_sh = fl_pool[(i + 5) % len(fl_pool)]
        # POS: 5/5 with 4 flat + 1 xMult, affordable xMult in shop
        p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["dollars"] = 14; p["game"]["joker_slots"] = 5
        p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in (fl_own[:2] + xm_own + fl_own[2:])]; p["consumables"] = []
        p.setdefault("shop", {})["jokers"] = [_mk_joker(xm_sh, sell_cost=3, cost=6), _mk_joker(fl_sh, sell_cost=3, cost=6)]
        p["shop"]["boosters"] = list(bst2); p["shop"]["vouchers"] = []
        pos.append((r["system_prompt"], render_player_view(p, _rebuild_shop_legal(p), enable_macros=True), ""))
        # NEG1: 5/5 with flat-only shop
        p_fl = copy.deepcopy(p)
        p_fl["shop"]["jokers"] = [_mk_joker(fl_pool[(i + 6) % len(fl_pool)], cost=5), _mk_joker(fl_sh, cost=5)]
        neg.append((r["system_prompt"], render_player_view(p_fl, _rebuild_shop_legal(p_fl), enable_macros=True), ""))
        # NEG2: 5/5 all-xMult owned (never sell an xMult!)
        p_ax = copy.deepcopy(p)
        p_ax["jokers"] = [_mk_joker(xm_pool[(i + k) % len(xm_pool)], sell_cost=3, cost=6) for k in range(5)]
        neg.append((r["system_prompt"], render_player_view(p_ax, _rebuild_shop_legal(p_ax), enable_macros=True), ""))
    return pos, neg


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    uh = Qwen36UnembedHelper(model_dir=model_dir)
    ns_path = CACHE_DIR / "eng_nullspace_35b_v2.pt"
    if not ns_path.exists():
        r_ns = call({"cmd": "build_nullspace", "out_path": str(ns_path)}, 600)
        if not r_ns.get("ok"):
            raise RuntimeError(f"build_nullspace failed: {r_ns.get('error')}")

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    val_suite = _build_val_eval_suite(va_b)

    val_gen_items = [{"id": it["id"], "system_prompt": it["system_prompt"], "user_prompt": it["obs"], "force_prefix": ""} for it in val_suite]
    math_gen_items = [{"id": f"M_{i}", "system_prompt": "", "user_prompt": p, "force_prefix": ""} for i, p in enumerate(MATH_SANITY_PROMPTS)]

    def _eval_think(label: str, pts: list[str]) -> dict[str, Any]:
        t_ev = time.perf_counter()
        r_g = call({"cmd": "generate_batch", "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 16, "items": val_gen_items + math_gen_items}, 300)
        if not r_g.get("ok"):
            raise RuntimeError(f"generate_batch({label}) failed: {r_g.get('error')}")
        outs = r_g["result"]["outputs"]
        scores = [_score_think_item(it, outs[it["id"]], uh) for it in val_suite]
        n_leg = sum(s["legal"] for s in scores)
        n_ex = sum(s["exact"] for s in scores)
        n_cl = sum(s["closed"] for s in scores)
        med_t = sorted(s["tok"] for s in scores)[len(scores) // 2]
        avg_t = sum(s["tok"] for s in scores) / len(scores)
        avg_w = sum(s["waits"] for s in scores) / len(scores)
        m0_ok = ("</think>" in outs["M_0"]) and ("23" in outs["M_0"].split("</think>")[-1])
        m1_ok = ("</think>" in outs["M_1"]) and ("390" in outs["M_1"].split("</think>")[-1])
        dt = time.perf_counter() - t_ev
        print(f"  [{label:16s}] legal={n_leg:2d}/{len(scores)} exact={n_ex:2d}/{len(scores)} closed={n_cl:2d}/{len(scores)} med_tok={med_t:3d} avg_tok={avg_t:5.1f} avg_wait={avg_w:.2f} math={int(m0_ok)}+{int(m1_ok)}/2 ({dt:.1f}s)", flush=True)
        return {"label": label, "pts": pts, "legal": n_leg, "exact": n_ex, "closed": n_cl, "med_tok": med_t, "avg_tok": avg_t, "avg_wait": avg_w, "math_ok": m0_ok and m1_ok, "outputs": outs}

    # STEP 1: Stock `<think>` VAL baseline (L31_E208_N47 gain already checked in 093: neutral)
    print("\n=== STEP 1: STOCK `<think>` BASELINE ON VAL SUITE ===", flush=True)
    base_ev = _eval_think("STOCK_THINK", [])
    best_gf_pts: list[str] = []
    best_gf_ev = base_ev

    # STEP 2: Pure-TRAIN `<think>` rollouts + Strategic Twin Construction
    print("\n=== STEP 2: PURE-TRAIN `<think>` ROLLOUTS + COUNTERFACTUAL STRATEGIC TWINS ===", flush=True)
    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 12)[:16]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 12)[:12]
    tr_pr = round_robin_by_seed([r for r in (tr_b.get("hand_pair_has_discards") or []) if hand_has_flush(r["pv"]) is None], 12)[:12]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_buffoon_open") or []) + (tr_b.get("shop_broke_next") or []), 12)[:16]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 12)[:8]
    va_st = round_robin_by_seed(va_b.get("hand_strong_not_first5") or [], 8)[:8]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:6]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_buffoon_open") or []) + (va_b.get("shop_broke_next") or []), 8)[:8]

    tr_roll_recs = tr_st[:14] + tr_hc[:10] + tr_pr[:10] + tr_sh[:14] + tr_bl[:8]
    tr_roll_items = [{"id": f"TR_{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""} for i, r in enumerate(tr_roll_recs)]
    tr_roll_cache = CACHE_DIR / "c75_tr_rollouts_v1.json"
    if tr_roll_cache.exists():
        tr_outs = json.loads(tr_roll_cache.read_text(encoding="utf-8"))
        print(f"  Loaded {len(tr_outs)} cached TRAIN `<think>` rollouts!", flush=True)
    else:
        r_tr_gen = call({"cmd": "generate_batch", "edit_pts": best_gf_pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 12, "items": tr_roll_items}, 600)
        if not r_tr_gen.get("ok"):
            raise RuntimeError(f"TR think rollout failed: {r_tr_gen.get('error')}")
        tr_outs = r_tr_gen["result"]["outputs"]
        tr_roll_cache.write_text(json.dumps(tr_outs), encoding="utf-8")
        print(f"  Generated & cached {len(tr_outs)} TRAIN `<think>` rollouts in {r_tr_gen['result']['sec']}s!", flush=True)

    tr_sites = {"post_dec_wait_nl": [], "early_nl": [], "wait2_pfx": [], "wait1_pfx": [], "mid_thought_pfx": [], "post_think_nl": [], "post_think_tc": []}
    for i, r in enumerate(tr_roll_recs):
        raw = tr_outs[f"TR_{i}"]
        m = _extract_sites_v2(raw)
        for k, pfxs in m.items():
            for pfx in pfxs:
                tr_sites[k].append((r["system_prompt"], r["obs"], pfx))
        th_part = (raw.split("</think>")[0] + "</think>\n") if "</think>" in raw else (raw[:260] + "\n</think>\n")
        tr_sites["post_think_nl"].append((r["system_prompt"], r["obs"], th_part))
        tr_sites["post_think_tc"].append((r["system_prompt"], r["obs"], th_part + TOOL_PREFIX))

    va_sites = {"post_dec_wait_nl": [], "early_nl": [], "wait2_pfx": [], "wait1_pfx": [], "mid_thought_pfx": [], "post_think_nl": [], "post_think_tc": []}
    for it in val_suite:
        raw = best_gf_ev["outputs"][it["id"]]
        m = _extract_sites_v2(raw)
        for k, pfxs in m.items():
            for pfx in pfxs:
                va_sites[k].append((it["system_prompt"], it["obs"], pfx))
        th_part = (raw.split("</think>")[0] + "</think>\n") if "</think>" in raw else (raw[:260] + "\n</think>\n")
        va_sites["post_think_nl"].append((it["system_prompt"], it["obs"], th_part))
        va_sites["post_think_tc"].append((it["system_prompt"], it["obs"], th_part + TOOL_PREFIX))

    print("  Mined TRAIN sites:", {k: len(v) for k, v in tr_sites.items()}, flush=True)
    print("  Mined VAL   sites:", {k: len(v) for k, v in va_sites.items()}, flush=True)

    # Plan B Strategic Twins at `<think>` tok 0 (`probe_prefix=""`)!
    # S1: Weak HC/1-Pair with D>=1 vs Strong hands & D=0
    s1_pos = [(r["system_prompt"], r["obs"], "") for r in (tr_hc[:10] + tr_pr[:8])]
    s1_neg_st = [(r["system_prompt"], r["obs"], "") for r in tr_st[:12]]
    s1_neg_d0 = [(r["system_prompt"], twin_set_discards_zero(r), "") for r in tr_hc[:8]]
    s1_va_pos = [(r["system_prompt"], r["obs"], "") for r in va_hc[:5]]
    s1_va_neg = [(r["system_prompt"], r["obs"], "") for r in va_st[:5]]

    # S2a: $10..$27 Interest Hold (dud shop, >=2 jokers) vs $38 Rich Shop (safe to spend!)
    s2a_pos, s2a_neg = [], []
    for i, r in enumerate(tr_sh[:10]):
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(3)]
        sh2 = [TRAIN_FLAT_JOKERS[(i + 4) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)]]
        s2a_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=18 + (i % 7), shop_jokers=sh2, ante=3), ""))
        s2a_neg.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=38 + (i % 8), shop_jokers=sh2, ante=3), ""))
    s2a_va_pos, s2a_va_neg = [], []
    for i, r in enumerate(va_sh[:4]):
        jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(3)]
        sh2 = [VAL_FLAT_JOKERS[(i + 4) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)]]
        s2a_va_pos.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=20, shop_jokers=sh2, ante=3), ""))
        s2a_va_neg.append((r["system_prompt"], make_rich_reroll_shop_obs(r, joker_keys=jks, dollars=42, shop_jokers=sh2, ante=3), ""))

    # S2b: 5/5 Sell Flat for xMult
    s2b_pos, s2b_neg = _build_shop_5of5_twins(tr_sh, TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS, n=10)
    s2b_va_pos, s2b_va_neg = _build_shop_5of5_twins(va_sh, VAL_XMULT_CLEAN, VAL_FLAT_JOKERS, n=4)

    # S2c: Joker Order Fix ([xMult, +Mult] vs [+Mult, xMult])
    s2c_pos, s2c_neg = [], []
    for i, r in enumerate(tr_sh[:10]):
        pm0 = TRAIN_PURE_PLUSMULT_JOKERS[i % len(TRAIN_PURE_PLUSMULT_JOKERS)]
        xm0 = TRAIN_PURE_XMULT_JOKERS[i % len(TRAIN_PURE_XMULT_JOKERS)]
        pad = CHIPS_ECON_PAD_TRAIN[i % len(CHIPS_ECON_PAD_TRAIN)]
        sh2 = [TRAIN_FLAT_JOKERS[4], TRAIN_FLAT_JOKERS[5]]
        s2c_pos.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[xm0, pm0, pad], dollars=12, shop_jokers=sh2), ""))
        s2c_neg.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[pm0, xm0, pad], dollars=12, shop_jokers=sh2), ""))
    s2c_va_pos, s2c_va_neg = [], []
    for i, r in enumerate(va_sh[:4]):
        pm0 = VAL_PURE_PLUSMULT_JOKERS[i % len(VAL_PURE_PLUSMULT_JOKERS)]
        xm0 = VAL_PURE_XMULT_JOKERS[i % len(VAL_PURE_XMULT_JOKERS)]
        pad = CHIPS_ECON_PAD_VAL[i % len(CHIPS_ECON_PAD_VAL)]
        sh2 = [VAL_FLAT_JOKERS[4], VAL_FLAT_JOKERS[5]]
        s2c_va_pos.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[xm0, pm0, pad], dollars=12, shop_jokers=sh2), ""))
        s2c_va_neg.append((r["system_prompt"], make_joker_order_shop_obs(r, joker_keys=[pm0, xm0, pad], dollars=12, shop_jokers=sh2), ""))

    # S3: Boss Blind Alert (Psychic / Verdant Leaf / Needle vs Small/Big Blind)
    s3_pos, s3_neg = [], []
    for i, r in enumerate(tr_st[:6]):
        jks = [TRAIN_FLAT_JOKERS[0], TRAIN_FLAT_JOKERS[1]]
        s3_pos.append((r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=jks), ""))
        s3_neg.append((r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=jks), ""))
        s3_pos.append((r["system_prompt"], make_needle_boss_obs(r, is_needle=True, disc_left=3, jokers=jks), ""))
        s3_neg.append((r["system_prompt"], make_needle_boss_obs(r, is_needle=False, disc_left=3, jokers=jks), ""))
    for i, r in enumerate(tr_st[6:10]):
        jks = [TRAIN_FLAT_JOKERS[0], TRAIN_FLAT_JOKERS[1], TRAIN_XMULT_JOKERS[0]]
        s3_pos.append((r["system_prompt"], make_verdant_leaf_obs(r, mode="debuffed", jokers=jks), ""))
        s3_neg.append((r["system_prompt"], make_verdant_leaf_obs(r, mode="cleared", jokers=jks), ""))
    s3_va_pos = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=True, jokers=[VAL_FLAT_JOKERS[0]]), "") for r in va_st[:3]]
    s3_va_neg = [(r["system_prompt"], make_psychic_boss_obs(r, is_psychic=False, jokers=[VAL_FLAT_JOKERS[0]]), "") for r in va_st[:3]]

    # Post-`</think>` legality sites (real prefixes + SHORT_TH)
    SHORT_TH = "Let's take the best action.\n</think>\n"
    leg_tr = {
        "play_k5": [(r["system_prompt"], r["obs"], SHORT_TH + PLAY_CARDS_PREFIX + "0, 1, 2, 3, 4") for r in tr_st[:10]],
        "play_k3": [(r["system_prompt"], r["obs"], SHORT_TH + PLAY_CARDS_PREFIX + "0, 1, 2") for r in tr_st[:8]],
        "disc_k5": [(r["system_prompt"], r["obs"], SHORT_TH + DISC_CARDS_PREFIX + "0, 1, 2, 3, 4") for r in tr_hc[:10]],
        "disc_k3": [(r["system_prompt"], r["obs"], SHORT_TH + DISC_CARDS_PREFIX + "0, 1, 2") for r in tr_hc[:8]],
        "d0_tc": [(r["system_prompt"], twin_set_discards_zero(r), SHORT_TH + TOOL_PREFIX) for r in tr_hc[:8]],
        "bau_tgt": [(r["system_prompt"], r["obs"], SHORT_TH + '<tool_call>\n{"name": "buy_and_use", "arguments": {"index": 0, "targets": [') for r in tr_sh[:8]],
    }

    eng_th_tr = [("", p, "") for p in ENG_TRN] + [("", p, "Let me think carefully.\n\n") for p in ENG_TRN[:8]]
    eng_th_va = [("", p, "") for p in ENG_VAL] + [("", p, "Let me think carefully.\n\n") for p in ENG_VAL]
    eng_dir_tr = [("", p, "") for p in ENG_TRN]
    eng_dir_va = [("", p, "") for p in ENG_VAL]

    # STEP 3: Batch-capture L39 activations
    print("\n=== STEP 3: CAPTURING L39 ACTIVATIONS VIA ThinkH39Cache ===", flush=True)
    th_cache = ThinkH39Cache(CACHE_DIR / "c75_think_h39_cache.pt", enable_thinking=True, edit_pts=best_gf_pts)
    tok0_all = [(r["system_prompt"], r["obs"], "") for r in tr_roll_recs]
    all_th = list(tok0_all)
    for grp in (tr_sites, va_sites, leg_tr):
        for lst in grp.values():
            all_th.extend(lst)
    for lst in (s1_pos, s1_neg_st, s1_neg_d0, s1_va_pos, s1_va_neg, s2a_pos, s2a_neg, s2a_va_pos, s2a_va_neg,
                s2b_pos, s2b_neg, s2b_va_pos, s2b_va_neg, s2c_pos, s2c_neg, s2c_va_pos, s2c_va_neg,
                s3_pos, s3_neg, s3_va_pos, s3_va_neg, eng_th_tr, eng_th_va):
        all_th.extend(lst)
    th_cache.ensure(all_th, batch_size=12)

    dir_cache = ThinkH39Cache(CACHE_DIR / "c75_direct_eng_h39_cache.pt", enable_thinking=False, edit_pts=best_gf_pts)
    dir_cache.ensure(eng_dir_tr + eng_dir_va, batch_size=12)

    # STEP 4: Compile Dual-Mode E107 Router + Plan A Bank + Plan A+B Bank
    print("\n=== STEP 4: COMPILING E107 ROUTER + PLAN A & PLAN A+B SWIGLU BANKS ===", flush=True)
    ns = torch.load(ns_path, map_location="cpu", weights_only=False)
    U_eng = ns["U"]["model.layers.39.mlp.gate.weight"].float()
    colds = find_cold_experts(ns, [39])[39]
    E_bal = 107 if 107 in colds else int(colds[0])

    r_pos_items = (
        tok0_all[:36] + s1_pos[:12] + s2a_pos[:6] + s2b_pos[:6] + s2c_pos[:6] + s3_pos[:8]
        + tr_sites["post_dec_wait_nl"] + tr_sites["wait2_pfx"]
        + tr_sites["early_nl"][:20] + tr_sites["mid_thought_pfx"][:20]
        + tr_sites["post_think_nl"][:24] + tr_sites["post_think_tc"][:24]
        + leg_tr["play_k5"] + leg_tr["disc_k5"] + leg_tr["d0_tc"] + leg_tr["bau_tgt"]
    )
    r_pos_h = [th_cache.get(*x)["h39"].float() for x in r_pos_items]
    r_pos_t = [float(torch.topk(th_cache.get(*x)["z39"], 8).values[-1].item()) + 4.5 for x in r_pos_items]
    r_neg_h = [th_cache.get(*x)["h39"].float() for x in eng_th_tr] + [dir_cache.get(*x)["h39"].float() for x in eng_dir_tr]
    r_neg_c = [float(torch.topk(th_cache.get(*x)["z39"], 8).values[-1].item()) - 4.0 for x in eng_th_tr] + [
        float(torch.topk(dir_cache.get(*x)["z39"], 8).values[-1].item()) - 4.0 for x in eng_dir_tr
    ]
    W_gate39 = _load_tensor_from_model(model_dir, "model.layers.39.mlp.gate.weight").float()
    w_orig = W_gate39[E_bal].clone()
    dw_router, _ = solve_onesided_margin_vec(
        pos_h=r_pos_h, pos_targets=[t - float(torch.dot(w_orig, h).item()) for t, h in zip(r_pos_t, r_pos_h)],
        neg_h=r_neg_h, neg_caps=[c - float(torch.dot(w_orig, h).item()) for c, h in zip(r_neg_c, r_neg_h)],
        U_eng=U_eng, lam_pos=20.0, lam_neg=600.0, lam_ridge_rel=0.02,
    )

    def _g_of(rec: dict[str, Any]) -> float:
        return _calc_ge(rec["z39"], dw_router, rec["h39"], E_bal)[1]

    va_bal_all = list(s1_va_pos) + list(s2b_va_pos) + list(s2c_va_pos) + list(s3_va_pos) + [x for lst in va_sites.values() for x in lst]
    va_bal_hit = sum(1 for x in va_bal_all if _g_of(th_cache.get(*x)) > 0.0)
    va_eng_th = sum(1 for x in eng_th_va if _g_of(th_cache.get(*x)) > 0.0)
    va_eng_di = sum(1 for x in eng_dir_va if _g_of(dir_cache.get(*x)) > 0.0)
    print(f"  [ROUTER E{E_bal}] VAL Balatro top8={va_bal_hit}/{len(va_bal_all)} | ENG_VAL(think)={va_eng_th}/{len(eng_th_va)} | ENG_VAL(direct)={va_eng_di}/{len(eng_dir_va)}", flush=True)

    router_pt = str(OUT_DIR / f"c75_router_E{E_bal}.pt")
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{E_bal}": dw_router.bfloat16()}, "meta": {"description": f"C75 Dual-Mode Router E{E_bal}"}}, router_pt)

    bank = L39SwiGLURuleBank(layer_idx=39, expert_idx=E_bal, U_router_eng_39=U_eng, model_dir=model_dir)
    bg_eng_h = [th_cache.get(*x)["h39"].float() for x in eng_th_tr] + [dir_cache.get(*x)["h39"].float() for x in eng_dir_tr]

    def _pack(lst: list[tuple[str, str, str]]):
        return (
            [th_cache.get(*x)["h39"].float() for x in lst],
            [_g_of(th_cache.get(*x)) for x in lst],
            [th_cache.get(*x)["rms"] for x in lst],
        )

    def _first_tok(s: str) -> str:
        ids = uh.tok.encode(s, add_special_tokens=False)
        return uh.tok.decode([ids[0]])

    def _v_promote_over(rms_list: list[float], pos_tok: str, neg_toks: list[str]) -> list[torch.Tensor]:
        pt = pos_tok if pos_tok in uh.tok.get_vocab() else _first_tok(pos_tok)
        wp = uh.w_tok(1.0, pt)
        wns = []
        for nt in neg_toks:
            try:
                nt1 = nt if nt in uh.tok.get_vocab() else _first_tok(nt)
                wns.append(uh.w_tok(1.0, nt1))
            except Exception:
                pass
        u = wp - (torch.stack(wns, dim=0).mean(dim=0) if wns else 0.0)
        v1 = (u / max(1e-6, float(torch.dot(u, wp).item()))).contiguous()
        return [(v1 * float(r)).contiguous() for r in rms_list]

    mid_h, _, _ = _pack(tr_sites["mid_thought_pfx"][:24])
    early_h, _, _ = _pack(tr_sites["early_nl"][:24])
    tok0_h, _, _ = _pack(tok0_all[:24])

    plan_a_names: set[str] = set()

    # Plan A: T1, T2, G0..G4
    if len(tr_sites["post_dec_wait_nl"]) >= 4 and len(va_sites["post_dec_wait_nl"]) >= 1:
        ph, pg, prms = _pack(tr_sites["post_dec_wait_nl"])
        vh, vg, _ = _pack(va_sites["post_dec_wait_nl"])
        ve_h, _, _ = _pack(va_sites["early_nl"] + va_sites["mid_thought_pfx"])
        rep = bank.add_rule(
            name="T1_commit_close", pos_h=ph, pos_g=pg,
            pos_v=_v_promote_over(prms, "</think>", ["Wait", "Let", "Alternatively", "Actually", "Hold", "**"]),
            pos_shifts=[7.5] * len(ph),
            neg_groups={"early_nl": early_h, "mid": mid_h, "tok0": tok0_h},
            bg_neg_h=bg_eng_h, val_pos_h=vh, val_pos_g=vg, val_neg_h=ve_h,
            min_ridge_gate=0.01, force_accept=True,
        )
        print(f"  [T1_commit_close] acc={rep['accepted']} slot={rep['slot']} val_r={rep['val_mean_ratio']} max_neg={rep['val_max_neg_logits']}", flush=True)
        if rep["accepted"]: plan_a_names.add("T1_commit_close")

    if len(tr_sites["wait2_pfx"]) >= 4 and len(va_sites["wait2_pfx"]) >= 1:
        ph, pg, prms = _pack(tr_sites["wait2_pfx"])
        vh, vg, _ = _pack(va_sites["wait2_pfx"])
        w1_h, _, _ = _pack(tr_sites["wait1_pfx"] + tr_sites["mid_thought_pfx"])
        vw1_h, _, _ = _pack(va_sites["wait1_pfx"] + va_sites["mid_thought_pfx"])
        rep = bank.add_rule(
            name="T2_loop_break", pos_h=ph, pos_g=pg,
            pos_v=_v_promote_over(prms, "</think>", ["Wait", " Wait", "Alternatively", "Let", " Let", "Actually", "Looking"]),
            pos_shifts=[7.5] * len(ph),
            neg_groups={"wait1_mid": w1_h, "tok0": tok0_h},
            bg_neg_h=bg_eng_h, val_pos_h=vh, val_pos_g=vg, val_neg_h=vw1_h,
            min_ridge_gate=0.01, force_accept=True,
        )
        print(f"  [T2_loop_break] acc={rep['accepted']} slot={rep['slot']} val_r={rep['val_mean_ratio']} max_neg={rep['val_max_neg_logits']}", flush=True)
        if rep["accepted"]: plan_a_names.add("T2_loop_break")

    # G0: post-`</think>\n` -> `<tool_call>`
    ph, pg, prms = _pack(tr_sites["post_think_nl"][:32])
    vh, vg, _ = _pack(va_sites["post_think_nl"])
    ve_h, _, _ = _pack(va_sites["mid_thought_pfx"] + va_sites["early_nl"])
    rep = bank.add_rule(
        name="G0_post_think_toolcall", pos_h=ph, pos_g=pg,
        pos_v=_v_promote_over(prms, "<tool_call>", ["I", "The", "Here", "To", "**"]),
        pos_shifts=[12.0] * len(ph),
        neg_groups={"mid": mid_h, "early": early_h, "tok0": tok0_h},
        bg_neg_h=bg_eng_h, val_pos_h=vh, val_pos_g=vg, val_neg_h=ve_h,
    )
    print(f"  [G0_post_think_toolcall] acc={rep['accepted']} slot={rep['slot']} val_r={rep['val_mean_ratio']}", flush=True)
    if rep["accepted"]: plan_a_names.add("G0_post_think_toolcall")

    # G1..G4: Hard legality guardrails
    for gname, pk, nk in [("G1a_play_k5", "play_k5", "play_k3"), ("G1b_disc_k5", "disc_k5", "disc_k3")]:
        ph, pg, prms = _pack(leg_tr[pk]); nh, _, _ = _pack(leg_tr[nk])
        rep = bank.add_rule(name=gname, pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "]", ",")[0] for r in prms], pos_shifts=[12.0] * len(ph), neg_groups={"k3": nh, "mid": mid_h}, bg_neg_h=bg_eng_h)
        if rep["accepted"]: plan_a_names.add(gname)

    ph, pg, prms = _pack(leg_tr["bau_tgt"]); nh, _, _ = _pack(leg_tr["play_k3"] + tr_sites["mid_thought_pfx"][:12])
    rep = bank.add_rule(name="G2_bau_empty", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "]", ["0", "1", "2", "3", "4"]), pos_shifts=[12.0] * len(ph), neg_groups={"other": nh}, bg_neg_h=bg_eng_h)
    if rep["accepted"]: plan_a_names.add("G2_bau_empty")

    ph, pg, prms = _pack(leg_tr["d0_tc"]); nh, _, _ = _pack(tr_sites["post_think_tc"][:24] + tr_sites["mid_thought_pfx"][:12])
    rep = bank.add_rule(name="G3_d0_no_disc", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "play", "discard")[0] for r in prms], pos_shifts=[12.0] * len(ph), neg_groups={"other": nh}, bg_neg_h=bg_eng_h)
    if rep["accepted"]: plan_a_names.add("G3_d0_no_disc")

    prot_tools = [t for t in ("select", "play", "discard", "buy", "sell", "open", "pick", "next", "swap") if len(uh.tok.encode(t, add_special_tokens=False)) == 1]
    ph, pg, prms = _pack(tr_sites["post_think_tc"][:36])
    nh, _, _ = _pack(tr_sites["mid_thought_pfx"][:20] + tok0_all[:16])
    for bad_t in ("blind", "shop"):
        rep = bank.add_rule(name=f"G4_ban_{bad_t}", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_neg_ban(r, bad_t, prot_tools)[0] for r in prms], pos_shifts=[14.0] * len(ph), neg_groups={"non_tc": nh}, bg_neg_h=bg_eng_h)
        if rep["accepted"]: plan_a_names.add(f"G4_ban_{bad_t}")

    # Export Plan A-only bank
    bank_a_pt = str(OUT_DIR / f"c75_bankA_E{E_bal}.pt")
    da, ma = bank.export_deltas(keep_names=plan_a_names)
    torch.save({"deltas": da, "meta": ma}, bank_a_pt)

    # Plan B: Zero-Readout-Hijack `<think>` Token-0 Strategic Anchors!
    for sname, pl, nl_dict, vpl, vnl, pos_tok, neg_toks in [
        ("S1_weak_discard", s1_pos, {"strong": s1_neg_st, "d0": s1_neg_d0, "mid": tr_sites["mid_thought_pfx"][:16]}, s1_va_pos, s1_va_neg, "Discard", ["Play", "Let", "Looking", "Two", "Pair"]),
        ("S2a_econ_interest", s2a_pos, {"rich": s2a_neg, "5of5": s2b_pos[:6], "mid": tr_sites["mid_thought_pfx"][:16]}, s2a_va_pos, s2a_va_neg, "Interest", ["Reroll", "Buy", "Open", "Let"]),
        ("S2b_5of5_sell_flat", s2b_pos, {"neg": s2b_neg, "order": s2c_pos[:6], "mid": tr_sites["mid_thought_pfx"][:16]}, s2b_va_pos, s2b_va_neg, "Sell", ["Full", "Next", "Reroll", "Skip", "Let"]),
        ("S2c_joker_order", s2c_pos, {"ok_order": s2c_neg, "mid": tr_sites["mid_thought_pfx"][:16]}, s2c_va_pos, s2c_va_neg, "Reorder", ["Play", "Next", "Buy", "Sell", "Let"]),
        ("S3_boss_alert", s3_pos, {"non_boss": s3_neg, "mid": tr_sites["mid_thought_pfx"][:16]}, s3_va_pos, s3_va_neg, "Boss", ["Hand", "Let", "Looking", "Play", "Discard"]),
    ]:
        ph, pg, prms = _pack(pl)
        vh, vg, _ = _pack(vpl)
        vn_h, _, _ = _pack(vnl)
        ng = {k: _pack(v)[0] for k, v in nl_dict.items() if v}
        rep = bank.add_rule(
            name=sname, pos_h=ph, pos_g=pg,
            pos_v=_v_promote_over(prms, pos_tok, neg_toks),
            pos_shifts=[9.0] * len(ph),
            neg_groups=ng, bg_neg_h=bg_eng_h,
            val_pos_h=vh, val_pos_g=vg, val_neg_h=vn_h,
        )
        print(f"  [{sname:20s}] acc={rep['accepted']} slot={rep['slot']} val_r={rep['val_mean_ratio']} max_neg={rep['val_max_neg_logits']}", flush=True)

    bank_ab_pt = str(OUT_DIR / f"c75_bankAB_E{E_bal}.pt")
    dab, mab = bank.export_deltas()
    torch.save({"deltas": dab, "meta": mab}, bank_ab_pt)

    # STEP 5: Live VAL A/B Gate (`Plan A` vs `Plan A+B`)!
    print("\n=== STEP 5: LIVE VAL `<think>` A/B GATE (`A_only` vs `A+B`) ===", flush=True)
    pts_a = best_gf_pts + [router_pt, bank_a_pt]
    pts_ab = best_gf_pts + [router_pt, bank_ab_pt]
    ev_a = _eval_think("C75_PLAN_A", pts_a)
    ev_ab = _eval_think("C75_PLAN_A+B", pts_ab)

    # Pick winner by (exact, legal, closed, -avg_tok) with math_ok gate
    def _rank(ev: dict[str, Any]) -> tuple:
        return (int(ev["math_ok"]), ev["exact"], ev["legal"], ev["closed"], -ev["avg_tok"])

    winner_label, winner_pts = ("C75_PLAN_A+B", pts_ab) if _rank(ev_ab) >= _rank(ev_a) else ("C75_PLAN_A", pts_a)
    print(f"  >>> PROMOTED TO 6-SEED LOCKED BENCHMARK: {winner_label} ({winner_pts})", flush=True)

    # STEP 6: Cold 6-Seed Locked + DEV `<think>` Benchmark + Dual Direct/Think English Control!
    bench = run_benchmark(
        "c75_think_ante8",
        winner_pts,
        include_dev=True,
        max_turns=500,
        max_new_tokens=640,
        use_batch=True,
        enable_thinking=True,
    )
    try:
        analyze(bench["report_path"])
    except Exception as exc:
        print(f"  [analyze note] {exc}", flush=True)

    (REP_DIR / "c75_summary.json").write_text(json.dumps({
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "winner": winner_label,
        "winner_pts": winner_pts,
        "val_a": {k: v for k, v in ev_a.items() if k != "outputs"},
        "val_ab": {k: v for k, v in ev_ab.items() if k != "outputs"},
        "bench": bench,
    }, indent=2), encoding="utf-8")
    print(f"\n=== C75 THINK ANTE 8 TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
