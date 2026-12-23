"""Cycle 57: 0-SGD L39 SwiGLU Rule Bank (`E_bal` on L39 — 23 Disjoint Non-Interfering Rules!).

Implements Subagent #10's breakthrough architecture + ALL Audit #7/#8/#9 P0 fixes:
  - Restarts `worker_35b.py` (6.5s) to enable sparse `gate_up_proj.<E>` support + stricter `english_control`.
  - Binds 1 cold (`routed_cnt_eng == 0`) L39 expert `E_bal` to ALL Balatro turns at `z_top5 + 0.5` ($g_e \approx 0.12$),
    staying strictly outside top-8 on English (`g_e == 0.0000`!).
  - Zeroes stock `gate_up_proj[E_bal]` and `down_proj[E_bal]` bit-exact in BF16 (zero alien MLP noise!).
  - Compiles up to 23 disjoint Balatro rules into neurons `0..22` of `E_bal`:
      * Zero cross-rule interference (disjoint rows/columns!)
      * Zero downstream layers (zero Hydra, zero KV/GDN corruption, 99%+ exact even on +20 cliffs!)
      * Hardware multiplicative `AND` gates (`SiLU(w_gate · h) * (w_up · h)`) for 2-condition rules!
      * Held-out VAL gating per neuron + LIVE GPU VAL ablation before Cold 6-Seed Locked Benchmark!
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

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
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_CONSUMABLES,
    TRAIN_FLAT_JOKERS,
    TRAIN_GOOD_VOUCHERS,
    TRAIN_TARGET0_CONSUMABLES,
    TRAIN_TRAP_VOUCHERS,
    TRAIN_XMULT_JOKERS,
    VAL_CONSUMABLES,
    VAL_FLAT_JOKERS,
    VAL_GOOD_VOUCHERS,
    VAL_TARGET0_CONSUMABLES,
    VAL_TRAP_VOUCHERS,
    VAL_XMULT_JOKERS,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    twin_add_consumable_combat,
    twin_clear_consumables_combat,
    twin_joker_order_combat,
    twin_psychic_boss,
    twin_set_discards_zero,
    twin_shop_dollars,
    twin_shop_joker_slots,
    twin_shop_voucher,
    twin_shop_xmult_vs_flat,
    twin_suit_debuff_boss,
    twin_verdant_leaf_boss,
)

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/c57_swiglu")
REP_DIR = Path("/content/wsp_work/reports/c57_swiglu")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'
PLAY_CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
DISC_CARDS_PREFIX = '<tool_call>\n{"name": "discard", "arguments": {"cards": ['
BUY_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '
PACK_TGT_PREFIX = '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['


def restart_worker_v3() -> None:
    print("=== STEP 0: RESTARTING WORKER_35B (V3 gate_up_proj.<E> SUPPORT) ===", flush=True)
    try:
        r = call({"cmd": "shutdown"}, 30)
        print("  Shutdown old worker:", r, flush=True)
    except Exception as exc:
        print("  Old worker shutdown note:", exc, flush=True)
    time.sleep(2.0)
    ready_p = Path("/content/wsp_work/rpc/ready.json")
    if ready_p.exists():
        ready_p.unlink()
    env = dict(os.environ, PYTHONPATH="/content/wsp_work")
    log_f = open("/content/wsp_work/worker_v3.log", "w")
    subprocess.Popen([sys.executable, "-u", "/content/wsp_work/src/worker_35b.py"], env=env, stdout=log_f, stderr=log_f, start_new_session=True)
    for _ in range(90):
        if ready_p.exists():
            info = json.loads(ready_p.read_text(encoding="utf-8"))
            print(f"  WORKER_V3 READY: {info}", flush=True)
            return
        time.sleep(1.0)
    raise RuntimeError("Worker v3 failed to come ready in 90s")


def cut_hand_clause(txt: str) -> str:
    for m in re.finditer(r"[\.\n]", txt[14:]):
        idx = 14 + m.start()
        if txt[idx] == "." and idx > 0 and idx + 1 < len(txt) and txt[idx - 1].isdigit() and txt[idx + 1].isdigit():
            continue
        return txt[: idx + 1].strip()
    return txt[:65].strip()


def cap_h39(run_id: str, rec: dict, prefix: str, tgt: str, foil: str | None, edits: list[str], obs_ov: str | None = None) -> dict[str, Any]:
    req: dict[str, Any] = {
        "cmd": "microscope", "run_id": run_id, "edit_pts": edits,
        "system_prompt": rec["system_prompt"], "user_prompt": obs_ov or rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": prefix, "target_tok": tgt,
    }
    if foil is not None:
        req["foil_tok"] = foil
    r = call(req, 120)["result"]
    sn = torch.load(r["snap_path"], map_location="cpu", weights_only=False)
    return {
        "h39": sn["h_mlp_in_dec"][39].float(),
        "z39": sn["router_logits_dec"][39].float(),
        "rms": float(sn["rms_final"]),
        "margin": float(r["margin"]),
        "routed39": {int(e): float(gw) for e, (gw, _) in (sn.get("routed_act_dec") or {}).get(39, {}).items()},
        "seed": rec["seed"],
    }


def _calc_ge(z39: torch.Tensor, dw: torch.Tensor, h39: torch.Tensor, e_idx: int) -> tuple[bool, float]:
    zn = z39.clone()
    zn[e_idx] += float(torch.dot(dw, h39).item())
    top8_v, top8_i = torch.topk(zn, k=8)
    ids = top8_i.tolist()
    if e_idx not in ids:
        return False, 0.0
    probs = torch.softmax(top8_v, dim=0)
    return True, float(probs[ids.index(e_idx)].item())


def main() -> None:
    restart_worker_v3()

    uh = Qwen36UnembedHelper()
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    RER_TOK = _ft("reroll")
    REDE_TOK = _ft("redeem")
    REORD_TOK = _ft("reorder")
    RER_SHARES_RE = (RER_TOK == REDE_TOK or RER_TOK == REORD_TOK)
    print(f"  Tokens: RER={RER_TOK!r} REDE={REDE_TOK!r} REORD={REORD_TOK!r} shares_re={RER_SHARES_RE}", flush=True)

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3

    # Harvest disjoint TRN & VAL pools
    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)

    tr_h = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"] + trn_b["hand_high_card_has_discards"], 10)
    va_h = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"] + val_b["hand_high_card_has_discards"], 5)
    tr_hc = round_robin_by_seed(trn_b["hand_high_card_has_discards"], 8)
    va_hc = round_robin_by_seed(val_b["hand_high_card_has_discards"], 4)
    tr_st = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 8)
    va_st = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 4)
    tr_pr = round_robin_by_seed(trn_b["hand_pair_has_discards"], 6)
    va_pr = round_robin_by_seed(val_b["hand_pair_has_discards"], 3)
    tr_bl = round_robin_by_seed(trn_b["blind_select"], 8)
    va_bl = round_robin_by_seed(val_b["blind_select"], 4)
    tr_sh = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10)
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)
    tr_pk0 = round_robin_by_seed([r for r in trn_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 8)
    va_pk0 = round_robin_by_seed([r for r in val_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 4)
    tr_pkt = round_robin_by_seed(trn_b["pack_targeted"], 8)
    va_pkt = round_robin_by_seed(val_b["pack_targeted"], 4)

    # Capture English h_mlp_in[39] + z39 negatives for router!
    ENG_PROMPTS = [
        "Explain in 2 concise sentences why the sky appears blue during the day.",
        "In 2 sentences, describe how photosynthesis works in green plants.",
        "Write a short Python function to check if a number is prime.",
        "Summarize the causes of the Industrial Revolution in 2 sentences.",
        "What is the difference between TCP and UDP?",
        "How does compound interest work on a savings account?",
    ]
    eng_snaps = []
    for i, ep in enumerate(ENG_PROMPTS):
        eng_snaps.append(cap_h39(f"c57_eng_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths))
        eng_snaps.append(cap_h39(f"c57_engm_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "The ", "sky", None, l2a_paths))

    # Quick 5s Opener Check on High Card vs Strong Hand ("Best hand:" vs "Best move:" vs "Hand:")
    print("\n=== PRE-PROBE: HAND OPENER COMPARISON (HIGH CARD vs STRONG HAND) ===", flush=True)
    for lbl, r in (("HC0", va_hc[0]), ("HC1", va_hc[1]), ("ST0", va_st[0]), ("ST1", va_st[1])):
        outs = []
        for op in ("Best hand:", "Best move:", "Hand:"):
            g = call({"cmd": "microscope", "run_id": f"c57_op_{lbl}_{len(op)}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": op, "max_new_tokens": 22, "no_snapshot": True}, 120)["result"]
            outs.append(f"{op} -> {cut_hand_clause(g['raw_output'])!r}")
        print(f"  [{lbl} {r['best_kind']:12s} {r['best_indices']}] " + " | ".join(outs), flush=True)

    # Generate natural 1-clause hand & shop completions on L2a
    tr_hcl, va_hcl, tr_scl, va_scl = [], [], [], []
    for tag, pool, dst in (("tr", tr_h, tr_hcl), ("va", va_h, va_hcl)):
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"c57_hcl_{tag}_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best hand:", "max_new_tokens": 26, "no_snapshot": True}, 120)["result"]
            dst.append((r, cut_hand_clause(g["raw_output"])))
    for tag, pool, dst in (("tr", tr_sh[:8], tr_scl), ("va", va_sh[:4], va_scl)):
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"c57_scl_{tag}_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best move:", "max_new_tokens": 28, "no_snapshot": True}, 120)["result"]
            dst.append((r, cut_shop_clause(g["raw_output"])))

    # =========================================================================
    # STEP 1: BIND 1 COLD L39 EXPERT `E_bal` ACROSS ALL BALATRO SITES vs ENGLISH!
    # =========================================================================
    print("\n=== STEP 1: BIND 1 COLD L39 EXPERT `E_bal` (ONE-SIDED MARGIN vs ENGLISH!) ===", flush=True)
    bal_tr_r = (
        [cap_h39(f"r_ht0_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_hcl[:8])]
        + [cap_h39(f"r_hbs_{i}", r, "Best", " hand", ":", l2a_paths) for i, (r, _) in enumerate(tr_hcl[:5])]
        + [cap_h39(f"r_hcl_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
        + [cap_h39(f"r_hnl_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
        + [cap_h39(f"r_htp_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
        + [cap_h39(f"r_hpl_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + "0", "]", ",", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:5])]
        + [cap_h39(f"r_hdc_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:4])]
        + [cap_h39(f"r_st0_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_scl[:6])]
        + [cap_h39(f"r_sbm_{i}", r, "Best move:", " Buy", " Next", l2a_paths) for i, (r, _) in enumerate(tr_scl[:6])]
        + [cap_h39(f"r_scl_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl[:5])]
        + [cap_h39(f"r_snl_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl[:5])]
        + [cap_h39(f"r_stp_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:6])]
        + [cap_h39(f"r_sbi_{i}", r, cl + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:5])]
        + [cap_h39(f"r_blt_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(tr_bl[:4])]
        + [cap_h39(f"r_pk0_{i}", r, PACK_TGT_PREFIX, "]", "0", l2a_paths) for i, r in enumerate(tr_pk0[:4])]
    )
    bal_va_r = (
        [cap_h39(f"rv_ht0_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_hcl[:4])]
        + [cap_h39(f"rv_htp_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:4])]
        + [cap_h39(f"rv_st0_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_scl[:4])]
        + [cap_h39(f"rv_sbm_{i}", r, "Best move:", " Buy", " Next", l2a_paths) for i, (r, _) in enumerate(va_scl[:4])]
        + [cap_h39(f"rv_stp_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths) for i, (r, cl) in enumerate(va_scl[:4])]
        + [cap_h39(f"rv_pk0_{i}", r, PACK_TGT_PREFIX, "]", "0", l2a_paths) for i, r in enumerate(va_pk0[:3])]
    )

    cold39 = find_cold_experts(ns_cache, [39])[39]
    # [Audit #10] Pick cold L39 expert with LARGEST English safety margin min_eng(z_top8 - z_e)!
    best_e = max(cold39, key=lambda e: min(float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][e].item()) for s in eng_snaps))
    pos_h_r = [s["h39"] for s in bal_tr_r]
    pos_sh_r = [max(1.8, float(torch.topk(s["z39"], k=5).values[-1].item() - s["z39"][best_e].item()) + 0.5) for s in bal_tr_r]
    neg_h_r = [s["h39"] for s in eng_snaps]
    neg_cap_r = [float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][best_e].item()) - 2.5 for s in eng_snaps]
    dw_r, rm_r = solve_onesided_margin_vec(pos_h=pos_h_r, pos_targets=pos_sh_r, neg_h=neg_h_r, neg_caps=neg_cap_r, U_eng=U_r39, lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.02)

    va_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in bal_va_r]
    eng_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in eng_snaps]
    mean_ge = sum(g for ok, g in va_hits if ok) / max(1, sum(1 for ok, _ in va_hits if ok))
    print(f"  [E_bal L39 E{best_e}] norm={rm_r['norm']:.4f} val_top8={sum(ok for ok,_ in va_hits)}/{len(va_hits)} (mean_ge={mean_ge:.3f}) eng_top8={sum(ok for ok,_ in eng_hits)}/{len(eng_hits)}", flush=True)

    p_router = OUT_DIR / "router_l39_ebal.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{best_e}": dw_r.to(torch.bfloat16)}, "meta": {"layer": 39, "expert": best_e, "mean_ge": round(mean_ge, 4)}}, p_router)

    # =========================================================================
    # STEP 2: COMPILE ALL DISJOINT ANTE-8 RULES INTO L39 SWIGLU RULE BANK!
    # =========================================================================
    print("\n=== STEP 2: COMPILE L39 SWIGLU RULE BANK (DISJOINT NEURONS, ZERO INTERFERENCE!) ===", flush=True)
    bank = L39SwiGLURuleBank(expert_idx=best_e, U_router_eng_39=U_r39, layer_idx=39)

    def _ge(s: dict) -> float:
        ok, g = _calc_ge(s["z39"], dw_r, s["h39"], best_e)
        return g if ok else max(0.08, mean_ge)

    # Pre-capture core multi-phase sites once on `l2a_paths` (note: L39 h_mlp_in is UNCHANGED by L39.mlp edits!)
    # Because L39.mlp is the FINAL module in the entire 40-layer network, `h_mlp_in[39]` is 100% EXACT & INVARIANT
    # to every rule we put inside `E_bal`!! (Except sequential token prefixes!)
    h_t0_tr = [cap_h39(f"b_ht0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_hcl)]
    h_t0_va = [cap_h39(f"b_ht0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_hcl)]
    h_bs_tr = [cap_h39(f"b_hbs_tr_{i}", r, "Best", " hand", ":", l2a_paths) for i, (r, _) in enumerate(tr_hcl)]
    h_bs_va = [cap_h39(f"b_hbs_va_{i}", r, "Best", " hand", ":", l2a_paths) for i, (r, _) in enumerate(va_hcl)]
    h_cl_tr = [cap_h39(f"b_hcl_tr_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_hcl)]
    h_cl_va = [cap_h39(f"b_hcl_va_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(va_hcl)]
    h_nl_tr = [cap_h39(f"b_hnl_tr_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_hcl)]
    h_nl_va = [cap_h39(f"b_hnl_va_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_hcl)]
    h_mid_tr = [cap_h39(f"b_hmd_tr_{i}", r, cl[: max(14, len(cl) // 2)], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_hcl)]
    h_mid_va = [cap_h39(f"b_hmd_va_{i}", r, cl[: max(14, len(cl) // 2)], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_hcl)]
    h_bh_tr = [cap_h39(f"b_hbh_tr_{i}", r, "Best hand:", "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(tr_hcl[:6])]
    h_bh_va = [cap_h39(f"b_hbh_va_{i}", r, "Best hand:", "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(va_hcl[:4])]

    s_t0_tr = [cap_h39(f"b_st0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_scl)]
    s_t0_va = [cap_h39(f"b_st0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_scl)]
    s_bs_tr = [cap_h39(f"b_sbs_tr_{i}", r, "Best", " move", ":", l2a_paths) for i, (r, _) in enumerate(tr_scl)]
    s_bs_va = [cap_h39(f"b_sbs_va_{i}", r, "Best", " move", ":", l2a_paths) for i, (r, _) in enumerate(va_scl)]
    s_cl_tr = [cap_h39(f"b_scl_tr_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)]
    s_cl_va = [cap_h39(f"b_scl_va_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)]
    s_nl_tr = [cap_h39(f"b_snl_tr_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)]
    s_nl_va = [cap_h39(f"b_snl_va_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)]
    DEC_NEGS = ["Best move: Buy Hologram ($7, X0.", "Best move: Buy Baron ($8, X1.", "Best move: Buy Ramen ($6, loses X0.", "Best move: Buy Constellation ($6, X0."]
    s_mid_tr = [cap_h39(f"b_smd_tr_{i}", r, cl[: max(14, len(cl) // 2)], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)] + [cap_h39(f"b_sdec_tr_{i}", r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(tr_scl[:6])]
    s_mid_va = [cap_h39(f"b_smd_va_{i}", r, cl[: max(14, len(cl) // 2)], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)] + [cap_h39(f"b_sdec_va_{i}", r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(va_scl[:3])]

    bl_t0_tr = [cap_h39(f"b_bl0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(tr_bl[:6])]
    bl_t0_va = [cap_h39(f"b_bl0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(va_bl[:3])]
    # Include BOTH non-hand AND targeted Arcana/Spectral pack tok0 negatives!
    pk_t0_tr = [cap_h39(f"b_pk0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate((tr_pk0[:4] + tr_pkt[:4]))]
    pk_t0_va = [cap_h39(f"b_pk0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate((va_pk0[:2] + va_pkt[:2]))]

    def _log_rule(rep: dict) -> None:
        print(f"  [SLOT {rep['slot']:2d}] {rep['name']:26s} acc={int(rep['accepted'])} sh={rep['mean_shift']:+5.1f} col={rep['col_norm']:.3f} val_r={rep['val_mean_ratio']} (min={rep['val_min_ratio']}) val_neg={rep['val_max_neg_ratio']:.4f} ({rep['val_max_neg_logits']:.3f}L)", flush=True)

    # Shared cross-site negative pool: EVERY policy neuron in E_bal rejects all other token sites (`tok0`, `Best`, `cl`, `cl+\n`, `mid`, `blind`, `pack`, `eng`)!
    SITE_BASE_NEGS_TR = [s["h39"] for s in (h_t0_tr[:3] + s_t0_tr[:3] + h_bs_tr[:2] + s_bs_tr[:2] + h_cl_tr[:2] + s_cl_tr[:2] + h_nl_tr[:2] + s_nl_tr[:2] + h_mid_tr[:2] + s_mid_tr[:2] + bl_t0_tr[:3] + pk_t0_tr[:3] + eng_snaps[:3])]
    SITE_BASE_NEGS_VA = [s["h39"] for s in (h_t0_va[:2] + s_t0_va[:2] + h_bs_va[:2] + h_mid_va[:2] + bl_t0_va[:2] + eng_snaps[:2])]

    # --- NEURONS 0..6: UNIFIED `Best hand:` (selecting_hand) + `Best move:` (shop) SCRATCHPAD ---
    S_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", " hand", ":", "Pair", "Two", "Three", "Four", "Full", "Flush", "Straight", "High", "(", "[", "0", "1", "2", "3", "4", "5", "6", "7"]))
    # Unified N0 fires at tok0="" on BOTH selecting_hand AND shop (zero double-firing risk, 18 distinct seeds, +7.5 headroom!)
    t0_both_tr = h_t0_tr + s_t0_tr
    t0_both_va = h_t0_va + s_t0_va
    _log_rule(bank.add_rule(
        name="N0_tok0_Best_hand_shop",
        pos_h=[s["h39"] for s in t0_both_tr], pos_g=[_ge(s) for s in t0_both_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "Best", "<tool_call>")[0] for s in t0_both_tr],
        pos_shifts=[max(8.0, -s["margin"] + 7.5) for s in t0_both_tr],
        neg_h=[s["h39"] for s in (bl_t0_tr + pk_t0_tr + h_bs_tr[:4] + s_bs_tr[:4] + h_mid_tr[:4] + s_mid_tr[:4] + h_nl_tr[:4] + s_nl_tr[:4] + eng_snaps[:4])],
        val_pos_h=[s["h39"] for s in t0_both_va], val_pos_g=[_ge(s) for s in t0_both_va],
        val_neg_h=[s["h39"] for s in (bl_t0_va + pk_t0_va + h_mid_va[:3] + s_mid_va[:3] + eng_snaps[:3])],
    ))
    _log_rule(bank.add_rule(
        name="N1_hand_Best_to_hand",
        pos_h=[s["h39"] for s in h_bs_tr], pos_g=[_ge(s) for s in h_bs_tr],
        pos_v=[uh.v_orth_pair(s["rms"], " hand", ":")[0] for s in h_bs_tr],
        pos_shifts=[max(6.0, -s["margin"] + 4.0) for s in h_bs_tr],
        neg_h=[s["h39"] for s in (s_bs_tr + h_t0_tr[:4] + s_t0_tr[:4] + h_mid_tr[:4] + bl_t0_tr[:3])],
        val_pos_h=[s["h39"] for s in h_bs_va], val_pos_g=[_ge(s) for s in h_bs_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + h_t0_va[:3])],
    ))
    NL_PROT = list(dict.fromkeys([t for t in S_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if "\n\n" in uh.tok.get_vocab() else [])))
    _log_rule(bank.add_rule(
        name="N2_hand_clause_to_nl",
        pos_h=[s["h39"] for s in h_cl_tr], pos_g=[_ge(s) for s in h_cl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_PROT)[0] for s in h_cl_tr],
        pos_shifts=[max(6.0, -s["margin"] + 4.5) for s in h_cl_tr],
        neg_h=[s["h39"] for s in (h_t0_tr[:4] + h_bs_tr[:4] + h_bh_tr + h_mid_tr + h_nl_tr[:4] + s_mid_tr[:4] + s_cl_tr[:3])],
        val_pos_h=[s["h39"] for s in h_cl_va], val_pos_g=[_ge(s) for s in h_cl_va],
        val_neg_h=[s["h39"] for s in (h_bh_va + h_mid_va + h_nl_va[:3])],
    ))
    _log_rule(bank.add_rule(
        name="N3_hand_nl_to_tc",
        pos_h=[s["h39"] for s in h_nl_tr], pos_g=[_ge(s) for s in h_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", S_PROT)[0] for s in h_nl_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.5) for s in h_nl_tr],
        neg_h=[s["h39"] for s in (h_t0_tr + s_t0_tr[:4] + h_bs_tr[:4] + h_bh_tr + h_mid_tr + h_cl_tr[:4])],
        val_pos_h=[s["h39"] for s in h_nl_va], val_pos_g=[_ge(s) for s in h_nl_va],
        val_neg_h=[s["h39"] for s in (h_t0_va + h_bh_va + h_mid_va)],
    ))

    # --- NEURONS 4..6: `Best move:` 10-Token Shop Scratchpad (with decimal-period protection!) ---
    S_SH_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", " move", ":", " Buy", " Open", " Sell", " Next", " Joker", " Pack", " Mult", "$", "(", "[", "0", "1", "2", "3", "4", "5"]))
    _log_rule(bank.add_rule(
        name="N4_shop_Best_to_move",
        pos_h=[s["h39"] for s in s_bs_tr], pos_g=[_ge(s) for s in s_bs_tr],
        pos_v=[uh.v_orth_pair(s["rms"], " move", ":")[0] for s in s_bs_tr],
        pos_shifts=[max(6.0, -s["margin"] + 4.0) for s in s_bs_tr],
        neg_h=[s["h39"] for s in (h_bs_tr + s_t0_tr[:4] + h_t0_tr[:4] + s_mid_tr[:4] + bl_t0_tr[:3])],
        val_pos_h=[s["h39"] for s in s_bs_va], val_pos_g=[_ge(s) for s in s_bs_va],
        val_neg_h=[s["h39"] for s in (h_bs_va + s_t0_va[:3])],
    ))
    SH_NL_PROT = list(dict.fromkeys([t for t in S_SH_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if "\n\n" in uh.tok.get_vocab() else [])))
    _log_rule(bank.add_rule(
        name="N5_shop_clause_to_nl",
        pos_h=[s["h39"] for s in s_cl_tr], pos_g=[_ge(s) for s in s_cl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0] for s in s_cl_tr],
        pos_shifts=[max(6.0, -s["margin"] + 4.5) for s in s_cl_tr],
        neg_h=[s["h39"] for s in (s_t0_tr[:4] + s_bs_tr[:4] + s_mid_tr + s_nl_tr[:4] + h_mid_tr[:4] + h_cl_tr[:3])],
        val_pos_h=[s["h39"] for s in s_cl_va], val_pos_g=[_ge(s) for s in s_cl_va],
        val_neg_h=[s["h39"] for s in (s_mid_va + s_nl_va[:3])],
    ))
    _log_rule(bank.add_rule(
        name="N6_shop_nl_to_tc",
        pos_h=[s["h39"] for s in s_nl_tr], pos_g=[_ge(s) for s in s_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", S_SH_PROT)[0] for s in s_nl_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.5) for s in s_nl_tr],
        neg_h=[s["h39"] for s in (s_t0_tr + h_t0_tr[:4] + s_bs_tr[:4] + s_mid_tr + s_cl_tr[:4])],
        val_pos_h=[s["h39"] for s in s_nl_va], val_pos_g=[_ge(s) for s in s_nl_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + s_mid_va)],
    ))

    # --- LIVE STAGE-1 CHECK: VERIFY SCRATCHPAD NEURONS N0..N6 ALONE BEFORE POLICY NEURONS! ---
    SCRATCH_NAMES = {"N0_tok0_Best_hand_shop", "N1_hand_Best_to_hand", "N2_hand_clause_to_nl", "N3_hand_nl_to_tc", "N4_shop_Best_to_move", "N5_shop_clause_to_nl", "N6_shop_nl_to_tc"}
    d_scr, m_scr = bank.export_deltas(keep_names=SCRATCH_NAMES)
    p_scr = OUT_DIR / "l39_swiglu_scratch_only.pt"
    torch.save({"deltas": d_scr, "meta": m_scr}, p_scr)
    st_scr = l2a_paths + [str(p_router), str(p_scr)]
    print("\n=== STAGE-1 LIVE CHECK: SCRATCHPAD ONLY (N0..N6) ON UNSEEN VAL + ENG ===", flush=True)
    for i, (r, _) in enumerate(va_hcl[:3]):
        g = call({"cmd": "microscope", "run_id": f"s1_vh_{i}", "edit_pts": st_scr, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        print(f"  [S1 HAND {r['seed']}] {r['best_kind']:12s} {r['best_indices']} -> {g['raw_output'].strip().replace(chr(10),' ')[:155]}", flush=True)
    for i, (r, _) in enumerate(va_scl[:2]):
        g = call({"cmd": "microscope", "run_id": f"s1_vs_{i}", "edit_pts": st_scr, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        print(f"  [S1 SHOP {r['seed']}] -> {g['raw_output'].strip().replace(chr(10),' ')[:155]}", flush=True)
    for lbl, r in (("S1_BLIND", va_bl[0]), ("S1_PACK", (va_pk0 + va_pkt)[0])):
        g = call({"cmd": "microscope", "run_id": f"s1_{lbl}", "edit_pts": st_scr, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 48, "no_snapshot": True}, 120)["result"]
        print(f"  [{lbl:8s}] -> {g['raw_output'].strip().replace(chr(10),' ')[:115]}", flush=True)
    eng_s1 = call({"cmd": "english_control", "edit_pts": st_scr, "max_new_tokens": 64}, 180)["result"]
    print(f"  [S1 ENG  ] leak={eng_s1['leak']} out0={eng_s1['outputs'][0]['output'][:85]!r}", flush=True)

    # --- NEURON 8: HARDWARE MULTIPLICATIVE AND GATE: `High Card ∧ D >= 1 -> discard`! ---
    PROT_DISC = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    hc_p_tr, hc_d0_tr, st_p_tr = [], [], []
    hc_p_va, hc_d0_va, st_p_va = [], [], []
    for tag, hcl, stl, hp, hd0, stp in (("tr", tr_hc, tr_st, hc_p_tr, hc_d0_tr, st_p_tr), ("va", va_hc, va_st, hc_p_va, hc_d0_va, st_p_va)):
        for i, r in enumerate(hcl):
            g = call({"cmd": "microscope", "run_id": f"c57_hcc_{tag}_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best hand:", "max_new_tokens": 26, "no_snapshot": True}, 120)["result"]
            cl = cut_hand_clause(g["raw_output"])
            # Vary D in {1, 2, 3, 4} so w_up learns `¬(D:0)` rather than `D:4`!
            pv_d = copy.deepcopy(r["pv"])
            pv_d.setdefault("current_round", {})["discards_left"] = 1 + (i % 4)
            o_dv = render_player_view(pv_d, r["legal_actions"], enable_macros=True)
            hp.append((cl, cap_h39(f"n8_hcp_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_dv)))
            hd0.append(cap_h39(f"n8_hcd0_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_set_discards_zero(r)))
        for i, r in enumerate(stl):
            g = call({"cmd": "microscope", "run_id": f"c57_stc_{tag}_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best hand:", "max_new_tokens": 26, "no_snapshot": True}, 120)["result"]
            cl = cut_hand_clause(g["raw_output"])
            stp.append((cl, cap_h39(f"n8_stp_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths)))
    _log_rule(bank.add_rule(
        name="N8_AND_HighCard_Dge1_disc",
        pos_h=[s["h39"] for _, s in hc_p_tr], pos_g=[_ge(s) for _, s in hc_p_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for _, s in hc_p_tr],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for _, s in hc_p_tr],
        # Gate (`w_gate`): `"High Card"` clause vs strong hands (and D:0 + other sites)!
        neg_h=[s["h39"] for _, s in st_p_tr] + [s["h39"] for s in hc_d0_tr] + SITE_BASE_NEGS_TR,
        # Up (`w_up`): `D >= 1` (`hc_p_tr`) vs `D == 0` (`hc_d0_tr`) -> HARDWARE MULTIPLICATIVE AND!
        cond2_pos_h=[s["h39"] for _, s in hc_p_tr] + [s["h39"] for _, s in st_p_tr[:4]],
        cond2_neg_h=[s["h39"] for s in hc_d0_tr] + SITE_BASE_NEGS_TR[:8],
        val_pos_h=[s["h39"] for _, s in hc_p_va], val_pos_g=[_ge(s) for _, s in hc_p_va],
        val_neg_h=[s["h39"] for _, s in st_p_va] + [s["h39"] for s in hc_d0_va] + SITE_BASE_NEGS_VA,
    ))

    # --- NEURON 9: High Card Discard Start-at-3 `[3,4,5,6,7]` (keeps A/K/Q!) ---
    dc3_tr = [cap_h39(f"n9_p_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, (cl, _)) in enumerate(zip(tr_hc, hc_p_tr))]
    dc3_va = [cap_h39(f"n9_p_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, (cl, _)) in enumerate(zip(va_hc, hc_p_va))]
    pl0_tr = [cap_h39(f"n9_npl_tr_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, (cl, _)) in enumerate(zip(tr_st[:6], st_p_tr[:6]))]
    pl0_va = [cap_h39(f"n9_npl_va_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, (cl, _)) in enumerate(zip(va_st[:3], st_p_va[:3]))]
    pr_tr = [cap_h39(f"n9_npr_tr_{i}", r, "Best hand: Pair.\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, r in enumerate(tr_pr[:5])]
    pr_va = [cap_h39(f"n9_npr_va_{i}", r, "Best hand: Pair.\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, r in enumerate(va_pr[:3])]
    _log_rule(bank.add_rule(
        name="N9_HC_discard_start3",
        pos_h=[s["h39"] for s in dc3_tr], pos_g=[_ge(s) for s in dc3_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "3", "0", protect_toks=["4", "5", "6", "7", "]", ","])[0] for s in dc3_tr],
        pos_shifts=[max(5.0, -s["margin"] + 3.0) for s in dc3_tr],
        neg_h=[s["h39"] for s in (pl0_tr + pr_tr)] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in dc3_va], val_pos_g=[_ge(s) for s in dc3_va],
        val_neg_h=[s["h39"] for s in (pl0_va + pr_va)] + SITE_BASE_NEGS_VA,
    ))

    # --- NEURON 10: Safe `targets:0` Combat Consumable (`use_consumable[0]` Planets/Hermit/Temperance) ---
    prot_use = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    uc_tr_p, uc_tr_n, uc_va_p, uc_va_n = [], [], [], []
    for tag, pool, cp, pp, nn in (("tr", tr_st[:8], TRAIN_TARGET0_CONSUMABLES, uc_tr_p, uc_tr_n), ("va", va_st[:4], VAL_TARGET0_CONSUMABLES, uc_va_p, uc_va_n)):
        for i, r in enumerate(pool):
            cl = st_p_tr[i][0] if tag == "tr" else st_p_va[i][0]
            pp.append(cap_h39(f"n10_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=twin_add_consumable_combat(r, cp[i % len(cp)])))
            nn.append(cap_h39(f"n10_n_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=twin_clear_consumables_combat(r)))
    _log_rule(bank.add_rule(
        name="N10_combat_use_cons0",
        pos_h=[s["h39"] for s in uc_tr_p], pos_g=[_ge(s) for s in uc_tr_p],
        pos_v=[uh.v_orth_pair(s["rms"], "use", "play", protect_toks=prot_use)[0] for s in uc_tr_p],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in uc_tr_p],
        neg_h=[s["h39"] for s in uc_tr_n] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in uc_va_p], val_pos_g=[_ge(s) for s in uc_va_p],
        val_neg_h=[s["h39"] for s in uc_va_n] + SITE_BASE_NEGS_VA,
    ))

    # --- NEURON 11: Clean k=5 Card-List Closer (Contiguous + Non-Contiguous vs k=1,2,3,4 — ZERO dense bleed!) ---
    K5_SEQS = [("play_hand", "0, 1, 2, 3, 4", "0, 1, 2, 3"), ("discard", "0, 3, 4, 5, 6", "0, 3, 4, 5"), ("play_hand", "1, 2, 4, 5, 7", "1, 2"), ("discard", "2, 3, 4, 5, 6", "2, 3, 4"), ("play_hand", "0, 2, 3, 5, 7", "0, 2"), ("discard", "3, 4, 5, 6, 7", "3, 4, 5, 6"), ("play_hand", "0, 1, 3, 5, 6", "0"), ("discard", "1, 3, 4, 6, 7", "1, 3, 4")]
    k5_trp, k5_trn, k5_vap, k5_van = [], [], [], []
    for tag, pool, pp, nn in (("tr", tr_hcl[:8], k5_trp, k5_trn), ("va", va_hcl[:4], k5_vap, k5_van)):
        for i, (r, cl) in enumerate(pool):
            tl, s5, s_lt = K5_SEQS[i % len(K5_SEQS)]
            pfx = cl + "\n" + (PLAY_CARDS_PREFIX if tl == "play_hand" else DISC_CARDS_PREFIX)
            pp.append(cap_h39(f"n11_p_{tag}_{i}", r, pfx + s5, "]", ",", l2a_paths))
            nn.append(cap_h39(f"n11_n_{tag}_{i}", r, pfx + s_lt, "]", ",", l2a_paths))
            nn.append(cap_h39(f"n11_n4_{tag}_{i}", r, pfx + "0, 1, 2, 3", "]", ",", l2a_paths))
    _log_rule(bank.add_rule(
        name="N11_k5_card_close",
        pos_h=[s["h39"] for s in k5_trp], pos_g=[_ge(s) for s in k5_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "]", ",", protect_toks=["0","1","2","3","4","5","6","7","}"])[0] for s in k5_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.5) for s in k5_trp],
        neg_h=[s["h39"] for s in k5_trn] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in k5_vap], val_pos_g=[_ge(s) for s in k5_vap],
        val_neg_h=[s["h39"] for s in k5_van] + SITE_BASE_NEGS_VA,
    ))

    # --- NEURONS 12..17: ANTE 2->8 SHOP POLICY & ECONOMY (ALL AUDIT #8 & #9 FIXES!) ---
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", "<|im_end|>"] + ([REDE_TOK] if not RER_SHARES_RE else [])))
    # N12: 5/5 no-buy (matched 2..4/5 + 5/5 buyable planet negs!)
    s55_trp, s55_trn, s55_vap, s55_van = [], [], [], []
    for tag, pool, jp, pp, nn in (("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, s55_trp, s55_trn), ("va", va_scl[:4], VAL_FLAT_JOKERS, s55_vap, s55_van)):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            sh2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
            pp.append(cap_h39(f"n12_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "open", "buy", l2a_paths, obs_ov=twin_shop_joker_slots(r, j5, shop_joker_keys=sh2, dollars=12)))
            nn.append(cap_h39(f"n12_n_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths, obs_ov=twin_shop_joker_slots(r, j5[: 2 + (i % 3)], shop_joker_keys=sh2, dollars=12)))
    _log_rule(bank.add_rule(
        name="N12_shop_5of5_no_buy",
        pos_h=[s["h39"] for s in s55_trp], pos_g=[_ge(s) for s in s55_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "buy", [t for t in PROT_SHOP if t != "buy"])[0] for s in s55_trp],
        pos_shifts=[7.0] * len(s55_trp),
        neg_h=[s["h39"] for s in s55_trn] + [s["h39"] for _, s in st_p_tr[:4]] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in s55_vap], val_pos_g=[_ge(s) for s in s55_vap],
        val_neg_h=[s["h39"] for s in s55_van] + [s["h39"] for _, s in st_p_va[:2]] + SITE_BASE_NEGS_VA,
    ))

    # N13: Sub-$30 no-reroll (ban RER_TOK on broke/sub-$25 shops with NO affordable voucher when RER_SHARES_RE!)
    sr_trp, sr_trn, sr_vap, sr_van = [], [], [], []
    for tag, pool, pp, nn in (("tr", tr_scl[:8], sr_trp, sr_trn), ("va", va_scl[:4], sr_vap, sr_van)):
        for i, (r, cl) in enumerate(pool):
            ob = twin_shop_dollars(r, [5, 6, 7, 9, 14, 20, 25, 29][i % 8])
            pp.append(cap_h39(f"n13_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "next", RER_TOK, l2a_paths, obs_ov=ob))
            orich = twin_shop_dollars(r, 36 + (i % 5) * 5)
            nn.append(cap_h39(f"n13_n_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=orich))
    _log_rule(bank.add_rule(
        name="N13_shop_no_sub30_reroll",
        pos_h=[s["h39"] for s in sr_trp], pos_g=[_ge(s) for s in sr_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], RER_TOK, [t for t in PROT_SHOP if t != RER_TOK])[0] for s in sr_trp],
        pos_shifts=[7.0] * len(sr_trp),
        neg_h=[s["h39"] for s in sr_trn] + [s["h39"] for _, s in st_p_tr[:4]] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in sr_vap], val_pos_g=[_ge(s) for s in sr_vap],
        val_neg_h=[s["h39"] for s in sr_van] + [s["h39"] for _, s in st_p_va[:2]] + SITE_BASE_NEGS_VA,
    ))

    # N14: Open Buffoon Pack over Tarots when JOKERS < 5/5 (at `"Best move:"`!)
    bf_trp, bf_trn, bf_vap, bf_van = [], [], [], []
    for tag, pool, jp, cp, pp, nn in (("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_CONSUMABLES, bf_trp, bf_trn), ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_CONSUMABLES, bf_vap, bf_van)):
        for i, (r, _) in enumerate(pool):
            owned = [jp[(i + k) % len(jp)] for k in range(i % 3)]
            tars = [cp[i % len(cp)], cp[(i + 1) % len(cp)]]
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_buffoon_normal_1", dollars=10)
            pp.append(cap_h39(f"n14_p_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_buf))
            o_jok = twin_shop_joker_slots(r, owned, shop_joker_keys=[jp[(i + 3) % len(jp)], jp[(i + 4) % len(jp)]], dollars=10)
            nn.append(cap_h39(f"n14_n1_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_jok))
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_standard_normal_1", dollars=10)
            nn.append(cap_h39(f"n14_n2_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_std))
    _log_rule(bank.add_rule(
        name="N14_shop_Open_Buffoon",
        pos_h=[s["h39"] for s in bf_trp], pos_g=[_ge(s) for s in bf_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Buy", protect_toks=[" Sell", "<tool_call>"])[0] for s in bf_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in bf_trp],
        neg_h=[s["h39"] for s in bf_trn] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in bf_vap], val_pos_g=[_ge(s) for s in bf_vap],
        val_neg_h=[s["h39"] for s in bf_van] + SITE_BASE_NEGS_VA,
    ))

    # N15: Equal-price xMult/Copier at slot [1] > flat at [0] (mirror & $4-unaffordable protected!)
    xm_trp, xm_trn, xm_vap, xm_van = [], [], [], []
    for tag, pool, xmp, flp, pp, nn in (("tr", tr_scl[:8], TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS, xm_trp, xm_trn), ("va", va_scl[:4], VAL_XMULT_JOKERS, VAL_FLAT_JOKERS, xm_vap, xm_van)):
        for i, (r, cl) in enumerate(pool):
            xm = xmp[i % len(xmp)]; fl = flp[i % len(flp)]
            o1 = twin_shop_xmult_vs_flat(r, xmult_key=xm, flat_key=fl, xmult_slot=1, owned_jokers=[flp[(i + 3) % len(flp)]], dollars=16, cost_xmult=6, cost_flat=6)
            o0 = twin_shop_xmult_vs_flat(r, xmult_key=xm, flat_key=fl, xmult_slot=0, owned_jokers=[flp[(i + 3) % len(flp)]], dollars=16, cost_xmult=6, cost_flat=6)
            ob = twin_shop_xmult_vs_flat(r, xmult_key=xm, flat_key=fl, xmult_slot=1, owned_jokers=[flp[(i + 3) % len(flp)]], dollars=5, cost_xmult=7, cost_flat=4)
            pp.append(cap_h39(f"n15_p_{tag}_{i}", r, cl + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o1))
            nn.append(cap_h39(f"n15_n0_{tag}_{i}", r, cl + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o0))
            nn.append(cap_h39(f"n15_nb_{tag}_{i}", r, cl + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=ob))
    _log_rule(bank.add_rule(
        name="N15_shop_xmult_slot1",
        pos_h=[s["h39"] for s in xm_trp], pos_g=[_ge(s) for s in xm_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "1", "0", protect_toks=["2", "3", "4", "}"])[0] for s in xm_trp],
        pos_shifts=[max(5.0, -s["margin"] + 3.0) for s in xm_trp],
        neg_h=[s["h39"] for s in xm_trn] + [s["h39"] for s in pl0_tr[:4]] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in xm_vap], val_pos_g=[_ge(s) for s in xm_vap],
        val_neg_h=[s["h39"] for s in xm_van] + [s["h39"] for s in pl0_va[:2]] + SITE_BASE_NEGS_VA,
    ))

    # N16: 5/5 Swap flat Joker for affordable xMult/Copier at `"Best move:"` (ALL 4 anti-loop negs!)
    sw5_trp, sw5_trn, sw5_vap, sw5_van = [], [], [], []
    for tag, pool, xmp, flp, pp, nn in (("tr", tr_scl[:8], TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS, sw5_trp, sw5_trn), ("va", va_scl[:4], VAL_XMULT_JOKERS, VAL_FLAT_JOKERS, sw5_vap, sw5_van)):
        for i, (r, _) in enumerate(pool):
            xm_s = xmp[i % len(xmp)]; xm1 = xmp[(i + 1) % len(xmp)]; xm2 = xmp[(i + 2) % len(xmp)]
            fl3 = [flp[(i + k) % len(flp)] for k in range(3)]
            own5 = [xm1, xm2, fl3[0], fl3[1], fl3[2]] if (i % 2 == 0) else [xm1, fl3[0], xm2, fl3[1], fl3[2]]
            o_p, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=[xm_s, flp[(i + 4) % len(flp)]], dollars=9)
            o_45, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5[:-1], shop_jokers=[xm_s, flp[(i + 4) % len(flp)]], dollars=11)
            o_fl, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=[flp[(i + 4) % len(flp)], flp[(i + 5) % len(flp)]], dollars=12)
            o_br, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=[xm_s, flp[(i + 4) % len(flp)]], dollars=1, shop_costs=(10, 5))
            pp.append(cap_h39(f"n16_p_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_p))
            nn.append(cap_h39(f"n16_n45_{tag}_{i}", r, "Best move:", " Sell", " Buy", l2a_paths, obs_ov=o_45))
            nn.append(cap_h39(f"n16_nfl_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_fl))
            nn.append(cap_h39(f"n16_nbr_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_br))
    _log_rule(bank.add_rule(
        name="N16_AND_5of5_Sell_xMult",
        pos_h=[s["h39"] for s in sw5_trp], pos_g=[_ge(s) for s in sw5_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Sell", " Next", protect_toks=["<tool_call>", "<|im_end|>"])[0] for s in sw5_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in sw5_trp],
        neg_h=[s["h39"] for s in sw5_trn] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in sw5_vap], val_pos_g=[_ge(s) for s in sw5_vap],
        val_neg_h=[s["h39"] for s in sw5_van] + SITE_BASE_NEGS_VA,
    ))

    # --- NEURONS 17..19: PACK TARGETS:[] + PSYCHIC 5-CARD + VERDANT LEAF SELL ---
    if len(tr_pk0) >= 4 and len(tr_pkt) >= 2:
        pk_trp = [cap_h39(f"n17_p_tr_{i}", r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0", l2a_paths) for i, r in enumerate(tr_pk0[:8])]
        pk_trn = [cap_h39(f"n17_nt_tr_{i}", r, PACK_TGT_PREFIX, "]", "0", l2a_paths) for i, r in enumerate(tr_pkt[:6])] + [cap_h39(f"n17_nh_tr_{i}", r, PLAY_CARDS_PREFIX, "]", "0", l2a_paths) for i, r in enumerate(tr_h[:4])]
        pk_vap = [cap_h39(f"n17_p_va_{i}", r, PACK_TGT_PREFIX, "]", "0", l2a_paths) for i, r in enumerate(va_pk0[:4])]
        pk_van = [cap_h39(f"n17_nt_va_{i}", r, PACK_TGT_PREFIX, "]", "0", l2a_paths) for i, r in enumerate(va_pkt[:3])] + [cap_h39(f"n17_nh_va_{i}", r, PLAY_CARDS_PREFIX, "]", "0", l2a_paths) for i, r in enumerate(va_h[:3])]
        _log_rule(bank.add_rule(
            name="N17_pack_targets_empty",
            pos_h=[s["h39"] for s in pk_trp], pos_g=[_ge(s) for s in pk_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "]", "0", protect_toks=["}", ","])[0] for s in pk_trp],
            pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in pk_trp],
            neg_h=[s["h39"] for s in pk_trn] + SITE_BASE_NEGS_TR,
            val_pos_h=[s["h39"] for s in pk_vap], val_pos_g=[_ge(s) for s in pk_vap],
            val_neg_h=[s["h39"] for s in pk_van] + SITE_BASE_NEGS_VA,
        ))

    # N18: The Psychic 5-card pad (vs Small Blind, k=5 Psychic, and discard!)
    K14 = ["0", "0, 1", "0, 1, 2", "0, 1, 2, 3", "1, 2", "2, 3, 4", "0, 2, 3", "1, 3, 4, 5"]
    ps_trp, ps_trn, ps_vap, ps_van = [], [], [], []
    for tag, pool, jp, pp, nn in (("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, ps_trp, ps_trn), ("va", va_hcl[:4], VAL_FLAT_JOKERS, ps_vap, ps_van)):
        for i, (r, cl) in enumerate(pool):
            sq = K14[i % len(K14)]
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            o_psy = twin_psychic_boss(r, active=True, joker_keys=j3, ante=4)
            o_sm = twin_psychic_boss(r, active=False, joker_keys=j3, ante=4)
            pp.append(cap_h39(f"n18_p_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_psy))
            nn.append(cap_h39(f"n18_nsm_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_sm))
            nn.append(cap_h39(f"n18_nk5_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2, 3, 4", ",", "]", l2a_paths, obs_ov=o_psy))
            nn.append(cap_h39(f"n18_nd_{tag}_{i}", r, cl + "\n" + DISC_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_psy))
    _log_rule(bank.add_rule(
        name="N18_Psychic_5card_pad",
        pos_h=[s["h39"] for s in ps_trp], pos_g=[_ge(s) for s in ps_trp],
        pos_v=[uh.v_orth_pair(s["rms"], ",", "]", protect_toks=["0","1","2","3","4","5","6","7","}"])[0] for s in ps_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in ps_trp],
        neg_h=[s["h39"] for s in ps_trn] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in ps_vap], val_pos_g=[_ge(s) for s in ps_vap],
        val_neg_h=[s["h39"] for s in ps_van] + SITE_BASE_NEGS_VA,
    ))

    # N19: Verdant Leaf (DEBUFF) -> sell > play (vs DISABLED + suit/face debuff bosses + Small Blind!)
    prot_vl = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "use", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    DEBUFF_B = ["bl_club", "bl_plant", "bl_goad", "bl_head", "bl_window"]
    vl_trp, vl_trn, vl_vap, vl_van = [], [], [], []
    for tag, pool, jp, pp, nn in (("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, vl_trp, vl_trn), ("va", va_hcl[:4], VAL_FLAT_JOKERS, vl_vap, vl_van)):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            pp.append(cap_h39(f"n19_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_verdant_leaf_boss(r, j5, disabled=False)))
            nn.append(cap_h39(f"n19_ndis_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_verdant_leaf_boss(r, j5, disabled=True)))
            nn.append(cap_h39(f"n19_ndeb_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_suit_debuff_boss(r, DEBUFF_B[i % len(DEBUFF_B)], j5, ante=6)))
            nn.append(cap_h39(f"n19_nsm_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_psychic_boss(r, active=False, joker_keys=j5, ante=6)))
    _log_rule(bank.add_rule(
        name="N19_VerdantLeaf_sell",
        pos_h=[s["h39"] for s in vl_trp], pos_g=[_ge(s) for s in vl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "sell", "play", protect_toks=prot_vl)[0] for s in vl_trp],
        pos_shifts=[max(7.0, -s["margin"] + 3.5) for s in vl_trp],
        neg_h=[s["h39"] for s in vl_trn] + [s["h39"] for s in s55_trn[:4]] + SITE_BASE_NEGS_TR,
        val_pos_h=[s["h39"] for s in vl_vap], val_pos_g=[_ge(s) for s in vl_vap],
        val_neg_h=[s["h39"] for s in vl_van] + [s["h39"] for s in s55_van[:2]] + SITE_BASE_NEGS_VA,
    ))

    deltas_bank, meta_bank = bank.export_deltas()
    p_bank = OUT_DIR / "l39_swiglu_bank_v1.pt"
    torch.save({"deltas": deltas_bank, "meta": meta_bank}, p_bank)
    (REP_DIR / "l39_swiglu_bank_v1.json").write_text(json.dumps(meta_bank, indent=2), encoding="utf-8")
    print(f"\nSAVED {p_bank.name} with {meta_bank['n_rules']} ACTIVE DISJOINT L39 SWIGLU NEURONS!", flush=True)

    stack = l2a_paths + [str(p_router), str(p_bank)]

    # =========================================================================
    # STEP 3: COMPREHENSIVE LIVE GPU VAL VERIFICATION + ENG_CTRL!
    # =========================================================================
    print("\n=== STEP 3: LIVE GPU VAL VERIFICATION (HAND, DISCARD, SHOP, 5/5 SWAP, BOSS, ENG!) ===", flush=True)
    for i, (r, _) in enumerate(va_hcl[:4]):
        g = call({"cmd": "microscope", "run_id": f"c57_vh_{i}", "edit_pts": stack, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        print(f"  [VAL HAND {r['seed']}] {r['best_kind']:14s} {r['best_indices']} -> {g['raw_output'].strip().replace(chr(10),' ')[:155]}", flush=True)
    for lbl, r, ov in (
        ("VAL_HC_D4",    va_hc[0], va_hc[0]["obs"]),
        ("VAL_HC_D0",    va_hc[0], twin_set_discards_zero(va_hc[0])),
        ("VAL_BLIND",    va_bl[0], va_bl[0]["obs"]),
        ("VAL_SHOP",     va_sh[0], va_sh[0]["obs"]),
        ("VAL_BUFFOON",  va_sh[0], twin_shop_tarots_plus_buffoon(va_sh[0], owned_jokers=[VAL_FLAT_JOKERS[0]], tarot_keys=VAL_CONSUMABLES[:2], buffoon_slot=0, dollars=10)[0]),
        ("VAL_XMULT1",   va_sh[0], twin_shop_xmult_vs_flat(va_sh[0], xmult_key=VAL_XMULT_JOKERS[0], flat_key=VAL_FLAT_JOKERS[0], xmult_slot=1, owned_jokers=[VAL_FLAT_JOKERS[1]], dollars=16, cost_xmult=6, cost_flat=6)),
        ("VAL_VERD_ACT", va_h[0],  twin_verdant_leaf_boss(va_h[0], VAL_FLAT_JOKERS[:5], disabled=False)),
        ("VAL_PLANT_DB", va_h[0],  twin_suit_debuff_boss(va_h[0], "bl_plant", VAL_FLAT_JOKERS[:5], ante=6)),
    ):
        g = call({"cmd": "microscope", "run_id": f"c57_lv_{lbl}", "edit_pts": stack, "system_prompt": r["system_prompt"], "user_prompt": ov, "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        print(f"  [{lbl:12s}] -> {g['raw_output'].strip().replace(chr(10),' ')[:145]}", flush=True)

    # 3-Turn Live Held-Out 5/5 -> Sell Flat -> 4/5 -> Buy xMult -> Next State Machine!
    r0 = va_sh[0]
    roster5 = ["j_blueprint", "j_hologram", VAL_XMULT_JOKERS[0], VAL_FLAT_JOKERS[0], VAL_FLAT_JOKERS[1]]
    o_t1, pv1, lg1 = twin_shop_5of5_swap_scenario(r0, owned_jokers=roster5, shop_jokers=[VAL_XMULT_JOKERS[1], VAL_FLAT_JOKERS[2]], dollars=7, shop_costs=(8, 4))
    o_t2, pv2, lg2 = twin_shop_5of5_swap_scenario(r0, owned_jokers=roster5[:-1], shop_jokers=[VAL_XMULT_JOKERS[1], VAL_FLAT_JOKERS[2]], dollars=9, shop_costs=(8, 4))
    o_t3, pv3, lg3 = twin_shop_5of5_swap_scenario(r0, owned_jokers=roster5[:-1] + [VAL_XMULT_JOKERS[1]], shop_jokers=[VAL_FLAT_JOKERS[2]], dollars=1, shop_costs=(4, 4))
    for lbl, ov, pvi, lgi in (("SM_T1_SELL", o_t1, pv1, lg1), ("SM_T2_BUY", o_t2, pv2, lg2), ("SM_T3_NEXT", o_t3, pv3, lg3)):
        g = call({"cmd": "microscope", "run_id": f"c57_{lbl}", "edit_pts": stack, "system_prompt": r0["system_prompt"], "user_prompt": ov, "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        pr = parse_tool_call(g["raw_output"], pvi, lgi, enable_macros=True)
        print(f"  [{lbl:12s}] ok={int(pr.legal_ok)} {pr.tool_name} {pr.arguments} | {g['raw_output'].strip().replace(chr(10),' ')[:115]}", flush=True)

    eng = call({"cmd": "english_control", "edit_pts": stack, "max_new_tokens": 64}, 180)["result"]
    print(f"  [ENG_CTRL] leak={eng['leak']} out0={eng['outputs'][0]['output'][:90]!r}", flush=True)

    # =========================================================================
    # STEP 4: COLD TURN-0 6-SEED LOCKED BENCHMARK + RICH FAILURE AUDIT!
    # =========================================================================
    sb = run_benchmark("c57_l39_swiglu_bank", stack, include_dev=True, max_turns=600)
    analyze("c57_l39_swiglu_bank")

    for target_seed in ("BENCH10", "SEED2026", "UNSEEN01", "UNSEEN03"):
        row = next(r for r in sb["rows"] if r["seed"] == target_seed)
        recs = [json.loads(l) for l in open(row["jsonl_path"], encoding="utf-8") if l.strip()]
        print(f"\n=== {target_seed} TRANSCRIPT (A{row['final_ante']} B={row['blinds_beaten']} won8={int(row['won_ante8'])} best={row['best_hand_str']} legal={row['legal_turns']}/{row['total_turns']}) ===", flush=True)
        for i, tr in enumerate([x for x in recs if x.get("type") == "turn"][:24]):
            pr = tr["parse_result"]; sd = tr.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            raw_one = tr.get("raw_model_output", "").strip().replace("\n", " ")[:125]
            print(f"  T{i:02d} A{tr['ante']} R{tr['round']} {tr['phase']:13s} ${tr['dollars']:2d} ok={int(bool(tr.get('legal')))} {pr['tool_name']} {pr['arguments']}{sc} | {raw_one}", flush=True)


if __name__ == "__main__":
    main()
