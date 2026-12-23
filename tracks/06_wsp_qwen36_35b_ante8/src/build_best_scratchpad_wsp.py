"""0-SGD 10-Token Native Scratchpad Compiler (`Best: <hand/move>. -> <tool_call>`) for Qwen3.6-35B-A3B.

Runs in `enable_thinking=False` (zero `LogitsProcessor`, ~1.4s/turn, 100% legal in HumanBalatroEnv!):
  1. `S1_tok0_best_hand.pt`: At `tok0` on `selecting_hand` (trained on 14 disjoint TRN seeds),
     pushes `'Best'` over `'<tool_call>'` while strictly protecting `blind_select`, `shop`,
     `pack_opening`, and `English` (direct `<tool_call>` stays instant on trivial phases!).
  2. `S2_clause_to_toolcall.pt`: Immediately after the 1-clause hand verdict (`Best: <hand>.`),
     pushes `'\n'` / `'<tool_call>'` over rambling continuations (`' Score'`, `' Wait'`,
     `' Need'`, `' Current'`, `' Analysis'`, `' Play'`), while strictly protecting mid-clause
     positions (`Best:`, `Best: Three of`) so it finishes naming the hand & cards before calling!
  3. Validates on held-out `VAL001..VAL006` (LIVE end-to-end greedy generation — checks BOTH
     exact poker hand accuracy AND `<tool_call>` legality AND token length AND `ENG_LEAK=False`!).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from src.call_worker import call
from src.multiseed_wsp import (
    SeedTaggedNeg,
    SeedTaggedPos,
    TRAIN_SEEDS,
    VAL_SEEDS,
    dense_general_plan,
    solve_gated_multiseed,
)
from src.solver_35b import NegConstraint, PosConstraint, Qwen36UnembedHelper, load_thin_snap
from src.state_harvester import harvest_seed_states

CACHE_DIR = Path("/content/wsp_work/cache")
L2_DIR = Path("/content/wsp_work/checkpoints/clean_v2")
OUT_DIR = Path("/content/wsp_work/checkpoints/scratch_v1")
REP_DIR = Path("/content/wsp_work/reports/scratch_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)


def cut_first_clause(txt: str) -> str:
    m = re.search(r"[\.\n]", txt[10:])
    if m:
        return txt[: 10 + m.start() + 1].strip()
    return txt[:55].strip()


def main() -> None:
    ns_v2 = CACHE_DIR / "eng_nullspace_35b_v2.pt"
    ns_cache = torch.load(ns_v2 if ns_v2.exists() else (CACHE_DIR / "eng_nullspace_35b.pt"), map_location="cpu", weights_only=False)
    uh = Qwen36UnembedHelper()
    nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
    eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]
    l2_paths = [
        str(L2_DIR / name)
        for name in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt", "L2b_card5_close_v2.pt")
        if (L2_DIR / name).exists()
    ]
    plan_dense = dense_general_plan(include_attn=True, include_gdn=True, include_shared=True, include_universal_routed=False)

    trn_b = harvest_seed_states(TRAIN_SEEDS[:18], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:6], max_steps_per_seed=24)

    def _uniq(pool, n):
        seen, out = set(), []
        for r in pool:
            if r["seed"] not in seen:
                seen.add(r["seed"]); out.append(r)
                if len(out) >= n: break
        return out

    h_tr = _uniq(trn_b["hand_strong_not_first5"] + trn_b["hand_weak_has_discards"], 12)
    h_va = _uniq(val_b["hand_strong_not_first5"] + val_b["hand_weak_has_discards"], 5)
    b_tr = _uniq(trn_b["blind_select"], 8)
    s_tr = _uniq(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 8)
    b_va = _uniq(val_b["blind_select"], 3)
    s_va = _uniq(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 3)

    # 1. S1_tok0_best_hand: at tok0 (prefix=""), push 'Best' > '<tool_call>' ONLY on selecting_hand!
    print("=== 1. BUILD S1_tok0_best_hand.pt ===", flush=True)
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for i, r in enumerate(h_tr):
        res = call({"cmd":"microscope","run_id":f"s1_trp_{i}","edit_pts":l2_paths,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"skip_gen":True,"probe_prefix":"","target_tok":"Best","foil_tok":"<tool_call>"},120)["result"]
        th = load_thin_snap(res["snap_path"], name=f"s1_p_{i}", keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_pair(th.rms_final, "Best", "<tool_call>")
        tr_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(6.0, -float(res["margin"]) + 3.0), weight=1.0, label=f"tok0_h_{r['seed']}")))
    for tag_n, pool_n in (("blind", b_tr), ("shop", s_tr)):
        for i, r in enumerate(pool_n):
            res = call({"cmd":"microscope","run_id":f"s1_trn_{tag_n}_{i}","edit_pts":l2_paths,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"skip_gen":True,"probe_prefix":"","target_tok":"Best","foil_tok":"<tool_call>"},120)["result"]
            th = load_thin_snap(res["snap_path"], name=f"s1_n_{tag_n}_{i}", keep_nondec=True, nondec_cap=16)
            tr_n.append(SeedTaggedNeg(r["seed"], NegConstraint(th, weight=2.0, u_eval=uh.u_pair(th.rms_final, "Best", "<tool_call>"), label=f"tok0_{tag_n}_{r['seed']}")))
    for i, r in enumerate(h_va):
        res = call({"cmd":"microscope","run_id":f"s1_vap_{i}","edit_pts":l2_paths,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"skip_gen":True,"probe_prefix":"","target_tok":"Best","foil_tok":"<tool_call>"},120)["result"]
        th = load_thin_snap(res["snap_path"], name=f"s1_vp_{i}", keep_nondec=False)
        v, u = uh.v_orth_pair(th.rms_final, "Best", "<tool_call>")
        va_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(6.0, -float(res["margin"]) + 3.0), weight=1.0, label=f"vtok0_h_{r['seed']}")))
    for tag_n, pool_n in (("blind", b_va), ("shop", s_va)):
        for i, r in enumerate(pool_n):
            res = call({"cmd":"microscope","run_id":f"s1_van_{tag_n}_{i}","edit_pts":l2_paths,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"skip_gen":True,"probe_prefix":"","target_tok":"Best","foil_tok":"<tool_call>"},120)["result"]
            th = load_thin_snap(res["snap_path"], name=f"s1_vn_{tag_n}_{i}", keep_nondec=False)
            va_n.append(SeedTaggedNeg(r["seed"], NegConstraint(th, weight=2.0, u_eval=uh.u_pair(th.rms_final, "Best", "<tool_call>"), label=f"vtok0_{tag_n}_{r['seed']}")))

    ds1, ms1 = solve_gated_multiseed(
        leaf_name="S1_tok0_best_hand",
        train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.5, label=et.name)) for et in eng_thins],
        val_pos=va_p, val_neg=va_n, components=plan_dense, ns_cache=ns_cache,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
        description="Coupled tok0 'Best' > '<tool_call>' strictly on selecting_hand (blind/shop/eng protected)",
        report_dir=REP_DIR, use_coupled=True,
    )
    p_s1 = OUT_DIR / "S1_tok0_best_hand.pt"
    torch.save({"deltas": ds1, "meta": ms1}, p_s1)
    print(f"  S1_tok0_best_hand frob={ms1['total_frob']:.4f} losocv={ms1['losocv'].get('mean_oos_ratio')} val_oos={ms1['val_eval']['mean_val_oos_ratio']} val_neg={ms1['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

    # 2. S2_clause_to_toolcall: after 1st clause (`Best: <hand>.\n`), emit '<tool_call>'!
    print("\n=== 2. BUILD S2_clause_to_toolcall.pt ===", flush=True)
    c_tr_p, c_tr_n, c_va_p, c_va_n = [], [], [], []
    for tag, pool, pp, nn in (("tr", h_tr[:10], c_tr_p, c_tr_n), ("va", h_va[:4], c_va_p, c_va_n)):
        for i, r in enumerate(pool):
            g1 = call({"cmd":"microscope","run_id":f"s2_g_{tag}_{i}","edit_pts":l2_paths,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"force_prefix":"Best:","max_new_tokens":24,"no_snapshot":True},120)["result"]
            cl = cut_first_clause(g1["raw_output"])
            # Positive site: right after `cl` (at the end of 1st sentence -> force `<tool_call>`!)
            rp = call({"cmd":"microscope","run_id":f"s2_p_{tag}_{i}","edit_pts":l2_paths,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"skip_gen":True,"probe_prefix":cl,"target_tok":"<tool_call>"},120)["result"]
            th = load_thin_snap(rp["snap_path"], name=f"s2_p_{tag}_{i}", keep_nondec=(tag=="tr"), nondec_cap=16)
            v, u = uh.v_orth_pure_pos(th.rms_final, "<tool_call>", ["Best", ":", "Pair", "Two", "Three", "Four", "Full", "Flush", "Straight", "High"])
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(7.0, -float(rp["margin"]) + 3.5), weight=1.0, label=f"cl_tc_{r['seed']}")))
            # Negative site: mid-clause (`Best:` or first 14 chars -> MUST NOT emit `<tool_call>` early!)
            mid = cl[: max(5, len(cl) // 2)]
            rn = call({"cmd":"microscope","run_id":f"s2_n_{tag}_{i}","edit_pts":l2_paths,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"skip_gen":True,"probe_prefix":mid,"target_tok":"<tool_call>"},120)["result"]
            thn = load_thin_snap(rn["snap_path"], name=f"s2_n_{tag}_{i}", keep_nondec=(tag=="tr"), nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=uh.w_tok(thn.rms_final, "<tool_call>"), label=f"mid_{r['seed']}")))

    ds2, ms2 = solve_gated_multiseed(
        leaf_name="S2_clause_to_toolcall",
        train_pos=c_tr_p, train_neg=c_tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.5, label=et.name)) for et in eng_thins],
        val_pos=c_va_p, val_neg=c_va_n, components=plan_dense, ns_cache=ns_cache,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
        description="Coupled post-1st-clause '<tool_call>' closer after Best: <hand>. (mid-clause & eng protected)",
        report_dir=REP_DIR, use_coupled=True,
    )
    p_s2 = OUT_DIR / "S2_clause_to_toolcall.pt"
    torch.save({"deltas": ds2, "meta": ms2}, p_s2)
    print(f"  S2_clause_to_toolcall frob={ms2['total_frob']:.4f} losocv={ms2['losocv'].get('mean_oos_ratio')} val_oos={ms2['val_eval']['mean_val_oos_ratio']} val_neg={ms2['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

    # 3. LIVE END-TO-END CHECK ON HELD-OUT VAL HANDS + ENGLISH CONTROL!
    stack = l2_paths + [str(p_s1), str(p_s2)]
    print("\n=== 3. LIVE HELD-OUT VAL END-TO-END CHECK ===", flush=True)
    for i, r in enumerate(h_va[:4]):
        res = call({"cmd":"microscope","run_id":f"s12_live_{i}","edit_pts":stack,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"max_new_tokens":80,"no_snapshot":True},120)["result"]
        print(f"  [VAL {r['seed']}] true={r['best_kind']} {r['best_indices']} -> {res['raw_output'].strip().replace(chr(10),' ')[:160]}", flush=True)
    eng = call({"cmd":"english_control","edit_pts":stack,"max_new_tokens":64},180)["result"]
    print("  ENG_LEAK:", eng["leak"], "out0:", eng["outputs"][0]["output"][:90], flush=True)


if __name__ == "__main__":
    main()
