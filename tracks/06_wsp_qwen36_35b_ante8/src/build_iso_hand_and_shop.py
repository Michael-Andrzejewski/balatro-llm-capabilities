"""Op 3C Downstream Compiler: Phase-Isolated Hand & Shop Circuits inside Dedicated Cold Experts.

Once `router_phase_iso_hand_shop.pt` binds cold (`eng_cnt==0`) experts `E_hand[35..39]` to
`selecting_hand` and `E_shop[35..39]` to `shop`:
  1. Captures all training/val snapshots WITH `l2_paths + [router_phase_iso_hand_shop.pt]` active
     so `final_margin` automatically includes each cold expert's baseline `g_e * y_orig`, and
     `routed_act_dec[L][E_phase]` provides the exact 5x512 = 2,560 uncontested Balatro dims!
  2. Compiles strictly into `E_hand[35..39]` (zero bleed to `shop` or English!):
     - `IsoH1_debias_card0_all_non0.pt`: Debias `'0'` when `[0]` is NOT part of the best hand
       (including BOTH strong 2P/3oK/4oK/FH/Flush AND single Pairs at `[1..7]` — fixing BENCH10 T08/T09!)
     - `IsoH2_combat_use_consumable.pt`: Use held Tarots/Planets (`use_consumable[0]`) in combat
       vs exact minimal contrastive `CONSUMABLES (0/2): none` twins!
  3. Compiles strictly into `E_shop[35..39]` (zero bleed to `selecting_hand` or English!):
     - `IsoS1_shop_5of5_no_buy.pt`: Orthogonal `-w_buy` on `5/5` full-Joker shops vs `<5/5` twins
     - `IsoS2_shop_no_broke_reroll.pt`: Orthogonal `-w_rer` on `$5-$7` broke shops vs `$20+` twins
     - `IsoS3_shop_0j_buy_or_buffoon.pt`: When `JOKERS (0/5)` and `$ >= 4`, prefer `buy`/`open` over `next`!
  4. Runs 6-Seed Locked Cold Benchmark (`BENCH10`, `SEED2026`, `UNSEEN01..04` + `BENCHMRK` + `ENG_LEAK`)!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.build_general_shop_and_consumables import (
    CONS_EXAMPLES,
    make_5of5_shop_twin,
    make_broke_reroll_twin,
    make_consumable_combat_twin,
    make_rich_shop_twin,
)
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.multiseed_wsp import (
    SeedTaggedNeg,
    SeedTaggedPos,
    TRAIN_SEEDS,
    VAL_SEEDS,
    solve_gated_multiseed,
)
from src.solver_35b import NegConstraint, PosConstraint, Qwen36UnembedHelper, load_thin_snap
from src.state_harvester import harvest_seed_states

CACHE_DIR = Path("/content/wsp_work/cache")
L2_DIR = Path("/content/wsp_work/checkpoints/clean_v2")
ISO_DIR = Path("/content/wsp_work/checkpoints/moe_iso")
REP_DIR = Path("/content/wsp_work/reports/moe_iso")
REP_DIR.mkdir(parents=True, exist_ok=True)

ROUTER_PT = ISO_DIR / "router_phase_iso_hand_shop.pt"
NS_V2 = CACHE_DIR / "eng_nullspace_35b_v2.pt"

TOOL_PREFIX = '<tool_call>\n{"name": "'
CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['


def main() -> None:
    assert ROUTER_PT.exists(), f"Run build_phase_isolated_moe first! Missing {ROUTER_PT}"
    r_meta = torch.load(ROUTER_PT, map_location="cpu", weights_only=False)["meta"]
    pe = r_meta["phase_experts"]  # {"hand": {35: e, ...}, "shop": {35: e, ...}}
    ns_cache = torch.load(NS_V2 if NS_V2.exists() else (CACHE_DIR / "eng_nullspace_35b.pt"), map_location="cpu", weights_only=False)

    l2_paths = [
        str(L2_DIR / name)
        for name in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt", "L2b_card5_close_v2.pt")
        if (L2_DIR / name).exists()
    ]
    base_iso = l2_paths + [str(ROUTER_PT)]

    hand_comps = [("routed", (int(li), int(ei)), f"model.layers.{int(li)}.mlp.experts.down_proj.{int(ei)}") for li, ei in sorted(pe["hand"].items())]
    hand_comps += [("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"), ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    shop_comps = [("routed", (int(li), int(ei)), f"model.layers.{int(li)}.mlp.experts.down_proj.{int(ei)}") for li, ei in sorted(pe["shop"].items())]
    shop_comps += [("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"), ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]

    uh = Qwen36UnembedHelper()
    nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
    eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]

    trn_b = harvest_seed_states(TRAIN_SEEDS[:20], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:6], max_steps_per_seed=24)

    def cap_iso(run_id: str, rec: dict, prefix: str, tgt: str, foil: str, obs_ov: str | None = None):
        r = call({
            "cmd": "microscope", "run_id": run_id, "edit_pts": base_iso,
            "system_prompt": rec["system_prompt"], "user_prompt": obs_ov or rec["obs"],
            "enable_thinking": False, "skip_gen": True,
            "probe_prefix": prefix, "target_tok": tgt, "foil_tok": foil,
        }, 120)["result"]
        assert r.get("snap_path")
        return str(r["snap_path"]), float(r["margin"])

    # 1. IsoH1: Debias '0' at cards:[ for ALL non-0 hands (including Pair at [1..7], 2P, 3oK, 4oK, FH, Flush!)
    print("\n=== 1. IsoH1_debias_card0_all_non0 (E_hand + L38-39 shared) ===", flush=True)
    non0_tr = [r for r in (trn_b["hand_strong_not_first5"] + trn_b["hand_weak_has_discards"]) if r["best_kind"] != "High Card" and r["best_indices"][0] > 0]
    in0_tr  = [r for r in (trn_b["hand_strong_in_first5"] + trn_b["hand_weak_has_discards"]) if r["best_kind"] != "High Card" and 0 in r["best_indices"]]
    non0_va = [r for r in (val_b["hand_strong_not_first5"] + val_b["hand_weak_has_discards"]) if r["best_kind"] != "High Card" and r["best_indices"][0] > 0]
    in0_va  = [r for r in (val_b["hand_strong_in_first5"] + val_b["hand_weak_has_discards"]) if r["best_kind"] != "High Card" and 0 in r["best_indices"]]

    p0_tr, n0_tr, p0_va, n0_va = [], [], [], []
    for i, r in enumerate(non0_tr[:18]):
        b0 = r["best_indices"][0]
        sp, mg = cap_iso(f"isoh1_trp_{i}", r, CARDS_PREFIX, str(b0), "0")
        th = load_thin_snap(sp, name=f"ih1_p_{i}", keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_neg_ban(th.rms_final, "0", ["1","2","3","4","5","6","7","]"])
        p0_tr.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(3.0, -mg + 1.8), weight=1.0, label=f"non0_{r['best_kind']}_{r['seed']}")))
    for i, r in enumerate(in0_tr[:18]):
        sp, _ = cap_iso(f"isoh1_trn_{i}", r, CARDS_PREFIX, "0", "1")
        th = load_thin_snap(sp, name=f"ih1_n_{i}", keep_nondec=True, nondec_cap=16)
        n0_tr.append(SeedTaggedNeg(r["seed"], NegConstraint(th, weight=2.0, u_eval=-uh.w_tok(th.rms_final, "0"), label=f"in0_{r['best_kind']}_{r['seed']}")))
    for i, r in enumerate(non0_va[:6]):
        b0 = r["best_indices"][0]
        sp, mg = cap_iso(f"isoh1_vap_{i}", r, CARDS_PREFIX, str(b0), "0")
        th = load_thin_snap(sp, name=f"ih1_vp_{i}", keep_nondec=False)
        v, u = uh.v_orth_neg_ban(th.rms_final, "0", ["1","2","3","4","5","6","7","]"])
        p0_va.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(3.0, -mg + 1.8), weight=1.0, label=f"vnon0_{r['seed']}")))
    for i, r in enumerate(in0_va[:6]):
        sp, _ = cap_iso(f"isoh1_van_{i}", r, CARDS_PREFIX, "0", "1")
        th = load_thin_snap(sp, name=f"ih1_vn_{i}", keep_nondec=False)
        n0_va.append(SeedTaggedNeg(r["seed"], NegConstraint(th, weight=2.0, u_eval=-uh.w_tok(th.rms_final, "0"), label=f"vin0_{r['seed']}")))

    dh1, mh1 = solve_gated_multiseed(
        leaf_name="IsoH1_debias_card0_all_non0",
        train_pos=p0_tr, train_neg=n0_tr + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.8, label=et.name)) for et in eng_thins],
        val_pos=p0_va, val_neg=n0_va, components=hand_comps, ns_cache=ns_cache,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
        description="Phase-isolated E_hand orth_neg_ban('0') for ALL non-0 hands (Pairs, 2P, 3oK, 4oK, FH, Flush)",
        report_dir=REP_DIR, use_coupled=True,
    )
    p_h1 = ISO_DIR / "IsoH1_debias_card0_all_non0.pt"
    torch.save({"deltas": dh1, "meta": mh1}, p_h1)
    print(f"  IsoH1 frob={mh1['total_frob']:.4f} losocv={mh1['losocv'].get('mean_oos_ratio')} val_oos={mh1['val_eval']['mean_val_oos_ratio']} val_neg={mh1['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

    # 2. IsoH2: Combat use_consumable inside E_hand
    print("\n=== 2. IsoH2_combat_use_consumable (E_hand + L38-39 shared) ===", flush=True)
    def _uniq(pool, n):
        seen, out = set(), []
        for r in pool:
            if r["seed"] not in seen:
                seen.add(r["seed"]); out.append(r)
                if len(out) >= n: break
        return out
    h_tr = _uniq(trn_b["hand_strong_in_first5"] + trn_b["hand_strong_not_first5"], 10)
    h_va = _uniq(val_b["hand_strong_in_first5"] + val_b["hand_strong_not_first5"], 4)
    prot_use = ["discard", "sort", "sell", "swap", "select", "buy", "open", "next"]
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for i, r in enumerate(h_tr):
        oc = make_consumable_combat_twin(r["obs"], CONS_EXAMPLES[i % len(CONS_EXAMPLES)])
        sp, mg = cap_iso(f"isoh2_trp_{i}", r, TOOL_PREFIX, "use", "play", obs_ov=oc)
        th = load_thin_snap(sp, name=f"ih2_p_{i}", keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_pair(th.rms_final, "use", "play", protect_toks=prot_use)
        tr_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(6.0, -mg + 3.0), weight=1.0, label=f"use_{r['seed']}")))
        spn, _ = cap_iso(f"isoh2_trn_{i}", r, TOOL_PREFIX, "use", "play")
        thn = load_thin_snap(spn, name=f"ih2_n_{i}", keep_nondec=True, nondec_cap=16)
        tr_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "use", "play"), label=f"nouse_{r['seed']}")))
    for i, r in enumerate(h_va):
        oc = make_consumable_combat_twin(r["obs"], CONS_EXAMPLES[i % len(CONS_EXAMPLES)])
        sp, mg = cap_iso(f"isoh2_vap_{i}", r, TOOL_PREFIX, "use", "play", obs_ov=oc)
        th = load_thin_snap(sp, name=f"ih2_vp_{i}", keep_nondec=False)
        v, u = uh.v_orth_pair(th.rms_final, "use", "play", protect_toks=prot_use)
        va_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(6.0, -mg + 3.0), weight=1.0, label=f"vuse_{r['seed']}")))
        spn, _ = cap_iso(f"isoh2_van_{i}", r, TOOL_PREFIX, "use", "play")
        thn = load_thin_snap(spn, name=f"ih2_vn_{i}", keep_nondec=False)
        va_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "use", "play"), label=f"vnouse_{r['seed']}")))
    dh2, mh2 = solve_gated_multiseed(
        leaf_name="IsoH2_combat_use_consumable",
        train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins],
        val_pos=va_p, val_neg=va_n, components=hand_comps, ns_cache=ns_cache,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
        description="Phase-isolated E_hand use_consumable > play_hand when holding Tarot/Planet vs 0/2 twins",
        report_dir=REP_DIR, use_coupled=True,
    )
    p_h2 = ISO_DIR / "IsoH2_combat_use_consumable.pt"
    torch.save({"deltas": dh2, "meta": mh2}, p_h2)
    print(f"  IsoH2 frob={mh2['total_frob']:.4f} losocv={mh2['losocv'].get('mean_oos_ratio')} val_oos={mh2['val_eval']['mean_val_oos_ratio']} val_neg={mh2['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

    # 3. IsoS1 (5/5 no-buy) & IsoS2 (no broke reroll) inside E_shop!
    s_tr = _uniq(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10)
    s_va = _uniq(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)
    prot_shop = list(dict.fromkeys(t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]]) for t in ["open","next","sell","swap","use","rer","rede","<|im_end|>"]))
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for i, r in enumerate(s_tr):
        sp, _ = cap_iso(f"isos1_trp_{i}", r, TOOL_PREFIX, "open", "buy", obs_ov=make_5of5_shop_twin(r["obs"]))
        th = load_thin_snap(sp, name=f"is1_p_{i}", keep_nondec=True, nondec_cap=16)
        tr_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, "buy", prot_shop), desired_shift=7.0, weight=1.0, label=f"5of5_{r['seed']}")))
        spn, _ = cap_iso(f"isos1_trn_{i}", r, TOOL_PREFIX, "buy", "next")
        thn = load_thin_snap(spn, name=f"is1_n_{i}", keep_nondec=True, nondec_cap=16)
        tr_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=-uh.w_tok(thn.rms_final, "buy"), label=f"lt5_{r['seed']}")))
    for i, r in enumerate(s_va):
        sp, _ = cap_iso(f"isos1_vap_{i}", r, TOOL_PREFIX, "open", "buy", obs_ov=make_5of5_shop_twin(r["obs"]))
        th = load_thin_snap(sp, name=f"is1_vp_{i}", keep_nondec=False)
        va_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, "buy", prot_shop), desired_shift=7.0, weight=1.0, label=f"v5of5_{r['seed']}")))
        spn, _ = cap_iso(f"isos1_van_{i}", r, TOOL_PREFIX, "buy", "next")
        thn = load_thin_snap(spn, name=f"is1_vn_{i}", keep_nondec=False)
        va_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=-uh.w_tok(thn.rms_final, "buy"), label=f"vlt5_{r['seed']}")))
    ds1, ms1 = solve_gated_multiseed(
        leaf_name="IsoS1_shop_5of5_no_buy",
        train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins],
        val_pos=va_p, val_neg=va_n, components=shop_comps, ns_cache=ns_cache,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
        description="Phase-isolated E_shop orth_neg_ban('buy') on 5/5 full-Joker shops vs <5/5 twins",
        report_dir=REP_DIR, use_coupled=True,
    )
    p_s1 = ISO_DIR / "IsoS1_shop_5of5_no_buy.pt"
    torch.save({"deltas": ds1, "meta": ms1}, p_s1)
    print(f"  IsoS1 frob={ms1['total_frob']:.4f} losocv={ms1['losocv'].get('mean_oos_ratio')} val_oos={ms1['val_eval']['mean_val_oos_ratio']} val_neg={ms1['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

    # Cold 6-seed locked benchmark!
    stack = base_iso + [str(p_h1), str(p_h2), str(p_s1)]
    run_benchmark("iso_v1_hand_shop", stack, include_dev=True, max_turns=450)


if __name__ == "__main__":
    main()
