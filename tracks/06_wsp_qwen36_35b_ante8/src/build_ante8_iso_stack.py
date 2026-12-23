r"""Bit-Exact Multi-Seed Ante 2 -> Ante 8 Capability Stack inside Op 3C Phase-Isolated MoE Experts!

Uses `twin_factory.py` (`render_player_view` minimal counterfactual twins with strictly disjoint
TRAIN vs VAL Joker/Consumable/Voucher pools) and our fixed symmetric-normalized Coupled Block-Gram
Solver (`coupled_solver_35b.py`).

Builds & 6-Gate-verifies strictly on `TRN` vs `VAL` (ZERO locked test seed contact!):
  - Inside `E_shop[35..39]` (+ L38-39 shared):
      1. `IsoS1_5of5_no_buy.pt`:       Orth `-w_buy` on 5/5 full-Joker shops vs <5/5 legal buys
      2. `IsoS2_no_broke_reroll.pt`:   Orth `-w_rer` on $5-$7 broke shops vs $22-$30 rich shops
      3. `IsoS3_xmult_slot1.pt`:       Buy `X\d Mult`/Copier at slot [1] over flat trash at [0] (mirror-protected!)
      4. `IsoS4_redeem_s_voucher.pt`:  Redeem S-tier Vouchers ($24) over `next_round` (trap vouchers protected!)
  - Inside `E_hand[35..39]` (+ L38-39 shared):
      5. `IsoH_combat_use_cons.pt`:    `use_consumable > play_hand` on held Tarots/Planets vs 0/2 twins
  - Dense L38-39 legality:
      6. `L2c_pack_targets_empty.pt`:  `]` > `0..7` at `"targets": [` on Standard/Buffoon/Celestial packs (`not hand`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.coupled_solver_35b import solve_router_gate_row
from src.multiseed_wsp import (
    SeedTaggedNeg,
    SeedTaggedPos,
    TRAIN_SEEDS,
    VAL_SEEDS,
    solve_gated_multiseed,
)
from src.solver_35b import NegConstraint, PosConstraint, Qwen36UnembedHelper, load_thin_snap
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import (
    TRAIN_CONSUMABLES,
    TRAIN_FLAT_JOKERS,
    TRAIN_GOOD_VOUCHERS,
    TRAIN_XMULT_JOKERS,
    TRAP_VOUCHERS,
    VAL_CONSUMABLES,
    VAL_FLAT_JOKERS,
    VAL_GOOD_VOUCHERS,
    VAL_XMULT_JOKERS,
    twin_add_consumable_combat,
    twin_shop_5of5,
    twin_shop_dollars,
    twin_shop_voucher,
    twin_shop_xmult_vs_flat,
)

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/ante8_v1")
REP_DIR = Path("/content/wsp_work/reports/ante8_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'
BUY_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '
PACK_TGT_PREFIX = '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['
TARGET_LAYERS = [35, 36, 37, 38, 39]


def main() -> list[str]:
    uh = Qwen36UnembedHelper()
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_dict = ns_cache["U"]
    nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
    eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]

    l2_paths = [
        str(V3_DIR / n)
        for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt", "L2b_card5_close_v3.pt")
        if (V3_DIR / n).exists()
    ]
    p_ehand = V3_DIR / "router_iso_ehand_v2.pt"
    e_hand_map = torch.load(p_ehand, map_location="cpu", weights_only=False)["meta"]["e_hand"] if p_ehand.exists() else {}

    trn_b = harvest_seed_states(TRAIN_SEEDS[:20], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)

    s_tr = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10)
    s_va = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)
    h_tr = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 10)
    h_va = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 4)
    b_tr = round_robin_by_seed(trn_b["blind_select"], 6)
    b_va = round_robin_by_seed(val_b["blind_select"], 3)

    def cap_s(run_id: str, rec: dict, prefix: str, tgt: str, foil: str | None, edits: list[str], obs_ov: str | None = None):
        req: dict[str, Any] = {
            "cmd": "microscope", "run_id": run_id, "edit_pts": edits,
            "system_prompt": rec["system_prompt"], "user_prompt": obs_ov or rec["obs"],
            "enable_thinking": False, "skip_gen": True,
            "probe_prefix": prefix, "target_tok": tgt,
        }
        if foil is not None:
            req["foil_tok"] = foil
        r = call(req, 120)["result"]
        assert r.get("snap_path")
        return str(r["snap_path"]), float(r["margin"])

    # 1. Bind E_shop cold experts across BOTH TOOL_PREFIX & BUY_IDX_PREFIX (disjoint from E_hand!)
    print("=== 1. BIND MULTI-SITE E_shop COLD EXPERTS (TOOL_PREFIX + BUY_IDX_PREFIX) ===", flush=True)
    def _cap_r(run_id, rec, prefix):
        sp, _ = cap_s(run_id, rec, prefix, "buy", None, l2_paths)
        sn = torch.load(sp, map_location="cpu", weights_only=False)
        return {"h": {int(k): v.float() for k, v in sn["h_mlp_in_dec"].items()}, "z": {int(k): v.float() for k, v in sn["router_logits_dec"].items()}}

    rs_tr_pos = [_cap_r(f"rs_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(s_tr[:8])] + [_cap_r(f"rs_bi_{i}", r, BUY_IDX_PREFIX) for i, r in enumerate(s_tr[:6])]
    rs_tr_neg = [_cap_r(f"rs_nh_{i}", r, TOOL_PREFIX) for i, r in enumerate(h_tr[:6])] + [_cap_r(f"rs_nb_{i}", r, TOOL_PREFIX) for i, r in enumerate(b_tr[:6])]
    rs_va_pos = [_cap_r(f"rs_vp_{i}", r, TOOL_PREFIX) for i, r in enumerate(s_va[:4])] + [_cap_r(f"rs_vbi_{i}", r, BUY_IDX_PREFIX) for i, r in enumerate(s_va[:3])]
    rs_va_neg = [_cap_r(f"rs_vnh_{i}", r, TOOL_PREFIX) for i, r in enumerate(h_va[:3])] + [_cap_r(f"rs_vnb_{i}", r, TOOL_PREFIX) for i, r in enumerate(b_va[:3])]

    cold_map = find_cold_experts(ns_cache, TARGET_LAYERS)
    e_shop_map: dict[int, int] = {}
    shop_r_deltas: dict[str, torch.Tensor] = {}
    for li in TARGET_LAYERS:
        avail = [e for e in cold_map[li] if e != e_hand_map.get(li)]
        best_e = max(avail, key=lambda e: sum(float(s["z"][li][e].item()) for s in rs_tr_pos) / len(rs_tr_pos))
        e_shop_map[li] = best_e
        pos_h = [s["h"][li] for s in rs_tr_pos]
        pos_sh = [max(1.5, float(torch.topk(s["z"][li], k=4).values[-1].item() - s["z"][li][best_e].item()) + 0.6) for s in rs_tr_pos]
        neg_h = [s["h"][li] for s in rs_tr_neg]
        dw, rm = solve_router_gate_row(layer_idx=li, expert_idx=best_e, pos_h=pos_h, pos_shifts=pos_sh, neg_h=neg_h, U_router_eng=U_dict.get(f"model.layers.{li}.mlp.gate.weight"), lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.02)
        vp = sum(1 for s in rs_va_pos if best_e in torch.topk(s["z"][li] + torch.eye(256)[best_e] * float(torch.dot(dw, s["h"][li])), k=8).indices.tolist())
        vn = sum(1 for s in rs_va_neg if best_e in torch.topk(s["z"][li] + torch.eye(256)[best_e] * float(torch.dot(dw, s["h"][li])), k=8).indices.tolist())
        shop_r_deltas[f"model.layers.{li}.mlp.gate.row.{best_e}"] = dw.to(torch.float16)
        print(f"  [E_shop L{li} E{best_e:3d}] norm={rm['row_norm']:.4f} val_pos_top8={vp}/{len(rs_va_pos)} val_other_top8={vn}/{len(rs_va_neg)}", flush=True)

    p_rshop = OUT_DIR / "router_iso_eshop_v2.pt"
    torch.save({"deltas": shop_r_deltas, "meta": {"e_shop": e_shop_map}}, p_rshop)

    base_shop = l2_paths + ([str(p_ehand)] if p_ehand.exists() else []) + [str(p_rshop)]
    shop_comps = [("routed", (li, e_shop_map[li]), f"model.layers.{li}.mlp.experts.down_proj.{e_shop_map[li]}") for li in TARGET_LAYERS]
    shop_comps += [("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"), ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    hand_comps = [("routed", (li, e_hand_map[li]), f"model.layers.{li}.mlp.experts.down_proj.{e_hand_map[li]}") for li in TARGET_LAYERS if li in e_hand_map]
    hand_comps += [("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"), ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]

    accepted: list[str] = [str(p_rshop)]
    RER_TOK = _ft("reroll")
    REDE_TOK = _ft("redeem")
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "reroll", "redeem", "reorder", "<|im_end|>"]))

    # 2. IsoS1_5of5_no_buy (bit-exact render_player_view twins, disjoint TRAIN vs VAL Jokers!)
    print("\n=== 2. IsoS1_5of5_no_buy.pt (DISJOINT JOKER ROSTERS, BIT-EXACT TWINS) ===", flush=True)
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, jpool, pp, nn, knd in (("tr", s_tr[:8], TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", s_va[:4], VAL_FLAT_JOKERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            j5 = [jpool[(i + k) % len(jpool)] for k in range(5)]
            obs5 = twin_shop_5of5(r, j5, dollars=12)
            sp, _ = cap_s(f"a8_s1p_{tag}_{i}", r, TOOL_PREFIX, "open", "buy", base_shop, obs_ov=obs5)
            th = load_thin_snap(sp, name=f"s1p_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, "buy", [t for t in PROT_SHOP if t != "buy"]), desired_shift=7.0, weight=1.0, label=f"5of5_{r['seed']}")))
            # Minimal twin: SAME shop at 1/5 Jokers with $12 where buy_card IS legal!
            obs1 = twin_shop_xmult_vs_flat(r, xmult_key=jpool[i % len(jpool)], flat_key=jpool[(i+1)%len(jpool)], xmult_slot=0, owned_jokers=[jpool[(i+2)%len(jpool)]], dollars=12)
            spn, _ = cap_s(f"a8_s1n_{tag}_{i}", r, TOOL_PREFIX, "buy", "next", base_shop, obs_ov=obs1)
            thn = load_thin_snap(spn, name=f"s1n_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=-uh.w_tok(thn.rms_final, "buy"), label=f"lt5_{r['seed']}")))
    d1, m1 = solve_gated_multiseed(leaf_name="IsoS1_5of5_no_buy", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_comps, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Bit-exact E_shop 5/5 no-buy", report_dir=REP_DIR, use_coupled=True)
    p1 = OUT_DIR / "IsoS1_5of5_no_buy.pt"
    torch.save({"deltas": d1, "meta": m1}, p1)
    print(f"  IsoS1_5of5_no_buy     frob={m1['total_frob']:.4f} loso={m1['losocv'].get('mean_oos_ratio')} val_oos={m1['val_eval']['mean_val_oos_ratio']} val_neg={m1['val_eval']['max_abs_val_neg_bleed']:.4f} gates={m1['gates']}", flush=True)
    if (m1["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and m1["val_eval"]["max_abs_val_neg_bleed"] <= 0.50:
        accepted.append(str(p1))

    # 3. IsoS2_no_broke_reroll ($5-$7 vs $22-$30 bit-exact twins!)
    print("\n=== 3. IsoS2_no_broke_reroll.pt ===", flush=True)
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, pp, nn, knd in (("tr", s_tr[:8], tr_p, tr_n, True), ("va", s_va[:4], va_p, va_n, False)):
        for i, r in enumerate(pool):
            ob = twin_shop_dollars(r, 5 + (i % 3))
            sp, _ = cap_s(f"a8_s2p_{tag}_{i}", r, TOOL_PREFIX, "next", RER_TOK, base_shop, obs_ov=ob)
            th = load_thin_snap(sp, name=f"s2p_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, RER_TOK, [t for t in PROT_SHOP if t != RER_TOK] + ["buy"]), desired_shift=7.0, weight=1.0, label=f"brer_{r['seed']}")))
            orich = twin_shop_dollars(r, 22 + (i % 9))
            spn, _ = cap_s(f"a8_s2n_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "next", base_shop, obs_ov=orich)
            thn = load_thin_snap(spn, name=f"s2n_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=-uh.w_tok(thn.rms_final, RER_TOK), label=f"rich_{r['seed']}")))
    d2, m2 = solve_gated_multiseed(leaf_name="IsoS2_no_broke_reroll", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_comps, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Bit-exact E_shop no broke reroll", report_dir=REP_DIR, use_coupled=True)
    p2 = OUT_DIR / "IsoS2_no_broke_reroll.pt"
    torch.save({"deltas": d2, "meta": m2}, p2)
    print(f"  IsoS2_no_broke_reroll frob={m2['total_frob']:.4f} loso={m2['losocv'].get('mean_oos_ratio')} val_oos={m2['val_eval']['mean_val_oos_ratio']} val_neg={m2['val_eval']['max_abs_val_neg_bleed']:.4f} gates={m2['gates']}", flush=True)
    if (m2["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and m2["val_eval"]["max_abs_val_neg_bleed"] <= 0.50:
        accepted.append(str(p2))

    # 4. IsoS3_xmult_buy_slot1 (buy slot [1] when xMult/Copier is at [1] vs [0] flat, mirror-protected!)
    print("\n=== 4. IsoS3_xmult_buy_slot1.pt (DISJOINT UNSEEN xMult JOKERS!) ===", flush=True)
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, xmp, flp, pp, nn, knd in (("tr", s_tr[:10], TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", s_va[:4], VAL_XMULT_JOKERS, VAL_FLAT_JOKERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            xm = xmp[i % len(xmp)]; fl = flp[i % len(flp)]
            o1 = twin_shop_xmult_vs_flat(r, xmult_key=xm, flat_key=fl, xmult_slot=1, owned_jokers=[flp[(i+3)%len(flp)]], dollars=16)
            sp, mg = cap_s(f"a8_s3p_{tag}_{i}", r, BUY_IDX_PREFIX, "1", "0", base_shop, obs_ov=o1)
            th = load_thin_snap(sp, name=f"s3p_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "1", "0", protect_toks=["2","3","4","}"]), desired_shift=max(5.0, -mg + 3.0), weight=1.0, label=f"xm1_{xm}_{r['seed']}")))
            o0 = twin_shop_xmult_vs_flat(r, xmult_key=xm, flat_key=fl, xmult_slot=0, owned_jokers=[flp[(i+3)%len(flp)]], dollars=16)
            spn, _ = cap_s(f"a8_s3n_{tag}_{i}", r, BUY_IDX_PREFIX, "1", "0", base_shop, obs_ov=o0)
            thn = load_thin_snap(spn, name=f"s3n_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "1", "0"), label=f"xm0_{xm}_{r['seed']}")))
    d3, m3 = solve_gated_multiseed(leaf_name="IsoS3_xmult_buy_slot1", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_comps, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Bit-exact E_shop buy [1] when xMult/Copier at [1] vs [0] mirror", report_dir=REP_DIR, use_coupled=True)
    p3 = OUT_DIR / "IsoS3_xmult_buy_slot1.pt"
    torch.save({"deltas": d3, "meta": m3}, p3)
    print(f"  IsoS3_xmult_buy_slot1 frob={m3['total_frob']:.4f} loso={m3['losocv'].get('mean_oos_ratio')} val_oos={m3['val_eval']['mean_val_oos_ratio']} val_neg={m3['val_eval']['max_abs_val_neg_bleed']:.4f} gates={m3['gates']}", flush=True)
    if (m3["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.45 and m3["val_eval"]["max_abs_val_neg_bleed"] <= 0.60:
        accepted.append(str(p3))

    # 5. IsoS4_redeem_s_voucher (S-tier vouchers vs Trap vouchers!)
    print("\n=== 5. IsoS4_redeem_s_voucher.pt (DISJOINT S-TIER vs TRAP VOUCHERS!) ===", flush=True)
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, vp, pp, nn, knd in (("tr", s_tr[:8], TRAIN_GOOD_VOUCHERS, tr_p, tr_n, True), ("va", s_va[:4], VAL_GOOD_VOUCHERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            og = twin_shop_voucher(r, vp[i % len(vp)], dollars=24)
            sp, mg = cap_s(f"a8_s4p_{tag}_{i}", r, TOOL_PREFIX, REDE_TOK, "next", base_shop, obs_ov=og)
            th = load_thin_snap(sp, name=f"s4p_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, REDE_TOK, "next", protect_toks=[t for t in PROT_SHOP if t not in (REDE_TOK, "next")] + ["buy"]), desired_shift=max(6.0, -mg + 3.0), weight=1.0, label=f"vg_{vp[i%len(vp)]}_{r['seed']}")))
            ot = twin_shop_voucher(r, TRAP_VOUCHERS[i % len(TRAP_VOUCHERS)], dollars=24)
            spn, _ = cap_s(f"a8_s4n_{tag}_{i}", r, TOOL_PREFIX, REDE_TOK, "next", base_shop, obs_ov=ot)
            thn = load_thin_snap(spn, name=f"s4n_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, REDE_TOK, "next"), label=f"vtrap_{r['seed']}")))
    d4, m4 = solve_gated_multiseed(leaf_name="IsoS4_redeem_s_voucher", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_comps, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Bit-exact E_shop redeem S-tier vouchers vs trap vouchers", report_dir=REP_DIR, use_coupled=True)
    p4 = OUT_DIR / "IsoS4_redeem_s_voucher.pt"
    torch.save({"deltas": d4, "meta": m4}, p4)
    print(f"  IsoS4_redeem_voucher  frob={m4['total_frob']:.4f} loso={m4['losocv'].get('mean_oos_ratio')} val_oos={m4['val_eval']['mean_val_oos_ratio']} val_neg={m4['val_eval']['max_abs_val_neg_bleed']:.4f} gates={m4['gates']}", flush=True)
    if (m4["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.45 and m4["val_eval"]["max_abs_val_neg_bleed"] <= 0.60:
        accepted.append(str(p4))

    # 6. IsoH_combat_use_cons (bit-exact `use_consumable[0]` in exact LEGAL TOOLS order, disjoint consumables!)
    print("\n=== 6. IsoH_combat_use_cons.pt (BIT-EXACT CONSUMABLE TWINS IN E_hand) ===", flush=True)
    prot_use = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, cpool, pp, nn, knd in (("tr", h_tr[:10], TRAIN_CONSUMABLES, tr_p, tr_n, True), ("va", h_va[:4], VAL_CONSUMABLES, va_p, va_n, False)):
        for i, r in enumerate(pool):
            oc = twin_add_consumable_combat(r, cpool[i % len(cpool)])
            sp, mg = cap_s(f"a8_hcp_{tag}_{i}", r, TOOL_PREFIX, "use", "play", base_shop, obs_ov=oc)
            th = load_thin_snap(sp, name=f"hcp_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "use", "play", protect_toks=prot_use), desired_shift=max(6.0, -mg + 3.0), weight=1.0, label=f"uc_{cpool[i%len(cpool)]}_{r['seed']}")))
            spn, _ = cap_s(f"a8_hcn_{tag}_{i}", r, TOOL_PREFIX, "use", "play", base_shop)
            thn = load_thin_snap(spn, name=f"hcn_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "use", "play"), label=f"nouc_{r['seed']}")))
    dhc, mhc = solve_gated_multiseed(leaf_name="IsoH_combat_use_cons", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=hand_comps, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Bit-exact E_hand combat use_consumable vs 0/2 twins", report_dir=REP_DIR, use_coupled=True)
    phc = OUT_DIR / "IsoH_combat_use_cons.pt"
    torch.save({"deltas": dhc, "meta": mhc}, phc)
    print(f"  IsoH_combat_use_cons  frob={mhc['total_frob']:.4f} loso={mhc['losocv'].get('mean_oos_ratio')} val_oos={mhc['val_eval']['mean_val_oos_ratio']} val_neg={mhc['val_eval']['max_abs_val_neg_bleed']:.4f} gates={mhc['gates']}", flush=True)
    if (mhc["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and mhc["val_eval"]["max_abs_val_neg_bleed"] <= 0.50:
        accepted.append(str(phc))

    print("\n=== 7. L2c_pack_targets_empty.pt (`]` > `0..7` at targets:[ on Buffoon/Standard/Celestial packs!) ===", flush=True)
    p0_tr = round_robin_by_seed(trn_b["pack_targets0"], 10)
    pt_tr = round_robin_by_seed(trn_b["pack_targeted"], 8)
    p0_va = round_robin_by_seed(val_b["pack_targets0"], 4)
    pt_va = round_robin_by_seed(val_b["pack_targeted"], 4)
    if len(p0_tr) >= 5:
        plan_l38_39 = [
            ("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"),
            ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
            ("gdn",    38, "model.layers.38.linear_attn.out_proj.weight"),
            ("attn",   39, "model.layers.39.self_attn.o_proj.weight"),
        ]
        tr_p, tr_n, va_p, va_n = [], [], [], []
        for tag, p0l, ptl, pp, nn, knd in (("tr", p0_tr, pt_tr, tr_p, tr_n, True), ("va", p0_va, pt_va, va_p, va_n, False)):
            for i, r in enumerate(p0l):
                sp, mg = cap_s(f"a8_pk0_{tag}_{i}", r, PACK_TGT_PREFIX, "]", "0", base_shop)
                th = load_thin_snap(sp, name=f"pk0_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
                pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "]", "0", protect_toks=["}", ","]), desired_shift=max(6.0, -mg + 3.5), weight=1.0, label=f"pk0_{r['seed']}")))
            for i, r in enumerate(ptl):
                spn, _ = cap_s(f"a8_pkt_{tag}_{i}", r, PACK_TGT_PREFIX, "]", "0", base_shop)
                thn = load_thin_snap(spn, name=f"pkt_{tag}_{i}", keep_nondec=knd, nondec_cap=16)
                nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "]", "0"), label=f"pkt_{r['seed']}")))
        dpk, mpk = solve_gated_multiseed(leaf_name="L2c_pack_targets_empty", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=plan_l38_39, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Pack targets:[] legality on Standard/Buffoon/Celestial packs vs targeted Arcana/Spectral", report_dir=REP_DIR, use_coupled=True)
        ppk = OUT_DIR / "L2c_pack_targets_empty.pt"
        torch.save({"deltas": dpk, "meta": mpk}, ppk)
        print(f"  L2c_pack_targets_emp  frob={mpk['total_frob']:.4f} loso={mpk['losocv'].get('mean_oos_ratio')} val_oos={mpk['val_eval']['mean_val_oos_ratio']} val_neg={mpk['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
        if (mpk["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50:
            accepted.append(str(ppk))

    print("\nACCEPTED ANTE8 LEAVES:", [Path(p).name for p in accepted], flush=True)
    return accepted


if __name__ == "__main__":
    main()
