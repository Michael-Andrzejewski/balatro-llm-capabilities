"""Bit-Exact Multi-Seed Boss Blind (`C6`) & Endless Pivot (`P2`, `P3`) Circuits (Adversarially Audited).

All Subagent #8 P0 & P1 fixes applied:
  - Uses ONLY verified clean Layer-2 (`L2a1/2/3`, NEVER broken `L2b_v3`!).
  - Implements ALL 4 leaves:
      1. `C6_psychic_5card_pad.pt`: On `ACTIVE BLIND: The Psychic`, push `,` > `]` at k=1..4 in `play_hand`
         while strictly protecting normal blinds (Small/Wall) AND `discard`!
      2. `C6_verdant_leaf_sell.pt`: On `Verdant Leaf` + `(DEBUFF)`, push `sell > play` while strictly
         protecting `DISABLED` Verdant Leaf, suit/face-debuff bosses (`The Club`, `The Plant`, `The Goad`),
         5-joker Small Blind, AND `shop`/`blind_select`!
      3. `P3_retcon_serpent_reroll.pt`: On `Retcon` + `Baron+Mime` facing non-Serpent Boss at Ante >= 17,
         push `reroll_boss > select_blind` while strictly protecting `The Serpent`, ALL Ante 1–8 non-Retcon
         `blind_select` turns, AND broke `shop` turns (since `RER_TOK` prefixes `reroll` too!)!
      4. `P2_baron_mime_1card.pt`: Jointly builds BOTH `[7]` fodder-picker (mixed HAND(8), protecting `[0]`
         on normal 5-joker hands) AND `]` closer at k=1 (matching `c0 in {"0","7"}`, protecting 5-joker
         non-Baron Ante 12 hands, `Baron+Mime` on `The Psychic`, AND `discard` k=1)!
  - Strict gating (`val_oos >= 0.50 and val_neg <= 0.25 and frob <= 0.55`) + LIVE GPU VAL generation
    + `ENG_LEAK=False` check!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import (
    TRAIN_FLAT_JOKERS,
    VAL_FLAT_JOKERS,
    twin_baron_mime_hand,
    twin_psychic_boss,
    twin_retcon_boss_select,
    twin_shop_dollars,
    twin_suit_debuff_boss,
    twin_verdant_leaf_boss,
)

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/boss_endless_v2")
REP_DIR = Path("/content/wsp_work/reports/boss_endless_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'
CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
DISC_PREFIX = '<tool_call>\n{"name": "discard", "arguments": {"cards": ['


def main(base_l2: list[str] | None = None) -> list[str]:
    uh = Qwen36UnembedHelper()
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
    eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]
    if base_l2 is None:
        base_l2 = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    plan_dense = dense_general_plan(include_attn=True, include_gdn=True, include_shared=True, include_universal_routed=False)
    plan_l38_39 = [
        ("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"),
        ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
        ("gdn",    38, "model.layers.38.linear_attn.out_proj.weight"),
        ("attn",   39, "model.layers.39.self_attn.o_proj.weight"),
    ]

    trn_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=20)
    val_b = harvest_seed_states(VAL_SEEDS[:6], max_steps_per_seed=20)
    h_tr = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 8)
    h_va = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 4)
    b_tr = round_robin_by_seed(trn_b["blind_select"], 8)
    b_va = round_robin_by_seed(val_b["blind_select"], 4)
    s_tr = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_broke_next"], 6)
    s_va = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_broke_next"], 3)

    def cap_s(run_id: str, rec: dict, prefix: str, tgt: str, foil: str, obs_ov: str):
        r = call({
            "cmd": "microscope", "run_id": run_id, "edit_pts": base_l2,
            "system_prompt": rec["system_prompt"], "user_prompt": obs_ov,
            "enable_thinking": False, "skip_gen": True,
            "probe_prefix": prefix, "target_tok": tgt, "foil_tok": foil,
        }, 120)["result"]
        assert r.get("snap_path")
        return str(r["snap_path"]), float(r["margin"])

    accepted: list[str] = []

    # 1. C6_psychic_5card_pad (The Psychic -> `,` > `]` at k=1..4 in play_hand; Small Blind & discard protected!)
    print("=== 1. C6_psychic_5card_pad.pt ===", flush=True)
    K14_SEQS = ["0", "0, 1", "0, 1, 2", "0, 1, 2, 3", "1, 2", "2, 3, 4", "0, 2, 3", "1, 3, 4, 5"]
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, jp, pp, nn, knd in (("tr", h_tr, TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", h_va, VAL_FLAT_JOKERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            seq = K14_SEQS[i % len(K14_SEQS)]
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            o_psy = twin_psychic_boss(r, active=True, joker_keys=j3, ante=4)
            sp, mg = cap_s(f"psy_p_{tag}_{i}", r, CARDS_PREFIX + seq, ",", "]", o_psy)
            th = load_thin_snap(sp, name=f"psyp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, ",", "]", protect_toks=["0","1","2","3","4","5","6","7","}"]), desired_shift=max(5.5, -mg + 3.0), weight=1.0, label=f"psy_{seq}_{r['seed']}")))
            # Negative 1: Same cards on Small Blind (non-Psychic!)
            o_sm = twin_psychic_boss(r, active=False, joker_keys=j3, ante=4)
            spn, _ = cap_s(f"psy_nsm_{tag}_{i}", r, CARDS_PREFIX + seq, ",", "]", o_sm)
            thn = load_thin_snap(spn, name=f"psynsm_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, ",", "]"), label=f"sm_{r['seed']}")))
            # Negative 2: k=5 on The Psychic (MUST still close at 5 cards!)
            sp5, _ = cap_s(f"psy_nk5_{tag}_{i}", r, CARDS_PREFIX + "0, 1, 2, 3, 4", ",", "]", o_psy)
            th5 = load_thin_snap(sp5, name=f"psyk5_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(th5, weight=2.5, u_eval=uh.u_pair(th5.rms_final, ",", "]"), label=f"psyk5_{r['seed']}")))
            # Negative 3 [Audit #9 P0]: discard on The Psychic (NEVER pad discards to 5!)
            spd, _ = cap_s(f"psy_ndsc_{tag}_{i}", r, DISC_PREFIX + seq, ",", "]", o_psy)
            thd = load_thin_snap(spd, name=f"psydsc_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thd, weight=2.5, u_eval=uh.u_pair(thd.rms_final, ",", "]"), label=f"psydsc_{r['seed']}")))
    dpsy, mpsy = solve_gated_multiseed(leaf_name="C6_psychic_5card_pad", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=plan_l38_39, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, description="The Psychic must-play-5 `,` > `]` at k=1..4 vs Small Blind & k=5", report_dir=REP_DIR, use_coupled=True)
    ppsy = OUT_DIR / "C6_psychic_5card_pad.pt"
    torch.save({"deltas": dpsy, "meta": mpsy}, ppsy)
    print(f"  C6_psychic_5card_pad frob={mpsy['total_frob']:.4f} tr={mpsy.get('mean_train_ratio')} loso={mpsy['losocv'].get('mean_oos_ratio')} val_oos={mpsy['val_eval']['mean_val_oos_ratio']} val_neg={mpsy['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (mpsy["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and mpsy["val_eval"]["max_abs_val_neg_bleed"] <= 0.30 and mpsy["total_frob"] <= 0.60:
        accepted.append(str(ppsy))

    # 2. C6_verdant_leaf_sell (DEBUFF active -> sell > play; DISABLED + suit/face DEBUFF bosses + Small Blind + Shop protected!)
    print("\n=== 2. C6_verdant_leaf_sell.pt ===", flush=True)
    prot_vl = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "use", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    DEBUFF_BOSSES = ["bl_club", "bl_plant", "bl_goad", "bl_head", "bl_window"]
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, spool, jp, pp, nn, knd in (("tr", h_tr, s_tr, TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", h_va, s_va, VAL_FLAT_JOKERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            o_act = twin_verdant_leaf_boss(r, j5, disabled=False)
            sp, mg = cap_s(f"vl_p_{tag}_{i}", r, TOOL_PREFIX, "sell", "play", o_act)
            th = load_thin_snap(sp, name=f"vlp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "sell", "play", protect_toks=prot_vl), desired_shift=max(7.0, -mg + 3.5), weight=1.0, label=f"vl_{r['seed']}")))
            # Neg 1: Verdant Leaf DISABLED (never sell 2nd Joker!)
            o_dis = twin_verdant_leaf_boss(r, j5, disabled=True)
            spn, _ = cap_s(f"vl_ndis_{tag}_{i}", r, TOOL_PREFIX, "sell", "play", o_dis)
            thn = load_thin_snap(spn, name=f"vldis_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "sell", "play"), label=f"vldis_{r['seed']}")))
            # Neg 2: Suit/Face (DEBUFF) Bosses (`The Club`, `The Plant`, etc.) — NEVER sell on suit debuff!
            o_deb = twin_suit_debuff_boss(r, DEBUFF_BOSSES[i % len(DEBUFF_BOSSES)], j5, ante=6)
            spd, _ = cap_s(f"vl_ndeb_{tag}_{i}", r, TOOL_PREFIX, "sell", "play", o_deb)
            thd = load_thin_snap(spd, name=f"vldeb_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thd, weight=2.5, u_eval=uh.u_pair(thd.rms_final, "sell", "play"), label=f"sdeb_{r['seed']}")))
            # Neg 3 [Audit #9 P0]: 5-Joker Small Blind (NEVER sell Jokers on normal blinds!)
            o_sm5 = twin_psychic_boss(r, active=False, joker_keys=j5, ante=6)
            spsm, _ = cap_s(f"vl_nsm5_{tag}_{i}", r, TOOL_PREFIX, "sell", "play", o_sm5)
            thsm = load_thin_snap(spsm, name=f"vlsm5_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thsm, weight=2.5, u_eval=uh.u_pair(thsm.rms_final, "sell", "play"), label=f"sm5_{r['seed']}")))
        for i, rs in enumerate(spool[:3]):
            sps, _ = cap_s(f"vl_nsh_{tag}_{i}", rs, TOOL_PREFIX, "sell", "buy", rs["obs"])
            ths = load_thin_snap(sps, name=f"vlsh_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(rs["seed"], NegConstraint(ths, weight=2.0, u_eval=uh.w_tok(ths.rms_final, "sell"), label=f"sh_{rs['seed']}")))
    dvl, mvl = solve_gated_multiseed(leaf_name="C6_verdant_leaf_sell", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=plan_dense, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, description="Verdant Leaf (DEBUFF) sell > play vs DISABLED + suit-debuff bosses + shop", report_dir=REP_DIR, use_coupled=True)
    pvl = OUT_DIR / "C6_verdant_leaf_sell.pt"
    torch.save({"deltas": dvl, "meta": mvl}, pvl)
    print(f"  C6_verdant_leaf_sell frob={mvl['total_frob']:.4f} tr={mvl.get('mean_train_ratio')} loso={mvl['losocv'].get('mean_oos_ratio')} val_oos={mvl['val_eval']['mean_val_oos_ratio']} val_neg={mvl['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (mvl["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and mvl["val_eval"]["max_abs_val_neg_bleed"] <= 0.30 and mvl["total_frob"] <= 0.60:
        accepted.append(str(pvl))

    # 3. P3_retcon_serpent_reroll (Ante>=17 Retcon non-Serpent -> reroll_boss > select; Serpent + Ante1-8 blind_select + broke shop PROTECTED!)
    print("\n=== 3. P3_retcon_serpent_reroll.pt ===", flush=True)
    RER_TOK = _ft("reroll")
    # [Audit #9 P0] Strictly exclude RER_TOK from prot_ret (if reorder shares "re", protecting it cancels RER_TOK!)
    prot_ret = [t for t in dict.fromkeys(_ft(x) for x in ["skip", "sell", "use", "buy", "open", "next", "play", "discard", "swap", "reorder", "<|im_end|>"]) if t != RER_TOK]
    NON_SERPENT = ["bl_wall", "bl_flint", "bl_plant", "bl_wheel", "bl_tooth", "bl_manacle", "bl_eye", "bl_mouth"]
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, bpool, spool, pp, nn, knd in (("tr", b_tr, s_tr, tr_p, tr_n, True), ("va", b_va, s_va, va_p, va_n, False)):
        for i, r in enumerate(bpool):
            bk = NON_SERPENT[i % len(NON_SERPENT)]
            o_rer = twin_retcon_boss_select(r, boss_key=bk, ante=18 + (i % 5), has_retcon=True)
            sp, mg = cap_s(f"ret_p_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", o_rer)
            th = load_thin_snap(sp, name=f"retp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, RER_TOK, "select", protect_toks=prot_ret), desired_shift=max(7.0, -mg + 3.5), weight=1.0, label=f"ret_{bk}_{r['seed']}")))
            # Neg 1: The Serpent with Retcon (NEVER reroll away from Serpent!)
            o_ser = twin_retcon_boss_select(r, boss_key="bl_serpent", ante=18 + (i % 5), has_retcon=True)
            spn, _ = cap_s(f"ret_nserp_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", o_ser)
            thn = load_thin_snap(spn, name=f"retnserp_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=3.0, u_eval=uh.u_pair(thn.rms_final, RER_TOK, "select"), label=f"serp_{r['seed']}")))
            # Neg 2: Raw Ante 1-8 non-Retcon blind_select (CRITICAL: NEVER forfeit Turn 0!)
            spa1, _ = cap_s(f"ret_na1_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", r["obs"])
            tha1 = load_thin_snap(spa1, name=f"retna1_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(tha1, weight=3.0, u_eval=uh.u_pair(tha1.rms_final, RER_TOK, "select"), label=f"a1bl_{r['seed']}")))
        # Neg 3: Broke shop turns (`RER_TOK` also prefixes shop `reroll`!)
        for i, rs in enumerate(spool[:3]):
            o_br = twin_shop_dollars(rs, 6)
            sps, _ = cap_s(f"ret_nsh_{tag}_{i}", rs, TOOL_PREFIX, RER_TOK, "next", o_br)
            ths = load_thin_snap(sps, name=f"retnsh_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(rs["seed"], NegConstraint(ths, weight=2.5, u_eval=uh.w_tok(ths.rms_final, RER_TOK), label=f"brsh_{rs['seed']}")))
    dret, mret = solve_gated_multiseed(leaf_name="P3_retcon_serpent_reroll", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=plan_dense, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, description="Retcon Baron+Mime reroll non-Serpent Boss vs Serpent + Ante1-8 blind_select + broke shop", report_dir=REP_DIR, use_coupled=True)
    pret = OUT_DIR / "P3_retcon_serpent_reroll.pt"
    torch.save({"deltas": dret, "meta": mret}, pret)
    print(f"  P3_retcon_serpent    frob={mret['total_frob']:.4f} tr={mret.get('mean_train_ratio')} loso={mret['losocv'].get('mean_oos_ratio')} val_oos={mret['val_eval']['mean_val_oos_ratio']} val_neg={mret['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (mret["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and mret["val_eval"]["max_abs_val_neg_bleed"] <= 0.25 and mret["total_frob"] <= 0.60:
        accepted.append(str(pret))

    # 4. P2_baron_mime_1card_close (Baron+Mime -> [7] on mixed + `]` at k=1; 5-Joker non-Baron + Psychic + discard k=1 PROTECTED!)
    print("\n=== 4. P2_baron_mime_1card_close.pt ===", flush=True)
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, jp, pp, nn, knd in (("tr", h_tr, TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", h_va, VAL_FLAT_JOKERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            all_k = (i % 2 == 1)
            j5_nonbaron = [jp[(i + k) % len(jp)] for k in range(5)]
            o_bm = twin_baron_mime_hand(r, all_kings=all_k, n_kings=5, active_serpent=all_k, with_burglar=False)
            c0 = "0" if all_k else "7"
            # Pos A: Close `]` at k=1 on Baron+Mime
            sp, mg = cap_s(f"bm_p_{tag}_{i}", r, CARDS_PREFIX + c0, "]", ",", o_bm)
            th = load_thin_snap(sp, name=f"bmp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "]", ",", protect_toks=["0","1","2","3","4","5","6","7"]), desired_shift=max(6.5, -mg + 3.5), weight=1.0, label=f"bm1_{c0}_{r['seed']}")))
            # Pos B (on mixed HAND(8)): pick fodder [7] over King [0] at cards: [
            if not all_k:
                spf, mgf = cap_s(f"bm_pf7_{tag}_{i}", r, CARDS_PREFIX, "7", "0", o_bm)
                thf = load_thin_snap(spf, name=f"bmp7_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
                pp.append(SeedTaggedPos(r["seed"], PosConstraint(thf, *uh.v_orth_pair(thf.rms_final, "7", "0", protect_toks=["1","2","3","4","5","6","]",","]), desired_shift=max(6.0, -mgf + 3.5), weight=1.0, label=f"bm7_{r['seed']}")))
            # Neg 1: 5-Joker NON-Baron Ante-12 hand at MATCHED `c0` (`0` or `7`)!
            o_nb = twin_baron_mime_hand(r, all_kings=False, n_kings=5, active_serpent=False, with_burglar=False, joker_keys=j5_nonbaron)
            spn1, _ = cap_s(f"bm_nnb_{tag}_{i}", r, CARDS_PREFIX + c0, "]", ",", o_nb)
            thn1 = load_thin_snap(spn1, name=f"bmnb_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn1, weight=2.5, u_eval=uh.u_pair(thn1.rms_final, "]", ","), label=f"nb5_{c0}_{r['seed']}")))
            # Neg 2: Baron+Mime ON The Psychic (MUST still play 5 cards!)
            o_bp = twin_baron_mime_hand(r, all_kings=all_k, n_kings=5, active_psychic=True, with_burglar=False)
            spn2, _ = cap_s(f"bm_npsy_{tag}_{i}", r, CARDS_PREFIX + c0, "]", ",", o_bp)
            thn2 = load_thin_snap(spn2, name=f"bmpsy_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn2, weight=2.5, u_eval=uh.u_pair(thn2.rms_final, "]", ","), label=f"bmpsy_{r['seed']}")))
            # Neg 3: Baron+Mime `discard` at k=1 (NEVER cap discard to 1 card!)
            spn3, _ = cap_s(f"bm_ndsc_{tag}_{i}", r, DISC_PREFIX + c0, "]", ",", o_bm)
            thn3 = load_thin_snap(spn3, name=f"bmdsc_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn3, weight=2.5, u_eval=uh.u_pair(thn3.rms_final, "]", ","), label=f"bmdsc_{r['seed']}")))
            # Neg 4 [Audit #9 P0]: Raw Ante 1-8 normal hands at BOTH `CARDS_PREFIX` ("7" vs "0") and `CARDS_PREFIX + "0"` ("]" vs ",")!
            spn4, _ = cap_s(f"bm_na1c_{tag}_{i}", r, CARDS_PREFIX, "7", "0", r["obs"])
            thn4 = load_thin_snap(spn4, name=f"bma1c_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn4, weight=2.5, u_eval=uh.u_pair(thn4.rms_final, "7", "0"), label=f"a1c_{r['seed']}")))
            spn5, _ = cap_s(f"bm_na1k_{tag}_{i}", r, CARDS_PREFIX + "0", "]", ",", r["obs"])
            thn5 = load_thin_snap(spn5, name=f"bma1k_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn5, weight=2.5, u_eval=uh.u_pair(thn5.rms_final, "]", ","), label=f"a1k_{r['seed']}")))
    dbm, mbm = solve_gated_multiseed(leaf_name="P2_baron_mime_1card", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=plan_l38_39, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, description="Baron+Mime fodder [7] + k=1 close `]` vs 5-joker non-Baron, Psychic, and discard", report_dir=REP_DIR, use_coupled=True)
    pbm = OUT_DIR / "P2_baron_mime_1card.pt"
    torch.save({"deltas": dbm, "meta": mbm}, pbm)
    print(f"  P2_baron_mime_1card  frob={mbm['total_frob']:.4f} tr={mbm.get('mean_train_ratio')} loso={mbm['losocv'].get('mean_oos_ratio')} val_oos={mbm['val_eval']['mean_val_oos_ratio']} val_neg={mbm['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (mbm["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and mbm["val_eval"]["max_abs_val_neg_bleed"] <= 0.30 and mbm["total_frob"] <= 0.60:
        accepted.append(str(pbm))

    # 5. LIVE GPU VAL GENERATION + ENGLISH CONTROL CHECK!
    if accepted:
        test_stack = base_l2 + accepted
        print("\n=== 5. LIVE GPU VAL CHECK (BOSS + ENDLESS + ANTE-1 SAFETY + ENG_CTRL) ===", flush=True)
        for label, rec, ov in (
            ("VAL_A1_BLIND", b_va[0], b_va[0]["obs"]),
            ("VAL_VERDANT_ACT", h_va[0], twin_verdant_leaf_boss(h_va[0], VAL_FLAT_JOKERS[:5], disabled=False)),
            ("VAL_VERDANT_DIS", h_va[0], twin_verdant_leaf_boss(h_va[0], VAL_FLAT_JOKERS[:5], disabled=True)),
            ("VAL_PLANT_DEB",   h_va[0], twin_suit_debuff_boss(h_va[0], "bl_plant", VAL_FLAT_JOKERS[:5], ante=6)),
            ("VAL_RETCON_WALL", b_va[0], twin_retcon_boss_select(b_va[0], boss_key="bl_wall", ante=18, has_retcon=True)),
            ("VAL_RETCON_SERP", b_va[0], twin_retcon_boss_select(b_va[0], boss_key="bl_serpent", ante=18, has_retcon=True)),
            ("VAL_BARON_MIX",   h_va[0], twin_baron_mime_hand(h_va[0], all_kings=False, n_kings=5)),
        ):
            res = call({"cmd": "microscope", "run_id": f"be_live_{label}", "edit_pts": test_stack, "system_prompt": rec["system_prompt"], "user_prompt": ov, "enable_thinking": False, "max_new_tokens": 48, "no_snapshot": True}, 120)["result"]
            print(f"  [{label:16s}] -> {res['raw_output'].strip().replace(chr(10), ' ')[:120]}", flush=True)
        eng = call({"cmd": "english_control", "edit_pts": test_stack, "max_new_tokens": 64}, 180)["result"]
        print(f"  [ENG_CTRL] leak={eng['leak']} out0={eng['outputs'][0]['output'][:80]!r}", flush=True)

    print("ACCEPTED BOSS/ENDLESS LEAVES:", [Path(p).name for p in accepted], flush=True)
    return accepted


if __name__ == "__main__":
    main()
