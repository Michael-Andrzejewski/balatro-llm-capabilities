"""Cycle 57 Module: `Best move:` 4-Verb Shop Scratchpad + Loop-Proof `5/5` xMult Upgrade Swap + High-Card Discard `[3..7]`!

Designed from Subagent #7's blueprint + Subagent #8's pre-flight audit:
  1. `S_shop_best_move.pt`: Single Joint Coupled 4-step scratchpad strictly inside pure `E_shop`:
     `tok0 -> "Best" -> " move" -> (clause) -> "\n" -> "<tool_call>"`
     with explicit **decimal-period negatives** (`X1.`, `X0.25`, `X0.`) so shop tooltips never cut off mid-number!
  2. `IsoS3_5of5_swap_for_xmult.pt`: At `"Best move:"` on `JOKERS (5/5)` holding >=2 flat Jokers in varied
     slots (`[2,3,4]` with `Blueprint`/`Hologram` at `[0,1]`) + affordable `X\\d Mult`/`Retrigger`/`Copies` in
     shop, push `" Sell"` over `" Next"`/`" Buy"` so Qwen names the weak flat Joker (NEVER selling Blueprint `[0]`!),
     protected by ALL 4 anti-loop negatives:
       (i)   1-step post-sell `4/5` twin (anti-double-sell!)
       (ii)  `5/5` flat-only shop twin (anti-churn!)
       (iii) `5/5` all-endgame owned twin (anti-self-sabotage!)
       (iv)  `5/5` broke `$1` twin (anti-pointless-sell!)
     Verified via a **3-turn live held-out VAL state-machine test** (`5/5 -> sell [3]/[4] -> 4/5 -> buy xMult -> 5/5 -> next_round`)!
  3. `IsoH2_disc_hc_start3.pt`: Inside pure `E_hand`, when live clause is `Best hand: High Card...` and tool
     is `discard`, push `'3'` over `'0'` at `cards: [` so Qwen discards low junk `[3,4,5,6,7]` and KEEPS its
     high cards `A, K, Q` (`[0,1,2]`), strictly protecting `play_hand [0]` AND `Best hand: Pair of...` discards!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.build_c56_shop_brain_and_upgrades import cut_shop_clause, twin_shop_5of5_swap_scenario
from src.call_worker import call
from src.human_balatro_env import parse_tool_call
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
    TRAIN_FLAT_JOKERS,
    TRAIN_XMULT_JOKERS,
    VAL_FLAT_JOKERS,
    VAL_XMULT_JOKERS,
)

CACHE_DIR = Path("/content/wsp_work/cache")
OUT_DIR = Path("/content/wsp_work/checkpoints/c57_v1")
REP_DIR = Path("/content/wsp_work/reports/c57_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

PLAY_CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
DISC_CARDS_PREFIX = '<tool_call>\n{"name": "discard", "arguments": {"cards": ['


def build_hc_discard_start3(
    base_stack: list[str],
    e_hand_list: list[tuple[int, int]],
) -> str | None:
    """Compile `IsoH2_disc_hc_start3.pt` strictly inside pure `E_hand` (keeps A/K/Q on High Card discards!)."""
    uh = Qwen36UnembedHelper()
    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
    eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]
    hand_pure = [("routed", (li, ei), f"model.layers.{li}.mlp.experts.down_proj.{ei}") for li, ei in e_hand_list]

    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)
    tr_hc = round_robin_by_seed(trn_b["hand_high_card_has_discards"], 10)
    va_hc = round_robin_by_seed(val_b["hand_high_card_has_discards"], 4)
    tr_in0 = round_robin_by_seed(trn_b["hand_strong_in_first5"], 8)
    va_in0 = round_robin_by_seed(val_b["hand_strong_in_first5"], 4)
    tr_pr = round_robin_by_seed(trn_b["hand_pair_has_discards"], 6)
    va_pr = round_robin_by_seed(val_b["hand_pair_has_discards"], 3)

    def _cap(rid: str, r: dict, pfx: str, tgt: str, foil: str):
        res = call({
            "cmd": "microscope", "run_id": rid, "edit_pts": base_stack,
            "system_prompt": r["system_prompt"], "user_prompt": r["obs"],
            "enable_thinking": False, "skip_gen": True,
            "probe_prefix": pfx, "target_tok": tgt, "foil_tok": foil,
        }, 120)["result"]
        return str(res["snap_path"]), float(res["margin"])

    def _cl(rid: str, r: dict) -> str:
        g = call({"cmd": "microscope", "run_id": rid, "edit_pts": base_stack, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 36, "no_snapshot": True}, 120)["result"]
        txt = g["raw_output"].strip()
        return txt.split("<tool_call>")[0].strip() if "<tool_call>" in txt else f"Best hand: {r['best_kind']}."

    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, hcl, in0l, prl, pp, nn, knd in (("tr", tr_hc, tr_in0, tr_pr, tr_p, tr_n, True), ("va", va_hc, va_in0, va_pr, va_p, va_n, False)):
        for i, r in enumerate(hcl):
            cl = _cl(f"hc3_cl_{tag}_{i}", r)
            sp, mg = _cap(f"hc3_p_{tag}_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0")
            th = load_thin_snap(sp, name=f"hc3p_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "3", "0", protect_toks=["4", "5", "6", "7", "]", ","]), desired_shift=max(4.5, -mg + 2.5), weight=1.0, label=f"hc3_{r['seed']}")))
        for i, r in enumerate(in0l):
            cl = _cl(f"hc3_plcl_{tag}_{i}", r)
            spn, _ = _cap(f"hc3_npl_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0")
            thn = load_thin_snap(spn, name=f"hc3npl_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "3", "0"), label=f"pl0_{r['seed']}")))
        for i, r in enumerate(prl):
            cl = _cl(f"hc3_prcl_{tag}_{i}", r)
            spn, _ = _cap(f"hc3_npr_{tag}_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0")
            thn = load_thin_snap(spn, name=f"hc3npr_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "3", "0"), label=f"prdisc_{r['seed']}")))

    d, m = solve_gated_multiseed(leaf_name="IsoH2_disc_hc_start3", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=hand_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_hand High-Card discard starts at [3,4,5,6,7] keeping A/K/Q", report_dir=REP_DIR, use_coupled=True)
    pt = OUT_DIR / "IsoH2_disc_hc_start3.pt"
    torch.save({"deltas": d, "meta": m}, pt)
    print(f"  IsoH2_disc_hc_start3 frob={m['total_frob']:.4f} tr={m['mean_train_ratio']} loso={m['losocv'].get('mean_oos_ratio')} val_oos={m['val_eval']['mean_val_oos_ratio']} val_neg={m['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (m["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.45 and m["val_eval"]["max_abs_val_neg_bleed"] <= 0.40:
        return str(pt)
    return None


def build_shop_best_move_and_5of5_swap(
    base_stack: list[str],
    e_shop_list: list[tuple[int, int]],
) -> list[str]:
    """Compile `S_shop_best_move.pt` + `IsoS3_5of5_swap_for_xmult.pt` strictly inside pure `E_shop` + 3-turn VAL verify!"""
    uh = Qwen36UnembedHelper()
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
    eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]
    shop_pure = [("routed", (li, ei), f"model.layers.{li}.mlp.experts.down_proj.{ei}") for li, ei in e_shop_list]

    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)
    s_tr = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10)
    s_va = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)

    def _cap(rid: str, r: dict, pfx: str, tgt: str, foil: str | None, edits: list[str], obs_ov: str | None = None):
        req: dict[str, Any] = {
            "cmd": "microscope", "run_id": rid, "edit_pts": edits,
            "system_prompt": r["system_prompt"], "user_prompt": obs_ov or r["obs"],
            "enable_thinking": False, "skip_gen": True,
            "probe_prefix": pfx, "target_tok": tgt,
        }
        if foil is not None:
            req["foil_tok"] = foil
        res = call(req, 120)["result"]
        return str(res["snap_path"]), float(res["margin"])

    # 1. Generate natural 1-clause `"Best move: ... ."` completions on TRN & VAL shops
    tr_cls, va_cls = [], []
    for tag, pool, dst in (("tr", s_tr[:8], tr_cls), ("va", s_va[:4], va_cls)):
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"shbm_cl_{tag}_{i}", "edit_pts": base_stack, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best move:", "max_new_tokens": 28, "no_snapshot": True}, 120)["result"]
            dst.append((r, cut_shop_clause(g["raw_output"])))

    S_SH_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", " move", ":", " Buy", " Open", " Sell", " Next", " Joker", " Pack", " Mult", "$", "(", "[", "0", "1", "2", "3", "4", "5"]))
    DEC_NEGS = [
        "Best move: Buy Hologram ($7, X0.",
        "Best move: Buy Baron ($8, X1.",
        "Best move: Buy Ramen ($6, loses X0.",
        "Best move: Buy Constellation ($6, X0.",
    ]
    pos_tr, neg_tr, pos_va, neg_va = [], [], [], []
    for tag, cls_l, pp, nn, knd in (("tr", tr_cls, pos_tr, neg_tr, True), ("va", va_cls, pos_va, neg_va, False)):
        for i, (r, cl) in enumerate(cls_l):
            sp1, mg1 = _cap(f"sbm_t0_{tag}_{i}", r, "", "Best", "<tool_call>", base_stack)
            th1 = load_thin_snap(sp1, name=f"sbmt0_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th1, *uh.v_orth_pair(th1.rms_final, "Best", "<tool_call>"), desired_shift=max(7.0, -mg1 + 4.5), weight=1.8, label=f"sh_t0_{r['seed']}")))

            sp2, mg2 = _cap(f"sbm_mv_{tag}_{i}", r, "Best", " move", ":", base_stack)
            th2 = load_thin_snap(sp2, name=f"sbmmv_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th2, *uh.v_orth_pair(th2.rms_final, " move", ":"), desired_shift=max(5.5, -mg2 + 3.0), weight=1.2, label=f"sh_mv_{r['seed']}")))

            sp3, mg3 = _cap(f"sbm_nl_{tag}_{i}", r, cl, "\n", None, base_stack)
            th3 = load_thin_snap(sp3, name=f"sbmnl_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            v3, u3 = uh.v_orth_pure_pos(th3.rms_final, "\n", [t for t in S_SH_PROT if t != "\n"] + ["<tool_call>"])
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th3, v3, u3, desired_shift=max(5.0, -mg3 + 3.5), weight=1.2, label=f"sh_nl_{r['seed']}")))

            sp4, mg4 = _cap(f"sbm_tc_{tag}_{i}", r, cl + "\n", "<tool_call>", None, base_stack)
            th4 = load_thin_snap(sp4, name=f"sbmtc_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            v4, u4 = uh.v_orth_pure_pos(th4.rms_final, "<tool_call>", S_SH_PROT)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th4, v4, u4, desired_shift=max(6.0, -mg4 + 4.0), weight=1.6, label=f"sh_tc_{r['seed']}")))

            # Mid-clause + decimal-period negatives (NEVER cut off at X1.5 / X0.25!)
            mid = cl[: max(14, len(cl) // 2)]
            for dtag, dpref in (("mid", mid), ("dec", DEC_NEGS[i % len(DEC_NEGS)])):
                spn, _ = _cap(f"sbm_{dtag}_{tag}_{i}", r, dpref, "<tool_call>", None, base_stack)
                thn = load_thin_snap(spn, name=f"sbm_{dtag}_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
                nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.w_tok(thn.rms_final, "<tool_call>"), label=f"{dtag}_{r['seed']}")))

    dsb, msb = solve_gated_multiseed(leaf_name="S_shop_best_move", train_pos=pos_tr, train_neg=neg_tr + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=pos_va, val_neg=neg_va, components=shop_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_shop 4-step Best move: scratchpad with decimal-period protection", report_dir=REP_DIR, use_coupled=True)
    p_sbm = OUT_DIR / "S_shop_best_move.pt"
    torch.save({"deltas": dsb, "meta": msb}, p_sbm)
    print(f"  S_shop_best_move frob={msb['total_frob']:.4f} tr={msb['mean_train_ratio']} loso={msb['losocv'].get('mean_oos_ratio')} val_oos={msb['val_eval']['mean_val_oos_ratio']} val_neg={msb['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

    # Live check S_shop_best_move on VAL shops
    st_sbm = base_stack + [str(p_sbm)]
    ok_sh = 0
    for i, (r, _) in enumerate(va_cls[:4]):
        g = call({"cmd": "microscope", "run_id": f"lv_sbm_{i}", "edit_pts": st_sbm, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        raw = g["raw_output"].strip().replace("\n", " ")
        fired = raw.startswith("Best move:") and "<tool_call>" in raw and "</tool_call>" in raw
        if fired: ok_sh += 1
        print(f"    [VAL SHOP {r['seed']}] fired={int(fired)} -> {raw[:140]}", flush=True)
    if ok_sh < 3:
        return []

    accepted = [str(p_sbm)]

    # 2. IsoS3_5of5_swap_for_xmult at `"Best move:"` with ALL 4 anti-loop negatives + 3-turn VAL state machine!
    print("\n=== 2. IsoS3_5of5_swap_for_xmult.pt (4-VERB BOTTLENECK + 4 ANTI-LOOP NEGATIVES!) ===", flush=True)
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, xmp, flp, pp, nn, knd in (("tr", s_tr[:10], TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", s_va[:4], VAL_XMULT_JOKERS, VAL_FLAT_JOKERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            # Place Blueprint/xMult at [0, 1] and weak flat Jokers at [2, 3, 4] (and rotate!)
            xm_shop = xmp[i % len(xmp)]
            xm_own1 = xmp[(i + 1) % len(xmp)]
            xm_own2 = xmp[(i + 2) % len(xmp)]
            fl_own = [flp[(i + k) % len(flp)] for k in range(3)]
            owned5 = [xm_own1, xm_own2, fl_own[0], fl_own[1], fl_own[2]] if (i % 2 == 0) else [xm_own1, fl_own[0], xm_own2, fl_own[1], fl_own[2]]
            o_pos, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=owned5, shop_jokers=[xm_shop, flp[(i + 4) % len(flp)]], dollars=9)
            sp, mg = _cap(f"sw5_p_{tag}_{i}", r, "Best move:", " Sell", None, st_sbm, obs_ov=o_pos)
            th = load_thin_snap(sp, name=f"sw5p_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, " Sell", " Next", protect_toks=["<tool_call>", "<|im_end|>"]), desired_shift=max(5.5, -mg + 3.0), weight=1.0, label=f"sw5_{xm_shop}_{r['seed']}")))
            # Neg 1: 1-step post-sell `4/5` twin (MUST buy, NEVER sell a 2nd Joker!)
            o_n45, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=owned5[:-1], shop_jokers=[xm_shop, flp[(i + 4) % len(flp)]], dollars=11)
            spn1, _ = _cap(f"sw5_n45_{tag}_{i}", r, "Best move:", " Sell", " Buy", st_sbm, obs_ov=o_n45)
            thn1 = load_thin_snap(spn1, name=f"sw5n45_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn1, weight=3.0, u_eval=uh.u_pair(thn1.rms_final, " Sell", " Buy"), label=f"n45_{r['seed']}")))
            # Neg 2: `5/5` flat-only shop twin (anti-churn!)
            o_nfl, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=owned5, shop_jokers=[flp[(i + 4) % len(flp)], flp[(i + 5) % len(flp)]], dollars=12)
            spn2, _ = _cap(f"sw5_nfl_{tag}_{i}", r, "Best move:", " Sell", " Next", st_sbm, obs_ov=o_nfl)
            thn2 = load_thin_snap(spn2, name=f"sw5nfl_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn2, weight=2.5, u_eval=uh.u_pair(thn2.rms_final, " Sell", " Next"), label=f"nfl_{r['seed']}")))
            # Neg 3: `5/5` all-endgame owned twin (anti-self-sabotage!)
            owned5_end = [xmp[(i + k + 1) % len(xmp)] for k in range(5)]
            o_nen, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=owned5_end, shop_jokers=[xm_shop, flp[(i + 4) % len(flp)]], dollars=12)
            spn3, _ = _cap(f"sw5_nen_{tag}_{i}", r, "Best move:", " Sell", " Next", st_sbm, obs_ov=o_nen)
            thn3 = load_thin_snap(spn3, name=f"sw5nen_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn3, weight=2.0, u_eval=uh.u_pair(thn3.rms_final, " Sell", " Next"), label=f"nen_{r['seed']}")))
            # Neg 4: `5/5` broke `$1` twin (anti-pointless-sell!)
            o_nbr, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=owned5, shop_jokers=[xm_shop, flp[(i + 4) % len(flp)]], dollars=1, shop_costs=(10, 5))
            spn4, _ = _cap(f"sw5_nbr_{tag}_{i}", r, "Best move:", " Sell", " Next", st_sbm, obs_ov=o_nbr)
            thn4 = load_thin_snap(spn4, name=f"sw5nbr_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn4, weight=2.0, u_eval=uh.u_pair(thn4.rms_final, " Sell", " Next"), label=f"nbr_{r['seed']}")))

    dsw5, msw5 = solve_gated_multiseed(leaf_name="IsoS3_5of5_swap_for_xmult", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_shop 5/5 Best move: Sell flat Joker to buy affordable xMult/Copier (4 anti-loop negs)", report_dir=REP_DIR, use_coupled=True)
    p_sw5 = OUT_DIR / "IsoS3_5of5_swap_for_xmult.pt"
    torch.save({"deltas": dsw5, "meta": msw5}, p_sw5)
    print(f"  IsoS3_5of5_swap_xmult frob={msw5['total_frob']:.4f} tr={msw5['mean_train_ratio']} loso={msw5['losocv'].get('mean_oos_ratio')} val_oos={msw5['val_eval']['mean_val_oos_ratio']} val_neg={msw5['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

    # 3-Turn Live Held-Out VAL State-Machine Test!
    st_test = st_sbm + [str(p_sw5)]
    r0 = s_va[0]
    roster5 = ["j_blueprint", "j_hologram", VAL_XMULT_JOKERS[0], VAL_FLAT_JOKERS[0], VAL_FLAT_JOKERS[1]]
    o_t1, pv1, lg1 = twin_shop_5of5_swap_scenario(r0, owned_jokers=roster5, shop_jokers=[VAL_XMULT_JOKERS[1], VAL_FLAT_JOKERS[2]], dollars=7, shop_costs=(8, 4))
    o_t2, pv2, lg2 = twin_shop_5of5_swap_scenario(r0, owned_jokers=roster5[:-1], shop_jokers=[VAL_XMULT_JOKERS[1], VAL_FLAT_JOKERS[2]], dollars=9, shop_costs=(8, 4))
    o_t3, pv3, lg3 = twin_shop_5of5_swap_scenario(r0, owned_jokers=roster5[:-1] + [VAL_XMULT_JOKERS[1]], shop_jokers=[VAL_FLAT_JOKERS[2]], dollars=1, shop_costs=(4, 4))
    t_ok = 0
    for lbl, ov, pv_i, lg_i, expect in (("T1_5of5_SELL", o_t1, pv1, lg1, "sell_card"), ("T2_4of5_BUY", o_t2, pv2, lg2, "buy_card"), ("T3_5of5_NEXT", o_t3, pv3, lg3, "next_round")):
        g = call({"cmd": "microscope", "run_id": f"lv_sm_{lbl}", "edit_pts": st_test, "system_prompt": r0["system_prompt"], "user_prompt": ov, "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        pr = parse_tool_call(g["raw_output"], pv_i, lg_i, enable_macros=True)
        good = pr.legal_ok and pr.tool_name == expect and (expect != "sell_card" or (pr.arguments or {}).get("index") in (3, 4))
        if good: t_ok += 1
        print(f"    [3-TURN VAL {lbl:12s}] ok={int(good)} tool={pr.tool_name} args={pr.arguments} | {g['raw_output'].strip().replace(chr(10),' ')[:110]}", flush=True)
    if t_ok == 3:
        accepted.append(str(p_sw5))
    return accepted
