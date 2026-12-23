"""Cycle 63 Ante 1->8 Win-Rate Closers (`src/build_c63_ante8_closers.py`, Audit #18 Top 5 High-EV Circuits!).

Compiles 7 disjoint `SiLU(+5.5/-5.0)` threshold-AND + site-pure `w_up` neurons inside `E_bal`:
  1. `N21b_shop_xmult1_over_flat0`: `[0] Flat, [1] xMult` at `<5/5` -> `"1" > "0"` (`s_bi`).
  2. `N19b_Verdant_scratch_sell`: `Verdant Leaf` (`disabled=False`) -> `" Sell"` at `h_l2op` so Qwen names a flat Joker to sell (never blindly selling `[0] Blueprint`!).
  3. `N24_shop_rich_reroll_for_xmult`: Ante 4-8, `$40+` (`interest_cap=25`), `reroll_cost<=8`, `<=1` xMult, junk shop -> `rer > next` (`s_tp`, strictly disjoint from `N13` `$<30`!).
  4. `N24b_shop_free_reroll`: `Reroll: $0` on junk shop -> `rer > next` (`s_tp`).
  5. `N8b_Ante1_0Jok_Pair_disc`: `JOKERS (0/5): none` + Pair + `D>=1` -> `discard > play` (`h_tp`, strictly negates `>=1` Joker so Pair builds are 100% safe!).
  6. `N22b_shop_Blueprint_rightmost`: `Jokers:...,Blueprint` at rightmost slot (`2..5/5`) -> `swap > next` (`s_tp`) so newly bought `$10 Blueprint` never copies air!
  7. `N29a8_Ante5to8_Boss_Reroll`: `Director's Cut`/`Retcon` + `$>=10` facing `Violet Vessel (300k)` or face-build `The Plant` -> `rer > select` (`bl_tp`).
"""

from __future__ import annotations

import copy
from typing import Any

import jackdaw.engine.actions as act

from src.human_balatro_env import render_player_view
from src.solver_35b import Qwen36UnembedHelper
from src.swiglu_rule_bank import L39SwiGLURuleBank
from src.twin_factory import (
    TRAIN_FLAT_JOKERS,
    TRAIN_GOOD_VOUCHERS,
    TRAIN_TARGET0_CONSUMABLES,
    TRAIN_XMULT_JOKERS,
    VAL_FLAT_JOKERS,
    VAL_GOOD_VOUCHERS,
    VAL_TARGET0_CONSUMABLES,
    VAL_XMULT_JOKERS,
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    _strip_legal,
    twin_retcon_boss_select,
    twin_set_discards_zero,
    twin_shop_xmult_vs_flat,
    twin_suit_debuff_boss,
    twin_verdant_leaf_boss,
)

TOOL_PREFIX = '<tool_call>\n{"name": "'
BUY_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '


def _log(rep: dict[str, Any], reps: list[dict[str, Any]]) -> None:
    reps.append(rep)
    rg = rep.get("gate_meta", {}).get("ridge", "?")
    print(
        f"  [SLOT {rep['slot']:2d}] {rep['name']:32s} acc={int(rep['accepted'])} "
        f"sh={rep['mean_shift']:+5.1f} col={rep['col_norm']:6.2f} rg={rg} rt={rep.get('va_routed','?')} "
        f"val_r={rep['val_mean_ratio']} (min={rep['val_min_ratio']}) "
        f"val_neg={rep['val_max_neg_ratio']:.4f} ({rep['val_max_neg_logits']:.3f}L)",
        flush=True,
    )


def add_ante8_closer_neurons(
    *,
    bank: L39SwiGLURuleBank,
    uh: Qwen36UnembedHelper,
    cap_fn: Any,
    ge_fn: Any,
    l2a_paths: list[str],
    l1_opener: str,
    l2_op_prefix_fn: Any,
    op_site_key: str,
    tr_hcl: list[tuple[dict, str]],
    va_hcl: list[tuple[dict, str]],
    tr_pr_cl: list[tuple[dict, str]],
    va_pr_cl: list[tuple[dict, str]],
    tr_st_cl: list[tuple[dict, str]],
    va_st_cl: list[tuple[dict, str]],
    tr_hc_clean: list[tuple[dict, str]],
    va_hc_clean: list[tuple[dict, str]],
    tr_scl: list[tuple[dict, str]],
    va_scl: list[tuple[dict, str]],
    tr_bl: list[dict],
    va_bl: list[dict],
    other_sites_fn: Any,
) -> list[dict[str, Any]]:
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    RER_TOK = _ft("reroll")
    REDE_TOK = _ft("redeem")
    REORD_TOK = _ft("reorder")
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, REORD_TOK, "<|im_end|>"]))
    PROT_DISC = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    PROT_RET = [t for t in dict.fromkeys(_ft(x) for x in ["skip", "sell", "use", "buy", "open", "next", "play", "discard", "swap", "reorder", "<|im_end|>"]) if t != RER_TOK]
    OP_PROT = list(dict.fromkeys(_ft(t) for t in ["<tool_call>", "\n", "Pair", "Two", "Three", "Flush", "Straight", "High", "None", "0", "1", "2", "3", "4", "5", "6", "7"]))
    NEUT_SH = ["Best move: Evaluate shop options.", "Best move: Check available items.", "Best move: Next round.", "Best move: Review shop cards."]
    reps: list[dict[str, Any]] = []

    # --- 1. N21b: `[0] Flat, [1] xMult` at `<5/5` -> `"1" > "0"` (`s_bi`) ---
    x1_trp, x1_trn, x1_vap, x1_van = [], [], [], []
    for tag, pool, jp, xmp, pp, nn in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, x1_trp, x1_trn),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, x1_vap, x1_van),
    ):
        for i, (r, cl) in enumerate(pool):
            fl0 = jp[i % len(jp)]
            fl1 = jp[(i + 1) % len(jp)]
            xm0 = xmp[i % len(xmp)]
            xm1 = xmp[(i + 1) % len(xmp)]
            own = [jp[(i + 2 + k) % len(jp)] for k in range(i % 5)]
            cx = 6 if (i % 2 == 0) else 8
            cf = 6 if (i % 2 == 0) else 5
            o_pos = twin_shop_xmult_vs_flat(r, xmult_key=xm0, flat_key=fl0, xmult_slot=1, owned_jokers=own, dollars=12 + (i % 3) * 4, cost_xmult=cx, cost_flat=cf)
            o_mir = twin_shop_xmult_vs_flat(r, xmult_key=xm0, flat_key=fl0, xmult_slot=0, owned_jokers=own, dollars=12 + (i % 3) * 4, cost_xmult=cx, cost_flat=cf)
            o_2fl = twin_shop_xmult_vs_flat(r, xmult_key=fl1, flat_key=fl0, xmult_slot=1, owned_jokers=own, dollars=14, cost_xmult=6, cost_flat=6)
            o_2xm = twin_shop_xmult_vs_flat(r, xmult_key=xm1, flat_key=xm0, xmult_slot=1, owned_jokers=own, dollars=14, cost_xmult=6, cost_flat=6)
            o_brk = twin_shop_xmult_vs_flat(r, xmult_key=xm0, flat_key=fl0, xmult_slot=1, owned_jokers=own, dollars=5, cost_xmult=8, cost_flat=4)
            o_55  = twin_shop_xmult_vs_flat(r, xmult_key=xm0, flat_key=fl0, xmult_slot=1, owned_jokers=[jp[(i + k) % len(jp)] for k in range(5)], dollars=14, cost_xmult=6, cost_flat=6)
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl
            pp.append(cap_fn(f"n21b_p_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o_pos))
            nn.append(cap_fn(f"n21b_nm_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o_mir))
            nn.append(cap_fn(f"n21b_n2f_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o_2fl))
            nn.append(cap_fn(f"n21b_n2x_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o_2xm))
            nn.append(cap_fn(f"n21b_nb_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o_brk))
            nn.append(cap_fn(f"n21b_n5_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o_55))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"n21b_ws0_{tag}_{i}", r, "", "1", "0", l2a_paths, obs_ov=o_pos))
                nn.append(cap_fn(f"n21b_wst_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "1", "0", l2a_paths, obs_ov=o_pos))
    _log(bank.add_rule(
        name="N21b_shop_xmult1_over_flat0",
        pos_h=[s["h39"] for s in x1_trp], pos_g=[ge_fn(s) for s in x1_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "1", "0", protect_toks=["2", "3", "4", "}"])[0] for s in x1_trp],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in x1_trp],
        neg_h=[s["h39"] for s in x1_trn], bg_neg_h=other_sites_fn("tr", {"s_bi"}),
        min_ridge_gate=0.0025,
        val_pos_h=[s["h39"] for s in x1_vap], val_pos_g=[ge_fn(s) for s in x1_vap],
        val_neg_h=[s["h39"] for s in x1_van] + other_sites_fn("va", {"s_bi"}),
    ), reps)

    # --- 2. N19b: `Verdant Leaf` Scratchpad `" Sell"` at `h_l2op` (names weakest flat Joker, protects `[0]` carry!) ---
    vs_trp, vs_trn, vs_vap, vs_van = [], [], [], []
    DEB_B = ["bl_club", "bl_goad", "bl_head", "bl_window", "bl_plant"]
    for tag, pool, jp, xmp, pp, nn in (
        ("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, vs_trp, vs_trn),
        ("va", va_hcl[:4], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, vs_vap, vs_van),
    ):
        for i, (r, cl) in enumerate(pool):
            xm = xmp[i % len(xmp)]
            fls = [jp[(i + k) % len(jp)] for k in range(4)]
            j5 = [xm] + fls if (i % 2 == 0) else [fls[0], xm, fls[1], fls[2], fls[3]]
            o_act = twin_verdant_leaf_boss(r, j5, disabled=False)
            o_dis = twin_verdant_leaf_boss(r, j5, disabled=True)
            o_deb = twin_suit_debuff_boss(r, DEB_B[i % len(DEB_B)], j5, ante=6)
            pv_uv = copy.deepcopy(r["pv"]); pv_uv.setdefault("game", {})["ante"] = 8; pv_uv["game"]["round"] = 22
            pv_uv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 50000, "disabled": False}
            pv_uv.setdefault("blinds", {})["Boss"] = {"key": "bl_final_leaf", "name": "Verdant Leaf", "chips": 100000, "state": "Upcoming"}
            pv_uv["jokers"] = [_mk_joker(k) for k in j5]
            lg_uv = list(r["legal_actions"]); _add_joker_legal(lg_uv, 5)
            o_uv = render_player_view(pv_uv, lg_uv, enable_macros=True)
            op_s = l2_op_prefix_fn(r, cl)
            pp.append(cap_fn(f"n19b_p_{tag}_{i}", r, op_s, " Sell", None, l2a_paths, obs_ov=o_act))
            nn.append(cap_fn(f"n19b_ndis_{tag}_{i}", r, op_s, " Sell", None, l2a_paths, obs_ov=o_dis))
            nn.append(cap_fn(f"n19b_ndeb_{tag}_{i}", r, op_s, " Sell", None, l2a_paths, obs_ov=o_deb))
            nn.append(cap_fn(f"n19b_nuv_{tag}_{i}", r, op_s, " Sell", None, l2a_paths, obs_ov=o_uv))
            nn.append(cap_fn(f"n19b_nsm_{tag}_{i}", r, op_s, " Sell", None, l2a_paths))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"n19b_ws0_{tag}_{i}", r, "", " Sell", None, l2a_paths, obs_ov=o_act))
                nn.append(cap_fn(f"n19b_wl1_{tag}_{i}", r, l1_opener, " Sell", None, l2a_paths, obs_ov=o_act))
    _log(bank.add_rule(
        name="N19b_Verdant_scratch_sell",
        pos_h=[s["h39"] for s in vs_trp], pos_g=[ge_fn(s) for s in vs_trp],
        pos_v=[uh.v_orth_pure_pos(s["rms"], " Sell", [t for t in OP_PROT if t != " Sell"])[0] for s in vs_trp],
        pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in vs_trp],
        neg_h=[s["h39"] for s in vs_trn], bg_neg_h=other_sites_fn("tr", {op_site_key}),
        val_pos_h=[s["h39"] for s in vs_vap], val_pos_g=[ge_fn(s) for s in vs_vap],
        val_neg_h=[s["h39"] for s in vs_van] + other_sites_fn("va", {op_site_key}),
    ), reps)

    # --- 3. N24: Rich-Bankroll Ante 4-8 Shop Reroll (`$40+`, `<=1` xMult, junk shop -> `rer > next` at `s_tp`) ---
    # --- 4. N24b: Free `$0` Shop Reroll (`reroll_cost == 0`, junk shop -> `rer > next` at `s_tp`) ---
    rr_trp, rr_trn, rr_vap, rr_van = [], [], [], []
    fr_trp, fr_trn, fr_vap, fr_van = [], [], [], []
    for tag, pool, jp, xmp, vgp, cp in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, TRAIN_GOOD_VOUCHERS, TRAIN_TARGET0_CONSUMABLES),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, VAL_GOOD_VOUCHERS, VAL_TARGET0_CONSUMABLES),
    ):
        for i, (r, cl) in enumerate(pool):
            def _mk_rsh(*, ante: int, dol: int, rcost: int, own: list[str], sh_items: list[dict], boosters: list[dict], vouchers: list[str], icap: int = 25, free_r: int = 0) -> str:
                pv = copy.deepcopy(r["pv"])
                pv.setdefault("game", {})["ante"] = ante
                pv["game"]["round"] = ante * 3 - 1
                pv["game"]["dollars"] = dol
                pv["game"]["interest_cap"] = icap
                pv["game"]["joker_slots"] = 5
                pv.setdefault("current_round", {})["reroll_cost"] = rcost
                pv["current_round"]["free_rerolls"] = free_r
                pv["jokers"] = [_mk_joker(k) for k in own]
                pv.setdefault("shop", {})["jokers"] = sh_items
                pv["shop"]["boosters"] = boosters
                pv["shop"]["vouchers"] = [{"key": v, "cost": 10} for v in vouchers]
                return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)

            own_weak = [jp[(i + k) % len(jp)] for k in range(4)] + ([xmp[i % len(xmp)]] if (i % 2 == 1) else [jp[(i + 4) % len(jp)]])
            own_scaled = [xmp[(i + k) % len(xmp)] for k in range(3)] + [jp[i % len(jp)], jp[(i + 1) % len(jp)]]
            jnk_sh = [] if (i % 3 == 0) else [_mk_joker(jp[(i + 5) % len(jp)], cost=5), _mk_cons("c_lovers", cost=3)]
            cl_u = NEUT_SH[i % len(NEUT_SH)]
            ante_hi = 4 + (i % 5)
            dol_hi = [40, 48, 56, 72][i % 4]
            o_pos = _mk_rsh(ante=ante_hi, dol=dol_hi, rcost=5 + (i % 4), own=own_weak, sh_items=jnk_sh, boosters=[], vouchers=[])
            o_low = _mk_rsh(ante=ante_hi, dol=[14, 22, 28, 32][i % 4], rcost=5, own=own_weak, sh_items=jnk_sh, boosters=[], vouchers=[])
            o_hi_rc = _mk_rsh(ante=ante_hi, dol=dol_hi, rcost=10 + (i % 3) * 2, own=own_weak, sh_items=jnk_sh, boosters=[], vouchers=[])
            o_early = _mk_rsh(ante=1 + (i % 3), dol=44, rcost=5, own=own_weak[:3], sh_items=jnk_sh, boosters=[], vouchers=[])
            o_sc = _mk_rsh(ante=ante_hi, dol=dol_hi, rcost=5, own=own_scaled, sh_items=jnk_sh, boosters=[], vouchers=[])
            if i % 4 == 0:
                o_act = _mk_rsh(ante=ante_hi, dol=dol_hi, rcost=5, own=own_weak, sh_items=[_mk_joker(xmp[(i + 2) % len(xmp)], cost=8)], boosters=[], vouchers=[])
            elif i % 4 == 1:
                o_act = _mk_rsh(ante=ante_hi, dol=dol_hi, rcost=5, own=own_weak, sh_items=[_mk_cons("c_hermit", cost=3)], boosters=[], vouchers=[])
            elif i % 4 == 2:
                o_act = _mk_rsh(ante=ante_hi, dol=dol_hi, rcost=5, own=own_weak, sh_items=jnk_sh, boosters=[], vouchers=[vgp[i % len(vgp)]])
            else:
                o_act = _mk_rsh(ante=ante_hi, dol=dol_hi, rcost=5, own=own_weak, sh_items=jnk_sh, boosters=[{"key": "p_celestial_normal_1", "cost": 4}], vouchers=[])

            sp = cap_fn(f"n24_p_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_pos)
            nl = cap_fn(f"n24_nlw_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_low)
            nr = cap_fn(f"n24_nhr_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_hi_rc)
            ne = cap_fn(f"n24_ner_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_early)
            ns = cap_fn(f"n24_nsc_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_sc)
            na = cap_fn(f"n24_nac_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_act)
            if tag == "tr":
                rr_trp.append(sp); rr_trn.extend([nl, nr, ne, ns, na])
                if i in (0, 1, 4, 5):
                    rr_trn.append(cap_fn(f"n24_ws0_{tag}_{i}", r, "", RER_TOK, "next", l2a_paths, obs_ov=o_pos))
                    rr_trn.append(cap_fn(f"n24_wsm_{tag}_{i}", r, "Best move:", RER_TOK, "next", l2a_paths, obs_ov=o_pos))
            else:
                rr_vap.append(sp); rr_van.extend([nl, nr, ne, ns, na])

            # N24b: Free `$0` reroll
            o_fr = _mk_rsh(ante=1 + (i % 7), dol=6 + (i % 5) * 6, rcost=0, free_r=(1 if i % 2 == 0 else 0), own=own_weak[: 2 + (i % 4)], sh_items=jnk_sh, boosters=[], vouchers=[])
            o_pd = _mk_rsh(ante=1 + (i % 7), dol=6 + (i % 5) * 6, rcost=5, free_r=0, own=own_weak[: 2 + (i % 4)], sh_items=jnk_sh, boosters=[], vouchers=[])
            spf = cap_fn(f"n24b_p_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_fr)
            npd = cap_fn(f"n24b_npd_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_pd)
            if tag == "tr":
                fr_trp.append(spf); fr_trn.extend([npd, na])
                if i in (0, 1, 4, 5):
                    fr_trn.append(cap_fn(f"n24b_ws0_{tag}_{i}", r, "", RER_TOK, "next", l2a_paths, obs_ov=o_fr))
            else:
                fr_vap.append(spf); fr_van.extend([npd, na])

    _log(bank.add_rule(
        name="N24_shop_rich_reroll_for_xmult",
        pos_h=[s["h39"] for s in rr_trp], pos_g=[ge_fn(s) for s in rr_trp],
        pos_v=[uh.v_orth_pair(s["rms"], RER_TOK, "next", protect_toks=[t for t in PROT_SHOP if t not in (RER_TOK, "next")])[0] for s in rr_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in rr_trp],
        neg_h=[s["h39"] for s in rr_trn], bg_neg_h=other_sites_fn("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in rr_vap], val_pos_g=[ge_fn(s) for s in rr_vap],
        val_neg_h=[s["h39"] for s in rr_van] + other_sites_fn("va", {"s_tp"}),
    ), reps)
    _log(bank.add_rule(
        name="N24b_shop_free_reroll",
        pos_h=[s["h39"] for s in fr_trp], pos_g=[ge_fn(s) for s in fr_trp],
        pos_v=[uh.v_orth_pair(s["rms"], RER_TOK, "next", protect_toks=[t for t in PROT_SHOP if t not in (RER_TOK, "next")])[0] for s in fr_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in fr_trp],
        neg_h=[s["h39"] for s in fr_trn], bg_neg_h=other_sites_fn("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in fr_vap], val_pos_g=[ge_fn(s) for s in fr_vap],
        val_neg_h=[s["h39"] for s in fr_van] + other_sites_fn("va", {"s_tp"}),
    ), reps)

    # --- 5. N8b: Ante 1 `0-Joker` Weak-Pair Discard (`JOKERS (0/5): none` ∧ Pair ∧ `D>=1` -> `discard > play`) ---
    if len(tr_pr_cl) >= 4 and len(va_pr_cl) >= 2:
        p0_trp, p0_trn, p0_vap, p0_van = [], [], [], []
        for tag, prp, stp, hcp, jp, pp, nn in (
            ("tr", tr_pr_cl[:6], tr_st_cl[:6], tr_hc_clean[:4], TRAIN_FLAT_JOKERS, p0_trp, p0_trn),
            ("va", va_pr_cl[:3], va_st_cl[:3], va_hc_clean[:2], VAL_FLAT_JOKERS, p0_vap, p0_van),
        ):
            for i, (r, cl) in enumerate(prp):
                pv0 = copy.deepcopy(r["pv"]); pv0["jokers"] = []; pv0.setdefault("game", {})["ante"] = 1
                lg0 = _strip_legal(r["legal_actions"], strip_jokers=True)
                o_0j = render_player_view(pv0, lg0, enable_macros=True)
                o_d0 = twin_set_discards_zero({**r, "pv": pv0, "legal_actions": lg0})
                pv1 = copy.deepcopy(pv0); jks = [jp[(i + k) % len(jp)] for k in range(1 + (i % 3))]
                pv1["jokers"] = [_mk_joker(k) for k in jks]
                lg1 = list(lg0); _add_joker_legal(lg1, len(jks))
                o_hj = render_player_view(pv1, lg1, enable_macros=True)
                pp.append(cap_fn(f"n8b_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_0j))
                nn.append(cap_fn(f"n8b_nd0_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_d0))
                nn.append(cap_fn(f"n8b_nhj_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_hj))
                if i in (0, 2, 4):
                    nn.append(cap_fn(f"n8b_ws0_{tag}_{i}", r, "", "discard", "play", l2a_paths, obs_ov=o_0j))
            for i, (r, cl) in enumerate(stp):
                pv0 = copy.deepcopy(r["pv"]); pv0["jokers"] = []; pv0.setdefault("game", {})["ante"] = 1
                nn.append(cap_fn(f"n8b_nst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=render_player_view(pv0, _strip_legal(r["legal_actions"], strip_jokers=True), enable_macros=True)))
            for i, (r, cl) in enumerate(hcp):
                nn.append(cap_fn(f"n8b_nhc_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths))
        _log(bank.add_rule(
            name="N8b_Ante1_0Jok_Pair_disc",
            pos_h=[s["h39"] for s in p0_trp], pos_g=[ge_fn(s) for s in p0_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in p0_trp],
            pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in p0_trp],
            neg_h=[s["h39"] for s in p0_trn], bg_neg_h=other_sites_fn("tr", {"h_tp"}),
            val_pos_h=[s["h39"] for s in p0_vap], val_pos_g=[ge_fn(s) for s in p0_vap],
            val_neg_h=[s["h39"] for s in p0_van] + other_sites_fn("va", {"h_tp"}),
        ), reps)

    # --- 6. N22b: Shop Rightmost `Blueprint` Rescue (`Jokers:...,Blueprint` -> `swap > next` at `s_tp`) ---
    bp_trp, bp_trn, bp_vap, bp_van = [], [], [], []
    for tag, pool, jp, xmp, pp, nn in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, bp_trp, bp_trn),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, bp_vap, bp_van),
    ):
        for i, (r, cl) in enumerate(pool):
            def _mk_bp_sh(jks: list[str]) -> str:
                pv = copy.deepcopy(r["pv"]); pv.setdefault("game", {})["dollars"] = 10; pv["game"]["joker_slots"] = 5
                pv["jokers"] = [_mk_joker(k) for k in jks]
                pv.setdefault("shop", {})["jokers"] = []; pv["shop"]["boosters"] = []; pv["shop"]["vouchers"] = []
                return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)

            xm = xmp[i % len(xmp)]; fl1 = jp[i % len(jp)]; fl2 = jp[(i + 1) % len(jp)]
            bad_j = [xm, "j_blueprint"] if (i % 3 == 0) else ([fl1, xm, "j_blueprint"] if (i % 3 == 1) else [fl1, fl2, xm, "j_blueprint"])
            ok_j  = ["j_blueprint", xm] if (i % 3 == 0) else ([fl1, "j_blueprint", xm] if (i % 3 == 1) else [fl1, fl2, "j_blueprint", xm])
            nob_j = [fl1, xm, fl2]
            o_bad = _mk_bp_sh(bad_j); o_ok = _mk_bp_sh(ok_j); o_nob = _mk_bp_sh(nob_j); o_1j = _mk_bp_sh(["j_blueprint"])
            cl_u = NEUT_SH[i % len(NEUT_SH)]
            pp.append(cap_fn(f"n22b_p_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "swap", "next", l2a_paths, obs_ov=o_bad))
            nn.append(cap_fn(f"n22b_nok_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "swap", "next", l2a_paths, obs_ov=o_ok))
            nn.append(cap_fn(f"n22b_nnb_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "swap", "next", l2a_paths, obs_ov=o_nob))
            nn.append(cap_fn(f"n22b_n1j_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "swap", "next", l2a_paths, obs_ov=o_1j))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"n22b_ws0_{tag}_{i}", r, "", "swap", "next", l2a_paths, obs_ov=o_bad))
                nn.append(cap_fn(f"n22b_wsm_{tag}_{i}", r, "Best move:", "swap", "next", l2a_paths, obs_ov=o_bad))
    _log(bank.add_rule(
        name="N22b_shop_Blueprint_rightmost",
        pos_h=[s["h39"] for s in bp_trp], pos_g=[ge_fn(s) for s in bp_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "swap", "next", protect_toks=[t for t in PROT_SHOP if t not in ("swap", "next")])[0] for s in bp_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in bp_trp],
        neg_h=[s["h39"] for s in bp_trn], bg_neg_h=other_sites_fn("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in bp_vap], val_pos_g=[ge_fn(s) for s in bp_vap],
        val_neg_h=[s["h39"] for s in bp_van] + other_sites_fn("va", {"s_tp"}),
    ), reps)

    # --- 7. N29a8: Ante 5-8 `Director's Cut`/`Retcon` Emergency Reroll on `Violet Vessel (300k)`! ---
    vv_trp, vv_trn, vv_vap, vv_van = [], [], [], []
    SAFE_FIN = ["bl_final_acorn", "bl_final_heart", "bl_final_bell", "bl_wall"]
    for tag, bpool, jp, pp, nn in (
        ("tr", tr_bl[:8], TRAIN_FLAT_JOKERS, vv_trp, vv_trn),
        ("va", va_bl[:4], VAL_FLAT_JOKERS, vv_vap, vv_van),
    ):
        for i, r in enumerate(bpool):
            j4 = [jp[(i + k) % len(jp)] for k in range(4)]
            o_vv = twin_retcon_boss_select(r, boss_key="bl_final_vessel", ante=8, has_retcon=True, joker_keys=j4, dollars=14 + (i % 4) * 10)
            o_vv_brk = twin_retcon_boss_select(r, boss_key="bl_final_vessel", ante=8, has_retcon=True, joker_keys=j4, dollars=6)
            o_vv_no = twin_retcon_boss_select(r, boss_key="bl_final_vessel", ante=8, has_retcon=False, joker_keys=j4, dollars=24)
            o_sf = twin_retcon_boss_select(r, boss_key=SAFE_FIN[i % len(SAFE_FIN)], ante=8, has_retcon=True, joker_keys=j4, dollars=24)
            pp.append(cap_fn(f"n29a8_p_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_vv))
            nn.append(cap_fn(f"n29a8_nb_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_vv_brk))
            nn.append(cap_fn(f"n29a8_nn_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_vv_no))
            nn.append(cap_fn(f"n29a8_ns_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_sf))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"n29a8_ws0_{tag}_{i}", r, "", RER_TOK, "select", l2a_paths, obs_ov=o_vv))
    _log(bank.add_rule(
        name="N29a8_VioletVessel_reroll",
        pos_h=[s["h39"] for s in vv_trp], pos_g=[ge_fn(s) for s in vv_trp],
        pos_v=[uh.v_orth_pair(s["rms"], RER_TOK, "select", protect_toks=PROT_RET)[0] for s in vv_trp],
        pos_shifts=[max(7.0, -s["margin"] + 3.5) for s in vv_trp],
        neg_h=[s["h39"] for s in vv_trn], bg_neg_h=other_sites_fn("tr", {"bl_tp"}),
        val_pos_h=[s["h39"] for s in vv_vap], val_pos_g=[ge_fn(s) for s in vv_vap],
        val_neg_h=[s["h39"] for s in vv_van] + other_sites_fn("va", {"bl_tp"}),
    ), reps)

    return reps
