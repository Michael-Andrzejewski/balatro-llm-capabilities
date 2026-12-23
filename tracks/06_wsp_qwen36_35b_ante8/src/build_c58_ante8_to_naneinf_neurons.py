"""Cycle 58 Modular L39 SwiGLU Expansion: Ante 4->8 Shop/Combat/Bosses (`E_bal`) + Separate Endless Expert (`E_endless`).

All neurons follow Audit #11 + Audit #12 mathematical invariants:
  - Stratified convex weighting (`neg_h` = hard in-phase & same-state wrong-site negatives,
    `bg_neg_h` = background cross-site negatives) so hard twins are NEVER diluted.
  - P0-4 Same-State Wrong-Site Negatives on EVERY neuron (making broken JSON impossible).
  - P0-1 FP32 deltas for `gate_up_proj.<E>`, `down_proj.<E>`, and `gate.row.<E>`.
  - Dedicated 2nd cold L39 expert `E_endless != E_bal` for Endless `naneinf` rules (`N25..N27`),
    keeping `g_endless == 0.0` (mathematical 0.0000 logit bleed) on ALL Ante 1-8 & English states!
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch

from src.human_balatro_env import render_player_view
from src.solver_35b import Qwen36UnembedHelper
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_CONSUMABLES,
    TRAIN_FLAT_JOKERS,
    TRAIN_GOOD_VOUCHERS,
    TRAIN_PURE_PLUSMULT_JOKERS,
    TRAIN_PURE_XMULT_JOKERS,
    TRAIN_TRAP_VOUCHERS,
    TRAIN_XMULT_JOKERS,
    VAL_CONSUMABLES,
    VAL_FLAT_JOKERS,
    VAL_GOOD_VOUCHERS,
    VAL_PURE_PLUSMULT_JOKERS,
    VAL_PURE_XMULT_JOKERS,
    VAL_TRAP_VOUCHERS,
    VAL_XMULT_JOKERS,
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    _strip_legal,
    twin_baron_mime_hand,
    twin_cerulean_bell_boss,
    twin_dna_first_hand,
    twin_endless_shop_pivot,
    twin_eye_boss,
    twin_joker_order_combat,
    twin_mouth_boss,
    twin_needle_boss,
    twin_retcon_boss_select,
    twin_retcon_plant_emergency,
    twin_shop_dollars,
    twin_shop_voucher,
    twin_verdant_leaf_boss,
)

TOOL_PREFIX = '<tool_call>\n{"name": "'
PLAY_CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
DISC_CARDS_PREFIX = '<tool_call>\n{"name": "discard", "arguments": {"cards": ['
BUY_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '


def _log_rule(rep: dict[str, Any], reps: list[dict[str, Any]]) -> None:
    reps.append(rep)
    print(
        f"  [SLOT {rep['slot']:2d}] {rep['name']:30s} acc={int(rep['accepted'])} "
        f"sh={rep['mean_shift']:+5.1f} col={rep['col_norm']:.3f} "
        f"val_r={rep['val_mean_ratio']} (min={rep['val_min_ratio']}) "
        f"val_neg={rep['val_max_neg_ratio']:.4f} ({rep['val_max_neg_logits']:.3f}L)",
        flush=True,
    )


def add_ante8_shop_combat_neurons(
    *,
    bank: L39SwiGLURuleBank,
    uh: Qwen36UnembedHelper,
    cap_fn: Any,
    ge_fn: Any,
    l2a_paths: list[str],
    tr_hcl: list[tuple[dict, str]],
    va_hcl: list[tuple[dict, str]],
    tr_scl: list[tuple[dict, str]],
    va_scl: list[tuple[dict, str]],
    other_sites_fn: Any,
) -> list[dict[str, Any]]:
    """Append N20 (S-tier Voucher), N21 (Joker [1] > Tarot [0]), and N22 ([xMult, +Mult] swap) into `E_bal`."""
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    REDE_TOK = _ft("redeem")
    REORD_TOK = _ft("reorder")
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, REORD_TOK, "<|im_end|>"]))
    reps: list[dict[str, Any]] = []

    # --- N20: Factored Hardware AND (`w_gate`: S-tier vs Trap/Already-Redeemed Voucher, `w_up`: affordable `$24` vs `$6` & wrong sites!) ---
    NEUT_SH = ["Best move: Evaluate shop options.", "Best move: Check available items.", "Best move: Review vouchers and cards.", "Best move: Decide best shop action."]
    vg_trp, vg_trp_n, vg_brk_n, vg_vap, vg_van = [], [], [], [], []
    for tag, pool, vgp, vtp in (
        ("tr", tr_scl[:8], TRAIN_GOOD_VOUCHERS, TRAIN_TRAP_VOUCHERS),
        ("va", va_scl[:4], VAL_GOOD_VOUCHERS, VAL_TRAP_VOUCHERS),
    ):
        for i, (r, cl) in enumerate(pool):
            vg = vgp[i % len(vgp)]
            vt = vtp[i % len(vtp)]
            og = twin_shop_voucher(r, vg, dollars=24, clear_shop_cards=(i % 2 == 0))
            ot = twin_shop_voucher(r, vt, dollars=24, clear_shop_cards=(i % 2 == 0))
            ob = twin_shop_voucher(r, vg, dollars=6, clear_shop_cards=(i % 2 == 0))
            # [Audit #16 P0] Already-redeemed S-tier Voucher in `VOUCHERS (1):` with EMPTY `SHOP VOUCHERS:` (prevents infinite illegal redeem_voucher loop!)
            pv_alr = copy.deepcopy(r["pv"])
            pv_alr.setdefault("game", {})["dollars"] = 24
            pv_alr["vouchers"] = [vg]
            pv_alr.setdefault("shop", {})["vouchers"] = []
            if i % 2 == 0:
                pv_alr["shop"]["jokers"] = []
            o_alr = render_player_view(pv_alr, _rebuild_shop_legal(pv_alr), enable_macros=True)
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl
            sp = cap_fn(f"n20_p_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, REDE_TOK, "next", l2a_paths, obs_ov=og)
            st = cap_fn(f"n20_nt_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, REDE_TOK, "next", l2a_paths, obs_ov=ot)
            sa = cap_fn(f"n20_na_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, REDE_TOK, "next", l2a_paths, obs_ov=o_alr)
            sb = cap_fn(f"n20_nb_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, REDE_TOK, "next", l2a_paths, obs_ov=ob)
            if tag == "tr":
                vg_trp.append(sp); vg_trp_n.extend([st, sa]); vg_brk_n.append(sb)
                if i in (0, 1, 4, 5):
                    vg_brk_n.append(cap_fn(f"n20_ws0_{tag}_{i}", r, "", REDE_TOK, "next", l2a_paths, obs_ov=og))
                    vg_brk_n.append(cap_fn(f"n20_wsm_{tag}_{i}", r, "Best move:", REDE_TOK, "next", l2a_paths, obs_ov=og))
            else:
                vg_vap.append(sp); vg_van.extend([st, sa, sb])
                if i < 2:
                    vg_van.append(cap_fn(f"n20_ws0_{tag}_{i}", r, "", REDE_TOK, "next", l2a_paths, obs_ov=og))
    _log_rule(
        bank.add_rule(
            name="N20_shop_redeem_s_voucher",
            pos_h=[s["h39"] for s in vg_trp],
            pos_g=[ge_fn(s) for s in vg_trp],
            pos_v=[uh.v_orth_pair(s["rms"], REDE_TOK, "next", protect_toks=[t for t in PROT_SHOP if t not in (REDE_TOK, "next")])[0] for s in vg_trp],
            pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in vg_trp],
            neg_h=[s["h39"] for s in vg_trp_n],
            bg_neg_h=other_sites_fn("tr", {"s_tp"}),
            cond2_pos_h=[s["h39"] for s in (vg_trp + vg_trp_n[:4])],
            cond2_neg_h=[s["h39"] for s in vg_brk_n],
            val_pos_h=[s["h39"] for s in vg_vap],
            val_pos_g=[ge_fn(s) for s in vg_vap],
            val_neg_h=[s["h39"] for s in vg_van] + other_sites_fn("va", {"s_tp"}),
        ),
        reps,
    )

    # --- N21: Factored Hardware AND (`w_gate`: `[Tarot, Joker]` vs `[Joker, Tarot]`, `w_up`: `$12` affordable vs `$4` & wrong sites!) ---
    jt_trp, jt_mir_n, jt_brk_n, jt_vap, jt_van = [], [], [], [], []
    for tag, pool, jp, cp in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_CONSUMABLES),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_CONSUMABLES),
    ):
        for i, (r, cl) in enumerate(pool):
            jk = jp[i % len(jp)]
            tk = cp[i % len(cp)]
            owned = [jp[(i + 2) % len(jp)]]
            ct_c = 5 if (i % 2 == 1) else 3
            cj_c = 5 if (i % 2 == 1) else 6

            def _mk_jt(tf: bool, dol: int, ctc: int = ct_c, cjc: int = cj_c, full5: bool = False) -> str:
                pv = copy.deepcopy(r["pv"])
                pv.setdefault("game", {})["dollars"] = dol
                pv["game"]["joker_slots"] = 5
                pv["jokers"] = [_mk_joker(jp[(i + k) % len(jp)]) for k in range(5)] if full5 else [_mk_joker(k) for k in owned]
                pv.setdefault("shop", {})["jokers"] = (
                    [_mk_cons(tk, cost=ctc), _mk_joker(jk, cost=cjc)]
                    if tf
                    else [_mk_joker(jk, cost=cjc), _mk_cons(tk, cost=ctc)]
                )
                return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)

            o_pos = _mk_jt(True, 12)
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl
            sp = cap_fn(f"n21_p_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=o_pos)
            sm = cap_fn(f"n21_nm_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=_mk_jt(False, 12))
            sb = cap_fn(f"n21_nb_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=_mk_jt(True, 4, 3, 6))
            # [Audit #16 P0] 5/5 Jokers: Tarot [0] is legal, Joker [1] is ILLEGAL!
            s5 = cap_fn(f"n21_n5_{tag}_{i}", r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths, obs_ov=_mk_jt(True, 12, full5=True))
            if tag == "tr":
                jt_trp.append(sp); jt_mir_n.append(sm); jt_brk_n.extend([sb, s5])
                if i in (0, 1, 4, 5):
                    jt_brk_n.append(cap_fn(f"n21_ws0_{tag}_{i}", r, "", "1", "0", l2a_paths, obs_ov=o_pos))
                    jt_brk_n.append(cap_fn(f"n21_wsm_{tag}_{i}", r, "Best move:", "1", "0", l2a_paths, obs_ov=o_pos))
                    jt_brk_n.append(cap_fn(f"n21_wst_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "1", "0", l2a_paths, obs_ov=o_pos))
            else:
                jt_vap.append(sp); jt_van.extend([sm, sb, s5])
                if i < 2:
                    jt_van.append(cap_fn(f"n21_ws0_{tag}_{i}", r, "", "1", "0", l2a_paths, obs_ov=o_pos))
    _log_rule(
        bank.add_rule(
            name="N21_shop_joker1_over_tarot0",
            pos_h=[s["h39"] for s in jt_trp],
            pos_g=[ge_fn(s) for s in jt_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "1", "0", protect_toks=["2", "3", "4", "}"])[0] for s in jt_trp],
            pos_shifts=[max(5.0, -s["margin"] + 3.0) for s in jt_trp],
            neg_h=[s["h39"] for s in jt_mir_n],
            bg_neg_h=other_sites_fn("tr", {"s_bi"}),
            cond2_pos_h=[s["h39"] for s in (jt_trp + jt_mir_n[:4])],
            cond2_neg_h=[s["h39"] for s in jt_brk_n],
            val_pos_h=[s["h39"] for s in jt_vap],
            val_pos_g=[ge_fn(s) for s in jt_vap],
            val_neg_h=[s["h39"] for s in jt_van] + other_sites_fn("va", {"s_bi"}),
        ),
        reps,
    )

    # --- N22: Joker Ordering `[pure_xMult, pure_+Mult] -> swap_joker` (Audit #14 P0-5: NO Blueprint/Brainstorm/Baron/Chips + anti-loop negs!) ---
    prot_sw = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "use", "sell", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    sw_trp, sw_trn, sw_vap, sw_van = [], [], [], []
    for tag, pool, xmp, pmp, pp, nn in (
        ("tr", tr_hcl[:8], TRAIN_PURE_XMULT_JOKERS, TRAIN_PURE_PLUSMULT_JOKERS, sw_trp, sw_trn),
        ("va", va_hcl[:4], VAL_PURE_XMULT_JOKERS, VAL_PURE_PLUSMULT_JOKERS, sw_vap, sw_van),
    ):
        for i, (r, cl) in enumerate(pool):
            xm = xmp[i % len(xmp)]
            xm2 = xmp[(i + 1) % len(xmp)]
            pm = pmp[i % len(pmp)]
            pm2 = pmp[(i + 1) % len(pmp)]
            # Mix 2-joker and 3-joker rosters where xMult sits strictly LEFT of +Mult
            o_bad = twin_joker_order_combat(r, [xm, pm] if (i % 2 == 0) else [pm2, xm, pm])
            o_ok = twin_joker_order_combat(r, [pm, xm] if (i % 2 == 0) else [pm2, pm, xm])
            o_allfl = twin_joker_order_combat(r, [pm, pm2])
            o_allxm = twin_joker_order_combat(r, [xm, xm2])
            o_bp = twin_joker_order_combat(r, ["j_blueprint", pm])
            pp.append(cap_fn(f"n22_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "swap", "play", l2a_paths, obs_ov=o_bad))
            nn.append(cap_fn(f"n22_nok_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "swap", "play", l2a_paths, obs_ov=o_ok))
            nn.append(cap_fn(f"n22_nfl_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "swap", "play", l2a_paths, obs_ov=o_allfl))
            nn.append(cap_fn(f"n22_nxm_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "swap", "play", l2a_paths, obs_ov=o_allxm))
            nn.append(cap_fn(f"n22_nbp_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "swap", "play", l2a_paths, obs_ov=o_bp))
            if i < 4:
                nn.append(cap_fn(f"n22_ws0_{tag}_{i}", r, "", "swap", "play", l2a_paths, obs_ov=o_bad))
                nn.append(cap_fn(f"n22_wsc_{tag}_{i}", r, cl, "swap", "play", l2a_paths, obs_ov=o_bad))
    _log_rule(
        bank.add_rule(
            name="N22_combat_joker_order_swap",
            pos_h=[s["h39"] for s in sw_trp],
            pos_g=[ge_fn(s) for s in sw_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "swap", "play", protect_toks=prot_sw)[0] for s in sw_trp],
            pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in sw_trp],
            neg_h=[s["h39"] for s in sw_trn],
            bg_neg_h=other_sites_fn("tr", {"h_tp"}),
            min_ridge_gate=0.0025,
            val_pos_h=[s["h39"] for s in sw_vap],
            val_pos_g=[ge_fn(s) for s in sw_vap],
            val_neg_h=[s["h39"] for s in sw_van] + other_sites_fn("va", {"h_tp"}),
        ),
        reps,
    )
    return reps


def add_ante4to8_boss_neurons(
    *,
    bank: L39SwiGLURuleBank,
    uh: Qwen36UnembedHelper,
    cap_fn: Any,
    ge_fn: Any,
    l2a_paths: list[str],
    hand_opener: str,
    l1_opener: str | None = None,
    l2_op_prefix_fn: Any = None,
    op_site_key: str = "h_op",
    tr_hcl: list[tuple[dict, str]],
    va_hcl: list[tuple[dict, str]],
    tr_pr_cl: list[tuple[dict, str]],
    va_pr_cl: list[tuple[dict, str]],
    tr_st_cl: list[tuple[dict, str]],
    va_st_cl: list[tuple[dict, str]],
    other_sites_fn: Any,
) -> list[dict[str, Any]]:
    """Append Audit-#12 Ante 4->8 Killer Boss Circuits into `E_bal` (12 disjoint neurons!):

      - `N_Bell_scratch_forced` + `N_Bell_f0..f7`: Cerulean Bell 0-forfeit guarantee across all 8 card slots!
      - `N_Eye_scratch_avoid`: Snap FullAttn back to Line 3 `Eye played:...` right after `hand_opener`!
      - `N_Mouth_scratch_locked`: Snap FullAttn back to Line 3 `Mouth locked:...` right after `hand_opener`!
      - `N_Needle_AND_weak_Dge1_disc`: Hardware AND gate (`The Needle ∧ Pair/HC ∧ D>=1`) -> `discard` > `play`!
    """
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    reps: list[dict[str, Any]] = []
    OP_PROT = list(dict.fromkeys(_ft(t) for t in ["<tool_call>", "\n", "Pair", "Two", "Three", "Flush", "Straight", "High", "None", "0", "1", "2", "3", "4", "5", "6", "7"]))
    def _op_pfx(r: dict, cl: str) -> str:
        return l2_op_prefix_fn(r, cl) if l2_op_prefix_fn is not None else hand_opener

    # 1. Cerulean Bell Scratchpad Booster (`_op_pfx` -> " Forced") — filter to hands with >= 8 cards (Audit #14 P0-3!)
    tr_hcl8 = [(r, cl) for r, cl in tr_hcl if len(r["pv"].get("hand") or []) >= 8] or tr_hcl
    va_hcl8 = [(r, cl) for r, cl in va_hcl if len(r["pv"].get("hand") or []) >= 8] or va_hcl
    bs_trp, bs_trn, bs_vap, bs_van = [], [], [], []
    for tag, pool, jp, pp, nn in (
        ("tr", tr_hcl8[:8], TRAIN_FLAT_JOKERS, bs_trp, bs_trn),
        ("va", va_hcl8[:4], VAL_FLAT_JOKERS, bs_vap, bs_van),
    ):
        for i, (r, cl) in enumerate(pool):
            j4 = [jp[(i + k) % len(jp)] for k in range(4)]
            enh = "m_bonus" if (i % 3 == 0) else None
            ob = twin_cerulean_bell_boss(r, forced_idx=i % 8, joker_keys=j4, disabled=False, enhance_forced=enh)
            od = twin_cerulean_bell_boss(r, forced_idx=i % 8, joker_keys=j4, disabled=True)
            op_s = _op_pfx(r, cl)
            pp.append(cap_fn(f"bell_op_p_{tag}_{i}", r, op_s, " Forced", None, l2a_paths, obs_ov=ob))
            nn.append(cap_fn(f"bell_op_nd_{tag}_{i}", r, op_s, " Forced", None, l2a_paths, obs_ov=od))
            nn.append(cap_fn(f"bell_op_ns_{tag}_{i}", r, op_s, " Forced", None, l2a_paths))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"bell_op_ws0_{tag}_{i}", r, "", " Forced", None, l2a_paths, obs_ov=ob))
                nn.append(cap_fn(f"bell_op_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Forced", None, l2a_paths, obs_ov=ob))
                if l1_opener:
                    nn.append(cap_fn(f"bell_op_wl1_{tag}_{i}", r, l1_opener, " Forced", None, l2a_paths, obs_ov=ob))
    _log_rule(
        bank.add_rule(
            name="N_Bell_scratch_forced",
            pos_h=[s["h39"] for s in bs_trp],
            pos_g=[ge_fn(s) for s in bs_trp],
            pos_v=[uh.v_orth_pure_pos(s["rms"], " Forced", [t for t in OP_PROT if t != " Forced"])[0] for s in bs_trp],
            pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in bs_trp],
            neg_h=[s["h39"] for s in bs_trn],
            bg_neg_h=other_sites_fn("tr", {op_site_key}),
            val_pos_h=[s["h39"] for s in bs_vap],
            val_pos_g=[ge_fn(s) for s in bs_vap],
            val_neg_h=[s["h39"] for s in bs_van] + other_sites_fn("va", {op_site_key}),
        ),
        reps,
    )

    # 2. Cerulean Bell 8 Disjoint Per-Index Hard Guarantees (`N_Bell_f0..f7`, Audit #14 P0-3 fixed!)
    bell_slot_tr: dict[int, list[dict]] = {f: [] for f in range(8)}
    bell_slot_va: dict[int, list[dict]] = {f: [] for f in range(8)}
    bell_dup_tr: dict[int, list[dict]] = {f: [] for f in range(8)}
    bell_dup_va: dict[int, list[dict]] = {f: [] for f in range(8)}
    bell_ws_tr: dict[int, list[dict]] = {f: [] for f in range(8)}
    nonbell_k0_tr = [cap_fn(f"nb_pl0_tr_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1", l2a_paths) for i, (r, cl) in enumerate(tr_hcl8[:4])] + [
        cap_fn(f"nb_dc0_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_hcl8[:4])
    ]
    nonbell_k0_va = [cap_fn(f"nb_pl0_va_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1", l2a_paths) for i, (r, cl) in enumerate(va_hcl8[:3])] + [
        cap_fn(f"nb_dc0_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(va_hcl8[:2])
    ]

    for f_idx in range(8):
        for k in range(3):
            r, cl = tr_hcl8[(f_idx + k) % len(tr_hcl8)]
            j4 = [TRAIN_FLAT_JOKERS[(f_idx + k + j) % len(TRAIN_FLAT_JOKERS)] for j in range(4)]
            ob = twin_cerulean_bell_boss(r, forced_idx=f_idx, joker_keys=j4, disabled=False, enhance_forced=("m_bonus" if k == 2 else None))
            if k == 0:
                cl_f = cl
            elif k == 1:
                cl_f = f"{_op_pfx(r, cl)} Forced [{f_idx}]; play best hand with [{f_idx}]."
            else:
                cl_f = f"{_op_pfx(r, cl)} Forced card [{f_idx}] must be included."
            bell_slot_tr[f_idx].append(cap_fn(f"bf{f_idx}_pl_tr_{k}", r, cl_f + "\n" + PLAY_CARDS_PREFIX, str(f_idx), None, l2a_paths, obs_ov=ob))
            if k < 2:
                bell_slot_tr[f_idx].append(cap_fn(f"bf{f_idx}_dc_tr_{k}", r, cl_f + "\n" + DISC_CARDS_PREFIX, str(f_idx), None, l2a_paths, obs_ov=ob))
            if k in (0, 1):
                # Audit #14 P0-3: Include BOTH plain AND `"Forced [f_idx]"` clauses in anti-duplicate negatives!
                bell_dup_tr[f_idx].append(cap_fn(f"bf{f_idx}_dp1_tr_{k}", r, cl_f + "\n" + PLAY_CARDS_PREFIX + f"{f_idx}, ", str(f_idx), None, l2a_paths, obs_ov=ob))
                bell_dup_tr[f_idx].append(cap_fn(f"bf{f_idx}_dp2_tr_{k}", r, cl_f + "\n" + DISC_CARDS_PREFIX + f"{f_idx}, ", str(f_idx), None, l2a_paths, obs_ov=ob))
            if k == 1:
                bell_ws_tr[f_idx].append(cap_fn(f"bf{f_idx}_wst_tr", r, cl_f + "\n" + TOOL_PREFIX, str(f_idx), None, l2a_paths, obs_ov=ob))
        for k in range(2):
            r, cl = va_hcl8[(f_idx + k) % len(va_hcl8)]
            j4 = [VAL_FLAT_JOKERS[(f_idx + k + j) % len(VAL_FLAT_JOKERS)] for j in range(4)]
            ob = twin_cerulean_bell_boss(r, forced_idx=f_idx, joker_keys=j4, disabled=False)
            cl_f = cl if k == 0 else f"{_op_pfx(r, cl)} Forced [{f_idx}] (must play or discard it)."
            pfx = PLAY_CARDS_PREFIX if k == 0 else DISC_CARDS_PREFIX
            bell_slot_va[f_idx].append(cap_fn(f"bf{f_idx}_va_{k}", r, cl_f + "\n" + pfx, str(f_idx), None, l2a_paths, obs_ov=ob))
            bell_dup_va[f_idx].append(cap_fn(f"bf{f_idx}_dp_va_{k}", r, cl_f + "\n" + pfx + f"{f_idx}, ", str(f_idx), None, l2a_paths, obs_ov=ob))

    # Audit #14 P0-3: Include BOTH plain (k=0) AND `"Forced [j]"` (k=1) in `all_bell_k0_tr`, `other_tr`, `other_va`!
    all_bell_k0_tr = [s["h39"] for f in range(8) for s in bell_slot_tr[f][:4]]
    all_bell_dup_tr = [s["h39"] for f in range(8) for s in bell_dup_tr[f]]
    for f_idx in range(8):
        other_tr = [s["h39"] for j in range(8) if j != f_idx for s in (bell_slot_tr[j][0], bell_slot_tr[j][2])]
        other_va = [s["h39"] for j in range(8) if j != f_idx for s in bell_slot_va[j]]
        prot_d = [str(d) for d in range(8) if d != f_idx] + ["]", ",", "}"]
        _log_rule(
            bank.add_rule(
                name=f"N_Bell_f{f_idx}",
                pos_h=[s["h39"] for s in bell_slot_tr[f_idx]],
                pos_g=[ge_fn(s) for s in bell_slot_tr[f_idx]],
                pos_v=[uh.v_orth_pure_pos(s["rms"], str(f_idx), prot_d)[0] for s in bell_slot_tr[f_idx]],
                pos_shifts=[max(9.0, -s["margin"] + 4.0) for s in bell_slot_tr[f_idx]],
                neg_h=other_tr + [s["h39"] for s in (bell_dup_tr[f_idx] + bell_ws_tr[f_idx] + nonbell_k0_tr)],
                bg_neg_h=other_sites_fn("tr", {"h_pl0", "h_dc"}),
                cond2_pos_h=all_bell_k0_tr,
                cond2_neg_h=all_bell_dup_tr + [s["h39"] for s in nonbell_k0_tr],
                val_pos_h=[s["h39"] for s in bell_slot_va[f_idx]],
                val_pos_g=[ge_fn(s) for s in bell_slot_va[f_idx]],
                val_neg_h=other_va + [s["h39"] for s in (bell_dup_va[f_idx] + nonbell_k0_va)] + other_sites_fn("va", {"h_pl0", "h_dc"}),
            ),
            reps,
        )

    # 3. The Eye Scratchpad Recall (`OP` -> " Avoid")
    EYE_SETS = [["Pair"], ["Two Pair"], ["Pair", "Two Pair"], ["High Card", "Pair"], ["Flush"], ["Three of a Kind"], ["Straight"], ["Pair", "Flush"]]
    ey_trp, ey_trn, ey_vap, ey_van = [], [], [], []
    for tag, pool, jp, pp, nn in (
        ("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, ey_trp, ey_trn),
        ("va", va_hcl[:4], VAL_FLAT_JOKERS, ey_vap, ey_van),
    ):
        for i, (r, cl) in enumerate(pool):
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            eh = EYE_SETS[i % len(EYE_SETS)]
            o_act = twin_eye_boss(r, eye_hands=eh, joker_keys=j3, active=True, disabled=False)
            op_s = _op_pfx(r, cl)
            pp.append(cap_fn(f"eye_p_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=o_act))
            nn.append(cap_fn(f"eye_nt1_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=twin_eye_boss(r, eye_hands=[], joker_keys=j3, active=True)))
            nn.append(cap_fn(f"eye_nd_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=twin_eye_boss(r, eye_hands=eh, joker_keys=j3, active=True, disabled=True)))
            nn.append(cap_fn(f"eye_nsm_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=twin_eye_boss(r, eye_hands=eh, joker_keys=j3, active=False)))
            nn.append(cap_fn(f"eye_nmo_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=twin_mouth_boss(r, mouth_hand=eh[0], joker_keys=j3, active=True)))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"eye_ws0_{tag}_{i}", r, "", " Avoid", None, l2a_paths, obs_ov=o_act))
                nn.append(cap_fn(f"eye_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Avoid", None, l2a_paths, obs_ov=o_act))
                if l1_opener:
                    nn.append(cap_fn(f"eye_wl1_{tag}_{i}", r, l1_opener, " Avoid", None, l2a_paths, obs_ov=o_act))
    _log_rule(
        bank.add_rule(
            name="N_Eye_scratch_avoid",
            pos_h=[s["h39"] for s in ey_trp],
            pos_g=[ge_fn(s) for s in ey_trp],
            pos_v=[uh.v_orth_pure_pos(s["rms"], " Avoid", [t for t in OP_PROT if t != " Avoid"])[0] for s in ey_trp],
            pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in ey_trp],
            neg_h=[s["h39"] for s in ey_trn],
            bg_neg_h=other_sites_fn("tr", {op_site_key}),
            val_pos_h=[s["h39"] for s in ey_vap],
            val_pos_g=[ge_fn(s) for s in ey_vap],
            val_neg_h=[s["h39"] for s in ey_van] + other_sites_fn("va", {op_site_key}),
        ),
        reps,
    )

    # 4. The Mouth Scratchpad Recall (`_op_pfx` -> " Locked")
    MOUTH_H = ["Pair", "Two Pair", "Flush", "Three of a Kind", "Straight", "High Card", "Full House", "Two Pair"]
    mo_trp, mo_trn, mo_vap, mo_van = [], [], [], []
    for tag, pool, jp, pp, nn in (
        ("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, mo_trp, mo_trn),
        ("va", va_hcl[:4], VAL_FLAT_JOKERS, mo_vap, mo_van),
    ):
        for i, (r, cl) in enumerate(pool):
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            mh = MOUTH_H[i % len(MOUTH_H)]
            o_act = twin_mouth_boss(r, mouth_hand=mh, joker_keys=j3, active=True, disabled=False)
            op_s = _op_pfx(r, cl)
            pp.append(cap_fn(f"mou_p_{tag}_{i}", r, op_s, " Locked", None, l2a_paths, obs_ov=o_act))
            nn.append(cap_fn(f"mou_nt1_{tag}_{i}", r, op_s, " Locked", None, l2a_paths, obs_ov=twin_mouth_boss(r, mouth_hand=None, joker_keys=j3, active=True)))
            nn.append(cap_fn(f"mou_nd_{tag}_{i}", r, op_s, " Locked", None, l2a_paths, obs_ov=twin_mouth_boss(r, mouth_hand=mh, joker_keys=j3, active=True, disabled=True)))
            nn.append(cap_fn(f"mou_nsm_{tag}_{i}", r, op_s, " Locked", None, l2a_paths, obs_ov=twin_mouth_boss(r, mouth_hand=mh, joker_keys=j3, active=False)))
            nn.append(cap_fn(f"mou_ney_{tag}_{i}", r, op_s, " Locked", None, l2a_paths, obs_ov=twin_eye_boss(r, eye_hands=[mh], joker_keys=j3, active=True)))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"mou_ws0_{tag}_{i}", r, "", " Locked", None, l2a_paths, obs_ov=o_act))
                nn.append(cap_fn(f"mou_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Locked", None, l2a_paths, obs_ov=o_act))
                if l1_opener:
                    nn.append(cap_fn(f"mou_wl1_{tag}_{i}", r, l1_opener, " Locked", None, l2a_paths, obs_ov=o_act))
    _log_rule(
        bank.add_rule(
            name="N_Mouth_scratch_locked",
            pos_h=[s["h39"] for s in mo_trp],
            pos_g=[ge_fn(s) for s in mo_trp],
            pos_v=[uh.v_orth_pure_pos(s["rms"], " Locked", [t for t in OP_PROT if t != " Locked"])[0] for s in mo_trp],
            pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in mo_trp],
            neg_h=[s["h39"] for s in mo_trn],
            bg_neg_h=other_sites_fn("tr", {op_site_key}),
            val_pos_h=[s["h39"] for s in mo_vap],
            val_pos_g=[ge_fn(s) for s in mo_vap],
            val_neg_h=[s["h39"] for s in mo_van] + other_sites_fn("va", {op_site_key}),
        ),
        reps,
    )

    # 5. The Needle Hardware AND Gate (`The Needle ∧ Pair ∧ D>=1` -> `discard` > `play`)
    prot_nd = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    if len(tr_pr_cl) >= 4 and len(tr_st_cl) >= 4:
        nd_trp, nd_trn, nd_d0_tr, nd_vap, nd_van = [], [], [], [], []
        for tag, prp, stp, jp, pp, nn, d0l in (
            ("tr", tr_pr_cl[:6], tr_st_cl[:6], TRAIN_FLAT_JOKERS, nd_trp, nd_trn, nd_d0_tr),
            ("va", va_pr_cl[:3], va_st_cl[:3], VAL_FLAT_JOKERS, nd_vap, nd_van, None),
        ):
            for i, (r, cl) in enumerate(prp):
                j3 = [jp[(i + k) % len(jp)] for k in range(3)]
                dl = 1 + (i % 4)
                o_act = twin_needle_boss(r, active=True, joker_keys=j3, discards_left=dl)
                o_sm = twin_needle_boss(r, active=False, joker_keys=j3, discards_left=dl)
                # [Audit #16 P0] Small Blind WITH `HUD: ... | Boss:The Needle` upcoming!
                pv_uh = copy.deepcopy(r["pv"])
                pv_uh.setdefault("game", {})["ante"] = 4
                pv_uh["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 10000, "disabled": False}
                pv_uh.setdefault("blinds", {})["Boss"] = {"key": "bl_needle", "name": "The Needle", "chips": 10000, "state": "Upcoming"}
                pv_uh["jokers"] = [_mk_joker(k) for k in j3]
                pv_uh.setdefault("current_round", {})["hands_left"] = 1
                pv_uh["current_round"]["discards_left"] = dl
                o_uh = render_player_view(pv_uh, list(r["legal_actions"]), enable_macros=True)
                o_d0 = twin_needle_boss(r, active=True, joker_keys=j3, discards_left=0)
                pp.append(cap_fn(f"ndl_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_act))
                nn.append(cap_fn(f"ndl_nsm_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_sm))
                nn.append(cap_fn(f"ndl_nuh_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_uh))
                s_d0 = cap_fn(f"ndl_nd0_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_d0)
                if d0l is not None:
                    d0l.append(s_d0)
                else:
                    nn.append(s_d0)
                if i in (0, 2, 4):
                    nn.append(cap_fn(f"ndl_ws0_{tag}_{i}", r, "", "discard", "play", l2a_paths, obs_ov=o_act))
                    nn.append(cap_fn(f"ndl_wsc_{tag}_{i}", r, cl, "discard", "play", l2a_paths, obs_ov=o_act))
            for i, (r, cl) in enumerate(stp):
                j3 = [jp[(i + k) % len(jp)] for k in range(3)]
                o_st = twin_needle_boss(r, active=True, joker_keys=j3, discards_left=1 + (i % 4))
                nn.append(cap_fn(f"ndl_nst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_st))
        _log_rule(
            bank.add_rule(
                name="N_Needle_AND_weak_Dge1_disc",
                pos_h=[s["h39"] for s in nd_trp],
                pos_g=[ge_fn(s) for s in nd_trp],
                pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=prot_nd)[0] for s in nd_trp],
                pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in nd_trp],
                neg_h=[s["h39"] for s in nd_trn],
                bg_neg_h=other_sites_fn("tr", {"h_tp"}),
                cond2_pos_h=[s["h39"] for s in nd_trp],
                cond2_neg_h=[s["h39"] for s in nd_d0_tr],
                val_pos_h=[s["h39"] for s in nd_vap],
                val_pos_g=[ge_fn(s) for s in nd_vap],
                val_neg_h=[s["h39"] for s in nd_van] + other_sites_fn("va", {"h_tp"}),
            ),
            reps,
        )
    return reps


def build_endless_expert_bank(
    *,
    expert_idx: int,
    bal_expert_idx: int | None = None,
    dw_r_bal: torch.Tensor | None = None,
    U_r39: torch.Tensor | None,
    uh: Qwen36UnembedHelper,
    cap_fn: Any,
    l2a_paths: list[str],
    l1_op: str = "Hand:",
    l2_op: str = "Verdict:",
    gen_2line_fn: Any = None,
    tr_hcl: list[tuple[dict, str]],
    va_hcl: list[tuple[dict, str]],
    tr_scl: list[tuple[dict, str]],
    va_scl: list[tuple[dict, str]],
    tr_bl: list[dict],
    va_bl: list[dict],
    ante1to8_router_negs_tr: list[dict],
    ante1to8_router_negs_va: list[dict],
    eng_tr: list[dict],
    eng_va: list[dict],
    out_dir: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build a COMPLETELY SEPARATE 2nd cold L39 expert `E_endless != E_bal` for Ante 9 -> `naneinf (1e308)`.

    Compiles 12 completely disjoint Endless neurons with mathematical `0.0000` Ante 1-8 & English bleed:
      - `E0_Endless_BigHand_skip_L1`: bypass 2-line card copy on 12+ card Serpent/Cryptid hands!
      - `N25` (`Baron+Mime` fodder `[7]` guarded to `len==8`), `N26` (`Baron+Mime k=1`), `N28` (`play > discard` guarded vs Verdant Leaf & low-King hands)
      - `N27` (`Retcon -> Serpent` guarded vs `$<10` / spent Director's Cut)
      - `N29` (`Retcon Anti-Plant` emergency reroll for face-card builds)
      - `N30a` + `N30b` (`DNA` first-hand 1-King clone, guarded vs 2nd hand / Psychic / Needle / Verdant Leaf)
      - `N31a` + `N31b` (Ante 9+ `$80+` Shop Core-7 Pivot + Controlled Roll-Down)
      - `N32a` + `N32b` (`Perkeo + Cryptid` Hold-Last & Unleash-at-e15+ Detonator)
    """
    import jackdaw.engine.actions as act

    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    def _cl_for(r: dict, fallback_cl: str, ov: str, tag_c: str) -> str:
        if gen_2line_fn is not None:
            try:
                return gen_2line_fn(r, l1_op, l2_op, tag_c, l2a_paths, obs_ov=ov)[2]
            except Exception:
                return fallback_cl
        return fallback_cl

    RER_TOK = _ft("reroll")
    REDE_TOK = _ft("redeem")
    REORD_TOK = _ft("reorder")
    L1_TOK0 = uh.tok.decode([uh.tok.encode(l1_op, add_special_tokens=False)[0]])
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, REORD_TOK, "<|im_end|>"]))
    PROT_PL = list(dict.fromkeys(_ft(x) for x in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    PROT_USE = list(dict.fromkeys(_ft(x) for x in ["discard", "sort", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    PROT_RET = [t for t in dict.fromkeys(_ft(x) for x in ["skip", "sell", "use", "buy", "open", "next", "play", "discard", "swap", "reorder", "<|im_end|>"]) if t != RER_TOK]

    # --- 1. N25 (`fodder7`, guarded to len==8), N26 (`close1`), N28 (`play > disc`, guarded vs Verdant Leaf & 0-1 King), E0 (`BigHand >=12 skip L1`) ---
    bm7_trp, bm7_trn, bm7_vap, bm7_van = [], [], [], []
    bm1_trp, bm1_trn, bm1_vap, bm1_van = [], [], [], []
    bmpl_trp, bmpl_trn, bmpl_vap, bmpl_van = [], [], [], []
    big_trp, big_trn, big_vap, big_van = [], [], [], []
    for tag, pool, jp, p7, n7, p1, n1, ppl, npl, pbg, nbg in (
        ("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, bm7_trp, bm7_trn, bm1_trp, bm1_trn, bmpl_trp, bmpl_trn, big_trp, big_trn),
        ("va", va_hcl[:4], VAL_FLAT_JOKERS, bm7_vap, bm7_van, bm1_vap, bm1_van, bmpl_vap, bmpl_van, big_vap, big_van),
    ):
        for i, (r, cl) in enumerate(pool):
            j5_nb = [jp[(i + k) % len(jp)] for k in range(5)]
            o_mix = twin_baron_mime_hand(r, all_kings=False, n_kings=5, active_serpent=False, with_burglar=False)
            o_ak = twin_baron_mime_hand(r, all_kings=True, n_kings=5, active_serpent=True, with_burglar=False)
            o_nb = twin_baron_mime_hand(r, all_kings=False, n_kings=5, active_serpent=False, with_burglar=False, joker_keys=j5_nb)
            o_bp = twin_baron_mime_hand(r, all_kings=False, n_kings=5, active_psychic=True, with_burglar=False)
            # Variable hand-size negatives for N25 (`len==7` so `[7]` is OOB, `len==10` so `[7]` is a King!)
            pv_h7 = copy.deepcopy(r["pv"]); pv_h7.setdefault("game", {})["ante"] = 16; pv_h7["jokers"] = [_mk_joker(k) for k in ["j_blueprint","j_baron","j_mime","j_brainstorm","j_dna"]]
            pv_h7["hand"] = [{"rank":"King","suit":"Spades","key":"m_steel","seal":"Red"}]*5 + [{"rank":"7","suit":"Clubs","key":"c_base"},{"rank":"3","suit":"Diamonds","key":"c_base"}]
            lg_bm = _strip_legal(r["legal_actions"], strip_jokers=True); _add_joker_legal(lg_bm, 5)
            o_h7 = render_player_view(pv_h7, lg_bm, enable_macros=True)
            # Baron+Mime + Verdant Leaf (must sell first, NOT play!) and Baron+Mime + 0 Kings (dig with discard!)
            o_vl_bm = twin_verdant_leaf_boss(r, ["j_blueprint","j_baron","j_mime","j_brainstorm","j_jolly"], disabled=False)
            pv_0k = copy.deepcopy(pv_h7); pv_0k["hand"] = [{"rank":rk,"suit":"Spades","key":"c_base"} for rk in ["Ace","Queen","Jack","9","8","6","4","2"]]
            o_0k = render_player_view(pv_0k, lg_bm, enable_macros=True)
            # Big Serpent/Cryptid hand (`len==14` Kings -> skip 2-line copy at tok0!)
            pv_big = copy.deepcopy(pv_h7); pv_big["hand"] = [{"rank":"King","suit":"Spades","key":"m_steel","seal":"Red"}] * (14 + (i % 3) * 4)
            pv_big["blind"] = {"key":"bl_serpent","name":"The Serpent","chips":1e24,"disabled":False}
            o_big = render_player_view(pv_big, lg_bm, enable_macros=True)

            cl_mix = _cl_for(r, cl, o_mix, f"emix_{tag}_{i}")
            cl_ak = _cl_for(r, cl, o_ak, f"eak_{tag}_{i}")
            cl_nb = _cl_for(r, cl, o_nb, f"enb_{tag}_{i}")
            cl_bp = _cl_for(r, cl, o_bp, f"ebp_{tag}_{i}")

            # N25: ALL 8 train / 4 val mixed hands (`len==8`, non-King at [7])
            p7.append(cap_fn(f"e25_p_{tag}_{i}", r, cl_mix + "\n" + PLAY_CARDS_PREFIX, "7", "0", l2a_paths, obs_ov=o_mix))
            n7.append(cap_fn(f"e25_nnb_{tag}_{i}", r, cl_nb + "\n" + PLAY_CARDS_PREFIX, "7", "0", l2a_paths, obs_ov=o_nb))
            n7.append(cap_fn(f"e25_npsy_{tag}_{i}", r, cl_bp + "\n" + PLAY_CARDS_PREFIX, "7", "0", l2a_paths, obs_ov=o_bp))
            n7.append(cap_fn(f"e25_nh7_{tag}_{i}", r, cl_mix + "\n" + PLAY_CARDS_PREFIX, "7", "0", l2a_paths, obs_ov=o_h7))
            n7.append(cap_fn(f"e25_na1_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "7", "0", l2a_paths))
            if i in (0, 1, 4, 5):
                n7.append(cap_fn(f"e25_wsc_{tag}_{i}", r, cl_mix + "\n" + PLAY_CARDS_PREFIX + "7", "7", "0", l2a_paths, obs_ov=o_mix))
                n7.append(cap_fn(f"e25_wst_{tag}_{i}", r, cl_mix + "\n" + TOOL_PREFIX, "7", "0", l2a_paths, obs_ov=o_mix))

            # N26: k=1 close (50% mixed `[7]`, 50% all-Kings `[0]`)
            use_ak = (i % 2 == 1)
            o_1, cl_1, c0 = (o_ak, cl_ak, "0") if use_ak else (o_mix, cl_mix, "7")
            p1.append(cap_fn(f"e26_p_{tag}_{i}", r, cl_1 + "\n" + PLAY_CARDS_PREFIX + c0, "]", ",", l2a_paths, obs_ov=o_1))
            n1.append(cap_fn(f"e26_nnb_{tag}_{i}", r, cl_nb + "\n" + PLAY_CARDS_PREFIX + c0, "]", ",", l2a_paths, obs_ov=o_nb))
            n1.append(cap_fn(f"e26_npsy_{tag}_{i}", r, cl_bp + "\n" + PLAY_CARDS_PREFIX + c0, "]", ",", l2a_paths, obs_ov=o_bp))
            n1.append(cap_fn(f"e26_nd_{tag}_{i}", r, cl_1 + "\n" + DISC_CARDS_PREFIX + c0, "]", ",", l2a_paths, obs_ov=o_1))
            n1.append(cap_fn(f"e26_na1_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + "0", "]", ",", l2a_paths))
            n1.append(cap_fn(f"e26_wse_{tag}_{i}", r, cl_1 + "\n" + PLAY_CARDS_PREFIX, "]", ",", l2a_paths, obs_ov=o_1))

            # N28: Baron+Mime `play > discard` (guarded vs Verdant Leaf & 0-King hand!)
            ppl.append(cap_fn(f"e28_p_{tag}_{i}", r, cl_1 + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths, obs_ov=o_1))
            npl.append(cap_fn(f"e28_nnb_{tag}_{i}", r, cl_nb + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths, obs_ov=o_nb))
            npl.append(cap_fn(f"e28_nvl_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths, obs_ov=o_vl_bm))
            npl.append(cap_fn(f"e28_n0k_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths, obs_ov=o_0k))
            npl.append(cap_fn(f"e28_na1_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths))
            if i in (0, 1, 4, 5):
                npl.append(cap_fn(f"e28_ws0_{tag}_{i}", r, "", "play", "discard", l2a_paths, obs_ov=o_1))
                npl.append(cap_fn(f"e28_wsc_{tag}_{i}", r, cl_1, "play", "discard", l2a_paths, obs_ov=o_1))

            # E0: Big Serpent/Cryptid hand (`>=14` cards) skips Line 1 copy at tok0!
            pbg.append(cap_fn(f"e0_p_{tag}_{i}", r, "", "<tool_call>", L1_TOK0, l2a_paths, obs_ov=o_big))
            nbg.append(cap_fn(f"e0_n8_{tag}_{i}", r, "", "<tool_call>", L1_TOK0, l2a_paths, obs_ov=o_mix))
            nbg.append(cap_fn(f"e0_na1_{tag}_{i}", r, "", "<tool_call>", L1_TOK0, l2a_paths))
            nbg.append(cap_fn(f"e0_wst_{tag}_{i}", r, TOOL_PREFIX, "<tool_call>", L1_TOK0, l2a_paths, obs_ov=o_big))

    # --- 2. N27 (`Retcon -> Serpent`, guarded vs `$<10`, spent Director's Cut) & N29 (`Retcon Anti-Plant` Emergency) ---
    NON_SERP = ["bl_wall", "bl_flint", "bl_plant", "bl_wheel", "bl_tooth", "bl_manacle", "bl_eye", "bl_mouth"]
    FINISHERS = ["bl_final_leaf", "bl_final_vessel", "bl_final_bell", "bl_final_heart", "bl_final_acorn"]
    rt_trp, rt_trn, rt_vap, rt_van = [], [], [], []
    pl_trp, pl_g1n, pl_c2n, pl_vap, pl_van = [], [], [], [], []
    for tag, bpool, spool, jp in (
        ("tr", tr_bl[:8], tr_scl[:4], TRAIN_FLAT_JOKERS),
        ("va", va_bl[:4], va_scl[:2], VAL_FLAT_JOKERS),
    ):
        for i, r in enumerate(bpool):
            bk = NON_SERP[i % len(NON_SERP)]
            fk = FINISHERS[i % len(FINISHERS)]
            o_rt = twin_retcon_boss_select(r, boss_key=bk, ante=18 + (i % 5), has_retcon=True)
            o_rt_brk = twin_retcon_boss_select(r, boss_key=bk, ante=18 + (i % 5), has_retcon=False)
            o_rt_low = twin_retcon_boss_select(r, boss_key=bk, ante=18 + (i % 5), has_retcon=True, dollars=6)
            # [Audit #17 P0] Finisher Bosses (Ante 16/24/32) NEVER reroll into The Serpent -> hard negative prevents $600->$0 bankruptcy!
            o_rt_fin = twin_retcon_boss_select(r, boss_key=fk, ante=16 if (i % 2 == 0) else 24, has_retcon=True)
            sp = cap_fn(f"e27_p_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_rt)
            ns = cap_fn(f"e27_nserp_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=twin_retcon_boss_select(r, boss_key="bl_serpent", ante=18 + (i % 5), has_retcon=True))
            nf = cap_fn(f"e27_nfin_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_rt_fin)
            nb = cap_fn(f"e27_nbrk_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_rt_brk)
            nl = cap_fn(f"e27_nlow_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_rt_low)
            na = cap_fn(f"e27_na1_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths)
            nd = cap_fn(f"e27_ndc_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=twin_retcon_boss_select(r, boss_key=bk, ante=5, has_retcon=True, joker_keys=jp[:4]))
            if tag == "tr":
                rt_trp.append(sp); rt_trn.extend([ns, nf, nb, nl, na, nd])
                if i in (0, 1, 4, 5):
                    rt_trn.append(cap_fn(f"e27_ws0_{tag}_{i}", r, "", RER_TOK, "select", l2a_paths, obs_ov=o_rt))
            else:
                rt_vap.append(sp); rt_van.extend([ns, nf, nb, nl, na, nd])

            # N29: Anti-Plant emergency reroll (`Ante 9..17` face build vs `The Plant` with `reroll_boss` legal & `$>=10`!)
            o_pl = twin_retcon_plant_emergency(r, is_plant=True, face_build=True, has_reroll_voucher=True, ante=9 + (i % 8))
            o_pl_nb = twin_retcon_plant_emergency(r, is_plant=False, face_build=True, has_reroll_voucher=True, ante=9 + (i % 8))
            o_pl_nf = twin_retcon_plant_emergency(r, is_plant=True, face_build=False, has_reroll_voucher=True, ante=9 + (i % 8))
            o_pl_nr = twin_retcon_plant_emergency(r, is_plant=True, face_build=True, has_reroll_voucher=False, ante=9 + (i % 8))
            p_pl = cap_fn(f"e29_p_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_pl)
            n_nb = cap_fn(f"e29_nnb_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_pl_nb)
            n_nf = cap_fn(f"e29_nnf_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_pl_nf)
            n_nr = cap_fn(f"e29_nnr_{tag}_{i}", r, TOOL_PREFIX, RER_TOK, "select", l2a_paths, obs_ov=o_pl_nr)
            if tag == "tr":
                pl_trp.append(p_pl); pl_g1n.extend([n_nb, n_nf]); pl_c2n.append(n_nr)
                if i in (0, 1, 4, 5):
                    pl_c2n.append(cap_fn(f"e29_ws0_{tag}_{i}", r, "", RER_TOK, "select", l2a_paths, obs_ov=o_pl))
            else:
                pl_vap.append(p_pl); pl_van.extend([n_nb, n_nf, n_nr])
        for i, (rs, cl) in enumerate(spool):
            s_sh = cap_fn(f"e27_nsh_{tag}_{i}", rs, cl + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=twin_shop_dollars(rs, 6))
            if tag == "tr":
                rt_trn.append(s_sh); pl_c2n.append(s_sh)
            else:
                rt_van.append(s_sh); pl_van.append(s_sh)

    # --- 3. N30a/b (`DNA` First-Hand 1-King Clone) ---
    dna_p_tr, dna_p_n_tr, dna_p_va, dna_p_n_va = [], [], [], []
    dna_c_tr, dna_c_g1_n, dna_c_c2_n, dna_c_va, dna_c_n_va = [], [], [], [], []
    for tag, pool in (("tr", tr_hcl[:8]), ("va", va_hcl[:4])):
        for i, (r, cl) in enumerate(pool):
            o_d1 = twin_dna_first_hand(r, has_dna=True, first_hand=True, active_psychic=False, ante=9 + (i % 6))
            o_d2 = twin_dna_first_hand(r, has_dna=True, first_hand=False, active_psychic=False, ante=9 + (i % 6))
            o_nd = twin_dna_first_hand(r, has_dna=False, first_hand=True, active_psychic=False, ante=9 + (i % 6))
            o_dp = twin_dna_first_hand(r, has_dna=True, first_hand=True, active_psychic=True, ante=9 + (i % 6))
            cl_d1 = _cl_for(r, cl, o_d1, f"edna_{tag}_{i}")
            p_pl = cap_fn(f"e30a_p_{tag}_{i}", r, cl_d1 + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths, obs_ov=o_d1)
            n_pl = cap_fn(f"e30a_nd_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths, obs_ov=o_nd)
            p_cl = cap_fn(f"e30b_p_{tag}_{i}", r, cl_d1 + "\n" + PLAY_CARDS_PREFIX + "0", "]", ",", l2a_paths, obs_ov=o_d1)
            n_h2 = cap_fn(f"e30b_nh2_{tag}_{i}", r, cl_d1 + "\n" + PLAY_CARDS_PREFIX + "0", "]", ",", l2a_paths, obs_ov=o_d2)
            n_nd = cap_fn(f"e30b_nnd_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + "0", "]", ",", l2a_paths, obs_ov=o_nd)
            n_ps = cap_fn(f"e30b_nps_{tag}_{i}", r, cl_d1 + "\n" + PLAY_CARDS_PREFIX + "0", "]", ",", l2a_paths, obs_ov=o_dp)
            n_dc = cap_fn(f"e30b_ndc_{tag}_{i}", r, cl_d1 + "\n" + DISC_CARDS_PREFIX + "0", "]", ",", l2a_paths, obs_ov=o_d1)
            n_em = cap_fn(f"e30b_nem_{tag}_{i}", r, cl_d1 + "\n" + PLAY_CARDS_PREFIX, "]", ",", l2a_paths, obs_ov=o_d1)
            if tag == "tr":
                dna_p_tr.append(p_pl); dna_p_n_tr.append(n_pl)
                dna_c_tr.append(p_cl); dna_c_g1_n.extend([n_nd, n_ps]); dna_c_c2_n.extend([n_h2, n_dc, n_em])
                if i in (0, 1, 4, 5):
                    dna_p_n_tr.append(cap_fn(f"e30a_ws0_{tag}_{i}", r, "", "play", "discard", l2a_paths, obs_ov=o_d1))
            else:
                dna_p_va.append(p_pl); dna_p_n_va.append(n_pl)
                dna_c_va.append(p_cl); dna_c_n_va.extend([n_h2, n_nd, n_ps, n_dc, n_em])

    # --- 4. N31a/b (Ante 9+ Core-7 Pivot & `$80+` Roll-Down) ---
    CORE7 = ["j_baron", "j_mime", "j_blueprint", "j_brainstorm", "j_dna", "j_burglar", "j_ring_master"]
    p31a_tr, n31a_tr, p31a_va, n31a_va = [], [], [], []
    p31b_tr, g31b_n, c31b_n, p31b_va, n31b_va = [], [], [], [], []
    for tag, spool, jp, xmp in (
        ("tr", tr_scl[:6], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS),
    ):
        for i, (r, cl) in enumerate(spool):
            c7 = CORE7[i % len(CORE7)]
            own_mix = ["j_blueprint", xmp[i % len(xmp)], xmp[(i + 1) % len(xmp)], jp[i % len(jp)], jp[(i + 1) % len(jp)]]
            own_c7 = ["j_blueprint", "j_baron", "j_mime", "j_brainstorm", "j_dna"]
            o_piv = twin_endless_shop_pivot(r, owned_jokers=own_mix, shop_jokers=[c7, jp[(i + 2) % len(jp)]], ante=10 + (i % 6), dollars=110)
            o_alr = twin_endless_shop_pivot(r, owned_jokers=own_c7, shop_jokers=[c7, jp[(i + 2) % len(jp)]], ante=10 + (i % 6), dollars=110)
            o_jnk = twin_endless_shop_pivot(r, owned_jokers=own_mix, shop_jokers=[jp[(i + 2) % len(jp)], jp[(i + 3) % len(jp)]], ante=10 + (i % 6), dollars=140)
            o_low = twin_endless_shop_pivot(r, owned_jokers=own_mix, shop_jokers=[jp[(i + 2) % len(jp)], jp[(i + 3) % len(jp)]], ante=10 + (i % 6), dollars=30)
            sp_a = cap_fn(f"e31a_p_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_piv)
            na_1 = cap_fn(f"e31a_nal_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_alr)
            na_2 = cap_fn(f"e31a_njk_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_jnk)
            sp_b = cap_fn(f"e31b_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_jnk)
            nb_1 = cap_fn(f"e31b_npv_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_piv)
            nb_2 = cap_fn(f"e31b_nal_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_alr)
            nb_3 = cap_fn(f"e31b_nlw_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_low)
            if tag == "tr":
                p31a_tr.append(sp_a); n31a_tr.extend([na_1, na_2])
                p31b_tr.append(sp_b); g31b_n.extend([nb_1, nb_2]); c31b_n.append(nb_3)
                if i in (0, 1, 3, 4):
                    n31a_tr.append(cap_fn(f"e31a_ws0_{tag}_{i}", r, "", " Sell", " Next", l2a_paths, obs_ov=o_piv))
                    c31b_n.append(cap_fn(f"e31b_ws0_{tag}_{i}", r, "", RER_TOK, "next", l2a_paths, obs_ov=o_jnk))
            else:
                p31a_va.append(sp_a); n31a_va.extend([na_1, na_2])
                p31b_va.append(sp_b); n31b_va.extend([nb_1, nb_2, nb_3])

    # --- 5. N32a/b (`Perkeo + Cryptid` Hold-Last & Unleash-at-e15+ Detonator) ---
    p32a_tr, n32a_tr, p32a_va, n32a_va = [], [], [], []
    p32b_tr, g32b_n, c32b_n, p32b_va, n32b_va = [], [], [], [], []
    for tag, pool in (("tr", tr_hcl[:6]), ("va", va_hcl[:4])):
        for i, (r, cl) in enumerate(pool):
            def _mk_pk(n_cryp: int, ante_k: int, target_c: float, hand_n: int = 8) -> str:
                pv = copy.deepcopy(r["pv"])
                pv.setdefault("game", {})["ante"] = ante_k
                pv["game"]["round"] = ante_k * 3
                pv["jokers"] = [_mk_joker(k) for k in ["j_perkeo", "j_blueprint", "j_baron", "j_mime", "j_brainstorm"]]
                pv["consumables"] = [_mk_cons("c_cryptid") for _ in range(n_cryp)]
                for ci in range(1, n_cryp):
                    pv["consumables"][ci]["edition"] = "Negative"
                pv["hand"] = [{"rank":"King","suit":"Spades","key":"m_steel","seal":"Red"}] * hand_n
                pv["blind"] = {"key":"bl_wall","name":"The Wall","chips":target_c,"disabled":False}
                lg = _strip_legal(r["legal_actions"], strip_jokers=True, strip_cons=True)
                _add_joker_legal(lg, 5)
                lg.append(act.UseConsumable(card_index=0, target_indices=None))
                return render_player_view(pv, lg, enable_macros=True)

            o_h1 = _mk_pk(1, 10 + (i % 4), 1e7, 8)
            o_un = _mk_pk(4, 22 + (i % 4), 1e20, 12)
            o_44 = _mk_pk(4, 22 + (i % 4), 1e20, 44)
            o_e0 = _mk_pk(4, 12, 1e8, 8)
            pa = cap_fn(f"e32a_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "use", l2a_paths, obs_ov=o_h1)
            na = cap_fn(f"e32a_nu_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "use", l2a_paths, obs_ov=o_un)
            pb = cap_fn(f"e32b_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_un)
            nb_1 = cap_fn(f"e32b_nh1_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_h1)
            nb_44 = cap_fn(f"e32b_n44_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_44)
            nb_e0 = cap_fn(f"e32b_ne0_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_e0)
            if tag == "tr":
                p32a_tr.append(pa); n32a_tr.append(na)
                p32b_tr.append(pb); g32b_n.append(nb_1); c32b_n.extend([nb_44, nb_e0])
                if i in (0, 1, 3, 4):
                    n32a_tr.append(cap_fn(f"e32a_ws0_{tag}_{i}", r, "", "play", "use", l2a_paths, obs_ov=o_h1))
                    c32b_n.append(cap_fn(f"e32b_ws0_{tag}_{i}", r, "", "use", "play", l2a_paths, obs_ov=o_un))
            else:
                p32a_va.append(pa); n32a_va.append(na)
                p32b_va.append(pb); n32b_va.extend([nb_1, nb_44, nb_e0])

    # --- 6. E4a (`BM_scratch_keep_kings` for ANY hand size 6..48!), E4c (`DNA_Hand1_scratch`), E5 (`Copier_Order_Swap`!) ---
    OP_PROT_E = list(dict.fromkeys(_ft(t) for t in ["<tool_call>", "\n", "Pair", "Two", "Three", "Four", "Five", "Flush", "Straight", "High", "None", "0", "1", "2", "3", "4", "5", "6", "7"]))
    PROT_SW_E = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "use", "sell", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    bms_trp, bms_trn, bms_vap, bms_van = [], [], [], []
    cop_trp, cop_trn, cop_vap, cop_van = [], [], [], []
    for tag, pool, jp in (("tr", tr_hcl[:6], TRAIN_FLAT_JOKERS), ("va", va_hcl[:4], VAL_FLAT_JOKERS)):
        for i, (r, cl) in enumerate(pool):
            def _l2p(full_cl: str) -> str:
                return full_cl.split("\n")[0] + "\n" + l2_op
            j5_nb = [jp[(i + k) % len(jp)] for k in range(5)]
            # Vary hand size across 7, 8, 10, 14 so E4a works from Ectoplasm -> Serpent!
            pv_bmv = copy.deepcopy(r["pv"]); pv_bmv.setdefault("game", {})["ante"] = 15 + (i % 6)
            pv_bmv["jokers"] = [_mk_joker(k) for k in ["j_blueprint", "j_baron", "j_mime", "j_brainstorm", "j_dna"]]
            n_k = 4 + (i % 4)
            pv_bmv["hand"] = [{"rank": "King", "suit": "Spades", "key": "m_steel", "seal": "Red"}] * n_k + [
                {"rank": rk, "suit": "Clubs", "key": "c_base"} for rk in ["9", "6", "3"][: 1 + (i % 3)]
            ]
            lg_v = _strip_legal(r["legal_actions"], strip_jokers=True); _add_joker_legal(lg_v, 5)
            o_bmv = render_player_view(pv_bmv, lg_v, enable_macros=True)
            o_nbv = twin_baron_mime_hand(r, all_kings=False, n_kings=5, active_serpent=False, joker_keys=j5_nb)
            o_psyv = twin_baron_mime_hand(r, all_kings=False, n_kings=5, active_psychic=True)
            cl_bmv = _cl_for(r, cl, o_bmv, f"ebmv_{tag}_{i}")
            cl_nbv = _cl_for(r, cl, o_nbv, f"enbv_{tag}_{i}")
            cl_psyv = _cl_for(r, cl, o_psyv, f"epsyv_{tag}_{i}")
            sp_s = cap_fn(f"e4a_p_{tag}_{i}", r, _l2p(cl_bmv), " Keep", None, l2a_paths, obs_ov=o_bmv)
            sn_1 = cap_fn(f"e4a_nnb_{tag}_{i}", r, _l2p(cl_nbv), " Keep", None, l2a_paths, obs_ov=o_nbv)
            sn_2 = cap_fn(f"e4a_nps_{tag}_{i}", r, _l2p(cl_psyv), " Keep", None, l2a_paths, obs_ov=o_psyv)
            sn_3 = cap_fn(f"e4a_na1_{tag}_{i}", r, _l2p(cl), " Keep", None, l2a_paths)
            # E5: Copier ordering (`Blueprint` at rightmost slot or left of non-scoring `Burglar` vs left of `Baron`/`Mime`!)
            o_cbad = twin_joker_order_combat(r, ["j_baron", "j_mime", "j_dna", "j_brainstorm", "j_blueprint"] if (i % 2 == 0) else ["j_blueprint", "j_burglar", "j_baron", "j_mime", "j_brainstorm"])
            o_cok = twin_joker_order_combat(r, ["j_blueprint", "j_baron", "j_mime", "j_brainstorm", "j_dna"] if (i % 2 == 0) else ["j_baron", "j_blueprint", "j_mime", "j_brainstorm", "j_burglar"])
            sp_c = cap_fn(f"e5_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "swap", "play", l2a_paths, obs_ov=o_cbad)
            sn_c1 = cap_fn(f"e5_nok_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "swap", "play", l2a_paths, obs_ov=o_cok)
            sn_c2 = cap_fn(f"e5_na1_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "swap", "play", l2a_paths)
            if tag == "tr":
                bms_trp.append(sp_s); bms_trn.extend([sn_1, sn_2, sn_3])
                cop_trp.append(sp_c); cop_trn.extend([sn_c1, sn_c2])
                if i in (0, 1, 3, 4):
                    bms_trn.append(cap_fn(f"e4a_wl1_{tag}_{i}", r, l1_op, " Keep", None, l2a_paths, obs_ov=o_bmv))
                    cop_trn.append(cap_fn(f"e5_ws0_{tag}_{i}", r, "", "swap", "play", l2a_paths, obs_ov=o_cbad))
            else:
                bms_vap.append(sp_s); bms_van.extend([sn_1, sn_2, sn_3])
                cop_vap.append(sp_c); cop_van.extend([sn_c1, sn_c2])

    # Bind E_endless router ONLY to Endless positive sites, STRICTLY OFF on ALL Ante 1-8 & English!
    end_pos_r = bm7_trp + bm1_trp + bmpl_trp + big_trp + rt_trp + pl_trp + dna_p_tr + dna_c_tr + p31a_tr + p31b_tr + p32a_tr + p32b_tr + bms_trp + cop_trp
    end_neg_r = ante1to8_router_negs_tr + eng_tr
    pos_sh = [max(2.5, float(torch.topk(s["z39"], k=4).values[-1].item() - s["z39"][expert_idx].item()) + 0.8) for s in end_pos_r]
    neg_cap = [min(-0.5, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][expert_idx].item()) - 2.5) for s in end_neg_r]
    neg_w = [240.0 / max(1, len(ante1to8_router_negs_tr))] * len(ante1to8_router_negs_tr) + [160.0 / max(1, len(eng_tr))] * len(eng_tr)
    dw_e, rm_e = solve_onesided_margin_vec(
        pos_h=[s["h39"] for s in end_pos_r], pos_targets=pos_sh,
        neg_h=[s["h39"] for s in end_neg_r], neg_caps=neg_cap, neg_weights=neg_w,
        U_eng=U_r39, lam_pos=48.0, lam_neg=240.0, lam_ridge_rel=0.008,
    )

    def _ge_end(s: dict) -> float:
        zn = s["z39"].clone()
        # [Audit #13] Exact dual-router renormalization when E_bal + E_endless co-activate!
        if bal_expert_idx is not None and dw_r_bal is not None:
            zn[bal_expert_idx] += float(torch.dot(dw_r_bal, s["h39"]).item())
        zn[expert_idx] += float(torch.dot(dw_e, s["h39"]).item())
        top8_v, top8_i = torch.topk(zn, k=8)
        ids = top8_i.tolist()
        if expert_idx not in ids:
            return 0.0
        return float(torch.softmax(top8_v, dim=0)[ids.index(expert_idx)].item())

    va_pos_all = bm7_vap + bm1_vap + bmpl_vap + big_vap + rt_vap + pl_vap + dna_p_va + dna_c_va + p31a_va + p31b_va + p32a_va + p32b_va + bms_vap + cop_vap
    va_hits = sum(1 for s in va_pos_all if _ge_end(s) > 0.0)
    a18_leaks = sum(1 for s in ante1to8_router_negs_va if _ge_end(s) > 0.0)
    eng_leaks = sum(1 for s in eng_va if _ge_end(s) > 0.0)
    print(f"  [E_endless L39 E{expert_idx}] norm={rm_e['norm']:.4f} val_top8={va_hits}/{len(va_pos_all)} ante1to8_leaks={a18_leaks}/{len(ante1to8_router_negs_va)} eng_leaks={eng_leaks}/{len(eng_va)}", flush=True)

    p_r_end = out_dir / "router_l39_endless.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{expert_idx}": dw_e.float()}, "meta": {"layer": 39, "expert": expert_idx, "va_hits": va_hits, "a18_leaks": a18_leaks, "eng_leaks": eng_leaks}}, p_r_end)

    ebank = L39SwiGLURuleBank(expert_idx=expert_idx, U_router_eng_39=U_r39, layer_idx=39)
    reps: list[dict[str, Any]] = []
    bg_tr = [s["h39"] for s in (ante1to8_router_negs_tr[:18] + eng_tr[:4])]
    bg_va = [s["h39"] for s in (ante1to8_router_negs_va[:10] + eng_va[:4])]

    _log_rule(ebank.add_rule(
        name="E0_Endless_BigHand_skip_L1",
        pos_h=[s["h39"] for s in big_trp], pos_g=[_ge_end(s) for s in big_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "<tool_call>", L1_TOK0)[0] for s in big_trp],
        pos_shifts=[max(14.0, -s["margin"] + 9.0) for s in big_trp],
        neg_h=[s["h39"] for s in big_trn], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in big_vap], val_pos_g=[_ge_end(s) for s in big_vap],
        val_neg_h=[s["h39"] for s in big_van] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N25_Endless_BaronMime_fodder7",
        pos_h=[s["h39"] for s in bm7_trp], pos_g=[_ge_end(s) for s in bm7_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "7", "0", protect_toks=["1","2","3","4","5","6","]",","])[0] for s in bm7_trp],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in bm7_trp],
        neg_h=[s["h39"] for s in bm7_trn], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in bm7_vap], val_pos_g=[_ge_end(s) for s in bm7_vap],
        val_neg_h=[s["h39"] for s in bm7_van] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N26_Endless_BaronMime_close1",
        pos_h=[s["h39"] for s in bm1_trp], pos_g=[_ge_end(s) for s in bm1_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "]", ",", protect_toks=["0","1","2","3","4","5","6","7","8","9"])[0] for s in bm1_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in bm1_trp],
        neg_h=[s["h39"] for s in bm1_trn], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in bm1_vap], val_pos_g=[_ge_end(s) for s in bm1_vap],
        val_neg_h=[s["h39"] for s in bm1_van] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N27_Endless_Retcon_Serpent",
        pos_h=[s["h39"] for s in rt_trp], pos_g=[_ge_end(s) for s in rt_trp],
        pos_v=[uh.v_orth_pair(s["rms"], RER_TOK, "select", protect_toks=PROT_RET)[0] for s in rt_trp],
        pos_shifts=[max(7.0, -s["margin"] + 3.5) for s in rt_trp],
        neg_h=[s["h39"] for s in rt_trn], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in rt_vap], val_pos_g=[_ge_end(s) for s in rt_vap],
        val_neg_h=[s["h39"] for s in rt_van] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N28_Endless_BaronMime_play_over_disc",
        pos_h=[s["h39"] for s in bmpl_trp], pos_g=[_ge_end(s) for s in bmpl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "play", "discard", protect_toks=PROT_PL)[0] for s in bmpl_trp],
        pos_shifts=[max(8.5, -s["margin"] + 4.5) for s in bmpl_trp],
        neg_h=[s["h39"] for s in bmpl_trn], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in bmpl_vap], val_pos_g=[_ge_end(s) for s in bmpl_vap],
        val_neg_h=[s["h39"] for s in bmpl_van] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N29_Endless_Retcon_AntiPlant",
        pos_h=[s["h39"] for s in pl_trp], pos_g=[_ge_end(s) for s in pl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], RER_TOK, "select", protect_toks=PROT_RET)[0] for s in pl_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.0) for s in pl_trp],
        neg_h=[s["h39"] for s in pl_g1n], bg_neg_h=bg_tr,
        cond2_pos_h=[s["h39"] for s in pl_trp],
        cond2_neg_h=[s["h39"] for s in pl_c2n],
        val_pos_h=[s["h39"] for s in pl_vap], val_pos_g=[_ge_end(s) for s in pl_vap],
        val_neg_h=[s["h39"] for s in pl_van] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N30a_Endless_DNA_play_over_disc",
        pos_h=[s["h39"] for s in dna_p_tr], pos_g=[_ge_end(s) for s in dna_p_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "play", "discard", protect_toks=PROT_PL)[0] for s in dna_p_tr],
        pos_shifts=[max(7.0, -s["margin"] + 3.5) for s in dna_p_tr],
        neg_h=[s["h39"] for s in dna_p_n_tr], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in dna_p_va], val_pos_g=[_ge_end(s) for s in dna_p_va],
        val_neg_h=[s["h39"] for s in dna_p_n_va] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N30b_Endless_DNA_close1",
        pos_h=[s["h39"] for s in dna_c_tr], pos_g=[_ge_end(s) for s in dna_c_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "]", ",", protect_toks=["0","1","2","3","4","5","6","7"])[0] for s in dna_c_tr],
        pos_shifts=[max(7.0, -s["margin"] + 3.5) for s in dna_c_tr],
        neg_h=[s["h39"] for s in dna_c_g1_n], bg_neg_h=bg_tr,
        cond2_pos_h=[s["h39"] for s in dna_c_tr],
        cond2_neg_h=[s["h39"] for s in dna_c_c2_n],
        val_pos_h=[s["h39"] for s in dna_c_va], val_pos_g=[_ge_end(s) for s in dna_c_va],
        val_neg_h=[s["h39"] for s in dna_c_n_va] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N31a_Endless_Shop_Pivot_Core7",
        pos_h=[s["h39"] for s in p31a_tr], pos_g=[_ge_end(s) for s in p31a_tr],
        pos_v=[uh.v_orth_pair(s["rms"], " Sell", " Next", protect_toks=["<tool_call>", "<|im_end|>"])[0] for s in p31a_tr],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in p31a_tr],
        neg_h=[s["h39"] for s in n31a_tr], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in p31a_va], val_pos_g=[_ge_end(s) for s in p31a_va],
        val_neg_h=[s["h39"] for s in n31a_va] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N31b_Endless_Shop_RollDown_80plus",
        pos_h=[s["h39"] for s in p31b_tr], pos_g=[_ge_end(s) for s in p31b_tr],
        pos_v=[uh.v_orth_pair(s["rms"], RER_TOK, "next", protect_toks=[t for t in PROT_SHOP if t not in (RER_TOK, "next")])[0] for s in p31b_tr],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in p31b_tr],
        neg_h=[s["h39"] for s in g31b_n], bg_neg_h=bg_tr,
        cond2_pos_h=[s["h39"] for s in p31b_tr],
        cond2_neg_h=[s["h39"] for s in c31b_n],
        val_pos_h=[s["h39"] for s in p31b_va], val_pos_g=[_ge_end(s) for s in p31b_va],
        val_neg_h=[s["h39"] for s in n31b_va] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N32a_Endless_Perkeo_Hold_Cryptid",
        pos_h=[s["h39"] for s in p32a_tr], pos_g=[_ge_end(s) for s in p32a_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "use", PROT_USE)[0] for s in p32a_tr],
        pos_shifts=[7.5] * len(p32a_tr),
        neg_h=[s["h39"] for s in n32a_tr], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in p32a_va], val_pos_g=[_ge_end(s) for s in p32a_va],
        val_neg_h=[s["h39"] for s in n32a_va] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="N32b_Endless_Perkeo_Unleash_Cryp",
        pos_h=[s["h39"] for s in p32b_tr], pos_g=[_ge_end(s) for s in p32b_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "use", "play", protect_toks=PROT_USE)[0] for s in p32b_tr],
        pos_shifts=[max(7.5, -s["margin"] + 4.0) for s in p32b_tr],
        neg_h=[s["h39"] for s in g32b_n], bg_neg_h=bg_tr,
        cond2_pos_h=[s["h39"] for s in p32b_tr],
        cond2_neg_h=[s["h39"] for s in c32b_n],
        val_pos_h=[s["h39"] for s in p32b_va], val_pos_g=[_ge_end(s) for s in p32b_va],
        val_neg_h=[s["h39"] for s in n32b_va] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="E4a_Endless_BM_scratch_keep_K",
        pos_h=[s["h39"] for s in bms_trp], pos_g=[_ge_end(s) for s in bms_trp],
        pos_v=[uh.v_orth_pure_pos(s["rms"], " Keep", [t for t in OP_PROT_E if t != " Keep"])[0] for s in bms_trp],
        pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in bms_trp],
        neg_h=[s["h39"] for s in bms_trn], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in bms_vap], val_pos_g=[_ge_end(s) for s in bms_vap],
        val_neg_h=[s["h39"] for s in bms_van] + bg_va,
    ), reps)
    _log_rule(ebank.add_rule(
        name="E5_Endless_Copier_Order_Swap",
        pos_h=[s["h39"] for s in cop_trp], pos_g=[_ge_end(s) for s in cop_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "swap", "play", protect_toks=PROT_SW_E)[0] for s in cop_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in cop_trp],
        neg_h=[s["h39"] for s in cop_trn], bg_neg_h=bg_tr,
        val_pos_h=[s["h39"] for s in cop_vap], val_pos_g=[_ge_end(s) for s in cop_vap],
        val_neg_h=[s["h39"] for s in cop_van] + bg_va,
    ), reps)

    deltas_e, meta_e = ebank.export_deltas()
    p_b_end = out_dir / "l39_endless_bank.pt"
    torch.save({"deltas": deltas_e, "meta": meta_e}, p_b_end)
    return p_r_end, p_b_end, meta_e
