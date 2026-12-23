r"""Cycle 59 High-EV Ante 2->8 Pack & Economy Expansion (`src/build_c59_pack_and_econ_neurons.py`).

Implements Audit #13's top-ranked unbuilt Ante 2->8 EV rules as completely disjoint L39 SwiGLU neurons inside `E_bal`:
  - `N15b_shop_Buy_Hermit_Temp_Planet` + `N15c_shop_buy_and_use_split` (Rank #1 EV: instant bankroll compounding &
    MostPlayed Planet scaling — works even at `5/5` Jokers + `2/2` Consumables where `buy_card` is illegal!)
  - `P0..P3` (`Best pick:` 1-clause `pack_opening` scratchpad, Rank #3 EV: solves pack index `[0..4]` selection
    across Buffoon/Celestial/Arcana/Standard/Spectral + exact `targets` count & `Aura` editionless targeting!)
  - `N23_shop_save25_over_junk` (Rank #5 EV: preserves `$25` interest floor at `3/5..4/5` Jokers by skipping
    mediocre flat common Jokers at `$16..$29`, while strictly protecting `0..2/5`, `X\d`/Copiers, Hermit/Temperance,
    S-tier Vouchers, and Celestial/Arcana/Spectral packs!)
  - `N10b_combat_use_enh_tarot` (Honorable Mention #6: uses held `Chariot`/`Justice`/`Empress`/`Hierophant`/
    `Devil`/`Magician`/`Tower` in combat, strictly excluding `Cerulean Bell`, `Death`, `Hanged Man`, `Strength`, `0/2`!)
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
import torch

from src.human_balatro_env import render_player_view
from src.solver_35b import Qwen36UnembedHelper
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_FLAT_JOKERS,
    TRAIN_TARGET0_CONSUMABLES,
    TRAIN_XMULT_JOKERS,
    VAL_FLAT_JOKERS,
    VAL_TARGET0_CONSUMABLES,
    VAL_XMULT_JOKERS,
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    _strip_legal,
    twin_add_consumable_combat,
    twin_cerulean_bell_boss,
    twin_clear_consumables_combat,
    twin_shop_joker_slots,
)

TOOL_PREFIX = '<tool_call>\n{"name": "'
BUY_NAME_PREFIX = '<tool_call>\n{"name": "buy'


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


def get_bau_split(uh: Qwen36UnembedHelper) -> tuple[str, str, str]:
    """Return `(BAU_PROBE_PFX, BAU_TOK, BC_TOK)` for exact BPE divergence of `buy_and_use` vs `buy_card`."""
    bau_ids = uh.tok.encode("buy_and_use", add_special_tokens=False)
    bc_ids = uh.tok.encode("buy_card", add_special_tokens=False)
    buy_ids = uh.tok.encode("buy", add_special_tokens=False)
    div_i = len(buy_ids)
    while div_i < min(len(bau_ids), len(bc_ids)) and bau_ids[div_i] == bc_ids[div_i]:
        div_i += 1
    bau_pfx_ext = uh.tok.decode(bau_ids[len(buy_ids):div_i])
    return BUY_NAME_PREFIX + bau_pfx_ext, uh.tok.decode([bau_ids[div_i]]), uh.tok.decode([bc_ids[div_i]])


def add_shop_econ_and_buy_and_use_neurons(
    *,
    bank: L39SwiGLURuleBank,
    uh: Qwen36UnembedHelper,
    cap_fn: Any,
    ge_fn: Any,
    l2a_paths: list[str],
    tr_scl: list[tuple[dict, str]],
    va_scl: list[tuple[dict, str]],
    other_sites_fn: Any,
) -> list[dict[str, Any]]:
    """Compile Rank #1 (`N15b`, `N15c` Hermit/Temperance/Planet `buy_and_use`) and Rank #5 (`N23` `$25` interest guard)."""
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    # Dynamically detect exact BPE split of `"buy_and_use"` vs `"buy_card"` right after `"buy"`!
    BAU_PROBE_PFX, BAU_TOK, BC_TOK = get_bau_split(uh)
    print(f"  [BAU SPLIT] pfx={BAU_PROBE_PFX!r} BAU_TOK={BAU_TOK!r} BC_TOK={BC_TOK!r}", flush=True)

    reps: list[dict[str, Any]] = []
    NEUT_SH = ["Best move: Buy and use consumable.", "Best move: Check shop items.", "Best move: Evaluate economy card.", "Best move: Review shop cards."]
    PLANETS_TR = [("Pair", "c_mercury"), ("Two Pair", "c_uranus"), ("Three of a Kind", "c_venus")]
    PLANETS_VA = [("Flush", "c_jupiter"), ("Straight", "c_saturn"), ("Full House", "c_earth")]
    TGT_TAROTS = ["c_chariot", "c_tower", "c_lovers", "c_devil"]

    # --- N15b & N15c: Shop `The Hermit` ($>=10) / `Temperance` (>=2 Jokers) / MostPlayed Planet (`buy_and_use`!) ---
    b1_trp, b1_trn, b1_vap, b1_van = [], [], [], []
    b2_trp, b2_trn, b2_vap, b2_van = [], [], [], []
    for tag, pool, jp, plp, pp1, nn1, pp2, nn2 in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, PLANETS_TR, b1_trp, b1_trn, b2_trp, b2_trn),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, PLANETS_VA, b1_vap, b1_van, b2_vap, b2_van),
    ):
        for i, (r, cl) in enumerate(pool):
            def _mk_shop_cons(ckey: str, *, dol: int, n_jok: int, full_cons: bool = False, most_played: str | None = None, cost: int = 3) -> str:
                pv = copy.deepcopy(r["pv"])
                pv.setdefault("game", {})["dollars"] = dol
                pv["game"]["joker_slots"] = 5
                pv["jokers"] = [_mk_joker(jp[(i + k) % len(jp)]) for k in range(n_jok)]
                pv["consumables"] = ([_mk_cons("c_chariot"), _mk_cons("c_justice")] if full_cons else [])
                c_item = _mk_cons(ckey, cost=cost)
                j_item = _mk_joker(jp[(i + 6) % len(jp)], cost=5)
                pv.setdefault("shop", {})["jokers"] = [c_item, j_item] if (i % 2 == 0) else [j_item, c_item]
                pv["shop"]["boosters"] = []
                pv["shop"]["vouchers"] = []
                if most_played:
                    # [Audit #17 P0] `render_player_view` reads `pv["game"]["most_played_hand"]`!
                    pv["game"]["most_played_hand"] = most_played
                    pv.setdefault("hands", {}).setdefault(most_played, {"level": 1, "chips": 20, "mult": 2})["played"] = 12
                return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)

            mode = i % 3
            q = i // 3  # [Audit #17 P0] Use `q = i // 3` so dol/n_jok/planet vary across examples inside each mode!
            if mode == 0:
                o_pos = _mk_shop_cons("c_hermit", dol=14 + (q % 3) * 6, n_jok=3 + (q % 3), full_cons=(q % 2 == 1))
                o_low = _mk_shop_cons("c_hermit", dol=4 + (q % 3), n_jok=2)
            elif mode == 1:
                o_pos = _mk_shop_cons("c_temperance", dol=12 + (q % 2) * 8, n_jok=3 + (q % 3), full_cons=(q % 2 == 1))
                o_low = _mk_shop_cons("c_temperance", dol=12, n_jok=0)
            else:
                mp, pk_c = plp[q % len(plp)]
                o_pos = _mk_shop_cons(pk_c, dol=14 + (q % 2) * 8, n_jok=4 + (q % 2), full_cons=(q % 2 == 1), most_played=mp)
                o_low = _mk_shop_cons(TGT_TAROTS[i % len(TGT_TAROTS)], dol=14, n_jok=3)

            o_brk = _mk_shop_cons("c_hermit", dol=2, n_jok=3)
            o_jok = twin_shop_joker_slots(r, [jp[i % len(jp)], jp[(i + 1) % len(jp)]], shop_joker_keys=[jp[(i + 2) % len(jp)], jp[(i + 3) % len(jp)]], dollars=14)
            o_tgt = _mk_shop_cons(TGT_TAROTS[i % len(TGT_TAROTS)], dol=14, n_jok=2)
            # [Audit #14] Mixed shop `[Joker, Hermit/Planet]` where scratchpad chose the Joker -> must stay `buy_card`, NOT `buy_and_use`!
            cl_jok_buy = f"Best move: Buy Joker [1] (${5})."
            cl_u = NEUT_SH[i % len(NEUT_SH)]

            # N15b at "Best move:" -> " Buy" > " Next"
            pp1.append(cap_fn(f"n15b_p_{tag}_{i}", r, "Best move:", " Buy", " Next", l2a_paths, obs_ov=o_pos))
            nn1.append(cap_fn(f"n15b_nlow_{tag}_{i}", r, "Best move:", " Buy", " Next", l2a_paths, obs_ov=o_low))
            nn1.append(cap_fn(f"n15b_nbrk_{tag}_{i}", r, "Best move:", " Buy", " Next", l2a_paths, obs_ov=o_brk))
            if i in (0, 1, 4, 5):
                nn1.append(cap_fn(f"n15b_ws0_{tag}_{i}", r, "", " Buy", " Next", l2a_paths, obs_ov=o_pos))
                nn1.append(cap_fn(f"n15b_wst_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, " Buy", " Next", l2a_paths, obs_ov=o_pos))

            # N15c at `BAU_PROBE_PFX` -> BAU_TOK > BC_TOK
            pp2.append(cap_fn(f"n15c_p_{tag}_{i}", r, cl_u + "\n" + BAU_PROBE_PFX, BAU_TOK, BC_TOK, l2a_paths, obs_ov=o_pos))
            nn2.append(cap_fn(f"n15c_njok_{tag}_{i}", r, cl_u + "\n" + BAU_PROBE_PFX, BAU_TOK, BC_TOK, l2a_paths, obs_ov=o_jok))
            nn2.append(cap_fn(f"n15c_nmix_{tag}_{i}", r, cl_jok_buy + "\n" + BAU_PROBE_PFX, BAU_TOK, BC_TOK, l2a_paths, obs_ov=o_pos))
            nn2.append(cap_fn(f"n15c_ntgt_{tag}_{i}", r, cl_u + "\n" + BAU_PROBE_PFX, BAU_TOK, BC_TOK, l2a_paths, obs_ov=o_tgt))
            if i in (0, 1, 4, 5):
                nn2.append(cap_fn(f"n15c_ws0_{tag}_{i}", r, "", BAU_TOK, BC_TOK, l2a_paths, obs_ov=o_pos))
                nn2.append(cap_fn(f"n15c_wst_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, BAU_TOK, BC_TOK, l2a_paths, obs_ov=o_pos))

    _log(bank.add_rule(
        name="N15b_shop_Buy_Hermit_Temp_Planet",
        pos_h=[s["h39"] for s in b1_trp], pos_g=[ge_fn(s) for s in b1_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Buy", " Next", protect_toks=[" Open", " Sell", "<tool_call>"])[0] for s in b1_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in b1_trp],
        neg_h=[s["h39"] for s in b1_trn], bg_neg_h=other_sites_fn("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in b1_vap], val_pos_g=[ge_fn(s) for s in b1_vap],
        val_neg_h=[s["h39"] for s in b1_van] + other_sites_fn("va", {"s_bm"}),
    ), reps)

    _log(bank.add_rule(
        name="N15c_shop_buy_and_use_split",
        pos_h=[s["h39"] for s in b2_trp], pos_g=[ge_fn(s) for s in b2_trp],
        pos_v=[uh.v_orth_pair(s["rms"], BAU_TOK, BC_TOK, protect_toks=['"', "_", "<tool_call>"])[0] for s in b2_trp],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in b2_trp],
        neg_h=[s["h39"] for s in b2_trn], bg_neg_h=other_sites_fn("tr", {"s_buy"}),
        val_pos_h=[s["h39"] for s in b2_vap], val_pos_g=[ge_fn(s) for s in b2_vap],
        val_neg_h=[s["h39"] for s in b2_van] + other_sites_fn("va", {"s_buy"}),
    ), reps)

    # --- N23: `$25` Interest-Floor Guard (Audit #14 Factored Hardware AND: `w_gate`=junk+3..5/5, `w_up`=`$<=29` vs `$>=35`!) ---
    sv_trp, sv_trn, sv_rich_tr, sv_vap, sv_van = [], [], [], [], []
    for tag, pool, jp, xmp, pp, nn, rl in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, sv_trp, sv_trn, sv_rich_tr),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, sv_vap, sv_van, None),
    ):
        for i, (r, cl) in enumerate(pool):
            own34 = [jp[(i + k) % len(jp)] for k in range(3 + (i % 2))]
            own12 = [jp[(i + k) % len(jp)] for k in range(1 + (i % 2))]
            junk2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
            xm_sh = [xmp[i % len(xmp)], jp[(i + 5) % len(jp)]]
            dol_mid = 16 + (i % 4) * 4  # [Audit #17 P0] $16..$28 interest-floor band with boosters & vouchers CLEARED on `o_junk`!
            def _mk_clean_sh(own_list: list[str], shop_list: list[str], dol: int) -> str:
                pv_c = copy.deepcopy(r["pv"])
                pv_c.setdefault("game", {})["dollars"] = dol
                pv_c["game"]["joker_slots"] = 5
                pv_c["jokers"] = [_mk_joker(k) for k in own_list]
                pv_c.setdefault("shop", {})["jokers"] = [_mk_joker(k, cost=6) for k in shop_list]
                pv_c["shop"]["boosters"] = []
                pv_c["shop"]["vouchers"] = []
                return render_player_view(pv_c, _rebuild_shop_legal(pv_c), enable_macros=True)

            o_junk = _mk_clean_sh(own34, junk2, dol_mid)
            o_early = _mk_clean_sh(own12, junk2, dol_mid)
            o_xmult = _mk_clean_sh(own34, xm_sh, dol_mid)
            o_rich = _mk_clean_sh(own34, junk2, 36 + (i % 4) * 6)
            # [Audit #16] Prevent N23 tug-of-war against N15b (Hermit/Temperance/Planet) & N15 (Celestial/Arcana packs)!
            pv_pr = copy.deepcopy(r["pv"])
            pv_pr.setdefault("game", {})["dollars"] = dol_mid
            pv_pr["game"]["joker_slots"] = 5
            pv_pr["jokers"] = [_mk_joker(k) for k in own34]
            if i % 2 == 0:
                pv_pr.setdefault("shop", {})["jokers"] = [_mk_cons("c_hermit" if (i % 4 == 0) else "c_temperance", cost=3), _mk_joker(junk2[0], cost=5)]
                pv_pr["shop"]["boosters"] = []
            else:
                pv_pr.setdefault("shop", {})["jokers"] = [_mk_joker(junk2[0], cost=5), _mk_joker(junk2[1], cost=5)]
                pv_pr["shop"]["boosters"] = [{"key": "p_celestial_normal_1" if (i % 4 == 1) else "p_arcana_normal_1", "cost": 4}]
            pv_pr["shop"]["vouchers"] = []
            o_prot = render_player_view(pv_pr, _rebuild_shop_legal(pv_pr), enable_macros=True)
            pp.append(cap_fn(f"n23_p_{tag}_{i}", r, "Best move:", " Next", " Buy", l2a_paths, obs_ov=o_junk))
            nn.append(cap_fn(f"n23_ne_{tag}_{i}", r, "Best move:", " Next", " Buy", l2a_paths, obs_ov=o_early))
            nn.append(cap_fn(f"n23_nx_{tag}_{i}", r, "Best move:", " Next", " Buy", l2a_paths, obs_ov=o_xmult))
            nn.append(cap_fn(f"n23_npr_{tag}_{i}", r, "Best move:", " Next", " Buy", l2a_paths, obs_ov=o_prot))
            s_rich = cap_fn(f"n23_nr_{tag}_{i}", r, "Best move:", " Next", " Buy", l2a_paths, obs_ov=o_rich)
            if rl is not None:
                rl.append(s_rich)
            else:
                nn.append(s_rich)
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"n23_ws0_{tag}_{i}", r, "", " Next", " Buy", l2a_paths, obs_ov=o_junk))
                nn.append(cap_fn(f"n23_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Next", " Buy", l2a_paths, obs_ov=o_junk))
    _log(bank.add_rule(
        name="N23_shop_save25_over_junk",
        pos_h=[s["h39"] for s in sv_trp], pos_g=[ge_fn(s) for s in sv_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Next", " Buy", protect_toks=[" Open", " Sell", "<tool_call>"])[0] for s in sv_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in sv_trp],
        neg_h=[s["h39"] for s in sv_trn], bg_neg_h=other_sites_fn("tr", {"s_bm"}),
        cond2_pos_h=[s["h39"] for s in sv_trp],
        cond2_neg_h=[s["h39"] for s in sv_rich_tr],
        val_pos_h=[s["h39"] for s in sv_vap], val_pos_g=[ge_fn(s) for s in sv_vap],
        val_neg_h=[s["h39"] for s in sv_van] + other_sites_fn("va", {"s_bm"}),
    ), reps)

    return reps


def add_combat_targeted_tarot_neuron(
    *,
    bank: L39SwiGLURuleBank,
    uh: Qwen36UnembedHelper,
    cap_fn: Any,
    ge_fn: Any,
    l2a_paths: list[str],
    tr_hcl: list[tuple[dict, str]],
    va_hcl: list[tuple[dict, str]],
    other_sites_fn: Any,
    tr_bl: list[dict] | None = None,
    va_bl: list[dict] | None = None,
    tr_scl: list[tuple[dict, str]] | None = None,
    va_scl: list[tuple[dict, str]] | None = None,
) -> list[dict[str, Any]]:
    """Compile Honorable Mention #6: use held enhancement Tarots (`Chariot`/`Justice`/`Empress`/`Hierophant`/`Devil`/`Tower`/`Magician`).

    Strictly excludes `Cerulean Bell` (forced-card highlight cliff!), `Death` (left-to-right trap!), `Hanged Man`, `Strength`, `Cryptid`, `0/2`, and non-combat phases (`shop`/`blind_select`)!
    """
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    reps: list[dict[str, Any]] = []
    # [Audit #14 & #16] Strictly disjoint safe enhancement Tarots (NO c_tower Stone, NO c_cryptid!)
    ENH_TR = ["c_chariot", "c_justice", "c_empress", "c_heirophant"]
    ENH_VA = ["c_devil", "c_magician", "c_lovers", "c_devil"]
    UNSAFE_T = ["c_death", "c_hanged_man", "c_strength", "c_tower", "c_cryptid"]
    prot_use = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))

    et_trp, et_trn, et_vap, et_van = [], [], [], []
    for tag, pool, ep, t0p, jp, blp, shp, pp, nn in (
        ("tr", tr_hcl[:8], ENH_TR, TRAIN_TARGET0_CONSUMABLES, TRAIN_FLAT_JOKERS, tr_bl or [], tr_scl or [], et_trp, et_trn),
        ("va", va_hcl[:4], ENH_VA, VAL_TARGET0_CONSUMABLES, VAL_FLAT_JOKERS, va_bl or [], va_scl or [], et_vap, et_van),
    ):
        for i, (r, cl) in enumerate(pool):
            ck = ep[i % len(ep)]
            o_pos = twin_add_consumable_combat(r, ck)
            o_emp = twin_clear_consumables_combat(r)
            o_uns = twin_add_consumable_combat(r, UNSAFE_T[i % len(UNSAFE_T)])
            # Keep N10b disjoint from N10 (targets:0 consumables) so they never double-push +14!
            o_t0 = twin_add_consumable_combat(r, t0p[i % len(t0p)])
            pv_cb = copy.deepcopy(r["pv"])
            pv_cb["consumables"] = [_mk_cons(ck)]
            lg_cb = _strip_legal(r["legal_actions"], strip_cons=True) + [
                act.UseConsumable(card_index=0, target_indices=None),
                act.SellCard(area="consumables", card_index=0),
            ]
            r_cb = {**r, "pv": pv_cb, "legal_actions": lg_cb}
            o_cb = twin_cerulean_bell_boss(r_cb, forced_idx=i % len(pv_cb.get("hand") or [1]), joker_keys=jp[:4])

            pp.append(cap_fn(f"n10b_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_pos))
            nn.append(cap_fn(f"n10b_ne_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_emp))
            nn.append(cap_fn(f"n10b_nu_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_uns))
            nn.append(cap_fn(f"n10b_nt0_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_t0))
            nn.append(cap_fn(f"n10b_ncb_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=o_cb))
            # [Audit #16] Non-combat phases holding targeted enhancement Tarot (`use_consumable` ILLEGAL in shop/blind_select!)
            if blp and i < len(blp):
                rb = blp[i]
                pvb = copy.deepcopy(rb["pv"]); pvb["consumables"] = [_mk_cons(ck)]
                lgb = _strip_legal(rb["legal_actions"], strip_cons=True) + [act.SellCard(area="consumables", card_index=0)]
                nn.append(cap_fn(f"n10b_nbl_{tag}_{i}", rb, TOOL_PREFIX, "use", "select", l2a_paths, obs_ov=render_player_view(pvb, lgb, enable_macros=True)))
            if shp and i < len(shp):
                rs, cls = shp[i]
                pvs = copy.deepcopy(rs["pv"]); pvs["consumables"] = [_mk_cons(ck)]
                nn.append(cap_fn(f"n10b_nsh_{tag}_{i}", rs, cls + "\n" + TOOL_PREFIX, "use", "next", l2a_paths, obs_ov=render_player_view(pvs, _rebuild_shop_legal(pvs), enable_macros=True)))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"n10b_ws0_{tag}_{i}", r, "", "use", "play", l2a_paths, obs_ov=o_pos))
                nn.append(cap_fn(f"n10b_wsc_{tag}_{i}", r, cl, "use", "play", l2a_paths, obs_ov=o_pos))

    _log(bank.add_rule(
        name="N10b_combat_use_enh_tarot",
        pos_h=[s["h39"] for s in et_trp], pos_g=[ge_fn(s) for s in et_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "use", "play", protect_toks=prot_use)[0] for s in et_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in et_trp],
        neg_h=[s["h39"] for s in et_trn], bg_neg_h=other_sites_fn("tr", {"h_tp"}),
        min_ridge_gate=0.0025,
        val_pos_h=[s["h39"] for s in et_vap], val_pos_g=[ge_fn(s) for s in et_vap],
        val_neg_h=[s["h39"] for s in et_van] + other_sites_fn("va", {"h_tp"}),
    ), reps)
    return reps


def add_pack_scratchpad_neurons(
    *,
    bank: L39SwiGLURuleBank,
    uh: Qwen36UnembedHelper,
    cap_fn: Any,
    ge_fn: Any,
    l2a_paths: list[str],
    tr_pk_cl: list[tuple[dict, str]],
    va_pk_cl: list[tuple[dict, str]],
    other_sites_fn: Any,
) -> list[dict[str, Any]]:
    """Compile Rank #3 EV: 5-neuron `Best pick:` 1-clause scratchpad for `pack_opening` (with explicit `:` lock!).

    Solves pack index `[0..4]` selection across Buffoon/Celestial/Arcana/Standard/Spectral + exact `targets` count!
    Requires `E_bal` router to include `pack_opening` (`pk_t0`, `pk_bs`, `pk_nc`, `pk_cl`, `pk_nl`).
    """
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    reps: list[dict[str, Any]] = []
    PK_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", " pick", ":", " Pick", " Skip", " Joker", " Planet", " Card", "(", "[", "0", "1", "2", "3", "4"]))
    _HAS_NL2 = len(uh.tok.encode("\n\n", add_special_tokens=False)) == 1
    PK_NL_PROT = list(dict.fromkeys([t for t in PK_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))

    p0_tr = [cap_fn(f"pk0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_pk_cl)]
    p0_va = [cap_fn(f"pk0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_pk_cl)]
    p1_tr = [cap_fn(f"pk1_tr_{i}", r, "Best", " pick", None, l2a_paths) for i, (r, _) in enumerate(tr_pk_cl)]
    p1_va = [cap_fn(f"pk1_va_{i}", r, "Best", " pick", None, l2a_paths) for i, (r, _) in enumerate(va_pk_cl)]
    p1b_tr = [cap_fn(f"pk1b_tr_{i}", r, "Best pick", ":", None, l2a_paths) for i, (r, _) in enumerate(tr_pk_cl)]
    p1b_va = [cap_fn(f"pk1b_va_{i}", r, "Best pick", ":", None, l2a_paths) for i, (r, _) in enumerate(va_pk_cl)]
    pop_tr = [cap_fn(f"pkop_tr_{i}", r, "Best pick:", "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(tr_pk_cl[:5])]
    DEC_PK_NEGS = ["Best pick: Pick [0] Baron (X1.", "Best pick: Pick [0] Hologram (X0.", "Best pick: Pick [1] Steel Card (X1."]
    pmd_tr = [cap_fn(f"pkmd_tr_{i}", r, cl[: max(14, len(cl) // 2)], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_pk_cl)] + [
        cap_fn(f"pkdec_tr_{i}", r, DEC_PK_NEGS[i % len(DEC_PK_NEGS)], "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(tr_pk_cl[:6])
    ]
    pmd_va = [cap_fn(f"pkmd_va_{i}", r, cl[: max(14, len(cl) // 2)], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_pk_cl)] + [
        cap_fn(f"pkdec_va_{i}", r, DEC_PK_NEGS[i % len(DEC_PK_NEGS)], "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(va_pk_cl[:3])
    ]
    pcl_tr = [cap_fn(f"pkcl_tr_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_pk_cl)]
    pcl_va = [cap_fn(f"pkcl_va_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(va_pk_cl)]
    pnl_tr = [cap_fn(f"pknl_tr_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_pk_cl)]
    pnl_va = [cap_fn(f"pknl_va_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_pk_cl)]
    ptc_tr = [cap_fn(f"pktc_tr_{i}", r, cl + "\n<tool_call>\n", '{"', "<tool_call>", l2a_paths) for i, (r, cl) in enumerate(tr_pk_cl[:4])]

    _log(bank.add_rule(
        name="P0_pack_tok0_Best",
        pos_h=[s["h39"] for s in p0_tr], pos_g=[ge_fn(s) for s in p0_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "Best", "<tool_call>")[0] for s in p0_tr],
        pos_shifts=[max(10.0, -s["margin"] + 7.5) for s in p0_tr],
        neg_h=[s["h39"] for s in (p1_tr + pcl_tr + pnl_tr)], bg_neg_h=other_sites_fn("tr", {"pk_t0"}),
        val_pos_h=[s["h39"] for s in p0_va], val_pos_g=[ge_fn(s) for s in p0_va],
        val_neg_h=[s["h39"] for s in (p1_va + pcl_va + pnl_va)] + other_sites_fn("va", {"pk_t0"}),
    ), reps)
    _log(bank.add_rule(
        name="P1_pack_Best_to_pick",
        pos_h=[s["h39"] for s in p1_tr], pos_g=[ge_fn(s) for s in p1_tr],
        pos_v=[uh.v_orth_pair(s["rms"], " pick", ":")[0] for s in p1_tr],
        pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in p1_tr],
        neg_h=[s["h39"] for s in (p0_tr + p1b_tr + pop_tr)], bg_neg_h=other_sites_fn("tr", {"pk_bs"}),
        val_pos_h=[s["h39"] for s in p1_va], val_pos_g=[ge_fn(s) for s in p1_va],
        val_neg_h=[s["h39"] for s in (p0_va + p1b_va)] + other_sites_fn("va", {"pk_bs"}),
    ), reps)
    _log(bank.add_rule(
        name="P1b_pack_pick_to_colon",
        pos_h=[s["h39"] for s in p1b_tr], pos_g=[ge_fn(s) for s in p1b_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in PK_PROT if t != ":"])[0] for s in p1b_tr],
        pos_shifts=[max(7.0, -s["margin"] + 4.5) for s in p1b_tr],
        neg_h=[s["h39"] for s in (p1_tr + pop_tr + pmd_tr)], bg_neg_h=other_sites_fn("tr", {"pk_nc"}),
        val_pos_h=[s["h39"] for s in p1b_va], val_pos_g=[ge_fn(s) for s in p1b_va],
        val_neg_h=[s["h39"] for s in (p1_va + pmd_va)] + other_sites_fn("va", {"pk_nc"}),
    ), reps)
    _log(bank.add_rule(
        name="P2_pack_clause_to_nl",
        pos_h=[s["h39"] for s in pcl_tr], pos_g=[ge_fn(s) for s in pcl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", PK_NL_PROT)[0] for s in pcl_tr],
        pos_shifts=[max(8.5, -s["margin"] + 5.5) for s in pcl_tr],
        neg_h=[s["h39"] for s in (pop_tr + pmd_tr)], bg_neg_h=other_sites_fn("tr", {"pk_cl"}),
        val_pos_h=[s["h39"] for s in pcl_va], val_pos_g=[ge_fn(s) for s in pcl_va],
        val_neg_h=[s["h39"] for s in pmd_va] + other_sites_fn("va", {"pk_cl"}),
    ), reps)
    _log(bank.add_rule(
        name="P3_pack_nl_to_tc",
        pos_h=[s["h39"] for s in pnl_tr], pos_g=[ge_fn(s) for s in pnl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", PK_PROT)[0] for s in pnl_tr],
        pos_shifts=[max(12.0, -s["margin"] + 8.5) for s in pnl_tr],
        neg_h=[s["h39"] for s in (p0_tr + pop_tr + pmd_tr + ptc_tr)], bg_neg_h=other_sites_fn("tr", {"pk_nl"}),
        val_pos_h=[s["h39"] for s in pnl_va], val_pos_g=[ge_fn(s) for s in pnl_va],
        val_neg_h=[s["h39"] for s in (p0_va + pmd_va)] + other_sites_fn("va", {"pk_nl"}),
    ), reps)
    return reps


def build_pack_expert_bank(
    *,
    expert_idx: int,
    bal_expert_idx: int | None = None,
    dw_r_bal: torch.Tensor | None = None,
    U_r39: torch.Tensor | None,
    uh: Qwen36UnembedHelper,
    cap_fn: Any,
    l2a_paths: list[str],
    tr_pk_cl: list[tuple[dict, str]],
    va_pk_cl: list[tuple[dict, str]],
    nonpack_router_negs_tr: list[dict],
    nonpack_router_negs_va: list[dict],
    eng_tr: list[dict],
    eng_va: list[dict],
    out_dir: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build a dedicated cold L39 expert `E_pack != E_bal` for `Best pick:` pack scratchpad (Audit #14).

    Strictly OFF (`g_pack == 0.0`) on `selecting_hand`, `shop`, `blind_select`, and `ENG` -> zero cross-phase bleed!
    """
    p0_tr = [cap_fn(f"epk0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_pk_cl)]
    p1_tr = [cap_fn(f"epk1_tr_{i}", r, "Best", " pick", None, l2a_paths) for i, (r, _) in enumerate(tr_pk_cl)]
    p1b_tr = [cap_fn(f"epk1b_tr_{i}", r, "Best pick", ":", None, l2a_paths) for i, (r, _) in enumerate(tr_pk_cl)]
    pcl_tr = [cap_fn(f"epkcl_tr_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_pk_cl)]
    pnl_tr = [cap_fn(f"epknl_tr_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_pk_cl)]

    p0_va = [cap_fn(f"epk0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_pk_cl)]
    pcl_va = [cap_fn(f"epkcl_va_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(va_pk_cl)]
    pnl_va = [cap_fn(f"epknl_va_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_pk_cl)]

    t_empty_tok = " []" if len(uh.tok.encode(" []", add_special_tokens=False)) == 1 else "]"
    t_open_tok = " [" if t_empty_tok == " []" else "0"
    p4_trp, p4_trn, p4_vap, p4_van = [], [], [], []
    for tag, pool, pp, nn in (("tr", tr_pk_cl, p4_trp, p4_trn), ("va", va_pk_cl, p4_vap, p4_van)):
        for i, (r, cl) in enumerate(pool):
            has_hand = bool(r["pv"].get("hand") or [])
            nc = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
            pfx = cl + f'\n<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc}, "targets":'
            if t_empty_tok == "]":
                pfx += " ["
            s = cap_fn(f"ep4_{tag}_{i}", r, pfx, t_empty_tok, t_open_tok, l2a_paths)
            if not has_hand:
                pp.append(s)
            else:
                nn.append(s)

    pk_pos_r = p0_tr + p1_tr + p1b_tr + pcl_tr + pnl_tr + p4_trp
    pk_neg_r = nonpack_router_negs_tr + eng_tr
    pos_sh = [max(2.5, float(torch.topk(s["z39"], k=3).values[-1].item() - s["z39"][expert_idx].item()) + 1.0) for s in pk_pos_r]
    neg_cap = (
        [min(-1.0, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][expert_idx].item()) - 2.5) for s in nonpack_router_negs_tr]
        + [min(0.0, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][expert_idx].item()) - 2.5) for s in eng_tr]
    )
    neg_w = [160.0 / max(1, len(nonpack_router_negs_tr))] * len(nonpack_router_negs_tr) + [120.0 / max(1, len(eng_tr))] * len(eng_tr)
    dw_p, rm_p = solve_onesided_margin_vec(
        pos_h=[s["h39"] for s in pk_pos_r], pos_targets=pos_sh,
        neg_h=[s["h39"] for s in pk_neg_r], neg_caps=neg_cap, neg_weights=neg_w,
        U_eng=U_r39, lam_pos=64.0, lam_neg=160.0, lam_ridge_rel=0.005,
    )

    def _ge_pk(s: dict) -> float:
        zn = s["z39"].clone()
        if bal_expert_idx is not None and dw_r_bal is not None:
            zn[bal_expert_idx] += float(torch.dot(dw_r_bal, s["h39"]).item())
        zn[expert_idx] += float(torch.dot(dw_p, s["h39"]).item())
        top8_v, top8_i = torch.topk(zn, k=8)
        ids = top8_i.tolist()
        if expert_idx not in ids:
            return 0.0
        return float(torch.softmax(top8_v, dim=0)[ids.index(expert_idx)].item())

    va_pos_all = p0_va + pcl_va + pnl_va
    va_hits = sum(1 for s in va_pos_all if _ge_pk(s) > 0.0)
    np_leaks = sum(1 for s in nonpack_router_negs_va if _ge_pk(s) > 0.0)
    eng_leaks = sum(1 for s in eng_va if _ge_pk(s) > 0.0)
    print(f"  [E_pack L39 E{expert_idx}] norm={rm_p['norm']:.4f} val_top8={va_hits}/{len(va_pos_all)} nonpack_leaks={np_leaks}/{len(nonpack_router_negs_va)} eng_leaks={eng_leaks}/{len(eng_va)}", flush=True)

    p_r_pk = out_dir / "router_l39_pack.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{expert_idx}": dw_p.float()}, "meta": {"layer": 39, "expert": expert_idx, "va_hits": va_hits, "np_leaks": np_leaks, "eng_leaks": eng_leaks}}, p_r_pk)

    pbank = L39SwiGLURuleBank(expert_idx=expert_idx, U_router_eng_39=U_r39, layer_idx=39)
    bg_tr = [s["h39"] for s in (nonpack_router_negs_tr[:14] + eng_tr[:4])]
    bg_va = [s["h39"] for s in (nonpack_router_negs_va[:8] + eng_va[:4])]
    add_pack_scratchpad_neurons(
        bank=pbank, uh=uh, cap_fn=cap_fn, ge_fn=_ge_pk, l2a_paths=l2a_paths,
        tr_pk_cl=tr_pk_cl, va_pk_cl=va_pk_cl,
        other_sites_fn=lambda sp, _ex: bg_tr if sp == "tr" else bg_va,
    )
    # [Audit #17] Pack-internal safety neuron P4 compiled AFTER `"Best pick: ...\n"` so E_pack is 100% self-contained!
    if len(p4_trp) >= 3 and len(p4_trn) >= 2 and len(p4_vap) >= 1:
        _log(pbank.add_rule(
            name="P4_pack_nohand_empty_targets",
            pos_h=[s["h39"] for s in p4_trp], pos_g=[_ge_pk(s) for s in p4_trp],
            pos_v=[uh.v_orth_pair(s["rms"], t_empty_tok, t_open_tok, protect_toks=["}", ","])[0] for s in p4_trp],
            pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in p4_trp],
            neg_h=[s["h39"] for s in p4_trn], bg_neg_h=bg_tr,
            val_pos_h=[s["h39"] for s in p4_vap], val_pos_g=[_ge_pk(s) for s in p4_vap],
            val_neg_h=[s["h39"] for s in p4_van] + bg_va,
        ), [])
    deltas_p, meta_p = pbank.export_deltas()
    p_b_pk = out_dir / "l39_pack_bank.pt"
    torch.save({"deltas": deltas_p, "meta": meta_p}, p_b_pk)
    return p_r_pk, p_b_pk, meta_p
