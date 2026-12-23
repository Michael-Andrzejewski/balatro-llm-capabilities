"""Cycle 62 Ante 5->8 Boss Trio (`The House`, `The Pillar`/Suit-Debuff, `The Ox`) — Audit #17 Top 3 Untargeted Bosses!

Three completely disjoint L39 SwiGLU neurons inside `E_bal` targeting the only 3 remaining high-EV
tactical Boss Blinds in Ante 5->8:
  1. `N_House_AND_facedown_Dge1_disc`: `The House` (`>= 4` `??` face-down cards ∧ `D >= 1`) -> `discard > play`.
  2. `N_Pillar_scratch_debuff`: `The Pillar` / `The Club` / `The Goad` / `The Head` / `The Window` / `The Plant`
     (`>= 2` `(DEBUFF)` cards, `disabled=False`, excluding `Verdant Leaf`!) -> `" Avoid"` at `_l2_op_of`.
  3. `N_Ox_scratch_avoid`: `The Ox` (`dollars >= 15`, `disabled=False`) -> `" Avoid"` at `_l2_op_of`
     (factored `cond2`: `$>=15` vs `$<=5`, snapping L39 FullAttn back to `MostPlayed:<hand>`!).
"""

from __future__ import annotations

import copy
from typing import Any

from src.human_balatro_env import render_player_view
from src.solver_35b import Qwen36UnembedHelper
from src.swiglu_rule_bank import L39SwiGLURuleBank
from src.twin_factory import (
    TRAIN_FLAT_JOKERS,
    VAL_FLAT_JOKERS,
    _add_joker_legal,
    _mk_joker,
    _strip_legal,
    _sync_boss_hud,
    twin_suit_debuff_boss,
    twin_verdant_leaf_boss,
)

TOOL_PREFIX = '<tool_call>\n{"name": "'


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


def _twin_house(rec: dict[str, Any], *, n_facedown: int, discards_left: int, joker_keys: list[str], active: bool = True) -> str:
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = 5
    pv["game"]["round"] = 15 if active else 13
    if active:
        pv["blind"] = {"key": "bl_house", "name": "The House", "chips": 25000, "disabled": False}
        _sync_boss_hud(pv, "bl_house", 25000, "Current")
    else:
        pv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 12500, "disabled": False}
        _sync_boss_hud(pv, "bl_house", 25000, "Upcoming")
    for idx, c in enumerate(pv.get("hand") or []):
        c["face_down"] = (idx < n_facedown)
    pv.setdefault("current_round", {})["discards_left"] = int(discards_left)
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    lg = _strip_legal(rec["legal_actions"], strip_jokers=True, strip_discard=(discards_left <= 0))
    _add_joker_legal(lg, len(joker_keys))
    return render_player_view(pv, lg, enable_macros=True)


def _twin_ox(rec: dict[str, Any], *, active: bool, dollars: int, most_played: str, joker_keys: list[str], disabled: bool = False) -> str:
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["ante"] = 6
    pv["game"]["round"] = 18 if active else 16
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["most_played_hand"] = most_played
    pv.setdefault("hands", {}).setdefault(most_played, {"level": 2, "chips": 20, "mult": 2})["played"] = 14
    if active:
        pv["blind"] = {"key": "bl_ox", "name": "The Ox", "chips": 40000, "disabled": bool(disabled)}
        _sync_boss_hud(pv, "bl_ox", 40000, "Current")
    else:
        pv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 20000, "disabled": False}
        _sync_boss_hud(pv, "bl_ox", 40000, "Upcoming")
    pv["jokers"] = [_mk_joker(k) for k in joker_keys]
    lg = _strip_legal(rec["legal_actions"], strip_jokers=True)
    _add_joker_legal(lg, len(joker_keys))
    return render_player_view(pv, lg, enable_macros=True)


def add_ante5to8_boss_trio(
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
    other_sites_fn: Any,
) -> list[dict[str, Any]]:
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    reps: list[dict[str, Any]] = []
    prot_disc = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    OP_PROT = list(dict.fromkeys(_ft(t) for t in ["<tool_call>", "\n", "Pair", "Two", "Three", "Flush", "Straight", "High", "None", "0", "1", "2", "3", "4", "5", "6", "7"]))

    # 1. N_House_AND_facedown_Dge1_disc
    hs_trp, hs_g1n, hs_c2n, hs_vap, hs_van = [], [], [], [], []
    for tag, pool, jp in (("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS), ("va", va_hcl[:4], VAL_FLAT_JOKERS)):
        for i, (r, cl) in enumerate(pool):
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            o_act = _twin_house(r, n_facedown=8, discards_left=1 + (i % 3), joker_keys=j3, active=True)
            o_up2 = _twin_house(r, n_facedown=2, discards_left=1 + (i % 3), joker_keys=j3, active=True)
            o_sm  = _twin_house(r, n_facedown=0, discards_left=1 + (i % 3), joker_keys=j3, active=False)
            o_d0  = _twin_house(r, n_facedown=8, discards_left=0, joker_keys=j3, active=True)
            sp = cap_fn(f"hs_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_act)
            s_u2 = cap_fn(f"hs_nu2_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_up2)
            s_sm = cap_fn(f"hs_nsm_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_sm)
            s_d0 = cap_fn(f"hs_nd0_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=o_d0)
            if tag == "tr":
                hs_trp.append(sp); hs_g1n.extend([s_u2, s_sm]); hs_c2n.append(s_d0)
                if i in (0, 1, 4, 5):
                    hs_c2n.append(cap_fn(f"hs_ws0_{tag}_{i}", r, "", "discard", "play", l2a_paths, obs_ov=o_act))
                    hs_c2n.append(cap_fn(f"hs_wsc_{tag}_{i}", r, cl, "discard", "play", l2a_paths, obs_ov=o_act))
            else:
                hs_vap.append(sp); hs_van.extend([s_u2, s_sm, s_d0])
    _log(bank.add_rule(
        name="N_House_AND_facedown_Dge1",
        pos_h=[s["h39"] for s in hs_trp], pos_g=[ge_fn(s) for s in hs_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=prot_disc)[0] for s in hs_trp],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in hs_trp],
        neg_h=[s["h39"] for s in hs_g1n], bg_neg_h=other_sites_fn("tr", {"h_tp"}),
        cond2_pos_h=[s["h39"] for s in hs_trp], cond2_neg_h=[s["h39"] for s in hs_c2n],
        val_pos_h=[s["h39"] for s in hs_vap], val_pos_g=[ge_fn(s) for s in hs_vap],
        val_neg_h=[s["h39"] for s in hs_van] + other_sites_fn("va", {"h_tp"}),
    ), reps)

    # 2. N_Pillar_scratch_debuff (The Pillar / Suit-Debuff bosses -> " Avoid" at L2 opener; excludes Verdant Leaf!)
    DEB_BOSSES = ["bl_club", "bl_goad", "bl_head", "bl_window", "bl_plant"]
    pl_trp, pl_trn, pl_vap, pl_van = [], [], [], []
    for tag, pool, jp, pp, nn in (
        ("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, pl_trp, pl_trn),
        ("va", va_hcl[:4], VAL_FLAT_JOKERS, pl_vap, pl_van),
    ):
        for i, (r, cl) in enumerate(pool):
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            bk = DEB_BOSSES[i % len(DEB_BOSSES)]
            o_deb = twin_suit_debuff_boss(r, bk, j3, ante=5)
            o_vl = twin_verdant_leaf_boss(r, j3 + [jp[3], jp[4]], disabled=False)
            op_s = l2_op_prefix_fn(r, cl)
            pp.append(cap_fn(f"pil_p_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=o_deb))
            nn.append(cap_fn(f"pil_nsm_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths))
            nn.append(cap_fn(f"pil_nvl_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=o_vl))
            if i in (0, 1, 4, 5):
                nn.append(cap_fn(f"pil_ws0_{tag}_{i}", r, "", " Avoid", None, l2a_paths, obs_ov=o_deb))
                nn.append(cap_fn(f"pil_wl1_{tag}_{i}", r, l1_opener, " Avoid", None, l2a_paths, obs_ov=o_deb))
    _log(bank.add_rule(
        name="N_Pillar_scratch_debuff",
        pos_h=[s["h39"] for s in pl_trp], pos_g=[ge_fn(s) for s in pl_trp],
        pos_v=[uh.v_orth_pure_pos(s["rms"], " Avoid", [t for t in OP_PROT if t != " Avoid"])[0] for s in pl_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.0) for s in pl_trp],
        neg_h=[s["h39"] for s in pl_trn], bg_neg_h=other_sites_fn("tr", {op_site_key}),
        val_pos_h=[s["h39"] for s in pl_vap], val_pos_g=[ge_fn(s) for s in pl_vap],
        val_neg_h=[s["h39"] for s in pl_van] + other_sites_fn("va", {op_site_key}),
    ), reps)

    # 3. N_Ox_scratch_avoid (`The Ox` ∧ `$>=15` -> " Avoid" at L2 opener)
    MP_HANDS = ["Pair", "Two Pair", "Flush", "Three of a Kind", "Straight", "Full House"]
    ox_trp, ox_g1n, ox_c2n, ox_vap, ox_van = [], [], [], [], []
    for tag, pool, jp in (("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS), ("va", va_hcl[:4], VAL_FLAT_JOKERS)):
        for i, (r, cl) in enumerate(pool):
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            mp = MP_HANDS[i % len(MP_HANDS)]
            o_act = _twin_ox(r, active=True, dollars=20 + (i % 4) * 15, most_played=mp, joker_keys=j3, disabled=False)
            o_low = _twin_ox(r, active=True, dollars=3 + (i % 3), most_played=mp, joker_keys=j3, disabled=False)
            o_dis = _twin_ox(r, active=True, dollars=35, most_played=mp, joker_keys=j3, disabled=True)
            o_sm  = _twin_ox(r, active=False, dollars=35, most_played=mp, joker_keys=j3, disabled=False)
            op_s = l2_op_prefix_fn(r, cl)
            sp = cap_fn(f"ox_p_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=o_act)
            s_lw = cap_fn(f"ox_nlw_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=o_low)
            s_ds = cap_fn(f"ox_nds_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=o_dis)
            s_sm = cap_fn(f"ox_nsm_{tag}_{i}", r, op_s, " Avoid", None, l2a_paths, obs_ov=o_sm)
            if tag == "tr":
                ox_trp.append(sp); ox_g1n.extend([s_ds, s_sm]); ox_c2n.append(s_lw)
                if i in (0, 1, 4, 5):
                    ox_c2n.append(cap_fn(f"ox_ws0_{tag}_{i}", r, "", " Avoid", None, l2a_paths, obs_ov=o_act))
                    ox_c2n.append(cap_fn(f"ox_wl1_{tag}_{i}", r, l1_opener, " Avoid", None, l2a_paths, obs_ov=o_act))
            else:
                ox_vap.append(sp); ox_van.extend([s_lw, s_ds, s_sm])
    _log(bank.add_rule(
        name="N_Ox_scratch_avoid",
        pos_h=[s["h39"] for s in ox_trp], pos_g=[ge_fn(s) for s in ox_trp],
        pos_v=[uh.v_orth_pure_pos(s["rms"], " Avoid", [t for t in OP_PROT if t != " Avoid"])[0] for s in ox_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.0) for s in ox_trp],
        neg_h=[s["h39"] for s in ox_g1n], bg_neg_h=other_sites_fn("tr", {op_site_key}),
        cond2_pos_h=[s["h39"] for s in ox_trp], cond2_neg_h=[s["h39"] for s in ox_c2n],
        val_pos_h=[s["h39"] for s in ox_vap], val_pos_g=[ge_fn(s) for s in ox_vap],
        val_neg_h=[s["h39"] for s in ox_van] + other_sites_fn("va", {op_site_key}),
    ), reps)

    return reps
