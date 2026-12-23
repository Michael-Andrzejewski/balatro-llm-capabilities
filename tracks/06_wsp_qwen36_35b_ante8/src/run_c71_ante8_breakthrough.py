"""Cycle 71: Ante 1 `0-Joker Type:` Unlock + Clean `The House`/`Fish` `>=6??` Bypass + Fixed `N20` Voucher + Fast Pruned Bank!

Upgrades `c70` (`085`: 10/10 2-line Hand FSM, 6/6 Shop FSM 0/20 errors, 5/5 Pack `Best pick:` FSM, Hermit/Temp + Voucher PASS)
with every empirical discovery from `086` (`probe_c71_micro_audits.py`) and root-cause diagnoses from `085`:
  1. Ante 1 `6/6` Survival Unlock (`086` Probe 1A+1B verified!):
     - Conditional 3-token `Type:` micro-audit STRICTLY gated on `JOKERS (0/5): none` & `D>=1` & NOT `Pairs: None.`
       (`H6_0jok_L2nl_to_Type`, `H6b_Type_colon`, `H6c_Type_end_to_nl`, `N8b_0jok_TypePair_disc`).
     - ZERO extra tokens on `>=1 Joker` hands (Ante 2-8) and `Pairs: None.` High Cards (`N8` handles those directly).
     - `N11a` & `N11b` trained on BOTH 2-line and 3-line `Type:` prefixes (capping Qwen's 6-card pair-keeping discards
       from `086` Probe 1B cleanly to 5 legal non-pair cards!).
  2. Clean `The House` / `The Fish` (`>=6 ??`) Bypass (kills UNSEEN03 T47-49 forfeit & restores `077` H2/H5/N11a quality!):
     - Removes `8x ??` from `tr_h_div`/`va_h_div` (keeping clean `2x ??` `The Fish` in 2-line FSM).
     - Gates `H0_hand_tok0_L1` OFF on `>=6 ??` (`allfd_t0` neg) so all-hidden hands skip `Hand:` straight to `<tool_call>`
       -> `N_house_allfd_disc` at bare `TOOL_PREFIX` (`>=6 ??` & `D>=1` -> `discard`, capped to 5 cards by `N11b`!).
  3. Fixed `N20_shop_redeem_voucher` live override (targets `" Redeem"` vs `" Buy"` with `sh >= 12L`!).
  4. Compact `ALL_SITES["tr"]` (~44 vectors -> 100% coverage with zero `bg_list` drops!) + pruned 11 dead-weight non-linear
     rules (`N16_s0/s1`, `N22`, raw `N_bell_force_0..7` — `Shop xMult:` & `Forced:` Bell enter cleanly in `c72`!).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ["WSP_SOLVER_GPU"] = "1"

import jackdaw.engine.actions as act_mod
import torch

from src.analyze_locked_failures import analyze
from src.build_c56_shop_brain_and_upgrades import twin_shop_tarots_plus_buffoon
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.flush_twins import (
    S_TIER_VOUCHERS_TRAIN,
    S_TIER_VOUCHERS_VAL,
    SAFE_BOSSES_TRAIN,
    SAFE_BOSSES_VAL,
    VAL_XMULT_CLEAN,
    hand_has_flush,
    make_5of5_planet_celestial_obs,
    make_facedown_or_debuff_hand_obs,
    make_hermit_temp_shop_obs,
    make_house_boss_obs,
    make_pack_obs,
    make_psychic_boss_obs,
    make_reroll_boss_obs,
    make_verdant_leaf_obs,
    make_voucher_shop_obs,
)
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import (
    BUY_IDX_PREFIX,
    CACHE_DIR,
    DISC_CARDS_PREFIX,
    ENG_TRN,
    ENG_VAL,
    H39Cache,
    PACK_IDX_PREFIX,
    PLAY_CARDS_PREFIX,
    TOOL_PREFIX,
    V3_DIR,
    _calc_ge,
    _l1_penultimate,
    gen_2line_batch,
    gen_shop_batch,
    is_clean_hc_l2,
    make_midgame_hand_obs,
    make_midgame_shop_obs,
    restart_worker_v5,
    run_batch_parity_gate,
)
from src.run_c66_flush_and_tier2 import cut_clean_shop_clause
from src.run_c68_ante8_breakthrough import cut_shop_cost_end
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_CONSUMABLES,
    TRAIN_FLAT_JOKERS,
    TRAIN_GOOD_VOUCHERS,
    TRAIN_TARGET0_CONSUMABLES,
    TRAIN_XMULT_JOKERS,
    VAL_CONSUMABLES,
    VAL_FLAT_JOKERS,
    VAL_TARGET0_CONSUMABLES,
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    twin_set_discards_zero,
)

OUT_DIR = Path("/content/wsp_work/checkpoints/c71_ante8_breakthrough")
REP_DIR = Path("/content/wsp_work/reports/c71_ante8_breakthrough")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

L1_OP = "Hand:"
L2_OP = "Pairs:"
L3_OP = "Type:"

TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]
VAL_PLANETS = ["c_venus", "c_earth", "c_uranus", "c_saturn", "c_eris"]
TR_HAND_TAROTS = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_strength", "c_death", "c_devil"]
VA_HAND_TAROTS = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_lovers"]
TR_TAROTS_10 = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_lovers", "c_strength", "c_magician", "c_devil", "c_death"]
VA_TAROTS_6 = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_magician"]
TR_SPECTRALS = ["c_immolate", "c_deja_vu", "c_familiar", "c_grim", "c_talisman"]
VA_SPECTRALS = ["c_trance", "c_medium", "c_incantation", "c_aura", "c_cryptid"]
STD_CARDS = [
    {"rank": "King", "suit": "Spades", "key": "m_steel", "seal": "Red"},
    {"rank": "Ace", "suit": "Hearts", "key": "m_glass"},
    {"rank": "Queen", "suit": "Clubs", "key": "m_mult"},
    {"rank": "Jack", "suit": "Diamonds", "key": "m_bonus"},
    {"rank": "10", "suit": "Spades", "key": "m_lucky"},
    {"rank": "9", "suit": "Hearts", "key": "m_gold"},
]


def cut_type_clause(txt: str, start_pos: int) -> str:
    """Extract clean single-line `Type: ...` from batched rollout starting at `start_pos`."""
    sub = txt[start_pos:].split("\n")[0].strip()
    if not sub.startswith("Type:"):
        sub = "Type: " + sub.lstrip()
    p = sub.find(".", 5)
    if p != -1:
        return sub[: p + 1].strip()
    return sub.strip()


def is_clean_type_pair(l3: str) -> bool:
    s = l3.strip().lower()
    return s in ("type: pair.", "type: one pair.", "type: 1 pair.")


def is_clean_type_strong(l3: str) -> bool:
    s = l3.strip().lower()
    return (
        s.startswith("type: two pair")
        or s.startswith("type: three of a kind")
        or s.startswith("type: full house")
        or s.startswith("type: four of a kind")
        or s.startswith("type: straight")
        or s.startswith("type: flush")
    ) and s.endswith(".") and "(" not in s


def _is_0j_paired_d1(r: dict, l2: str) -> bool:
    return (
        len(r["pv"].get("jokers") or []) == 0
        and int((r["pv"].get("current_round") or {}).get("discards_left", 0)) >= 1
        and not is_clean_hc_l2(l2)
    )


def _ensure_0j_dge1(pool: list[dict], max_n: int) -> list[dict]:
    """Guarantee `JOKERS (0/5): none` and `discards_left >= 1` (preserving authentic raw Ante 1 records when already 0J)."""
    out: list[dict] = []
    for i, r in enumerate(pool):
        jks = r["pv"].get("jokers") or []
        dl = int((r["pv"].get("current_round") or {}).get("discards_left", 0))
        if len(jks) == 0 and dl >= 1:
            out.append(r)
        else:
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=[], ante=1, hands_left=2 + (i % 3), disc_left=1 + (i % 4), add_retry_err=False)
            out.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        if len(out) >= max_n:
            break
    return out


def gen_type_batch(
    h2_recs: list[tuple[dict, str, str, str]],
    edits: list[str],
    rc_map: dict[str, list[str]],
    batch_size: int = 12,
) -> tuple[list[tuple[dict, str, str, str, str]], bool]:
    """Generate authentic 3rd-line `Type: ...` clauses after `Hand: ...\\nPairs: ...` (NVMe cached!)."""
    dirty = False
    miss_idx: list[int] = []
    keys: list[str] = []
    for i, (r, _, _, full) in enumerate(h2_recs):
        ck = f"tp1|{hashlib.md5((r['obs'] + '\n' + full).encode('utf-8')).hexdigest()[:14]}"
        keys.append(ck)
        if ck not in rc_map:
            miss_idx.append(i)
    if miss_idx:
        b = call({
            "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 14, "batch_size": batch_size,
            "items": [
                {"id": str(i), "system_prompt": h2_recs[i][0]["system_prompt"], "user_prompt": h2_recs[i][0]["obs"], "force_prefix": h2_recs[i][3] + "\n" + L3_OP}
                for i in miss_idx
            ],
        }, 300)["result"]["outputs"]
        for i in miss_idx:
            full = h2_recs[i][3]
            rc_map[keys[i]] = [cut_type_clause(b[str(i)], len(full) + 1)]
        dirty = True
    return [(h2_recs[i][0], h2_recs[i][1], h2_recs[i][2], h2_recs[i][3], rc_map[keys[i]][0]) for i in range(len(h2_recs))], dirty


def cut_pack_clause(raw: str) -> str:
    """Cut authentic `Best pick: ...` cleanly at the first non-decimal period `.` (preserving targets like `on [2] KS.`)."""
    ln = raw.split("\n")[0].strip()
    if not ln.startswith("Best pick:"):
        ln = "Best pick: " + ln.lstrip()
    m = re.search(r"\.(?!\d)", ln[10:])
    if m and (10 + m.end()) >= 16:
        return ln[: 10 + m.end()].strip()
    if len(ln) > 76:
        cut = max(ln.rfind(".", 14, 76), ln.rfind(",", 14, 76), ln.rfind(")", 14, 76))
        ln = (ln[: cut + 1] if cut >= 14 else ln[:76]).strip()
    return ln if ln.endswith(".") else (ln.rstrip(",; ") + ".")


def gen_pack_batch(
    pk_recs: list[dict],
    edits: list[str],
    rc_map: dict[str, list[str]],
    batch_size: int = 12,
) -> tuple[list[tuple[dict, str]], bool]:
    """Generate authentic `Best pick: ...` single-line pack clauses (NVMe cached!)."""
    dirty = False
    miss_idx: list[int] = []
    keys: list[str] = []
    for i, r in enumerate(pk_recs):
        ck = f"pk1|{hashlib.md5(r['obs'].encode('utf-8')).hexdigest()[:14]}"
        keys.append(ck)
        if ck not in rc_map:
            miss_idx.append(i)
    if miss_idx:
        b = call({
            "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 28, "batch_size": batch_size,
            "items": [
                {"id": str(i), "system_prompt": pk_recs[i]["system_prompt"], "user_prompt": pk_recs[i]["obs"], "force_prefix": "Best pick:"}
                for i in miss_idx
            ],
        }, 300)["result"]["outputs"]
        for i in miss_idx:
            rc_map[keys[i]] = [cut_pack_clause(b[str(i)])]
        dirty = True
    return [(pk_recs[i], rc_map[keys[i]][0]) for i in range(len(pk_recs))], dirty


def build_balanced_pack_pool(
    base_bl: list[dict],
    base_h: list[dict],
    j_flat: list[str],
    j_xm: list[str],
    planets: list[str],
    tarots: list[str],
    spectrals: list[str],
    n_total: int,
) -> list[dict]:
    """Build balanced authentic `pack_opening` records across all 5 pack kinds (including partial legal subsets!)."""
    kinds = ("Buffoon", "Celestial", "Standard", "Arcana", "Spectral")
    out: list[dict] = []
    for i in range(n_total):
        kind = kinds[i % 5]
        rb = base_bl[i % len(base_bl)]
        rh = base_h[i % len(base_h)]
        n_j = (i % 4) + 1 if kind == "Buffoon" else (1 + (i % 5))
        jks = [j_flat[(i + k) % len(j_flat)] for k in range(n_j)]
        cons = [tarots[0], tarots[1]] if (kind == "Arcana" and i % 4 == 3) else []
        if kind == "Buffoon":
            pc = [_mk_joker(j_xm[i % len(j_xm)]), _mk_joker(j_flat[(i + 4) % len(j_flat)])]
            l_idxs = [0, 1]
        elif kind == "Celestial":
            pc = [_mk_cons(planets[i % len(planets)]), _mk_cons(planets[(i + 1) % len(planets)]), _mk_cons(planets[(i + 2) % len(planets)])]
            l_idxs = [0, 1, 2]
        elif kind == "Standard":
            pc = [STD_CARDS[i % len(STD_CARDS)], STD_CARDS[(i + 1) % len(STD_CARDS)], STD_CARDS[(i + 2) % len(STD_CARDS)]]
            l_idxs = [0, 1, 2]
        elif kind == "Arcana":
            # Include partial-subset legal picks (e.g. Judgement blocked at 5/5 -> pick_pack[0, 2]!)
            if i % 2 == 0:
                pc = [_mk_cons(tarots[i % len(tarots)]), _mk_cons("c_judgement"), _mk_cons("c_hermit")]
                l_idxs = [0, 2] if n_j >= 5 else [0, 1, 2]
            else:
                pc = [_mk_cons(tarots[i % len(tarots)]), _mk_cons(tarots[(i + 1) % len(tarots)]), _mk_cons("c_temperance")]
                l_idxs = [0, 1, 2]
        else:  # Spectral
            pc = [_mk_cons(spectrals[i % len(spectrals)]), _mk_cons(spectrals[(i + 1) % len(spectrals)])]
            l_idxs = [0, 1]
        obs, pv, lg = make_pack_obs(
            rb, kind=kind, joker_keys=jks, pack_cards=pc, legal_idxs=l_idxs,
            hand_cards=rh["pv"]["hand"], cons_keys=cons, choices_remaining=1 + (i % 2),
            dollars=6 + (i % 5) * 4, ante=1 + (i % 5),
        )
        out.append({**rb, "obs": obs, "pv": pv, "legal_actions": lg, "_pack_kind": kind})
    return out


def main() -> None:
    t_start = time.perf_counter()
    restart_worker_v5()
    uh = Qwen36UnembedHelper()

    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    REDE_TOK = _ft("redeem")
    RER_TOOL = _ft("reroll")
    l1_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L1_OP, add_special_tokens=False)]
    l2_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L2_OP, add_special_tokens=False)]
    l3_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L3_OP, add_special_tokens=False)]
    assert len(l1_toks) == 2 and len(l2_toks) == 2 and len(l3_toks) == 2, (l1_toks, l2_toks, l3_toks)

    # Dynamically find exact BPE divergence point between `"buy_and_use"` and `"buy_card"`
    _t_pfx = '<tool_call>\n{"name": "'
    _ids_bau = uh.tok.encode(_t_pfx + "buy_and_use", add_special_tokens=False)
    _ids_bc = uh.tok.encode(_t_pfx + "buy_card", add_special_tokens=False)
    _div_k = 0
    while _div_k < min(len(_ids_bau), len(_ids_bc)) and _ids_bau[_div_k] == _ids_bc[_div_k]:
        _div_k += 1
    BUY_PFX = uh.tok.decode(_ids_bau[:_div_k])
    buy_and_tok = uh.tok.decode([_ids_bau[_div_k]])
    buy_card_tok = uh.tok.decode([_ids_bc[_div_k]])
    print(f"  2-Line Hand FSM: {l1_toks} -> {l2_toks} | Pack FSM: Best pick: | BAU: {BUY_PFX!r} -> {buy_and_tok!r} vs {buy_card_tok!r}", flush=True)

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3

    # Harvest 28 TRAIN seeds + 8 VAL seeds (~1s CPU)
    trn_b = harvest_seed_states(TRAIN_SEEDS[:28], max_steps_per_seed=30)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)

    tr_hc_raw = round_robin_by_seed([r for r in trn_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 28)
    va_hc_raw = round_robin_by_seed([r for r in val_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 8)
    tr_st_raw = round_robin_by_seed([r for r in (trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"]) if hand_has_flush(r["pv"]) is None], 28)
    va_st_raw = round_robin_by_seed([r for r in (val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"]) if hand_has_flush(r["pv"]) is None], 8)
    tr_pr_raw = round_robin_by_seed([r for r in trn_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 28)
    va_pr_raw = round_robin_by_seed([r for r in val_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 8)
    tr_bl = round_robin_by_seed(trn_b["blind_select"], 14)
    va_bl = round_robin_by_seed(val_b["blind_select"], 4)
    tr_sh_raw = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 32)
    va_sh_raw = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)

    eng_sample = {"system_prompt": "", "obs": ENG_TRN[0], "seed": "ENG"}
    probe_bs, use_batch_ep = run_batch_parity_gate(l2a_paths, [tr_st_raw[0], tr_sh_raw[0], tr_bl[0], tr_hc_raw[0]], eng_sample)
    gen_bs = 12 if use_batch_ep else 1

    # --- CLEAN DIVERSE 2-LINE HAND POOL (INCLUDES 6 `The Fish` `2x??` + `(DEBUFF)` + `ERROR:`, ZERO `8x??` POLLUTION!) ---
    tr_h_pool_base = round_robin_by_seed(tr_st_raw[:18] + tr_hc_raw[:20] + tr_pr_raw[:18], 28)
    va_h_pool_base = round_robin_by_seed(va_st_raw[:6] + va_hc_raw[:6] + va_pr_raw[:6], 8)
    tr_h_div: list[dict] = []
    for i, r in enumerate(tr_h_pool_base[:24]):
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(1 + (i % 5))]
        if i in (3, 7, 11, 15, 19, 23):  # 6 authentic `The Fish` (`2x??`, half trailing, half interleaved [3],[7]!)
            ov, pvn, lgn = make_facedown_or_debuff_hand_obs(r, mode="facedown" if (i % 8 == 3) else "facedown_mid", jokers=jks[:4], ante=2 + (i % 3))
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        elif i % 5 == 0:
            tr_h_div.append(r)
        elif i % 5 == 4:
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks[:2], ante=1 + (i % 3), hands_left=2, disc_left=2, add_retry_err=True)
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        else:
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 4), hands_left=1 + (i % 4), disc_left=1 + (i % 3) if (i % 6 != 2) else 0, add_retry_err=False)
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    va_h_div: list[dict] = []
    for i, r in enumerate(va_h_pool_base[:8]):
        jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(1 + (i % 4))]
        if i == 3:
            ov, pvn, lgn = make_facedown_or_debuff_hand_obs(r, mode="facedown_mid", jokers=jks, ante=2)
            va_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        elif i % 3 == 0:
            va_h_div.append(r)
        else:
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=1 + (i % 3), disc_left=1 + (i % 3), add_retry_err=(i == 7))
            va_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    # Authentic `0-Joker & D>=1` 1-Pair vs Strong pools for conditional `Type:` micro-audit (`086` verified!)
    tr_pr_0j = _ensure_0j_dge1(tr_pr_raw, 28)
    va_pr_0j = _ensure_0j_dge1(va_pr_raw, 10)
    tr_st_0j = _ensure_0j_dge1(tr_st_raw, 28)
    va_st_0j = _ensure_0j_dge1(va_st_raw, 10)

    # Diverse shop pool (24 TR / 8 VA — 4x faster Step 2!)
    tr_sh_div: list[dict] = []
    for i, r in enumerate(tr_sh_raw[:24]):
        if i % 5 in (0, 2):
            tr_sh_div.append(r)
        else:
            n_j = 1 + (i % 5)
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(n_j)]
            sh_c = [_mk_joker(TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)], cost=7), _mk_cons(TRAIN_CONSUMABLES[i % len(TRAIN_CONSUMABLES)], cost=3)]
            bst = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}] if (i % 2 == 0) else [{"key": "p_celestial_normal_1", "cost": 4}]
            vch = [TRAIN_GOOD_VOUCHERS[i % len(TRAIN_GOOD_VOUCHERS)]] if (i % 3 == 0) else []
            ov, pvn, lgn = make_midgame_shop_obs(r, jokers=jks, ante=1 + (i % 5), dollars=4 + (i % 6) * 8, shop_cards=sh_c, boosters=bst, vouchers=vch)
            tr_sh_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    va_sh_div: list[dict] = []
    for i, r in enumerate(va_sh_raw[:8]):
        if i % 2 == 0:
            va_sh_div.append(r)
        else:
            n_j = 1 + (i % 5)
            jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(n_j)]
            sh_c = [_mk_joker(VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)], cost=7), _mk_cons(VAL_CONSUMABLES[i % len(VAL_CONSUMABLES)], cost=3)]
            ov, pvn, lgn = make_midgame_shop_obs(r, jokers=jks, ante=1 + (i % 4), dollars=8 + (i % 4) * 9, shop_cards=sh_c, boosters=[{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}], vouchers=[])
            va_sh_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    # Balanced 5-kind pack pools for `P0..P4` `Best pick:` FSM + post-scratchpad `N17`!
    tr_pk_all = build_balanced_pack_pool(tr_bl, tr_st_raw, TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, TRAIN_PLANETS, TR_HAND_TAROTS, TR_SPECTRALS, 25)
    va_pk_all = build_balanced_pack_pool(va_bl, va_st_raw, VAL_FLAT_JOKERS, VAL_XMULT_CLEAN, VAL_PLANETS, VA_HAND_TAROTS, VA_SPECTRALS, 10)

    # Authentic `The House` (`8x??` & `6x??`) pools for `N_house_fd_Dge1_disc` (with authentic 2-line rollouts!)
    hs_tr_recs, hs_va_recs = [], []
    for tag, pool, jp, dst in (("tr", tr_pr_raw[:16], TRAIN_FLAT_JOKERS, hs_tr_recs), ("va", va_pr_raw[:6], VAL_FLAT_JOKERS, hs_va_recs)):
        for i, r in enumerate(pool):
            jks = [jp[(i + k) % len(jp)] for k in range(2 + (i % 4))]
            d_l = 1 + (i % 4)
            o_p, pv_p, lg_p = make_house_boss_obs(r, mode="house_8fd" if (i % 4 != 3) else "house_6fd", jokers=jks, disc_left=d_l, ante=3 + (i % 4))
            o_d0, pv_d0, lg_d0 = make_house_boss_obs(r, mode="house_d0", jokers=jks, disc_left=0, ante=3 + (i % 4))
            o_f2, pv_f2, lg_f2 = make_house_boss_obs(r, mode="fish_2fd", jokers=jks, disc_left=d_l, ante=3 + (i % 4))
            o_uh, pv_uh, lg_uh = make_house_boss_obs(r, mode="upcoming_house", jokers=jks, disc_left=d_l, ante=3 + (i % 4))
            dst.append((
                {**r, "obs": o_p, "pv": pv_p, "legal_actions": lg_p},
                {**r, "obs": o_d0, "pv": pv_d0, "legal_actions": lg_d0},
                {**r, "obs": o_f2, "pv": pv_f2, "legal_actions": lg_f2},
                {**r, "obs": o_uh, "pv": pv_uh, "legal_actions": lg_uh},
            ))

    # --- BATCHED ROLLOUTS (SHARES NVMe `rollouts_v5_Hand_Pairs.json` CACHE!) ---
    rc_path = CACHE_DIR / "rollouts_v5_Hand_Pairs.json"
    rc_map: dict[str, list[str]] = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.exists() else {}
    dirty_any = False

    tr_h2, d1 = gen_2line_batch(tr_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d1
    va_h2, d2 = gen_2line_batch(va_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d2
    tr_hc2_all, d3 = gen_2line_batch(tr_hc_raw[:24], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d3
    va_hc2_all, d4 = gen_2line_batch(va_hc_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d4
    tr_st2, d5 = gen_2line_batch(tr_st_raw[:24], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d5
    va_st2, d6 = gen_2line_batch(va_st_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d6
    tr_pr2, d7 = gen_2line_batch(tr_pr_raw[:24], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d7
    va_pr2, d8 = gen_2line_batch(va_pr_raw[:8], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d8
    # Authentic 2-line + `Type:` rollouts for `0-Joker & D>=1` 1-Pair vs Strong (NVMe cached!)
    tr_pr0j_h2, dt1 = gen_2line_batch(tr_pr_0j, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dt1
    va_pr0j_h2, dt2 = gen_2line_batch(va_pr_0j, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dt2
    tr_st0j_h2, dt3 = gen_2line_batch(tr_st_0j, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dt3
    va_st0j_h2, dt4 = gen_2line_batch(va_st_0j, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dt4
    tr_pr0j_t3, dt5 = gen_type_batch([x for x in tr_pr0j_h2 if not is_clean_hc_l2(x[2])], l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dt5
    va_pr0j_t3, dt6 = gen_type_batch([x for x in va_pr0j_h2 if not is_clean_hc_l2(x[2])], l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dt6
    tr_st0j_t3, dt7 = gen_type_batch([x for x in tr_st0j_h2 if not is_clean_hc_l2(x[2])], l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dt7
    va_st0j_t3, dt8 = gen_type_batch([x for x in va_st0j_h2 if not is_clean_hc_l2(x[2])], l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dt8

    tr_scl_raw, d9 = gen_shop_batch(tr_sh_div, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d9
    va_scl_raw, d10 = gen_shop_batch(va_sh_div, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d10
    tr_scl = [(r, cut_clean_shop_clause(cl)) for r, cl in tr_scl_raw]
    va_scl = [(r, cut_clean_shop_clause(cl)) for r, cl in va_scl_raw]

    tr_pkl, dp1 = gen_pack_batch(tr_pk_all, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dp1
    va_pkl, dp2 = gen_pack_batch(va_pk_all, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= dp2

    EXTRA_CARDS = [{"rank": "5", "suit": "Clubs", "key": "c_base"}, {"rank": "3", "suit": "Diamonds", "key": "c_base"}]
    var_h_recs = []
    for vi, hsz in enumerate((6, 7, 9, 10, 6, 7, 9, 10)):
        rv = tr_h_div[vi % len(tr_h_div)]
        pvv = copy.deepcopy(rv["pv"])
        h_orig = list(pvv.get("hand") or [])
        pvv["hand"] = h_orig[:hsz] if hsz <= len(h_orig) else (h_orig + EXTRA_CARDS[: hsz - len(h_orig)])
        ov_v = render_player_view(pvv, list(rv["legal_actions"]), enable_macros=True)
        var_h_recs.append({**rv, "obs": ov_v, "pv": pvv})
    var_h2, d11 = gen_2line_batch(var_h_recs, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d11
    if dirty_any:
        rc_path.write_text(json.dumps(rc_map), encoding="utf-8")

    tr_hc_clean = [(r, l1, full) for r, l1, l2, full in tr_hc2_all if is_clean_hc_l2(l2)]
    va_hc_clean = [(r, l1, full) for r, l1, l2, full in va_hc2_all if is_clean_hc_l2(l2)]
    tr_st_cl = [(r, l1, full) for r, l1, l2, full in tr_st2 if not is_clean_hc_l2(l2)]
    va_st_cl = [(r, l1, full) for r, l1, l2, full in va_st2 if not is_clean_hc_l2(l2)]
    tr_pr_cl = [(r, l1, full) for r, l1, l2, full in tr_pr2 if not is_clean_hc_l2(l2)]
    va_pr_cl = [(r, l1, full) for r, l1, l2, full in va_pr2 if not is_clean_hc_l2(l2)]
    tr_tp_pr = [x for x in tr_pr0j_t3 if is_clean_type_pair(x[4])][:20]
    va_tp_pr = [x for x in va_pr0j_t3 if is_clean_type_pair(x[4])][:8]
    tr_tp_st = [x for x in tr_st0j_t3 if is_clean_type_strong(x[4])][:20]
    va_tp_st = [x for x in va_st0j_t3 if is_clean_type_strong(x[4])][:8]
    tr_tp_all = tr_tp_pr[:14] + tr_tp_st[:14]
    va_tp_all = va_tp_pr[:5] + va_tp_st[:5]
    print(
        f"  [POOLS] HC={len(tr_hc_clean)}/{len(tr_hc2_all)} (VAL {len(va_hc_clean)}/{len(va_hc2_all)}) "
        f"| 0J_TypePair={len(tr_tp_pr)}/{len(va_tp_pr)} 0J_TypeStrong={len(tr_tp_st)}/{len(va_tp_st)} "
        f"| Pair={len(tr_pr_cl)} | Strong={len(tr_st_cl)} | Packs={len(tr_pkl)}/{len(va_pkl)}",
        flush=True,
    )
    assert len(tr_tp_pr) >= 10 and len(va_tp_pr) >= 4 and len(tr_tp_st) >= 10 and len(va_tp_st) >= 4, "Too few clean 0J Type rollouts!"

    # =========================================================================
    # STEP 1: QUEUE ALL PROBES & CAPTURE IN ONE BATCHED `l39_probe_batch_v2` CALL!
    # =========================================================================
    print("\n=== STEP 1: BATCHED MULTI-POS L39 CAPTURE (B=%d) + `E_bal` ROUTER ===" % probe_bs, flush=True)
    hc = H39Cache(uh, l2a_paths, batch_size=probe_bs)

    eng_tr_recs = [{"system_prompt": "", "obs": ep, "seed": "ENG"} for ep in ENG_TRN]
    eng_va_recs = [{"system_prompt": "", "obs": ep, "seed": "ENG"} for ep in ENG_VAL]
    DEC_NEGS = ["Best move: Buy Hologram ($7, X0.", "Best move: Buy Baron ($8, X1.", "Best move: Buy Ramen ($6, loses X0.", "Best move: Buy Constellation ($6, X0."]
    PK_DEC_NEGS = ["Best pick: Pick [0] Baron (X1.", "Best pick: Pick [1] Steel Card (X1.", "Best pick: Pick [0] Cavendish (X3.", "Best pick: Pick [2] Polychrome (X1."]
    NEUT_SH = ["Best move: Evaluate shop options.", "Best move: Check available items.", "Best move: Review shop cards and packs.", "Best move: Decide best shop action."]

    for r in eng_tr_recs + eng_va_recs:
        hc.queue(r, ""); hc.queue(r, "The ")
    for i, (r, l1, l2, full) in enumerate(tr_h2[:24] + va_h2):
        f_nodot = full.rstrip(".")
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        for pfx in (
            "", l1_toks[0], L1_OP, L1_OP + "\n",
            l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], _l1_penultimate(l1), l1, l1 + "\n",
            l1 + "\n" + l2_toks[0], l1 + "\n" + L2_OP, l1 + "\n" + L2_OP + "\n",
            l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))],
            full, full + nl_sfx, f_nodot + nl_sfx, full + "\n<tool_call>\n",
            full + "\n" + TOOL_PREFIX, full + "\n" + PLAY_CARDS_PREFIX,
            full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2",
            full + "\n" + DISC_CARDS_PREFIX, full + "\n" + DISC_CARDS_PREFIX + "0, 1, 2",
        ):
            hc.queue(r, pfx)
    for r, l1, _, _ in var_h2:
        hc.queue(r, l1); hc.queue(r, _l1_penultimate(l1))

    # Shop FSM (`S3a` period-end + `S3b` `($N)` cost-end!)
    tr_s_cost, va_s_cost = [], []
    for i, (r, cl) in enumerate(tr_scl[:24]):
        c_end = cut_shop_cost_end(cl)
        if c_end and c_end != cl:
            tr_s_cost.append((r, c_end))
            hc.queue(r, c_end); hc.queue(r, c_end + ("\n" if i % 3 != 2 else "\n\n"))
    for i, (r, cl) in enumerate(va_scl):
        c_end = cut_shop_cost_end(cl)
        if c_end and c_end != cl:
            va_s_cost.append((r, c_end))
            hc.queue(r, c_end); hc.queue(r, c_end + ("\n" if i % 3 != 2 else "\n\n"))
    for i, (r, cl) in enumerate(tr_scl[:20] + va_scl):
        mid_cl = cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip(".)")
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        for pfx in ("", "Best", "Best move", "Best move:", mid_cl, DEC_NEGS[i % len(DEC_NEGS)], cl, cl + nl_sfx, cl + "\n<tool_call>\n", cl + "\n" + TOOL_PREFIX, cl + "\n" + BUY_IDX_PREFIX):
            hc.queue(r, pfx)

    # Pack `Best pick:` FSM (`P0..P4`) + post-scratchpad `N17`!
    for i, (r, cl_pk) in enumerate(tr_pkl + va_pkl):
        mid_pk = cl_pk[: min(len(cl_pk) - 3, max(13, len(cl_pk) // 2))].rstrip(".")
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        nc = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
        tgt_pfx = cl_pk + f'\n<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc}, "targets": ['
        for pfx in (
            "", "Best", "Best pick", "Best pick:", mid_pk, PK_DEC_NEGS[i % len(PK_DEC_NEGS)],
            cl_pk, cl_pk + nl_sfx, cl_pk + "\n<tool_call>\n", cl_pk + "\n" + TOOL_PREFIX,
            cl_pk + "\n" + PACK_IDX_PREFIX, tgt_pfx, TOOL_PREFIX,
        ):
            hc.queue(r, pfx)

    for r in tr_bl + va_bl:
        hc.queue(r, ""); hc.queue(r, TOOL_PREFIX)

    # --- QUEUE ALL BEHAVIORAL RULE TWINS ---
    # 0. H4d_HC_Pairs_to_None (multi-Joker diverse HC pos + Pair/Strong negs!)
    h4d_hc_tr_div = []
    for i, (r, l1, _) in enumerate(tr_hc_clean[:20]):
        if i % 2 == 0:
            h4d_hc_tr_div.append((r, l1, None))
        else:
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(1 + (i % 4))]
            ov, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=1 + (i % 3), disc_left=1 + (i % 3), add_retry_err=(i % 6 == 5))
            h4d_hc_tr_div.append((r, l1, ov))
    h4d_hc_va_div = []
    for i, (r, l1, _) in enumerate(va_hc_clean[:6]):
        if i % 2 == 0:
            h4d_hc_va_div.append((r, l1, None))
        else:
            jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(1 + (i % 3))]
            ov, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=2, hands_left=2, disc_left=2, add_retry_err=False)
            h4d_hc_va_div.append((r, l1, ov))
    for r, l1, ov in h4d_hc_tr_div + h4d_hc_va_div:
        hc.queue(r, l1 + "\n" + L2_OP, obs_ov=ov)
    for r, l1, _ in tr_pr_cl[:20] + va_pr_cl[:6] + tr_st_cl[:20] + va_st_cl[:6]:
        hc.queue(r, l1 + "\n" + L2_OP)

    # 1. N8 (Clean 2-line HC discard — `val_neg=0.0000L` proven in 077!)
    n8_d0_tr = [twin_set_discards_zero(r) for r, _, _ in tr_hc_clean[:20]]
    n8_d0_va = [twin_set_discards_zero(r) for r, _, _ in va_hc_clean[:6]]
    for (r, _, full), ov in zip(tr_hc_clean[:20], n8_d0_tr):
        hc.queue(r, full + "\n" + TOOL_PREFIX); hc.queue(r, full + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, ""); hc.queue(r, full)
    for (r, _, full), ov in zip(va_hc_clean[:6], n8_d0_va):
        hc.queue(r, full + "\n" + TOOL_PREFIX); hc.queue(r, full + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, "")
    for r, _, full in tr_st_cl[:20] + va_st_cl[:6] + tr_pr_cl[:20] + va_pr_cl[:6]:
        hc.queue(r, full + "\n" + TOOL_PREFIX)

    # 1b. CONDITIONAL `0-Joker & D>=1` `Type:` MICRO-AUDIT + `N8b_0jok_TypePair_disc` (`086` Probe 1A+1B!)
    tp_jok_tr: list[str] = []
    tp_d0_tr: list[str] = []
    for i, (r, _, _, full, l3) in enumerate(tr_tp_all):
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(1 + (i % 4))]
        oj, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=2 + (i % 3), disc_left=1 + (i % 3), add_retry_err=False)
        od = twin_set_discards_zero(r)
        tp_jok_tr.append(oj); tp_d0_tr.append(od)
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        for pfx in (
            full + nl_sfx, full + "\n" + l3_toks[0], full + "\n" + L3_OP,
            full + "\n" + l3.rstrip("."), full + "\nType: Two", full + "\n" + l3,
            full + "\n" + l3 + nl_sfx, full + "\n" + l3 + "\n" + TOOL_PREFIX,
            full + "\n" + l3 + "\n" + PLAY_CARDS_PREFIX, full + "\n" + l3 + "\n" + DISC_CARDS_PREFIX,
        ):
            hc.queue(r, pfx)
        hc.queue(r, full + nl_sfx, obs_ov=oj); hc.queue(r, full + nl_sfx, obs_ov=od)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, obs_ov=oj)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, obs_ov=od)

    tp_jok_va: list[str] = []
    tp_d0_va: list[str] = []
    for i, (r, _, _, full, l3) in enumerate(va_tp_all):
        jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(1 + (i % 3))]
        oj, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=2, disc_left=2, add_retry_err=False)
        od = twin_set_discards_zero(r)
        tp_jok_va.append(oj); tp_d0_va.append(od)
        nl_sfx = "\n" if (i % 3 != 2) else "\n\n"
        for pfx in (
            full + nl_sfx, full + "\n" + l3_toks[0], full + "\n" + L3_OP,
            full + "\n" + l3.rstrip("."), full + "\nType: Two", full + "\n" + l3,
            full + "\n" + l3 + nl_sfx, full + "\n" + l3 + "\n" + TOOL_PREFIX,
            full + "\n" + l3 + "\n" + PLAY_CARDS_PREFIX, full + "\n" + l3 + "\n" + DISC_CARDS_PREFIX,
        ):
            hc.queue(r, pfx)
        hc.queue(r, full + nl_sfx, obs_ov=oj); hc.queue(r, full + nl_sfx, obs_ov=od)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, obs_ov=oj)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, obs_ov=od)

    # Extra `tr_tp_pr` / `tr_tp_st` (beyond `tr_tp_all[:14]`) for full `N8b_0jok_TypePair_disc` pool!
    n8b_pr_jok_tr, n8b_pr_d0_tr = [], []
    for i, (r, _, _, full, l3) in enumerate(tr_tp_pr):
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(1 + (i % 4))]
        oj, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=2 + (i % 3), disc_left=1 + (i % 3), add_retry_err=False)
        od = twin_set_discards_zero(r)
        n8b_pr_jok_tr.append(oj); n8b_pr_d0_tr.append(od)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, obs_ov=oj)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, obs_ov=od)
        hc.queue(r, full + "\n" + l3)
    n8b_pr_jok_va, n8b_pr_d0_va = [], []
    for i, (r, _, _, full, l3) in enumerate(va_tp_pr):
        jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(1 + (i % 3))]
        oj, _, _ = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=2, disc_left=2, add_retry_err=False)
        od = twin_set_discards_zero(r)
        n8b_pr_jok_va.append(oj); n8b_pr_d0_va.append(od)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, obs_ov=oj)
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, obs_ov=od)
    for r, _, _, full, l3 in tr_tp_st + va_tp_st:
        hc.queue(r, full + "\n" + l3 + "\n" + TOOL_PREFIX)
    # `0-Joker` High Card (`Pairs: None.`) at `full + "\n"` (causal neg for `H6_0jok_L2nl_to_Type` + pos for `H6_hand_L2_nl_to_tc`!)
    for r, _, full in tr_hc_clean[:14] + va_hc_clean[:5]:
        hc.queue(r, full + "\n")

    # 2. N11a & N11b (2-line + 3-line `Type:` + bare `The House` `+24L` zero-error closers -> 0 `bad_args`!)
    K5_BALANCED = [
        ("0, 1, 2, 3, 4", "0, 1, 3, 4", "0, 4"),
        ("1, 2, 3, 4, 5", "1, 2, 4, 5", "1, 5"),
        ("2, 3, 4, 5, 6", "2, 3, 5, 6", "2, 6"),
        ("3, 4, 5, 6, 7", "3, 4, 6, 7", "3, 7"),
        ("1, 2, 3, 4, 6", "1, 2, 4, 6", "1, 6"),
        ("0, 1, 2, 3, 5", "0, 1, 3, 5", "0, 5"),
        ("3, 4, 6, 7, 2", "3, 4, 7, 2", "3, 2"),
        ("4, 7, 0, 1, 2", "4, 0, 1, 2", "4, 2"),
        ("0, 1, 3, 4, 6", "0, 1, 4, 6", "0, 3, 6"),
        ("1, 2, 4, 5, 7", "1, 2, 5, 7", "1, 5, 7"),
        ("2, 3, 4, 5, 7", "2, 3, 5, 7", "2, 7"),
        ("0, 1, 2, 4, 6", "0, 2, 4, 6", "0, 6"),
        ("1, 2, 3, 5, 7", "1, 3, 5, 7", "1, 7"),
        ("0, 2, 3, 4, 5", "0, 2, 4, 5", "0, 3, 5"),
        ("2, 3, 5, 6, 7", "2, 5, 6, 7", "2, 5, 7"),
        ("0, 1, 3, 5, 7", "0, 3, 5, 7", "0, 5, 7"),
    ]
    tr_h2_disc = [x for x in tr_h2 if int((x[0]["pv"].get("current_round") or {}).get("discards_left", 0)) >= 1]
    va_h2_disc = [x for x in va_h2 if int((x[0]["pv"].get("current_round") or {}).get("discards_left", 0)) >= 1]
    n11a_tr_src = [(r, full + "\n") for r, _, _, full in tr_h2[:16]] + [(r, full + "\n" + l3 + "\n") for r, _, _, full, l3 in tr_tp_st[:8]]
    n11a_va_src = [(r, full + "\n") for r, _, _, full in va_h2[:6]] + [(r, full + "\n" + l3 + "\n") for r, _, _, full, l3 in va_tp_st[:3]]
    n11b_tr_src = [(r, full + "\n") for r, _, _, full in tr_h2_disc[:14]] + [(r, full + "\n" + l3 + "\n") for r, _, _, full, l3 in tr_tp_pr[:10]] + [(rp, "") for rp, _, _, _ in hs_tr_recs[:6]]
    n11b_va_src = [(r, full + "\n") for r, _, _, full in va_h2_disc[:5]] + [(r, full + "\n" + l3 + "\n") for r, _, _, full, l3 in va_tp_pr[:4]] + [(rp, "") for rp, _, _, _ in hs_va_recs[:2]]
    for pool in (n11a_tr_src, n11a_va_src):
        reps = (0, 1) if len(pool) > 10 else (0,)
        for i, (r, spfx) in enumerate(pool):
            for rep_k in reps:
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                pfx = spfx + PLAY_CARDS_PREFIX
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", "); hc.queue(r, spfx + '<tool_call>\n{"name": "play_hand"')
    for pool in (n11b_tr_src, n11b_va_src):
        reps = (0, 1) if len(pool) > 12 else (0,)
        for i, (r, spfx) in enumerate(pool):
            for rep_k in reps:
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                pfx = spfx + DISC_CARDS_PREFIX
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", "); hc.queue(r, spfx + '<tool_call>\n{"name": "discard"')

    # 3. SHOP ENGINE TWINS (pruned non-linear N16/N22 -> 2x faster Step 2!)
    n12_twins: dict[str, list] = {"tr": [], "va": []}
    n_bau_twins: dict[str, list] = {"tr": [], "va": []}
    n15a_twins: dict[str, list] = {"tr": [], "va": []}
    n14_twins: dict[str, list] = {"tr": [], "va": []}
    n_pl_twins: dict[str, list] = {"tr": [], "va": []}
    n_cel_twins: dict[str, list] = {"tr": [], "va": []}
    n_ht_twins: dict[str, list] = {"tr": [], "va": []}
    n20_twins: dict[str, list] = {"tr": [], "va": []}

    DOLS_55 = [8, 10, 12, 14, 18, 22]
    for tag, pool, jp, cp, hp, plp, tp in (
        ("tr", tr_scl[:24], TRAIN_FLAT_JOKERS, TRAIN_TARGET0_CONSUMABLES, TR_HAND_TAROTS, TRAIN_PLANETS, TR_TAROTS_10),
        ("va", va_scl[:8], VAL_FLAT_JOKERS, VAL_TARGET0_CONSUMABLES, VA_HAND_TAROTS, VAL_PLANETS, VA_TAROTS_6),
    ):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            sh2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
            bst_2 = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl

            # --- N12a & N12 (5/5 no-Buy; `opl` includes Planets + Hermit + Temperance + 50% 2/2 cons!) ---
            d55 = DOLS_55[i % len(DOLS_55)]
            pv5 = copy.deepcopy(r["pv"]); pv5.setdefault("game", {})["dollars"] = d55; pv5["game"]["joker_slots"] = 5
            pv5["jokers"] = [_mk_joker(k) for k in j5]; pv5["consumables"] = []
            pv5.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=5), _mk_joker(sh2[1], cost=5)]
            pv5["shop"]["boosters"] = list(bst_2); pv5["shop"]["vouchers"] = []
            o55 = render_player_view(pv5, _rebuild_shop_legal(pv5), enable_macros=True)

            pv_lt = copy.deepcopy(pv5); pv_lt["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
            olt = render_player_view(pv_lt, _rebuild_shop_legal(pv_lt), enable_macros=True)

            pv_pl = copy.deepcopy(pv5)
            ck_pl = "c_hermit" if (i % 4 == 2) else ("c_temperance" if (i % 4 == 3) else plp[i % len(plp)])
            pair_pl = [_mk_cons(ck_pl, cost=3), _mk_joker(sh2[0], cost=5)]
            pv_pl["shop"]["jokers"] = pair_pl if (i % 2 == 0) else list(reversed(pair_pl))
            if i % 2 == 1:
                pv_pl["consumables"] = [_mk_cons(hp[0]), _mk_cons(hp[1])]
            opl = render_player_view(pv_pl, _rebuild_shop_legal(pv_pl), enable_macros=True)
            n12_twins[tag].append((r, cl_u, o55, olt, opl))
            for ov in (o55, olt, opl):
                hc.queue(r, "Best move:", obs_ov=ov); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o55)

            # --- N_cons_2of2_buy_and_use (FIXED Subagent #28: Hermit/Temp pos + `<5/5 + 2/2 + Buy Joker` neg!) ---
            pv_b2 = copy.deepcopy(pv5)
            pv_b2["consumables"] = [_mk_cons(hp[i % len(hp)]), _mk_cons(hp[(i + 1) % len(hp)])]
            ck_b = "c_hermit" if (i % 4 == 2) else ("c_temperance" if (i % 4 == 3) else plp[i % len(plp)])
            pair_b = [_mk_cons(ck_b, cost=3), _mk_joker(sh2[0], cost=5)]
            pv_b2["shop"]["jokers"] = pair_b if (i % 2 == 0) else list(reversed(pair_b))
            o_bau = render_player_view(pv_b2, _rebuild_shop_legal(pv_b2), enable_macros=True)
            pv_b0 = copy.deepcopy(pv_b2); pv_b0["consumables"] = []
            o_bc_pl = render_player_view(pv_b0, _rebuild_shop_legal(pv_b0), enable_macros=True)
            # Hard neg: `<5/5` Jokers + `2/2` Consumables + Buying a shop Joker (`buy_card[0]` legal!)
            pv_bj = copy.deepcopy(pv_b2); pv_bj["jokers"] = [_mk_joker(k) for k in j5[: 2 + (i % 3)]]
            o_bc_jk2 = render_player_view(pv_bj, _rebuild_shop_legal(pv_bj), enable_macros=True)
            cl_pl = f"Best move: Buy {ck_b[2:].replace('_', ' ').title()} ($3)."
            cl_jk = f"Best move: Buy {sh2[0][2:].replace('_', ' ').title()} ($5)."
            n_bau_twins[tag].append((r, cl_pl, cl_jk, o_bau, o_bc_pl, olt, o_bc_jk2))
            for ov in (o_bau, o_bc_pl, olt):
                hc.queue(r, cl_pl + "\n" + BUY_PFX, obs_ov=ov)
            hc.queue(r, cl_jk + "\n" + BUY_PFX, obs_ov=o_bc_jk2)
            hc.queue(r, cl_pl + "\n" + TOOL_PREFIX, obs_ov=o_bau)

            # --- N15a (Shop `Best move:` -> ` Use` across 1..5/5 Jokers!) ---
            def _mk_n15(ckeys: list[str]) -> str:
                pvc = copy.deepcopy(r["pv"]); pvc.setdefault("game", {})["dollars"] = 3 + (i % 4) * 3; pvc["game"]["joker_slots"] = 5
                pvc["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 5)]]
                pvc["consumables"] = [_mk_cons(ck) for ck in ckeys]
                pvc.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=8), _mk_joker(sh2[1], cost=8)]
                pvc["shop"]["boosters"] = list(bst_2) if (i % 2 == 0) else []; pvc["shop"]["vouchers"] = []
                return render_player_view(pvc, _rebuild_shop_legal(pvc), enable_macros=True)
            o_t0, o_nc, o_ht = _mk_n15([cp[i % len(cp)]]), _mk_n15([]), _mk_n15([hp[i % len(hp)]])
            n15a_twins[tag].append((r, cl_u, o_t0, o_nc, o_ht))
            for ov in (o_t0, o_nc, o_ht):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_t0); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_t0)

            # --- N14 (Open Buffoon, restored c67 ws_neg_h where it PASSED!) ---
            own14 = [jp[(i + k) % len(jp)] for k in range(i % 5)]
            ts14 = [tp[i % len(tp)], tp[(i + 1) % len(tp)]]
            bslot = i % 2
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, dollars=10)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, booster_key="p_standard_normal_1", other_booster_key="p_celestial_normal_1", dollars=10)
            o_55b, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=j5, tarot_keys=ts14, buffoon_slot=bslot, dollars=10)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own14, tarot_keys=ts14, buffoon_slot=bslot, dollars=3)
            pv_jk = copy.deepcopy(r["pv"]); pv_jk.setdefault("game", {})["dollars"] = 10; pv_jk["game"]["joker_slots"] = 5
            pv_jk["jokers"] = [_mk_joker(k) for k in own14]
            pv_jk.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=5), _mk_cons(ts14[0], cost=3)]
            b0 = {"key": "p_buffoon_normal_1", "cost": 4}; b1 = {"key": "p_arcana_normal_1", "cost": 4}
            pv_jk["shop"]["boosters"] = [b0, b1] if bslot == 0 else [b1, b0]; pv_jk["shop"]["vouchers"] = []
            o_jok = render_player_view(pv_jk, _rebuild_shop_legal(pv_jk), enable_macros=True)
            n14_twins[tag].append((r, cl_u, o_buf, o_std, o_55b, o_brk, o_jok))
            for ov in (o_buf, o_std, o_55b, o_brk, o_jok):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_buf); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_buf)

            # --- N_shop_5of5_buy_planet & N_shop_5of5_open_celestial (PROVEN PASS in 082!) ---
            pl_k = plp[i % len(plp)]
            d_pl = 6 + (i % 5) * 4
            o_plc = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="planet_card", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            o_tar = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="tarot_card", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i, tarot_key=hp[i % len(hp)])
            o_cel = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="celestial_pack", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            o_ltc = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="lt5_celestial", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            o_jko = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=d_pl, mode="jokers_only", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            o_bkp = make_5of5_planet_celestial_obs(r, joker_keys=j5, dollars=1, mode="broke", planet_key=pl_k, flat_jokers=sh2, ante=2 + (i % 5), slot_idx=i)
            n_pl_twins[tag].append((r, cl_u, o_plc, o_tar, o_jko, o_bkp))
            n_cel_twins[tag].append((r, cl_u, o_cel, o_jko, o_ltc, o_bkp))
            for ov in (o_plc, o_tar, o_cel, o_ltc, o_jko, o_bkp):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_plc); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_plc)
            hc.queue(r, "", obs_ov=o_cel); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_cel)

            # --- NEW N_shop_buy_hermit_temp (Subagent #28 HUGE +EV cash printer, 0..5/5 Jokers, 0/2 & 2/2 cons!) ---
            ht_mode = "hermit" if (i % 2 == 0) else "temperance"
            ht_j = j5[: (2 + (i % 4))] if ht_mode == "temperance" else j5[: (i % 6)]
            ht_d = [12, 16, 20, 28, 36][i % 5] if ht_mode == "hermit" else [5, 10, 16, 24, 32][i % 5]
            c22 = (i % 2 == 1)
            o_htp = make_hermit_temp_shop_obs(r, joker_keys=ht_j, dollars=ht_d, mode=ht_mode, flat_jokers=sh2, other_tarot=hp[i % len(hp)], cons_2of2=c22, cons_fill=hp[:2], slot_idx=i, ante=2 + (i % 5))
            o_hto = make_hermit_temp_shop_obs(r, joker_keys=ht_j, dollars=ht_d, mode="other_tarot", flat_jokers=sh2, other_tarot=hp[i % len(hp)], cons_2of2=c22, cons_fill=hp[:2], slot_idx=i, ante=2 + (i % 5))
            o_htj = make_hermit_temp_shop_obs(r, joker_keys=ht_j, dollars=ht_d, mode="jokers_only", flat_jokers=sh2, other_tarot=hp[i % len(hp)], cons_2of2=c22, cons_fill=hp[:2], slot_idx=i, ante=2 + (i % 5))
            o_htb = make_hermit_temp_shop_obs(r, joker_keys=ht_j, dollars=1, mode="broke", flat_jokers=sh2, other_tarot=hp[i % len(hp)], cons_2of2=c22, cons_fill=hp[:2], slot_idx=i, ante=2 + (i % 5))
            n_ht_twins[tag].append((r, cl_u, o_htp, o_hto, o_htj, o_htb))
            for ov in (o_htp, o_hto, o_htj, o_htb):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_htp); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_htp)

            # --- FIXED N20_shop_redeem_voucher (`$16..$42`, dropped fuzzy `low_voucher` neg -> clean PASS!) ---
            v_hi_pool = S_TIER_VOUCHERS_TRAIN if tag == "tr" else S_TIER_VOUCHERS_VAL
            j_v = j5[: 2 + (i % 4)]
            d_v = [16, 20, 26, 34, 42][i % 5]
            d_vb = [6, 7, 8, 9][i % 4]
            o_vh = make_voucher_shop_obs(r, joker_keys=j_v, dollars=d_v, shop_jokers=sh2, voucher_key=v_hi_pool[i % len(v_hi_pool)], ante=2 + (i % 5))
            o_vn = make_voucher_shop_obs(r, joker_keys=j_v, dollars=d_v, shop_jokers=sh2, voucher_key=None, ante=2 + (i % 5))
            o_vb = make_voucher_shop_obs(r, joker_keys=j_v, dollars=d_vb, shop_jokers=sh2, voucher_key=v_hi_pool[i % len(v_hi_pool)], ante=2 + (i % 5))
            n20_twins[tag].append((r, cl_u, o_vh, o_vn, o_vb))
            for ov in (o_vh, o_vn, o_vb):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_vh); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_vh)

    # 4. N17b (Unpickable packs: 75% 5/5 Buffoon + 25% 5/5+2/2 unpickable Arcana -> bare TOOL_PREFIX `skip`!)
    n17b_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, b_bl, b_h, jp, tp in (("tr", tr_bl[:12], tr_st_raw[:12], TRAIN_FLAT_JOKERS, TR_HAND_TAROTS), ("va", va_bl[:4], va_st_raw[:4], VAL_FLAT_JOKERS, VA_HAND_TAROTS)):
        for i, r in enumerate(b_bl):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            if i % 4 == 3:
                o_unp, _, _ = make_pack_obs(r, kind="Arcana", joker_keys=j5, pack_cards=[_mk_cons("c_judgement"), _mk_cons("c_emperor")], legal_idxs=[], hand_cards=b_h[i % len(b_h)]["pv"]["hand"], cons_keys=tp[:2], ante=4)
            else:
                o_unp, _, _ = make_pack_obs(r, kind="Buffoon", joker_keys=j5, pack_cards=[_mk_joker(jp[(i + 5) % len(jp)]), _mk_joker(jp[(i + 6) % len(jp)])], legal_idxs=[], ante=3)
            o_ok5, _, _ = make_pack_obs(r, kind="Celestial", joker_keys=j5, pack_cards=[_mk_cons("c_mercury"), _mk_cons("c_jupiter"), _mk_cons("c_pluto")], legal_idxs=[0, 1, 2], ante=3)
            o_pka, _, _ = make_pack_obs(r, kind="Arcana", joker_keys=j5, pack_cards=[_mk_cons(tp[0]), _mk_cons("c_hermit")], legal_idxs=[0, 1], hand_cards=b_h[i % len(b_h)]["pv"]["hand"], ante=3)
            n17b_twins[tag].append((r, o_unp, o_ok5, o_pka))
            for ov in (o_unp, o_ok5, o_pka):
                hc.queue(r, "", obs_ov=ov); hc.queue(r, TOOL_PREFIX, obs_ov=ov)

    # 5. VERIFIED ANTE 4-8 BOSS GUARDS (`N_house_allfd_disc`, `N_reroll_large_boss`, `N_psychic_pad5`, `N_verdant_leaf_sell`!)
    # 5a. `N_house_allfd_disc`: `>=6 ??` skips `Hand:` straight to `<tool_call>` -> bare `TOOL_PREFIX` `"discard"`!
    for rp, r_d0, rf, ru in hs_tr_recs + hs_va_recs:
        hc.queue(rp, ""); hc.queue(rp, TOOL_PREFIX); hc.queue(rp, DISC_CARDS_PREFIX)
        hc.queue(r_d0, ""); hc.queue(r_d0, TOOL_PREFIX)
        hc.queue(rf, TOOL_PREFIX); hc.queue(ru, TOOL_PREFIX)

    # 5b. `N_reroll_large_boss` (`Violet Vessel` + `The Wall` + `Director's Cut`/`Retcon` -> `reroll_boss`!)
    rr_boss_twins: dict[str, list] = {"tr": [], "va": []}
    SLOTS_BL = ["Boss", "Boss", "Small", "Big"]
    for tag, n_b, b_bl, jp, safe_b in (("tr", 24, tr_bl, TRAIN_FLAT_JOKERS, SAFE_BOSSES_TRAIN), ("va", 8, va_bl, VAL_FLAT_JOKERS, SAFE_BOSSES_VAL)):
        for i in range(n_b):
            r = b_bl[i % len(b_bl)]
            jks = [jp[(i + k) % len(jp)] for k in range(3 + (i % 3))]
            sl = SLOTS_BL[i % 4]
            bk = "bl_final_vessel" if (i % 2 == 0) else "bl_wall"
            ante_b = 8 if bk == "bl_final_vessel" else (4 + (i % 4))
            vchs = ["v_directors_cut"] if (i % 2 == 0) else ["v_directors_cut", "v_retcon"]
            d_ok = [10, 14, 20, 28, 45][i % 5]
            o_pos, _, _ = make_reroll_boss_obs(r, boss_key=bk, vouchers=vchs, dollars=d_ok, jokers=jks, select_slot=sl, reroll_legal=True, ante=ante_b)
            if i % 2 == 0:
                o_noleg, _, _ = make_reroll_boss_obs(r, boss_key=bk, vouchers=vchs, dollars=[4, 7, 9][i % 3], jokers=jks, select_slot=sl, reroll_legal=False, ante=ante_b)
            else:
                o_noleg, _, _ = make_reroll_boss_obs(r, boss_key=bk, vouchers=["v_directors_cut"], dollars=24, jokers=jks, select_slot=sl, reroll_legal=False, ante=ante_b)
            o_safe, _, _ = make_reroll_boss_obs(r, boss_key=safe_b[i % len(safe_b)], vouchers=vchs, dollars=d_ok, jokers=jks, select_slot=sl, reroll_legal=True, ante=ante_b)
            rr_boss_twins[tag].append((r, o_pos, o_noleg, o_safe))
            for ov in (o_pos, o_noleg, o_safe):
                hc.queue(r, TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_pos)

    # 5c. `N_psychic_pad5` (2-line!)
    psy_twins: dict[str, list] = {"tr": [], "va": []}
    K_PSY = ["0", "1, 2", "0, 1, 2", "0, 1, 3, 4", "2", "2, 3", "1, 3, 4", "1, 2, 4, 5"]
    for tag, hpool, jp in (("tr", tr_h2[:20], TRAIN_FLAT_JOKERS), ("va", va_h2[:8], VAL_FLAT_JOKERS)):
        for i, (r, _, _, full) in enumerate(hpool):
            jks = [jp[(i + k) % len(jp)] for k in range(i % 4)]
            o_p = make_psychic_boss_obs(r, is_psychic=True, jokers=jks, ante=1 + (i % 5))
            o_n = make_psychic_boss_obs(r, is_psychic=False, jokers=jks, ante=1 + (i % 5))
            o_u = make_psychic_boss_obs(r, is_psychic=False, jokers=jks, ante=1 + (i % 5), upcoming_psychic=True)
            sk = K_PSY[i % len(K_PSY)]
            s5 = K5_BALANCED[i % len(K5_BALANCED)][0]
            psy_twins[tag].append((r, full, o_p, o_n, o_u, sk, s5))
            for ov in (o_p, o_n, o_u):
                hc.queue(r, full + "\n" + PLAY_CARDS_PREFIX + sk, obs_ov=ov)
            hc.queue(r, full + "\n" + PLAY_CARDS_PREFIX + s5, obs_ov=o_p)
            hc.queue(r, full + "\n" + DISC_CARDS_PREFIX + sk, obs_ov=o_p)

    # 5d. `N_verdant_leaf_sell` (2-line, FIXED Subagent #28: `zero_jokers` instead of `one_joker`!)
    vl_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, hpool, jp, xmp in (("tr", tr_h2[:20], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS), ("va", va_h2[:8], VAL_FLAT_JOKERS, VAL_XMULT_CLEAN)):
        for i, (r, _, _, full) in enumerate(hpool):
            n_j = 2 + (i % 4)
            jks = [jp[(i + k) % len(jp)] for k in range(n_j - 1)] + [xmp[i % len(xmp)]]
            o_act = make_verdant_leaf_obs(r, mode="active", jokers=jks, ante=8)
            o_dis = make_verdant_leaf_obs(r, mode="disabled", jokers=jks, ante=8)
            o_pil = make_verdant_leaf_obs(r, mode="plant_pillar_a8", jokers=jks, ante=8)
            o_0jk = make_verdant_leaf_obs(r, mode="zero_jokers", jokers=jks, ante=8)
            vl_twins[tag].append((r, full, o_act, o_dis, o_pil, o_0jk))
            for ov in (o_act, o_dis, o_pil, o_0jk):
                hc.queue(r, full + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_act)

    hc.flush("c71_all")
    hc.save()

    # Resolve FSM & Router captures (0ms CPU lookups!)
    eng_tr = [hc.get(r, "", "The") for r in eng_tr_recs] + [hc.get(r, "The ", "sky") for r in eng_tr_recs]
    eng_va = [hc.get(r, "", "The") for r in eng_va_recs] + [hc.get(r, "The ", "sky") for r in eng_va_recs]

    tr_h2_fsm = tr_h2[:24]
    tr_scl_fsm = tr_scl[:20]
    h_t0_tr     = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _ in tr_h2_fsm]
    h_t0_va     = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _ in va_h2]
    h_l1p1_tr   = [hc.get(r, l1_toks[0], ":") for r, _, _, _ in tr_h2_fsm]
    h_l1p1_va   = [hc.get(r, l1_toks[0], ":") for r, _, _, _ in va_h2]
    h_l1op_tr   = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _ in tr_h2_fsm[:14]]
    h_l1op_va   = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _ in va_h2[:5]]
    h_l1opnl_tr = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _ in tr_h2_fsm[:10]]
    h_l1opnl_va = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _ in va_h2[:4]]
    h_l1mid_tr  = [hc.get(r, l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], "\n") for r, l1, _, _ in tr_h2_fsm[:12]] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in tr_h2_fsm] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in var_h2]
    h_l1mid_va  = [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in va_h2]
    h_l1end_tr  = [hc.get(r, l1, "\n") for r, l1, _, _ in tr_h2_fsm] + [hc.get(r, l1, "\n") for r, l1, _, _ in var_h2]
    h_l1end_va  = [hc.get(r, l1, "\n") for r, l1, _, _ in va_h2]
    h_l1nl_tr   = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _ in tr_h2_fsm]
    h_l1nl_va   = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _ in va_h2]
    h_l2p1_tr   = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _ in tr_h2_fsm]
    h_l2p1_va   = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _ in va_h2]
    h_l2op_tr   = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _ in tr_h2_fsm[:14]]
    h_l2op_va   = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _ in va_h2[:6]]
    h_l2opnl_tr = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _ in tr_h2_fsm[:10]]
    h_l2opnl_va = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _ in va_h2[:4]]
    h_l2mid_tr  = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _ in tr_h2_fsm]
    h_l2mid_va  = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _ in va_h2]
    h_l2end_tr  = [hc.get(r, full, "\n") for r, _, _, full in tr_h2_fsm]
    h_l2end_va  = [hc.get(r, full, "\n") for r, _, _, full in va_h2]
    h_l2nl_tr   = [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full) in enumerate(tr_h2_fsm)]
    h_l2nl_va   = [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full) in enumerate(va_h2)]
    h_tc_tr     = [hc.get(r, full + "\n<tool_call>\n", '{"', "<tool_call>") for r, _, _, full in tr_h2_fsm[:8]]
    h_tp_tr     = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full in tr_h2_fsm[:12]]
    h_tp_va     = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full in va_h2[:6]]
    h_pl0_tr    = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, full in tr_h2_fsm[:10]]
    h_pl0_va    = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, full in va_h2[:5]]
    h_pl_tr     = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in tr_h2_fsm[:10]]
    h_pl_va     = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in va_h2[:5]]
    h_dc_tr     = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, full in tr_h2_fsm[:10]]
    h_dc_va     = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, full in va_h2[:5]]
    h_dcm_tr    = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in tr_h2_fsm[:10]]
    h_dcm_va    = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in va_h2[:5]]

    s_t0_tr      = [hc.get(r, "", "Best", "<tool_call>") for r, _ in tr_scl_fsm]
    s_t0_va      = [hc.get(r, "", "Best", "<tool_call>") for r, _ in va_scl]
    s_bs_tr      = [hc.get(r, "Best", " move") for r, _ in tr_scl_fsm]
    s_bs_va      = [hc.get(r, "Best", " move") for r, _ in va_scl]
    s_nc_tr      = [hc.get(r, "Best move", ":") for r, _ in tr_scl_fsm]
    s_nc_va      = [hc.get(r, "Best move", ":") for r, _ in va_scl]
    s_bm_tr      = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in tr_scl_fsm[:12]]
    s_bm_va      = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in va_scl[:6]]
    s_cl_dot_tr  = [hc.get(r, cl, "\n") for r, cl in tr_scl_fsm]
    s_cl_dot_va  = [hc.get(r, cl, "\n") for r, cl in va_scl]
    s_cl_cost_tr = [hc.get(r, ce, "\n") for r, ce in tr_s_cost]
    s_cl_cost_va = [hc.get(r, ce, "\n") for r, ce in va_s_cost]
    s_cl_tr      = s_cl_dot_tr + s_cl_cost_tr[:10]
    s_cl_va      = s_cl_dot_va + s_cl_cost_va[:4]
    s_nl_tr      = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(tr_scl_fsm)] + [hc.get(r, ce + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, ce) in enumerate(tr_s_cost[:10])]
    s_nl_va      = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(va_scl)] + [hc.get(r, ce + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, ce) in enumerate(va_s_cost[:4])]
    s_tc_tr      = [hc.get(r, cl + "\n<tool_call>\n", '{"', "<tool_call>") for r, cl in tr_scl_fsm[:8]]
    s_mid_tr     = [hc.get(r, cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip(".)"), "<tool_call>") for r, cl in tr_scl_fsm] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(tr_scl_fsm[:10])]
    s_mid_va     = [hc.get(r, cl[: min(len(cl) - 3, max(12, len(cl) // 2))].rstrip(".)"), "<tool_call>") for r, cl in va_scl] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(va_scl[:4])]
    s_tp_tr      = [hc.get(r, cl + "\n" + TOOL_PREFIX, "buy", "next") for r, cl in tr_scl_fsm[:12]]
    s_tp_va      = [hc.get(r, cl + "\n" + TOOL_PREFIX, "buy", "next") for r, cl in va_scl[:6]]
    s_buy_tr     = [hc.get(r, clp + "\n" + BUY_PFX, buy_and_tok, buy_card_tok, obs_ov=ob) for r, clp, _, ob, _, _, _ in n_bau_twins["tr"][:12]]
    s_buy_va     = [hc.get(r, clp + "\n" + BUY_PFX, buy_and_tok, buy_card_tok, obs_ov=ob) for r, clp, _, ob, _, _, _ in n_bau_twins["va"][:6]]
    s_bi_tr      = [hc.get(r, cl + "\n" + BUY_IDX_PREFIX, "1", "0") for r, cl in tr_scl_fsm[:12]]
    s_bi_va      = [hc.get(r, cl + "\n" + BUY_IDX_PREFIX, "1", "0") for r, cl in va_scl[:6]]

    # Pack `Best pick:` FSM sites!
    pk_t0_tr  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in tr_pkl]
    pk_t0_va  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in va_pkl]
    pk_bs_tr  = [hc.get(r, "Best", " pick") for r, _ in tr_pkl]
    pk_bs_va  = [hc.get(r, "Best", " pick") for r, _ in va_pkl]
    pk_nc_tr  = [hc.get(r, "Best pick", ":") for r, _ in tr_pkl]
    pk_nc_va  = [hc.get(r, "Best pick", ":") for r, _ in va_pkl]
    pk_op_tr  = [hc.get(r, "Best pick:", " Pick", "<tool_call>") for r, _ in tr_pkl[:14]]
    pk_op_va  = [hc.get(r, "Best pick:", " Pick", "<tool_call>") for r, _ in va_pkl[:6]]
    pk_mid_tr = [hc.get(r, cl[: min(len(cl) - 3, max(13, len(cl) // 2))].rstrip("."), "\n") for r, cl in tr_pkl] + [hc.get(r, PK_DEC_NEGS[i % len(PK_DEC_NEGS)], "\n") for i, (r, _) in enumerate(tr_pkl[:10])]
    pk_mid_va = [hc.get(r, cl[: min(len(cl) - 3, max(13, len(cl) // 2))].rstrip("."), "\n") for r, cl in va_pkl] + [hc.get(r, PK_DEC_NEGS[i % len(PK_DEC_NEGS)], "\n") for i, (r, _) in enumerate(va_pkl[:4])]
    pk_cl_tr  = [hc.get(r, cl, "\n") for r, cl in tr_pkl]
    pk_cl_va  = [hc.get(r, cl, "\n") for r, cl in va_pkl]
    pk_nl_tr  = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(tr_pkl)]
    pk_nl_va  = [hc.get(r, cl + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, cl) in enumerate(va_pkl)]
    pk_tc_tr  = [hc.get(r, cl + "\n<tool_call>\n", '{"', "<tool_call>") for r, cl in tr_pkl[:8]]
    pk_tp_tr  = [hc.get(r, cl + "\n" + TOOL_PREFIX, "pick", "skip") for r, cl in tr_pkl[:12]]
    pk_tp_va  = [hc.get(r, cl + "\n" + TOOL_PREFIX, "pick", "skip") for r, cl in va_pkl[:6]]
    pk_unp_t0_tr = [hc.get(r, "", "<tool_call>", "Best", obs_ov=ou) for r, ou, _, _ in n17b_twins["tr"]]
    pk_unp_t0_va = [hc.get(r, "", "<tool_call>", "Best", obs_ov=ou) for r, ou, _, _ in n17b_twins["va"]]
    pk_unp_tp_tr = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=ou) for r, ou, _, _ in n17b_twins["tr"]]
    pk_unp_tp_va = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=ou) for r, ou, _, _ in n17b_twins["va"]]

    # Post-scratchpad `N17` sites (split cleanly: `not hand` vs `has hand`!)
    pk_tg0_tr = [hc.get(r, cl + f'\n<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, (r, cl) in enumerate(tr_pkl) if not (r["pv"].get("hand") or [])]
    pk_tg0_va = [hc.get(r, cl + f'\n<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, (r, cl) in enumerate(va_pkl) if not (r["pv"].get("hand") or [])]
    pk_tgh_tr = [hc.get(r, cl + f'\n<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, (r, cl) in enumerate(tr_pkl) if (r["pv"].get("hand") or [])]
    pk_tgh_va = [hc.get(r, cl + f'\n<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, (r, cl) in enumerate(va_pkl) if (r["pv"].get("hand") or [])]

    bl_t0_tr = [hc.get(r, "", "Best", "<tool_call>") for r in tr_bl[:10]]
    bl_t0_va = [hc.get(r, "", "Best", "<tool_call>") for r in va_bl[:4]]
    bl_tp_tr = [hc.get(r, TOOL_PREFIX, "select", "skip") for r in tr_bl[:10]]
    bl_tp_va = [hc.get(r, TOOL_PREFIX, "select", "skip") for r in va_bl[:4]]
    bl_rr_tr = [hc.get(r, TOOL_PREFIX, RER_TOOL, "select", obs_ov=op) for r, op, _, _ in rr_boss_twins["tr"][:6]]
    bl_rr_va = [hc.get(r, TOOL_PREFIX, RER_TOOL, "select", obs_ov=op) for r, op, _, _ in rr_boss_twins["va"][:3]]

    # Conditional `0-Joker & D>=1` `Type:` FSM + `The House` `>=6 ??` bypass sites!
    tp_l2nl_tr = [hc.get(r, full + ("\n" if i % 3 != 2 else "\n\n"), l3_toks[0], "<tool_call>") for i, (r, _, _, full, _) in enumerate(tr_tp_all)]
    tp_l2nl_va = [hc.get(r, full + ("\n" if i % 3 != 2 else "\n\n"), l3_toks[0], "<tool_call>") for i, (r, _, _, full, _) in enumerate(va_tp_all)]
    tp_jok_l2nl_tr = [hc.get(r, full + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>", l3_toks[0], obs_ov=oj) for i, ((r, _, _, full, _), oj) in enumerate(zip(tr_tp_all, tp_jok_tr))]
    tp_jok_l2nl_va = [hc.get(r, full + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>", l3_toks[0], obs_ov=oj) for i, ((r, _, _, full, _), oj) in enumerate(zip(va_tp_all, tp_jok_va))]
    tp_d0_l2nl_tr  = [hc.get(r, full + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>", l3_toks[0], obs_ov=od) for i, ((r, _, _, full, _), od) in enumerate(zip(tr_tp_all, tp_d0_tr))]
    tp_d0_l2nl_va  = [hc.get(r, full + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>", l3_toks[0], obs_ov=od) for i, ((r, _, _, full, _), od) in enumerate(zip(va_tp_all, tp_d0_va))]
    tp_hc_l2nl_tr  = [hc.get(r, full + "\n", "<tool_call>", l3_toks[0]) for r, _, full in tr_hc_clean[:14]]
    tp_hc_l2nl_va  = [hc.get(r, full + "\n", "<tool_call>", l3_toks[0]) for r, _, full in va_hc_clean[:5]]
    tp_p1_tr   = [hc.get(r, full + "\n" + l3_toks[0], ":") for r, _, _, full, _ in tr_tp_all]
    tp_p1_va   = [hc.get(r, full + "\n" + l3_toks[0], ":") for r, _, _, full, _ in va_tp_all]
    tp_op_tr   = [hc.get(r, full + "\n" + L3_OP, " Pair") for r, _, _, full, _ in tr_tp_all[:16]]
    tp_op_va   = [hc.get(r, full + "\n" + L3_OP, " Pair") for r, _, _, full, _ in va_tp_all[:6]]
    tp_mid_tr  = [hc.get(r, full + "\n" + l3.rstrip("."), "\n") for r, _, _, full, l3 in tr_tp_all[:14]] + [hc.get(r, full + "\nType: Two", "\n") for r, _, _, full, _ in tr_tp_all[:10]]
    tp_mid_va  = [hc.get(r, full + "\n" + l3.rstrip("."), "\n") for r, _, _, full, l3 in va_tp_all[:6]] + [hc.get(r, full + "\nType: Two", "\n") for r, _, _, full, _ in va_tp_all[:4]]
    tp_end_tr  = [hc.get(r, full + "\n" + l3, "\n") for r, _, _, full, l3 in tr_tp_all]
    tp_end_va  = [hc.get(r, full + "\n" + l3, "\n") for r, _, _, full, l3 in va_tp_all]
    tp_l3nl_tr = [hc.get(r, full + "\n" + l3 + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full, l3) in enumerate(tr_tp_all)]
    tp_l3nl_va = [hc.get(r, full + "\n" + l3 + ("\n" if i % 3 != 2 else "\n\n"), "<tool_call>") for i, (r, _, _, full, l3) in enumerate(va_tp_all)]
    tp_tp_tr   = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, _, full, l3 in tr_tp_all[:14]]
    tp_tp_va   = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, _, full, l3 in va_tp_all[:6]]
    tp_dc_tr   = [hc.get(r, spfx + DISC_CARDS_PREFIX + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, spfx) in enumerate(n11b_tr_src) if 14 <= i < 22]
    tp_dc_va   = [hc.get(r, spfx + DISC_CARDS_PREFIX + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, spfx) in enumerate(n11b_va_src) if 5 <= i < 9]
    tp_pl_tr   = [hc.get(r, spfx + PLAY_CARDS_PREFIX + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, spfx) in enumerate(n11a_tr_src) if 16 <= i < 22]
    tp_pl_va   = [hc.get(r, spfx + PLAY_CARDS_PREFIX + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, spfx) in enumerate(n11a_va_src) if 6 <= i < 9]

    # `The House` / `>=6 ??` bypass sites (token-0 skips `Hand:` -> bare `TOOL_PREFIX` `discard`!)
    hs_t0_tr = [hc.get(rp, "", "<tool_call>", l1_toks[0]) for rp, _, _, _ in hs_tr_recs] + [hc.get(r_d0, "", "<tool_call>", l1_toks[0]) for _, r_d0, _, _ in hs_tr_recs[:8]]
    hs_t0_va = [hc.get(rp, "", "<tool_call>", l1_toks[0]) for rp, _, _, _ in hs_va_recs] + [hc.get(r_d0, "", "<tool_call>", l1_toks[0]) for _, r_d0, _, _ in hs_va_recs[:3]]
    hs_tp_tr = [hc.get(rp, TOOL_PREFIX, "discard", "play") for rp, _, _, _ in hs_tr_recs]
    hs_tp_va = [hc.get(rp, TOOL_PREFIX, "discard", "play") for rp, _, _, _ in hs_va_recs]
    hs_dc_tr = [hc.get(r, spfx + DISC_CARDS_PREFIX + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, spfx) in enumerate(n11b_tr_src) if i >= 24]
    hs_dc_va = [hc.get(r, spfx + DISC_CARDS_PREFIX + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, spfx) in enumerate(n11b_va_src) if i >= 9]

    # Disjoint `h_l2nl` for `H6_hand_L2_nl_to_tc` (NEVER overlaps `0-Joker & D>=1 & paired`!)
    h_l2nl_tc_tr = (
        [s for s, (r, _, l2, _) in zip(h_l2nl_tr, tr_h2_fsm) if not _is_0j_paired_d1(r, l2)]
        + tp_d0_l2nl_tr[:8] + tp_hc_l2nl_tr[:8] + tp_l3nl_tr[:14]
    )
    h_l2nl_tc_va = (
        [s for s, (r, _, l2, _) in zip(h_l2nl_va, va_h2) if not _is_0j_paired_d1(r, l2)]
        + tp_d0_l2nl_va[:3] + tp_hc_l2nl_va[:3] + tp_l3nl_va[:6]
    )

    # Bind cold L39 `E_bal` router (ALL 2-line Hand + 0J `Type:` + House bypass + Shop + Pack `Best pick:` vs English!)
    bal_tr_r = (
        h_t0_tr[:16] + h_l1p1_tr[:10] + h_l1op_tr[:8] + h_l1end_tr[:12] + h_l1nl_tr[:16]
        + h_l2p1_tr[:10] + h_l2op_tr[:10] + h_l2end_tr[:12] + h_l2nl_tc_tr[:16]
        + tp_l2nl_tr[:12] + tp_p1_tr[:8] + tp_end_tr[:10] + tp_l3nl_tr[:10] + tp_tp_tr[:10] + tp_dc_tr + tp_pl_tr
        + h_tp_tr + h_pl0_tr[:8] + h_pl_tr[:8] + h_dc_tr[:8] + h_dcm_tr[:8]
        + hs_tp_tr[:10] + hs_dc_tr
        + s_t0_tr[:14] + s_bs_tr[:8] + s_nc_tr[:8] + s_bm_tr + s_cl_tr[:14] + s_nl_tr[:14]
        + s_tp_tr + s_buy_tr + s_bi_tr[:10]
        + pk_t0_tr[:12] + pk_bs_tr[:8] + pk_nc_tr[:8] + pk_op_tr[:8] + pk_cl_tr[:12] + pk_nl_tr[:12]
        + pk_tg0_tr[:10] + pk_unp_tp_tr[:8]
        + bl_tp_tr[:8] + bl_rr_tr
    )
    bal_va_r = (
        h_t0_va + h_l1p1_va + h_l1end_va + h_l1nl_va + h_l2p1_va + h_l2op_va + h_l2end_va + h_l2nl_tc_va
        + tp_l2nl_va + tp_p1_va + tp_end_va + tp_l3nl_va + tp_tp_va + tp_dc_va + tp_pl_va
        + h_tp_va + h_pl0_va + h_pl_va + h_dc_va + h_dcm_va
        + hs_tp_va + hs_dc_va
        + s_t0_va + s_bs_va + s_nc_va + s_bm_va + s_cl_va + s_nl_va + s_tp_va + s_buy_va + s_bi_va
        + pk_t0_va + pk_bs_va + pk_nc_va + pk_cl_va + pk_nl_va + pk_tg0_va + pk_unp_tp_va
        + bl_tp_va + bl_rr_va
    )
    cold39 = find_cold_experts(ns_cache, [39])[39]
    best_e = max(cold39, key=lambda e: min(float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][e].item()) for s in eng_tr))
    pos_h_r = [s["h39"] for s in bal_tr_r]
    pos_sh_r = [max(3.0, float(torch.topk(s["z39"], k=1).values[-1].item() - s["z39"][best_e].item()) + 1.5) for s in bal_tr_r]
    neg_h_r = [s["h39"] for s in eng_tr]
    neg_cap_r = [min(0.0, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][best_e].item()) - 2.5) for s in eng_tr]
    dw_r, rm_r = solve_onesided_margin_vec(pos_h=pos_h_r, pos_targets=pos_sh_r, neg_h=neg_h_r, neg_caps=neg_cap_r, U_eng=U_r39, lam_pos=64.0, lam_neg=160.0, lam_ridge_rel=0.005)
    va_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in bal_va_r]
    ev_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in eng_va]
    mean_ge = sum(g for ok, g in va_hits if ok) / max(1, sum(1 for ok, _ in va_hits if ok))
    print(f"  [E_bal L39 E{best_e}] norm={rm_r['norm']:.4f} val_top8={sum(ok for ok,_ in va_hits)}/{len(va_hits)} (mean_ge={mean_ge:.3f}) eng_val_top8={sum(ok for ok,_ in ev_hits)}/{len(ev_hits)}", flush=True)
    assert sum(ok for ok, _ in ev_hits) == 0, "Router leaked onto held-out English VAL!"

    p_router = OUT_DIR / "router_l39_ebal_c71.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{best_e}": dw_r.float()}, "meta": {"layer": 39, "expert": best_e, "mean_ge": round(mean_ge, 4)}}, p_router)

    def _ge(s: dict) -> float:
        ok, g = _calc_ge(s["z39"], dw_r, s["h39"], best_e)
        return g if ok else 0.0

    # =========================================================================
    # STEP 2: COMPILE C71 SKILL TREE (CHOLESKY 6-RIDGE HYBRID SOLVER!)
    # =========================================================================
    t_s2 = time.perf_counter()
    print("\n=== STEP 2: COMPILE C71 ANTE 8 SKILL TREE (CHOLESKY 6-RIDGE HYBRID!) ===", flush=True)
    bank = L39SwiGLURuleBank(expert_idx=best_e, U_router_eng_39=U_r39, layer_idx=39)

    def _log(rep: dict) -> None:
        gm = rep.get("gate_meta") or {}
        print(
            f"  [SLOT {rep['slot']:2d}] {rep['name']:30s} acc={int(rep['accepted'])} sh={rep['mean_shift']:+5.1f} "
            f"col={rep['col_norm']:5.2f} rg={str(gm.get('ridge','?')):6s} g={gm.get('cal_gain',1.0):4.2f} "
            f"rt={rep.get('va_routed','?'):5s} val_r={str(rep['val_mean_ratio']):5s} (min={str(rep['val_min_ratio']):6s}) "
            f"val_neg={rep['val_max_neg_ratio']:.4f} ({rep['val_max_neg_logits']:.3f}L, wn={rep.get('worst_neg_idx', -1)})",
            flush=True,
        )

    # Compact `ALL_SITES["tr"]` (~48 total -> 100% site coverage, ZERO dropped sites in `bg_list`!)
    ALL_SITES = {
        "tr": {
            "h_t0": [s["h39"] for s in h_t0_tr[:2]], "h_l1p1": [s["h39"] for s in h_l1p1_tr[:1]],
            "h_l1op": [s["h39"] for s in h_l1op_tr[:1]], "h_l1end": [s["h39"] for s in h_l1end_tr[:1]],
            "h_l1nl": [s["h39"] for s in h_l1nl_tr[:1]], "h_l2p1": [s["h39"] for s in h_l2p1_tr[:1]],
            "h_l2op": [s["h39"] for s in h_l2op_tr[:1]], "h_l2end": [s["h39"] for s in h_l2end_tr[:1]],
            "h_l2nl": [s["h39"] for s in h_l2nl_tc_tr[:2]], "h_tc": [s["h39"] for s in h_tc_tr[:1]],
            "h_tp": [s["h39"] for s in h_tp_tr[:2]], "h_pl0": [s["h39"] for s in h_pl0_tr[:1]],
            "h_pl": [s["h39"] for s in h_pl_tr[:1]], "h_dc": [s["h39"] for s in h_dc_tr[:1]],
            "tp_l2nl": [s["h39"] for s in tp_l2nl_tr[:2]], "tp_p1": [s["h39"] for s in tp_p1_tr[:1]],
            "tp_op": [s["h39"] for s in tp_op_tr[:1]], "tp_end": [s["h39"] for s in tp_end_tr[:1]],
            "tp_l3nl": [s["h39"] for s in tp_l3nl_tr[:1]], "tp_tp": [s["h39"] for s in tp_tp_tr[:2]],
            "hs_t0": [s["h39"] for s in hs_t0_tr[:1]], "hs_tp": [s["h39"] for s in hs_tp_tr[:1]],
            "s_t0": [s["h39"] for s in s_t0_tr[:2]], "s_bs": [s["h39"] for s in s_bs_tr[:1]],
            "s_nc": [s["h39"] for s in s_nc_tr[:1]], "s_bm": [s["h39"] for s in s_bm_tr[:2]],
            "s_md": [s["h39"] for s in s_mid_tr[:1]], "s_cl": [s["h39"] for s in s_cl_tr[:1]],
            "s_nl": [s["h39"] for s in s_nl_tr[:1]], "s_tc": [s["h39"] for s in s_tc_tr[:1]],
            "s_tp": [s["h39"] for s in s_tp_tr[:2]], "s_bi": [s["h39"] for s in s_bi_tr[:1]],
            "pk_t0": [s["h39"] for s in pk_t0_tr[:1]], "pk_bs": [s["h39"] for s in pk_bs_tr[:1]],
            "pk_nc": [s["h39"] for s in pk_nc_tr[:1]], "pk_op": [s["h39"] for s in pk_op_tr[:2]],
            "pk_cl": [s["h39"] for s in pk_cl_tr[:1]], "pk_nl": [s["h39"] for s in pk_nl_tr[:1]],
            "pk_tg": [s["h39"] for s in pk_tg0_tr[:1]], "pk_tp": [s["h39"] for s in pk_tp_tr[:1]],
            "bl_t0": [s["h39"] for s in bl_t0_tr[:1]], "bl_tp": [s["h39"] for s in bl_tp_tr[:1]],
            "eng": [s["h39"] for s in eng_tr[:2]],
        },
        "va": {
            "h_t0": [s["h39"] for s in h_t0_va[:1]], "h_l1p1": [s["h39"] for s in h_l1p1_va[:1]],
            "h_l1op": [s["h39"] for s in h_l1op_va[:1]], "h_l1end": [s["h39"] for s in h_l1end_va[:1]],
            "h_l1nl": [s["h39"] for s in h_l1nl_va[:1]], "h_l2p1": [s["h39"] for s in h_l2p1_va[:1]],
            "h_l2op": [s["h39"] for s in h_l2op_va[:1]], "h_l2end": [s["h39"] for s in h_l2end_va[:1]],
            "h_l2nl": [s["h39"] for s in h_l2nl_tc_va[:1]], "h_tp": [s["h39"] for s in h_tp_va[:1]],
            "h_pl0": [s["h39"] for s in h_pl0_va[:1]], "h_pl": [s["h39"] for s in h_pl_va[:1]],
            "h_dc": [s["h39"] for s in h_dc_va[:1]],
            "tp_l2nl": [s["h39"] for s in tp_l2nl_va[:1]], "tp_p1": [s["h39"] for s in tp_p1_va[:1]],
            "tp_op": [s["h39"] for s in tp_op_va[:1]], "tp_end": [s["h39"] for s in tp_end_va[:1]],
            "tp_l3nl": [s["h39"] for s in tp_l3nl_va[:1]], "tp_tp": [s["h39"] for s in tp_tp_va[:1]],
            "hs_t0": [s["h39"] for s in hs_t0_va[:1]], "hs_tp": [s["h39"] for s in hs_tp_va[:1]],
            "s_t0": [s["h39"] for s in s_t0_va[:1]], "s_bs": [s["h39"] for s in s_bs_va[:1]],
            "s_nc": [s["h39"] for s in s_nc_va[:1]], "s_bm": [s["h39"] for s in s_bm_va[:1]],
            "s_md": [s["h39"] for s in s_mid_va[:1]], "s_cl": [s["h39"] for s in s_cl_va[:1]],
            "s_nl": [s["h39"] for s in s_nl_va[:1]], "s_tp": [s["h39"] for s in s_tp_va[:1]],
            "s_bi": [s["h39"] for s in s_bi_va[:1]], "pk_t0": [s["h39"] for s in pk_t0_va[:1]],
            "pk_bs": [s["h39"] for s in pk_bs_va[:1]], "pk_nc": [s["h39"] for s in pk_nc_va[:1]],
            "pk_op": [s["h39"] for s in pk_op_va[:1]], "pk_cl": [s["h39"] for s in pk_cl_va[:1]],
            "pk_nl": [s["h39"] for s in pk_nl_va[:1]], "pk_tg": [s["h39"] for s in pk_tg0_va[:1]],
            "pk_tp": [s["h39"] for s in pk_tp_va[:1]], "bl_t0": [s["h39"] for s in bl_t0_va[:1]],
            "bl_tp": [s["h39"] for s in bl_tp_va[:1]], "eng": [s["h39"] for s in eng_va[:2]],
        },
    }

    def _other(split: str, exclude: set[str]) -> list:
        out = []
        for k, v in ALL_SITES[split].items():
            if k not in exclude:
                out.extend(v)
        return out

    CARD_PROT = list(dict.fromkeys(_ft(t) for t in ["0","1","2","3","4","5","6","7","8","9","A","K","Q","J","S","H","C","D",",",".","-","(",")","[","]"]))
    PAIR_PROT = list(dict.fromkeys(_ft(t) for t in [" A"," K"," Q"," J"," 10"," 9"," 8"," 7"," 6"," 5"," 4"," 3"," 2"," Pair"," Two"," Three"," Four"," Full"," Aces"," Kings"," Queens"," Jacks"]))
    HAND_PROT = list(dict.fromkeys(_ft(t) for t in ["Hand","Best","Pairs",":","None","Pair","Two","Three","Four","Full","Straight","High","Card","(","[","0","1","2","3","4","5","6","7"]))
    S_SH_PROT = list(dict.fromkeys(_ft(t) for t in ["Best"," move",":"," Buy"," Open"," Sell"," Next"," Use"," Swap"," Redeem"," Reroll"," Joker"," Pack"," Mult","$","(","[","0","1","2","3","4","5"]))
    PK_PROT = list(dict.fromkeys(_ft(t) for t in ["Best"," pick",":"," Pick"," Skip"," Joker"," Planet"," Card"," Tarot","(","[","0","1","2","3","4"]))
    T0_PROT = list(dict.fromkeys(_ft(t) for t in ["{", "```", "I", "We", "The", "To", "Let"]))
    _HAS_NL2 = len(uh.tok.encode("\n\n", add_special_tokens=False)) == 1
    NL_H_PROT = list(dict.fromkeys([t for t in (CARD_PROT + HAND_PROT) if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    SH_NL_PROT = list(dict.fromkeys([t for t in S_SH_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    PK_NL_PROT = list(dict.fromkeys([t for t in PK_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    PROT_DISC = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, "<|im_end|>"]))
    PROT_BM = list(dict.fromkeys(_ft(t) for t in [" Buy", " Open", " Sell", " Next", " Use", " Swap", " Redeem", " Reroll", "<tool_call>"]))
    PROT_RET = list(dict.fromkeys(_ft(t) for t in ["skip", "sell", "use", "swap", "buy", "open", "next", "play", "discard", "<|im_end|>"]))

    # --- 1. ROCK-SOLID 2-LINE COMBAT FSM (`H0..H6` + `H4d` + CONDITIONAL 0-JOKER `Type:`!) ---
    _log(bank.add_rule(
        name="H0_hand_tok0_L1",
        pos_h=[s["h39"] for s in h_t0_tr], pos_g=[_ge(s) for s in h_t0_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l1_toks[0], [t for t in (T0_PROT + ["Best"]) if t != l1_toks[0]])[0] for s in h_t0_tr],
        pos_shifts=[max(18.0, -s["margin"] + 9.0) for s in h_t0_tr],
        neg_groups={"allfd_t0": [s["h39"] for s in hs_t0_tr], "shop_t0": [s["h39"] for s in s_t0_tr], "bl_t0": [s["h39"] for s in bl_t0_tr], "pk_t0": [s["h39"] for s in pk_t0_tr[:14]]},
        ws_neg_h=[s["h39"] for s in (h_l1nl_tr[:6] + h_l2nl_tc_tr[:6])], bg_neg_h=_other("tr", {"h_t0"}),
        val_pos_h=[s["h39"] for s in h_t0_va], val_pos_g=[_ge(s) for s in h_t0_va],
        val_neg_h=[s["h39"] for s in (hs_t0_va + s_t0_va + bl_t0_va + pk_t0_va[:4] + h_l1nl_va[:3] + h_l2nl_tc_va[:3])] + _other("va", {"h_t0"}),
    ))
    _log(bank.add_rule(
        name="H1_hand_L1_colon",
        pos_h=[s["h39"] for s in h_l1p1_tr], pos_g=[_ge(s) for s in h_l1p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l1p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l1p1_tr],
        neg_groups={"l1op": [s["h39"] for s in h_l1op_tr], "other_p1": [s["h39"] for s in (h_l2p1_tr[:8] + s_bs_tr[:8])]},
        ws_neg_h=[s["h39"] for s in h_l1mid_tr[:6]], bg_neg_h=_other("tr", {"h_l1p1"}),
        val_pos_h=[s["h39"] for s in h_l1p1_va], val_pos_g=[_ge(s) for s in h_l1p1_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l2p1_va[:3] + s_bs_va[:3])] + _other("va", {"h_l1p1"}),
    ))
    _log(bank.add_rule(
        name="H1b_hand_L1_op_ban_nl",
        pos_h=[s["h39"] for s in h_l1op_tr], pos_g=[_ge(s) for s in h_l1op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l1op_tr],
        pos_shifts=[8.0] * len(h_l1op_tr),
        neg_groups={"l1end": [s["h39"] for s in h_l1end_tr[:16]], "l2end": [s["h39"] for s in h_l2end_tr[:16]]},
        ws_neg_h=[s["h39"] for s in (h_l1p1_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l1op"}),
        val_pos_h=[s["h39"] for s in h_l1op_va], val_pos_g=[_ge(s) for s in h_l1op_va],
        val_neg_h=[s["h39"] for s in (h_l1end_va + h_l2end_va[:5] + s_cl_va[:3])] + _other("va", {"h_l1op"}),
    ))
    _log(bank.add_rule(
        name="H2_hand_L1_end_to_nl",
        pos_h=[s["h39"] for s in h_l1end_tr], pos_g=[_ge(s) for s in h_l1end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in h_l1end_tr],
        pos_shifts=[max(8.0, -s["margin"] + 5.5) for s in h_l1end_tr],
        neg_groups={"l1mid": [s["h39"] for s in h_l1mid_tr], "l1op": [s["h39"] for s in h_l1op_tr], "l2mid": [s["h39"] for s in h_l2mid_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (h_l1nl_tr[:6] + h_l2op_tr[:6])], bg_neg_h=_other("tr", {"h_l1end"}),
        val_pos_h=[s["h39"] for s in h_l1end_va], val_pos_g=[_ge(s) for s in h_l1end_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l1mid_va + h_l1nl_va[:3] + h_l2op_va[:3] + h_l2mid_va[:3])] + _other("va", {"h_l1end"}),
    ))
    _log(bank.add_rule(
        name="H3_hand_L1_nl_to_Pairs",
        pos_h=[s["h39"] for s in h_l1nl_tr], pos_g=[_ge(s) for s in h_l1nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l2_toks[0], [t for t in HAND_PROT if t != l2_toks[0]])[0] for s in h_l1nl_tr],
        pos_shifts=[max(15.0, -s["margin"] + 9.0) for s in h_l1nl_tr],
        neg_groups={"l2nl": [s["h39"] for s in h_l2nl_tr], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr)]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l1op_tr[:6] + h_l1end_tr[:6] + h_l2op_tr[:6] + h_tc_tr)],
        bg_neg_h=_other("tr", {"h_l1nl"}),
        val_pos_h=[s["h39"] for s in h_l1nl_va], val_pos_g=[_ge(s) for s in h_l1nl_va],
        val_neg_h=[s["h39"] for s in (h_l2nl_va + h_l1opnl_va + h_l2opnl_va + h_t0_va[:3] + h_l1end_va[:3])] + _other("va", {"h_l1nl"}),
    ))
    _log(bank.add_rule(
        name="H4a_hand_L2_colon",
        pos_h=[s["h39"] for s in h_l2p1_tr], pos_g=[_ge(s) for s in h_l2p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l2p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l2p1_tr],
        neg_groups={"s_bs": [s["h39"] for s in s_bs_tr[:10]], "l1p1": [s["h39"] for s in h_l1p1_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (h_l2op_tr[:6] + h_l1nl_tr[:6] + h_l2nl_tr[:6])], bg_neg_h=_other("tr", {"h_l2p1"}),
        val_pos_h=[s["h39"] for s in h_l2p1_va], val_pos_g=[_ge(s) for s in h_l2p1_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + h_l1p1_va + h_l2op_va[:3])] + _other("va", {"h_l2p1"}),
    ))
    _log(bank.add_rule(
        name="H4c_hand_L2_op_ban_nl",
        pos_h=[s["h39"] for s in h_l2op_tr], pos_g=[_ge(s) for s in h_l2op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l2op_tr],
        pos_shifts=[8.0] * len(h_l2op_tr),
        neg_groups={"l2end": [s["h39"] for s in h_l2end_tr[:16]], "l1end": [s["h39"] for s in h_l1end_tr[:14]]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l2op"}),
        val_pos_h=[s["h39"] for s in h_l2op_va], val_pos_g=[_ge(s) for s in h_l2op_va],
        val_neg_h=[s["h39"] for s in (h_l2end_va + h_l1end_va + s_cl_va[:3])] + _other("va", {"h_l2op"}),
    ))
    h4d_trp = [hc.get(r, l1 + "\n" + L2_OP, " None", obs_ov=ov) for r, l1, ov in h4d_hc_tr_div]
    h4d_vap = [hc.get(r, l1 + "\n" + L2_OP, " None", obs_ov=ov) for r, l1, ov in h4d_hc_va_div]
    h4d_prt = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in tr_pr_cl[:20]]
    h4d_prv = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in va_pr_cl[:6]]
    h4d_stt = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in tr_st_cl[:20]]
    h4d_stv = [hc.get(r, l1 + "\n" + L2_OP, " None") for r, l1, _ in va_st_cl[:6]]
    _log(bank.add_rule(
        name="H4d_HC_Pairs_to_None",
        pos_h=[s["h39"] for s in h4d_trp], pos_g=[_ge(s) for s in h4d_trp],
        pos_v=[uh.v_orth_pure_pos(s["rms"], _ft(" None"), [t for t in PAIR_PROT if t != _ft(" None")])[0] for s in h4d_trp],
        pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in h4d_trp],
        neg_groups={"pair": [s["h39"] for s in h4d_prt], "strong": [s["h39"] for s in h4d_stt]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + h_l2end_tr[:6])], bg_neg_h=_other("tr", {"h_l2op"}),
        val_pos_h=[s["h39"] for s in h4d_vap], val_pos_g=[_ge(s) for s in h4d_vap],
        val_neg_h=[s["h39"] for s in (h4d_prv + h4d_stv)] + _other("va", {"h_l2op"}),
    ))
    _log(bank.add_rule(
        name="H5_hand_L2_end_to_nl",
        pos_h=[s["h39"] for s in h_l2end_tr], pos_g=[_ge(s) for s in h_l2end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in h_l2end_tr],
        pos_shifts=[max(11.0, -s["margin"] + 7.5) for s in h_l2end_tr],
        neg_groups={"l2mid": [s["h39"] for s in h_l2mid_tr], "l2op": [s["h39"] for s in h_l2op_tr], "l1mid": [s["h39"] for s in h_l1mid_tr[:12]]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + h_l2nl_tc_tr[:6])], bg_neg_h=_other("tr", {"h_l2end", "tp_end"}),
        val_pos_h=[s["h39"] for s in h_l2end_va], val_pos_g=[_ge(s) for s in h_l2end_va],
        val_neg_h=[s["h39"] for s in (h_l2op_va + h_l2mid_va + h_l1mid_va)] + _other("va", {"h_l2end", "tp_end"}),
    ))
    # Conditional `0-Joker & D>=1 & paired` `Type:` FSM (`H6_0jok_L2nl_to_Type`, `H6b_Type_colon`, `H6c_Type_end_to_nl`)!
    _log(bank.add_rule(
        name="H6_0jok_L2nl_to_Type",
        pos_h=[s["h39"] for s in tp_l2nl_tr], pos_g=[_ge(s) for s in tp_l2nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l3_toks[0], [t for t in (HAND_PROT + ["\n"]) if t != l3_toks[0]])[0] for s in tp_l2nl_tr],
        pos_shifts=[max(18.0, -s["margin"] + 10.0) for s in tp_l2nl_tr],
        neg_groups={
            "has_jokers": [s["h39"] for s in tp_jok_l2nl_tr],
            "d0": [s["h39"] for s in tp_d0_l2nl_tr],
            "hc_pairs_none": [s["h39"] for s in tp_hc_l2nl_tr],
            "l1nl": [s["h39"] for s in h_l1nl_tr[:14]],
            "tp_l3nl": [s["h39"] for s in tp_l3nl_tr],
        },
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l2end_tr[:6] + tp_op_tr[:6])],
        bg_neg_h=_other("tr", {"tp_l2nl"}),
        val_pos_h=[s["h39"] for s in tp_l2nl_va], val_pos_g=[_ge(s) for s in tp_l2nl_va],
        val_neg_h=[s["h39"] for s in (tp_jok_l2nl_va + tp_d0_l2nl_va + tp_hc_l2nl_va + h_l1nl_va[:4] + tp_l3nl_va)] + _other("va", {"tp_l2nl"}),
    ))
    _log(bank.add_rule(
        name="H6b_Type_colon",
        pos_h=[s["h39"] for s in tp_p1_tr], pos_g=[_ge(s) for s in tp_p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in tp_p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in tp_p1_tr],
        neg_groups={"l1p1": [s["h39"] for s in h_l1p1_tr[:10]], "l2p1": [s["h39"] for s in h_l2p1_tr[:10]], "tp_op": [s["h39"] for s in tp_op_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (tp_l2nl_tr[:6] + tp_end_tr[:6])], bg_neg_h=_other("tr", {"tp_p1"}),
        val_pos_h=[s["h39"] for s in tp_p1_va], val_pos_g=[_ge(s) for s in tp_p1_va],
        val_neg_h=[s["h39"] for s in (h_l1p1_va[:4] + h_l2p1_va[:4] + tp_op_va)] + _other("va", {"tp_p1"}),
    ))
    _log(bank.add_rule(
        name="H6c_Type_end_to_nl",
        pos_h=[s["h39"] for s in tp_end_tr], pos_g=[_ge(s) for s in tp_end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in tp_end_tr],
        pos_shifts=[max(10.0, -s["margin"] + 6.5) for s in tp_end_tr],
        neg_groups={"tp_op": [s["h39"] for s in tp_op_tr], "tp_mid": [s["h39"] for s in tp_mid_tr], "l2mid": [s["h39"] for s in h_l2mid_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (tp_l3nl_tr[:6] + tp_p1_tr[:6])], bg_neg_h=_other("tr", {"tp_end", "h_l2end"}),
        val_pos_h=[s["h39"] for s in tp_end_va], val_pos_g=[_ge(s) for s in tp_end_va],
        val_neg_h=[s["h39"] for s in (tp_op_va + tp_mid_va + h_l2mid_va[:4])] + _other("va", {"tp_end", "h_l2end"}),
    ))
    _log(bank.add_rule(
        name="H6_hand_L2_nl_to_tc",
        pos_h=[s["h39"] for s in h_l2nl_tc_tr], pos_g=[_ge(s) for s in h_l2nl_tc_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", [t for t in (HAND_PROT + [l3_toks[0]]) if t != "<tool_call>"])[0] for s in h_l2nl_tc_tr],
        pos_shifts=[max(24.0, -s["margin"] + 14.0) for s in h_l2nl_tc_tr],
        neg_groups={"zero_jok_pair_d1": [s["h39"] for s in tp_l2nl_tr], "l1nl": [s["h39"] for s in h_l1nl_tr], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr)], "tc": [s["h39"] for s in h_tc_tr]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l2op_tr[:6] + h_l2mid_tr[:6])],
        bg_neg_h=_other("tr", {"h_l2nl", "tp_l3nl", "s_nl", "pk_nl"}),
        val_pos_h=[s["h39"] for s in h_l2nl_tc_va], val_pos_g=[_ge(s) for s in h_l2nl_tc_va],
        val_neg_h=[s["h39"] for s in (tp_l2nl_va + h_l1nl_va + h_l1opnl_va + h_l2opnl_va + h_l2mid_va[:4])] + _other("va", {"h_l2nl", "tp_l3nl", "s_nl", "pk_nl"}),
    ))

    # --- 2. ROCK-SOLID 1-LINE SHOP FSM (`S0..S4`, SPLIT `S3a`/`S3b`, `S1` CROSS-NEGATED vs PACK `P1`!) ---
    _log(bank.add_rule(
        name="S0_shop_tok0_Best",
        pos_h=[s["h39"] for s in s_t0_tr], pos_g=[_ge(s) for s in s_t0_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "Best", [t for t in (T0_PROT + [l1_toks[0]]) if t != "Best"])[0] for s in s_t0_tr],
        pos_shifts=[max(18.0, -s["margin"] + 9.0) for s in s_t0_tr],
        neg_groups={"h_t0": [s["h39"] for s in h_t0_tr[:18]], "bl_t0": [s["h39"] for s in bl_t0_tr], "pk_t0": [s["h39"] for s in pk_t0_tr[:14]]},
        ws_neg_h=[s["h39"] for s in s_nl_tr[:6]], bg_neg_h=_other("tr", {"s_t0", "pk_t0"}),
        val_pos_h=[s["h39"] for s in s_t0_va], val_pos_g=[_ge(s) for s in s_t0_va],
        val_neg_h=[s["h39"] for s in (h_t0_va + bl_t0_va)] + _other("va", {"s_t0", "pk_t0"}),
    ))
    _log(bank.add_rule(
        name="S1_shop_Best_to_move",
        pos_h=[s["h39"] for s in s_bs_tr], pos_g=[_ge(s) for s in s_bs_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], " move", [t for t in (S_SH_PROT + [" pick"]) if t != " move"])[0] for s in s_bs_tr],
        pos_shifts=[max(8.5, -s["margin"] + 5.5) for s in s_bs_tr],
        neg_groups={"pk_bs": [s["h39"] for s in pk_bs_tr], "h_p1": [s["h39"] for s in (h_l2p1_tr[:8] + h_l1p1_tr[:8])], "s_nc": [s["h39"] for s in s_nc_tr[:10]]},
        bg_neg_h=_other("tr", {"s_bs"}),
        val_pos_h=[s["h39"] for s in s_bs_va], val_pos_g=[_ge(s) for s in s_bs_va],
        val_neg_h=[s["h39"] for s in (pk_bs_va + h_l2p1_va[:6] + s_nc_va)] + _other("va", {"s_bs"}),
    ))
    _log(bank.add_rule(
        name="S2_shop_move_to_colon",
        pos_h=[s["h39"] for s in s_nc_tr], pos_g=[_ge(s) for s in s_nc_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in S_SH_PROT if t != ":"])[0] for s in s_nc_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in s_nc_tr],
        neg_groups={"s_bs": [s["h39"] for s in s_bs_tr[:10]], "s_bm": [s["h39"] for s in s_bm_tr[:10]], "pk_nc": [s["h39"] for s in pk_nc_tr[:10]]},
        bg_neg_h=_other("tr", {"s_nc"}),
        val_pos_h=[s["h39"] for s in s_nc_va], val_pos_g=[_ge(s) for s in s_nc_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + s_bm_va + pk_nc_va[:4])] + _other("va", {"s_nc"}),
    ))
    _log(bank.add_rule(
        name="S3a_shop_dot_to_nl",
        pos_h=[s["h39"] for s in s_cl_dot_tr], pos_g=[_ge(s) for s in s_cl_dot_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0] for s in s_cl_dot_tr],
        pos_shifts=[max(9.5, -s["margin"] + 6.5) for s in s_cl_dot_tr],
        neg_groups={"s_mid": [s["h39"] for s in s_mid_tr], "s_bm": [s["h39"] for s in s_bm_tr]},
        bg_neg_h=_other("tr", {"s_cl", "pk_cl"}),
        val_pos_h=[s["h39"] for s in s_cl_dot_va], val_pos_g=[_ge(s) for s in s_cl_dot_va],
        val_neg_h=[s["h39"] for s in (s_bm_va + s_mid_va)] + _other("va", {"s_cl", "pk_cl"}),
    ))
    if len(s_cl_cost_tr) >= 8 and len(s_cl_cost_va) >= 3:
        _log(bank.add_rule(
            name="S3b_shop_cost_to_nl",
            pos_h=[s["h39"] for s in s_cl_cost_tr], pos_g=[_ge(s) for s in s_cl_cost_tr],
            pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0] for s in s_cl_cost_tr],
            pos_shifts=[max(9.5, -s["margin"] + 6.5) for s in s_cl_cost_tr],
            neg_groups={"s_mid": [s["h39"] for s in s_mid_tr], "s_bm": [s["h39"] for s in s_bm_tr]},
            bg_neg_h=_other("tr", {"s_cl", "pk_cl"}),
            val_pos_h=[s["h39"] for s in s_cl_cost_va], val_pos_g=[_ge(s) for s in s_cl_cost_va],
            val_neg_h=[s["h39"] for s in (s_bm_va + s_mid_va)] + _other("va", {"s_cl", "pk_cl"}),
        ))
    _log(bank.add_rule(
        name="S4_shop_nl_to_tc",
        pos_h=[s["h39"] for s in s_nl_tr], pos_g=[_ge(s) for s in s_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", S_SH_PROT)[0] for s in s_nl_tr],
        pos_shifts=[max(18.0, -s["margin"] + 11.0) for s in s_nl_tr],
        neg_groups={"s_t0": [s["h39"] for s in s_t0_tr[:10]], "s_mid": [s["h39"] for s in s_mid_tr[:12]], "s_tc": [s["h39"] for s in s_tc_tr]},
        ws_neg_h=[s["h39"] for s in s_bm_tr[:8]], bg_neg_h=_other("tr", {"s_nl", "pk_nl", "h_l2nl"}),
        val_pos_h=[s["h39"] for s in s_nl_va], val_pos_g=[_ge(s) for s in s_nl_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + s_bm_va + s_mid_va)] + _other("va", {"s_nl", "pk_nl", "h_l2nl"}),
    ))

    # --- 3. NEW 1-LINE PACK FSM (`P0..P4`, `Best pick:` GATED ON `pick_pack[` PRESENT! Subagent #28!) ---
    _log(bank.add_rule(
        name="P0_pack_tok0_Best",
        pos_h=[s["h39"] for s in pk_t0_tr], pos_g=[_ge(s) for s in pk_t0_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "Best", [t for t in (T0_PROT + [l1_toks[0]]) if t != "Best"])[0] for s in pk_t0_tr],
        pos_shifts=[max(18.0, -s["margin"] + 9.0) for s in pk_t0_tr],
        neg_groups={"unpickable_t0": [s["h39"] for s in pk_unp_t0_tr], "h_t0": [s["h39"] for s in h_t0_tr[:14]], "bl_t0": [s["h39"] for s in bl_t0_tr]},
        ws_neg_h=[s["h39"] for s in (pk_nl_tr[:6] + pk_cl_tr[:6])], bg_neg_h=_other("tr", {"pk_t0", "s_t0"}),
        val_pos_h=[s["h39"] for s in pk_t0_va], val_pos_g=[_ge(s) for s in pk_t0_va],
        val_neg_h=[s["h39"] for s in (pk_unp_t0_va + h_t0_va + bl_t0_va)] + _other("va", {"pk_t0", "s_t0"}),
    ))
    _log(bank.add_rule(
        name="P1_pack_Best_to_pick",
        pos_h=[s["h39"] for s in pk_bs_tr], pos_g=[_ge(s) for s in pk_bs_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], " pick", [t for t in (PK_PROT + [" move"]) if t != " pick"])[0] for s in pk_bs_tr],
        pos_shifts=[max(8.5, -s["margin"] + 5.5) for s in pk_bs_tr],
        neg_groups={"s_bs": [s["h39"] for s in s_bs_tr], "h_p1": [s["h39"] for s in (h_l1p1_tr[:8] + h_l2p1_tr[:8])], "pk_nc": [s["h39"] for s in pk_nc_tr[:10]]},
        bg_neg_h=_other("tr", {"pk_bs"}),
        val_pos_h=[s["h39"] for s in pk_bs_va], val_pos_g=[_ge(s) for s in pk_bs_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + h_l2p1_va[:4] + pk_nc_va[:4])] + _other("va", {"pk_bs"}),
    ))
    _log(bank.add_rule(
        name="P2_pack_pick_to_colon",
        pos_h=[s["h39"] for s in pk_nc_tr], pos_g=[_ge(s) for s in pk_nc_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in PK_PROT if t != ":"])[0] for s in pk_nc_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in pk_nc_tr],
        neg_groups={"pk_bs": [s["h39"] for s in pk_bs_tr[:10]], "pk_op": [s["h39"] for s in pk_op_tr[:10]], "s_nc": [s["h39"] for s in s_nc_tr[:10]]},
        bg_neg_h=_other("tr", {"pk_nc"}),
        val_pos_h=[s["h39"] for s in pk_nc_va], val_pos_g=[_ge(s) for s in pk_nc_va],
        val_neg_h=[s["h39"] for s in (pk_bs_va[:4] + pk_op_va + s_nc_va[:4])] + _other("va", {"pk_nc"}),
    ))
    _log(bank.add_rule(
        name="P3_pack_clause_to_nl",
        pos_h=[s["h39"] for s in pk_cl_tr], pos_g=[_ge(s) for s in pk_cl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", PK_NL_PROT)[0] for s in pk_cl_tr],
        pos_shifts=[max(9.5, -s["margin"] + 6.5) for s in pk_cl_tr],
        neg_groups={"pk_mid": [s["h39"] for s in pk_mid_tr], "pk_op": [s["h39"] for s in pk_op_tr]},
        bg_neg_h=_other("tr", {"pk_cl", "s_cl"}),
        val_pos_h=[s["h39"] for s in pk_cl_va], val_pos_g=[_ge(s) for s in pk_cl_va],
        val_neg_h=[s["h39"] for s in (pk_op_va + pk_mid_va)] + _other("va", {"pk_cl", "s_cl"}),
    ))
    _log(bank.add_rule(
        name="P4_pack_nl_to_tc",
        pos_h=[s["h39"] for s in pk_nl_tr], pos_g=[_ge(s) for s in pk_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", PK_PROT)[0] for s in pk_nl_tr],
        pos_shifts=[max(18.0, -s["margin"] + 11.0) for s in pk_nl_tr],
        neg_groups={"pk_t0": [s["h39"] for s in pk_t0_tr[:10]], "pk_mid": [s["h39"] for s in pk_mid_tr[:12]], "pk_tc": [s["h39"] for s in pk_tc_tr]},
        ws_neg_h=[s["h39"] for s in pk_op_tr[:8]], bg_neg_h=_other("tr", {"pk_nl", "s_nl", "h_l2nl"}),
        val_pos_h=[s["h39"] for s in pk_nl_va], val_pos_g=[_ge(s) for s in pk_nl_va],
        val_neg_h=[s["h39"] for s in (pk_t0_va[:4] + pk_op_va + pk_mid_va)] + _other("va", {"pk_nl", "s_nl", "h_l2nl"}),
    ))

    # --- 4. COMBAT ENGINE (`N8` 0.000L + `N11a/N11b` +24L ZERO-ERROR CLOSERS!) ---
    n8_trp = [hc.get(r, full + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full in tr_hc_clean[:20]]
    n8_vap = [hc.get(r, full + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full in va_hc_clean[:6]]
    n8_d0t = [hc.get(r, full + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, _, full), ov in zip(tr_hc_clean[:20], n8_d0_tr)]
    n8_d0v = [hc.get(r, full + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, _, full), ov in zip(va_hc_clean[:6], n8_d0_va)]
    n8_stt = [hc.get(r, full + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full in tr_st_cl[:20]]
    n8_stv = [hc.get(r, full + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full in va_st_cl[:6]]
    n8_prt = [hc.get(r, full + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full in tr_pr_cl[:20]]
    n8_prv = [hc.get(r, full + "\n" + TOOL_PREFIX, "discard", "play") for r, _, full in va_pr_cl[:6]]
    n8_wst = [hc.get(r, "", "discard", "play") for r, _, _ in tr_hc_clean[:8]] + [hc.get(r, full, "discard", "play") for r, _, full in tr_hc_clean[:8]]
    _log(bank.add_rule(
        name="N8_HC_PairsNone_Dge1_disc",
        pos_h=[s["h39"] for s in n8_trp], pos_g=[_ge(s) for s in n8_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in n8_trp],
        pos_shifts=[max(7.0, -s["margin"] + 4.0) for s in n8_trp],
        neg_groups={"d0": [s["h39"] for s in n8_d0t], "strong": [s["h39"] for s in n8_stt], "pair": [s["h39"] for s in n8_prt]},
        ws_neg_h=[s["h39"] for s in n8_wst], bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in n8_vap], val_pos_g=[_ge(s) for s in n8_vap],
        val_neg_h=[s["h39"] for s in (n8_d0v + n8_stv + n8_prv)] + _other("va", {"h_tp"}),
    ))

    # NEW `N8b_0jok_TypePair_disc` (`0-Joker & D>=1 & Type: Pair.` -> `discard` 5 non-pair cards! `086` Probe 1A+1B!)
    n8b_trp = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, _, full, l3 in tr_tp_pr]
    n8b_vap = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, _, full, l3 in va_tp_pr]
    n8b_stt = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, _, full, l3 in tr_tp_st]
    n8b_stv = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play") for r, _, _, full, l3 in va_tp_st]
    n8b_d0t = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=od) for (r, _, _, full, l3), od in zip(tr_tp_pr, n8b_pr_d0_tr)]
    n8b_d0v = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=od) for (r, _, _, full, l3), od in zip(va_tp_pr, n8b_pr_d0_va)]
    n8b_jkt = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=oj) for (r, _, _, full, l3), oj in zip(tr_tp_pr, n8b_pr_jok_tr)]
    n8b_jkv = [hc.get(r, full + "\n" + l3 + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=oj) for (r, _, _, full, l3), oj in zip(va_tp_pr, n8b_pr_jok_va)]
    n8b_wst = [hc.get(r, full + "\n" + l3, "discard", "play") for r, _, _, full, l3 in tr_tp_pr[:8]]
    _log(bank.add_rule(
        name="N8b_0jok_TypePair_disc",
        pos_h=[s["h39"] for s in n8b_trp], pos_g=[_ge(s) for s in n8b_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in n8b_trp],
        pos_shifts=[max(8.5, -s["margin"] + 5.0) for s in n8b_trp],
        neg_groups={"type_strong": [s["h39"] for s in n8b_stt], "d0_pair": [s["h39"] for s in n8b_d0t], "has_jok_pair": [s["h39"] for s in n8b_jkt], "pair_2line": [s["h39"] for s in n8_prt[:12]]},
        ws_neg_h=[s["h39"] for s in n8b_wst], bg_neg_h=_other("tr", {"tp_tp", "h_tp"}),
        val_pos_h=[s["h39"] for s in n8b_vap], val_pos_g=[_ge(s) for s in n8b_vap],
        val_neg_h=[s["h39"] for s in (n8b_stv + n8b_d0v + n8b_jkv + n8_prv)] + _other("va", {"tp_tp", "h_tp"}),
    ))

    for rname, base_p, tl, site_k, tr_p, va_p in (
        ("N11a_k5_play_close", PLAY_CARDS_PREFIX, "play_hand", "h_pl", n11a_tr_src, n11a_va_src),
        ("N11b_k5_disc_close", DISC_CARDS_PREFIX, "discard", "h_dc", n11b_tr_src, n11b_va_src),
    ):
        kp_tr, k4_tr, k2_tr, k_pids = [], [], [], []
        for i, (r, spfx) in enumerate(tr_p):
            for rep_k in (0, 1):
                s5, s4, s2 = K5_BALANCED[(i * 2 + rep_k) % len(K5_BALANCED)]
                kp_tr.append(hc.get(r, spfx + base_p + s5, "]", ","))
                k4_tr.append(hc.get(r, spfx + base_p + s4, "]", ","))
                k2_tr.append(hc.get(r, spfx + base_p + s2, "]", ","))
                k_pids.append(i)
        kp_va = [hc.get(r, spfx + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][0], "]", ",") for i, (r, spfx) in enumerate(va_p)]
        k4_va = [hc.get(r, spfx + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1], "]", ",") for i, (r, spfx) in enumerate(va_p)]
        k2_va = [hc.get(r, spfx + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][2], "]", ",") for i, (r, spfx) in enumerate(va_p)]
        kw_tr = [hc.get(r, spfx + base_p, "]", ",") for r, spfx in tr_p[:8]] + [hc.get(r, spfx + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1] + ", ", "]", ",") for i, (r, spfx) in enumerate(tr_p[:8])] + [hc.get(r, spfx + f'<tool_call>\n{{"name": "{tl}"', "]", ",") for r, spfx in tr_p[:8]]
        kw_va = [hc.get(r, spfx + base_p, "]", ",") for r, spfx in va_p[:3]] + [hc.get(r, spfx + base_p + K5_BALANCED[(i * 2) % len(K5_BALANCED)][1] + ", ", "]", ",") for i, (r, spfx) in enumerate(va_p[:3])]
        _log(bank.add_rule(
            name=rname,
            pos_h=[s["h39"] for s in kp_tr], pos_g=[_ge(s) for s in kp_tr],
            pos_v=[uh.v_orth_pair(s["rms"], "]", ",", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in kp_tr],
            pos_shifts=[max(24.0, -s["margin"] + 16.0) for s in kp_tr],
            neg_groups={"k4_both_matched": [s["h39"] for s in k4_tr], "k2_both_matched": [s["h39"] for s in k2_tr]},
            pos_pair_ids=k_pids, neg_group_pair_ids={"k4_both_matched": k_pids, "k2_both_matched": k_pids},
            ws_neg_h=[s["h39"] for s in kw_tr], bg_neg_h=_other("tr", {site_k, "h_pl0"}),
            val_pos_h=[s["h39"] for s in kp_va], val_pos_g=[_ge(s) for s in kp_va],
            val_neg_h=[s["h39"] for s in (k4_va + k2_va + kw_va)] + _other("va", {site_k, "h_pl0"}),
        ))

    # --- 5. SHOP & PACK ENGINE (`N_cons_2of2_buy_and_use`, `N12a/N12`, `N15a`, `N14`, `N17/N17b`, `N16`, `Planet`, `Celestial`, `Hermit/Temp`, `Voucher`, `N22`!) ---
    bau_trp = [hc.get(r, clp + "\n" + BUY_PFX, buy_and_tok, buy_card_tok, obs_ov=ob) for r, clp, _, ob, _, _, _ in n_bau_twins["tr"]]
    bau_vap = [hc.get(r, clp + "\n" + BUY_PFX, buy_and_tok, buy_card_tok, obs_ov=ob) for r, clp, _, ob, _, _, _ in n_bau_twins["va"]]
    bau_plt = [hc.get(r, clp + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=op) for r, clp, _, _, op, _, _ in n_bau_twins["tr"]]
    bau_plv = [hc.get(r, clp + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=op) for r, clp, _, _, op, _, _ in n_bau_twins["va"]]
    bau_jkt = [hc.get(r, clp + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=oj) for r, clp, _, _, _, oj, _ in n_bau_twins["tr"]]
    bau_jkv = [hc.get(r, clp + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=oj) for r, clp, _, _, _, oj, _ in n_bau_twins["va"]]
    bau_j2t = [hc.get(r, clj + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=oj2) for r, _, clj, _, _, _, oj2 in n_bau_twins["tr"]]
    bau_j2v = [hc.get(r, clj + "\n" + BUY_PFX, buy_card_tok, buy_and_tok, obs_ov=oj2) for r, _, clj, _, _, _, oj2 in n_bau_twins["va"]]
    bau_wst = [hc.get(r, clp + "\n" + TOOL_PREFIX, buy_and_tok, buy_card_tok, obs_ov=ob)["h39"] for r, clp, _, ob, _, _, _ in n_bau_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N_cons_2of2_buy_and_use",
        pos_h=[s["h39"] for s in bau_trp], pos_g=[_ge(s) for s in bau_trp],
        pos_v=[uh.v_orth_pair(s["rms"], buy_and_tok, buy_card_tok, protect_toks=['"', ":", "{", "}", " "])[0] for s in bau_trp],
        pos_shifts=[max(10.0, -s["margin"] + 6.0) for s in bau_trp],
        neg_groups={"cons0_pl": [s["h39"] for s in bau_plt], "lt5_jok": [s["h39"] for s in bau_jkt], "lt5_2of2_buy_jok": [s["h39"] for s in bau_j2t]},
        ws_neg_h=bau_wst, bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in bau_vap], val_pos_g=[_ge(s) for s in bau_vap],
        val_neg_h=[s["h39"] for s in (bau_plv + bau_jkv + bau_j2v)] + _other("va", {"s_tp"}),
    ))

    n12a_trp = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"]]
    n12a_vap = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["va"]]
    n12a_ltt = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=olt) for r, _, _, olt, _ in n12_twins["tr"]]
    n12a_ltv = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=olt) for r, _, _, olt, _ in n12_twins["va"]]
    n12a_plt = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=opl) for r, _, _, _, opl in n12_twins["tr"]]
    n12a_plv = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=opl) for r, _, _, _, opl in n12_twins["va"]]
    _log(bank.add_rule(
        name="N12a_bm_5of5_no_Buy",
        pos_h=[s["h39"] for s in n12a_trp], pos_g=[_ge(s) for s in n12a_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], " Buy", [t for t in PROT_BM if t != " Buy"])[0] for s in n12a_trp],
        pos_shifts=[10.0] * len(n12a_trp),
        neg_groups={"lt5": [s["h39"] for s in n12a_ltt], "has_cons": [s["h39"] for s in n12a_plt]},
        ws_neg_h=[hc.get(r, "", " Next", " Buy", obs_ov=o55)["h39"] for r, _, o55, _, _ in n12_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in n12a_vap], val_pos_g=[_ge(s) for s in n12a_vap],
        val_neg_h=[s["h39"] for s in (n12a_ltv + n12a_plv)] + _other("va", {"s_bm"}),
    ))

    n12_trp = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "open", "buy", obs_ov=o55) for r, cl_u, o55, _, _ in n12_twins["tr"]]
    n12_vap = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "open", "buy", obs_ov=o55) for r, cl_u, o55, _, _ in n12_twins["va"]]
    n12_ltt = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=olt) for r, cl_u, _, olt, _ in n12_twins["tr"]]
    n12_ltv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=olt) for r, cl_u, _, olt, _ in n12_twins["va"]]
    n12_plt = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=opl) for r, cl_u, _, _, opl in n12_twins["tr"]]
    n12_plv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=opl) for r, cl_u, _, _, opl in n12_twins["va"]]
    n12_wst = [hc.get(r, "", "open", "buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"][:8]] + [hc.get(r, "Best move:", "open", "buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N12_shop_5of5_no_buy",
        pos_h=[s["h39"] for s in n12_trp], pos_g=[_ge(s) for s in n12_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "buy", [t for t in PROT_SHOP if t != "buy"])[0] for s in n12_trp],
        pos_shifts=[9.0] * len(n12_trp),
        neg_groups={"lt5": [s["h39"] for s in n12_ltt], "has_cons": [s["h39"] for s in n12_plt]},
        ws_neg_h=[s["h39"] for s in n12_wst], bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in n12_vap], val_pos_g=[_ge(s) for s in n12_vap],
        val_neg_h=[s["h39"] for s in (n12_ltv + n12_plv)] + _other("va", {"s_tp"}),
    ))

    u15a_trp = [hc.get(r, "Best move:", " Use", " Next", obs_ov=ot0) for r, _, ot0, _, _ in n15a_twins["tr"]]
    u15a_vap = [hc.get(r, "Best move:", " Use", " Next", obs_ov=ot0) for r, _, ot0, _, _ in n15a_twins["va"]]
    u15a_nct = [hc.get(r, "Best move:", " Next", " Use", obs_ov=onc) for r, _, _, onc, _ in n15a_twins["tr"]]
    u15a_ncv = [hc.get(r, "Best move:", " Next", " Use", obs_ov=onc) for r, _, _, onc, _ in n15a_twins["va"]]
    u15a_htt = [hc.get(r, "Best move:", " Next", " Use", obs_ov=oht) for r, _, _, _, oht in n15a_twins["tr"]]
    u15a_htv = [hc.get(r, "Best move:", " Next", " Use", obs_ov=oht) for r, _, _, _, oht in n15a_twins["va"]]
    _log(bank.add_rule(
        name="N15a_bm_shop_use_cons",
        pos_h=[s["h39"] for s in u15a_trp], pos_g=[_ge(s) for s in u15a_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Use", " Next", protect_toks=[t for t in PROT_BM if t not in (" Use", " Next")])[0] for s in u15a_trp],
        pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in u15a_trp],
        neg_groups={"no_cons": [s["h39"] for s in u15a_nct], "hand_targeted": [s["h39"] for s in u15a_htt]},
        ws_neg_h=[hc.get(r, "", " Use", " Next", obs_ov=ot0)["h39"] for r, _, ot0, _, _ in n15a_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Use", " Next", obs_ov=ot0)["h39"] for r, cl, ot0, _, _ in n15a_twins["tr"][:6]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in u15a_vap], val_pos_g=[_ge(s) for s in u15a_vap],
        val_neg_h=[s["h39"] for s in (u15a_ncv + u15a_htv)] + _other("va", {"s_bm"}),
    ))

    bf_trp = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _, _ in n14_twins["tr"]]
    bf_vap = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _, _ in n14_twins["va"]]
    bf_st  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=os_) for r, _, _, os_, _, _, _ in n14_twins["tr"]]
    bf_sv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=os_) for r, _, _, os_, _, _, _ in n14_twins["va"]]
    bf_5t  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=o5) for r, _, _, _, o5, _, _ in n14_twins["tr"]]
    bf_5v  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=o5) for r, _, _, _, o5, _, _ in n14_twins["va"]]
    bf_bt  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=obr) for r, _, _, _, _, obr, _ in n14_twins["tr"]]
    bf_bv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=obr) for r, _, _, _, _, obr, _ in n14_twins["va"]]
    bf_jt  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ojk) for r, _, _, _, _, _, ojk in n14_twins["tr"]]
    bf_jv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ojk) for r, _, _, _, _, _, ojk in n14_twins["va"]]
    bf_wst = [hc.get(r, "", " Open", " Buy", obs_ov=ob)["h39"] for r, _, ob, _, _, _, _ in n14_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Open", " Buy", obs_ov=ob)["h39"] for r, cl, ob, _, _, _, _ in n14_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N14_shop_Open_Buffoon",
        pos_h=[s["h39"] for s in bf_trp], pos_g=[_ge(s) for s in bf_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Buy", protect_toks=[t for t in PROT_BM if t not in (" Open", " Buy")])[0] for s in bf_trp],
        pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in bf_trp],
        neg_groups={"no_buf": [s["h39"] for s in bf_st], "full55": [s["h39"] for s in bf_5t], "broke": [s["h39"] for s in bf_bt], "has_jok": [s["h39"] for s in bf_jt]},
        ws_neg_h=bf_wst, bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in bf_vap], val_pos_g=[_ge(s) for s in bf_vap],
        val_neg_h=[s["h39"] for s in (bf_sv + bf_5v + bf_bv + bf_jv)] + _other("va", {"s_bm"}),
    ))

    # Post-scratchpad `N17_pack_targets_empty` (`not hand` -> `]`, `has hand` Arcana/Spectral in neg_groups!)
    pk_wst = [hc.get(r, cl + "\n" + PACK_IDX_PREFIX, "]", "0")["h39"] for r, cl in tr_pkl[:8] if not (r["pv"].get("hand") or [])] + [hc.get(r, cl + "\n" + TOOL_PREFIX, "]", "0")["h39"] for r, cl in tr_pkl[:8] if not (r["pv"].get("hand") or [])]
    _log(bank.add_rule(
        name="N17_pack_targets_empty",
        pos_h=[s["h39"] for s in pk_tg0_tr], pos_g=[_ge(s) for s in pk_tg0_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "]", "0", protect_toks=["}", ","])[0] for s in pk_tg0_tr],
        pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in pk_tg0_tr],
        neg_groups={"has_hand_targeted": [s["h39"] for s in pk_tgh_tr]},
        ws_neg_h=pk_wst, bg_neg_h=_other("tr", {"pk_tg"}),
        val_pos_h=[s["h39"] for s in pk_tg0_va], val_pos_g=[_ge(s) for s in pk_tg0_va],
        val_neg_h=[s["h39"] for s in pk_tgh_va] + _other("va", {"pk_tg"}),
    ))
    prot_skp = list(dict.fromkeys(_ft(t) for t in ["sell", "use", "swap", "reorder", "select", "buy", "open", "next", "<|im_end|>"]))
    skp_trp = pk_unp_tp_tr
    skp_vap = pk_unp_tp_va
    skp_5t  = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=o5) for r, _, o5, _ in n17b_twins["tr"]]
    skp_5v  = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=o5) for r, _, o5, _ in n17b_twins["va"]]
    skp_at  = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=oa) for r, _, _, oa in n17b_twins["tr"]]
    skp_av  = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=oa) for r, _, _, oa in n17b_twins["va"]]
    skp_pt  = [hc.get(r, TOOL_PREFIX, "skip", "pick") for r, _ in tr_pkl[:10]]
    skp_pv  = [hc.get(r, TOOL_PREFIX, "skip", "pick") for r, _ in va_pkl[:4]]
    _log(bank.add_rule(
        name="N17b_pack_skip_unpickable",
        pos_h=[s["h39"] for s in skp_trp], pos_g=[_ge(s) for s in skp_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "skip", "pick", protect_toks=prot_skp)[0] for s in skp_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in skp_trp],
        neg_groups={"pickable": [s["h39"] for s in skp_pt], "full55_cel": [s["h39"] for s in skp_5t], "pickable_arc": [s["h39"] for s in skp_at], "blind_tp": [s["h39"] for s in bl_tp_tr[:8]]},
        ws_neg_h=[s["h39"] for s in pk_unp_t0_tr[:8]], bg_neg_h=_other("tr", {"pk_tp"}),
        val_pos_h=[s["h39"] for s in skp_vap], val_pos_g=[_ge(s) for s in skp_vap],
        val_neg_h=[s["h39"] for s in (skp_pv + skp_5v + skp_av + bl_tp_va)] + _other("va", {"pk_tp"}),
    ))

    pl_trp = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=op) for r, _, op, _, _, _ in n_pl_twins["tr"]]
    pl_vap = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=op) for r, _, op, _, _, _ in n_pl_twins["va"]]
    pl_trt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ot) for r, _, _, ot, _, _ in n_pl_twins["tr"]]
    pl_trv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ot) for r, _, _, ot, _, _ in n_pl_twins["va"]]
    pl_jkt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oj) for r, _, _, _, oj, _ in n_pl_twins["tr"]]
    pl_jkv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oj) for r, _, _, _, oj, _ in n_pl_twins["va"]]
    pl_bkt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ob) for r, _, _, _, _, ob in n_pl_twins["tr"]]
    pl_bkv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ob) for r, _, _, _, _, ob in n_pl_twins["va"]]
    _log(bank.add_rule(
        name="N_shop_5of5_buy_planet",
        pos_h=[s["h39"] for s in pl_trp], pos_g=[_ge(s) for s in pl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Buy", " Next", protect_toks=[t for t in PROT_BM if t not in (" Buy", " Next")])[0] for s in pl_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in pl_trp],
        neg_groups={"tarot_card": [s["h39"] for s in pl_trt], "jokers_only": [s["h39"] for s in pl_jkt], "broke": [s["h39"] for s in pl_bkt]},
        ws_neg_h=[hc.get(r, "", " Buy", " Next", obs_ov=op)["h39"] for r, _, op, _, _, _ in n_pl_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Buy", " Next", obs_ov=op)["h39"] for r, cl, op, _, _, _ in n_pl_twins["tr"][:6]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in pl_vap], val_pos_g=[_ge(s) for s in pl_vap],
        val_neg_h=[s["h39"] for s in (pl_trv + pl_jkv + pl_bkv)] + _other("va", {"s_bm"}),
    ))

    ce_trp = [hc.get(r, "Best move:", " Open", " Next", obs_ov=op) for r, _, op, _, _, _ in n_cel_twins["tr"]]
    ce_vap = [hc.get(r, "Best move:", " Open", " Next", obs_ov=op) for r, _, op, _, _, _ in n_cel_twins["va"]]
    ce_jkt = [hc.get(r, "Best move:", " Next", " Open", obs_ov=oj) for r, _, _, oj, _, _ in n_cel_twins["tr"]]
    ce_jkv = [hc.get(r, "Best move:", " Next", " Open", obs_ov=oj) for r, _, _, oj, _, _ in n_cel_twins["va"]]
    ce_ltt = [hc.get(r, "Best move:", " Buy", " Open", obs_ov=ol) for r, _, _, _, ol, _ in n_cel_twins["tr"]]
    ce_ltv = [hc.get(r, "Best move:", " Buy", " Open", obs_ov=ol) for r, _, _, _, ol, _ in n_cel_twins["va"]]
    ce_bkt = [hc.get(r, "Best move:", " Next", " Open", obs_ov=ob) for r, _, _, _, _, ob in n_cel_twins["tr"]]
    ce_bkv = [hc.get(r, "Best move:", " Next", " Open", obs_ov=ob) for r, _, _, _, _, ob in n_cel_twins["va"]]
    _log(bank.add_rule(
        name="N_shop_5of5_open_celestial",
        pos_h=[s["h39"] for s in ce_trp], pos_g=[_ge(s) for s in ce_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Next", protect_toks=[t for t in PROT_BM if t not in (" Open", " Next")])[0] for s in ce_trp],
        pos_shifts=[max(7.5, -s["margin"] + 4.5) for s in ce_trp],
        neg_groups={"jokers_only": [s["h39"] for s in ce_jkt], "lt5": [s["h39"] for s in ce_ltt], "broke": [s["h39"] for s in ce_bkt]},
        ws_neg_h=[hc.get(r, "", " Open", " Next", obs_ov=op)["h39"] for r, _, op, _, _, _ in n_cel_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Open", " Next", obs_ov=op)["h39"] for r, cl, op, _, _, _ in n_cel_twins["tr"][:6]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in ce_vap], val_pos_g=[_ge(s) for s in ce_vap],
        val_neg_h=[s["h39"] for s in (ce_jkv + ce_ltv + ce_bkv)] + _other("va", {"s_bm"}),
    ))

    # NEW N_shop_buy_hermit_temp (Subagent #28 cash printer!)
    ht_trp = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=op) for r, _, op, _, _, _ in n_ht_twins["tr"]]
    ht_vap = [hc.get(r, "Best move:", " Buy", " Next", obs_ov=op) for r, _, op, _, _, _ in n_ht_twins["va"]]
    ht_ott = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oo) for r, _, _, oo, _, _ in n_ht_twins["tr"]]
    ht_otv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oo) for r, _, _, oo, _, _ in n_ht_twins["va"]]
    ht_jkt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oj) for r, _, _, _, oj, _ in n_ht_twins["tr"]]
    ht_jkv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=oj) for r, _, _, _, oj, _ in n_ht_twins["va"]]
    ht_bkt = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ob) for r, _, _, _, _, ob in n_ht_twins["tr"]]
    ht_bkv = [hc.get(r, "Best move:", " Next", " Buy", obs_ov=ob) for r, _, _, _, _, ob in n_ht_twins["va"]]
    _log(bank.add_rule(
        name="N_shop_buy_hermit_temp",
        pos_h=[s["h39"] for s in ht_trp], pos_g=[_ge(s) for s in ht_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Buy", " Next", protect_toks=[t for t in PROT_BM if t not in (" Buy", " Next")])[0] for s in ht_trp],
        pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in ht_trp],
        neg_groups={"other_tarot": [s["h39"] for s in ht_ott], "jokers_only": [s["h39"] for s in ht_jkt], "broke": [s["h39"] for s in ht_bkt]},
        ws_neg_h=[hc.get(r, "", " Buy", " Next", obs_ov=op)["h39"] for r, _, op, _, _, _ in n_ht_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Buy", " Next", obs_ov=op)["h39"] for r, cl, op, _, _, _ in n_ht_twins["tr"][:6]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in ht_vap], val_pos_g=[_ge(s) for s in ht_vap],
        val_neg_h=[s["h39"] for s in (ht_otv + ht_jkv + ht_bkv)] + _other("va", {"s_bm"}),
    ))

    # FIXED N20_shop_redeem_voucher (pushes `" Redeem"` cleanly over `" Buy"` with `sh >= 12L`!)
    vch_tok = _ft(" Redeem")
    v_trp = [hc.get(r, "Best move:", vch_tok, " Buy", obs_ov=oh) for r, _, oh, _, _ in n20_twins["tr"]]
    v_vap = [hc.get(r, "Best move:", vch_tok, " Buy", obs_ov=oh) for r, _, oh, _, _ in n20_twins["va"]]
    v_nvt = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=on) for r, _, _, on, _ in n20_twins["tr"]]
    v_nvv = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=on) for r, _, _, on, _ in n20_twins["va"]]
    v_bkt = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=ob) for r, _, _, _, ob in n20_twins["tr"]]
    v_bkv = [hc.get(r, "Best move:", " Next", vch_tok, obs_ov=ob) for r, _, _, _, ob in n20_twins["va"]]
    _log(bank.add_rule(
        name="N20_shop_redeem_voucher",
        pos_h=[s["h39"] for s in v_trp], pos_g=[_ge(s) for s in v_trp],
        pos_v=[uh.v_orth_pair(s["rms"], vch_tok, " Buy", protect_toks=[t for t in PROT_BM if t not in (vch_tok, " Buy", " Next")])[0] for s in v_trp],
        pos_shifts=[max(12.0, -s["margin"] + 7.0) for s in v_trp],
        neg_groups={"no_voucher": [s["h39"] for s in v_nvt], "broke": [s["h39"] for s in v_bkt]},
        ws_neg_h=[hc.get(r, "", vch_tok, " Buy", obs_ov=oh)["h39"] for r, _, oh, _, _ in n20_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, vch_tok, " Buy", obs_ov=oh)["h39"] for r, cl, oh, _, _ in n20_twins["tr"][:6]],
        bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in v_vap], val_pos_g=[_ge(s) for s in v_vap],
        val_neg_h=[s["h39"] for s in (v_nvv + v_bkv)] + _other("va", {"s_bm"}),
    ))

    # --- 6. VERIFIED ANTE 4-8 BOSS GUARDS (`N_house_allfd_disc`, `N_reroll_large_boss`, `N_psychic_pad5`, `N_verdant_leaf_sell`) ---
    hs_d0t = [hc.get(r_d0, TOOL_PREFIX, "discard", "play") for _, r_d0, _, _ in hs_tr_recs]
    hs_d0v = [hc.get(r_d0, TOOL_PREFIX, "discard", "play") for _, r_d0, _, _ in hs_va_recs]
    hs_f2t = [hc.get(rf, TOOL_PREFIX, "discard", "play") for _, _, rf, _ in hs_tr_recs]
    hs_f2v = [hc.get(rf, TOOL_PREFIX, "discard", "play") for _, _, rf, _ in hs_va_recs]
    hs_uht = [hc.get(ru, TOOL_PREFIX, "discard", "play") for _, _, _, ru in hs_tr_recs]
    hs_uhv = [hc.get(ru, TOOL_PREFIX, "discard", "play") for _, _, _, ru in hs_va_recs]
    _log(bank.add_rule(
        name="N_house_allfd_disc",
        pos_h=[s["h39"] for s in hs_tp_tr], pos_g=[_ge(s) for s in hs_tp_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in hs_tp_tr],
        pos_shifts=[max(9.0, -s["margin"] + 5.0) for s in hs_tp_tr],
        neg_groups={"d0": [s["h39"] for s in hs_d0t], "fish_2fd": [s["h39"] for s in hs_f2t], "upcoming_house": [s["h39"] for s in hs_uht], "normal_h_tp": [s["h39"] for s in h_tp_tr]},
        ws_neg_h=[s["h39"] for s in hs_t0_tr[:8]], bg_neg_h=_other("tr", {"hs_tp"}),
        val_pos_h=[s["h39"] for s in hs_tp_va], val_pos_g=[_ge(s) for s in hs_tp_va],
        val_neg_h=[s["h39"] for s in (hs_d0v + hs_f2v + hs_uhv + h_tp_va)] + _other("va", {"hs_tp"}),
    ))

    rb_trp = [hc.get(r, TOOL_PREFIX, RER_TOOL, "select", obs_ov=op) for r, op, _, _ in rr_boss_twins["tr"]]
    rb_vap = [hc.get(r, TOOL_PREFIX, RER_TOOL, "select", obs_ov=op) for r, op, _, _ in rr_boss_twins["va"]]
    rb_nlt = [hc.get(r, TOOL_PREFIX, "select", RER_TOOL, obs_ov=on) for r, _, on, _ in rr_boss_twins["tr"]]
    rb_nlv = [hc.get(r, TOOL_PREFIX, "select", RER_TOOL, obs_ov=on) for r, _, on, _ in rr_boss_twins["va"]]
    rb_sft = [hc.get(r, TOOL_PREFIX, "select", RER_TOOL, obs_ov=os_) for r, _, _, os_ in rr_boss_twins["tr"]]
    rb_sfv = [hc.get(r, TOOL_PREFIX, "select", RER_TOOL, obs_ov=os_) for r, _, _, os_ in rr_boss_twins["va"]]
    _log(bank.add_rule(
        name="N_reroll_large_boss",
        pos_h=[s["h39"] for s in rb_trp], pos_g=[_ge(s) for s in rb_trp],
        pos_v=[uh.v_orth_pair(s["rms"], RER_TOOL, "select", protect_toks=PROT_RET)[0] for s in rb_trp],
        pos_shifts=[max(8.0, -s["margin"] + 4.5) for s in rb_trp],
        neg_groups={"no_reroll_legal": [s["h39"] for s in rb_nlt], "safe_boss": [s["h39"] for s in rb_sft], "shop_tp": [s["h39"] for s in s_tp_tr[:10]]},
        ws_neg_h=[hc.get(r, "", RER_TOOL, "select", obs_ov=op)["h39"] for r, op, _, _ in rr_boss_twins["tr"][:8]],
        bg_neg_h=_other("tr", {"bl_tp"}),
        val_pos_h=[s["h39"] for s in rb_vap], val_pos_g=[_ge(s) for s in rb_vap],
        val_neg_h=[s["h39"] for s in (rb_nlv + rb_sfv + s_tp_va[:4])] + _other("va", {"bl_tp"}),
    ))

    ps_trp = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, _, sk, _ in psy_twins["tr"]]
    ps_vap = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, _, sk, _ in psy_twins["va"]]
    ps_npt = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=on) for r, full, _, on, _, sk, _ in psy_twins["tr"]]
    ps_npv = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=on) for r, full, _, on, _, sk, _ in psy_twins["va"]]
    ps_upt = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=ou) for r, full, _, _, ou, sk, _ in psy_twins["tr"]]
    ps_upv = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + sk, ",", "]", obs_ov=ou) for r, full, _, _, ou, sk, _ in psy_twins["va"]]
    ps_k5t = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + s5, "]", ",", obs_ov=op) for r, full, op, _, _, _, s5 in psy_twins["tr"]]
    ps_k5v = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + s5, "]", ",", obs_ov=op) for r, full, op, _, _, _, s5 in psy_twins["va"]]
    ps_wst = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX + sk, ",", "]", obs_ov=op) for r, full, op, _, _, sk, _ in psy_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N_psychic_pad5",
        pos_h=[s["h39"] for s in ps_trp], pos_g=[_ge(s) for s in ps_trp],
        pos_v=[uh.v_orth_pair(s["rms"], ",", "]", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in ps_trp],
        pos_shifts=[max(10.0, -s["margin"] + 6.0) for s in ps_trp],
        neg_groups={"non_psychic": [s["h39"] for s in ps_npt], "upcoming_psychic": [s["h39"] for s in ps_upt], "psychic_k5": [s["h39"] for s in ps_k5t]},
        ws_neg_h=[s["h39"] for s in ps_wst], bg_neg_h=_other("tr", {"h_pl"}),
        val_pos_h=[s["h39"] for s in ps_vap], val_pos_g=[_ge(s) for s in ps_vap],
        val_neg_h=[s["h39"] for s in (ps_npv + ps_upv + ps_k5v)] + _other("va", {"h_pl"}),
    ))

    vl_trp = [hc.get(r, full + "\n" + TOOL_PREFIX, "sell", "play", obs_ov=oa) for r, full, oa, _, _, _ in vl_twins["tr"]]
    vl_vap = [hc.get(r, full + "\n" + TOOL_PREFIX, "sell", "play", obs_ov=oa) for r, full, oa, _, _, _ in vl_twins["va"]]
    vl_dit = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=od) for r, full, _, od, _, _ in vl_twins["tr"]]
    vl_div = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=od) for r, full, _, od, _, _ in vl_twins["va"]]
    vl_plt = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=op) for r, full, _, _, op, _ in vl_twins["tr"]]
    vl_plv = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=op) for r, full, _, _, op, _ in vl_twins["va"]]
    vl_0jt = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=o0) for r, full, _, _, _, o0 in vl_twins["tr"]]
    vl_0jv = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "sell", obs_ov=o0) for r, full, _, _, _, o0 in vl_twins["va"]]
    vl_wst = [hc.get(r, "", "sell", "play", obs_ov=oa) for r, _, oa, _, _, _ in vl_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N_verdant_leaf_sell",
        pos_h=[s["h39"] for s in vl_trp], pos_g=[_ge(s) for s in vl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "sell", "play", protect_toks=[t for t in PROT_DISC if t != "sell"])[0] for s in vl_trp],
        pos_shifts=[max(9.0, -s["margin"] + 5.0) for s in vl_trp],
        neg_groups={"disabled": [s["h39"] for s in vl_dit], "plant_pillar_a8": [s["h39"] for s in vl_plt], "zero_jokers": [s["h39"] for s in vl_0jt]},
        ws_neg_h=[s["h39"] for s in vl_wst], bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in vl_vap], val_pos_g=[_ge(s) for s in vl_vap],
        val_neg_h=[s["h39"] for s in (vl_div + vl_plv + vl_0jv)] + _other("va", {"h_tp"}),
    ))

    deltas_full, meta_full = bank.export_deltas()
    p_bank = OUT_DIR / "l39_c71_ante8_breakthrough.pt"
    torch.save({"deltas": deltas_full, "meta": meta_full}, p_bank)
    (REP_DIR / "l39_c71_ante8_breakthrough.json").write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
    print(f"\nSAVED {p_bank.name} with {meta_full['n_rules']} ACTIVE NEURONS | Step 2 = {time.perf_counter()-t_s2:.2f}s (total compile={time.perf_counter()-t_start:.1f}s)!", flush=True)

    # =========================================================================
    # STEP 3: ENGLISH CONTROL + LIVE VAL GATE + COLD 7-SEED BENCHMARK ON WORKER V7!
    # =========================================================================
    stack = l2a_paths + [str(p_router), str(p_bank)]
    print("\n=== STEP 3: ENGLISH CONTROL + LIVE VAL GATE (0J TYPE:, HOUSE BYPASS, PACK FSM, HERMIT, VOUCHER, REROLL_BOSS) ===", flush=True)
    eng = call({"cmd": "english_control", "edit_pts": stack, "prompts": ENG_VAL, "max_new_tokens": 64}, 180)["result"]
    print(f"  [ENG_VAL_CTRL] leak={eng['leak']} outs={[o['output'][:50] for o in eng['outputs']]}", flush=True)
    assert not eng["leak"], "ABORTING: Held-out English VAL control leaked!"

    live_items, live_meta = [], []
    for i, r in enumerate(va_h_div[:4]):
        live_items.append({"id": f"VH{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HAND{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    for i, (r, _, _, _, _) in enumerate(va_tp_pr[:2]):
        live_items.append({"id": f"V0J1P{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_0J_1PAIR_{i}", r["pv"], r["legal_actions"]))
    for i, (r, _, _, _, _) in enumerate(va_tp_st[:2]):
        live_items.append({"id": f"V0J2P{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_0J_2PAIR_{i}", r["pv"], r["legal_actions"]))
    r_hs0 = hs_va_recs[0][0]
    live_items.append({"id": "VHS0", "system_prompt": r_hs0["system_prompt"], "user_prompt": r_hs0["obs"], "force_prefix": ""})
    live_meta.append(("VAL_HOUSE_8FD", r_hs0["pv"], r_hs0["legal_actions"]))
    for i, r in enumerate(va_hc_raw[:2]):
        live_items.append({"id": f"VHC{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HC{i}", r["pv"], r["legal_actions"]))
    for i, r in enumerate(va_sh_div[:2]):
        live_items.append({"id": f"VS{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_SHOP{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    live_items.append({"id": "VBAU", "system_prompt": n_bau_twins["va"][0][0]["system_prompt"], "user_prompt": n_bau_twins["va"][0][3], "force_prefix": ""})
    live_meta.append(("VAL_2OF2_BAU", None, None))
    live_items.append({"id": "VHT", "system_prompt": n_ht_twins["va"][0][0]["system_prompt"], "user_prompt": n_ht_twins["va"][0][2], "force_prefix": ""})
    live_meta.append(("VAL_HERMIT_TEMP", None, None))
    live_items.append({"id": "VVCH", "system_prompt": n20_twins["va"][0][0]["system_prompt"], "user_prompt": n20_twins["va"][0][2], "force_prefix": ""})
    live_meta.append(("VAL_N20_VOUCHER", None, None))
    live_items.append({"id": "VRRBL", "system_prompt": rr_boss_twins["va"][0][0]["system_prompt"], "user_prompt": rr_boss_twins["va"][0][1], "force_prefix": ""})
    live_meta.append(("VAL_REROLL_VESSEL", None, None))
    for k_i in (0, 1, 3):
        rpk = va_pk_all[k_i]
        live_items.append({"id": f"VPK{k_i}", "system_prompt": rpk["system_prompt"], "user_prompt": rpk["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_PK_{rpk['_pack_kind']}", rpk["pv"], rpk["legal_actions"]))
    live_items.append({"id": "VPKUNP", "system_prompt": n17b_twins["va"][0][0]["system_prompt"], "user_prompt": n17b_twins["va"][0][1], "force_prefix": ""})
    live_meta.append(("VAL_PK_UNPICK", None, None))
    live_items.append({"id": "VBL0", "system_prompt": va_bl[0]["system_prompt"], "user_prompt": va_bl[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_BLIND0", va_bl[0]["pv"], va_bl[0]["legal_actions"]))

    g_val = call({"cmd": "generate_batch", "edit_pts": stack, "max_new_tokens": 192, "batch_size": gen_bs, "items": live_items}, 300)["result"]
    n_leg = n_chk = 0
    for it, (lbl, pvi, lgi) in zip(live_items, live_meta):
        raw = g_val["outputs"][it["id"]]
        if pvi is not None:
            pr = parse_tool_call(raw, pvi, lgi, enable_macros=True)
            n_chk += 1
            if pr.legal_ok: n_leg += 1
            tstr = f"ok={int(pr.legal_ok)} {str(pr.tool_name):12s} {str(pr.arguments)[:26]}"
        else:
            tstr = "TWIN"
        print(f"  [{lbl:17s}] {tstr:44s} | {raw.strip().replace(chr(10), ' // ')[:110]}", flush=True)
    print(f"  >>> LIVE VAL SUMMARY: legal={n_leg}/{n_chk} ({g_val['sec']}s on Worker v7!)", flush=True)

    # COLD 6-SEED LOCKED + DEV BENCHMARK ON WORKER V7 CUDAGRAPH!
    run_benchmark("c71_ante8_breakthrough", stack, include_dev=True, max_turns=500, max_new_tokens=192, use_batch=use_batch_ep)
    analyze("c71_ante8_breakthrough")
    print(f"\n=== TOTAL C71 END-TO-END ELAPSED: {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
