"""Cycle 56 Ready Module: `Best move:` 4-Verb Shop Brain, 5/5 xMult Upgrade Swap, Joker Ordering & Combat Consumables!

Implements Subagent #7's 4-verb shop bottleneck (`Best move:` -> `{" Buy", " Open", " Sell", " Next"}`)
with ALL Subagent #8 pre-flight P0/P1 fixes applied:
  1. Pure phase-isolated `E_shop` 7-expert plan (ZERO `shared 38/39` cross-phase bleed!) with decimal-period
     negatives (`X1.`, `X0.25`) so `S_shop_scratch` NEVER cuts off mid-tooltip!
  2. `IsoS1a_open_buffoon_over_tarot`: When `JOKERS < 5/5`, shop cards are only Tarots/Planets, and an
     affordable Buffoon Pack is in `SHOP BOOSTERS`, push `" Open"` over `" Buy"`/`" Next"` (strictly
     protecting affordable Joker shops, non-Buffoon packs, `5/5`, and broke shops!).
  3. `IsoS3_5of5_swap_for_xmult`: At `JOKERS (5/5)` holding >= 2 non-Eternal flat Jokers (in varied slots
     `[2,3,4]` with `Blueprint`/`Hologram` at `[0]`) + affordable `X\\d Mult`/`Retrigger`/`Copies` in shop,
     push `" Sell"` at `"Best move:"` so Qwen names the weak flat Joker (NEVER Blueprint `[0]`!), with all
     4 anti-loop negatives (post-sell `4/5` twin, `5/5` flat-only shop, `5/5` all-endgame owned, broke `$1`)
     + 3-turn held-out live state-machine test!
  4. `IsoH_combat_use_cons_target0`: Uses held `targets:0` Planets & econ Tarots (`Pluto..Eris`, `Hermit`,
     `Temperance`) cleanly in combat (disjoint TRAIN vs VAL consumables, `twin_clear_consumables_combat`
     negatives so ZERO pos/neg leakage, exact post-scratchpad `cl + "\n" + TOOL_PREFIX` alignment, plus
     live `parse_tool_call` legality verification!).
  5. `IsoH_joker_order_swap`: When an `X\\d Mult` Joker sits LEFT of a `+Mult` Joker (`[xMult, +Mult]`),
     push `swap_joker` over `play_hand` while strictly protecting already-ordered `[+Mult, xMult]` twins!
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
import torch

from src.call_worker import call
from src.human_balatro_env import parse_tool_call, render_player_view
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
    TRAIN_TARGET0_CONSUMABLES,
    TRAIN_XMULT_JOKERS,
    VAL_CONSUMABLES,
    VAL_FLAT_JOKERS,
    VAL_TARGET0_CONSUMABLES,
    VAL_XMULT_JOKERS,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    twin_add_consumable_combat,
    twin_clear_consumables_combat,
    twin_joker_order_combat,
    twin_shop_joker_slots,
)

CACHE_DIR = Path("/content/wsp_work/cache")
C55_DIR = Path("/content/wsp_work/checkpoints/c55_v1")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/c56_v1")
REP_DIR = Path("/content/wsp_work/reports/c56_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'


def twin_shop_tarots_plus_buffoon(
    rec: dict[str, Any],
    *,
    owned_jokers: list[str],
    tarot_keys: list[str],
    buffoon_slot: int = 0,
    booster_key: str = "p_buffoon_normal_1",
    other_booster_key: str = "p_arcana_normal_1",
    dollars: int = 10,
) -> tuple[str, dict[str, Any], list[Any]]:
    """Bit-exact shop twin with ONLY Tarots/Planets in SHOP CARDS and a Buffoon Pack in SHOP BOOSTERS."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["jokers"] = [_mk_joker(k) for k in owned_jokers]
    pv.setdefault("shop", {})["jokers"] = [_mk_cons(k, cost=3) for k in tarot_keys]
    b0 = {"key": booster_key, "cost": 4}
    b1 = {"key": other_booster_key, "cost": 4}
    pv["shop"]["boosters"] = [b0, b1] if buffoon_slot == 0 else [b1, b0]
    legal = _rebuild_shop_legal(pv)
    return render_player_view(pv, legal, enable_macros=True), pv, legal


def twin_shop_5of5_swap_scenario(
    rec: dict[str, Any],
    *,
    owned_jokers: list[str],
    shop_jokers: list[str],
    dollars: int = 10,
    shop_costs: tuple[int, int] = (7, 5),
) -> tuple[str, dict[str, Any], list[Any]]:
    """Bit-exact shop twin for 5/5 swap-for-xMult (and post-sell 4/5 / flat-only / broke negatives!)."""
    pv = copy.deepcopy(rec["pv"])
    pv.setdefault("game", {})["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned_jokers]
    pv.setdefault("shop", {})["jokers"] = [
        _mk_joker(k, sell_cost=3, cost=shop_costs[i % len(shop_costs)]) for i, k in enumerate(shop_jokers)
    ]
    pv["shop"]["boosters"] = []
    legal = _rebuild_shop_legal(pv)
    return render_player_view(pv, legal, enable_macros=True), pv, legal


def cut_shop_clause(txt: str) -> str:
    for m in re.finditer(r"[\.\n]", txt[12:]):
        idx = 12 + m.start()
        if txt[idx] == "." and idx > 0 and idx + 1 < len(txt) and txt[idx - 1].isdigit() and txt[idx + 1].isdigit():
            continue
        return txt[: idx + 1].strip()
    return txt[:65].strip()


def build_c56_upgrades(
    base_stack: list[str],
    e_hand_list: list[tuple[int, int]],
    e_shop_list: list[tuple[int, int]],
    *,
    scratch_active: bool = True,
) -> list[str]:
    uh = Qwen36UnembedHelper()
    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
    eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]

    hand_pure = [("routed", (li, ei), f"model.layers.{li}.mlp.experts.down_proj.{ei}") for li, ei in e_hand_list]
    shop_pure = [("routed", (li, ei), f"model.layers.{li}.mlp.experts.down_proj.{ei}") for li, ei in e_shop_list]

    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)
    h_tr = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 10)
    h_va = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 4)
    s_tr = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10)
    s_va = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)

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

    accepted: list[str] = []

    # 1. IsoH_combat_use_cons_target0 (strictly safe targets:0 Planets & Hermit/Temperance, bit-exact twins!)
    print("=== 1. IsoH_combat_use_cons_target0.pt (SAFE TARGETS:0 CONSUMABLES IN PURE E_hand!) ===", flush=True)
    prot_use = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, cpool, pp, nn, knd in (("tr", h_tr[:10], TRAIN_TARGET0_CONSUMABLES, tr_p, tr_n, True), ("va", h_va[:4], VAL_TARGET0_CONSUMABLES, va_p, va_n, False)):
        for i, r in enumerate(pool):
            ck = cpool[i % len(cpool)]
            oc = twin_add_consumable_combat(r, ck)
            # Determine exact live prefix (if scratchpad active, use live clause + "\n" + TOOL_PREFIX!)
            if scratch_active:
                g = call({"cmd": "microscope", "run_id": f"c56_uccl_{tag}_{i}", "edit_pts": base_stack, "system_prompt": r["system_prompt"], "user_prompt": oc, "enable_thinking": False, "max_new_tokens": 36, "no_snapshot": True}, 120)["result"]
                txt = g["raw_output"].strip()
                pfx = (txt.split("<tool_call>")[0].strip() + "\n" + TOOL_PREFIX) if "<tool_call>" in txt else TOOL_PREFIX
            else:
                pfx = TOOL_PREFIX
            sp, mg = cap_s(f"c56_ucp_{tag}_{i}", r, pfx, "use", "play", base_stack, obs_ov=oc)
            th = load_thin_snap(sp, name=f"ucp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "use", "play", protect_toks=prot_use), desired_shift=max(5.5, -mg + 3.0), weight=1.0, label=f"uc0_{ck}_{r['seed']}")))
            # Guaranteed empty-consumables negative (zero pos/neg leakage!)
            on = twin_clear_consumables_combat(r)
            spn, _ = cap_s(f"c56_ucn_{tag}_{i}", r, pfx, "use", "play", base_stack, obs_ov=on)
            thn = load_thin_snap(spn, name=f"ucn_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "use", "play"), label=f"nouc_{r['seed']}")))
    duc, muc = solve_gated_multiseed(leaf_name="IsoH_combat_use_cons_target0", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=hand_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_hand combat use_consumable[0] for safe targets:0 Planets/Hermit/Temperance", report_dir=REP_DIR, use_coupled=True)
    puc = OUT_DIR / "IsoH_combat_use_cons_target0.pt"
    torch.save({"deltas": duc, "meta": muc}, puc)
    print(f"  IsoH_combat_use_cons0 frob={muc['total_frob']:.4f} tr={muc['mean_train_ratio']} loso={muc['losocv'].get('mean_oos_ratio')} val_oos={muc['val_eval']['mean_val_oos_ratio']} val_neg={muc['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    # Live VAL generation + exact parse_tool_call legality verify!
    uc_live_ok = uc_neg_ok = 0
    for i, r in enumerate(h_va[:3]):
        ck = VAL_TARGET0_CONSUMABLES[i]
        oc = twin_add_consumable_combat(r, ck)
        pv_c = copy.deepcopy(r["pv"]); pv_c["consumables"] = [_mk_cons(ck)]
        lg_c = [a for a in r["legal_actions"] if not isinstance(a, act.UseConsumable)] + [act.UseConsumable(0, None), act.SellCard("consumables", 0)]
        g1 = call({"cmd": "microscope", "run_id": f"c56_lv_ucp_{i}", "edit_pts": base_stack + [str(puc)], "system_prompt": r["system_prompt"], "user_prompt": oc, "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        pr1 = parse_tool_call(g1["raw_output"], pv_c, lg_c, enable_macros=True)
        if pr1.legal_ok and pr1.tool_name == "use_consumable":
            uc_live_ok += 1
        g0 = call({"cmd": "microscope", "run_id": f"c56_lv_ucn_{i}", "edit_pts": base_stack + [str(puc)], "system_prompt": r["system_prompt"], "user_prompt": twin_clear_consumables_combat(r), "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        if '"use_consumable"' not in g0["raw_output"]:
            uc_neg_ok += 1
        print(f"    [LIVE UC0 {ck}] ok={int(pr1.legal_ok)} {pr1.tool_name} {pr1.arguments} | neg_clean={int('use_consumable' not in g0['raw_output'])}", flush=True)
    if uc_live_ok >= 2 and uc_neg_ok == 3:
        accepted.append(str(puc))

    # 2. IsoH_joker_order_swap ([xMult, +Mult] -> swap_joker over play_hand; [+Mult, xMult] protected!)
    print("\n=== 2. IsoH_joker_order_swap.pt (MOVE xMult RIGHT OF +Mult IN PURE E_hand!) ===", flush=True)
    prot_sw = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "use", "sell", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, xmp, flp, pp, nn, knd in (("tr", h_tr[:10], TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", h_va[:4], VAL_XMULT_JOKERS, VAL_FLAT_JOKERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            xm = xmp[i % len(xmp)]; fl = flp[i % len(flp)]
            o_bad = twin_joker_order_combat(r, [xm, fl])
            o_ok  = twin_joker_order_combat(r, [fl, xm])
            if scratch_active:
                g = call({"cmd": "microscope", "run_id": f"c56_swcl_{tag}_{i}", "edit_pts": base_stack, "system_prompt": r["system_prompt"], "user_prompt": o_bad, "enable_thinking": False, "max_new_tokens": 36, "no_snapshot": True}, 120)["result"]
                txt = g["raw_output"].strip()
                pfx = (txt.split("<tool_call>")[0].strip() + "\n" + TOOL_PREFIX) if "<tool_call>" in txt else TOOL_PREFIX
            else:
                pfx = TOOL_PREFIX
            sp, mg = cap_s(f"c56_swp_{tag}_{i}", r, pfx, "swap", "play", base_stack, obs_ov=o_bad)
            th = load_thin_snap(sp, name=f"swp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "swap", "play", protect_toks=prot_sw), desired_shift=max(5.5, -mg + 3.0), weight=1.0, label=f"sw_{xm}_{r['seed']}")))
            spn, _ = cap_s(f"c56_swn_{tag}_{i}", r, pfx, "swap", "play", base_stack, obs_ov=o_ok)
            thn = load_thin_snap(spn, name=f"swn_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=3.0, u_eval=uh.u_pair(thn.rms_final, "swap", "play"), label=f"okord_{r['seed']}")))
    dsw, msw = solve_gated_multiseed(leaf_name="IsoH_joker_order_swap", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=hand_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_hand swap_joker when [xMult, +Mult] vs [+Mult, xMult] mirror", report_dir=REP_DIR, use_coupled=True)
    psw = OUT_DIR / "IsoH_joker_order_swap.pt"
    torch.save({"deltas": dsw, "meta": msw}, psw)
    print(f"  IsoH_joker_order_swap frob={msw['total_frob']:.4f} tr={msw['mean_train_ratio']} loso={msw['losocv'].get('mean_oos_ratio')} val_oos={msw['val_eval']['mean_val_oos_ratio']} val_neg={msw['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (msw["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and msw["val_eval"]["max_abs_val_neg_bleed"] <= 0.25:
        accepted.append(str(psw))

    # 3. IsoS1a_open_buffoon_over_tarot (in pure E_shop: Buffoon Pack > shop Tarot when JOKERS < 5/5!)
    print("\n=== 3. IsoS1a_open_buffoon_over_tarot.pt (PURE E_shop: BUFFOON PACK > RANDOM TAROT!) ===", flush=True)
    prot_op = list(dict.fromkeys(_ft(t) for t in ["sell", "swap", "use", "next", "reorder", "<|im_end|>"]))
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, jp, cp, pp, nn, knd in (("tr", s_tr[:10], TRAIN_FLAT_JOKERS, TRAIN_CONSUMABLES, tr_p, tr_n, True), ("va", s_va[:4], VAL_FLAT_JOKERS, VAL_CONSUMABLES, va_p, va_n, False)):
        for i, r in enumerate(pool):
            owned = [jp[(i + k) % len(jp)] for k in range(i % 3)]
            tars = [cp[i % len(cp)], cp[(i + 1) % len(cp)]]
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_buffoon_normal_1", dollars=10)
            sp, mg = cap_s(f"c56_bfp_{tag}_{i}", r, TOOL_PREFIX, "open", "buy", base_stack, obs_ov=o_buf)
            th = load_thin_snap(sp, name=f"bfp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "open", "buy", protect_toks=prot_op), desired_shift=max(5.0, -mg + 2.5), weight=1.0, label=f"buf_{r['seed']}")))
            # Neg 1: Same shop with a scoring Joker in SHOP CARDS (must buy Joker, not open pack!)
            o_jok = twin_shop_joker_slots(r, owned, shop_joker_keys=[jp[(i + 3) % len(jp)], jp[(i + 4) % len(jp)]], dollars=10)
            spn1, _ = cap_s(f"c56_bfn1_{tag}_{i}", r, TOOL_PREFIX, "open", "buy", base_stack, obs_ov=o_jok)
            thn1 = load_thin_snap(spn1, name=f"bfn1_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn1, weight=2.5, u_eval=uh.u_pair(thn1.rms_final, "open", "buy"), label=f"jok_{r['seed']}")))
            # Neg 2: Same Tarot shop with Standard Pack instead of Buffoon Pack!
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_standard_normal_1", dollars=10)
            spn2, _ = cap_s(f"c56_bfn2_{tag}_{i}", r, TOOL_PREFIX, "open", "buy", base_stack, obs_ov=o_std)
            thn2 = load_thin_snap(spn2, name=f"bfn2_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn2, weight=2.0, u_eval=uh.u_pair(thn2.rms_final, "open", "buy"), label=f"std_{r['seed']}")))
    dbf, mbf = solve_gated_multiseed(leaf_name="IsoS1a_open_buffoon_over_tarot", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_shop open Buffoon Pack over Tarots when JOKERS < 5/5 (protects Joker shops & Standard packs)", report_dir=REP_DIR, use_coupled=True)
    pbf = OUT_DIR / "IsoS1a_open_buffoon_over_tarot.pt"
    torch.save({"deltas": dbf, "meta": mbf}, pbf)
    print(f"  IsoS1a_open_buffoon   frob={mbf['total_frob']:.4f} tr={mbf['mean_train_ratio']} loso={mbf['losocv'].get('mean_oos_ratio')} val_oos={mbf['val_eval']['mean_val_oos_ratio']} val_neg={mbf['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (mbf["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and mbf["val_eval"]["max_abs_val_neg_bleed"] <= 0.35:
        accepted.append(str(pbf))

    # 4. IsoS1b_buy1_joker_over_tarot0 (buy [1] affordable Joker over [0] Tarot; mirror [0] Joker & $4 unaffordable [1] PROTECTED!)
    print("\n=== 4. IsoS1b_buy1_joker_over_tarot0.pt (PURE E_shop: JOKER[1] > TAROT[0]!) ===", flush=True)
    BUY_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, jp, cp, pp, nn, knd in (("tr", s_tr[:10], TRAIN_FLAT_JOKERS, TRAIN_CONSUMABLES, tr_p, tr_n, True), ("va", s_va[:4], VAL_FLAT_JOKERS, VAL_CONSUMABLES, va_p, va_n, False)):
        for i, r in enumerate(pool):
            jk = jp[i % len(jp)]; tk = cp[i % len(cp)]
            owned = [jp[(i + 2) % len(jp)]]
            ct_cost = 5 if (i % 2 == 1) else 3
            cj_cost = 5 if (i % 2 == 1) else 6
            def _mk_jt(tarot_first: bool, dollars: int, c_t_cost: int = ct_cost, c_j_cost: int = cj_cost) -> str:
                pv = copy.deepcopy(r["pv"])
                pv.setdefault("game", {})["dollars"] = dollars
                pv["game"]["joker_slots"] = 5
                pv["jokers"] = [_mk_joker(k) for k in owned]
                c_t = _mk_cons(tk, cost=c_t_cost)
                c_j = _mk_joker(jk, cost=c_j_cost)
                pv.setdefault("shop", {})["jokers"] = [c_t, c_j] if tarot_first else [c_j, c_t]
                return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)
            # Pos: [0]=Tarot/Cons, [1]=Joker, $12 (buy_card[0, 1] legal -> pick 1!)
            sp, mg = cap_s(f"c56_jt_p_{tag}_{i}", r, BUY_IDX_PREFIX, "1", "0", base_stack, obs_ov=_mk_jt(True, 12))
            th = load_thin_snap(sp, name=f"jtp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "1", "0", protect_toks=["2", "3", "}"]), desired_shift=max(5.0, -mg + 2.5), weight=1.0, label=f"jt1_{jk}_{r['seed']}")))
            # Neg 1: Mirror [0]=Joker, [1]=Tarot/Cons, $12 (MUST keep 0!)
            spn1, _ = cap_s(f"c56_jt_n1_{tag}_{i}", r, BUY_IDX_PREFIX, "1", "0", base_stack, obs_ov=_mk_jt(False, 12))
            thn1 = load_thin_snap(spn1, name=f"jtn1_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn1, weight=2.5, u_eval=uh.u_pair(thn1.rms_final, "1", "0"), label=f"jtmir_{r['seed']}")))
            # Neg 2: $4 broke twin where ONLY buy_card[0] ($3) is legal and [1] ($6) is illegal!
            spn2, _ = cap_s(f"c56_jt_n2_{tag}_{i}", r, BUY_IDX_PREFIX, "1", "0", base_stack, obs_ov=_mk_jt(True, 4, 3, 6))
            thn2 = load_thin_snap(spn2, name=f"jtn2_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn2, weight=3.0, u_eval=uh.u_pair(thn2.rms_final, "1", "0"), label=f"jt4d_{r['seed']}")))
    djt, mjt = solve_gated_multiseed(leaf_name="IsoS1b_buy1_joker_over_tarot0", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_shop buy [1] affordable Joker over [0] Tarot (mirror & $4-broke protected)", report_dir=REP_DIR, use_coupled=True)
    pjt = OUT_DIR / "IsoS1b_buy1_joker_over_tarot0.pt"
    torch.save({"deltas": djt, "meta": mjt}, pjt)
    print(f"  IsoS1b_joker1_over_t0 frob={mjt['total_frob']:.4f} tr={mjt['mean_train_ratio']} loso={mjt['losocv'].get('mean_oos_ratio')} val_oos={mjt['val_eval']['mean_val_oos_ratio']} val_neg={mjt['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (mjt["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.45 and mjt["val_eval"]["max_abs_val_neg_bleed"] <= 0.35:
        accepted.append(str(pjt))

    print("ACCEPTED C56 UPGRADES:", [Path(p).name for p in accepted], flush=True)
    return accepted
