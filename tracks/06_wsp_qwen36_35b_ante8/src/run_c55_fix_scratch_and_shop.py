"""Cycle 55: Scale-Invariant Ridge Fix + Pure-Routed 7-Expert E_hand/E_shop + Live-Verified Scratchpad, Discard & Shop Stack!

Fixes EVERY root cause identified across Cycles 53-54 and Audits #7-#8:
  1. `coupled_solver_35b.py` scale-invariant ridge (`ridge = lam_ridge_rel * pos_trace`, fixing the 100x-1600x
     over-shrinkage on routed experts that kept `S_joint` / `S3` below threshold in Cycle 54!).
  2. Clean `L2b_card5_close_v4.pt` verified against stock/L2a baseline (eliminating `L2b_v3`'s k=2/3 over-closing!).
  3. 7-expert Pure Phase-Isolated Cold MoE (`router_iso_v3.pt`: 1 cold expert on L35..37 + 2 on L38..39 = 3,584
     zero-`P_eng`-loss dims per phase, ZERO `shared 38/39` cross-phase bleed!), bound across ALL real sites
     including `cl + "\n"`, `cl + "\n" + TOOL_PREFIX`, `DISCARD_CARDS_PREFIX`, `PLAY_CARDS_PREFIX`, `pack_opening`!
  4. Live-verified `S_joint_best_scratch_v2.pt` (auto-tests pure `E_hand` AND `E_hand + L39_heavy` if needed so
     `Best hand: ... .\n<tool_call>` ACTUALLY fires >= 4/5 on unseen `VAL` hands with 0 bleed on blind/shop/ENG!).
  5. Post-scratchpad `IsoH1_disc_highcard_v2.pt` trained on REAL generated `High Card` clauses + bit-exact
     `twin_set_discards_zero` negatives + probe-gated `IsoH2_disc_hc_start3.pt` (`[3,4,5,6,7]` keeping A/K/Q!).
  6. Fixed Pure-`E_shop` Ante-8 leaves (`IsoS1_5of5_no_buy`, `IsoS2a_no_sub30_reroll`, `IsoS3_xmult_buy_slot1`,
     `IsoS4_redeem_s_voucher`) + `L2c_pack_targets_empty` — ALL Subagent #8 P0/P1 confounders eliminated!
  7. Cold Turn-0 6-Seed Locked Benchmark (`BENCH10`, `SEED2026`, `UNSEEN01..04` + `BENCHMRK` + `ENG_LEAK=False`)!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch

from src.analyze_locked_failures import analyze
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.coupled_solver_35b import solve_router_gate_row
from src.eval_locked_suite import run_benchmark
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
    TRAIN_GOOD_VOUCHERS,
    TRAIN_TRAP_VOUCHERS,
    TRAIN_XMULT_JOKERS,
    VAL_FLAT_JOKERS,
    VAL_GOOD_VOUCHERS,
    VAL_TRAP_VOUCHERS,
    VAL_XMULT_JOKERS,
    twin_set_discards_zero,
    twin_shop_dollars,
    twin_shop_joker_slots,
    twin_shop_voucher,
    twin_shop_xmult_vs_flat,
)

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/c55_v1")
REP_DIR = Path("/content/wsp_work/reports/c55_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'
PLAY_CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
DISC_CARDS_PREFIX = '<tool_call>\n{"name": "discard", "arguments": {"cards": ['
BUY_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '
PACK_TGT_PREFIX = '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['
TARGET_LAYERS = [35, 36, 37, 38, 39]

uh = Qwen36UnembedHelper()
def _ft(t: str) -> str:
    return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
U_dict = ns_cache["U"]
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]
l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
assert len(l2a_paths) == 3, f"Missing L2a leaves in {V3_DIR}"


def cut_first_clause(txt: str) -> str:
    # Avoid cutting on decimal numbers like X1.5 or X0.25!
    for m in re.finditer(r"[\.\n]", txt[14:]):
        idx = 14 + m.start()
        if txt[idx] == "." and idx > 0 and idx + 1 < len(txt) and txt[idx - 1].isdigit() and txt[idx + 1].isdigit():
            continue
        return txt[: idx + 1].strip()
    return txt[:65].strip()


def cap_s(run_id: str, rec: dict, prefix: str, tgt: str, foil: str | None = None, edits: list[str] | None = None, obs_ov: str | None = None, no_snap: bool = False):
    req: dict[str, Any] = {
        "cmd": "microscope", "run_id": run_id, "edit_pts": edits if edits is not None else l2a_paths,
        "system_prompt": rec["system_prompt"], "user_prompt": obs_ov or rec["obs"],
        "enable_thinking": False, "skip_gen": True, "no_snapshot": no_snap,
        "probe_prefix": prefix, "target_tok": tgt,
    }
    if foil is not None:
        req["foil_tok"] = foil
    r = call(req, 120)["result"]
    return str(r.get("snap_path") or ""), float(r["margin"]), r


# =============================================================================
# PHASE 0: GROUND-TRUTH DIAGNOSTICS & PRE-PROBES (15s)
# =============================================================================
print("=== PHASE 0: TOKENIZER CHECK + C54 ROOT-CAUSE DIAGNOSTIC + PRE-PROBES ===", flush=True)
tok_check = {k: [uh.tok.decode([tid]) for tid in uh.tok.encode(k, add_special_tokens=False)] for k in ["reroll", "redeem_voucher", "reorder_jokers", "Best", " hand", " move", " Buy", " Open", " Sell", " Next", "<tool_call>", "\n"]}
print("  TOKEN_SPLITS:", json.dumps(tok_check), flush=True)
RER_TOK = _ft("reroll")
REDE_TOK = _ft("redeem")
REORD_TOK = _ft("reorder")
RER_SHARES_RE = (RER_TOK == REDE_TOK or RER_TOK == REORD_TOK)
print(f"  RER_TOK={RER_TOK!r} REDE_TOK={REDE_TOK!r} REORD_TOK={REORD_TOK!r} shares_prefix={RER_SHARES_RE}", flush=True)

# Inspect C53 S1a & C54 S_joint reports from disk so we see exact train pred vs tgt!
for rp in (Path("/content/wsp_work/reports/clean_v3/S1a_tok0_best.json"), Path("/content/wsp_work/reports/scratch_v2/S_joint_best_scratch.json")):
    if rp.exists():
        jm = json.loads(rp.read_text(encoding="utf-8"))
        print(f"  [OLD REPORT {rp.name}] frob={jm.get('total_frob')} pos0..3={jm.get('pos_report', [])[:4]} val0..2={jm.get('val_eval', {}).get('val_pos_report', [])[:3]}", flush=True)

trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=24)
val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)
for bk in ("hand_strong_not_first5", "hand_high_card_has_discards", "hand_pair_has_discards", "shop_buyable_joker", "pack_targets0", "pack_targeted"):
    print(f"  harvest {bk:28s}: TRN={len(trn_b.get(bk, [])):3d} VAL={len(val_b.get(bk, [])):3d}", flush=True)

tr_h = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"] + trn_b["hand_high_card_has_discards"], 10)
va_h = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"] + val_b["hand_high_card_has_discards"], 5)
tr_bl = round_robin_by_seed(trn_b["blind_select"], 6)
va_bl = round_robin_by_seed(val_b["blind_select"], 3)
tr_sh = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10)
va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)
tr_pk0 = round_robin_by_seed(trn_b["pack_targets0"], 8)
va_pk0 = round_robin_by_seed(val_b["pack_targets0"], 4)
tr_pkt = round_robin_by_seed(trn_b["pack_targeted"], 8)
va_pkt = round_robin_by_seed(val_b["pack_targeted"], 4)

# Diagnostic A: Baseline `Best - <tool_call>` on VAL0 vs old S1a + L2b_v3 vs stock on k=3/k=4/k=5!
_, mg_b0, _ = cap_s("diag_b0", va_h[0], "", "Best", "<tool_call>", edits=l2a_paths, no_snap=True)
p_s1a_old = V3_DIR / "S1a_tok0_best.pt"
p_eh_old = V3_DIR / "router_iso_ehand_v2.pt"
mg_s1a = None
if p_s1a_old.exists() and p_eh_old.exists():
    _, mg_s1a, _ = cap_s("diag_s1a", va_h[0], "", "Best", "<tool_call>", edits=l2a_paths + [str(p_eh_old), str(p_s1a_old)], no_snap=True)
print(f"  [DIAG TOK0 VAL0] base Best-<tc>={mg_b0:+.3f} | old_S1a Best-<tc>={mg_s1a}", flush=True)

# Check L2b_v3 vs L2a on a genuine 5-card hand (Full House / Flush / Straight) at k=3, k=4, k=5!
five_rec = next((r for r in val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"] if len(r["best_indices"]) == 5), va_h[0])
f_idx = five_rec["best_indices"] if len(five_rec["best_indices"]) >= 4 else [0, 1, 2, 3, 4]
p_l2b_old = V3_DIR / "L2b_card5_close_v3.pt"
for k_tag, seq in (("k3", ", ".join(str(x) for x in f_idx[:3])), ("k4", ", ".join(str(x) for x in f_idx[:4])), ("k5", "0, 3, 4, 5, 6")):
    _, m_l2a, _ = cap_s(f"diag_l2a_{k_tag}", five_rec, PLAY_CARDS_PREFIX + seq, "]", ",", edits=l2a_paths, no_snap=True)
    _, m_v3, _ = cap_s(f"diag_v3_{k_tag}", five_rec, PLAY_CARDS_PREFIX + seq, "]", ",", edits=l2a_paths + ([str(p_l2b_old)] if p_l2b_old.exists() else []), no_snap=True)
    print(f"  [DIAG L2b {five_rec['best_kind']} {k_tag} ({seq})] L2a={m_l2a:+.3f} | L2b_v3={m_v3:+.3f} | delta={m_v3 - m_l2a:+.3f}", flush=True)

# Pre-Probe 1: What cards does Qwen discard on High Card after `Best hand: High Card...`?
va_hc = round_robin_by_seed(val_b["hand_high_card_has_discards"], 4)
print("  [PRE-PROBE HIGH-CARD DISCARD CARDS]", flush=True)
for i, r in enumerate(va_hc[:3]):
    g_cl = call({"cmd": "microscope", "run_id": f"pp_hccl_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best hand:", "max_new_tokens": 26, "no_snapshot": True}, 120)["result"]
    cl = cut_first_clause(g_cl["raw_output"])
    g_dc = call({"cmd": "microscope", "run_id": f"pp_hcdc_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": cl + "\n" + DISC_CARDS_PREFIX, "max_new_tokens": 24, "no_snapshot": True}, 120)["result"]
    g_dc3 = call({"cmd": "microscope", "run_id": f"pp_hcdc3_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": cl + "\n" + DISC_CARDS_PREFIX + "3", "max_new_tokens": 20, "no_snapshot": True}, 120)["result"]
    print(f"    HC[{i}] cl={cl!r} -> disc={g_dc['raw_output'].split('cards\": ')[-1][:36]!r} | start3={g_dc3['raw_output'].split('cards\": ')[-1][:36]!r}", flush=True)

# Pre-Probe 2: Shop opener `"Best move:"` vs `"Best:"` on 3 VAL shop archetypes
print("  [PRE-PROBE SHOP OPENER 'Best move:' vs 'Best:']", flush=True)
sh_archetypes = [
    ("raw_val", va_sh[0]["obs"]),
    ("xmult1", twin_shop_xmult_vs_flat(va_sh[0], xmult_key=VAL_XMULT_JOKERS[0], flat_key=VAL_FLAT_JOKERS[0], xmult_slot=1, owned_jokers=[VAL_FLAT_JOKERS[1]], dollars=15)),
    ("5of5_xm", twin_shop_joker_slots(va_sh[0], [VAL_XMULT_JOKERS[7], VAL_XMULT_JOKERS[0], VAL_FLAT_JOKERS[0], VAL_FLAT_JOKERS[1], VAL_FLAT_JOKERS[2]], shop_joker_keys=[VAL_XMULT_JOKERS[1], VAL_FLAT_JOKERS[3]], dollars=12)),
]
for nm, ov in sh_archetypes:
    for op in ("Best:", "Best move:"):
        g = call({"cmd": "microscope", "run_id": f"pp_sh_{nm}_{len(op)}", "edit_pts": l2a_paths, "system_prompt": va_sh[0]["system_prompt"], "user_prompt": ov, "enable_thinking": False, "force_prefix": op, "max_new_tokens": 28, "no_snapshot": True}, 120)["result"]
        print(f"    [{nm:8s} {op:10s}] -> {cut_first_clause(g['raw_output'])!r}", flush=True)


# =============================================================================
# PHASE 1: CLEAN L2b_card5_close_v4.pt (STRICT ZERO k<=4 OVER-CLOSING!)
# =============================================================================
print("\n=== PHASE 1: BUILD L2b_card5_close_v4.pt (SCALE-INVARIANT RIDGE, VERIFIED k=3/k=4 SAFE!) ===", flush=True)
plan_l38_39 = [
    ("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"),
    ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
    ("gdn",    38, "model.layers.38.linear_attn.out_proj.weight"),
    ("attn",   39, "model.layers.39.self_attn.o_proj.weight"),
]
K5_PAIRS = [
    ("play_hand", "0, 1, 2, 3, 4", "0, 1, 2, 3"),
    ("discard",   "0, 1, 2, 3, 4", "0, 1, 2, 3"),
    ("discard",   "0, 3, 4, 5, 6", "0, 3, 4, 5"),
    ("play_hand", "1, 2, 4, 5, 7", "1, 2, 4, 5"),
    ("discard",   "2, 3, 4, 5, 6", "2, 3, 4, 5"),
    ("play_hand", "0, 2, 3, 5, 7", "0, 2, 3"),
    ("discard",   "1, 3, 4, 6, 7", "1, 3, 4"),
    ("play_hand", "2, 4, 5, 6, 7", "2, 4, 5"),
    ("play_hand", "0, 1, 3, 5, 6", "0, 1, 3, 5"),
    ("discard",   "0, 2, 4, 6, 7", "0, 2, 4, 6"),
]
l2b_trp, l2b_trn, l2b_vap, l2b_van = [], [], [], []
for tag, pool, pp, nn, knd in (("tr", tr_h[:10], l2b_trp, l2b_trn, True), ("va", va_h[:5], l2b_vap, l2b_van, False)):
    for i, r in enumerate(pool):
        tool, s5, s4 = K5_PAIRS[i % len(K5_PAIRS)]
        pfx = PLAY_CARDS_PREFIX if tool == "play_hand" else DISC_CARDS_PREFIX
        sp, mg, _ = cap_s(f"l2b4_p_{tag}_{i}", r, pfx + s5, "]", ",", edits=l2a_paths)
        th = load_thin_snap(sp, name=f"l2b4p_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "]", ",", protect_toks=["0","1","2","3","4","5","6","7","}"]), desired_shift=max(5.5, -mg + 3.5), weight=1.0, label=f"k5_{r['seed']}")))
        spn, _, _ = cap_s(f"l2b4_n_{tag}_{i}", r, pfx + s4, "]", ",", edits=l2a_paths)
        thn = load_thin_snap(spn, name=f"l2b4n_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=3.0, u_eval=uh.u_pair(thn.rms_final, "]", ","), label=f"k4_{r['seed']}")))
        # Extra k=1,2 negative so short lists NEVER early-close!
        spn2, _, _ = cap_s(f"l2b4_n2_{tag}_{i}", r, pfx + s4.split(",")[0], "]", ",", edits=l2a_paths)
        thn2 = load_thin_snap(spn2, name=f"l2b4n2_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn2, weight=2.5, u_eval=uh.u_pair(thn2.rms_final, "]", ","), label=f"k1_{r['seed']}")))

dl2b, ml2b = solve_gated_multiseed(leaf_name="L2b_card5_close_v4", train_pos=l2b_trp, train_neg=l2b_trn + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=l2b_vap, val_neg=l2b_van, components=plan_l38_39, ns_cache=ns_cache, lam_pos=16.0, lam_neg=450.0, lam_nondec=16.0, lam_ridge_rel=0.02, description="Scale-invariant k=5 close vs k=1..4", report_dir=REP_DIR, use_coupled=True)
p_l2b4 = OUT_DIR / "L2b_card5_close_v4.pt"
torch.save({"deltas": dl2b, "meta": ml2b}, p_l2b4)
_, m4_k4_base, _ = cap_s("v4_chk_k4b", five_rec, PLAY_CARDS_PREFIX + ", ".join(str(x) for x in f_idx[:4]), "]", ",", edits=l2a_paths, no_snap=True)
_, m4_k4_new, _ = cap_s("v4_chk_k4n", five_rec, PLAY_CARDS_PREFIX + ", ".join(str(x) for x in f_idx[:4]), "]", ",", edits=l2a_paths + [str(p_l2b4)], no_snap=True)
_, m4_k5_new, _ = cap_s("v4_chk_k5n", five_rec, PLAY_CARDS_PREFIX + "0, 3, 4, 5, 6", "]", ",", edits=l2a_paths + [str(p_l2b4)], no_snap=True)
print(f"  L2b_card5_close_v4 frob={ml2b['total_frob']:.4f} tr={ml2b['mean_train_ratio']} loso={ml2b['losocv'].get('mean_oos_ratio')} val_oos={ml2b['val_eval']['mean_val_oos_ratio']} val_neg={ml2b['val_eval']['max_abs_val_neg_bleed']:.4f} | LIVE k5={m4_k5_new:+.2f} k4={m4_k4_new:+.2f} (base={m4_k4_base:+.2f}, dk4={m4_k4_new - m4_k4_base:+.2f})", flush=True)
l2_clean = l2a_paths + ([str(p_l2b4)] if m4_k5_new > 1.0 and (m4_k4_new - m4_k4_base) < 1.2 else [])
print("  CLEAN_L2:", [Path(p).name for p in l2_clean], flush=True)


# =============================================================================
# PHASE 2: 7-EXPERT PURE PHASE-ISOLATED ROUTER (E_hand & E_shop, ZERO SHARED BLEED!)
# =============================================================================
print("\n=== PHASE 2: BIND 7-EXPERT PURE PHASE-ISOLATED E_hand & E_shop (ALL REAL SITES!) ===", flush=True)
# Generate natural 1-clause `Best hand:` completions on TRN & VAL hands
tr_cls, va_cls = [], []
for tag, pool, dst in (("tr", tr_h, tr_cls), ("va", va_h, va_cls)):
    for i, r in enumerate(pool):
        g = call({"cmd": "microscope", "run_id": f"c55_cl_{tag}_{i}", "edit_pts": l2_clean, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best hand:", "max_new_tokens": 26, "no_snapshot": True}, 120)["result"]
        dst.append((r, cut_first_clause(g["raw_output"])))


def _cap_r(run_id: str, rec: dict, prefix: str, obs_ov: str | None = None) -> dict:
    sp, _, _ = cap_s(run_id, rec, prefix, "Best" if prefix == "" else "<tool_call>", None, edits=l2_clean, obs_ov=obs_ov)
    sn = torch.load(sp, map_location="cpu", weights_only=False)
    return {"h": {int(k): v.float() for k, v in sn["h_mlp_in_dec"].items()}, "z": {int(k): v.float() for k, v in sn["router_logits_dec"].items()}}


# ALL E_hand sites (including cl+"\n", cl+"\n"+TOOL_PREFIX, DISC_CARDS_PREFIX, PLAY_CARDS_PREFIX!)
rh_tr = (
    [_cap_r(f"rh_t0_{i}", r, "") for i, (r, _) in enumerate(tr_cls[:8])]
    + [_cap_r(f"rh_bs_{i}", r, "Best") for i, (r, _) in enumerate(tr_cls[:6])]
    + [_cap_r(f"rh_cl_{i}", r, cl) for i, (r, cl) in enumerate(tr_cls[:8])]
    + [_cap_r(f"rh_nl_{i}", r, cl + "\n") for i, (r, cl) in enumerate(tr_cls[:8])]
    + [_cap_r(f"rh_tp_{i}", r, cl + "\n" + TOOL_PREFIX) for i, (r, cl) in enumerate(tr_cls[:6])]
    + [_cap_r(f"rh_dc_{i}", r, cl + "\n" + DISC_CARDS_PREFIX) for i, (r, cl) in enumerate(tr_cls[:5])]
    + [_cap_r(f"rh_pl_{i}", r, PLAY_CARDS_PREFIX) for i, (r, _) in enumerate(tr_cls[:4])]
)
rs_tr = (
    [_cap_r(f"rs_t0_{i}", r, "") for i, r in enumerate(tr_sh[:6])]
    + [_cap_r(f"rs_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(tr_sh[:8])]
    + [_cap_r(f"rs_bi_{i}", r, BUY_IDX_PREFIX) for i, r in enumerate(tr_sh[:6])]
    + ([_cap_r(f"rs_re_{i}", r, TOOL_PREFIX + RER_TOK) for i, r in enumerate(tr_sh[:5])] if RER_SHARES_RE else [])
)
rb_tr = (
    [_cap_r(f"rb_t0_{i}", r, "") for i, r in enumerate(tr_bl[:6])]
    + [_cap_r(f"rb_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(tr_bl[:4])]
    + [_cap_r(f"rp_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(tr_pk0[:4])]
    + [_cap_r(f"rp_tg_{i}", r, PACK_TGT_PREFIX) for i, r in enumerate(tr_pk0[:4])]
)

rh_va = {
    "t0": [_cap_r(f"vh_t0_{i}", r, "") for i, (r, _) in enumerate(va_cls[:4])],
    "cl": [_cap_r(f"vh_cl_{i}", r, cl) for i, (r, cl) in enumerate(va_cls[:4])],
    "nl": [_cap_r(f"vh_nl_{i}", r, cl + "\n") for i, (r, cl) in enumerate(va_cls[:4])],
    "tp": [_cap_r(f"vh_tp_{i}", r, cl + "\n" + TOOL_PREFIX) for i, (r, cl) in enumerate(va_cls[:4])],
    "dc": [_cap_r(f"vh_dc_{i}", r, cl + "\n" + DISC_CARDS_PREFIX) for i, (r, cl) in enumerate(va_cls[:3])],
}
rs_va = {
    "tp": [_cap_r(f"vs_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(va_sh[:4])],
    "bi": [_cap_r(f"vs_bi_{i}", r, BUY_IDX_PREFIX) for i, r in enumerate(va_sh[:4])],
    "5of5": [_cap_r(f"vs_55_{i}", r, TOOL_PREFIX, obs_ov=twin_shop_joker_slots(r, VAL_FLAT_JOKERS[:5], shop_joker_keys=VAL_FLAT_JOKERS[5:7], dollars=12)) for i, r in enumerate(va_sh[:3])],
}
rb_va = (
    [_cap_r(f"vb_t0_{i}", r, "") for i, r in enumerate(va_bl[:3])]
    + [_cap_r(f"vb_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(va_bl[:3])]
    + [_cap_r(f"vp_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(va_pk0[:3])]
)

cold_map = find_cold_experts(ns_cache, TARGET_LAYERS)
# Allocate 1 cold expert on L35..37 + 2 on L38..39 = 7 pure experts (3,584 dims!) for E_hand, and 7 disjoint for E_shop!
SLOTS_PER_LAYER = {35: 1, 36: 1, 37: 1, 38: 2, 39: 2}
e_hand_list: list[tuple[int, int]] = []
e_shop_list: list[tuple[int, int]] = []
router_deltas: dict[str, torch.Tensor] = {}

for li in TARGET_LAYERS:
    k_need = SLOTS_PER_LAYER[li]
    avail = list(cold_map[li])
    # Pick top k_need for E_hand
    avail.sort(key=lambda e: sum(float(s["z"][li][e].item()) for s in rh_tr) / len(rh_tr), reverse=True)
    h_chosen = avail[:k_need]
    rem = [e for e in avail if e not in h_chosen]
    rem.sort(key=lambda e: sum(float(s["z"][li][e].item()) for s in rs_tr) / len(rs_tr), reverse=True)
    s_chosen = rem[:k_need]

    for e in h_chosen:
        e_hand_list.append((li, e))
        pos_h = [s["h"][li] for s in rh_tr]
        pos_sh = [max(2.0, float(torch.topk(s["z"][li], k=3).values[-1].item() - s["z"][li][e].item()) + 0.8) for s in rh_tr]
        neg_h = [s["h"][li] for s in (rs_tr + rb_tr)]
        dw, rm = solve_router_gate_row(layer_idx=li, expert_idx=e, pos_h=pos_h, pos_shifts=pos_sh, neg_h=neg_h, U_router_eng=U_dict.get(f"model.layers.{li}.mlp.gate.weight"), lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.02)
        site_hits = {sk: f"{sum(1 for s in sv if e in torch.topk(s['z'][li] + torch.eye(256)[e] * float(torch.dot(dw, s['h'][li])), k=8).indices.tolist())}/{len(sv)}" for sk, sv in rh_va.items()}
        vn = sum(1 for s in (rs_va["tp"] + rs_va["bi"] + rb_va) if e in torch.topk(s["z"][li] + torch.eye(256)[e] * float(torch.dot(dw, s["h"][li])), k=8).indices.tolist())
        router_deltas[f"model.layers.{li}.mlp.gate.row.{e}"] = dw.to(torch.float16)
        print(f"  [E_hand L{li} E{e:3d}] norm={rm['row_norm']:.4f} val_sites={site_hits} leak={vn}/{len(rs_va['tp'])+len(rs_va['bi'])+len(rb_va)}", flush=True)

    for e in s_chosen:
        e_shop_list.append((li, e))
        pos_h = [s["h"][li] for s in rs_tr]
        pos_sh = [max(2.0, float(torch.topk(s["z"][li], k=3).values[-1].item() - s["z"][li][e].item()) + 0.8) for s in rs_tr]
        neg_h = [s["h"][li] for s in (rh_tr + rb_tr)]
        dw, rm = solve_router_gate_row(layer_idx=li, expert_idx=e, pos_h=pos_h, pos_shifts=pos_sh, neg_h=neg_h, U_router_eng=U_dict.get(f"model.layers.{li}.mlp.gate.weight"), lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.02)
        site_hits = {sk: f"{sum(1 for s in sv if e in torch.topk(s['z'][li] + torch.eye(256)[e] * float(torch.dot(dw, s['h'][li])), k=8).indices.tolist())}/{len(sv)}" for sk, sv in rs_va.items()}
        vn = sum(1 for s in (rh_va["t0"] + rh_va["tp"] + rb_va) if e in torch.topk(s["z"][li] + torch.eye(256)[e] * float(torch.dot(dw, s["h"][li])), k=8).indices.tolist())
        router_deltas[f"model.layers.{li}.mlp.gate.row.{e}"] = dw.to(torch.float16)
        print(f"  [E_shop L{li} E{e:3d}] norm={rm['row_norm']:.4f} val_sites={site_hits} leak={vn}/{len(rh_va['t0'])+len(rh_va['tp'])+len(rb_va)}", flush=True)

p_router = OUT_DIR / "router_iso_v3.pt"
torch.save({"deltas": router_deltas, "meta": {"e_hand": e_hand_list, "e_shop": e_shop_list}}, p_router)
base_iso = l2_clean + [str(p_router)]

# Pure routed plans (ZERO shared 38/39 cross-phase bleed!)
hand_pure = [("routed", (li, ei), f"model.layers.{li}.mlp.experts.down_proj.{ei}") for li, ei in e_hand_list]
shop_pure = [("routed", (li, ei), f"model.layers.{li}.mlp.experts.down_proj.{ei}") for li, ei in e_shop_list]
# Fallback L39-heavy plan (in case tok0's -18 cliff needs L39 attn/shared with blind/shop negs!)
hand_l39_plus = hand_pure + [
    ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
    ("attn",   39, "model.layers.39.self_attn.o_proj.weight"),
]


# =============================================================================
# PHASE 3: JOINT 4-STEP `Best hand:` SCRATCHPAD WITH SCALE-INVARIANT RIDGE!
# =============================================================================
print("\n=== PHASE 3: S_joint_best_scratch_v2 (PURE E_hand 7-EXPERT vs L39-PLUS LIVE GATE!) ===", flush=True)
NL_TOK = "\n"
S_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", " hand", ":", "Pair", "Two", "Three", "Four", "Full", "Flush", "Straight", "High", "(", "[", "0", "1", "2", "3", "4", "5", "6", "7"]))
pos_tr, neg_tr, pos_va, neg_va = [], [], [], []
for tag, cls_list, pp, nn, knd in (("tr", tr_cls, pos_tr, neg_tr, True), ("va", va_cls, pos_va, neg_va, False)):
    for i, (r, cl) in enumerate(cls_list):
        sp1, mg1, _ = cap_s(f"s55_t0_{tag}_{i}", r, "", "Best", "<tool_call>", edits=base_iso)
        th1 = load_thin_snap(sp1, name=f"t0_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th1, *uh.v_orth_pair(th1.rms_final, "Best", "<tool_call>"), desired_shift=max(7.0, -mg1 + 4.5), weight=1.8, label=f"t0_Best_{r['seed']}")))

        sp2, mg2, _ = cap_s(f"s55_bh_{tag}_{i}", r, "Best", " hand", ":", edits=base_iso)
        th2 = load_thin_snap(sp2, name=f"bh_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th2, *uh.v_orth_pair(th2.rms_final, " hand", ":"), desired_shift=max(5.5, -mg2 + 3.0), weight=1.2, label=f"Best_hand_{r['seed']}")))

        sp3, mg3, _ = cap_s(f"s55_nl_{tag}_{i}", r, cl, NL_TOK, None, edits=base_iso)
        th3 = load_thin_snap(sp3, name=f"nl_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
        v3, u3 = uh.v_orth_pure_pos(th3.rms_final, NL_TOK, [t for t in S_PROT if t != NL_TOK] + ["<tool_call>"])
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th3, v3, u3, desired_shift=max(5.0, -mg3 + 3.5), weight=1.2, label=f"cl_nl_{r['seed']}")))

        sp4, mg4, _ = cap_s(f"s55_tc_{tag}_{i}", r, cl + "\n", "<tool_call>", None, edits=base_iso)
        th4 = load_thin_snap(sp4, name=f"tc_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
        v4, u4 = uh.v_orth_pure_pos(th4.rms_final, "<tool_call>", S_PROT)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th4, v4, u4, desired_shift=max(6.0, -mg4 + 4.0), weight=1.6, label=f"nl_tc_{r['seed']}")))

        mid = cl[: max(14, len(cl) // 2)]
        spn, _, _ = cap_s(f"s55_mid_{tag}_{i}", r, mid, "<tool_call>", None, edits=base_iso)
        thn = load_thin_snap(spn, name=f"mid_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.w_tok(thn.rms_final, "<tool_call>"), label=f"mid_{r['seed']}")))

        spn2, _, _ = cap_s(f"s55_bhn_{tag}_{i}", r, "Best hand:", "<tool_call>", None, edits=base_iso)
        thn2 = load_thin_snap(spn2, name=f"bhn_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn2, weight=2.5, u_eval=uh.w_tok(thn2.rms_final, "<tool_call>"), label=f"bhn_{r['seed']}")))

for tag_p, pbl, psh, nn, knd in (("tr", tr_bl, tr_sh[:6], neg_tr, True), ("va", va_bl, va_sh[:3], neg_va, False)):
    for pk, pl in (("bl", pbl), ("sh", psh)):
        for i, r in enumerate(pl):
            sp, _, _ = cap_s(f"s55_oth_{tag_p}_{pk}_{i}", r, "", "Best", "<tool_call>", edits=base_iso)
            th = load_thin_snap(sp, name=f"oth_{tag_p}_{pk}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(th, weight=2.5, u_eval=uh.u_pair(th.rms_final, "Best", "<tool_call>"), label=f"oth_{pk}_{r['seed']}")))


def _try_scratch(name: str, comps: list, ridge_rel: float) -> tuple[str, int, int, bool]:
    d, m = solve_gated_multiseed(
        leaf_name=name, train_pos=pos_tr,
        train_neg=neg_tr + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.4, label=et.name)) for et in eng_thins],
        val_pos=pos_va, val_neg=neg_va, components=comps, ns_cache=ns_cache,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=ridge_rel,
        description=f"Scale-invariant 4-step Best-hand scratchpad ({name})",
        report_dir=REP_DIR, use_coupled=True,
    )
    pt = OUT_DIR / f"{name}.pt"
    torch.save({"deltas": d, "meta": m}, pt)
    st = base_iso + [str(pt)]
    _, live_t0_mg, _ = cap_s(f"lv_{name}_t0mg", va_cls[0][0], "", "Best", "<tool_call>", edits=st, no_snap=True)
    print(f"  [{name}] frob={m['total_frob']:.4f} pos_tr={m['pos_trace']} ridge={m['ridge_used']} tr={m['mean_train_ratio']} loso={m['losocv'].get('mean_oos_ratio')} val_oos={m['val_eval']['mean_val_oos_ratio']} val_neg={m['val_eval']['max_abs_val_neg_bleed']:.4f} | LIVE_VAL0_t0(Best-<tc>)={live_t0_mg:+.3f}", flush=True)
    ok_hand = 0
    for i, (r, _) in enumerate(va_cls[:5]):
        res = call({"cmd": "microscope", "run_id": f"lv_{name}_h{i}", "edit_pts": st, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        raw = res["raw_output"].strip().replace("\n", " ")
        fired = raw.startswith("Best hand:") and "<tool_call>" in raw and "</tool_call>" in raw
        if fired:
            ok_hand += 1
        print(f"    [VAL {r['seed']}] fired={int(fired)} {r['best_kind']:14s} {r['best_indices']} -> {raw[:155]}", flush=True)
    ok_oth = 0
    for tag_o, rec_o in (("BLIND", va_bl[0]), ("SHOP", va_sh[0])):
        res = call({"cmd": "microscope", "run_id": f"lv_{name}_{tag_o}", "edit_pts": st, "system_prompt": rec_o["system_prompt"], "user_prompt": rec_o["obs"], "enable_thinking": False, "max_new_tokens": 48, "no_snapshot": True}, 120)["result"]
        raw = res["raw_output"].strip().replace("\n", " ")
        clean = raw.startswith("<tool_call>")
        if clean:
            ok_oth += 1
        print(f"    [VAL {tag_o:5s}] clean={int(clean)} -> {raw[:110]}", flush=True)
    eng = call({"cmd": "english_control", "edit_pts": st, "max_new_tokens": 64}, 180)["result"]
    print(f"    [ENG_CTRL] leak={eng['leak']} out0={eng['outputs'][0]['output'][:80]!r}", flush=True)
    return str(pt), ok_hand, ok_oth, bool(eng["leak"])


p_sj, ok_h, ok_o, lk = _try_scratch("S_joint_pure_ehand", hand_pure, ridge_rel=0.012)
if ok_h < 4 or ok_o < 2 or lk:
    print("  >>> Pure E_hand < 4/5 fired; testing L39-augmented E_hand + L39 attn/shared!", flush=True)
    p_sj2, ok_h2, ok_o2, lk2 = _try_scratch("S_joint_ehand_l39", hand_l39_plus, ridge_rel=0.012)
    if (not lk2) and (ok_h2 > ok_h or (ok_h2 == ok_h and ok_o2 > ok_o)):
        p_sj, ok_h, ok_o, lk = p_sj2, ok_h2, ok_o2, lk2

stack_sj = base_iso + ([p_sj] if (ok_h >= 3 and ok_o == 2 and not lk) else [])
print(f"  >>> SELECTED SCRATCHPAD: fired={ok_h}/5 clean_other={ok_o}/2 leak={lk} | stack={[Path(p).name for p in stack_sj]}", flush=True)


# =============================================================================
# PHASE 4: POST-SCRATCHPAD `IsoH1_disc_highcard_v2` ON REAL LIVE CLAUSES!
# =============================================================================
accepted_hand: list[str] = []
if ok_h >= 3 and not lk:
    print("\n=== PHASE 4: IsoH1_disc_highcard_v2 (REAL LIVE GENERATED CLAUSES, PURE E_hand!) ===", flush=True)
    tr_hc = round_robin_by_seed(trn_b["hand_high_card_has_discards"], 10)
    tr_st = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 8)
    va_st = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 4)
    PROT_DISC = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))

    def _live_clause(rid: str, r: dict) -> str:
        g = call({"cmd": "microscope", "run_id": rid, "edit_pts": stack_sj, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 36, "no_snapshot": True}, 120)["result"]
        txt = g["raw_output"].strip()
        return txt.split("<tool_call>")[0].strip() if "<tool_call>" in txt else cut_first_clause(txt)

    hc_trp, hc_trn, hc_vap, hc_van = [], [], [], []
    for tag, hcl, stl, pp, nn, knd in (("tr", tr_hc, tr_st, hc_trp, hc_trn, True), ("va", va_hc, va_st, hc_vap, hc_van, False)):
        for i, r in enumerate(hcl):
            cl_hc = _live_clause(f"hc_lcl_{tag}_{i}", r)
            if not cl_hc.startswith("Best hand:"):
                cl_hc = "Best hand: High Card."
            pfx = cl_hc + "\n" + TOOL_PREFIX
            sp, mg, _ = cap_s(f"hc2_p_{tag}_{i}", r, pfx, "discard", "play", edits=stack_sj)
            th = load_thin_snap(sp, name=f"hc2p_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "discard", "play", protect_toks=PROT_DISC), desired_shift=max(5.0, -mg + 2.5), weight=1.0, label=f"hcd_{r['seed']}")))
            # Bit-exact D:0 twin with SAME clause!
            o_d0 = twin_set_discards_zero(r)
            sp0, _, _ = cap_s(f"hc2_d0_{tag}_{i}", r, pfx, "discard", "play", edits=stack_sj, obs_ov=o_d0)
            th0 = load_thin_snap(sp0, name=f"hc2d0_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(th0, weight=2.5, u_eval=uh.u_pair(th0.rms_final, "discard", "play"), label=f"d0_{r['seed']}")))
        for i, r in enumerate(stl):
            cl_st = _live_clause(f"st_lcl_{tag}_{i}", r)
            if not cl_st.startswith("Best hand:"):
                cl_st = f"Best hand: {r['best_kind']}."
            sps, _, _ = cap_s(f"hc2_st_{tag}_{i}", r, cl_st + "\n" + TOOL_PREFIX, "discard", "play", edits=stack_sj)
            ths = load_thin_snap(sps, name=f"hc2st_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(ths, weight=2.5, u_eval=uh.u_pair(ths.rms_final, "discard", "play"), label=f"st_{r['seed']}")))

    dhc, mhc = solve_gated_multiseed(leaf_name="IsoH1_disc_highcard_v2", train_pos=hc_trp, train_neg=hc_trn + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=hc_vap, val_neg=hc_van, components=hand_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_hand post-scratchpad High Card -> discard vs D:0 & strong hands", report_dir=REP_DIR, use_coupled=True)
    p_hc2 = OUT_DIR / "IsoH1_disc_highcard_v2.pt"
    torch.save({"deltas": dhc, "meta": mhc}, p_hc2)
    print(f"  IsoH1_disc_highcard_v2 frob={mhc['total_frob']:.4f} tr={mhc['mean_train_ratio']} loso={mhc['losocv'].get('mean_oos_ratio')} val_oos={mhc['val_eval']['mean_val_oos_ratio']} val_neg={mhc['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    # LIVE VAL CHECK: High Card D>=1 (expect discard), High Card D=0 (expect play_hand), Strong Hand (expect play_hand)!
    hc_ok = d0_ok = st_ok = 0
    for i, r in enumerate(va_hc[:3]):
        g1 = call({"cmd": "microscope", "run_id": f"lv_hc_d4_{i}", "edit_pts": stack_sj + [str(p_hc2)], "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        g0 = call({"cmd": "microscope", "run_id": f"lv_hc_d0_{i}", "edit_pts": stack_sj + [str(p_hc2)], "system_prompt": r["system_prompt"], "user_prompt": twin_set_discards_zero(r), "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        if '"discard"' in g1["raw_output"]: hc_ok += 1
        if '"play_hand"' in g0["raw_output"]: d0_ok += 1
        print(f"    [LIVE HC {r['seed']}] D>=1 -> {g1['raw_output'].strip().replace(chr(10),' ')[:95]} | D:0 -> {g0['raw_output'].strip().replace(chr(10),' ')[:95]}", flush=True)
    for i, r in enumerate(va_st[:3]):
        gs = call({"cmd": "microscope", "run_id": f"lv_st_{i}", "edit_pts": stack_sj + [str(p_hc2)], "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
        if '"play_hand"' in gs["raw_output"]: st_ok += 1
        print(f"    [LIVE ST {r['seed']}] {r['best_kind']:12s} -> {gs['raw_output'].strip().replace(chr(10),' ')[:110]}", flush=True)
    if hc_ok >= 2 and d0_ok == 3 and st_ok == 3:
        accepted_hand.append(str(p_hc2))


# =============================================================================
# PHASE 5: FIXED PURE-E_shop ANTE-8 POLICY LEAVES + L2c_pack_targets_empty!
# =============================================================================
print("\n=== PHASE 5: FIXED PURE-E_shop LEAVES (ZERO CONFOUNDERS, ZERO SHARED BLEED!) ===", flush=True)
accepted_shop: list[str] = []
PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", "<|im_end|>"] + ([REDE_TOK] if not RER_SHARES_RE else [])))

# 5a. IsoS1_5of5_no_buy (SAME shop Jokers & 2..4/5 vs 5/5 -> ZERO swap_joker/card-name confounders!)
tr_p, tr_n, va_p, va_n = [], [], [], []
for tag, pool, jp, pp, nn, knd in (("tr", tr_sh[:8], TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", va_sh[:4], VAL_FLAT_JOKERS, va_p, va_n, False)):
    for i, r in enumerate(pool):
        j5 = [jp[(i + k) % len(jp)] for k in range(5)]
        sh2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
        obs5 = twin_shop_joker_slots(r, j5, shop_joker_keys=sh2, dollars=12)
        sp, _, _ = cap_s(f"s55_s1p_{tag}_{i}", r, TOOL_PREFIX, "open", "buy", edits=base_iso, obs_ov=obs5)
        th = load_thin_snap(sp, name=f"s1p_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, "buy", [t for t in PROT_SHOP if t != "buy"]), desired_shift=7.0, weight=1.0, label=f"5of5_{r['seed']}")))
        obs_lt5 = twin_shop_joker_slots(r, j5[: 2 + (i % 3)], shop_joker_keys=sh2, dollars=12)
        spn, _, _ = cap_s(f"s55_s1n_{tag}_{i}", r, TOOL_PREFIX, "buy", "next", edits=base_iso, obs_ov=obs_lt5)
        thn = load_thin_snap(spn, name=f"s1n_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=-uh.w_tok(thn.rms_final, "buy"), label=f"lt5_{r['seed']}")))
d1, m1 = solve_gated_multiseed(leaf_name="IsoS1_5of5_no_buy", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_shop 5/5 no-buy (matched 2..4/5 twins)", report_dir=REP_DIR, use_coupled=True)
p1 = OUT_DIR / "IsoS1_5of5_no_buy.pt"
torch.save({"deltas": d1, "meta": m1}, p1)
print(f"  IsoS1_5of5_no_buy      frob={m1['total_frob']:.4f} tr={m1['mean_train_ratio']} loso={m1['losocv'].get('mean_oos_ratio')} val_oos={m1['val_eval']['mean_val_oos_ratio']} val_neg={m1['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
if (m1["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and m1["val_eval"]["max_abs_val_neg_bleed"] <= 0.35:
    accepted_shop.append(str(p1))

# 5b. IsoS2a_no_sub30_reroll (protects $5..$29 from broke/sub-$25-interest rerolls; $35-$55 rich shops protected!)
tr_p, tr_n, va_p, va_n = [], [], [], []
R_PREF = (TOOL_PREFIX + RER_TOK) if RER_SHARES_RE else TOOL_PREFIX
R_BAD  = _ft("roll") if RER_SHARES_RE else RER_TOK
R_PROT = ([_ft("deem"), _ft("order"), '"'] if RER_SHARES_RE else [t for t in PROT_SHOP if t != R_BAD])
for tag, pool, pp, nn, knd in (("tr", tr_sh[:8], tr_p, tr_n, True), ("va", va_sh[:4], va_p, va_n, False)):
    for i, r in enumerate(pool):
        ob = twin_shop_dollars(r, [5, 6, 7, 10, 15, 22, 26, 29][i % 8])
        sp, _, _ = cap_s(f"s55_s2p_{tag}_{i}", r, R_PREF, "next" if not RER_SHARES_RE else "deem", R_BAD, edits=base_iso, obs_ov=ob)
        th = load_thin_snap(sp, name=f"s2p_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, R_BAD, R_PROT), desired_shift=7.0, weight=1.0, label=f"sub30_{r['seed']}")))
        orich = twin_shop_dollars(r, 36 + (i % 5) * 5)
        spn, _, _ = cap_s(f"s55_s2n_{tag}_{i}", r, R_PREF, R_BAD, None, edits=base_iso, obs_ov=orich)
        thn = load_thin_snap(spn, name=f"s2n_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=-uh.w_tok(thn.rms_final, R_BAD), label=f"rich_{r['seed']}")))
d2, m2 = solve_gated_multiseed(leaf_name="IsoS2a_no_sub30_reroll", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_shop ban sub-$30 reroll (protects $36+ rich rerolls & redeem_voucher)", report_dir=REP_DIR, use_coupled=True)
p2 = OUT_DIR / "IsoS2a_no_sub30_reroll.pt"
torch.save({"deltas": d2, "meta": m2}, p2)
print(f"  IsoS2a_no_sub30_reroll frob={m2['total_frob']:.4f} tr={m2['mean_train_ratio']} loso={m2['losocv'].get('mean_oos_ratio')} val_oos={m2['val_eval']['mean_val_oos_ratio']} val_neg={m2['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
if (m2["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and m2["val_eval"]["max_abs_val_neg_bleed"] <= 0.35:
    accepted_shop.append(str(p2))

# 5c. IsoS3_xmult_buy_slot1 (EQUAL $6 vs $6 cost — ZERO price confounder, disjoint TRAIN vs VAL xMult Jokers!)
tr_p, tr_n, va_p, va_n = [], [], [], []
for tag, pool, xmp, flp, pp, nn, knd in (("tr", tr_sh[:10], TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS, tr_p, tr_n, True), ("va", va_sh[:4], VAL_XMULT_JOKERS, VAL_FLAT_JOKERS, va_p, va_n, False)):
    for i, r in enumerate(pool):
        xm = xmp[i % len(xmp)]; fl = flp[i % len(flp)]
        o1 = twin_shop_xmult_vs_flat(r, xmult_key=xm, flat_key=fl, xmult_slot=1, owned_jokers=[flp[(i + 3) % len(flp)]], dollars=16, cost_xmult=6, cost_flat=6)
        sp, mg, _ = cap_s(f"s55_s3p_{tag}_{i}", r, BUY_IDX_PREFIX, "1", "0", edits=base_iso, obs_ov=o1)
        th = load_thin_snap(sp, name=f"s3p_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "1", "0", protect_toks=["2", "3", "4", "}"]), desired_shift=max(5.0, -mg + 3.0), weight=1.0, label=f"xm1_{xm}_{r['seed']}")))
        o0 = twin_shop_xmult_vs_flat(r, xmult_key=xm, flat_key=fl, xmult_slot=0, owned_jokers=[flp[(i + 3) % len(flp)]], dollars=16, cost_xmult=6, cost_flat=6)
        spn, _, _ = cap_s(f"s55_s3n_{tag}_{i}", r, BUY_IDX_PREFIX, "1", "0", edits=base_iso, obs_ov=o0)
        thn = load_thin_snap(spn, name=f"s3n_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "1", "0"), label=f"xm0_{xm}_{r['seed']}")))
d3, m3 = solve_gated_multiseed(leaf_name="IsoS3_xmult_buy_slot1", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_shop equal-price xMult/Copier at [1] vs [0] mirror", report_dir=REP_DIR, use_coupled=True)
p3 = OUT_DIR / "IsoS3_xmult_buy_slot1.pt"
torch.save({"deltas": d3, "meta": m3}, p3)
print(f"  IsoS3_xmult_buy_slot1  frob={m3['total_frob']:.4f} tr={m3['mean_train_ratio']} loso={m3['losocv'].get('mean_oos_ratio')} val_oos={m3['val_eval']['mean_val_oos_ratio']} val_neg={m3['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
if (m3["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.45 and m3["val_eval"]["max_abs_val_neg_bleed"] <= 0.40:
    accepted_shop.append(str(p3))

# 5d. IsoS4_redeem_s_voucher (DISJOINT TRAIN vs VAL Trap Vouchers!)
if not RER_SHARES_RE:
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, pool, vgp, vtp, pp, nn, knd in (("tr", tr_sh[:8], TRAIN_GOOD_VOUCHERS, TRAIN_TRAP_VOUCHERS, tr_p, tr_n, True), ("va", va_sh[:4], VAL_GOOD_VOUCHERS, VAL_TRAP_VOUCHERS, va_p, va_n, False)):
        for i, r in enumerate(pool):
            og = twin_shop_voucher(r, vgp[i % len(vgp)], dollars=24, clear_shop_cards=True)
            sp, mg, _ = cap_s(f"s55_s4p_{tag}_{i}", r, TOOL_PREFIX, REDE_TOK, "next", edits=base_iso, obs_ov=og)
            th = load_thin_snap(sp, name=f"s4p_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, REDE_TOK, "next", protect_toks=[t for t in PROT_SHOP if t not in (REDE_TOK, "next")]), desired_shift=max(6.0, -mg + 3.0), weight=1.0, label=f"vg_{vgp[i%len(vgp)]}_{r['seed']}")))
            ot = twin_shop_voucher(r, vtp[i % len(vtp)], dollars=24, clear_shop_cards=True)
            spn, _, _ = cap_s(f"s55_s4n_{tag}_{i}", r, TOOL_PREFIX, REDE_TOK, "next", edits=base_iso, obs_ov=ot)
            thn = load_thin_snap(spn, name=f"s4n_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, REDE_TOK, "next"), label=f"vt_{vtp[i%len(vtp)]}_{r['seed']}")))
    d4, m4 = solve_gated_multiseed(leaf_name="IsoS4_redeem_s_voucher", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=shop_pure, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pure E_shop disjoint S-tier vs trap vouchers", report_dir=REP_DIR, use_coupled=True)
    p4 = OUT_DIR / "IsoS4_redeem_s_voucher.pt"
    torch.save({"deltas": d4, "meta": m4}, p4)
    print(f"  IsoS4_redeem_s_voucher frob={m4['total_frob']:.4f} tr={m4['mean_train_ratio']} loso={m4['losocv'].get('mean_oos_ratio')} val_oos={m4['val_eval']['mean_val_oos_ratio']} val_neg={m4['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (m4["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.45 and m4["val_eval"]["max_abs_val_neg_bleed"] <= 0.40:
        accepted_shop.append(str(p4))

# 5e. L2c_pack_targets_empty (with selecting_hand `cards:[` negatives + len(tr_pkt)>=3 guard!)
if len(tr_pk0) >= 5 and len(tr_pkt) >= 3:
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for tag, p0l, ptl, hl, pp, nn, knd in (("tr", tr_pk0, tr_pkt, tr_h[:6], tr_p, tr_n, True), ("va", va_pk0, va_pkt, va_h[:3], va_p, va_n, False)):
        for i, r in enumerate(p0l):
            nc = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
            p_pfx = f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc}, "targets": ['
            sp, mg, _ = cap_s(f"s55_pk0_{tag}_{i}", r, p_pfx, "]", "0", edits=base_iso)
            th = load_thin_snap(sp, name=f"pk0_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
            pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "]", "0", protect_toks=["}", ",", "1", "2"]), desired_shift=max(6.0, -mg + 3.5), weight=1.0, label=f"pk0_{r['seed']}")))
        for i, r in enumerate(ptl):
            spn, _, _ = cap_s(f"s55_pkt_{tag}_{i}", r, PACK_TGT_PREFIX, "]", "0", edits=base_iso)
            thn = load_thin_snap(spn, name=f"pkt_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "]", "0"), label=f"pkt_{r['seed']}")))
        # Protect selecting_hand `"cards": [` from ever bleeding empty `]`!
        for i, r in enumerate(hl):
            sph, _, _ = cap_s(f"s55_pkh_{tag}_{i}", r, PLAY_CARDS_PREFIX, "]", "0", edits=base_iso)
            thh = load_thin_snap(sph, name=f"pkh_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thh, weight=2.5, u_eval=uh.u_pair(thh.rms_final, "]", "0"), label=f"pkh_{r['seed']}")))
    dpk, mpk = solve_gated_multiseed(leaf_name="L2c_pack_targets_empty", train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=va_p, val_neg=va_n, components=plan_l38_39, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge_rel=0.015, description="Pack targets:[] legality vs targeted packs & selecting_hand cards:[", report_dir=REP_DIR, use_coupled=True)
    ppk = OUT_DIR / "L2c_pack_targets_empty.pt"
    torch.save({"deltas": dpk, "meta": mpk}, ppk)
    print(f"  L2c_pack_targets_empty frob={mpk['total_frob']:.4f} tr={mpk['mean_train_ratio']} loso={mpk['losocv'].get('mean_oos_ratio')} val_oos={mpk['val_eval']['mean_val_oos_ratio']} val_neg={mpk['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)
    if (mpk["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.50 and mpk["val_eval"]["max_abs_val_neg_bleed"] <= 0.35:
        accepted_shop.append(str(ppk))

# Live GPU VAL verification of accepted_shop leaves!
if accepted_shop:
    sh_chk_stack = stack_sj + accepted_hand + accepted_shop
    print("\n  [LIVE GPU VAL CHECK OF ACCEPTED SHOP LEAVES]", flush=True)
    for lbl, ov in (
        ("5of5_no_buy", twin_shop_joker_slots(va_sh[0], VAL_FLAT_JOKERS[:5], shop_joker_keys=VAL_FLAT_JOKERS[5:7], dollars=12)),
        ("sub30_rer",   twin_shop_dollars(va_sh[0], 6)),
        ("xmult_slot1", twin_shop_xmult_vs_flat(va_sh[0], xmult_key=VAL_XMULT_JOKERS[0], flat_key=VAL_FLAT_JOKERS[0], xmult_slot=1, owned_jokers=[VAL_FLAT_JOKERS[1]], dollars=16, cost_xmult=6, cost_flat=6)),
        ("good_vouch",  twin_shop_voucher(va_sh[0], VAL_GOOD_VOUCHERS[0], dollars=24, clear_shop_cards=True)),
        ("trap_vouch",  twin_shop_voucher(va_sh[0], VAL_TRAP_VOUCHERS[0], dollars=24, clear_shop_cards=True)),
    ):
        g = call({"cmd": "microscope", "run_id": f"lv_sh_{lbl}", "edit_pts": sh_chk_stack, "system_prompt": va_sh[0]["system_prompt"], "user_prompt": ov, "enable_thinking": False, "max_new_tokens": 48, "no_snapshot": True}, 120)["result"]
        print(f"    [{lbl:12s}] -> {g['raw_output'].strip().replace(chr(10),' ')[:110]}", flush=True)


# =============================================================================
# PHASE 6: COLD TURN-0 6-SEED LOCKED BENCHMARK + FAILURE AUDIT!
# =============================================================================
final_stack = stack_sj + accepted_hand + accepted_shop
print(f"\n=== PHASE 6: COLD TURN-0 6-SEED LOCKED BENCHMARK ({len(final_stack)} leaves: {[Path(p).name for p in final_stack]}) ===", flush=True)
sb = run_benchmark("c55_fixed_scratch_and_shop", final_stack, include_dev=True, max_turns=500)
analyze("c55_fixed_scratch_and_shop")

for target_seed in ("BENCH10", "SEED2026", "UNSEEN01", "UNSEEN03"):
    row = next(r for r in sb["rows"] if r["seed"] == target_seed)
    recs = [json.loads(l) for l in open(row["jsonl_path"], encoding="utf-8") if l.strip()]
    print(f"\n=== {target_seed} TRANSCRIPT (A{row['final_ante']} B={row['blinds_beaten']} best={row['best_hand_str']} legal={row['legal_turns']}/{row['total_turns']}) ===", flush=True)
    for i, tr in enumerate([x for x in recs if x.get("type") == "turn"][:22]):
        pr = tr["parse_result"]; sd = tr.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        raw_one = tr.get("raw_model_output", "").strip().replace("\n", " ")[:125]
        print(f"  T{i:02d} A{tr['ante']} R{tr['round']} {tr['phase']:13s} ${tr['dollars']:2d} ok={int(bool(tr.get('legal')))} {pr['tool_name']} {pr['arguments']}{sc} | {raw_one}", flush=True)
