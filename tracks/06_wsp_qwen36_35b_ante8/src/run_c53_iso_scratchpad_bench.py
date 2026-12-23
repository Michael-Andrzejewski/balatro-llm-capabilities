"""Cycle 53: Adversarially-Fixed Coupled Solver + Multi-Site Op 3C MoE Isolation + 10-Token `Best hand:` Scratchpad!

Integrates EVERY breakthrough & P0 math fix from Audits #1-#6:
  1. Uses FIXED `coupled_solver_35b.py` (symmetric `pos_w_sum` normalization, disjoint routed `nd`,
     damped energy-normalized `gamma_eff_c`, FP64 `P_eng` + Cholesky, scaled router ridge!).
  2. Rebuilds clean Layer-2 (`L2a1/2/3`, `L2b_card5_close_v3` on L38-39 only, round-robin seed dedup!).
  3. Binds multi-site cold (`eng_cnt==0`) MoE experts (`router_iso_v2.pt`):
     - `E_hand[35..39]` fires at `tok0=""`, `Best`, `Best hand: <clause>.`, `TOOL_PREFIX`, `CARDS_PREFIX`
     - `E_shop[35..39]` fires at `tok0=""`, `TOOL_PREFIX`, `SHOP_IDX_PREFIX`
     - Stays OUT on other phases and English!
  4. Compiles 10-token native poker scratchpad STRICTLY INSIDE `E_hand[35..39]` (+ L38-39 shared):
     - `S1a_tok0_best`: at `tok0` on `selecting_hand`, emit `'Best'` over `'<tool_call>'`
     - `S1b_best_to_hand`: after `'Best'`, emit `' hand'` over `':'` (gives `Best hand:` = 4/8 exact, 7/8 non-0!)
     - `S2_clause_to_tc`: right after first sentence `'.'` of `Best hand: ... .`, emit `'\n'` -> `'<tool_call>'`!
       (Two clean tiny steps: at `cl` emit `'\n'` or `'<tool_call>'` directly — let's check live what token follows `'.'`!)
  5. Live VAL end-to-end verification + `ENG_LEAK=False` + COLD TURN-0 6-SEED LOCKED BENCHMARK!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch

from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.coupled_solver_35b import solve_router_gate_row
from src.eval_locked_suite import run_benchmark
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

CACHE_DIR = Path("/content/wsp_work/cache")
CKPT_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
REP_DIR = Path("/content/wsp_work/reports/clean_v3")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'
CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
SHOP_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '
TARGET_LAYERS = [35, 36, 37, 38, 39]

uh = Qwen36UnembedHelper()
ns_v2_path = CACHE_DIR / "eng_nullspace_35b_v2.pt"
ns_cache = torch.load(ns_v2_path if ns_v2_path.exists() else (CACHE_DIR / "eng_nullspace_35b.pt"), map_location="cpu", weights_only=False)
U_dict = ns_cache["U"]

nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]

plan_dense = dense_general_plan(include_attn=True, include_gdn=True, include_shared=True, include_universal_routed=False)
plan_l38_39 = [
    ("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"),
    ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
    ("gdn",    38, "model.layers.38.linear_attn.out_proj.weight"),
    ("attn",   39, "model.layers.39.self_attn.o_proj.weight"),
]

def _ft(t: str) -> str:
    return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])


PROT_RAW = ["select", "skip", "play", "discard", "disc", "sort", "buy", "open", "redeem", "next", "sell", "pick", "use", "swap", "re", "rer", "<|im_end|>"]
PROT_ALL = list(dict.fromkeys(_ft(t) for t in PROT_RAW))


def cut_first_clause(txt: str) -> str:
    m = re.search(r"[\.\n]", txt[14:])
    if m:
        return txt[: 14 + m.start() + 1].strip()
    return txt[:65].strip()


def cap_snap(run_id: str, rec: dict, prefix: str, tgt: str, foil: str | None = None, edits: list[str] | None = None) -> tuple[str, float, dict]:
    req: dict[str, Any] = {
        "cmd": "microscope", "run_id": run_id, "edit_pts": edits or [],
        "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": prefix, "target_tok": tgt,
    }
    if foil is not None:
        req["foil_tok"] = foil
    r = call(req, 120)["result"]
    assert r.get("snap_path"), f"Missing snap_path for {run_id}"
    return str(r["snap_path"]), float(r["margin"]), r


print("=== 1. HARVEST DISJOINT TRAIN (TRN001..TRN020) & VAL (VAL001..VAL008) ===", flush=True)
trn_b = harvest_seed_states(TRAIN_SEEDS[:20], max_steps_per_seed=24)
val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)

tr_blind = round_robin_by_seed(trn_b["blind_select"], 8)
va_blind = round_robin_by_seed(val_b["blind_select"], 4)
tr_hand_all = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_weak_has_discards"] + trn_b["hand_strong_in_first5"], 14)
va_hand_all = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_weak_has_discards"] + val_b["hand_strong_in_first5"], 6)
tr_shop_all = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10)
va_shop_all = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)

print(f"  Round-robin seeds: blind={len({r['seed'] for r in tr_blind})}, hand={len({r['seed'] for r in tr_hand_all})}, shop={len({r['seed'] for r in tr_shop_all})}", flush=True)

print("\n=== 2. CLEAN FIXED COUPLED LAYER-2 (L2a1/2/3 + L2b_v3 on L38-39 ONLY!) ===", flush=True)
tr_ph = {
    "blind": [(r["seed"], load_thin_snap(cap_snap(f"c53_trb_{i}", r, TOOL_PREFIX, "select", "blind")[0], name=f"trb_{i}", keep_nondec=True, nondec_cap=16)) for i, r in enumerate(tr_blind[:8])],
    "hand":  [(r["seed"], load_thin_snap(cap_snap(f"c53_trh_{i}", r, TOOL_PREFIX, "play", "select")[0], name=f"trh_{i}", keep_nondec=True, nondec_cap=16)) for i, r in enumerate(tr_hand_all[:8])],
    "shop":  [(r["seed"], load_thin_snap(cap_snap(f"c53_trs_{i}", r, TOOL_PREFIX, "buy", "shop")[0], name=f"trs_{i}", keep_nondec=True, nondec_cap=16)) for i, r in enumerate(tr_shop_all[:8])],
}
va_ph = {
    "blind": [(r["seed"], load_thin_snap(cap_snap(f"c53_vab_{i}", r, TOOL_PREFIX, "select", "blind")[0], name=f"vab_{i}", keep_nondec=False)) for i, r in enumerate(va_blind[:4])],
    "hand":  [(r["seed"], load_thin_snap(cap_snap(f"c53_vah_{i}", r, TOOL_PREFIX, "play", "select")[0], name=f"vah_{i}", keep_nondec=False)) for i, r in enumerate(va_hand_all[:4])],
    "shop":  [(r["seed"], load_thin_snap(cap_snap(f"c53_vas_{i}", r, TOOL_PREFIX, "buy", "shop")[0], name=f"vas_{i}", keep_nondec=False)) for i, r in enumerate(va_shop_all[:4])],
}

l2a_paths = []
for lname, pk, bad_tok, neg_ks, sh in (
    ("L2a1_ban_blind",  "blind", "blind",  ("hand", "shop"), 7.0),
    ("L2a2_ban_select", "hand",  "select", ("blind", "shop"), 7.0),
    ("L2a3_ban_shop",   "shop",  "shop",   ("blind", "hand"), 7.0),
):
    prot = [t for t in PROT_ALL if t != bad_tok]
    tr_p = [SeedTaggedPos(sd, PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, bad_tok, prot), desired_shift=sh, weight=1.0, label=f"{lname}_{sd}")) for sd, th in tr_ph[pk]]
    va_p = [SeedTaggedPos(sd, PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, bad_tok, prot), desired_shift=sh, weight=1.0, label=f"{lname}_{sd}")) for sd, th in va_ph[pk]]
    tr_n = [SeedTaggedNeg(sd, NegConstraint(th, weight=2.0, u_eval=-uh.w_tok(th.rms_final, bad_tok), label=f"n_{nk}_{sd}")) for nk in neg_ks for sd, th in tr_ph[nk]] + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.25, label=et.name)) for et in eng_thins]
    va_n = [SeedTaggedNeg(sd, NegConstraint(th, weight=2.0, u_eval=-uh.w_tok(th.rms_final, bad_tok), label=f"vn_{nk}_{sd}")) for nk in neg_ks for sd, th in va_ph[nk]]
    d, m = solve_gated_multiseed(leaf_name=lname, train_pos=tr_p, train_neg=tr_n, val_pos=va_p, val_neg=va_n, components=plan_dense, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description=f"Fixed coupled {lname}", report_dir=REP_DIR, use_coupled=True)
    p = CKPT_DIR / f"{lname}.pt"
    torch.save({"deltas": d, "meta": m}, p)
    l2a_paths.append(str(p))
    print(f"  {p.name:24s} frob={m['total_frob']:.4f} loso={m['losocv'].get('mean_oos_ratio')} val_oos={m['val_eval']['mean_val_oos_ratio']} val_neg={m['val_eval']['max_abs_val_neg_bleed']:.4f} max_shf={m.get('max_shift_frac')}", flush=True)

# L2b_card5_close_v3 captured ON TOP OF l2a_paths, L38-39 only, minimal exact (k=5 vs k<=4) twins across 12 distinct seeds!
K5_PAIRS = [
    ("play_hand", "0, 1, 2, 3, 4", "0, 1, 2, 3"),
    ("discard",   "0, 1, 2, 3, 4", "0, 1, 2"),
    ("discard",   "0, 3, 4, 5, 6", "0, 3, 4, 5"),
    ("play_hand", "1, 2, 4, 5, 7", "1, 2, 4"),
    ("discard",   "2, 3, 4, 5, 6", "2, 3, 4, 5"),
    ("play_hand", "0, 2, 3, 5, 7", "0, 2, 3"),
    ("discard",   "1, 3, 4, 6, 7", "1, 3, 4"),
    ("play_hand", "2, 4, 5, 6, 7", "2, 4"),
]
k5_tr_p, k5_tr_n, k5_va_p, k5_va_n = [], [], [], []
for tag, pool, pp, nn, keep_nd in (("tr", tr_hand_all[:12], k5_tr_p, k5_tr_n, True), ("va", va_hand_all[:6], k5_va_p, k5_va_n, False)):
    for i, rec in enumerate(pool):
        tool, s5, s4 = K5_PAIRS[i % len(K5_PAIRS)]
        sp5, mg5, _ = cap_snap(f"c53_{tag}_k5_{i}", rec, f'<tool_call>\n{{"name": "{tool}", "arguments": {{"cards": [{s5}', "]", ",", edits=l2a_paths)
        th5 = load_thin_snap(sp5, name=f"k5_{tag}_{i}", keep_nondec=keep_nd, nondec_cap=16)
        v, u = uh.v_orth_pair(th5.rms_final, "]", ",", protect_toks=["0","1","2","3","4","5","6","7","}"])
        pp.append(SeedTaggedPos(rec["seed"], PosConstraint(th5, v, u, desired_shift=max(7.0, -mg5 + 4.5), weight=1.0, label=f"k5_{i}_{rec['seed']}")))
        sp4, _, _ = cap_snap(f"c53_{tag}_k4_{i}", rec, f'<tool_call>\n{{"name": "{tool}", "arguments": {{"cards": [{s4}', "]", ",", edits=l2a_paths)
        th4 = load_thin_snap(sp4, name=f"k4_{tag}_{i}", keep_nondec=keep_nd, nondec_cap=16)
        nn.append(SeedTaggedNeg(rec["seed"], NegConstraint(th4, weight=2.0, u_eval=uh.u_pair(th4.rms_final, "]", ","), label=f"k4_{i}_{rec['seed']}")))

d_k5, m_k5 = solve_gated_multiseed(leaf_name="L2b_card5_close_v3", train_pos=k5_tr_p, train_neg=k5_tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.25, label=et.name)) for et in eng_thins], val_pos=k5_va_p, val_neg=k5_va_n, components=plan_l38_39, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Fixed coupled L38-39 minimal-twin k=5 close", report_dir=REP_DIR, use_coupled=True)
p_k5 = CKPT_DIR / "L2b_card5_close_v3.pt"
torch.save({"deltas": d_k5, "meta": m_k5}, p_k5)
l2_paths = l2a_paths + [str(p_k5)]
print(f"  {p_k5.name:24s} frob={m_k5['total_frob']:.4f} loso={m_k5['losocv'].get('mean_oos_ratio')} val_oos={m_k5['val_eval']['mean_val_oos_ratio']} val_neg={m_k5['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

# Live check k=5 non-contiguous & k=3!
rv0 = va_hand_all[0]
m5_live = call({"cmd":"microscope","run_id":"c53_lk5","edit_pts":l2_paths,"system_prompt":rv0["system_prompt"],"user_prompt":rv0["obs"],"enable_thinking":False,"probe_prefix":'<tool_call>\n{"name": "discard", "arguments": {"cards": [0, 3, 4, 5, 6',"target_tok":"]","foil_tok":",","skip_gen":True,"no_snapshot":True},120)["result"]["margin"]
m3_live = call({"cmd":"microscope","run_id":"c53_lk3","edit_pts":l2_paths,"system_prompt":rv0["system_prompt"],"user_prompt":rv0["obs"],"enable_thinking":False,"probe_prefix":'<tool_call>\n{"name": "play_hand", "arguments": {"cards": [0, 1, 2',"target_tok":"]","foil_tok":",","skip_gen":True,"no_snapshot":True},120)["result"]["margin"]
print(f"  [LIVE VAL L2b_v3] k=5 noncontig={m5_live:+.3f} (expect >+1) | k=3 safe={m3_live:+.3f} (expect <-4)", flush=True)

print("\n=== 3. MULTI-SITE OP 3C HARDWARE PHASE-ISOLATED COLD EXPERTS (E_hand @ tok0/Best/clause/tool/cards!) ===", flush=True)
# Generate natural 1-clause `Best hand: ... .` completions on TRN & VAL hands first!
tr_clauses, va_clauses = [], []
for tag, pool, dst in (("tr", tr_hand_all[:10], tr_clauses), ("va", va_hand_all[:5], va_clauses)):
    for i, r in enumerate(pool):
        g = call({"cmd":"microscope","run_id":f"c53_clg_{tag}_{i}","edit_pts":l2_paths,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"force_prefix":"Best hand:","max_new_tokens":24,"no_snapshot":True},120)["result"]
        dst.append((r, cut_first_clause(g["raw_output"])))
print(f"  Sample TRN clause: {tr_clauses[0][1]!r} | VAL clause: {va_clauses[0][1]!r}", flush=True)

def _cap_r(run_id: str, rec: dict, prefix: str) -> dict:
    sp, _, _ = cap_snap(run_id, rec, prefix, "Best" if prefix == "" else "<tool_call>", edits=l2_paths)
    sn = torch.load(sp, map_location="cpu", weights_only=False)
    return {"h": {int(k): v.float() for k, v in sn["h_mlp_in_dec"].items()}, "z": {int(k): v.float() for k, v in sn["router_logits_dec"].items()}}

# Collect router activations across ALL selecting_hand sites (tok0, Best, clause_end, TOOL_PREFIX) vs blind+shop!
r_tr_hand = (
    [_cap_r(f"r_th_t0_{i}", r, "") for i, (r, _) in enumerate(tr_clauses[:8])] +
    [_cap_r(f"r_th_bs_{i}", r, "Best") for i, (r, _) in enumerate(tr_clauses[:6])] +
    [_cap_r(f"r_th_cl_{i}", r, cl) for i, (r, cl) in enumerate(tr_clauses[:8])] +
    [_cap_r(f"r_th_tp_{i}", r, TOOL_PREFIX) for i, (r, _) in enumerate(tr_clauses[:6])]
)
r_tr_other = (
    [_cap_r(f"r_tb_t0_{i}", r, "") for i, r in enumerate(tr_blind[:6])] +
    [_cap_r(f"r_tb_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(tr_blind[:4])] +
    [_cap_r(f"r_ts_t0_{i}", r, "") for i, r in enumerate(tr_shop_all[:6])] +
    [_cap_r(f"r_ts_tp_{i}", r, TOOL_PREFIX) for i, r in enumerate(tr_shop_all[:4])]
)
r_va_hand = (
    [_cap_r(f"r_vh_t0_{i}", r, "") for i, (r, _) in enumerate(va_clauses[:4])] +
    [_cap_r(f"r_vh_cl_{i}", r, cl) for i, (r, cl) in enumerate(va_clauses[:4])]
)
r_va_other = (
    [_cap_r(f"r_vb_t0_{i}", r, "") for i, r in enumerate(va_blind[:3])] +
    [_cap_r(f"r_vs_t0_{i}", r, "") for i, r in enumerate(va_shop_all[:3])]
)

cold_map = find_cold_experts(ns_cache, TARGET_LAYERS)
e_hand_map: dict[int, int] = {}
router_deltas: dict[str, torch.Tensor] = {}
for li in TARGET_LAYERS:
    best_e = max(cold_map[li], key=lambda e: sum(float(s["z"][li][e].item()) for s in r_tr_hand) / len(r_tr_hand))
    e_hand_map[li] = best_e
    pos_h = [s["h"][li] for s in r_tr_hand]
    pos_sh = [max(1.5, float(torch.topk(s["z"][li], k=4).values[-1].item() - s["z"][li][best_e].item()) + 0.6) for s in r_tr_hand]
    neg_h = [s["h"][li] for s in r_tr_other]
    dw, rm = solve_router_gate_row(layer_idx=li, expert_idx=best_e, pos_h=pos_h, pos_shifts=pos_sh, neg_h=neg_h, U_router_eng=U_dict.get(f"model.layers.{li}.mlp.gate.weight"), lam_pos=16.0, lam_neg=400.0, lam_ridge_rel=0.02)
    vp_hit = sum(1 for s in r_va_hand if best_e in torch.topk(s["z"][li] + torch.eye(256)[best_e] * float(torch.dot(dw, s["h"][li])), k=8).indices.tolist())
    vn_hit = sum(1 for s in r_va_other if best_e in torch.topk(s["z"][li] + torch.eye(256)[best_e] * float(torch.dot(dw, s["h"][li])), k=8).indices.tolist())
    router_deltas[f"model.layers.{li}.mlp.gate.row.{best_e}"] = dw.to(torch.float16)
    print(f"  [E_hand L{li} E{best_e:3d}] norm={rm['row_norm']:.4f} val_pos_top8={vp_hit}/{len(r_va_hand)} val_other_top8={vn_hit}/{len(r_va_other)} max_neg={rm['max_neg_bleed']:.4f}", flush=True)

p_router = CKPT_DIR / "router_iso_ehand_v2.pt"
torch.save({"deltas": router_deltas, "meta": {"e_hand": e_hand_map}}, p_router)
base_iso = l2_paths + [str(p_router)]

# Component plan strictly inside E_hand[35..39] + L38-39 shared!
hand_iso_comps = [("routed", (li, e_hand_map[li]), f"model.layers.{li}.mlp.experts.down_proj.{e_hand_map[li]}") for li in TARGET_LAYERS]
hand_iso_comps += [
    ("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"),
    ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
]

print("\n=== 4. COMPILE 10-TOKEN `Best hand: <hand>.\n<tool_call>` SCRATCHPAD INSIDE E_hand ===", flush=True)
# Step 4a: S1a_tok0_best (`Best` > `<tool_call>` at tok0 on selecting_hand; blind+shop+eng protected!)
p1_tr, n1_tr, p1_va, n1_va = [], [], [], []
for i, (r, _) in enumerate(tr_clauses[:10]):
    sp, mg, _ = cap_snap(f"s1a_trp_{i}", r, "", "Best", "<tool_call>", edits=base_iso)
    th = load_thin_snap(sp, name=f"s1a_p_{i}", keep_nondec=True, nondec_cap=16)
    p1_tr.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "Best", "<tool_call>"), desired_shift=max(6.5, -mg + 3.5), weight=1.0, label=f"t0_h_{r['seed']}")))
for tag_n, pool_n in (("bl", tr_blind[:6]), ("sh", tr_shop_all[:6])):
    for i, r in enumerate(pool_n):
        sp, _, _ = cap_snap(f"s1a_trn_{tag_n}_{i}", r, "", "Best", "<tool_call>", edits=base_iso)
        th = load_thin_snap(sp, name=f"s1a_n_{tag_n}_{i}", keep_nondec=True, nondec_cap=16)
        n1_tr.append(SeedTaggedNeg(r["seed"], NegConstraint(th, weight=2.0, u_eval=uh.u_pair(th.rms_final, "Best", "<tool_call>"), label=f"t0_{tag_n}_{r['seed']}")))
for i, (r, _) in enumerate(va_clauses[:5]):
    sp, mg, _ = cap_snap(f"s1a_vap_{i}", r, "", "Best", "<tool_call>", edits=base_iso)
    th = load_thin_snap(sp, name=f"s1a_vp_{i}", keep_nondec=False)
    p1_va.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "Best", "<tool_call>"), desired_shift=max(6.5, -mg + 3.5), weight=1.0, label=f"vt0_h_{r['seed']}")))
for tag_n, pool_n in (("bl", va_blind[:3]), ("sh", va_shop_all[:3])):
    for i, r in enumerate(pool_n):
        sp, _, _ = cap_snap(f"s1a_van_{tag_n}_{i}", r, "", "Best", "<tool_call>", edits=base_iso)
        th = load_thin_snap(sp, name=f"s1a_vn_{tag_n}_{i}", keep_nondec=False)
        n1_va.append(SeedTaggedNeg(r["seed"], NegConstraint(th, weight=2.0, u_eval=uh.u_pair(th.rms_final, "Best", "<tool_call>"), label=f"vt0_{tag_n}_{r['seed']}")))

ds1a, ms1a = solve_gated_multiseed(leaf_name="S1a_tok0_best", train_pos=p1_tr, train_neg=n1_tr + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins], val_pos=p1_va, val_neg=n1_va, components=hand_iso_comps, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Phase-isolated E_hand tok0 Best > <tool_call>", report_dir=REP_DIR, use_coupled=True)
p_s1a = CKPT_DIR / "S1a_tok0_best.pt"
torch.save({"deltas": ds1a, "meta": ms1a}, p_s1a)
print(f"  S1a_tok0_best    frob={ms1a['total_frob']:.4f} loso={ms1a['losocv'].get('mean_oos_ratio')} val_oos={ms1a['val_eval']['mean_val_oos_ratio']} val_neg={ms1a['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

# Step 4b: S1b_best_hand (` hand` > `:` right after `Best` on selecting_hand!)
p1b_tr, n1b_tr, p1b_va, n1b_va = [], [], [], []
for i, (r, _) in enumerate(tr_clauses[:10]):
    sp, mg, _ = cap_snap(f"s1b_trp_{i}", r, "Best", " hand", ":", edits=base_iso + [str(p_s1a)])
    th = load_thin_snap(sp, name=f"s1b_p_{i}", keep_nondec=True, nondec_cap=16)
    p1b_tr.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, " hand", ":"), desired_shift=max(5.5, -mg + 3.0), weight=1.0, label=f"bh_{r['seed']}")))
for i, (r, _) in enumerate(va_clauses[:5]):
    sp, mg, _ = cap_snap(f"s1b_vap_{i}", r, "Best", " hand", ":", edits=base_iso + [str(p_s1a)])
    th = load_thin_snap(sp, name=f"s1b_vp_{i}", keep_nondec=False)
    p1b_va.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, " hand", ":"), desired_shift=max(5.5, -mg + 3.0), weight=1.0, label=f"vbh_{r['seed']}")))
ds1b, ms1b = solve_gated_multiseed(leaf_name="S1b_best_hand", train_pos=p1b_tr, train_neg=[SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins], val_pos=p1b_va, val_neg=[], components=hand_iso_comps, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Phase-isolated E_hand 'Best' -> ' hand'", report_dir=REP_DIR, use_coupled=True)
p_s1b = CKPT_DIR / "S1b_best_hand.pt"
torch.save({"deltas": ds1b, "meta": ms1b}, p_s1b)
print(f"  S1b_best_hand    frob={ms1b['total_frob']:.4f} loso={ms1b['losocv'].get('mean_oos_ratio')} val_oos={ms1b['val_eval']['mean_val_oos_ratio']}", flush=True)

# Step 4c: S2_clause_to_tc (right after 1st clause `Best hand: ... .`, emit `<tool_call>` directly! Protect mid-clause & eng!)
base_s1 = base_iso + [str(p_s1a), str(p_s1b)]
p2_tr, n2_tr, p2_va, n2_va = [], [], [], []
S2_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", " hand", ":", "Pair", "Two", "Three", "Four", "Full", "Flush", "Straight", "High", "(", "[", "0", "1", "2", "3", "4", "5", "6", "7"]))
for tag, cls_list, pp, nn, keep_nd in (("tr", tr_clauses[:10], p2_tr, n2_tr, True), ("va", va_clauses[:5], p2_va, n2_va, False)):
    for i, (r, cl) in enumerate(cls_list):
        sp, mg, _ = cap_snap(f"s2_p_{tag}_{i}", r, cl, "<tool_call>", edits=base_s1)
        th = load_thin_snap(sp, name=f"s2_p_{tag}_{i}", keep_nondec=keep_nd, nondec_cap=16)
        v, u = uh.v_orth_pure_pos(th.rms_final, "<tool_call>", S2_PROT)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(8.0, -mg + 4.0), weight=1.0, label=f"cl_tc_{r['seed']}")))
        # Mid-clause negative: protect naming the hand & cards before `.`!
        mid = cl[: max(12, len(cl) // 2)]
        spn, _, _ = cap_snap(f"s2_n_{tag}_{i}", r, mid, "<tool_call>", edits=base_s1)
        thn = load_thin_snap(spn, name=f"s2_n_{tag}_{i}", keep_nondec=keep_nd, nondec_cap=12)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.w_tok(thn.rms_final, "<tool_call>"), label=f"mid_{r['seed']}")))
        # Also protect `Best hand:` itself!
        spn2, _, _ = cap_snap(f"s2_n2_{tag}_{i}", r, "Best hand:", "<tool_call>", edits=base_s1)
        thn2 = load_thin_snap(spn2, name=f"s2_n2_{tag}_{i}", keep_nondec=keep_nd, nondec_cap=12)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn2, weight=2.5, u_eval=uh.w_tok(thn2.rms_final, "<tool_call>"), label=f"bh_neg_{r['seed']}")))

ds2, ms2 = solve_gated_multiseed(leaf_name="S2_clause_to_tc", train_pos=p2_tr, train_neg=n2_tr + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.4, label=et.name)) for et in eng_thins], val_pos=p2_va, val_neg=n2_va, components=hand_iso_comps, ns_cache=ns_cache, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Phase-isolated E_hand post-clause <tool_call> closer", report_dir=REP_DIR, use_coupled=True)
p_s2 = CKPT_DIR / "S2_clause_to_tc.pt"
torch.save({"deltas": ds2, "meta": ms2}, p_s2)
print(f"  S2_clause_to_tc  frob={ms2['total_frob']:.4f} loso={ms2['losocv'].get('mean_oos_ratio')} val_oos={ms2['val_eval']['mean_val_oos_ratio']} val_neg={ms2['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

scratch_stack = base_s1 + [str(p_s2)]

print("\n=== 5. LIVE HELD-OUT VAL END-TO-END CHECK (selecting_hand + blind_select + shop + ENG!) ===", flush=True)
for i, (r, _) in enumerate(va_clauses[:4]):
    res = call({"cmd":"microscope","run_id":f"c53_vh_{i}","edit_pts":scratch_stack,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"max_new_tokens":80,"no_snapshot":True},120)["result"]
    print(f"  [VAL HAND {r['seed']}] {r['best_kind']:14s} {r['best_indices']} -> {res['raw_output'].strip().replace(chr(10),' ')[:150]}", flush=True)
for tag_o, rec_o in (("VAL_BLIND", va_blind[0]), ("VAL_SHOP", va_shop_all[0])):
    res = call({"cmd":"microscope","run_id":f"c53_{tag_o}","edit_pts":scratch_stack,"system_prompt":rec_o["system_prompt"],"user_prompt":rec_o["obs"],"enable_thinking":False,"max_new_tokens":48,"no_snapshot":True},120)["result"]
    print(f"  [{tag_o:9s}] -> {res['raw_output'].strip().replace(chr(10),' ')[:120]}", flush=True)
eng = call({"cmd":"english_control","edit_pts":scratch_stack,"max_new_tokens":64},180)["result"]
print(f"  [ENG_CTRL] leak={eng['leak']} out0={eng['outputs'][0]['output'][:90]!r}", flush=True)

print("\n=== 6. COLD TURN-0 6-SEED LOCKED BENCHMARK: c53_best_hand_scratch ===", flush=True)
sb = run_benchmark("c53_best_hand_scratch", scratch_stack, include_dev=True, max_turns=450)

# Print BENCH10 + SEED2026 compact transcripts so we see every move!
for target_seed in ("BENCH10", "SEED2026"):
    row = next(r for r in sb["rows"] if r["seed"] == target_seed)
    recs = [json.loads(l) for l in open(row["jsonl_path"], encoding="utf-8") if l.strip()]
    print(f"\n=== {target_seed} TRANSCRIPT (A{row['final_ante']} B={row['blinds_beaten']} best={row['best_hand_str']} legal={row['legal_turns']}/{row['total_turns']}) ===", flush=True)
    for i, tr in enumerate([x for x in recs if x.get("type") == "turn"][:25]):
        pr = tr["parse_result"]; sd = tr.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        raw_one = tr.get("raw_model_output", "").strip().replace("\n", " ")[:110]
        print(f"  T{i:02d} A{tr['ante']} R{tr['round']} {tr['phase']:13s} ${tr['dollars']:2d} ok={int(bool(tr.get('legal')))} {pr['tool_name']} {pr['arguments']}{sc} | {raw_one}", flush=True)
