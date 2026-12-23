"""Cycle 50: Coupled Block-Gram Multi-Seed Hand-Play Stack + 6-Seed Cold Locked Benchmark.

Trains STRICTLY on disjoint TRAIN seeds (`TRN001..TRN025`), validates on `VAL001..VAL008`,
and runs a 100% COLD Turn-0 ablation across ALL 6 LOCKED TEST seeds
(`BENCH10`, `SEED2026`, `UNSEEN01`, `UNSEEN02`, `UNSEEN03`, `UNSEEN04`) + `BENCHMRK` + `ENG_LEAK`:
  1. `c50_l2_only`:          Clean coupled L2 schema (`L2a1/2/3 + L2b_v2`)
  2. `c50_l2_debias0`:       + Coupled `L4_debias_card0` (orth_neg_ban '0' when [0] not in best hand)
  3. `c50_l2_debias0_sort`:  + Coupled `L4_sort_suit_for_flush` (0-cost sort_hand(suit) on scattered Flush)
  4. `c50_l2_full_hand`:     + Coupled `L4_weak_hand_discard` (if VAL bleed < 1.5 and live VAL passes!)
Also prints full turn-by-turn transcript of `BENCH10` for the winning config so we see EVERY new shop/ante!
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.call_worker import call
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
from src.state_harvester import harvest_seed_states

CKPT_DIR = Path("/content/wsp_work/checkpoints/clean_v2")
REPORT_DIR = Path("/content/wsp_work/reports/clean_v2")
CACHE_DIR = Path("/content/wsp_work/cache")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

uh = Qwen36UnembedHelper()
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]
# Dense 100%-firing late plan (L31/35/39 attn + L36-38 gdn + L35-39 shared) with Coupled Block-Gram!
plan_dense = dense_general_plan(include_attn=True, include_gdn=True, include_shared=True, include_universal_routed=False)
# For exact next-token legality/digit rules (less Hydra attenuation): L37-39 shared + L38 gdn + L39 attn
plan_late_tight = [
    ("shared", 37, "model.layers.37.mlp.shared_expert.down_proj.weight"),
    ("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"),
    ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
    ("gdn",    37, "model.layers.37.linear_attn.out_proj.weight"),
    ("gdn",    38, "model.layers.38.linear_attn.out_proj.weight"),
    ("attn",   39, "model.layers.39.self_attn.o_proj.weight"),
]

TOOL_PREFIX = '<tool_call>\n{"name": "'
CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
PROT_RAW = ["select", "skip", "play", "discard", "disc", "sort", "buy", "open", "redeem", "next", "sell", "pick", "use", "swap", "re", "rer", "<|im_end|>"]
PROT_ALL = list(dict.fromkeys(
    t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])
    for t in PROT_RAW
))

print("=== 1. HARVEST DISJOINT TRAIN (TRN001..TRN018) & VAL (VAL001..VAL006) ===", flush=True)
trn_b = harvest_seed_states(TRAIN_SEEDS[:18], max_steps_per_seed=24)
val_b = harvest_seed_states(VAL_SEEDS[:6], max_steps_per_seed=24)


def cap_p(run_id: str, rec: dict, prefix: str, tgt: str, foil: str, edits: list[str] | None = None, obs_ov: str | None = None):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edits or [],
        "system_prompt": rec["system_prompt"], "user_prompt": obs_ov or rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": prefix, "target_tok": tgt, "foil_tok": foil,
    }, 120)["result"]
    assert r.get("snap_path"), f"Missing snap_path for {run_id}"
    return str(r["snap_path"]), float(r["margin"])


print("\n=== 2. COUPLED LAYER-2 SCHEMA LEAVES (L2a1/2/3 + L2b_v2) ===", flush=True)
def _cap_ph(buckets, tag, n_each):
    out = {"blind": [], "hand": [], "shop": []}
    for key, pool, tgt, foil in (
        ("blind", buckets["blind_select"], "select", "blind"),
        ("hand",  buckets["hand_strong_not_first5"] + buckets["hand_weak_has_discards"], "play", "select"),
        ("shop",  buckets["shop_buyable_joker"] + buckets["shop_buffoon_open"] + buckets["shop_broke_next"], "buy", "shop"),
    ):
        seen = set()
        for rec in pool:
            if rec["seed"] in seen: continue
            seen.add(rec["seed"])
            sp, _ = cap_p(f"c50_{tag}_{key}_{rec['seed']}", rec, TOOL_PREFIX, tgt, foil)
            out[key].append((rec["seed"], load_thin_snap(sp, name=f"{key}_{rec['seed']}", keep_nondec=True, nondec_cap=20)))
            if len(seen) >= n_each: break
    return out

trn_ph = _cap_ph(trn_b, "tr", 6)
val_ph = _cap_ph(val_b, "va", 3)

l2_paths = []
for lname, p_key, bad_tok, neg_keys, sh in (
    ("L2a1_ban_blind",  "blind", "blind",  ("hand", "shop"), 7.5),
    ("L2a2_ban_select", "hand",  "select", ("blind", "shop"), 7.0),
    ("L2a3_ban_shop",   "shop",  "shop",   ("blind", "hand"), 7.0),
):
    prot = [t for t in PROT_ALL if t != bad_tok]
    tr_p = [SeedTaggedPos(sd, PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, bad_tok, prot), desired_shift=sh, weight=1.0, label=f"{lname}_{sd}")) for sd, th in trn_ph[p_key]]
    va_p = [SeedTaggedPos(sd, PosConstraint(th, *uh.v_orth_neg_ban(th.rms_final, bad_tok, prot), desired_shift=sh, weight=1.0, label=f"{lname}_{sd}")) for sd, th in val_ph[p_key]]
    tr_n = [SeedTaggedNeg(sd, NegConstraint(th, weight=1.5, u_eval=-uh.w_tok(th.rms_final, bad_tok), label=f"n_{nk}_{sd}")) for nk in neg_keys for sd, th in trn_ph[nk]] + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins]
    va_n = [SeedTaggedNeg(sd, NegConstraint(th, weight=1.5, u_eval=-uh.w_tok(th.rms_final, bad_tok), label=f"vn_{nk}_{sd}")) for nk in neg_keys for sd, th in val_ph[nk]]
    d, m = solve_gated_multiseed(leaf_name=lname, train_pos=tr_p, train_neg=tr_n, val_pos=va_p, val_neg=va_n, components=plan_dense, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description=f"Coupled {lname}", report_dir=REPORT_DIR, use_coupled=True)
    p = CKPT_DIR / f"{lname}.pt"
    torch.save({"deltas": d, "meta": m}, p)
    l2_paths.append(str(p))
    print(f"  {p.name:26s} frob={m['total_frob']:.4f} losocv={m['losocv'].get('mean_oos_ratio')} val_oos={m['val_eval']['mean_val_oos_ratio']} val_neg={m['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

# L2b_card5_close_v2 using plan_late_tight (minimal Hydra attenuation!) + desired_shift = max(7.5, -mg + 5.5)
K5 = [("play_hand","0, 1, 2, 3, 4"),("discard","0, 1, 2, 3, 4"),("discard","0, 3, 4, 5, 6"),("play_hand","1, 2, 4, 5, 7"),("discard","2, 3, 4, 5, 6"),("play_hand","0, 2, 3, 5, 7"),("discard","1, 3, 4, 6, 7"),("play_hand","2, 4, 5, 6, 7")]
KLE4 = [("play_hand","0"),("play_hand","0, 1"),("play_hand","0, 1, 2"),("play_hand","0, 1, 2, 3"),("discard","0, 3"),("discard","0, 3, 4, 5"),("play_hand","1, 2, 4"),("discard","2, 4, 5, 6")]
def _cap_k5(buckets, tag, n_p, n_n):
    pool = buckets["hand_strong_not_first5"] + buckets["hand_weak_has_discards"] + buckets["hand_strong_in_first5"]
    pl, nl = [], []
    for i in range(min(n_p, len(pool))):
        rec = pool[i]; tool, seq = K5[i % len(K5)]
        sp, mg = cap_p(f"c50_{tag}_k5_{i}", rec, f'<tool_call>\n{{"name": "{tool}", "arguments": {{"cards": [{seq}', "]", ",")
        th = load_thin_snap(sp, name=f"k5_{i}", keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_pair(th.rms_final, "]", ",", protect_toks=["0","1","2","3","4","5","6","7","}"])
        pl.append(SeedTaggedPos(rec["seed"], PosConstraint(th, v, u, desired_shift=max(8.0, -mg + 6.0), weight=1.0, label=f"k5_{i}_{rec['seed']}")))
    for i in range(min(n_n, len(pool))):
        rec = pool[i]; tool, seq = KLE4[i % len(KLE4)]
        sp, _ = cap_p(f"c50_{tag}_k4_{i}", rec, f'<tool_call>\n{{"name": "{tool}", "arguments": {{"cards": [{seq}', "]", ",")
        th = load_thin_snap(sp, name=f"k4_{i}", keep_nondec=True, nondec_cap=16)
        nl.append(SeedTaggedNeg(rec["seed"], NegConstraint(th, weight=1.5, u_eval=uh.u_pair(th.rms_final, "]", ","), label=f"k4_{i}_{rec['seed']}")))
    return pl, nl

k5_tr_p, k5_tr_n = _cap_k5(trn_b, "tr", 12, 12)
k5_va_p, k5_va_n = _cap_k5(val_b, "va", 6, 6)
d_k5, m_k5 = solve_gated_multiseed(leaf_name="L2b_card5_close_v2", train_pos=k5_tr_p, train_neg=k5_tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins], val_pos=k5_va_p, val_neg=k5_va_n, components=plan_late_tight, lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, description="Coupled late-tight k=5 card close", report_dir=REPORT_DIR, use_coupled=True)
p_k5 = CKPT_DIR / "L2b_card5_close_v2.pt"
torch.save({"deltas": d_k5, "meta": m_k5}, p_k5)
l2_paths.append(str(p_k5))
print(f"  {p_k5.name:26s} frob={m_k5['total_frob']:.4f} losocv={m_k5['losocv'].get('mean_oos_ratio')} val_oos={m_k5['val_eval']['mean_val_oos_ratio']} val_neg={m_k5['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

# Live GPU check on non-contiguous k=5!
r_chk = val_b["hand_weak_has_discards"][0]
m_k5_live = call({"cmd":"microscope","run_id":"c50_live_k5","edit_pts":l2_paths,"system_prompt":r_chk["system_prompt"],"user_prompt":r_chk["obs"],"enable_thinking":False,"probe_prefix":'<tool_call>\n{"name": "discard", "arguments": {"cards": [0, 3, 4, 5, 6',"target_tok":"]","foil_tok":",","skip_gen":True,"no_snapshot":True},120)["result"]
print(f"  [LIVE VAL k=5 noncontig ] margin={m_k5_live['margin']:+.3f}", flush=True)

print("\n=== 3. COUPLED L4_debias_card0_non0hands (ON CLEAN L2!) ===", flush=True)
p0_tr, n0_tr, p0_va, n0_va = [], [], [], []
for i, rec in enumerate(trn_b["hand_strong_not_first5"]):
    b0 = rec["best_indices"][0]
    if b0 == 0: continue
    sp, mg = cap_p(f"c50_d0_trp_{i}", rec, CARDS_PREFIX, str(b0), "0", edits=l2_paths)
    th = load_thin_snap(sp, name=f"d0_trp_{i}", keep_nondec=True, nondec_cap=16)
    v, u = uh.v_orth_neg_ban(th.rms_final, "0", ["1","2","3","4","5","6","7","]"])
    p0_tr.append(SeedTaggedPos(rec["seed"], PosConstraint(th, v, u, desired_shift=max(3.5, -mg + 2.0), weight=1.0, label=f"non0_{rec['best_kind']}_{rec['seed']}")))
    if len(p0_tr) >= 16: break
for i, rec in enumerate(trn_b["hand_strong_in_first5"]):
    if 0 not in rec["best_indices"]: continue
    sp, _ = cap_p(f"c50_d0_trn_{i}", rec, CARDS_PREFIX, "0", "1", edits=l2_paths)
    th = load_thin_snap(sp, name=f"d0_trn_{i}", keep_nondec=True, nondec_cap=16)
    n0_tr.append(SeedTaggedNeg(rec["seed"], NegConstraint(th, weight=1.5, u_eval=-uh.w_tok(th.rms_final, "0"), label=f"in0_{rec['best_kind']}_{rec['seed']}")))
    if len(n0_tr) >= 16: break
for i, rec in enumerate(val_b["hand_strong_not_first5"]):
    b0 = rec["best_indices"][0]
    if b0 == 0: continue
    sp, mg = cap_p(f"c50_d0_vap_{i}", rec, CARDS_PREFIX, str(b0), "0", edits=l2_paths)
    th = load_thin_snap(sp, name=f"d0_vap_{i}", keep_nondec=False)
    v, u = uh.v_orth_neg_ban(th.rms_final, "0", ["1","2","3","4","5","6","7","]"])
    p0_va.append(SeedTaggedPos(rec["seed"], PosConstraint(th, v, u, desired_shift=max(3.5, -mg + 2.0), weight=1.0, label=f"vnon0_{rec['seed']}")))
    if len(p0_va) >= 6: break
for i, rec in enumerate(val_b["hand_strong_in_first5"]):
    if 0 not in rec["best_indices"]: continue
    sp, _ = cap_p(f"c50_d0_van_{i}", rec, CARDS_PREFIX, "0", "1", edits=l2_paths)
    th = load_thin_snap(sp, name=f"d0_van_{i}", keep_nondec=False)
    n0_va.append(SeedTaggedNeg(rec["seed"], NegConstraint(th, weight=1.5, u_eval=-uh.w_tok(th.rms_final, "0"), label=f"vin0_{rec['seed']}")))
    if len(n0_va) >= 6: break

d_d0, m_d0 = solve_gated_multiseed(
    leaf_name="L4_debias_card0_coupled",
    train_pos=p0_tr, train_neg=n0_tr + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.8, label=et.name)) for et in eng_thins],
    val_pos=p0_va, val_neg=n0_va, components=plan_late_tight,
    lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
    description="Coupled late-tight orth_neg_ban('0') at cards:[ on non-0 hands",
    report_dir=REPORT_DIR, use_coupled=True,
)
p_d0 = CKPT_DIR / "L4_debias_card0_coupled.pt"
torch.save({"deltas": d_d0, "meta": m_d0}, p_d0)
print(f"  {p_d0.name:26s} frob={m_d0['total_frob']:.4f} losocv={m_d0['losocv'].get('mean_oos_ratio')} val_oos={m_d0['val_eval']['mean_val_oos_ratio']} val_neg={m_d0['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

# Live check on 4 held-out VAL non-0 hands + 2 VAL in-0 hands!
print("  [LIVE VAL NON-0 vs IN-0 CHECK]", flush=True)
for tag_v, pool_v in (("NON0", [r for r in val_b["hand_strong_not_first5"] if r["best_indices"][0] > 0][:4]), ("IN0", [r for r in val_b["hand_strong_in_first5"] if 0 in r["best_indices"]][:2])):
    for j, rv in enumerate(pool_v):
        mv = call({"cmd":"microscope","run_id":f"c50_v_{tag_v}_{j}","edit_pts":l2_paths+[str(p_d0)],"system_prompt":rv["system_prompt"],"user_prompt":rv["obs"],"enable_thinking":False,"max_new_tokens":36,"no_snapshot":True},120)["result"]
        print(f"    [{tag_v} {rv['seed']}] {rv['best_kind']:14s} true={rv['best_indices']} -> {mv['raw_output'].strip().replace(chr(10),' ')[25:105]}", flush=True)

print("\n=== 4. RUN SORT_FLUSH + CONCISE SCRATCHPAD OPENER SWEEP ===", flush=True)
import src.build_sort_and_shop_clean  # builds L4_sort_suit_for_flush + tests concise openers!
p_sort = Path("/content/wsp_work/checkpoints/clean_v1/L4_sort_suit_for_flush.pt")

print("\n=== 5. COLD TURN-0 6-SEED LOCKED BENCHMARK ABLATION (ZERO FORKING!) ===", flush=True)
s_l2 = run_benchmark("c50_l2_only", l2_paths, include_dev=True, max_turns=400)
s_d0 = run_benchmark("c50_l2_debias0", l2_paths + [str(p_d0)], include_dev=True, max_turns=400)
if p_sort.exists():
    s_d0s = run_benchmark("c50_l2_debias0_sort", l2_paths + [str(p_d0), str(p_sort)], include_dev=True, max_turns=400)

# Dump full BENCH10 transcript for c50_l2_debias0 so we see EVERY move!
b10_row = next(r for r in s_d0["rows"] if r["seed"] == "BENCH10")
recs = [json.loads(l) for l in open(b10_row["jsonl_path"], encoding="utf-8") if l.strip()]
print(f"\n=== BENCH10 TRANSCRIPT (c50_l2_debias0: A{b10_row['final_ante']} blinds={b10_row['blinds_beaten']} best={b10_row['best_hand_str']}) ===", flush=True)
for i, tr in enumerate([x for x in recs if x.get("type") == "turn"][:40]):
    pr = tr["parse_result"]; sd = tr.get("score_delta") or {}
    sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
    print(f"  T{i:02d} A{tr['ante']} R{tr['round']} {tr['phase']:14s} ${tr['dollars']:3d} ok={int(bool(tr.get('legal')))} {pr['tool_name']} {pr['arguments']}{sc}", flush=True)
    for ln in tr.get("prompt_observation", "").splitlines():
        if ln.startswith(("HAND (", "SHOP ", "PACK ", "JOKERS", "HUD:")):
            print("     " + ln[:140], flush=True)
