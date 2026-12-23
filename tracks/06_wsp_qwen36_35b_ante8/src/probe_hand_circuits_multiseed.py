"""Direct-Mode Multi-Seed Hand-Play Circuit Discovery (Disjoint TRN001..TRN015 vs VAL001..VAL006).

Runs right after `build_l2_clean.py` (clean Layer-2 schema ONLY, zero BENCHMRK edits, zero edit10 bleed!).
Tests THREE concrete, high-leverage hypotheses strictly on TRN/VAL seeds (NEVER touching LOCKED TEST!):
  1. Non-0 Card Start (`cards: [`): When best hand does NOT include [0] (`hand_strong_not_first5`),
     how often is `best_indices[0]` ALREADY #1/#2 right behind `'0'`? And if you force ONLY the
     first digit `best_indices[0]`, how often does clean_l2 auto-complete the exact poker hand?!
  2. Separability (`cos_sep` across L31/35/39 o_proj, L36..38 GDN, L35..39 shared_expert) for:
     (A) Debias `'0'` (`[0]` NOT in best hand vs `[0]` IN best hand)
     (B) Weak-hand `discard > play` (High Card / low Pair with D>=1 vs strong hand OR D==0)
     (C) Free `sort_hand {"by":"suit"}` (scattered 5+ card Flush vs already-contiguous / no Flush)
  3. Immediate LOSOCV + VAL-seed transfer test of whichever circuits show strong separability,
     followed by a quick cold `VAL001..VAL004` episode check (still keeping LOCKED TEST clean until ready!).
"""

import json
from pathlib import Path

import torch

from src.call_worker import call
from src.multiseed_wsp import (
    SeedTaggedNeg,
    SeedTaggedPos,
    TRAIN_SEEDS,
    VAL_SEEDS,
    dense_general_plan,
    rank_components_by_separability,
    solve_gated_multiseed,
)
from src.solver_35b import NegConstraint, PosConstraint, Qwen36UnembedHelper, load_thin_snap
from src.state_harvester import classify_hand_cards, harvest_seed_states

CKPT_DIR = Path("/content/wsp_work/checkpoints/clean_v1")
REPORT_DIR = Path("/content/wsp_work/reports/clean_v1")
CACHE_DIR = Path("/content/wsp_work/cache")

clean_l2 = [
    str(CKPT_DIR / name)
    for name in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt", "L2b_card5_close_v2.pt")
    if (CKPT_DIR / name).exists()
]
print(f"Using clean_l2 ({len(clean_l2)} leaves): {[Path(p).name for p in clean_l2]}", flush=True)

uh = Qwen36UnembedHelper()
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]

trn_b = harvest_seed_states(TRAIN_SEEDS[:18], max_steps_per_seed=24)
val_b = harvest_seed_states(VAL_SEEDS[:6], max_steps_per_seed=24)

CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
TOOL_PREFIX = '<tool_call>\n{"name": "'

print("\n=== EXP 1: DOES STOCK/CLEAN_L2 ALREADY KNOW NON-0 HANDS AT `cards: [`? ===", flush=True)
# Test 12 TRN non-0 hands: check margin(true_idx0 - '0') AND test force_prefix=true_idx0 auto-completion!
pos_non0_trn, neg_in0_trn = [], []
pos_non0_val, neg_in0_val = [], []
auto_complete_hits = 0
auto_complete_total = 0

def _cap_cards(run_id: str, rec: dict, tgt: str, foil: str = "0"):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": clean_l2,
        "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": CARDS_PREFIX, "target_tok": tgt, "foil_tok": foil,
    }, 120)["result"]
    assert r.get("snap_path")
    return r["snap_path"], float(r["margin"])

seen_trn = set()
for i, rec in enumerate(trn_b["hand_strong_not_first5"]):
    b0 = rec["best_indices"][0]
    if b0 == 0:
        continue
    key = (rec["seed"], rec["step"])
    if key in seen_trn: continue
    seen_trn.add(key)
    sp, mg = _cap_cards(f"h0_trn_pos_{i}_{rec['seed']}", rec, str(b0), "0")
    th = load_thin_snap(sp, name=f"non0_{rec['seed']}_{rec['step']}", keep_nondec=True, nondec_cap=16)
    v, u = uh.v_orth_neg_ban(th.rms_final, "0", ["1", "2", "3", "4", "5", "6", "7", "]"])
    pos_non0_trn.append(SeedTaggedPos(rec["seed"], PosConstraint(th, v, u, desired_shift=max(2.5, -mg + 1.5), weight=1.0, label=f"non0_{rec['best_kind']}_idx{b0}_{rec['seed']}")))
    # Also test causal auto-completion on first 8 cases: force ONLY the first digit `b0`!
    if auto_complete_total < 8:
        auto_complete_total += 1
        rc = call({
            "cmd": "microscope", "run_id": f"h0_ac_{i}", "edit_pts": clean_l2,
            "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
            "enable_thinking": False, "skip_gen": False, "no_snapshot": True,
            "force_prefix": CARDS_PREFIX + str(b0), "max_new_tokens": 28,
        }, 120)["result"]
        raw = rc["raw_output"].strip().replace("\n", " ")
        hit = str(rec["best_indices"]) in raw
        if hit: auto_complete_hits += 1
        print(f"  [AC {rec['seed']}] {rec['best_kind']:15s} true={rec['best_indices']} m({b0}-0)={mg:+.2f} | forced '{b0}' -> {raw[45:110]} | exact={hit}", flush=True)
    if len(pos_non0_trn) >= 14:
        break

for i, rec in enumerate(trn_b["hand_strong_in_first5"]):
    if 0 not in rec["best_indices"]:
        continue
    sp, mg = _cap_cards(f"h0_trn_neg_{i}_{rec['seed']}", rec, "0", "1")
    th = load_thin_snap(sp, name=f"in0_{rec['seed']}_{rec['step']}", keep_nondec=True, nondec_cap=16)
    neg_in0_trn.append(SeedTaggedNeg(rec["seed"], NegConstraint(th, weight=1.5, u_eval=-uh.w_tok(th.rms_final, "0"), label=f"in0_{rec['best_kind']}_{rec['seed']}")))
    if len(neg_in0_trn) >= 14:
        break

for i, rec in enumerate(val_b["hand_strong_not_first5"]):
    b0 = rec["best_indices"][0]
    if b0 == 0: continue
    sp, mg = _cap_cards(f"h0_val_pos_{i}_{rec['seed']}", rec, str(b0), "0")
    th = load_thin_snap(sp, name=f"vnon0_{rec['seed']}_{rec['step']}", keep_nondec=False)
    v, u = uh.v_orth_neg_ban(th.rms_final, "0", ["1", "2", "3", "4", "5", "6", "7", "]"])
    pos_non0_val.append(SeedTaggedPos(rec["seed"], PosConstraint(th, v, u, desired_shift=max(2.5, -mg + 1.5), weight=1.0, label=f"vnon0_{rec['best_kind']}_idx{b0}_{rec['seed']}")))
    if len(pos_non0_val) >= 6:
        break

for i, rec in enumerate(val_b["hand_strong_in_first5"]):
    if 0 not in rec["best_indices"]: continue
    sp, mg = _cap_cards(f"h0_val_neg_{i}_{rec['seed']}", rec, "0", "1")
    th = load_thin_snap(sp, name=f"vin0_{rec['seed']}_{rec['step']}", keep_nondec=False)
    neg_in0_val.append(SeedTaggedNeg(rec["seed"], NegConstraint(th, weight=1.5, u_eval=-uh.w_tok(th.rms_final, "0"), label=f"vin0_{rec['best_kind']}_{rec['seed']}")))
    if len(neg_in0_val) >= 6:
        break

print(f"\n  => AUTO-COMPLETE EXACT MATCH RATE (forcing only digit 0): {auto_complete_hits}/{auto_complete_total}", flush=True)

plan_dense = dense_general_plan(include_attn=True, include_gdn=True, include_shared=True, include_universal_routed=False)
sep_non0 = rank_components_by_separability([x.constraint.snap for x in pos_non0_trn], [x.constraint.snap for x in neg_in0_trn], plan_dense)
print("\n=== EXP 1b: NON-0 DEBIAS COSINE SEPARABILITY (L31..39 DENSE) ===", flush=True)
for r in sep_non0[:11]:
    print(f"  {r['kind']:6s}_{str(r['key']):2s} | pp={r['mean_pp']:.4f} pn_mean={r['mean_pn']:.4f} pn_max={r['max_pn']:.4f} | gap_mean={r['gap_mean']:+.4f} gap_max={r['gap_max']:+.4f}", flush=True)

d_non0, m_non0 = solve_gated_multiseed(
    leaf_name="L4_debias_card0_non0hands",
    train_pos=pos_non0_trn,
    train_neg=neg_in0_trn + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.8, label=et.name)) for et in eng_thins],
    val_pos=pos_non0_val, val_neg=neg_in0_val,
    components=plan_dense,
    lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, max_layer_frac=0.25,
    description="Multi-seed dense L31-39 orth_neg_ban('0') at cards:[ when [0] is not in best hand",
    report_dir=REPORT_DIR,
)
print(f"  [NON0 SOLVE] frob={m_non0['total_frob']} | gates={m_non0['gates']} | losocv={m_non0['losocv'].get('mean_oos_ratio')} | val_oos={m_non0['val_eval']['mean_val_oos_ratio']} | val_neg={m_non0['val_eval']['max_abs_val_neg_bleed']}", flush=True)
if m_non0["gates"]["G3_oos_transfer"] or (m_non0["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.35:
    torch.save({"deltas": d_non0, "meta": m_non0}, CKPT_DIR / "L4_debias_card0_non0hands.pt")

print("\n=== EXP 2: WEAK-HAND DISCARD (discard > play when HC/weak Pair & D>=1 vs strong hand OR D==0) ===", flush=True)
pos_disc_trn, neg_disc_trn = [], []
pos_disc_val, neg_disc_val = [], []

def _cap_tool(run_id: str, rec: dict, obs_override: str | None = None):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": clean_l2,
        "system_prompt": rec["system_prompt"], "user_prompt": obs_override or rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": TOOL_PREFIX, "target_tok": "discard", "foil_tok": "play",
    }, 120)["result"]
    assert r.get("snap_path")
    return r["snap_path"], float(r["margin"])

for i, rec in enumerate(trn_b["hand_weak_has_discards"][:12]):
    sp, mg = _cap_tool(f"disc_trn_pos_{i}_{rec['seed']}", rec)
    th = load_thin_snap(sp, name=f"wdisc_{rec['seed']}_{rec['step']}", keep_nondec=True, nondec_cap=16)
    v, u = uh.v_orth_pair(th.rms_final, "discard", "play", protect_toks=["sort", "use", "sell", "swap", "select", "buy", "open", "next"])
    pos_disc_trn.append(SeedTaggedPos(rec["seed"], PosConstraint(th, v, u, desired_shift=max(3.5, -mg + 2.0), weight=1.0, label=f"wdisc_{rec['best_kind']}_{rec['seed']}")))
    # Minimal contrastive negative: EXACT SAME HAND with D:0 (and discard removed from LEGAL TOOLS)!
    obs_d0 = rec["obs"].replace("D:4", "D:0").replace("D:3", "D:0").replace("D:2", "D:0").replace("D:1", "D:0").replace(", discard(cards 0..7)", "")
    sp0, _ = _cap_tool(f"disc_trn_d0_{i}_{rec['seed']}", rec, obs_override=obs_d0)
    th0 = load_thin_snap(sp0, name=f"d0_{rec['seed']}_{rec['step']}", keep_nondec=True, nondec_cap=12)
    neg_disc_trn.append(SeedTaggedNeg(rec["seed"], NegConstraint(th0, weight=1.5, u_eval=uh.u_pair(th0.rms_final, "discard", "play"), label=f"d0_{rec['seed']}")))

for i, rec in enumerate((trn_b["hand_strong_in_first5"] + trn_b["hand_strong_not_first5"])[:12]):
    sp, _ = _cap_tool(f"disc_trn_str_{i}_{rec['seed']}", rec)
    th = load_thin_snap(sp, name=f"str_{rec['seed']}_{rec['step']}", keep_nondec=True, nondec_cap=12)
    neg_disc_trn.append(SeedTaggedNeg(rec["seed"], NegConstraint(th, weight=1.5, u_eval=uh.u_pair(th.rms_final, "discard", "play"), label=f"str_{rec['best_kind']}_{rec['seed']}")))

for i, rec in enumerate(val_b["hand_weak_has_discards"][:6]):
    sp, mg = _cap_tool(f"disc_val_pos_{i}_{rec['seed']}", rec)
    th = load_thin_snap(sp, name=f"vwdisc_{rec['seed']}_{rec['step']}", keep_nondec=False)
    v, u = uh.v_orth_pair(th.rms_final, "discard", "play", protect_toks=["sort", "use", "sell", "swap", "select", "buy", "open", "next"])
    pos_disc_val.append(SeedTaggedPos(rec["seed"], PosConstraint(th, v, u, desired_shift=max(3.5, -mg + 2.0), weight=1.0, label=f"vwdisc_{rec['seed']}")))

for i, rec in enumerate((val_b["hand_strong_in_first5"] + val_b["hand_strong_not_first5"])[:6]):
    sp, _ = _cap_tool(f"disc_val_str_{i}_{rec['seed']}", rec)
    th = load_thin_snap(sp, name=f"vstr_{rec['seed']}_{rec['step']}", keep_nondec=False)
    neg_disc_val.append(SeedTaggedNeg(rec["seed"], NegConstraint(th, weight=1.5, u_eval=uh.u_pair(th.rms_final, "discard", "play"), label=f"vstr_{rec['seed']}")))

sep_disc = rank_components_by_separability([x.constraint.snap for x in pos_disc_trn], [x.constraint.snap for x in neg_disc_trn], plan_dense)
print("\n=== EXP 2b: WEAK-HAND DISCARD COSINE SEPARABILITY (L31..39 DENSE) ===", flush=True)
for r in sep_disc[:11]:
    print(f"  {r['kind']:6s}_{str(r['key']):2s} | pp={r['mean_pp']:.4f} pn_mean={r['mean_pn']:.4f} pn_max={r['max_pn']:.4f} | gap_mean={r['gap_mean']:+.4f} gap_max={r['gap_max']:+.4f}", flush=True)

d_disc, m_disc = solve_gated_multiseed(
    leaf_name="L4_weak_hand_discard",
    train_pos=pos_disc_trn,
    train_neg=neg_disc_trn + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.8, label=et.name)) for et in eng_thins],
    val_pos=pos_disc_val, val_neg=neg_disc_val,
    components=plan_dense,
    lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, max_layer_frac=0.25,
    description="Multi-seed dense L31-39 discard > play on weak hands (HC/Pair, D>=1) vs strong hands & D==0 twins",
    report_dir=REPORT_DIR,
)
print(f"  [DISC SOLVE] frob={m_disc['total_frob']} | gates={m_disc['gates']} | losocv={m_disc['losocv'].get('mean_oos_ratio')} | val_oos={m_disc['val_eval']['mean_val_oos_ratio']} | val_neg={m_disc['val_eval']['max_abs_val_neg_bleed']}", flush=True)
if m_disc["gates"]["G3_oos_transfer"] or (m_disc["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.35:
    torch.save({"deltas": d_disc, "meta": m_disc}, CKPT_DIR / "L4_weak_hand_discard.pt")
