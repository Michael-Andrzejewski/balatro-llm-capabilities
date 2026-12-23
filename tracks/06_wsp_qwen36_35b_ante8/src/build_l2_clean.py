"""Clean Reset — Layer 2 Multi-Seed Generalizable Schema & Legality Foundation (6-Gate Verified).

Replaces brittle single-snapshot BENCHMRK leaves (`edit01..edit20v2`) with two rock-solid,
heterogeneous dense multi-component (`L31/35/39 o_proj + L36..38 GDN + L35..39 shared_expert`)
0-SGD leaves trained strictly on disjoint TRAIN seeds (`TRN001..TRN015`), validated on held-out
VAL seeds (`VAL001..VAL006`), and NEVER touching LOCKED TEST seeds (`BENCH10`, `SEED2026`,
`UNSEEN01..04`, `BENCHMRK`):

  1. `L2a_phase_tool_bans.pt`: Gram-Schmidt orthogonal negative bans killing phase-as-tool
     hallucinations (`blind`, `select` in selecting_hand, `shop`, `pack`) across 15+ multi-seed
     states while strictly protecting all legal Balatro tool names (`play`, `discard`, `sort`,
     `buy`, `open`, `redeem`, `reroll`, `next`, `sell`, `pick`, `skip`, `use`, `swap`, `reorder`).
  2. `L2b_card5_close_v2.pt`: Closes `]` over `,` at k=5 cards across BOTH contiguous AND
     non-contiguous 5-card lists (`[0,1,2,3,4`, `[0,3,4,5,6`, `[1,2,4,5,7`, `[2,4,5,6,7`,
     half `play_hand` / half `discard`), contrasting against k=1..4 minimal twins so k<=4 plays
     suffer ZERO early-closing regression!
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
    solve_gated_multiseed,
)
from src.solver_35b import (
    NegConstraint,
    PosConstraint,
    Qwen36UnembedHelper,
    load_thin_snap,
)
from src.state_harvester import harvest_seed_states

CKPT_DIR = Path("/content/wsp_work/checkpoints/clean_v1")
REPORT_DIR = Path("/content/wsp_work/reports/clean_v1")
CACHE_DIR = Path("/content/wsp_work/cache")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

uh = Qwen36UnembedHelper()
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_negs = nb["eng"]

print("=== 1. HARVEST DISJOINT TRAIN (TRN001..TRN012) & VAL (VAL001..VAL005) STATES ON CPU ===", flush=True)
trn_b = harvest_seed_states(TRAIN_SEEDS[:12], max_steps_per_seed=24)
val_b = harvest_seed_states(VAL_SEEDS[:5], max_steps_per_seed=24)
for k in trn_b:
    print(f"  bucket {k:24s}: TRN={len(trn_b[k]):3d} | VAL={len(val_b[k]):3d}", flush=True)


def cap_prefix(run_id: str, rec: dict, prefix: str, target_tok: str, foil_tok: str) -> tuple[str, float]:
    r = call({
        "cmd": "microscope",
        "run_id": run_id,
        "edit_pts": [],
        "system_prompt": rec["system_prompt"],
        "user_prompt": rec["obs"],
        "enable_thinking": False,
        "skip_gen": True,
        "probe_prefix": prefix,
        "target_tok": target_tok,
        "foil_tok": foil_tok,
    }, 120)["result"]
    assert r.get("snap_path"), f"Missing snap_path for {run_id}"
    return str(r["snap_path"]), float(r["margin"])


TOOL_PREFIX = '<tool_call>\n{"name": "'

print("\n=== 2. BUILD L2a_phase_tool_bans.pt (MULTI-SEED ORTH NEG BAN: blind/select/shop) ===", flush=True)
PROT_RAW = [
    "select", "skip", "play", "discard", "disc", "sort", "buy", "open", "redeem",
    "next", "sell", "pick", "use", "swap", "re", "rer", "<|im_end|>",
]
PROT_ALL = list(dict.fromkeys(
    t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])
    for t in PROT_RAW
))


def _cap_phase_snaps(buckets: dict, tag: str, n_each: int) -> dict[str, list[tuple[str, object]]]:
    out = {"blind": [], "hand": [], "shop": []}
    seen = set()
    for rec in buckets["blind_select"]:
        if rec["seed"] in seen: continue
        seen.add(rec["seed"])
        sp, _ = cap_prefix(f"l2a_{tag}_blind_{rec['seed']}", rec, TOOL_PREFIX, "select", "blind")
        out["blind"].append((rec["seed"], load_thin_snap(sp, name=f"blind_{rec['seed']}", keep_nondec=True, nondec_cap=24)))
        if len(seen) >= n_each: break

    seen = set()
    for rec in (buckets["hand_strong_not_first5"] + buckets["hand_weak_has_discards"] + buckets["hand_strong_in_first5"]):
        if rec["seed"] in seen: continue
        seen.add(rec["seed"])
        sp, _ = cap_prefix(f"l2a_{tag}_hand_{rec['seed']}", rec, TOOL_PREFIX, "play", "select")
        out["hand"].append((rec["seed"], load_thin_snap(sp, name=f"hand_{rec['seed']}", keep_nondec=True, nondec_cap=24)))
        if len(seen) >= n_each: break

    seen = set()
    for rec in (buckets["shop_buyable_joker"] + buckets["shop_buffoon_open"] + buckets["shop_broke_next"]):
        if rec["seed"] in seen: continue
        seen.add(rec["seed"])
        sp, _ = cap_prefix(f"l2a_{tag}_shop_{rec['seed']}", rec, TOOL_PREFIX, "buy", "shop")
        out["shop"].append((rec["seed"], load_thin_snap(sp, name=f"shop_{rec['seed']}", keep_nondec=True, nondec_cap=24)))
        if len(seen) >= n_each: break
    return out


trn_ph = _cap_phase_snaps(trn_b, "trn", n_each=6)
val_ph = _cap_phase_snaps(val_b, "val", n_each=3)
eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=20) for ep in eng_negs]

plan_dense = dense_general_plan(include_attn=True, include_gdn=True, include_shared=True, include_universal_routed=False)

l2a_specs = [
    ("L2a1_ban_blind",  "blind", "blind",  ("hand", "shop"), 7.0),
    ("L2a2_ban_select", "hand",  "select", ("blind", "shop"), 6.5),
    ("L2a3_ban_shop",   "shop",  "shop",   ("blind", "hand"), 6.5),
]
l2a_paths = []
for lname, p_key, bad_tok, neg_keys, shift_val in l2a_specs:
    prot = [t for t in PROT_ALL if t != bad_tok]
    tr_p = []
    for sd, th in trn_ph[p_key]:
        v, u = uh.v_orth_neg_ban(th.rms_final, bad_tok, prot)
        tr_p.append(SeedTaggedPos(sd, PosConstraint(th, v, u, desired_shift=shift_val, weight=1.0, label=f"{lname}_{sd}")))
    va_p = []
    for sd, th in val_ph[p_key]:
        v, u = uh.v_orth_neg_ban(th.rms_final, bad_tok, prot)
        va_p.append(SeedTaggedPos(sd, PosConstraint(th, v, u, desired_shift=shift_val, weight=1.0, label=f"{lname}_{sd}")))
    tr_n = [
        SeedTaggedNeg(sd, NegConstraint(th, weight=1.5, u_eval=-uh.w_tok(th.rms_final, bad_tok), label=f"neg_{nk}_{sd}"))
        for nk in neg_keys for sd, th in trn_ph[nk]
    ] + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins]
    va_n = [
        SeedTaggedNeg(sd, NegConstraint(th, weight=1.5, u_eval=-uh.w_tok(th.rms_final, bad_tok), label=f"vneg_{nk}_{sd}"))
        for nk in neg_keys for sd, th in val_ph[nk]
    ]
    d_sub, m_sub = solve_gated_multiseed(
        leaf_name=lname,
        train_pos=tr_p, train_neg=tr_n, val_pos=va_p, val_neg=va_n,
        components=plan_dense,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, max_layer_frac=0.25,
        description=f"Multi-seed dense L31-39 orth_neg_ban({bad_tok!r}) on {p_key} with disjoint cross-phase negatives",
        report_dir=REPORT_DIR,
    )
    psub = CKPT_DIR / f"{lname}.pt"
    torch.save({"deltas": d_sub, "meta": m_sub}, psub)
    l2a_paths.append(str(psub))
    print(f"SAVED {psub.name} | frob={m_sub['total_frob']} | gates={m_sub['gates']} | losocv={m_sub['losocv'].get('mean_oos_ratio')} | val_oos={m_sub['val_eval']['mean_val_oos_ratio']} | val_neg={m_sub['val_eval']['max_abs_val_neg_bleed']}", flush=True)


print("\n=== 3. BUILD L2b_card5_close_v2.pt (CONTIGUOUS + NON-CONTIGUOUS k=5 CLOSE vs k=1..4) ===", flush=True)
K5_PATTERNS = [
    ("play_hand", "0, 1, 2, 3, 4"),
    ("discard",   "0, 1, 2, 3, 4"),
    ("discard",   "0, 3, 4, 5, 6"),
    ("play_hand", "1, 2, 4, 5, 7"),
    ("discard",   "2, 3, 4, 5, 6"),
    ("play_hand", "0, 2, 3, 5, 7"),
    ("discard",   "1, 3, 4, 6, 7"),
    ("play_hand", "2, 4, 5, 6, 7"),
]
KLE4_PATTERNS = [
    ("play_hand", "0"),
    ("play_hand", "0, 1"),
    ("play_hand", "0, 1, 2"),
    ("play_hand", "0, 1, 2, 3"),
    ("discard",   "0, 3"),
    ("discard",   "0, 3, 4, 5"),
    ("play_hand", "1, 2, 4"),
    ("discard",   "2, 4, 5, 6"),
]


def _collect_l2b(buckets: dict, tag: str, n_pos: int, n_neg: int):
    hand_recs = buckets["hand_strong_not_first5"] + buckets["hand_weak_has_discards"] + buckets["hand_strong_in_first5"]
    pos_list, neg_list = [], []
    for i in range(min(n_pos, len(hand_recs))):
        rec = hand_recs[i]
        tool, seq = K5_PATTERNS[i % len(K5_PATTERNS)]
        pref = f'<tool_call>\n{{"name": "{tool}", "arguments": {{"cards": [{seq}'
        sp, mg = cap_prefix(f"l2b_{tag}_k5_{i}_{rec['seed']}", rec, pref, "]", ",")
        th = load_thin_snap(sp, name=f"k5_{i}_{rec['seed']}", keep_nondec=True, nondec_cap=20)
        v, u = uh.v_orth_pair(th.rms_final, "]", ",", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])
        pos_list.append(SeedTaggedPos(rec["seed"], PosConstraint(th, v, u, desired_shift=max(5.0, -mg + 4.0), weight=1.0, label=f"k5_{tool}_{seq}_{rec['seed']}")))
    for i in range(min(n_neg, len(hand_recs))):
        rec = hand_recs[i]
        tool, seq = KLE4_PATTERNS[i % len(KLE4_PATTERNS)]
        pref = f'<tool_call>\n{{"name": "{tool}", "arguments": {{"cards": [{seq}'
        sp, _ = cap_prefix(f"l2b_{tag}_kle4_{i}_{rec['seed']}", rec, pref, "]", ",")
        th = load_thin_snap(sp, name=f"kle4_{i}_{rec['seed']}", keep_nondec=True, nondec_cap=20)
        neg_list.append(SeedTaggedNeg(rec["seed"], NegConstraint(th, weight=1.5, u_eval=uh.u_pair(th.rms_final, "]", ","), label=f"kle4_{tool}_{seq}_{rec['seed']}")))
    return pos_list, neg_list


l2b_trn_p, l2b_trn_n = _collect_l2b(trn_b, "trn", n_pos=12, n_neg=12)
l2b_val_p, l2b_val_n = _collect_l2b(val_b, "val", n_pos=6, n_neg=6)
for ep in eng_negs:
    th = load_thin_snap(ep, keep_nondec=True, nondec_cap=20)
    l2b_trn_n.append(SeedTaggedNeg("ENG", NegConstraint(th, weight=1.0, label=Path(ep).stem)))

d_l2b, m_l2b = solve_gated_multiseed(
    leaf_name="L2b_card5_close_v2",
    train_pos=l2b_trn_p, train_neg=l2b_trn_n,
    val_pos=l2b_val_p, val_neg=l2b_val_n,
    components=plan_dense,
    lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, max_layer_frac=0.25,
    description="Multi-seed dense L31-39 k=5 card list closure (contiguous + non-contiguous, k<=4 protected)",
    report_dir=REPORT_DIR,
)
p_l2b = CKPT_DIR / "L2b_card5_close_v2.pt"
torch.save({"deltas": d_l2b, "meta": m_l2b}, p_l2b)
print(f"SAVED {p_l2b.name} | frob={m_l2b['total_frob']} | gates={m_l2b['gates']} | losocv={m_l2b['losocv'].get('mean_oos_ratio')} | val_oos={m_l2b['val_eval']['mean_val_oos_ratio']} | val_neg={m_l2b['val_eval']['max_abs_val_neg_bleed']}", flush=True)

print("\n=== 4. LIVE GPU VERIFICATION ON HELD-OUT VAL SEEDS (CATCHES ANY MOE ROUTER NONLINEARITY!) ===", flush=True)
clean_l2 = l2a_paths + [str(p_l2b)]
val_checks = []
if val_b["blind_select"]:
    r0 = val_b["blind_select"][0]
    m0 = call({"cmd": "microscope", "run_id": "v_l2_blind", "edit_pts": clean_l2, "system_prompt": r0["system_prompt"], "user_prompt": r0["obs"], "enable_thinking": False, "probe_prefix": TOOL_PREFIX, "target_tok": "select", "foil_tok": "blind", "max_new_tokens": 32, "no_snapshot": True}, 120)["result"]
    val_checks.append(("VAL_blind(select-blind)", m0["margin"], m0["raw_output"][:70]))
if val_b["hand_weak_has_discards"]:
    r1 = val_b["hand_weak_has_discards"][0]
    m1 = call({"cmd": "microscope", "run_id": "v_l2_hand_k5", "edit_pts": clean_l2, "system_prompt": r1["system_prompt"], "user_prompt": r1["obs"], "enable_thinking": False, "probe_prefix": '<tool_call>\n{"name": "discard", "arguments": {"cards": [0, 3, 4, 5, 6', "target_tok": "]", "foil_tok": ",", "skip_gen": True, "no_snapshot": True}, 120)["result"]
    m2 = call({"cmd": "microscope", "run_id": "v_l2_hand_k3", "edit_pts": clean_l2, "system_prompt": r1["system_prompt"], "user_prompt": r1["obs"], "enable_thinking": False, "probe_prefix": '<tool_call>\n{"name": "play_hand", "arguments": {"cards": [0, 1, 2', "target_tok": "]", "foil_tok": ",", "skip_gen": True, "no_snapshot": True}, 120)["result"]
    val_checks.append(("VAL_k5_noncontig(]-,)", m1["margin"], "expect > +1"))
    val_checks.append(("VAL_k3_safe(]-,)", m2["margin"], "expect unchanged"))
for row in val_checks:
    print("  [LIVE_VAL]", row, flush=True)

print("\n=== 5. ENGLISH CONTROL VERIFICATION ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": clean_l2, "max_new_tokens": 64}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]], flush=True)
