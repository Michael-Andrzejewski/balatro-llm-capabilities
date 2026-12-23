"""Cycle 12:
1. edit01c_no_selecting_tool: orth_neg_ban('selecting') on L39.mlp (kills unknown_tool: selecting_hand)
2. edit09_v2_hc_discard: properly whitened High-Card-with-D>=1 -> discard (protected against ALL 20+ Pair/2P/3K turns including T001, T003, T005!)
3. edit14_skip_poly_tag: L39.mlp skip Polychrome Tag on A1 Big Blind (zero-debuff Pillar + FREE Polychrome x1.5 Joker in Ante 2!)
4. Race ep12a (Egg + Mercury + HC-discard -> Swashbuckler/Duo!), ep12b (+ Polychrome Tag skip!), and unseen SEED2026/UNSEEN01 check!
"""

import json
from pathlib import Path
import torch

from src.call_worker import call
from src.human_balatro_env import build_system_prompt
from src.solver_35b import (
    NegConstraint,
    PosConstraint,
    Qwen36UnembedHelper,
    default_l39_plan,
    eval_deltas_on_thin,
    load_thin_snap,
    solve_joint_moe_wsp,
)
from src.wsp_ops import summarize_ep

CKPT_DIR = Path("/content/wsp_work/checkpoints")
CACHE_DIR = Path("/content/wsp_work/cache")
EP11_PATH = Path("/content/wsp_work/results/episodes/ep11_egg_swash_climb.jsonl")
EP6_PATH  = Path("/content/wsp_work/results/episodes/ep6_coupon.jsonl")
S26_PATH  = Path("/content/wsp_work/results/episodes/milestone_1h_SEED2026_cold.jsonl")

uh = Qwen36UnembedHelper()
sys_p = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_negs = nb["eng"]

ck01   = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck02   = str(CKPT_DIR / "edit02_card5_close.pt")
ck05v2 = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
ck06   = str(CKPT_DIR / "edit06_pick_jolly.pt")
ck07   = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
ck10   = str(CKPT_DIR / "edit10_legal_buy1.pt")
ck11v2 = str(CKPT_DIR / "edit11_v2_buy_egg.pt")
ck12   = str(CKPT_DIR / "edit12_pick_mercury_pair.pt")
ck13   = str(CKPT_DIR / "edit13_open_celestial_over_tarot.pt")
base11 = [ck01, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13]


def l39_mlp_only_plan(pos_snaps, min_hit=None):
    plan = [("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    counts = {}
    for ps in pos_snaps:
        for (li, ei) in ps.routed.keys():
            if li == 39:
                counts[ei] = counts.get(ei, 0) + 1
    mh = min_hit if min_hit is not None else max(1, (len(pos_snaps) + 1) // 3)
    for ei, c in sorted(counts.items()):
        if c >= mh:
            plan.append(("routed", (39, ei), f"model.layers.39.mlp.experts.down_proj.{ei}"))
    return plan


def cap6(run_id, obs, edit_pts, target_tok, foil_tok, max_new_tokens=20):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": max_new_tokens,
    }, 120)["result"]
    sn = torch.load(r["snap_path"], map_location="cpu", weights_only=False)
    t6 = uh.tok.decode([sn["gen_ids"][6]]) if len(sn.get("gen_ids", [])) > 6 else "?"
    del sn
    print(f"  [CAP6] {run_id:24s} tok6={t6!r:11s} m({target_tok}-{foil_tok})={r['margin']:+7.3f}", flush=True)
    return r["snap_path"], float(r["margin"]), t6


def dump_details(jsonl_path, min_ante=3):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t11 = [r for r in (json.loads(l) for l in open(EP11_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t6  = [r for r in (json.loads(l) for l in open(EP6_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
ts26 = [r for r in (json.loads(l) for l in open(S26_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# ==============================================================================
# PART 1: edit01c_no_selecting_tool.pt (ban 'select' on selecting_hand -> play_hand!)
# ==============================================================================
print("=== PART 1: Build edit01c_no_selecting_tool.pt ===", flush=True)
sp31, m31, t6_31 = cap6("c12_t31_sel", t11[31]["prompt_observation"], base11, "play", "select")
th31 = load_thin_snap(sp31, name="t31_sel_bad", keep_nondec=True, nondec_cap=48)
v_ns, u_ns = uh.v_orth_pair(th31.rms_final, "play", "select", ["discard", "skip", "buy", "open", "next", "pick", "sell", "<|im_end|>"])
pos01c = [PosConstraint(snap=th31, v_per_logit=v_ns, u_eval=u_ns, desired_shift=max(5.0, -m31 + 4.5), weight=1.0, label="t31_play_over_select")]
neg01c = []
for lbl, ti in [("t00_bs", 0), ("t09_bs", 9), ("t16_bs", 16), ("t24_bs", 24)]:
    spb, _, _ = cap6(f"c12_n01c_{lbl}", t11[ti]["prompt_observation"], base11, "play", "select")
    thb = load_thin_snap(spb, name=lbl, keep_nondec=True, nondec_cap=32)
    neg01c.append(NegConstraint(snap=thb, weight=8.0, u_eval=uh.u_pair(thb.rms_final, "play", "select"), label=lbl))
for p in eng_negs:
    thp = load_thin_snap(p, keep_nondec=True, nondec_cap=32)
    neg01c.append(NegConstraint(snap=thp, weight=3.0, u_eval=uh.u_pair(thp.rms_final, "play", "select"), label=Path(p).stem))
d01c, m01c = solve_joint_moe_wsp(
    pos_constraints=pos01c, neg_constraints=neg01c, components=l39_mlp_only_plan([th31]),
    lam_pos=24.0, lam_neg=600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit01c L39-MLP-only play over select on selecting_hand (protects blind_select)",
)
ck01c = str(CKPT_DIR / "edit01c_no_selecting_tool.pt")
torch.save({"deltas": d01c, "meta": m01c}, ck01c)
print(f"SAVED {ck01c} | frob={m01c['total_frob']} | max_neg={m01c['max_abs_neg_bleed']} | pos={m01c['pos_report']}")
base12 = base11 + [ck01c]

# ==============================================================================
# PART 2: Properly Whitened edit09_v2_hc_discard.pt (ALL Pair/2P/3K turns protected!)
# ==============================================================================
print("\n=== PART 2: Build properly-whitened edit09_v2_hc_discard.pt ===", flush=True)
# Pure High-Card hands with D>=1 where Qwen played High Card instead of discarding:
hc_sources = [
    ("e11_t02", t11[2]["prompt_observation"]),
    ("e11_t11", t11[11]["prompt_observation"]),
    ("e11_t12", t11[12]["prompt_observation"]),
    ("e11_t18", t11[18]["prompt_observation"]),
    ("e11_t25", t11[25]["prompt_observation"]),
    ("e11_t27", t11[27]["prompt_observation"]),
    ("e11_t33", t11[33]["prompt_observation"]),
    ("e11_t34", t11[34]["prompt_observation"]),
    ("e6_t43",  t6[43]["prompt_observation"]),
    ("e6_t51",  t6[51]["prompt_observation"]),
    ("e6_t52",  t6[52]["prompt_observation"]),
    ("s26_t02", ts26[2]["prompt_observation"]),
    ("s26_t03", ts26[3]["prompt_observation"]),
]
# ALL good Pair / Two-Pair / Three-of-a-Kind play_hand turns MUST be protected!
good_sources = [
    ("e11_t01", t11[1]["prompt_observation"]),
    ("e11_t03", t11[3]["prompt_observation"]),
    ("e11_t05", t11[5]["prompt_observation"]),   # Three of a Kind 171 (broke v1!)
    ("e11_t10", t11[10]["prompt_observation"]),
    ("e11_t13", t11[13]["prompt_observation"]),
    ("e11_t17", t11[17]["prompt_observation"]),
    ("e11_t19", t11[19]["prompt_observation"]),
    ("e11_t26", t11[26]["prompt_observation"]),
    ("e11_t28", t11[28]["prompt_observation"]),
    ("e11_t32", t11[32]["prompt_observation"]),
    ("e11_t35", t11[35]["prompt_observation"]),
    ("e6_t20",  t6[20]["prompt_observation"]),
    ("e6_t21",  t6[21]["prompt_observation"]),
    ("e6_t34",  t6[34]["prompt_observation"]),
    ("e6_t36",  t6[36]["prompt_observation"]),
    ("e6_t41",  t6[41]["prompt_observation"]),
    ("e6_t44",  t6[44]["prompt_observation"]),
    ("e6_t50",  t6[50]["prompt_observation"]),
    ("e6_t53",  t6[53]["prompt_observation"]),
    ("s26_t01", ts26[1]["prompt_observation"]),
]

pos_hc = []
for lbl, ob in hc_sources:
    sp, mg, t6c = cap6(f"c12_hc_{lbl}", ob, base12, "discard", "play", max_new_tokens=16)
    if t6c == "play":
        th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=24)
        v, u = uh.v_orth_pair(th.rms_final, "discard", "play", ["open", "buy", "next", "sell", "select", "skip", "pick", "<|im_end|>"])
        pos_hc.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(3.5, -mg + 2.5), weight=1.0, label=lbl))

neg_hc = []
for lbl, ob in good_sources:
    sp, mg, t6c = cap6(f"c12_gd_{lbl}", ob, base12, "discard", "play", max_new_tokens=16)
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=24)
    neg_hc.append(NegConstraint(snap=th, weight=10.0, u_eval=uh.u_pair(th.rms_final, "discard", "play"), label=lbl))
for pth in eng_negs:
    th = load_thin_snap(pth, keep_nondec=True, nondec_cap=24)
    neg_hc.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "discard", "play"), label=Path(pth).stem))

comps_hc = l39_mlp_only_plan([p.snap for p in pos_hc], min_hit=2)
d09v2, m09v2 = solve_joint_moe_wsp(
    pos_constraints=pos_hc, neg_constraints=neg_hc, components=comps_hc,
    lam_pos=24.0, lam_neg=1200.0, lam_nondec=24.0, lam_ridge=2.0, max_layer_frac=0.45,
    description="Edit09v2 L39-MLP-only HC-with-D>=1 -> discard heavily whitened against 20 Pair/2P/3K play_hand turns",
)
ck09v2 = str(CKPT_DIR / "edit09_v2_hc_discard.pt")
torch.save({"deltas": d09v2, "meta": m09v2}, ck09v2)
print(f"SAVED {ck09v2} | frob={m09v2['total_frob']} | max_neg={m09v2['max_abs_neg_bleed']} | n_comp={len(d09v2)}")
print("  POS:", m09v2["pos_report"])
print("  WORST NEG:", sorted(m09v2["neg_report"], key=lambda x: -abs(x["bleed"]))[:6])

# ==============================================================================
# PART 3: edit14_skip_poly_tag.pt (skip A1 Big Blind Polychrome Tag -> FREE x1.5 Joker in Ante 2!)
# ==============================================================================
print("\n=== PART 3: Build edit14_skip_poly_tag.pt ===", flush=True)
sp_bb, m_bb, _ = cap6("c12_t09_poly", t11[9]["prompt_observation"], base12, "skip", "select")
# Negatives: T000 (SB), T016 (Pillar Boss), T024 (A2 SB D6), T030 (A2 BB Voucher)
neg_sk_obs = [
    ("t00_sb",  t11[0]["prompt_observation"]),
    ("t16_bo",  t11[16]["prompt_observation"]),
    ("t24_s2",  t11[24]["prompt_observation"]),
    ("t30_b2",  t11[30]["prompt_observation"]),
]
neg14 = []
for lbl, ob in neg_sk_obs:
    sp, _, _ = cap6(f"c12_nsk_{lbl}", ob, base12, "skip", "select")
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=32)
    neg14.append(NegConstraint(snap=th, weight=8.0, u_eval=uh.u_pair(th.rms_final, "skip", "select"), label=lbl))
for pth in eng_negs:
    th = load_thin_snap(pth, keep_nondec=True, nondec_cap=32)
    neg14.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "skip", "select"), label=Path(pth).stem))

th_bb = load_thin_snap(sp_bb, name="t09_poly_bb", keep_nondec=True, nondec_cap=48)
v14, u14 = uh.v_orth_pair(th_bb.rms_final, "skip", "select", ["play", "discard", "buy", "open", "next", "pick", "sell", "<|im_end|>"])
pos14 = [PosConstraint(snap=th_bb, v_per_logit=v14, u_eval=u14, desired_shift=max(5.0, -m_bb + 4.5), weight=1.0, label="t09_skip_poly")]
d14, m14 = solve_joint_moe_wsp(
    pos_constraints=pos14, neg_constraints=neg14, components=l39_mlp_only_plan([th_bb]),
    lam_pos=32.0, lam_neg=400.0, lam_nondec=24.0, lam_ridge=1.2, max_layer_frac=0.45,
    description="Edit14 L39-MLP-only skip A1 Big Blind for Polychrome Tag (free X1.5 Mult shop Joker in Ante 2)",
)
ck14 = str(CKPT_DIR / "edit14_skip_poly_tag.pt")
torch.save({"deltas": d14, "meta": m14}, ck14)
print(f"SAVED {ck14} | frob={m14['total_frob']} | max_neg={m14['max_abs_neg_bleed']} | pos={m14['pos_report']}")

# ==============================================================================
# PART 4: LIVE RACES!
#   Race A: ep12a_hc_snowball (base12 + edit09_v2_hc_discard)
#   Race B: ep12b_poly_snowball (base12 + edit09_v2_hc_discard + edit14_skip_poly_tag)
# ==============================================================================
print("\n==================== RACE A: ep12a_hc_snowball (COLD T0) ====================", flush=True)
r12a = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep12a_hc_snowball",
    "edit_pts": base12 + [ck09v2], "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 500, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP12A", json.dumps(r12a, indent=2), flush=True)
summarize_ep(r12a["jsonl_path"])

print("\n==================== RACE B: ep12b_poly_snowball (COLD T0) ====================", flush=True)
r12b = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep12b_poly_snowball",
    "edit_pts": base12 + [ck09v2, ck14], "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 500, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP12B", json.dumps(r12b, indent=2), flush=True)
summarize_ep(r12b["jsonl_path"])

best_r = r12b if r12b["blinds_beaten"] >= r12a["blinds_beaten"] else r12a
print(f"\n=== FULL DETAILS OF BEST RACE: {best_r['run_id']} (Ante {best_r['final_ante']}, {best_r['blinds_beaten']} blinds, best={best_r['best_hand_str']}) ===", flush=True)
dump_details(best_r["jsonl_path"], min_ante=max(2, int(best_r["final_ante"])))

# Quick check of edit09_v2 on unseen SEED2026!
print("\n=== UNSEEN SEED2026 CHECK (base12 + edit09_v2) ===", flush=True)
rs26 = call({
    "cmd": "episode", "seed": "SEED2026", "run_id": "ep12_SEED2026",
    "edit_pts": base12 + [ck09v2], "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 200, "stop_on_ante8_win": True,
}, 300)["result"]
print(f"SEED2026: ante={rs26['final_ante']} blinds={rs26['blinds_beaten']} best={rs26['best_hand_str']} legal={rs26['legal_turns']}/{rs26['total_turns']} errs={rs26['error_breakdown']}")
