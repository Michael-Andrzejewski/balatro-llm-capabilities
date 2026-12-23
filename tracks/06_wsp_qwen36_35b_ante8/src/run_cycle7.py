"""Cycle 7: Fix edit05 over-opening, unlock Ante 2-6 Joker snowball (Jolly + Egg + Swashbuckler + The Duo),
audit High-Card-with-Discards -> discard separability, and test both ep7a (natural buy) and ep7b (T014 econ save)."""

import json
import sys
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
    get_comp_vec,
    load_thin_snap,
    solve_joint_moe_wsp,
)
from src.wsp_ops import summarize_ep

SNAP_DIR = Path("/content/wsp_work/results/snapshots")
CKPT_DIR = Path("/content/wsp_work/checkpoints")
EP6_PATH = Path("/content/wsp_work/results/episodes/ep6_coupon.jsonl")

uh = Qwen36UnembedHelper()
sys_p = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)
eng_negs = [str(SNAP_DIR / f"{n}.pt") for n in ("neg_eng_sky", "neg_eng_photo", "neg_eng_code", "neg_eng_hist")]

ck01 = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck02 = str(CKPT_DIR / "edit02_card5_close.pt")
ck06 = str(CKPT_DIR / "edit06_pick_jolly.pt")
base_edits = [ck01, ck02, ck06]


def l39_mlp_only_plan(pos_snaps):
    return [c for c in default_l39_plan(pos_snaps, include_routed=True) if c[0] != "attn"]


def cap_turn(run_id, obs, target_tok, foil_tok, edit_pts=None, max_new_tokens=28):
    resp = call({
        "cmd": "microscope",
        "run_id": run_id,
        "edit_pts": edit_pts if edit_pts is not None else base_edits,
        "system_prompt": sys_p,
        "user_prompt": obs,
        "enable_thinking": False,
        "probe_step": 6,
        "target_tok": target_tok,
        "foil_tok": foil_tok,
        "max_new_tokens": max_new_tokens,
    }, 180)
    if not resp.get("ok"):
        raise RuntimeError(f"mic failed {run_id}: {resp.get('error')}")
    r = resp["result"]
    sn = torch.load(r["snap_path"], map_location="cpu", weights_only=False)
    t6 = uh.tok.decode([sn["gen_ids"][6]]) if len(sn.get("gen_ids", [])) > 6 else "?"
    del sn
    print(f"  [MIC] {run_id:24s} | tok6={t6!r:10s} | m({target_tok}-{foil_tok})={r['margin']:+7.3f} | {r['parse_summary'][:70]}", flush=True)
    return r["snap_path"], float(r["margin"]), t6, r["parse_summary"]


def dump_ep_details(jsonl_path):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal"):
            pr = r["parse_result"]
            print(f"  [T{i:03d} A{r['ante']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


recs6 = [json.loads(l) for l in open(EP6_PATH, encoding="utf-8") if l.strip()]
turns6 = [r for r in recs6 if r.get("type") == "turn"]

# ==============================================================================
# PART 1: Capture exact step-6 shop snapshots WITHOUT edit05!
# ==============================================================================
print("\n=== PART 1: Natural shop behavior WITHOUT edit05 ===", flush=True)
shop_turns = [6, 14, 22, 30, 37, 45, 47]
shop_snaps = {}
shop_tok6 = {}
shop_margins = {}
for ti in shop_turns:
    obs = turns6[ti]["prompt_observation"]
    sp, mg, t6, ps = cap_turn(f"c7_shop_t{ti:02d}", obs, "open", "buy")
    shop_snaps[ti] = sp
    shop_tok6[ti] = t6
    shop_margins[ti] = mg

# Also inspect exact token strings for key shop tool prefixes
for s in ("open", "buy", "next", "rer", "reroll", "sell", "play", "discard", "select", "skip", "pick"):
    ids = uh.tok.encode(s, add_special_tokens=False)
    print(f"  TOK {s:10s} -> {ids} {[uh.tok.decode([x]) for x in ids]}")

# ==============================================================================
# PART 2: Build edit05_v2_buffoon_only.pt (L39.mlp only, zero bleed to T14..T47!)
# ==============================================================================
print("\n=== PART 2: Building edit05_v2_buffoon_only.pt ===", flush=True)
th06 = load_thin_snap(shop_snaps[6], name="t06_buffoon", keep_nondec=True, nondec_cap=48)
prot_shop = ["next", "sell", "select", "skip", "play", "discard", "pick", "<|im_end|>"]
v_op, u_op = uh.v_orth_pair(th06.rms_final, "open", "buy", prot_shop)
pos05 = [PosConstraint(snap=th06, v_per_logit=v_op, u_eval=u_op, desired_shift=(-shop_margins[6] + 4.5), weight=1.0, label="t06_open_buffoon")]
neg05_paths = [shop_snaps[ti] for ti in (14, 22, 30, 37, 45, 47)] + eng_negs
neg05 = []
for pth in neg05_paths:
    thn = load_thin_snap(pth, keep_nondec=True, nondec_cap=48)
    w_n = 6.0 if "c7_shop" in Path(pth).name else 3.0
    neg05.append(NegConstraint(snap=thn, weight=w_n, u_eval=uh.u_pair(thn.rms_final, "open", "buy"), label=Path(pth).stem))

d05v2, m05v2 = solve_joint_moe_wsp(
    pos_constraints=pos05,
    neg_constraints=neg05,
    components=l39_mlp_only_plan([th06]),
    lam_pos=24.0, lam_neg=600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit05v2 L39-MLP-only open Buffoon Pack at 0/5 Jokers (T06) with zero bleed to T14..T47 shops",
)
ck05v2 = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
torch.save({"deltas": d05v2, "meta": m05v2}, ck05v2)
print(f"SAVED {ck05v2} | frob={m05v2['total_frob']} | max_neg={m05v2['max_abs_neg_bleed']}")
print("  POS:", m05v2["pos_report"])
print("  NEG:", m05v2["neg_report"])

# ==============================================================================
# PART 3: Build edit07_no_broke_reroll.pt if T47 calls reroll!
# ==============================================================================
ck07 = None
t47_tok = shop_tok6[47]
if t47_tok.startswith("rer"):
    print(f"\n=== PART 3: Building edit07_no_broke_reroll.pt (ban {t47_tok!r}) ===", flush=True)
    # Re-capture margin of next vs t47_tok on T47
    sp47, m47, _, _ = cap_turn("c7_t47_rer", turns6[47]["prompt_observation"], "next", t47_tok, edit_pts=[ck01, ck02, ck05v2, ck06])
    th47 = load_thin_snap(sp47, name="t47_broke_rer", keep_nondec=True, nondec_cap=48)
    v_nr, u_nr = uh.v_orth_neg_ban(th47.rms_final, t47_tok, ["next", "buy", "open", "sell", "select", "skip", "play", "discard", "pick", "<|im_end|>"])
    pos07 = [PosConstraint(snap=th47, v_per_logit=v_nr, u_eval=u_nr, desired_shift=(-m47 + 4.5), weight=1.0, label="ban_broke_reroll")]
    neg07_paths = [shop_snaps[ti] for ti in (6, 14, 22, 30, 37, 45)] + eng_negs
    neg07 = [NegConstraint(snap=load_thin_snap(p, keep_nondec=True, nondec_cap=48), weight=4.0, u_eval=-uh.w_tok(load_thin_snap(p, keep_nondec=False).rms_final, t47_tok), label=Path(p).stem) for p in neg07_paths]
    d07, m07 = solve_joint_moe_wsp(
        pos_constraints=pos07,
        neg_constraints=neg07,
        components=l39_mlp_only_plan([th47]),
        lam_pos=24.0, lam_neg=400.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
        description=f"Edit07 L39-MLP-only orth_neg_ban({t47_tok!r}) on broke $5 reroll trap",
    )
    ck07 = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
    torch.save({"deltas": d07, "meta": m07}, ck07)
    print(f"SAVED {ck07} | frob={m07['total_frob']} | max_neg={m07['max_abs_neg_bleed']} | pos={m07['pos_report']}")

# ==============================================================================
# PART 4: Build edit08_t14_save_econ.pt (save $7 at A1 R2 shop for Egg + Duo + Swashbuckler!)
# ==============================================================================
print("\n=== PART 4: Building edit08_t14_save_econ.pt ===", flush=True)
t14_tok = shop_tok6[14]
ck08_save = None
if t14_tok != "next":
    sp14, m14, _, _ = cap_turn("c7_t14_save", turns6[14]["prompt_observation"], "next", t14_tok, edit_pts=[ck01, ck02, ck05v2, ck06])
    th14 = load_thin_snap(sp14, name="t14_save", keep_nondec=True, nondec_cap=48)
    v_sv, u_sv = uh.v_orth_pair(th14.rms_final, "next", t14_tok, ["open", "sell", "select", "skip", "play", "discard", "pick", "<|im_end|>"] if t14_tok == "buy" else ["buy", "sell", "select", "skip", "play", "discard", "pick", "<|im_end|>"])
    pos08 = [PosConstraint(snap=th14, v_per_logit=v_sv, u_eval=u_sv, desired_shift=(-m14 + 4.5), weight=1.0, label="t14_save_econ")]
    neg08_paths = [shop_snaps[ti] for ti in (6, 22, 30, 37, 45)] + eng_negs
    neg08 = [NegConstraint(snap=load_thin_snap(p, keep_nondec=True, nondec_cap=48), weight=6.0 if "c7_shop" in Path(p).name else 3.0, u_eval=uh.u_pair(load_thin_snap(p, keep_nondec=False).rms_final, "next", t14_tok), label=Path(p).stem) for p in neg08_paths]
    d08, m08 = solve_joint_moe_wsp(
        pos_constraints=pos08,
        neg_constraints=neg08,
        components=l39_mlp_only_plan([th14]),
        lam_pos=24.0, lam_neg=600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
        description="Edit08 L39-MLP-only save econ at A1 R2 shop ($7, weak shop, already has Jolly) for Ante 2 Egg+Duo+Swashbuckler",
    )
    ck08_save = str(CKPT_DIR / "edit08_t14_save_econ.pt")
    torch.save({"deltas": d08, "meta": m08}, ck08_save)
    print(f"SAVED {ck08_save} | frob={m08['total_frob']} | max_neg={m08['max_abs_neg_bleed']}")
    print("  POS:", m08["pos_report"])
    print("  NEG:", m08["neg_report"])

# ==============================================================================
# PART 5: Quick High-Card-with-Discards -> discard separability + LOOCV audit
# ==============================================================================
print("\n=== PART 5: High-Card-with-Discards -> discard LOOCV audit ===", flush=True)
hc_turns = [26, 28, 35, 43, 51, 52]
pair_turns = [10, 13, 18, 20, 27, 34, 36, 41, 42, 50, 53]
hc_snaps, hc_m = [], []
for ti in hc_turns:
    sp, mg, t6, _ = cap_turn(f"c7_hc_t{ti:02d}", turns6[ti]["prompt_observation"], "discard", "play", max_new_tokens=16)
    hc_snaps.append((ti, sp, mg))
pair_snaps = []
for ti in pair_turns:
    sp, mg, t6, _ = cap_turn(f"c7_pr_t{ti:02d}", turns6[ti]["prompt_observation"], "discard", "play", max_new_tokens=16)
    pair_snaps.append((ti, sp, mg))

th_hcs = [load_thin_snap(sp, name=f"hc_t{ti}", keep_nondec=True, nondec_cap=32) for ti, sp, _ in hc_snaps]
th_prs = [load_thin_snap(sp, name=f"pr_t{ti}", keep_nondec=True, nondec_cap=32) for ti, sp, _ in pair_snaps]
th_engs = [load_thin_snap(p, keep_nondec=True, nondec_cap=32) for p in eng_negs]

prot_hand = ["open", "buy", "next", "sell", "select", "skip", "pick", "<|im_end|>"]
pos_hc = []
for (ti, sp, mg), th in zip(hc_snaps, th_hcs):
    v, u = uh.v_orth_pair(th.rms_final, "discard", "play", prot_hand)
    pos_hc.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(4.0, -mg + 3.0), weight=1.0, label=f"hc_t{ti}"))
neg_hc = [NegConstraint(snap=th, weight=5.0, u_eval=uh.u_pair(th.rms_final, "discard", "play"), label=th.name) for th in th_prs] + \
         [NegConstraint(snap=th, weight=2.0, u_eval=uh.u_pair(th.rms_final, "discard", "play"), label=th.name) for th in th_engs]

comps_hc = l39_mlp_only_plan(th_hcs)
d_hc, m_hc = solve_joint_moe_wsp(
    pos_constraints=pos_hc, neg_constraints=neg_hc, components=comps_hc,
    lam_pos=20.0, lam_neg=400.0, lam_nondec=20.0, lam_ridge=2.0, max_layer_frac=0.45,
    description="Edit09 L39-MLP-only discard on High Card hands with D>=1 (whitened against Pair/2P/3K plays)",
)
# LOOCV on hc_turns
loo_scores = []
for hi in range(len(pos_hc)):
    tr = [p for i, p in enumerate(pos_hc) if i != hi]
    dl, _ = solve_joint_moe_wsp(pos_constraints=tr, neg_constraints=neg_hc, components=comps_hc,
                                lam_pos=20.0, lam_neg=400.0, lam_nondec=20.0, lam_ridge=2.0, max_layer_frac=0.45)
    oos = eval_deltas_on_thin(dl, pos_hc[hi].snap, pos_hc[hi].u_eval)
    loo_scores.append((pos_hc[hi].label, round(oos, 3)))
ck09_hc = str(CKPT_DIR / "edit09_hc_discard.pt")
torch.save({"deltas": d_hc, "meta": {**m_hc, "loocv": loo_scores}}, ck09_hc)
print(f"SAVED {ck09_hc} | frob={m_hc['total_frob']} | max_neg={m_hc['max_abs_neg_bleed']}")
print("  POS:", m_hc["pos_report"])
print("  LOOCV:", loo_scores)

# ==============================================================================
# PART 6: RUN LIVE EPISODES! ep7a (natural buy) & ep7b (T14 econ save)
# ==============================================================================
elist_a = [ck01, ck02, ck05v2, ck06] + ([ck07] if ck07 else [])
print("\n==================== RUNNING ep7a_smartshop ====================", flush=True)
r7a = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep7a_smartshop",
    "edit_pts": elist_a, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 350, "stop_on_ante8_win": True,
}, 600)
print("EP7A", json.dumps(r7a["result"], indent=2))
summarize_ep(r7a["result"]["jsonl_path"])
dump_ep_details(r7a["result"]["jsonl_path"])

if ck08_save:
    recs7a = [json.loads(l) for l in open(r7a["result"]["jsonl_path"], encoding="utf-8") if l.strip()]
    t7a = [x for x in recs7a if x.get("type") == "turn"]
    fork_t14 = next((i for i, tr in enumerate(t7a) if tr.get("phase") == "shop" and tr.get("ante") == 1 and tr.get("round") == 2), 14)
    elist_b = elist_a + [ck08_save]
    print(f"\n==================== RUNNING ep7b_save_econ (forked T{fork_t14:03d}) ====================", flush=True)
    r7b = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep7b_save_econ",
        "edit_pts": elist_b, "enable_thinking": False,
        "resume_from_jsonl": r7a["result"]["jsonl_path"], "resume_turn": fork_t14,
        "max_new_tokens": 96, "max_turns": 350, "stop_on_ante8_win": True,
    }, 600)
    print("EP7B", json.dumps(r7b["result"], indent=2))
    summarize_ep(r7b["result"]["jsonl_path"])
    dump_ep_details(r7b["result"]["jsonl_path"])

# Quick English control check on full stack
best_elist = elist_b if (ck08_save and r7b["result"]["blinds_beaten"] >= r7a["result"]["blinds_beaten"]) else elist_a
print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
reng = call({"cmd": "english_control", "edit_pts": best_elist, "max_new_tokens": 48}, 180)
print("ENG_CTRL", json.dumps(reng["result"], indent=2))
