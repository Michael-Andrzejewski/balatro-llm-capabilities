"""Cycle 8: Fix buy_card[1] unaffordable-[0] forfeit (edit10_legal_buy1), activate edit09_hc_discard,
and race ep8a (natural buy + hc_discard) vs ep8b (T14 econ save + hc_discard -> Duo + Swashbuckler)."""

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
    load_thin_snap,
    solve_joint_moe_wsp,
)
from src.wsp_ops import summarize_ep

SNAP_DIR = Path("/content/wsp_work/results/snapshots")
CKPT_DIR = Path("/content/wsp_work/checkpoints")
EP7A_PATH = Path("/content/wsp_work/results/episodes/ep7a_smartshop.jsonl")
EP7B_PATH = Path("/content/wsp_work/results/episodes/ep7b_save_econ.jsonl")
EP6_PATH = Path("/content/wsp_work/results/episodes/ep6_coupon.jsonl")

uh = Qwen36UnembedHelper()
sys_p = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)
eng_negs = [str(SNAP_DIR / f"{n}.pt") for n in ("neg_eng_sky", "neg_eng_photo", "neg_eng_code", "neg_eng_hist")]

ck01 = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck02 = str(CKPT_DIR / "edit02_card5_close.pt")
ck05v2 = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
ck06 = str(CKPT_DIR / "edit06_pick_jolly.pt")
ck07 = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
ck08 = str(CKPT_DIR / "edit08_t14_save_econ.pt")
ck09 = str(CKPT_DIR / "edit09_hc_discard.pt")

base_a = [ck01, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else [])


def l39_mlp_only_plan(pos_snaps):
    return [c for c in default_l39_plan(pos_snaps, include_routed=True) if c[0] != "attn"]


def dump_details(jsonl_path, show_hands_from_ante=5):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal") or int(r.get("ante", 1)) >= show_hands_from_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


# 0. Inspect edit09_hc_discard meta from Cycle 7
m09 = torch.load(ck09, map_location="cpu", weights_only=False)["meta"]
print("=== EDIT09_HC_DISCARD META ===")
print(f"  frob={m09['total_frob']} max_neg={m09['max_abs_neg_bleed']} loocv={m09.get('loocv')}")
print("  pos:", m09["pos_report"])

# 1. Build edit10_legal_buy1.pt (fix buy_card[0] illegal when LEGAL TOOLS only allows buy_card[1]!)
print("\n=== PART 1: Building edit10_legal_buy1.pt ===", flush=True)
t7a = [r for r in (json.loads(l) for l in open(EP7A_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
# Trace T029 (LEGAL TOOLS: buy_card[1], ..., model emitted buy_card(0))
def cap_digit0_step(run_id, obs, edit_pts, target_tok="1", foil_tok="0"):
    r0 = call({
        "cmd": "microscope", "run_id": f"{run_id}_tr", "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 32,
    }, 120)["result"]
    sn0 = torch.load(r0["snap_path"], map_location="cpu", weights_only=False)
    gids = sn0["gen_ids"]
    id0 = uh.token_id("0")
    hits = [i for i, x in enumerate(gids) if i >= 7 and x == id0]
    step = hits[0] if hits else 10
    del sn0
    r1 = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": step, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 32,
    }, 120)["result"]
    print(f"  [CAP] {run_id:24s} step={step} margin({target_tok}-{foil_tok})={r1['margin']:+7.3f} | {r1['parse_summary'][:65]}", flush=True)
    return r1["snap_path"], float(r1["margin"]), step

# Positives: T029 (buy_card[1] only), AND ep6 T030/T037 (also buy_card[1] only!)
t6 = [r for r in (json.loads(l) for l in open(EP6_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
pos_b1_obs = [
    ("t7a_29_b1", t7a[29]["prompt_observation"]),
    ("t6_30_b1",  t6[30]["prompt_observation"]),
    ("t6_37_b1",  t6[37]["prompt_observation"]),
]
neg_b0_obs = [
    ("t7a_06_op0", t7a[6]["prompt_observation"]),
    ("t7a_07_pk0", t7a[7]["prompt_observation"]),
    ("t7a_14_b0",  t7a[14]["prompt_observation"]),
    ("t7a_20_b0",  t7a[20]["prompt_observation"]),
]

pos10 = []
for lbl, ob in pos_b1_obs:
    sp, mg, st = cap_digit0_step(f"c8_{lbl}", ob, base_a, "1", "0")
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=48)
    v, u = uh.v_orth_pair(th.rms_final, "1", "0", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
    pos10.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(4.5, -mg + 4.5), weight=1.0, label=lbl))

neg10 = []
for lbl, ob in neg_b0_obs:
    sp, mg, st = cap_digit0_step(f"c8_{lbl}", ob, base_a, "1", "0")
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=48)
    neg10.append(NegConstraint(snap=th, weight=6.0, u_eval=uh.u_pair(th.rms_final, "1", "0"), label=lbl))
for ep in eng_negs:
    th = load_thin_snap(ep, keep_nondec=True, nondec_cap=48)
    neg10.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "1", "0"), label=Path(ep).stem))

d10, m10 = solve_joint_moe_wsp(
    pos_constraints=pos10, neg_constraints=neg10,
    components=l39_mlp_only_plan([p.snap for p in pos10]),
    lam_pos=24.0, lam_neg=600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit10 L39-MLP-only legal buy_card[1] when only [1] is affordable (protects legal index 0)",
)
ck10 = str(CKPT_DIR / "edit10_legal_buy1.pt")
torch.save({"deltas": d10, "meta": m10}, ck10)
print(f"SAVED {ck10} | frob={m10['total_frob']} | max_neg={m10['max_abs_neg_bleed']}")
print("  POS:", m10["pos_report"])
print("  NEG:", m10["neg_report"])

# 2. RACE A: ep8a_hc_natural (cold Turn-0 with edit09_hc_discard + edit10_legal_buy1!)
elist_8a = base_a + [ck10, ck09]
print("\n==================== RACE A: ep8a_hc_natural (COLD T0) ====================", flush=True)
r8a = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep8a_hc_natural",
    "edit_pts": elist_8a, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 350, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP8A", json.dumps(r8a, indent=2))
summarize_ep(r8a["jsonl_path"])

# 3. RACE B: ep8b_hc_save_t14 (forked from ep8a at A1 R2 shop if it reached it, else cold!)
t8a = [r for r in (json.loads(l) for l in open(r8a["jsonl_path"], encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
fk_t14 = next((i for i, tr in enumerate(t8a) if tr.get("phase") == "shop" and tr.get("ante") == 1 and tr.get("round") == 2), None)
elist_8b = base_a + [ck10, ck09, ck08]
print(f"\n==================== RACE B: ep8b_hc_save_t14 (fork={fk_t14}) ====================", flush=True)
req8b = {
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep8b_hc_save_t14",
    "edit_pts": elist_8b, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 350, "stop_on_ante8_win": True,
}
if fk_t14 is not None:
    req8b["resume_from_jsonl"] = r8a["jsonl_path"]
    req8b["resume_turn"] = fk_t14
r8b = call(req8b, 600)["result"]
print("EP8B", json.dumps(r8b, indent=2))
summarize_ep(r8b["jsonl_path"])

# 4. RACE C (only if both A and B died before Ante 4): ep8c_nohc_legalbuy1 forked from ep7a at T029!
best_r = r8b if r8b["blinds_beaten"] > r8a["blinds_beaten"] else r8a
best_e = elist_8b if r8b["blinds_beaten"] > r8a["blinds_beaten"] else elist_8a
if best_r["blinds_beaten"] < 9:
    elist_8c = base_a + [ck10]
    print("\n==================== RACE C: ep8c_nohc_legalbuy1 (fork ep7a T029) ====================", flush=True)
    r8c = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep8c_nohc_legalbuy1",
        "edit_pts": elist_8c, "enable_thinking": False,
        "resume_from_jsonl": str(EP7A_PATH), "resume_turn": 29,
        "max_new_tokens": 96, "max_turns": 350, "stop_on_ante8_win": True,
    }, 600)["result"]
    print("EP8C", json.dumps(r8c, indent=2))
    summarize_ep(r8c["jsonl_path"])
    if r8c["blinds_beaten"] > best_r["blinds_beaten"]:
        best_r, best_e = r8c, elist_8c

print(f"\n=== DETAILED LOG OF BEST RUN: {best_r['run_id']} (Ante {best_r['final_ante']}, {best_r['blinds_beaten']} blinds, best={best_r['best_hand_str']}) ===", flush=True)
dump_details(best_r["jsonl_path"], show_hands_from_ante=max(2, int(best_r["final_ante"])))
