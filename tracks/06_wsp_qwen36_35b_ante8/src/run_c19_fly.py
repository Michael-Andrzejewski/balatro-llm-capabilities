"""Cycle 19: Boost T029 margin in edit15_v5_exact_sells (so T029 sells Lusty, T056 sells Throwback,
T057 buys Burglar, AND T063 keeps Egg + Swashbuckler + Burglar!), verify all 4 turns live,
then launch COLD Turn-0 ep19_ante6_7_8_cold straight through Ante 5-8!"""

import json
from pathlib import Path
import torch

from src.call_worker import call
from src.human_balatro_env import build_system_prompt
from src.solver_35b import (
    NegConstraint,
    PosConstraint,
    Qwen36UnembedHelper,
    load_thin_snap,
    solve_joint_moe_wsp,
)
from src.wsp_ops import summarize_ep

SNAP_DIR = Path("/content/wsp_work/results/snapshots")
CKPT_DIR = Path("/content/wsp_work/checkpoints")
CACHE_DIR = Path("/content/wsp_work/cache")
EP16B_PATH = Path("/content/wsp_work/results/episodes/ep16b_burglar_7hands.jsonl")

uh = Qwen36UnembedHelper()
sys_p = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_negs = nb["eng"]

ck01   = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck01cv2= str(CKPT_DIR / "edit01c_v2_ban_select.pt")
ck02   = str(CKPT_DIR / "edit02_card5_close.pt")
ck05v2 = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
ck06   = str(CKPT_DIR / "edit06_pick_jolly.pt")
ck07   = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
ck10   = str(CKPT_DIR / "edit10_legal_buy1.pt")
ck11v2 = str(CKPT_DIR / "edit11_v2_buy_egg.pt")
ck12   = str(CKPT_DIR / "edit12_pick_mercury_pair.pt")
ck13   = str(CKPT_DIR / "edit13_open_celestial_over_tarot.pt")
ck15b  = str(CKPT_DIR / "edit15b_sell_idx1_lusty.pt")
ck17v2 = str(CKPT_DIR / "edit17_v2_buy_burglar.pt")

base_no15 = [ck01, ck01cv2, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13, ck15b, ck17v2]


def l39_mlp_only_plan(pos_snaps, min_hit=1):
    plan = [("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    counts = {}
    for ps in pos_snaps:
        for (li, ei) in ps.routed.keys():
            if li == 39:
                counts[ei] = counts.get(ei, 0) + 1
    for ei, c in sorted(counts.items()):
        if c >= min_hit:
            plan.append(("routed", (39, ei), f"model.layers.39.mlp.experts.down_proj.{ei}"))
    return plan


def cap6(run_id, obs, edit_pts, target_tok="sell", foil_tok="next"):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 28,
    }, 120)["result"]
    print(f"  [CAP6] {run_id:24s} m({target_tok}-{foil_tok})={r['margin']:+7.3f}", flush=True)
    return r["snap_path"], float(r["margin"])


def dump_details(jsonl_path, min_ante=4):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if (r["phase"] in ("shop", "pack_opening", "blind_select") and int(r.get("ante", 1)) >= 4) or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t16b = [r for r in (json.loads(l) for l in open(EP16B_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Measure live margins on base_no15 (including ck17v2!) for T029, T056, T063, T077
print("=== PART 1: Measure exact margins on base_no15 (with ck17v2) ===", flush=True)
sp29, m29 = cap6("c19_p_t29", t16b[29]["prompt_observation"], base_no15)
sp56, m56 = cap6("c19_p_t56", t16b[56]["prompt_observation"], base_no15)
sp63, m63 = cap6("c19_n_t63", t16b[63]["prompt_observation"], base_no15)
sp77, m77 = cap6("c19_n_t77", t16b[77]["prompt_observation"], base_no15)

# Build edit15_v5_exact_sells.pt with strong T029/T056 targets AND explicit negative pushes on T063/T077/syn5-7!
pos15 = []
for lbl, sp, mg, extra in [("t29_sell_lusty", sp29, m29, 5.5), ("t56_sell_throwback", sp56, m56, 4.5)]:
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=48)
    v, u = uh.v_orth_pair(th.rms_final, "sell", "next", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
    pos15.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(5.5, -mg + extra), weight=1.5 if "t29" in lbl else 1.0, label=lbl))

# Also put NEGATIVE desired_shift (-3.5) on T063, T077, syn5, syn6, syn7 IN THE SAME JOINT SOLVE (zero conflict with T029/T056!)
for lbl, sp_p in [("keep_t63", sp63), ("keep_t77", sp77),
                  ("keep_syn5", str(SNAP_DIR / "c17_neg_syn5.pt")),
                  ("keep_syn6", str(SNAP_DIR / "c17_neg_syn6.pt")),
                  ("keep_syn7", str(SNAP_DIR / "c17_neg_syn7.pt"))]:
    if Path(sp_p).exists():
        th = load_thin_snap(sp_p, name=lbl, keep_nondec=True, nondec_cap=24)
        v, u = uh.v_orth_pair(th.rms_final, "sell", "next", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
        pos15.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=-3.5, weight=1.0, label=lbl))

neg15 = []
for lbl in ("c17_neg_t08", "c17_neg_t15", "c17_neg_t23", "c17_neg_t51", "c17_neg_t58", "c17_neg_t70", "c17_neg_t80", "c15_n_t31a", "c15_n_t31b"):
    p = SNAP_DIR / f"{lbl}.pt"
    if p.exists():
        th = load_thin_snap(str(p), keep_nondec=True, nondec_cap=24)
        neg15.append(NegConstraint(snap=th, weight=14.0 if "t31" in lbl else 10.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=lbl))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=24)
    neg15.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=Path(p).stem))

d15v5, m15v5 = solve_joint_moe_wsp(
    pos_constraints=pos15, neg_constraints=neg15, components=l39_mlp_only_plan([p.snap for p in pos15[:2]], min_hit=1),
    lam_pos=32.0, lam_neg=1200.0, lam_nondec=24.0, lam_ridge=1.2, max_layer_frac=0.45,
    description="Edit15v5 Joint L39-MLP-only: +sell on T029/T056 AND -sell (+next) on T063/T077/syn5-7 simultaneously!",
)
ck15v5 = str(CKPT_DIR / "edit15_v5_exact_sells.pt")
torch.save({"deltas": d15v5, "meta": m15v5}, ck15v5)
print(f"SAVED {ck15v5} | frob={m15v5['total_frob']} | max_neg={m15v5['max_abs_neg_bleed']}")
print("  POS:", m15v5["pos_report"])

elist19 = base_no15 + [ck15v5]

# Live verify T029 (+), T056 (+), T063 (-), T077 (-), T057 (buy_card[0] Burglar!)
print("\n=== LIVE VERIFY T029 / T056 / T063 / T077 ===", flush=True)
cap6("c19_v_t29", t16b[29]["prompt_observation"], elist19)
cap6("c19_v_t56", t16b[56]["prompt_observation"], elist19)
cap6("c19_v_t63", t16b[63]["prompt_observation"], elist19)
cap6("c19_v_t77", t16b[77]["prompt_observation"], elist19)

# 2. RUN COLD TURN-0 ep19_ante6_7_8_cold!
print("\n==================== RUNNING ep19_ante6_7_8_cold (COLD T0) ====================", flush=True)
r19 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep19_ante6_7_8_cold",
    "edit_pts": elist19, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 800, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP19", json.dumps(r19, indent=2), flush=True)
summarize_ep(r19["jsonl_path"])
dump_details(r19["jsonl_path"], min_ante=max(4, int(r19["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist19, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
