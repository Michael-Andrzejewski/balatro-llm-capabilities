"""Cycle 11: Fix T021 (open Celestial Pack [0] -> pick Mercury [2] after buying Egg [1] at T020,
and protect buy_card[0]-only shops from edit11), then run cold Turn-0 ep11_egg_swash_climb toward Ante 4-8!"""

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
CACHE_DIR = Path("/content/wsp_work/cache")
EP10_PATH = Path("/content/wsp_work/results/episodes/ep10_egg_swash_mercury.jsonl")
EP8C_PATH = Path("/content/wsp_work/results/episodes/ep8c_nohc_legalbuy1.jsonl")
EP6_PATH = Path("/content/wsp_work/results/episodes/ep6_coupon.jsonl")

uh = Qwen36UnembedHelper()
sys_p = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_negs = nb["eng"]

ck01 = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck02 = str(CKPT_DIR / "edit02_card5_close.pt")
ck05v2 = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
ck06 = str(CKPT_DIR / "edit06_pick_jolly.pt")
ck07 = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
ck10 = str(CKPT_DIR / "edit10_legal_buy1.pt")
ck11v2 = str(CKPT_DIR / "edit11_v2_buy_egg.pt")
ck12 = str(CKPT_DIR / "edit12_pick_mercury_pair.pt")
base = [ck01, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12]


def l39_mlp_only_plan(pos_snaps):
    return [c for c in default_l39_plan(pos_snaps, include_routed=True) if c[0] != "attn"]


def cap_step(run_id, obs, edit_pts, probe_step, target_tok, foil_tok):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": probe_step, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 32,
    }, 120)["result"]
    print(f"  [CAP] {run_id:24s} step={probe_step:2d} m({target_tok}-{foil_tok})={r['margin']:+7.3f} | {r['parse_summary'][:60]}", flush=True)
    return r["snap_path"], float(r["margin"])


t10 = [r for r in (json.loads(l) for l in open(EP10_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t8c = [r for r in (json.loads(l) for l in open(EP8C_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t6  = [r for r in (json.loads(l) for l in open(EP6_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Capture T021 (after buying Egg: $4, only [0] The Devil $3 in cards, [0] Celestial Pack $4 in boosters!)
print("=== PART 1: Build edit13_open_celestial_over_tarot.pt ===", flush=True)
sp21, m21 = cap_step("c11_t21_open", t10[21]["prompt_observation"], base, 6, "open", "buy")
# Capture step-6 negatives for shops where we MUST buy_card (not open_booster!):
# t10[14] (Lusty), t10[20] (Egg), t8c[29] (Swashbuckler $4), t6[30] (Duo/Swash), t6[37] (Lusty), t6[45] (Throwback)
buy_neg_specs = [
    ("c11_nb_t14", t10[14]["prompt_observation"]),
    ("c11_nb_t20", t10[20]["prompt_observation"]),
    ("c11_nb_t29", t8c[29]["prompt_observation"]),
    ("c11_nb_t30", t6[30]["prompt_observation"]),
    ("c11_nb_t37", t6[37]["prompt_observation"]),
    ("c11_nb_t45", t6[45]["prompt_observation"]),
    ("c11_nb_t08", t10[8]["prompt_observation"]),   # broke next_round
    ("c11_nb_t15", t10[15]["prompt_observation"]),  # broke next_round
    ("c11_nb_t01", t10[1]["prompt_observation"]),   # selecting_hand
]
neg13 = []
for lbl, ob in buy_neg_specs:
    sp, _ = cap_step(lbl, ob, base, 6, "open", "buy")
    thn = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=32)
    neg13.append(NegConstraint(snap=thn, weight=8.0, u_eval=uh.u_pair(thn.rms_final, "open", "buy"), label=lbl))
for pth in eng_negs:
    thn = load_thin_snap(pth, keep_nondec=True, nondec_cap=32)
    neg13.append(NegConstraint(snap=thn, weight=3.0, u_eval=uh.u_pair(thn.rms_final, "open", "buy"), label=Path(pth).stem))

th21 = load_thin_snap(sp21, name="t21_open_celest", keep_nondec=True, nondec_cap=48)
v13, u13 = uh.v_orth_pair(th21.rms_final, "open", "buy", ["next", "sell", "select", "skip", "play", "discard", "pick", "<|im_end|>"])
pos13 = [PosConstraint(snap=th21, v_per_logit=v13, u_eval=u13, desired_shift=max(4.5, -m21 + 4.5), weight=1.0, label="t21_open_celest")]

d13, m13 = solve_joint_moe_wsp(
    pos_constraints=pos13, neg_constraints=neg13, components=l39_mlp_only_plan([th21]),
    lam_pos=24.0, lam_neg=900.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit13 L39-MLP-only open Celestial Pack [0] over buying Tarot [0] The Devil when Jokers 3/5 & $4",
)
ck13 = str(CKPT_DIR / "edit13_open_celestial_over_tarot.pt")
torch.save({"deltas": d13, "meta": m13}, ck13)
print(f"SAVED {ck13} | frob={m13['total_frob']} | max_neg={m13['max_abs_neg_bleed']} | pos={m13['pos_report']}")

# 2. Verify T021 live (make sure it picks open_booster{'index': 0}, NOT index 1!)
r_chk = call({
    "cmd": "microscope", "run_id": "c11_t21_verify", "edit_pts": base + [ck13],
    "system_prompt": sys_p, "user_prompt": t10[21]["prompt_observation"], "enable_thinking": False,
    "probe_step": 6, "target_tok": "open", "foil_tok": "buy", "max_new_tokens": 32,
}, 120)["result"]
print(f"LIVE VERIFY T021: margin={r_chk['margin']:+.3f} | {r_chk['parse_summary']}", flush=True)

# 3. Run COLD TURN-0 ep11_egg_swash_climb!
elist11 = base + [ck13]
print("\n==================== RUNNING ep11_egg_swash_climb (COLD T0) ====================", flush=True)
r11 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep11_egg_swash_climb",
    "edit_pts": elist11, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 500, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP11", json.dumps(r11, indent=2), flush=True)
summarize_ep(r11["jsonl_path"])

recs = [json.loads(l) for l in open(r11["jsonl_path"], encoding="utf-8") if l.strip()]
turns = [x for x in recs if x.get("type") == "turn"]
for i, r in enumerate(turns):
    if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal") or int(r.get("ante", 1)) >= max(3, int(r11["final_ante"])):
        pr = r["parse_result"]
        sd = r.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
        for ln in r["prompt_observation"].splitlines():
            if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                print("    ", ln)
