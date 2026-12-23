"""Cycle 15: Fix T031 double-sell bug on BOTH ep14a (Jolly+Egg+Swashbuckler) and ep14b (Jolly+Lusty+The Duo X2!),
then race BOTH COLD FROM TURN 0 straight into Ante 4-8!"""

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
EP14A_PATH = Path("/content/wsp_work/results/episodes/ep14a_egg_swash_cold.jsonl")
EP14B_PATH = Path("/content/wsp_work/results/episodes/ep14b_the_duo_x2.jsonl")
EP13B_PATH = Path("/content/wsp_work/results/episodes/ep13b_sell_swash.jsonl")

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
ck15c  = str(CKPT_DIR / "edit15c_t30_buy_duo.pt")
base13 = [ck01, ck01cv2, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13]


def l39_mlp_only_plan(pos_snaps):
    return [c for c in default_l39_plan(pos_snaps, include_routed=True) if c[0] != "attn"]


def cap6(run_id, obs, edit_pts, target_tok, foil_tok):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 24,
    }, 120)["result"]
    print(f"  [CAP6] {run_id:24s} m({target_tok}-{foil_tok})={r['margin']:+7.3f}", flush=True)
    return r["snap_path"], float(r["margin"])


def dump_details(jsonl_path, min_ante=3):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if (r["phase"] in ("shop", "pack_opening", "blind_select") and int(r.get("ante", 1)) >= 2) or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t14a = [r for r in (json.loads(l) for l in open(EP14A_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t14b = [r for r in (json.loads(l) for l in open(EP14B_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t13b = [r for r in (json.loads(l) for l in open(EP13B_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Capture T031 from BOTH ep14a ($1, Jolly+Egg+Swash) and ep14b ($0, Jolly+Lusty+The Duo) + rebuild edit15_v3!
print("=== PART 1: Rebuild edit15_v3_t29_sell.pt (protect BOTH T031 states!) ===", flush=True)
sp29 = str(SNAP_DIR / "c14_t29_sell.pt")
m29_raw = torch.load(sp29, map_location="cpu", weights_only=False)["final_margin"]
sp31a, _ = cap6("c15_n_t31a", t14a[31]["prompt_observation"], base13, "sell", "next")
sp31b, _ = cap6("c15_n_t31b", t14b[31]["prompt_observation"], base13, "sell", "next")
sp34a, _ = cap6("c15_n_t34a", t14a[34]["prompt_observation"], base13, "sell", "next")
sp41a, _ = cap6("c15_n_t41a", t14a[41]["prompt_observation"], base13, "sell", "next")
sp47a, _ = cap6("c15_n_t47a", t14a[47]["prompt_observation"], base13, "sell", "next")

neg_paths_15 = [sp31a, sp31b, sp34a, sp41a, sp47a] + [
    str(SNAP_DIR / f"c14_n15_t{ti:02d}.pt") for ti in (8, 15, 23, 31, 41, 47, 56, 14, 20)
]
neg15 = []
for p in neg_paths_15:
    if Path(p).exists():
        th = load_thin_snap(p, keep_nondec=True, nondec_cap=24)
        w = 18.0 if "c15_n_t31" in Path(p).name else 10.0
        neg15.append(NegConstraint(snap=th, weight=w, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=Path(p).stem))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=24)
    neg15.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=Path(p).stem))

th29 = load_thin_snap(sp29, name="t29_sell", keep_nondec=True, nondec_cap=48)
v15, u15 = uh.v_orth_pair(th29.rms_final, "sell", "next", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
pos15 = [PosConstraint(snap=th29, v_per_logit=v15, u_eval=u15, desired_shift=max(5.5, -float(m29_raw) + 4.5), weight=1.0, label="t29_sell")]
d15v3, m15v3 = solve_joint_moe_wsp(
    pos_constraints=pos15, neg_constraints=neg15, components=l39_mlp_only_plan([th29]),
    lam_pos=32.0, lam_neg=1400.0, lam_nondec=24.0, lam_ridge=1.2, max_layer_frac=0.45,
    description="Edit15v3 L39-MLP-only sell at T029 ($3) heavily protected against T031a/T031b double-sell!",
)
ck15v3 = str(CKPT_DIR / "edit15_v3_t29_sell.pt")
torch.save({"deltas": d15v3, "meta": m15v3}, ck15v3)
print(f"SAVED {ck15v3} | frob={m15v3['total_frob']} | max_neg={m15v3['max_abs_neg_bleed']} | pos={m15v3['pos_report']}")
print("  T31 BLEED:", [x for x in m15v3["neg_report"] if "t31" in x["label"]])

# 2. LIVE RACE A: ep15a_egg_swash (COLD T0: Jolly + Egg + Swashbuckler + Pair Lv2!)
elist_a = base13 + [ck15v3, ck15b]
print("\n==================== RACE A: ep15a_egg_swash (COLD T0) ====================", flush=True)
r15a = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep15a_egg_swash",
    "edit_pts": elist_a, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 600, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP15A", json.dumps(r15a, indent=2), flush=True)
summarize_ep(r15a["jsonl_path"])

# 3. LIVE RACE B: ep15b_the_duo_x2 (COLD T0: Jolly + Lusty + The Duo X2 + Pair Lv2!)
elist_b = base13 + [ck15v3, ck15c]
print("\n==================== RACE B: ep15b_the_duo_x2 (COLD T0) ====================", flush=True)
r15b = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep15b_the_duo_x2",
    "edit_pts": elist_b, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 600, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP15B", json.dumps(r15b, indent=2), flush=True)
summarize_ep(r15b["jsonl_path"])

best_r, best_e = (r15b, elist_b) if r15b["blinds_beaten"] >= r15a["blinds_beaten"] else (r15a, elist_a)
print(f"\n=== FULL DETAILS OF WINNER: {best_r['run_id']} (Ante {best_r['final_ante']}, {best_r['blinds_beaten']} blinds, best={best_r['best_hand_str']}) ===", flush=True)
dump_details(best_r["jsonl_path"], min_ante=max(4, int(best_r["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": best_e, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
