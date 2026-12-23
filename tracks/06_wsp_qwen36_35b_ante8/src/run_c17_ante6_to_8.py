"""Cycle 17: Protect Egg ($20+) and Burglar (+3 hands = 7 hands/blind!) from edit15_v3 accidental sells!
Build edit15_v4_exact_sells.pt (sell ONLY at T029 Lusty->Swash and T056 Throwback->Burglar;
NEVER sell at T063/T077 or any Ante 4-8 shop holding Egg + Swashbuckler + Burglar!).
Then run COLD Turn-0 ep17_egg_swash_burglar straight into Ante 6-8!
"""

import json
import re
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
EP16B_PATH = Path("/content/wsp_work/results/episodes/ep16b_burglar_7hands.jsonl")
EP16A_PATH = Path("/content/wsp_work/results/episodes/ep16a_ante5plus_cold.jsonl")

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
ck16   = str(CKPT_DIR / "edit16_legal_buy0_only.pt")
ck17   = str(CKPT_DIR / "edit17_t57_buy_burglar.pt")

# Base WITHOUT edit15_v3!
base_no15 = [ck01, ck01cv2, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13, ck15b, ck16, ck17]


def l39_mlp_only_plan(pos_snaps):
    plan = [("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    counts = {}
    for ps in pos_snaps:
        for (li, ei) in ps.routed.keys():
            if li == 39:
                counts[ei] = counts.get(ei, 0) + 1
    for ei, c in sorted(counts.items()):
        if c >= 1:
            plan.append(("routed", (39, ei), f"model.layers.39.mlp.experts.down_proj.{ei}"))
    return plan


def cap6(run_id, obs, edit_pts, target_tok="sell", foil_tok="next"):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 28,
    }, 120)["result"]
    print(f"  [CAP6] {run_id:24s} m({target_tok}-{foil_tok})={r['margin']:+7.3f} | {r['parse_summary'][:55]}", flush=True)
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


# Quick summary of ep16a too
if EP16A_PATH.exists():
    recs16a = [json.loads(l) for l in open(EP16A_PATH, encoding="utf-8") if l.strip()]
    ft16a = next((r for r in recs16a if r.get("type") in ("episode_footer", "episode_summary")), {})
    print(f"[PRIOR] ep16a_ante5plus_cold: ante={ft16a.get('final_ante')} blinds={ft16a.get('blinds_beaten')} best={ft16a.get('best_hand_str')} legal={ft16a.get('legal_turns')}/{ft16a.get('total_model_turns')} errs={ft16a.get('error_breakdown')}")

t16b = [r for r in (json.loads(l) for l in open(EP16B_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Capture T029 & T056 (ONLY two wanted sells!) and ALL unwanted broke-shop sells (T063 Egg, T077 Burglar, etc.!)
print("\n=== PART 1: Build edit15_v4_exact_sells.pt ===", flush=True)
sp29, m29 = cap6("c17_pos_t29", t16b[29]["prompt_observation"], base_no15)
sp56, m56 = cap6("c17_pos_t56", t16b[56]["prompt_observation"], base_no15)

obs63 = t16b[63]["prompt_observation"]
obs77 = t16b[77]["prompt_observation"]
# Synthetic Ante 5-7 broke-shop variants holding Egg + Swashbuckler + Burglar so we NEVER sell them later!
def mk_keep_var(o, ante_n, cash_n, egg_sell, swash_m):
    s = re.sub(r"A4 \| \$2", f"A{ante_n} | ${cash_n}", o)
    s = re.sub(r"Ante 4", f"Ante {ante_n}", s)
    s = re.sub(r"\[sell:\$20\]", f"[sell:${egg_sell}]", s)
    s = re.sub(r"\(now:\+26M\)", f"(now:+{swash_m}M)", s)
    return s

neg_obs_list = [
    ("t08",  t16b[8]["prompt_observation"],  10.0),
    ("t15",  t16b[15]["prompt_observation"], 10.0),
    ("t23",  t16b[23]["prompt_observation"], 10.0),
    ("t51",  t16b[51]["prompt_observation"], 12.0),
    ("t58",  t16b[58]["prompt_observation"], 15.0),
    ("t63",  obs63,                          25.0),   # KEEP Egg + Burglar!
    ("t70",  t16b[70]["prompt_observation"], 15.0),
    ("t77",  obs77,                          25.0),   # KEEP Burglar!
    ("t80",  t16b[80]["prompt_observation"], 15.0),
    ("syn5", mk_keep_var(obs63, 5, 3, 29, 35), 18.0),
    ("syn6", mk_keep_var(obs63, 6, 1, 38, 44), 18.0),
    ("syn7", mk_keep_var(obs63, 7, 4, 47, 53), 18.0),
]
neg15 = []
for lbl, ob, wt in neg_obs_list:
    sp, _ = cap6(f"c17_neg_{lbl}", ob, base_no15)
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=24)
    neg15.append(NegConstraint(snap=th, weight=wt, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=lbl))
for p in [str(SNAP_DIR / "c15_n_t31a.pt"), str(SNAP_DIR / "c15_n_t31b.pt")] + eng_negs:
    if Path(p).exists():
        th = load_thin_snap(p, keep_nondec=True, nondec_cap=24)
        w = 20.0 if "t31" in Path(p).name else 3.0
        neg15.append(NegConstraint(snap=th, weight=w, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=Path(p).stem))

pos15 = []
for lbl, sp, mg in [("t29_sell_lusty", sp29, m29), ("t56_sell_throwback", sp56, m56)]:
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=48)
    v, u = uh.v_orth_pair(th.rms_final, "sell", "next", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
    pos15.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(5.0, -mg + 4.0), weight=1.0, label=lbl))

d15v4, m15v4 = solve_joint_moe_wsp(
    pos_constraints=pos15, neg_constraints=neg15, components=l39_mlp_only_plan([p.snap for p in pos15]),
    lam_pos=32.0, lam_neg=1800.0, lam_nondec=24.0, lam_ridge=1.2, max_layer_frac=0.45,
    description="Edit15v4 L39-MLP-only sell ONLY at T029/T056, strictly protecting Egg+Swashbuckler+Burglar in Ante 4-8!",
)
ck15v4 = str(CKPT_DIR / "edit15_v4_exact_sells.pt")
torch.save({"deltas": d15v4, "meta": m15v4}, ck15v4)
print(f"SAVED {ck15v4} | frob={m15v4['total_frob']} | max_neg={m15v4['max_abs_neg_bleed']}")
print("  POS:", m15v4["pos_report"])
print("  WORST NEG:", sorted(m15v4["neg_report"], key=lambda x: -abs(x["bleed"]))[:6])

elist17 = base_no15 + [ck15v4]

# Quick live check on T029, T056, T063, T077!
print("\n=== LIVE VERIFY T029 / T056 / T063 / T077 ===", flush=True)
for lbl, ob in [("T029(want sell)", t16b[29]["prompt_observation"]), ("T056(want sell)", t16b[56]["prompt_observation"]),
                ("T063(want next)", obs63), ("T077(want next)", obs77)]:
    cap6(f"c17_v_{lbl[:4]}", ob, elist17)

# 2. RUN COLD TURN-0 ep17_egg_swash_burglar!
print("\n==================== RUNNING ep17_egg_swash_burglar (COLD T0) ====================", flush=True)
r17 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep17_egg_swash_burglar",
    "edit_pts": elist17, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 800, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP17", json.dumps(r17, indent=2), flush=True)
summarize_ep(r17["jsonl_path"])
dump_details(r17["jsonl_path"], min_ante=max(4, int(r17["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist17, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
