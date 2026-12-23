"""Cycle 21: Drop conflicting edit16_v2, add tiny orth_neg_ban('shop') (edit01d),
and fly COLD Turn-0 ep21_burglar_egg_fly_cold straight through Ante 4 -> Ante 5 -> Ante 6 -> Ante 8!"""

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
EP20_PATH = Path("/content/wsp_work/results/episodes/ep20_ante6_7_8_cold.jsonl")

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
ck15v6 = str(CKPT_DIR / "edit15_v6_exact_sells.pt")
ck17v2 = str(CKPT_DIR / "edit17_v2_buy_burglar.pt")

base21 = [ck01, ck01cv2, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13, ck15b, ck17v2, ck15v6]


def l39_mlp_only_plan(pos_snaps):
    plan = [("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    for ps in pos_snaps:
        for (li, ei) in sorted(ps.routed.keys()):
            if li == 39:
                t = ("routed", (39, ei), f"model.layers.39.mlp.experts.down_proj.{ei}")
                if t not in plan:
                    plan.append(t)
    return plan


# 1. Tiny orth_neg_ban('shop') leaf (kills unknown_tool: shop forever!)
t20 = [r for r in (json.loads(l) for l in open(EP20_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
r50 = call({
    "cmd": "microscope", "run_id": "c21_t50_shop_bad", "edit_pts": base21,
    "system_prompt": sys_p, "user_prompt": t20[50]["prompt_observation"], "enable_thinking": False,
    "probe_step": 6, "target_tok": "open", "foil_tok": "shop", "max_new_tokens": 24,
}, 120)["result"]
th50 = load_thin_snap(r50["snap_path"], name="t50_shop_bad", keep_nondec=True, nondec_cap=48)
v01d, u01d = uh.v_orth_neg_ban(th50.rms_final, "shop", ["open", "buy", "next", "sell", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
pos01d = [PosConstraint(snap=th50, v_per_logit=v01d, u_eval=u01d, desired_shift=7.0, weight=1.0, label="ban_shop_tool")]
neg01d = [NegConstraint(snap=load_thin_snap(p, keep_nondec=True, nondec_cap=24), weight=3.0, u_eval=-uh.w_tok(load_thin_snap(p, keep_nondec=False).rms_final, "shop"), label=Path(p).stem) for p in eng_negs]
d01d, m01d = solve_joint_moe_wsp(
    pos_constraints=pos01d, neg_constraints=neg01d, components=l39_mlp_only_plan([th50]),
    lam_pos=24.0, lam_neg=300.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit01d L39-MLP-only orth_neg_ban('shop') to eliminate unknown_tool: shop",
)
ck01d = str(CKPT_DIR / "edit01d_no_shop_tool.pt")
torch.save({"deltas": d01d, "meta": m01d}, ck01d)
print(f"SAVED {ck01d} | frob={m01d['total_frob']} | pos={m01d['pos_report']}")

elist21 = base21 + [ck01d]

# 2. RUN COLD TURN-0 ep21_burglar_egg_fly_cold!
print("\n==================== RUNNING ep21_burglar_egg_fly_cold (COLD T0) ====================", flush=True)
r21 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep21_burglar_egg_fly_cold",
    "edit_pts": elist21, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 1000, "stop_on_ante8_win": True,
}, 720)["result"]
print("EP21", json.dumps(r21, indent=2), flush=True)
summarize_ep(r21["jsonl_path"])

recs = [json.loads(l) for l in open(r21["jsonl_path"], encoding="utf-8") if l.strip()]
turns = [x for x in recs if x.get("type") == "turn"]
for i, r in enumerate(turns):
    if (r["phase"] in ("shop", "pack_opening", "blind_select") and int(r.get("ante", 1)) >= 4) or not r.get("legal") or int(r.get("ante", 1)) >= max(5, int(r21["final_ante"])):
        pr = r["parse_result"]
        sd = r.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
        for ln in r["prompt_observation"].splitlines():
            if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                print("    ", ln)

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist21, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
