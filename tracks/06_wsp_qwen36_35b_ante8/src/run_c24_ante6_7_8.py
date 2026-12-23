"""Cycle 24: Fix T103 (5/5 Jokers buy_card[0]-only shop trying illegal index 1) cleanly with
T049 (open_booster[1]) + T026 (hand) protected, then push our Ante-5 Monster board
(Egg $35 + Swashbuckler +42M + Burglar 7-hands + Mystic Summit +15M + Supernova +30M+)
straight through Ante 5 Boss (22k) -> Ante 6 (20k/30k/40k) -> Ante 7 -> Ante 8 (100k)!"""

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
    load_thin_snap,
    solve_joint_moe_wsp,
)
from src.wsp_ops import summarize_ep

SNAP_DIR = Path("/content/wsp_work/results/snapshots")
CKPT_DIR = Path("/content/wsp_work/checkpoints")
CACHE_DIR = Path("/content/wsp_work/cache")
EP23_PATH = Path("/content/wsp_work/results/episodes/ep23_monster_fork77.jsonl")

uh = Qwen36UnembedHelper()
sys_p = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_negs = nb["eng"]

ck01   = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck01cv2= str(CKPT_DIR / "edit01c_v2_ban_select.pt")
ck01d  = str(CKPT_DIR / "edit01d_no_shop_tool.pt")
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
ck19a  = str(CKPT_DIR / "edit19a_v2_t77_t79_sell.pt")
ck19b  = str(CKPT_DIR / "edit19b_v2_sell_lusty3_jolly0.pt")

base23 = [ck01, ck01cv2, ck01d, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [
    ck10, ck11v2, ck12, ck13, ck15b, ck17v2, ck15v6, ck19a, ck19b
]


def l39_mlp_only_plan(pos_snaps, min_hit=2):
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


def cap_tok_step(run_id, obs, edit_pts, find_tok, target_tok, min_step=7):
    r0 = call({
        "cmd": "microscope", "run_id": f"{run_id}_tr", "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": find_tok, "max_new_tokens": 36,
    }, 120)["result"]
    sn0 = torch.load(r0["snap_path"], map_location="cpu", weights_only=False)
    gids = sn0["gen_ids"]
    fid = uh.token_id(find_tok)
    hits = [i for i, x in enumerate(gids) if i >= min_step and x == fid]
    del sn0
    if not hits:
        print(f"  [CAP] {run_id:24s} tok {find_tok!r} not in gen_ids")
        return None, 0.0, -1
    step = hits[0]
    r1 = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": step, "target_tok": target_tok, "foil_tok": find_tok, "max_new_tokens": 36,
    }, 120)["result"]
    print(f"  [CAP] {run_id:24s} step={step:2d} m({target_tok}-{find_tok})={r1['margin']:+7.3f}", flush=True)
    return r1["snap_path"], float(r1["margin"]), step


def dump_details(jsonl_path, min_ante=6):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if (r["phase"] in ("shop", "pack_opening", "blind_select") and int(r.get("ante", 1)) >= 5 and i >= 103) or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t23 = [r for r in (json.loads(l) for l in open(EP23_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
obs103 = t23[103]["prompt_observation"]

# 1. Build edit16_v3_legal_buy0_5of5.pt (protects T049 open_booster[1] + T026 hand + buy_card[1] turns!)
print("=== PART 1: Build edit16_v3_legal_buy0_5of5.pt ===", flush=True)
def mk_5of5_var(o, an, dol, c0, c1):
    s = re.sub(r"A5 \| \$6", f"A{an} | ${dol}", o).replace("Ante 5", f"Ante {an}")
    s = re.sub(r"\[0\] The Chariot.*", c0, s)
    s = re.sub(r"\[1\] Juggler.*", c1, s)
    return s

b0_obs = [
    ("t103_real", obs103),
    ("t103_v6",   mk_5of5_var(obs103, 6, 10, "[0] The Hermit $3 - Doubles money (Max of $20) (targets:0)", "[1] Abstract Joker $4 - +3 Mult for each Joker card")),
    ("t103_v7",   mk_5of5_var(obs103, 7, 14, "[0] Mercury $3 - Level up Pair (+15 Chips, +1 Mult) (targets:0)", "[1] Clever Joker $4 - +80 Chips if played hand contains a Two Pair")),
    ("t103_v8",   mk_5of5_var(obs103, 8, 18, "[0] Justice $3 - Enhances 1 selected card into a Glass Card X2 Mult, 1/4 break (targets:1)", "[1] Greedy Joker $5 - Played Diamonds give +3 Mult")),
    ("t103_v9",   mk_5of5_var(obs103, 6, 8,  "[0] Temperance $3 - Gives total sell value of all current Jokers (Max of $50) (targets:0)", "[1] Odd Todd $4 - Played cards with odd rank give +31 Chips")),
]
pos16 = []
for lbl, ob in b0_obs:
    sp, mg, _ = cap_tok_step(f"c24_b0_{lbl}", ob, base23, "1", "0", min_step=7)
    if sp:
        th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=24)
        v, u = uh.v_orth_pair(th.rms_final, "0", "1", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
        pos16.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(4.5, -mg + 4.5), weight=1.0, label=lbl))

# CRITICAL: capture T049 (open_booster[1]!) and put it in neg_constraints with weight=25!
sp49, _, _ = cap_tok_step("c24_n_t49_op1", t23[49]["prompt_observation"], base23, "1", "0", min_step=7)
neg16 = []
if sp49:
    th49 = load_thin_snap(sp49, name="t49_op1", keep_nondec=True, nondec_cap=32)
    neg16.append(NegConstraint(snap=th49, weight=25.0, u_eval=uh.u_pair(th49.rms_final, "0", "1"), label="t49_op1"))
c18_hands = sorted(str(p) for p in SNAP_DIR.glob("c18_nh*.pt"))
c16_b1s = sorted(str(p) for p in SNAP_DIR.glob("c16_n16_*.pt"))
for p in c16_b1s + c18_hands + nb["hand0"] + eng_negs:
    if Path(p).exists():
        th = load_thin_snap(p, keep_nondec=True, nondec_cap=16)
        w = 14.0 if ("c18_nh" in Path(p).name or "c16_n16" in Path(p).name) else 5.0
        neg16.append(NegConstraint(snap=th, weight=w, u_eval=uh.u_pair(th.rms_final, "0", "1"), label=Path(p).stem))

d16v3, m16v3 = solve_joint_moe_wsp(
    pos_constraints=pos16, neg_constraints=neg16, components=l39_mlp_only_plan([p.snap for p in pos16], min_hit=2),
    lam_pos=24.0, lam_neg=1800.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit16v3 L39-MLP-only T049+T026-protected buy_card[0] at 5/5 Jokers (kills buy_card(1) forfeits in Ante 5-8+!)",
)
ck16v3 = str(CKPT_DIR / "edit16_v3_legal_buy0_5of5.pt")
torch.save({"deltas": d16v3, "meta": m16v3}, ck16v3)
print(f"SAVED {ck16v3} | frob={m16v3['total_frob']} | max_neg={m16v3['max_abs_neg_bleed']} | pos={m16v3['pos_report']}")

elist24 = base23 + [ck16v3]

# Live verify T049 (stays open_booster[1]!) and T103 (flips to buy_card[0]!)
print("\n=== LIVE VERIFY T049 & T103 ===", flush=True)
cap_tok_step("c24_v_t49", t23[49]["prompt_observation"], elist24, "1", "0", min_step=7)
cap_tok_step("c24_v_t103", obs103, elist24, "0", "1", min_step=7)

# 2. PUSH FROM T103 STRAIGHT THROUGH ANTE 6 -> ANTE 7 -> ANTE 8!
print("\n==================== RUNNING ep24_ante6_7_8_fork103 (FORK T103 -> ANTE 8!) ====================", flush=True)
r24 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep24_ante6_7_8_fork103",
    "edit_pts": elist24, "enable_thinking": False,
    "resume_from_jsonl": str(EP23_PATH), "resume_turn": 103,
    "max_new_tokens": 96, "max_turns": 1200, "stop_on_ante8_win": True,
}, 720)["result"]
print("EP24", json.dumps(r24, indent=2), flush=True)
summarize_ep(r24["jsonl_path"])
dump_details(r24["jsonl_path"], min_ante=max(6, int(r24["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist24, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
