"""Cycle 9: Unlock Jolly + Lusty + Egg + Swashbuckler + Mercury (Pair Lv2+) engine!
Two surgical L39-MLP-only leaves:
  - edit11_buy_joker_over_tarot: buy [1] Egg (Joker) over [0] The Devil (Tarot) at A2 R3 shop
  - edit12_pick_mercury_pair: pick [2] Mercury (Pair) over [0] Venus in Celestial Pack when holding Jolly Joker
Then run cold Turn-0 ep9_egg_mercury on BENCHMRK!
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
    load_thin_snap,
    solve_joint_moe_wsp,
)
from src.wsp_ops import summarize_ep

SNAP_DIR = Path("/content/wsp_work/results/snapshots")
CKPT_DIR = Path("/content/wsp_work/checkpoints")
EP8C_PATH = Path("/content/wsp_work/results/episodes/ep8c_nohc_legalbuy1.jsonl")

uh = Qwen36UnembedHelper()
sys_p = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)
eng_negs = [str(SNAP_DIR / f"{n}.pt") for n in ("neg_eng_sky", "neg_eng_photo", "neg_eng_code", "neg_eng_hist")]

ck01 = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck02 = str(CKPT_DIR / "edit02_card5_close.pt")
ck05v2 = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
ck06 = str(CKPT_DIR / "edit06_pick_jolly.pt")
ck07 = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
ck10 = str(CKPT_DIR / "edit10_legal_buy1.pt")
base = [ck01, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10]


def l39_mlp_only_plan(pos_snaps):
    return [c for c in default_l39_plan(pos_snaps, include_routed=True) if c[0] != "attn"]


def cap_arg_tok(run_id, obs, edit_pts, find_tok, target_tok):
    r0 = call({
        "cmd": "microscope", "run_id": f"{run_id}_tr", "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": find_tok, "max_new_tokens": 36,
    }, 120)["result"]
    sn0 = torch.load(r0["snap_path"], map_location="cpu", weights_only=False)
    gids = sn0["gen_ids"]
    fid = uh.token_id(find_tok)
    hits = [i for i, x in enumerate(gids) if i >= 7 and x == fid]
    step = hits[0] if hits else 10
    del sn0
    r1 = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": step, "target_tok": target_tok, "foil_tok": find_tok, "max_new_tokens": 36,
    }, 120)["result"]
    print(f"  [CAP] {run_id:24s} step={step} m({target_tok}-{find_tok})={r1['margin']:+7.3f} | {r1['parse_summary'][:65]}", flush=True)
    return r1["snap_path"], float(r1["margin"]), step


t8c = [r for r in (json.loads(l) for l in open(EP8C_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Build edit11_buy_joker_over_tarot.pt on T020 ([0] The Devil $3 vs [1] Egg $4)
print("=== PART 1: Build edit11_buy_joker_over_tarot.pt ===", flush=True)
sp20, m20, _ = cap_arg_tok("c9_t20_egg", t8c[20]["prompt_observation"], base, "0", "1")
# Negatives: T006 (open_booster[0]), T007 (pick_pack[0] Jolly), T014 (buy_card[0] Lusty), T021 (open_booster[0] Celestial)
neg11_obs = [("t06", t8c[6]["prompt_observation"]), ("t07", t8c[7]["prompt_observation"]),
             ("t14", t8c[14]["prompt_observation"]), ("t21", t8c[21]["prompt_observation"])]
neg11 = []
for lbl, ob in neg11_obs:
    sp, _, _ = cap_arg_tok(f"c9_n11_{lbl}", ob, base, "0", "1")
    thn = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=48)
    neg11.append(NegConstraint(snap=thn, weight=6.0, u_eval=uh.u_pair(thn.rms_final, "1", "0"), label=lbl))
for ep in eng_negs:
    thn = load_thin_snap(ep, keep_nondec=True, nondec_cap=48)
    neg11.append(NegConstraint(snap=thn, weight=3.0, u_eval=uh.u_pair(thn.rms_final, "1", "0"), label=Path(ep).stem))

th20 = load_thin_snap(sp20, name="t20_egg", keep_nondec=True, nondec_cap=48)
v11, u11 = uh.v_orth_pair(th20.rms_final, "1", "0", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
pos11 = [PosConstraint(snap=th20, v_per_logit=v11, u_eval=u11, desired_shift=max(4.5, -m20 + 4.5), weight=1.0, label="t20_buy_egg")]
d11, m11 = solve_joint_moe_wsp(
    pos_constraints=pos11, neg_constraints=neg11, components=l39_mlp_only_plan([th20]),
    lam_pos=24.0, lam_neg=600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit11 L39-MLP-only prefer buying Joker [1] Egg over Tarot [0] The Devil",
)
ck11 = str(CKPT_DIR / "edit11_buy_joker_over_tarot.pt")
torch.save({"deltas": d11, "meta": m11}, ck11)
print(f"SAVED {ck11} | frob={m11['total_frob']} | max_neg={m11['max_abs_neg_bleed']} | pos={m11['pos_report']}")

# 2. Build edit12_pick_mercury_pair.pt on T022 (Celestial Pack: [0] Venus vs [2] Mercury Pair!)
print("\n=== PART 2: Build edit12_pick_mercury_pair.pt ===", flush=True)
sp22, m22, _ = cap_arg_tok("c9_t22_merc", t8c[22]["prompt_observation"], base + [ck11], "0", "2")
th22 = load_thin_snap(sp22, name="t22_merc", keep_nondec=True, nondec_cap=48)
v12, u12 = uh.v_orth_pair(th22.rms_final, "2", "0", ["1", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
pos12 = [PosConstraint(snap=th22, v_per_logit=v12, u_eval=u12, desired_shift=max(4.5, -m22 + 4.5), weight=1.0, label="t22_pick_mercury")]
neg12 = []
for nc in neg11:
    neg12.append(NegConstraint(snap=nc.snap, weight=nc.weight, u_eval=uh.u_pair(nc.snap.rms_final, "2", "0"), label=nc.label))
d12, m12 = solve_joint_moe_wsp(
    pos_constraints=pos12, neg_constraints=neg12, components=l39_mlp_only_plan([th22]),
    lam_pos=24.0, lam_neg=600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit12 L39-MLP-only pick [2] Mercury (Pair) over [0] Venus in Celestial Pack with Jolly Joker",
)
ck12 = str(CKPT_DIR / "edit12_pick_mercury_pair.pt")
torch.save({"deltas": d12, "meta": m12}, ck12)
print(f"SAVED {ck12} | frob={m12['total_frob']} | max_neg={m12['max_abs_neg_bleed']} | pos={m12['pos_report']}")

# 3. Run COLD Turn-0 episode ep9_egg_mercury!
elist9 = base + [ck11, ck12]
print("\n==================== RUNNING ep9_egg_mercury (COLD T0) ====================", flush=True)
r9 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep9_egg_mercury",
    "edit_pts": elist9, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 350, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP9", json.dumps(r9, indent=2))
summarize_ep(r9["jsonl_path"])

recs = [json.loads(l) for l in open(r9["jsonl_path"], encoding="utf-8") if l.strip()]
turns = [x for x in recs if x.get("type") == "turn"]
for i, r in enumerate(turns):
    if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal") or int(r.get("ante", 1)) >= max(3, int(r9["final_ante"])):
        pr = r["parse_result"]
        sd = r.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
        for ln in r["prompt_observation"].splitlines():
            if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                print("    ", ln)
