"""Post-1h Cycle 10: Build reusable Phase-Protected Negative Bank (covering selecting_hand digit '0' steps!),
rebuild edit11_v2_buy_egg with ZERO hand-card bleed, combine with edit10_legal_buy1 + edit12_pick_mercury_pair,
and launch ep10_egg_swash_mercury cold from Turn 0 toward Ante 4-8! Also inspect SEED2026/UNSEEN01 errors.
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
CACHE_DIR = Path("/content/wsp_work/cache")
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
ck12 = str(CKPT_DIR / "edit12_pick_mercury_pair.pt")
base = [ck01, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10]


def l39_mlp_only_plan(pos_snaps):
    return [c for c in default_l39_plan(pos_snaps, include_routed=True) if c[0] != "attn"]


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
    if not hits:
        del sn0
        return None, 0.0, -1
    step = hits[0]
    del sn0
    r1 = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": step, "target_tok": target_tok, "foil_tok": find_tok, "max_new_tokens": 36,
    }, 120)["result"]
    print(f"  [CAP] {run_id:24s} step={step:2d} m({target_tok}-{find_tok})={r1['margin']:+7.3f} | {r1['parse_summary'][:60]}", flush=True)
    return r1["snap_path"], float(r1["margin"]), step


t8c = [r for r in (json.loads(l) for l in open(EP8C_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Capture reusable selecting_hand digit-'0' Negative Bank!
print("=== PART 1: Building Reusable Phase-Protected Digit-'0' Negative Bank ===", flush=True)
hand0_turns = [1, 2, 3, 5, 10, 11, 13, 17, 25, 27, 32, 34]
hand0_snaps = []
for ti in hand0_turns:
    sp, mg, st = cap_tok_step(f"nb_h0_t{ti:02d}", t8c[ti]["prompt_observation"], base, "0", "1", min_step=7)
    if sp:
        hand0_snaps.append(sp)

shop0_turns = [6, 7, 14, 21]
shop0_snaps = []
for ti in shop0_turns:
    sp, mg, st = cap_tok_step(f"nb_s0_t{ti:02d}", t8c[ti]["prompt_observation"], base, "0", "1", min_step=7)
    if sp:
        shop0_snaps.append(sp)

CACHE_DIR.mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "neg_bank_digit0.json").write_text(json.dumps({
    "hand0": hand0_snaps, "shop0": shop0_snaps, "eng": eng_negs,
}, indent=2), encoding="utf-8")

# 2. Rebuild edit11_v2_buy_egg.pt whitened against ALL hand0 + shop0 + eng!
print("\n=== PART 2: Rebuilding edit11_v2_buy_egg.pt (hand-protected!) ===", flush=True)
sp20, m20, st20 = cap_tok_step("c10_t20_egg", t8c[20]["prompt_observation"], base, "0", "1", min_step=7)
th20 = load_thin_snap(sp20, name="t20_egg", keep_nondec=True, nondec_cap=48)
v11, u11 = uh.v_orth_pair(th20.rms_final, "1", "0", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
pos11 = [PosConstraint(snap=th20, v_per_logit=v11, u_eval=u11, desired_shift=max(4.5, -m20 + 4.0), weight=1.0, label="t20_buy_egg")]
neg11 = []
for pth in hand0_snaps:
    thn = load_thin_snap(pth, keep_nondec=True, nondec_cap=32)
    neg11.append(NegConstraint(snap=thn, weight=8.0, u_eval=uh.u_pair(thn.rms_final, "1", "0"), label=Path(pth).stem))
for pth in shop0_snaps:
    thn = load_thin_snap(pth, keep_nondec=True, nondec_cap=32)
    neg11.append(NegConstraint(snap=thn, weight=8.0, u_eval=uh.u_pair(thn.rms_final, "1", "0"), label=Path(pth).stem))
for pth in eng_negs:
    thn = load_thin_snap(pth, keep_nondec=True, nondec_cap=32)
    neg11.append(NegConstraint(snap=thn, weight=3.0, u_eval=uh.u_pair(thn.rms_final, "1", "0"), label=Path(pth).stem))

# Use L39.mlp + L38 shared_expert for extra clean separation if needed? First test L39.mlp-only!
d11v2, m11v2 = solve_joint_moe_wsp(
    pos_constraints=pos11, neg_constraints=neg11, components=l39_mlp_only_plan([th20]),
    lam_pos=24.0, lam_neg=900.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit11v2 L39-MLP-only hand+shop-protected buy [1] Egg over [0] The Devil",
)
ck11v2 = str(CKPT_DIR / "edit11_v2_buy_egg.pt")
torch.save({"deltas": d11v2, "meta": m11v2}, ck11v2)
print(f"SAVED {ck11v2} | frob={m11v2['total_frob']} | max_neg={m11v2['max_abs_neg_bleed']} | pos={m11v2['pos_report']}")

# Also rebuild edit12_v2_pick_mercury with hand0 + shop0 protection so zero bleed anywhere!
sp22, m22, st22 = cap_tok_step("c10_t22_merc", t8c[22]["prompt_observation"], base + [ck11v2], "0", "2", min_step=7)
th22 = load_thin_snap(sp22, name="t22_merc", keep_nondec=True, nondec_cap=48)
v12, u12 = uh.v_orth_pair(th22.rms_final, "2", "0", ["1", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
pos12 = [PosConstraint(snap=th22, v_per_logit=v12, u_eval=u12, desired_shift=max(4.5, -m22 + 4.0), weight=1.0, label="t22_pick_mercury")]
neg12 = [NegConstraint(snap=nc.snap, weight=nc.weight, u_eval=uh.u_pair(nc.snap.rms_final, "2", "0"), label=nc.label) for nc in neg11]
d12v2, m12v2 = solve_joint_moe_wsp(
    pos_constraints=pos12, neg_constraints=neg12, components=l39_mlp_only_plan([th22]),
    lam_pos=24.0, lam_neg=900.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit12v2 L39-MLP-only hand+shop-protected pick [2] Mercury (Pair) over [0] Venus",
)
ck12v2 = str(CKPT_DIR / "edit12_v2_pick_mercury.pt")
torch.save({"deltas": d12v2, "meta": m12v2}, ck12v2)
print(f"SAVED {ck12v2} | frob={m12v2['total_frob']} | max_neg={m12v2['max_abs_neg_bleed']} | pos={m12v2['pos_report']}")

# 3. RUN COLD TURN-0 ep10_egg_swash_mercury!
elist10 = base + [ck11v2, ck12v2]
print("\n==================== RUNNING ep10_egg_swash_mercury (COLD T0) ====================", flush=True)
r10 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep10_egg_swash_mercury",
    "edit_pts": elist10, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 400, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP10", json.dumps(r10, indent=2))
summarize_ep(r10["jsonl_path"])

recs = [json.loads(l) for l in open(r10["jsonl_path"], encoding="utf-8") if l.strip()]
turns = [x for x in recs if x.get("type") == "turn"]
for i, r in enumerate(turns):
    if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal") or int(r.get("ante", 1)) >= max(3, int(r10["final_ante"])):
        pr = r["parse_result"]
        sd = r.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
        for ln in r["prompt_observation"].splitlines():
            if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                print("    ", ln)

# 4. Also print SEED2026 & UNSEEN01 summary turns so we diagnose Ante 1 unseen seeds!
for sd in ("SEED2026", "UNSEEN01"):
    p = Path(f"/content/wsp_work/results/episodes/milestone_1h_{sd}_cold.jsonl")
    if p.exists():
        print(f"\n=== UNSEEN TRACE: {sd} ===")
        summarize_ep(str(p))
