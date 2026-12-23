"""Cycle 14:
1. Rebuild edit15_v2_t29_sell.pt with T031/T041/T047/T056 negatives (stop selling Jokers for junk Shortcut!)
2. Build edit15b_sell_idx1_lusty.pt (sell [1] Lusty instead of [2] Egg at T029 -> keeps Egg (+$3/rd) + Swashbuckler!)
3. Build edit15c_t30_buy_duo.pt (alternative Race B: sell Egg -> $8 -> buy [0] The Duo X2 Mult on Pair!)
4. Run Race A (COLD T0: ep14a_egg_swash_cold) and Race B (fork T029: ep14b_the_duo_x2) toward Ante 5-8!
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
EP13B_PATH = Path("/content/wsp_work/results/episodes/ep13b_sell_swash.jsonl")
EP11_PATH  = Path("/content/wsp_work/results/episodes/ep11_egg_swash_climb.jsonl")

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
base13 = [ck01, ck01cv2, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13]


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
    del sn0
    if not hits:
        print(f"  [CAP] {run_id:24s} token {find_tok!r} not found in {r0['parse_summary'][:50]}")
        return None, 0.0, -1
    step = hits[0]
    r1 = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": step, "target_tok": target_tok, "foil_tok": find_tok, "max_new_tokens": 36,
    }, 120)["result"]
    print(f"  [CAP] {run_id:24s} step={step:2d} m({target_tok}-{find_tok})={r1['margin']:+7.3f} | {r1['parse_summary'][:55]}", flush=True)
    return r1["snap_path"], float(r1["margin"]), step


def cap6(run_id, obs, edit_pts, target_tok, foil_tok):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 28,
    }, 120)["result"]
    print(f"  [CAP6] {run_id:24s} m({target_tok}-{foil_tok})={r['margin']:+7.3f}", flush=True)
    return r["snap_path"], float(r["margin"])


def dump_details(jsonl_path, min_ante=3):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if r["phase"] in ("shop", "pack_opening", "blind_select") or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t13b = [r for r in (json.loads(l) for l in open(EP13B_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# ==============================================================================
# PART 1: Rebuild edit15_v2_t29_sell.pt (protect T031, T041, T047, T056 from unwanted sells!)
# ==============================================================================
print("=== PART 1: Rebuild edit15_v2_t29_sell.pt ===", flush=True)
sp29, m29 = cap6("c14_t29_sell", t13b[29]["prompt_observation"], base13, "sell", "next")
neg15_turns = [8, 15, 23, 31, 41, 47, 56, 14, 20]
neg15 = []
for ti in neg15_turns:
    sp, _ = cap6(f"c14_n15_t{ti:02d}", t13b[ti]["prompt_observation"], base13, "sell", "next")
    th = load_thin_snap(sp, name=f"t{ti}", keep_nondec=True, nondec_cap=32)
    neg15.append(NegConstraint(snap=th, weight=10.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=f"t{ti}"))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=32)
    neg15.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=Path(p).stem))

th29 = load_thin_snap(sp29, name="t29_sell", keep_nondec=True, nondec_cap=48)
v15, u15 = uh.v_orth_pair(th29.rms_final, "sell", "next", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
pos15 = [PosConstraint(snap=th29, v_per_logit=v15, u_eval=u15, desired_shift=max(5.0, -m29 + 4.5), weight=1.0, label="t29_sell")]
d15v2, m15v2 = solve_joint_moe_wsp(
    pos_constraints=pos15, neg_constraints=neg15, components=l39_mlp_only_plan([th29]),
    lam_pos=24.0, lam_neg=900.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit15v2 L39-MLP-only sell at T029 ($3 -> afford Swashbuckler) protected against later shops T031/T041/T047/T056",
)
ck15v2 = str(CKPT_DIR / "edit15_v2_t29_sell.pt")
torch.save({"deltas": d15v2, "meta": m15v2}, ck15v2)
print(f"SAVED {ck15v2} | frob={m15v2['total_frob']} | max_neg={m15v2['max_abs_neg_bleed']} | pos={m15v2['pos_report']}")

# ==============================================================================
# PART 2: Build edit15b_sell_idx1_lusty.pt (flip T029 sell index '2' Egg -> '1' Lusty!)
# ==============================================================================
print("\n=== PART 2: Build edit15b_sell_idx1_lusty.pt ===", flush=True)
sp29_idx, m29_idx, st29 = cap_tok_step("c14_t29_idx1", t13b[29]["prompt_observation"], base13 + [ck15v2], "2", "1", min_step=7)
ck15b = None
if sp29_idx is not None:
    # Protect Mercury [2] (T022), Glass Purple Seal [2] (T053), plus hand0/shop0/eng!
    sp22_2, _, _ = cap_tok_step("c14_n2_t22", t13b[22]["prompt_observation"], base13 + [ck15v2], "2", "1", min_step=7)
    sp53_2, _, _ = cap_tok_step("c14_n2_t53", t13b[53]["prompt_observation"], base13 + [ck15v2], "2", "1", min_step=7)
    th29i = load_thin_snap(sp29_idx, name="t29_sell_idx1", keep_nondec=True, nondec_cap=48)
    v15b, u15b = uh.v_orth_pair(th29i.rms_final, "1", "2", ["0", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
    pos15b = [PosConstraint(snap=th29i, v_per_logit=v15b, u_eval=u15b, desired_shift=max(4.5, -m29_idx + 4.5), weight=1.0, label="t29_sell_lusty1")]
    neg15b = []
    for pth in ([sp22_2, sp53_2] if sp22_2 and sp53_2 else []) + nb["hand0"][:8] + nb["shop0"] + eng_negs:
        if pth:
            thn = load_thin_snap(pth, keep_nondec=True, nondec_cap=24)
            w = 10.0 if "c14_n2" in Path(pth).name else (6.0 if "nb_" in Path(pth).name else 3.0)
            neg15b.append(NegConstraint(snap=thn, weight=w, u_eval=uh.u_pair(thn.rms_final, "1", "2"), label=Path(pth).stem))
    d15b, m15b = solve_joint_moe_wsp(
        pos_constraints=pos15b, neg_constraints=neg15b, components=l39_mlp_only_plan([th29i]),
        lam_pos=24.0, lam_neg=900.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
        description="Edit15b L39-MLP-only sell [1] Lusty instead of [2] Egg at T029 (preserves Egg+Swashbuckler scaling!)",
    )
    ck15b = str(CKPT_DIR / "edit15b_sell_idx1_lusty.pt")
    torch.save({"deltas": d15b, "meta": m15b}, ck15b)
    print(f"SAVED {ck15b} | frob={m15b['total_frob']} | max_neg={m15b['max_abs_neg_bleed']} | pos={m15b['pos_report']}")

# ==============================================================================
# PART 3: Build edit15c_t30_buy_duo.pt (Race B: after selling Egg -> $8, buy [0] The Duo X2 Mult!)
# ==============================================================================
print("\n=== PART 3: Build edit15c_t30_buy_duo.pt ===", flush=True)
sp30_duo, m30_duo, st30 = cap_tok_step("c14_t30_duo", t13b[30]["prompt_observation"], base13 + [ck15v2], "1", "0", min_step=7)
ck15c = None
if sp30_duo is not None:
    th30d = load_thin_snap(sp30_duo, name="t30_buy_duo0", keep_nondec=True, nondec_cap=48)
    v15c, u15c = uh.v_orth_pair(th30d.rms_final, "0", "1", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
    pos15c = [PosConstraint(snap=th30d, v_per_logit=v15c, u_eval=u15c, desired_shift=max(4.5, -m30_duo + 4.5), weight=1.0, label="t30_buy_duo0")]
    # Protect T020 (buy Egg [1]) and T036 (buy Credit Card [1]) + hand0 + eng!
    sp20_1, _, _ = cap_tok_step("c14_n0_t20", t13b[20]["prompt_observation"], base13 + [ck15v2], "1", "0", min_step=7)
    sp36_1, _, _ = cap_tok_step("c14_n0_t36", t13b[36]["prompt_observation"], base13 + [ck15v2], "1", "0", min_step=7)
    neg15c = []
    for pth in [sp20_1, sp36_1] + nb["hand0"][:8] + eng_negs:
        if pth:
            thn = load_thin_snap(pth, keep_nondec=True, nondec_cap=24)
            w = 10.0 if "c14_n0" in Path(pth).name else (5.0 if "nb_" in Path(pth).name else 3.0)
            neg15c.append(NegConstraint(snap=thn, weight=w, u_eval=uh.u_pair(thn.rms_final, "0", "1"), label=Path(pth).stem))
    d15c, m15c = solve_joint_moe_wsp(
        pos_constraints=pos15c, neg_constraints=neg15c, components=l39_mlp_only_plan([th30d]),
        lam_pos=24.0, lam_neg=900.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
        description="Edit15c L39-MLP-only buy [0] The Duo ($8 X2 Mult on Pair) when $8 available at T030",
    )
    ck15c = str(CKPT_DIR / "edit15c_t30_buy_duo.pt")
    torch.save({"deltas": d15c, "meta": m15c}, ck15c)
    print(f"SAVED {ck15c} | frob={m15c['total_frob']} | max_neg={m15c['max_abs_neg_bleed']} | pos={m15c['pos_report']}")

# ==============================================================================
# PART 4: LIVE RACES!
# ==============================================================================
elist_a = base13 + [ck15v2] + ([ck15b] if ck15b else [])
print("\n==================== RACE A: ep14a_egg_swash_cold (COLD T0) ====================", flush=True)
r14a = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep14a_egg_swash_cold",
    "edit_pts": elist_a, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 600, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP14A", json.dumps(r14a, indent=2), flush=True)
summarize_ep(r14a["jsonl_path"])

elist_b = base13 + [ck15v2] + ([ck15c] if ck15c else [])
print("\n==================== RACE B: ep14b_the_duo_x2 (fork ep11 T029) ====================", flush=True)
r14b = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep14b_the_duo_x2",
    "edit_pts": elist_b, "enable_thinking": False,
    "resume_from_jsonl": str(EP11_PATH), "resume_turn": 29,
    "max_new_tokens": 96, "max_turns": 600, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP14B", json.dumps(r14b, indent=2), flush=True)
summarize_ep(r14b["jsonl_path"])

best_r = r14b if r14b["blinds_beaten"] > r14a["blinds_beaten"] else r14a
print(f"\n=== FULL DETAILS OF WINNER: {best_r['run_id']} (Ante {best_r['final_ante']}, {best_r['blinds_beaten']} blinds, best={best_r['best_hand_str']}) ===", flush=True)
dump_details(best_r["jsonl_path"], min_ante=max(3, int(best_r["final_ante"])))
