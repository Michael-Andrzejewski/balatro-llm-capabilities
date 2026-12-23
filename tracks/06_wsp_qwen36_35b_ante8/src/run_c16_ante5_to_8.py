"""Cycle 16:
1. Build generalizable edit16_legal_buy0_only.pt (multi-state L39.mlp fix so buy_card[0]-only shops NEVER try index 1!)
2. Build edit17_t57_buy_burglar.pt (buy [0] Burglar +3 hands/rd = 7 hands/blind over [1] 8 Ball at A3 R8!)
3. Race A (COLD T0): ep16a_ante5plus_cold (clean continuation past T075 into Ante 5-8!)
4. Race B (fork ep15a T057): ep16b_burglar_7hands (Jolly + Egg + Swashbuckler + Lusty + Burglar 7 hands/blind!)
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
EP15A_PATH = Path("/content/wsp_work/results/episodes/ep15a_egg_swash.jsonl")
EP15B_PATH = Path("/content/wsp_work/results/episodes/ep15b_the_duo_x2.jsonl")
EP10_PATH  = Path("/content/wsp_work/results/episodes/ep10_egg_swash_mercury.jsonl")
EP7A_PATH  = Path("/content/wsp_work/results/episodes/ep7a_smartshop.jsonl")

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
ck15v3 = str(CKPT_DIR / "edit15_v3_t29_sell.pt")
ck15b  = str(CKPT_DIR / "edit15b_sell_idx1_lusty.pt")
base15a = [ck01, ck01cv2, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13, ck15v3, ck15b]


def l39_mlp_only_plan(pos_snaps, min_hit=None):
    plan = [("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    counts = {}
    for ps in pos_snaps:
        for (li, ei) in ps.routed.keys():
            if li == 39:
                counts[ei] = counts.get(ei, 0) + 1
    mh = min_hit if min_hit is not None else max(1, (len(pos_snaps) + 1) // 2)
    for ei, c in sorted(counts.items()):
        if c >= mh:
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
        print(f"  [CAP] {run_id:24s} tok {find_tok!r} not in gen_ids ({r0['parse_summary'][:50]})")
        return None, 0.0, -1
    step = hits[0]
    r1 = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": step, "target_tok": target_tok, "foil_tok": find_tok, "max_new_tokens": 36,
    }, 120)["result"]
    print(f"  [CAP] {run_id:24s} step={step:2d} m({target_tok}-{find_tok})={r1['margin']:+7.3f} | {r1['parse_summary'][:55]}", flush=True)
    return r1["snap_path"], float(r1["margin"]), step


def dump_details(jsonl_path, min_ante=4):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if (r["phase"] in ("shop", "pack_opening", "blind_select") and int(r.get("ante", 1)) >= 3) or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


# Print quick 1-line comparison of ep15a vs ep15b
for nm, p in [("ep15a_egg_swash", EP15A_PATH), ("ep15b_the_duo_x2", EP15B_PATH)]:
    recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    ft = next((r for r in recs if r.get("type") in ("episode_footer", "episode_summary")), {})
    print(f"[PRIOR] {nm:20s}: ante={ft.get('final_ante')} blinds={ft.get('blinds_beaten')} best={ft.get('best_hand_str')} legal={ft.get('legal_turns')}/{ft.get('total_model_turns')} term={ft.get('termination_reason')} errs={ft.get('error_breakdown')}")

t15a = [r for r in (json.loads(l) for l in open(EP15A_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t10  = [r for r in (json.loads(l) for l in open(EP10_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t7a  = [r for r in (json.loads(l) for l in open(EP7A_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# ==============================================================================
# PART 1: Generalizable edit16_legal_buy0_only.pt (NEVER try buy_card[1] when only buy_card[0] is legal!)
# ==============================================================================
print("\n=== PART 1: Build generalizable edit16_legal_buy0_only.pt ===", flush=True)
obs75 = t15a[75]["prompt_observation"]
# Create 4 diverse synthetic variants of buy_card[0]-only shops across Antes 4-8 so it generalizes!
def make_buy0_variant(base_obs, ante_n, cash_n, card_line):
    o = base_obs
    o = re.sub(r"A4 \| \$5", f"A{ante_n} | ${cash_n}", o)
    o = re.sub(r"Ante 4", f"Ante {ante_n}", o)
    o = re.sub(r"\$5", f"${cash_n}", o, count=1)
    o = re.sub(r"\[0\] The Tower \$3.*", card_line, o)
    return o

buy0_obs = [
    ("t15a_75_real", obs75),
    ("t15a_75_v1",   make_buy0_variant(obs75, 5, 8,  "[0] Card Sharp $6 - X3 Mult if played poker hand has already been played this round")),
    ("t15a_75_v2",   make_buy0_variant(obs75, 6, 12, "[0] Hologram $7 - Gains X0.25 Mult every time a playing card is added to your deck")),
    ("t15a_75_v3",   make_buy0_variant(obs75, 7, 15, "[0] Cavendish $4 - X3 Mult, 1 in 1000 chance this card is destroyed at end of round")),
    ("t15a_75_v4",   make_buy0_variant(obs75, 5, 6,  "[0] The Hermit $3 - Doubles money (Max of $20) (targets:0)")),
]
pos16 = []
for lbl, ob in buy0_obs:
    sp, mg, st = cap_tok_step(f"c16_b0_{lbl}", ob, base15a, "1", "0", min_step=7)
    if sp:
        th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=32)
        v, u = uh.v_orth_pair(th.rms_final, "0", "1", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
        pos16.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(4.5, -mg + 4.5), weight=1.0, label=lbl))

# Protect REAL buy_card[1] turns!
neg16_specs = [
    ("t15a_20_egg1",   t15a[20]["prompt_observation"]),
    ("t15a_30_swash1", t15a[30]["prompt_observation"]),
    ("t15a_42_throw1", t15a[42]["prompt_observation"]),
    ("t15a_65_fib1",   t15a[65]["prompt_observation"]),
    ("t7a_29_only1",   t7a[29]["prompt_observation"]),
]
neg16 = []
for lbl, ob in neg16_specs:
    sp, _, _ = cap_tok_step(f"c16_n16_{lbl}", ob, base15a, "1", "0", min_step=7)
    if sp:
        th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=24)
        neg16.append(NegConstraint(snap=th, weight=10.0, u_eval=uh.u_pair(th.rms_final, "0", "1"), label=lbl))
for p in nb["hand0"][:6] + eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=24)
    neg16.append(NegConstraint(snap=th, weight=4.0, u_eval=uh.u_pair(th.rms_final, "0", "1"), label=Path(p).stem))

d16, m16 = solve_joint_moe_wsp(
    pos_constraints=pos16, neg_constraints=neg16, components=l39_mlp_only_plan([p.snap for p in pos16], min_hit=2),
    lam_pos=24.0, lam_neg=1000.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit16 L39-MLP-only generalizable buy_card[0] when only [0] is legal (kills buy_card(1) forfeits!)",
)
ck16 = str(CKPT_DIR / "edit16_legal_buy0_only.pt")
torch.save({"deltas": d16, "meta": m16}, ck16)
print(f"SAVED {ck16} | frob={m16['total_frob']} | max_neg={m16['max_abs_neg_bleed']}")
print("  POS:", m16["pos_report"])

# ==============================================================================
# PART 2: Build edit17_t57_buy_burglar.pt (buy [0] Burglar +3 hands/rd over [1] 8 Ball!)
# ==============================================================================
print("\n=== PART 2: Build edit17_t57_buy_burglar.pt ===", flush=True)
sp57, m57, _ = cap_tok_step("c16_t57_burg", t15a[57]["prompt_observation"], base15a + [ck16], "1", "0", min_step=7)
ck17 = None
if sp57:
    th57 = load_thin_snap(sp57, name="t57_burglar", keep_nondec=True, nondec_cap=48)
    v17, u17 = uh.v_orth_pair(th57.rms_final, "0", "1", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
    pos17 = [PosConstraint(snap=th57, v_per_logit=v17, u_eval=u17, desired_shift=max(4.5, -m57 + 4.5), weight=1.0, label="t57_buy_burglar0")]
    d17, m17 = solve_joint_moe_wsp(
        pos_constraints=pos17, neg_constraints=neg16, components=l39_mlp_only_plan([th57]),
        lam_pos=24.0, lam_neg=1000.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
        description="Edit17 L39-MLP-only buy [0] Burglar (+3 Hands/rd = 7 hands!) over [1] 8 Ball at A3 R8",
    )
    ck17 = str(CKPT_DIR / "edit17_t57_buy_burglar.pt")
    torch.save({"deltas": d17, "meta": m17}, ck17)
    print(f"SAVED {ck17} | frob={m17['total_frob']} | max_neg={m17['max_abs_neg_bleed']} | pos={m17['pos_report']}")

# ==============================================================================
# PART 3: LIVE RACES!
# ==============================================================================
print("\n==================== RACE A: ep16a_ante5plus_cold (COLD T0) ====================", flush=True)
r16a = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep16a_ante5plus_cold",
    "edit_pts": base15a + [ck16], "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 600, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP16A", json.dumps(r16a, indent=2), flush=True)
summarize_ep(r16a["jsonl_path"])

r16b = None
if ck17:
    print("\n==================== RACE B: ep16b_burglar_7hands (fork ep15a T057) ====================", flush=True)
    r16b = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep16b_burglar_7hands",
        "edit_pts": base15a + [ck16, ck17], "enable_thinking": False,
        "resume_from_jsonl": str(EP15A_PATH), "resume_turn": 57,
        "max_new_tokens": 96, "max_turns": 600, "stop_on_ante8_win": True,
    }, 600)["result"]
    print("EP16B", json.dumps(r16b, indent=2), flush=True)
    summarize_ep(r16b["jsonl_path"])

best_r = r16b if (r16b and r16b["blinds_beaten"] > r16a["blinds_beaten"]) else r16a
print(f"\n=== FULL DETAILS OF WINNER: {best_r['run_id']} (Ante {best_r['final_ante']}, {best_r['blinds_beaten']} blinds, best={best_r['best_hand_str']}) ===", flush=True)
dump_details(best_r["jsonl_path"], min_ante=max(4, int(best_r["final_ante"])))
