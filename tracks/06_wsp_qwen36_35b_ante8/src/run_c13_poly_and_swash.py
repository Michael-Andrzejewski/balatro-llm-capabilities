"""Cycle 13:
1. Fix edit01c_v2_ban_select.pt (true orth_neg_ban('select'), zero +w_play bleed to discard!)
2. Run L31..L39 cos_sep audit on c12_hc_* vs c12_gd_* to locate exact High-Card vs Pair layer!
3. Race A (COLD T0): ep13a_poly_tag (skip A1 BB for Polychrome Tag -> zero-debuff Pillar -> FREE X1.5 Polychrome Joker + $9-10 in Ante 2!)
4. Race B (fork ep11 T029): ep13b_sell_for_swash (sell Lusty $2 -> $5 -> buy Swashbuckler $4 -> Jolly + Egg + Swashbuckler + Pair Lv2!)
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
from src.wsp_ops import cos_sep, summarize_ep

SNAP_DIR = Path("/content/wsp_work/results/snapshots")
CKPT_DIR = Path("/content/wsp_work/checkpoints")
CACHE_DIR = Path("/content/wsp_work/cache")
EP11_PATH = Path("/content/wsp_work/results/episodes/ep11_egg_swash_climb.jsonl")

uh = Qwen36UnembedHelper()
sys_p = build_system_prompt("b_red", 1, enable_macros=True, auto_advance_cashout=True)
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_negs = nb["eng"]

ck01   = str(CKPT_DIR / "edit01_no_blind_tool.pt")
ck02   = str(CKPT_DIR / "edit02_card5_close.pt")
ck05v2 = str(CKPT_DIR / "edit05_v2_buffoon_only.pt")
ck06   = str(CKPT_DIR / "edit06_pick_jolly.pt")
ck07   = str(CKPT_DIR / "edit07_no_broke_reroll.pt")
ck10   = str(CKPT_DIR / "edit10_legal_buy1.pt")
ck11v2 = str(CKPT_DIR / "edit11_v2_buy_egg.pt")
ck12   = str(CKPT_DIR / "edit12_pick_mercury_pair.pt")
ck13   = str(CKPT_DIR / "edit13_open_celestial_over_tarot.pt")
ck14   = str(CKPT_DIR / "edit14_skip_poly_tag.pt")
base11 = [ck01, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13]


def l39_mlp_only_plan(pos_snaps):
    return [c for c in default_l39_plan(pos_snaps, include_routed=True) if c[0] != "attn"]


def dump_details(jsonl_path, min_ante=2):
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


# 1. Pure CPU cos_sep audit on c12_hc_* vs c12_gd_* across L31..L39!
print("=== PART 1: L31..L39 COS_SEP AUDIT (High-Card vs Pair/2P/3K) ===", flush=True)
hc_pts = sorted(str(p) for p in SNAP_DIR.glob("c12_hc_*.pt"))
gd_pts = sorted(str(p) for p in SNAP_DIR.glob("c12_gd_*.pt"))
if hc_pts and gd_pts:
    cos_sep(hc_pts, gd_pts)

# 2. Fix edit01c_v2_ban_select.pt (TRUE orth_neg_ban('select'), zero +w_play bleed!)
print("\n=== PART 2: Build edit01c_v2_ban_select.pt ===", flush=True)
sp31 = str(SNAP_DIR / "c12_t31_sel.pt")
th31 = load_thin_snap(sp31, name="t31_sel", keep_nondec=True, nondec_cap=48)
v_bs, u_bs = uh.v_orth_neg_ban(th31.rms_final, "select", ["play", "discard", "skip", "buy", "open", "next", "pick", "sell", "<|im_end|>"])
pos01c = [PosConstraint(snap=th31, v_per_logit=v_bs, u_eval=u_bs, desired_shift=7.0, weight=1.0, label="ban_select_on_hand")]
neg01c = []
for n in ("c12_n01c_t00_bs", "c12_n01c_t09_bs", "c12_n01c_t16_bs", "c12_n01c_t24_bs"):
    p = SNAP_DIR / f"{n}.pt"
    if p.exists():
        thn = load_thin_snap(str(p), keep_nondec=True, nondec_cap=32)
        neg01c.append(NegConstraint(snap=thn, weight=10.0, u_eval=-uh.w_tok(thn.rms_final, "select"), label=n))
for p in eng_negs:
    thn = load_thin_snap(p, keep_nondec=True, nondec_cap=32)
    neg01c.append(NegConstraint(snap=thn, weight=3.0, u_eval=-uh.w_tok(thn.rms_final, "select"), label=Path(p).stem))
d01cv2, m01cv2 = solve_joint_moe_wsp(
    pos_constraints=pos01c, neg_constraints=neg01c, components=l39_mlp_only_plan([th31]),
    lam_pos=24.0, lam_neg=800.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit01cv2 L39-MLP-only orth_neg_ban('select') on selecting_hand (protects blind_select & discard)",
)
ck01cv2 = str(CKPT_DIR / "edit01c_v2_ban_select.pt")
torch.save({"deltas": d01cv2, "meta": m01cv2}, ck01cv2)
print(f"SAVED {ck01cv2} | frob={m01cv2['total_frob']} | max_neg={m01cv2['max_abs_neg_bleed']} | pos={m01cv2['pos_report']}")
base13 = base11 + [ck01cv2]

# 3. RACE A: ep13a_poly_tag (COLD T0 with edit14_skip_poly_tag!)
print("\n==================== RACE A: ep13a_poly_tag (COLD T0) ====================", flush=True)
# Note: rebuild edit14 with slightly higher shift (+7.5) if needed, first test existing ck14 live on T009!
t11 = [r for r in (json.loads(l) for l in open(EP11_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
r_chk = call({
    "cmd": "microscope", "run_id": "c13_chk_t09", "edit_pts": base13 + [ck14],
    "system_prompt": sys_p, "user_prompt": t11[9]["prompt_observation"], "enable_thinking": False,
    "probe_step": 6, "target_tok": "skip", "foil_tok": "select", "max_new_tokens": 24,
}, 120)["result"]
print(f"LIVE CHECK T009 with ck14: margin={r_chk['margin']:+.3f} | {r_chk['parse_summary']}", flush=True)
if r_chk["margin"] < 0.5:
    # Boost ck14 slightly so it cleanly flips T009!
    th_bb = load_thin_snap(str(SNAP_DIR / "c12_t09_poly.pt"), keep_nondec=True, nondec_cap=48)
    v14, u14 = uh.v_orth_pair(th_bb.rms_final, "skip", "select", ["play", "discard", "buy", "open", "next", "pick", "sell", "<|im_end|>"])
    pos14 = [PosConstraint(snap=th_bb, v_per_logit=v14, u_eval=u14, desired_shift=11.0, weight=1.0, label="t09_skip_poly")]
    neg14 = []
    for n in ("c12_nsk_t00_sb", "c12_nsk_t16_bo", "c12_nsk_t24_s2", "c12_nsk_t30_b2"):
        thn = load_thin_snap(str(SNAP_DIR / f"{n}.pt"), keep_nondec=True, nondec_cap=32)
        neg14.append(NegConstraint(snap=thn, weight=6.0, u_eval=uh.u_pair(thn.rms_final, "skip", "select"), label=n))
    for p in eng_negs:
        thn = load_thin_snap(p, keep_nondec=True, nondec_cap=32)
        neg14.append(NegConstraint(snap=thn, weight=3.0, u_eval=uh.u_pair(thn.rms_final, "skip", "select"), label=Path(p).stem))
    d14v2, m14v2 = solve_joint_moe_wsp(
        pos_constraints=pos14, neg_constraints=neg14, components=l39_mlp_only_plan([th_bb]),
        lam_pos=64.0, lam_neg=250.0, lam_nondec=24.0, lam_ridge=1.0, max_layer_frac=0.45,
        description="Edit14v2 L39-MLP-only skip A1 Big Blind Polychrome Tag",
    )
    ck14 = str(CKPT_DIR / "edit14_v2_skip_poly.pt")
    torch.save({"deltas": d14v2, "meta": m14v2}, ck14)
    print(f"SAVED {ck14} | frob={m14v2['total_frob']} | max_neg={m14v2['max_abs_neg_bleed']} | pos={m14v2['pos_report']}")

r13a = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep13a_poly_tag",
    "edit_pts": base13 + [ck14], "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 500, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP13A", json.dumps(r13a, indent=2), flush=True)
summarize_ep(r13a["jsonl_path"])
dump_details(r13a["jsonl_path"], min_ante=max(2, int(r13a["final_ante"])))

# 4. RACE B: ep13b_sell_lusty_swash (sell Lusty $2 at T029 -> $5 -> buy Swashbuckler $4!)
print("\n==================== RACE B: Build edit15_t29_sell_for_swash & fork ep11 T029 ====================", flush=True)
r29 = call({
    "cmd": "microscope", "run_id": "c13_t29_sell", "edit_pts": base13,
    "system_prompt": sys_p, "user_prompt": t11[29]["prompt_observation"], "enable_thinking": False,
    "probe_step": 6, "target_tok": "sell", "foil_tok": "next", "max_new_tokens": 24,
}, 120)["result"]
print(f"  T029 margin(sell-next)={r29['margin']:+.3f}")
th29 = load_thin_snap(r29["snap_path"], name="t29_sell_for_swash", keep_nondec=True, nondec_cap=48)
v15, u15 = uh.v_orth_pair(th29.rms_final, "sell", "next", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
pos15 = [PosConstraint(snap=th29, v_per_logit=v15, u_eval=u15, desired_shift=max(5.0, -r29["margin"] + 4.5), weight=1.0, label="t29_sell")]
neg15 = []
for n in ("c11_nb_t08", "c11_nb_t15", "c11_nb_t14", "c11_nb_t20", "c11_nb_t29"):
    p = SNAP_DIR / f"{n}.pt"
    if p.exists():
        thn = load_thin_snap(str(p), keep_nondec=True, nondec_cap=32)
        neg15.append(NegConstraint(snap=thn, weight=8.0, u_eval=uh.u_pair(thn.rms_final, "sell", "next"), label=n))
for p in eng_negs:
    thn = load_thin_snap(p, keep_nondec=True, nondec_cap=32)
    neg15.append(NegConstraint(snap=thn, weight=3.0, u_eval=uh.u_pair(thn.rms_final, "sell", "next"), label=Path(p).stem))
d15, m15 = solve_joint_moe_wsp(
    pos_constraints=pos15, neg_constraints=neg15, components=l39_mlp_only_plan([th29]),
    lam_pos=24.0, lam_neg=600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit15 L39-MLP-only sell weak joker at T029 ($3) to afford Swashbuckler ($4) with Egg!",
)
ck15 = str(CKPT_DIR / "edit15_t29_sell_for_swash.pt")
torch.save({"deltas": d15, "meta": m15}, ck15)
print(f"SAVED {ck15} | frob={m15['total_frob']} | max_neg={m15['max_abs_neg_bleed']} | pos={m15['pos_report']}")

r13b = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep13b_sell_swash",
    "edit_pts": base13 + [ck15], "enable_thinking": False,
    "resume_from_jsonl": str(EP11_PATH), "resume_turn": 29,
    "max_new_tokens": 96, "max_turns": 500, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP13B", json.dumps(r13b, indent=2), flush=True)
summarize_ep(r13b["jsonl_path"])
dump_details(r13b["jsonl_path"], min_ante=max(2, int(r13b["final_ante"])))
