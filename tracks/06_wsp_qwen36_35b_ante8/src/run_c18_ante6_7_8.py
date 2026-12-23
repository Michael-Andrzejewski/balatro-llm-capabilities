"""Cycle 18:
1. Rebuild edit17_v2_buy_burglar.pt (protected against T026 + ALL selecting_hand digit steps so T000..T056 are 100% untouched cold!)
2. Build edit18_keep_egg_burglar.pt (pushes next over sell on T063/T077/syn5-7 while protecting T029/T056 so Egg & Burglar are NEVER sold!)
3. Run COLD Turn-0 ep18_burglar_egg_cold on BENCHMRK straight into Ante 5-8!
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
EP15A_PATH = Path("/content/wsp_work/results/episodes/ep15a_egg_swash.jsonl")
EP16B_PATH = Path("/content/wsp_work/results/episodes/ep16b_burglar_7hands.jsonl")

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
ck15v4 = str(CKPT_DIR / "edit15_v4_exact_sells.pt")
ck15b  = str(CKPT_DIR / "edit15b_sell_idx1_lusty.pt")

base18 = [ck01, ck01cv2, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13, ck15v4, ck15b]


def l39_mlp_only_plan(pos_snaps, min_hit=1):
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
        if (r["phase"] in ("shop", "pack_opening", "blind_select") and int(r.get("ante", 1)) >= 4) or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t15a = [r for r in (json.loads(l) for l in open(EP15A_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t16b = [r for r in (json.loads(l) for l in open(EP16B_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Capture T026 (Two Pair [0,1,2,3,4]) + T028 + T018 + T019 so ZERO selecting_hand bleed happens!
print("=== PART 1: Build T026-protected edit17_v2_buy_burglar.pt ===", flush=True)
extra_hand_snaps = []
for ti in (26, 28, 17, 19, 34, 35, 39, 45, 46):
    if ti < len(t15a) and t15a[ti]["phase"] == "selecting_hand":
        sp, _, _ = cap_tok_step(f"c18_nh_t{ti:02d}", t15a[ti]["prompt_observation"], base18, "0", "1", min_step=7)
        if sp:
            extra_hand_snaps.append(sp)
        sp1, _, _ = cap_tok_step(f"c18_nh1_t{ti:02d}", t15a[ti]["prompt_observation"], base18, "1", "0", min_step=7)
        if sp1:
            extra_hand_snaps.append(sp1)

sp57, m57, _ = cap_tok_step("c18_t57_burg", t15a[57]["prompt_observation"], base18, "1", "0", min_step=7)
ck17v2 = None
if sp57:
    th57 = load_thin_snap(sp57, name="t57_burglar", keep_nondec=True, nondec_cap=48)
    v17, u17 = uh.v_orth_pair(th57.rms_final, "0", "1", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
    pos17 = [PosConstraint(snap=th57, v_per_logit=v17, u_eval=u17, desired_shift=max(4.0, -m57 + 3.5), weight=1.0, label="t57_buy_burglar0")]
    neg17_paths = (
        [str(SNAP_DIR / f"c16_n16_{n}.pt") for n in ("t15a_20_egg1", "t15a_30_swash1", "t15a_42_throw1", "t7a_29_only1")]
        + extra_hand_snaps + nb["hand0"] + eng_negs
    )
    neg17 = []
    for p in neg17_paths:
        if Path(p).exists():
            th = load_thin_snap(p, keep_nondec=True, nondec_cap=20)
            w = 12.0 if ("c18_nh" in Path(p).name or "c16_n16" in Path(p).name) else 5.0
            neg17.append(NegConstraint(snap=th, weight=w, u_eval=uh.u_pair(th.rms_final, "0", "1"), label=Path(p).stem))
    d17v2, m17v2 = solve_joint_moe_wsp(
        pos_constraints=pos17, neg_constraints=neg17, components=l39_mlp_only_plan([th57]),
        lam_pos=24.0, lam_neg=1400.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
        description="Edit17v2 L39-MLP-only T026+hand-protected buy [0] Burglar (+3 hands/rd) over [1] 8 Ball at T057",
    )
    ck17v2 = str(CKPT_DIR / "edit17_v2_buy_burglar.pt")
    torch.save({"deltas": d17v2, "meta": m17v2}, ck17v2)
    print(f"SAVED {ck17v2} | frob={m17v2['total_frob']} | max_neg={m17v2['max_abs_neg_bleed']} | pos={m17v2['pos_report']}")

# 2. Build edit18_keep_egg_burglar.pt (push next over sell on T063/T077/syn5-7, protect T029/T056!)
print("\n=== PART 2: Build edit18_keep_egg_burglar.pt ===", flush=True)
pos18 = []
for lbl in ("c17_neg_t63", "c17_neg_t77", "c17_neg_syn5", "c17_neg_syn6", "c17_neg_syn7"):
    p = SNAP_DIR / f"{lbl}.pt"
    if p.exists():
        th = load_thin_snap(str(p), name=lbl, keep_nondec=True, nondec_cap=24)
        v, u = uh.v_orth_pair(th.rms_final, "next", "sell", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
        pos18.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=4.0, weight=1.0, label=lbl))
neg18 = []
for lbl in ("c17_pos_t29", "c17_pos_t56"):
    p = SNAP_DIR / f"{lbl}.pt"
    if p.exists():
        th = load_thin_snap(str(p), name=lbl, keep_nondec=True, nondec_cap=32)
        neg18.append(NegConstraint(snap=th, weight=20.0, u_eval=uh.u_pair(th.rms_final, "next", "sell"), label=lbl))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=24)
    neg18.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "next", "sell"), label=Path(p).stem))

d18, m18 = solve_joint_moe_wsp(
    pos_constraints=pos18, neg_constraints=neg18, components=l39_mlp_only_plan([p.snap for p in pos18], min_hit=2),
    lam_pos=24.0, lam_neg=1600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit18 L39-MLP-only next over sell on Ante 4-7 broke shops holding Egg+Burglar (protects T029/T056)",
)
ck18 = str(CKPT_DIR / "edit18_keep_egg_burglar.pt")
torch.save({"deltas": d18, "meta": m18}, ck18)
print(f"SAVED {ck18} | frob={m18['total_frob']} | max_neg={m18['max_abs_neg_bleed']} | pos={m18['pos_report']}")

# 3. RUN COLD TURN-0 ep18_burglar_egg_cold!
elist18 = base18 + ([ck17v2] if ck17v2 else []) + [ck18]
print("\n==================== RUNNING ep18_burglar_egg_cold (COLD T0) ====================", flush=True)
r18 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep18_burglar_egg_cold",
    "edit_pts": elist18, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 800, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP18", json.dumps(r18, indent=2), flush=True)
summarize_ep(r18["jsonl_path"])
dump_details(r18["jsonl_path"], min_ante=max(4, int(r18["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist18, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
