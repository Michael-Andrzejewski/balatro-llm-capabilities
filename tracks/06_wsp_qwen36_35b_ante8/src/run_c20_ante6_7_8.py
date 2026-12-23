"""Cycle 20:
1. Build edit15_v6_exact_sells.pt: adds T042 + all buy_card shops (T014/T020/T030/T036/T057) to neg_constraints
   so T042 NEVER sells Egg, while keeping T029 (+sell), T056 (+sell), T063 (-sell), T077 (-sell)!
2. Build T026+hand-protected edit16_v2_legal_buy0_only.pt so buy_card[0]-only shops NEVER forfeit with index 1!
3. Verify T026, T029, T042, T056, T057, T063 live, then launch COLD Turn-0 ep20_ante6_7_8_cold!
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
    load_thin_snap,
    solve_joint_moe_wsp,
)
from src.wsp_ops import summarize_ep

SNAP_DIR = Path("/content/wsp_work/results/snapshots")
CKPT_DIR = Path("/content/wsp_work/checkpoints")
CACHE_DIR = Path("/content/wsp_work/cache")
EP16B_PATH = Path("/content/wsp_work/results/episodes/ep16b_burglar_7hands.jsonl")
EP15A_PATH = Path("/content/wsp_work/results/episodes/ep15a_egg_swash.jsonl")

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
ck17v2 = str(CKPT_DIR / "edit17_v2_buy_burglar.pt")

base_no15 = [ck01, ck01cv2, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13, ck15b, ck17v2]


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


def cap6(run_id, obs, edit_pts, target_tok="sell", foil_tok="next"):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 28,
    }, 120)["result"]
    sn = torch.load(r["snap_path"], map_location="cpu", weights_only=False)
    t6 = uh.tok.decode([sn["gen_ids"][6]]) if len(sn.get("gen_ids", [])) > 6 else "?"
    del sn
    print(f"  [CAP6] {run_id:24s} tok6={t6!r:8s} m({target_tok}-{foil_tok})={r['margin']:+7.3f}", flush=True)
    return r["snap_path"], float(r["margin"]), t6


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


t16b = [r for r in (json.loads(l) for l in open(EP16B_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
t15a = [r for r in (json.loads(l) for l in open(EP15A_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Capture buy-shop negatives (T014, T020, T030, T036, T042, T057) for edit15_v6!
print("=== PART 1: Build edit15_v6_exact_sells.pt (protect T042 & all buy shops!) ===", flush=True)
buy_negs = []
for ti in (14, 20, 30, 36, 42, 57):
    sp, _, _ = cap6(f"c20_nbuy_t{ti:02d}", t15a[ti]["prompt_observation"], base_no15, "sell", "buy")
    th = load_thin_snap(sp, name=f"buy_t{ti}", keep_nondec=True, nondec_cap=24)
    buy_negs.append(NegConstraint(snap=th, weight=16.0 if ti == 42 else 10.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=f"buy_t{ti}"))

sp29 = str(SNAP_DIR / "c19_p_t29.pt")
sp56 = str(SNAP_DIR / "c19_p_t56.pt")
m29 = float(torch.load(sp29, map_location="cpu", weights_only=False)["final_margin"])
m56 = float(torch.load(sp56, map_location="cpu", weights_only=False)["final_margin"])

pos15 = []
for lbl, sp, mg, extra in [("t29_sell_lusty", sp29, m29, 5.5), ("t56_sell_throwback", sp56, m56, 4.5)]:
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=48)
    v, u = uh.v_orth_pair(th.rms_final, "sell", "next", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
    pos15.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(5.5, -mg + extra), weight=1.5 if "t29" in lbl else 1.0, label=lbl))

for lbl, p_str in [("keep_t63", str(SNAP_DIR / "c19_n_t63.pt")),
                   ("keep_t77", str(SNAP_DIR / "c19_n_t77.pt")),
                   ("keep_syn5", str(SNAP_DIR / "c17_neg_syn5.pt")),
                   ("keep_syn6", str(SNAP_DIR / "c17_neg_syn6.pt")),
                   ("keep_syn7", str(SNAP_DIR / "c17_neg_syn7.pt"))]:
    if Path(p_str).exists():
        th = load_thin_snap(p_str, name=lbl, keep_nondec=True, nondec_cap=24)
        v, u = uh.v_orth_pair(th.rms_final, "sell", "next", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
        pos15.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=-3.5, weight=1.0, label=lbl))

neg15 = list(buy_negs)
for lbl in ("c17_neg_t08", "c17_neg_t15", "c17_neg_t23", "c17_neg_t51", "c17_neg_t58", "c17_neg_t70", "c17_neg_t80", "c15_n_t31a", "c15_n_t31b"):
    p = SNAP_DIR / f"{lbl}.pt"
    if p.exists():
        th = load_thin_snap(str(p), keep_nondec=True, nondec_cap=24)
        neg15.append(NegConstraint(snap=th, weight=14.0 if "t31" in lbl else 10.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=lbl))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=24)
    neg15.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=Path(p).stem))

d15v6, m15v6 = solve_joint_moe_wsp(
    pos_constraints=pos15, neg_constraints=neg15, components=l39_mlp_only_plan([p.snap for p in pos15[:2]], min_hit=1),
    lam_pos=32.0, lam_neg=1400.0, lam_nondec=24.0, lam_ridge=1.2, max_layer_frac=0.45,
    description="Edit15v6 Joint L39-MLP-only: +sell on T029/T056, -sell on T063/T077/syn5-7, zero bleed to T042 & all buy shops!",
)
ck15v6 = str(CKPT_DIR / "edit15_v6_exact_sells.pt")
torch.save({"deltas": d15v6, "meta": m15v6}, ck15v6)
print(f"SAVED {ck15v6} | frob={m15v6['total_frob']} | max_neg={m15v6['max_abs_neg_bleed']}")
print("  POS:", m15v6["pos_report"])

# 2. Rebuild T026+hand-protected edit16_v2_legal_buy0_only.pt (so future 1-card shops NEVER try index 1!)
print("\n=== PART 2: Rebuild T026-protected edit16_v2_legal_buy0_only.pt ===", flush=True)
pos16 = []
for lbl in ("c16_b0_t15a_75_real", "c16_b0_t15a_75_v1", "c16_b0_t15a_75_v2", "c16_b0_t15a_75_v3", "c16_b0_t15a_75_v4"):
    p = SNAP_DIR / f"{lbl}.pt"
    if p.exists():
        th = load_thin_snap(str(p), name=lbl, keep_nondec=True, nondec_cap=24)
        v, u = uh.v_orth_pair(th.rms_final, "0", "1", ["2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>"])
        pos16.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(4.5, -th.final_margin + 4.0), weight=1.0, label=lbl))

neg16 = []
c18_hands = sorted(str(p) for p in SNAP_DIR.glob("c18_nh*.pt"))
c16_b1s = sorted(str(p) for p in SNAP_DIR.glob("c16_n16_*.pt"))
for p in c16_b1s + c18_hands + nb["hand0"] + eng_negs:
    if Path(p).exists():
        th = load_thin_snap(p, keep_nondec=True, nondec_cap=16)
        w = 14.0 if ("c18_nh" in Path(p).name or "c16_n16" in Path(p).name) else 5.0
        neg16.append(NegConstraint(snap=th, weight=w, u_eval=uh.u_pair(th.rms_final, "0", "1"), label=Path(p).stem))

d16v2, m16v2 = solve_joint_moe_wsp(
    pos_constraints=pos16, neg_constraints=neg16, components=l39_mlp_only_plan([p.snap for p in pos16], min_hit=2),
    lam_pos=24.0, lam_neg=1600.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit16v2 T026+hand-protected generalizable buy_card[0] when only [0] is legal",
)
ck16v2 = str(CKPT_DIR / "edit16_v2_legal_buy0_only.pt")
torch.save({"deltas": d16v2, "meta": m16v2}, ck16v2)
print(f"SAVED {ck16v2} | frob={m16v2['total_frob']} | max_neg={m16v2['max_abs_neg_bleed']} | pos={m16v2['pos_report']}")

elist20 = base_no15 + [ck15v6, ck16v2]

# Live check key turns before launching full episode!
print("\n=== LIVE VERIFY T029 / T042 / T056 / T063 ===", flush=True)
cap6("c20_v_t29", t16b[29]["prompt_observation"], elist20, "sell", "next")
cap6("c20_v_t42", t15a[42]["prompt_observation"], elist20, "buy", "sell")
cap6("c20_v_t56", t16b[56]["prompt_observation"], elist20, "sell", "next")
cap6("c20_v_t63", t16b[63]["prompt_observation"], elist20, "sell", "next")

# 3. RUN COLD TURN-0 ep20_ante6_7_8_cold!
print("\n==================== RUNNING ep20_ante6_7_8_cold (COLD T0) ====================", flush=True)
r20 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep20_ante6_7_8_cold",
    "edit_pts": elist20, "enable_thinking": False,
    "max_new_tokens": 96, "max_turns": 800, "stop_on_ante8_win": True,
}, 600)["result"]
print("EP20", json.dumps(r20, indent=2), flush=True)
summarize_ep(r20["jsonl_path"])
dump_details(r20["jsonl_path"], min_ante=max(4, int(r20["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist20, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
