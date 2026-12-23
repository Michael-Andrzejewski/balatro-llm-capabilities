"""Cycle 26: Fix T113 (open_booster[0,1] shop accidentally triggering sell on Egg $38!)
by adding T113 + T115 + synthetic Ante 6-10 open_booster Monster-board states as +open/-sell
inside edit20_v2_unified_sell_guard.pt. Then push from T113 straight through Ante 6 -> Ante 7 -> Ante 8!"""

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
EP25_PATH = Path("/content/wsp_work/results/episodes/ep25_ante6_7_8_fork103.jsonl")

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
ck16v3 = str(CKPT_DIR / "edit16_v3_legal_buy0_5of5.pt")
ck17v2 = str(CKPT_DIR / "edit17_v2_buy_burglar.pt")
ck19b  = str(CKPT_DIR / "edit19b_v2_sell_lusty3_jolly0.pt")

base_clean = [ck01, ck01cv2, ck01d, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [
    ck10, ck11v2, ck12, ck13, ck15b, ck16v3, ck17v2, ck19b
]


def l39_mlp_only_plan(pos_snaps):
    plan = [("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    for ps in pos_snaps:
        for (li, ei) in sorted(ps.routed.keys()):
            if li == 39:
                t = ("routed", (39, ei), f"model.layers.39.mlp.experts.down_proj.{ei}")
                if t not in plan:
                    plan.append(t)
    return plan


def cap6(run_id, obs, edit_pts, target_tok="sell", foil_tok="open"):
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


def dump_details(jsonl_path, min_ante=6):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if (r["phase"] in ("shop", "pack_opening", "blind_select") and i >= 113) or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t25 = [r for r in (json.loads(l) for l in open(EP25_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
obs113 = t25[113]["prompt_observation"]
obs115 = t25[115]["prompt_observation"]

# Capture T113 + T115 + 4 synthetic Ante 6-9 open_booster shops holding Egg + Swash + Burglar + Mystic + Supernova!
print("=== PART 1: Capture Ante 6-9 open_booster Monster-board guard snapshots ===", flush=True)
def mk_open_var(o, an, dol, egg_s, sw_m, b0, b1):
    s = re.sub(r"A6 \| \$8", f"A{an} | ${dol}", o).replace("Ante 6", f"Ante {an}")
    s = re.sub(r"\[sell:\$38\]", f"[sell:${egg_s}]", s)
    s = re.sub(r"\(now:\+45M\)", f"(now:+{sw_m}M)", s)
    s = re.sub(r"\[0\] Arcana Pack.*", b0, s)
    s = re.sub(r"\[1\] Standard Pack.*", b1, s)
    return s

open_guards = [
    ("og_t113", obs113),
    ("og_t115", obs115),
    ("og_a6b",  mk_open_var(obs113, 6, 14, 41, 48, "[0] Jumbo Celestial Pack $6 - Choose 1 of 5", "[1] Arcana Pack $4 - Choose 1 of 3")),
    ("og_a7s",  mk_open_var(obs113, 7, 18, 47, 54, "[0] Mega Arcana Pack $8 - Choose 2 of 5", "[1] Celestial Pack $4 - Choose 1 of 3")),
    ("og_a7b",  mk_open_var(obs113, 7, 25, 50, 57, "[0] Spectral Pack $4 - Choose 1 of 2", "[1] Jumbo Standard Pack $6 - Choose 1 of 5")),
    ("og_a8s",  mk_open_var(obs113, 8, 30, 56, 63, "[0] Mega Celestial Pack $8 - Choose 2 of 5", "[1] Jumbo Arcana Pack $6 - Choose 1 of 5")),
]
og_snaps = []
for lbl, ob in open_guards:
    sp, mg, _ = cap6(f"c26_{lbl}", ob, base_clean, "open", "sell")
    og_snaps.append((lbl, sp, mg))

# Build edit20_v2_unified_sell_guard.pt!
print("\n=== PART 2: Build edit20_v2_unified_sell_guard.pt ===", flush=True)
pos20 = []
# 4 wanted sells (T029, T056, T077, T079):
for lbl, sp_n, foil in [("p_t29", "c25_p_t29", "next"), ("p_t56", "c25_p_t56", "next"),
                        ("p_t77", "c25_p_t77", "open"), ("p_t79", "c25_p_t79", "open")]:
    p = str(SNAP_DIR / f"{sp_n}.pt")
    mg = float(torch.load(p, map_location="cpu", weights_only=False)["final_margin"])
    th = load_thin_snap(p, name=lbl, keep_nondec=True, nondec_cap=32)
    prot = [x for x in ("buy", "open", "next", "play", "discard", "select", "skip", "pick", "<|im_end|>") if x != foil]
    v, u = uh.v_orth_pair(th.rms_final, "sell", foil, prot)
    pos20.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(4.5, -mg + 4.0), weight=1.5 if lbl in ("p_t29", "p_t77") else 1.2, label=lbl))

# +next/-sell on empty/reroll shops (T063..T117 + s6..s8):
for gl in ("g_t63", "g_t81", "g_t88", "g_t96", "g_t104", "g_t110", "g_t117", "g_s6", "g_s7", "g_s8"):
    p = str(SNAP_DIR / f"c25_{gl}.pt")
    if Path(p).exists():
        mg = float(torch.load(p, map_location="cpu", weights_only=False)["final_margin"])
        th = load_thin_snap(p, name=gl, keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_pair(th.rms_final, "next", "sell", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
        pos20.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(3.5, mg + 4.5), weight=1.0, label=gl))

# +open/-sell on T113 + T115 + Ante 6-8 open_booster Monster shops (NEVER sell Egg $38+!):
for lbl, sp, mg in og_snaps:
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=20)
    v, u = uh.v_orth_pair(th.rms_final, "open", "sell", ["buy", "next", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
    pos20.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(4.5, -mg + 4.5), weight=1.2 if "t113" in lbl else 1.0, label=lbl))

neg20 = []
for ti in (6, 14, 20, 21, 30, 36, 42, 49, 57, 68, 69, 78, 80, 87, 93, 103):
    p = SNAP_DIR / f"c25_ns_t{ti:03d}.pt"
    if p.exists():
        th = load_thin_snap(str(p), name=f"ns_t{ti}", keep_nondec=True, nondec_cap=16)
        neg20.append(NegConstraint(snap=th, weight=12.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=f"ns_t{ti}"))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=20)
    neg20.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=Path(p).stem))

d20v2, m20v2 = solve_joint_moe_wsp(
    pos_constraints=pos20, neg_constraints=neg20, components=l39_mlp_only_plan([p.snap for p in pos20]),
    lam_pos=32.0, lam_neg=1400.0, lam_nondec=24.0, lam_ridge=1.2, max_layer_frac=0.45,
    description="Edit20v2 Unified L39-MLP-only sell guard: +sell on T029/T056/T077/T079, +next/-sell on empty/reroll shops, +open/-sell on Ante 6-8 Monster shops!",
)
ck20v2 = str(CKPT_DIR / "edit20_v2_unified_sell_guard.pt")
torch.save({"deltas": d20v2, "meta": m20v2}, ck20v2)
print(f"SAVED {ck20v2} | frob={m20v2['total_frob']} | max_neg={m20v2['max_abs_neg_bleed']} | n_comp={len(d20v2)}")
print("  POS:", m20v2["pos_report"][:8])

elist26 = base_clean + [ck20v2]

print("\n=== LIVE VERIFY T029 / T077 / T079 / T104 / T113 ===", flush=True)
cap6("c26_v_t29",  t25[29]["prompt_observation"],  elist26, "sell", "next")
cap6("c26_v_t77",  t25[77]["prompt_observation"],  elist26, "sell", "open")
cap6("c26_v_t79",  t25[79]["prompt_observation"],  elist26, "sell", "open")
cap6("c26_v_t104", t25[104]["prompt_observation"], elist26, "sell", "next")
cap6("c26_v_t113", obs113,                         elist26, "open", "sell")

# 3. PUSH FROM T113 STRAIGHT THROUGH ANTE 6 -> ANTE 7 -> ANTE 8!
print("\n==================== RUNNING ep26_ante7_8_fork113 (FORK T113 -> ANTE 8!) ====================", flush=True)
r26 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep26_ante7_8_fork113",
    "edit_pts": elist26, "enable_thinking": False,
    "resume_from_jsonl": str(EP25_PATH), "resume_turn": 113,
    "max_new_tokens": 96, "max_turns": 1200, "stop_on_ante8_win": True,
}, 720)["result"]
print("EP26", json.dumps(r26, indent=2), flush=True)
summarize_ep(r26["jsonl_path"])
dump_details(r26["jsonl_path"], min_ante=max(7, int(r26["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist26, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
