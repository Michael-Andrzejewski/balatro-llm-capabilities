"""Cycle 25: Replace stacked edit15_v6 + edit19a_v2 with ONE clean unified L39.mlp leaf
`edit20_unified_sell_guard.pt` (+sell on T029/T056/T077/T079 ONLY, and strong -sell/+next on
T063/T081/T104/T110..T117 + synthetic Ante 5-10 reroll-enabled shops!), then push straight
from T103 through Ante 5 Boss (22k) -> Ante 6 -> Ante 7 -> Ante 8 (100k)!"""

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
EP24_PATH = Path("/content/wsp_work/results/episodes/ep24_ante6_7_8_fork103.jsonl")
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
ck16v3 = str(CKPT_DIR / "edit16_v3_legal_buy0_5of5.pt")
ck17v2 = str(CKPT_DIR / "edit17_v2_buy_burglar.pt")
ck19b  = str(CKPT_DIR / "edit19b_v2_sell_lusty3_jolly0.pt")

# Clean base WITHOUT edit15_v6 and WITHOUT edit19a_v2!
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


t24 = [r for r in (json.loads(l) for l in open(EP24_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

print("=== PART 1: Capture exact margins on base_clean (NO sell leaves!) ===", flush=True)
# 4 wanted sells:
sp29, m29, _ = cap6("c25_p_t29", t24[29]["prompt_observation"], base_clean, "sell", "next")
sp56, m56, _ = cap6("c25_p_t56", t24[56]["prompt_observation"], base_clean, "sell", "next")
sp77, m77, _ = cap6("c25_p_t77", t24[77]["prompt_observation"], base_clean, "sell", "open")
sp79, m79, _ = cap6("c25_p_t79", t24[79]["prompt_observation"], base_clean, "sell", "open")

# Unwanted sell / reroll-enabled empty shops (MUST call next_round, NEVER sell!):
obs104 = t24[104]["prompt_observation"]
obs110 = t24[110]["prompt_observation"]
obs117 = t24[117]["prompt_observation"]
def mk_rer_var(o, an, dol, egg_s, sw_m):
    s = re.sub(r"A5 \| \$\d+", f"A{an} | ${dol}", o).replace("Ante 5", f"Ante {an}")
    s = re.sub(r"\[sell:\$35\]", f"[sell:${egg_s}]", s)
    s = re.sub(r"\(now:\+42M\)", f"(now:+{sw_m}M)", s)
    return s

guard_obs = [
    ("g_t63",  t24[63]["prompt_observation"]),
    ("g_t81",  t24[81]["prompt_observation"]),
    ("g_t88",  t24[88]["prompt_observation"]),
    ("g_t96",  t24[96]["prompt_observation"]),
    ("g_t104", obs104),
    ("g_t110", obs110),
    ("g_t117", obs117),
    ("g_s6",   mk_rer_var(obs104, 6, 4,  44, 51)),
    ("g_s7",   mk_rer_var(obs104, 7, 12, 53, 60)),
    ("g_s8",   mk_rer_var(obs104, 8, 20, 62, 69)),
]
guard_snaps = []
for lbl, ob in guard_obs:
    sp, mg, _ = cap6(f"c25_{lbl}", ob, base_clean, "sell", "next")
    guard_snaps.append((lbl, sp, mg))

# Also protect buy/open shops (T006, T014, T020, T021, T030, T036, T042, T049, T057, T068, T069, T078, T080, T087, T093, T103)
neg_shop_snaps = []
for ti in (6, 14, 20, 21, 30, 36, 42, 49, 57, 68, 69, 78, 80, 87, 93, 103):
    sp, _, _ = cap6(f"c25_ns_t{ti:03d}", t24[ti]["prompt_observation"], base_clean, "sell", "next")
    neg_shop_snaps.append((f"ns_t{ti}", sp))

print("\n=== PART 2: Solve ONE unified edit20_unified_sell_guard.pt ===", flush=True)
pos20 = []
# Positive sells:
for lbl, sp, mg, foil in [("p_t29", sp29, m29, "next"), ("p_t56", sp56, m56, "next"),
                          ("p_t77", sp77, m77, "open"), ("p_t79", sp79, m79, "open")]:
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=32)
    prot = [x for x in ("buy", "open", "next", "play", "discard", "select", "skip", "pick", "<|im_end|>") if x != foil]
    v, u = uh.v_orth_pair(th.rms_final, "sell", foil, prot)
    pos20.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(4.5, -mg + 4.0), weight=1.5 if lbl in ("p_t29", "p_t77") else 1.2, label=lbl))

# Explicit negative sells (+next, -sell) on all guarded/reroll/empty shops!
for lbl, sp, mg in guard_snaps:
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=20)
    v, u = uh.v_orth_pair(th.rms_final, "next", "sell", ["buy", "open", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
    # Push next over sell by at least +4.5 if margin(sell-next) > -2.5
    sh = max(3.5, mg + 4.5)
    pos20.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=sh, weight=1.0, label=lbl))

neg20 = []
for lbl, sp in neg_shop_snaps:
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=16)
    neg20.append(NegConstraint(snap=th, weight=12.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=lbl))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=20)
    neg20.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "sell", "next"), label=Path(p).stem))

d20, m20 = solve_joint_moe_wsp(
    pos_constraints=pos20, neg_constraints=neg20, components=l39_mlp_only_plan([p.snap for p in pos20]),
    lam_pos=32.0, lam_neg=1400.0, lam_nondec=24.0, lam_ridge=1.2, max_layer_frac=0.45,
    description="Edit20 Unified L39-MLP-only sell guard: +sell ONLY on T029/T056/T077/T079, strong +next/-sell on all reroll/empty/Monster shops!",
)
ck20 = str(CKPT_DIR / "edit20_unified_sell_guard.pt")
torch.save({"deltas": d20, "meta": m20}, ck20)
print(f"SAVED {ck20} | frob={m20['total_frob']} | max_neg={m20['max_abs_neg_bleed']} | n_comp={len(d20)}")
print("  POS:", m20["pos_report"])

elist25 = base_clean + [ck20]

print("\n=== LIVE VERIFY T029 / T056 / T077 / T079 / T104 / T110 ===", flush=True)
cap6("c25_v_t29",  t24[29]["prompt_observation"],  elist25, "sell", "next")
cap6("c25_v_t56",  t24[56]["prompt_observation"],  elist25, "sell", "next")
cap6("c25_v_t77",  t24[77]["prompt_observation"],  elist25, "sell", "open")
cap6("c25_v_t79",  t24[79]["prompt_observation"],  elist25, "sell", "open")
cap6("c25_v_t104", obs104,                         elist25, "sell", "next")
cap6("c25_v_t110", obs110,                         elist25, "sell", "next")

# 3. RUN FORKED FROM T103 STRAIGHT THROUGH ANTE 5 BOSS -> ANTE 6 -> ANTE 7 -> ANTE 8!
print("\n==================== RUNNING ep25_ante6_7_8_fork103 (FORK T103 -> ANTE 8!) ====================", flush=True)
r25 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep25_ante6_7_8_fork103",
    "edit_pts": elist25, "enable_thinking": False,
    "resume_from_jsonl": str(EP23_PATH), "resume_turn": 103,
    "max_new_tokens": 96, "max_turns": 1200, "stop_on_ante8_win": True,
}, 720)["result"]
print("EP25", json.dumps(r25, indent=2), flush=True)
summarize_ep(r25["jsonl_path"])
dump_details(r25["jsonl_path"], min_ante=max(6, int(r25["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist25, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
