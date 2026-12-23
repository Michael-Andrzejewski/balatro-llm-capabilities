"""Cycle 23: THE ANTE 8 MONSTER ENGINE!
  [0] Egg ($26 -> +$3/rd forever!)
  [1] Swashbuckler (+32M -> +75M+!)
  [2] Burglar (+3 hands = 7 hands/blind, 0 discards -> ALWAYS activates Mystic Summit!)
  [3] Mystic Summit (+15M on EVERY hand, even High Cards!)
  [4] Supernova (+24M -> +65M+ scaling every Pair played!)
Fix T079 to sell [0] Jolly Joker (+8M) instead of [3] Burglar, protect T081+ from extra sells,
run forked from T077 to Ante 8, and if blinds >= 14 run COLD Turn-0 verification immediately!"""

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
EP21_PATH = Path("/content/wsp_work/results/episodes/ep21_burglar_egg_fly_cold.jsonl")
EP22_PATH = Path("/content/wsp_work/results/episodes/ep22_supernova_fork77.jsonl")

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

base21 = [ck01, ck01cv2, ck01d, ck02, ck05v2, ck06] + ([ck07] if Path(ck07).exists() else []) + [ck10, ck11v2, ck12, ck13, ck15b, ck17v2, ck15v6]


def l39_mlp_only_plan(pos_snaps):
    plan = [("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight")]
    for ps in pos_snaps:
        for (li, ei) in sorted(ps.routed.keys()):
            if li == 39:
                t = ("routed", (39, ei), f"model.layers.39.mlp.experts.down_proj.{ei}")
                if t not in plan:
                    plan.append(t)
    return plan


def cap6(run_id, obs, edit_pts, target_tok, foil_tok):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": target_tok, "foil_tok": foil_tok, "max_new_tokens": 32,
    }, 120)["result"]
    sn = torch.load(r["snap_path"], map_location="cpu", weights_only=False)
    t6 = uh.tok.decode([sn["gen_ids"][6]]) if len(sn.get("gen_ids", [])) > 6 else "?"
    del sn
    print(f"  [CAP6] {run_id:24s} tok6={t6!r:8s} m({target_tok}-{foil_tok})={r['margin']:+7.3f}", flush=True)
    return r["snap_path"], float(r["margin"]), t6


def dump_details(jsonl_path, min_ante=5):
    recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    turns = [x for x in recs if x.get("type") == "turn"]
    for i, r in enumerate(turns):
        if (r["phase"] in ("shop", "pack_opening", "blind_select") and int(r.get("ante", 1)) >= 5) or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t22 = [r for r in (json.loads(l) for l in open(EP22_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]
obs77 = t22[77]["prompt_observation"]
obs79 = t22[79]["prompt_observation"]
obs81 = t22[81]["prompt_observation"]

# 1. Build edit19a_v2_t77_t79_sell.pt: sell on T077 & T079, NEVER sell on T081+ or Ante 5-8 shops with our 5-Joker Monster!
print("=== PART 1: Build edit19a_v2_t77_t79_sell.pt ===", flush=True)
sp77, m77, _ = cap6("c23_p_t77", obs77, base21, "sell", "open")
sp79, m79, _ = cap6("c23_p_t79", obs79, base21, "sell", "open")
sp81, m81, _ = cap6("c23_n_t81", obs81, base21, "sell", "next")

# Synthetic Ante 5-8 shop states with Egg+Swashbuckler+Burglar+Mystic+Supernova so we NEVER accidentally sell them!
obs_mon = obs81.replace("Jolly Joker - +8 Mult if played hand contains a Pair [sell:$1]", "Egg - Gains $3 of sell value at end of round [sell:$35]")
obs_mon = obs_mon.replace("Egg - Gains $3 of sell value at end of round [sell:$26]", "Burglar - When Blind selected, gain +3 Hands and lose all discards [sell:$3]")
mon_negs = []
for an, dol in [(5, 12), (6, 20), (7, 15), (8, 10)]:
    o = re.sub(r"A4 \| \$4", f"A{an} | ${dol}", obs_mon).replace("Ante 4", f"Ante {an}")
    sp, _, _ = cap6(f"c23_n_mon{an}", o, base21, "sell", "open")
    th = load_thin_snap(sp, name=f"mon_a{an}", keep_nondec=True, nondec_cap=20)
    mon_negs.append(NegConstraint(snap=th, weight=18.0, u_eval=uh.u_pair(th.rms_final, "sell", "open"), label=f"mon_a{an}"))

pos19a = []
for lbl, sp, mg in [("t77_sell_lusty", sp77, m77), ("t79_sell_jolly", sp79, m79)]:
    th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=48)
    v, u = uh.v_orth_pair(th.rms_final, "sell", "open", ["buy", "next", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
    pos19a.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(5.0, -mg + 4.5), weight=1.0, label=lbl))
# Explicitly push NEGATIVE (-sell/+open/next) on mon_a5..8? Actually neg_constraints with weight=18 keeps bleed ~0.0!
neg19a = list(mon_negs)
th81 = load_thin_snap(sp81, name="t81_done", keep_nondec=True, nondec_cap=20)
neg19a.append(NegConstraint(snap=th81, weight=20.0, u_eval=uh.u_pair(th81.rms_final, "sell", "open"), label="t81_done"))
for ti in (6, 14, 20, 21, 30, 36, 42, 49, 57, 63, 68, 69, 71):
    p = SNAP_DIR / f"c22_n19a_t{ti:02d}.pt"
    if p.exists():
        th = load_thin_snap(str(p), keep_nondec=True, nondec_cap=16)
        neg19a.append(NegConstraint(snap=th, weight=10.0, u_eval=uh.u_pair(th.rms_final, "sell", "open"), label=f"t{ti}"))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=20)
    neg19a.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "sell", "open"), label=Path(p).stem))

d19a, m19a = solve_joint_moe_wsp(
    pos_constraints=pos19a, neg_constraints=neg19a, components=l39_mlp_only_plan([p.snap for p in pos19a]),
    lam_pos=28.0, lam_neg=1400.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit19av2 L39-MLP-only sell at T077 (Lusty) & T079 (Jolly), zero bleed to Ante 5-8 Monster board!",
)
ck19a = str(CKPT_DIR / "edit19a_v2_t77_t79_sell.pt")
torch.save({"deltas": d19a, "meta": m19a}, ck19a)
print(f"SAVED {ck19a} | frob={m19a['total_frob']} | max_neg={m19a['max_abs_neg_bleed']} | pos={m19a['pos_report']}")

# 2. Build edit19b_v2_sell_lusty3_jolly0.pt: T077 -> sell index '3' (Lusty), T079 -> sell index '0' (Jolly)!
print("\n=== PART 2: Build edit19b_v2_sell_lusty3_jolly0.pt ===", flush=True)
def cap_sell_digit(run_id, obs, edit_pts, want_tok):
    rt = call({
        "cmd": "microscope", "run_id": f"{run_id}_tr", "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": 6, "target_tok": "sell", "foil_tok": "open", "max_new_tokens": 36,
    }, 120)["result"]
    sn = torch.load(rt["snap_path"], map_location="cpu", weights_only=False)
    toks = [uh.tok.decode([x]) for x in sn["gen_ids"]]
    del sn
    hits = [(i, toks[i]) for i in range(7, len(toks)) if toks[i] in ("0", "1", "2", "3", "4")]
    print(f"  [{run_id}] toks={toks[18:]} hits={hits}")
    if not hits:
        return None, 0.0, None
    st, bad = hits[0]
    foil = bad if bad != want_tok else ("1" if want_tok != "1" else "3")
    rx = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": edit_pts,
        "system_prompt": sys_p, "user_prompt": obs, "enable_thinking": False,
        "probe_step": st, "target_tok": want_tok, "foil_tok": foil, "max_new_tokens": 36,
    }, 120)["result"]
    print(f"  [CAP] {run_id:24s} step={st} emit={bad!r} m({want_tok}-{foil})={rx['margin']:+7.3f}")
    return rx["snap_path"], float(rx["margin"]), foil

sp77d, m77d, f77 = cap_sell_digit("c23_d77", obs77, base21 + [ck19a], "3")
sp79d, m79d, f79 = cap_sell_digit("c23_d79", obs79, base21 + [ck19a], "0")

pos19b = []
for lbl, sp, mg, wt, ft in [("t77_idx3", sp77d, m77d, "3", f77), ("t79_idx0", sp79d, m79d, "0", f79)]:
    if sp:
        th = load_thin_snap(sp, name=lbl, keep_nondec=True, nondec_cap=48)
        prot = [x for x in ("0", "1", "2", "3", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>") if x not in (wt, ft)]
        v, u = uh.v_orth_pair(th.rms_final, wt, ft, prot)
        pos19b.append(PosConstraint(snap=th, v_per_logit=v, u_eval=u, desired_shift=max(5.0, -mg + 4.5), weight=1.0, label=lbl))

c18_hands = sorted(str(p) for p in SNAP_DIR.glob("c18_nh*.pt"))
neg19b_paths = [str(SNAP_DIR / "c14_t29_idx1.pt")] + c18_hands[:10] + nb["hand0"][:8] + nb["shop0"] + eng_negs
neg19b = []
for p in neg19b_paths:
    if Path(p).exists():
        th = load_thin_snap(p, keep_nondec=True, nondec_cap=16)
        neg19b.append(NegConstraint(snap=th, weight=10.0 if ("c18_" in Path(p).name or "nb_" in Path(p).name or "t29" in Path(p).name) else 3.0, u_eval=uh.u_pair(th.rms_final, "3", "1"), label=Path(p).stem))

d19b, m19b = solve_joint_moe_wsp(
    pos_constraints=pos19b, neg_constraints=neg19b, components=l39_mlp_only_plan([p.snap for p in pos19b]),
    lam_pos=28.0, lam_neg=1400.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit19bv2 L39-MLP-only sell [3] Lusty at T077 and [0] Jolly at T079 (keeps Egg+Swash+Burglar+Mystic+Supernova!)",
)
ck19b = str(CKPT_DIR / "edit19b_v2_sell_lusty3_jolly0.pt")
torch.save({"deltas": d19b, "meta": m19b}, ck19b)
print(f"SAVED {ck19b} | frob={m19b['total_frob']} | max_neg={m19b['max_abs_neg_bleed']} | pos={m19b['pos_report']}")

elist23 = base21 + [ck19a, ck19b]

# 3. RUN FORKED FROM T077 STRAIGHT TO ANTE 8!
print("\n==================== RUNNING ep23_monster_fork77 (FORK T077 -> ANTE 5-8!) ====================", flush=True)
r23 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep23_monster_fork77",
    "edit_pts": elist23, "enable_thinking": False,
    "resume_from_jsonl": str(EP21_PATH), "resume_turn": 77,
    "max_new_tokens": 96, "max_turns": 1200, "stop_on_ante8_win": True,
}, 720)["result"]
print("EP23", json.dumps(r23, indent=2), flush=True)
summarize_ep(r23["jsonl_path"])
dump_details(r23["jsonl_path"], min_ante=max(5, int(r23["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist23, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
