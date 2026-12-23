"""Cycle 22: At T077 (A4 R11 shop $9), sell [3] Lusty Joker (+$2 -> $11) and buy [1] Supernova ($5, +25->+60+ scaling Mult!),
keeping Jolly + Egg (+$3/rd) + Swashbuckler (+32->+75M) + Burglar (7 hands/blind!) + Supernova!
Fork from ep21 at T077 for instant Ante 5-8 push, then verify COLD from Turn 0 if it sets a new record!"""

import json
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
        if (r["phase"] in ("shop", "pack_opening", "blind_select") and int(r.get("ante", 1)) >= 4) or not r.get("legal") or int(r.get("ante", 1)) >= min_ante:
            pr = r["parse_result"]
            sd = r.get("score_delta") or {}
            sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
            print(f"  [T{i:03d} A{r['ante']} R{r['round']} {r['phase']} ${r['dollars']}] ok={r.get('legal')} {pr['tool_name']} {pr['arguments']}{sc} err={pr.get('error_type')}")
            for ln in r["prompt_observation"].splitlines():
                if ln.startswith(("BLINDS:", " *", "SHOP ", "PACK ", "JOKERS", "CONSUMABLES", "HAND (", "  [", "HUD:", "LEGAL", "ERROR")):
                    print("    ", ln)


t21 = [r for r in (json.loads(l) for l in open(EP21_PATH, encoding="utf-8") if l.strip()) if r.get("type") == "turn"]

# 1. Build edit19a_t77_sell.pt: push sell over open/next at T077 (A4 R11 shop $9, 5/5 Jokers, Supernova $5 in shop!)
print("=== PART 1: Build edit19a_t77_sell.pt ===", flush=True)
sp77, m77, tok77 = cap6("c22_t77_sell", t21[77]["prompt_observation"], base21, "sell", "open")
neg_shop_turns = [6, 14, 20, 21, 30, 36, 42, 49, 57, 63, 68, 69, 71, 79]
neg19a = []
for ti in neg_shop_turns:
    sp, _, _ = cap6(f"c22_n19a_t{ti:02d}", t21[ti]["prompt_observation"], base21, "sell", "open")
    th = load_thin_snap(sp, name=f"t{ti}", keep_nondec=True, nondec_cap=20)
    neg19a.append(NegConstraint(snap=th, weight=14.0 if ti in (63, 68, 69, 79) else 8.0, u_eval=uh.u_pair(th.rms_final, "sell", "open"), label=f"t{ti}"))
for p in eng_negs:
    th = load_thin_snap(p, keep_nondec=True, nondec_cap=20)
    neg19a.append(NegConstraint(snap=th, weight=3.0, u_eval=uh.u_pair(th.rms_final, "sell", "open"), label=Path(p).stem))

th77 = load_thin_snap(sp77, name="t77_sell_for_sup", keep_nondec=True, nondec_cap=48)
v19a, u19a = uh.v_orth_pair(th77.rms_final, "sell", "open", ["buy", "next", "play", "discard", "select", "skip", "pick", "<|im_end|>"])
pos19a = [PosConstraint(snap=th77, v_per_logit=v19a, u_eval=u19a, desired_shift=max(5.5, -m77 + 4.5), weight=1.0, label="t77_sell_for_supernova")]
d19a, m19a = solve_joint_moe_wsp(
    pos_constraints=pos19a, neg_constraints=neg19a, components=l39_mlp_only_plan([th77]),
    lam_pos=28.0, lam_neg=1200.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
    description="Edit19a L39-MLP-only sell at T077 ($9, 5/5 Jokers) to replace Lusty with Supernova (+25->+60M)!",
)
ck19a = str(CKPT_DIR / "edit19a_t77_sell.pt")
torch.save({"deltas": d19a, "meta": m19a}, ck19a)
print(f"SAVED {ck19a} | frob={m19a['total_frob']} | max_neg={m19a['max_abs_neg_bleed']} | pos={m19a['pos_report']}")

# 2. Trace what index T077 sells now, and flip it to '3' (Lusty Joker!) if it's not '3'!
print("\n=== PART 2: Build edit19b_t77_sell_idx3.pt (sell [3] Lusty, NEVER [1] Egg or [4] Burglar!) ===", flush=True)
r77_tr = call({
    "cmd": "microscope", "run_id": "c22_t77_idx_tr", "edit_pts": base21 + [ck19a],
    "system_prompt": sys_p, "user_prompt": t21[77]["prompt_observation"], "enable_thinking": False,
    "probe_step": 6, "target_tok": "sell", "foil_tok": "open", "max_new_tokens": 36,
}, 120)["result"]
sn77 = torch.load(r77_tr["snap_path"], map_location="cpu", weights_only=False)
gids77 = sn77["gen_ids"]
toks77 = [uh.tok.decode([x]) for x in gids77]
del sn77
print("  T077 GEN TOKS:", toks77)

# Locate the emitted digit after min_step=7
digit_hits = [(i, toks77[i]) for i in range(7, len(toks77)) if toks77[i] in ("0", "1", "2", "3", "4")]
ck19b = None
if digit_hits and digit_hits[0][1] != "3":
    d_step, d_bad = digit_hits[0]
    r77_d = call({
        "cmd": "microscope", "run_id": "c22_t77_idx_ex", "edit_pts": base21 + [ck19a],
        "system_prompt": sys_p, "user_prompt": t21[77]["prompt_observation"], "enable_thinking": False,
        "probe_step": d_step, "target_tok": "3", "foil_tok": d_bad, "max_new_tokens": 36,
    }, 120)["result"]
    print(f"  T077 idx step={d_step} emitted={d_bad!r} m(3-{d_bad})={r77_d['margin']:+.3f}")
    th77d = load_thin_snap(r77_d["snap_path"], name="t77_sell_lusty3", keep_nondec=True, nondec_cap=48)
    prot_d = [x for x in ("0", "1", "2", "4", "5", "6", "7", ",", "]", "}", "<|im_end|>") if x != d_bad]
    v19b, u19b = uh.v_orth_pair(th77d.rms_final, "3", d_bad, prot_d)
    pos19b = [PosConstraint(snap=th77d, v_per_logit=v19b, u_eval=u19b, desired_shift=max(5.0, -r77_d["margin"] + 4.5), weight=1.0, label="t77_sell_idx3")]
    # Protect T029 sell_idx1, T056 sell_idx4, hand0/c18_nh, shop0, eng!
    c18_hands = sorted(str(p) for p in SNAP_DIR.glob("c18_nh*.pt"))
    neg19b_paths = [str(SNAP_DIR / "c14_t29_idx1.pt")] + c18_hands[:10] + nb["hand0"][:8] + nb["shop0"] + eng_negs
    neg19b = []
    for p in neg19b_paths:
        if Path(p).exists():
            th = load_thin_snap(p, keep_nondec=True, nondec_cap=16)
            neg19b.append(NegConstraint(snap=th, weight=10.0 if "nb_" in Path(p).name or "c18_" in Path(p).name or "t29" in Path(p).name else 3.0, u_eval=uh.u_pair(th.rms_final, "3", d_bad), label=Path(p).stem))
    d19b, m19b = solve_joint_moe_wsp(
        pos_constraints=pos19b, neg_constraints=neg19b, components=l39_mlp_only_plan([th77d]),
        lam_pos=28.0, lam_neg=1200.0, lam_nondec=24.0, lam_ridge=1.5, max_layer_frac=0.45,
        description=f"Edit19b L39-MLP-only sell index 3 (Lusty) instead of {d_bad} at T077",
    )
    ck19b = str(CKPT_DIR / "edit19b_t77_sell_idx3.pt")
    torch.save({"deltas": d19b, "meta": m19b}, ck19b)
    print(f"SAVED {ck19b} | frob={m19b['total_frob']} | max_neg={m19b['max_abs_neg_bleed']} | pos={m19b['pos_report']}")

elist22 = base21 + [ck19a] + ([ck19b] if ck19b else [])

# 3. Fast Ante-4 Forked Push from T077 straight into Ante 5, 6, 7, 8!
print("\n==================== RUNNING ep22_supernova_fork77 (FORK T077 -> ANTE 5-8!) ====================", flush=True)
r22 = call({
    "cmd": "episode", "seed": "BENCHMRK", "run_id": "ep22_supernova_fork77",
    "edit_pts": elist22, "enable_thinking": False,
    "resume_from_jsonl": str(EP21_PATH), "resume_turn": 77,
    "max_new_tokens": 96, "max_turns": 1000, "stop_on_ante8_win": True,
}, 720)["result"]
print("EP22", json.dumps(r22, indent=2), flush=True)
summarize_ep(r22["jsonl_path"])
dump_details(r22["jsonl_path"], min_ante=max(5, int(r22["final_ante"])))

print("\n=== ENGLISH CONTROL CHECK ===", flush=True)
eng = call({"cmd": "english_control", "edit_pts": elist22, "max_new_tokens": 48}, 180)["result"]
print("ENG_LEAK:", eng["leak"], "outputs:", [o["output"][:90] for o in eng["outputs"]])
