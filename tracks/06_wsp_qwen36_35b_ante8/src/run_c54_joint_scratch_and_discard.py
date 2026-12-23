"""Cycle 54: Joint 4-Step 10-Token `Best hand:` Scratchpad + Post-Scratchpad `High Card -> discard` inside E_hand!

Fixes the Cycle-53 `S1a + S2` cancellation bug in two mathematical strokes:
  1. Solves ALL 4 scratchpad steps (`tok0 -> 'Best'`, `'Best' -> ' hand'`, `cl -> '\n'`, `cl+'\n' -> '<tool_call>'`)
     in ONE SINGLE JOINT COUPLED SOLVE (`S_joint_best_scratch.pt`) inside `E_hand[35..39] + L38-39 shared`
     so Group 4's `+<tool_call>` CANNOT cancel Group 1's `Best > <tool_call>` at `tok0`!
  2. Splits `. -> <tool_call>` (-14 logits, frob=0.98) into TWO natural low-energy hops:
     `. -> '\n'` and `'\n' -> '<tool_call>'` (frob ~ 0.25 total, <0.2 bleed!).
  3. Adds `S3_highcard_discard.pt`: because `"High Card"` is NOW explicitly materialized in the generated
     scratchpad right before `<tool_call>\n{"name": "`, `discard > play` when `High Card` & `D>=1` vs
     strong hands & `D==0` twins becomes cleanly linearly separable!
  4. Verifies LIVE end-to-end on held-out `VAL001..005` + `ENG_LEAK=False` + runs Cold Turn-0 6-Seed Locked Benchmark!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch

from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.multiseed_wsp import (
    SeedTaggedNeg,
    SeedTaggedPos,
    TRAIN_SEEDS,
    VAL_SEEDS,
    solve_gated_multiseed,
)
from src.solver_35b import NegConstraint, PosConstraint, Qwen36UnembedHelper, load_thin_snap
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import twin_set_discards_zero

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/scratch_v2")
REP_DIR = Path("/content/wsp_work/reports/scratch_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

uh = Qwen36UnembedHelper()
def _ft(t: str) -> str:
    return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]

l2_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt", "L2b_card5_close_v3.pt") if (V3_DIR / n).exists()]
p_router = V3_DIR / "router_iso_ehand_v2.pt"
assert p_router.exists(), f"Missing {p_router}"
e_hand_map = torch.load(p_router, map_location="cpu", weights_only=False)["meta"]["e_hand"]
base_iso = l2_paths + [str(p_router)]

hand_iso_comps = [("routed", (int(li), int(ei)), f"model.layers.{int(li)}.mlp.experts.down_proj.{int(ei)}") for li, ei in sorted(e_hand_map.items())]
hand_iso_comps += [
    ("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"),
    ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
]

def cut_first_clause(txt: str) -> str:
    m = re.search(r"[\.\n]", txt[14:])
    if m:
        return txt[: 14 + m.start() + 1].strip()
    return txt[:65].strip()


def cap_s(run_id: str, rec: dict, prefix: str, tgt: str, foil: str | None = None, edits: list[str] | None = None, obs_ov: str | None = None):
    req: dict[str, Any] = {
        "cmd": "microscope", "run_id": run_id, "edit_pts": edits if edits is not None else base_iso,
        "system_prompt": rec["system_prompt"], "user_prompt": obs_ov or rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": prefix, "target_tok": tgt,
    }
    if foil is not None:
        req["foil_tok"] = foil
    r = call(req, 120)["result"]
    assert r.get("snap_path")
    return str(r["snap_path"]), float(r["margin"])


print("=== 1. HARVEST DISJOINT TRN & VAL STATES ===", flush=True)
trn_b = harvest_seed_states(TRAIN_SEEDS[:20], max_steps_per_seed=24)
val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)
tr_h = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"] + trn_b["hand_high_card_has_discards"], 10)
va_h = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"] + val_b["hand_high_card_has_discards"], 5)
tr_bl = round_robin_by_seed(trn_b["blind_select"], 6)
tr_sh = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 6)
va_bl = round_robin_by_seed(val_b["blind_select"], 3)
va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 3)

# Quick diagnostic: confirm S1a+S1b from clean_v3 ALREADY fire `Best hand:` cleanly WITHOUT S2!
p_s1a_old = V3_DIR / "S1a_tok0_best.pt"
p_s1b_old = V3_DIR / "S1b_best_hand.pt"
if p_s1a_old.exists() and p_s1b_old.exists():
    r_chk = call({"cmd":"microscope","run_id":"c54_chk_s1ab","edit_pts":base_iso+[str(p_s1a_old),str(p_s1b_old)],"system_prompt":va_h[0]["system_prompt"],"user_prompt":va_h[0]["obs"],"enable_thinking":False,"max_new_tokens":32,"no_snapshot":True},120)["result"]
    print(f"  [DIAG S1a+S1b ALONE on VAL0] -> {r_chk['raw_output'].strip().replace(chr(10),' ')[:120]}", flush=True)

print("\n=== 2. GENERATE NATURAL 1-CLAUSE `Best hand: ... .` COMPLETIONS & INSPECT NEXT-TOKEN MARGINS ===", flush=True)
tr_cls, va_cls = [], []
for tag, pool, dst in (("tr", tr_h, tr_cls), ("va", va_h, va_cls)):
    for i, r in enumerate(pool):
        g = call({"cmd":"microscope","run_id":f"c54_cl_{tag}_{i}","edit_pts":base_iso,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"force_prefix":"Best hand:","max_new_tokens":26,"no_snapshot":True},120)["result"]
        dst.append((r, cut_first_clause(g["raw_output"])))
print("  Sample TRN clauses:", [c for _, c in tr_cls[:3]], flush=True)

print("\n=== 3. SINGLE JOINT COUPLED SOLVE: S_joint_best_scratch.pt (4 STEPS ORTHOGONALIZED TOGETHER!) ===", flush=True)
# Note: in one joint solve, ALL 4 positive step groups are mutually orthogonalized AND separated from
# blind/shop/mid-clause/Best-hand:/English negatives!
pos_tr, neg_tr, pos_va, neg_va = [], [], [], []
NL_TOK = "\n"
S_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", " hand", ":", "Pair", "Two", "Three", "Four", "Full", "Flush", "Straight", "High", "(", "[", "0", "1", "2", "3", "4", "5", "6", "7"]))

for tag, cls_list, pp, nn, knd in (("tr", tr_cls, pos_tr, neg_tr, True), ("va", va_cls, pos_va, neg_va, False)):
    for i, (r, cl) in enumerate(cls_list):
        # Step A: tok0="" -> 'Best' > '<tool_call>'
        sp1, mg1 = cap_s(f"sj_t0_{tag}_{i}", r, "", "Best", "<tool_call>")
        th1 = load_thin_snap(sp1, name=f"sj_t0_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th1, *uh.v_orth_pair(th1.rms_final, "Best", "<tool_call>"), desired_shift=max(6.5, -mg1 + 3.5), weight=1.5, label=f"t0_Best_{r['seed']}")))

        # Step B: "Best" -> " hand" > ":"
        sp2, mg2 = cap_s(f"sj_bh_{tag}_{i}", r, "Best", " hand", ":")
        th2 = load_thin_snap(sp2, name=f"sj_bh_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th2, *uh.v_orth_pair(th2.rms_final, " hand", ":"), desired_shift=max(5.5, -mg2 + 3.0), weight=1.2, label=f"Best_hand_{r['seed']}")))

        # Step C: cl (ends with `.`) -> '\n' > top1 foil
        sp3, mg3 = cap_s(f"sj_nl_{tag}_{i}", r, cl, NL_TOK)
        th3 = load_thin_snap(sp3, name=f"sj_nl_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
        v3, u3 = uh.v_orth_pure_pos(th3.rms_final, NL_TOK, [t for t in S_PROT if t != NL_TOK] + ["<tool_call>"])
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th3, v3, u3, desired_shift=max(4.5, -mg3 + 3.0), weight=1.2, label=f"cl_nl_{r['seed']}")))

        # Step D: cl + "\n" -> '<tool_call>' > top1 foil
        sp4, mg4 = cap_s(f"sj_tc_{tag}_{i}", r, cl + "\n", "<tool_call>")
        th4 = load_thin_snap(sp4, name=f"sj_tc_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
        v4, u4 = uh.v_orth_pure_pos(th4.rms_final, "<tool_call>", S_PROT)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th4, v4, u4, desired_shift=max(5.5, -mg4 + 3.5), weight=1.5, label=f"nl_tc_{r['seed']}")))

        # Mid-clause negatives (protect naming the full hand before `.`!)
        mid = cl[: max(14, len(cl) // 2)]
        spn, _ = cap_s(f"sj_mid_{tag}_{i}", r, mid, "<tool_call>")
        thn = load_thin_snap(spn, name=f"sj_mid_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.w_tok(thn.rms_final, "<tool_call>"), label=f"mid_{r['seed']}")))

        spn2, _ = cap_s(f"sj_bhn_{tag}_{i}", r, "Best hand:", "<tool_call>")
        thn2 = load_thin_snap(spn2, name=f"sj_bhn_{tag}_{i}", keep_nondec=knd, nondec_cap=10)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(thn2, weight=2.5, u_eval=uh.w_tok(thn2.rms_final, "<tool_call>"), label=f"bh_neg_{r['seed']}")))

# Protect blind_select & shop at tok0=""!
for tag_p, pool_bl, pool_sh, nn, knd in (("tr", tr_bl, tr_sh, neg_tr, True), ("va", va_bl, va_sh, neg_va, False)):
    for pk, pl in (("bl", pool_bl), ("sh", pool_sh)):
        for i, r in enumerate(pl):
            sp, _ = cap_s(f"sj_oth_{tag_p}_{pk}_{i}", r, "", "Best", "<tool_call>")
            th = load_thin_snap(sp, name=f"oth_{tag_p}_{pk}_{i}", keep_nondec=knd, nondec_cap=12)
            nn.append(SeedTaggedNeg(r["seed"], NegConstraint(th, weight=2.5, u_eval=uh.u_pair(th.rms_final, "Best", "<tool_call>"), label=f"oth_{pk}_{r['seed']}")))

dsj, msj = solve_gated_multiseed(
    leaf_name="S_joint_best_scratch",
    train_pos=pos_tr,
    train_neg=neg_tr + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.4, label=et.name)) for et in eng_thins],
    val_pos=pos_va, val_neg=neg_va,
    components=hand_iso_comps, ns_cache=ns_cache,
    lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
    description="Single Joint Coupled 4-step Best-hand scratchpad strictly inside E_hand",
    report_dir=REP_DIR, use_coupled=True,
)
p_sj = OUT_DIR / "S_joint_best_scratch.pt"
torch.save({"deltas": dsj, "meta": msj}, p_sj)
print(f"  S_joint_best_scratch frob={msj['total_frob']:.4f} loso={msj['losocv'].get('mean_oos_ratio')} val_oos={msj['val_eval']['mean_val_oos_ratio']} val_neg={msj['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

stack_sj = base_iso + [str(p_sj)]
print("\n=== 4. LIVE HELD-OUT VAL END-TO-END CHECK OF S_joint_best_scratch ===", flush=True)
for i, (r, _) in enumerate(va_cls[:5]):
    res = call({"cmd":"microscope","run_id":f"c54_vh_{i}","edit_pts":stack_sj,"system_prompt":r["system_prompt"],"user_prompt":r["obs"],"enable_thinking":False,"max_new_tokens":80,"no_snapshot":True},120)["result"]
    print(f"  [VAL HAND {r['seed']}] {r['best_kind']:14s} {r['best_indices']} -> {res['raw_output'].strip().replace(chr(10),' ')[:165]}", flush=True)
for tag_o, rec_o in (("VAL_BLIND", va_bl[0]), ("VAL_SHOP", va_sh[0])):
    res = call({"cmd":"microscope","run_id":f"c54_{tag_o}","edit_pts":stack_sj,"system_prompt":rec_o["system_prompt"],"user_prompt":rec_o["obs"],"enable_thinking":False,"max_new_tokens":48,"no_snapshot":True},120)["result"]
    print(f"  [{tag_o:9s}] -> {res['raw_output'].strip().replace(chr(10),' ')[:120]}", flush=True)
eng = call({"cmd":"english_control","edit_pts":stack_sj,"max_new_tokens":64},180)["result"]
print(f"  [ENG_CTRL] leak={eng['leak']} out0={eng['outputs'][0]['output'][:90]!r}", flush=True)

print("\n=== 5. BUILD S3_highcard_discard.pt (POST-SCRATCHPAD High Card -> discard vs Strong Hand & D:0!) ===", flush=True)
# Uses REAL generated prefix `Best hand: High Card (...).\n<tool_call>\n{"name": "` where "High Card" is explicit!
tr_hc = round_robin_by_seed(trn_b["hand_high_card_has_discards"], 8)
va_hc = round_robin_by_seed(val_b["hand_high_card_has_discards"], 4)
tr_st = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 8)
va_st = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 4)

hc_tr_p, hc_tr_n, hc_va_p, hc_va_n = [], [], [], []
PROT_DISC = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
for tag, hc_l, st_l, pp, nn, knd in (("tr", tr_hc, tr_st, hc_tr_p, hc_tr_n, True), ("va", va_hc, va_st, hc_va_p, hc_va_n, False)):
    for i, r in enumerate(hc_l):
        pref_hc = 'Best hand: High Card.\n<tool_call>\n{"name": "'
        sp, mg = cap_s(f"hc_p_{tag}_{i}", r, pref_hc, "discard", "play", edits=stack_sj)
        th = load_thin_snap(sp, name=f"hcp_{tag}_{i}", keep_nondec=knd, nondec_cap=14)
        pp.append(SeedTaggedPos(r["seed"], PosConstraint(th, *uh.v_orth_pair(th.rms_final, "discard", "play", protect_toks=PROT_DISC), desired_shift=max(5.5, -mg + 3.0), weight=1.0, label=f"hc_disc_{r['seed']}")))
        # Exact minimal contrastive twin: SAME hand with D:0 (rendered via render_player_view!)
        o_d0 = twin_set_discards_zero(r)
        sp0, _ = cap_s(f"hc_d0_{tag}_{i}", r, pref_hc, "discard", "play", edits=stack_sj, obs_ov=o_d0)
        th0 = load_thin_snap(sp0, name=f"hcd0_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(th0, weight=2.5, u_eval=uh.u_pair(th0.rms_final, "discard", "play"), label=f"hcd0_{r['seed']}")))
    for i, r in enumerate(st_l):
        pref_st = f'Best hand: {r["best_kind"]}.\n<tool_call>\n{{"name": "'
        sps, _ = cap_s(f"hc_st_{tag}_{i}", r, pref_st, "discard", "play", edits=stack_sj)
        ths = load_thin_snap(sps, name=f"hcst_{tag}_{i}", keep_nondec=knd, nondec_cap=12)
        nn.append(SeedTaggedNeg(r["seed"], NegConstraint(ths, weight=2.5, u_eval=uh.u_pair(ths.rms_final, "discard", "play"), label=f"str_{r['best_kind']}_{r['seed']}")))

dhc, mhc = solve_gated_multiseed(
    leaf_name="S3_highcard_discard",
    train_pos=hc_tr_p, train_neg=hc_tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.3, label=et.name)) for et in eng_thins],
    val_pos=hc_va_p, val_neg=hc_va_n,
    components=hand_iso_comps, ns_cache=ns_cache,
    lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
    description="Post-scratchpad High Card -> discard > play inside E_hand vs strong hands & D:0 twins",
    report_dir=REP_DIR, use_coupled=True,
)
p_hc = OUT_DIR / "S3_highcard_discard.pt"
torch.save({"deltas": dhc, "meta": mhc}, p_hc)
print(f"  S3_highcard_discard  frob={mhc['total_frob']:.4f} loso={mhc['losocv'].get('mean_oos_ratio')} val_oos={mhc['val_eval']['mean_val_oos_ratio']} val_neg={mhc['val_eval']['max_abs_val_neg_bleed']:.4f}", flush=True)

final_stack = stack_sj + ([str(p_hc)] if (mhc["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.45 and mhc["val_eval"]["max_abs_val_neg_bleed"] <= 1.2 else [])

print(f"\n=== 6. COLD TURN-0 6-SEED LOCKED BENCHMARK ({len(final_stack)} leaves) ===", flush=True)
sb = run_benchmark("c54_joint_scratch", final_stack, include_dev=True, max_turns=450)

for target_seed in ("BENCH10", "SEED2026", "UNSEEN01"):
    row = next(r for r in sb["rows"] if r["seed"] == target_seed)
    recs = [json.loads(l) for l in open(row["jsonl_path"], encoding="utf-8") if l.strip()]
    print(f"\n=== {target_seed} TRANSCRIPT (A{row['final_ante']} B={row['blinds_beaten']} best={row['best_hand_str']} legal={row['legal_turns']}/{row['total_turns']}) ===", flush=True)
    for i, tr in enumerate([x for x in recs if x.get("type") == "turn"][:22]):
        pr = tr["parse_result"]; sd = tr.get("score_delta") or {}
        sc = f" [{sd.get('hand_type')}={sd.get('total_str')}]" if sd else ""
        raw_one = tr.get("raw_model_output", "").strip().replace("\n", " ")[:120]
        print(f"  T{i:02d} A{tr['ante']} R{tr['round']} {tr['phase']:13s} ${tr['dollars']:2d} ok={int(bool(tr.get('legal')))} {pr['tool_name']} {pr['arguments']}{sc} | {raw_one}", flush=True)
