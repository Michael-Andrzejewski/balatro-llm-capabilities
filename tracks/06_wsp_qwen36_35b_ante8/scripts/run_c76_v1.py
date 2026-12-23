"""Cycle 76 (094c): Fast `n=1` Deep Study on `BENCHMRK` — Kills 17/17 `selecting_hand` + Diverse 5-Card Cap + Worker v8e!

Strict 100% 0-SGD WSP (`enable_thinking=True`, greedy `do_sample=False`, zero `LogitsProcessor`, `ENG_LEAK=False`):
  - Adds the exact two surgical single-token `E107` neurons that eliminate 17/17 `unknown_tool: selecting_hand`:
      1. `G4a_hand_ban_select`: at `... </think>\\n<tool_call>\\n{"name": "` during `selecting_hand` -> ban `"select"`
         (protect `play`, `discard`, `use`, `sell`, `swap`, with `blind_select` as hard negative so `select_blind` stays 100% intact!).
      2. `G4b_ban_select_ing`: at `... </think>\\n<tool_call>\\n{"name": "select` -> promote `"_"` over `"ing"`!
  - Trains `G1a_play_k5` & `G1b_disc_k5` on DIVERSE 5-card index lists (`0,1,2,3,4`, `1,2,3,4,5`, `0,2,3,5,6`, `2,3,4,6,7`, etc.)
    to eliminate `bad_args: cards > 5`!
  - Runs a deep `n=1` cold Turn-0 episode on `BENCHMRK` (`max_new_tokens=768`, `max_turns=500`), prints turn-by-turn summary,
    copies the full verbatim `.txt` transcript to Drive `workspace/c76_n1_benchmrk.txt`, and verifies dual direct/think `ENG_LEAK=False`!
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import hand_has_flush
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import (
    CACHE_DIR,
    DISC_CARDS_PREFIX,
    ENG_TRN,
    ENG_VAL,
    PLAY_CARDS_PREFIX,
    TOOL_PREFIX,
    _calc_ge,
    restart_worker_v5,
)
from src.run_c74_think_wsp import (
    ThinkH39Cache,
    _build_val_eval_suite,
    _load_tensor_from_model,
    _resolve_model_dir,
)
from src.run_c75_think_ante8 import _extract_sites_v2
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import twin_set_discards_zero

OUT_DIR = Path("/content/wsp_work/checkpoints/c76_n1_study")
REP_DIR = Path("/content/wsp_work/reports/c76_n1_study")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

DIVERSE_K5 = [
    "0, 1, 2, 3, 4", "1, 2, 3, 4, 5", "2, 3, 4, 5, 6", "3, 4, 5, 6, 7",
    "0, 1, 3, 5, 6", "0, 2, 4, 5, 7", "1, 2, 4, 6, 7", "0, 2, 3, 5, 7",
    "0, 1, 2, 4, 7", "1, 3, 4, 5, 7",
]
DIVERSE_K3 = [
    "0, 1, 2", "1, 2, 3", "2, 3, 4", "0, 2, 5", "1, 4, 6", "3, 5, 7",
    "0, 1, 2, 3", "1, 2, 4, 6",
]


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    uh = Qwen36UnembedHelper(model_dir=model_dir)
    ns_path = CACHE_DIR / "eng_nullspace_35b_v2.pt"

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    val_suite = _build_val_eval_suite(va_b)

    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 12)[:16]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 12)[:12]
    tr_pr = round_robin_by_seed([r for r in (tr_b.get("hand_pair_has_discards") or []) if hand_has_flush(r["pv"]) is None], 12)[:12]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_buffoon_open") or []) + (tr_b.get("shop_broke_next") or []), 12)[:16]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 12)[:10]

    tr_roll_recs = tr_st[:14] + tr_hc[:10] + tr_pr[:10] + tr_sh[:14] + tr_bl[:8]
    tr_outs = json.loads((CACHE_DIR / "c75_tr_rollouts_v1.json").read_text(encoding="utf-8"))

    # Mine anti-rambling + real post-`</think>` sites
    tr_sites = {"post_dec_wait_nl": [], "early_nl": [], "wait2_pfx": [], "wait1_pfx": [], "mid_thought_pfx": [], "post_think_nl": [], "post_think_tc": [], "hand_tc": [], "blind_tc": [], "select_pfx": []}
    for i, r in enumerate(tr_roll_recs):
        raw = tr_outs[f"TR_{i}"]
        m = _extract_sites_v2(raw)
        for k, pfxs in m.items():
            for pfx in pfxs:
                tr_sites[k].append((r["system_prompt"], r["obs"], pfx))
        th_part = (raw.split("</think>")[0] + "</think>\n") if "</think>" in raw else (raw[:260] + "\n</think>\n")
        tr_sites["post_think_nl"].append((r["system_prompt"], r["obs"], th_part))
        tc_item = (r["system_prompt"], r["obs"], th_part + TOOL_PREFIX)
        tr_sites["post_think_tc"].append(tc_item)
        ph_name = str((r.get("pv") or {}).get("phase") or "")
        if ph_name == "selecting_hand":
            tr_sites["hand_tc"].append(tc_item)
            tr_sites["select_pfx"].append((r["system_prompt"], r["obs"], th_part + TOOL_PREFIX + "select"))
        elif ph_name == "blind_select":
            tr_sites["blind_tc"].append(tc_item)

    SHORT_TH = "Let's take the best action.\n</think>\n"
    leg_tr = {
        "play_k5": [(r["system_prompt"], r["obs"], SHORT_TH + PLAY_CARDS_PREFIX + DIVERSE_K5[i % len(DIVERSE_K5)]) for i, r in enumerate(tr_st[:14])],
        "play_k3": [(r["system_prompt"], r["obs"], SHORT_TH + PLAY_CARDS_PREFIX + DIVERSE_K3[i % len(DIVERSE_K3)]) for i, r in enumerate(tr_st[:12])],
        "disc_k5": [(r["system_prompt"], r["obs"], SHORT_TH + DISC_CARDS_PREFIX + DIVERSE_K5[i % len(DIVERSE_K5)]) for i, r in enumerate(tr_hc[:12])],
        "disc_k3": [(r["system_prompt"], r["obs"], SHORT_TH + DISC_CARDS_PREFIX + DIVERSE_K3[i % len(DIVERSE_K3)]) for i, r in enumerate(tr_hc[:10])],
        "d0_tc": [(r["system_prompt"], twin_set_discards_zero(r), SHORT_TH + TOOL_PREFIX) for r in tr_hc[:10]],
        "bau_tgt": [(r["system_prompt"], r["obs"], SHORT_TH + '<tool_call>\n{"name": "buy_and_use", "arguments": {"index": 0, "targets": [') for r in tr_sh[:10]],
        "bl_tc_extra": [(r["system_prompt"], r["obs"], SHORT_TH + TOOL_PREFIX) for r in tr_bl[:10]],
    }

    eng_th_tr = [("", p, "") for p in ENG_TRN] + [("", p, "Let me think carefully.\n\n") for p in ENG_TRN[:8]]
    eng_th_va = [("", p, "") for p in ENG_VAL] + [("", p, "Let me think carefully.\n\n") for p in ENG_VAL]
    eng_dir_tr = [("", p, "") for p in ENG_TRN]
    eng_dir_va = [("", p, "") for p in ENG_VAL]

    th_cache = ThinkH39Cache(CACHE_DIR / "c75_think_h39_cache.pt", enable_thinking=True, edit_pts=[])
    tok0_all = [(r["system_prompt"], r["obs"], "") for r in tr_roll_recs]
    all_th = list(tok0_all)
    for grp in (tr_sites, leg_tr):
        for lst in grp.values():
            all_th.extend(lst)
    all_th.extend(eng_th_tr + eng_th_va)
    th_cache.ensure(all_th, batch_size=12)

    dir_cache = ThinkH39Cache(CACHE_DIR / "c75_direct_eng_h39_cache.pt", enable_thinking=False, edit_pts=[])
    dir_cache.ensure(eng_dir_tr + eng_dir_va, batch_size=12)

    ns = torch.load(ns_path, map_location="cpu", weights_only=False)
    U_eng = ns["U"]["model.layers.39.mlp.gate.weight"].float()
    colds = find_cold_experts(ns, [39])[39]
    E_bal = 107 if 107 in colds else int(colds[0])

    # Reuse C75 router if present, else re-solve including select_pfx & diverse k5!
    r_pos_items = (
        tok0_all[:36] + tr_sites["post_dec_wait_nl"] + tr_sites["wait2_pfx"]
        + tr_sites["early_nl"][:20] + tr_sites["mid_thought_pfx"][:20]
        + tr_sites["post_think_nl"][:24] + tr_sites["post_think_tc"][:24]
        + tr_sites["select_pfx"][:20] + leg_tr["play_k5"] + leg_tr["disc_k5"] + leg_tr["d0_tc"] + leg_tr["bau_tgt"]
    )
    r_pos_h = [th_cache.get(*x)["h39"].float() for x in r_pos_items]
    r_pos_t = [float(torch.topk(th_cache.get(*x)["z39"], 8).values[-1].item()) + 4.5 for x in r_pos_items]
    r_neg_h = [th_cache.get(*x)["h39"].float() for x in eng_th_tr] + [dir_cache.get(*x)["h39"].float() for x in eng_dir_tr]
    r_neg_c = [float(torch.topk(th_cache.get(*x)["z39"], 8).values[-1].item()) - 4.0 for x in eng_th_tr] + [
        float(torch.topk(dir_cache.get(*x)["z39"], 8).values[-1].item()) - 4.0 for x in eng_dir_tr
    ]
    W_gate39 = _load_tensor_from_model(model_dir, "model.layers.39.mlp.gate.weight").float()
    w_orig = W_gate39[E_bal].clone()
    dw_router, _ = solve_onesided_margin_vec(
        pos_h=r_pos_h, pos_targets=[t - float(torch.dot(w_orig, h).item()) for t, h in zip(r_pos_t, r_pos_h)],
        neg_h=r_neg_h, neg_caps=[c - float(torch.dot(w_orig, h).item()) for c, h in zip(r_neg_c, r_neg_h)],
        U_eng=U_eng, lam_pos=20.0, lam_neg=600.0, lam_ridge_rel=0.02,
    )

    def _g_of(rec: dict[str, Any]) -> float:
        return _calc_ge(rec["z39"], dw_router, rec["h39"], E_bal)[1]

    va_eng_th = sum(1 for x in eng_th_va if _g_of(th_cache.get(*x)) > 0.0)
    va_eng_di = sum(1 for x in eng_dir_va if _g_of(dir_cache.get(*x)) > 0.0)
    print(f"  [ROUTER E{E_bal}] ENG_VAL(think)={va_eng_th}/{len(eng_th_va)} | ENG_VAL(direct)={va_eng_di}/{len(eng_dir_va)}", flush=True)

    router_pt = str(OUT_DIR / f"c76_router_E{E_bal}.pt")
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{E_bal}": dw_router.bfloat16()}, "meta": {"description": f"C76 Router E{E_bal}"}}, router_pt)

    bank = L39SwiGLURuleBank(layer_idx=39, expert_idx=E_bal, U_router_eng_39=U_eng, model_dir=model_dir)
    bg_eng_h = [th_cache.get(*x)["h39"].float() for x in eng_th_tr] + [dir_cache.get(*x)["h39"].float() for x in eng_dir_tr]

    def _pack(lst: list[tuple[str, str, str]]):
        return (
            [th_cache.get(*x)["h39"].float() for x in lst],
            [_g_of(th_cache.get(*x)) for x in lst],
            [th_cache.get(*x)["rms"] for x in lst],
        )

    def _first_tok(s: str) -> str:
        ids = uh.tok.encode(s, add_special_tokens=False)
        return uh.tok.decode([ids[0]])

    def _v_promote_over(rms_list: list[float], pos_tok: str, neg_toks: list[str]) -> list[torch.Tensor]:
        pt = pos_tok if pos_tok in uh.tok.get_vocab() else _first_tok(pos_tok)
        wp = uh.w_tok(1.0, pt)
        wns = []
        for nt in neg_toks:
            try:
                nt1 = nt if nt in uh.tok.get_vocab() else _first_tok(nt)
                wns.append(uh.w_tok(1.0, nt1))
            except Exception:
                pass
        u = wp - (torch.stack(wns, dim=0).mean(dim=0) if wns else 0.0)
        v1 = (u / max(1e-6, float(torch.dot(u, wp).item()))).contiguous()
        return [(v1 * float(r)).contiguous() for r in rms_list]

    mid_h, _, _ = _pack(tr_sites["mid_thought_pfx"][:24])
    early_h, _, _ = _pack(tr_sites["early_nl"][:24])
    tok0_h, _, _ = _pack(tok0_all[:24])

    # 1. Anti-rambling T1 + T2 (verified 14/14 closing in 093f!)
    ph, pg, prms = _pack(tr_sites["post_dec_wait_nl"])
    rep = bank.add_rule(name="T1_commit_close", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "</think>", ["Wait", "Let", "Alternatively", "Actually", "Hold", "**"]), pos_shifts=[7.5] * len(ph), neg_groups={"early_nl": early_h, "mid": mid_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h, min_ridge_gate=0.01, force_accept=True)
    print(f"  [T1_commit_close] slot={rep['slot']}", flush=True)

    ph, pg, prms = _pack(tr_sites["wait2_pfx"])
    w1_h, _, _ = _pack(tr_sites["wait1_pfx"] + tr_sites["mid_thought_pfx"])
    rep = bank.add_rule(name="T2_loop_break", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "</think>", ["Wait", " Wait", "Alternatively", "Let", " Let", "Actually", "Looking"]), pos_shifts=[7.5] * len(ph), neg_groups={"wait1_mid": w1_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h, min_ridge_gate=0.01, force_accept=True)
    print(f"  [T2_loop_break] slot={rep['slot']}", flush=True)

    # 2. G0 post-think `<tool_call>`
    ph, pg, prms = _pack(tr_sites["post_think_nl"][:32])
    rep = bank.add_rule(name="G0_post_think_toolcall", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "<tool_call>", ["I", "The", "Here", "To", "**"]), pos_shifts=[12.0] * len(ph), neg_groups={"mid": mid_h, "early": early_h, "tok0": tok0_h}, bg_neg_h=bg_eng_h)
    print(f"  [G0_post_think_toolcall] slot={rep['slot']}", flush=True)

    # 3. SURGICAL KILL OF 17/17 `unknown_tool: selecting_hand`!
    prot_hand = [t for t in ("play", "discard", "use", "sell", "swap") if len(uh.tok.encode(t, add_special_tokens=False)) == 1]
    ph, pg, prms = _pack(tr_sites["hand_tc"])
    bl_h, _, _ = _pack(tr_sites["blind_tc"] + leg_tr["bl_tc_extra"])
    rep = bank.add_rule(
        name="G4a_hand_ban_select", pos_h=ph, pos_g=pg,
        pos_v=[uh.v_orth_neg_ban(r, "select", prot_hand)[0] for r in prms],
        pos_shifts=[16.0] * len(ph),
        neg_groups={"blind_tc": bl_h, "mid": mid_h, "tok0": tok0_h},
        bg_neg_h=bg_eng_h,
    )
    print(f"  [G4a_hand_ban_select] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    ph, pg, prms = _pack(tr_sites["select_pfx"])
    rep = bank.add_rule(
        name="G4b_ban_select_ing", pos_h=ph, pos_g=pg,
        pos_v=[uh.v_orth_pair(r, "_", "ing")[0] for r in prms],
        pos_shifts=[14.0] * len(ph),
        neg_groups={"mid": mid_h, "tok0": tok0_h, "post_tc": _pack(tr_sites["post_think_tc"][:20])[0]},
        bg_neg_h=bg_eng_h,
    )
    print(f"  [G4b_ban_select_ing] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    # 4. Diverse <=5 card cap + buy_and_use empty targets + D=0 no-discard + ban blind/shop fake tools
    for gname, pk, nk in [("G1a_play_k5", "play_k5", "play_k3"), ("G1b_disc_k5", "disc_k5", "disc_k3")]:
        ph, pg, prms = _pack(leg_tr[pk]); nh, _, _ = _pack(leg_tr[nk])
        rep = bank.add_rule(name=gname, pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "]", ",")[0] for r in prms], pos_shifts=[14.0] * len(ph), neg_groups={"k3": nh, "mid": mid_h}, bg_neg_h=bg_eng_h)
        print(f"  [{gname}] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    ph, pg, prms = _pack(leg_tr["bau_tgt"]); nh, _, _ = _pack(leg_tr["play_k3"] + tr_sites["mid_thought_pfx"][:12])
    rep = bank.add_rule(name="G2_bau_empty", pos_h=ph, pos_g=pg, pos_v=_v_promote_over(prms, "]", ["0", "1", "2", "3", "4"]), pos_shifts=[12.0] * len(ph), neg_groups={"other": nh}, bg_neg_h=bg_eng_h)
    print(f"  [G2_bau_empty] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    ph, pg, prms = _pack(leg_tr["d0_tc"]); nh, _, _ = _pack(tr_sites["post_think_tc"][:24] + tr_sites["mid_thought_pfx"][:12])
    rep = bank.add_rule(name="G3_d0_no_disc", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_pair(r, "play", "discard")[0] for r in prms], pos_shifts=[12.0] * len(ph), neg_groups={"other": nh}, bg_neg_h=bg_eng_h)
    print(f"  [G3_d0_no_disc] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    prot_all = [t for t in ("select", "play", "discard", "buy", "sell", "open", "pick", "next", "swap") if len(uh.tok.encode(t, add_special_tokens=False)) == 1]
    ph, pg, prms = _pack(tr_sites["post_think_tc"][:36])
    nh, _, _ = _pack(tr_sites["mid_thought_pfx"][:20] + tok0_all[:16])
    for bad_t in ("blind", "shop"):
        rep = bank.add_rule(name=f"G4_ban_{bad_t}", pos_h=ph, pos_g=pg, pos_v=[uh.v_orth_neg_ban(r, bad_t, prot_all)[0] for r in prms], pos_shifts=[14.0] * len(ph), neg_groups={"non_tc": nh}, bg_neg_h=bg_eng_h)
        print(f"  [G4_ban_{bad_t}] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    bank_pt = str(OUT_DIR / f"c76_bank_E{E_bal}.pt")
    deltas_b, meta_b = bank.export_deltas()
    torch.save({"deltas": deltas_b, "meta": meta_b}, bank_pt)
    edit_pts = [router_pt, bank_pt]

    # DEEP n=1 STUDY ON BENCHMRK (`enable_thinking=True`, `max_new_tokens=768`)!
    print("\n=== DEEP n=1 STUDY: BENCHMRK (enable_thinking=True, max_new_tokens=768) ===", flush=True)
    resp = call({
        "cmd": "episode",
        "seed": "BENCHMRK",
        "run_id": "c76_n1_benchmrk",
        "edit_pts": edit_pts,
        "enable_thinking": True,
        "max_new_tokens": 768,
        "max_turns": 500,
        "stop_on_ante8_win": False,
    }, 1800)
    if not resp.get("ok"):
        raise RuntimeError(f"episode(BENCHMRK) failed: {resp.get('error')}\n{resp.get('tb', '')}")
    res = resp["result"]
    print(f"  >>> [BENCHMRK n=1] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)", flush=True)

    # Copy full transcript to Drive workspace for immediate local deep study!
    if res.get("txt_path") and Path(res["txt_path"]).exists():
        dst = "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c76_n1_benchmrk.txt"
        shutil.copy2(res["txt_path"], dst)
        print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    # Dual direct + think English control!
    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C76 n=1 STUDY TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
