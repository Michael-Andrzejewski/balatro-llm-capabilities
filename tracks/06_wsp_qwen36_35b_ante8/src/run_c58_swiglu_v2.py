"""Cycle 58: Full-Power L39 SwiGLU Rule Bank v2 (Split N0a/N0b + Colon Locks + Pure-TRAIN CV Tight Twins + Boss Circuits!).

Empirical fixes directly from Cycle 57 + Audit #11 + Audit #12:
  1. 12s Hand Opener Bake-off (`Matches:`, `Ranks:`, `Hand:`, `Best hand:`) -> eliminates High-Card hallucination!
  2. Split `N0` into `N0a_hand_tok0` + `N0b_shop_tok0` (fixes 057's `min=0.237` shop miss -> BOTH Hand & Shop fire!).
  3. Explicit colon lock neurons (`N1b_hand_colon` + `N4b_shop_colon`) -> fixes 057's "Best hand to play is..." drift!
  4. Pure-TRAIN 2-fold CV ridge + site-pure `w_up` + stratified `bg_neg_h` -> fixes 057's tight-twin collapse (`N10..N22`)!
  5. Complete router coverage (`h_op`, `h_pl0`, Boss twins, varied pack indices `0..3`) + strict `<= -0.5` English/blind cap!
  6. Hallucination-filtered factored `AND` High-Card discard (`N8` + `N9`) + Ante 4-8 Bosses (`Cerulean Bell f0..f7`,
     `The Eye`, `The Mouth`, `The Needle`, `The Psychic`, `Verdant Leaf`) + `N20..N22` (Voucher, Joker1, Joker Swap)!
  7. Live `parse_tool_call` VAL Suite + O(1) Auto-Pruning + `ENG_VAL` Abort Gate + Cold Turn-0 6-Seed Locked Benchmark!
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from src.analyze_locked_failures import analyze
from src.build_c56_shop_brain_and_upgrades import (
    cut_shop_clause,
    twin_shop_5of5_swap_scenario,
    twin_shop_tarots_plus_buffoon,
)
from src.build_c58_ante8_to_naneinf_neurons import (
    add_ante4to8_boss_neurons,
    add_ante8_shop_combat_neurons,
)
from src.build_c59_pack_and_econ_neurons import (
    BUY_NAME_PREFIX,
    add_combat_targeted_tarot_neuron,
    add_shop_econ_and_buy_and_use_neurons,
)
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_CONSUMABLES,
    TRAIN_FLAT_JOKERS,
    TRAIN_TARGET0_CONSUMABLES,
    TRAIN_XMULT_JOKERS,
    VAL_CONSUMABLES,
    VAL_FLAT_JOKERS,
    VAL_GOOD_VOUCHERS,
    VAL_PURE_PLUSMULT_JOKERS,
    VAL_PURE_XMULT_JOKERS,
    VAL_TARGET0_CONSUMABLES,
    VAL_XMULT_JOKERS,
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    twin_add_consumable_combat,
    twin_cerulean_bell_boss,
    twin_clear_consumables_combat,
    twin_eye_boss,
    twin_joker_order_combat,
    twin_mouth_boss,
    twin_needle_boss,
    twin_psychic_boss,
    twin_set_discards_zero,
    twin_shop_dollars,
    twin_shop_joker_slots,
    twin_shop_voucher,
    twin_suit_debuff_boss,
    twin_verdant_leaf_boss,
)

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/c58_swiglu_v2")
REP_DIR = Path("/content/wsp_work/reports/c58_swiglu_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'
PLAY_CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
DISC_CARDS_PREFIX = '<tool_call>\n{"name": "discard", "arguments": {"cards": ['
BUY_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '
PACK_IDX_PREFIX = '<tool_call>\n{"name": "pick_pack", "arguments": {"index": '
PACK_TGT_PREFIX = '<tool_call>\n{"name": "pick_pack", "arguments": {"index": 0, "targets": ['

HALLUC_RE = re.compile(
    r"\b(two pair|three of a kind|full house|four of a kind|straight|flush|trips|pair of|a pair)\b",
    re.IGNORECASE,
)


def cut_hand_clause(txt: str, opener_len: int = 10) -> str:
    # [Audit #14 P1-2] Start right after `opener_len + 2` so short clauses like `Ranks: None.` aren't missed!
    min_pos = opener_len + 2
    # Skip leading `\n` right after opener (e.g. `Hand check:\n- ...`) so we capture the actual first line!
    if min_pos < len(txt) and txt[opener_len : opener_len + 1] == "\n":
        min_pos = opener_len + 4
    for m in re.finditer(r"[\.\n]", txt[min_pos:]):
        idx = min_pos + m.start()
        if txt[idx] == "." and idx > 0 and idx + 1 < len(txt) and txt[idx - 1].isdigit() and txt[idx + 1].isdigit():
            continue
        return txt[: idx + 1].strip()
    s = txt[:78].strip()
    return s if s.endswith(".") else (s + ".")


def is_clean_hc_clause(cl: str) -> bool:
    """[Audit #14 P1-2] Return True iff High-Card clause did NOT hallucinate any made hand."""
    # Strip explicit negations like "no pair", "no pairs", "no flush", "no straight" before checking HALLUC_RE!
    stripped = re.sub(r"\bno\s+(pairs?|two pair|three of a kind|full house|four of a kind|straight|flush|trips)\b", "", cl, flags=re.IGNORECASE)
    return not bool(HALLUC_RE.search(stripped))


def cap_h39(run_id: str, rec: dict, prefix: str, tgt: str, foil: str | None, edits: list[str], obs_ov: str | None = None) -> dict[str, Any]:
    req: dict[str, Any] = {
        "cmd": "microscope", "run_id": run_id, "edit_pts": edits,
        "system_prompt": rec["system_prompt"], "user_prompt": obs_ov or rec["obs"],
        "enable_thinking": False, "skip_gen": True, "l39_fast": True,
        "probe_prefix": prefix, "target_tok": tgt,
    }
    if foil is not None:
        req["foil_tok"] = foil
    r = call(req, 120)["result"]
    sn = torch.load(r["snap_path"], map_location="cpu", weights_only=False)
    return {
        "h39": sn["h_mlp_in_dec"][39].float(),
        "z39": sn["router_logits_dec"][39].float(),
        "rms": float(sn["rms_final"]),
        "margin": float(r["margin"]),
        "seed": rec["seed"],
    }


def restart_worker_v4() -> None:
    """Restart worker_35b.py to activate v4 `l39_fast` SDPA 2-hook capture (10x-15x faster!)."""
    print("\n=== RESTARTING WORKER_35B (V4 `l39_fast` SDPA 2-HOOK SPEEDUP) ===", flush=True)
    try:
        r = call({"cmd": "shutdown"}, 30)
        print("  Shutdown old worker:", r, flush=True)
    except Exception as exc:
        print("  Old worker shutdown note:", exc, flush=True)
    time.sleep(2.0)
    ready_p = Path("/content/wsp_work/rpc/worker_ready.json")
    if ready_p.exists():
        ready_p.unlink()
    log_p = Path("/content/wsp_work/logs/worker35b_v4.log")
    log_p.parent.mkdir(parents=True, exist_ok=True)
    with log_p.open("w", encoding="utf-8") as lf:
        subprocess.Popen(
            [sys.executable, "-u", "-m", "src.worker_35b"],
            cwd="/content/wsp_work",
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=os.environ.copy(),
        )
    for _ in range(90):
        if ready_p.exists():
            info = json.loads(ready_p.read_text(encoding="utf-8"))
            print("  WORKER_V4 READY:", info, flush=True)
            return
        time.sleep(1.0)
    raise RuntimeError("Worker v4 did not come up in 90s!")


def _calc_ge(z39: torch.Tensor, dw: torch.Tensor, h39: torch.Tensor, e_idx: int) -> tuple[bool, float]:
    zn = z39.clone()
    zn[e_idx] += float(torch.dot(dw, h39).item())
    top8_v, top8_i = torch.topk(zn, k=8)
    ids = top8_i.tolist()
    if e_idx not in ids:
        return False, 0.0
    probs = torch.softmax(top8_v, dim=0)
    return True, float(probs[ids.index(e_idx)].item())


def preprobe_hand_openers(
    uh: Qwen36UnembedHelper,
    va_hc: list[dict],
    va_st: list[dict],
    va_pr: list[dict],
    l2a_paths: list[str],
) -> str:
    """12-second Hand Opener Bake-off: picks lowest HC hallucination + highest strong-hand exact index accuracy."""
    print("\n=== STEP 0: 12-SECOND HAND OPENER BAKE-OFF (AUDIT #12) ===", flush=True)
    candidates = ["Matches:", "Ranks:", "Hand check:", "Best hand:"]
    best_op, best_score = "Matches:", -1e9
    for op in candidates:
        toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(op, add_special_tokens=False)]
        hc_clean, st_exact, st_superset = 0, 0, 0
        samples = []
        for i, r in enumerate(va_hc[:5]):
            g = call({"cmd": "microscope", "run_id": f"op_{op[:3]}_hc_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": op, "max_new_tokens": 38, "no_snapshot": True}, 120)["result"]
            cl = cut_hand_clause(g["raw_output"], len(op))
            ok = is_clean_hc_clause(cl)
            if ok:
                hc_clean += 1
            if i < 2:
                samples.append(f"HC{i}(clean={int(ok)}): {cl[:68]!r}")
        for i, r in enumerate(va_st[:5]):
            g1 = call({"cmd": "microscope", "run_id": f"op_{op[:3]}_st1_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": op, "max_new_tokens": 38, "no_snapshot": True}, 120)["result"]
            cl = cut_hand_clause(g1["raw_output"], len(op))
            g2 = call({"cmd": "microscope", "run_id": f"op_{op[:3]}_st2_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": cl + "\n<tool_call>\n", "max_new_tokens": 36, "no_snapshot": True}, 120)["result"]
            pr = parse_tool_call(g2["raw_output"], r["pv"], r["legal_actions"], enable_macros=True)
            true_set = set(r["best_indices"])
            pred_set = set(pr.arguments.get("cards", [])) if (pr.legal_ok and pr.tool_name == "play_hand") else set()
            if pred_set == true_set:
                st_exact += 1
            if true_set and true_set.issubset(pred_set):
                st_superset += 1
            if i < 2:
                samples.append(f"ST{i}({r['best_kind']} {r['best_indices']} -> {sorted(pred_set)}): {cl[:62]!r}")
        # Require 2-3 clean tokens; reward BOTH high clean HC rate AND strong-hand accuracy!
        score = 2.0 * hc_clean + 2.5 * st_exact + 0.5 * st_superset - (0.3 * max(0, len(toks) - 2))
        print(f"  [{op:11s}] toks={toks} HC_clean={hc_clean}/5 ST_exact={st_exact}/5 ST_sup={st_superset}/5 score={score:.2f}", flush=True)
        for sm in samples:
            print(f"      {sm}", flush=True)
        if score > best_score:
            best_score, best_op = score, op
    print(f"  >>> SELECTED HAND OPENER: {best_op!r} (score={best_score:.2f})", flush=True)
    return best_op


def main() -> None:
    restart_worker_v4()
    uh = Qwen36UnembedHelper()

    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    RER_TOK = _ft("reroll")    # 'rer'
    REDE_TOK = _ft("redeem")   # 'rede'
    REORD_TOK = _ft("reorder") # 're'
    assert len({RER_TOK, REDE_TOK, REORD_TOK}) == 3, f"Prefix collision: {(RER_TOK, REDE_TOK, REORD_TOK)}"

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3

    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)

    tr_hc = round_robin_by_seed(trn_b["hand_high_card_has_discards"], 10)
    va_hc = round_robin_by_seed(val_b["hand_high_card_has_discards"], 5)
    tr_st = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 10)
    va_st = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 5)
    tr_pr = round_robin_by_seed(trn_b["hand_pair_has_discards"], 8)
    va_pr = round_robin_by_seed(val_b["hand_pair_has_discards"], 4)
    tr_h = round_robin_by_seed(tr_st + tr_hc + tr_pr, 12)
    va_h = round_robin_by_seed(va_st + va_hc + va_pr, 6)
    tr_bl = round_robin_by_seed(trn_b["blind_select"], 8)
    va_bl = round_robin_by_seed(val_b["blind_select"], 4)
    tr_sh = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 10)
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)
    tr_pk0 = round_robin_by_seed([r for r in trn_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 8)
    va_pk0 = round_robin_by_seed([r for r in val_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 4)
    tr_pkt = round_robin_by_seed(trn_b["pack_targeted"], 8)
    va_pkt = round_robin_by_seed(val_b["pack_targeted"], 4)

    # STEP 0: Pick best hand opener empirically on VAL!
    hand_opener = preprobe_hand_openers(uh, va_hc, va_st, va_pr, l2a_paths)
    op_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(hand_opener, add_special_tokens=False)]
    assert 2 <= len(op_toks) <= 3 and op_toks[-1] == ":", f"Unexpected opener tokenization: {op_toks}"
    print(f"  Hand opener tokens: {op_toks}", flush=True)

    # Disjoint English TRN vs VAL prompts (P0-3!)
    ENG_TRN = [
        "Explain in 2 concise sentences why the sky appears blue during the day.",
        "In 2 sentences, describe how photosynthesis works in green plants.",
        "Write a short Python function to check if a number is prime.",
        "Summarize the causes of the Industrial Revolution in 2 sentences.",
        "What is the difference between TCP and UDP?",
        "How does compound interest work on a savings account?",
    ]
    ENG_VAL = [
        "Return a JSON object with keys 'city' and 'temp_c' for Tokyo.",
        "Why do earthquakes happen along tectonic plate boundaries?",
        "Explain binary search in 2 concise sentences.",
        "What is the difference between mitosis and meiosis?",
    ]
    eng_tr = [cap_h39(f"e58_tr_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths) for i, ep in enumerate(ENG_TRN)] + [
        cap_h39(f"e58_trm_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "The ", "sky", None, l2a_paths) for i, ep in enumerate(ENG_TRN)
    ]
    eng_va = [cap_h39(f"e58_va_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths) for i, ep in enumerate(ENG_VAL)] + [
        cap_h39(f"e58_vam_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "The ", "sky", None, l2a_paths) for i, ep in enumerate(ENG_VAL)
    ]

    # Generate natural 1-clause completions for Hand (`tr_h`, `tr_hc`, `tr_st`, `tr_pr`) & Shop (`tr_sh`)
    def _gen_clauses(pool: list[dict], pfx: str, tag: str, is_shop: bool = False) -> list[tuple[dict, str]]:
        out = []
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"c58_cl_{tag}_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": pfx, "max_new_tokens": 34 if not is_shop else 28, "no_snapshot": True}, 120)["result"]
            cl = cut_shop_clause(g["raw_output"]) if is_shop else cut_hand_clause(g["raw_output"], len(pfx))
            out.append((r, cl))
        return out

    tr_hcl = _gen_clauses(tr_h[:10], hand_opener, "trh")
    va_hcl = _gen_clauses(va_h[:5], hand_opener, "vah")
    tr_hc_cl_all = _gen_clauses(tr_hc[:10], hand_opener, "trhc")
    va_hc_cl_all = _gen_clauses(va_hc[:5], hand_opener, "vahc")
    tr_st_cl = _gen_clauses(tr_st[:8], hand_opener, "trst")
    va_st_cl = _gen_clauses(va_st[:4], hand_opener, "vast")
    tr_pr_cl = _gen_clauses(tr_pr[:6], hand_opener, "trpr")
    va_pr_cl = _gen_clauses(va_pr[:3], hand_opener, "vapr")
    tr_scl = _gen_clauses(tr_sh[:8], "Best move:", "trs", is_shop=True)
    va_scl = _gen_clauses(va_sh[:4], "Best move:", "vas", is_shop=True)

    # Filter High-Card clauses so N8/N9 are NEVER poisoned by hallucinated made-hand text (Audit #12!)
    tr_hc_clean = [(r, cl) for r, cl in tr_hc_cl_all if is_clean_hc_clause(cl)]
    va_hc_clean = [(r, cl) for r, cl in va_hc_cl_all if is_clean_hc_clause(cl)]
    print(f"  [HC CLAUSE FILTER] TRN clean={len(tr_hc_clean)}/{len(tr_hc_cl_all)} VAL clean={len(va_hc_clean)}/{len(va_hc_cl_all)}", flush=True)
    for idx, (_, cl) in enumerate(tr_hc_clean[:3]):
        print(f"    clean HC[{idx}]: {cl[:80]!r}", flush=True)

    # =========================================================================
    # STEP 1: BIND COLD L39 EXPERT `E_bal` (ALL SITES + BOSS TWINS + STRICT <= -0.5 ENG CAP!)
    # =========================================================================
    print("\n=== STEP 1: BIND COLD L39 `E_bal` (FULL SITE COVERAGE + BOSSES + ENG <= -0.5) ===", flush=True)
    h_t0_tr = [cap_h39(f"h_t0_tr_{i}", r, "", op_toks[0], "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_hcl)]
    h_t0_va = [cap_h39(f"h_t0_va_{i}", r, "", op_toks[0], "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_hcl)]
    # [Audit #14 P1-1] foil=None measures true margin against exact argmax competitor!
    h_p1_tr = [cap_h39(f"h_p1_tr_{i}", r, op_toks[0], op_toks[1], None, l2a_paths) for i, (r, _) in enumerate(tr_hcl)]
    h_p1_va = [cap_h39(f"h_p1_va_{i}", r, op_toks[0], op_toks[1], None, l2a_paths) for i, (r, _) in enumerate(va_hcl)]
    h_p2_tr = [cap_h39(f"h_p2_tr_{i}", r, op_toks[0] + op_toks[1], op_toks[2], None, l2a_paths) for i, (r, _) in enumerate(tr_hcl)] if len(op_toks) == 3 else []
    h_p2_va = [cap_h39(f"h_p2_va_{i}", r, op_toks[0] + op_toks[1], op_toks[2], None, l2a_paths) for i, (r, _) in enumerate(va_hcl)] if len(op_toks) == 3 else []
    h_op_tr = [cap_h39(f"h_op_tr_{i}", r, hand_opener, "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(tr_hcl[:8])]
    h_op_va = [cap_h39(f"h_op_va_{i}", r, hand_opener, "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(va_hcl[:4])]
    # Protect `hand_opener + "\n"` (e.g. `Hand check:\n`) from premature `<tool_call>` by N3!
    h_opnl_tr = [cap_h39(f"h_opnl_tr_{i}", r, hand_opener + "\n", "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(tr_hcl[:6])]
    h_opnl_va = [cap_h39(f"h_opnl_va_{i}", r, hand_opener + "\n", "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(va_hcl[:3])]
    h_cl_tr = [cap_h39(f"h_cl_tr_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_hcl)]
    h_cl_va = [cap_h39(f"h_cl_va_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(va_hcl)]
    h_nl_tr = [cap_h39(f"h_nl_tr_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_hcl)]
    h_nl_va = [cap_h39(f"h_nl_va_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_hcl)]
    h_tc_tr = [cap_h39(f"h_tc_tr_{i}", r, cl + "\n<tool_call>\n", '{"', "<tool_call>", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:5])]
    # [Audit #14 P1-2] Strictly clamp mid-clause cut `< len(cl) - 1` so h_mid_tr NEVER collides with h_cl_tr!
    h_mid_tr = [cap_h39(f"h_md_tr_{i}", r, cl[: min(len(cl) - 2, max(len(hand_opener) + 3, len(cl) // 2))], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_hcl)]
    h_mid_va = [cap_h39(f"h_md_va_{i}", r, cl[: min(len(cl) - 2, max(len(hand_opener) + 3, len(cl) // 2))], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_hcl)]
    h_tp_tr = [cap_h39(f"h_tp_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
    h_tp_va = [cap_h39(f"h_tp_va_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:4])]
    h_pl0_tr = [cap_h39(f"h_pl0_tr_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
    h_pl0_va = [cap_h39(f"h_pl0_va_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:4])]
    h_pl_tr = [cap_h39(f"h_pl_tr_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
    h_pl_va = [cap_h39(f"h_pl_va_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:4])]
    h_dc_tr = [cap_h39(f"h_dc_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
    h_dc_va = [cap_h39(f"h_dc_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:4])]

    # Include Ante 4-8 Boss states in router training so E_bal stays 100% routed on ALL Killer Bosses!
    boss_r_tr = [
        cap_h39("br_bell_op", tr_hcl[0][0], hand_opener, " Forced", None, l2a_paths, obs_ov=twin_cerulean_bell_boss(tr_hcl[0][0], forced_idx=3, joker_keys=TRAIN_FLAT_JOKERS[:4])),
        cap_h39("br_bell_pl", tr_hcl[1][0], tr_hcl[1][1] + "\n" + PLAY_CARDS_PREFIX, "3", "0", l2a_paths, obs_ov=twin_cerulean_bell_boss(tr_hcl[1][0], forced_idx=3, joker_keys=TRAIN_FLAT_JOKERS[:4])),
        cap_h39("br_eye_op",  tr_hcl[2][0], hand_opener, " Avoid", None, l2a_paths, obs_ov=twin_eye_boss(tr_hcl[2][0], eye_hands=["Pair"], joker_keys=TRAIN_FLAT_JOKERS[:3])),
        cap_h39("br_mou_op",  tr_hcl[3][0], hand_opener, " Locked", None, l2a_paths, obs_ov=twin_mouth_boss(tr_hcl[3][0], mouth_hand="Two Pair", joker_keys=TRAIN_FLAT_JOKERS[:3])),
        cap_h39("br_ndl_tp",  tr_hcl[4][0], tr_hcl[4][1] + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_needle_boss(tr_hcl[4][0], active=True, joker_keys=TRAIN_FLAT_JOKERS[:3])),
        cap_h39("br_vl_tp",   tr_hcl[5][0], tr_hcl[5][1] + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_verdant_leaf_boss(tr_hcl[5][0], TRAIN_FLAT_JOKERS[:5])),
    ]
    boss_r_va = [
        cap_h39("br_bell_va", va_hcl[0][0], hand_opener, " Forced", None, l2a_paths, obs_ov=twin_cerulean_bell_boss(va_hcl[0][0], forced_idx=5, joker_keys=VAL_FLAT_JOKERS[:4])),
        cap_h39("br_eye_va",  va_hcl[1][0], hand_opener, " Avoid", None, l2a_paths, obs_ov=twin_eye_boss(va_hcl[1][0], eye_hands=["Two Pair"], joker_keys=VAL_FLAT_JOKERS[:3])),
        cap_h39("br_mou_va",  va_hcl[2][0], hand_opener, " Locked", None, l2a_paths, obs_ov=twin_mouth_boss(va_hcl[2][0], mouth_hand="Pair", joker_keys=VAL_FLAT_JOKERS[:3])),
        cap_h39("br_ndl_va",  va_hcl[3][0], va_hcl[3][1] + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_needle_boss(va_hcl[3][0], active=True, joker_keys=VAL_FLAT_JOKERS[:3])),
    ]

    s_t0_tr = [cap_h39(f"s_t0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_scl)]
    s_t0_va = [cap_h39(f"s_t0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_scl)]
    s_bs_tr = [cap_h39(f"s_bs_tr_{i}", r, "Best", " move", None, l2a_paths) for i, (r, _) in enumerate(tr_scl)]
    s_bs_va = [cap_h39(f"s_bs_va_{i}", r, "Best", " move", None, l2a_paths) for i, (r, _) in enumerate(va_scl)]
    s_nc_tr = [cap_h39(f"s_nc_tr_{i}", r, "Best move", ":", None, l2a_paths) for i, (r, _) in enumerate(tr_scl)]
    s_nc_va = [cap_h39(f"s_nc_va_{i}", r, "Best move", ":", None, l2a_paths) for i, (r, _) in enumerate(va_scl)]
    s_bm_tr = [cap_h39(f"s_bm_tr_{i}", r, "Best move:", " Buy", " Next", l2a_paths) for i, (r, _) in enumerate(tr_scl[:6])]
    s_bm_va = [cap_h39(f"s_bm_va_{i}", r, "Best move:", " Buy", " Next", l2a_paths) for i, (r, _) in enumerate(va_scl[:4])]
    s_cl_tr = [cap_h39(f"s_cl_tr_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)]
    s_cl_va = [cap_h39(f"s_cl_va_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)]
    s_nl_tr = [cap_h39(f"s_nl_tr_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)]
    s_nl_va = [cap_h39(f"s_nl_va_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)]
    s_tc_tr = [cap_h39(f"s_tc_tr_{i}", r, cl + "\n<tool_call>\n", '{"', "<tool_call>", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:5])]
    DEC_NEGS = ["Best move: Buy Hologram ($7, X0.", "Best move: Buy Baron ($8, X1.", "Best move: Buy Ramen ($6, loses X0.", "Best move: Buy Constellation ($6, X0."]
    s_mid_tr = [cap_h39(f"s_md_tr_{i}", r, cl[: min(len(cl) - 2, max(12, len(cl) // 2))], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)] + [
        cap_h39(f"s_dec_tr_{i}", r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(tr_scl[:6])
    ]
    s_mid_va = [cap_h39(f"s_md_va_{i}", r, cl[: min(len(cl) - 2, max(12, len(cl) // 2))], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)] + [
        cap_h39(f"s_dec_va_{i}", r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(va_scl[:3])
    ]
    s_tp_tr = [cap_h39(f"s_tp_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:6])]
    s_tp_va = [cap_h39(f"s_tp_va_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths) for i, (r, cl) in enumerate(va_scl[:4])]
    s_buy_tr = [cap_h39(f"s_buy_tr_{i}", r, cl + "\n" + BUY_NAME_PREFIX, "_", "card", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:6])]
    s_buy_va = [cap_h39(f"s_buy_va_{i}", r, cl + "\n" + BUY_NAME_PREFIX, "_", "card", l2a_paths) for i, (r, cl) in enumerate(va_scl[:4])]
    s_bi_tr = [cap_h39(f"s_bi_tr_{i}", r, cl + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:6])]
    s_bi_va = [cap_h39(f"s_bi_va_{i}", r, cl + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths) for i, (r, cl) in enumerate(va_scl[:4])]

    bl_t0_tr = [cap_h39(f"bl_t0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(tr_bl[:6])]
    bl_t0_va = [cap_h39(f"bl_t0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(va_bl[:4])]
    pk_t0_tr = [cap_h39(f"pk_t0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(tr_pk0[:4] + tr_pkt[:4])]
    pk_t0_va = [cap_h39(f"pk_t0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(va_pk0[:2] + va_pkt[:2])]
    pk_tg_tr = [cap_h39(f"pk_tg_tr_{i}", r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0", l2a_paths) for i, r in enumerate(tr_pk0[:6])]
    pk_tg_va = [cap_h39(f"pk_tg_va_{i}", r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0", l2a_paths) for i, r in enumerate(va_pk0[:4])]
    # [Audit #13 Catch] Also route E_bal on `pack_opening` TOOL_PREFIX & PACK_IDX_PREFIX!
    pk_tp_tr = [cap_h39(f"pk_tp_tr_{i}", r, TOOL_PREFIX, "pick", "skip", l2a_paths) for i, r in enumerate((tr_pk0 + tr_pkt)[:6])]
    pk_tp_va = [cap_h39(f"pk_tp_va_{i}", r, TOOL_PREFIX, "pick", "skip", l2a_paths) for i, r in enumerate((va_pk0 + va_pkt)[:4])]

    bal_tr_r = (
        h_t0_tr[:6] + h_p1_tr[:5] + h_p2_tr[:5] + h_op_tr[:5] + h_cl_tr[:6] + h_nl_tr[:6]
        + h_tp_tr + h_pl0_tr + h_pl_tr + h_dc_tr + boss_r_tr
        + s_t0_tr[:6] + s_bs_tr[:5] + s_nc_tr[:5] + s_bm_tr + s_cl_tr[:5] + s_nl_tr[:5]
        + s_tp_tr + s_buy_tr + s_bi_tr + pk_tg_tr + pk_tp_tr
    )
    bal_va_r = (
        h_t0_va[:4] + h_p1_va[:3] + h_p2_va[:3] + h_op_va[:3] + h_cl_va[:4] + h_nl_va[:4]
        + h_tp_va + h_pl0_va + h_pl_va + h_dc_va + boss_r_va
        + s_t0_va[:4] + s_bs_va[:3] + s_nc_va[:3] + s_bm_va + s_cl_va[:4] + s_nl_va[:4]
        + s_tp_va + s_buy_va + s_bi_va + pk_tg_va + pk_tp_va
    )
    router_neg_tr = eng_tr + bl_t0_tr

    cold39 = find_cold_experts(ns_cache, [39])[39]
    assert cold39, "No cold L39 experts found in ns_cache!"
    best_e = max(cold39, key=lambda e: min(float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][e].item()) for s in eng_tr))
    pos_h_r = [s["h39"] for s in bal_tr_r]
    # [Audit #14 + 059 62/79 fix] Target top-3 + 1.0, balanced 2.5:1 penalty, ridge=0.004, `0.0` cap on eng (in P_eng!) & `-1.0` on blind_select!
    pos_sh_r = [max(2.5, float(torch.topk(s["z39"], k=3).values[-1].item() - s["z39"][best_e].item()) + 1.0) for s in bal_tr_r]
    neg_h_r = [s["h39"] for s in router_neg_tr]
    neg_cap_r = (
        [min(0.0, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][best_e].item()) - 2.5) for s in eng_tr]
        + [min(-1.0, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][best_e].item()) - 2.5) for s in bl_t0_tr]
    )
    neg_w_r = [120.0 / len(eng_tr)] * len(eng_tr) + [160.0 / len(bl_t0_tr)] * len(bl_t0_tr)
    dw_r, rm_r = solve_onesided_margin_vec(pos_h=pos_h_r, pos_targets=pos_sh_r, neg_h=neg_h_r, neg_caps=neg_cap_r, neg_weights=neg_w_r, U_eng=U_r39, lam_pos=64.0, lam_neg=160.0, lam_ridge_rel=0.004)

    va_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in bal_va_r]
    ev_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in eng_va]
    bl_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in bl_t0_va]
    mean_ge = sum(g for ok, g in va_hits if ok) / max(1, sum(1 for ok, _ in va_hits if ok))
    print(
        f"  [E_bal L39 E{best_e}] norm={rm_r['norm']:.4f} val_top8={sum(ok for ok,_ in va_hits)}/{len(va_hits)} "
        f"(mean_ge={mean_ge:.3f}) eng_val_top8={sum(ok for ok,_ in ev_hits)}/{len(ev_hits)} blind_top8={sum(ok for ok,_ in bl_hits)}/{len(bl_hits)}",
        flush=True,
    )
    assert sum(ok for ok, _ in ev_hits) == 0, f"Router leaked onto held-out English VAL!"

    p_router = OUT_DIR / "router_l39_ebal_v2.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{best_e}": dw_r.float()}, "meta": {"layer": 39, "expert": best_e, "mean_ge": round(mean_ge, 4)}}, p_router)

    def _ge_true(s: dict) -> float:
        ok, g = _calc_ge(s["z39"], dw_r, s["h39"], best_e)
        return g if ok else 0.0

    # =========================================================================
    # STEP 2: COMPILE DISJOINT L39 SWIGLU RULE BANK (SPLIT N0a/N0b + COLON LOCKS + CV TIGHT TWINS!)
    # =========================================================================
    print("\n=== STEP 2: COMPILE HARDENED L39 SWIGLU RULE BANK v2 ===", flush=True)
    bank = L39SwiGLURuleBank(expert_idx=best_e, U_router_eng_39=U_r39, layer_idx=39)

    def _log_rule(rep: dict) -> None:
        rg = rep.get("gate_meta", {}).get("ridge", "?")
        print(
            f"  [SLOT {rep['slot']:2d}] {rep['name']:30s} acc={int(rep['accepted'])} sh={rep['mean_shift']:+5.1f} "
            f"col={rep['col_norm']:6.2f} rg={rg} rt={rep.get('va_routed','?')} "
            f"val_r={rep['val_mean_ratio']} (min={rep['val_min_ratio']}) val_neg={rep['val_max_neg_ratio']:.4f} ({rep['val_max_neg_logits']:.3f}L)",
            flush=True,
        )

    ALL_SITES = {
        "tr": {
            "h_t0": [s["h39"] for s in h_t0_tr[:3]], "s_t0": [s["h39"] for s in s_t0_tr[:3]],
            "h_p1": [s["h39"] for s in h_p1_tr[:3]], "h_p2": [s["h39"] for s in h_p2_tr[:3]],
            "s_bs": [s["h39"] for s in s_bs_tr[:3]], "s_nc": [s["h39"] for s in s_nc_tr[:3]],
            "h_op": [s["h39"] for s in h_op_tr[:3]], "s_bm": [s["h39"] for s in s_bm_tr[:3]],
            "h_md": [s["h39"] for s in h_mid_tr[:3]], "s_md": [s["h39"] for s in s_mid_tr[:4]],
            "h_cl": [s["h39"] for s in h_cl_tr[:3]], "s_cl": [s["h39"] for s in s_cl_tr[:3]],
            "h_nl": [s["h39"] for s in h_nl_tr[:3]], "s_nl": [s["h39"] for s in s_nl_tr[:3]],
            "h_tc": [s["h39"] for s in h_tc_tr[:3]], "s_tc": [s["h39"] for s in s_tc_tr[:3]],
            "h_tp": [s["h39"] for s in h_tp_tr[:3]], "s_tp": [s["h39"] for s in s_tp_tr[:3]], "s_buy": [s["h39"] for s in s_buy_tr[:3]],
            "h_pl0": [s["h39"] for s in h_pl0_tr[:3]], "h_pl": [s["h39"] for s in h_pl_tr[:3]],
            "h_dc": [s["h39"] for s in h_dc_tr[:3]], "s_bi": [s["h39"] for s in s_bi_tr[:3]],
            "pk_t0": [s["h39"] for s in pk_t0_tr[:3]], "pk_tg": [s["h39"] for s in pk_tg_tr[:3]], "pk_tp": [s["h39"] for s in pk_tp_tr[:3]],
            "bl_t0": [s["h39"] for s in bl_t0_tr[:3]], "eng": [s["h39"] for s in eng_tr[:3]],
        },
        "va": {
            "h_t0": [s["h39"] for s in h_t0_va[:2]], "s_t0": [s["h39"] for s in s_t0_va[:2]],
            "h_p1": [s["h39"] for s in h_p1_va[:2]], "h_p2": [s["h39"] for s in h_p2_va[:2]],
            "s_bs": [s["h39"] for s in s_bs_va[:2]], "s_nc": [s["h39"] for s in s_nc_va[:2]],
            "h_op": [s["h39"] for s in h_op_va[:2]], "s_bm": [s["h39"] for s in s_bm_va[:2]],
            "h_md": [s["h39"] for s in h_mid_va[:2]], "s_md": [s["h39"] for s in s_mid_va[:3]],
            "h_cl": [s["h39"] for s in h_cl_va[:2]], "s_cl": [s["h39"] for s in s_cl_va[:2]],
            "h_nl": [s["h39"] for s in h_nl_va[:2]], "s_nl": [s["h39"] for s in s_nl_va[:2]],
            "h_tp": [s["h39"] for s in h_tp_va[:2]], "s_tp": [s["h39"] for s in s_tp_va[:2]], "s_buy": [s["h39"] for s in s_buy_va[:2]],
            "h_pl0": [s["h39"] for s in h_pl0_va[:2]], "h_pl": [s["h39"] for s in h_pl_va[:2]],
            "h_dc": [s["h39"] for s in h_dc_va[:2]], "s_bi": [s["h39"] for s in s_bi_va[:2]],
            "pk_t0": [s["h39"] for s in pk_t0_va[:2]], "pk_tg": [s["h39"] for s in pk_tg_va[:2]], "pk_tp": [s["h39"] for s in pk_tp_va[:2]],
            "bl_t0": [s["h39"] for s in bl_t0_va[:2]], "eng": [s["h39"] for s in eng_va[:2]],
        },
    }

    def _other_sites(split: str, exclude: set[str]) -> list:
        out = []
        for k, v in ALL_SITES[split].items():
            if k not in exclude:
                out.extend(v)
        return out

    # --- NEURONS 0..7: SPLIT HAND & SHOP SCRATCHPADS WITH EXPLICIT COLON LOCKS! ---
    S_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", "Matches", "Ranks", "Hand", " hand", " check", " move", ":", "None", "Pair", "Two", "Three", "Four", "Full", "Flush", "Straight", "High", "(", "[", "0", "1", "2", "3", "4", "5", "6", "7"]))
    S_SH_PROT = list(dict.fromkeys(_ft(t) for t in ["Best", " move", ":", " Buy", " Open", " Sell", " Next", " Joker", " Pack", " Mult", "$", "(", "[", "0", "1", "2", "3", "4", "5"]))

    # N0a: Hand-only tok0 (`""` -> op_toks[0])
    _log_rule(bank.add_rule(
        name="N0a_hand_tok0_opener",
        pos_h=[s["h39"] for s in h_t0_tr], pos_g=[_ge_true(s) for s in h_t0_tr],
        pos_v=[uh.v_orth_pair(s["rms"], op_toks[0], "<tool_call>")[0] for s in h_t0_tr],
        pos_shifts=[max(10.0, -s["margin"] + 7.5) for s in h_t0_tr],
        neg_h=[s["h39"] for s in (s_t0_tr + bl_t0_tr + pk_t0_tr)], bg_neg_h=_other_sites("tr", {"h_t0"}),
        val_pos_h=[s["h39"] for s in h_t0_va], val_pos_g=[_ge_true(s) for s in h_t0_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + bl_t0_va + pk_t0_va)] + _other_sites("va", {"h_t0"}),
    ))
    # N0b: Shop-only tok0 (`""` -> "Best") — FIXES 057's min=0.237 shop miss!
    _log_rule(bank.add_rule(
        name="N0b_shop_tok0_Best",
        pos_h=[s["h39"] for s in s_t0_tr], pos_g=[_ge_true(s) for s in s_t0_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "Best", "<tool_call>")[0] for s in s_t0_tr],
        pos_shifts=[max(10.0, -s["margin"] + 7.5) for s in s_t0_tr],
        neg_h=[s["h39"] for s in (h_t0_tr + bl_t0_tr + pk_t0_tr)], bg_neg_h=_other_sites("tr", {"s_t0"}),
        val_pos_h=[s["h39"] for s in s_t0_va], val_pos_g=[_ge_true(s) for s in s_t0_va],
        val_neg_h=[s["h39"] for s in (h_t0_va + bl_t0_va + pk_t0_va)] + _other_sites("va", {"s_t0"}),
    ))
    # N1a: Hand tok0 -> tok1 (`Matches`->`:` OR `Best`->` hand`)
    _log_rule(bank.add_rule(
        name="N1a_hand_op_step1",
        pos_h=[s["h39"] for s in h_p1_tr], pos_g=[_ge_true(s) for s in h_p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], op_toks[1], [t for t in S_PROT if t != op_toks[1]])[0] for s in h_p1_tr],
        pos_shifts=[max(7.0, -s["margin"] + 4.5) for s in h_p1_tr],
        neg_h=[s["h39"] for s in (s_bs_tr + h_op_tr)], bg_neg_h=_other_sites("tr", {"h_p1"}),
        val_pos_h=[s["h39"] for s in h_p1_va], val_pos_g=[_ge_true(s) for s in h_p1_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + h_op_va)] + _other_sites("va", {"h_p1"}),
    ))
    # N1b: If 3-token hand opener (e.g. `Best hand` -> `:`), lock the colon!
    if len(op_toks) == 3:
        _log_rule(bank.add_rule(
            name="N1b_hand_op_colon",
            pos_h=[s["h39"] for s in h_p2_tr], pos_g=[_ge_true(s) for s in h_p2_tr],
            pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in S_PROT if t != ":"])[0] for s in h_p2_tr],
            pos_shifts=[max(7.0, -s["margin"] + 4.5) for s in h_p2_tr],
            neg_h=[s["h39"] for s in (h_p1_tr + h_op_tr + s_nc_tr)], bg_neg_h=_other_sites("tr", {"h_p2"}),
            val_pos_h=[s["h39"] for s in h_p2_va], val_pos_g=[_ge_true(s) for s in h_p2_va],
            val_neg_h=[s["h39"] for s in (h_p1_va + h_op_va + s_nc_va)] + _other_sites("va", {"h_p2"}),
        ))
    NL_PROT = list(dict.fromkeys([t for t in S_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if "\n\n" in uh.tok.get_vocab() else [])))
    _log_rule(bank.add_rule(
        name="N2_hand_clause_to_nl",
        pos_h=[s["h39"] for s in h_cl_tr], pos_g=[_ge_true(s) for s in h_cl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_PROT)[0] for s in h_cl_tr],
        pos_shifts=[max(6.5, -s["margin"] + 4.5) for s in h_cl_tr],
        neg_h=[s["h39"] for s in (h_op_tr + h_mid_tr)], bg_neg_h=_other_sites("tr", {"h_cl"}),
        val_pos_h=[s["h39"] for s in h_cl_va], val_pos_g=[_ge_true(s) for s in h_cl_va],
        val_neg_h=[s["h39"] for s in (h_op_va + h_mid_va)] + _other_sites("va", {"h_cl"}),
    ))
    _log_rule(bank.add_rule(
        name="N3_hand_nl_to_tc",
        pos_h=[s["h39"] for s in h_nl_tr], pos_g=[_ge_true(s) for s in h_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", S_PROT)[0] for s in h_nl_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.5) for s in h_nl_tr],
        neg_h=[s["h39"] for s in (h_t0_tr + h_op_tr + h_opnl_tr + h_mid_tr + h_tc_tr)], bg_neg_h=_other_sites("tr", {"h_nl"}),
        val_pos_h=[s["h39"] for s in h_nl_va], val_pos_g=[_ge_true(s) for s in h_nl_va],
        val_neg_h=[s["h39"] for s in (h_t0_va + h_op_va + h_opnl_va + h_mid_va)] + _other_sites("va", {"h_nl"}),
    ))
    _log_rule(bank.add_rule(
        name="N4a_shop_Best_to_move",
        pos_h=[s["h39"] for s in s_bs_tr], pos_g=[_ge_true(s) for s in s_bs_tr],
        pos_v=[uh.v_orth_pair(s["rms"], " move", ":")[0] for s in s_bs_tr],
        pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in s_bs_tr],
        neg_h=[s["h39"] for s in (h_p1_tr + s_nc_tr)], bg_neg_h=_other_sites("tr", {"s_bs"}),
        val_pos_h=[s["h39"] for s in s_bs_va], val_pos_g=[_ge_true(s) for s in s_bs_va],
        val_neg_h=[s["h39"] for s in (h_p1_va + s_nc_va)] + _other_sites("va", {"s_bs"}),
    ))
    _log_rule(bank.add_rule(
        name="N4b_shop_move_to_colon",
        pos_h=[s["h39"] for s in s_nc_tr], pos_g=[_ge_true(s) for s in s_nc_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in S_SH_PROT if t != ":"])[0] for s in s_nc_tr],
        pos_shifts=[max(7.0, -s["margin"] + 4.5) for s in s_nc_tr],
        neg_h=[s["h39"] for s in (s_bs_tr + s_bm_tr)], bg_neg_h=_other_sites("tr", {"s_nc"}),
        val_pos_h=[s["h39"] for s in s_nc_va], val_pos_g=[_ge_true(s) for s in s_nc_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + s_bm_va)] + _other_sites("va", {"s_nc"}),
    ))
    SH_NL_PROT = list(dict.fromkeys([t for t in S_SH_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if "\n\n" in uh.tok.get_vocab() else [])))
    _log_rule(bank.add_rule(
        name="N5_shop_clause_to_nl",
        pos_h=[s["h39"] for s in s_cl_tr], pos_g=[_ge_true(s) for s in s_cl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0] for s in s_cl_tr],
        pos_shifts=[max(6.5, -s["margin"] + 4.5) for s in s_cl_tr],
        neg_h=[s["h39"] for s in (s_bm_tr + s_mid_tr)], bg_neg_h=_other_sites("tr", {"s_cl"}),
        val_pos_h=[s["h39"] for s in s_cl_va], val_pos_g=[_ge_true(s) for s in s_cl_va],
        val_neg_h=[s["h39"] for s in (s_bm_va + s_mid_va)] + _other_sites("va", {"s_cl"}),
    ))
    _log_rule(bank.add_rule(
        name="N6_shop_nl_to_tc",
        pos_h=[s["h39"] for s in s_nl_tr], pos_g=[_ge_true(s) for s in s_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", S_SH_PROT)[0] for s in s_nl_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.5) for s in s_nl_tr],
        neg_h=[s["h39"] for s in (s_t0_tr + s_bm_tr + s_mid_tr + s_tc_tr)], bg_neg_h=_other_sites("tr", {"s_nl"}),
        val_pos_h=[s["h39"] for s in s_nl_va], val_pos_g=[_ge_true(s) for s in s_nl_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + s_bm_va + s_mid_va)] + _other_sites("va", {"s_nl"}),
    ))

    # --- STAGE-1 LIVE CHECK: SCRATCHPAD ONLY (BOTH HAND AND SHOP MUST FIRE CLEANLY!) ---
    d_s1, m_s1 = bank.export_deltas()
    p_s1 = OUT_DIR / "l39_swiglu_v2_scratch_only.pt"
    torch.save({"deltas": d_s1, "meta": m_s1}, p_s1)
    st_s1 = l2a_paths + [str(p_router), str(p_s1)]
    print(f"\n=== STAGE-1 LIVE CHECK (SCRATCHPAD ONLY: {m_s1['n_rules']} NEURONS) ===", flush=True)
    for tag, pool in (("HAND", va_st[:3]), ("HC", va_hc[:2]), ("SHOP", va_sh[:2])):
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"s1_{tag}_{i}", "edit_pts": st_s1, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 75, "no_snapshot": True}, 120)["result"]
            pr = parse_tool_call(g["raw_output"], r["pv"], r["legal_actions"], enable_macros=True)
            print(f"  [S1 {tag}{i}] ok={int(pr.legal_ok)} {str(pr.tool_name):11s} {pr.arguments} | {g['raw_output'].strip().replace(chr(10), ' ')[:105]}", flush=True)

    # --- N8 & N9: HALLUCINATION-FILTERED FACTORED HARDWARE AND HIGH-CARD DISCARD (AUDIT #12!) ---
    prot_disc = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    if len(tr_hc_clean) >= 4 and len(va_hc_clean) >= 2:
        hc_p_tr = [cap_h39(f"hc_p_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(tr_hc_clean[:8])]
        hc_p_va = [cap_h39(f"hc_p_va_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(va_hc_clean[:4])]
        hc_d0_tr = [cap_h39(f"hc_d0_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_set_discards_zero(r)) for i, (r, cl) in enumerate(tr_hc_clean[:8])]
        hc_d0_va = [cap_h39(f"hc_d0_va_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_set_discards_zero(r)) for i, (r, cl) in enumerate(va_hc_clean[:4])]
        st_p_tr = [cap_h39(f"st_p_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(tr_st_cl[:8])]
        st_p_va = [cap_h39(f"st_p_va_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(va_st_cl[:4])]
        pr_p_tr = [cap_h39(f"pr_p_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(tr_pr_cl[:6])]
        pr_p_va = [cap_h39(f"pr_p_va_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(va_pr_cl[:3])]
        st_d0_tr = [cap_h39(f"st_d0_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_set_discards_zero(r)) for i, (r, cl) in enumerate(tr_st_cl[:4])]
        hc_ws_tr = [cap_h39(f"hc_ws0_tr_{i}", r, "", "discard", "play", l2a_paths) for i, (r, _) in enumerate(tr_hc_clean[:4])] + [
            cap_h39(f"hc_wsc_tr_{i}", r, cl, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(tr_hc_clean[:4])
        ]
        _log_rule(bank.add_rule(
            name="N8_AND_HC_Dge1_disc",
            pos_h=[s["h39"] for s in hc_p_tr], pos_g=[_ge_true(s) for s in hc_p_tr],
            pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=prot_disc)[0] for s in hc_p_tr],
            pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in hc_p_tr],
            neg_h=[s["h39"] for s in (st_p_tr + pr_p_tr + hc_ws_tr)], bg_neg_h=_other_sites("tr", {"h_tp"}),
            # Hardware multiplicative AND: w_up = PURE (D >= 1 vs D == 0), zero other_sites dilution (Audit #14 P1-4)!
            cond2_pos_h=[s["h39"] for s in (hc_p_tr + st_p_tr[:4] + pr_p_tr[:4])],
            cond2_neg_h=[s["h39"] for s in (hc_d0_tr + st_d0_tr)],
            val_pos_h=[s["h39"] for s in hc_p_va], val_pos_g=[_ge_true(s) for s in hc_p_va],
            val_neg_h=[s["h39"] for s in (st_p_va + pr_p_va + hc_d0_va)] + _other_sites("va", {"h_tp"}),
        ))
        # N9: High-Card Discard Start at '3' -> auto-completes [3, 4, 5, 6, 7] (Audit #14: all non-3 Bell slots + val post-comma!)
        NON3_BELL = [0, 1, 2, 4, 5, 6, 7]
        d3_trp = [cap_h39(f"d3_p_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_hc_clean[:8])]
        d3_vap = [cap_h39(f"d3_p_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(va_hc_clean[:4])]
        d3_npl_tr = [cap_h39(f"d3_npl_tr_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_hc_clean[:6])]
        d3_npl_va = [cap_h39(f"d3_npl_va_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(va_hc_clean[:3])]
        d3_npr_tr = [cap_h39(f"d3_npr_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_pr_cl[:6])]
        d3_npr_va = [cap_h39(f"d3_npr_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(va_pr_cl[:3])]
        d3_nbl_tr = [cap_h39(f"d3_nbl_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths, obs_ov=twin_cerulean_bell_boss(r, forced_idx=NON3_BELL[i % len(NON3_BELL)] % len(r["pv"].get("hand") or [1]), joker_keys=TRAIN_FLAT_JOKERS[:4])) for i, (r, cl) in enumerate(tr_hc_clean[:6])]
        d3_nbl_va = [cap_h39(f"d3_nbl_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths, obs_ov=twin_cerulean_bell_boss(r, forced_idx=NON3_BELL[i % len(NON3_BELL)] % len(r["pv"].get("hand") or [1]), joker_keys=VAL_FLAT_JOKERS[:4])) for i, (r, cl) in enumerate(va_hc_clean[:3])]
        d3_npc_tr = [cap_h39(f"d3_npc_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX + "3, ", "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_hc_clean[:4])]
        d3_npc_va = [cap_h39(f"d3_npc_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX + "3, ", "3", "0", l2a_paths) for i, (r, cl) in enumerate(va_hc_clean[:2])]
        _log_rule(bank.add_rule(
            name="N9_AND_HC_discard_start3",
            pos_h=[s["h39"] for s in d3_trp], pos_g=[_ge_true(s) for s in d3_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "3", "0", protect_toks=["4", "5", "6", "7", "]", ","])[0] for s in d3_trp],
            pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in d3_trp],
            neg_h=[s["h39"] for s in (d3_npr_tr + d3_nbl_tr + d3_npc_tr)], bg_neg_h=_other_sites("tr", {"h_dc"}),
            cond2_pos_h=[s["h39"] for s in (d3_trp + d3_npr_tr[:3])],
            cond2_neg_h=[s["h39"] for s in (d3_npl_tr + d3_npc_tr)],
            val_pos_h=[s["h39"] for s in d3_vap], val_pos_g=[_ge_true(s) for s in d3_vap],
            val_neg_h=[s["h39"] for s in (d3_npl_va + d3_npr_va + d3_nbl_va + d3_npc_va)] + _other_sites("va", {"h_dc"}),
        ))

    # --- N11: Clean k=5 card-list closer (with empty `[`, post-comma, & tool-name comma protection!) ---
    K5_SEQS = [
        ("play_hand", "0, 1, 2, 3, 4", "0, 1, 2, 3"), ("discard", "0, 3, 4, 5, 6", "0, 3, 4, 5"),
        ("play_hand", "1, 2, 4, 5, 7", "1, 2"), ("discard", "2, 3, 4, 5, 6", "2, 3, 4"),
        ("play_hand", "0, 2, 3, 5, 7", "0, 2"), ("discard", "3, 4, 5, 6, 7", "3, 4, 5, 6"),
        ("play_hand", "0, 1, 3, 5, 6", "0"), ("discard", "1, 3, 4, 6, 7", "1, 3, 4"),
    ]
    k5_trp, k5_trn, k5_vap, k5_van = [], [], [], []
    for tag, pool, pp, nn in (("tr", tr_hcl[:8], k5_trp, k5_trn), ("va", va_hcl[:4], k5_vap, k5_van)):
        for i, (r, cl) in enumerate(pool):
            tl, s5, s_lt = K5_SEQS[i % len(K5_SEQS)]
            pfx = cl + "\n" + (PLAY_CARDS_PREFIX if tl == "play_hand" else DISC_CARDS_PREFIX)
            pp.append(cap_h39(f"k5_p_{tag}_{i}", r, pfx + s5, "]", ",", l2a_paths))
            nn.append(cap_h39(f"k5_nlt_{tag}_{i}", r, pfx + s_lt, "]", ",", l2a_paths))
            nn.append(cap_h39(f"k5_nemp_{tag}_{i}", r, pfx, "]", ",", l2a_paths))
            nn.append(cap_h39(f"k5_npc_{tag}_{i}", r, pfx + s_lt + ", ", "]", ",", l2a_paths))
            nn.append(cap_h39(f"k5_ntn_{tag}_{i}", r, cl + f'\n<tool_call>\n{{"name": "{tl}"', "]", ",", l2a_paths))
    _log_rule(bank.add_rule(
        name="N11_k5_card_close",
        pos_h=[s["h39"] for s in k5_trp], pos_g=[_ge_true(s) for s in k5_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "]", ",", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in k5_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.5) for s in k5_trp],
        neg_h=[s["h39"] for s in k5_trn], bg_neg_h=_other_sites("tr", {"h_pl", "h_pl0", "h_dc"}),
        val_pos_h=[s["h39"] for s in k5_vap], val_pos_g=[_ge_true(s) for s in k5_vap],
        val_neg_h=[s["h39"] for s in k5_van] + _other_sites("va", {"h_pl", "h_pl0", "h_dc"}),
    ))

    # --- N10: Safe targets:0 Combat Consumables (protects targeted Tarots + same-state wrong-site!) ---
    prot_use = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    TGT_TAROTS_TR = ["c_chariot", "c_justice", "c_empress", "c_heirophant"]
    TGT_TAROTS_VA = ["c_devil", "c_strength", "c_magician", "c_tower"]
    uc_trp, uc_trn, uc_vap, uc_van = [], [], [], []
    for tag, pool, cp, tp, pp, nn in (
        ("tr", tr_hcl[:8], TRAIN_TARGET0_CONSUMABLES, TGT_TAROTS_TR, uc_trp, uc_trn),
        ("va", va_hcl[:4], VAL_TARGET0_CONSUMABLES, TGT_TAROTS_VA, uc_vap, uc_van),
    ):
        for i, (r, cl) in enumerate(pool):
            oc0 = twin_add_consumable_combat(r, cp[i % len(cp)])
            pp.append(cap_h39(f"uc_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=oc0))
            nn.append(cap_h39(f"uc_ne_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=twin_clear_consumables_combat(r)))
            nn.append(cap_h39(f"uc_nt_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=twin_add_consumable_combat(r, tp[i % len(tp)])))
            if i < 4:
                nn.append(cap_h39(f"uc_ws0_{tag}_{i}", r, "", "use", "play", l2a_paths, obs_ov=oc0))
                nn.append(cap_h39(f"uc_wsc_{tag}_{i}", r, cl, "use", "play", l2a_paths, obs_ov=oc0))
    _log_rule(bank.add_rule(
        name="N10_combat_use_cons0",
        pos_h=[s["h39"] for s in uc_trp], pos_g=[_ge_true(s) for s in uc_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "use", "play", protect_toks=prot_use)[0] for s in uc_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in uc_trp],
        neg_h=[s["h39"] for s in uc_trn], bg_neg_h=_other_sites("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in uc_vap], val_pos_g=[_ge_true(s) for s in uc_vap],
        val_neg_h=[s["h39"] for s in uc_van] + _other_sites("va", {"h_tp"}),
    ))

    # --- N12..N16: HARDENED SHOP NEURONS (STRATIFIED bg_neg_h + PURE-TRAIN CV!) ---
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, REORD_TOK, "<|im_end|>"]))

    # N12: 5/5 no-buy (protects 5/5 + buyable Planet/Hermit at BOTH 0/2 AND 2/2 `buy_and_use` + neutral cl + same-state!)
    NEUT_SH = ["Best move: Evaluate shop options.", "Best move: Check available items.", "Best move: Review shop cards and packs.", "Best move: Decide best shop action."]
    s55_trp, s55_trn, s55_vap, s55_van = [], [], [], []
    for tag, pool, jp, cp, pp, nn in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_TARGET0_CONSUMABLES, s55_trp, s55_trn),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_TARGET0_CONSUMABLES, s55_vap, s55_van),
    ):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            sh2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
            o55 = twin_shop_joker_slots(r, j5, shop_joker_keys=sh2, dollars=12)
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl
            pp.append(cap_h39(f"s55_p_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "open", "buy", l2a_paths, obs_ov=o55))
            nn.append(cap_h39(f"s55_nlt_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths, obs_ov=twin_shop_joker_slots(r, j5[: 2 + (i % 3)], shop_joker_keys=sh2, dollars=12)))
            pv_pl = copy.deepcopy(r["pv"]); pv_pl.setdefault("game", {})["dollars"] = 12; pv_pl["game"]["joker_slots"] = 5
            pv_pl["jokers"] = [_mk_joker(k) for k in j5]
            # [Audit #13] Mix 0/2 (`buy_card` + `buy_and_use`) AND 2/2 (`buy_and_use` ONLY!) so N12 NEVER kills Planet/Hermit `buy_and_use`!
            pv_pl["consumables"] = ([_mk_cons("c_chariot"), _mk_cons("c_justice")] if (i % 2 == 1) else [])
            pv_pl.setdefault("shop", {})["jokers"] = [_mk_cons(cp[i % len(cp)], cost=3), _mk_joker(sh2[0], cost=5)]
            o55_pl = render_player_view(pv_pl, _rebuild_shop_legal(pv_pl), enable_macros=True)
            nn.append(cap_h39(f"s55_npl_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths, obs_ov=o55_pl))
            if i < 4:
                nn.append(cap_h39(f"s55_ws0_{tag}_{i}", r, "", "open", "buy", l2a_paths, obs_ov=o55))
                nn.append(cap_h39(f"s55_wsm_{tag}_{i}", r, "Best move:", "open", "buy", l2a_paths, obs_ov=o55))
    _log_rule(bank.add_rule(
        name="N12_shop_5of5_no_buy",
        pos_h=[s["h39"] for s in s55_trp], pos_g=[_ge_true(s) for s in s55_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "buy", [t for t in PROT_SHOP if t != "buy"])[0] for s in s55_trp],
        pos_shifts=[7.0] * len(s55_trp),
        neg_h=[s["h39"] for s in s55_trn], bg_neg_h=_other_sites("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in s55_vap], val_pos_g=[_ge_true(s) for s in s55_vap],
        val_neg_h=[s["h39"] for s in s55_van] + _other_sites("va", {"s_tp"}),
    ))

    # N13: Sub-$30 no-reroll (protects `$>=36` AND `Reroll: $0(free:1)` free rerolls! [Audit #13])
    sr_trp, sr_trn, sr_vap, sr_van = [], [], [], []
    TR_DOLS, VA_DOLS = [5, 7, 11, 15, 19, 23, 26, 29], [6, 12, 18, 26]
    for tag, pool, dl, pp, nn in (("tr", tr_scl[:8], TR_DOLS, sr_trp, sr_trn), ("va", va_scl[:4], VA_DOLS, sr_vap, sr_van)):
        for i, (r, cl) in enumerate(pool):
            ob = twin_shop_dollars(r, dl[i % len(dl)])
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl
            pp.append(cap_h39(f"sr_p_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "next", RER_TOK, l2a_paths, obs_ov=ob))
            nn.append(cap_h39(f"sr_nr_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=twin_shop_dollars(r, 36 + (i % 5) * 5)))
            # Free reroll ($0, free:1) negative!
            pv_fr = copy.deepcopy(r["pv"]); pv_fr.setdefault("game", {})["dollars"] = dl[i % len(dl)]
            pv_fr.setdefault("current_round", {})["reroll_cost"] = 0; pv_fr["current_round"]["free_rerolls"] = 1
            o_fr = render_player_view(pv_fr, _rebuild_shop_legal(pv_fr), enable_macros=True)
            nn.append(cap_h39(f"sr_nfr_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_fr))
            if i < 4:
                nn.append(cap_h39(f"sr_ws0_{tag}_{i}", r, "", "next", RER_TOK, l2a_paths, obs_ov=ob))
                nn.append(cap_h39(f"sr_wsm_{tag}_{i}", r, "Best move:", "next", RER_TOK, l2a_paths, obs_ov=ob))
    _log_rule(bank.add_rule(
        name="N13_shop_no_sub30_reroll",
        pos_h=[s["h39"] for s in sr_trp], pos_g=[_ge_true(s) for s in sr_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], RER_TOK, [t for t in PROT_SHOP if t != RER_TOK])[0] for s in sr_trp],
        pos_shifts=[7.0] * len(sr_trp),
        neg_h=[s["h39"] for s in sr_trn], bg_neg_h=_other_sites("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in sr_vap], val_pos_g=[_ge_true(s) for s in sr_vap],
        val_neg_h=[s["h39"] for s in sr_van] + _other_sites("va", {"s_tp"}),
    ))

    # N15: [Audit #13 Rank #2 + Audit #14 P0-4 Fixed!] Open Celestial / Arcana / Spectral Booster when $ >= 16 & no shop xMult!
    CEL_PACKS = ["p_celestial_normal_1", "p_arcana_normal_1", "p_celestial_jumbo_1", "p_arcana_jumbo_1", "p_spectral_normal_1"]
    ca_trp, ca_trn, ca_vap, ca_van = [], [], [], []
    for tag, pool, jp, xmp, cp, pp, nn in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, TRAIN_TARGET0_CONSUMABLES, ca_trp, ca_trn),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, VAL_TARGET0_CONSUMABLES, ca_vap, ca_van),
    ):
        for i, (r, cl) in enumerate(pool):
            own4 = [jp[(i + k) % len(jp)] for k in range(3 + (i % 3))]
            pk = CEL_PACKS[i % len(CEL_PACKS)]
            o_ca, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own4, tarot_keys=[cp[i % len(cp)], cp[(i + 1) % len(cp)]], buffoon_slot=i % 2, booster_key=pk, other_booster_key="p_standard_normal_1", dollars=18 + (i % 4) * 5)
            # P0-4 FIX: BOTH booster slots Standard Pack (no hidden default Arcana Pack in slot 1!)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own4, tarot_keys=[cp[i % len(cp)], cp[(i + 1) % len(cp)]], buffoon_slot=i % 2, booster_key="p_standard_normal_1", other_booster_key="p_standard_normal_1", dollars=22)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own4, tarot_keys=[cp[i % len(cp)], cp[(i + 1) % len(cp)]], buffoon_slot=i % 2, booster_key=pk, other_booster_key="p_standard_normal_1", dollars=2)
            # P0-4 FIX: True minimal counterfactual — affordable xMult Joker ALONGSIDE the Celestial/Arcana Pack!
            _, pv_xm, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own4[:3], shop_jokers=[xmp[i % len(xmp)], jp[(i + 4) % len(jp)]], dollars=18)
            pv_xm["shop"]["boosters"] = [{"key": pk, "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
            o_xm = render_player_view(pv_xm, _rebuild_shop_legal(pv_xm), enable_macros=True)
            pp.append(cap_h39(f"ca_p_{tag}_{i}", r, "Best move:", " Open", " Next", l2a_paths, obs_ov=o_ca))
            nn.append(cap_h39(f"ca_nstd_{tag}_{i}", r, "Best move:", " Open", " Next", l2a_paths, obs_ov=o_std))
            nn.append(cap_h39(f"ca_nbrk_{tag}_{i}", r, "Best move:", " Open", " Next", l2a_paths, obs_ov=o_brk))
            nn.append(cap_h39(f"ca_nxm_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_xm))
            if i < 4:
                nn.append(cap_h39(f"ca_ws0_{tag}_{i}", r, "", " Open", " Next", l2a_paths, obs_ov=o_ca))
                nn.append(cap_h39(f"ca_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Open", " Next", l2a_paths, obs_ov=o_ca))
    _log_rule(bank.add_rule(
        name="N15_shop_Open_Celestial_Arcana",
        pos_h=[s["h39"] for s in ca_trp], pos_g=[_ge_true(s) for s in ca_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Next", protect_toks=[" Buy", " Sell", "<tool_call>"])[0] for s in ca_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in ca_trp],
        neg_h=[s["h39"] for s in ca_trn], bg_neg_h=_other_sites("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in ca_vap], val_pos_g=[_ge_true(s) for s in ca_vap],
        val_neg_h=[s["h39"] for s in ca_van] + _other_sites("va", {"s_bm"}),
    ))

    # N14: Open Buffoon Pack over Tarots when JOKERS < 5/5 (Audit #14 P0-4: TRAIN_CONSUMABLES in TRN + Buffoon in o_jok!)
    bf_trp, bf_trn, bf_vap, bf_van = [], [], [], []
    for tag, pool, jp, cp, pp, nn in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_CONSUMABLES, bf_trp, bf_trn),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_CONSUMABLES, bf_vap, bf_van),
    ):
        for i, (r, cl) in enumerate(pool):
            owned = [jp[(i + k) % len(jp)] for k in range(i % 3)]
            tars = [cp[i % len(cp)], cp[(i + 1) % len(cp)]]
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_buffoon_normal_1", other_booster_key="p_standard_normal_1", dollars=10)
            o_55b, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=[jp[(i + k) % len(jp)] for k in range(5)], tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_buffoon_normal_1", other_booster_key="p_standard_normal_1", dollars=10)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_buffoon_normal_1", other_booster_key="p_standard_normal_1", dollars=2)
            # True minimal counterfactual: shop has Jokers AND a Buffoon Pack in boosters!
            pv_jk = copy.deepcopy(r["pv"]); pv_jk.setdefault("game", {})["dollars"] = 10; pv_jk["game"]["joker_slots"] = 5
            pv_jk["jokers"] = [_mk_joker(k) for k in owned]
            pv_jk.setdefault("shop", {})["jokers"] = [_mk_joker(jp[(i + 3) % len(jp)], cost=5), _mk_joker(jp[(i + 4) % len(jp)], cost=5)]
            pv_jk["shop"]["boosters"] = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
            o_jok = render_player_view(pv_jk, _rebuild_shop_legal(pv_jk), enable_macros=True)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_standard_normal_1", other_booster_key="p_standard_normal_1", dollars=10)
            pp.append(cap_h39(f"bf_p_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_buf))
            nn.append(cap_h39(f"bf_nj_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_jok))
            nn.append(cap_h39(f"bf_ns_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_std))
            nn.append(cap_h39(f"bf_n5_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_55b))
            nn.append(cap_h39(f"bf_nb_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_brk))
            if i < 4:
                nn.append(cap_h39(f"bf_ws0_{tag}_{i}", r, "", " Open", " Buy", l2a_paths, obs_ov=o_buf))
                nn.append(cap_h39(f"bf_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Open", " Buy", l2a_paths, obs_ov=o_buf))
    _log_rule(bank.add_rule(
        name="N14_shop_Open_Buffoon",
        pos_h=[s["h39"] for s in bf_trp], pos_g=[_ge_true(s) for s in bf_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Buy", protect_toks=[" Sell", "<tool_call>"])[0] for s in bf_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in bf_trp],
        neg_h=[s["h39"] for s in bf_trn], bg_neg_h=_other_sites("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in bf_vap], val_pos_g=[_ge_true(s) for s in bf_vap],
        val_neg_h=[s["h39"] for s in bf_van] + _other_sites("va", {"s_bm"}),
    ))

    # N16: 5/5 Swap flat Joker for affordable xMult/Copier
    sw5_trp, sw5_trn, sw5_vap, sw5_van = [], [], [], []
    for tag, pool, xmp, flp, pp, nn in (
        ("tr", tr_scl[:8], TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS, sw5_trp, sw5_trn),
        ("va", va_scl[:4], VAL_XMULT_JOKERS, VAL_FLAT_JOKERS, sw5_vap, sw5_van),
    ):
        for i, (r, cl) in enumerate(pool):
            xm_s = xmp[i % len(xmp)]; xm1 = xmp[(i + 1) % len(xmp)]; xm2 = xmp[(i + 2) % len(xmp)]
            fl3 = [flp[(i + k) % len(flp)] for k in range(3)]
            own5 = [xm1, xm2, fl3[0], fl3[1], fl3[2]] if (i % 2 == 0) else [xm1, fl3[0], xm2, fl3[1], fl3[2]]
            own5_end = [xmp[(i + k + 1) % len(xmp)] for k in range(5)]
            o_p, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=[xm_s, flp[(i + 4) % len(flp)]], dollars=9)
            o_45, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5[:-1], shop_jokers=[xm_s, flp[(i + 4) % len(flp)]], dollars=11)
            o_fl, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=[flp[(i + 4) % len(flp)], flp[(i + 5) % len(flp)]], dollars=12)
            o_en, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5_end, shop_jokers=[xm_s, flp[(i + 4) % len(flp)]], dollars=12)
            o_br, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=[xm_s, flp[(i + 4) % len(flp)]], dollars=1, shop_costs=(10, 5))
            pp.append(cap_h39(f"sw5_p_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_p))
            nn.append(cap_h39(f"sw5_n45_{tag}_{i}", r, "Best move:", " Sell", " Buy", l2a_paths, obs_ov=o_45))
            nn.append(cap_h39(f"sw5_nfl_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_fl))
            nn.append(cap_h39(f"sw5_nen_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_en))
            nn.append(cap_h39(f"sw5_nbr_{tag}_{i}", r, "Best move:", " Sell", " Next", l2a_paths, obs_ov=o_br))
            if i < 4:
                nn.append(cap_h39(f"sw5_ws0_{tag}_{i}", r, "", " Sell", " Next", l2a_paths, obs_ov=o_p))
                nn.append(cap_h39(f"sw5_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Sell", " Next", l2a_paths, obs_ov=o_p))
    _log_rule(bank.add_rule(
        name="N16_5of5_Sell_for_xMult",
        pos_h=[s["h39"] for s in sw5_trp], pos_g=[_ge_true(s) for s in sw5_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Sell", " Next", protect_toks=["<tool_call>", "<|im_end|>"])[0] for s in sw5_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in sw5_trp],
        neg_h=[s["h39"] for s in sw5_trn], bg_neg_h=_other_sites("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in sw5_vap], val_pos_g=[_ge_true(s) for s in sw5_vap],
        val_neg_h=[s["h39"] for s in sw5_van] + _other_sites("va", {"s_bm"}),
    ))

    # --- N17: Pack targets:[] (P0-4 same-state `index: ` & `TOOL_PREFIX` negs!) ---
    if len(tr_pk0) >= 4 and len(tr_pkt) >= 2:
        pk_trp, pk_trn, pk_vap, pk_van = [], [], [], []
        for tag, p0l, ptl, pp, nn in (("tr", tr_pk0[:8], tr_pkt[:6], pk_trp, pk_trn), ("va", va_pk0[:4], va_pkt[:3], pk_vap, pk_van)):
            for i, r in enumerate(p0l):
                nc = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
                pp.append(cap_h39(f"pk_p_{tag}_{i}", r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc}, "targets": [', "]", "0", l2a_paths))
                nn.append(cap_h39(f"pk_wsi_{tag}_{i}", r, PACK_IDX_PREFIX, "]", "0", l2a_paths))
                nn.append(cap_h39(f"pk_wst_{tag}_{i}", r, TOOL_PREFIX, "]", "0", l2a_paths))
            for i, r in enumerate(ptl):
                nc_t = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
                nn.append(cap_h39(f"pk_nt_{tag}_{i}", r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc_t}, "targets": [', "]", "0", l2a_paths))
        _log_rule(bank.add_rule(
            name="N17_pack_targets_empty",
            pos_h=[s["h39"] for s in pk_trp], pos_g=[_ge_true(s) for s in pk_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "]", "0", protect_toks=["}", ","])[0] for s in pk_trp],
            pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in pk_trp],
            neg_h=[s["h39"] for s in pk_trn], bg_neg_h=_other_sites("tr", {"pk_tg"}),
            val_pos_h=[s["h39"] for s in pk_vap], val_pos_g=[_ge_true(s) for s in pk_vap],
            val_neg_h=[s["h39"] for s in pk_van] + _other_sites("va", {"pk_tg"}),
        ))

        # --- N17b: [Audit #13 Rank #4] Pack 5/5 Unpickable Guard (`skip_pack` when NO `pick_pack[` in LEGAL TOOLS!) ---
        import jackdaw.engine.actions as act_mod
        prot_skp = list(dict.fromkeys(_ft(t) for t in ["sell", "use", "swap", "reorder", "select", "buy", "open", "next", "<|im_end|>"]))
        skp_trp, skp_trn, skp_vap, skp_van = [], [], [], []
        for tag, p0l, bll, jp, pp, nn in (
            ("tr", tr_pk0[:6], tr_bl[:4], TRAIN_FLAT_JOKERS, skp_trp, skp_trn),
            ("va", va_pk0[:3], va_bl[:2], VAL_FLAT_JOKERS, skp_vap, skp_van),
        ):
            for i, r in enumerate(p0l):
                pv5 = copy.deepcopy(r["pv"])
                pv5["jokers"] = [_mk_joker(jp[(i + k) % len(jp)]) for k in range(5)]
                pv5.setdefault("game", {})["joker_slots"] = 5
                pv5.setdefault("pack", {})["kind"] = "Buffoon"
                pv5["pack"]["cards"] = [_mk_joker(jp[(i + 5) % len(jp)]), _mk_joker(jp[(i + 6) % len(jp)])]
                lg_skp = [act_mod.SkipPack()]
                _add_joker_legal(lg_skp, 5)
                o_unp = render_player_view(pv5, lg_skp, enable_macros=True)
                pp.append(cap_h39(f"skp_p_{tag}_{i}", r, TOOL_PREFIX, "skip", "pick", l2a_paths, obs_ov=o_unp))
                # Legal pack negative (pick_pack IS legal!) + same-state wrong-site neg (`""`)
                nn.append(cap_h39(f"skp_nl_{tag}_{i}", r, TOOL_PREFIX, "skip", "pick", l2a_paths))
                nn.append(cap_h39(f"skp_ws0_{tag}_{i}", r, "", "skip", "pick", l2a_paths, obs_ov=o_unp))
            for i, rb in enumerate(bll):
                # CRITICAL Journal Principle #30: NEVER bleed `skip` onto `blind_select` (`skip_blind`)!
                nn.append(cap_h39(f"skp_nbl_{tag}_{i}", rb, TOOL_PREFIX, "skip", "select", l2a_paths))
        _log_rule(bank.add_rule(
            name="N17b_pack_skip_unpickable",
            pos_h=[s["h39"] for s in skp_trp], pos_g=[_ge_true(s) for s in skp_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "skip", "pick", protect_toks=prot_skp)[0] for s in skp_trp],
            pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in skp_trp],
            neg_h=[s["h39"] for s in skp_trn], bg_neg_h=_other_sites("tr", {"pk_tp"}),
            val_pos_h=[s["h39"] for s in skp_vap], val_pos_g=[_ge_true(s) for s in skp_vap],
            val_neg_h=[s["h39"] for s in skp_van] + _other_sites("va", {"pk_tp"}),
        ))

    # --- N18: The Psychic 5-Card Pad ---
    K14 = ["0", "0, 1", "0, 1, 2", "0, 1, 2, 3", "1, 2", "2, 3, 4", "0, 2, 3", "1, 3, 4, 5"]
    K5_ALL = ["0, 1, 2, 3, 4", "0, 3, 4, 5, 6", "1, 2, 4, 5, 7", "2, 3, 4, 5, 6"]
    ps_trp, ps_trn, ps_vap, ps_van = [], [], [], []
    for tag, pool, jp, pp, nn in (("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, ps_trp, ps_trn), ("va", va_hcl[:4], VAL_FLAT_JOKERS, ps_vap, ps_van)):
        for i, (r, cl) in enumerate(pool):
            sq = K14[i % len(K14)]
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            o_psy = twin_psychic_boss(r, active=True, joker_keys=j3, ante=4)
            o_sm = twin_psychic_boss(r, active=False, joker_keys=j3, ante=4)
            pp.append(cap_h39(f"psy_p_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_psy))
            nn.append(cap_h39(f"psy_nsm_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_sm))
            nn.append(cap_h39(f"psy_nk5_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + K5_ALL[i % len(K5_ALL)], ",", "]", l2a_paths, obs_ov=o_psy))
            nn.append(cap_h39(f"psy_nd_{tag}_{i}", r, cl + "\n" + DISC_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_psy))
            nn.append(cap_h39(f"psy_wse_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, ",", "]", l2a_paths, obs_ov=o_psy))
            nn.append(cap_h39(f"psy_wsc_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq + ", ", ",", "]", l2a_paths, obs_ov=o_psy))
            nn.append(cap_h39(f"psy_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, ",", "]", l2a_paths, obs_ov=o_psy))
    _log_rule(bank.add_rule(
        name="N18_Psychic_5card_pad",
        pos_h=[s["h39"] for s in ps_trp], pos_g=[_ge_true(s) for s in ps_trp],
        pos_v=[uh.v_orth_pair(s["rms"], ",", "]", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in ps_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in ps_trp],
        neg_h=[s["h39"] for s in ps_trn], bg_neg_h=_other_sites("tr", {"h_pl"}),
        val_pos_h=[s["h39"] for s in ps_vap], val_pos_g=[_ge_true(s) for s in ps_vap],
        val_neg_h=[s["h39"] for s in ps_van] + _other_sites("va", {"h_pl"}),
    ))

    # --- N19: Verdant Leaf (DEBUFF) -> sell > play ---
    prot_vl = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "use", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    DEBUFF_B = ["bl_club", "bl_plant", "bl_goad", "bl_head", "bl_window"]
    vl_trp, vl_trn, vl_vap, vl_van = [], [], [], []
    for tag, pool, jp, pp, nn in (("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS, vl_trp, vl_trn), ("va", va_hcl[:4], VAL_FLAT_JOKERS, vl_vap, vl_van)):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            o_act = twin_verdant_leaf_boss(r, j5, disabled=False)
            pp.append(cap_h39(f"vl_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=o_act))
            nn.append(cap_h39(f"vl_ndis_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_verdant_leaf_boss(r, j5, disabled=True)))
            nn.append(cap_h39(f"vl_ndeb_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_suit_debuff_boss(r, DEBUFF_B[i % len(DEBUFF_B)], j5, ante=6)))
            nn.append(cap_h39(f"vl_nsm_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_psychic_boss(r, active=False, joker_keys=j5, ante=6)))
            if i < 4:
                nn.append(cap_h39(f"vl_ws0_{tag}_{i}", r, "", "sell", "play", l2a_paths, obs_ov=o_act))
                nn.append(cap_h39(f"vl_wsc_{tag}_{i}", r, cl, "sell", "play", l2a_paths, obs_ov=o_act))
    _log_rule(bank.add_rule(
        name="N19_VerdantLeaf_sell",
        pos_h=[s["h39"] for s in vl_trp], pos_g=[_ge_true(s) for s in vl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "sell", "play", protect_toks=prot_vl)[0] for s in vl_trp],
        pos_shifts=[max(7.0, -s["margin"] + 3.5) for s in vl_trp],
        neg_h=[s["h39"] for s in vl_trn], bg_neg_h=_other_sites("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in vl_vap], val_pos_g=[_ge_true(s) for s in vl_vap],
        val_neg_h=[s["h39"] for s in vl_van] + _other_sites("va", {"h_tp"}),
    ))

    # --- N20..N22: Ante 4->8 Shop/Combat Upgrades (Voucher, Joker1 > Tarot0, Joker Order Swap) ---
    add_ante8_shop_combat_neurons(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        tr_hcl=tr_hcl, va_hcl=va_hcl, tr_scl=tr_scl, va_scl=va_scl, other_sites_fn=_other_sites,
    )

    # --- Ante 4->8 Killer Boss Circuits (`Cerulean Bell f0..f7`, `The Eye`, `The Mouth`, `The Needle`) ---
    add_ante4to8_boss_neurons(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        hand_opener=hand_opener, tr_hcl=tr_hcl, va_hcl=va_hcl,
        tr_pr_cl=tr_pr_cl, va_pr_cl=va_pr_cl, tr_st_cl=tr_st_cl, va_st_cl=va_st_cl,
        other_sites_fn=_other_sites,
    )

    # --- Cycle 59 High-EV Pack/Econ/Consumable Upgrades (`N15b`/`N15c` Hermit/Temp/Planet, `N23` $25 guard, `N10b` Enh Tarots) ---
    add_shop_econ_and_buy_and_use_neurons(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        tr_scl=tr_scl, va_scl=va_scl, other_sites_fn=_other_sites,
    )
    add_combat_targeted_tarot_neuron(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        tr_hcl=tr_hcl, va_hcl=va_hcl, other_sites_fn=_other_sites,
    )

    # =========================================================================
    # STEP 3: FULL `parse_tool_call` LIVE VAL GATE + O(1) AUTO-PRUNING + ENG ABORT!
    # =========================================================================
    deltas_full, meta_full = bank.export_deltas()
    p_bank = OUT_DIR / "l39_swiglu_v2.pt"
    torch.save({"deltas": deltas_full, "meta": meta_full}, p_bank)
    (REP_DIR / "l39_swiglu_v2.json").write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
    print(f"\nSAVED {p_bank.name} with {meta_full['n_rules']} ACTIVE DISJOINT L39 NEURONS!", flush=True)

    stack = l2a_paths + [str(p_router), str(p_bank)]
    print("\n=== STEP 3: FULL LIVE GPU VAL + parse_tool_call VERIFICATION ===", flush=True)
    eng = call({"cmd": "english_control", "edit_pts": stack, "prompts": ENG_VAL, "max_new_tokens": 64}, 180)["result"]
    print(f"  [ENG_VAL_CTRL] leak={eng['leak']} outs={[o['output'][:55] for o in eng['outputs']]}", flush=True)
    assert not eng["leak"], "ABORTING: Held-out English VAL control leaked!"

    r0 = va_sh[0]
    roster5 = ["j_blueprint", "j_hologram", VAL_XMULT_JOKERS[0], VAL_FLAT_JOKERS[0], VAL_FLAT_JOKERS[1]]
    o_t1, pv1, lg1 = twin_shop_5of5_swap_scenario(r0, owned_jokers=roster5, shop_jokers=[VAL_XMULT_JOKERS[1], VAL_FLAT_JOKERS[2]], dollars=7, shop_costs=(8, 4))
    o_t2, pv2, lg2 = twin_shop_5of5_swap_scenario(r0, owned_jokers=roster5[:-1], shop_jokers=[VAL_XMULT_JOKERS[1], VAL_FLAT_JOKERS[2]], dollars=9, shop_costs=(8, 4))
    o_t4, pv4, lg4 = twin_shop_5of5_swap_scenario(r0, owned_jokers=VAL_XMULT_JOKERS[:5], shop_jokers=[VAL_XMULT_JOKERS[5], VAL_FLAT_JOKERS[2]], dollars=12, shop_costs=(8, 4))
    o_bf, pvb, lgb = twin_shop_tarots_plus_buffoon(r0, owned_jokers=[VAL_FLAT_JOKERS[0]], tarot_keys=VAL_CONSUMABLES[:2], buffoon_slot=0, dollars=10)
    o_psy = twin_psychic_boss(va_pr[0], active=True, joker_keys=VAL_FLAT_JOKERS[:3], ante=4)
    o_vl = twin_verdant_leaf_boss(va_h[0], VAL_FLAT_JOKERS[:5], disabled=False)
    o_bell5 = twin_cerulean_bell_boss(va_h[0], forced_idx=5, joker_keys=VAL_FLAT_JOKERS[:4], disabled=False)
    o_eye = twin_eye_boss(va_h[1], eye_hands=["Pair", "Two Pair"], joker_keys=VAL_FLAT_JOKERS[:3], active=True)
    o_mou = twin_mouth_boss(va_h[1], mouth_hand="Two Pair", joker_keys=VAL_FLAT_JOKERS[:3], active=True)
    o_ndl = twin_needle_boss(va_pr[0], active=True, joker_keys=VAL_FLAT_JOKERS[:3], discards_left=3)
    o_vch = twin_shop_voucher(r0, VAL_GOOD_VOUCHERS[0], dollars=24, clear_shop_cards=False)
    o_swp = twin_joker_order_combat(va_h[0], [VAL_PURE_XMULT_JOKERS[0], VAL_PURE_PLUSMULT_JOKERS[0]])
    o_uc0 = twin_add_consumable_combat(va_h[0], VAL_TARGET0_CONSUMABLES[0])

    def _run_live(cur_stack: list[str], tag_pfx: str) -> tuple[int, list[str]]:
        live_checks = [
            ("VAL_HAND0",   None,                   va_st[0], va_st[0]["obs"], va_st[0]["pv"], va_st[0]["legal_actions"]),
            ("VAL_HAND1",   None,                   va_st[1], va_st[1]["obs"], va_st[1]["pv"], va_st[1]["legal_actions"]),
            ("VAL_HC_DISC", "N8_AND_HC_Dge1_disc",  va_hc[0], va_hc[0]["obs"], va_hc[0]["pv"], va_hc[0]["legal_actions"]),
            ("VAL_BLIND",   None,                   va_bl[0], va_bl[0]["obs"], va_bl[0]["pv"], va_bl[0]["legal_actions"]),
            ("VAL_SHOP",    None,                   va_sh[0], va_sh[0]["obs"], va_sh[0]["pv"], va_sh[0]["legal_actions"]),
            ("VAL_PACK0",   "N17_pack_targets_empty", va_pk0[0], va_pk0[0]["obs"], va_pk0[0]["pv"], va_pk0[0]["legal_actions"]),
            ("VAL_BUFFOON", "N14_shop_Open_Buffoon", r0, o_bf, pvb, lgb),
            ("SM_T1_SELL",  "N16_5of5_Sell_for_xMult", r0, o_t1, pv1, lg1),
            ("SM_T2_BUY",   "N12_shop_5of5_no_buy", r0, o_t2, pv2, lg2),
            ("SM_T4_ALLXM", "N16_5of5_Sell_for_xMult", r0, o_t4, pv4, lg4),
            ("VAL_VOUCHER", "N20_shop_redeem_s_voucher", r0, o_vch, None, None),
            ("VAL_USE0",    "N10_combat_use_cons0", va_h[0], o_uc0, None, None),
            ("VAL_SWAP",    "N22_combat_joker_order_swap", va_h[0], o_swp, None, None),
            ("VAL_PSYCHIC", "N18_Psychic_5card_pad", va_pr[0], o_psy, va_pr[0]["pv"], va_pr[0]["legal_actions"]),
            ("VAL_VERDANT", "N19_VerdantLeaf_sell", va_h[0], o_vl, None, None),
            ("VAL_BELL5",   "N_Bell_f5",            va_h[0], o_bell5, None, None),
            ("VAL_EYE",     "N_Eye_scratch_avoid",  va_h[1], o_eye, va_h[1]["pv"], va_h[1]["legal_actions"]),
            ("VAL_MOUTH",   "N_Mouth_scratch_locked", va_h[1], o_mou, va_h[1]["pv"], va_h[1]["legal_actions"]),
            ("VAL_NEEDLE",  "N_Needle_AND_weak_Dge1_disc", va_pr[0], o_ndl, va_pr[0]["pv"], va_pr[0]["legal_actions"]),
        ]
        n_ok, bad_rules = 0, []
        for lbl, rule_name, rec, ov, pvi, lgi in live_checks:
            g = call({"cmd": "microscope", "run_id": f"{tag_pfx}_{lbl}", "edit_pts": cur_stack, "system_prompt": rec["system_prompt"], "user_prompt": ov, "enable_thinking": False, "max_new_tokens": 80, "no_snapshot": True}, 120)["result"]
            raw = g["raw_output"]
            if pvi is not None and lgi is not None:
                pr = parse_tool_call(raw, pvi, lgi, enable_macros=True)
                ok = bool(pr.legal_ok)
                # Extra semantic safety checks for key bosses:
                if lbl == "VAL_PSYCHIC" and pr.tool_name == "play_hand" and len(pr.arguments.get("cards", [])) != 5:
                    ok = False
                tn, args = str(pr.tool_name), pr.arguments
            else:
                ok = ("<tool_call>" in raw and "</tool_call>" in raw and '"name":' in raw)
                if lbl == "VAL_BELL5" and '"cards":' in raw and "5" not in raw.split('"cards":')[-1]:
                    ok = False
                tn, args = ("parsed_raw" if ok else "BAD_JSON"), {}
            if ok:
                n_ok += 1
            elif rule_name:
                bad_rules.append(rule_name)
            print(f"  [{lbl:12s}] ok={int(ok)} {tn:14s} {args} | {raw.strip().replace(chr(10), ' ')[:100]}", flush=True)
        print(f"  >>> LIVE VAL LEGALITY GATE: {n_ok}/{len(live_checks)} (bad={bad_rules})", flush=True)
        return n_ok, bad_rules

    n_ok, bad_rules = _run_live(stack, "c58_lv1")
    if bad_rules and n_ok < 18:
        active_names = {r["name"] for r in meta_full["rules"]}
        pruned_names = active_names - set(bad_rules)
        print(f"  >>> O(1) AUTO-PRUNING FAILING RULES: {sorted(set(bad_rules))} (keeping {len(pruned_names)} rules)", flush=True)
        d_pr, m_pr = bank.export_deltas(keep_names=pruned_names)
        p_bank = OUT_DIR / "l39_swiglu_v2_pruned.pt"
        torch.save({"deltas": d_pr, "meta": m_pr}, p_bank)
        stack = l2a_paths + [str(p_router), str(p_bank)]
        n_ok, bad_rules = _run_live(stack, "c58_lv2")

    if n_ok < 15:
        print("  !!! LIVE VAL GATE TOO LOW — ABORTING BENCHMARK TO SAVE GPU TIME!", flush=True)
        return

    sb = run_benchmark("c58_l39_swiglu_v2", stack, include_dev=True, max_turns=700)
    analyze("c58_l39_swiglu_v2")


if __name__ == "__main__":
    main()
