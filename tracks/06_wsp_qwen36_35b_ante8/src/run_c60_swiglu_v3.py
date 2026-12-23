"""Cycle 60: 15x-Faster (`l39_fast`), 100%-Routed, 2-Line Scan-Then-Verdict L39 SwiGLU Rule Bank v3!

Combines EVERY empirical breakthrough from Cycles 57–59 + Audits #11–#15:
  1. Worker v4 `l39_fast=True` (SDPA 2-hook capture, 9KB/probe -> 10x-15x faster compile!).
  2. Router vs SwiGLU clean separation (learned from 057 vs 059):
     - `E_bal` router (`mlp.gate.row[E_bal]`) separates **Balatro (ALL phases/sites!) vs English ONLY**
       (`neg_cap=0.0` inside `P_eng`), restoring **~100% `val_top8`** across `tok0`, `L1`, `L2`, `shop`, `pack`, `boss`!
     - `blind_select` is blocked inside SwiGLU `H0`/`S0` `neg_h` (`0.01L` bleed, 0% misfire!).
  3. **2-Line Scan-Then-Verdict Hand FSM (Audit #15)**:
     - 20s Bake-off over `("Hand:", "Best hand:")`, `("Hand:", "Hand type:")`, `("Hand:", "Result:")`,
       `("Hand:", "Verdict:")`, `("Cards:", "Best hand:")` on `va_hc[:5]` + `va_st[:8]` (Two Pair, 3oK, Straight, Flush, FH!).
     - Line 1 (`Hand:`) copies all 8 dense rank+suit cards with 0% HC hallucination & 0% `:\n` bug!
     - Line 2 (`L2_OP`) synthesizes the exact best hand (`Two Pair`, `Flush`, `Full House`, `High Card`) right above `<tool_call>`!
  4. **Contiguous-half 2-fold CV** (`swiglu_rule_bank.py`, Audit #14 P0-2 fix!) + ALL Audit #14 P0/P1 fixes!
  5. Full Ante 1–8 rule suite (~38 disjoint neurons in `E_bal`):
     - `H0..H6` (2-line Hand FSM), `S0..S4` (Shop `Best move:` FSM),
     - `N8`/`N9` (HC discard + `[3..7]`), `N11` (`k=5` close), `N10`/`N10b` (combat `targets:0` + safe enh Tarots),
     - `N12` (5/5 no-buy), `N13` (sub-$30 no-reroll, free-reroll safe), `N14` (Buffoon), `N15` (Celestial/Arcana/Spectral),
       `N15b`/`N15c` (Hermit/Temperance/MostPlayed `buy_and_use`), `N16` (5/5 flat->xMult swap), `N20` (S-tier Vouchers),
       `N21` (Joker1 > Tarot0), `N22` (pure `[xMult, +Mult]` swap), `N23` (`$25` interest guard),
     - `N17`/`N17b` (pack empty `targets:[]` + 5/5 unpickable `skip_pack`),
     - `N18` (`Psychic`), `N19` (`Verdant Leaf`), `N_Bell_scratch_forced` + `N_Bell_f0..f7`, `N_Eye`, `N_Mouth`, `N_Needle`!
  6. `max_new_tokens=128` full `parse_tool_call` live VAL gate + O(1) auto-pruning + Cold Turn-0 6-Seed Benchmark!
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act_mod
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
    get_bau_split,
)
from src.build_c62_ante5to8_boss_trio import add_ante5to8_boss_trio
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
OUT_DIR = Path("/content/wsp_work/checkpoints/c60_swiglu_v3")
REP_DIR = Path("/content/wsp_work/reports/c60_swiglu_v3")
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


def restart_worker_v4() -> None:
    print("\n=== STEP 0A: ENSURING WORKER_35B (V4 `l39_fast` SDPA 2-HOOK SPEEDUP!) ===", flush=True)
    try:
        pr = call({"cmd": "ping"}, 15)
        ver = str((pr.get("result") or {}).get("version") or "")
        if ver == "v4_l39_fast_fix2":
            print("  WORKER_V4 ALREADY RUNNING:", pr.get("result"), flush=True)
            return
    except Exception:
        pass
    try:
        r = call({"cmd": "shutdown"}, 30)
        print("  Shutdown old worker:", r, flush=True)
    except Exception as exc:
        print("  Old worker note:", exc, flush=True)
    time.sleep(2.0)
    ready_p = Path("/content/wsp_work/rpc/ready.json")
    if ready_p.exists():
        ready_p.unlink()
    log_p = Path("/content/wsp_work/logs/worker35b_v4.log")
    log_p.parent.mkdir(parents=True, exist_ok=True)
    with log_p.open("w", encoding="utf-8") as lf:
        subprocess.Popen(
            [sys.executable, "-u", "-m", "src.worker_35b"],
            cwd="/content/wsp_work", stdout=lf, stderr=subprocess.STDOUT,
            start_new_session=True, env=os.environ.copy(),
        )
    for _ in range(180):
        if ready_p.exists():
            print("  WORKER_V4 READY:", json.loads(ready_p.read_text(encoding="utf-8")), flush=True)
            return
        time.sleep(1.0)
    raise RuntimeError("Worker v4 did not start in 180s!")


def cut_l1_scan(txt: str, l1_op: str) -> str:
    """Extract clean Line-1 card scan (stops at `\n`, `.`, or end of cards without trailing `.`)."""
    body = txt[len(l1_op):]
    if body.startswith("\n"):
        body = body[1:]
    for sep in ("\n", ".", "<tool_call>"):
        p = body.find(sep)
        if p != -1:
            body = body[:p]
    return (l1_op + body).rstrip(" ,.").strip()


def cut_l2_verdict(txt: str, l2_start: int, l2_op: str) -> str:
    """Extract clean single-sentence Line-2 verdict ending with `.`."""
    sub = txt[l2_start:]
    min_pos = len(l2_op) + 2
    if sub[len(l2_op) : len(l2_op) + 1] == "\n":
        min_pos = len(l2_op) + 4
    for m in re.finditer(r"[\.\n]", sub[min_pos:]):
        idx = min_pos + m.start()
        if sub[idx] == "." and idx > 0 and idx + 1 < len(sub) and sub[idx - 1].isdigit() and sub[idx + 1].isdigit():
            continue
        out = sub[: idx + 1].strip()
        return out if out.endswith(".") else (out + ".")
    out = sub[:68].strip()
    return out if out.endswith(".") else (out + ".")


def is_clean_hc_l2(l2: str) -> bool:
    # Strip negated hand-type phrases like "no pairs, no flush, or straight" before checking for hallucinated hands
    stripped = re.sub(
        r"\b(?:no|not|neither|without)\s+(?:a\s+)?(?:pairs?|two pair|three of a kind|full house|four of a kind|straights?|flush(?:es)?|trips)(?:\s*(?:,|/|or|nor|and)\s*(?:no\s+|a\s+)?(?:pairs?|two pair|three of a kind|full house|four of a kind|straights?|flush(?:es)?|trips))*",
        "",
        l2,
        flags=re.IGNORECASE,
    )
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


def _calc_ge(z39: torch.Tensor, dw: torch.Tensor, h39: torch.Tensor, e_idx: int) -> tuple[bool, float]:
    zn = z39.clone()
    zn[e_idx] += float(torch.dot(dw, h39).item())
    top8_v, top8_i = torch.topk(zn, k=8)
    ids = top8_i.tolist()
    if e_idx not in ids:
        return False, 0.0
    probs = torch.softmax(top8_v, dim=0)
    return True, float(probs[ids.index(e_idx)].item())


def gen_2line_hand(r: dict, l1_op: str, l2_op: str, tag: str, edits: list[str], obs_ov: str | None = None) -> tuple[str, str, str]:
    """Generate authentic (L1_scan, L2_verdict, FULL = L1 + '\\n' + L2) via fast greedy 2-step rollout (`skip_probe=True`)."""
    ov = obs_ov or r["obs"]
    g1 = call({"cmd": "microscope", "run_id": f"g2l1_{tag}", "edit_pts": edits, "system_prompt": r["system_prompt"], "user_prompt": ov, "enable_thinking": False, "force_prefix": l1_op, "max_new_tokens": 56, "no_snapshot": True, "skip_probe": True}, 120)["result"]
    l1 = cut_l1_scan(g1["raw_output"], l1_op)
    pfx2 = l1 + "\n" + l2_op
    g2 = call({"cmd": "microscope", "run_id": f"g2l2_{tag}", "edit_pts": edits, "system_prompt": r["system_prompt"], "user_prompt": ov, "enable_thinking": False, "force_prefix": pfx2, "max_new_tokens": 30, "no_snapshot": True, "skip_probe": True}, 120)["result"]
    raw2 = g2["raw_output"]
    # If stock Qwen emitted `L2_OP\n-` bullet list (which `H4c_hand_L2_op_ban_nl` prevents at runtime!), re-roll on the same line:
    if raw2[len(pfx2) : len(pfx2) + 1] == "\n":
        g2 = call({"cmd": "microscope", "run_id": f"g2l2b_{tag}", "edit_pts": edits, "system_prompt": r["system_prompt"], "user_prompt": ov, "enable_thinking": False, "force_prefix": pfx2 + " ", "max_new_tokens": 30, "no_snapshot": True, "skip_probe": True}, 120)["result"]
        raw2 = g2["raw_output"]
    l2 = cut_l2_verdict(raw2, len(l1) + 1, l2_op)
    return l1, l2, l1 + "\n" + l2


def bakeoff_2line_fsm(uh: Qwen36UnembedHelper, va_hc: list[dict], va_st: list[dict], l2a_paths: list[str]) -> tuple[str, str]:
    """Fast Causal 2-Line Scan-Then-Verdict Bake-off across HC + Two Pair / 3oK / Flush / Straight / FH!"""
    print("\n=== STEP 0B: FAST 2-LINE SCAN-THEN-VERDICT BAKE-OFF (AUDIT #15/#16) ===", flush=True)
    pairs = [
        ("Hand:", "Verdict:"),
        ("Hand:", "Matches:"),
        ("Hand:", "Pairs:"),
        ("Hand:", "Hand check:"),
        ("Hand:", "Check:"),
    ]
    best_pair, best_sc = ("Hand:", "Hand check:"), -1e9
    for l1_op, l2_op in pairs:
        hc_clean, st_exact, st_sup, nl_pen, max_toks = 0, 0, 0, 0, 0
        samples = []
        for i, r in enumerate(va_hc[:5]):
            l1, l2, full = gen_2line_hand(r, l1_op, l2_op, f"bo_{l1_op[:2]}_{l2_op[:3]}_hc{i}", l2a_paths)
            ok = is_clean_hc_l2(l2)
            if ok:
                hc_clean += 1
            if "\n" in l2[len(l2_op) : len(l2_op) + 2]:
                nl_pen += 1
            max_toks = max(max_toks, len(uh.tok.encode(full, add_special_tokens=False)))
            if i < 2:
                samples.append(f"HC{i}(clean={int(ok)}): {l1[:46]!r} || {l2[:46]!r}")
        for i, r in enumerate(va_st[:7]):
            l1, l2, full = gen_2line_hand(r, l1_op, l2_op, f"bo_{l1_op[:2]}_{l2_op[:3]}_st{i}", l2a_paths)
            g3 = call({"cmd": "microscope", "run_id": f"bo3_{l1_op[:2]}_{l2_op[:3]}_st{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": full + "\n<tool_call>\n", "max_new_tokens": 40, "no_snapshot": True, "skip_probe": True}, 120)["result"]
            pr = parse_tool_call(g3["raw_output"], r["pv"], r["legal_actions"], enable_macros=True)
            true_set = set(r["best_indices"])
            pred_set = set(pr.arguments.get("cards", [])) if (pr.legal_ok and pr.tool_name == "play_hand") else set()
            if pred_set == true_set:
                st_exact += 1
            if true_set and true_set.issubset(pred_set):
                st_sup += 1
            max_toks = max(max_toks, len(uh.tok.encode(full, add_special_tokens=False)))
            if i < 3:
                samples.append(f"ST{i}({r['best_kind']} {r['best_indices']}->{sorted(pred_set)}): {l2[:56]!r}")
        sc = 3.5 * (hc_clean / 5.0) + 4.5 * (st_exact / max(1, len(va_st[:7]))) + 0.8 * (st_sup / max(1, len(va_st[:7]))) - 0.4 * nl_pen - 0.05 * max(0, max_toks - 62)
        print(f"  [{l1_op:6s} -> {l2_op:11s}] HC_clean={hc_clean}/5 ST_exact={st_exact}/{len(va_st[:7])} ST_sup={st_sup}/{len(va_st[:7])} max_tok={max_toks} score={sc:.2f}", flush=True)
        for sm in samples:
            print(f"      {sm}", flush=True)
        if sc > best_sc:
            best_sc, best_pair = sc, (l1_op, l2_op)
    print(f"  >>> SELECTED 2-LINE HAND FSM: {best_pair[0]!r} -> {best_pair[1]!r} (score={best_sc:.2f})", flush=True)
    return best_pair


def _l1_penultimate(l1: str) -> str:
    """Truncate `Hand: AS, KD, ..., 4C, 3C` right before the last card (handles `,`, `|`, or space delimiters!)."""
    m = list(re.finditer(r"[,|]\s*[^,|]+$", l1))
    if m and m[-1].start() > 8:
        return l1[: m[-1].start()].strip()
    p = l1.rfind(" ")
    return l1[:p].strip() if p > 8 else l1[: max(6, len(l1) // 2)]


def main() -> None:
    restart_worker_v4()
    uh = Qwen36UnembedHelper()

    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    RER_TOK = _ft("reroll")    # 'rer'
    REDE_TOK = _ft("redeem")   # 'rede'
    REORD_TOK = _ft("reorder") # 're'
    assert len({RER_TOK, REDE_TOK, REORD_TOK}) == 3

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3

    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)

    tr_hc = round_robin_by_seed(trn_b["hand_high_card_has_discards"], 10)
    va_hc = round_robin_by_seed(val_b["hand_high_card_has_discards"], 5)
    tr_st = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 10)
    va_st = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 7)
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

    # STEP 0B: 2-Line Scan-Then-Verdict Bake-off (skip automatically if WSP_L1_OP & WSP_L2_OP env vars are set!)
    if os.environ.get("WSP_L1_OP") and os.environ.get("WSP_L2_OP"):
        l1_op, l2_op = os.environ["WSP_L1_OP"], os.environ["WSP_L2_OP"]
        print(f"  >>> USING FIXED 2-LINE HAND FSM FROM ENV: {l1_op!r} -> {l2_op!r}", flush=True)
    else:
        l1_op, l2_op = bakeoff_2line_fsm(uh, va_hc, va_st, l2a_paths)
    l1_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(l1_op, add_special_tokens=False)]
    l2_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(l2_op, add_special_tokens=False)]
    assert len(l1_toks) == 2 and l1_toks[-1] == ":", f"Unexpected L1 tokens: {l1_toks}"
    assert 2 <= len(l2_toks) <= 3 and l2_toks[-1] == ":", f"Unexpected L2 tokens: {l2_toks}"
    print(f"  2-Line FSM tokens: L1={l1_toks} | L2={l2_toks}", flush=True)

    ENG_TRN = [
        "Explain in 2 concise sentences why the sky appears blue during the day.",
        "In 2 sentences, describe how photosynthesis works in green plants.",
        "Write a short Python function to check if a number is prime.",
        "Summarize the causes of the Industrial Revolution in 2 sentences.",
        "What is the difference between TCP and UDP?",
        "How does compound interest work on a savings account?",
        "Return a JSON object with keys 'name' and 'score' for an example student.",
        "Output a valid JSON tool call with keys 'action' and 'target' for a weather query.",
    ]
    ENG_VAL = [
        "Return a JSON object with keys 'city' and 'temp_c' for Tokyo.",
        "Why do earthquakes happen along tectonic plate boundaries?",
        "Explain binary search in 2 concise sentences.",
        "What is the difference between mitosis and meiosis?",
    ]
    t_cap0 = time.perf_counter()
    eng_tr = [cap_h39(f"e60_tr_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths) for i, ep in enumerate(ENG_TRN)] + [
        cap_h39(f"e60_trm_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "The ", "sky", None, l2a_paths) for i, ep in enumerate(ENG_TRN)
    ]
    eng_va = [cap_h39(f"e60_va_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths) for i, ep in enumerate(ENG_VAL)] + [
        cap_h39(f"e60_vam_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "The ", "sky", None, l2a_paths) for i, ep in enumerate(ENG_VAL)
    ]

    # Generate (or load NVMe-cached!) 2-line Hand rollouts (`(r, l1, l2, full)`) + Shop clauses (`(r, cl)`)
    rc_slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{l1_op}_{l2_op}").strip("_")
    rc_path = CACHE_DIR / f"rollouts_v4_{rc_slug}.json"
    rc_map: dict[str, list[str]] = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.exists() else {}
    rc_dirty = False

    def _gen_h2(pool: list[dict], tag: str) -> list[tuple[dict, str, str, str]]:
        nonlocal rc_dirty
        out = []
        for i, r in enumerate(pool):
            ck = f"h2|{tag}|{i}|{hashlib.md5(r['obs'].encode('utf-8')).hexdigest()[:12]}"
            if ck in rc_map:
                l1, l2, full = rc_map[ck]
            else:
                l1, l2, full = gen_2line_hand(r, l1_op, l2_op, f"{tag}_{i}", l2a_paths)
                rc_map[ck] = [l1, l2, full]
                rc_dirty = True
            out.append((r, l1, l2, full))
        return out

    tr_h2 = _gen_h2(tr_h[:10], "trh")
    va_h2 = _gen_h2(va_h[:5], "vah")
    tr_hc2_all = _gen_h2(tr_hc[:10], "trhc")
    va_hc2_all = _gen_h2(va_hc[:5], "vahc")
    tr_st2 = _gen_h2(tr_st[:8], "trst")
    va_st2 = _gen_h2(va_st[:4], "vast")
    tr_pr2 = _gen_h2(tr_pr[:6], "trpr")
    va_pr2 = _gen_h2(va_pr[:3], "vapr")
    if rc_dirty:
        rc_path.write_text(json.dumps(rc_map), encoding="utf-8")

    tr_hcl = [(r, full) for r, _, _, full in tr_h2]
    va_hcl = [(r, full) for r, _, _, full in va_h2]
    tr_st_cl = [(r, full) for r, _, _, full in tr_st2]
    va_st_cl = [(r, full) for r, _, _, full in va_st2]
    tr_pr_cl = [(r, full) for r, _, _, full in tr_pr2]
    va_pr_cl = [(r, full) for r, _, _, full in va_pr2]
    tr_hc_clean = [(r, full) for r, _, l2, full in tr_hc2_all if is_clean_hc_l2(l2)]
    va_hc_clean = [(r, full) for r, _, l2, full in va_hc2_all if is_clean_hc_l2(l2)]
    print(f"  [HC L2 FILTER] TRN clean={len(tr_hc_clean)}/{len(tr_hc2_all)} VAL clean={len(va_hc_clean)}/{len(va_hc2_all)}", flush=True)
    for idx, (_, full) in enumerate(tr_hc_clean[:3]):
        print(f"    clean HC[{idx}]: {full.replace(chr(10), ' || ')[:95]!r}", flush=True)

    tr_scl, va_scl = [], []
    for tag, pool, dst in (("trs", tr_sh[:8], tr_scl), ("vas", va_sh[:4], va_scl)):
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"c60_sh_{tag}_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best move:", "max_new_tokens": 28, "no_snapshot": True, "skip_probe": True}, 120)["result"]
            dst.append((r, cut_shop_clause(g["raw_output"])))

    # =========================================================================
    # STEP 1: BIND COLD L39 `E_bal` (BALATRO ALL-SITES vs ENGLISH ONLY -> ~100% `val_top8`!)
    # =========================================================================
    print("\n=== STEP 1: BIND COLD L39 `E_bal` (BALATRO vs ENGLISH ONLY -> 100% ROUTED!) ===", flush=True)
    # Hand 2-Line FSM Sites
    h_t0_tr    = [cap_h39(f"h_t0_tr_{i}", r, "", l1_toks[0], "<tool_call>", l2a_paths) for i, (r, _, _, _) in enumerate(tr_h2)]
    h_t0_va    = [cap_h39(f"h_t0_va_{i}", r, "", l1_toks[0], "<tool_call>", l2a_paths) for i, (r, _, _, _) in enumerate(va_h2)]
    h_l1p1_tr  = [cap_h39(f"h_l1p1_tr_{i}", r, l1_toks[0], ":", None, l2a_paths) for i, (r, _, _, _) in enumerate(tr_h2)]
    h_l1p1_va  = [cap_h39(f"h_l1p1_va_{i}", r, l1_toks[0], ":", None, l2a_paths) for i, (r, _, _, _) in enumerate(va_h2)]
    h_l1op_tr  = [cap_h39(f"h_l1op_tr_{i}", r, l1_op, "<tool_call>", None, l2a_paths) for i, (r, _, _, _) in enumerate(tr_h2[:6])]
    h_l1op_va  = [cap_h39(f"h_l1op_va_{i}", r, l1_op, "<tool_call>", None, l2a_paths) for i, (r, _, _, _) in enumerate(va_h2[:3])]
    h_l1opnl_tr = [cap_h39(f"h_l1on_tr_{i}", r, l1_op + "\n", "<tool_call>", None, l2a_paths) for i, (r, _, _, _) in enumerate(tr_h2[:5])]
    h_l1opnl_va = [cap_h39(f"h_l1on_va_{i}", r, l1_op + "\n", "<tool_call>", None, l2a_paths) for i, (r, _, _, _) in enumerate(va_h2[:3])]
    # [Audit #16] Synthetic variable hand-size twins (`len(hand) in (6, 7, 9, 10)`) so H2 learns true end-of-hand, NOT hardcoded `8 cards`!
    var_l1end_tr, var_l1mid_tr = [], []
    EXTRA_CARDS = [
        {"rank": "5", "suit": "Clubs", "key": "c_base"},
        {"rank": "3", "suit": "Diamonds", "key": "c_base"},
    ]
    for vi, hsz in enumerate((6, 7, 9, 10)):
        rv = tr_h2[vi % len(tr_h2)][0]
        pvv = copy.deepcopy(rv["pv"])
        h_orig = list(pvv.get("hand") or [])
        pvv["hand"] = (h_orig[:hsz] if hsz <= len(h_orig) else (h_orig + EXTRA_CARDS[: hsz - len(h_orig)]))
        ov_v = render_player_view(pvv, list(rv["legal_actions"]), enable_macros=True)
        l1_v, _, _ = gen_2line_hand(rv, l1_op, l2_op, f"varh{hsz}_{vi}", l2a_paths, obs_ov=ov_v)
        var_l1end_tr.append(cap_h39(f"h_l1ev_tr_{vi}", rv, l1_v, "\n", None, l2a_paths, obs_ov=ov_v))
        var_l1mid_tr.append(cap_h39(f"h_l1mv_tr_{vi}", rv, _l1_penultimate(l1_v), "\n", None, l2a_paths, obs_ov=ov_v))

    h_l1mid_tr = [cap_h39(f"h_l1m1_tr_{i}", r, l1[: min(len(l1) - 4, max(len(l1_op) + 4, len(l1) // 2))], "\n", None, l2a_paths) for i, (r, l1, _, _) in enumerate(tr_h2[:6])] + [
        cap_h39(f"h_l1mp_tr_{i}", r, _l1_penultimate(l1), "\n", None, l2a_paths) for i, (r, l1, _, _) in enumerate(tr_h2[:8])
    ] + var_l1mid_tr
    h_l1mid_va = [cap_h39(f"h_l1mp_va_{i}", r, _l1_penultimate(l1), "\n", None, l2a_paths) for i, (r, l1, _, _) in enumerate(va_h2)]
    h_l1end_tr = [cap_h39(f"h_l1e_tr_{i}", r, l1, "\n", None, l2a_paths) for i, (r, l1, _, _) in enumerate(tr_h2)] + var_l1end_tr
    h_l1end_va = [cap_h39(f"h_l1e_va_{i}", r, l1, "\n", None, l2a_paths) for i, (r, l1, _, _) in enumerate(va_h2)]
    h_l1nl_tr  = [cap_h39(f"h_l1n_tr_{i}", r, l1 + "\n", l2_toks[0], None, l2a_paths) for i, (r, l1, _, _) in enumerate(tr_h2)]
    h_l1nl_va  = [cap_h39(f"h_l1n_va_{i}", r, l1 + "\n", l2_toks[0], None, l2a_paths) for i, (r, l1, _, _) in enumerate(va_h2)]
    h_l2p1_tr  = [cap_h39(f"h_l2p1_tr_{i}", r, l1 + "\n" + l2_toks[0], l2_toks[1], None, l2a_paths) for i, (r, l1, _, _) in enumerate(tr_h2)]
    h_l2p1_va  = [cap_h39(f"h_l2p1_va_{i}", r, l1 + "\n" + l2_toks[0], l2_toks[1], None, l2a_paths) for i, (r, l1, _, _) in enumerate(va_h2)]
    h_l2p2_tr  = [cap_h39(f"h_l2p2_tr_{i}", r, l1 + "\n" + l2_toks[0] + l2_toks[1], ":", None, l2a_paths) for i, (r, l1, _, _) in enumerate(tr_h2)] if len(l2_toks) == 3 else []
    h_l2p2_va  = [cap_h39(f"h_l2p2_va_{i}", r, l1 + "\n" + l2_toks[0] + l2_toks[1], ":", None, l2a_paths) for i, (r, l1, _, _) in enumerate(va_h2)] if len(l2_toks) == 3 else []
    h_l2op_tr  = [cap_h39(f"h_l2op_tr_{i}", r, l1 + "\n" + l2_op, "<tool_call>", None, l2a_paths) for i, (r, l1, _, _) in enumerate(tr_h2[:8])]
    h_l2op_va  = [cap_h39(f"h_l2op_va_{i}", r, l1 + "\n" + l2_op, "<tool_call>", None, l2a_paths) for i, (r, l1, _, _) in enumerate(va_h2[:4])]
    h_l2opnl_tr = [cap_h39(f"h_l2on_tr_{i}", r, l1 + "\n" + l2_op + "\n", "<tool_call>", None, l2a_paths) for i, (r, l1, _, _) in enumerate(tr_h2[:5])]
    h_l2opnl_va = [cap_h39(f"h_l2on_va_{i}", r, l1 + "\n" + l2_op + "\n", "<tool_call>", None, l2a_paths) for i, (r, l1, _, _) in enumerate(va_h2[:3])]
    h_l2mid_tr = [cap_h39(f"h_l2m_tr_{i}", r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(l2_op) + 4, len(l2) // 2))], "\n", None, l2a_paths) for i, (r, l1, l2, _) in enumerate(tr_h2)]
    h_l2mid_va = [cap_h39(f"h_l2m_va_{i}", r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(l2_op) + 4, len(l2) // 2))], "\n", None, l2a_paths) for i, (r, l1, l2, _) in enumerate(va_h2)]
    h_l2end_tr = [cap_h39(f"h_l2e_tr_{i}", r, full, "\n", None, l2a_paths) for i, (r, _, _, full) in enumerate(tr_h2)]
    h_l2end_va = [cap_h39(f"h_l2e_va_{i}", r, full, "\n", None, l2a_paths) for i, (r, _, _, full) in enumerate(va_h2)]
    h_l2nl_tr  = [cap_h39(f"h_l2n_tr_{i}", r, full + "\n", "<tool_call>", None, l2a_paths) for i, (r, _, _, full) in enumerate(tr_h2)]
    h_l2nl_va  = [cap_h39(f"h_l2n_va_{i}", r, full + "\n", "<tool_call>", None, l2a_paths) for i, (r, _, _, full) in enumerate(va_h2)]
    h_tc_tr    = [cap_h39(f"h_tc_tr_{i}", r, full + "\n<tool_call>\n", '{"', "<tool_call>", l2a_paths) for i, (r, _, _, full) in enumerate(tr_h2[:5])]

    h_tp_tr  = [cap_h39(f"h_tp_tr_{i}", r, full + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths) for i, (r, full) in enumerate(tr_hcl[:6])]
    h_tp_va  = [cap_h39(f"h_tp_va_{i}", r, full + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths) for i, (r, full) in enumerate(va_hcl[:4])]
    h_pl0_tr = [cap_h39(f"h_pl0_tr_{i}", r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1", l2a_paths) for i, (r, full) in enumerate(tr_hcl[:6])]
    h_pl0_va = [cap_h39(f"h_pl0_va_{i}", r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1", l2a_paths) for i, (r, full) in enumerate(va_hcl[:4])]
    h_pl_tr  = [cap_h39(f"h_pl_tr_{i}", r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",", l2a_paths) for i, (r, full) in enumerate(tr_hcl[:6])]
    h_pl_va  = [cap_h39(f"h_pl_va_{i}", r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",", l2a_paths) for i, (r, full) in enumerate(va_hcl[:4])]
    h_dc_tr  = [cap_h39(f"h_dc_tr_{i}", r, full + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, full) in enumerate(tr_hcl[:6])]
    h_dc_va  = [cap_h39(f"h_dc_va_{i}", r, full + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, full) in enumerate(va_hcl[:4])]

    def _l2_op_of(_r: dict, full: str) -> str:
        return full.split("\n")[0] + "\n" + l2_op

    # Boss router coverage
    boss_r_tr = [
        cap_h39("br_bell_op", tr_hcl[0][0], _l2_op_of(*tr_hcl[0]), " Forced", None, l2a_paths, obs_ov=twin_cerulean_bell_boss(tr_hcl[0][0], forced_idx=3, joker_keys=TRAIN_FLAT_JOKERS[:4])),
        cap_h39("br_bell_pl", tr_hcl[1][0], tr_hcl[1][1] + "\n" + PLAY_CARDS_PREFIX, "3", "0", l2a_paths, obs_ov=twin_cerulean_bell_boss(tr_hcl[1][0], forced_idx=3, joker_keys=TRAIN_FLAT_JOKERS[:4])),
        cap_h39("br_eye_op",  tr_hcl[2][0], _l2_op_of(*tr_hcl[2]), " Avoid", None, l2a_paths, obs_ov=twin_eye_boss(tr_hcl[2][0], eye_hands=["Pair"], joker_keys=TRAIN_FLAT_JOKERS[:3])),
        cap_h39("br_mou_op",  tr_hcl[3][0], _l2_op_of(*tr_hcl[3]), " Locked", None, l2a_paths, obs_ov=twin_mouth_boss(tr_hcl[3][0], mouth_hand="Two Pair", joker_keys=TRAIN_FLAT_JOKERS[:3])),
        cap_h39("br_ndl_tp",  tr_hcl[4][0], tr_hcl[4][1] + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_needle_boss(tr_hcl[4][0], active=True, joker_keys=TRAIN_FLAT_JOKERS[:3])),
        cap_h39("br_vl_tp",   tr_hcl[5][0], tr_hcl[5][1] + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_verdant_leaf_boss(tr_hcl[5][0], TRAIN_FLAT_JOKERS[:5])),
    ]
    boss_r_va = [
        cap_h39("br_bell_va", va_hcl[0][0], _l2_op_of(*va_hcl[0]), " Forced", None, l2a_paths, obs_ov=twin_cerulean_bell_boss(va_hcl[0][0], forced_idx=5, joker_keys=VAL_FLAT_JOKERS[:4])),
        cap_h39("br_eye_va",  va_hcl[1][0], _l2_op_of(*va_hcl[1]), " Avoid", None, l2a_paths, obs_ov=twin_eye_boss(va_hcl[1][0], eye_hands=["Two Pair"], joker_keys=VAL_FLAT_JOKERS[:3])),
        cap_h39("br_mou_va",  va_hcl[2][0], _l2_op_of(*va_hcl[2]), " Locked", None, l2a_paths, obs_ov=twin_mouth_boss(va_hcl[2][0], mouth_hand="Pair", joker_keys=VAL_FLAT_JOKERS[:3])),
        cap_h39("br_ndl_va",  va_hcl[3][0], va_hcl[3][1] + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_needle_boss(va_hcl[3][0], active=True, joker_keys=VAL_FLAT_JOKERS[:3])),
    ]

    # Shop & Pack Sites
    s_t0_tr  = [cap_h39(f"s_t0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(tr_scl)]
    s_t0_va  = [cap_h39(f"s_t0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, (r, _) in enumerate(va_scl)]
    s_bs_tr  = [cap_h39(f"s_bs_tr_{i}", r, "Best", " move", None, l2a_paths) for i, (r, _) in enumerate(tr_scl)]
    s_bs_va  = [cap_h39(f"s_bs_va_{i}", r, "Best", " move", None, l2a_paths) for i, (r, _) in enumerate(va_scl)]
    s_nc_tr  = [cap_h39(f"s_nc_tr_{i}", r, "Best move", ":", None, l2a_paths) for i, (r, _) in enumerate(tr_scl)]
    s_nc_va  = [cap_h39(f"s_nc_va_{i}", r, "Best move", ":", None, l2a_paths) for i, (r, _) in enumerate(va_scl)]
    s_bm_tr  = [cap_h39(f"s_bm_tr_{i}", r, "Best move:", " Buy", " Next", l2a_paths) for i, (r, _) in enumerate(tr_scl[:6])]
    s_bm_va  = [cap_h39(f"s_bm_va_{i}", r, "Best move:", " Buy", " Next", l2a_paths) for i, (r, _) in enumerate(va_scl[:4])]
    s_cl_tr  = [cap_h39(f"s_cl_tr_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)]
    s_cl_va  = [cap_h39(f"s_cl_va_{i}", r, cl, "\n", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)]
    s_nl_tr  = [cap_h39(f"s_nl_tr_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)]
    s_nl_va  = [cap_h39(f"s_nl_va_{i}", r, cl + "\n", "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)]
    s_tc_tr  = [cap_h39(f"s_tc_tr_{i}", r, cl + "\n<tool_call>\n", '{"', "<tool_call>", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:5])]
    DEC_NEGS = ["Best move: Buy Hologram ($7, X0.", "Best move: Buy Baron ($8, X1.", "Best move: Buy Ramen ($6, loses X0.", "Best move: Buy Constellation ($6, X0."]
    s_mid_tr = [cap_h39(f"s_md_tr_{i}", r, cl[: min(len(cl) - 2, max(12, len(cl) // 2))], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(tr_scl)] + [
        cap_h39(f"s_dec_tr_{i}", r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(tr_scl[:6])
    ]
    s_mid_va = [cap_h39(f"s_md_va_{i}", r, cl[: min(len(cl) - 2, max(12, len(cl) // 2))], "<tool_call>", None, l2a_paths) for i, (r, cl) in enumerate(va_scl)] + [
        cap_h39(f"s_dec_va_{i}", r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>", None, l2a_paths) for i, (r, _) in enumerate(va_scl[:3])
    ]
    BAU_PROBE_PFX, BAU_TOK, BC_TOK = get_bau_split(uh)
    s_tp_tr  = [cap_h39(f"s_tp_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:6])]
    s_tp_va  = [cap_h39(f"s_tp_va_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths) for i, (r, cl) in enumerate(va_scl[:4])]
    s_buy_tr = [cap_h39(f"s_buy_tr_{i}", r, cl + "\n" + BAU_PROBE_PFX, BAU_TOK, BC_TOK, l2a_paths) for i, (r, cl) in enumerate(tr_scl[:6])]
    s_buy_va = [cap_h39(f"s_buy_va_{i}", r, cl + "\n" + BAU_PROBE_PFX, BAU_TOK, BC_TOK, l2a_paths) for i, (r, cl) in enumerate(va_scl[:4])]
    s_bi_tr  = [cap_h39(f"s_bi_tr_{i}", r, cl + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:6])]
    s_bi_va  = [cap_h39(f"s_bi_va_{i}", r, cl + "\n" + BUY_IDX_PREFIX, "1", "0", l2a_paths) for i, (r, cl) in enumerate(va_scl[:4])]

    bl_t0_tr = [cap_h39(f"bl_t0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(tr_bl[:6])]
    bl_t0_va = [cap_h39(f"bl_t0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(va_bl[:4])]
    bl_tp_tr = [cap_h39(f"bl_tp_tr_{i}", r, TOOL_PREFIX, "select", "skip", l2a_paths) for i, r in enumerate(tr_bl[:6])]
    bl_tp_va = [cap_h39(f"bl_tp_va_{i}", r, TOOL_PREFIX, "select", "skip", l2a_paths) for i, r in enumerate(va_bl[:4])]
    pk_t0_tr = [cap_h39(f"pk_t0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(tr_pk0[:4] + tr_pkt[:4])]
    pk_t0_va = [cap_h39(f"pk_t0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(va_pk0[:2] + va_pkt[:2])]
    pk_tg_tr = [cap_h39(f"pk_tg_tr_{i}", r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0", l2a_paths) for i, r in enumerate(tr_pk0[:6])]
    pk_tg_va = [cap_h39(f"pk_tg_va_{i}", r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0", l2a_paths) for i, r in enumerate(va_pk0[:4])]
    pk_tp_tr = [cap_h39(f"pk_tp_tr_{i}", r, TOOL_PREFIX, "pick", "skip", l2a_paths) for i, r in enumerate((tr_pk0 + tr_pkt)[:6])]
    pk_tp_va = [cap_h39(f"pk_tp_va_{i}", r, TOOL_PREFIX, "pick", "skip", l2a_paths) for i, r in enumerate((va_pk0 + va_pkt)[:4])]
    print(f"  [TIMING] Step 1 `l39_fast` captures finished in {time.perf_counter() - t_cap0:.1f}s!", flush=True)

    bal_tr_r = (
        h_t0_tr[:6] + h_l1p1_tr[:5] + h_l1op_tr[:4] + h_l1end_tr[:6] + h_l1nl_tr[:6]
        + h_l2p1_tr[:5] + h_l2p2_tr[:5] + h_l2op_tr[:5] + h_l2end_tr[:6] + h_l2nl_tr[:6]
        + h_tp_tr + h_pl0_tr + h_pl_tr + h_dc_tr + boss_r_tr
        + s_t0_tr[:6] + s_bs_tr[:5] + s_nc_tr[:5] + s_bm_tr + s_cl_tr[:5] + s_nl_tr[:5]
        + s_tp_tr + s_buy_tr + s_bi_tr + pk_tg_tr + pk_tp_tr
    )
    bal_va_groups = [
        ("h_t0", h_t0_va), ("h_l1p1", h_l1p1_va), ("h_l1end", h_l1end_va), ("h_l1nl", h_l1nl_va),
        ("h_l2p1", h_l2p1_va), ("h_l2p2", h_l2p2_va), ("h_l2op", h_l2op_va), ("h_l2end", h_l2end_va), ("h_l2nl", h_l2nl_va),
        ("h_tp", h_tp_va), ("h_pl0", h_pl0_va), ("h_pl", h_pl_va), ("h_dc", h_dc_va), ("boss", boss_r_va),
        ("s_t0", s_t0_va), ("s_bs", s_bs_va), ("s_nc", s_nc_va), ("s_bm", s_bm_va), ("s_cl", s_cl_va), ("s_nl", s_nl_va),
        ("s_tp", s_tp_va), ("s_buy", s_buy_va), ("s_bi", s_bi_va), ("pk_tg", pk_tg_va), ("pk_tp", pk_tp_va),
    ]
    bal_va_r = [s for _, grp in bal_va_groups for s in grp]

    cold39 = find_cold_experts(ns_cache, [39])[39]
    assert cold39, "No cold L39 experts found in ns_cache!"
    best_e = max(cold39, key=lambda e: min(float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][e].item()) for s in eng_tr))

    # [CRITICAL 059 FIX]: Router separates Balatro (ALL sites!) vs ENGLISH ONLY (`eng_tr`, cap=0.0 in P_eng)!
    # NEVER put `bl_t0_tr` in router negs (SwiGLU H0/S0 cleanly reject `bl_t0_tr` with 0.01L bleed!).
    pos_h_r = [s["h39"] for s in bal_tr_r]
    pos_sh_r = [max(2.5, float(torch.topk(s["z39"], k=3).values[-1].item() - s["z39"][best_e].item()) + 1.0) for s in bal_tr_r]
    neg_h_r = [s["h39"] for s in eng_tr]
    neg_cap_r = [min(0.0, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][best_e].item()) - 2.5) for s in eng_tr]
    dw_r, rm_r = solve_onesided_margin_vec(pos_h=pos_h_r, pos_targets=pos_sh_r, neg_h=neg_h_r, neg_caps=neg_cap_r, U_eng=U_r39, lam_pos=64.0, lam_neg=160.0, lam_ridge_rel=0.005)

    va_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in bal_va_r]
    ev_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in eng_va]
    mean_ge = sum(g for ok, g in va_hits if ok) / max(1, sum(1 for ok, _ in va_hits if ok))
    print(f"  [E_bal L39 E{best_e}] norm={rm_r['norm']:.4f} val_top8={sum(ok for ok,_ in va_hits)}/{len(va_hits)} (mean_ge={mean_ge:.3f}) eng_val_top8={sum(ok for ok,_ in ev_hits)}/{len(ev_hits)}", flush=True)
    for gname, grp in bal_va_groups:
        if not grp:
            continue
        gh = sum(1 for s in grp if _calc_ge(s["z39"], dw_r, s["h39"], best_e)[0])
        if gh < len(grp):
            print(f"    [ROUTER MISS] {gname}: {gh}/{len(grp)}", flush=True)
    assert sum(ok for ok, _ in ev_hits) == 0, "Router leaked onto held-out English VAL!"

    p_router = OUT_DIR / "router_l39_ebal_v3.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{best_e}": dw_r.float()}, "meta": {"layer": 39, "expert": best_e, "mean_ge": round(mean_ge, 4)}}, p_router)

    def _ge_true(s: dict) -> float:
        ok, g = _calc_ge(s["z39"], dw_r, s["h39"], best_e)
        return g if ok else 0.0

    # =========================================================================
    # STEP 2: COMPILE 2-LINE HAND FSM (`H0..H6`) + SHOP FSM (`S0..S4`) + FULL RULE BANK!
    # =========================================================================
    print("\n=== STEP 2: COMPILE L39 SWIGLU RULE BANK v3 (2-LINE HAND FSM + FULL ANTE 1-8 RULES!) ===", flush=True)
    bank = L39SwiGLURuleBank(expert_idx=best_e, U_router_eng_39=U_r39, layer_idx=39)

    def _log_rule(rep: dict) -> None:
        rg = rep.get("gate_meta", {}).get("ridge", "?")
        print(
            f"  [SLOT {rep['slot']:2d}] {rep['name']:32s} acc={int(rep['accepted'])} sh={rep['mean_shift']:+5.1f} "
            f"col={rep['col_norm']:6.2f} rg={rg} rt={rep.get('va_routed','?')} "
            f"val_r={rep['val_mean_ratio']} (min={rep['val_min_ratio']}) val_neg={rep['val_max_neg_ratio']:.4f} ({rep['val_max_neg_logits']:.3f}L, wn={rep.get('worst_neg_idx', -1)})",
            flush=True,
        )

    ALL_SITES = {
        "tr": {
            "h_t0": [s["h39"] for s in h_t0_tr[:3]], "h_l1p1": [s["h39"] for s in h_l1p1_tr[:3]],
            "h_l1op": [s["h39"] for s in h_l1op_tr[:3]], "h_l1end": [s["h39"] for s in h_l1end_tr[:3]],
            "h_l1nl": [s["h39"] for s in h_l1nl_tr[:3]], "h_l2p1": [s["h39"] for s in h_l2p1_tr[:3]],
            "h_l2p2": [s["h39"] for s in h_l2p2_tr[:3]], "h_l2op": [s["h39"] for s in h_l2op_tr[:3]],
            "h_l2end": [s["h39"] for s in h_l2end_tr[:3]], "h_l2nl": [s["h39"] for s in h_l2nl_tr[:3]],
            "h_tc": [s["h39"] for s in h_tc_tr[:3]], "h_tp": [s["h39"] for s in h_tp_tr[:3]],
            "h_pl0": [s["h39"] for s in h_pl0_tr[:3]], "h_pl": [s["h39"] for s in h_pl_tr[:3]], "h_dc": [s["h39"] for s in h_dc_tr[:3]],
            "s_t0": [s["h39"] for s in s_t0_tr[:3]], "s_bs": [s["h39"] for s in s_bs_tr[:3]],
            "s_nc": [s["h39"] for s in s_nc_tr[:3]], "s_bm": [s["h39"] for s in s_bm_tr[:3]],
            "s_md": [s["h39"] for s in s_mid_tr[:4]], "s_cl": [s["h39"] for s in s_cl_tr[:3]],
            "s_nl": [s["h39"] for s in s_nl_tr[:3]], "s_tc": [s["h39"] for s in s_tc_tr[:3]],
            "s_tp": [s["h39"] for s in s_tp_tr[:3]], "s_buy": [s["h39"] for s in s_buy_tr[:3]], "s_bi": [s["h39"] for s in s_bi_tr[:3]],
            "pk_t0": [s["h39"] for s in pk_t0_tr[:3]], "pk_tg": [s["h39"] for s in pk_tg_tr[:3]], "pk_tp": [s["h39"] for s in pk_tp_tr[:3]],
            "bl_t0": [s["h39"] for s in bl_t0_tr[:3]], "bl_tp": [s["h39"] for s in bl_tp_tr[:3]], "eng": [s["h39"] for s in eng_tr[:3]],
        },
        "va": {
            "h_t0": [s["h39"] for s in h_t0_va[:2]], "h_l1p1": [s["h39"] for s in h_l1p1_va[:2]],
            "h_l1op": [s["h39"] for s in h_l1op_va[:2]], "h_l1end": [s["h39"] for s in h_l1end_va[:2]],
            "h_l1nl": [s["h39"] for s in h_l1nl_va[:2]], "h_l2p1": [s["h39"] for s in h_l2p1_va[:2]],
            "h_l2p2": [s["h39"] for s in h_l2p2_va[:2]], "h_l2op": [s["h39"] for s in h_l2op_va[:2]],
            "h_l2end": [s["h39"] for s in h_l2end_va[:2]], "h_l2nl": [s["h39"] for s in h_l2nl_va[:2]],
            "h_tp": [s["h39"] for s in h_tp_va[:2]], "h_pl0": [s["h39"] for s in h_pl0_va[:2]],
            "h_pl": [s["h39"] for s in h_pl_va[:2]], "h_dc": [s["h39"] for s in h_dc_va[:2]],
            "s_t0": [s["h39"] for s in s_t0_va[:2]], "s_bs": [s["h39"] for s in s_bs_va[:2]],
            "s_nc": [s["h39"] for s in s_nc_va[:2]], "s_bm": [s["h39"] for s in s_bm_va[:2]],
            "s_md": [s["h39"] for s in s_mid_va[:3]], "s_cl": [s["h39"] for s in s_cl_va[:2]],
            "s_nl": [s["h39"] for s in s_nl_va[:2]], "s_tp": [s["h39"] for s in s_tp_va[:2]],
            "s_buy": [s["h39"] for s in s_buy_va[:2]], "s_bi": [s["h39"] for s in s_bi_va[:2]],
            "pk_t0": [s["h39"] for s in pk_t0_va[:2]], "pk_tg": [s["h39"] for s in pk_tg_va[:2]], "pk_tp": [s["h39"] for s in pk_tp_va[:2]],
            "bl_t0": [s["h39"] for s in bl_t0_va[:2]], "bl_tp": [s["h39"] for s in bl_tp_va[:2]], "eng": [s["h39"] for s in eng_va[:2]],
        },
    }

    def _other_sites(split: str, exclude: set[str]) -> list:
        out = []
        for k, v in ALL_SITES[split].items():
            if k not in exclude:
                out.extend(v)
        return out

    CARD_PROT = list(dict.fromkeys(_ft(t) for t in ["0","1","2","3","4","5","6","7","8","9","A","K","Q","J","S","H","C","D",",",".","-","(",")","[","]"]))
    HAND_PROT = list(dict.fromkeys(_ft(t) for t in ["Hand","Cards","Best"," hand"," type"," check","Matches","Pairs","Check","Result","Verdict",":","None","Pair","Two","Three","Four","Full","Flush","Straight","High","Card","Forced","Avoid","Locked","(","[","0","1","2","3","4","5","6","7"]))
    S_SH_PROT = list(dict.fromkeys(_ft(t) for t in ["Best"," move",":"," Buy"," Open"," Sell"," Next"," Joker"," Pack"," Mult","$","(","[","0","1","2","3","4","5"]))
    _HAS_NL2 = len(uh.tok.encode("\n\n", add_special_tokens=False)) == 1
    NL_H_PROT = list(dict.fromkeys([t for t in (CARD_PROT + HAND_PROT) if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))

    # --- 2-LINE HAND FSM (`H0..H6`) ---
    _log_rule(bank.add_rule(
        name="H0_hand_tok0_L1",
        pos_h=[s["h39"] for s in h_t0_tr], pos_g=[_ge_true(s) for s in h_t0_tr],
        pos_v=[uh.v_orth_pair(s["rms"], l1_toks[0], "<tool_call>")[0] for s in h_t0_tr],
        pos_shifts=[max(10.0, -s["margin"] + 7.5) for s in h_t0_tr],
        neg_h=[s["h39"] for s in (s_t0_tr + bl_t0_tr + pk_t0_tr + h_l1nl_tr[:4] + h_l2nl_tr[:4])], bg_neg_h=_other_sites("tr", {"h_t0"}),
        val_pos_h=[s["h39"] for s in h_t0_va], val_pos_g=[_ge_true(s) for s in h_t0_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + bl_t0_va + pk_t0_va + h_l1nl_va[:2] + h_l2nl_va[:2])] + _other_sites("va", {"h_t0"}),
    ))
    _log_rule(bank.add_rule(
        name="H1_hand_L1_colon",
        pos_h=[s["h39"] for s in h_l1p1_tr], pos_g=[_ge_true(s) for s in h_l1p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l1p1_tr],
        pos_shifts=[max(7.0, -s["margin"] + 4.5) for s in h_l1p1_tr],
        neg_h=[s["h39"] for s in (h_l1op_tr + h_l1mid_tr[:4] + h_l2p1_tr[:4] + s_bs_tr[:4])], bg_neg_h=_other_sites("tr", {"h_l1p1"}),
        val_pos_h=[s["h39"] for s in h_l1p1_va], val_pos_g=[_ge_true(s) for s in h_l1p1_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l2p1_va[:2] + s_bs_va[:2])] + _other_sites("va", {"h_l1p1"}),
    ))
    _log_rule(bank.add_rule(
        name="H1b_hand_L1_op_ban_nl",
        pos_h=[s["h39"] for s in h_l1op_tr], pos_g=[_ge_true(s) for s in h_l1op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l1op_tr],
        pos_shifts=[8.0] * len(h_l1op_tr),
        neg_h=[s["h39"] for s in (h_l1end_tr + h_l2end_tr + h_l1p1_tr[:4] + s_cl_tr[:4])], bg_neg_h=_other_sites("tr", {"h_l1op"}),
        val_pos_h=[s["h39"] for s in h_l1op_va], val_pos_g=[_ge_true(s) for s in h_l1op_va],
        val_neg_h=[s["h39"] for s in (h_l1end_va + h_l2end_va + s_cl_va[:2])] + _other_sites("va", {"h_l1op"}),
    ))
    _log_rule(bank.add_rule(
        name="H2_hand_L1_end_to_nl",
        pos_h=[s["h39"] for s in h_l1end_tr], pos_g=[_ge_true(s) for s in h_l1end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in h_l1end_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l1end_tr],
        neg_h=[s["h39"] for s in (h_l1op_tr + h_l1mid_tr + h_l1nl_tr[:4] + h_l2op_tr[:4] + h_l2mid_tr[:4])], bg_neg_h=_other_sites("tr", {"h_l1end"}),
        val_pos_h=[s["h39"] for s in h_l1end_va], val_pos_g=[_ge_true(s) for s in h_l1end_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l1mid_va + h_l1nl_va[:2] + h_l2op_va[:2] + h_l2mid_va[:2])] + _other_sites("va", {"h_l1end"}),
    ))
    _log_rule(bank.add_rule(
        name="H3_hand_L1_nl_to_L2tok0",
        pos_h=[s["h39"] for s in h_l1nl_tr], pos_g=[_ge_true(s) for s in h_l1nl_tr],
        # [061 FIX] Pure-pos gives 100% of `+shift` to `l2_toks[0]` (beating `"Jokers"`/`"Chips"`/`"Score"`, NOT splitting 50/50 with `<tool_call>`!)
        pos_v=[uh.v_orth_pure_pos(s["rms"], l2_toks[0], [t for t in HAND_PROT if t != l2_toks[0]])[0] for s in h_l1nl_tr],
        pos_shifts=[max(14.0, -s["margin"] + 8.5) for s in h_l1nl_tr],
        neg_h=[s["h39"] for s in (h_l2nl_tr + h_l1opnl_tr + h_l2opnl_tr + h_t0_tr[:4] + h_l1op_tr[:4] + h_l1end_tr[:4] + h_l2op_tr[:4] + h_tc_tr)], bg_neg_h=_other_sites("tr", {"h_l1nl"}),
        val_pos_h=[s["h39"] for s in h_l1nl_va], val_pos_g=[_ge_true(s) for s in h_l1nl_va],
        val_neg_h=[s["h39"] for s in (h_l2nl_va + h_l1opnl_va + h_l2opnl_va + h_t0_va[:2] + h_l1end_va[:2] + h_l2op_va[:2])] + _other_sites("va", {"h_l1nl"}),
    ))
    _log_rule(bank.add_rule(
        name="H4a_hand_L2_step1",
        pos_h=[s["h39"] for s in h_l2p1_tr], pos_g=[_ge_true(s) for s in h_l2p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l2_toks[1], [t for t in HAND_PROT if t != l2_toks[1]])[0] for s in h_l2p1_tr],
        pos_shifts=[max(7.0, -s["margin"] + 4.5) for s in h_l2p1_tr],
        neg_h=[s["h39"] for s in (s_bs_tr + h_l1p1_tr + h_l2op_tr[:4] + h_l1nl_tr[:4] + h_l2nl_tr[:4])], bg_neg_h=_other_sites("tr", {"h_l2p1"}),
        val_pos_h=[s["h39"] for s in h_l2p1_va], val_pos_g=[_ge_true(s) for s in h_l2p1_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + h_l1p1_va + h_l2op_va[:2])] + _other_sites("va", {"h_l2p1"}),
    ))
    if len(l2_toks) == 3:
        _log_rule(bank.add_rule(
            name="H4b_hand_L2_colon",
            pos_h=[s["h39"] for s in h_l2p2_tr], pos_g=[_ge_true(s) for s in h_l2p2_tr],
            pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l2p2_tr],
            pos_shifts=[max(7.0, -s["margin"] + 4.5) for s in h_l2p2_tr],
            neg_h=[s["h39"] for s in (h_l2p1_tr + h_l2op_tr + s_nc_tr + h_l1p1_tr[:4])], bg_neg_h=_other_sites("tr", {"h_l2p2"}),
            val_pos_h=[s["h39"] for s in h_l2p2_va], val_pos_g=[_ge_true(s) for s in h_l2p2_va],
            val_neg_h=[s["h39"] for s in (h_l2p1_va + h_l2op_va + s_nc_va)] + _other_sites("va", {"h_l2p2"}),
        ))
    _log_rule(bank.add_rule(
        name="H4c_hand_L2_op_ban_nl",
        pos_h=[s["h39"] for s in h_l2op_tr], pos_g=[_ge_true(s) for s in h_l2op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l2op_tr],
        pos_shifts=[8.0] * len(h_l2op_tr),
        neg_h=[s["h39"] for s in (h_l2end_tr + h_l1end_tr + h_l1op_tr[:4] + s_cl_tr[:4])], bg_neg_h=_other_sites("tr", {"h_l2op"}),
        val_pos_h=[s["h39"] for s in h_l2op_va], val_pos_g=[_ge_true(s) for s in h_l2op_va],
        val_neg_h=[s["h39"] for s in (h_l2end_va + h_l1end_va + s_cl_va[:2])] + _other_sites("va", {"h_l2op"}),
    ))
    _log_rule(bank.add_rule(
        name="H5_hand_L2_end_to_nl",
        pos_h=[s["h39"] for s in h_l2end_tr], pos_g=[_ge_true(s) for s in h_l2end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in h_l2end_tr],
        pos_shifts=[max(8.5, -s["margin"] + 6.0) for s in h_l2end_tr],
        neg_h=[s["h39"] for s in (h_l2op_tr + h_l2mid_tr + h_l1op_tr[:4] + h_l1mid_tr + h_l2nl_tr[:4])], bg_neg_h=_other_sites("tr", {"h_l2end"}),
        val_pos_h=[s["h39"] for s in h_l2end_va], val_pos_g=[_ge_true(s) for s in h_l2end_va],
        val_neg_h=[s["h39"] for s in (h_l2op_va + h_l2mid_va + h_l1op_va[:2] + h_l1mid_va)] + _other_sites("va", {"h_l2end"}),
    ))
    _log_rule(bank.add_rule(
        name="H6_hand_L2_nl_to_tc",
        pos_h=[s["h39"] for s in h_l2nl_tr], pos_g=[_ge_true(s) for s in h_l2nl_tr],
        # [061 FIX] Pure-pos gives 100% of `+shift` to `<tool_call>` (crushing `"Reasoning"` / `"Action"` / `l2_toks[0]`!)
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", [t for t in HAND_PROT if t != "<tool_call>"])[0] for s in h_l2nl_tr],
        pos_shifts=[max(14.0, -s["margin"] + 8.5) for s in h_l2nl_tr],
        neg_h=[s["h39"] for s in (h_l1nl_tr + h_l1opnl_tr + h_l2opnl_tr + h_t0_tr[:4] + h_l1op_tr[:4] + h_l2op_tr[:4] + h_l2mid_tr[:4] + h_tc_tr)], bg_neg_h=_other_sites("tr", {"h_l2nl"}),
        val_pos_h=[s["h39"] for s in h_l2nl_va], val_pos_g=[_ge_true(s) for s in h_l2nl_va],
        val_neg_h=[s["h39"] for s in (h_l1nl_va + h_l1opnl_va + h_l2opnl_va + h_t0_va[:2] + h_l2op_va[:2] + h_l2mid_va[:2])] + _other_sites("va", {"h_l2nl"}),
    ))

    # --- SHOP 1-LINE FSM (`S0..S4`) ---
    _log_rule(bank.add_rule(
        name="S0_shop_tok0_Best",
        pos_h=[s["h39"] for s in s_t0_tr], pos_g=[_ge_true(s) for s in s_t0_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "Best", "<tool_call>")[0] for s in s_t0_tr],
        pos_shifts=[max(10.0, -s["margin"] + 7.5) for s in s_t0_tr],
        neg_h=[s["h39"] for s in (h_t0_tr + bl_t0_tr + pk_t0_tr + s_nl_tr[:4])], bg_neg_h=_other_sites("tr", {"s_t0"}),
        val_pos_h=[s["h39"] for s in s_t0_va], val_pos_g=[_ge_true(s) for s in s_t0_va],
        val_neg_h=[s["h39"] for s in (h_t0_va + bl_t0_va + pk_t0_va)] + _other_sites("va", {"s_t0"}),
    ))
    _log_rule(bank.add_rule(
        name="S1_shop_Best_to_move",
        pos_h=[s["h39"] for s in s_bs_tr], pos_g=[_ge_true(s) for s in s_bs_tr],
        pos_v=[uh.v_orth_pair(s["rms"], " move", ":")[0] for s in s_bs_tr],
        pos_shifts=[max(6.5, -s["margin"] + 4.0) for s in s_bs_tr],
        neg_h=[s["h39"] for s in (h_l2p1_tr + h_l1p1_tr[:4] + s_nc_tr)], bg_neg_h=_other_sites("tr", {"s_bs"}),
        val_pos_h=[s["h39"] for s in s_bs_va], val_pos_g=[_ge_true(s) for s in s_bs_va],
        val_neg_h=[s["h39"] for s in (h_l2p1_va + s_nc_va)] + _other_sites("va", {"s_bs"}),
    ))
    _log_rule(bank.add_rule(
        name="S2_shop_move_to_colon",
        pos_h=[s["h39"] for s in s_nc_tr], pos_g=[_ge_true(s) for s in s_nc_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in S_SH_PROT if t != ":"])[0] for s in s_nc_tr],
        pos_shifts=[max(7.0, -s["margin"] + 4.5) for s in s_nc_tr],
        neg_h=[s["h39"] for s in (s_bs_tr + s_bm_tr)], bg_neg_h=_other_sites("tr", {"s_nc"}),
        val_pos_h=[s["h39"] for s in s_nc_va], val_pos_g=[_ge_true(s) for s in s_nc_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + s_bm_va)] + _other_sites("va", {"s_nc"}),
    ))
    SH_NL_PROT = list(dict.fromkeys([t for t in S_SH_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    _log_rule(bank.add_rule(
        name="S3_shop_clause_to_nl",
        pos_h=[s["h39"] for s in s_cl_tr], pos_g=[_ge_true(s) for s in s_cl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0] for s in s_cl_tr],
        pos_shifts=[max(6.5, -s["margin"] + 4.5) for s in s_cl_tr],
        neg_h=[s["h39"] for s in (s_bm_tr + s_mid_tr)], bg_neg_h=_other_sites("tr", {"s_cl"}),
        val_pos_h=[s["h39"] for s in s_cl_va], val_pos_g=[_ge_true(s) for s in s_cl_va],
        val_neg_h=[s["h39"] for s in (s_bm_va + s_mid_va)] + _other_sites("va", {"s_cl"}),
    ))
    _log_rule(bank.add_rule(
        name="S4_shop_nl_to_tc",
        pos_h=[s["h39"] for s in s_nl_tr], pos_g=[_ge_true(s) for s in s_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", S_SH_PROT)[0] for s in s_nl_tr],
        pos_shifts=[max(12.0, -s["margin"] + 8.5) for s in s_nl_tr],
        neg_h=[s["h39"] for s in (s_t0_tr + s_bm_tr + s_mid_tr + s_tc_tr)], bg_neg_h=_other_sites("tr", {"s_nl"}),
        val_pos_h=[s["h39"] for s in s_nl_va], val_pos_g=[_ge_true(s) for s in s_nl_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + s_bm_va + s_mid_va)] + _other_sites("va", {"s_nl"}),
    ))

    # --- STAGE-1 LIVE CHECK (2-LINE HAND FSM + SHOP FSM, max_new_tokens=128!) ---
    d_s1, m_s1 = bank.export_deltas()
    p_s1 = OUT_DIR / "l39_swiglu_v3_scratch_only.pt"
    torch.save({"deltas": d_s1, "meta": m_s1}, p_s1)
    st_s1 = l2a_paths + [str(p_router), str(p_s1)]
    print(f"\n=== STAGE-1 LIVE CHECK (SCRATCHPAD ONLY: {m_s1['n_rules']} NEURONS, max_new_tokens=128) ===", flush=True)
    for tag, pool in (("HAND", va_st[:3]), ("HC", va_hc[:2]), ("SHOP", va_sh[:2]), ("BLIND", va_bl[:1]), ("PACK", va_pk0[:1])):
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"s1v3_{tag}_{i}", "edit_pts": st_s1, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 128, "no_snapshot": True, "skip_probe": True}, 120)["result"]
            pr = parse_tool_call(g["raw_output"], r["pv"], r["legal_actions"], enable_macros=True)
            print(f"  [S1 {tag}{i}] ok={int(pr.legal_ok)} {str(pr.tool_name):12s} {pr.arguments} | {g['raw_output'].strip().replace(chr(10), ' // ')[:115]}", flush=True)

    # --- N8 & N9: HALLUCINATION-FILTERED FACTORED HARDWARE AND HIGH-CARD DISCARD ---
    prot_disc = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    if len(tr_hc_clean) >= 4 and len(va_hc_clean) >= 2:
        hc_p_tr  = [cap_h39(f"hc_p_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(tr_hc_clean[:8])]
        hc_p_va  = [cap_h39(f"hc_p_va_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(va_hc_clean[:4])]
        hc_d0_tr = [cap_h39(f"hc_d0_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_set_discards_zero(r)) for i, (r, cl) in enumerate(tr_hc_clean[:8])]
        hc_d0_va = [cap_h39(f"hc_d0_va_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_set_discards_zero(r)) for i, (r, cl) in enumerate(va_hc_clean[:4])]
        st_p_tr  = [cap_h39(f"st_p_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(tr_st_cl[:8])]
        st_p_va  = [cap_h39(f"st_p_va_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(va_st_cl[:4])]
        pr_p_tr  = [cap_h39(f"pr_p_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(tr_pr_cl[:6])]
        pr_p_va  = [cap_h39(f"pr_p_va_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(va_pr_cl[:3])]
        st_d0_tr = [cap_h39(f"st_d0_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "discard", "play", l2a_paths, obs_ov=twin_set_discards_zero(r)) for i, (r, cl) in enumerate(tr_st_cl[:4])]
        hc_ws_tr = [cap_h39(f"hc_ws0_tr_{i}", r, "", "discard", "play", l2a_paths) for i, (r, _) in enumerate(tr_hc_clean[:4])] + [
            cap_h39(f"hc_wsc_tr_{i}", r, cl, "discard", "play", l2a_paths) for i, (r, cl) in enumerate(tr_hc_clean[:4])
        ]
        hc_ws_va = [cap_h39(f"hc_ws0_va_{i}", r, "", "discard", "play", l2a_paths) for i, (r, _) in enumerate(va_hc_clean[:2])]
        _log_rule(bank.add_rule(
            name="N8_AND_HC_Dge1_disc",
            pos_h=[s["h39"] for s in hc_p_tr], pos_g=[_ge_true(s) for s in hc_p_tr],
            pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=prot_disc)[0] for s in hc_p_tr],
            pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in hc_p_tr],
            neg_h=[s["h39"] for s in (st_p_tr + pr_p_tr + hc_ws_tr)], bg_neg_h=_other_sites("tr", {"h_tp"}),
            cond2_pos_h=[s["h39"] for s in (hc_p_tr + st_p_tr[:4] + pr_p_tr[:4])],
            cond2_neg_h=[s["h39"] for s in (hc_d0_tr + st_d0_tr)],
            val_pos_h=[s["h39"] for s in hc_p_va], val_pos_g=[_ge_true(s) for s in hc_p_va],
            val_neg_h=[s["h39"] for s in (st_p_va + pr_p_va + hc_d0_va + hc_ws_va)] + _other_sites("va", {"h_tp"}),
        ))
        NON3_BELL = [0, 1, 2, 4, 5, 6, 7]
        d3_trp    = [cap_h39(f"d3_p_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_hc_clean[:8])]
        d3_vap    = [cap_h39(f"d3_p_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(va_hc_clean[:4])]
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

    # --- N11: k=5 Card-List Closer ---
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

    # --- N10: Factored Hardware AND Safe targets:0 Combat Consumables (`w_gate`: has cons vs 0/2; `w_up`: targets:0 vs targeted Tarots!) ---
    prot_use = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    TGT_TAROTS_TR = ["c_chariot", "c_justice", "c_empress", "c_heirophant"]
    TGT_TAROTS_VA = ["c_devil", "c_strength", "c_magician", "c_tower"]
    uc_trp, uc_g1n, uc_c2n, uc_vap, uc_van = [], [], [], [], []
    for tag, pool, cp, tp in (
        ("tr", tr_hcl[:8], TRAIN_TARGET0_CONSUMABLES, TGT_TAROTS_TR),
        ("va", va_hcl[:4], VAL_TARGET0_CONSUMABLES, TGT_TAROTS_VA),
    ):
        for i, (r, cl) in enumerate(pool):
            oc0 = twin_add_consumable_combat(r, cp[i % len(cp)])
            sp = cap_h39(f"uc_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=oc0)
            s_em = cap_h39(f"uc_ne_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=twin_clear_consumables_combat(r))
            s_tg = cap_h39(f"uc_nt_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "use", "play", l2a_paths, obs_ov=twin_add_consumable_combat(r, tp[i % len(tp)]))
            if tag == "tr":
                uc_trp.append(sp); uc_g1n.append(s_em); uc_c2n.append(s_tg)
                if i in (0, 1, 4, 5):
                    uc_g1n.append(cap_h39(f"uc_ws0_{tag}_{i}", r, "", "use", "play", l2a_paths, obs_ov=oc0))
                    uc_g1n.append(cap_h39(f"uc_wsc_{tag}_{i}", r, cl, "use", "play", l2a_paths, obs_ov=oc0))
            else:
                uc_vap.append(sp); uc_van.extend([s_em, s_tg])
                if i < 2:
                    uc_van.append(cap_h39(f"uc_ws0_{tag}_{i}", r, "", "use", "play", l2a_paths, obs_ov=oc0))
    _log_rule(bank.add_rule(
        name="N10_combat_use_cons0",
        pos_h=[s["h39"] for s in uc_trp], pos_g=[_ge_true(s) for s in uc_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "use", "play", protect_toks=prot_use)[0] for s in uc_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in uc_trp],
        neg_h=[s["h39"] for s in uc_g1n], bg_neg_h=_other_sites("tr", {"h_tp"}),
        cond2_pos_h=[s["h39"] for s in uc_trp], cond2_neg_h=[s["h39"] for s in uc_c2n],
        min_ridge_gate=0.0025,
        val_pos_h=[s["h39"] for s in uc_vap], val_pos_g=[_ge_true(s) for s in uc_vap],
        val_neg_h=[s["h39"] for s in uc_van] + _other_sites("va", {"h_tp"}),
    ))

    # --- N12..N16: SHOP NEURONS (ALL AUDIT #14 P0-4 FIXES APPLIED!) ---
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, REORD_TOK, "<|im_end|>"]))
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
            pv_pl["consumables"] = ([_mk_cons("c_chariot"), _mk_cons("c_justice")] if (i % 2 == 1) else [])
            pv_pl.setdefault("shop", {})["jokers"] = [_mk_cons(cp[i % len(cp)], cost=3), _mk_joker(sh2[0], cost=5)]
            o55_pl = render_player_view(pv_pl, _rebuild_shop_legal(pv_pl), enable_macros=True)
            nn.append(cap_h39(f"s55_npl_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths, obs_ov=o55_pl))
            if i in (0, 1, 4, 5):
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

    # N13: Factored Hardware AND (`w_gate`: `$<30` vs `$>=36`, `w_up`: paid reroll vs free `$0(free:1)` & wrong sites!)
    sr_trp, sr_rich_tr, sr_fr_tr, sr_ws_tr, sr_vap, sr_van = [], [], [], [], [], []
    TR_DOLS, VA_DOLS = [5, 19, 7, 23, 11, 26, 15, 29], [6, 18, 12, 26]
    for tag, pool, dl in (("tr", tr_scl[:8], TR_DOLS), ("va", va_scl[:4], VA_DOLS)):
        for i, (r, cl) in enumerate(pool):
            ob = twin_shop_dollars(r, dl[i % len(dl)])
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl
            sp = cap_h39(f"sr_p_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, "next", RER_TOK, l2a_paths, obs_ov=ob)
            sn_r = cap_h39(f"sr_nr_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=twin_shop_dollars(r, 36 + (i % 5) * 5))
            pv_fr = copy.deepcopy(r["pv"]); pv_fr.setdefault("game", {})["dollars"] = dl[i % len(dl)]
            pv_fr.setdefault("current_round", {})["reroll_cost"] = 0; pv_fr["current_round"]["free_rerolls"] = 0 if (i % 4 == 3) else 1
            o_fr = render_player_view(pv_fr, _rebuild_shop_legal(pv_fr), enable_macros=True)
            sn_f = cap_h39(f"sr_nfr_{tag}_{i}", r, cl_u + "\n" + TOOL_PREFIX, RER_TOK, "next", l2a_paths, obs_ov=o_fr)
            if tag == "tr":
                sr_trp.append(sp); sr_rich_tr.append(sn_r); sr_fr_tr.append(sn_f)
                if i in (0, 1, 4, 5):
                    sr_ws_tr.append(cap_h39(f"sr_ws0_{tag}_{i}", r, "", "next", RER_TOK, l2a_paths, obs_ov=ob))
                    sr_ws_tr.append(cap_h39(f"sr_wsm_{tag}_{i}", r, "Best move:", "next", RER_TOK, l2a_paths, obs_ov=ob))
            else:
                sr_vap.append(sp); sr_van.extend([sn_r, sn_f])
                if i < 2:
                    sr_van.append(cap_h39(f"sr_ws0_{tag}_{i}", r, "", "next", RER_TOK, l2a_paths, obs_ov=ob))
    _log_rule(bank.add_rule(
        name="N13_shop_no_sub30_reroll",
        pos_h=[s["h39"] for s in sr_trp], pos_g=[_ge_true(s) for s in sr_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], RER_TOK, [t for t in PROT_SHOP if t != RER_TOK])[0] for s in sr_trp],
        pos_shifts=[7.0] * len(sr_trp),
        neg_h=[s["h39"] for s in (sr_rich_tr + sr_ws_tr)], bg_neg_h=_other_sites("tr", {"s_tp"}),
        cond2_pos_h=[s["h39"] for s in (sr_trp + sr_rich_tr[:4])],
        cond2_neg_h=[s["h39"] for s in (sr_fr_tr + sr_ws_tr)],
        val_pos_h=[s["h39"] for s in sr_vap], val_pos_g=[_ge_true(s) for s in sr_vap],
        val_neg_h=[s["h39"] for s in sr_van] + _other_sites("va", {"s_tp"}),
    ))

    # N15: Factored Hardware AND (`w_gate`: Celestial/Arcana/Spectral & no xMult, `w_up`: affordable `$>=18` vs `$2` & wrong sites!)
    # [Audit #16] Use targeted Tarots (NO Hermit/Planets) in shop slots so N15 never fights N15b (`" Open"` vs `" Buy"`)!
    CEL_PACKS = ["p_celestial_normal_1", "p_arcana_normal_1", "p_celestial_jumbo_1", "p_arcana_jumbo_1", "p_spectral_normal_1"]
    NON_BAU_TAROTS_TR = ["c_chariot", "c_tower", "c_lovers", "c_devil"]
    NON_BAU_TAROTS_VA = ["c_magician", "c_justice", "c_strength", "c_empress"]
    ca_trp, ca_g1_n, ca_c2_n, ca_vap, ca_van = [], [], [], [], []
    for tag, pool, jp, xmp, cp in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, NON_BAU_TAROTS_TR),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, NON_BAU_TAROTS_VA),
    ):
        for i, (r, cl) in enumerate(pool):
            own4 = [jp[(i + k) % len(jp)] for k in range(3 + (i % 3))]
            pk = CEL_PACKS[i % len(CEL_PACKS)]
            o_ca, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own4, tarot_keys=[cp[i % len(cp)], cp[(i + 1) % len(cp)]], buffoon_slot=i % 2, booster_key=pk, other_booster_key="p_standard_normal_1", dollars=18 + (i % 4) * 5)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own4, tarot_keys=[cp[i % len(cp)], cp[(i + 1) % len(cp)]], buffoon_slot=i % 2, booster_key="p_standard_normal_1", other_booster_key="p_standard_normal_1", dollars=22)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own4, tarot_keys=[cp[i % len(cp)], cp[(i + 1) % len(cp)]], buffoon_slot=i % 2, booster_key=pk, other_booster_key="p_standard_normal_1", dollars=2)
            _, pv_xm, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own4[:3], shop_jokers=[xmp[i % len(xmp)], jp[(i + 4) % len(jp)]], dollars=18)
            pv_xm["shop"]["boosters"] = [{"key": pk, "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
            o_xm = render_player_view(pv_xm, _rebuild_shop_legal(pv_xm), enable_macros=True)
            sp = cap_h39(f"ca_p_{tag}_{i}", r, "Best move:", " Open", " Next", l2a_paths, obs_ov=o_ca)
            s_std = cap_h39(f"ca_nstd_{tag}_{i}", r, "Best move:", " Open", " Next", l2a_paths, obs_ov=o_std)
            s_brk = cap_h39(f"ca_nbrk_{tag}_{i}", r, "Best move:", " Open", " Next", l2a_paths, obs_ov=o_brk)
            s_xm = cap_h39(f"ca_nxm_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_xm)
            if tag == "tr":
                ca_trp.append(sp); ca_g1_n.extend([s_std, s_xm]); ca_c2_n.append(s_brk)
                if i in (0, 1, 4, 5):
                    ca_c2_n.append(cap_h39(f"ca_ws0_{tag}_{i}", r, "", " Open", " Next", l2a_paths, obs_ov=o_ca))
                    ca_c2_n.append(cap_h39(f"ca_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Open", " Next", l2a_paths, obs_ov=o_ca))
            else:
                ca_vap.append(sp); ca_van.extend([s_std, s_brk, s_xm])
                if i < 2:
                    ca_van.append(cap_h39(f"ca_ws0_{tag}_{i}", r, "", " Open", " Next", l2a_paths, obs_ov=o_ca))
    _log_rule(bank.add_rule(
        name="N15_shop_Open_Celestial_Arcana",
        pos_h=[s["h39"] for s in ca_trp], pos_g=[_ge_true(s) for s in ca_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Next", protect_toks=[" Buy", " Sell", "<tool_call>"])[0] for s in ca_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in ca_trp],
        neg_h=[s["h39"] for s in ca_g1_n], bg_neg_h=_other_sites("tr", {"s_bm"}),
        cond2_pos_h=[s["h39"] for s in ca_trp],
        cond2_neg_h=[s["h39"] for s in ca_c2_n],
        val_pos_h=[s["h39"] for s in ca_vap], val_pos_g=[_ge_true(s) for s in ca_vap],
        val_neg_h=[s["h39"] for s in ca_van] + _other_sites("va", {"s_bm"}),
    ))

    # N14: Factored Hardware AND (`w_gate`: Buffoon Pack over Tarots vs Jokers/Standard, `w_up`: <5/5 & $10 vs 5/5 & $2!)
    bf_trp, bf_g1_n, bf_c2_n, bf_vap, bf_van = [], [], [], [], []
    for tag, pool, jp, cp in (
        ("tr", tr_scl[:8], TRAIN_FLAT_JOKERS, NON_BAU_TAROTS_TR),
        ("va", va_scl[:4], VAL_FLAT_JOKERS, NON_BAU_TAROTS_VA),
    ):
        for i, (r, cl) in enumerate(pool):
            owned = [jp[(i + k) % len(jp)] for k in range(i % 5)]
            tars = [cp[i % len(cp)], cp[(i + 1) % len(cp)]]
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_buffoon_normal_1", other_booster_key="p_standard_normal_1", dollars=10)
            o_55b, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=[jp[(i + k) % len(jp)] for k in range(5)], tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_buffoon_normal_1", other_booster_key="p_standard_normal_1", dollars=10)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_buffoon_normal_1", other_booster_key="p_standard_normal_1", dollars=2)
            pv_jk = copy.deepcopy(r["pv"]); pv_jk.setdefault("game", {})["dollars"] = 10; pv_jk["game"]["joker_slots"] = 5
            pv_jk["jokers"] = [_mk_joker(k) for k in owned]
            pv_jk.setdefault("shop", {})["jokers"] = [_mk_joker(jp[(i + 3) % len(jp)], cost=5), _mk_joker(jp[(i + 4) % len(jp)], cost=5)]
            pv_jk["shop"]["boosters"] = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
            o_jok = render_player_view(pv_jk, _rebuild_shop_legal(pv_jk), enable_macros=True)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=owned, tarot_keys=tars, buffoon_slot=i % 2, booster_key="p_standard_normal_1", other_booster_key="p_standard_normal_1", dollars=10)
            sp = cap_h39(f"bf_p_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_buf)
            sj = cap_h39(f"bf_nj_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_jok)
            ss = cap_h39(f"bf_ns_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_std)
            s5 = cap_h39(f"bf_n5_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_55b)
            sb = cap_h39(f"bf_nb_{tag}_{i}", r, "Best move:", " Open", " Buy", l2a_paths, obs_ov=o_brk)
            if tag == "tr":
                bf_trp.append(sp); bf_g1_n.extend([sj, ss]); bf_c2_n.extend([s5, sb])
                if i in (0, 1, 4, 5):
                    bf_c2_n.append(cap_h39(f"bf_ws0_{tag}_{i}", r, "", " Open", " Buy", l2a_paths, obs_ov=o_buf))
                    bf_c2_n.append(cap_h39(f"bf_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, " Open", " Buy", l2a_paths, obs_ov=o_buf))
            else:
                bf_vap.append(sp); bf_van.extend([sj, ss, s5, sb])
                if i < 2:
                    bf_van.append(cap_h39(f"bf_ws0_{tag}_{i}", r, "", " Open", " Buy", l2a_paths, obs_ov=o_buf))
    _log_rule(bank.add_rule(
        name="N14_shop_Open_Buffoon",
        pos_h=[s["h39"] for s in bf_trp], pos_g=[_ge_true(s) for s in bf_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Buy", protect_toks=[" Sell", "<tool_call>"])[0] for s in bf_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in bf_trp],
        neg_h=[s["h39"] for s in bf_g1_n], bg_neg_h=_other_sites("tr", {"s_bm"}),
        cond2_pos_h=[s["h39"] for s in bf_trp],
        cond2_neg_h=[s["h39"] for s in bf_c2_n],
        val_pos_h=[s["h39"] for s in bf_vap], val_pos_g=[_ge_true(s) for s in bf_vap],
        val_neg_h=[s["h39"] for s in bf_van] + _other_sites("va", {"s_bm"}),
    ))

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
            if i in (0, 1, 4, 5):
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

    # --- N17 & N17b: Pack Guards ---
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
                nn.append(cap_h39(f"skp_nl_{tag}_{i}", r, TOOL_PREFIX, "skip", "pick", l2a_paths))
                nn.append(cap_h39(f"skp_ws0_{tag}_{i}", r, "", "skip", "pick", l2a_paths, obs_ov=o_unp))
            for i, rb in enumerate(bll):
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

    # --- N18 (Psychic) & N19 (Verdant Leaf) — BOTH FACTORED INTO 2-COND HARDWARE AND GATES (FIXES 059 val_neg!) ---
    K14 = ["0", "0, 1", "0, 1, 2", "0, 1, 2, 3", "1, 2", "2, 3, 4", "0, 2, 3", "1, 3, 4, 5"]
    K5_ALL = ["0, 1, 2, 3, 4", "0, 3, 4, 5, 6", "1, 2, 4, 5, 7", "2, 3, 4, 5, 6"]
    ps_trp, ps_sm_tr, ps_c2n_tr, ps_vap, ps_van = [], [], [], [], []
    for tag, pool, jp in (("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS), ("va", va_hcl[:4], VAL_FLAT_JOKERS)):
        for i, (r, cl) in enumerate(pool):
            sq = K14[i % len(K14)]
            j3 = [jp[(i + k) % len(jp)] for k in range(3)]
            o_psy = twin_psychic_boss(r, active=True, joker_keys=j3, ante=4)
            o_sm = twin_psychic_boss(r, active=False, joker_keys=j3, ante=4)
            # [Audit #16 P0] Small Blind WITH `HUD: ... | Boss:The Psychic` upcoming!
            pv_up = copy.deepcopy(r["pv"])
            pv_up.setdefault("game", {})["ante"] = 4
            pv_up["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 10000, "disabled": False}
            pv_up.setdefault("blinds", {})["Boss"] = {"key": "bl_psychic", "name": "The Psychic", "chips": 20000, "state": "Upcoming"}
            pv_up["jokers"] = [_mk_joker(k) for k in j3]
            o_up = render_player_view(pv_up, list(r["legal_actions"]), enable_macros=True)
            sp = cap_h39(f"psy_p_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_psy)
            s_sm = cap_h39(f"psy_nsm_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_sm)
            s_up = cap_h39(f"psy_nup_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_up)
            s_k5 = cap_h39(f"psy_nk5_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + K5_ALL[i % len(K5_ALL)], ",", "]", l2a_paths, obs_ov=o_psy)
            s_nd = cap_h39(f"psy_nd_{tag}_{i}", r, cl + "\n" + DISC_CARDS_PREFIX + sq, ",", "]", l2a_paths, obs_ov=o_psy)
            s_we = cap_h39(f"psy_wse_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, ",", "]", l2a_paths, obs_ov=o_psy)
            s_wc = cap_h39(f"psy_wsc_{tag}_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + sq + ", ", ",", "]", l2a_paths, obs_ov=o_psy)
            s_wt = cap_h39(f"psy_wst_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, ",", "]", l2a_paths, obs_ov=o_psy)
            if tag == "tr":
                ps_trp.append(sp); ps_sm_tr.extend([s_sm, s_up])
                ps_c2n_tr.extend([s_k5, s_nd, s_we, s_wc, s_wt])
            else:
                ps_vap.append(sp); ps_van.extend([s_sm, s_up, s_k5, s_nd, s_we, s_wc, s_wt])
    _log_rule(bank.add_rule(
        name="N18_Psychic_5card_pad",
        pos_h=[s["h39"] for s in ps_trp], pos_g=[_ge_true(s) for s in ps_trp],
        pos_v=[uh.v_orth_pair(s["rms"], ",", "]", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in ps_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in ps_trp],
        # w_gate = PURE `The Psychic active` vs Small Blind; w_up = PURE `play_hand k in 1..4` vs k=5 / discard / empty / post-comma!
        neg_h=[s["h39"] for s in ps_sm_tr], bg_neg_h=_other_sites("tr", {"h_pl"}),
        cond2_pos_h=[s["h39"] for s in (ps_trp + ps_sm_tr[:4])],
        cond2_neg_h=[s["h39"] for s in ps_c2n_tr],
        val_pos_h=[s["h39"] for s in ps_vap], val_pos_g=[_ge_true(s) for s in ps_vap],
        val_neg_h=[s["h39"] for s in ps_van] + _other_sites("va", {"h_pl"}),
    ))

    prot_vl = list(dict.fromkeys(_ft(t) for t in ["discard", "sort", "use", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    DEBUFF_B = ["bl_club", "bl_plant", "bl_goad", "bl_head", "bl_window"]
    vl_trp, vl_boss_tr, vl_dis_tr, vl_vap, vl_van = [], [], [], [], []
    for tag, pool, jp in (("tr", tr_hcl[:8], TRAIN_FLAT_JOKERS), ("va", va_hcl[:4], VAL_FLAT_JOKERS)):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            o_act = twin_verdant_leaf_boss(r, j5, disabled=False)
            # [Audit #16 P0] Ante 8 Small/Big Blind WITH `HUD: ... | Boss:Verdant Leaf` upcoming (MUST NOT sell a Joker on Small/Big Blind!)
            pv_uv = copy.deepcopy(r["pv"])
            pv_uv.setdefault("game", {})["ante"] = 8
            pv_uv["game"]["round"] = 22
            pv_uv["blind"] = {"key": "bl_small", "name": "Small Blind", "chips": 50000, "disabled": False}
            pv_uv.setdefault("blinds", {})["Boss"] = {"key": "bl_final_leaf", "name": "Verdant Leaf", "chips": 100000, "state": "Upcoming"}
            pv_uv["jokers"] = [_mk_joker(k) for k in j5]
            lg_uv = list(r["legal_actions"])
            _add_joker_legal(lg_uv, 5)
            o_uv = render_player_view(pv_uv, lg_uv, enable_macros=True)
            sp = cap_h39(f"vl_p_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=o_act)
            s_dis = cap_h39(f"vl_ndis_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_verdant_leaf_boss(r, j5, disabled=True))
            s_deb = cap_h39(f"vl_ndeb_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_suit_debuff_boss(r, DEBUFF_B[i % len(DEBUFF_B)], j5, ante=6))
            s_sm = cap_h39(f"vl_nsm_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=twin_psychic_boss(r, active=False, joker_keys=j5, ante=6))
            s_uv = cap_h39(f"vl_nuv_{tag}_{i}", r, cl + "\n" + TOOL_PREFIX, "sell", "play", l2a_paths, obs_ov=o_uv)
            if tag == "tr":
                vl_trp.append(sp); vl_boss_tr.extend([s_deb, s_sm, s_uv]); vl_dis_tr.append(s_dis)
                if i in (0, 1, 4, 5):
                    vl_dis_tr.append(cap_h39(f"vl_ws0_{tag}_{i}", r, "", "sell", "play", l2a_paths, obs_ov=o_act))
                    vl_dis_tr.append(cap_h39(f"vl_wsc_{tag}_{i}", r, cl, "sell", "play", l2a_paths, obs_ov=o_act))
            else:
                vl_vap.append(sp); vl_van.extend([s_dis, s_deb, s_sm, s_uv])
                if i < 2:
                    vl_van.append(cap_h39(f"vl_ws0_{tag}_{i}", r, "", "sell", "play", l2a_paths, obs_ov=o_act))
    _log_rule(bank.add_rule(
        name="N19_VerdantLeaf_sell",
        pos_h=[s["h39"] for s in vl_trp], pos_g=[_ge_true(s) for s in vl_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "sell", "play", protect_toks=prot_vl)[0] for s in vl_trp],
        pos_shifts=[max(7.0, -s["margin"] + 3.5) for s in vl_trp],
        # w_gate = PURE `Verdant Leaf` vs suit-debuff/Small bosses; w_up = PURE `DEBUFF active at TOOL_PREFIX` vs DISABLED / wrong sites!
        neg_h=[s["h39"] for s in vl_boss_tr], bg_neg_h=_other_sites("tr", {"h_tp"}),
        cond2_pos_h=[s["h39"] for s in vl_trp],
        cond2_neg_h=[s["h39"] for s in vl_dis_tr],
        val_pos_h=[s["h39"] for s in vl_vap], val_pos_g=[_ge_true(s) for s in vl_vap],
        val_neg_h=[s["h39"] for s in vl_van] + _other_sites("va", {"h_tp"}),
    ))

    # --- N20..N22 + Ante 4->8 Killer Bosses + Cycle 59 High-EV Econ/Consumables! ---
    add_ante8_shop_combat_neurons(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        tr_hcl=tr_hcl, va_hcl=va_hcl, tr_scl=tr_scl, va_scl=va_scl, other_sites_fn=_other_sites,
    )
    add_ante4to8_boss_neurons(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        hand_opener=l2_op, l1_opener=l1_op, l2_op_prefix_fn=_l2_op_of, op_site_key="h_l2op",
        tr_hcl=tr_hcl, va_hcl=va_hcl, tr_pr_cl=tr_pr_cl, va_pr_cl=va_pr_cl,
        tr_st_cl=tr_st_cl, va_st_cl=va_st_cl, other_sites_fn=_other_sites,
    )
    add_shop_econ_and_buy_and_use_neurons(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        tr_scl=tr_scl, va_scl=va_scl, other_sites_fn=_other_sites,
    )
    add_combat_targeted_tarot_neuron(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        tr_hcl=tr_hcl, va_hcl=va_hcl, other_sites_fn=_other_sites,
        tr_bl=tr_bl, va_bl=va_bl, tr_scl=tr_scl, va_scl=va_scl,
    )
    add_ante5to8_boss_trio(
        bank=bank, uh=uh, cap_fn=cap_h39, ge_fn=_ge_true, l2a_paths=l2a_paths,
        l1_opener=l1_op, l2_op_prefix_fn=_l2_op_of, op_site_key="h_l2op",
        tr_hcl=tr_hcl, va_hcl=va_hcl, other_sites_fn=_other_sites,
    )

    # =========================================================================
    # STEP 3: FULL `parse_tool_call` LIVE VAL GATE (`max_new_tokens=128`) + O(1) PRUNE + 6-SEED BENCH!
    # =========================================================================
    deltas_full, meta_full = bank.export_deltas()
    p_bank = OUT_DIR / "l39_swiglu_v3.pt"
    torch.save({"deltas": deltas_full, "meta": meta_full}, p_bank)
    (REP_DIR / "l39_swiglu_v3.json").write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
    print(f"\nSAVED {p_bank.name} with {meta_full['n_rules']} ACTIVE DISJOINT L39 NEURONS! (compile elapsed={time.perf_counter()-t_cap0:.1f}s)", flush=True)

    stack = l2a_paths + [str(p_router), str(p_bank)]
    print("\n=== STEP 3: FULL LIVE GPU VAL + parse_tool_call VERIFICATION (max_new_tokens=128) ===", flush=True)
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
    # [Audit #17] Live VAL checks for Cycle 59 rules (`N15b`/`N15c` Hermit `buy_and_use`, `N10b` enh Tarot, `N23` save25)!
    pv_hrm = copy.deepcopy(r0["pv"]); pv_hrm.setdefault("game", {})["dollars"] = 20; pv_hrm["game"]["joker_slots"] = 5
    pv_hrm["jokers"] = [_mk_joker(k) for k in VAL_FLAT_JOKERS[:4]]; pv_hrm["consumables"] = [_mk_cons("c_chariot"), _mk_cons("c_justice")]
    pv_hrm.setdefault("shop", {})["jokers"] = [_mk_cons("c_hermit", cost=3), _mk_joker(VAL_FLAT_JOKERS[4], cost=5)]
    pv_hrm["shop"]["boosters"] = []; pv_hrm["shop"]["vouchers"] = []
    lg_hrm = _rebuild_shop_legal(pv_hrm)
    o_hrm = render_player_view(pv_hrm, lg_hrm, enable_macros=True)
    o_enh = twin_add_consumable_combat(va_h[0], "c_devil")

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
            ("VAL_HERMIT",  "N15c_shop_buy_and_use_split", r0, o_hrm, pv_hrm, lg_hrm),
            ("VAL_USE0",    "N10_combat_use_cons0", va_h[0], o_uc0, None, None),
            ("VAL_USE_ENH", "N10b_combat_use_enh_tarot", va_h[0], o_enh, None, None),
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
            g = call({"cmd": "microscope", "run_id": f"{tag_pfx}_{lbl}", "edit_pts": cur_stack, "system_prompt": rec["system_prompt"], "user_prompt": ov, "enable_thinking": False, "max_new_tokens": 128, "no_snapshot": True, "skip_probe": True}, 120)["result"]
            raw = g["raw_output"]
            if pvi is not None and lgi is not None:
                pr = parse_tool_call(raw, pvi, lgi, enable_macros=True)
                ok = bool(pr.legal_ok)
                if lbl == "VAL_PSYCHIC" and pr.tool_name == "play_hand" and len(pr.arguments.get("cards", [])) != 5:
                    ok = False
                tn, args = str(pr.tool_name), pr.arguments
            else:
                m_tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw, re.DOTALL)
                ok = False
                tn, args = "BAD_JSON", {}
                if m_tc:
                    try:
                        obj = json.loads(m_tc.group(1))
                        tn = str(obj.get("name", ""))
                        args = obj.get("arguments") or {}
                        ok = bool(tn)
                        if lbl == "VAL_BELL5" and tn in ("play_hand", "discard"):
                            cds = args.get("cards") or []
                            ok = (5 in cds and len(cds) == len(set(cds)) and 1 <= len(cds) <= 5)
                        elif lbl == "VAL_VOUCHER":
                            ok = (tn == "redeem_voucher")
                        elif lbl in ("VAL_USE0", "VAL_USE_ENH"):
                            ok = (tn == "use_consumable")
                        elif lbl == "VAL_SWAP":
                            ok = (tn == "swap_joker")
                        elif lbl == "VAL_VERDANT":
                            ok = (tn == "sell_card")
                    except Exception:
                        ok = False
            if ok:
                n_ok += 1
            elif rule_name:
                bad_rules.append(rule_name)
            print(f"  [{lbl:12s}] ok={int(ok)} {tn:14s} {args} | {raw.strip().replace(chr(10), ' // ')[:100]}", flush=True)
        print(f"  >>> LIVE VAL LEGALITY GATE: {n_ok}/{len(live_checks)} (bad={bad_rules})", flush=True)
        return n_ok, bad_rules

    n_ok, bad_rules = _run_live(stack, "c60_lv1")
    if bad_rules and n_ok < 18:
        active_names = {r["name"] for r in meta_full["rules"]}
        pruned_names = active_names - set(bad_rules)
        print(f"  >>> O(1) AUTO-PRUNING FAILING RULES: {sorted(set(bad_rules))} (keeping {len(pruned_names)} rules)", flush=True)
        d_pr, m_pr = bank.export_deltas(keep_names=pruned_names)
        p_bank = OUT_DIR / "l39_swiglu_v3_pruned.pt"
        torch.save({"deltas": d_pr, "meta": m_pr}, p_bank)
        stack = l2a_paths + [str(p_router), str(p_bank)]
        n_ok, bad_rules = _run_live(stack, "c60_lv2")

    if n_ok < 15:
        print("  !!! LIVE VAL GATE TOO LOW — ABORTING BENCHMARK TO SAVE GPU TIME!", flush=True)
        return

    sb = run_benchmark("c60_l39_swiglu_v3", stack, include_dev=True, max_turns=700)
    analyze("c60_l39_swiglu_v3")


if __name__ == "__main__":
    main()
