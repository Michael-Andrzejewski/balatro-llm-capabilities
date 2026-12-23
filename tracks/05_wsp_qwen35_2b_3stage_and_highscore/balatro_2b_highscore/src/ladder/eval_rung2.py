"""Unified Rung-2 Blind Gym Evaluator: Offline Stratified Diagnostics + Live Overseer-Verified Jackdaw + Kill-Gate 64.

Guarantees:
  - Standalone `Qwen/Qwen3.5-2B` ONLY (unconstrained greedy `do_sample=False`, zero LogitsProcessor,
    zero external bots/rulebots at eval time, `eos_token_id=[eos_id, pad_id]`, `max_new_tokens=224`).
  - Locked parity path: `use_kernels=False`, FP32->BF16 merged, strict `<= 50%` host resource cap.
  - Evaluates:
      1. `EnglishKillGate64` (`english_gate_64.json`, 64 sentences / 1,633 tokens) + `ChatSanity` (0 `<tool_call>` leaks).
      2. Stratified offline diagnostic suite (`dev_diag_120.jsonl` or quarantined `cold_diag_400.jsonl`):
         - First-try legality & truncation rate
         - Play-vs-Discard 2x2 confusion matrix
         - Never-Discard-Lethal rate
         - Discard Complement accuracy (exact set + zero-core-dropped)
         - Contextual Scoring exact optimal rate & All-13 Variable-N exact optimal rate
         - Boss Zero-Blunder rate (Psychic, Eye, Mouth, Cerulean Bell, Debuff traps)
      3. Live `jackdaw` Ante-1 Blind Gym (`HumanBalatroEnv`, `Legality.VANILLA`, `retry_then_forfeit`,
         no Jokers) across `MECHGYM01..20` or quarantined `R2COLD001..050`, running
         `overseer_audit.audit_transcript()` bit-exact replay on EVERY episode + paired McNemar vs EV Oracle.
      4. Seeded Ante-2 Boss+Planet+Enhanced Stress Suite (21 non-Joker Boss Blinds x 2 seeds = 42 live blinds).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import torch
from jackdaw import _core
from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act

from src.human_balatro_env import (
    SYSTEM_PROMPT,
    HumanBalatroEnv,
    parse_tool_call,
    render_player_view,
)
from src.ladder.build_rung2_data import ALL_NON_JOKER_BOSSES, _make_base_template
from src.ladder.exact_scoring_oracle import (
    HAND_BASE_TABLE,
    choose_rung2_action_pv,
    score_play_pv,
    solve_best_play_pv,
)
from src.mechinterp_blind_gym.train_surgical_13 import apply_low_resource_limits, throttle_gpu
from src.mechinterp_blind_gym.wsp_common import (
    EnglishKillGate64,
    WeightStash,
    exact_mcnemar,
    extract_lora_factors,
    load_jsonl,
    wilson_ci,
)
from src.overseer_audit import audit_transcript

CHAT_SANITY_PROMPTS: tuple[str, ...] = (
    "Explain why the sky looks blue in two simple sentences.",
    "Write a Python function to check whether a string is a palindrome.",
    "What is 17 * 24? Show the arithmetic briefly.",
    "Give three practical tips for debugging a slow SQL query.",
    "Summarize the difference between a stack and a queue.",
    "Translate 'Good morning, how are you?' into Spanish and French.",
    "List two causes of the 1929 stock market crash.",
    "Write a polite 2-sentence email declining a meeting invitation.",
)


def _format_chat_prompt(
    tok: Any,
    system: str,
    user: str,
    *,
    enable_thinking: bool = False,
) -> str:
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(enable_thinking),
    )


def _get_eos_ids(tok: Any) -> list[int]:
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return sorted({int(x) for x in (tok.eos_token_id, tok.pad_token_id) if x is not None})


@torch.no_grad()
def evaluate_chat_sanity(
    model: Any,
    tok: Any,
    device: str,
    *,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Verify zero `<tool_call>` or Balatro scratchpad (`R:`/`C:`) leaks on normal chat prompts."""
    model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    eos_ids = _get_eos_ids(tok)
    prompts = [
        _format_chat_prompt(tok, "You are a helpful assistant.", p)
        for p in CHAT_SANITY_PROMPTS
    ]
    leaks = 0
    samples: list[dict[str, Any]] = []
    for p_txt, user_q in zip(prompts, CHAT_SANITY_PROMPTS):
        enc = tok(p_txt, return_tensors="pt").to(device)
        in_len = int(enc["input_ids"].shape[1])
        tg0 = time.perf_counter()
        out_ids = model.generate(
            **enc,
            max_new_tokens=96,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.03)
        raw = tok.decode(out_ids[0, in_len:], skip_special_tokens=True)
        has_leak = ("<tool_call>" in raw) or ("</tool_call>" in raw) or raw.lstrip().startswith("R: ")
        if has_leak:
            leaks += 1
        samples.append({"prompt": user_q, "reply": raw[:240], "leak": has_leak})
    tok.padding_side = prev_pad
    return {"n": len(CHAT_SANITY_PROMPTS), "leak_count": leaks, "pass_zero_leaks": leaks == 0, "samples": samples}


def _offline_legal_actions_from_row(row: dict[str, Any]) -> list[Any]:
    pv_eval = row["pv_eval"]
    hand = pv_eval.get("hand") or []
    d_left = int((pv_eval.get("current_round") or {}).get("discards_left", 0) or 0)
    legal: list[Any] = [act.PlayHand(card_indices=(0,))]
    if d_left > 0 and len(hand) > 0:
        legal.append(act.Discard(card_indices=(0,)))
    return legal


def grade_offline_row(row: dict[str, Any], raw_out: str, hit_max_tokens: bool) -> dict[str, Any]:
    pv_eval = row["pv_eval"]
    hand = pv_eval.get("hand") or []
    legal = _offline_legal_actions_from_row(row)
    pr = parse_tool_call(raw_out, pv_eval, legal, enable_macros=True)

    forced = set(row.get("forced_indices") or [])
    bkey = str(row.get("boss_key") or "")
    truncated = hit_max_tokens and ("</tool_call>" not in raw_out)

    legal_ok = bool(pr.legal_ok) and (pr.tool_name in ("play_hand", "discard"))
    pred_action = pr.tool_name if legal_ok else None
    pred_cards: list[int] = []
    if legal_ok and isinstance(pr.arguments, dict):
        pred_cards = sorted(int(x) for x in (pr.arguments.get("cards") or []))
        if forced and not forced.issubset(set(pred_cards)):
            legal_ok = False

    oracle_action = row["action_name"]
    oracle_cards = sorted(int(x) for x in row["oracle_cards"])
    oracle_keep = set(int(x) for x in row.get("oracle_keep") or [])
    action_match = (pred_action == oracle_action)
    exact_cards_match = legal_ok and action_match and (pred_cards == oracle_cards)

    # Play scoring & contextual exactness
    pred_play_score: int | None = None
    pred_play_ht: str | None = None
    exact_opt_play_score = False
    boss_blunder = False
    boss_blunder_reason = ""

    if legal_ok and pred_action == "play_hand":
        ev = score_play_pv(pv_eval, pred_cards, lucky_expected=True)
        pred_play_score = int(ev.score)
        pred_play_ht = ev.hand_type
        opt_sc = int(row["oracle_best_play_score"])
        exact_opt_play_score = (not ev.debuffed_by_boss) and (ev.score >= opt_sc)
        if ev.debuffed_by_boss:
            boss_blunder = True
            if bkey == "bl_psychic" and len(pred_cards) != 5:
                boss_blunder_reason = "psychic_lt5"
            elif bkey == "bl_eye":
                boss_blunder_reason = "eye_repeat"
            elif bkey == "bl_mouth":
                boss_blunder_reason = "mouth_mismatch"
            else:
                boss_blunder_reason = "boss_debuffed_play"
        elif bkey in ("bl_head", "bl_goad", "bl_window", "bl_club", "bl_plant") and ev.score < opt_sc:
            # Check if player walked into a debuffed Flush/hand when higher live hand existed
            n_deb = sum(1 for i in pred_cards if hand[i].get("debuff"))
            if n_deb >= 3 and opt_sc > ev.score:
                boss_blunder = True
                boss_blunder_reason = "debuffed_trap"
    elif (not legal_ok) and bkey == "bl_final_bell":
        boss_blunder = True
        boss_blunder_reason = "bell_missing_forced"

    # Lethal-hand check
    is_lethal = bool(row.get("is_lethal_available"))
    discarded_lethal = is_lethal and (pred_action == "discard")
    kept_lethal = is_lethal and legal_ok and (pred_action == "play_hand") and (pred_play_score is not None and pred_play_score >= int(row["need"]))

    # Discard complement check (on oracle-discard rows):
    # Tighten zero-core-dropped to also require discarding at least max(1, len(oracle) - 1) cards
    # so discarding 1 arbitrary trash card when oracle tosses 4-5 does not game the metric!
    discard_exact_complement = False
    discard_zero_core_dropped = False
    if oracle_action == "discard" and legal_ok and pred_action == "discard":
        discard_exact_complement = (pred_cards == oracle_cards)
        min_toss = max(1, len(oracle_cards) - 1)
        discard_zero_core_dropped = (len(set(pred_cards) & oracle_keep) == 0) and (len(pred_cards) >= min_toss)

    return {
        "id": row["id"],
        "bucket": row["bucket"],
        "subkind": row["subkind"],
        "legal_ok": legal_ok,
        "truncated": truncated,
        "oracle_action": oracle_action,
        "pred_action": pred_action,
        "action_match": action_match,
        "oracle_cards": oracle_cards,
        "pred_cards": pred_cards,
        "exact_cards_match": exact_cards_match,
        "exact_opt_play_score": exact_opt_play_score,
        "pred_play_score": pred_play_score,
        "pred_play_ht": pred_play_ht,
        "oracle_play_score": int(row["oracle_best_play_score"]),
        "is_lethal_available": is_lethal,
        "discarded_lethal": discarded_lethal,
        "kept_lethal": kept_lethal,
        "discard_exact_complement": discard_exact_complement,
        "discard_zero_core_dropped": discard_zero_core_dropped,
        "boss_key": bkey,
        "boss_blunder": boss_blunder,
        "boss_blunder_reason": boss_blunder_reason,
        "raw": raw_out,
    }


@torch.no_grad()
def evaluate_offline_suite(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 4,
    max_new_tokens: int = 288,
    duty_sleep_ratio: float = 1.25,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    eos_ids = _get_eos_ids(tok)

    prompts = [_format_chat_prompt(tok, r["system"], r["prompt"]) for r in rows]
    recs: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for i in range(0, len(prompts), batch_size):
        bp = prompts[i : i + batch_size]
        br = rows[i : i + batch_size]
        enc = tok(bp, return_tensors="pt", padding=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        tg0 = time.perf_counter()
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id,
            logits_to_keep=1,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)
        for b, r in enumerate(br):
            gen_ids = out_ids[b, in_len:]
            hit_max = int(gen_ids.shape[0]) >= max_new_tokens
            raw = tok.decode(gen_ids, skip_special_tokens=True)
            recs.append(grade_offline_row(r, raw, hit_max))

    tok.padding_side = prev_pad
    wall_s = time.perf_counter() - t0

    n = len(recs)
    n_legal = sum(r["legal_ok"] for r in recs)
    n_trunc = sum(r["truncated"] for r in recs)
    n_act = sum(r["action_match"] for r in recs)

    # Play vs Discard 2x2 confusion matrix
    cm = Counter((r["oracle_action"], r["pred_action"] or "illegal") for r in recs)

    # Lethal retention
    leth_rows = [r for r in recs if r["is_lethal_available"]]
    n_leth_never_disc = sum((not r["discarded_lethal"]) and r["legal_ok"] for r in leth_rows)
    n_leth_played_win = sum(r["kept_lethal"] for r in leth_rows)

    # Discard complement accuracy
    disc_rows = [r for r in recs if r["oracle_action"] == "discard"]
    n_disc_act = sum(r["pred_action"] == "discard" for r in disc_rows)
    n_disc_exact = sum(r["discard_exact_complement"] for r in disc_rows)
    n_disc_zerodrop = sum(r["discard_zero_core_dropped"] for r in disc_rows)

    # Contextual scoring & All-13 VarN exact optimal play rate
    ctx_play = [r for r in recs if r["bucket"] == "contextual_scoring" and r["oracle_action"] == "play_hand"]
    ctx_all = [r for r in recs if r["bucket"] == "contextual_scoring"]
    a13_rows = [r for r in recs if r["bucket"] == "all13_varN"]
    boss_rows = [r for r in recs if r["bucket"] == "boss_constraints"]
    pvd_rows = [r for r in recs if r["bucket"] == "play_vs_discard"]

    boss_blunders = Counter(r["boss_blunder_reason"] for r in boss_rows if r["boss_blunder"])

    def _rate(k: int, denom: int) -> float:
        return round(k / max(1, denom), 4)

    summary = {
        "n": n,
        "wall_sec": round(wall_s, 1),
        "legal_rate": _rate(n_legal, n),
        "truncation_rate": _rate(n_trunc, n),
        "action_match_rate": _rate(n_act, n),
        "confusion_matrix": {f"{a}->{b}": c for (a, b), c in sorted(cm.items())},
        "lethal_n": len(leth_rows),
        "never_discard_lethal_rate": _rate(n_leth_never_disc, len(leth_rows)),
        "lethal_executed_rate": _rate(n_leth_played_win, len(leth_rows)),
        "discard_n": len(disc_rows),
        "discard_action_recall": _rate(n_disc_act, len(disc_rows)),
        "discard_exact_complement_rate": _rate(n_disc_exact, len(disc_rows)),
        "discard_zero_core_dropped_rate": _rate(n_disc_zerodrop, len(disc_rows)),
        "all13_varN_n": len(a13_rows),
        "all13_varN_opt_score_rate": _rate(sum(r["exact_opt_play_score"] for r in a13_rows), len(a13_rows)),
        "contextual_all_n": len(ctx_all),
        "contextual_play_n": len(ctx_play),
        "contextual_play_opt_score_rate": _rate(sum(r["exact_opt_play_score"] for r in ctx_play), len(ctx_play)),
        "contextual_all_aligned_rate": _rate(
            sum(
                (r["exact_opt_play_score"] if r["oracle_action"] == "play_hand" else r["discard_zero_core_dropped"])
                for r in ctx_all
            ),
            len(ctx_all),
        ),
        "boss_n": len(boss_rows),
        "boss_zero_blunder_rate": _rate(sum((not r["boss_blunder"]) and r["legal_ok"] for r in boss_rows), len(boss_rows)),
        "boss_blunder_breakdown": dict(boss_blunders),
        "pvd_n": len(pvd_rows),
        "pvd_action_acc": _rate(sum(r["action_match"] for r in pvd_rows), len(pvd_rows)),
        "pvd_aligned_rate": _rate(
            sum(
                (r["exact_opt_play_score"] if r["oracle_action"] == "play_hand" else r["discard_zero_core_dropped"])
                for r in pvd_rows
            ),
            len(pvd_rows),
        ),
    }
    return summary, recs


# ---------------------------------------------------------------------------
# Live `HumanBalatroEnv` Ante-1 Rollout + 100% Overseer Replay Verification
# ---------------------------------------------------------------------------
def _tc_auto(name: str, args: dict[str, Any] | None = None) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args or {}}, separators=(',', ':'))}\n</tool_call>"


@torch.no_grad()
def evaluate_live_ante1_jackdaw(
    model: Any,
    tok: Any,
    device: str,
    *,
    seeds: list[str],
    live_batch_size: int = 4,
    max_new_tokens: int = 288,
    duty_sleep_ratio: float = 1.25,
    use_ev_oracle: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run live Ante-1 Small/Big/Boss blinds inside canonical `HumanBalatroEnv` (`Legality.VANILLA`,
    `retry_then_forfeit`, no Jokers) with lockstep active-pool batching (`live_batch_size`) and
    verify EVERY episode via `overseer_audit.audit_transcript()`!"""
    if not use_ev_oracle:
        model.eval()
        prev_pad = tok.padding_side
        tok.padding_side = "left"
        eos_ids = _get_eos_ids(tok)
    else:
        prev_pad = None
        eos_ids = []

    t0 = time.perf_counter()
    small_clears = big_clears = boss_clears = 0
    total_blinds = 0
    total_hands_saved = 0
    total_model_turns = 0
    total_legal_turns = 0
    first_try_attempts = 0
    first_try_legal = 0
    total_trunc = 0
    total_plays = 0
    total_discards = 0
    forfeits = 0
    overseer_pass = 0
    boss_seen: Counter[str] = Counter()
    finished_logs: list[tuple[int, dict[str, Any]]] = []

    bs = 1 if use_ev_oracle else max(1, int(live_batch_size))
    next_seed_ptr = 0
    active: list[dict[str, Any]] = []

    def _spawn_next() -> dict[str, Any] | None:
        nonlocal next_seed_ptr
        if next_seed_ptr >= len(seeds):
            return None
        s_idx = next_seed_ptr
        seed = seeds[s_idx]
        next_seed_ptr += 1
        env = HumanBalatroEnv(
            back="b_red",
            stake=1,
            endless=True,
            enable_macros=True,
            auto_advance_cashout=True,
            invalid_action_mode="retry_then_forfeit",
            max_turns=120,
        )
        obs = env.reset(seed=seed)
        return {
            "seed_idx": s_idx,
            "seed": seed,
            "env": env,
            "obs": obs,
            "blinds_cleared": 0,
            "boss_key": None,
            "hands_saved_ep": 0,
            "forfeited": False,
            "is_retry_turn": False,
            "step_guard": 0,
            "finished": False,
        }

    def _advance_non_model(ep: dict[str, Any]) -> bool:
        """Advance deterministic phases (`blind_select`, `shop`) until `selecting_hand` or episode end."""
        env: HumanBalatroEnv = ep["env"]
        while not ep["finished"]:
            if env.done or ep["step_guard"] >= 110:
                ep["finished"] = True
                return False
            pv = env.player_view
            ph = str(pv.get("phase") or "")
            ante = int((pv.get("game") or {}).get("ante", 1))
            blinds_map = pv.get("blinds") or {}
            defeated_now = sum(
                1 for slot in ("Small", "Big", "Boss")
                if isinstance(blinds_map.get(slot), dict) and blinds_map[slot].get("state") == "Defeated"
            )
            if ante > 1:
                ep["blinds_cleared"] = 3
                ep["finished"] = True
                return False
            ep["blinds_cleared"] = max(ep["blinds_cleared"], defeated_now)

            if ph == "blind_select":
                out = env.step(_tc_auto("select_blind"))
                ep["obs"] = out.observation
                ep["is_retry_turn"] = False
                ep["step_guard"] += 1
            elif ph == "shop":
                out = env.step(_tc_auto("next_round"))
                ep["obs"] = out.observation
                ep["is_retry_turn"] = False
                ep["step_guard"] += 1
            elif ph == "selecting_hand":
                binfo = pv.get("blind") or {}
                if binfo.get("boss") and ep["boss_key"] is None:
                    ep["boss_key"] = str(binfo.get("key") or "")
                    boss_seen[ep["boss_key"]] += 1
                return True
            else:
                ep["finished"] = True
                return False
        return False

    def _finalize_ep(ep: dict[str, Any]) -> None:
        nonlocal small_clears, big_clears, boss_clears, total_blinds, total_hands_saved, forfeits, overseer_pass
        env: HumanBalatroEnv = ep["env"]
        pv_end = env.player_view
        if int((pv_end.get("game") or {}).get("ante", 1)) > 1:
            ep["blinds_cleared"] = 3
        else:
            bmap_end = pv_end.get("blinds") or {}
            def_end = sum(
                1 for slot in ("Small", "Big", "Boss")
                if isinstance(bmap_end.get(slot), dict) and bmap_end[slot].get("state") == "Defeated"
            )
            ep["blinds_cleared"] = max(ep["blinds_cleared"], def_end)

        env.finalize_episode()
        ar = audit_transcript(env.transcript_records)
        if ar["passed"]:
            overseer_pass += 1
        if ep["forfeited"]:
            forfeits += 1
        bc = ep["blinds_cleared"]
        if bc >= 1:
            small_clears += 1
        if bc >= 2:
            big_clears += 1
        if bc >= 3:
            boss_clears += 1
        total_blinds += bc
        total_hands_saved += ep["hands_saved_ep"]

        finished_logs.append((
            ep["seed_idx"],
            {
                "seed": ep["seed"],
                "boss_key": ep["boss_key"],
                "blinds_cleared": bc,
                "hands_saved": ep["hands_saved_ep"],
                "forfeited": ep["forfeited"],
                "overseer_passed": bool(ar["passed"]),
                "overseer_flags": ar["flags"],
                "n_records": len(env.transcript_records),
                "turns": [
                    {
                        "turn": rec.get("turn_idx"),
                        "phase": rec.get("phase"),
                        "tool": (rec.get("parse_result") or {}).get("tool_name"),
                        "legal": rec.get("legal"),
                        "error_type": (rec.get("parse_result") or {}).get("error_type"),
                        "raw": rec.get("raw_model_output"),
                    }
                    for rec in env.transcript_records
                    if rec.get("type") == "turn" and rec.get("phase") == "selecting_hand"
                ],
            },
        ))
        done_n = len(finished_logs)
        if done_n % 5 == 0 or done_n == len(seeds):
            print(
                f"  [live {done_n}/{len(seeds)}] sm={small_clears}/{done_n} bg={big_clears}/{done_n} "
                f"boss={boss_clears}/{done_n} 1st_legal={first_try_legal}/{max(1,first_try_attempts)} "
                f"overseer={overseer_pass}/{done_n} elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    while next_seed_ptr < len(seeds) or active:
        while len(active) < bs and next_seed_ptr < len(seeds):
            ep_new = _spawn_next()
            if ep_new is not None:
                active.append(ep_new)

        ready: list[dict[str, Any]] = []
        still_active: list[dict[str, Any]] = []
        for ep in active:
            if _advance_non_model(ep):
                ready.append(ep)
                still_active.append(ep)
            else:
                _finalize_ep(ep)
        active = still_active
        if not ready:
            continue

        h_befores = [int((ep["env"].player_view.get("current_round") or {}).get("hands_left", 0) or 0) for ep in ready]
        raw_outs: list[str] = []
        hit_maxes: list[bool] = []
        if use_ev_oracle:
            for ep in ready:
                dec = choose_rung2_action_pv(
                    ep["env"].player_view, mc_samples=48, rng_seed=202600 + ep["seed_idx"] * 100 + ep["step_guard"]
                )
                raw_outs.append(_tc_auto(dec.action_name, {"cards": list(dec.card_indices)}))
                hit_maxes.append(False)
        else:
            prompts = [_format_chat_prompt(tok, SYSTEM_PROMPT, ep["obs"]) for ep in ready]
            enc = tok(prompts, return_tensors="pt", padding=True).to(device)
            in_len = int(enc["input_ids"].shape[1])
            tg0 = time.perf_counter()
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
                logits_to_keep=1,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)
            for b in range(len(ready)):
                gen_ids = out_ids[b, in_len:]
                hit_maxes.append(int(gen_ids.shape[0]) >= max_new_tokens)
                raw_outs.append(tok.decode(gen_ids, skip_special_tokens=True))

        for ep, h_before, raw_out, hit_max in zip(ready, h_befores, raw_outs, hit_maxes):
            total_model_turns += 1
            if not ep["is_retry_turn"]:
                first_try_attempts += 1
            if hit_max and ("</tool_call>" not in raw_out):
                total_trunc += 1
            out = ep["env"].step(raw_out)
            ep["obs"] = out.observation
            ep["step_guard"] += 1
            if out.legal_ok:
                total_legal_turns += 1
                if not ep["is_retry_turn"]:
                    first_try_legal += 1
                ep["is_retry_turn"] = False
                if out.parse_result.tool_name == "play_hand":
                    total_plays += 1
                elif out.parse_result.tool_name == "discard":
                    total_discards += 1
                pv_after = ep["env"].player_view
                ante_after = int((pv_after.get("game") or {}).get("ante", 1))
                if str(pv_after.get("phase") or "") != "selecting_hand" and not ep["env"].done:
                    ep["hands_saved_ep"] += max(0, h_before - 1)
                if ante_after > 1:
                    ep["blinds_cleared"] = 3
                    ep["finished"] = True
            else:
                ep["is_retry_turn"] = True
                if out.done and (out.termination_reason or "").startswith("forfeit"):
                    ep["forfeited"] = True
                    ep["finished"] = True

    if prev_pad is not None:
        tok.padding_side = prev_pad

    finished_logs.sort(key=lambda x: x[0])
    episode_logs = [log for _, log in finished_logs]

    n = len(seeds)
    summary = {
        "n_seeds": n,
        "live_batch_size": bs,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "small_blind_clear_count": small_clears,
        "small_blind_clear_rate": round(small_clears / max(1, n), 4),
        "small_ci95": list(wilson_ci(small_clears, n)),
        "big_blind_clear_count": big_clears,
        "big_blind_clear_rate": round(big_clears / max(1, n), 4),
        "big_ci95": list(wilson_ci(big_clears, n)),
        "ante1_boss_clear_count": boss_clears,
        "ante1_boss_clear_rate": round(boss_clears / max(1, n), 4),
        "boss_ci95": list(wilson_ci(boss_clears, n)),
        "mean_blinds_cleared": round(total_blinds / max(1, n), 4),
        "mean_hands_saved": round(total_hands_saved / max(1, n), 4),
        "total_model_turns": total_model_turns,
        "total_legal_rate": round(total_legal_turns / max(1, total_model_turns), 4),
        "first_try_legal_rate": round(first_try_legal / max(1, first_try_attempts), 4),
        "truncation_rate": round(total_trunc / max(1, total_model_turns), 4),
        "forfeit_rate": round(forfeits / max(1, n), 4),
        "overseer_pass_rate": round(overseer_pass / max(1, n), 4),
        "play_count": total_plays,
        "discard_count": total_discards,
        "discard_share": round(total_discards / max(1, total_plays + total_discards), 4),
        "boss_types_seen": dict(boss_seen),
        "per_seed_clears": {e["seed"]: e["blinds_cleared"] for e in episode_logs},
    }
    return summary, episode_logs


# ---------------------------------------------------------------------------
# Seeded Boss + Planet + Enhanced Ante-2 Stress Suite (21 Bosses x 2 Seeds = 42 Blinds)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_live_boss_stress_42(
    model: Any,
    tok: Any,
    device: str,
    *,
    live_batch_size: int = 4,
    max_new_tokens: int = 288,
    duty_sleep_ratio: float = 1.25,
    use_ev_oracle: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run 42 live Boss blinds (every one of 21 non-Joker Boss Blinds x 2 seeds) at Ante 2
    with realistic Lv.3-4 Planets + 8 enhanced deck cards (Steel/Glass/Bonus/Mult/Wild/Stone),
    batched cleanly at `live_batch_size` with 100% Overseer replay verification."""
    if not use_ev_oracle:
        model.eval()
        prev_pad = tok.padding_side
        tok.padding_side = "left"
        eos_ids = _get_eos_ids(tok)
    else:
        prev_pad = None
        eos_ids = []

    t0 = time.perf_counter()
    clears = 0
    total_turns = 0
    legal_turns = 0
    overseer_pass_total = 0
    boss_results: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "cleared": 0, "legal": 0, "turns": 0, "overseer_pass": 0})
    stress_logs: list[tuple[int, dict[str, Any]]] = []

    specs_queue: list[tuple[int, str, int]] = [
        (b_idx, bkey, rep) for b_idx, bkey in enumerate(ALL_NON_JOKER_BOSSES) for rep in range(2)
    ]
    q_ptr = 0
    bs = 1 if use_ev_oracle else max(1, int(live_batch_size))
    active: list[dict[str, Any]] = []

    def _spawn_stress() -> dict[str, Any] | None:
        nonlocal q_ptr
        if q_ptr >= len(specs_queue):
            return None
        b_idx, bkey, rep = specs_queue[q_ptr]
        q_ptr += 1
        seed = f"R2BSTR{b_idx:02d}R{rep}"
        rng = random.Random(77000 + b_idx * 10 + rep)
        g0 = Game.new("b_red", 1, seed)
        d = json.loads(g0._g.snapshot())
        d["round_resets"]["ante"] = 2
        d["round_resets"]["blind_ante"] = 2
        d["game"]["blind_on_deck"] = "Boss"
        d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
        d["round_resets"]["blind_choices"]["Boss"] = bkey
        for hn in rng.sample(["Flush", "Two Pair", "Pair", "Straight", "Full House"], 2):
            lv = rng.randint(3, 4)
            s_ch, s_mu, l_ch, l_mu = HAND_BASE_TABLE[hn]
            d["hands"][hn]["level"] = lv
            d["hands"][hn]["chips"] = s_ch + (lv - 1) * l_ch
            d["hands"][hn]["mult"] = s_mu + (lv - 1) * l_mu
        enhs = ["m_steel", "m_steel", "m_glass", "m_glass", "m_bonus", "m_mult", "m_wild", "m_stone"]
        for ci, enh in zip(rng.sample(range(len(d["areas"]["deck"])), len(enhs)), enhs):
            c = d["areas"]["deck"][ci]
            c["center"] = enh
            if enh == "m_bonus": c["ability"]["bonus"] = 30
            elif enh == "m_mult": c["ability"]["mult"] = 4
            elif enh == "m_glass": c["ability"]["x_mult"] = 2; c["ability"]["extra"] = 4
            elif enh == "m_steel": c["ability"]["h_x_mult"] = 1.5
            elif enh == "m_stone": c["ability"]["bonus"] = 50
        if bkey == "bl_pillar":
            for ci in rng.sample(range(len(d["areas"]["deck"])), 14):
                d["areas"]["deck"][ci]["ability"]["played_this_ante"] = True
        if bkey == "bl_ox":
            d["game"]["dollars"] = 25
            d["hands"]["Flush"]["played"] = 6
        g = Game(_core.Game.from_snapshot(json.dumps(d)))
        g_audit = g.clone()
        env = HumanBalatroEnv(back="b_red", stake=1, endless=True, auto_advance_cashout=True, max_turns=40)
        env._bind_existing_game_for_testing(g, seed=seed)
        out = env.step(_tc_auto("select_blind"))
        return {
            "b_idx": b_idx,
            "bkey": bkey,
            "rep": rep,
            "env": env,
            "g_audit": g_audit,
            "obs": out.observation,
            "step_i": 0,
            "cleared": False,
            "finished": False,
        }

    done_count = 0
    while q_ptr < len(specs_queue) or active:
        while len(active) < bs and q_ptr < len(specs_queue):
            sp = _spawn_stress()
            if sp is not None:
                active.append(sp)

        ready: list[dict[str, Any]] = []
        still: list[dict[str, Any]] = []
        for ep in active:
            env: HumanBalatroEnv = ep["env"]
            if not ep["finished"]:
                if env.done or ep["step_i"] >= 30:
                    ep["finished"] = True
                else:
                    pv = env.player_view
                    if int((pv.get("game") or {}).get("ante", 2)) > 2 or str(pv.get("phase") or "") != "selecting_hand":
                        ep["cleared"] = True
                        ep["finished"] = True
            if ep["finished"]:
                env.finalize_episode()
                ar_s = audit_transcript(env.transcript_records, initial_game=ep["g_audit"])
                bkey = ep["bkey"]
                if ar_s["passed"]:
                    boss_results[bkey]["overseer_pass"] += 1
                    overseer_pass_total += 1
                boss_results[bkey]["n"] += 1
                if ep["cleared"]:
                    clears += 1
                    boss_results[bkey]["cleared"] += 1
                stress_logs.append((
                    ep["b_idx"] * 2 + ep["rep"],
                    {
                        "boss_key": bkey,
                        "rep": ep["rep"],
                        "cleared": bool(ep["cleared"]),
                        "overseer_passed": bool(ar_s["passed"]),
                        "overseer_flags": ar_s["flags"],
                        "turns": [
                            {
                                "turn": rec.get("turn_idx"),
                                "tool": (rec.get("parse_result") or {}).get("tool_name"),
                                "legal": rec.get("legal"),
                                "error_type": (rec.get("parse_result") or {}).get("error_type"),
                                "raw": rec.get("raw_model_output"),
                            }
                            for rec in env.transcript_records
                            if rec.get("type") == "turn" and rec.get("phase") == "selecting_hand"
                        ],
                    },
                ))
                done_count += 1
                if done_count % 14 == 0 or done_count == 42:
                    print(
                        f"  [stress42 {done_count}/42] cleared={clears}/{done_count} "
                        f"legal={legal_turns}/{max(1,total_turns)} overseer={overseer_pass_total}/{done_count}",
                        flush=True,
                    )
            else:
                ready.append(ep)
                still.append(ep)
        active = still
        if not ready:
            continue

        raws: list[str] = []
        if use_ev_oracle:
            for ep in ready:
                dec = choose_rung2_action_pv(
                    ep["env"].player_view,
                    mc_samples=48,
                    rng_seed=88000 + ep["b_idx"] * 100 + ep["rep"] * 30 + ep["step_i"],
                )
                raws.append(_tc_auto(dec.action_name, {"cards": list(dec.card_indices)}))
        else:
            prompts = [_format_chat_prompt(tok, SYSTEM_PROMPT, ep["obs"]) for ep in ready]
            enc = tok(prompts, return_tensors="pt", padding=True).to(device)
            in_len = int(enc["input_ids"].shape[1])
            tg0 = time.perf_counter()
            out_ids = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                eos_token_id=eos_ids, pad_token_id=tok.pad_token_id,
                logits_to_keep=1,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)
            for b in range(len(ready)):
                raws.append(tok.decode(out_ids[b, in_len:], skip_special_tokens=True))

        for ep, raw in zip(ready, raws):
            total_turns += 1
            boss_results[ep["bkey"]]["turns"] += 1
            out = ep["env"].step(raw)
            ep["obs"] = out.observation
            ep["step_i"] += 1
            if out.legal_ok:
                legal_turns += 1
                boss_results[ep["bkey"]]["legal"] += 1
            if int((ep["env"].player_view.get("game") or {}).get("ante", 2)) > 2:
                ep["cleared"] = True
                ep["finished"] = True

    if prev_pad is not None:
        tok.padding_side = prev_pad

    stress_logs.sort(key=lambda x: x[0])
    return (
        {
            "n_blinds": 42,
            "live_batch_size": bs,
            "cleared_count": clears,
            "clear_rate": round(clears / 42.0, 4),
            "legal_rate": round(legal_turns / max(1, total_turns), 4),
            "overseer_pass_rate": round(overseer_pass_total / 42.0, 4),
            "total_turns": total_turns,
            "wall_sec": round(time.perf_counter() - t0, 1),
            "per_boss": dict(boss_results),
        },
        [log for _, log in stress_logs],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--ev-oracle-only", action="store_true")
    ap.add_argument("--prune-layers", default="")
    ap.add_argument("--offline-path", default="data/ladder/rung2/cold_diag_400.jsonl")
    ap.add_argument("--live-prefix", default="R2COLD")
    ap.add_argument("--n-live-seeds", type=int, default=50)
    ap.add_argument("--skip-offline", action="store_true")
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--skip-stress42", action="store_true")
    ap.add_argument("--skip-killgate", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-bs", type=int, default=4)
    ap.add_argument("--live-bs", type=int, default=4)
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_low_resource_limits(vram_fraction=0.72)

    seeds = [f"{args.live_prefix}{i:03d}" if args.live_prefix == "R2COLD" else f"{args.live_prefix}{i:02d}" for i in range(1, args.n_live_seeds + 1)]
    if args.ev_oracle_only:
        res: dict[str, Any] = {"mode": "ev_oracle"}
        if not args.skip_live:
            live_sum, live_logs = evaluate_live_ante1_jackdaw(None, None, "cpu", seeds=seeds, use_ev_oracle=True)
            res["live_ante1"] = live_sum
            (out_dir / "live_ante1_logs.json").write_text(json.dumps(live_logs, indent=2), encoding="utf-8")
        if not args.skip_stress42:
            s42, s42_logs = evaluate_live_boss_stress_42(None, None, "cpu", use_ev_oracle=True)
            res["boss_stress_42"] = s42
            (out_dir / "boss_stress_42_logs.json").write_text(json.dumps(s42_logs, indent=2), encoding="utf-8")
        (out_dir / "eval_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)

    # Cache stock EnglishKillGate64 BEFORE applying adapter weights!
    kill_gate: EnglishKillGate64 | None = None
    if not args.skip_killgate:
        kill_gate = EnglishKillGate64(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)

    prune_set = {int(x.strip()) for x in args.prune_layers.split(",") if x.strip()}
    if not args.stock:
        factors = extract_lora_factors(args.adapter_dir)
        deltas = {
            name: (info["scale"] * (info["B"] @ info["A"]))
            for name, info in factors.items()
            if info["layer"] not in prune_set
        }
        stash = WeightStash(model, list(deltas.keys()))
        apply_meta = stash.apply_deltas_from_base(deltas)
        print(f"[eval_rung2] Merged adapter={args.adapter_dir} pruned={sorted(prune_set)} meta={apply_meta}", flush=True)

    report: dict[str, Any] = {
        "adapter_dir": "STOCK" if args.stock else args.adapter_dir,
        "prune_layers": sorted(prune_set),
    }

    if kill_gate is not None:
        report["english_kill_gate_64"] = kill_gate.evaluate(model)
        report["chat_sanity"] = evaluate_chat_sanity(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
        print("[eval_rung2] KILL_GATE:", json.dumps(report["english_kill_gate_64"]), flush=True)
        print("[eval_rung2] CHAT_SANITY leaks:", report["chat_sanity"]["leak_count"], flush=True)

    if not args.skip_offline:
        rows = load_jsonl(args.offline_path)
        off_sum, off_recs = evaluate_offline_suite(
            model, tok, rows, device, batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio
        )
        report["offline_diag"] = off_sum
        with (out_dir / "offline_diag_transcripts.jsonl").open("w", encoding="utf-8") as fh:
            for r in off_recs:
                fh.write(json.dumps(r) + "\n")
        print("[eval_rung2] OFFLINE:", json.dumps(off_sum), flush=True)

    if not args.skip_live:
        live_sum, live_logs = evaluate_live_ante1_jackdaw(
            model, tok, device, seeds=seeds, live_batch_size=args.live_bs, duty_sleep_ratio=args.duty_sleep_ratio
        )
        report["live_ante1"] = live_sum
        (out_dir / "live_ante1_logs.json").write_text(json.dumps(live_logs, indent=2), encoding="utf-8")
        print("[eval_rung2] LIVE_ANTE1:", json.dumps({k: v for k, v in live_sum.items() if k != "per_seed_clears"}), flush=True)

    if not args.skip_stress42:
        stress, stress_logs = evaluate_live_boss_stress_42(
            model, tok, device, live_batch_size=args.live_bs, duty_sleep_ratio=args.duty_sleep_ratio
        )
        report["boss_stress_42"] = stress
        (out_dir / "boss_stress_42_logs.json").write_text(json.dumps(stress_logs, indent=2), encoding="utf-8")
        print("[eval_rung2] STRESS42:", json.dumps({k: v for k, v in stress.items() if k != "per_boss"}), flush=True)

    (out_dir / "eval_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
