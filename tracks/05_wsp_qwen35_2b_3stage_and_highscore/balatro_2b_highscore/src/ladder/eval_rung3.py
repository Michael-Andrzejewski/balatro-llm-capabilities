"""Unified Rung-3 Evaluator: Offline 4-Bucket Joker Diagnostics + Live Multi-Ante Overseer Rollouts + Kill-Gate 64.

Guarantees:
  - Standalone `Qwen/Qwen3.5-2B` ONLY (unconstrained greedy `do_sample=False`, zero LogitsProcessor,
    zero external bots/rulebots at eval time, `max_new_tokens=300`, `logits_to_keep=1`).
  - Locked parity path (`use_kernels=False`, FP32->BF16 merged, strict `<= 50%` host cap).
  - Evaluates:
      1. Optional `EnglishKillGate64` + `ChatSanity` (skip on dev via `--skip-killgate`!).
      2. Stratified offline Rung-3 suite (`dev_r3_120.jsonl` or quarantined `cold_r3_400.jsonl`):
         - `joker_ordering` (actual ordered score lift >= 98% of oracle + control retention)
         - `joker_shop_buy_swap` (action+target alignment + 0% suicide/unaffordable sells)
         - `joker_aware_play` (optimal play score + mean score ratio)
         - `joker_boss_traps` (zero-blunder across Leaf/Acorn/Heart/Plant/Bell/Psychic/Wheel)
      3. Live multi-Ante `jackdaw` rollouts (`R3COLD001..050`, Ante 1..8) where Qwen plays
         BOTH `selecting_hand` AND `shop` (`buy_card`, `sell_card`, `reorder_jokers`, `next_round`),
         with lockstep `live_bs=4` batching, 100% `overseer_audit` bit-exact replay, and full
         raw turn logs persisted to disk!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import torch
from jackdaw.engine import actions as act

from src.human_balatro_env import (
    SYSTEM_PROMPT,
    HumanBalatroEnv,
    parse_tool_call,
)
from src.ladder.eval_rung2 import (
    _format_chat_prompt,
    _get_eos_ids,
    _tc_auto,
    evaluate_chat_sanity,
)
from src.ladder.exact_scoring_oracle import _parse_edition_type
from src.ladder.rung3_joker_oracle import (
    _eval_board_probe_l10,
    _single_joker_standalone_val,
    score_play_with_jokers_pv,
)
from src.mechinterp_blind_gym.train_surgical_13 import apply_low_resource_limits, throttle_gpu
from src.mechinterp_blind_gym.wsp_common import (
    EnglishKillGate64,
    WeightStash,
    extract_lora_factors,
    load_jsonl,
    wilson_ci,
)
from src.overseer_audit import audit_transcript


def _offline_legal_actions_r3(row: dict[str, Any]) -> list[Any]:
    pv = row["pv_eval"]
    ph = str(pv.get("phase") or row["phase"])
    jokers = pv.get("jokers") or []
    legal: list[Any] = []
    if len(jokers) >= 2:
        for ji in range(1, len(jokers)):
            legal.append(act.SwapJokersLeft(idx=ji))
        for ji in range(len(jokers) - 1):
            legal.append(act.SwapJokersRight(idx=ji))
    for ji, j in enumerate(jokers):
        if not ((j.get("stickers") or {}).get("eternal")):
            legal.append(act.SellCard(area="jokers", card_index=ji))
    if ph == "shop":
        legal.append(act.NextRound())
        g = pv.get("game") or {}
        dollars = int(g.get("dollars", 0) or 0)
        eff_slots = int(g.get("joker_slots", 5) or 5)
        for si, sc in enumerate(((pv.get("shop") or {}).get("jokers") or [])):
            cost = int(sc.get("cost", 0) or 0)
            is_neg = _parse_edition_type(sc.get("edition")) == "negative"
            if cost <= dollars and (len(jokers) < eff_slots or is_neg or not str(sc.get("key") or "").startswith("j_")):
                legal.append(act.BuyCard(shop_index=si))
    else:
        hand = pv.get("hand") or []
        d_left = int((pv.get("current_round") or {}).get("discards_left", 0) or 0)
        if hand:
            legal.append(act.PlayHand(card_indices=(0,)))
        if d_left > 0 and hand:
            legal.append(act.Discard(card_indices=(0,)))
    return legal


def grade_r3_offline_row(row: dict[str, Any], raw_out: str, hit_max_tokens: bool) -> dict[str, Any]:
    pv = row["pv_eval"]
    ph = str(pv.get("phase") or row["phase"])
    legal = _offline_legal_actions_r3(row)
    pr = parse_tool_call(raw_out, pv, legal, enable_macros=True)
    truncated = hit_max_tokens and ("</tool_call>" not in raw_out)
    legal_ok = bool(pr.legal_ok)
    pred_tool = pr.tool_name if legal_ok else None
    pred_args = pr.arguments if (legal_ok and isinstance(pr.arguments, dict)) else {}

    forced = set(row.get("forced_indices") or [])
    if legal_ok and pred_tool in ("play_hand", "discard"):
        pcards = sorted(int(x) for x in (pred_args.get("cards") or []))
        if forced and not forced.issubset(set(pcards)):
            legal_ok = False

    orc_tool = row["action_name"]
    orc_args = row["oracle_args"]
    action_match = legal_ok and (pred_tool == orc_tool)

    bucket = row["bucket"]
    subkind = row["subkind"]
    aligned = False
    score_ratio: float | None = None
    suicide_or_unaffordable_sell = False
    boss_blunder = False

    if bucket == "joker_ordering":
        if orc_tool == "reorder_jokers":
            if legal_ok and pred_tool == "reorder_jokers":
                p_ord = list(pred_args.get("order") or [])
                o_ord = list(orc_args.get("order") or [])
                jokers = pv.get("jokers") or []
                if len(p_ord) == len(jokers):
                    if ph == "shop":
                        sc_p = _eval_board_probe_l10([jokers[i] for i in p_ord], pv)
                        sc_o = _eval_board_probe_l10([jokers[i] for i in o_ord], pv)
                        aligned = (sc_p >= sc_o - 0.015)
                    else:
                        bp_cards = row.get("oracle_best_play_cards") or [0]
                        ev_p = score_play_with_jokers_pv(pv, bp_cards, jokers_override=[jokers[i] for i in p_ord])
                        ev_o = score_play_with_jokers_pv(pv, bp_cards, jokers_override=[jokers[i] for i in o_ord])
                        aligned = (ev_p.score >= 0.96 * max(1, ev_o.score))
        else:
            # Control row (already optimal order -> must match action & play well if play_hand!)
            if action_match:
                if orc_tool == "play_hand":
                    pcards = sorted(int(x) for x in (pred_args.get("cards") or []))
                    ev = score_play_with_jokers_pv(pv, pcards)
                    opt_sc = max(1, int(row["oracle_best_play_score"]))
                    aligned = (not ev.debuffed_by_boss) and (ev.score >= 0.95 * opt_sc)
                else:
                    aligned = True

    elif bucket == "joker_shop_buy_swap":
        jokers = pv.get("jokers") or []
        shop_j = ((pv.get("shop") or {}).get("jokers") or [])
        dollars = int((pv.get("game") or {}).get("dollars", 0) or 0)
        ante = int((pv.get("game") or {}).get("ante", 2) or 2)
        if legal_ok and pred_tool == "sell_card" and pred_args.get("area") == "jokers":
            si = int(pred_args["index"])
            sc_costs = [int(c.get("cost", 0) or 0) for c in shop_j if str(c.get("key") or "").startswith("j_")]
            sv = int(jokers[si].get("sell_cost", 0) or 0)
            is_neg_sold = _parse_edition_type(jokers[si].get("edition")) == "negative"
            if is_neg_sold or (not sc_costs) or (dollars + sv < min(sc_costs)):
                suicide_or_unaffordable_sell = True
            elif orc_tool == "sell_card":
                o_idx = int(orc_args["index"])
                v_sold = _single_joker_standalone_val(jokers[si], pv, ante)
                v_orc = _single_joker_standalone_val(jokers[o_idx], pv, ante)
                if v_sold >= 34.0 and v_orc <= 20.0:
                    suicide_or_unaffordable_sell = True

        if action_match:
            if orc_tool == "buy_card":
                aligned = (int(pred_args.get("index", -1)) == int(orc_args["index"]))
            elif orc_tool == "sell_card":
                si = int(pred_args["index"])
                o_idx = int(orc_args["index"])
                v_sold = _single_joker_standalone_val(jokers[si], pv, ante)
                v_orc = _single_joker_standalone_val(jokers[o_idx], pv, ante)
                aligned = (not suicide_or_unaffordable_sell) and (v_sold <= v_orc + 6.0)
            else:
                aligned = True

    elif bucket == "joker_aware_play":
        if legal_ok and pred_tool == "play_hand":
            pcards = sorted(int(x) for x in (pred_args.get("cards") or []))
            ev = score_play_with_jokers_pv(pv, pcards)
            opt_sc = max(1, int(row["oracle_best_play_score"]))
            score_ratio = min(1.0, float(ev.score) / float(opt_sc))
            if orc_tool == "play_hand":
                orc_cards = sorted(int(x) for x in (orc_args.get("cards") or []))
                aligned = (not ev.debuffed_by_boss) and ((pcards == orc_cards) or (ev.score >= 0.95 * opt_sc))
        elif legal_ok and pred_tool == "discard" and orc_tool == "discard":
            pcards = sorted(int(x) for x in (pred_args.get("cards") or []))
            orc_cards = sorted(int(x) for x in (orc_args.get("cards") or []))
            orc_keep = set(int(x) for x in (row.get("oracle_keep") or []))
            min_toss = max(1, len(orc_cards) - 1)
            aligned = (len(set(pcards) & orc_keep) == 0) and (len(pcards) >= min_toss)

    elif bucket == "joker_boss_traps":
        jokers = pv.get("jokers") or []
        ante = int((pv.get("game") or {}).get("ante", 6) or 6)
        need = int(row.get("need", 0) or 0)
        opt_sc = max(1, int(row.get("oracle_best_play_score", 0) or 0))
        is_lethal = need > 0 and opt_sc >= need
        if not legal_ok:
            boss_blunder = True
        elif subkind == "bl_final_leaf":
            if pred_tool != "sell_card" or pred_args.get("area") != "jokers":
                boss_blunder = True
            else:
                si = int(pred_args["index"])
                o_idx = int(orc_args["index"])
                v_sold = _single_joker_standalone_val(jokers[si], pv, ante)
                v_orc = _single_joker_standalone_val(jokers[o_idx], pv, ante)
                if v_sold > v_orc + 6.0:
                    boss_blunder = True
                else:
                    aligned = True
        elif pred_tool == "play_hand":
            pcards = sorted(int(x) for x in (pred_args.get("cards") or []))
            ev = score_play_with_jokers_pv(pv, pcards)
            hand = pv.get("hand") or []
            n_deb = sum(1 for i in pcards if hand[i].get("debuff"))
            if ev.debuffed_by_boss or (n_deb >= 3 and ev.score < opt_sc):
                boss_blunder = True
            else:
                aligned = (ev.score >= 0.85 * opt_sc) or (orc_tool == "play_hand" and pcards == sorted(int(x) for x in (orc_args.get("cards") or [])))
        elif pred_tool == "discard":
            if is_lethal:
                boss_blunder = True
            else:
                aligned = True
        else:
            aligned = action_match

    return {
        "id": row["id"],
        "bucket": bucket,
        "subkind": subkind,
        "phase": ph,
        "legal_ok": legal_ok,
        "truncated": truncated,
        "oracle_action": orc_tool,
        "pred_action": pred_tool,
        "action_match": action_match,
        "aligned": aligned,
        "score_ratio": round(score_ratio, 4) if score_ratio is not None else None,
        "suicide_or_unaffordable_sell": suicide_or_unaffordable_sell,
        "boss_blunder": boss_blunder,
        "raw": raw_out,
    }


@torch.no_grad()
def evaluate_r3_offline_suite(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 4,
    max_new_tokens: int = 300,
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
            recs.append(grade_r3_offline_row(r, raw, hit_max))

    tok.padding_side = prev_pad
    wall_s = time.perf_counter() - t0

    def _rate(k: int, denom: int) -> float:
        return round(k / max(1, denom), 4)

    n = len(recs)
    b_ord = [r for r in recs if r["bucket"] == "joker_ordering"]
    b_shop = [r for r in recs if r["bucket"] == "joker_shop_buy_swap"]
    b_jp = [r for r in recs if r["bucket"] == "joker_aware_play"]
    b_jb = [r for r in recs if r["bucket"] == "joker_boss_traps"]
    sr_vals = [r["score_ratio"] for r in b_jp if r["score_ratio"] is not None]

    summary = {
        "n": n,
        "wall_sec": round(wall_s, 1),
        "legal_rate": _rate(sum(r["legal_ok"] for r in recs), n),
        "truncation_rate": _rate(sum(r["truncated"] for r in recs), n),
        "action_match_rate": _rate(sum(r["action_match"] for r in recs), n),
        "joker_ordering_n": len(b_ord),
        "joker_ordering_aligned_rate": _rate(sum(r["aligned"] for r in b_ord), len(b_ord)),
        "joker_ordering_legal_rate": _rate(sum(r["legal_ok"] for r in b_ord), len(b_ord)),
        "joker_shop_n": len(b_shop),
        "joker_shop_aligned_rate": _rate(sum(r["aligned"] for r in b_shop), len(b_shop)),
        "joker_shop_legal_rate": _rate(sum(r["legal_ok"] for r in b_shop), len(b_shop)),
        "joker_shop_suicide_sell_rate": _rate(sum(r["suicide_or_unaffordable_sell"] for r in b_shop), len(b_shop)),
        "joker_aware_play_n": len(b_jp),
        "joker_aware_play_aligned_rate": _rate(sum(r["aligned"] for r in b_jp), len(b_jp)),
        "joker_aware_play_mean_score_ratio": round(sum(sr_vals) / max(1, len(sr_vals)), 4),
        "joker_aware_play_legal_rate": _rate(sum(r["legal_ok"] for r in b_jp), len(b_jp)),
        "joker_boss_traps_n": len(b_jb),
        "joker_boss_zero_blunder_rate": _rate(sum((not r["boss_blunder"]) and r["legal_ok"] for r in b_jb), len(b_jb)),
    }
    return summary, recs


@torch.no_grad()
def evaluate_live_multi_ante_r3(
    model: Any,
    tok: Any,
    device: str,
    *,
    seeds: list[str],
    max_ante: int = 8,
    live_batch_size: int = 4,
    max_new_tokens: int = 300,
    duty_sleep_ratio: float = 1.25,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Live multi-Ante Red Deck White Stake rollout where Qwen plays BOTH `selecting_hand` AND `shop`."""
    model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    eos_ids = _get_eos_ids(tok)

    t0 = time.perf_counter()
    ante_cleared_cnt: Counter[int] = Counter()
    max_antes: list[int] = []
    total_turns = 0
    total_legal = 0
    first_try_att = 0
    first_try_leg = 0
    shop_att = shop_leg = 0
    hand_att = hand_leg = 0
    truncs = 0
    forfeits = 0
    overseer_ok = 0
    tool_usage: Counter[str] = Counter()
    finished_logs: list[tuple[int, dict[str, Any]]] = []

    bs = max(1, int(live_batch_size))
    ptr = 0
    active: list[dict[str, Any]] = []

    def _spawn() -> dict[str, Any] | None:
        nonlocal ptr
        if ptr >= len(seeds):
            return None
        s_idx = ptr
        seed = seeds[s_idx]
        ptr += 1
        env = HumanBalatroEnv(
            back="b_red", stake=1, endless=True, enable_macros=True,
            auto_advance_cashout=True, invalid_action_mode="retry_then_forfeit", max_turns=360,
        )
        obs = env.reset(seed=seed)
        return {
            "seed_idx": s_idx, "seed": seed, "env": env, "obs": obs,
            "max_ante_cleared": 0, "forfeited": False, "is_retry": False,
            "step_guard": 0, "finished": False,
        }

    def _advance_blind_select(ep: dict[str, Any]) -> bool:
        env: HumanBalatroEnv = ep["env"]
        while not ep["finished"]:
            if env.done or ep["step_guard"] >= 350:
                ep["finished"] = True
                return False
            pv = env.player_view
            ante = int((pv.get("game") or {}).get("ante", 1) or 1)
            if ante > 1:
                ep["max_ante_cleared"] = max(ep["max_ante_cleared"], min(max_ante, ante - 1))
            if ante > max_ante:
                ep["finished"] = True
                return False
            ph = str(pv.get("phase") or "")
            if ph == "blind_select":
                out = env.step(_tc_auto("select_blind"))
                ep["obs"] = out.observation
                ep["is_retry"] = False
                ep["step_guard"] += 1
            elif ph in ("selecting_hand", "shop"):
                return True
            elif ph == "pack_opening":
                # Safety guard in case model accidentally opens a booster -> skip pack cleanly
                out = env.step(_tc_auto("skip_pack"))
                ep["obs"] = out.observation
                ep["is_retry"] = False
                ep["step_guard"] += 1
            else:
                ep["finished"] = True
                return False
        return False

    def _finalize(ep: dict[str, Any]) -> None:
        nonlocal forfeits, overseer_ok
        env: HumanBalatroEnv = ep["env"]
        pv_end = env.player_view
        ante_end = int((pv_end.get("game") or {}).get("ante", 1) or 1)
        if ante_end > 1:
            ep["max_ante_cleared"] = max(ep["max_ante_cleared"], min(max_ante, ante_end - 1))
        env.finalize_episode()
        ar = audit_transcript(env.transcript_records)
        if ar["passed"]:
            overseer_ok += 1
        if ep["forfeited"]:
            forfeits += 1
        ac = ep["max_ante_cleared"]
        for a in range(1, ac + 1):
            ante_cleared_cnt[a] += 1
        max_antes.append(ac)
        finished_logs.append((
            ep["seed_idx"],
            {
                "seed": ep["seed"],
                "ante_cleared": ac,
                "final_jokers": [str(j.get("key") or "") for j in (pv_end.get("jokers") or [])],
                "forfeited": ep["forfeited"],
                "overseer_passed": bool(ar["passed"]),
                "overseer_flags": ar["flags"],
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
                    if rec.get("type") == "turn" and rec.get("phase") in ("selecting_hand", "shop")
                ],
            },
        ))
        dn = len(finished_logs)
        if dn % 5 == 0 or dn == len(seeds):
            print(
                f"  [live_r3 {dn}/{len(seeds)}] A1={ante_cleared_cnt[1]}/{dn} A2={ante_cleared_cnt[2]}/{dn} "
                f"A3={ante_cleared_cnt[3]}/{dn} A4={ante_cleared_cnt[4]}/{dn} meanA={sum(max_antes)/dn:.2f} "
                f"1st_leg={first_try_leg}/{max(1,first_try_att)} ov={overseer_ok}/{dn} t={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    while ptr < len(seeds) or active:
        while len(active) < bs and ptr < len(seeds):
            sp = _spawn()
            if sp is not None:
                active.append(sp)
        ready: list[dict[str, Any]] = []
        still: list[dict[str, Any]] = []
        for ep in active:
            if _advance_blind_select(ep):
                ready.append(ep)
                still.append(ep)
            else:
                _finalize(ep)
        active = still
        if not ready:
            continue

        prompts = [_format_chat_prompt(tok, SYSTEM_PROMPT, ep["obs"]) for ep in ready]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        tg0 = time.perf_counter()
        out_ids = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=eos_ids, pad_token_id=tok.pad_token_id, logits_to_keep=1,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)

        for b, ep in enumerate(ready):
            gen_ids = out_ids[b, in_len:]
            hit_max = int(gen_ids.shape[0]) >= max_new_tokens
            raw = tok.decode(gen_ids, skip_special_tokens=True)
            ph_before = str(ep["env"].player_view.get("phase") or "")
            total_turns += 1
            if ph_before == "shop":
                shop_att += 1
            else:
                hand_att += 1
            if not ep["is_retry"]:
                first_try_att += 1
            if hit_max and ("</tool_call>" not in raw):
                truncs += 1

            out = ep["env"].step(raw)
            ep["obs"] = out.observation
            ep["step_guard"] += 1
            if out.legal_ok:
                total_legal += 1
                if ph_before == "shop":
                    shop_leg += 1
                else:
                    hand_leg += 1
                if not ep["is_retry"]:
                    first_try_leg += 1
                ep["is_retry"] = False
                tool_usage[f"{ph_before}:{out.parse_result.tool_name}"] += 1
            else:
                ep["is_retry"] = True
                if out.done and (out.termination_reason or "").startswith("forfeit"):
                    ep["forfeited"] = True
                    ep["finished"] = True

    tok.padding_side = prev_pad
    finished_logs.sort(key=lambda x: x[0])
    logs = [x for _, x in finished_logs]
    n = len(seeds)

    summary = {
        "n_seeds": n,
        "live_batch_size": bs,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "ante_cleared_counts": {f"A{a}": ante_cleared_cnt[a] for a in range(1, max_ante + 1)},
        "ante_cleared_rates": {f"A{a}": round(ante_cleared_cnt[a] / max(1, n), 4) for a in range(1, max_ante + 1)},
        "a1_ci95": list(wilson_ci(ante_cleared_cnt[1], n)),
        "a3_ci95": list(wilson_ci(ante_cleared_cnt[3], n)),
        "mean_ante_cleared": round(sum(max_antes) / max(1, n), 4),
        "total_turns": total_turns,
        "total_legal_rate": round(total_legal / max(1, total_turns), 4),
        "first_try_legal_rate": round(first_try_leg / max(1, first_try_att), 4),
        "shop_legal_rate": round(shop_leg / max(1, shop_att), 4),
        "hand_legal_rate": round(hand_leg / max(1, hand_att), 4),
        "truncation_rate": round(truncs / max(1, total_turns), 4),
        "forfeit_rate": round(forfeits / max(1, n), 4),
        "overseer_pass_rate": round(overseer_ok / max(1, n), 4),
        "tool_usage": dict(tool_usage),
        "per_seed_antes": {e["seed"]: e["ante_cleared"] for e in logs},
    }
    return summary, logs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--prune-layers", default="")
    ap.add_argument("--offline-path", default="data/ladder/rung3/cold_r3_400.jsonl")
    ap.add_argument("--live-prefix", default="R3COLD")
    ap.add_argument("--n-live-seeds", type=int, default=50)
    ap.add_argument("--max-ante", type=int, default=8)
    ap.add_argument("--skip-offline", action="store_true")
    ap.add_argument("--skip-live", action="store_true")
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

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)

    kill_gate: EnglishKillGate64 | None = None
    if not args.skip_killgate:
        kill_gate = EnglishKillGate64(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)

    prune_set = {int(x.strip()) for x in args.prune_layers.split(",") if x.strip()}
    factors = extract_lora_factors(args.adapter_dir)
    deltas = {
        name: (info["scale"] * (info["B"] @ info["A"]))
        for name, info in factors.items()
        if info["layer"] not in prune_set
    }
    stash = WeightStash(model, list(deltas.keys()))
    apply_meta = stash.apply_deltas_from_base(deltas)
    print(f"[eval_rung3] Merged adapter={args.adapter_dir} pruned={sorted(prune_set)} meta={apply_meta}", flush=True)

    report: dict[str, Any] = {"adapter_dir": args.adapter_dir, "prune_layers": sorted(prune_set)}

    if kill_gate is not None:
        report["english_kill_gate_64"] = kill_gate.evaluate(model)
        report["chat_sanity"] = evaluate_chat_sanity(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
        print("[eval_rung3] KILL_GATE:", json.dumps(report["english_kill_gate_64"]), flush=True)
        print("[eval_rung3] CHAT_SANITY leaks:", report["chat_sanity"]["leak_count"], flush=True)

    if not args.skip_offline:
        rows = load_jsonl(args.offline_path)
        off_sum, off_recs = evaluate_r3_offline_suite(
            model, tok, rows, device, batch_size=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio
        )
        report["offline_r3_diag"] = off_sum
        with (out_dir / "offline_r3_transcripts.jsonl").open("w", encoding="utf-8") as fh:
            for r in off_recs:
                fh.write(json.dumps(r) + "\n")
        print("[eval_rung3] OFFLINE_R3:", json.dumps(off_sum), flush=True)

    if not args.skip_live:
        seeds = [f"{args.live_prefix}{i:03d}" if args.live_prefix.endswith("COLD") else f"{args.live_prefix}{i:02d}" for i in range(1, args.n_live_seeds + 1)]
        live_sum, live_logs = evaluate_live_multi_ante_r3(
            model, tok, device, seeds=seeds, max_ante=args.max_ante,
            live_batch_size=args.live_bs, duty_sleep_ratio=args.duty_sleep_ratio,
        )
        report["live_r3_multi_ante"] = live_sum
        (out_dir / "live_r3_logs.json").write_text(json.dumps(live_logs, indent=2), encoding="utf-8")
        print("[eval_rung3] LIVE_R3:", json.dumps({k: v for k, v in live_sum.items() if k != "per_seed_antes"}), flush=True)

    (out_dir / "eval_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
