"""Fast Multi-Core CPU Harvester for 2-Level Prefix-Tree Listwise Soft-Q + HL-Gauss World-Model Training.

Uses Colab's multi-core Xeon CPUs + `AmbitionTeacherPV` (extracting BOTH full legal action logits AND
state value `V(s)`, instead of discarding `k_tot - 1` actions!) + exact `preview_play` combat scores.

Strictly enforces training-seed isolation (`TREE0001..` — never any eval/RNDM/COLD seed!).
Outputs a JSONL where each record is ONE vanilla `HumanBalatroEnv` state with:
  - `obs`, `phase`, `ante`, `blind_chips`, `score_cur`
  - `teacher_value`: scalar `V(s)` from `AmbitionTeacherPV`
  - `leaves`: list of up to `K` diverse legal candidate actions (top teacher moves + exact top
    `preview_play` hands + realistic blunder traps), each with:
      - `tool_name`, `arguments`, `tool_call` (raw `<tool_call>...</tool_call>`)
      - `micro_tag`: ultra-compact ~10-tok semantic commitment tag (for `micro_tag` vs `zero_cot` A/B!)
      - `teacher_logit`, `teacher_prob` (calibrated listwise target distribution)
      - `exact_score`, `log10_score`, `clears_blind` (exact game-physics labels for `play_hand`!)
      - `is_best`, `is_trap`
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.ambition_brain.action_pack import (
    DECK_FEAT_DIM,
    HAND_ORDER,
    MAX_PACK_ACTIONS,
    SWAP_BUY_ATYPE,
    append_swap_buy_actions,
    compute_deck_feats,
    pack_action_table_row,
)
from src.ambition_brain.teacher_pv import (
    AT_SORT_RANK,
    AT_SORT_SUIT,
    AmbitionTeacherPV,
    _encode_view_to_obs_row,
    _translate_to_tool_call,
)
from src.human_balatro_env import HumanBalatroEnv, parse_tool_call
from src.scratchpad_formatter import assert_seed_allowed_for_training

FORBIDDEN_EVAL_PREFIXES = ("RNDM", "COLD", "BENCH", "SEED00", "DEV00", "VAL0")


def _all_legal_plays_preview(env: HumanBalatroEnv, pv: dict[str, Any]) -> list[tuple[float, list[int], str]]:
    """Return all legal combat plays sorted descending by exact `preview_play` score."""
    g = getattr(env, "_game", None)
    hand = pv.get("hand") or []
    if g is None or not hand:
        return []
    hand_n = len(hand)
    blind = pv.get("blind") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    min_k = 5 if (bkey == "bl_psychic" and not disabled and hand_n >= 5) else 1
    forced = [i for i, c in enumerate(hand) if c.get("forced")]
    eye_no = set(blind.get("eye_hands") or []) if (bkey == "bl_eye" and not disabled) else set()
    mouth_only = str(blind.get("mouth_hand") or "") if (bkey == "bl_mouth" and not disabled) else ""

    out: list[tuple[float, list[int], str]] = []
    for k in range(min_k, min(5, hand_n) + 1):
        for comb in combinations(range(hand_n), k):
            if forced and not all(fi in comb for fi in forced):
                continue
            try:
                cr = g.preview_play(list(comb))
            except Exception:
                continue
            ht = str(getattr(cr, "hand_type", "High Card"))
            if eye_no and ht in eye_no:
                continue
            if mouth_only and ht != mouth_only:
                continue
            sc = float(getattr(cr, "total", getattr(cr, "score", 0)) or 0)
            out.append((sc, list(comb), ht))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def _fmt_score_short(sc: float) -> str:
    if sc >= 1e6:
        return f"{sc / 1e6:.1f}M"
    if sc >= 1e4:
        return f"{sc / 1e3:.0f}k"
    if sc >= 1e3:
        return f"{sc / 1e3:.1f}k"
    return f"{int(round(sc))}"


def _make_micro_tag(
    phase: str,
    tname: str,
    targs: dict[str, Any],
    exact_score: float | None,
    hand_type: str | None,
    need: float,
    pv: dict[str, Any],
) -> str:
    """Ultra-compact (~8-14 tok) strategic commitment tag before `<tool_call>`."""
    if tname == "play_hand":
        ht = (hand_type or "Hand").replace(" ", "")
        sc_s = _fmt_score_short(exact_score or 0.0)
        nd_s = _fmt_score_short(max(0.0, need))
        ok = ">=" if (exact_score or 0.0) >= need else "<"
        return f"Play:{ht}~{sc_s}{ok}{nd_s}"
    if tname == "discard":
        return f"Disc:{len(targs.get('cards') or [])}c"
    if phase == "shop":
        dol = int((pv.get("game") or {}).get("dollars", 0) or 0)
        js = len(pv.get("jokers") or [])
        jlim = int(((pv.get("game") or {}).get("joker_limit", 5)) or 5)
        return f"Shop:${dol},J{js}/{jlim}:{tname}"
    if phase == "pack_opening":
        return f"Pack:{tname}"
    return f"Act:{tname}"


@torch.no_grad()
def _teacher_eval_all_actions(
    teacher: AmbitionTeacherPV,
    pv: dict[str, Any],
    legal: list[Any],
    slot_id: int,
) -> tuple[float, list[dict[str, Any]]]:
    """Return `(teacher_value, ranked_legal_actions)` with exact teacher logits for EVERY legal action."""
    phase = str(pv.get("phase") or "")
    vg = teacher._get_view_game(slot_id, pv)
    obs_row = _encode_view_to_obs_row(vg, pv, enrich_pv=teacher.enrich_pv)

    rplay = np.zeros((1, 12), dtype=np.float32)
    if teacher.use_rs and phase == "selecting_hand":
        hands_pv = pv.get("hands") or {}
        for h_idx, h_name in enumerate(HAND_ORDER):
            rplay[0, h_idx] = 1.0 if (hands_pv.get(h_name) or {}).get("played_this_round", 0) > 0 else 0.0

    deckf = np.zeros((1, DECK_FEAT_DIM), dtype=np.float32)
    if teacher.use_ef:
        compute_deck_feats(vg, deckf[0])

    raw_tbl, teacher._rng_state = vg._g.action_table(teacher._rng_state)
    filtered = [a for a in raw_tbl if not (15 <= a[0] <= 20)]
    if filtered:
        raw_tbl = filtered

    apack = np.zeros((1, MAX_PACK_ACTIONS), dtype=np.int32)
    k_prim = pack_action_table_row(raw_tbl, apack[0])
    if teacher.use_sb and phase == "shop":
        k_tot = append_swap_buy_actions(vg, obs_row, apack[0], k_prim)
    else:
        k_tot = k_prim

    obs_t = torch.from_numpy(obs_row).unsqueeze(0).to(teacher.device)
    ap_t = torch.from_numpy(apack[:, : max(1, k_tot)]).to(teacher.device)
    rp_t = torch.from_numpy(rplay).to(teacher.device) if teacher.use_rs else None
    df_t = torch.from_numpy(deckf).to(teacher.device) if teacher.use_ef else None

    logits, value = teacher.model(obs_t, ap_t, round_played=rp_t, deck_feats=df_t)
    val_f = float(value.reshape(-1)[0].item()) if value is not None else 0.0
    logits_np = logits[0, : max(1, k_tot)].float().cpu().numpy()
    order = np.argsort(-logits_np).tolist()

    actions: list[dict[str, Any]] = []
    seen_tc: set[str] = set()
    for ai in order:
        pw = int(apack[0, ai])
        atype = (pw >> 17) & 0x3F
        if atype == SWAP_BUY_ATYPE and ai >= k_prim:
            sell_j = ((pw >> 12) & 0x1F) - 1
            tname, targs = "sell_card", {"area": "jokers", "index": sell_j}
        else:
            if ai >= len(raw_tbl):
                continue
            t, e, c = raw_tbl[ai]
            tr = _translate_to_tool_call(t, e, c)
            if tr is None:
                continue
            tname, targs = tr
        tc = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
        if tc in seen_tc:
            continue
        p_ok = parse_tool_call(tc, pv, legal, enable_macros=True)
        if not p_ok.legal_ok:
            continue
        seen_tc.add(tc)
        actions.append(
            {
                "tool_name": tname,
                "arguments": targs,
                "tool_call": tc,
                "teacher_logit": float(logits_np[ai]),
                "vanilla_actions": p_ok.vanilla_actions,
            }
        )
        # Keep top 24 unique legal moves from teacher before compacting to K
        if len(actions) >= 24:
            break
    return val_f, actions


def _worker_harvest(args_tuple: tuple[int, list[str], str, int, float, int]) -> list[dict[str, Any]]:
    wid, seeds, ckpt_path, max_k, tau, max_states_per_worker = args_tuple
    torch.set_num_threads(1)
    teacher = AmbitionTeacherPV(Path(ckpt_path), device="cpu")
    records: list[dict[str, Any]] = []

    for seed in seeds:
        if len(records) >= max_states_per_worker:
            break
        for bad_p in FORBIDDEN_EVAL_PREFIXES:
            assert not seed.upper().startswith(bad_p), f"Forbidden eval seed {seed}"
        assert_seed_allowed_for_training(seed)

        env = HumanBalatroEnv(
            back="b_red", stake=1, endless=False, max_turns=320,
            invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True, enable_macros=True,
        )
        obs = env.reset(seed=seed, run_id=f"tr_{seed}", model_id="tree_harv", checkpoint_path="", decoding={})
        teacher.reset_slot(0)

        while not env.done and len(records) < max_states_per_worker:
            pv = env.player_view
            legal = env.legal_actions
            phase = str(pv.get("phase") or "")
            g_info = pv.get("game") or {}
            ante = int(g_info.get("ante", 1) or 1)
            blind = pv.get("blind") or {}
            b_chips = float(blind.get("chips", 0) or 0)
            cur_chips = float(g_info.get("chips", 0) or 0)
            need = max(0.0, b_chips - cur_chips)

            val_f, ranked = _teacher_eval_all_actions(teacher, pv, legal, slot_id=0)
            if not ranked:
                break

            # Build K diverse leaves with exact physics + trap negatives!
            play_map: dict[tuple[int, ...], tuple[float, str]] = {}
            all_plays: list[tuple[float, list[int], str]] = []
            if phase == "selecting_hand":
                all_plays = _all_legal_plays_preview(env, pv)
                for sc, cards, ht in all_plays:
                    play_map[tuple(sorted(cards))] = (sc, ht)

            # Take top K-2 from teacher
            chosen: list[dict[str, Any]] = []
            seen_tc: set[str] = set()
            for a in ranked[: max(2, max_k - 2)]:
                chosen.append(dict(a, is_trap=False))
                seen_tc.add(a["tool_call"])

            # In combat: ALWAYS include #1 exact highest-scoring preview_play (even if teacher preferred discard!)
            # AND include 1-2 realistic low-scoring trap plays so the model learns exact score ordering!
            if phase == "selecting_hand" and all_plays:
                best_sc, best_cards, best_ht = all_plays[0]
                best_tc = f'<tool_call>\n{json.dumps({"name": "play_hand", "arguments": {"cards": sorted(best_cards)}}, separators=(",", ":"))}\n</tool_call>'
                top_logit = chosen[0]["teacher_logit"]
                if best_tc not in seen_tc:
                    # If #1 exact play clears the blind immediately, boost it to match/beat top teacher logit!
                    lgt = (top_logit + 2.0) if (best_sc >= need and need > 0) else (top_logit - 1.5)
                    chosen.append({
                        "tool_name": "play_hand",
                        "arguments": {"cards": sorted(best_cards)},
                        "tool_call": best_tc,
                        "teacher_logit": float(lgt),
                        "is_trap": False,
                    })
                    seen_tc.add(best_tc)
                elif best_sc >= need and need > 0:
                    # Lethal override: never discard when exact #1 play clears the blind right now!
                    for ch in chosen:
                        if ch["tool_call"] == best_tc:
                            ch["teacher_logit"] = max(ch["teacher_logit"], top_logit + 1.5)

                # Add 2 weak/mediocre trap plays (e.g. 25th percentile & worst 1-card play) for sharp physics contrast!
                trap_idxs = []
                if len(all_plays) >= 4:
                    trap_idxs.append(len(all_plays) // 2)
                if len(all_plays) >= 2:
                    trap_idxs.append(len(all_plays) - 1)
                min_lgt = min(c["teacher_logit"] for c in chosen)
                for ti in trap_idxs:
                    if len(chosen) >= max_k:
                        break
                    t_sc, t_cards, _ = all_plays[ti]
                    t_tc = f'<tool_call>\n{json.dumps({"name": "play_hand", "arguments": {"cards": sorted(t_cards)}}, separators=(",", ":"))}\n</tool_call>'
                    if t_tc not in seen_tc:
                        chosen.append({
                            "tool_name": "play_hand",
                            "arguments": {"cards": sorted(t_cards)},
                            "tool_call": t_tc,
                            "teacher_logit": float(min_lgt - 4.0),
                            "is_trap": True,
                        })
                        seen_tc.add(t_tc)
            else:
                # Non-combat (shop/pack/blind): fill remaining slots up to max_k with lower-ranked legal moves!
                for a in ranked[len(chosen) : max_k]:
                    if a["tool_call"] not in seen_tc:
                        chosen.append(dict(a, is_trap=False))
                        seen_tc.add(a["tool_call"])

            # Truncate to max_k and compute calibrated soft-Q target distribution!
            chosen.sort(key=lambda x: x["teacher_logit"], reverse=True)
            chosen = chosen[:max_k]

            if len(chosen) >= 2:
                lgts = np.array([c["teacher_logit"] for c in chosen], dtype=np.float64)
                lgts = (lgts - lgts.max()) / max(0.1, float(tau))
                probs = np.exp(lgts)
                probs = probs / probs.sum()

                leaf_recs = []
                for idx_c, (c, pr) in enumerate(zip(chosen, probs.tolist())):
                    ex_sc = None
                    ht_s = None
                    log_sc = None
                    clr = None
                    if c["tool_name"] == "play_hand":
                        ck = tuple(sorted(int(x) for x in (c["arguments"].get("cards") or [])))
                        if ck in play_map:
                            ex_sc, ht_s = play_map[ck]
                            log_sc = round(math.log10(1.0 + max(0.0, ex_sc)), 4)
                            clr = 1.0 if (ex_sc >= need and need > 0) else 0.0
                    mtag = _make_micro_tag(phase, c["tool_name"], c["arguments"], ex_sc, ht_s, need, pv)
                    leaf_recs.append({
                        "tool_name": c["tool_name"],
                        "arguments": c["arguments"],
                        "tool_call": c["tool_call"],
                        "micro_tag": mtag,
                        "teacher_logit": round(float(c["teacher_logit"]), 4),
                        "teacher_prob": round(float(pr), 6),
                        "log10_score": log_sc,
                        "clears_blind": clr,
                        "is_trap": bool(c.get("is_trap", False)),
                    })

                records.append({
                    "seed": seed,
                    "phase": phase,
                    "ante": ante,
                    "blind_chips": b_chips,
                    "score_cur": cur_chips,
                    "teacher_value": round(val_f, 4),
                    "obs": obs,
                    "best_idx": 0,
                    "leaves": leaf_recs,
                })

            # Step env using the #1 chosen action (keep tracker synchronized!)
            best_tc_exec = chosen[0]["tool_call"]
            p_exec = parse_tool_call(best_tc_exec, pv, legal, enable_macros=True)
            if p_exec.legal_ok:
                teacher._step_tracker(0, p_exec.vanilla_actions)
            outcome = env.step(best_tc_exec)
            obs = outcome.observation

    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest multi-action Prefix-Tree Soft-Q + World-Model dataset")
    ap.add_argument("--ambition-ckpt", type=str, default=str(REPO_ROOT / "checkpoints" / "ambition_teacher" / "exp24_best_model.pt"))
    ap.add_argument("--out-jsonl", type=str, required=True)
    ap.add_argument("--n-seeds", type=int, default=80)
    ap.add_argument("--seed-prefix", type=str, default="TREE")
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--target-states", type=int, default=4500)
    ap.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 1)))
    args = ap.parse_args()

    t0 = time.perf_counter()
    seeds = [f"{args.seed_prefix}{i:04d}" for i in range(1, int(args.n_seeds) + 1)]
    n_w = min(int(args.workers), len(seeds))
    per_w = math.ceil(int(args.target_states) / n_w)
    chunks = [seeds[i::n_w] for i in range(n_w)]
    tasks = [(w, chunks[w], args.ambition_ckpt, int(args.max_k), float(args.tau), per_w) for w in range(n_w)]

    print(f"[harvest_tree] Harvesting up to {args.target_states} multi-action states (K={args.max_k}, tau={args.tau}) across {n_w} workers...", flush=True)
    if n_w > 1:
        with mp.Pool(processes=n_w) as pool:
            parts = pool.map(_worker_harvest, tasks)
    else:
        parts = [_worker_harvest(tasks[0])]

    all_recs = [r for p in parts for r in p][: int(args.target_states)]
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")

    dt = time.perf_counter() - t0
    phases: dict[str, int] = {}
    tot_leaves = 0
    for r in all_recs:
        phases[r["phase"]] = phases.get(r["phase"], 0) + 1
        tot_leaves += len(r["leaves"])
    print(f"[harvest_tree] DONE -> {out_p} | states={len(all_recs)} | total_leaves={tot_leaves} "
          f"(avg_K={tot_leaves/max(1,len(all_recs)):.2f}) | phases={phases} | {dt:.1f}s ({len(all_recs)/max(0.1,dt):.1f} states/s)", flush=True)


if __name__ == "__main__":
    main()
