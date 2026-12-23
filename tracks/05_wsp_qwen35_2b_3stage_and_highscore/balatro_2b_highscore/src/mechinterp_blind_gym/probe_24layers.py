"""Step 1 Diagnostic: Stock Qwen/Qwen3.5-2B Behavioral Baseline + 24-Layer GDN vs Full-Attention Probes.

Strictly enforces <= 50% host resource usage:
  - CPU: <= 2 threads (`OMP/MKL/torch`), Windows `BELOW_NORMAL_PRIORITY_CLASS`
  - GPU: `bs=1`, `no_grad()`, VRAM fraction <= 0.62, adaptive sleep (`>= 1.25x` GPU step time
    -> GPU compute duty cycle <= 44%, keeping Windows desktop smooth!)
  - RAM: frees BF16 GPU model completely before running CPU dual-ridge probes.

Outputs under `results/mechinterp_blind_gym/`:
  - `baseline_direct_200.jsonl`: full 200-hand greedy direct outputs + exact Balatro grading
  - `baseline_think_40.jsonl`: 40-hand stratified `<think>` outputs + exact grading
  - `acts_200.pt`: cached FP16 `[24, 200, 2048]` resid / attn_delta / mlp_delta at `t_last`
  - `diagnostic_report.json`: complete layer-by-layer GDN vs Full-Attention probe tables
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Hard <= 50% CPU thread cap BEFORE importing torch/numpy
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import numpy as np
import torch

from src.mechinterp_blind_gym.gym_dataset import (
    RANKS,
    RANK_VAL,
    SUITS,
    evaluate_balatro_subset,
)

GQA_LAYERS = {3, 7, 11, 15, 19, 23}
HAND_CLASSES = ("Flush", "Straight", "Full House", "Two Pair")


def apply_low_resource_limits(vram_fraction: float = 0.62) -> None:
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            h = k32.GetCurrentProcess()
            k32.SetPriorityClass(h, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction), 0)


def throttle_gpu(gpu_elapsed: float, ratio: float = 1.25, min_sleep: float = 0.05) -> None:
    """Keep GPU compute duty-cycle <= 1/(1+ratio) (~44% at ratio=1.25)."""
    sleep_s = max(min_sleep, ratio * max(0.0, gpu_elapsed))
    time.sleep(sleep_s)


def parse_model_json(raw_text: str) -> dict[str, Any]:
    """Parse JSON response from model output (handles optional </think> prefix or markdown fences)."""
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()

    # Find first JSON object
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return {"valid_json": False, "claimed_hand": None, "cards": None, "parse_err": "no_json_obj"}
    try:
        obj = json.loads(m.group(0))
    except Exception as e:
        return {"valid_json": False, "claimed_hand": None, "cards": None, "parse_err": f"json_err:{e}"}

    if not isinstance(obj, dict):
        return {"valid_json": False, "claimed_hand": None, "cards": None, "parse_err": "not_dict"}

    claimed_hand = obj.get("hand")
    cards = obj.get("cards")
    if not isinstance(cards, list) or not (1 <= len(cards) <= 5):
        return {"valid_json": False, "claimed_hand": claimed_hand, "cards": cards, "parse_err": "bad_cards_len"}
    try:
        idxs = [int(x) for x in cards]
    except Exception:
        return {"valid_json": False, "claimed_hand": claimed_hand, "cards": cards, "parse_err": "non_int_cards"}
    if len(set(idxs)) != len(idxs) or any(i < 0 or i > 7 for i in idxs):
        return {"valid_json": False, "claimed_hand": claimed_hand, "cards": idxs, "parse_err": "invalid_idx_or_dup"}

    return {
        "valid_json": True,
        "claimed_hand": str(claimed_hand).strip() if claimed_hand is not None else None,
        "cards": sorted(idxs),
        "parse_err": None,
    }


def grade_prediction(row: dict[str, Any], raw_text: str) -> dict[str, Any]:
    parsed = parse_model_json(raw_text)
    best_ht = row["best_hand_type"]
    best_score = int(row["best_score"])
    best_idx = sorted(int(x) for x in row["best_scoring_indices"])

    claimed_norm = (parsed["claimed_hand"] or "").strip().lower()
    claimed_matches_opt = claimed_norm == best_ht.lower()

    if not parsed["valid_json"]:
        return {
            **parsed,
            "claimed_matches_opt": claimed_matches_opt,
            "actual_hand_type": None,
            "played_score": 0,
            "score_ratio": 0.0,
            "actual_hand_matches_opt": False,
            "exact_opt_score": False,
            "exact_scoring_indices": False,
            "claimed_matches_played": False,
            "cleared_300": False,
        }

    chosen_cards = [row["hand"][i] for i in parsed["cards"]]
    ev = evaluate_balatro_subset(chosen_cards)
    played_scoring_abs = sorted(parsed["cards"][j] for j in ev["scoring_local_indices"])
    played_score = int(ev["score"])
    actual_ht = ev["hand_type"]

    return {
        **parsed,
        "claimed_matches_opt": claimed_matches_opt,
        "actual_hand_type": actual_ht,
        "played_score": played_score,
        "score_ratio": float(played_score) / float(max(1, best_score)),
        "actual_hand_matches_opt": actual_ht == best_ht,
        "exact_opt_score": played_score == best_score,
        "exact_scoring_indices": played_scoring_abs == best_idx,
        "claimed_matches_played": claimed_norm == actual_ht.lower(),
        "cleared_300": played_score >= 300,
    }


def summarize_graded(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        oneshot_sub = [r for r in sub if r["one_shots_small_blind"]]
        return {
            "n": len(sub),
            "json_valid": round(sum(1 for r in sub if r["grade"]["valid_json"]) / n, 4),
            "claimed_hand_acc": round(sum(1 for r in sub if r["grade"]["claimed_matches_opt"]) / n, 4),
            "actual_hand_acc": round(sum(1 for r in sub if r["grade"]["actual_hand_matches_opt"]) / n, 4),
            "claimed_vs_played_consistent": round(sum(1 for r in sub if r["grade"]["claimed_matches_played"]) / n, 4),
            "exact_opt_score_acc": round(sum(1 for r in sub if r["grade"]["exact_opt_score"]) / n, 4),
            "exact_scoring_indices_acc": round(sum(1 for r in sub if r["grade"]["exact_scoring_indices"]) / n, 4),
            "mean_score_ratio": round(sum(r["grade"]["score_ratio"] for r in sub) / n, 4),
            "oneshot_300_given_possible": (
                round(sum(1 for r in oneshot_sub if r["grade"]["cleared_300"]) / len(oneshot_sub), 4)
                if oneshot_sub
                else None
            ),
            "oneshot_possible_n": len(oneshot_sub),
        }

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    summary: dict[str, Any] = {
        "overall": _agg(records),
        "by_category": {cat: _agg(sub) for cat, sub in sorted(by_cat.items())},
    }

    # Minimal-pair flip analysis
    mp_by_pid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        if r.get("pair_id"):
            mp_by_pid[r["pair_id"]][r["pair_role"]] = r
    complete_pairs = [p for p in mp_by_pid.values() if "A_no_flush" in p and "B_flush" in p]
    if complete_pairs:
        n_p = len(complete_pairs)
        changed_cards = sum(
            1 for p in complete_pairs if p["A_no_flush"]["grade"]["cards"] != p["B_flush"]["grade"]["cards"]
        )
        changed_claimed = sum(
            1
            for p in complete_pairs
            if p["A_no_flush"]["grade"]["claimed_hand"] != p["B_flush"]["grade"]["claimed_hand"]
        )
        both_opt = sum(
            1
            for p in complete_pairs
            if p["A_no_flush"]["grade"]["exact_opt_score"] and p["B_flush"]["grade"]["exact_opt_score"]
        )
        b_found_flush = sum(1 for p in complete_pairs if p["B_flush"]["grade"]["actual_hand_matches_opt"])
        a_found_2p = sum(1 for p in complete_pairs if p["A_no_flush"]["grade"]["actual_hand_matches_opt"])
        summary["minimal_pairs"] = {
            "n_pairs": n_p,
            "changed_cards_rate": round(changed_cards / n_p, 4),
            "changed_claimed_hand_rate": round(changed_claimed / n_p, 4),
            "A_twopair_acc": round(a_found_2p / n_p, 4),
            "B_flush_acc": round(b_found_flush / n_p, 4),
            "both_exact_opt": round(both_opt / n_p, 4),
        }
    return summary


def build_prompt_text(tok: Any, row: dict[str, Any], enable_thinking: bool) -> str:
    msgs = [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["prompt"]},
    ]
    try:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------------------
# Pure-NumPy/PyTorch Dual Kernel Ridge Probes (GroupKFold, Zero Leakage)
# ---------------------------------------------------------------------------
def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    # Mann-Whitney U via average ranks
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[pos].sum()
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def make_group_folds(rows: list[dict[str, Any]], n_folds: int = 5) -> np.ndarray:
    """Assign fold IDs 0..n_folds-1 so minimal pair (A, B) always lands in the SAME fold,
    and categories are evenly stratified across folds."""
    fold_ids = np.zeros(len(rows), dtype=np.int64)
    # Group items by (category_bucket, group_key)
    cat_groups: dict[str, list[list[int]]] = defaultdict(list)
    pair_map: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        if r.get("pair_id"):
            pair_map[r["pair_id"]].append(idx)
        else:
            cat_groups[r["category"]].append([idx])
    for pid in sorted(pair_map.keys()):
        cat_groups["minimal_pair"].append(pair_map[pid])

    for cat in sorted(cat_groups.keys()):
        groups = cat_groups[cat]
        for g_i, idxs in enumerate(groups):
            f = g_i % n_folds
            for idx in idxs:
                fold_ids[idx] = f
    return fold_ids


def dual_ridge_oof(
    X: np.ndarray,
    Y: np.ndarray,
    folds: np.ndarray,
    alphas: tuple[float, ...] = (50.0, 200.0, 1000.0),
    subset_mask: np.ndarray | None = None,
) -> np.ndarray:
    """5-fold out-of-fold Dual Ridge regression predictions `Y_hat` with inner-fold GCV/LOO alpha pick.

    X: [N, D] float32, Y: [N, K] float32. Standardizes X strictly inside each training fold!
    Returns Y_hat [N, K] (rows outside subset_mask left as NaN).
    """
    N = X.shape[0]
    K = Y.shape[1]
    if subset_mask is None:
        subset_mask = np.ones(N, dtype=bool)
    Y_hat = np.full((N, K), np.nan, dtype=np.float64)
    unique_folds = np.unique(folds[subset_mask])

    for f in unique_folds:
        tr_idx = np.where(subset_mask & (folds != f))[0]
        va_idx = np.where(subset_mask & (folds == f))[0]
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue

        X_tr = X[tr_idx].astype(np.float64)
        X_va = X[va_idx].astype(np.float64)
        Y_tr = Y[tr_idx].astype(np.float64)

        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_n = (X_tr - mu) / sd
        X_va_n = (X_va - mu) / sd

        y_mu = Y_tr.mean(axis=0, keepdims=True)
        Y_tr_c = Y_tr - y_mu

        # Eigendecompose Gram matrix G = X_tr_n @ X_tr_n.T once per fold (size ~160x160 -> <0.3 ms!)
        G = X_tr_n @ X_tr_n.T
        eigvals, U = np.linalg.eigh(G)
        eigvals = np.maximum(eigvals, 0.0)
        UtY = U.T @ Y_tr_c

        # Fast exact Leave-One-Out (LOO) MSE across alphas using hat matrix diagonal!
        best_alpha = alphas[0]
        best_loo = float("inf")
        n_tr = len(tr_idx)
        for alpha in alphas:
            inv_d = 1.0 / (eigvals + alpha)
            # S = G (G + alpha I)^{-1} = U diag(eigvals / (eigvals + alpha)) U^T
            s_diag = (U * U) @ (eigvals * inv_d)
            # Residual: (I - S) Y = alpha U diag(inv_d) U^T Y
            res = alpha * (U @ (inv_d[:, None] * UtY))
            denom = np.maximum(1e-6, 1.0 - s_diag)[:, None]
            loo_mse = float(np.mean((res / denom) ** 2))
            if loo_mse < best_loo:
                best_loo = loo_mse
                best_alpha = alpha

        inv_d = 1.0 / (eigvals + best_alpha)
        dual_w = U @ (inv_d[:, None] * UtY)  # [n_tr, K]
        K_va = X_va_n @ X_tr_n.T  # [n_va, n_tr]
        Y_hat[va_idx] = (K_va @ dual_w) + y_mu

    return Y_hat


def run_probe_suite_on_matrix(
    X: np.ndarray,
    rows: list[dict[str, Any]],
    folds: np.ndarray,
    rng_ctrl: np.random.Generator,
) -> dict[str, Any]:
    """Run all diagnostic probes on `[200, 2048]` activation matrix X."""
    N = len(rows)
    suit_to_i = {s: i for i, s in enumerate(SUITS)}
    rank_to_i = {r: i for i, r in enumerate(RANKS)}
    ht_to_i = {h: i for i, h in enumerate(HAND_CLASSES)}

    # 1. Per-slot suit (4-class) & rank (13-class) binding at t_last
    slot_suit_accs = []
    slot_rank_accs = []
    slot_rank_r2s = []
    for s in range(8):
        y_suit = np.array([suit_to_i[r["suits"][s]] for r in rows], dtype=np.int64)
        Y_oh = np.eye(4, dtype=np.float64)[y_suit]
        pred = dual_ridge_oof(X, Y_oh, folds)
        slot_suit_accs.append(float(np.mean(np.argmax(pred, axis=1) == y_suit)))

        y_rank = np.array([rank_to_i[r["ranks"][s]] for r in rows], dtype=np.int64)
        Yr_oh = np.eye(13, dtype=np.float64)[y_rank]
        pred_r = dual_ridge_oof(X, Yr_oh, folds)
        slot_rank_accs.append(float(np.mean(np.argmax(pred_r, axis=1) == y_rank)))

        y_rval = np.array([[float(RANK_VAL[r["ranks"][s]])] for r in rows], dtype=np.float64)
        pred_rv = dual_ridge_oof(X, y_rval, folds)[:, 0]
        ss_res = float(np.sum((pred_rv - y_rval[:, 0]) ** 2))
        ss_tot = float(np.sum((y_rval[:, 0] - y_rval[:, 0].mean()) ** 2))
        slot_rank_r2s.append(1.0 - ss_res / max(1e-9, ss_tot))

    # 2. Global concept probes
    y_flush = np.array([[1.0 if r["has_flush"] else 0.0] for r in rows], dtype=np.float64)
    p_flush = dual_ridge_oof(X, y_flush, folds)[:, 0]
    has_flush_auroc = compute_auroc(y_flush[:, 0], p_flush)

    y_straight = np.array([[1.0 if r["has_straight"] else 0.0] for r in rows], dtype=np.float64)
    p_straight = dual_ridge_oof(X, y_straight, folds)[:, 0]
    has_straight_auroc = compute_auroc(y_straight[:, 0], p_straight)

    y_ht = np.array([ht_to_i[r["best_hand_type"]] for r in rows], dtype=np.int64)
    Y_ht_oh = np.eye(4, dtype=np.float64)[y_ht]
    p_ht = dual_ridge_oof(X, Y_ht_oh, folds)
    hand_type_4way_acc = float(np.mean(np.argmax(p_ht, axis=1) == y_ht))

    # Dominant suit on Flush hands (75 hands, 4-class balanced!)
    flush_mask = np.array([r["has_flush"] for r in rows], dtype=bool)
    y_dom = np.array([suit_to_i[r["dominant_suit"]] for r in rows], dtype=np.int64)
    Y_dom_oh = np.eye(4, dtype=np.float64)[y_dom]
    p_dom = dual_ridge_oof(X, Y_dom_oh, folds, subset_mask=flush_mask)
    flush_dom_suit_acc = float(np.mean(np.argmax(p_dom[flush_mask], axis=1) == y_dom[flush_mask]))

    # Minimal-pair causal flip check on held-out `has_flush` probe score
    mp_pairs: dict[str, dict[str, int]] = defaultdict(dict)
    for idx, r in enumerate(rows):
        if r.get("pair_id"):
            mp_pairs[r["pair_id"]][r["pair_role"]] = idx
    mp_flush_gt_2p = []
    mp_flip_slot_suit_hits = []
    for pid, d in sorted(mp_pairs.items()):
        ia, ib = d["A_no_flush"], d["B_flush"]
        mp_flush_gt_2p.append(1.0 if p_flush[ib] > p_flush[ia] else 0.0)
        # Also test if the flip-slot suit probe distinguishes A vs B correctly
        fs = rows[ia]["flip_slot"]
        y_suit_fs = np.array([suit_to_i[r["suits"][fs]] for r in rows], dtype=np.int64)
        # Re-use already-fit slot_suit prediction? Compute cleanly below via per-slot preds:
        mp_flip_slot_suit_hits.append((ia, ib, fs))

    # Re-run cleanly for flip-slot suit check & in_best_mask per slot!
    # 3. Per-slot winning-card membership (`in_best_mask[s]`) at t_last
    Y_mask = np.array([r["in_best_mask"] for r in rows], dtype=np.float64)  # [N, 8]
    P_mask = dual_ridge_oof(X, Y_mask, folds)  # [N, 8]

    # Also train category-specific `in_best_mask` probes (e.g., ONLY on Flush hands, ONLY on Straight hands)
    # so we test whether the Flush-5 mask is linearly readable even when restricted strictly to Flush hands!
    straight_mask = np.array([r["category"] == "straight" for r in rows], dtype=bool)
    fh2p_mask = np.array([r["category"] in ("full_house", "two_pair", "mp_two_pair") for r in rows], dtype=bool)

    P_mask_flush_only = dual_ridge_oof(X, Y_mask, folds, subset_mask=flush_mask)
    P_mask_straight_only = dual_ridge_oof(X, Y_mask, folds, subset_mask=straight_mask)

    slot_inbest_aurocs_all = [compute_auroc(Y_mask[:, s], P_mask[:, s]) for s in range(8)]
    slot_inbest_aurocs_flush = [
        compute_auroc(Y_mask[flush_mask, s], P_mask_flush_only[flush_mask, s]) for s in range(8)
    ]
    slot_inbest_aurocs_straight = [
        compute_auroc(Y_mask[straight_mask, s], P_mask_straight_only[straight_mask, s]) for s in range(8)
    ]
    slot_inbest_aurocs_fh2p = [
        compute_auroc(Y_mask[fh2p_mask, s], P_mask[fh2p_mask, s]) for s in range(8)
    ]

    # Top-5 exact subset recovery (random chance = 1/56 = 0.0179!)
    def _top5_exact(P_mat: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
        idxs = np.where(mask)[0]
        exact = 0
        mean_overlap = 0.0
        for i in idxs:
            top5 = set(np.argsort(P_mat[i])[-5:].tolist())
            true5 = set(rows[i]["best_scoring_indices"])
            if top5 == true5:
                exact += 1
            mean_overlap += len(top5 & true5) / 5.0
        return exact / max(1, len(idxs)), mean_overlap / max(1, len(idxs))

    flush_top5_exact, flush_top5_overlap = _top5_exact(P_mask_flush_only, flush_mask)
    straight_top5_exact, straight_top5_overlap = _top5_exact(P_mask_straight_only, straight_mask)
    all_5card_mask = np.array([len(r["best_scoring_indices"]) == 5 for r in rows], dtype=bool)
    all5_top5_exact, all5_top5_overlap = _top5_exact(P_mask, all_5card_mask)

    # Shuffled-label sanity control (verify zero leakage/overfitting -> must sit at chance!)
    perm = rng_ctrl.permutation(N)
    p_flush_shuf = dual_ridge_oof(X, y_flush[perm], folds)[:, 0]
    shuf_flush_auroc = compute_auroc(y_flush[perm, 0], p_flush_shuf)
    p_mask_shuf = dual_ridge_oof(X, Y_mask[perm], folds)
    shuf_inbest_auroc = float(np.mean([compute_auroc(Y_mask[perm, s], p_mask_shuf[:, s]) for s in range(8)]))

    return {
        "slot_suit_acc_mean": round(float(np.mean(slot_suit_accs)), 4),
        "slot_suit_acc_early_0_2": round(float(np.mean(slot_suit_accs[:3])), 4),
        "slot_suit_acc_late_5_7": round(float(np.mean(slot_suit_accs[5:])), 4),
        "slot_suit_acc_per_slot": [round(x, 4) for x in slot_suit_accs],
        "slot_rank_acc_mean": round(float(np.mean(slot_rank_accs)), 4),
        "slot_rank_acc_early_0_2": round(float(np.mean(slot_rank_accs[:3])), 4),
        "slot_rank_acc_late_5_7": round(float(np.mean(slot_rank_accs[5:])), 4),
        "slot_rank_r2_mean": round(float(np.mean(slot_rank_r2s)), 4),
        "has_flush_auroc": round(has_flush_auroc, 4),
        "has_straight_auroc": round(has_straight_auroc, 4),
        "hand_type_4way_acc": round(hand_type_4way_acc, 4),
        "flush_dom_suit_acc": round(flush_dom_suit_acc, 4),
        "mp_flush_pair_rank_acc": round(float(np.mean(mp_flush_gt_2p)), 4),
        "in_best_auroc_all": round(float(np.mean(slot_inbest_aurocs_all)), 4),
        "in_best_auroc_flush": round(float(np.mean(slot_inbest_aurocs_flush)), 4),
        "in_best_auroc_straight": round(float(np.mean(slot_inbest_aurocs_straight)), 4),
        "in_best_auroc_fh2p": round(float(np.mean(slot_inbest_aurocs_fh2p)), 4),
        "in_best_top5_exact_all5": round(all5_top5_exact, 4),
        "in_best_top5_overlap_all5": round(all5_top5_overlap, 4),
        "in_best_top5_exact_flush": round(flush_top5_exact, 4),
        "in_best_top5_overlap_flush": round(flush_top5_overlap, 4),
        "in_best_top5_exact_straight": round(straight_top5_exact, 4),
        "in_best_top5_overlap_straight": round(straight_top5_overlap, 4),
        "ctrl_shuffled_flush_auroc": round(shuf_flush_auroc, 4),
        "ctrl_shuffled_inbest_auroc": round(shuf_inbest_auroc, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gym-path", default="data/mechinterp_blind_gym/gym_200.jsonl")
    ap.add_argument("--out-dir", default="results/mechinterp_blind_gym")
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--vram-fraction", type=float, default=0.62)
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    ap.add_argument("--skip-think", action="store_true")
    ap.add_argument("--think-max-tokens", type=int, default=512)
    args = ap.parse_args()

    t_start = time.perf_counter()
    apply_low_resource_limits(vram_fraction=args.vram_fraction)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in Path(args.gym_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    N = len(rows)
    print(f"[probe24] Loaded {N} hands from {args.gym_path}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[probe24] Loading {args.model_id} on {device} (BF16, use_kernels=False, threads=2, duty_ratio={args.duty_sleep_ratio})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)
    model.eval()
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        resv_mb = torch.cuda.memory_reserved() / (1024 * 1024)
        print(f"[probe24] Loaded model: VRAM alloc={alloc_mb:.0f} MiB, reserved={resv_mb:.0f} MiB", flush=True)

    num_layers = len(model.model.layers)
    hidden_dim = int(model.config.text_config.hidden_size if hasattr(model.config, "text_config") else model.config.hidden_size)
    assert num_layers == 24 and hidden_dim == 2048, f"Unexpected shape: {num_layers} x {hidden_dim}"

    # ------------------------------------------------------------------
    # PHASE 1: Extract 24-layer activations at t_last (all 200 hands, bs=1)
    # ------------------------------------------------------------------
    print("[probe24] Phase 1: Extracting 24-layer resid + attn_delta + mlp_delta at t_last (200 hands)...", flush=True)
    resid_acts = torch.empty((num_layers, N, hidden_dim), dtype=torch.float32)
    attn_acts = torch.empty((num_layers, N, hidden_dim), dtype=torch.float32)
    mlp_acts = torch.empty((num_layers, N, hidden_dim), dtype=torch.float32)
    prompt_lens: list[int] = []
    cur_i = [0]
    handles = []

    def _make_layer_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            resid_acts[l_idx, cur_i[0]].copy_(h[0, -1, :].detach().float().cpu())
        return _hook

    def _make_attn_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            attn_acts[l_idx, cur_i[0]].copy_(h[0, -1, :].detach().float().cpu())
        return _hook

    def _make_mlp_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            mlp_acts[l_idx, cur_i[0]].copy_(h[0, -1, :].detach().float().cpu())
        return _hook

    for l_idx, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(_make_layer_hook(l_idx)))
        mixer = layer.linear_attn if getattr(layer, "block_type", "") == "linear_attention" else layer.self_attn
        handles.append(mixer.register_forward_hook(_make_attn_hook(l_idx)))
        handles.append(layer.mlp.register_forward_hook(_make_mlp_hook(l_idx)))

    t_p1 = time.perf_counter()
    with torch.no_grad():
        for idx, row in enumerate(rows):
            cur_i[0] = idx
            text = build_prompt_text(tok, row, enable_thinking=False)
            enc = tok(text, return_tensors="pt").to(device)
            prompt_lens.append(int(enc["input_ids"].shape[1]))
            tg0 = time.perf_counter()
            _ = model(**enc, use_cache=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tg1 = time.perf_counter()
            throttle_gpu(tg1 - tg0, ratio=args.duty_sleep_ratio, min_sleep=0.05)
            if (idx + 1) % 50 == 0:
                peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
                print(f"  [Phase 1] {idx+1}/{N} done ({time.perf_counter()-t_p1:.1f}s, peak_vram={peak_mb:.0f} MiB)", flush=True)

    for h in handles:
        h.remove()

    # Save compact FP16 activations for instant future reuse
    torch.save(
        {
            "resid": resid_acts.half(),
            "attn_delta": attn_acts.half(),
            "mlp_delta": mlp_acts.half(),
            "ids": [r["id"] for r in rows],
            "prompt_lens": prompt_lens,
        },
        out_dir / "acts_200.pt",
    )
    print(f"[probe24] Phase 1 complete in {time.perf_counter()-t_p1:.1f}s | mean prompt tokens={np.mean(prompt_lens):.1f}", flush=True)

    # ------------------------------------------------------------------
    # PHASE 2: Direct Greedy Behavioral Eval on ALL 200 hands
    # ------------------------------------------------------------------
    print("[probe24] Phase 2: Stock Qwen3.5-2B Direct Greedy Eval (200 hands, max_new_tokens=36)...", flush=True)
    t_p2 = time.perf_counter()
    direct_records: list[dict[str, Any]] = []
    with torch.no_grad():
        for idx, row in enumerate(rows):
            text = build_prompt_text(tok, row, enable_thinking=False)
            enc = tok(text, return_tensors="pt").to(device)
            in_len = int(enc["input_ids"].shape[1])
            tg0 = time.perf_counter()
            out_ids = model.generate(
                **enc,
                max_new_tokens=36,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tg1 = time.perf_counter()
            raw_out = tok.decode(out_ids[0, in_len:], skip_special_tokens=True)
            grade = grade_prediction(row, raw_out)
            direct_records.append({
                "id": row["id"],
                "category": row["category"],
                "pair_id": row.get("pair_id"),
                "pair_role": row.get("pair_role"),
                "hand": row["hand"],
                "best_hand_type": row["best_hand_type"],
                "best_score": row["best_score"],
                "best_scoring_indices": row["best_scoring_indices"],
                "one_shots_small_blind": row["one_shots_small_blind"],
                "raw_output": raw_out,
                "grade": grade,
            })
            throttle_gpu(tg1 - tg0, ratio=args.duty_sleep_ratio, min_sleep=0.06)
            if (idx + 1) % 40 == 0:
                so_far = sum(1 for r in direct_records if r["grade"]["exact_opt_score"])
                print(
                    f"  [Phase 2] {idx+1}/{N} done ({time.perf_counter()-t_p2:.1f}s) | exact_opt_so_far={so_far}/{idx+1}",
                    flush=True,
                )

    with (out_dir / "baseline_direct_200.jsonl").open("w", encoding="utf-8") as fh:
        for rec in direct_records:
            fh.write(json.dumps(rec) + "\n")
    direct_summary = summarize_graded(direct_records)
    print(f"[probe24] Phase 2 complete in {time.perf_counter()-t_p2:.1f}s | overall={direct_summary['overall']}", flush=True)

    # ------------------------------------------------------------------
    # PHASE 3: Thinking-Mode Stratified Check (16 hands, up to 512 tokens)
    # ------------------------------------------------------------------
    think_summary: dict[str, Any] | None = None
    if not args.skip_think:
        # 4 flush, 4 straight, 2 full_house, 2 two_pair, 2 minimal pairs (4 hands) = 16 hands
        think_rows = (
            [r for r in rows if r["category"] == "flush"][:4]
            + [r for r in rows if r["category"] == "straight"][:4]
            + [r for r in rows if r["category"] == "full_house"][:2]
            + [r for r in rows if r["category"] == "two_pair"][:2]
            + [r for r in rows if r.get("pair_id") in {"mp_00", "mp_01"}]
        )
        print(
            f"[probe24] Phase 3: Stock Qwen3.5-2B Thinking-Mode Check ({len(think_rows)} hands, max_new_tokens={args.think_max_tokens})...",
            flush=True,
        )
        t_p3 = time.perf_counter()
        think_records: list[dict[str, Any]] = []
        with torch.no_grad():
            for idx, row in enumerate(think_rows):
                text = build_prompt_text(tok, row, enable_thinking=True)
                enc = tok(text, return_tensors="pt").to(device)
                in_len = int(enc["input_ids"].shape[1])
                tg0 = time.perf_counter()
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=int(args.think_max_tokens),
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tg1 = time.perf_counter()
                raw_out = tok.decode(out_ids[0, in_len:], skip_special_tokens=True)
                grade = grade_prediction(row, raw_out)
                think_records.append({
                    "id": row["id"],
                    "category": row["category"],
                    "pair_id": row.get("pair_id"),
                    "pair_role": row.get("pair_role"),
                    "hand": row["hand"],
                    "best_hand_type": row["best_hand_type"],
                    "best_score": row["best_score"],
                    "best_scoring_indices": row["best_scoring_indices"],
                    "one_shots_small_blind": row["one_shots_small_blind"],
                    "truncated_in_think": "</think>" not in raw_out,
                    "gen_tokens": int(out_ids.shape[1] - in_len),
                    "raw_output": raw_out,
                    "grade": grade,
                })
                throttle_gpu(tg1 - tg0, ratio=args.duty_sleep_ratio, min_sleep=0.10)
                if (idx + 1) % 4 == 0:
                    so_far = sum(1 for r in think_records if r["grade"]["exact_opt_score"])
                    trunc = sum(1 for r in think_records if r["truncated_in_think"])
                    print(
                        f"  [Phase 3] {idx+1}/{len(think_rows)} done ({time.perf_counter()-t_p3:.1f}s) | exact_opt={so_far}/{idx+1} trunc={trunc}",
                        flush=True,
                    )

        with (out_dir / "baseline_think_16.jsonl").open("w", encoding="utf-8") as fh:
            for rec in think_records:
                fh.write(json.dumps(rec) + "\n")
        think_summary = summarize_graded(think_records)
        think_summary["truncated_in_think_rate"] = round(
            sum(1 for r in think_records if r["truncated_in_think"]) / max(1, len(think_records)), 4
        )
        print(f"[probe24] Phase 3 complete in {time.perf_counter()-t_p3:.1f}s | overall={think_summary['overall']}", flush=True)

    # Free GPU completely before running CPU probes!
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[probe24] GPU model released. Phase 4: Running 24-layer 5-fold GroupKFold probes on CPU...", flush=True)

    # ------------------------------------------------------------------
    # PHASE 4: 24-Layer Diagnostic Probes + Minimal-Pair Divergence
    # ------------------------------------------------------------------
    t_p4 = time.perf_counter()
    folds = make_group_folds(rows, n_folds=5)
    rng_ctrl = np.random.default_rng(20261214)

    # Identify minimal-pair index tuples
    mp_idx_pairs: list[tuple[int, int]] = []
    mp_tmp: dict[str, dict[str, int]] = defaultdict(dict)
    for idx, r in enumerate(rows):
        if r.get("pair_id"):
            mp_tmp[r["pair_id"]][r["pair_role"]] = idx
    for pid in sorted(mp_tmp.keys()):
        mp_idx_pairs.append((mp_tmp[pid]["A_no_flush"], mp_tmp[pid]["B_flush"]))

    def _mp_rel_l2(M: np.ndarray) -> float:
        vals = []
        for ia, ib in mp_idx_pairs:
            diff = np.linalg.norm(M[ib] - M[ia])
            base = np.linalg.norm(M[ia]) + 1e-8
            vals.append(float(diff / base))
        return round(float(np.mean(vals)), 5)

    resid_np = resid_acts.numpy()
    attn_np = attn_acts.numpy()
    mlp_np = mlp_acts.numpy()

    layer_reports: list[dict[str, Any]] = []
    for l_idx in range(num_layers):
        ltype = "FULL_ATTN" if l_idx in GQA_LAYERS else "GDN"
        r_res = run_probe_suite_on_matrix(resid_np[l_idx], rows, folds, rng_ctrl)
        a_res = run_probe_suite_on_matrix(attn_np[l_idx], rows, folds, rng_ctrl)
        m_res = run_probe_suite_on_matrix(mlp_np[l_idx], rows, folds, rng_ctrl)

        entry = {
            "layer": l_idx,
            "layer_type": ltype,
            "mp_rel_l2_resid": _mp_rel_l2(resid_np[l_idx]),
            "mp_rel_l2_attn_delta": _mp_rel_l2(attn_np[l_idx]),
            "mp_rel_l2_mlp_delta": _mp_rel_l2(mlp_np[l_idx]),
            "resid": r_res,
            "attn_delta": {
                "slot_suit_acc_mean": a_res["slot_suit_acc_mean"],
                "slot_suit_early_0_2": a_res["slot_suit_acc_early_0_2"],
                "slot_suit_late_5_7": a_res["slot_suit_acc_late_5_7"],
                "slot_rank_acc_mean": a_res["slot_rank_acc_mean"],
                "has_flush_auroc": a_res["has_flush_auroc"],
                "has_straight_auroc": a_res["has_straight_auroc"],
                "flush_dom_suit_acc": a_res["flush_dom_suit_acc"],
                "in_best_auroc_flush": a_res["in_best_auroc_flush"],
                "in_best_auroc_straight": a_res["in_best_auroc_straight"],
                "in_best_top5_exact_flush": a_res["in_best_top5_exact_flush"],
            },
            "mlp_delta": {
                "slot_suit_acc_mean": m_res["slot_suit_acc_mean"],
                "has_flush_auroc": m_res["has_flush_auroc"],
                "has_straight_auroc": m_res["has_straight_auroc"],
                "flush_dom_suit_acc": m_res["flush_dom_suit_acc"],
                "in_best_auroc_flush": m_res["in_best_auroc_flush"],
                "in_best_auroc_straight": m_res["in_best_auroc_straight"],
                "in_best_top5_exact_flush": m_res["in_best_top5_exact_flush"],
            },
        }
        layer_reports.append(entry)
        print(
            f"  L{l_idx:02d} [{ltype:9s}] "
            f"suit={r_res['slot_suit_acc_mean']:.3f} (0-2:{r_res['slot_suit_acc_early_0_2']:.2f} 5-7:{r_res['slot_suit_acc_late_5_7']:.2f}) | "
            f"rank={r_res['slot_rank_acc_mean']:.3f} | "
            f"flush_auc={r_res['has_flush_auroc']:.3f} domS={r_res['flush_dom_suit_acc']:.3f} str_auc={r_res['has_straight_auroc']:.3f} | "
            f"in5_F={r_res['in_best_auroc_flush']:.3f}(top5={r_res['in_best_top5_exact_flush']:.2f}) "
            f"in5_S={r_res['in_best_auroc_straight']:.3f}(top5={r_res['in_best_top5_exact_straight']:.2f}) | "
            f"mp_dL2={entry['mp_rel_l2_resid']:.4f}",
            flush=True,
        )

    # Aggregate GDN vs FULL_ATTN jump statistics!
    def _mean_jump(metric_key: str, target_type: str) -> float:
        jumps = []
        for l_idx in range(1, num_layers):
            if layer_reports[l_idx]["layer_type"] == target_type:
                jumps.append(
                    layer_reports[l_idx]["resid"][metric_key] - layer_reports[l_idx - 1]["resid"][metric_key]
                )
        return round(float(np.mean(jumps)), 4)

    gdn_vs_attn_summary = {
        metric: {
            "mean_jump_FULL_ATTN": _mean_jump(metric, "FULL_ATTN"),
            "mean_jump_GDN": _mean_jump(metric, "GDN"),
            "best_layer": int(max(range(num_layers), key=lambda l: layer_reports[l]["resid"][metric])),
            "best_val": float(max(layer_reports[l]["resid"][metric] for l in range(num_layers))),
            "L23_val": float(layer_reports[23]["resid"][metric]),
        }
        for metric in (
            "slot_suit_acc_mean",
            "slot_suit_acc_early_0_2",
            "slot_rank_acc_mean",
            "has_flush_auroc",
            "flush_dom_suit_acc",
            "has_straight_auroc",
            "hand_type_4way_acc",
            "in_best_auroc_flush",
            "in_best_top5_exact_flush",
            "in_best_auroc_straight",
            "in_best_top5_exact_straight",
        )
    }

    report = {
        "model_id": args.model_id,
        "gym_path": args.gym_path,
        "n_hands": N,
        "mean_prompt_tokens": round(float(np.mean(prompt_lens)), 1),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
        "baseline_direct_200": direct_summary,
        "baseline_think_16": think_summary,
        "gdn_vs_full_attn_summary": gdn_vs_attn_summary,
        "layers": layer_reports,
    }
    report_path = out_dir / "diagnostic_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[probe24] DONE in {time.perf_counter()-t_start:.1f}s! Saved {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
