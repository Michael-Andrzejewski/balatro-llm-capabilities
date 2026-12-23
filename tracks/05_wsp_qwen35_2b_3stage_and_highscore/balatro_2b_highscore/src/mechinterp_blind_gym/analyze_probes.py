"""Pure-CPU 24-Layer Diagnostic Probe & Failure Anatomy on Saved Activations (`acts_200.pt`).

Uses <= 2 CPU threads and 0 GPU VRAM. Reads `results/mechinterp_blind_gym/acts_200.pt`
and `baseline_direct_200.jsonl`, runs 5-fold GroupKFold Dual Ridge probes across all
24 layers (GDN vs Full-Attention vs MLP deltas), and writes `diagnostic_report.json`.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import numpy as np
import torch

from src.mechinterp_blind_gym.probe_24layers import (
    GQA_LAYERS,
    make_group_folds,
    run_probe_suite_on_matrix,
    summarize_graded,
)


def main() -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(2)

    gym_path = Path("data/mechinterp_blind_gym/gym_200.jsonl")
    out_dir = Path("results/mechinterp_blind_gym")
    rows = [json.loads(line) for line in gym_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    direct_records = [
        json.loads(line)
        for line in (out_dir / "baseline_direct_200.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    acts = torch.load(out_dir / "acts_200.pt", map_location="cpu", weights_only=False)

    resid_np = acts["resid"].float().numpy()
    attn_np = acts["attn_delta"].float().numpy()
    mlp_np = acts["mlp_delta"].float().numpy()
    prompt_lens = acts["prompt_lens"]
    num_layers = resid_np.shape[0]

    direct_summary = summarize_graded(direct_records)
    print("=== BEHAVIORAL BASELINE (DIRECT GREEDY, 200 HANDS) ===", flush=True)
    print("Overall:", json.dumps(direct_summary["overall"]), flush=True)
    for cat, stats in direct_summary["by_category"].items():
        print(f"  {cat:12s}: {json.dumps(stats)}", flush=True)
    if "minimal_pairs" in direct_summary:
        print("  minimal_pairs:", json.dumps(direct_summary["minimal_pairs"]), flush=True)

    # Failure anatomy: what cards & hand names does stock Qwen actually output?
    claimed_dist = Counter(r["grade"]["claimed_hand"] for r in direct_records)
    actual_dist = Counter(r["grade"]["actual_hand_type"] for r in direct_records)
    cards_len_dist = Counter(len(r["grade"]["cards"]) if isinstance(r["grade"]["cards"], list) else -1 for r in direct_records)
    parse_err_dist = Counter(r["grade"]["parse_err"] for r in direct_records)
    top_card_patterns = Counter(
        tuple(r["grade"]["cards"]) if r["grade"]["valid_json"] else ("INVALID",) for r in direct_records
    ).most_common(10)
    print("\n=== FAILURE ANATOMY ===", flush=True)
    print("  Claimed hand dist:", dict(claimed_dist.most_common(10)), flush=True)
    print("  Actual played hand dist:", dict(actual_dist.most_common(10)), flush=True)
    print("  Cards length dist:", dict(cards_len_dist), flush=True)
    print("  Parse errors:", dict(parse_err_dist), flush=True)
    print("  Top 10 emitted index patterns:", top_card_patterns, flush=True)

    print("\n  Sample outputs (1 per category):", flush=True)
    seen_cats = set()
    for rec in direct_records:
        c = rec["category"]
        if c not in seen_cats:
            seen_cats.add(c)
            print(
                f"    [{c}] hand={rec['hand']} | opt={rec['best_hand_type']} {rec['best_scoring_indices']} ({rec['best_score']}) "
                f"| raw={rec['raw_output']!r} -> actual={rec['grade']['actual_hand_type']} ({rec['grade']['played_score']})",
                flush=True,
            )

    # Minimal-pair index pairs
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

    folds = make_group_folds(rows, n_folds=5)
    rng_ctrl = np.random.default_rng(20261214)

    print("\n=== 24-LAYER GROUP-KFOLD DIAGNOSTIC PROBES (AT t_last) ===", flush=True)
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
            f"F_auc={r_res['has_flush_auroc']:.3f} domS={r_res['flush_dom_suit_acc']:.3f} S_auc={r_res['has_straight_auroc']:.3f} ht4={r_res['hand_type_4way_acc']:.3f} mpF={r_res['mp_flush_pair_rank_acc']:.2f} | "
            f"in5_F={r_res['in_best_auroc_flush']:.3f}(top5={r_res['in_best_top5_exact_flush']:.2f}) "
            f"in5_S={r_res['in_best_auroc_straight']:.3f}(top5={r_res['in_best_top5_exact_straight']:.2f}) | "
            f"mp_dL2={entry['mp_rel_l2_resid']:.4f}",
            flush=True,
        )

    # Print per-slot suit accuracy curve at Full-Attention layers + L00/L22
    print("\n=== PER-SLOT SUIT ACCURACY CURVE [slot 0 .. slot 7] (chance=0.25) ===", flush=True)
    for l_idx in (0, 2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23):
        lt = layer_reports[l_idx]["layer_type"]
        ps = layer_reports[l_idx]["resid"]["slot_suit_acc_per_slot"]
        print(f"  L{l_idx:02d} [{lt:9s}]: " + " ".join(f"s{i}={v:.2f}" for i, v in enumerate(ps)), flush=True)

    # Print attn_delta vs mlp_delta breakdown across Full-Attn vs GDN layers
    print("\n=== SUBLAYER DELTA ATTRIBUTION (attn_delta vs mlp_delta) ===", flush=True)
    for l_idx in range(num_layers):
        lt = layer_reports[l_idx]["layer_type"]
        ad = layer_reports[l_idx]["attn_delta"]
        md = layer_reports[l_idx]["mlp_delta"]
        print(
            f"  L{l_idx:02d} [{lt:9s}] "
            f"ATTN(suit={ad['slot_suit_acc_mean']:.3f} F_auc={ad['has_flush_auroc']:.3f} domS={ad['flush_dom_suit_acc']:.3f} in5F={ad['in_best_auroc_flush']:.3f} mp_dL2={layer_reports[l_idx]['mp_rel_l2_attn_delta']:.4f}) | "
            f"MLP(suit={md['slot_suit_acc_mean']:.3f} F_auc={md['has_flush_auroc']:.3f} domS={md['flush_dom_suit_acc']:.3f} in5F={md['in_best_auroc_flush']:.3f} mp_dL2={layer_reports[l_idx]['mp_rel_l2_mlp_delta']:.4f})",
            flush=True,
        )

    # Shuffled control summary
    ctrl_f = [e["resid"]["ctrl_shuffled_flush_auroc"] for e in layer_reports]
    ctrl_m = [e["resid"]["ctrl_shuffled_inbest_auroc"] for e in layer_reports]
    print(
        f"\n=== SHUFFLED-LABEL CONTROLS (24 layers) ===\n"
        f"  shuffled has_flush_auroc: mean={np.mean(ctrl_f):.3f} (min={np.min(ctrl_f):.3f}, max={np.max(ctrl_f):.3f})\n"
        f"  shuffled in_best_auroc:   mean={np.mean(ctrl_m):.3f} (min={np.min(ctrl_m):.3f}, max={np.max(ctrl_m):.3f})",
        flush=True,
    )

    # GDN vs FULL_ATTN jump summary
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
            "mp_flush_pair_rank_acc",
            "in_best_auroc_flush",
            "in_best_top5_exact_flush",
            "in_best_auroc_straight",
            "in_best_top5_exact_straight",
        )
    }
    print("\n=== GDN vs FULL_ATTN LAYER-JUMP SUMMARY ===", flush=True)
    for m, d in gdn_vs_attn_summary.items():
        print(f"  {m:28s}: {json.dumps(d)}", flush=True)

    report = {
        "model_id": "Qwen/Qwen3.5-2B",
        "gym_path": str(gym_path),
        "n_hands": len(rows),
        "mean_prompt_tokens": round(float(np.mean(prompt_lens)), 1),
        "baseline_direct_200": direct_summary,
        "think_note": "First 4/16 think-mode hands all truncated at 512 tokens (0/4 exact_opt); halted early to free GPU.",
        "failure_anatomy": {
            "claimed_dist": dict(claimed_dist.most_common(10)),
            "actual_dist": dict(actual_dist.most_common(10)),
            "cards_len_dist": dict(cards_len_dist),
            "parse_err_dist": dict(parse_err_dist),
            "top_card_patterns": [[list(k), v] for k, v in top_card_patterns],
        },
        "gdn_vs_full_attn_summary": gdn_vs_attn_summary,
        "layers": layer_reports,
        "cpu_probe_elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    report_path = out_dir / "diagnostic_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[analyze_probes] Saved {report_path} in {time.perf_counter()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
