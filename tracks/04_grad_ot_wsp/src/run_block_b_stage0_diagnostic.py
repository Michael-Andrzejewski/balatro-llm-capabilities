"""Block B (Stage 0): Rigorous Out-of-Sample Geometry & OT Falsification Diagnostic.

Tests the core scientific hypothesis of Policy-Gradient Optimal Transport on Qwen3.5-2B Balatro:
  Does out-of-sample Kantorovich dual scoring (exact W1 chordal metric + Sinkhorn dual) in 512-dim
  policy-gradient space genuinely outperform BOTH frozen hidden states AND the telescoped linear
  mean-difference baseline, with low completion-length correlation?

Constructs TWO cleanly separated datasets (strictly seeds < 10000, 5-fold seed-grouped CV):
  1. `state_paired`: Identical shop & selecting_hand states from `exp12_cal_turns.jsonl` where Stock
     Qwen3.5-2B's greedy completion disagrees with `exp12` oracle's action -> `(s, y_oracle)` = pos,
     `(s, y_stock)` = neg. Zero state confounding!
  2. `unpaired_ante_matched`: Ante- and phase-matched unpaired turns (half sampled from pos turns of
     seed set A, half from neg turns of disjoint seed set B) to explicitly measure state leakage.

Extracts GPU CountSketch gradients across TWO layer/module groups AND TWO token masks:
  - Groups: `L13_L21_gate_z` (`mlp.gate_proj`, `linear_attn.in_proj_z`) and
            `L16_L23_down_gate` (`mlp.down_proj`, `mlp.gate_proj`)
  - Masks: `decision_only` (isolating the 2-6 payload tokens) vs. `full_completion`
  - Frozen baselines: `h_comp` (completion-mean hidden state) & `h_prompt` (decision-token hidden state)

Also measures motor-output subspace alignment (Grassmann capture) of the mean contrast gradient
against local `qwen35_2b_ambition30k_v3_gdn_sft` (`gate_proj`/`in_proj_z`) and `best_pure_wsp_delta.pt`
(`L16..L21 mlp.down_proj`).

Evaluates the Hard Go/No-Go Gate automatically:
  PASS iff on `state_paired` + `decision_only` + `L13_L21_gate_z`:
    best_OT_OOF_AUROC >= linear_mean_diff_OOF_AUROC + 0.03
    AND best_OT_OOF_AUROC >= best_hidden_OOF_AUROC + 0.03
    AND |corr_len| < 0.20
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    BEST_PURE_WSP_PATH,
    CAL_JSONL_PATH,
    DECISION_LAYERS,
    RESULTS_ROOT,
    compute_output_subspace_capture,
    ensure_wsp_src_on_path,
    load_v3_sft_lora_deltas,
)
from grad_sketch import (
    accumulate_weighted_parameter_gradients,
    extract_gradient_sketches_and_hiddens,
    select_target_params,
)
from ot_math import (
    compute_cloud_effective_rank,
    evaluate_scalar_baseline_cv,
    evaluate_scorers_cv,
    run_label_permutation_null,
)


def load_cal_turns(phases: tuple[str, ...] = ("shop", "selecting_hand"), max_total: int = 500, seed: int = 42) -> list[dict[str, Any]]:
    by_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with CAL_JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assert int(rec["seed"]) < 10000, f"Eval seed leaked into cal file: {rec['seed']}"
            if rec["phase"] in phases:
                by_phase[rec["phase"]].append(rec)
    rng = random.Random(seed)
    per_phase = max(1, max_total // max(1, len(phases)))
    out: list[dict[str, Any]] = []
    for ph in phases:
        items = list(by_phase[ph])
        rng.shuffle(items)
        out.extend(items[:per_phase])
    rng.shuffle(out)
    return out


def normalize_tool_call_text(text: str) -> str:
    return " ".join(text.strip().split())


@torch.inference_mode()
def harvest_stock_disagreements(
    model: Any,
    tokenizer: Any,
    turns: list[dict[str, Any]],
    target_pairs: int = 180,
    batch_size: int = 4,
    max_new_tokens: int = 64,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Run Stock Qwen3.5-2B greedily on calibration states and collect genuine wrong vs. oracle pairs."""
    ensure_wsp_src_on_path()
    import eval_harness as eh

    runner = eh.InMemoryQwenRunner(
        model=model,
        tokenizer=tokenizer,
        device=device,
        enable_thinking=False,
        max_new_tokens=max_new_tokens,
        greedy=True,
    )
    pairs: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for b0 in range(0, len(turns), batch_size):
        if len(pairs) >= target_pairs:
            break
        batch = turns[b0 : b0 + batch_size]
        texts, _, _ = runner.generate_batch([r["prompt_text"] for r in batch])
        for rec, pred in zip(batch, texts):
            oracle = rec["target_tool_call"].strip()
            pred_clean = pred.strip()
            if not pred_clean:
                continue
            if normalize_tool_call_text(pred_clean) != normalize_tool_call_text(oracle):
                pairs.append(
                    {
                        "seed": int(rec["seed"]),
                        "phase": str(rec["phase"]),
                        "ante": int(rec["ante"]),
                        "prompt_text": rec["prompt_text"],
                        "formatted_prompt": runner.format_prompt(rec["prompt_text"]),
                        "pos_completion": oracle,
                        "neg_completion": pred_clean,
                        "tool_name": str(rec.get("tool_name", "")),
                    }
                )
                if len(pairs) >= target_pairs:
                    break
        if (b0 // max(1, batch_size)) % 20 == 0:
            print(
                f"  [block_b] Harvested {len(pairs)}/{target_pairs} disagreements "
                f"from {min(len(turns), b0 + batch_size)}/{len(turns)} states ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
    print(f"[block_b] Collected {len(pairs)} state-paired disagreements in {time.perf_counter()-t0:.1f}s", flush=True)
    return pairs


def build_unpaired_ante_matched_indices(pairs: list[dict[str, Any]], seed: int = 123) -> tuple[list[int], list[int]]:
    """Select disjoint pos-side and neg-side pair indices matched by (phase, ante) bucket.

    Returns `(pos_pair_indices, neg_pair_indices)` with zero shared states and balanced (phase, ante).
    """
    buckets: dict[tuple[str, int], list[int]] = defaultdict(list)
    for idx, p in enumerate(pairs):
        buckets[(p["phase"], p["ante"])].append(idx)
    rng = random.Random(seed)
    pos_idx: list[int] = []
    neg_idx: list[int] = []
    for key in sorted(buckets.keys()):
        ids = list(buckets[key])
        rng.shuffle(ids)
        half = len(ids) // 2
        if half >= 1:
            pos_idx.extend(ids[:half])
            neg_idx.extend(ids[half : 2 * half])
    return pos_idx, neg_idx


def evaluate_ot_gate(cv_results: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the pre-registered Hard Go/No-Go OT Gate."""
    primary = cv_results["state_paired"]["decision_only"]
    g_res = primary["L13_L21_gate_z"]
    h_comp_best = max(v["oof_auroc"] for v in primary["h_comp"].values())
    h_prompt_best = max(v["oof_auroc"] for v in primary["h_prompt"].values())
    best_hidden = max(h_comp_best, h_prompt_best)

    ot_keys = [k for k in g_res if k.startswith("exact_w1") or k.startswith("sinkhorn")]
    best_ot_key = max(ot_keys, key=lambda k: g_res[k]["oof_auroc"])
    best_ot = g_res[best_ot_key]
    lin_md = g_res["linear_mean_diff"]

    gain_vs_lin = float(best_ot["oof_auroc"]) - float(lin_md["oof_auroc"])
    gain_vs_hid = float(best_ot["oof_auroc"]) - float(best_hidden)
    abs_len = abs(float(best_ot["corr_len"]))
    passed = (gain_vs_lin >= 0.03) and (gain_vs_hid >= 0.03) and (abs_len < 0.20)
    return {
        "gate_passed": passed,
        "verdict": "GO_COLAB_STAGE2_OT" if passed else "NO_GO_OT_USE_LINEAR_OR_CAST",
        "best_ot_scorer": best_ot_key,
        "best_ot_oof_auroc": best_ot["oof_auroc"],
        "linear_mean_diff_oof_auroc": lin_md["oof_auroc"],
        "ridge_probe_oof_auroc": g_res["ridge_probe"]["oof_auroc"],
        "best_hidden_oof_auroc": round(float(best_hidden), 4),
        "gain_vs_linear_mean_diff": round(gain_vs_lin, 4),
        "gain_vs_hidden": round(gain_vs_hid, 4),
        "best_ot_corr_len": best_ot["corr_len"],
        "thresholds": {"min_gain_vs_linear": 0.03, "min_gain_vs_hidden": 0.03, "max_abs_corr_len": 0.20},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Block B (Stage 0): Out-of-Sample Grad-OT Geometry & Falsification")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--target-pairs", type=int, default=180, help="State-paired wrong vs oracle turns (x2 = 360 rollouts)")
    ap.add_argument("--sketch-dim", type=int, default=512)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default=str(RESULTS_ROOT / "block_b_stage0"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    ensure_wsp_src_on_path()
    import eval_harness as eh

    print("=== BLOCK B (STAGE 0): RIGOROUS GRAD-OT GEOMETRY & FALSIFICATION ===", flush=True)
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device=args.device)

    turns = load_cal_turns(phases=("shop", "selecting_hand"), max_total=max(500, args.target_pairs * 3), seed=args.seed)
    pairs = harvest_stock_disagreements(
        model=model,
        tokenizer=tokenizer,
        turns=turns,
        target_pairs=args.target_pairs,
        batch_size=args.batch_size,
        device=args.device,
    )
    if len(pairs) < 40:
        raise RuntimeError(f"Too few Stock disagreements harvested ({len(pairs)}) for 5-fold CV")

    # Save harvested pairs cleanly so Block C reuses the EXACT same pairs without regenerating!
    pairs_path = out_dir / "harvested_disagreement_pairs.json"
    pairs_path.write_text(json.dumps(pairs, indent=2), encoding="utf-8")

    # Flatten pairs into 2*M rollouts: first M are pos (oracle), next M are neg (stock wrong)
    M = len(pairs)
    prompts_flat = [p["formatted_prompt"] for p in pairs] + [p["formatted_prompt"] for p in pairs]
    comps_flat = [p["pos_completion"] for p in pairs] + [p["neg_completion"] for p in pairs]
    labels_flat = np.array([1] * M + [0] * M, dtype=np.int64)
    seeds_flat = np.array([p["seed"] for p in pairs] * 2, dtype=np.int64)
    char_lens_flat = np.array([len(c) for c in comps_flat], dtype=np.float64)

    # Unpaired ante-matched subset indices into the 2*M flat arrays
    unp_pos, unp_neg = build_unpaired_ante_matched_indices(pairs, seed=args.seed + 7)
    unp_idx = np.array(unp_pos + [M + j for j in unp_neg], dtype=np.int64)
    unp_labels = np.array([1] * len(unp_pos) + [0] * len(unp_neg), dtype=np.int64)
    unp_seeds = seeds_flat[unp_idx]
    unp_lens = char_lens_flat[unp_idx]

    param_groups = {
        "L13_L21_gate_z": select_target_params(model, DECISION_LAYERS, ("mlp.gate_proj", "linear_attn.in_proj_z")),
        "L16_L23_down_gate": select_target_params(model, list(range(16, 24)), ("mlp.down_proj", "mlp.gate_proj")),
        "L13_L21_attn_gdn_routing": select_target_params(
            model,
            DECISION_LAYERS,
            ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
        ),
    }
    phase_is_shop_flat = np.array([1.0 if p["phase"] == "shop" else 0.0 for p in pairs] * 2, dtype=np.float64)
    print(
        f"[block_b] Param groups: "
        + ", ".join(f"{k}={len(v)} tensors" for k, v in param_groups.items()),
        flush=True,
    )

    extracted: dict[str, dict[str, Any]] = {}
    cv_results: dict[str, dict[str, dict[str, Any]]] = {"state_paired": {}, "unpaired_ante_matched": {}}

    for mask_name, dec_only in [("decision_only", True), ("full_completion", False)]:
        print(f"\n--- Extracting sketches ({mask_name}, {2*M} rollouts) ---", flush=True)
        ext = extract_gradient_sketches_and_hiddens(
            model=model,
            tokenizer=tokenizer,
            formatted_prompts=prompts_flat,
            completions=comps_flat,
            param_groups=param_groups,
            sketch_dim=args.sketch_dim,
            decision_only=dec_only,
            device=args.device,
        )
        extracted[mask_name] = ext

        # Save compressed numpy sketches for Block C (reuse without re-sketching!)
        np.savez_compressed(
            out_dir / f"sketches_{mask_name}.npz",
            L13_L21_gate_z=ext["sketches"]["L13_L21_gate_z"],
            L13_L21_gate_z_modnorm=ext["sketches_modnorm"]["L13_L21_gate_z"],
            L16_L23_down_gate=ext["sketches"]["L16_L23_down_gate"],
            L13_L21_attn_gdn_routing=ext["sketches"]["L13_L21_attn_gdn_routing"],
            h_comp=ext["h_comp"],
            h_prompt=ext["h_prompt"],
            labels=labels_flat,
            seeds=seeds_flat,
            char_lens=char_lens_flat,
            masked_tok_counts=ext["masked_tok_counts"],
            full_tok_counts=ext["full_tok_counts"],
            mean_logps=ext["mean_logps"],
        )

        # Evaluate 5-fold seed-grouped CV on BOTH state-paired and unpaired ante-matched datasets
        for ds_name, idx_sel, y_sel, grp_sel, len_sel in [
            ("state_paired", np.arange(2 * M), labels_flat, seeds_flat, char_lens_flat),
            ("unpaired_ante_matched", unp_idx, unp_labels, unp_seeds, unp_lens),
        ]:
            # 4-feature dumb scalar baseline: [||g||_2, mean_logp, masked_tok_len, phase_is_shop]
            scalar_X = np.column_stack(
                [
                    ext["grad_norms"]["L13_L21_gate_z"][idx_sel],
                    ext["mean_logps"][idx_sel],
                    ext["masked_tok_counts"][idx_sel].astype(np.float64),
                    phase_is_shop_flat[idx_sel],
                ]
            )
            ds_out: dict[str, Any] = {
                "n_pos": int(np.sum(y_sel == 1)),
                "n_neg": int(np.sum(y_sel == 0)),
                "mask_fallback_rate": round(ext["mask_fallback_rate"], 4),
                "mean_masked_toks": round(float(np.mean(ext["masked_tok_counts"][idx_sel])), 2),
                "mean_full_toks": round(float(np.mean(ext["full_tok_counts"][idx_sel])), 2),
                "scalar_baseline_4feat": evaluate_scalar_baseline_cv(
                    scalar_X, y_sel, grp_sel, n_splits=args.n_splits, seed=args.seed
                ),
                "mod_energy_shares": ext["mod_energy_shares"],
                "effective_ranks": {},
            }
            for rep_name, feat_mat in [
                ("L13_L21_gate_z", ext["sketches"]["L13_L21_gate_z"][idx_sel]),
                ("L13_L21_gate_z_modnorm", ext["sketches_modnorm"]["L13_L21_gate_z"][idx_sel]),
                ("L16_L23_down_gate", ext["sketches"]["L16_L23_down_gate"][idx_sel]),
                ("L13_L21_attn_gdn_routing", ext["sketches"]["L13_L21_attn_gdn_routing"][idx_sel]),
                ("h_comp", ext["h_comp"][idx_sel]),
                ("h_prompt", ext["h_prompt"][idx_sel]),
            ]:
                ds_out["effective_ranks"][rep_name] = compute_cloud_effective_rank(feat_mat)
                ds_out[rep_name] = evaluate_scorers_cv(
                    features=feat_mat,
                    labels=y_sel,
                    groups=grp_sel,
                    lengths=len_sel,
                    n_splits=args.n_splits,
                    seed=args.seed,
                )
            if ds_name == "state_paired" and mask_name == "decision_only":
                ds_out["label_permutation_null_10trials"] = run_label_permutation_null(
                    ext["sketches"]["L13_L21_gate_z"][idx_sel],
                    y_sel,
                    grp_sel,
                    n_trials=10,
                    n_splits=args.n_splits,
                    seed=args.seed + 900,
                )
            cv_results[ds_name][mask_name] = ds_out
            print(
                f"  [{ds_name} | {mask_name}] L13_L21 OOF AUROC: "
                f"W1={ds_out['L13_L21_gate_z']['exact_w1_chordal_dual']['oof_auroc']:.4f}, "
                f"Sink0.2={ds_out['L13_L21_gate_z']['sinkhorn_chordal_eps0.2']['oof_auroc']:.4f}, "
                f"LinMD={ds_out['L13_L21_gate_z']['linear_mean_diff']['oof_auroc']:.4f}, "
                f"Ridge={ds_out['L13_L21_gate_z']['ridge_probe']['oof_auroc']:.4f}, "
                f"ModNorm-W1={ds_out['L13_L21_gate_z_modnorm']['exact_w1_chordal_dual']['oof_auroc']:.4f}, "
                f"AttnGDN-W1={ds_out['L13_L21_attn_gdn_routing']['exact_w1_chordal_dual']['oof_auroc']:.4f}, "
                f"HComp={ds_out['h_comp']['ridge_probe']['oof_auroc']:.4f}, "
                f"Scalar4={ds_out['scalar_baseline_4feat']['oof_auroc']:.4f}",
                flush=True,
            )

    # Subspace alignment check (parameter-space contrast gradient vs v3_gdn_sft & best_pure_wsp_delta.pt)
    print("\n--- Computing motor-output subspace alignment (v3_gdn_sft & best_pure_wsp_delta.pt) ---", flush=True)
    align_params = select_target_params(
        model, list(range(13, 22)), ("mlp.gate_proj", "linear_attn.in_proj_z", "mlp.down_proj")
    )
    w_contrast = [1.0 / M] * M + [-1.0 / M] * M
    accum = accumulate_weighted_parameter_gradients(
        model=model,
        tokenizer=tokenizer,
        formatted_prompts=prompts_flat,
        completions=comps_flat,
        sample_weights={"contrast": w_contrast},
        target_params=align_params,
        decision_only=True,
        device=args.device,
    )["contrast"]

    v3_deltas = load_v3_sft_lora_deltas([n for n, _ in align_params])
    wsp_raw = torch.load(BEST_PURE_WSP_PATH, map_location="cpu", weights_only=True)
    wsp_deltas = wsp_raw["deltas_bf16"] if isinstance(wsp_raw, dict) and "deltas_bf16" in wsp_raw else wsp_raw

    alignment: dict[str, dict[str, Any]] = {"vs_v3_gdn_sft": {}, "vs_best_pure_wsp_down_proj": {}}
    for pname, g_mat in accum.items():
        if pname in v3_deltas:
            alignment["vs_v3_gdn_sft"][pname] = compute_output_subspace_capture(g_mat, v3_deltas[pname], top_k=16)
        if pname in wsp_deltas:
            alignment["vs_best_pure_wsp_down_proj"][pname] = compute_output_subspace_capture(g_mat, wsp_deltas[pname], top_k=16)

    gate = evaluate_ot_gate(cv_results)
    print(f"\n=== HARD OT GATE VERDICT: {gate['verdict']} ===", flush=True)
    print(json.dumps(gate, indent=2), flush=True)

    out_json = out_dir / "block_b_stage0_results.json"
    out_json.write_text(
        json.dumps(
            {
                "config": vars(args),
                "n_pairs": M,
                "n_unpaired_per_side": len(unp_pos),
                "ot_gate": gate,
                "cv_results": cv_results,
                "subspace_alignment": alignment,
                "total_wall_sec": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[block_b] DONE in {time.perf_counter() - t_all:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
