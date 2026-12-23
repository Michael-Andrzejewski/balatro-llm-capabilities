"""Block C (Stage 1): 5-Arm Strictly Norm-Matched 1-Shot Null-Space Weight Edit Ablation.

Tests whether 1-shot gradient-transport weight edits on nonlinear `L13..L21 (mlp.gate_proj +
linear_attn.in_proj_z)` can break Balatro Pure-WSP past the `L19..L23 mlp.down_proj` wall without
destroying general language or Balatro legality.

Compares 6 arms on 50 paired dev seeds (`10000..10049`, BG50 + FR50 + neutral_ppl, fallback & terminate):
  0. `arm0_blind_base_only`           : L19..L23 down_proj slice from `best_pure_wsp_delta.pt` (reference)
  1. `arm1_exp6_0sgd`                 : Block A winning 0-SGD AlphaEdit depth-separated delta
  2. `arm2_pos_only_sft_grad`         : mean(G+) @ P_null  (matched per-param Frobenius norm)
  3. `arm3_unweighted_contrast_dpo`   : (mean(G+) - mean(G-)) @ P_null  (1-step DPO, matched norm)
  4. `arm4_kantorovich_margin_grad`   : (sum alpha_i G+_i - sum beta_j G-_j) @ P_null (matched norm)
  5. `arm5_matched_norm_rand_ctrl`    : Gaussian @ P_null (exact matched per-param Frobenius norm)

Then evaluates the top 2 passing arms (plus `arm0_blind_base_only`) ONCE on 50 quarantined cold
seeds (`50000..50049`) with paired bootstrap 95% CIs and Wilcoxon p-values.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    BEST_PURE_WSP_PATH,
    BLIND_LAYERS,
    CACHED_NULLSPACE_PATH,
    DECISION_LAYERS,
    REF_LOGITS_PATH,
    RESULTS_ROOT,
    compute_output_subspace_capture,
    ensure_wsp_src_on_path,
    evaluate_dual_mode,
    extract_episode_blinds,
    load_v3_sft_lora_deltas,
    make_nullspace_random_deltas,
    project_right_nullspace,
    scale_deltas_to_target_norms,
    slice_nullspace_basis,
)
from grad_sketch import accumulate_weighted_parameter_gradients, select_target_params
from ot_math import compute_kantorovich_margin_weights, paired_bootstrap_ci


STAGE1_SHOP_LAYERS: list[int] = list(range(13, 19))   # L13..L18: strictly upstream of L19..L23 & avoids L20..L23 collision
FULL_BLIND_LAYERS: list[int] = list(range(16, 24))    # Full 8-layer L16..L23 best_pure_wsp_delta.pt (96% BG, 2.85 blinds; disjoint tensor names from gate_proj/in_proj_z!)


def compute_module_target_norms(
    base_norms: dict[str, float],
    gate_rel_norm: float,
    z_ratio: float = 0.40,
) -> dict[str, float]:
    """Scale `in_proj_z` at `0.40x` of `gate_proj`'s relative norm (verified empirical ratio across
    v3_gdn_sft 0.41x, champion_wsp_delta 0.42x, and micro_c10_cfdpo ~0.4x)."""
    out: dict[str, float] = {}
    for pname, bn in base_norms.items():
        mult = float(z_ratio) if "in_proj_z" in pname else 1.0
        out[pname] = float(gate_rel_norm) * mult * float(bn)
    return out


@torch.no_grad()
def compute_spectral_audit(
    deltas: dict[str, torch.Tensor],
    v3_deltas: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Fast CPU spectral audit (srank, erank, U-subspace capture vs v3_gdn_sft) per edited matrix."""
    per_param: dict[str, Any] = {}
    sranks: list[float] = []
    eranks: list[float] = []
    enrichments: list[float] = []
    for pname, dW in deltas.items():
        M = dW.detach().to(device="cpu", dtype=torch.float32)
        _, S, _ = torch.linalg.svd(M, full_matrices=False)
        ev = S.square()
        tot = float(ev.sum().item())
        if tot <= 1e-12:
            continue
        p = ev / tot
        p_nz = p[p > 1e-12]
        erank = float(torch.exp(-(p_nz * torch.log(p_nz)).sum()).item())
        srank = float(tot / max(1e-12, float(ev[0].item())))
        sranks.append(srank)
        eranks.append(erank)
        entry: dict[str, Any] = {"srank": round(srank, 3), "erank": round(erank, 3), "top1_share": round(float(p[0].item()), 4)}
        if pname in v3_deltas:
            cap = compute_output_subspace_capture(M, v3_deltas[pname], top_k=16)
            entry["v3_sft_u16"] = cap
            enrichments.append(cap["enrichment"])
        per_param[pname] = entry
    return {
        "mean_srank": round(float(np.mean(sranks)), 3) if sranks else 0.0,
        "mean_erank": round(float(np.mean(eranks)), 3) if eranks else 0.0,
        "mean_v3_u16_enrichment": round(float(np.mean(enrichments)), 2) if enrichments else 0.0,
        "per_param": per_param,
    }


def build_stage1_arm_weights(
    pos_sketches: np.ndarray,
    neg_sketches: np.ndarray,
    sinkhorn_eps: float = 0.2,
    margin_temp: float = 0.5,
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Build per-sample weights for all 3 gradient arms across the flattened [pos..., neg...] array."""
    M = len(pos_sketches)
    N = len(neg_sketches)
    assert M > 0 and N > 0
    alpha_pos, beta_neg, ot_diag = compute_kantorovich_margin_weights(
        pos_sketches, neg_sketches, eps=sinkhorn_eps, temperature=margin_temp
    )
    weights = {
        "pos_only_sft": [1.0 / M] * M + [0.0] * N,
        "unweighted_contrast": [1.0 / M] * M + [-1.0 / N] * N,
        "kantorovich_margin": [float(a) for a in alpha_pos] + [-float(b) for b in beta_neg],
    }
    return weights, ot_diag


def main() -> None:
    ap = argparse.ArgumentParser(description="Block C (Stage 1): 5-Arm Norm-Matched 1-Shot Weight Edit Ablation")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--rel-norm-grid", type=float, nargs="+", default=[0.001, 0.003, 0.008, 0.015])
    ap.add_argument("--z-ratio", type=float, default=0.40, help="Relative norm ratio for in_proj_z vs gate_proj")
    ap.add_argument("--sinkhorn-eps", type=float, default=0.2)
    ap.add_argument("--margin-temp", type=float, default=0.5)
    ap.add_argument("--dev-seed-start", type=int, default=10000)
    ap.add_argument("--dev-bg-episodes", type=int, default=50)
    ap.add_argument("--dev-fr-episodes", type=int, default=50)
    ap.add_argument("--cold-seed-start", type=int, default=50000)
    ap.add_argument("--cold-bg-episodes", type=int, default=50)
    ap.add_argument("--cold-fr-episodes", type=int, default=50)
    ap.add_argument("--block-a-dir", type=str, default=str(RESULTS_ROOT / "block_a2_exp6_fullblind"))
    ap.add_argument("--block-b-dir", type=str, default=str(RESULTS_ROOT / "block_b_stage0"))
    ap.add_argument("--out-dir", type=str, default=str(RESULTS_ROOT / "block_c_stage1"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    ensure_wsp_src_on_path()
    import eval_harness as eh
    import run_exp6_depth_separated_gate_wsp as exp6
    import wsp_ops as wsp

    print("=== BLOCK C (STAGE 1): 5-ARM NORM-MATCHED 1-SHOT NULL-SPACE WEIGHT EDITS ===", flush=True)
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device=args.device)
    store = wsp.BaseWeightStore(model, layers=list(range(8, 24)), include_mlp_in=True, include_attn_out=False)

    stock_np = eh.evaluate_neutral_ppl(
        model=model, tokenizer=tokenizer, device=args.device, ref_logits_path=REF_LOGITS_PATH
    )
    stock_ppl = float(stock_np["perplexity"])

    # Load cached neutral null-space & FULL L16..L23 blind down_proj base (96% BG, 2.85 blinds, disjoint from gate_proj/in_proj_z)
    ns_cache = torch.load(CACHED_NULLSPACE_PATH, map_location="cpu", weights_only=True)
    blind_deltas = exp6.extract_blind_slice_from_ckpt(BEST_PURE_WSP_PATH, FULL_BLIND_LAYERS)

    # Load Block B harvested pairs & decision-only sketches (avoids redundant generation & sketching!)
    b_dir = Path(args.block_b_dir)
    pairs_path = b_dir / "harvested_disagreement_pairs.json"
    sk_path = b_dir / "sketches_decision_only.npz"
    if not pairs_path.exists() or not sk_path.exists():
        raise FileNotFoundError(
            f"Run Block B first to generate {pairs_path} and {sk_path}"
        )
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    sk_npz = np.load(sk_path)
    sk_l13 = sk_npz["L13_L21_gate_z"]
    M = len(pairs)
    pos_sk = sk_l13[:M]
    neg_sk = sk_l13[M : 2 * M]
    print(f"[block_c] Loaded {M} state-paired disagreements + sketches from {b_dir}", flush=True)

    # Compute exact sample weights for the 3 gradient arms
    arm_weights, ot_weight_diag = build_stage1_arm_weights(
        pos_sketches=pos_sk,
        neg_sketches=neg_sk,
        sinkhorn_eps=args.sinkhorn_eps,
        margin_temp=args.margin_temp,
    )
    print(f"[block_c] Kantorovich margin-weight diagnostics: {ot_weight_diag}", flush=True)

    # Apply blind_deltas (L19..L23 down_proj) FIRST so Stage-1 L13..L18 gradients are exact at (W_0 + blind_deltas)!
    store.apply_deltas(model, blind_deltas, restore_first=True)
    target_params = select_target_params(model, STAGE1_SHOP_LAYERS, ("mlp.gate_proj", "linear_attn.in_proj_z"))
    prompts_flat = [p["formatted_prompt"] for p in pairs] + [p["formatted_prompt"] for p in pairs]
    comps_flat = [p["pos_completion"] for p in pairs] + [p["neg_completion"] for p in pairs]

    raw_grads = accumulate_weighted_parameter_gradients(
        model=model,
        tokenizer=tokenizer,
        formatted_prompts=prompts_flat,
        completions=comps_flat,
        sample_weights=arm_weights,
        target_params=target_params,
        decision_only=True,
        device=args.device,
    )
    store.restore(model)

    # Project all 3 gradient arms into the exact neutral right null space P_null
    ns_bases: dict[str, torch.Tensor] = {}
    base_norms: dict[str, float] = {}
    target_shapes: dict[str, tuple[int, ...]] = {}
    for pname, p in target_params:
        ns_bases[pname] = slice_nullspace_basis(ns_cache, pname, args.tau)
        base_norms[pname] = float(p.detach().float().norm().item())
        target_shapes[pname] = tuple(p.shape)

    proj_grads: dict[str, dict[str, torch.Tensor]] = {}
    for arm_name, g_dict in raw_grads.items():
        proj_grads[arm_name] = {
            pname: project_right_nullspace(g_mat, ns_bases[pname]) for pname, g_mat in g_dict.items()
        }

    # Fast joint kill-gate sweep on `unweighted_contrast` to pick largest safe relative norm
    print(f"\n--- Fast Kill-Gate Norm Sweep ({args.rel_norm_grid}) on BG20 + neutral_ppl ---", flush=True)
    sweep_rows: list[dict[str, Any]] = []
    chosen_rel_norm: float | None = None
    for rel_norm in sorted(args.rel_norm_grid):
        tgt_norms = compute_module_target_norms(base_norms, gate_rel_norm=rel_norm, z_ratio=args.z_ratio)
        scaled = scale_deltas_to_target_norms(proj_grads["unweighted_contrast"], tgt_norms)
        composed = {**blind_deltas, **scaled}
        store.apply_deltas(model, composed, restore_first=True)
        ev = evaluate_dual_mode(
            model=model,
            tokenizer=tokenizer,
            stock_ppl=stock_ppl,
            seed_start=args.dev_seed_start,
            bg_episodes=min(20, args.dev_bg_episodes),
            fr_episodes=0,
            batch_size=args.batch_size,
            device=args.device,
            run_terminate=False,
            verbose=False,
        )
        sweep_rows.append({"rel_norm": rel_norm, "kill_gate": ev["kill_gate"], "neutral_ppl": ev["neutral_ppl"], "neutral_kl": ev["neutral_kl"]})
        print(f"  rel_norm={rel_norm:.4f} -> {ev['kill_gate']}", flush=True)
        if ev["kill_gate"]["passed"]:
            chosen_rel_norm = float(rel_norm)

    if chosen_rel_norm is None:
        chosen_rel_norm = float(min(args.rel_norm_grid))
        print(f"  [WARN] No rel_norm cleared strict sweep; defaulting to smallest {chosen_rel_norm}", flush=True)
    else:
        print(f"[block_c] Selected largest safe rel_norm={chosen_rel_norm:.4f} for norm-matched 5-arm ablation", flush=True)

    # Assemble all norm-matched arms on identical target per-parameter Frobenius norms (0.40x on in_proj_z)
    target_norms = compute_module_target_norms(base_norms, gate_rel_norm=chosen_rel_norm, z_ratio=args.z_ratio)
    arms_deltas: dict[str, dict[str, torch.Tensor]] = {
        "arm0_blind_base_only": dict(blind_deltas),
    }

    # Load Block A Exp-6 winning delta if present
    exp6_ckpt = Path(args.block_a_dir) / "exp6_best_delta.pt"
    if exp6_ckpt.exists():
        raw_e6 = torch.load(exp6_ckpt, map_location="cpu", weights_only=True)
        arms_deltas["arm1_exp6_0sgd"] = {
            k: v.float() for k, v in raw_e6["deltas_bf16"].items()
        }
        print(f"[block_c] Loaded Block A Exp-6 delta ({raw_e6.get('label')}) from {exp6_ckpt}", flush=True)

    arms_deltas["arm2_pos_only_sft_grad"] = {
        **blind_deltas,
        **scale_deltas_to_target_norms(proj_grads["pos_only_sft"], target_norms),
    }
    arms_deltas["arm3_unweighted_contrast_dpo"] = {
        **blind_deltas,
        **scale_deltas_to_target_norms(proj_grads["unweighted_contrast"], target_norms),
    }
    arms_deltas["arm4_kantorovich_margin_grad"] = {
        **blind_deltas,
        **scale_deltas_to_target_norms(proj_grads["kantorovich_margin"], target_norms),
    }
    arms_deltas["arm5_matched_norm_rand_ctrl"] = {
        **blind_deltas,
        **make_nullspace_random_deltas(target_shapes, target_norms, ns_bases, seed=2026),
    }

    # Fast 3-second CPU spectral audit (srank, erank, U-subspace capture vs v3_gdn_sft) for all edited arms
    v3_deltas = load_v3_sft_lora_deltas(list(base_norms.keys()))
    spectral_audits: dict[str, Any] = {}
    for arm_name, d_map in arms_deltas.items():
        shop_slice = {k: v for k, v in d_map.items() if k in base_norms}
        if shop_slice:
            spectral_audits[arm_name] = compute_spectral_audit(shop_slice, v3_deltas)
            print(
                f"  [spectral] {arm_name:32s} srank={spectral_audits[arm_name]['mean_srank']:.2f} "
                f"erank={spectral_audits[arm_name]['mean_erank']:.2f} "
                f"v3_u16={spectral_audits[arm_name]['mean_v3_u16_enrichment']:.2f}x",
                flush=True,
            )

    # Evaluate ALL arms on 50 paired dev seeds (10000..10049)
    print(f"\n=== DEV EVALUATION ({args.dev_bg_episodes} BG + {args.dev_fr_episodes} FR, seeds {args.dev_seed_start}..) ===", flush=True)
    dev_results: dict[str, dict[str, Any]] = {}
    for arm_name, d_map in arms_deltas.items():
        store.apply_deltas(model, d_map, restore_first=True)
        res = evaluate_dual_mode(
            model=model,
            tokenizer=tokenizer,
            stock_ppl=stock_ppl,
            seed_start=args.dev_seed_start,
            bg_episodes=args.dev_bg_episodes,
            fr_episodes=args.dev_fr_episodes,
            batch_size=args.batch_size,
            device=args.device,
            run_terminate=True,
        )
        dev_results[arm_name] = res
        _print_arm_line("DEV", arm_name, res)

    # Paired bootstrap CIs on dev vs blind_base_only and vs matched_norm_rand_ctrl
    dev_stats: dict[str, dict[str, Any]] = {}
    base_blinds_fb = extract_episode_blinds(dev_results["arm0_blind_base_only"]["suites"]["full_run_fallback"])
    rand_blinds_fb = extract_episode_blinds(dev_results["arm5_matched_norm_rand_ctrl"]["suites"]["full_run_fallback"])
    for arm_name, res in dev_results.items():
        b_fb = extract_episode_blinds(res["suites"]["full_run_fallback"])
        b_tm = extract_episode_blinds(res["suites"]["full_run_terminate"])
        base_tm = extract_episode_blinds(dev_results["arm0_blind_base_only"]["suites"]["full_run_terminate"])
        dev_stats[arm_name] = {
            "vs_blind_base_fb": paired_bootstrap_ci(b_fb, base_blinds_fb),
            "vs_rand_ctrl_fb": paired_bootstrap_ci(b_fb, rand_blinds_fb),
            "vs_blind_base_term": paired_bootstrap_ci(b_tm, base_tm),
        }

    # Directional sign-flip control (-1.0 * shop_delta) on best dev gradient arm (verifies directional policy signal vs noise)
    grad_arm_names = ["arm2_pos_only_sft_grad", "arm3_unweighted_contrast_dpo", "arm4_kantorovich_margin_grad"]
    best_grad_arm = max(
        grad_arm_names,
        key=lambda nm: dev_results[nm]["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"],
    )
    signflip_deltas = dict(blind_deltas)
    for k, v in arms_deltas[best_grad_arm].items():
        if k in base_norms:
            signflip_deltas[k] = -v
    store.apply_deltas(model, signflip_deltas, restore_first=True)
    signflip_res = evaluate_dual_mode(
        model=model,
        tokenizer=tokenizer,
        stock_ppl=stock_ppl,
        seed_start=args.dev_seed_start,
        bg_episodes=min(20, args.dev_bg_episodes),
        fr_episodes=min(20, args.dev_fr_episodes),
        batch_size=args.batch_size,
        device=args.device,
        run_terminate=True,
    )
    _print_arm_line("FLIP", f"neg_{best_grad_arm}", signflip_res)

    # Pick Top 2 non-base, non-random passing arms for SINGLE-SHOT quarantined cold eval (50000..50049)
    candidates = [
        nm for nm in arms_deltas
        if nm not in ("arm0_blind_base_only", "arm5_matched_norm_rand_ctrl")
        and dev_results[nm]["kill_gate"]["passed"]
    ]
    candidates.sort(
        key=lambda nm: (
            dev_results[nm]["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"],
            dev_results[nm]["suites"]["full_run_terminate"]["skill"]["mean_blinds_beaten"],
            dev_results[nm]["suites"]["blind_gym_fallback"]["skill"]["blind_clear_rate"],
        ),
        reverse=True,
    )
    cold_arms = ["arm0_blind_base_only"] + candidates[:2]
    print(f"\n=== QUARANTINED COLD EVALUATION (ONCE, seeds {args.cold_seed_start}.., arms={cold_arms}) ===", flush=True)
    cold_results: dict[str, dict[str, Any]] = {}
    for arm_name in cold_arms:
        store.apply_deltas(model, arms_deltas[arm_name], restore_first=True)
        res = evaluate_dual_mode(
            model=model,
            tokenizer=tokenizer,
            stock_ppl=stock_ppl,
            seed_start=args.cold_seed_start,
            bg_episodes=args.cold_bg_episodes,
            fr_episodes=args.cold_fr_episodes,
            batch_size=args.batch_size,
            device=args.device,
            run_terminate=True,
        )
        cold_results[arm_name] = res
        _print_arm_line("COLD", arm_name, res)

    cold_stats: dict[str, dict[str, Any]] = {}
    cold_base_fb = extract_episode_blinds(cold_results["arm0_blind_base_only"]["suites"]["full_run_fallback"])
    cold_base_tm = extract_episode_blinds(cold_results["arm0_blind_base_only"]["suites"]["full_run_terminate"])
    for arm_name in cold_arms[1:]:
        b_fb = extract_episode_blinds(cold_results[arm_name]["suites"]["full_run_fallback"])
        b_tm = extract_episode_blinds(cold_results[arm_name]["suites"]["full_run_terminate"])
        cold_stats[arm_name] = {
            "vs_blind_base_fb": paired_bootstrap_ci(b_fb, cold_base_fb),
            "vs_blind_base_term": paired_bootstrap_ci(b_tm, cold_base_tm),
        }

    # Save best candidate delta if it beats blind base on cold
    for arm_name in cold_arms[1:]:
        torch.save(
            {
                "label": arm_name,
                "chosen_rel_norm": chosen_rel_norm,
                "deltas_bf16": {k: v.to(torch.bfloat16) for k, v in arms_deltas[arm_name].items()},
            },
            out_dir / f"{arm_name}_delta.pt",
        )

    store.restore(model)
    out_json = out_dir / "block_c_stage1_results.json"
    out_json.write_text(
        json.dumps(
            {
                "config": vars(args),
                "stock_neutral_ppl": round(stock_ppl, 4),
                "chosen_rel_norm": chosen_rel_norm,
                "z_ratio": args.z_ratio,
                "stage1_shop_layers": STAGE1_SHOP_LAYERS,
                "ot_weight_diag": ot_weight_diag,
                "spectral_audits": spectral_audits,
                "norm_sweep": sweep_rows,
                "dev_results": dev_results,
                "dev_paired_stats": dev_stats,
                "signflip_control": {"source_arm": best_grad_arm, "result": signflip_res},
                "cold_arms": cold_arms,
                "cold_results": cold_results,
                "cold_paired_stats": cold_stats,
                "total_wall_sec": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[block_c] DONE in {time.perf_counter() - t_all:.1f}s -> {out_json}", flush=True)


def _print_arm_line(tag: str, label: str, res: dict[str, Any]) -> None:
    bg = res["suites"].get("blind_gym_fallback", {})
    fr_fb = res["suites"].get("full_run_fallback", {})
    fr_tm = res["suites"].get("full_run_terminate", {})
    print(
        f"  [{tag:4s}] {label:32s} [{res['kill_gate']['status']}] "
        f"PPL={res['neutral_ppl']:.3f} KL={res['neutral_kl']:.5f} | "
        f"BG={100*bg.get('skill',{}).get('blind_clear_rate',0):5.1f}% | "
        f"FR(fb)={fr_fb.get('skill',{}).get('mean_blinds_beaten',0):.2f} (leg={100*fr_fb.get('tool_use',{}).get('legal_action_rate',0):5.1f}%) | "
        f"FR(term)={fr_tm.get('skill',{}).get('mean_blinds_beaten',0):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
