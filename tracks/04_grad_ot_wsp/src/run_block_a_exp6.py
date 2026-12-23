"""Block A: Run the unrun Exp-6 Depth-Separated `mlp.gate_proj` + `in_proj_z` Pure-WSP baseline.

Wraps `run_exp6_depth_separated_gate_wsp.py` read-only (zero edits to existing repos):
  - Reuses the already-cached 632.5 MB `neutral_nullspace_L08_23.pt` (saves ~15 min rebuild).
  - Enforces the joint kill gate (neutral_ppl + KL + BG20 + legal_rate) before full eval.
  - Logs BOTH `fallback` and strict `terminate` modes on `full_run`.
  - Saves winning Exp-6 delta and JSON summary inside `grad-ot-balatro-wsp/results/block_a_exp6/`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from common import (
    BEST_PURE_WSP_PATH,
    BLIND_LAYERS,
    CACHED_NULLSPACE_PATH,
    REF_LOGITS_PATH,
    RESULTS_ROOT,
    check_joint_kill_gate,
    ensure_wsp_src_on_path,
    evaluate_dual_mode,
    slice_nullspace_basis,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Block A: Exp-6 Pure-WSP Baseline (Cached Nullspace + Dual Mode)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--prefill-batch-size", type=int, default=1)
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--lam-ratio", type=float, default=0.35)
    ap.add_argument("--shop-scale", type=float, default=0.6)
    ap.add_argument("--max-rel-norm", type=float, default=0.03)
    ap.add_argument("--z-ratio", type=float, default=0.40, help="Relative scale/norm cap for in_proj_z vs gate_proj")
    ap.add_argument("--full-blind-base", action="store_true", help="Use full L16..L23 best_pure_wsp_delta.pt (96% BG) instead of L19..L23 slice")
    ap.add_argument("--max-shop-turns", type=int, default=180)
    ap.add_argument("--bg-episodes", type=int, default=50)
    ap.add_argument("--fr-episodes", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--out-dir", type=str, default=str(RESULTS_ROOT / "block_a_exp6"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    ensure_wsp_src_on_path()
    import eval_harness as eh
    import run_exp6_depth_separated_gate_wsp as exp6
    import wsp_ops as wsp

    print("=== BLOCK A: EXP 6 DEPTH-SEPARATED PURE-WSP BASELINE ===", flush=True)
    model, tokenizer = eh.load_qwen_model("Qwen/Qwen3.5-2B", device=args.device)
    store = wsp.BaseWeightStore(model, layers=list(range(8, 24)), include_mlp_in=True, include_attn_out=False)

    stock_np = eh.evaluate_neutral_ppl(
        model=model, tokenizer=tokenizer, device=args.device, ref_logits_path=REF_LOGITS_PATH
    )
    stock_ppl = float(stock_np["perplexity"])
    print(f"[block_a] Stock neutral_ppl={stock_ppl:.4f}", flush=True)

    assert CACHED_NULLSPACE_PATH.exists(), f"Missing cached nullspace: {CACHED_NULLSPACE_PATH}"
    ns_cache = torch.load(CACHED_NULLSPACE_PATH, map_location="cpu", weights_only=True)
    print(f"[block_a] Loaded cached nullspace ({len(ns_cache['U'])} params) from {CACHED_NULLSPACE_PATH.name}", flush=True)

    blind_layers = list(range(16, 24)) if args.full_blind_base else BLIND_LAYERS
    blind_tag = "blind_L16_L23_full_down" if args.full_blind_base else "blind_L19_L23_down_only"
    blind_deltas = exp6.extract_blind_slice_from_ckpt(BEST_PURE_WSP_PATH, blind_layers)
    print(f"[block_a] Loaded {blind_tag} mlp.down_proj slice ({len(blind_deltas)} tensors)", flush=True)

    shop_turns = exp6.load_phase_cal_turns({"shop", "pack_opening"}, max_per_phase=args.max_shop_turns, seed=42)
    K_shop, R_shop = exp6.extract_shop_gate_contrastive_kv(
        model=model,
        tokenizer=tokenizer,
        shop_turns=shop_turns,
        shop_layers=exp6.SHOP_LAYERS,
        prefill_batch_size=args.prefill_batch_size,
        device=args.device,
    )
    if args.device == "cuda":
        torch.cuda.empty_cache()

    all_ns_bases: dict[str, torch.Tensor] = {}
    base_norms: dict[str, float] = {}
    for pname in list(K_shop.keys()) + list(blind_deltas.keys()):
        all_ns_bases[pname] = slice_nullspace_basis(ns_cache, pname, args.tau)
        p = wsp.get_param_by_name(model, pname)
        base_norms[pname] = float(p.detach().float().norm().item())

    eval_rows: list[dict[str, Any]] = []
    best_deltas: dict[str, torch.Tensor] | None = None
    best_ranks: dict[str, int | None] | None = None
    best_score = (-1.0, -1.0)
    best_label = ""

    # 1. Baseline: Blind-only down_proj slice
    store.apply_deltas(model, blind_deltas, restore_first=True)
    res_blind = evaluate_dual_mode(
        model=model,
        tokenizer=tokenizer,
        stock_ppl=stock_ppl,
        seed_start=args.seed_start,
        bg_episodes=args.bg_episodes,
        fr_episodes=args.fr_episodes,
        batch_size=args.batch_size,
        device=args.device,
        run_terminate=True,
    )
    eval_rows.append({"label": blind_tag, **res_blind})
    _log_row(blind_tag, res_blind)

    # 2. Sweep Exp-6 depth-separated configs (with fast joint kill gate on neutral_ppl + BG20 first!)
    for rank_k in args.ranks:
        for mode_tag, include_z in [(f"gate_only_r{rank_k}", False), (f"gate_plus_inprojz_r{rank_k}", True)]:
            composed = dict(blind_deltas)
            ranks_map: dict[str, int | None] = {p: None for p in blind_deltas}
            for pname in K_shop:
                if (not include_z) and ("in_proj_z" in pname):
                    continue
                is_z = "in_proj_z" in pname
                dW_s = exp6.compute_rank_k_nullspace_update(
                    K=K_shop[pname],
                    R=R_shop[pname],
                    U_m=all_ns_bases[pname],
                    rank_k=rank_k,
                    lam_ratio=args.lam_ratio,
                    scale=args.shop_scale * (args.z_ratio if is_z else 1.0),
                    max_rel_norm=args.max_rel_norm * (args.z_ratio if is_z else 1.0),
                    W_base_norm=base_norms[pname],
                    device=args.device,
                )
                composed[pname] = dW_s
                ranks_map[pname] = rank_k

            label = f"exp6_depth_sep_{mode_tag}"
            rel_norms = store.apply_deltas(model, composed, restore_first=True)

            # Fast joint kill gate (neutral_ppl + BG20) before spending full_run budget
            gate_eval = evaluate_dual_mode(
                model=model,
                tokenizer=tokenizer,
                stock_ppl=stock_ppl,
                seed_start=args.seed_start,
                bg_episodes=min(20, args.bg_episodes),
                fr_episodes=0,
                batch_size=args.batch_size,
                device=args.device,
                run_terminate=False,
                verbose=False,
            )
            if not gate_eval["kill_gate"]["passed"]:
                print(f"  [KILL GATE] {label}: {gate_eval['kill_gate']} -> skipping full_run", flush=True)
                eval_rows.append({"label": label, "skipped_full": True, "mean_rel_norm": round(sum(rel_norms.values()) / len(rel_norms), 5), **gate_eval})
                continue

            res = evaluate_dual_mode(
                model=model,
                tokenizer=tokenizer,
                stock_ppl=stock_ppl,
                seed_start=args.seed_start,
                bg_episodes=args.bg_episodes,
                fr_episodes=args.fr_episodes,
                batch_size=args.batch_size,
                device=args.device,
                run_terminate=True,
            )
            eval_rows.append({"label": label, "mean_rel_norm": round(sum(rel_norms.values()) / len(rel_norms), 5), **res})
            _log_row(label, res)

            fr_fb = res["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"]
            bg_fb = res["suites"]["blind_gym_fallback"]["skill"]["blind_clear_rate"]
            if (fr_fb, bg_fb) > best_score:
                best_score = (fr_fb, bg_fb)
                best_deltas = composed
                best_ranks = ranks_map
                best_label = label

    # 3. Matched-norm null-space random control for winning config
    if best_deltas is not None:
        rand_deltas = exp6.make_depth_separated_random_control(
            deltas=best_deltas,
            nullspace_bases=all_ns_bases,
            ranks_by_param=best_ranks,
            seed=2026,
        )
        store.apply_deltas(model, rand_deltas, restore_first=True)
        res_ctrl = evaluate_dual_mode(
            model=model,
            tokenizer=tokenizer,
            stock_ppl=stock_ppl,
            seed_start=args.seed_start,
            bg_episodes=args.bg_episodes,
            fr_episodes=args.fr_episodes,
            batch_size=args.batch_size,
            device=args.device,
            run_terminate=True,
        )
        eval_rows.append({"label": f"{best_label}_matched_norm_rand_ctrl", **res_ctrl})
        _log_row(f"{best_label}_matched_norm_rand_ctrl", res_ctrl)

        torch.save(
            {
                "label": best_label,
                "deltas_bf16": {k: v.to(torch.bfloat16) for k, v in best_deltas.items()},
                "shop_layers": exp6.SHOP_LAYERS,
                "blind_layers": blind_layers,
            },
            out_dir / "exp6_best_delta.pt",
        )

    store.restore(model)
    summary = {
        "config": vars(args),
        "stock_neutral_ppl": round(stock_ppl, 4),
        "best_label": best_label,
        "eval_rows": eval_rows,
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
    }
    out_json = out_dir / "block_a_exp6_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[block_a] DONE in {summary['total_wall_sec']:.1f}s -> {out_json}", flush=True)


def _log_row(label: str, res: dict[str, Any]) -> None:
    bg = res["suites"].get("blind_gym_fallback", {})
    fr_fb = res["suites"].get("full_run_fallback", {})
    fr_tm = res["suites"].get("full_run_terminate", {})
    print(
        f"  >>> [{label}] [{res['kill_gate']['status']}] PPL={res['neutral_ppl']:.3f} KL={res['neutral_kl']:.5f} "
        f"| BG={100*bg.get('skill',{}).get('blind_clear_rate',0):.1f}% (leg={100*bg.get('tool_use',{}).get('legal_action_rate',0):.1f}%) "
        f"| FR(fb)={fr_fb.get('skill',{}).get('mean_blinds_beaten',0):.2f} (leg={100*fr_fb.get('tool_use',{}).get('legal_action_rate',0):.1f}%) "
        f"| FR(term)={fr_tm.get('skill',{}).get('mean_blinds_beaten',0):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
