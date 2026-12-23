"""Exp 5: Pure-WSP Composition, Mandatory Matched-Norm Random Control, and `--full` Evaluation.

Strictly 0 SGD, 0 extra parameters, strictly held-out eval seeds:
  - `blind_gym`: 50 episodes (seeds 10000..10049)
  - `full_run`:  20 episodes (seeds 10000..10019)
  - `neutral_ppl`: 16 held-out sentences + exact KL vs Stock

Steps:
  1. Screen linear superpositions of best Exp 2 (Steer2Edit) + Exp 3 (AlphaEdit) (+ Exp 4 if helpful) on `--fast`.
  2. Run `--full` evaluation on:
     - Best Overall Pure-WSP checkpoint (saved to `results/best_pure_wsp_delta.pt`)
     - Best `exp3_sim_L16_23_lam015_a14` (if distinct from Best Overall)
     - Mandatory Equal-Norm Null-Space-Projected Random Control at exact same layers!
  3. Save all experiment logs and `--full` results to `results/wsp_pure_experiments.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
sys.path.insert(0, str(ROOT / "src"))

import eval_harness as eh
import wsp_ops as wsp
from run_exp3_alphaedit_oracle import extract_oracle_kv_batched, load_cal_turns, pretokenize_turns

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
REF_LOGITS_PATH = RESULTS_DIR / "stock_2b_neutral_ref.pt"
NULLSPACE_CACHE_PATH = CACHE_DIR / "nullspace_L12_L23.pt"
CAL_JSONL_PATH = DATA_DIR / "exp12_cal_turns.jsonl"


def combine_deltas(weighted_list: list[tuple[dict[str, torch.Tensor], float]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for d, w in weighted_list:
        for k, v in d.items():
            term = v.detach().to(device="cpu", dtype=torch.float32) * float(w)
            if k in out:
                out[k] = out[k] + term
            else:
                out[k] = term.clone()
    return out


def compact_summary(label: str, res: dict[str, Any]) -> dict[str, Any]:
    np_res = res["suites"].get("neutral_ppl", {})
    bg = res["suites"].get("blind_gym", {})
    fr = res["suites"].get("full_run", {})
    row = {
        "label": label,
        "preset": res["preset"],
        "neutral_ppl": round(np_res.get("perplexity", 0.0), 4),
        "neutral_kl": round(np_res.get("mean_kl_from_stock", 0.0) or 0.0, 6),
        "bg_clear": round(bg.get("skill", {}).get("blind_clear_rate", 0.0), 4),
        "bg_clean": round(bg.get("skill", {}).get("clean_blind_clear_rate", 0.0), 4),
        "bg_legal": round(bg.get("tool_use", {}).get("legal_action_rate", 0.0), 4),
        "bg_fmt": round(bg.get("tool_use", {}).get("format_valid_rate", 0.0), 4),
        "bg_mean_best": round(bg.get("skill", {}).get("mean_best_hand_score", 0.0), 2),
        "bg_top1_ratio": round(bg.get("strategic_metrics", {}).get("mean_play_score_ratio", 0.0), 4),
        "fr_blinds": round(fr.get("skill", {}).get("mean_blinds_beaten", 0.0), 4),
        "fr_ante": round(fr.get("skill", {}).get("mean_ante", 0.0), 4),
        "fr_clear": round(fr.get("skill", {}).get("blind_clear_rate", 0.0), 4),
        "fr_clean": round(fr.get("skill", {}).get("clean_blind_clear_rate", 0.0), 4),
        "fr_win": round(fr.get("skill", {}).get("win_rate", 0.0), 4),
        "fr_legal": round(fr.get("tool_use", {}).get("legal_action_rate", 0.0), 4),
        "fr_fmt": round(fr.get("tool_use", {}).get("format_valid_rate", 0.0), 4),
        "fr_mean_best": round(fr.get("skill", {}).get("mean_best_hand_score", 0.0), 2),
        "fr_max_best": round(fr.get("skill", {}).get("max_best_hand_score", 0.0), 2),
        "fr_errors": fr.get("tool_use", {}).get("illegal_detail_breakdown", {}),
        "fr_shop_actions": fr.get("phase_breakdown", {}).get("shop", {}).get("legal_actions", {}),
        "fr_blind_actions": fr.get("phase_breakdown", {}).get("blind_select", {}).get("legal_actions", {}),
        "fr_hand_actions": fr.get("phase_breakdown", {}).get("selecting_hand", {}).get("legal_actions", {}),
        "fr_pack_actions": fr.get("phase_breakdown", {}).get("pack_opening", {}).get("legal_actions", {}),
    }
    print(
        f"  >>> [{label} | {res['preset']}] PPL={row['neutral_ppl']:.3f} KL={row['neutral_kl']:.5f} "
        f"| BG clear={100*row['bg_clear']:.1f}% clean={100*row['bg_clean']:.1f}% legal={100*row['bg_legal']:.1f}% "
        f"| FR blinds={row['fr_blinds']:.2f} ante={row['fr_ante']:.2f} clear={100*row['fr_clear']:.1f}% legal={100*row['fr_legal']:.1f}%",
        flush=True,
    )
    return row


def main() -> None:
    print("[exp5] Loading Qwen/Qwen3.5-2B in BF16...", flush=True)
    model, tokenizer = eh.load_qwen_model()
    store = wsp.BaseWeightStore(model, layers=list(range(12, 24)))
    ns_cache = wsp.build_or_load_nullspace(model, tokenizer, NULLSPACE_CACHE_PATH)
    runner = eh.InMemoryQwenRunner(model, tokenizer, greedy=True)

    # Load saved best Exp 2 & Exp 3 deltas
    exp2_d, exp2_meta = wsp.load_deltas_compact(CACHE_DIR / "best_exp2_delta.pt")
    exp3_seq_d, exp3_meta = wsp.load_deltas_compact(CACHE_DIR / "best_exp3_delta.pt")
    print(f"[exp5] Loaded exp2={exp2_meta} and exp3_seq={exp3_meta}", flush=True)

    # Also build exp3_sim_L16_23_lam015_a14 (our 95.0% BG clear / 100% FR SB clear winner!)
    print("[exp5] Rebuilding exp3_sim_L16_23_lam015_a14 delta on disjoint cal turns...", flush=True)
    turns = load_cal_turns(CAL_JSONL_PATH, max_per_phase=160, seed=42)
    tokenized = pretokenize_turns(tokenizer, runner, turns)
    sim_layers = [16, 17, 18, 19, 20, 21, 22, 23]
    K_s, V_s, _ = extract_oracle_kv_batched(
        model, tokenizer, tokenized, sim_layers, batch_size=4, include_anchor_frac=0.08, max_tokens_total=5500
    )
    raw_w = [1.0 + 0.25 * i for i in range(len(sim_layers))]
    w_sum = sum(raw_w)
    exp3_sim_d: dict[str, torch.Tensor] = {}
    for l, rw in zip(sim_layers, raw_w):
        share = 1.4 * (rw / w_sum)
        U_m = wsp.get_U_m(ns_cache, l, tau=0.90)
        exp3_sim_d[f"model.layers.{l}.mlp.down_proj.weight"] = wsp.alphaedit_closed_form_write(
            K_s[l], share * V_s, U_m=U_m, lam_ratio=0.15, device="cuda"
        )
    wsp.save_deltas_compact(exp3_sim_d, CACHE_DIR / "exp3_sim_L16_23_lam015_a14.pt", {"label": "exp3_sim_L16_23_lam015_a14"})

    # ------------------------------------------------------------------
    # Step 1: Fast Screening of Linear Superpositions (Exp 2 + Exp 3)
    # ------------------------------------------------------------------
    compose_candidates: list[tuple[str, dict[str, torch.Tensor]]] = [
        ("compose_e2_0.8_e3sim_0.7", combine_deltas([(exp2_d, 0.8), (exp3_sim_d, 0.7)])),
        ("compose_e2_0.6_e3sim_0.9", combine_deltas([(exp2_d, 0.6), (exp3_sim_d, 0.9)])),
        ("compose_e2_0.7_e3seq_0.7", combine_deltas([(exp2_d, 0.7), (exp3_seq_d, 0.7)])),
        ("compose_e2_1.0_e3sim_0.5", combine_deltas([(exp2_d, 1.0), (exp3_sim_d, 0.5)])),
    ]

    fast_compose_log: list[dict[str, Any]] = []
    best_comp_label = ""
    best_comp_deltas: dict[str, torch.Tensor] | None = None
    best_comp_score = -1.0

    for label, d in compose_candidates:
        print(f"\n=== Fast Screen: {label} ===", flush=True)
        store.apply_deltas(model, d, restore_first=True)
        np_check = eh.evaluate_neutral_ppl(model, tokenizer, ref_logits_path=REF_LOGITS_PATH)
        print(f"  [{label}] PPL={np_check['perplexity']:.4f} | KL={np_check['mean_kl_from_stock']:.6f}", flush=True)
        if np_check["perplexity"] > 8.678 * 1.10 or (np_check["mean_kl_from_stock"] or 0.0) > 0.10:
            print(f"  [{label}] SKIPPED: exceeded kill gate", flush=True)
            continue
        res = eh.evaluate_model(model, tokenizer, preset="fast", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
        row = compact_summary(label, res)
        fast_compose_log.append(row)
        # Balanced composite score prioritizing BOTH full_run blinds & blind_gym clear + legality
        sc = row["fr_blinds"] + 2.5 * row["bg_clear"] + 1.0 * row["fr_legal"]
        if sc > best_comp_score:
            best_comp_score = sc
            best_comp_label = label
            best_comp_deltas = d

    # ------------------------------------------------------------------
    # Step 2: Mandatory `--full` Evaluation (50 blind_gym + 20 full_run + neutral_ppl)
    # ------------------------------------------------------------------
    # Evaluate:
    #   1. Best composed Pure-WSP model
    #   2. Best standalone Exp 3 (`exp3_sim_L16_23_lam015_a14`)
    #   3. Best standalone Exp 2 (`exp2_oracle_hint_sim_a0.25_lam0.3`)
    #   4. Mandatory Equal-Norm Random Control matched to the #1 overall winner!
    full_eval_targets: list[tuple[str, dict[str, torch.Tensor]]] = [
        ("exp3_sim_L16_23_lam015_a14", exp3_sim_d),
        ("exp2_oracle_hint_sim_a0.25_lam0.3", exp2_d),
    ]
    if best_comp_deltas is not None:
        full_eval_targets.insert(0, (best_comp_label, best_comp_deltas))

    full_results: dict[str, Any] = {}
    full_summaries: list[dict[str, Any]] = []
    overall_best_label = ""
    overall_best_deltas: dict[str, torch.Tensor] | None = None
    overall_best_score = -1.0

    for label, d in full_eval_targets:
        print(f"\n================ FULL EVAL: {label} ================", flush=True)
        rel = store.apply_deltas(model, d, restore_first=True)
        res = eh.evaluate_model(model, tokenizer, preset="full", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
        row = compact_summary(label, res)
        row["max_rel_norm"] = round(max(rel.values()), 5)
        row["total_frob_norm"] = round(sum(float(v.norm().item()) ** 2 for v in d.values()) ** 0.5, 4)
        row["n_edited_tensors"] = len(d)
        full_summaries.append(row)
        # Strip per_episode only? Keep per_episode for rigorous analysis!
        full_results[label] = res

        sc = row["fr_blinds"] + 2.5 * row["bg_clear"] + 1.0 * row["fr_legal"]
        if sc > overall_best_score:
            overall_best_score = sc
            overall_best_label = label
            overall_best_deltas = d

    # ------------------------------------------------------------------
    # Step 3: Mandatory Matched-Norm Random Control (`--full`)
    # ------------------------------------------------------------------
    assert overall_best_deltas is not None
    rand_label = f"random_control_matched_to_{overall_best_label}"
    print(f"\n================ FULL EVAL (MANDATORY RANDOM CONTROL): {rand_label} ================", flush=True)
    rand_deltas = wsp.make_matched_norm_random_deltas(
        overall_best_deltas, nullspace_cache=ns_cache, tau=0.90, seed=12345
    )
    # Verify exact Frobenius norm match
    orig_frob = sum(float(v.norm().item()) ** 2 for v in overall_best_deltas.values()) ** 0.5
    rand_frob = sum(float(v.norm().item()) ** 2 for v in rand_deltas.values()) ** 0.5
    print(f"  [random_control] Frobenius norm match: orig={orig_frob:.4f} vs rand={rand_frob:.4f}", flush=True)

    rel_r = store.apply_deltas(model, rand_deltas, restore_first=True)
    res_rand = eh.evaluate_model(model, tokenizer, preset="full", ref_logits_path=REF_LOGITS_PATH, collect_samples=False)
    row_rand = compact_summary(rand_label, res_rand)
    row_rand["max_rel_norm"] = round(max(rel_r.values()), 5)
    row_rand["total_frob_norm"] = round(rand_frob, 4)
    row_rand["n_edited_tensors"] = len(rand_deltas)
    full_summaries.append(row_rand)
    full_results[rand_label] = res_rand

    # Restore stock weights
    store.restore(model)

    # Save best Pure-WSP delta compactly
    best_delta_path = RESULTS_DIR / "best_pure_wsp_delta.pt"
    wsp.save_deltas_compact(
        overall_best_deltas,
        best_delta_path,
        metadata={
            "label": overall_best_label,
            "method": "Pure Weight-Space Programming (0 SGD, 0 extra params)",
            "total_frob_norm": orig_frob,
            "edited_params": sorted(overall_best_deltas.keys()),
        },
    )
    print(f"\n[exp5] Saved best Pure-WSP delta ({overall_best_label}) to {best_delta_path}", flush=True)

    # Aggregate ALL pure-WSP experiments into results/wsp_pure_experiments.json
    def _load_if_exists(p: Path) -> Any:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    master = {
        "best_pure_wsp_label": overall_best_label,
        "best_pure_wsp_delta_path": str(best_delta_path),
        "fast_screening": {
            "exp1_reflex_repair": _load_if_exists(RESULTS_DIR / "exp1_reflex_repair_fast.json"),
            "exp2_steer2edit": _load_if_exists(RESULTS_DIR / "exp2_steer2edit_fast.json"),
            "exp3_alphaedit_oracle": _load_if_exists(RESULTS_DIR / "exp3_alphaedit_oracle_fast.json"),
            "exp4_dormant_swiglu": _load_if_exists(RESULTS_DIR / "exp4_dormant_swiglu_fast.json"),
            "exp5_composition": fast_compose_log,
        },
        "full_eval_summaries": full_summaries,
        "full_eval_detailed": {
            k: {
                "preset": v["preset"],
                "total_wall_sec": v["total_wall_sec"],
                "suites": {
                    sk: {k2: v2 for k2, v2 in sv.items() if k2 != "samples"}
                    for sk, sv in v["suites"].items()
                },
            }
            for k, v in full_results.items()
        },
    }
    out_master = RESULTS_DIR / "wsp_pure_experiments.json"
    out_master.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"[exp5] Saved complete experiment suite to {out_master}", flush=True)


if __name__ == "__main__":
    main()
