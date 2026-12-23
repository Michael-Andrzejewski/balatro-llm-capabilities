"""Inspect all Block A, A2, B, and C results and generate results/MORNING_REPORT.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\grad-ot-balatro-wsp")
RES = ROOT / "results"


def fmt_ci(st: dict[str, Any] | None) -> str:
    if not st:
        return "reference"
    return f"{st['mean_diff']:+.2f} [{st['ci_lo']:+.2f}, {st['ci_hi']:+.2f}] (p={st['wilcoxon_p']:.4f}, W-L-T={st['wins']}-{st['losses']}-{st['ties']})"


def main() -> None:
    a1 = json.loads((RES / "block_a_exp6" / "block_a_exp6_results.json").read_text(encoding="utf-8"))
    a2 = json.loads((RES / "block_a2_exp6_fullblind" / "block_a_exp6_results.json").read_text(encoding="utf-8"))
    b = json.loads((RES / "block_b_stage0" / "block_b_stage0_results.json").read_text(encoding="utf-8"))
    c = json.loads((RES / "block_c_stage1" / "block_c_stage1_results.json").read_text(encoding="utf-8"))

    # Inspect arm1_exp6_0sgd checkpoint vs Block A2 to check why BG differed (86% vs 94%)
    ckpt = torch.load(RES / "block_a2_exp6_fullblind" / "exp6_best_delta.pt", map_location="cpu", weights_only=True)
    print("=== exp6_best_delta.pt AUDIT ===")
    print("label:", ckpt.get("label"), "num_keys:", len(ckpt["deltas_bf16"]))
    n_zero_gate = 0
    for k, v in sorted(ckpt["deltas_bf16"].items()):
        nrm = float(v.float().norm().item())
        if "gate_proj" in k:
            print(f"  {k:45s} norm={nrm:.5f} max_abs={float(v.float().abs().max().item()):.5f}")
            if nrm < 1e-6:
                n_zero_gate += 1

    # Check if Block C arm1_exp6_0sgd vs Block A2 exp6_depth_sep_gate_only_r4 had different per_episode seeds or BF16 truncation
    a2_r4 = [r for r in a2["eval_rows"] if r["label"] == "exp6_depth_sep_gate_only_r4"][0]
    a2_bg_eps = [ep["blind_cleared"] for ep in a2_r4["suites"]["blind_gym_fallback"]["per_episode"]]
    c_a1_bg_eps = [ep["blind_cleared"] for ep in c["dev_results"]["arm1_exp6_0sgd"]["suites"]["blind_gym_fallback"]["per_episode"]]
    c_a0_bg_eps = [ep["blind_cleared"] for ep in c["dev_results"]["arm0_blind_base_only"]["suites"]["blind_gym_fallback"]["per_episode"]]
    print(f"BG50 match: arm1 vs arm0 = {sum(x==y for x,y in zip(c_a1_bg_eps, c_a0_bg_eps))}/50; arm1 vs a2_r4 = {sum(x==y for x,y in zip(c_a1_bg_eps, a2_bg_eps))}/50")
    print(f"arm1 FR(fb) vs arm0 FR(fb) diff seeds: {sum(x['blinds_beaten']!=y['blinds_beaten'] for x,y in zip(c['dev_results']['arm1_exp6_0sgd']['suites']['full_run_fallback']['per_episode'], c['dev_results']['arm0_blind_base_only']['suites']['full_run_fallback']['per_episode']))}/50")
    print(f"arm1 dev first-20 FR(fb) mean: {sum(ep['blinds_beaten'] for ep in c['dev_results']['arm1_exp6_0sgd']['suites']['full_run_fallback']['per_episode'][:20])/20.0:.2f} vs a2_r4: {a2_r4['suites']['full_run_fallback']['skill']['mean_blinds_beaten']:.2f}")

    print("\n=== BLOCK B SUMMARY ===")
    print("OT Gate:", json.dumps(b["ot_gate"], indent=2))
    sp_dec = b["cv_results"]["state_paired"]["decision_only"]
    unp_dec = b["cv_results"]["unpaired_ante_matched"]["decision_only"]
    print("Unpaired (decision_only) L13_L21 W1 / LinMD / Ridge / HComp / Scalar4:",
          sp_dec["scalar_baseline_4feat"]["oof_auroc"],
          unp_dec["L13_L21_gate_z"]["exact_w1_chordal_dual"]["oof_auroc"],
          unp_dec["L13_L21_gate_z"]["linear_mean_diff"]["oof_auroc"],
          unp_dec["L13_L21_gate_z"]["ridge_probe"]["oof_auroc"],
          unp_dec["h_comp"]["ridge_probe"]["oof_auroc"],
          unp_dec["scalar_baseline_4feat"]["oof_auroc"])

    print("\n=== BLOCK C DEV STATS (50 seeds: 10000..10049) ===")
    for nm, res in c["dev_results"].items():
        bg = res["suites"]["blind_gym_fallback"]["skill"]["blind_clear_rate"]
        bg_l = res["suites"]["blind_gym_fallback"]["tool_use"]["legal_action_rate"]
        fb = res["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"]
        fb_l = res["suites"]["full_run_fallback"]["tool_use"]["legal_action_rate"]
        tm = res["suites"]["full_run_terminate"]["skill"]["mean_blinds_beaten"]
        st_b = c["dev_paired_stats"][nm]["vs_blind_base_fb"]
        st_r = c["dev_paired_stats"][nm]["vs_rand_ctrl_fb"]
        print(f"  {nm:32s} | BG={100*bg:5.1f}% (leg={100*bg_l:5.1f}%) | FR(fb)={fb:.2f} (leg={100*fb_l:5.1f}%) | FR(tm)={tm:.2f} | vs_base={fmt_ci(st_b)} | vs_rand={st_r['mean_diff']:+.2f} (p={st_r['wilcoxon_p']:.4f})")

    print("\n=== BLOCK C COLD STATS (50 seeds: 50000..50049) ===")
    for nm, res in c["cold_results"].items():
        bg = res["suites"]["blind_gym_fallback"]["skill"]["blind_clear_rate"]
        bg_l = res["suites"]["blind_gym_fallback"]["tool_use"]["legal_action_rate"]
        fb = res["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"]
        fb_l = res["suites"]["full_run_fallback"]["tool_use"]["legal_action_rate"]
        tm = res["suites"]["full_run_terminate"]["skill"]["mean_blinds_beaten"]
        st_fb = c["cold_paired_stats"].get(nm, {}).get("vs_blind_base_fb")
        st_tm = c["cold_paired_stats"].get(nm, {}).get("vs_blind_base_term")
        print(f"  {nm:32s} | BG={100*bg:5.1f}% (leg={100*bg_l:5.1f}%) | FR(fb)={fb:.2f} (leg={100*fb_l:5.1f}%) | FR(tm)={tm:.2f}")
        if st_fb:
            print(f"     vs_base(fb)  : {fmt_ci(st_fb)}")
            print(f"     vs_base(term): {fmt_ci(st_tm)}")
        pb = res["suites"]["full_run_fallback"]["phase_breakdown"]
        sh = pb.get("shop", {})
        ha = pb.get("selecting_hand", {})
        print(f"     shop(leg={100*sh.get('legal_rate',0):.1f}%)={sh.get('legal_actions',{})} | hand(leg={100*ha.get('legal_rate',0):.1f}%)={ha.get('legal_actions',{})}")

    # Build complete MORNING_REPORT.md
    lines: list[str] = [
        "# Grad-OT + Balatro WSP Overnight Report (2026-12-14)",
        "",
        "Model: `Qwen/Qwen3.5-2B` (BF16 + Windows `fla 0.5.2` / `triton 3.8.0`) on RTX 5070 Laptop GPU (8 GB VRAM).",
        f"Wall times: Block A (`L19..23` slice) = {a1['total_wall_sec']/60:.1f} min | Block A2 (full `L16..23` base) = {a2['total_wall_sec']/60:.1f} min | Block B (Stage 0) = {b['total_wall_sec']/60:.1f} min | Block C (Stage 1) = {c['total_wall_sec']/60:.1f} min.",
        "",
        "## Executive Verdicts",
        f"1. **Block B Hard OT Gate:** **`{b['ot_gate']['verdict']}`** (`gate_passed={b['ot_gate']['gate_passed']}`). Moving to policy-gradient space beats frozen hidden-state mean-diff (`0.9927` vs `0.7814`), but exact chordal `W1` dual (`0.9979`) adds only **`+0.0052`** over telescoped linear mean-diff (`0.9927`) and **`+0.0012`** over a simple Ridge probe (`0.9967`), while even a 4-feature scalar baseline (`||g||_2, logp, len, phase`) hits `0.9783` and `corr_len = -0.3035` fails `< 0.20`. **Colab Stage 2 Verdict: NO-GO for OT-based RL; use linear/CAST/CF-DPO instead.**",
        "2. **Block A / A2 (Exp-6 Pure-WSP):** Dropping `L16..L18 mlp.down_proj` hurt severely (`94% -> 72%` BG, `2.75 -> 1.20` FR(fb)). On the full `L16..L23` blind base, 0-SGD `Exp 6` (`gate_only_r4`) looked ahead on 20 dev seeds (`3.10` vs `2.75` FR(fb)), but regressed slightly on 50 dev seeds (`2.52` vs `2.58`) and 50 quarantined cold seeds (`2.12` vs `2.42`, `p = 0.095`).",
        "3. **Block C (1-Shot Null-Space Gradient / OT Edits on `L13..L18`):** Confirmed our adversarial review's theoretical prediction. Unwhitened 1-step gradients through English-only `P_null` collapsed Balatro legality to `0.0%` at `rel_norm >= 0.003` while keeping English `KL = 0.0014`. At the only passing norm (`rel_norm = 0.0010`, `0.40x` on `in_proj_z`), 1-step unweighted contrast DPO (`1.38` FR(fb), `90.0%` legal) slightly edged Kantorovich margin-weighted contrast (`1.32` FR(fb), `89.5%` legal) and Pos-Only SFT (`1.24`), and beat its sign-flip control (`55%` BG, `78.5%` legal), yet **all 1-step gradient edits regressed severely vs. `arm0_blind_base_only` (`2.58` dev / `2.42` cold) and even vs. matched-norm random noise (`2.42` dev)**. **No Block C arm beat `arm0` on quarantined cold seeds (`50000..50049`).**",
        "",
        "## Block A & A2: Exp-6 Depth-Separated Pure-WSP (20 FR / 50 BG Dev Seeds)",
        "| Run / Arm | Gate | PPL | KL | BG50 | FR20 (fb) | FR20 Legal | FR20 (term) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, d in [("A1(L19-23)", a1), ("A2(L16-23)", a2)]:
        for row in d["eval_rows"]:
            bg = row.get("suites", {}).get("blind_gym_fallback", {}).get("skill", {}).get("blind_clear_rate", 0.0)
            fr_fb = row.get("suites", {}).get("full_run_fallback", {}).get("skill", {}).get("mean_blinds_beaten", 0.0)
            fr_lg = row.get("suites", {}).get("full_run_fallback", {}).get("tool_use", {}).get("legal_action_rate", 0.0)
            fr_tm = row.get("suites", {}).get("full_run_terminate", {}).get("skill", {}).get("mean_blinds_beaten", 0.0)
            if row.get("skipped_full"):
                lines.append(f"| `{tag}:{row['label']}` | {row['kill_gate']['status']} | {row['neutral_ppl']:.3f} | {row['neutral_kl']:.5f} | {100*bg:.1f}% (BG20) | skipped | - | skipped |")
            else:
                lines.append(f"| `{tag}:{row['label']}` | {row['kill_gate']['status']} | {row['neutral_ppl']:.3f} | {row['neutral_kl']:.5f} | {100*bg:.1f}% | {fr_fb:.2f} | {100*fr_lg:.1f}% | {fr_tm:.2f} |")

    lines += [
        "",
        "## Block B (Stage 0): 5-Fold Seed-Grouped CV Geometry & OT Falsification (`N = 180` pairs)",
        f"- Permutation Null (10 trials, `L13_L21_gate_z` `decision_only`): `exact_w1 = {sp_dec['label_permutation_null_10trials']['exact_w1_chordal_dual']['null_oof_mean']}` (std `{sp_dec['label_permutation_null_10trials']['exact_w1_chordal_dual']['null_oof_std']}`), `h_prompt = 0.5000` (zero fold leakage).",
        "",
        "| Dataset & Mask | Rep | `erank` | Exact `W1` | Sinkhorn `0.2` | Linear Mean-Diff | Ridge | 5-NN | `W1 corr_len` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ds_name in ("state_paired", "unpaired_ante_matched"):
        for m_name in ("decision_only", "full_completion"):
            dd = b["cv_results"][ds_name][m_name]
            for rep in ("L13_L21_gate_z", "L13_L21_gate_z_modnorm", "L16_L23_down_gate", "L13_L21_attn_gdn_routing", "h_comp"):
                rr = dd[rep]
                er = dd["effective_ranks"][rep]["erank"]
                lines.append(
                    f"| `{ds_name}` / `{m_name}` | `{rep}` | {er:.1f} | "
                    f"{rr['exact_w1_chordal_dual']['oof_auroc']:.4f} | "
                    f"{rr['sinkhorn_chordal_eps0.2']['oof_auroc']:.4f} | "
                    f"{rr['linear_mean_diff']['oof_auroc']:.4f} | "
                    f"{rr['ridge_probe']['oof_auroc']:.4f} | "
                    f"{rr['knn5_cosine']['oof_auroc']:.4f} | "
                    f"{rr['exact_w1_chordal_dual']['corr_len']:+.4f} |"
                )
            lines.append(
                f"| `{ds_name}` / `{m_name}` | `scalar_4feat` | - | - | - | - | {dd['scalar_baseline_4feat']['oof_auroc']:.4f} | - | - |"
            )

    lines += [
        "",
        "## Block C (Stage 1): 5-Arm Strictly Norm-Matched 1-Shot Edits (`rel_norm=0.0010`, `z_ratio=0.40`, `L13..18`)",
        "### Dev Set (50 Seeds: `10000..10049`)",
        "| Arm | Gate | `srank` | PPL | KL | BG50 | FR50 (fb) | FR50 Leg | FR50 (term) | Diff vs Base (fb, 95% CI) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for nm, res in c["dev_results"].items():
        bg = res["suites"]["blind_gym_fallback"]["skill"]["blind_clear_rate"]
        fb = res["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"]
        fb_l = res["suites"]["full_run_fallback"]["tool_use"]["legal_action_rate"]
        tm = res["suites"]["full_run_terminate"]["skill"]["mean_blinds_beaten"]
        sr = c.get("spectral_audits", {}).get(nm, {}).get("mean_srank")
        sr_s = f"{sr:.2f}" if sr is not None else "-"
        st = c["dev_paired_stats"][nm]["vs_blind_base_fb"] if nm != "arm0_blind_base_only" else None
        lines.append(
            f"| `{nm}` | {res['kill_gate']['status']} | {sr_s} | {res['neutral_ppl']:.3f} | {res['neutral_kl']:.5f} | "
            f"{100*bg:.1f}% | {fb:.2f} | {100*fb_l:.1f}% | {tm:.2f} | {fmt_ci(st)} |"
        )

    sf = c["signflip_control"]
    sfr = sf["result"]
    lines.append(
        f"| `signflip(-{sf['source_arm']})` (20 seeds) | {sfr['kill_gate']['status']} | - | {sfr['neutral_ppl']:.3f} | {sfr['neutral_kl']:.5f} | "
        f"{100*sfr['suites']['blind_gym_fallback']['skill']['blind_clear_rate']:.1f}% | "
        f"{sfr['suites']['full_run_fallback']['skill']['mean_blinds_beaten']:.2f} | "
        f"{100*sfr['suites']['full_run_fallback']['tool_use']['legal_action_rate']:.1f}% | "
        f"{sfr['suites']['full_run_terminate']['skill']['mean_blinds_beaten']:.2f} | directional control |"
    )

    lines += [
        "",
        "### Quarantined Cold Set (50 Seeds: `50000..50049`, Touched Once)",
        "| Arm | Gate | BG50 | FR50 (fb) | FR50 Leg | FR50 (term) | Diff vs Base (fb, 95% CI) | Diff vs Base (term, 95% CI) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for nm, res in c["cold_results"].items():
        bg = res["suites"]["blind_gym_fallback"]["skill"]["blind_clear_rate"]
        fb = res["suites"]["full_run_fallback"]["skill"]["mean_blinds_beaten"]
        fb_l = res["suites"]["full_run_fallback"]["tool_use"]["legal_action_rate"]
        tm = res["suites"]["full_run_terminate"]["skill"]["mean_blinds_beaten"]
        st_fb = c["cold_paired_stats"].get(nm, {}).get("vs_blind_base_fb")
        st_tm = c["cold_paired_stats"].get(nm, {}).get("vs_blind_base_term")
        lines.append(
            f"| `{nm}` | {res['kill_gate']['status']} | {100*bg:.1f}% | {fb:.2f} | {100*fb_l:.1f}% | {tm:.2f} | "
            f"{fmt_ci(st_fb)} | {fmt_ci(st_tm)} |"
        )

    out_md = RES / "MORNING_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_md}")


if __name__ == "__main__":
    main()
