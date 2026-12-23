# Grad-OT + Balatro WSP Overnight Report (2026-12-14)

Model: `Qwen/Qwen3.5-2B` (BF16 + Windows `fla 0.5.2` / `triton 3.8.0`) on RTX 5070 Laptop GPU (8 GB VRAM).
Wall times: Block A (`L19..23` slice) = 11.1 min | Block A2 (full `L16..23` base) = 62.8 min | Block B (Stage 0) = 14.5 min | Block C (Stage 1) = 182.5 min.

## Executive Verdicts
1. **Block B Hard OT Gate:** **`NO_GO_OT_USE_LINEAR_OR_CAST`** (`gate_passed=False`). Moving to policy-gradient space beats frozen hidden-state mean-diff (`0.9927` vs `0.7814`), but exact chordal `W1` dual (`0.9979`) adds only **`+0.0052`** over telescoped linear mean-diff (`0.9927`) and **`+0.0012`** over a simple Ridge probe (`0.9967`), while even a 4-feature scalar baseline (`||g||_2, logp, len, phase`) hits `0.9783` and `corr_len = -0.3035` fails `< 0.20`. **Colab Stage 2 Verdict: NO-GO for OT-based RL; use linear/CAST/CF-DPO instead.**
2. **Block A / A2 (Exp-6 Pure-WSP):** Dropping `L16..L18 mlp.down_proj` hurt severely (`94% -> 72%` BG, `2.75 -> 1.20` FR(fb)). On the full `L16..L23` blind base, 0-SGD `Exp 6` (`gate_only_r4`) looked ahead on 20 dev seeds (`3.10` vs `2.75` FR(fb)), but was statistically flat/slightly below base on 50 dev seeds (`2.52` vs `2.58`, `p = 0.435`) and 50 quarantined cold seeds (`2.12` vs `2.42`, `95% CI [-0.88, +0.22]`, `p = 0.610`, `W-L-T = 14-14-22`).
3. **Block C (1-Shot Null-Space Gradient / OT Edits on `L13..L18`):** Confirmed our adversarial review's theoretical prediction. Unwhitened 1-step gradients through English-only `P_null` collapsed Balatro legality to `0.0%` at `rel_norm >= 0.003` while keeping English `KL = 0.0014`. At the only passing norm (`rel_norm = 0.0010`, `0.40x` on `in_proj_z`), 1-step unweighted contrast DPO (`1.38` FR(fb), `90.0%` legal) slightly edged Kantorovich margin-weighted contrast (`1.32` FR(fb), `89.5%` legal) and Pos-Only SFT (`1.24`), and beat its sign-flip control (`55%` BG, `78.5%` legal). On quarantined cold seeds (`50000..50049`), `arm3` actually drove **shop legality to `100.0%`** (vs `82.3%` base), **but** simultaneously inverted the hand play/discard ratio (`351 discard / 218 play_hand` vs `260 / 351` base), causing `FR(fb)` to drop `-1.48` blinds (`0.94` vs `2.42`, `p < 0.0001`). **No Block C arm beat `arm0` on quarantined cold seeds.**

## Block A & A2: Exp-6 Depth-Separated Pure-WSP (20 FR / 50 BG Dev Seeds)
| Run / Arm | Gate | PPL | KL | BG50 | FR20 (fb) | FR20 Legal | FR20 (term) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1(L19-23):blind_L19_L23_down_only` | PASS | 8.646 | 0.00118 | 72.0% | 1.20 | 88.8% | 0.75 |
| `A1(L19-23):exp6_depth_sep_gate_only_r1` | KILL | 8.629 | 0.00116 | 65.0% (BG20) | skipped | - | skipped |
| `A1(L19-23):exp6_depth_sep_gate_plus_inprojz_r1` | KILL | 8.639 | 0.00119 | 60.0% (BG20) | skipped | - | skipped |
| `A1(L19-23):exp6_depth_sep_gate_only_r4` | KILL | 8.633 | 0.00127 | 65.0% (BG20) | skipped | - | skipped |
| `A1(L19-23):exp6_depth_sep_gate_plus_inprojz_r4` | KILL | 8.644 | 0.00127 | 55.0% (BG20) | skipped | - | skipped |
| `A2(L16-23):blind_L16_L23_full_down` | PASS | 8.606 | 0.00134 | 94.0% | 2.75 | 87.5% | 0.85 |
| `A2(L16-23):exp6_depth_sep_gate_only_r1` | PASS | 8.630 | 0.00138 | 88.0% | 2.45 | 86.9% | 0.80 |
| `A2(L16-23):exp6_depth_sep_gate_plus_inprojz_r1` | PASS | 8.630 | 0.00138 | 88.0% | 2.25 | 87.7% | 0.75 |
| `A2(L16-23):exp6_depth_sep_gate_only_r4` | PASS | 8.613 | 0.00142 | 86.0% | 3.10 | 86.7% | 0.65 |
| `A2(L16-23):exp6_depth_sep_gate_plus_inprojz_r4` | PASS | 8.638 | 0.00143 | 90.0% | 2.85 | 84.3% | 0.55 |
| `A2(L16-23):exp6_depth_sep_gate_only_r4_matched_norm_rand_ctrl` | KILL | 8.641 | 0.00086 | 58.0% | 1.70 | 69.1% | 0.30 |

## Block B (Stage 0): 5-Fold Seed-Grouped CV Geometry & OT Falsification (`N = 180` pairs)
- Permutation Null (10 trials, `L13_L21_gate_z` `decision_only`): `exact_w1 = 0.4971` (std `0.0485`), `h_prompt = 0.5000` (zero fold leakage).

| Dataset & Mask | Rep | `erank` | Exact `W1` | Sinkhorn `0.2` | Linear Mean-Diff | Ridge | 5-NN | `W1 corr_len` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `state_paired` / `decision_only` | `L13_L21_gate_z` | 30.7 | 0.9979 | 0.9969 | 0.9927 | 0.9967 | 0.9967 | -0.3035 |
| `state_paired` / `decision_only` | `L13_L21_gate_z_modnorm` | 29.5 | 0.9952 | 0.9959 | 0.9913 | 0.9974 | 0.9960 | -0.2898 |
| `state_paired` / `decision_only` | `L16_L23_down_gate` | 17.3 | 0.9897 | 0.9870 | 0.9698 | 0.9967 | 0.9876 | -0.2220 |
| `state_paired` / `decision_only` | `L13_L21_attn_gdn_routing` | 28.2 | 0.9967 | 0.9963 | 0.9916 | 0.9964 | 0.9940 | -0.2845 |
| `state_paired` / `decision_only` | `h_comp` | 6.6 | 0.8818 | 0.8600 | 0.7814 | 0.9669 | 0.9841 | -0.2172 |
| `state_paired` / `decision_only` | `scalar_4feat` | - | - | - | - | 0.9783 | - | - |
| `state_paired` / `full_completion` | `L13_L21_gate_z` | 32.7 | 0.9977 | 0.9959 | 0.9922 | 0.9964 | 0.9946 | -0.3115 |
| `state_paired` / `full_completion` | `L13_L21_gate_z_modnorm` | 32.2 | 0.9960 | 0.9938 | 0.9897 | 0.9969 | 0.9937 | -0.2944 |
| `state_paired` / `full_completion` | `L16_L23_down_gate` | 19.1 | 0.9908 | 0.9863 | 0.9710 | 0.9965 | 0.9906 | -0.2355 |
| `state_paired` / `full_completion` | `L13_L21_attn_gdn_routing` | 29.9 | 0.9972 | 0.9961 | 0.9917 | 0.9967 | 0.9954 | -0.3000 |
| `state_paired` / `full_completion` | `h_comp` | 6.0 | 0.8600 | 0.8727 | 0.7890 | 0.9539 | 0.9882 | -0.0446 |
| `state_paired` / `full_completion` | `scalar_4feat` | - | - | - | - | 0.9865 | - | - |
| `unpaired_ante_matched` / `decision_only` | `L13_L21_gate_z` | 27.8 | 0.9935 | 0.9945 | 0.9901 | 0.9948 | 0.9927 | -0.3209 |
| `unpaired_ante_matched` / `decision_only` | `L13_L21_gate_z_modnorm` | 26.8 | 0.9914 | 0.9915 | 0.9874 | 0.9952 | 0.9921 | -0.3110 |
| `unpaired_ante_matched` / `decision_only` | `L16_L23_down_gate` | 16.7 | 0.9778 | 0.9756 | 0.9635 | 0.9908 | 0.9783 | -0.2496 |
| `unpaired_ante_matched` / `decision_only` | `L13_L21_attn_gdn_routing` | 25.8 | 0.9931 | 0.9925 | 0.9885 | 0.9950 | 0.9908 | -0.3013 |
| `unpaired_ante_matched` / `decision_only` | `h_comp` | 6.5 | 0.8605 | 0.8137 | 0.7683 | 0.9189 | 0.9444 | -0.2343 |
| `unpaired_ante_matched` / `decision_only` | `scalar_4feat` | - | - | - | - | 0.9860 | - | - |
| `unpaired_ante_matched` / `full_completion` | `L13_L21_gate_z` | 29.6 | 0.9923 | 0.9897 | 0.9872 | 0.9925 | 0.9890 | -0.3177 |
| `unpaired_ante_matched` / `full_completion` | `L13_L21_gate_z_modnorm` | 29.1 | 0.9873 | 0.9860 | 0.9831 | 0.9931 | 0.9871 | -0.2988 |
| `unpaired_ante_matched` / `full_completion` | `L16_L23_down_gate` | 18.4 | 0.9783 | 0.9745 | 0.9630 | 0.9869 | 0.9814 | -0.2455 |
| `unpaired_ante_matched` / `full_completion` | `L13_L21_attn_gdn_routing` | 27.4 | 0.9911 | 0.9910 | 0.9873 | 0.9943 | 0.9898 | -0.3077 |
| `unpaired_ante_matched` / `full_completion` | `h_comp` | 5.9 | 0.8343 | 0.8253 | 0.6708 | 0.8869 | 0.9638 | -0.0907 |
| `unpaired_ante_matched` / `full_completion` | `scalar_4feat` | - | - | - | - | 0.9861 | - | - |

## Block C (Stage 1): 5-Arm Strictly Norm-Matched 1-Shot Edits (`rel_norm=0.0010`, `z_ratio=0.40`, `L13..18`)
### Dev Set (50 Seeds: `10000..10049`)
| Arm | Gate | `srank` | PPL | KL | BG50 | FR50 (fb) | FR50 Leg | FR50 (term) | Diff vs Base (fb, 95% CI) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `arm0_blind_base_only` | PASS | - | 8.606 | 0.00134 | 94.0% | 2.58 | 86.7% | 0.84 | reference |
| `arm1_exp6_0sgd` | PASS | 2.19 | 8.609 | 0.00136 | 94.0% | 2.52 | 84.2% | 0.74 | -0.06 [-0.82, +0.58] (p=0.4350, W-L-T=14-13-23) |
| `arm2_pos_only_sft_grad` | PASS | 1.79 | 8.633 | 0.00131 | 70.0% | 1.24 | 85.2% | 0.34 | -1.34 [-2.18, -0.64] (p=0.0007, W-L-T=11-28-11) |
| `arm3_unweighted_contrast_dpo` | PASS | 1.73 | 8.621 | 0.00140 | 78.0% | 1.38 | 90.0% | 0.52 | -1.20 [-2.06, -0.50] (p=0.0026, W-L-T=11-26-13) |
| `arm4_kantorovich_margin_grad` | PASS | 1.74 | 8.627 | 0.00134 | 74.0% | 1.32 | 89.5% | 0.48 | -1.26 [-2.14, -0.52] (p=0.0029, W-L-T=10-29-11) |
| `arm5_matched_norm_rand_ctrl` | PASS | 592.65 | 8.600 | 0.00139 | 90.0% | 2.42 | 86.9% | 0.86 | -0.16 [-0.74, +0.30] (p=0.8294, W-L-T=8-9-33) |
| `signflip(-arm3_unweighted_contrast_dpo)` (20 seeds) | KILL | - | 8.597 | 0.00138 | 55.0% | 2.00 | 78.5% | 0.45 | directional control |

### Quarantined Cold Set (50 Seeds: `50000..50049`, Touched Once)
| Arm | Gate | BG50 | FR50 (fb) | FR50 Leg | FR50 (term) | Diff vs Base (fb, 95% CI) | Diff vs Base (term, 95% CI) |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `arm0_blind_base_only` | PASS | 84.0% | 2.42 | 85.2% | 0.98 | reference | reference |
| `arm1_exp6_0sgd` | PASS | 82.0% | 2.12 | 82.7% | 0.88 | -0.30 [-0.88, +0.22] (p=0.6101, W-L-T=14-14-22) | -0.10 [-0.30, +0.10] (p=0.3813, W-L-T=6-11-33) |
| `arm3_unweighted_contrast_dpo` | KILL | 62.0% | 0.94 | 88.2% | 0.52 | -1.48 [-2.10, -0.88] (p=0.0000, W-L-T=8-33-9) | -0.46 [-0.76, -0.18] (p=0.0049, W-L-T=9-22-19) |
