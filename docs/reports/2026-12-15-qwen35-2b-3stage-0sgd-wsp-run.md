# Fork Debrief: 3-Stage 0-SGD Weight-Space Programming Run on `Qwen/Qwen3.5-2B` (2026-12-15)

- **Conversation ID:** `<CONV_ID>`
- **Workspace:** `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore`
- **Model & Protocol:** Standalone `Qwen/Qwen3.5-2B` (`BF16`, `use_kernels=False`, FP32->BF16 merged, `eval_bs=8`, verified 26/26 character-for-character vs unmerged `bs=1` with `7.75x` speedup), strictly **0-SGD** across all 3 stages, zero external bots/rulebots, zero `LogitsProcessor`, unconstrained greedy decoding (`do_sample=False`).
- **Evaluation Hygiene:** Freshly minted quarantined cold sets with **0** ordered-hand or sorted-multiset overlap against all 7,422 prior hands (`all13_wsp_cold_260`, `planet_conflict_cold_100`, `planet_distractor_cold_40`, `english_gate_64` with `1,633` tokens and 0 shared 3-grams vs calibration text).
- **Adversarial Review Loop:** 6 independent pre-/post-stage adversarial reviewers (`0286d80d`, `7bbfdbe3`, `7a275522`, `c9ce0709`, `08228c35`, `24dc17f6`, `6e4b698c`). Pre-stage audits caught critical bugs before GPU launch (dead `conv1d` hook, BPE merges `=S/=D/=C` & `","`, RelP & logprob-ensemble VRAM OOMs, `6144x6144` FP64 pagefile crash -> dual-Gram + hoisted Cholesky, missing `<|im_end|>` EOS stop, Stage-1 head-mask protecting `L19 H2`, sparse-mask bug in `wsp_toolkit.py`, target-blind Householder step). Post-stage audits independently re-graded **16,980** raw transcripts (`4,160` + `10,140` + `4,500`) from scratch with **0** grader mismatches and **0** truncations across all non-collapsed arms (all 3 verdicts: `ACCEPT WITH CAVEATS`).
- **Hardware:** Local RTX 5070 Laptop GPU (`8,151 MiB`), strict `<= 50%` host resource cap; total GPU time `~6.4h` (`169.56m` + `49.88m` + `164.07m`), verified idle on exit (`316 MiB`, `0%`).

---

## 1. Stage 1: White-Box Circuit Autopsy & 0-SGD Compression (`exp7_chain_true100`)

### Circuit Map (`n=80` disjoint minimal 1-card suit-flip pairs)
- **CoT-faithfulness cross-patch:** **`100.0%` (`80/80` both ways)** at `{"hand":"`.
- **Site 1 (`F=` suit counting, zero CoT leak, `n=35`):** Early/mid GDN (`L00` all-pos `+94.6%`, `L12` `+40.3%` led by `L12 H5` `+15.2%` & `L12 H4` `+11.0%`, `L13` `+23.3%` led by `L13 H5` `+13.2%`) feeding FullAttn `L15 H1` (`+19.0%`), `L11 H4` (`+16.7%`), `L19 H6` (`+9.8%`).
- **Site 2 (`{"hand":"` hand arbitration, `n=35`):** FullAttn `L15 H1` (`+28.7%`), `L15 H2` (`+12.9%`), `L11 H4` (`+12.7%`), `L15 H5` (`+9.9%`), `L19 H5` (`+9.1%`), `L19 H1` (`+8.3%`), suppressor `L15 H3` (`-6.4%`), plus GDN `L16` (`+14.3%`), `L22` (`+13.6%`), `L13` (`+12.6%`). Partial RelP vs causal: FullAttn `r=0.899`, GDN `r=0.879`.
- **Site 3 (`cards:[` index pointer readout, `n=24`):** Cleanly dissociated from Site 2. **`L19 H2` (`+44.2%` Site 3 vs `-0.2%` Site 2)**, `L19 H5` (`+35.1%`), `L15 H5` (`+11.4%`), GDN `L22 H11` (`+10.3%`). Partial RelP vs causal: FullAttn **`r=0.975`**, GDN heads **`r=0.983`**.
- **All-13 teacher-forced NLL LOO (`dev_260`, baseline `0.000090`):** Top 5 bottlenecks = `L15` (`+0.005261`, `58x`), `L19` (`+0.001602`, `18x`), `L11` (`+0.000702`, `8x`), `L23`, `L22`.

### Stage 1 Cold Results (`all13_wsp_cold_260` + `english_gate_64`)

| Cold Arm (`N=260`) | Kept Params | `opt` | `all3` | Legal | `KL_vs_stock` | `PPL_ratio` | `4G` |
|---|---:|---:|---:|---:|---:|---:|---|
| `exp7_full` | `100.0%` | `259/260` | `258/260` | `100.0%` | `0.01112` | `1.0099x` | FAIL (`KL`) |
| **`causal_drop4_fullrank`** (prune `[1,2,5,17]`) | `83.1%` | **`260/260`** | **`260/260`** | `100.0%` | **`0.00980`** | `1.0083x` | **PASS** |
| **`causal_drop4_tau88`** (prune + SVD `0.88`) | `34.8%` | `257/260` | `257/260` | `99.62%` | **`0.00938`** | `1.0063x` | **PASS** |
| `frob_drop4_tau88` (Frobenius pruned `[0,1,2,5]`) | `34.4%` | `251/260` | `249/260` | `98.85%` | `0.00881` | `1.0089x` | FAIL (`legal`) |
| `svd_tau88` / `uniform_rank6` | `43.2% / 37.5%` | `258/260` | `258/260` | `99.62%` | `0.01056 / 0.01059` | `1.0073x` | FAIL (`KL`) |
| `rand_drop4_tau88` (`s101/102/103`) | `~35%` | `254 / 253 / 258` | `253 / 252 / 258` | `99.2 / 98.5 / 99.2%` | `0.00811–0.00939` | `1.004–1.008x` | 2 PASS, 1 FAIL |

- **Key findings & caveats:** 0-SGD causal layer pruning repaired `exp7_full`'s Kill-Gate (`KL` `0.01112 -> 0.00980`, `260/260` cold). Magnitude (Frobenius) pruning dropped `L00` and broke scratchpad card tracking (`-8` all-3 vs causal, `p = 0.0215`, reproduced verbatim by `rand_seed101`, the only other arm dropping `L00`). Caveats: Partial RelP had `107x` depth attenuation on `L00` (`r=0.112` with `L00`, `0.443` without), requiring All-13 LOO NLL to protect `L00`; causal selection eliminates tail-risk pruning disasters (`L00`/`L10`) rather than statistically beating every lucky random subset (`seed103 = 258`).

---

## 2. Stage 2: 0-SGD Compositional Merging (`Exp 1A` FullAttn + `Exp 1B` GDN)

- **Convergent interference (Step 2A, 26 stratified All-13 hands):** Disjoint `1A` (`24` FullAttn) and `1B` (`54` GDN) independently converge to **`cos = +0.70..+0.82` (`L15–L21`) and `+0.896` (`L23`)**, causing **`53.4%` peak non-additivity at `L20`** (`66.9%` amplitude saturation + `~32.5°` angular deflection).

| Cold Arm (`N=260`, `direct`) | `opt` | `all3` | Legal | `KL_vs_stock` | `PPL_ratio` | `4G` |
|---|---:|---:|---:|---:|---:|---|
| `1a_raw` / `1b_raw` | `161 / 182` | `143 / 167` | `98.46 / 97.31%` | `0.01071 / 0.00845` | `1.0496 / 1.0149x` | FAIL / FAIL |
| `naive_sum_1_1` (`1A + 1B`) | `147/260` | `84` | `98.08%` | `0.02482` | `1.0733x` | FAIL |
| `best_scalar` (`scalar_06_08_tau90`) | `171/260` | `140` | `98.46%` | `0.01207` | `1.0398x` | FAIL |
| `best_mech` (`mech_interf_p0_09_09_tau90`, in `P_0`) | `114/260` | `98` | `99.23%` | **`0.00156`** | **`1.0027x`** | **PASS** |
| Matched `P_0` halves (`single_1a` / `single_1b`) | `55 / 53` | `7 / 11` | `96.9 / 96.5%` | `0.00098 / 0.00114` | `1.001x` | FAIL |
| 6 matched random controls (`1A+rand`, `1B+rand`) | `50–57` | `7–13` | `95.0–97.3%` | `0.0012–0.0014` | `1.000–1.004x` | FAIL |
| `ctrl_signflip` (`-1A + 1B` in `P_0`) | `23/260` | `1` | `55.00%` | `0.00142` | `1.0029x` | FAIL |
| **`logprob_avg_1a_1b`** (2-model PoE) | **`180/260`** | **`164`** | **`99.62%`** | **`0.00663`** | `1.0282x` | **PASS** |

- **Key findings & caveats:** `best_mech`'s `+59 opt / +91 all3` (`p = 4.63e-11 / 2.30e-25`) jump over its `P_0` halves proves **coherent directional threshold recovery** out of stock Qwen's `"Flush"` prior, **not** complementary cross-family synergy. Post-hoc `P_0` cut Frobenius norm only `~10%` yet stripped `~40–50%` of Balatro activation signal because Balatro prompts are English+JSON (and a harsh `DevKL16` + discrete `>= 258/260` dev legality cliff bypassed `mech_p0_10_10_tau90` (`178/260`) and `mech_s1_logtaper_09_09_tau90` (`181/260`)). Motivated solving *directly inside* `P_0` with activation normalization in Stage 3.

---

## 3. Stage 3: Pure 0-SGD Conditional Weight Surgery (Planet Hierarchy Override)

- **Parent:** Stage 1's `exp7_causal_drop4_fullrank` (`260/260` All-13, `KL_vs_stock = 0.00980`, `4G = PASS`).
- **Pre-edit oracle:** Forcing only `"Two"` at `{"hand":"` triggered Stage 1's untouched `L19 H2/H5` pointer circuit to finish the exact 4 Two Pair indices on **`29/30 (96.7%)`**.
- **Closed-form solver:** Rank-1 Joint-`K_0` Ridge-AlphaEdit (constraining English `P_0` + Lv.1 Flush conflicts + Lv.5 Flush-only distractors + Lv.1 All-13) fit on 40 conflicts + 20 distractors (`0` gradient steps).

| Cold Arm (`N=500`) | `tp_lv5` (`100`) | `lv1` (`100`) | `dist` (`40`) | `all13` (`260`, `opt/all3`) | `KL_vs_parent` (`<0.002`) | `KL_vs_stock` (`<0.01`) | `PPL_ratio` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp7_unedited` | `0/100` | `100/100` | `40/40` | `260 / 260` | `0.00000` (PASS) | `0.00980` (PASS) | `1.0083x` |
| **`joint_k0_mlp`** (5 late SwiGLU `down_proj`, `L15,19,21,22,23`) | **`92/100`** *(98 opt)* | **`100/100`** | **`40/40`** | **`259 / 258`** | **`0.00124` (PASS)** | `0.01056` | **`1.0077x`** |
| `joint_k0_attn` (11 localized `o_proj` heads) | `81/100` *(99 opt)* | `97/100` | `40/40` | `259 / 258` | `0.01970` (FAIL) | `0.02819` (FAIL) | `1.0357x` |
| `householder` (exact norm-preserving 2D rotation) | **`36/100`** *(38 opt)* | **`100/100`** | **`40/40`** | **`260 / 260`** | **`0.00072` (PASS)** | `0.01006` | **`1.0072x`** |
| `ablation_english_only_pnull` | `61/100` | **`53/100`** | `40/40` | `257 / 255` | `0.00044` (PASS) | `0.00982` (PASS) | `1.0079x` |
| `ctrl_unlocalized_early_mlp` (`L00..L05`) | `0/100` | `12/100` | `4/40` | `186 / 139` | `2.09499` (FAIL) | `2.08967` (FAIL) | `10.577x` |
| 3 matched random Joint-`K_0` controls (`s101/102/103`) | **`0/100` (all 3)** | `100/100` | `40/40` | `259–260` | `0.00089–0.00092` | `0.01006–0.01022` | `1.0087–1.0106x` |

- **Key findings & caveats:**
  - `joint_k0_mlp` achieved `0 -> 92/100` canonical (`p = 4.04e-28` vs unedited & all 3 random seeds; `98/100` optimal Balatro Lv.5 score), `100/100` Lv.1, `40/40` conjunctive distractor gating, `259/260` All-13, `1/500` harmless scratchpad swap, and **`16x` lower English drift** than Attention `o_proj` (`KLp = 0.00124` vs `0.01970`, selectivity `144–266x` vs `3–41x`).
  - `ablation_english_only_pnull` directly reproduced the [LAB_NAME] Block C trap (`lv1` collapsed `100/100 -> 53/100`, `p = 1.42e-14`, while English stayed `KLp = 0.00044`).
  - `householder` proved exact norm-preserving 2D weight rotation (`3.1e-9` true FP64 norm diff; `0.0075` logged was an FP32 `.norm()` artifact) achieves `36/100` (`p = 2.91e-11`) with `260/260` All-13 and `0/500` scratchpad drift, bounded only by rotated slice norm `||W c||`.
  - **Caveats:** `joint_k0_mlp` passed the incremental gate (`KLp = 0.00124 < 0.002`) yet missed cumulative `KL_vs_stock < 0.01` by `+0.00056` (`0.01056`) because the parent started at `0.00980` (and `a_base` clamped out `[3.5, 6.5]`). Scope is strictly conditional Flush-vs-Two-Pair priority under `PLANET: Two Pair Lv.5`. `ctrl_unlocalized_early_mlp` was not norm-matched (`sum dW_frob = 184.5`, `27.4x` larger) due to weak early-layer trigger separation.

---

## 4. Generalization Scope (Math, Slay the Spire, Other Games)

- **Transfers directly (0-SGD Joint-`K_0` SwiGLU surgery):** Re-weighting or conditionally flipping *discrete arbitration choices* where the model already has the downstream execution/readout circuit (e.g., Slay the Spire conditional priority rules like "block over strike when enemy intent >= lethal & Frail absent", relic/debuff exceptions, shop buy/skip thresholds; math method routing like "use modular arithmetic / substitution / sanity-check sign before answering"; coding/tool guardrails).
- **Transfers cleanly as a training/compression recipe (Stage 1 + Stage 2):** Using compact token-mixer SFT/RL for core execution primitives (arithmetic, game state tracking, multi-step combat math), then causal pruning to recover English KL, and never naively summing disjoint-module adapters without addressing convergent residual interference.
- **Does NOT transfer via 0-SGD rank-1 edits alone:** Teaching brand-new multi-step algorithms, long-horizon tree search, or 100+ novel card/relic mechanics from scratch when the underlying execution/counting primitives do not yet exist in the weights. Best recipe across math, Slay the Spire, and other games: **minimal token-mixer SFT/RL to build modular primitives + 0-SGD causal pruning to clean KL + 0-SGD Joint-`K_0` SwiGLU edits to patch conditional strategy overrides and failure modes.**

---

## 5. Source Artifacts
- Shared backbone & splits: `src/mechinterp_blind_gym/wsp_common.py`, `src/mechinterp_blind_gym/wsp_splits_and_gates.py`, `src/wsp_toolkit.py`, `results/mechinterp_blind_gym/parity_bench.json`
- Stage 1: `src/mechinterp_blind_gym/wsp_stage1_autopsy_compress.py`, `results/mechinterp_blind_gym/wsp_stage1/stage1_summary.json`
- Stage 2: `src/mechinterp_blind_gym/wsp_stage2_merge_1a1b.py`, `results/mechinterp_blind_gym/wsp_stage2/stage2_summary.json`
- Stage 3: `src/mechinterp_blind_gym/wsp_stage3_zero_sgd_surgery.py`, `results/mechinterp_blind_gym/wsp_stage3/stage3_summary.json`
