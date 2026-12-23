# Mechanistic Interpretability & Weight-Space Programming (WSP) Synthesis

*Compiled 2026-12-11 for `weight-space programming experiments` from local [LAB_NAME] / Balatro-Qwen / Alignment-Depth research and 2023–2026 SOTA literature.*

---

## 1. Taxonomy: Pure Weight-Space Programming vs. Hybrid Methods

A central confusion in the literature is lumping **zero-gradient analytical weight construction/editing** together with **low-parameter gradient-based adaptation**. For experimental design, we draw a strict boundary:

| Category | Gradient Descent / SGD? | Core Mechanism | Representative Methods | Best Use Case |
| :--- | :---: | :--- | :--- | :--- |
| **Tier A: Pure WSP — From-Scratch Compilation** | **No (0 steps)** | Compile symbolic programs / ISAs directly into weight matrices & basis-aligned residual subspaces | **RASP / RASP-L**, **Tracr / Craft**, **Loom** (looped analytical transformer), LLM-authored sparse/associative nets (*Sparks of WSP*) | Exact algorithmic circuits, finite-state machines, deterministic routing, small game controllers |
| **Tier B: Pure WSP — Closed-Form Editing & Folding** | **No (0 steps)** | Analytical linear algebra (rank-$k$ updates, ridge regression, null-space projection, orthogonalization, SVD truncation/scaling) on existing weights | **ROME / MEMIT / EMMET**, **AlphaEdit** (ICLR 2025 Oral), **Steer2Edit / NESA**, **Projected / Norm-Preserving Abliteration**, **Takehi et al. Qwen3.5-0.8B loop-direction subtraction**, **L22 SVD rank-truncation & SV scaling**, **Procrustes cross-model transfer** | Unblocking latent circuits (suppressing repetition/refusal loops), injecting explicit key-value lookup tables, folding verified steering vectors permanently into weights, policy/logit bias calibration |
| **Tier C: Inference-Time Activation Interventions** | **No (weights untouched)** | Hook-based residual-stream vector addition or clamping at runtime | **CAA** (`h + alpha * s * v`), **Opus 5.5 trait vectors**, **Answer-boundary steering**, **Hard-pole clamping** | Reversible behavioral probing, causal localization, testing whether a linear direction exists before folding it into weights |
| **Tier D: Hybrid Mechinterp-Guided Training** | **Yes (constrained SGD/RL)** | Use mechinterp/SVD/null-space geometry to constrain *where* or *how* gradients flow | **LoRA-Null** (frozen null-space `A`), **Spectral Surgery** (`arXiv:2603.03995`), **Phase-Conditioned LoReFT**, **4-Round On-Graph Hard-Masked Perspective Banks** (`alignment_depth` v2.1), **KnOTS-TIES** (ICLR 2025) | Learning genuinely new high-branching domain policies without catastrophic forgetting or shallow single-switch collapse |

> **Core Empirical Law (from *Sparks of WSP* Nov 2026 + local Qwen3.5-2B/4B experiments):**
> Pure WSP on pretrained LLMs excels at **unblocking latent circuits** (suppressing pathological loops, amplifying existing task subspaces, writing crisp lookup/routing rules, shifting logit/policy biases) and **compiling clean algorithmic modules from scratch**. It does **not** magically synthesize high-branching, multi-constraint domain judgment that is absent from the pretrained model's representations (e.g., complex multi-stakeholder planning or 150+ Balatro Joker economy pivots).

---

## 2. State of the Art (2023–2026): Literature & Mathematical Mechanisms

### 2.1 From-Scratch Weight-Space Programming & Circuit Compilation
1. **RASP, RASP-L, and Tracr / Craft (Weiss et al.; Lindner et al., DeepMind/ETH):**
   - **RASP** models transformer computation via element-wise maps (`MLP`), **selectors** ($QK^\top$ attention predicates), and **aggregations** ($VO$ routing).
   - **Tracr** compiles RASP into an intermediate linear-algebra IR (**Craft**) with named orthogonal basis directions in the residual stream, then deterministically emits exact decoder-only transformer weights.
   - **RASP-L & Length Generalization:** Transformers length-generalize on algorithmic tasks iff the task is expressible as a short RASP-L program that scales cleanly across sequence lengths.
2. **Loom (Scalable Analytical Neural Computer Architecture, 2025–2026):**
   - Compiles C programs down to a 21–22 opcode ISA executed by an analytically constructed **8-layer looped transformer** (zero training).
   - Uses exact top-2 / argmax attention rather than standard softmax to prevent numerical drift over millions of execution cycles (even verified via FPGA synthesis).
3. **Sparks of Weight-Space Programming (Takehi, Teoh, Zhang, Khattab — MIT CSAIL, Nov 2026):**
   - Demonstrates frontier LLMs (e.g., GPT-6 Astra) natively **reading**, **writing**, and **patching** raw neural network tensors as source code without SGD:
     - **Weight reading:** Identifying which arcade game (*Breakout*, *Pong*, *Pac-Man*) or language a small network was trained on from raw weights alone.
     - **From-scratch writing:** Authoring functional small game-playing networks (and non-Transformer sparse-table / associative-memory structures) that outperform PPO baselines trained for millions of steps.
     - **Surgical LLM repair (`Qwen3.5-0.8B`):** With a 50-forward-pass sandbox budget, the agent traced catastrophic infinite thinking loops (93% hitting 32,768-token cap; MATH-500 = `7.9%`) to specific directions in **layers 15 and 19 `mlp.down_proj`**. Subtracting the loop direction modified **131,072 weights (`0.016%`)** and jumped **MATH-500 `7.9% -> 48.1%`** (replications ~51%), **GSM8K `13.8% -> 67.1%`**, **IFEval `21.0% -> 62.3%`**, dropping token-cap failures `93.0% -> 33.1%`.
     - **Boundary condition:** On non-looping models (e.g., Gemma 3 270M), the same approach yielded virtually zero gain — confirming it **unblocks latent capability** rather than creating new math knowledge. Pure weight-space backdoor auditing also remains fragile.

### 2.2 Closed-Form Associative Memory & Null-Space Constrained Editing
Treating an MLP down-projection $W \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ as a linear associative memory mapping key activations $K \in \mathbb{R}^{d_{\text{ff}} \times n}$ to residual-stream values $V \in \mathbb{R}^{d_{\text{model}} \times n}$:

1. **ROME / MEMIT / EMMET (Closed-Form Regularized Least Squares):**
   Given preserved keys $K_0$, prior edited keys $K_p$, and new target pairs $(K_1, V_1)$ with residual $R = V_1 - W K_1$:
   $$\Delta_{\text{MEMIT}} = R K_1^\top \left( K_0 K_0^\top + K_p K_p^\top + K_1 K_1^\top \right)^{-1}$$
   *Failure mode:* Under sequential or dense multi-edits, $\Delta K_0 \neq 0$, causing cumulative drift and catastrophic forgetting.

2. **AlphaEdit (ICLR 2025 Oral) & AlphaEdit+ (ACL):**
   Project the weight update onto the **null space** of preserved activations $K_0$. Let $K_0 K_0^\top = U \Sigma U^\top$; take the eigenvectors $Q$ corresponding to near-zero eigenvalues (or below variance threshold) so $Q^\top K_0 \approx 0$, and form the projector $P = Q Q^\top$ (equivalently $P = I - U_m U_m^\top$ removing the top-$m$ preserved variance directions):
   $$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left( K_p K_p^\top P + K_1 K_1^\top P + \lambda I \right)^{-1}$$
   Because $\Delta_{\text{AlphaEdit}} K_0 = 0$, existing representations remain mathematically invariant (boosting sequential edit stability >36% over MEMIT). *AlphaEdit+* relaxes strict null-space rigidity via constraint-weighting and value smoothing when new edits conflict with historical edits.

3. **Folding Steering Vectors into Weights (`Steer2Edit` / `NESA`):**
   Convert a runtime steering vector $\alpha z$ (applied on activation keys $K$) into a permanent weight update under null-space constraint $P$:
   $$\Delta^* = \alpha Z K^\top P^\top \left( P K K^\top P^\top + \lambda P P^\top \right)^\dagger$$
   Unlike raw bias injection (which shifts *every* token unconditionally), this fires conditionally when the input state aligns with $K$ while remaining orthogonal to preserved subspaces via $P$.

4. **Weight Orthogonalization & Norm-Preserving / Projected Abliteration (2024–2026):**
   To erase a behavioral direction $\hat{r}$ (unit vector, e.g., refusal or repetition loop) from writer matrices ($W \in \{\texttt{o\_proj}, \texttt{out\_proj}, \texttt{down\_proj}\}$):
   - *Naive rank-1 orthogonalization:* $W \leftarrow W - \hat{r}\hat{r}^\top W$ (often causes collateral reasoning degradation if $\hat{r}$ overlaps benign topic directions).
   - *Projected / Biprojected / Norm-Preserving Abliteration (2025–2026):* First purify $\hat{r}$ by projecting out benign/topic directions ($\hat{r}_\perp = \text{norm}(r - \Pi_{\text{benign}} r)$), apply orthogonalization selectively at causal layers, and optionally rescale row/column norms to preserve downstream LayerNorm/RMSNorm variance geometry.

5. **Dormant-Neuron / Key-Value Slot Writing in SwiGLU MLPs:**
   In a SwiGLU MLP, $y = W_{\text{down}} \big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)$.
   - A single unused or low-activation neuron $j$ can be programmed analytically as a crisp **if-then rule**:
     - Set row $j$ of $W_{\text{gate}}$ to detect trigger pattern $k_{\text{trigger}}$ (with threshold/bias or negative projection against distractors so $\text{SiLU}(w_{\text{gate}, j}^\top x) \approx 0$ off-trigger and $> 0$ on-trigger).
     - Set row $j$ of $W_{\text{up}}$ to score or carry the conditional scalar value.
     - Set column $j$ of $W_{\text{down}}$ to write the desired residual-stream payload $v_{\text{out}}$ (e.g., a logit push aligned with $W_{\text{lm\_head}}[t_{\text{good}}] - W_{\text{lm\_head}}[t_{\text{bad}}]$).

6. **Orthogonal Procrustes Cross-Model Transfer (`ProcrustesGPT`, ACL 2025; 2026 Cross-Model Edit Scaling):**
   Given paired hidden states $H_A, H_B$ from two models (e.g., 0.8B -> 4B or 2B -> 9B), solve $\min_{Q^\top Q = I} \| H_A Q - H_B \|_F$ via SVD of $H_A^\top H_B = U \Sigma V^\top \implies Q = U V^\top$, then map directional edits $v_B = s Q^\top v_A$ before performing a closed-form least-squares write into the recipient model.

### 2.3 Exact Fast SVD & Spectral Editing of LoRA Deltas
For any LoRA update $\Delta W = \frac{\alpha}{r} B A$ ($B \in \mathbb{R}^{d_{\text{out}} \times r}, A \in \mathbb{R}^{r \times d_{\text{in}}}$), exact SVD runs in $O(d r^2)$ instead of $O(d^3)$ via reduced QR:
$$B = Q_b R_b,\quad A^\top = Q_a R_a,\quad M = \frac{\alpha}{r} R_b R_a^\top = U_m \Sigma V_m^\top \implies U = Q_b U_m,\quad V^\top = V_m^\top Q_a^\top$$
- **Effective Rank (`erank`):** With $p_i = \sigma_i^2 / \sum_j \sigma_j^2$, $\text{erank} = \exp(-\sum_i p_i \ln p_i)$.
- **Zero-gradient surgical edits:** Rank-$k$ truncation ($\sigma_{>k} \leftarrow 0$), selective singular-value scaling ($\sigma_i \leftarrow c_i \sigma_i$), or single-SV ablation ($\sigma_j \leftarrow 0$), then refactor exactly back into PEFT factors: $A_{\text{new}} = \sqrt{\Sigma_{\text{new}}/\text{scale}}\, V^\top$, $B_{\text{new}} = U \sqrt{\Sigma_{\text{new}}/\text{scale}}$.
- **KnOTS-TIES (ICLR 2025):** Joint SVD on stacked deltas $[\Delta W_1; \Delta W_2; \dots]$ aligns LoRA bases before TIES sign-election and disjoint mean merging.

---

## 3. Hybrid Linear-Attention Architectures (`Qwen3.5` / `GatedDeltaNet`)

Modern small models (`Qwen3.5-0.8B / 2B / 4B / 9B`) use a **3:1 hybrid stack**: 3 **GatedDeltaNet (GDN)** recurrent linear-attention layers per 1 **Full GQA** layer (`L03, L07, L11, L15, L19, L23` on 24-layer 0.8B/2B; `L03, L07, ..., L31` on 32-layer 4B/9B).

### 3.1 Exact Verified `Qwen3.5` Module Anatomy (from local probes & `alignment_depth` v2.1 audit)
- **GatedDeltaNet (`linear_attn`) layers (75% of attention blocks):**
  - `in_proj_qkv` (`Linear [6144, 2048]` on 2B; `[8192, 2560]` on 4B — `V` sits at offset `4096 + u` on 4B, scaled by 4-tap `conv1d.weight[4096 + u, 0, :].sum()`).
  - `in_proj_z` (`Linear [2048, 2048]` on 2B — output gating branch into `Qwen3_5RMSNormGated`: `weight * silu(gate)`).
  - `out_proj` (`Linear [2048, 2048]` on 2B — **writer** into residual stream).
  - `in_proj_a` (`Linear [16, 2048]` on 2B — per-head multiplicative time-decay gate $\alpha_t$).
  - `in_proj_b` (`Linear [16, 2048]` on 2B — per-head delta-rule write/overwrite gate $\beta_t$).
  - `conv1d` (`Conv1d [6144, 1, 4]` — short causal depthwise conv).
- **Full GQA (`self_attn`) layers (25% of attention blocks):**
  - `q_proj` is **interleaved** `[Q_h, gate_h]` per head (on 4B: `[8192, 2560]` reshaped `(..., 16, 512)` then chunked in 2; `gate_idx = (u // 256)*512 + 256 + (u % 256)`).
  - `k_proj`, `v_proj` (GQA: 4 query heads per KV head), `o_proj` (**writer** into residual stream).
- **MLP (all layers):** SwiGLU `gate_proj` + `up_proj` (**readers**), `down_proj` (**writer**).
- **Normalization & Readout quirks:**
  - `Qwen3_5RMSNorm` uses **zero-centered** `(1.0 + weight.float())` scaling.
  - `vocab_size = 248,320` (massive `lm_head`; always slice hidden states to target tokens before projecting through `lm_head`).

### 3.2 Dual-State Interpretability & Steering Dynamics in GDN Hybrids
- **Delta-rule recurrent memory:** GDN updates a fixed-size state matrix $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ (gated decay + "surgical eraser" delta update).
- **Implications for WSP & Steering:**
  1. Perturbing a residual stream or writer matrix *before* a GDN block propagates **recursively** into $S_t$ across future tokens, unless flushed by decay gate $\alpha_t$.
  2. **Never apply heavy/unconstrained edits to `in_proj_a`, `in_proj_b`, or `conv1d`** — `in_proj_a/b` have tiny rank (`16` dims on 2B) and govern multiplicative recurrence stability; perturbations there risk exponential state blowup or premature state erasure.
  3. **Reader vs. Writer asymmetry:** On 4B (`32` layers), `200` linear modules split cleanly into **136 readers** (`gate_proj`, `up_proj`, `q/k/v_proj`, `in_proj_qkv`, `in_proj_z`) and **64 writers** (`down_proj`, `o_proj`, `out_proj`). Uniformly scaling readers by $c < 1$ crushes newly wired 2- and 3-matrix circuits by $c^2$ to $c^3$ (e.g., $0.25^3 = 0.0156\times$), whereas scaling/editing **writers** acts linearly on the residual bus.

---

## 4. Matrix-to-Rule Mapping Guide: Which Weights to Edit for Which Rules

| Target Weight Matrix | Role in Residual Stream | Best Suited For (WSP Rules) | Recommended Mathematical Operator | Caution / Blast Radius |
| :--- | :--- | :--- | :--- | :--- |
| **`mlp.down_proj`** (mid-to-late layers, e.g., 55%–92% depth; `L15/L19` on 0.8B, `L16/L22` on 2B) | Primary nonlinear **writer** (associative memory value store) | **Lookup tables** (`key -> fact/action`), **suppressing repetition/refusal loops**, **folding steering vectors**, **value-scoring outputs** | AlphaEdit null-space closed-form write; rank-1 projected orthogonalization; dormant-neuron column write; SVD top-$k$ scaling | High leverage; late layers (`L22` on 2B) have severe cross-task subspace sharing (`cos=+0.922`), so **always use null-space projection $P$** if preserving other skills |
| **`mlp.gate_proj` & `mlp.up_proj`** | Nonlinear **readers** (feature detectors & conditional switches) | **Conditional routing (`IF pattern THEN fire`)**, **formatting/schema triggers**, gating dormant neurons | Explicit detector row construction (`w_gate` aligned to trigger activation, orthogonalized against non-triggers); rank-1/low-rank gating | Nonlinear (`SiLU(gate) * up`); avoid uniform shrinkage (`c^2` collapse). Note `L22.mlp.gate_proj` can collapse to `erank=2.08` (near-rank-1 formatting switch) |
| **`lm_head` (Unembedding)** | Final linear **readout** (`d_model -> vocab`) | **Global policy biases**, **formatting/tool-call token priors**, **forbidding/promoting specific output tokens** | Closed-form ridge regression / rank-$k$ row edit on specific token IDs; logit-bias folding (if bias exists or via constant residual direction) | Zero multi-step reasoning; affects *every* context where the final residual aligns with that direction (very low context-selectivity unless paired with a late MLP feature) |
| **`embed_tokens`** | Input **encoding** | **Injecting/aliasing custom symbols or special tokens** (e.g., binding a domain tag to a known semantic vector) | Direct vector assignment / linear combination of existing token embeddings | Only affects exact token IDs; downstream layers must already know how to process the target semantic neighborhood |
| **`self_attn.o_proj` & `linear_attn.out_proj`** | Attention **writers** into residual stream | **Abliterating context-routed reflexes**, **balancing multi-circuit writers**, **copy/routing gain control** | Projected rank-1 orthogonalization; span-locked scalar reweighting ($\gamma_{m,k}$) | Editing `out_proj` in GDN layers changes what gets written *after* recurrent state readout without destabilizing the recurrence itself |
| **`self_attn.q_proj` / `k_proj` / `v_proj` & `linear_attn.in_proj_qkv` / `in_proj_z`** | Attention **readers** (selectors & value extractors) | **In-context attention routing** (Tracr/RASP selectors: "attend to X when Y"), **copying structured fields from prompt** | Analytical low-rank $QK^\top$ bilinear construction (Tracr/Craft style) | On Qwen3.5, remember `q_proj` interleaves `[Q_h, gate_h]`, `v_proj` is GQA-grouped, and `in_proj_qkv` feeds `conv1d` |
| **`linear_attn.in_proj_a`, `in_proj_b`, `conv1d`** | Recurrent decay & write gates | **Keep FROZEN** in standard WSP/LoRA | Only touch in specialized recurrence-horizon studies (tiny rank $\le 4$, 2–5x smaller scale) | High instability; 16-dim bottleneck controls exponential decay/blowup |

---

## 5. Local Empirical Evidence: What Worked, What Failed, & Falsified Hypotheses

### 5.1 Confirmed Local Mechinterp & Zero-Training Wins (`Qwen3.5-2B` Balatro)
From `mechinterp_probe.py`, `mechinterp_l22_svd.py`, `mechinterp_results.json`, and `mechinterp_l22_svd.json` (`Stock` vs `Ambition-10k SFT`):
1. **Architecture Audit Exposed a 75% Blind Spot:** Standard PEFT `target_modules` left all 18 GatedDeltaNet layers (`377M` params) at exact `0.000` delta. Unlocking `in_proj_qkv`, `in_proj_z`, `out_proj` (10 modules total, `0.5x` LR on `linear_attn`, freezing `in_proj_a/b/conv1d`) immediately fixed this.
2. **Causal Activation Patching Pinpointed Twin Bottlenecks (`L16` & `L22`):**
   - `flush_hand` (`Stock=+3.75 -> Amb=+20.625`): `L0..L10` = ~0% recovery; **`L16` jumps to `+46.7%` recovery** (`+7.875` logit delta); **`L22` jumps to `+96.3%`** (`+16.25` delta).
   - `shop_supernova` (`Stock=+8.125 -> Amb=+20.188`): `L0..L12` = ~0–2% recovery; **`L16` jumps to `+46.6%`** (`+5.625`); **`L22` hits `+110.9%`** (`+13.375`).
3. **Extreme Low-Rank Concentration at `L22 MLP`:**
   - `L22.mlp.gate_proj`: **`erank = 2.08`** / 32 (`top6_energy = 94.4%`, `sv0 = 2.538` vs `sv1 = 0.393`).
   - `L22.mlp.down_proj`: **`erank = 6.00`** / 32 (`top6_energy = 83.4%`).
4. **Root-Cause Diagnosis of Catastrophic Forgetting:**
   - Projecting decision-token activations into `L22.mlp.down_proj`'s top-8 singular vectors revealed **`Cosine(hand_avg, shop_avg) = +0.9217`**. Because hand-play and shop-buying funnel through the same rank-6 subspace, narrow shop-only RL (`Hyd-C1` / `Amb-PRM`) directly overwrote hand-play (`blind_gym 92% -> 86%`, `full_run 9.60 -> 4.75` blinds).
5. **Zero-Training Surgical SVD Edits Worked on Probe Margins:**
   - Truncating `L22 MLP` LoRA from `rank=32` to `rank=8` denoised the tail (`hand_flush +20.625 -> +21.0`, `shop_xmult_buy +17.375 -> +17.5`).
   - Scaling `L22 MLP` top-6 singular values by `2.0x` boosted **all 4 probe margins simultaneously with zero gradient steps** (`+20.625 -> +21.25`, `+18.25 -> +18.50`, `+20.0 -> +20.25`, `+17.375 -> +17.875`).

### 5.2 Known Failure Modes & Falsified Approaches (Do Not Repeat!)
1. **Spectral Surgery (`arXiv:2603.03995`) on `Amb-10k` — FALSIFIED on Full-Run Rollouts:**
   - Tuning 3,072 singular-value scalars on a 240-turn balanced calibration set cut calibration loss nearly in half (`0.469 -> 0.244`), **but regressed real unseen `full_run` from `9.60 -> 7.05` blinds and `5% -> 0%` Ante-8 win rate**.
   - *Why:* Because `L22` was dominated by a near-rank-1 formatting vector (`sv0 = 2.538`), optimizing scalar multipliers on a small calibration set overfit token-level cross-entropy / formatting confidence rather than real sequential decision quality.
   - *Lesson for WSP:* **Never validate a weight-space edit solely on teacher-forced logit margins or small calibration loss** — always evaluate end-to-end closed-loop task rollouts on held-out seeds!
2. **Contrast-Pair & Answer-Boundary Activation Steering on Complex Planning (`long-horizon-care`, `Qwen3.5-4B`) — FALSIFIED:**
   - Despite 100% positive held-out projection separation across all extracted layers (`L7, L11, L15, L19, L23`), neither reply-mean contrast vectors (`horizon`, `care`) nor answer-boundary conditioning vectors beat **equal-norm random vectors** or the unsteered baseline on 3-task planning (`default 11.00–11.33/24`, `horizon+care L15 +2 = 8.67/24`, `random L23 = 13.00/24`).
   - *Why:* Linear probe separation on synthetic contrast pairs does **not** imply causal control over multi-constraint reasoning (budget arithmetic, authority limits, rebound effects). High steering strength (`+2` at L15, or `beauty +6` in `opus55-trait-vectors`) also induced repetition loops and quality collapse.
3. **Final-Layer (`Layer 31` / Last Hidden State) Extraction Mismatch:**
   - In `opus55-trait-vectors`, extracting from HF's `last_hidden_state` included the final `RMSNorm`, making layer-31 vectors incompatible with pre-norm block hooks. Always hook **decoder block outputs before final norm**.
4. **Vector Name ≠ Semantic Equivalence:**
   - In `long-horizon-care`, newly extracted `horizon` had `cos = -0.006` with `insight` and `-0.079` with `focus`; `care` had `cos = 0.168` with `compassion`. Never assume named directions are interchangeable across prompt sets or models.
5. **Engineering Traps Specific to `Qwen3.5` Weight Edits:**
   - **No 4-bit QLoRA / NF4** for sensitive GDN edits (elevated quantization divergence; use BF16).
   - **GGUF GDN column permutation:** Upstream GGUF converters mishandled low-rank GDN `out_proj` column permutations (required explicit factor permutation in `export_adapter.py`).
   - **vLLM dynamic LoRA & BF16 merge drift:** `vllm#49354` causes silent no-op on Qwen3.5 GDN dynamic LoRA, and repeated `merge_adapter()`/`unmerge_adapter()` causes cumulative BF16 rounding drift. Always compute `W_base + dW` **out-of-place in FP32 -> cast to BF16**.
   - **Uniform multi-matrix scaling (`0.25^d` collapse):** Scaling all modules by $0.25$ preserves 1st-order nudges to existing switches but crushes newly wired 2–3 matrix circuits (`gate+up+down` or `V+O`) by $0.0625\times$ to $0.0156\times$.

---

## 6. Actionable Implications for Designing Pure WSP Experiments

To maximize the signal-to-noise ratio of our upcoming weight-space programming experiments:

1. **Pick Tasks Where Pure WSP Has Genuine Causal Leverage:**
   - **Tier 1 (High probability of clean zero-gradient success):**
     - Suppressing pathological failure modes (repetition loops, premature `<tool_call>` collapse, refusal/sycophancy reflexes) via **projected rank-1 orthogonalization** in causal `mlp.down_proj` / `o_proj` layers.
     - Writing **exact key-value associative lookup rules** (e.g., deterministic symbol-to-action maps, domain lookup tables, factual overrides) into mid-late `mlp.down_proj` via **AlphaEdit null-space closed-form writes** (`P = I - U_m U_m^T` built from preserved activations $K_0$).
     - Programming **dormant SwiGLU neurons** (`gate_proj` trigger + `up_proj` value + `down_proj` residual payload) for crisp conditional `IF-THEN` rules.
     - Compiling small standalone algorithmic circuits from scratch (Tracr/RASP-style or sparse/associative weight tables as in *Sparks of WSP*).
   - **Tier 2 (Exploratory / harder):** Folding multi-feature steering vectors (`Steer2Edit`) for style/policy shifts; cross-model Procrustes edit transfer (`0.8B -> 2B -> 4B`).
   - **Avoid:** Expecting pure rank-$k$ edits to invent complex multi-step arithmetic or long-horizon strategic judgment out of thin air without either a latent circuit to unblock or explicit external/hybrid scaffolding.
2. **Enforce Strict Verification Hygiene:**
   - Always include **equal-norm random-direction / random-subspace controls** (as in `Steering Protocol.md` and `long-horizon-care`).
   - Always measure **both** target efficacy **and** collateral damage (preserved-task accuracy, KL divergence / perplexity on neutral text, norm ratio $\|\Delta h\|/\|h\|$).
   - Always evaluate **end-to-end generative rollouts** on held-out prompts/seeds — never stop at teacher-forced logit margins.
   - Always run edits in **BF16/FP32 out-of-place** from an immutable base checkpoint, never mutating existing project folders.
