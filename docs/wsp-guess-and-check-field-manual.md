# Zero-SGD Guess-and-Check Weight-Space Programming (WSP) Field Manual

*A game-agnostic, rapid mechanistic-interpretability playbook for turning a small hybrid language model (`Qwen/Qwen3.5-2B` or similar GatedDeltaNet + Full-Attention model) into a reliable, strictly greedy game-playing agent in under 1 hour on a single L4 GPU, using **zero gradient descent (0-SGD)**, zero `LogitsProcessor` hacks, and zero external rulebots.*

---

## 0. Ground Rules & Evaluation Integrity

1. **Strictly 0-SGD & Standalone:** All capability upgrades come purely from closed-form linear weight deltas $\Delta W$ synthesized from activation snapshots. Decoding is unconstrained greedy (`do_sample=False`, zero logit masks/processors, zero external policy bots).
2. **Never Overwrite Base Weights:** Keep the starting checkpoint immutable. Store every edit as a composable `.pt` delta file alongside a manifest of its `(pos_constraints, neg_constraints)` snapshot paths so any decision family can be cleanly re-solved from scratch.
3. **Always Merge Out-of-Place in FP32 -> Cast to BF16:** Cache unmodified CPU copies of only the ~10–15 modified parameter tensors. Whenever swapping edits, restore the clean base tensor and add the summed FP32 delta once before casting back to BF16. Never accumulate repeated in-place BF16 edits (prevents rounding drift) and never reload the full 4 GB checkpoint from disk between tests (~0.02s swap instead of ~15s reload).
4. **General-Language Preservation Gate:** Keep a fixed general-English control prompt (no game system prompt) and verify zero format/tool-tag leakage and intact fluency after every major build.
5. **Prevent Single-Seed Overfitting:** Use one primary benchmark seed/position suite for rapid iteration, then validate final milestones on **held-out unseen seeds/positions** from Turn 0 before claiming generalization.

---

## 1. The Four-Layer Agent Circuit Hierarchy (Always Fix Bottom-Up)

Every structured game-playing / tool-using policy decomposes into four ordered circuit layers. **Always fix earlier layers before touching later layers**, because an upstream format or routing change invalidates downstream key activations:

1. **Layer 1 — Mode / Entry Routing (`tok0`):** Choosing the right scratchpad template or reasoning mode at generation step `t=0` for the current game phase.
   - *Why first:* Wrong entry routing causes token-budget overflows and invalid downstream framing. Fixing `tok0` first immediately eliminates cascading syntax errors.
2. **Layer 2 — Hard Legality & Illegal-Action Suppression (Decision Site):** Eliminating illegal moves, out-of-range indices, unavailable actions, and repetitive loops so the agent survives full episodes without forfeiting.
3. **Layer 3 — Exact Output / Tool-Call / Move Schema Copy:** Faithfully copying the chosen scratchpad decision into exact executable syntax (action name, required keys, optional arguments, delimiters).
   - *Architectural note (`Qwen3.5-2B`):* Late full-attention heads (especially `L19` / `L23`) act as dominant syntax/action-name copy heads; when an unfamiliar action token appears, they can misfire by copying a plausible-looking string from the `SYSTEM` prompt or `LEGAL` header instead of the scratchpad.
4. **Layer 4 — Strategic Arbitration & Target/Argument Selection:** Choosing *which* legal action, item, square, or target wins the game, prioritizing cheap rank-1 calibrations of concepts the model already computes upstream.

---

## 2. Hybrid Architecture (`Qwen/Qwen3.5-2B`) & Exact Linear Geometry

`Qwen/Qwen3.5-2B` is a 24-layer `3:1` hybrid stack (`d_model = 2048`, `d_ff = 6144`):
- **6 Full-Attention (GQA) layers:** `L03, L07, L11, L15, L19, L23` (`self_attn.o_proj`, `[2048, 2048]`).
- **18 GatedDeltaNet (GDN) linear-attention layers:** all other layers (`linear_attn.out_proj`, `[2048, 2048]`).
- **24 SwiGLU MLP layers:** all layers (`mlp.down_proj`, `[2048, 6144]`).

### Critical Architectural Rules
1. **Zero-Centered RMSNorm (`1 + gamma`):** `Qwen3_5RMSNorm` multiplies normalized activations by `(1.0 + norm.weight)`, **not** `norm.weight`. Forgetting the `+ 1.0` produces completely wrong Direct Logit Attribution (DLA) and wrong push vectors.
2. **Exact Local Linear Logit Functional (`u_exact`):** At decision position $t$, let $h_{\text{pre}} \in \mathbb{R}^{d}$ be the pre-final-norm residual stream and $\text{rms} = \sqrt{\frac{1}{d}\|h_{\text{pre}}\|_2^2 + \epsilon}$. For target token $y^+$ vs. foil token $y^-$:
   $$u_{\text{exact}} = \frac{(1 + \gamma) \odot (W_{\text{lm}}[y^+] - W_{\text{lm}}[y^-])}{\text{rms}}$$
   Any residual-stream addition $\Delta h$ added before final norm shifts the logit margin $\text{logit}(y^+) - \text{logit}(y^-)$ by $\Delta h \cdot u_{\text{exact}}$ to exact first order.
3. **Which Tensors to Edit (and Never Touch):**
   - **Edit ONLY residual-writing output projections:** `self_attn.o_proj` (`L15, L19, L23`), `linear_attn.out_proj` (`L18, L20, L21, L22`), and `mlp.down_proj` (`L17..L23`).
   - **NEVER edit raw GDN recurrence/decay gates** (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`) with 0-SGD linear deltas; small perturbations cause multiplicative recurrent instability across sequence length.
   - **NEVER edit early layers (`L00–L10`)** for conditional policy fixes; early edits lack clean trigger separation and blow up Frobenius norm and English KL.
4. **Why Heterogeneous Multi-Component Editing Beats MLP-Only:**
   - Late `mlp.down_proj` keys (`L22–L23`) often exhibit `0.93–0.97` cosine similarity between positive and negative states that share identical surface scratchpad prefixes, forcing huge whitening norms.
   - Meanwhile, `self_attn.o_proj` (`L15, L19, L23`) and `linear_attn.out_proj` (`L18–L22`) directly encode the causal observation/prompt difference (`cos = 0.65–0.86`), while `mlp.down_proj` provides high nonlinear selectivity and ~16x lower English KL.
   - **Rule:** Combine all three component families (`o_proj + GDN out_proj + MLP down_proj`) in a single joint solve with closed-form inverse-variance optimal layer allocation (Section 4), rather than editing MLP alone or hand-tuning layer weights.
5. **GDN Long-Context Decay Awareness:** Core decision GDN layers exponentially decay prompt tokens >200 tokens earlier (`<0.5%` survival). If the model repeatedly ignores a crucial game constraint near the top of the prompt, inspect whether `L15/L19/L23` full-attention heads are attending to it (or, if prompt layout is mutable, echo critical constraints within 40 tokens of generation).

---

## 3. The $n=1$ Mechinterp Microscope Protocol

Extract maximum information from every single episode and probe before writing any edit.

### A. What the Microscope Must Capture on Every Failure (`<0.3s` forward pass)
1. **Unconstrained Greedy Generation Trace:** Log every generated token's `(step, token_id, string, prob, entropy H, top-4 competitors with dL)`. Flag every high-entropy bifurcation (`H >= 0.35`).
2. **Exact Decision-Site White-Box Reading:** Run one hooked forward pass at the exact failing token position (`dec_pos`). Switch `model.config._attn_implementation = "eager"` **only** for this single forward pass to extract full-attention weights, then immediately restore fast SDPA/Flash attention. Record:
   - Top-12 logits and exact `target - foil` margin.
   - **24-layer Logit Lens** (applying exact `(1 + gamma)` RMSNorm + `lm_head` at every layer) to see *whether* the right concept already forms upstream and gets suppressed late, or never forms at all.
   - **24-layer Component DLA** (`TokenMixer` vs. `SwiGLU MLP`) plus exact linearity check (`embed + sum(mixer) + sum(mlp) == final_margin`).
   - **Per-Head DLA** (all 48 FullAttn heads + all 288 GDN heads) and **Prompt-Section Attention Map** on `L11, L15, L19, L23` showing which observation block each culprit head reads.
   - **Per-Neuron SwiGLU DLA** (top promoters & suppressors) to identify sharp boolean state neurons.
3. **Thin Activation Snapshot Saved to Disk (`.pt`):** Persist FP32 vectors at `dec_pos` (`u_exact`, `rms_final`, `mlp_act_dec`, `attn_o_in_dec`, `gdn_out_in_dec`) plus **dense non-decision MLP inputs** (`mlp_act_nondec`: up to `96` evenly spaced prompt+prefix tokens excluding position `0` sink and `dec_pos`). Once saved, all cosine diagnostics, solver ablations, LOOCV checks, and edit syntheses run on CPU in seconds with **zero extra GPU calls**.

### B. Three Mandatory Microscope Habits
1. **Causal Verification BEFORE Editing (`force_prefix` / `force_append_toks`):**
   Before synthesizing an edit at a mid-scratchpad token, run one probe forcing **only** that single proposed token and let the model finish freely.
   - If forcing that single token immediately produces the full legal/winning output, you have proven the downstream execution circuit already exists and a minimal targeted edit at that one site will solve the whole failure.
   - If downstream output still breaks, you catch the secondary bug immediately instead of wasting an iteration.
2. **Exact BPE Token-Boundary Hygiene (Critical Gotcha):**
   Tokenizers merge adjacent punctuation + words (e.g., `tok("Plan=move")` can produce a single merged token `'=move'`, whereas autoregressive generation emits `'='` followed by `'move'`).
   - **Always** check the exact token IDs emitted during autoregressive generation.
   - Support explicit token-boundary appending (`probe_append_toks="tok1|tok2"`, `force_append_toks="tok1|tok2"`) that resolves each piece as a single token ID and concatenates IDs directly onto `input_ids`, rather than re-tokenizing concatenated strings.
3. **Cheap `--skip-gen` Contrastive Negative Captures:**
   Capturing a negative or held-out activation snapshot at a known decision prefix does not require autoregressive generation (`skip_gen=True` takes `<0.15s` on L4). Always pair every positive failure snapshot with at least one **minimal contrastive negative** (same prompt/scratchpad scaffold, flipping *only* the decisive observation condition).

---

## 4. Closed-Form Multi-Component Joint-OLS Solver (0-SGD Math)

### Why You Must Consolidate Instead of Stacking Single-State Leaves
1. **Constructive Negative-Sign Interference:** Stacking 5–10 separate rank-1 edits on the same decision site that share a common negative token (e.g., `-W_pass` or `-W_default`) creates constructive negative-sign overshoot on unseen states and non-decision tokens.
2. **Hidden Positive-as-Negative Contradictions:** Sequential editing routinely puts Behavior A's positive state into Behavior B's negative list. When combined, they fight each other, inflating Frobenius norm and causing 50x worse bleed.
3. **English-Only Null-Space Trap:** Projecting solely into the English null-space $P_{\text{eng}}$ without in-domain negative activations keeps general English clean (`KL < 0.001`) while collapsing in-domain specificity (`100% -> 53%`). Always solve **Joint-$K_0$** (English null-space + in-domain hard negatives + dense non-decision tokens) **directly inside** $P_{\text{eng}}$ (never project post-hoc, which destroys 40–50% of in-domain signal).

### The Unified Joint-OLS Objective (Per Parameter Tensor $\Delta W_\ell$)
Pre-compute once on the base model an orthonormal English activation basis $U_{\text{eng}, \ell} \in \mathbb{R}^{d_{\text{in}} \times m}$ from neutral English text (keep singular vectors up to cumulative variance `tau_eng = 0.90`, capped at `max_frac = 0.50` of $d_{\text{in}}$). Define the exact English null-space projector:
$$P_{\text{eng}}(X) = X - (X U_{\text{eng}}) U_{\text{eng}}^\top$$

Given a contradiction-free bank of positive constraints $\{(k_i, r_i, w_i)\}_{i=1}^M$ (where $r_i = s_i \cdot v_{\text{per-logit}, i} \in \mathbb{R}^{d_{\text{out}}}$ is the full residual-stream push vector for desired logit shift $s_i$), weighted hard negative keys $\{(k_{\text{neg}, j}, w_j)\}_{j=1}^N$, and dense non-decision MLP keys $\{k_{\text{nd}, q}\}_{q=1}^Q$:

$$\min_{\Delta W \, P_{\text{eng}} = \Delta W} \; \sum_{i=1}^M \lambda_{\text{pos}} w_i \|\Delta W k_i - r_i\|_2^2 + \sum_{j=1}^N \frac{\lambda_{\text{neg}} w_j}{\sum_{j'} w_{j'}} \|\Delta W k_{\text{neg}, j}\|_2^2 + \frac{\lambda_{\text{nd}}}{Q} \sum_{q=1}^Q \|\Delta W k_{\text{nd}, q}\|_2^2 + \lambda_{\text{ridge}} \|\Delta W\|_F^2$$

### Fast Exact Dual-Gram Solve (Row-Space FP64 + Thin-QR Spectral Audit)
Because total constraint rows $R = M + N + Q$ is much smaller than $d_{\text{in}} = 6144$ (or $2048$):
1. Project every row into $P_{\text{eng}}$ and stack weighted rows into $A \in \mathbb{R}^{R \times d_{\text{in}}}$ and target matrix $B \in \mathbb{R}^{R \times d_{\text{out}}}$ (zeros for negative and non-decision rows).
2. Solve the small $R \times R$ linear system in **`float64`**:
   $$(A A^\top + \lambda_{\text{ridge}} I_R)\,\alpha = B$$
3. Re-project the small $R$-row factor for exact machine-precision English orthogonality: $A_{\text{clean}} = P_{\text{eng}}(A)$, and form the unit-shift solution:
   $$\Delta W_{\ell}^{(1)} = \alpha^\top A_{\text{clean}} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$$
4. **Thin-QR Exact Singular Values (~50x faster than `eigvalsh`):** Compute $R_A = \text{qr}(A_{\text{clean}}^\top).R$ and $R_B = \text{qr}(\alpha^\top).R$ (both $R \times R$); then $\sigma(\Delta W_\ell^{(1)}) = \text{svdvals}(R_B R_A^\top)$. Use this to compute `eff_rank` and top singular values on every solve.

### Closed-Form Inverse-Variance Optimal Layer Allocation (Zero Extra Solves!)
Because each component's OLS solve is homogeneous in its assigned target fraction ($\Delta W_\ell(f_\ell) = f_\ell \Delta W_\ell^{(1)}$), minimizing total squared Frobenius norm $\sum_\ell f_\ell^2 c_\ell^2$ (where $c_\ell = \|\Delta W_\ell^{(1)}\|_F$) subject to $\sum_\ell f_\ell = 1$ yields the globally optimal allocation with **zero extra matrix solves**:
$$f_\ell^* = \frac{1 / c_\ell^2}{\sum_k 1 / c_k^2}, \qquad \|\Delta W^*\|_F = \left(\sum_\ell c_\ell^{-2}\right)^{-1/2}$$
Apply an iterative water-filling clamp (`max_layer_frac = 0.25`) and renormalize remaining free components so no single tensor absorbs runaway norm.
- **Default candidate component pool (10–14 tensors):** `attn o_proj` on `(15, 19, 23)`, `gdn out_proj` on `(18, 20, 21, 22)`, and `mlp down_proj` on `(17, 18, 19, 20, 21, 22, 23)`.
- Always print a **cosine separability table** (`mean_pp`, `max_pn`, `gap = mean_pp - max_pn`, `worst_neg`) across candidate components before solving to confirm the causal trigger is genuinely linearly separable.

---

## 5. Four Core 0-SGD Edit Primitives (When to Use Each)

### Primitive 1 — Minimal Contrastive Pair Flip
- **Use when:** A specific observation condition should switch action $y^-$ to $y^+$ (e.g., mode routing `tok0`, schema key repair, conditional move trigger).
- **Push vector:** $v_{\text{per-logit}} = u_{\text{exact}} / \|u_{\text{exact}}\|_2^2$ (so $v \cdot u_{\text{exact}} = 1$).
- **Key rule:** Pair every positive with its closest minimal contrastive negative (identical format/phase, flipping *only* the trigger).

### Primitive 2 — Multi-Foil Target Push
- **Use when:** Boosting $y^+$ over top competitor $y^-_1$ risks elevating a second wrong competitor $y^-_2$ (common in 3-way or 4-way ties at `Plan=` or JSON key tokens).
- **Push vector:** Form a weighted contrast $u_{\text{mix}} = \sum_k \omega_k u(y^+, y^-_k)$ and normalize $v_{\text{per-logit}} = u_{\text{mix}} / (u_{\text{mix}} \cdot u_{\text{primary}})$.

### Primitive 3 — Gram-Schmidt Orthogonal Negative Action Ban
- **Use when:** One action token $y_{\text{bad}}$ is **universally illegal or blunderous** in a state class $S$, *but the correct legal replacement varies by context* among legal alternatives $\{y_1, \dots, y_m\}$. Forcing a single replacement (like $y_1 - y_{\text{bad}}$) would corrupt states in $S$ where $y_2$ is better!
- **Construction:** Let $w_t = (1 + \gamma) \odot W_{\text{lm}}[t] / \text{rms}$ for $t \in \{y_{\text{bad}}, y_1, \dots, y_m\}$. Orthonormalize $\{w_{y_1}, \dots, w_{y_m}\}$ via Gram-Schmidt into $Q$, then project $-w_{y_{\text{bad}}}$ strictly orthogonal to $\text{span}(Q)$:
  $$v_{\perp} = (-w_{y_{\text{bad}}}) - Q (Q^\top (-w_{y_{\text{bad}}}))$$
  Normalize $v_{\text{per-logit}} = v_{\perp} / (v_{\perp} \cdot (-w_{y_{\text{bad}}}))$ so that:
  - $v_{\text{per-logit}} \cdot w_{y_{\text{bad}}} = -1.0000$ (exact suppression of the illegal action), and
  - $v_{\text{per-logit}} \cdot w_{y_k} = 0.0000$ for every legal alternative $y_k$!
- **Result:** Cleanly removes the illegal action with ~1,000:1+ selectivity while letting the model's intact upstream policy pick the right context-dependent legal move.

### Primitive 4 — Rank-1 Downstream Margin Calibration (Unlocking Existing Circuits)
- **Use when:** The Logit Lens / Per-Head DLA reveals that a mid-layer head *already* separates positive from negative states cleanly (e.g., `+5` to `+8` logit gap between true and false states), and the final decision token only misses by `-0.3` to `-1.5` logits due to a generic surface-pattern bias.
- **Construction:** Run the exact Joint-OLS solver with 2–4 diverse positive examples vs. 4–8 minimal contrastive negatives (`desired_shift ~ +6.0`).
- **Signature of a true circuit unlock:** Tiny Frobenius norm (`frob ~ 0.05–0.15`), **`eff_rank = 1.00` on every layer**, negligible total norm delta (`+0.001`), and strong **leave-one-out (LOOCV) zero-shot transfer** across unseen states.

---

## 6. Verified Hyperparameters, Calibration & Hygiene Laws

Use these battle-tested starting values immediately instead of sweeping from scratch:

| Parameter / Budget | Verified Default | Why |
| :--- | :--- | :--- |
| `lam_pos` | `16.0` | Strong positive fit without overriding regularization |
| `lam_neg` | `350.0 – 450.0` (default `400.0`) | Balances near-zero guard bleed against OOS transfer; `>= 900` hurts zero-shot transfer |
| `lam_nondec` | `16.0` (with `24–96` rows/snap, `~500–1,500+` total) | Never aggressively subsample `nondec` rows down to `<= 8`/snap or scratchpad punctuation will bleed |
| `lam_ridge` | `2.0` (range `1.0 – 3.0`) | Stabilizes dual-Gram inversion and improves OOS generalization |
| `tau_eng` / `max_eng_frac` | `0.90` / `0.50` | Keeps English control output identical (`leak=False`) |
| `auto_optimal_fracs` / `max_layer_frac` | `True` / `0.25` | Globally Frobenius-minimal routing across `o_proj + GDN + MLP` |
| **OOS Transfer Attenuation ($\rho_{\text{OOS}}$)** | `0.65 – 0.80` | Unseen game states receive ~65–80% of in-sample linear shift |
| **Target Shift Sizing (MPES + OOS)** | `s = (-m_base + margin_tgt) / 0.72` with `margin_tgt = 5..8` | Avoid extreme `+30` overkill (norm bloat), but always account for $\rho_{\text{OOS}}$ attenuation |
| **Frobenius Budgets** | Single tactical edit `0.03–0.30`; full consolidated stack `<= 4.0–4.5` | If a single edit needs `frob > 1.0`, you likely have a pos/neg contradiction, wrong component pool, or missing contrastive diversity |

### Mandatory Pre-Solve & Post-Solve Checks (CPU, <5 Seconds)
1. **Contradiction Audit:** Deduplicate all snapshot paths by basename and assert `pos_set ∩ neg_set == ∅`. Also flag any `(pos, neg)` pair with raw cosine `> 0.99` on any layer (almost always a mislabeled duplicate or conflicting rule).
2. **LOOCV / Held-Out Zero-Shot Check:** Whenever a behavior has `>= 2` positive examples, compute leave-one-out linear shift on CPU (`eval_deltas_on_thin`) before spending GPU time. If LOOCV drops near zero, you are overfitting a surface quirk rather than the causal feature.
3. **Syntax-Anchor Coupling Check:** After flipping a macro-decision token (`Plan=X`), inspect the very next token (`X -> ...`) during live verification. If a late attention head copies a wrong delimiter from another prompt line, add a tiny (`frob ~ 0.02–0.05`) syntax-anchor edit (`probe_append_toks="X"`).
4. **1-by-1 Live Verification Checklist (Before Running a Full Episode):**
   Verify sequentially on: `(a)` the failing positive state, `(b)` 1 strictly held-out unseen state of the same behavior (when available), `(c)` the closest minimal contrastive negative, and `(d)` the general English control. Read every verification trace verbatim to catch hidden high-entropy (`H >= 0.35`) drift before it hits a live episode.

---

## 7. High-Velocity 1-Hour Colab L4 Execution Playbook

### A. Fresh Colab L4 Bootstrap (Zero-Compile, Self-Contained)

1. **Base Model & Zero-Compile Installs (Colab Linux, CUDA 12.8):**
   - Base HuggingFace model: `Qwen/Qwen3.5-2B` (public BF16 weights, downloads directly from HuggingFace Hub in ~15–30s on Colab L4; never use 4-bit QLoRA on Qwen3.5 GDN).
   - Cell 1 installs (never source-compile C++ CUDA extensions in Cell 1, or Colab RAM spikes and disconnects):
     ```bash
     pip install -q -U transformers peft accelerate safetensors einops
     pip install -q git+https://github.com/fla-org/flash-linear-attention.git --no-deps
     pip install -q --only-binary=:all: --extra-index-url https://wheels.astral.sh/simple/cu128/ causal-conv1d || true
     ```
2. **Mandatory Qwen3.5 Chat Template, EOS, & Weight-Name Rules:**
   - **Disable default `<think>` mode** when evaluating direct scratchpad/action models:
     ```python
     prompt = tok.apply_chat_template(
         [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
         tokenize=False, add_generation_prompt=True, enable_thinking=False,
     )
     eos_ids = sorted({
         int(x) for x in (tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
         if isinstance(x, int) and x >= 0
     })
     ```
   - **Check parameter-name prefixes:** Raw safetensors shards for Qwen3.5 store `model.language_model.layers...` / `model.language_model.norm.weight`, whereas `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map="cuda")` exposes `model.layers...` and `model.norm.weight` (and PEFT adapters wrap with `base_model.model.`). Canonicalize names cleanly before merging or indexing!
   - **Starting from a PEFT LoRA adapter:** Merge once in FP32 -> BF16 via `W + (lora_alpha / r) * (B @ A)` before caching unmodified base copies of the 14 candidate WSP output projections.
3. **Remove Local-Laptop Throttles Immediately:**
   - Do **NOT** disable Triton (`sys.modules["fla"] = None`, `use_kernels=False`) or insert per-token sleep throttling (`gpu_duty_frac < 1.0`, `turn_sleep_sec > 0`). On a dedicated 24 GB L4, let Triton `fla` + BF16 run at full speed (`<0.15s` microscope forward pass, `~0.4–1.0s` per turn, `~30–60s` per full episode).
4. **Build the English Null-Space Cache (`U_eng`) Directly on L4 (~10 Seconds, <150 MB):**
   - Do not upload giant precomputed caches. Run 64–96 diverse neutral English sentences (science, history, daily life, short explanations) through the base model with `forward_pre_hook` on only the **14 candidate WSP tensors** (`L15/19/23 self_attn.o_proj`, `L18/20/21/22 linear_attn.out_proj`, `L17..23 mlp.down_proj`), excluding token `0` (attention sink):
     ```python
     # Accumulate C = X^T X in float64 on GPU across 64-96 neutral English sentences (skip token 0):
     # x = inp[0][:, 1:, :].reshape(-1, d_in).double(); cov[name] += x.T @ x
     # Eigendecompose once on GPU:
     evals, evecs = torch.linalg.eigh(cov[name])         # ascending
     evals, evecs = evals.flip(0).clamp(min=0), evecs.flip(1)
     cumvar = evals.cumsum(0) / (evals.sum() + 1e-12)
     m = max(1, min(int((cumvar < 0.90).sum()) + 1, int(0.50 * d_in)))
     U_eng[name] = evecs[:, :m].float().cpu().contiguous()  # [d_in, m]
     ```
5. **Compact Reference Implementation (Joint-OLS + Thin-QR + Optimal Layer Allocation + Orthogonal Ban):**
   ```python
   # 1. Exact Qwen3.5 (1 + gamma) unembedding vector for token t at decision position:
   #    w_tok(t) = (1.0 + norm_weight) * lm_head_weight[id(t)] / rms_final
   #    u_pair(y_pos, y_neg) = w_tok(y_pos) - w_tok(y_neg)
   #
   # 2. Gram-Schmidt Orthogonal Negative Action Ban (suppress y_bad with 0.0000 shift on legal_toks):
   #    W_leg = torch.stack([w_tok(t) for t in legal_toks], dim=1)          # [d, K]
   #    Q, _ = torch.linalg.qr(W_leg, mode="reduced")                       # [d, K]
   #    w_neg = -w_tok(y_bad)
   #    v_perp = w_neg - Q @ (Q.T @ w_neg)
   #    v_per_logit = v_perp / torch.dot(v_perp, w_neg)                     # dot(v, w_bad)=-1.0, dot(v, w_leg)=0.0 (pass positive shift_i!)
   #
   # 3. Single-Tensor Dual-Gram FP64 Joint-OLS inside P_eng (for each candidate tensor l):
   #    P(X) = X - (X @ U_eng) @ U_eng.T
   #    Stack rows_A = [sqrt(lam_pos*w_i) * P(k_pos_i), sqrt(lam_neg*w_j/sum_w) * P(k_neg_j),
   #                    sqrt(lam_nd/Q) * P(k_nd_q)]                         # [R, d_in], float64
   #    Stack rows_B = [sqrt(lam_pos*w_i) * (shift_i * v_i), 0, 0]          # [R, d_out], float64
   #    alpha = torch.linalg.solve(A @ A.T + lam_ridge * torch.eye(R, dtype=torch.float64), B)
   #    A_clean = P(A.float()).double()
   #    dW_unit = (alpha.T @ A_clean).float()                               # [d_out, d_in]
   #    # Exact singular values via tiny R x R thin QR when R < min(d_out, d_in) (~50x faster than eigvalsh):
   #    svs = torch.linalg.svdvals(torch.linalg.qr(alpha.T, mode="r").R @
   #                               torch.linalg.qr(A_clean.T, mode="r").R.T)
   #
   # 4. Globally Minimum-Frobenius Allocation across candidate tensors (zero extra solves!):
   #    c_l = max(1e-6, dW_unit[l].norm().item())
   #    f_l = (1 / c_l**2) / sum(1 / c_k**2)  (water-fill clamp at max_layer_frac = 0.25)
   #    dW_final[l] = f_l * dW_unit[l]
   ```
6. **Keep a Single-Load Resident Worker + Out-of-Place Delta Swapping:**
   - Load base weights + `U_eng` **once** into VRAM/RAM. Swap `.pt` edit stacks in `~0.02s` via cached CPU backups of modified tensors.
   - *(Optional speedup for multi-seed cold evals: in-process BF16 vLLM with `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `enable_prefix_caching=False`, `kv_cache_dtype="auto"`, and out-of-place FP32->BF16 `load_weights()` sync. Never use dynamic `enable_lora=True` on Qwen3.5 GDN.)*
7. **Deterministic State-Forking (2x–3x Faster Mid/Late-Game Iteration):**
   - For self-contained Markovian turn environments, replay turns `0..T-1` deterministically on CPU (`<50ms`, verified via exact `state_hash`) to fork right before the failing phase/segment during rapid debugging. Always follow major milestones with clean full-from-Turn-0 episodes.

### B. Exact 1-Hour Speedrun Cadence

| Window | Phase | Exact Actions & Exit Criteria |
| :--- | :--- | :--- |
| **Min 0–8** | **Boot & Baseline** | Start L4 resident worker, verify/build `U_eng` nullspace cache (10–20s), run **1 full baseline episode** + English control, read the entire log verbatim, and rank failures strictly by the 4-layer hierarchy (`tok0 -> legality -> schema -> strategy`). |
| **Min 8–22** | **Layers 1–2: Routing & Legality** | Fix every `tok0` entry-routing bug and illegal-action forfeit first. Capture 1–2 positives + `--skip-gen` minimal contrastive negatives per failure, check cosine separability, solve with the Section 4 Joint-OLS consolidator (`auto_optimal_fracs=True`), verify 1-by-1, re-run full episode. **Target: `>= 98%` legality, zero forfeits.** |
| **Min 22–45** | **Layers 3–4: Schema & Strategy** | Use deterministic state-forking near the loss point for ~20–30s turnaround. Fix any remaining tool/move schema bugs (watch `L19` copy heads and syntax-anchor coupling), then target the top 2–4 strategic bottlenecks (check Logit Lens + Per-Head DLA first to harvest cheap `frob ~ 0.1` rank-1 upstream detectors; use Gram-Schmidt orthogonal negative bans for context-dependent illegal/blunder moves). **Consolidate every decision family into one Joint-OLS block once it reaches `>= 3` constraints.** |
| **Min 45–53** | **Joint Consolidation Pass** | Run a full contradiction-free consolidation pass across all accumulated `(pos, neg)` banks per decision family. Drop any stale/superseded leaves, verify `total_frob <= 4.5`, verify LOOCV OOS shifts and near-zero regression guard bleeds, and run 1-by-1 live checks + English control. |
| **Min 53–60** | **Cold Generalization Gate** | Run clean **full episodes from Turn 0** (no forking) on the primary benchmark seed AND **3–5 untouched unseen seeds/positions** (plus English control). Record exact metrics (milestone reached, legality %, best score/outcome, total `frob`, English `leak=False`) and read losing traces verbatim to document any remaining ceiling. |

---

## 8. Rapid Anti-Trap Checklist

- **High `frob` (`> 1.0`) on a single edit?** Stop. Check for a pos/neg contradiction, check BPE tokenization at the probe boundary, and check whether `o_proj` or `GDN out_proj` separates the trigger better than `mlp.down_proj`.
- **Edit passes in-sample (`+20` logits) but fails on the next unseen turn?** You hit $\rho_{\text{OOS}}$ attenuation or over-regularized `lam_neg >= 900`. Add a 2nd diverse positive instance, lower `lam_neg` to `~400` (`lam_ridge = 2.0`), and verify LOOCV before touching GPU.
- **Fixing Action A broke Action B in the same phase?** Never stack another patch on top. Merge A and B into one contradiction-free Joint-OLS bank at that decision site so the solver mutually orthogonalizes them.
- **Decision token flipped cleanly, yet the final tool/move call is still malformed?** Read the full token trace right after the flipped token: you either hit syntax-anchor coupling (fix with a `frob ~ 0.03` next-token edit) or a `L19/L23` copy head misfiring onto the `SYSTEM` prompt.
- **Model cannot execute a brand-new multi-step algorithm even when you force the decision token?** You hit the true scope boundary of rank-1 0-SGD WSP. Confirm via causal forcing: 0-SGD WSP unlocks routing, legality, schema repair, negative bans, and arbitration over existing circuits, but cannot synthesize missing low-level counting/search primitives from zero.

---

## Appendix A — Remote Colab L4 Control Plane (Drive RPC Protocol)

When controlling a Colab L4 remotely via `WSP_L4_Remote_Control.ipynb` and the `gdrive` CLI, all interaction flows through `/content/drive/MyDrive/<DRIVE_SUBFOLDER>/` (fast local NVMe working directory on Colab is `/content/wsp_work`, HuggingFace cache is `/content/hf_cache`):

### Directory Layout on Google Drive
- `control/rpc/inbox/` — Upload sequentially numbered JSON command files here (`001_setup.json`, `002_start_worker.json`, ...). Always write UTF-8 **without BOM** (`write_file` or Python; never PowerShell `Set-Content -Encoding UTF8`).
- `control/rpc/done/` — Colab immediately writes `{"status": "running"}` before execution (ack-before-run), then atomically replaces it with the final result JSON (`status`, `returncode`, `output_tail` / `content` / `hw`).
- `control/rpc/abort.flag` — Upload any tiny file named `abort.flag` into `control/rpc/` to cleanly `killpg` the active `shell` command without killing the RPC daemon.
- `telemetry/heartbeat.json` — Live GPU util/VRAM/temp/power, active command, managed background services, RAM, and NVMe free space (updated every `10s` busy / `15s` idle).
- `telemetry/rpc_live.log` — Live streaming stdout/stderr of the active `shell` command (flushed every `5s`).
- `telemetry/status.json` & `telemetry/events.jsonl` — Boot status and append-only lifecycle audit log.
- `workspace/` — Persistent Drive staging folder for starting adapters, zips, and saved checkpoints.

### Supported RPC Command Payloads
| `action` | Required Fields | Optional Fields | Purpose |
| :--- | :--- | :--- | :--- |
| `shell` | `cmd` | `timeout_s` (`3600`), `cwd`, `env`, `log_to_drive` | Run any bash/Python command on the L4 in an isolated process group (`os.setsid` + `PR_SET_PDEATHSIG`). |
| `write_file` | `path`, `content` (or `content_b64`) | `append` (`false`) | Create or hot-patch any script/config directly on NVMe (`/content/wsp_work/...`). |
| `read_file` | `path` | `start_line`, `end_line`, `tail_lines`, `max_chars` (`60000`) | Read full microscope logs or episode transcripts verbatim from Colab NVMe. |
| `bg_start` | `name`, `cmd` | `cwd`, `log_path`, `env`, `replace` (`true`), `startup_wait_s` (`2.0`) | Launch a persistent background service (e.g., single-load resident GPU model worker) with zero zombie VRAM leaks. |
| `bg_status` | *(none)* | `name`, `tail_lines` (`80`) | Check alive/PID/returncode + recent log tail + GPU VRAM for one or all background services. |
| `bg_kill` | `name` (or `"*"`) | *(none)* | Cleanly `killpg` a background service (or all managed services) and free VRAM. |
| `sync_from_drive` | `src` (rel to `DRIVE_ROOT` or abs) | `dst` (`"."`), `unpack_zip`, `clean_dst` | Copy adapters/files or extract a `.zip` from Drive onto fast NVMe. |
| `sync_to_drive` | `src` (rel to `/content/wsp_work`), `dst` (rel to `DRIVE_ROOT/workspace`) | *(none)* | Persist final checkpoints/logs back to Drive and `os.sync()`. |
| `gpu_status` / `keepalive` | *(none)* | *(none)* | Instant `nvidia-smi`, compute PIDs, host RAM, disk, and background service snapshot (also resets idle timer). |
| `unassign` | *(none)* | *(none)* | Stop all managed services, flush Drive FUSE, and release the Colab L4 cleanly. |

### `gdrive` CLI Speed & Quota Hygiene
- Always invoke bare `gdrive` directly from the shell (not inside Python subprocesses, which do not inherit OAuth tokens).
- **Stable permanent File IDs:** The notebook overwrites `telemetry/heartbeat.json`, `telemetry/status.json`, `telemetry/rpc_live.log`, and `control/rpc/done/<cmd>.json` in-place on Drive FUSE (never `os.replace()`), so their Google Drive File IDs stay permanently fixed! Cache the 5 folder/file IDs (`inbox`, `done`, `heartbeat.json`, `rpc_live.log`, `status.json`) once on boot so monitoring takes 1 direct `gdrive readonly download <ID>` call instead of repeated `search`/`ls` queries.
- Wrap `gdrive` calls in a PowerShell retry helper (name it `Retry-Drive`, **never** `RD`, which aliases `Remove-Item`!) with `10–18s` sleep on `403 RATE_LIMIT_EXCEEDED`.
- Always run `unassign` when finished (or let the 60-minute idle auto-unassign guard release the L4).



---

## 9. 2026-12-21 Major Upgrade — Disjoint NoPE Attention Circuits, `L19 -> L23` Scalar Carriers & `FastBlackwellExactWSPDecoder` (`v120 -> v159e_cerr_h1`)

Subsequent `Qwen3.5-2B` Balatro work (`bench81 -> bench149`, 48 full Ante-1 cold seeds through `SEED0013`, cross-game Probes `1–3G`, full writeup in `balatro_2b_highscore/docs/WSP_FIELD_GUIDEBOOK.md` v2.1) superseded pure-MLP leaf stacking with three major architectural upgrades that transfer directly to `Qwen3.6-35B-A3B`, Slay the Spire, and novel strategy games:

1. **Tier-0 Domain-General Circuits First ("Expand -> Narrow -> Expand"):**
   - **Pause-Before-Verdict (`G1`, `frob=0.3249`, 4 non-target Trade-Off pairs):** Pushing `orth(W_U["First"] - 0.25*W_U["Option"])` at Token 0 lifted unseen cross-game accuracy (`36` blind items across Trade-Offs, Chess, Slay the Spire, and custom-rule Chess) `+16.7 pp` (`52.8% -> 69.4%`) with zero English or Balatro collateral.
   - **Zero-Sample Final-MLP Confidence-Clamper Balancing (`G2`, `frob=0.1468`, 0 training samples):** Damping asymmetric digit clampers in `L_last.mlp.down_proj` (`N5364, N274, N4004, N4247`) breaks index-0 primacy with zero risk of surface hashing.
   - **Exact `birthyears` Separability Law:** Run an all-layer cross-seed linear probe before fitting any `L_last.mlp` edit; abort if 0 layers separate POS from NEG (e.g., `+Mult` right of `XMult` on 2B).

2. **Disjoint Partial-RoPE (NoPE `[64:256]`) Full-Attention Circuit Programming (`L19 -> L23`):**
   - In Qwen3.5 / Qwen3.6, Full-Attention layers have **192 position-invariant NoPE dims (`[64:256]`)** and a **per-head sigmoid output gate `g = sigmoid(W_g h)` inside `q_proj`**, enabling modular `1`-circuit-per-head content-addressed readouts (`q_proj` + `o_proj`) that do NOT crowd `L_last.mlp`!
   - **6 Hard-Won NoPE Engineering Laws (Verified on `v158a_clean_6head.pt` & `v159e_cerr_h1.pt`):**
     1. **Upstream `L19` Orthogonal Scalar Carriers (`c_cash`, `c_err`) -> Downstream `L23` Sigmoid Gates:** Compute threshold/boolean bits in `L19` (`L19 H7` cash thermometer -> `c_cash`; `L19 H0` `"ERROR: Invalid action"` -> `c_err`, `|c_err @ c_cash| = 2.1e-9`) and gate `L23` heads via `dW_g`. Gating `L23 H1` (`engine rejected discard:` -> `play`) on `c_err` crushed its zero-error combat bleed from `+0.44` to exact **`+0.000`** (`g = 0.002` normal vs `0.999` error), jumping strictly unseen **`SEED0012`** from `2` blinds (`BH=308`) -> **`8` blinds (`BH=14,175`, `6.73x` `v148_clean` baseline, `81/81 = 100%` legal, `8` boosters opened, 2x new unseen BH record!)**.
     2. **Mandatory `drop_target` Background Nulling (`dg=0` Heads):** Null counterfactuals with target span masked (`-1e9`) inside `w_out` (`w=50–60`).
     3. **Universal `V_sys_asst` English Preservation:** `~91%` of base `L23` English attention hits the first 4 `SYSTEM` tokens + chat markers (`im_start`, `im_end`, `assistant`, `think`). Nulling `g_base * V[sys/asst]` keeps held-out English spotless (`' Paris' p=0.911`, `' pass' - ' open' = +8.375`).
     4. **Exact Substring-Collision Whitening & Zero Generic Punctuation Keys:** Whiten against colliding prompt substrings (`Telescope (Celestial Packs`, `LEGAL TOOLS: discard(cards`), and never key on punctuation like `'('` (key on `' Invalid'` inside `"ERROR: Invalid action"` instead).
     5. **Pretrained Head Safety Check:** Always ablate candidate head slots on every phase (`L23 H3` is load-bearing for `blind_select` formatting on 2B; `L23 H6` on `KV1` is free).
     6. **Prefix-Forced Continuation Probing + Strict `clean=True` Eager `STEPPED_OK` Gating:** Verify exact native continuations (`skip_gen=True`, catching `Plan=redeem` vs `Plan=voucher`), enforce zero train/OOS leakage, require real engine `STEPPED_OK`, and reject stray pre-`<tool_call>` tokens (`Toss4=[...]\nopen\n<tool_call>`).

3. **Exact Fast Inference (`FastBlackwellExactWSPDecoder`, `12x–19x` Exact BF16 Speedup):**
   - Pure-PyTorch fused projections + Nilpotent Neumann-series chunk GDN (`M=16`) + `O(1)` CUDA-graphed GDN state rollback (`rb_graphs[1..15]`) + domain-agnostic suffix-hash drafter (`SmartGeneralDrafter`) reaches **`250–374 tok/s` sustained** (`555 tok/s` peak, `100%` bit-exact BF16 greedy parity, `<0.6s` in-place WSP swap) on laptop RTX 5070 8GB.


4. **Broad Cognitive / Temperament Levers (`c161_2b`, 0-SGD Pure-English Steering on `L12..L21`, `add_frob=0.1101`):**
   - Controlled 6-arm × 4-seed (`SEED0010–0013`) test on `v159e_cerr_h1.pt` (`28` blinds, `5,951` mean BH) proved pure-English cognitive directions cause genuine non-random strategic shifts: matched-norm `random_control` stayed 100% action-identical on 3/4 seeds (`157/157` turns) and tied `28 == 28` blinds (`1/4` F), whereas `calm_optimism` surged **`18` vs. `13` blinds (`+38.5%`, `172/172` legal, `11,655` BH)** on non-forfeit seeds (`S10+S12`) and `creative_synergy` executed a legal Ante-1 double-skip on `S12` (`9` blinds, `98/99`).
   - **2B Compressed Scratchpad vs. 35B Native `<think>` Contrast:** Unlike 35B (`focus_precision` `48 -> 55`, `+14.6%`), NO single 2B lever beat `28` in aggregate (`creative 25`, `focus 24`, `calm 22`, `ambition 19`) because every aggregate loss came from bolder strategy stepping onto an under-trained tool rail (`Plan=skip -> blind_select` unknown-tool forfeit; `Arcana Pack` missing `"targets"`). **Lesson:** Close all rare-tool schema rails before layering broad temperament levers onto compressed-scratchpad small models.
