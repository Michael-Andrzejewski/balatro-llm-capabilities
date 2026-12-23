# Weight-Space Programming (WSP) Transfer & Augmentation Plan: `Ambition-exp12` -> `Qwen/Qwen3.5-2B`

**Date:** 2026-12-11  
**Target Recipient:** `Qwen/Qwen3.5-2B` (`1,881,825,088` CausalLM params, `3.505 GiB` BF16, 24 layers: 18 GatedDeltaNet + 6 GQA)  
**Source Specialist:** `Ambition-exp12` (`1,364,754` params, `BalatroEntityActionNet`, `45.0%` Ante-8 win rate on Red Deck White Stake)  
**Constraint:** **Zero gradient descent (0 SGD / 0 SFT / 0 RL steps)**; total parameter budget `<= 2.000B`; runnable locally on an **8 GB VRAM RTX 5070 Laptop GPU** (`use_kernels=False`, `dtype=torch.bfloat16`).  
**Sources:** Grounded in `mechinterp_and_wsp_synthesis.md`, `exp12_rules_and_heuristics.md`, and `target_model_and_env_recon.md`.

---

## 0. Architectural Invariants & Engineering Guardrails (`Qwen3.5-2B`)

Every weight-space program in this specification must obey six non-negotiable invariants derived from our Phase 1 hardware and mechanistic audits:

1. **3:1 Hybrid Anatomy (GatedDeltaNet vs. GQA):**
   - **Full GQA (`self_attn`, 6 layers):** `L03, L07, L11, L15, L19, L23` (`o_proj`: `[2048, 2048]`; `q_proj`: `[4096, 2048]` interleaved `[Q_h, gate_h]`).
   - **GatedDeltaNet (`linear_attn`, 18 layers):** All other layers (`out_proj`: `[2048, 2048]`; `in_proj_qkv`: `[6144, 2048]`; `in_proj_z`: `[2048, 2048]`).
   - **Strictly Frozen Recurrence Gates:** **NEVER** edit `linear_attn.in_proj_a` (`[16, 2048]`), `linear_attn.in_proj_b` (`[16, 2048]`), `linear_attn.conv1d` (`[6144, 1, 4]`), `A_log`, or `dt_bias`. These 16-dim bottlenecks control exponential recurrent decay $\alpha_t$ and delta-rule erasure $\beta_t$.
   - **Primary Edit Targets:** Causal mid-to-late **writers** `model.layers.{l}.mlp.down_proj.weight` (`[2048, 6144]`), `self_attn.o_proj.weight` (`[2048, 2048]`), and `linear_attn.out_proj.weight` (`[2048, 2048]`) in `l in {14..22}` (plus dormant-neuron rows of `mlp.gate_proj` and `mlp.up_proj`, `[6144, 2048]`, in `WSP-D`).
2. **Out-of-Place FP32 Arithmetic -> BF16 Commit:**
   - Keep an immutable CPU FP32 copy of every edited weight tensor (`W_base_fp32`). Compute all projections, SVD/Cholesky solves, and sums $W_{\text{new}} = W_{\text{base}} + \Delta W$ in **FP32**, then `.to(torch.bfloat16)` and copy into the GPU model in `< 0.2 s` (zero cumulative BF16 rounding drift, zero disk reload).
3. **Tied Embeddings Trap (`tie_word_embeddings=True`):**
   - In `Qwen3.5-2B`, `model.embed_tokens.weight` and `lm_head.weight` share the exact same `[248320, 2048]` storage. **Never mutate `lm_head.weight` in-place without untying first** (`model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())`), or else input token embeddings will be corrupted. Prefer writing into `L16..L22 mlp.down_proj` (0 extra params) and only test untied `lm_head` calibration as an explicit ablation.
4. **Zero-Centered `Qwen3_5RMSNorm` Geometry:**
   - `Qwen3_5RMSNorm` computes $\text{norm}(h) = \frac{h}{\sqrt{\frac{1}{d}\|h\|_2^2 + \epsilon}} \odot (1 + \gamma)$ where $\gamma = \texttt{norm.weight.float()}$ and $\epsilon = 10^{-6}$.
   - Always hook **pre-final-norm decoder block outputs** (`model.layers[l]` output `h_l`), never `last_hidden_state` (which already applies `model.norm`). When converting a desired logit shift into a pre-norm residual direction at `L22/L23`, invert $(1 + \gamma_{\text{final}})$ explicitly.
5. **Null-Space Preservation ($P = I - U_m U_m^\top$) Against `L22` Subspace Sharing:**
   - Because `L22.mlp.down_proj` exhibits `cos(hand_avg, shop_avg) = +0.9217` and `erank = 6.0`, unconstrained edits at `L22` overwrite other skills. Every closed-form `down_proj` write MUST project onto the null space of preserved activations $K_0$ and distribute load across `L14..L22` rather than overloading `L22` alone.
6. **Strict Data Split & 8 GB VRAM Budget:**
   - **Calibration / Extraction:** Strictly disjoint Balatro seeds `1..200` (`BQL000001..BQL000200`) + neutral general-domain corpus (`256` short sequences from Wikipedia/C4/coding/math). **NEVER** touch seeds `10000+`.
   - **Held-Out Evaluation:** Strictly unseen `blind_gym` (`10000..10049`), `full_run` (`10000..10019`), and `neutral_ppl` (16 held-out sentences).
   - **VRAM Budget:** `Qwen3.5-2B` BF16 occupies `3.51 GiB` (`~4.2 GiB` free). Stream activations in FP32 to CPU RAM (`N <= 4096` decision tokens $\times 6144 \times 4\text{ B} \approx 100\text{ MiB}$ per layer), and run all ridge/SVD/Cholesky linear algebra on CPU FP32 (or batched on GPU FP32 in `< 1 s`).

---

## Part A: Pure Weight-Space Transfer (0 Gradient Steps, 0 Extra Parameters)

All four Part A programs produce pure weight deltas $\Delta W$ applied to existing `Qwen3.5-2B` matrices (`1.882B` params unchanged, `0` gradient steps).

---

### A.1 Shared Primitive: Null-Space Projector $P_\ell$ Construction (`AlphaEdit` Basis)

For each target layer $\ell \in \{14, 15, \dots, 22\}$, we protect general language capability (and optionally valid `<tool_call>` syntax) by building a null-space projector over the **SwiGLU post-gate key space** $k_\ell(x) = \text{SiLU}(W_{\text{gate},\ell} \tilde{x}) \odot (W_{\text{up},\ell} \tilde{x}) \in \mathbb{R}^{d_{\text{ff}}}$ ($d_{\text{ff}} = 6144$, where $\tilde{x} = \text{RMSNorm}_{\text{post}}(\text{attn\_out})$ is the exact input to `mlp.down_proj`).

1. **Collect Preserved Keys $K_{0,\ell} \in \mathbb{R}^{6144 \times N_0}$:**
   - Run forward passes (no grad, `bs=8`) over `256` diverse neutral-text sequences (general prose, math, JSON/code, instruction-following; ~`16,384` tokens, randomly subsampled to $N_0 = 4096$ token positions) plus `512` valid Balatro `<tool_call>` formatting tokens from seeds `1..50`.
   - Hook `model.layers[l].mlp.down_proj` with `register_forward_pre_hook` to capture exact input $k_\ell \in \mathbb{R}^{6144}$.
2. **Compute Uncentered Covariance & Top-$m$ Preserved Subspace:**
   $$C_{0,\ell} = \frac{1}{N_0} K_{0,\ell} K_{0,\ell}^\top \in \mathbb{R}^{6144 \times 6144}$$
   Run `torch.linalg.eigh(C_0)` in FP32 on CPU (~`3.5 s` per layer for $6144 \times 6144$; cache to disk once in `cache/nullspace_L{l}.pt`). Let $U_{m,\ell} \in \mathbb{R}^{6144 \times m}$ be the eigenvectors capturing fraction $\tau$ of total variance (default $\tau = 0.90$, typically $m \approx 400\text{--}1200$, sweeping $\tau \in \{0.80, 0.90, 0.95\}$).
3. **Null-Space Projector:**
   $$P_\ell = I_{6144} - U_{m,\ell} U_{m,\ell}^\top \in \mathbb{R}^{6144 \times 6144}$$
   Because $P_\ell$ is an orthogonal projector ($P_\ell^\top = P_\ell$, $P_\ell^2 = P_\ell$), any update $\Delta W_\ell = M P_\ell$ satisfies $\|\Delta W_\ell K_{0,\ell}\|_F^2 \le (1 - \tau)\|\Delta W_\ell\|_2^2 \|K_{0,\ell}\|_F^2 \approx 0$.
   *Memory Optimization:* Never materialize $P_\ell$ when applying it to a matrix $X \in \mathbb{R}^{6144 \times N}$; compute $P_\ell X = X - U_{m,\ell}(U_{m,\ell}^\top X)$ in $O(6144 \cdot m \cdot N)$ FLOPs and negligible RAM.

---

### A.2 WSP-A: Failure-Mode & Syntax Abliteration (Projected Orthogonalization)

**Objective:** Unblock `Qwen3.5-2B`'s latent Balatro competence by surgically erasing its top failure reflexes identified in `stock_2b_autopsy.md` (and known `Qwen3.5` failure modes: `<think>` runaway loops, prose chatter outside `<tool_call>`, illegal JSON / malformed arguments, blind-skipping, pack-skipping).

#### Mathematical Formulation
For each failure mode $f \in \{\text{think\_runaway}, \text{prose\_chatter}, \text{illegal\_json}, \text{skip\_blind}, \text{skip\_pack}\}$:

1. **Contrast-Pair Activation Extraction (Calibration Seeds `1..100`):**
   - Collect $N_f \in [64, 256]$ failed generations $D_f^-$ (actual Stock `Qwen3.5-2B` turns exhibiting failure $f$) and $N_f$ clean generations $D_f^+$ (matching phase states with valid, non-failing `<tool_call>` outputs).
   - At the **first diverging token position** $t^*$ (e.g., the token emitting `<think>`, prose token instead of `<tool_call>`, `"skip_blind"` instead of `"select_blind"`, or malformed JSON key), extract pre-norm residual streams $h_\ell(x) \in \mathbb{R}^{2048}$ for $\ell \in \{10..23\}$:
     $$r_{f,\ell} = \frac{1}{|D_f^-|} \sum_{x \in D_f^-} h_\ell(x_{t^*}) - \frac{1}{|D_f^+|} \sum_{x \in D_f^+} h_\ell(x_{t^*})$$
2. **Benign-Subspace Purification (Projected / Biprojected Abliteration):**
   - To avoid collateral reasoning damage, collect mean residual directions $B_\ell \in \mathbb{R}^{2048 \times k_b}$ from neutral general-domain text + valid Balatro decision tokens (top-$k_b = 32$ principal components of neutral residual stream $H_{0,\ell}$ via SVD).
   - Project out the benign subspace:
     $$\tilde{r}_{f,\ell} = r_{f,\ell} - B_\ell (B_\ell^\top r_{f,\ell}), \qquad \hat{r}_{f,\ell} = \frac{\tilde{r}_{f,\ell}}{\|\tilde{r}_{f,\ell}\|_2}$$
   - For multiple simultaneous failure directions $\{ \hat{r}_{1,\ell}, \dots, \hat{r}_{q,\ell} \}$, orthonormalize them via QR into $R_\ell \in \mathbb{R}^{2048 \times q}$ ($R_\ell^\top R_\ell = I_q$).
3. **Causal Layer Localization (Zero-Gradient Verification):**
   - Before editing weights, run a 30-second runtime projection check (`h_l <- h_l - (h_l @ r_hat) * r_hat`) layer-by-layer on 32 calibration failures to find the 3–5 layers $\mathcal{L}_f \subseteq \{14..22\}$ with the largest drop in failure logit (`logit(bad) - logit(good)`). (Consistent with *Sparks of WSP* on `Qwen3.5-0.8B` at `L15, L19` and our `Qwen3.5-2B` patching at `L16, L22`.)
4. **Norm-Preserving Projected Weight Orthogonalization:**
   For each causal layer $\ell \in \mathcal{L}_f$ and each writer matrix $W \in \{\texttt{mlp.down\_proj}, \texttt{o\_proj / out\_proj}\}$ (shape `[2048, d_in]`):
   $$W' = W - \gamma_f \, R_\ell (R_\ell^\top W), \qquad \gamma_f \in [0.5, 1.0]$$
   Optional **column-norm preservation** (prevents RMSNorm variance shift when $\gamma_f = 1.0$):
   $$W'_{\text{np}}[:, j] = W'[:, j] \cdot \frac{\|W[:, j]\|_2}{\|W'[:, j]\|_2 + 10^{-8}}$$
   *Note:* For GatedDeltaNet layers (`out_proj`), this edits **only the post-recurrence write-out** into the residual bus, leaving the recurrent state $S_t$ dynamics completely stable.

#### PyTorch Implementation Sketch
```python
@torch.no_grad()
def apply_projected_abliteration(
    W_base_fp32: torch.Tensor,   # [2048, d_in]
    R_perp: torch.Tensor,        # [2048, q], orthonormal columns
    gamma: float = 0.85,
    preserve_col_norms: bool = True,
) -> torch.Tensor:
    dW = -gamma * (R_perp @ (R_perp.T @ W_base_fp32))
    W_new = W_base_fp32 + dW
    if preserve_col_norms:
        orig_norm = W_base_fp32.norm(dim=0, keepdim=True)
        new_norm = W_new.norm(dim=0, keepdim=True).clamp_min(1e-8)
        W_new = W_new * (orig_norm / new_norm)
    return W_new.to(torch.bfloat16)
```

---

### A.3 WSP-B: Closed-Form Context Distillation (`Steer2Edit` + `AlphaEdit` Folding)

**Objective:** Permanently fold `Ambition-exp12`'s explicit strategic playbook into `Qwen3.5-2B`'s weights so that the **bare-prompted** model (standard `SYSTEM_PROMPT`, zero extra prompt tokens) behaves as if it were conditioned on `exp12`'s full strategy guide.

#### Step 1: Compact `exp12` Teacher Conditioning Prompt (Calibration Only)
On calibration seeds `1..200`, run each Balatro state $s_i$ through Stock `Qwen3.5-2B` **twice**:
- **Bare prompt ($x_i^{\text{bare}}$):** Standard `SYSTEM_PROMPT + render_state(s_i)`.
- **Playbook-conditioned prompt ($x_i^{\text{cond}}$):** `SYSTEM_PROMPT + EXP12_PLAYBOOK + render_state(s_i)`, where `EXP12_PLAYBOOK` encodes the verified `exp12_rules_and_heuristics.md` policy (~180 tokens):
  1. Never skip blinds (`select_blind` always) and never skip packs (`pick_pack` always).
  2. In `selecting_hand`: if `[CLEARS]` appears in `TOP PLAYS` or `Ante >= 4` with any non-High-Card hand, `play_hand` the top play (favoring Pair/Two Pair once scaled); in `Ante <= 3`, `discard` 3–5 non-scoring junk cards if `best_play < 0.47 * remaining_chips`.
  3. In `shop`: buy/use `Mercury` (Pair), `Uranus` (Two Pair), and econ Tarots (`Hermit`, `Temperance`, `Wheel`, `Fool`, `Emperor`). Buy/upgrade into Tier-1 Jokers (`Card Sharp`, `Cavendish`, `The Duo`, `Supernova`, `Green Joker`, `Stuntman`, `Abstract`, `Raised Fist`, `Blue Joker`, `Spare Trousers`, `Gros Michel`, `Jolly`, `Ramen`, `Banner`, `Blueprint`); avoid `Ceremonial Dagger`, `Madness`, `Shortcut`, `To Do List`, `Droll`. Open Celestial/Buffoon/Arcana boosters when `Money >= $22` (or `$8` in Ante 1–2). Skip Vouchers. Only `reroll` if `Money - reroll_cost >= $25`; otherwise `next_round`.
  4. Order `+Chips`/`+Mult` Jokers left of `[xM]` Jokers (`swap_joker` when `ORDER HINT` appears).

*(Optional strong variant **WSP-B+**)*: Instead of generic playbook text alone, prepend a phase-specific oracle hint derived from `exp12`'s exact action on calibration seed $s_i$ (e.g., `STRATEGY HINT: Recommended action is play_hand [6, 7]`), and verify that `x_i^cond` actually produces the `exp12`-aligned action on that calibration state; filter to states where `cond` improves over `bare`.

#### Step 2: Paired Key & Residual-Shift Collection (`N = 800..2000` Decision States)
Sample $N \approx 1200$ balanced calibration states from seeds `1..200` (`25% blind_select`, `35% selecting_hand`, `25% shop`, `15% pack_opening`).
At the **final prompt token** (the assistant generation boundary right before `<tool_call>`) and optionally the **tool-name token** (after `{"name": "`), record for each target layer $\ell \in \{14, 16, 18, 20, 22\}$:
- Bare SwiGLU post-gate key: $k_{i,\ell} \in \mathbb{R}^{6144}$ (input to `layers[l].mlp.down_proj` on $x_i^{\text{bare}}$)
- Target residual shift: $\delta v_{i,\ell} = h_{\ell}^{\text{cond}}(x_i) - h_{\ell}^{\text{bare}}(x_i) \in \mathbb{R}^{2048}$

Stack into $K_\ell \in \mathbb{R}^{6144 \times N}$ and $R_\ell = \alpha_\ell \Delta V_\ell \in \mathbb{R}^{2048 \times N}$ (where $\alpha_\ell \in [0.2, 1.0]$ distributes the total shift across layers so sequential layers do not double-count the same shift).

#### Step 3: Exact Closed-Form Null-Space Ridge Regression (`AlphaEdit` / `Steer2Edit`)
We seek $\Delta W_\ell \in \mathbb{R}^{2048 \times 6144}$ minimizing:
$$\min_{\Delta W_\ell} \left\| \Delta W_\ell K_\ell - R_\ell \right\|_F^2 + \lambda \|\Delta W_\ell\|_F^2 \quad \text{subject to} \quad \Delta W_\ell U_{m,\ell} = 0$$
Parameterizing $\Delta W_\ell = M_\ell P_\ell$ (automatically satisfying $\Delta W_\ell U_{m,\ell} = 0$ since $P_\ell U_{m,\ell} = 0$), let $\tilde{K}_\ell = P_\ell K_\ell \in \mathbb{R}^{6144 \times N}$. The exact closed-form normal equation is:
$$\Delta W_\ell = R_\ell \tilde{K}_\ell^\top \left( \tilde{K}_\ell \tilde{K}_\ell^\top + \lambda I_{6144} \right)^{-1} P_\ell$$
**Fast Exact Dual / Woodbury Form (Crucial for Speed & Precision when $N < 6144$):**
By the matrix push-through identity $\tilde{K}_\ell^\top (\tilde{K}_\ell \tilde{K}_\ell^\top + \lambda I_{6144})^{-1} = (\tilde{K}_\ell^\top \tilde{K}_\ell + \lambda I_N)^{-1} \tilde{K}_\ell^\top$, and since $\tilde{K}_\ell^\top P_\ell = K_\ell^\top P_\ell^2 = \tilde{K}_\ell^\top$:
$$\Delta W_\ell = R_\ell \left( \tilde{K}_\ell^\top \tilde{K}_\ell + \lambda I_N \right)^{-1} \tilde{K}_\ell^\top$$
- **Complexity:** Solves an $N \times N$ SPD Cholesky system ($1200 \times 1200$: **`0.04 s`** in FP32!) instead of inverting a $6144 \times 6144$ matrix (`4.5 s`), and guarantees exact null-space orthogonality $\Delta W_\ell U_{m,\ell} = 0$ to machine precision (`1e-6`).
- **Sequential Multi-Layer Folding:** Fold **bottom-up** (`L14 -> L16 -> L18 -> L20 -> L22`). After committing $\Delta W_{14}$, re-extract bare activations $K_{16}, H_{16}^{\text{bare}}$ from the already-edited model so `L16` only folds the *remaining* unexplained residual shift $\Delta V_{16}^{\text{rem}}$! This eliminates multi-layer overshoot.
- **Scale & Regularization Sweep:** $\lambda \in \{10^1, 10^2, 10^3, 10^4\}$ (normalized to $\text{tr}(\tilde{K}^\top \tilde{K}) / N$), $\alpha_\ell \in \{0.3, 0.5, 0.8, 1.0\}$.

```python
@torch.no_grad()
def alphaedit_closed_form_write(
    K: torch.Tensor,          # [d_ff, N] FP32
    R: torch.Tensor,          # [d_model, N] FP32 (desired delta residual)
    U_m: torch.Tensor,        # [d_ff, m] FP32 (preserved subspace basis)
    lam_ratio: float = 1e-1,  # relative ridge regularization
) -> torch.Tensor:
    # Project keys into null space of preserved activations: K_tilde = P @ K
    K_tilde = K - U_m @ (U_m.T @ K)                 # [d_ff, N]
    G = K_tilde.T @ K_tilde                         # [N, N] SPD Gram matrix
    lam = lam_ratio * (G.trace() / G.shape[0]).clamp_min(1e-6)
    G.diagonal().add_(lam)
    L = torch.linalg.cholesky(G)
    # Solve (G + lam I)^{-1} K_tilde^T  ->  [N, d_ff]
    X = torch.cholesky_solve(K_tilde.T, L)          # [N, d_ff]
    dW = R @ X                                      # [d_model, d_ff]
    return dW
```

---

### A.4 WSP-C: Direct `Ambition-exp12` Oracle Associative Memory Compilation

**Objective:** Bypass text-prompting bottlenecks entirely by using `Ambition-exp12` directly as a zero-gradient oracle on disjoint calibration seeds `1..200`, converting `exp12`'s exact optimal action into residual-stream logit-push targets, and compiling them into `L16..L22 mlp.down_proj` via `AlphaEdit`.

#### Step 1: `exp12` Action-to-Token Mapping (Seeds `1..200`)
Run `Ambition-exp12` (CPU, `< 5 s` for 200 seeds!) in `jackdaw` to generate `(state_text_i, exp12_action_json_i)` pairs, filtering to states where Stock `Qwen3.5-2B` disagrees with `exp12` (`a_stock != a_exp12`).
Tokenize both `a_exp12` and `a_stock` as exact `<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>` strings. Identify the **exact branching token positions** $p \in \mathcal{P}_i$:
1. **Tool-name branching token** (immediately after `<tool_call>\n{"name": "`): e.g., `select` vs `skip`, `play` vs `discard`, `buy` vs `reroll` vs `next`, `pick` vs `skip`.
2. **Slot / card-index branching token** (immediately after `"index": ` or `"cards": [`): e.g., shop slot `0..9`, pack slot `0..4`, or first hand card index `0..7`.

For each branching prefix $s_{i,p}$ (teacher-forced up to token $p-1$):
- Let $t^+ = t_{\text{exp12}}$ be the target next token ID and $t^- = t_{\text{stock}}$ be Stock's argmax token ID (when $t^- \neq t^+$).
- Compute current logit margin $m_i = z(t^+) - z(t^-) < 0$ and required margin boost $\Delta m_i = \min(m_{\text{target}} - m_i,\; \Delta m_{\max})$ with $m_{\text{target}} = 4.0$, $\Delta m_{\max} = 8.0$.

#### Step 2: Exact Pre-Norm Residual Target Vector $v^*$
Let $W_U = \texttt{lm\_head.weight.float()} \in \mathbb{R}^{V \times 2048}$ and $\gamma_{\text{final}} = \texttt{model.norm.weight.float()} \in \mathbb{R}^{2048}$.
At the final layer, logits are $z = W_U \left( \frac{h_{\text{final}}}{\text{rms}(h_{\text{final}})} \odot (1 + \gamma_{\text{final}}) \right)$.
Therefore, to increase $z(t^+) - z(t^-)$ by $\Delta m_i$ with **minimum L2 perturbation** to the pre-norm residual stream $h_{\text{final}}$, the optimal direction is the RMSNorm-adjusted unembedding difference:
$$u_i = (1 + \gamma_{\text{final}}) \odot \left( W_U[t_i^+] - W_U[t_i^-] \right) \in \mathbb{R}^{2048}$$
$$v_i^* = \alpha \cdot \frac{\Delta m_i \cdot \text{rms}(h_{\text{final}, i})}{\|u_i\|_2^2 + \epsilon} \, u_i$$
*(Clip $\|v_i^*\|_2 \le 0.15 \|h_{\ell, i}\|_2$ to prevent downstream layernorm saturation.)*

#### Step 3: Multi-Layer `AlphaEdit` Compilation + Optional Untied `lm_head` Calibration
- **Primary (0 extra params):** Distribute $v_i^*$ across `L18, L20, L22 mlp.down_proj` (weights `0.25, 0.35, 0.40`), solving the exact dual `alphaedit_closed_form_write(K_l, V_star_l, U_m_l, lam_ratio)` at each layer bottom-up.
  - Because `K_l` encodes the full Balatro state representation at that branching token (phase, money, `[CLEARS]`, Joker names, shop items), the compiled `down_proj` delta acts as a **contextual associative policy table** that fires only on matching Balatro states while remaining strictly orthogonal to neutral-text keys $K_{0,\ell}$.
- **Optional Selective `lm_head` Calibration (Ablation Only):** If untying `lm_head` (adds `0` architectural layers, only detaches `lm_head` from `embed_tokens`; note this technically adds `508M` untied params pushing total `> 2B`, so **DO NOT** untie `lm_head` for the `<= 2B` submission! Instead, keep `lm_head` frozen/tied and perform all policy-bias writes inside `L22.mlp.down_proj`!).
  > **Budget Catch:** Because `Qwen3.5-2B` has `tie_word_embeddings=True` (`508.6M` params), untying `lm_head` would jump the parameter count from `1.882B` to `2.390B` (`> 2B`!). Therefore, **WSP-C MUST keep `lm_head` tied and untouched**, and perform 100% of its associative writes in `L16..L22 mlp.down_proj`!

---

### A.5 WSP-D: Analytical Dormant-SwiGLU Symbolic Rule Compilation

**Objective:** Analytically compile `exp12`'s 100%-fidelity deterministic rules directly into **dormant / dead SwiGLU neurons** in `L16..L22` MLPs (`gate_proj`, `up_proj`, `down_proj`), creating crisp `IF-THEN` symbolic circuits with near-zero interference on general language.

#### Step 1: Dormant Neuron Discovery (`L16..L22`, `6144` neurons/layer)
Run `N_0 = 4096` neutral-text tokens + `1024` Balatro tokens through Stock `Qwen3.5-2B`. For each layer $\ell \in \{16, 18, 20, 22\}$ and each neuron $j \in \{0..6143\}$, compute its **functional contribution score**:
$$s_{\ell, j} = \text{percentile}_{99.5}\!\left( \left|\text{SiLU}(w_{\text{gate}, j}^\top \tilde{x}) \cdot (w_{\text{up}, j}^\top \tilde{x})\right| \right) \cdot \|W_{\text{down}}[:, j]\|_2$$
Select the bottom $M = 64$ neurons per layer (those with lowest $s_{\ell, j}$). Verify empirically that zeroing all $M$ selected neurons produces $\Delta \text{PPL} < 0.001$ and $\text{KL} < 10^{-5}$ on `neutral_ppl`. These $M$ slots are our **programmable symbolic registers**.

#### Step 2: Analytical SwiGLU `IF-THEN` Circuit Compilation
Each symbolic rule $r$ is assigned a dedicated cluster of $k_r \in [2, 8]$ dormant neurons in `L20` or `L22`. Given positive trigger states $X_r^+ \in \mathbb{R}^{2048 \times n_+}$ (pre-MLP RMSNormed inputs $\tilde{x}$ where rule $r$ applies) and negative/off-trigger states $X_r^- \in \mathbb{R}^{2048 \times n_-}$ (other Balatro states + neutral text):

1. **Trigger Detector Row $w_{\text{gate}, j}$ (Null-Space Purified Fisher / Ridge Discriminator):**
   Construct a linear separator $d_r \in \mathbb{R}^{2048}$ that is positive on $X_r^+$ and negative on $X_r^-$ (so $\text{SiLU}(w_{\text{gate}, j}^\top \tilde{x}) \approx 0$ off-trigger because $\text{SiLU}(z) \to 0$ for $z \le -4$!):
   $$d_r = \left( \Sigma_r + \lambda_d I_{2048} \right)^{-1} \left( \mu_r^+ - \mu_r^- \right)$$
   where $\mu_r^+, \mu_r^-$ are class means and $\Sigma_r = \text{Cov}(X_r^+) + \text{Cov}(X_r^-) + \beta \text{Cov}(X_{\text{neutral}})$.
   Since `Qwen3.5` MLPs have **no bias term**, implement an analytical threshold $b_r$ using the **constant-norm direction** $\bar{c} = \text{mean}(\tilde{x}_{\text{all}}) / \|\text{mean}(\tilde{x}_{\text{all}})\|_2$ (on RMSNormed inputs, $\tilde{x}^\top \bar{c} \approx \text{const} > 0$ across tokens; verify $\text{CV} < 0.15$ on calibration set, or use the exact mean-shift projection):
   $$w_{\text{gate}, j} = \kappa_r \left( \hat{d}_r - \tau_r \frac{\bar{c}}{\bar{c}^\top \mu_r^+} \right)$$
   Choose $(\kappa_r, \tau_r)$ analytically so that $\mathbb{E}_{X_r^-}[w_{\text{gate}, j}^\top \tilde{x}] \le -3.5$ ($\text{SiLU}(-3.5) = -0.10 \approx 0$, or even sharper: use a **pair of opposing neurons** $j_+, j_-$ to cancel any residual negative tail!) and $\mathbb{E}_{X_r^+}[w_{\text{gate}, j}^\top \tilde{x}] \in [+2.5, +4.0]$.
2. **Value / Confidence Row $w_{\text{up}, j}$:**
   Set $w_{\text{up}, j} = \hat{d}_r$ (or $\bar{c}$ for a constant-magnitude rule trigger), so the product $\text{SiLU}(w_{\text{gate}, j}^\top \tilde{x}) \cdot (w_{\text{up}, j}^\top \tilde{x})$ is strictly positive and proportional to trigger confidence on $X_r^+$ and $\approx 0$ everywhere else.
3. **Output Payload Column $w_{\text{down}, j}$:**
   Set column $j$ of $W_{\text{down}}$ to the RMSNorm-adjusted logit-push vector for rule $r$:
   $$w_{\text{down}, j} = \eta_r \cdot \frac{(1 + \gamma_{\text{final}}) \odot \left( W_U[t_{\text{good}}] - W_U[t_{\text{bad}}] \right)}{\| (1 + \gamma_{\text{final}}) \odot (W_U[t_{\text{good}}] - W_U[t_{\text{bad}}]) \|_2}$$
   where $\eta_r$ is calibrated analytically so the resulting logit delta on $X_r^+$ equals $+4.0$ to $+6.0$ logits.

#### Step 3: Concrete Rule Compilation Table (6 High-Fidelity `exp12` Rules)

| Rule ID | `exp12` Fidelity | Trigger Condition ($X_r^+$) | Off-Trigger ($X_r^-$) | Target Payload ($t_{\text{good}} - t_{\text{bad}}$) | Layer / Neurons |
|---|---:|---|---|---|---|
| **R1: Never-Skip Blinds** | `100.0%` | `PHASE: blind_select` at tool-name token | Other phases + neutral text | `select` $-$ `skip` | `L22` (4 neurons) |
| **R2: Never-Skip Packs** | `100.0%` | `PHASE: pack_opening` at tool-name token | Other phases + neutral text | `pick` $-$ `skip` | `L22` (4 neurons) |
| **R3: `[CLEARS]` -> PlayHand** | `77.8%` (`95%` score) | `PHASE: selecting_hand` AND `[CLEARS]` in `TOP PLAYS` | Non-clearing hands + neutral | `play` $-$ `discard` | `L20, L22` (6 neurons) |
| **R4: Mercury / Uranus Priority** | `100.0%` | `Mercury` or `Uranus` in Shop/Pack | Non-Mercury/Uranus shops/packs | `buy` / `pick` $-$ `next` / `skip` (plus slot-token bias via WSP-C) | `L20` (6 neurons) |
| **R5: `$25` Interest Floor** | `76.4%` (`73.7%` rule) | `PHASE: shop` AND `Money: $<25` (no Tier-1 buy) | `Money: $>=$30` shops + neutral | `next` $-$ `reroll` | `L20, L22` (6 neurons) |
| **R6: Top-15 Joker Tier vs Avoid** | High `ΔV` (`+2..+3.6`) | Shop contains Top-15 Joker (`Card Sharp`, `Cavendish`, `The Duo`, `Supernova`, `Green Joker`, `Stuntman`, `Abstract`, `Raised Fist`, `Spare Trousers`, `Gros Michel`, `Jolly`, `Ramen`, `Blue Joker`, `Banner`, `Blueprint`) | Shop contains Avoid Jokers (`Ceremonial Dagger`, `Madness`, `Shortcut`, `To Do List`, `Droll`) or vouchers | `buy` $-$ `next` / `redeem` (reversed for Avoid/Voucher neuron cluster) | `L18, L20` (16 neurons) |

*Total dormant neurons modified:* **42 neurons** out of `147,456` total MLP neurons (`0.028%` of MLP neurons; `0` extra parameters).

---

### A.6 Mandatory Falsification Controls & Execution Ladder

To avoid the false-positive traps documented in Phase 1 (e.g., `Spectral Surgery` improving calibration loss while regressing `full_run`, or `long-horizon-care` steering losing to equal-norm random vectors), every experiment MUST pass four gates:

1. **Equal-Norm Random Controls (Mandatory for Every Method):**
   - For **WSP-A**: Replace $R_\ell$ with a Haar-random orthonormal basis $R_{\text{rand},\ell}$ of identical rank $q$ and identical $\gamma_f$.
   - For **WSP-B / WSP-C**: Replace $\Delta W_\ell$ with a random matrix $\Delta W_{\text{rand},\ell}$ projected into the exact same null space $P_\ell$ and scaled to identical Frobenius norm $\|\Delta W_{\text{rand},\ell}\|_F = \|\Delta W_\ell\|_F$ and identical singular-value spectrum.
   - For **WSP-D**: Program the exact same 42 dormant neurons with random unit vectors scaled to identical row/column norms.
   - **Pass Criterion:** The structured WSP edit must beat BOTH Stock `Qwen3.5-2B` AND its matched equal-norm random control on held-out closed-loop rollouts (`blind_gym` 50 seeds and `full_run` 20 seeds).
2. **Collateral Damage / General-Capability Bounds (`neutral_ppl`):**
   - **Hard Kill Gate:** Perplexity increase $\Delta \text{PPL} / \text{PPL}_{\text{stock}} \le +5.0\%$ AND mean token-level $\text{KL}(p_{\text{edit}} \| p_{\text{stock}}) \le 0.05$ nats on `neutral_ppl`.
   - **Residual Stability:** Mean relative residual shift $\|\Delta h_\ell\|_2 / \|h_\ell\|_2 \le 0.15$ on neutral text.
3. **End-to-End Closed-Loop Validation (No Teacher-Forced-Only Claims):**
   - Fast inner-loop screening uses `--fast` (`20 blind_gym + 10 full_run` on seeds `10000..10019`), and every promoted checkpoint is evaluated on `--full` (`50 blind_gym` seeds `10000..10049` + `20 full_run` seeds `10000..10019` + `neutral_ppl`).
4. **Composition & Ablation Ladder:**
   - **Stage 0:** Stock `Qwen3.5-2B` baseline (from `wsp-harness`).
   - **Stage 1 (`WSP-A`):** Abliterate top syntax/loop/skip failure modes. (Expected primary win: `legal_action_rate` and `blind_gym` jump.)
   - **Stage 2 (`WSP-D` standalone & `WSP-A+D`):** Compile 42 dormant-neuron symbolic rules. (Expected win: `0%` blind/pack skips, `[CLEARS]` adherence, `$25` floor.)
   - **Stage 3 (`WSP-B` standalone & `WSP-A+B`):** Closed-form context distillation of `EXP12_PLAYBOOK` into `L14..L22`.
   - **Stage 4 (`WSP-C` standalone & `WSP-A+C`):** Direct `exp12` oracle associative memory compilation into `L16..L22`.
   - **Stage 5 (`WSP-Full`: `WSP-A + WSP-D + WSP-B/C`):** Combined pure weight-space program (0 SGD, 0 extra params), compared directly against Stock, matched random controls, and `overnight_v6_step40` RL baseline (`2.40` mean blinds).

---

## Part B: How `Ambition-exp12` Can *Augment* `Qwen/Qwen3.5-2B` (`<= 2B` Total Parameters)

### Why Augmentation Matters (The Empirical Ceiling of Pure Scalar Rules)
Our Phase 1 reverse-engineering (`exp12_rules_and_heuristics.md`, §5) proved a sharp structural boundary:
- Pure symbolic rules match `exp12` at **`100.0%`** on blind/pack skipping and Mercury/Uranus selection, and **`95.14%`** on exact hand scoring.
- However, scalar Shop rules cap at **`54.1%`** accuracy (`~46%` unexplained gap) because `exp12`'s 3-layer Entity-Transformer cross-attends across all 5 owned Jokers, 10 shop slots, and 2 consumables simultaneously to evaluate **lineup synergy and `SwapBuyJoker` replacements**.

Because `Qwen3.5-2B` (`1,881,825,088` params) + `Ambition-exp12` (`1,364,754` params) = **`1,883,189,842` params (`1.883B`)**, we have **`116.8M` parameters of headroom** under the `<= 2B` cap! We can attach `Ambition-exp12` as a **frozen, zero-SGD weight-space coprocessor** with `< 2M` closed-form bridge parameters (`1.885B` total, `< 10 MiB` extra VRAM, `< 1.5 ms` per turn on CPU/GPU).

---

### B.1 Closed-Form Procrustes / Ridge Representation Bridge (`exp12 -> Qwen3.5-2B`)

**Goal:** Inject `exp12`'s 5-slot Joker-synergy, shop-lineup, and economy representation directly into `Qwen3.5-2B`'s causal bottleneck layers (`L16` and `L22`) using **closed-form linear algebra only (zero SGD)**.

#### Step 1: Extract `exp12`'s Complete Latent State Vector $z_{\text{exp12}}(s)$
From `BalatroEntityActionNet` (`balatro-bot/src/model.py`, post-`post_norm`, `d_model = 192`):
- `g_ctx` (`[192]`): global economy/ante/boss context token
- `joker_mean` (`[192]`): mean-pooled owned Joker entity tokens (the #1 driver of `value_head`, norm `13.32`)
- `shop_mean` (`[192]`): mean-pooled shop item entity tokens (encodes exact shelf synergy)
- `hand_mean` (`[192]`): mean-pooled hand card entity tokens
- **Concatenated `exp12` state embedding:**
  $$z_{\text{exp12}}(s) = \left[\, g_{\text{ctx}};\; \text{joker\_mean};\; \text{shop\_mean};\; \text{hand\_mean} \,\right] \in \mathbb{R}^{768}$$
  *(Exact same `768`-dim vector that feeds `exp12.value_head`! Optionally append `[V(s), top1_logit_margin, p_play, p_discard, p_buy, p_reroll, p_next]` -> `775`-dim.)*

#### Step 2: Paired Calibration Dataset (Disjoint Seeds `1..200`, `N = 2000` States)
For each calibration state $s_i$:
1. Extract $z_i = z_{\text{exp12}}(s_i) \in \mathbb{R}^{768}$ (standardized to zero mean, unit variance per feature: $\tilde{z}_i$).
2. Extract the **target residual shift** $\Delta h_{\ell, i} \in \mathbb{R}^{2048}$ in `Qwen3.5-2B` at $\ell \in \{16, 22\}$ — defined as either:
   - **Oracle-Conditioned Shift:** $h_\ell(x_i^{\text{exp12-oracle-hint}}) - h_\ell(x_i^{\text{bare}})$ (the exact residual direction that makes `Qwen3.5-2B` emit `exp12`'s chosen action, including `SwapBuyJoker` and subtle Pair-vs-Flush plays), OR
   - **Logit-Push Target:** $v_i^*$ from WSP-C (§A.4).

#### Step 3: Two Closed-Form Bridge Solvers (Zero Gradient Steps)

1. **Option 1 — Closed-Form Ridge Bridge (`1.57M` params per layer, optimal MSE):**
   $$W_{\text{bridge},\ell} = \Delta H_\ell \tilde{Z}^\top \left( \tilde{Z} \tilde{Z}^\top + \lambda I_{768} \right)^{-1} \in \mathbb{R}^{2048 \times 768}$$
   *(Solved in `< 0.05 s` via $768 \times 768$ Cholesky!)*
   To ensure zero drift on non-Balatro inputs, inject at layer $\ell$ only when `exp12` is active (Balatro state present), with **norm-clamped gating**:
   $$\delta h_\ell(s) = W_{\text{bridge},\ell} \tilde{z}_{\text{exp12}}(s), \qquad h'_\ell = h_\ell + \min\!\left(1,\; \frac{\rho_{\max} \|h_\ell\|_2}{\|\delta h_\ell\|_2 + 10^{-8}}\right) \beta_\ell \, \delta h_\ell(s)$$
   with $\rho_{\max} = 0.15$ and $\beta_\ell \in [0.3, 1.0]$.

2. **Option 2 — SVD-Aligned Orthogonal Procrustes Bridge (`ProcrustesGPT`-style, `0.36M` params for rank `r = 128`):**
   Prevents overfitting on small $N$ by restricting the bridge to an orthogonal rotation between top-$r$ principal subspaces ($r = 128$):
   - Compute thin SVDs $\tilde{Z} = U_z \Sigma_z V_z^\top$ ($U_{z,r} \in \mathbb{R}^{768 \times r}$) and $\Delta H_\ell = U_h \Sigma_h V_h^\top$ ($U_{h,r} \in \mathbb{R}^{2048 \times r}$).
   - Project into $r$-dim coordinates: $A = U_{z,r}^\top \tilde{Z} \in \mathbb{R}^{r \times N}$, $B = U_{h,r}^\top \Delta H_\ell \in \mathbb{R}^{r \times N}$.
   - Solve orthogonal Procrustes $\min_{Q^\top Q = I_r} \| Q A - B \|_F$ via SVD of $B A^\top = U_p \Sigma_p V_p^\top \implies Q = U_p V_p^\top$.
   - Compute optimal isotropic scale $s^* = \text{tr}(Q A B^\top) / \|A\|_F^2$, yielding the low-rank factorized bridge:
     $$W_{\text{proc},\ell} = s^* \, U_{h,r} Q U_{z,r}^\top \in \mathbb{R}^{2048 \times 768}$$
   - **Total Bridge Params (both `L16` & `L22`, `r=128`):** $2 \times (768 \cdot 128 + 128 \cdot 2048) = \mathbf{720,896}$ params (`0.72M`).
   - **Combined Model Size:** `1,881.83M (Qwen3.5-2B)` + `1.36M (exp12)` + `0.72M (Procrustes Bridge)` = **`1,883.91M` (`1.884B <= 2.0B`)**.

#### Falsification Control for Part B.1
Swap $\tilde{z}_{\text{exp12}}(s_i)$ with a **shuffled-state embedding** $\tilde{z}_{\text{exp12}}(s_{\pi(i)})$ (matched distribution and norm, wrong Balatro state) and with a **random orthogonal $Q_{\text{rand}}$**. If the aligned bridge beats both shuffled-state and random-$Q$ controls on `shop_gym` and `full_run`, that causally proves `Qwen3.5-2B` is genuinely reading `exp12`'s live 5-slot Joker-synergy representation!

---

### B.2 Weight-Space Value/Action Prior Injection & Dual-Process Complementarity

Beyond injecting `exp12`'s latent state into `L16/L22`, `exp12` outputs exact legal-action log-probabilities $\log \pi_{\text{exp12}}(a \mid s)$ and calibrated win-value $V_{\text{exp12}}(s)$. We can couple these with `Qwen3.5-2B` in weight/logit space with zero SGD:

#### Mechanism: Entropy-Gated Prior Fusion (System 1 + System 2 Arbitration)
At the branching token $t$ (tool name or action index), let $z_{\text{LLM}}(t)$ be `Qwen3.5-2B`'s next-token logits and $\ell_{\text{exp12}}(t)$ be the sparse token-level prior mapped from `exp12`'s legal action distribution (zero outside legal Balatro action tokens). Define the **System 2 override gate** $g(s) \in [0, 1]$:
$$z_{\text{fused}}(t) = z_{\text{LLM}}(t) + \tau_{\text{prior}} \cdot g(s) \cdot \ell_{\text{exp12}}(t)$$
where $g(s)$ automatically modulates trust between `exp12` (System 1) and `Qwen3.5-2B` (System 2):
- **$g(s) \approx 1.0$ (Standard Red Deck Ante 1–8 tactical play):** `Qwen3.5-2B` receives `exp12`'s sharp tactical prior on Pair/Two-Pair scoring, `$25` reroll timing, and 5-slot `SwapBuyJoker` synergies.
- **$g(s) \to 0.0$ (Out-of-distribution / LLM Override Regimes):** Automatically down-weights `exp12` when:
  1. The user gives a **custom natural-language instruction** (e.g., *"force a Flush build"*, *"explain your reasoning"*, *"buy every Voucher"*);
  2. **Out-of-distribution game state** detected (e.g., `Ante >= 9` Endless mode, modded/unseen Jokers whose `center_key_id` is absent from `exp12`'s vocabulary, or high `exp12` policy entropy $H(\pi_{\text{exp12}}) > H_{\text{thresh}}$);
  3. **Known `exp12` blind-spot trigger** (e.g., S-tier Voucher like `Grabber`, `Overstock`, `Antimatter`, `Director's Cut` available with `Money >= $35`, where `exp12`'s hardwired `-0.186` voucher bias causes its `0.42%` Voucher blind spot).

#### Dual-Process Complementarity Matrix

| Capability Dimension | What `Ambition-exp12` (`1.36M`, System 1) Gives `Qwen3.5-2B` | What `Qwen3.5-2B` (`1.882B`, System 2) Gives `Ambition-exp12` |
|---|---|---|
| **Tactical Scoring & Economy** | `95.14%` near-oracle hand selection, Pair/Two-Pair tempo-econ discipline, sharp `$25` interest kink (`+0.208 ΔV`), `95%` optimal `+Mult < xMult` Joker ordering | Natural-language explanation of *why* a move is optimal, interactive coaching, and human-readable strategic commentary |
| **5-Slot Joker Synergy (`46%` Shop Gap)** | Exact cross-attended `SwapBuyJoker` & lineup-synergy judgment (`The Duo +3.60 ΔV`, `Card Sharp +2.02 ΔV`) via `L16/L22` Procrustes/Ridge bridge | Zero-shot reasoning over **modded/unseen Jokers** or newly patched Joker descriptions that `exp12`'s fixed 305-entry `center_emb` cannot represent |
| **Blind-Spot Correction** | Eliminates LLM's illegal JSON, blind-skipping, pack-skipping, and premature rerolling below `$25` | **Overrides `exp12`'s `0.42%` Voucher avoidance** (buying `Grabber`, `Antimatter`, `Overstock`, `Director's Cut` when flush with cash) and **enables Endless Ante 9+ Baron/Mime/Perkeo pivots** where `exp12`'s Ante 1–8 Pair engine stalls |
| **Instruction Following & Adaptability** | Fast (`<1.5 ms`), deterministic tactical prior that never hallucinates illegal moves | Arbitrary user constraints (*"play Straight only"*, *"save $50 for Bull"*, *"play around The Ox"*), new Boss Blind rules read directly from text, and full general-domain LLM capability preserved (`neutral_ppl` intact) |

---

## Summary Implementation Checklist for Phase 3 (`wsp-builder`)

1. **Calibration Cache (`src/collect_calibration.py`):** Collect `K_0` (`L14..L22` neutral + syntax keys), compute and cache `U_m` (`tau=0.90`) in FP32, and log `exp12` oracle rollouts + paired `bare` vs `EXP12_PLAYBOOK` activations on seeds `1..200` only.
2. **Pure WSP Suite (`src/wsp_edits.py`):** Implement `WSP-A` (projected abliteration), `WSP-B` (dual-form `AlphaEdit` context folding), `WSP-C` (direct `exp12` oracle associative compilation, keeping `lm_head` tied), and `WSP-D` (42-neuron dormant-SwiGLU symbolic compiler), plus matched equal-norm random controls for each.
3. **Augmentation Bridge (`src/exp12_bridge.py`):** Implement the closed-form Ridge and rank-128 Orthogonal Procrustes `exp12 -> Qwen3.5-2B` (`L16/L22`) bridges + entropy-gated prior fusion (`<= 1.885B` total params), plus shuffled-state and random-$Q$ controls.
4. **Evaluation (`src/eval_harness.py`):** Run the Stage 0 -> Stage 5 ablation ladder + Part B augmentation on held-out `blind_gym` (`10000..10049`), `full_run` (`10000..10019`), and `neutral_ppl`.
