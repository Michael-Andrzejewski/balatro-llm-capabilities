# The Weight-Space Programming (WSP) Field Guidebook
**Zero-SGD Mechanistic Circuit Editing for Strategic Game-Playing & General Reasoning**
*Living Guidebook (Version 2.0, 2026-12-21) | Distilled from 149 `BENCHMRK` iterations (`v01` -> `v158a_clean_6head.pt`), 48 full Ante-1 cold-seed runs (`SEED0001`–`SEED0013`), `FastBlackwellExactWSPDecoder` (`250–374 tok/s` exact BF16), and Cross-Game Probes `1–3G` | Designed for `<60`-Minute `35B` Speedruns & Multi-Game Transfer*

> **Core Thesis:** You do not need SGD, RL rollouts, or massive prompt scaffolding to make a language model play strategy games dramatically better. Most strategic failures in strong pretrained LMs come from **(a) a tiny handful of general cognitive reflexes** (premature verdict blurting, index-0/Option-A primacy, asymmetric final-MLP confidence clampers, greedy `<think>` self-doubt loops) plus **(b) missing conditional prompt-reading circuits** (resource thresholds, safety guards, engine-error recovery). By installing **Tier-0 domain-general circuits** first, then programming **disjoint NoPE attention circuits** (`L_{last-4} -> L_{last}`) with strict `STEPPED_OK` eager gating and zero-leakage train/OOS splits, a 35B model can reach high competence on a brand-new game in **under 1 hour** using pure 0-SGD weight edits.

---

## Part I: Research Methodology ("Expand -> Narrow -> Expand")

### 1.1 The 3-Tier Circuit Hierarchy (Build Top-Down, Never Bottom-Up)
Early `2B` Balatro iterations (`v01..v80`) discovered the hard way that fixing 35 narrow bugs bottom-up in late MLPs creates cross-phase interference ("bleed") and Frobenius norm bloat. Build top-down instead:

| Tier | Scope | Training Data Needed | Typical Norm (`frob`) | Mechanisms & Examples |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 0: General Cognitive Augmentation** | **Domain-agnostic** (transfers zero-shot to Balatro, Chess, Slay the Spire, custom games) | `0` to `4` generic pairs (ZERO target-game data) | `0.15 – 0.50` | Pause-Before-Verdict (`G1`), Final-MLP Clamper Balancing (`G2`), Anti-`<think>`-Loop (`G3`), Upstream-First Primacy Debiasing (`G4`) |
| **Tier 1: Format, Legality & Single-Hop Perception** | Clean tool-call syntax & upstream-separated game facts | `2 – 6` cross-seed minimal pairs | `0.50 – 2.50` | Tool JSON/delimiter hygiene, Straight/Full-House classification, hardware-locked `LEGAL TOOLS:` checks |
| **Tier 2: Conditional Attention Policies & Error Recovery** | Disjoint NoPE attention heads (`1` circuit per head) + `L_{last-4} -> L_{last}` scalar carriers | `3 – 12` dev-seed minimal pairs (strictly disjoint from eval seeds) | `2.0 – 7.0` | Resource-gated actions (`$ >= $20` booster open), danger skips (`Hex`/`Ankh`), retry recovery on rejected actions |

**The Expand -> Narrow -> Expand Loop:**
1. **Expand (General):** Hypothesize a domain-general bottleneck (premature affirmation, primacy hijack, `<think>` self-doubt loops, unaffordable-item error retry). Test on an order-balanced cross-game suite (`0.000` positional bias). Build a tiny Tier-0 WSP circuit with zero target-game data.
2. **Narrow (Concrete Game):** Compose the Tier-0 circuit onto a real game (Balatro, Slay the Spire, custom Chess). Run `n=1` greedy episodes (`do_sample=False`), **read 100% of every log verbatim**, microscope the exact failure token, audit existing circuits for bleed first, and only program circuits backed by genuine upstream separability or explicit prompt tokens.
3. **Expand Again:** Whenever the same failure pattern appears across games or phases (e.g., Balatro `pack_opening [0]` hijack <-> Chess `Option A` hijack; Cerulean Bell `engine rejected` retry <-> `SEED0013` `buy_card(1) not legal` retry), promote the mechanism into a general circuit template and prune obsolete narrow leaves.

### 1.2 The `birthyears` Separability Law (What WSP Can vs. Cannot Edit)
Before fitting ANY weight edit, classify the target behavior by its **upstream linear separability** and **prompt-token observability**:
- **Clean WSP Targets (High OOS Transfer):**
  - *Single-hop / upstream-separated features* where middle-to-late layers (`0.60–0.90` depth) already compute the distinction, and late readout/primacy/clamping suppresses it (Straight/Full House, `5/5` slots full, Option-A TRAP vs GOOD at `"Option A is"`).
  - *Explicit prompt-token conditional rules* readable by **NoPE Full-Attention heads** (exact tool legality tokens like `use_consumable[0]` or `open_booster[`, card hazard text `"destroy all other Jokers"`, cash numerals `Money: $XX (`, explicit `ERROR:` strings).
  - *Cognitive-style triggers & loop breakers* at clean syntactic boundaries (Token 0 `"Option"` -> `"First"`, post-conclusion `</think>` vs `"Wait"`).
- **Brittle Traps (DO NOT EDIT AT `L_last` MLP; Prune Immediately):**
  - *Multi-hop compositional rules the base model has not computed upstream* (on `2B`, "`+Mult` Joker right of `XMult` Joker" had **0/24 linearly separable layers** across `resid`, `mlp`, `attn`, and `gdn` streams; forcing an `L23` MLP edit created a surface hash that caused 3 separate infinite-loop disasters across `bench41`, `bench65`, and `bench69`, and pruning it immediately raised performance while cutting `frob`).
  - *Missing base-model spatial geometry* (e.g., `2B` Chess 2D ray perception). A `35B` model largely removes this floor because it already computes spatial and multi-hop features upstream.
- **Mandatory Pre-Fit Gate:** Run a fast (`<5s` CPU) all-layer class-balanced cross-seed linear probe (or check exact NoPE attention key selectivity on held-out prompts). If neither upstream linear separation nor clean prompt-token attention separation exists, **abort the edit**.

---

## Part II: Catalog of General Game-Playing Augmentation Circuits (Tier 0)

### Circuit G1: Pause-Before-Verdict / Anti-Premature-Affirmation (`VERIFIED`)
- **Mechanistic Diagnosis:** Across Balatro, Chess, and general trade-offs, pretrained LMs exhibit a **Premature Option-Blurt & Affirmation Reflex**: at Token 0 they blurt `"Option"` (`31/36`), at Token 1 `L14/L18/L19/L21` inject A-primacy (`+0.71` to `+1.05`) + myopic action-salience bias (`-0.24` to `-0.70`), and at Token 2–3 (`"Option A is"`) an unconditional `-2.5`-logit affirmation offset forces `"Option A is superior/stronger"` even when internal logits already separate TRAP from GOOD on 7/8 puzzles (`+2.16` logits for `' risky' - ' superior'`). Once emitted, autoregressive conditioning turns the model into a defense lawyer rationalizing a blunder.
- **0-SGD WSP Recipe (`checkpoints/mechinterp_guess_check/wsp_pause_only_zero_chess.pt`):**
  - **Target Matrices:** `L_last` ONLY (`L_last.mlp.down_proj` + `L_last.self_attn.o_proj`; on MoE: `L_last.mlp.shared_expert.down_proj` + `L_last.self_attn.o_proj`).
  - **Direction:** `v = orth(W_U["First"] - 0.25 * W_U["Option"])`, orthogonalized against `["The", "If", " A", " B", <game action tokens>]`.
  - **Training Set:** Just **4 non-target-game order-balanced Trade-Off pairs** (`8` Token-0 snapshots), `desired_shift = +13.5` logits, `lam_ridge = 12.0`.
  - **Nullspace / Collateral Guards:** `6` general chat Token-0 prompts (`w=20`) + full-span English control (`s41 cap=64, w=35`) + `40` non-decision generated reasoning tokens (`lam_nondec=25`) + `4–5` game-control states (`w=12`) + `tau_eng=0.94`.
- **Verified Empirical Effect (`frob = 0.3249`, strictly unmodified prompts, ZERO `force_prefix`):**
  - **All 36 completely unseen OOS items** (4 OOS Trade-Off pairs + 10 blind Chess pairs + 2 Slay the Spire pairs + 2 Custom-Rule Chess pairs): **`52.8% -> 69.4%` (`+16.7 pp`)**, strict `both_orders` **`33.3% -> 44.4%` (`+11.1 pp`)**, deliberation length **`+15%`** (`54.3 -> 62.3` toks).
  - **Key Transfer Property:** On unseen Chess (`First=2/20`), suppressing `"Option"` flipped **`15/16`** premature-`"Option"` blurts into spontaneous threat-first openings (`"Black's knight on d4 attacks..."`, `"Black's Qb6 threatens..."`). On novel custom-rule Chess (`vch01_custom_cannon`), it flipped `A/A -> A/B` (`BOTH_OK`).
  - **Zero Collateral:** `6/6` spotless English (`4/6` byte-identical, `0` `"First"` leaks); `4/4` (`100%`) byte-identical Balatro when composed with `combined_v90`.

### Circuit G2: Zero-Sample Final-MLP Confidence-Clamper Balancing (`VERIFIED`)
- **Mechanistic Diagnosis:** Pretrained LMs contain dedicated **confidence-regulation / logit-clamping neurons** in the final MLP (`L23.mlp.down_proj` on `2B`: `N1415` for `'1'`, `N5364` for `'2'`, `N274` for `'3'`, `N4004` for `'4'`, `N4247` for `'5'`) that project `+0.30..+0.41` onto their own digit and fire strongly negative (`act = -3.1..-7.2`) whenever upstream attention selects that digit, capping confidence by `-1.5..-3.1` logits. Because `'0'`'s clampers fire `~4x` weaker, **index `'0'` wins by default** whenever upstream margins are modest (`Keep=[0`, `pick_pack[0]`, Option-0 primacy).
- **0-SGD Zero-Sample Recipe (`edit51_v3_l23_digit_clampers.pt`, `frob = 0.1468`, ZERO training samples):**
  1. Compute `proj = (W_U_norm[tokens] @ W_down_Llast)` (`[K, d_ff]`) across index/choice tokens (`'0'..'5'` or `' A'/' B'`).
  2. Identify single-token clamper columns where `proj[k, n] > 0.25` and `max_{j != k} |proj[j, n]| < 0.08`, and verify asymmetric firing (`|act_k| >> |act_0|`) on 1–2 minimal pairs.
  3. Damp ONLY those columns projected onto the orthogonal choice subspace `P_choice` (strictly orthogonal to English/action tokens):
     $$\Delta W_{\text{down}}[:, n] = -\alpha \cdot P_{\text{choice}} W_{\text{down}}[:, n], \quad \alpha \in [0.20, 0.35]$$
- **Why It Works Cleanly:** Zero training samples (impossible to surface-hash), self-gates automatically via upstream activation strength (`2.3x–6.5x` stronger when `k != 0` is the true upstream winner), and operates at `L_last.mlp.down_proj` (strictly **0% downstream Hydra**, `100.0%` exact linear transfer).

### Circuit G3: Anti-`<think>`-Loop & `</think>`-Commit Gate (`DIAGNOSED`)
- **Mechanistic Diagnosis (verbatim greedy `<think>` traces `p3_sanity_tr02_BA`, `p3_check_tr06`, `p3_check_ch04`):**
  - Native `<think>` unlocks genuine multi-step algebra on `2B`, but breaks under greedy `do_sample=False` decoding via two mechanisms:
    1. **Post-Conclusion Self-Doubt Reset (`tr02_BA` `t=357..362`):** Immediately after concluding (`"Since 45 > 15, Option B yields a higher score."`), the model emits `**Wait, let me double-check...**` instead of `</think>`.
    2. **Mid-Trace `'Wait'` Induction-Attractor Cycle (`tr06_BA`, `ch04_BA`):** Repeated `Wait` resets copy prompt state verbatim; once repeated once, induction heads + GDN short-conv channels amplify the loop to `p > 0.99`.
- **Recommended 0-SGD Recipe (especially high-value on 35B with `<think>`):**
  - **G3a (Post-Conclusion `</think>` Gate):** Boost `</think>` over `Wait` / `**Wait` after explicit conclusion boundaries (with strong `lam_nondec` guard on early thinking tokens).
  - **G3b (Repetition-Gated `'Wait'` Damper):** Identify induction heads / `L_last` neurons driving *second-plus* `'Wait'` recurrences (leaving first-pass checking intact). On `Qwen3.6-35B-A3B`, check Goodfire's Public Neuron Atlas first for 0-sample lookup of self-doubt poles.

### Circuit G4: Readout Primacy Debiasing (Upstream First, Never Blunt Static Shift) (`VERIFIED LESSON`)
- **Lesson from Probe 3F 2x2 Ablation:** Do **not** apply a blunt static `+2.3` shift toward `' B'` at `Final:` (`A2_DEBIAS` dropped `20/36 -> 17/36`; `A3_BOTH` dropped `A1_PAUSE` `25/36 -> 22/36`). Once `"Option A is superior"` is emitted upstream, autoregressive rationalization pushes `Final:` logits to `-4..-6`. Fix the upstream lock-in point (`Token 0` via `G1`, `pack_opening` compression line, or `G2` index-0 clampers) first.

### Circuit G5: Anti-Myopic / Threat-First Framing (`OPEN FRONTIER`)
- **Diagnosis (Probe 3B):** At `"Option"`, myopic action-salience bias (`mean_SEM = -0.24` Chess, `-0.70` Trade-Off, `0/8` positive) favors active/greedy traps (`Rxa2`, `Spend $6`, `Attack 15`) over quiet prophylaxis (`h3`, `Save $25`, `Invulnerable Shield`). Promising next step: pair `G1` with an upstream NoPE attention head that attends explicitly to opponent threats or Boss Blind constraints before evaluating candidate actions.

---

## Part III: Exact MLP Readout Mathematics, Layer Laws & the 8 Fatal Traps

### 3.1 Exact Linear Readout Geometry (Qwen3.5 / Hybrid Architectures)
Always match the model's exact final RMSNorm parameterization (`(1 + gamma)` in Qwen3.5, NOT bare `gamma`):
$$\mathbf{u}_{\text{tok}} = \frac{\mathbf{W}_U[\text{tok}] \odot (1 + \boldsymbol{\gamma}_{\text{final}})}{\mathrm{rms}_{\text{final}}}, \qquad \Delta\text{logit}(\text{tok}) = \mathbf{u}_{\text{tok}}^\top \Delta\mathbf{h}_{\text{final}}$$
For a protected token basis $\mathbf{Q} = \mathrm{orth}(\{\mathbf{u}_j\}_{j \in \text{PROT}})$, compute the pure orthogonal push vector:
$$\mathbf{v}_{\perp} = \frac{\mathbf{u}_{\text{tgt}} - \mathbf{Q}\mathbf{Q}^\top \mathbf{u}_{\text{tgt}}}{\langle \mathbf{u}_{\text{tgt}} - \mathbf{Q}\mathbf{Q}^\top \mathbf{u}_{\text{tgt}},\; \mathbf{u}_{\text{tgt}} \rangle}$$
**Mandatory Sanity Check:** Print $\|\mathbf{v}_\perp\| / \|\mathbf{u}_{\text{tgt}}\|$. If this ratio exceeds `1.5`, a protected token is nearly collinear with the target token (almost always a leading-space BPE twin).

### 3.2 Joint Multi-Component Ridge Solver & Layer Selection Rule
Solve closed-form weighted ridge regression in the English nullspace $\mathbf{P}_{\text{eng}}$ (`tau_eng = 0.94`) over positive constraints, negative constraints, and non-decision trace tokens (`lam_nondec = 20–35`):
- **Rule A (`L_last` MLP ONLY):** Use whenever the concept is cleanly separated at `L_last` and `frob < 0.6` (`G1`/`G2`, simple readout gates). Gives **0% downstream Hydra damping** (`100%` exact CPU-to-GPU transfer).
- **Rule B (Intra-Layer Hydra Warning):** Inside any transformer block, `self_attn` runs *before* `mlp`. An edit in `L_last.self_attn.o_proj` can still be partially damped by `L_last.mlp` clampers (usually `~10–25%`); ONLY `L_last.mlp.down_proj` (or `shared_expert.down_proj` in MoE) has strictly zero downstream nonlinearities.
- **Rule C (Distributed Multi-Component Spine `L_{last-6}..L_{last}`):** Use when positive states and minimal-pair negatives sit at `cos > 0.98` in `L_last`. Spreading across `12–14` components (`max_layer_frac = 0.18`) cuts Frobenius norm by `~2x` (`0.983 -> 0.471`).
- **Rule D (Dormant Balanced SwiGLU Neurons, `v148_clean` Pattern):** For nonlinear conjunctions cleanly separated in `mlp_in[L_last]`, repurpose dormant `L_last` SwiGLU neurons (`gate_proj`, `up_proj`, `down_proj`) with norm balancing $\alpha = \sqrt{\|\mathbf{v}\| / \|\mathbf{u}\|}$ so $\Delta \mathbf{W}_{\text{up}} \sim \alpha \mathbf{u}$ and $\Delta \mathbf{W}_{\text{down}} \sim \mathbf{v}/\alpha$ minimize total Frobenius norm. Keep these rare and strictly verified on held-out OOS states (`v148_clean` kept only 3: `N5705`, `N2855`, `N3096` + single-column `N4135` damp, cutting total spine norm from `7.69` to `3.66`).

### 3.3 The 8 Fatal Traps (Hard-Won Rules to Never Repeat)
1. **Maxwell's Demon Single-Sample DLA (`birthyears`):** Raw single-sample DLA (`act * dot(w_out, w_tgt - w_foil)`) surfaces generic digit/syntax noise neurons across unrelated prompts. Always rank neurons/heads by **minimal-pair differential DLA** (`(act_pos - act_neg) * proj`) or answer-blind `|act_pos - act_neg|`.
2. **Leading-Space BPE Twin Orthogonalization (Principle #50):** `'open'` and `' open'` have `cos ~ 0.85`. Putting leading-space twins into Gram-Schmidt `BASE_TOKS` multiplies $\|\mathbf{v}_\perp\|$ by `~1.85x` and explodes `frob` (`7.04 -> 8.98`). Guard English via full-span non-decision coverage and `V_sys_asst` nulling instead.
3. **3-Way Unembed Interference (Contrastive vs. Pure-Single-Token Pushes, Principle #54):** Pushing `TV[A] - TV[B]` orthogonal to `C` puts `+0.5` on `A` and `-0.5` on `B`, guaranteeing `-0.5` bleed onto `B - C`. Whenever `B` competes in other decisions (`B vs C`), push pure **`+TV[A]`** orthogonal to `B, C, ...` (or pure `-TV[B]`). Switching `4 - 3` -> pure `+4` dropped cross-digit bleed to `-0.000002`.
4. **Stacking New Leaves Before De-Bleeding Existing Ones (Principle #44):** Before adding a new leaf, decompose the exact logit contribution of every existing leaf/head on the failing snapshot. On Balatro, `12+` consecutive failures were self-inflicted bleeds fixed at `0` net new leaves.
5. **Non-Decision Token Leakage:** Without pinning non-decision reasoning tokens (`cap=40–64`, including pre-`<tool_call>` `\n` states!), edits leak mid-trace and trigger stray tokens or syntax loops.
6. **Accepting Unvalidated `n=1` Strategic Leaves (`birthyears` Partner Check):** A rank-1 hyperplane fit from `n=1` positive + `1–2` negatives hashes surface context. Require `>= 2` diverse cross-seed minimal pairs + strictly disjoint held-out OOS checks before running GPU evals.
7. **Late-Game Fork Over-Specialization (Principle #55):** Forking to Ante 6/7 enables 30–60s iteration cycles, but late-Ante overrides without matching early-Ante (`A1–A3`) negative guards silently regress Turn-0 fresh seeds. Always pair fork progress with Turn-0 unseen cold-seed evaluations!
8. **Skipping Full Log Reading or Using Hidden Scaffolding:** Never skim `n=1` eval logs: the real root cause almost always occurred 10–30 turns before game over. Never use `LogitsProcessor`, rulebots, or `force_prefix` in final validation.

---

## Part IV: Disjoint NoPE Attention Circuit Engineering (`v148_clean -> v158a_clean_6head.pt`)

This is the single biggest architectural leap of the campaign (`v148_clean` through `v158a_clean_6head.pt`). Instead of fighting linear crowding inside `L23.mlp`, we program **individual Full-Attention heads** as modular, position-invariant content-addressed circuits that read explicit tokens straight out of the game observation (`LEGAL TOOLS:`, `Money: $XX (`, `PACK (...)`, `destroy all other Jokers`, `engine rejected ...`) and write targeted action logits at the exact decision boundary.

### 4.1 Why Qwen3.5 Partial-RoPE Attention Is Built for 0-SGD Circuit Programming
In `Qwen3.5-2B` (and Qwen3.5 / Qwen3.6 hybrid models generally), every Full-Attention layer (`L3, L7, L11, L15, L19, L23` on 2B) has three structural gifts:
1. **192 Position-Invariant NoPE Dimensions (`[64:256]`):** Only dims `[0:64]` receive RoPE rotation; dims `[64:256]` are pure **NoPE (No Positional Encoding)**. A query vector supported strictly on `[64:256]` matches target tokens anywhere in a 500–2,000 token prompt with **zero positional decay**!
2. **Per-Head Sigmoid Output Gate Inside `q_proj`:** Qwen3.5 packs `q_proj` as `[q_h (256), g_h (256)]` per head (`512` rows per Q head). The head output is:
   $$\mathbf{z}_h = \sigma(\mathbf{W}_{g,h} \mathbf{h}_{\text{in}}) \odot \left(\mathrm{softmax}\!\left(\frac{\mathbf{K}_{\text{kv}(h)} \mathrm{RMSNorm}_{1+\gamma}(\mathbf{W}_{q,h}\mathbf{h}_{\text{in}})}{\sqrt{256}}\right) \mathbf{V}_{\text{kv}(h)}\right)$$
   Because $\sigma(\mathbf{W}_{g,h}\mathbf{h}_{\text{in}})$ multiplies the value readout elementwise, you can build **true multiplicative AND-gates** (`phase AND resource >= threshold AND NOT combat_toss`) directly inside a single attention head!
3. **Disjoint Head Partitioning:** `L23` has `8` Q heads sharing `2` KV heads (`H0, H1, H2, H3 -> KV0`; `H4, H5, H6, H7 -> KV1`). Editing head $h$'s slice of `q_proj` (`[512h : 512(h+1)]`) and `o_proj` (`[:, 256h : 256(h+1)]`) is **100% orthogonal in weight space** to every other head in the layer!

### 4.2 Exact 4-Step NoPE Attention Head Compilation Recipe (0-SGD)
Given a target decision boundary (e.g., shop `Plan=`, pack `Plan=`, combat `| Act=`) and a target prompt span (e.g., `"open_booster["`, `"use_consumable[0]"`, `"destroy all other Jokers"`):

1. **Step 1: Phase Gate Vector $\mathbf{k}_{\text{phase}}$ (in English Nullspace):**
   Project `L23` input hidden states $\mathbf{h}_{\text{in}}$ into the English nullspace ($\mathbf{P}_{\text{eng}}$, `tau=0.90, max_frac=0.45`) and solve weighted ridge regression separating target-phase decision tokens (`y=1`) from off-phase, pre-`<tool_call>` `\n`, non-decision, and non-test English tokens (`y=0`, `w_extra=48–64`). Normalize so $\bar{\mathbf{h}}_{\text{pos}}^\top \mathbf{k}_{\text{phase}} = 1$.
2. **Step 2: Whitened NoPE Query Vector $\mathbf{q}_{\text{pre}}$ (Dims `[64:256]` ONLY):**
   Collect normalized NoPE keys $\mathbf{K}_{\text{pos}}$ at the target token index and $\mathbf{K}_{\text{neg}}$ across all other prompt tokens (heavily up-weighting substring collisions, `14x–140x`!):
   $$\mathbf{q}_d = \left(\frac{1}{N}\mathbf{K}_{\text{neg}}^\top \mathbf{K}_{\text{neg}} + 0.02\,\mathbf{I}_{192}\right)^{-1} \bar{\mathbf{k}}_{\text{pos}}, \qquad \mathbf{q}_{\text{pre}}[64:] = \frac{\mathbf{q}_d}{1 + \boldsymbol{\gamma}_{q}[64:]}, \qquad \hat{\mathbf{q}}_{\text{pre}} = \frac{\mathbf{q}_{\text{pre}}}{\|\mathbf{q}_{\text{pre}}\|}$$
   Install via base-query subtraction so the head switches cleanly from its pretrained query to $\alpha_q \hat{\mathbf{q}}_{\text{pre}}$ ($\alpha_q \approx 13.5–15.5$) ONLY on the target phase:
   $$\Delta \mathbf{W}_{q,h} = \left(\alpha_q \hat{\mathbf{q}}_{\text{pre}} - \mathbf{W}_{q,h}\bar{\mathbf{h}}_{\text{phase}}\right)\,\mathbf{k}_{\text{phase}}^\top$$
3. **Step 3: Optional Multiplicative Gate $\Delta \mathbf{W}_{g,h}$ (Scalar Carrier or Hard Off-Gate):**
   Select the top-$K$ (`K = 3..14`) value channels $I$ by signal-to-noise ratio against background + `V_sys_asst`. For a resource-threshold head (`L23 H4`), read an upstream scalar carrier $\mathbf{c}_{\text{cash}}$ written by `L19 H7` (constructed orthogonal to both $\mathbf{U}_{\text{eng}}$ and all `L23` training states):
   $$\Delta \mathbf{W}_{g,h} = \mathbf{m}_I \otimes \left(\text{bias}\cdot\mathbf{k}_{\text{phase}} + \text{slope}\cdot\mathbf{c}_{\text{carrier}} - \beta_{\text{off}}\,\mathbf{k}_{\text{off}}\right)$$
   This gives a crisp logistic switch on channels $I$ that opens at `$ >= $20` and slams shut (`g < 0.02`) on combat/pack/English states even when cash is `$25+`.
4. **Step 4: Value-Readout Vector $\mathbf{w}_{\text{out}}$ + Rank-1 `o_proj` Write:**
   Simulate exact post-softmax gated outputs $\mathbf{a} = \mathbf{g} \odot (\mathrm{softmax}(\mathbf{K}\mathbf{q}_n / 16)\mathbf{V})$ across:
   - True positives (`target = 1.0`),
   - **Target-dropped counterfactuals (`drop_tgt=True`, setting target token logit to `-1e9`, `target = 0.0`, weight `50–60`)**,
   - Off-phase / combat-toss / non-test English states (`target = 0.0`, weight `40–85`),
   - **Universal `V_sys_asst` vectors** (`g_base * V[i]` on the first 4 `SYSTEM` tokens and chat-template markers `im_start`, `im_end`, `assistant`, `think`, `target = 0.0`, weight `60–90`).
   Solve tiny $K \times K$ ridge for $\mathbf{w}_{\text{out}}[I]$ and write $\Delta \mathbf{W}_{o,h} = O_{\text{scale}} \cdot \mathbf{v}_{\text{tok}} \mathbf{w}_{\text{out}}^\top$.

### 4.3 Frozen Champion Architecture: `v158a_clean_6head.pt` (`n_mod=16`, `frob=10.8030`)
Built strictly on top of `v148_clean.pt` (`frob=3.6562`) using **ZERO `BENCHMRK` turns in training** (trained solely on dev seeds `SEED0005` + `SEED0009` + 4 non-test English sentences; `BENCHMRK`, `ENG_france`, `ENG_pass`, and `SEED0010–0013` strictly held out):

| Layer / Head | KV | Circuit Role | Target Token / Key | Gating Mechanism | Output Push | Status (Verified Verbatim) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **`L19 H7`** | `KV1` | **Cash Thermometer** | `' ('` immediately after `Money: $XX` | `k_shop19` (shop `Plan=` only) | Writes orthogonal scalar carrier **`c_cash`** into residual stream | Transfers zero-shot (`$23, $33, $52, $56` on unseen `S10`/`S11`); minor `$3x` dip noted in §7.4 |
| **`L23 H4`** | `KV1` | **Rich-Shop Booster Open (`$ >= $20`)** | `"open_booster["` (`[2]`) in `LEGAL TOOLS:` | Reads **`c_cash`** (`slope=3.55`) + `-4.8 * k_off4` (slams shut on `Toss*`) | `open` vs `pass/swap/buy` (`O=32.5`, `CH_K=3`) | Opened `4` unseen packs (`S10`/`S11`) vs `0` on `v148_clean`; **0 stray `'open'` tokens** across all 185+ live turns |
| **`L23 H2`** | `KV0` | **Hardware-Locked Consumable Use** | `"use_consumable[0]"` (`[2]` `'able'`) in `LEGAL TOOLS:` | `1.5*k_shop2 - 4.5*k_off2` (shop `Plan=` only; shut in combat) | `use` vs `pass/buy/swap/open` (`O=24.0`, `CH_K=6`) | Passed eager `STEPPED_OK` on `Temperance` (`$19->$29`) & `Jupiter`; minor swap-collision entropy noted in §7.4 |
| **`L23 H5`** | `KV1` | **Safe Pack Picker (`Arcana`/`Celestial`)** | `"PACK (Arcana"` + `"PACK (Celestial"` (whitened 80× vs `"Celestial Packs"`) | `dg=0` + `force_q_on` Telescope-Hex nulling (`w=120`) | `pick` vs `swap/pass/play` (`CH_K=14`) | Cleanly boosts `Arcana`/`Celestial` packs with `|H5| < 1.5` on `Telescope + Hex` Spectral packs |
| **`L23 H7`** | `KV1` | **Destructive Spectral Safety Guard** | `"destroy all other Jokers"` (`[0]`) | `dg=0` + `drop_target` background nulling (`CH_K=10`) | `pass` vs `pick/swap` (`O=11.5`) | **100% zero-shot transfer** on unseen `SEED0010 T034` (`skip_pack{}` on `Hex`, saving all 5 Jokers!) & `b146 T161` |
| **`L23 H0`** | `KV0` | **Bell Error Recovery A (`play_hand` rejected)** | `"engine rejected play_hand"` (`[3]`) | `2.0*k_cbt_nd - 4.5*k_d0_gate` (shuts off at `D=0`) | `discard` vs `play` (`O=11.5`, `CH_K=8`) | Fired live on `bench149` `T193->T194` Cerulean Bell (single-retry recovery) |
| **`L23 H1`** | `KV0` | **Bell Error Recovery B (`discard` rejected)** | `"engine rejected discard:"` (`[2]`) whitened 140× vs `"discard(cards"` | `dg=0` + `drop_target` + `no_err` nulling (`w=100`, `CH_K=10`) | `play` vs `discard` (`O=15.5`) | Fired live 2/2 on `bench149` (`T195->T196`, `T197->T198`, **0 forfeits!**), BUT leaves `+0.44` zero-error residual (§7.4) |
| **`L23 H3, H6`** | `0, 1` | **Reserved / Unmodified** | `H6` (voucher) pruned from `v158` -> `v158a` | Unmodified (`v148_clean` weights) | `0.0` | `H6` dropped because native continuation is `Plan=redeem`, not `Plan=voucher` (Law 5!) |

### 4.4 The 6 Hard-Won NoPE Attention Engineering Laws
1. **Law 1 (Disjoint Head Allocation + `L19 -> L23` Scalar Carriers):** Assign strictly one semantic job per head. Whenever a downstream head needs a clean binary/scalar condition that collides with prompt substrings (like `$ >= $20`, OR `"ERROR: Invalid action"`), compute that bit in an upstream `L19` head, write it onto an orthogonal residual carrier $\mathbf{c}$, and gate the `L23` head's sigmoid `W_g` with $\mathbf{c}$. Do not try to solve hard substring disambiguation purely with `dg=0` single-token whitening.
2. **Law 2 (Mandatory `drop_target` Background Nulling on `dg=0` Heads):** When a target token is absent, softmax does not vanish -- it spreads across background tokens and still injects `g * (a @ V)`. Always construct `drop_target` counterfactuals (`logits[target_span] = -1e9`) and null them with high weight (`50–60`) when fitting `w_out`.
3. **Law 3 (Universal `V_sys_asst` English Preservation):** On arbitrary unseen English prompts, `~91%` of base `L23` head attention lands on the first 4 `SYSTEM` tokens and chat-template tokens (`im_start`, `im_end`, `assistant`, `think`). Adding `g_base * V[sys/asst]` directly to `w_out`'s nulling objective prevents English corruption globally (`' Paris' p=0.911`, `' pass' - ' open' = +8.375`, `' open' p=0.00001`) without overfitting to held-out English test prompts.
4. **Law 4 (Exact Substring-Collision Whitening):** NoPE keys match *any* identical token in the prompt. Three real failures proved this rule:
   - `Telescope (Celestial Packs always contain...)` fired `L23 H5` (`-9.54` leak) inside Spectral packs -> fixed by 80× whitening against `"Celestial Packs"` + synthetic `TeleHex` nulling.
   - `LEGAL TOOLS: discard(cards` collided with `"engine rejected discard:"` on `L23 H1` (`+5.75` bias before whitening, reduced to `+0.44` after 140× whitening, still enough to flip tight early-Ante `discard` turns on `SEED0012` -> proves Law 1!).
   - Combat `Toss4/Toss5=[...]\n` pre-`<tool_call>` states fired `L23 H4` when cash was `>= $25`, emitting stray `'open'` tokens -> killed 100% by adding `TOSS_TR` to `k_off` (`-4.8`) and `Vn4_ts` (`80×`).
5. **Law 5 (Hardware-Locked `LEGAL TOOLS:` Readouts & Native Continuation Probing):** Keying a head on an engine-generated legal-tool string (`use_consumable[0]`, `open_booster[`) makes out-of-phase illegal actions structurally impossible. Before choosing an output token (`Plan=use`, `Plan=voucher`, `Plan=open`), run a 1-second `skip_gen=True` prefix-forced rollout check! This caught why `Plan=voucher` failed (`H6` pruned): the model's native grammar emits `Plan=redeem`, not `Plan=voucher`.
6. **Law 6 (Strict `clean=True` Eager `STEPPED_OK` Gating + Zero-Leakage Splits):** Top-1 logit checks and parse-only checks miss BOTH real game-engine rejections AND stray tokens inserted before `<tool_call>`. Every gate script MUST enforce: (a) `assert set(HELD_OUT).isdisjoint(TRAIN_ALL)`, (b) `Step : STEPPED_OK` AND `legal_ok=True` on full eager rollouts, (c) zero stray text lines before `<tool_call>`, and (d) strictly held-out English top-1 margins.

---

## Part V: Scaling WSP to 35B Models & Exact Fast Inference Infrastructure

### 5.1 Why a 35B Model Is *Dramatically* Faster to Program Than 2B
On `Qwen3.5-2B`, over 60% of our 149 iterations went into compensating for weak `2B` perception (poker hand counting, digit copy bugs, spatial blind spots). A **35B** model (dense 32B/35B or `Qwen3.6-35B-A3B` MoE) already possesses:
- Clean upstream representations of poker hands, Joker arithmetic (`+Mult` vs `XMult`), card/board geometry, and novel game rules by `0.55–0.85` depth.
- Vastly higher hidden dimension (`d_model = 4096–5120` vs `2048`) and far more Full-Attention heads per layer, giving **4x–6x more orthogonal nullspace capacity** and plenty of disjoint head slots for clean `L_{last-4} -> L_{last}` carrier + readout circuits!
- **Result:** On 35B, expect **zero perceptual hand-holding** and only **`~4–8` Tier-0 + NoPE attention circuits (`frob < 4.0`)**.

### 5.2 Critical Adaptation for 35B Hybrid MoE (`Qwen3.6-35B-A3B`)
In an MoE layer, $\mathbf{y}_{\text{MLP}}(\mathbf{x}) = \mathbf{E}_{\text{shared}}(\mathbf{x}) + \sum_{i \in \mathrm{TopK}(r(\mathbf{x}))} g_i(\mathbf{x})\, \mathbf{E}_i(\mathbf{x})$. Editing a sparse routed expert risks OOS routing mismatch. Follow this strict **MoE Target Priority**:
1. **Priority 1 (Always-Active Dense Spine, 100% Token Coverage):**
   - **Full-Attention NoPE Heads (`L_{last}`, `L_{last-4}`, `L_{last-8}`):** Identical to Part IV! Always active, zero routing drift, disjoint per-head weight slices (`q_proj` + `o_proj`). Ideal for resource thresholds, danger guards, error-retry recovery, and hardware-locked `LEGAL TOOLS:` triggers.
   - **`L_last.mlp.shared_expert.down_proj`:** Exact MoE analog of `L23.mlp.down_proj` (strictly 0% downstream Hydra, always active). Put Tier-0 circuits (`G1`, `G2`, `G3`) here first!
   - **Late GDN `out_proj` & `shared_expert.down_proj` (`L_{last-6}..L_{last-1}`):** Always active; drop straight into `solve_joint_multicomponent_wsp`.
2. **Priority 2 (Cold-Expert Blank-Canvas SwiGLU Rule Bank):**
   - On sparse MoE (`256` experts/layer), pick an ultra-cold expert in `L_last` (routed on `<0.01%` of English), add a tiny router key in `mlp.gate.weight` for your target game decision state, and program disjoint SwiGLU rule neurons inside it (0% downstream Hydra, 0.000 English collateral). Reserve this for crisp **decision-gate strategic rules** (lethal play vs discard, `5/5` swap, sell-to-buy), never for overriding native `<think>` or hand-compiling rigid scratchpad FSMs.
3. **Priority 3 (Router-Nullspace Projection & Neuron Atlas):**
   - Project any mid-layer spine delta into the nullspace of downstream router gates (`mlp.gate.weight`) so edits never flip expert routing on unrelated tokens.
   - Check Goodfire's Public Neuron Atlas (`https://goodfire.com/research/public_neuron_atlas/all_labels`) for instant 0-sample lookup of self-doubt (`Wait`), primacy, and game-state neurons before probing.
   - Only edit an existing routed expert `E_i.down_proj` if `E_i` routes on `>= 75%` of cross-seed POS snapshots.

### 5.3 Fast Exact Inference Infrastructure (`FastBlackwellExactWSPDecoder` Pattern)
Naive PyTorch generation on hybrid GDN+Attention models crawls at `18–25 tok/s` (`~15 min/episode`). Four pure-PyTorch optimizations deliver **`12x–16x` speedup (`250–374 tok/s` sustained, `350.5 tok/s` / `11.43 tok/verify` on unseen `SEED0013`, `505–555 tok/s` peak on laptop RTX 5070 BF16)** with **100% exact greedy parity** and **`0.001–0.56s` in-place WSP delta hot-swap**:
1. **Fused Projections & `F.rms_norm`:** Fuse `gate_up_proj`, GDN `in_proj_all`, and Full-Attn `qkv_proj`; keep `(1 + gamma)` buffers synced on every WSP swap.
2. **Nilpotent Neumann-Series Chunk GDN (`M=16`):** Replace `solve_triangular` + pad-to-64 with exact $(I+L)^{-1} = (I-L)(I+L^2)(I+L^4)(I+L^8)$ inside a single CUDA-graphed `M=16` verify step (`~16ms/step`, FP32 `1e-7` exact).
3. **`O(1)` CUDA-Graphed GDN State Rollback (`rb_graphs[1..15]`):** Recompute exact $S_m$ for any accepted draft prefix `1 <= m < 16` in ONE batched matmul per layer (`~0.25ms` across 18 layers).
4. **Domain-Agnostic Suffix-Hash + Phase Drafter (`SmartGeneralDrafter`):** `~0.04ms` CPU drafting achieving `5.0–11.4` exact tokens per verify step across both structured game loops and prose.
5. **Resident GPU Worker + Thin Snapshots (`dump_attn_kv`):** Load base weights ONCE; cache ONLY target-layer `h_in_last` + `(K_norm_all, V_all)` (`L_{last-4}`, `L_{last}`) so every NoPE head solve runs in `<5s` on CPU.

---

## Part VI: The `<60`-Minute 35B Speedrun Runbook (Balatro, Slay the Spire, Custom Chess)

Use this exact timeline to bring a fresh **35B** model to high competence on any strategy game in under one hour:

| Window | Phase | Concrete Actions | Exit Gate (Do Not Proceed Until Met) |
| :--- | :--- | :--- | :--- |
| **Min 00–06** | **0. Boot & Nullspace Cache** | Start resident GPU worker (frozen base + `bf16` editable spine + `dump_attn_kv` RPC). Cache `6` non-test English/chat controls (`U_eng`, `tau=0.90–0.94`) and `V_sys_asst` vectors. | `ping` OK, swap `<0.5s`, English nullspace & `V_sys_asst` cached. |
| **Min 06–12** | **1. Cold Baseline (`n=1` + Cross-Game Probe)** | Run **1 full cold episode** (`n=1`, greedy `do_sample=False`) + 18-pair order-balanced probe. **Read 100% of the log verbatim.** Classify every failure: *Cognitive reflex (Tier 0)* vs *Schema/single-hop (Tier 1)* vs *Conditional prompt-reading / error retry (Tier 2 NoPE)*. | Exact baseline score, legality %, and top 3 root causes written down. |
| **Min 12–22** | **2. Install Tier-0 General Circuits (Zero Game Data)** | 1) Run 5s final-MLP/`shared_expert` **clamper scan (`G2`)** -> apply 0-sample balanced damping if index-0 asymmetry `> 2x`.<br>2) Fit **Pause-Before-Verdict (`G1`)** on 4 generic trade-off pairs (`L_last` spine, `frob ~ 0.3`).<br>3) If using `<think>`, install **Anti-`<think>`-Loop (`G3`)**.<br>4) Verify `6/6` clean English. | Held-out LOOCV positive, `max|chat_leak| < 0.05`, `6/6` spotless English. |
| **Min 22–34** | **3. Disjoint NoPE Attention Bank (Legality, Error Retry & Key Thresholds)** | Program `2–4` disjoint NoPE heads at `L_{last-4} -> L_{last}` using **Law 1–6**:<br>- Universal **`L_{last-4}` `ERROR: Invalid action` carrier** -> `L_{last}` retry recovery heads (prevents ALL `SEED0013`-style and boss-constraint forfeits!).<br>- `1–2` hardware-locked resource/safety heads (e.g., cash/gold/energy threshold, lethal/danger skip).<br>Verify exact native continuation token (`skip_gen=True`) + `clean=True` eager `STEPPED_OK`. | `100%` eager `STEPPED_OK` + zero stray tokens on all replayed failure turns; `0` English drift. |
| **Min 34–48** | **4. Strategic Fork-Before-Loss Cycles (2–3 Loops)** | Fork simulator to `Stage_{loss-1}`. Run `n=1`, **read 100% of log verbatim**. Audit existing heads/leaves for bleed FIRST. Fix `1–2` highest-leverage strategic bottlenecks (e.g., pack/card-reward index primacy, late-game upgrades/swaps) strictly using dev-seed pairs (never eval seeds!). | Clear previous loss stage cleanly; `0` self-inflicted bleed; `frob < 5.0`. |
| **Min 48–60** | **5. Strictly Unseen Paired Eval & Collateral Certification** | Run **`3–4` completely unseen fresh-start seeds** from Turn 0 (paired `baseline` vs `champion`, greedy `do_sample=False`, zero scaffolding) + **`2+` held-out English controls**. Report headline metrics strictly separated (`Unseen Cold` vs `Dev Cold` vs `Forked`). | `>= 99%` legality, `0` forfeits, verified unseen-seed gain, `100%` clean English. |

---

## Part VII: Strictly Scoped Final Benchmark Ledger (`Qwen3.5-2B`) & Honest Open Bugs

All checkpoints permanently archived under `checkpoints/mechinterp_guess_check/`:
- **Baseline:** `checkpoints/mechinterp_guess_check/v148_clean.pt` (`n_mod=14`, `frob=3.6562`)
- **Frozen Champion:** `checkpoints/mechinterp_guess_check/v158a_clean_6head.pt` (also `candidate_latest.pt`, `n_mod=16`, `frob=10.8030`)

### 7.1 Frozen Champion `v158a_clean_6head.pt`: 10/10 Strict Gate Verification
All 10 logs (`results/mechinterp_guess_check/logs/g158a_frz_*.txt`) verified verbatim on the archived checkpoint:
- **8/8 Eager `STEPPED_OK` + Zero-Stray-Token Rollouts PASSED:**
  1. `s9_t41_Temp_use`: `use_consumable[0]` (Temperance `$19 -> $29`, `L23 H2`)
  2. `s5_t05_Jup_use`: `use_consumable[0]` (Jupiter, `L23 H2`)
  3. `b145_t134_open`: `open_booster[0]` (`$32 -> $24`, held-out `BENCHMRK`, `L19H7 -> L23H4`)
  4. `b146_t161_Hex`: `skip_pack{}` (held-out `Telescope + Hex` Spectral pack, `L23 H7` + whitened `H5`)
  5. `s5_t73_swap`: `sell_card(jokers, 4)` (shop swap preserved cleanly over `H4`)
  6. `b148_t173_Toss`: `discard` at `$30` (held-out combat `Toss`, **0 stray `'open'` tokens**)
  7. `b140_bell_pE`: `discard` (held-out Cerulean Bell `play_hand` error recovery, `L23 H0`)
  8. `b144_bell_t209`: `play_hand` (held-out Cerulean Bell `discard` error recovery, `L23 H1`)
- **2/2 Held-Out English Controls PASSED:**
  9. `ENG_france`: `#01 ' Paris'` (`+20.125`, `p=0.911`), `' Paris' - ' London' = +8.562`
  10. `ENG_pass`: `#01 ' **'`, `' pass' (+16.250) - ' open' (+7.875) = +8.375` (`' open'` `p=0.00001`)

### 7.2 Strictly Unseen Paired Cold-Seed Benchmark (`N=4`, `SEED0010–SEED0013`, Zero Leakage)
None of `SEED0010–SEED0013` were ever inspected, dumped, or trained on prior to freezing `v158a_clean_6head.pt`. Every single log (`8/8`) was read 100% verbatim:

| Unseen Seed | `v148_clean` (Baseline, `frob=3.66`) | `v158a_clean_6head` (Champion, `frob=10.80`) | Verbatim Mechanistic Diff |
| :--- | :--- | :--- | :--- |
| **`SEED0010`** | A3 Small, **6** blinds, BH **2,688**, `51/51` (100%), `0` boosters (`$73` hoarded), `202 tok/s` | A2 Boss The Manacle, **5** blinds, BH **2,025**, `45/45` (100%), `1` booster (`$33`), `260 tok/s` | `H4` opened `$33` Spectral Pack + `H7` skipped `Hex` zero-shot (saved all 5 Jokers!); early `T031` swap (`+80C Ice Cream -> x1.0 Hologram`) + passing `T035` single-booster pack left it short vs Manacle |
| **`SEED0011`** | A4 Big, **10** blinds, BH **4,032**, `68/68` (100%), `0` boosters (`$78` hoarded), `207 tok/s` | A4 Small, **9** blinds, BH **7,200** (`1.79x`), `59/59` (100%), `3` boosters (`$23/$56/$52`), `281 tok/s` | `H4` opened 3 packs (one-shotting A3 Boss `The Arm` with `7,200`!), exposing **pack `[0]` primacy** (`[0] Mars` picked twice over `Earth`/`Uranus`) and `H4` overriding `T045 Baron` swap at `$56` |
| **`SEED0012`** | A3 Big, **7** blinds, BH **2,106**, `56/56` (100%), `0` boosters, `201 tok/s` | A1 Boss The Head (`585/600`), **2** blinds, BH **308**, `25/25` (100%), `0` boosters, `260 tok/s` | Caught exact **`L23 H1` `+0.44` zero-error `play` residual** (`T009`, `T020` flipped tight `discard -> play` on identical hands!) |
| **`SEED0013`** | A2 R4 shop **FORFEIT**, **4** blinds, BH **1,500**, `23/26` (88.5%), `211 tok/s` | A2 R4 shop **FORFEIT**, **4** blinds, BH **1,500**, `23/26` (88.5%), `351 tok/s` | Byte-identical trajectory (`$0..$10`, `0` unintended fires); BOTH looped 3× trying `buy_card[1]` on `$10 Brainstorm` at `$9` |
| **Mean (`N=4`)** | **6.75** blinds, BH **2,582**, `198/201` (98.5%), **0** boosters | **5.00** blinds, BH **2,758** (`+6.8%`), `152/155` (98.1%), **4** boosters | Proved **zero-shot transfer** (`H4` booster open, `H7` `Hex` skip, `0` stray tokens, `260–351 tok/s`) AND pinpointed the exact 3 bottlenecks keeping unseen cold-seed mean blinds below baseline |

### 7.3 Strictly Scoped Campaign Milestones (`Qwen3.5-2B`, Pure 0-SGD WSP)
Headline metrics are separated strictly by evaluation regime (never conflate forked runs with full Turn-0 runs!):

| Evaluation Regime | Run ID | Checkpoint | Blinds / Ante | Best Hand | Legality | Key Mechanistic Milestone |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Unseen Cold (`SEED0010–0013`)** | `cold_v158a_seed0011` | `v158a_clean_6head` | `9` (A4 Small) | `7,200` | `59/59` (100%) | First unseen cold seed with 3 cash-gated boosters + `1.79x` BH (`7,200` one-shot A3 Boss) |
| **Dev Cold (`SEED0001–0009`)** | `fresh22_v90_SEED0005` | `combined_v90` | `13` (A5) | `7,200` | `103/104` (99%) | All-time full Ante-1 cold-seed blinds peak |
| **Dev Cold (`SEED0001–0009`)** | `cold_v153b_seed0005` / `v156c` | `v153b` / `v156c` | `11` (A4) | **`26,040`** | `78/78` (100%) | All-time full Ante-1 cold-seed Best Hand peak (NoPE `H4` + `H5`) |
| **Dev Cold (`SEED0001–0009`)** | `cold_v155_seed0009` | `v155` | `10` (A4) | `16,848` | `91/92` (98.9%) | `4.7x` Best Hand jump over `v148_clean` (`3,564`) on `SEED0009` |
| **Turn-0 `BENCHMRK` (Full)** | `bench26_v30` / `bench147_v157e` | `v30` / `v157e` | **`11`** (A5 / A4) | `15,075` / `5,120` | `81/82` (98.8%) | Tied all-time full Turn-0 `BENCHMRK` blinds record on NoPE stack (`v157e`) |
| **Turn-0 `BENCHMRK` (Full)** | `bench33_combined_v37` | `combined_v37` | `7` (A5) | **`33,048`** | — | All-time full Turn-0 `BENCHMRK` Best Hand record |
| **Forked `BENCHMRK` (`forkA6`)** | `bench65_combined_v69c_forkA6` | `combined_v69c` | `15` (A7) | **`294,455`** | `73/78` | All-time single-hand score peak (`294,455` chips!) |
| **Forked `BENCHMRK` (`forkA7`)** | `bench142_v152a_forkA7` | `v152a` | `18` (A8 Boss) | `180,579` | `68/73` | First clean NoPE attention run reaching Ante 8 Boss Cerulean Bell from A7 fork |
| **Forked `BENCHMRK` (`forkA8`)** | **`bench149_v158a_forkA8`** | **`v158a_clean_6head`** | **`18`** (A8 Boss) | **`159,671`** | `27/30` (0 forfeits!) | **Zero-forfeit Cerulean Bell (`3/3` single-retry `H0`/`H1` recoveries, `0` stray `'open'`, `196 tok/s`)**; lost cleanly (`12,456/100k`) post-Ox on `$5->$16` cash |
| **Micro-Fork (`T198` Bell only)** | `bell_v144_forkT198` | `combined_v144` | `19` (A9, `won_ante8=True`) | `118,017` | `17/17` (100%) | Narrow micro-fork proof that Ante 8 Cerulean Bell `100,000` is clearable under 0-SGD WSP |

### 7.4 Five Honest Open Failure Modes & Exact Next Fixes (Ready for Next Session / 35B)
1. **`L23 H1` `+0.44` Zero-Error Combat Residual (`SEED0012 T009/T020`, `SEED0011 T017`):** Even after 140× whitening `' discard'` against `LEGAL TOOLS: discard(cards`, a `+0.44` residual toward `play` flipped tight early-Ante `discard -> play` decisions on identical hands (costing 5 blinds on unseen `SEED0012`). **Fix (Law 1):** Never rely on `dg=0` single-token whitening for `H1`! Program a single **`L19` `ERROR: Invalid action` carrier** (`c_err`) that opens `L23 H0`, `L23 H1`, and shop retry heads ONLY when `ERROR:` is actually present in the observation (`0.000` zero-error residual!).
2. **Pack `[0]` Primacy Ceiling (`SEED0011 T029 & T046`):** Opening 3 boosters on unseen `SEED0011` lifted `best_hand` `1.79x`, yet Qwen picked `[0] Mars` (4oK, `p:0`) twice instead of `[1] Earth` (Full House) or `[3] Uranus` (Two Pair). **Fix:** Combine `G2` clamper balancing with a dedicated pack-index selection head (or move to `35B`, where base hand-level matching is already sharp).
3. **`L23 H4` Shop Priority vs. High-Value Swap + `$3x` / Single-Booster Gaps (`SEED0011 T045`, `SEED0010 T035`, `bench148 T169`):** At `$56`, `H4` (`+32.5`) overrode a `Baron` Joker swap; conversely, `L19 H7`'s `c_cash` signal dips slightly on tens-digit `3` (`$30`, `$37`) and single-booster `open_booster[0]`. **Fix:** Calibrate `L19 H7` across every tens digit (`2, 3, 4, 5, 6, 7+`) and damp `H4` whenever a top-tier `XMult`/scaling Joker is affordable (`O_OST` balanced below swap intent).
4. **`L23 H2` Shop `Plan=use` Swap-Collision Entropy (`g158_eag_s9_t82_Vou_56`):** When a swap-worthy shop Joker collides with `use_consumable[0]`, `H2` can produce high-entropy `Plan=useConsumable[0]... -> Act=sell_card(jokers,0)`. **Fix:** Gate `H2` off on `SWAP_BUY` shop states via `-3.5 * k_swap` in `dW_g2`.
5. **Shared Unaffordable Shop-Card Retry Forfeit (`SEED0013 T023–T025`, BOTH `v148_clean` & `v158a`):** At `$9`, `buy_card[0]` (`$6 The Idol`) was legal while `buy_card[1]` (`$10 Brainstorm`) was not; BOTH checkpoints looped 3× on `buy_card[1]` despite `ERROR: Invalid action (buy_card(1) not legal)` and forfeited. **Fix:** The exact same **`L19` `c_err` carrier** from #1 feeding a shop `ERROR: buy_card -> pass/buy_other` recovery head eliminates this forfeit class permanently across all seeds!

---

## Addendum v2.1 (2026-12-21): `v159e_cerr_h1.pt` — First `L19 H0` Universal `c_err` Carrier & Unseen `SEED0012` Breakthrough (`2 -> 8` Blinds, `BH = 14,175`)

Archived at `checkpoints/mechinterp_guess_check/v159e_cerr_h1.pt` (also promoted to `candidate_latest.pt`, `n_mod=16`, `frob=11.9650`; trained strictly on dev `SEED0005`/`SEED0009` + 4 non-test English prompts, ZERO `BENCHMRK` and ZERO `SEED0010–0013` leakage!).

### What Changed (`v158a` -> `v159e_cerr_h1`)
1. **NEW `L19 H0` (`KV0`, disjoint from `L19 H7` `c_cash` on `KV1`):** Universal `ERROR: Invalid action` carrier **`c_err`** (`|c_err @ c_cash| = 2.10e-9`, keying on `' Invalid'`). Live GPU calibration at `L23` input: **`+3.74` to `+8.15`** across held-out combat & shop errors vs **`-0.13` to `+0.24`** on normal turns and English (`-0.014`).
2. **UPGRADED `L23 H1` (`KV0`, `engine rejected discard:` -> `play`):** Added `c_err`-gated `dW_g1` (`g=0.002` on normal turns, `g=0.999` on real discard errors). Crushed `L23 H1`'s zero-error combat residual from `+0.44` down to **exact `+0.000`** on held-out `b140_noErr` while preserving `b144_bell_t209` (`play_hand STEPPED_OK`) and `2/2` English (`' Paris' +8.562`, `' pass' - ' open' = +8.375`).

### Two New Hard-Won Architecture Discoveries
- **Discovery A (`L23 H3` Is a Load-Bearing Pretrained `blind_select` Head):** Attempting to install shop `buy_card`-error recovery onto `L23 H3` broke `S: Pass | Plan=Pass` formatting on `SEED0012 T00`; a 3-way ablation (`v158a` vs `+L19 H0` vs `+L19 H0 + L23 H1`) proved `L19 H0` and `L23 H1` were 100% spotless and `L23 H3` alone caused the derail. **Rule:** Leave `L23 H3` untouched; use free **`L23 H6`** (`KV1`) for any future shop error-recovery head!
- **Discovery B (Never Key NoPE Heads on Generic Punctuation Like `'('`):** Keying a shop error head on `'('` collided with tag parentheses (`Polychrome Tag (...)`). Keying on `' Invalid'` inside `"ERROR: Invalid action"` cut output norm `3.60 -> 0.98` with zero non-error collisions.

### Verified Strictly Unseen Jump on `SEED0012` (`cold_v159e_seed0012.txt`, 100% Read Verbatim)
- **`v148_clean` (Baseline):** A3 Big, **`7` blinds**, `BH = 2,106`, `56/56` (100%), `0` boosters opened.
- **`v158a_clean_6head`:** A1 Boss The Head, **`2` blinds**, `BH = 308`, `25/25` (100%), `0` boosters opened (killed by `L23 H1` `+0.44` residual).
- **`v159e_cerr_h1`:** **A4 Big (`7,277 / 7,500`), `8` blinds (`+6` over `v158a`, beats `v148_clean`!), `BH = 14,175` (`6.73x` baseline, `46x` `v158a`, 2× new all-time unseen Best Hand record!), `81/81` (`100.0%`) legal, `0` forfeits, `8` boosters opened!**
  - Zero-shot synergy highlights verified verbatim: double-skipped A1 for `Polychrome Tag` (`Polychrome Walkie Talkie`) + `Investment Tag` (`+$25`), fired `L23 H2` (`use_consumable[0]` `Mercury` at `T010`), swapped `Half Joker -> Blueprint` (`T037–T038`), reordered `Blueprint` left of `Polychrome Walkie Talkie` (`T056`), opened `8` boosters via `L19H7->L23H4` (adding `10C` + `Mars` Lv2 4oK), and one-shot A3 Boss `The Needle` (`2,000`, 1 hand) with a **`14,175`-chip Four of a Kind of 10s** (`T058`).
- **Exact Next 10-Min Follow-Up:** Move the already-verified `' Invalid'`-keyed `buy_card`-error recovery head onto free **`L23 H6`** (`KV1`, NOT `H3`!) and finish running `v159` on `SEED0010`, `SEED0011`, and `SEED0013` (to confirm `SEED0013` escapes its A2 shop forfeit!).


---

## Addendum v2.2 (2026-12-21): `c161_2b` Broad Cognitive-Lever Ablation (2B Compressed Scratchpad vs. 35B Native `<think>`)

After completing `v159e_cerr_h1.pt` across all 4 strictly unseen cold seeds (`SEED0010–0013`: **`28` blinds / `7.00/seed`, `98.7%` legal, mean BH `5,951` = `2.30x` `v148_clean`'s `27` blinds / `2,582` BH**), we ran a clean 0-SGD replication of 35B's `c161_cognitive_levers` ablation (`focus_precision`, `strategic_ambition`, `creative_synergy`, `calm_optimism`, plus matched-norm `random_control`) across **`L12..L21` `mlp.down_proj`** (below `L23` NoPE heads, projected orthogonal to `U_eng`, mutually Gram-Schmidt orthogonalized, **zero Balatro text in persona prompts**, exact 1:1 dose match `add_frob = 0.1101`, `rel_dh = 1.47%`/layer vs. 35B's `0.1096`).

| Arm (`add_frob = 0.1101`) | `S10` | `S11` | `S12` | `S13` | **Total Blinds** | **Legality (Forfeits)** | **Mean BH** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`v159e` Baseline** (`0.000`) | `5` | `11` | `8` | `4` | **`28` (`7.00`)** | **`235/238` (`98.7%`, `1/4` F)** | **`5,951`** |
| **`random_control`** (`0.1101`) | `5` | `11` | `8` | `4` | **`28` (`7.00`)** | **`221/224` (`98.7%`, `1/4` F)** | `3,037` |
| **`creative_synergy`** | `6` | `6` (F) | `9` | `4` (F) | **`25` (`6.25`)** | `208/215` (`96.7%`, `2/4` F) | `3,543` |
| **`focus_precision`** | `7` | `6` (F) | `7` | `4` (F) | **`24` (`6.00`)** | `182/188` (`96.8%`, `2/4` F) | `2,482` |
| **`calm_optimism`** | `7` | `0` (F) | **`11`** | `4` (F) | **`22` (`5.50`)** | `195/201` (`97.0%`, `2/4` F) | `3,797` |
| **`strategic_ambition`** | `4` | `11` | `0` (F) | `4` (F) | **`19` (`4.75`)** | `143/149` (`96.0%`, `2/4` F) | `1,796` |

### Core Engineering Law for Broad Cognitive / Temperament Steering
- **Pure-English steering IS causally real even at 2B:** Matched-norm `random_control` stayed 100% action-identical on 3/4 seeds (`157/157` turns) and tied `28 == 28` blinds (`1/4` F), whereas all 4 pure-English levers triggered distinct, coherent strategic shifts — including `calm_optimism` crushing non-forfeit seeds `S10 + S12` **`18` vs. `13` blinds (`+38.5%`, `172/172 = 100%` legal, `11,655` `Blackboard` Flush)** and `creative_synergy` legally double-skipping Ante 1 on `S12` (`9` blinds, `98/99`).
- **Why 35B (`<think>`) gained `+14.6%` (`48 -> 55`) while 2B lost in aggregate (`25/24/22/19 < 28`):** Every aggregate drop on 2B came from bolder strategic intent stepping onto an under-trained tool rail (`Plan=skip` -> `blind_select` unknown-tool forfeit costing `-11` on `calm` S11 and `-8` on `ambition` S12; `Arcana Pack` missing `"targets"` costing `-5` on `focus` and `creative` S11).
- **Rule:** On models with wide native `<think>` + full tool-schema coverage (like 35B RL champions), 0-SGD cognitive levers (`L_mid..L_late` orthogonal to `U_eng`) give free aggregate boosts. On tightly compressed SFT scratchpads (like 2B Rung3), close every rare-tool legality hole (`skip_blind`, `Arcana targets`, `buy_card` error recovery) **before** applying broad temperament levers!
