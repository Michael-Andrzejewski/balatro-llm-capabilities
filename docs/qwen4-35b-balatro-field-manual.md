# Field Manual: Making `Qwen/Qwen4-35B-A3B` Strong at Balatro (<60 Minutes on Colab G4)

*Version 2.0 (2026-12-20). Synthesized from our `Qwen/Qwen3.6-35B-A3B` Balatro campaign (Cycles `1–147`), `Qwen/Qwen3.5-2B` guess-and-check WSP (`v01–v134`), the 1-hour Colab L4 sprint, `Qwen3.5-2B` RL/CF-DPO (`v3–v6`), and Dec 2026 mechanistic interpretability findings. Designed as a single self-contained, 100% LLM-native playbook (WSP + SFT/RFT + RL + native steering/distillation) for a fresh `Qwen4-35B-A3B` run on a single Colab G4 (`RTX PRO 6000 Blackwell`, `95 GB` VRAM, `177 GB` RAM, `162 GB` NVMe).*

---

## Core Paradigm Shift (Why We Interleave WSP, SFT/RFT, and RL)

Our Dec 11–20 experiments proved that **0-SGD Weight-Space Programming (WSP)**, **Supervised / Rejection Fine-Tuning (SFT/RFT)**, and **Reinforcement Learning (RL)** solve mechanically different bottlenecks on hybrid MoE models. Running any single method alone stalls; interleaving them multiplies every GPU-second:

- **What pure 0-SGD WSP does best (and where it hits a wall):**
  - On `Qwen3.5-2B`, WSP looked like a solo rocket (`A2 -> A5` in 1 hour with `frob=0.27`, reaching Ante 8 `Cerulean Bell` at `49,302/100k`) largely because it started on top of `rung3_tm_v2_wsp_a60` (~9,000 rows of KL-anchored token-mixer SFT providing the scratchpad, `<tool_call>` syntax, and Rung 1–3 poker primitives).
  - On **stock `Qwen3.6-35B-A3B`** (zero prior SFT), pure 0-SGD WSP delivered massive zero-gradient lifts: `0/14 -> 14/14` `<think>` closing (`L39_E107`), `0/4 -> 4/4` SB1 clears (`c131`, `9` blinds across 4 seeds), and `c113` Ante 3 (`b=6`, `best=1,740`, `ENG_LEAK=False`). **However, it stalled at an Ante 2–3 wall** (`3/4` seeds still dying to forfeits, and hand-built per-layer heads interfering past ~3 heads).
- **What micro-SFT/RFT does best (and what broke without mechinterp):**
  - Just **48 steps (~2.7 minutes on G4)** of surgical Micro-SFT (`c137`) coordinated `L16..L39` across layers, beating pure 0-SGD (`11` vs `9` blinds on 4 seeds, `28/38` Gyms, `STRAT 8/8`), and `c142–c145` drove live forfeits to **`0/4` (`0%`)**.
  - Left unchecked, gradients hit three traps that mechinterp caught immediately: (1) **60% multilingual/URL router noise** (`9/15` top `mlp.gate` rows moved by SFT in `c137`), (2) **`ATTN_O` double-`skip_blind` sabotage** (`c141`: `31/38` Gyms yet `0/4` live blinds), and (3) **"CoT lobotomy"** (`c143`/`c145_raw`: imitating short Python-summarized `<think>` templates wrecked live suit/rank scanning).
- **How 0-SGD mechinterp surgery multiplies SFT/RL:**
  - Dropping `ATTN_O` in 0-SGD (`c142`) jumped `0 -> 6` blinds and `0/4` forfeits (`VAL01 A2 b=5`).
  - Applying **`P_eng` + Rank-2 SVD + `1.30x` norm compensation** on `c145` stripped template memorization and jumped best hand **7.4x (`171 -> 1,260`)** and `b=1 -> A2 b=3` with zero extra gradient steps.
- **What RL does best:**
  - SFT/RFT hits an imitation ceiling. Long-horizon Balatro credit assignment (`$25` interest discipline vs. rerolling, `xMult` pivots, Joker ordering, Boss Blind prep, Ante 5–8 scaling) requires **within-phase Counterfactual Shop-Rollback DPO** (which beat `Ambition` teacher on `Qwen3.5-2B`, `30% -> 34.0%` cold, `39.4%` across 480 seeds) plus **clean MoE Dr. GRPO** with R3 routing parity and zero KL on constant-reward groups.

**Resulting Architecture:** `Env Hygiene + Tier-0/1 0-SGD WSP Floor -> Native-CoT Best-of-K Self-Play RFT -> Mechinterp X-Ray & SVD Denoising -> Within-Phase CF-DPO + Clean MoE Dr. GRPO -> Final 0-SGD Surgical Polish`.

---

## 0. Ground Rules & Evaluation Integrity

1. **Strictly 100% LLM-Native Learning:** Only `Qwen4-35B-A3B` weights, native `<think>` self-play trajectories, WSP, SFT/RFT, RL, and LLM-native steering/distillation. Zero external rulebots, zero `Ambition` teacher bot, zero `preview_play()` / `TOP PLAYS (exact)` calculators, zero `LogitsProcessor`, zero hidden search or forced prefixes at eval time.
2. **Human-Equivalent Environment (`HumanBalatroEnv` on `jackdaw` v1.3.0):**
   - Exclusively reads `game.player_view(episode_key)` using `Legality.VANILLA`, `invalid_action_mode="retry_then_forfeit"`, `auto_advance_cashout=True`, `endless=True`, `max_turns=450` (prevents legitimate Ante 7–8 Pair/High-Card wins from truncating at 250).
   - **Permitted human-equivalent observation fixes (no computed strategy):**
     - Apply `_TOOLTIP_OVERRIDES` fixing `jackdaw 1.3.0`'s corrupted/blank `centers.json["effect"]` strings (`The Fool`, `Acrobat`, `The Duo`, `Strength`, `Wheel of Fortune`, `High Priestess`, `Baron`, `Photograph`, `Hanging Chad`, plus exact consumable `targets` counts).
     - Render all 28 Boss Blind rules, live Joker `ability.extra` counters (`now:+18M`, `now:x2.5M`), pack `picks_left`, `LastUsedTarot/Planet`, and Cerulean Bell's forced-card marker.
     - Append a **compact Recency Footer (`<40` tokens right before generation)** echoing `HUD + BOSS + JOKERS + LEGAL` (pure layout ordering to counter GDN decay and QSA eviction).
     - Never write invalid alias hints (e.g., always `swap_joker`, never `move_joker`; Qwen obeys syntax literally).
3. **Never Overwrite Base Weights:** Keep stock checkpoints immutable. Store every WSP edit and LoRA delta as standalone FP32/BF16 `.pt` artifacts with full provenance manifests. Merge **out-of-place in FP32 -> cast once to BF16** (never accumulate repeated in-place BF16 edits).
4. **Strict Three-Way Seed Quarantine:**
   - `TRAIN_SEEDS` (`TRN001..TRN200`): all self-play rollouts, RFT, DPO, GRPO, and WSP snapshot harvesting.
   - `VAL_SEEDS` (`VAL01..VAL16` + `BENCHMRK`): monotonic champion ratcheting during the 60-minute run. Never tune solely on `BENCHMRK` (single-seed `c26` scored Ante 6 on `BENCHMRK` and `0/4` blinds cold) and never promote based on static 1-turn Gyms alone (`c141` hit `31/38` Gyms and `0/4` live blinds).
   - `TEST_SEEDS` (20–32 untouched cold seeds): opened **only once** at Minute 55 from Turn 0 with unconstrained greedy decoding (`do_sample=False`).
5. **Mandatory 4-Part Joint Kill Gate (Every Promoted Milestone):**
   1. Strict improvement on cold `VAL_SEEDS` multi-seed blinds / Ante-8 win rate.
   2. High live legality (`>= 98%`, pushing toward `0%` forfeits).
   3. Quarantined `english_gate_64` (`KL_vs_stock < 0.01`, `PPL_ratio <= 1.02x`, `ENG_LEAK=False` in both `off` and `low` thinking modes).
   4. CoT-action faithfulness spot check (verify `<tool_call>` matches `<think>` conclusion, catching KL dissociation).

---

## 1. Five Load-Bearing `Qwen4-35B-A3B` Architecture Deltas (vs. `Qwen3.6-35B-A3B`)

`Qwen/Qwen4-35B-A3B` keeps the 40-layer `3:1` hybrid MoE core (`hidden_size=2048`, `256` routed experts `top_k=8` `moe_intermediate_size=512`, `1` shared expert `intermediate=512`, `vocab_size=248320`), **but introduces five architectural changes that directly break `Qwen3.6` tooling if ignored**:

| Component | `Qwen3.6-35B-A3B` | `Qwen4-35B-A3B` | Mandatory Adaptation |
| :--- | :--- | :--- | :--- |
| **1. Residual Stream** | Single `[B,S,2048]` stream + final `(1+gamma)` RMSNorm | **4-Stream Low-Rank Hyper-Connections (`hc_count=4, hc_lowrank=256`, ~343M params)**: `[B,S,4,2048]`, grouped zero-centered `hc_norm [8192]`, dynamic mixer (`8192->256->/4->SiLU->256->8192->sigmoid`), `block_inject` (`2*sigmoid(block_inject(h_n)/4)`), and terminal **`hyper_connection_mixer (4->1)` straight into `lm_head`** (no standard single `model.norm`) | **Old `u_exact` formula is invalid!** Compute exact `u_exact` at any sublayer output via **1-step autograd VJP** (`torch.autograd.grad(logit, y_sublayer)`), which is exact through `block_inject` + `4->1` collapse. Keep `hc_norm`, `block_inject`, and `hyper_connection_mixer` **strictly frozen in BF16/FP32** (never LoRA or quantize them, or the 4 lanes collapse into 1). |
| **2. PLE / Engram Table** | None | **~20.5B Per-Layer N-gram Embedding table** (`per_layer_token_embd` / `ple` at Layer 1–2 + depthwise `conv1d` `k=4, d=3`): **~41 GB in BF16** / **~20.5 GB in FP8** (`113.7 GB` BF16 / `60.2 GB` FP8 total on disk) | **#1 G4 OOM & Disk Trap!** Colab G4 has **`95 GB` VRAM, `177 GB` RAM, `162 GB` NVMe**. Never download both BF16+FP8 (`174 GB > 162 GB`!). Download **one checkpoint** (BF16 skipping `model.visual.*`, ~`110 GB`, or FP8 `60.2 GB`) and **offload PLE to host CPU RAM** (sparse ~16-row gather/token is fast on CPU). Freeze PLE completely. |
| **3. Sparse Attention (`QSA`)** | 10 Full GQA layers (`L3,7..39`) | 10 **Qwen Sparse Attention (`QSA`)** layers (`16` Q / `2` KV heads) with `index_qk_proj [2048->640]` pooling 4 tokens/block and selecting top 512 blocks (**`indexer_budget = 2048` tokens**) | Keep total `prompt + <think>` **`<= 2,048` tokens** (with ~700t prompt, cap `<think>` `<= 900–1,024` tokens) so QSA stays dense across the full board and never evicts `JOKERS`/`BOSS` context. Freeze `index_qk_proj`. |
| **4. Native Thinking & MTP** | Always-verbose `<think>` (`0/14` closed at 640t); no native drafter | **Native `reasoning_effort` (`"off"`, `"low"`, `"high"`, `"xhigh"`)** + **native 2B Multi-Token Prediction (MTP) head** | Test **`reasoning_effort="low"`** at Minute 3. If `"low"` already closes `</think>` cleanly in 120–350 tokens, skip the entire anti-rambling WSP cycle. Use **vLLM + MTP (`num_speculative_tokens=3`)** for rollouts (~`2,500–4,000` agg tok/s at `B=32–64`, **5x–7x faster** than custom PyTorch kernels). |
| **5. Interpretability Atlas** | Goodfire 10.5M-pole Qwen3.6 Neuron Atlas | **No public Goodfire Neuron Atlas for Qwen4 yet** (Qwen3.6 `(L, E)` IDs do not transfer) | Use **Zero-Atlas Automated Router Profiling** (Min 6, 60s) + **Gradient-X-Ray Behavioral Filtering** after Micro-SFT (Min 28, 60s) + **Zero-Sample `Circuit G2` Clamper Scan** (30s). |

### Mandatory Minute-0 Verification Checklist (Items Not Yet Tested Directly on Qwen4 Weights)
Run a 30-second probe script before starting the clock to confirm:
1. Exact HuggingFace class & parameter prefixes inside `Qwen4MoeForCausalLM` (`model.layers.{i}.linear_attn.*`, `self_attn.*`, `mlp.shared_expert.*`, `mlp.gate.weight`, `mlp_hyper_connection.*`, `ple.*`, final `hyper_connection_mixer`).
2. `PLE` successfully maps to CPU RAM while the 35B backbone loads cleanly into G4 VRAM (~`73 GB` BF16 / ~`40 GB` FP8).
3. VJP `u_exact` matches finite-difference logit shift `f(y + eps * v) - f(y)` on `L39.mlp.shared_expert.down_proj` to `< 1e-3`.
4. `reasoning_effort="low"` chat-template kwarg behavior (`enable_thinking` vs `reasoning_effort`) and baseline `<think>` closing rate.
5. `vLLM` supports `sleep(level=2)` + out-of-place `load_weights()` delta sync on `Qwen4-35B-A3B` (if not, fall back to a clean ~15–20s NVMe reload between phases; never use unverified dynamic `enable_lora=True` on GDN).

---

## 2. Two-Engine Colab G4 Architecture (Zero Custom Kernel Dev)

Do **not** spend 20 minutes of the 1-hour budget writing custom Blackwell Triton MoE/HyperConnection kernels. Split work across two engines sharing **one local NVMe BF16 checkpoint** (`/content/hf_cache`, skipping `model.visual.*` during download so disk stays `~110 GB / 162 GB`):

### Engine 1: Rollouts, Self-Play & Cold Eval (`vLLM` + Online FP8 + Native MTP)
- **Role:** Fast batched `jackdaw` rollouts (`B=32–64`), counterfactual shop retries, and 16–32 seed cold evaluations.
- **Footprint & Speed:** `~42–55 GB` VRAM (PLE on CPU RAM), **`~330–500 tok/s` single-stream and `~2,500–4,000 agg tok/s` batched** (`10–15` turns/sec -> 64 full episodes in ~2–4 minutes!).
- **Recommended `vLLM` Flags (verify `sleep_mode` + online FP8 on Minute 0):**
  ```bash
  export VLLM_USE_RUST_FRONTEND=1
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  # In-process or local server with PLE on host RAM:
  # quantization="fp8", kv_cache_dtype="nvfp4" (or "fp8" / "auto" if NVFP4 hurts GDN/QSA parity),
  # attention_config={"indexer_kv_dtype": "fp8"},
  # max_model_len=2048, enable_sleep_mode=True,
  # speculative_config={"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": True}
  ```
- **Weight-Sync Law (`vllm#49354`):** Never assume dynamic `enable_lora=True` works on fused GDN projections without a 5-second non-noop logit check. Merge edits **out-of-place in FP32 -> cast to BF16** and push via `load_weights()` (or save merged delta tensors and reload in ~15s), asserting non-zero logit shift on a test prompt.

### Engine 2: Microscope, 0-SGD WSP & BF16 Micro-SFT / RL (`transformers` `Qwen4MoeForCausalLM`)
- **Role:** 1-pass activation capture, VJP `u_exact`, `U_eng` nullspace cache, router profiling, and 2–4 minute BF16 LoRA SFT/DPO/GRPO steps. Never runs full multi-turn episodes.
- **VRAM Math on 95 GB G4:**
  - Core 35B backbone in BF16 (`~73 GB`) + `PLE` frozen on CPU RAM (`0 GB` VRAM) + non-reentrant activation checkpointing + **completion-only `lm_head` slicing** (vocab `248,320`: call backbone, slice `last_hidden_state` strictly to completion tokens *before* `lm_head`, then fused `liger-kernel` / `-F.cross_entropy`) + chunked KL (`chunk_tokens=512`) -> **`~78–84 GB / 95 GB` peak VRAM**.
  - **Training speed (verified on G4 Blackwell):** `~2.0–2.5s` per gradient-accumulated step -> **60–100 steps finish in 2.5–4.0 minutes**.
- **Blackwell (`sm_120`) & Colab Runtime Hygiene:**
  - Set `USE_TORCHVISION=0` and `sys.modules["torchvision"] = None` (avoids Colab's `torchvision::nms` ABI crash).
  - Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for Engine 2 training, and `False` if using CUDAGraphs in Engine 1 (prevents `CUDACachingAllocator` internal assert).
  - Never source-compile `causal-conv1d` or `flash-attn` in Cell 1 (RAM spike + VM disconnect); install pure-Triton `flash-linear-attention` with `--no-deps` and `--only-binary=:all:` wheels only.
  - Always call `gc.collect(); torch.cuda.empty_cache()` *after* exiting `except` blocks (traceback frames pin VRAM tensors).
  - Never apply WSP or LoRA edits to quantized FP8/NVFP4 tensors (adds ~`2x` quantization noise, Inkling 2 Mini finding); keep all editable target tensors in native BF16.

---

## 3. Compute Allocation & Exact Module Target Map

### 60-Minute Time & GPU Budget (Clock Starts After NVMe Download)

| Phase | Clock Window | Share of Time / GPU FLOPs | Primary Method | Goal |
| :--- | :---: | :---: | :--- | :--- |
| **0. Boot & Cold Baseline** | Min `00–06` | `10%` / `~5%` | Probe + vLLM eval | Verify Qwen4 layout/VJP/`reasoning_effort="low"`, cache `U_eng`, baseline `16` `VAL_SEEDS` + `english_gate_64`. |
| **1. Tier-0 & Tier-1 WSP Floor** | Min `06–14` | `13%` / `~3%` | **0-SGD WSP** | Zero-sample `G2` clamper fix, Zero-Atlas router profiling, `L39_E_cold` loop/legality guards -> `>=97%` legal, `0%` trunc. |
| **2. Stage A: Native-CoT Self-Play RFT** | Min `14–28` | `23%` / `~35%` | **SFT / RFT** (native `<think>`) | 64-seed vLLM self-play (incl. `high -> low` hard forks) -> 80–120 step KL-anchored BF16 LoRA -> coordinated substrate, `0%` forfeits. |
| **3. Mechinterp Dissection #1 & Denoising** | Min `28–33` | `8%` / `~2%` | **0-SGD Mechinterp** | Gradient X-Ray `mlp.gate` (strip ~60% noise rows!), `ATTN_O` sanity check, `P_eng` + SVD energy denoise + `1.20–1.30x` amp -> clean $\pi_{\text{ref}}$. |
| **4. Stage B: On-Policy RL (2 Rounds)** | Min `33–50` | `28%` / `~48%` | **RL** (CF-DPO + Dr. GRPO) | **R1:** Within-phase Counterfactual Shop-Rollback DPO (macro economy/pivots). **R2:** Clean MoE Dr. GRPO on hard combat/Boss forks (R3 parity, no std-div, zero KL on constant groups). Optional anchor-stabilized soup / MOPD. |
| **5. Surgical Polish & Cold Gate** | Min `50–60` | `17%` / `~7%` | **0-SGD WSP** + Eval | `<= 3` probe-gated & 4-corner surgical fixes (plus optional `header_steer` dial), Pos-Exact De-Bleeding, then **20–32 untouched `TEST_SEEDS`** + `english_gate_64` + `unassign`. |

### Exact Module Freeze & Target Map on `Qwen4-35B-A3B`

1. **ALWAYS FROZEN (Never LoRA, Never WSP):**
   - `PLE` (`per_layer_token_embd` / `ple.*`), `embed_tokens`, `lm_head`
   - Hyper-Connections: `hc_norm`, `block_inject`, `hyper_connection_mixer`
   - Recurrence & Indexer gates: GDN `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`; QSA `index_qk_proj`
   - Early perception layers `L00..L11` (protects card/token tracking and keeps English KL minimal)
   - **`self_attn.o_proj`** during SFT/RL (keep frozen or `0.15x` LR + immediate Phase-3 drop check, since `ATTN_O` triggered `c141`'s double-`skip_blind` collapse!)
2. **SFT / RFT TARGETS (Stage A, `L12..L39`):**
   - `mlp.shared_expert.down_proj` (`r=8, alpha=16, lr=2e-4`; add `gate_proj/up_proj` only if underfitting)
   - GDN token-mixers: `linear_attn.{in_proj_qkv, in_proj_z, out_proj}` (`r=8, alpha=16, lr=1e-4` = `0.5x` LR) — standard 7-module LoRA leaves 75% of attention layers untouched!
   - `linear_attn.dt_bias` scalars unfrozen directly (no LoRA) — fixes GDN's primacy/recency decay over long prompts (EMNLP 2026 finding)
   - `mlp.gate.weight` (`L5..L39`, tiny `lr=1.5e-5`) strictly as a Stage-A **Gradient X-Ray**, then pruned to verified Balatro/Math/Econ rows in Phase 3
3. **RL TARGETS (Stage B, Layer-Gated Strictly to Mid-Late `L16..L36`):**
   - Same module families as Stage A (`shared_expert` + GDN `qkv/z/out_proj` + `dt_bias` + **Phase-3 Masked `mlp.gate` rows only**), strictly freezing `L00..L15` (parsing) and `L37..L39` (tool syntax/schema).
4. **0-SGD WSP TARGETS (Strict Zero-Hydra Priority Order):**
   - **Priority 1:** `L39.mlp.shared_expert.down_proj` (100% token coverage, zero downstream sublayers -> 0% Hydra damping). Use for Tier-0 (`G1`, `G2`) and global legality edits.
   - **Priority 2:** **Cold `L39` Routed Expert (`L39_E_cold`, `0%` English hit rate)** — 512 disjoint SwiGLU rule neurons with literally `0.000` English collateral. Use for nonlinear decision gates (`</think>` commit, loop-breaks, hard illegal bans).
   - **Priority 3:** **Phase-Conditional `mlp.gate.weight` (`L5..L35` in `P_eng`)** — separate `combat vs (shop + eng)` and `shop vs (combat + eng)` to prevent top-8 slot displacement (`c135`).
   - **Priority 4 (Mid-layer `L < 39` only when `L39` cos `> 0.98` or attention-routing amplification is needed):** Always apply **`RARE` router-nullspace projection** (orthogonalize residual update against downstream `mlp.gate.weight` rows) so mid-layer edits cannot perturb MoE routing on unrelated tokens.

---

## 4. Qwen4-Native WSP & Training Reference Math (Copy-Ready Rules)

### A. Exact Linear Logit Functional on Qwen4 4-Stream Hyper-Connections (VJP Rule)
Because `L39.mlp` output $y_{39} \in \mathbb{R}^{2048}$ flows through `block_inject` into 4 streams and then through `hyper_connection_mixer (4->1)` into `lm_head`, replace the old Qwen3.5 `(1 + gamma)` formula with a 5 ms reverse-mode VJP at the decision position `dec_pos`:

```python
# Capture y_sublayer = L39.mlp.shared_expert.down_proj output (requires_grad=True) at dec_pos:
def qwen4_u_exact(logits_dec: torch.Tensor, y_sublayer: torch.Tensor, token_id: int) -> torch.Tensor:
    # Exact first-order sensitivity d(logit[token_id]) / d(y_sublayer) through block_inject + hc_mixer + lm_head
    (u,) = torch.autograd.grad(logits_dec[token_id], y_sublayer, retain_graph=True)
    return u.detach().float()  # [2048]
```
Verify once at Minute 0 that `(logits_perturbed[tid] - logits_base[tid]) / (eps * (u @ d_y))` is within `1.000 ± 0.002`.

### B. Pure-Positive Gram-Schmidt & Orthogonal Negative Action Ban
Never push a bilateral contrast `u[A] - u[B]` if token `B` participates in other decisions (`B vs C`), because that mathematically injects `-0.5` bleed onto `B - C`. Instead:
- **Pure-Positive Push (`+A` orthogonal to rivals `{B, C, ...}`):**
  ```python
  W_prot = torch.stack([u_tok(t) for t in prot_toks], dim=1)     # [2048, K]
  Q, _ = torch.linalg.qr(W_prot, mode="reduced")
  v_raw = u_tgt - Q @ (Q.T @ u_tgt)
  v_per_logit = v_raw / torch.dot(v_raw, u_tgt)                  # dot(v, u_tgt)=+1.0, dot(v, u_prot)=0.0
  assert (v_raw.norm() / u_tgt.norm()).item() <= 1.5, "Collinear token in PROT (check leading-space BPE twins!)"
  ```
- **Orthogonal Negative Action Ban (`-y_bad`, leaving all legal moves `0.0000`):** Same projection with `u_tgt = -u_tok(y_bad)` and `prot_toks = legal_alternatives`.
- **Leading-Space BPE Twin Law:** Never place leading-space English twins (`' open'`, `cos ~ 0.85` to `'open'`) inside `prot_toks` (inflates `||v||` `~1.85x` and explodes `frob`). Protect English via full-span non-decision rows (`english_gate`, `cap=64, w=40.0`) instead. Do orthogonalize against **case/continuation twins** (`' Use'`, `'_consum'`) if they collide (`cos ~ 0.65`).
- **Exact BPE Boundary Rule:** Always capture activations using exact autoregressive token IDs (`probe_append_toks="tok1|tok2"`), never re-tokenized concatenated strings (`Plan=pick` can tokenize as `'=p'+'ick'` vs live `'='+'pick'`, a 5-logit mismatch!).

### C. Dual-Gram FP64 `Joint-K_0` Solver inside `P_eng`
Build `U_eng[name]` once at Minute 0 from 64–72 neutral English passages (~1,600 tokens, skipping token `0` sink, keeping singular vectors up to cumulative variance `tau_eng = 0.92`, capped at `0.50 * d_in`). Define `P_eng(X) = X - (X @ U_eng) @ U_eng.T`.
Solve **directly inside `P_eng`** (never English-only `P_null`, and never post-hoc uncompensated `P_eng`):

$$\min_{\Delta W \, P_{\text{eng}} = \Delta W} \; \sum_{i=1}^M \lambda_{\text{pos}} w_i \|\Delta W k_i - r_i\|_2^2 + \sum_{j=1}^N \frac{\lambda_{\text{neg}} w_j}{\sum w} \|\Delta W k_{\text{neg}, j}\|_2^2 + \frac{\lambda_{\text{nd}}}{Q} \sum_{q=1}^Q \|\Delta W k_{\text{nd}, q}\|_2^2 + \lambda_{\text{ridge}} \|\Delta W\|_F^2$$

- **Battle-tested defaults:** `lam_pos = 16.0`, `lam_neg = 400.0` (never `>= 900`, which hurts OOS transfer), `lam_nondec = 20–35` (`24–64` rows/snapshot), `lam_ridge = 2.0–12.0`, OOS attenuation sizing `s = (-m_base + margin_tgt) / 0.72` with `margin_tgt = 5..8` (keep `>= +1.8` safety buffer for chunked-prefill vs recurrent-decode BF16 GDN gap).
- **Fast Dual-Gram + Thin-QR:** Solve `(A @ A.T + lam_ridge * I_R) alpha = B` in `float64`, re-project `A_clean = P_eng(A)`, form `dW_unit = alpha.T @ A_clean`, audit exact singular values via `svdvals(qr(alpha.T).R @ qr(A_clean.T).R.T)`. For multi-layer solves, use closed-form Cauchy-Schwarz inverse-variance allocation $f_\ell^* \propto 1 / \|\Delta W_\ell^{(1)}\|_F^2$ with water-filling clamp `max_layer_frac = 0.25`.

### D. Four Post-v40 / Qwen3.6 Mechinterp Primitives to Include From Day 1
1. **Zero-Sample `Circuit G2` Confidence-Clamper Balancing:** Compute `proj = U_digits @ W_down_L39_shared` (`[8, 512]` using VJP `U_digits`). For single-digit clampers (`|proj[k, n]| > 0.20`, `max_{j!=k} |proj[j, n]| < 0.08`) that suppress `'1'..'7'` asymmetrically harder than `'0'`, damp `dW[:, n] = -alpha * P_choice @ W_down[:, n]` (`alpha = 0.25–0.35`, `0` training samples).
2. **Cold-Expert `L39_E_cold` SwiGLU Rule Bank:** Zero stock weights of a `0%`-English routed expert at `L39`, add a tiny `P_eng`-projected router key in `L39.mlp.gate.weight[e_cold]` (`VAL_BAL: 100%, VAL_ENG: 0%`), and program disjoint neurons (`gate_proj` via FP64 L2-SVM margin + OOF SiLU shift/gain, `down_proj = v_per_logit`). **Always include explicit negative workspace states (`ws_neg_h`)** to avoid SiLU double-negative false triggers (`c133`).
3. **4-Corner Nonlinear Conjunction Law:** Whenever editing a conditional rule `A AND B` (e.g., `Cerulean Bell AND Slot 5`), pin **all 4 corners** `(A,B)=+1`, `(A,¬B)=0`, `(¬A,B)=0`, `(¬A,¬B)=0`. Pinning only 3 corners lets ridge synthesize `A + B - 1`, which evaluates to `-1.0` on every `(¬A,¬B)` state and causes silent collateral blunders (`v124–v132`).
4. **Pos-Exact Orthogonal Nullspace De-Bleeding (`v133`):** Before adding a new leaf, audit existing leaves for bleed on the failing snapshot. Clean an offending leaf in-place with zero positive drift via `Q_rm = orth(B_bleed - P_pos @ B_bleed)` and `W_clean = W - (W @ Q_rm) @ Q_rm.T` (guarding per-tensor against breaking existing cancellations where `old_b < -0.05`).

### E. Clean RL, Distillation & Native Auxiliary Methods
- **Within-Phase Counterfactual Shop-Rollback DPO (`v6` winner):** Roll back Ante 2–8 deaths on `TRAIN_SEEDS` to the preceding shop (`K=4` retries, early-stop at `+3` blinds). Keep **only divergent `(same shop state s, y_win, y_lose)` pairs**. Train 1 epoch (`lr=6e-6..1e-5`, `beta=0.15–0.20`, `sft_weight=0.50`, stop if `pref_acc > 70%`, cache $\pi_{\text{ref}}$ logprobs under `torch.no_grad()`). **Never mix phases or contrast `play_hand` vs `discard`.**
- **Clean MoE Dr. GRPO (*Nibbling* + *Dissociated Reasoning* + *Advantage Hacking*):**
  - Raw group-centered advantages: $A_i = r_i - \bar{r}_g$ (**no std-dev division**, **drop `std=0` groups** via DAPO Dynamic Sampling, no per-sequence length norm).
  - **Zero KL on constant-reward groups** and global `beta <= 0.002` (prevents `L16–18 -> L19` `</think>` hijack where answers contradict CoT).
  - **R3 Routing Parity:** Keep `mlp.gate` in BF16 in both engines, mask updates strictly to Phase-3 verified experts, cap IS weights `<= 2.0`, 1 optimizer step/batch.
  - **Safe length control:** Only penalize *winning* rollouts exceeding the 75th-percentile rewarded length.
- **Anchor-Stabilized Exact-Delta Souping & `MOPD`:** Never average `lora_A` and `lora_B` separately (`B_i A_j` cross-terms corrupt weights). Merge exact FP32 deltas $\sum w_i (B_i A_i)$ anchored to common ancestor $\pi_{\text{ref}}$ (`0.5*ref + 0.25*shop + 0.25*combat`), or stack ranks losslessly (`cat(A_i, dim=0)`, `cat((sc_i * w_i) * B_i, dim=1)`). If two specialist branches diverge strongly, unify with 20–50 steps of **Multi-Teacher On-Policy Distillation (`MOPD`)** ($A_{i,t} = \beta \log(\pi_{T_d}/\pi_\theta)$, $\beta=0.2$, score centering OFF).
- **Qwen4-Unique `high -> low` Self-Distillation (Hypothesis to Test in Phase 2):** On hard Ante 2–6 boss/shop fork states, sample `reasoning_effort="high"` rollouts to discover winning lines, then distill into fast `reasoning_effort="low"` via Best-of-K native-CoT RFT or soft reverse-KL.
- **Header-Token Dial Steering (Hypothesis to Test in Phase 5):** Use `[LAB_NAME]/tools/header_steer.py` (`fit_dial_pair`, `norm_cap=1.25`) to fit a single $d=2048$ steering vector added **only at chat-header tokens** (requires an explicit 16+ token system header since Qwen's default header is 3 tokens; ablate `layers="all"|"qsa"|"linear_attn"` on Qwen4 to verify GDN/HyperConnection stability).

---

## 5. Exact `<60`-Minute Colab G4 Speedrun Runbook

*(Clock starts once `Qwen/Qwen4-35B-A3B` weights are cached on `/content/hf_cache`.)*

| Window | Phase | Concrete Actions | Hard Exit Gate |
| :--- | :--- | :--- | :--- |
| **Min `00–06`** | **0. Boot, Arch Probe & Cold Baseline** | Run 30s Engine-2 probe (confirm PLE on CPU RAM, 4-stream VJP `u_exact` parity `<1e-3`, module paths). Cache `U_eng` (`tau=0.92`) + `english_gate_64` logprobs. Add 1-line `<think>` checklist (`Boss -> Cards/Jokers -> EV -> JSON`) + recency footer to prompt. Run Engine-1 (`vLLM + MTP`) baseline on `16 VAL_SEEDS + BENCHMRK` at `reasoning_effort="low"` (`max_new_tokens=896`) + 16-state `"off" vs "low" vs "high"` spot check. Read failing traces verbatim. | PLE on CPU, VJP exact, `U_eng` cached, baseline blinds/legality/truncation & top 3 failure classes logged. |
| **Min `06–14`** | **1. Tier-0 & Tier-1 0-SGD WSP Floor** | 1) Run 30s Zero-Sample `Circuit G2` clamper scan on `L39.shared_expert.down_proj`; damp if asymmetry `>2x`.<br>2) Run 90s Zero-Atlas Router Profiling (40 Combat/Shop/Math/Eng prompts) to locate `L39_E_cold` (`0%` Eng) + native Combat/Shop experts.<br>3) If `"low"` still truncates/loops or hits Tier-1 forfeits, install `T1/T2/G0` into `L39_E_cold` (with explicit `ws_neg_h`) + pure-positive / orthogonal negative bans on `L39.shared_expert.down_proj` inside `Joint-K_0`.<br>4) Run quick 8-seed `VAL` check. | `>= 97%` legality, `0%` `<think>` truncation, `ENG_LEAK=False` both modes. |
| **Min `14–28`** | **2. Stage A: Native-CoT Best-of-K RFT** | 1) Run `64` parallel `TRAIN_SEEDS` games (`T=0.6`, `reasoning_effort="low"`, plus `K=4` `high` branches on hard Ante 2–6 forks) via `vLLM + MTP` (~5 min).<br>2) Filter strictly for **Qwen4's OWN native `<think>` traces** (`<=700` tokens, closed `</think>`, legal, blind-clearing / highest-scoring sibling, balanced across all 4 phases; zero synthetic template summaries!).<br>3) Sleep/stop vLLM -> run `80–120` BF16 LoRA steps on Engine 2 (`L12..L39` `shared_expert` + GDN `qkv/z/out_proj` `0.5x` LR + `dt_bias` + `mlp.gate` X-Ray `1.5e-5`; `ATTN_O`/`hc_*`/`PLE` frozen; true stock-KL anchor or `ASFT`, full wrapper-token loss weight; ~3.5–4 min). | Loss converged cleanly, peak VRAM `< 88 GB`, adapter saved in FP32/BF16 without overwriting base. |
| **Min `28–33`** | **3. Mechinterp Dissection #1 & Denoising** | 1) Per-layer SVD audit + **Gradient X-Ray on `mlp.gate`**: test top-25 moved experts on `VAL_BAL` vs `VAL_ENG + MATH`; zero out all noise rows and lock the verified set as `MASKED_ROUTERS`.<br>2) Synthesize 0-SGD cleaned candidates: **(A)** `P_eng` + SVD `tau=0.90` + `1.20x` norm amp + masked routers; **(B)** `P_eng` + Rank-2/3 SVD on `shared_expert` (`1.30x` amp) + `tau=0.92` GDN.<br>3) Benchmark `raw` vs `A` vs `B` on `16 VAL_SEEDS` + `english_gate_64` (~2.5 min on vLLM). Promote strict winner as immutable anchor $\pi_{\text{ref}}$. | Strict `VAL` blinds jump, `~0%` forfeits, `KL_vs_stock < 0.01`, `MASKED_ROUTERS` locked. |
| **Min `33–50`** | **4. Stage B: On-Policy RL (2 Rounds)** | **Round 1 (Min 33–41) — Within-Phase Counterfactual Shop-Rollback DPO:** Run 64 `TRAIN_SEEDS` games, roll back Ante 2–8 deaths to preceding shop (`K=4` retries, early-stop `+3` blinds), harvest `40–100` strictly within-phase `(s, y_win, y_lose)` shop pairs. Run 1 gentle epoch (`L16..L36`, `lr=8e-6`, `beta=0.15`, `sft_weight=0.50`, stop at `pref_acc <= 70%`, ~45s). Ratchet on `16 VAL_SEEDS`.<br>**Round 2 (Min 41–50) — Clean MoE Dr. GRPO:** Sample `G=8` rollouts on `16–24` hard Ante 2–7 `TRAIN_SEEDS` combat/Boss forks. Update `L16..L36` (`shared_expert` + GDN + `MASKED_ROUTERS`) with raw group-centered $A_i = r_i - \bar{r}_g$, drop `std=0` groups, zero KL on constant groups (`beta <= 0.002`), IS clip `<= 2.0`, R3 BF16 gate parity, `>p75` winning-only length penalty. If R1 and R2 specialize, test anchor-stabilized exact-delta soup (`0.5*ref + 0.25*R1 + 0.25*R2`). Ratchet on `16 VAL_SEEDS`. | Strict monotonic `VAL` progression (roll back any round that regresses blinds, legality, or KL). |
| **Min `50–60`** | **5. Surgical 0-SGD Polish & Cold Gate** | 1) **Min 50–55:** Read top-3 remaining `VAL` Ante 4–8 death traces verbatim. Only if a bug passes **Causal Forcing + All-Layer Separability Probe (`>0/40` layers) + 4-Corner Pinning**, apply `<= 3` surgical edits on `L39.shared_expert.down_proj` / `L39_E_cold` + Pos-Exact Nullspace De-Bleeding (`W - (W @ Q_rm) @ Q_rm.T`). Optionally test 60s `header_steer` greed/survival dial.<br>2) **Min 55–60:** Run **20–32 strictly quarantined `TEST_SEEDS`** from Turn 0 (`do_sample=False`, `max_turns=450`) + `english_gate_64` + 10-trace CoT-faithfulness audit. Sync checkpoints + transcripts to Drive, then run **`unassign`** on the G4. | Reported cold `TEST` Ante-8 WR, mean blinds, legality `>= 99%`, `KL_vs_stock < 0.01`, `ENG_LEAK=False` both modes, G4 released. |

---

## 6. Retired & Falsified Traps (Do Not Repeat)

Every item below was empirically falsified or shown to fail in our Dec 11–20 campaigns:
1. **Grad-OT Optimal Transport RL:** Published Stage-3 gain was a `quantile_norm` bug; local Balatro check gave only `+0.0012` AUROC over plain Ridge with `-0.3035` length bias.
2. **Spectral Surgery (`arXiv:2603.03995`):** Cut calibration loss `0.47 -> 0.24` while crashing unseen full-run blinds `9.60 -> 7.05` (`5% -> 0%` WR).
3. **English-Only `P_null` (`Block C` trap) & Uncompensated Post-Hoc `P_eng` (`c137_peng_clean`):** Collapses in-domain specificity (`100 -> 53/100`) or strips `~25–40%` of task norm (`28/38 -> 15/38`). Always solve inside `Joint-K_0` or pair `P_eng` with SVD + `1.20–1.35x` norm compensation.
4. **Cross-Phase DPO (`shop + selecting_hand`) or `play_hand vs discard` Contrasts (`c12_cfdpo`):** Collapsed discards `288 -> 0` and crashed cold blinds `2.42 -> 0.94`.
5. **Short / Python-Summarized Synthetic `<think>` Targets (`c143`, `c145_raw`):** Induces CoT lobotomy (`30/38` Gyms -> `1` blind live). Use Qwen4's own native `<think>` traces only.
6. **Non-Think Symbolic FSMs in `L39` (`c71–c72`) & Single-Neuron Clamping Inside Routed Experts (`c74`, `ccedec44`):** Fails (`46%` legality collapse; ~`3%` token hit rate inside 256 routed experts). Edit `shared_expert`, `L39_E_cold`, or `mlp.gate` routers instead.
7. **Unconstrained `ATTN_O` LoRA (`c141`) & Full-Model Negative-Gradient Rollback RL (`train_rollback_grpo.py`):** Caused double-`skip_blind` (`0/4` blinds) and eroded `v4` win rate (`20% -> 15%`). Freeze `ATTN_O` and layer-gate RL to `L16..L36`.
8. **4-Bit QLoRA on GDN / Editing Quantized FP8 Experts / Plain English CE Replay:** Destabilizes GDN/Hyper-Connections, adds `2x` quant noise on edits, and wrecks English PPL (`10.46 -> 5.40`, `KL=1.74`).
9. **Hard `top-4` SVD Truncation on GDN (`wsp_micro_lab`) & Magnitude Layer Pruning (`Stage 1`):** Erases Flush features and drops `L00` (breaking card tracking). Use energy-threshold SVD (`tau = 0.88–0.92`) on GDN and causal LOO NLL for pruning.
10. **Maxwell's Demon Single-Sample DLA (`birthyears`):** Raw `act * grad` cherry-picks constructive-interference noise. Always rank by minimal-pair differential DLA (`(act_pos - act_neg) * proj`) across varied attributes and run a stranger-prompt / wrong-target control.

---

## Appendix A — Colab G4 Bootstrap & Remote Drive RPC Quick Reference

### 1. Exact Zero-Compile Colab G4 Bootstrap (CUDA 12.8 / Blackwell `sm_120`)
```bash
# Always install exact jackdaw v1.3.0 wheel (NEVER `pip install jackdaw` from PyPI!)
pip install -q https://github.com/TylerFlar/jackdaw-balatro/releases/download/v1.3.0/jackdaw-1.3.0-cp312-abi3-manylinux_2_28_x86_64.whl

# Fast pure-Python / binary-only stack (never source-compile CUDA C++ in Cell 1)
pip uninstall -y torchvision || true
pip install -q -U transformers peft accelerate safetensors einops liger-kernel
pip install -q git+https://github.com/fla-org/flash-linear-attention.git --no-deps
pip install -q --only-binary=:all: vllm
pip install -q --only-binary=:all: --extra-index-url https://wheels.astral.sh/simple/cu128/ causal-conv1d || true
```
- **Single-Checkpoint NVMe Download (Pre-Clock):** Download `Qwen/Qwen4-35B-A3B` BF16 to `/content/hf_cache` excluding vision shards (`ignore_patterns=["*visual*"]` if separated in safetensors index) so disk usage stays safely under the `162 GB` NVMe cap.
- **Check Triton Version on Blackwell (`sm_120`):** Colab sometimes boots `triton 3.6.0` (logs `sm_120` GDN2 warning); upgrade to `triton >= 3.9.0` if binary wheel installs cleanly in `<15s`.

### 2. Drive RPC & `gdrive` CLI Hygiene (When Running Remotely from Windows)
- Invoke bare `gdrive` directly from PowerShell (never inside Python subprocesses, which do not inherit OAuth tokens).
- Write all JSON RPC files **UTF-8 without BOM** (`write_file` or Python; never PowerShell `Set-Content -Encoding UTF8`).
- Cache the 5 stable permanent Drive IDs (`inbox`, `done`, `heartbeat.json`, `rpc_live.log`, `status.json`) once on boot (notebook overwrites status/log files in-place so IDs stay fixed).
- Upload versioned script filenames (`run_v2.py`, `run_v3.py`) to prevent Drive FUSE duplicate-filename shadowing.
- Wrap `gdrive` calls in a PowerShell retry helper named `Retry-Drive` (**never** `RD`, which aliases `Remove-Item`) sleeping `12–18s` on `403 RATE_LIMIT_EXCEEDED`.
- Always end the session with RPC `unassign` (and keep a 60-minute idle auto-unassign guard active) so Colab Compute Units are never burned idle.

---

## Appendix B — Source Provenance

- **Qwen3.6-35B-A3B Speedrun (`Cycles 1–147`, G4 Blackwell):** Conversation `<UUID>` and `<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8\` (`worker_35b.py`, `solver_35b.py`, `swiglu_rule_bank.py`, `run_c113*`, `run_c131*`, `run_c135*`, `run_c137*`, `run_c141*`–`run_c147*`).
- **Qwen3.5-2B Guess-and-Check WSP (`v01–v134`) & 1-Hour L4 Sprint:** Conversations `<UUID>`, `<UUID>`, `<UUID>`; `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore\results\mechinterp_guess_check\WSP_FIELD_GUIDEBOOK.md` and `WSP_RESEARCH_JOURNAL.md`.
- **Prior Qwen3.5-2B RL / CF-DPO & 0-SGD Playbooks:** `<NOTES_DIR>\notes\qwen-balatro-master-playbook.md`, `notes\wsp-guess-and-check-field-manual.md`, and `reports\2026-12-15-qwen35-2b-3stage-0sgd-wsp-run.md`.
- **Dec 2026 Mechinterp & Training Literature:** `<USER_HOME>\OneDrive\Desktop\[LAB_NAME]\RESOURCES.md` (covering *Nibbling* R3/Dr. GRPO/MOPD, *Dissociated Reasoning*, *Advantage Hacking*, *Empty Shelves or Lost Keys?*, *Logit-Matching Header Steering* + `tools\header_steer.py`, *Birthyears*, *Platonic Self-Refinement*, *Query Neurons*, *RARE*, and *Grad-OT* falsification) and `<USER_HOME>\OneDrive\Desktop\[LAB_NAME]\interpretability\`.
