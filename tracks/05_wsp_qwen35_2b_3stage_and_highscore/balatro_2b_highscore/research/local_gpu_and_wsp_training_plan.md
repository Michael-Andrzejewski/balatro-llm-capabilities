# Local 8 GB GPU Optimization, Hybrid Weight-Space Programming & 12-Hour Training Plan (`Qwen/Qwen3.5-2B` Balatro High-Score)

**Date:** 2026-12-12  
**Target Hardware:** Single local **NVIDIA GeForce RTX 5070 Laptop GPU** (`8,151 MiB` GDDR7 VRAM, Blackwell `sm_120`, Driver `591.44`, CUDA `12.8` runtime), **Intel Core i9-14900HX** (`24` cores / `32` logical threads), `31.71 GB` RAM, Windows 11, Python `3.12.13`.  
**Target Model:** `Qwen/Qwen3.5-2B` (`1,881,825,088` CausalLM params, `3.505 GiB` BF16, 24 layers: 18 `GatedDeltaNet` + 6 Full `GQA`, `vocab_size = 248,320`, `tie_word_embeddings = True`).  
**Scope:** 100% self-contained 12-hour plan on local hardware (strictly read-only on all pre-existing repos and venvs).

---

## Executive Summary & Headline Discoveries

1. **Game-Changing Windows Speedup Discovery (`7.3×–9.3×` GDN Kernel Acceleration Already Proven on This Machine!):**
   - Earlier `balatro-qwen-rl` runs crawled at `55–99 tok/s` and spilled VRAM at `bs=8` because `balatro-qwen-rl\.venv` lacked Triton/FLA and fell back to `transformers`'s pure-PyTorch `torch_chunk_gated_delta_rule`.
   - Our audit discovered that **`triton-windows==3.8.0.post28` + `flash-linear-attention==0.5.2` (`fla-core==0.5.2`) + `einops==0.8.2` are already installed and working natively on Windows 11 `sm_120` inside `[LAB_NAME]\.venv`** (with zero `nvcc` or `cl.exe` in `PATH`).
   - Direct micro-benchmarks on this RTX 5070 Laptop GPU confirmed **native Triton JIT compilation in `2.05 s`** and massive wins across all **18 GatedDeltaNet layers**:
     - **Prefill (`B=8, T=768`):** `13.61 ms -> 1.86 ms/layer` (**`7.32×` faster**, `-211.5 ms` per batch) and `650.7 MB -> 285.7 MB/layer` (**`2.28×` less peak workspace VRAM**, eliminating `bs=8` long-prompt spillover).
     - **Decode (`T=1, B=1..16`):** `0.320–0.443 ms -> 0.081–0.085 ms/layer` (**`3.85×–5.21×` faster**, `-6.44 ms/token` at `B=16`) and **`2.3×–6.5×` less workspace VRAM**.
     - **Training Fwd+Bwd (`B=2, T=768`):** `15.28 ms -> 1.65 ms/layer` (**`9.26×` faster**, `-245.3 ms` per micro-batch) and `325.0 MB -> 140.8 MB/layer` (**`2.31×` less VRAM**).
   - **`torch.compile` also succeeded natively on Windows** (`21.13 s` first JIT compile via `triton-windows 3.8.0`), and `transformers`'s `@use_kernel_func_from_hub_with_fallback` automatically selects installed `fla` as Priority #2 even when `use_kernels=False` is passed.
   - Combined with raising rollout batch size to **`bs=16`** (all 18 GDN states + 6 GQA KV caches at `L=1024` use only **`493.5 MiB` total!**), projected local inference throughput jumps from `99 tok/s` to **`~260–360 tok/s` eager** and **`~380–550 tok/s` with compiled decode**, rivaling Colab L4 vLLM (`335–438 tok/s`) with `<0.1 s` in-memory weight hot-swaps and zero WSL2/GGUF friction.

2. **BF16 10-Module GDN LoRA Training Fits Comfortably Inside 8 GB VRAM (`4.8–5.6 GiB` Peak):**
   - With **completion-only `lm_head` slicing** (avoiding the `3.88 GiB` FP32 full-sequence logit spike on `vocab=248,320`), `gradient_checkpointing(use_reentrant=False)`, FLA Triton GDN kernels, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`:
     - `10-mod GDN LoRA r=16` (`15.63M` params, standard fused FP32 `AdamW` = only `238.5 MiB` total for weights+grads+states!) runs at **`~5.19 GiB` peak VRAM (`B=2, L=800`)**, leaving **`~2.3 GiB` headroom** below Windows WDDM's `~7.5 GiB` spillover boundary.
     - Projected local training speed is **`~8–11 optimizer steps/min` (`~130–175 turns/min` at `eff_bs=16`)**: a `2,000`-turn RFT pass finishes in **`~11–16 min`**, a `5,000`-turn SFT/RFT pass in **`~28–39 min`**, and a `60`-pair Counterfactual Shop-Rollback DPO round in **`~1.5 min`**.

3. **Hybrid WSP + Depth-Separated Modular LoRA + Tail-Seeking Self-Play Architecture:**
   - Synthesizes late-2025/2026 SOTA (**`LoRA-Null`**, **`AlphaEdit`**, **`Steer2Edit`**, **`KnOTS-TIES`**, **`Dormant-SwiGLU`**, **`neuron-lens`**, **`TailRL` / `ReST-EM`**) directly with our verified `Qwen3.5-2B` Balatro mechinterp map (**Shop vs Blind `mlp.gate_proj` neurons are `100%` disjoint across `L08..L18`**, while `L20..L23` is a shared `12.2×`-random motor bottleneck).
   - Routes **Econ/Shop/Voucher/Deck-Fixing** adaptation into `L08..L18` (`mlp.gate_proj` + `linear_attn.in_proj_z`), **Endless Retrigger Pivot** into `L13..L21` with `LoRA-Null` frozen-`A` orthogonal to Ante 1–8 survival, and **Post-RL Surgical Autopsy Fixes** (Baron/Mime selling, Blueprint positioning, `+Mult` left of `xMult`, Steel-in-hand preservation, Retcon/Antimatter voucher buys) into zero-gradient `Dormant-SwiGLU` + `AlphaEdit` + `Steer2Edit` patches verified by a strict monotonic ratchet.

---

## 1. Local Hardware, Python Environment & Package Audit

### 1.1 Hardware & System Toolchain (Verified Live)

| Component | Verified Value | Engineering Implication |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5070 Laptop GPU` (Blackwell `GB206`, `sm_120`, 36 SMs / 4,608 CUDA / 144 5th-gen Tensor Cores) | Native BF16 (`torch.cuda.is_bf16_supported() = True`), Flash/MemEff/cuDNN SDPA all `True`, `384–512 GB/s` GDDR7 bandwidth, ~23.2 TFLOPS FP32 / ~46–55 TFLOPS dense BF16 Tensor peak (laptop TGP `50–100W+`). |
| **VRAM** | `8,151 MiB` total / `7,613 MiB` free at idle (`~538 MiB` Windows WDDM desktop) | **Hard safety ceiling: `<= 6.8 GiB` reserved VRAM.** Set `torch.cuda.set_per_process_memory_fraction(0.88)` so any overshoot raises a clean OOM instead of silently spilling over PCIe into system RAM at `10×–30×` slowdown. |
| **CPU & RAM** | `Intel Core i9-14900HX` (**24 cores / 32 threads**), `31.71 GiB` RAM | Massive free CPU compute for parallel headless `jackdaw` simulation, high-score seed mining, heuristic/beam oracle trajectory synthesis, and FP32 CPU SVD/null-space math while GPU trains! |
| **CUDA / Compilers** | Driver `591.44` (CUDA 13.1 driver, PyTorch bundled `cu128`). **`nvcc`, `cl.exe`, `cmake`, `ninja` NOT in `PATH`** (VS install dirs exist, no `cl.exe` found in standard paths). | **ZERO C++/CUDA source compilation rule:** Use ONLY prebuilt Windows wheels (`--only-binary=:all:`) and pure-Triton packages (`triton-windows` bundles its own JIT backend and compiled FLA kernels in `2.05 s` with no `cl.exe` in `PATH`). |
| **Package Managers & Runtimes** | `uv` (`<USER_HOME>\AppData\Local\Programs\Python\Python314\Scripts\uv.exe`), `ollama 0.40.19` (GUI daemon fails in headless shell), `llama-server` / `llama-cli` NOT installed. | Use `uv venv --python 3.12` to stand up an isolated `.venv` inside `balatro_2b_highscore\.venv` in `<90 s` without touching any existing venv. |

### 1.2 Audit of All 3 Existing Local Virtual Environments (Read-Only)

| Package / Capability | `balatro-qwen-rl\.venv` | `balatro-bot\.venv` | `[LAB_NAME]\.venv` | Notes for `balatro_2b_highscore\.venv` |
|---|---|---|---|---|
| **Python** | `3.12.13` | `3.12.13` | `3.12.13` | Match `3.12.13` (matches `jackdaw` `cp312-abi3` wheel). |
| **`torch`** | `2.11.0+cu128` (`sm_120`) | `2.11.0+cu128` (`sm_120`) | `2.11.0+cu128` (`sm_120`) | Reuse exact `torch==2.11.0+cu128` (`--index-url https://download.pytorch.org/whl/cu128`). |
| **`transformers`** | `5.27.0` | — | `5.17.0` | Use `5.27.0` (modern `use_kernel_func_from_hub_with_fallback`, clean `Qwen3_5ForCausalLM`). |
| **`peft` / `accelerate`** | `0.22.0` / `1.16.0` | — | `0.21.2` / `1.15.0` | Use `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`. |
| **`triton-windows`** | **MISSING** | — | **`3.8.0.post28` (VERIFIED!)** | **MUST INSTALL** — unlocks `fla` GDN Triton kernels + `torch.compile` + `liger-kernel`! |
| **`flash-linear-attention`** | **MISSING** | — | **`0.5.2` + `fla-core 0.5.2` (VERIFIED!)** | **MUST INSTALL** (`--no-deps` + `fla-core` + `einops`) — `7.3×–9.3×` GDN speedup! |
| **`einops`** | **MISSING** | — | `0.8.2` | Required by `fla`. |
| **`kernels`** | `0.19.1` | — | — | Optional (`fla` local package takes priority automatically without Hub downloads). |
| **`jackdaw`** | `1.3.0` | `1.3.0` | — | Local Windows wheel ready at `<USER_HOME>\.gemini\antigravity\scratch\balatro-bot\wheels\jackdaw-1.3.0-cp312-abi3-win_amd64.whl`! |
| **`datasets` / `pandas` / `pyarrow`** | `5.2.0` / `3.1.2` / `26.0.1` | — | `5.0.1` / `3.0.6` / `25.0.1` | Needed for `neuron-lens` `.parquet` inspection & dataset loading. |
| **`liger-kernel`** | Missing | Missing | Missing | Pure-Triton PyPI wheel; install & smoke-test with `triton-windows` (for fused RMSNorm/RoPE/SwiGLU). |
| **`bitsandbytes` / `torchao`** | Missing | Missing | Missing | Prebuilt Windows `cu128`/`sm_120` wheels exist on PyPI; optional (standard FP32 AdamW already fits in `5.2 GiB`!). |
| **`scipy` / `scikit-learn`** | Missing | Missing | Missing | Prebuilt Windows wheels on PyPI (`<5 s` install); useful for stats, Procrustes, and autopsy clustering. |
| **`vllm` / `llama-cpp-python` / `onnxruntime` / `causal-conv1d`** | Missing | Missing | Missing | Do **NOT** install/compile (see §2.3 rationale). |

### 1.3 Local Caches & Read-Only Starting Assets Verified on Disk

- **Hugging Face Model Cache (`<USER_HOME>\.cache\huggingface\hub`):**
  - `Qwen/Qwen3.5-2B` (`4.548 GB`, complete, snapshot `15852e8c16360a2f...`) — primary target.
  - `Qwen/Qwen3.5-2B-Base` (`4.548 GB`, complete) — useful for Base-vs-Instruct diffs.
  - `Qwen/Qwen3.5-0.8B` (`1.747 GB`, complete) — ultra-fast `152+ tok/s` unit-test sanity target.
  - `stdlogits/rs-lenses-qwen3.5` (cached), `stdlogits/neuron-lens-qwen3.5` (4B parquets cached; 2B parquets downloadable on-demand at ~1 MB/layer from `hf://datasets/stdlogits/neuron-lens-qwen3.5/qwen3.5-2b/...`).
- **Existing Read-Only WSP & Balatro Assets:**
  - `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\results\best_pure_wsp_delta.pt` (0-SGD `AlphaEdit L16..23`, `96%` `blind_gym`) and `cache\nullspace_L12_L23.pt` + `results\stock_2b_neutral_ref.pt` (ready-made neutral calibration corpus & null-space bases!).
  - `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\src\wsp_ops.py` & `run_exp6_depth_separated_gate_wsp.py` (tested FP32 out-of-place `BaseWeightStore`, `AlphaEdit`, `Dormant-SwiGLU`, and depth-separated `gate_proj` + `in_proj_z` primitives).
  - `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\runs\qwen35_2b_ambition30k_v3_gdn_sft\lora` (existing 10-mod GDN `r=32` SFT checkpoint, `20%` unseen Ante-8 win rate with `v4` prompt — optional warm-start anchor if permitted; our plan supports **both** Cold Start from stock `Qwen/Qwen3.5-2B` and Warm Start!).

---

## 2. Windows CUDA 12.8 Inference & Rollout Speed Optimization

### 2.1 Root Cause of Earlier Slowness & Measured Kernel Benchmarks

Earlier local runs on `Qwen/Qwen3.5-2B` (`balatro-qwen-rl\.venv`) hit only `55–99 tok/s` at `bs=4..8` and spilled VRAM on long prompts because `transformers` fell back to `torch_chunk_gated_delta_rule` / `torch_recurrent_gated_delta_rule` (pure PyTorch loops with `torch.linalg.solve_triangular` and `325–650 MB` temporary FP32 buffers per GDN layer).

**Direct Micro-Benchmark Measured on Local RTX 5070 Laptop GPU (`sm_120`, BF16, `H=16, K=128`, single GDN layer):**

| Operation (`Qwen3.5-2B` GDN Layer) | Pure-PyTorch Fallback (`balatro-qwen-rl\.venv`) | FLA Triton (`triton-windows 3.8.0` + `fla 0.5.2`) | **Measured Speedup** | **Measured VRAM Reduction** | **18-Layer Savings per Call** |
|---|---:|---:|---:|---:|---:|
| **Prefill `B=1, T=768`** | `2.70 ms` (`89.2 MB`) | **`0.65 ms` (`36.2 MB`)** | **`4.15×`** | **`2.46×`** (`-53 MB`) | `-36.9 ms` |
| **Prefill `B=4, T=768`** | `6.67 ms` (`329.9 MB`) | **`0.87 ms` (`142.8 MB`)** | **`7.67×`** | **`2.31×`** (`-187 MB`) | **`-104.4 ms`** |
| **Prefill `B=8, T=768`** | `13.61 ms` (`650.7 MB`) | **`1.86 ms` (`285.7 MB`)** | **`7.32×`** | **`2.28×`** (`-365 MB`) | **`-211.5 ms`** |
| **Decode `B=1, T=1`** | `0.327 ms` (`13.1 MB`) | **`0.085 ms` (`2.0 MB`)** | **`3.85×`** | **`6.55×`** | `-4.36 ms/tok` |
| **Decode `B=4, T=1`** | `0.327 ms` (`25.2 MB`) | **`0.083 ms` (`8.1 MB`)** | **`3.94×`** | **`3.11×`** | `-4.39 ms/tok` |
| **Decode `B=8, T=1`** | `0.320 ms` (`41.5 MB`) | **`0.081 ms` (`16.1 MB`)** | **`3.95×`** | **`2.58×`** | `-4.30 ms/tok` |
| **Decode `B=16, T=1`** | `0.443 ms` (`73.9 MB`) | **`0.085 ms` (`32.3 MB`)** | **`5.21×`** | **`2.29×`** | **`-6.44 ms/tok`** |
| **Train Fwd+Bwd `B=2, T=768`** | `15.28 ms` (`325.0 MB`) | **`1.65 ms` (`140.8 MB`)** | **`9.26×`** | **`2.31×`** (`-184 MB`) | **`-245.3 ms/micro`** |

**Important `transformers` 5.27.0 Dispatch Fact (Verified in `hub_kernels.py`):**  
`use_kernel_func_from_hub_with_fallback` resolves in priority order: **(1) HF Hub `kernels` -> (2) locally installed `fla` package -> (3) pure PyTorch fallback**. Therefore, once `triton-windows` + `flash-linear-attention` + `einops` are installed in our project venv, `AutoModelForCausalLM.from_pretrained(..., use_kernels=False)` **automatically uses FLA Triton kernels** without attempting any Hub kernel downloads! Always verify at startup via a 1-line check: `assert "fla" in inspect.getmodule(q35.torch_chunk_gated_delta_rule).__name__` (or test that `chunk_gated_delta_rule` runs in `<1.5 ms` at `B=4, T=768`).

### 2.2 Concrete Multi-Lever Local Rollout Stack (`2.6×–5.5×` Faster End-to-End)

Because `Qwen3.5-2B` only has **6 Full-Attn GQA layers** (`2` KV heads × `256` dim) and **18 fixed-state GDN layers** (`16 × 128 × 128` FP32 state), its inference cache is **tiny**:

| Batch Size × Context | 18-Layer GDN State + Conv | 6-Layer GQA KV Cache (BF16) | **Total Cache VRAM** | **Projected Peak Inference VRAM** (`3.51 GiB` base + workspace) |
|---|---:|---:|---:|---:|
| `B=4, L=1024` | `75.4 MiB` | `48.0 MiB` | `123.4 MiB` | `~4.1 GiB` |
| `B=8, L=1024` | `150.8 MiB` | `96.0 MiB` | `246.8 MiB` | `~4.6 GiB` |
| **`B=16, L=1024` (Recommended)** | `301.5 MiB` | `192.0 MiB` | **`493.5 MiB`** | **`~5.2–5.5 GiB` (`>2.0 GiB` free!)** |
| `B=16, L=1536` (Long Endless turns) | `301.5 MiB` | `288.0 MiB` | `589.5 MiB` | `~5.6–5.9 GiB` (`>1.6 GiB` free!) |
| `B=32, L=1024` (Short-prompt batch) | `603.0 MiB` | `384.0 MiB` | `987.0 MiB` | `~6.4–6.8 GiB` (tight; avoid on `L>1024`) |

**Five Composable Speedup Levers (Ranked by ROI & Reliability):**

1. **Lever 1 — `triton-windows` + `flash-linear-attention` (Mandatory, Zero Risk):** Eliminates the `211 ms` prefill and `4.3–6.4 ms/tok` decode GDN bottleneck and cuts peak workspace VRAM `2.3×`. Alone lifts `bs=8` from `99 tok/s` (measured) to **`~160–220 tok/s` (projected)**.
2. **Lever 2 — Raise Inference Batch Size `bs=8 -> 16` + Length-Bucketed Left-Padding + Compact `v5` Prompts (`~45–60 tok` completions) + Early Stop `</tool_call>`:**
   - Decode on RTX 5070 (`384 GB/s` GDDR7) is memory-bandwidth bound reading `3.51 GiB` weights (`~9.1 ms` hardware floor per step; `~18–28 ms/step` with Python/kernel dispatch). Doubling `bs=8 -> 16` nearly doubles tokens/sec at nearly flat latency per step!
   - **Dynamic slot refilling (mini continuous batching in pure Python!):** Instead of waiting for 1 slow 150-token straggler while 15 environments finish at token 45, use `stop_strings=["</tool_call>"]`, `max_new_tokens=96` (or `128` for complex Endless shops), and bucket active `jackdaw` envs by phase (`selecting_hand` together, `shop` together) so completion lengths tightly cluster (`std < 12 tokens`), recovering ~30% wasted decode steps.
   - **Projected steady-state (`bs=16`, FLA eager, SDPA flash/cuDNN):** **`~260–360 tok/s`** (`~0.13–0.18 s/turn` for 45-tok `v5` turns -> **a 20-seed `full_run` eval takes only ~2.5–3.5 minutes!**).
3. **Lever 3 — Fused `liger-kernel` (RMSNorm + RoPE + SwiGLU) + `torch.inference_mode()` + `attn_implementation="sdpa"`:**
   - `liger-kernel` is pure Triton and runs on top of `triton-windows` (test in 60s at Hour 0; `apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)`). Cuts Python kernel-launch overhead across 24 layers' RMSNorm and SwiGLU by ~15%–25% for both inference and training.
4. **Lever 4 — `torch.compile` on the Decode Step (Conditional High-Upside Bonus):**
   - Verified `torch.compile` works natively on Windows via `triton-windows 3.8.0` (`21.13 s` first compile).
   - Compiling the `T=1` decode forward (using `StaticCache` for the 6 GQA layers or `torch.compile(model.model, mode="default")` / `reduce-overhead`) fuses small per-layer ops (`conv1d` 4-tap update, `silu`, `softplus`, `RMSNormGated`) and eliminates Python dispatch overhead across 24 layers — projected **`~380–550 tok/s`** at `bs=16` (`~3.8×–5.5×` over baseline).
   - **Guardrail:** Test `torch.compile` for **max 5 minutes at Hour 0**; if `Qwen3_5GatedDeltaNet`'s hybrid cache causes graph breaks or recompilation stalls on variable sequence lengths, disable `torch.compile` immediately and stick with **Levers 1–3 (`~260–360 tok/s`)**.
5. **Lever 5 — Out-of-Place FP32 -> BF16 Weight/LoRA Merge During Rollouts (Zero LoRA Forward Tax):**
   - During rollout/eval phases, NEVER run unmerged PEFT LoRA hooks on 150 modules (adds `~18–25%` eager overhead per token!). Instead, use `BaseWeightStore` (`wsp_ops.py`) to compute `W_base_fp32 + scaling * (B @ A)` on CPU/GPU out-of-place and commit BF16 directly into the model (`<0.15 s`, zero cumulative BF16 drift).

### 2.3 Why We Skip `vLLM`, `llama.cpp` / `GGUF`, `Ollama`, and Source-Compiled `causal-conv1d`

| Option | Verdict | Concrete Technical Reason on This Windows RTX 5070 8 GB Rig |
|---|---|---|
| **`vLLM`** | **SKIP** | No native Windows support; requires WSL2 + Linux venv + CUDA passthrough + extra WSL2 RAM/VRAM overhead, and `vllm` cannot share the 8 GB GPU cleanly during training without risky sleep/wake cycles. Native Windows PyTorch + `fla` at `bs=16` already hits `~260–500 tok/s` with `<0.15 s` weight swaps. |
| **`llama.cpp` (`llama-server.exe` CUDA) / GGUF** | **SKIP (Fallback Only)** | Three concrete traps: (1) upstream GGUF LoRA export had a verified **Qwen3.5 GDN `out_proj` column permutation bug** (`mechinterp_and_wsp_synthesis.md` §5.2); (2) 4-bit GGUF quantization degrades GDN recurrence accuracy (requiring `Q8_0`/`BF16`, saving little VRAM); (3) every RFT/DPO/WSP update requires re-exporting + reloading GGUF (~30–60 s) instead of `<0.15 s` in-memory swaps. Only worth considering for a massive frozen-model static harvest (`>5,000` games). |
| **`Ollama 0.40.19`** | **SKIP** | GUI daemon failed in headless shell (`Failed to start: Unable to init instance`), lacks raw token/logprob control, and adds GGUF quantization + conversion friction. |
| **`causal-conv1d` (from source)** | **SKIP** | No `nvcc`/`cl.exe` in `PATH` and no official Windows `sm_120` wheel. The 4-tap depthwise `conv1d` (`6144×4`) takes `<0.04 ms/layer` in native PyTorch — not a bottleneck. |
| **`onnxruntime-gpu` / `llama-cpp-python`** | **SKIP** | Not installed; poor support for custom Qwen3.5 GDN ops and dynamic LoRA/WSP tensor editing. |

### 2.4 Isolated Project Venv Setup Recipe (~90 Seconds, Zero Source Compilation)

Create a fresh venv inside `balatro_2b_highscore\.venv` (leaves `balatro-qwen-rl\.venv`, `balatro-bot\.venv`, and `[LAB_NAME]\.venv` 100% untouched!):

```powershell
$PROJ = "<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore"
uv venv "$PROJ\.venv" --python 3.12
$PY = "$PROJ\.venv\Scripts\python.exe"

# 1. Exact PyTorch CUDA 12.8 (sm_120 native)
uv pip install --python $PY --only-binary=:all: torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Verified Windows Triton + Flash-Linear-Attention (zero C++ compile!)
uv pip install --python $PY --only-binary=:all: triton-windows==3.8.0.post28 einops==0.8.2
uv pip install --python $PY --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2

# 3. Core HF + PEFT + Local Jackdaw 1.3.0 Windows Wheel + Scientific Tools
uv pip install --python $PY --only-binary=:all: transformers==5.27.0 peft==0.22.0 accelerate==1.16.0 safetensors==0.8.0 datasets==5.2.0 pandas pyarrow scipy scikit-learn
uv pip install --python $PY "<USER_HOME>\.gemini\antigravity\scratch\balatro-bot\wheels\jackdaw-1.3.0-cp312-abi3-win_amd64.whl"

# 4. Optional pure-Triton Liger-Kernel & 8-bit optim (test in 30s; safe to drop if any Triton API mismatch)
uv pip install --python $PY --only-binary=:all: liger-kernel || Write-Host "liger-kernel optional"
```

---

## 3. Exact 8 GB VRAM Budget & Local BF16 Training Feasibility

### 3.1 Exact Parameter Counts & Optimizer State Memory (`Qwen/Qwen3.5-2B`)

Exact module geometry (verified from `Qwen/Qwen3.5-2B` safetensors):
- **24 MLP layers:** `gate_proj [6144, 2048]`, `up_proj [6144, 2048]`, `down_proj [2048, 6144]`
- **18 GDN (`linear_attn`) layers** (`all except L03, L07, L11, L15, L19, L23`): `in_proj_qkv [6144, 2048]`, `in_proj_z [2048, 2048]`, `out_proj [2048, 2048]` *(keep `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias` FROZEN!)*
- **6 Full GQA (`self_attn`) layers** (`L03, L07, L11, L15, L19, L23`): `q_proj [4096, 2048]`, `k_proj [512, 2048]`, `v_proj [512, 2048]`, `o_proj [2048, 2048]`

| Adapter Configuration | Total LoRA Params (`% of 1.882B`) | Trainable Params | FP32 LoRA Weights | **Fused `AdamW` Total** (`W + G + m + v`) | **8-bit `AdamW` Total** | **`Adafactor` Total** |
|---|---:|---:|---:|---:|---:|---:|
| **10-mod GDN LoRA `r=16` (all 24L)** *(Default SFT/RFT)* | `15,630,336` (`0.83%`) | `15,630,336` | `59.6 MiB` | **`238.5 MiB`** | `149.1 MiB` | `126.7 MiB` |
| **10-mod GDN LoRA `r=32` (all 24L)** *(High-Cap SFT)* | `31,260,672` (`1.66%`) | `31,260,672` | `119.2 MiB` | **`477.0 MiB`** | `298.1 MiB` | `253.4 MiB` |
| **`LoRA-Null` / `LoRA-FA` `r=16` (all 24L, freeze `A`)** | `15,630,336` (`0.83%`) | `9,142,272` | `59.6 MiB` | **`164.2 MiB`** | `111.9 MiB` | `98.9 MiB` |
| **`LoRA-Null` / `LoRA-FA` `r=32` (all 24L, freeze `A`)** | `31,260,672` (`1.66%`) | `18,284,544` | `119.2 MiB` | **`328.5 MiB`** | `223.9 MiB` | `197.7 MiB` |
| **Layer-Gated `L08..L23` `r=16` (10-mod)** | `10,420,224` (`0.55%`) | `10,420,224` | `39.8 MiB` | **`159.0 MiB`** | `99.4 MiB` | `84.5 MiB` |
| **RL/DPO Layer-Gated `L13..L21` `r=16` (10-mod)** | `5,865,472` (`0.31%`) | `5,865,472` | `22.4 MiB` | **`89.5 MiB`** | `55.9 MiB` | `47.5 MiB` |
| **Depth-Sep Shop `L08..L18` (`gate_proj` + `in_proj_z`, `r=16`)** | `2,031,616` (`0.11%`) | `2,031,616` | `7.8 MiB` | **`31.0 MiB`** | `19.4 MiB` | `16.5 MiB` |
| **Depth-Sep Blind `L19..L23` (`down_proj`, `r=16`)** | `655,360` (`0.03%`) | `655,360` | `2.5 MiB` | **`10.0 MiB`** | `6.3 MiB` | `5.3 MiB` |

> **Key Takeaway on Optimizers:** Because `10-mod GDN LoRA r=16` uses only **`238.5 MiB`** total with standard PyTorch fused FP32 `AdamW` (and `LoRA-Null` only **`164.2 MiB`**), we **do NOT need 4-bit QLoRA** (which hurts GDN!) and **do NOT need `bitsandbytes` unless pushing `r=32, B=4`**. Standard `torch.optim.AdamW(..., fused=True, betas=(0.9, 0.99), weight_decay=0.01)` with `0.5×` LR on `linear_attn.` is exact, zero-dependency, and fastest on Blackwell! Use `Adafactor` or `torchao` 8-bit `AdamW` only as an optional `~100–200 MiB` relief valve if running `r=32` on `L=1536` Endless prompts.

### 3.2 Complete Peak VRAM Budget on 8,151 MiB GPU (`~7,500 MiB` Usable Under Windows WDDM)

**Why Completion-Only `lm_head` Slicing Is Non-Negotiable (`vocab = 248,320`):**
- Full-sequence FP32 logits (`fwd + bwd`) at `B=2, L=1024`: **`3,880.0 MiB` (`3.79 GiB`)** -> guaranteed OOM/spillover!
- Completion-only slicing (`backbone = model.base_model.model.model`, slice `last_hidden_state[:, :-1][valid_mask]` to the **`~64` completion tokens/sample** BEFORE `lm_head` + fused `F.cross_entropy`): **`242.5 MiB` (`0.237 GiB`)** at `B=2` (**`16.0×` smaller!**) and **`121.2 MiB`** at `B=1`!

| Training Regime (All BF16 Base + `grad_ckpt(use_reentrant=False)` + FLA Triton + Comp-Only `lm_head`) | Base Weights | CUDA Ctx | LoRA + Fused AdamW | Comp-Only Logits (`fwd+bwd`, 64t) | Checkpointed Acts + 1L Recompute (FLA) | Allocator Frag Reserve | **Total Peak VRAM** | **Headroom vs 7.43 GiB Free** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SFT/RFT `r=16`, `B=1, L=800`, `ga=16`** | `3,589 MiB` | `300 MiB` | `239 MiB` | `121 MiB` | `186 MiB` | `350 MiB` | **`4.67 GiB`** | **`+2.76 GiB`** |
| **SFT/RFT `r=16`, `B=2, L=800`, `ga=8` *(Primary)*** | `3,589 MiB` | `300 MiB` | `239 MiB` | `243 MiB` | `372 MiB` | `450 MiB` | **`5.07 GiB`** | **`+2.36 GiB`** |
| **SFT/RFT `r=32`, `B=2, L=1024`, `ga=8`** | `3,589 MiB` | `300 MiB` | `477 MiB` | `243 MiB` | `476 MiB` | `550 MiB` | **`5.50 GiB`** | **`+1.93 GiB`** |
| **SFT/RFT `r=16`, `B=2, L=1536` (Long Endless)** | `3,589 MiB` | `300 MiB` | `239 MiB` | `364 MiB` (96t) | `714 MiB` | `550 MiB` | **`5.62 GiB`** | **`+1.81 GiB`** |
| **Counterfactual Shop DPO (`r=16`, `B=1` seq pair, cached `ref_logp`)** | `3,589 MiB` | `300 MiB` | `159 MiB` (`L08..23`) | `121 MiB` | `238 MiB` (`L=1024`) | `400 MiB` | **`4.70 GiB`** | **`+2.73 GiB`** |
| **TailRL / Online GRPO (`r=16`, `B=2, L=1024`, cached `ref_logp`, chunked KL)** | `3,589 MiB` | `300 MiB` | `90 MiB` (`L13..21`) | `243 MiB` | `476 MiB` | `500 MiB` | **`5.08 GiB`** | **`+2.35 GiB`** |
| *DANGER: Full-seq logits `B=2, L=1024` (NO slicing)* | `3,589 MiB` | `300 MiB` | `239 MiB` | **`3,880 MiB`** | `476 MiB` | `500 MiB` | **`8.77 GiB` (OOM!)** | **`-1.34 GiB`** |

**Mandatory 8 GB Windows Training Guardrails:**
1. Set `os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"` BEFORE importing `torch`.
2. Call `torch.cuda.set_per_process_memory_fraction(0.88)` (caps allocation at `~7.0 GiB` so Windows WDDM never silently spills into system RAM).
3. Always use **length-bucketed mini-batches** (`mega = bs * 32`, sort by length, shuffle batches) — saves `~35%` padding compute with **zero** GDN cross-sample state bleed (skip unpadded sequence packing!).
4. Always delete temporary tensors (`del bb_out, shift_h, shift_logits, loss`) right after `.backward()`, and call `gc.collect(); torch.cuda.empty_cache()` **outside** any `except` block (active tracebacks pin GPU frames!).
5. For DPO / GRPO: **NEVER load a second reference model into VRAM!** Pre-compute scalar `ref_logp` on the exact pair/rollout bank under `torch.inference_mode()` before updating the LoRA weights (`0 MiB` extra VRAM!).

### 3.3 Projected Training Steps/Min & Wall-Clock Time (RTX 5070 Laptop + FLA Triton)

**First-Principles FLOP + Measured-Kernel Derivation:**
- Active non-embedding parameters: `1.882B - 0.509B = 1.373B`.
- With `gradient_checkpointing` ON (1 fwd + 1 recompute fwd + ~1.5 bwd with frozen base weights): `~6.5 × 1.373B ≈ 8.92 GFLOPs/token`.
- One micro-batch (`B=2, L_avg=750`, length-bucketed -> `1,500` tokens): `13.38 TFLOPs`.
- At realistic laptop RTX 5070 sustained Blackwell Tensor Core throughput (`~22–32 TFLOPS` effective at 80–100W TGP) + measured FLA GDN Fwd+Bwd (`29.7 ms` + `15 ms` recompute across 18 layers) + Python/norm overhead (`~80 ms`):
  - **Projected micro-batch time (`B=2, L=750`):** **`~0.65–0.90 s/micro-batch`** (`~1,670–2,300 tok/s`, or `~0.33–0.45 s/turn`).
  - **Projected optimizer update speed (`eff_bs = 16`, i.e., `B=2, grad_accum=8`):** **`~5.2–7.2 s/step`** = **`~8.3–11.5 steps/min`** (`~133–185 turns/min`).

| Training Pass (`eff_bs=16`, `L_avg≈750`, FLA Triton ON) | Optimizer Steps | Projected Wall-Clock (RTX 5070 8 GB) | Pure-PyTorch Fallback (No FLA) |
|---|---:|---:|---:|
| **2,000 turns (1 epoch, Specialist / RFT pass)** | `125` | **`~11–15 min`** | `~18–24 min` |
| **5,000 turns (1 epoch, High-Score RFT / Modular SFT)** | `312` | **`~27–38 min`** | `~44–60 min` |
| **10,000 turns (1 epoch, Full Cold-Start SFT)** | `625` | **`~54–75 min`** | `~88–120 min` |
| **Counterfactual Shop-Rollback DPO (`60` pairs, 1 epoch)** | `8` | **`~1.2–1.8 min`** | `~2.2–3.2 min` |
| **Held-Out Eval (`20` full-run seeds, `bs=16`, FLA ON)** | — | **`~2.5–3.8 min`** | `~8–12 min` |

*(All projections marked clearly as estimates; Hour 0.2 runs a 60-second empirical calibration micro-benchmark to measure exact local `tok/s` and `s/step` under this laptop's thermal envelope before locking batch sizes.)*

---

## 4. Hybrid Weight-Space Programming + Small-LM Training Architecture (2025–2026 SOTA)

### 4.1 Explicit Guardrails: Already-Falsified Traps We Will NOT Repeat

| Falsified Method (Verified Locally) | What Happened | What We Do Instead |
|---|---|---|
| **Spectral Surgery (`arXiv:2603.03995`) optimizing 3,072 SVs on small cal CE** | Halved cal loss (`0.469->0.244`) but crashed `full_run` (`9.60->7.05`, `5%->0%` win) by overfitting rank-1 formatting. | Validate EVERY weight edit on **end-to-end closed-loop held-out rollouts**, never offline CE loss alone. |
| **Unconstrained single-phase Shop RL (`Hyd-C1` / `Amb-PRM`)** | Crashed `full_run` `9.60->4.75` and `blind_gym` `92%->86%` due to `L20..L23` collision (`cos=+0.922`, `12.2×` random). | **Depth-separate Shop (`L08..L18 gate_proj` + `in_proj_z`) from Blind (`L19..L23 down_proj`)** + **`LoRA-Null`** frozen `A`. |
| **Multi-turn negative-gradient policy gradients (`train_rollback_grpo.py`)** | Assigning negative credit to 28 stochastic turns regressed `v4` (`12.95->11.20`, `20%->15%` win). | Use **same-state Counterfactual DPO** (`(s, y_high, y_low)`) + **Tail-Weighted Positive Expert Iteration (`TailRL`/`ReST-EM`)**. |
| **Naive `lora_A` / `lora_B` separate averaging** | Creates cross-terms $B_i A_j$ that corrupt merged weights. | Use **exact FP32 deltas** $\Delta W_k = \frac{\alpha_k}{r_k} B_k A_k$ + **Anchor-stabilized `KnOTS-TIES`** or **depth-disjoint direct sum**. |
| **Editing GDN recurrence gates (`in_proj_a/b`, `conv1d`, `A_log`, `dt_bias`), untying `lm_head`, or 4-bit QLoRA** | Recurrent instability, `+508M` param blowup, elevated GDN quantization drift. | Strictly freeze recurrence gates, keep `tie_word_embeddings=True`, always train/edit in **BF16/FP32**. |

---

### 4.2 Pillar A — Pre-Training / Initialization WSP (`AlphaEdit` Warm-Seed + `LoRA-Null`)

1. **Zero-SGD Pre-SFT Reflex Unblocking (Cold-Start Track Only):**
   - Stock `Qwen/Qwen3.5-2B` wastes early SFT gradient steps unlearning three stubborn reflexes: `[0,1,2]` card-index counting, `buy_card(0)` shop spam, and `16.1%` self-sabotaging `sell_card(jokers, 0)`.
   - Seeding the backbone out-of-place with our verified 0-SGD `AlphaEdit` (`results/best_pure_wsp_delta.pt`, already `96%` `blind_gym` in 0 s) or `Exp 6` depth-separated WSP cleanly suppresses these reflexes at **Minute 0** before LoRA SFT even starts.
2. **`LoRA-Null` (2025) Null-Space Frozen-`A` Initialization for All Specialist & High-Score Adapters:**
   - Standard LoRA initializes $A \sim \mathcal{N}$ isotropically across all `2048`/`6144` dimensions, causing specialist high-score fine-tuning to overwrite Ante 1–8 survival circuits.
   - **Exact Algorithm (runs in `<30 s` on GPU/CPU per adapter):**
     1. Collect input activations $K_{\text{preserve}} \in \mathbb{R}^{d_{\text{in}} \times N}$ at every target module over a balanced set of **preserved survival turns** (`128` Ante 1–8 winning hand/boss turns + `96` neutral sentences from `wsp_ops.GENERAL_CALIBRATION_CORPUS`).
     2. Compute SVD of $K_{\text{preserve}} K_{\text{preserve}}^\top = U \Sigma U^\top$; keep top-$m$ singular vectors $U_m$ explaining `90%–95%` of preserved activation variance, and form the orthogonal projector $P_{\text{null}} = I - U_m U_m^\top$.
     3. Initialize $A_{\text{spec}} \leftarrow \text{orth}(A_{\text{init}} P_{\text{null}})$ (or top-$r$ right singular vectors of $W_{\text{base}} P_{\text{null}}$) and **set `A_spec.requires_grad = False`** (train ONLY `B_spec`, combining `LoRA-Null` + `LoRA-FA`!).
   - **Double Guarantee:**
     - **Mathematical zero-forgetting:** $\Delta W_{\text{spec}} K_{\text{preserve}} = B_{\text{spec}} (A_{\text{spec}} K_{\text{preserve}}) \approx 0$.
     - **31%–41% lower VRAM & faster backward:** Only `B` receives gradients and AdamW states (`164.2 MiB` vs `238.5 MiB` at `r=16`).

---

### 4.3 Pillar B — Depth-Separated Modular Skill LoRAs + Weight-Space Souping (`KnOTS-TIES` / `DARE-TIES`)

Directly exploits our verified `Qwen3.5-2B` mechanistic anatomy (`adapter_comparison_report.md` & `neuron_level_audit.md`):
- **`L00..L07`:** Token parsing & card/state reading (`>95%` shared across phases -> trained in Anchor `A_0`, frozen during specialist RL/DPO).
- **`L08..L18` (`mlp.gate_proj` + `linear_attn.in_proj_z`):** Carries `42%` of SFT energy, ultra rank-1–2 (`srank = 1.25–2.57`), and **Shop vs Blind are `100%` neuron-disjoint (`0/20`, $\rho = -0.006$)** with near-orthogonal subspaces (`1.7×–2.3×` random)!
- **`L13..L21`:** High-leverage strategic & reasoning decision core.
- **`L19..L23` (`mlp.down_proj` + `self_attn.{v_proj, o_proj}`):** Motor output writer (`12.2×` Shop/Blind collision at `L23`, `20×–56×` blind-RL convergence).

**Four-Module Composable Adapter Architecture:**

| Adapter | Exact Target Layers & Modules | Rank & Init | Trained Skill & Data | VRAM (`AdamW`) |
|---|---|---|---|---:|
| **Anchor `A_0` (Survival + Format Backbone)** | All 24L, 10-mod GDN (`q/k/v/o`, `in_proj_qkv/z`, `out_proj`, `gate/up/down`), `0.5×` LR on `linear_attn` | `r=16, alpha=32` (or reuse `v3/v5/v6` merged into `W_0`) | Balanced Ante 1–8 survival, Boss rules, `99.9%+` tool legality, compact `v5` `<think>`, exact `TOP PLAYS` obedience | `238.5 MiB` |
| **Specialist `S_econ` (High-Score Econ, Vouchers & Deck-Fixing)** | **`L08..L18` ONLY:** `mlp.gate_proj`, `mlp.up_proj`, `linear_attn.in_proj_z`, `in_proj_qkv` *(avoids high-rank `out_proj` & `L20..L23` motor bottleneck!)* | `r=16`, `LoRA-Null` (frozen `A` orthogonal to `blind_gym` hand turns) | `$25+` interest discipline, Endless vouchers (`Antimatter`, `Director's Cut`, `Retcon`, `Observatory`, `Paint Brush`), Tarot/Spectral deck sculpting (`Death`, `Hanged Man`, `Chariot`, `Justice`, `Deja Vu`, `Cryptid`), econ Jokers (`Mail-In Rebate`, `Perkeo`, `DNA`) | `~64 MiB` |
| **Specialist `S_endless` (Exponential Retrigger Pivot & Copying Topology)** | **`L13..L21` ONLY:** 10-mod GDN (`0.5×` LR on `linear_attn`) | `r=16`, `LoRA-Null` (frozen `A` orthogonal to Ante 1–4 survival turns) | Endless `e10+ -> e50+` win conditions: **Baron+Mime+Steel Red-Seal Kings**, **Triboulet/Idol+Sock/Hack/Dusk+Glass Flush Five**, **Photochad**, **Blueprint/Brainstorm** copy placement, selling flat `+Mult`/`+Chips` to make room for retriggers | `~62 MiB` |
| **Specialist `S_boss_exec` (Boss-Aware & Endless Hand Execution)** | **`L19..L23` ONLY:** `mlp.down_proj`, `self_attn.v_proj`, `self_attn.o_proj` | `r=16`, `LoRA-Null` (frozen `A` orthogonal to Shop states) | Holding Steel/Gold/Blue-Seal cards in hand (NEVER playing Steel Kings under Baron/Mime!), preserving Glass on easy blinds, respecting `The Plant` / `The Psychic` / `The Eye` / `The Mouth` / `Cerulean Bell` | `~18 MiB` |

**Anchor-Stabilized Exact Merging Pipeline (Zero Cross-Term Corruption):**
1. **Disjoint Block Direct Sum (`S_econ` $\oplus$ `S_boss_exec`):** Because `L08..L18` (`gate/up/z/qkv`) and `L19..L23` (`down/v/o`) have **zero overlapping weights**, their exact FP32 deltas add with **0.00% parameter collision**!
2. **`KnOTS-TIES` (Stoica et al., ICLR 2025) on Overlapping Core (`L13..L18` shared by `S_econ`, `S_endless`, and CF-DPO branches):**
   - Compute exact FP32 deltas $\Delta W_k = \frac{\alpha_k}{r_k} B_k A_k$ relative to common ancestor `A_0` (always include `A_0` so late branches never destructively interfere!).
   - Run layer-wise joint SVD on concatenated deltas $[\Delta W_1, \dots, \Delta W_K] = U \Sigma V^\top$ (runs in `<15 s` on 24-core CPU!).
   - Apply **TIES** (trim bottom `30%–50%` magnitudes -> elect consensus sign -> disjoint weighted mean) or **DARE-TIES** inside the SVD-aligned $V^\top$ space, then reconstruct $\Delta W_{\text{merged}} = U \Sigma V_{\text{merged}}^\top$ and commit out-of-place in FP32 -> BF16.
   - Sweep 3–4 merge scalars $(\lambda_{\text{econ}}, \lambda_{\text{endless}}, \lambda_{\text{exec}}) \in \{0.6, 0.8, 1.0, 1.2\}$ on the **dev eval suite** (`~3 min/sweep`!) and keep only strict monotonic improvements.
3. **Optional Post-Merge SVD Denoising (TSV-style):** Test truncating ultra-low-rank `L22.mlp.{gate,down}_proj` delta tails to `k=8..12` ONLY if verified strictly positive on held-out dev rollouts.

---

### 4.4 Pillar C — Tail-Seeking High-Score Self-Play Expert Iteration (`TailRL` / `ReST-EM`) + High-Score Counterfactual DPO

Standard Ante-8 win-rate RL converges to conservative `1e5` Pair/Two-Pair decks (because `1e5` and `1e25` both earn `win = 1.0`). To push `Qwen3.5-2B` to chase **`e10+ / e20+ / e50+`** high scores, we adopt **2026 Tail-Weighted / Risk-Seeking Self-Play** (*TailRL*, late 2026; *ReST-EM / ReST-GRPO*, 2025–2026):

1. **Tail-Seeking High-Score Reward & Trajectory Scoring:**
   - Every rollout runs with **`endless=True`, `max_turns=600`**, tracking `ante_reached`, `blinds_beaten`, `ante8_won`, and `s = log10(max(1.0, max_hand_score))`.
   - **Composite High-Score Objective:**
     $$R(\tau) = 2.0 \cdot \mathbb{I}[\text{ante8\_won}] + 0.15 \cdot \text{blinds\_beaten} + \underbrace{\max(0, s - 4) + 0.35 \max(0, s - 6)^{1.5} + 0.50 \max(0, s - 9)^{1.5}}_{\text{Super-linear Tail High-Score Bonus}}$$
     - Safe `1e5` Pair Ante-8 win (`24` blinds, `s=5.0`): $R = 2.0 + 3.6 + 1.0 = \mathbf{6.6}$
     - Strong `1e8` xMult build (`27` blinds, `s=8.0`): $R = 2.0 + 4.05 + 4.99 = \mathbf{11.04}$
     - Retrigger `1e12` Baron/Idol build (`33` blinds, `s=12.0`): $R = 2.0 + 4.95 + 15.74 = \mathbf{22.69}$
     - Monster `1e20` Endless run (`42` blinds, `s=20.0`): $R = 2.0 + 6.3 + 52.5 = \mathbf{60.8}$
   - **Best-of-$N$ Seed Mining + Quantile-Filtered Weighted RFT (`TailRL` mixture-of-BoN gradient):**
     - Play **`K=4` exploratory rollouts per seed** across `32–48` disjoint seeds (`128–192` full Endless runs/round at `~260–450 tok/s` = `~12–18 min/round`!) using **phase-conditional temperature** (`T_hand=0.15`, `T_shop=0.60`, `T_pack=0.45`).
     - Select ONLY the **best trajectory per seed** IF it beats the current champion's threshold (e.g., `ante8_won` OR top-20% `log10(max_hand)`), weighted by capped exponential tail weight $w(\tau) = \text{clip}\!\left(\exp(0.35 \cdot (s(\tau) - s_{\text{med}})),\ 0.5,\ 6.0\right)$, mixed with **35% Anchor survival replay** to prevent early-game erosion!
     - **CPU-Assisted High-Score Oracle Seeding (24-Core Multiplier!):** While the GPU runs eval/training, 24 CPU threads simultaneously run fast headless `jackdaw` rollouts with a targeted **Endless High-Score Heuristic / Beam Scout** (biased toward `Baron/Mime/Steel Kings`, `Idol/Triboulet/Sock/Glass`, `Photochad`, `Blueprint/Brainstorm`, `Perkeo`, `Retcon/Antimatter`) to harvest **seed-disjoint `e8+–e25+` demonstration trajectories** formatted in exact compact `v5` `<think>` + `<tool_call>` syntax — injecting genuine Endless pivot patterns that a `1e5` Pair policy would otherwise take 10,000 random rollouts to stumble into!

2. **High-Score Counterfactual Shop-Rollback DPO (`~90 seconds` per round!):**
   - Upgrades `balatro-qwen-rl/scripts/train_counterfactual_dpo.py` (which already jumped `Qwen3.5-2B` from `30% -> 34%` cold / `45.8%` batch peak in seconds of training!) with **three high-score triggers**:
     1. **Death Rollback (Ante 2–12):** Roll back to the preceding shop snapshot, run `K=4` short retries (`+3` blinds).
     2. **Score-Plateau Rollback (Ante 6–12):** Whenever a run wins Ante 8 with `max_hand < 1e7` (or stalls in Ante 9–11), roll back to the highest-impact shop containing an **S-tier Endless pivot piece** (`Baron`, `Mime`, `Blueprint`, `Brainstorm`, `Triboulet`, `Idol`, `Perkeo`, `DNA`, `Sock & Buskin`, `Photograph`, `Hanging Chad`, `Retcon`, `Antimatter`, `Director's Cut`, `Cryptid`, `Deja Vu`, `Chariot`, `Death`) and branch `K=4` retries!
     3. **Preference Condition:** Harvest exact `(same state s, y_high, y_low)` whenever `y_high != y_low` AND `(R_high - R_low >= 2.0)` OR `(delta_log10_hand >= +1.2 and delta_blinds >= 0)`.
   - Train 1 epoch of KL-anchored DPO (`beta=0.20`, `sft_weight=0.35`, `lr=8e-6`, `0.5×` on GDN, **layer-gated to `L08..L21`**, `grad_accum=8`, cap `pref_acc <= 72%` to avoid small-bank overfitting) in **`~90 seconds`**, followed immediately by a `~3-minute` dev-suite monotonic ratchet check!

---

### 4.5 Pillar D — Post-SFT/RFT Surgical 0-SGD Weight-Space Programming (Instant Autopsy Patching)

After RFT/DPO milestones, run a **2-minute automated CPU autopsy** over full turn-by-turn dev transcripts to rank the top systematic high-score mistakes, then fix them with **0-SGD weight patches** (`<2 min` to compute + `~3 min` to verify monotonically!):

| Systematic High-Score Failure Mode (from Rollout Autopsy) | Surgical 0-SGD WSP Operator | Exact Target Weights | Null-Space Protection $U_m$ |
|---|---|---|---|
| **1. Selling S-tier Endless Jokers** (`Baron`, `Mime`, `Blueprint`, `Brainstorm`, `Perkeo`, `Triboulet`, `Idol`, `DNA`) | **`Dormant-SwiGLU`** (4–8 dormant neurons) + **`Steer2Edit`** rank-1 suppression of `sell_card` on protected-Joker states | `L20.mlp.{gate,up,down}_proj` (`dormant`) + `L18/L21 linear_attn.in_proj_z` | Neutral corpus + legitimate weak-Joker sell states (`K_legit_sell`) |
| **2. Misplaced `Blueprint` / `Brainstorm`** (not copying best xMult / retrigger / econ Joker) | **`AlphaEdit` Depth-Separated Shop Patch** (`rank_k=4..8`, contrastive `oracle_hint - bare`) | `L08..L18 mlp.gate_proj` + `linear_attn.in_proj_z` | Neutral corpus + clean non-Blueprint shop states |
| **3. Mis-ordered `+Mult` left of `xMult`** (ignoring `ORDER HINT` -> `swap_joker`) | **`Dormant-SwiGLU` IF-THEN Trigger** (`IF "ORDER HINT" THEN push swap_joker` logit direction accounting for `1 + rms_weight`) | `L20.mlp.{gate,up,down}_proj` (6 verified dormant neurons) | Orthogonalized against non-hint shop/hand states (exact `SiLU ≈ 0` off-trigger) |
| **4. Skipping Mandatory Endless Vouchers** (`Retcon`, `Director's Cut`, `Antimatter`, `Observatory`, `Blank` when `money >= $25+$10`) | **`AlphaEdit` Null-Space Patch** + **`Dormant-SwiGLU`** | `L18.mlp.{gate,up,down}_proj` + `L12..L16 mlp.gate_proj` | Neutral corpus + low-cash (`<$25`) shop states |
| **5. Playing `Steel` / `Red Seal` Kings instead of holding them** (when `Baron`/`Mime` active) or wasting `Glass` on easy Small Blinds | **`AlphaEdit` Motor Patch** (`L19..L23 mlp.down_proj`) + **`neuron-lens`** pole check (`qwen3.5-2b/neurons/labels/L19..L23.parquet`) | `L19..L23 mlp.down_proj` | Neutral corpus + normal non-Steel `blind_gym` winning hands |
| **6. Premature `next_round` with `$45+` cash & open scaling slots** in Ante 5–12 | **`Steer2Edit` Component-Level Rank-1 Fold** on `in_proj_z` + `gate_proj` (`L13..L18`) | `L13..L18 mlp.gate_proj` + `in_proj_z` | Neutral corpus + low-cash `next_round` states (`<$25`) |

**Mandatory 4-Gate Monotonic Verification for Every 0-SGD Edit:**
1. **Target bug drops** (`>= 70%` relative reduction on autopsy triggers).
2. **End-to-end dev rollouts improve monotonically** (higher composite score / `log10(max_hand)` AND non-regressing Ante-8 win rate).
3. **Matched-norm random null-space control** (`make_depth_separated_random_control` in `run_exp6_depth_separated_gate_wsp.py`) confirms `~0` gain (proving genuine causal mechanism).
4. **Collateral safety gate:** `neutral_ppl` drift `< +0.15`, `KL_vs_anchor < 0.03`, `legal_action_rate >= 99.5%`. Any edit failing ANY gate is **reverted immediately in `<0.1 s`** via `BaseWeightStore.restore()`.

---

## 5. Concrete 12-Hour Time-Budgeted Engineering & Execution Plan

### 5.1 Seed Quarantine & Evaluation Discipline (Zero Leakage!)

| Seed Split | Seed Range (`BQL{seed:06d}`) | Purpose | Rule |
|---|---|---|---|
| **Training / Self-Play / Mining** | `20000–49999` (disjoint blocks per round) | CPU oracle harvest, Self-Play RFT, Counterfactual DPO, WSP calibration pairs | Never evaluated for model selection. |
| **Dev Ratchet Suite (`dev24`)** | `15000–15023` (`24` seeds, `endless=True`, `max_turns=600`) | Fast `~3–4 min` monotonic champion ratchet after every SFT, DPO, Merge, and WSP edit | Tracks `Ante-8 Win %`, `Mean Blinds`, `Mean log10(MaxHand)`, `P90 log10(MaxHand)`, `Peak Hand`, `Legal %`. |
| **Cold Quarantined Test Suite (`test50`)** | `10000–10049` (`50` seeds, `endless=True`, `max_turns=600` + Ante-8 checkpoint metrics) | **Touch ONLY TWICE:** Hour 0 baseline (or Anchor) and Hour 11.5 Final Champion! | Comparable 1-to-1 with prior `balatro-qwen-rl` `v5`/`v6` benchmarks (`10000–10049`) + adds Endless high-score ceiling! |

### 5.2 Dual Starting-Point Option (Cold Start vs Warm Start)

- **Track A (Strict Cold Start from Stock `Qwen/Qwen3.5-2B`):** Full 12-hour schedule below (`Hours 0.0 -> 12.0`).
- **Track B (Warm Start from Verified Local `ambition30k_v3_gdn_sft` or Drive `v5/v6` Survival Anchor):** Skips Hour 1.5–3.0 Cold-Start SFT (`~1.5–2.0 hr` saved!), immediately reallocating those 2 hours into **2 extra rounds of Endless High-Score Self-Play RFT + CF-DPO + `S_endless` Specialist Souping** (expected higher `e15+–e50+` ceiling!).

---

### 5.3 Hour-by-Hour 12-Hour Schedule (Single Local RTX 5070 8 GB + 24-Core CPU)

| Time Window | Phase | GPU Workload (`VRAM Budget`) | Parallel 24-Core CPU Workload | Deliverables & Strict Exit Gate |
|---|---|---|---|---|
| **H 0.0 – 0.5** *(30 min)* | **Phase 0: Fast Venv, FLA Verification & Throughput Calibration** | Stand up `balatro_2b_highscore\.venv` (`triton-windows 3.8.0` + `fla 0.5.2` + `jackdaw 1.3.0`). Run **2-min micro-benchmark**: verify FLA Triton active, test `bs=16` inference `tok/s`, test `liger-kernel` & 5-min `torch.compile` decode check, test `B=2, L=1024` SFT step VRAM (`<= 5.6 GiB`). | Copy/adapt un-blindfolded `v5` renderer + Endless high-score hints (`Steel/Glass/Red Seal` tags, `Blueprint/Brainstorm` neighbor indicator, `Boss` rules, `ORDER HINT`, `GOAL: HIGH_SCORE_ENDLESS`) into `balatro_2b_highscore/src/`. Run CPU unit tests (`<5 s`). | Verified **`>= 250 tok/s`** inference at `bs=16` (`<5.8 GiB`), verified **`<= 5.6 GiB`** SFT step, `100%` passing CPU env tests. |
| **H 0.5 – 1.5** *(60 min)* | **Phase 1: Baseline + Pre-SFT 0-SGD WSP Seed + CPU Oracle Data Forge** | Run Stock `Qwen3.5-2B` baseline on `dev24` (`~3.5 min`). Compute/verify **Neutral + Survival Null-Space Bases** (`U_m` for `L08..L23`, `~4 min`, saved to `cache/`). Apply **0-SGD WSP Pre-Seed** (`best_pure_wsp_delta.pt` / `Exp 6` depth-sep) & verify on `dev24` (`~4 min`). *If Warm-Start Track B: evaluate `v3`/`v5`/`v6` anchor on `dev24` (`~4 min`) and jump ahead to Phase 3!* | **24-Core CPU Parallel Data Forge (~45 min wall-clock -> `10,000+` clean turns!):** Run multi-process headless `jackdaw` rollouts on seeds `20000–24999` using a **High-Score Endless Heuristic + 1-Step Lookahead/Beam Scout** (combining `Ambition` Pair survival + explicit Endless pivots: `Baron+Mime+Steel`, `Idol/Triboulet+Sock+Glass`, `Photochad`, `Blueprint/Brainstorm`, `Retcon/Antimatter`, exact `preview_play` plays). Filter strictly for **Ante-8 wins & `>1e6` high-score runs** formatted in compact `v5` `<think>` (`~45–60 tok`). | `data/anchor_sft_8k.jsonl` (balanced Ante 1–8 + Endless-ready), `data/econ_shop_3k.jsonl` (shop/voucher/deck-fixing), `data/endless_pivot_3k.jsonl` (`>1e7` retrigger/copying/Steel-hold traces). |
| **H 1.5 – 3.0** *(90 min)* | **Phase 2: Anchor `A_0` BF16 10-Mod GDN SFT** *(Cold-Start Track A)* | Train **Anchor `A_0`**: `10-mod GDN LoRA r=16, alpha=32`, `B=2, grad_accum=8 (eff_bs=16)`, `lr=1.5e-4` (`0.5×` on `linear_attn`), `1` epoch on `~8,000` balanced high-score-ready turns (`~50–60 min`, **`5.1 GiB` peak**), saving checkpoints every `150` steps (`lora_upd{N}`). Eval `dev24` (`~3.5 min`) + full transcript logging! | Continue CPU **Endless Mega-Seed Mining** (`seeds 25000–34999`) specifically hunting extreme **`e10+ / e15+ / e25+`** retrigger seeds & extracting clean contrastive `(bare, oracle)` pairs for `S_endless` and Phase 6 WSP! Download `neuron-lens` 2B parquets (`L04, L13, L18–L23`, ~8 MB total). | Anchor `A_0` passes **`>= 99.5%` legal**, **`>= 95%` `blind_gym`**, strong Ante-8 survival on `dev24`! Save immutable FP32 `A_0` checkpoint. |
| **H 3.0 – 4.5** *(90 min)* | **Phase 3: Depth-Separated `LoRA-Null` Modular Specialists (`S_econ` & `S_endless`)** | 1. Extract `A_0` survival hand-play activations (`~3 min`) -> build **`LoRA-Null` frozen-`A` projectors** (`~2 min`).<br>2. Train **`S_econ`** (`L08..L18` `gate_proj, up_proj, in_proj_z, in_proj_qkv`, `r=16`, `LoRA-Null`, `~3,000` high-score shop/voucher/deck-fix turns, `lr=1e-4`, **`4.8 GiB` peak**, **`~18 min`**).<br>3. Train **`S_endless`** (`L13..L21` 10-mod GDN, `r=16`, `LoRA-Null`, `~3,000` tail-weighted `>1e7` Endless pivot & Steel-hold turns, `lr=8e-5`, **`4.9 GiB` peak**, **`~18 min`**).<br>4. Train **`S_boss_exec`** (`L19..L23` `down_proj, v_proj, o_proj`, `r=16`, `LoRA-Null`, `~2,000` Boss + Steel/Glass hand turns, **`~10 min`**).<br>5. Run **Anchor-Stabilized `KnOTS-TIES` + Depth-Disjoint Merge Sweep** (4 merge configs evaluated on `dev24`, `~15 min`). | Run **Autopsy #1** on `A_0` `dev24` transcripts to catalog top failure modes (Baron sells, Blueprint errors, voucher skips, Steel plays) and generate exact error-frequency scoreboard. | Merged **Champion `C_1`** (`A_0 ⊕ KnOTS-TIES(S_econ, S_endless) ⊕ S_boss_exec`) strictly beats `A_0` on `dev24` composite high-score & `P90 log10(MaxHand)` with `0%` `blind_gym` erosion! |
| **H 4.5 – 7.5** *(3.0 hr)* | **Phase 4: Tail-Seeking Self-Play Expert Iteration (`TailRL` / `ReST-EM`, 3 Rounds)** | **3 iterative 60-min rounds** (out-of-place merged `C_k` at `bs=16`, `~260–450 tok/s`):<br>• **Harvest (`~22 min/round`):** `48` disjoint seeds × `K=4` Endless rollouts (`192` runs/round, `T_shop=0.60, T_hand=0.15, T_pack=0.45`, `max_turns=600`).<br>• **Filter & Tail-Weight (`<1 min`):** Keep Qwen's OWN top-performing & `>1e7 / >1e10+` breakthrough runs, weighted by capped exponential tail score $w(\tau)$, mixed with `35%` `C_1` anchor replay (`~2,500–4,000` turns/round).<br>• **Positive Tail-RFT (`~20–25 min/round`):** 1 epoch `r=16` (`L08..L21`, `lr=3e-5`, `0.5×` GDN, **`5.0 GiB` peak**).<br>• **Ratchet (`~3.5 min/round`):** Eval `dev24` greedy + log full transcripts. Promote ONLY on strict monotonic improvement; else rollback! | During GPU RFT updates, CPU runs **Autopsy & Failure-Tagging** on the latest `192` self-play runs to identify exact high-score ceiling bottlenecks (e.g., Ante 9–12 deaths, missed `Retcon` on `The Plant`, mis-copied `Blueprint`) and prepares targeted rollback snapshots for Phase 5. | **Champion `C_2`**: Verified leap in **self-generated** `Mean/P90/Max log10(MaxHand)` and `Ante-8 Win %` on `dev24`, with full self-play archive saved. |
| **H 7.5 – 9.5** *(2.0 hr)* | **Phase 5: High-Score Counterfactual Shop-Rollback DPO (4 Fast Rounds)** | **4 iterative 30-min rounds** (`~18 min` harvest+rollback + **`~1.5 min` DPO train** + `~3.5 min` `dev24` ratchet!):<br>• Play `48` fresh seeds (`bs=16`) recording key shops (Ante 2–12 deaths + Ante 6–12 score-plateau pivot shops containing S-tier Endless Jokers/Vouchers).<br>• Roll back top `32` pivot/death shops × `K=4` short retries (`+3` blinds or `+1.2 log10(MaxHand)` jump) to harvest `30–70` crisp `(s, y_high, y_low)` pairs.<br>• Cache exact scalar `ref_logp` (`0` extra VRAM), run 1-epoch **KL-anchored DPO + `0.35×` SFT anchor** (`beta=0.20, lr=8e-6, L08..L21`, `pref_acc <= 72%`, **`4.7 GiB` peak**, **`~90 s`**!).<br>• Strict monotonic `dev24` ratchet + `optimizer.state.clear()` on rollback; also test **`KnOTS-TIES` soup** of best Phase 4 + Phase 5 checkpoints! | Run **Deep Autopsy #2** across all `dev24` + self-play transcripts of `C_3`, ranking every remaining high-score mistake by frequency × lost `log10(score)`, and building clean `(bare, oracle_fix)` calibration pairs (`30–80` per bug) + dormant neuron masks for Phase 6 WSP! | **Champion `C_3`**: Crisp shop/pivot/order decision boundary; higher Ante-8 win rate AND higher Endless scaling (`e10+ / e15+ / e20+` breakthroughs on `dev24`)! |
| **H 9.5 – 11.0** *(90 min)* | **Phase 6: Post-RL Surgical 0-SGD Weight-Space Programming Loop** | Starting from immutable FP32 `C_3` (`BaseWeightStore`), apply & monotonically test **up to 6 targeted 0-SGD WSP patches** (`~12–15 min` each including matched-norm random control + `neutral_ppl` + `dev24` rollout!):<br>1. `Dormant-SwiGLU` (`L20`): Stop selling S-tier Endless Jokers (`Baron/Mime/Blueprint/Brainstorm/Perkeo/Triboulet/Idol`).<br>2. `Dormant-SwiGLU` (`L20`): Enforce `ORDER HINT` (`+Mult` left of `xMult`) & `Blueprint/Brainstorm` optimal copy placement.<br>3. `AlphaEdit` (`L08..L18 gate_proj + in_proj_z`): Redeem Endless vouchers (`Retcon`, `Director's Cut`, `Antimatter`, `Observatory`) when cash $\ge \$35$.<br>4. `AlphaEdit` (`L19..L23 down_proj`): Hold `Steel`/`Red Seal` Kings under `Baron/Mime` & conserve `Glass` on easy blinds.<br>5. `Steer2Edit` (`L13..L18` + `neuron-lens` 2B poles): Suppress premature `next_round` when holding `$45+` cash with open pivot slots.<br>6. Clean SVD tail-denoising sweep (`L22 MLP` `k=8, 12, 16`) — keep ONLY if strictly positive on `dev24`! | CPU verifies exact null-space orthogonality (`||dW U_m||_F < 1e-5`), computes matched-norm random controls, queries `neuron-lens` 2B parquets for edited units' human-readable labels, and logs exact before/after failure-rate tables. | **Final Champion `C_final`**: Every kept 0-SGD patch passes all 4 monotonic gates (bug fixed, `dev24` improved, random control `~0`, `neutral_ppl` drift `< +0.15`, `legal >= 99.5%`). |
| **H 11.0 – 12.0** *(60 min)* | **Phase 7: Final Quarantined Cold-Test Benchmark (`test50`) & Ablation Report** | Run **ONE clean final evaluation** on the strictly quarantined **`50` cold seeds (`10000–10049`, `endless=True`, `max_turns=600`)** for:<br>1. **Stock `Qwen3.5-2B`** (reference, or reuse verified baseline)<br>2. **Anchor `A_0`** (pre-modular / pre-RL baseline)<br>3. **`C_3`** (pre-WSP trained champion)<br>4. **`C_final`** (Full Hybrid WSP + Modular LoRA + Tail-RFT + CF-DPO + Surgical WSP Champion) *(~4 × 9 min = ~36 min at `bs=16`)*<br>Plus `neutral_ppl`, `KL_vs_stock`, `blind_gym (50)`, and matched-norm random control verification (`~10 min`). | Aggregate full turn-by-turn transcripts, score distributions (`Ante-8 Win %`, `Mean/Median/P90/Max Hand Score`, `Mean Blinds`, `Mean Ante`, `Legal %`), top winning Endless run replays, and write final reproducible report + clean exported FP32/BF16 LoRA & WSP deltas. | Complete, auditable, zero-leakage benchmark table & final artifact bundle inside `balatro_2b_highscore/results/`. |

---

### 5.4 Risk Register & Fast Fallbacks (Zero Wasted Hours)

| Potential Failure / Bottleneck | Detection Window | Instant Mitigation / Fallback |
|---|---|---|
| **Windows WDDM VRAM spillover (`>7.2 GiB`) silently slowing training `10×`** | Hour 0.2 (60s calibration) | Enforce `set_per_process_memory_fraction(0.88)`, drop `B=2 -> B=1, grad_accum=16` (`4.67 GiB` peak!), or enable `LoRA-Null` frozen-`A` (`-74 MiB`). |
| **`torch.compile` graph breaks or slow recompiles on hybrid GDN cache** | Hour 0.2 (max 5-min timebox!) | Disable `torch.compile` immediately; rely on **`fla` Triton eager + `bs=16` + `liger-kernel`** (`~260–360 tok/s`, already `~3×` faster than baseline!). |
| **`liger-kernel` Triton API mismatch with `triton-windows 3.8.0`** | Hour 0.2 (30s smoke test) | Skip `liger-kernel` (`--no-liger`); completion-only `lm_head` slicing ALREADY solves the `248k`-vocab VRAM spike completely! |
| **Laptop thermal throttling during sustained 12-hr GPU load** | Ongoing (log `tok/s` & `s/step` every update) | Interleave `3–5 min` CPU-heavy autopsy / SVD merge / data filtering pauses between training rounds; monitor `nvidia-smi --query-gpu=temperature.gpu,power.draw` in log lines. |
| **Tail-RFT overfits to 1–2 lucky `e20` seeds & hurts Ante 1–4 survival** | Every `dev24` ratchet (`3.5 min`) | Strict **monotonic ratchet** (`rollback` automatically if `Ante-8 Win %` drops `> 4%` or `blind_gym < 96%`), cap trajectory tail weight at `6.0×`, maintain `35%` Anchor survival replay, and use `LoRA-Null` frozen-`A`. |
| **Counterfactual DPO overfits small pair bank (`pref_acc > 75%`)** | Every DPO round (`90 s`) | Strictly 1 epoch, `lr=8e-6`, `beta=0.20`, `sft_weight=0.35`, `L08..L21` layer-gating, and `optimizer.state.clear()` on ratchet rollback. |
| **Self-play fails to discover `e10+` pivots organically by Hour 5** | Hour 4.5 checkpoint | Lean on **24-core CPU High-Score Oracle Scout** (Phase 1–2) + **Phase 5 Pivot-Shop Counterfactual Rollbacks** (forcing `K=4` retries whenever `Baron`/`Mime`/`Blueprint`/`Idol`/`Triboulet` appear in shop!) to seed the exact exponential build trajectories directly into RFT/DPO. |

---

## 6. Summary of Exact Verified Constants for Engineers

- **Active Venv to Create:** `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore\.venv`
- **Mandatory Fast Kernel Pair (Verified on This RTX 5070 `sm_120`):** `triton-windows==3.8.0.post28` + `flash-linear-attention==0.5.2` + `fla-core==0.5.2` + `einops==0.8.2` + `torch==2.11.0+cu128`
- **Local Jackdaw Wheel:** `<USER_HOME>\.gemini\antigravity\scratch\balatro-bot\wheels\jackdaw-1.3.0-cp312-abi3-win_amd64.whl`
- **Base Model (`HF Cache`):** `Qwen/Qwen3.5-2B` (`1,881,825,088` params, `3,589.3 MiB` BF16, `tie_word_embeddings=True`)
- **Tier-1 10-Module GDN LoRA Targets:** `["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"]` (`0.5×` LR on `linear_attn.`; strictly freeze `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`)
- **Depth-Separated Routing:** Shop/Econ/Vouchers -> `L08..L18` (`mlp.gate_proj`, `mlp.up_proj`, `linear_attn.in_proj_z`, `in_proj_qkv`); Endless Pivot -> `L13..L21` (`LoRA-Null`); Hand/Boss Execution -> `L19..L23` (`mlp.down_proj`, `self_attn.v_proj`, `self_attn.o_proj`)
- **Safe Local VRAM Envelope:** Inference `bs=16, L<=1536` (`~5.2–5.9 GiB`), Training `r=16, B=2, ga=8, L<=1024` (`~5.1–5.5 GiB`), Hard Cap `set_per_process_memory_fraction(0.88)` (`~7.0 GiB`).
