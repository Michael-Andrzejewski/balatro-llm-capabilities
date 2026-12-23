# Target Model, Hardware & Balatro Environment Reconnaissance

**Date:** 2026-12-11  
**Workspace:** `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\`  
**Constraint:** All existing projects (`balatro-qwen-rl`, `balatro-bot`, `[LAB_NAME]`, `C:\ml`) inspected strictly read-only.

---

## 1. Executive Summary

- **Local GPU:** `NVIDIA GeForce RTX 5070 Laptop GPU` (8,151 MiB VRAM, Driver 591.44, CUDA 13.1, native BF16 supported).
- **Ready-to-Use Python Venv:** `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\.venv\Scripts\python.exe` (Python 3.12.13, `torch 2.11.0+cu128`, `transformers 5.27.0`, `accelerate 1.16.0`, `peft 0.22.0`, `safetensors 0.8.0`, `jackdaw` installed).
- **Cached `<= 2B` Models (all in `<USER_HOME>\.cache\huggingface\hub`):**
  1. **`Qwen/Qwen3.5-2B`** *(Primary Target — Instruct)*: `1.882B` CausalLM params (`3.505 GiB` BF16 weights). Fits comfortably on 8 GB VRAM with **~3.3–4.4 GiB headroom** during batched inference (`bs=8` peak `4.674 GiB` reserved, `99.0 tok/s`, `0.313 s/turn`).
  2. **`Qwen/Qwen3.5-2B-Base`** *(Base twin of primary target)*: Identical `1.882B` CausalLM architecture. Valuable for Instruct−Base diffing, weight-space surgery, and task-vector baselines.
  3. **`Qwen/Qwen3.5-0.8B`** *(Fast Prototyping Target — Instruct)*: `0.752B` CausalLM params (`1.433 GiB` BF16 weights). Runs at `152.2 tok/s` (`0.209 s/turn`, peak `2.438 GiB` reserved at `bs=8`).
- **No `Qwen2.5-1.5B` or `Qwen3-1.7B` cached locally.** Larger cached models (`Qwen3.5-4B` at 9.32 GB, `Qwen3-8B` in `<LOCAL_ML_DIR>/qwen\models\Qwen3-8B`) exceed both the `<= 2B` target and BF16 8 GB VRAM budget.
- **Live Smoke Test Passed:** Loaded `Qwen/Qwen3.5-2B` (and `0.8B`) in BF16 on the local RTX 5070 Laptop GPU, generated a valid `<tool_call>` on `BalatroSkillEnv(mode="blind_gym")` seed `10000`, parsed it via `parse_action()`, and stepped `jackdaw` cleanly.

---

## 2. Hardware & Python Environment Survey

### 2.1 GPU Status (`nvidia-smi`)
| Property | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (WDDM) |
| Total VRAM | 8,151 MiB (~7.96 GiB) |
| Idle VRAM | ~260 MiB (~7.7 GiB free) |
| Driver / CUDA | 591.44 / CUDA 13.1 |
| PyTorch CUDA / BF16 | `cuda=True`, `torch.cuda.is_bf16_supported()=True` |

### 2.2 Local Virtual Environments
| Venv Path | Python | PyTorch | Transformers | PEFT / Accel | `jackdaw` | Notes |
|---|---|---|---|---|---|---|
| `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\.venv\Scripts\python.exe` | 3.12.13 | `2.11.0+cu128` | `5.27.0` | `peft 0.22.0`, `accelerate 1.16.0`, `safetensors 0.8.0` | Installed | **Recommended venv.** Missing `bitsandbytes`, `fla`, `einops`, `triton`, `vllm` (uses PyTorch fallback for GatedDeltaNet via `use_kernels=False`). |
| `<USER_HOME>\.gemini\antigravity\scratch\balatro-bot\.venv\Scripts\python.exe` | 3.12.13 | `2.11.0+cu128` | Missing | Missing | Installed | RL / bot-only venv; no HuggingFace stack. |
| `<USER_HOME>\OneDrive\Desktop\[LAB_NAME]\.venv\Scripts\python.exe` | — | — | — | — | — | Access denied from sandbox; unnecessary given `balatro-qwen-rl\.venv`. |

> **Kernel Note:** Because `causal_conv1d` and `flash-linear-attention` (`fla`) are not installed on Windows, `Qwen/Qwen3.5-*` must be loaded with `use_kernels=False` (as done in `balatro-qwen-rl/src/qwen_agent.py`). Transformers 5.27.0 automatically falls back to exact PyTorch reference implementations (`causal_conv1d_fn`, `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`).

---

## 3. Cached Local Models Survey

### 3.1 Complete Inventory of Local Model Caches
- **`<USER_HOME>\.cache\huggingface\hub`:**
  - `models--Qwen--Qwen3.5-0.8B` (`1.747 GB` on disk, complete) — **`<= 2B` candidate**
  - `models--Qwen--Qwen3.5-2B` (`4.548 GB` on disk, complete) — **`<= 2B` primary candidate**
  - `models--Qwen--Qwen3.5-2B-Base` (`4.548 GB` on disk, complete) — **`<= 2B` base candidate**
  - `models--Qwen--Qwen3.5-4B` (`9.320 GB` on disk, complete) — `> 2B`
  - Partial / config-only / non-LLM repos: `Qwen3.5-9B`, `Qwen3.5-9B-Base`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `openai--gpt-oss-20b` (0 GB safetensors locally), `[REDACTED_UNRELATED_MODEL]`, `[REDACTED_UNRELATED_MODEL]`, `neuronpedia--jacobian-lens`, `stdlogits--rs-lenses-qwen3.5`.
- **`<USER_HOME>\OneDrive\Desktop\[LAB_NAME]\models`:** Contains `registry/` JSON metadata only (`du-adapter-v1.json`, `starting-models.json`), no local weights.
- **`<LOCAL_ML_DIR>/qwen\models`:** Contains `Qwen3-8B/` only (`> 2B`).

### 3.2 Exact Architecture Specs of All Cached `<= 2B` Models

All three cached `<= 2B` models belong to the **Qwen3.5 hybrid GatedDeltaNet + GQA** family (`Qwen3_5ForConditionalGeneration` on disk; loaded as **`Qwen3_5ForCausalLM`** via `AutoModelForCausalLM`, which strips the vision encoder and unused MTP layers).

| Spec | `Qwen/Qwen3.5-2B` (Instruct) | `Qwen/Qwen3.5-2B-Base` | `Qwen/Qwen3.5-0.8B` (Instruct) |
|---|---|---|---|
| HF Snapshot | `15852e8c16360a2f...` | `b1485b2fa6dfa128...` | `2fc06364715b967f...` |
| Total Safetensors Params (VLM + MTP) | `2,274,069,824` (2.274B) | `2,274,069,824` (2.274B) | `873,438,784` (0.873B) |
| Text + MTP Params (on disk) | `1,942,653,248` (1.943B) | `1,942,653,248` (1.943B) | `772,845,888` (0.773B) |
| Vision Params (skipped by CausalLM) | `331,416,576` (0.331B) | `331,416,576` (0.331B) | `100,592,896` (0.101B) |
| **Loaded `AutoModelForCausalLM` Params** | **`1,881,825,088` (1.882B)** | **`1,881,825,088` (1.882B)** | **`752,393,024` (0.752B)** |
| Embed / LM-Head Params (`tie_word_embeddings=True`) | `508,559,360` (0.509B) | `508,559,360` (0.509B) | `254,279,680` (0.254B) |
| `num_hidden_layers` | `24` | `24` | `24` |
| Layer Pattern (`full_attention_interval=4`) | **18 `linear_attention` (GatedDeltaNet) + 6 `full_attention` (GQA)** at layers `3, 7, 11, 15, 19, 23` | Same (18 + 6) | Same (18 + 6) |
| `hidden_size` | `2048` | `2048` | `1024` |
| `intermediate_size` (SwiGLU `silu`) | `6144` | `6144` | `3584` |
| Full Attn Heads (`num_attention_heads` / `num_key_value_heads`) | `8` / `2` (`head_dim=256`, gated `q_proj`) | `8` / `2` (`head_dim=256`) | `8` / `2` (`head_dim=256`) |
| Linear Attn (GatedDeltaNet) Config | `16` K-heads (`dim=128`), `16` V-heads (`dim=128`), `conv_kernel=4` | Same | `16` K-heads (`dim=128`), `16` V-heads (`dim=128`), `conv_kernel=4` |
| `vocab_size` | `248,320` | `248,320` | `248,320` |
| `max_position_embeddings` | `262,144` (MRoPE `theta=1e7`, `partial_rotary_factor=0.25`) | `262,144` | `262,144` |
| `rms_norm_eps` | `1e-6` | `1e-6` | `1e-6` |
| BF16 Weights VRAM (CausalLM loaded) | **`3.505 GiB`** (`3.564 GiB` reserved) | **`3.505 GiB`** | **`1.433 GiB`** (`1.506 GiB` reserved) |

### 3.3 Exact Parameter Names & Shapes for Weight-Space Programming (`Qwen/Qwen3.5-2B`)

Critical architectural detail for weight-space interventions (SVD, LoRA, task vectors, circuit surgery, steering): **75% of layers (18/24) are GatedDeltaNet (`linear_attn`), not standard self-attention!**

- **GatedDeltaNet Layer** (indices `0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22`):
  - `model.layers.{i}.linear_attn.in_proj_qkv.weight`: `[6144, 2048]`
  - `model.layers.{i}.linear_attn.in_proj_z.weight`: `[2048, 2048]` (output gate)
  - `model.layers.{i}.linear_attn.in_proj_a.weight`: `[16, 2048]` (decay gate)
  - `model.layers.{i}.linear_attn.in_proj_b.weight`: `[16, 2048]` (update rate β)
  - `model.layers.{i}.linear_attn.conv1d.weight`: `[6144, 1, 4]`
  - `model.layers.{i}.linear_attn.A_log`: `[16]`, `dt_bias`: `[16]`, `norm.weight`: `[128]`
  - `model.layers.{i}.linear_attn.out_proj.weight`: `[2048, 2048]`
  - `model.layers.{i}.mlp.{gate_proj, up_proj}.weight`: `[6144, 2048]`, `down_proj.weight`: `[2048, 6144]`
  - `model.layers.{i}.{input_layernorm, post_attention_layernorm}.weight`: `[2048]`

- **Full GQA Attention Layer** (indices `3, 7, 11, 15, 19, 23`):
  - `model.layers.{i}.self_attn.q_proj.weight`: `[4096, 2048]` *(2× `8*256` due to Qwen3.5 attention output gating)*
  - `model.layers.{i}.self_attn.k_proj.weight`: `[512, 2048]`
  - `model.layers.{i}.self_attn.v_proj.weight`: `[512, 2048]`
  - `model.layers.{i}.self_attn.o_proj.weight`: `[2048, 2048]`
  - `model.layers.{i}.self_attn.{q_norm, k_norm}.weight`: `[256]`
  - `model.layers.{i}.mlp.{gate_proj, up_proj}.weight`: `[6144, 2048]`, `down_proj.weight`: `[2048, 6144]`
  - `model.layers.{i}.{input_layernorm, post_attention_layernorm}.weight`: `[2048]`

---

## 4. Balatro LLM Evaluation Harness (`balatro-qwen-rl`)

Inspected read-only from:
- `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\src\balatro_text.py`
- `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\src\skill_envs.py`
- `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\src\qwen_agent.py`
- `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\scripts\benchmark.py`

### 4.1 Observation Format (`render_state` in `balatro_text.py`)
Compact ~250–450 token player-view text state (~660 tokens total including `SYSTEM_PROMPT` and chat template). Configurable flags: `include_legal_hint=True`, `include_boss_rules=True`, `include_top_plays=True`.

Example (`blind_gym`, seed `10000`, Red Deck White Stake):
```text
PHASE: selecting_hand | Ante 1/8 | Round 1 | Money: $4 | Hands: 4 | Discards: 4
BLIND: Small Blind | Score: 0 / 300 (Need: 300)
JOKERS (0/5): none
HandLevels: all Lv1
HAND (8): [0] QH [1] 10D [2] 9D [3] 8S [4] 7S [5] 5S [6] 4S [7] 4C
TOP PLAYS (exact):
  1) Pair [6, 7] -> 36
  2) High Card [0] -> 15
Deck(44): S:9 H:12 C:12 D:11 | TopRanks: 2:4 3:4 6:4 A:4 J:4
LEGAL TOOLS: play_hand, discard
```
Additional player-legal annotations rendered when applicable:
- Joker role tags (`[xM]`, `[Retrig]`, `[+M]`, `[+C]`, `[Econ]`, `[Util]`), live scaling values (`now:x2.5M`), and `ORDER HINT` when an `[xM]` Joker sits left of a `[+M]` Joker.
- Exact Boss Blind rules for all 28 bosses, plus `PlayedThisRound` (The Eye) / `MouthLockedHand` (The Mouth) / `FORCED` (Cerulean Bell).
- `TOP PLAYS (exact)` via `game.preview_play()` (<0.2 ms) showing top 4 hand types with `[CLEARS]` / `[BLOCKED:...]` tags.
- `auto_advance_trivial(game)` auto-steps zero-choice `CashOut` and forced single-option `blind_select`.

### 4.2 Action / Tool-Call Format (`parse_action` in `balatro_text.py`)
The model must emit exactly one `<tool_call>` block containing JSON `{"name": "<tool_name>", "arguments": {...}}` (any `<think>...</think>` prefix is stripped before parsing):
- **`blind_select`:** `select_blind`, `skip_blind`, `reroll_boss`
- **`selecting_hand`:** `play_hand` (`{"cards": [i,...]}`), `discard` (`{"cards": [i,...]}`), `use_consumable`, `sell_card`, `swap_joker`
- **`shop`:** `buy_card`, `buy_and_use`, `open_booster`, `redeem_voucher`, `reroll`, `next_round`, `use_consumable`, `sell_card`, `swap_joker`
- **`pack_opening`:** `pick_pack` (`{"index": i, "targets": [...]}`), `skip_pack`

`parse_action()` validates strict `<tool_call>` tag formatting (`format_ok`), tool name (`tool_exists`), argument types/bounds, and dry-runs on `game.clone()` for 100% engine legality (`legal_ok`).

### 4.3 Progressive Benchmark Suites (`BalatroSkillEnv` & `benchmark.py`)
Standard evaluation uses deterministic seeds `BQL{seed:06d}` starting at `seed_start=10000` (unseen eval seeds):
1. **`one_hand_gym`** (1 turn): Pick the highest-scoring legal `play_hand` from 8 cards; reward = `score / optimal_score`, cleared if `>= 95%`.
2. **`blind_gym`** (up to 10 turns; standard eval: 50 episodes, seeds `10000–10049`): Clear Ante 1 Small Blind (300 chips).
3. **`shop_gym`** (up to 12 turns; standard eval: 30 episodes, seeds `10000–10029`): Make shop decisions, then evaluate resulting build via `smart_agent` rollout over the next 2 blinds.
4. **`full_run`** (up to 450 turns; standard eval: 20 episodes, seeds `10000–10019`): Play full Red Deck White Stake run (Ante 1–8). Tracks `mean_blinds_beaten`, `mean_ante`, `win_rate`, `max_best_hand_log10`, `format_valid_rate`, `legal_action_rate`.

### 4.4 Reference Baselines Already Recorded in `balatro-qwen-rl/runs/`
| Run JSON (read-only) | Mode (Seeds) | Clear % | Mean Blinds | Mean Ante | Fmt % | Legal % |
|---|---|---|---|---|---|---|
| `baseline_random_blind_gym.json` | `blind_gym` (10000–10099) | 1.0% | 0.01 | 1.00 | 100.0% | 100.0% |
| `baseline_smart_blind_gym.json` | `blind_gym` (10000–10099) | 98.0% | 0.98 | 1.00 | 100.0% | 100.0% |
| `baseline_smart_shop_gym.json` | `shop_gym` (10000–10049) | 88.0% | 1.60 | 1.00 | 100.0% | 100.0% |
| `baseline_smart_full_run.json` | `full_run` (10000–10049) | 0.0% | 6.30 | 2.64 | 100.0% | 100.0% |
| `stock_qwen35_2b_nothink_blind50.json` | `blind_gym` (10000–10049) | 14.0% | 0.14 | 1.00 | 100.0% | 31.8% |
| `stock_qwen35_2b_nothink_shop30.json` | `shop_gym` (10000–10029) | 90.0% | 1.60 | 1.00 | 100.0% | 61.5% |
| `overnight_v3_step80_blind50.json` | `blind_gym` (10000–10049) | 84.0% | 0.84 | 1.00 | 100.0% | 100.0% |
| `overnight_v6_step40_full20.json` | `full_run` (10000–10019) | 0.0% | 2.40 | 1.45 | 100.0% | 99.8% |

> **Important Eval Hygiene Note:** Earlier `stock_qwen35_2b_*` JSONs in `balatro-qwen-rl/runs/` may predate the `TOP PLAYS (exact)` calculator in `balatro_text.py`. Any weight-space experiment should establish a fresh stock baseline under the exact `render_state()` settings used (and consider evaluating both `include_top_plays=True` and `include_top_plays=False` to separate raw hand-evaluation skill from strategic/shop play).

---

## 5. Local GPU Smoke Test & Iteration Budget

Measured on `NVIDIA GeForce RTX 5070 Laptop GPU` (8 GB VRAM) using `balatro-qwen-rl\.venv`, `dtype=torch.bfloat16`, `use_kernels=False`, `enable_thinking=False`, greedy decoding (`do_sample=False`), `max_new_tokens=128`, `blind_gym` seed `10000` (660 prompt tokens).

| Model | Load Time | Weights VRAM (Alloc / Res) | Batch Size | Throughput (`tok/s`) | Latency (`s/turn`) | Peak VRAM (Alloc / Res) | Free VRAM Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3.5-2B`** | `5.80 s` | `3.505 / 3.564 GiB` | `1` | `24.5` | `1.022 s` | `3.619 / 3.719 GiB` | `~4.2 GiB` |
| **`Qwen/Qwen3.5-2B`** | `5.80 s` | `3.505 / 3.564 GiB` | `4` | `71.2` | `0.393 s` | `3.953 / 4.029 GiB` | `~3.9 GiB` |
| **`Qwen/Qwen3.5-2B`** | `5.80 s` | `3.505 / 3.564 GiB` | `8` | `99.0` | `0.313 s` | `4.393 / 4.674 GiB` | `~3.3 GiB` |
| **`Qwen/Qwen3.5-0.8B`** | `1.90 s` | `1.433 / 1.506 GiB` | `1` | `28.5` | `1.191 s` | `1.538 / 1.600 GiB` | `~6.3 GiB` |
| **`Qwen/Qwen3.5-0.8B`** | `1.90 s` | `1.433 / 1.506 GiB` | `8` | `152.2` | `0.209 s` | `2.269 / 2.438 GiB` | `~5.5 GiB` |

- **Verified `jackdaw` Step (`Qwen/Qwen3.5-2B`, `bs=1`, seed `10000`):**
  - Model output: `<tool_call>\n{"name": "play_hand", "arguments": {"cards": [6, 7]}}\n</tool_call>` (25 tokens)
  - `parse_action()`: `format_ok=True`, `tool=play_hand`, `legal_ok=True`, `err=None`
  - `jackdaw` step: `chips=36/300`, `reward=0.080` (matches Top Play #1 Pair `[6, 7] -> 36`).

### Local Iteration Budget Implications
- **Weight-Space Edit / Eval Loop (`Qwen/Qwen3.5-2B`, `bs=8`):**
  - Model load: ~5.8 s (or <0.2 s for in-place weight edits / LoRA / SVD swaps on an already-loaded GPU model!).
  - `one_hand_gym` (50 seeds, 50 turns): **~16 seconds**.
  - `blind_gym` (50 seeds, ~200 turns): **~60–70 seconds**.
  - `full_run` (20 seeds, ~400–800 turns): **~2–5 minutes**.
- **Memory Budget for Weight-Space Programming:**
  - With `Qwen3.5-2B` taking `3.51 GiB` in BF16, we have **~4.2 GiB** of free VRAM for activation caching, gradient-free probing, SVD/rank-k weight edits, or small LoRA adapters on GPU (or full-model FP32/BF16 weight arithmetic on CPU RAM with fast GPU reload).
  - For fast inner-loop ablations or multi-copy evolutionary/population weight search, `Qwen3.5-0.8B` (`1.43 GiB` BF16, `152 tok/s` at `bs=8`) allows even faster iteration.
