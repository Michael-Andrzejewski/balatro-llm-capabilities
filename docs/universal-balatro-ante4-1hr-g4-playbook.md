# Universal <1-Hour Colab G4 Pure-LLM Balatro Ante-4 Playbook (`Qwen3.5-2B` to `Inkling-2-Mini-Base`)

**Date:** 2026-12-22
**Target Hardware:** Single Google Colab Pro+ **G4** (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, 96 GB / ~95 GB usable GDDR7, 1,792 GB/s bandwidth, ~177 GB host RAM, ~162 GB local NVMe, ~12 vCPUs, ~8–10 CU/hr or ~$0.80–$1.00/hr).
**Hard Constraints:**
1. **100% Pure LLM at scoring/eval time:** Zero external oracle, zero stitched RL neural network (`Aug-2B` disallowed), zero `LogitsProcessor`, and zero `TOP PLAYS` / `preview_play` calculator in the evaluation prompt. Canonical evaluation uses strict vanilla `HumanBalatroEnv` (`jackdaw` v1.3.0, Red Deck `b_red`, White Stake `stake=1`, `Legality.VANILLA`, `invalid_action_mode="retry_then_forfeit"`, greedy `do_sample=False`, `max_new_tokens=256`).
2. **Pure Colab G4 compute:** All data synthesis, training, weight editing, rollouts, and certification run locally on one Colab G4. Zero external training APIs (no Tinker API). The only external API going into the G4 is the frontier LLM instance acting as the autonomous research scientist / orchestrator.
3. **General capability preservation:** The final pure LLM must pass an upgraded general-English preservation gate (zero Balatro/tool-call leakage, zero 4-gram repetition loops `>= 3x`, and low drift `KL_vs_stock < 0.02` on held-out English probes).

---

## 1. Cross-Domain Synthesis: How Modern Capabilities Are Created (Literature + the author's Chats)

Across coding (`SWE-RL`, `R2E-Gym`, `SWE-Smith`, `Open-SWE-Traces`, `DeepSWE`, `SkyRL`), computer-use (`OS-Atlas`, `OpenCUA`, `GUI-R1`, `UI-TARS-1.5/2`), game-playing (`Stream of Search`, `Searchformer`, `SPIRAL`, `GiGPO`, Duke Balatro Two-Policy PPO `arXiv:2610.39049`), and data-efficiency/post-training (`s1`, `LIMO`, `RL's Razor` `arXiv:2509.04259`, `SDFT` `arXiv:2601.19897`, `LoRA Without Regret`), **one universal four-part law** explains how to build a real capability cheaply and quickly:

1. **Execution-verified offline data factories beat human labels by 100x.**
   - Coding and GUI labs do not wait for slow manual traces. They run fast deterministic simulators/verifiers on CPU to synthesize contradiction-free trajectories and exact failure recoveries, then **throw away the simulator aids at test time**.
   - On a Colab G4's 12 vCPUs, `jackdaw` v1.3.0 runs hundreds of seeds per minute at $0 cost. Critically, offline training harvest can call `env._game.preview_play(comb)` to guarantee 100% Joker/Boss/Hand-Level exact combat labels, while the student sees **only raw vanilla `HumanBalatroEnv` observations** (zero `TOP PLAYS` at train or eval time).
2. **A terse computational scratchpad turns multi-step combinatorial search into 1-hop text copying.**
   - *Verified from the author's runs:* Without `TOP PLAYS`, 1-pass compact action templates (`c155`) collapsed `Qwen3.6-35B` to `0.81` blinds/seed because an LLM cannot execute 8-card poker combinatorics in a single forward pass. Conversely, free-form prose STaR (`c151–c154b`) suffered `55%–90%` rejection bias and slow `384–512` token turns.
   - *Verified breakthrough (`inkling_balatro_3usd`, Dec 21, 2026):* A compact ~70–100 token structured scratchpad moved `Inkling-2-Mini-Base` from **`0.00` blinds (`57.1%` legal)** to **`5.375` mean blinds on untouched `TEST8` (`43` blinds total, `2/8` seeds beating Ante 4: `TEST03` Ante 5 `b=12`, `TEST06` Ante 5 `b=13`; `97.44%` legal)** with only **1,460 SFT rows (~1.11M tokens) and zero RL**.
3. **On-policy failure recovery + within-phase preference learning solves long-horizon credit assignment without forgetting.**
   - *RL's Razor* (`arXiv:2509.04259`) proves on-policy RL finds KL-minimal solutions and forgets far less than pure SFT.
   - *Why Deterministic On-Policy Hard-Seed DAgger beats Privileged-Hint SDFT (`arXiv:2601.19897`) in Balatro:* `SDFT` shines on strong Instruct models when no deterministic oracle exists (open-ended coding/GUI/chat). In Balatro on a Base or freshly SFT'd model, injecting an unseen `TOP PLAYS` teacher prompt goes off-distribution and fights the student's already-hallucinated scratchpad prefix at 2x forward cost. Deterministic On-Policy DAgger rolls out the student greedily on `TRAIN_SEEDS`, detects exact blunders with `preview_play`, and synthesizes the exact ground-truth scratchpad in `<1 ms` on CPU (`100%` yield, zero teacher hallucination).
   - *Verified Shop CF-DPO vs Combat DPO law:* Within-phase **Shop-Rollback Counterfactual DPO** (`balatro-qwen-rl/scripts/train_counterfactual_dpo.py`) lifted `Qwen3.5-2B` (with `TOP PLAYS`) to `34–45.8%` Ante-8 WR in 12–35s updates. Conversely, **cross-action-family Combat DPO** (`play_hand` vs `discard`) collapsed both `Qwen3.6-35B` (`grad-ot` Block C) and `Inkling-2-Mini-Base` (`stage2c`: `14 -> 5` blinds). Never mix `play_hand` and `discard` in DPO.
4. **0-SGD Weight-Space Programming (WSP) is a precision finisher, not a cold-start builder.**
   - *Verified from the author's runs:* From stock weights without `TOP PLAYS`, pure 0-SGD WSP stalled at `2.85` blinds (`Qwen3.5-2B`) and `2.25` blinds (`Qwen3.6-35B`). Its high-leverage role inside 60 minutes is **Stage 3 exact-delta souping** (`alpha=0.5` between Stage 1 and Stage 2 champions, or lossless stacked-rank PEFT for QLoRA), plus never touching quantized NVFP4/FP8 tensors directly.

---

## 2. Forensic Autopsy of `inkling_balatro_3usd` (`stage5b`): The 4 Exact Bugs That Blocked >80% Ante-4 Clears

Direct inspection of all 16 `stage5b` episode transcripts (`VAL8` + `TEST8`) revealed why `Inkling-2-Mini-Base` hit Ante 5 on 2/8 cold seeds (`TEST03`, `TEST06`) while losing in Ante 1–3 on the other 6/8 seeds:

| Verified Failure Mode | Exact Empirical Evidence in `stage5b` Logs | Root Cause | Exact v2 Fix |
| :--- | :--- | :--- | :--- |
| **1. Hallucinated Straights & Full-House mixups** | **82** `Best: Straight=` claims across 16 seeds (`17` in Blind-1 deaths `TEST01`, `VAL02`, `VAL04`); `TEST01` t=2 played `2xA + 2x6 + 1x4` claiming `FullHouse` | Scratchpad jumped straight to `Str=[0,1,2,3,4]` with no rank-run computation; `stage5b` oversampled Straights while dropping Pair rows and omitting `Str=none` | Emit **sorted unique `(Rank:first_idx)` tokens** (`R:A0 K2 Q3 J4 96->noStr` vs `->run5=[0,2,3,4,5]`) and explicit group copies for Full House / Two Pair (`FH=4[5,6,7]+A[0,1]`). Keep true-best Pair rows (`~8–10%`). |
| **2. Illegal `discard` of 6–7 cards (`dump 6<=5`)** | **8 of 12** illegal moves across all 16 seeds; directly caused forfeits on `TEST02` (A1 Boss) and `VAL01` (A2) | Template wrote `Keep [2,3], dump 6<=5 \| Discard [0,1,4,5,6,7]` without an explicit `cap5` truncation step | Compute `Drop=[0,1,4,5,6,7](6)->cap5=[1,4,5,6,7]` explicitly so `len(cards) <= 5` is structurally enforced. Include `D{discards}` in header so `D=0` never discards. |
| **3. `pick_pack` target-arity & usability forfeits** | **4 of 12** illegal moves; directly forfeited `TEST03` in Ante 5 (`b=12`, `8,858`) with `targets: [0..8]` and `"the card can't be used now"` | Pack scratchpad had no target-arity or usability check, and synthetic `RETRY:` prompts did not match live `HumanBalatroEnv` error format | Add explicit `need={lo}..{hi} can_use={yes\|no} -> tgts=[...]` in Pack scratchpad, and harvest `RETRY:` rows by **actually stepping 1 deliberate illegal move inside `HumanBalatroEnv`**. |
| **4. Joker/Boss-blind static teacher + hidden English loop** | `build_stage5` used static `_score_subset` ignoring Jokers/Levels/Bosses; `stage5b` English probe #4 looped `"• Don't try to optimize."` 5 times despite `eng_leak: false` | Static scorer ignored `preview_play`; `train_unembed=True` + 0% English replay caused repetition collapse | Use offline `env._game.preview_play(comb)` during CPU harvest; add Ante 1–2 active-discard rule when `best_score < need_per_hand`; mix **5% clean English replay**; keep `train_unembed=False`; upgrade leak gate with 4-gram repetition + KL check. |

---

## 3. Model Selection & Colab G4 Architecture Matrix (`Qwen3.5-2B` to `Inkling-2-Mini-Base`)

### Verdict: `Inkling-2-Mini-Base` vs `Inkling-2-Mini` (Instruct) vs `Qwen3.5` / `Qwen4`
- **Best overall reliability & speed inside 60 minutes on Colab G4:** **`Qwen3.5-4B` or `Qwen3.5-9B`** (native BF16 fits comfortably on 96 GB alongside in-process `vLLM` `sleep(level=2)` with ~0.5s out-of-place `load_weights()` sync, zero MoE/PLE/NVFP4/looped-layer kernel risk, fast enough to run **SFT + DAgger + 2 rounds of Shop CF-DPO + Soup + 16-seed Cold Eval** inside 50 minutes).
- **Cheapest / fastest cold-start path:** **`Qwen3.5-2B`** (leaves 15–20 minutes spare on G4, verified `6.375–8.375` mean blinds / Ante 5 clears on strict vanilla `HumanBalatroEnv` once SFT covers token mixers + scratchpad).
- **Highest ceiling per SFT row (and best Inkling choice):** **`thinkingmachines/Inkling-2-Mini-Base`** strictly beats **`thinkingmachines/Inkling-2-Mini` (Instruct)** for <1-hour raw-completion training.
  - *Verified evidence:* Under identical 360–400 row SFT, Base hit `97–100%` legal (`nll=0.018–0.023`, `1.375–1.75` blinds, scaling to `5.375` blinds / `2/8` Ante 5 at 1,460 rows), whereas Instruct collapsed to `50.5–77.8%` legal (`nll=0.165–0.502`, `0.25` blinds) because raw `Game:\n...\nAction:\n` strings collided with Instruct's entrenched Jinja chat template (`<|message_user|>`, `<|end_message|>`) and 2.2T-token looped reasoning RLHF priors.
  - *If you MUST train `Inkling-2-Mini` (Instruct):* Wrap every turn with `tokenizer.apply_chat_template(...)`, put the v2 scratchpad cleanly inside its native assistant/reasoning prefix before its native tool-call format, use 2,000–3,000 rows x 2 epochs (`AdamW`, `lr=1e-4..1.5e-4`), and never strip its special template delimiters.

### Per-Model Hardware, LoRA Target, and Timing Matrix (Colab G4, 96 GB / ~95 GB Usable)

*(Pre-clock prerequisite: cache model weights on `/content/hf_cache` first, skipping `*visual*` shards on VL/MoE checkpoints to respect the `162 GB` NVMe limit. Otherwise add `+3–10 min` for `20–70 GB` downloads.)*

| Model Family | Precision & VRAM Stack | Exact LoRA Targets & Rank (**OOM-Safe!**) | Stage 1 SFT (Rows x Ep, Optimizer) | Fast Rollout Backend & Est. `VAL8` Time | Stage 2 Mode (Auto-Gated by `tok/s`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen3.5-2B`** (Hybrid GDN, 24L) | BF16 (`~22–30 GB`, no grad-ckpt, `triton>=3.9.0`) | `r=32` on 10 modules (`q/k/v/o`, `gate/up/down`, `in_proj_qkv`, `in_proj_z`, `out_proj`) + unfreeze 288 `dt_bias` scalars (`0.5x` GDN LR). Freeze `in_proj_a/b`, `conv1d`, `A_log`. Keep bottom `HUD:`! | 6,000–7,000 rows x 2 ep (~8–10m), `AdamW(fused=True, lr=2.5e-4)` | In-process BF16 `vLLM` (`sleep(2)` + out-of-place FP32->BF16 `load_weights()`, **never `enable_lora=True`**). `VAL8`: **~1m** | **Fast (`>=500 tok/s`):** 1x DAgger + 2x Shop CF-DPO (L13..L21 gated) |
| **`Qwen3.5-4B / 9B`** (Hybrid GDN) | BF16 (`~32–42 GB` 4B; `~45–60 GB` 9B w/ grad-ckpt, `triton>=3.9.0`) | Same 10-module + `dt_bias` (`r=32` 4B, `r=16..32` 9B, `0.5x` GDN LR). Keep bottom `HUD:`! | 4B: 4,500 x 2 ep (~9–11m); 9B: 3,500 x 2 ep (~12–15m), `AdamW(fused=True, lr=2e-4)` | In-process BF16 `vLLM` (`sleep(2)` + `load_weights()`). `VAL8`: **~1.5–2.5m** | **Fast (`>=500 tok/s`):** 1x DAgger + 1–2x Shop CF-DPO (mid-late layers gated) |
| **`Qwen3.6-35B-A3B`** (Hybrid GDN-MoE, 40L, 256E) | BF16 (`~71–72 GB` verified w/ grad-ckpt + completion-only `lm_head`, `triton>=3.9.0`) | **`r=16` on `mlp.shared_expert` + `linear_attn.{in_proj_qkv,z,out_proj}` + `self_attn.{q,k,v}` + `dt_bias` ONLY.** Freeze `self_attn.o_proj` and **all 256 routed experts** (routed LoRA OOMs 96 GB!). | 2,500–3,000 x 1.5–2 ep (~12–15m at `bs=2`), `AdamW(fused=True, lr=1.2e-4)` | `vLLM` FP8 or CUDAGraph `B=24` worker (separate subprocess if needed). `VAL8`: **~1.5–2m** | **Fast:** 1x DAgger + 1x Shop CF-DPO (L16..L36 gated) |
| **`Qwen4-35B-A3B`** (GDN-MoE + 4-Stream HC + `PLE` + `QSA`) | BF16 backbone (`~78–84 GB`) + **`PLE` offloaded to 177 GB CPU RAM** (OOM without CPU PLE!) | Same as `Qwen3.6-35B` (`shared_expert`+GDN+`q/k/v`+`dt_bias`). **Strictly freeze** `PLE`, `hc_norm`, `block_inject`, `hyper_connection_mixer`, `index_qk_proj`, `o_proj`, routed experts. Keep total ctx `<= 2,048`. | 2,500 x 1.5–2 ep (~14–17m at `bs=2`), `AdamW(fused=True, lr=1e-4)` | `vLLM` FP8 + MTP (`num_speculative_tokens=3`, `PLE` on CPU). `VAL8`: **~1–1.5m** | **Fast:** 1x DAgger + 1x Shop CF-DPO (L16..L36 gated) |
| **`Inkling-2-Mini-Base`** (Looped MoE, 26.4B / 3.4–5.4B active, 24L -> 48 passes, 128E) | **Unsloth 4-bit QLoRA** (`~26–38 GB` peak, 3.1x faster on RTX PRO 6000; keep `message_gate.down_proj` in 16-bit, `train_unembed=False`) | **`r=16`** on `q/k/v/o` + experts (or `r=32` attn + `r=8..16` experts; **never `r=64` on all 128 experts!**). Respect `final_logit_softcapping=30.0`. For Stage-2 layer-gating, freeze `L0..L5` (parse) and `L21..L23` (syntax); train `L6..L20` (or `L18..L20`). | 2,200–2,800 x 1.5–2 ep (~13–18m), `AdamW(fused=True, lr=1.2e-4..1.8e-4)` (no unbenchmarked Python-loop Dimuon!) | **Path A (if prebuilt `vLLM`/`SGLang` `cu130` passes 30s canary):** `VAL8` ~1.5–2m. **Path B (PyTorch `FastLanguageModel.for_inference(bs=16)` fallback):** `VAL8` ~5–9m | **Auto-Gated:** Path A (`>=500 tok/s`) -> DAgger + Shop CF-DPO. **Path B (`<500 tok/s`) -> 2x Greedy DAgger (NO CF-DPO!)** |

---

## 4. The v2 Anti-Hallucination Computational Scratchpad Schema (Terse, ~65–95 Tokens)

Every turn must fit well inside `max_new_tokens=256` (never `160`) and explicitly supervise stop/EOS right after `</tool_call>` (plus `\nEND` for raw Base models).

### A. Combat (`selecting_hand`)
```text
# Play (real Straight verified via sorted unique Rank:idx):
A1 H3 D3 Need300 | S:H[0,2,5](3) | P:none | R:K0 Q1 J2 T3 94 65 46 27->run5=[0,1,2,3,4] | Best:Straight=[0,1,2,3,4]
<tool_call>
{"name": "play_hand", "arguments": {"cards": [0, 1, 2, 3, 4]}}
</tool_call>

# Play (no Straight: explicit negative `noStr` prevents hallucination; explicit group copy for Full House):
A2 H4 D2 Need800 | S:S[0,3,5](3) | P:4=[5,6,7](3) A=[0,1](2) | R:A0 82 63 45->noStr | Best:FH=4[5,6,7]+A[0,1]->[0,1,5,6,7]
<tool_call>
{"name": "play_hand", "arguments": {"cards": [0, 1, 5, 6, 7]}}
</tool_call>

# Discard (ONLY when D>0; explicit Drop count -> cap5 slice kills `dump 6<=5` forfeits!):
A1 H4 D3 Need450 | S:D[1,4,7](3) | P:J=[2,3](2) | R:K0 Q1 J2 94 75 56 37->noStr | Keep[2,3] Drop[0,1,4,5,6,7](6)->cap5=[1,4,5,6,7]
<tool_call>
{"name": "discard", "arguments": {"cards": [1, 4, 5, 6, 7]}}
</tool_call>
```

### B. Shop (`shop`)
```text
A2 Shop $14 J2/5 (xM=0 +M=1 +C=1) | Need xM/scoring, keep>=$0 | buy_card 0
<tool_call>
{"name": "buy_card", "arguments": {"index": 0}}
</tool_call>
```
*Anti-passivity dataset rule:* Cap `next_round` strictly to states where `$ < 4`, slots are full with no upgrade, or preserving the `$25` interest floor at `Ante >= 2` with `>= 2` scoring Jokers. Include `buy_card`, `buy_and_use`, `open_booster`, `redeem_voucher`, `sell_card` (slot upgrades), and `reroll` (`$ >= 15` when missing scaling).

### C. Pack Opening (`pack_opening`)
```text
A5 Pack(Arcana) | #0 The_Empress need=1..2 hand=8 can_use=yes -> tgts=[0,1]
<tool_call>
{"name": "pick_pack", "arguments": {"index": 0, "targets": [0, 1]}}
</tool_call>

A3 Pack(Celestial) | #1 Mercury need=0 hand=0 can_use=yes -> tgts=[]
<tool_call>
{"name": "pick_pack", "arguments": {"index": 1, "targets": []}}
</tool_call>
```
If no card has `can_use=yes` with `lo <= hand`, output `skip_pack {}`.

### D. Real-Engine Error Recovery (`RETRY:`, ~8% of SFT rows)
Generated by stepping **1 deliberate illegal move** inside `HumanBalatroEnv` during CPU harvest (covering `discard >5`, `discard at D=0`, `play_hand >5`, `pick_pack` wrong arity / `"the card can't be used now"`, unaffordable `buy_card`) so the prompt format is **byte-identical** to live `retry_then_forfeit` evaluation. The completion begins with `RETRY: fix <constraint> | ...` so greedy `T=0` decoding never repeats the exact same illegal move.

---

## 5. Exact 60-Minute Colab G4 Execution Schedule (For a Frontier LLM Orchestrator)

**Pre-Clock Check (Before T=00:00):** Confirm Colab runtime is G4 (`vram_gb >= 90`), cache the single target checkpoint to `/content/hf_cache` (skipping `*visual*` shards), and define disjoint seed splits that NEVER overlap:
- `TRAIN_SEEDS`: `TRN_0001 .. TRN_2000` (CPU harvest + Stage 2 DAgger / Shop CF-DPO)
- `VAL8`: 8 validation seeds (`VAL_01 .. VAL_08`) used for triage, soup selection, and ratchet promotion
- `COLD12` / `COLD16`: 12–16 quarantined cold test seeds (`COLD_01 .. COLD_16`) touched **ONLY at Min 53–60**.

### Minute 00–04: Zero-Compile Bootstrap & 30-Second Parity / Speed Gate
1. Install verified zero-compile wheels (NEVER `pip install jackdaw` from PyPI, NEVER source-compile `causal-conv1d`/`flash-attn`/`vllm`):
   ```bash
   pip install -q --only-binary=:all: \
     https://github.com/TylerFlar/jackdaw-balatro/releases/download/v1.3.0/jackdaw-1.3.0-cp312-abi3-manylinux_2_28_x86_64.whl
   pip install -q --upgrade "triton>=3.9.0" "transformers>=5.25.0" accelerate peft safetensors liger-kernel
   pip install -q --no-deps flash-linear-attention
   # For Inkling-2-Mini / QLoRA path: pip install -q --no-deps unsloth unsloth_zoo bitsandbytes
   # For Qwen 2B/4B/9B fast rollouts: prebuilt vllm wheel (check compatibility before installing!)
   # Runtime env: USE_TORCHVISION=0, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (training only; False for CUDAGraphs)
   ```
2. Run a **30-second mandatory gate** before writing data or training:
   - **GDN `bs=2 vs bs=1` gate (Qwen3.5/3.6/4):** Assert `max_abs_diff < 0.15` on two equal-length sequences; if violated, drop to `bs=1` + higher `grad_accum`.
   - **Weight-sync parity gate (if using vLLM):** Merge a tiny dummy LoRA delta out-of-place in FP32 -> BF16, push via `load_weights()`, assert non-zero logit shift (`> 1e-3`). Never use `enable_lora=True` on Qwen3.5 GDN.
   - **Speed-mode classifier:** Run 16 short dummy prompts (`max_new_tokens=96`) through the active rollout engine and measure aggregate `tok/s`:
     - `agg_tok_s >= 500` -> **`FAST_MODE`** (enables Shop CF-DPO in Step 2B)
     - `agg_tok_s < 500` -> **`SLOW_MODE`** (e.g., Inkling PyTorch fallback; replaces CF-DPO with 2nd Greedy DAgger round).
   - **Capture stock English baseline:** Compute stock log-probs on 16 held-out English prose sentences for the `KL_vs_stock < 0.02` preservation gate.

### Minute 04–07: Parallel CPU Data Factory (12 vCPUs, ~$0.00)
1. Run `ProcessPoolExecutor(max_workers=12)` over `TRAIN_SEEDS` with `RuleBotV3Harvester` (or frontier-written shop heuristic) **upgraded with two exact CPU overrides**:
   - **Exact `preview_play` combat labeling:** During `selecting_hand`, evaluate all 1–5 card subsets using `env._game.preview_play(comb)` (automatically respecting Jokers, Hand Levels, and all 28 Boss Blinds!) and pick the true maximum-scoring legal hand.
   - **Ante 1–2 active-discard rule:** If `ante <= 2`, `discards_left >= 2`, no `Green Joker`/`Banner`, and `best_preview_score < ceil(remaining_chips / max(1, hands_left))` with a 4-card flush/straight draw or low pair, emit a legal `<= 5`-card discard keeping the draw/pair.
   - **Episode keep filter:** Keep turns from episodes reaching **`blinds_beaten >= 9` (Ante 4+)** (~30% hit rate -> 150–200 strong episodes in **~45–60 seconds** on 12 vCPUs!).
2. Assemble the balanced, contradiction-free Stage-1 dataset (all formatted in the **v2 Scratchpad**):
   - **Composition:** `60%` Combat (`14%` Flush/FH/4K, `14%` 2Pair/3Kind, `12%` Discard, `10%` true Straight, `10%` true-best Pair/HighCard), `27%` Non-Combat (`15%` anti-passivity Shop, `8%` Pack with `need + can_use`, `4%` Blind Select), **`8%` real-engine stepped `RETRY:`**, and **`5%` clean general English chat replay**.
   - **Ante distribution:** `60%` Ante 1–3, `25%` Ante 4–5, `15%` Ante 6–8 (NEVER starve Ante 1–2!).
   - **Row budget by model:** `Qwen3.5-2B`: `6,000–7,000`; `Qwen3.5-4B`: `4,500`; `Qwen3.5-9B`: `3,500`; `Qwen3.6/4-35B` & `Inkling-2-Mini-Base`: `2,200–2,800`.
3. **100% Automated Verifier Assert (10s):** Before starting GPU training, assert on every row: `0` illegal moves, `0` `len(cards) > 5`, `0` claimed Straights lacking 5 consecutive ranks, `0` claimed Flushes lacking 5 matching suits, and max completion length `< 200` tokens.

### Minute 07–22: Stage 1: High-Signal LoRA SFT (15 min budget)
- **Optimizer:** `torch.optim.AdamW(..., betas=(0.9, 0.99), weight_decay=0.01, fused=True)` with `8%` linear warmup + cosine decay to `0.05x`. (Keep `0.5x` LR multiplier on Qwen `linear_attn`.)
- **Memory & Speed Laws:**
  - Completion-only `lm_head` slicing (run backbone, slice `last_hidden_state` strictly to completion tokens before the 248k-vocab `lm_head`; on `Inkling-2-Mini`, preserve `final_logit_softcapping=30.0` before cross-entropy!).
  - Length-bucketed mini-batches (no unpadded cross-sample sequence packing on GDN!).
  - Mask prompt labels to `-100`; supervise entire v2 scratchpad + `<tool_call>...</tool_call>` + EOS/`\nEND`.
- **Save Stage-1 Checkpoint (`S1_ckpt`)** to local NVMe (`/content/runs/s1_lora`).
- **Hard Exit Gate (Kill Switch):** Final completion NLL should drop below `0.08` (Base) / `0.15` (Instruct). If loss is NaN or > `0.50` at step 25, immediately halve LR and check template/dtype before wasting minutes.

### Minute 22–26: `VAL8` Evaluation + Frontier-LLM Forensic Autopsy #1 (4 min budget)
1. Evaluate `S1_ckpt` greedily (`do_sample=False`, `max_new_tokens=256`, `retry_then_forfeit`) on **`VAL8`** + **Upgraded English Gate** (`leaks == 0`, `max_4gram_rep < 3`, `KL_vs_stock < 0.02`).
2. **Frontier-LLM Forensic Triage:** Print a compact 1-line-per-seed summary PLUS the verbatim failing turns (all illegal moves, all Ante-1/2 deaths, and shop action histograms). Diagnose the exact bottleneck:
   - **Legality `< 97%` or Ante-1 deaths `>= 2/8`:** Combat/syntax errors are still primary -> prioritize **Step 2A Deterministic On-Policy DAgger** heavily (include `K=4` Ante-1 combat rescues).
   - **Legality `>= 97%`, clears Ante 1–2 cleanly, dies in Ante 3–4 with `$15+` unspent or weak Jokers:** Shop economy is primary -> run a compact Step 2A DAgger pass, then spend the bulk of Stage 2 on **Step 2B Shop-Rollback CF-DPO** (if `FAST_MODE`).

### Minute 26–48: Stage 2: Adaptive On-Policy Post-Training (22 min budget)

#### Step 2A (Min 26–34, ALWAYS RUN FIRST): Deterministic On-Policy Hard-Seed DAgger (~7–8 min)
1. Roll out `S1_ckpt` greedily on `24–32` disjoint `TRAIN_SEEDS` (`TRN_1501..1532`).
2. Automatically flag every verifiable on-policy blunder turn:
   - Any illegal move (`invalid == True`)
   - Any combat turn where `preview_play(chosen) < 0.60 * preview_play(optimal)` (or a claimed Flush/Straight/FullHouse did not match the actual evaluated hand type!)
   - Any Ante 1–2 zero-discard death turn where a strong 4-card draw existed
   - Any passive `next_round` in Ante 1–2 with `$ >= 6` and `< 2` scoring Jokers when a good shop Joker/Buffoon pack was affordable.
3. On CPU (`< 2s`), deterministically generate the **exact ground-truth v2 scratchpad + `<tool_call>`** for every flagged blunder turn (`100%` yield!).
4. Mix `45%` on-policy blunder repairs + `50%` random replay from Stage-1 SFT + `5%` English replay, and run **1 gentle layer-gated epoch** (`0.25x` SFT1 LR, `AdamW`):
   - **Layer-gating map:** `Qwen3.5-2B`: `L13..L21`; `Qwen3.5-4B/9B`: middle-to-late `~45%..88%`; `Qwen3.6/4-35B`: `L16..L36`; **Looped `Inkling-2-Mini`:** freeze entry `L0..L5` + terminal syntax `L21..L23`, train `L6..L20` (because `L6..L17` executes at all 3 logical depths!).
5. Save `S2A_ckpt` and verify on `VAL8` (promote over `S1` only if `VAL8` mean blinds / Ante-4 clears improve with English gate passing).

#### Step 2B (Min 34–48, Auto-Gated by Measured Rollout Speed):
- **If `FAST_MODE` (`agg_tok_s >= 500`, e.g., `Qwen3.5-2B/4B/9B`, `Qwen3.6/4-35B`, or `Inkling` on `vLLM`/`SGLang`):**
  Run **1–2 rounds of Layer-Gated Within-Phase Shop-Rollback Counterfactual DPO (`CF-DPO`)**:
  1. Play `32–48` disjoint `TRAIN_SEEDS` with `invalid_action_mode="retry_then_forfeit"` and phase-conditional temperature (`T_combat=0.0`, `T_shop=0.55`), snapshotting the last 2 shop states of every Ante 2–5 death.
  2. Roll back each death's shop snapshot and run `K=4` retries (`T_shop=0.70`, `T_combat=0.0`, **early-stop at `+3` blinds** past original death or Ante-8 win!).
  3. Keep ONLY verified counterfactual pairs `(s_shop, y_win, y_lose)` where the retry gained `>= +2..3` blinds AND the `<tool_call>` action actually differed (`w_tc != l_tc`). **NEVER include combat `play_hand` vs `discard` pairs!**
  4. Sleep inference engine (if co-resident) -> cache exact reference log-probs under current champion (`0` extra VRAM!) -> train **1 epoch** of champion-anchored DPO + SFT anchor on the layer-gated adapter:
     - `AdamW(lr=1e-5..1.5e-5, fused=True)`, `beta=0.15`, `sft_weight=0.45`, `grad_accum=4..8`, **hard stop if `pref_acc > 70%`** (prevents over-confident shop mode collapse!).
  5. Save `S2B_ckpt` (ratchet on `VAL8`: rollback + clear AdamW state if `VAL8` regresses).
- **If `SLOW_MODE` (`agg_tok_s < 500`, e.g., `Inkling-2-Mini-Base` on PyTorch `FastLanguageModel.for_inference` fallback):**
  Do **NOT** run Shop CF-DPO (starves on ~4–8 pairs in 14 min). Instead run **Round 2 of Greedy Deterministic On-Policy DAgger** on `24` fresh `TRAIN_SEEDS` (`TRN_1533..1556`), specifically targeting **Ante 2–4 shop scaling (`xMult`, `Planet`, `Buffoon`, slot swaps) + Ante 2–4 combat/pack blunders**, mixed `40%` new blunders / `55%` S1 anchor / `5%` English, 1 gentle epoch (`0.15x` SFT1 LR) -> save `S2B_ckpt`.

### Minute 48–53: Stage 3: Single-Point Exact-Delta Anchor Souping (`alpha = 0.5`) (5 min budget)
- Construct the **common-ancestor midpoint soup (`alpha = 0.5`)** between the Stage-1 champion (`S1_ckpt`) and best Stage-2 checkpoint (`S2_ckpt`):
  - **For BF16 LoRA (`Qwen3.5/3.6/4`):** Compute `dW_soup = 0.5 * (B1 @ A1 * s1) + 0.5 * (B2 @ A2 * s2)` in **FP32**, add out-of-place to frozen BF16 base weights, and push to vLLM.
  - **For 4-bit QLoRA (`Inkling-2-Mini-Base`):** NEVER merge FP32 deltas into 4-bit weights! Build a **lossless stacked-rank PEFT adapter** (`A_cat = cat([A1, A2], dim=0)`, `B_cat = cat([0.5 * s1 * B1, 0.5 * s2 * B2], dim=1)`, `r_new = r1 + r2`, `lora_alpha = r_new`) in `< 1s` with zero dequantization error!
- Evaluate **only `alpha = 0.5`** on `VAL8` + Upgraded English Gate. (Only check `0.25`/`0.75` if `0.5` beats both parents AND `>= 4` spare minutes remain before Min 53.)
- **Final Selection:** Promote the strict `VAL8` + English-gate winner from `{S1, S2A, S2B, Soup-0.5}` as `FINAL_PURE_LLM`.

### Minute 53–60: Quarantined Cold-Seed Certification & Clean Handoff (7 min budget)
1. Strip ALL training scripts, CPU teachers, and `preview_play` helpers out of scope. Verify the eval harness runs **pure `HumanBalatroEnv(Legality.VANILLA, invalid_action_mode="retry_then_forfeit")`** with greedy `do_sample=False` and `max_new_tokens=256`.
2. Run **`COLD12`–`COLD16`** (never-seen seeds) logging full turn-by-turn JSONL traces.
3. Run final **Upgraded English Preservation Gate** (`leaks == 0`, `max_4gram_rep < 3`, `KL_vs_stock < 0.02`).
4. Report headline metrics transparently:
   - Per-seed blind count, Ante reached, **Ante-4 clear count (`blinds_cleared >= 12` = entered Ante 5)**, mean blinds, max hand score, legal rate, forfeit count, English gate verdict, and exact wall-clock + Colab CU cost.
5. Flush final adapter + JSONL transcripts to Google Drive (`time.sleep(10)` for FUSE sync), verify files exist on Drive, and cleanly terminate the Colab G4 runtime (`unassign`).

---

## 6. Optional Variant: 100% Heuristic-Free Pure Self-Play / RLVR Fallback (If No CPU Heuristic Is Allowed Even During Training)

If a future benchmark rule disallows even an offline CPU shop heuristic (`RuleBotV3Harvester`) during training (allowing only raw `jackdaw` environment steps + exact poker hand scoring):
1. **Min 04–10:** Frontier LLM writes a **20-line pure syntax + 218-subset exact-math bootstrap** (no shop strategy heuristics at all: random legal shop buys + exact combat math from `preview_play`) to harvest ~1,500 syntax-only SFT rows so legality reaches `>= 98%` in ~8 min.
2. **Min 10–48:** Run **4–6 rounds of `K=8` Best-of-N Expert Iteration (RFT) + Within-Phase Shop-Rollback CF-DPO** (with dense shaped rewards: `+1.0` per blind cleared, `+0.25 * min(1, score/target)` partial blind credit, `-1.0` illegal move).
3. **Honest tradeoff:** Works reliably inside 60 minutes on **`Qwen3.5-2B/4B/9B`** (where vLLM generates 1,000–2,500 tok/s so `K=8` rollouts take ~2–4 min/round), reaching Ante 3–5 cleanly. On **`Inkling-2-Mini-Base` without vLLM**, pure teacher-free RLVR will **NOT** reliably beat Ante 4 inside 60 minutes because slow PyTorch rollouts only finish 2–3 noisy rounds; for Inkling in <1 hour, the CPU-verified trajectory factory + Deterministic On-Policy DAgger is the decisive enabler.
