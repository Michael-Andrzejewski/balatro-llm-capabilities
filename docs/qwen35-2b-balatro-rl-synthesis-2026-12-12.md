# Qwen 3.5 2B Balatro RL: Cross-Chat Synthesis & Next-Gen Blueprint (2026-12-12)

*Distilled across ~18 Antigravity sessions from Dec 8–12, 2026: Default RL (`835ee7c0`), Ambitious Refining (`88d8673a`), Neutral Judge (`0f48b29f`), Weight-Space Programming (`afce8812`), Weight-Space RL Diagnostics (`35c03a57`), Rule-Bot Mechinterp (`052681f3`), Ambition Bot (`b46640ac`), 4B L4 Design (`dbb82250`), Open-Source RL & Tinker (`2be0036d`, `9b31d140`), and Qwen 3.5 GPU/Colab Speed Audits (`d574c917`, `3b78964b`, `c6328e5a`, `23729e9e`).*

---

## 1. Unified Scoreboard (Red Deck, White Stake, `jackdaw` v1.3.0)

Standalone `Qwen3.5-2B` models are separated clearly from non-LLM bots and coprocessor-assisted hybrids.

### A. Standalone `Qwen3.5-2B` Models
| Track / Milestone | Eval Split & Rule | Ante-8 Win Rate | Mean Blinds | Tool Legal | Throughput / 50-Game Time (L4) | Notes |
|---|---|---:|---:|---:|---|---|
| Stock `Qwen3.5-2B` (baseline, `afce8812`) | `10000..10019` (20) | `0.0%` (`0/20`) | `1.70` | `69.5%` | — | `56%` `blind_gym`; `buy_card(0)` spam + `[0,1,2...]` reflex |
| Pure WSP `Exp 3` (`best_pure_wsp_delta.pt`, 0 SGD) | `10000..10019` (20) | `0.0%` (`0/20`) | `2.85` | `89.1%` | — | **`96.0%` `blind_gym`** (48/50), `KL=0.00115`; `Exp 5` hit `3.05` blinds |
| Default `v3 GDN` + `v4` prompt (0-shot) | `10000..10019` (20, fallback) | `20.0%` (`4/20`) | `12.95` | `99.83%` | `335 tok/s` | 4× jump from un-blindfolding prompt (`100%` `blind_gym`) |
| Default `v5` 10-Mod GDN SFT (40k compact) | `10000..10049` (50, fallback) | `30.0%` (`15/50`) | `17.66` | `99.95%` | `434 tok/s` (~16.5 min) | Compact `<think>` (`44.9` tok avg) + tooltip/boss fixes |
| **Default `v6` CF-DPO Champion (`v6b` R0)** | `10000..10049` (50, fallback, `max_turns=450`) | **`34.0%` (`17/50`)** | **`18.14`** | **`99.97%`** | `431.5 tok/s` (~16.5 min) | **`39.4%` (`189/480`)** across 5×96 cold harvests (`T_shop=0.55`, peak **`45.8%`** / `19.00` blinds); same weights scored `32.0%` in `v6` R1 |
| Ambitious Stage 0.75 (`A`, 8k uniform, no `swap_joker`) | `VAL50` / `COLD TEST50` (strict `terminate`) | `38.0%` val / `34.0%` cold | `18.82` / `18.46` | `99.98%` | **~9.1 min** (1.8× faster) | Action-only (`max_new_tokens=48`, no `<think>`), `0` timeouts |
| **Ambitious `Soup_2way_AB` (`0.5*(A+B)`)** | `VAL50` (`15000..15049`) & untouched `COLD TEST50` (`20000..20049`, `terminate`, `max_turns=360`) | **`44.0%` val / `34.0%` cold** (`39.0%` on 100) | `19.42` val / `17.96` cold (`20.0` med) | **`99.98%`** | **`545.1s` (~9.1 min)** | Strict 11h44m budget; **Neutral Judge winner on protocol & efficiency**; raw skill statistically tied with Default (~34–39%) |

### B. Non-LLM Bots & Coprocessor-Assisted Hybrids (Teachers / Ceilings / References)
| System | Type & Size | Eval Split | Ante-8 Win Rate | Mean Blinds | Key Takeaway |
|---|---|---|---:|---:|---|
| **`Ambition-exp18` (`best_winrate.pt`)** | Pure RL Entity-Transformer (`1.36M`) | 1,000 untouched `TEST_SEEDS` (`10M+`) | **`47.30% ± 1.58%`** (`55%` val) | `21.63` Endless (`19.80` base) | Strong Ante 1–10 teacher; `0/1000` hit `>=10^7` (see blind spots below) |
| **`exp12_rulebot_v3.py`** | Pure Python rules + `exp12` joker table (0 NN, 0 GPU) | 200 strict OOS (`4M..4M+199`) | **`30.5%`** (`61/200`) | `15.05` | `4.23 seeds/s` on 4 CPU cores; easy to extend with Boss/Voucher rules |
| **`Aug-2B` (Hybrid, `afce8812`)** | `Qwen3.5-2B` + frozen `exp12` Bayesian logit prior (`1.883B`, 0 SGD) | `10000..10019` (20) | **`65.0%`** (`13/20`) | `21.15` | **Coprocessor-assisted (not standalone)**; Qwen overrules `exp12` ~29% of turns and passes `4/4` System-2 overrides |

---

## 2. Five Cross-Chat Breakthroughs (What Only Emerges When Combining All Tracks)

No single conversation had all five pieces together. Stacking them is the clearest path from **~34–39% -> 60%+ standalone `Qwen3.5-2B`**.

### 1. GatedDeltaNet Prompt Forgetting (`<0.5%` Survival) — Free Prompt Fix + 288-Param `dt_bias` Unlock
- **Diagnostic (`35c03a57`):** Measuring `exp(sum(g_t))` across all 18 GDN layers in `Qwen3.5-2B` showed that `UPCOMING BOSS` and `JOKERS` placed ~242 tokens before the decision decay to **`0.000%–0.419%` survival** in the core decision layers (`L13: 0.001%`, `L14: 0.000%`, `L16: 0.000%`, `L17: 0.040%`, `L21: 0.043%`, `L22: 0.419%`). Only `L12/L18/L20` retain ~37–50%.
- **Why this matters:** In `Ambitious`'s `COLD TEST50`, **70% of all losses happened in Antes 5–7** (`A1:0, A2:3, A3:3, A4:4, A5:4, A6:8, A7:11, A8:0`) — exactly where boss rules and joker-lineup scaling matter most.
- **Two fixes to apply immediately:**
  1. **Zero-cost prompt footer:** Echo a 1-line compact `BOSS + JOKERS` summary immediately before `LEGAL TOOLS` (`<40` tokens from the decision token).
  2. **288-param `dt_bias` unlock:** Unfreeze `Qwen3_5GatedDeltaNet.dt_bias` (`18 × 16 = 288` scalars, normally frozen by PEFT) during SFT/RL so GDN layers can slow their recurrent decay without destabilizing `in_proj_a`/`in_proj_b`.

### 2. Layer-Gated RL (`L13–L21` Only) Stops Policy Gradients From Wrecking `blind_gym` & Legality
- **Diagnostic (`35c03a57` + `afce8812`):**
  - Hand vs. Shop LoRA output cosine similarity is `>0.95` in `L00–L12` (`+0.875..+0.999`, shared prompt parsing) and `L22–L23` (`+0.903..+0.979`, shared tool formatting).
  - **Phase separation lives strictly in `L13–L21`** (`L15 FullAttn` `+0.324`, `L13 GDN` `+0.576`, `L16/L20/L21 MLP` `+0.724–0.758`).
  - Furthermore, `42.0%` of `v3 GDN` (`20%` win) energy sits in ultra-rank-1 **`mlp.gate_proj`** (`srank = 1.25–1.75`), where Shop vs. Blind neurons are **100% disjoint (`0/20` per layer, `rho = -0.006`)**.
  - When `v4 RL Step 5` regressed (`20% -> 15%`), its largest relative moves landed in **`L23.mlp.down_proj` (`3.86%`)**, **`L23.self_attn.o_proj` (`2.66%`)**, and **FullAttn `v_proj` (`2.26%`)** — isotropic high-rank noise (`erank 7–12`, `cos ~ 0`) that eroded the shared output head.
- **Fix:** During Shop/Macro RL (CF-DPO, Forked-Snapshot GRPO/RLOO), **freeze `L00–L12` and `L22–L23`** and train LoRA strictly on **`L13–L21`** (prioritizing `mlp.gate_proj`, `in_proj_z`, `in_proj_qkv`, `out_proj`, and `L15/L19` FullAttn).

### 3. Combine the Best of `Default` + `Ambitious` (They Solved Orthogonal Bottlenecks!)
- **From `Ambitious` (`88d8673a`):**
  - **Action-only format (`max_new_tokens=48`, no `<think>`)**: **1.8× faster** rollouts & evals (`9.1 min` vs `16.5 min` per 50 seeds on L4) with equal or better accuracy.
  - **Zero-`swap_joker` uniform-ante SFT**: Eliminated `swap_joker` 2-cycles (`0` timeouts) and early-ante starvation (`0` Ante-1 deaths).
  - **Anchor-stabilized exact-delta LoRA souping**: `0.5*(A + B)` exported as zero-truncation stacked PEFT (`r=64, alpha=64`) gave `+6%` on `VAL50` (`38% -> 44%`).
  - **Clean eval hygiene**: Strict `invalid_action_mode="terminate"` and a **single-shot untouched `COLD TEST` split** (never tuned on!).
- **From `Default` (`835ee7c0`):**
  - **`v5` prompt audit fixes**: `_TOOLTIP_OVERRIDES` (fixing Jackdaw 1.3.0's corrupted/blank `centers.json` text for `c_fool`, `j_acrobat`, `j_duo`, `j_baron`, `j_photograph`, `j_hanging_chad`), `picks_left` + `LastUsedTarot/Planet` + `targets`, Boss-aware `TOP PLAYS`, `max_turns=450`.
  - **Counterfactual Shop-Rollback DPO (`scripts/train_counterfactual_dpo.py`)**: The *only* online RL algorithm that promoted without collapsing (`30% -> 34%`, `12–70s/round`, ~200× faster than full-run RFT).

### 4. Break the `Ambition` Teacher Ceiling (`47.3%`) With Better Credit Assignment & Better Data
`Ambition-exp18` (`47.3%` cold) is a strong Ante 1–10 tempo-econ teacher, **but** our `balatro-bot` X-ray (`b46640ac`) exposed 3 concrete blind spots:
1. **0% take-rate on slow-start scaling/econ jokers** (`Hologram 0/14`, `Constellation 0/7`, `Red Card 0/19`, `Campfire 0/6`, `Baron 0/3`, `DNA 0/3`, `Invisible 0/4`, `Reserved Parking 0/16`).
2. **Almost never buys Vouchers** (`0.42%` in `exp12`; `Seed Money 1/55`, `Crystal Ball 0/35` in `exp18`).
3. **Rank-sorted `Death` trap** (almost never uses `c_death` because of drag-distance penalty).

**Three ways to push `Qwen3.5-2B` *past* `Ambition`:**
- **CAST (Credit Assignment from Solver Teachers, `2be0036d`):** Use `Ambition-exp18`'s value head $V(s_t)$ to compute dense per-turn advantage $A_t = V(s_{t+1}) - V(s_t)$ during multi-turn RL so a 150-turn game doesn't have to rely on sparse binary Ante-8 win/loss signals.
- **KL-Regularized Forked-Snapshot RL (GRPO / RLOO / GSPO / Dr. GRPO):** Fork `K=4–8` branches from Ante 2–7 shop/boss snapshots with **explicit KL penalty ($\beta \approx 0.02\text{–}0.05$) against frozen SFT $\pi_{\text{ref}}$**, **DAPO dynamic sampling** (drop all-win / all-loss zero-variance groups), and **GSPO sequence-level clipping** (or **Dr. GRPO** to remove length/std bias).
- **True On-Policy DAgger + Upgraded Teachers:** Harvest the exact Ante 5–7 states where the ~35% Qwen student dies, label them via `pass@16` SuperTeacher or an upgraded `exp12_rulebot_v3.py` (with Boss-Blind counterplay + Voucher buying + Blueprint/Brainstorm placement) or `Aug-2B` (`65%` win trajectories where Qwen's own tokens already live in-distribution).

### 5. Pure-WSP (`best_pure_wsp_delta.pt`) Is a Free Reflex Cleaner & Diagnostic
- A 0-SGD 8-tensor null-space `AlphaEdit` delta (`KL=0.00115`) instantly jumps stock `Qwen3.5-2B` from `56% -> 96%` `blind_gym` by erasing `[0,1,2...]` counting and `buy_card(0)` spam without touching general language. Good as a zero-cost warm-start check or baseline control.

---

## 3. Graveyard of Falsified Ideas (Do Not Waste GPU Hours Repeating These)

| Failed / Regressed Approach | Exact Result | Root Cause |
|---|---|---|
| **Unregularized Tree-RFT** (`Ambitious`) | Collapsed `38% -> 8.6–15.8%` every time | Zero KL penalty to $\pi_{\text{ref}}$ + `1.5x` shop / `0.5x` hand weighting; boilerplate JSON dominated low CE (`0.029`) while hiding strategic drift on sparse decision tokens |
| **Late-Branch LoRA Souping without Anchor** (`Soup_2way_BC`) | Collapsed **`0.0%` (`0/29`)** while `100%` legal | Direct average of two diverged late branches (`B` & `C`) caused destructive weight-delta interference; adding common ancestor `A` restored `40.8%` (`ABC`) and `44.0%` (`AB`) |
| **Over-Pushing CF-DPO on Small Pair Banks** (`Default` `v6` R2–R3) | Dropped `32% -> 26% -> 24%` | `2` epochs, `lr=1.5e-5` pushed `pref_acc >= 75%` on `28–36` pairs, over-penalizing noisy single-shop losses. Keep CF-DPO gentle (`1` epoch, `lr=6e-6..1e-5`, `beta=0.15–0.25`, `sft_weight=0.25–0.50`, `optimizer.state.clear()` on rollback) |
| **Full-Run Positive-Only Self-Play RFT** (`Default`) | `115 min/round` for `-0.28` blinds | On a `30%+` model, `99.8%` of winning turns are already greedy (`loss = 0.0023`); almost zero learning signal per GPU-minute |
| **Multi-Turn Negative-Gradient Rollback GRPO/CISPO** (`Default` `v4`) | Regressed `20% -> 15%` in 5 steps | Assigned negative gradients to all 28 turns of a stochastic losing branch and corrupted `L23` + FullAttn `v_proj` |
| **Narrow Single-Phase Shop RL** (`Hyd-C1`, `Amb-PRM`) | `blind_gym` `92% -> 86%`, `full_run` `9.60 -> 4.75` | Hand and shop share `L22 MLP` (`cos=+0.922`); unprotected shop RL overwrote hand play |
| **Spectral Surgery** (`arXiv:2603.03995`, 3,072 SVs) | `full_run` `9.60 -> 7.05` (`5% -> 0%`) | Overfit calibration loss (`0.469 -> 0.244`) on a rank-1 formatting vector in `L22` |
| **Late-Layer `K=1` Procrustes Bridge** (`Aug-1`) | Matched shuffled-latent control (`1.30` vs `1.70`) | `K=1` late-layer (`L16/L22`) residual kicks fail causally (*Great Minds Think Alike* needs `L2/L3`, `K=4`) |
| **Dynamic `enable_lora=True` in vLLM on Qwen3.5 GDN** | Silent no-op (`vllm#49354`) | Fused `in_proj_qkvz` breaks dynamic LoRA; always use out-of-place FP32->BF16 merge + `load_weights()` (~0.08s) |
| **Naive `lora_A`/`lora_B` Parameter Averaging** | Corrupted weights | Introduces cross-terms `B_i @ A_j`; always average exact FP32 deltas `B_i @ A_i` or export stacked-rank PEFT |

---

## 4. Concrete Blueprint for Your Next `Qwen3.5-2B` Balatro RL Campaign

### Step 0: Apples-to-Apples 100-Seed Tie-Breaker (~18–30 min on L4)
Before training anything new, evaluate both existing champions on the **same 100 fresh seeds (`50000..50099`)**, greedy `T=0.0`, strict `invalid_action_mode="terminate"`, `max_turns=450`:
1. Default `v6` CF-DPO champion (`checkpoints/qwen35_2b_l4_v6_cf_dpo/best_lora` on top of `v5`)
2. Ambitious `Soup_2way_AB` (`Balatro-Qwen-RL-Ambitious/checkpoints/final_champion_soup`)

This gives an exact, low-variance baseline (`±8%` CI instead of `±13%`) and tells us whether compact `<think>` (`44.9` tok) actually beats action-only (`max_new_tokens=48`) on the exact same seeds.

### Step 1: `v7` Clean SFT Base (~1–2 hours on L4)
Merge the winning ingredients into a single clean anchor (`Anchor A`):
- **Prompt (`v5+`):** Keep all `v5` tooltip overrides + Boss-aware `TOP PLAYS` + `picks_left`, **add the 1-line `BOSS + JOKERS` footer `<40` tokens before `LEGAL TOOLS`** (fixes GDN decay), and strip `swap_joker` 2-cycles from the dataset.
- **Format:** Pick whichever won Step 0 (action-only is **1.8× faster** for RL rollouts!).
- **Architecture:** 10-module BF16 LoRA (`r=32, alpha=32`, `0.5x` LR on `linear_attn.`, freeze `in_proj_a/b` & `conv1d`) **+ test unfreezing the 288 `dt_bias` scalars**.
- **Data:** 15k–30k uniform-ante clean wins from `Ambition-exp18` (`47.3%`) mixed with **On-Policy DAgger** repairs on Ante 5–7 deaths (and optional `rulebot_v3` Voucher/Boss trajectories).

### Step 2: `L13–L21` Layer-Gated Online RL (The Core Push: `35–40% -> 55–70%+`)
Freeze `L00–L12` and `L22–L23` so `100%` `blind_gym` and `99.98%` legality are structurally protected. Run **one** of these two KL-anchored online RL loops (with `VAL50` for ratchet selection and a **permanently quarantined `COLD TEST100`**):
1. **Option A — Upgraded Counterfactual Shop-Rollback DPO (Fastest on L4):**
   - Harvest larger pair banks (**80–150 divergent shop pairs** per round before updating, instead of 16–36) from Ante 2–7 deaths (`K=6` rollbacks).
   - Gentle update: `1` epoch, `lr=6e-6..1e-5`, `beta=0.20`, `sft_weight=0.35`, **cap `pref_acc <= 70%`**, `optimizer.state.clear()` on ratchet rollback.
2. **Option B — Forked-Snapshot KL-GRPO / RLOO + CAST Advantage (Higher Ceiling):**
   - Fork `G=8` rollouts from Ante 2–7 shop/boss snapshots (`early_stop` at `+3` blinds or blind clear).
   - Score each branch with `Ambition-exp18`'s value head delta $\Delta V + \text{blinds\_cleared}$ (**CAST** dense credit assignment).
   - Update with **Dr. GRPO / GSPO** + **DAPO dynamic sampling** (skip zero-variance groups) + **explicit token-chunked KL penalty ($\beta = 0.03\text{–}0.05$)** against frozen `Anchor A`.

### Step 3: Anchor-Stabilized Basin Souping & Hard-Seed Mining
- Save non-overwriting checkpoints every N updates (`lora_upd{N}`).
- Soup only **common-ancestor branches** (`0.5*(A + B)` or `1/3*(A + B + C)`) via exact FP32 deltas / lossless stacked PEFT — **never** average two diverged late branches without `A`.
- Once greedy unseen Ante-8 WR crosses `60%+`, switch to **Hard-Seed Mining** (`T=0.6`, `K=8` strictly on seeds where greedy Qwen still dies) before ever touching Endless (`endless=True`, `GOAL: ENDLESS_E50`).

---

## 5. Exact Local & Google Drive Asset Map

### Local Workspaces
- **Default RL (`v5` SFT + `v6` CF-DPO):** [balatro-qwen-rl](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl)
  - Prompt/Env: [balatro_text.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/src/balatro_text.py), [skill_envs.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/src/skill_envs.py)
  - Scripts: [train_counterfactual_dpo.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/scripts/train_counterfactual_dpo.py), [train_sft.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/scripts/train_sft.py), [gen_ambition_sft.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/scripts/gen_ambition_sft.py)
  - Dataset: [ambition_win_40k_v5.jsonl](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/data/ambition_win_40k_v5.jsonl)
- **Ambitious Refining (Action-only + Exact-Delta Soup):** [balatro-qwen-rl-ambitious](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl-ambitious)
  - Scripts: [eval_final_soup_sprint.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl-ambitious/scripts/eval_final_soup_sprint.py), [eval_lora_soup.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl-ambitious/scripts/eval_lora_soup.py), [gen_v5_super_teacher_hard.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl-ambitious/scripts/gen_v5_super_teacher_hard.py)
  - Hard Dataset: [v5_super_teacher_hard_part3.jsonl.gz](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl-ambitious/data/v5_super_teacher_hard_part3.jsonl.gz) (`4,015` unseen hard turns)
- **Ambition RL Teacher (`47.3%` cold):** [balatro-bot](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-bot)
  - Champion: [best_winrate.pt](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-bot/runs/exp18_ambition_v102_consolidate_real_40M/best_winrate.pt) | Ledger: [ledger.md](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-bot/ledger.md)
- **Weight-Space Programming (`96%` BG pure WSP, `65%` hybrid):** [weight-space programming experiments](file:///<USER_HOME>/.gemini/antigravity/scratch/weight-space%20programming%20experiments)
  - Synthesis: [FINAL_SYNTHESIS_REPORT.md](file:///<USER_HOME>/.gemini/antigravity/scratch/weight-space%20programming%20experiments/results/FINAL_SYNTHESIS_REPORT.md) | Delta: `results\best_pure_wsp_delta.pt`
  - Ready GPU scripts: `src\run_exp6_depth_separated_gate_wsp.py`, `src\run_aug1_gmta_procrustes.py`
- **Pure-Python Rule-Bot (`30.5%` OOS-200):** [exp12_rulebot_v3.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-rulebot-mechinterp/exp12_rulebot_v3.py)
- **4B Endless L4 Design (not yet executed):** [balatro-4b-l4](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-4b-l4)

### Google Drive Checkpoints
- **Default `v5` SFT:** `/MyDrive/Balatro-Qwen-RL/checkpoints/qwen35_2b_ambition40k_v5_gdn_sft/lora` (`62.6 MB`)
- **Default `v6` CF-DPO Champion:** `/MyDrive/Balatro-Qwen-RL/checkpoints/qwen35_2b_l4_v6_cf_dpo/best_lora`
- **Ambitious `Soup_2way_AB` Champion:** `/MyDrive/Balatro-Qwen-RL-Ambitious/checkpoints/final_champion_soup` (Folder ID `[REDACTED_DRIVE_ID]`, `adapter_model.safetensors` `119.3 MB` ID `[REDACTED_DRIVE_ID]`)
