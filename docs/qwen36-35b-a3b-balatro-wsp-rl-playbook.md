# Qwen3.6-35B-A3B Balatro Playbook: 0-SGD WSP, Hybrid GDN/MoE SFT & RL, Mechinterp, and Blackwell G4 Systems

*Compiled 2026-12-21 from our full `Qwen/Qwen3.6-35B-A3B` Balatro campaign (Cycles `1..160`) on a single Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `95 GB` VRAM). Companion to [qwen-balatro-master-playbook.md](file:///<USER_HOME>/<NOTES_DIR>/notes/qwen-balatro-master-playbook.md) (`Qwen3.5-2B/4B`), [wsp-guess-and-check-field-manual.md](file:///<USER_HOME>/<NOTES_DIR>/notes/wsp-guess-and-check-field-manual.md) (dense 0-SGD WSP), and [qwen4-35b-balatro-field-manual.md](file:///<USER_HOME>/<NOTES_DIR>/notes/qwen4-35b-balatro-field-manual.md) (`Qwen4-35B-A3B` forward recipe).*

*This playbook records verified numbers from our project logs and scripts in `<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8\`, and explicitly separates **`Qwen3.6-35B-A3B`-specific findings** from **generalizable principles** that transfer directly to `Qwen3.5-9B`, `Qwen4-35B-A3B`, and future hybrid GatedDeltaNet (GDN) or sparse MoE reasoning models.*

---

## 1. Executive Summary & Apples-to-Apples Trajectory Table

Our campaign ran on `HumanBalatroEnv` (`jackdaw` v1.3.0, `Legality.VANILLA`, `invalid_action_mode="retry_then_forfeit"`, zero `TOP PLAYS` calculator, zero `LogitsProcessor`). Every benchmark row below uses **unconstrained greedy decoding (`do_sample=False`)** and passed the **dual-mode general-English preservation gate (`ENG_LEAK=False` in both `think=False` and `think=True`)**.

We strictly separate **Track A (Pure 0-SGD Weight-Space Programming)** from **Track B (Hybrid SFT/RL + Mechinterp)**.

### Verified Trajectory Table (All Runs Greedy `do_sample=False`, `ENG_LEAK=False`)

| Track | Cycle / Tag | Active Architecture / Stack | 4-Gym (`38`) | Peak Single-Seed (Ante / Blinds / Best Hand) | Cold Multi-Seed Blinds & Legality | Verdict |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **A (0-SGD)** | Stock | Stock `Qwen3.6-35B-A3B` (`think=True`) | `0/12` Skill | `A1 b=0` (`80`) | `0` across 4 seeds (`0/4`) | Baseline (rambles past budget; `0/14` `<think>` closes) |
| **A (0-SGD)** | `c113` (`bh07`) | 7 GF routers + 8L 3-Head + `L39_E107` | `10/12` Skill | `BENCHMRK` A3 `b=6` (`1,740`) | Single-seed peak | Strongest pure 0-SGD single-seed climb |
| **A (0-SGD)** | **`c131` (`e6_35`)** | **18 GF routers (`L5..L35`) + `bh07` + `L39_E107`** | `10/12` Skill (`1/8` Strat) | `BENCHMRK` A2 `b=3` (`1,288`) / `VAL02` (`1,296`) | **`9` / 4 seeds (`2.25/seed`, `4/4` SB1 clears!)** | **Track A Champion** (hits Ante 2-3 forfeit ceiling: `3/4` forfeits) |
| **B (Hybrid)** | `c137_raw_sft` | 18 GF + 48-step Micro-SFT (56 traces, 2.7 min) | `28/38` (**`STRAT 8/8`**) | `BENCHMRK` A3 `b=5` (`1,160`) | `11` / 4 seeds (`2.75/seed`) | First SFT beats Track A; reveals 60% router noise |
| **B (Hybrid)** | `c148_rat_raw` | Full-game Ante 1-6 STaR Rationalization (160 traces) | `29/38` (**`LEGAL 11/12`**) | `VAL02` A3 `b=7` (`4,900`, `0/4` forfeits) | `9` / 4 seeds (`2.25/seed`, `0/4` forfeits) | Native-CoT STaR eliminates forfeits on 4 seeds |
| **B (Hybrid)** | **`c150_soup148_137`** | **0-SGD 55/45 Exact-Delta Soup (`c148 + c137`, `cos=+0.052`)** | **`31/38`** (`SKILL 10/12`) | **`VAL02` A4 `b=5` (`9,460`)** / `BENCHMRK` A3 `b=4` (`2,592`) | **`13` / 4 seeds (`3.25/seed`, `4/4` seeds)** | Orthogonal weight soup beats both parents |
| **B (Hybrid)** | **`c151_v3_parity`** | **Full-GDN (`in_proj_qkv/z/out` + `dt_bias`) + `shared_expert` + `q/k/v` + 6 GF (`o_proj` frozen, 950 `won8` STaR traces, no `L39_E107`)** | **`30/38`** (`LEGAL 11/12`) | **`VAL05` A4 Boss `b=11` (`3,636`) / `VAL02` A4 `b=9` (`5,434`)** | **`17` / 4 seeds (`4.25/seed`)**; **`35` / 8 seeds (`4.38/seed`)** | **SFT Champion** (unlocking GDN + train/eval parity) |
| **B (Hybrid)** | `c152_gdn_3500` | Gen-2 STaR scale (`1,974` traces, `60%` A3-8, `max_new=384`) | `31/38` (`SKILL 10/12`, `STRAT 8/8`) | `VAL04` A1 `b=2` (`441`) | `8` / 8 seeds (`1.00/seed`) | **REVERTED** (Ante-1 starvation + truncation bias + gen-2 drift) |
| **B (Hybrid)** | `c153_dagger` | On-policy DAgger (`46x2` + `950` `c151` traces) | `32/38` (`LEGAL 11/12`) | `VAL02` A3 `b=7` (`2,431`) | `29` / 16 seeds (`1.81/seed`, `87.85%` legal, `5/16` forfeits) | **REVERTED** (low DAgger STaR yield on entrenched attractors) |
| **B (Hybrid)** | `c154b_uni3k` | Uniform-Ante STaR (`2,007` traces, `max_new=480`) | `27/38` (`LEGAL 10/12`) | `VAL02` A3 `b=8` (`2,800`) | `26` / 16 seeds (`1.62/seed`, `88.40%` legal, `3/16` forfeits) | **REVERTED** (confirms prose STaR ceiling) |
| **B (Hybrid)** | `c155_compact` | 1-pass 45-token factual template (`4,400` traces) | `24/38` (`SKILL 4/12`) | `VAL14` A2 `b=3` (`3,212`) | `13` / 16 seeds (`0.81/seed`, `90.78%` legal, `4/16` forfeits) | **REVERTED** (1-pass template without `TOP PLAYS` breaks hand reading) |
| **B (Hybrid RL)** | **`c156b_cfdpo_c151`** | **Layer-Gated `L16..L36` Shop-Rollback CF-DPO on `c151_v3` (16 within-phase pairs)** | `25/38` (`LEGAL 10/12`, `100%` shop/pack/blind) | **`VAL10` ANTE 5 `b=13` (`9,391`, ALL-TIME RECORD)** | `31` / 16 seeds (`1.94/seed`, `87.80%` legal, **`1/16` forfeits**) | **All-time depth record (Ante 5)** + forfeit collapse |
| **B (Hybrid RL)** | `soup50_c151_c156b` | 0-SGD 50/50 Exact-Delta Soup (`c151_v3 + c156b`) | N/A | `VAL15` A2 `b=5` (`2,560`) | `17` / 16 seeds (`1.06/seed`, `90.71%` legal, **`0/16` forfeits**) | Zero forfeits, but dilutes combat strength |
| **B (Hybrid RL)** | **`c157b_a1_rescue`** | **Layer-Gated `L16..L36` On-Policy Self-Play RFT + `K=4` Ante-1 Combat Rescues (`543` turns)** | `30/38` (`LEGAL 11/12`, `hand_cap5 3/3`) | `VAL11` A3 `b=8` (`1,240`) | **`33` / 16 seeds (`2.06/seed`, `92.56%` legal, `2/16` forfeits)** | **Best 16-seed total blinds** (`27/48` A1 rescues) |
| **B (Hybrid RL)** | **`soup50_c157b_c156b`** | **0-SGD 50/50 Exact-Delta Soup (`c157b + c156b`)** | N/A | `VAL02` A3 `b=8` (`3,197`) | `28` / 16 seeds (`1.75/seed`, **`92.92%` legal**, **`1/16` forfeits**) | **Highest 16-seed legality** (`92.92%`) + `1/16` forfeits |

*Note on `c159` and `c160`: `src/run_c159_comp_scratchpad_8k.py` (6,400 computational-scratchpad traces with `bs=2` GDN self-test) and `src/run_c160_b24_grpo_rl.py` (`B=24` CUDAGraph Dr. GRPO RL with `G=4` x 24 seeds) are implemented and ready as the next stage of Track B.*

---

## 2. Sparse MoE-Native 0-SGD Weight-Space Programming (Track A)

`Qwen/Qwen3.6-35B-A3B` is a 40-layer `3:1` hybrid sparse MoE (`d_model = 2048`, `256` routed experts with `top_k = 8` and `moe_intermediate_size = 512`, `1` dense `shared_expert` with `intermediate = 512`, `30` GDN linear-attention layers, `10` Full GQA layers at `L3, 7, 11, 15, 19, 23, 27, 31, 35, 39`, `vocab_size = 248,320`).

### Why Dense-Style 0-SGD WSP Fails on a 256-Expert MoE
Porting dense `Qwen3.5-2B` WSP directly to a 256-expert MoE breaks for three structural reasons:
1. **Discrete Router Cliffs:** Editing early or mid-layer residual writers shifts `h`, which can flip `top_k = 8` router selections discontinuously on unseen tokens, causing nonlinear logit jumps that first-order OLS cannot predict.
2. **Cross-Seed Routing Fragmentation:** Two Balatro states that look nearly identical in semantic content often route to different subsets of the 256 experts across seeds. Editing an active routed expert's `down_proj` only fires when that specific expert happens to land in `top_k = 8`.
3. **Alien Frozen `gate_up_proj` in Cold Experts:** If you steer a cold expert into `top_k` and only edit its `down_proj`, its pre-existing frozen `gate_up_proj` weights still produce uncalibrated, domain-alien SwiGLU activations that add noise or collapse margin.

### How MoE-Native WSP Flips Sparsity into a Superpower
Instead of fighting MoE sparsity, we turned it into two clean, zero-bleed 0-SGD primitives:

1. **Goodfire-Verified Router Steering (`L5..L35` 18-GF Base):**
   - Using `solve_onesided_margin_vec` (Active-Set One-Sided Margin QP inside the English null-space `P_eng`), we steer **only** the single `mlp.gate.weight[E]` row of domain-aligned experts (identified via the Goodfire Qwen3.6 Neuron Atlas) so they enter `top_k = 8` on Balatro states while staying strictly below the `top_k` threshold on English.
   - In `c131` (`done_rpc_153_c131_gf18_run.json`), all 6 early poker/game-logic experts (`L05_E173`, `L08_E213`, `L09_E143`, `L14_E162`, `L16_E062`, `L19_E208`) jumped to `12/12` held-out Balatro routing with `0/8` English routing (`frob = 0.067..0.188`), lifting 4-seed cold clears to **`9` blinds (`4/4` SB1 clears, `ENG_LEAK=False`)**.
2. **Cold-Expert Blank-Canvas `L39_E107` SwiGLU Rule Bank (`src/swiglu_rule_bank.py`):**
   - Pick **one cold expert** (`routed_cnt_eng == 0`) on the **final layer `L39`** (`E107`). Because `L39` is the last layer, it has zero downstream layers, zero KV-cache or GDN state contamination, zero Hydra suppression, and prompt tokens are causally dead.
   - Bind `mlp.gate.weight[107]` via one-sided margin QP (`Balatro vs English`): in `c62` (`done_062_l39_swiglu_v4.json`), `L39_E107` achieved `norm=0.1864`, **`103/103` held-out Balatro states routed** (up to **`108/108`** in later expanded sets), and **`0/8` English bleed**.
   - **Bit-exact zero** stock `gate_up_proj[107]` (`[1024, 2048]`) and `down_proj[107]` (`[2048, 512]`) in BF16. This creates a clean **512-slot blank canvas of completely disjoint SwiGLU rule neurons** with zero mutual interference.
   - Compile each rule into its own dedicated neuron slot `(w_gate, w_up, w_down)` using **Semi-Smooth Newton L2-SVM with a one-sided positive band** (`max(0, y+ - z)^2 + 0.05 * max(0, z - 2*y+)^2`) and one-sided negative hinge (`max(0, z - c-)^2`) inside `P_eng`, with an unpenalized 1D site-mean bias preconditioner (`u_0`, `eps=1e-3`), subtype-stratified negative groups, and pure-TRAIN out-of-fold 2-parameter `(gain, shift)` SiLU calibration (`||w_gate|| <= 4.0`, `gain <= 6.0`).

### Scope Boundary: Stock Weights vs. Pre-Trained LoRA (`rung3`)
- On `Qwen3.5-2B`, pure 0-SGD WSP looked like a solo rocket (`A2 -> A5` in 1 hour, reaching Ante 8) **because it started on top of `rung3_tm_v2_wsp_a60`** (~9,000 rows of KL-anchored token-mixer SFT that already provided the scratchpad, `<tool_call>` grammar, and Rung 1-3 poker primitives).
- From **stock `Qwen3.6-35B-A3B`** (zero prior SFT), pure 0-SGD WSP still achieved a huge lift (`0/14 -> 14/14` `<think>` closing, `0/4 -> 4/4` SB1 clears, `c113` Ante 3 `b=6`, `1,740` chips), **but stalled at an Ante 2-3 wall** (`3/4` seeds forfeiting, hand-built per-layer heads interfering past ~3 heads).
- **Rule:** Use 0-SGD WSP to build a fast zero-gradient floor (routing, `<think>` closing, format/legality guards) and for post-training surgery/souping; use SFT/RL to coordinate multi-layer representations across 30+ layers.

---

## 3. Hybrid GDN + MoE Circuit Discovery (Mechinterp X-Ray)

When we unlocked the full hybrid backbone in `c151_v3` (`done_rpc_178c_c151_v3_gdn_ante8.json`: 192 LoRA modules + 24 `dt_bias` across layers `L8..L39`, `13.57M` trainable params, `o_proj` frozen), a module-family Frobenius X-ray proved that **GatedDeltaNet linear-attention projections carry the #1 and #2 largest task-relevant circuit updates**:

| Rank | Module Family | Count (`n`) | Mean Frobenius Norm | Max Frobenius Norm | Role in Hybrid MoE |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **#1** | **`linear_attn.in_proj_qkv`** | 24 | **`0.3639`** | `0.4309` | **Primary state/hand/board mixing circuit** (beats `shared_expert` by `+48%`) |
| **#2** | **`linear_attn.in_proj_z`** | 24 | **`0.2615`** | `0.3223` | **Primary GDN output gating** (beats `shared_expert` and `q_proj`) |
| **#3** | `mlp.shared_expert` (`gate/up/down`) | 96 | `0.2464` | **`0.4465`** | Dense always-on policy & syntax backbone |
| **#4** | `self_attn.q_proj` | 8 | `0.2402` | `0.2734` | Long-range Full-Attn retrieval queries (`BOSS`, `JOKERS`, `LEGAL`) |
| #5 | `linear_attn.out_proj` | 24 | `0.1961` | `0.2312` | GDN residual writeback |
| #6 | `self_attn.v_proj` | 8 | `0.0642` | `0.0817` | Full-Attn value projection |
| #7 | `self_attn.k_proj` | 8 | `0.0584` | `0.0624` | Full-Attn key projection |
| #8 | `linear_attn.dt_bias` | 24 | `0.0019` | `0.0090` | Gentle FP32 decay-rate calibration (never LoRA `in_proj_a/b` or `conv1d`) |

### Three Load-Bearing Mechinterp Rules
1. **Always Freeze `self_attn.o_proj`:**
   - Unfreezing `self_attn.o_proj` caused the **`c141` `double-skip` sabotage** (`31/38` static Gyms yet `0/4` live blinds because `ATTN_O` triggered repeated `skip_blind` calls). Dropping `ATTN_O` in 0-SGD (`c142`) immediately recovered `0 -> 6` blinds and `0/4` forfeits.
   - Keeping `self_attn.o_proj` strictly frozen across `c151..c160` preserved **`ENG_LEAK=False` in both `think=False` and `think=True` modes** on every single run with zero KL penalty required during SFT.
2. **Mask `mlp.gate` Updates to Verified Experts (Avoid Router Noise):**
   - In `c137` (`done_rpc_162_c137_v2_run.json`), unmasked SFT moved `mlp.gate` rows heavily, and Goodfire lookup showed **60% (`9/15`) of the top recruited experts were multilingual/URL noise** rather than game-logic experts.
   - Registering a row-mask hook on `mlp.gate.weight` so gradients only touch verified domain experts (the 6 Goodfire-verified rows) eliminated off-domain router drift.
3. **Enforce Strict Train/Eval Parity:**
   - Never attach a leftover 0-SGD rule bank at eval time if the SFT/RL checkpoint was trained without it. In `c151_v3` (`done_rpc_178c_c151_v3_gdn_ante8.json`), **dropping the mismatched `L39_E107` rule bank gained `+3` Gym points immediately** (`30/38` raw parity vs. `27/38` with `L39_E107` attached, fixing `shop_5of5` `redeem_voucher` interference).

---

## 4. SFT, Scratchpad, and RL Lessons (What Worked vs. Every Trap We Hit)

### Trap 1: The Prose STaR Rationalization Ceiling (`c151 -> c152 -> c153 -> c154b`)
Asking the model to rationalize `RuleBotV3` target actions in free-form `<think>` prose (`STaR`) and filtering for exact action match hits a hard selection-bias wall:
- **55% to 90% Rejection Bias Drops the Hardest States:** Verification yield was only `950/2000 (47.5%)` in `c151`, `1024/3002 (34.1%)` in `c152`, `1031/2500 (41.2%)` in `c154b`, `46/129 (35.7%)` in `c153` DAgger, and `13/145 (9.0%)` in `c154b` `gf_only` DAgger. The rejected states are disproportionately the exact hard combat/shop edge cases where the policy actually needs supervision.
- **`max_new=384` Truncation Bias + Gen-2 Self-Distillation Drift (`c152`):** Using `c151_v3` to self-rationalize at `max_new=384` truncated longer reasoning chains and amplified its own blind spots.
- **Ante-1 Starvation (`c152`):** Over-weighting Antes 3-8 (`60%` of the dataset, leaving only ~`8%` Ante 1) cratered live 8-seed performance from **`35` blinds (`4.38/seed`) down to `8` blinds (`1.00/seed`)** even though static Gyms rose to `31/38` (`SKILL 10/12`, `STRAT 8/8`). If you die on Ante 1, Ante 5 skill never gets to run.
- **DAgger Self-Rationalization Failure (`c153`):** On-policy DAgger states are states where the current model already has an entrenched wrong attractor; asking the same model to self-rationalize the correct move yields low-quality or low-yield traces (`46/129`, and even lower on `gf_only`), regressing live legality to `87.85%` (`5/16` forfeits).

### Trap 2: Why 1-Pass Compact Templates Fail Without `TOP PLAYS` (`c155` vs. `c159`)
In `c155` (`done_rpc_182_c155_compact_10k_gdn.json`), we tried 100%-yield 45-token factual `<think>` templates (`4,400` traces) to eliminate STaR rejection bias and speed up inference.
- **Result:** Training loss plunged to `0.0132`, legality hit `11/12` Gym and `90.78%` live, **but `SKILL` collapsed to `4/12` and 16-seed blinds crashed to `13` (`0.81/seed`)**.
- **Root Cause:** Unlike `Qwen3.5-2B` (which had `TOP PLAYS (exact)` pre-computed in the prompt), `HumanBalatroEnv` gives raw unsorted cards. A 1-pass template jumps straight from 8 raw cards to `"Play Flush [0,2,4,6,7]"` with **zero intermediate computation**, forcing the 35B model to do combinatorics in a single forward pass.
- **The Fix (`c159`, `src/run_c159_comp_scratchpad_8k.py`):** A **true computational scratchpad** (`70-100` tokens, 100% derived from visible `player_view` fields) that explicitly writes out the intermediate data structures before choosing an action:
  ```text
  A1 0/300 H4 D4 pace=75 | Suits: H=[0,2,4,6,7](5) S=[1,3](2) C=[5](1) | Pairs: K=[0,5](2) 9=[2,6](2) | Str=[0,1,2,4,6] | Play Flush [0,2,4,6,7].
  ```
  This keeps 100% CPU dataset yield and fast `max_new=192` rollouts while giving the transformer explicit working memory for suit counts, rank pairs, straights, and chip pace.

### What Worked in RL: Layer-Gated `L16..L36` On-Policy RL + Anchor-Stabilized Souping
Once we froze `L00..L15` (input parsing), `L37..L39` (output formatting), and `self_attn.o_proj` (English safety), and restricted RL gradients strictly to **`L16..L36` (`shared_expert` + `linear_attn` + `self_attn.q/k/v`)**:
1. **Within-Phase Counterfactual Shop-Rollback DPO (`c156b`, `done_rpc_185_c156b_cfdpo_c151.json`):**
   - Played 24 disjoint `TRAIN_SEEDS` at `T_shop=0.55 / T_combat=0.0`, replayed Ante 2+ deaths to the last shop, ran `K=4` retries at `T_shop=0.70 / T_combat=0.0`, and harvested strictly within-phase shop pairs (`>= +2` blinds gain AND different `<tool_call>` at the exact same shop state).
   - With just **16 verified pairs** (`beta=0.15`, `sft_weight=0.40`, `lr_sh=8e-6`, `lr_gdn=4e-6`, `pref_acc=62.5%`), `c156b` achieved **`100%` shop/pack/blind Gym legality**, cut forfeits to **`1/16`**, and set a **new all-time depth record: `VAL10` Ante 5 `b=13` (`9,391` chips)**.
2. **On-Policy Self-Play RFT + `K=4` Ante-1 Combat Rescues (`c157b`, `done_rpc_188_c157b_selfplay_a1_rescue.json`):**
   - Rolled out 36 disjoint `TRAIN_SEEDS` (`T_shop=0.50`, `T_combat=0.30`), kept elite runs (forfeit tails stripped: drop any `< Ante 4` forfeit, strip `traj[:-10]` on Ante 4+ forfeits), and ran **`K=4` short combat retries (`T_combat=0.65`, `max_turns=16`) on Ante-1 `b<=1` deaths** (`27/48` cleared Blind 1 -> `+190` Ante-1 combat rescue turns, `543` turns total).
   - Gentle `L16..L36` update (`1.0` epoch, `lr_sh=2.5e-5`, `lr_gdn=1.25e-5`) jumped 16-seed blinds to **`33` (`2.06/seed`, best 16-seed total)**, **`92.56%` live legality**, `hand_cap5 3/3`, and `2/16` forfeits.
3. **0-SGD Anchor-Stabilized Exact-Delta Souping (`src/soup_exact_deltas.py`):**
   - Computing exact FP32 weighted sums `alpha * delta_A + (1 - alpha) * delta_B` (keeping `dt_bias` in FP32 and dense/router weights in BF16) acts as a zero-compute stabilizer:
     - `c150` (`0.55 * c148 + 0.45 * c137`, `cos=+0.052`): `31/38` Gyms, `13` blinds / 4 seeds (`4/4` seeds), `9,460` chips.
     - `soup50_c157b_c156b` (`done_rpc_189_soup_c157b_c156b.json`): **`92.92%` live legality (all-time high)** and `1/16` forfeits.
     - `soup50_c151_c156b` (`done_rpc_187_soup_c151_c156b.json`): **`0/16` forfeits**.

### Critical Anti-Traps (Never Repeat!)
1. **Never run `play_hand vs discard` DPO:** Cross-action-family preference pairs destabilize combat probabilities and trigger degenerate discard loops or premature weak plays. Keep DPO strictly **within-phase** (e.g., shop-vs-shop counterfactual rollbacks).
2. **Never starve Ante 1:** Keep Ante 1-2 at least `1x` weight (never `0x` and never `< 15%` of total turns), or early deaths wipe out late-Ante gains (`c152`: `35 -> 8` blinds).
3. **Always enforce a strict monotonic champion ratchet on multi-seed cold evals:** Static 1-turn Gyms are necessary diagnostics, never promotion criteria (`c141` hit `31/38` Gyms with `0/4` live blinds; `c152` hit `31/38` Gyms with `8/8` seeds dying in Ante 1).

---

## 5. Blackwell G4 (`95 GB`) Systems & Throughput Playbook (`5 tok/s -> 711 tok/s -> B=24 + bs=2`)

Running a 35B MoE in native PyTorch on Colab G4 (`RTX PRO 6000 Blackwell`, `sm_120`, `95 GB` VRAM, `177 GB` RAM, `162 GB` NVMe) started at **~5 tok/s** (naive BF16 HF eager generate) and scaled over **140x** in aggregate throughput while preserving sub-second 0-SGD weight swaps (`~0.02s`).

### The Inference Stack (`src/worker_35b.py`, `v8h_blackwell_fp8_gumbel_b24_4096`)
1. **Pure-Text `Qwen3_5MoeForCausalLM` (`7.2s` load):** Skip `model.visual.*` tensors and stub `sys.modules["torchvision"] = None` to avoid Colab wheel mismatches and save VRAM/load time (`693` tensors loaded in `7.17-7.29s`).
2. **Selective Per-Row FP8 `e4m3fn` MoE Experts (`69.33 GB -> 42.86 GB` VRAM):** Quantize routed experts on `L0..L34` (`fp8_cutoff_layer = 35`) on-the-fly during shard load (`66` expert tensors), keeping `L35..L39`, `shared_expert`, `linear_attn`, `self_attn`, and `lm_head` in native BF16. Saves **`26.5 GB` VRAM** with zero extra disk download and negligible drift (`L0 FP8 max_abs_diff = 0.00014..0.00024`). If a 0-SGD edit touches an FP8 layer, promote that layer to BF16 and flush CUDAGraphs.
3. **Triton Zero-Copy MoE Gather-GEMV (Decode, `N <= 16`):** Custom Triton kernel gathers active `top_k = 8` expert rows directly from FP8/BF16 weight tables with zero intermediate copy and register-accumulating `down_proj` (`256..1024` blocks saturating 188 Blackwell SMs, zero atomics; `L39 BF16 diff ~0.00049-0.00195`).
4. **Blackwell `sm_120` `torch._grouped_mm` (Prefill, `N > 16`):** Native grouped GEMM for batched prefill (`L39 self-test max_abs_diff = 0.00049-0.00195`).
5. **Fused Triton Zero-Centered `Qwen3_5MoeRMSNorm`:** Patches all `81` `D >= 1024` RMSNorm modules (`max_abs_diff = 0.00000`), explicitly skipping non-contiguous `D = 256` `q_norm`/`k_norm` (which would otherwise trigger a `1 GB` contiguous copy at large batch sizes).
6. **Static-Hybrid-Cache CUDAGraphs (`B=1..24`):** Pre-allocated static KV + GDN recurrent state buffers with verified `40/40` layer `data_ptr()` invariance. Buckets: `B in (1, 4, 7, 12, 16, 24)` x `L in (1024, 2048, 4096)`. Because CUDAGraphs read live tensor pointers, out-of-place FP32 -> BF16 weight edits take effect immediately without re-capturing graphs!
7. **CUDAGraph-Safe Gumbel-Max Per-Slot Temperature (`slot.temp`):**
   - Stores a `[B, 1]` FP32 buffer `slot.temp` inside each CUDAGraph slot and decodes via:
     ```python
     gumbel = -torch.log(-torch.log(u))
     next_tok = (logits + slot.temp * gumbel).argmax(dim=-1, keepdim=True)
     ```
   - At `slot.temp == 0.0`, decoding is **bit-for-bit greedy**. At `slot.temp > 0.0`, it performs exact per-slot categorical sampling inside the captured CUDAGraph, allowing mixed-phase batches (e.g., `T_shop=0.65`, `T_combat=0.35`, or `T=0.0` in the same `B=24` batch!).
   - Throughput trajectory: `~5 tok/s` (naive HF eager) -> `26 tok/s` (`B=1` BF16) -> `45 tok/s` (`B=1` CUDAGraph) -> `97-100 tok/s` (`B=1` FP8 + Triton + CUDAGraph) -> **`~711 agg tok/s`** batched (`B=12..16`) -> **`B=24`** CUDAGraphs for `96`-episode Dr. GRPO rounds (`G=4` x `24` seeds in ~10 minutes).

### The Training Stack (`70.5-71.8 / 95 GB` VRAM, Zero GDN Pad Corruption)
1. **Completion-Only `lm_head` Slicing (Mandatory for 248,320 Vocab):** Run `hs = model.model(input_ids=..., use_cache=False).last_hidden_state`, slice strictly to completion positions (`hs[:, p_len - 1 : -1, :]`), and pass only those tokens to `model.lm_head(...).float()` + `F.cross_entropy`. Keeps BF16 LoRA peak VRAM at **`70.4-71.8 GB / 95 GB`** (leaving `~23 GB` headroom!).
2. **Length-Bucketed `bs=2` Micro-Batching + 1-Step GDN Mask Self-Test (`src/run_c159_comp_scratchpad_8k.py`):**
   - Never use unpadded sequence packing on Qwen3.5/3.6 GDN (risks cross-sample recurrent state bleed).
   - Instead, sort examples by length, pair into `bs=2` right-padded mini-batches with `attention_mask`, and run a **1-step equivalence self-test** comparing `bs=2` completion hidden states against `bs=1` (`if max_abs_diff > 0.15`, automatically fall back to `bs=1`). Doubles training throughput safely on `95 GB` G4.
3. **Blackwell Triton Version Note:** Colab ships `triton 3.6.0` by default (which logs an `sm_120` warning for `fla` GDN2 kernels). Upgrading to `triton >= 3.7.1` (`3.9.0` recommended) unlocks native `fla` GDN2 kernels (~3x prefill).

### Hardware Meta-Lesson (Audit Utilization at Every Phase Transition!)
Every time you shift from **eval** to **SFT** or **RL**, run a 60-second **System-Level GPU Utilization & RL Signal/Hour Audit**:
- Check **VRAM %** (`43 GB / 95 GB` during `B=12` eval means you are leaving `B=24` CUDAGraphs on the table; `70 GB / 95 GB` at `bs=1` means `bs=2` fits cleanly).
- Check **tokens/turn** (`max_new=512` prose STaR burns 3x-5x more rollout time than a `75-100` token computational scratchpad at `max_new=192`).
- Optimize **verified RL signal per GPU-hour** (`effective_episodes * signal_density / wall_hour`), not just raw kernel `tok/s`.

---

## 6. Generalizable Blueprint for Qwen 9B, Qwen 4 35B, and Future Hybrid GDN/MoE Models

### Separating `Qwen3.6-35B-A3B`-Specific Findings from Generalizable Principles

| Dimension | `Qwen3.6-35B-A3B`-Specific (Do Not Blindly Copy) | Generalizable Principle (Transfers to `Qwen 9B`, `Qwen4-35B`, Hybrid GDN/MoE) |
| :--- | :--- | :--- |
| **Expert IDs & Atlas** | Goodfire Qwen3.6 `(L, E)` IDs (`L05_E173`, `L39_E107`, etc.) are unique to this checkpoint. | Cold-expert blank-canvas SwiGLU rule bank (`L_final`, zeroed `gate_up`/`down`) + one-sided margin router steering transfer to any sparse MoE (discover cold/domain experts via zero-atlas activation profiling). |
| **Residual Geometry** | Single `[B, S, 2048]` stream with `(1 + gamma)` zero-centered RMSNorm. | `Qwen4-35B` uses 4-stream Hyper-Connections (`hc_count=4`) with terminal `4->1` mixer: always compute `u_exact` via **1-step autograd VJP** instead of hardcoding `W_lm / rms`, and freeze HC/PLE modules. |
| **Thinking Mode** | Stock `Qwen3.6-35B-A3B` rambles (`0/14` `<think>` closes at 640t), requiring `L39_E107` or SFT to close. | Test native `reasoning_effort="low"` first (e.g., on `Qwen4-35B`). Always design a **computational scratchpad** (`data grouping -> decision`, 70-100t) rather than verbose prose or 1-pass answer templates. |
| **Inference Engine** | Custom PyTorch `worker_35b.py` (FP8 + Triton Gather-GEMV + `B=24` Gumbel-Max CUDAGraphs). | On models with mature `vLLM` + MTP support (or dense `Qwen 9B`), use in-process `vLLM` with `sleep(level=2)` + out-of-place FP32->BF16 `load_weights()` sync (never dynamic `enable_lora=True` on GDN). If custom PyTorch is needed, use static-cache CUDAGraphs + Gumbel-Max `slot.temp`. |
| **LoRA Targets** | `L8..L39` (SFT) / `L16..L36` (RL) on `linear_attn.in_proj_qkv/z/out`, `dt_bias`, `shared_expert`, `self_attn.q/k/v`. | **Universal for all Qwen3.5/3.6/4 hybrid GDN models:** always unlock `linear_attn.in_proj_qkv/z/out` (the #1/#2 circuit movers), give GDN `0.5x` LR, keep `in_proj_a/b` and `conv1d` frozen, **keep `self_attn.o_proj` frozen** for English safety and to block attention-copy regressions, and slice `lm_head` to completion tokens only. |
| **RL & Souping** | `c156b` CF-DPO + `c157b` Self-Play RFT + `c160` `B=24` Dr. GRPO on Balatro. | **Universal for multi-step games/agents:** layer-gate RL to the middle-upper strategic spine (`~40%..90%` depth), use strictly within-phase counterfactual DPO or group-centered Dr. GRPO (`G>=4`, skip zero-variance groups), keep early-stage states >= `1x` weight, and use 0-SGD exact-delta souping + monotonic multi-seed ratchets. |

---

### Day-0 Actionable Checklist: Bringing Up a Brand-New Hybrid GDN / MoE Model in < 2 Hours

1. **Minute 0-10: Environment & Architecture Preflight**
   - Audit observation blindspots (tooltips, boss/rule text, legal-action headers, recency footer `< 40` tokens before generation to counter GDN decay / sparse-attention eviction).
   - Quarantine 3 disjoint seed pools: `TRAIN_SEEDS`, `VAL_SEEDS` (16 seeds for monotonic ratcheting), and `TEST_SEEDS` (untouched until final eval).
   - Run a 30-second model probe: verify exact parameter names (`linear_attn.*`, `self_attn.*`, `mlp.shared_expert.*`, `mlp.gate.weight`), VRAM footprint, baseline `<think>` closing rate, and `ENG_LEAK=False` in both direct and thinking modes.
   - Lock in your fast rollout engine (`vLLM` + `sleep(level=2)` + out-of-place `load_weights()`, or FP8 + `B=24` Gumbel-Max CUDAGraphs) and audit **VRAM %**, **`B`**, and **tokens/turn** before launching any loop.
2. **Minute 10-25: Optional 0-SGD Floor (Only If Stock Fails Formatting / `<think>` Closing)**
   - If stock rambles or fails tool syntax, bind 1 cold `L_final` MoE expert (`routed_cnt_eng == 0`, zeroed `gate_up`/`down`) as a 0-SGD SwiGLU rule bank for `<think>` closing + `<tool_call>` entry. If native `reasoning_effort="low"` already closes cleanly, skip straight to Step 3.
   - Remember **train/eval parity**: once SFT starts, either keep the 0-SGD floor active during SFT or drop it cleanly from both train and eval.
3. **Minute 25-55: Cold-Start Computational-Scratchpad SFT (Full-GDN, `o_proj` Frozen)**
   - Never use 1-pass templates (breaks multi-card/multi-step reasoning) and avoid low-yield prose STaR rationalization (drops the hardest 55%-90% of states).
   - Construct a **70-100 token computational scratchpad** (`100%` yield, uniform across early + late stages, plus ~`10%` explicit error-recovery turns).
   - Train 1.0 epoch BF16 LoRA across the hybrid spine (`linear_attn.in_proj_qkv/z/out` at `0.5x` LR + `mlp.shared_expert` / dense MLP + `self_attn.q/k/v`; **freeze `self_attn.o_proj`, `in_proj_a/b`, `conv1d`, and unverified `mlp.gate` rows**).
   - Use **completion-only `lm_head` slicing** and **length-bucketed `bs=2+` with a 1-step GDN mask equivalence self-test** (never unpadded sequence packing).
   - Run a 10-second Frobenius X-ray after SFT to confirm GDN (`in_proj_qkv/z`) and MLP learned cleanly and check `ENG_LEAK=False` in both modes.
4. **Minute 55-110: Layer-Gated On-Policy RL (`~40%..90%` Depth) + Monotonic Ratchet**
   - Freeze lower parsing layers (`L00..L15` on a 40L model), terminal formatting layers (`L37..L39`), and `self_attn.o_proj`.
   - Alternate or combine:
     - **Within-Phase Counterfactual Rollback DPO** (replay late deaths to the last decision hub, run `K=4` retries, keep strictly within-phase pairs with `>= +2` stage gain; never cross-action-family DPO).
     - **High-Volume `B=24+` All-Phase Dr. GRPO** (`G=4` trajectories per seed, unnormalized group-centered advantage `clip(R_i - mean(R), -4, +4)`, skip zero-variance groups, mild KL + positive-advantage SFT anchor) + **Early-Stage `K=4` Combat Rescues** so early deaths never starve late-game learning.
   - Promote checkpoints **only** on strict improvement on the 16-seed cold `VAL_SEEDS` suite with `ENG_LEAK=False` (never static 1-turn Gyms alone).
5. **Minute 110-120: 0-SGD Cognitive-Lever Steering, Exact-Delta Souping & Final Cold Eval**
   - Extract contrastive residual directions (`L20..L34` `shared_expert.down_proj`, `mean_frob ~ 0.11`, projected orthogonal to `U_eng`) for high-level cognitive priors (`patience_discipline`, `focus_precision`). Keep single-lever norm around `0.11` (unscaled `2x`-norm sums overshoot).
   - Test `50/50` and `60/40` FP32 exact-delta soups (`src/soup_exact_deltas.py`) between your best SFT/RFT checkpoint and your best CF-DPO/GRPO checkpoint to maximize legality and minimize forfeits at zero training cost.
   - Run the untouched `TEST_SEEDS` suite once at greedy `do_sample=False` alongside the dual-mode `ENG_LEAK` check.

---

## 7. Final Session Addendum (`c157b` -> `c162`, Dec 20-21, 2026)

- **`c158_cfdpo_c157b` (`L16..L36` Shop CF-DPO `--min-gain 2` on `c157b`):** Jumped 16-seed cold performance from `33 -> 48` (`3.00/seed`, `+45%`), setting the all-time single-seed and single-hand chip record (`VAL15` Ante 5 Boss `b=14`, `best_hand = 14,008` chips, genuine `game_over`, `123/136` legal; `ENG_LEAK=False`).
- **`c159_comp_scratchpad` (`6,400` uniform-Ante `won8` + `600` exact `ERROR:` recovery traces):** Achieved the **first-ever perfect `12/12` Legality Gym and `100.00%` live legality (`167/167`, `0/16` forfeits)** and doubled poker `SKILL` (`4/12 -> 8/12`). Live blind total was `12/16` (`0.75/seed`) only because cloning `RuleBotV3` taught 0-discard Pair-spamming in Ante 1. Fix for next run: filter Ante-1 teacher traces for active draw-seeking discards (or immediately run `L16..L36` on-policy RL on top of `c159`).
- **0-SGD Broad Cognitive-Lever Steering (`c161`/`c162`, `L20..L34` `shared_expert.down_proj`, `mean_frob = 0.11`, orthogonal to `U_eng`, zero training, `ENG_LEAK=False` both modes, on top of `c158`):**
  - **`c158 + patience_discipline`:** **NEW ALL-TIME 16-SEED COLD CHAMPION: `61` blinds (`3.81/seed`, `+27.1%` over `c158`, `2/16` forfeits, `89.3%` legal, TWO genuine Ante-5 `game_over` runs: `VAL10` A5 `b=13` `9,472` & `VAL12` A5 `b=13` `7,760`)!**
  - **`c158 + focus_precision`:** **`55` blinds (`3.44/seed`, `+14.6%` over `c158`, `91.6%` legal, `VAL05` Ante 5 Boss `b=14` `7,128`)**.
  - `creative_synergy`: `46/16` (`2.88/seed`, `1/16` forfeits); `calm_optimism`: `38/16` (`2.38/seed`); `strategic_ambition`: `25/16` (new all-time native-CoT live legality `94.5%`, `1/16` forfeits); `quantitative_ev` (8-seed probe): `14/8` (`1.75/seed`, `84.3%` legal, hurts by burning tokens on arithmetic); unscaled `focus + creative` (`2x` norm): `25/16` (overshoots norm sweet spot).
- **Critical Hardware Gotcha (Blackwell `sm_120` + Triton 3.6.0):** Batched `bs=2` GDN2 training under `Qwen3_5MoeForCausalLM` (`use_cache=False`, Triton 3.6.0) produced `max_abs_diff = 5.23145` vs. `bs=1` even on equal-length zero-padding sequences (`1310, 1310`). Always upgrade to `triton >= 3.9.0` or keep a hard 1-step `bs=2 vs bs=1` equivalence gate before enabling batched GDN training.
- **Autonomous Governance:** Full 4-Dial Autonomous PI ("Author-Proxy") Agent Spec is saved at `autonomous-pi-Author-Proxy-spec.md` so future runs (`Qwen 9B`, `Qwen 4 35B`) enforce GPU utilization, plateau-breaker pivots, and monotonic ratchets automatically from Minute 0.
