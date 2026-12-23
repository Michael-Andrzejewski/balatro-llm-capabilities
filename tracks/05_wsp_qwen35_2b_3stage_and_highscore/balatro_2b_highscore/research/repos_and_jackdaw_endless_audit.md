# Balatro Local Repositories & `jackdaw` v1.3.0 Endless-Mode Audit

**Date:** 2026-12-12  
**Scope:** Strictly read-only audit of `balatro-bot`, `balatro-qwen-rl`, `balatro-qwen-rl-ambitious`, `balatro-4b-l4`, and `Desktop\AI\Platforms\balatro-bench`, plus direct CPU verification of `jackdaw` v1.3.0 Endless-mode mechanics, `naneinf` (`e308`) representation, high-score Jokers/Consumables/Bosses/Vouchers, multi-stake support, and a 50-seed CPU Endless benchmark (`50000..50049`) of `exp09`–`exp20`.

**Verification Artifacts Created (inside `research/`):**
- [check_jackdaw_endless.py](file:///<USER_HOME>/.gemini/antigravity/scratch/weight-space%20programming%20experiments/balatro_2b_highscore/research/check_jackdaw_endless.py) — CPU verification suite (25/25 high-score mechanics PASS, `e308`/`inf` & Ante-39 `nan` wall verified, Stakes 1–8 verified).
- [bench_ambition_endless50.py](file:///<USER_HOME>/.gemini/antigravity/scratch/weight-space%20programming%20experiments/balatro_2b_highscore/research/bench_ambition_endless50.py) — CPU 50-seed Endless Red Deck White Stake benchmark script (`50000..50049`).
- [bench_ambition_endless50_results.json](file:///<USER_HOME>/.gemini/antigravity/scratch/weight-space%20programming%20experiments/balatro_2b_highscore/research/bench_ambition_endless50_results.json) — Full per-seed JSON records for all 6 checkpoints (300 runs total).

---

## 1. Executive Summary & Key Findings

1. **The `balatro-bot` ("Ambition") Cold-Seed Ceiling Is ~`10^5.97` (`<1M`), NOT Exponential:**
   - Although `exp12`–`exp20` pilot pre-built `B5` Baron-Mime-Blueprint curriculum snapshots up to **Ante 21 and `10^56.68`–`10^60.22`**, **not a single checkpoint builds an exponential engine from Ante 1 on cold Endless seeds.**
   - On our fresh **50-seed CPU Endless Red Deck White Stake benchmark (`50000..50049`)** across `exp09`, `exp12`, `exp13`, `exp18`, `exp19`, and `exp20` (300 runs total):
     - **0 / 300 runs reached `1,000,000` (`10^6`)** in a single hand!
     - **0 / 300 runs reached Ante 12** (hard cap at Ante 11).
     - **0 / 300 runs ended with `Baron`, `Mime`, `DNA`, `Triboulet`, `Perkeo`, or `Invisible Joker`.**
     - Highest arithmetic mean best hand was **`128,483`** (`exp13_drspectred`, `64.0%` Ante-8 WR, max `860,865`) and **`112,613`** (`exp20_v111_consolidate_real`, `58.0%` WR, max **`932,942` = `10^5.97`**). Every top-hand board was a Pair-grinder (`Supernova + Green Joker + Card Sharp + Ramen + Duo/Acrobat/Cavendish`).
   - On 200-seed `VAL_SEEDS` (`1,000,000..1,000,199`), the highest single hand ever logged across `exp09`–`exp20` was `10^6.73` (`5.33M`, `exp19 @ 1.47M`), with max Ante still `11`.
2. **Silent Physics Bug Uncovered in `balatro-bot/src/focused_gyms.py`:**
   - In `exp16`–`exp20`, `focused_gyms.py` seeded synthetic Steel/Glass decks (`_mutate_deck_preset` and `B1`/`B2`/`D_death`) by setting `c["center"] = "m_steel"` and `c["center"] = "m_glass"` **without setting `c["ability"]["h_x_mult"] = 1.5` or `c["ability"]["x_mult"] = 2`**.
   - Direct testing in `jackdaw` v1.3.0 proved that the Rust scoring engine reads enhancement multipliers from `card["ability"]`, **not** `card["center"]`. Thus every pre-seeded Steel/Glass card in `exp16`–`exp20`'s Focused Gyms scored **`1.0x` (dud)** despite appearing as Steel/Glass in observations! **Any synthetic gym we build MUST populate `card["ability"]` (`h_x_mult=1.5`, `x_mult=2, extra=4`, `h_dollars=3`) or apply real consumables (`c_chariot`, `c_justice`, `c_devil`).**
3. **`jackdaw` v1.3.0 Is 100% Ready for Authentic Endless + `naneinf` + Multi-Stake Training:**
   - Verified **25 / 25** high-score Joker, Consumable, Boss, Voucher, Seal, Enhancement, and Edition mechanics with bit-exact Balatro 1.0.1o scoring math (`Baron`, `Mime`, `Blueprint`, `Brainstorm`, `Perkeo`, `Triboulet`, `The Idol`, `Sock and Buskin`, `Photograph`, `Hanging Chad`, `Dusk`, `Seltzer`, `Hack`, `DNA`, `Burglar`, `The Serpent`, `Director's Cut`, `Retcon`, `Showman`, `Invisible Joker`, `Bloodstone`, `Oops! All 6s`, `Steel`, `Glass`, `Polychrome`, `Red Seal`, `Cryptid`, `Deja Vu`, `Chariot`, `Death`, `Hanged Man`, `Mail-In Rebate`, `Golden Ticket`).
   - Verified **`e308` / `naneinf` overflow** (88 Red Seal Steel Kings with 4 Barons + 2 Mimes): `g.last_score.total` overflows IEEE-754 `f64` cleanly to `float('inf')`, clears the blind cleanly (`phase=ROUND_EVAL`), serializes cleanly via `{'$f': 'inf'}` in `snapshot()`, and produces **zero NaNs/Infs** in `observation_buffer()`.
   - Verified **Ante 39 hard wall**: `g.blind.chips` becomes `float('nan')` at Ante 39 (`Ante 38 = 4.50e288`), and `inf >= nan` is `False`, matching vanilla Balatro 1.0.1o bit-for-bit.
   - Verified **all 8 Stakes (`stake=1..8`, White → Gold)**: `$0` Small Blind (Red), faster scaling (Green/Purple), `-1` discard (Blue), and `eternal` / `perishable` / `rental` stickers (Black/Orange/Gold) all work natively in `Game.new("b_red", stake, seed)` and `BalatroGymnasiumEnv(stakes=[...], end_on_win=False)`.
4. **Implication for `balatro_2b_highscore`:**
   - Do **not** rely on `balatro-bot` (`exp12`–`exp20`) as an Endless high-score teacher—it is an elite Ante-1–8 tempo-survival teacher (`~50%` cold WR) trapped in a Pair-grinder attractor.
   - To push `Qwen3.5-2B` arithmetic-mean best hand into **`e10 → e50 → e308 (naneinf)`**, combine: (a) `balatro-qwen-rl-ambitious`'s fast action-only loop + anchor-stabilized exact-delta LoRA souping + `balatro-qwen-rl`'s tooltip fixes & `L13–L21` layer-gated RL + GDN prompt footer, with (b) an **explicit exponential-route teacher/planner** (adapting `balatro-4b-l4/teacher.py` & DrSpectred's `DRSPECTRED_STRATEGY.md` roadmap) and **schema-exact Endless synthetic labs**!

---

## 2. Audit of `balatro-bot` (`exp01` through `exp20`)

**Repo path:** `<USER_HOME>\.gemini\antigravity\scratch\balatro-bot`  
**Architecture:** Pure RL Entity-Transformer (`BalatroEntityActionNet`, ~1.36M params, 3L, `D=192`, `Da=96`), GPU `DenseBmmSubsetFeaturizer`, atomic `SwapBuyJoker` macro-action, zero search / zero lookahead, Arena-legal `red-1`.

### A. Evolution from `exp09` to `exp20` (from `ledger.md`, `process_log.md`, `runs/*/config.json`, `eval_history.json`, and TensorBoard logs)

`ledger.md` and `process_log.md` stopped at `exp12` (the 12-hour sprint champion: `45.0%` on 1,000 untouched `TEST_SEEDS` base game, `76,542` arith mean / `756,378` max on 100 Endless `PROMO` seeds). Subsequent runs **`exp13`–`exp20`** pushed further using DrSpectred's `482,040`-word corpus synthesis ([DRSPECTRED_STRATEGY.md](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-bot/balatro_research_stream_transcripts/DRSPECTRED_STRATEGY.md)) and native Rust **Focused Gyms** ([focused_gyms.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-bot/src/focused_gyms.py)):

| Run | Key Additions | Rollout Peak (Curric. Snaps) | 200-Seed Endless Val (`VAL_SEEDS`) Peak Win% | Val Mean Ante (Max) | Val `mean_best_log10` (Geom Mean) | Val `max_best_log10` (Raw Max) |
|---|---|---|---:|---:|---:|---:|
| `exp09_ambition_v81_baronmime_40M` | 120 staged Baron-Mime & Glass Shop snaps + zero-alloc featurizer | `A13, 10^12.27` | `39.0%` (`78/200`) | `7.54 (11)` | `4.489` (`30.9k`) | `5.615` (`412k`, @step 0) / `5.495` (`312k`, @2.95M) |
| `exp10_ambition_v82_selectinghand_40M` | `SELECTING_HAND` snaps (`B1–B4`, `G1–G2`), `extra_sel_hi` | `A18, 10^31.90` | `41.0%` (`82/200`) | `7.46 (11)` | `4.472` (`29.7k`) | `5.763` (`579k`) |
| `exp11_ambition_v83_synergy_pbrs_40M` | Shop Marginal Synergy feats + PBRS (`0.08`) + `B5` (`A16–18`) | `A21, 10^50.31` | `38.5%` (`77/200`) | `7.35 (11)` | `4.441` (`27.6k`) | `5.801` (`633k`) |
| `exp12_ambition_v84_huber_splitadv_40M` | Huber VF (`delta=2.0`) + Split-Adv Norm + `6/8` full / `2/8` Endless | `A21, 10^56.68` | `46.5%` (`93/200`) | `7.58 (11)` | `4.497` (`31.4k`) | `5.709` (`512k`) |
| `exp13_ambition_v9_drspectred_40M` | `use_drspectred_v9`: 18d `deck_feats` (Blue/Purple/Gold seals, max suit), 6 value-digging/Tarot feats, `compute_drspectred_potential_torch` PBRS (`0.85`), `archetype_snaps_v9.json` | `A21, 10^56.71` | `48.0%` (`96/200`, @1.47M) / `46.0%` (@4.42M) | `7.74 (11)` | `4.545` (`35.0k`) | `5.822` (`663k`) |
| `exp14_ambition_v91_joker_thin_40M` | Stronger thinning & S-tier Joker PBRS weights (`combo=0.35`) | `A21, 10^56.71` | `46.0%` (`92/200`) | `7.64 (11)` | `4.540` (`34.7k`) | `5.911` (`814k`) |
| `exp15_ambition_v92_unlock_stier_40M` | Learnable `stier_shop_prior` (`2` scalars) for Buy/SwapBuy S-tier jokers *(stopped @0.98M)* | `A21, 10^56.68` | `44.0%` (`88/200`, step 0 only) | `7.55 (11)` | `4.529` (`33.8k`) | `6.233` (`1.71M`) |
| `exp16_ambition_v10_gyms_stage1_40M` | `use_death_order_feats` (left-vs-right card quality) + 4 `FocusedGymEnv` workers (`stage1`: `A1` 60-joker draft + `B1` 25 Mega Arcana/Spectral packs) | `A21, 10^56.71` | `38.0%` (`76/200`, @1.47M) | `7.13 (11)` | `4.418` (`26.2k`) | `5.924` (`839k`) |
| `exp17_ambition_v101_stage2_2blind_40M` | 3 `FocusedGymEnv` workers (`stage3`: `A2` 2-blind survival + `B2` 2-blind deck-fix + `C` 4-blind real-$ shop bridge) | `A21, 10^56.77` | `47.0%` (`94/200`, @5.90M) | `7.75 (11)` | `4.577` (`37.7k`) | `5.864` (`730k`) |
| `exp18_ambition_v102_consolidate_real_40M` | Consolidate to real Balatro (`1` gym worker `stage3`, `2` late, `5` full, `lr=6e-5`) — **47.3% on 1,000 cold `TEST_SEEDS`** | **`A21, 10^60.22`** | **`55.0%`** (`110/200`, @4.42M) | **`7.89 (11)`** | `4.612` (`40.9k`) | `6.468` (`2.94M`, @2.95M) |
| `exp19_ambition_v11_exponential_labs_40M` | `use_death_pack_prior` + 3 `v11` gym workers: `D_combo` (concentrated exponential Joker pool on Steel-King/Glass-Face/Spade-King decks), `D_death` (high-density Death/Hanged Man/Chariot/Justice packs), `C` | `A21, 10^56.65` | `48.5%` (`97/200`, @1.47M) | `7.61 (11)` | `4.571` (`37.3k`) | **`6.727` (`5.33M`, @1.47M)** |
| `exp20_ambition_v111_consolidate_real_40M` | Final consolidation from `exp19/latest_model.pt` (`1` `v11` gym worker, `2` late, `5` full, `lr=6e-5`) | `A21, 10^56.63` | `50.5%` (`101/200`, @2.95M) | `7.88 (11)` | **`4.613` (`41.0k`)** | `5.937` (`865k`) |

*Note:* `eval_history.json` only logged `mean_best_log10` (log10 of geometric mean) and `max_best_log10`, not arithmetic mean. Section 3 below provides exact measured arithmetic means on 50 cold Endless seeds.

### B. Critical Bug Discovered in `balatro-bot/src/focused_gyms.py`

Inspecting [focused_gyms.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-bot/src/focused_gyms.py#L249-L323) and lines 665–677 alongside our `jackdaw` v1.3.0 verification revealed a subtle bug affecting `exp16`–`exp20`:
- `_mutate_deck_preset` (`kings_steel`, `faces_glass`, `spade_kings`, `*_heavy`) and `B1`/`B2`/`D_death` mutated cards via `c["center"] = "m_steel"` and `c["center"] = "m_glass"` **without mutating `c["ability"]`**.
- In `jackdaw` v1.3.0, applying `c_chariot` sets `ability["h_x_mult"] = 1.5` and `c_justice` sets `ability["x_mult"] = 2, ability["extra"] = 4`. Setting `center` alone leaves `h_x_mult = 0, x_mult = 1`, so pre-seeded Steel and Glass cards provided **zero multiplicative bonus** during `A1/A2/B1/B2/D_combo/D_death` rollouts!
- Combined with `exp12`–`exp20`'s entrenched 48M-step Pair-grinder prior (`Supernova` + `Green Joker` + `Blue Joker` + `Ramen` + `Card Sharp`), shallow `log10` scaling (`aux_log10_score=0.25`), and near-zero Voucher buying (`0.42%` in `exp12`; `Seed Money 1/55` in `exp18`), this explains why `exp19`/`exp20` showed only modest increases in `Brainstorm`/`Blueprint`/`Sock & Buskin` uptake and never broke out of the `<1M` cold-seed basin.

---

## 3. Fresh 50-Seed CPU Endless Benchmark (`50000..50049`, Red Deck White Stake)

Executed strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(8)`, greedy argmax, `end_on_win=False`, `max_steps=4000`, exact raw `float(game.last_score.total)` tracking) via [bench_ambition_endless50.py](file:///<USER_HOME>/.gemini/antigravity/scratch/weight-space%20programming%20experiments/balatro_2b_highscore/research/bench_ambition_endless50.py):

| Checkpoint | Step | Ante-8 Win% | Mean Blinds (Base /24) | Mean Ante (Max) | **Arith Mean Best Hand** | Median Best Hand | Geom Mean (`10^mean_l10`) | p90 Best Hand | **Max Single Hand (`log10`)** | Max-Hand Seed & Board |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `exp09_baronmime` (`best_winrate.pt`) | `2.95M` | `44.0%` (`22/50`) | `20.64` (`19.52`) | `7.42` (`11`) | **`56,844`** | `40,455` | `27,462` (`4.439`) | `118,398` | **`316,234`** (`5.500`) | `50014`: `Green, Supernova, Ramen, Acrobat, Card Sharp` |
| `exp12_v84_champ` (`best_winrate.pt`) | `2.95M` | `54.0%` (`27/50`) | `21.10` (`19.04`) | `7.64` (`11`) | **`105,609`** | `47,832` | `31,641` (`4.500`) | `250,695` | **`563,937`** (`5.751`) | `50021`: `Green, Burglar, Constellation, Baseball, Ramen` |
| `exp13_drspectred` (`best_endless.pt`) | `4.42M` | **`64.0%`** (`32/50`) | `23.00` (`20.30`) | **`8.06`** (`11`) | **`128,483`** | **`66,154`** | **`46,319`** (`4.666`) | `215,623` | **`860,865`** (`5.935`) | `50001`: `Green, Space, Acrobat, Duo, Ramen` |
| `exp18_v102_consolidate` (`best_winrate.pt`) | `4.42M` | `48.0%` (`24/50`) | `20.88` (`18.98`) | `7.30` (`10`) | **`67,328`** | `42,984` | `30,937` (`4.490`) | `170,553` | **`303,362`** (`5.482`) | `50014`: `Green, Ramen, Supernova, Acrobat, Card Sharp` |
| `exp19_v11_explabs` (`best_endless.pt`) | `1.47M` | `48.0%` (`24/50`) | `22.30` (`20.36`) | `7.74` (`11`) | **`90,382`** | `42,110` | `41,576` (`4.619`) | `182,135` | **`688,125`** (`5.838`) | `50045`: `Supernova, Green, Card Sharp, Cavendish, Constellation` |
| `exp20_v111_consolidate` (`best_winrate.pt`) | `2.95M` | `58.0%` (`29/50`) | **`23.02`** (`20.56`) | `8.04` (`11`) | **`112,613`** | `54,762` | `44,395` (`4.647`) | `241,944` | **`932,942`** (`5.970`) | `50031`: `Green, Supernova, Duo, Card Sharp, Ramen` |

### Final Joker Adoption Breakdown (50 Cold Seeds Each)
- **Universal dominant core across all 6 checkpoints:** `j_supernova` (`26–30/50`), `j_green_joker` (`21–24/50`), `j_blue_joker` (`11–21/50`), `j_burglar` (`11–15/50`), `j_card_sharp` (`12–13/50`), `j_ramen` (`9–15/50`).
- **Exponential Endless jokers across all 300 runs:**
  - `exp09`: `1 Hanging Chad, 1 Brainstorm, 1 Mail-In Rebate` (0 Baron, 0 Mime, 0 Blueprint).
  - `exp12`: `1 Idol, 1 Hanging Chad, 1 Showman` (0 Baron, 0 Mime, 0 Blueprint, 0 Brainstorm).
  - `exp13`: `1 Hanging Chad, 1 Brainstorm, 1 Photograph`.
  - `exp18`: `2 Blueprint, 2 Hanging Chad, 1 Idol, 1 Golden Ticket`.
  - `exp19`: `5 Brainstorm, 3 Photograph, 2 Blueprint, 2 Hanging Chad, 1 Golden Ticket`.
  - `exp20`: `4 Brainstorm, 3 Sock & Buskin, 2 Blueprint, 2 Dusk, 1 Idol, 1 Photograph, 1 Hack, 1 Showman`.
  - **Strictly `0 / 300` runs** held `j_baron`, `j_mime`, `j_dna`, `j_triboulet`, `j_perkeo`, or `j_invisible` at run end. **Strictly `0 / 300` runs** scored `>= 1,000,000`.

---

## 4. Audit of Sibling Repositories

### A. `balatro-qwen-rl-ambitious` (and `balatro-qwen-rl`)
**Paths:** `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl-ambitious` & `<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl`  
**Goal:** Push standalone `Qwen3.5-2B` (hybrid GatedDeltaNet + FullAttn) on Red Deck White Stake **Ante-8 win rate** (base game only—did **not** run Endless).

- **What `balatro-qwen-rl-ambitious` built:**
  1. **Compact v5 Action-Only Text Format (`src/balatro_text.py`):** Structured `<tool_call>` JSON with `max_new_tokens=48` (no `<think>`), complete player-view Boss rules (all 28 bosses), explicit `[xM]/[Retrig]/[+M]/[+C]/[Econ]` role tags, and corrected Tarot/Voucher/Joker rule tooltips (`_TAROT_TIPS`, `_VOUCHER_TIPS`, `_JOKER_RULE_TIPS`). Result: **1.8× faster** rollouts (`545s` / ~9.1 min per 50 full games on L4 vs `16.5 min` with compact `<think>`).
  2. **Clean Uniform-Ante SFT + SuperTeacher Hard-Seed & Nemesis CPU Rescue (`gen_v5_uniform_20k.py`, `gen_v5_super_teacher_hard.py`, `cpu_nemesis_rescue.py`):** Used `exp20_ambition_v111_consolidate_real_40M/best_winrate.pt` (`pass@16` stochastic slots) + exact-clear `preview_play` polish, stripping `SwapJokersLeft/Right` to permanently eliminate Markovian 2-cycle timeouts (`0` timeouts, `99.98%` legal actions).
  3. **Multi-Depth Rollback Tree-RFT + First-Divergence DPO (`scripts/train_tree_rft.py`):** Rewound failed seeds to shop snapshots (`snaps[-1]`, `snaps[-3]`, `snaps[0]`) with early-stop sibling cancellation (`wave1` `K=4` -> `wave2`).
  4. **Exact-Delta LoRA Basin Souping & Zero-Truncation Stacked PEFT Export (`eval_lora_soup.py`, `eval_final_soup_sprint.py`):** Computes $W_{\text{soup}} = W_0 + \frac{1}{K}\sum_i \frac{\alpha_i}{r_i}(B_i A_i)$ in FP32 (never averaging `lora_A`/`lora_B` separately!) and exports exact stacked `r = sum(r_i)` PEFT weights.
- **What it achieved & learned (cross-checked with `Observatory/notes/qwen35-2b-balatro-rl-synthesis-2026-12-12.md`):**
  - **Champion (`Soup_2way_AB` = `0.5*(A + B)`):** **`44.0%`** on `VAL50` (`15000..15049`, `19.42` blinds) and **`34.0%`** on untouched `COLD TEST50` (`20000..20049`, `17.96` blinds, `99.98%` legal, `0` timeouts, `invalid_action_mode="terminate"`), statistically tied with `balatro-qwen-rl`'s Default `v6` CF-DPO (`34.0%`, `18.14` blinds) at 1.8× speed.
  - **Falsified approaches (do not repeat):**
    - *Unregularized Tree-RFT* collapsed `38% -> 8.6–15.8%` every time (zero KL penalty to $\pi_{\text{ref}}$; boilerplate JSON hid decision-token drift).
    - *Unanchored late-branch souping (`0.5*(B + C)` without common ancestor `A`)* collapsed to **`0.0%` (`0/29`)** while remaining `100%` legal; anchoring with `A` restored `44.0%`.
    - *Unprotected full-model RL* corrupted `L23` output head and `L00–L12` prompt parsing; mechanistic probes proved phase separation lives in **`L13–L21`**, and GatedDeltaNet layers decay early prompt tokens (`BOSS + JOKERS`) to `<0.5%` survival unless echoed `<40` tokens before `LEGAL TOOLS` (or unlocking the `288` `dt_bias` scalars).
    - *vLLM `enable_lora=True` on Qwen3.5 GDN* is a silent no-op (`vllm#49354`); always merge FP32→BF16 out-of-place and call `load_weights()`.

### B. `balatro-4b-l4`
**Path:** `<USER_HOME>\.gemini\antigravity\scratch\balatro-4b-l4`  
**Status:** Complete 24-hour Colab L4 codebase (`config.py`, `env_wrapper.py`, `teacher.py`, `rollout_worker.py`, `train_worker.py`, `orchestrator.py`, `balatro_4b_l4_24h.ipynb`), **designed but not yet executed.**

- **Target metric & design directly aligned with Endless High-Score:**
  - Base model: `Qwen/Qwen3-4B-Instruct-2507` (LoRA `r=64, alpha=128`), official metric = **arithmetic mean of Best Hand score (`naneinf = 1e308`)**, Red Deck White Stake, `end_on_win=False`, strict Overseer exploit blacklist (`crimson_bean_reload`, `multi_chicot_manacle`, `post_score_animation_drag`, `save_scum`, `rng_peek`).
  - **Clean subprocess swap (`orchestrator.py`):** Alternates `rollout_worker.py` (vLLM FP8 + XGrammar Rust-regex legal action constraints + prefix caching, `FAST` vs `PLAN` turn modes) and `train_worker.py` (PyTorch BF16 LoRA, SFT → 6 rounds ReST-EM → 6 rounds RLOO with Schulman `k3` KL + entropic tail weighting).
  - **Tail-aligned utilities (`config.py`):** `utility_early` (piecewise log10 + milestones at `1e6, 1e9, 1e12, 1e15, 1e20, 1e30, 1e50, 1e100, 1e200, 1e308`) → `utility_late` ($L + 0.02\max(0, L-12)^{1.5}$) bridging geometric mean toward `e308` arithmetic mean.
  - **Pure-Python Human-View Endless Teacher (`teacher.py`, 1,987 lines):** Implements explicit Routes A (`Baron + Mime + Red Seal Steel Kings + Blueprint/Brainstorm + DNA + Burglar + The Serpent`), B (`Perkeo + Cryptid/Observatory`), and C (`Idol/Triboulet + Sock & Buskin + Red Seal Polychrome Glass Flush Five`). **Caveat:** Needs live `jackdaw` v1.3.0 validation before use—`env_wrapper.py` was written defensively against hypothetical `jackdaw` API signatures (e.g., calls `game.player_view()` without the required `key` arg and `game.to_dict()` / `replace_state()`), so verify/adapt `env_wrapper.py` to `jackdaw` v1.3.0's verified `bot_view()` / `last_score.total` / `_g.snapshot()` API before running!

### C. `Desktop\AI\Platforms\balatro-bench`
**Path:** `<USER_HOME>\OneDrive\Desktop\AI\Platforms\balatro-bench`  
Live vanilla Steamodded Balatro benchmark on fixed seed **`BENCHMRK`** (Red Deck, White Stake). Key leaderboard anchors (`bench-results.md`):
- **#1 (`1.0777e51`, Ante 18):** GPT-6-Astra (seed-informed + [AUTHOR]-coached): Double Tag → Juggle Tag (hand size 15) + 3 Blueprints copying negative DNA → 17 held Red Seal Steel Kings with 2 BP on Baron + 1 BP on Mime.
- **#2 (`5.32e19`, Ante 15):** [AUTHOR] (human rematch, seed-informed): Baron + Mime + Blueprints + Red Seal Steel Kings, High Card mainline.
- **#3 (`9.49e11`, Ante 13 — #1 cold blind AI record):** Gemini 4 Neon (zero seed, zero journal): `Dusk + 2× Ancient Joker + 2× Foil Brainstorm` on a 5-Diamond Flush (`QD Steel Red Seal`, 44 triggers) clearing Ante 13 Boss `The Flint`.
- **#4 (`7.14e11`, Ante 13):** GPT-6-Astra (seed-informed): `Blueprint + Hanging Chad + 3× Photograph` (via 2 Invisible Jokers) on level-33 Full House.
- **Key strategic lesson (`bench-lessons.md` + `bench-results.md`):** Additive scaling dies around Ante 10 (`~1e6`); crossing `e10 → e20 → e50+` requires multiplicative retrigger products (`A × B` balanced copiers on scoring vs retrigger jokers), economy compounding (`$25` cap by Ante 2 → `$200–$5,000+` via Mail-In Rebate / Golden Ticket / Purple Seals / Gold Kings), and proactive Boss Blind scouting/rerolling (`The Plant`, `The Water`, `Amber Acorn`).

---

## 5. Direct CPU Verification of `jackdaw` v1.3.0 Endless Mode & Mechanics

Verified via [check_jackdaw_endless.py](file:///<USER_HOME>/.gemini/antigravity/scratch/weight-space%20programming%20experiments/balatro_2b_highscore/research/check_jackdaw_endless.py) on CPU using both `balatro-bot\.venv` and `balatro-qwen-rl\.venv` (both have **`jackdaw == 1.3.0`** installed).

### A. Exact Endless Mode API & `best_hand_score` Tracking
- **Raw Engine (`jackdaw.core.Game`):**
  - `g = Game.new(back="b_red", stake=1, seed="SEEDSTR")` — has **no** `endless` boolean argument because **Endless is automatic**!
  - Clearing the Ante 8 Boss sets `g.won = True` and `g.ante = 9` (`snapshot["run"] == {'back': 'b_red', 'challenge': None, 'seed': ..., 'stake': 1, 'win_ante': 8, 'won': True}`), transitions to `ROUND_EVAL -> CashOut() -> SHOP -> NextRound() -> BLIND_SELECT` (Ante 9 Small Blind), and plays seamlessly into Endless.
- **Gym / Env Wrappers (`BalatroGymnasiumEnv` & `BalatroEnvironment`):**
  - Both accept **`end_on_win: bool = False`** (default is `True`).
  - Verified live on an Ante-8 Boss clear:
    - `end_on_win=True` → immediately returns `terminated=True`, `info["balatro/won"]=True`, `info["balatro/ante_reached"]=9`.
    - `end_on_win=False` → returns `terminated=False`, continues through Ante 9+ until `GAME_OVER` or `max_steps`.
- **Tracking `best_hand_score`:**
  - `jackdaw` v1.3.0 does **NOT** store a run-level `best_hand_score` in `Game`, `bot_view()`, or `snapshot()["game"]`.
  - Instead, after every `PlayHand`, **`g.last_score`** is always populated (even with default `g.record_scoring = False`!) as `jackdaw.core.views.Score(hand_type, chips, mult, total, dollars, debuffed)`.
  - Our wrapper must track `best_hand = max(best_hand, sanitize(float(g.last_score.total)))` after every `PlayHand`. (Setting `g.record_scoring = True` additionally populates `g.last_play` with full trigger-by-trigger `ScoreEvent` traces.)
  - *Note on `player_view()` vs `bot_view()`*: `Game.player_view(key)` requires a key string argument; use `Game.bot_view()` (no args) for the full player-legal JSON dict view.

### B. Numeric Limits, `e308` / `naneinf`, and Ante-39 Wall
Tested live with `[Blueprint, Blueprint, Blueprint, Baron, Blueprint, Mime]` (4 Barons + 2 Mimes = `5 × 4 = 20` triggers of `1.5×` per held Red Seal Steel King, `~3325.26×` / `+3.522 log10` per King):

| Held RS Steel Kings | `preview_play.total` | `g.last_score.total` (`type`) | `g.chips` | Phase After Play | `snapshot()` Round-Trip | `observation_buffer()` NaN / Inf |
|---:|---|---|---|---|:---:|:---:|
| `1` | `189,539` | `189,539` (`int`) | `189,539.0` | `SELECTING_HAND` | OK | `0 / 0` |
| `10` | `1.157e+36` | `1.157e+36` (`float`) | `1.157e+36` | `ROUND_EVAL` | OK | `0 / 0` |
| `40` | `5.225e+141` | `5.225e+141` (`float`) | `5.225e+141` | `ROUND_EVAL` | OK | `0 / 0` |
| `87` | `1.753e+307` | `1.753e+307` (`float`) | `1.753e+307` | `ROUND_EVAL` | OK (`1.753e+307`) | `0 / 0` |
| **`88`** | **`inf`** | **`inf` (`float`, `isinf=True`)** | **`inf`** | **`ROUND_EVAL` (clears!)** | **OK (`{'$f': 'inf'}`)** | **`0 / 0`** |
| **`95`** | **`inf`** | **`inf` (`float`, `isinf=True`)** | **`inf`** | **`ROUND_EVAL` (clears!)** | **OK (`{'$f': 'inf'}`)** | **`0 / 0`** |

- **White Stake Small Blind Ante Scaling (`jackdaw` v1.3.0):**
  - Ante 1: `300` | Ante 8: `50,000` (Boss `100,000`) | Ante 9: `110,000` | Ante 10: `560,000` | Ante 11: `7.20e6` | Ante 12: `3.00e8` | Ante 15: `7.70e16` | Ante 20: `4.30e43` | Ante 24: `1.60e77` | Ante 30: `2.10e149` | Ante 35: `2.80e230` | **Ante 38: `4.50e288`** | **Ante 39+: `nan` (`float`)**.
- **Ante 39 Behavior:** Playing an `inf` (`naneinf`) hand on Ante 39 sets `g.chips = inf`, leaves `phase = SELECTING_HAND` (`hands_left` decrements `4 -> 3`), because `inf >= nan` is `False` in IEEE-754. Thus **Ante 38 is the max clearable Ante** and **Ante 39 is an impassable `nan` wall**, matching vanilla Balatro 1.0.1o bit-for-bit.
- **Snapshot JSON Schema Gotchas (Critical for Synthetic Labs):**
  1. `inf` / `nan` serialize cleanly using tagged objects (`{'$f': 'inf'}`), so `json.loads` / `from_snapshot` work even after `naneinf`.
  2. When injecting cards into snapshots, setting `card["center"]` alone does **not** activate enhancement scoring—you must also populate `card["ability"]` (`m_steel`: `h_x_mult=1.5`; `m_glass`: `x_mult=2, extra=4`; `m_gold`: `h_dollars=3`).
  3. Card editions in snapshots are objects, not strings: e.g. `{'polychrome': True, 'type': 'polychrome', 'x_mult': 1.5}`.
  4. Adding vouchers via `debug_add("v_directors_cut")` does **not** trigger voucher activation; redeem them via `RedeemVoucher(0)` in `SHOP`.

### C. High-Score Mechanics Verification Matrix (**25 / 25 PASSED**)

Every requested Joker, Consumable, Boss, Voucher, Enhancement, Edition, and Seal exists in `jackdaw` v1.3.0's registries (`30/30` centers + `bl_serpent`) and passed live exact-math execution tests:

| Category | Verified Mechanics | Live CPU Test Assertion & Result |
|---|---|---|
| **Baron / Mime / Copy / Steel / Red Seal** | `j_baron`, `j_mime`, `j_blueprint`, `j_brainstorm`, `m_steel`, Red Seal | Baron=`24` (`16×1.5`), +Mime=`36`, +Steel+Red=`182` (`16×1.5^6`), `[Baron, BP→Mime, Mime, BS→Baron]`=`2,075` (`16×1.5^{12}`) — **PASS** |
| **PhotoChad** | `j_photograph`, `j_hanging_chad` | 1 King High Card = `280` (`(5+30)×2^3`) — **PASS** |
| **Triboulet / Sock / Glass / Poly** | `j_triboulet`, `j_sock_and_buskin`, `m_glass`, Polychrome, Red Seal | 1 RS Poly Glass King = `7,560` (`(5+30)×(2×1.5×2)^3`) — **PASS** |
| **The Idol** | `j_idol`, `j_sock_and_buskin` | Matching King of Spades + Sock = `100` (`(5+20)×2^2`) — **PASS** |
| **Retrigger Suite** | `j_dusk`, `j_selzer`, `j_hack` | Dusk: `hands=2 → 30`, `hands=1 → 100`; Seltzer: `100` & decrements `extra: 10→9`; Hack + Glass `5S` = `60` — **PASS** |
| **Probability & Shatter** | `j_bloodstone`, `j_oops`, `m_glass` shatter | 5-Heart SF + Bloodstone + Oops = `9,051` (`149×8×1.5^5`, 100% proc); Glass + 2×Oops shatters (`45→44` cards) — **PASS** |
| **Scaling / Hand-Size Engines** | `j_dna`, `j_burglar`, `bl_serpent` | BP+DNA adds `+2` exact RS Steel Kings (`46→48`); BP+Burglar sets `10` hands / `0` discards; Serpent draws 3 after 1-card play (`hand: 8→10→12`) — **PASS** |
| **Boss Rerolling** | `v_directors_cut`, `v_retcon` | Director's Cut: `1` `RerollBoss` then disabled (`bl_hook→bl_goad`); Retcon: `5/5` consecutive `RerollBoss` calls — **PASS** |
| **Duplication & Pool Modifiers** | `j_perkeo`, `j_invisible`, `j_ring_master` (Showman) | Perkeo spawns Negative `c_cryptid` on `NextRound()`; Invisible (`invis_rounds=2`) sell duplicates `j_baron`; Showman rolls owned jokers in shop — **PASS** |
| **Deck-Fixing Consumables** | `c_cryptid`, `c_deja_vu`, `c_chariot`, `c_death`, `c_hanged_man` | Cryptid `+2` exact RS Steel Kings; Deja Vu → Red Seal; Chariot → `m_steel`; Death turns left card into exact copy of right; Hanged Man destroys 2 — **PASS** |
| **Endless Econ Engines** | `j_mail` (Mail-In Rebate), `j_ticket` (Golden Ticket) | Mail-In Rebate discarding 2 matching Kings `$10→$20`; Golden Ticket playing RS Gold King `$10→$18` — **PASS** |

### D. Multi-Stake Verification (Stakes `1..8`, White → Gold)
All 8 stakes work natively via `Game.new("b_red", stake, seed)` and `BalatroGymnasiumEnv(back_keys=["b_red"], stakes=[...], end_on_win=False)`:

| Stake ID | Name | Discards (Red Deck) | Ante-1 SB (Reward) | Ante-8 SB | Shop Stickers Observed (30 rerolls) |
|---:|---|---:|---:|---:|---|
| `1` | White | `4` | `300` (`$3`) | `50,000` | none |
| `2` | Red | `4` | `300` (`$0`) | `50,000` | — |
| `3` | Green | `4` | `300` (`$0`) | `100,000` | — |
| `4` | Black | `4` | `300` (`$0`) | `100,000` | `eternal: 14` |
| `5` | Blue | `3` | `300` (`$0`) | `100,000` | — |
| `6` | Purple | `3` | `300` (`$0`) | `200,000` | — |
| `7` | Orange | `3` | `300` (`$0`) | `200,000` | `eternal: 14, perishable: 12` |
| `8` | Gold | `3` | `300` (`$0`) | `200,000` | `eternal: 14, perishable: 12, rental: 17` |

Stickers are cleanly exposed on Python card objects (`card.eternal`, `card.perishable`, `card.perish_tally`, `card.rental`) and in snapshot JSON (`card["stickers"]`), and `BalatroGymnasiumEnv(stakes=[1, 3, 8])` verified sampling all requested stakes in `snapshot["run"]["stake"]`.

---

## 6. Concrete Design Takeaways for `balatro_2b_highscore`

1. **Do NOT distill Endless high-score trajectories from `balatro-bot` (`exp12`/`exp20`) alone:** Use `exp13`/`exp20` *only* if you want an Ante-1–4 survival warm-start; for `e10 → e50 → e308`, build or adapt a **real exponential-route algorithmic teacher/search planner** (starting from `balatro-4b-l4/teacher.py`'s Routes A/B/C + DrSpectred's `DRSPECTRED_STRATEGY.md` Econ → Purple Seal → Gold Kings → Idol/PhotoChad → Baron+Mime+BP+DNA → Burglar+Retcon+Serpent pipeline) verified directly against `jackdaw` v1.3.0.
2. **Fix the two known `Qwen3.5-2B` architectural bottlenecks from day one:**
   - Echo a 1-line `STAKE + BOSS + JOKERS + ARCHETYPE/DECK` footer `<40` tokens before `LEGAL TOOLS` to bypass GatedDeltaNet early-token decay (`<0.5%` survival otherwise), and include Stake stickers (`[Eternal]`, `[Perish:N]`, `[Rental]`) for multi-stake generalization.
   - Use **action-only** (or ultra-compact `PLAN` on shop/pack/boss only) + **layer-gated RL (`L13–L21`)** + **KL anchor + anchor-stabilized exact-delta LoRA souping**.
3. **Never ship synthetic Endless gyms without verifying `card["ability"]`:** Use native `c_chariot`/`c_justice`/`c_devil` or explicitly populate `ability.h_x_mult=1.5`, `ability.x_mult=2, extra=4`, `ability.h_dollars=3`, and dict editions (`{'polychrome': True, 'type': 'polychrome', 'x_mult': 1.5}`), and assert exact expected `preview_play().total` in unit tests!
4. **Track exact `best_hand = max(best_hand, min(1e308, float(g.last_score.total)))` externally** and cap `inf`/`nan` to `1e308` cleanly; terminate or score-cap cleanly upon hitting Ante 39 (`math.isnan(g.blind.chips)`).
