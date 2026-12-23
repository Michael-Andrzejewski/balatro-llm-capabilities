# Past Gemini Conversations: Balatro, Qwen 2B/4B, Ambition, Exponential Scoring & Weight-Space Programming Lessons

**Compiled:** 2026-12-12  
**Audit Scope:** All relevant Gemini conversations in `<USER_HOME>\.gemini\antigravity\brain\` (348 directories scanned; ~18 core Balatro/Qwen/WSP/RL sessions from Dec 6–12, 2026 inspected directly via `.system_generated\logs\transcript.jsonl` and artifacts), cross-verified against local ledgers and benchmark files (`balatro-bot/ledger.md`, `weight-space programming experiments/results/FINAL_SYNTHESIS_REPORT.md`, `balatro-bench/bench-results.md`, `[REDACTED_UNRELATED_PROJECT]/results/2026-12-06-hydrogen-solo-vs-3p.md`, `balatro-4b-l4/config.py`, and `<NOTES_DIR>/notes/`).

---

## 0. Index of Key Audited Conversations

| Conversation ID | Topic / Track | Dates | Key Artifacts / Workspaces |
|---|---|---|---|
| `<UUID>` | **Default Qwen 2B Balatro RL Environment** (SFT, GRPO, PRM, Spectral Surgery, v4/v5 Prompt, v6 CF-DPO) | Dec 9–11 | `balatro-qwen-rl`, `qwen_balatro_progress.html`, `qwen_mechinterp.html` |
| `<UUID>` | **Ambitious Refining Qwen 2B Balatro** (12h sprint: Action-only SFT, Tree-RFT, Exact-Delta Basin Souping) | Dec 11 | `balatro-qwen-rl-ambitious` |
| `0f48b29f`, `29ae7209`, `d8100ad6` | **Neutral Judge Audits** (Default vs. Ambitious head-to-head evaluations) | Dec 11–12 | Transcripts |
| `<UUID>` | **Ambition Pure-RL Bot** (`exp01`–`exp20`, v1–v11.1, Endless Baron/Mime, Focused Gyms, Exponential Labs) | Dec 7–9 | `balatro-bot`, `ledger.md`, `ante21_decision_chart.html` |
| `<UUID>` | **Hydrogen DrSpectred Strategy Research** (36 transcripts, 482k words, Gold Stake & Endless strategy) | Dec 8 | `balatro-bot/balatro_research_stream_transcripts/DRSPECTRED_STRATEGY.md` |
| `<UUID>` | **Weight-Space Programming Experiments** (Pure 0-SGD WSP Exp 1–5 + Coprocessor Hybrids Aug-1/2A/2B) | Dec 11–12 | `weight-space programming experiments/results/FINAL_SYNTHESIS_REPORT.md` |
| `<UUID>` | **Weight-Space RL Diagnostics** (Layer cosine map, `v4 RL` `L23` corruption, GDN decay `exp(sum(g_t))`) | Dec 11 | `brain/35c03a57.../scratch/diag_*.py` |
| `<UUID>` | **Pure Rule-Bot / Mechinterp Distillation** (`exp12_rulebot_v1`–`v3` + Goodfire functional sparsity check) | Dec 11 | `balatro-rulebot-mechinterp/exp12_rulebot_v3.py` |
| `<UUID>` | **4B Endless / `naneinf` L4 24h Pipeline Design** (`Qwen3-4B` vs `Qwen3.5-4B`, ReST-EM + RLOO) | Dec 11 | `balatro-4b-l4/` (`config.py`, `orchestrator.py`, `teacher.py`, etc.) |
| `<UUID>` | **Balatro Bench (`BENCHMRK`) Neon Cold-Start & Long-Horizon Relay Plan** | Dec 9–10 | `balatro-bench/bench-results.md`, `balatro-bench-neon-results.md`, `neon-relay-1-plan-review.md` |
| `<UUID>` | **Balatro Negotiation / Collaboration Bench** (Hydrogen Solo vs. 3P + `RESEARCH_PLAN.md`) | Dec 6 | `[REDACTED_UNRELATED_PROJECT]/results/2026-12-06-hydrogen-solo-vs-3p.md` |
| `e6941d9c`, `2be0036d`, `9b31d140`, `340b2d22`, `542add69`, `cddea65d` | **Auxiliary Ops & Methods** (Weight Space Labs Theta, Open-Source RL / CAST, Tinker, `/learn`, X critique, Synthesis) | Dec 8–12 | `learning_proposal.md`, `Observatory/notes/qwen35-2b-balatro-rl-synthesis-2026-12-12.md` |

---

## 1. Exact Benchmark Numbers Across Every Model Family & System

### 1.1 Standalone `Qwen/Qwen3.5-2B` (`jackdaw` v1.3.0, Red Deck, White Stake)

> **Critical Scope Fact (Endless & Multi-Stake):** **Zero** standalone `Qwen3.5-2B` runs were evaluated in **Endless mode (`endless=True`)** or on **higher stakes (`stake > 1`, Red–Gold Stake)**. Every 2B run below is **Red Deck, White Stake (`stake=1`), base Ante-8 game** (`max_blinds = 24`). Consequently, standalone 2B peak single hands cap in the low `10^5` range (`~211k–239k`).

| Track / Checkpoint | Eval Split & Protocol | `blind_gym` | Ante-8 Win Rate | Mean Blinds | Mean Ante | Max Single Hand | Tool Legal | Throughput / Eval Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Stock `Qwen3.5-2B` (non-think, old prompt, `835ee7c0`) | `10000..10019` (20) | `14.0%` | `0.0%` (`0/20`) | `0.00` | `1.00` | — | `31.8%` | — |
| Stock `Qwen3.5-2B` (`v4` prompt, `afce8812`) | `10000..10019` (20) | `56.0%` (28/50) | `0.0%` (`0/20`) | `1.70` | `1.35` | `6,303` | `69.5%` | — |
| Pure WSP `Exp 2` (`Steer2Edit`, 0 SGD, `afce8812`) | `10000..10019` (20) | `62.0%` (31/50) | `0.0%` (`0/20`) | `2.45` | `1.55` | `4,356` | `81.4%` | `KL=0.00112`, `ppl=8.683` |
| Pure WSP `Exp 3` (`AlphaEdit L16..23`, 0 SGD, `afce8812`) | `10000..10019` (20) | **`96.0%`** (48/50) | `0.0%` (`0/20`) | `2.85` | `1.65` | `14,800` | `89.1%` | `KL=0.00115`, `ppl=8.650` |
| Pure WSP `Exp 5` (`Exp2 + Exp3 Seq`, 0 SGD, `afce8812`) | `10000..10019` (20) | `72.0%` (36/50) | `0.0%` (`0/20`) | `3.05` | `1.70` | `8,056` | `80.8%` | `KL=0.00166`, `ppl=8.700` |
| Default Short-CoT SFT (1.5k, `835ee7c0`) | `10000..10019` (20) | `50.0%` | `0.0%` (`0/20`) | `1.00` | — | — | `100.0%` | — |
| Default GRPO v3 / v6 (`835ee7c0`) | `10000..10019` (20) | `84.0%` | `0.0%` (`0/20`) | `2.40` | `1.45` | `4,278` | `~97.0%` | Local RTX 5070 |
| Default `Amb-10k SFT` (7-mod, old prompt, `835ee7c0`) | `10000..10019` (20) | `92.0%` | `5.0%` (`1/20`) | `9.60` | `3.75` | `32,421` | `99.61%` | First Ante-8 win (`seed=10013`) |
| Default `Amb-30k v3 GDN` (10-mod, old prompt, `835ee7c0`) | `10000..10019` (20) | `92.0%` | `5.0%` (`1/20`) | `10.00` | `3.90` | `29,697` | `99.84%` | 18 GDN layers unlocked |
| Default `v3 GDN` + `v4` prompt (0-shot, `835ee7c0`) | `10000..10019` (20, fallback) | **`100.0%`** (20/20) | `20.0%` (`4/20`) | `12.95` *(12.25 re-eval)* | `4.85` *(4.65)* | `53,763` *(123,255)* | `99.83%` | `335 tok/s` BF16 vLLM L4 |
| Default `v5` 10-Mod GDN SFT (40k compact, `835ee7c0`) | `10000..10049` (50, fallback, `max_turns=450`) | — | `30.0%` (`15/50`) | `17.66` | `6.50` | `196,560` | `99.95%` | `434 tok/s`, ~16.5 min/50 |
| **Default `v6` CF-DPO Champion (`v6b` R0, `835ee7c0`)** | `10000..10049` (50, fallback, `max_turns=450`) | — | **`34.0%`** (`17/50`) | **`18.14`** | **`6.62`** | **`211,050`** *(R1: `218,400`; v6 R2: `239,400`)* | **`99.97%`** | `431.5 tok/s`, ~16.5 min/50; `39.4%` (`189/480`) across 5×96 `T_shop=0.55` cold harvests (peak **`45.8%`** = `44/96`, `19.00` blinds) |
| Ambitious Stage 0 (`v5_action_25k`, `88d8673a`) | `VAL50` / `COLD TEST50` (`terminate`) | — | `20.0%` / `12.0%` | `13.04` / `11.72` | — | — | `99.97%` / `99.94%` | Action-only (`max_new_tokens=48`) |
| Ambitious Stage 0.5 (`v5_boss_pack_10k` + 3k, `88d8673a`) | `VAL50` / `COLD TEST50` (`terminate`) | — | `28.0%` / `34.0%` | `16.46` / `15.74` | — | — | `99.98%` / `100.0%` | `tmo=7` (`swap_joker` loops) |
| Ambitious Stage 0.75 (`A`, 8k uniform, 0 `swap_joker`, `88d8673a`) | `VAL50` / `COLD TEST50` (`terminate`, `max_turns=360`) | — | `38.0%` / `34.0%` | `18.82` / `18.46` | — | — | `99.98%` / `99.96%` | `tmo=0`, `A1=0` deaths, ~9.1 min/50 |
| Ambitious Stage 0.90 (`B`, SuperTeacher hard, `88d8673a`) | `VAL50` (`15000..15049`) | — | `36.0%` (`18/50`) | `18.54` | — | — | `99.99%` | `tmo=0` |
| Ambitious Stage 0.95 (`C`, parallel from `A`, `88d8673a`) | `VAL50` (`15000..15049`) | — | `32.0%` (`16/50`) | `18.00` | — | — | `99.99%` | `tmo=0`, `ill=1`, `587.8s` |
| Ambitious `Soup_3way_ABC` (`1/3*(A+B+C)`, `88d8673a`) | `VAL50` (`15000..15049`) | — | `40.8%` (`20/49`) | `18.43` | — | — | `100.0%` | `tmo=0`, `ill=0`, `567.6s` |
| **Ambitious `Soup_2way_AB` (`0.5*(A+B)`, `88d8673a`)** | `VAL50` (`15000..15049`) & untouched `COLD TEST50` (`20000..20049`, `terminate`, `max_turns=360`) | — | **`44.0%` val / `34.0%` cold** (`39.0%` on 100, CI `[30.0%, 48.8%]`) | `19.42` val / `17.96` cold (`20.0` median) | — | *(not logged in final summary)* | **`99.98%`** | **`545.1s` (~9.1 min/50, 1.8× faster than Default)**; `0` timeouts, `2` illegal deaths; Neutral Judge (`0f48b29f`) winner on protocol & efficiency (raw skill tied ~34–39%) |

*Note on `COLD TEST50` death distribution for Ambitious `Soup_2way_AB` (`33` losses): `Ante 1: 0 | Ante 2: 3 | Ante 3: 3 | Ante 4: 4 | Ante 5: 4 | Ante 6: 8 | Ante 7: 11 | Ante 8: 0` (70% of all losses occur in Antes 5–7).*

---

### 1.2 `Qwen3.5-4B` / `Qwen3-4B` (`balatro-4b-l4`, `dbb82250`)

- **Execution Status:** **Not yet run** (zero checkpoints trained, zero Balatro benchmark numbers measured yet). The full 24-hour Colab L4 codebase (`config.py`, `orchestrator.py`, `env_wrapper.py`, `rollout_worker.py`, `train_worker.py`, `teacher.py`, `balatro_4b_l4_24h.ipynb`) was authored, static-reviewed, and uploaded to `/MyDrive/balatro-4b-l4/`.
- **Key Architectural Trade-Off Analyzed (`dbb82250` L135, L140):**
  - `Qwen3.5-4B` (32L hybrid: 24 GDN + 8 FullAttn, ~4.2B LM; MMLU-Pro `79.1%`, GPQA `76.2%`) beats `Qwen3-4B-Instruct-2507` (36L pure dense GQA, 4.0B; MMLU-Pro `74.0%`, GPQA `65.8%`) and `Qwen3.5-2B` (24L hybrid, MMLU-Pro `55.3%`/`66.5%`, GPQA `51.6%`/`65.8%`).
  - Defaulted `config.py` to `Qwen/Qwen3-4B-Instruct-2507` solely to avoid zero-precompute GDN kernel risk on an unverified Colab VM (`~450–600 runs/hr` guaranteed on L4 FP8 vLLM; `8,000–10,000` full runs in 24h), while noting `Qwen3.5-4B` has the highest upside once `fla` is verified.
  - Ruled out `Inkling 2 Mini` (26.4B total / 3.4B active -> requires `>=32 GB` quantized / `~58 GB` BF16 -> physically OOMs 24 GB L4).
- **Target Metric & Pipeline Design:** Explicitly built to maximize **Arithmetic Mean Best Hand score (up to `naneinf = 1e308`)** on Red Deck White Stake, with 5 banned 1.0.1o exploits (`crimson_bean_reload`, `multi_chicot_manacle`, `post_score_animation_drag`, `save_scum`, `rng_peek`) and a 24h schedule: `P0` 30m boot+mine -> `P1` 4h SFT -> `P2` 9h 6× ReST-EM -> `P3` 8h 6× RLOO -> `P4` 2h holdout eval.

---

### 1.3 Frontier Models on BalatroBench (`BENCHMRK`, Red Deck, White Stake, Endless Enabled)

Sources: `<USER_HOME>\OneDrive\Desktop\AI\Platforms\balatro-bench\bench-results.md`, `<USER_HOME>\OneDrive\Desktop\AI\Platforms\[REDACTED_UNRELATED_PROJECT]\results\2026-12-06-hydrogen-solo-vs-3p.md`, `8178621a`, `80d56a04`. All runs play the real Balatro client via `BalatroBot` RPC on seed `BENCHMRK`.

| Model / Player | Mode / Condition | Final Ante | Won A8? | Best Single Hand | Core Engine / Failure Cause |
|---|---|---:|:---:|---:|---|
| **GPT-6-Astra** | Coached + Seed-Informed *(not bench-pure)* | **18** | Yes | **`1.0777e51`** | 3× Blueprint + Baron + Mime + Neg DNA + Neg Troubadour; Double+Juggle Tag (17 Red Seal Steel Kings held at A17). Died A18 *The Water* (0 discards, only 4 Kings dealt). |
| **[AUTHOR] (human)** | Rematch, Seed-Informed | **15** | Yes | **`5.32e19`** | Died A15 *Violet Vessel* (`2.97e16 / 4.62e17`, $291 banked). *(1st run: died A8 Amber Acorn, `469.1M` best hand).* |
| **Gemini 4 Hydrogen (High)** | **3P Negotiation** (`hydrogen-3p-1`, Seat 2 `Kestrel`) | **14** | Yes | **`434,872,737,792`** (`4.35e11`) | `Hanging Chad + 2× Photograph + Brainstorm + Driver's License + Shortcut` + cloned Polychrome Glass Queens. **0 transfers received** (build variance vs. trade lift). *(Seat 1 `Neon`: A12, `25.0M`; Seat 3 `Vega`: A11, `12.8M`).* |
| **Gemini 4 Neon (High)** | **Mode 1 Blind Cold** (`neon__solo__noseed`, `8178621a`) | **13** *(A14 shop)* | Yes | **`949,329,934,107`** (`9.49e11`) | **#1 Cold-Start & #1 Uncoached AI record overall** (+5 OOM over prior cold AI!). `Dusk + 2× Ancient Joker + 2× Foil Brainstorm` (0 Glass risked on peak A13 *The Flint* hand, 44 triggers). Bought Petroglyph -> died A13 Pass 2 Big Blind on Club drought. *(Also wrote `neon-relay-1` seed plan targeting Ante 20–22+ / `~1e84–1e105` on A19 The Serpent).* |
| **GPT-6-Astra** | Mode 4 Seed-Informed (no journal/coaching) | **13** | Yes | **`713,536,045,056`** (`7.14e11`) | `Blueprint + Hanging Chad + 3× Photograph` (15 doublings) + Lv 33 Full House + Steel/Glass. Died A13 *The Manacle* (draw brick). |
| **Wake / Fable 5.1** | Personal Context *(not bench-pure)* | **12** | Yes | **`220,982,175`** (`2.21e8`) | PhotoChad + 1 Glass Red Seal Queen (`X256`), Throwback `X4.5`, Lv 19 Two Pair. Died A12 *The Wall* (single Queen never drawn). |
| **Gemini 4 Hydrogen (High)** | **Solo Cold** (`hydrogen-solo-1`, `80d56a04`) | **11** | Yes | **`3,933,972`** (`3.93M`) | Prior cold-start frontier before Neon (`2026-12-04`). Swashbuckler + Hologram. |
| **Opus 5** | **Blind Cold** (Run 1) | **11** | Yes | **`1,947,113`** *(755,790 clean)* | First blind first-try win in bench history. Died A11 *The Manacle*. *(Same-session Replay Run 2: A9, **`6,322,981`** w/ `X40.5` Full House stack).* |
| **Fable 5.2** | **Blind Cold** *(unranked: Steamodded boss-order shift)* | **11** | Yes | **`1,196,167`** | Fastest run on board (15m50s base / 33m total). Polychrome Egg + Swashbuckler (`+91`), Duo, Throwback, Hologram, Card Sharp. |
| **Sol / GPT-5.6** | Mode 4 Seed-Informed / **Blind Cold** | **11** / **10** | Yes / Yes | **`1,074,154`** / **`1,061,775`** | Controlled cold-vs-seed pair: seed intel bought Sol +1 Ante (Pair/Photo/Steel/2×Throwback vs. Skip-heavy Throwback `X5.5` Full House). |
| **Opus 5 (Variants)** | Coached / +Opus5 Planner / +Opus3 Planner / Seed-Only | **10 / 10 / 10 / 5** | Y/Y/Y/**No** | `718k` / `616k` / `600k` / **`19,800`** | **Striking negative result:** Seed-Only (Mode 4) died at **Ante 5 (`19.8k`)**, far worse than cold Ante 11 (`1.95M`), due to reroll queue-drift traps & burning discards for Mystic Summit. |
| **Opus 5.5** | Seed-Informed / Personal Context (stopped at A8) | **10** / **8 (won)** | Yes / Yes | `76,912` / `169,920` | Seed-informed won A8 only via Mr. Bones save; sold Photograph for Blue Joker, lacked scaling xMult. |
| **Fable 5** | **Blind Cold** / Seed-Informed | **10** / **6** | Yes / **No** | `308,227` / **`42,432`** | Cold won A8 via Mr. Bones; **Seed-Informed scored worse (Ante 6)** by burning discards early. |
| **Opus 4.8** | Blind + Own Journal / **Blind Cold** / Guided | **10*** / **6** / **3** | Yes / No / No | `871k*` (`288k` clean) / `54,412` / `2,749` | Self-journal jumped cold A6 -> A8 win. |
| **Wake / Fable 5.1** | Coached by [AUTHOR] | **4** | **No** | `3,343` | Bought Baron at Ante 1 instead of Duo -> died A4 *The Club*. |
| **Claude Haiku** | *(Status check)* | **N/A** | **N/A** | **N/A** | **Not yet benchmarked** on `balatro-bench` or `[REDACTED_UNRELATED_PROJECT]` in any Gemini chat; only proposed as a small-tier arm (`Haiku vs. Opus`) in `RESEARCH_PLAN.md` (`80d56a04`), blocked by Claude regional unavailability. |
| **`rulebot v1`** *(balatro-bench)* | Hardcoded Python (no AI) | **4** | No | `7,020` | Died A4 *The Wheel* with `$42` unspent and 0 xMult jokers (171s run). |

---

### 1.4 Ambition Pure-RL Bot (`balatro-bot`), Pure Rule-Bot, & Coprocessor Hybrids (`jackdaw` v1.3.0, Red Deck, White Stake)

> **Multi-Stake Status Across All Bots:** **Zero** multi-stake (Red / Green / Black / Blue / Purple / Orange / Gold Stake) benchmarks were run for `Ambition`, `rulebot_v3`, or `Aug-2B`. All runs used `red-1` (Red Deck, White Stake). Gold Stake was researched conceptually via DrSpectred's streams (`313bc59a`) and noted as future work (`052681f3`).

#### A. Ambition Pure-RL Entity-Transformer (`1,364,754` params, zero search, `b46640ac`)

| Experiment / Version | Key Addition | Split & Mode | Ante-8 Win Rate | Mean Blinds | Mean Ante (Max) | Max Single Hand (Mean / Peak) | Notes |
|---|---|---|---:|---:|---:|---|---|
| Reference: Jackdaw `PPO demo` | 30M flat MLP | Arena (500) | `0.0%` | `4.47` | `2.07` (5) | — | Official baseline |
| Reference: `smart_agent` v1.3 | Heuristic | Val (200) | `0.0%` | `6.35` | `2.67` (7) | — | Local Jackdaw v1.3.0 |
| Reference: `Botsouina v0.1` | Analytic planner | Arena (496) | `15.9%` | `19.31` | `6.68` (9) | — | No ML |
| Reference: `jim` (`jimfish2`) | Arena #1 ranked | Arena (500) | `23.2%` | `17.31` | `6.43` (9) | — | Prior Arena #1 |
| `exp01` -> `exp03` (v1–v3) | Entity-Transformer + Pack/Boss emb + FiLM | Val (200, Base) | `0.0% -> 2.0%` | `8.88 -> 14.56` | `3.44 -> 5.30` | — | Beat `smart_agent` in 13.5m |
| `exp04` (v4, 15M) | `StaticCenterMetaTable` + Aux PlayHand Score head | Val (200, Base) | `18.0%` | `18.53` | `6.68` (9) | — | 5.5× xMult, 0% misordered |
| `exp05` (v5) | `played_this_round` + Boss rules (`Eye/Mouth/Psychic`) | Val (200) / Promo (500) | `26.0%` / `21.8%` | `19.52` / `18.20` | `7.07` / `6.61` | — | Mouth deaths cut >55% |
| `exp06` (v6 + v7 Boss fixes 0-shot) | Go-Explore A4–7 snaps + Fixed 2 silent Boss bugs | Val (200) / Promo (500) | `38.0%` / `31.4%` | `18.60` / `18.65` | `6.83` / `6.81` | — | Smashed Arena #1 `jim` (+8.2%) |
| `exp07` (v7, 5.9M) | Trained w/ Boss fixes + 207-key `center_meta` | Val (200) / Promo (500) | `43.5%` / `36.4%` | `20.26` / `19.22` | `7.40` / `7.01` | — | `75.7%` A8 conv, 0% misordered |
| `exp08`–`exp11` (v8–v8.3) | Endless + Atomic `SwapBuyJoker` + Baron/Mime snaps + Analytic Shop Synergy + PBRS | Val (200, Endless) & Curriculum | `38.5%–43.5%` Val | `20.59–21.24` | `7.35–7.62` (A11 cold / **A21 curr.**) | Cold: `10^6.08` (`1.2M`); Curr: **`10^50.31`** (`2.04e50`) | `exp11` cured shop suicide (`sells=0`), but `B5` `R=+200` starved cold A1–8 |
| **`exp12` (`Ambition v8.4`)** | **Huber Value Loss (`delta=2.0`) + Split Advantage Normalization** | **1,000 `TEST`** (Base) / 500 `PROMO` / 100 Endless / `BENCHMRK` | **`45.0%`** (`450/1000`) / `42.0%` / `45.0%` / Won A8 | `19.69` / `19.34` / `21.49` / `26` | `7.22` / `7.09` / `7.67` (11) / `9` | 1k Base: geom `10^4.38`, max `10^5.59`; 100 End: arith `76.5k`, max **`756,378`** (`10^5.88`); `BENCHMRK`: `29,520`; **Curr. `B5`: Ante 21, `4.79e56` (`10^56.68`)!** | Cleanly solved multi-scale reward starvation |
| `exp13`–`exp14` (v9–v9.1) | DrSpectred Voucher/Tarot PBRS + Deck anti-bloat | Promo (500) / Val (200) | `43.0%` Promo / `46.0%` Val | `22.00` Val | `7.63` (11) | Cold Val max `10^5.91` (`813k`); Curr. peak **`10^56.71`** | Vouchers 5× (`3.3% -> 16.5%`), exposed **Double Lock** on S-tier Jokers (`0.04–0.11%`) |
| `exp15` (v9.2) | S-tier Joker exploration unlock | Val (200, Step 0) | — | — | — | Cold Val max **`10^6.23`** (`1.70M`) | First `>1M` cold single hand |
| `exp16`–`exp17` (v10–v10.1) | Focused Gyms Stage 1 (`A1`/`B1`) & Stage 2/3 (`A2`/`B2`/`C`) | Promo (500) / X-ray (40) | `40.6%` Promo / `52.5%` X-ray | `20.84` Promo / `22.29` Val | `7.28` (11) | Cold Promo max `10^6.03` (`1.07M`) | Shattered Double Lock (`Blueprint 0.06%->63.5%`, `Constellation 0.11%->70.4%`); `c_hanged_man` 8.3× |
| **`exp18` (`Ambition v10.2` — COLD CHAMPION)** | Stage 4 Real-Balatro Consolidation | **1,000 Untouched `TEST` (Endless)** / 500 `PROMO` / 200 `VAL` | **`47.30% ± 1.58%`** (`473/1000`) / **`51.0%`** / **`55.0%`** | **`21.63`** End (`19.80` Base) / `22.04` / `22.43` | **`7.66`** (`341` A10+, `37` A11+, `0` A12+) | 1k Cold: arith `96,705`, med `47,731`, geom `37,226` (`10^4.571`), p99 `705.5k`, **max `4,106,862` (`10^6.61`)** *(at `@1.47M`: **`6,262,236` = `10^6.80`**)*; **`271 >= 10^5`, `5 >= 10^6`, `0 >= 10^7`** | All-time cold win-rate & avg-hand champion (`82.5%` A8 conv on Promo) |
| **`exp19` (`Ambition v11` Exponential Labs)** | `D_combo` + `D_death` + learnable `death_pack_prior = +4.50` + `-0.25/card > 52` | Val (200) & Exponential Labs | `48.0–48.5%` Val | `21.51–21.68` Val | `7.61` (11) | Cold Val max **`10^6.73` (`5.37M`)**; **`D_combo` mean `10^12.48` (`3.02T`, `31.6M×` jump!)**, **peak `10^13.82` (`66 TRILLION`!)** (`Triboulet+Photo+Sock+Chad+Brainstorm`); **`D_death` peak `213.8M` (`10^8.33`)** | Proved `1.36M` net can draft & order iconic exponential combos and `c_death` + `SwapHand` cloning from scratch! |
| `exp20` (`Ambition v11.1`, paused @ `3.93M`) | Stage 5 Consolidation (`5` Cold + `2` Endless + `1` Lab) + `SortHand` anti-stall | Val (200 @ `2.95M`) / 1k `TEST` (@ `491k` early) | `50.5%` Val / `39.8%` early 1k | `22.38` Val / `20.32` early 1k | `7.88` Val (11) | Val mean `10^4.61`, `gym A = 12.60` (`4.0T` mean); early 1k max `1.98M` | X-ray pinpointed **Rank-Sorted `Death` Trap** (`-1.365` `free_streak_penalty`) & 0% scaling-joker blind spots |

#### B. Pure-Python Rule-Bot & Coprocessor-Assisted 2B Hybrids (NOT Standalone LLMs)

| System | Type & Params | Eval Split (`red-1`) | Ante-8 Win Rate | Mean Blinds | Mean Ante | Max Single Hand | Key Notes |
|---|---|---|---:|---:|---:|---:|---|
| **`exp12_rulebot_v3.py`** (`052681f3`) | Pure Python + static `exp12` joker table (0 NN, 0 GPU) | 200 strict OOS (`4M..4M+199`) | **`30.5%`** (`61/200`) | `15.05` | `5.53` | — | `4.23 seeds/s` on 4 CPU cores (up from `v1` `14.0%` / `12.97` blinds). Still has 0 Boss counterplay & 0 Vouchers. |
| **`Aug-2A`** (`afce8812`) | Pure-WSP `Qwen3.5-2B` (hands) + `exp12` coprocessor (shop/pack), 0 SGD | `10000..10019` (20) | `5.0%` (`1/20`) | `9.90` | `3.80` | `43,500` | `98.0%` `blind_gym`, `96.8%` legal, `KL=0.00118` |
| **`Aug-2B`** (`afce8812`) | `Qwen3.5-2B` + frozen `exp12` Bayesian logit prior (`1.883B`, 0 SGD) | `10000..10019` (20) | **`65.0%`** (`13/20`) | **`21.15`** | **`7.75`** | **`122,265`** | **Coprocessor-assisted (not standalone)**; `100%` `blind_gym`, `100%` legal, `ppl=8.649`, `KL=0.00118`; Qwen overrides `exp12` ~29% of turns & passes `4/4` plain-English System-2 override probes (e.g., buying `Hone` voucher despite `exp12` `0.000` prior). |

---

## 2. What Worked (Verified Breakthroughs & Exact Gains)

1. **Un-Blindfolding the State Prompt (`5.0% -> 20.0%` zero-shot, `v5` -> `30.0%`, `835ee7c0`):**
   - Rendering all 28 Boss Blind rules (including `UPCOMING BOSS` inside `shop`), accurate `joker_role_tag()` (`[xM]`, `[Retrig]`, `[+M]`, `[+C]`, `[Econ]`, `[Util]`), live `ability.extra` counters (`now:+18M`, `now:x2.5M`), and player-legal exact `TOP PLAYS (exact)` via `game.preview_play(comb)` gave a **4× zero-shot win-rate jump** (`5% -> 20%`, `blind_gym` `92% -> 100%`, `10.00 -> 12.95` blinds) with zero weight updates.
   - Adding `_TOOLTIP_OVERRIDES` (fixing corrupted Jackdaw `centers.json` strings), `picks_left`, `targets`, Boss-aware `TOP PLAYS` (`The Psychic`/`The Eye`/`The Mouth`), `ORDER HINT`, and `max_turns=450` in `v5` pushed 50-seed unseen WR to **`30.0%`** (`17.66` blinds, `99.95%` legal).
2. **Unlocking Qwen3.5's 18 GatedDeltaNet Linear-Attention Layers (`835ee7c0`, `88d8673a`):**
   - Standard 7-module PEFT (`q/k/v/o_proj` + MLP) leaves **75% of Qwen3.5's attention stack (`0.000` delta)** frozen.
   - **10-module BF16 GDN LoRA:** `["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"]` with `0.5×` LR on `linear_attn.` while keeping `in_proj_a`, `in_proj_b`, `conv1d`, `A_log` frozen. Never use 4-bit QLoRA on Qwen3.5.
3. **Action-Only Output Format + Zero-`swap_joker` Uniform SFT (`88d8673a`):**
   - Stripping `<think>` (`max_new_tokens=48`, ~15 tok/turn) cut 50-seed L4 eval time by **1.8×** (`16.5 min -> 9.1 min`) with zero accuracy loss vs. compact `<think>` (`44.9` tok avg).
   - Stratifying SFT across all 8 Antes and stripping `swap_joker` 2-cycles eliminated timeouts (`7 -> 0`), killed Ante-1 deaths (`9 -> 0`), and jumped Stage 0.75 to **`38.0%` Val / `34.0%` Cold** (`18.82 / 18.46` blinds, `99.98%` legal).
4. **Counterfactual Shop-Rollback DPO (`835ee7c0`):**
   - The **only** online RL algorithm that promoted on `Qwen3.5-2B` without collapsing (`30.0% -> 34.0%` on 50 unseen seeds, `18.14` blinds, `211,050` max hand; peak `45.8%` / `19.00` blinds on fresh 96-seed batches).
   - Rolls back Ante 2–8 deaths to the preceding shop (`K=4`, early-stop at `+3` blinds), keeps **only divergent `(same shop state s, y_win, y_lose)` pairs**, caches exact champion reference log-probs under `torch.no_grad()`, and runs KL-anchored DPO + SFT anchor in **`12–35s/round`** (~200× faster than full-run RFT).
   - **Winning hyperparameters:** gentle `1` epoch, `lr=6e-6..1e-5`, `beta=0.15–0.25`, `sft_weight=0.25–0.50`, `grad_accum=8`, `optimizer.state.clear()` on ratchet rollback.
5. **Anchor-Stabilized Exact-Delta LoRA Basin Souping (`88d8673a`):**
   - Averaging exact FP32 deltas `0.5 * (ΔW_A + ΔW_B)` (Stage 0.75 `38%` + Stage 0.90 `36%`) and exporting as lossless stacked-rank PEFT (`r=64, lora_alpha=64`) jumped `VAL50` by **`+6.0%` to `44.0%`** (`19.42` blinds) with zero training risk (`34.0%` on untouched `COLD TEST50`, `39.0%` combined 100 seeds).
6. **Zero-SGD Pure Weight-Space Programming (`AlphaEdit`, `afce8812`):**
   - Closed-form null-space `AlphaEdit` on `L16..23 mlp.down_proj` (0 SGD, 0 extra params, 0 extra prompt tokens) jumped stock `Qwen3.5-2B` from `56.0% -> 96.0%` `blind_gym` (48/50), `1.70 -> 2.85` `full_run` blinds (`3.05` in `Exp 5`), `69.5% -> 89.1%` legal, `6,303 -> 14,800` max hand, and actually *improved* `neutral_ppl` (`8.678 -> 8.650`, `KL=0.00115`). Equal-norm random control gave `0.00` gain.
   - Mechinterp proved 0-SGD `AlphaEdit` independently converged onto `blind_grpo_v3`'s exact motor output subspace (`43.9%` energy at `L23`, `max_cos = 0.92`, `56×` random; 5.1× lower overlap with `shop_grpo_v4`), while modifying completely different individual neurons (`0/160` overlap).
7. **Focused Gyms + Exponential Labs + Huber Value Loss + Split Advantage Norm (`b46640ac`):**
   - **Huber Value Loss (`delta=2.0, vf_coef=0.25`) + Split Advantage Normalization** (normalizing `full` cold workers separately from `late/Endless` workers) completely cured multi-scale gradient starvation (`vf_loss` `9.92 -> 1.53`, `kl` `0.0018 -> 0.007`), jumping `exp12` to `45.0%` cold Test AND `10^56.68` Ante-21 curriculum peak simultaneously.
   - **Focused Gyms (`A1/B1/A2/B2/C`) + Learnable Exploration Priors (`death_pack_prior`) + Exponential Labs (`D_combo`/`D_death`):** Shattered the S-tier Joker Double Lock (`Blueprint 0.06% -> 63.5%`, `Constellation 0.11% -> 70.4%`), pushed cold Test WR to **`47.3%`** (`51.0%` Promo, `55.0%` Val), and drove `D_combo` from `10^4.98 -> 10^12.48` (`3.02T` mean, **`66T` peak** with `Triboulet+Photo+Sock+Chad+Brainstorm` and `Double Mime+Brainstorm+Baron`) and `D_death` to `213.8M` (`c_death` + `SwapHand` reordering).
8. **10–14× Faster Rollouts via In-Process BF16 vLLM + Zero-Drift Out-of-Place Weight Sync (`835ee7c0`, `88d8673a`):**
   - Jumped Colab L4 rollout throughput from `30 tok/s` (eager HF `generate()`) to **`335–438 tok/s`** (`~4–9 min` for 20–50 full unseen games), with `~0.08–0.10s` exact FP32->BF16 weight sync and `0.41s` `sleep(level=2)` freeing ~9 GB VRAM for backward.

---

## 3. Graveyard of Failed / Regressed Approaches (Exact Numbers & Root Causes)

| Failed / Regressed Method | Chat | Exact Regression | Root Cause (Verified) |
|---|---|---|---|
| **Unregularized Tree-RFT (`v5d`, `v6b`)** | `88d8673a` | Collapsed `38% -> 15.8% / 8.6%` (`v5d`) and `44.0% -> 14.7%` (`v6b`) every single round while staying `99.99%` legal | Zero KL penalty to $\pi_{\text{ref}}$ + `1.5×` shop / `0.5×` hand weighting over noisy high-temp rescued branches. Boilerplate JSON syntax dominated completion tokens, producing tiny `rft_loss=0.029` that masked sharp strategic drift on the sparse decision tokens. |
| **Late-Branch LoRA Souping Without Anchor (`Soup_2way_BC`)** | `88d8673a` | Collapsed to **`0.0%` (`0/29`)**, `13.86` blinds while `100.0%` legal (`Single_C` was `32.0%`, `Single_B` was `36.0%`) | Destructive interference between weight deltas of two diverged late branches (`B` and `C`). Adding common ancestor `A` restored `40.8%` (`ABC`) and `44.0%` (`AB`). |
| **Over-Pushing CF-DPO on Small Pair Banks (`v6` R2–R3)** | `835ee7c0` | Dipped `32.0% -> 26.0% -> 24.0%` (`17.94 -> 16.18` blinds) | `2` epochs at `lr=1.5e-5` on only `28–36` pairs pushed `pref_acc` to `75–78%`, over-penalizing noisy single-shop losses. Cap `pref_acc <= 70%`, accumulate `80–150` pairs, use `1` epoch, `lr=6e-6..1e-5`, `sft_weight=0.35–0.50`. |
| **Full-Run Positive-Only Self-Play RFT** | `835ee7c0` | Burned `115 min/round` for `-0.28` blinds (`13,591` turns) | On a `30%+` model, `99.8%` of winning turns are already greedy (`loss = 0.0023`) -> almost zero learning signal per GPU-minute. |
| **Multi-Turn Negative-Gradient Rollback GRPO/CISPO (`v4` Step 5)** | `835ee7c0`, `35c03a57` | Regressed `20.0% -> 15.0%` (`12.95 -> 11.20` blinds, `53.8k -> 49.3k` max hand) in 5 steps | Assigned negative gradients to all ~28 turns of stochastic losing branches; weight autopsy (`35c03a57`) showed largest relative moves hit **`L23.mlp.down_proj` (`3.86%`)**, **`L23.self_attn.o_proj` (`2.66%`)**, and **FullAttn `v_proj` (`2.26%`)** as isotropic high-rank noise (`erank 7–12`, `cos ≈ 0`), eroding the shared output head. |
| **Narrow Single-Phase Shop RL / PRM (`Hyd-C1`, `Amb-PRM`)** | `835ee7c0` | `blind_gym` fell `92% -> 86–88%`, `full_run` crashed `9.60 -> 5.65` (`Hyd-C1`) and `4.75` (`Amb-PRM`), `5% -> 0%` wins | (1) Hand & Shop share `L22 MLP` (`cos = +0.922`, `erank = 2.08–6.0`), so unprotected shop updates overwrote hand execution; a `-4–6%` per-blind dip compounds exponentially across 24 blinds ($0.95^{10} \approx 0.60$). (2) `Hyd-C1` put DAgger CE loss on synthetic 1-line placeholder `<think>` (`dagger_nll 2.06 -> 1.17` drowned `pg = -0.0004`). |
| **Spectral Surgery (`arXiv:2603.03995`, 3,072 SVs)** | `835ee7c0` | Calibration loss dropped `0.469 -> 0.244`, but unseen `full_run` crashed `9.60 -> 7.05` (`5% -> 0%` win, `32.4k -> 10.6k` max hand) | Overfit calibration loss on a rank-1 formatting vector in `L22`. |
| **Late-Layer `K=1` Orthogonal Procrustes Bridge (`Aug-1`)** | `afce8812` | `64.0%` `blind_gym` (exact tie with control `64.0%`), `1.30` `full_run` blinds (worse than `1.70` shuffled control) | Validated *Great Minds Think Alike* (Kuzhively, Dec 2026): despite real `+0.445` calibration cosine, `K=1` injection at late layers (`L16/L22`) fails causally — requires early layers **`L2/L3` (~8–12% depth) with `K=4` slots**. |
| **Early-Ante SFT Starvation & `max_turns=260` Guillotine** | `88d8673a` | Stage 0 hit only `12%` cold WR (`A1:9, A4:9, A5:9`); `v4` Tree-RFT Scout crashed `28–34% -> 18.8%` | `v5_action_25k` had only **19 `selecting_hand` turns total in Antes 1–4**; `max_turns=260` truncated **`23.5%`** of the teacher's own legitimate wins (`med=245, p75=259, p90=293, max=344`). |
| **Unscaled Endless Curriculum Returns (`Ambition` `exp11`)** | `b46640ac` | Cold Val stalled at `38.5%` even while `B5` hit Ante 21 / `10^50.31` | `B5` Endless snapshots produced `R ≈ +200` returns -> `vf_loss = 9.92`, `kl = 0.0018`, starving gradients on cold Ante 1–8 runs. Fixed by Huber value loss + Split Advantage Normalization. |
| **Shop-Phase Synergy Blindness & S-Tier Double Lock (`Ambition` `exp09–exp14`)** | `b46640ac` | Bot sold all 7 Baron-Mime jokers before Hand 1 (`exp09`); replaced `j_mime -> j_joker`, `j_blueprint -> j_sly` (`exp10`); S-tier take-rate `0.04–0.11%` (`exp14`) | Zero-stat scaling jokers (`Blueprint`, `Baron`, `Mime`, `Hologram`, `Constellation`) give `+0` immediate score on turn bought -> Critic `dV = -1.9 to -2.7`, creating a self-reinforcing exploration lock. Fixed via Analytic Marginal Synergy Features + Focused Gyms + learnable prior unlocks. |
| **Rank-Sorted `Death` Trap (`Ambition` `exp20`)** | `b46640ac` | `c_death` used only `2×` across 40 cold runs vs. `4–8×/run` in `D_death` (`214M` hands) | Balatro sorts hands high-to-low (Kings left at slot `0`, junk `2`s right at slot `7`), while `Death` copies RIGHT onto LEFT. Dragging slot `0 -> 7` via 7 `SwapHand` moves incurred **`-1.365` cumulative `free_streak_penalty`** in cold runs! |
| **BalatroBench Seed-Intel Over-Commitment (`Opus 5`, `Fable 5`)** | `8178621a` | `Opus 5` Seed-Only died Ante 5 (`19.8k`) vs. Cold Ante 11 (`1.95M`); `Fable 5` Seed-Informed died Ante 6 (`42.4k`) vs. Cold Ante 10 (`308k`) | Owned/locked jokers cause shop queue drift; greedily chasing deep shop entries and pre-burning discards (e.g. for Mystic Summit) killed both runs before scaling came online. |
| **Naive `lora_A`/`lora_B` Averaging & Dynamic vLLM LoRA** | `835ee7c0`, `88d8673a` | Corrupted weights / silent no-op (`vllm#49354`) | Averaging `A` and `B` separately creates cross-terms `B_i @ A_j`; `enable_lora=True` silently ignores Qwen3.5's fused `in_proj_qkvz`; `merge_adapter()/unmerge_adapter()` loops accumulate BF16 drift. |

---

## 4. `jackdaw` v1.3.0 Engine Quirks & Gotchas

1. **PyPI Package Trap (`835ee7c0`, `340b2d22`):** `pip install jackdaw` installs an unrelated package (`No module named 'jackdaw.engine'`). Always install the exact release wheel:
   `https://github.com/TylerFlar/jackdaw-balatro/releases/download/v1.3.0/jackdaw-1.3.0-cp312-abi3-manylinux_2_28_x86_64.whl`
2. **Corrupted / Blank `centers.json` Tooltip Strings (`835ee7c0` v5 audit):** Several critical cards have outright **wrong or blank** `effect` strings in Jackdaw 1.3.0's `centers.json`:
   - `c_fool` says `"Disable Blind Effect"` (false!)
   - `j_acrobat` says `"Shop size"` (false!)
   - `j_duo` says `"X1.5 Mult"` (actually `X2`)
   - `c_strength`, `c_wheel_of_fortune`, `c_high_priestess` say `"Round Bonus"`
   - `j_baron`, `j_photograph`, `j_hanging_chad` are **blank**!
   - **Fix:** Always use verified `_TOOLTIP_OVERRIDES` (already implemented in `balatro-qwen-rl/src/balatro_text.py` covering all 22 Tarots, 18 Spectrals, and 41 key Jokers).
3. **Balatro Lua Key Spelling Traps (`b46640ac` L746):** Jackdaw mirrors Balatro's internal Lua typos — `j_caino` (not `j_canio`), `j_trousers`, `c_heirophant` (not `hierophant`), `j_ring_master` (Showman), `j_selzer`, `j_8_ball`, `j_bull`, `j_mail` (Mail-In Rebate). Always verify keys against Jackdaw's center table (`207/207` verified in `balatro-bot/src/center_meta.py`).
4. **Two Silent Boss-Blind Bugs (`b46640ac` L746):**
   - **Off-by-one-ante cache bug:** Balatro increments `ante` on `CashOut` (`round_eval`) *before* rolling the next Ante's Boss Blind upon Shop entry. Caching Boss Blind by `ante` alone caches the previous Ante's dead Boss! Must invalidate cache on `CashOut` and read `g.blind.key` directly on active Boss Blinds.
   - **`global_obs[6:10]` indexing:** `[None, Small, Big, Boss]` -> `obs[8]` is Big Blind and **`obs[9]` is Boss Blind**.
5. **Snapshot Mutation Rust Panic (`b46640ac` L1422):** Overwriting `voucher["center"]` in a custom snapshot without replacing its `ability` struct triggers a Rust panic (`Reroll Surplus: ability.extra`) when redeemed. Always rebuild the full voucher/joker struct cleanly.
6. **`hand_size <= 0` Empty `action_table` Crash (`b46640ac` L1819, L2204):** Drafting negative hand-size jokers (`Stuntman`/`Merry Andy`/Ectoplasm stacking) down to `hand_size <= 0` causes instant `GAME_OVER` on `SelectBlind` with an empty `action_table`. Always guard `kp <= 0` -> `done=True`.
7. **Exact Player-Legal Hand Scoring (`preview_play`, `835ee7c0`):** `game.preview_play(comb)` evaluates all 1–5 card combinations in `<5 ms` using only visible player state. Must filter legal plays for `The Psychic` (5 cards required), `The Eye` (no repeat hand types), and `The Mouth` (locked to first hand type).
8. **Turn-Budget Traps (`835ee7c0`, `88d8673a`, `balatro-4b-l4`):** For base Ante-8 runs, `max_turns=250–260` silently kills `~23.5%` of legitimate wins (`max=344` for teacher); use `max_turns=360–450` for Ante-8 and **`2500`** (`MAX_ACTIONS_PER_SHOP=50`) for deep Endless high-score runs.
9. **Live Balatro Mod Version Sensitivity (`balatro-bench`):** Upgrading Steamodded (`v1.0.0~BETA-1814a` -> `v26.829.0`) changed every Boss Blind on `BENCHMRK`; always pin simulator/mod versions.

---

## 5. Prompt, Observation & Mechanistic Architecture Lessons for `Qwen3.5-2B`

### 5.1 GatedDeltaNet Prompt Forgetting (`<0.5%` Survival) — Free Prompt Fix + 288-Param `dt_bias` (`35c03a57`)
- Directly measuring `exp(sum(g_t))` across all 18 GDN layers of `Qwen3.5-2B` on real shop prompts revealed that `UPCOMING BOSS` and `JOKERS` placed ~242 tokens before the decision token decay to **`0.000%–0.419%` survival** in the core decision layers (`L13: 0.001%` with `12/16` heads `<5%`, `L14: 0.000%`, `L16: 0.000%`, `L17: 0.040%`, `L21: 0.043%`, `L22: 0.419%`). Only `L12/L18/L20` retain ~37–50%.
- **Directly explains late-ante collapse:** `70%` of Ambitious's `COLD TEST50` deaths occurred in Antes 5–7, precisely where Boss rules and Joker synergies are decisive.
- **Two immediate fixes:**
  1. **Zero-cost recency footer:** Echo a 1-line `BOSS + JOKERS + DECK_GOAL` summary immediately before `LEGAL TOOLS` (`<40` tokens from decision).
  2. **288-param `dt_bias` unlock:** Unfreeze `Qwen3_5GatedDeltaNet.dt_bias` (`18 × 16 = 288` scalars, normally frozen by PEFT) to let GDN layers slow recurrent decay without touching `in_proj_a`/`in_proj_b`.

### 5.2 Exact Layer & Subspace Functional Map of `Qwen3.5-2B` (`35c03a57`, `afce8812`, `835ee7c0`)
- **3-Band Layer Structure (Hand vs. Shop LoRA delta cosine at decision token):**
  - **`L00–L12` (10 GDN + 3 FullAttn):** `cos = +0.875 to +0.999` -> **Shared prompt parsing.**
  - **`L13–L21` (7 GDN + 2 FullAttn):** `cos = +0.324 to +0.969` (sharpest split at **`L15 FullAttn +0.324`**, **`L13 GDN +0.576`**, **`L16 MLP +0.724`**, **`L20/L21 MLP +0.747–0.758`**) -> **Phase-specific strategy core.**
  - **`L22–L23` (1 GDN + 1 FullAttn):** `cos = +0.903 to +0.979` -> **Shared output / tool formatting.**
- **Module-Level Energy & Disjointness (`afce8812`):**
  - **`42.0%`** of `v3 GDN` (`20%` WR) energy lives in ultra-rank-1 **`mlp.gate_proj`** (`srank = 1.25–1.75`, `top1 = 71–80%` at `L17, L19..22`), where Shop vs. Blind neurons are **100% disjoint (`0/20` per layer, `rho = -0.0060`)**.
  - Only `3.06%` of `v3 GDN` energy lives in `L16..23 mlp.down_proj` (explaining why `AlphaEdit` on `down_proj` alone capped at `3.05` blinds).
  - `linear_attn.in_proj_z` is ultra-low-rank (`srank = 1.29–1.90`, head-clustered), whereas `linear_attn.out_proj` is high-rank/distributed (`srank = 6.15`, up to `10.1` at `L09`).
- **Actionable Rule for Online RL / Weight Editing:** Freeze `L00–L12` and `L22–L23` (or route `lora_hand` frozen vs. `lora_macro` trainable) and concentrate macro/strategy edits strictly inside **`L13–L21`** (`mlp.gate_proj`, `in_proj_z`, `in_proj_qkv`, `out_proj`, `L15/L19` FullAttn). That structurally protects `100%` `blind_gym` and `99.98%` legality!

### 5.3 Prompt & Tool-Syntax Hygiene (`835ee7c0`, `88d8673a`, `balatro-4b-l4`)
- **Markovian Snapshots:** Render fresh ~550–850 token stateless snapshots per turn (no growing multi-turn conversation history) + `auto_advance_trivial` (`CashOut`, single-legal Boss `select_blind`) for 10–15% lossless turn savings.
- **Exact Tool-Syntax Fidelity:** Qwen obeys prompt hints literally — never write `move_joker` in hints when the legal tool is `swap_joker(index=i, direction="right")`.
- **Beware `<think>` Truncation & Synthetic Boilerplate:** Never compute CE/DAgger loss over placeholder `<think>` strings; either mask loss to action tokens or use action-only (`max_new_tokens=48`) / verified compact reasoning (`44.9` tok avg). For high-score Endless planning, `balatro-4b-l4` proposes conditional `FAST` (`ACT:`) vs. `PLAN` (`PLAN: <1-line> ACT:`) formatting only on high-leverage turns.
- **Atomic Macro-Actions Beat Fragile Multi-Step Reordering:** Both `Ambition` (`exp20` Rank-Sorted `Death` Trap) and `Ambitious` (`swap_joker` 2-cycles) show that exposing raw 1-step swaps creates loops or streak-penalty traps. Providing player-legal atomic macro-actions (`DeathClone(src, dst)`, `MoveJokerToSlot(i, target_slot)`, `SwapBuyJoker(shop_idx, sell_idx)`) that emit legal engine moves under the hood removes massive mechanical friction without breaking game legality!

---

## 6. Reward Shaping & Credit Assignment Lessons (Especially for Exponential High Scores)

1. **Why Sparse 200-Turn Binary/Terminal Rewards Fail on 2B:** A full Balatro run is 150–400+ turns; assigning one episode-level negative advantage to every turn of a stochastic losing run (`v4` Step 5) destroys `L23` and regresses policy in 5 steps.
2. **Dense & Local Credit Assignment Wins:**
   - **Counterfactual Shop-Rollback DPO (`835ee7c0`):** Exact same shop state $s$, divergent `(y_win, y_lose)` -> isolates the causal decision token in `12–35s/round`.
   - **CAST — Credit Assignment from Solver Teachers (`2be0036d`, `cddea65d`):** Use `Ambition`'s value head $V(s_t)$ to score per-turn progress $A_t = V(s_{t+1}) - V(s_t)$ during multi-turn RL.
   - **KL-Regularized Forked-Snapshot RL (`2be0036d`, `88d8673a`):** Fork `G=4–8` rollouts from mid-game shop/boss snapshots, apply **explicit token-chunked KL ($\beta = 0.02\text{–}0.05$)** to frozen SFT $\pi_{\text{ref}}$, **DAPO dynamic sampling** (drop all-win / all-loss zero-variance groups), and **GSPO / Dr. GRPO** (removing length/std bias).
3. **Exponential High-Score Reward Geometry (`b46640ac` + `balatro-4b-l4/config.py`):**
   - **Never mix raw `e50` returns with cold Ante 1–8 returns in a single MSE critic / single advantage normalizer** (`exp11` proved `R=+200` starves cold runs via `vf=9.92`). Always pair **Huber value loss** + **Split Advantage Normalization** across curriculum/cold streams.
   - **Bridge geometric mean (`log10`) to arithmetic mean (`e308`):** `balatro-4b-l4/config.py` defines two complementary shaping utilities:
     - `utility_early(best_hand)`: piecewise-linear $\log_{10}$ (`1.0×` up to `e12`, `0.5×` `e12..e40`, `0.25×` `>e40`) + `+1.5` milestone bonuses at `log10 ∈ {6, 9, 12, 15, 20, 30, 50, 100, 200, 308}` for stable early climb.
     - `utility_late(best_hand)`: convex tail-seeking $L + 0.02 \cdot \max(0, L - 12)^{1.5}$ to reward pushing single runs into exponential territory (`e20 -> e50 -> e308`) rather than playing safe `e5` Pair tempo.
   - **Use Focused Exponential Labs (`D_combo`, `D_death`, `E_pivot`) + Staged Consolidation (`b46640ac`):** Cold Ante-1 RL gets trapped in the **Pair / flat-Mult local optimum** (`Supernova`/`Green Joker` = `10^5` max, `0%` take-rate on `Baron`/`DNA`/`Hologram`/`Constellation`). Training on targeted mid-game exponential labs (`D_combo`, `D_death`) unlocked `10^13.82` (`66T`) hands and `c_death` cloning in 90 minutes, then consolidating with mixed cold + endless + lab workers transferred those instincts back into cold runs.
   - **Key Endless Strategic Math Verified on `BENCHMRK` (`8178621a` `neon-relay-1`):**
     - **Baron + Mime + Red Seal Steel Kings:** Each held Red Seal Steel King contributes $1.5^{(B+1)(M+2)}$ where $B=$ total Barons and $M=$ total Mimes (optimal copy split: **$B = M + 1$**, e.g. `3B/2M` = 16 powers = `656.8×`/King; `3B/3M` = 20 powers = `3,325×`/King; `4B/3M` = 25 powers = `25,251×`/King).
     - **Dynamic Intra-Round Joker Reordering:** Copy `Burglar` on blind entry -> `Mail-In Rebate` on discards (`$300–$500/round`) -> `DNA` on Hand 1 (1 Red Seal Steel King -> +4 net hand size) -> non-scoring copies on *The Serpent* draw-up hands (suppress score while discarding 1 / playing 1 to inflate hand to 22–27+ Kings -> **`1e80–1e105`**!) -> optimal `B/M` split on final scoring hand.
     - **Secondary Exponential Engine:** `Idol` / `Triboulet` + `Sock & Buskin` + `Blueprint/Brainstorm` + `Dusk` + Red Seal Polychrome Glass Flush Five (`66T` verified in `Ambition` `D_combo`, `949B` cold verified by Neon with `Dusk + 2× Ancient + 2× Brainstorm`).

---

## 7. Local GPU (RTX 5070 8GB Windows) & Colab L4/A100 Engineering Tricks

1. **Local Windows RTX 5070 (8 GB VRAM) Realities (`340b2d22`, `835ee7c0`, `afce8812`):**
   - Without `triton`/`fla` on Windows, `transformers` falls back to pure-PyTorch GDN loops (`use_kernels=False`) — ~26 min per 10 games. Keep prefill `bs=1` and generation `bs=4, max_new_tokens=64` to stay strictly under 8 GB VRAM and avoid catastrophic system-RAM spillover.
   - Always check `nvidia-smi` (not just `manage_task(list)`) to verify real GPU occupancy; CPU-only `jackdaw` rollouts (`Ambition`, `rulebot_v3`) run great locally (`4–5 seeds/s` on 4 cores) while heavy 2B LLM rollouts/SFT/RL belong on Colab L4/A100.
2. **248,320-Vocab `lm_head` & KL VRAM Traps (`qwen35-rl-and-colab-ops-cheatsheet.md`, `835ee7c0`):**
   - Full `[B, L, 248320]` logits cost ~4.07 GB in BF16 (12+ GB with grads + teacher KL).
   - **Mandatory fixes:** (a) Slice `backbone.last_hidden_state` strictly to **completion tokens only** before `lm_head` + fused `-F.cross_entropy(..., reduction="none")` (cuts L4 SFT VRAM from `10.6 GB@bs4` -> `8.2 GB@bs8`). (b) Compute KL in **512-token chunks** (`reduction="sum"` in FP32 / `n_tok`, saving ~10 GB VRAM). (c) `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `AdamW(..., fused=True)`, `torch.set_float32_matmul_precision("high")`.
3. **Colab Kernel & Sequence Packing Rules (`340b2d22`, `835ee7c0`):**
   - **Pure-Triton `fla` is safe & mandatory** (`pip install -q einops && pip install -q fla-core --no-deps`, 39s; without it GDN is 5–10× slower).
   - **Never compile `causal-conv1d` from source** on Colab (15m + OOM disconnects); only install if a matching binary wheel exists, else skip.
   - **Never use unpadded sequence packing on Qwen3.5** (GDN cross-sample state bleed in `transformers 5.2–5.8.1`). Use length-bucketed mini-batches (~5% padding waste, zero bleed).
   - Keep `gradient_checkpointing=True` (`use_reentrant=False`) at `bs=8` on 24 GB L4 (`--no-grad-ckpt` overflowed by 20 MiB inside `fla` at `bs=8`, though `--no-grad-ckpt` at `bs=4` ran 31% faster at `6.75 s/upd` in `88d8673a` action-only SFT).
4. **In-Process BF16 vLLM Config (`835ee7c0`, `88d8673a`):**
   - `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `language_model_only=True`, `limit_mm_per_prompt={"image": 0, "video": 0}`, `dtype="bfloat16"`, `kv_cache_dtype="auto"` (no `fp8` KV on 2B/4B GDN), `max_model_len=1536`, `max_num_seqs=64–256`, `gpu_memory_utilization=0.50–0.75`, `enable_sleep_mode=True`, `enable_prefix_caching=False` (avoids 576-tok hybrid block wedge), `stop=["</tool_call>"]`, `include_stop_str_in_output=True`.
   - Sync PEFT weights via out-of-place FP32 `W_base + scale*(B@A)` -> BF16 -> `vllm_model.load_weights(...)` (~0.08s), and `sleep(level=2)` + `gc.collect(); torch.cuda.empty_cache()` during backward.
5. **Colab Ops & Hygiene (`340b2d22`, `qwen35-rl-and-colab-ops-cheatsheet.md`):**
   - Auto-eject silent `Tesla T4` downgrades at top of Cell 1; never spawn detached `nohup` zombies (use `os.setsid` + `PR_SET_PDEATHSIG(SIGKILL)` + startup reaper); never run `free_cuda()` *inside* an `except:` block (traceback pins VRAM — left `34.7 GB` stuck on A100!); write BOM-free JSON (no PowerShell `Set-Content -Encoding UTF8`); always save non-overwriting `lora_upd{N}` + `SIGTERM` handler + full turn-by-turn eval transcripts.
   - **Tinker (`9b31d140`):** Great alternative LoRA RL cloud API (`Qwen3.5-4B` at `$0.10/1M` prefill, `$0.50/1M` sample, `$0.737/1M` train; downloadable LoRA), **but does NOT host `Qwen3.5-2B`**.

---

## 8. High-Leverage Synthesis for `balatro_2b_highscore` (Pushing `Qwen3.5-2B` to Exponential Scores)

Combining every verified lesson across all 18 conversations points to six non-obvious high-leverage choices for a **2B High-Score / Endless** experiment:

1. **Start From the True Bottleneck — Teachers & Data, Not Base Ante-8 Pair Tempo:** Existing `Qwen3.5-2B` champions (`34–39%` WR, `~211k` max hand) were distilled from `Ambition-exp12/18/20`'s **Pair/Two-Pair tempo-econ engine**, which has `0%` take-rate on `Baron`, `DNA`, `Hologram`, `Constellation`, `Invisible Joker`, `Seed Money`, and `Crystal Ball`, and scored `0/1000` hands `>= 10^7` in cold Endless runs. Pushing 2B to `e10 -> e50+` requires either **Exponential-Lab / High-Score teacher trajectories** (e.g., `Ambition exp19` `D_combo` `66T` + `D_death` `214M` + synthetic Baron/Mime/Idol/PhotoChad planner/oracle trajectories as scoped in `balatro-4b-l4/teacher.py`) or **direct exponential-score RL / WSP**.
2. **Fix GDN Prompt Forgetting Immediately (Zero GPU Cost):** Echo `BOSS + JOKERS + DECK_PROFILE (Kings/Steel/Glass/RedSeals)` within `<40` tokens of `LEGAL TOOLS` so `L13–L22` don't lose critical synergy state to `<0.5%` GDN decay; optionally unfreeze the 288 `dt_bias` scalars.
3. **Protect Core Legality & Hand Execution Structurally (`L13–L21` Gating + `mlp.gate_proj` / `in_proj_z`):** Never let high-variance high-score RL or WSP updates touch `L22–L23` (`down_proj`/`o_proj`) or FullAttn `v_proj`. Concentrate Pure-WSP edits in depth-separated `L08..L18 mlp.gate_proj` + `linear_attn.in_proj_z` (Shop) vs. `L19..L23 down_proj` (Blind), and constrain RL LoRA updates to `L13–L21` (with `AlphaEdit` `best_pure_wsp_delta.pt` available as a zero-SGD reflex-cleaner baseline).
4. **Eliminate Multi-Step Reordering Friction via Player-Legal Macro-Actions:** `swap_joker` 2-cycles (`Ambitious`) and the Rank-Sorted `Death` Trap (`Ambition exp20`) prove that single-step swaps cripple small policies. Exposing atomic player-legal actions (`DeathClone(src, dst)`, `SetJokerOrder(...)` / `CopyTarget(bp_idx, target_idx)`, `SwapBuyJoker`) lets a 2B model execute `Burglar -> Rebate -> DNA -> Baron/Mime` swaps cleanly in 1 decision.
5. **Keep Rollouts Fast & Metrics Honest:** Use action-only (`max_new_tokens=48`) or compact `FAST`/`PLAN` format (`1.8×` faster), strict `invalid_action_mode="terminate"`, `max_turns=450` (Ante-8) / `2500` (Endless), quarantined cold seeds, full turn-by-turn transcript logging, and report **standalone 2B** cleanly separated from **coprocessor-assisted hybrids** (`Aug-2B`) and **curriculum snapshots vs. cold Ante-1 seeds**.
6. **Use Proven Stable Update Algorithms Only:** Skip unregularized Tree-RFT, full-run positive-only RFT, narrow single-phase shop RL, and Spectral Surgery. Use **gentle Counterfactual Shop-Rollback DPO** (larger pair banks `80–150`, `pref_acc <= 70%`) or **KL-regularized (`β=0.02–0.05`) Forked-Snapshot GRPO/RLOO** with **Huber + Split Advantage Normalization** and **anchor-stabilized exact-delta LoRA souping** (`0.5*(A+B)`, never late branches `B+C` without ancestor `A`).
