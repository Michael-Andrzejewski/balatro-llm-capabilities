# Fork Debrief: Qwen3.5-2B Balatro 0-SGD WSP Guess-and-Check Campaign (`v01 -> v159e`)

- **Date:** 2026-12-21
- **Conversation:** `<UUID>`
- **Model & Regime:** Standalone BF16 `Qwen/Qwen3.5-2B`, strictly greedy (`do_sample=False`), **pure 0-SGD WSP** (zero RL/LoRA/SGD, zero `LogitsProcessor`, zero external rulebots, zero prompt edits).
- **Project Repo:** `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore`

## Headline Outcomes (Strictly Scoped)

- **Exact Inference Speedup (`FastBlackwellExactWSPDecoder`):** `19–24 tok/s` eager HF -> **`250–374 tok/s` sustained** (`555 tok/s` peak, `350.5 tok/s` / `11.43 tok/verify` on unseen `SEED0013`), `100%` bit-exact BF16 greedy parity on laptop RTX 5070 8GB with `<0.6s` in-memory WSP hot-swaps.
- **Frozen Disjoint NoPE Champions (Archived permanently in `checkpoints/mechinterp_guess_check/`):**
  - Baseline: `v148_clean.pt` (`n_mod=14`, `frob=3.6562`)
  - 6-Head NoPE Champion: `v158a_clean_6head.pt` (`n_mod=16`, `frob=10.8030`) — `10/10` frozen gates (`8/8` eager `STEPPED_OK` zero-stray + `2/2` held-out English), **first zero-forfeit Ante-8 Cerulean Bell on the NoPE stack** (`bench149_v158a_forkA8`: `18` blinds, `BH=159,671`, 3/3 single-retry forced-card recoveries, `0` stray `'open'`).
  - **7-Head `c_err` Champion (Latest):** `v159e_cerr_h1.pt` (also `candidate_latest.pt`, `n_mod=16`, `frob=11.9650`, trained strictly on dev `SEED0005`/`SEED0009` + 4 non-test English sentences, **ZERO `BENCHMRK` and ZERO `SEED0010–0013` in training!**).
- **Strictly Unseen Cold-Seed Eval (`SEED0010–SEED0013`, Zero Leakage, 100% Read Verbatim):**
  - `v148_clean` (Baseline): `6 + 10 + 7 + 4 = 27` blinds (`6.75/seed`), mean `BH = 2,582`, `1/4` forfeit (`S13`).
  - `v158a_clean_6head`: `5 + 9 + 2 + 4 = 20` blinds (`5.00/seed`), mean `BH = 2,758`, `1/4` forfeit (`S13`) — proved zero-shot `L19H7->L23H4` booster opening + `L23 H7` `Hex` skip (`SEED0010 T034`), while exposing `L23 H1`'s `+0.44` zero-error residual on `SEED0012` (`7 -> 2`).
  - **`v159e_cerr_h1` (`+ L19 H0` `c_err` Champion):** Adding universal `c_err` carrier (`+3.74..+8.15` on errors vs `-0.13..+0.24` normal/English) to gate `L23 H1` crushed its zero-error bleed to exact `+0.000`, reaching **`5 + 11 + 8 + 4 = 28` blinds (`7.00/seed`, `235/238 = 98.7%` legal, `1/4` F) and mean `BH = 5,951` (`2.30x` `v148_clean`!)**, including a new `SEED0011` high (`11` blinds, `BH=5,520`, `85/85`) and `SEED0012` breakthrough (`8` blinds, `BH=14,175`, `81/81`, `8` boosters opened)!
- **`c161_2b` 0-SGD Broad Cognitive-Lever Ablation (`add_frob = 0.1101` on `L12..L21`, 24/24 Episodes Read Verbatim, GPU Cleanly Shut Down at `0%` Idle):**
  - Tested 4 mutually orthogonalized pure-English temperament directions (`focus_precision`, `strategic_ambition`, `creative_synergy`, `calm_optimism`, zero Balatro data, orthogonal to `U_eng`) vs. exact matched-norm `random_control` on `v159e` across `SEED0010–0013`.
  - **Matched-norm `random_control`:** **`28` blinds (`5 + 11 + 8 + 4`, exact tie with `v159e`!), `221/224 = 98.7%` legal (`1/4` F), `100%` action-identical on 3/4 seeds (`157/157` turns).**
  - **Cognitive levers:** `creative_synergy` **`25`** (`6, 6F, 9, 4F`), `focus_precision` **`24`** (`7, 6F, 7, 4F`), `calm_optimism` **`22`** (`7, 0F, 11, 4F`), `strategic_ambition` **`19`** (`4, 11, 0F, 4F`).
  - **Key scientific contrast (2B vs 35B):** Pure-English levers genuinely unlocked higher-level play (`calm_optimism` crushed non-forfeit `S10+S12` **`18` vs `13` blinds = `+38.5%`, `172/172` legal, `11,655` `Blackboard` Flush**; `creative_synergy` executed a legal Ante-1 double-skip on `S12` for `9` blinds), proving semantic steering works at 2B. However, unlike 35B (`focus_precision` `48 -> 55`, `+14.6%`), aggregate 2B blinds stayed below `28` because every aggregate drop came from bolder intent stepping onto an under-trained compressed-scratchpad tool rail (`Plan=skip -> blind_select` unknown-tool forfeit; `Arcana Pack` missing `"targets"`). `v159e_cerr_h1.pt` remains undefeated 2B champion.
- **Other Scoped Peaks (Never Conflated with Unseen Cold):**
  - Forked `BENCHMRK` single-hand peak: `294,455` (`bench65_v69c_forkA6`); micro-fork `bell_v144_forkT198` proved Ante 8 Bell clear (`won_ante8=True`, `17/17` legal).
  - Dev cold seeds (`SEED0001–0009`): `13` blinds (`fresh22_v90_SEED0005`), `BH = 26,040` (`cold_v153b/v156c_seed0005`, `78/78` legal), `BH = 16,848` (`cold_v155_seed0009`).
  - Cross-game Tier-0 `G1` Pause-Before-Verdict (`frob=0.3249`, zero target-game data): `+16.7 pp` (`52.8% -> 69.4%`) across `36` blind OOS items (Trade-Offs, Chess, Slay the Spire, custom-rule Chess).

## Key Lessons Fed Back Into Workbooks

1. **`L19 -> L23` Orthogonal Scalar-Carrier Gating (`c_cash`, `c_err`)** beats `dg=0` single-token whitening cleanly (`0.000` bleed when inactive).
2. **`L23 H3` is load-bearing for `blind_select` formatting on 2B** (discovered via 3-way ablation); always keep `H3` untouched and put future shop `buy_card`-error recovery on free **`L23 H6` (`KV1`)**.
3. **Never key NoPE heads on generic punctuation (`'('`)**; key error circuits strictly on `' Invalid'` inside `"ERROR: Invalid action"`.
4. **Universal `V_sys_asst` nulling + `drop_target` nulling + strict `clean=True` eager `STEPPED_OK` gating** keeps English spotless and catches stray pre-`<tool_call>` tokens before live runs.

## Updated Reference Docs

- Full Field Guidebook v2.1 (`<60`-min 35B speedrun runbook, complete NoPE math & 6 laws, benchmark ledger, open bugs):
  - `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore\docs\WSP_FIELD_GUIDEBOOK.md`
  - `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore\results\mechinterp_guess_check\WSP_FIELD_GUIDEBOOK.md`
- Complete Research Journal (Entries 1–54):
  - `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore\results\mechinterp_guess_check\WSP_RESEARCH_JOURNAL.md`
- Observatory Field Manual (updated with §9 incl. `c161_2b`):
  - `<NOTES_DIR>\notes\wsp-guess-and-check-field-manual.md`

## Exact Next Moves (When Resuming)

1. Install the already-verified `' Invalid'`-keyed shop `buy_card`-error recovery head onto free **`L23 H6`** (`KV1`, NOT `H3`) and add `skip_blind` + `Arcana targets` schema rails so `SEED0013` escapes its shop forfeit and broad cognitive levers (`calm_optimism` / `creative_synergy`) stop paying tool-rail forfeits on 2B!
2. Transfer Field Guidebook v2.2 directly into a `<60`-minute `35B` speedrun, Slay the Spire, or [REDACTED_UNRELATED_PROJECT].
