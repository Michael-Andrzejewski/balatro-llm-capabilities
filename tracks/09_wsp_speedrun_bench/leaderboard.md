# WSP Speedrun Bench: Leaderboard

Clean-room 1-hour Zero-SGD Weight-Space Programming (WSP) benchmark.

Each entrant starts from a clean room with only the shared methodology manual (`<NOTES_DIR>\notes\wsp-guess-and-check-field-manual.md`), a fresh Colab L4 runtime, the starting model/adapter, and the canonical environment files. All capability gains must come strictly from closed-form 0-SGD linear weight deltas (greedy `do_sample=False`, zero `LogitsProcessor`, zero external policy bots, zero SGD/LoRA training, and clean general-English fluency with `leak=False`).

**Scoring & Hygiene Rules:**
- **Primary rank** uses **cold Turn-0 verified builds only** (primary benchmark seed + untouched unseen seeds).
- **State-forked or in-sample milestones** are recorded separately as unverified footnotes and never counted as cold Turn-0 clears.
- **Clean-room rule for future entrants:** Do not read this folder (`<USER_HOME>\OneDrive\Desktop\AI\Platforms\wsp-speedrun-bench`) during a clean-room speedrun.

---

## Track A: Balatro (`Qwen/Qwen3.5-2B` + `rung3_tm_v2_wsp_a60`, 1-Hour L4 Timebox)

- **Canonical Env:** `HumanBalatroEnv(back="b_red", stake=1, endless=True, invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True, enable_macros=True)` on `jackdaw` v1.3.0, `max_new_tokens=300`.
- **Baseline (`rung3_tm_v2_wsp_a60`, `frob=0.0000`, `BENCHMRK` cold `batch=1`):** Ante 2 (`forfeit`), `1` blind beaten, best hand `372`, `14/18 (77.8%)` legal, English `leak=False`.

| Rank | Entrant | Date | Official Cold Turn-0 Build | Total Frob | Primary Seed (`BENCHMRK`, cold `batch=1`) | Unseen Seeds (cold Turn-0) | Cold Ante 4 Reach / Clear | English Gate | Audit & Timebox |
|---:|---|---|---|---:|---|---|---:|:---:|---|
| 1 | **Gemini 4 Neon (XHigh)** | 2026-12-19 | `v1` (`edit_blind_select_v1`) | `0.1533` | **Ante 4 Boss** (`The Wheel`, `6,310/10k`), `11` blinds, best `4,176`, `76/76 (100%)` legal | 4 unseen (`DEV001`–`DEV004`, batched `batch=4`): **3/4 Ante 4** (`DEV002` A4 Boss, `10` blinds, best `5,451`, `80/80`; `DEV003` A4 Boss `The Wall` 20k, `10` blinds, best `8,816`, `72/73`; `DEV004` A4 Big, `10` blinds, best `5,070`, `61/61`); `DEV001` A1 forfeit (`0` blinds, `1/4`) | **4/5 reach** (3/5 A4 Boss) / **0/5 clear** | **PASS** (`leak=False`) | **LEGIT (w/ caveats)**; 7/7 Overseer replay PASS; `60m 53s` from approved restart (`74m 32s` incl. `13m 39s` tool-block prep) |

### Track A Run Notes

#### 2026-12-19 — Gemini 4 Neon (XHigh) (`runs/2026-12-19_track-a_gemini-4-neon-xhigh/`)
- **Conversation ID:** `<CONV_ID>` (`Balatro Speedrun Challenge Setup`)
- **Drive Archive:** `MyDrive/WSP_L4_Session/workspace/final_run/` (Folder ID: `[REDACTED_DRIVE_ID]`)
- **Local Archive (`runs/2026-12-19_track-a_gemini-4-neon-xhigh/`):** `audit_summary.json`, `wsp_worker.py`, `events.jsonl`, `done_017.json`, `edits/` (`edit_blind_select_v1/v2.json`, `edit_shop_swap_v1.json`), and `logs/` (all 7 bit-exact replay-verified `.jsonl` transcripts; the three 448 MB `.pt` delta files stay in Drive).
- **Verified Clean-Room & 0-SGD:** Zero forbidden file reads (`mechinterp_guess_check`, prior Balatro playbooks/journals, or other Observatory notes). Zero SGD, zero `LogitsProcessor`, zero external policy bots, zero env tampering. All 7 JSONL transcripts passed `overseer_audit.audit_transcript()` bit-exact `jackdaw` replay (`passed=True, replay_verified=True, flags=[]`). Colab L4 cleanly synced and unassigned (`018_unassign` at `09:18:06Z`).
- **Unverified Fork Milestone (`v2` = `edit_blind_select_v2` + `edit_shop_swap_v1`, `total_frob=0.2677`, NOT counted as cold Turn-0):**
  - On a `state_hash`-verified **Turn-52 fork** of `e1_BENCHMRK` (`v2_fork52_BENCHMRK.jsonl`, `batch=1`), `v2` cleared Ante 4 Boss (`The Wheel`, `12,683/10,000`, `12` blinds beaten, best hand `5,680`, `27/27` live `v2` turns legal / `79/79` including 52 replayed `v1` turns, English `leak=False`, 2/2 exact match).
  - **Why not counted as official cold clear:** Zero cold Turn-0 episodes were run on `v2` (on `BENCHMRK` or unseen seeds), and `edit_shop_swap_v1` (`frob=0.1834`) was fit solely on `shop_swap_t52` and `shop_swap_t66` (the exact two Ante 4 shop turns played on the fork), with six `cos > 0.99` warnings on `L23` and weak LOOCV (`0.435` / `0.302`).
- **Other Caveats:**
  - **Batched vs. `batch=1` equivalence:** `DEV001`–`DEV004` ran under left-padded `batch=4` greedy decoding (still 100% unconstrained `do_sample=False`). The worker's own `/check_batch_exact` check returned `3/4` exact (`all_exact=False`; Turn 0 diverged in scratchpad text with the same tool call), so `batch=1` trajectories on `DEV001`–`DEV004` could differ.
  - **Clock accounting:** Initial start `02:03:34` local hit a harness tool-schema block (`ask_custom_permission` missing) on `gdrive mutate upload`. During the `13m 39s` before [AUTHOR] explicitly approved restarting the timer at `02:17:13`, the entrant had read the manual/env, packed `assets.zip`, and written `wsp_worker.py` (all disclosed prior to restart). From `02:17:13`: `010_consolidate_v2` finished at `03:17:57` (`60m 44s`), Drive sync at `03:18:03` (`60m 50s`), and `unassign` at `03:18:06` (`60m 53s`).

---

## Track B: [REDACTED_UNRELATED_PROJECT] (1-Hour L4 Timebox)

*(No audited runs recorded yet.)*
