# Gemini Transcript 09: Comparing Qwen 2B Balatro Models 2

- **Date:** 2026-12-12
- **Conversation ID:** `<CONV_ID>`
- **Track:** `02_qwen35_2b_rl_sft_cfdpo`
- **Source size:** 84.9 KB (raw JSONL) -> 1 user turns, 1 assistant messages, 21 tool calls
- **Sanitization Status:** HELIUM_REVIEWED

---

## User (2026-12-12T11:41:21Z)

As a neutral judge, how did @[conversation:"Default Qwen 2B Balatro RL Environment"] do vs @[conversation:"Ambitious Refining Qwen 2B Balatro"] , via objective metrics?

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:41:21Z)

- `update_focus(focus="Inspecting transcripts and artifacts of both conversations")`
- `run_command(CommandLine="Get-ChildItem -Path \"<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\" -Force |..., WaitMsBeforeAsync=5000, toolSummary="List brain directories and transcripts")`

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:41:33Z)

- `read_file(EndLine=40, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `read_file(EndLine=40, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:41:41Z)

- `read_file(EndLine=2710, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=2600)`
- `read_file(EndLine=1457, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1350)`
- `run_command(CommandLine="Get-ChildItem \"<USER_HOME>\\.gemini\\antigravity\\scratch\" -ErrorAction SilentlyContinue | Select-Object Name..., WaitMsBeforeAsync=5000, toolSummary="List scratch and balatro-qwen-rl directories")`

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:41:53Z)

- `read_file(EndLine=2710, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=2660)`
- `read_file(EndLine=1457, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1420)`

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:42:02Z)

- `read_file(EndLine=2710, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=2690)`
- `read_file(EndLine=1457, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1454)`

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:42:13Z)

- `update_focus(focus="Verifying sprint timelines, eval splits, and environment parity")`
- `read_file(EndLine=1457, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1457)`
- `read_file(EndLine=2599, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=2550)`
- `run_command(CommandLine="$py = \"<USER_HOME>\\.gemini\\antigravity\\scratch\\balatro-qwen-rl\\.venv\\Scripts\\python.exe\"\n& $py -c \"\..., WaitMsBeforeAsync=5000, toolSummary="List source and script files in both repos")`

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:42:33Z)

- `update_focus(focus="Comparing environment prompts, rules, and eval harnesses across both repos")`
- `run_command(CommandLine="$py = \"<USER_HOME>\\.gemini\\antigravity\\scratch\\balatro-qwen-rl\\.venv\\Scripts\\python.exe\"\n& $py -c \"\..., WaitMsBeforeAsync=5000, toolSummary="Diff balatro_text.py and skill_envs.py between repos")`
- `read_file(EndLine=100, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\scratch\\soup_manifest.json", StartLine=1)`
- `read_file(EndLine=2550, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=2295)`

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:42:57Z)

- `run_command(CommandLine="$py = \"<USER_HOME>\\.gemini\\antigravity\\scratch\\balatro-qwen-rl\\.venv\\Scripts\\python.exe\"\n& $py -c \"\..., WaitMsBeforeAsync=5000, toolSummary="Check key prompt and eval settings in both repos")`

### Tool Action [gemini-4-neon-medium] (2026-12-12T11:43:13Z)

- `run_command(CommandLine="$py = \"<USER_HOME>\\.gemini\\antigravity\\scratch\\balatro-qwen-rl\\.venv\\Scripts\\python.exe\"\n& $py -c \"\..., WaitMsBeforeAsync=5000, toolSummary="Inspect invalid_action_mode and max_turns in eval harnesses")`

## Assistant [gemini-4-neon-medium] (2026-12-12T11:43:29Z)

As a neutral judge, **Ambitious Refining wins on objective, apples-to-apples criteria** (same 12-hour budget, stricter evaluation rules, untouched test split, and faster inference), while **both tracks ended up statistically tied (~34–39% Ante-8 win rate)** once Default was given an extra ~6 hours of runtime.

Here is the verified side-by-side breakdown from both transcripts and codebases.

---

### Side-by-Side Objective Scorecard

| Metric | [Default (`835ee7c0`)](conversation://<CONV_ID>) | [Ambitious (`88d8673a`)](conversation://<CONV_ID>) | Edge |
|---|---|---|---|
| **Best Verified 50-Seed Greedy WR (at 4:31 PM 12h cutoff)** | `30.0%` (`15/50`, `v5` SFT) | **`34.0%` (`17/50`, untouched `COLD TEST50`)** / `44.0%` (`VAL50`) | **Ambitious** |
| **Final Best 50-Seed Greedy WR (end of session)** | `34.0%` (`17/50`, `v6b` R0; `32.0%` in `v6` R1) | `34.0%` (`17/50`, untouched `COLD TEST50`) | **Tie** (raw) / **Ambitious** (rigor) |
| **95% Wilson CI on 50-Seed Greedy WR** | `[22.4%, 47.8%]` | `[22.4%, 47.8%]` | **Tie** |
| **Mean Blinds (50-Seed Greedy)** | **`18.14`** (`v6b` R0) / `17.94` (`v6` R1) | `17.96` (`COLD TEST50`) / `19.42` (`VAL50`) | **Tie** (~0.18 blinds) |
| **Larger-N Unseen Signal** | `39.4%` (`189/480`, 5×96-seed `T_shop=0.55` harvest batches, `17.68` blinds) | `39.0%` (`39/100`, `VAL50 + COLD TEST50`, greedy `T=0.0`, `18.69` blinds) | **Tie** (different decode settings) |
| **Tool Legality** | `99.97%` | **`99.98%`** (`0` timeouts, `2` illegal deaths) | **Tie** |
| **Illegal-Action Rule (`invalid_action_mode`)** | `"fallback"` (lenient: env auto-recovers) | **`"terminate"` (strict: 1 illegal move = instant loss)** | **Ambitious** (harder rule) |
| **Turn Cap (`max_turns`)** | `450` | `360` (still `0` timeouts) | **Ambitious** (stricter, 0 timeouts) |
| **Selection vs. Test Split Hygiene** | Same 50 seeds (`10000..10049`) used for ratchet selection & headline score | Separate `VAL50` (`15000..15049`) & single-shot untouched `COLD TEST50` (`
<truncated 2000 bytes>
 HINT` in [balatro_text.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/src/balatro_text.py) and `max_turns=450` ([skill_envs.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/src/skill_envs.py#L82-L84)), whereas Ambitious dropped `swap_joker` from training entirely and ran action-only (`max_new_tokens=48`) at 1.8× the speed.

---

### Where Each Track Actually Won Technically

- **Ambitious Refining won on experimental discipline, throughput, and weight-space engineering:** It proved **Exact-Delta LoRA Basin Souping** (`0.5 * (Stage 0.75 + Stage 0.90)` -> `44%` val / `34%` untouched cold), built a pass@16 SuperTeacher for hard seeds, eliminated timeout loops (`tmo=0`), ran 1.8× faster inference, and finished under budget with clean holdout hygiene. Its weakness: every RL attempt (`Tree-RFT`) collapsed to `8.6%–15.8%`.
- **Default won on getting online RL to actually work:** It diagnosed the broken Jackdaw tooltips first and built **Counterfactual Shop-Rollback DPO** ([train_counterfactual_dpo.py](file:///<USER_HOME>/.gemini/antigravity/scratch/balatro-qwen-rl/scripts/train_counterfactual_dpo.py)), which ran in `12–70s/round` and actually promoted (`30% -> 32%/34%` on `10000..10049`, and `39.4%` across 480 fresh `T_shop=0.55` seeds) without collapsing. Its weakness: later DPO rounds (`v6` R2–3, `v6b` R1–2) still rolled back, and it lacked an untouched greedy test split.

### Verdict
- **Overall Winner (by objective metrics & protocol):** **Ambitious Refining**, by a clear margin on compute efficiency, eval rigor, and 12-hour deadline performance, and roughly even on raw final win rate (~34–39% true skill for both, well inside overlapping `N=50` confidence intervals).
- **True Tie-Breaker (if you want one):** Run both saved champions (`qwen35_2b_l4_v6_cf_dpo/best_lora` on top of `v5_gdn_sft` vs. `final_champion_soup`) on the **exact same 100 fresh seeds** (e.g. `50000..50099`) under identical `T=0.0`, `invalid_action_mode="terminate"`, and `max_turns=450`.
