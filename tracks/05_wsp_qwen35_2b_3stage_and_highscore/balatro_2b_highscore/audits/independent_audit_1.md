# Independent First-Principles Technical & Compliance Audit #1

- **Project Root:** `<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore`
- **Audit Scope:** Strictly read-only inspection of `src/` (`human_balatro_env.py`, `balatro_tooltips.py`, `overseer_audit.py`, `eval_highscore.py`, `dataset_builder.py`, `wsp_toolkit.py`, `train_lora_local.py`, `train_cfdpo_local.py`, `knots_ties_soup.py`, `selfplay_rest_em.py`, `mine_cfdpo_pairs.py`, `neuron_audit_2b.py`, `run_judge_50.py`, `run_stage1_wsp.py`, `campaign_board.py`), existing artifacts (`data/sft_highscore_v1.jsonl`, `data/sft_highscore_v1_summary.json`, `cache/neutral_nullspace_L08_23.pt`, `checkpoints/stage1_wsp_report.json`, `results/baseline_stock_2b_dev20/`, `results/results/stage1_wsp_s{1,4}_dev20/`, `results/ref_old_v3_gdn_sft_dev20/`, `results/campaign_scoreboard.md`, `results/teacher_v1_*.json`, `results/teacher_v2_*.json`), and targeted CPU-only (`CUDA_VISIBLE_DEVICES=""`) empirical checks against `jackdaw` v1.3.0, `transformers` (`Qwen3_5GatedDeltaNet`), `peft`, and the `Qwen/Qwen3.5-2B` tokenizer.
- **No source files were modified.**

---

## Executive Summary

The environment foundation (`HumanBalatroEnv`, `balatro_tooltips.py`, `Decimal(prec=60)` grading, and `jackdaw` v1.3.0 `player_view` redaction) is genuinely clean on core anti-cheat principles: no hidden-state leaks, no deck-subtraction leaks on face-down blinds, zero quarantined evaluation seeds (`BHS7*`/`BHS8*`/`BHS9*`) in `data/sft_highscore_v1.jsonl`, and exact tooltip coverage across all 150 Jokers, 52 Consumables, 32 Vouchers, 28 Boss Blinds, and 24 Tags.

However, first-principles inspection and CPU verification uncovered **5 Critical** and **6 High** severity defects that directly threaten training validity, Stage 3–5 composition, and cold-seed judge grading, plus a **structural ceiling in the current SFT dataset** that caps standalone `Qwen3.5-2B` far below what is achievable:

1. **87.9% SFT Prompt Corruption at Default `--max-seq-len 1024` (Critical):** Because `SYSTEM_PROMPT` alone is 475 tokens and median `data/sft_highscore_v1.jsonl` sequence length is 1,219 tokens (`p95=1470`, `max=2218`), `train_lora_local.py`'s default `--max-seq-len 1024` middle-truncation deletes the tool schema, `<|im_end|><|im_start|>user` boundary, and observation header on **87.9%** of training turns, creating a severe train/eval mismatch against `eval_highscore.py` (`max_prompt_length=2560`).
2. **Contradictory Anchor Semantics in `knots_ties_soup.py` (Critical):** `merge_disjoint_direct_sum(..., anchor=..., strict_disjoint=False)` (`--method direct_sum_hybrid`) adds `anchor + w * d_i` on disjoint layers (incremental convention) but computes `anchor + merge(d_i - anchor)` on overlapping layers (absolute convention). Verified numerically: it either **erases the anchor** on overlapping layers (`2.10` vs `0.15`) or **double-counts the anchor** on disjoint layers (`4.10` vs `2.15`).
3. **Silent Loss of Merged Anchor / WSP / `dt_bias` Weights on Save (Critical):** When `train_lora_local.py` or `train_cfdpo_local.py` merges `--init-adapter` (`merge` is default in CF-DPO and auto-selected for `--lora-null` or specialist layer ranges in SFT) or bakes `--init-wsp-delta` into `base`, `save_pretrained()` writes ONLY the new partial LoRA. Loading that output with `eval_highscore.py --lora-path` silently drops the SFT anchor, WSP pre-seed, and `dt_bias_state.pt`.
4. **Silent 100% No-Op of Survival Prompt Preservation in `LoRA-Null` (Critical):** `GENERAL_CALIBRATION_CORPUS` (96 texts) produces **2,260 valid tokens**, exceeding `max_tokens=2048` in `build_or_load_nullspace_cache` / `train_lora_local.py`. The activation loop breaks before processing **a single token** of `extra_texts` (`data/preserved_survival_prompts.json`), leaving Ante 1–8 survival completely unprotected.
5. **Verified False-Positive DQ on Legal `Luchador` Sell vs `The Manacle` (Critical):** Selling `Luchador` during `selecting_hand` on `bl_manacle` legitimately restores `hand_size` (`7 -> 8`), but `overseer_audit.py` flags it as `multi_chicot_manacle` (`DQ`) and zeroes the run's score.
6. **Biggest Arithmetic-Mean Lever (Data Ceiling):** `data/sft_highscore_v1.jsonl` was harvested from `teacher_v1` (13.3% White Ante-8 WR, 1.0% Black WR, 0.0% Gold WR, mean peak `$45.3`, **0 episodes reaching Ante 15+ or `>= 1e15`**). As a result, **48.4%** of SFT turns (`27.8%` of gradient weight) come from losing `sub_a8` runs, **16.2%** (`13.8%` of weight) are boilerplate `select_blind`, only **5** turns in 14,000 are `reroll_boss`, and **0.0%** demonstrate `>= 1e15` / Ante 15+ endless scaling — even though `drspectred_teacher_v2.py` already hits **38.0%** White Ante-8 WR and **37x** higher `p90` (`4.38e6` vs `1.19e5`).

---

## 1. Findings by Severity

### CRITICAL

#### C1. `[Training/Eval Mismatch]` Default `--max-seq-len 1024` Corrupts 87.9% of SFT Turns (and 37.1% at `1280`)
- **Locations:**
  - `src/train_lora_local.py:195-207`, `src/train_lora_local.py:580` (`--max-seq-len` default `1024`)
  - `src/train_cfdpo_local.py:162-170`, `src/train_cfdpo_local.py:378` (`--max-seq-len` default `1280`)
  - `src/run_stage1_wsp.py:210-214`, `src/run_stage1_wsp.py:846` (`--max-seq-len` default `1024`)
  - Contrast with `src/eval_highscore.py:309` (`max_prompt_length=2560`, left-truncation)
- **Verified Fact (CPU check on 1,500 sampled turns of `data/sft_highscore_v1.jsonl` with `Qwen/Qwen3.5-2B` tokenizer):**
  - `SYSTEM_PROMPT` alone is **475 tokens** (even Turn 0 of Ante 1 with an empty board is **777 prompt tokens**, confirmed in `logs/baseline_stock_2b_dev20/transcripts/seed_BHS70000_stake1.jsonl:2`).
  - Full SFT sequence lengths (`prompt + completion + EOS`): `min=786`, `p50=1219`, `p75=1343`, `p90=1427`, `p95=1470`, `p99=1566`, `max=2218`.
  - **`1,318 / 1,500` (`87.9%`) exceed `1024` tokens** (`252` in `A1-3`, `654` in `A4-8`, `412` in `A9-14`). **`556 / 1,500` (`37.1%`) exceed `1280` tokens**.
  - On a real Ante 9 `pack_opening` turn (`sys_tok=475`, `obs_tok=939`, `comp=22`), `_tokenize_record(..., max_seq_len=1024)` kept `head_keep=64` + `tail_keep=938`, **ripping out the entire tool schema, `<|im_end|><|im_start|>user` chat turn boundary, and `BALATRO | Red Deck | White Stake |` header**, producing the mangled string:
    ```text
    Use only the visible game state provided. Choose the Ante 9 R26 | PHASE: pack_opening
    ```
  - On longer late-game turns (up to 2,218 tokens in v1, and longer still in Ante 15+ with Negative Jokers and Serpent hands), `max_seq_len=1024` also deletes `Money:`, `ACTIVE BLIND:`, `VOUCHERS:`, and early `JOKERS`.
- **Impact:** Severe structural train/eval distribution shift on nearly every Ante 4–14 turn (especially high-score endless turns) if trained at `1024` or `1280`. Also corrupted Stage 1 WSP calibration prompts.
- **Recommended Fix:**
  1. Immediately verify what `--max-seq-len` the currently active `checkpoints/anchor_sft_v1` run is using; if `1024`, re-run or continue at `--max-seq-len 1664`–`1792` (covers `>99.5%` of turns cleanly; fits 8 GB VRAM with completion-only `lm_head` slicing and `batch_size=1`–`2`).
  2. Never middle-splice across `<|im_end|><|im_start|>user` boundaries: if truncation is ever needed on an extreme Ante 25+ prompt, truncate only verbose static tooltip lines inside the user observation while preserving the chat template boundary, HUD, jokers, hand, and `LEGAL TOOLS`.

---

#### C2. `[WSP/Souping]` Contradictory Anchor Semantics in `knots_ties_soup.py:merge_disjoint_direct_sum`
- **Locations:** `src/knots_ties_soup.py:422-465` (CLI `--method direct_sum_hybrid` at lines `881-891`)
- **Verified Fact (CPU numerical reproduction):**
  - On `disjoint_keys` (`lines 429-435`), `merge_disjoint_direct_sum` adds `merged[k] = merged[k] + d_fp32`, treating each input `delta_dicts[i]` as an **incremental delta relative to `anchor`** (`W_out = W_base + anchor + w_i * d_i`).
  - On `overlap_keys` (`lines 438-464`), it delegates to `merge_knots_ties_deltas(overlap_dicts, ..., anchor=anc_overlap)` (or `merge_ties_deltas` / `task_arithmetic_deltas`), which at `lines 352-353` computes `t = t - anc_fp32` and later adds `anc_fp32` back, treating each input `delta_dicts[i]` as an **absolute delta from Stock** (`W_out = W_base + anchor + merge(d_i - anchor)`).
  - Reproduced with `anchor = 2.0`, `weights = [1.0, 1.0]`, `density = 1.0`:
    - **Incremental inputs** (`s1=0.1` on `L08, L14`; `s2=0.2` on `L14`; expected `L08=2.10, L14=2.15`): outputs **`L08 = 2.10`**, **`L14 = 0.15`** (wipes out the `2.0` anchor on every overlapping layer!).
    - **Absolute inputs** (`a1=2.1` on `L08, L14`; `a2=2.2` on `L14`; expected `L08=2.10, L14=2.15`): outputs **`L08 = 4.10`** (double-counts the anchor on every disjoint layer!), **`L14 = 2.15`**.
- **Impact:** Completely corrupts `--method direct_sum_hybrid --anchor <sft_anchor>` (the core Stage 3/4 depth-modular specialist souping operator combining `S_econ [L08..18]` + `S_endless [L13..21]` + `S_exec [L19..23]`) under *either* input convention.
- **Recommended Fix:** Add an explicit `inputs_are_relative_to_anchor: bool` parameter (and CLI flag `--relative-inputs`). When `True` (matching `--init-adapter-mode merge` outputs), pass `anchor=None` into the overlap merger and add `anc_overlap` once afterward (`merged[k] = anc_overlap[k] + ov_merged[k]`). When `False` (absolute checkpoints from Stock), subtract `anchor[k]` from `disjoint_keys` before weighting (`merged[k] = anc[k] + w * (d[k] - anc[k])`).

---

#### C3. `[Training/Checkpointing]` Silent Loss of Merged Anchor, WSP Pre-Seed, and `dt_bias` Weights When Saving LoRA Checkpoints
- **Locations:**
  - `src/train_lora_local.py:669-740`, `src/train_lora_local.py:911-920`, `src/train_lora_local.py:1010-1016`
  - `src/train_cfdpo_local.py:458-497`, `src/train_cfdpo_local.py:711`
  - `src/eval_highscore.py:240-271`
- **Verified Fact (code audit):**
  - When `--init-wsp-delta` is provided, OR when `--init-adapter` is merged via `--init-adapter-mode merge` (the **default** in `train_cfdpo_local.py:357`, and **auto-selected** in `train_lora_local.py:699-700` whenever `--lora-null`, `--layer-range`, or `--module-preset != "all10"` is set), the prior adapter / WSP delta / `dt_bias_state.pt` are baked into `base` weights in RAM.
  - A fresh PEFT LoRA is then attached (`get_peft_model`) and trained. At checkpoint time, `save_checkpoint_bundle()` calls `model.save_pretrained(out_dir)` (`train_lora_local.py:511`), which writes **only the new incremental LoRA tensors** (e.g., `L13..L21` for CF-DPO or `L08..L18` for `spec_shop_econ`), and writes `dt_bias_state.pt` ONLY if `--unfreeze-dt-bias` was enabled in the current run (`train_lora_local.py:514`).
  - Evaluating `<out_dir>` directly with `eval_highscore.py --lora-path <out_dir>` or `run_judge_50.py --lora-path <out_dir>` loads Stock `Qwen/Qwen3.5-2B` + ONLY `<out_dir>`, **silently discarding the SFT anchor, any WSP pre-seed, and any restored `dt_bias_state.pt`!**
- **Impact:** Evaluating any specialist, LoRA-Null run, WSP-initialized SFT run, or CF-DPO checkpoint directly via `--lora-path` evaluates a broken model missing its entire SFT foundation.
- **Recommended Fix:**
  1. Record `"is_incremental_delta": true` and exact `"parent_base_deltas"` (`init_adapter`, `init_wsp_delta`, `init_dt_bias`) in `train_meta.json` / `adapter_config` companion metadata, AND either auto-compose the full Stock-relative delta (`dW_total = dW_init + dW_new`) into a standalone `composed_delta.pt` / refactored PEFT dir on save, OR require `eval_highscore.py` to detect and refuse (or auto-compose) incremental-only adapters.
  2. Always propagate loaded `dt_bias_state.pt` from `--init-adapter` into `out_dir / "dt_bias_state.pt"` when merging.

---

#### C4. `[WSP/LoRA-Null]` Ante 1–8 Survival Prompt Preservation in `build_or_load_nullspace_cache` Is a Silent 100% No-Op
- **Locations:**
  - `src/wsp_toolkit.py:772-791`, `src/wsp_toolkit.py:830`, `src/wsp_toolkit.py:862-877`
  - `src/train_lora_local.py:595-611`, `src/train_lora_local.py:761-772`
- **Verified Fact (CPU check + `cache/neutral_nullspace_L08_23.pt` inspection):**
  - `build_or_load_nullspace_cache` constructs `texts = list(GENERAL_CALIBRATION_CORPUS) + extra_texts` (`wsp_toolkit.py:862-864`), placing all 96 general-English sentences *before* `extra_texts` (the 200 Ante 1–8 Balatro survival prompts from `data/preserved_survival_prompts.json` or `--nullspace-jsonl`).
  - `collect_module_input_activations` (`wsp_toolkit.py:789-791`) breaks as soon as `collected >= max_tokens` (default `2048`, also hardcoded `max_tokens=2048` in `train_lora_local.py:768`).
  - Empirically verified with the `Qwen/Qwen3.5-2B` tokenizer (`batch_size=4`, `max_length=256`, `exclude_first_token=True`): `GENERAL_CALIBRATION_CORPUS` alone yields **2,260 valid tokens > 2,048**. Therefore, **0 tokens from `extra_texts` are ever processed!**
  - Verified on disk: `cache/neutral_nullspace_L08_23.pt` contains `n_tokens: 2048, metadata: {'num_params': 100, 'num_texts': 96, 'max_tokens': 2048}`.
  - Secondary defect even after fixing the budget: `collect_module_input_activations` (`wsp_toolkit.py:775-781`) feeds `extra_texts` as raw strings **without** `SYSTEM_PROMPT` or chat template, and right-truncates at `max_length=256`, cutting off the hand, deck, HUD, and `LEGAL TOOLS` — and `train_lora_local.py:595-611` reads `--nullspace-jsonl` as JSONL, whereas `dataset_builder.py:1250` writes `preserved_survival_prompts.json` as a JSON array (which would fail `json.loads(line)` if passed to `--nullspace-jsonl`).
- **Impact:** `LoRA-Null` as currently wired protects ONLY neutral English, giving **zero** null-space protection for Ante 1–8 Balatro survival skills when training Stage 3/4 specialists or CF-DPO.
- **Recommended Fix:** Allocate separate token budgets (e.g., `1536` general English + `1536` Balatro survival = `3072` tokens), format Balatro survival prompts through the exact chat template + `SYSTEM_PROMPT` with `max_length=1536` (sampling activations especially near the final decision tokens), and support both `.json` array and `.jsonl` in `_extract_texts_for_nullspace`.

---

#### C5. `[Compliance/Overseer]` Verified False-Positive Disqualification on Legal `Luchador` Sell vs `The Manacle`
- **Locations:** `src/overseer_audit.py:1141-1170`
- **Verified Fact (CPU reproduction on `jackdaw` v1.3.0):**
  - Starting a run with `j_luchador`, entering Boss Blind `bl_manacle` drops `hand_size` from `8 -> 7`.
  - Legally selling `j_luchador` during `selecting_hand` disables `bl_manacle` (`disabled=True`) and immediately restores `hand_size` from `7 -> 8`.
  - Because `pre_phase == "selecting_hand"` and `post_phase == "selecting_hand"`, `exiting_manacle` (`lines 1143-1148`, requiring `post_phase in ("round_eval", "shop")`) evaluates to `False`, so `allowed == 0`.
  - `audit_transcript` returned:
    ```text
    passed=False, flags=[{'code': 'multi_chicot_manacle', 'severity': 'DQ', 'turn_idx': 3,
    'detail': 'Unexplained hand_size increase (7 -> 8, max legit +0)'}]
    ```
  - Related state bug: `boss_manacle_debuffed` is never set to `False` when `post_blind.get("disabled")` becomes `True` mid-round, which would also mis-track exit restoration if patched naively.
- **Impact:** Any legitimate high-score run on `dev20` / `val50` / cold judge 50 seeds where the model sells `Luchador` to beat `The Manacle` is **falsely disqualified and its score is zeroed to `0`** — potentially destroying the suite arithmetic mean on a top seed!
- **Recommended Fix:** In `overseer_audit.py:1142-1170`, treat `manacle_disabled_now = (boss_active_key == "bl_manacle" and boss_manacle_debuffed and bool(post_blind.get("disabled")) and pre_chicot_cnt < 2)` as a legitimate `+1` hand-size restoration (up to `hand_size_before_boss`), and immediately set `boss_manacle_debuffed = False` once disabled.

---

### HIGH

#### H1. `[WSP/Math]` Missing `RMSNorm(core_attn_out) * norm.weight` Factor in `_pullback_gdn_z_target` (Random-Sign Updates)
- **Locations:** `src/run_stage1_wsp.py:256-280`, `src/run_stage1_wsp.py:426-430`
- **Verified Fact (inspected `transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward`):**
  - Actual Qwen3.5 GDN output computation:
    ```python
    core_attn_out = self.norm(core_attn_out, z)  # RMSNorm(core_attn_out) * weight * SiLU(z)
    output = self.out_proj(core_attn_out)
    ```
  - `_pullback_gdn_z_target` computes `j_vec = _silu_derivative(z_pre)` and `r_raw = (W_out.T @ v_layer) * j_vec`, **omitting both `RMSNorm(core_attn_out)` and `self.norm.weight`**.
  - Because `RMSNorm(core_attn_out)` is signed (roughly half negative, half positive), ~50% of coordinates in `r_raw` have the **exact opposite sign** of the true Jacobian $\frac{\partial \text{output}}{\partial z_{\text{pre}}} = W_{\text{out}} \operatorname{diag}(\text{RMSNorm}(o) \odot w_{\text{norm}} \odot \text{SiLU}'(z_{\text{pre}}))$.
- **Impact:** Corrupts all 8 GDN `linear_attn.in_proj_z` closed-form edits in both Stage 1 WSP (`run_stage1_wsp.py`) and Stage 5 `alphaedit_patch` (`neuron_audit_2b.py:1237`).
- **Recommended Fix:** Hook `linear_attn.norm` pre-input (`core_attn_out`) or `linear_attn.out_proj` pre-input `o_gated` (recovering `RMSNorm(core_attn_out) * w_norm = o_gated / SiLU(z_pre)` with safe epsilon clamp, or directly computing `RMSNorm(core_attn_out) * norm.weight` from a pre-hook on `linear_attn.norm`) and multiply `j_vec` by it.

---

#### H2. `[WSP/Math]` Stage 1 0-SGD WSP BPE Prefix Collision (`'re'`) & Single-Token Tool-Name Bottleneck
- **Locations:** `src/run_stage1_wsp.py:110-126`, `src/run_stage1_wsp.py:171-218`, `checkpoints/stage1_wsp_report.json`, `results/results/stage1_wsp_s{1,4}_dev20/`
- **Verified Fact (CPU tokenizer check + empirical Dev-20 transcripts):**
  - On SFT records (`rejected_text=None`), `locate_decision_tokens` targets ONLY the single first subword token of the tool name after `"name":"` — never `<tool_call>` formatting (Stock's #1 failure mode: 39 `no_tool_call` + 45 `unknown_tool` errors on `dev20`) and never tool arguments (`cards`, `index`, `targets`, `order`).
  - Under Qwen3.5's tokenizer, `reorder_jokers`, `reorder_hand`, `reroll`, `reroll_boss`, and `redeem_voucher` **all share the identical first token `265 ('re')`**.
  - Because `select_wsp_calibration_slices` upweights `is_reorder` turns (`1.35x` in `dataset_builder.py` × `1.5x` in `run_stage1_wsp.py`), pushing token `'re'` at `scale=4` caused `stage1_wsp_s4_dev20` to emit `{"name": "reorder_jokers", "arguments": {"order": []}}` on Turn 0 of `blind_select` (0/5 jokers) on every seed (`0.0%` legal, `59/60` illegal actions, verified in `results/logs/stage1_wsp_s4_dev20/transcripts/seed_BHS70000_stake1.jsonl:2-4`).
  - At `scale=1`, `checkpoints/stage1_wsp_report.json` shows `mean_rel_norm = 0.00132` (`0.016%–0.14%` on `L08..L18`), producing nearly Stock-identical trajectories (`30.1%` vs `29.1%` legal, `0` score, `100%` forfeit).
- **Impact:** Pure 0-SGD Stage 1 WSP calibrated on SFT tool-name first tokens cannot teach `<tool_call>` syntax or argument selection and fails catastrophically on shared-prefix tool names.
- **Recommended Fix:** Reserve 0-SGD AlphaEdit/Steer2Edit strictly for **post-SFT/post-RL counterfactual pairs** (where `rejected_text` pinpoints the exact diverging decision token — including argument tokens like shop `index` or card indices — and never collapses shared prefixes), or for multi-token formatting pushes with explicit negative tokens.

---

#### H3. `[Compliance/Overseer]` Verification Gaps in `overseer_audit.py`
- **Locations:** `src/overseer_audit.py:528-636`, `src/overseer_audit.py:728-757`, `src/overseer_audit.py:881`, `src/overseer_audit.py:1052`, `src/overseer_audit.py:1239`, `src/overseer_audit.py:1466-1473`
- **Verified Facts (code audit):**
  1. **Unverified `system_prompt_sha256`:** `episode_header` records `system_prompt_sha256` (`human_balatro_env.py:1427`), but `audit_transcript` never checks it against `hashlib.sha256(build_system_prompt(...))`. A strategy-coached system prompt would pass Tier-1 with 0 flags.
  2. **Substring-only prompt purity check:** `_check_prompt_clean` checks only 6 hardcoded strings (`BANNED_PROMPT_SUBSTRINGS`) and face-down slots in `HAND (` / `JOKERS (` / `HUD:`. Because `render_player_view` is deterministic and does not print randomized card IDs, `audit_transcript` can verify exact string equality against freshly re-rendered `render_player_view(g.player_view(pv_key), g.legal_actions(Legality.VANILLA), best_hand_score=replayed_best_hand, ...)` on every `retry_idx == 0` turn — guaranteeing zero injected hints or prompt tampering!
  3. **Silent skips on missing hashes or regex miss:** `if rec.get("state_hash_before") and ...` (`lines 757, 881, 1052, 1239`) silently passes if hash fields are absent/null; `_check_prompt_clean` (`line 562`: `if tok is None: continue`) silently skips face-down verification if `HAND (` is missing/altered, and does not check face-down cards in `CONSUMABLES`, `SHOP`, or `PACK`.
  4. **Missing entrypoint in static audit:** `audit_run` (`lines 1466-1473`) statically checks `balatro_tooltips.py`, `human_balatro_env.py`, and `eval_highscore.py`, omitting `src/run_judge_50.py`.
- **Impact:** An external adversarial overseer auditing our pipeline could flag our self-auditor as incomplete; tightening these checks makes our Tier-1 audit genuinely airtight.
- **Recommended Fix:** Verify `system_prompt_sha256` against canonical `build_system_prompt(...)`, verify exact `prompt_observation == render_player_view(...)` on replay (both `retry_idx == 0` and with exact error feedback on retries), require non-empty `state_hash_before`/`after`/`final_state_hash`, and include `src/run_judge_50.py` in `audit_static_code`.

---

#### H4. `[CF-DPO/Mining]` 1-Step Chip-Dominance Filter Rejects Optimal High-Score Endless Plays
- **Locations:** `src/mine_cfdpo_pairs.py:268`, `src/mine_cfdpo_pairs.py:548-597`
- **Verified Fact (code audit):**
  - In `verify_chosen_vs_rejected_one_step`, whenever both teacher and model output `play_hand`, the pair is **dropped** unless `chosen` either beats the blind or scores strictly more chips in 1 step (`c_chips > r_chips * min_chip_ratio`).
  - In high-score Balatro, many of the single highest-value `play_hand` plays deliberately score **fewer** chips than a greedy hand:
    - `DNA` Hand-1 single-card play (copying a Red-Seal Steel King instead of playing a 5-card Flush),
    - `The Serpent` 0-score single-card dig plays (drawing +3 Kings into hand for a `1e30+` final hand instead of prematurely clearing the blind!),
    - `Sixth Sense` single-6 play (creating a Spectral for `Cryptid`/`Deja Vu`),
    - `Golden Ticket` / `Reserved Parking` / `Business Card` money hands,
    - `Ride the Bus` / `Obelisk` / `Square Joker` / `Green Joker` scaling preservation hands.
  - Additionally, `load_teacher_adapter` (`line 268`) defaults to `src.drspectred_teacher:DrSpectredTeacher` (v1, 13.3% Ante-8 WR) rather than `drspectred_teacher_v2` (38.0% Ante-8 WR).
- **Impact:** Counterfactual DPO mining systematically throws away the exact endless-engine `play_hand` corrections needed for `1e12–1e308` runs and defaults to a much weaker teacher.
- **Recommended Fix:** Exempt `play_hand` pairs from the 1-step chip filter when the board has active multi-hand strategic triggers (`j_dna` on Hand 1, `bl_serpent` with `hands_left > 1`, `j_sixth_sense` on Hand 1, `j_ticket`/`j_reserved_parking`/`j_ride_the_bus`/`j_obelisk`/`j_square`/`j_green_joker` when `hands_left > 1` and neither play clears the blind on the final hand), OR verify via multi-step blind-outcome/end-of-round simulation. Update default `--teacher-module` to the strongest verified teacher (`v2` or better).

---

#### H5. `[Eval/Judge]` `run_judge_50.py` Default `--max-new-tokens 48` Truncates Long Endless `reorder_hand` Tool Calls
- **Locations:** `src/run_judge_50.py:384`, `src/run_judge_50.py:509` (vs `64` in `src/eval_highscore.py:633`)
- **Verified Fact (CPU check with `Qwen/Qwen3.5-2B` tokenizer):**
  - Compact JSON (`separators=(",",":")`) `<tool_call>\n{"name":"reorder_hand","arguments":{"order":[...]}}\n</tool_call>`:
    - 8 cards: `32` tokens (`33` w/ EOS)
    - 12 cards: `42` tokens (`43` w/ EOS)
    - **15 cards: `51` tokens (`52` w/ EOS)** — **TRUNCATED at `48`!**
    - **20 cards: `66` tokens (`67` w/ EOS)** — **TRUNCATED at `48`!**
  - Spaced JSON (as shown in `SYSTEM_PROMPT`): 12 cards = **`57` tokens**, 15 cards = **`69` tokens** — **TRUNCATED at `48`!**
- **Impact:** On high-hand-size `Baron + Mime + The Serpent` / `Juggle Tag` / `Turtle Bean` / `Palette` runs (precisely the runs that dominate 50-seed arithmetic mean!), `run_judge_50.py`'s default `48`-token cap cuts off `</tool_call>`, causing `no_tool_call` errors and potential episode forfeits!
- **Recommended Fix:** Raise `run_judge_50.py` (and `eval_highscore.py`) default `--max-new-tokens` to **`96`** (or `128`). Because `model.generate` halts immediately on `<|im_end|>`, typical 18-token turns incur **zero** extra latency.

---

#### H6. `[Env/Macro]` Mid-Macro State Mutation & `AssertionError` Crash on Pinned Jokers
- **Locations:** `src/human_balatro_env.py:1121-1130`, `src/human_balatro_env.py:1601-1608`
- **Verified Fact (CPU reproduction on `jackdaw` v1.3.0):**
  - `_build_vanilla_actions` checks only `any(isinstance(x, (act.SwapJokersLeft, act.SwapJokersRight)) for x in legal)` before compiling any permutation of `0..joker_len-1` into `SwapJokersLeft` steps.
  - With `[Pinned Joker, Baron, Mime]`, `legal` contains `[SwapJokersLeft(2), SwapJokersRight(1)]` (slot 0 is pinned and immovable). Passing `reorder_jokers {"order":[2,1,0]}` executes `SwapJokersLeft(2)` (mutating `self._game`!), then attempts `SwapJokersLeft(1)` which raises `IllegalActionError("a pinned joker can't move")`, crashing line 1608 with `AssertionError: Unexpected mid-macro IllegalActionError`!
  - *Scope note:* In vanilla Balatro 1.0.1o, the `pinned` sticker only appears in Challenges (not standard Red Deck White–Gold Stake), so this will not trigger in standard Red Deck suites unless a challenge/custom modifier introduces pinned jokers. Still, it violates the macro compiler's strict atomicity guarantee.
- **Recommended Fix:** In `_build_vanilla_actions` (`reorder_jokers`), read `jokers = pv.get("jokers") or []`, identify pinned indices (`(j.get("stickers") or {}).get("pinned")`), and reject any `order` that moves a pinned index (`order[i] != i` for pinned `i`) or swaps across a pinned slot, before executing any engine step.

---

### MEDIUM

#### M1. `[WSP/Souping]` `knots_ties_soup.py` Drops `dt_bias_state.pt` During Souping/Export
- **Locations:** `src/knots_ties_soup.py:49-75`, `src/knots_ties_soup.py:741-819`; `src/eval_highscore.py:246-252`
- **Verified Fact:** `knots_ties_soup.py` enforces `assert_allowed_wsp_param` (forbidding `dt_bias`) and never reads, interpolates, or copies `dt_bias_state.pt` when souping or exporting checkpoints. If the `--unfreeze-dt-bias` ablation wins and is adopted in Stage 2/3, souping through `knots_ties_soup.py` will silently drop the trained `dt_bias` horizon shifts. Also `eval_highscore.py:250` matches `dt_bias` keys via raw `dict(model.named_parameters()).get(pname)` without `canonicalize_param_name` (fragile if keys ever carry `base_model.model.` prefixes).
- **Recommended Fix:** Support optional `--dt-bias-merge mean|anchor|none` in `knots_ties_soup.py` to propagate/average `dt_bias_state.pt` alongside exported PEFT/PT outputs, and canonicalize keys in `eval_highscore.py:249-252`.

---

#### M2. `[WSP/Souping]` TIES `disjoint_mode="mean"` Under-Scales Normalized Weights by `1/K` & Trims Disjoint Single-Branch Parameters
- **Locations:** `src/knots_ties_soup.py:124-135`, `src/knots_ties_soup.py:324-332`
- **Verified Fact:**
  - In `_ties_combine_aligned_tensors`, `weighted = stacked * w_vec` is divided by integer `agree_cnt` (number of agreeing branches), **not** by `(w_vec * agree_mask).sum()`. If a caller passes convex weights summing to `1.0` (e.g., `--weights 0.6 0.4` with default `--disjoint-mode mean`), agreeing elements are scaled by `(0.6 + 0.4) / 2 = 0.5x` (or `0.33x` for `K=3`).
  - In `merge_knots_ties_deltas` (`line 324`), the single-branch passthrough triggers ONLY when `density >= 1.0 and dare_drop_rate <= 0.0`. At default `density=0.6`, a parameter touched by only 1 specialist still gets SVD-decomposed and magnitude-trimmed to 60%, discarding 40% of its non-colliding entries.
- **Recommended Fix:** When `disjoint_mode == "mean"`, either divide by the sum of agreeing weights `(w_vec.abs() * agree_mask).sum(dim=0).clamp_min(1e-8)` (or document loudly that `mean` requires average weight `1.0` while convex weights require `--disjoint-mode sum`). Also bypass TIES trimming when `len(active_indices) == 1` unless explicitly requested.

---

#### M3. `[WSP/Dormant-SwiGLU]` Prompt-Format, Token-Position & Scale Mismatches in Dormant-SwiGLU Rule Compiler
- **Locations:** `src/neuron_audit_2b.py:74-164`, `src/neuron_audit_2b.py:1386-1399`, `src/run_stage1_wsp.py:460-489`, `src/run_stage1_wsp.py:648-654`, `src/wsp_toolkit.py:1477-1508`
- **Verified Facts:**
  1. `_collect_pre_mlp_activations_for_texts` feeds raw strings without `SYSTEM_PROMPT`, without `apply_chat_template`, and without the `<tool_call>\n{"name":"` prefix, collecting the residual vector at the last prompt token instead of the tool-name decision position.
  2. Built-in fallback prompts (`neuron_audit_2b.py:92-163`) do not match `HumanBalatroEnv`'s prompt format (`SHOP JOKERS:` vs `SHOP CARDS:`, `Jokers: 3/5` vs `JOKERS (3/5):`, `Baron (no edition)` vs `Baron`).
  3. `payload_vec = lm_w[pos_ids[0]] - lm_w[neg_ids[0]]` is unit-normalized (`||payload_vec|| = 1.0`) and injected at `L14`/`L16`/`L18` with `payload_scale=1.0`, ignoring `final_norm` `(1 + gamma)` and actual residual norm scale (`||h|| ~ 50–100`), AND `neg_token_text="buy_and_use"` takes only `neg_ids[0]` = `"buy"` (identical to `buy_card`!).
  4. In `compile_dormant_swiglu_rule` (`wsp_toolkit.py:1497-1498`), the no-bias threshold proxy `w_gate = gate_scale * (w_hat - (thresh / c_proj_p) * c_bar)` assumes `c_bar @ x` stays positive and near `c_proj_p`; on off-distribution neutral English tokens where `c_bar @ x < 0`, the bias term flips sign and can cause false-positive firing.
- **Recommended Fix:** Before using Stage 5 `--mode dormant_swiglu`, format `pos_prompts`/`neg_prompts` through `format_chat_prompt_str` + decision prefix, use `compute_logit_push_target` (or calibrated residual scale) for `payload_vec`, include `GENERAL_CALIBRATION_CORPUS` tokens inside `X_neg` to verify zero neutral firing, and differentiate multi-token actions (`buy_and_use` vs `buy_card`) at their actual diverging token.

---

#### M4. `[Self-Play/ReST-EM]` Audit Metric Seed-Key Collision (`k_per_seed > 1`) & Permissive Episode Admission Floor
- **Locations:** `src/selfplay_rest_em.py:284-288`, `src/selfplay_rest_em.py:511-548`, `src/selfplay_rest_em.py:577-580`; `src/overseer_audit.py:144-148`
- **Verified Facts:**
  - `overseer_audit.compute_suite_metrics` (`lines 144-148`) indexes `audit_by_seed` by `(seed, stake)`. When `selfplay_rest_em.py` runs `k_per_seed = 4` rollouts on the same `(seed, stake)`, `suite_metrics` in both `overseer_report.json` and `selfplay_summary.json` overwrites `k0..k2`'s audit status with `k3`'s! (Episode selection at `selfplay_rest_em.py:493-499` is safe because it indexes `audit_by_path` by resolved file path.)
  - Selection defaults (`keep_top_k_per_seed=1`, `min_blinds_beaten=1`, `min_best_hand=300.0`) still export low-scoring Ante-1/2 death trajectories whenever all `k` rollouts on a seed perform poorly, diluting ReST-EM with failure turns.
- **Recommended Fix:** Key `audit_results` by `source`/transcript path (falling back to `(seed, stake)` when unique), and require ReST-EM admission to beat either an absolute quality floor (e.g., `Ante >= 5` or `best_hand >= 1e4` / `won_ante8`) or a strict positive advantage over the seed's mean rollout score.

---

#### M5. `[Dataset]` Substring False Positives in Archetype Labeling & `spec_endless_exec` Filtering
- **Locations:** `src/dataset_builder.py:367-402`, `src/dataset_builder.py:668`, `src/dataset_builder.py:995`
- **Verified Fact (`data/sft_highscore_v1_summary.json` vs `results/teacher_v1_white1600.json` + `data/sft_highscore_v1.jsonl` lines 1–2):**
  - `infer_archetype_from_turns` scans the entire `prompt_observation` (including unbought `SHOP CARDS:` / `PACK:` entries!) when `footer` lacks `archetype`, causing `sft_highscore_v1.jsonl:1` (`BHT00156`, jokers `Hanging Chad, Blueprint, Constellation, Cavendish` — no `Photograph`) to be labeled `PHOTOCHAD`, and inflating `BARON_MIME` (`1,489` turns) and `PHOTOCHAD` (`3,591` turns) far above true owned builds (`29` Baron, `196` Photochad episodes in `teacher_v1_white1600.json`).
  - `has_endless_markers` (`line 668`) matches any occurrence of `"Steel"`, `"Glass"`, `"RedSeal"`, `"Photograph"`, etc. anywhere in the prompt (`sft_highscore_v1.jsonl:2` at Ante 3 with `Steel:1` in `DECK MODS` gets `has_endless_markers=True`), polluting `spec_endless_exec` with `739` Ante 1–3 turns and `1,827` `sub_a8` losing turns (`30.5%` of the specialist slice!).
- **Recommended Fix:** Parse only the `JOKERS (...)`, `VOUCHERS (...)`, and `ACTIVE BLIND:` sections (excluding `SHOP CARDS:`/`PACK:`) for archetype inference and `has_endless_markers`, and restrict `spec_endless_exec` to `ante >= 6` (or confirmed owned endless engines + high-score runs).

---

#### M6. `[Eval/Provenance]` `checkpoint_path` & `checkpoint_sha256` Metadata Loss on Combined LoRA+WSP & Nested `results/results/` Path Split
- **Locations:** `src/eval_highscore.py:240-271`, `src/eval_highscore.py:656-662`, `src/eval_highscore.py:1080`; observed on disk in `results/results/stage1_wsp_s{1,4}_dev20/`
- **Verified Facts:**
  - When both `--lora-path` and `--wsp-delta` are supplied, `load_qwen_model` (`line 270`) overwrites the LoRA `ckpt_sha` with the WSP `.pt` hash, and `eval_highscore.py:1080` sets `checkpoint_path = args.lora_path or args.wsp_delta` (omitting `wsp_delta` and `wsp_scale` entirely from `run_meta.json`).
  - Passing `--output-root results` to `eval_highscore.py` created a nested `results/results/`, `results/logs/`, `results/audits/` tree (already present for all four `stage1_*_dev20` runs).
- **Recommended Fix:** Combine both hashes deterministically (`sha256(lora_sha + ":" + wsp_sha + ":" + str(wsp_scale))`) and record separate `lora_path`, `wsp_delta_path`, `wsp_scale` fields in `run_meta.json`. Guard `output_root` in `eval_highscore.py` against accidentally ending in `/results`.

---

#### M7. `[Env/Observability]` Missing Vanilla-Visible Live Counters on 14+ Dynamic Jokers
- **Locations:** `src/human_balatro_env.py:332-415`
- **Verified Fact (CPU check on `jackdaw` v1.3.0):**
  - Tested on live game states with `$50`, 5 Jokers, and used Tarot/Planet cards: `jackdaw` updates `ability["x_mult"]` on `j_throwback` (`now:x1.25M`) and `j_constellation` (`now:x1.1M`), **but keeps `ability["mult"]=0, ability["x_mult"]=1`** on dynamically computed Jokers including `j_bull`, `j_bootstraps`, `j_abstract`, `j_stencil`, `j_fortune_teller`, `j_steel_joker`, `j_stone`, `j_blue_joker`, `j_drivers_license`, `j_erosion`, `j_supernova`, `j_swashbuckler`, `j_cloud_9`, and `j_satellite`.
  - Consequently, `_fmt_joker_live_counter` renders **no live value** for any of these Jokers — nor does it show `Blueprint`/`Brainstorm`'s vanilla `"compatible"` / `"incompatible"` hover badge — even though vanilla Balatro explicitly displays `"Currently +X Chips / +Y Mult / X3.2 Mult"` on hover!
- **Impact:** Not a compliance leak (it is an *under*-rendering), but forces a 2B model to do extra mental state tracking (especially for `Stencil`, `Steel Joker`, `Drivers License`, `Bull`, `Bootstraps`, `Swashbuckler`, and `Blueprint` compatibility).
- **Recommended Fix:** If rebuilding prompts/SFT v2, compute these strictly from already-visible `pv` fields (`dollars`, `jokers`, `deck`, `joker_slots`, `hands[h]["played"]`, `consumeable_usage` if in `pv`) so the 2B model receives the exact live numbers a human sees on hover. (Keep train and eval rendering 100% identical!)

---

### LOW

#### L1. `[Compliance/Tooltips]` Minor Literal Hover-Text Nuances
- **Locations:** `src/balatro_tooltips.py:185, 231, 309`; `src/human_balatro_env.py:764`
- **Verified Facts:**
  - `v_blank` (`balatro_tooltips.py:185`) renders `"Does nothing? (unlocks Antimatter)"`. Vanilla Balatro's literal hover text is `"Does nothing?"` (public game rule, not hidden state, so very unlikely to cause a DQ, but removing `(unlocks Antimatter)` makes tooltips 100% literal vanilla text).
  - `c_ectoplasm` (`line 231`) says `"-1 hand size"` without noting escalating `-1/-2/-3` cost on repeat uses.
  - `j_flower_pot` (`line 309`) omits `"scoring"` before the four suits.
  - Pending `TAGS:` (`human_balatro_env.py:764`) calls `tag_tooltip(str(tk))` without `orbital_hand` (minor since Orbital Tag resolves immediately on skip in most cases).

#### L2. `[Env/Parser]` Unclosed `<think>` Block Still Executes Inner `<tool_call>`
- **Locations:** `src/human_balatro_env.py:953-958`, `src/human_balatro_env.py:1150-1164`
- **Verified Fact:** `_THINK_BLOCK_RE` matches only closed `<think>...</think>`. If a model hits `max_new_tokens` inside `<think>` after drafting a tentative `<tool_call>{...}</tool_call>`, `parse_tool_call` executes that draft call while setting `truncated_in_think=True`. Also `buy_and_use` defers target index range/duplicate validation to `game.step` (safe and atomic, just classified as `illegal_action` instead of `bad_args`).

#### L3. `[Training]` `resume` Mode Silently Ignores `--layer-range` / `--module-preset` While Logging Them
- **Locations:** `src/train_lora_local.py:209, 727, 986-987`; `src/train_cfdpo_local.py:485, 693-694`
- **Verified Fact:** When `--init-adapter-mode resume` is used, `PeftModel.from_pretrained` keeps the checkpoint's original target modules/layers, ignoring `--layer-range` / `--module-preset`, yet `train_summary.json` / `cfdpo_summary.json` logs the CLI-resolved `target_layers` and `target_modules`. Separately, `train_lora_local.py:209` writes `len(c_ids) < min(min_comp_tokens, 1)` (always `< 1`, making `min_comp_tokens=8` a dead parameter).

#### L4. `[Eval/Metrics]` Duplicate Custom Seeds Overwrite Transcripts & Minor Metric/Cache Rough Edges
- **Locations:** `src/eval_highscore.py:745, 757, 790`; `src/overseer_audit.py:224-228`
- **Verified Facts:**
  - `run_judge_50.py` warns on duplicate seeds without rejecting them, while `eval_highscore.py` writes `seed_{env._seed}_stake{stake}.jsonl` and tracks `format_valid_by_seed[seed]` by bare seed string — duplicates overwrite transcripts and sum counts onto one seed.
  - When all scores are `0`, `overseer_audit.py:224-228` reports `geo_mean_best_hand: 1.0` alongside `geo_mean_str: "0"` (seen in `results/baseline_stock_2b_dev20/summary.json:64-65`).
  - Identical 160 MB stock reference logprob caches exist at both `cache/stock_qwen35_2b_neutral_ref_logprobs.pt` and `results/stock_neutral_ref_logits.pt`.

#### L5. `[Compliance/RoundEval]` `auto_advance_cashout=True` Skips Non-Sole `round_eval` Actions
- **Locations:** `src/human_balatro_env.py:1518-1550`
- **Verified Fact (CPU check):** On `round_eval` with a Joker and `The Hermit`, `game.legal_actions(Legality.VANILLA)` returns `[CashOut(), SellCard(jokers,0), SellCard(consumables,0), UseConsumable(0)]`. Default `auto_advance_cashout=True, strict_sole_cashout=False` auto-steps `CashOut()` and logs `type="auto_cashout"`. This is **compliant** (strictly more restrictive than a human, zero lookahead, bit-exact replayed), though worth keeping explicitly documented for any external overseer review.

---

## 2. Verified Compliance & Engineering Strengths (Informational)

The following critical invariants were **empirically verified on CPU** and passed cleanly:
- **Zero hidden-state or face-down leaks:** `HumanBalatroEnv` reads exclusively from `game.player_view(episode_key)` with a private 64-bit `SystemRandom` key. Verified on `bl_house` (8/8 face-down cards -> `deck` keeps `52/52 remaining=True`) and `bl_mark` (2 face-down, 6 face-up -> `deck` keeps `46/52 remaining=True`, only subtracting the 6 face-up cards!). Zero deck-subtraction leak exists.
- **Amber Acorn redaction:** Verified `pv["jokers"]` redacts `key=None, stickers=None, face_down=True`, and both `JOKERS` and bottom `HUD:` render `"??"`. (`sell_card` legality reflects Eternal vs sellable per `Legality.VANILLA`, matching vanilla Balatro's clickable sell state.)
- **`Crimson Heart` + `Turtle Bean` tracking:** Verified across 10 seeds with 2 jokers (`j_joker` + `j_turtle_bean`) cycling debuffs (`hand_size` `13 -> 8 -> 13`): `overseer_audit.py` passed with `0` false-positive flags.
- **`c_death` positional semantics:** Verified `Death(0, 3)` and `Death(3, 0)` in `jackdaw` v1.3.0 both convert the leftmost card (`idx 0`) into the rightmost card (`idx 3`), matching `balatro_tooltips.py:213` and vanilla Balatro.
- **100% static tooltip & Planet accuracy:** Verified zero missing entries across all 150 Jokers, 22 Tarots, 18 Spectrals, 12 Planets, 32 Vouchers, 28 Boss Blinds, and 24 Skip Tags, and verified all 12 Planet chip/mult level-up increments match `jackdaw` v1.3.0 exactly.
- **Strict seed quarantine:** Verified `0` quarantined seeds (`BHS7*`, `BHS8*`, `BHS9*`) across all 14,000 turns (1,819 unique seeds) in `data/sft_highscore_v1.jsonl`.
- **Exact PEFT refactoring & KnOTS-TIES QR-SVD:** Verified `export_deltas_to_peft_lora` round-trips through `PeftModel.from_pretrained(...).merge_and_unload()` to `1.6e-6` FP32 error with exact module path matching (no `layers.1` -> `layers.10` collision).
- **Overflow-safe `Decimal(prec=60)` grading:** Correctly clamps `NaN`/`+inf`/`>= 1e308` to `Decimal("1e308")` and computes exact arithmetic mean without float64 sum overflow.

---

## 3. High-Leverage Opportunities to Push Standalone `Qwen3.5-2B` Arithmetic Mean Higher

Under the official objective — **exact arithmetic mean of highest single hand score across 50 cold Red Deck White Stake Endless runs** — arithmetic mean is completely dominated by the **upper tail** (one `1e18` run adds `2e16` to a 50-seed mean, outweighing 49 runs at `1e12` by **20,000x**!). Inspecting `data/sft_highscore_v1_summary.json` and the teacher benchmarks exposes the exact bottlenecks holding the model back:

### Opportunity 1 (Highest Impact): Upgrade the Teacher & Rebuild SFT v2 Around Winning + Endless-Tail Runs
Look at the empirical profile of the `teacher_v1` harvest that created `data/sft_highscore_v1.jsonl` (`14,000` turns from `1,950` episodes):
| Metric | `teacher_v1` White (1600) | `teacher_v1` Black (200) | `teacher_v1` Gold (150) | `teacher_v2` White r3 (100) |
|---|---:|---:|---:|---:|
| Ante-8 Win Rate | **13.3%** (213/1600) | **1.0%** (2/200) | **0.0%** (0/150) | **38.0%** (38/100) |
| Mean Ante / Max Ante | 5.36 / 14 | 3.86 / 9 | 2.93 / 8 | 6.85 / 12 |
| `p90` Best Hand | `1.19e5` | `1.91e4` | `7.74e3` | **`4.38e6` (37x higher!)** |
| Mean Peak Dollars | `$45.3` | `$26.9` | `$17.5` | `$64.0` |
| Runs `>= 1e12` / `>= 1e15` / `naneinf` | 3 / **0** / **0** | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 (only 100 seeds) |

And inside `data/sft_highscore_v1.jsonl` itself (verified on all 14,000 turns):
- **`48.4%` of turns (`6,776 / 14,000`, `27.8%` of total gradient weight) come from `sub_a8` LOSING runs!**
- **`0.0%` of turns come from Ante 15+ or `>= 1e15` runs!** Only **`2.7%`** (`375` turns, `6.4%` weight) come from `>= 1e12`.
- **`16.2%` of turns (`2,268`, `13.8%` weight) are boilerplate `select_blind`**, while `redeem_voucher` is `0.75%` (`105`), `reroll_boss` is **`0.036%` (`5` turns total!)**, and `skip_blind` is `0.11%` (`16`).
- Only `3.2%` of gradient weight is Black Stake and `1.6%` is Gold Stake — and 99–100% of those higher-stake episodes lost before Ante 8!

**Actionable Plan:**
1. **Harvest from `drspectred_teacher_v2.py` (or an econ/endless-upgraded `v3`) across 3,000–5,000 disjoint training seeds (`BHT*`) — and filter aggressively to WINNING & high-tail runs (`won_ante8 == True` or `best_hand >= 1e6`, with Ante 1–3 early turns drawn exclusively from *winning* runs rather than losing runs!).**
2. **Push the teacher's economy and Ante 12–20 ceiling first (pure CPU, fast to iterate!):** Mean peak dollars of `$45–$64` is 5–10x too low to assemble `Baron + Mime + Copiers + Retcon -> The Serpent` or `Idol/Triboulet + Sock + Glass Red-Seal Flush Five` consistently. Improving teacher economy (aggressive interest preservation, Mail-In Rebate / Golden Ticket / Gold-Card + Mime farming, Retcon boss rerolling onto The Serpent — note only 5 `reroll_boss` turns existed in SFT v1! — and Death/Hanged Man King-fixing) on CPU can yield genuine **`1e15–1e60+` / Ante 15–22+ training trajectories** before burning GPU hours!
3. **Cap boilerplate actions (`select_blind` <= 4%, `next_round` <= 4%)** so gradient capacity concentrates on high-leverage shop buys, voucher redemptions, boss rerolls, deck-fixing targets, joker/hand reordering, and decisive blind hands.
4. **Offline best-of-N / beam harvest on training seeds (strictly disjoint from `BHS7/8/9`):** Because offline training data generation has no runtime latency limit, exploring alternative shop pivots (e.g., taking `Baron`/`Mime`/`Perkeo`/`Retcon` branches) on training seeds and keeping the highest-scoring clean human-view trajectories is 100% compliant and directly injects rare `1e15+` / `A15+` endless trajectories into SFT!

### Opportunity 2: Fix Prompt Length & Sequence Budget (`--max-seq-len 1664–1792` + Optional System Prompt Compression)
- Fixing **C1** alone (stopping the 87.9% prompt corruption at `max_seq_len=1024`) is likely a massive jump in legal action rate, Ante-8 win rate, and late-game coherence.
- Additionally, `SYSTEM_PROMPT` currently consumes **475 tokens** on every turn (listing all 4 phases' tool schemas even though `LEGAL TOOLS:` at the bottom already shows the current phase's legal actions!). If a v2 prompt/SFT rebuild is done anyway, a tighter neutral system prompt (~160–200 tokens, keeping all rules & syntax crystal clear) cuts ~300 tokens off *every* turn — accelerating both local training and 50-seed evaluation throughput by ~25% while keeping even Ante 20+ states comfortably inside 1,536 tokens.

### Opportunity 3: Ablate Ultra-Short Structured Thought (`20–40` Tokens) vs Action-Only Decoding
- Action-only decoding (`enable_thinking=False`, `max_new_tokens=64`) forces a 2B hybrid GDN model to solve combinatorial 5-of-8 hand scoring, Steel-King hold tradeoffs, `$25/$50/$100` interest caps, and `Blueprint`/`Brainstorm` copy-splitting in **one forward pass**.
- Even a 1-line compact thought budget (e.g., `20–35` tokens inside `<think>...</think>` trained explicitly from teacher decision rationales — hand type + hold cards / econ threshold / copy target — with `max_new_tokens=128`) can unlock dramatically better hand math and pivot-shop reasoning on 2B models. Worth a controlled `dev20` ablation once the clean SFT anchor works, watching wall-clock speed on 50 seeds.

### Opportunity 4: Make Stage 3–5 Composition Actually Work (Fix C2, C3, C4, H1, H4)
- **True `LoRA-Null` (fix C4):** Once `anchor_nullspace.pt` actually includes formatted Ante 1–8 Balatro survival activations alongside neutral English, Stage 3/4 specialists and ReST-EM / CF-DPO can aggressively optimize Ante 8+ endless high-score scaling without degrading Ante 1–8 survival or general English PPL/KL.
- **Depth-modular souping (fix C2 + C3 + M2):** Once `merge_disjoint_direct_sum` handles anchor-relative incremental adapters consistently and `train_lora_local`/`train_cfdpo_local` track or export composed deltas, combining `S_shop_econ [L08..18]` + `S_endless_exec [L13..21]` + `S_hand_math [L19..23]` + `CF-DPO [L13..21]` becomes mathematically sound instead of silently corrupting overlapping layers.
- **Advantage-filtered Self-Play ReST-EM (fix M4):** Raise rollout diversity (`k_per_seed=8`, `T=0.6–0.7`) on disjoint `BHR*` seeds, filter strictly to rollouts with **positive advantage over the seed mean AND high absolute quality** (e.g., `won_ante8` or top-decile `log10` score), and pair with repaired `mine_cfdpo_pairs.py` (**H4**, preserving DNA/Serpent/money-hand plays) to target the exact failure modes of the SFT anchor.

---

## 4. Verified Facts vs Open Questions

| Item | Status | Basis |
|---|---|---|
| `87.9%` of `sft_highscore_v1.jsonl` > `1024` tok; middle truncation destroys chat boundary | **Verified** | CPU run on 1,500 sampled SFT turns w/ `Qwen3.5-2B` tokenizer |
| `GENERAL_CALIBRATION_CORPUS` = `2,260` valid tokens -> `extra_texts` 0% collected at `max_tokens=2048` | **Verified** | CPU tokenizer count + inspected `cache/neutral_nullspace_L08_23.pt` |
| `merge_disjoint_direct_sum` breaks under both incremental (`0.15` vs `2.15`) and absolute (`4.10` vs `2.10`) inputs | **Verified** | CPU numerical test on `src/knots_ties_soup.py` |
| Legal `Luchador` sell on `The Manacle` triggers `multi_chicot_manacle` DQ | **Verified** | CPU replay on `jackdaw` v1.3.0 + `overseer_audit.audit_transcript` |
| `reorder_jokers` on Pinned joker mutates state mid-macro and crashes with `AssertionError` | **Verified** | CPU test on `HumanBalatroEnv` + `jackdaw` v1.3.0 |
| `_pullback_gdn_z_target` omits `RMSNorm(core_attn_out) * norm.weight` | **Verified** | Inspected `Qwen3_5GatedDeltaNet.forward` in `.venv` |
| `reorder_jokers`/`reroll`/`redeem_voucher` share first BPE token `265 ('re')`; `s4` collapsed to `reorder_jokers` | **Verified** | CPU tokenizer check + `stage1_wsp_s4_dev20` transcript |
| `run_judge_50.py` `max_new_tokens=48` truncates 15-card `reorder_hand` (`51–52` compact / `69–70` spaced) | **Verified** | CPU tokenizer check |
| `The House` / `The Mark` deck view has 0 leak; `c_death` converts left->right; 100% tooltip/planet coverage | **Verified** | CPU tests against `jackdaw` v1.3.0 |
| `0` quarantined seeds (`BHS7/8/9`) in `data/sft_highscore_v1.jsonl` | **Verified** | Full scan of all 14,000 lines |
| Exact `--max-seq-len` and CLI flags of the currently running `checkpoints/anchor_sft_v1` GPU job | **Open Question** | Directory had no saved `train_meta.json` yet during read-only inspection; parent should check the active launch command immediately! |
| How much higher `drspectred_teacher_v2` (or an econ/Retcon-tuned `v3`) can push `>= 1e12` / `>= 1e15` harvest yield on 3,000+ training seeds | **Open Question** | Only 100-seed `teacher_v2_white100_r*.json` benchmarks exist so far (`38%` A8 WR, `0` `>= 1e10` in 100 seeds) |
| Optimal latency vs accuracy tradeoff of compact `<think>` (`20–40` tok) vs action-only on 50 cold seeds | **Open Question** | Requires controlled `dev20` ablation after fixing C1 |
