# Gemini Transcript 21: Qwen 4 Balatro Field Manual

- **Date:** 2026-12-20
- **Conversation ID:** `<CONV_ID>`
- **Track:** `docs`
- **Source size:** 273.2 KB (raw JSONL) -> 2 user turns, 8 assistant messages, 68 tool calls
- **Sanitization Status:** HELIUM_REVIEWED

---

## User (2026-12-20T16:11:21Z)

Based on all of the recent mechinterp work we've done, what should our updated field manual look like for making Qwen 4 35B good at Balatro look like? (We've never done it on Qwen 4, only Qwen 3.6)
Assume we want to get Qwen 4 35B to be good at Balatro as fast as possible, ideally in under an hour on a G4. What should we do? We should use RL, SFT, and WSP (and any other learning methods, but it has to be LLM native, no hybrids or programmatic systems, needs to be general learning for Balatro) and can allocate compute freely between them (WSP probably requires almost no compute, but may require time).

Read through our recent chats as long as you need.

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:11:21Z)

- `update_focus(focus="Surveying Observatory, notes, and recent chats")`
- `read_file(Path="<USER_HOME>\\.gemini\\antigravity\\builtin\\skills\\conversations\\SKILL.md")`
- `read_file(Path="<NOTES_DIR>\\STATE.md")`
- `read_file(Path="<USER_HOME>\\OneDrive\\Desktop\\[LAB_NAME]\\RESOURCES.md")`
- `read_file(Path="<USER_HOME>\\.gemini\\config\\skills\\qwen35-small-lm-training\\SKILL.md")`
- `read_file(Path="[REDACTED_LOCAL_NOTES]")`
- `run_command(CommandLine="Write-Output '=== OBSERVATORY ==='; Get-ChildItem -Path \"<USER_HOME>\\OneDrive\\Desktop\\AI\\Rooms\\Gemini 4 N..., WaitMsBeforeAsync=8000, toolSummary="List notes and recent conversations")`

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:11:39Z)

- `update_focus(focus="Reading existing manuals and listing recent chats")`
- `read_file(Path="<NOTES_DIR>\\notes\\wsp-guess-and-check-field-manual...)`
- `read_file(Path="<NOTES_DIR>\\notes\\qwen-balatro-master-playbook.md")`
- `read_file(Path="<NOTES_DIR>\\reports\\2026-12-15-qwen35-2b-3stage-0s...)`
- `run_command(CommandLine="$headers = @{ 'Content-Type' = 'application/json'; 'Connect-Protocol-Version' = '1'; 'x-antigravity-csrf-token' = $e..., WaitMsBeforeAsync=8000, toolSummary="List recent Antigravity conversations")`
- `run_command(CommandLine="Write-Output '=== HEAVENSPACE TOP ==='; Get-ChildItem -Path \"<USER_HOME>\\OneDrive\\Desktop\\[LAB_NAME]\..., WaitMsBeforeAsync=8000, toolSummary="List Heavenspace and Observatory files")`
- `search_web(query="\"Qwen 4\" OR \"Qwen4\" 35B architecture MoE release 2026")`

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:12:12Z)

- `update_steps(steps=[{"status":"in_progress","title":"Survey recent chats and artifacts"},{"status":"pending","title":"Read Qwen3.6 Balat...)`
- `update_focus(focus="Inventorying recent chat transcripts and artifacts")`
- `run_command(CommandLine="python -c \"\nimport os, json, glob\n\nbrain_root = r'<USER_HOME>\\.gemini\\antigravity\\brain'\ncids = [\n    ..., WaitMsBeforeAsync=8000, toolSummary="Inspect transcript sizes and artifacts")`
- `search_web(query="\"Qwen/Qwen4-35B-A3B\" OR \"Qwen4-35B-A3B\" config.json hidden_size num_experts QSA PLE")`
- `search_web(query="\"Google Colab\" \"G4\" GPU RTX PRO 6000 VRAM specs 2026")`

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:13:23Z)

- `update_focus(focus="Reading recent Balatro and RL/SFT/WSP transcripts")`
- `read_file(EndLine=200, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `read_file(EndLine=200, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `read_file(EndLine=200, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `read_file(EndLine=200, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `read_file(EndLine=200, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `read_file(EndLine=200, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `search_web(query="\"Qwen4-35B-A3B\" VRAM BF16 FP8 \"PLE\" OR \"Per-Layer\" size GB vLLM finetuning LoRA")`

## Assistant [gemini-4-neon-xhigh] (2026-12-20T16:13:45Z)

I surveyed our Observatory playbooks, `[LAB_NAME]` notes, and the recent conversation list, and found the active `Qwen3.6-35B-A3B` Balatro speedrun (`079c5ba6`), the 2B guess-and-check run (`0360986e`), and several Dec 15–20 mechinterp and RL/SFT/WSP chats. Next, I am reading through those transcripts and workspace logs in detail (with three parallel research subagents covering the long histories) while checking `Qwen4-35B-A3B` and Colab G4 specifics.

<details><summary>Tool calls (11)</summary>

- `update_steps(steps=[{"status":"done","title":"Survey recent chats and artifacts"},{"status":"in_progress","title":"Read Qwen3.6 Balatro ...)`
- `update_focus(focus="Reading recent Balatro, RL/SFT/WSP, and mechinterp transcripts")`
- `read_file(EndLine=44, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=18)`
- `read_file(EndLine=27, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=16)`
- `read_file(EndLine=100, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `read_file(EndLine=100, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `read_file(EndLine=100, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=1)`
- `run_command(CommandLine="Write-Output '=== SCRATCH TOP ==='; Get-ChildItem \"<USER_HOME>\\.gemini\\antigravity\\scratch\" | Sort-Object ..., WaitMsBeforeAsync=8000, toolSummary="List scratch projects and Qwen3.6 src files")`
- `invoke_subagent(Prompt="Please study our complete Qwen3.6-35B-A3B Balatro WSP speedrun history and summarize all key empirical findings, bre..., Role="Qwen3.6 35B Speedrun Historian", TypeName="research")`
- `invoke_subagent(Prompt="Please study our Balatro 2B Guess-and-Check WSP experiment (`0360986e`) and the 1-hour L4 speedrun challenge (`870aa..., Role="2B Guess-and-Check Historian", TypeName="research")`
- `invoke_subagent(Prompt="Please survey our recent mechanistic interpretability, training-method, and literature review conversations (Dec 15–..., Role="Recent Mechinterp Literature Synthesizer", TypeName="research")`

</details>

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:14:33Z)

- `update_focus(focus="Reading Cycle 130-147 logs, WSP Field Guidebook, and Qwen4 architecture")`
- `read_file(EndLine=44, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=31)`
- `read_file(EndLine=800, Path="<USER_HOME>\\.gemini\\antigravity\\scratch\\weight-space programming experiments\\balatro_2b_highscore\\results..., StartLine=1)`
- `read_file(EndLine=5650, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=5150)`
- `run_command(CommandLine="$proj = \"<USER_HOME>\\.gemini\\antigravity\\scratch\\wsp_qwen36_35b_ante8\"\nGet-ChildItem \"$proj\\logs\\done..., WaitMsBeforeAsync=8000, toolSummary="List latest Qwen3.6 Cycle 120-147 RPC logs")`
- `search_web(query="\"Qwen4-35B-A3B\" \"Qwen Sparse Attention\" OR \"QSA\" OR \"per_layer\" OR \"PLE\" module names transformers archite...)`
- `search_web(query="\"Qwen4-35B-A3B\" \"reasoning_effort\" OR \"enable_thinking\" OR \"MTP\" OR \"shared_expert\" \"Qwen/Qwen4-35B-A3B\"...)`

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:15:06Z)

- `update_focus(focus="Reading Cycle 137-147 results and verifying Qwen4-35B-A3B architecture details")`
- `run_command(CommandLine="python -c \"\nimport json, glob, os\nproj = r'<USER_HOME>\\.gemini\\antigravity\\scratch\\wsp_qwen36_35b_ante8\..., WaitMsBeforeAsync=8000, toolSummary="Extract Cycle 136-146 RPC log summaries")`
- `search_web(query="\"Qwen4-35B-A3B\" \"HyperConnections\" OR \"mHC\" OR \"manifold\" OR \"residual\" streams RMSNorm architecture")`
- `search_web(query="\"Qwen4-35B-A3B\" \"unsloth\" OR \"peft\" OR \"LoRA\" OR \"finetune\" OR \"SFT\" OR \"GRPO\" 96GB OR H100 OR Blackwell")`
- `search_web(query="site:sebastianraschka.com \"Qwen4\" OR \"Qwen 4\" architecture 35B QSA PLE HyperConnections")`

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:15:43Z)

- `read_file(EndLine=800, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\scratch\\c136_c146_summary.txt", StartLine=1)`
- `read_file(EndLine=250, Path="<USER_HOME>\\.gemini\\antigravity\\scratch\\wsp_qwen36_35b_ante8\\src\\run_c147_naneinf_endgame_flywheel.py", StartLine=1)`
- `search_web(query="\"Qwen4\" \"Hyper-Connections\" OR \"mHC\" OR \"hc_norm\" OR \"block_inject\" final layer collapse \"lm_head\" OR \"...)`
- `search_web(query="\"Qwen4-35B-A3B\" \"transformers\" \"modeling_qwen4_moe.py\" OR \"Qwen4MoeDecoderLayer\" OR \"hyper_connection\" OR ...)`

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:16:05Z)

- `read_file(EndLine=5650, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=5400)`
- `search_web(query="site:rustineverything.app \"Qwen4\" OR \"hyper_connection\" OR \"block_inject\" OR \"hc_head\"")`
- `search_web(query="\"Qwen/Qwen4-35B-A3B\" \"vocab_size\" \"intermediate_size\" \"moe_intermediate_size\" \"shared_expert_intermediate_s...)`

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:16:25Z)

- `read_file(EndLine=5650, Path="<USER_HOME>\\.gemini\\antigravity\\brain\\<CONV_ID>\\.system_generated\\logs\\transc..., StartLine=5525)`
- `search_web(query="\"Goodfire\" \"Qwen4\" OR \"Qwen 4\" \"Neuron Atlas\" 2026")`
- `search_web(query="\"Qwen4-35B-A3B\" \"vLLM\" \"MTP\" OR \"speculative\" tok/s throughput Blackwell OR H100 OR RTX PRO 6000")`

## Assistant [gemini-4-neon-xhigh] (2026-12-20T16:16:51Z)

I've verified the key `Qwen4-35B-A3B` architectural changes (4-stream Hyper-Connections without a standard final RMSNorm, the 20.5B PLE n-gram table that needs host-RAM offloading on a 96 GB G4, QSA 2,048-token sparse indexing, native `reasoning_effort`, and the 2B MTP head) and reviewed the latest Cycles 136–147 logs from `wsp_qwen36_35b_ante8`. Waiting for the three research subagents to return their full syntheses of the 35B speedrun, 2B guess-and-check run, and Dec 15–20 mechinterp chats before writing the updated field manual.

## Assistant [gemini-4-neon-xhigh] (2026-12-20T16:18:15Z)

The mechinterp literature synthesizer just returned its survey across all nine Dec 15–20 chats and `[LAB_NAME]` notes; waiting for the `Qwen3.6-35B` speedrun and `2B` guess-and-check historians to finish before synthesizing the Qwen 4 field manual.

## Assistant [gemini-4-neon-xhigh] (2026-12-20T16:20:23Z)

The `2B` guess-and-check historian just returned its synthesis through `v134` (including the 4-corner conjunction law, zero-sample clamper balancing, digit-agnostic attention-routing amplification, and pos-exact nullspace de-bleeding). Waiting on the `Qwen3.6-35B` speedrun historian to finish its Cycle 1–147 report before compiling the `Qwen4-35B-A3B` field manual.

## Assistant [gemini-4-neon-xhigh] (2026-12-20T16:28:02Z)

All three research subagents have reported back with the complete findings across the `Qwen3.6-35B` Cycles 1–147 speedrun, the `2B` guess-and-check run through `v134`, and the Dec 15–20 mechinterp papers and chats. I am doing one quick final check on whether `c146` finished and verifying the exact `Qwen/Qwen4-35B-A3B` HuggingFace config and PLE offload flags before writing the updated field manual.

<details><summary>Tool calls (5)</summary>

- `update_steps(steps=[{"status":"done","title":"Survey recent chats and artifacts"},{"status":"done","title":"Read Qwen3.6 Balatro speedru...)`
- `update_focus(focus="Checking c146 status and Qwen4-35B-A3B exact HF config")`
- `read_file(EndLine=100, Path="<USER_HOME>\\.gemini\\antigravity\\scratch\\wsp_qwen36_35b_ante8\\logs\\done_rpc_173b_c146_native_cot_rft.json", StartLine=1)`
- `search_web(query="\"Qwen/Qwen4-35B-A3B\" \"config.json\" \"tie_word_embeddings\" OR \"linear_attn\" OR \"ple\" OR \"hc_count\" OR \"mh...)`
- `search_web(query="\"Qwen/Qwen4-35B-A3B\" \"FP8\" OR \"vllm\" \"ple\" OR \"offload\" OR \"engram\" command flags")`

</details>

## Assistant [gemini-4-neon-xhigh] (2026-12-20T16:28:24Z)

I have finished verifying `Qwen4-35B-A3B` hardware/architecture details against Colab G4 specs (`95 GB` VRAM, `177 GB` RAM, `162 GB` NVMe) and confirmed `c146` is still running on `Qwen3.6`. I am now writing the updated field manual inline.

<details><summary>Tool calls (1)</summary>

- `update_steps(steps=[{"status":"done","title":"Survey recent chats and artifacts"},{"status":"done","title":"Read Qwen3.6 Balatro speedru...)`

</details>

## Assistant [gemini-4-neon-xhigh] (2026-12-20T16:30:12Z)

Having read through the full `Qwen3.6-35B-A3B` speedrun (`Cycles 1–147`, [079c5ba6](conversation://<CONV_ID>)), the `Qwen3.5-2B` guess-and-check run through `v134` ([0360986e](conversation://<CONV_ID>), [WSP_FIELD_GUIDEBOOK.md](file:///<USER_HOME>/.gemini/antigravity/scratch/weight-space%20programming%20experiments/balatro_2b_highscore/results/mechinterp_guess_check/WSP_FIELD_GUIDEBOOK.md)), the 1-hour L4 sprint ([870aa0f8](conversation://<CONV_ID>)), the SFT/RL vs. WSP audit ([6967d5e5](conversation://<CONV_ID>)), and our Dec 15–20 mechinterp reviews ([RESOURCES.md](file:///<USER_HOME>/OneDrive/Desktop/[LAB_NAME]/RESOURCES.md)), here is the core paradigm shift our next field manual needs:

**The biggest thing our recent runs proved is that pure 0-SGD WSP, SFT/RFT, and RL have sharply complementary mechanical jobs, and interleaving them beats any single method by a mile.**
- On `Qwen3.5-2B`, WSP looked like a solo superpower (`A2 -> A5` in 1 hour with `frob=0.27`, reaching Ante 8 `Cerulean Bell` at `49,302/100k`) largely because it started on top of `rung3_tm_v2_wsp_a60` (~9,000 rows of KL-anchored token-mixer SFT already giving it scratchpad + tool-call + Rung 1–3 poker primitives).
- On stock `Qwen3.6-35B-A3B`, pure 0-SGD WSP did remarkable lifts from zero (`0/14 -> 14/14` `<think>` closing, `0/4 -> 4/4` SB1 clears, `c113` Ante 3 `b=6`, `best=1,740`, `ENG_LEAK=False`), **but hit a hard Ante 2–3 wall** (`3/4` seeds still forfeiting, and hand-built per-layer heads interfering past ~3 heads).
- Adding **2.7 minutes of surgical Micro-SFT** (`c137`, 48 steps) jumped 4-seed blinds to `11` (`2.75/seed`) and `c142–c145` drove forfeits to **`0/4`**, **but unconstrained gradients hit three traps** (60% multilingual/URL router noise, `ATTN_O` double-skip sabotage, and "CoT lobotomy" from compressed synthetic `<think>` templates).
- **0-SGD mechinterp surgery immediately rescued the SFT/RL run
<truncated 23819 bytes>
d Experts (`c74`, `ccedec44`):** Fails (`~3%` token hit rate / `46%` legality collapse). Steer at the **router (`mlp.gate`)**, **`shared_expert`**, or **`L39_E_cold`** instead.
7. **Unconstrained Full-Model Negative-Gradient Multi-Turn RL (`train_rollback_grpo.py`, `c141 ATTN_O`):** Erodes legality and base capabilities. Always layer-gate (`L16..L36`), freeze `ATTN_O` (or ablate immediately), and drop KL on constant-reward groups.
8. **4-Bit QLoRA / Editing Quantized FP8 Experts / Plain English CE Replay:** Diverges on GDN/Hyper-Connections, adds `2x` quant noise on edits, and wrecks English PPL.

---

### What Is Verified vs. What Needs a Minute-0 Check on Qwen4
- **Verified empirically (Qwen3.5-2B + Qwen3.6-35B-A3B + Dec 2026 literature):** Every WSP law (VJP/exact readout, Pure-Positive Gram-Schmidt, `Joint-K_0`, 4-Corner Conjunction, Zero-Sample G2 clampers, Cold-Expert SwiGLU Bank, Phase-Conditional MoE routing, Pos-Exact De-Bleeding), GDN `qkv/z/out_proj + dt_bias` unlocking, 60% SFT router noise + Gradient X-Ray filtering, `P_eng` + SVD + `1.3x` norm compensation, Native-CoT rejection sampling, Within-Phase CF-DPO, and R3/clean MoE Dr. GRPO.
- **Qwen4-specific checks to run in Min 0–6 (not yet tested directly on Qwen4 weights):** Exact PyTorch module names inside `Qwen4MoeForCausalLM` (`hyper_connection_mixer`, `block_inject`, `ple` CPU offload hook), whether `reasoning_effort="low"` already gives `0%` `<think>` truncation out of the box, whether `vLLM` supports `sleep(level=2)` + `load_weights()` on Qwen4 without full reload, and whether `high -> low` self-distillation / `header_steer` beats standard `low` self-play inside a 60-minute clock.

If you like this v2.0 blueprint, I can save it directly into your Observatory as `<NOTES_DIR>\notes\qwen4-35b-balatro-field-manual.md` (keeping the older 2B pure-WSP manual intact) or start drafting the self-contained Colab G4 Minute-0 probe + vLLM/PyTorch bootstrap harness whenever you're ready to run Qwen4!

## User (2026-12-20T16:36:41Z)

Okay, yes, move this into a single document.

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:36:42Z)

- `read_file(Path="<NOTES_DIR>\\notes\\README.md")`

### Tool Action [gemini-4-neon-xhigh] (2026-12-20T16:39:40Z)

- `write_file(Content="# Field Manual: Making `Qwen/Qwen4-35B-A3B` Strong at Balatro (<60 Minutes on Colab G4)\n\n*Version 2.0 (2026-12-20)..., Overwrite=true, Path="<NOTES_DIR>\\notes\\qwen4-35b-balatro-field-manual.md")`

## Assistant [gemini-4-neon-xhigh] (2026-12-20T16:41:25Z)

Saved the complete, self-contained v2.0 field manual to:

- [qwen4-35b-balatro-field-manual.md](file:///<USER_HOME>/<NOTES_DIR>/notes/qwen4-35b-balatro-field-manual.md) (`<NOTES_DIR>\notes\qwen4-35b-balatro-field-manual.md`)

It consolidates the full `<60`-minute Colab G4 strategy into one standalone document, including the five `Qwen4-35B-A3B` architectural deltas (4-stream Hyper-Connections VJP rule, `20.5B` PLE CPU-RAM offload, QSA `2,048`-token cap, `reasoning_effort="low"` + MTP, and Zero-Atlas router profiling), the two-engine `vLLM + PyTorch` setup, exact module target/freeze maps, copy-ready WSP/RL/distillation equations, the retired traps list, and the Colab G4 + Drive RPC bootstrap reference. Your earlier pure-WSP 2B manual (`notes\wsp-guess-and-check-field-manual.md`) is left untouched.
