# Grad-OT + Balatro WSP Experiments (Private Isolated Workspace)

Isolated private research workspace testing mathematically fixed **Policy-Gradient Optimal Transport (Grad-OT)** and **1-shot Null-Space Weight-Space Editing** on `Qwen/Qwen3.5-2B` for Balatro (`jackdaw` v1.3.0).

Zero edits to any existing repository (`weight-space programming experiments`, `balatro-qwen-rl`, `balatro-qwen-rl-ambitious`, `[LAB_NAME]`).

## Mathematical Fixes Over Original Grad-OT Submission
1. **True `W1` metric:** Chordal Euclidean distance `d(u, v) = ||u - v||_2 = sqrt(2(1 - u^T v))` on the unit sphere (instead of cosine cost `1 - u^T v`, which violates the triangle inequality).
2. **Non-telescoping out-of-sample duals:** Exact bipartite `W1` LP (`scipy.optimize.linprog` HiGHS) with symmetric McShane-Whitney 1-Lipschitz extension `phi*_ext`, plus stabilized log-domain Sinkhorn duals `phi*_eps` (`eps in {0.05, 0.2, 1.0}`).
3. **Strict 5-fold seed-grouped CV:** Never evaluates `phi*` in-sample (in `d=512`, in-sample LP duals memorize random noise). Benchmarks head-to-head against telescoped linear mean-difference, Ridge probe, 5-NN, and frozen hidden states.
4. **Decision-token-only gradient masks:** Isolates the 2-6 Balatro decision payload tokens from the ~64% fixed `<tool_call>` JSON wrapper (and ablates against full-completion masks).
5. **8 GB VRAM RTX 5070 safety:** Sliced completion-only `lm_head` + fused cross-entropy, `gradient_checkpointing(use_reentrant=False)` + `model.train()`, GPU `scatter_add_` CountSketch (~2 ms/turn), and joint `neutral_ppl + KL + BG + legal_rate` kill gates reporting both `fallback` and strict `terminate`.

## Environment & Launch
Always run with the local `fla` + `triton` + `scipy` + `jackdaw` environment:
```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
$py = "<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\balatro_2b_highscore\.venv\Scripts\python.exe"
& $py -m unittest discover -s tests -v
& $py src\run_overnight_pipeline.py
```

## Seed Splits (Strict Hygiene)
- Calibration / Stage 0 CV: seeds `< 10000` (`exp12_cal_turns.jsonl`, seeds `1..100`)
- Dev selection (Block A & Block C): seeds `10000..10049`
- Quarantined cold test (touched ONCE at end of Block C on top 2 arms only): seeds `50000..50049`
