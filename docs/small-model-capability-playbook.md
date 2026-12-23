# General Principles for Small-Model Capability Research

Canonical copy lives in [LAB_NAME]:
- [small-model-capability-playbook.md](file:///<USER_HOME>/OneDrive/Desktop/[LAB_NAME]/interpretability/small-model-capability-playbook.md)
- [qwen35-hybrid-rl-and-mechinterp-playbook.md](file:///<USER_HOME>/OneDrive/Desktop/[LAB_NAME]/interpretability/qwen35-hybrid-rl-and-mechinterp-playbook.md)
- [weight-space-programming.md](file:///<USER_HOME>/OneDrive/Desktop/[LAB_NAME]/interpretability/weight-space-programming.md)

Core 6-step loop for any 1B-3B capability push:
1. **Hour-0 Architecture & Systems Audit** (parallel subagents for model anatomy, 10x throughput kernels/rollout engine, and small-model RL SOTA).
2. **Failure Autopsies on Fixed Unseen Seeds** (read actual losing traces, don't just stare at loss curves).
3. **Parallel Mechinterp After Every Major Stage** (LoRA SVD/erank map, causal patching, cross-skill subspace overlap, fast local weight-space probes like Spectral Surgery / LoRA-Null / LoReFT).
4. **Small-Model Capacity & Interference Law** (multi-phase SFT/RFT for skill injection; multi-phase save-state Tree-GiGPO/DAPO/CISPO for exploration; null-space protection for narrow RL).
5. **Continuous "Ambition Scout" Subagents Between Milestones** (hunt for the next 10x unlock while GPUs train).
6. **Strict Prompt Parity & Grounded Verifiable Signals** (exact env parity, disjoint eval seeds, clean ToS-compliant data).
