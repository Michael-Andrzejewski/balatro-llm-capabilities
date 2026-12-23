# Qwen 3.5 RL & Colab GPU Ops Cheatsheet (Verified Dec 8–12, 2026)

*Distilled from live L4 (24 GB) and A100 (40 GB) runs across Balatro RL (`835ee7c0`, `88d8673a`) and Alignment Depth (`23729e9e`, `d574c917`, `3b78964b`, `c6328e5a`).*

---

## 1. Qwen 3.5 GatedDeltaNet Kernel & Install Rules (Colab Python 3.13 / CUDA 12.8)

1. **Never run without `flash-linear-attention` (`fla`):**
   - Qwen 3.5 is 75% GatedDeltaNet (`3:1` GDN:FullAttn). Without `fla`, `chunk_gated_delta_rule` falls back to pure-PyTorch loops (**5–10× slower** — e.g. `28–37 s/step` on L4).
   - **Safe install (39s, doesn't clobber Colab PyTorch/Triton):**
     ```bash
     pip install -q einops
     pip install -q fla-core --no-deps
     # or: pip install -q 'flash-linear-attention[cuda]>=0.4.2' (test with a 1-batch GPU smoke check!)
     ```
   - Install kernels **before** launching multi-stage runners (never defer to `--daemon`).
2. **Skip `causal-conv1d` source compiles:**
   - PyPI only hosts the `.tar.gz` sdist (so `pip install --only-binary=:all: causal-conv1d` always fails), and source compilation takes ~15 min and frequently OOMs Colab. Either use a verified matching GitHub Release `.whl` URL (`Dao-AILab/causal-conv1d/releases`) or skip it.
3. **Exact `jackdaw` v1.3.0 wheel (never `pip install jackdaw` from PyPI!):**
   ```bash
   pip install -q https://github.com/TylerFlar/jackdaw-balatro/releases/download/v1.3.0/jackdaw-1.3.0-cp312-abi3-manylinux_2_28_x86_64.whl
   ```

---

## 2. Avoiding the 248,320-Vocab VRAM Explosion & OOMs

At `bsz=4, seq_len=2048`, a single Qwen 3.5 BF16 logits tensor is **~4.07 GB** (~12 GB across student + grad + teacher KL; FP32 softmax doubles it).
1. **Completion-only `lm_head` slicing (SFT / RFT):** Slice `backbone.last_hidden_state` strictly to valid/completion tokens *before* calling `lm_head`, and use fused `-F.cross_entropy(..., reduction="none")` (or `liger-kernel`). Cuts L4 SFT VRAM from `10.6 GB@bs4` down to `8.2 GB@bs8`.
2. **Token-chunked KL loss (RL / DPO / Distillation):** Never compute `F.kl_div(log_p_s, p_t, reduction="none")` over the full batch at once (caused a live `36.74 / 39.49 GiB` OOM on A100-40GB). Chunk along the token dimension (`chunk_tokens=512`, `reduction="sum"` accumulated in FP32, divided by `n_tok`) — saves **~10 GB peak VRAM** with identical math.
3. **Allocator & checkpointing:** Always set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Keep `gradient_checkpointing=True` (`use_reentrant=False`) on L4-24GB and A100-40GB for 2048-tok KL runs (on Balatro short-completion action-only SFT, `--no-grad-ckpt` ran 31% faster at `6.75 s/upd` when VRAM fits).
4. **No unpadded sequence packing on Qwen 3.5:** Use length-bucketed mini-batches (~5% padding waste, zero risk of GDN cross-sample state bleed). If ever packing, `cu_seqlens` / `seq_idx` must be threaded cleanly into `chunk_gated_delta_rule`.
5. **Quick free speedups (zero math change):** `AdamW(..., fused=True)`, `torch.set_float32_matmul_precision("high")` (TF32), `logits_to_keep=1` for single-token probes, and pre-concatenating frozen multi-bank LoRA factors instead of Python `for`-loops over 200 modules.

---

## 3. High-Throughput Rollouts: In-Process BF16 vLLM vs Eager HF `generate()`

- **Never use eager HF `model.generate()` for RL rollouts:** Even on A100-40GB, static-batch stragglers + Python launch overhead pinned utilization at **37–48% GPU-Util** (`68–134 W` / 400 W TDP).
- **Verified L4 BF16 vLLM config (`30 -> 435 tok/s`, 10–14× speedup):**
  - `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `language_model_only=True`, `limit_mm_per_prompt={"image": 0, "video": 0}`
  - `dtype="bfloat16"`, `kv_cache_dtype="auto"` (avoid `fp8` KV on 2B/4B GDN)
  - `max_model_len=1536`, `max_num_seqs=64`, `gpu_memory_utilization=0.50`
  - `enable_sleep_mode=True`, `enable_prefix_caching=False` (avoids hybrid GDN 576-tok block wedge)
  - `stop=["</tool_call>"]`, `include_stop_str_in_output=True`, `max_new_tokens=48` (action-only) or `160` (compact `<think>`).
- **Zero-drift weight sync (`0.08–0.10s`):** Never use `enable_lora=True` on Qwen 3.5 GDN (`vllm#49354` no-op) and never `merge_adapter()`/`unmerge_adapter()` in a loop (BF16 rounding drift). Compute `W_base + scale*(B@A)` out-of-place in FP32 -> BF16 -> `vllm_model.load_weights(...)`. Call `sleep(level=2)` + `gc.collect(); torch.cuda.empty_cache()` during training backward.

---

## 4. Colab Pro+ Operational Hygiene & Guardrails

1. **Auto-eject silent T4 downgrades at the top of Cell 1:**
   ```python
   import subprocess
   gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).decode()
   if not any(tag in gpu for tag in ("L4", "A100", "H100", "G4", "RTX")):
       from google.colab import runtime
       runtime.unassign()
       raise SystemExit(f"Auto-ejected downgraded GPU: {gpu.strip()}")
   ```
   - Check `Runtime -> Manage sessions` (3rd concurrent premium session silently bounces to T4).
   - Don't spam Connect on congested A100/H100 (triggers cooldown -> T4). Use `Disconnect and delete runtime`, wait ~30s, or pick **`L4`** / **`G4` (RTX Pro 6000)**.
2. **Fix the exception-frame VRAM leak:** Never call `free_cuda()` *inside* `except Exception as exc:` — the active traceback frame pins local tensors (left **34.7 GB** stuck in VRAM on A100!). Always catch/log, exit the `except` block, and *then* run `free_cuda()`.
3. **Telemetry & clean shutdown:** Stream `heartbeat.json` (`nvidia-smi` util/VRAM/power/PIDs) + `status.json` to Drive, use non-overwriting checkpoints (`lora_upd{N}` + `SIGTERM` handler), and keep `--idle-unassign-minutes` active so finished/OOM'd runs call `runtime.unassign()` instead of burning compute units.
4. **Alternative compute options (when Colab queues stall):**
   - **Tinker (`thinkingmachines.ai`):** Great LoRA-only cloud RL API with local `jackdaw` envs, **but does NOT host `Qwen3.5-2B`** (smallest hosted Qwen is `Qwen3.5-4B`, ~$25–$50 for a full SFT+RL run; free rate-limited tier for `Inkling-2-Mini`).
   - **Strict `Qwen3.5-2B` without Colab queues:** On-demand per-second GPUs (Modal, RunPod, Lambda) run the exact existing PyTorch/vLLM scripts unchanged.
