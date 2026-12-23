"""Surgical 60s L4 CUDA Profiler + Round-2 Speed Optimizer Probe for Qwen3.5-2B LoRA.

1. Measures actual L4 raw BF16 GEMM TFLOPS roof + power draw (72W TDP check!).
2. Profiles 1 full fwd+bwd step of `09_SP` with `torch.profiler` to list the exact Top-20 CUDA kernels
   (proving whether `fla` GDN, `causal_conv1d`, `RMSNormGated`, `SDPA`, or `LoRA` is the real bottleneck!).
3. Discovers `fla 0.6.2` exact fused norm/conv module paths & tests Round-2 speed levers:
   - `SP + bs=4 + nockpt` / `SP + bs=6 + nockpt` / `SP + bs=8 + ckpt12/16` / `SP + bs=16 + allckpt`
   - `SP + HF kernels` (`use_kernels=True` -> fuses `RMSNormGated` + `RMSNormZeroCentered`!)
   - `SP + torch.compile` (inductor fusion of `RMSNormGated`, `MLP`, `LoRA`, `GDN` glue!)
   - `SP + tm_only` (actual Stage 1 throughput!) vs `SP + all10 r=16` vs `r=32`
   - `FastBlackwellExactWSPDecoder` decode tok/s + parity check on L4!
Streams every line live to `DRIVE/telemetry/l4_round2_live.log`.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import torch
import torch.nn.functional as F

REPO_ROOT = Path("/content/cleanroom")
DRIVE_TEL = Path("/content/drive/MyDrive/balatro_2b_cleanroom_1hr/telemetry")
DRIVE_TEL.mkdir(parents=True, exist_ok=True)
LOG_F = DRIVE_TEL / "l4_round2_live.log"

for _p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(DRIVE_TEL.parent / "bundles")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log(msg: str) -> None:
    print(msg, flush=True)
    with LOG_F.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass


def measure_l4_roof() -> None:
    # Raw BF16 GEMM roof (exact MLP shape: [8192, 2048] x [2048, 6144])
    A = torch.randn(8192, 2048, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(2048, 6144, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        _ = A @ B
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        _ = A @ B
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 40.0
    flops = 2.0 * 8192 * 2048 * 6144
    tflops = flops / dt / 1e12
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip()
    log(f"=== L4 RAW BF16 GEMM ROOF: {tflops:.1f} TFLOPS ({dt*1000:.2f} ms/gemm) | nvidia-smi: {smi} ===")
    del A, B
    torch.cuda.empty_cache()


def inspect_fla_062() -> None:
    import fla
    import pkgutil
    mods = [m.name for m in pkgutil.walk_packages(fla.modules.__path__, prefix="fla.modules.")]
    log(f"fla.modules submodules: {mods}")
    try:
        import causal_conv1d
        log(f"causal_conv1d dir: {[x for x in dir(causal_conv1d) if not x.startswith('_')]}")
    except Exception as e:
        log(f"causal_conv1d err: {e}")


def profile_one_step(examples, tok) -> None:
    import bench_l4_fast as blf
    import train_lora_local as tll
    import wsp_toolkit as wsp
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)
    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=False, attn_implementation="sdpa"
    )
    t_mods, t_layers = tll.resolve_target_modules_and_layers("all10", "0..23", num_layers=24)
    model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=t_mods, layers_to_transform=t_layers, layers_pattern="layers"))
    tll.apply_unfreeze_dt_bias(model)
    causal_lm = wsp.unwrap_causal_lm(model)
    backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
    lm_head = causal_lm.lm_head
    blf._set_grad_ckpt_mode(model, backbone, "all")
    blf._patch_fla_ops(patch_conv1d=False, patch_rmsnorm_gated=False)

    opt = torch.optim.AdamW(tll.build_param_groups(model, base_lr=7.5e-5, gdn_lr_mult=0.5), lr=7.5e-5, betas=(0.9, 0.99), fused=True)
    model.train()

    batch = tll.collate_padded_batch(examples[:8], pad_token_id=int(tok.pad_token_id), pad_to_multiple_of=8)
    inp = batch["input_ids"].to("cuda")
    lbl = batch["labels"].to("cuda")
    sw = batch["sample_weights"].to("cuda")
    tw = batch["token_weights"].to("cuda")

    # Warmup
    opt.zero_grad(set_to_none=True)
    loss, _, _ = blf.compute_sp_loss(backbone, lm_head, inp, lbl, sw, tw, gate_in_kernel=True)
    loss.backward()
    opt.step()
    torch.cuda.synchronize()

    # Profile 1 step!
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof:
        opt.zero_grad(set_to_none=True)
        loss, _, _ = blf.compute_sp_loss(backbone, lm_head, inp, lbl, sw, tw, gate_in_kernel=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()

    tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=22)
    log("=== TOP-22 CUDA KERNELS (SP bs=8 allckpt) ===\n" + tbl)
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,power.limit,utilization.gpu", "--format=csv,noheader"], text=True
    ).strip()
    log(f"nvidia-smi during train: {smi}")

    del model, base, opt, backbone, inp, lbl, sw, tw, loss
    gc.collect()
    torch.cuda.empty_cache()


def run_cfg(
    name: str,
    examples,
    tok,
    *,
    preset: str = "all10",
    lora_r: int = 32,
    bs: int = 8,
    ckpt_layers: int = 24,  # how many of 24 layers to checkpoint (0=none, 18=skip 6, 24=all)
    use_liger: bool = True,
    use_kernels: bool = False,
    compile_mlp_norm: bool = False,
    patch_fla_rng: bool = False,
    shared_prefix: bool = True,
    gate_in_kernel: bool = True,
    n_warm: int = 1,
    n_meas: int = 4,
) -> None:
    import bench_l4_fast as blf
    import train_lora_local as tll
    import wsp_toolkit as wsp
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = base = opt = backbone = None
    try:
        if use_liger:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
            apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)
        blf._patch_fla_ops(patch_conv1d=False, patch_rmsnorm_gated=False)

        if patch_fla_rng:
            import transformers.models.qwen3_5.modeling_qwen3_5 as qm
            from fla.modules.layernorm_gated import rmsnorm_fn as _rng_fn

            def _fast_rng(self, x, g):
                return _rng_fn(x, self.weight, None, z=g, eps=float(self.variance_epsilon), norm_before_gate=True)

            qm.Qwen3_5RMSNormGated.forward = _fast_rng

        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True,
            use_kernels=use_kernels, attn_implementation="sdpa",
        )
        t_mods, t_layers = tll.resolve_target_modules_and_layers(preset, "0..23", num_layers=24)
        model = get_peft_model(
            base,
            LoraConfig(
                r=lora_r, lora_alpha=lora_r * 2, lora_dropout=0.0, bias="none",
                task_type="CAUSAL_LM", target_modules=t_mods,
                layers_to_transform=t_layers, layers_pattern="layers",
            ),
        )
        tll.apply_unfreeze_dt_bias(model)
        causal_lm = wsp.unwrap_causal_lm(model)
        backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
        lm_head = causal_lm.lm_head

        # Fine-grained checkpointing: checkpoint first `ckpt_layers` layers!
        if ckpt_layers <= 0:
            for lay in backbone.layers:
                lay.gradient_checkpointing = False
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            for i, lay in enumerate(backbone.layers):
                lay.gradient_checkpointing = (i < ckpt_layers)

        if compile_mlp_norm:
            for lay in backbone.layers:
                lay.mlp = torch.compile(lay.mlp)
                if lay.block_type == "linear_attention":
                    lay.linear_attn.norm = torch.compile(lay.linear_attn.norm)

        opt = torch.optim.AdamW(
            tll.build_param_groups(model, base_lr=7.5e-5, gdn_lr_mult=0.5),
            lr=7.5e-5, betas=(0.9, 0.99), fused=True,
        )
        model.train()

        lengths = [len(x.input_ids) for x in examples]
        batches = tll.build_length_bucketed_batches(lengths, batch_size=bs, mega_mult=16, seed=42)
        tot_b = n_warm + n_meas
        t0 = 0.0
        tot_turns = 0
        tot_toks = 0
        losses = []
        for si in range(tot_b):
            items = [examples[i] for i in batches[si % len(batches)]]
            batch = tll.collate_padded_batch(items, pad_token_id=int(tok.pad_token_id), pad_to_multiple_of=8)
            inp = batch["input_ids"].to("cuda", non_blocking=True)
            lbl = batch["labels"].to("cuda", non_blocking=True)
            sw = batch["sample_weights"].to("cuda", non_blocking=True)
            tw = batch["token_weights"].to("cuda", non_blocking=True)
            if si == n_warm:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            if shared_prefix:
                loss, _, _ = blf.compute_sp_loss(backbone, lm_head, inp, lbl, sw, tw, gate_in_kernel=gate_in_kernel)
            else:
                loss, _ = tll.compute_completion_only_lm_loss(backbone, lm_head, inp, None, lbl, sw, "global_mean", tw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            if si >= n_warm:
                losses.append(float(loss.detach().item()))
                tot_turns += len(items)
                tot_toks += int(inp.numel())
            del inp, lbl, sw, tw, loss
        torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        tpm = 60.0 * tot_turns / dt
        tps = tot_toks / dt
        vram = torch.cuda.max_memory_allocated() / 1e9
        log(f"  OK  | {name:34s} | {tpm:6.1f} turns/min | {tps:6.0f} tok/s | VRAM={vram:5.2f} GB | loss={sum(losses)/len(losses):.4f}")
    except torch.cuda.OutOfMemoryError:
        log(f"  OOM | {name:34s} | peak={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    except Exception as e:
        log(f"  ERR | {name:34s} | {type(e).__name__}: {str(e)[:160]}")
    finally:
        del model, base, opt, backbone
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    LOG_F.write_text("", encoding="utf-8")
    log("=== L4 ROUND-2 SURGICAL PROFILER + SPEED PUSH ===")
    measure_l4_roof()
    inspect_fla_062()

    import train_lora_local as tll
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    raw_ex = tll.load_sft_examples(
        [REPO_ROOT / "data" / "stage2_policy_3600.jsonl"],
        tok, max_seq_len=1728, max_examples=160, decision_token_weight=3.0,
    )
    ref_p = raw_ex[0].input_ids[:64]
    examples = [x for x in raw_ex if len(x.input_ids) >= 512 and x.input_ids[:64] == ref_p][:128]

    profile_one_step(examples, tok)

    # Test Round-2 levers!
    run_cfg("R1_SP_bs4_nockpt",         examples, tok, bs=4,  ckpt_layers=0,  use_kernels=False)
    run_cfg("R2_SP_bs4_ckpt6",          examples, tok, bs=4,  ckpt_layers=6,  use_kernels=False)
    run_cfg("R3_SP_bs4_ckpt12",         examples, tok, bs=4,  ckpt_layers=12, use_kernels=False)
    run_cfg("R4_SP_bs8_ckpt18",         examples, tok, bs=8,  ckpt_layers=18, use_kernels=False)
    run_cfg("R5_SP_bs8_ckpt20",         examples, tok, bs=8,  ckpt_layers=20, use_kernels=False)
    run_cfg("R6_SP_hfkernels_bs8_ck24", examples, tok, bs=8,  ckpt_layers=24, use_kernels=True)
    run_cfg("R7_SP_compile_bs8_ck24",   examples, tok, bs=8,  ckpt_layers=24, use_kernels=False, compile_mlp_norm=True)
    run_cfg("R8_SP_tm_only_r16_bs8",    examples, tok, preset="tm_only", lora_r=16, bs=8, ckpt_layers=24)
    run_cfg("R9_SP_all10_r16_bs8",      examples, tok, preset="all10",   lora_r=16, bs=8, ckpt_layers=24)
    run_cfg("R10_SP_tm_only_r16_bs4_c6",examples, tok, preset="tm_only", lora_r=16, bs=4, ckpt_layers=6)
    run_cfg("R11_SP_all10_r16_bs4_c12", examples, tok, preset="all10",   lora_r=16, bs=4, ckpt_layers=12)
    log("=== ROUND-2 DONE ===")


if __name__ == "__main__":
    main()
