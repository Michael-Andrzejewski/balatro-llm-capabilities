"""Round-3 L4 Speed Breakthrough Benchmarker: Kill FP32 PEFT SGEMM + Fuse FLA 0.6.2 RMSNormGated + Compile!

Fixes the exact Top-3 CUDA bottlenecks uncovered by Round-2 `torch.profiler`:
  1. `patch_fast_fp32master_bf16_lora(model)`: Replaces PEFT's slow `x.to(float32)` + FP32 `ampere_sgemm`
     + `out.to(bfloat16)` with weight-side cast `A.to(x.dtype)` (128 KB vs 64 MB!) + native BF16 Tensor
     Core `F.linear`, while keeping 100% FP32 master weights for exact AdamW precision!
  2. `fla.modules.norm.fused_norm_gate.rms_norm_gated`: Fuses `Qwen3_5RMSNormGated` across all 18 GDN layers!
  3. `torch.autocast("cuda", dtype=torch.bfloat16)` + `torch.compile` + `nockpt` on `bs=4/6/8`!

Streams every single result immediately to `DRIVE/telemetry/l4_round3_live.log`.
"""
from __future__ import annotations

import gc
import inspect
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path("/content/cleanroom")
DRIVE_TEL = Path("/content/drive/MyDrive/balatro_2b_cleanroom_1hr/telemetry")
DRIVE_TEL.mkdir(parents=True, exist_ok=True)
LOG_F = DRIVE_TEL / "l4_round3_live.log"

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


def patch_fast_bf16_lora(model: nn.Module) -> int:
    """Replace PEFT LoraLinear.forward with zero-cast BF16 Tensor-Core forward keeping FP32 master weights!"""
    from peft.tuners.lora.layer import Linear as PeftLoraLinear

    def _fast_lora_fwd(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        out = self.base_layer(x, *args, **kwargs)
        if self.disable_adapters or self.merged:
            return out
        dt = x.dtype
        for ad in self.active_adapters:
            if ad not in self.lora_A:
                continue
            w_a = self.lora_A[ad].weight.to(dt)
            w_b = self.lora_B[ad].weight.to(dt)
            sc = float(self.scaling[ad])
            h = F.linear(x, w_a)
            delta = F.linear(h, w_b)
            if sc != 1.0:
                delta = delta * sc
            out = out + delta
        return out

    n = 0
    for mod in model.modules():
        if isinstance(mod, PeftLoraLinear):
            mod.forward = types.MethodType(_fast_lora_fwd, mod)
            n += 1
    return n


def patch_fla062_rmsnorm_gated() -> str:
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm
    try:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated as fla_rng
        sig = str(inspect.signature(fla_rng))

        # Smoke test on CUDA BF16 first!
        x_t = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g_t = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w_t = torch.ones(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y_t = fla_rng(x_t, g_t, w_t, None, "swish", eps=1e-6)
        y_t.sum().backward()
        assert x_t.grad is not None and g_t.grad is not None

        def _fast_rng_fwd(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            return fla_rng(hidden_states, gate, self.weight, None, "swish", eps=float(self.variance_epsilon))

        qm.Qwen3_5RMSNormGated.forward = _fast_rng_fwd
        return f"OK ({sig})"
    except Exception as e:
        return f"FAIL: {type(e).__name__}: {str(e)[:140]}"


def run_cfg(
    name: str,
    examples,
    tok,
    *,
    preset: str = "all10",
    lora_r: int = 32,
    bs: int = 4,
    ckpt_layers: int = 0,
    fast_lora: bool = True,
    use_autocast: bool = False,
    use_compile: bool = False,
    profile_kernels: bool = False,
    n_warm: int = 2,
    n_meas: int = 5,
) -> None:
    import bench_l4_fast as blf
    import train_lora_local as tll
    import wsp_toolkit as wsp
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = base = opt = backbone = None
    try:
        apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)
        blf._patch_fla_ops(patch_conv1d=False, patch_rmsnorm_gated=False)

        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True,
            use_kernels=False, attn_implementation="sdpa",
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
        if fast_lora:
            patch_fast_bf16_lora(model)

        causal_lm = wsp.unwrap_causal_lm(model)
        backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
        lm_head = causal_lm.lm_head

        if ckpt_layers <= 0:
            for lay in backbone.layers:
                lay.gradient_checkpointing = False
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            for i, lay in enumerate(backbone.layers):
                lay.gradient_checkpointing = (i < ckpt_layers)

        if use_compile:
            for lay in backbone.layers:
                lay.mlp = torch.compile(lay.mlp)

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
            if use_autocast:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _, _ = blf.compute_sp_loss(backbone, lm_head, inp, lbl, sw, tw, gate_in_kernel=True)
            else:
                loss, _, _ = blf.compute_sp_loss(backbone, lm_head, inp, lbl, sw, tw, gate_in_kernel=True)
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
        log(f"  OK  | {name:38s} | {tpm:6.1f} turns/min | {tps:6.0f} tok/s | VRAM={vram:5.2f} GB | loss={sum(losses)/len(losses):.4f}")

        if profile_kernels:
            items = [examples[i] for i in batches[0]]
            batch = tll.collate_padded_batch(items, pad_token_id=int(tok.pad_token_id), pad_to_multiple_of=8)
            inp, lbl, sw, tw = batch["input_ids"].to("cuda"), batch["labels"].to("cuda"), batch["sample_weights"].to("cuda"), batch["token_weights"].to("cuda")
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                opt.zero_grad(set_to_none=True)
                loss, _, _ = blf.compute_sp_loss(backbone, lm_head, inp, lbl, sw, tw, gate_in_kernel=True)
                loss.backward()
                opt.step()
                torch.cuda.synchronize()
            log(f"=== TOP-14 CUDA KERNELS ({name}) ===\n" + prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=14))
            del inp, lbl, sw, tw, loss
    except torch.cuda.OutOfMemoryError:
        log(f"  OOM | {name:38s} | peak={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    except Exception as e:
        log(f"  ERR | {name:38s} | {type(e).__name__}: {str(e)[:160]}")
    finally:
        del model, base, opt, backbone
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    LOG_F.write_text("", encoding="utf-8")
    log("=== L4 ROUND-3 SPEED BREAKTHROUGH (FAST BF16 LORA + FLA062 FUSED NORM + COMPILE) ===")
    rng_status = patch_fla062_rmsnorm_gated()
    log(f"fla 0.6.2 RMSNormGated patch: {rng_status}")

    import train_lora_local as tll
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    raw_s2 = tll.load_sft_examples([REPO_ROOT / "data" / "stage2_policy_3600.jsonl"], tok, max_seq_len=1728, max_examples=160, decision_token_weight=3.0)
    ref_p = raw_s2[0].input_ids[:64]
    ex_s2 = [x for x in raw_s2 if len(x.input_ids) >= 512 and x.input_ids[:64] == ref_p][:128]
    log(f"Stage 2 turns: {len(ex_s2)} (avg_len={sum(len(x.input_ids) for x in ex_s2)/len(ex_s2):.1f} tok)")

    raw_s1 = tll.load_sft_examples([REPO_ROOT / "data" / "stage1_tm_3600.jsonl"], tok, max_seq_len=1728, max_examples=160, decision_token_weight=2.5)
    ex_s1 = [x for x in raw_s1 if len(x.input_ids) >= 512 and x.input_ids[:64] == ref_p][:128]
    log(f"Stage 1 turns: {len(ex_s1)} (avg_len={sum(len(x.input_ids) for x in ex_s1)/len(ex_s1):.1f} tok)")

    # Stage 2 (all10 r=32) speed push!
    run_cfg("F1_fastlora_SP_all10_r32_bs4_nockpt",     ex_s2, tok, bs=4, ckpt_layers=0, fast_lora=True,  profile_kernels=True)
    run_cfg("F2_autocast_SP_all10_r32_bs4_nockpt",     ex_s2, tok, bs=4, ckpt_layers=0, fast_lora=False, use_autocast=True)
    run_cfg("F3_fastlora_SP_all10_r32_bs5_nockpt",     ex_s2, tok, bs=5, ckpt_layers=0, fast_lora=True)
    run_cfg("F4_fastlora_SP_all10_r32_bs6_nockpt",     ex_s2, tok, bs=6, ckpt_layers=0, fast_lora=True)
    run_cfg("F5_fastlora_SP_all10_r32_bs6_ck4",        ex_s2, tok, bs=6, ckpt_layers=4, fast_lora=True)
    run_cfg("F6_fastlora_SP_all10_r32_bs8_ck8",        ex_s2, tok, bs=8, ckpt_layers=8, fast_lora=True)
    run_cfg("F7_fastlora_comp_SP_all10_r32_bs4_nock",  ex_s2, tok, bs=4, ckpt_layers=0, fast_lora=True,  use_compile=True)
    run_cfg("F8_fastlora_comp_SP_all10_r32_bs6_ck4",   ex_s2, tok, bs=6, ckpt_layers=4, fast_lora=True,  use_compile=True)
    run_cfg("F9_fastlora_SP_all10_r16_bs6_nockpt",     ex_s2, tok, lora_r=16, bs=6, ckpt_layers=0, fast_lora=True)

    # Stage 1 (tm_only r=16) real dataset speed!
    run_cfg("S1_fastlora_SP_tm_r16_bs4_nockpt",        ex_s1, tok, preset="tm_only", lora_r=16, bs=4, ckpt_layers=0, fast_lora=True)
    run_cfg("S2_fastlora_SP_tm_r16_bs6_nockpt",        ex_s1, tok, preset="tm_only", lora_r=16, bs=6, ckpt_layers=0, fast_lora=True)
    run_cfg("S3_fastlora_SP_tm_r16_bs8_nockpt",        ex_s1, tok, preset="tm_only", lora_r=16, bs=8, ckpt_layers=0, fast_lora=True)
    run_cfg("S4_fastlora_comp_SP_tm_r16_bs6_nockpt",   ex_s1, tok, preset="tm_only", lora_r=16, bs=6, ckpt_layers=0, fast_lora=True, use_compile=True)
    log("=== ROUND-3 DONE ===")


if __name__ == "__main__":
    main()
