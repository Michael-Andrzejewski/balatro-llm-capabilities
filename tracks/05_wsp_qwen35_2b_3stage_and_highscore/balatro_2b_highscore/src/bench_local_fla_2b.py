"""60-second calibration benchmark for Qwen/Qwen3.5-2B + FLA Triton on local RTX 5070 (8 GB VRAM).
Measures exact batched decode throughput (bs=8, bs=16) and BF16 10-module GDN LoRA train step VRAM/speed."""
from __future__ import annotations

import os
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.88, 0)
    print("=== CALIBRATION: Qwen/Qwen3.5-2B + FLA TRITON ON RTX 5070 ===", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B",
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,  # uses local fla Priority #2 without HF Hub kernel download
    )
    model.eval()
    print(f"Loaded BF16 in {time.perf_counter()-t0:.2f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Check if fla is actually active inside Qwen3.5 GDN layer
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm
    print(f"qwen3_5 module chunk_gated_delta_rule={getattr(qm, 'chunk_gated_delta_rule', None)} | fused_recurrent={getattr(qm, 'fused_recurrent_gated_delta_rule', None)}", flush=True)

    # 1. Batched Inference Speed (bs=8 and bs=16, T_prompt=640, gen=48)
    dummy_ids = torch.randint(100, 10000, (16, 640), device="cuda", dtype=torch.long)
    for bs in (8, 16):
        inp = dummy_ids[:bs]
        attn = torch.ones_like(inp)
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            # warmup 1
            _ = model.generate(input_ids=inp, attention_mask=attn, max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            out = model.generate(input_ids=inp, attention_mask=attn, max_new_tokens=48, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts
        gen_toks = bs * 48
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        res_gb = torch.cuda.max_memory_reserved() / 1e9
        print(f"[INFER bs={bs:2d} T=640+48] {gen_toks/dt:.1f} tok/s ({dt:.2f}s/batch, {dt/bs*1000:.1f} ms/turn) | peak_alloc={peak_gb:.2f} GB, res={res_gb:.2f} GB", flush=True)

    # 2. BF16 10-Module GDN LoRA r=16 Training Step (B=2, T=768, completion-only lm_head, grad_ckpt)
    torch.cuda.empty_cache()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, fused=True)

    B, T_p, T_c = 2, 704, 64
    T = T_p + T_c
    x_ids = torch.randint(100, 10000, (B, T), device="cuda", dtype=torch.long)
    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    torch.cuda.reset_peak_memory_stats()
    # warmup
    for step in range(4):
        if step == 1:
            torch.cuda.synchronize()
            ts = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = backbone(input_ids=x_ids, use_cache=False)
        h_comp = out.last_hidden_state[:, T_p - 1 : T - 1, :]  # [B, T_c, 2048]
        logits = lm_head(h_comp).float()
        targets = x_ids[:, T_p:T]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt3 = (time.perf_counter() - ts) / 3.0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    res_gb = torch.cuda.max_memory_reserved() / 1e9
    print(f"[TRAIN r=16 B=2 T=768] {dt3:.3f} s/microbatch ({60.0/(dt3*8):.1f} opt_steps/min @ ga=8, eff_bs=16 -> {60.0*2/dt3:.0f} turns/min) | peak_alloc={peak_gb:.2f} GB, res={res_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
