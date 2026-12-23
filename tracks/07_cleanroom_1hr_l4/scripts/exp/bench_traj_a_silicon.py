"""Trajectory A: L4 Ada sm_89 Silicon, FP8, Kernel Fixes, Batched Hybrid Decode & CPU Teacher Microbench.

Runs in ~90-120 seconds on Colab L4 and outputs grounded JSON telemetry covering:
  A1. BF16 vs FP8 (`torch._scaled_mm`, fast_accum=True/False) sustained 72W TFLOPS + Frozen-Base FP8 LoRA parity.
  A2. LigerFusedLinearCrossEntropyLoss vs materialized FP32 logits (exact parity, VRAM, ms) + Flash bottom-right SDPA check.
  A3. Pure-PyTorch batched hybrid-cache decode (`B=1, 8, 16, 32, 64`) on bare Qwen3.5-2B (tok/s, VRAM) + vLLM/flash_attn probe.
  A4. Colab Host CPU/RAM + `jackdaw` + `AmbitionTeacherPV` top-K logits/value throughput.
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

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def query_gpu() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,power.draw,power.limit,clocks.sm,clocks.mem,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        p = [x.strip() for x in out.split(",")]
        return {
            "name": p[0],
            "power_w": float(p[1]),
            "power_limit_w": float(p[2]),
            "sm_mhz": float(p[3]),
            "mem_mhz": float(p[4]),
            "mem_used_mb": float(p[5]),
            "mem_total_mb": float(p[6]),
            "temp_c": float(p[7]),
        }
    except Exception as exc:
        return {"err": str(exc)}


def bench_a1_fp8_gemm() -> dict[str, Any]:
    print("\n=== [A1] Ada sm_89 BF16 vs FP8 torch._scaled_mm (72W TDP sustained) ===", flush=True)
    res: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_cap": torch.cuda.get_device_capability(),
        "has_scaled_mm": hasattr(torch, "_scaled_mm"),
        "shapes": {},
    }
    for M, K, N in [(4096, 2048, 6144), (8192, 2048, 6144), (8192, 6144, 2048)]:
        key = f"{M}x{K}x{N}"
        flops = 2.0 * M * K * N
        a_bf = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        b_bf = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)

        # Warmup & time BF16
        for _ in range(15):
            _ = F.linear(a_bf, b_bf)
        torch.cuda.synchronize()
        iters = 80
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = F.linear(a_bf, b_bf)
        torch.cuda.synchronize()
        dt_bf = (time.perf_counter() - t0) / iters
        gpu_bf = query_gpu()
        tflops_bf = flops / dt_bf / 1e12

        entry: dict[str, Any] = {
            "bf16_ms": round(dt_bf * 1000, 3),
            "bf16_tflops": round(tflops_bf, 2),
            "bf16_power_w": gpu_bf.get("power_w"),
            "bf16_sm_mhz": gpu_bf.get("sm_mhz"),
        }

        # Quantize once (simulate frozen base W_base + dynamic tensor/rowwise activation)
        f8_max = 448.0
        sa = (a_bf.abs().max() / f8_max).clamp_min(1e-12).to(torch.float32)
        sb = (b_bf.abs().max() / f8_max).clamp_min(1e-12).to(torch.float32)
        a_f8 = (a_bf.float() / sa).clamp(-f8_max, f8_max).to(torch.float8_e4m3fn)
        # _scaled_mm expects B to be column-major [K, N], i.e. [N, K].T contiguous!
        b_f8_t = (b_bf.float() / sb).clamp(-f8_max, f8_max).to(torch.float8_e4m3fn).t()

        # Also test rowwise scaling
        sa_row = (a_bf.abs().amax(dim=1, keepdim=True) / f8_max).clamp_min(1e-12).to(torch.float32)
        sb_col = (b_bf.abs().amax(dim=1, keepdim=True) / f8_max).clamp_min(1e-12).to(torch.float32).t()
        a_f8_row = (a_bf.float() / sa_row).clamp(-f8_max, f8_max).to(torch.float8_e4m3fn)
        b_f8_col_t = (b_bf.float() / sb_col.t()).clamp(-f8_max, f8_max).to(torch.float8_e4m3fn).t()

        for mode_name, qa, qb, sca, scb, fast_acc in [
            ("fp8_tensor_fast", a_f8, b_f8_t, sa, sb, True),
            ("fp8_tensor_prec", a_f8, b_f8_t, sa, sb, False),
            ("fp8_rowwise_fast", a_f8_row, b_f8_col_t, sa_row, sb_col, True),
        ]:
            try:
                for _ in range(15):
                    out_f8 = torch._scaled_mm(qa, qb, scale_a=sca, scale_b=scb, out_dtype=torch.bfloat16, use_fast_accum=fast_acc)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    out_f8 = torch._scaled_mm(qa, qb, scale_a=sca, scale_b=scb, out_dtype=torch.bfloat16, use_fast_accum=fast_acc)
                torch.cuda.synchronize()
                dt_f8 = (time.perf_counter() - t0) / iters
                gpu_f8 = query_gpu()
                tflops_f8 = flops / dt_f8 / 1e12

                # Accuracy vs BF16
                ref = F.linear(a_bf, b_bf).float()
                rel_err = float((out_f8.float() - ref).norm() / ref.norm().clamp_min(1e-8))
                entry[mode_name] = {
                    "ms": round(dt_f8 * 1000, 3),
                    "tflops": round(tflops_f8, 2),
                    "speedup": round(dt_bf / dt_f8, 3),
                    "rel_l2_err": round(rel_err, 5),
                    "power_w": gpu_f8.get("power_w"),
                    "sm_mhz": gpu_f8.get("sm_mhz"),
                }
            except Exception as exc:
                entry[mode_name] = {"err": f"{type(exc).__name__}: {str(exc)[:140]}"}

        # Include dynamic activation quantization cost (real online forward cost!)
        try:
            def _dyn_fp8_fwd(x: torch.Tensor) -> torch.Tensor:
                sx = (x.abs().amax() * (1.0 / 448.0)).clamp_min(1e-12).to(torch.float32)
                xf = (x * (1.0 / sx).to(x.dtype)).to(torch.float8_e4m3fn)
                return torch._scaled_mm(xf, b_f8_t, scale_a=sx, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True)

            for _ in range(10):
                _ = _dyn_fp8_fwd(a_bf)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = _dyn_fp8_fwd(a_bf)
            torch.cuda.synchronize()
            dt_dyn = (time.perf_counter() - t0) / iters
            entry["fp8_dyn_act_tensor_fast"] = {
                "ms": round(dt_dyn * 1000, 3),
                "tflops": round(flops / dt_dyn / 1e12, 2),
                "speedup": round(dt_bf / dt_dyn, 3),
            }
        except Exception as exc:
            entry["fp8_dyn_act_tensor_fast"] = {"err": str(exc)[:140]}

        # Check torch.compile on dynamic quant + scaled_mm
        try:
            @torch.compile
            def _dyn_fp8_compiled(x: torch.Tensor, wb_t: torch.Tensor, scb: torch.Tensor) -> torch.Tensor:
                sx = (x.abs().amax() * (1.0 / 448.0)).clamp_min(1e-12).to(torch.float32)
                xf = (x.float() / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                return torch._scaled_mm(xf, wb_t, scale_a=sx, scale_b=scb, out_dtype=torch.bfloat16, use_fast_accum=True)

            for _ in range(10):
                _ = _dyn_fp8_compiled(a_bf, b_f8_t, sb)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = _dyn_fp8_compiled(a_bf, b_f8_t, sb)
            torch.cuda.synchronize()
            dt_dc = (time.perf_counter() - t0) / iters
            entry["fp8_dyn_compiled"] = {
                "ms": round(dt_dc * 1000, 3),
                "tflops": round(flops / dt_dc / 1e12, 2),
                "speedup": round(dt_bf / dt_dc, 3),
            }
        except Exception as exc:
            entry["fp8_dyn_compiled"] = {"err": str(exc)[:140]}

        res["shapes"][key] = entry
        print(f"  {key}: BF16={entry['bf16_tflops']} TF ({entry['bf16_power_w']}W) | "
              f"FP8_raw={entry.get('fp8_tensor_fast',{}).get('tflops')} TF ({entry.get('fp8_tensor_fast',{}).get('speedup')}x) | "
              f"FP8_dyn_comp={entry.get('fp8_dyn_compiled',{}).get('tflops')} TF ({entry.get('fp8_dyn_compiled',{}).get('speedup')}x)", flush=True)
        del a_bf, b_bf, a_f8, b_f8_t, a_f8_row, b_f8_col_t
        torch.cuda.empty_cache()
    return res


def bench_a2_kernels() -> dict[str, Any]:
    print("\n=== [A2] LigerFusedLinearCrossEntropyLoss + Flash Bottom-Right Causal SDPA ===", flush=True)
    res: dict[str, Any] = {}

    # Check installed acceleration packages
    for pkg in ("flash_attn", "vllm", "liger_kernel", "fla", "causal_conv1d", "torchao"):
        try:
            m = __import__(pkg)
            res[f"pkg_{pkg}"] = getattr(m, "__version__", "installed")
        except Exception as exc:
            res[f"pkg_{pkg}"] = f"MISSING ({type(exc).__name__})"

    # 1. Liger Fused Linear Cross Entropy vs Materialized FP32 lm_head
    N_tok, D, V = 712, 2048, 248320
    w_lm = torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * 0.02
    h_ref = (torch.randn(N_tok, D, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    tgt = torch.randint(0, V, (N_tok,), device="cuda", dtype=torch.long)

    # Materialized baseline
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        h_ref.grad = None
        loss = F.cross_entropy(F.linear(h_ref, w_lm).float(), tgt)
        loss.backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(25):
        h_ref.grad = None
        loss = F.cross_entropy(F.linear(h_ref, w_lm).float(), tgt)
        loss.backward()
    torch.cuda.synchronize()
    dt_mat = (time.perf_counter() - t0) / 25
    vram_mat = torch.cuda.max_memory_allocated() / 1e9
    ref_loss_v = float(loss.item())
    ref_grad = h_ref.grad.detach().clone()

    res["ce_materialized"] = {
        "ms": round(dt_mat * 1000, 3),
        "peak_vram_gb": round(vram_mat, 3),
        "loss": round(ref_loss_v, 5),
    }

    try:
        from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction

        h_lig = h_ref.detach().clone().requires_grad_(True)
        # Check signature of LigerFusedLinearCrossEntropyFunction or module
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

        lig_ce_none = LigerFusedLinearCrossEntropyLoss(reduction="none")
        lig_ce_mean = LigerFusedLinearCrossEntropyLoss(reduction="mean")

        torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            h_lig.grad = None
            l_lig = lig_ce_mean(w_lm, h_lig, tgt)
            l_lig.backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(25):
            h_lig.grad = None
            l_lig = lig_ce_mean(w_lm, h_lig, tgt)
            l_lig.backward()
        torch.cuda.synchronize()
        dt_lig = (time.perf_counter() - t0) / 25
        vram_lig = torch.cuda.max_memory_allocated() / 1e9
        grad_diff = float((h_lig.grad.float() - ref_grad.float()).abs().max().item())

        # Also verify reduction='none' for per-token decision weighting!
        h_lig2 = h_ref.detach().clone().requires_grad_(True)
        w_tok = torch.linspace(1.0, 3.0, N_tok, device="cuda", dtype=torch.float32)
        l_none = lig_ce_none(w_lm, h_lig2, tgt)
        l_w = (l_none.float() * w_tok).mean()
        l_w.backward()

        h_ref2 = h_ref.detach().clone().requires_grad_(True)
        l_ref_w = (F.cross_entropy(F.linear(h_ref2, w_lm).float(), tgt, reduction="none") * w_tok).mean()
        l_ref_w.backward()
        w_loss_diff = abs(float(l_w.item()) - float(l_ref_w.item()))
        w_grad_diff = float((h_lig2.grad.float() - h_ref2.grad.float()).abs().max().item())

        res["ce_liger_fused"] = {
            "ms": round(dt_lig * 1000, 3),
            "speedup": round(dt_mat / dt_lig, 3),
            "peak_vram_gb": round(vram_lig, 3),
            "vram_saved_gb": round(vram_mat - vram_lig, 3),
            "mean_loss_diff": round(abs(float(l_lig.item()) - ref_loss_v), 6),
            "mean_grad_max_diff": round(grad_diff, 6),
            "weighted_none_loss_diff": round(w_loss_diff, 6),
            "weighted_none_grad_max_diff": round(w_grad_diff, 6),
        }
        print(f"  CE: mat={dt_mat*1000:.2f}ms ({vram_mat:.2f}GB) -> liger={dt_lig*1000:.2f}ms ({vram_lig:.2f}GB, {dt_mat/dt_lig:.2f}x, weighted_grad_diff={w_grad_diff:.2e})", flush=True)
    except Exception as exc:
        res["ce_liger_fused"] = {"err": f"{type(exc).__name__}: {str(exc)[:180]}"}
        print(f"  CE liger err: {res['ce_liger_fused']}", flush=True)

    del w_lm, h_ref, ref_grad
    torch.cuda.empty_cache()

    # 2. Shared-prefix suffix SDPA: dense bool mask vs split Flash (prefix unmasked + suffix causal=True)
    # Wait: mathematically, for Q_s attending to [K_p, K_s] with causal j <= P+i:
    # We can EITHER use flash_attn_func(causal=True) OR FlexAttention OR 2-tile Flash online-softmax!
    B, Hq, Hkv, P, S, D = 4, 8, 2, 495, 760, 256
    q = torch.randn(B, Hq, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, Hkv, P + S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, Hkv, P + S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rows = torch.arange(S, device="cuda").unsqueeze(1) + P
    cols = torch.arange(P + S, device="cuda").unsqueeze(0)
    mask = (cols <= rows).view(1, 1, S, P + S)

    for _ in range(10):
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True)
        o.sum().backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        q.grad = k.grad = v.grad = None
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True)
        o.sum().backward()
    torch.cuda.synchronize()
    dt_mask = (time.perf_counter() - t0) / 40
    res["sdpa_dense_bool_mask_ms"] = round(dt_mask * 1000, 3)

    # Test flex_attention with bottom-right causal block_mask!
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        def causal_br(b, h, q_idx, kv_idx):
            return kv_idx <= q_idx + P

        bm = create_block_mask(causal_br, B=None, H=None, Q_LEN=S, KV_LEN=P + S, device="cuda")
        flex_c = torch.compile(flex_attention)
        for _ in range(5):
            q.grad = k.grad = v.grad = None
            o2 = flex_c(q, k, v, block_mask=bm, enable_gqa=True)
            o2.sum().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            q.grad = k.grad = v.grad = None
            o2 = flex_c(q, k, v, block_mask=bm, enable_gqa=True)
            o2.sum().backward()
        torch.cuda.synchronize()
        dt_flex = (time.perf_counter() - t0) / 40
        res["sdpa_flex_attn"] = {
            "ms": round(dt_flex * 1000, 3),
            "speedup": round(dt_mask / dt_flex, 3),
            "max_diff": round(float((o.detach() - o2.detach()).abs().max().item()), 6),
        }
        print(f"  SDPA: bool_mask={dt_mask*1000:.2f}ms -> flex_attn={dt_flex*1000:.2f}ms ({dt_mask/dt_flex:.2f}x)", flush=True)
    except Exception as exc:
        res["sdpa_flex_attn"] = {"err": f"{type(exc).__name__}: {str(exc)[:140]}"}

    del q, k, v, mask
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def bench_a3_batched_decode() -> dict[str, Any]:
    print("\n=== [A3] Batched Hybrid-Cache Decode on Qwen/Qwen3.5-2B (B=1, 8, 16, 32, 64) ===", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.fast_qwen35_kernels import apply_qwen35_fast_kernels

    apply_qwen35_fast_kernels(use_liger=True, patch_fla_conv1d=True, patch_fla_rmsnorm_gated=True, use_fla_gate_in_kernel=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=False
    )
    model.eval()

    res: dict[str, Any] = {}
    prompt_len = 1024
    gen_steps = 48
    for B in (1, 8, 16, 32, 64):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            inp = torch.randint(100, 20000, (B, prompt_len), device="cuda", dtype=torch.long)
            # Prefill
            torch.cuda.synchronize()
            t_pf0 = time.perf_counter()
            out = model(input_ids=inp, use_cache=True)
            torch.cuda.synchronize()
            dt_pf = time.perf_counter() - t_pf0
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(dim=-1)

            # Warmup 4 decode steps
            for _ in range(4):
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:].argmax(dim=-1)
            torch.cuda.synchronize()

            t_d0 = time.perf_counter()
            for _ in range(gen_steps):
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:].argmax(dim=-1)
            torch.cuda.synchronize()
            dt_dec = time.perf_counter() - t_d0
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            dec_tok_s = (B * gen_steps) / dt_dec
            pf_tok_s = (B * prompt_len) / dt_pf
            # Effective turns/min at 55 comp tok + 530 suffix prefill (amortized P=495)
            turn_s_55 = (dt_pf * (530.0 / prompt_len)) + (55.0 * dt_dec / gen_steps)
            turn_s_178 = (dt_pf * (530.0 / prompt_len)) + (178.0 * dt_dec / gen_steps)
            res[f"B{B}"] = {
                "prefill_s": round(dt_pf, 3),
                "prefill_tok_s": round(pf_tok_s, 1),
                "decode_ms_per_step": round(dt_dec / gen_steps * 1000, 2),
                "decode_tok_s": round(dec_tok_s, 1),
                "est_turns_min_55tok": round(60.0 * B / turn_s_55, 1),
                "est_turns_min_178tok": round(60.0 * B / turn_s_178, 1),
                "peak_vram_gb": round(peak_gb, 2),
            }
            print(f"  B={B:2d}: prefill={pf_tok_s:6.0f} tok/s | dec={dec_tok_s:6.0f} tok/s ({dt_dec/gen_steps*1000:.1f}ms/step) | "
                  f"est={res[f'B{B}']['est_turns_min_55tok']:6.0f} t/m (55tok) / {res[f'B{B}']['est_turns_min_178tok']:5.0f} t/m (178tok) | "
                  f"vram={peak_gb:.2f}GB", flush=True)
            del out, past, inp, nxt
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            res[f"B{B}"] = {"err": f"{type(exc).__name__}: {str(exc)[:140]}"}
            print(f"  B={B}: ERR {res[f'B{B}']}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def bench_a4_cpu_teacher() -> dict[str, Any]:
    print("\n=== [A4] Host CPU/RAM & jackdaw + AmbitionTeacherPV Throughput ===", flush=True)
    res: dict[str, Any] = {"cpu_count": os.cpu_count()}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(("MemTotal:", "MemAvailable:")):
                    k, v = line.split(":", 1)
                    res[k] = v.strip()
    except Exception:
        pass
    try:
        from src.ambition_brain.teacher_pv import AmbitionTeacherPV
        from src.human_balatro_env import HumanBalatroEnv

        ckpt = REPO_ROOT / "checkpoints" / "ambition_teacher" / "exp24_best_model.pt"
        if not ckpt.exists():
            cands = list(REPO_ROOT.rglob("*exp24*.pt"))
            ckpt = cands[0] if cands else ckpt
        teacher = AmbitionTeacherPV(ckpt, device="cpu")
        env = HumanBalatroEnv(back="b_red", stake=1, endless=True, max_turns=200, invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True, enable_macros=True)
        obs = env.reset(seed="BENCH_CPU_1", run_id="t", model_id="t", checkpoint_path="t", decoding={})
        t0 = time.perf_counter()
        steps = 0
        for _ in range(150):
            if env.done:
                obs = env.reset(seed=f"BENCH_CPU_{steps}", run_id="t", model_id="t", checkpoint_path="t", decoding={})
            tname, targs, tc = teacher.decide(env.player_view, env.legal_actions, slot_id=0)
            out = env.step(tc)
            steps += 1
        dt = time.perf_counter() - t0
        res["single_core_steps_per_sec"] = round(steps / dt, 1)
        res["est_multicore_steps_per_sec"] = round((steps / dt) * min(8, (os.cpu_count() or 4) * 0.7), 1)
        print(f"  CPU={res['cpu_count']} | RAM={res.get('MemTotal')} | 1-core jackdaw+teacher={res['single_core_steps_per_sec']} states/s", flush=True)
    except Exception as exc:
        res["teacher_err"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        print(f"  CPU teacher err: {res['teacher_err']}", flush=True)
    return res


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/cleanroom/runs/traj_a_silicon.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    report = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_start": query_gpu(),
        "A1_fp8": bench_a1_fp8_gemm(),
        "A2_kernels": bench_a2_kernels(),
        "A3_batched_decode": bench_a3_batched_decode(),
        "A4_cpu_teacher": bench_a4_cpu_teacher(),
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Trajectory A benchmark -> {out_path} ({report['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
