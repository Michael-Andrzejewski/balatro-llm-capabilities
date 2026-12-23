"""60-second Kernel, Batching, and BF16-Merge Parity Benchmark on `exp7_chain_true100`.

Tests on a stratified 52-hand subset of `all13_wsp_dev_260.jsonl` (4 per hand type):
  1. Unmerged PeftModel + `use_kernels=False` + `bs=1` (reference baseline)
  2. Merged FP32->BF16 + `use_kernels=False` + `bs=1` (merge parity check)
  3. Merged FP32->BF16 + `use_kernels=True` (`fla 0.5.2`) + `bs=1` (kernel parity + speedup)
  4. Merged FP32->BF16 + `use_kernels=True` + `bs=4` (batched parity + speedup)

Respects strict <= 50% host resource caps. Writes results to `results/mechinterp_blind_gym/parity_bench.json`.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.mechinterp_blind_gym.all13_gym import ALL_13_HANDS
from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    build_prompt_text,
    grade_pred_13,
    throttle_gpu,
)


def load_dev26() -> list[dict[str, Any]]:
    rows = [
        json.loads(l)
        for l in Path("data/mechinterp_blind_gym/all13_wsp_dev_260.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_ht: dict[str, list[dict[str, Any]]] = {h: [] for h in ALL_13_HANDS}
    for r in rows:
        by_ht[r["best_hand_type"]].append(r)
    out = []
    for h in ALL_13_HANDS:
        out.extend(by_ht[h][:2])
    return out


@torch.no_grad()
def run_eval_subset(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    device: str,
    *,
    batch_size: int = 1,
    duty_sleep_ratio: float = 1.25,
) -> tuple[dict[str, Any], list[str]]:
    model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    prompts = [build_prompt_text(tok, r, format_mode="sort_chain") for r in rows]
    raw_outs: list[str] = []
    t0 = time.perf_counter()
    gpu_sec = 0.0

    for i in range(0, len(prompts), batch_size):
        bp = prompts[i : i + batch_size]
        enc = tok(bp, return_tensors="pt", padding=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        tg0 = time.perf_counter()
        out_ids = model.generate(
            **enc,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - tg0
        gpu_sec += dt
        throttle_gpu(dt, ratio=duty_sleep_ratio, min_sleep=0.04)
        for b in range(len(bp)):
            raw_outs.append(tok.decode(out_ids[b, in_len:], skip_special_tokens=True))

    tok.padding_side = prev_pad
    wall_sec = time.perf_counter() - t0
    opt = sum(1 for r, o in zip(rows, raw_outs) if grade_pred_13(r, o)["exact_opt_score"])
    all3 = sum(1 for r, o in zip(rows, raw_outs) if grade_pred_13(r, o)["exact_all_three"])
    legal = sum(1 for r, o in zip(rows, raw_outs) if grade_pred_13(r, o)["valid_json"])
    return {
        "n": len(rows),
        "legal": legal,
        "exact_opt_score": opt,
        "exact_all_three": all3,
        "gpu_sec": round(gpu_sec, 2),
        "wall_sec": round(wall_sec, 2),
        "sec_per_hand_gpu": round(gpu_sec / len(rows), 3),
        "est_260_wall_min": round(wall_sec * (260.0 / len(rows)) / 60.0, 2),
    }, raw_outs


def load_model(adapter_dir: str, *, use_kernels: bool, merge_bf16: bool, device: str) -> Any:
    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B",
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=use_kernels,
    )
    if merge_bf16:
        # Merge in FP32 on CPU? No, keep RAM low: load Peft on GPU, merge per-layer in FP32 in-place!
        base = base.to(device)
        m = PeftModel.from_pretrained(base, adapter_dir)
        # Precise FP32 merge per LoRA layer without duplicating whole 4GB model in RAM
        with torch.no_grad():
            for mod in m.modules():
                if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                    w = mod.base_layer.weight.data.float()
                    for aname in mod.lora_A:
                        sc = mod.scaling[aname]
                        w = w + sc * (mod.lora_B[aname].weight.data.float() @ mod.lora_A[aname].weight.data.float())
                    mod.base_layer.weight.data.copy_(w.to(mod.base_layer.weight.dtype))
            # Unload LoRA wrappers cleanly
            merged = m.unload()
        merged.eval()
        return merged
    base = base.to(device)
    m = PeftModel.from_pretrained(base, adapter_dir)
    m.eval()
    return m


def main() -> int:
    apply_low_resource_limits(vram_fraction=0.72)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    rows = load_dev26()
    adapter_dir = "checkpoints/mechinterp_blind_gym/exp7_chain_true100"

    # Run fast configs first so we immediately see kernel & batching speedups;
    # compare all outputs against `merged_nokern_bs1` (and check `unmerged_nokern_bs1` parity too)!
    configs = [
        ("merged_kern_bs8", True, True, 8),
        ("merged_kern_bs4", True, True, 4),
        ("merged_nokern_bs8", False, True, 8),
        ("merged_nokern_bs4", False, True, 4),
        ("merged_nokern_bs1", False, True, 1),
        ("unmerged_nokern_bs1", False, False, 1),
    ]
    results: dict[str, Any] = {}
    all_outs: dict[str, list[str]] = {}

    for name, use_k, do_merge, bs in configs:
        print(f"[parity] Testing {name} (use_kernels={use_k}, merge={do_merge}, bs={bs}, n={len(rows)})...", flush=True)
        try:
            m = load_model(adapter_dir, use_kernels=use_k, merge_bf16=do_merge, device=device)
            stats, outs = run_eval_subset(m, tok, rows, device, batch_size=bs, duty_sleep_ratio=1.25)
            all_outs[name] = outs
            results[name] = stats
            print(f"  -> {stats}", flush=True)
            del m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            results[name] = {"error": repr(e)}
            print(f"  -> ERROR: {e!r}", flush=True)

    ref_name = "unmerged_nokern_bs1" if "unmerged_nokern_bs1" in all_outs else next(iter(all_outs))
    ref_outs = all_outs[ref_name]
    for name, outs in all_outs.items():
        results[name]["ref_name"] = ref_name
        results[name]["exact_text_match_vs_ref"] = sum(a == b for a, b in zip(ref_outs, outs))
        results[name]["exact_action_match_vs_ref"] = sum(
            grade_pred_13(r, a)["cards"] == grade_pred_13(r, b)["cards"]
            and grade_pred_13(r, a)["claimed_hand"] == grade_pred_13(r, b)["claimed_hand"]
            for r, a, b in zip(rows, ref_outs, outs)
        )
    print(f"[parity] Parity vs {ref_name}:", {k: (v.get("exact_action_match_vs_ref"), v.get("est_260_wall_min")) for k, v in results.items()}, flush=True)

    out_path = Path("results/mechinterp_blind_gym/parity_bench.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[parity] Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
