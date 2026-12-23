"""Spectral Surgery (arXiv:2603.03995) for Qwen3.5-2B Balatro LoRA on a single RTX 5070.

Freezes ALL base weights AND all LoRA singular bases (U, Vh), optimizing ONLY the ~3,072
scalar singular-value multipliers sigma_i' = sigma_i * exp(theta_i) under a trust-region clamp
on a balanced 240-turn calibration set (hand + shop + joker_order + pack/blind, seeds <= 9000).

Reconstructs standard PEFT (lora_A, lora_B) so the output is a drop-in LoRA adapter!
"""

from __future__ import annotations

import json
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_sft import build_example_tensors

SRC_LORA = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\runs\qwen35_2b_ambition10k_sft\lora")
DATA_PATH = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\data\ambition_win_30k_v2.jsonl")
OUT_LORA = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\runs\qwen35_2b_amb10k_spectral_surgery\lora")
OUT_JSON = Path(r"<USER_HOME>\.gemini\antigravity\brain\<CONV_ID>\scratch\spectral_surgery_report.json")


class SpectralLoRAHook:
    """Replaces a PEFT LoraLayer's forward delta with U @ diag(S * exp(theta)) @ Vh."""

    def __init__(self, name: str, lora_mod: Any, device: str) -> None:
        self.name = name
        self.mod = lora_mod
        A = lora_mod.lora_A["default"].weight.detach().float()  # (r, in)
        B = lora_mod.lora_B["default"].weight.detach().float()  # (out, r)
        self.scale = float(lora_mod.scaling["default"])

        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        M = (Rb @ Ra.T) * self.scale
        Um, S, Vhm = torch.linalg.svd(M, full_matrices=False)
        self.U = (Qb @ Um).to(device=device, dtype=torch.bfloat16)       # (out, r)
        self.Vh = (Vhm @ Qa.T).to(device=device, dtype=torch.bfloat16)   # (r, in)
        self.S0 = S.to(device=device, dtype=torch.float32)               # (r,)
        self.theta = nn.Parameter(torch.zeros_like(self.S0))             # learnable log-multipliers

        # Zero out the original PEFT LoRA weights during surgery so our hook supplies the exact delta
        lora_mod.lora_A["default"].weight.requires_grad_(False)
        lora_mod.lora_B["default"].weight.requires_grad_(False)
        lora_mod.lora_A["default"].weight.data.zero_()
        lora_mod.lora_B["default"].weight.data.zero_()

        self.handle = lora_mod.register_forward_hook(self._hook)

    def _hook(self, module: Any, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        x = inp[0]  # (..., in)
        s_eff = (self.S0 * torch.exp(self.theta.clamp(-0.8, 0.8))).to(x.dtype)
        # x @ Vh^T -> (..., r), scale by s_eff -> @ U^T -> (..., out)
        proj = F.linear(x, self.Vh) * s_eff
        delta = F.linear(proj, self.U)
        return out + delta

    def write_back_to_peft(self) -> dict[str, Any]:
        self.handle.remove()
        mult = torch.exp(self.theta.detach().clamp(-0.8, 0.8))
        S_new = (self.S0 * mult).float()
        s_root = torch.sqrt(torch.clamp(S_new, min=0.0) / self.scale)
        A_new = (s_root.unsqueeze(1) * self.Vh.float()).to(self.mod.lora_A["default"].weight.dtype)
        B_new = (self.U.float() * s_root.unsqueeze(0)).to(self.mod.lora_B["default"].weight.dtype)
        self.mod.lora_A["default"].weight.data.copy_(A_new)
        self.mod.lora_B["default"].weight.data.copy_(B_new)
        return {
            "name": self.name,
            "mean_mult": round(float(mult.mean().item()), 4),
            "max_mult": round(float(mult.max().item()), 4),
            "min_mult": round(float(mult.min().item()), 4),
            "top4_mult": [round(float(x), 3) for x in mult[:4].tolist()],
            "l1_shift": round(float((mult - 1.0).abs().mean().item()), 4),
        }


def load_balanced_calibration(path: Path, seed: int = 123) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ph = r.get("phase", "other")
            by_phase[ph].append(r)

    quotas = {
        "selecting_hand": 80,
        "shop": 80,
        "joker_order": 40,
        "pack_opening": 20,
        "blind_select": 20,
    }
    cal: list[dict[str, Any]] = []
    for ph, q in quotas.items():
        pool = by_phase.get(ph, [])
        rng.shuffle(pool)
        cal.extend(pool[:q])
    rng.shuffle(cal)
    print(f"[SpectralSurgery] Balanced calibration set: {len(cal)} turns ({ {k: min(v, len(by_phase.get(k, []))) for k, v in quotas.items()} })", flush=True)
    return cal


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_id = "Qwen/Qwen3.5-2B"

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    cal_rows = load_balanced_calibration(DATA_PATH)
    encoded = [build_example_tensors(tok, r["state"], r["completion"], max_len=1024) for r in cal_rows]

    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    model = PeftModel.from_pretrained(base, str(SRC_LORA))
    for p in model.parameters():
        p.requires_grad_(False)

    hooks: list[SpectralLoRAHook] = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in getattr(mod, "lora_A", {}):
            hooks.append(SpectralLoRAHook(name, mod, device))

    thetas = [h.theta for h in hooks]
    n_scalars = sum(t.numel() for t in thetas)
    print(f"[SpectralSurgery] Wrapped {len(hooks)} LoRA modules -> {n_scalars:,} trainable singular-value scalars!", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    causal_lm = model.base_model.model
    backbone = causal_lm.model
    lm_head = causal_lm.lm_head
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    opt = torch.optim.Adam(thetas, lr=0.05)

    def eval_cal_loss() -> float:
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(encoded), 4):
                batch = encoded[i : i + 4]
                ml = max(len(x[0]) for x in batch)
                inp = torch.tensor([x[0] + [pad_id] * (ml - len(x[0])) for x in batch], dtype=torch.long, device=device)
                attn = torch.tensor([[1] * len(x[0]) + [0] * (ml - len(x[0])) for x in batch], dtype=torch.long, device=device)
                lbl = torch.tensor([x[1] + [-100] * (ml - len(x[1])) for x in batch], dtype=torch.long, device=device)
                sl = lbl[:, 1:]
                vm = sl != -100
                if not vm.any():
                    continue
                h_out = backbone(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state[:, :-1, :][vm]
                loss = F.cross_entropy(lm_head(h_out).float(), sl[vm])
                tot += float(loss.item()) * int(vm.sum().item())
                cnt += int(vm.sum().item())
        return tot / max(1, cnt)

    init_loss = eval_cal_loss()
    print(f"[SpectralSurgery] Step  0 (baseline Amb-10k) | cal_loss = {init_loss:.4f}", flush=True)

    # 20 gradient steps (batch=4, grad_accum=6 -> 24 turns/step -> 2 epochs over 240 turns)
    rng = random.Random(42)
    bs = 4
    grad_accum = 6
    n_steps = 20
    loss_hist = [round(init_loss, 4)]

    model.train()
    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)
        batch_pool = rng.sample(encoded, bs * grad_accum)
        step_loss = 0.0
        for g in range(grad_accum):
            batch = batch_pool[g * bs : (g + 1) * bs]
            ml = max(len(x[0]) for x in batch)
            inp = torch.tensor([x[0] + [pad_id] * (ml - len(x[0])) for x in batch], dtype=torch.long, device=device)
            attn = torch.tensor([[1] * len(x[0]) + [0] * (ml - len(x[0])) for x in batch], dtype=torch.long, device=device)
            lbl = torch.tensor([x[1] + [-100] * (ml - len(x[1])) for x in batch], dtype=torch.long, device=device)
            sl = lbl[:, 1:]
            vm = sl != -100
            if not vm.any():
                continue
            h_out = backbone(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state[:, :-1, :][vm]
            ce = F.cross_entropy(lm_head(h_out).float(), sl[vm])
            # Gentle L2 regularization toward 1.0x (theta=0) so we stay in trust region
            reg = 0.002 * sum((t ** 2).mean() for t in thetas) / len(thetas)
            ((ce + reg) / grad_accum).backward()
            step_loss += float(ce.item()) / grad_accum
            del h_out, ce, inp, attn, lbl

        torch.nn.utils.clip_grad_norm_(thetas, 1.0)
        opt.step()
        with torch.no_grad():
            for t in thetas:
                t.clamp_(-0.8, 0.8)
        if step % 5 == 0 or step == n_steps:
            vram = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0
            print(f"[SpectralSurgery] Step {step:2d}/{n_steps} | batch_loss = {step_loss:.4f} | vram = {vram:.2f}G | t = {time.perf_counter()-t0:.1f}s", flush=True)
        loss_hist.append(round(step_loss, 4))

    final_loss = eval_cal_loss()
    print(f"[SpectralSurgery] Final cal_loss = {final_loss:.4f} (delta = {final_loss - init_loss:+.4f})", flush=True)

    # Write back into PEFT LoRA weights and save!
    mod_stats = [h.write_back_to_peft() for h in hooks]
    mod_stats.sort(key=lambda d: d["l1_shift"], reverse=True)
    print("\n=== TOP-10 MOST-EDITED MODULES BY SPECTRAL SURGERY ===", flush=True)
    for ms in mod_stats[:10]:
        print(f"  {ms['name']:58s} | l1={ms['l1_shift']:.3f} | mult=[{ms['min_mult']:.2f}..{ms['max_mult']:.2f}] | top4={ms['top4_mult']}", flush=True)

    OUT_LORA.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_LORA)
    tok.save_pretrained(OUT_LORA)
    report = {
        "n_modules": len(hooks),
        "n_scalars": n_scalars,
        "init_cal_loss": round(init_loss, 4),
        "final_cal_loss": round(final_loss, 4),
        "loss_delta": round(final_loss - init_loss, 4),
        "loss_hist": loss_hist,
        "top_edited_modules": mod_stats[:15],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Spectral-Surgery LoRA -> {OUT_LORA} and report -> {OUT_JSON} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
