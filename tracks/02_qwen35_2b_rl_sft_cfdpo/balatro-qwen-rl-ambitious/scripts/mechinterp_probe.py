"""Mechanistic Interpretability Probes on Qwen3.5-2B Balatro Capability Gains (Stock vs Ambition-10k SFT).

Probe 1: Layer-by-layer LoRA Delta (dW = B @ A) Frobenius norm, spectral norm, and effective rank
         broken down by module type (Full-Attn q/k/v/o_proj vs MLP gate/up/down_proj) and layer type
         (GatedDeltaNet linear-attention vs Full-Attention layers in Qwen3.5-2B's 24-layer hybrid stack).
Probe 2: Causal Residual-Stream Activation Patching (Stock <-> Amb-10k SFT) across all 24 layers on
         two concrete Balatro decision tasks:
           (A) Tactical Hand Play: spotting a 5-card Flush & outputting play_hand
           (B) Shop Valuation: buying Supernova ($5) with $10 in Ante 1
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from src.balatro_text import SYSTEM_PROMPT

LORA_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\runs\qwen35_2b_ambition10k_sft\lora")
OUT_JSON = Path(r"<USER_HOME>\.gemini\antigravity\brain\<CONV_ID>\scratch\mechinterp_results.json")


def probe1_lora_svd() -> dict[str, Any]:
    print("=== PROBE 1: LoRA Weight-Delta (dW = B @ A) & Effective-Rank Map ===", flush=True)
    cfg = json.loads((LORA_DIR / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / r

    sd = load_file(str(LORA_DIR / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for k, v in sd.items():
        if ".lora_A." in k:
            base_k = k.split(".lora_A.")[0]
            pairs[base_k]["A"] = v.float()
        elif ".lora_B." in k:
            base_k = k.split(".lora_B.")[0]
            pairs[base_k]["B"] = v.float()

    layer_stats: dict[int, dict[str, Any]] = defaultdict(lambda: {
        "attn_frob": 0.0, "mlp_frob": 0.0, "total_frob": 0.0,
        "attn_eranks": [], "mlp_eranks": [], "modules": {},
    })

    for bk, ab in sorted(pairs.items()):
        m = re.search(r"layers\.(\d+)\.(.+)$", bk)
        if not m:
            continue
        li = int(m.group(1))
        mod = m.group(2)
        A, B = ab["A"], ab["B"]
        # Fast exact SVD of B @ A via QR decompositions (O(d * r^2) instead of O(d^3)!)
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        M = (Rb @ Ra.T) * scale
        sv = torch.linalg.svdvals(M)
        frob = float(torch.linalg.norm(sv).item())
        spec = float(sv[0].item())
        p = (sv ** 2) / (sv.pow(2).sum() + 1e-12)
        erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())

        is_mlp = "mlp." in mod
        st = layer_stats[li]
        st["modules"][mod] = {"frob": round(frob, 4), "spec": round(spec, 4), "erank": round(erank, 2)}
        if is_mlp:
            st["mlp_frob"] += frob
            st["mlp_eranks"].append(erank)
        else:
            st["attn_frob"] += frob
            st["attn_eranks"].append(erank)
        st["total_frob"] += frob

    layers_out = []
    for li in sorted(layer_stats.keys()):
        st = layer_stats[li]
        # Qwen3.5-2B hybrid pattern: every 4th layer (3, 7, 11, 15, 19, 23) has full self_attn (q/k/v/o)
        has_attn = st["attn_frob"] > 0
        row = {
            "layer": li,
            "layer_type": "FullAttn" if has_attn else "GatedDeltaNet",
            "attn_frob": round(st["attn_frob"], 4),
            "mlp_frob": round(st["mlp_frob"], 4),
            "total_frob": round(st["total_frob"], 4),
            "attn_erank": round(sum(st["attn_eranks"]) / max(1, len(st["attn_eranks"])), 2) if st["attn_eranks"] else 0.0,
            "mlp_erank": round(sum(st["mlp_eranks"]) / max(1, len(st["mlp_eranks"])), 2) if st["mlp_eranks"] else 0.0,
            "modules": st["modules"],
        }
        layers_out.append(row)
        print(
            f"  L{li:02d} ({row['layer_type']:13s}) | total={row['total_frob']:.3f} "
            f"| attn={row['attn_frob']:.3f} (erank={row['attn_erank']:4.1f}) "
            f"| mlp={row['mlp_frob']:.3f} (erank={row['mlp_erank']:4.1f})",
            flush=True,
        )
    return {"lora_r": r, "lora_alpha": alpha, "layers": layers_out}


@torch.no_grad()
def probe2_activation_patching() -> dict[str, Any]:
    print("\n=== PROBE 2: Causal Residual-Stream Activation Patching (Stock -> Amb-10k) ===", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_id = "Qwen/Qwen3.5-2B"

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    model = PeftModel.from_pretrained(base, str(LORA_DIR))
    model.eval()

    # Two concrete Balatro prompts (exact Balatro text renderer format)
    tasks = [
        {
            "name": "flush_hand",
            "title": "5-Card Heart Flush Play",
            "state": (
                "PHASE: selecting_hand | Ante 1/8 | Round 1 | Small Blind (300) | Chips: 0/300 | Hands: 4 | Discards: 4 | Money: $4\n"
                "JOKERS (0/5): none\n"
                "HAND (8): [0] AH [1] 9S [2] KH [3] 4C [4] 10H [5] 7H [6] 2D [7] 5H\n"
                "LEGAL TOOLS: play_hand, discard"
            ),
            "prefix": "<think>\nAnte 1, need 300 (4H/4D). Suits(H:[0, 2, 4, 5, 7]) | Pairs/Trips(none>=2). Play Flush at indices [0, 2, 4, 5, 7] (~320 chips).\n</think>\n<tool_call>\n{\"name\": \"",
            "good_tok": "play",
            "bad_tok": "discard",
        },
        {
            "name": "shop_supernova",
            "title": "Buy Supernova ($5) in Ante 1 Shop",
            "state": (
                "PHASE: shop | Ante 1/8 | Round 1 | Money: $10 | Reroll: $5\n"
                "JOKERS (0/5): none\n"
                "HandLevels: all Lv1\n"
                "SHOP CARDS: [0] Supernova ($5, Hand played mult); [1] Red Card ($5)\n"
                "VOUCHERS: [0] Clearance Sale ($10)\n"
                "BOOSTERS: [0] Buffoon Pack ($4); [1] Jumbo Standard Pack ($6)\n"
                "LEGAL TOOLS: buy_card(0), buy_card(1), redeem_voucher(0), open_booster(0), open_booster(1), reroll, next_round"
            ),
            "prefix": "<think>\nAnte 1, $10, Jokers 0/5. Buy [0] Supernova ($5, Hand played mult) to scale build.\n</think>\n<tool_call>\n{\"name\": \"",
            "good_tok": "buy",
            "bad_tok": "next",
        },
    ]

    # Locate decoder layers robustly
    inner = model.base_model.model
    layers = getattr(inner, "model", inner).layers
    n_layers = len(layers)
    print(f"Found {n_layers} transformer layers in Qwen3.5-2B.", flush=True)

    results = []
    for task in tasks:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task["state"]}]
        try:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full_prompt = p_str + task["prefix"]
        enc = tok(full_prompt, return_tensors="pt").to(device)
        good_id = tok.encode(task["good_tok"], add_special_tokens=False)[0]
        bad_id = tok.encode(task["bad_tok"], add_special_tokens=False)[0]

        # 1. Capture clean Amb-10k (adapter enabled) residual stream at every layer's output
        amb_res: list[torch.Tensor] = [None] * n_layers  # type: ignore
        hooks = []
        for li in range(n_layers):
            def _make_cap(idx: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    amb_res[idx] = h[:, -1, :].detach().clone()
                return _hook
            hooks.append(layers[li].register_forward_hook(_make_cap(li)))

        out_amb = model(**enc, use_cache=False)
        amb_logits = out_amb.logits[0, -1, :].float()
        amb_diff = float((amb_logits[good_id] - amb_logits[bad_id]).item())
        for h in hooks:
            h.remove()

        # 2. Clean Stock (adapter disabled) baseline
        with model.disable_adapter():
            out_stk = model(**enc, use_cache=False)
            stk_logits = out_stk.logits[0, -1, :].float()
            stk_diff = float((stk_logits[good_id] - stk_logits[bad_id]).item())

        # 3. Causal patching: patch Amb-10k's final-token residual at layer li into Stock!
        layer_effects = []
        denom = max(1e-4, abs(amb_diff - stk_diff))
        with model.disable_adapter():
            for li in range(n_layers):
                def _make_patch(idx: int):
                    def _hook(_mod, _inp, out):
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            h[:, -1, :] = amb_res[idx]
                            return (h,) + out[1:]
                        h = out.clone()
                        h[:, -1, :] = amb_res[idx]
                        return h
                    return _hook
                hk = layers[li].register_forward_hook(_make_patch(li))
                out_p = model(**enc, use_cache=False)
                hk.remove()
                p_logits = out_p.logits[0, -1, :].float()
                p_diff = float((p_logits[good_id] - p_logits[bad_id]).item())
                recovery = (p_diff - stk_diff) / (amb_diff - stk_diff) if abs(amb_diff - stk_diff) > 1e-4 else 0.0
                layer_effects.append({
                    "layer": li,
                    "patched_diff": round(p_diff, 3),
                    "delta_from_stock": round(p_diff - stk_diff, 3),
                    "recovery_pct": round(100.0 * recovery, 1),
                })

        print(f"\nTask [{task['name']}]: Stock logit({task['good_tok']}-{task['bad_tok']})={stk_diff:+.2f} -> Amb-10k={amb_diff:+.2f}", flush=True)
        top5 = sorted(layer_effects, key=lambda x: abs(x["delta_from_stock"]), reverse=True)[:6]
        for t in top5:
            print(f"  L{t['layer']:02d}: delta={t['delta_from_stock']:+.3f} (recovery={t['recovery_pct']:+.1f}%)", flush=True)

        results.append({
            "name": task["name"],
            "title": task["title"],
            "good_tok": task["good_tok"],
            "bad_tok": task["bad_tok"],
            "stock_diff": round(stk_diff, 3),
            "amb_diff": round(amb_diff, 3),
            "layers": layer_effects,
        })
    return {"n_layers": n_layers, "tasks": results}


def main() -> None:
    t0 = time.perf_counter()
    p1 = probe1_lora_svd()
    p2 = probe2_activation_patching()
    out = {"probe1_lora_svd": p1, "probe2_activation_patching": p2, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved mechinterp results to {OUT_JSON} in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
