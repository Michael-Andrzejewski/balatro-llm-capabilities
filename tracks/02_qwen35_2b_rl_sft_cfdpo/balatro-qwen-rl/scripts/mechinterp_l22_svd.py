"""Mechinterp Probe #3: GatedDeltaNet Exact Module Map + L22/L16 MLP Singular-Vector Dissection & Surgical Steering.

Runs in ~30s on RTX 5070:
1. Inspects exact nn.Linear / nn.Conv1d submodules in Layer 0 (GatedDeltaNet) vs Layer 3 (FullAttn) of Qwen3.5-2B.
2. Computes exact SVD of L22 MLP (gate/up/down) and L16 MLP LoRA deltas (dW = scale * B @ A).
3. Projects decision-token activations across 4 Balatro prompts (2 hand-play, 2 shop-buying) onto the top-8
   singular vectors of L22.mlp.down_proj to test whether hand-play and shop-buying share or separate directions.
4. Tests zero-training surgical weight-space edits on L22 MLP (rank-k truncation & individual singular-value scaling).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.balatro_text import SYSTEM_PROMPT

LORA_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\runs\qwen35_2b_ambition10k_sft\lora")
OUT_JSON = Path(r"<USER_HOME>\.gemini\antigravity\brain\<CONV_ID>\scratch\mechinterp_l22_svd.json")


def exact_lora_svd(lora_layer: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact (U, S, Vh) of dW = scale * (B @ A) via reduced QR (fast & exact)."""
    A = lora_layer.lora_A["default"].weight.detach().float()  # (r, in)
    B = lora_layer.lora_B["default"].weight.detach().float()  # (out, r)
    scale = float(lora_layer.scaling["default"])
    Qb, Rb = torch.linalg.qr(B, mode="reduced")
    Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
    M = (Rb @ Ra.T) * scale
    Um, S, Vhm = torch.linalg.svd(M, full_matrices=False)
    U = Qb @ Um        # (out, r)
    Vh = Vhm @ Qa.T    # (r, in)
    return U, S, Vh


def inspect_architecture(base_model: nn.Module) -> dict[str, Any]:
    inner = getattr(base_model, "model", base_model)
    layers = inner.layers
    arch: dict[str, Any] = {"num_layers": len(layers), "layer0_gdn": [], "layer3_fullattn": []}
    for idx, key in [(0, "layer0_gdn"), (3, "layer3_fullattn")]:
        for name, mod in layers[idx].named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d)):
                arch[key].append({
                    "name": name,
                    "type": type(mod).__name__,
                    "shape": list(mod.weight.shape),
                })
    print("=== EXACT QWEN3.5-2B LAYER MODULES ===", flush=True)
    print("Layer 0 (GatedDeltaNet):", flush=True)
    for m in arch["layer0_gdn"]:
        print(f"  {m['name']:30s} {m['type']:8s} {m['shape']}", flush=True)
    print("Layer 3 (FullAttn):", flush=True)
    for m in arch["layer3_fullattn"]:
        print(f"  {m['name']:30s} {m['type']:8s} {m['shape']}", flush=True)
    return arch


@torch.no_grad()
def run_probe() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_id = "Qwen/Qwen3.5-2B"

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    arch = inspect_architecture(base)

    model = PeftModel.from_pretrained(base, str(LORA_DIR))
    model.eval()

    layers = model.base_model.model.model.layers

    # 1. Inspect singular value spectra of L22 MLP & L16 MLP
    svd_summary: dict[str, Any] = {}
    for li in [16, 22]:
        for proj_name in ["gate_proj", "up_proj", "down_proj"]:
            mod = getattr(layers[li].mlp, proj_name)
            U, S, Vh = exact_lora_svd(mod)
            p = (S ** 2) / (S.pow(2).sum() + 1e-12)
            erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
            top6_energy = float(p[:6].sum().item())
            key = f"L{li}.mlp.{proj_name}"
            svd_summary[key] = {
                "erank": round(erank, 2),
                "top6_energy_pct": round(100.0 * top6_energy, 1),
                "top8_sv": [round(float(x), 3) for x in S[:8].tolist()],
            }
            print(f"  {key:20s} | erank={erank:4.2f} | top6_energy={100*top6_energy:5.1f}% | top6_sv={svd_summary[key]['top8_sv'][:6]}", flush=True)

    # 2. Four concrete Balatro prompts (2 hand-play, 2 shop)
    tasks = [
        {
            "name": "hand_flush",
            "group": "hand",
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
            "name": "hand_discard_draw",
            "group": "hand",
            "state": (
                "PHASE: selecting_hand | Ante 2/8 | Round 4 | Small Blind (800) | Chips: 0/800 | Hands: 4 | Discards: 3 | Money: $8\n"
                "JOKERS (1/5): [0] Jolly Joker [+M] (+8 Mult if played hand contains a Pair)\n"
                "HAND (8): [0] 2S [1] 4H [2] 6D [3] 8C [4] 10S [5] QH [6] AD [7] 3C\n"
                "LEGAL TOOLS: play_hand, discard"
            ),
            "prefix": "<think>\nAnte 2, need 800, no Pair yet for Jolly Joker. Discard low junk to dig for Pair/high cards.\n</think>\n<tool_call>\n{\"name\": \"",
            "good_tok": "discard",
            "bad_tok": "play",
        },
        {
            "name": "shop_supernova",
            "group": "shop",
            "state": (
                "PHASE: shop | Ante 1/8 | Round 1 | Money: $10 | Reroll: $5\n"
                "JOKERS (0/5): none\n"
                "HandLevels: all Lv1\n"
                "SHOP CARDS: [0] Supernova ($5, [+M] Hand played mult); [1] Red Card ($5)\n"
                "VOUCHERS: [0] Clearance Sale ($10)\n"
                "BOOSTERS: [0] Buffoon Pack ($4); [1] Jumbo Standard Pack ($6)\n"
                "LEGAL TOOLS: buy_card(0), buy_card(1), redeem_voucher(0), open_booster(0), open_booster(1), reroll, next_round"
            ),
            "prefix": "<think>\nAnte 1, $10, Jokers 0/5. Buy [0] Supernova ($5, Hand played mult) to scale build.\n</think>\n<tool_call>\n{\"name\": \"",
            "good_tok": "buy",
            "bad_tok": "next",
        },
        {
            "name": "shop_xmult_buy",
            "group": "shop",
            "state": (
                "PHASE: shop | Ante 4/8 | Round 10 | Money: $18 | Reroll: $5\n"
                "JOKERS (2/5): [0] Green Joker [+M] (+18 Mult); [1] Blue Joker [+C] (+104 Chips)\n"
                "HandLevels: Pair Lv3\n"
                "SHOP CARDS: [0] Cavendish ($4, [xM] X3 Mult); [1] Ice Cream ($5, [+C])\n"
                "VOUCHERS: [0] Overstock ($10)\n"
                "BOOSTERS: [0] Arcana Pack ($4)\n"
                "LEGAL TOOLS: buy_card(0), buy_card(1), redeem_voucher(0), open_booster(0), reroll, next_round"
            ),
            "prefix": "<think>\nAnte 4, $18, strong +Mult and +Chips already. [0] Cavendish ($4, [xM] X3 Mult) is a massive xMult finisher!\n</think>\n<tool_call>\n{\"name\": \"",
            "good_tok": "buy",
            "bad_tok": "next",
        },
    ]

    encoded = []
    for t in tasks:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t["state"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + t["prefix"]
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        gid = tok.encode(t["good_tok"], add_special_tokens=False)[0]
        bid = tok.encode(t["bad_tok"], add_special_tokens=False)[0]
        encoded.append((t, ids, gid, bid))

    # 3. Capture decision-token input activations to L22.mlp.down_proj and project onto top-8 singular vectors
    U22, S22, Vh22 = exact_lora_svd(layers[22].mlp.down_proj)
    U22, S22, Vh22 = U22.to(device), S22.to(device), Vh22.to(device)

    sv_activations: dict[str, list[float]] = {}
    baseline_margins: dict[str, float] = {}

    captured: dict[str, torch.Tensor] = {}
    def cap_hook(module, inp, out):
        captured["x"] = inp[0][0, -1, :].detach().float()

    h = layers[22].mlp.down_proj.register_forward_hook(cap_hook)
    for t, ids, gid, bid in encoded:
        logits = model(input_ids=ids).logits[0, -1, :]
        baseline_margins[t["name"]] = round(float((logits[gid] - logits[bid]).item()), 3)
        x = captured["x"]  # (intermediate_size,)
        # Contribution magnitude of each singular component i: s_i * (v_i^T x)
        proj = (Vh22[:8] @ x) * S22[:8]
        sv_activations[t["name"]] = [round(float(v), 4) for v in proj.tolist()]
    h.remove()

    print("\n=== L22.mlp.down_proj TOP-8 SINGULAR COMPONENT ACTIVATIONS (s_i * v_i^T x) ===", flush=True)
    for name, vals in sv_activations.items():
        print(f"  {name:18s} (margin={baseline_margins[name]:+6.2f}) | sv0..7 = {vals}", flush=True)

    # Cosine similarity between hand-play and shop-buying in the L22 top-8 SV space
    h_vec = (torch.tensor(sv_activations["hand_flush"]) + torch.tensor(sv_activations["hand_discard_draw"])) / 2
    s_vec = (torch.tensor(sv_activations["shop_supernova"]) + torch.tensor(sv_activations["shop_xmult_buy"])) / 2
    cos_hs = float(torch.nn.functional.cosine_similarity(h_vec.unsqueeze(0), s_vec.unsqueeze(0)).item())
    print(f"  Cosine(hand_avg, shop_avg) in L22 down_proj top-8 SV space = {cos_hs:+.3f}", flush=True)

    # 4. Zero-training surgical weight-space edits on L22 MLP (rank-k truncation & scaling)
    # Save original LoRA A, B for L22 MLP (gate/up/down)
    orig_l22 = {}
    svd_l22 = {}
    for pname in ["gate_proj", "up_proj", "down_proj"]:
        mod = getattr(layers[22].mlp, pname)
        orig_l22[pname] = (
            mod.lora_A["default"].weight.data.clone(),
            mod.lora_B["default"].weight.data.clone(),
        )
        U, S, Vh = exact_lora_svd(mod)
        svd_l22[pname] = (U.to(device), S.to(device), Vh.to(device), float(mod.scaling["default"]))

    def set_l22_from_svd(sv_transform) -> None:
        for pname in ["gate_proj", "up_proj", "down_proj"]:
            mod = getattr(layers[22].mlp, pname)
            U, S, Vh, scale = svd_l22[pname]
            S_new = sv_transform(S.clone())
            # Factor dW = U diag(S_new) Vh = scale * (B_new @ A_new)
            # Set A_new = diag(sqrt(S_new / scale)) @ Vh, B_new = U @ diag(sqrt(S_new / scale))
            s_root = torch.sqrt(torch.clamp(S_new, min=0.0) / scale)
            A_new = (s_root.unsqueeze(1) * Vh).to(mod.lora_A["default"].weight.dtype)
            B_new = (U * s_root.unsqueeze(0)).to(mod.lora_B["default"].weight.dtype)
            mod.lora_A["default"].weight.data.copy_(A_new)
            mod.lora_B["default"].weight.data.copy_(B_new)

    def eval_all() -> dict[str, float]:
        out = {}
        for t, ids, gid, bid in encoded:
            logits = model(input_ids=ids).logits[0, -1, :]
            out[t["name"]] = round(float((logits[gid] - logits[bid]).item()), 3)
        return out

    experiments: dict[str, Any] = {}
    print("\n=== ZERO-TRAINING SURGICAL WEIGHT-SPACE EDITS ON L22 MLP ===", flush=True)
    # (a) Rank-k truncation
    for k in [0, 1, 2, 4, 6, 8, 32]:
        def trunc(S, kk=k):
            if kk == 0:
                return torch.zeros_like(S)
            S[kk:] = 0.0
            return S
        set_l22_from_svd(trunc)
        res = eval_all()
        experiments[f"rank_{k}"] = res
        print(f"  L22 MLP rank={k:2d} | {res}", flush=True)

    # (b) Amplify top-6 singular values (keeping tail intact)
    for mult in [1.25, 1.5, 2.0]:
        def boost(S, mm=mult):
            S[:6] *= mm
            return S
        set_l22_from_svd(boost)
        res = eval_all()
        experiments[f"top6_x{mult}"] = res
        print(f"  L22 MLP top6 x{mult:<4} | {res}", flush=True)

    # (c) Single-SV ablation (drop sv0 alone, sv1 alone, sv2 alone)
    for drop_i in [0, 1, 2, 3]:
        def drop_one(S, di=drop_i):
            S[di] = 0.0
            return S
        set_l22_from_svd(drop_one)
        res = eval_all()
        experiments[f"drop_sv{drop_i}"] = res
        print(f"  L22 MLP drop sv{drop_i} | {res}", flush=True)

    # Restore original
    for pname in ["gate_proj", "up_proj", "down_proj"]:
        mod = getattr(layers[22].mlp, pname)
        mod.lora_A["default"].weight.data.copy_(orig_l22[pname][0])
        mod.lora_B["default"].weight.data.copy_(orig_l22[pname][1])

    out = {
        "architecture": arch,
        "svd_summary": svd_summary,
        "baseline_margins": baseline_margins,
        "l22_down_proj_sv_activations": sv_activations,
        "cosine_hand_vs_shop_top8_sv": round(cos_hs, 4),
        "surgical_edits": experiments,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT_JSON} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    run_probe()
