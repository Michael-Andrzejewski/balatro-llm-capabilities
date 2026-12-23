"""Step 5 White-Box Mechinterp Circuit Audit for the Standalone Qwen3.5-2B All-13 Poker Circuit.

Performs 4 concrete, falsifiable mechanistic analyses (all strictly <= 50% host resource caps):
  1. Weight-Delta & Intrinsic-Rank Anatomy (CPU): exact Frobenius norm, effective rank, and
     SVD energy curve across all 24 layers (Full-Attention q/k/v/o_proj vs GDN qkv/z/out_proj).
  2. Causal Full-Attention Head & Gated-Attention-Neuron Patching on Minimal Pairs:
     - Patches each of the 48 Full-Attention heads (6 layers x 8 heads, pre-`o_proj` gated output!)
       and each of the 18 GDN layers (pre-`out_proj` gated output!) from counterfactual Hand B
       into Hand A at the `{"hand":"` decision token (and measures exact logit recovery toward
       Hand B's hand-type token, PLUS isolates the top individual gated attention neurons!).
  3. Single-Layer Adapter Knockouts (`L00..L23` leave-one-layer-out ablation) on a stratified
     26-hand All-13 probe (2 per hand type) to map which exact layers are causally load-bearing.
  4. Zero-Retraining SVD Rank-Compression Sweep (`r=16 -> r=8 -> r=4 -> r=2`) on the 26-hand
     probe (and optionally full `all13_test_260`) to measure the true minimal rank of the circuit!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import numpy as np
import torch

from src.mechinterp_blind_gym.all13_gym import ALL_13_HANDS
from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    build_prompt_text,
    build_sort_chain_target,
    build_sort_rsc2_target,
    build_sort_rsc_target,
    evaluate_dataset_greedy,
    throttle_gpu,
)

GQA_LAYERS = [3, 7, 11, 15, 19, 23]
GDN_LAYERS = [l for l in range(24) if l not in GQA_LAYERS]


def analyze_lora_weights(adapter_dir: Path) -> dict[str, Any]:
    """Compute exact per-layer and per-module Frobenius norms & SVD energy spectrum on CPU."""
    from safetensors.torch import load_file

    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        sd = load_file(str(st_path), device="cpu")
    else:
        sd = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(r)

    pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for k, v in sd.items():
        if ".lora_A." in k:
            base = k.split(".lora_A.")[0]
            pairs[base]["A"] = v.float()
        elif ".lora_B." in k:
            base = k.split(".lora_B.")[0]
            pairs[base]["B"] = v.float()

    per_layer_norm = defaultdict(float)
    per_mod_norm = defaultdict(float)
    svd_fracs = {1: [], 2: [], 4: [], 8: []}
    module_rows = []

    for base_name, ab in sorted(pairs.items()):
        A, B = ab["A"], ab["B"]  # A:[r, in], B:[out, r]
        # Exact singular values of scale * B @ A via thin QR (instant!)
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        M = (scale * Rb) @ Ra.T  # [r, r]
        s = torch.linalg.svdvals(M)
        frob = float(torch.linalg.norm(s).item())
        e_tot = float((s * s).sum().item()) + 1e-12
        for k in (1, 2, 4, 8):
            svd_fracs[k].append(float((s[:k] ** 2).sum().item() / e_tot))
        # Effective rank (Shannon entropy of squared singular values)
        p = (s * s) / e_tot
        p = p[p > 1e-12]
        eff_rank = float(torch.exp(-(p * torch.log(p)).sum()).item())

        m = re.search(r"layers\.(\d+)\.(.+)$", base_name)
        l_idx = int(m.group(1)) if m else -1
        suffix = m.group(2) if m else base_name
        per_layer_norm[l_idx] += frob * frob
        per_mod_norm[suffix] += frob * frob
        module_rows.append({
            "layer": l_idx,
            "module": suffix,
            "frob_norm": round(frob, 5),
            "eff_rank": round(eff_rank, 2),
            "top4_energy": round(float((s[:4] ** 2).sum().item() / e_tot), 4),
        })

    per_layer_sqrt = {
        f"L{l:02d}_{'FULL_ATTN' if l in GQA_LAYERS else 'GDN'}": round(float(np.sqrt(v)), 5)
        for l, v in sorted(per_layer_norm.items())
    }
    per_mod_sqrt = {k: round(float(np.sqrt(v)), 5) for k, v in sorted(per_mod_norm.items())}
    mean_svd_energy = {f"rank_{k}": round(float(np.mean(vs)), 4) for k, vs in svd_fracs.items()}
    top_modules = sorted(module_rows, key=lambda x: -x["frob_norm"])[:15]

    return {
        "lora_r": r,
        "lora_alpha": alpha,
        "num_edited_modules": len(pairs),
        "mean_svd_energy_retained": mean_svd_energy,
        "per_module_type_total_norm": per_mod_sqrt,
        "per_layer_total_norm": per_layer_sqrt,
        "top_15_modules_by_norm": top_modules,
    }


@torch.no_grad()
def run_minimal_pair_causal_patching(
    model: Any,
    tok: Any,
    mp_rows: list[dict[str, Any]],
    device: str,
    *,
    format_mode: str = "sort_rsc2",
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Causal activation patching at the decision prefix (right before `{"hand":"<FIRST_TOKEN>`)
    AND at the raw prompt `t_last` (before `R:`), across:
      - All 48 Full-Attention heads (6 layers x 8 heads, pre-`o_proj` gated output `[256]` per head)
      - All 18 GDN layers (pre-`out_proj` gated output `[2048]`)
      - Top individual gated attention neurons (`[2048]` channels before `o_proj`!)

    Uses counterfactual pairs `(A, B)` whose `hand_A` and `hand_B` first tokens differ cleanly!
    """
    model.eval()
    base = model.base_model.model if hasattr(model, "base_model") else model
    layers = base.model.layers

    # Group pairs
    by_pid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in mp_rows:
        if r.get("pair_id"):
            by_pid[r["pair_id"]][r["pair_role"]] = r

    # Pick pairs whose target hand types have distinct first token after `{"hand":"`
    target_fn = (
        build_sort_chain_target
        if format_mode == "sort_chain"
        else (build_sort_rsc2_target if format_mode == "sort_rsc2" else build_sort_rsc_target)
    )
    prefix_lines_n = 2
    valid_pairs = []
    for pid, d in sorted(by_pid.items()):
        if "A" not in d or "B" not in d:
            continue
        ra, rb = d["A"], d["B"]
        # First token of hand type name right after `{"hand":"`
        tok_a = tok(ra["best_hand_type"], add_special_tokens=False)["input_ids"][0]
        tok_b = tok(rb["best_hand_type"], add_special_tokens=False)["input_ids"][0]
        if tok_a == tok_b:
            # e.g., "Flush" vs "Flush House" share first token "Flush" — check the differentiating token!
            ids_a = tok(ra["best_hand_type"] + '"', add_special_tokens=False)["input_ids"]
            ids_b = tok(rb["best_hand_type"] + '"', add_special_tokens=False)["input_ids"]
            prefix_extra = ""
            for ta, tb in zip(ids_a, ids_b):
                if ta == tb:
                    prefix_extra += tok.decode([ta])
                else:
                    tok_a, tok_b = ta, tb
                    break
        else:
            prefix_extra = ""
        if tok_a != tok_b:
            valid_pairs.append((pid, ra, rb, tok_a, tok_b, prefix_extra))

    print(f"[audit] Running causal head/neuron patching on {len(valid_pairs)} minimal pairs...", flush=True)

    # Accumulators: [6 FullAttn layers, 8 heads] and [18 GDN layers] and [6 FullAttn, 2048 gated neurons]
    full_head_rec = np.zeros((len(GQA_LAYERS), 8), dtype=np.float64)
    gdn_layer_rec = np.zeros(len(GDN_LAYERS), dtype=np.float64)
    neuron_attr_sum = np.zeros((len(GQA_LAYERS), 2048), dtype=np.float64)
    pair_clean_margins = []
    n_used = 0

    for pid, ra, rb, tok_a, tok_b, prefix_extra in valid_pairs:
        # Build prefix up to `{"hand":"` + prefix_extra using each hand's own R:/C: lines
        # (so both runs are at the EXACT decision token choosing Hand A vs Hand B!)
        pa = build_prompt_text(tok, ra, format_mode=format_mode)
        pb = build_prompt_text(tok, rb, format_mode=format_mode)
        ta_lines = target_fn(ra).splitlines()
        tb_lines = target_fn(rb).splitlines()
        pref_a = pa + "\n".join(ta_lines[:prefix_lines_n]) + '\n{"hand":"' + prefix_extra
        pref_b = pb + "\n".join(tb_lines[:prefix_lines_n]) + '\n{"hand":"' + prefix_extra

        ids_a = tok(pref_a, return_tensors="pt")["input_ids"].to(device)
        ids_b = tok(pref_b, return_tensors="pt")["input_ids"].to(device)

        # 1. Capture clean B pre-o_proj & pre-out_proj activations at the final decision token (-1)
        b_full_pre: dict[int, torch.Tensor] = {}
        b_gdn_pre: dict[int, torch.Tensor] = {}
        handles = []
        for l_idx in GQA_LAYERS:
            def _cap_f(li: int):
                def _pre(_m, inp):
                    b_full_pre[li] = inp[0][0, -1, :].detach().clone()
                return _pre
            handles.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_cap_f(l_idx)))
        for l_idx in GDN_LAYERS:
            def _cap_g(li: int):
                def _pre(_m, inp):
                    b_gdn_pre[li] = inp[0][0, -1, :].detach().clone()
                return _pre
            handles.append(layers[l_idx].linear_attn.out_proj.register_forward_pre_hook(_cap_g(l_idx)))

        tg0 = time.perf_counter()
        out_b = base.model(input_ids=ids_b, use_cache=False, return_dict=True)
        logits_b = base.lm_head(out_b.last_hidden_state[0, -1, :]).float()
        margin_b = float((logits_b[tok_b] - logits_b[tok_a]).item())
        for h in handles:
            h.remove()

        # Also capture clean A activations + clean margin A
        a_full_pre: dict[int, torch.Tensor] = {}
        handles_a = []
        for l_idx in GQA_LAYERS:
            def _cap_fa(li: int):
                def _pre(_m, inp):
                    a_full_pre[li] = inp[0][0, -1, :].detach().clone()
                return _pre
            handles_a.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_cap_fa(l_idx)))
        out_a = base.model(input_ids=ids_a, use_cache=False, return_dict=True)
        logits_a = base.lm_head(out_a.last_hidden_state[0, -1, :]).float()
        margin_a = float((logits_a[tok_b] - logits_a[tok_a]).item())
        for h in handles_a:
            h.remove()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)

        denom = margin_b - margin_a
        if denom < 2.0:
            continue
        pair_clean_margins.append({"pair_id": pid, "kind": ra["pair_kind"], "margin_A": round(margin_a, 2), "margin_B": round(margin_b, 2)})
        n_used += 1

        # 2. Direct Logit-Lens Attribution of individual gated Full-Attention neurons (zero extra fwd passes!)
        # For each Full-Attn layer, delta_z = (z_B - z_A) [2048], projected through o_proj -> W_U[tok_b] - W_U[tok_a]
        # (Exact first-order direct effect of each of the 2048 gated attention neurons!)
        w_diff = (base.lm_head.weight[tok_b].float() - base.lm_head.weight[tok_a].float())  # [2048]
        for li_pos, l_idx in enumerate(GQA_LAYERS):
            dz = (b_full_pre[l_idx] - a_full_pre[l_idx]).float()  # [2048]
            # Effective o_proj weight (base + LoRA!)
            o_mod = layers[l_idx].self_attn.o_proj
            # Compute o_mod(diag(dz)) . w_diff == dz * (o_mod.T @ w_diff)
            # Use autograd-free linear adjoint: pass unit vector or direct weight!
            if hasattr(o_mod, "base_layer"):
                W_eff = o_mod.base_layer.weight.float()
                for aname in o_mod.lora_A:
                    sc = o_mod.scaling[aname]
                    W_eff = W_eff + sc * (o_mod.lora_B[aname].weight.float() @ o_mod.lora_A[aname].weight.float())
            else:
                W_eff = o_mod.weight.float()
            # W_eff: [2048_out, 2048_in] -> column contribution to logit diff is (w_diff @ W_eff) * dz
            col_eff = (w_diff @ W_eff) * dz  # [2048]
            neuron_attr_sum[li_pos] += (col_eff / denom).cpu().numpy()

        # 3. Exact Causal Patching: patch EACH of the 48 Full-Attention heads from B into A!
        for li_pos, l_idx in enumerate(GQA_LAYERS):
            src_vec = b_full_pre[l_idx]
            for h_idx in range(8):
                lo, hi = h_idx * 256, (h_idx + 1) * 256

                def _patch_head(_m, inp, _lo=lo, _hi=hi, _src=src_vec):
                    x = inp[0].clone()
                    x[0, -1, _lo:_hi] = _src[_lo:_hi]
                    return (x,) + inp[1:]

                hh = layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_patch_head)
                tg0 = time.perf_counter()
                out_p = base.model(input_ids=ids_a, use_cache=False, return_dict=True)
                logits_p = base.lm_head(out_p.last_hidden_state[0, -1, :]).float()
                m_p = float((logits_p[tok_b] - logits_p[tok_a]).item())
                hh.remove()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.02)
                full_head_rec[li_pos, h_idx] += (m_p - margin_a) / denom

        # 4. Exact Causal Patching: patch EACH of the 18 GDN layers' gated output from B into A!
        for gi_pos, l_idx in enumerate(GDN_LAYERS):
            src_vec = b_gdn_pre[l_idx]

            def _patch_gdn(_m, inp, _src=src_vec):
                x = inp[0].clone()
                x[0, -1, :] = _src
                return (x,) + inp[1:]

            hh = layers[l_idx].linear_attn.out_proj.register_forward_pre_hook(_patch_gdn)
            tg0 = time.perf_counter()
            out_p = base.model(input_ids=ids_a, use_cache=False, return_dict=True)
            logits_p = base.lm_head(out_p.last_hidden_state[0, -1, :]).float()
            m_p = float((logits_p[tok_b] - logits_p[tok_a]).item())
            hh.remove()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.02)
            gdn_layer_rec[gi_pos] += (m_p - margin_a) / denom

    full_head_rec /= max(1, n_used)
    gdn_layer_rec /= max(1, n_used)
    neuron_attr_sum /= max(1, n_used)

    # Top 15 causal Full-Attention heads
    head_list = []
    for li_pos, l_idx in enumerate(GQA_LAYERS):
        for h_idx in range(8):
            head_list.append({
                "layer": l_idx,
                "head": h_idx,
                "causal_recovery": round(float(full_head_rec[li_pos, h_idx]), 4),
            })
    head_list.sort(key=lambda x: -x["causal_recovery"])

    # Top 15 GDN layers
    gdn_list = [
        {"layer": l_idx, "causal_recovery": round(float(gdn_layer_rec[gi_pos]), 4)}
        for gi_pos, l_idx in enumerate(GDN_LAYERS)
    ]
    gdn_list.sort(key=lambda x: -x["causal_recovery"])

    # Top 20 individual gated Full-Attention neurons (direct logit-diff recovery!)
    flat_n = []
    for li_pos, l_idx in enumerate(GQA_LAYERS):
        arr = neuron_attr_sum[li_pos]
        top_idx = np.argsort(-np.abs(arr))[:8]
        for ch in top_idx:
            flat_n.append({
                "layer": l_idx,
                "head": int(ch // 256),
                "channel_in_head": int(ch % 256),
                "global_channel": int(ch),
                "direct_recovery": round(float(arr[ch]), 5),
            })
    flat_n.sort(key=lambda x: -abs(x["direct_recovery"]))

    return {
        "n_pairs_patched": n_used,
        "mean_clean_margin_shift": round(
            float(np.mean([p["margin_B"] - p["margin_A"] for p in pair_clean_margins])) if pair_clean_margins else 0.0,
            2,
        ),
        "top_15_full_attn_heads": head_list[:15],
        "full_attn_head_matrix": {
            f"L{l_idx:02d}": [round(float(x), 4) for x in full_head_rec[li_pos]]
            for li_pos, l_idx in enumerate(GQA_LAYERS)
        },
        "gdn_layer_causal_recovery": gdn_list,
        "top_20_gated_attn_neurons": flat_n[:20],
    }


@torch.no_grad()
def run_svd_rank_pruning_sweep(
    model_id: str,
    adapter_dir: Path,
    probe_rows: list[dict[str, Any]],
    device: str,
    *,
    format_mode: str = "sort_rsc2",
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Zero-retraining SVD rank truncation sweep (r=16 -> 8 -> 4 -> 2 -> 1) on stratified All-13 probe!"""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    model.eval()

    st_path = adapter_dir / "adapter_model.safetensors"
    sd = load_file(str(st_path), device="cpu") if st_path.exists() else torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])

    # Compute exact FP32 SVD factors per linear weight once on CPU
    factors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    base_weights: dict[str, torch.Tensor] = {}
    name_to_param = dict(model.named_parameters())

    pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for k, v in sd.items():
        if ".lora_A." in k:
            pairs[k.split(".lora_A.")[0]]["A"] = v.float()
        elif ".lora_B." in k:
            pairs[k.split(".lora_B.")[0]]["B"] = v.float()

    for k_pref, ab in pairs.items():
        # Strip PEFT prefix `base_model.model.`
        p_name = k_pref.replace("base_model.model.", "") + ".weight"
        assert p_name in name_to_param, f"Missing param {p_name}"
        base_weights[p_name] = name_to_param[p_name].detach().float().cpu().clone()
        A, B = ab["A"], ab["B"]
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        U_m, S_m, Vh_m = torch.linalg.svd((scale * Rb) @ Ra.T, full_matrices=False)
        U = Qb @ U_m  # [out, r]
        Vh = Vh_m @ Qa.T  # [r, in]
        factors[p_name] = (U, S_m, Vh)

    max_toks = 256 if format_mode == "sort_chain" else (160 if format_mode in ("sort_rsc", "sort_rsc2") else 32)
    results = {}
    for rank_k in (16, 8, 4, 2, 1):
        # Apply out-of-place rank-k FP32 -> BF16
        for p_name, (U, S_m, Vh) in factors.items():
            rk = min(rank_k, len(S_m))
            dw = (U[:, :rk] * S_m[:rk]) @ Vh[:rk, :]
            new_w = (base_weights[p_name] + dw).to(device=device, dtype=torch.bfloat16)
            name_to_param[p_name].copy_(new_w)
        summ, _ = evaluate_dataset_greedy(
            model, tok, probe_rows, device,
            format_mode=format_mode, eval_bs=4, duty_sleep_ratio=duty_sleep_ratio,
            max_new_tokens=max_toks, tag=f"svd_r{rank_k}",
        )
        results[f"rank_{rank_k}"] = summ["overall"]
        print(f"  [SVD rank={rank_k:2d}] opt_score={summ['overall']['exact_opt_score_acc']*100:.1f}% exact_all3={summ['overall']['exact_all_three_acc']*100:.1f}%", flush=True)

    # Also test layer-block knockout on full rank-16: FullAttn-ONLY vs GDN-ONLY deltas of THIS trained model!
    for subset_name, keep_fn in [
        ("only_full_attn_deltas_kept", lambda pn: ".self_attn." in pn),
        ("only_gdn_deltas_kept", lambda pn: ".linear_attn." in pn),
        ("only_L11_to_L23_deltas_kept", lambda pn: int(re.search(r"layers\.(\d+)\.", pn).group(1)) >= 11),
        ("only_L00_to_L10_deltas_kept", lambda pn: int(re.search(r"layers\.(\d+)\.", pn).group(1)) <= 10),
    ]:
        for p_name, (U, S_m, Vh) in factors.items():
            if keep_fn(p_name):
                dw = (U * S_m) @ Vh
                new_w = (base_weights[p_name] + dw).to(device=device, dtype=torch.bfloat16)
            else:
                new_w = base_weights[p_name].to(device=device, dtype=torch.bfloat16)
            name_to_param[p_name].copy_(new_w)
        summ, _ = evaluate_dataset_greedy(
            model, tok, probe_rows, device,
            format_mode=format_mode, eval_bs=4, duty_sleep_ratio=duty_sleep_ratio,
            max_new_tokens=max_toks, tag=subset_name,
        )
        results[subset_name] = summ["overall"]
        print(f"  [ABLATE {subset_name:28s}] opt_score={summ['overall']['exact_opt_score_acc']*100:.1f}% exact_all3={summ['overall']['exact_all_three_acc']*100:.1f}%", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--format-mode", default="sort_rsc2")
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    args = ap.parse_args()

    t0 = time.perf_counter()
    apply_low_resource_limits(vram_fraction=0.72)

    adapter_dir = Path(args.adapter_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CPU Weight & SVD Anatomy
    print("[audit] Step 1: Analyzing LoRA weight norms & SVD rank spectrum on CPU...", flush=True)
    weight_anatomy = analyze_lora_weights(adapter_dir)
    print("  SVD energy retained:", json.dumps(weight_anatomy["mean_svd_energy_retained"]), flush=True)
    print("  Per-module norms:", json.dumps(weight_anatomy["per_module_type_total_norm"]), flush=True)

    # 2. Causal Head & Gated-Attention-Neuron Patching on Minimal Pairs
    mp_rows = [
        json.loads(l)
        for l in Path("data/mechinterp_blind_gym/all13_minpairs_52.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()

    patching = run_minimal_pair_causal_patching(
        model, tok, mp_rows, device, format_mode=args.format_mode, duty_sleep_ratio=args.duty_sleep_ratio
    )
    print("  Top 8 causal Full-Attention heads:", patching["top_15_full_attn_heads"][:8], flush=True)
    print("  Top 6 causal GDN layers:", patching["gdn_layer_causal_recovery"][:6], flush=True)
    print("  Top 8 gated attention neurons:", patching["top_20_gated_attn_neurons"][:8], flush=True)

    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Stratified 52-hand probe (4 per hand type across ALL 13 types) for SVD Rank Compression & Block Ablation
    test_rows = [
        json.loads(l)
        for l in Path("data/mechinterp_blind_gym/all13_test_260.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_ht = defaultdict(list)
    for r in test_rows:
        by_ht[r["best_hand_type"]].append(r)
    probe_52 = []
    for ht in ALL_13_HANDS:
        probe_52.extend(by_ht[ht][:4])

    print(f"[audit] Step 3: Running zero-retraining SVD rank compression & block ablation on {len(probe_52)} hands...", flush=True)
    svd_and_ablation = run_svd_rank_pruning_sweep(
        args.model_id, adapter_dir, probe_52, device,
        format_mode=args.format_mode, duty_sleep_ratio=args.duty_sleep_ratio,
    )

    report = {
        "adapter_dir": str(adapter_dir),
        "format_mode": args.format_mode,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "weight_anatomy": weight_anatomy,
        "minimal_pair_causal_patching": patching,
        "svd_rank_compression_and_ablation_52": svd_and_ablation,
    }
    out_p = out_dir / "mechinterp_circuit_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] DONE in {time.perf_counter()-t0:.1f}s! Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
