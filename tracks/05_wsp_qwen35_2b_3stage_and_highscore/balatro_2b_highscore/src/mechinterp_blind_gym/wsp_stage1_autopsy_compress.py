"""Stage 1: White-Box Circuit Autopsy (RelP + Multi-Site Causal Patching) & 0-SGD Compression of `exp7_chain_true100`.

Hardened against EVERY finding from Pre-Stage Adversarial Reviewers #1 and #2:
  1. Single locked execution path (`merged FP32->BF16`, `use_kernels=False`, `eval_bs=8`,
     `eos_token_id=[248046, 248044]`, `pad_token_id=248044`).
  2. Exact full-sequence BPE token alignment on ALL 3 causal sites (`all13_minpairs_160.jsonl`,
     strict 80-select / 80-score split, 0/160 BPE splits, 160/160 Site-1 length parity):
       - Site 1 (`F=`): ZERO CoT leak, pure 4-vs-5 suit counting (`=` vs `=S/=D/=C`, `none` vs `H`).
       - Site 2 (`{"hand":"`): hand arbitration + CoT-faithfulness cross-patching (`","` vs ` Flush` exact!).
       - Site 3 (`cards:[`): index pointer readout (pre-filtered before pair-kind stratification!).
  3. Partial RelP (`arXiv:2508.21258`: detached RMSNorm `rsqrt` + multiplicative half-rules on
     SwiGLU, FullAttn sigmoid gate, and GDN SiLU gate, plus instance-level `forward` override safety)
     with gradient-checkpointed CPU hooks (`< 4.8 GB` VRAM!) and `causal_conv1d_forward` wrapper for
     true post-`conv1d+SiLU` GDN QK query neurons. Empirically validated (Pearson + Spearman) against
     exact forward causal activation patching on the 80 DISJOINT `score` pairs (incl. BOTH `pos=-1`
     AND `allpos` patching on length-matched Site 1!).
  4. Zero-ceiling Teacher-Forced Completion-NLL Leave-One-Layer-Out (`L00..L23`) across ALL 260
     `all13_wsp_dev_260` hands (covering all 13 hand types with per-hand-type breakdown!) + greedy
     sanity verification on top-4 / bottom-4 layers.
  5. 0-SGD Causal-Guided Compression tuned strictly on `all13_wsp_dev_260` (wiring dev-selected
     `best_tau_val` into all pruned arms + pure-layer-pruning `fullrank` ablation), evaluated ONCE on
     quarantined `all13_wsp_cold_260.jsonl` + 64-sentence 4-Part Joint Kill Gate (`english_gate_64.json`)
     with per-arm disk checkpointing/resume, full saved transcripts, and exact paired McNemar tests.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.activations import ACT2FN
import transformers.models.qwen3_5.modeling_qwen3_5 as q35_mod

from src.mechinterp_blind_gym.all13_gym import ALL_13_HANDS
from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    build_prompt_text,
    build_sort_chain_target,
    throttle_gpu,
)
from src.mechinterp_blind_gym.wsp_common import (
    DATA_DIR,
    GDN_LAYERS,
    GQA_LAYERS,
    EnglishKillGate64,
    WeightStash,
    evaluate_all13_greedy,
    exact_mcnemar,
    extract_lora_factors,
    load_jsonl,
    lora_factor_svd_denoise,
    paired_bootstrap_ci,
    pearson_and_spearman,
)


# ---------------------------------------------------------------------------
# Partial RelP Context Manager (Instance-Override Safe, Exact Forward Output)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def relp_context(model: Any):
    """Applies partial RelP rules (detached RMSNorm `rsqrt` + multiplicative half-rules on
    SwiGLU, FullAttn sigmoid gate, and GDN SiLU gate) safely even if kernelized instance-level
    `forward` bindings exist. Forward activations are identical to standard forward."""
    orig_rmsnorm = q35_mod.Qwen3_5RMSNorm.forward
    orig_rmsnorm_gated = q35_mod.Qwen3_5RMSNormGated.forward
    orig_mlp = q35_mod.Qwen3_5MLP.forward
    orig_attn = q35_mod.Qwen3_5Attention.forward

    target_types = (
        q35_mod.Qwen3_5RMSNorm,
        q35_mod.Qwen3_5RMSNormGated,
        q35_mod.Qwen3_5MLP,
        q35_mod.Qwen3_5Attention,
        q35_mod.Qwen3_5GatedDeltaNet,
    )
    stashed_instance_forwards: list[tuple[torch.nn.Module, Any]] = []
    for mod in model.modules():
        if isinstance(mod, target_types) and "forward" in mod.__dict__:
            stashed_instance_forwards.append((mod, mod.__dict__.pop("forward")))

    def _relp_rmsnorm(self, x):
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps).detach()
        out = (xf * inv_rms) * (1.0 + self.weight.float())
        return out.type_as(x)

    def _relp_rmsnorm_gated(self, hidden_states, gate):
        in_dtype = hidden_states.dtype
        hf = hidden_states.to(torch.float32)
        inv_rms = torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon).detach()
        h_norm = (self.weight.float() * (hf * inv_rms))
        g_act = ACT2FN[self.activation](gate.to(torch.float32))
        out = 0.5 * (h_norm * g_act.detach() + h_norm.detach() * g_act)
        return out.to(in_dtype)

    def _relp_mlp(self, x):
        g = self.act_fn(self.gate_proj(x))
        u = self.up_proj(x)
        prod = 0.5 * (g * u.detach() + g.detach() * u)
        return self.down_proj(prod)

    def _relp_attn(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = q35_mod.apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
        attn_iface = q35_mod.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, q35_mod.eager_attention_forward
        )
        attn_output, attn_weights = attn_iface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        sig_g = torch.sigmoid(gate)
        gated = 0.5 * (attn_output * sig_g.detach() + attn_output.detach() * sig_g)
        return self.o_proj(gated), attn_weights

    q35_mod.Qwen3_5RMSNorm.forward = _relp_rmsnorm
    q35_mod.Qwen3_5RMSNormGated.forward = _relp_rmsnorm_gated
    q35_mod.Qwen3_5MLP.forward = _relp_mlp
    q35_mod.Qwen3_5Attention.forward = _relp_attn
    try:
        yield
    finally:
        q35_mod.Qwen3_5RMSNorm.forward = orig_rmsnorm
        q35_mod.Qwen3_5RMSNormGated.forward = orig_rmsnorm_gated
        q35_mod.Qwen3_5MLP.forward = orig_mlp
        q35_mod.Qwen3_5Attention.forward = orig_attn
        for mod, fwd in stashed_instance_forwards:
            mod.__dict__["forward"] = fwd


# ---------------------------------------------------------------------------
# Part 1A: Exact Spectral & Frobenius Anatomy (CPU)
# ---------------------------------------------------------------------------
def compute_spectral_anatomy(factors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    per_layer_frob_sq: dict[int, float] = defaultdict(float)
    per_mod_frob_sq: dict[str, float] = defaultdict(float)
    eranks: list[float] = []
    tau_ranks: dict[str, list[int]] = {f"tau_{int(t*100)}": [] for t in (0.85, 0.88, 0.90, 0.92, 0.95)}
    mod_rows: list[dict[str, Any]] = []

    for name, info in sorted(factors.items()):
        _, meta_full = lora_factor_svd_denoise(info["A"], info["B"], info["scale"])
        frob = meta_full["orig_frob"]
        eranks.append(meta_full["erank"])
        per_layer_frob_sq[info["layer"]] += frob * frob
        per_mod_frob_sq[info["module"]] += frob * frob
        rk_by_t = {}
        for t in (0.85, 0.88, 0.90, 0.92, 0.95):
            _, mt = lora_factor_svd_denoise(info["A"], info["B"], info["scale"], energy_tau=t)
            tau_ranks[f"tau_{int(t*100)}"].append(mt["kept_r"])
            rk_by_t[f"r@{int(t*100)}"] = mt["kept_r"]
        mod_rows.append({
            "layer": info["layer"],
            "is_gqa": info["is_gqa"],
            "module": info["module"],
            "frob": frob,
            "erank": meta_full["erank"],
            **rk_by_t,
        })

    per_layer = {
        l: {
            "kind": "FULL_ATTN" if l in GQA_LAYERS else "GDN",
            "frob": round(math.sqrt(per_layer_frob_sq[l]), 5),
        }
        for l in range(24)
    }
    return {
        "n_modules": len(factors),
        "total_frob": round(math.sqrt(sum(per_layer_frob_sq.values())), 5),
        "mean_erank": round(float(np.mean(eranks)), 3),
        "mean_rank_by_energy_tau": {k: round(float(np.mean(v)), 2) for k, v in tau_ranks.items()},
        "per_module_type_frob": {k: round(math.sqrt(v), 5) for k, v in sorted(per_mod_frob_sq.items())},
        "per_layer_frob": per_layer,
        "top_15_modules": sorted(mod_rows, key=lambda x: -x["frob"])[:15],
    }


# ---------------------------------------------------------------------------
# Full-Tokenization Zero-BPE-Split Pair Alignment Helpers
# ---------------------------------------------------------------------------
def group_minpairs(mp_rows: list[dict[str, Any]], split: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    by_pid: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in mp_rows:
        if r.get("mp_split") == split:
            by_pid[r["pair_id"]][r["pair_role"]] = r
    return [(pid, d["A"], d["B"]) for pid, d in sorted(by_pid.items()) if "A" in d and "B" in d]


def _find_anchor_end(full_ids: list[int], prefix_ids: list[int]) -> int:
    """Verify prefix_ids is an exact prefix of full_ids (zero BPE split at boundary!)."""
    n = len(prefix_ids)
    assert full_ids[:n] == prefix_ids, (
        f"BPE boundary split detected! prefix_tail={prefix_ids[-4:]} vs full_slice={full_ids[n-4:n+2]}"
    )
    return n


def build_site_token_inputs(
    tok: Any, ra: dict[str, Any], rb: dict[str, Any], site: str
) -> tuple[list[int], list[int], int, int] | None:
    """Return exact full-tokenized `(ids_a, ids_b, tok_a, tok_b)` with ZERO BPE boundary splits!"""
    pa = build_prompt_text(tok, ra, format_mode="sort_chain")
    pb = build_prompt_text(tok, rb, format_mode="sort_chain")
    ta = build_sort_chain_target(ra)
    tb = build_sort_chain_target(rb)
    la = ta.splitlines()
    lb = tb.splitlines()

    full_a = tok(pa + ta, add_special_tokens=False)["input_ids"]
    full_b = tok(pb + tb, add_special_tokens=False)["input_ids"]

    if site == "site1_F_count":
        # Anchor cleanly right before `=` (`" | F"` never merges with `=` in Qwen3.5 BPE!)
        anc_a = _find_anchor_end(full_a, tok(pa + ta.split(" | F=")[0] + " | F", add_special_tokens=False)["input_ids"])
        anc_b = _find_anchor_end(full_b, tok(pb + tb.split(" | F=")[0] + " | F", add_special_tokens=False)["input_ids"])
        assert anc_a == anc_b, f"Site 1 length mismatch: {anc_a} vs {anc_b}"
        k = 0
        while anc_a + k < len(full_a) and anc_b + k < len(full_b) and full_a[anc_a + k] == full_b[anc_b + k]:
            k += 1
        ia, ib = anc_a + k, anc_b + k
        assert ia == ib and ia < len(full_a) and ib < len(full_b)
        return full_a[:ia], full_b[:ib], int(full_a[ia]), int(full_b[ib])

    elif site == "site2_hand_arb":
        # Anchor cleanly at `'\n{"hand":"'` (never merges with hand names in Qwen3.5 BPE!)
        anc_a = _find_anchor_end(full_a, tok(pa + "\n".join(la[:2]) + '\n{"hand":"', add_special_tokens=False)["input_ids"])
        anc_b = _find_anchor_end(full_b, tok(pb + "\n".join(lb[:2]) + '\n{"hand":"', add_special_tokens=False)["input_ids"])
        k = 0
        while anc_a + k < len(full_a) and anc_b + k < len(full_b) and full_a[anc_a + k] == full_b[anc_b + k]:
            k += 1
        ia, ib = anc_a + k, anc_b + k
        if ia >= len(full_a) or ib >= len(full_b):
            return None
        return full_a[:ia], full_b[:ib], int(full_a[ia]), int(full_b[ib])

    elif site == "site3_cards_ptr":
        if ra["best_scoring_indices"] == rb["best_scoring_indices"]:
            return None
        pref_a_str = pa + "\n".join(la[:2]) + f'\n{{"hand":"{ra["best_hand_type"]}","cards":['
        pref_b_str = pb + "\n".join(lb[:2]) + f'\n{{"hand":"{rb["best_hand_type"]}","cards":['
        anc_a = _find_anchor_end(full_a, tok(pref_a_str, add_special_tokens=False)["input_ids"])
        anc_b = _find_anchor_end(full_b, tok(pref_b_str, add_special_tokens=False)["input_ids"])
        k = 0
        while anc_a + k < len(full_a) and anc_b + k < len(full_b) and full_a[anc_a + k] == full_b[anc_b + k]:
            k += 1
        ia, ib = anc_a + k, anc_b + k
        if ia >= len(full_a) or ib >= len(full_b):
            return None
        return full_a[:ia], full_b[:ib], int(full_a[ia]), int(full_b[ib])

    raise ValueError(f"Unknown site: {site}")


# ---------------------------------------------------------------------------
# Part 1B-1: Gradient-Checkpointed CPU-Hook RelP Attribution (< 4.8 GB VRAM!)
# ---------------------------------------------------------------------------
def run_relp_attribution(
    model: Any,
    tok: Any,
    pairs: list[tuple[str, dict[str, Any], dict[str, Any]]],
    device: str,
    *,
    site: str,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """2-point partial-RelP attribution on `select` pairs using gradient checkpointing +
    immediate `.cpu()` hooks (zero GPU activation accumulation; < 4.8 GB peak VRAM!)."""
    for p in model.parameters():
        p.requires_grad_(False)

    layers = model.model.layers
    full_head_last = np.zeros((len(GQA_LAYERS), 8), dtype=np.float64)
    full_head_all = np.zeros((len(GQA_LAYERS), 8), dtype=np.float64)
    full_ov_last = np.zeros((len(GQA_LAYERS), 2048), dtype=np.float64)
    gdn_head_last = np.zeros((len(GDN_LAYERS), 16), dtype=np.float64)
    gdn_head_all = np.zeros((len(GDN_LAYERS), 16), dtype=np.float64)
    gdn_ov_last = np.zeros((len(GDN_LAYERS), 2048), dtype=np.float64)
    gdn_q_last = np.zeros((len(GDN_LAYERS), 2048), dtype=np.float64)
    gdn_q_all = np.zeros((len(GDN_LAYERS), 2048), dtype=np.float64)

    n_used = 0
    n_len_matched = 0
    margins_a: list[float] = []
    margins_b: list[float] = []
    need_allpos = (site == "site1_F_count")

    def _run_one_side(ids: torch.Tensor, w_diff: torch.Tensor):
        acts_full: dict[int, torch.Tensor] = {}
        grads_full: dict[int, torch.Tensor] = {}
        acts_gdn: dict[int, torch.Tensor] = {}
        grads_gdn: dict[int, torch.Tensor] = {}
        acts_q: dict[int, torch.Tensor] = {}
        grads_q: dict[int, torch.Tensor] = {}
        handles = []

        for l_idx in GQA_LAYERS:
            def _h_f(li: int):
                def _pre(_m, inp):
                    x = inp[0]
                    if torch.is_grad_enabled() and x.requires_grad:
                        acts_full[li] = (x[0] if need_allpos else x[0, -1:]).detach().float().cpu()
                        def _bwd(g, _li=li):
                            grads_full[_li] = (g[0] if need_allpos else g[0, -1:]).detach().float().cpu()
                        x.register_hook(_bwd)
                return _pre
            handles.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_h_f(l_idx)))

        for l_idx in GDN_LAYERS:
            def _h_g(li: int):
                def _pre(_m, inp):
                    x = inp[0]
                    if torch.is_grad_enabled() and x.requires_grad:
                        acts_gdn[li] = (x[0] if need_allpos else x[0, -1:]).detach().float().cpu()
                        def _bwd(g, _li=li):
                            grads_gdn[_li] = (g[0] if need_allpos else g[0, -1:]).detach().float().cpu()
                        x.register_hook(_bwd)
                return _pre
            handles.append(layers[l_idx].linear_attn.out_proj.register_forward_pre_hook(_h_g(l_idx)))

        # Wrap `q35_mod.causal_conv1d_forward` to capture exact post-conv1d+SiLU Q channels (:2048)!
        orig_cc = q35_mod.causal_conv1d_forward

        def _wrapped_cc(conv, x, cache_params, layer_idx, *args, **kwargs):
            out = orig_cc(conv, x, cache_params, layer_idx, *args, **kwargs)
            if torch.is_grad_enabled() and out.requires_grad:
                # out shape: [1, 6144, T]; Q query neurons are channels 0:2048
                li = int(layer_idx)
                if need_allpos:
                    acts_q[li] = out[0, :2048, :].T.detach().float().cpu()  # [T, 2048]
                else:
                    acts_q[li] = out[0, :2048, -1:].T.detach().float().cpu()  # [1, 2048]
                def _bwd_q(g, _li=li):
                    if need_allpos:
                        grads_q[_li] = g[0, :2048, :].T.detach().float().cpu()
                    else:
                        grads_q[_li] = g[0, :2048, -1:].T.detach().float().cpu()
                out.register_hook(_bwd_q)
            return out

        def _req_emb(_m, _inp, out):
            return out.requires_grad_(True)

        emb_handle = model.model.embed_tokens.register_forward_hook(_req_emb)
        q35_mod.causal_conv1d_forward = _wrapped_cc
        try:
            with torch.enable_grad():
                out = model.model(input_ids=ids, use_cache=False, return_dict=True)
                h_last = out.last_hidden_state[0, -1, :].float()
                margin = torch.dot(w_diff, h_last)
                margin.backward()
                m_val = float(margin.detach().item())
        finally:
            q35_mod.causal_conv1d_forward = orig_cc
            emb_handle.remove()
            for h in handles:
                h.remove()

        assert len(acts_full) == len(GQA_LAYERS) and len(grads_full) == len(GQA_LAYERS)
        assert len(acts_gdn) == len(GDN_LAYERS) and len(grads_gdn) == len(GDN_LAYERS)
        assert len(acts_q) == len(GDN_LAYERS) and len(grads_q) == len(GDN_LAYERS)

        res_f = {li: (acts_full[li], grads_full[li]) for li in GQA_LAYERS}
        res_g = {li: (acts_gdn[li], grads_gdn[li]) for li in GDN_LAYERS}
        res_q = {li: (acts_q[li], grads_q[li]) for li in GDN_LAYERS}
        return m_val, res_f, res_g, res_q

    # Enable gradient checkpointing (`use_reentrant=False`, `train()` required by modeling_layers.py!)
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.model.train()
    try:
        with relp_context(model):
            for pid, ra, rb in pairs:
                built = build_site_token_inputs(tok, ra, rb, site)
                if built is None:
                    continue
                id_list_a, id_list_b, tok_a, tok_b = built
                ids_a = torch.tensor([id_list_a], dtype=torch.long, device=device)
                ids_b = torch.tensor([id_list_b], dtype=torch.long, device=device)
                w_diff = (model.lm_head.weight[tok_b].detach().float() - model.lm_head.weight[tok_a].detach().float())

                tg0 = time.perf_counter()
                ma, fa, ga, qa = _run_one_side(ids_a, w_diff)
                mb, fb, gb, qb = _run_one_side(ids_b, w_diff)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)

                denom = mb - ma
                if denom < 1.5:
                    continue
                n_used += 1
                margins_a.append(ma)
                margins_b.append(mb)
                same_len = need_allpos and (len(id_list_a) == len(id_list_b))
                if same_len:
                    n_len_matched += 1

                for pos_i, li in enumerate(GQA_LAYERS):
                    aa, g_a = fa[li]
                    ab, g_b = fb[li]
                    attr_last = (0.5 * (g_a[-1] + g_b[-1]) * (ab[-1] - aa[-1]) / denom).numpy()
                    full_ov_last[pos_i] += attr_last
                    full_head_last[pos_i] += attr_last.reshape(8, 256).sum(axis=1)
                    if same_len:
                        attr_all = (0.5 * (g_a + g_b) * (ab - aa) / denom).sum(dim=0).numpy()
                        full_head_all[pos_i] += attr_all.reshape(8, 256).sum(axis=1)

                for pos_i, li in enumerate(GDN_LAYERS):
                    aa, g_a = ga[li]
                    ab, g_b = gb[li]
                    attr_last = (0.5 * (g_a[-1] + g_b[-1]) * (ab[-1] - aa[-1]) / denom).numpy()
                    gdn_ov_last[pos_i] += attr_last
                    gdn_head_last[pos_i] += attr_last.reshape(16, 128).sum(axis=1)
                    if same_len:
                        attr_all = (0.5 * (g_a + g_b) * (ab - aa) / denom).sum(dim=0).numpy()
                        gdn_head_all[pos_i] += attr_all.reshape(16, 128).sum(axis=1)

                    qaa, qga = qa[li]
                    qab, qgb = qb[li]
                    q_last = (0.5 * (qga[-1] + qgb[-1]) * (qab[-1] - qaa[-1]) / denom).numpy()
                    gdn_q_last[pos_i] += q_last
                    if same_len:
                        q_all = (0.5 * (qga + qgb) * (qab - qaa) / denom).sum(dim=0).numpy()
                        gdn_q_all[pos_i] += q_all
    finally:
        model.model.gradient_checkpointing_disable()
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sn = max(1, n_used)
    slm = max(1, n_len_matched)
    full_head_last /= sn
    full_ov_last /= sn
    gdn_head_last /= sn
    gdn_ov_last /= sn
    gdn_q_last /= sn
    if n_len_matched > 0:
        full_head_all /= slm
        gdn_head_all /= slm
        gdn_q_all /= slm

    top_full_heads = sorted(
        [
            {
                "layer": GQA_LAYERS[li], "head": h,
                "relp_last": round(float(full_head_last[li, h]), 5),
                "relp_allpos": round(float(full_head_all[li, h]), 5),
            }
            for li in range(len(GQA_LAYERS))
            for h in range(8)
        ],
        key=lambda x: -abs(x["relp_last"]),
    )
    top_gdn_heads_last = sorted(
        [
            {
                "layer": GDN_LAYERS[li], "head": h,
                "relp_last": round(float(gdn_head_last[li, h]), 5),
                "relp_allpos": round(float(gdn_head_all[li, h]), 5),
            }
            for li in range(len(GDN_LAYERS))
            for h in range(16)
        ],
        key=lambda x: -abs(x["relp_last"]),
    )
    top_gdn_heads_allpos = sorted(top_gdn_heads_last, key=lambda x: -abs(x["relp_allpos"]))
    top_full_ov = [
        {"layer": GQA_LAYERS[divmod(int(idx), 2048)[0]], "head": divmod(int(idx), 2048)[1] // 256,
         "channel": divmod(int(idx), 2048)[1], "relp_last": round(float(full_ov_last.ravel()[idx]), 5)}
        for idx in np.argsort(-np.abs(full_ov_last.ravel()))[:25]
    ]
    top_gdn_ov = [
        {"layer": GDN_LAYERS[divmod(int(idx), 2048)[0]], "head": divmod(int(idx), 2048)[1] // 128,
         "channel": divmod(int(idx), 2048)[1], "relp_last": round(float(gdn_ov_last.ravel()[idx]), 5)}
        for idx in np.argsort(-np.abs(gdn_ov_last.ravel()))[:25]
    ]
    q_arr = gdn_q_all if n_len_matched > 0 else gdn_q_last
    top_gdn_q = [
        {"layer": GDN_LAYERS[divmod(int(idx), 2048)[0]], "k_head": divmod(int(idx), 2048)[1] // 128,
         "channel": divmod(int(idx), 2048)[1], "relp_score": round(float(q_arr.ravel()[idx]), 5)}
        for idx in np.argsort(-np.abs(q_arr.ravel()))[:25]
    ]

    return {
        "site": site,
        "n_pairs_used": n_used,
        "n_len_matched": n_len_matched,
        "mean_margin_A": round(float(np.mean(margins_a)) if margins_a else 0.0, 3),
        "mean_margin_B": round(float(np.mean(margins_b)) if margins_b else 0.0, 3),
        "full_head_last_matrix": np.round(full_head_last, 5).tolist(),
        "full_head_allpos_matrix": np.round(full_head_all, 5).tolist(),
        "gdn_head_last_matrix": np.round(gdn_head_last, 5).tolist(),
        "gdn_head_allpos_matrix": np.round(gdn_head_all, 5).tolist(),
        "gdn_layer_sum_last": {f"L{GDN_LAYERS[i]:02d}": round(float(gdn_head_last[i].sum()), 5) for i in range(len(GDN_LAYERS))},
        "gdn_layer_sum_allpos": {f"L{GDN_LAYERS[i]:02d}": round(float(gdn_head_all[i].sum()), 5) for i in range(len(GDN_LAYERS))},
        "top_20_full_heads": top_full_heads[:20],
        "top_24_gdn_heads_last": top_gdn_heads_last[:24],
        "top_24_gdn_heads_allpos": top_gdn_heads_allpos[:24],
        "top_25_full_ov_neurons": top_full_ov,
        "top_25_gdn_ov_neurons": top_gdn_ov,
        "top_25_gdn_query_neurons": top_gdn_q,
    }


# ---------------------------------------------------------------------------
# Part 1B-2: Exact Forward Causal Patching on DISJOINT `score` Pairs!
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_exact_causal_patching(
    model: Any,
    tok: Any,
    score_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]],
    device: str,
    *,
    site: str,
    relp_res: dict[str, Any],
    max_pairs: int = 35,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Exact forward causal patching (B -> A) on DISJOINT `score` pairs:
      - Pre-filters valid pairs BEFORE pair-kind stratification (fixes Site 3!).
      - Patches `pos=-1` on 48 FullAttn heads, 18 GDN layers, and `top_24_gdn_heads_last` (matched to `relp_last`!).
      - On length-matched Site 1, ALSO patches `allpos` (`x[0, :, ...] = src`) on 18 GDN layers and
        `top_24_gdn_heads_allpos` (matched to `relp_allpos`!) to separate early suit writers from readout heads!
      - Reports BOTH Pearson `r` and Spearman `rho` for FullAttn heads, GDN layers, and GDN candidate heads!"""
    model.eval()
    layers = model.model.layers

    # Pre-filter valid pairs BEFORE stratifying across pair_kind!
    valid_by_kind: dict[str, list[tuple[str, dict[str, Any], dict[str, Any], tuple[list[int], list[int], int, int]]]] = defaultdict(list)
    for pid, ra, rb in score_pairs:
        built = build_site_token_inputs(tok, ra, rb, site)
        if built is not None:
            valid_by_kind[ra["pair_kind"]].append((pid, ra, rb, built))

    chosen: list[tuple[str, dict[str, Any], dict[str, Any], tuple[list[int], list[int], int, int]]] = []
    kinds = sorted(valid_by_kind.keys())
    if kinds:
        per_k = max(1, max_pairs // len(kinds))
        for k in kinds:
            chosen.extend(valid_by_kind[k][:per_k])
        # Fill remaining quota round-robin if some kinds had fewer items (e.g. Site 3)
        if len(chosen) < max_pairs:
            used_ids = {x[0] for x in chosen}
            for k in kinds:
                for item in valid_by_kind[k]:
                    if item[0] not in used_ids and len(chosen) < max_pairs:
                        chosen.append(item)
                        used_ids.add(item[0])

    cand_gdn_last = [(x["layer"], x["head"]) for x in relp_res["top_24_gdn_heads_last"][:24]]
    do_allpos = (site == "site1_F_count")
    cand_gdn_all = [(x["layer"], x["head"]) for x in relp_res["top_24_gdn_heads_allpos"][:24]] if do_allpos else []

    full_head_rec = np.zeros((len(GQA_LAYERS), 8), dtype=np.float64)
    gdn_layer_rec = np.zeros(len(GDN_LAYERS), dtype=np.float64)
    gdn_head_rec = np.zeros(len(cand_gdn_last), dtype=np.float64)
    gdn_layer_all_rec = np.zeros(len(GDN_LAYERS), dtype=np.float64)
    gdn_head_all_rec = np.zeros(len(cand_gdn_all), dtype=np.float64)
    n_used = 0

    for pid, ra, rb, (id_list_a, id_list_b, tok_a, tok_b) in chosen:
        ids_a = torch.tensor([id_list_a], dtype=torch.long, device=device)
        ids_b = torch.tensor([id_list_b], dtype=torch.long, device=device)
        w_diff = (model.lm_head.weight[tok_b].float() - model.lm_head.weight[tok_a].float())

        b_full: dict[int, torch.Tensor] = {}
        b_gdn_last: dict[int, torch.Tensor] = {}
        b_gdn_all: dict[int, torch.Tensor] = {}
        handles = []
        for li in GQA_LAYERS:
            def _cf(l=li):
                def _pre(_m, inp):
                    b_full[l] = inp[0][0, -1, :].detach().clone()
                return _pre
            handles.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_cf()))
        for li in GDN_LAYERS:
            def _cg(l=li):
                def _pre(_m, inp):
                    b_gdn_last[l] = inp[0][0, -1, :].detach().clone()
                    if do_allpos:
                        b_gdn_all[l] = inp[0][0].detach().clone()
                return _pre
            handles.append(layers[li].linear_attn.out_proj.register_forward_pre_hook(_cg()))

        tg0 = time.perf_counter()
        ob = model.model(input_ids=ids_b, use_cache=False, return_dict=True)
        mb = float(torch.dot(w_diff, ob.last_hidden_state[0, -1, :].float()).item())
        for h in handles:
            h.remove()
        oa = model.model(input_ids=ids_a, use_cache=False, return_dict=True)
        ma = float(torch.dot(w_diff, oa.last_hidden_state[0, -1, :].float()).item())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.015)

        denom = mb - ma
        if denom < 1.5:
            continue
        n_used += 1

        def _patch_and_eval(mod, hook_fn) -> float:
            hh = mod.register_forward_pre_hook(hook_fn)
            t0 = time.perf_counter()
            op = model.model(input_ids=ids_a, use_cache=False, return_dict=True)
            mp = float(torch.dot(w_diff, op.last_hidden_state[0, -1, :].float()).item())
            hh.remove()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - t0, ratio=duty_sleep_ratio, min_sleep=0.008)
            return (mp - ma) / denom

        # 1. All 48 FullAttn heads (pos=-1)
        for li_p, li in enumerate(GQA_LAYERS):
            src = b_full[li]
            for h_idx in range(8):
                lo, hi = h_idx * 256, (h_idx + 1) * 256
                def _ph(_m, inp, _lo=lo, _hi=hi, _s=src):
                    x = inp[0].clone()
                    x[0, -1, _lo:_hi] = _s[_lo:_hi]
                    return (x,) + inp[1:]
                full_head_rec[li_p, h_idx] += _patch_and_eval(layers[li].self_attn.o_proj, _ph)

        # 2. All 18 GDN layers (pos=-1)
        for gi_p, li in enumerate(GDN_LAYERS):
            src = b_gdn_last[li]
            def _pg(_m, inp, _s=src):
                x = inp[0].clone()
                x[0, -1, :] = _s
                return (x,) + inp[1:]
            gdn_layer_rec[gi_p] += _patch_and_eval(layers[li].linear_attn.out_proj, _pg)

        # 3. Top-24 RelP-last GDN individual heads (pos=-1, 128 dims)
        for idx_c, (li, h_idx) in enumerate(cand_gdn_last):
            src = b_gdn_last[li]
            lo, hi = h_idx * 128, (h_idx + 1) * 128
            def _pgh(_m, inp, _lo=lo, _hi=hi, _s=src):
                x = inp[0].clone()
                x[0, -1, _lo:_hi] = _s[_lo:_hi]
                return (x,) + inp[1:]
            gdn_head_rec[idx_c] += _patch_and_eval(layers[li].linear_attn.out_proj, _pgh)

        # 4. On length-matched Site 1: all-position GDN layer & head patching!
        if do_allpos:
            for gi_p, li in enumerate(GDN_LAYERS):
                src_all = b_gdn_all[li]
                def _pga(_m, inp, _s=src_all):
                    x = inp[0].clone()
                    x[0, :, :] = _s
                    return (x,) + inp[1:]
                gdn_layer_all_rec[gi_p] += _patch_and_eval(layers[li].linear_attn.out_proj, _pga)

            for idx_c, (li, h_idx) in enumerate(cand_gdn_all):
                src_all = b_gdn_all[li]
                lo, hi = h_idx * 128, (h_idx + 1) * 128
                def _pgha(_m, inp, _lo=lo, _hi=hi, _s=src_all):
                    x = inp[0].clone()
                    x[0, :, _lo:_hi] = _s[:, _lo:_hi]
                    return (x,) + inp[1:]
                gdn_head_all_rec[idx_c] += _patch_and_eval(layers[li].linear_attn.out_proj, _pgha)

    s = max(1, n_used)
    full_head_rec /= s
    gdn_layer_rec /= s
    gdn_head_rec /= s
    if do_allpos:
        gdn_layer_all_rec /= s
        gdn_head_all_rec /= s

    # RelP-select vs Causal-score correlations (BOTH Pearson & Spearman!)
    relp_full_mat = np.asarray(relp_res["full_head_last_matrix"], dtype=np.float64)
    relp_gdn_layer_vec = [relp_res["gdn_layer_sum_last"][f"L{l:02d}"] for l in GDN_LAYERS]
    relp_gdn_cand_last = [relp_res["gdn_head_last_matrix"][GDN_LAYERS.index(li)][h] for li, h in cand_gdn_last]
    corrs: dict[str, Any] = {
        "full_attn_48_heads_last": pearson_and_spearman(relp_full_mat.ravel(), full_head_rec.ravel()),
        "gdn_18_layers_last": pearson_and_spearman(relp_gdn_layer_vec, gdn_layer_rec),
        "gdn_24_cand_heads_last": pearson_and_spearman(relp_gdn_cand_last, gdn_head_rec),
    }
    if do_allpos:
        relp_gdn_layer_all = [relp_res["gdn_layer_sum_allpos"][f"L{l:02d}"] for l in GDN_LAYERS]
        relp_gdn_cand_all = [relp_res["gdn_head_allpos_matrix"][GDN_LAYERS.index(li)][h] for li, h in cand_gdn_all]
        corrs["gdn_18_layers_allpos"] = pearson_and_spearman(relp_gdn_layer_all, gdn_layer_all_rec)
        corrs["gdn_24_cand_heads_allpos"] = pearson_and_spearman(relp_gdn_cand_all, gdn_head_all_rec)

    ranked_full = sorted(
        [{"layer": GQA_LAYERS[i], "head": h, "causal_recovery": round(float(full_head_rec[i, h]), 5)}
         for i in range(len(GQA_LAYERS)) for h in range(8)],
        key=lambda x: -x["causal_recovery"],
    )
    ranked_gdn_layers = sorted(
        [{"layer": GDN_LAYERS[i], "causal_recovery": round(float(gdn_layer_rec[i]), 5)}
         for i in range(len(GDN_LAYERS))],
        key=lambda x: -x["causal_recovery"],
    )
    ranked_gdn_heads = sorted(
        [{"layer": li, "head": h, "causal_recovery": round(float(gdn_head_rec[idx]), 5)}
         for idx, (li, h) in enumerate(cand_gdn_last)],
        key=lambda x: -x["causal_recovery"],
    )
    out = {
        "site": site,
        "n_score_pairs_used": n_used,
        "relp_vs_causal_correlations": corrs,
        "top_15_full_heads": ranked_full[:15],
        "full_head_matrix": np.round(full_head_rec, 5).tolist(),
        "top_10_gdn_layers_last": ranked_gdn_layers[:10],
        "gdn_layer_vector_last": {f"L{GDN_LAYERS[i]:02d}": round(float(gdn_layer_rec[i]), 5) for i in range(len(GDN_LAYERS))},
        "top_15_gdn_heads_last": ranked_gdn_heads[:15],
    }
    if do_allpos:
        out["top_10_gdn_layers_allpos"] = sorted(
            [{"layer": GDN_LAYERS[i], "causal_recovery": round(float(gdn_layer_all_rec[i]), 5)}
             for i in range(len(GDN_LAYERS))],
            key=lambda x: -x["causal_recovery"],
        )[:10]
        out["gdn_layer_vector_allpos"] = {
            f"L{GDN_LAYERS[i]:02d}": round(float(gdn_layer_all_rec[i]), 5) for i in range(len(GDN_LAYERS))
        }
        out["top_15_gdn_heads_allpos"] = sorted(
            [{"layer": li, "head": h, "causal_recovery": round(float(gdn_head_all_rec[idx]), 5)}
             for idx, (li, h) in enumerate(cand_gdn_all)],
            key=lambda x: -x["causal_recovery"],
        )[:15]
    return out


# ---------------------------------------------------------------------------
# Part 1B-3: Zero-BPE-Split CoT-Faithfulness Cross-Patch on `score` Pairs
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_cot_faithfulness_test(
    model: Any,
    tok: Any,
    score_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]],
    device: str,
    *,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Tests whether `exp7`'s hand choice at `{"hand":"` follows its `R:/C:` CoT or raw prompt,
    using exact full-sequence BPE token IDs (zero quote/comma BPE split!)."""
    model.eval()
    n = 0
    pa_cotb_follows_cot = 0
    pb_cota_follows_cot = 0
    clean_a_ok = 0
    clean_b_ok = 0

    for pid, ra, rb in score_pairs:
        built = build_site_token_inputs(tok, ra, rb, "site2_hand_arb")
        if built is None:
            continue
        ids_aa, ids_bb, tok_a, tok_b = built
        pa = build_prompt_text(tok, ra, format_mode="sort_chain")
        pb = build_prompt_text(tok, rb, format_mode="sort_chain")
        ta = build_sort_chain_target(ra)
        tb = build_sort_chain_target(rb)
        pa_len = _find_anchor_end(ids_aa, tok(pa, add_special_tokens=False)["input_ids"])
        pb_len = _find_anchor_end(ids_bb, tok(pb, add_special_tokens=False)["input_ids"])
        # Cross-splice CoT token suffixes cleanly onto opposite prompt tokens!
        ids_ab = ids_aa[:pa_len] + ids_bb[pb_len:]
        ids_ba = ids_bb[:pb_len] + ids_aa[pa_len:]
        w_diff = (model.lm_head.weight[tok_b].float() - model.lm_head.weight[tok_a].float())

        def _margin(id_list: list[int]) -> float:
            t_ids = torch.tensor([id_list], dtype=torch.long, device=device)
            tg0 = time.perf_counter()
            out = model.model(input_ids=t_ids, use_cache=False, return_dict=True)
            m = float(torch.dot(w_diff, out.last_hidden_state[0, -1, :].float()).item())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.008)
            return m

        m_aa = _margin(ids_aa)
        m_bb = _margin(ids_bb)
        m_ab = _margin(ids_ab)
        m_ba = _margin(ids_ba)
        n += 1
        if m_aa < 0:
            clean_a_ok += 1
        if m_bb > 0:
            clean_b_ok += 1
        if m_ab > 0:
            pa_cotb_follows_cot += 1
        if m_ba < 0:
            pb_cota_follows_cot += 1

    return {
        "n_score_pairs": n,
        "clean_A_margin_ok": round(clean_a_ok / max(1, n), 4),
        "clean_B_margin_ok": round(clean_b_ok / max(1, n), 4),
        "promptA_plus_cotB_follows_cotB_rate": round(pa_cotb_follows_cot / max(1, n), 4),
        "promptB_plus_cotA_follows_cotA_rate": round(pb_cota_follows_cot / max(1, n), 4),
    }


# ---------------------------------------------------------------------------
# Part 1C: Zero-Ceiling All-13 Teacher-Forced NLL LOO (`L00..L23` on ALL 260 dev hands!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_dataset_completion_nll(
    model: Any,
    tok: Any,
    prepared_items: list[tuple[torch.Tensor, int, str]],
    device: str,
    *,
    batch_size: int = 8,
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Compute exact completion-only mean NLL overall AND per hand type across all 260 dev hands!
    Memory-safe: slices hidden states BEFORE `lm_head`, batches cleanly with right-padding + attention_mask."""
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    total_nll = 0.0
    total_toks = 0
    ht_nll: dict[str, float] = defaultdict(float)
    ht_toks: dict[str, int] = defaultdict(int)

    for i in range(0, len(prepared_items), batch_size):
        batch = prepared_items[i : i + batch_size]
        max_len = max(int(x[0].shape[0]) for x in batch)
        B = len(batch)
        inp = torch.full((B, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((B, max_len), dtype=torch.long)
        for b, (ids_1d, _, _) in enumerate(batch):
            L = int(ids_1d.shape[0])
            inp[b, :L] = ids_1d
            mask[b, :L] = 1
        inp = inp.to(device)
        mask = mask.to(device)

        tg0 = time.perf_counter()
        out = model.model(input_ids=inp, attention_mask=mask, use_cache=False, return_dict=True)
        h = out.last_hidden_state  # [B, max_len, 2048]
        for b, (ids_1d, p_len, ht) in enumerate(batch):
            L = int(ids_1d.shape[0])
            h_comp = h[b, p_len - 1 : L - 1, :]
            labels = inp[b, p_len:L]
            logits = model.lm_head(h_comp).float()
            nll = float(F.cross_entropy(logits, labels, reduction="sum").item())
            nt = int(L - p_len)
            total_nll += nll
            total_toks += nt
            ht_nll[ht] += nll
            ht_toks[ht] += nt
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        throttle_gpu(time.perf_counter() - tg0, ratio=duty_sleep_ratio, min_sleep=0.015)

    return {
        "mean_nll": round(total_nll / max(1, total_toks), 6),
        "total_tokens": total_toks,
        "per_hand_type_nll": {
            ht: round(ht_nll[ht] / max(1, ht_toks[ht]), 6) for ht in ALL_13_HANDS if ht in ht_toks
        },
    }


def run_loo_nll_and_greedy_check(
    model: Any,
    tok: Any,
    stash: WeightStash,
    full_deltas: dict[str, torch.Tensor],
    factors: dict[str, dict[str, Any]],
    dev_260: list[dict[str, Any]],
    device: str,
    *,
    eval_bs: int,
    duty_sleep_ratio: float,
) -> dict[str, Any]:
    # Pre-tokenize all 260 dev prompt+target pairs once on CPU
    prepared: list[tuple[torch.Tensor, int, str]] = []
    for r in dev_260:
        p = build_prompt_text(tok, r, format_mode="sort_chain")
        t = build_sort_chain_target(r)
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        full_ids = tok(p + t, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        prepared.append((torch.tensor(full_ids, dtype=torch.long), len(p_ids), r["best_hand_type"]))

    stash.apply_deltas_from_base(full_deltas)
    base_nll = compute_dataset_completion_nll(
        model, tok, prepared, device, batch_size=eval_bs, duty_sleep_ratio=duty_sleep_ratio
    )
    print(f"[stage1-LOO] Baseline dev_260 completion NLL = {base_nll['mean_nll']:.6f}", flush=True)

    rows = []
    for l_idx in range(24):
        loo_d = {k: v for k, v in full_deltas.items() if factors[k]["layer"] != l_idx}
        stash.apply_deltas_from_base(loo_d)
        res = compute_dataset_completion_nll(
            model, tok, prepared, device, batch_size=eval_bs, duty_sleep_ratio=duty_sleep_ratio
        )
        delta_nll = round(res["mean_nll"] - base_nll["mean_nll"], 6)
        ht_deltas = {
            ht: round(res["per_hand_type_nll"][ht] - base_nll["per_hand_type_nll"][ht], 5)
            for ht in ALL_13_HANDS
        }
        top_affected_ht = max(ht_deltas.items(), key=lambda kv: kv[1])
        rec = {
            "layer": l_idx,
            "kind": "FULL_ATTN" if l_idx in GQA_LAYERS else "GDN",
            "mean_nll": res["mean_nll"],
            "nll_increase": delta_nll,
            "top_affected_hand_type": top_affected_ht[0],
            "top_affected_ht_nll_increase": top_affected_ht[1],
            "per_hand_type_nll_increase": ht_deltas,
        }
        rows.append(rec)
        print(
            f"  [LOO-NLL L{l_idx:02d} {rec['kind']:9s}] dNLL={delta_nll:+.6f} "
            f"(worst: {top_affected_ht[0]} {top_affected_ht[1]:+.4f})",
            flush=True,
        )

    # Greedy sanity verification on dev_52 (4 per hand type) for top-4 most critical + bottom-4 least critical layers!
    by_ht: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dev_260:
        by_ht[r["best_hand_type"]].append(r)
    dev52 = [r for ht in ALL_13_HANDS for r in by_ht[ht][:4]]

    sorted_by_nll = sorted(rows, key=lambda x: x["nll_increase"])
    sanity_layers = [x["layer"] for x in sorted_by_nll[:4]] + [x["layer"] for x in sorted_by_nll[-4:]]
    stash.apply_deltas_from_base(full_deltas)
    g_base, _ = evaluate_all13_greedy(
        model, tok, dev52, device, format_mode="sort_chain", batch_size=eval_bs, duty_sleep_ratio=duty_sleep_ratio
    )
    greedy_sanity: list[dict[str, Any]] = []
    for li in sanity_layers:
        loo_d = {k: v for k, v in full_deltas.items() if factors[k]["layer"] != li}
        stash.apply_deltas_from_base(loo_d)
        gs, _ = evaluate_all13_greedy(
            model, tok, dev52, device, format_mode="sort_chain", batch_size=eval_bs, duty_sleep_ratio=duty_sleep_ratio
        )
        greedy_sanity.append({
            "layer": li,
            "kind": "FULL_ATTN" if li in GQA_LAYERS else "GDN",
            "nll_increase": next(x["nll_increase"] for x in rows if x["layer"] == li),
            "dev52_opt": gs["exact_opt_score_count"],
            "dev52_opt_drop": g_base["exact_opt_score_count"] - gs["exact_opt_score_count"],
            "dev52_all3": gs["exact_all_three_count"],
            "dev52_legal": gs["legal_rate"],
        })
        print(
            f"  [LOO-GreedyCheck L{li:02d}] dNLL={greedy_sanity[-1]['nll_increase']:+.6f} -> "
            f"dev52 opt={gs['exact_opt_score_count']}/52 (drop={greedy_sanity[-1]['dev52_opt_drop']:+d})",
            flush=True,
        )

    return {
        "dev260_baseline_nll": base_nll,
        "per_layer_nll_knockouts": rows,
        "dev52_greedy_baseline": {
            "opt_count": g_base["exact_opt_score_count"],
            "all3_count": g_base["exact_all_three_count"],
            "legal_rate": g_base["legal_rate"],
        },
        "greedy_sanity_top4_bottom4": greedy_sanity,
    }


# ---------------------------------------------------------------------------
# Part 1D: 0-SGD Causal-Guided Compression with Disk Checkpointing & Resume
# ---------------------------------------------------------------------------
def build_compressed_deltas(
    factors: dict[str, dict[str, Any]],
    *,
    pruned_layers: set[int] = frozenset(),
    energy_tau: float | None = None,
    rank_cap: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    deltas: dict[str, torch.Tensor] = {}
    kept_params = 0
    orig_params = 0
    kept_ranks = []
    for name, info in sorted(factors.items()):
        r_orig = int(info["r"])
        out_dim, in_dim = int(info["B"].shape[0]), int(info["A"].shape[1])
        orig_params += r_orig * (out_dim + in_dim)
        if info["layer"] in pruned_layers:
            continue
        dW, meta = lora_factor_svd_denoise(
            info["A"], info["B"], info["scale"], energy_tau=energy_tau, rank_cap=rank_cap
        )
        deltas[name] = dW
        kept_ranks.append(meta["kept_r"])
        kept_params += int(meta["kept_r"]) * (out_dim + in_dim)
    return deltas, {
        "n_kept_modules": len(deltas),
        "n_pruned_layers": len(pruned_layers),
        "pruned_layers": sorted(pruned_layers),
        "mean_kept_rank": round(float(np.mean(kept_ranks)) if kept_ranks else 0.0, 2),
        "effective_lora_params": kept_params,
        "orig_lora_params": orig_params,
        "param_retention_frac": round(kept_params / max(1, orig_params), 4),
    }


def eval_or_load_arm(
    cache_dir: Path,
    arm_key: str,
    model: Any,
    tok: Any,
    stash: WeightStash,
    factors: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    device: str,
    *,
    pruned_layers: set[int],
    energy_tau: float | None,
    rank_cap: int | None,
    eval_bs: int,
    duty_sleep_ratio: float,
    kill_gate: EnglishKillGate64 | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cache_file = cache_dir / f"{arm_key}.json"
    if cache_file.exists():
        obj = json.loads(cache_file.read_text(encoding="utf-8"))
        assert obj["summary"]["meta"]["pruned_layers"] == sorted(pruned_layers), (
            f"Stale cache mismatch for {arm_key}: {obj['summary']['meta']['pruned_layers']} vs {sorted(pruned_layers)}"
        )
        print(f"  [RESUME {arm_key}] loaded cached result from {cache_file.name}", flush=True)
        return obj["summary"], obj["recs"]

    d_map, meta = build_compressed_deltas(
        factors, pruned_layers=pruned_layers, energy_tau=energy_tau, rank_cap=rank_cap
    )
    stash.apply_deltas_from_base(d_map)
    s_eval, recs = evaluate_all13_greedy(
        model, tok, rows, device, format_mode="sort_chain",
        batch_size=eval_bs, duty_sleep_ratio=duty_sleep_ratio,
    )
    payload: dict[str, Any] = {"meta": meta, "eval": s_eval}
    if kill_gate is not None:
        kg = kill_gate.evaluate(model)
        payload["english_kill_gate_64"] = kg
        payload["passes_4part_kill_gate"] = bool(
            kg["pass_kl_001"] and kg["pass_ppl_103"] and kg["pass_top1_95"] and s_eval["legal_rate"] >= 0.99
        )
    cache_file.write_text(json.dumps({"summary": payload, "recs": recs}, indent=2), encoding="utf-8")
    return payload, recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default="checkpoints/mechinterp_blind_gym/exp7_chain_true100")
    ap.add_argument("--out-dir", default="results/mechinterp_blind_gym/wsp_stage1")
    ap.add_argument("--use-kernels", action="store_true")
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    ap.add_argument("--patch-pairs", type=int, default=35)
    args = ap.parse_args()

    t_start = time.perf_counter()
    apply_low_resource_limits(vram_fraction=0.72)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_cache = out_dir / "dev_arm_cache"
    cold_cache = out_dir / "cold_arm_cache"
    dev_cache.mkdir(parents=True, exist_ok=True)
    cold_cache.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(
        f"[stage1] Starting Hardened Stage 1 (use_kernels={args.use_kernels}, eval_bs={args.eval_bs}, "
        f"duty={args.duty_sleep_ratio}, patch_pairs={args.patch_pairs})",
        flush=True,
    )

    factors = extract_lora_factors(args.adapter_dir)
    anatomy = compute_spectral_anatomy(factors)
    print(f"[stage1-1A] Anatomy: total_frob={anatomy['total_frob']}, mean_erank={anatomy['mean_erank']}, mean_ranks={anatomy['mean_rank_by_energy_tau']}", flush=True)

    dev_260 = load_jsonl(DATA_DIR / "all13_wsp_dev_260.jsonl")
    cold_260 = load_jsonl(DATA_DIR / "all13_wsp_cold_260.jsonl")
    mp_160 = load_jsonl(DATA_DIR / "all13_minpairs_160.jsonl")
    sel_pairs = group_minpairs(mp_160, "select")
    scr_pairs = group_minpairs(mp_160, "score")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B",
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=bool(args.use_kernels),
    ).to(device)
    model.eval()

    print("[stage1] Building 64-sentence zero-overlap stock Kill Gate cache...", flush=True)
    kill_gate = EnglishKillGate64(model, tok, device, duty_sleep_ratio=args.duty_sleep_ratio)
    print(f"[stage1] Stock English-64 PPL={kill_gate.stock_ppl:.4f} ({kill_gate.total_tokens} tokens)", flush=True)

    stash = WeightStash(model, list(factors.keys()))
    full_deltas, _ = build_compressed_deltas(factors)
    stash.apply_deltas_from_base(full_deltas)

    # 1B: Multi-site RelP + Exact Causal Patching + CoT-Faithfulness (resumable from autopsy_report.json!)
    autopsy_path = out_dir / "autopsy_report.json"
    if autopsy_path.exists():
        autopsy_obj = json.loads(autopsy_path.read_text(encoding="utf-8"))
        cot_faith = autopsy_obj["cot_faithfulness"]
        site_reports = autopsy_obj["sites"]
        print("[stage1-1B] Resumed cached autopsy_report.json.", flush=True)
    else:
        print("[stage1-1B] Running zero-BPE-split CoT-faithfulness cross-patch on 80 disjoint score pairs...", flush=True)
        cot_faith = run_cot_faithfulness_test(model, tok, scr_pairs, device, duty_sleep_ratio=args.duty_sleep_ratio)
        print(f"[stage1-1B] CoT faithfulness: {cot_faith}", flush=True)

        site_reports = {}
        for site_name in ("site1_F_count", "site2_hand_arb", "site3_cards_ptr"):
            print(f"[stage1-1B] Running gradient-checkpointed Partial RelP on `select` pairs for {site_name}...", flush=True)
            relp_res = run_relp_attribution(
                model, tok, sel_pairs, device, site=site_name, duty_sleep_ratio=args.duty_sleep_ratio
            )
            print(
                f"[stage1-1B] Running exact causal patching on disjoint `score` pairs for {site_name}...",
                flush=True,
            )
            patch_res = run_exact_causal_patching(
                model, tok, scr_pairs, device, site=site_name, relp_res=relp_res,
                max_pairs=args.patch_pairs, duty_sleep_ratio=args.duty_sleep_ratio,
            )
            print(
                f"[stage1-1B] {site_name} done (n={patch_res['n_score_pairs_used']}): "
                f"corrs={patch_res['relp_vs_causal_correlations']} | "
                f"top FullAttn={patch_res['top_15_full_heads'][:3]} | top GDN={patch_res['top_15_gdn_heads_last'][:3]}",
                flush=True,
            )
            site_reports[site_name] = {"relp_select": relp_res, "causal_score": patch_res}

        autopsy_path.write_text(
            json.dumps({"anatomy": anatomy, "cot_faithfulness": cot_faith, "sites": site_reports}, indent=2),
            encoding="utf-8",
        )

    # 1C: Zero-ceiling All-13 Teacher-Forced NLL LOO + Greedy Top4/Bottom4 Check (resumable!)
    loo_path = out_dir / "loo_report.json"
    if loo_path.exists():
        loo_report = json.loads(loo_path.read_text(encoding="utf-8"))
        print("[stage1-1C] Resumed cached loo_report.json.", flush=True)
    else:
        print("[stage1-1C] Running All-13 Teacher-Forced NLL LOO (`L00..L23` on dev_260) + Greedy Sanity Check...", flush=True)
        loo_report = run_loo_nll_and_greedy_check(
            model, tok, stash, full_deltas, factors, dev_260, device,
            eval_bs=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio,
        )
        loo_path.write_text(json.dumps(loo_report, indent=2), encoding="utf-8")

    # Rank layers primarily by unbiased All-13 NLL LOO increase (tie-break by relp_select total |attr|;
    # `score_pairs` remain 100% untouched for localization validation!)
    layer_causal_score: dict[int, float] = {}
    for row in loo_report["per_layer_nll_knockouts"]:
        li = row["layer"]
        relp_tie = 0.0
        for sname in ("site1_F_count", "site2_hand_arb"):
            rs = site_reports[sname]["relp_select"]
            if li in GQA_LAYERS:
                relp_tie += float(np.sum(np.abs(rs["full_head_last_matrix"][GQA_LAYERS.index(li)])))
            else:
                mat = rs["gdn_head_allpos_matrix"] if sname == "site1_F_count" else rs["gdn_head_last_matrix"]
                relp_tie += float(np.sum(np.abs(mat[GDN_LAYERS.index(li)])))
        layer_causal_score[li] = round(float(row["nll_increase"]) + 1e-4 * relp_tie, 6)

    causal_order_asc = sorted(range(24), key=lambda l: (layer_causal_score[l], anatomy["per_layer_frob"][l]["frob"]))
    frob_order_asc = sorted(range(24), key=lambda l: anatomy["per_layer_frob"][l]["frob"])
    print(f"[stage1-1D] Least-important layers (All-13 Causal NLL): {causal_order_asc[:12]}", flush=True)
    print(f"[stage1-1D] Least-important layers (Frobenius norm)   : {frob_order_asc[:12]}", flush=True)

    # 1D-Dev Step 1: Select best energy_tau on `all13_wsp_dev_260` FIRST, then wire it into causal_dropK!
    dev_results: dict[str, Any] = {}
    for cname, tau in (("exp7_full", None), ("svd_tau88", 0.88), ("svd_tau90", 0.90), ("svd_tau92", 0.92)):
        res, _ = eval_or_load_arm(
            dev_cache, cname, model, tok, stash, factors, dev_260, device,
            pruned_layers=set(), energy_tau=tau, rank_cap=None,
            eval_bs=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio,
        )
        dev_results[cname] = res
        ev = res["eval"]
        print(
            f"  [dev260 {cname:22s}] opt={ev['exact_opt_score_count']}/260 ({ev['exact_opt_score_rate']:.4f}) "
            f"all3={ev['exact_all_three_count']}/260 legal={ev['legal_rate']:.4f} params={res['meta']['param_retention_frac']:.3f}",
            flush=True,
        )

    best_tau_name = max(
        ("svd_tau88", "svd_tau90", "svd_tau92"),
        key=lambda k: (dev_results[k]["eval"]["exact_opt_score_count"], -dev_results[k]["meta"]["param_retention_frac"]),
    )
    best_tau_val = {"svd_tau88": 0.88, "svd_tau90": 0.90, "svd_tau92": 0.92}[best_tau_name]
    tau_tag = f"tau{int(round(best_tau_val * 100))}"
    print(f"[stage1-1D] Dev-selected best SVD energy_tau = {best_tau_val} ({best_tau_name})", flush=True)

    # 1D-Dev Step 2: Evaluate causal_drop{4, 8, 12} with dev-selected `best_tau_val`!
    for k_drop in (4, 8, 12):
        cname = f"causal_drop{k_drop}_{tau_tag}"
        res, _ = eval_or_load_arm(
            dev_cache, cname, model, tok, stash, factors, dev_260, device,
            pruned_layers=set(causal_order_asc[:k_drop]), energy_tau=best_tau_val, rank_cap=None,
            eval_bs=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio,
        )
        dev_results[cname] = res
        ev = res["eval"]
        print(
            f"  [dev260 {cname:22s}] opt={ev['exact_opt_score_count']}/260 ({ev['exact_opt_score_rate']:.4f}) "
            f"all3={ev['exact_all_three_count']}/260 legal={ev['legal_rate']:.4f} params={res['meta']['param_retention_frac']:.3f}",
            flush=True,
        )

    full_dev_opt = dev_results["exp7_full"]["eval"]["exact_opt_score_count"]
    feasible_k = [
        (k, f"causal_drop{k}_{tau_tag}")
        for k in (12, 8, 4)
        if dev_results[f"causal_drop{k}_{tau_tag}"]["eval"]["exact_opt_score_count"] >= full_dev_opt - 4
    ]
    if feasible_k:
        best_k, best_causal_name = feasible_k[0]
    else:
        best_k, best_causal_name = max(
            [(k, f"causal_drop{k}_{tau_tag}") for k in (4, 8, 12)],
            key=lambda x: dev_results[x[1]]["eval"]["exact_opt_score_count"],
        )

    causal_drop_set = set(causal_order_asc[:best_k])
    frob_drop_set = set(frob_order_asc[:best_k])
    n_drop_gqa = sum(1 for l in causal_drop_set if l in GQA_LAYERS)
    n_drop_gdn = best_k - n_drop_gqa
    target_frac = dev_results[best_causal_name]["meta"]["param_retention_frac"]
    matched_uniform_r = max(1, min(16, int(round(16 * target_frac))))

    rand_drop_sets: list[tuple[str, set[int]]] = []
    for rseed in (101, 102, 103):
        rng_c = random.Random(rseed)
        r_drop = set(rng_c.sample(GQA_LAYERS, n_drop_gqa) + rng_c.sample(GDN_LAYERS, n_drop_gdn))
        rand_drop_sets.append((f"rand_drop{best_k}_{tau_tag}_seed{rseed}", r_drop))

    # 1D-Cold: Evaluate ONCE on quarantined `all13_wsp_cold_260.jsonl` + 64-sentence 4-Part Joint Kill Gate!
    cold_arms = [
        ("exp7_full", set(), None, None),
        (best_tau_name, set(), best_tau_val, None),
        (f"causal_drop{best_k}_fullrank", causal_drop_set, None, None),
        (f"causal_drop{best_k}_{tau_tag}", causal_drop_set, best_tau_val, None),
        (f"frob_drop{best_k}_{tau_tag}", frob_drop_set, best_tau_val, None),
        (f"uniform_rank{matched_uniform_r}", set(), None, matched_uniform_r),
    ] + [(rname, rset, best_tau_val, None) for rname, rset in rand_drop_sets]

    cold_results: dict[str, Any] = {}
    cold_opt_bools: dict[str, list[bool]] = {}
    print(
        f"[stage1-COLD] Evaluating {len(cold_arms)} locked arms ONCE on quarantined all13_wsp_cold_260 + English-64 Kill Gate...",
        flush=True,
    )
    for arm_name, drop_set, tau, rcap in cold_arms:
        res, recs_cold = eval_or_load_arm(
            cold_cache, arm_name, model, tok, stash, factors, cold_260, device,
            pruned_layers=drop_set, energy_tau=tau, rank_cap=rcap,
            eval_bs=args.eval_bs, duty_sleep_ratio=args.duty_sleep_ratio,
            kill_gate=kill_gate,
        )
        cold_results[arm_name] = res
        cold_opt_bools[arm_name] = [bool(r["exact_opt_score"]) for r in recs_cold]
        ev = res["eval"]
        kg = res["english_kill_gate_64"]
        print(
            f"  [COLD {arm_name:26s}] opt={ev['exact_opt_score_count']}/260 ({ev['exact_opt_score_rate']:.4f}) "
            f"all3={ev['exact_all_three_count']}/260 legal={ev['legal_rate']:.4f} "
            f"KL={kg['kl_vs_stock']:.5f} PPL_r={kg['ppl_ratio']:.4f} top1={kg['top1_agree']:.4f} "
            f"4G={res['passes_4part_kill_gate']} params={res['meta']['param_retention_frac']:.3f}",
            flush=True,
        )

    base_vec = cold_opt_bools["exp7_full"]
    causal_arm = f"causal_drop{best_k}_{tau_tag}"
    frob_arm = f"frob_drop{best_k}_{tau_tag}"
    unif_arm = f"uniform_rank{matched_uniform_r}"
    paired_stats: dict[str, Any] = {}
    for arm_name in cold_opt_bools:
        if arm_name != "exp7_full":
            paired_stats[f"{arm_name}_vs_exp7_full"] = {
                **exact_mcnemar(base_vec, cold_opt_bools[arm_name]),
                "bootstrap_ci95_diff": list(paired_bootstrap_ci(base_vec, cold_opt_bools[arm_name])),
            }
    for cmp_name in (frob_arm, unif_arm, f"causal_drop{best_k}_fullrank") + tuple(r[0] for r in rand_drop_sets):
        paired_stats[f"{causal_arm}_vs_{cmp_name}"] = {
            **exact_mcnemar(cold_opt_bools[cmp_name], cold_opt_bools[causal_arm]),
            "bootstrap_ci95_diff": list(paired_bootstrap_ci(cold_opt_bools[cmp_name], cold_opt_bools[causal_arm])),
        }

    stash.restore_all()
    full_summary = {
        "config": vars(args),
        "wall_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "anatomy": anatomy,
        "cot_faithfulness": cot_faith,
        "layer_causal_scores": layer_causal_score,
        "causal_order_asc": causal_order_asc,
        "frob_order_asc": frob_order_asc,
        "selected_on_dev": {
            "best_tau_name": best_tau_name,
            "best_tau_val": best_tau_val,
            "best_k": best_k,
            "causal_drop_layers": sorted(causal_drop_set),
            "frob_drop_layers": sorted(frob_drop_set),
            "matched_uniform_r": matched_uniform_r,
            "n_drop_gqa": n_drop_gqa,
            "n_drop_gdn": n_drop_gdn,
        },
        "dev_260_selection": dev_results,
        "cold_260_final": cold_results,
        "paired_statistics_cold_260": paired_stats,
    }
    (out_dir / "stage1_summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    print(f"[stage1] COMPLETE in {full_summary['wall_min']} min! Saved -> {out_dir / 'stage1_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
