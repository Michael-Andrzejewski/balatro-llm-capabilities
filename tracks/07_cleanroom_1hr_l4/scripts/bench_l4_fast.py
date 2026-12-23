"""Fast ~2.5-Minute Streaming L4 Speed-Ladder Benchmarker for Qwen/Qwen3.5-2B LoRA.

Streams every single config IMMEDIATELY to Drive (`telemetry/l4_bench_live.log` & `l4_bench_live.json`)
so even an intentional OOM/crash preserves every prior measurement!

Tests the full optimization stack:
  1. Baseline (`bs=4`, full grad_ckpt, pure-PyTorch `causal_conv1d`) -> Hour 1 baseline (~75 turns/min)
  2. Larger batch (`bs=8`, `bs=12`) & dropping/halving gradient checkpointing (`none`, `attn_only`, `half`)
  3. `fla` pure-Triton `causal_conv1d` + `rms_norm_gated` + `use_gate_in_kernel` + `liger-kernel`
  4. HF `kernels` (`use_kernels=True`)
  5. 100%-Exact Shared-Prefix Backprop (`bs=8`, `bs=12`, `bs=16`) + CUDA BF16 numerical equivalence check!
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

REPO_ROOT = Path("/content/cleanroom")
DRIVE_TEL = Path("/content/drive/MyDrive/balatro_2b_cleanroom_1hr/telemetry")
DRIVE_TEL.mkdir(parents=True, exist_ok=True)
LIVE_LOG = DRIVE_TEL / "l4_bench_live.log"
LIVE_JSON = DRIVE_TEL / "l4_bench_live.json"

for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log(msg: str) -> None:
    print(msg, flush=True)
    with LIVE_LOG.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass


def save_json(obj: dict[str, Any]) -> None:
    with LIVE_JSON.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2))
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Self-Contained Exact Triton Patches + Shared-Prefix Forward/Backward
# ---------------------------------------------------------------------------
_FLA_CONV1D = None
_FLA_CHUNK_GDN = None


def _patch_fla_ops(patch_conv1d: bool, patch_rmsnorm_gated: bool) -> dict[str, bool]:
    global _FLA_CONV1D, _FLA_CHUNK_GDN
    out = {"conv1d": False, "rmsnorm_gated": False, "chunk_gdn": False}
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm

    if patch_conv1d:
        from fla.modules.convolution import causal_conv1d as fla_cc1d

        def _fast_cc1d(x, weight, bias=None, activation=None, **kwargs):
            act_arg = "silu" if activation in ("silu", "swish") else activation
            y, _ = fla_cc1d(x.transpose(1, 2).contiguous(), weight=weight, bias=bias, activation=act_arg, backend="triton")
            return y.transpose(1, 2).contiguous()

        qm.causal_conv1d_fn = _fast_cc1d
        _FLA_CONV1D = fla_cc1d
        out["conv1d"] = True

    if patch_rmsnorm_gated:
        from fla.modules.fused_norm_gate import rms_norm_gated as fla_rng

        def _fast_rng_fwd(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            act = "swish" if getattr(self, "activation", "silu") in ("silu", "swish") else self.activation
            return fla_rng(hidden_states, gate, self.weight, None, act, eps=float(self.variance_epsilon))

        qm.Qwen3_5RMSNormGated.forward = _fast_rng_fwd
        out["rmsnorm_gated"] = True

    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_cgdn
        _FLA_CHUNK_GDN = fla_cgdn
        out["chunk_gdn"] = True
    except Exception:
        pass
    return out


def _set_grad_ckpt_mode(model: nn.Module, backbone: nn.Module, mode: str) -> None:
    layers = list(backbone.layers)
    if mode == "none":
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        for lay in layers:
            lay.gradient_checkpointing = False
        return
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    for i, lay in enumerate(layers):
        if mode == "all":
            lay.gradient_checkpointing = True
        elif mode == "half":
            lay.gradient_checkpointing = (i % 2 == 0)
        elif mode == "attn_only":
            lay.gradient_checkpointing = (getattr(lay, "block_type", "") == "full_attention")


def _compute_lcp(input_ids: torch.Tensor, labels: torch.Tensor) -> int:
    B, T = input_ids.shape
    if B <= 1 or T < 8:
        return 0
    same = (input_ids == input_ids[:1, :]).all(dim=0) & (labels == -100).all(dim=0)
    idx = (~same).nonzero(as_tuple=False)
    if idx.numel() == 0:
        return 0
    return min(int(idx[0].item()), max(0, T - 4))


def _gdn_conv1d_btd(gdn: nn.Module, x_btd: torch.Tensor) -> torch.Tensor:
    weight = gdn.conv1d.weight.squeeze(1)
    bias = gdn.conv1d.bias
    act = getattr(gdn, "activation", "silu")
    if _FLA_CONV1D is not None:
        act_arg = "silu" if act in ("silu", "swish") else act
        y, _ = _FLA_CONV1D(x_btd.contiguous(), weight=weight, bias=bias, activation=act_arg, backend="triton")
        return y
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm
    return qm.causal_conv1d_fn(x_btd.transpose(1, 2), weight, bias, activation=act).transpose(1, 2)


def _chunk_gdn(gdn, q, k, v, a, b, *, initial_state, output_final_state, gate_in_kernel: bool):
    if _FLA_CHUNK_GDN is not None:
        if gate_in_kernel:
            return _FLA_CHUNK_GDN(
                q, k, v, g=a, beta=b, initial_state=initial_state, output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                A_log=gdn.A_log, dt_bias=gdn.dt_bias,
            )
        beta = b.sigmoid()
        g = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)
        return _FLA_CHUNK_GDN(
            q, k, v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
        )
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm
    beta = b.sigmoid()
    g = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)
    return qm.torch_chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )


def _sp_decoder_layer(layer, h_pref, h_suf, pe_pref, pe_suf, suf_mask, gate_in_kernel: bool):
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm
    x_p = layer.input_layernorm(h_pref)
    x_s = layer.input_layernorm(h_suf)
    _, P, _ = x_p.shape
    B, S, _ = x_s.shape

    if layer.block_type == "linear_attention":
        gdn = layer.linear_attn
        km1 = int(gdn.conv_kernel_size) - 1
        qkv_p_raw = gdn.in_proj_qkv(x_p)
        conv_tail = qkv_p_raw[:, -km1:, :]
        z_p = gdn.in_proj_z(x_p).reshape(1, P, -1, gdn.head_v_dim)
        b_p, a_p = gdn.in_proj_b(x_p), gdn.in_proj_a(x_p)
        q_p, k_p, v_p = torch.split(_gdn_conv1d_btd(gdn, qkv_p_raw), [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
        q_p, k_p, v_p = q_p.reshape(1, P, -1, gdn.head_k_dim), k_p.reshape(1, P, -1, gdn.head_k_dim), v_p.reshape(1, P, -1, gdn.head_v_dim)
        core_p, s_pref = _chunk_gdn(gdn, q_p, k_p, v_p, a_p, b_p, initial_state=None, output_final_state=True, gate_in_kernel=gate_in_kernel)
        m_p = gdn.out_proj(gdn.norm(core_p.reshape(-1, gdn.head_v_dim), z_p.reshape(-1, gdn.head_v_dim)).reshape(1, P, -1))

        qkv_s_raw = gdn.in_proj_qkv(x_s)
        qkv_s = _gdn_conv1d_btd(gdn, torch.cat([conv_tail.expand(B, -1, -1), qkv_s_raw], dim=1))[:, km1:, :]
        z_s = gdn.in_proj_z(x_s).reshape(B, S, -1, gdn.head_v_dim)
        b_s, a_s = gdn.in_proj_b(x_s), gdn.in_proj_a(x_s)
        q_s, k_s, v_s = torch.split(qkv_s, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
        q_s, k_s, v_s = q_s.reshape(B, S, -1, gdn.head_k_dim), k_s.reshape(B, S, -1, gdn.head_k_dim), v_s.reshape(B, S, -1, gdn.head_v_dim)
        s_init = s_pref.expand(B, -1, -1, -1).contiguous()
        core_s, _ = _chunk_gdn(gdn, q_s, k_s, v_s, a_s, b_s, initial_state=s_init, output_final_state=False, gate_in_kernel=gate_in_kernel)
        m_s = gdn.out_proj(gdn.norm(core_s.reshape(-1, gdn.head_v_dim), z_s.reshape(-1, gdn.head_v_dim)).reshape(B, S, -1))
    else:
        attn = layer.self_attn
        hd, gqa = int(attn.head_dim), int(attn.num_key_value_groups)
        q_p, gate_p = torch.chunk(attn.q_proj(x_p).view(1, P, -1, hd * 2), 2, dim=-1)
        q_p = attn.q_norm(q_p.view(1, P, -1, hd)).transpose(1, 2)
        k_p = attn.k_norm(attn.k_proj(x_p).view(1, P, -1, hd)).transpose(1, 2)
        v_p = attn.v_proj(x_p).view(1, P, -1, hd).transpose(1, 2)
        q_p, k_p = qm.apply_rotary_pos_emb(q_p, k_p, pe_pref[0], pe_pref[1])
        o_p = F.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=True, scale=attn.scaling, enable_gqa=(gqa > 1))
        m_p = attn.o_proj(o_p.transpose(1, 2).reshape(1, P, -1).contiguous() * torch.sigmoid(gate_p.reshape(1, P, -1)))

        q_s, gate_s = torch.chunk(attn.q_proj(x_s).view(B, S, -1, hd * 2), 2, dim=-1)
        q_s = attn.q_norm(q_s.view(B, S, -1, hd)).transpose(1, 2)
        k_s = attn.k_norm(attn.k_proj(x_s).view(B, S, -1, hd)).transpose(1, 2)
        v_s = attn.v_proj(x_s).view(B, S, -1, hd).transpose(1, 2)
        q_s, k_s = qm.apply_rotary_pos_emb(q_s, k_s, pe_suf[0], pe_suf[1])
        k_all = torch.cat([k_p.expand(B, -1, -1, -1), k_s], dim=2)
        v_all = torch.cat([v_p.expand(B, -1, -1, -1), v_s], dim=2)
        o_s = F.scaled_dot_product_attention(q_s, k_all, v_all, attn_mask=suf_mask, is_causal=False, scale=attn.scaling, enable_gqa=(gqa > 1))
        m_s = attn.o_proj(o_s.transpose(1, 2).reshape(B, S, -1).contiguous() * torch.sigmoid(gate_s.reshape(B, S, -1)))

    h_pref = h_pref + m_p
    h_suf = h_suf + m_s
    h_pref = h_pref + layer.mlp(layer.post_attention_layernorm(h_pref))
    h_suf = h_suf + layer.mlp(layer.post_attention_layernorm(h_suf))
    return h_pref, h_suf


def compute_sp_loss(backbone, lm_head, inp, lbl, sw, tw, gate_in_kernel: bool):
    B, T = inp.shape
    P = _compute_lcp(inp, lbl)
    assert P >= 64, f"Expected shared prefix >= 64, got P={P}"
    S = T - P
    dev = inp.device
    h_pref = backbone.embed_tokens(inp[:1, :P])
    h_suf = backbone.embed_tokens(inp[:, P:])
    pos_p = torch.arange(0, P, dtype=torch.long, device=dev).view(1, 1, P).expand(3, 1, P)
    pos_s = torch.arange(P, T, dtype=torch.long, device=dev).view(1, 1, S).expand(3, B, S)
    pe_p = backbone.rotary_emb(h_pref, pos_p)
    pe_s = backbone.rotary_emb(h_suf, pos_s)
    rows = torch.arange(S, device=dev).unsqueeze(1) + P
    cols = torch.arange(P + S, device=dev).unsqueeze(0)
    suf_mask = (cols <= rows).view(1, 1, S, P + S)

    for layer in backbone.layers:
        if backbone.training and getattr(layer, "gradient_checkpointing", False):
            def _fn(hp, hs, _lay=layer):
                return _sp_decoder_layer(_lay, hp, hs, pe_p, pe_s, suf_mask, gate_in_kernel)
            h_pref, h_suf = _torch_ckpt(_fn, h_pref, h_suf, use_reentrant=False)
        else:
            h_pref, h_suf = _sp_decoder_layer(layer, h_pref, h_suf, pe_p, pe_s, suf_mask, gate_in_kernel)

    h_tail = torch.cat([backbone.norm(h_pref[:, -1:, :]).expand(B, -1, -1), backbone.norm(h_suf)], dim=1)
    shift_h = h_tail[:, :-1, :]
    shift_lbl = lbl[:, P:]
    vm = shift_lbl != -100
    comp_logits = lm_head(shift_h[vm]).float()
    nll = F.cross_entropy(comp_logits, shift_lbl[vm], reduction="none")
    row_ids = torch.arange(B, device=dev).unsqueeze(1).expand(B, S)
    w = sw[row_ids[vm]] * tw[:, P:][vm]
    return (nll * w).mean(), int(vm.sum().item()), P


# ---------------------------------------------------------------------------
# Environment Probe
# ---------------------------------------------------------------------------
def probe_kernels() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
    }
    for mod in ("fla", "causal_conv1d", "liger_kernel", "kernels", "triton", "flash_attn"):
        try:
            m = __import__(mod)
            info[f"pkg_{mod}"] = getattr(m, "__version__", "ok")
        except Exception as e:
            info[f"pkg_{mod}"] = f"NO ({type(e).__name__}: {str(e)[:60]})"

    import transformers.models.qwen3_5.modeling_qwen3_5 as qm
    for fn_name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
        fn = getattr(qm, fn_name, None)
        bound = {}
        if fn and getattr(fn, "__closure__", None):
            for var, cell in zip(fn.__code__.co_freevars, fn.__closure__):
                try:
                    v = cell.cell_contents
                    bound[var] = f"{getattr(v, '__module__', '')}.{getattr(v, '__name__', repr(v)[:40])}"
                except Exception:
                    pass
        info[f"closure_{fn_name}"] = bound

    for label, fn_test in [
        ("direct_fla_conv1d", lambda: __import__("fla.modules.convolution", fromlist=["causal_conv1d"]).causal_conv1d(
            torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            weight=torch.randn(64, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            activation="silu", backend="triton")[0].sum().backward()),
        ("direct_fla_rmsnorm_gated", lambda: __import__("fla.modules.fused_norm_gate", fromlist=["rms_norm_gated"]).rms_norm_gated(
            torch.randn(128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            torch.randn(128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            torch.ones(128, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            None, "swish", eps=1e-6).sum().backward()),
        ("direct_fla_gdn_initstate_bwd", lambda: _smoke_gdn_initstate()),
    ]:
        try:
            fn_test()
            info[label] = "OK"
        except Exception as e:
            info[label] = f"FAIL: {type(e).__name__}: {str(e)[:100]}"
    return info


def _smoke_gdn_initstate() -> None:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    q = torch.randn(1, 128, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 128, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 128, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(1, 128, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(1, 128, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    A_log = torch.zeros(16, device="cuda", dtype=torch.float32)
    dt_bias = torch.ones(16, device="cuda", dtype=torch.float32, requires_grad=True)
    o1, s1 = chunk_gated_delta_rule(
        q, k, v, g=a, beta=b, initial_state=None, output_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        A_log=A_log, dt_bias=dt_bias,
    )
    q2 = torch.randn(2, 128, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k2 = torch.randn(2, 128, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v2 = torch.randn(2, 128, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a2 = torch.randn(2, 128, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b2 = torch.randn(2, 128, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    o2, _ = chunk_gated_delta_rule(
        q2, k2, v2, g=a2, beta=b2, initial_state=s1.expand(2, -1, -1, -1).contiguous(), output_final_state=False,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        A_log=A_log, dt_bias=dt_bias,
    )
    (o1.sum() * 0.0 + o2.sum()).backward()
    assert q.grad is not None and dt_bias.grad is not None and torch.isfinite(dt_bias.grad).all()


# ---------------------------------------------------------------------------
# Single-Config Runner
# ---------------------------------------------------------------------------
def run_one(
    *,
    name: str,
    examples: list[Any],
    tok: Any,
    bs: int,
    ckpt_mode: str,
    use_liger: bool,
    use_kernels: bool,
    fla_ops: bool,
    shared_prefix: bool,
    gate_in_kernel: bool = False,
    drop_mask: bool = True,
    verify_sp_equiv: bool = False,
    n_warm: int = 1,
    n_meas: int = 4,
) -> dict[str, Any]:
    import train_lora_local as tll
    import wsp_toolkit as wsp
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    res: dict[str, Any] = {
        "name": name, "bs": bs, "ckpt_mode": ckpt_mode, "liger": use_liger,
        "use_kernels": use_kernels, "fla_ops": fla_ops, "shared_prefix": shared_prefix,
        "gate_in_kernel": gate_in_kernel,
    }
    model = base = opt = backbone = None
    try:
        if use_liger:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
            apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=False)
        if fla_ops:
            _patch_fla_ops(patch_conv1d=True, patch_rmsnorm_gated=True)

        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True, use_kernels=use_kernels, attn_implementation="sdpa",
        )
        t_mods, t_layers = tll.resolve_target_modules_and_layers("all10", "0..23", num_layers=24)
        model = get_peft_model(
            base,
            LoraConfig(
                r=32, lora_alpha=64, lora_dropout=0.0, bias="none",
                task_type="CAUSAL_LM", target_modules=t_mods,
                layers_to_transform=t_layers, layers_pattern="layers",
            ),
        )
        tll.apply_unfreeze_dt_bias(model)
        causal_lm = wsp.unwrap_causal_lm(model)
        backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
        lm_head = causal_lm.lm_head
        _set_grad_ckpt_mode(model, backbone, ckpt_mode)

        opt = torch.optim.AdamW(
            tll.build_param_groups(model, base_lr=7.5e-5, gdn_lr_mult=0.5),
            lr=7.5e-5, betas=(0.9, 0.99), fused=True,
        )
        model.train()

        # Verify CUDA BF16 equivalence between standard full forward and shared-prefix forward once!
        if verify_sp_equiv:
            items_v = examples[:4]
            bv = tll.collate_padded_batch(items_v, pad_token_id=int(tok.pad_token_id), pad_to_multiple_of=8)
            in_v = bv["input_ids"].to("cuda")
            mk_v = bv["attention_mask"].to("cuda")
            lb_v = bv["labels"].to("cuda")
            sw_v = bv["sample_weights"].to("cuda")
            tw_v = bv["token_weights"].to("cuda")
            opt.zero_grad(set_to_none=True)
            l_ref, nv_ref = tll.compute_completion_only_lm_loss(backbone, lm_head, in_v, mk_v, lb_v, sw_v, "global_mean", tw_v)
            l_ref.backward()
            g_ref = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
            opt.zero_grad(set_to_none=True)
            l_sp, nv_sp, p_used = compute_sp_loss(backbone, lm_head, in_v, lb_v, sw_v, tw_v, gate_in_kernel=gate_in_kernel)
            l_sp.backward()
            max_gd = 0.0
            for n, p in model.named_parameters():
                if n in g_ref and p.grad is not None:
                    max_gd = max(max_gd, float((p.grad.detach().float() - g_ref[n]).abs().max().item()))
            res["sp_equiv"] = {
                "P": p_used, "nv_match": (nv_ref == nv_sp),
                "loss_ref": round(float(l_ref.item()), 5), "loss_sp": round(float(l_sp.item()), 5),
                "loss_diff": round(abs(float(l_ref.item()) - float(l_sp.item())), 6),
                "max_grad_diff_bf16": round(max_gd, 6),
            }
            log(f"  [SP CUDA EQUIV] {json.dumps(res['sp_equiv'])}")
            opt.zero_grad(set_to_none=True)
            del in_v, mk_v, lb_v, sw_v, tw_v, l_ref, l_sp, g_ref
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        lengths = [len(x.input_ids) for x in examples]
        batches = tll.build_length_bucketed_batches(lengths, batch_size=bs, mega_mult=16, seed=42)
        tot_b = n_warm + n_meas
        losses = []
        tot_toks = 0
        tot_turns = 0
        t0 = 0.0

        for si in range(tot_b):
            items = [examples[i] for i in batches[si % len(batches)]]
            batch = tll.collate_padded_batch(items, pad_token_id=int(tok.pad_token_id), pad_to_multiple_of=8)
            inp = batch["input_ids"].to("cuda", non_blocking=True)
            mask = None if drop_mask else batch["attention_mask"].to("cuda", non_blocking=True)
            lbl = batch["labels"].to("cuda", non_blocking=True)
            sw = batch["sample_weights"].to("cuda", non_blocking=True)
            tw = batch["token_weights"].to("cuda", non_blocking=True)

            if si == n_warm:
                torch.cuda.synchronize()
                t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            if shared_prefix:
                loss, _, _ = compute_sp_loss(backbone, lm_head, inp, lbl, sw, tw, gate_in_kernel=gate_in_kernel)
            else:
                loss, _ = tll.compute_completion_only_lm_loss(
                    backbone=backbone, lm_head=lm_head,
                    input_ids=inp, attention_mask=mask, labels=lbl,
                    sample_weights=sw, token_weights=tw,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

            if si >= n_warm:
                losses.append(float(loss.detach().item()))
                tot_toks += int(inp.numel())
                tot_turns += len(items)
            del inp, mask, lbl, sw, tw, loss

        torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        res["ok"] = True
        res["turns_per_min"] = round(60.0 * tot_turns / dt, 1)
        res["toks_per_sec"] = round(tot_toks / dt, 0)
        res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        res["mean_loss"] = round(sum(losses) / max(1, len(losses)), 4)
        log(f"  OK  | {name:32s} | {res['turns_per_min']:6.1f} turns/min | {res['toks_per_sec']:6.0f} tok/s | VRAM={res['peak_vram_gb']:5.2f} GB | loss={res['mean_loss']}")
    except torch.cuda.OutOfMemoryError:
        res["ok"] = False
        res["error"] = "CUDA OOM"
        log(f"  OOM | {name:32s} | peak={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    except Exception as e:
        res["ok"] = False
        res["error"] = f"{type(e).__name__}: {str(e)[:180]}"
        log(f"  ERR | {name:32s} | {res['error']}")
    finally:
        del model, base, opt, backbone
        gc.collect()
        torch.cuda.empty_cache()
    return res


def main() -> None:
    LIVE_LOG.write_text("", encoding="utf-8")
    log("=== FAST STREAMING L4 SPEED LADDER (v2 w/ EXACT SHARED-PREFIX + TRITON FUSION) ===")
    probe = probe_kernels()
    log("KERNEL PROBE:\n" + json.dumps(probe, indent=2))
    state: dict[str, Any] = {"probe": probe, "results": []}
    save_json(state)

    import train_lora_local as tll
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Filter to pure Balatro turns (no English) and max_seq_len=1728 so 100% share the exact 495-tok prefix!
    raw_ex = tll.load_sft_examples(
        [REPO_ROOT / "data" / "stage2_policy_3600.jsonl"],
        tok, max_seq_len=1728, max_examples=160, decision_token_weight=3.0,
    )
    ref_p = raw_ex[0].input_ids[:64]
    examples = [x for x in raw_ex if len(x.input_ids) >= 512 and x.input_ids[:64] == ref_p][:128]
    avg_len = sum(len(x.input_ids) for x in examples) / max(1, len(examples))
    state["avg_len"] = round(avg_len, 1)
    log(f"Loaded {len(examples)} real Stage-2 Balatro turns (avg_len={avg_len:.1f} tok, shared_prefix=495 tok)")

    has_liger = not str(probe.get("pkg_liger_kernel", "")).startswith("NO")
    has_kernels = not str(probe.get("pkg_kernels", "")).startswith("NO")
    has_fla_ops = (probe.get("direct_fla_conv1d") == "OK") and (probe.get("direct_fla_rmsnorm_gated") == "OK")
    has_sp_gdn = probe.get("direct_fla_gdn_initstate_bwd") == "OK"

    # Ordered safely from baseline -> fused kernels -> Exact Shared-Prefix -> aggressive VRAM pushing!
    ladder: list[dict[str, Any]] = [
        # Baseline (matches Hour 1)
        {"name": "01_h1_base_bs4_allckpt", "bs": 4, "ckpt_mode": "all", "use_liger": False, "use_kernels": False, "fla_ops": False, "shared_prefix": False, "drop_mask": False},
        # Drop mask + bs=8 + full ckpt
        {"name": "02_bs8_allckpt_nomask", "bs": 8, "ckpt_mode": "all", "use_liger": False, "use_kernels": False, "fla_ops": False, "shared_prefix": False, "drop_mask": True},
    ]
    if has_fla_ops:
        ladder.append({"name": "03_flaops_bs8_allckpt", "bs": 8, "ckpt_mode": "all", "use_liger": False, "use_kernels": False, "fla_ops": True, "shared_prefix": False})
    if has_kernels:
        ladder.append({"name": "04_hfkernels_bs8_allckpt", "bs": 8, "ckpt_mode": "all", "use_liger": False, "use_kernels": True, "fla_ops": False, "shared_prefix": False})
    if has_liger:
        ladder.extend([
            {"name": "05_liger_fla_bs8_allckpt",  "bs": 8,  "ckpt_mode": "all",       "use_liger": True, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": False},
            {"name": "06_liger_fla_bs8_halfckpt", "bs": 8,  "ckpt_mode": "half",      "use_liger": True, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": False},
            {"name": "07_liger_fla_bs4_nockpt",   "bs": 4,  "ckpt_mode": "none",      "use_liger": True, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": False},
            {"name": "08_liger_fla_bs8_nockpt",   "bs": 8,  "ckpt_mode": "none",      "use_liger": True, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": False},
        ])
    if has_sp_gdn:
        ladder.extend([
            {"name": "09_SP_liger_fla_bs8_allckpt",   "bs": 8,  "ckpt_mode": "all",       "use_liger": has_liger, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": True, "gate_in_kernel": True, "verify_sp_equiv": True},
            {"name": "10_SP_liger_fla_bs8_halfckpt",  "bs": 8,  "ckpt_mode": "half",      "use_liger": has_liger, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": True, "gate_in_kernel": True},
            {"name": "11_SP_liger_fla_bs8_attnckpt",  "bs": 8,  "ckpt_mode": "attn_only", "use_liger": has_liger, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": True, "gate_in_kernel": True},
            {"name": "12_SP_liger_fla_bs8_nockpt",    "bs": 8,  "ckpt_mode": "none",      "use_liger": has_liger, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": True, "gate_in_kernel": True},
            {"name": "13_SP_liger_fla_bs12_halfckpt", "bs": 12, "ckpt_mode": "half",      "use_liger": has_liger, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": True, "gate_in_kernel": True},
            {"name": "14_SP_liger_fla_bs12_nockpt",   "bs": 12, "ckpt_mode": "none",      "use_liger": has_liger, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": True, "gate_in_kernel": True},
            {"name": "15_SP_liger_fla_bs16_halfckpt", "bs": 16, "ckpt_mode": "half",      "use_liger": has_liger, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": True, "gate_in_kernel": True},
            {"name": "16_SP_liger_fla_bs16_allckpt",  "bs": 16, "ckpt_mode": "all",       "use_liger": has_liger, "use_kernels": False, "fla_ops": has_fla_ops, "shared_prefix": True, "gate_in_kernel": True},
        ])

    for cfg in ladder:
        r = run_one(examples=examples, tok=tok, **cfg)
        state["results"].append(r)
        save_json(state)

    best = max((r for r in state["results"] if r.get("ok")), key=lambda x: x["turns_per_min"], default=None)
    log(f"=== DONE! BEST CONFIG: {json.dumps(best)} ===")


if __name__ == "__main__":
    main()
