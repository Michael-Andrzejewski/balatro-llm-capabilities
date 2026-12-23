"""Stage 1 Pure 0-SGD Depth-Separated Weight-Space Programming (WSP) Runner for Qwen/Qwen3.5-2B.

Uses `src/wsp_toolkit.py` with ZERO gradient steps / ZERO optimizer states:
  - Shop / Econ contrast calibration slice -> `L08..L18` (`mlp.gate_proj`, `linear_attn.in_proj_z`)
  - Hand / Blind contrast calibration slice -> `L19..L23` (`mlp.down_proj`)
  - Neutral null-space projection (`cache/neutral_nullspace_L08_23.pt`, `P_l = I - U_m U_m^T`)
  - Optional 0-extra-param `Dormant-SwiGLU` surgical rule compilation (`--dormant-rules-json`)
  - Exact matched-Frobenius-norm null-space random control (`||R_ctrl||_F == ||dW||_F`)

Saves:
  1. `checkpoints/stage1_wsp_0sgd.pt` (compact BF16/FP32 delta bundle)
  2. `checkpoints/stage1_wsp_randctrl.pt` (matched-norm null-space random control bundle)
  3. Full norm, orthogonality, depth-separation, and guardrail report JSON.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128" if sys.platform == "win32" else "expandable_segments:True,max_split_size_mb:128",
)

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import wsp_toolkit as wsp

_TOOL_NAME_FIELD_RE = re.compile(r'"name"\s*:\s*"')
_TOOL_NAME_VALUE_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_CANONICAL_BALATRO_TOOLS: tuple[str, ...] = (
    "select_blind",
    "skip_blind",
    "reroll_boss",
    "play_hand",
    "discard",
    "swap_hand",
    "sort_hand",
    "reorder_hand",
    "swap_joker",
    "reorder_jokers",
    "buy_card",
    "buy_and_use",
    "open_booster",
    "redeem_voucher",
    "reroll",
    "next_round",
    "pick_pack",
    "skip_pack",
    "use_consumable",
    "sell_card",
    "cash_out",
)


# ---------------------------------------------------------------------------
# Calibration Slice Selection & Prompt/Decision-Token Helpers
# ---------------------------------------------------------------------------
def load_jsonl_records(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw_p in paths:
        p = Path(raw_p)
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if isinstance(rec, dict):
                    records.append(rec)
    return records


def select_wsp_calibration_slices(
    records: Sequence[Mapping[str, Any]],
    *,
    max_shop: int = 96,
    max_blind: int = 96,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split calibration records into deduplicated, high-leverage Shop/Econ and Hand/Blind slices."""
    shop_pool: list[dict[str, Any]] = []
    blind_pool: list[dict[str, Any]] = []
    seen_shop: set[str] = set()
    seen_blind: set[str] = set()

    for rec in records:
        prompt = str(rec.get("prompt") or rec.get("prompt_observation") or "").strip()
        chosen = str(rec.get("chosen_action") or rec.get("completion") or "").strip()
        if not prompt or not chosen:
            continue
        phase = str(rec.get("phase") or "")
        if not phase:
            if "PHASE: selecting_hand" in prompt:
                phase = "selecting_hand"
            elif "PHASE: shop" in prompt:
                phase = "shop"
            elif "PHASE: pack_opening" in prompt:
                phase = "pack_opening"
            elif "PHASE: blind_select" in prompt:
                phase = "blind_select"

        h = hashlib.sha256(f"{prompt}\n{chosen}".encode("utf-8")).hexdigest()
        item = dict(rec)
        item["phase"] = phase

        if phase in ("shop", "pack_opening", "blind_select"):
            if h not in seen_shop:
                seen_shop.add(h)
                shop_pool.append(item)
        elif phase == "selecting_hand":
            if h not in seen_blind:
                seen_blind.add(h)
                blind_pool.append(item)

    rng = random.Random(int(seed))

    def _prioritized_take(pool: list[dict[str, Any]], limit: int, is_shop: bool) -> list[dict[str, Any]]:
        if len(pool) <= limit:
            return pool
        scored: list[tuple[float, float, dict[str, Any]]] = []
        for r in pool:
            w = float(r.get("weight", 1.0))
            if is_shop and r.get("is_pivot_shop"):
                w *= 1.8
            if is_shop and str(r.get("tool_name", "")) in ("next_round", "select_blind"):
                w *= 0.5
            if not is_shop and (r.get("is_boss_blind") or r.get("is_reorder")):
                w *= 1.5
            if r.get("rejected_action"):
                w *= 1.4
            scored.append((w, rng.random(), r))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [x[2] for x in scored[:limit]]

    return (
        _prioritized_take(shop_pool, int(max_shop), is_shop=True),
        _prioritized_take(blind_pool, int(max_blind), is_shop=False),
    )


def format_chat_prompt_str(
    tokenizer: Any,
    prompt_text: str,
    system_text: str | None = None,
    *,
    enable_thinking: bool = False,
) -> str:
    if "<|im_start|>" in prompt_text:
        return prompt_text
    if hasattr(tokenizer, "apply_chat_template"):
        msgs: list[dict[str, str]] = []
        if system_text:
            msgs.append({"role": "system", "content": str(system_text)})
        msgs.append({"role": "user", "content": str(prompt_text)})
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            )
        except Exception:
            try:
                return str(
                    tokenizer.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
    return f"{system_text}\n\n{prompt_text}\n" if system_text else prompt_text


def resolve_diverging_action_prefix_and_tokens(
    tokenizer: Any,
    pos_text: str,
    neg_text: str,
) -> tuple[list[int], int, int]:
    """Find the exact shared `<tool_call>` prefix and first diverging `(pos_id, neg_id)` tokens.

    Prevents BPE shared-prefix collisions such as `'buy'` (`buy_card` vs `buy_and_use`) or
    `'re'` (`reorder_jokers` vs `reroll` vs `redeem_voucher`).
    """
    p_str = f'<tool_call>\n{{"name":"{str(pos_text)}"'
    n_str = f'<tool_call>\n{{"name":"{str(neg_text)}"'
    p_ids = [int(t) for t in tokenizer.encode(p_str, add_special_tokens=False)]
    n_ids = [int(t) for t in tokenizer.encode(n_str, add_special_tokens=False)]
    if not p_ids or not n_ids:
        raise ValueError(f"Could not tokenize pos/neg action texts: {pos_text!r} vs {neg_text!r}")

    k = 0
    lim = min(len(p_ids), len(n_ids))
    while k < lim and p_ids[k] == n_ids[k]:
        k += 1
    if k < len(p_ids) and k < len(n_ids):
        return p_ids[:k], int(p_ids[k]), int(n_ids[k])

    # Fallback if identical strings or tokenizer collision
    raw_p = [int(t) for t in tokenizer.encode(str(pos_text), add_special_tokens=False)]
    raw_n = [int(t) for t in tokenizer.encode(str(neg_text), add_special_tokens=False)]
    if not raw_p or not raw_n:
        raise ValueError(f"Could not tokenize raw pos/neg texts: {pos_text!r} vs {neg_text!r}")
    return [], int(raw_p[0]), int(raw_n[0])


def locate_decision_tokens(
    tokenizer: Any,
    prompt_str: str,
    chosen_text: str,
    *,
    rejected_text: str | None = None,
    max_seq_len: int = 1792,
) -> tuple[list[int], int, int | None] | None:
    """Return `(prefix_input_ids, pos_token_id, neg_token_id)` at the exact action decision token.

    When `rejected_text` is provided, locates the exact FIRST diverging token between `chosen_text`
    and `rejected_text` (handling shared tool-name prefixes like `'re'`/`'buy'` AND argument diffs).
    When `rejected_text` is None (SFT turn), advances past ambiguous shared BPE tool-name prefixes
    (e.g., `'re'` shared by `reorder_jokers`/`reroll`/`redeem_voucher`, or `'buy'` shared by
    `buy_card`/`buy_and_use`) to the first disambiguating subword token.
    """
    p_ids = [int(t) for t in tokenizer.encode(prompt_str, add_special_tokens=False)]
    c_ids = [int(t) for t in tokenizer.encode(chosen_text, add_special_tokens=False)]
    if not p_ids or not c_ids:
        return None

    neg_tok: int | None = None
    decision_pos = 0

    if rejected_text:
        r_ids = [int(t) for t in tokenizer.encode(rejected_text, add_special_tokens=False)]
        if r_ids:
            k = 0
            limit = min(len(c_ids), len(r_ids))
            while k < limit and c_ids[k] == r_ids[k]:
                k += 1
            if k < len(c_ids) and k < len(r_ids) and c_ids[k] != r_ids[k]:
                decision_pos = k
                neg_tok = int(r_ids[k])

    if neg_tok is None:
        m_val = _TOOL_NAME_VALUE_RE.search(chosen_text)
        m_fld = _TOOL_NAME_FIELD_RE.search(chosen_text)
        if m_fld:
            prefix_comp = chosen_text[: m_fld.end()]
            pre_ids = [int(t) for t in tokenizer.encode(prefix_comp, add_special_tokens=False)]
            if 0 < len(pre_ids) < len(c_ids):
                decision_pos = len(pre_ids)
                # Avoid BPE prefix collisions (e.g., 're' or 'buy') by advancing past tokens shared
                # with another distinct Balatro tool name!
                if m_val:
                    tname = m_val.group(1)
                    name_end_str = chosen_text[: m_val.end(1) + 1]  # includes closing '"'
                    name_end_ids = [int(t) for t in tokenizer.encode(name_end_str, add_special_tokens=False)]
                    max_adv = min(len(c_ids) - 1, max(decision_pos, len(name_end_ids) - 1))
                    while decision_pos < max_adv:
                        cur_prefix = c_ids[: decision_pos + 1]
                        collides = False
                        for sib in _CANONICAL_BALATRO_TOOLS:
                            if sib == tname:
                                continue
                            sib_ids = [
                                int(t)
                                for t in tokenizer.encode(f'{prefix_comp}{sib}"', add_special_tokens=False)
                            ]
                            if len(sib_ids) >= len(cur_prefix) and sib_ids[: len(cur_prefix)] == cur_prefix:
                                collides = True
                                break
                        if collides:
                            decision_pos += 1
                        else:
                            break

    pos_tok = int(c_ids[decision_pos])
    prefix_ids = p_ids + c_ids[:decision_pos]
    if len(prefix_ids) > int(max_seq_len):
        # Preserve head + recency tail (GDN recency window!)
        keep = int(max_seq_len)
        head = min(64, keep // 4)
        prefix_ids = prefix_ids[:head] + prefix_ids[-(keep - head) :]

    if not prefix_ids:
        return None
    return prefix_ids, pos_tok, neg_tok


# ---------------------------------------------------------------------------
# 0-SGD Analytical Activation & Target Pullback Collector
# ---------------------------------------------------------------------------
def _silu_derivative(x: torch.Tensor) -> torch.Tensor:
    sig = torch.sigmoid(x)
    return sig * (1.0 + x * (1.0 - sig))


def _pullback_gate_proj_target(
    k_in: torch.Tensor,
    v_layer: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    *,
    max_rel_step: float = 0.35,
) -> torch.Tensor:
    """Closed-form 0-SGD first-order pullback of residual target `v_layer` into `mlp.gate_proj` space."""
    g = W_gate @ k_in  # [d_mlp]
    u = W_up @ k_in  # [d_mlp]
    j_vec = _silu_derivative(g) * u  # [d_mlp]
    r_raw = (W_down.T @ v_layer) * j_vec  # [d_mlp]
    eff_resid = W_down @ (j_vec * r_raw)  # [d_model]
    denom = float(eff_resid.square().sum().item())
    if denom <= 1e-10:
        return torch.zeros_like(g)
    step = float(torch.dot(eff_resid, v_layer).item()) / (denom + 1e-6)
    r_gate = step * r_raw
    cap = float(max_rel_step) * max(1.0, float(g.norm().item()))
    r_norm = float(r_gate.norm().item())
    if r_norm > cap and r_norm > 1e-12:
        r_gate = r_gate * (cap / r_norm)
    return r_gate


def _extract_last_token_gdn_normed_core(
    core_in: torch.Tensor,
    norm_mod: torch.nn.Module,
    d_z: int,
) -> torch.Tensor:
    """Compute exact `RMSNorm(core_attn_out) * norm.weight` at the last sequence token (`[d_z]`).

    Matches `Qwen3_5RMSNormGated.forward`: `self.weight * (x * rsqrt(mean(x^2) + eps))` before
    multiplying by `SiLU(z)`.
    """
    x = core_in.detach().to(device="cpu", dtype=torch.float32)
    w = getattr(norm_mod, "weight", None)
    w_fp32 = w.detach().to(device="cpu", dtype=torch.float32) if isinstance(w, torch.Tensor) else None
    eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
    if x.ndim == 2:
        # Qwen3_5GatedDeltaNet reshapes [B, T, num_v_heads, head_v_dim] -> [B*T*num_v_heads, head_v_dim]
        head_dim = int(x.shape[-1])
        n_heads = max(1, int(d_z) // max(1, head_dim))
        x_last = x[-n_heads:, :]
    elif x.ndim == 4:
        x_last = x[0, -1, :, :]
    elif x.ndim == 3:
        x_last = x[0, -1, :]
    else:
        x_last = x.reshape(-1)[-int(d_z) :]
    var = x_last.pow(2).mean(dim=-1, keepdim=True)
    normed = x_last * torch.rsqrt(var + eps)
    if w_fp32 is not None:
        normed = normed * w_fp32
    return normed.reshape(-1).contiguous()


def _pullback_gdn_z_target(
    k_in: torch.Tensor,
    v_layer: torch.Tensor,
    W_z: torch.Tensor,
    W_out: torch.Tensor,
    *,
    normed_core_out: torch.Tensor | None = None,
    max_rel_step: float = 0.35,
) -> torch.Tensor | None:
    """Closed-form 0-SGD first-order pullback of residual target `v_layer` into `linear_attn.in_proj_z`.

    Accounts for the exact Qwen3.5 GDN output equation:
        output = W_out @ (RMSNorm(core_attn_out) * norm.weight * SiLU(z_pre))
    so the true Jacobian is `W_out @ diag(normed_core_out * SiLU'(z_pre))`.
    """
    z_pre = W_z @ k_in  # [d_z]
    if W_out.shape[1] != z_pre.shape[0]:
        return None
    j_vec = _silu_derivative(z_pre)
    if normed_core_out is not None:
        nc = normed_core_out.detach().to(device=z_pre.device, dtype=z_pre.dtype).reshape(-1)
        if nc.shape[0] == z_pre.shape[0]:
            j_vec = j_vec * nc
    r_raw = (W_out.T @ v_layer) * j_vec
    eff_resid = W_out @ (j_vec * r_raw)
    denom = float(eff_resid.square().sum().item())
    if denom <= 1e-10:
        return torch.zeros_like(z_pre)
    step = float(torch.dot(eff_resid, v_layer).item()) / (denom + 1e-6)
    r_z = step * r_raw
    cap = float(max_rel_step) * max(1.0, float(z_pre.norm().item()))
    r_norm = float(r_z.norm().item())
    if r_norm > cap and r_norm > 1e-12:
        r_z = r_z * (cap / r_norm)
    return r_z


@torch.inference_mode()
def collect_depth_separated_kr(
    model: Any,
    tokenizer: Any,
    *,
    shop_records: Sequence[Mapping[str, Any]],
    blind_records: Sequence[Mapping[str, Any]],
    shop_layers: list[int],
    blind_layers: list[int],
    device: str = "cuda",
    max_seq_len: int = 1792,
    enable_thinking: bool = False,
    target_margin: float = 4.0,
    max_delta_margin: float = 8.0,
    push_alpha: float = 1.0,
    push_max_rel_norm: float = 0.15,
    top_k_neg: int = 5,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, int]]:
    """Run single-pass 0-SGD forward hooks to collect `(shop_K, shop_R, blind_K, blind_R)`."""
    base = wsp.unwrap_causal_lm(model)
    base.eval()

    shop_param_names = wsp.list_editable_param_names(
        base, layers=shop_layers, module_names=["gate_proj", "in_proj_z"]
    )
    blind_param_names = wsp.list_editable_param_names(
        base, layers=blind_layers, module_names=["down_proj"]
    )

    # Pre-cache CPU FP32 weights needed for exact closed-form Shop pullbacks
    shop_layer_weights: dict[int, dict[str, torch.Tensor]] = {}
    for l in shop_layers:
        blk = base.model.layers[l]
        entry: dict[str, torch.Tensor] = {
            "W_gate": blk.mlp.gate_proj.weight.detach().to(device="cpu", dtype=torch.float32),
            "W_up": blk.mlp.up_proj.weight.detach().to(device="cpu", dtype=torch.float32),
            "W_down": blk.mlp.down_proj.weight.detach().to(device="cpu", dtype=torch.float32),
        }
        if hasattr(blk, "linear_attn") and hasattr(blk.linear_attn, "in_proj_z") and hasattr(blk.linear_attn, "out_proj"):
            entry["W_z"] = blk.linear_attn.in_proj_z.weight.detach().to(device="cpu", dtype=torch.float32)
            entry["W_out"] = blk.linear_attn.out_proj.weight.detach().to(device="cpu", dtype=torch.float32)
        shop_layer_weights[l] = entry

    lm_head_w = base.lm_head.weight.detach()
    final_norm = base.model.norm
    final_norm_w = final_norm.weight.detach()

    # Shared hook capture buffer for a single-example forward pass
    captured_inputs: dict[str, torch.Tensor] = {}
    captured_pre_norm: list[torch.Tensor] = []
    captured_gdn_normed: dict[int, torch.Tensor] = {}
    captured_gdn_out_in: dict[int, torch.Tensor] = {}

    def _run_slice(
        recs: Sequence[Mapping[str, Any]],
        target_params: list[str],
        is_shop: bool,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
        if not recs or not target_params:
            return {}, {}, 0

        hooks = []
        for pname in target_params:
            mod_path = pname[: -len(".weight")] if pname.endswith(".weight") else pname
            mod = wsp.get_submodule_by_name(base, mod_path)

            def _make_pre(key: str):
                def _hk(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
                    x = inputs[0].detach()
                    captured_inputs[key] = x[0, -1, :].to(device="cpu", dtype=torch.float32)

                return _hk

            hooks.append(mod.register_forward_pre_hook(_make_pre(pname)))

        if is_shop:
            for l_idx in shop_layers:
                blk = base.model.layers[l_idx]
                if hasattr(blk, "linear_attn") and hasattr(blk.linear_attn, "in_proj_z"):
                    la = blk.linear_attn
                    d_z = int(la.in_proj_z.weight.shape[0])
                    if hasattr(la, "norm"):
                        def _make_gdn_norm_pre(layer_i: int, norm_m: Any, dim_z: int):
                            def _hk(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
                                captured_gdn_normed[layer_i] = _extract_last_token_gdn_normed_core(
                                    inputs[0], norm_m, dim_z
                                )

                            return _hk

                        hooks.append(la.norm.register_forward_pre_hook(_make_gdn_norm_pre(l_idx, la.norm, d_z)))
                    elif hasattr(la, "out_proj"):
                        def _make_gdn_out_pre(layer_i: int):
                            def _hk(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
                                captured_gdn_out_in[layer_i] = inputs[0].detach()[0, -1, :].to(
                                    device="cpu", dtype=torch.float32
                                )

                            return _hk

                        hooks.append(la.out_proj.register_forward_pre_hook(_make_gdn_out_pre(l_idx)))

        def _pre_norm_hook(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            captured_pre_norm.clear()
            captured_pre_norm.append(inputs[0].detach()[0, -1, :])

        hooks.append(final_norm.register_forward_pre_hook(_pre_norm_hook))

        k_lists: dict[str, list[torch.Tensor]] = {p: [] for p in target_params}
        r_lists: dict[str, list[torch.Tensor]] = {p: [] for p in target_params}
        n_used = 0
        n_layers_div = max(1, len(shop_layers) if is_shop else len(blind_layers))

        try:
            for rec in recs:
                prompt_text = str(rec.get("prompt") or rec.get("prompt_observation") or "")
                system_text = rec.get("system")
                chosen_text = str(rec.get("chosen_action") or rec.get("completion") or "")
                rejected_text = rec.get("rejected_action")
                prompt_str = format_chat_prompt_str(
                    tokenizer, prompt_text, system_text, enable_thinking=enable_thinking
                )
                loc = locate_decision_tokens(
                    tokenizer,
                    prompt_str,
                    chosen_text,
                    rejected_text=str(rejected_text) if rejected_text else None,
                    max_seq_len=max_seq_len,
                )
                if loc is None:
                    continue
                prefix_ids, pos_tok, neg_tok = loc
                inp = torch.tensor([prefix_ids], dtype=torch.long, device=device)

                captured_inputs.clear()
                captured_pre_norm.clear()
                captured_gdn_normed.clear()
                captured_gdn_out_in.clear()
                bb_out = base.model(input_ids=inp, use_cache=False)
                h_normed_last = bb_out.last_hidden_state[0, -1, :]
                h_pre_last = captured_pre_norm[0] if captured_pre_norm else h_normed_last
                logits_vec = base.lm_head(h_normed_last.unsqueeze(0)).squeeze(0).float()

                v_star = wsp.compute_logit_push_target(
                    h_final=h_pre_last,
                    lm_head_weight=lm_head_w,
                    final_norm_weight=final_norm_w,
                    pos_token_id=pos_tok,
                    neg_token_id=neg_tok,
                    logits_vec=logits_vec,
                    target_margin=target_margin,
                    max_delta_margin=max_delta_margin,
                    alpha=push_alpha,
                    max_rel_norm=push_max_rel_norm,
                    top_k_neg=1 if neg_tok is not None else int(top_k_neg),
                )
                v_layer = v_star / float(n_layers_div)

                for pname in target_params:
                    if pname not in captured_inputs:
                        continue
                    k_vec = captured_inputs[pname]
                    if not is_shop:
                        k_lists[pname].append(k_vec)
                        r_lists[pname].append(v_layer)
                    else:
                        l_idx = int(pname.split(".")[2])
                        lw = shop_layer_weights[l_idx]
                        if "mlp.gate_proj" in pname:
                            r_vec = _pullback_gate_proj_target(
                                k_vec, v_layer, lw["W_gate"], lw["W_up"], lw["W_down"]
                            )
                            k_lists[pname].append(k_vec)
                            r_lists[pname].append(r_vec)
                        elif "linear_attn.in_proj_z" in pname and "W_z" in lw and "W_out" in lw:
                            nc_vec = captured_gdn_normed.get(l_idx)
                            if nc_vec is None and l_idx in captured_gdn_out_in:
                                z_pre_tmp = lw["W_z"] @ k_vec
                                silu_z = torch.nn.functional.silu(z_pre_tmp)
                                o_gated = captured_gdn_out_in[l_idx]
                                safe_denom = torch.where(silu_z.abs() > 1e-5, silu_z, torch.ones_like(silu_z))
                                nc_vec = torch.where(
                                    silu_z.abs() > 1e-5, o_gated / safe_denom, torch.zeros_like(o_gated)
                                )
                            r_vec = _pullback_gdn_z_target(
                                k_vec,
                                v_layer,
                                lw["W_z"],
                                lw["W_out"],
                                normed_core_out=nc_vec,
                            )
                            if r_vec is not None:
                                k_lists[pname].append(k_vec)
                                r_lists[pname].append(r_vec)

                n_used += 1
        finally:
            for hk in hooks:
                hk.remove()

        K_out: dict[str, torch.Tensor] = {}
        R_out: dict[str, torch.Tensor] = {}
        for pname in target_params:
            if k_lists[pname] and r_lists[pname]:
                K_out[pname] = torch.stack(k_lists[pname], dim=1).contiguous()  # [d_in, N]
                R_out[pname] = torch.stack(r_lists[pname], dim=1).contiguous()  # [d_out, N]
        return K_out, R_out, n_used

    shop_K, shop_R, n_shop_used = _run_slice(shop_records, shop_param_names, is_shop=True)
    blind_K, blind_R, n_blind_used = _run_slice(blind_records, blind_param_names, is_shop=False)
    counts = {
        "shop_samples_used": n_shop_used,
        "blind_samples_used": n_blind_used,
        "shop_params_collected": len(shop_K),
        "blind_params_collected": len(blind_K),
    }
    return shop_K, shop_R, blind_K, blind_R, counts


# ---------------------------------------------------------------------------
# Optional Dormant-SwiGLU Surgical Rules Helper
# ---------------------------------------------------------------------------
@torch.inference_mode()
def _collect_pre_mlp_and_residual_stats_for_texts(
    model: Any,
    tokenizer: Any,
    layer_idx: int,
    texts: Sequence[str],
    *,
    system_prompt: str | None = None,
    decision_prefix_ids: Sequence[int] | None = None,
    format_as_chat: bool = False,
    enable_thinking: bool = False,
    device: str = "cuda",
    max_seq_len: int = 1792,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect `[d_model, N]` pre-MLP activations + mean pre-final-norm residual + mean logits."""
    base = wsp.unwrap_causal_lm(model)
    gate_mod = base.model.layers[layer_idx].mlp.gate_proj
    final_norm = base.model.norm
    vecs: list[torch.Tensor] = []
    h_pre_list: list[torch.Tensor] = []
    logits_list: list[torch.Tensor] = []
    cur_h_pre: list[torch.Tensor] = []

    def _hk(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        vecs.append(inputs[0].detach()[0, -1, :].to(device="cpu", dtype=torch.float32))

    def _fn_hk(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        cur_h_pre.clear()
        cur_h_pre.append(inputs[0].detach()[0, -1, :].to(device="cpu", dtype=torch.float32))

    hk = gate_mod.register_forward_pre_hook(_hk)
    fn_hk = final_norm.register_forward_pre_hook(_fn_hk)
    prefix_tail = [int(t) for t in (decision_prefix_ids or [])]
    try:
        for txt in texts:
            s_txt = str(txt)
            if format_as_chat:
                s_txt = format_chat_prompt_str(
                    tokenizer, s_txt, system_prompt, enable_thinking=enable_thinking
                )
            ids = [int(t) for t in tokenizer.encode(s_txt, add_special_tokens=False)]
            if prefix_tail:
                ids = ids + prefix_tail
            if len(ids) > int(max_seq_len):
                ids = ids[-int(max_seq_len) :]
            if not ids:
                continue
            cur_h_pre.clear()
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            bb_out = base.model(input_ids=inp, use_cache=False)
            h_normed_last = bb_out.last_hidden_state[0, -1, :]
            h_pre_list.append(
                cur_h_pre[0] if cur_h_pre else h_normed_last.detach().to(device="cpu", dtype=torch.float32)
            )
            logits_list.append(
                base.lm_head(h_normed_last.unsqueeze(0)).squeeze(0).detach().to(device="cpu", dtype=torch.float32)
            )
    finally:
        hk.remove()
        fn_hk.remove()
    if not vecs:
        raise ValueError(f"No pre-MLP activations collected for Dormant-SwiGLU layer {layer_idx}")
    X_mat = torch.stack(vecs, dim=1).contiguous()
    h_mean = torch.stack(h_pre_list, dim=0).mean(dim=0).contiguous()
    logits_mean = torch.stack(logits_list, dim=0).mean(dim=0).contiguous()
    return X_mat, h_mean, logits_mean


@torch.inference_mode()
def _collect_pre_mlp_activations_for_texts(
    model: Any,
    tokenizer: Any,
    layer_idx: int,
    texts: Sequence[str],
    *,
    system_prompt: str | None = None,
    decision_prefix_ids: Sequence[int] | None = None,
    format_as_chat: bool = False,
    enable_thinking: bool = False,
    device: str = "cuda",
    max_seq_len: int = 1792,
) -> torch.Tensor:
    X_mat, _, _ = _collect_pre_mlp_and_residual_stats_for_texts(
        model,
        tokenizer,
        layer_idx,
        texts,
        system_prompt=system_prompt,
        decision_prefix_ids=decision_prefix_ids,
        format_as_chat=format_as_chat,
        enable_thinking=enable_thinking,
        device=device,
        max_seq_len=max_seq_len,
    )
    return X_mat


# ---------------------------------------------------------------------------
# Core Stage 1 WSP Builder (Testable on ToyCausalLM on CPU!)
# ---------------------------------------------------------------------------
def build_stage1_depth_separated_wsp(
    model: Any,
    tokenizer: Any,
    *,
    calibration_records: Sequence[Mapping[str, Any]],
    nullspace_cache: dict[str, Any] | None,
    out_wsp_path: str | Path,
    out_randctrl_path: str | Path,
    out_report_path: str | Path | None = None,
    method: str = "alphaedit",
    shop_layers: list[int] | None = None,
    blind_layers: list[int] | None = None,
    max_shop: int = 96,
    max_blind: int = 96,
    nullspace_tau: float = 0.90,
    shop_rank_k: int = 4,
    blind_rank_k: int | None = None,
    shop_lam_ratio: float = 0.35,
    blind_lam_ratio: float = 0.25,
    shop_scale: float = 0.60,
    blind_scale: float = 1.00,
    shop_max_rel_norm: float = 0.03,
    blind_max_rel_norm: float = 0.05,
    target_margin: float = 4.0,
    max_delta_margin: float = 8.0,
    push_alpha: float = 1.0,
    push_max_rel_norm: float = 0.15,
    top_k_neg: int = 5,
    max_seq_len: int = 1792,
    enable_thinking: bool = False,
    dormant_rules: Sequence[Mapping[str, Any]] | None = None,
    device: str = "cuda",
    save_dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Stage 1 pure 0-SGD Depth-Separated WSP deltas + matched-norm random control."""
    t0 = time.perf_counter()
    base = wsp.unwrap_causal_lm(model)
    num_layers = len(base.model.layers)

    s_layers = list(shop_layers) if shop_layers is not None else [l for l in wsp.SHOP_LAYERS if l < num_layers]
    b_layers = list(blind_layers) if blind_layers is not None else [l for l in wsp.BLIND_LAYERS if l < num_layers]
    if set(s_layers) & set(b_layers):
        raise ValueError(f"Shop layers {s_layers} and Blind layers {b_layers} must be disjoint!")

    shop_recs, blind_recs = select_wsp_calibration_slices(
        calibration_records, max_shop=max_shop, max_blind=max_blind, seed=seed
    )

    shop_K, shop_R, blind_K, blind_R, collect_counts = collect_depth_separated_kr(
        model=base,
        tokenizer=tokenizer,
        shop_records=shop_recs,
        blind_records=blind_recs,
        shop_layers=s_layers,
        blind_layers=b_layers,
        device=device,
        max_seq_len=max_seq_len,
        enable_thinking=enable_thinking,
        target_margin=target_margin,
        max_delta_margin=max_delta_margin,
        push_alpha=push_alpha,
        push_max_rel_norm=push_max_rel_norm,
        top_k_neg=top_k_neg,
    )

    all_target_params = sorted(set(shop_K.keys()) | set(blind_K.keys()))
    if not all_target_params:
        raise RuntimeError("No calibration activations collected for Stage 1 WSP targets")

    store = wsp.BaseWeightStore(base, param_names=all_target_params)
    base_norms = {p: float(store.get_base(p).norm().item()) for p in all_target_params}

    nullspace_bases: dict[str, torch.Tensor] = {}
    nullspace_ranks: dict[str, int] = {}
    if nullspace_cache is not None and float(nullspace_tau) > 0.0:
        for pname in all_target_params:
            try:
                U_m = wsp.slice_nullspace_basis(nullspace_cache, pname, tau=float(nullspace_tau))
                if U_m.shape[1] > 0:
                    # Re-orthonormalize in FP32 to remove FP16 cache quantization drift
                    U_q, _ = torch.linalg.qr(U_m.to(device=device, dtype=torch.float32), mode="reduced")
                    U_m = U_q.to(device="cpu", dtype=torch.float32).contiguous()
                nullspace_bases[pname] = U_m
                nullspace_ranks[pname] = int(U_m.shape[1])
            except KeyError:
                pass

    deltas: dict[str, torch.Tensor] = {}
    ranks_by_param: dict[str, int | None] = {}

    if method == "alphaedit":
        deltas, ranks_by_param = wsp.compute_depth_separated_wsp_deltas(
            shop_K=shop_K,
            shop_R=shop_R,
            blind_K=blind_K,
            blind_R=blind_R,
            nullspace_bases=nullspace_bases,
            base_norms=base_norms,
            shop_rank_k=int(shop_rank_k),
            blind_rank_k=blind_rank_k,
            shop_lam_ratio=float(shop_lam_ratio),
            blind_lam_ratio=float(blind_lam_ratio),
            shop_scale=float(shop_scale),
            blind_scale=float(blind_scale),
            shop_max_rel_norm=float(shop_max_rel_norm),
            blind_max_rel_norm=float(blind_max_rel_norm),
            shop_layers=s_layers,
            blind_layers=b_layers,
            device=device,
        )
    elif method == "steer2edit":
        for pname, K in shop_K.items():
            wsp.assert_allowed_wsp_param(pname, forbid_gdn_out_proj=True)
            dW = wsp.steer2edit_rank1_fold(
                k_steer=K,
                v_steer=shop_R[pname],
                U_m=nullspace_bases.get(pname),
                scale=float(shop_scale),
                max_rel_norm=float(shop_max_rel_norm),
                W_base_norm=base_norms.get(pname),
            )
            deltas[pname] = dW
            ranks_by_param[pname] = 1
        for pname, K in blind_K.items():
            wsp.assert_allowed_wsp_param(pname)
            dW = wsp.steer2edit_rank1_fold(
                k_steer=K,
                v_steer=blind_R[pname],
                U_m=nullspace_bases.get(pname),
                scale=float(blind_scale),
                max_rel_norm=float(blind_max_rel_norm),
                W_base_norm=base_norms.get(pname),
            )
            deltas[pname] = dW
            ranks_by_param[pname] = 1
    else:
        raise ValueError(f"Unknown Stage 1 WSP method {method!r}; expected 'alphaedit' or 'steer2edit'")

    # Optional 0-extra-param Dormant-SwiGLU surgical rule compilation
    dormant_diagnostics: list[dict[str, Any]] = []
    if dormant_rules:
        from src.human_balatro_env import build_system_prompt

        sys_p_dormant = build_system_prompt()
        rule_layers = sorted({int(r["layer_idx"]) for r in dormant_rules})
        dormant_map = wsp.find_dormant_neurons(base, tokenizer, layers=rule_layers, top_m=64, device=device)
        used_per_layer: Counter[int] = Counter()
        lm_w = base.lm_head.weight.detach()
        fn_w = base.model.norm.weight.detach()

        for rule in dormant_rules:
            l_idx = int(rule["layer_idx"])
            n_neu = int(rule.get("num_neurons", 4))
            off = used_per_layer[l_idx]
            neu_ids = [int(x) for x in dormant_map[l_idx][off : off + n_neu].tolist()]
            used_per_layer[l_idx] += len(neu_ids)

            prefix_ids, pos_id, neg_id = resolve_diverging_action_prefix_and_tokens(
                tokenizer, str(rule["pos_token_text"]), str(rule["neg_token_text"])
            )
            X_pos, h_pos_mean, logits_pos_mean = _collect_pre_mlp_and_residual_stats_for_texts(
                base,
                tokenizer,
                l_idx,
                rule["pos_prompts"],
                system_prompt=sys_p_dormant,
                decision_prefix_ids=prefix_ids,
                format_as_chat=True,
                enable_thinking=enable_thinking,
                device=device,
                max_seq_len=max_seq_len,
            )
            X_neg_game = _collect_pre_mlp_activations_for_texts(
                base,
                tokenizer,
                l_idx,
                rule["neg_prompts"],
                system_prompt=sys_p_dormant,
                decision_prefix_ids=prefix_ids,
                format_as_chat=True,
                enable_thinking=enable_thinking,
                device=device,
                max_seq_len=max_seq_len,
            )
            gate_pname = f"model.layers.{l_idx}.mlp.gate_proj.weight"
            neut_acts, _ = wsp.collect_module_input_activations(
                model=base,
                tokenizer=tokenizer,
                target_param_names=[gate_pname],
                texts=list(wsp.GENERAL_CALIBRATION_CORPUS[:16]),
                max_tokens=128,
                batch_size=4,
                max_length=128,
                device=device,
            )
            X_neg = (
                torch.cat([X_neg_game, neut_acts[gate_pname].T], dim=1).contiguous()
                if gate_pname in neut_acts and neut_acts[gate_pname].shape[0] > 0
                else X_neg_game
            )
            payload_vec = wsp.compute_logit_push_target(
                h_final=h_pos_mean,
                lm_head_weight=lm_w,
                final_norm_weight=fn_w,
                pos_token_id=pos_id,
                neg_token_id=neg_id,
                logits_vec=logits_pos_mean,
                target_margin=float(rule.get("target_margin", 4.0)),
                max_delta_margin=float(rule.get("max_delta_margin", 8.0)),
                alpha=1.0,
                max_rel_norm=float(rule.get("payload_max_rel_norm", 0.12)),
                top_k_neg=1,
            )

            blk = base.model.layers[l_idx]
            r_deltas, r_diag = wsp.compile_surgical_rule_patch(
                layer_idx=l_idx,
                X_pos=X_pos,
                X_neg=X_neg,
                payload_vec=payload_vec,
                neuron_indices=neu_ids,
                W_gate_base=blk.mlp.gate_proj.weight,
                W_up_base=blk.mlp.up_proj.weight,
                W_down_base=blk.mlp.down_proj.weight,
                rule_name=str(rule.get("rule_name", "surgical_rule")),
                payload_scale=float(rule.get("payload_scale", 1.0)),
            )
            dormant_diagnostics.append(r_diag)
            for pname, dW_rule in r_deltas.items():
                wsp.assert_allowed_wsp_param(pname)
                deltas[pname] = (deltas[pname] + dW_rule) if pname in deltas else dW_rule
                if pname not in base_norms:
                    base_norms[pname] = float(wsp.get_param_by_name(base, pname).detach().float().norm().item())

    # Generate matched-norm null-space random control inside exact same P_l, layers, rank-k & sparsity
    rand_deltas = wsp.make_matched_norm_random_control(
        deltas=deltas,
        nullspace_bases=nullspace_bases,
        ranks_by_param=ranks_by_param,
        preserve_sparsity=True,
        seed=int(seed) + 2026,
    )

    # Full guardrail, depth-separation, norm, and orthogonality audit
    per_param_report: dict[str, dict[str, Any]] = {}
    shop_set = set(s_layers)
    blind_set = set(b_layers)
    guardrail_violations: list[str] = []
    max_wsp_rel_leak = 0.0
    max_rand_rel_leak = 0.0
    max_norm_mismatch = 0.0

    for pname in sorted(deltas.keys()):
        try:
            wsp.assert_allowed_wsp_param(pname, forbid_gdn_out_proj=True)
        except ValueError as exc:
            guardrail_violations.append(str(exc))

        l_idx = int(pname.split(".")[2])
        is_shop_p = l_idx in shop_set
        is_blind_p = l_idx in blind_set
        if not dormant_rules:
            if is_shop_p and not ("mlp.gate_proj" in pname or "linear_attn.in_proj_z" in pname):
                guardrail_violations.append(f"Unexpected shop module {pname}")
            if is_blind_p and "mlp.down_proj" not in pname:
                guardrail_violations.append(f"Unexpected blind module {pname}")

        dW = deltas[pname]
        dR = rand_deltas[pname]
        w_base_n = max(1e-8, float(base_norms.get(pname, 1.0)))
        wsp_n = float(dW.norm().item())
        rand_n = float(dR.norm().item())
        rel_n = wsp_n / w_base_n
        norm_mismatch = abs(rand_n - wsp_n) / max(1e-8, wsp_n) if wsp_n > 1e-12 else 0.0

        U_m = nullspace_bases.get(pname)
        orth_wsp = wsp.verify_nullspace_orthogonality(dW, U_m)
        orth_rand = wsp.verify_nullspace_orthogonality(dR, U_m)
        max_wsp_rel_leak = max(max_wsp_rel_leak, float(orth_wsp["rel_leak"]))
        max_rand_rel_leak = max(max_rand_rel_leak, float(orth_rand["rel_leak"]))
        max_norm_mismatch = max(max_norm_mismatch, norm_mismatch)

        per_param_report[pname] = {
            "layer": l_idx,
            "role": "shop_econ" if is_shop_p else ("blind_hand" if is_blind_p else "surgical"),
            "shape": list(dW.shape),
            "rank_k": ranks_by_param.get(pname),
            "nullspace_m": nullspace_ranks.get(pname, 0),
            "base_norm": round(w_base_n, 4),
            "wsp_norm": round(wsp_n, 6),
            "randctrl_norm": round(rand_n, 6),
            "rel_norm": round(rel_n, 6),
            "norm_match_rel_err": round(norm_mismatch, 7),
            "wsp_nullspace_rel_leak": float(f"{orth_wsp['rel_leak']:.3e}"),
            "randctrl_nullspace_rel_leak": float(f"{orth_rand['rel_leak']:.3e}"),
        }

    common_meta = {
        "stage": "stage1_wsp_0sgd",
        "method": method,
        "shop_layers": s_layers,
        "blind_layers": b_layers,
        "nullspace_tau": float(nullspace_tau),
        "shop_rank_k": int(shop_rank_k),
        "blind_rank_k": blind_rank_k,
        "shop_scale": float(shop_scale),
        "blind_scale": float(blind_scale),
        "seed": int(seed),
    }
    wsp_saved = wsp.save_deltas_compact(
        deltas, out_wsp_path, metadata={**common_meta, "variant": "wsp_0sgd"}, dtype=save_dtype
    )
    rand_saved = wsp.save_deltas_compact(
        rand_deltas, out_randctrl_path, metadata={**common_meta, "variant": "matched_norm_randctrl"}, dtype=save_dtype
    )

    rel_norms_list = [v["rel_norm"] for v in per_param_report.values()]
    report = {
        "status": "PASS" if not guardrail_violations else "FAIL",
        "guardrails_passed": len(guardrail_violations) == 0,
        "guardrail_violations": guardrail_violations,
        "method": method,
        "shop_layers": s_layers,
        "blind_layers": b_layers,
        "calibration_counts": collect_counts,
        "num_edited_tensors": len(deltas),
        "num_shop_tensors": sum(1 for v in per_param_report.values() if v["role"] == "shop_econ"),
        "num_blind_tensors": sum(1 for v in per_param_report.values() if v["role"] == "blind_hand"),
        "nullspace_tau": float(nullspace_tau),
        "nullspace_covered_tensors": len(nullspace_bases),
        "mean_rel_norm": round(sum(rel_norms_list) / max(1, len(rel_norms_list)), 6),
        "max_rel_norm": round(max(rel_norms_list) if rel_norms_list else 0.0, 6),
        "max_wsp_nullspace_rel_leak": float(f"{max_wsp_rel_leak:.3e}"),
        "max_randctrl_nullspace_rel_leak": float(f"{max_rand_rel_leak:.3e}"),
        "max_matched_norm_rel_err": float(f"{max_norm_mismatch:.3e}"),
        "dormant_rules": dormant_diagnostics,
        "outputs": {
            "wsp_delta_pt": str(wsp_saved),
            "randctrl_delta_pt": str(rand_saved),
        },
        "wall_sec": round(time.perf_counter() - t0, 3),
        "per_param": per_param_report,
    }

    if out_report_path is not None:
        rp = Path(out_report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        report["outputs"]["report_json"] = str(rp)

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run Stage 1 Pure 0-SGD Depth-Separated WSP on Qwen/Qwen3.5-2B + matched-norm random control."
    )
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument(
        "--train-jsonl",
        type=str,
        nargs="+",
        required=True,
        help="Calibration JSONL file(s), e.g. data/sft_highscore_v1.jsonl (also supports CF-DPO pairs JSONL)",
    )
    ap.add_argument(
        "--nullspace-cache",
        type=str,
        default="cache/neutral_nullspace_L08_23.pt",
        help="Path to neutral null-space cache .pt",
    )
    ap.add_argument(
        "--build-nullspace-if-missing",
        action="store_true",
        help="Automatically build null-space cache via wsp_toolkit if missing",
    )
    ap.add_argument("--out-wsp", type=str, default="checkpoints/stage1_wsp_0sgd.pt")
    ap.add_argument("--out-randctrl", type=str, default="checkpoints/stage1_wsp_randctrl.pt")
    ap.add_argument("--out-report", type=str, default="checkpoints/stage1_wsp_report.json")
    ap.add_argument("--method", choices=["alphaedit", "steer2edit"], default="alphaedit")
    ap.add_argument("--shop-layers", type=str, default="8..18")
    ap.add_argument("--blind-layers", type=str, default="19..23")
    ap.add_argument("--max-shop", type=int, default=96)
    ap.add_argument("--max-blind", type=int, default=96)
    ap.add_argument("--nullspace-tau", type=float, default=0.90)
    ap.add_argument("--shop-rank-k", type=int, default=4)
    ap.add_argument("--blind-rank-k", type=int, default=0, help="0 means full null-space rank (None)")
    ap.add_argument("--shop-lam-ratio", type=float, default=0.35)
    ap.add_argument("--blind-lam-ratio", type=float, default=0.25)
    ap.add_argument("--shop-scale", type=float, default=0.60)
    ap.add_argument("--blind-scale", type=float, default=1.00)
    ap.add_argument("--shop-max-rel-norm", type=float, default=0.03)
    ap.add_argument("--blind-max-rel-norm", type=float, default=0.05)
    ap.add_argument("--target-margin", type=float, default=4.0)
    ap.add_argument("--max-delta-margin", type=float, default=8.0)
    ap.add_argument("--push-alpha", type=float, default=1.0)
    ap.add_argument("--push-max-rel-norm", type=float, default=0.15)
    ap.add_argument("--top-k-neg", type=int, default=5)
    ap.add_argument("--max-seq-len", type=int, default=1792)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--dormant-rules-json", type=str, default=None, help="Optional JSON list of Dormant-SwiGLU rules")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--save-fp32", action="store_true", help="Save .pt deltas in fp32 instead of bf16")
    ap.add_argument("--vram-fraction", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), 0)
        torch.set_float32_matmul_precision("high")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(args.dtype.lower(), torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": None,
        "trust_remote_code": True,
        "use_kernels": False,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs).to(device)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs).to(device)
    model.eval()

    num_layers = len(model.model.layers)
    s_layers = wsp.parse_layer_range(args.shop_layers, num_layers=num_layers)
    b_layers = wsp.parse_layer_range(args.blind_layers, num_layers=num_layers)

    ns_cache: dict[str, Any] | None = None
    ns_path = Path(args.nullspace_cache) if args.nullspace_cache else None
    if ns_path is not None and ns_path.exists():
        ns_cache = torch.load(ns_path, map_location="cpu", weights_only=True)
    elif ns_path is not None and args.build_nullspace_if_missing:
        target_params = wsp.list_editable_param_names(
            model, layers=s_layers, module_names=["gate_proj", "in_proj_z"]
        ) + wsp.list_editable_param_names(
            model, layers=b_layers, module_names=["down_proj"]
        )
        ns_cache = wsp.build_or_load_nullspace_cache(
            model=model,
            tokenizer=tokenizer,
            cache_path=ns_path,
            param_names=target_params,
            layers=sorted(set(s_layers) | set(b_layers)),
            device=device,
            force_rebuild=True,
        )
    elif ns_path is not None:
        raise FileNotFoundError(
            f"Null-space cache not found at {ns_path}. Wait for build or pass --build-nullspace-if-missing."
        )

    records = load_jsonl_records(args.train_jsonl)
    dormant_rules = (
        json.loads(Path(args.dormant_rules_json).read_text(encoding="utf-8"))
        if args.dormant_rules_json
        else None
    )

    report = build_stage1_depth_separated_wsp(
        model=model,
        tokenizer=tokenizer,
        calibration_records=records,
        nullspace_cache=ns_cache,
        out_wsp_path=args.out_wsp,
        out_randctrl_path=args.out_randctrl,
        out_report_path=args.out_report,
        method=args.method,
        shop_layers=s_layers,
        blind_layers=b_layers,
        max_shop=int(args.max_shop),
        max_blind=int(args.max_blind),
        nullspace_tau=float(args.nullspace_tau),
        shop_rank_k=int(args.shop_rank_k),
        blind_rank_k=int(args.blind_rank_k) if int(args.blind_rank_k) > 0 else None,
        shop_lam_ratio=float(args.shop_lam_ratio),
        blind_lam_ratio=float(args.blind_lam_ratio),
        shop_scale=float(args.shop_scale),
        blind_scale=float(args.blind_scale),
        shop_max_rel_norm=float(args.shop_max_rel_norm),
        blind_max_rel_norm=float(args.blind_max_rel_norm),
        target_margin=float(args.target_margin),
        max_delta_margin=float(args.max_delta_margin),
        push_alpha=float(args.push_alpha),
        push_max_rel_norm=float(args.push_max_rel_norm),
        top_k_neg=int(args.top_k_neg),
        max_seq_len=int(args.max_seq_len),
        enable_thinking=bool(args.enable_thinking),
        dormant_rules=dormant_rules,
        device=device,
        save_dtype=torch.float32 if args.save_fp32 else torch.bfloat16,
        seed=int(args.seed),
    )
    print(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False))
    return 0 if report["guardrails_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
