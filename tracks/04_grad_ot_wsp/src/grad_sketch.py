"""8 GB VRAM-safe GPU CountSketch policy-gradient extractor & decision-token masking for Qwen3.5-2B.

Fixes all four hardware/methodological traps found in `grad_ot_axis.py`:
  1. Sliced completion-only `lm_head` + fused `-F.cross_entropy(..., reduction="none")`
     (never materializes [B, L, 248320] FP32 full-sequence logits).
  2. `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`
     + `enable_input_require_grads()` + `model.train()` (Qwen3.5 has 0 dropout; avoids HF silently
     skipping checkpointing in `model.eval()`).
  3. Precomputed deterministic GPU CountSketch hash/sign buffers using `torch.scatter_add_`
     (~2 ms/turn instead of ~8-15 s/turn CPU `np.add.at`).
  4. Exact Balatro decision-token-only mask (isolating the 2-6 tool-name/argument payload tokens
     from the ~64% fixed `<tool_call>` JSON wrapper) alongside full-completion mask ablation.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

GQA_LAYERS: set[int] = {3, 7, 11, 15, 19, 23}
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "in_proj_a",
    "in_proj_b",
    "conv1d",
    "A_log",
    "dt_bias",
    "lm_head",
    "embed_tokens",
)

# Regex matching Balatro tool call JSON fields:
#   <tool_call>\n{"name": "open_booster", "arguments": {"index": 0}}\n</tool_call>
_NAME_VAL_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_ARGS_OBJ_RE = re.compile(r'"arguments"\s*:\s*\{(.*?)\}\s*\}', flags=re.DOTALL)


def find_decision_char_spans(completion_text: str) -> tuple[list[tuple[int, int]], bool]:
    """Return character spans covering strictly the Balatro decision payload (tool name + non-empty args).

    Returns `(spans, used_fallback)`.
    For `<tool_call>\\n{"name": "open_booster", "arguments": {"index": 0}}\\n</tool_call>`:
      - span 1 covers `open_booster`
      - span 2 covers `"index": 0` (omitted when arguments is `{}`)
    Pure boilerplate (`<tool_call>`, `{"name": "`, `", "arguments": {`, `}\\n</tool_call>`) is excluded!
    """
    spans: list[tuple[int, int]] = []
    m_name = _NAME_VAL_RE.search(completion_text)
    if m_name:
        spans.append((m_name.start(1), m_name.end(1)))
    m_args = _ARGS_OBJ_RE.search(completion_text)
    if m_args:
        inner = m_args.group(1)
        if inner.strip():
            # Trim leading/trailing whitespace inside `{ ... }`
            lead = len(inner) - len(inner.lstrip())
            trail = len(inner) - len(inner.rstrip())
            s0 = m_args.start(1) + lead
            e0 = m_args.end(1) - trail
            if e0 > s0:
                spans.append((s0, e0))
    if spans:
        return spans, False

    # Fallback for malformed / non-JSON Stock-2B generations: keep everything inside <tool_call>...</tool_call>,
    # or the full completion if no tags exist.
    stripped = completion_text.strip()
    if not stripped:
        return [], True
    s_idx = completion_text.find("<tool_call>")
    e_idx = completion_text.rfind("</tool_call>")
    if s_idx != -1:
        a = s_idx + len("<tool_call>")
        b = e_idx if e_idx > a else len(completion_text)
        if completion_text[a:b].strip():
            return [(a, b)], True
    return [(0, len(completion_text))], True


def build_completion_token_mask(
    tokenizer: Any,
    completion_text: str,
    decision_only: bool = True,
) -> tuple[list[int], list[bool], bool]:
    """Tokenize `completion_text` and build a boolean mask over completion tokens.

    Uses exact `offset_mapping` when available (all HF fast tokenizers, including Qwen3.5)
    so token boundaries match character spans without re-tokenization mismatch.
    """
    if not completion_text:
        return [], [], True
    enc = tokenizer(
        completion_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    c_ids = [int(x) for x in enc["input_ids"]]
    offsets = enc.get("offset_mapping")
    if not decision_only:
        return c_ids, [True] * len(c_ids), False

    spans, used_fallback = find_decision_char_spans(completion_text)
    if not spans or offsets is None:
        return c_ids, [True] * len(c_ids), True

    mask: list[bool] = []
    for tok_start, tok_end in offsets:
        # Exclude empty zero-width offsets
        if tok_end <= tok_start:
            mask.append(False)
            continue
        hit = any((tok_start < sp_end and tok_end > sp_start) for sp_start, sp_end in spans)
        mask.append(hit)

    if not any(mask):
        return c_ids, [True] * len(c_ids), True
    return c_ids, mask, used_fallback


def select_target_params(
    model: Any,
    layers: list[int],
    modules: tuple[str, ...] = ("mlp.gate_proj", "linear_attn.in_proj_z"),
) -> list[tuple[str, torch.nn.Parameter]]:
    """Select exact allowed 2D parameters on specified layers (strictly respecting WSP guardrails)."""
    layer_set = set(int(l) for l in layers)
    selected: list[tuple[str, torch.nn.Parameter]] = []
    for name, param in model.named_parameters():
        if param.ndim != 2:
            continue
        if any(bad in name for bad in FORBIDDEN_SUBSTRINGS):
            continue
        parts = name.split(".")
        # Expected: model.layers.{L}.{submodule}.weight
        if len(parts) < 5 or parts[0] != "model" or parts[1] != "layers" or not parts[2].isdigit():
            continue
        l_idx = int(parts[2])
        if l_idx not in layer_set:
            continue
        sub = ".".join(parts[3:-1])
        if sub in modules and parts[-1] == "weight":
            selected.append((name, param))
    return selected


class GPUCountSketchProjector:
    """Fast, deterministic blockwise Rademacher CountSketch onto R^d using GPU `scatter_add_`.

    Caches one `(buckets, signs)` buffer per unique `(param_name)` on GPU if small, or per
    unique `(numel, seed_group)` to stay strictly under ~120 MB VRAM on an 8 GB RTX 5070.
    Wait: for exact reproducibility across parameter blocks of the same shape, we generate
    a per-parameter cyclic index shift on top of one shared `(buckets, signs)` pool per unique
    `numel`! That gives independent per-parameter hash assignments in O(1) extra VRAM (~65 MB total
    for both 12.58M and 4.19M shapes combined).
    """

    def __init__(self, sketch_dim: int = 512, device: str = "cuda") -> None:
        self.sketch_dim = int(sketch_dim)
        self.device = torch.device(device)
        self._pool: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_pool(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        if n not in self._pool:
            gen = torch.Generator(device="cpu").manual_seed(0x5EED_0000 ^ (n & 0xFFFFFFFF))
            # int16 buckets (sufficient up to sketch_dim=32767) and int8 signs {-1, +1} -> only 3 bytes/elem!
            # 12.58M elems * 3 bytes = 37.7 MB VRAM!
            buckets = torch.randint(0, self.sketch_dim, (n,), generator=gen, dtype=torch.int16)
            signs = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.int8) * 2 - 1)
            self._pool[n] = (buckets.to(self.device), signs.to(self.device))
        return self._pool[n]

    @torch.no_grad()
    def project_into(self, grad: torch.Tensor, param_name: str, acc: torch.Tensor) -> None:
        """Accumulate deterministic CountSketch(grad) into FP32 `acc` [sketch_dim] on `self.device`."""
        flat = grad.detach().reshape(-1)
        n = int(flat.numel())
        if n == 0:
            return
        buckets_base, signs_base = self._get_pool(n)
        # Deterministic per-parameter hash salt -> distinct bucket permutation + sign flip per layer
        h_bytes = hashlib.sha1(param_name.encode("utf-8")).digest()
        shift_b = int.from_bytes(h_bytes[:4], "little") % self.sketch_dim
        roll_k = int.from_bytes(h_bytes[4:8], "little") % n
        sign_flip = 1.0 if (h_bytes[8] & 1) == 0 else -1.0

        # Apply cyclic shift on flat values (zero extra large integer index copies) + bucket shift
        vals = torch.roll(flat, shifts=roll_k) if roll_k != 0 else flat
        vals_fp32 = vals.to(device=self.device, dtype=torch.float32) * (signs_base.to(torch.float32) * sign_flip)
        idx = ((buckets_base.to(torch.int64) + shift_b) % self.sketch_dim)
        acc.scatter_add_(0, idx, vals_fp32)

    def clear(self) -> None:
        self._pool.clear()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def compute_sliced_completion_logprob(
    model: Any,
    prompt_ids: list[int],
    comp_ids: list[int],
    comp_mask: list[bool],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute mean log pi_theta(y_masked | x) without materializing full-sequence 248k-vocab logits.

    Returns:
      - `mean_logp`: scalar tensor (differentiable) = mean log-prob over masked completion tokens
      - `h_comp_mean`: detached FP32 [d_model] mean hidden state over masked completion tokens
      - `h_prompt_last`: detached FP32 [d_model] hidden state at the last prompt token (decision state)
    """
    p_len = len(prompt_ids)
    c_len = len(comp_ids)
    assert c_len > 0 and len(comp_mask) == c_len

    full_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
    base_model = getattr(model, "model", None) or getattr(model, "backbone", None)
    if base_model is None:
        raise AttributeError("Model lacks `.model` / `.backbone` attribute for sliced lm_head forward")

    out = base_model(input_ids=full_ids, use_cache=False)
    hidden = out.last_hidden_state  # [1, p_len + c_len, d_model]

    # Token comp_ids[k] (at full_ids index p_len + k) is predicted by hidden[:, p_len + k - 1, :]
    pred_h = hidden[0, p_len - 1 : p_len + c_len - 1, :]  # [c_len, d_model]
    mask_t = torch.tensor(comp_mask, dtype=torch.bool, device=device)
    sel_h = pred_h[mask_t]  # [n_masked, d_model]
    sel_targets = torch.tensor(comp_ids, dtype=torch.long, device=device)[mask_t]  # [n_masked]

    # Project ONLY the masked completion positions (typically 2-35 tokens!) through lm_head -> <50 MB!
    logits_sel = model.lm_head(sel_h).float()  # [n_masked, vocab]
    per_tok_nll = F.cross_entropy(logits_sel, sel_targets, reduction="none")
    mean_logp = -per_tok_nll.mean()

    h_comp_mean = sel_h.detach().float().mean(dim=0).cpu()
    h_prompt_last = hidden[0, p_len - 1, :].detach().float().cpu()
    return mean_logp, h_comp_mean, h_prompt_last


def extract_gradient_sketches_and_hiddens(
    model: Any,
    tokenizer: Any,
    formatted_prompts: list[str],
    completions: list[str],
    param_groups: dict[str, list[tuple[str, torch.nn.Parameter]]],
    sketch_dim: int = 512,
    decision_only: bool = True,
    max_prompt_tokens: int = 1280,
    device: str = "cuda",
    log_every: int = 50,
) -> dict[str, Any]:
    """Single-backward-pass extraction of 512D GPU-sketched gradients for one or more parameter groups.

    Using a single backward pass across the union of `param_groups`, we extract sketches for
    e.g. BOTH `L13..21 (gate_proj + in_proj_z)` AND `L16..23 (down_proj + gate_proj)` simultaneously!
    Also returns frozen last-prompt and completion-mean hidden states for the hidden-state baseline.
    """
    dev = torch.device(device)
    union_params: dict[int, tuple[str, torch.nn.Parameter]] = {}
    for plist in param_groups.values():
        for name, p in plist:
            union_params[id(p)] = (name, p)

    prev_grad_flags = {id(p): p.requires_grad for _, p in model.named_parameters()}
    prev_training = model.training
    prev_gc = getattr(model, "is_gradient_checkpointing", False)

    for _, p in model.named_parameters():
        p.requires_grad_(id(p) in union_params)
        p.grad = None

    # Enable gradient checkpointing safely (requires train() mode in HF Qwen3.5!)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()

    projector = GPUCountSketchProjector(sketch_dim=sketch_dim, device=device)
    n_items = len(formatted_prompts)
    sketches: dict[str, np.ndarray] = {
        gname: np.zeros((n_items, sketch_dim), dtype=np.float64) for gname in param_groups
    }
    sketches_modnorm: dict[str, np.ndarray] = {
        gname: np.zeros((n_items, sketch_dim), dtype=np.float64) for gname in param_groups
    }
    grad_norms: dict[str, np.ndarray] = {gname: np.zeros(n_items, dtype=np.float64) for gname in param_groups}
    mod_energy_sums: dict[str, dict[str, float]] = {
        gname: {pname: 0.0 for pname, _ in plist} for gname, plist in param_groups.items()
    }
    h_comp_list: list[np.ndarray] = []
    h_prompt_list: list[np.ndarray] = []
    mean_logps = np.zeros(n_items, dtype=np.float64)
    masked_tok_counts = np.zeros(n_items, dtype=np.int32)
    full_tok_counts = np.zeros(n_items, dtype=np.int32)
    mask_fallbacks = 0

    try:
        for i in range(n_items):
            p_ids = tokenizer.encode(formatted_prompts[i], add_special_tokens=False)
            if len(p_ids) > max_prompt_tokens:
                p_ids = p_ids[-max_prompt_tokens:]
            c_ids, c_mask, used_fb = build_completion_token_mask(
                tokenizer, completions[i], decision_only=decision_only
            )
            if used_fb:
                mask_fallbacks += 1
            if not p_ids or not c_ids:
                h_comp_list.append(np.zeros(model.config.hidden_size, dtype=np.float32))
                h_prompt_list.append(np.zeros(model.config.hidden_size, dtype=np.float32))
                continue

            full_tok_counts[i] = len(c_ids)
            masked_tok_counts[i] = int(sum(c_mask))

            for _, p in union_params.values():
                p.grad = None

            mean_logp, h_comp, h_prompt = compute_sliced_completion_logprob(
                model=model,
                prompt_ids=p_ids,
                comp_ids=c_ids,
                comp_mask=c_mask,
                device=dev,
            )
            mean_logp.backward()

            mean_logps[i] = float(mean_logp.detach().item())
            h_comp_list.append(h_comp.numpy())
            h_prompt_list.append(h_prompt.numpy())

            for gname, plist in param_groups.items():
                acc = torch.zeros(sketch_dim, dtype=torch.float32, device=dev)
                acc_mn = torch.zeros(sketch_dim, dtype=torch.float32, device=dev)
                sq_norm = 0.0
                for pname, p in plist:
                    if p.grad is None:
                        continue
                    g_sq = float(p.grad.detach().float().square().sum().item())
                    sq_norm += g_sq
                    mod_energy_sums[gname][pname] += g_sq
                    # Project raw gradient once, then reuse for both raw & per-module unit-normalized sketches!
                    tmp = torch.zeros(sketch_dim, dtype=torch.float32, device=dev)
                    projector.project_into(p.grad, pname, tmp)
                    acc.add_(tmp)
                    tmp_nrm = float(tmp.norm().item())
                    if tmp_nrm > 1e-12:
                        acc_mn.add_(tmp, alpha=1.0 / tmp_nrm)
                acc_np = acc.cpu().numpy().astype(np.float64)
                nrm = float(np.linalg.norm(acc_np))
                if nrm > 1e-12 and np.all(np.isfinite(acc_np)):
                    sketches[gname][i] = acc_np / nrm
                acc_mn_np = acc_mn.cpu().numpy().astype(np.float64)
                nrm_mn = float(np.linalg.norm(acc_mn_np))
                if nrm_mn > 1e-12 and np.all(np.isfinite(acc_mn_np)):
                    sketches_modnorm[gname][i] = acc_mn_np / nrm_mn
                grad_norms[gname][i] = float(np.sqrt(max(0.0, sq_norm)))

            for _, p in union_params.values():
                p.grad = None

            if log_every > 0 and ((i + 1) % log_every == 0 or i + 1 == n_items):
                print(
                    f"  [grad_sketch] {i+1}/{n_items} (decision_only={decision_only}, "
                    f"mean_masked_toks={float(np.mean(masked_tok_counts[:i+1])):.1f})",
                    flush=True,
                )
    finally:
        projector.clear()
        for _, p in model.named_parameters():
            p.grad = None
            p.requires_grad_(prev_grad_flags[id(p)])
        if (not prev_gc) and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.train(prev_training)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    mod_energy_shares: dict[str, dict[str, float]] = {}
    for gname, d_e in mod_energy_sums.items():
        tot_e = max(1e-12, sum(d_e.values()))
        mod_energy_shares[gname] = {k: round(v / tot_e, 4) for k, v in sorted(d_e.items(), key=lambda kv: -kv[1])}

    return {
        "sketches": sketches,
        "sketches_modnorm": sketches_modnorm,
        "grad_norms": grad_norms,
        "mod_energy_shares": mod_energy_shares,
        "h_comp": np.stack(h_comp_list, axis=0).astype(np.float64),
        "h_prompt": np.stack(h_prompt_list, axis=0).astype(np.float64),
        "mean_logps": mean_logps,
        "masked_tok_counts": masked_tok_counts,
        "full_tok_counts": full_tok_counts,
        "mask_fallback_rate": float(mask_fallbacks) / max(1, n_items),
    }


def accumulate_weighted_parameter_gradients(
    model: Any,
    tokenizer: Any,
    formatted_prompts: list[str],
    completions: list[str],
    sample_weights: dict[str, list[float]],  # arm_name -> weights[i] (positive or negative!)
    target_params: list[tuple[str, torch.nn.Parameter]],
    decision_only: bool = True,
    max_prompt_tokens: int = 1280,
    device: str = "cuda",
    log_every: int = 50,
) -> dict[str, dict[str, torch.Tensor]]:
    """Single-pass accumulation of exact FP32 parameter-space weighted gradients for multiple Stage-1 arms.

    Each arm computes `G_arm[name] = sum_i sample_weights[arm][i] * grad_W log pi(y_i | x_i)` on CPU FP32,
    so Pos-Only SFT, Unweighted Contrast (1-step DPO), and Kantorovich Margin-Weighted Contrast all
    finish in ONE forward+backward sweep over the calibration pairs (zero redundant backprop)!
    """
    dev = torch.device(device)
    target_ids = {id(p) for _, p in target_params}
    prev_grad_flags = {id(p): p.requires_grad for _, p in model.named_parameters()}
    prev_training = model.training
    prev_gc = getattr(model, "is_gradient_checkpointing", False)

    for _, p in model.named_parameters():
        p.requires_grad_(id(p) in target_ids)
        p.grad = None

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()

    accum: dict[str, dict[str, torch.Tensor]] = {
        arm: {name: torch.zeros(p.shape, dtype=torch.float32, device="cpu") for name, p in target_params}
        for arm in sample_weights
    }
    n_items = len(formatted_prompts)

    try:
        for i in range(n_items):
            # Skip item if every arm gives it 0 weight
            if all(abs(sample_weights[arm][i]) <= 1e-12 for arm in sample_weights):
                continue
            p_ids = tokenizer.encode(formatted_prompts[i], add_special_tokens=False)
            if len(p_ids) > max_prompt_tokens:
                p_ids = p_ids[-max_prompt_tokens:]
            c_ids, c_mask, _ = build_completion_token_mask(
                tokenizer, completions[i], decision_only=decision_only
            )
            if not p_ids or not c_ids:
                continue

            for _, p in target_params:
                p.grad = None

            mean_logp, _, _ = compute_sliced_completion_logprob(
                model=model,
                prompt_ids=p_ids,
                comp_ids=c_ids,
                comp_mask=c_mask,
                device=dev,
            )
            mean_logp.backward()

            for name, p in target_params:
                if p.grad is None:
                    continue
                g_cpu = p.grad.detach().to(device="cpu", dtype=torch.float32)
                for arm, w_list in sample_weights.items():
                    wi = float(w_list[i])
                    if abs(wi) > 1e-12:
                        accum[arm][name].add_(g_cpu, alpha=wi)
                p.grad = None

            if log_every > 0 and ((i + 1) % log_every == 0 or i + 1 == n_items):
                print(f"  [param_grad_accum] {i+1}/{n_items} (arms={list(sample_weights.keys())})", flush=True)
    finally:
        for _, p in model.named_parameters():
            p.grad = None
            p.requires_grad_(prev_grad_flags[id(p)])
        if (not prev_gc) and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.train(prev_training)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return accum
