"""Ultra-Fast (~90s) Local 8 GB VRAM Counterfactual Pivot-Shop DPO Trainer for Qwen/Qwen3.5-2B.

Given counterfactual preference pairs `(prompt, chosen_action, rejected_action, weight)`
(e.g., shop/pivot rollbacks choosing Baron/Mime/Blueprint/Photochad/Retcon/Antimatter or
fixing joker/hand ordering):
  1. Precomputes exact scalar `(ref_logp_chosen, ref_logp_rejected)` in ONE fast
     `torch.inference_mode()` pass -> **ZERO reference model sits in VRAM** (~4.7 GB peak!).
  2. Runs constrained beta-DPO + SFT chosen-action anchor, default layer-gated to **`L13..L21`**
     (protecting `L00..L12` parsing & `L22..L23` tool-formatting head!), with mandatory
     completion-only `lm_head` slicing and `0.5x` LR on `linear_attn.`.
  3. Enforces strict `pref_acc` early-stopping guardrail (`stop if pref_acc >= 0.72`) to prevent
     over-pushing small preference banks.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128" if sys.platform == "win32" else "expandable_segments:True,max_split_size_mb:128",
)
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

import argparse
import json
import math
import random
import signal
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import train_lora_local as tll
import wsp_toolkit as wsp


_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[train_cfdpo_local] Signal {signum} received; will checkpoint after current step.", flush=True)


# ---------------------------------------------------------------------------
# Preference Pair Data & Tokenization
# ---------------------------------------------------------------------------
@dataclass
class TokenizedPrefPair:
    prompt_ids: list[int]
    chosen_ids: list[int]
    rejected_ids: list[int]
    weight: float = 1.0
    ref_chosen_logp: float = 0.0
    ref_rejected_logp: float = 0.0


def _format_prompt_str(rec: dict[str, Any], tokenizer: Any, enable_thinking: bool = False) -> str | None:
    if "messages" in rec and isinstance(rec["messages"], list):
        msgs = rec["messages"]
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            )
        except TypeError:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    prompt_text = rec.get("prompt", rec.get("prompt_observation", rec.get("prompt_text")))
    if prompt_text is None:
        return None
    prompt_text = str(prompt_text)
    if rec.get("raw_prompt", False) or "<|im_start|>" in prompt_text:
        return prompt_text
    msgs = []
    if rec.get("system"):
        msgs.append({"role": "system", "content": str(rec["system"])})
    msgs.append({"role": "user", "content": prompt_text})
    try:
        return str(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        )
    except TypeError:
        return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))


def _encode_prompt(rec: dict[str, Any], tokenizer: Any, enable_thinking: bool = False) -> list[int] | None:
    if "prompt_ids" in rec:
        return [int(t) for t in rec["prompt_ids"]]
    prompt_str = _format_prompt_str(rec, tokenizer, enable_thinking=enable_thinking)
    if prompt_str is None:
        return None
    return tokenizer.encode(prompt_str, add_special_tokens=False)


def _encode_completion(
    rec: dict[str, Any],
    id_keys: tuple[str, ...],
    text_keys: tuple[str, ...],
    tokenizer: Any,
    *,
    prompt_str: str = "",
) -> list[int] | None:
    eos_id = tokenizer.eos_token_id
    c_ids: list[int] | None = None
    for k in id_keys:
        if k in rec and rec[k] is not None:
            c_ids = [int(t) for t in rec[k]]
            break
    if c_ids is None:
        for k in text_keys:
            if k in rec and rec[k] is not None:
                txt = str(rec[k])
                if txt:
                    if prompt_str:
                        txt = tll._strip_redundant_think_prefix(prompt_str, txt)
                    c_ids = tokenizer.encode(txt, add_special_tokens=False)
                break
    if not c_ids:
        return None
    if eos_id is not None and c_ids[-1] != eos_id:
        c_ids = c_ids + [int(eos_id)]
    return c_ids


def load_preference_pairs(
    jsonl_paths: list[str | Path],
    tokenizer: Any,
    max_seq_len: int = 1792,
    enable_thinking: bool = False,
    min_weight: float = 0.1,
    max_weight: float = 6.0,
) -> list[TokenizedPrefPair]:
    """Load `(prompt, chosen_action, rejected_action, weight)` pairs from one or more JSONL files."""
    pairs: list[TokenizedPrefPair] = []
    for jp in jsonl_paths:
        with Path(jp).open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                prompt_str = (
                    ""
                    if "prompt_ids" in rec
                    else (_format_prompt_str(rec, tokenizer, enable_thinking=enable_thinking) or "")
                )
                p_ids = (
                    [int(t) for t in rec["prompt_ids"]]
                    if "prompt_ids" in rec
                    else (tokenizer.encode(prompt_str, add_special_tokens=False) if prompt_str else None)
                )
                c_ids = _encode_completion(
                    rec,
                    id_keys=("chosen_ids", "win_comp_ids"),
                    text_keys=("chosen_action", "chosen", "chosen_completion", "win_action"),
                    tokenizer=tokenizer,
                    prompt_str=prompt_str,
                )
                r_ids = _encode_completion(
                    rec,
                    id_keys=("rejected_ids", "lose_comp_ids"),
                    text_keys=("rejected_action", "rejected", "rejected_completion", "lose_action"),
                    tokenizer=tokenizer,
                    prompt_str=prompt_str,
                )
                if not p_ids or not c_ids or not r_ids or c_ids == r_ids:
                    continue

                max_comp = max(len(c_ids), len(r_ids))
                if len(p_ids) + max_comp > max_seq_len:
                    keep_p = max(1, max_seq_len - max_comp)
                    if keep_p > 128 and len(p_ids) > keep_p:
                        head = min(64, keep_p // 4)
                        p_ids = p_ids[:head] + p_ids[-(keep_p - head) :]
                    else:
                        p_ids = p_ids[-keep_p:]
                    c_ids = c_ids[: max(1, max_seq_len - len(p_ids))]
                    r_ids = r_ids[: max(1, max_seq_len - len(p_ids))]

                raw_w = float(rec.get("weight", rec.get("margin", 1.0)))
                if not math.isfinite(raw_w) or raw_w <= 0.0:
                    raw_w = 1.0
                weight = max(float(min_weight), min(float(max_weight), raw_w))

                pairs.append(
                    TokenizedPrefPair(
                        prompt_ids=p_ids,
                        chosen_ids=c_ids,
                        rejected_ids=r_ids,
                        weight=weight,
                    )
                )
    return pairs


# ---------------------------------------------------------------------------
# Completion-Only Sequence Log-Prob, DPO Loss & Early-Stop Guardrail
# ---------------------------------------------------------------------------
def compute_sequence_logp(
    backbone: torch.nn.Module,
    lm_head: torch.nn.Module,
    prompt_ids: list[int],
    comp_ids: list[int],
    device: str,
    max_seq_len: int = 1792,
    margin_mode: str = "avg_scaled",
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute completion-only `(logp_score, avg_nll, n_valid)` WITHOUT full-sequence logits.

    - `margin_mode == "avg_scaled"`: returns average per-token log-prob `-avg_nll` (later scaled
      by `margin_scale=40.0` in DPO, preventing length bias between verbose and terse actions).
    - `margin_mode == "sum"`: returns exact total sequence log-prob `-sum_nll`.
    """
    full_ids = (prompt_ids + comp_ids)[:max_seq_len]
    labels = ([-100] * len(prompt_ids) + comp_ids)[:max_seq_len]
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    lbl = torch.tensor([labels], dtype=torch.long, device=device)
    shift_lbl = lbl[:, 1:]
    vm = shift_lbl != -100
    n_valid = int(vm.sum().item())

    try:
        bb_out = backbone(input_ids=inp, use_cache=False)
    except TypeError:
        bb_out = backbone(input_ids=inp)

    hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out
    shift_h = hidden[:, :-1, :]
    if n_valid == 0:
        z = (shift_h.sum() * 0.0).float()
        return z, z, 0

    comp_h = shift_h[vm]
    logits = lm_head(comp_h).float()
    per_tok_nll = F.cross_entropy(logits, shift_lbl[vm], reduction="none")
    avg_nll = per_tok_nll.mean()
    if margin_mode == "sum":
        logp = -per_tok_nll.sum()
    elif margin_mode == "avg_scaled":
        logp = -avg_nll
    else:
        raise ValueError(f"Unknown margin_mode '{margin_mode}'; expected 'avg_scaled' or 'sum'")
    return logp, avg_nll, n_valid


def compute_cfdpo_pair_loss(
    pol_chosen: torch.Tensor,
    pol_rejected: torch.Tensor,
    ref_chosen: float,
    ref_rejected: float,
    chosen_nll: torch.Tensor,
    beta: float = 0.20,
    sft_weight: float = 0.35,
    pair_weight: float = 1.0,
    margin_scale: float = 40.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact weighted beta-DPO + SFT chosen-action anchor loss for one preference pair.

    Returns:
      (total_weighted_loss, dpo_loss_unweighted, scaled_margin)
    """
    log_ratio_diff = (pol_chosen - float(ref_chosen)) - (pol_rejected - float(ref_rejected))
    margin = float(margin_scale) * log_ratio_diff
    dpo_loss = -F.logsigmoid(float(beta) * margin)
    total_loss = float(pair_weight) * (dpo_loss + float(sft_weight) * chosen_nll)
    return total_loss, dpo_loss, margin


class PrefAccEarlyStopper:
    """Strict `pref_acc` early-stopping guardrail (default: stop if `pref_acc >= 0.72`).

    Prevents over-pushing small counterfactual preference banks while avoiding premature
    single-sample stops via `min_steps` and `min_pairs` gates.
    """

    def __init__(
        self,
        max_pref_acc: float = 0.72,
        min_steps: int = 2,
        min_pairs: int = 16,
        window_size: int | None = None,
    ) -> None:
        self.max_pref_acc = float(max_pref_acc)
        self.min_steps = int(min_steps)
        self.min_pairs = int(min_pairs)
        self.window_size = window_size
        self._hits: deque[int] = deque(maxlen=window_size) if window_size else deque()
        self.total_pairs: int = 0
        self.total_hits: int = 0

    def record(self, margin_value: float) -> None:
        hit = 1 if float(margin_value) > 0.0 else 0
        self._hits.append(hit)
        self.total_pairs += 1
        self.total_hits += hit

    @property
    def current_acc(self) -> float:
        if not self._hits:
            return 0.0
        return float(sum(self._hits)) / float(len(self._hits))

    @property
    def cumulative_acc(self) -> float:
        if self.total_pairs == 0:
            return 0.0
        return float(self.total_hits) / float(self.total_pairs)

    def should_stop(self, opt_step: int) -> tuple[bool, float]:
        acc = self.current_acc
        if opt_step < self.min_steps or self.total_pairs < self.min_pairs:
            return False, acc
        return acc >= self.max_pref_acc, acc


# ---------------------------------------------------------------------------
# Precomputing Scalar Reference Log-Probs (Zero Ref Model in VRAM!)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def precompute_reference_logps(
    model: Any,
    pairs: list[TokenizedPrefPair],
    device: str,
    max_seq_len: int = 1792,
    margin_mode: str = "avg_scaled",
) -> float:
    """Precompute scalar `(ref_chosen_logp, ref_rejected_logp)` in one pass; returns wall seconds."""
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    causal_lm = wsp.unwrap_causal_lm(model)
    backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
    lm_head = causal_lm.lm_head

    for pair in pairs:
        rc, _, _ = compute_sequence_logp(
            backbone, lm_head, pair.prompt_ids, pair.chosen_ids, device, max_seq_len, margin_mode
        )
        rr, _, _ = compute_sequence_logp(
            backbone, lm_head, pair.prompt_ids, pair.rejected_ids, device, max_seq_len, margin_mode
        )
        pair.ref_chosen_logp = float(rc.item())
        pair.ref_rejected_logp = float(rr.item())
        del rc, rr

    if was_training:
        model.train()
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# CLI & Main Local CF-DPO Pipeline
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Ultra-Fast Local 8 GB VRAM Counterfactual Pivot-Shop DPO Trainer"
    )
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--pairs-jsonl", type=str, nargs="+", required=True, help="JSONL preference pair file(s)")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--init-adapter", type=str, default=None, help="Anchor PEFT LoRA dir or merged checkpoint")
    ap.add_argument(
        "--init-adapter-mode",
        choices=["auto", "merge", "resume"],
        default="merge",
        help="Default 'merge' bakes anchor into base weights so CF-DPO trains clean L13..L21 delta",
    )
    ap.add_argument("--init-wsp-delta", type=str, default=None)
    ap.add_argument("--module-preset", choices=sorted(wsp.MODULE_PRESETS.keys()), default="core_strategy")
    ap.add_argument("--layer-range", type=str, default="13..21", help="Default L13..L21 protects L22..L23 formatting")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-null", action="store_true")
    ap.add_argument("--nullspace-cache", type=str, default=None)
    ap.add_argument("--nullspace-tau", type=float, default=0.90)
    ap.add_argument("--beta", type=float, default=0.20)
    ap.add_argument("--sft-weight", type=float, default=0.35)
    ap.add_argument("--margin-mode", choices=["avg_scaled", "sum"], default="avg_scaled")
    ap.add_argument("--margin-scale", type=float, default=40.0)
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-seq-len", type=int, default=1792)
    ap.add_argument("--max-pref-acc", type=float, default=0.72, help="Strict early-stop ceiling on pref_acc")
    ap.add_argument("--early-stop-min-steps", type=int, default=2)
    ap.add_argument(
        "--early-stop-min-pairs",
        type=int,
        default=0,
        help="0 auto-sets min(16, max(4, n_pairs // 2))",
    )
    ap.add_argument("--early-stop-window", type=int, default=32)
    ap.add_argument("--min-weight", type=float, default=0.2)
    ap.add_argument("--max-weight", type=float, default=6.0)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--vram-fraction", type=float, default=0.88)
    ap.add_argument("--always-export-delta", action="store_true")
    ap.add_argument("--max-wall-sec", type=float, default=0.0)
    ap.add_argument("--use-liger", action="store_true")
    ap.add_argument("--fast-fla-ops", action="store_true")
    ap.add_argument("--grad-ckpt-mode", choices=["all", "half", "every3", "attn_only", "none"], default="all")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    signal.signal(signal.SIGINT, _handle_stop_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop_signal)

    t_all = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), 0)
        torch.set_float32_matmul_precision("high")
        if args.use_liger or args.fast_fla_ops:
            import fast_qwen35_kernels as fqk

            fk_rep = fqk.apply_qwen35_fast_kernels(
                use_liger=bool(args.use_liger),
                patch_fla_conv1d=bool(args.fast_fla_ops),
                patch_fla_rmsnorm_gated=bool(args.fast_fla_ops),
                use_fla_gate_in_kernel=False,
            )
            print(f"[train_cfdpo_local] Fast Triton kernels: {fk_rep}", flush=True)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_model_path = args.model_id
    init_adapter_is_peft = False
    if args.init_adapter:
        init_p = Path(args.init_adapter)
        if (init_p / "adapter_config.json").exists():
            init_adapter_is_peft = True
        elif init_p.is_dir() and (init_p / "config.json").exists():
            base_model_path = str(init_p)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pairs = load_preference_pairs(
        jsonl_paths=args.pairs_jsonl,
        tokenizer=tokenizer,
        max_seq_len=int(args.max_seq_len),
        enable_thinking=bool(args.enable_thinking),
        min_weight=float(args.min_weight),
        max_weight=float(args.max_weight),
    )
    if not pairs:
        raise RuntimeError("No valid preference pairs loaded from --pairs-jsonl")

    mean_weight = sum(p.weight for p in pairs) / len(pairs)
    print(
        f"[train_cfdpo_local] Loaded {len(pairs)} counterfactual pairs | mean_weight={mean_weight:.3f}",
        flush=True,
    )

    base = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)

    fla_status = tll.verify_fla_triton_status()
    print(f"[train_cfdpo_local] FLA Triton status: {fla_status}", flush=True)

    restored_dt_bias_state: dict[str, torch.Tensor] | None = None
    incremental_only = False
    init_adapter_merged = False

    if args.init_wsp_delta:
        dt_wsp = tll.load_optional_dt_bias_state_dict(base, args.init_wsp_delta)
        if dt_wsp:
            restored_dt_bias_state = dict(dt_wsp)
        wsp.apply_deltas_compact_streaming(base, args.init_wsp_delta)
        incremental_only = True

    target_modules, target_layers = tll.resolve_target_modules_and_layers(
        args.module_preset, args.layer_range, num_layers=len(getattr(base.model, "language_model", base.model).layers)
    )
    print(
        f"[train_cfdpo_local] Target layers={target_layers[0]}..{target_layers[-1]} ({len(target_layers)}L) "
        f"| modules={target_modules}",
        flush=True,
    )

    resolved_init_mode = "merge" if (init_adapter_is_peft and args.init_adapter_mode in ("merge", "auto")) else args.init_adapter_mode
    if init_adapter_is_peft and resolved_init_mode == "merge":
        init_p = Path(args.init_adapter)
        dt_init = tll.load_optional_dt_bias_state_dict(base, init_p)
        if dt_init:
            restored_dt_bias_state = {**(restored_dt_bias_state or {}), **dt_init}
        init_deltas, _ = wsp.extract_peft_lora_deltas_fp32(init_p)
        store_init = wsp.BaseWeightStore(base, param_names=list(init_deltas.keys()))
        store_init.apply_deltas(base, init_deltas, restore_first=False)
        del store_init, init_deltas
        init_adapter_merged = True
        incremental_only = True
        tll.free_cuda()

    if init_adapter_is_peft and resolved_init_mode == "resume":
        init_p = Path(args.init_adapter)
        dt_init = tll.load_optional_dt_bias_state_dict(base, init_p)
        if dt_init:
            restored_dt_bias_state = {**(restored_dt_bias_state or {}), **dt_init}
        model = PeftModel.from_pretrained(base, str(init_p), is_trainable=True)
    else:
        if args.init_adapter and not init_adapter_is_peft:
            dt_init = tll.load_optional_dt_bias_state_dict(base, Path(args.init_adapter))
            if dt_init:
                restored_dt_bias_state = {**(restored_dt_bias_state or {}), **dt_init}
        lora_cfg = LoraConfig(
            r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            layers_to_transform=target_layers,
            layers_pattern="layers",
        )
        model = get_peft_model(base, lora_cfg)

    if args.lora_null:
        if not args.nullspace_cache or not Path(args.nullspace_cache).exists():
            raise FileNotFoundError("--lora-null in train_cfdpo_local.py requires an existing --nullspace-cache")
        ns_cache = torch.load(Path(args.nullspace_cache), map_location="cpu", weights_only=True)
        ln_rep = wsp.apply_lora_null_init(
            model, ns_cache, tau=float(args.nullspace_tau), freeze_a=True, seed=args.seed, compute_device=device
        )
        del ns_cache
        tll.free_cuda()
        print(
            f"[train_cfdpo_local] LoRA-Null active: init={ln_rep['n_initialized']}, "
            f"max_rel_orth_err={ln_rep['max_rel_orth_err']:.2e}",
            flush=True,
        )

    tll.assert_no_forbidden_trainable_params(model, allow_dt_bias=False)

    # 1. Precompute exact scalar reference log-probs (ZERO ref model in VRAM!)
    ref_sec = precompute_reference_logps(
        model=model,
        pairs=pairs,
        device=device,
        max_seq_len=int(args.max_seq_len),
        margin_mode=args.margin_mode,
    )
    tll.free_cuda()
    print(f"[train_cfdpo_local] Precomputed scalar ref_logp for {len(pairs)} pairs in {ref_sec:.2f}s.", flush=True)

    # 2. Configure gradient checkpointing & train constrained beta-DPO
    if args.fast_fla_ops and device == "cuda":
        import fast_qwen35_kernels as fqk

        n_p = fqk.patch_fast_bf16_lora(model)
        print(f"[train_cfdpo_local] Patched {n_p} PEFT LoRA layers with fast BF16 forward.", flush=True)
    if args.grad_ckpt_mode == "all":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:
        import fast_qwen35_kernels as fqk

        fqk.set_selective_gradient_checkpointing(model, mode=str(args.grad_ckpt_mode))
    model.print_trainable_parameters()

    param_groups = tll.build_param_groups(
        model,
        base_lr=float(args.lr),
        gdn_lr_mult=float(args.gdn_lr_mult),
        weight_decay=float(args.weight_decay),
    )
    optimizer = torch.optim.AdamW(
        param_groups, lr=float(args.lr), betas=(0.9, 0.99), fused=(device == "cuda")
    )

    total_pairs_planned = len(pairs) * int(args.epochs)
    total_opt_steps = max(1, math.ceil(total_pairs_planned / int(args.grad_accum)))
    min_pairs_gate = (
        int(args.early_stop_min_pairs)
        if int(args.early_stop_min_pairs) > 0
        else min(16, max(4, len(pairs) // 2))
    )
    stopper = PrefAccEarlyStopper(
        max_pref_acc=float(args.max_pref_acc),
        min_steps=int(args.early_stop_min_steps),
        min_pairs=min_pairs_gate,
        window_size=int(args.early_stop_window) if int(args.early_stop_window) > 0 else None,
    )

    eff_margin_scale = 1.0 if args.margin_mode == "sum" else float(args.margin_scale)
    causal_lm = wsp.unwrap_causal_lm(model)
    backbone = getattr(causal_lm.model, "language_model", causal_lm.model)
    lm_head = causal_lm.lm_head

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    tll.apply_lr_schedule(optimizer, tll.cosine_lr_multiplier(0, total_opt_steps, warmup_steps=0))

    opt_step = 0
    micro = 0
    sum_dpo = 0.0
    sum_sft = 0.0
    sum_margin = 0.0
    n_seen = 0
    early_stopped = False
    early_stop_reason: str | None = None
    step_logs: list[dict[str, Any]] = []
    t_train = time.perf_counter()

    rng = random.Random(int(args.seed))

    def _step_opt() -> bool:
        nonlocal opt_step, micro, early_stopped, early_stop_reason
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], float(args.max_grad_norm)
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        micro = 0

        mult = tll.cosine_lr_multiplier(opt_step, total_opt_steps, warmup_steps=0, min_lr_ratio=0.1)
        tll.apply_lr_schedule(optimizer, mult)

        stop_now, cur_acc = stopper.should_stop(opt_step)
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
        rec_s = {
            "step": opt_step,
            "pairs_seen": n_seen,
            "dpo_loss": round(sum_dpo / max(1, n_seen), 5),
            "sft_loss": round(sum_sft / max(1, n_seen), 5),
            "mean_margin": round(sum_margin / max(1, n_seen), 4),
            "window_pref_acc": round(cur_acc, 4),
            "cum_pref_acc": round(stopper.cumulative_acc, 4),
            "peak_alloc_gb": round(peak_gb, 3),
        }
        step_logs.append(rec_s)
        print(
            f"  [CF-DPO step {opt_step:3d}/{total_opt_steps}] pairs={n_seen} | "
            f"dpo={rec_s['dpo_loss']:.4f} | sft={rec_s['sft_loss']:.4f} | "
            f"pref_acc={100*cur_acc:.1f}% (cum={100*stopper.cumulative_acc:.1f}%) | "
            f"peak_vram={peak_gb:.2f} GB",
            flush=True,
        )
        if stop_now:
            early_stopped = True
            early_stop_reason = (
                f"pref_acc guardrail triggered: {cur_acc:.4f} >= {args.max_pref_acc:.4f} "
                f"at step {opt_step} (pairs={n_seen})"
            )
            print(f"[train_cfdpo_local] EARLY STOP: {early_stop_reason}", flush=True)
        elif float(args.max_wall_sec) > 0.0 and (time.perf_counter() - t_train) >= float(args.max_wall_sec):
            early_stopped = True
            early_stop_reason = f"max_wall_sec={args.max_wall_sec:.0f}s reached at step {opt_step}"
            print(f"[train_cfdpo_local] EARLY STOP: {early_stop_reason}", flush=True)
            stop_now = True
        return stop_now

    for _ep in range(int(args.epochs)):
        if early_stopped or _STOP_REQUESTED:
            break
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for idx in order:
            pair = pairs[idx]
            pol_c, ce_c, n_c = compute_sequence_logp(
                backbone, lm_head, pair.prompt_ids, pair.chosen_ids, device, int(args.max_seq_len), args.margin_mode
            )
            pol_r, _, n_r = compute_sequence_logp(
                backbone, lm_head, pair.prompt_ids, pair.rejected_ids, device, int(args.max_seq_len), args.margin_mode
            )
            if n_c > 0 and n_r > 0:
                norm_w = float(pair.weight) / max(1e-8, mean_weight)
                total_loss, dpo_l, margin = compute_cfdpo_pair_loss(
                    pol_chosen=pol_c,
                    pol_rejected=pol_r,
                    ref_chosen=pair.ref_chosen_logp,
                    ref_rejected=pair.ref_rejected_logp,
                    chosen_nll=ce_c,
                    beta=float(args.beta),
                    sft_weight=float(args.sft_weight),
                    pair_weight=norm_w,
                    margin_scale=eff_margin_scale,
                )
                (total_loss / float(args.grad_accum)).backward()

                m_val = float(margin.item())
                sum_dpo += float(dpo_l.item())
                sum_sft += float(ce_c.item())
                sum_margin += m_val
                n_seen += 1
                stopper.record(m_val)
                del total_loss, dpo_l, margin

            del pol_c, ce_c, pol_r
            micro += 1

            if micro >= int(args.grad_accum):
                if _step_opt() or _STOP_REQUESTED:
                    break

    if micro > 0 and not early_stopped:
        scale_fix = float(args.grad_accum) / float(micro)
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                p.grad.mul_(scale_fix)
        _step_opt()

    train_sec = time.perf_counter() - t_train
    peak_alloc_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
    peak_res_gb = (torch.cuda.max_memory_reserved() / 1e9) if device == "cuda" else 0.0

    ckpt_name = (
        f"lora_sigterm_step{opt_step}"
        if _STOP_REQUESTED
        else (f"lora_early_stop_step{opt_step}" if early_stopped else "final_lora")
    )
    final_dir = out_dir / ckpt_name

    summary = {
        "status": (
            "interrupted_sigterm"
            if _STOP_REQUESTED
            else ("early_stopped_pref_acc" if early_stopped else "completed")
        ),
        "incremental_only": incremental_only,
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "init_adapter_mode": resolved_init_mode,
        "init_wsp_delta": str(args.init_wsp_delta) if args.init_wsp_delta else None,
        "restored_dt_bias_count": len(restored_dt_bias_state) if restored_dt_bias_state else 0,
        "early_stopped": early_stopped,
        "early_stop_reason": early_stop_reason,
        "config": vars(args),
        "target_layers": target_layers,
        "target_modules": target_modules,
        "n_pairs": len(pairs),
        "pairs_seen": n_seen,
        "opt_steps": opt_step,
        "dpo_loss": round(sum_dpo / max(1, n_seen), 5),
        "sft_loss": round(sum_sft / max(1, n_seen), 5),
        "mean_margin": round(sum_margin / max(1, n_seen), 4),
        "window_pref_acc": round(stopper.current_acc, 4),
        "cum_pref_acc": round(stopper.cumulative_acc, 4),
        "ref_cache_sec": round(ref_sec, 2),
        "train_sec": round(train_sec, 2),
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "peak_alloc_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_res_gb, 3),
        "final_checkpoint": str(final_dir),
        "final_composed_delta": None,
        "step_logs": step_logs,
    }
    tll.save_checkpoint_bundle(
        model,
        tokenizer,
        final_dir,
        meta=summary,
        restored_dt_bias_state=restored_dt_bias_state,
        mirror_dt_bias_dir=out_dir,
    )
    if incremental_only or bool(args.always_export_delta):
        composed_path = tll.export_standalone_composed_delta(
            final_dir,
            out_dir / "final_composed_delta.pt",
            init_adapter_merged=args.init_adapter if init_adapter_merged else None,
            init_wsp_delta=args.init_wsp_delta,
            metadata={
                "source": "train_cfdpo_local",
                "incremental_only": True,
                "init_adapter": str(args.init_adapter) if args.init_adapter else None,
                "init_adapter_mode": resolved_init_mode,
                "init_wsp_delta": str(args.init_wsp_delta) if args.init_wsp_delta else None,
                "final_adapter_dir": str(final_dir),
            },
            dtype=torch.bfloat16,
        )
        summary["final_composed_delta"] = str(composed_path)
        (final_dir / "train_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[train_cfdpo_local] Exported standalone composed delta -> {composed_path}",
            flush=True,
        )
    (out_dir / "cfdpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tll.free_cuda()
    print(
        f"[train_cfdpo_local] DONE ({summary['status']}) -> {final_dir} | "
        f"pref_acc={100*stopper.current_acc:.1f}% | peak_vram={peak_alloc_gb:.2f} GB ({train_sec:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
