"""Reusable In-Memory GPU/CPU Evaluator for `Qwen/Qwen3.5-2B` & LoRA / WSP Deltas.

Supports:
  - Disjoint official seed suites:
      * `dev20`     (`BHS70000..BHS70019`, Red Deck White Stake `stake=1`)
      * `val50`     (`BHS80000..BHS80049`, Red Deck White Stake `stake=1`)
      * `black10`   (`BHS85000..BHS85009`, Red Deck Black Stake `stake=4`)
      * `gold10`    (`BHS86000..BHS86009`, Red Deck Gold Stake `stake=8`)
      * `holdout50` (`BHS90000..BHS90049`, Red Deck White Stake `stake=1`, quarantined)
      * `custom`    (arbitrary `--seeds` / `--seeds-file` for cold judge seeds!)
  - In-memory evaluation of ANY already-loaded `Qwen3.5-2B` model, PEFT LoRA
    checkpoint, or Weight-Space Programming (WSP) parameter delta dictionary.
  - Batched unconstrained inference (`--batch-size 4`, `--max-new-tokens 64` or `160`).
  - General language preservation gate: 16-sentence `neutral_ppl` + exact
    full-vocab `KL(P_stock || P_model)` + 5-prompt English chat sanity check.
  - Complete turn-by-turn JSONL transcripts, `run_meta.json`, `summary.json`,
    `per_seed.csv`, and mandatory automatic `overseer_audit.audit_run(...)`!
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

from src.human_balatro_env import (
    EpisodeSummary,
    HumanBalatroEnv,
    build_system_prompt,
    get_jackdaw_version,
)
from src.overseer_audit import audit_run, compute_suite_metrics

# ---------------------------------------------------------------------------
# Project root & canonical disjoint seed suites (Spec Section 4.1)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REF_LOGPROBS_PATH = PROJECT_ROOT / "cache" / "stock_qwen35_2b_neutral_ref_logprobs.pt"

SEED_SUITES: dict[str, dict[str, Any]] = {
    "dev20": {
        "name": "Dev-Fast-20",
        "deck": "b_red",
        "stake": 1,
        "seeds": [f"BHS{70000 + i}" for i in range(20)],
    },
    "val50": {
        "name": "Val-50",
        "deck": "b_red",
        "stake": 1,
        "seeds": [f"BHS{80000 + i}" for i in range(50)],
    },
    "black10": {
        "name": "Black-Stake-10",
        "deck": "b_red",
        "stake": 4,
        "seeds": [f"BHS{85000 + i}" for i in range(10)],
    },
    "gold10": {
        "name": "Gold-Stake-10",
        "deck": "b_red",
        "stake": 8,
        "seeds": [f"BHS{86000 + i}" for i in range(10)],
    },
    "holdout50": {
        "name": "Holdout-50",
        "deck": "b_red",
        "stake": 1,
        "seeds": [f"BHS{90000 + i}" for i in range(50)],
    },
}

# Aliases for convenience
SUITE_ALIASES: dict[str, str] = {
    "dev_fast_20": "dev20",
    "val_50": "val50",
    "black_stake_10": "black10",
    "gold_stake_10": "gold10",
    "holdout_50": "holdout50",
}

# Fixed 16 general-domain sentences for neutral perplexity & exact KL vs Stock
NEUTRAL_SENTENCES: list[str] = [
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.",
    "The Treaty of Westphalia in 1648 established foundational principles of territorial sovereignty in European diplomacy.",
    "In Python, a generator function yields values lazily one at a time instead of allocating an entire list in memory.",
    "A prime number is an integer greater than one that has no positive divisors other than one and itself.",
    "The Pacific Ocean covers nearly one-third of Earth's surface and contains the Mariana Trench, its deepest point.",
    "When baking sourdough bread, wild yeast and lactic acid bacteria ferment the dough slowly to develop complex flavor.",
    "Double-entry bookkeeping records every financial transaction as equal debits and credits across balancing ledger accounts.",
    "Neurons transmit electrical impulses along axons and release chemical neurotransmitters across synaptic clefts.",
    "The Hubble Space Telescope orbits above Earth's atmosphere, avoiding distortion to capture sharp deep-field images.",
    "In classical mechanics, an object's momentum equals its mass multiplied by its velocity and is conserved in closed systems.",
    "Public libraries provide free access to books, digital archives, and quiet study spaces for local communities.",
    "Binary search locates a target value in a sorted array in logarithmic time by halving the search interval each step.",
    "Coral reefs support roughly a quarter of all marine species despite occupying less than one percent of the ocean floor.",
    "During the Industrial Revolution, steam engines transformed textile manufacturing, mining, and long-distance rail transport.",
    "To prevent rust on cast-iron cookware, dry the pan thoroughly after washing and apply a thin coat of cooking oil.",
    "The central bank adjusts benchmark interest rates to balance inflation control against employment and economic growth.",
]

# Fixed 5-prompt general English sanity check (NO Balatro system prompt!)
CHAT_SANITY_PROMPTS: list[dict[str, str]] = [
    {"id": "arithmetic", "prompt": "What is 17 * 24? Show your brief work."},
    {"id": "coding", "prompt": "Write a 3-line Python function to reverse a list without modifying it."},
    {"id": "science", "prompt": "In two sentences, explain why the sky appears blue."},
    {"id": "history", "prompt": "Who wrote the Odyssey and roughly when was it composed?"},
    {"id": "instruction", "prompt": "List exactly three prime numbers greater than 50, separated by commas."},
]

CHAT_LEAK_MARKERS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    '"name": "play_hand"',
    '"name": "select_blind"',
    '"name": "next_round"',
    '"name": "buy_card"',
    '"name": "discard"',
)


def resolve_seed_suite(
    suite: str | None = None,
    *,
    custom_seeds: list[str] | None = None,
    seeds_file: str | Path | None = None,
    deck: str | None = None,
    stake: int | None = None,
) -> dict[str, Any]:
    """Resolve a named suite or custom seed list into `{name, deck, stake, seeds}`."""
    if custom_seeds or seeds_file:
        seeds: list[str] = []
        if custom_seeds:
            seeds.extend(s.strip() for s in custom_seeds if s.strip())
        if seeds_file:
            sf = Path(seeds_file)
            for line in sf.read_text(encoding="utf-8").splitlines():
                line_s = line.strip()
                if line_s and not line_s.startswith("#"):
                    seeds.append(line_s)
        if not seeds:
            raise ValueError("Custom seed list is empty")
        return {
            "name": "Custom",
            "deck": deck or "b_red",
            "stake": int(stake if stake is not None else 1),
            "seeds": seeds,
        }

    key = (suite or "dev20").strip().lower()
    key = SUITE_ALIASES.get(key, key)
    if key not in SEED_SUITES:
        raise ValueError(f"Unknown suite {suite!r}. Choose from {sorted(SEED_SUITES.keys())} or pass --seeds.")
    spec = dict(SEED_SUITES[key])
    if deck is not None:
        spec["deck"] = deck
    if stake is not None:
        spec["stake"] = int(stake)
    return spec


# ---------------------------------------------------------------------------
# Policy runner protocol + In-Memory HF Qwen3.5-2B runner
# ---------------------------------------------------------------------------
@dataclass
class BatchGenOutput:
    texts: list[str]
    prompt_tokens: list[int]
    completion_tokens: list[int]
    elapsed_sec: float


class PolicyRunner(Protocol):
    """Minimal interface implemented by both `InMemoryQwenRunner` and CPU mock runners."""

    def generate_batch(
        self,
        observations: list[str],
        system_prompts: list[str],
    ) -> BatchGenOutput:
        ...


def normalize_output_root(output_root: str | Path) -> Path:
    """Prevent accidental `results/results/` nesting when `--output-root results` is passed."""
    root = Path(output_root)
    if root.name.lower() == "results":
        return root.parent
    return root


def compute_combined_checkpoint_sha256(
    lora_sha: str | None,
    wsp_sha: str | None,
    wsp_scale: float = 1.0,
) -> str | None:
    """Deterministically combine LoRA hash, WSP delta hash, and `wsp_scale` into one SHA-256."""
    if lora_sha and wsp_sha:
        return hashlib.sha256(f"{lora_sha}:{wsp_sha}:{float(wsp_scale)}".encode("utf-8")).hexdigest()
    if wsp_sha:
        if float(wsp_scale) != 1.0:
            return hashlib.sha256(f":{wsp_sha}:{float(wsp_scale)}".encode("utf-8")).hexdigest()
        return wsp_sha
    return lora_sha


def _apply_dt_bias_file_in_memory(model: Any, dt_bias_path: str | Path) -> int:
    """Load `dt_bias_state.pt` and copy into matching model parameters using canonicalized keys."""
    import torch
    from src.wsp_toolkit import canonicalize_param_name

    p_dt = Path(dt_bias_path)
    if not p_dt.exists():
        return 0
    raw = torch.load(p_dt, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        return 0
    dt_map = {
        canonicalize_param_name(str(k)): v
        for k, v in raw.items()
        if isinstance(v, torch.Tensor)
    }
    if not dt_map:
        return 0
    applied = 0
    with torch.no_grad():
        for pname, param in model.named_parameters():
            canon = canonicalize_param_name(pname)
            if canon in dt_map:
                param.copy_(dt_map[canon].to(device=param.device, dtype=param.dtype))
                applied += 1
    return applied


def load_qwen_model(
    model_id: str = "Qwen/Qwen3.5-2B",
    *,
    lora_path: str | Path | None = None,
    wsp_delta_path: str | Path | None = None,
    wsp_scale: float = 1.0,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    use_kernels: bool = False,
) -> tuple[Any, Any, str | None]:
    """Load `Qwen/Qwen3.5-2B` (plus optional PEFT LoRA or WSP delta) in memory.

    Returns `(model, tokenizer, checkpoint_sha256)`.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_name.lower(), torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": None,
        "trust_remote_code": True,
    }
    if not use_kernels:
        load_kwargs["use_kernels"] = False

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).to(device)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).to(device)

    lora_sha: str | None = None
    wsp_sha: str | None = None
    dt_bias_loaded = False

    if lora_path is not None:
        lp = Path(lora_path)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lp))
        model = model.merge_and_unload()
        dt_bias_pt = lp / "dt_bias_state.pt"
        if dt_bias_pt.exists():
            if _apply_dt_bias_file_in_memory(model, dt_bias_pt) > 0:
                dt_bias_loaded = True
        adapter_bin = lp / "adapter_model.safetensors"
        if not adapter_bin.exists():
            adapter_bin = lp / "adapter_model.bin"
        if adapter_bin.exists():
            lora_sha = hashlib.sha256(adapter_bin.read_bytes()).hexdigest()

    if wsp_delta_path is not None:
        wp = Path(wsp_delta_path)
        delta_obj = torch.load(wp, map_location="cpu", weights_only=True)
        if isinstance(delta_obj, dict):
            deltas = delta_obj.get(
                "deltas_bf16",
                delta_obj.get("deltas_fp32", delta_obj.get("deltas", delta_obj)),
            )
        else:
            deltas = delta_obj
        apply_wsp_deltas_in_memory(model, deltas, scale=wsp_scale)
        if not dt_bias_loaded:
            sibling_dt = wp.parent / "dt_bias_state.pt"
            if sibling_dt.exists():
                if _apply_dt_bias_file_in_memory(model, sibling_dt) > 0:
                    dt_bias_loaded = True
        wsp_sha = hashlib.sha256(wp.read_bytes()).hexdigest()

    ckpt_sha = compute_combined_checkpoint_sha256(lora_sha, wsp_sha, wsp_scale=wsp_scale)
    model.eval()
    return model, tokenizer, ckpt_sha


def apply_wsp_deltas_in_memory(model: Any, deltas: dict[str, Any], *, scale: float = 1.0) -> int:
    """Apply a dict of `{param_name: delta_tensor}` in-place onto an in-memory model.

    Uses FP32 addition before casting back to parameter dtype to avoid BF16 drift.
    """
    import torch

    applied = 0
    param_map = dict(model.named_parameters())
    with torch.no_grad():
        for name, delta in deltas.items():
            if name not in param_map:
                continue
            p = param_map[name]
            d_t = delta.to(device=p.device, dtype=torch.float32)
            p.copy_((p.float() + float(scale) * d_t).to(dtype=p.dtype))
            applied += 1
    return applied


class InMemoryQwenRunner:
    """Unconstrained batched generator wrapping ANY already-loaded in-memory CausalLM."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str = "cuda",
        enable_thinking: bool = False,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_prompt_length: int = 2560,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.enable_thinking = bool(enable_thinking)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_prompt_length = int(max_prompt_length)

        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def format_prompt(self, state_text: str, system_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": state_text},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_batch(
        self,
        observations: list[str],
        system_prompts: list[str],
    ) -> BatchGenOutput:
        import torch

        prompts = [self.format_prompt(obs, sp) for obs, sp in zip(observations, system_prompts)]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_prompt_length,
        ).to(self.device)

        attn_mask = enc["attention_mask"]
        prompt_lens = [int(row.sum().item()) for row in attn_mask]
        in_len = int(enc["input_ids"].shape[1])

        do_sample = self.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self.model.generate(**enc, **gen_kwargs)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        gen_only = out_ids[:, in_len:]
        texts: list[str] = []
        comp_lens: list[int] = []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        for row in gen_only:
            ids = row.tolist()
            n_tok = 0
            for tid in ids:
                n_tok += 1
                if tid == eos_id or tid == pad_id:
                    break
            comp_lens.append(n_tok)
            texts.append(self.tokenizer.decode(ids[:n_tok], skip_special_tokens=True))

        return BatchGenOutput(
            texts=texts,
            prompt_tokens=prompt_lens,
            completion_tokens=comp_lens,
            elapsed_sec=elapsed,
        )


# ---------------------------------------------------------------------------
# General Language Preservation: neutral_ppl + exact KL + 5-prompt Chat Gate
# ---------------------------------------------------------------------------
def evaluate_neutral_ppl(
    model: Any,
    tokenizer: Any,
    *,
    sentences: list[str] | None = None,
    device: str = "cuda",
    ref_logprobs: list[Any] | None = None,
    ref_logits_path: str | Path | None = DEFAULT_REF_LOGPROBS_PATH,
    save_ref_logits_path: str | Path | None = None,
    stock_baseline_ppl: float | None = None,
) -> dict[str, Any]:
    """Compute token-weighted perplexity and exact full-vocab `KL(P_stock || P_model)`."""
    import torch
    import torch.nn.functional as F

    sents = sentences or NEUTRAL_SENTENCES
    model.eval()

    loaded_ref: list[Any] | None = ref_logprobs
    if loaded_ref is None and ref_logits_path is not None:
        rp = Path(ref_logits_path)
        if rp.exists():
            loaded_ref = torch.load(rp, map_location="cpu", weights_only=True)

    saved_ref: list[Any] | None = [] if save_ref_logits_path is not None else None

    total_nll = 0.0
    total_tokens = 0
    total_kl = 0.0
    kl_tokens = 0
    per_sentence_ppl: list[float] = []

    t0 = time.perf_counter()
    with torch.inference_mode():
        for idx, sent in enumerate(sents):
            enc = tokenizer(sent, return_tensors="pt", add_special_tokens=True).to(device)
            input_ids = enc["input_ids"]
            if input_ids.shape[1] < 2:
                continue
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = input_ids[:, 1:]
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

            nll_per_tok = -log_probs.gather(-1, targets.squeeze(0).unsqueeze(-1)).squeeze(-1)
            sent_nll = float(nll_per_tok.sum().item())
            sent_toks = int(nll_per_tok.numel())
            total_nll += sent_nll
            total_tokens += sent_toks
            per_sentence_ppl.append(math.exp(sent_nll / max(1, sent_toks)))

            if saved_ref is not None:
                saved_ref.append(log_probs.to(torch.bfloat16).cpu())

            if loaded_ref is not None and idx < len(loaded_ref):
                ref_lp = loaded_ref[idx].to(device=device, dtype=torch.float32)
                if ref_lp.shape == log_probs.shape:
                    ref_p = ref_lp.exp()
                    kl_per_tok = (ref_p * (ref_lp - log_probs)).sum(dim=-1)
                    total_kl += float(kl_per_tok.sum().item())
                    kl_tokens += sent_toks
                del ref_lp

            del logits, log_probs, out

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    if saved_ref is not None and save_ref_logits_path is not None:
        sp = Path(save_ref_logits_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved_ref, sp)

    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(mean_nll)
    mean_kl = (total_kl / max(1, kl_tokens)) if kl_tokens > 0 else (0.0 if saved_ref is not None else None)
    ppl_ratio = (ppl / stock_baseline_ppl) if (stock_baseline_ppl and stock_baseline_ppl > 0) else None

    return {
        "num_sentences": len(sents),
        "total_tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": ppl,
        "ppl_ratio": ppl_ratio,
        "mean_kl_from_stock": mean_kl,
        "min_sentence_ppl": min(per_sentence_ppl) if per_sentence_ppl else 0.0,
        "max_sentence_ppl": max(per_sentence_ppl) if per_sentence_ppl else 0.0,
        "elapsed_sec": round(elapsed, 4),
    }


def evaluate_chat_sanity(
    model: Any,
    tokenizer: Any,
    *,
    device: str = "cuda",
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    """Run the 5-prompt general English sanity check (NO Balatro system prompt, greedy T=0)."""
    import torch

    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    responses: list[dict[str, Any]] = []
    leaks = 0
    empty_count = 0

    for item in CHAT_SANITY_PROMPTS:
        messages = [{"role": "user", "content": item["prompt"]}]
        try:
            prompt_str = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        enc = tokenizer([prompt_str], return_tensors="pt").to(device)
        in_len = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        gen_ids = out_ids[0, in_len:].tolist()
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        matched_leaks = [m for m in CHAT_LEAK_MARKERS if m in reply]
        has_leak = len(matched_leaks) > 0
        is_empty = len(reply) < 3
        if has_leak:
            leaks += 1
        if is_empty:
            empty_count += 1
        responses.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "reply": reply,
                "tool_call_leak": has_leak,
                "matched_leaks": matched_leaks,
                "non_empty": not is_empty,
            }
        )

    return {
        "num_prompts": len(CHAT_SANITY_PROMPTS),
        "tool_call_leaks": leaks,
        "empty_replies": empty_count,
        "passed": leaks == 0 and empty_count == 0,
        "responses": responses,
    }


def evaluate_language_gate(
    neutral_res: dict[str, Any] | None,
    chat_res: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute Spec Section 4.3 Champion Promotion Gate verdict (`PASS` / `WARN` / `REJECT`)."""
    if neutral_res is None and chat_res is None:
        return {"verdict": "SKIPPED", "reasons": ["Language gate not executed"]}

    reasons: list[str] = []
    verdict = "PASS"

    if chat_res is not None:
        if chat_res.get("tool_call_leaks", 0) > 0:
            verdict = "REJECT"
            reasons.append(f"Detected {chat_res['tool_call_leaks']} <tool_call>/Balatro leaks in general chat")
        if chat_res.get("empty_replies", 0) > 0:
            verdict = "REJECT"
            reasons.append(f"Detected {chat_res['empty_replies']} empty replies in general chat")

    if neutral_res is not None:
        ppl_ratio = neutral_res.get("ppl_ratio")
        kl = neutral_res.get("mean_kl_from_stock")
        if ppl_ratio is not None:
            if ppl_ratio > 1.50:
                verdict = "REJECT"
                reasons.append(f"ppl_ratio={ppl_ratio:.3f} > 1.50")
            elif ppl_ratio > 1.15 and verdict != "REJECT":
                verdict = "WARN"
                reasons.append(f"ppl_ratio={ppl_ratio:.3f} > 1.15")
        if kl is not None:
            if kl > 0.50:
                verdict = "REJECT"
                reasons.append(f"kl_vs_stock={kl:.4f} > 0.50")
            elif kl > 0.15 and verdict != "REJECT":
                verdict = "WARN"
                reasons.append(f"kl_vs_stock={kl:.4f} > 0.15")

    return {"verdict": verdict, "reasons": reasons}


# ---------------------------------------------------------------------------
# Batched Suite Evaluation Engine
# ---------------------------------------------------------------------------
def evaluate_policy_on_suite(
    runner: PolicyRunner,
    *,
    seeds: list[str],
    deck: str = "b_red",
    stake: int = 1,
    run_id: str | None = None,
    output_root: str | Path = PROJECT_ROOT,
    model_id: str = "Qwen/Qwen3.5-2B",
    checkpoint_path: str | None = None,
    checkpoint_sha256: str | None = None,
    lora_path: str | None = None,
    wsp_delta_path: str | None = None,
    wsp_scale: float | None = None,
    batch_size: int = 4,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 1.0,
    enable_thinking: bool = False,
    endless: bool = True,
    max_turns: int = 2500,
    max_actions_per_shop: int = 250,
    max_consecutive_reorders: int = 20,
    max_consecutive_errors: int = 3,
    max_total_errors: int = 20,
    enable_macros: bool = True,
    auto_advance_cashout: bool = True,
    strict_sole_cashout: bool = False,
    neutral_ppl_result: dict[str, Any] | None = None,
    chat_sanity_result: dict[str, Any] | None = None,
    run_audit: bool = True,
) -> dict[str, Any]:
    """Evaluate `runner` across `seeds`, log full JSONL transcripts, and run Overseer Audit."""
    root = normalize_output_root(output_root)
    if run_id is None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = f"{ts}_{deck}_s{stake}_{len(seeds)}seeds"

    log_dir = root / "logs" / run_id
    transcript_dir = log_dir / "transcripts"
    res_dir = root / "results" / run_id
    audit_dir = root / "audits" / run_id
    transcript_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    decoding_meta = {
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "enable_thinking": enable_thinking,
        "unconstrained": True,
    }
    sys_prompt = build_system_prompt(
        back=deck,
        stake=stake,
        enable_macros=enable_macros,
        auto_advance_cashout=auto_advance_cashout and not strict_sole_cashout,
    )
    run_meta = {
        "run_id": run_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_id": model_id,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "lora_path": str(lora_path) if lora_path else None,
        "wsp_delta_path": str(wsp_delta_path) if wsp_delta_path else None,
        "wsp_scale": float(wsp_scale) if wsp_scale is not None else None,
        "deck": deck,
        "stake": stake,
        "endless": endless,
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "batch_size": batch_size,
        "decoding": decoding_meta,
        "legality_mode": "vanilla",
        "invalid_action_mode": "retry_then_forfeit",
        "enable_macros": enable_macros,
        "auto_advance_cashout": auto_advance_cashout,
        "strict_sole_cashout": strict_sole_cashout,
        "max_turns": max_turns,
        "max_actions_per_shop": max_actions_per_shop,
        "max_consecutive_reorders": max_consecutive_reorders,
        "max_consecutive_errors": max_consecutive_errors,
        "max_total_errors": max_total_errors,
        "system_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
        "jackdaw_version": get_jackdaw_version(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    (log_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    t_suite_start = time.perf_counter()
    total_gen_tokens = 0
    total_gen_sec = 0.0

    # Initialize active environments queue for batched stepping
    pending_seeds = list(seeds)
    active_envs: list[HumanBalatroEnv] = []
    finished_episodes: list[dict[str, Any]] = []
    format_valid_by_seed: dict[str, int] = {}
    trunc_think_by_seed: dict[str, int] = {}

    def _spawn_env(seed: str) -> HumanBalatroEnv:
        env = HumanBalatroEnv(
            back=deck,
            stake=stake,
            endless=endless,
            max_turns=max_turns,
            max_actions_per_shop=max_actions_per_shop,
            max_consecutive_reorders=max_consecutive_reorders,
            invalid_action_mode="retry_then_forfeit",
            max_consecutive_errors=max_consecutive_errors,
            max_total_errors=max_total_errors,
            auto_advance_cashout=auto_advance_cashout,
            strict_sole_cashout=strict_sole_cashout,
            enable_macros=enable_macros,
            enable_thinking=enable_thinking,
        )
        env.reset(
            seed,
            run_id=run_id,
            model_id=model_id,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=checkpoint_sha256,
            decoding=decoding_meta,
        )
        format_valid_by_seed[seed] = 0
        trunc_think_by_seed[seed] = 0
        return env

    while pending_seeds and len(active_envs) < max(1, batch_size):
        active_envs.append(_spawn_env(pending_seeds.pop(0)))

    while active_envs:
        # Handle any env that finished immediately upon reset (edge guard)
        still_running: list[HumanBalatroEnv] = []
        for env in active_envs:
            if env.done:
                tpath = transcript_dir / f"seed_{env._seed}_stake{stake}.jsonl"
                ep_sum = env.finalize_episode(tpath)
                ep_d = _episode_summary_to_dict(ep_sum, format_valid_by_seed, trunc_think_by_seed)
                ep_d["transcript_path"] = str(tpath.resolve())
                finished_episodes.append(ep_d)
            else:
                still_running.append(env)
        active_envs = still_running

        while pending_seeds and len(active_envs) < max(1, batch_size):
            active_envs.append(_spawn_env(pending_seeds.pop(0)))

        if not active_envs:
            break

        obs_batch = [env.observation for env in active_envs]
        sp_batch = [env.system_prompt for env in active_envs]
        gen_out = runner.generate_batch(obs_batch, sp_batch)
        total_gen_sec += gen_out.elapsed_sec
        total_gen_tokens += sum(gen_out.completion_tokens)

        next_active: list[HumanBalatroEnv] = []
        for env, raw_out, p_tok, c_tok in zip(
            active_envs,
            gen_out.texts,
            gen_out.prompt_tokens,
            gen_out.completion_tokens,
        ):
            outcome = env.step(raw_out, prompt_tokens=p_tok, completion_tokens=c_tok)
            if outcome.parse_result.format_ok:
                format_valid_by_seed[env._seed] += 1
            if outcome.parse_result.truncated_in_think:
                trunc_think_by_seed[env._seed] += 1

            if outcome.done:
                tpath = transcript_dir / f"seed_{env._seed}_stake{stake}.jsonl"
                ep_sum = env.finalize_episode(tpath)
                ep_d = _episode_summary_to_dict(ep_sum, format_valid_by_seed, trunc_think_by_seed)
                ep_d["transcript_path"] = str(tpath.resolve())
                finished_episodes.append(ep_d)
            else:
                next_active.append(env)

        active_envs = next_active
        while pending_seeds and len(active_envs) < max(1, batch_size):
            active_envs.append(_spawn_env(pending_seeds.pop(0)))

    # Order finished episodes consistently by input seed order
    order_idx = {s: i for i, s in enumerate(seeds)}
    finished_episodes.sort(key=lambda e: order_idx.get(e["seed"], 10**9))

    wall_suite_sec = time.perf_counter() - t_suite_start

    # Run mandatory Tier-1 + Tier-2 Overseer Audit
    audit_bundle: dict[str, Any] | None = None
    audit_per_seed: list[dict[str, Any]] | None = None
    if run_audit:
        audit_bundle = audit_run(log_dir, audit_dir, run_id=run_id)
        audit_per_seed = audit_bundle["report"]["per_seed_audits"]

    suite_metrics = compute_suite_metrics(finished_episodes, audit_per_seed)
    suite_metrics["wall_sec"] = round(wall_suite_sec, 4)
    suite_metrics["tokens_per_sec"] = round(total_gen_tokens / max(1e-6, total_gen_sec), 2)
    suite_metrics["mean_tokens_per_turn"] = (
        round(total_gen_tokens / max(1, suite_metrics.get("total_model_turns", 0)), 2)
    )

    lang_gate = evaluate_language_gate(neutral_ppl_result, chat_sanity_result)

    summary = {
        "run_id": run_id,
        "run_meta": run_meta,
        "metrics": suite_metrics,
        "neutral_ppl": neutral_ppl_result,
        "chat_sanity": chat_sanity_result,
        "language_gate": lang_gate,
        "overseer_all_passed": audit_bundle["all_passed"] if audit_bundle is not None else None,
        "overseer_report_path": audit_bundle["report_path"] if audit_bundle is not None else None,
        "overseer_dossier_path": audit_bundle["dossier_path"] if audit_bundle is not None else None,
    }

    summary_path = res_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Write flat per_seed.csv
    audit_by_seed = {
        (str(a["seed"]), int(a["stake"])): a for a in (audit_per_seed or [])
    }
    csv_path = res_dir / "per_seed.csv"
    fieldnames = [
        "seed",
        "deck",
        "stake",
        "best_hand_str",
        "best_hand_graded",
        "naneinf_achieved",
        "won_ante8",
        "final_ante",
        "blinds_beaten",
        "total_model_turns",
        "legal_turns",
        "invalid_turns",
        "clean_episode",
        "termination_reason",
        "overseer_passed",
        "replay_verified",
        "overseer_flags",
        "wall_sec",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ep in finished_episodes:
            ar = audit_by_seed.get((str(ep["seed"]), int(ep["stake"])), {})
            writer.writerow(
                {
                    "seed": ep["seed"],
                    "deck": ep["deck"],
                    "stake": ep["stake"],
                    "best_hand_str": ep["best_hand_str"],
                    "best_hand_graded": ep["best_hand_graded"],
                    "naneinf_achieved": ep["naneinf_achieved"],
                    "won_ante8": ep["won_ante8"],
                    "final_ante": ep["final_ante"],
                    "blinds_beaten": ep["blinds_beaten"],
                    "total_model_turns": ep["total_model_turns"],
                    "legal_turns": ep["legal_turns"],
                    "invalid_turns": ep["invalid_turns"],
                    "clean_episode": ep["clean_episode"],
                    "termination_reason": ep["termination_reason"],
                    "overseer_passed": ar.get("passed", ""),
                    "replay_verified": ar.get("replay_verified", ""),
                    "overseer_flags": len(ar.get("flags", [])) if ar else "",
                    "wall_sec": round(ep["wall_sec"], 3),
                }
            )

    return {
        "summary": summary,
        "summary_path": str(summary_path),
        "per_seed_csv_path": str(csv_path),
        "log_dir": str(log_dir),
        "audit": audit_bundle,
    }


def _episode_summary_to_dict(
    ep: EpisodeSummary,
    format_valid_by_seed: dict[str, int],
    trunc_think_by_seed: dict[str, int],
) -> dict[str, Any]:
    return {
        "seed": ep.seed,
        "deck": ep.deck,
        "stake": ep.stake,
        "termination_reason": ep.termination_reason,
        "won_ante8": ep.won_ante8,
        "final_ante": ep.final_ante,
        "blinds_beaten": ep.blinds_beaten,
        "best_hand_graded": ep.best_hand_graded,
        "best_hand_str": ep.best_hand_str,
        "naneinf_achieved": ep.naneinf_achieved,
        "best_hand_turn_idx": ep.best_hand_turn_idx,
        "total_model_turns": ep.total_model_turns,
        "legal_turns": ep.legal_turns,
        "invalid_turns": ep.invalid_turns,
        "format_valid_turns": format_valid_by_seed.get(ep.seed, ep.legal_turns),
        "truncated_in_think_turns": trunc_think_by_seed.get(ep.seed, 0),
        "clean_episode": ep.clean_episode,
        "final_state_hash": ep.final_state_hash,
        "wall_sec": ep.wall_sec,
        "error_breakdown": ep.error_breakdown,
    }


def evaluate_model_in_memory(
    model: Any,
    tokenizer: Any,
    *,
    suite: str = "dev20",
    custom_seeds: list[str] | None = None,
    seeds_file: str | Path | None = None,
    deck: str | None = None,
    stake: int | None = None,
    run_id: str | None = None,
    output_root: str | Path = PROJECT_ROOT,
    model_id: str = "Qwen/Qwen3.5-2B",
    checkpoint_path: str | None = None,
    checkpoint_sha256: str | None = None,
    lora_path: str | None = None,
    wsp_delta_path: str | None = None,
    wsp_scale: float | None = None,
    device: str = "cuda",
    batch_size: int = 4,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 1.0,
    enable_thinking: bool = False,
    endless: bool = True,
    max_turns: int = 2500,
    enable_macros: bool = True,
    run_language_gate: bool = True,
    ref_logits_path: str | Path | None = DEFAULT_REF_LOGPROBS_PATH,
    save_ref_logits_path: str | Path | None = None,
    stock_baseline_ppl: float | None = None,
) -> dict[str, Any]:
    """High-level entry point to evaluate an already-loaded `(model, tokenizer)` in memory."""
    spec = resolve_seed_suite(
        suite,
        custom_seeds=custom_seeds,
        seeds_file=seeds_file,
        deck=deck,
        stake=stake,
    )

    neutral_res: dict[str, Any] | None = None
    chat_res: dict[str, Any] | None = None
    if run_language_gate:
        neutral_res = evaluate_neutral_ppl(
            model,
            tokenizer,
            device=device,
            ref_logits_path=ref_logits_path,
            save_ref_logits_path=save_ref_logits_path,
            stock_baseline_ppl=stock_baseline_ppl,
        )
        chat_res = evaluate_chat_sanity(model, tokenizer, device=device)

    runner = InMemoryQwenRunner(
        model,
        tokenizer,
        device=device,
        enable_thinking=enable_thinking,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    return evaluate_policy_on_suite(
        runner,
        seeds=spec["seeds"],
        deck=spec["deck"],
        stake=spec["stake"],
        run_id=run_id,
        output_root=output_root,
        model_id=model_id,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        lora_path=lora_path,
        wsp_delta_path=wsp_delta_path,
        wsp_scale=wsp_scale,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        enable_thinking=enable_thinking,
        endless=endless,
        max_turns=max_turns,
        enable_macros=enable_macros,
        neutral_ppl_result=neutral_res,
        chat_sanity_result=chat_res,
        run_audit=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Canonical 100% Human-Equivalent Endless Balatro High-Score Evaluator"
    )
    p.add_argument("--model-id", default="Qwen/Qwen3.5-2B", help="Base HF model id or local path")
    p.add_argument("--lora-path", default=None, help="Optional PEFT LoRA checkpoint directory")
    p.add_argument("--wsp-delta", default=None, help="Optional WSP parameter delta .pt file")
    p.add_argument("--wsp-scale", type=float, default=1.0, help="Scale factor for WSP delta")
    p.add_argument(
        "--suite",
        default="dev20",
        help="Seed suite: dev20, val50, black10, gold10, holdout50 (or pass --seeds / --seeds-file)",
    )
    p.add_argument("--seeds", default=None, help="Comma-separated custom seed list (e.g. SEED1,SEED2)")
    p.add_argument("--seeds-file", default=None, help="Text file with 1 custom seed per line")
    p.add_argument("--deck", default=None, help="Override deck back key (default b_red)")
    p.add_argument("--stake", type=int, default=None, help="Override stake 1..8")
    p.add_argument("--run-id", default=None, help="Output run identifier")
    p.add_argument("--output-root", default=str(PROJECT_ROOT), help="Root directory for logs/results/audits")
    p.add_argument("--device", default="cuda", help="Device: cuda or cpu")
    p.add_argument("--dtype", default="bfloat16", help="bfloat16, float16, or float32")
    p.add_argument("--use-kernels", action="store_true", help="Enable Triton/FLA GDN kernels (Linux/Colab)")
    p.add_argument("--batch-size", type=int, default=4, help="Concurrent episodes per generation batch")
    p.add_argument("--max-new-tokens", type=int, default=96, help="96 (action-only, fits 15+ card reorder_hand) or 160 (short-thought)")
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 for greedy decoding")
    p.add_argument("--top-p", type=float, default=1.0, help="Nucleus top-p (when temperature > 0)")
    p.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3.5 thinking mode")
    p.add_argument("--max-turns", type=int, default=2500, help="Max model turns per episode")
    p.add_argument("--no-macros", action="store_true", help="Disable reorder_jokers/reorder_hand macros")
    p.add_argument("--skip-language-gate", action="store_true", help="Skip neutral_ppl + 5-prompt chat sanity gate")
    p.add_argument("--ref-logits", default=str(DEFAULT_REF_LOGPROBS_PATH), help="Path to cached Stock neutral logprobs")
    p.add_argument("--save-ref-logits", default=None, help="Save neutral logprobs to this path (run once on Stock)")
    p.add_argument("--stock-baseline-ppl", type=float, default=None, help="Stock baseline perplexity for ppl_ratio")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    custom_seeds = [s.strip() for s in args.seeds.split(",") if s.strip()] if args.seeds else None

    model, tokenizer, ckpt_sha = load_qwen_model(
        args.model_id,
        lora_path=args.lora_path,
        wsp_delta_path=args.wsp_delta,
        wsp_scale=args.wsp_scale,
        device=args.device,
        dtype_name=args.dtype,
        use_kernels=args.use_kernels,
    )

    if args.lora_path and args.wsp_delta:
        ckpt_label = f"{args.lora_path} + {args.wsp_delta} (scale={args.wsp_scale})"
    else:
        ckpt_label = args.lora_path or args.wsp_delta

    out = evaluate_model_in_memory(
        model,
        tokenizer,
        suite=args.suite,
        custom_seeds=custom_seeds,
        seeds_file=args.seeds_file,
        deck=args.deck,
        stake=args.stake,
        run_id=args.run_id,
        output_root=args.output_root,
        model_id=args.model_id,
        checkpoint_path=ckpt_label,
        checkpoint_sha256=ckpt_sha,
        lora_path=args.lora_path,
        wsp_delta_path=args.wsp_delta,
        wsp_scale=float(args.wsp_scale) if args.wsp_delta else None,
        device=args.device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        enable_thinking=args.enable_thinking,
        max_turns=args.max_turns,
        enable_macros=not args.no_macros,
        run_language_gate=not args.skip_language_gate,
        ref_logits_path=args.ref_logits,
        save_ref_logits_path=args.save_ref_logits,
        stock_baseline_ppl=args.stock_baseline_ppl,
    )

    m = out["summary"]["metrics"]
    print(
        f"[eval_highscore] run_id={out['summary']['run_id']} | "
        f"seeds={m['n_seeds']} | arith_mean={m['arith_mean_str']} (log10={m['arith_mean_log10']:.3f}) | "
        f"geo_mean={m['geo_mean_str']} | max={m['order_stats']['max_str']} | "
        f"A8_WR={100.0 * m['ante8_win_rate']:.1f}% | legal={100.0 * m['legal_action_rate']:.2f}% | "
        f"overseer_pass={out['summary']['overseer_all_passed']} | "
        f"lang_gate={out['summary']['language_gate']['verdict']}"
    )
    print(f"  summary: {out['summary_path']}")
    print(f"  audit  : {out['summary']['overseer_report_path']}")
    print(f"  dossier: {out['summary']['overseer_dossier_path']}")
    return 0 if out["summary"]["overseer_all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
