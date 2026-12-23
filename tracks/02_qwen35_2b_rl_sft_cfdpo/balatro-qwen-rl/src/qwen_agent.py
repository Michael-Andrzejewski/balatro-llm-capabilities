"""Qwen3.5-2B inference wrapper with batched generation and speed telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.balatro_text import SYSTEM_PROMPT


@dataclass
class GenerationStats:
    texts: list[str]
    prompt_tokens: list[int]
    completion_tokens: list[int]
    elapsed_sec: float

    @property
    def total_completion_tokens(self) -> int:
        return sum(self.completion_tokens)

    @property
    def tokens_per_sec(self) -> float:
        return self.total_completion_tokens / max(1e-6, self.elapsed_sec)


class QwenBalatroAgent:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-2B",
        lora_path: str | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        enable_thinking: bool = False,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
    ) -> None:
        self.model_id = model_id
        self.lora_path = lora_path
        self.device = device
        if device == 'cuda' and dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
            dtype = torch.float16
        self.dtype = dtype
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=None,
            trust_remote_code=True,
            use_kernels=False,
        ).to(device)

        if lora_path:
            import json
            from pathlib import Path
            def _merge_chain(m: Any, ldir: str) -> Any:
                lp = Path(ldir)
                mp = lp / "base_meta.json"
                if mp.exists():
                    parent = json.loads(mp.read_text(encoding="utf-8-sig")).get("init_lora")
                    if parent:
                        m = _merge_chain(m, parent)
                return PeftModel.from_pretrained(m, str(lp)).merge_and_unload()
            self.model = _merge_chain(self.model, lora_path).to(device)

        self.model.eval()

    def format_prompt(self, state_text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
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

    @torch.inference_mode()
    def generate_batch(
        self,
        state_texts: list[str],
        do_sample: bool | None = None,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
    ) -> GenerationStats:
        prompts = [self.format_prompt(s) for s in state_texts]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        ).to(self.device)

        in_len = enc["input_ids"].shape[1]
        prompt_lens = enc["attention_mask"].sum(dim=1).tolist()

        use_sample = self.do_sample if do_sample is None else do_sample
        temp = self.temperature if temperature is None else temperature
        max_tok = self.max_new_tokens if max_new_tokens is None else max_new_tokens

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tok,
            "do_sample": use_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if use_sample:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = self.top_p
            gen_kwargs["top_k"] = 20

        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = self.model.generate(**enc, **gen_kwargs)
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        gen_only = out_ids[:, in_len:]
        texts: list[str] = []
        comp_lens: list[int] = []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        for row in gen_only:
            ids = row.tolist()
            # Count actual tokens up to first pad/eos
            n_tok = 0
            for tid in ids:
                n_tok += 1
                if tid == eos_id or tid == pad_id:
                    break
            comp_lens.append(n_tok)
            texts.append(self.tokenizer.decode(ids[:n_tok], skip_special_tokens=True))

        return GenerationStats(
            texts=texts,
            prompt_tokens=[int(x) for x in prompt_lens],
            completion_tokens=comp_lens,
            elapsed_sec=elapsed,
        )
