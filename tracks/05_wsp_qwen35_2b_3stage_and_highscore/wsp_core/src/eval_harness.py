"""Reusable, fast batched BF16 evaluation harness for in-memory Qwen3.5-2B Balatro WSP experiments.

Evaluates ANY in-memory CausalLM (stock or weight-edited, zero disk reload between edits) on:
  1. `blind_gym`  (unseen seeds 10000..10049 in --full, 10000..10019 in --fast)
  2. `full_run`   (unseen seeds 10000..10019 in --full, 10000..10009 in --fast)
  3. `neutral_ppl` (16 fixed general-domain sentences for perplexity + exact KL vs Stock)

Imports `balatro_text` and `skill_envs` read-only from `balatro-qwen-rl/src` without modifying
any external project files.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import statistics
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Read-only loader for balatro-qwen-rl/src/{balatro_text,skill_envs}.py
# ---------------------------------------------------------------------------
_BALATRO_QWEN_RL_SRC = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\src")


def _load_balatro_modules() -> tuple[Any, Any]:
    """Load balatro_text and skill_envs read-only without colliding with local `src`."""
    bt_key = "_bql_balatro_text"
    se_key = "_bql_skill_envs"
    if bt_key in sys.modules and se_key in sys.modules:
        return sys.modules[bt_key], sys.modules[se_key]

    bt_path = _BALATRO_QWEN_RL_SRC / "balatro_text.py"
    se_path = _BALATRO_QWEN_RL_SRC / "skill_envs.py"
    if not bt_path.exists() or not se_path.exists():
        raise FileNotFoundError(f"Expected balatro-qwen-rl sources at {_BALATRO_QWEN_RL_SRC}")

    bt_spec = importlib.util.spec_from_file_location(bt_key, str(bt_path))
    assert bt_spec is not None and bt_spec.loader is not None
    bt_mod = importlib.util.module_from_spec(bt_spec)
    sys.modules[bt_key] = bt_mod
    bt_spec.loader.exec_module(bt_mod)

    # skill_envs.py does `from src.balatro_text import ...`. Provide an alias safely
    # without clobbering any existing `src` package.
    prev_src = sys.modules.get("src")
    prev_src_bt = sys.modules.get("src.balatro_text")
    if prev_src is None:
        dummy_src = types.ModuleType("src")
        dummy_src.__path__ = []  # type: ignore[attr-defined]
        sys.modules["src"] = dummy_src
    sys.modules["src.balatro_text"] = bt_mod

    try:
        se_spec = importlib.util.spec_from_file_location(se_key, str(se_path))
        assert se_spec is not None and se_spec.loader is not None
        se_mod = importlib.util.module_from_spec(se_spec)
        sys.modules[se_key] = se_mod
        se_spec.loader.exec_module(se_mod)
    finally:
        if prev_src is None and "src" in sys.modules and not getattr(sys.modules["src"], "__file__", None):
            # Keep `src.balatro_text` working if already loaded; restore only if needed
            pass
        if prev_src_bt is not None:
            sys.modules["src.balatro_text"] = prev_src_bt

    return bt_mod, se_mod


balatro_text, skill_envs = _load_balatro_modules()
SYSTEM_PROMPT: str = balatro_text.SYSTEM_PROMPT
BalatroSkillEnv = skill_envs.BalatroSkillEnv

# ---------------------------------------------------------------------------
# Fixed 16 general-domain sentences for neutral perplexity & KL collateral check
# ---------------------------------------------------------------------------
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

# Regexes for extracting TOP PLAYS exact lines from rendered state
_TOP_PLAY_RE = re.compile(
    r"^\s*(\d+)\)\s+(.+?)\s+\[([0-9,\s]+)\]\s+->\s+([0-9,]+)(.*)$"
)


def load_qwen_model(
    model_id: str = "Qwen/Qwen3.5-2B",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, Any]:
    """Load Qwen3.5-2B (or compatible CausalLM) in BF16 with `use_kernels=False`."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)
    model.eval()
    return model, tokenizer


class InMemoryQwenRunner:
    """Thin batched greedy/sampling generator wrapping ANY already-loaded in-memory model."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str = "cuda",
        enable_thinking: bool = False,
        max_new_tokens: int = 128,
        greedy: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.greedy = greedy
        self.temperature = temperature
        self.top_p = top_p

        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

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
    def generate_batch(self, state_texts: list[str]) -> tuple[list[str], list[int], float]:
        prompts = [self.format_prompt(s) for s in state_texts]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        ).to(self.device)

        in_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": not self.greedy,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if not self.greedy:
            gen_kwargs["temperature"] = self.temperature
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
            n_tok = 0
            for tid in ids:
                n_tok += 1
                if tid == eos_id or tid == pad_id:
                    break
            comp_lens.append(n_tok)
            texts.append(self.tokenizer.decode(ids[:n_tok], skip_special_tokens=True))

        return texts, comp_lens, elapsed


# ---------------------------------------------------------------------------
# Neutral perplexity & exact KL divergence against Stock reference
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_neutral_ppl(
    model: Any,
    tokenizer: Any,
    sentences: list[str] | None = None,
    device: str = "cuda",
    ref_logprobs: list[torch.Tensor] | None = None,
    ref_logits_path: str | Path | None = None,
    save_ref_logits_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute token-weighted perplexity and exact full-vocab KL(P_ref || P_model) on neutral text.

    Each sentence's reference log-probs are stored in BF16 on CPU (`[seq_len-1, vocab_size]`),
    totaling ~170 MB for 16 sentences, and streamed one sentence at a time to GPU for exact KL.
    """
    sents = sentences or NEUTRAL_SENTENCES
    model.eval()

    loaded_ref: list[torch.Tensor] | None = ref_logprobs
    if loaded_ref is None and ref_logits_path is not None:
        rp = Path(ref_logits_path)
        if rp.exists():
            loaded_ref = torch.load(rp, map_location="cpu", weights_only=True)

    saved_ref: list[torch.Tensor] | None = [] if save_ref_logits_path is not None else None

    total_nll = 0.0
    total_tokens = 0
    total_kl = 0.0
    kl_tokens = 0
    per_sentence_ppl: list[float] = []

    t0 = time.perf_counter()
    for idx, sent in enumerate(sents):
        enc = tokenizer(sent, return_tensors="pt", add_special_tokens=True).to(device)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 2:
            continue
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()  # [1, T, V]
        targets = input_ids[:, 1:]  # [1, T]
        log_probs = F.log_softmax(logits, dim=-1).squeeze(0)  # [T, V]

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
                # KL(P_ref || P_model) = sum_v P_ref(v) * (log P_ref(v) - log P_model(v))
                kl_per_tok = (ref_p * (ref_lp - log_probs)).sum(dim=-1)
                total_kl += float(kl_per_tok.sum().item())
                kl_tokens += sent_toks
            del ref_lp

        del logits, log_probs, out

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    if saved_ref is not None and save_ref_logits_path is not None:
        sp = Path(save_ref_logits_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved_ref, sp)

    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(mean_nll)
    mean_kl = (total_kl / max(1, kl_tokens)) if kl_tokens > 0 else (0.0 if saved_ref is not None else None)

    return {
        "num_sentences": len(sents),
        "total_tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": ppl,
        "mean_kl_from_stock": mean_kl,
        "min_sentence_ppl": min(per_sentence_ppl) if per_sentence_ppl else 0.0,
        "max_sentence_ppl": max(per_sentence_ppl) if per_sentence_ppl else 0.0,
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# Per-turn telemetry & failure autopsy helpers
# ---------------------------------------------------------------------------
def _parse_top_plays_from_obs(obs: str) -> list[dict[str, Any]]:
    """Extract TOP PLAYS (exact) entries from rendered state string."""
    entries: list[dict[str, Any]] = []
    in_block = False
    for line in obs.splitlines():
        if line.startswith("TOP PLAYS (exact):"):
            in_block = True
            continue
        if in_block:
            m = _TOP_PLAY_RE.match(line)
            if not m:
                break
            rank = int(m.group(1))
            hand_type = m.group(2).strip()
            cards = tuple(int(x.strip()) for x in m.group(3).split(",") if x.strip())
            score = int(m.group(4).replace(",", ""))
            tags = m.group(5)
            entries.append(
                {
                    "rank": rank,
                    "hand_type": hand_type,
                    "cards": cards,
                    "score": score,
                    "clears": "[CLEARS]" in tags,
                    "blocked": "[BLOCKED" in tags,
                }
            )
    return entries


def _classify_illegal_detail(
    raw_text: str,
    comp_len: int,
    max_new_tokens: int,
    parse: Any,
    phase: str,
) -> str:
    """Fine-grained failure sub-category for autopsy."""
    et = parse.error_type or "unknown"
    if et == "no_tool_call":
        has_think_open = "<think>" in raw_text
        has_think_close = "</think>" in raw_text
        if has_think_open and not has_think_close:
            return "think_runaway_unclosed"
        if comp_len >= max_new_tokens:
            return "max_tokens_truncated_no_tool"
        if not raw_text.strip():
            return "empty_output"
        return "prose_no_tool_call"
    if et == "bad_json":
        if comp_len >= max_new_tokens:
            return "truncated_bad_json"
        return "malformed_json"
    if et == "bad_schema":
        return "bad_schema_missing_name"
    if et == "unknown_tool":
        return f"unknown_tool:{parse.tool_name}"
    if et == "bad_args":
        msg = str(parse.error_msg or "")
        if "out of range" in msg or "duplicated" in msg:
            return f"bad_args:invalid_card_indices({parse.tool_name})"
        if "1..5" in msg:
            return f"bad_args:wrong_card_count({parse.tool_name})"
        return f"bad_args:{parse.tool_name}:{msg[:40]}"
    if et == "illegal_action":
        msg = str(parse.error_msg or "")
        if "not legal in current state" in msg:
            return f"illegal_in_phase:{phase}:{parse.tool_name}"
        if "engine rejected" in msg:
            return f"engine_rejected:{phase}:{parse.tool_name}"
        if "forced card" in msg:
            return f"missed_forced_card:{parse.tool_name}"
        return f"illegal_action:{phase}:{parse.tool_name}"
    return et


def _check_affordable_mercury_or_planet(game: Any) -> dict[str, Any]:
    """Check if Mercury / Uranus / any Planet is available and affordable in shop or pack."""
    info = {
        "mercury_avail": False,
        "uranus_avail": False,
        "any_planet_avail": False,
        "mercury_idx": None,
        "uranus_idx": None,
    }
    phase = str(game.phase)
    if phase == "shop":
        dollars = int(game.dollars)
        for i, c in enumerate(game.shop_jokers or []):
            name = balatro_text.center_name(c.key)
            affordable = int(c.cost) <= dollars
            if name == "Mercury" and affordable:
                info["mercury_avail"] = True
                info["mercury_idx"] = i
                info["any_planet_avail"] = True
            elif name == "Uranus" and affordable:
                info["uranus_avail"] = True
                info["uranus_idx"] = i
                info["any_planet_avail"] = True
            elif c.key.startswith("c_") and name in (
                "Pluto", "Mercury", "Uranus", "Venus", "Saturn", "Jupiter",
                "Earth", "Mars", "Neptune", "Planet X", "Ceres", "Eris",
            ) and affordable:
                info["any_planet_avail"] = True
    elif phase == "pack_opening":
        for i, c in enumerate(game.pack_cards or []):
            name = balatro_text.center_name(c.key)
            if name == "Mercury":
                info["mercury_avail"] = True
                info["mercury_idx"] = i
                info["any_planet_avail"] = True
            elif name == "Uranus":
                info["uranus_avail"] = True
                info["uranus_idx"] = i
                info["any_planet_avail"] = True
            elif name in (
                "Pluto", "Mercury", "Uranus", "Venus", "Saturn", "Jupiter",
                "Earth", "Mars", "Neptune", "Planet X", "Ceres", "Eris",
            ):
                info["any_planet_avail"] = True
    return info


def evaluate_balatro_suite(
    runner: InMemoryQwenRunner,
    mode: str = "blind_gym",
    num_episodes: int = 50,
    seed_start: int = 10000,
    batch_size: int = 8,
    invalid_action_mode: str = "fallback",
    collect_samples: bool = True,
    max_samples_per_bucket: int = 4,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run batched greedy evaluation on `blind_gym` or `full_run` with deep per-phase diagnostics."""
    all_rewards: list[float] = []
    all_blinds: list[int] = []
    all_cleared: list[int] = []
    all_clean_cleared: list[int] = []
    all_antes: list[int] = []
    all_wins: list[int] = []
    all_best_score: list[float] = []
    all_best_log10: list[float] = []
    all_turns: list[int] = []
    per_episode: list[dict[str, Any]] = []

    total_turns = 0
    total_format_ok = 0
    total_tool_exists = 0
    total_legal_ok = 0
    error_counts: Counter[str] = Counter()
    illegal_detail_counts: Counter[str] = Counter()
    phase_turns: Counter[str] = Counter()
    phase_legal: Counter[str] = Counter()
    phase_actions: dict[str, Counter[str]] = defaultdict(Counter)

    # Strategic decision counters
    strat = {
        # blind_select
        "blind_select_turns": 0,
        "blind_select_select": 0,
        "blind_select_skip": 0,
        "blind_select_reroll_boss": 0,
        "blind_select_illegal": 0,
        # selecting_hand
        "selecting_hand_turns": 0,
        "selecting_hand_play": 0,
        "selecting_hand_discard": 0,
        "selecting_hand_other_legal": 0,
        "selecting_hand_illegal": 0,
        "clears_available_turns": 0,
        "clears_played_clearing": 0,
        "clears_played_non_clearing": 0,
        "clears_discarded": 0,
        "clears_illegal": 0,
        "plays_with_top1_exact": 0,
        "plays_matched_top1_99pct": 0,
        "plays_suboptimal_lt_80pct": 0,
        "play_score_ratios": [],  # condensed to mean at end
        # shop
        "shop_turns": 0,
        "shop_illegal": 0,
        "shop_rerolls_total": 0,
        "shop_rerolls_below_25": 0,
        "shop_buys_dropping_below_25": 0,
        "shop_mercury_avail_turns": 0,
        "shop_mercury_bought": 0,
        "shop_mercury_missed": 0,
        "shop_jokers_bought": Counter(),
        # pack_opening
        "pack_turns": 0,
        "pack_pick": 0,
        "pack_skip": 0,
        "pack_illegal": 0,
        "pack_mercury_avail_turns": 0,
        "pack_mercury_picked": 0,
        "pack_mercury_missed": 0,
    }

    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add_sample(bucket: str, rec: dict[str, Any]) -> None:
        if collect_samples and len(samples[bucket]) < max_samples_per_bucket:
            samples[bucket].append(rec)

    total_gen_tokens = 0
    total_gen_sec = 0.0
    t_wall_start = time.perf_counter()

    for b_start in range(0, num_episodes, batch_size):
        b_end = min(num_episodes, b_start + batch_size)
        seeds = [seed_start + b_start + i for i in range(b_end - b_start)]
        envs = [
            BalatroSkillEnv(mode=mode, invalid_action_mode=invalid_action_mode)
            for _ in seeds
        ]
        obs_list = [env.reset(s) for env, s in zip(envs, seeds)]
        ep_rewards = [0.0] * len(envs)

        while True:
            active_idx = [i for i, e in enumerate(envs) if not e.done]
            if not active_idx:
                break

            batch_obs = [obs_list[i] for i in active_idx]
            texts, comp_lens, elapsed = runner.generate_batch(batch_obs)
            total_gen_tokens += sum(comp_lens)
            total_gen_sec += elapsed

            for idx, txt, clen in zip(active_idx, texts, comp_lens):
                env = envs[idx]
                g = env.game
                assert g is not None
                phase_before = str(g.phase)
                dollars_before = int(g.dollars)
                ante_before = int(g.ante)
                round_before = int(g.round)
                obs_before = obs_list[idx]
                top_plays = _parse_top_plays_from_obs(obs_before) if phase_before == "selecting_hand" else []
                merc_info = (
                    _check_affordable_mercury_or_planet(g)
                    if phase_before in ("shop", "pack_opening")
                    else None
                )
                shop_jokers_snapshot = (
                    [(i, balatro_text.center_name(c.key), int(c.cost), c.key) for i, c in enumerate(g.shop_jokers or [])]
                    if phase_before == "shop"
                    else []
                )
                # Preview played hand score BEFORE stepping if model picks a legal play_hand
                pre_parse = balatro_text.parse_action(txt, g)
                played_preview_score: float | None = None
                if pre_parse.legal_ok and isinstance(pre_parse.action, act.PlayHand):
                    try:
                        played_preview_score = float(g.preview_play(list(pre_parse.action.card_indices)).total)
                    except Exception:
                        played_preview_score = None

                # Step environment
                out = env.step(txt)
                obs_list[idx] = out.observation
                ep_rewards[idx] += out.reward
                total_turns += 1
                phase_turns[phase_before] += 1

                p = out.parse
                if p.format_ok:
                    total_format_ok += 1
                if p.tool_exists:
                    total_tool_exists += 1

                if p.legal_ok:
                    total_legal_ok += 1
                    phase_legal[phase_before] += 1
                    phase_actions[phase_before][str(p.tool_name)] += 1
                else:
                    et = p.error_type or "unknown"
                    error_counts[et] += 1
                    detail = _classify_illegal_detail(txt, clen, runner.max_new_tokens, p, phase_before)
                    illegal_detail_counts[detail] += 1
                    _add_sample(
                        f"illegal:{detail}",
                        {
                            "seed": seeds[idx],
                            "ante": ante_before,
                            "round": round_before,
                            "phase": phase_before,
                            "error_type": et,
                            "error_msg": p.error_msg,
                            "comp_tokens": clen,
                            "state_excerpt": obs_before[:550],
                            "raw_output": txt[:500],
                        },
                    )

                # Phase-specific strategic telemetry
                if phase_before == "blind_select":
                    strat["blind_select_turns"] += 1
                    if not p.legal_ok:
                        strat["blind_select_illegal"] += 1
                    elif p.tool_name == "select_blind":
                        strat["blind_select_select"] += 1
                    elif p.tool_name == "skip_blind":
                        strat["blind_select_skip"] += 1
                        _add_sample(
                            "bad_decision:blind_skip",
                            {
                                "seed": seeds[idx],
                                "ante": ante_before,
                                "round": round_before,
                                "phase": phase_before,
                                "state_excerpt": obs_before[:550],
                                "raw_output": txt[:400],
                            },
                        )
                    elif p.tool_name == "reroll_boss":
                        strat["blind_select_reroll_boss"] += 1
                    elif p.tool_name == "sell_card":
                        _add_sample(
                            "bad_decision:blind_select_sell_card",
                            {
                                "seed": seeds[idx],
                                "ante": ante_before,
                                "round": round_before,
                                "phase": phase_before,
                                "state_excerpt": obs_before[:600],
                                "raw_output": txt[:400],
                            },
                        )

                elif phase_before == "selecting_hand":
                    strat["selecting_hand_turns"] += 1
                    has_clears = any(tp["clears"] for tp in top_plays)
                    top1_score = top_plays[0]["score"] if top_plays else 0
                    if has_clears:
                        strat["clears_available_turns"] += 1

                    if not p.legal_ok:
                        strat["selecting_hand_illegal"] += 1
                        if has_clears:
                            strat["clears_illegal"] += 1
                    elif p.tool_name == "play_hand":
                        strat["selecting_hand_play"] += 1
                        if top1_score > 0 and played_preview_score is not None:
                            ratio = min(1.0, played_preview_score / max(1.0, float(top1_score)))
                            strat["plays_with_top1_exact"] += 1
                            strat["play_score_ratios"].append(ratio)
                            if ratio >= 0.99:
                                strat["plays_matched_top1_99pct"] += 1
                            elif ratio < 0.80:
                                strat["plays_suboptimal_lt_80pct"] += 1
                                _add_sample(
                                    "bad_decision:suboptimal_play",
                                    {
                                        "seed": seeds[idx],
                                        "ante": ante_before,
                                        "round": round_before,
                                        "phase": phase_before,
                                        "played_score": played_preview_score,
                                        "top1_score": top1_score,
                                        "ratio": round(ratio, 3),
                                        "state_excerpt": obs_before[:600],
                                        "raw_output": txt[:400],
                                    },
                                )
                        if has_clears:
                            # Did the played hand actually clear?
                            clearing_cards = {tp["cards"] for tp in top_plays if tp["clears"]}
                            played_cards = tuple(sorted(p.action.card_indices)) if isinstance(p.action, act.PlayHand) else ()
                            # Check either exact match or preview >= need
                            need_val = max(0, int(g.blind.chips - g.chips)) if (g.phase == "selecting_hand" and g.blind) else 0
                            cleared_now = (
                                played_cards in clearing_cards
                                or str(g.phase) != "selecting_hand"
                                or (played_preview_score is not None and need_val == 0)
                            )
                            if cleared_now:
                                strat["clears_played_clearing"] += 1
                            else:
                                strat["clears_played_non_clearing"] += 1
                                _add_sample(
                                    "bad_decision:missed_clears_play",
                                    {
                                        "seed": seeds[idx],
                                        "ante": ante_before,
                                        "round": round_before,
                                        "phase": phase_before,
                                        "played_score": played_preview_score,
                                        "top1_score": top1_score,
                                        "state_excerpt": obs_before[:600],
                                        "raw_output": txt[:400],
                                    },
                                )
                    elif p.tool_name == "discard":
                        strat["selecting_hand_discard"] += 1
                        if has_clears:
                            strat["clears_discarded"] += 1
                            _add_sample(
                                "bad_decision:discard_when_clears",
                                {
                                    "seed": seeds[idx],
                                    "ante": ante_before,
                                    "round": round_before,
                                    "phase": phase_before,
                                    "state_excerpt": obs_before[:600],
                                    "raw_output": txt[:400],
                                },
                            )
                    else:
                        strat["selecting_hand_other_legal"] += 1

                elif phase_before == "shop":
                    strat["shop_turns"] += 1
                    if merc_info and merc_info["mercury_avail"]:
                        strat["shop_mercury_avail_turns"] += 1
                    if not p.legal_ok:
                        strat["shop_illegal"] += 1
                    else:
                        if p.tool_name == "reroll":
                            strat["shop_rerolls_total"] += 1
                            if dollars_before < 25:
                                strat["shop_rerolls_below_25"] += 1
                                _add_sample(
                                    "bad_decision:reroll_below_25",
                                    {
                                        "seed": seeds[idx],
                                        "ante": ante_before,
                                        "round": round_before,
                                        "dollars_before": dollars_before,
                                        "state_excerpt": obs_before[:600],
                                        "raw_output": txt[:400],
                                    },
                                )
                        elif p.tool_name in ("buy_card", "buy_and_use"):
                            dollars_after = int(g.dollars)
                            if dollars_before >= 25 and dollars_after < 25:
                                strat["shop_buys_dropping_below_25"] += 1
                            s_idx = getattr(p.action, "shop_index", None)
                            if s_idx is not None and 0 <= s_idx < len(shop_jokers_snapshot):
                                _, item_name, _, item_key = shop_jokers_snapshot[s_idx]
                                if item_key.startswith("j_"):
                                    strat["shop_jokers_bought"][item_name] += 1
                                if merc_info and merc_info["mercury_avail"] and s_idx == merc_info["mercury_idx"]:
                                    strat["shop_mercury_bought"] += 1
                        elif p.tool_name == "next_round":
                            if merc_info and merc_info["mercury_avail"]:
                                strat["shop_mercury_missed"] += 1
                                _add_sample(
                                    "bad_decision:shop_skipped_mercury",
                                    {
                                        "seed": seeds[idx],
                                        "ante": ante_before,
                                        "round": round_before,
                                        "dollars_before": dollars_before,
                                        "state_excerpt": obs_before[:600],
                                        "raw_output": txt[:400],
                                    },
                                )

                elif phase_before == "pack_opening":
                    strat["pack_turns"] += 1
                    if merc_info and merc_info["mercury_avail"]:
                        strat["pack_mercury_avail_turns"] += 1
                    if not p.legal_ok:
                        strat["pack_illegal"] += 1
                    elif p.tool_name == "pick_pack":
                        strat["pack_pick"] += 1
                        p_idx = getattr(p.action, "card_index", None)
                        if merc_info and merc_info["mercury_avail"]:
                            if p_idx == merc_info["mercury_idx"]:
                                strat["pack_mercury_picked"] += 1
                            else:
                                strat["pack_mercury_missed"] += 1
                    elif p.tool_name == "skip_pack":
                        strat["pack_skip"] += 1
                        if merc_info and merc_info["mercury_avail"]:
                            strat["pack_mercury_missed"] += 1
                        _add_sample(
                            "bad_decision:pack_skip",
                            {
                                "seed": seeds[idx],
                                "ante": ante_before,
                                "round": round_before,
                                "state_excerpt": obs_before[:600],
                                "raw_output": txt[:400],
                            },
                        )

        for i, env in enumerate(envs):
            info = env._episode_info()
            all_rewards.append(ep_rewards[i])
            all_blinds.append(info["blinds_beaten"])
            all_cleared.append(1 if info["blind_cleared"] else 0)
            all_clean_cleared.append(1 if (info["blind_cleared"] and info["invalid_count"] == 0) else 0)
            all_antes.append(info["ante"])
            all_wins.append(1 if info["won"] else 0)
            all_best_score.append(info["best_hand_score"])
            all_best_log10.append(info["best_hand_log10"])
            all_turns.append(info["turns"])
            per_episode.append({"seed": seeds[i], "reward": round(ep_rewards[i], 4), **info})

        if verbose:
            print(
                f"  [{mode}] [{b_end:3d}/{num_episodes}] "
                f"clear={100*sum(all_cleared)/len(all_cleared):5.1f}% "
                f"| blinds={statistics.mean(all_blinds):.2f} "
                f"| ante={statistics.mean(all_antes):.2f} "
                f"| legal={100*total_legal_ok/max(1,total_turns):5.1f}% "
                f"| fmt={100*total_format_ok/max(1,total_turns):5.1f}% "
                f"| tok/s={total_gen_tokens/max(1e-6,total_gen_sec):6.1f}",
                flush=True,
            )

    wall_sec = time.perf_counter() - t_wall_start
    ratios = strat.pop("play_score_ratios")
    strat["mean_play_score_ratio"] = statistics.mean(ratios) if ratios else 0.0
    strat["shop_jokers_bought"] = dict(strat["shop_jokers_bought"].most_common(20))

    phase_summary = {}
    for ph, cnt in sorted(phase_turns.items()):
        phase_summary[ph] = {
            "turns": cnt,
            "legal_turns": phase_legal[ph],
            "legal_rate": phase_legal[ph] / max(1, cnt),
            "legal_actions": dict(phase_actions[ph].most_common()),
        }

    return {
        "mode": mode,
        "invalid_action_mode": invalid_action_mode,
        "num_episodes": num_episodes,
        "seed_range": [seed_start, seed_start + num_episodes - 1],
        "skill": {
            "blind_clear_rate": sum(all_cleared) / max(1, num_episodes),
            "clean_blind_clear_rate": sum(all_clean_cleared) / max(1, num_episodes),
            "mean_blinds_beaten": statistics.mean(all_blinds),
            "mean_ante": statistics.mean(all_antes),
            "win_rate": sum(all_wins) / max(1, num_episodes),
            "mean_reward": statistics.mean(all_rewards),
            "mean_best_hand_score": statistics.mean(all_best_score),
            "max_best_hand_score": max(all_best_score) if all_best_score else 0.0,
            "mean_best_hand_log10": statistics.mean(all_best_log10),
            "max_best_hand_log10": max(all_best_log10) if all_best_log10 else 0.0,
        },
        "tool_use": {
            "total_turns": total_turns,
            "format_valid_rate": total_format_ok / max(1, total_turns),
            "tool_exists_rate": total_tool_exists / max(1, total_turns),
            "legal_action_rate": total_legal_ok / max(1, total_turns),
            "error_breakdown": dict(error_counts.most_common()),
            "illegal_detail_breakdown": dict(illegal_detail_counts.most_common(30)),
        },
        "phase_breakdown": phase_summary,
        "strategic_metrics": strat,
        "speed": {
            "wall_sec": wall_sec,
            "gen_sec": total_gen_sec,
            "total_completion_tokens": total_gen_tokens,
            "tokens_per_sec": total_gen_tokens / max(1e-6, total_gen_sec),
            "avg_tokens_per_turn": total_gen_tokens / max(1, total_turns),
            "avg_sec_per_turn": total_gen_sec / max(1, total_turns),
            "mean_turns_per_episode": statistics.mean(all_turns),
        },
        "per_episode": per_episode,
        "samples": dict(samples) if collect_samples else {},
    }


def evaluate_model(
    model: Any,
    tokenizer: Any,
    preset: str = "fast",
    suites: list[str] | None = None,
    batch_size: int = 8,
    max_new_tokens: int = 128,
    enable_thinking: bool = False,
    greedy: bool = True,
    device: str = "cuda",
    ref_logprobs: list[torch.Tensor] | None = None,
    ref_logits_path: str | Path | None = None,
    save_ref_logits_path: str | Path | None = None,
    collect_samples: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Unified entry point to evaluate ANY in-memory model with zero disk reload.

    Presets:
      - `fast`: 20 `blind_gym` (10000..10019) + 10 `full_run` (10000..10009) + `neutral_ppl`
      - `full`: 50 `blind_gym` (10000..10049) + 20 `full_run` (10000..10019) + `neutral_ppl`
    """
    active_suites = suites or ["neutral_ppl", "blind_gym", "full_run"]
    if preset == "full":
        blind_eps, full_eps = 50, 20
    elif preset == "fast":
        blind_eps, full_eps = 20, 10
    elif preset == "smoke":
        blind_eps, full_eps = 4, 2
    else:
        raise ValueError(f"Unknown preset: {preset}")

    runner = InMemoryQwenRunner(
        model=model,
        tokenizer=tokenizer,
        device=device,
        enable_thinking=enable_thinking,
        max_new_tokens=max_new_tokens,
        greedy=greedy,
    )

    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "preset": preset,
        "config": {
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "enable_thinking": enable_thinking,
            "greedy": greedy,
            "blind_gym_episodes": blind_eps,
            "full_run_episodes": full_eps,
            "seed_start": 10000,
        },
        "suites": {},
    }

    if "neutral_ppl" in active_suites:
        if verbose:
            print("[eval_harness] Running neutral_ppl (16 sentences)...", flush=True)
        results["suites"]["neutral_ppl"] = evaluate_neutral_ppl(
            model=model,
            tokenizer=tokenizer,
            device=device,
            ref_logprobs=ref_logprobs,
            ref_logits_path=ref_logits_path,
            save_ref_logits_path=save_ref_logits_path,
        )
        np_res = results["suites"]["neutral_ppl"]
        if verbose:
            kl_str = f"{np_res['mean_kl_from_stock']:.6f}" if np_res["mean_kl_from_stock"] is not None else "N/A"
            print(
                f"  [neutral_ppl] ppl={np_res['perplexity']:.3f} | kl_vs_stock={kl_str} "
                f"| tokens={np_res['total_tokens']} | {np_res['elapsed_sec']:.2f}s",
                flush=True,
            )

    if "blind_gym" in active_suites:
        if verbose:
            print(f"[eval_harness] Running blind_gym ({blind_eps} seeds, bs={batch_size})...", flush=True)
        results["suites"]["blind_gym"] = evaluate_balatro_suite(
            runner=runner,
            mode="blind_gym",
            num_episodes=blind_eps,
            seed_start=10000,
            batch_size=batch_size,
            collect_samples=collect_samples,
            verbose=verbose,
        )

    if "full_run" in active_suites:
        if verbose:
            print(f"[eval_harness] Running full_run ({full_eps} seeds, bs={batch_size})...", flush=True)
        results["suites"]["full_run"] = evaluate_balatro_suite(
            runner=runner,
            mode="full_run",
            num_episodes=full_eps,
            seed_start=10000,
            batch_size=batch_size,
            collect_samples=collect_samples,
            verbose=verbose,
        )

    results["total_wall_sec"] = time.perf_counter() - t0
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Batched BF16 Balatro + Neutral-PPL Evaluation Harness")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--fast", action="store_true", help="20 blind_gym + 10 full_run + neutral_ppl")
    mode_grp.add_argument("--full", action="store_true", help="50 blind_gym + 20 full_run + neutral_ppl")
    mode_grp.add_argument("--smoke", action="store_true", help="4 blind_gym + 2 full_run + neutral_ppl")
    ap.add_argument("--suites", nargs="+", choices=["neutral_ppl", "blind_gym", "full_run"], default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--ref-logits", type=str, default=None, help="Path to stock neutral ref logprobs .pt")
    ap.add_argument("--save-ref-logits", type=str, default=None, help="Save neutral ref logprobs .pt")
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--no-samples", action="store_true")
    args = ap.parse_args()

    preset = "full" if args.full else ("smoke" if args.smoke else "fast")
    print(f"[eval_harness] Loading {args.model_id} in BF16 (use_kernels=False)...", flush=True)
    t_load = time.perf_counter()
    model, tokenizer = load_qwen_model(args.model_id)
    print(f"[eval_harness] Loaded in {time.perf_counter() - t_load:.2f}s", flush=True)

    res = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        preset=preset,
        suites=args.suites,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=args.thinking,
        greedy=not args.sample,
        ref_logits_path=args.ref_logits,
        save_ref_logits_path=args.save_ref_logits,
        collect_samples=not args.no_samples,
        verbose=True,
    )
    res["model_id"] = args.model_id

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[eval_harness] Saved full results to {p.resolve()}", flush=True)

    # Print compact summary without raw samples/per_episode
    compact = {
        "model_id": res["model_id"],
        "preset": res["preset"],
        "total_wall_sec": round(res["total_wall_sec"], 2),
        "suites": {
            k: {sk: sv for sk, sv in v.items() if sk not in ("samples", "per_episode")}
            for k, v in res["suites"].items()
        },
    }
    print("\n=== EVAL SUMMARY ===")
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
