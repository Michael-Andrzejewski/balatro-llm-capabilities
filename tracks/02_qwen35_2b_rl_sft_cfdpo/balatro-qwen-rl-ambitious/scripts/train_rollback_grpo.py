"""Batched Counterfactual Rollback Tree-GRPO for Balatro (Maxes out 23GB L4 / 40GB A100).

Runs `num_cold` (default 4) cold runs simultaneously in ONE batched `model.generate`,
then runs ALL Depth-1 counterfactual retries (`num_cold * retry_1` = 8 parallel Qwens)
in ONE batched `model.generate`, and for any seeds where all Depth-1 retries died,
runs ALL Depth-2 earlier rollbacks (`up to num_cold * retry_2` = 16 parallel Qwens)
in ONE batched `model.generate`!
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_grpo import (
    TurnRecord,
    compute_batch_ref_logprobs,
    compute_batch_train_logprobs,
    compute_response_logprobs,
    format_chat_prompt,
)
from src.balatro_text import render_state
from src.skill_envs import BalatroSkillEnv


@dataclass
class BranchResult:
    group_id: int
    turns: list[TurnRecord]
    total_reward: float
    blinds_gained: int
    survived_target_blind: bool
    final_ante: int
    best_hand_log10: float


class InProcessVLLMRolloutEngine:
    """Safe BF16 in-process vLLM rollout engine with Merge+Sync full weight push (bypasses vLLM#49354 LoRA bug)."""

    def __init__(self, model_id: str, gpu_mem_util: float = 0.45, max_num_seqs: int = 64) -> None:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.llm = LLM(
            model=model_id,
            dtype="bfloat16",
            kv_cache_dtype="auto",
            max_model_len=1024,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_mem_util,
            enable_sleep_mode=True,
            enable_prefix_caching=False,
            trust_remote_code=True,
        )
        self._vllm_model = self._locate_model()
        self._vllm_keys = set(k for k, _ in self._vllm_model.named_parameters())
        self._needs_lm_prefix = any(k.startswith("language_model.") for k in self._vllm_keys)
        print(
            f"[vLLM] Ready! keys={len(self._vllm_keys)} | language_model_prefix={self._needs_lm_prefix}",
            flush=True,
        )

    def _locate_model(self) -> Any:
        eng = self.llm.llm_engine
        # vLLM V1 in-process path
        for path in (
            lambda e: e.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model,
            lambda e: e.engine_core.model_executor.driver_worker.worker.model_runner.model,
            lambda e: e.model_executor.driver_worker.model_runner.model,
        ):
            try:
                m = path(eng)
                if m is not None and hasattr(m, "load_weights"):
                    return m
            except Exception:
                continue
        raise RuntimeError("Could not locate in-process vLLM model_runner.model for weight sync")

    def sync_from_peft(self, peft_model: Any) -> int:
        """Merge LoRA -> push full 4GB BF16 weights into vLLM (<0.5s) -> unmerge LoRA."""
        t0 = time.perf_counter()
        peft_model.eval()
        peft_model.merge_adapter()
        try:
            base = peft_model.base_model.model
            weights: list[tuple[str, torch.Tensor]] = []
            for name, param in base.named_parameters():
                if "lora_" in name:
                    continue
                clean = name.replace(".base_layer", "")
                if self._needs_lm_prefix and not clean.startswith("language_model."):
                    clean = "language_model." + clean
                weights.append((clean, param.detach()))
            loaded = self._vllm_model.load_weights(weights)
            n_loaded = len(loaded) if isinstance(loaded, (set, list, tuple)) else len(weights)
        finally:
            peft_model.unmerge_adapter()
        print(f"[vLLM] Synced {n_loaded} merged BF16 tensors in {time.perf_counter()-t0:.2f}s", flush=True)
        return n_loaded

    def generate_ids(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
    ) -> tuple[list[list[int]], list[list[int]]]:
        sp = self._SamplingParams(
            max_tokens=max_new_tokens,
            temperature=max(1e-4, float(temperature)),
            top_p=0.95,
            top_k=20,
            stop=["</tool_call>"],
            include_stop_str_in_output=True,
        )
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        p_rows = [list(o.prompt_token_ids) for o in outs]
        r_rows = [list(o.outputs[0].token_ids) for o in outs]
        return p_rows, r_rows

    def sleep(self) -> None:
        self.llm.sleep(level=2)
        torch.cuda.empty_cache()

    def wake_up(self) -> None:
        self.llm.wake_up()


@torch.no_grad()
def run_cold_batch_with_snapshots(
    model: Any,
    tokenizer: Any,
    seeds: list[int],
    max_turns: int,
    max_new_tokens: int,
    temperature: float,
    device: str,
    vllm_engine: InProcessVLLMRolloutEngine | None = None,
) -> tuple[list[BalatroSkillEnv], list[list[tuple[int, int, BalatroSkillEnv]]], list[list[TurnRecord]], int, float]:
    """Play `len(seeds)` cold runs in parallel, snapshotting every shop/blind entry + full TurnRecords."""
    model.eval()
    n = len(seeds)
    # format_bonus=0.0 in RL prevents swap_joker farming reward hacking!
    envs = [
        BalatroSkillEnv(mode="full_run", max_turns=max_turns, invalid_action_mode="terminate", format_bonus=0.0)
        for _ in range(n)
    ]
    obs_list = [e.reset(s) for e, s in zip(envs, seeds)]
    # Each snap tuple: (blinds_beaten, trace_turn_idx, env_clone)
    snaps: list[list[tuple[int, int, BalatroSkillEnv]]] = [[(0, 0, e.clone())] for e in envs]
    cold_traces: list[list[TurnRecord]] = [[] for _ in range(n)]

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    total_toks = 0
    total_gen_sec = 0.0

    while True:
        active = [i for i, e in enumerate(envs) if not e.done]
        if not active:
            break
        prev_phases = [str(envs[i].game.phase) for i in active]
        prompts = [format_chat_prompt(tokenizer, obs_list[i], enable_thinking=False) for i in active]

        if vllm_engine is not None:
            t0 = time.perf_counter()
            prompt_id_rows, row_r_ids = vllm_engine.generate_ids(prompts, max_new_tokens, temperature)
            batch_sec = time.perf_counter() - t0
            total_gen_sec += batch_sec
        else:
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(device)
            in_len = enc["input_ids"].shape[1]
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                top_k=20,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            batch_sec = time.perf_counter() - t0
            total_gen_sec += batch_sec
            row_r_ids = []
            prompt_id_rows = []
            for row_idx in range(len(active)):
                attn = enc["attention_mask"][row_idx]
                prompt_id_rows.append(enc["input_ids"][row_idx][attn == 1].tolist())
                raw_resp = out_ids[row_idx, in_len:].tolist()
                r_ids: list[int] = []
                for tid in raw_resp:
                    r_ids.append(tid)
                    if tid == eos_id or tid == pad_id:
                        break
                row_r_ids.append(r_ids or [eos_id])

        for row_idx, env_idx in enumerate(active):
            p_ids = prompt_id_rows[row_idx]
            r_ids = row_r_ids[row_idx] or [eos_id]
            total_toks += len(r_ids)
            text = tokenizer.decode(r_ids, skip_special_tokens=True)
            step_out = envs[env_idx].step(text)
            obs_list[env_idx] = step_out.observation
            cold_traces[env_idx].append(
                TurnRecord(
                    prompt_ids=p_ids,
                    response_ids=r_ids,
                    step_reward=step_out.reward,
                    turn_sec=batch_sec,
                    format_ok=step_out.parse.format_ok,
                    legal_ok=step_out.parse.legal_ok,
                )
            )
            if not envs[env_idx].done and envs[env_idx].game is not None:
                new_phase = str(envs[env_idx].game.phase)
                # Snapshot ONLY shop entry so Depth-1 rolls back to the immediate shop (fixing bad buys!) and Depth-2 to the prior shop!
                if new_phase == "shop" and new_phase != prev_phases[row_idx]:
                    snaps[env_idx].append((envs[env_idx].blinds_beaten, len(cold_traces[env_idx]), envs[env_idx].clone()))

    return envs, snaps, cold_traces, total_toks, total_gen_sec


@torch.no_grad()
def run_counterfactual_mega_batch(
    model: Any,
    tokenizer: Any,
    jobs: list[tuple[int, BalatroSkillEnv, int, int]],  # (group_id, snap_env, target_blinds, num_retries)
    max_branch_turns: int,
    max_new_tokens: int,
    temperature: float,
    time_penalty_coef: float,
    device: str,
    vllm_engine: InProcessVLLMRolloutEngine | None = None,
) -> tuple[list[BranchResult], int, float]:
    """Run ALL counterfactual rollback branches across multiple seeds in ONE batched generate loop."""
    model.eval()
    envs: list[BalatroSkillEnv] = []
    meta: list[tuple[int, int, int]] = []  # (group_id, start_blinds, target_blinds)
    for gid, snap, tgt_b, k in jobs:
        for _ in range(k):
            e = snap.clone()
            e.max_turns = e.turns + max_branch_turns
            envs.append(e)
            meta.append((gid, snap.blinds_beaten, tgt_b))

    if not envs:
        return [], 0, 0.0

    n = len(envs)
    obs_list = [render_state(e.game) for e in envs]
    traces: list[list[TurnRecord]] = [[] for _ in range(n)]
    ep_rewards = [0.0] * n
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    total_toks = 0
    total_gen_sec = 0.0

    while True:
        active = [i for i, e in enumerate(envs) if not e.done and e.blinds_beaten < meta[i][2]]
        if not active:
            break
        prompts = [format_chat_prompt(tokenizer, obs_list[i], enable_thinking=False) for i in active]

        if vllm_engine is not None:
            t0 = time.perf_counter()
            prompt_id_rows, row_r_ids = vllm_engine.generate_ids(prompts, max_new_tokens, temperature)
            batch_sec = time.perf_counter() - t0
            total_gen_sec += batch_sec
        else:
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(device)
            in_len = enc["input_ids"].shape[1]
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                top_k=20,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            batch_sec = time.perf_counter() - t0
            total_gen_sec += batch_sec
            row_r_ids = []
            prompt_id_rows = []
            for row_idx in range(len(active)):
                attn = enc["attention_mask"][row_idx]
                prompt_id_rows.append(enc["input_ids"][row_idx][attn == 1].tolist())
                raw_resp = out_ids[row_idx, in_len:].tolist()
                r_ids: list[int] = []
                for tid in raw_resp:
                    r_ids.append(tid)
                    if tid == eos_id or tid == pad_id:
                        break
                row_r_ids.append(r_ids or [eos_id])

        max_r = max(1, max(len(x) for x in row_r_ids))
        for row_idx, env_idx in enumerate(active):
            p_ids = prompt_id_rows[row_idx]
            r_ids = row_r_ids[row_idx] or [eos_id]
            total_toks += len(r_ids)
            turn_sec = batch_sec * (len(r_ids) / max_r)
            text = tokenizer.decode(r_ids, skip_special_tokens=True)

            step_out = envs[env_idx].step(text)
            obs_list[env_idx] = step_out.observation
            raw_r = step_out.reward
            if time_penalty_coef > 0.0 and raw_r > 0.0:
                raw_r *= max(0.75, 1.0 / (1.0 + time_penalty_coef * max(0.0, turn_sec - 0.5)))
            ep_rewards[env_idx] += raw_r
            traces[env_idx].append(
                TurnRecord(
                    prompt_ids=p_ids,
                    response_ids=r_ids,
                    step_reward=raw_r,
                    turn_sec=turn_sec,
                    format_ok=step_out.parse.format_ok,
                    legal_ok=step_out.parse.legal_ok,
                )
            )

    results: list[BranchResult] = []
    for i, e in enumerate(envs):
        gid, start_b, tgt_b = meta[i]
        survived = e.blinds_beaten >= tgt_b
        final_r = ep_rewards[i] + (2.5 if survived else 0.0)
        info = e._episode_info()
        results.append(
            BranchResult(
                group_id=gid,
                turns=traces[i],
                total_reward=final_r,
                blinds_gained=e.blinds_beaten - start_b,
                survived_target_blind=survived,
                final_ante=int(info["ante"]),
                best_hand_log10=float(info["best_hand_log10"]),
            )
        )
    return results, total_toks, total_gen_sec


def _add_group_samples(
    branches: list[BranchResult],
    out_samples: list[tuple[TurnRecord, float]],
    dynamic_sampling: bool = True,
    dr_grpo: bool = True,
    gamma: float = 0.95,
) -> None:
    by_gid: dict[int, list[BranchResult]] = {}
    for b in branches:
        by_gid.setdefault(b.group_id, []).append(b)
    for gid, grp in by_gid.items():
        rs = [b.total_reward for b in grp]
        mr = statistics.mean(rs)
        sr = statistics.pstdev(rs) if len(rs) > 1 else 0.0
        # DAPO Dynamic Sampling: skip zero-variance groups so they don't dilute gradients
        if dynamic_sampling and sr <= 1e-5:
            continue
        for b in grp:
            # Dr. GRPO: unscaled (r - mean) avoids std(r) variance explosion on rare wins
            if dr_grpo:
                branch_adv = b.total_reward - mr
            else:
                branch_adv = (b.total_reward - mr) / (sr + 1e-4) if sr > 1e-5 else 0.0
            n_t = len(b.turns)
            for ti, tr in enumerate(b.turns):
                # Discounted temporal credit weighting: earlier pivot decisions (t=0 shop) carry full gamma weight
                w_time = gamma ** min(ti, 12)
                t_adv = branch_adv * (0.5 + 0.5 * w_time) - (0.5 if not tr.legal_ok else 0.0)
                if abs(t_adv) < 1e-4:
                    continue
                out_samples.append((tr, float(max(-3.0, min(3.0, t_adv)))))


def train(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cap_major = torch.cuda.get_device_capability()[0] if device == "cuda" else 0
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported() and cap_major >= 8) else torch.float16
    has_kernels = False
    try:
        import importlib.util
        has_kernels = importlib.util.find_spec("kernels") is not None
    except Exception:
        has_kernels = False
    use_kernels = (os.name != "nt") and (cap_major >= 8) and (not args.no_kernels) and has_kernels

    print(
        f"[{args.run_name}] Loading {args.model_id} on {device} ({dtype}, SM{cap_major}, kernels={use_kernels}) "
        f"| parallel_cold={args.num_cold} retry1={args.retry_1} retry2={args.retry_2}...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=dtype, device_map=None, trust_remote_code=True, use_kernels=use_kernels
    ).to(device)

    def _merge_chain(m: Any, ldir: str) -> Any:
        lp = Path(ldir)
        mp = lp / "base_meta.json"
        if mp.exists():
            parent = json.loads(mp.read_text(encoding="utf-8-sig")).get("init_lora")
            if parent:
                m = _merge_chain(m, parent)
        print(f"[{args.run_name}] Merging LoRA {lp}...", flush=True)
        return PeftModel.from_pretrained(m, str(lp)).merge_and_unload()

    if args.init_lora:
        base_model = _merge_chain(base_model, args.init_lora)

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if args.include_gdn:
        target_modules.extend(["in_proj_qkv", "in_proj_z", "out_proj"])

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_cfg)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    gdn_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "linear_attn." in n:
            gdn_params.append(p)
        else:
            other_params.append(p)
    param_groups = [{"params": other_params, "lr": args.lr}]
    if gdn_params:
        param_groups.append({"params": gdn_params, "lr": args.lr * args.gdn_lr_mult})
    try:
        optimizer = torch.optim.AdamW(
            param_groups, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=(device == "cuda")
        )
    except Exception:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    vllm_engine: InProcessVLLMRolloutEngine | None = None
    if args.use_vllm:
        try:
            vllm_engine = InProcessVLLMRolloutEngine(args.model_id, gpu_mem_util=0.45, max_num_seqs=64)
        except Exception as e:
            print(f"[{args.run_name}] vLLM init failed ({e}); falling back to batched HF generate!", flush=True)
            vllm_engine = None

    rng = random.Random(args.seed)

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        seeds = [rng.randint(1, 9_000_000) for _ in range(args.num_cold)]

        if vllm_engine is not None:
            if step > 1:
                vllm_engine.wake_up()
            vllm_engine.sync_from_peft(model)

        # 1. Batched parallel cold runs
        cold_envs, all_snaps, cold_traces, toks0, sec0 = run_cold_batch_with_snapshots(
            model, tokenizer, seeds, args.max_cold_turns, args.max_new_tokens, args.temperature, device, vllm_engine
        )
        total_toks, total_gen_sec = toks0, sec0
        all_turn_samples: list[tuple[TurnRecord, float]] = []

        # 2. Depth-1 Mega-Batch: roll back each genuinely dead cold run to its previous shop/checkpoint
        d1_jobs: list[tuple[int, BalatroSkillEnv, int, int]] = []
        d1_cold_tails: list[BranchResult] = []
        for idx, (ce, snaps, ctrace) in enumerate(zip(cold_envs, all_snaps, cold_traces)):
            # Bug #1 fix: skip rollback if run was merely truncated (not game_over) or won!
            if ce.game.won or (ce.turns >= args.max_cold_turns and str(ce.game.phase) != "game_over"):
                continue
            if len(snaps) >= 1:
                sb, t_idx, snap_1 = snaps[-1]
                d1_jobs.append((idx, snap_1, ce.blinds_beaten + 1, args.retry_1))
                # Bug #5 fix: keep failed cold tail as zero-cost contrast branch!
                tail = ctrace[t_idx : t_idx + args.max_branch_turns]
                if tail:
                    d1_cold_tails.append(
                        BranchResult(
                            group_id=idx,
                            turns=tail,
                            total_reward=sum(t.step_reward for t in tail),
                            blinds_gained=ce.blinds_beaten - sb,
                            survived_target_blind=False,
                            final_ante=int(ce.game.ante),
                            best_hand_log10=0.0,
                        )
                    )

        d1_branches, toks1, sec1 = run_counterfactual_mega_batch(
            model, tokenizer, d1_jobs, args.max_branch_turns,
            args.max_new_tokens, args.temperature, args.time_penalty_coef, device, vllm_engine
        )
        total_toks += toks1
        total_gen_sec += sec1
        _add_group_samples(d1_branches + d1_cold_tails, all_turn_samples)
        d1_surv = sum(1 for b in d1_branches if b.survived_target_blind) / max(1, len(d1_branches))

        # 3. Depth-2 Mega-Batch: for any seed where ALL Depth-1 retries died, roll back earlier & run retry_2!
        d1_any_survived: set[int] = {b.group_id for b in d1_branches if b.survived_target_blind}
        d2_jobs: list[tuple[int, BalatroSkillEnv, int, int]] = []
        d2_cold_tails: list[BranchResult] = []
        for idx, (ce, snaps, ctrace) in enumerate(zip(cold_envs, all_snaps, cold_traces)):
            if ce.game.won or (ce.turns >= args.max_cold_turns and str(ce.game.phase) != "game_over"):
                continue
            if idx not in d1_any_survived and len(snaps) >= 2:
                # Depth-2 now targets the prior shop (snaps[-2]) cleanly!
                idx_2 = max(0, len(snaps) - 2)
                sb, t_idx, snap_2 = snaps[idx_2]
                d2_jobs.append((idx, snap_2, ce.blinds_beaten + 1, args.retry_2))
                tail = ctrace[t_idx : t_idx + args.max_branch_turns + 16]
                if tail:
                    d2_cold_tails.append(
                        BranchResult(
                            group_id=idx,
                            turns=tail,
                            total_reward=sum(t.step_reward for t in tail),
                            blinds_gained=ce.blinds_beaten - sb,
                            survived_target_blind=False,
                            final_ante=int(ce.game.ante),
                            best_hand_log10=0.0,
                        )
                    )

        d2_branches, toks2, sec2 = run_counterfactual_mega_batch(
            model, tokenizer, d2_jobs, args.max_branch_turns + 16,
            args.max_new_tokens, args.temperature, args.time_penalty_coef, device, vllm_engine
        )
        total_toks += toks2
        total_gen_sec += sec2
        _add_group_samples(d2_branches + d2_cold_tails, all_turn_samples)
        d2_surv = sum(1 for b in d2_branches if b.survived_target_blind) / max(1, len(d2_branches))

        if vllm_engine is not None:
            vllm_engine.sleep()

        if not all_turn_samples:
            continue

        # 4. Multi-Epoch Batched Clipped DAPO/CISPO Update (skip redundant old_lp pass — capture on epoch 0!)
        model.eval()
        cached_ref_lp: list[torch.Tensor] | None = None
        if args.kl_coef > 0.0:
            with torch.no_grad(), model.disable_adapter():
                cached_ref_lp = compute_batch_ref_logprobs(
                    model, all_turn_samples, tokenizer.pad_token_id, device, batch_size=args.ref_batch_size
                )

        model.train()
        n_samples = len(all_turn_samples)
        cached_old_lp: list[torch.Tensor | None] = [None] * n_samples
        tot_loss, tot_kl = 0.0, 0.0
        ppo_epochs = max(1, int(args.ppo_epochs))
        tbs = max(1, int(args.train_batch_size))
        len_norm = float(max(1, args.len_norm))

        indexed = list(range(n_samples))
        indexed.sort(key=lambda i: len(all_turn_samples[i][0].prompt_ids) + len(all_turn_samples[i][0].response_ids))
        for pe in range(ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            ep_loss_t = torch.tensor(0.0, device=device)
            ep_kl_t = torch.tensor(0.0, device=device)
            for start in range(0, n_samples, tbs):
                b_idx = indexed[start : start + tbs]
                b_turns = [all_turn_samples[i][0] for i in b_idx]
                new_lps = compute_batch_train_logprobs(model, b_turns, tokenizer.pad_token_id, device)
                chunk_loss = torch.tensor(0.0, device=device)
                for j, i in enumerate(b_idx):
                    adv = all_turn_samples[i][1]
                    new_lp = new_lps[j]
                    if pe == 0:
                        old_lp = new_lp.detach()
                        cached_old_lp[i] = old_lp
                    else:
                        old_lp = cached_old_lp[i]
                    ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                    adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
                    if args.use_cispo:
                        w = ratio.detach().clamp(max=args.cispo_cap)
                        pg_loss = -(w * adv_t * new_lp).sum() / len_norm
                    else:
                        surr1 = ratio * adv_t
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_high) * adv_t
                        pg_loss = -torch.min(surr1, surr2).sum() / len_norm
                    if cached_ref_lp is not None:
                        log_r = cached_ref_lp[i] - new_lp
                        kl = (torch.exp(log_r) - log_r - 1.0).sum() / len_norm
                    else:
                        kl = torch.tensor(0.0, device=device)
                    chunk_loss = chunk_loss + (pg_loss + args.kl_coef * kl) / n_samples
                    ep_loss_t = ep_loss_t + pg_loss.detach() / n_samples
                    ep_kl_t = ep_kl_t + kl.detach() / n_samples
                chunk_loss.backward()
                del new_lps, chunk_loss

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            tot_loss = float(ep_loss_t.item())
            tot_kl = float(ep_kl_t.item())
        if device == "cuda":
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
            torch.cuda.empty_cache()
        else:
            vram_gb = 0.0

        step_sec = time.perf_counter() - t0
        mean_cold_b = statistics.mean([e.blinds_beaten for e in cold_envs])
        max_cold_a = max([int(e.game.ante) for e in cold_envs])
        rec = {
            "step": step,
            "mean_cold_blinds": mean_cold_b,
            "max_cold_ante": max_cold_a,
            "d1_surv": d1_surv,
            "d2_surv": d2_surv,
            "n_turns": n_samples,
            "tok_per_sec": total_toks / max(1e-6, total_gen_sec),
            "pg_loss": tot_loss,
            "kl": tot_kl,
            "vram_gb": vram_gb,
            "step_sec": step_sec,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        print(
            f"step {step:4d}/{args.steps} | cold_b={mean_cold_b:.2f}(maxA{max_cold_a}) "
            f"| d1_surv={100*d1_surv:5.1f}% d2_surv={100*d2_surv:5.1f}% | turns={n_samples:3d} "
            f"| tok/s={rec['tok_per_sec']:5.1f} | loss={tot_loss:+.4f} kl={tot_kl:.4f} vram={vram_gb:.2f}G ({step_sec:.1f}s)",
            flush=True,
        )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = run_dir / "latest_lora"
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            if args.init_lora:
                (ckpt / "base_meta.json").write_text(
                    json.dumps({"init_lora": str(Path(args.init_lora).resolve())}), encoding="utf-8"
                )
            if args.drive_sync_dir:
                dst = Path(args.drive_sync_dir) / args.run_name
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copytree(ckpt, dst / "latest_lora", dirs_exist_ok=True)
                shutil.copy2(log_path, dst / "train_log.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="qwen35_2b_rollback_grpo_v1")
    ap.add_argument("--run-dir", type=str, default=None)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--init-lora", type=str, default=None)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--num-cold", type=int, default=4)
    ap.add_argument("--retry-1", type=int, default=2)
    ap.add_argument("--retry-2", type=int, default=4)
    ap.add_argument("--max-cold-turns", type=int, default=250)
    ap.add_argument("--max-branch-turns", type=int, default=28)
    ap.add_argument("--ref-batch-size", type=int, default=8)
    ap.add_argument("--train-batch-size", type=int, default=4)
    ap.add_argument("--len-norm", type=int, default=64)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.005)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--use-cispo", action="store_true", default=True)
    ap.add_argument("--no-cispo", action="store_false", dest="use_cispo")
    ap.add_argument("--cispo-cap", type=float, default=3.0)
    ap.add_argument("--include-gdn", action="store_true", default=True)
    ap.add_argument("--no-gdn", action="store_false", dest="include_gdn")
    ap.add_argument("--gdn-lr-mult", type=float, default=0.5)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--time-penalty-coef", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--no-kernels", action="store_true")
    ap.add_argument("--use-vllm", action="store_true", default=False)
    ap.add_argument("--no-grad-ckpt", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.run_dir is None:
        args.run_dir = str(Path("runs") / args.run_name)
    train(args)


if __name__ == "__main__":
    main()
