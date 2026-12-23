"""8GB-VRAM Multi-Turn GRPO LoRA Trainer for Qwen3.5-2B on Balatro Skill Gyms.

Key memory design for RTX 5070 Laptop GPU (8 GB VRAM):
- Single BF16 Qwen3.5-2B model + LoRA (r=16, alpha=32) + gradient checkpointing.
- Reference policy logprobs computed via `with model.disable_adapter():` (0 extra VRAM!).
- Rollout phase runs batched generation under `torch.no_grad()` with KV cache enabled.
- Update phase runs micro-batched GRPO clipped surrogate + KL loss with KV cache disabled.
- Tracks speed (tok/s, avg tokens), tool accuracy (format%, legal%), and Balatro skill.
"""

from __future__ import annotations

import argparse
import json
import math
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

from src.balatro_text import SYSTEM_PROMPT
from src.skill_envs import BalatroSkillEnv, harvest_shop_snapshots


@dataclass
class TurnRecord:
    prompt_ids: list[int]
    response_ids: list[int]
    step_reward: float
    turn_sec: float
    format_ok: bool
    legal_ok: bool


@dataclass
class EpisodeTrace:
    turns: list[TurnRecord]
    total_reward: float
    blind_cleared: bool
    blinds_beaten: int
    best_hand_log10: float


def format_chat_prompt(tokenizer: Any, state_text: str, enable_thinking: bool) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": state_text},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _get_backbone_and_head(model: Any) -> tuple[Any, Any]:
    causal_lm = model.base_model.model if hasattr(model, "base_model") else model
    return causal_lm.model, causal_lm.lm_head


def compute_response_logprobs(
    model: Any,
    prompt_ids: list[int],
    response_ids: list[int],
    device: str,
) -> torch.Tensor:
    """Compute per-token log-probabilities for response_ids only (slices BEFORE 248k lm_head!)."""
    full_ids = prompt_ids + response_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    backbone, lm_head = _get_backbone_and_head(model)
    h = backbone(input_ids=input_ids, use_cache=False).last_hidden_state[0]  # [L, D]
    p_len = len(prompt_ids)
    r_len = len(response_ids)
    resp_h = h[p_len - 1 : p_len - 1 + r_len]
    resp_logits = lm_head(resp_h).float()
    log_probs = F.log_softmax(resp_logits, dim=-1)
    target = torch.tensor(response_ids, dtype=torch.long, device=device)
    token_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return token_lp


def compute_batch_train_logprobs(
    model: Any,
    turns: list[TurnRecord],
    pad_id: int,
    device: str,
) -> list[torch.Tensor]:
    """Batched differentiable response logprobs, slicing hidden states BEFORE 248k lm_head + fused cross_entropy!"""
    seqs = [tr.prompt_ids + tr.response_ids for tr in turns]
    max_len = max(len(s) for s in seqs)
    inp = torch.full((len(turns), max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((len(turns), max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attn[i, : len(s)] = 1
    backbone, lm_head = _get_backbone_and_head(model)
    h_all = backbone(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
    resp_hs = []
    targets = []
    lens = []
    for i, tr in enumerate(turns):
        p_len = len(tr.prompt_ids)
        r_len = len(tr.response_ids)
        resp_hs.append(h_all[i, p_len - 1 : p_len - 1 + r_len])
        targets.extend(tr.response_ids)
        lens.append(r_len)
    cat_h = torch.cat(resp_hs, dim=0)  # [sum(r_len), D]
    cat_logits = lm_head(cat_h).float()
    tgt_t = torch.tensor(targets, dtype=torch.long, device=device)
    # Fused -cross_entropy avoids materializing a 2.5GB FP32 log_softmax tensor on 248k vocab!
    flat_lp = -F.cross_entropy(cat_logits, tgt_t, reduction="none")
    return list(torch.split(flat_lp, lens))


@torch.no_grad()
def compute_batch_ref_logprobs(
    model: Any,
    samples: list[tuple[TurnRecord, float]],
    pad_id: int,
    device: str,
    batch_size: int = 32,
) -> list[torch.Tensor]:
    """Fast length-sorted batched reference logprobs (slices BEFORE 248k lm_head, fused CE, zero inner empty_cache)."""
    n = len(samples)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: len(samples[i][0].prompt_ids) + len(samples[i][0].response_ids))
    out_lps: list[torch.Tensor | None] = [None] * n
    backbone, lm_head = _get_backbone_and_head(model)
    for start in range(0, n, batch_size):
        chunk_idx = order[start : start + batch_size]
        seqs = [samples[i][0].prompt_ids + samples[i][0].response_ids for i in chunk_idx]
        max_len = max(len(s) for s in seqs)
        inp = torch.full((len(chunk_idx), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk_idx), max_len), dtype=torch.long, device=device)
        for j, s in enumerate(seqs):
            inp[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn[j, : len(s)] = 1
        h_all = backbone(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
        resp_hs = []
        targets = []
        lens = []
        for j, idx in enumerate(chunk_idx):
            tr = samples[idx][0]
            p_len = len(tr.prompt_ids)
            r_len = len(tr.response_ids)
            resp_hs.append(h_all[j, p_len - 1 : p_len - 1 + r_len])
            targets.extend(tr.response_ids)
            lens.append(r_len)
        cat_logits = lm_head(torch.cat(resp_hs, dim=0)).float()
        tgt_t = torch.tensor(targets, dtype=torch.long, device=device)
        flat_lp = -F.cross_entropy(cat_logits, tgt_t, reduction="none").detach()
        for idx, lp in zip(chunk_idx, torch.split(flat_lp, lens)):
            out_lps[idx] = lp
        del inp, attn, h_all, cat_logits, tgt_t, flat_lp
    return [x for x in out_lps if x is not None]


@torch.no_grad()
def rollout_groups_batched(
    model: Any,
    tokenizer: Any,
    base_envs: list[BalatroSkillEnv],
    group_size: int,
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    time_penalty_coef: float,
    device: str,
) -> tuple[list[list[EpisodeTrace]], int, float]:
    """Roll out len(base_envs) * group_size episodes in ONE batched generate loop."""
    model.eval()
    from src.balatro_text import render_state

    envs: list[BalatroSkillEnv] = []
    for be in base_envs:
        for _ in range(group_size):
            envs.append(be.clone())
    total_n = len(envs)
    obs_list = [render_state(e.game) for e in envs]
    traces: list[list[TurnRecord]] = [[] for _ in range(total_n)]
    ep_rewards = [0.0] * total_n

    total_comp_tokens = 0
    t_gen_sec = 0.0
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    while True:
        active = [i for i, e in enumerate(envs) if not e.done]
        if not active:
            break

        prompts = [format_chat_prompt(tokenizer, obs_list[i], enable_thinking) for i in active]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1280,
        ).to(device)
        in_len = enc["input_ids"].shape[1]

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=20,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        batch_gen_sec = time.perf_counter() - t0
        t_gen_sec += batch_gen_sec

        row_r_ids: list[list[int]] = []
        for row_idx in range(len(active)):
            raw_resp = out_ids[row_idx, in_len:].tolist()
            r_ids: list[int] = []
            for tid in raw_resp:
                r_ids.append(tid)
                if tid == eos_id or tid == pad_id:
                    break
            if not r_ids:
                r_ids = [eos_id]
            row_r_ids.append(r_ids)
        max_batch_r = max(1, max(len(x) for x in row_r_ids))

        for row_idx, env_idx in enumerate(active):
            attn = enc["attention_mask"][row_idx]
            p_ids = enc["input_ids"][row_idx][attn == 1].tolist()
            r_ids = row_r_ids[row_idx]
            total_comp_tokens += len(r_ids)
            turn_sec = batch_gen_sec * (len(r_ids) / max_batch_r)
            text = tokenizer.decode(r_ids, skip_special_tokens=True)

            step_out = envs[env_idx].step(text)
            obs_list[env_idx] = step_out.observation
            raw_r = step_out.reward
            if time_penalty_coef > 0.0 and raw_r > 0.0:
                speed_mult = max(0.75, 1.0 / (1.0 + time_penalty_coef * max(0.0, turn_sec - 0.5)))
                adj_step_r = raw_r * speed_mult
            else:
                adj_step_r = raw_r
            ep_rewards[env_idx] += adj_step_r
            traces[env_idx].append(
                TurnRecord(
                    prompt_ids=p_ids,
                    response_ids=r_ids,
                    step_reward=adj_step_r,
                    turn_sec=turn_sec,
                    format_ok=step_out.parse.format_ok,
                    legal_ok=step_out.parse.legal_ok,
                )
            )

    grouped: list[list[EpisodeTrace]] = []
    for g_idx in range(len(base_envs)):
        grp: list[EpisodeTrace] = []
        for j in range(group_size):
            i = g_idx * group_size + j
            info = envs[i]._episode_info()
            grp.append(
                EpisodeTrace(
                    turns=traces[i],
                    total_reward=ep_rewards[i],
                    blind_cleared=bool(info["blind_cleared"]),
                    blinds_beaten=int(info["blinds_beaten"]),
                    best_hand_log10=float(info["best_hand_log10"]),
                )
            )
        grouped.append(grp)
    return grouped, total_comp_tokens, t_gen_sec


def train(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cuda":
        cap_major = torch.cuda.get_device_capability()[0]
        dtype = torch.bfloat16 if (torch.cuda.is_bf16_supported() and cap_major >= 8) else torch.float16
    else:
        cap_major = 0
        dtype = torch.float32

    print(f"[{args.run_name}] Loading {args.model_id} on {device} ({dtype}, SM{cap_major})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_kernels = (os.name != "nt") and (cap_major >= 8) and (not args.no_kernels)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=dtype,
        device_map=None,
        trust_remote_code=True,
        use_kernels=use_kernels,
    ).to(device)

    def _merge_lora_chain(m: Any, lora_dir: str) -> Any:
        lp = Path(lora_dir)
        meta_p = lp / "base_meta.json"
        if meta_p.exists():
            parent_lora = json.loads(meta_p.read_text(encoding="utf-8-sig")).get("init_lora")
            if parent_lora:
                m = _merge_lora_chain(m, parent_lora)
        print(f"[{args.run_name}] Merging LoRA {lp} into base...", flush=True)
        return PeftModel.from_pretrained(m, str(lp)).merge_and_unload()

    if args.init_lora:
        base_model = _merge_lora_chain(base_model, args.init_lora)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.99),
        weight_decay=0.01,
    )

    shop_snaps: list[dict[str, Any]] = []
    if args.mode == "shop_gym":
        print("Harvesting 200 shop snapshots via Jackdaw smart_agent...", flush=True)
        shop_snaps = harvest_shop_snapshots(200, seed_start=50000)
        print(f"Harvested {len(shop_snaps)} shop snapshots.", flush=True)

    rng = random.Random(args.seed)
    best_clear_rate = -1.0

    for step in range(1, args.steps + 1):
        t_step0 = time.perf_counter()
        all_turn_samples: list[tuple[TurnRecord, float]] = []
        ep_rewards_all: list[float] = []
        ep_clears_all: list[int] = []
        ep_blinds_all: list[int] = []
        ep_log10_all: list[float] = []
        fmt_ok_n = 0
        legal_ok_n = 0
        total_turns_n = 0
        total_comp_tokens = 0
        total_gen_sec = 0.0

        # 1. Batched rollout phase: run all prompts_per_step * group_size in ONE generate loop!
        base_envs: list[BalatroSkillEnv] = []
        for _ in range(args.prompts_per_step):
            seed_i = rng.randint(1, 9_000_000)
            env = BalatroSkillEnv(
                mode=args.mode,
                max_turns=args.max_turns,
                invalid_action_mode=args.invalid_mode,
                illegal_penalty=args.illegal_penalty,
            )
            snap = rng.choice(shop_snaps) if shop_snaps else None
            env.reset(seed_i, snapshot_dict=snap)
            if not env.done:
                base_envs.append(env)

        if not base_envs:
            continue

        grouped_episodes, total_comp_tokens, total_gen_sec = rollout_groups_batched(
            model=model,
            tokenizer=tokenizer,
            base_envs=base_envs,
            group_size=args.group_size,
            enable_thinking=args.thinking,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=0.95,
            time_penalty_coef=args.time_penalty_coef,
            device=device,
        )

        for episodes in grouped_episodes:
            rewards = [ep.total_reward for ep in episodes]
            mean_r = statistics.mean(rewards)
            std_r = statistics.pstdev(rewards)

            # Group-level turn step rewards for fine-grained credit assignment
            all_step_rs = [tr.step_reward for ep in episodes for tr in ep.turns]
            mean_sr = statistics.mean(all_step_rs) if all_step_rs else 0.0
            std_sr = statistics.pstdev(all_step_rs) if len(all_step_rs) > 1 else 0.0

            for ep in episodes:
                ep_rewards_all.append(ep.total_reward)
                ep_clears_all.append(1 if ep.blind_cleared else 0)
                ep_blinds_all.append(ep.blinds_beaten)
                ep_log10_all.append(ep.best_hand_log10)

                # Group-normalized episode advantage
                ep_adv = (ep.total_reward - mean_r) / (std_r + 1e-4) if std_r > 1e-5 else 0.0
                for tr in ep.turns:
                    total_turns_n += 1
                    if tr.format_ok:
                        fmt_ok_n += 1
                    if tr.legal_ok:
                        legal_ok_n += 1
                    step_adv = (tr.step_reward - mean_sr) / (std_sr + 1e-4) if std_sr > 1e-5 else 0.0
                    turn_adv = 0.65 * ep_adv + 0.35 * step_adv
                    if not tr.legal_ok:
                        turn_adv -= 0.50
                    if not tr.format_ok:
                        turn_adv -= 0.25
                    all_turn_samples.append((tr, float(max(-3.0, min(3.0, turn_adv)))))

        if not all_turn_samples:
            continue

        # 2. Compute ref logprobs in memory-safe batches of 2 (on-policy 1-epoch GRPO: old_lp == new_lp.detach())
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            cached_ref_lp = compute_batch_ref_logprobs(
                model, all_turn_samples, tokenizer.pad_token_id, device, batch_size=2
            )

        if device == "cuda":
            torch.cuda.empty_cache()

        # 3. GRPO Surrogate + KL Update
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss_val = 0.0
        total_kl_val = 0.0
        n_samples = len(all_turn_samples)

        for idx, ((tr, adv), ref_lp) in enumerate(zip(all_turn_samples, cached_ref_lp)):
            new_lp = compute_response_logprobs(model, tr.prompt_ids, tr.response_ids, device)
            old_lp = new_lp.detach()
            ratio = torch.exp(new_lp - old_lp)
            adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
            pg_loss = -torch.min(surr1, surr2).mean()

            # Non-negative Schulman KL approximation: exp(ref - new) - (ref - new) - 1
            log_r = ref_lp - new_lp
            kl = (torch.exp(log_r) - log_r - 1.0).mean()

            loss = (pg_loss + args.kl_coef * kl) / n_samples
            loss.backward()
            total_loss_val += float(pg_loss.item()) / n_samples
            total_kl_val += float(kl.item()) / n_samples

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if device == "cuda":
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
            torch.cuda.empty_cache()
        else:
            vram_gb = 0.0

        step_sec = time.perf_counter() - t_step0
        clear_rate = sum(ep_clears_all) / max(1, len(ep_clears_all))
        fmt_rate = fmt_ok_n / max(1, total_turns_n)
        legal_rate = legal_ok_n / max(1, total_turns_n)
        tok_s = total_comp_tokens / max(1e-6, total_gen_sec)
        avg_tok = total_comp_tokens / max(1, total_turns_n)

        rec = {
            "step": step,
            "reward": statistics.mean(ep_rewards_all),
            "clear_rate": clear_rate,
            "mean_blinds": statistics.mean(ep_blinds_all),
            "mean_log10": statistics.mean(ep_log10_all),
            "format_ok_rate": fmt_rate,
            "legal_ok_rate": legal_rate,
            "tok_per_sec": tok_s,
            "avg_tokens_per_turn": avg_tok,
            "pg_loss": total_loss_val,
            "kl": total_kl_val,
            "vram_gb": vram_gb,
            "step_sec": step_sec,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        print(
            f"step {step:4d}/{args.steps} | r={rec['reward']:+.2f} | clr={100*clear_rate:5.1f}% "
            f"| fmt={100*fmt_rate:5.1f}% leg={100*legal_rate:5.1f}% "
            f"| tok/s={tok_s:5.1f} avgT={avg_tok:4.1f} "
            f"| loss={total_loss_val:+.4f} kl={total_kl_val:.4f} vram={vram_gb:.2f}G ({step_sec:.1f}s)",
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
            if clear_rate >= best_clear_rate:
                best_clear_rate = clear_rate
                best_ckpt = run_dir / "best_lora"
                model.save_pretrained(best_ckpt)
                tokenizer.save_pretrained(best_ckpt)
                if args.init_lora:
                    (best_ckpt / "base_meta.json").write_text(
                        json.dumps({"init_lora": str(Path(args.init_lora).resolve())}), encoding="utf-8"
                    )
            if args.drive_sync_dir:
                sync_dst = Path(args.drive_sync_dir) / args.run_name
                sync_dst.mkdir(parents=True, exist_ok=True)
                shutil.copytree(ckpt, sync_dst / "latest_lora", dirs_exist_ok=True)
                shutil.copy2(log_path, sync_dst / "train_log.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="qwen35_2b_blind_grpo_v1")
    ap.add_argument("--run-dir", type=str, default=None)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--init-lora", type=str, default=None)
    ap.add_argument("--mode", choices=["one_hand_gym", "blind_gym", "shop_gym", "full_run"], default="blind_gym")
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--invalid-mode", choices=["terminate", "fallback"], default="terminate")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--illegal-penalty", type=float, default=-0.5)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--time-penalty-coef", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--no-kernels", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.run_dir is None:
        args.run_dir = str(Path("runs") / args.run_name)
    train(args)


if __name__ == "__main__":
    main()
