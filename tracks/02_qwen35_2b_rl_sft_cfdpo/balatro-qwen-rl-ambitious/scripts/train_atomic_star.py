"""Atomic Capability Gym + Guided Self-CoT (STaR / Atomic GRPO) for Qwen3.5-2B on Balatro.

Zero external thinking traces: takes pure (state, target_tool_json, atom_type) scenarios
and puts Qwen3.5-2B itself into each atom one at a time, sampling K=4 of Qwen's OWN
<think> + <tool_call> rollouts per scenario and reinforcing the reasoning paths that
land on the winning action.

Atoms:
  1. hand_play  : Optimal 1-5 card hand play (Selecting Hand -> play_hand)
  2. discard    : Smart discard / outs selection (Selecting Hand -> discard)
  3. shop       : Economy ($25 interest), Joker buy/swap, booster, reroll
  4. pack_cons  : Pack picking, consumables, Joker reordering
  5. boss       : Boss Blind tactical turns
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.balatro_text import SYSTEM_PROMPT

_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def extract_tool_obj(text: str) -> dict[str, Any] | None:
    m = _TOOL_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
        if isinstance(obj, dict) and "name" in obj:
            return obj
    except Exception:
        pass
    return None


def classify_atom(state: str, tool_obj: dict[str, Any], phase: str) -> str:
    name = str(tool_obj.get("name", ""))
    if "Boss:" in state and phase == "selecting_hand" and ("Boss Blind" in state or "The " in state.split("\n")[0]):
        return "boss"
    if name == "play_hand":
        return "hand_play"
    if name == "discard":
        return "discard"
    if phase == "shop" and name in ("buy_card", "buy_and_use", "open_booster", "redeem_voucher", "reroll", "next_round", "sell_card"):
        return "shop"
    if name in ("pick_pack", "skip_pack", "use_consumable", "swap_joker"):
        return "pack_cons"
    return "shop" if phase == "shop" else "hand_play"


def score_atomic_action(pred_obj: dict[str, Any] | None, target_obj: dict[str, Any]) -> float:
    """Dense 1-step atomic reward comparing Qwen's predicted tool call to the winning target action."""
    if pred_obj is None:
        return -0.5
    p_name = str(pred_obj.get("name", ""))
    t_name = str(target_obj.get("name", ""))
    p_args = pred_obj.get("arguments") or {}
    t_args = target_obj.get("arguments") or {}

    if p_name == t_name and p_args == t_args:
        return 1.0

    # Partial credit for card-set overlap on play_hand / discard
    if p_name == t_name and p_name in ("play_hand", "discard"):
        p_set = set(p_args.get("cards") or [])
        t_set = set(t_args.get("cards") or [])
        if p_set == t_set:
            return 1.0
        if p_set and t_set:
            jacc = len(p_set & t_set) / len(p_set | t_set)
            return round(-0.1 + 0.8 * jacc, 4)

    # Same strategic action type (e.g., buy_card / pick_pack with different index)
    if p_name == t_name:
        return 0.25

    return -0.15


def build_prompt_str(tokenizer: Any, state: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": state},
    ]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def compute_response_logprobs(
    model: Any, prompt_ids: list[int], response_ids: list[int], device: str
) -> torch.Tensor:
    full = prompt_ids + response_ids
    inp = torch.tensor([full], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    p_len = len(prompt_ids)
    r_len = len(response_ids)
    logits = out.logits[0, p_len - 1 : p_len - 1 + r_len, :].float()
    target = torch.tensor(response_ids, dtype=torch.long, device=device)
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def compute_batch_logprobs(
    model: Any,
    items: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: str,
    batch_size: int = 8,
) -> list[torch.Tensor]:
    results: list[torch.Tensor] = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        seqs = [p + r for p, r in chunk]
        max_l = max(len(s) for s in seqs)
        inp_rows, mask_rows = [], []
        for s in seqs:
            pad_n = max_l - len(s)
            inp_rows.append(s + [pad_id] * pad_n)
            mask_rows.append([1] * len(s) + [0] * pad_n)
        inp = torch.tensor(inp_rows, dtype=torch.long, device=device)
        mask = torch.tensor(mask_rows, dtype=torch.long, device=device)
        out = model(input_ids=inp, attention_mask=mask, use_cache=False)
        for row_idx, (p_ids, r_ids) in enumerate(chunk):
            p_len, r_len = len(p_ids), len(r_ids)
            logits = out.logits[row_idx, p_len - 1 : p_len - 1 + r_len, :].float()
            target = torch.tensor(r_ids, dtype=torch.long, device=device)
            lp = F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            results.append(lp.detach())
        del out, inp, mask
    return results


def train_atomic(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]

    # Strip all external <think> — keep ONLY (state, target_tool_obj, atom_type)
    by_atom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        t_obj = extract_tool_obj(r["completion"])
        if not t_obj:
            continue
        atom = classify_atom(r["state"], t_obj, r.get("phase", ""))
        by_atom[atom].append({"state": r["state"], "target": t_obj, "atom": atom})

    atom_order = [a.strip() for a in args.atoms.split(",") if a.strip() and by_atom.get(a.strip())]
    print("[Atomic-STaR] Pure non-thinking scenario counts:", {k: len(v) for k, v in by_atom.items()}, flush=True)
    print("[Atomic-STaR] Curriculum order:", atom_order, flush=True)

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "atomic_log.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=dtype, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)

    def _merge_chain(m: Any, ldir: str) -> Any:
        lp = Path(ldir)
        mp = lp / "base_meta.json"
        if mp.exists():
            parent = json.loads(mp.read_text(encoding="utf-8-sig")).get("init_lora")
            if parent:
                m = _merge_chain(m, parent)
        print(f"[Atomic-STaR] Merging LoRA {lp}...", flush=True)
        return PeftModel.from_pretrained(m, str(lp)).merge_and_unload()

    if args.init_lora:
        base = _merge_chain(base, args.init_lora)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01
    )

    total_steps = args.steps_per_atom * len(atom_order)
    global_step = 0

    for atom in atom_order:
        pool = by_atom[atom]
        print(f"\n=== ATOM CURRICULUM: {atom} ({len(pool)} scenarios, {args.steps_per_atom} steps) ===", flush=True)
        for _ in range(args.steps_per_atom):
            global_step += 1
            t0 = time.perf_counter()
            batch_scens = rng.sample(pool, min(args.prompts_per_step, len(pool)))
            prompt_strs = [build_prompt_str(tokenizer, s["state"]) for s in batch_scens]

            # Expand by group_size K for parallel generation (e.g. 8 prompts x 4 = 32 parallel Qwens!)
            exp_prompts = [p for p in prompt_strs for _ in range(args.group_size)]
            enc = tokenizer(exp_prompts, return_tensors="pt", padding=True, truncation=True, max_length=900).to(device)
            in_len = enc["input_ids"].shape[1]

            model.eval()
            tg0 = time.perf_counter()
            with torch.no_grad():
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            gen_sec = time.perf_counter() - tg0

            eos_id = tokenizer.eos_token_id
            pad_id = tokenizer.pad_token_id
            samples: list[tuple[list[int], list[int], float]] = []
            exact_hits, fmt_hits, tot_toks = 0, 0, 0
            all_rews: list[float] = []

            for bi, scen in enumerate(batch_scens):
                grp_rews = []
                grp_items = []
                p_ids = tokenizer.encode(prompt_strs[bi], add_special_tokens=False)
                for gi in range(args.group_size):
                    row_idx = bi * args.group_size + gi
                    r_ids_raw = gen_out[row_idx, in_len:].tolist()
                    r_ids = []
                    for tid in r_ids_raw:
                        if tid == pad_id:
                            break
                        r_ids.append(tid)
                        if tid == eos_id:
                            break
                    if not r_ids:
                        continue
                    tot_toks += len(r_ids)
                    txt = tokenizer.decode(r_ids, skip_special_tokens=True)
                    pred_obj = extract_tool_obj(txt)
                    if pred_obj is not None:
                        fmt_hits += 1
                    rew = score_atomic_action(pred_obj, scen["target"])
                    if rew >= 0.99:
                        exact_hits += 1
                    grp_rews.append(rew)
                    all_rews.append(rew)
                    grp_items.append((p_ids, r_ids, rew))

                if len(grp_rews) >= 2:
                    mean_r = sum(grp_rews) / len(grp_rews)
                    std_r = (sum((x - mean_r) ** 2 for x in grp_rews) / len(grp_rews)) ** 0.5
                    if std_r > 1e-4:
                        for p_ids, r_ids, rew in grp_items:
                            adv = max(-3.0, min(3.0, (rew - mean_r) / (std_r + 1e-6)))
                            samples.append((p_ids, r_ids, adv))

            del gen_out, enc
            if not samples:
                continue

            # Batched ref + old logprobs
            pr_pairs = [(p, r) for p, r, _ in samples]
            with torch.no_grad(), model.disable_adapter():
                ref_lps = compute_batch_logprobs(model, pr_pairs, pad_id, device, batch_size=args.ref_batch_size)
            with torch.no_grad():
                old_lps = compute_batch_logprobs(model, pr_pairs, pad_id, device, batch_size=args.ref_batch_size)

            model.train()
            n_s = len(samples)
            tot_loss, tot_kl = 0.0, 0.0
            for _pe in range(args.ppo_epochs):
                optimizer.zero_grad(set_to_none=True)
                ep_loss, ep_kl = 0.0, 0.0
                for (p_ids, r_ids, adv), ref_lp, old_lp in zip(samples, ref_lps, old_lps):
                    new_lp = compute_response_logprobs(model, p_ids, r_ids, device)
                    ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                    adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
                    pg_loss = -torch.min(
                        ratio * adv_t, torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
                    ).mean()
                    log_r = ref_lp - new_lp
                    kl = (torch.exp(log_r) - log_r - 1.0).mean()
                    ((pg_loss + args.kl_coef * kl) / n_s).backward()
                    ep_loss += float(pg_loss.item()) / n_s
                    ep_kl += float(kl.item()) / n_s
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                tot_loss, tot_kl = ep_loss, ep_kl

            vram = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0
            dt = time.perf_counter() - t0
            tot_roll = len(batch_scens) * args.group_size
            exact_pct = 100.0 * exact_hits / max(1, tot_roll)
            fmt_pct = 100.0 * fmt_hits / max(1, tot_roll)
            mean_rew = sum(all_rews) / max(1, len(all_rews))
            tps = tot_toks / max(1e-6, gen_sec)
            rec = {
                "step": global_step,
                "atom": atom,
                "exact_pct": exact_pct,
                "fmt_pct": fmt_pct,
                "mean_rew": mean_rew,
                "n_train": n_s,
                "tok_s": tps,
                "loss": tot_loss,
                "kl": tot_kl,
                "vram": vram,
                "sec": dt,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"step {global_step:3d}/{total_steps} [{atom:9s}] | exact={exact_pct:5.1f}% fmt={fmt_pct:5.1f}% "
                f"rew={mean_rew:+.3f} | n={n_s:2d} | tok/s={tps:5.1f} | kl={tot_kl:.4f} vram={vram:.2f}G ({dt:.1f}s)",
                flush=True,
            )

            if global_step % args.save_every == 0 or global_step == total_steps:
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
                    shutil.copy2(log_path, dst / "atomic_log.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="qwen35_2b_atomic_star_v1")
    ap.add_argument("--run-dir", type=str, default=None)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--init-lora", type=str, default=None)
    ap.add_argument("--data", type=str, default="data/ambition_win_10k.jsonl")
    ap.add_argument("--atoms", type=str, default="hand_play,discard,shop,pack_cons,boss")
    ap.add_argument("--steps-per-atom", type=int, default=12)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--ref-batch-size", type=int, default=8)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.03)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--save-every", type=int, default=12)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.run_dir is None:
        args.run_dir = str(Path("runs") / args.run_name)
    train_atomic(args)


if __name__ == "__main__":
    main()
