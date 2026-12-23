"""High-LR Hybrid PRM-PPO + On-Policy DAgger trainer consuming Hydrogen-graded shop batches
+ Jackdaw-graded Joker ordering batches. Zero external thinking traces!
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.balatro_text import SYSTEM_PROMPT


def _build_prompt(tokenizer: Any, state: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": state}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _compute_response_lp(model: Any, p_ids: list[int], r_ids: list[int], device: str) -> torch.Tensor:
    inp = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(r_ids), :].float()
    tgt = torch.tensor(r_ids, dtype=torch.long, device=device)
    return F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def _batch_lps(model: Any, pairs: list[tuple[list[int], list[int]]], pad_id: int, device: str, bs: int = 8) -> list[torch.Tensor]:
    out_lps: list[torch.Tensor] = []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i : i + bs]
        seqs = [p + r for p, r in chunk]
        ml = max(len(s) for s in seqs)
        inps = [s + [pad_id] * (ml - len(s)) for s in seqs]
        msks = [[1] * len(s) + [0] * (ml - len(s)) for s in seqs]
        out = model(
            input_ids=torch.tensor(inps, dtype=torch.long, device=device),
            attention_mask=torch.tensor(msks, dtype=torch.long, device=device),
            use_cache=False,
        )
        for ri, (p, r) in enumerate(chunk):
            logits = out.logits[ri, len(p) - 1 : len(p) - 1 + len(r), :].float()
            tgt = torch.tensor(r, dtype=torch.long, device=device)
            out_lps.append(F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).detach())
        del out
    return out_lps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graded-json", type=str, required=True)
    ap.add_argument("--init-lora", type=str, required=True)
    ap.add_argument("--run-name", type=str, default="qwen35_2b_hydrogen_prm_v1")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--dagger-weight", type=float, default=0.0)
    ap.add_argument("--replay-data", type=str, default=None, help="Optional SFT JSONL for anti-forgetting replay anchor")
    ap.add_argument("--replay-samples", type=int, default=24)
    ap.add_argument("--replay-weight", type=float, default=0.25)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--drive-sync-dir", type=str, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = json.loads(Path(args.graded_json).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_id = tok.eos_token_id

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
        print(f"[Hydrogen-PRM] Merging LoRA {lp}...", flush=True)
        return PeftModel.from_pretrained(m, str(lp)).merge_and_unload()

    base = _merge_chain(base, args.init_lora)
    model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # Build GRPO (prompt, response, adv) samples from Hydrogen-graded shops + Jackdaw-graded orderings
    grpo_samples: list[tuple[list[int], list[int], float]] = []
    dagger_samples: list[tuple[list[int], list[int]]] = []

    for item in data.get("shop_items", []):
        p_ids = tok.encode(_build_prompt(tok, item["state"]), add_special_tokens=False)
        cands = item.get("candidates", [])
        scores = [float(c.get("score", 0.0)) for c in cands]
        if len(scores) >= 2:
            m = sum(scores) / len(scores)
            sd = (sum((s - m) ** 2 for s in scores) / len(scores)) ** 0.5
            if sd > 1e-3:
                for c, sc in zip(cands, scores):
                    r_ids = tok.encode(c["raw"], add_special_tokens=False)
                    if eos_id is not None and (not r_ids or r_ids[-1] != eos_id):
                        r_ids.append(eos_id)
                    if r_ids:
                        grpo_samples.append((p_ids, r_ids, max(-3.0, min(3.0, (sc - m) / (sd + 1e-6)))))

        # On-policy DAgger target action (zero external thinking!) if Hydrogen flagged a better action
        best_act = item.get("best_action")
        if best_act and max(scores or [0.0]) < 0.8:
            comp = f"<think>\nEvaluate shop/pack value and economy carefully; pick the highest-impact move.\n</think>\n<tool_call>\n{json.dumps(best_act)}\n</tool_call>"
            r_ids = tok.encode(comp, add_special_tokens=False)
            if eos_id is not None:
                r_ids.append(eos_id)
            dagger_samples.append((p_ids, r_ids))

    for item in data.get("order_items", []):
        p_ids = tok.encode(_build_prompt(tok, item["state"]), add_special_tokens=False)
        cands = item.get("candidates", [])
        scores = [float(c.get("reward", 0.0)) for c in cands]
        if len(scores) >= 2:
            m = sum(scores) / len(scores)
            sd = (sum((s - m) ** 2 for s in scores) / len(scores)) ** 0.5
            if sd > 1e-3:
                for c, sc in zip(cands, scores):
                    r_ids = tok.encode(c["raw"], add_special_tokens=False)
                    if eos_id is not None and (not r_ids or r_ids[-1] != eos_id):
                        r_ids.append(eos_id)
                    if r_ids:
                        grpo_samples.append((p_ids, r_ids, max(-3.0, min(3.0, (sc - m) / (sd + 1e-6)))))
        if item.get("target_tool") and max(scores or [0.0]) < 0.9:
            comp = f"<think>\nOrder Jokers as +Chips -> +Mult -> xMult so xMult multiplies after +Mult.\n</think>\n<tool_call>\n{item['target_tool']}\n</tool_call>"
            r_ids = tok.encode(comp, add_special_tokens=False)
            if eos_id is not None:
                r_ids.append(eos_id)
            dagger_samples.append((p_ids, r_ids))

    # Build anti-forgetting replay anchor from champion's multi-phase Ante 1-8 distribution
    replay_samples: list[tuple[list[int], list[int]]] = []
    if args.replay_data and args.replay_samples > 0 and Path(args.replay_data).exists():
        import random as _rnd
        r_rows = [json.loads(l) for l in Path(args.replay_data).read_text(encoding="utf-8").splitlines() if l.strip()]
        _rnd.Random(42).shuffle(r_rows)
        for rr in r_rows[: args.replay_samples]:
            rp_ids = tok.encode(_build_prompt(tok, rr["state"]), add_special_tokens=False)
            rc_ids = tok.encode(rr["completion"], add_special_tokens=False)
            if eos_id is not None and (not rc_ids or rc_ids[-1] != eos_id):
                rc_ids.append(eos_id)
            if rc_ids:
                replay_samples.append((rp_ids, rc_ids))

    print(f"[Hydrogen-PRM] Built {len(grpo_samples)} PRM-GRPO turns + {len(dagger_samples)} DAgger turns + {len(replay_samples)} replay anchors!", flush=True)
    if not grpo_samples and not dagger_samples:
        print("No trainable samples found!")
        return

    model.eval()
    pairs = [(p, r) for p, r, _ in grpo_samples]
    with torch.no_grad(), model.disable_adapter():
        ref_lps = _batch_lps(model, pairs, tok.pad_token_id, device, bs=8) if pairs else []
    with torch.no_grad():
        old_lps = _batch_lps(model, pairs, tok.pad_token_id, device, bs=8) if pairs else []

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    model.train()

    for ep in range(1, args.ppo_epochs + 1):
        opt.zero_grad(set_to_none=True)
        tot_pg, tot_kl, tot_dag = 0.0, 0.0, 0.0
        n_g = max(1, len(grpo_samples))
        for (p_ids, r_ids, adv), ref_lp, old_lp in zip(grpo_samples, ref_lps, old_lps):
            new_lp = _compute_response_lp(model, p_ids, r_ids, device)
            ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
            adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
            pg = -torch.min(ratio * adv_t, torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t).mean()
            lr_d = ref_lp - new_lp
            kl = (torch.exp(lr_d) - lr_d - 1.0).mean()
            ((pg + args.kl_coef * kl) / n_g).backward()
            tot_pg += float(pg.item()) / n_g
            tot_kl += float(kl.item()) / n_g

        if dagger_samples and args.dagger_weight > 0.0:
            n_d = len(dagger_samples)
            for p_ids, r_ids in dagger_samples:
                lp = _compute_response_lp(model, p_ids, r_ids, device)
                nll = -lp.mean()
                ((args.dagger_weight * nll) / n_d).backward()
                tot_dag += float(nll.item()) / n_d

        tot_rep = 0.0
        if replay_samples and args.replay_weight > 0.0:
            n_r = len(replay_samples)
            for p_ids, r_ids in replay_samples:
                lp = _compute_response_lp(model, p_ids, r_ids, device)
                nll = -lp.mean()
                ((args.replay_weight * nll) / n_r).backward()
                tot_rep += float(nll.item()) / n_r

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"  [Hydrogen-PRM] ep {ep}/{args.ppo_epochs} | pg={tot_pg:+.4f} kl={tot_kl:.4f} dag={tot_dag:.4f} rep={tot_rep:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    run_dir = Path("runs") / args.run_name
    ckpt = run_dir / "latest_lora"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    (ckpt / "base_meta.json").write_text(json.dumps({"init_lora": str(Path(args.init_lora).resolve())}), encoding="utf-8")
    if args.drive_sync_dir:
        dst = Path(args.drive_sync_dir) / args.run_name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ckpt, dst / "latest_lora", dirs_exist_ok=True)
    print(f"[Hydrogen-PRM] Saved updated LoRA to {ckpt} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
