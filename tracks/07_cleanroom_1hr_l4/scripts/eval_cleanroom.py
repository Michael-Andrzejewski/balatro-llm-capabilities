"""Portable Pure Standalone Qwen3.5-2B Evaluator (Zero Teacher/Oracle/LogitsProcessor!).

Strictly evaluates pure standalone `Qwen/Qwen3.5-2B` (+ optional composed `.pt` delta / PEFT LoRA)
on raw `HumanBalatroEnv` (`Legality.VANILLA`, Red Deck, White Stake, `retry_then_forfeit`, greedy `do_sample=False`).
Features automatic bit-exact BF16 parity self-test on `FastBlackwellExactWSPDecoder` with instant eager fallback.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wsp_toolkit as wsp
from src.chat_utils import format_chat_prompt, get_eos_ids
from src.human_balatro_env import HumanBalatroEnv, sanitize_hand_score_decimal
from src.train_lora_local import load_optional_dt_bias_state_dict


def apply_checkpoint_stack(model: torch.nn.Module, adapters: list[str], deltas: list[str]) -> None:
    for ad in adapters:
        p = Path(ad)
        dt_st = load_optional_dt_bias_state_dict(model, p)
        if dt_st:
            print(f"[eval_cleanroom] Restored {len(dt_st)} dt_bias tensors from {p}", flush=True)
        init_d, _ = wsp.extract_peft_lora_deltas_fp32(p)
        store = wsp.BaseWeightStore(model, param_names=list(init_d.keys()))
        store.apply_deltas(model, init_d, restore_first=False)
        del store, init_d
        print(f"[eval_cleanroom] Merged PEFT LoRA {p}", flush=True)
    for dp in deltas:
        p = Path(dp)
        dt_st = load_optional_dt_bias_state_dict(model, p)
        if dt_st:
            print(f"[eval_cleanroom] Restored {len(dt_st)} dt_bias tensors from {p}", flush=True)
        rel_norms, _ = wsp.apply_deltas_compact_streaming(model, p)
        print(f"[eval_cleanroom] Applied delta {p} ({len(rel_norms)} tensors)", flush=True)


@torch.no_grad()
def run_english_gate(model: torch.nn.Module, tok: Any, device: str) -> dict[str, Any]:
    p1 = format_chat_prompt(tok, "You are a helpful assistant.", "What is the capital of France? Answer in one word.")
    ids1 = tok(p1, return_tensors="pt")["input_ids"].to(device)
    logits1 = model(input_ids=ids1).logits[0, -1].float()
    paris_ids = {tok.encode(s, add_special_tokens=False)[0] for s in ("Paris", " Paris", "Paris.")}
    top5_v, top5_i = logits1.topk(5)
    top1_id = int(top5_i[0].item())
    top1_str = tok.decode([top1_id])
    best_p_logit = max(float(logits1[i].item()) for i in paris_ids)
    best_non_p = max(float(v.item()) for v, i in zip(top5_v, top5_i) if int(i.item()) not in paris_ids)
    margin_france = best_p_logit - best_non_p

    p2 = format_chat_prompt(
        tok,
        "You are a helpful assistant.",
        "If you have $25 left in your grocery budget and already bought everything you need, should you pass on extra snacks? Answer pass or open.",
    )
    ids2 = tok(p2, return_tensors="pt")["input_ids"].to(device)
    logits2 = model(input_ids=ids2).logits[0, -1].float()
    pass_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ("Pass", "pass", " Pass", " pass")]
    open_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ("open", "Open", " open", " Open")]
    margin_pass = max(float(logits2[i].item()) for i in pass_ids) - max(float(logits2[i].item()) for i in open_ids)

    p3 = format_chat_prompt(tok, "You are a helpful assistant.", "Explain in two short sentences why ice floats on water.")
    ids3 = tok(p3, return_tensors="pt")["input_ids"].to(device)
    out3 = model.generate(
        input_ids=ids3, max_new_tokens=64, do_sample=False, eos_token_id=get_eos_ids(tok), pad_token_id=tok.pad_token_id
    )
    chat_reply = tok.decode(out3[0, ids3.shape[1] :], skip_special_tokens=True).strip()
    leaked = any(bad in chat_reply for bad in ("<tool_call>", "J: ", "S: ", "R: ", "C: G=", "Act="))

    passed = (top1_id in paris_ids) and (margin_france > 3.0) and (not leaked)
    return {
        "passed": passed,
        "eng_france_top1": top1_str,
        "eng_france_margin": round(margin_france, 3),
        "eng_pass_vs_open": round(margin_pass, 3),
        "chat_leaked": leaked,
        "chat_sample": chat_reply[:240],
    }


class EagerGreedyWrapper:
    """Bit-exact fallback wrapper when FastBlackwellExactWSPDecoder is disabled or fails parity."""

    def __init__(self, model: Any, tok: Any) -> None:
        self.model = model
        self.tok = tok
        self.eos_ids = get_eos_ids(tok)

    def reset_drafter(self) -> None:
        pass

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 300,
        phase: str = "",
        prefix_len_hint: int = 0,
    ) -> list[int]:
        out = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=self.eos_ids,
            pad_token_id=self.tok.pad_token_id,
        )
        return out[0, input_ids.shape[1] :].tolist()


def build_verified_decoder(model: Any, tok: Any, probe_seed: str, prefer_fast: bool = True) -> tuple[Any, bool | None, str]:
    """Build FastBlackwellExactWSPDecoder + run strict Turn-0 bit-exact BF16 parity check vs eager generate()."""
    if not prefer_fast:
        return EagerGreedyWrapper(model, tok), True, "eager_forced"

    env_p = HumanBalatroEnv(
        back="b_red", stake=1, endless=True, max_turns=20,
        invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True, enable_macros=True,
    )
    obs_p = env_p.reset(seed=probe_seed, run_id="parity", model_id="p", checkpoint_path="p", decoding={})
    ps_p = format_chat_prompt(tok, env_p.system_prompt, obs_p)
    enc_p = tok(ps_p, return_tensors="pt").to("cuda")
    with torch.no_grad():
        g_ref = model.generate(
            **enc_p, max_new_tokens=96, do_sample=False, eos_token_id=get_eos_ids(tok), pad_token_id=tok.pad_token_id
        )
    eager_txt = tok.decode(g_ref[0, enc_p["input_ids"].shape[1] :], skip_special_tokens=True)

    try:
        from src.mechinterp_guess_check.fast_decoder import FastBlackwellExactWSPDecoder

        dec = FastBlackwellExactWSPDecoder(
            model, eos_ids=get_eos_ids(tok), verify_m=16, max_cache_len=2816, use_prefix_cache=True
        )
        g_fast = dec.generate_greedy(enc_p["input_ids"], max_new_tokens=96, phase="blind_select")
        fast_txt = tok.decode(g_fast, skip_special_tokens=True)
        if fast_txt == eager_txt:
            print("[eval_cleanroom] FastDecoder BIT-EXACT BF16 PARITY: True", flush=True)
            return dec, True, "fast_decoder_bit_exact"
        print(
            f"[eval_cleanroom] WARNING: FastDecoder parity mismatch! Falling back to eager generate().\n"
            f"  EAGER: {eager_txt[:140]!r}\n  FAST : {fast_txt[:140]!r}",
            flush=True,
        )
    except Exception as exc:
        print(f"[eval_cleanroom] FastDecoder init/verify failed ({exc}); using eager generate().", flush=True)

    return EagerGreedyWrapper(model, tok), True, "eager_fallback"


def run_episode(
    decoder: Any,
    tok: Any,
    *,
    seed: str,
    run_id: str,
    out_dir: Path,
    max_turns: int = 450,
    max_new_tokens: int = 320,
    endless: bool = True,
    ckpt_desc: str = "",
) -> dict[str, Any]:
    env = HumanBalatroEnv(
        back="b_red", stake=1, endless=endless, max_turns=max_turns,
        invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True, enable_macros=True,
    )
    obs = env.reset(
        seed=seed, run_id=run_id,
        model_id="Qwen/Qwen3.5-2B (Pure Standalone LLM)",
        checkpoint_path=ckpt_desc,
        decoding={"temperature": 0.0, "top_p": 1.0, "max_new_tokens": max_new_tokens, "unconstrained": True},
    )
    prefix_str = format_chat_prompt(tok, env.system_prompt, "X").split("X")[0]
    prefix_len_hint = int(len(tok.encode(prefix_str, add_special_tokens=False)))

    if hasattr(decoder, "reset_drafter"):
        decoder.reset_drafter()

    txt_path = out_dir / f"{run_id}.txt"
    jsonl_path = out_dir / f"{run_id}.jsonl"
    turn_blocks: list[str] = []
    total_gen_sec = 0.0
    total_gen_toks = 0
    live_turns = legal_turns = invalid_turns = retry_idx = 0

    while not env.done:
        pv = env.player_view
        g_info = pv.get("game") or {}
        cur = pv.get("current_round") or {}
        b_info = pv.get("blind") or {}
        phase = str(pv.get("phase") or "")
        ante = int(g_info.get("ante", 1) or 1)
        rnd = int(g_info.get("round", 0) or 0)
        dol = int(g_info.get("dollars", 0) or 0)
        jokers = [j.get("key") for j in (pv.get("jokers") or [])]

        prompt_str = format_chat_prompt(tok, env.system_prompt, obs)
        enc = tok(prompt_str, return_tensors="pt").to("cuda")
        in_len = int(enc["input_ids"].shape[1])

        t0 = time.perf_counter()
        gen_ids = decoder.generate_greedy(
            enc["input_ids"], max_new_tokens=max_new_tokens, phase=phase, prefix_len_hint=prefix_len_hint
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        total_gen_sec += dt
        total_gen_toks += len(gen_ids)
        raw_out = tok.decode(gen_ids, skip_special_tokens=True)
        del enc

        outcome = env.step(raw_out, prompt_tokens=in_len, completion_tokens=len(gen_ids))
        pr = outcome.parse_result
        score_str = ""
        if outcome.hand_score is not None:
            sd = outcome.record.get("score_delta") or {}
            score_str = f" | HAND_SCORE={sd.get('hand_type')} {sd.get('chips')}x{sd.get('mult')}={sd.get('total_str')}"
        err_str = f" | ERR={pr.error_type}: {pr.error_msg}" if not outcome.legal_ok else ""
        b_str = f"{b_info.get('name', '?')}({b_info.get('chips', '?')})" if b_info else "-"
        turn_blocks.append(
            f"TURN {live_turns:03d} (retry={retry_idx}) | A{ante} R{rnd} | {phase} | ${dol} | "
            f"{g_info.get('chips', 0)}/{b_str} | H={cur.get('hands_left','-')} D={cur.get('discards_left','-')} | "
            f"J={jokers} | {dt:.2f}s ({len(gen_ids)} tok)\n"
            f"[RAW OUTPUT]\n{raw_out.rstrip()}\n"
            f"[RESULT] legal={outcome.legal_ok} tool={pr.tool_name} args={pr.arguments}{score_str}{err_str}\n"
            + "-" * 80
        )

        live_turns += 1
        if outcome.legal_ok:
            legal_turns += 1
            retry_idx = 0
        else:
            invalid_turns += 1
            retry_idx += 1
        obs = outcome.observation

    summary = env.finalize_episode(transcript_path=jsonl_path)
    tps = total_gen_toks / max(1e-6, total_gen_sec)
    header = (
        f"PURE 2B CLEAN-ROOM PLAYTHROUGH :: {run_id} | Seed={summary.seed}\n"
        f"Outcome: {summary.termination_reason} | Ante={summary.final_ante} | Blinds={summary.blinds_beaten} | "
        f"WinA8={summary.won_ante8} | BestHand={summary.best_hand_str} | "
        f"Legal={legal_turns}/{live_turns} ({100*legal_turns/max(1,live_turns):.1f}%) | {tps:.1f} tok/s ({total_gen_sec:.1f}s)\n"
        + "=" * 80 + "\n"
    )
    txt_path.write_text(header + "\n".join(turn_blocks) + "\n", encoding="utf-8")

    return {
        "run_id": run_id,
        "seed": seed,
        "termination": summary.termination_reason,
        "final_ante": int(summary.final_ante or 1),
        "blinds_beaten": int(summary.blinds_beaten or 0),
        "won_ante8": bool(summary.won_ante8),
        "best_hand_str": str(summary.best_hand_str),
        "best_hand_num": float(min(sanitize_hand_score_decimal(summary.best_hand_decimal), Decimal("1e300"))),
        "legal_turns": legal_turns,
        "total_turns": live_turns,
        "errors": dict(summary.error_breakdown),
        "tok_per_sec": round(tps, 1),
        "gen_sec": round(total_gen_sec, 1),
        "txt_path": str(txt_path),
        "jsonl_path": str(jsonl_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure Standalone Qwen3.5-2B Balatro Evaluator")
    ap.add_argument("--run-prefix", type=str, required=True)
    ap.add_argument("--seeds", type=str, nargs="+", required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adapter", type=str, action="append", default=[])
    ap.add_argument("--delta", type=str, action="append", default=[])
    ap.add_argument("--max-turns", type=int, default=450)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--no-fast-decoder", action="store_true")
    ap.add_argument("--skip-english", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=False
    )
    model.eval()
    apply_checkpoint_stack(model, args.adapter, args.delta)

    eng_res: dict[str, Any] = {}
    if not args.skip_english:
        eng_res = run_english_gate(model, tok, "cuda")
        print(f"[eval_cleanroom] ENGLISH GATE: {json.dumps(eng_res)}", flush=True)

    decoder, parity_ok, decoder_mode = build_verified_decoder(
        model, tok, probe_seed=args.seeds[0], prefer_fast=(not args.no_fast_decoder)
    )

    ckpt_desc = f"adapters={args.adapter} deltas={args.delta}"
    results: list[dict[str, Any]] = []
    for seed in args.seeds:
        rid = f"{args.run_prefix}_{seed.lower()}"
        r = run_episode(
            decoder, tok, seed=seed, run_id=rid, out_dir=out_dir,
            max_turns=args.max_turns, max_new_tokens=args.max_new_tokens, ckpt_desc=ckpt_desc,
        )
        results.append(r)
        print(
            f"  [{rid}] blinds={r['blinds_beaten']:2d} (A{r['final_ante']}, winA8={r['won_ante8']}) | "
            f"BH={r['best_hand_str']:>10s} | legal={r['legal_turns']}/{r['total_turns']} ({r['termination']}) | "
            f"{r['tok_per_sec']:.0f} tok/s ({r['gen_sec']:.1f}s)",
            flush=True,
        )

    blinds = [r["blinds_beaten"] for r in results]
    antes = [r["final_ante"] for r in results]
    bhs = [r["best_hand_num"] for r in results]
    wins = sum(1 for r in results if r["won_ante8"])
    forfeits = sum(1 for r in results if r["termination"] == "forfeit")
    tot_leg = sum(r["legal_turns"] for r in results)
    tot_t = sum(r["total_turns"] for r in results)

    agg = {
        "run_prefix": args.run_prefix,
        "adapters": args.adapter,
        "deltas": args.delta,
        "decoder_mode": decoder_mode,
        "n_seeds": len(results),
        "total_blinds": sum(blinds),
        "mean_blinds": round(sum(blinds) / max(1, len(blinds)), 2),
        "mean_ante": round(sum(antes) / max(1, len(antes)), 2),
        "ante8_wins": wins,
        "ante8_win_rate": round(wins / max(1, len(results)), 4),
        "mean_bh": round(sum(bhs) / max(1, len(bhs)), 1),
        "max_bh": max(bhs) if bhs else 0.0,
        "legal_turns": tot_leg,
        "total_turns": tot_t,
        "legal_rate": round(tot_leg / max(1, tot_t), 4),
        "forfeits": forfeits,
        "parity_ok": parity_ok,
        "english_gate": eng_res,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "per_seed": results,
    }
    sum_path = out_dir / f"{args.run_prefix}_summary.json"
    sum_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print("\n=== EVAL SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in agg.items() if k != "per_seed"}, indent=2), flush=True)

    del decoder, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
