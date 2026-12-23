"""Cycle 118 (136): Diagnostic High-Retry BENCHMRK Run (Pure Greedy do_sample=False, Zero Env Edits!).

Clearly scoped diagnostic experiment requested by [AUTHOR]:
  - Uses untouched `HumanBalatroEnv` with `max_consecutive_errors=10, max_total_errors=100`.
  - Uses pure greedy `do_sample=False` via the warm Worker v8e (`generate_batch`, B=1, max_new_tokens=1536).
  - On retries >= 2 at the same state, appends cumulative rejected-attempt history to the prompt
    so greedy decoding sees fresh feedback instead of deterministically repeating the same illegal move.
  - Reports BOTH:
      (1) Canonical `retry_then_forfeit` (3 consecutive / 20 total errors) cutoff point, AND
      (2) Extended-retry diagnostic ceiling (how far our Ante-3 champion climbs without forfeit!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.call_worker import call
from src.human_balatro_env import HumanBalatroEnv

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
EP_DIR = Path("/content/wsp_work/episodes")


def run_retry_diag(
    edit_pts: list[str],
    seed: str = "BENCHMRK",
    run_id: str = "c118_retry_diag_benchmrk",
    max_consecutive_errors: int = 10,
    max_total_errors: int = 100,
    max_turns: int = 350,
    max_new_tokens: int = 1536,
) -> dict[str, Any]:
    EP_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = EP_DIR / f"{run_id}.jsonl"
    txt_path = EP_DIR / f"{run_id}.txt"

    env = HumanBalatroEnv(
        back="b_red",
        stake=1,
        endless=True,
        max_turns=max_turns,
        invalid_action_mode="retry_then_forfeit",
        max_consecutive_errors=max_consecutive_errors,
        max_total_errors=max_total_errors,
        auto_advance_cashout=True,
        enable_macros=True,
        enable_thinking=True,
    )
    obs = env.reset(
        seed=seed,
        run_id=run_id,
        model_id="Qwen/Qwen3.6-35B-A3B+0SGD+RETRY_DIAG",
        checkpoint_path=",".join(edit_pts),
        decoding={
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": max_new_tokens,
            "enable_thinking": True,
            "unconstrained": True,
            "diag_max_consecutive_errors": max_consecutive_errors,
            "diag_max_total_errors": max_total_errors,
        },
    )

    txt_path.write_text(
        f"=== DIAGNOSTIC HIGH-RETRY EPISODE :: {run_id} (seed={seed}, max_consec={max_consecutive_errors}, max_total={max_total_errors}) ===\n",
        encoding="utf-8",
    )

    turn_logs: list[str] = []
    consec_rejected: list[str] = []
    canonical_forfeit_info: dict[str, Any] | None = None
    total_gen_sec = 0.0
    total_gen_toks = 0
    turn_idx = 0
    retry_recoveries = 0

    while not env.done:
        if env.won_ante8:
            print(f"[{run_id}] *** ANTE 8 CLEARED at T{turn_idx:03d}! ***", flush=True)
            break

        pv = env.player_view
        g_info = pv.get("game") or {}
        cur = pv.get("current_round") or {}
        b_info = pv.get("blind") or {}
        phase = str(pv.get("phase") or "")
        ante = int(g_info.get("ante", 1))
        rnd = int(g_info.get("round", 0))
        dol = int(g_info.get("dollars", 0))
        jokers = [j.get("key") for j in (pv.get("jokers") or [])]
        cons = [c.get("key") for c in (pv.get("consumables") or [])]

        prompt_obs = obs
        if len(consec_rejected) >= 2:
            hist = " ; ".join(consec_rejected[-6:])
            prompt_obs = (
                obs.rstrip()
                + f"\nRETRY {len(consec_rejected)}/{max_consecutive_errors}: Previously rejected on this exact turn: [{hist}]. "
                + "Do NOT repeat those rejected moves; choose a DIFFERENT legal tool from LEGAL TOOLS."
            )

        t0 = time.perf_counter()
        resp = call(
            {
                "cmd": "generate_batch",
                "edit_pts": edit_pts,
                "enable_thinking": True,
                "max_new_tokens": max_new_tokens,
                "items": [
                    {
                        "id": f"t{turn_idx}",
                        "system_prompt": env.system_prompt,
                        "user_prompt": prompt_obs,
                    }
                ],
            },
            180,
        )
        dt = time.perf_counter() - t0
        if not resp.get("ok"):
            raise RuntimeError(f"generate_batch failed at T{turn_idx}: {resp.get('error')}")
        res = resp["result"]
        raw_out = str(res["outputs"][f"t{turn_idx}"])
        n_toks = int(res.get("total_toks", 0))
        total_gen_sec += dt
        total_gen_toks += n_toks

        retry_before = env.consecutive_errors
        outcome = env.step(raw_out, completion_tokens=n_toks)
        pr = outcome.parse_result

        if outcome.legal_ok:
            if retry_before > 0:
                retry_recoveries += 1
            consec_rejected.clear()
        else:
            short_attempt = f"{pr.tool_name or pr.error_type} {pr.arguments or ''} -> {pr.error_msg}"
            consec_rejected.append(short_attempt[:140])
            if canonical_forfeit_info is None and (
                env.consecutive_errors >= 3 or env.invalid_turns >= 20
            ):
                canonical_forfeit_info = {
                    "turn_idx": turn_idx,
                    "ante": ante,
                    "blinds_beaten": env.blinds_beaten,
                    "best_hand_str": str(env.best_hand_decimal),
                    "reason": "consec>=3" if env.consecutive_errors >= 3 else "total>=20",
                }
                print(
                    f"[{run_id}] [CANONICAL CUTOFF REACHED at T{turn_idx:03d}: A{ante}, blinds={env.blinds_beaten}, {canonical_forfeit_info['reason']}] — continuing with extended retries!",
                    flush=True,
                )

        score_str = ""
        if outcome.hand_score is not None:
            sd = outcome.record.get("score_delta") or {}
            score_str = f" | HAND={sd.get('hand_type')} {sd.get('chips')}x{sd.get('mult')}={sd.get('total_str')}"
        err_str = f" | ERR={pr.error_type}: {pr.error_msg}" if not outcome.legal_ok else ""
        b_str = f"{b_info.get('name', '?')}({b_info.get('chips', '?')})" if b_info else "-"
        chips_now = g_info.get("chips", 0)

        block = "\n".join(
            [
                "-" * 90,
                f"TURN {turn_idx:03d} (retry={retry_before}) | A{ante} R{rnd} | {phase} | ${dol} | {chips_now}/{b_str} | H={cur.get('hands_left','-')} D={cur.get('discards_left','-')} | {dt:.2f}s ({n_toks}t)",
                f"Jokers={jokers} | Cons={cons} | Hash={outcome.state_hash_before[:12]}",
                "[OBS]",
                prompt_obs.rstrip(),
                "[RAW OUTPUT]",
                raw_out.rstrip(),
                f"[RESULT] legal={outcome.legal_ok} tool={pr.tool_name} args={pr.arguments}{score_str}{err_str}",
            ]
        )
        turn_logs.append(block)
        with txt_path.open("a", encoding="utf-8") as lf:
            lf.write(block + "\n")
            lf.flush()
        print(
            f"[{run_id}] T{turn_idx:03d} (r={retry_before}) A{ante} R{rnd} {phase} ${dol} | ok={outcome.legal_ok} {pr.tool_name} {pr.arguments}{score_str}{err_str} | {dt:.1f}s ({n_toks}t)",
            flush=True,
        )

        turn_idx += 1
        obs = outcome.observation

    summary = env.finalize_episode(transcript_path=jsonl_path)
    tok_s = round(total_gen_toks / max(total_gen_sec, 1e-3), 1)
    header_lines = [
        "=" * 90,
        f"DIAGNOSTIC HIGH-RETRY EPISODE :: {run_id} | seed={summary.seed}",
        f"Edits   : {json.dumps(edit_pts)}",
        f"DiagOut : term={summary.termination_reason} | final_ante={summary.final_ante} | blinds={summary.blinds_beaten} | won_ante8={summary.won_ante8} | best={summary.best_hand_str}",
        f"CanonCut: {json.dumps(canonical_forfeit_info)}",
        f"Legality: {summary.legal_turns}/{summary.total_model_turns} | retry_recoveries={retry_recoveries} | errs={dict(summary.error_breakdown)}",
        f"Timing  : gen={total_gen_sec:.1f}s ({total_gen_toks} tok, {tok_s} tok/s)",
        "=" * 90,
        "",
    ]
    txt_path.write_text("\n".join(header_lines + turn_logs) + "\n", encoding="utf-8")

    out = {
        "run_id": run_id,
        "seed": summary.seed,
        "termination_reason": summary.termination_reason,
        "final_ante": summary.final_ante,
        "blinds_beaten": summary.blinds_beaten,
        "won_ante8": summary.won_ante8,
        "best_hand_str": summary.best_hand_str,
        "legal_turns": summary.legal_turns,
        "total_turns": summary.total_model_turns,
        "retry_recoveries": retry_recoveries,
        "error_breakdown": dict(summary.error_breakdown),
        "canonical_forfeit_info": canonical_forfeit_info,
        "tok_s": tok_s,
        "txt_path": str(txt_path),
    }
    print(f"\n[DONE c118_retry_diag] {json.dumps(out, indent=2)}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="BENCHMRK")
    ap.add_argument("--run_id", default="c118_retry_diag_benchmrk")
    ap.add_argument("--max_consec", type=int, default=10)
    ap.add_argument("--max_total", type=int, default=100)
    ap.add_argument("--max_turns", type=int, default=350)
    ap.add_argument("--spine_pt", default=BH07_PT)
    args = ap.parse_args()
    pts = [GF_PT, args.spine_pt, str(C110_DIR / "c110_router_E107.pt"), str(C110_DIR / "c110_swarm_bank_E107.pt")]
    run_retry_diag(
        pts,
        seed=args.seed,
        run_id=args.run_id,
        max_consecutive_errors=args.max_consec,
        max_total_errors=args.max_total,
        max_turns=args.max_turns,
    )
