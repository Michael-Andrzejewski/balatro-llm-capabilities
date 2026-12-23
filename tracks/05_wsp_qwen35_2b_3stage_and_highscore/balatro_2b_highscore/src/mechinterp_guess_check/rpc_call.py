"""Zero-GPU file-RPC client for `resident_worker.py` (strictly one n=1 request at a time)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

RPC_DIR = Path("results/mechinterp_guess_check/rpc")
REQ_PATH = RPC_DIR / "req.json"
RESP_PATH = RPC_DIR / "resp.json"
READY_PATH = RPC_DIR / "ready.json"


def send_rpc(payload: dict[str, Any], timeout_sec: float = 900.0) -> dict[str, Any]:
    if not READY_PATH.exists():
        raise RuntimeError(f"Resident worker not ready ({READY_PATH} missing).")
    req_id = f"r_{int(time.time() * 1000)}_{os.getpid()}"
    payload = dict(payload)
    payload["req_id"] = req_id

    if RESP_PATH.exists():
        try:
            old = json.loads(RESP_PATH.read_text(encoding="utf-8"))
            if old.get("req_id") == req_id:
                RESP_PATH.unlink(missing_ok=True)
        except Exception:
            pass

    tmp = REQ_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, REQ_PATH)

    t0 = time.perf_counter()
    while True:
        if RESP_PATH.exists():
            try:
                resp = json.loads(RESP_PATH.read_text(encoding="utf-8"))
                if resp.get("req_id") == req_id:
                    return resp
            except Exception:
                pass
        if time.perf_counter() - t0 > timeout_sec:
            raise TimeoutError(f"RPC timed out after {timeout_sec}s waiting for req_id={req_id}")
        time.sleep(0.15)


def main() -> None:
    p = argparse.ArgumentParser(description="Send one file-RPC request to resident_worker.py")
    p.add_argument("--json-file", default=None, help="Path to JSON request payload file")
    p.add_argument("--cmd", default=None, choices=["ping", "shutdown", "microscope", "episode"])
    p.add_argument("--scenario", default=None)
    p.add_argument("--replay-jsonl", default=None)
    p.add_argument("--replay-turn", type=int, default=None)
    p.add_argument("--seed", default="BENCHMRK")
    p.add_argument("--run-id", default=None)
    p.add_argument("--edit-pt", action="append", default=[])
    p.add_argument("--target-tok", default=None)
    p.add_argument("--foil-tok", default=None)
    p.add_argument("--probe-prefix", default=None)
    p.add_argument("--probe-step", type=int, default=None)
    p.add_argument("--probe-append-toks", default=None)
    p.add_argument("--force-prefix", default=None)
    p.add_argument("--force-append-toks", default=None)
    p.add_argument("--skip-gen", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=240)
    p.add_argument("--max-turns", type=int, default=250)
    p.add_argument("--turn-sleep-sec", type=float, default=0.08)
    p.add_argument("--no-snapshot", action="store_true")
    p.add_argument("--timeout", type=float, default=900.0)
    args = p.parse_args()

    if args.json_file:
        payload = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    else:
        if not args.cmd:
            raise SystemExit("Provide either --json-file or --cmd")
        payload = {
            "cmd": args.cmd,
            "scenario": args.scenario,
            "replay_jsonl": args.replay_jsonl,
            "replay_turn": args.replay_turn,
            "seed": args.seed,
            "run_id": args.run_id,
            "edit_pts": args.edit_pt,
            "target_tok": args.target_tok,
            "foil_tok": args.foil_tok,
            "probe_prefix": args.probe_prefix,
            "probe_step": args.probe_step,
            "probe_append_toks": args.probe_append_toks,
            "force_prefix": args.force_prefix,
            "force_append_toks": args.force_append_toks,
            "skip_gen": bool(args.skip_gen),
            "max_new_tokens": int(args.max_new_tokens),
            "max_turns": int(args.max_turns),
            "turn_sleep_sec": float(args.turn_sleep_sec),
            "no_snapshot": bool(args.no_snapshot),
        }

    resp = send_rpc(payload, timeout_sec=float(args.timeout))
    print(json.dumps(resp, indent=2))
    if not resp.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
