"""Local NVMe RPC client for resident worker_35b.py."""

import json
import os
import sys
import time
from pathlib import Path

RPC_DIR = Path("/content/wsp_work/rpc")
REQ_PATH = RPC_DIR / "req.json"
RESP_PATH = RPC_DIR / "resp.json"
READY_PATH = RPC_DIR / "ready.json"


_WORKER_READY = False


def wait_ready(timeout_s: float = 180.0) -> dict:
    global _WORKER_READY
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if READY_PATH.exists():
            try:
                info = json.loads(READY_PATH.read_text(encoding="utf-8"))
                _WORKER_READY = True
                return info
            except Exception:
                pass
        time.sleep(0.25)
    raise TimeoutError(f"Worker not ready after {timeout_s}s")


def call(payload: dict, timeout_s: float = 1800.0) -> dict:
    global _WORKER_READY
    if not _WORKER_READY:
        wait_ready(min(180.0, float(timeout_s)))
    req_id = payload.setdefault("req_id", f"r_{time.time_ns()}")
    if payload.get("cmd") == "shutdown":
        _WORKER_READY = False
    tmp = REQ_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, REQ_PATH)

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if RESP_PATH.exists():
            try:
                resp = json.loads(RESP_PATH.read_text(encoding="utf-8"))
                if resp.get("req_id") == req_id:
                    return resp
            except Exception:
                pass
        time.sleep(0.005)
    raise TimeoutError(f"Worker RPC timeout on {req_id} after {timeout_s}s")


if __name__ == "__main__":
    arg = sys.argv[1]
    if os.path.isfile(arg):
        req = json.loads(Path(arg).read_text(encoding="utf-8"))
    else:
        req = json.loads(arg)
    timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 1800.0
    out = call(req, timeout_s=timeout)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
