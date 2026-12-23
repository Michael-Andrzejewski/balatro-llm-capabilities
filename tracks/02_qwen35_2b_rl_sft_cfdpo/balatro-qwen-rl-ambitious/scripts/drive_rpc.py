"""Send exec/write commands to Google Colab via Google Drive rpc/ folder."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CFG_PATH = Path(__file__).resolve().parent.parent / ".drive_rpc.json"


def _gdrive(*args: str) -> str:
    p = subprocess.run(["gdrive", *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"gdrive {' '.join(args)} failed:\n{p.stdout}\n{p.stderr}")
    return p.stdout


def _find_file_id(folder_id: str, name: str) -> str | None:
    out = _gdrive("readonly", "ls", folder_id)
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == name:
            return parts[0]
    return None


def run_rpc(payload: dict, wait_sec: int = 120) -> dict:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    rpc_folder = cfg["rpc_folder_id"]
    seq = int(cfg.get("seq", 0)) + 1
    cfg["seq"] = seq
    CFG_PATH.write_text(json.dumps(cfg), encoding="utf-8")

    cid = f"cmd_{seq:04d}"
    tmp_dir = Path(tempfile.gettempdir())
    cmd_file = tmp_dir / f"{cid}.json"
    cmd_file.write_text(json.dumps(payload), encoding="utf-8")

    _gdrive("mutate", "upload", str(cmd_file), "--parent", rpc_folder)
    out_name = f"out_{cid}.json"
    t0 = time.time()
    while time.time() - t0 < wait_sec:
        time.sleep(4)
        fid = _find_file_id(rpc_folder, out_name)
        if fid:
            out_file = tmp_dir / out_name
            _gdrive("readonly", "download", fid, "--out", str(out_file))
            return json.loads(out_file.read_text(encoding="utf-8"))
    raise TimeoutError(f"Timed out waiting for {out_name} after {wait_sec}s")


def main() -> None:
    action = sys.argv[1]
    if action == "init":
        CFG_PATH.write_text(json.dumps({"rpc_folder_id": sys.argv[2], "seq": 0}), encoding="utf-8")
        print("Initialized Drive RPC with folder:", sys.argv[2])
    elif action == "exec":
        cmd = sys.argv[2]
        wait = int(sys.argv[3]) if len(sys.argv) > 3 else 120
        res = run_rpc({"op": "exec", "cmd": cmd, "timeout": max(30, wait - 15)}, wait_sec=wait)
        print(f"rc={res.get('rc')} timeout={res.get('timeout', False)}")
        if res.get("stdout"):
            print(res["stdout"])
        if res.get("stderr"):
            print("STDERR:\n" + res["stderr"])
    elif action == "push":
        local_p = Path(sys.argv[2])
        remote_p = sys.argv[3]
        res = run_rpc({"op": "write", "path": remote_p, "content": local_p.read_text(encoding="utf-8")}, wait_sec=60)
        print(json.dumps(res))


if __name__ == "__main__":
    main()
