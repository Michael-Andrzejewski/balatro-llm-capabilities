"""Tiny CLI client for talking to our authenticated Google Colab Cloudflare tunnel."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

CFG_PATH = Path(__file__).resolve().parent.parent / ".colab_tunnel.json"


def _req(method: str, path: str, body: dict | None = None, timeout: int = 180) -> dict:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    url = cfg["url"].rstrip("/") + path
    headers = {"Authorization": f"Bearer {cfg['token']}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "set":
        CFG_PATH.write_text(json.dumps({"url": sys.argv[2], "token": sys.argv[3]}), encoding="utf-8")
        print("Saved tunnel config.")
    elif cmd == "health":
        print(json.dumps(_req("GET", "/health"), indent=2))
    elif cmd == "exec":
        shell_cmd = sys.argv[2]
        timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 120
        r = _req("POST", "/exec", {"cmd": shell_cmd, "timeout": timeout}, timeout=timeout + 30)
        print(f"rc={r.get('rc')} timeout={r.get('timeout', False)}")
        if r.get("stdout"):
            print(r["stdout"])
        if r.get("stderr"):
            print("STDERR:\n" + r["stderr"])
    elif cmd == "push":
        local_p = Path(sys.argv[2])
        remote_p = sys.argv[3]
        r = _req("POST", "/write", {"path": remote_p, "content": local_p.read_text(encoding="utf-8")})
        print(json.dumps(r))
    elif cmd == "read":
        r = _req("POST", "/read", {"path": sys.argv[2]})
        print(r.get("content", ""))


if __name__ == "__main__":
    main()
