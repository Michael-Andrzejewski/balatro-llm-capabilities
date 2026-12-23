import base64
import json
import sys
from pathlib import Path

src_py = Path(sys.argv[1])
out_json = Path(sys.argv[2])
timeout_s = int(sys.argv[3]) if len(sys.argv) > 3 else 900

code = src_py.read_text(encoding="utf-8")
b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
obj = {
    "cmd": f'python3 -c "import base64; exec(base64.b64decode({b64!r}).decode())"',
    "timeout_s": timeout_s,
    "cwd": "/content/wsp_work",
    "action": "shell",
}
out_json.write_text(json.dumps(obj), encoding="utf-8")
print(f"Wrote {out_json.name} ({len(b64)} b64 chars)")
