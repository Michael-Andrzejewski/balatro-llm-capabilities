"""Write 056_fixed_scratch_and_shop.json using canonical Drive RPC schema (`cmd`, `timeout_s`, `cwd`)."""
import base64
import json
from pathlib import Path

PROJ = Path(r"<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8")
runner = r"""import subprocess, sys, zipfile
from pathlib import Path
zp = Path('/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/src_v5.zip')
assert zp.exists(), f'Missing {zp}'
with zipfile.ZipFile(zp, 'r') as zf:
    zf.extractall('/content/wsp_work')
    print('EXTRACTED:', zf.namelist(), flush=True)
rc = subprocess.call([sys.executable, '-u', '-m', 'src.run_c55_fix_scratch_and_shop'], cwd='/content/wsp_work')
sys.exit(rc)
"""
b64_run = base64.b64encode(runner.encode("utf-8")).decode("ascii")
rpc = {
    "cmd": f'python3 -c "import base64; exec(base64.b64decode({b64_run!r}).decode())"',
    "timeout_s": 1200,
    "cwd": "/content/wsp_work",
    "action": "shell",
}
out = PROJ / "rpc_out" / "056_fixed_scratch_and_shop.json"
out.write_text(json.dumps(rpc), encoding="utf-8")
print("Wrote", out.name, len(b64_run))
