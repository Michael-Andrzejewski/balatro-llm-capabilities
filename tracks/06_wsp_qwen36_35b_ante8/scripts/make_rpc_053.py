import base64
import json
import zipfile
from pathlib import Path

PROJ = Path(r"<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8")
files = [
    "src/coupled_solver_35b.py",
    "src/multiseed_wsp.py",
    "src/state_harvester.py",
    "src/eval_locked_suite.py",
    "src/build_phase_isolated_moe.py",
    "src/build_general_shop_and_consumables.py",
    "src/run_c53_iso_scratchpad_bench.py",
]
zip_path = PROJ / "src_v3.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for rel in files:
        zf.write(PROJ / rel, arcname=rel)
print(f"Packed {zip_path.name}: {zip_path.stat().st_size} bytes")

runner = r"""import subprocess, sys, zipfile
from pathlib import Path
zp = Path('/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/src_v3.zip')
assert zp.exists(), f'Missing {zp}'
with zipfile.ZipFile(zp, 'r') as zf:
    zf.extractall('/content/wsp_work')
    print('EXTRACTED:', zf.namelist(), flush=True)
rc = subprocess.call([sys.executable, '-m', 'src.run_c53_iso_scratchpad_bench'], cwd='/content/wsp_work')
sys.exit(rc)
"""
b64_run = base64.b64encode(runner.encode("utf-8")).decode("ascii")
rpc = {
    "cmd": f'python3 -c "import base64; exec(base64.b64decode({b64_run!r}).decode())"',
    "timeout_s": 1200,
    "cwd": "/content/wsp_work",
    "action": "shell",
}
out = PROJ / "rpc_out" / "053_iso_scratchpad_bench.json"
out.write_text(json.dumps(rpc), encoding="utf-8")
print("Wrote", out.name, len(b64_run))
