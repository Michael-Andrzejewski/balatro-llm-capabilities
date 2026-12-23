"""Pack src_v6.zip (worker_35b v3 + SwiGLU Rule Bank + all audited modules) and write 057_l39_swiglu_rule_bank.json."""
import base64
import json
import zipfile
from pathlib import Path

PROJ = Path(r"<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8")
ZIP_PATH = PROJ / "src_v6.zip"
FILES = [
    "src/worker_35b.py",
    "src/coupled_solver_35b.py",
    "src/multiseed_wsp.py",
    "src/state_harvester.py",
    "src/twin_factory.py",
    "src/eval_locked_suite.py",
    "src/analyze_locked_failures.py",
    "src/phase_consolidator.py",
    "src/swiglu_rule_bank.py",
    "src/build_c56_shop_brain_and_upgrades.py",
    "src/build_c57_shop_brain.py",
    "src/build_boss_and_endless_iso.py",
    "src/run_c57_swiglu_rule_bank.py",
    "src/run_endless_push.py",
]
with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for rel in FILES:
        zf.write(PROJ / rel, arcname=rel)
print(f"Packed {ZIP_PATH.name}: {ZIP_PATH.stat().st_size} bytes")

runner = r"""import subprocess, sys, zipfile
from pathlib import Path
zp = Path('/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/src_v6.zip')
assert zp.exists(), f'Missing {zp}'
with zipfile.ZipFile(zp, 'r') as zf:
    zf.extractall('/content/wsp_work')
    print('EXTRACTED:', zf.namelist(), flush=True)
rc = subprocess.call([sys.executable, '-u', '-m', 'src.run_c57_swiglu_rule_bank'], cwd='/content/wsp_work')
sys.exit(rc)
"""
b64_run = base64.b64encode(runner.encode("utf-8")).decode("ascii")
rpc = {
    "cmd": f'python3 -c "import base64; exec(base64.b64decode({b64_run!r}).decode())"',
    "timeout_s": 1200,
    "cwd": "/content/wsp_work",
    "action": "shell",
}
out = PROJ / "rpc_out" / "057_l39_swiglu_rule_bank.json"
out.write_text(json.dumps(rpc), encoding="utf-8")
print("Wrote", out.name, len(b64_run))
