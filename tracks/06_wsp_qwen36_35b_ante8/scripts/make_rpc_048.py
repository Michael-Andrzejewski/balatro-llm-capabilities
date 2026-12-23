import base64
import json
from pathlib import Path

PROJ = Path(r"<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8")
files = [
    "src/multiseed_wsp.py",
    "src/state_harvester.py",
    "src/build_l2_clean.py",
    "src/probe_hand_circuits_multiseed.py",
    "src/eval_locked_suite.py",
]
payload = {f: base64.b64encode((PROJ / f).read_bytes()).decode("ascii") for f in files}
runner = f"""import base64, subprocess, sys
from pathlib import Path
files = {json.dumps(payload)}
for rel, b64 in files.items():
    p = Path('/content/wsp_work') / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(base64.b64decode(b64))
    print('SYNCED', rel, flush=True)
for mod in ('src.build_l2_clean', 'src.probe_hand_circuits_multiseed'):
    print(f'\\n==================== RUNNING {{mod}} ====================', flush=True)
    rc = subprocess.call([sys.executable, '-m', mod], cwd='/content/wsp_work')
    if rc != 0:
        sys.exit(rc)
"""
b64_run = base64.b64encode(runner.encode("utf-8")).decode("ascii")
rpc = {
    "cmd": f'python3 -c "import base64; exec(base64.b64decode({b64_run!r}).decode())"',
    "timeout_s": 900,
    "cwd": "/content/wsp_work",
    "action": "shell",
}
out = PROJ / "rpc_out" / "049_clean_l2_and_hand_probe.json"
out.write_text(json.dumps(rpc), encoding="utf-8")
print("Wrote", out.name, len(b64_run))
