import base64, json, zipfile
from pathlib import Path

proj = Path(r"<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8")
src_files = [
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
    "src/build_c58_ante8_to_naneinf_neurons.py",
    "src/build_c59_pack_and_econ_neurons.py",
    "src/run_c60_swiglu_v3.py",
    "src/compile_and_push_endless.py",
    "src/run_endless_push.py",
]
zip_path = proj / "src_v10.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for rel in src_files:
        zf.write(proj / rel, arcname=rel)
print(f"Packed src_v10.zip: {zip_path.stat().st_size} bytes")

runner = """import subprocess, sys, zipfile
from pathlib import Path
zp = Path('/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/src_v10.zip')
assert zp.exists(), f'Missing {zp}'
with zipfile.ZipFile(zp, 'r') as zf:
    zf.extractall('/content/wsp_work')
    print('EXTRACTED:', zf.namelist(), flush=True)
rc = subprocess.call([sys.executable, '-u', '-m', 'src.run_c60_swiglu_v3'], cwd='/content/wsp_work')
sys.exit(rc)
"""
b64 = base64.b64encode(runner.encode("utf-8")).decode("ascii")
rpc = {
    "action": "shell",
    "cwd": "/content/wsp_work",
    "timeout_s": 1800,
    "cmd": f"python3 -c \"import base64; exec(base64.b64decode('{b64}').decode())\"",
}
out = proj / "rpc_out" / "060_l39_swiglu_v3.json"
out.write_text(json.dumps(rpc, indent=2), encoding="utf-8")
print("Wrote", out.name, len(rpc["cmd"]))
