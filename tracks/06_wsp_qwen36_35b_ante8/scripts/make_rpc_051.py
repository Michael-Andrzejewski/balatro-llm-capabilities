import base64
import json
from pathlib import Path

PROJ = Path(r"<USER_HOME>\.gemini\antigravity\scratch\wsp_qwen36_35b_ante8")
files = [
    "src/worker_35b.py",
    "src/coupled_solver_35b.py",
    "src/multiseed_wsp.py",
    "src/probe_best_closer.py",
    "src/build_phase_isolated_moe.py",
    "src/build_general_shop_and_consumables.py",
    "src/analyze_locked_failures.py",
    "src/test_concept_distill.py",
]
payload = {f: base64.b64encode((PROJ / f).read_bytes()).decode("ascii") for f in files}
runner = f"""import base64, json, os, subprocess, sys, time
from pathlib import Path

files = {json.dumps(payload)}
for rel, b64 in files.items():
    p = Path('/content/wsp_work') / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(base64.b64decode(b64))
    print('SYNCED', rel, flush=True)

# 1. Analyze c50_l2_debias0 before restarting worker (pure CPU)
print('\\n==================== FAILURE AUDIT: c50_l2_debias0 ====================', flush=True)
subprocess.call([sys.executable, '-m', 'src.analyze_locked_failures', 'c50_l2_debias0'], cwd='/content/wsp_work')

# 2. Cleanly restart resident worker_35b with MoE router + L20..39 hooks!
print('\\n==================== RESTARTING WORKER_35B (V2 MOE HOOKS) ====================', flush=True)
from src.call_worker import call
ready_p = Path('/content/wsp_work/rpc/ready.json')
try:
    r = call({{'cmd': 'shutdown'}}, 30)
    print('Shutdown resp:', r, flush=True)
except Exception as e:
    print('Shutdown note:', e, flush=True)
time.sleep(3.0)
if ready_p.exists():
    ready_p.unlink()

log_f = open('/content/wsp_work/worker_v2.log', 'w')
proc = subprocess.Popen(
    [sys.executable, '-m', 'src.worker_35b'],
    cwd='/content/wsp_work',
    stdout=log_f, stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f'Spawned worker_35b v2 pid={{proc.pid}}, waiting for ready.json...', flush=True)
t0 = time.time()
while time.time() - t0 < 120:
    if ready_p.exists():
        try:
            rd = json.loads(ready_p.read_text(encoding='utf-8'))
            if rd.get('status') == 'ready':
                print('WORKER V2 READY:', rd, flush=True)
                break
        except Exception:
            pass
    if proc.poll() is not None:
        print('WORKER V2 CRASHED! Log:', Path('/content/wsp_work/worker_v2.log').read_text(encoding='utf-8')[-2000:], flush=True)
        sys.exit(1)
    time.sleep(1.5)
else:
    print('WORKER V2 TIMEOUT! Log:', Path('/content/wsp_work/worker_v2.log').read_text(encoding='utf-8')[-2000:], flush=True)
    sys.exit(1)

print('PING:', call({{'cmd': 'ping'}}, 30), flush=True)

# 3. Run 10-token native scratchpad causal verifier (probe_best_closer)
print('\\n==================== RUNNING src.probe_best_closer ====================', flush=True)
rc1 = subprocess.call([sys.executable, '-m', 'src.probe_best_closer'], cwd='/content/wsp_work')
print('probe_best_closer rc=', rc1, flush=True)

# 4. Build v2 nullspace + Op 3C Dedicated Cold Phase-Isolated MoE Experts (E_hand, E_shop)!
print('\\n==================== RUNNING src.build_phase_isolated_moe ====================', flush=True)
rc2 = subprocess.call([sys.executable, '-m', 'src.build_phase_isolated_moe'], cwd='/content/wsp_work')
print('build_phase_isolated_moe rc=', rc2, flush=True)
sys.exit(rc1 or rc2)
"""
b64_run = base64.b64encode(runner.encode("utf-8")).decode("ascii")
rpc = {
    "cmd": f'python3 -c "import base64; exec(base64.b64decode({b64_run!r}).decode())"',
    "timeout_s": 900,
    "cwd": "/content/wsp_work",
    "action": "shell",
}
out = PROJ / "rpc_out" / "051_upgrade_worker_and_probe_closer.json"
out.write_text(json.dumps(rpc), encoding="utf-8")
print("Wrote", out.name, len(b64_run))
