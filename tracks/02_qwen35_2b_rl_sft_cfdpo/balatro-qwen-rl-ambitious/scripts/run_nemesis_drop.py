"""One-command local CPU Nemesis Rescue -> Drive drops/drop_nXX.jsonl.gz uploader.

Fixes the [MISS] retry-loop bug via persistent TRIED_JSON, blends 65/35 with
v5_super_teacher_hard.jsonl.gz when <3 seeds solve, caps to 180 turns, and
auto-picks the next monotonic zero-padded drop_nXX.jsonl.gz filename.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import subprocess
import time
from pathlib import Path

AMBITIOUS_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl-ambitious")
BOT_PY = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot\.venv\Scripts\python.exe")
RESCUE_SCRIPT = AMBITIOUS_DIR / "scripts" / "cpu_nemesis_rescue.py"
SUPER_TEACHER = AMBITIOUS_DIR / "data" / "v5_super_teacher_hard.jsonl.gz"
DROPS_LOCAL = AMBITIOUS_DIR / "data" / "drops"
TRIED_JSON = AMBITIOUS_DIR / "data" / "nemesis_tried_v5d.json"
DONE_JSON = AMBITIOUS_DIR / "data" / "rescued_nemesis_done_v5d.json"

RUN_FOLDER_ID = "[REDACTED_DRIVE_ID]"
DROPS_FOLDER_ID = "[REDACTED_DRIVE_ID]"


def _gdrive(args: list[str], retries: int = 4) -> str:
    for i in range(retries):
        p = subprocess.run(["gdrive", *args], capture_output=True, text=True)
        if p.returncode == 0:
            return p.stdout
        time.sleep(6)
    raise RuntimeError(f"gdrive {' '.join(args)} failed: {p.stderr}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seeds", type=int, default=3)
    ap.add_argument("--target-turns", type=int, default=180)
    ap.add_argument("--dry-run", action="store_true", default=False)
    args = ap.parse_args()

    # 1) Fetch live nemesis_seeds.json from Drive
    raw_ls = _gdrive(["readonly", "search", "--parent-id", RUN_FOLDER_ID, "--name-exact", "nemesis_seeds.json", "--json"])
    items = json.loads(raw_ls) if raw_ls.strip() else []
    if not items:
        print("[NemesisDrop] nemesis_seeds.json not yet exported on Drive.")
        return
    live_nem = AMBITIOUS_DIR / "data" / "nemesis_seeds_live.json"
    _gdrive(["readonly", "download", items[0]["id"], "--out", str(live_nem)])
    nem = json.loads(live_nem.read_text(encoding="utf-8-sig"))
    retired = [int(x) for x in nem.get("retired", [])]
    active = [int(x) for x in nem.get("active", [])]
    ordered = retired + [s for s in active if s not in set(retired)]

    tried = set(json.loads(TRIED_JSON.read_text(encoding="utf-8-sig"))) if TRIED_JSON.exists() else set()
    todo = [s for s in ordered if s not in tried][: args.max_seeds]
    if not todo:
        print(f"[NemesisDrop] No untried nemesis seeds (retired={len(retired)}, active={len(active)}, tried={len(tried)}).")
        return

    print(f"[NemesisDrop] Solving {len(todo)} untried nemesis seeds: {todo}", flush=True)
    tmp_nem = AMBITIOUS_DIR / "data" / "_tmp_nem_todo.json"
    tmp_raw = AMBITIOUS_DIR / "data" / "_tmp_nem_raw.jsonl.gz"
    if tmp_raw.exists():
        tmp_raw.unlink()
    tmp_nem.write_text(json.dumps({"retired": todo, "active": []}), encoding="utf-8")

    subprocess.run(
        [
            str(BOT_PY),
            "-u",
            str(RESCUE_SCRIPT),
            "--nemesis-json",
            str(tmp_nem),
            "--out",
            str(tmp_raw),
            "--done-json",
            str(DONE_JSON),
            "--max-seeds",
            str(len(todo)),
        ],
        check=True,
    )

    # Record ALL attempted seeds (including misses) so unsolvable seeds never stall the queue!
    tried.update(todo)
    TRIED_JSON.write_text(json.dumps(sorted(tried), indent=2), encoding="utf-8")

    if not tmp_raw.exists() or tmp_raw.stat().st_size == 0:
        print("[NemesisDrop] 0 seeds solved this batch; skipping upload.")
        return

    with gzip.open(tmp_raw, "rt", encoding="utf-8") as f:
        nem_rows = [json.loads(line) for line in f if line.strip() and '"swap_joker"' not in line]
    solved_seeds = sorted({int(r["seed"]) for r in nem_rows})
    if not solved_seeds:
        print("[NemesisDrop] 0 valid rows after filter; skipping upload.")
        return

    # Determine next monotonic drop_nXX filename on Drive
    d_ls = _gdrive(["readonly", "search", "--parent-id", DROPS_FOLDER_ID, "--json"])
    d_items = json.loads(d_ls) if d_ls.strip() else []
    idxs = []
    for it in d_items:
        m = re.match(r"^drop_n(\d+)\.jsonl\.gz$", it.get("name", ""))
        if m:
            idxs.append(int(m.group(1)))
    next_idx = max(idxs, default=0) + 1

    rng = random.Random(7000 + next_idx)
    rng.shuffle(nem_rows)
    out_rows = list(nem_rows)
    n_blend = 0
    if len(solved_seeds) < 3 and SUPER_TEACHER.exists():
        keep_nem = min(len(nem_rows), int(0.65 * args.target_turns))
        out_rows = nem_rows[:keep_nem]
        need_st = max(0, args.target_turns - len(out_rows))
        with gzip.open(SUPER_TEACHER, "rt", encoding="utf-8") as f:
            st_rows = [json.loads(line) for line in f if line.strip()]
        rng.shuffle(st_rows)
        out_rows.extend(st_rows[:need_st])
        n_blend = min(need_st, len(st_rows))
    elif len(out_rows) > args.target_turns:
        out_rows = out_rows[: args.target_turns]

    rng.shuffle(out_rows)
    DROPS_LOCAL.mkdir(parents=True, exist_ok=True)
    out_path = DROPS_LOCAL / f"drop_n{next_idx:02d}.jsonl.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[NemesisDrop] Built {out_path.name}: {len(out_rows)} turns "
        f"(nemesis={len(out_rows)-n_blend} from {solved_seeds}, super_teacher_blend={n_blend})",
        flush=True,
    )
    if not args.dry_run:
        _gdrive(["mutate", "upload", str(out_path), "--parent", DROPS_FOLDER_ID])
        print(f"[NemesisDrop] Uploaded {out_path.name} -> Drive drops/!", flush=True)


if __name__ == "__main__":
    main()
