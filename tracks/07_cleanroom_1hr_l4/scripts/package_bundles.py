"""Package lightweight `cleanroom_code.zip` and `cleanroom_data.zip` for fast Colab Drive unpack."""
from __future__ import annotations

import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "dist"


def _add_tree(zf: zipfile.ZipFile, base_dir: Path, rel_paths: list[str]) -> int:
    count = 0
    for rp in rel_paths:
        p = base_dir / rp
        if p.is_file():
            zf.write(p, rp)
            count += 1
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                    arc = f.relative_to(base_dir).as_posix()
                    zf.write(f, arc)
                    count += 1
    return count


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    code_zip = OUT_DIR / "cleanroom_code.zip"
    data_zip = OUT_DIR / "cleanroom_data.zip"

    with zipfile.ZipFile(code_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        n_code = _add_tree(
            zf,
            REPO_ROOT,
            [
                "src",
                "scripts/mechinterp_scorecard.py",
                "scripts/eval_cleanroom.py",
                "scripts/mine_dagger_onpolicy.py",
                "scripts/run_cleanroom_1hr.py",
                "tests/test_cleanroom_invariants.py",
                "checkpoints/ambition_teacher/exp24_best_model.pt",
            ],
        )

    with zipfile.ZipFile(data_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        n_data = _add_tree(
            zf,
            REPO_ROOT,
            [
                "data/stage1_tm_3600.jsonl",
                "data/stage2_policy_3600.jsonl",
                "data/stage3_replay_1200.jsonl",
                "data/stage4_cfdpo_400.jsonl",
                "data/dataset_manifest.json",
            ],
        )

    print(
        f"Packaged:\n"
        f"  {code_zip} ({code_zip.stat().st_size / 1e6:.2f} MB, {n_code} files)\n"
        f"  {data_zip} ({data_zip.stat().st_size / 1e6:.2f} MB, {n_data} files)"
    )


if __name__ == "__main__":
    main()
