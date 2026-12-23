"""Compare all experiments across runs/*/eval_history.json in one clean table."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    runs_dir = Path("runs")
    rows = []
    for d in sorted(runs_dir.iterdir()):
        eh = d / "eval_history.json"
        if not eh.exists():
            continue
        hist = json.loads(eh.read_text())
        if not hist:
            continue
        best_b = max(hist, key=lambda r: (r["mean_blinds"], r["win_rate"]))
        best_w = max(hist, key=lambda r: (r["win_rate"], r["mean_blinds"]))
        max_a = max(r.get("max_ante", 0) for r in hist)
        max_e = max(r.get("max_best_log10", 0.0) for r in hist)
        last = hist[-1]
        rows.append((d.name, last["step"], best_b["mean_blinds"], best_b["se_blinds"], best_b["mean_ante"], best_w["win_rate"] * 100, max_a, max_e))

    print(f"{'Run':32s} | {'Steps':>10s} | {'Best Blinds':>13s} | {'Ante':>5s} | {'BestWin':>7s} | {'MaxA':>4s} | {'BestHand':>8s}")
    print("-" * 98)
    for name, st, mb, se, ma, wr, mxa, mxe in rows:
        e_str = f"10^{mxe:4.2f}" if mxe > 0 else "   —    "
        print(f"{name:32s} | {st:10,d} | {mb:6.2f} +/- {se:4.2f} | {ma:5.2f} | {wr:6.1f}% | {mxa:4d} | {e_str:>8s}")


if __name__ == "__main__":
    main()
