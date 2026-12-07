"""Phase 0 HRP report (Spec 02 §8.2).

Usage
-----
    uv run python scripts/run_hrp_phase0.py --as-of 2026-12-07 --window 252 --out reports/

Writes ``reports/hrp_phase0.html`` (allocation + dendrogram, correlation heatmaps,
weights history) and ``reports/hrp_weights_history.csv``; prints the allocation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import plotly.io as pio

from quant_os.api import hrp_allocation, hrp_history
from quant_os.core.constants import DEFAULT_COV_WINDOW, TRADING_DAYS
from quant_os.viz import allocation_figure, correlation_figure, weights_history_figure

UNIVERSE = ("SPY", "TLT", "GLD", "EFA", "VNQ")
HISTORY_START = dt.date(2006, 1, 1)


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date.today())
    p.add_argument("--window", type=int, default=DEFAULT_COV_WINDOW)
    p.add_argument("--start", type=dt.date.fromisoformat, default=HISTORY_START)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--assets", nargs="+", default=list(UNIVERSE))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = _args(argv)
    t0 = time.perf_counter()
    current = hrp_allocation(a.assets, a.as_of, window=a.window)
    history = hrp_history(a.assets, a.start, a.as_of, window=a.window)
    elapsed = time.perf_counter() - t0

    a.out.mkdir(parents=True, exist_ok=True)
    html = a.out / "hrp_phase0.html"
    figs = [allocation_figure(current), correlation_figure(current), weights_history_figure(history)]
    body = "\n".join(
        pio.to_html(f, full_html=False, include_plotlyjs=(i == 0)) for i, f in enumerate(figs)
    )
    html.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>HRP Phase 0</title></head>"
        "<body style='background:#fff;max-width:1100px;margin:24px auto;padding:0 16px'>"
        f"{body}</body></html>",
        encoding="utf-8",
    )
    csv = a.out / "hrp_weights_history.csv"
    history.to_frame().write_csv(csv, float_precision=10)

    pos = {x: i for i, x in enumerate(current.eligible)}
    print(f"HRP allocation as of {current.as_of}  ({current.n_obs} obs, window {a.window}, "
          f"{current.params['linkage_method']} on {current.params['linkage_input']})")
    print(f"{'asset':<6} {'weight':>8} {'ann.vol':>8} {'risk ctr':>9}")
    for asset, w, rc in zip(current.assets, current.weights, current.risk_contributions, strict=True):
        vol = (TRADING_DAYS * current.covariance[pos[asset], pos[asset]]) ** 0.5 if asset in pos else float("nan")
        print(f"{asset:<6} {w:>8.4f} {vol:>8.2%} {rc:>9.2%}")
    print(f"quasi-diagonal order: {' > '.join(current.order)}")
    if current.excluded:
        print(f"excluded: {current.excluded}")
    print(f"history: {len(history.dates)} rebalances {history.dates[0]} .. {history.dates[-1]}")
    print(f"wrote {html} and {csv} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
