"""Data-quality report (Spec 03 §8).

Usage
-----
    uv run python scripts/data_quality_report.py --out reports/

Writes ``reports/data_quality.html`` and ``reports/data_quality_{runs,prices,macro,issues,coverage}.csv``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import plotly.io as pio

from quant_os.data.ingest import HISTORY_START
from quant_os.data.quality_report import collect_quality_tables
from quant_os.data.settings import Settings
from quant_os.viz.data_quality import coverage_heatmap_figure, issues_summary_figure, table_figure


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--backtest-start", type=dt.date.fromisoformat, default=HISTORY_START)
    p.add_argument("--runs", type=int, default=20)
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    a = _args(argv)
    t = collect_quality_tables(settings, backtest_start=a.backtest_start, runs=a.runs)
    a.out.mkdir(parents=True, exist_ok=True)
    frames = {"runs": t.runs, "prices": t.prices, "macro": t.macro, "issues": t.issues, "coverage": t.coverage}
    for name, frame in frames.items():  # five fixed tables, not a time loop
        frame.write_csv(a.out / f"data_quality_{name}.csv")
    figs = [
        table_figure(t.runs, "Ingestion runs (most recent first)"),
        table_figure(t.prices, "Prices: coverage per asset"),
        table_figure(t.macro, f"Macro: vintages, backfill share (backtest from {t.backtest_start}), staleness, revisions"),
        issues_summary_figure(t.issues),
        coverage_heatmap_figure(t.coverage),
    ]
    body = "\n".join(pio.to_html(f, full_html=False, include_plotlyjs=(i == 0)) for i, f in enumerate(figs))
    html = a.out / "data_quality.html"
    html.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Data quality</title></head>"
        "<body style='background:#fff;max-width:1200px;margin:24px auto;padding:0 16px;font-family:sans-serif'>"
        f"<p>Last NYSE session in calendar: {t.last_session}</p>{body}</body></html>",
        encoding="utf-8",
    )
    print(f"wrote {html} and {len(frames)} CSV files to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
