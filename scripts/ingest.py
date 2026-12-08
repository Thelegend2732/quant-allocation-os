"""Run data-lake ingestions (Spec 01 §5, Spec 03 §5).

Usage
-----
    uv run python scripts/ingest.py prices            # every asset in assets.toml, incremental
    uv run python scripts/ingest.py prices --tickers IWM EEM
    uv run python scripts/ingest.py fred              # every series in fred_series.toml
    uv run python scripts/ingest.py fred --series DTB3 CPIAUCSL

Incremental price mode starts each asset at its last stored date minus 5 sessions,
or at 2005-01-03 if it has no data yet, so newly registered ETFs get full history.
"""

from __future__ import annotations

import argparse
import sys

from quant_os.core.errors import IngestionError
from quant_os.data import ingest_fred, ingest_prices
from quant_os.data.models import IngestionReport
from quant_os.data.registry import load_asset_registry


def _print(report: IngestionReport) -> None:
    print(
        f"run {report.run_id} [{report.source}/{report.dataset}] status={report.status} "
        f"rows_raw={report.rows_raw} rows_loaded={report.rows_loaded} issues={report.issues}"
    )
    if report.error:
        print(f"error: {report.error}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    pp = sub.add_parser("prices")
    pp.add_argument("--tickers", nargs="+", default=None)
    pf = sub.add_parser("fred")
    pf.add_argument("--series", nargs="+", default=None)
    a = p.parse_args(argv)
    try:
        if a.what == "prices":
            tickers = a.tickers or list(load_asset_registry()["asset_id"])
            report = ingest_prices(tickers)
        else:
            report = ingest_fred(a.series)
    except IngestionError as exc:
        if exc.report is not None:
            _print(exc.report)
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    _print(report)
    return 0 if report.status == "success" else 2


if __name__ == "__main__":
    sys.exit(main())
