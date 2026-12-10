"""Write the one-page project synthesis (Spec 12 §8) without the app: ``reports/synthesis.html``.

Usage: ``uv run python scripts/export_summary.py [--reports reports] [--out reports]``.
Reads only the report artifacts (no network, no ``.env``).
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from quant_os.api.dashboard import REGISTRY, ArtifactIndex, load_tables
from quant_os.viz.summary import executive_claims, export_summary, summary_figures


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    idx = ArtifactIndex.scan(args.reports)
    claims = executive_claims(load_tables(idx, [s.key for s in REGISTRY]), idx.stale())
    as_of = idx.as_of_options[0] if idx.as_of_options else "—"
    html = export_summary(claims, summary_figures(claims), as_of=as_of, generated=dt.date.today().isoformat())
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "synthesis.html"
    out.write_text(html, encoding="utf-8")
    print(f"{out}: " + ", ".join(f"{c.key} {c.status}" for c in claims))


if __name__ == "__main__":
    main()
