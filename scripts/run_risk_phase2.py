"""Phase 2 robust-covariance report (Spec 04 §10.3).

Usage
-----
    uv run python scripts/run_risk_phase2.py --as-of 2026-12-07 --window 252 --out reports/

For every month-end session from ``--start`` to ``--as-of`` it estimates each
covariance on the strict point-in-time window (``load_returns(as_of=t_k)``), runs HRP
on it, and scores the estimate on the following 21 sessions (ex-post, look-ahead by
design and isolated in ``quant_os.risk.evaluation``). Writes
``reports/risk_phase2.html`` and ``reports/risk_estimators_history.csv``; prints the
summary table.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html as html_lib
import sys
import time
from pathlib import Path

import plotly.io as pio
import polars as pl

from quant_os.api import covariance_history, ex_post_evaluation, hrp_allocation
from quant_os.core.constants import DEFAULT_COV_WINDOW, EVAL_HORIZON
from quant_os.risk import (
    CovarianceSpec,
    DenoiseSpec,
    DetoneSpec,
    EWMASpec,
    LedoitWolfSpec,
    OASSpec,
)
from quant_os.viz import (
    conditioning_history_figure,
    correlation_comparison_figure,
    hrp_stability_figure,
    oos_loss_figure,
    scree_figure,
    shrinkage_history_figure,
    spectrum_figure,
    weights_by_estimator_figure,
)

UNIVERSE = ("SPY", "IWM", "EFA", "EEM", "VNQ", "SHY", "IEF", "TLT", "TIP", "LQD",
            "HYG", "EMB", "GLD", "DBC")
LATE_ENTRANTS = ("DBC", "HYG", "EMB")
HISTORY_START = dt.date(2006, 1, 1)

ESTIMATORS: dict[str, CovarianceSpec] = {
    "Sample": CovarianceSpec(),
    "LW identity": CovarianceSpec(base=LedoitWolfSpec(target="identity")),
    "LW diagonal": CovarianceSpec(base=LedoitWolfSpec(target="diagonal")),
    "LW const-corr": CovarianceSpec(base=LedoitWolfSpec(target="constant_correlation")),
    "OAS diagonal": CovarianceSpec(base=OASSpec(target="diagonal")),
    "EWMA h=63": CovarianceSpec(base=EWMASpec(half_life=63)),
    "LW-CC + denoise": CovarianceSpec(base=LedoitWolfSpec(), denoise=DenoiseSpec()),
    "LW-CC + denoise + detone": CovarianceSpec(
        base=LedoitWolfSpec(), denoise=DenoiseSpec(), detone=DetoneSpec()
    ),
}
# HRP bisecting on the sample covariance with the tree built on the detoned
# correlation (Spec 02 Rev 2 R3; MLAM's intended use of detoning).
BASE_ONLY = [k for k, s in ESTIMATORS.items() if s.denoise is None and s.detone is None]
TREE_VARIANTS = {"Sample + detoned tree": ("Sample", "LW-CC + denoise + detone")}


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date.today())
    p.add_argument("--window", type=int, default=DEFAULT_COV_WINDOW)
    p.add_argument("--start", type=dt.date.fromisoformat, default=HISTORY_START)
    p.add_argument("--horizon", type=int, default=EVAL_HORIZON)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--assets", nargs="+", default=list(UNIVERSE))
    return p.parse_args(argv)


def summary_table(diag: pl.DataFrame, evaluation: pl.DataFrame, order: list[str]) -> pl.DataFrame:
    """One row per estimator: medians/means of diagnostics and ex-post metrics."""
    d = diag.group_by("estimator").agg(
        pl.col("shrinkage").median().alias("median_delta"),
        pl.col("condition").log10().median().alias("median_log10_cond"),
        pl.col("n_factors").median().alias("median_factors"),
    )
    e = evaluation.group_by("estimator").agg(
        pl.col("frobenius_loss").mean().alias("mean_frobenius"),
        pl.col("frobenius_loss").median().alias("median_frobenius"),
        pl.col("vfr_hrp").median().alias("median_vfr_hrp"),
        pl.col("vfr_gmv").median().alias("median_vfr_gmv"),
        pl.col("gmv_vol").mean().alias("mean_gmv_vol"),
        pl.col("hrp_turnover").mean().alias("mean_turnover"),
        pl.col("frobenius_loss").drop_nulls().len().alias("n_scored"),
    )
    out = e.join(d, on="estimator", how="left")
    rank = {name: i for i, name in enumerate(order)}
    return out.with_columns(
        pl.col("estimator").replace_strict(rank, default=len(rank)).alias("_k")
    ).sort("_k").drop("_k")


def _fmt(v: object, kind: str) -> str:
    if v is None:
        return "–"
    x = float(v)  # type: ignore[arg-type]
    return {"pct": f"{x:.2%}", "f3": f"{x:.3f}", "f2": f"{x:.2f}", "int": f"{x:.0f}"}[kind]


COLUMNS = (("mean_frobenius", "Frobenius loss (mean)", "f3"),
           ("median_vfr_hrp", "VFR HRP (median)", "f3"),
           ("median_vfr_gmv", "VFR GMV (median)", "f3"),
           ("mean_gmv_vol", "GMV vol (mean, ann.)", "pct"),
           ("mean_turnover", "HRP turnover (mean / month)", "pct"),
           ("median_delta", "δ* (median)", "f3"),
           ("median_log10_cond", "log10 κ (median)", "f2"),
           ("median_factors", "MP factors (median)", "int"))


def _html_table(summary: pl.DataFrame) -> str:
    head = "".join(f"<th>{html_lib.escape(t)}</th>" for _, t, _ in COLUMNS)
    rows = []
    for r in summary.iter_rows(named=True):
        cells = "".join(f"<td>{_fmt(r[c], k)}</td>" for c, _, k in COLUMNS)
        rows.append(f"<tr><th scope='row'>{html_lib.escape(r['estimator'])}</th>{cells}</tr>")
    return (f"<table><thead><tr><th>Estimator</th>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


CSS = """
:root{--text:#191919;--muted:#666;--line:#e6e6e6;--bg:#fff}
body{background:var(--bg);color:var(--text);font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif;
max-width:1180px;margin:24px auto;padding:0 16px;line-height:1.45}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:32px 0 6px} p{color:var(--muted);margin:4px 0 12px}
.scroll{overflow-x:auto} table{border-collapse:collapse;font-size:13px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
thead th{color:var(--muted);font-weight:600} thead th:first-child{text-align:left} tbody th{text-align:left;font-weight:600}
"""


def main(argv: list[str] | None = None) -> int:
    a = _args(argv)
    t0 = time.perf_counter()
    history = covariance_history(a.assets, a.start, a.as_of, ESTIMATORS, window=a.window)
    t1 = time.perf_counter()
    evaluation = ex_post_evaluation(history, horizon=a.horizon, tree_variants=TREE_VARIANTS)
    t2 = time.perf_counter()
    diag = history.diagnostics_frame()
    order = [*ESTIMATORS, *TREE_VARIANTS]
    summary = summary_table(diag, evaluation, order)

    last = len(history.dates) - 1
    covs = dict(zip(history.labels, history.covariances[last], strict=True))
    current = hrp_allocation(a.assets, history.dates[last], window=a.window)
    entry = {
        x: next((d for d, row in zip(history.dates, history.covariances, strict=True)
                 if x in row[0].assets), None)
        for x in a.assets if x in LATE_ENTRANTS
    }

    sections = [
        ("Summary", "Means/medians over all month-end rebalances with a full 21-session "
         "evaluation block. VFR = realized / forecast portfolio variance (ideal 1). GMV is the "
         "unconstrained minimum-variance portfolio, the classic Ledoit-Wolf yardstick.", None),
        ("Spectrum", "Sample-correlation eigenvalues on the last rebalance against the two "
         "Marčenko-Pastur fits.", spectrum_figure(covs["Sample"])),
        ("Scree", "How each estimator reshapes the correlation spectrum.", scree_figure(covs)),
        ("Shrinkage", "Ledoit-Wolf / OAS intensity through time with the eligible universe "
         "(composite estimators share their base's δ*).",
         shrinkage_history_figure(diag, estimators=BASE_ONLY)),
        ("Conditioning", "", conditioning_history_figure(diag, estimators=order)),
        ("Denoising", "", correlation_comparison_figure(
            covs["Sample"], covs["LW-CC + denoise"], order=current.order,
            names=("Sample", "LW-CC + denoise"))),
        ("Detoning", "", correlation_comparison_figure(
            covs["Sample"], covs["LW-CC + denoise + detone"], order=current.order,
            names=("Sample", "Detoned"))),
        ("Ex-post accuracy", "", oos_loss_figure(evaluation, estimators=order)),
        ("Stability", "", hrp_stability_figure(evaluation, estimators=order)),
        ("Weights", "", weights_by_estimator_figure(evaluation, a.assets, estimators=order)),
    ]
    body: list[str] = [
        "<h1>Robust covariance — Phase 2 diagnostics</h1>",
        f"<p>{len(a.assets)} ETFs, {len(history.dates)} month-end rebalances "
        f"{history.dates[0]} to {history.dates[-1]}, {a.window}-session window, "
        f"{a.horizon}-session ex-post horizon. First month-end with each late entrant eligible: "
        + ", ".join(f"{k} {v}" for k, v in entry.items()) + ".</p>",
    ]
    first_fig = True
    for title, text, fig in sections:
        body.append(f"<h2>{html_lib.escape(title)}</h2>")
        if text:
            body.append(f"<p>{html_lib.escape(text)}</p>")
        if fig is None:
            body.append(f"<div class='scroll'>{_html_table(summary)}</div>")
        else:
            body.append(pio.to_html(fig, full_html=False, include_plotlyjs=first_fig,
                                    config={"responsive": True}))
            first_fig = False

    a.out.mkdir(parents=True, exist_ok=True)
    html_path = a.out / "risk_phase2.html"
    html_path.write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Robust Covariance Report</title><style>{CSS}</style></head><body>"
        + "\n".join(body) + "</body></html>",
        encoding="utf-8",
    )
    csv_path = a.out / "risk_estimators_history.csv"
    diag.join(evaluation, on=["date", "estimator"], how="full", coalesce=True).sort(
        ["date", "estimator"]).write_csv(csv_path, float_precision=10)

    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    pl.Config.set_tbl_formatting("ASCII_MARKDOWN")  # cp1252 consoles cannot print box chars
    print(f"Robust covariance report: {len(history.dates)} rebalances "
          f"{history.dates[0]} .. {history.dates[-1]}, window {a.window}, horizon {a.horizon}")
    print("First eligible month-end: " + ", ".join(f"{k} {v}" for k, v in entry.items()))
    with pl.Config(float_precision=4):
        print(summary.select(["estimator", *[c for c, _, _ in COLUMNS], "n_scored"]))
    print(f"estimates {t1 - t0:.1f}s, evaluation {t2 - t1:.1f}s")
    print(f"wrote {html_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
