"""Point-in-time covariance history and ex-post estimator evaluation (Spec 04 §9.4, §10).

I/O happens here; the math lives in ``quant_os.risk``. Decision-time estimates use
``load_returns(as_of=t_k)`` at every rebalance date (strict PIT, Spec 02 Q8). The
ex-post evaluation loads one *final* panel to score those estimates on the next
``horizon`` sessions — look-ahead by design, never fed back into an estimate.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

from quant_os.api.hrp import _db_sessions, month_end_sessions
from quant_os.core.constants import DEFAULT_COV_WINDOW, EVAL_HORIZON
from quant_os.core.errors import NumericalError
from quant_os.data.calendar import shift_sessions
from quant_os.data.loaders import load_returns
from quant_os.data.settings import Settings
from quant_os.optimizers.hrp import hrp_weights
from quant_os.risk.covariance import Covariance, cov_to_corr, estimation_window
from quant_os.risk.estimators import estimate_covariance
from quant_os.risk.evaluation import (
    frobenius_loss,
    gmv_weights,
    realized_covariance,
    realized_volatility,
    turnover,
    variance_forecast_ratio,
)
from quant_os.risk.specs import CovarianceSpec


class RiskHistory(BaseModel):
    """Covariance estimates per rebalance date and estimator.

    ``covariances[k][e]`` is estimator ``labels[e]`` on the window ending ``dates[k]``.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: tuple[dt.date, ...]
    assets: tuple[str, ...]
    labels: tuple[str, ...]
    specs: tuple[CovarianceSpec, ...]
    covariances: tuple[tuple[Covariance, ...], ...]
    window: int

    @model_validator(mode="after")
    def _check(self) -> RiskHistory:
        if len(self.labels) != len(self.specs) or len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must be unique and match specs")
        if len(self.covariances) != len(self.dates) or any(
            len(row) != len(self.labels) for row in self.covariances
        ):
            raise ValueError("covariances must be (len(dates), len(labels))")
        return self

    def diagnostics_frame(self) -> pl.DataFrame:
        """Long frame ``date | estimator | n_assets | n_obs | n_eff | q | shrinkage | ...``."""
        rows: list[dict[str, Any]] = []
        for d, row in zip(self.dates, self.covariances, strict=True):
            for label, cov in zip(self.labels, row, strict=True):
                g = cov.diagnostics
                assert g is not None
                rows.append({
                    "date": d, "estimator": label, "n_assets": len(cov.assets),
                    "n_obs": g.n_obs, "n_eff": g.n_eff, "q": g.q, "shrinkage": g.shrinkage,
                    "mp_sigma2": g.mp_sigma2, "lambda_plus": g.lambda_plus,
                    "n_factors": g.n_factors, "condition": g.condition_final,
                    "effective_rank": g.effective_rank, "is_singular": cov.is_singular,
                })
        return pl.DataFrame(rows, infer_schema_length=None)


def covariance_history(
    assets: Sequence[str],
    start: dt.date,
    end: dt.date,
    estimators: Mapping[str, CovarianceSpec],
    *,
    window: int = DEFAULT_COV_WINDOW,
    rebalance: Literal["M"] = "M",
    on_degenerate: Literal["raise", "exclude"] = "raise",
    settings: Settings | None = None,
) -> RiskHistory:
    """Every estimator on the PIT window ending at each month-end session in ``[start, end]``.

    Each date reloads data with ``as_of=t_k``; all estimators share that window, so
    they differ only by the estimator.
    """
    if rebalance != "M":
        raise ValueError(f"only monthly rebalance ('M') is supported, got {rebalance!r}")
    if not estimators:
        raise ValueError("at least one estimator is required")
    settings = settings or Settings()
    sessions = _db_sessions(settings)
    dates = month_end_sessions(start, end)
    if not dates:
        raise ValueError(f"no month-end session between {start} and {end}")
    labels = tuple(estimators)
    specs = tuple(estimators.values())
    rows: list[tuple[Covariance, ...]] = []
    # Loop over rebalance dates (~12/year) and over a handful of estimators: small
    # discrete sets (ARCHITECTURE.md); every estimate inside is vectorized.
    for t in dates:
        lo = shift_sessions(sessions, t, window - 1)
        panel = load_returns(assets, lo, t, kind="simple", as_of=t, settings=settings)
        win = estimation_window(panel, t, window)
        rows.append(tuple(estimate_covariance(win, s, on_degenerate=on_degenerate) for s in specs))
    return RiskHistory(dates=tuple(dates), assets=tuple(assets), labels=labels, specs=specs,
                       covariances=tuple(rows), window=window)


def _future_block(
    panel_dates: np.ndarray, panel_values: np.ndarray, columns: Sequence[str],
    t: dt.date, assets: Sequence[str], horizon: int,
) -> np.ndarray | None:
    """The next ``horizon`` sessions strictly after ``t`` for ``assets`` (complete rows)."""
    pos = {c: i for i, c in enumerate(columns)}
    lo = int(np.searchsorted(panel_dates, np.datetime64(t, "D"), side="right"))
    block = panel_values[lo:lo + horizon][:, [pos[a] for a in assets]]
    if block.shape[0] < horizon:
        return None
    block = block[~np.isnan(block).any(axis=1)]
    return block if block.shape[0] >= 2 else None


def ex_post_evaluation(
    history: RiskHistory,
    *,
    horizon: int = EVAL_HORIZON,
    tree_variants: Mapping[str, tuple[str, str]] | None = None,
    settings: Settings | None = None,
    **hrp_kwargs: Any,
) -> pl.DataFrame:
    """Score each estimate on the following ``horizon`` sessions (Spec 04 §10.2, Q12).

    For every date and estimator: relative Frobenius loss vs the realized covariance,
    variance-forecast ratio of the HRP and GMV portfolios, GMV realized annualized
    volatility, HRP one-way turnover vs the previous rebalance, and the HRP weights.
    ``tree_variants`` adds HRP rows that bisect with one estimator and build the tree
    with another: ``{name: (bisection_label, tree_label)}`` (Spec 02 Rev 2 R3).

    The future block comes from a single panel loaded ``as_of`` the last session in
    the database — this is ex-post scoring, never an input to an estimate.
    """
    settings = settings or Settings()
    sessions = _db_sessions(settings)
    last = sessions[-1]
    first = shift_sessions(sessions, history.dates[0], 0)
    panel = load_returns(history.assets, first, last, kind="simple", as_of=last, settings=settings)
    pdates = panel.dates.astype("datetime64[D]")
    variants: dict[str, tuple[str, str | None]] = {lab: (lab, None) for lab in history.labels}
    for name, pair in (tree_variants or {}).items():
        variants[name] = pair
    idx = {lab: i for i, lab in enumerate(history.labels)}
    prev: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    # Loop over rebalance dates x estimator variants (small discrete sets).
    for d, covs in zip(history.dates, history.covariances, strict=True):
        for name, (bis, tree) in variants.items():
            cov = covs[idx[bis]]
            cc = None if tree is None else cov_to_corr(covs[idx[tree]].matrix)[0]
            hrp = hrp_weights(cov, as_of=d, clustering_corr=cc, **hrp_kwargs)
            w_full = np.asarray(hrp.weights)
            pos = {a: i for i, a in enumerate(hrp.assets)}
            w_cov = w_full[[pos[a] for a in cov.assets]]
            fut = _future_block(pdates, panel.values, panel.columns, d, cov.assets, horizon)
            row: dict[str, Any] = {
                "date": d, "estimator": name, "n_assets": len(cov.assets),
                "hrp_turnover": turnover(prev[name], w_full) if name in prev else None,
                "frobenius_loss": None, "vfr_hrp": None, "vfr_gmv": None, "gmv_vol": None,
            }
            prev[name] = w_full
            if fut is not None:
                real = realized_covariance(fut)
                row["frobenius_loss"] = frobenius_loss(cov, real)
                row["vfr_hrp"] = variance_forecast_ratio(w_cov, cov, fut)
                try:
                    w_gmv = gmv_weights(cov)
                except NumericalError:  # detoned (singular by construction): no GMV
                    w_gmv = None
                if w_gmv is not None:
                    row["vfr_gmv"] = variance_forecast_ratio(w_gmv, cov, fut)
                    row["gmv_vol"] = realized_volatility(w_gmv, fut)
            row.update({f"w_{a}": float(w) for a, w in zip(hrp.assets, w_full, strict=True)})
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)
