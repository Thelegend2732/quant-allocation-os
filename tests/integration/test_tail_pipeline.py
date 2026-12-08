"""Spec 05 §11.7 I1–I4 and Spec 02 Rev 3 R3: PIT dependence / tail-risk pipeline."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

from quant_os.api import (
    dependence_history,
    hrp_allocation,
    log_window,
    tail_risk_history,
    var_backtest,
)
from quant_os.core.errors import NumericalWarning
from quant_os.data import ingest_prices
from quant_os.data.loaders import load_returns
from quant_os.risk import (
    MarginSpec,
    TailRiskSpec,
    estimation_window,
    sample_covariance,
    tail_dependence,
    tail_risk,
)
from tests.conftest import TICKERS, WINDOW, make_payload

START, END = WINDOW
T = dt.date(2020, 6, 30)
WIN = 252
P = 0.10  # k = 25 at T = 252 (Spec 05 E3)
SPEC = TailRiskSpec(n_paths=2000, margins=MarginSpec(tail_fraction=0.15))


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        yield


@pytest.fixture
def loaded(fake_tiingo, provider, settings):
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    return fake_tiingo


def _perturb_after(fake, provider, settings, sessions, t: dt.date) -> None:
    for i, tk in enumerate(TICKERS):
        fake.data[tk] = make_payload(sessions, seed=i, start_price=50.0 + 25 * i, perturb_after=t)
    ingest_prices(TICKERS, START, END, provider, settings=settings)


def test_i1_dependence_and_tail_risk_do_not_see_the_future(loaded, provider, settings, sessions) -> None:
    win_b = log_window(TICKERS, T, WIN, settings)
    td_b = tail_dependence(win_b, p=P, archimedean=False)
    tr_b = tail_risk(win_b, np.full(5, 0.2), SPEC)
    hist_b = dependence_history(TICKERS, dt.date(2020, 1, 1), END, window=WIN, p=P,
                                archimedean=False, settings=settings)
    risk_b = tail_risk_history(TICKERS, dt.date(2020, 1, 1), END, window=WIN, spec=SPEC,
                               settings=settings)
    _perturb_after(loaded, provider, settings, sessions, T)
    win_a = log_window(TICKERS, T, WIN, settings)
    td_a = tail_dependence(win_a, p=P, archimedean=False)
    tr_a = tail_risk(win_a, np.full(5, 0.2), SPEC)
    hist_a = dependence_history(TICKERS, dt.date(2020, 1, 1), END, window=WIN, p=P,
                                archimedean=False, settings=settings)
    risk_a = tail_risk_history(TICKERS, dt.date(2020, 1, 1), END, window=WIN, spec=SPEC,
                               settings=settings)

    np.testing.assert_array_equal(win_b.values, win_a.values)
    for f in ("tau", "empirical_lower", "excess_lower", "t_lambda"):
        np.testing.assert_array_equal(getattr(td_b, f), getattr(td_a, f))
    assert td_b.t_copula.nu == td_a.t_copula.nu
    assert tr_b.results == tr_a.results
    changed = False
    for d, rb, ra in zip(hist_b.dates, hist_b.results, hist_a.results, strict=True):
        if d <= T:
            np.testing.assert_array_equal(rb.empirical_lower, ra.empirical_lower)
            assert rb.t_copula.nu == ra.t_copula.nu
        else:
            changed |= not np.array_equal(rb.empirical_lower, ra.empirical_lower)
    assert changed
    fb, fa = risk_b.frame(), risk_a.frame()
    past = pl.col("date") <= T
    assert fb.filter(past).equals(fa.filter(past))
    assert not fb.filter(~past).equals(fa.filter(~past))


def test_i1_var_backtest_scores_move_but_forecasts_do_not(loaded, provider, settings, sessions) -> None:
    risk = tail_risk_history(TICKERS, dt.date(2020, 4, 1), T, window=WIN, spec=SPEC,
                             settings=settings)
    det_b, summ_b = var_backtest(risk, settings=settings)
    _perturb_after(loaded, provider, settings, sessions, T)
    risk2 = tail_risk_history(TICKERS, dt.date(2020, 4, 1), T, window=WIN, spec=SPEC,
                              settings=settings)
    det_a, _ = var_backtest(risk2, settings=settings)
    assert det_b["var"].equals(det_a["var"])
    june = pl.col("date") == T
    assert not det_b.filter(june)["realized_loss"].equals(det_a.filter(june)["realized_loss"])
    may = pl.col("date") == dt.date(2020, 5, 29)
    assert det_b.filter(may)["realized_loss"].equals(det_a.filter(may)["realized_loss"])
    assert set(summ_b.columns) >= {"n", "n_exceed", "rate", "kupiec_lr", "kupiec_p"}


def test_i2_late_entrant(fake_tiingo, provider, settings, sessions) -> None:
    listing = dt.date(2019, 7, 10)
    fake_tiingo.data["VNQ"] = fake_tiingo.data["VNQ"].filter(
        pl.col("date").str.slice(0, 10) >= listing.isoformat())
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    # p = 0.12: the entry window loses its leading-NaN rows (T < 250), so k stays ≥ 25.
    hist = dependence_history(TICKERS, dt.date(2020, 1, 1), END, window=WIN, p=0.12,
                              archimedean=False, settings=settings)
    present = ["VNQ" in td.assets for td in hist.results]
    first = present.index(True)
    assert not any(present[:first]) and all(present[first:])
    assert hist.results[0].excluded == {"VNQ": "coverage"}
    assert hist.results[first].n_obs < WIN and hist.results[first - 1].n_obs == WIN
    assert hist.results[first - 1].empirical_lower.shape == (4, 4)
    assert hist.results[first].empirical_lower.shape == (5, 5)
    risk = tail_risk_history(TICKERS, dt.date(2020, 1, 1), dt.date(2020, 3, 31), window=WIN,
                             spec=SPEC, settings=settings)
    frame = risk.frame()
    assert (frame.filter(pl.col("portfolio") == "hrp")["w_VNQ"] == 0.0).all() or first <= 2
    assert frame["weight_dropped"].min() >= 0.0


def test_i3_backward_compatibility_rev3(loaded, settings) -> None:
    panel = load_returns(TICKERS, dt.date(2019, 7, 1), T, kind="simple", as_of=T, settings=settings)
    w_default = estimation_window(panel, T, WIN)
    w_explicit = estimation_window(panel, T, WIN, kind="simple")
    np.testing.assert_array_equal(w_default.values, w_explicit.values)
    assert w_default.kind == "simple"
    np.testing.assert_array_equal(sample_covariance(w_default).matrix,
                                  sample_covariance(w_explicit).matrix)
    from quant_os.optimizers import hrp_weights
    hrp = hrp_allocation(TICKERS, T, settings=settings)
    assert np.array_equal(hrp.weights, hrp_weights(sample_covariance(w_default), as_of=T).weights)
    logw = log_window(TICKERS, T, WIN, settings)
    np.testing.assert_array_equal(logw.dates, w_default.dates)
    np.testing.assert_allclose(np.expm1(logw.values), w_default.values, rtol=1e-12, atol=1e-15)


def test_i4_seeded_reproducibility(loaded, settings) -> None:
    a = tail_risk_history(TICKERS, dt.date(2020, 5, 1), T, window=WIN, spec=SPEC, settings=settings)
    b = tail_risk_history(TICKERS, dt.date(2020, 5, 1), T, window=WIN, spec=SPEC, settings=settings)
    assert a.frame().equals(b.frame())
    hist = dependence_history(TICKERS, dt.date(2020, 5, 1), T, window=WIN, p=P, settings=settings)
    pairs = hist.pairs_frame()
    assert pairs.height == 2 * 10 and pairs["bivariate_family"].null_count() == 0
    assert hist.summary_frame().height == 2
