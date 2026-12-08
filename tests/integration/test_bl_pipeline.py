"""Spec 07 §13.5 (I1–I5): point-in-time Black-Litterman / mean-variance pipeline on fixture data."""

from __future__ import annotations

import datetime as dt
import warnings
from pathlib import Path

import numpy as np
import pytest

from quant_os.api import (
    allocation,
    allocation_histories,
    optimization_inputs,
    return_model,
    risk_free_at,
)
from quant_os.api.hrp import _db_sessions
from quant_os.data import ingest_fred, ingest_prices
from quant_os.data.settings import Settings
from quant_os.optimizers import (
    BlackLittermanSpec,
    CVaRSpec,
    EquilibriumSpec,
    GMVSpec,
    HistoricalMeanSpec,
    Idzorek,
    Leg,
    MeanVarianceSpec,
    SignalViewSpec,
    ViewSpec,
    constraint_preset,
)
from tests.conftest import API_KEY, WINDOW, make_payload
from tests.fred_fake import daily_rows

START, END = WINDOW
U = ("SPY", "TLT", "GLD", "EFA", "VNQ", "SHY", "IEF", "LQD")  # HYG absent ⇒ renormalized leg
T = dt.date(2020, 6, 30)
STATIC_FROM = dt.date(2020, 9, 1)
MACRO_W = 150  # z-score window that fits the 2-year fixture
VIEWS = (
    SignalViewSpec(name="momentum_xs", signal="momentum_xs", uncertainty=Idzorek(confidence=0.25)),
    SignalViewSpec(name="credit_carry", signal="credit_carry", params={"window": MACRO_W},
                   uncertainty=Idzorek(confidence=0.25)),
    SignalViewSpec(name="term_carry", signal="term_carry", params={"window": MACRO_W},
                   uncertainty=Idzorek(confidence=0.25)),
    ViewSpec(name="gold", kind="absolute", long=Leg(assets=("GLD",)), q_ann=0.02,
             uncertainty=Idzorek(confidence=0.25), effective_from=STATIC_FROM),
    ViewSpec(name="hyg_abs", kind="absolute", long=Leg(assets=("HYG",)), q_ann=0.03,
             effective_from=START),
)
BL = BlackLittermanSpec(views=VIEWS)
KW = {"scenarios": "none"}
SPECS = {"mv": MeanVarianceSpec(), "sharpe": MeanVarianceSpec(objective="max_sharpe")}
PRESETS = {"long_only": constraint_preset("long_only"), "policy": constraint_preset("policy")}


def _macro_rows(sessions, seed: int, base: float, vol: float, cut: dt.date | None = None):
    rng = np.random.default_rng(seed)
    v = base + np.cumsum(rng.normal(0, vol, len(sessions)))
    rows = daily_rows(sessions, list(v))
    if cut is not None:  # a "revision" of everything first published at or after cut
        rows = [{**r, "value": f"{float(r['value']) * 3 + 1:.4f}"} if r["realtime_start"] >= cut.isoformat()
                else r for r in rows]
    return rows


def _build(path: Path, fake_tiingo, provider, fake_fred, fred_provider, sessions,
           perturb_after: dt.date | None = None) -> Settings:
    s = Settings(_env_file=None, TIINGO_API_KEY=API_KEY, QOS_DATA_DIR=path)  # type: ignore[call-arg]
    for i, t in enumerate(U):  # 8 tickers (fixture setup)
        fake_tiingo.data[t] = make_payload(sessions, seed=i, start_price=50.0 + 25 * i,
                                           vol=0.002 if t == "SHY" else 0.01,
                                           perturb_after=perturb_after)
    ingest_prices(U, START, END, provider, settings=s)
    fake_fred.rows["DTB3"] = _macro_rows(sessions, 1, 1.5, 0.01, perturb_after)
    fake_fred.rows["BAA10Y"] = _macro_rows(sessions, 2, 2.0, 0.03, perturb_after)
    fake_fred.rows["T10Y2Y"] = _macro_rows(sessions, 3, 0.5, 0.03, perturb_after)
    ingest_fred(["DTB3", "BAA10Y", "T10Y2Y"], provider=fred_provider, settings=s)
    return s


@pytest.fixture
def db(tmp_path, fake_tiingo, provider, fake_fred, fred_provider, sessions) -> Settings:
    return _build(tmp_path / "a", fake_tiingo, provider, fake_fred, fred_provider, sessions)


def _histories(s: Settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return allocation_histories(U, dt.date(2020, 1, 1), END, SPECS, PRESETS, settings=s,
                                    return_model=BL, **KW)


def test_return_model_at_t(db) -> None:
    sessions = _db_sessions(db)
    inp = optimization_inputs(U, T, settings=db, mu=BL, **KW)
    rm = inp.returns
    assert rm is not None and rm.kind == "black_litterman" and rm.bl is not None
    assert rm.rf_daily == pytest.approx(risk_free_at(T, db, sessions))
    names = {r.name for r in rm.bl.views}
    assert {"momentum_xs", "credit_carry", "term_carry"} <= names
    assert "gold" not in names and "gold" not in rm.bl.dropped  # not yet effective (I2)
    assert rm.bl.dropped == {"hyg_abs": "leg_ineligible"}  # I3: absent asset ⇒ dropped
    credit = next(r for r in rm.bl.views if r.name == "credit_carry")
    assert credit.p == {"LQD": 1.0, "IEF": -1.0}  # I3: HYG renormalized out of the long leg
    np.testing.assert_allclose(inp.mu, rm.mu_excess + rm.rf_daily)
    res = allocation(U, T, MeanVarianceSpec(), PRESETS["policy"], settings=db, mu=BL, **KW)
    assert res.expected is not None and abs(res.weights.sum() - 1) <= 1e-8


def test_i1_no_look_ahead_prices_and_macro_vintages(db, tmp_path, fake_tiingo, provider, fake_fred,
                                                     fred_provider, sessions) -> None:
    """Perturb prices after T and every macro value first published at or after T."""
    rm_a = return_model(U, T, BL, cov=optimization_inputs(U, T, settings=db, **KW).cov, settings=db)
    hist_a = _histories(db)
    b = _build(tmp_path / "b", fake_tiingo, provider, fake_fred, fred_provider, sessions,
               perturb_after=T)
    rm_b = return_model(U, T, BL, cov=optimization_inputs(U, T, settings=b, **KW).cov, settings=b)
    assert rm_a.bl is not None and rm_b.bl is not None
    np.testing.assert_array_equal(rm_a.mu_excess, rm_b.mu_excess)
    np.testing.assert_array_equal(rm_a.cov_posterior, rm_b.cov_posterior)
    assert rm_a.rf_daily == rm_b.rf_daily
    assert [v.q_ann for v in rm_a.bl.views] == [v.q_ann for v in rm_b.bl.views]
    hist_b = _histories(b)
    changed = 0
    for key, h in hist_a.items():
        h2 = hist_b[key]
        past = h.dates <= np.datetime64(T)
        assert past.sum() >= 1
        np.testing.assert_array_equal(h.weights[past], h2.weights[past])
        np.testing.assert_array_equal(h.turnover[past], h2.turnover[past])
        changed += int(not np.allclose(h.weights[~past], h2.weights[~past]))
    assert changed > 0


def test_macro_value_released_at_t_is_not_used_at_t(db, tmp_path, fake_tiingo, provider, fake_fred,
                                                     fred_provider, sessions) -> None:
    """A value published on T (κ(T) = T − 1 day) is first usable at T+1 (Spec 00 §4.4)."""
    t_next = dt.date(2020, 7, 1)
    b = _build(tmp_path / "c", fake_tiingo, provider, fake_fred, fred_provider, sessions,
               perturb_after=dt.date(2020, 6, 29))  # rows published from 2020-06-30 change
    cov = optimization_inputs(U, T, settings=db, **KW).cov
    a_t = return_model(U, T, BL, cov=cov, settings=db)
    b_t = return_model(U, T, BL, cov=cov, settings=b)
    q = lambda rm: {v.name: v.q_ann for v in rm.bl.views}  # noqa: E731
    assert q(a_t)["credit_carry"] == q(b_t)["credit_carry"]
    cov2 = optimization_inputs(U, t_next, settings=db, **KW).cov
    assert q(return_model(U, t_next, BL, cov=cov2, settings=db))["credit_carry"] != \
        q(return_model(U, t_next, BL, cov=cov2, settings=b))["credit_carry"]


def test_i2_static_view_effective_date(db) -> None:
    hist = _histories(db)
    h = hist[("mv", "long_only")]
    for d, r in zip(h.dates.astype(dt.date), h.results, strict=True):
        rm_views = r.params["return_model"]
        assert rm_views is not None
    rms = {d: return_model(U, d, BL, cov=optimization_inputs(U, d, settings=db, **KW).cov, settings=db)
           for d in (dt.date(2020, 8, 31), dt.date(2020, 9, 30))}
    assert "gold" not in {v.name for v in rms[dt.date(2020, 8, 31)].bl.views}
    assert "gold" in {v.name for v in rms[dt.date(2020, 9, 30)].bl.views}


def test_i4_backward_compatibility(db) -> None:
    plain = optimization_inputs(U, T, settings=db, **KW)
    assert plain.returns is None and plain.mu is None
    hist_mu = optimization_inputs(U, T, settings=db, mu="historical", scenarios="historical",
                                  scenario_window=300)
    assert hist_mu.returns is None and hist_mu.mu is not None
    assert allocation(U, T, GMVSpec(), settings=db, **KW).expected is None


def test_i5_mean_cvar_with_bl_returns(db) -> None:
    inp = optimization_inputs(U, T, settings=db, mu=BL, scenarios="historical", scenario_window=300)
    from quant_os.optimizers import allocate

    base = allocate(inp, CVaRSpec(alpha=0.9))
    tgt = float(inp.mu @ base.weights[[U.index(a) for a in inp.cov.assets]]) * 252
    hi = allocate(inp, CVaRSpec(alpha=0.9, min_return=tgt + 0.01))
    assert hi.expected is not None
    assert hi.expected.portfolio_total_ann >= tgt + 0.01 - 1e-7


def test_historical_model_waits_for_its_window(db) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = allocation_histories(U, dt.date(2020, 1, 1), END, {"mv": MeanVarianceSpec(risk_aversion=5.0)},
                                 {"lo": PRESETS["long_only"]}, settings=db,
                                 return_model=HistoricalMeanSpec(window=300), **KW)
    dates = h[("mv", "lo")].dates
    assert dates[0] > np.datetime64("2020-01-31")  # needs 300 sessions of history
    eq = return_model(U, T, EquilibriumSpec(), cov=optimization_inputs(U, T, settings=db, **KW).cov,
                      settings=db)
    assert eq.kind == "equilibrium" and eq.bl is not None and eq.bl.k == 0
