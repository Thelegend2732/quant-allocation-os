"""Spec 09 §12.7: end-to-end on synthetic data, Spec 06 Rev 4 hook, real-cache smoke run (slow)."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pytest

from quant_os.optimizers import CVaRSpec, OptimizationInputs, RiskBudgetSpec
from quant_os.optimizers.base import ScenarioSet
from quant_os.optimizers.engine import allocate
from quant_os.simulation.backtest import build_pools, filter_panel, fit_garch_panel
from quant_os.simulation.episodes import STRESS_EPISODES, Episode, resolve_episode
from quant_os.simulation.horizon_risk import horizon_risk
from quant_os.simulation.regime_mc import MCSpec, simulate_paths
from quant_os.simulation.shocks import SHOCKS, apply_shock, reverse_stress
from quant_os.simulation.stress import stress_replay
from tests.opt_helpers import covariance

ASSETS = ("SPY", "IEF", "TLT", "HYG", "LQD", "EEM", "EMB", "DBC", "GLD", "SHY")
T = 2600
SESS = np.arange(np.datetime64("2012-01-02"), np.datetime64("2012-01-02") + T).astype("datetime64[D]")
RD = SESS[20::21]


def _lake(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = rng.standard_t(5, (T, 1)) * 0.008
    load = rng.uniform(-0.5, 1.0, (1, len(ASSETS)))
    r = f * load + rng.standard_t(6, (T, len(ASSETS))) * 0.004
    r[:300, 6] = np.nan  # EMB listed late
    p = rng.dirichlet(np.ones(3) * 0.5, RD.size)
    return r, p


def test_synthetic_end_to_end() -> None:
    r, p = _lake()
    lr = np.log1p(r)
    t_idx = int(np.searchsorted(SESS, RD[-2]))
    j = RD.size - 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, _ = fit_garch_panel(lr, t_idx, ASSETS)
        _, z, s2n = filter_panel(lr, t_idx, g)
        pools = build_pools(z, SESS, ASSETS, RD, p, j)
    assert pools.z.shape[0] == t_idx + 1 - 300 and np.isfinite(pools.z).all()
    w = np.full(len(ASSETS), 1 / len(ASSETS))
    ep = resolve_episode(Episode(key="x", reference="SPY", search_start=SESS[200].astype(dt.date),
                                 search_end=SESS[900].astype(dt.date)), SESS, r[:, 0])
    res = stress_replay(w, ASSETS, ep, SESS, r)
    assert np.isclose(res.contributions.sum(), res.cum_return)
    cov = np.cov(r[400:t_idx].T)
    shocks = [apply_shock(w, ASSETS, s, cov) for s in SHOCKS if set(s.assets) <= set(ASSETS)]
    assert len(shocks) >= 6 and all(np.isfinite(x.pnl) for x in shocks)
    assert reverse_stress(w, cov, 0.1).distance > 0
    for kernel in ("fhs", "gaussian"):
        extra = {"pools": pools} if kernel == "fhs" else {"mu": np.zeros((3, len(ASSETS))),
                                                          "cov": np.stack([cov] * 3)}
        paths = simulate_paths(MCSpec(kernel=kernel, n_paths=2000, seed=1), assets=ASSETS, q=p[j],
                               transmat=np.full((3, 3), 1 / 3), garch=g, sigma2_next=s2n, **extra)
        hr = horizon_risk(paths, w)
        assert all(x.es >= x.var for x in hr)
        es = {(x.h, x.alpha): x.es for x in hr}
        assert es[(63, 0.99)] > es[(1, 0.99)]


def test_spec06_rev4_regime_mc_scenarios_feed_optimizers() -> None:
    r, p = _lake(1)
    lr = np.log1p(r)
    t_idx = T - 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, _ = fit_garch_panel(lr, t_idx, ASSETS)
        _, z, s2n = filter_panel(lr, t_idx, g)
        pools = build_pools(z, SESS, ASSETS, RD, p, RD.size - 1)
    paths = simulate_paths(MCSpec(n_paths=3000, horizon=1, seed=2), assets=ASSETS, q=p[-1],
                           transmat=np.full((3, 3), 1 / 3), garch=g, sigma2_next=s2n, pools=pools)
    scen = ScenarioSet(values=paths.simple_horizon(1), assets=ASSETS, kind="regime_mc", n_obs=pools.z.shape[0],
                       seed=2)
    cov = covariance(np.cov(r[400:].T), ASSETS)
    inp = OptimizationInputs(universe=ASSETS, cov=cov, scenarios=scen)
    for spec in (CVaRSpec(), RiskBudgetSpec(risk_measure="es")):
        res = allocate(inp, spec)
        assert np.isclose(res.weights.sum(), 1.0) and np.all(res.weights >= -1e-9)


def test_default_scenario_source_unchanged() -> None:
    import inspect

    from quant_os.api.allocation import optimization_inputs

    assert inspect.signature(optimization_inputs).parameters["scenarios"].default == "historical"
    assert ScenarioSet(values=np.zeros((3, 2)), assets=("A", "B")).kind == "historical"


def test_episode_library() -> None:
    assert [e.key for e in STRESS_EPISODES] == ["gfc", "gfc_lehman", "euro_2011", "taper_2013", "q4_2018", "covid",
                                               "rates_2022", "tariffs_2025"]


@pytest.mark.slow
def test_real_cache_smoke() -> None:
    from quant_os.api.backtest import DEFAULT_CACHE_DIR, cache_path

    as_of = dt.date(2026, 12, 9)
    if not cache_path(as_of, DEFAULT_CACHE_DIR).exists():
        pytest.skip("no Phase 5 cache")
    from quant_os.api.stress import regime_mc_scenarios, stress_inputs

    inp = stress_inputs(as_of)
    assert inp.t == dt.date(2026, 11, 30) and inp.q_check < 1e-4
    sc = regime_mc_scenarios(as_of, inp.assets, n_paths=2000, inputs=inp)
    assert sc.kind == "regime_mc" and sc.values.shape == (2000, 14) and np.all(sc.values > -1)
