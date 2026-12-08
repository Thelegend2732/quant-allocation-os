"""Spec 05 §11.1 P1–P8, §11.2 L1–L2 and §11.6 dirty data for rank-based dependence."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy import stats

from quant_os.core.constants import TAIL_GRID
from quant_os.core.errors import DegenerateAssetError, InsufficientDataError, NumericalWarning
from quant_os.data.models import ReturnPanel
from quant_os.risk import (
    empirical_tail_dependence,
    estimation_window,
    estimate_covariance,
    fit_copula,
    gaussian_tail_concentration,
    kendall_tau_matrix,
    pseudo_observations,
    sample_covariance,
    t_tail_dependence,
    tail_dependence,
    tau_to_rho,
)
from quant_os.risk.copulas import fit_archimedean
from tests.tail_helpers import equicorr, log_window, names, t_sample

PROP = settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
P = 0.05


def _sample(t: int, n: int, seed: int) -> np.ndarray:
    return 0.01 * t_sample(t, equicorr(n, 0.4), 4.0, seed)


# ───────────────────────── P1–P3: ranks and pseudo-observations ─────────────────────────

INCREASING = {
    "exp": np.exp,
    "cube": lambda x: x**3,
    "x+x3": lambda x: x + x**3,
    "affine": lambda x: 3.0 + 7.5 * x,
    "log1p": lambda x: np.log1p(np.clip(x, -0.5, None)),
}


@PROP
@given(seed=st.integers(0, 10_000), n=st.integers(2, 6), f=st.sampled_from(sorted(INCREASING)))
def test_p1_invariance_under_increasing_transforms(seed: int, n: int, f: str) -> None:
    x = _sample(300, n, seed)
    y = INCREASING[f](x)
    a, b = pseudo_observations(log_window(x)), pseudo_observations(log_window(y))
    np.testing.assert_array_equal(a.ranks, b.ranks)
    np.testing.assert_array_equal(a.u, b.u)
    np.testing.assert_array_equal(kendall_tau_matrix(a.values), kendall_tau_matrix(b.values))
    ea, eb = empirical_tail_dependence(a, 0.1), empirical_tail_dependence(b, 0.1)
    np.testing.assert_array_equal(ea.lower, eb.lower)
    np.testing.assert_array_equal(ea.upper, eb.upper)
    for fam in ("gaussian", "student_t"):
        from quant_os.risk import CopulaSpec
        spec = CopulaSpec(family=fam, corr_method="kendall")
        fa, fb = fit_copula(a, spec), fit_copula(b, spec)
        np.testing.assert_array_equal(fa.corr, fb.corr)
        assert fa.loglik == fb.loglik


def test_p1_log_and_simple_returns_give_identical_dependence() -> None:
    """Spec 05 §3: the copula does not care which return type was ranked."""
    r = _sample(400, 4, 7)
    simple = np.expm1(r)
    w_log, w_simple = log_window(r), log_window(np.log1p(simple))
    td_a = tail_dependence(w_log, p=0.1, archimedean=False)
    td_b = tail_dependence(log_window(simple), p=0.1, archimedean=False)  # ranks of R
    for f in ("tau", "empirical_lower", "empirical_upper", "excess_lower", "t_lambda"):
        np.testing.assert_array_equal(getattr(td_a, f), getattr(td_b, f))
    assert td_a.t_copula.nu == td_b.t_copula.nu
    np.testing.assert_array_equal(pseudo_observations(w_log).u, pseudo_observations(w_simple).u)


@PROP
@given(seed=st.integers(0, 10_000), grid=st.sampled_from([1e-3, 1e-4]))
@pytest.mark.filterwarnings("ignore::quant_os.core.errors.NumericalWarning")
def test_p2_decreasing_transform_flips_ranks_exactly_with_ties(seed: int, grid: float) -> None:
    x = np.round(_sample(250, 3, seed) / grid) * grid  # ties on a price grid
    a = pseudo_observations(log_window(x))
    y = x.copy()
    y[:, 0] = -y[:, 0]
    b = pseudo_observations(log_window(y))
    np.testing.assert_array_equal(b.ranks[:, 0], 251.0 - a.ranks[:, 0])  # exact on mid-ranks
    np.testing.assert_allclose(b.u[:, 0], 1.0 - a.u[:, 0], rtol=0, atol=2e-16)
    ta, tb = kendall_tau_matrix(a.values), kendall_tau_matrix(b.values)
    np.testing.assert_allclose(tb[0, 1:], -ta[0, 1:], rtol=0, atol=1e-15)
    both = pseudo_observations(log_window(-x))
    ea, eb = empirical_tail_dependence(a, 0.1), empirical_tail_dependence(both, 0.1)
    np.testing.assert_array_equal(ea.lower, eb.upper)
    np.testing.assert_array_equal(ea.upper, eb.lower)


@PROP
@given(seed=st.integers(0, 10_000), t=st.integers(30, 400), n=st.integers(1, 5))
def test_p3_pseudo_observations(seed: int, t: int, n: int) -> None:
    x = _sample(t, n, seed)
    po = pseudo_observations(log_window(x))
    assert ((po.u > 0) & (po.u < 1)).all()
    np.testing.assert_allclose(po.u.mean(axis=0), 0.5, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(np.sort(po.ranks, axis=0),
                                  np.tile(np.arange(1, t + 1, dtype=float)[:, None], (1, n)))
    np.testing.assert_array_equal(po.tie_fraction, 0.0)
    assert not po.u.flags.writeable


# ───────────────────────── P4–P6: comonotonic, countermonotonic, symmetry ─────────────────────────


def test_p4_comonotonic_pair() -> None:
    x = _sample(1000, 1, 3)[:, 0]
    w = log_window(np.column_stack([x, np.exp(x) + x**3]))
    po = pseudo_observations(w)
    assert kendall_tau_matrix(po.values)[0, 1] == 1.0
    for p in TAIL_GRID:
        e = empirical_tail_dependence(po, p, min_count=1)
        assert e.lower[0, 1] == 1.0 and e.upper[0, 1] == 1.0
    lam = t_tail_dependence(tau_to_rho(1.0) * (1 - 1e-8), 2.0)
    fit = fit_copula(po)
    assert float(t_tail_dependence(fit.corr[0, 1], fit.nu)) >= 1 - 1e-4
    assert lam >= 1 - 1e-4
    arch = fit_archimedean(po.u, "clayton")
    assert arch.reason == "comonotonic" and arch.theta == np.inf and arch.lambda_lower == 1.0


def test_p5_countermonotonic_pair() -> None:
    x = _sample(1000, 1, 4)[:, 0]
    po = pseudo_observations(log_window(np.column_stack([x, -np.exp(x)])))
    assert kendall_tau_matrix(po.values)[0, 1] == -1.0
    for p in TAIL_GRID:
        e = empirical_tail_dependence(po, p, min_count=1)
        assert e.lower[0, 1] == 0.0 and e.upper[0, 1] == 0.0
    for fam in ("clayton", "gumbel", "survival_gumbel"):
        f = fit_archimedean(po.u, fam)
        assert not f.applicable and f.reason == "negative_dependence" and np.isnan(f.lambda_lower)
    fit = fit_copula(po)
    assert float(t_tail_dependence(fit.corr[0, 1], fit.nu)) < 1e-6


@PROP
@given(seed=st.integers(0, 10_000), n=st.integers(2, 6))
def test_p6_symmetry_bounds_and_permutation(seed: int, n: int) -> None:
    x = _sample(500, n, seed)
    po = pseudo_observations(log_window(x))
    e = empirical_tail_dependence(po, 0.1)
    tau = kendall_tau_matrix(po.values)
    for m in (e.lower, e.upper):
        np.testing.assert_array_equal(m, m.T)
        np.testing.assert_array_equal(np.diag(m), 1.0)
        assert ((m >= 0) & (m <= 1)).all()
    assert ((tau >= -1) & (tau <= 1)).all() and (np.diag(tau) == 1).all()
    perm = np.random.default_rng(seed).permutation(n)
    po_p = pseudo_observations(log_window(x[:, perm]))
    e_p = empirical_tail_dependence(po_p, 0.1)
    np.testing.assert_array_equal(e_p.lower, e.lower[np.ix_(perm, perm)])
    np.testing.assert_allclose(kendall_tau_matrix(po_p.values), tau[np.ix_(perm, perm)],
                               rtol=0, atol=1e-15)


# ───────────────────────── P7–P8: tau and Gaussian benchmark ─────────────────────────


def _tau_sign_product(x: np.ndarray) -> np.ndarray:
    """Vectorized τ_b over all observation pairs (test-only reference, O(T²N))."""
    i, j = np.triu_indices(x.shape[0], 1)
    s = np.sign(x[i] - x[j])
    n0 = s.shape[0]
    ties = n0 - (s != 0).sum(axis=0)
    num = s.T @ s
    den = np.sqrt(np.outer(n0 - ties, n0 - ties))
    return num / den


@pytest.mark.parametrize("grid", [None, 1e-3])
def test_p7_kendall_matches_scipy_and_sign_product(grid: float | None) -> None:
    x = _sample(300, 4, 11)
    if grid:
        x = np.round(x / grid) * grid
    tau = kendall_tau_matrix(x)
    np.testing.assert_allclose(tau, _tau_sign_product(x), rtol=0, atol=1e-12)
    for i in range(4):
        for j in range(i + 1, 4):
            ref = stats.kendalltau(x[:, i], x[:, j], variant="b").statistic
            assert abs(tau[i, j] - ref) < 1e-12


def test_p8_gaussian_benchmark() -> None:
    rho = np.array([-0.99, -0.4, 0.0, 0.3, 0.5, 0.8, 0.99])
    for p in (0.01, 0.05, 0.1, 0.3):
        got = gaussian_tail_concentration(rho, p)
        h = stats.norm.ppf(p)
        ref = np.array([stats.multivariate_normal(cov=[[1, r], [r, 1]]).cdf([h, h]) / p
                        for r in rho])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6)  # Genz cdf tolerance
        assert abs(float(gaussian_tail_concentration(0.0, p)) - p) < 1e-14
        assert np.all(np.diff(got) > 0)
    assert abs(float(gaussian_tail_concentration(1.0, 0.05)) - 1.0) < 1e-12
    assert float(gaussian_tail_concentration(-1.0, 0.05)) == 0.0
    small = [float(gaussian_tail_concentration(0.7, p)) for p in (1e-2, 1e-4, 1e-8, 1e-12)]
    assert np.all(np.diff(small) < 0) and small[-1] < 0.02  # asymptotic independence
    # spec §7.2 reference values at p = 0.05
    np.testing.assert_allclose(gaussian_tail_concentration(np.array([0.3, 0.5, 0.8]), 0.05),
                               [0.14269, 0.24379, 0.49514], atol=1e-5)


# ───────────────────────── L1–L2: closed-form limits ─────────────────────────


def test_l1_t_tail_dependence_limits_and_reference_values() -> None:
    refs = {(0.5, 4): 0.25317, (0.5, 50): 0.00014, (0.8, 5): 0.44542, (0.3, 10): 0.03319}
    for (r, nu), v in refs.items():
        assert abs(float(t_tail_dependence(r, nu)) - v) < 1e-5
    assert float(t_tail_dependence(0.5, 1e4)) < 1e-6
    assert float(t_tail_dependence(1.0 - 1e-12, 4)) > 1 - 1e-5
    assert float(t_tail_dependence(-1.0, 4)) == 0.0


@PROP
@given(r1=st.floats(-0.95, 0.95), dr=st.floats(0.01, 0.04), nu=st.floats(2.0, 40.0))
def test_l1_t_tail_dependence_monotone(r1: float, dr: float, nu: float) -> None:
    assert t_tail_dependence(r1 + dr, nu) > t_tail_dependence(r1, nu)
    assert t_tail_dependence(r1, nu + 1.0) < t_tail_dependence(r1, nu)


def test_l2_archimedean_limits() -> None:
    u = np.random.default_rng(0).uniform(0.01, 0.99, size=(200, 2))
    u = np.sort(u, axis=0)  # comonotone-ish but finite τ < 1
    for tau, lo in ((1e-6, 0.0), (0.999, 1.0)):
        c = fit_archimedean(u, "clayton", tau=tau)
        assert abs(c.lambda_lower - lo) < 1e-3 or (tau > 0.9 and c.lambda_lower > 0.99)
    g1 = fit_archimedean(u, "gumbel", tau=0.0)
    assert g1.theta == 1.0 and g1.lambda_upper == 0.0
    g = fit_archimedean(u, "gumbel", tau=0.999)
    assert g.lambda_upper > 0.99 and g.lambda_lower == 0.0


# ───────────────────────── dirty data (CLAUDE.md rule 4) ─────────────────────────


def _log_panel(values: np.ndarray, cols: tuple[str, ...]) -> ReturnPanel:
    t = values.shape[0]
    dates = (np.datetime64("2010-01-01") + np.arange(t).astype("timedelta64[D]")).astype(
        "datetime64[D]")
    return ReturnPanel(dates=dates, columns=cols, values=values, kind="log")


def test_d1_nan_panels_through_estimation_window() -> None:
    import datetime as dt
    x = _sample(800, 4, 5)
    x[:30, 0] = np.nan       # leading: asset fails coverage in a short window
    x[-3:, 1] = np.nan       # trailing
    x[400, 2] = np.nan       # interior: row dropped by complete case
    panel = _log_panel(x, names(4))
    end = dt.date(2012, 3, 10)  # last panel date (2010-01-01 + 799 days)
    win = estimation_window(panel, end, 756, kind="log")
    assert win.kind == "log" and np.isfinite(win.values).all()
    td = tail_dependence(win, archimedean=False)
    assert set(td.assets) == set(win.assets)
    short = estimation_window(panel, end, 100, kind="log", min_obs=60)
    assert "A00" in short.assets  # leading NaNs are outside the last 100 rows


def test_d1_kind_mismatch_and_rev3_compatibility() -> None:
    import datetime as dt
    x = _sample(300, 3, 6)
    panel_log = _log_panel(x, names(3))
    panel_simple = ReturnPanel(dates=panel_log.dates, columns=names(3), values=np.expm1(x),
                               kind="simple")
    end = dt.date(2011, 1, 1)
    w_simple = estimation_window(panel_simple, end, 252)
    w_log = estimation_window(panel_log, end, 252, kind="log")
    assert w_simple.kind == "simple" and w_log.kind == "log"
    np.testing.assert_array_equal(w_simple.dates, w_log.dates)
    assert w_simple.assets == w_log.assets
    with pytest.raises(TypeError):
        estimation_window(panel_log, end, 252)  # default kind="simple"
    with pytest.raises(TypeError):
        estimation_window(panel_simple, end, 252, kind="log")
    with pytest.raises(TypeError):
        sample_covariance(w_log)
    with pytest.raises(TypeError):
        estimate_covariance(w_log)
    with pytest.raises(TypeError):  # D10
        pseudo_observations(w_simple)


def test_d2_d3_identical_and_near_collinear_pairs() -> None:
    x = _sample(600, 3, 8)
    ident = log_window(np.column_stack([x, x[:, 0]]))
    td = tail_dependence(ident, archimedean=False)
    assert td.empirical_lower[0, 3] == 1.0 and abs(td.tau[0, 3] - 1.0) < 1e-15
    assert np.linalg.eigvalsh(td.t_copula.corr)[0] > 0
    assert td.t_lambda[0, 3] >= 1 - 1e-4
    near = x[:, 0] + 1e-6 * np.random.default_rng(1).standard_normal(600) * x[:, 0].std()
    td2 = tail_dependence(log_window(np.column_stack([x, near])), archimedean=False)
    assert np.linalg.eigvalsh(td2.t_copula.corr)[0] > 0
    assert np.isfinite(td2.excess_lower).all()


def test_d4_short_window_and_tail_count() -> None:
    po = pseudo_observations(log_window(_sample(252, 3, 9)))
    with pytest.raises(InsufficientDataError):
        empirical_tail_dependence(po, 0.05)  # k = 12 < 25 (Spec 05 E3)
    assert empirical_tail_dependence(po, 0.10).k == 25


def test_d5_single_asset() -> None:
    w = log_window(_sample(300, 1, 10))
    po = pseudo_observations(w)
    with pytest.raises(ValueError, match=">= 2 assets"):
        empirical_tail_dependence(po, 0.1)
    with pytest.raises(ValueError, match=">= 2 assets"):
        kendall_tau_matrix(po.values)
    with pytest.raises(ValueError, match=">= 2 assets"):
        tail_dependence(w)


def test_d6_constant_series() -> None:
    x = _sample(300, 3, 12)
    x[:, 1] = 0.0
    w = log_window(x)
    with pytest.raises(DegenerateAssetError) as e:
        pseudo_observations(w)
    assert e.value.assets == ("A01",)
    po = pseudo_observations(w, on_degenerate="exclude")
    assert po.assets == ("A00", "A02") and po.excluded["A01"] == "zero_variance"
    td = tail_dependence(w, p=0.1, on_degenerate="exclude", archimedean=False)
    assert td.assets == ("A00", "A02")


def test_d7_heavy_ties_warn_only_above_threshold() -> None:
    x = _sample(500, 2, 13)
    x[:50, 0] = 0.0  # 10% zeros, SHY-like
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumericalWarning)
        po = pseudo_observations(log_window(x))
    assert 0.09 < po.tie_fraction[0] < 0.11
    x[:150, 0] = 0.0  # 30% zeros
    with pytest.warns(NumericalWarning, match="tied"):
        po = pseudo_observations(log_window(x))
    td = tail_dependence(log_window(x), p=0.1, archimedean=False)
    assert np.isfinite(td.empirical_lower).all() and np.isfinite(td.t_copula.nu)


def test_d9_infinite_values() -> None:
    x = _sample(100, 2, 14)
    x[5, 0] = np.inf
    with pytest.raises(ValueError):
        pseudo_observations(log_window(x))


def test_e12_single_date_share() -> None:
    x = np.random.default_rng(15).standard_normal((1000, 5)) * 0.01  # independent assets
    po = pseudo_observations(log_window(x))
    base = empirical_tail_dependence(po, 0.05).max_share_single_date
    x[500] = -1.0  # one crash day hits every asset
    crash = empirical_tail_dependence(pseudo_observations(log_window(x)), 0.05)
    assert 0 < base < crash.max_share_single_date <= 1
