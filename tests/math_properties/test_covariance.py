"""Spec 02 §3: estimation window, sample covariance, correlation, distances; Spec 00 §5 guards."""

from __future__ import annotations

import datetime as dt
import math
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_os.core.constants import DEFAULT_COV_WINDOW, MIN_COVERAGE, VAR_FLOOR
from quant_os.core.errors import (
    DegenerateAssetError,
    InsufficientDataError,
    NumericalError,
    NumericalWarning,
)
from quant_os.core.numerics import condition_number, ensure_psd
from quant_os.data.models import ReturnPanel
from quant_os.risk import (
    corr_distance,
    cov_to_corr,
    distance_of_distances,
    estimation_window,
    sample_covariance,
)

END = dt.date(2021, 12, 31)


def make_panel(values: np.ndarray, columns: tuple[str, ...], kind: str = "simple") -> ReturnPanel:
    t = values.shape[0]
    dates = np.datetime64("2020-01-01") + np.arange(t).astype("timedelta64[D]")
    return ReturnPanel(
        dates=dates.astype("datetime64[D]"),
        columns=columns,
        values=np.array(values, dtype=np.float64),
        kind=kind,  # type: ignore[arg-type]
    )


def random_returns(t: int, n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(n, n))
    return rng.normal(size=(t, n)) @ mix * 0.005


@pytest.fixture
def panel() -> ReturnPanel:
    return make_panel(random_returns(400, 4), ("SPY", "TLT", "GLD", "EFA"))


def last_date(p: ReturnPanel) -> dt.date:
    return p.dates[-1].astype(object)


# ---------------------------------------------------------------- estimation window


def test_window_takes_last_length_rows_up_to_end(panel: ReturnPanel) -> None:
    end = panel.dates[300].astype(object)
    w = estimation_window(panel, end, 252)
    assert w.values.shape == (252, 4)
    assert w.dates[-1] == panel.dates[300] and w.dates[0] == panel.dates[49]
    np.testing.assert_array_equal(w.values, panel.values[49:301])
    assert w.assets == panel.columns and w.excluded == {} and w.universe == panel.columns


def test_window_default_length_and_min_obs() -> None:
    assert DEFAULT_COV_WINDOW == 252
    p = make_panel(random_returns(260, 2), ("A", "B"))
    vals = np.array(p.values)
    vals[:20, 1] = np.nan  # 12 NaN inside the last 252 rows -> coverage 240/252 = 95.2%
    w = estimation_window(make_panel(vals, ("A", "B")), last_date(p))
    assert w.assets == ("A", "B")
    assert w.values.shape[0] == 252 - 12 >= math.ceil(252 * MIN_COVERAGE)


def test_log_panel_rejected(panel: ReturnPanel) -> None:
    with pytest.raises(TypeError):
        estimation_window(make_panel(np.array(panel.values), panel.columns, "log"), END)


def test_infinite_values_rejected(panel: ReturnPanel) -> None:
    vals = np.array(panel.values)
    vals[-5, 2] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        estimation_window(make_panel(vals, panel.columns), last_date(panel))


def test_short_series_raises(panel: ReturnPanel) -> None:
    short = make_panel(np.array(panel.values[:100]), panel.columns)
    with pytest.raises(InsufficientDataError):
        estimation_window(short, last_date(short), 252)


def test_coverage_boundary_94_vs_95_percent() -> None:
    base = random_returns(100, 2)
    for missing, eligible in ((5, True), (6, False)):  # 95% vs 94% coverage
        vals = base.copy()
        vals[10 : 10 + missing, 1] = np.nan
        p = make_panel(vals, ("A", "B"))
        w = estimation_window(p, last_date(p), 100, min_obs=50)
        assert ("B" in w.assets) is eligible
        if not eligible:
            assert w.excluded == {"B": "coverage"}


@pytest.mark.parametrize("where", ["leading", "trailing", "interior"])
def test_nan_patterns(where: str) -> None:
    vals = random_returns(300, 3)
    sl = {"leading": slice(0, 100), "trailing": slice(250, 300), "interior": slice(120, 180)}[where]
    vals[sl, 2] = np.nan
    p = make_panel(vals, ("A", "B", "C"))
    w = estimation_window(p, last_date(p), 252)
    assert not np.isnan(w.values).any()
    if where == "leading":  # rows 48..99 NaN inside the window -> 79% coverage
        assert w.assets == ("A", "B") and w.excluded == {"C": "coverage"}
        assert w.values.shape == (252, 2)
    else:
        assert "C" in w.excluded


def test_complete_case_drops_rows_for_all_eligible_assets() -> None:
    vals = random_returns(260, 3)
    vals[-3, 0] = np.nan
    vals[-7, 1] = np.nan
    p = make_panel(vals, ("A", "B", "C"))
    w = estimation_window(p, last_date(p), 252)
    assert w.values.shape == (250, 3)
    keep = np.ones(252, bool)
    keep[[-3, -7]] = False
    np.testing.assert_array_equal(w.values, vals[-252:][keep])


def test_complete_case_below_min_obs_raises() -> None:
    vals = random_returns(260, 2)
    vals[-252::21, 0] = np.nan  # 12 rows -> A 95.2% coverage
    vals[-251::21, 1] = np.nan  # 12 different rows -> B 95.2% coverage
    p = make_panel(vals, ("A", "B"))
    with pytest.raises(InsufficientDataError, match="complete-case"):
        estimation_window(p, last_date(p), 252)


def test_all_assets_ineligible_raises() -> None:
    vals = random_returns(260, 2)
    vals[:, :] = np.nan
    p = make_panel(vals, ("A", "B"))
    with pytest.raises(InsufficientDataError, match="no eligible"):
        estimation_window(p, last_date(p), 252)


# ---------------------------------------------------------------- covariance (P12)


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(1, 10), t=st.integers(20, 300))
def test_sample_covariance_matches_numpy_and_is_psd(seed: int, n: int, t: int) -> None:
    x = random_returns(t, n, seed)
    p = make_panel(x, tuple(f"A{i}" for i in range(n)))
    w = estimation_window(p, last_date(p), t, min_obs=t)
    cov = sample_covariance(w)
    expected = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    np.testing.assert_allclose(cov.matrix, expected, rtol=1e-9, atol=1e-15)
    np.testing.assert_array_equal(cov.matrix, cov.matrix.T)
    eig = np.linalg.eigvalsh(cov.matrix)
    assert eig[0] >= -1e-10 * max(eig[-1], 0.0)
    assert cov.n_obs == t and cov.assets == p.columns


def test_covariance_with_fewer_rows_than_assets_is_psd_with_warning() -> None:
    x = random_returns(5, 8)
    p = make_panel(x, tuple("ABCDEFGH"))
    with pytest.warns(NumericalWarning):
        cov = sample_covariance(estimation_window(p, last_date(p), 5, min_obs=5))
    assert np.linalg.eigvalsh(cov.matrix)[0] >= -1e-10 * np.abs(cov.matrix).max()


def test_collinear_assets_give_singular_but_valid_covariance() -> None:
    x = random_returns(300, 2)
    x = np.column_stack([x, x[:, 0] * 2.0, x[:, 0] + x[:, 1]])
    p = make_panel(x, ("A", "B", "C", "D"))
    with pytest.warns(NumericalWarning):
        cov = sample_covariance(estimation_window(p, last_date(p), 252))
    assert condition_number(cov.matrix) > 1e10


def test_covariance_container_is_immutable(panel: ReturnPanel) -> None:
    cov = sample_covariance(estimation_window(panel, last_date(panel), 252))
    with pytest.raises(ValueError):
        cov.matrix[0, 0] = 1.0


# ---------------------------------------------------------------- PSD guard (Spec 00 §5)


def test_ensure_psd_clips_tiny_negative_eigenvalues() -> None:
    v = np.linalg.qr(np.random.default_rng(42).normal(size=(4, 4)))[0]
    m = (v * np.array([-1e-14, 1e-3, 2e-3, 5e-3])) @ v.T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        fixed = ensure_psd(m)
    assert np.linalg.eigvalsh(fixed)[0] >= -1e-18
    np.testing.assert_allclose(fixed, m, atol=1e-13)


def test_ensure_psd_raises_on_large_negative_eigenvalue() -> None:
    m = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues -1, 3
    with pytest.raises(NumericalError):
        ensure_psd(m)


def test_ensure_psd_rejects_non_square_and_non_finite() -> None:
    with pytest.raises(ValueError):
        ensure_psd(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        ensure_psd(np.array([[1.0, np.nan], [np.nan, 1.0]]))


def test_ensure_psd_leaves_valid_matrix_untouched() -> None:
    m = np.array([[2.0, 0.5], [0.5, 1.0]])
    np.testing.assert_array_equal(ensure_psd(m), m)


# ---------------------------------------------------------------- correlation & distance


def test_cov_to_corr_basic() -> None:
    cov = np.array([[4.0, 1.2], [1.2, 1.0]]) * 1e-4
    corr, sigma = cov_to_corr(cov)
    np.testing.assert_allclose(sigma, [0.02, 0.01], rtol=1e-12)
    np.testing.assert_allclose(corr, [[1.0, 0.6], [0.6, 1.0]], rtol=1e-12)


def test_cov_to_corr_rejects_zero_variance() -> None:
    cov = np.diag([1e-4, VAR_FLOOR, 2e-4])
    with pytest.raises(DegenerateAssetError):
        cov_to_corr(cov)


def test_identical_assets_have_zero_distance() -> None:
    corr = np.array([[1.0, 1.0 + 1e-16], [1.0 + 1e-16, 1.0]])
    d = corr_distance(corr)
    np.testing.assert_array_equal(d, np.zeros((2, 2)))


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 10))
def test_distances_are_metrics(seed: int, n: int) -> None:  # P11
    x = random_returns(60, n, seed)
    corr = np.corrcoef(x, rowvar=False)
    for d in (corr_distance(corr), distance_of_distances(corr_distance(corr))):
        np.testing.assert_array_equal(d, d.T)
        np.testing.assert_array_equal(np.diag(d), 0.0)
        assert (d >= 0).all()
        # triangle inequality d_ik <= d_ij + d_jk for all i, j, k (broadcast)
        assert (d[:, None, :] <= d[:, :, None] + d[None, :, :] + 1e-12).all()
    assert (corr_distance(corr) <= 1.0 + 1e-15).all()


def test_distance_of_distances_matches_definition() -> None:
    d = corr_distance(np.corrcoef(random_returns(80, 4), rowvar=False))
    dt_ = distance_of_distances(d)
    expected = np.sqrt(((d[:, :, None] - d[:, None, :]) ** 2).sum(axis=0))
    np.testing.assert_allclose(dt_, expected, rtol=1e-12, atol=1e-15)
