"""Spec 04 §11.1–11.2: properties shared by every covariance estimator, and dirty data."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from quant_os.core.constants import VAR_FLOOR
from quant_os.core.errors import (
    DegenerateAssetError,
    InsufficientDataError,
    NumericalWarning,
)
from quant_os.optimizers import hrp_weights
from quant_os.risk import (
    CovarianceSpec,
    DenoiseSpec,
    DetoneSpec,
    LedoitWolfSpec,
    effective_rank,
    estimate_covariance,
    estimation_window,
    sample_covariance,
)
from quant_os.risk.shrinkage import ledoit_wolf
from tests.risk_helpers import (
    ALL_SPECS,
    BASE_SPECS,
    PER_ASSET_EQUIVARIANT,
    RMT_SPECS,
    SHRINK_SPECS,
    assets,
    factor_returns,
    make_panel,
    make_window,
    min_eig,
)

PROP = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
NAMES = list(ALL_SPECS)


def _rtol(name: str) -> float:
    # RMT stages go through an iterative MP fit: tiny eigenvalue jitter may move the
    # optimum by ~1e-12, so they get 1e-9; closed-form estimators 1e-12.
    return 1e-9 if name in RMT_SPECS else 1e-12


def _est(x: np.ndarray, name: str, names: tuple[str, ...] | None = None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        return estimate_covariance(make_window(x, names), ALL_SPECS[name])


def _close(a: np.ndarray, b: np.ndarray, rtol: float) -> None:
    np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * float(np.abs(b).max()))


panels = st.tuples(st.integers(4, 12), st.integers(30, 300), st.integers(0, 10_000))


# ------------------------------------------------------------------ P1, P2 symmetry / PSD


@PROP
@given(panels, st.sampled_from(NAMES))
def test_p1_p2_symmetric_psd_finite(p, name) -> None:
    n, t, seed = p
    cov = _est(factor_returns(t, n, seed), name)
    m = cov.matrix
    assert np.array_equal(m, m.T)
    assert np.isfinite(m).all()
    w = np.linalg.eigvalsh(m)
    assert w[0] >= -1e-10 * w[-1]
    assert cov.estimator == ALL_SPECS[name].label() and cov.diagnostics is not None
    applied = ALL_SPECS[name].detone is not None and cov.diagnostics.detone_skipped is None
    assert cov.is_singular == applied  # Rev 2: a skipped detone leaves a non-singular matrix


# ------------------------------------------------------------------ P3 permutation


@PROP
@given(panels, st.sampled_from(NAMES), st.randoms(use_true_random=False))
def test_p3_permutation_equivariance(p, name, rnd) -> None:
    n, t, seed = p
    x = factor_returns(t, n, seed)
    perm = list(range(n))
    rnd.shuffle(perm)
    a = _est(x, name).matrix
    b = _est(x[:, perm], name).matrix
    _close(b, a[np.ix_(perm, perm)], _rtol(name))


# ------------------------------------------------------------------ T2 detone guard regression (Rev 2)


def test_t2_detone_guard_regression_n4_t30() -> None:
    """Falsifying Hypothesis case of P3/P8 before Rev 2: denoise finds k = 0 (C' = I)."""
    x = factor_returns(30, 4, 0)
    spec = ALL_SPECS["lw_cc+denoise+detone"]
    with pytest.warns(NumericalWarning, match="no_market_mode"):
        cov = estimate_covariance(make_window(x), spec)
    d = cov.diagnostics
    assert d.n_factors == 0 and d.detone_skipped == "no_market_mode" and not cov.is_singular
    # Same matrix as denoise alone (detone was a pass-through).
    _close(cov.matrix, _est(x, "lw_cc+denoise").matrix, 1e-12)
    perm = [2, 0, 3, 1]
    _close(_est(x[:, perm], "lw_cc+denoise+detone").matrix, cov.matrix[np.ix_(perm, perm)], 1e-9)  # P3
    shift = np.random.default_rng(0).normal(0, 0.01, 4)
    _close(_est(x + shift, "lw_cc+denoise+detone").matrix, cov.matrix, 1e-9)  # P8


# ------------------------------------------------------------------ P4 global scale


@PROP
@given(panels, st.sampled_from(NAMES), st.floats(1e-3, 1e3))
def test_p4_global_scale_equivariance(p, name, c) -> None:
    n, t, seed = p
    x = factor_returns(t, n, seed)
    a = _est(x, name)
    b = _est(c * x, name)
    _close(b.matrix, c * c * a.matrix, max(_rtol(name), 1e-9))
    if a.diagnostics.shrinkage is not None:
        assert b.diagnostics.shrinkage == pytest.approx(a.diagnostics.shrinkage, rel=1e-9, abs=1e-12)


# ------------------------------------------------------------------ P5 strict PD


@PROP
@given(panels, st.sampled_from(["identity", "diagonal", "constant_correlation"]))
def test_p5_shrinkage_is_positive_definite_weyl_bound(p, target) -> None:
    n, t, seed = p
    res = ledoit_wolf(factor_returns(t, n, seed), target=target)
    bound = res.shrinkage * min_eig(np.asarray(res.target_matrix))
    assert min_eig(np.asarray(res.matrix)) >= bound - 1e-12 * abs(bound) - 1e-18


@pytest.mark.parametrize("name", list(SHRINK_SPECS) + ["lw_cc+denoise"])
def test_p5_pd_when_n_exceeds_t(name) -> None:
    x = factor_returns(12, 20, seed=3)  # N = 20 > T = 12: sample is singular
    assert min_eig(sample_covariance(make_window(x)).matrix) < 1e-12 * 1e-4
    cov = _est(x, name)
    assert min_eig(cov.matrix) > 0.0
    assert cov.diagnostics.condition_final < np.inf


# ------------------------------------------------------------------ P6 per-asset scale


@PROP
@given(panels, st.sampled_from(sorted(PER_ASSET_EQUIVARIANT)), st.integers(0, 10_000))
def test_p6_per_asset_scale_equivariance(p, name, s2) -> None:
    n, t, seed = p
    x = factor_returns(t, n, seed)
    lam = 10 ** np.random.default_rng(s2).uniform(-1, 1, n)
    a = _est(x, name).matrix
    b = _est(x * lam, name).matrix
    _close(b, a * np.outer(lam, lam), max(_rtol(name), 1e-9))


@pytest.mark.parametrize("name", ["lw_identity", "oas_identity", "lw_cc"])
def test_p6_counter_examples_not_per_asset_equivariant(name) -> None:
    """Documented counter-examples (Spec 04 §5.1, Rev 1 R1). Identity targets pull every
    variance toward the cross-sectional mean. LW constant-correlation keeps variances,
    but its δ* is a ratio of raw-unit Frobenius sums (π̂, γ̂), so rescaling one asset
    changes δ* and hence every correlation."""
    x = factor_returns(120, 6, seed=1)
    lam = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 20.0])
    a = _est(x, name)
    b = _est(x * lam, name)
    assert np.abs(b.matrix - a.matrix * np.outer(lam, lam)).max() > 1e-4 * np.abs(b.matrix).max()
    if name == "lw_cc":
        assert abs(b.diagnostics.shrinkage - a.diagnostics.shrinkage) > 1e-3
        np.testing.assert_allclose(np.diag(b.matrix), np.diag(a.matrix) * lam**2, rtol=1e-10)


# ------------------------------------------------------------------ P7 variance preservation


@PROP
@given(panels, st.sampled_from(["lw_diagonal", "lw_cc", "oas_diagonal", *RMT_SPECS]))
def test_p7_variance_preservation(p, name) -> None:
    n, t, seed = p
    x = factor_returns(t, n, seed)
    spec = ALL_SPECS[name]
    got = np.diag(_est(x, name).matrix)
    if name in RMT_SPECS:  # RMT stages keep the base estimator's variances
        base = estimate_covariance(make_window(x), CovarianceSpec(base=spec.base))
        ref = np.diag(base.matrix)
    else:  # correlation-space targets keep the (unbiased) sample variances
        ref = np.diag(sample_covariance(make_window(x)).matrix)
    np.testing.assert_allclose(got, ref, rtol=1e-10)


# ------------------------------------------------------------------ P8 translation


@PROP
@given(panels, st.sampled_from([k for k in NAMES if not k.startswith("ewma")]))
def test_p8_translation_invariance(p, name) -> None:
    n, t, seed = p
    x = factor_returns(t, n, seed)
    shift = np.random.default_rng(seed).normal(0, 0.01, n)
    _close(_est(x + shift, name).matrix, _est(x, name).matrix, max(_rtol(name), 1e-9))


# ------------------------------------------------------------------ P9, P10 shrinkage intensity


@PROP
@given(panels, st.sampled_from(list(SHRINK_SPECS)))
def test_p9_delta_in_unit_interval_and_convex_combination(p, name) -> None:
    n, t, seed = p
    x = factor_returns(t, n, seed)
    cov = _est(x, name)
    d = cov.diagnostics.shrinkage
    assert 0.0 <= d <= 1.0
    # P10 algebra: Σ = (T/(T−1))·(δF + (1−δ)S) and (T/(T−1))·S is exactly sample_covariance.
    spec = ALL_SPECS[name]
    from quant_os.risk.shrinkage import oas

    fn = ledoit_wolf if spec.base.kind == "ledoit_wolf" else oas
    res = fn(x, target=spec.base.target)
    sample = sample_covariance(make_window(x)).matrix
    expected = d * np.asarray(res.target_matrix) * t / (t - 1) + (1 - d) * sample
    _close(cov.matrix, expected, 1e-12)


def _hadamard_returns() -> np.ndarray:
    h = np.array([[1.0]])
    for _ in range(3):
        h = np.block([[h, h], [h, -h]])
    return h[:, 1:5] * 0.01  # zero-mean, orthogonal, equal-variance columns: S = σ²I


@pytest.mark.parametrize("name", ["lw_identity", "lw_diagonal", "lw_cc"])
def test_p9_p10_delta_zero_when_sample_equals_target_and_matches_sample(name) -> None:
    x = _hadamard_returns()
    cov = _est(x, name)
    assert cov.diagnostics.shrinkage == 0.0
    np.testing.assert_allclose(cov.matrix, sample_covariance(make_window(x)).matrix,
                               rtol=1e-12, atol=1e-18)


def test_default_spec_is_bitwise_sample_covariance() -> None:
    w = make_window(factor_returns(252, 8, seed=5))
    a = estimate_covariance(w)
    b = sample_covariance(w)
    assert np.array_equal(a.matrix, b.matrix)
    assert a.estimator == "sample" and a.assets == b.assets and a.n_obs == b.n_obs


# ------------------------------------------------------------------ diagnostics


def test_diagnostics_contents() -> None:
    x = factor_returns(252, 10, seed=2, k=1)
    cov = _est(x, "lw_cc+denoise")
    g = cov.diagnostics
    assert g.n_obs == 252 and g.q == pytest.approx(25.2)
    assert g.target == "constant_correlation" and 0 < g.shrinkage < 1
    assert g.lambda_plus == pytest.approx(g.mp_sigma2 * (1 + (1 / 25.2) ** 0.5) ** 2)
    assert g.n_factors >= 1 and g.eigenvalues_base.shape == (10,)
    assert np.all(np.diff(g.eigenvalues_final) <= 1e-12)
    assert 1.0 <= g.effective_rank <= 10.0
    assert effective_rank(np.ones(5)) == pytest.approx(5.0)
    assert effective_rank(np.array([3.0, 0.0, 0.0])) == pytest.approx(1.0)


# ------------------------------------------------------------------ dirty data (rule 4)


def _nan_panel() -> tuple:
    x = factor_returns(300, 5, seed=9)
    x[:40, 1] = np.nan  # leading (late listing)
    x[-3:, 2] = np.nan  # trailing
    x[100:103, 3] = np.nan  # interior gap
    names = ("SPY", "TLT", "GLD", "EFA", "VNQ")
    return make_panel(x, names), names


@pytest.mark.parametrize("name", NAMES)
def test_d1_nans_handled_by_window_and_complete_case(name) -> None:
    panel, _ = _nan_panel()
    end = panel.dates[-1].astype(object)
    win = estimation_window(panel, end, 252)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        cov = estimate_covariance(win, ALL_SPECS[name])
    assert np.isfinite(cov.matrix).all()
    assert cov.n_obs == win.values.shape[0] < 252  # NaN rows removed for every asset
    assert set(cov.assets) | set(cov.excluded) == set(panel.columns)


@pytest.mark.parametrize("name", NAMES)
def test_d2_identical_and_near_collinear_assets(name) -> None:
    x = factor_returns(252, 6, seed=4)
    x[:, 5] = x[:, 0]  # identical pair
    x[:, 4] = x[:, 1] + 1e-9 * np.random.default_rng(0).standard_normal(252)  # near-collinear
    cov = _est(x, name)
    assert np.isfinite(cov.matrix).all() and min_eig(cov.matrix) >= -1e-10 * np.abs(cov.matrix).max()
    res = hrp_weights(cov)  # every estimate feeds HRP
    assert abs(res.weights.sum() - 1.0) <= 1e-8 and (res.weights >= 0).all()


@pytest.mark.parametrize("name", list(SHRINK_SPECS))
def test_d2_shrinkage_turns_identical_pair_pd(name) -> None:
    x = factor_returns(252, 6, seed=4)
    x[:, 5] = x[:, 0]
    assert min_eig(_est(x, name).matrix) > 0.0


@pytest.mark.parametrize("name", NAMES)
def test_d3_n_greater_than_t_via_min_obs_override(name) -> None:
    x = factor_returns(40, 12, seed=8)
    panel = make_panel(x, assets(12))
    win = estimation_window(panel, panel.dates[-1].astype(object), 10, min_obs=5)
    assert win.values.shape == (10, 12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        cov = estimate_covariance(win, ALL_SPECS[name])
    assert np.isfinite(cov.matrix).all()


@pytest.mark.parametrize("name", list(BASE_SPECS))
def test_d4_single_asset(name) -> None:
    x = factor_returns(100, 1, seed=1)
    cov = _est(x, name)
    assert cov.matrix.shape == (1, 1) and cov.matrix[0, 0] > 0
    if cov.diagnostics.shrinkage is not None:
        assert cov.diagnostics.shrinkage == 0.0
    if name != "ewma":
        assert cov.matrix[0, 0] == pytest.approx(float(np.var(x, ddof=1)), rel=1e-12)


def test_d4_single_asset_rmt_passthrough_and_detone_error() -> None:
    w = make_window(factor_returns(100, 1, seed=1))
    with pytest.warns(NumericalWarning, match="RMT denoising skipped"):
        cov = estimate_covariance(w, CovarianceSpec(denoise=DenoiseSpec()))
    assert cov.diagnostics.rmt_skipped == "small_n"
    with pytest.raises(ValueError, match="n_markets"):
        estimate_covariance(w, CovarianceSpec(detone=DetoneSpec()))


def test_d5_short_window_raises() -> None:
    panel = make_panel(factor_returns(100, 3, seed=1), assets(3))
    with pytest.raises(InsufficientDataError):
        estimation_window(panel, panel.dates[-1].astype(object), 252)


@pytest.mark.parametrize("name", NAMES)
def test_d6_constant_series_raise_or_exclude(name) -> None:
    x = factor_returns(252, 5, seed=6)
    x[:, 2] = 0.0
    w = make_window(x)
    with pytest.raises(DegenerateAssetError) as exc:
        estimate_covariance(w, ALL_SPECS[name])
    assert exc.value.assets == ("A02",)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        cov = estimate_covariance(w, ALL_SPECS[name], on_degenerate="exclude")
    assert cov.assets == ("A00", "A01", "A03", "A04") and cov.excluded == {"A02": "zero_variance"}
    res = hrp_weights(cov, universe=w.universe)
    assert res.weight_map()["A02"] == 0.0 and res.excluded["A02"] == "zero_variance"


def test_d6_identity_lw_without_guard_creates_spurious_variance() -> None:
    """The hazard §4 prevents: identity-target LW gives a constant series δμ̄ > VAR_FLOOR."""
    x = factor_returns(252, 5, seed=6)
    x[:, 2] = 0.0
    res = ledoit_wolf(x, target="identity")
    assert res.shrinkage > 0 and res.matrix[2, 2] > VAR_FLOOR


def test_d_inf_rejected_by_window() -> None:
    x = factor_returns(260, 3, seed=1)
    x[100, 1] = np.inf
    panel = make_panel(x, assets(3))
    with pytest.raises(ValueError, match="infinite"):
        estimation_window(panel, panel.dates[-1].astype(object), 252)


def test_invalid_specs_rejected() -> None:
    from pydantic import ValidationError

    from quant_os.risk import EWMASpec

    with pytest.raises(ValidationError):
        EWMASpec(half_life=0.0)
    with pytest.raises(ValidationError):
        DenoiseSpec(alpha=1.5)
    with pytest.raises(ValidationError):
        DetoneSpec(n_markets=0)
    with pytest.raises(ValidationError):
        LedoitWolfSpec(target="spherical")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="on_degenerate"):
        estimate_covariance(make_window(factor_returns(50, 3)), on_degenerate="drop")  # type: ignore[arg-type]


def test_labels_are_stable() -> None:
    assert ALL_SPECS["lw_cc+denoise+detone"].label() == (
        "ledoit_wolf[constant_correlation]+denoise[constant_residual,kde]+detone[1]"
    )
    assert ALL_SPECS["ewma"].label() == "ewma[h=63]"
    assert dt.date(2021, 12, 31) == make_window(factor_returns(10, 2)).end
