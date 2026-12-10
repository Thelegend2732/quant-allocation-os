"""Spec 04 §11.2 M1–M2, R1–R3, T1, D7: Marčenko-Pastur, denoising, detoning."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

import quant_os.risk.rmt as rmt
from quant_os.core.errors import NumericalError, NumericalWarning
from quant_os.risk import (
    CovarianceSpec,
    DetoneSpec,
    cov_to_corr,
    detone,
    estimate_covariance,
    fit_mp_sigma2,
    marchenko_pastur_bounds,
    marchenko_pastur_pdf,
    rmt_denoise,
)
from quant_os.risk.evaluation import gmv_weights
from quant_os.risk.rmt import MPFitResult, sorted_eigh, unit_diagonal
from tests.risk_helpers import factor_returns, make_window


def _corr(t: int, n: int, seed: int = 42, k: int = 2) -> np.ndarray:
    x = factor_returns(t, n, seed, k=k)
    return cov_to_corr(np.cov(x, rowvar=False))[0]


# ------------------------------------------------------------------ M1, M2


@pytest.mark.parametrize(("q", "sigma2", "mass"), [(2.0, 1.0, 1.0), (18.0, 1.0, 1.0),
                                                     (10.0, 0.6, 1.0), (0.5, 1.0, 0.5)])
def test_m1_mp_density_integrates(q, sigma2, mass) -> None:
    lo, hi = marchenko_pastur_bounds(q, sigma2)
    val, _ = quad(lambda v: float(marchenko_pastur_pdf(np.array([v]), q, sigma2)[0]), lo, hi,
                  limit=200)
    assert val == pytest.approx(mass, abs=1e-6)
    assert marchenko_pastur_pdf(np.array([lo - 0.1, hi + 0.1]), q, sigma2).tolist() == [0.0, 0.0]


def test_m2_bounds() -> None:
    lo, hi = marchenko_pastur_bounds(18.0, 1.0)
    assert lo == pytest.approx(0.584151, abs=1e-6) and hi == pytest.approx(1.526960, abs=1e-6)
    lo1, hi1 = marchenko_pastur_bounds(1.0, 2.0)
    assert lo1 == 0.0 and hi1 == pytest.approx(8.0)
    with pytest.raises(ValueError):
        marchenko_pastur_bounds(0.0, 1.0)


def test_laloux_fit_closed_form() -> None:
    ev = np.array([5.0, 1.0, 0.5, 0.5])
    fit = fit_mp_sigma2(ev, 10.0, method="laloux")
    assert fit.sigma2 == pytest.approx(1e-5)  # 1 − 5/4 < 0 is clipped to the lower bound
    ev2 = np.array([2.0, 1.0, 0.6, 0.4])
    assert fit_mp_sigma2(ev2, 10.0, method="laloux").sigma2 == pytest.approx(0.5)


# ------------------------------------------------------------------ R1 constant residual


def test_r1_constant_residual_reconstruction() -> None:
    c = _corr(500, 20, k=3)
    res = rmt_denoise(c, 500 / 20)
    k = res.n_factors
    assert k is not None and 1 <= k < 20
    val, vec = sorted_eigh(c)
    np.testing.assert_allclose(res.eigenvalues_before, val, rtol=1e-12)
    lam = val.copy()
    lam[k:] = val[k:].mean()
    c_tilde = (vec * lam) @ vec.T
    assert np.trace(c_tilde) == pytest.approx(20.0, rel=1e-12)  # trace preserved
    np.testing.assert_allclose(res.corr, unit_diagonal(c_tilde), atol=1e-12)
    assert np.allclose(np.diag(res.corr), 1.0) and np.linalg.eigvalsh(res.corr)[0] > 0
    assert (val[:k] > res.fit.lambda_plus).all() and (val[k:] <= res.fit.lambda_plus).all()


def test_r1_denoise_makes_singular_correlation_pd() -> None:
    x = factor_returns(10, 15, seed=1)  # N > T: rank ≤ 9
    c = cov_to_corr(np.cov(x, rowvar=False))[0]
    assert np.linalg.eigvalsh(c)[0] < 1e-10
    res = rmt_denoise(c, 10 / 15, mp_fit="laloux")
    assert np.linalg.eigvalsh(res.corr)[0] > 0


# ------------------------------------------------------------------ R2 targeted shrinkage


def test_r2_targeted_shrinkage_limits() -> None:
    c = _corr(400, 12, k=2)
    one = rmt_denoise(c, 400 / 12, method="targeted_shrinkage", mp_fit="laloux", alpha=1.0)
    np.testing.assert_allclose(one.corr, c, atol=1e-12)
    zero = rmt_denoise(c, 400 / 12, method="targeted_shrinkage", mp_fit="laloux", alpha=0.0)
    k = zero.n_factors
    val, vec = sorted_eigh(c)
    vs, vn = vec[:, :k], vec[:, k:]
    expected = unit_diagonal((vs * val[:k]) @ vs.T + np.diag(np.diag((vn * val[k:]) @ vn.T)))
    np.testing.assert_allclose(zero.corr, expected, atol=1e-12)
    with pytest.raises(ValueError, match="alpha"):
        rmt_denoise(c, 10.0, alpha=2.0)


# ------------------------------------------------------------------ R3 edge rules


def test_r3_no_factor_gives_identity() -> None:
    res = rmt_denoise(np.eye(6), 10.0, mp_fit="laloux")
    assert res.n_factors == 0
    np.testing.assert_allclose(res.corr, np.eye(6), atol=1e-14)


def test_r3_all_factors_returns_input(monkeypatch) -> None:
    c = _corr(300, 8)
    monkeypatch.setattr(rmt, "fit_mp_sigma2", lambda ev, q, method: MPFitResult(
        sigma2=1e-5, lambda_minus=0.0, lambda_plus=1e-6, method=method, status="patched"))
    res = rmt.rmt_denoise(c, 300 / 8)
    assert res.n_factors == 8
    np.testing.assert_allclose(res.corr, c, atol=1e-12)


def test_r3_small_universe_passthrough() -> None:
    c = _corr(300, 3)
    with pytest.warns(NumericalWarning, match="skipped"):
        res = rmt_denoise(c, 100.0)
    assert res.skipped == "small_n" and res.n_factors is None
    np.testing.assert_allclose(res.corr, c, atol=1e-12)


# ------------------------------------------------------------------ T1 detoning


@pytest.mark.parametrize("m", [1, 2])
def test_t1_detone_removes_market_modes(m) -> None:
    c = _corr(500, 10, k=3)
    res = detone(c, n_markets=m)
    assert res.skipped is None and res.gap > 1e-6
    out = res.corr
    val, vec = sorted_eigh(c)
    resid = c - (vec[:, :m] * val[:m]) @ vec[:, :m].T
    for i in range(m):
        assert abs(vec[:, i] @ resid @ vec[:, i]) < 1e-10
    np.testing.assert_allclose(out, unit_diagonal(resid), atol=1e-12)
    assert np.allclose(np.diag(out), 1.0)
    ev = np.linalg.eigvalsh(out)
    assert (np.abs(ev[:m]) < 1e-10).all() and ev[m] > 1e-6  # rank N − m


def test_t1_detoned_covariance_is_flagged_and_gmv_rejects() -> None:
    w = make_window(factor_returns(300, 8, seed=2))
    cov = estimate_covariance(w, CovarianceSpec(detone=DetoneSpec()))
    assert cov.is_singular
    with pytest.raises(NumericalError, match="singular"):
        gmv_weights(cov)


def test_t1_detone_validation() -> None:
    c = _corr(300, 4)
    with pytest.raises(ValueError, match="n_markets"):
        detone(c, n_markets=4)
    perfect = np.ones((3, 3))  # every asset is the market
    with pytest.raises(NumericalError, match="all variance"):
        detone(perfect, n_markets=1)


# ------------------------------------------------------------------ T2 spectral-gap guard (Rev 2)


@pytest.mark.parametrize("n", [3, 4, 8])
def test_t2_detone_identity_is_skipped(n) -> None:
    """C = I: every eigenvalue tied, the 'market mode' is arbitrary -> pass-through."""
    eye = np.eye(n)
    with pytest.warns(NumericalWarning, match="no_market_mode"):
        res = detone(eye, n_markets=1)
    assert res.skipped == "no_market_mode" and res.gap == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_array_equal(res.corr, eye)


def test_t2_detone_tied_top_eigenvalues_without_denoise() -> None:
    """λ_1 = λ_2 (degenerate top eigenspace) is guarded even with no preceding denoise."""
    block = np.array([[1.0, 0.6], [0.6, 1.0]])
    c = np.kron(np.eye(2), block)  # two identical clusters: eigenvalues 1.6, 1.6, 0.4, 0.4
    with pytest.warns(NumericalWarning, match="no_market_mode"):
        res = detone(c, n_markets=1)
    assert res.skipped == "no_market_mode" and abs(res.gap) < 1e-12
    assert detone(c, n_markets=2).skipped is None  # the complete eigenspace is well defined
    np.testing.assert_array_equal(res.corr, c)


def test_t2_detone_k_below_n_markets_is_skipped() -> None:
    c = _corr(500, 10, k=3)
    with pytest.warns(NumericalWarning, match="k=1 < n_markets=2"):
        res = detone(c, n_markets=2, n_factors=1)
    assert res.skipped == "no_market_mode"
    np.testing.assert_allclose(res.corr, c, atol=1e-12)
    assert detone(c, n_markets=2, n_factors=3).skipped is None  # enough signal modes


# ------------------------------------------------------------------ D7 invalid input / solver failure


def test_d7_non_psd_and_malformed_correlation() -> None:
    bad = np.array([[1.0, 0.99, -0.99], [0.99, 1.0, 0.99], [-0.99, 0.99, 1.0]])
    bad = np.block([[bad, np.zeros((3, 2))], [np.zeros((2, 3)), np.eye(2)]])
    with pytest.raises(NumericalError, match="not PSD"):
        rmt_denoise(bad, 10.0)
    with pytest.raises(ValueError, match="unit diagonal"):
        rmt_denoise(2 * np.eye(5), 10.0)
    with pytest.raises(ValueError, match="non-finite"):
        rmt_denoise(np.full((5, 5), np.nan), 10.0)


def test_d7_mp_fit_failure_raises(monkeypatch) -> None:
    class Failed:
        success = False
        message = "ABNORMAL_TERMINATION_IN_LNSRCH"
        x = np.array([0.5])

    monkeypatch.setattr(rmt, "minimize", lambda *a, **k: Failed())
    with pytest.raises(NumericalError, match="did not converge"):
        fit_mp_sigma2(np.linspace(0.5, 2.0, 10), 10.0, method="kde")


# ---------------------------------------------------------------- Spec 04 Rev 3: certified MP minimum
# Correlation eigenvalues of LW-CC on factor_returns(T=297, N=11, seed=1355), q = 27: L-BFGS-B stops
# with ABNORMAL at a genuine local minimum (forward-difference gradient bias ≫ absolute pgtol).
MP_REV3_EV = np.array([3.587141286165626, 2.3846243376627636, 0.9549646526757942, 0.8788005058784158,
                       0.7560643012322875, 0.5994684590923872, 0.5008365815043432, 0.44800520736664384,
                       0.4115761976441717, 0.3396721569241625, 0.13884631385340304])
MP_REV3_Q = 27.0


def _fake_result(x: float, jac: float, message: str = "ABNORMAL: "):
    class Res:
        success = False

    r = Res()
    r.message, r.x, r.jac = message, np.array([x]), np.array([jac])
    return r


def test_rev3_reproduced_abnormal_is_certified() -> None:
    ev = MP_REV3_EV
    fit = fit_mp_sigma2(ev, MP_REV3_Q, method="kde")
    assert fit.certified and fit.status == "ABNORMAL (certified local minimum)"
    assert fit.sigma2 == pytest.approx(0.49104, abs=1e-5)
    f = lambda s: rmt._mp_sse(s, ev, MP_REV3_Q)  # noqa: E731
    assert f(fit.sigma2 - 1e-4) >= f(fit.sigma2) <= f(fit.sigma2 + 1e-4)


def test_rev3_end_to_end_diagnostics() -> None:
    from quant_os.risk import CovarianceSpec, DenoiseSpec, LedoitWolfSpec, estimate_covariance  # noqa: PLC0415

    spec = CovarianceSpec(base=LedoitWolfSpec(), denoise=DenoiseSpec())
    d = estimate_covariance(make_window(factor_returns(297, 11, 1355)), spec).diagnostics
    assert d.mp_certified is True and d.solver_status == "ABNORMAL (certified local minimum)"
    assert d.mp_sigma2 == pytest.approx(0.49104, abs=1e-5)
    regular = estimate_covariance(make_window(factor_returns(200, 8, 3)), spec).diagnostics
    assert regular.mp_certified is False and regular.solver_status.startswith("CONVERGENCE")
    laloux = estimate_covariance(make_window(factor_returns(200, 8, 3)),
                                 CovarianceSpec(denoise=DenoiseSpec(mp_fit="laloux"))).diagnostics
    assert laloux.mp_certified is None


def test_rev3_abnormal_off_minimum_still_raises(monkeypatch) -> None:
    ev = MP_REV3_EV
    # σ² = 0.30 lies on the descending slope of the objective: not a local minimum.
    monkeypatch.setattr(rmt, "minimize", lambda *a, **k: _fake_result(0.30, 0.0))
    with pytest.raises(NumericalError, match="did not converge"):
        fit_mp_sigma2(ev, MP_REV3_Q, method="kde")


def test_rev3_large_relative_gradient_raises(monkeypatch) -> None:
    x = 0.4910416277  # the certified minimum, but with a reported gradient that is not small
    monkeypatch.setattr(rmt, "minimize", lambda *a, **k: _fake_result(x, 50.0))
    with pytest.raises(NumericalError):
        fit_mp_sigma2(MP_REV3_EV, MP_REV3_Q, method="kde")


def test_rev3_other_failures_and_missing_gradient_raise(monkeypatch) -> None:
    monkeypatch.setattr(rmt, "minimize", lambda *a, **k: _fake_result(0.4910416277, 0.0, "STOP: TOTAL NO. OF ITERATIONS"))
    with pytest.raises(NumericalError):
        fit_mp_sigma2(MP_REV3_EV, MP_REV3_Q, method="kde")
    monkeypatch.setattr(rmt, "minimize", lambda *a, **k: _fake_result(0.4910416277, np.nan))
    with pytest.raises(NumericalError):
        fit_mp_sigma2(MP_REV3_EV, MP_REV3_Q, method="kde")


def test_rev3_certificate_at_bound_checks_interior_side_only(monkeypatch) -> None:
    lo, hi = rmt.MP_SIGMA2_BOUNDS
    calls: list[float] = []
    real = rmt._mp_sse

    def spy(s: float, e: np.ndarray, q: float) -> float:
        calls.append(s)
        return real(s, e, q)

    # The objective of MP_REV3_EV still decreases at the upper bound (its global minimum on the
    # domain): a stop there with an outward (negative) gradient is certified from the interior side.
    monkeypatch.setattr(rmt, "minimize", lambda *a, **k: _fake_result(hi, -1e6))
    monkeypatch.setattr(rmt, "_mp_sse", spy)
    fit = fit_mp_sigma2(MP_REV3_EV, MP_REV3_Q, method="kde")
    assert fit.certified and fit.sigma2 == hi
    assert all(lo <= s <= hi for s in calls) and hi - rmt.MP_CERT_STEP in calls
    # The same outward gradient at the lower bound is not projected away (it points inward).
    monkeypatch.setattr(rmt, "minimize", lambda *a, **k: _fake_result(lo, -1e6))
    with pytest.raises(NumericalError):
        fit_mp_sigma2(MP_REV3_EV, MP_REV3_Q, method="kde")
