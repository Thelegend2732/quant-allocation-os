"""Spec 08 §13.1 (H1–H10) and §13.5 dirty data: Gaussian HMM scans, EM, labels."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.core.errors import ConvergenceWarning, InsufficientDataError
from quant_os.regimes.hmm import (
    backward,
    fit_hmm,
    forward,
    hmm_filter,
    hmm_smoother,
    log_emissions,
    prefix_products,
    smooth,
    stress_scores,
)
from quant_os.regimes.models import FeatureMatrix, HMMParams, HMMSpec, RegimeSpec
from quant_os.regimes.state import regime_state

NAMES4 = ("ln_vix", "credit", "ip_yoy", "nfci")


def rand_theta(k: int, d: int, seed: int, cov: str = "diag"):
    rng = np.random.default_rng(seed)
    a = rng.dirichlet(np.ones(k) * 0.5, size=k) + np.eye(k) * 2
    a /= a.sum(axis=1, keepdims=True)
    m = rng.normal(scale=2.0, size=(k, d))
    if cov == "diag":
        v = rng.uniform(0.3, 2.0, size=(k, d))
    else:
        b = rng.normal(size=(k, d, d))
        v = b @ b.transpose(0, 2, 1) / d + np.eye(d)[None] * 0.5
    pi = rng.dirichlet(np.ones(k))
    return a, m, v, pi


def simulate(a, m, n, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    k, d = m.shape
    u = rng.random(n)
    s = np.zeros(n, int)
    cum = np.cumsum(a, axis=1)
    for t in range(1, n):  # test-data generator (sequential Markov chain by definition)
        s[t] = int(np.searchsorted(cum[s[t - 1]], u[t]))
    return m[s] + rng.normal(scale=scale, size=(n, d)), s


def oracle(logb, a, pi):
    n, k = logb.shape
    f = np.zeros((n, k))
    ll = np.zeros(n)
    al = np.exp(logb[0]) * pi
    c = al.sum()
    f[0], ll[0] = al / c, np.log(c)
    for t in range(1, n):  # sequential reference implementation
        al = np.exp(logb[t]) * (a.T @ f[t - 1])
        c = al.sum()
        f[t], ll[t] = al / c, ll[t - 1] + np.log(c)
    beta = np.ones((n, k))
    for t in range(n - 2, -1, -1):  # sequential reference implementation
        b = a @ (np.exp(logb[t + 1]) * beta[t + 1])
        beta[t] = b / b.sum()
    beta[-1] = 1.0 / k
    return f, ll, beta


def fm(x: np.ndarray, names=NAMES4) -> FeatureMatrix:
    n, d = x.shape
    dates = (np.datetime64("1900-01-31") + np.arange(n) * 30).astype("datetime64[D]")
    return FeatureMatrix(dates=dates, columns=tuple(names), values=x, is_lag_assumed=np.zeros((n, d), bool),
                         age_sessions=np.zeros((n, d), np.int64), mode="realtime", as_of=dt.date(2000, 1, 1))


def params_of(a, m, v, pi, cov="diag", names=None) -> HMMParams:
    k, d = m.shape
    names = names or tuple(f"f{i}" for i in range(d))
    return HMMParams(features=names, means=m, covars=v, transmat=a, startprob=pi, center=np.zeros(d),
                     scale=np.ones(d), covariance_type=cov, loglik=0.0, n_iter=0, converged=True,
                     n_obs=1, bic=0.0, aic=0.0, stress_scores=np.zeros(k), seed=0, start_index=0)


# ---------------------------------------------------------------------------------- H1


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("n", [1, 2, 3, 257, 1000])
@pytest.mark.parametrize("cov", ["diag", "full"])
def test_h1_scan_equals_sequential_oracle(k: int, n: int, cov: str) -> None:
    a, m, v, pi = rand_theta(k, 3, seed=k * 100 + n, cov=cov)
    x, _ = simulate(a, m, n, seed=n)
    lb = log_emissions(x, m, v, cov)
    fr = forward(lb, a, pi)
    f, ll, beta = oracle(lb, a, pi)
    np.testing.assert_allclose(fr.filtered, f, atol=1e-10)
    np.testing.assert_allclose(fr.predicted, f @ a, atol=1e-10)
    np.testing.assert_allclose(fr.loglik, ll, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(backward(lb, a)[:-1] / backward(lb, a)[:-1].sum(1, keepdims=True),
                               beta[:-1], atol=1e-10)


def test_h1_prefix_products_long_sequence_no_underflow() -> None:
    rng = np.random.default_rng(0)
    mats = rng.uniform(1e-30, 1e-28, size=(5000, 3, 3))
    g, lg = prefix_products(mats)
    assert np.isfinite(g).all() and np.isfinite(lg).all()
    np.testing.assert_allclose(g.max(axis=(1, 2)), 1.0)


# ---------------------------------------------------------------------------------- H2


@hsettings(max_examples=30, deadline=None)
@given(st.integers(1, 4), st.integers(1, 60), st.integers(0, 10_000), st.floats(0.0, 0.6))
def test_h2_probabilities_on_simplex(k: int, n: int, seed: int, miss: float) -> None:
    a, m, v, pi = rand_theta(k, 3, seed)
    x, _ = simulate(a, m, n, seed)
    x[np.random.default_rng(seed).random(x.shape) < miss] = np.nan
    lb = log_emissions(x, m, v, "diag")
    gam, fr = smooth(lb, a, pi)
    for p in (fr.filtered, fr.predicted, gam):
        assert (p >= 0).all() and np.allclose(p.sum(axis=1), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------- H3 / H4


def test_h3_filtered_truncation_invariant_smoothed_not() -> None:
    a, m, v, pi = rand_theta(3, 4, 7)
    x, _ = simulate(a, m, 300, 7)
    full = forward(log_emissions(x, m, v, "diag"), a, pi)
    for s in (1, 2, 50, 150, 299):
        part = forward(log_emissions(x[:s], m, v, "diag"), a, pi)
        np.testing.assert_allclose(full.filtered[:s], part.filtered, atol=1e-12)
        np.testing.assert_allclose(full.loglik[:s], part.loglik, rtol=1e-12)
    a2 = np.array([[0.9, 0.1], [0.1, 0.9]])  # overlapping states: the future is informative
    m2, v2, pi2 = np.array([[0.0], [1.0]]), np.ones((2, 1)), np.array([0.5, 0.5])
    xn, _ = simulate(a2, m2, 300, 7)
    gam_full, _ = smooth(log_emissions(xn, m2, v2, "diag"), a2, pi2)
    gam_part, _ = smooth(log_emissions(xn[:150], m2, v2, "diag"), a2, pi2)
    assert np.abs(gam_full[149] - gam_part[149]).max() > 1e-2  # smoothed looks ahead: banned


@hsettings(max_examples=40, deadline=None)
@given(st.integers(2, 120), st.integers(0, 5000), st.booleans())
def test_h4_perturbing_future_leaves_past_filter(s: int, seed: int, nan: bool) -> None:
    a, m, v, pi = rand_theta(3, 4, 11)
    x, _ = simulate(a, m, 121, 11)
    y = x.copy()
    rng = np.random.default_rng(seed)
    y[s:] = np.nan if nan else rng.normal(scale=50.0, size=y[s:].shape)
    f1 = forward(log_emissions(x, m, v, "diag"), a, pi).filtered
    f2 = forward(log_emissions(y, m, v, "diag"), a, pi).filtered
    np.testing.assert_allclose(f1[:s], f2[:s], atol=1e-12)


# ---------------------------------------------------------------------------------- H5


@pytest.mark.parametrize("cov", ["diag", "full"])
def test_h5_missing_rows_and_coordinates(cov: str) -> None:
    a, m, v, pi = rand_theta(3, 4, 5, cov=cov)
    x, _ = simulate(a, m, 40, 5)
    x[10] = np.nan
    x[20, [0, 2]] = np.nan
    fr = forward(log_emissions(x, m, v, cov), a, pi)
    np.testing.assert_allclose(fr.filtered[10], fr.filtered[9] @ a, atol=1e-14)
    o = np.array([False, True, False, True])  # reduced-dimension model at row 20
    vr = v[:, o] if cov == "diag" else v[:, o][:, :, o]
    lb_r = log_emissions(x[20:21, o], m[:, o], vr, cov)[0]
    post = np.exp(lb_r - lb_r.max()) * (fr.filtered[19] @ a)
    np.testing.assert_allclose(fr.filtered[20], post / post.sum(), atol=1e-12)


def test_h5b_zero_fill_and_carry_forward_differ() -> None:
    a, m, v, pi = rand_theta(3, 4, 6)
    x, _ = simulate(a, m, 30, 6)
    x[15, :2] = np.nan
    marg = forward(log_emissions(x, m, v, "diag"), a, pi).filtered[15]
    z = x.copy()
    z[15, :2] = 0.0
    cf = x.copy()
    cf[15, :2] = x[14, :2]
    for alt in (z, cf):
        assert np.abs(forward(log_emissions(alt, m, v, "diag"), a, pi).filtered[15] - marg).max() > 1e-6


# ---------------------------------------------------------------------------------- H6


def test_h6_affine_invariance_of_filter() -> None:
    a, m, v, pi = rand_theta(3, 4, 9)
    x, _ = simulate(a, m, 200, 9)
    x[np.random.default_rng(1).random(x.shape) < 0.1] = np.nan
    dvec, c = np.array([2.0, 0.5, 10.0, 3.0]), np.array([1.0, -2.0, 0.3, 5.0])
    f1 = forward(log_emissions(x, m, v, "diag"), a, pi).filtered
    f2 = forward(log_emissions(x * dvec + c, m * dvec + c, v * dvec**2, "diag"), a, pi).filtered
    np.testing.assert_allclose(f1, f2, atol=1e-10)


def test_h6_fit_invariant_to_feature_rescaling() -> None:
    a, m, v, pi = rand_theta(3, 4, 13)
    x, _ = simulate(a, m, 400, 13)
    spec = HMMSpec(min_train=10, n_init=3)
    p1 = fit_hmm(fm(x), spec)
    p2 = fit_hmm(fm(x * np.array([3.0, 0.1, 7.0, 2.0]) + 4.0), spec)
    f1 = hmm_filter(x, p1).filtered
    f2 = hmm_filter(x * np.array([3.0, 0.1, 7.0, 2.0]) + 4.0, p2).filtered
    np.testing.assert_allclose(f1, f2, atol=1e-6)


# ---------------------------------------------------------------------------------- H7


def test_h7_state_permutation_and_canonical_labels() -> None:
    a, m, v, pi = rand_theta(3, 4, 21)
    x, _ = simulate(a, m, 100, 21)
    perm = np.array([2, 0, 1])
    f1 = forward(log_emissions(x, m, v, "diag"), a, pi).filtered
    f2 = forward(log_emissions(x, m[perm], v[perm], "diag"), a[np.ix_(perm, perm)], pi[perm]).filtered
    np.testing.assert_allclose(f1[:, perm], f2, atol=1e-12)
    _, _, x2, _ = _recovery_case()
    pa = fit_hmm(fm(x2), HMMSpec(min_train=10, n_init=2, seed=1))
    pb = fit_hmm(fm(x2), HMMSpec(min_train=10, n_init=2, seed=99))
    assert np.all(np.diff(pa.stress_scores) >= 0) and np.all(np.diff(pb.stress_scores) >= 0)
    np.testing.assert_allclose(pa.means, pb.means, atol=1e-3)


# ---------------------------------------------------------------------------------- H8


def _recovery_case():
    a = np.array([[0.95, 0.04, 0.01], [0.05, 0.90, 0.05], [0.02, 0.08, 0.90]])
    m = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, -1.0, 1.0, 0.0], [-2.0, 2.0, 0.0, 3.0]])
    x, s = simulate(a, m, 2000, 42)
    return a, m, x, s


def _align(p: HMMParams, m: np.ndarray) -> np.ndarray:
    est = p.means_original()
    return np.array([int(np.argmin(((m - e) ** 2).sum(1))) for e in est])


def test_h8_em_recovery_and_monotone_loglik() -> None:
    a, m, x, s = _recovery_case()
    p = fit_hmm(fm(x), HMMSpec(min_train=10))
    lab = _align(p, m)
    assert sorted(lab.tolist()) == [0, 1, 2]
    assert np.abs(p.means_original() - m[lab]).max() < 0.15
    assert np.abs(p.transmat - a[np.ix_(lab, lab)]).max() < 0.05
    acc = (lab[hmm_filter(x, p).filtered.argmax(1)] == s).mean()
    assert acc > 0.90
    lls = []
    for it in (1, 2, 3, 5, 8, 13):  # EM truncated at increasing iteration counts
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            lls.append(fit_hmm(fm(x), HMMSpec(min_train=10, n_init=1, max_iter=it)).loglik)
    assert all(b >= a_ - 1e-8 * abs(a_) for a_, b in zip(lls, lls[1:], strict=False))


def test_h8_recovery_with_20pct_missing() -> None:
    a, m, x, s = _recovery_case()
    x = x.copy()
    x[np.random.default_rng(42).random(x.shape) < 0.2] = np.nan
    p = fit_hmm(fm(x), HMMSpec(min_train=10))
    lab = _align(p, m)
    assert (lab[hmm_filter(x, p).filtered.argmax(1)] == s).mean() > 0.85


def test_h8_full_covariance_fit_runs_with_missing() -> None:
    a, m, x, s = _recovery_case()
    x = x[:600].copy()
    x[np.random.default_rng(1).random(x.shape) < 0.1] = np.nan
    p = fit_hmm(fm(x), HMMSpec(min_train=10, covariance_type="full", n_init=2))
    assert p.covars.shape == (3, 4, 4)
    assert (np.linalg.eigvalsh(p.covars) > 0).all()


# ---------------------------------------------------------------------------------- H9


def test_h9_prediction_converges_to_stationary_and_durations() -> None:
    a, m, v, pi = rand_theta(3, 2, 3)
    p = params_of(a, m, v, pi)
    q = np.array([1.0, 0.0, 0.0]) @ np.linalg.matrix_power(a, 500)
    np.testing.assert_allclose(q, p.stationary(), atol=1e-10)
    np.testing.assert_allclose(p.expected_durations(), 1.0 / (1.0 - np.diag(a)))


# --------------------------------------------------------------------------------- H10


def test_h10_determinism_and_warm_start() -> None:
    a, m, x, _ = _recovery_case()
    spec = HMMSpec(min_train=10, n_init=2)
    p1, p2 = fit_hmm(fm(x[:800]), spec), fit_hmm(fm(x[:800]), spec)
    assert p1.loglik == p2.loglik and np.array_equal(p1.means, p2.means)
    pw = fit_hmm(fm(x[:820]), spec, warm_start=p1)
    pc = fit_hmm(fm(x[:820]), spec)
    assert pw.loglik >= pc.loglik - 1e-9 * abs(pc.loglik)


# ------------------------------------------------------------------------- dirty data


def test_dirty_leading_nan_rows_dropped_and_constant_feature() -> None:
    a, m, x, _ = _recovery_case()
    x = x[:300].copy()
    x[:, 3] = 1.5  # constant
    x[:5] = np.nan
    with pytest.warns(UserWarning, match="constant"):
        p = fit_hmm(fm(x), HMMSpec(min_train=10, n_init=1))
    assert p.features == NAMES4[:3] and p.n_obs == 295


def test_dirty_too_short_and_all_nan() -> None:
    x = np.random.default_rng(0).normal(size=(50, 4))
    with pytest.raises(InsufficientDataError, match=">= 120"):
        fit_hmm(fm(x), HMMSpec())
    with pytest.raises(InsufficientDataError):
        fit_hmm(fm(np.full((200, 4), np.nan)), HMMSpec(min_train=10))


def test_dirty_single_feature_collinear_and_k1() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(300, 1))
    p = fit_hmm(fm(z, ("ln_vix",)), HMMSpec(min_train=10, n_init=1, n_states=2))
    assert p.means.shape == (2, 1)
    col = np.hstack([z, 2 * z + 1e-9 * rng.normal(size=z.shape), rng.normal(size=z.shape)])
    p2 = fit_hmm(fm(col, ("ln_vix", "credit", "nfci")), HMMSpec(min_train=10, n_init=1))
    assert np.isfinite(p2.loglik)
    st1 = regime_state(fm(col, ("ln_vix", "credit", "nfci")),
                       RegimeSpec(hmm=HMMSpec(n_states=1, min_train=10, n_init=1)))
    np.testing.assert_allclose(st1.filtered_path, 1.0)


def test_smoother_is_diagnostic_only_and_on_simplex() -> None:
    a, m, x, _ = _recovery_case()
    p = fit_hmm(fm(x[:500]), HMMSpec(min_train=10, n_init=1))
    g = hmm_smoother(x[:500], p)
    assert np.allclose(g.sum(1), 1.0)
    assert stress_scores(p.means, p.features).shape == (3,)
