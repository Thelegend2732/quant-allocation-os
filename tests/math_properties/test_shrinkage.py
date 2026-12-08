"""Spec 04 §11.2 S1–S3: Ledoit-Wolf / OAS formulas against loop transcriptions and a hand example."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_os.risk.shrinkage import _demeaned, _lw_identity, ledoit_wolf, oas
from tests.risk_helpers import factor_returns


def _lw_cc_loops(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Loop transcription of Ledoit & Wolf (2003) / Ledoit's ``covCor`` (reference only).

    Deliberately element-by-element, independent of the vectorized implementation.
    """
    t, n = x.shape
    y = x - x.mean(axis=0)
    s = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            s[i, j] = sum(y[k, i] * y[k, j] for k in range(t)) / t
    r_sum = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                r_sum += s[i, j] / np.sqrt(s[i, i] * s[j, j])
    r_bar = r_sum / (n * (n - 1))
    f = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            f[i, j] = s[i, i] if i == j else r_bar * np.sqrt(s[i, i] * s[j, j])
    pi_hat = 0.0
    pi_diag = 0.0
    for i in range(n):
        for j in range(n):
            pij = sum((y[k, i] * y[k, j] - s[i, j]) ** 2 for k in range(t)) / t
            pi_hat += pij
            if i == j:
                pi_diag += pij
    rho_off = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            th_ii = sum((y[k, i] ** 2 - s[i, i]) * (y[k, i] * y[k, j] - s[i, j]) for k in range(t)) / t
            th_jj = sum((y[k, j] ** 2 - s[j, j]) * (y[k, i] * y[k, j] - s[i, j]) for k in range(t)) / t
            rho_off += r_bar / 2 * (np.sqrt(s[j, j] / s[i, i]) * th_ii + np.sqrt(s[i, i] / s[j, j]) * th_jj)
    rho_hat = pi_diag + rho_off
    gamma = sum((f[i, j] - s[i, j]) ** 2 for i in range(n) for j in range(n))
    delta = max(0.0, min(1.0, (pi_hat - rho_hat) / gamma / t))
    return delta, delta * f + (1 - delta) * s


@settings(max_examples=20, deadline=None)
@given(st.integers(2, 6), st.integers(8, 60), st.integers(0, 10_000))
def test_s1_lw_identity_b2_vectorized_equals_loop(n, t, seed) -> None:
    x = factor_returns(t, n, seed)
    y, s = _demeaned(x)
    b2_loop = sum(float(((np.outer(y[k], y[k]) - s) ** 2).sum()) for k in range(t)) / t**2
    mu = np.trace(s) / n
    d2 = float(((s - mu * np.eye(n)) ** 2).sum())
    delta, _ = _lw_identity(y, s)
    assert delta == pytest.approx(min(b2_loop, d2) / d2, rel=1e-10)


@settings(max_examples=15, deadline=None)
@given(st.integers(3, 6), st.integers(8, 50), st.integers(0, 10_000))
def test_s2_lw_constant_correlation_equals_loop_transcription(n, t, seed) -> None:
    # N = 2 is excluded: F = S exactly, the transcription divides by a round-off γ̂ and
    # returns an arbitrary δ, while E9 returns δ = 0 (same matrix; covered by S3).
    x = factor_returns(t, n, seed, heavy=True)
    d_ref, m_ref = _lw_cc_loops(x)
    res = ledoit_wolf(x, target="constant_correlation")
    assert res.shrinkage == pytest.approx(d_ref, rel=1e-10, abs=1e-14)
    np.testing.assert_allclose(res.matrix, m_ref, rtol=1e-11, atol=1e-12 * np.abs(m_ref).max())


def test_s3_hand_example_identity_target() -> None:
    """X = [[1,0],[−1,0],[0,2],[0,−2]] (zero mean, T = 4, N = 2).

    S = diag(0.5, 2); μ̄ = 1.25; d² = 0.75² + 0.75² = 1.125.
    Σ_t‖y_t‖⁴ = 1 + 1 + 16 + 16 = 34; T‖S‖²_F = 4·4.25 = 17 ⇒ b̄² = (34 − 17)/16 = 1.0625.
    δ = min(1.0625, 1.125)/1.125 = 17/18.
    Σ = δ·1.25·I + (1 − δ)·S = diag(21.75/18, 23.25/18).
    """
    x = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    res = ledoit_wolf(x, target="identity")
    assert res.shrinkage == pytest.approx(17 / 18, rel=1e-14)
    np.testing.assert_allclose(res.matrix, np.diag([21.75 / 18, 23.25 / 18]), rtol=1e-14, atol=1e-15)


def test_s3_two_assets_constant_correlation_target_equals_sample() -> None:
    """With N = 2, r̄ = r₁₂ so F = S and γ̂ = 0: δ = 0 and Σ = S (Spec 04 E9)."""
    x = factor_returns(50, 2, seed=3)
    res = ledoit_wolf(x, target="constant_correlation")
    y, s = _demeaned(x)
    assert res.shrinkage == 0.0
    np.testing.assert_allclose(res.matrix, s, rtol=1e-12)


def test_oas_formula_and_documented_discrepancy_with_paper() -> None:
    """Spec 04 §5.2: scikit-learn's formula, which differs from Chen et al. (2010) eq. (23)."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((60, 8)) @ rng.standard_normal((8, 8))
    t, p = x.shape
    y, s = _demeaned(x)
    tr, tr2 = np.trace(s), np.trace(s @ s)
    sk = min(1.0, (tr2 + tr**2) / ((t + 1) * (tr2 - tr**2 / p)))
    paper = min(1.0, ((1 - 2 / p) * tr2 + tr**2) / ((t + 1 - 2 / p) * (tr2 - tr**2 / p)))
    res = oas(x, target="identity")
    assert res.shrinkage == pytest.approx(sk, rel=1e-12)
    assert res.shrinkage == pytest.approx(0.14198, abs=5e-6)
    assert paper == pytest.approx(0.13494, abs=5e-6)


def test_input_validation() -> None:
    with pytest.raises(ValueError, match="shape"):
        ledoit_wolf(np.ones((1, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        oas(np.array([[0.0, np.nan], [1.0, 2.0], [3.0, 1.0]]))
    with pytest.raises(ValueError, match="zero-variance"):
        ledoit_wolf(np.column_stack([np.arange(10.0), np.ones(10)]), target="diagonal")
    with pytest.raises(ValueError, match="target"):
        ledoit_wolf(factor_returns(20, 3), target="bogus")  # type: ignore[arg-type]
