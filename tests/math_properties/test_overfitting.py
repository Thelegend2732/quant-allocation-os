"""Spec 11 §12.2: PBO properties (P1–P6) and CPCV path statistics."""

from __future__ import annotations

import numpy as np
import pytest

from quant_os.backtest.cv import block_partition, cscv_splits
from quant_os.backtest.overfitting import cpcv_path_stats, path_trials, pbo
from quant_os.core.constants import TRADING_DAYS

PART16 = block_partition(np.repeat(np.arange(16), 250), 16)  # 16 blocks of 250 sessions
PART8 = block_partition(np.repeat(np.arange(8), 200), 8)
DAILY_VOL = 0.01


def _noise(t: int, m: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, DAILY_VOL, size=(t, m))


# ---------------------------------------------------------------- P1 white noise
@pytest.mark.slow
def test_p1_white_noise_pbo_is_one_half() -> None:
    res = [pbo(_noise(PART16.n_sessions, 50, s), PART16, n_test=8) for s in range(20)]
    assert 0.40 <= np.mean([r.pbo for r in res]) <= 0.60
    assert abs(np.median(np.concatenate([r.logits for r in res]))) < 0.25


# ---------------------------------------------------------------- P2 dominant signal
def test_p2_dominant_signal_pbo_near_zero() -> None:
    x = _noise(PART16.n_sessions, 50, 7)
    x[:, 13] += 3.0 / np.sqrt(TRADING_DAYS) * DAILY_VOL  # annual Sharpe ≈ 3
    r = pbo(x, PART16, n_test=8, embargo=21)
    assert r.pbo < 0.05
    assert r.selection_freq[13] > 0.95
    assert np.mean(r.sr_test_sel > 0) > 0.95


# ---------------------------------------------------------------- P3 overfit by construction
def test_p3_many_noise_trials_winner_has_median_oos_rank() -> None:
    """Best of 200 noise trials: its mean OOS relative rank ω̄ is ≈ ½ (splits are dependent, so no KS)."""
    omegas = []
    for s in range(40):  # seeds (non-temporal); per-seed ω̄ is very dispersed (SE of the mean ≈ 0.02)
        r = pbo(_noise(PART8.n_sessions, 200, 100 + s), PART8, n_test=4)
        omegas.append(np.mean(1.0 / (1.0 + np.exp(-r.logits))))
    assert abs(np.mean(omegas) - 0.5) < 0.07


# ---------------------------------------------------------------- P4 invariances
def test_p4_permutation_and_scale_invariance() -> None:
    x = _noise(PART8.n_sessions, 12, 3)
    x[:, 4] += 0.0005
    r = pbo(x, PART8, n_test=4, embargo=10)
    perm = np.random.default_rng(1).permutation(12)
    rp = pbo(x[:, perm], PART8, n_test=4, embargo=10)
    assert rp.pbo == r.pbo
    np.testing.assert_allclose(rp.logits, r.logits, rtol=1e-12)
    np.testing.assert_array_equal(perm[rp.selected], r.selected)
    scale = np.random.default_rng(2).uniform(0.1, 10.0, 12)
    rs = pbo(x * scale, PART8, n_test=4, embargo=10)
    np.testing.assert_allclose(rs.logits, r.logits, rtol=1e-10)


def test_p4_duplicates_keep_the_winner_but_move_ranks() -> None:
    """An exact duplicate never changes the IS winner (first-index ties), but it adds a trial to the
    ranking, so PBO is **not** duplicate-invariant: trials are deduplicated before CSCV (Spec 10 A2)."""
    x = _noise(PART8.n_sessions, 10, 4)
    r = pbo(x, PART8, n_test=4)
    never = np.setdiff1d(np.arange(10), r.selected)[0]
    rd = pbo(np.column_stack([x, x[:, never]]), PART8, n_test=4)
    np.testing.assert_array_equal(rd.selected, r.selected)
    assert rd.n_trials == 11


# ---------------------------------------------------------------- P5 degradation and loss probability
def test_p5_degradation_and_oos_loss() -> None:
    r = pbo(_noise(PART16.n_sessions, 50, 11), PART16, n_test=8)
    assert r.degradation[0] < 0.0  # the better it looked in sample, the worse out of sample
    assert r.p_oos_loss == np.mean(r.sr_test_sel < 0)
    assert np.isclose(r.selection_freq.sum(), 1.0)
    assert np.all((r.spearman >= -1) & (r.spearman <= 1))


# ---------------------------------------------------------------- P6 determinism
def test_p6_deterministic() -> None:
    x = _noise(PART8.n_sessions, 9, 5)
    a, b = pbo(x, PART8, n_test=4, embargo=5), pbo(x, PART8, n_test=4, embargo=5)
    np.testing.assert_array_equal(a.logits, b.logits)
    assert a.pbo == b.pbo


def test_pbo_validation() -> None:
    with pytest.raises(ValueError):
        pbo(_noise(PART8.n_sessions, 1, 0), PART8, n_test=4)


# ---------------------------------------------------------------- CPCV path statistics
def test_cpcv_path_stats_match_direct_paths() -> None:
    part = block_partition(np.repeat(np.arange(6), 60), 6)
    sp = cscv_splits(6, 3)
    x = _noise(part.n_sessions, 4, 9) + 0.0003
    r = pbo(x, part, n_test=3, splits=sp)
    ps = cpcv_path_stats(x, x, part, sp, r.selected, np.arange(0, part.n_sessions, 7))
    trials = path_trials(r.selected, sp)
    assert ps.n_paths == trials.shape[0] == 10
    for j in range(ps.n_paths):  # oracle over paths (tests only)
        y = x[np.arange(part.n_sessions), trials[j][part.session_block]]
        np.testing.assert_allclose(ps.sharpe[j], y.mean() / y.std(ddof=1) * np.sqrt(TRADING_DAYS), rtol=1e-10)
        w = np.cumprod(1 + y)
        np.testing.assert_allclose(ps.mdd[j], np.max(1 - w / np.maximum.accumulate(np.r_[1.0, w])[1:]), rtol=1e-10)
        np.testing.assert_allclose(ps.cagr[j], w[-1] ** (TRADING_DAYS / y.size) - 1, rtol=1e-10)
    assert ps.wealth_q.shape == (5, ps.sample_idx.size)
    assert np.all(np.diff(ps.wealth_q, axis=0) >= -1e-15)  # quantiles ordered
