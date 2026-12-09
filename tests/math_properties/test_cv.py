"""Spec 11 §12.1: CSCV / CPCV machinery (C1–C5) and dirty data (§12.6)."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.backtest.cv import (
    block_partition,
    cpcv_paths,
    cscv_splits,
    n_paths,
    split_sharpes,
    train_test_masks,
)
from quant_os.core.errors import DataIntegrityError, InsufficientDataError, NumericalError


def _periods(p: int, seed: int = 0, lo: int = 19, hi: int = 23) -> np.ndarray:
    """Session → holding-period index with 19–23 sessions per period (monthly-like)."""
    lens = np.random.default_rng(seed).integers(lo, hi + 1, size=p)
    return np.repeat(np.arange(p), lens)


# ---------------------------------------------------------------- C1 partition
@hsettings(max_examples=60, deadline=None)
@given(st.integers(2, 20), st.integers(0, 200), st.integers(0, 1000))
def test_c1_partition_contiguous_whole_periods(s: int, extra: int, seed: int) -> None:
    p = s + extra
    per = _periods(p, seed)
    part = block_partition(per, s)
    b = part.session_block
    assert b.shape == per.shape and b[0] == 0 and b[-1] == s - 1
    assert np.all(np.diff(b) >= 0) and np.all(np.diff(b) <= 1)  # contiguous, every block used
    # A holding period never straddles two blocks (purge set empty by construction).
    first_block, last_block = np.full(p, -1), np.full(p, -1)
    first_block[per[::-1]] = b[::-1]
    last_block[per] = b
    assert np.array_equal(first_block, last_block)
    assert part.period_sizes.max() - part.period_sizes.min() <= 1 and part.period_sizes.sum() == p
    assert part.sizes.sum() == per.size and np.array_equal(part.starts, np.r_[0, np.cumsum(part.sizes)[:-1]])


def test_c1_partition_validation() -> None:
    with pytest.raises(ValueError):
        block_partition(np.array([0, 0, 2, 2]), 2)  # gap in periods
    with pytest.raises(ValueError):
        block_partition(np.array([0, 1, 0]), 2)  # not monotone
    with pytest.raises(ValueError):
        block_partition(np.arange(5), 1)
    with pytest.raises(InsufficientDataError):
        block_partition(np.arange(5), 6)  # S > P


# ---------------------------------------------------------------- C2 splits
@pytest.mark.parametrize(("s", "k"), [(4, 2), (6, 2), (8, 4), (10, 3), (16, 8)])
def test_c2_split_counts_and_complements(s: int, k: int) -> None:
    sp = cscv_splits(s, k)
    assert sp.shape == (comb(s, k), s) and np.all(sp.sum(1) == k)
    assert np.all(sp.sum(0) == comb(s - 1, k - 1))
    assert len({r.tobytes() for r in sp}) == sp.shape[0]
    if 2 * k == s:
        rows = {r.tobytes() for r in sp}
        assert all((~r).tobytes() in rows for r in sp)


def test_c2_split_validation() -> None:
    for k in (0, 6):
        with pytest.raises(ValueError):
            cscv_splits(6, k)


# ---------------------------------------------------------------- C3 purge / embargo invariants
@hsettings(max_examples=30, deadline=None)
@given(st.sampled_from([(4, 2), (6, 3), (8, 4), (6, 2)]), st.integers(0, 15), st.integers(0, 1000))
def test_c3_purge_and_embargo_invariants(sk: tuple[int, int], e: int, seed: int) -> None:
    s, k = sk
    per = _periods(3 * s, seed)
    part = block_partition(per, s)
    sp = cscv_splits(s, k)
    train, test = train_test_masks(part, sp, e)
    assert not np.any(train & test)
    # Purge: no training session shares a holding period with a test session.
    for c in range(sp.shape[0]):  # splits of a small fixture (test-local loop)
        assert not set(per[train[c]]) & set(per[test[c]])
    # Embargo: the e sessions after the end of every test block are not in training.
    ends = part.starts + part.sizes
    for c in range(sp.shape[0]):  # test-local loop
        for b in np.flatnonzero(sp[c]):
            nxt = np.arange(ends[b], min(ends[b] + e, part.n_sessions))
            assert not train[c, nxt].any()
    # e = 0 ⇒ train is the complement of test; training shrinks monotonically in e.
    t0, _ = train_test_masks(part, sp, 0)
    assert np.array_equal(t0, ~test)
    assert np.all(train.sum(1) <= t0.sum(1))
    # Test blocks are never shortened (IS-only embargo, B2).
    assert np.array_equal(test.sum(1), (sp * part.sizes).sum(1))


def test_c3_embargo_longer_than_block_rejected() -> None:
    part = block_partition(np.repeat(np.arange(4), 10), 4)
    with pytest.raises(ValueError):
        train_test_masks(part, cscv_splits(4, 2), 10)


# ---------------------------------------------------------------- C4 paths
@pytest.mark.parametrize(("s", "k"), [(4, 2), (6, 2), (6, 3), (8, 4), (10, 3)])
def test_c4_paths_cover_every_block_once(s: int, k: int) -> None:
    sp = cscv_splits(s, k)
    paths = cpcv_paths(sp)
    assert paths.shape == (comb(s - 1, k - 1), s) == (n_paths(s, k), s)
    assert np.all(sp[paths, np.arange(s)[None, :]])  # block b of a path comes from a split testing b
    pairs = {(int(paths[j, b]), b) for j in range(paths.shape[0]) for b in range(s)}  # test-local
    assert len(pairs) == paths.size == int(sp.sum())  # every (split, test block) used exactly once


# ---------------------------------------------------------------- C5 sufficient statistics = direct
@pytest.mark.parametrize("e", [0, 7])
def test_c5_split_sharpes_match_direct_computation(e: int) -> None:
    per = _periods(24, seed=3)
    part = block_partition(per, 6)
    sp = cscv_splits(6, 3)
    x = np.random.default_rng(5).normal(0.0004, 0.01, size=(per.size, 5))
    tr, te = split_sharpes(x, part, sp, e)
    mtr, mte = train_test_masks(part, sp, e)
    for c in range(sp.shape[0]):  # oracle: loop over splits (tests only)
        for name, mask, got in (("train", mtr, tr), ("test", mte, te)):
            y = x[mask[c]]
            np.testing.assert_allclose(got[c], y.mean(0) / y.std(0, ddof=1), rtol=1e-12, atol=1e-14,
                                       err_msg=name)


# ---------------------------------------------------------------- dirty data (§12.6)
def test_dirty_data_nan_and_zero_variance() -> None:
    per = _periods(8)
    part = block_partition(per, 4)
    sp = cscv_splits(4, 2)
    x = np.random.default_rng(0).normal(size=(per.size, 3))
    bad = x.copy()
    bad[10, 1] = np.nan
    with pytest.raises(DataIntegrityError):
        split_sharpes(bad, part, sp)
    flat = x.copy()
    flat[:, 2] = 0.001  # constant trial: Sharpe undefined
    with pytest.raises(NumericalError):
        split_sharpes(flat, part, sp)
    with pytest.raises(ValueError):
        split_sharpes(x[:-1], part, sp)
