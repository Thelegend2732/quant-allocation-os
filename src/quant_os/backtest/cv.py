"""Combinatorial cross-validation machinery for selection-based CSCV / CPCV (Spec 11 §5). Pure.

Blocks are unions of whole holding periods, so the purge set is empty by construction
(asserted by tests). The embargo removes the first ``e`` sessions after every test block
from the training (IS) set only, so test blocks and CPCV paths cover every session.

Training/test Sharpe ratios of every split are computed from per-block sufficient
statistics with matrix products (no loop over splits or dates, CLAUDE.md rule 2).
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator

from quant_os.core.errors import DataIntegrityError, InsufficientDataError, NumericalError

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


class BlockPartition(BaseModel):
    """Contiguous blocks of whole holding periods (Spec 11 §5.1).

    Attributes
    ----------
    period_block : (P,) int    block of each complete holding period
    session_block : (T,) int   block of each session
    sizes : (S,) int           sessions per block
    period_sizes : (S,) int    holding periods per block
    starts : (S,) int          index of the first session of each block
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    period_block: np.ndarray
    session_block: np.ndarray
    sizes: np.ndarray
    period_sizes: np.ndarray
    starts: np.ndarray

    @model_validator(mode="after")
    def _freeze(self) -> BlockPartition:
        for a in (self.period_block, self.session_block, self.sizes, self.period_sizes, self.starts):
            a.setflags(write=False)
        return self

    @property
    def n_blocks(self) -> int:
        return int(self.sizes.shape[0])

    @property
    def n_sessions(self) -> int:
        return int(self.session_block.shape[0])


def block_partition(period_of_session: npt.ArrayLike, n_blocks: int) -> BlockPartition:
    """Split ``P`` holding periods into ``S`` contiguous blocks (sizes differ by ≤ 1 period).

    Parameters
    ----------
    period_of_session : (T,) int
        Holding-period index of each session, non-decreasing, consecutive (no gaps).
    n_blocks : int
        ``S ≥ 2``.

    Raises
    ------
    ValueError
        ``S < 2``, empty input, or periods not non-decreasing / consecutive.
    InsufficientDataError
        ``S > P``.
    """
    p = np.asarray(period_of_session, dtype=np.int64)
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be ≥ 2, got {n_blocks}")
    if p.ndim != 1 or p.size == 0:
        raise ValueError("period_of_session must be a non-empty 1-D array")
    step = np.diff(p)
    if np.any((step != 0) & (step != 1)):
        raise ValueError("holding periods must be non-decreasing and consecutive")
    rel = p - p[0]
    n_per = int(rel[-1]) + 1
    if n_blocks > n_per:
        raise InsufficientDataError(f"{n_blocks} blocks requested but only {n_per} holding periods")
    base, extra = divmod(n_per, n_blocks)
    period_sizes = np.full(n_blocks, base, dtype=np.int64)
    period_sizes[:extra] += 1  # numpy.array_split convention: the first blocks are larger
    period_block = np.repeat(np.arange(n_blocks, dtype=np.int64), period_sizes)
    session_block = period_block[rel]
    sizes = np.bincount(session_block, minlength=n_blocks).astype(np.int64)
    starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
    return BlockPartition(period_block=period_block, session_block=session_block, sizes=sizes,
                          period_sizes=period_sizes, starts=starts)


def cscv_splits(n_blocks: int, n_test: int) -> BoolArray:
    """All ``C(S, k)`` choices of ``k`` test blocks, lexicographic, as a ``(C × S)`` boolean matrix."""
    if not 1 <= n_test <= n_blocks - 1:
        raise ValueError(f"n_test must be in [1, S−1] = [1, {n_blocks - 1}], got {n_test}")
    idx = np.array(list(combinations(range(n_blocks), n_test)), dtype=np.int64)  # combinatorial (non-temporal)
    out = np.zeros((idx.shape[0], n_blocks), dtype=bool)
    out[np.repeat(np.arange(idx.shape[0]), n_test), idx.ravel()] = True
    return out


def cpcv_paths(splits: npt.ArrayLike) -> IntArray:
    """CPCV path assignment (López de Prado 2018 §12.4): ``(φ × S)`` split index per path and block.

    ``φ = C(S−1, k−1)``. The ``j``-th split (lexicographic order) that tests block ``b`` provides
    block ``b`` of path ``j``, so every path covers every block exactly once.
    """
    sp = np.asarray(splits, dtype=bool)
    counts = sp.sum(0)
    if counts.size == 0 or np.any(counts != counts[0]):
        raise ValueError("every block must be a test block in the same number of splits")
    # Column-wise positions of True entries, in split order (stable argsort on ~test).
    order = np.argsort(~sp, axis=0, kind="stable")
    return order[: int(counts[0])].astype(np.int64)


def n_paths(n_blocks: int, n_test: int) -> int:
    """``φ(S, k) = C(S−1, k−1)``."""
    return comb(n_blocks - 1, n_test - 1)


def _head_mask(partition: BlockPartition, embargo: int) -> BoolArray:
    if embargo < 0:
        raise ValueError(f"embargo must be ≥ 0, got {embargo}")
    if embargo >= int(partition.sizes.min()):
        raise ValueError(f"embargo {embargo} must be shorter than the smallest block ({partition.sizes.min()})")
    pos = np.arange(partition.n_sessions) - partition.starts[partition.session_block]
    return pos < embargo


def _prev_test(splits: BoolArray) -> BoolArray:
    prev = np.zeros_like(splits)
    prev[:, 1:] = splits[:, :-1]
    return prev


def train_test_masks(partition: BlockPartition, splits: npt.ArrayLike, embargo: int) -> tuple[BoolArray, BoolArray]:
    """``(C × T)`` training and test session masks (tests and small examples only)."""
    sp = np.asarray(splits, dtype=bool)
    head = _head_mask(partition, embargo)
    test = sp[:, partition.session_block]
    emb = _prev_test(sp)[:, partition.session_block] & head[None, :]
    return ~test & ~emb, test


def block_stats(x: npt.ArrayLike, partition: BlockPartition, embargo: int = 0) -> FloatArray:
    """Sufficient statistics ``(3, 2, S, M)``: ``[n, Σx, Σx²] × [head, tail] × block × trial``.

    ``head`` = first ``embargo`` sessions of each block, ``tail`` = the rest.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != partition.n_sessions:
        raise ValueError(f"x must be (T, M) with T = {partition.n_sessions}, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise DataIntegrityError("trial matrix contains non-finite values")
    s, m = partition.n_blocks, a.shape[1]
    grp = partition.session_block * 2 + (~_head_mask(partition, embargo)).astype(np.int64)
    out = np.zeros((3, 2 * s, m))
    np.add.at(out[0], grp, np.ones_like(a))
    np.add.at(out[1], grp, a)
    np.add.at(out[2], grp, a * a)
    return out.reshape(3, s, 2, m).transpose(0, 2, 1, 3)


def _sharpe_from_stats(st: FloatArray) -> FloatArray:
    n, s1, s2 = st
    var = (s2 - s1 * s1 / n) / (n - 1.0)
    # Relative zero test: a constant series leaves only round-off in s2 − s1²/n.
    if np.any(~(var > 1e-12 * np.maximum(s2 / n, np.finfo(np.float64).tiny))):
        raise NumericalError("a trial has zero variance on a training or test set: Sharpe undefined")
    return (s1 / n) / np.sqrt(var)


def split_sharpes(x: npt.ArrayLike, partition: BlockPartition, splits: npt.ArrayLike,
                  embargo: int = 0) -> tuple[FloatArray, FloatArray]:
    """Daily (non-annualized) Sharpe of every trial on the training and test sets of every split.

    Training set of split ``c``: blocks not tested, minus the first ``embargo`` sessions of any
    block that follows a test block. Test set: the ``k`` test blocks (never shortened).

    Returns
    -------
    (train, test) : two ``(C × M)`` arrays
    """
    sp = np.asarray(splits, dtype=bool)
    st = block_stats(x, partition, embargo)  # (3, 2, S, M)
    test_w = sp.astype(np.float64)
    tail_w = 1.0 - test_w
    head_w = tail_w * (1.0 - _prev_test(sp).astype(np.float64))
    train = np.einsum("cs,ksm->kcm", tail_w, st[:, 1]) + np.einsum("cs,ksm->kcm", head_w, st[:, 0])
    test = np.einsum("cs,ksm->kcm", test_w, st[:, 0] + st[:, 1])
    return _sharpe_from_stats(train), _sharpe_from_stats(test)


__all__ = [
    "BlockPartition",
    "block_partition",
    "block_stats",
    "cpcv_paths",
    "cscv_splits",
    "n_paths",
    "split_sharpes",
    "train_test_masks",
]
