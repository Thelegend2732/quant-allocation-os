"""Probability of backtest overfitting and CPCV path diagnostics (Spec 11 §6). Pure.

Selection-based CSCV (Bailey, Borwein, López de Prado & Zhu 2017): the "model" is the choice of
the trial with the best training Sharpe; PBO is the share of splits in which that choice ranks at
or below the median out of sample. Everything is vectorized over splits (matrix algebra).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator
from scipy import stats

from quant_os.backtest.cv import BlockPartition, block_stats, cpcv_paths, cscv_splits, split_sharpes
from quant_os.core.constants import TRADING_DAYS

FloatArray = npt.NDArray[np.float64]
PATH_CHUNK = 256  # paths per chunk for the path-level drawdowns (memory bound, non-temporal)


def _freeze(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.setflags(write=False)


class PBOResult(BaseModel):
    """CSCV output (Spec 11 §6.1–6.2). Sharpe ratios are daily, non-annualized.

    Attributes
    ----------
    pbo : float                     share of splits with logit ``λ_c ≤ 0``
    logits : (C,)                   ``ln(ω̄/(1−ω̄))``, ``ω̄`` = OOS relative rank of the IS winner
    selected : (C,) int             IS winner of each split
    sr_train_sel, sr_test_sel : (C,)  Sharpe of the IS winner in and out of sample
    degradation : (slope, intercept, r2) of OLS ``sr_test_sel ~ sr_train_sel``
    p_oos_loss : float              ``P[sr_test_sel < 0]``
    spearman : (C,)                 rank correlation IS vs OOS across all trials
    selection_freq : (M,)           share of splits in which each trial is the IS winner
    dominance_gap : float           ``max_x [F_sel(x) − F_rand(x)]`` (≤ 0: selection first-order dominates random)
    dominance_gap_min : float       ``min_x [F_sel(x) − F_rand(x)]`` (≥ 0: random dominates selection)
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    pbo: float
    logits: np.ndarray
    selected: np.ndarray
    sr_train_sel: np.ndarray
    sr_test_sel: np.ndarray
    degradation: tuple[float, float, float]
    p_oos_loss: float
    spearman: np.ndarray
    selection_freq: np.ndarray
    dominance_gap: float
    dominance_gap_min: float
    n_splits: int
    n_blocks: int
    n_test: int
    embargo: int
    n_trials: int

    @model_validator(mode="after")
    def _check(self) -> PBOResult:
        _freeze(self.logits, self.selected, self.sr_train_sel, self.sr_test_sel, self.spearman, self.selection_freq)
        return self


def _rowwise_spearman(a: FloatArray, b: FloatArray) -> FloatArray:
    ra = stats.rankdata(a, axis=1)
    rb = stats.rankdata(b, axis=1)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    den = np.sqrt((ra * ra).sum(1) * (rb * rb).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(1) / den, np.nan)


def pbo(x: npt.ArrayLike, partition: BlockPartition, *, n_test: int, embargo: int = 0,
        splits: npt.ArrayLike | None = None) -> PBOResult:
    """Probability of backtest overfitting by CSCV (Spec 11 §6.1).

    Parameters
    ----------
    x : (T, M)
        Daily excess returns of ``M ≥ 2`` trials on the sessions of ``partition``.
    partition : BlockPartition
    n_test : int
        Test blocks per split (``S/2`` for CSCV).
    embargo : int
        IS-only embargo in sessions after each test block.
    splits : (C × S) bool, optional
        Defaults to all ``C(S, n_test)`` splits.

    Formulas
    --------
    ``n*_c = argmax_n ŜR_n(IS_c)`` (first index on ties); ``ω̄_c = rank(ŜR_{n*}(OOS_c))/(M+1)``
    with ascending average ranks; ``λ_c = ln(ω̄_c/(1−ω̄_c))``; ``PBO = mean(λ_c ≤ 0)``.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError("PBO needs a (T, M) matrix with M ≥ 2 trials")
    m = a.shape[1]
    sp = cscv_splits(partition.n_blocks, n_test) if splits is None else np.asarray(splits, dtype=bool)
    sr_tr, sr_te = split_sharpes(a, partition, sp, embargo)
    c = sp.shape[0]
    rows = np.arange(c)
    sel = np.argmax(sr_tr, axis=1)
    ranks = stats.rankdata(sr_te, axis=1)
    omega = ranks[rows, sel] / (m + 1.0)
    logits = np.log(omega / (1.0 - omega))
    tr_sel, te_sel = sr_tr[rows, sel], sr_te[rows, sel]
    if np.ptp(tr_sel) > 0:
        slope, intercept = np.polyfit(tr_sel, te_sel, 1)
        r2 = float(np.corrcoef(tr_sel, te_sel)[0, 1] ** 2)
    else:
        slope, intercept, r2 = float("nan"), float(te_sel.mean()), float("nan")
    grid = np.sort(np.concatenate([te_sel, sr_te.ravel()]))
    f_sel = np.searchsorted(np.sort(te_sel), grid, side="right") / c
    f_rand = np.searchsorted(np.sort(sr_te.ravel()), grid, side="right") / sr_te.size
    gap = f_sel - f_rand
    return PBOResult(
        pbo=float(np.mean(logits <= 0.0)), logits=logits, selected=sel.astype(np.int64),
        sr_train_sel=tr_sel, sr_test_sel=te_sel, degradation=(float(slope), float(intercept), r2),
        p_oos_loss=float(np.mean(te_sel < 0.0)), spearman=_rowwise_spearman(sr_tr, sr_te),
        selection_freq=np.bincount(sel, minlength=m) / c, dominance_gap=float(gap.max()),
        dominance_gap_min=float(gap.min()), n_splits=c, n_blocks=partition.n_blocks, n_test=int(sp[0].sum()),
        embargo=int(embargo), n_trials=m)


class PathStats(BaseModel):
    """CPCV paths of the selection rule (Spec 11 §6.2). Sharpe and CAGR annualized.

    ``wealth_q`` holds the 5/25/50/75/95 % quantiles of log wealth across paths at ``sample_idx``.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    n_paths: int
    sharpe: np.ndarray
    cagr: np.ndarray
    mdd: np.ndarray
    sample_idx: np.ndarray
    wealth_q: np.ndarray
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)

    @model_validator(mode="after")
    def _check(self) -> PathStats:
        _freeze(self.sharpe, self.cagr, self.mdd, self.sample_idx, self.wealth_q)
        return self


def path_trials(selected: npt.ArrayLike, splits: npt.ArrayLike) -> np.ndarray:
    """``(φ × S)`` trial used on each block of each CPCV path."""
    return np.asarray(selected)[cpcv_paths(splits)]


def cpcv_path_stats(x_excess: npt.ArrayLike, x_total: npt.ArrayLike, partition: BlockPartition,
                    splits: npt.ArrayLike, selected: npt.ArrayLike, sample_idx: npt.ArrayLike) -> PathStats:
    """Sharpe, CAGR, max drawdown and wealth quantiles of every CPCV path of the selection rule.

    Each path concatenates, block by block, the daily returns of the trial selected in the split
    that tests that block (no switching cost: diagnostic only, Spec 11 §6.2).
    """
    xe = np.asarray(x_excess, dtype=np.float64)
    xt = np.asarray(x_total, dtype=np.float64)
    trials = path_trials(selected, splits)  # (φ, S)
    phi, s = trials.shape
    st = block_stats(xe, partition, 0)[:, 1]  # (3, S, M) tails only (embargo 0)
    b = np.arange(s)
    n_, s1, s2 = (st[k][b[None, :], trials].sum(1) for k in range(3))
    sharpe = (s1 / n_) / np.sqrt((s2 - s1 * s1 / n_) / (n_ - 1.0)) * np.sqrt(TRADING_DAYS)
    lg = block_stats(np.log1p(xt), partition, 0)[1, 1]  # (S, M) Σ log(1+R)
    years = partition.n_sessions / TRADING_DAYS
    cagr = np.exp(lg[b[None, :], trials].sum(1) / years) - 1.0
    idx = np.asarray(sample_idx, dtype=np.int64)
    mdd = np.empty(phi)
    logw = np.empty((phi, idx.size))
    rows = np.arange(partition.n_sessions)
    for lo in range(0, phi, PATH_CHUNK):  # chunks of paths (memory bound; non-temporal)
        tr = trials[lo:lo + PATH_CHUNK][:, partition.session_block]  # (chunk, T)
        lw = np.cumsum(np.log1p(xt[rows[None, :], tr]), axis=1)
        peak = np.maximum(np.maximum.accumulate(lw, axis=1), 0.0)
        mdd[lo:lo + PATH_CHUNK] = 1.0 - np.exp((lw - peak).min(1))
        logw[lo:lo + PATH_CHUNK] = lw[:, idx]
    q = (0.05, 0.25, 0.5, 0.75, 0.95)
    return PathStats(n_paths=phi, sharpe=sharpe, cagr=cagr, mdd=mdd, sample_idx=idx,
                     wealth_q=np.quantile(logw, q, axis=0), quantiles=q)


__all__ = ["PBOResult", "PathStats", "cpcv_path_stats", "path_trials", "pbo"]
