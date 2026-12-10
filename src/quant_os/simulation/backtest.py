"""PIT re-estimation and one-month forecast step of the VaR/ES backtest (Spec 09 §8.2). Pure.

At a decision date ``t_k`` (index ``t_idx``) everything is estimated from rows ``≤ t_idx``:
GJR-GARCH parameters, residual pools and their real-time PIT regime labels (P2). The 1-day
forecasts for the sessions of ``(t_k, t_{k+1}]`` propagate the GARCH filter day by day with
the fixed ``θ_k`` (P1); the 21-day forecast covers the actual month (``h_k`` sessions).
Inside a month everything is vectorized; the caller loops over the refit dates.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from quant_os.core.constants import GARCH_MIN_OBS, HIST_VAR_WINDOW, MC_ALPHAS, MC_PATHS, Z2_NULL_REPS
from quant_os.core.errors import DataIntegrityError, InsufficientDataError, NumericalError, NumericalWarning
from quant_os.risk.tail import historical_var_es
from quant_os.simulation.garch import GarchParams, ewma_params, fit_gjr_garch, garch_filter
from quant_os.simulation.horizon_risk import weighted_var_es, z2_null_sum
from quant_os.simulation.regime_mc import MCSpec, ResidualPools, pool_index, pool_scales, simulate_paths

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
DAILY_MODELS = ("fhs_regime", "fhs_none", "hist_756")
MONTHLY_MODELS = ("fhs_regime", "fhs_none")


def pit_month_index(sessions: npt.ArrayLike, regime_dates: npt.ArrayLike) -> IntArray:
    """Index ``j`` of the regime month ``(τ_{j−1}, τ_j]`` containing each session; ``−1`` after the last ``τ``."""
    s = np.asarray(sessions).astype("datetime64[D]")
    rd = np.asarray(regime_dates).astype("datetime64[D]")
    j = np.searchsorted(rd, s, side="left")
    return np.where(j < rd.shape[0], j, -1).astype(np.int64)


def first_valid(logret: FloatArray) -> IntArray:
    ok = np.isfinite(logret)
    if not ok.any(axis=0).all():
        raise InsufficientDataError("an asset has no return at all")
    return np.argmax(ok, axis=0).astype(np.int64)


def fit_garch_panel(logret: npt.ArrayLike, end_idx: int, assets: Sequence[str], *,
                    warm: Sequence[GarchParams] | None = None) -> tuple[list[GarchParams], tuple[str, ...]]:
    """GJR-GARCH per asset on its own history ``[first_i, end_idx]`` (E8 EWMA fallback).

    With ``warm`` (previous month's fits) each refit starts from it (``warm_only``); a failed
    refit keeps the previous parameters (flagged). Loop over ≤ 14 assets (non-temporal).
    """
    x = np.asarray(logret, dtype=np.float64)
    first = first_valid(x[: end_idx + 1])
    out: list[GarchParams] = []
    flags: list[str] = []
    for i, a in enumerate(assets):  # ≤ 14 assets (non-temporal)
        xi = x[first[i]: end_idx + 1, i]
        if not np.isfinite(xi).all():
            raise DataIntegrityError(f"{a}: interior NaN after listing (E12)")
        if xi.shape[0] < GARCH_MIN_OBS:
            out.append(ewma_params(xi, a))
            flags.append(f"{a}: {xi.shape[0]} < {GARCH_MIN_OBS} obs, EWMA fallback")
            continue
        w0 = warm[i] if warm is not None else None
        try:
            out.append(fit_gjr_garch(xi, asset=a, warm_start=w0, warm_only=w0 is not None))
        except NumericalError:
            if w0 is None:
                raise
            out.append(w0)
            flags.append(f"{a}: refit not certified, previous parameters kept")
    return out, tuple(flags)


def filter_panel(logret: npt.ArrayLike, end_idx: int, params: Sequence[GarchParams]
                 ) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(σ² (end+1, N), z (end+1, N), σ²_{end+1|end} (N,))``; NaN before each listing."""
    x = np.asarray(logret, dtype=np.float64)[: end_idx + 1]
    first = first_valid(x)
    s2 = np.full(x.shape, np.nan)
    z = np.full(x.shape, np.nan)
    nxt = np.empty(x.shape[1])
    for i, p in enumerate(params):  # ≤ 14 assets (non-temporal)
        s2[first[i]:, i], z[first[i]:, i], nxt[i] = garch_filter(x[first[i]:, i], p)
    return s2, z, nxt


def build_pools(z: npt.ArrayLike, sessions: npt.ArrayLike, assets: Sequence[str], regime_dates: npt.ArrayLike,
                filtered: npt.ArrayLike, last_month: int) -> ResidualPools:
    """Complete-case residual days with real-time PIT labels ``argmax p_{τ_j|τ_j}``, months ``j ≤ last_month``."""
    zz = np.asarray(z, dtype=np.float64)
    s = np.asarray(sessions).astype("datetime64[D]")[: zz.shape[0]]
    p = np.asarray(filtered, dtype=np.float64)
    j = pit_month_index(s, regime_dates)
    keep = np.isfinite(zz).all(axis=1) & (j >= 0) & (j <= last_month)
    if not keep.any():
        raise InsufficientDataError("no labelled complete-case residual day")
    jj = j[keep]
    return ResidualPools(assets=tuple(assets), dates=s[keep], z=zz[keep], labels=np.argmax(p[jj], axis=1),
                         probs=p[jj], n_states=p.shape[1])


def mixture_support(pools: ResidualPools, q: npt.ArrayLike) -> tuple[FloatArray, FloatArray, IntArray]:
    """Exact 1-day FHS mixture (§8.2): support ``z̃`` ``(S, N)``, probabilities ``q_k/|Z_k|`` and the regime of
    each support point. Rows are the rescaled pool days of every regime (a fallback pool repeats rows).
    """
    qq = np.asarray(q, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        rows, wts, _ = pool_index(pools)
    sc = pool_scales(pools, rows, wts)
    zs = np.vstack([pools.z[rk] * sc[k] for k, rk in enumerate(rows)])  # K regimes (non-temporal)
    pr = np.concatenate([np.full(rk.size, qq[k] / rk.size) for k, rk in enumerate(rows)])
    reg = np.concatenate([np.full(rk.size, k) for k, rk in enumerate(rows)])
    return zs, pr / pr.sum(), reg.astype(np.int64)


def single_pool(pools: ResidualPools) -> ResidualPools:
    """The unconditional pool (``regime="none"``)."""
    n = pools.z.shape[0]
    return ResidualPools(assets=pools.assets, dates=pools.dates, z=pools.z, labels=np.zeros(n, dtype=np.int64),
                         probs=np.ones((n, 1)), n_states=1)


def drifted_weights(w: npt.ArrayLike, r_month: npt.ArrayLike) -> FloatArray:
    """``(…, D, N)`` buy-and-hold weights held at the start of each session of the month."""
    ww = np.asarray(w, dtype=np.float64)
    r = np.asarray(r_month, dtype=np.float64)
    g = np.cumprod(1.0 + r, axis=0)[:-1]  # growth through s − 1
    gw = ww[..., None, :] * g
    wd = gw / gw.sum(axis=-1, keepdims=True)
    return np.concatenate([np.broadcast_to(ww[..., None, :], ww.shape[:-1] + (1, ww.shape[-1])), wd], axis=-2)


class MonthResult(BaseModel):
    """Forecasts, realized losses and ``Z₂`` null partial sums of one decision month."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    t_idx: int
    next_idx: int
    h: int
    garch: list[GarchParams]
    flags: tuple[str, ...]
    q: np.ndarray
    pool_sizes: np.ndarray  # (K,)
    d_var: np.ndarray  # (models, A, P, D)
    d_es: np.ndarray
    d_loss: np.ndarray  # (P, D)
    d_null: np.ndarray  # (models, A, P, B)
    m_var: np.ndarray  # (models, A, P)
    m_es: np.ndarray
    m_loss: np.ndarray  # (P,)
    m_null: np.ndarray  # (models, A, P, B)


def month_step(*, sessions: npt.ArrayLike, logret: npt.ArrayLike, simple: npt.ArrayLike, assets: Sequence[str],
               t_idx: int, next_idx: int, regime_dates: npt.ArrayLike, filtered: npt.ArrayLike, q: npt.ArrayLike,
               month_j: int, weights: npt.ArrayLike, warm: Sequence[GarchParams] | None = None,
               n_paths: int = MC_PATHS, seed: int = 0, alphas: Sequence[float] = MC_ALPHAS,
               b_null: int = Z2_NULL_REPS, hist_window: int = HIST_VAR_WINDOW) -> MonthResult:
    """One PIT month of the backtest (§8.2).

    Parameters
    ----------
    sessions, logret, simple : arrays (T,), (T, N), (T, N)
        Calendar and log / simple returns; only rows ``≤ next_idx`` are read, and rows after
        ``t_idx`` only as realized outcomes or as the information set of later sessions.
    t_idx, next_idx : int
        Rows of ``t_k`` and ``t_{k+1}``.
    regime_dates, filtered : arrays (J,), (J, K)
        PIT regime history; ``month_j`` is the index of ``t_k`` (labels use months ``≤ month_j``).
    q : array (K,)
        ``q_{t_k+1|t_k}``.
    weights : array (P, N)
        Portfolio weights decided at ``t_k``.
    """
    r = np.asarray(simple, dtype=np.float64)
    lr = np.asarray(logret, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    qq = np.asarray(q, dtype=np.float64)
    names = tuple(assets)
    rng = np.random.default_rng(seed)
    garch, flags = fit_garch_panel(lr, t_idx, names, warm=warm)
    # σ²_{s|s−1} for the month: filter with fixed θ_k through realized returns up to s − 1 (P1).
    s2_all, z_all, _ = filter_panel(lr, next_idx, garch)
    z = z_all[: t_idx + 1]
    s2_next = s2_all[t_idx + 1: next_idx + 1]  # rows of the month; row s uses ε up to s − 1
    sig = np.sqrt(s2_next)
    pools = build_pools(z, sessions, names, regime_dates, filtered, month_j)
    mu = np.array([g.mu for g in garch])
    r_m = r[t_idx + 1: next_idx + 1]
    h = r_m.shape[0]
    if h == 0 or not np.isfinite(r_m).all():
        raise DataIntegrityError("month without complete realized returns")
    wd = drifted_weights(w, r_m)  # (P, D, N)
    d_loss = -np.einsum("pdi,di->pd", wd, r_m)
    # ---- 1-day: exact FHS mixtures (regime / none) and the trailing historical window
    supports = (mixture_support(pools, qq), mixture_support(single_pool(pools), np.ones(1)))
    loss_fhs = []
    for zs, _, _ in supports:  # regime / unconditional (non-temporal)
        rexp = np.expm1(mu[None, None, :] + sig[:, None, :] * zs[None, :, :])  # (D, S, N)
        loss_fhs.append(-np.einsum("dni,pdi->pdn", rexp, wd))  # (P, D, S)
    hist = r[t_idx + 1 - hist_window: next_idx]  # rows covering every day's trailing window
    if t_idx + 1 - hist_window < 0 or not np.isfinite(hist).all():
        raise InsufficientDataError("historical window not complete")
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(hist, hist_window, axis=0)[:h]  # (D, N, W)
    loss_hist = -np.einsum("dnw,pdn->pdw", win, wd)  # (P, D, W)
    n_a, n_p = len(alphas), w.shape[0]
    d_var = np.empty((3, n_a, n_p, h))
    d_es = np.empty((3, n_a, n_p, h))
    uni_w = np.full(hist_window, 1.0 / hist_window)
    for ai, a in enumerate(alphas):  # ≤ 2 levels (non-temporal)
        for mi, (lf, (_, pr, _)) in enumerate(zip(loss_fhs, supports, strict=True)):  # two pool models
            v, e = weighted_var_es(lf.reshape(n_p * h, -1), pr, a)
            d_var[mi, ai], d_es[mi, ai] = v.reshape(n_p, h), e.reshape(n_p, h)
        v, e = weighted_var_es(loss_hist.reshape(-1, hist_window), uni_w, a)
        d_var[2, ai], d_es[2, ai] = v.reshape(n_p, h), e.reshape(n_p, h)
    # Null draws (B, D): regime drawn once per month (as in the model), days within its pool.
    reg = supports[0][2]
    state = np.minimum(np.searchsorted(np.cumsum(qq / qq.sum()), rng.random(b_null), side="right"), qq.size - 1)
    starts = np.searchsorted(reg, np.arange(qq.size))
    sizes = np.bincount(reg, minlength=qq.size)
    u = rng.random((b_null, h))
    j_reg = starts[state][:, None] + np.minimum((u * sizes[state][:, None]).astype(np.int64),
                                                sizes[state][:, None] - 1)
    n_none = supports[1][0].shape[0]
    j_none = np.minimum((rng.random((b_null, h)) * n_none).astype(np.int64), n_none - 1)
    j_hist = np.minimum((rng.random((b_null, h)) * hist_window).astype(np.int64), hist_window - 1)
    dd = np.arange(h)[None, :]
    nulls = (loss_fhs[0][:, dd, j_reg], loss_fhs[1][:, dd, j_none], loss_hist[:, dd, j_hist])  # (P, B, D)
    d_null = np.empty((3, n_a, n_p, b_null))
    for mi, nl in enumerate(nulls):  # three models (non-temporal)
        for ai in range(n_a):
            d_null[mi, ai] = z2_null_sum(nl, d_var[mi, ai][:, None, :], d_es[mi, ai][:, None, :])
    # ---- 21-day (actual month h_k): FHS Monte Carlo, one regime month
    m_var = np.empty((2, n_a, n_p))
    m_es = np.empty((2, n_a, n_p))
    m_null = np.empty((2, n_a, n_p, b_null))
    g_end = np.prod(1.0 + r_m, axis=0) - 1.0
    m_loss = -(w @ g_end)
    for mi, (qm, am) in enumerate(((qq, np.eye(qq.size)), (np.ones(1), np.ones((1, 1))))):  # regime / none
        spec = MCSpec(kernel="fhs", n_paths=n_paths, horizon=h, seed=seed + 7919 * (mi + 1))
        paths = simulate_paths(spec, assets=names, q=qm, transmat=am, garch=garch, sigma2_next=s2_next[0],
                               pools=pools, month_sessions=h)
        sim_loss = -(paths.simple_horizon(h) @ w.T).T  # (P, M)
        pick = rng.integers(0, n_paths, size=b_null)
        for ai, a in enumerate(alphas):
            ve = [historical_var_es(sim_loss[p_], a, kind="losses") for p_ in range(n_p)]  # P portfolios
            m_var[mi, ai] = [x.var for x in ve]
            m_es[mi, ai] = [x.es for x in ve]
            nl = sim_loss[:, pick]
            m_null[mi, ai] = nl * (nl > m_var[mi, ai][:, None]) / m_es[mi, ai][:, None]
    return MonthResult(t_idx=t_idx, next_idx=next_idx, h=h, garch=garch, flags=flags, q=qq,
                       pool_sizes=np.bincount(pools.labels, minlength=pools.n_states), d_var=d_var, d_es=d_es,
                       d_loss=d_loss, d_null=d_null, m_var=m_var, m_es=m_es, m_loss=m_loss, m_null=m_null)
