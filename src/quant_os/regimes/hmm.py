"""Gaussian hidden Markov model: prefix-scan filtering, EM with missing data, labels (Spec 08 §6).

Pure numpy / scipy. The forward and backward recursions are evaluated as products of
non-negative ``K × K`` matrices with a Hillis–Steele prefix scan: ``⌈log₂ n⌉`` batched
``matmul`` passes (a loop over doubling levels, not over dates — CLAUDE.md rule 2).
Missing feature coordinates are marginalized exactly out of the Gaussian emissions.
Smoothed probabilities are computed only inside EM and for hindsight diagnostics.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

from quant_os.core.constants import STRESS_WEIGHTS
from quant_os.core.errors import ConvergenceWarning, InsufficientDataError
from quant_os.regimes.models import FeatureMatrix, HMMParams, HMMSpec

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
LOG_2PI = math.log(2.0 * math.pi)
STARTPROB_FLOOR = 1e-8  # keeps α_0 > 0 when γ_1 is one-hot
SCALE_TOL = 1e-12  # NaN-aware std at or below ⇒ constant feature (E3)
MIN_OBS_SHARE = 0.8  # a training row is "valid" with ≥ ⌈0.8 d⌉ observed features (§6.3)


# ------------------------------------------------------------------------------ emissions


def log_emissions(x: FloatArray, means: FloatArray, covars: FloatArray, covariance_type: str) -> FloatArray:
    """``log N(x_{j,o_j}; m_{k,o_j}, V_{k,o_j o_j})`` as an ``(n, K)`` array (§6.5).

    NaN coordinates are marginalized out (exact for Gaussians); a row with no observed
    coordinate has log-density 0 (``b ≡ 1``, a pure prediction step).
    """
    obs = np.isfinite(x)
    n, k = x.shape[0], means.shape[0]
    if covariance_type == "diag":
        diff = np.where(obs[:, None, :], x[:, None, :] - means[None, :, :], 0.0)
        term = -0.5 * (LOG_2PI + np.log(covars)[None, :, :] + diff**2 / covars[None, :, :])
        return np.where(obs[:, None, :], term, 0.0).sum(axis=2)
    out = np.zeros((n, k))
    patterns, inv = np.unique(obs, axis=0, return_inverse=True)
    inv = inv.ravel()
    for p_idx, pat in enumerate(patterns):  # distinct missing patterns (few, non-temporal)
        if not pat.any():
            continue
        rows = inv == p_idx
        xo = x[np.ix_(rows, pat)]
        for s in range(k):  # K ≤ 6 states (non-temporal)
            sub = covars[s][np.ix_(pat, pat)]
            chol = np.linalg.cholesky(sub)
            z = np.linalg.solve(chol, (xo - means[s, pat]).T)
            logdet = 2.0 * np.log(np.diag(chol)).sum()
            out[rows, s] = -0.5 * (pat.sum() * LOG_2PI + logdet + (z**2).sum(axis=0))
    return out


# ---------------------------------------------------------------------------- prefix scan


def prefix_products(mats: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Inclusive prefix products ``P_j = M_j M_{j−1} ⋯ M_0`` of non-negative matrices.

    Hillis–Steele scan: ``⌈log₂ n⌉`` passes, each one batched ``matmul``. Every partial
    product is divided by its largest entry; the log of the true scale is returned
    (``P_j = exp(L_j) · G_j``), so long products never under- or overflow.

    Returns
    -------
    G : (n, K, K) normalized products (max entry 1); L : (n,) log scales.
    """
    g = np.array(mats, dtype=np.float64, copy=True)
    m = g.max(axis=(1, 2))
    if (m <= 0.0).any():
        raise FloatingPointError("a transition-emission matrix vanished")
    g /= m[:, None, None]
    lg = np.log(m)
    n, d = g.shape[0], 1
    while d < n:  # doubling levels: ⌈log₂ n⌉ iterations, not a loop over dates
        prod = np.matmul(g[d:], g[:-d])
        s = prod.max(axis=(1, 2))
        if (s <= 0.0).any():
            raise FloatingPointError("prefix product vanished (underflow)")
        g_new, l_new = g.copy(), lg.copy()
        g_new[d:] = prod / s[:, None, None]
        l_new[d:] = lg[d:] + lg[:-d] + np.log(s)
        g, lg = g_new, l_new
        d *= 2
    return g, lg


@dataclass(frozen=True)
class FilterResult:
    """Filtered quantities of one pass (§6.2)."""

    filtered: FloatArray  # (n, K) p_{j|j}
    predicted: FloatArray  # (n, K) q_{j+1|j}
    loglik: FloatArray  # (n,) log p(y_{1:j})


def _scaled(logb: FloatArray) -> tuple[FloatArray, FloatArray]:
    c = logb.max(axis=1)
    return np.exp(logb - c[:, None]), c


def forward(logb: FloatArray, transmat: FloatArray, startprob: FloatArray) -> FilterResult:
    """Filtered probabilities and log-likelihood path by prefix scan."""
    b, c = _scaled(logb)
    n, k = b.shape
    mats = np.empty((n, k, k))
    mats[0] = np.diag(b[0] * startprob)
    mats[1:] = b[1:, :, None] * transmat.T[None, :, :]  # diag(b_j) Aᵀ
    g, lg = prefix_products(mats)
    alpha = g.sum(axis=2)  # G_j @ 1
    tot = alpha.sum(axis=1)
    filt = alpha / tot[:, None]
    ll = np.log(tot) + lg + np.cumsum(c)
    return FilterResult(filtered=filt, predicted=filt @ transmat, loglik=ll)


def backward(logb: FloatArray, transmat: FloatArray) -> FloatArray:
    """Normalized backward vectors ``β_j ∝ p(y_{j+1:n} | S_j)`` by a suffix scan."""
    b, _ = _scaled(logb)
    n, k = b.shape
    beta = np.ones((n, k))
    if n == 1:
        return beta / k
    # N_i = A diag(b_i), i = 1..n−1; β_j = N_{j+1} ⋯ N_{n−1} 1. Reversed sequence R_i = N_{n−1−i}
    # turns the suffix product into the prefix form R_i R_{i−1} ⋯ R_0.
    nmat = transmat[None, :, :] * b[1:, None, :]
    g, _ = prefix_products(nmat[::-1])
    suffix = g.sum(axis=2)  # (n−1, K): row i ↔ β_{n−2−i}
    beta[:-1] = suffix[::-1]
    return beta / beta.sum(axis=1, keepdims=True)


def hmm_filter(x: FloatArray, params: HMMParams) -> FilterResult:
    """Filter standardized-on-the-fly features ``x`` (original units, columns = ``params.features``)."""
    z = (x - params.center) / params.scale
    return forward(log_emissions(z, params.means, params.covars, params.covariance_type),
                   params.transmat, params.startprob)


def smooth(logb: FloatArray, transmat: FloatArray, startprob: FloatArray) -> tuple[FloatArray, FilterResult]:
    """Smoothed ``γ_{j|n}`` (EM-internal / hindsight diagnostics only, Q13)."""
    fr = forward(logb, transmat, startprob)
    beta = backward(logb, transmat)
    gam = fr.filtered * beta
    return gam / gam.sum(axis=1, keepdims=True), fr


def hmm_smoother(x: FloatArray, params: HMMParams) -> FloatArray:
    """Hindsight smoothed probabilities; **never** an optimizer input (Spec 08 §6.6)."""
    z = (x - params.center) / params.scale
    gam, _ = smooth(log_emissions(z, params.means, params.covars, params.covariance_type),
                    params.transmat, params.startprob)
    return gam


# ------------------------------------------------------------------------------------- EM


@dataclass
class _Theta:
    means: FloatArray
    covars: FloatArray
    transmat: FloatArray
    startprob: FloatArray


def _em(z: FloatArray, theta: _Theta, spec: HMMSpec) -> tuple[_Theta, float, int, bool]:
    obs = np.isfinite(z)
    zf = np.where(obs, z, 0.0)
    k, d = theta.means.shape
    prev = -np.inf
    ll = -np.inf
    converged = False
    it = 0
    for it in range(1, spec.max_iter + 1):  # EM iterations (non-temporal)
        logb = log_emissions(z, theta.means, theta.covars, spec.covariance_type)
        fr = forward(logb, theta.transmat, theta.startprob)
        beta = backward(logb, theta.transmat)
        gam = fr.filtered * beta
        gam /= gam.sum(axis=1, keepdims=True)
        ll = float(fr.loglik[-1])
        b, _ = _scaled(logb)
        if z.shape[0] > 1:
            xi = fr.filtered[:-1, :, None] * theta.transmat[None] * (b[1:] * beta[1:])[:, None, :]
            xi /= xi.sum(axis=(1, 2), keepdims=True)
            counts = xi.sum(axis=0)
        else:
            counts = np.zeros((k, k))
        trans = counts + spec.trans_pseudocount
        rowsum = trans.sum(axis=1, keepdims=True)
        trans = np.where(rowsum > 0, trans / np.where(rowsum > 0, rowsum, 1.0), 1.0 / k)
        start = gam[0] + STARTPROB_FLOOR
        start /= start.sum()
        if spec.covariance_type == "diag":
            wsum = gam.T @ obs.astype(np.float64)  # (K, d)
            safe = np.where(wsum > 0, wsum, 1.0)
            means = np.where(wsum > 0, (gam.T @ zf) / safe, theta.means)
            sq = np.where(obs[:, None, :], (z[:, None, :] - means[None]) ** 2, 0.0)  # (n, K, d)
            var = np.einsum("nk,nkd->kd", gam, sq) / safe
            covars = np.maximum(np.where(wsum > 0, var, theta.covars), spec.var_floor)
        else:
            means, covars = _full_mstep(z, obs, gam, theta, spec.var_floor)
        theta = _Theta(means, covars, trans, start)
        if np.isfinite(prev) and abs(ll - prev) <= spec.tol * max(1.0, abs(prev)):
            converged = True
            break
        prev = ll
    # final log-likelihood at the returned parameters
    logb = log_emissions(z, theta.means, theta.covars, spec.covariance_type)
    ll = float(forward(logb, theta.transmat, theta.startprob).loglik[-1])
    return theta, ll, it, converged


def _full_mstep(z: FloatArray, obs: BoolArray, gam: FloatArray, theta: _Theta,
                floor: float) -> tuple[FloatArray, FloatArray]:
    """ECM step with conditional expectations of missing coordinates (Ghahramani & Jordan 1994)."""
    n, d = z.shape
    k = gam.shape[1]
    means = np.empty((k, d))
    covars = np.empty((k, d, d))
    patterns, inv = np.unique(obs, axis=0, return_inverse=True)
    inv = inv.ravel()
    for s in range(k):  # states (non-temporal)
        m, v = theta.means[s], theta.covars[s]
        yhat = np.where(obs, z, 0.0)
        cadd = np.zeros((d, d))
        for p_idx, pat in enumerate(patterns):  # missing patterns (non-temporal)
            rows = inv == p_idx
            mis = ~pat
            if not mis.any():
                continue
            w = gam[rows, s]
            if pat.any():
                voo = v[np.ix_(pat, pat)]
                vmo = v[np.ix_(mis, pat)]
                gain = np.linalg.solve(voo, vmo.T).T  # V_mo V_oo⁻¹
                yhat[np.ix_(rows, mis)] = m[mis] + (z[np.ix_(rows, pat)] - m[pat]) @ gain.T
                ccond = v[np.ix_(mis, mis)] - gain @ vmo.T
            else:
                yhat[np.ix_(rows, mis)] = m[mis]
                ccond = v[np.ix_(mis, mis)]
            cadd[np.ix_(mis, mis)] += w.sum() * ccond
        wk = gam[:, s].sum()
        mu = (gam[:, s] @ yhat) / wk
        dev = yhat - mu
        cov = (dev * gam[:, s, None]).T @ dev / wk + cadd / wk
        cov = 0.5 * (cov + cov.T)
        lam, vec = np.linalg.eigh(cov)
        cov = (vec * np.maximum(lam, floor)) @ vec.T
        means[s], covars[s] = mu, 0.5 * (cov + cov.T)
    return means, covars


def _random_start(z: FloatArray, k: int, rng: np.random.Generator, covariance_type: str) -> _Theta:
    d = z.shape[1]
    obs = np.isfinite(z)
    complete = np.flatnonzero(obs.all(axis=1))
    pool = complete if complete.size >= k else np.argsort(-obs.sum(axis=1), kind="stable")[: max(k, 1)]
    idx = rng.choice(pool, size=k, replace=pool.size < k)
    means = np.where(obs[idx], z[idx], 0.0)
    covars = np.ones((k, d)) if covariance_type == "diag" else np.repeat(np.eye(d)[None], k, axis=0)
    trans = 0.9 * np.eye(k) + 0.1 / k
    return _Theta(means, covars, trans / trans.sum(axis=1, keepdims=True), np.full(k, 1.0 / k))


def _n_params(k: int, d: int, covariance_type: str) -> int:
    cov = k * d if covariance_type == "diag" else k * d * (d + 1) // 2
    return k * d + cov + k * (k - 1) + (k - 1)


# --------------------------------------------------------------------------------- labels


def stress_scores(means: FloatArray, features: Sequence[str]) -> FloatArray:
    """``z_k = w_sᵀ m_k`` on standardized means, ``w_s`` = STRESS_WEIGHTS / 5 (§6.4)."""
    w = np.array([STRESS_WEIGHTS.get(f, 0.0) for f in features]) / 5.0
    return means @ w


def _canonical_order(means: FloatArray, features: Sequence[str]) -> npt.NDArray[np.int64]:
    z = np.round(stress_scores(means, features), 9)
    tie = means[:, list(features).index("ln_vix")] if "ln_vix" in features else np.zeros(means.shape[0])
    return np.lexsort((tie, z))


def _permute(theta: _Theta, order: npt.NDArray[np.int64]) -> _Theta:
    return _Theta(theta.means[order], theta.covars[order], theta.transmat[np.ix_(order, order)],
                  theta.startprob[order])


def label_flip(prev: HMMParams | None, new: HMMParams) -> bool:
    """Hungarian matching of state means (original units) disagrees with the canonical order (§6.4)."""
    if prev is None or prev.features != new.features or prev.n_states != new.n_states:
        return False
    a, b = prev.means_original() / new.scale, new.means_original() / new.scale
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(cost)
    return bool((cols[np.argsort(rows)] != np.arange(new.n_states)).any())


# ----------------------------------------------------------------------------------- fit


def training_rows(x: FloatArray, min_train: int) -> tuple[int, int]:
    """First row with any observed feature and the count of valid rows (§6.3, E1–E2)."""
    obs = np.isfinite(x)
    anyobs = obs.any(axis=1)
    if not anyobs.any():
        raise InsufficientDataError("no observed feature in the training window")
    first = int(np.argmax(anyobs))
    need = math.ceil(MIN_OBS_SHARE * x.shape[1])
    valid = int((obs[first:].sum(axis=1) >= need).sum())
    if valid < min_train:
        raise InsufficientDataError(f"regime model needs >= {min_train} monthly rows with "
                                    f">= {need} observed features, got {valid}")
    return first, valid


def fit_hmm(features: FeatureMatrix, spec: HMMSpec, *, warm_start: HMMParams | None = None) -> HMMParams:
    """EM fit on every row of ``features`` (data known at its ``as_of``), canonical labels.

    Raises
    ------
    InsufficientDataError
        Fewer than ``spec.min_train`` valid rows (E2).
    """
    x_all = np.asarray(features.values, dtype=np.float64)
    if isinstance(spec.window, int):
        x_all = x_all[-spec.window:]
    first, _ = training_rows(x_all, spec.min_train)
    x = x_all[first:]
    names = list(features.columns)
    center = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0)
    cnt = np.isfinite(x).sum(axis=0)
    scale = np.sqrt(np.nanmean((x - center) ** 2, axis=0))
    keep = (cnt >= 2) & np.isfinite(scale) & (scale > SCALE_TOL)
    if not keep.any():
        raise InsufficientDataError("every feature is constant or unobserved in the training window")
    dropped = [f for f, kp in zip(names, keep, strict=True) if not kp]
    if dropped:
        warnings.warn(f"constant / unobserved features dropped from the HMM fit: {dropped}", stacklevel=2)
    used = tuple(f for f, kp in zip(names, keep, strict=True) if kp)
    center, scale = center[keep], scale[keep]
    z = (x[:, keep] - center) / scale
    k = spec.n_states

    starts: list[tuple[int, _Theta]] = []
    if warm_start is not None and warm_start.features == used and warm_start.n_states == k \
            and warm_start.covariance_type == spec.covariance_type:
        m0 = (warm_start.means_original() - center) / scale
        ratio = warm_start.scale / scale
        if spec.covariance_type == "diag":
            c0 = np.maximum(warm_start.covars * ratio**2, spec.var_floor)
        else:
            c0 = warm_start.covars * np.outer(ratio, ratio)[None]
        starts.append((-1, _Theta(m0, c0, np.array(warm_start.transmat), np.array(warm_start.startprob))))
    for i in range(spec.n_init):  # random starts (non-temporal)
        starts.append((i, _random_start(z, k, np.random.default_rng(spec.seed + i), spec.covariance_type)))

    best: tuple[float, int, _Theta, int, bool] | None = None
    for idx, th in starts:  # ≤ n_init + 1 EM runs (non-temporal)
        theta, ll, it, conv = _em(z, th, spec)
        if best is None or ll > best[0] + 1e-9 * max(1.0, abs(best[0])):
            best = (ll, idx, theta, it, conv)
    assert best is not None
    ll, idx, theta, it, conv = best
    if not conv:
        warnings.warn(f"EM did not converge in {spec.max_iter} iterations", ConvergenceWarning, stacklevel=2)
    order = _canonical_order(theta.means, used)
    theta = _permute(theta, order)
    p = _n_params(k, len(used), spec.covariance_type)
    n_obs = int(z.shape[0])
    return HMMParams(
        features=used, means=theta.means, covars=theta.covars, transmat=theta.transmat,
        startprob=theta.startprob, center=center, scale=scale, covariance_type=spec.covariance_type,
        loglik=ll, n_iter=it, converged=conv, n_obs=n_obs, bic=-2.0 * ll + p * math.log(n_obs),
        aic=-2.0 * ll + 2.0 * p, stress_scores=stress_scores(theta.means, used), seed=spec.seed,
        start_index=idx)


def used_columns(features: FeatureMatrix, params: HMMParams) -> FloatArray:
    pos = {c: i for i, c in enumerate(features.columns)}
    return np.asarray(features.values, dtype=np.float64)[:, [pos[f] for f in params.features]]
