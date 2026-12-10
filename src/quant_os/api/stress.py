"""Stress, hypothetical shocks, regime-switching Monte Carlo and the PIT VaR/ES backtest
(Spec 09 §10.2). I/O at the edge.

Inputs come from the lake (returns, risk-free), the Phase 5 cache (PIT weight histories and
the PIT regime history ``p_{τ|τ}``, ``q_{τ+1|τ}``) and one Spec 08 HMM fit at ``t`` (transition
matrix for simulated months 2–3). The backtest is cached as Parquet under
``reports/cache/phase4_stress/`` (git-ignored).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from quant_os.api.backtest import (
    ASSETS,
    DEFAULT_CACHE_DIR,
    cache_path,
    evaluation_panel,
    load_regimes,
    load_schedules,
)
from quant_os.core.constants import DEFAULT_SEED, MC_ALPHAS, MC_PATHS, Z2_NULL_REPS
from quant_os.core.errors import InsufficientDataError, NumericalWarning
from quant_os.data.registry import REFERENCE_WEIGHTS
from quant_os.data.settings import Settings
from quant_os.optimizers.base import ScenarioSet
from quant_os.regimes.models import RegimeMoments, RegimeSpec
from quant_os.regimes.moments import regime_moments
from quant_os.simulation.backtest import (
    DAILY_MODELS,
    MONTHLY_MODELS,
    build_pools,
    filter_panel,
    fit_garch_panel,
    month_step,
    pit_month_index,
)
from quant_os.simulation.garch import GarchParams
from quant_os.simulation.horizon_risk import backtest_stats, kupiec_power
from quant_os.simulation.regime_mc import MCPaths, MCSpec, ResidualPools, regime_inputs, simulate_paths

STRESS_CACHE_DIR = Path("reports") / "cache" / "phase4_stress"
STRESS_CACHE_VERSION = "spec09-v1"
BACKTEST_START = dt.date(2010, 12, 31)
BENCHMARKS: dict[str, dict[str, float] | None] = {"60/40": {"SPY": 0.6, "IEF": 0.4}, "EW": None,
                                                  "w_eq": dict(REFERENCE_WEIGHTS), "SPY": {"SPY": 1.0},
                                                  "SHY": {"SHY": 1.0}}
HEADLINE: dict[str, tuple[str, str, str, str] | str] = {
    "60/40": "60/40", "w_eq": "w_eq", "EW": "EW",
    "(a) ERC policy": ("a) Σ window", "ERC", "policy", "none"),
    "(b) Σ_mix ERC policy": ("b) Σ_mix", "ERC", "policy", "monthly"),
    "(c) blend ERC policy": ("c) regime_blend", "ERC", "policy", "monthly"),
    "(d) Σ_mix+VT MV(BL eq) policy": ("d) Σ_mix + VT(SHY)", "MV(BL eq)", "policy", "monthly"),
    "(e) BL tilt MV(BL tilt) policy": ("e) BL regime_tilt on Σ_mix", "MV(BL tilt)", "policy", "monthly"),
}


def benchmark_weights(name: str, assets: Sequence[str] = ASSETS) -> np.ndarray:
    tgt = BENCHMARKS[name]
    w = np.ones(len(assets)) if tgt is None else np.array([tgt.get(a, 0.0) for a in assets])
    return w / w.sum()


def _short(key: tuple[str, str, str, str]) -> str:
    v, m, p, r = key
    return f"{v.split(')')[0]}) {v.split(') ', 1)[1]} | {m} | {p}" + ("" if r in ("none", "monthly") else f" | {r}")


def portfolios_at(t: dt.date, schedules: Mapping[tuple[str, str, str, str], Any]) -> dict[str, np.ndarray]:
    """Weights decided at ``t``: benchmarks, then every cached schedule (exact duplicates dropped, §3)."""
    out: dict[str, np.ndarray] = {b: benchmark_weights(b) for b in BENCHMARKS}
    td = np.datetime64(t, "D")
    for key, sch in schedules.items():  # ≤ 42 cached schedules (non-temporal)
        pos = np.flatnonzero(sch.dates == td)
        if pos.size == 0:
            continue
        w = np.asarray(sch.weights[pos[0]], dtype=np.float64)
        w = w / w.sum()
        if any(np.max(np.abs(w - v)) < 1e-6 for v in out.values()):
            continue  # duplicate of an earlier portfolio (Spec 10 A2 spirit, exact weights)
        out[_short(key)] = w
    return out


def headline_weights(t: dt.date, schedules: Mapping[tuple[str, str, str, str], Any]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    td = np.datetime64(t, "D")
    for name, src in HEADLINE.items():  # 8 headline portfolios (non-temporal)
        if isinstance(src, str):
            out[name] = benchmark_weights(src)
            continue
        sch = schedules[src]
        pos = np.flatnonzero(sch.dates == td)
        if pos.size == 0:
            raise InsufficientDataError(f"{name}: no weight at {t}")
        w = np.asarray(sch.weights[pos[0]], dtype=np.float64)
        out[name] = w / w.sum()
    return out


class StressInputs(BaseModel):
    """Everything the current-date analysis needs (§10.2)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    as_of: dt.date
    t: dt.date  # decision date = last PIT regime date ≤ as_of
    assets: tuple[str, ...]
    sessions: np.ndarray
    simple: np.ndarray  # (T, N) NaN before listing
    logret: np.ndarray
    rf: np.ndarray
    t_idx: int
    regime_dates: np.ndarray
    filtered: np.ndarray  # (J, K) PIT p_{τ|τ}
    predicted: np.ndarray  # (J, K) PIT q_{τ+1|τ}
    month_j: int
    transmat: np.ndarray  # (K, K) at t (Spec 08 fit)
    q_check: float  # max |q_cache − p_t A| (consistency of the fit with the PIT history)
    garch: list[GarchParams]
    garch_flags: tuple[str, ...]
    sigma2_next: np.ndarray  # (N,)
    pools: ResidualPools
    moments: RegimeMoments
    sigma_t: np.ndarray  # (N, N) daily, Spec 04 estimator used by the allocations
    portfolios: dict[str, np.ndarray]
    headline: dict[str, np.ndarray]


def pit_moments(sessions: np.ndarray, simple: np.ndarray, rf: np.ndarray, t_idx: int, regime_dates: np.ndarray,
                filtered: np.ndarray, q: np.ndarray, month_j: int, assets: Sequence[str]) -> RegimeMoments:
    """Spec 08 ``regime_moments`` on the complete-case window ``≤ t`` with PIT soft weights (§6.2)."""
    r = simple[: t_idx + 1]
    s = sessions[: t_idx + 1]
    j = pit_month_index(s, regime_dates)
    keep = np.isfinite(r).all(axis=1) & (j >= 0) & (j <= month_j)
    spec = RegimeSpec()
    return regime_moments(r[keep], rf[: t_idx + 1][keep], filtered[j[keep]], q, assets=tuple(assets),
                          prior_obs=spec.moments.prior_obs, as_of=s[-1].astype(dt.date),
                          window_start=s[keep][0].astype(dt.date), window_end=s[keep][-1].astype(dt.date),
                          label="pit_" + spec.label())


def _regimes(path: Path | None, as_of: dt.date, settings: Settings) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if path is not None and (path / "regimes.parquet").exists():
        return load_regimes(path)["monthly"]
    from quant_os.api.regimes import regime_history

    hist = regime_history(dt.date(2005, 1, 1), as_of, RegimeSpec(), settings=settings, keep_states=False)
    return hist.dates.astype("datetime64[D]"), np.asarray(hist.filtered), np.asarray(hist.predicted)


def stress_inputs(as_of: dt.date, *, assets: Sequence[str] = ASSETS, cache_dir: Path = DEFAULT_CACHE_DIR,
                  settings: Settings | None = None, need_sigma_t: bool = True,
                  schedules_required: bool = True) -> StressInputs:
    """Assemble the inputs at ``t`` = last PIT regime date ``≤ as_of`` (§3, §5, §6)."""
    from quant_os.api.allocation import optimization_inputs
    from quant_os.api.regimes import regime

    settings = settings or Settings()
    names = tuple(assets)
    path = cache_path(as_of, cache_dir)
    rd, pf, pq = _regimes(path, as_of, settings)
    sessions, simple, rf = evaluation_panel(dt.date(2005, 1, 3), as_of, names, settings=settings)
    month_j = int(np.searchsorted(rd, np.datetime64(as_of, "D"), side="right")) - 1
    if month_j < 0:
        raise InsufficientDataError("no PIT regime date before as_of")
    t = rd[month_j].astype(dt.date)
    t_idx = int(np.searchsorted(sessions, np.datetime64(t, "D")))
    if sessions[t_idx] != np.datetime64(t, "D"):
        raise InsufficientDataError(f"regime date {t} is not a session")
    logret = np.log1p(simple)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        garch, gflags = fit_garch_panel(logret, t_idx, names)
    _, z, s2n = filter_panel(logret, t_idx, garch)
    pools = build_pools(z, sessions, names, rd, pf, month_j)
    q = pq[month_j]
    moments = pit_moments(sessions, simple, rf, t_idx, rd, pf, q, month_j, names)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = regime(t, RegimeSpec(), settings=settings)
    a = np.asarray(st.params.transmat)
    q_check = float(np.max(np.abs(pf[month_j] @ a / (pf[month_j] @ a).sum() - q)))
    sig = np.asarray(moments.cov_uncond)
    if need_sigma_t:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            oi = optimization_inputs(list(names), t, scenarios="none", settings=settings)
        if tuple(oi.cov.assets) != names:
            raise InsufficientDataError("Σ_t does not cover every asset")
        sig = np.asarray(oi.cov.matrix)
    ports: dict[str, np.ndarray] = {}
    head: dict[str, np.ndarray] = {}
    if path.exists() and (path / "schedules.parquet").exists():
        sch = load_schedules(path)
        ports = portfolios_at(t, sch)
        head = headline_weights(t, sch)
    elif schedules_required:
        raise FileNotFoundError(f"no Phase 5 cache at {path}")
    return StressInputs(as_of=as_of, t=t, assets=names, sessions=sessions, simple=simple, logret=logret, rf=rf,
                        t_idx=t_idx, regime_dates=rd, filtered=pf, predicted=pq, month_j=month_j, transmat=a,
                        q_check=q_check, garch=garch, garch_flags=gflags, sigma2_next=s2n, pools=pools,
                        moments=moments, sigma_t=sig, portfolios=ports, headline=head)


def copula_fits(pools: ResidualPools, end: dt.date) -> list[tuple[object, object]]:
    """Spec 05 t copula + semiparametric margins on the ``z`` of each regime pool (§7.4)."""
    from quant_os.risk.copulas import CopulaSpec, fit_copula
    from quant_os.risk.covariance import EstimationWindow
    from quant_os.risk.dependence import pseudo_observations
    from quant_os.risk.margins import fit_margins

    out: list[tuple[object, object]] = []
    for k in range(pools.n_states):  # K regimes (non-temporal)
        m = pools.labels == k
        zk = pools.z[m] / np.sqrt((pools.z[m] ** 2).mean(axis=0))  # unit second moment, as fhs (§7.3)
        win = EstimationWindow(values=np.ascontiguousarray(zk), dates=pools.dates[m], assets=pools.assets,
                               universe=pools.assets, excluded={}, end=end, length=int(m.sum()), kind="log")
        out.append((fit_copula(pseudo_observations(win), CopulaSpec()), fit_margins(win)))
    return out


def simulate_all(inp: StressInputs, *, n_paths: int = MC_PATHS, seed: int = DEFAULT_SEED,
                 kernels: Sequence[str] = ("fhs", "gaussian", "copula")) -> dict[str, MCPaths]:
    """Headline FHS, the comparison kernels and the regime sensitivities (§6, §13)."""
    p_t = inp.filtered[inp.month_j]
    q_t = inp.predicted[inp.month_j]
    k = q_t.shape[0]
    common = dict(assets=inp.assets, garch=inp.garch, sigma2_next=inp.sigma2_next, as_of=inp.t)
    out: dict[str, MCPaths] = {}
    for kern in kernels:  # ≤ 3 kernels (non-temporal)
        spec = MCSpec(kernel=kern, n_paths=n_paths, seed=seed)  # type: ignore[arg-type]
        q, a = regime_inputs("predicted", p_t, q_t, inp.transmat)
        extra: dict[str, Any] = {}
        if kern == "fhs":
            extra["pools"] = inp.pools
        elif kern == "gaussian":
            extra |= {"mu": np.log1p(inp.moments.mu), "cov": inp.moments.cov}
        else:
            extra["copulas"] = copula_fits(inp.pools, inp.t)
        out[kern] = simulate_paths(spec, q=q, transmat=a, **common, **extra)
    for name, mode in (("fhs_none", "none"), ("fhs_current", "current")):  # sensitivities (non-temporal)
        q, a = regime_inputs(mode, p_t, q_t, inp.transmat)  # type: ignore[arg-type]
        out[name] = simulate_paths(MCSpec(kernel="fhs", regime=mode, n_paths=n_paths, seed=seed), q=q,  # type: ignore[arg-type]
                                   transmat=a, pools=inp.pools, **common)
    for name, j in (("fhs_calm", 0), ("fhs_stress", k - 1)):  # certain-regime sensitivities (M8)
        e = np.zeros(k)
        e[j] = 1.0
        out[name] = simulate_paths(MCSpec(kernel="fhs", n_paths=n_paths, seed=seed), q=e, transmat=inp.transmat,
                                   pools=inp.pools, **common)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        out["fhs_soft"] = simulate_paths(MCSpec(kernel="fhs", soft_pools=True, n_paths=n_paths, seed=seed),
                                         q=q_t, transmat=inp.transmat, pools=inp.pools, **common)
    return out


def regime_mc_scenarios(as_of: dt.date, assets: Sequence[str], *, n_paths: int = MC_PATHS, seed: int = DEFAULT_SEED,
                        settings: Settings | None = None, inputs: StressInputs | None = None) -> ScenarioSet:
    """``ScenarioSet(kind="regime_mc")``: one-session FHS simple returns under ``q_{t+1|t}`` (Spec 06 Rev 4)."""
    inp = inputs if inputs is not None else stress_inputs(as_of, assets=assets, settings=settings,
                                                          need_sigma_t=False, schedules_required=False)
    if tuple(assets) != inp.assets:
        raise ValueError("inputs were built on other assets")
    p_t, q_t = inp.filtered[inp.month_j], inp.predicted[inp.month_j]
    q, a = regime_inputs("predicted", p_t, q_t, inp.transmat)
    paths = simulate_paths(MCSpec(kernel="fhs", n_paths=n_paths, horizon=1, seed=seed), assets=inp.assets, q=q,
                           transmat=a, garch=inp.garch, sigma2_next=inp.sigma2_next, pools=inp.pools, as_of=inp.t)
    return ScenarioSet(values=paths.simple_horizon(1), assets=inp.assets, kind="regime_mc",
                       n_obs=int(inp.pools.z.shape[0]), seed=seed, end=as_of)


# --------------------------------------------------------------------------------- backtest


def _bt_key(as_of: dt.date, n_paths: int, seed: int) -> str:
    payload = {"version": STRESS_CACHE_VERSION, "as_of": str(as_of), "n_paths": n_paths, "seed": seed,
               "start": str(BACKTEST_START), "headline": list(HEADLINE), "assets": ASSETS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def run_backtest(inp: StressInputs, cache_dir: Path, *, n_paths: int = MC_PATHS, seed: int = DEFAULT_SEED,
                 log: Any = print) -> Path:
    """Monthly PIT VaR/ES backtest of the headline portfolios (§8.2); writes Parquet, returns the directory.

    The loop runs over the refit dates ``t_k`` (GARCH refits are sequential with warm starts);
    every month is computed by the pure :func:`month_step`.
    """
    t0 = time.perf_counter()
    out = cache_dir / f"{inp.as_of}_{_bt_key(inp.as_of, n_paths, seed)}"
    out.mkdir(parents=True, exist_ok=True)
    sch = load_schedules(cache_path(inp.as_of, DEFAULT_CACHE_DIR))
    rd = inp.regime_dates
    last_sess = inp.sessions[-1]
    ks = [j for j in range(rd.shape[0] - 1)
          if rd[j] >= np.datetime64(BACKTEST_START) and rd[j + 1] <= last_sess]
    names = list(HEADLINE)
    daily: list[pl.DataFrame] = []
    monthly: list[pl.DataFrame] = []
    garch_rows: list[dict[str, Any]] = []
    pool_rows: list[dict[str, Any]] = []
    flags: list[str] = []
    n_a = len(MC_ALPHAS)
    d_null = np.zeros((len(DAILY_MODELS), n_a, len(names), Z2_NULL_REPS))
    m_null = np.zeros((len(MONTHLY_MODELS), n_a, len(names), Z2_NULL_REPS))
    warm = None
    for i, j in enumerate(ks):  # loop over refit dates t_k (sequential GARCH warm starts, §8.2)
        t = rd[j].astype(dt.date)
        t_idx = int(np.searchsorted(inp.sessions, rd[j]))
        nxt = int(np.searchsorted(inp.sessions, rd[j + 1]))
        w = np.vstack(list(headline_weights(t, sch).values()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = month_step(sessions=inp.sessions, logret=inp.logret, simple=inp.simple, assets=inp.assets,
                             t_idx=t_idx, next_idx=nxt, regime_dates=rd, filtered=inp.filtered,
                             q=inp.predicted[j], month_j=j, weights=w, warm=warm, n_paths=n_paths, seed=seed + i)
        warm = res.garch
        flags += [f"{t}: {f}" for f in res.flags]
        days = inp.sessions[t_idx + 1: nxt + 1]
        for mi, model in enumerate(DAILY_MODELS):  # three models × levels (non-temporal)
            for ai, a in enumerate(MC_ALPHAS):
                daily.append(pl.DataFrame({
                    "t_k": np.repeat(np.datetime64(t, "D"), len(names) * res.h), "date": np.tile(days, len(names)),
                    "portfolio": np.repeat(names, res.h), "model": model, "alpha": a,
                    "var": res.d_var[mi, ai].ravel(), "es": res.d_es[mi, ai].ravel(), "loss": res.d_loss.ravel()}))
        for mi, model in enumerate(MONTHLY_MODELS):
            for ai, a in enumerate(MC_ALPHAS):
                monthly.append(pl.DataFrame({
                    "t_k": [np.datetime64(t, "D")] * len(names), "h": res.h, "portfolio": names, "model": model,
                    "alpha": a, "var": res.m_var[mi, ai], "es": res.m_es[mi, ai], "loss": res.m_loss}))
        d_null += res.d_null
        m_null += res.m_null
        pool_rows.append({"t_k": t, **{f"pool{k}": int(c) for k, c in enumerate(res.pool_sizes)},
                          **{f"q{k}": float(x) for k, x in enumerate(res.q)}})
        garch_rows += [{"t_k": t, "asset": g.asset, "kind": g.kind, "mu": g.mu, "omega": g.omega, "alpha": g.alpha,
                        "gamma": g.gamma, "beta": g.beta, "nu": g.nu, "persistence": g.persistence,
                        "at_bound": g.at_bound, "n_obs": g.n_obs} for g in res.garch]
        if i % 24 == 0:
            log(f"  backtest {t}: {i + 1}/{len(ks)} months, pools {res.pool_sizes.tolist()}, "
                f"{time.perf_counter() - t0:.0f}s")
    pl.concat(daily).write_parquet(out / "daily.parquet")
    pl.concat(monthly).write_parquet(out / "monthly.parquet")
    pl.DataFrame(garch_rows).write_parquet(out / "garch_history.parquet")
    pl.DataFrame(pool_rows).write_parquet(out / "pools.parquet")
    nulls = []
    for kind, arr, models in (("daily", d_null, DAILY_MODELS), ("monthly", m_null, MONTHLY_MODELS)):
        for mi, model in enumerate(models):  # ≤ 3 models × levels × portfolios (non-temporal)
            for ai, a in enumerate(MC_ALPHAS):
                for pi, name in enumerate(names):
                    nulls.append(pl.DataFrame({"kind": kind, "model": model, "alpha": a, "portfolio": name,
                                               "b": np.arange(Z2_NULL_REPS), "sum": arr[mi, ai, pi]}))
    pl.concat(nulls).write_parquet(out / "z2_null.parquet")
    (out / "manifest.json").write_text(json.dumps({
        "version": STRESS_CACHE_VERSION, "as_of": str(inp.as_of), "n_paths": n_paths, "seed": seed,
        "months": len(ks), "flags": flags, "seconds": round(time.perf_counter() - t0, 1)}, indent=2),
        encoding="utf-8")
    log(f"  backtest written to {out} in {time.perf_counter() - t0:.0f}s ({len(ks)} months)")
    return out


def backtest_cache(inp: StressInputs, cache_dir: Path = STRESS_CACHE_DIR, *, n_paths: int = MC_PATHS,
                   seed: int = DEFAULT_SEED, rebuild: bool = False, cache_only: bool = False,
                   log: Any = print) -> Path:
    path = cache_dir / f"{inp.as_of}_{_bt_key(inp.as_of, n_paths, seed)}"
    ready = all((path / f).exists() for f in ("daily.parquet", "monthly.parquet", "z2_null.parquet",
                                              "manifest.json"))
    if ready and not rebuild:
        log(f"  reusing backtest cache {path}")
        return path
    if cache_only:
        raise FileNotFoundError(f"no complete Spec 09 backtest cache at {path} (run without --cache-only)")
    return run_backtest(inp, cache_dir, n_paths=n_paths, seed=seed, log=log)


def backtest_summary(path: Path) -> pl.DataFrame:
    """Kupiec, Christoffersen, conditional coverage, ``Z₂`` and Kupiec power per scheme × model × portfolio × α."""
    rows: list[dict[str, Any]] = []
    nulls = pl.read_parquet(path / "z2_null.parquet")
    for kind, fname in (("daily", "daily.parquet"), ("monthly", "monthly.parquet")):  # two schemes
        df = pl.read_parquet(path / fname).sort(["portfolio", "model", "alpha", "t_k"]
                                                + (["date"] if kind == "daily" else []))
        for key, g in df.group_by(["portfolio", "model", "alpha"], maintain_order=True):
            port, model, a = str(key[0]), str(key[1]), float(key[2])
            ns = nulls.filter((pl.col("kind") == kind) & (pl.col("model") == model) & (pl.col("alpha") == a)
                              & (pl.col("portfolio") == port)).sort("b")["sum"].to_numpy()
            st = backtest_stats(g["loss"].to_numpy(), g["var"].to_numpy(), g["es"].to_numpy(), a, null_sums=ns)
            rows.append({"scheme": "1-day" if kind == "daily" else "21-day (month)", "portfolio": port,
                         "model": model, "alpha": a, **st.model_dump(),
                         "kupiec_power_2x": kupiec_power(st.n, a)})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- dashboard caches (Spec 12 §7)

DASHBOARD_SIGMAS = "sigmas_t.npz"
DASHBOARD_PATHS = "paths_fhs.npz"


def stress_cache_path(as_of: dt.date, cache_dir: Path = STRESS_CACHE_DIR, *, n_paths: int = MC_PATHS,
                      seed: int = DEFAULT_SEED) -> Path:
    """Directory of the Spec 09 caches for ``as_of`` (backtest Parquet and dashboard NPZ)."""
    return cache_dir / f"{as_of}_{_bt_key(as_of, n_paths, seed)}"


def write_dashboard_cache(path: Path, inp: StressInputs, paths: MCPaths, oi: Any) -> tuple[Path, Path]:
    """Write the two fast-lane caches of Spec 12 §7 (Rev 1 R1 adds the panel and optimizer inputs).

    ``sigmas_t.npz``: ``Σ_stress, Σ_t, Σ_calm, Σ_mix`` (daily simple-return units), assets, ``t``,
    the evaluation panel (sessions, simple returns, rf) up to ``as_of``, the weights of the
    distinct portfolios at ``t`` and the historical-scenario optimization inputs at ``t``.
    ``paths_fhs.npz``: the headline FHS log-return paths ``(M, 63, N)`` as ``float32`` and the
    simulated monthly regimes.
    """
    path.mkdir(parents=True, exist_ok=True)
    names = list(inp.portfolios)
    sc = oi.scenarios
    cc = oi.clustering_corr
    p1 = path / DASHBOARD_SIGMAS
    np.savez_compressed(
        p1, version=np.array(STRESS_CACHE_VERSION), assets=np.array(inp.assets), t=np.array(str(inp.t)),
        as_of=np.array(str(inp.as_of)),
        sigma_stress=np.asarray(inp.moments.cov[-1]), sigma_t=np.asarray(inp.sigma_t),
        sigma_calm=np.asarray(inp.moments.cov[0]), sigma_mix=np.asarray(inp.moments.cov_mix),
        sessions=inp.sessions.astype("datetime64[D]").astype(np.int64), simple=inp.simple, rf=np.asarray(inp.rf),
        portfolio_names=np.array(names), portfolio_weights=np.vstack([inp.portfolios[k] for k in names]),
        headline_names=np.array(list(inp.headline)), headline_weights=np.vstack(list(inp.headline.values())),
        oi_cov=np.asarray(oi.cov.matrix), oi_cov_assets=np.array(oi.cov.assets), oi_cov_n_obs=oi.cov.n_obs,
        oi_universe=np.array(oi.universe), oi_corr=np.asarray(cc) if cc is not None else np.zeros((0, 0)),
        oi_scenarios=np.asarray(sc.values) if sc is not None else np.zeros((0, 0)),
        oi_scenario_assets=np.array(sc.assets if sc is not None else ()),
        oi_scenario_n_obs=sc.n_obs if sc is not None else 0,
        oi_class_assets=np.array(list(oi.asset_classes)), oi_class_names=np.array(list(oi.asset_classes.values())))
    p2 = path / DASHBOARD_PATHS
    np.savez(p2, version=np.array(STRESS_CACHE_VERSION), assets=np.array(paths.assets),
             log_returns=paths.log_returns.astype(np.float32), states=np.asarray(paths.states, dtype=np.int8),
             seed=paths.seed, kernel=np.array(paths.kernel), regime=np.array(paths.regime))
    return p1, p2
