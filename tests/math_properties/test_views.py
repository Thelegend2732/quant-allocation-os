"""Spec 07 §13.2 (VW1–VW6): view schema, TOML files, signal views, pick matrix."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest

from quant_os.core.constants import TRADING_DAYS, VIEW_SIGNAL_IC
from quant_os.optimizers import (
    HeLitterman,
    Idzorek,
    Inactive,
    Leg,
    Manual,
    SignalViewSpec,
    ViewCandidate,
    ViewSpec,
    active_views,
    build_pick_matrix,
    default_signal_views,
    parse_views,
)
from quant_os.optimizers.views import macro_carry_view, macro_zscore, momentum_view
from tests.opt_helpers import CLASSES, TICKERS, ticker_cov

A = tuple(sorted(TICKERS))
S = ticker_cov(A)
W = np.full(len(A), 1 / len(A))
TAU = 0.05
D0 = dt.date(2024, 1, 31)


def cand(name="v", long=("SPY",), short=None, q=0.02, unc=None, w_long="equal", lw=None):
    return ViewCandidate(name, "relative" if short else "absolute",
                         Leg(assets=long, weighting=w_long, weights=lw),
                         None if short is None else Leg(assets=short), "static", unc, q_ann=q)


def test_vw1_pick_rows() -> None:
    ps = build_pick_matrix([cand("a", ("SPY", "EFA")), cand("r", ("EEM",), ("EFA", "SPY"))], A, W, S, TAU)
    assert ps.p[0].sum() == pytest.approx(1.0) and ps.p[1].sum() == pytest.approx(0.0, abs=1e-15)
    assert ps.p[1][A.index("EEM")] == 1.0 and ps.p[1][A.index("EFA")] == -0.5
    np.testing.assert_allclose(ps.q, [0.02 / TRADING_DAYS] * 2)
    np.testing.assert_allclose(ps.omega[0], TAU * ps.p[0] @ S @ ps.p[0], rtol=1e-14)


def test_vw1_equilibrium_and_explicit_weighting() -> None:
    w = np.linspace(1, 2, len(A))
    w /= w.sum()
    ps = build_pick_matrix([cand("e", ("LQD", "HYG"), w_long="equilibrium"),
                            cand("x", ("LQD", "HYG"), w_long="explicit", lw={"LQD": 3.0, "HYG": 1.0})],
                           A, w, S, TAU)
    i, j = A.index("LQD"), A.index("HYG")
    assert ps.p[0][i] / ps.p[0][j] == pytest.approx(w[i] / w[j])
    assert ps.p[1][i] == pytest.approx(0.75) and ps.p[1][j] == pytest.approx(0.25)


@pytest.mark.parametrize("bad", [
    {"kind": "relative", "long": Leg(assets=("SPY",)), "short": Leg(assets=("SPY",))},
    {"kind": "relative", "long": Leg(assets=("SPY",))},
    {"kind": "absolute", "long": Leg(assets=("SPY",)), "short": Leg(assets=("EFA",))},
    {"kind": "absolute", "long": Leg(assets=("SPY",)), "q_ann": math.nan},
])
def test_vw1_invalid_specs(bad) -> None:
    kw = {"name": "x", "q_ann": 0.01, "effective_from": D0, **bad}
    with pytest.raises(ValueError):
        ViewSpec(**kw)


def test_vw1_unknown_ticker_and_invalid_leg() -> None:
    with pytest.raises(ValueError):
        Leg(assets=("SPY", "SPY"))
    with pytest.raises(ValueError):
        Leg(assets=("SPY",), weighting="explicit")
    ps = build_pick_matrix([cand("u", ("ZZZ",))], A, W, S, TAU)  # not in universe ⇒ ineligible
    assert ps.dropped == {"u": "leg_ineligible"}


def test_vw2_eligibility_renormalize_vs_drop() -> None:
    el = tuple(a for a in A if a != "HYG")
    s = ticker_cov(el)
    w = np.full(len(el), 1 / len(el))
    c = cand("c", ("LQD", "HYG"), ("IEF",))
    ren = build_pick_matrix([c], el, w, s, TAU)
    assert ren.p[0][el.index("LQD")] == 1.0
    drp = build_pick_matrix([c], el, w, s, TAU, on_ineligible="drop")
    assert drp.k == 0 and drp.dropped == {"c": "leg_ineligible"}
    gone = build_pick_matrix([cand("h", ("HYG",))], el, w, s, TAU)
    assert gone.dropped == {"h": "leg_ineligible"}


def test_vw2_degenerate_view_portfolio_dropped() -> None:
    a = ("X", "Y", "Z")
    s = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 2.0]]) * 1e-4
    ps = build_pick_matrix([cand("twin", ("X",), ("Y",))], a, np.full(3, 1 / 3), s, TAU)
    assert ps.dropped == {"twin": "degenerate_view_portfolio"}


def test_vw3_activity_window() -> None:
    v = ViewSpec(name="v", kind="absolute", long=Leg(assets=("GLD",)), q_ann=0.02,
                 effective_from=D0, expires=D0 + dt.timedelta(days=10))
    assert not v.active(D0 - dt.timedelta(days=1))
    assert v.active(D0) and v.active(D0 + dt.timedelta(days=10))
    assert not v.active(D0 + dt.timedelta(days=11))
    assert active_views([v], D0 - dt.timedelta(days=1)) == ()
    with pytest.raises(ValueError):
        active_views([v, v], D0)


TOML = """
schema_version = 1
[[view]]
name = "gold_absolute"
kind = "absolute"
long = { assets = ["GLD"] }
q_ann = 0.02
uncertainty = { idzorek = 0.25 }
effective_from = 2026-12-07
rationale = "illustrative"

[[view]]
name = "em_over_dm"
kind = "relative"
long  = { assets = ["EEM"] }
short = { assets = ["EFA"], weighting = "equal" }
q_ann = 0.015
uncertainty = { manual_std_ann = 0.05 }
effective_from = 2026-12-07

[[view]]
name = "hl"
kind = "absolute"
long = { assets = ["spy"] }
q_ann = 0.03
uncertainty = "he_litterman"
effective_from = 2026-12-07
expires = 2027-01-31
"""


def test_vw4_toml_roundtrip_and_errors() -> None:
    vs = parse_views(TOML)
    assert [v.name for v in vs] == ["gold_absolute", "em_over_dm", "hl"]
    assert vs[0].uncertainty == Idzorek(confidence=0.25)
    assert vs[1].uncertainty == Manual(std_ann=0.05) and vs[1].short is not None
    assert vs[2].uncertainty == HeLitterman() and vs[2].long.assets == ("SPY",)
    assert vs[2].expires == dt.date(2027, 1, 31)
    with pytest.raises(ValueError):
        parse_views(TOML.replace("schema_version = 1", "schema_version = 2"))
    with pytest.raises(ValueError):
        parse_views(TOML.replace('name = "hl"', 'name = "gold_absolute"'))
    with pytest.raises(ValueError):
        parse_views(TOML.replace('"he_litterman"', '{ confidence = 0.3 }'))


def test_illustrative_view_file_parses() -> None:
    from pathlib import Path

    from quant_os.optimizers import load_view_file

    path = Path(__file__).resolve().parents[2] / "config" / "views" / "illustrative.toml"
    vs = load_view_file(path)
    assert vs and all(v.effective_from >= dt.date(2026, 11, 30) for v in vs)


def _momentum_panel(n_rows: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, size=(n_rows, len(A)))
    drift = np.linspace(-0.002, 0.002, len(A))
    return x + drift


def test_vw5_momentum_matches_local_transcription() -> None:
    x = _momentum_panel(252)
    spec = SignalViewSpec(name="m", signal="momentum_xs")
    v = momentum_view(spec, x, A, CLASSES)
    assert isinstance(v, ViewCandidate)
    score = x[0:231].sum(axis=0)
    risky = [i for i, a in enumerate(A) if CLASSES[a] != "rates_short"]
    order = sorted(risky, key=lambda i: (-score[i], A[i]))
    assert set(v.long.assets) == {A[i] for i in order[:3]}
    assert v.short is not None and set(v.short.assets) == {A[i] for i in order[-3:]}
    assert "SHY" not in v.long.assets + v.short.assets
    # the last 21 sessions are skipped: changing them does not change the view
    y = x.copy()
    y[-21:] += 0.5
    assert momentum_view(spec, y, A, CLASSES) == v


def test_vw5_momentum_insufficient_history_and_coverage() -> None:
    spec = SignalViewSpec(name="m", signal="momentum_xs")
    assert momentum_view(spec, _momentum_panel(200), A, CLASSES) == Inactive("m", "signal_insufficient_history")
    x = _momentum_panel(252)
    x[:, :10] = np.nan  # only 4 assets left to rank (< 2n)
    assert isinstance(momentum_view(spec, x, A, CLASSES), Inactive)


def test_vw5_macro_zscore_uses_only_given_window() -> None:
    rng = np.random.default_rng(3)
    v = rng.normal(2.0, 0.3, 1300)
    z = macro_zscore(v, 1260)
    tail = v[-1260:]
    assert z == pytest.approx(np.clip((tail[-1] - tail.mean()) / tail.std(ddof=1), -3, 3))
    assert macro_zscore(v[:1000], 1260) is None
    w = v.copy()
    w[-1260:-1100] = np.nan  # 160 / 1260 missing > 5%
    assert macro_zscore(w, 1260) is None
    assert macro_zscore(np.ones(1260), 1260) is None


def test_vw6_signal_magnitude_and_clip() -> None:
    spec = SignalViewSpec(name="credit_carry", signal="credit_carry", uncertainty=Idzorek(confidence=0.25))
    vals = np.r_[np.random.default_rng(0).normal(0, 1, 1259), 100.0]  # z clipped at +3
    c = macro_carry_view(spec, vals)
    assert isinstance(c, ViewCandidate) and c.score == 3.0
    w = np.full(len(A), 1 / len(A))
    ps = build_pick_matrix([c], A, w, S, TAU)
    p = ps.p[0]
    expected = VIEW_SIGNAL_IC * math.sqrt(TRADING_DAYS * float(p @ S @ p)) * 3.0
    assert ps.records[0].q_ann == pytest.approx(expected, rel=1e-14)
    assert p[A.index("IEF")] == -1.0 and p[A.index("LQD")] == pytest.approx(0.5)
    assert ps.omega[0] == pytest.approx(3.0 * TAU * float(p @ S @ p), rel=1e-14)


def test_default_signal_views() -> None:
    vs = default_signal_views()
    assert [v.signal for v in vs] == ["momentum_xs", "credit_carry", "term_carry"]
    assert all(v.uncertainty == Idzorek(confidence=0.25) for v in vs)
