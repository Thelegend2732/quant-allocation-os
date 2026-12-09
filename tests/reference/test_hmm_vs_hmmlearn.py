"""Spec 08 §13.6: cross-check of the scan filter / smoother against hmmlearn (dev-only)."""

from __future__ import annotations

import numpy as np
import pytest

from quant_os.regimes.hmm import log_emissions, smooth

hmm = pytest.importorskip("hmmlearn.hmm")


def _theta(cov: str):
    rng = np.random.default_rng(3)
    k, d = 3, 4
    a = rng.dirichlet(np.ones(k), size=k) + 3 * np.eye(k)
    a /= a.sum(1, keepdims=True)
    m = rng.normal(scale=2.0, size=(k, d))
    if cov == "diag":
        v = rng.uniform(0.3, 2.0, size=(k, d))
    else:
        b = rng.normal(size=(k, d, d))
        v = b @ b.transpose(0, 2, 1) / d + 0.5 * np.eye(d)
    return a, m, v, np.array([0.5, 0.3, 0.2])


@pytest.mark.parametrize("cov", ["diag", "full"])
def test_loglik_and_smoothed_match_hmmlearn(cov: str) -> None:
    a, m, v, pi = _theta(cov)
    ref = hmm.GaussianHMM(n_components=3, covariance_type=cov, init_params="", params="")
    ref.startprob_, ref.transmat_, ref.means_, ref.covars_ = pi, a, m, v
    x, _ = ref.sample(500, random_state=1)
    gam, fr = smooth(log_emissions(x, m, v, cov), a, pi)
    assert fr.loglik[-1] == pytest.approx(ref.score(x), rel=1e-8)
    np.testing.assert_allclose(gam, ref.predict_proba(x), atol=1e-8)
