"""The FFT shuffle null equals rolling A by each offset and searching lags."""
import numpy as np
import pytest

from calliope.core import crosscorrelation as xc


@pytest.mark.parametrize("T, lag_s, n_shuffles", [
    (400, 1.0, 60), (401, 0.0, 60), (120, 1.0, 10_000)])
def test_matches_brute_force(T, lag_s, n_shuffles):
    rng = np.random.default_rng(0)
    A = np.cumsum(rng.standard_normal((T, 3)), axis=0).astype("f4")
    B = np.cumsum(rng.standard_normal((T, 4)), axis=0).astype("f4")
    fps = 10.0
    L = int(lag_s * fps)
    obs = xc.batch_xcorr_clusters(A, B, fps, lag_s, use_gpu=False)[1]
    p, _ = xc.circular_shift_null_pvalues(
        A, B, obs, fps, lag_s, use_gpu=False, n_shuffles=n_shuffles, seed=0)
    off = np.random.default_rng(0).permutation(
        np.arange(2 * L + 1, T - 2 * L))[:n_shuffles]
    ZA, ZB = ((X - X.mean(0)) / X.std(0) for X in (A, B))
    null = np.array([np.max([np.roll(ZA, s + j, axis=0).T @ ZB / T
                             for j in range(-L, L + 1)], axis=0) for s in off])
    want = ((null >= obs).sum(0) + 1) / (len(off) + 1)
    np.testing.assert_allclose(p, want, atol=1.01 / (len(off) + 1))


def test_coupled_pair_is_significant_and_short_trace_is_not():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((2000, 1)).astype("f4")
    # The true lag (3) must be out of reach of every shuffle.
    B = np.hstack([np.roll(A, 3, axis=0), rng.standard_normal((2000, 1))])
    obs = xc.batch_xcorr_clusters(A, B, 10.0, 1.0, use_gpu=False)[1]
    p, _ = xc.circular_shift_null_pvalues(
        A, B, obs, 10.0, 1.0, use_gpu=False, n_shuffles=5000)
    assert p[0, 0] == 1 / (2000 - 4 * 10) and p[0, 1] > 0.01
    p, _ = xc.circular_shift_null_pvalues(
        A[:5], B[:5], obs, 10.0, 1.0, use_gpu=False)
    assert (p == 1).all()
