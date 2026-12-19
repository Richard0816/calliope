"""Circular-shift null of the cross-correlation (one FFT per pair)."""
import numpy as np
import pytest

from calliope.core import crosscorrelation as xc

GPU = [False] + ([True] if xc.cp is not None else [])


@pytest.mark.parametrize("use_gpu", GPU)
@pytest.mark.parametrize("T, lag_s, n_shuffles", [
    (400, 1.0, 60), (401, 0.0, 60), (120, 1.0, 10_000)])
def test_matches_brute_force(T, lag_s, n_shuffles, use_gpu):
    rng = np.random.default_rng(0)
    A = np.cumsum(rng.standard_normal((T, 3)), axis=0).astype("f4")
    B = np.cumsum(rng.standard_normal((T, 4)), axis=0).astype("f4")
    L = int(lag_s * 10)
    obs = xc.batch_xcorr_clusters(A, B, 10.0, lag_s, use_gpu=use_gpu)[1]
    p, _ = xc.circular_shift_null_pvalues(
        A, B, obs, 10.0, lag_s, use_gpu=use_gpu, n_shuffles=n_shuffles, seed=0)
    ZA, ZB = ((X - X.mean(0)) / X.std(0) for X in (A, B))
    c = np.array([np.roll(ZA, s, axis=0).T @ ZB / T for s in range(T)])
    best = np.max([np.roll(c, j, axis=0) for j in range(-L, L + 1)], axis=0)
    off = np.random.default_rng(0).permutation(T)[:n_shuffles]
    # + 1e-6: offsets seeing the observed peak tie with it, up to rounding.
    want = ((best[off] >= np.minimum(best[0], obs) - 1e-6).sum(0) + 1) / (len(off) + 1)
    np.testing.assert_allclose(p, want, atol=1e-12)


@pytest.mark.parametrize("use_gpu", GPU)
def test_coupled_constant_and_short_traces(use_gpu):
    rng = np.random.default_rng(1)
    T, L = 2000, 10
    A = rng.standard_normal((T, 1)).astype("f4")
    B = np.hstack([np.roll(A, 3, axis=0), np.ones_like(A)])
    obs = xc.batch_xcorr_clusters(A, B, 10.0, 1.0, use_gpu=use_gpu)[1]
    p, _ = xc.circular_shift_null_pvalues(
        A, B, obs, 10.0, 1.0, use_gpu=use_gpu)
    assert p[0, 0] == pytest.approx((2 * L + 2) / (T + 1))  # its floor
    assert p[0, 1] == 1                                     # constant trace
    p, _ = xc.circular_shift_null_pvalues(
        A[:5], B[:5], obs, 10.0, 1.0, use_gpu=use_gpu)
    assert (p == 1).all()


def test_unrelated_traces_are_not_called_too_often():
    rng = np.random.default_rng(2)
    A, B = rng.standard_normal((2, 1000, 60)).astype("f4")
    obs = xc.batch_xcorr_clusters(A, B, 10.0, 0.5, use_gpu=False)[1]
    p, _ = xc.circular_shift_null_pvalues(A, B, obs, 10.0, 0.5, use_gpu=False)
    for a in (0.05, 0.02):
        assert np.mean(p <= a) < 1.3 * a


def test_peak_that_only_exists_by_wrapping_is_not_significant():
    A, B = np.random.default_rng(3).standard_normal((2, 1000, 1)).astype("f4")
    A[-2], B[2] = 40, 40        # 4 frames apart only around the ends
    obs = xc.batch_xcorr_clusters(A, B, 10.0, 1.0, use_gpu=False)[1]
    p, _ = xc.circular_shift_null_pvalues(A, B, obs, 10.0, 1.0, use_gpu=False)
    assert obs[0, 0] < 0.2 and p[0, 0] > 0.1
