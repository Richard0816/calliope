"""Cluster x cluster cross-correlation (Tab 7 backend + headless
batch entry point).

What "cross-correlation" means here
-----------------------------------
Given two cell traces A(t) and B(t), the cross-correlation at lag k
measures how strongly A leads / trails B by k samples. Conceptually,
shift A by k frames, compute Pearson r against B, repeat for every
``k`` in [-L, +L]. The result is a 1-D function of lag whose:

* peak height = max correlation (how synchronous A and B are);
* peak position = best lag in seconds (positive => A leads B);
* value at lag 0 = "instantaneous" co-firing.

For *cluster x cluster* analysis we compute that for every cell in
cluster A vs every cell in cluster B. A naive implementation is
``nA x nB`` cross-correlation calls -- too slow for hundreds of cells
per cluster. This module's ``batch_xcorr_clusters`` does it all in
**one matmul per lag**: shifting A by k frames simply means slicing
the (T+2L, nA) zero-padded matrix, and one ``shifted_A.T @ B`` covers
every (i, j) pair simultaneously. The whole thing runs on GPU when
CuPy is installed, NumPy otherwise.

Public surface
--------------
``batch_xcorr_clusters(X_A, X_B, fps, max_lag_seconds, ...)``
    The matmul-per-lag routine. Returns three (nA, nB) matrices:
    ``best_lag_sec``, ``max_corr``, ``zero_lag_corr``.
``circular_shift_null_pvalues(X_A, X_B, observed_max_corr, ...)``
    Per-pair p-values from a circular-shift null distribution plus
    Benjamini-Hochberg FDR-corrected p-values. Use to flag which
    pair-correlations from ``batch_xcorr_clusters`` are significantly
    above the autocorrelation-preserving null.
``run_cluster_xcorr_full_fast(plane0, prefix, fps, cluster_folder, ...)``
    Walk every cluster pair on disk and write one summary CSV per pair,
    one row per cell pair. ``n_shuffles`` (default 10,000) enables the
    shuffle null (seeded by ``shuffle_seed``); ``compute_partial`` adds a
    population-wide partial-correlation column.
``run_cluster_xcorr_per_event_fast(plane0, ..., event_windows, ...)``
    Same but cropped to each detected event window from Tab 5 (no
    shuffle null, no partial correlation).
``compute_partial_correlation(Z)``
    Partial-correlation matrix from a z-scored ``(T, N)`` matrix.
``single_pair_xcorr_curve(...)``
    Full r-vs-lag curve for one ROI pair (Tab 7's single-pair preview).
``run_cluster_xcorr_offload(mode, plane0_str, ...)``
    Picklable child-process target Tab 7 runs through
    ``core.offload.run_offloaded``; abort is cooperative via an Event
    that makes the progress callback raise ``XcorrAborted``.
``run_crosscorrelation(plane0, params, ...)``
    Headless entry point for the Tab 0 batch runner (full + optional
    per-event run, plus violin figures).

What you'll see if you've never read CuPy code
----------------------------------------------
The pattern ``xp = cp if use_gpu else np`` lets the same algorithm
run on either GPU or CPU: ``xp`` is "whichever array module we
chose", and methods like ``xp.zeros(...)`` / ``xp.where(...)`` /
``xp.asarray(...)`` exist on both libraries with the same signatures.
Roughly the equivalent of swapping out ``base`` for ``data.table`` in
R but keeping the same call shapes.
"""

# Type-hint helper. ``Optional[X]`` == ``X or None``.
from typing import Optional

import numpy as np
from pathlib import Path

# CuPy is the GPU-accelerated drop-in for NumPy. We import it
# defensively via _cuda_import (the single place the optional dependency
# is handled): not every machine has CUDA, and we'd rather warn and fall
# back to CPU than crash on import.
try:
    from ._cuda_import import import_cupy
    cp = import_cupy()
except ImportError:
    cp = None
    print("[warn] CuPy not available; GPU cross-correlation will fall back to CPU.")


def _release_gpu_pools() -> None:
    """Return CuPy's device + pinned-host memory pools to the driver.

    CuPy holds onto freed allocations in its pool by default, which
    means dedicated VRAM stays high even after the run finishes and
    its locals go out of scope. Returning the pool blocks to the
    driver is what makes Task Manager / nvidia-smi reflect the drop.

    Order matters: GC first (drops any Python refs the caller hasn't
    explicitly cleared), then full device sync (catches all streams,
    not just the null one), then pool free, then a final sync so the
    diagnostic print sees the post-release state. ``free_all_blocks``
    is run twice because CuPy occasionally needs a second pass to
    release segments that were "in use" at the moment of the first
    call but became free during the sync between calls.

    Logs ``used_bytes`` and ``total_bytes`` from the default pool so
    the operator can verify the release actually happened. If
    ``used_bytes`` stays high after this returns, something is
    still holding a CuPy reference -- look upstream for an
    unreleased ``cluster_*``, dict entry, or cached scratch tensor.

    No-op if CuPy isn't installed; never raises.
    """
    if cp is None:
        return
    import gc
    try:
        gc.collect()
    except Exception:
        pass
    try:
        # Sync the WHOLE device (every stream), not just the null
        # stream. CuPy kernels can live on non-default streams in
        # newer versions and these would otherwise leave allocations
        # in flight when free_all_blocks runs.
        cp.cuda.Device().synchronize()
    except Exception:
        pass
    mempool = None
    pinned = None
    try:
        mempool = cp.get_default_memory_pool()
    except Exception:
        pass
    try:
        pinned = cp.get_default_pinned_memory_pool()
    except Exception:
        pass
    used_before = total_before = -1
    if mempool is not None:
        try:
            used_before = int(mempool.used_bytes())
            total_before = int(mempool.total_bytes())
        except Exception:
            pass
    if mempool is not None:
        for _ in range(2):
            try:
                mempool.free_all_blocks()
            except Exception:
                pass
            try:
                cp.cuda.Device().synchronize()
            except Exception:
                pass
    if pinned is not None:
        try:
            pinned.free_all_blocks()
        except Exception:
            pass
    used_after = total_after = -1
    if mempool is not None:
        try:
            used_after = int(mempool.used_bytes())
            total_after = int(mempool.total_bytes())
        except Exception:
            pass
    if used_before >= 0 and used_after >= 0:
        print(
            f"[xcorr-cleanup] CuPy pool: "
            f"used {used_before / 1e6:.1f}->{used_after / 1e6:.1f} MB, "
            f"total {total_before / 1e6:.1f}->{total_after / 1e6:.1f} MB"
        )


def _zscore_cols_xp(X, xp, eps=1e-12):
    """Z-score each column independently using either NumPy or CuPy.

    Z-scoring (subtract mean, divide by std) is the standard
    preprocessing step before computing Pearson correlations -- once
    you've z-scored both columns, the correlation reduces to a
    simple inner product / T.

    The ``xp`` argument is either ``numpy`` or ``cupy``; both
    libraries support the same calls (``mean``, ``std``, ``where``).
    Letting the caller pass it in lets the same code run on either
    backend without an ``if use_gpu:`` ladder.

    A column with std=0 (constant trace) would normally produce NaN
    on division -- we guard against that with ``sd_safe`` and then
    zero out the offending columns explicitly.
    """
    # ``axis=0`` -> reduce along rows -> one value per column.
    # ``keepdims=True`` keeps the result shape ``(1, N)`` instead of
    # ``(N,)`` so it broadcasts cleanly against ``X`` of shape
    # ``(T, N)``.
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    # ``xp.where(condition, a, b)`` is a vectorised if/else: pick a
    # where condition is True, b otherwise. Replace zero stds with
    # 1.0 to dodge the division-by-zero; we'll then explicitly zero
    # the bad columns below.
    sd_safe = xp.where(sd == 0, xp.asarray(1.0, dtype=X.dtype), sd)
    Z = (X - mu) / sd_safe
    # Mask zero-std columns to zero so they don't produce spurious
    # correlations.
    bad = (sd == 0).reshape(-1)
    if bool(bad.any()):
        Z[:, bad] = 0
    return Z


def batch_xcorr_clusters(X_A, X_B, fps, max_lag_seconds, *,
                         use_gpu=True, ZA_pre=None, ZB_pre=None,
                         dtype=np.float32):
    """Best-lag + zero-lag cross-correlation for ALL pairs (i, j) in
    ``X_A[:, i]`` x ``X_B[:, j]``.

    Inputs
    ------
    X_A : (T, nA) ndarray  -- ROI traces in cluster A, columns are cells
    X_B : (T, nB) ndarray  -- same for cluster B
    fps : float            -- so we can convert lags to seconds at the end
    max_lag_seconds : float -- search window radius in seconds

    Returns
    -------
    best_lag_sec : (nA, nB) ndarray
        Lag in seconds at which each pair's Pearson r peaks.
        Positive => A leads B.
    max_corr     : (nA, nB) ndarray  -- (biased) Pearson r at best lag
    zero_lag_corr: (nA, nB) ndarray  -- Pearson r at lag 0

    Algorithm: one matmul per lag, all pairs at once
    ------------------------------------------------
    The naive approach -- a separate cross-correlation call per
    (i, j) pair -- is too slow for hundreds of cells per cluster.
    Instead we exploit the fact that at lag k, the Pearson r between
    z-scored ``A_i`` and ``B_j`` equals ``(1/T) * sum(Z_A_i_shifted
    * Z_B_j)``. Stacking all of A as columns of a matrix turns the
    per-pair sum into one big ``shifted_A.T @ Z_B`` matmul that
    yields the entire (nA, nB) correlation matrix at lag k in one
    shot. We do that for every lag in ``[-L, +L]`` and track the
    running per-pair argmax.

    Cost is dominated by ``(2L+1)`` GEMMs (matrix multiplies). Modern
    BLAS implementations -- especially CuPy on a GPU -- chew through
    these very fast, so a 100-lag search over 200 x 300 cells in a
    cluster pair takes a couple of seconds.

    ``ZA_pre`` / ``ZB_pre`` let the caller pre-compute the z-scored
    matrices and reuse them across many cluster pairs (the full-
    recording runner does this).
    """
    # Decide whether to actually use the GPU. We need both the user's
    # opt-in AND a working CuPy install. ``cp is None`` after the
    # try-import at the top of the file marks an unavailable GPU.
    use_gpu = bool(use_gpu and cp is not None)
    # ``xp`` is the array library we'll use throughout. NumPy/CuPy
    # share their public API so the same code runs on either.
    xp = cp if use_gpu else np

    # Read shapes from the host arrays so we never ship X_A/X_B to the
    # device just to learn their dimensions. When the caller supplies
    # ZA_pre/ZB_pre (the full-recording and per-event runners always do),
    # X_A/X_B are never touched on the GPU -- avoiding a wasted full
    # (T, n) VRAM copy that would otherwise sit alongside ZA/ZB.
    T, nA = int(np.shape(X_A)[0]), int(np.shape(X_A)[1])
    nB = int(np.shape(X_B)[1])

    # Z-score each cluster's traces unless the caller already did.
    # ``xp.asarray(..., dtype=...)`` is a no-op if the input is already on
    # the right device + dtype, otherwise copies.
    if ZA_pre is None:
        ZA = _zscore_cols_xp(xp.asarray(X_A, dtype=dtype), xp)
    else:
        ZA = xp.asarray(ZA_pre, dtype=dtype)
    if ZB_pre is None:
        ZB = _zscore_cols_xp(xp.asarray(X_B, dtype=dtype), xp)
    else:
        ZB = xp.asarray(ZB_pre, dtype=dtype)

    # Convert max-lag from seconds to integer frames. ``np.floor``
    # rounds toward zero. Clamp to [0, T-1] so we don't request
    # negative or out-of-array lags.
    L = int(np.floor(max_lag_seconds * float(fps)))
    L = max(0, min(L, T - 1))
    # Precompute 1/T as a same-dtype scalar; multiplying is faster
    # than dividing on every iteration.
    inv_T = dtype(1.0 / float(T))

    # Pad ZA along time with L zeros on each side. ``xp.concatenate``
    # joins arrays along ``axis=0`` (rows); the result has shape
    # ``(T + 2L, nA)``. We then take T-row slices of this padded
    # matrix to "shift" ZA without copying any data.
    pad = xp.zeros((L, nA), dtype=ZA.dtype)
    ZA_pad = xp.concatenate([pad, ZA, pad], axis=0)  # (T+2L, nA)

    # Running per-pair best so far. ``-inf`` means "anything is
    # better than this" so the first iteration always wins.
    best_corr = xp.full((nA, nB), -np.inf, dtype=ZA.dtype)
    best_lag_idx = xp.zeros((nA, nB), dtype=xp.int32)
    zero_lag_corr = None

    # Sweep every lag j in [0, 2L]. j corresponds to lag (j - L) in
    # frames, so j = L is lag 0.
    for j in range(2 * L + 1):
        # ``ZA_pad[j:j+T]`` is a view (no copy) of T rows starting
        # at offset j -- effectively ZA shifted left by (j - L)
        # frames.
        Zs = ZA_pad[j:j + T]                  # (T, nA)
        # ``Zs.T @ ZB`` is matrix multiplication ``(nA, T) @ (T,
        # nB) = (nA, nB)``. Each entry is the inner product of a
        # column of Zs against a column of ZB -- the unscaled
        # Pearson r contribution.
        C = (Zs.T @ ZB) * inv_T               # (nA, nB)
        # Stash the lag-0 matrix the moment we hit it.
        if (j - L) == 0:
            zero_lag_corr = C.copy() if hasattr(C, "copy") else xp.array(C)
        # Where this lag improved on the running best, update the
        # running best and the recorded lag index. Vectorised --
        # touches every (i, j) pair at once.
        mask = C > best_corr
        best_corr = xp.where(mask, C, best_corr)
        best_lag_idx = xp.where(mask, xp.int32(j), best_lag_idx)

    # Defensive: if L was clamped to 0 we never iterated, so compute
    # zero_lag_corr explicitly.
    if zero_lag_corr is None:
        Zs = ZA_pad[L:L + T]
        zero_lag_corr = (Zs.T @ ZB) * inv_T

    # Convert the integer lag indices back to seconds. Index j pairs
    # A(t + j - L) with B(t), so A leading B by d frames peaks at
    # j - L = -d; negate so positive => A leads B (the documented sign).
    best_lag_sec = ((dtype(L) - best_lag_idx.astype(ZA.dtype))
                    / dtype(float(fps)))

    # If we ran on GPU, copy the result matrices back to host RAM
    # (NumPy) before returning -- the caller doesn't want to deal
    # with CuPy arrays.
    if use_gpu:
        return (cp.asnumpy(best_lag_sec), cp.asnumpy(best_corr),
                cp.asnumpy(zero_lag_corr))
    return (np.asarray(best_lag_sec), np.asarray(best_corr),
            np.asarray(zero_lag_corr))


def _bh_fdr(pvals):
    """Benjamini-Hochberg FDR-corrected p-values (a.k.a. q-values).

    Pure-NumPy reimplementation of
    ``statsmodels.stats.multitest.multipletests(..., method='fdr_bh')``
    so we don't add statsmodels as a dependency for one function.

    Algorithm:
    1. Sort p-values ascending. Let m = number of tests.
    2. Provisional adjusted p_k = sorted_p_k * m / (k + 1).
    3. Walk from largest to smallest enforcing monotone non-decreasing
       order so the adjusted curve never dips below a later value:
       p_adj_k = min(p_adj_k, p_adj_{k+1}).
    4. Clip to 1.0 and unsort back to the original positions.

    Returns an array shaped like ``pvals`` (small values => significant
    after multiple-comparison correction).
    """
    p = np.asarray(pvals, dtype=np.float64)
    shape = p.shape
    flat = p.ravel()
    m = flat.size
    if m == 0:
        return flat.reshape(shape).copy()
    order = np.argsort(flat, kind="stable")
    sorted_p = flat[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj_sorted = sorted_p * m / ranks
    # Enforce monotone non-decreasing from the top down: a later
    # p-value should not undercut an earlier one. ``minimum.accumulate``
    # on the reversed array gives a running min from the right.
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    np.clip(adj_sorted, 0.0, 1.0, out=adj_sorted)
    out = np.empty_like(flat)
    out[order] = adj_sorted
    return out.reshape(shape)


def circular_shift_null_pvalues(X_A, X_B, observed_max_corr, fps,
                                 max_lag_seconds, *,
                                 use_gpu=True, ZA_pre=None, ZB_pre=None,
                                 dtype=np.float32, n_shuffles=10000, seed=0):
    """Per-pair p-values from a circular-shift null + BH-FDR correction.

    Why circular shifts instead of a parametric test
    ------------------------------------------------
    Calcium traces have heavy temporal autocorrelation (a few hundred
    ms of indicator decay glued to slow brain-state drift), which makes
    a Marcenko-Pastur / white-noise null wrong. Circular shifts preserve
    each ROI's autocorrelation exactly while breaking inter-cluster
    synchrony, so the null distribution captures "what max-corr would
    you expect if cluster A and cluster B were temporally unrelated but
    each kept its own autocorrelation structure". See Cheng et al.
    eLife 2023 (doi:10.7554/eLife.81279) for the convention.

    Null draw
    ---------
    Each shuffle picks ONE random offset in ``[2L+1, T-2L-1]`` (so the
    shifted window never overlaps the unshifted band that the original
    search already covered) and rolls EVERY column of ``X_A`` by that
    shared offset. Within-A correlations are preserved; the A-vs-B
    alignment is jittered. The (nA, nB) shuffled max-correlation is
    compared element-wise against ``observed_max_corr``. It comes from one
    FFT per pair, which covers every offset, so the run time barely depends
    on ``n_shuffles``. The lag search wraps around the ends of the trace
    here, while the observed one pads them with zeros; that affects at most
    ``L`` of ``T`` samples. Offsets are drawn without repeats, so
    ``n_shuffles`` is capped at the number available.

    P-value convention
    ------------------
    ``p_value = (1 + #{k : shuffled_max_corr_k >= observed}) /
                (n_shuffles + 1)``

    The ``+1`` numerator follows Phipson & Smyth 2010 ("Permutation
    P-values should never be zero") so a pair that beats every
    shuffle still gets a non-zero p, capped at ``1/(n_shuffles+1)``.

    Returns
    -------
    p_value : (nA, nB) float64 ndarray in (0, 1]
    p_value_fdr : (nA, nB) float64 ndarray in [0, 1]
        Benjamini-Hochberg FDR-corrected version. Compare against your
        target FDR (typically 0.05) to flag significant pairs.

    Edge case: when the trace is too short for the offset band to be
    non-empty, both matrices are filled with 1.0 (no significance).
    """
    use_gpu = bool(use_gpu and cp is not None)
    xp = cp if use_gpu else np

    # Shapes come from the host arrays; X_A/X_B are only materialised on
    # the device when we actually have to z-score them here. The callers
    # always pass ZA_pre/ZB_pre, so this avoids a wasted full (T, n) VRAM
    # copy in the dominant (per-cluster-pair) null path.
    T, nA = int(np.shape(X_A)[0]), int(np.shape(X_A)[1])
    nB = int(np.shape(X_B)[1])

    if ZA_pre is None:
        ZA = _zscore_cols_xp(xp.asarray(X_A, dtype=dtype), xp)
    else:
        ZA = xp.asarray(ZA_pre, dtype=dtype)
    if ZB_pre is None:
        ZB = _zscore_cols_xp(xp.asarray(X_B, dtype=dtype), xp)
    else:
        ZB = xp.asarray(ZB_pre, dtype=dtype)

    L = int(np.floor(max_lag_seconds * float(fps)))
    L = max(0, min(L, T - 1))
    inv_T = dtype(1.0 / float(T))

    obs = xp.asarray(observed_max_corr, dtype=ZA.dtype)

    # A shuffle searches shifts offset-L..offset+L, so it stays clear of the
    # observed window (-L..L) only from 2L+1 to T-2L-1.
    lo, hi = 2 * L + 1, T - 2 * L
    if hi <= lo or n_shuffles <= 0:
        ones = np.ones((int(nA), int(nB)), dtype=np.float64)
        return ones, ones.copy()

    # Distinct offsets; a short trace has fewer than ``n_shuffles`` of them.
    offsets = np.random.default_rng(seed).permutation(
        np.arange(lo, hi))[:int(n_shuffles)]
    off = xp.asarray(offsets)
    n_hits = xp.zeros((nA, nB), dtype=xp.int32)

    # Rolling A by s and searching lags -L..L reads the circular
    # cross-correlation at s-L..s+L. One FFT per pair gives it at every s,
    # so a shuffle is a lookup instead of 2L+1 matmuls.
    FB = xp.fft.rfft(ZB, axis=0)
    for i in range(nA):
        FA = xp.fft.rfft(ZA[:, i:i + 1], axis=0)
        best = xp.fft.irfft(xp.conj(FA) * FB, n=T, axis=0) * inv_T
        # Sliding max over 2L+1 shifts, growing the window by doubling.
        best, span, width = xp.roll(best, L, axis=0), 1, 2 * L + 1
        while span < width:
            step = min(span, width - span)
            best = xp.maximum(best, xp.roll(best, -step, axis=0))
            span += step
        n_hits[i] = (best[off] >= obs[i]).sum(axis=0)

    if use_gpu:
        n_hits_np = cp.asnumpy(n_hits)
    else:
        n_hits_np = np.asarray(n_hits)
    p_value = (n_hits_np.astype(np.float64) + 1.0) / (offsets.size + 1.0)
    p_value_fdr = _bh_fdr(p_value)
    return p_value, p_value_fdr


def single_pair_xcorr_curve(sigA, sigB, fps, max_lag_seconds):
    """Full cross-correlation curve (Pearson r at every lag) for ONE pair.

    Used by Tab 7's "single-pair preview" so the user can sanity-
    check what the cross-correlation looks like for a particular
    cell pair before committing to a full cluster x cluster sweep.

    Returns
    -------
    lags_sec : (2L+1,) ndarray
    r        : (2L+1,) ndarray  -- biased Pearson r at each lag

    Algorithm note
    --------------
    Same convention as ``batch_xcorr_clusters``: z-score each signal,
    then ``r[k] = sum(Z_A_shifted_by_k * Z_B) / T`` with ``Z_A``
    zero-padded by ``L`` samples on each side. The implementation
    uses ``numpy.lib.stride_tricks.sliding_window_view`` -- a zero-
    copy way to materialise every length-T shift of ``Za_pad`` as
    rows of a ``(2L+1, T)`` matrix -- so the whole curve falls out
    of one matmul.
    """
    a = np.asarray(sigA, dtype=np.float32).reshape(-1)
    b = np.asarray(sigB, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"sigA ({a.shape}) and sigB ({b.shape}) must match.")
    T = a.shape[0]

    mu_a = a.mean(); sd_a = a.std()
    mu_b = b.mean(); sd_b = b.std()
    Za = (a - mu_a) / (sd_a if sd_a > 0 else 1.0)
    Zb = (b - mu_b) / (sd_b if sd_b > 0 else 1.0)
    if sd_a == 0:
        Za[:] = 0
    if sd_b == 0:
        Zb[:] = 0

    L = int(np.floor(max_lag_seconds * float(fps)))
    L = max(1, min(L, T - 1))

    pad = np.zeros(L, dtype=Za.dtype)
    Za_pad = np.concatenate([pad, Za, pad])
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(Za_pad, T)  # (2L+1, T)
    # Row j pairs A(t + j - L) with B(t); reverse so r[i] sits at lag
    # i - L with positive => A leads B (same sign as batch_xcorr_clusters).
    r = ((windows @ Zb) / float(T))[::-1]

    lags = np.arange(-L, L + 1, dtype=np.int64)
    lags_sec = lags.astype(np.float32) / float(fps)
    return lags_sec, np.asarray(r, dtype=np.float32)


def _open_dff_memmap(plane0: Path, prefix: str):
    """Open the {prefix}dff memmap. Honours the cell-filter mask when the
    prefix contains ``filtered``, sized via ``utils.resolve_filtered_mask``
    like every other filtered-memmap reader.

    Returns (dff_memmap, T, N).
    """
    from . import utils as _cutils

    plane0 = Path(plane0)
    F = np.load(plane0 / "F.npy", mmap_mode="r")
    N_total, T = F.shape

    dff_path = plane0 / f"{prefix}dff.memmap.float32"
    if not dff_path.exists():
        raise FileNotFoundError(f"Missing dF/F memmap: {dff_path}")

    if _cutils.is_filtered_prefix(prefix):
        # Size against the mask the memmap was written with (persisted as
        # r0p7_cell_mask_bool.npy), cross-checked against the file size, so
        # a drifted predicted_cell_mask/iscell can't request a wrong-shaped
        # mapping -> [WinError 8] on Windows. See utils.resolve_filtered_mask.
        _mask, N_kept = _cutils.resolve_filtered_mask(
            plane0, N_total, memmap_path=dff_path, T=T)
    else:
        N_kept = N_total

    dff = np.memmap(dff_path, dtype="float32", mode="r", shape=(T, N_kept))
    return dff, T, N_kept


def _load_clusters_from_dir(cluster_dir: Path,
                            keep_mask: Optional[np.ndarray] = None):
    """Load all C*_rois.npy from a cluster dir, excluding manual_combined.

    The returned indices are always Suite2p ROI indices (positions in
    ``stat.npy`` / ``F.npy``).

    - New layout (presence of ``_indices_are_suite2p`` marker): the .npy
      files already contain Suite2p indices, returned as-is.
    - Legacy layout (no marker): the files contain filtered-list positions
      that need translating via ``keep_mask`` (the boolean mask used when
      the dF/F was built). If ``keep_mask`` is ``None`` and there's no
      marker, indices are returned unchanged (assumed Suite2p; matches
      the unfiltered-prefix case where the two are identical).

    No current writer produces the legacy layout (both Tab 6 writers drop
    the marker), but it is kept so cluster folders already on disk still
    load. ``keep_mask`` comes from ``_load_keep_mask`` (the frozen mask the
    memmap was written with); the translation is only correct if that is
    also the mask the legacy files were clustered against.
    ``manual_combined*_rois.npy`` is excluded so a hand-merged selection
    from older versions is not treated as an extra, overlapping cluster.
    """
    is_suite2p_layout = (cluster_dir / "_indices_are_suite2p").exists()
    roi_files = [
        f for f in sorted(cluster_dir.glob("*_rois.npy"))
        if "manual_combined" not in f.stem.lower()
    ]
    out = {}
    if (not is_suite2p_layout) and keep_mask is not None:
        mask_pos = np.where(np.asarray(keep_mask, dtype=bool))[0].astype(
            np.int64)
    else:
        mask_pos = None
    for f in roi_files:
        idx = np.load(f).astype(np.int64)
        name = f.stem.replace("_rois", "")
        if mask_pos is not None and idx.size:
            # Legacy filtered-position layout; translate to Suite2p indices.
            if int(idx.max()) >= mask_pos.size:
                # Defensive: out-of-range for a filtered-position layout.
                # Treat as already-Suite2p to avoid an index error.
                out[name] = idx
            else:
                out[name] = mask_pos[idx]
        else:
            out[name] = idx
    return out


def _load_keep_mask(plane0: Path, prefix: str) -> Optional[np.ndarray]:
    """Boolean mask of which Suite2p ROIs own a column in the filtered memmap.

    Returns ``None`` when the prefix is not filtered (in which case the
    'kept' set is every Suite2p ROI and column == Suite2p index).

    The mask is resolved through ``utils.resolve_filtered_mask`` against the
    ``{prefix}dff`` memmap's on-disk column count -- the same resolution
    ``_open_dff_memmap`` uses to size the mapping -- so it prefers the
    frozen ``r0p7_cell_mask_bool.npy`` written alongside the memmap. Reading
    the live ``predicted_cell_mask.npy`` / ``iscell.npy`` here instead would
    rank ROIs against a mask that curation may have changed since the
    memmap was written, silently mapping Suite2p ROIs onto the wrong dF/F
    columns. Same anchoring as ``tabs.clustering.logic.filtered_to_suite2p_indices``.
    """
    from . import utils as _cutils
    if not _cutils.is_filtered_prefix(prefix):
        return None
    plane0 = Path(plane0)
    F = np.load(plane0 / "F.npy", mmap_mode="r")
    N_total, T = F.shape
    mask, _n_kept = _cutils.resolve_filtered_mask(
        plane0, N_total,
        memmap_path=plane0 / f"{prefix}dff.memmap.float32", T=T)
    return np.asarray(mask, dtype=bool)


def _cluster_columns(clusters: dict, keep_mask: Optional[np.ndarray],
                     n_cols: int):
    """Map each cluster's Suite2p ROI ids to dF/F memmap column positions.

    Returns ``(rois_s2p, cols)``: two dicts keyed by cluster name holding
    the Suite2p ids kept (for the CSVs) and their matching memmap columns
    (for slicing). ROIs absent from ``keep_mask`` are dropped with a log
    line. Raises ``ValueError`` (instead of slicing the wrong columns or an
    opaque ``IndexError``) when an id or column falls outside the memmap.
    """
    if keep_mask is not None:
        keep_mask = np.asarray(keep_mask, dtype=bool)
        s2p_to_col = -np.ones(int(keep_mask.size), dtype=np.int64)
        s2p_to_col[keep_mask] = np.arange(int(keep_mask.sum()),
                                          dtype=np.int64)
    else:
        s2p_to_col = None
    rois_s2p: dict = {}
    cols: dict = {}
    for name in sorted(clusters.keys()):
        s2p = np.asarray(clusters[name], dtype=np.int64)
        if s2p_to_col is not None:
            if s2p.size and (int(s2p.min()) < 0
                             or int(s2p.max()) >= s2p_to_col.size):
                raise ValueError(
                    f"[xcorr] cluster {name}: Suite2p ROI id out of range "
                    f"for the {s2p_to_col.size}-ROI cell mask; re-run "
                    f"clustering (Tab 6) for this recording.")
            pos = s2p_to_col[s2p]
            valid = pos >= 0
            if not valid.all():
                # Some Suite2p ROIs are not in the keep mask the memmap was
                # written with; skip them so the slicing stays in range.
                print(f"[xcorr] {name}: {int((~valid).sum())} ROI(s) not in "
                      f"the filtered dF/F (frozen keep mask), skipped.")
                s2p = s2p[valid]
                pos = pos[valid]
        else:
            pos = s2p
        if pos.size and (int(pos.min()) < 0 or int(pos.max()) >= int(n_cols)):
            raise ValueError(
                f"[xcorr] cluster {name}: dF/F column {int(pos.max())} out "
                f"of range for a memmap with {int(n_cols)} columns; the "
                f"cluster files do not match this dF/F. Re-run clustering "
                f"(Tab 6) or Filtered dF/F (Tab 3).")
        rois_s2p[name] = s2p
        cols[name] = pos
    return rois_s2p, cols


def compute_partial_correlation(Z, ridge: float = 1e-6):
    """Partial-correlation matrix from a z-scored ``(T, N)`` data matrix.

    Partial correlation ``P[i,j]`` is the correlation between variables
    ``i`` and ``j`` *after removing the linear effect of every other
    variable in ``Z``*. Computed via the precision matrix:

    .. math::

        C       &= Z^\\top Z / T \\\\
        C^{-1}  &= \\text{pinv}(C + \\rho I) \\\\
        P[i,j]  &= -C^{-1}[i,j] / \\sqrt{C^{-1}[i,i] \\, C^{-1}[j,j]}

    The ridge term ``ρ`` (default ``1e-6``) keeps the pseudo-inverse
    well-defined when ``C`` is near-singular (which happens whenever
    columns of ``Z`` are nearly linearly dependent). Well-conditioned
    ``C`` is essentially unchanged.

    **Why this matters for calcium imaging.** Pearson correlation cannot
    distinguish "A and B drive each other" from "A and B are both driven
    by some other ROI C in the dataset" — slow drifts and shared
    brain-state inflate pairwise correlations across the entire
    population. Partial correlation conditions on every other ROI,
    isolating the direct pairwise structure. See Sutera et al. arXiv:
    `1406.7865 <https://arxiv.org/abs/1406.7865>`_ for the connectome-
    inference application; Stevenson arXiv:`1708.01888
    <https://arxiv.org/abs/1708.01888>`_ for the broader connectivity-
    inference review.

    **Conditioning requirement.** Partial correlation needs ``N << T``;
    when ``N`` approaches ``T`` (or exceeds it), ``C`` becomes rank-
    deficient and the precision matrix is essentially noise. Callers
    should refuse to compute ``P`` when ``N >= 0.5 * T`` (see the Tab 7
    wiring for the user-facing guard).

    Parameters
    ----------
    Z : array_like, shape (T, N)
        Already z-scored (per column) data matrix. Caller is responsible
        for the z-scoring -- this function does NOT re-standardise.
    ridge : float
        Ridge regularisation added to ``C`` before inversion. Default
        ``1e-6`` works for typical dF/F z-scored traces; increase if
        ``np.linalg.pinv`` warns about ill-conditioning.

    Returns
    -------
    P : ndarray, shape (N, N), float64
        Partial-correlation matrix. Diagonal is exactly 1. Off-diagonal
        entries are in approximately ``[-1, 1]`` (small numerical
        excursion possible with aggressive ridge).
    """
    Z = np.asarray(Z, dtype=np.float64)  # float64 for pinv stability
    T, N = Z.shape
    if T <= 1 or N <= 1:
        return np.eye(N, dtype=np.float64)
    # Biased covariance: matches the biased-Pearson convention the
    # batch_xcorr_clusters routine already uses (factor of T vs T-1 is
    # constant across pairs, so it doesn't affect ranking / argmax).
    C = (Z.T @ Z) / float(T)
    # Ridge-regularised pseudo-inverse: adds a tiny diagonal so even a
    # rank-deficient C has a well-defined inverse.
    Cinv = np.linalg.pinv(C + ridge * np.eye(N, dtype=C.dtype))
    # Off-diagonal partial corr from the precision matrix; standard
    # graphical-model derivation. ``np.maximum`` clamps tiny negative
    # diagonal entries (which would otherwise produce NaN under sqrt).
    d = np.sqrt(np.maximum(np.diag(Cinv), 1e-12))
    P = -Cinv / np.outer(d, d)
    np.fill_diagonal(P, 1.0)
    return P


def _save_corr_heatmaps(pair_dir, cA, cB, roisA, roisB,
                        pearson_block=None, partial_block=None):
    """Render this cluster pair's zero-lag Pearson and partial-correlation
    matrices as a side-by-side heatmap PNG in ``pair_dir``.

    ``pearson_block`` / ``partial_block`` are (nA, nB) matrices over the
    pair's ROIs (rows = cluster A, cols = cluster B). Either may be None;
    a panel with no matrix shows an explanatory placeholder. Uses the Agg
    canvas directly so it is safe to call off the GUI thread and in
    headless/batch runs. Returns the written PNG path.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    nA = len(roisA)
    nB = len(roisB)
    panels = [("Zero-lag Pearson r", pearson_block),
              ("Partial correlation", partial_block)]
    fig = Figure(figsize=(11, 4.8), dpi=130)
    FigureCanvasAgg(fig)
    for col, (title, M) in enumerate(panels):
        ax = fig.add_subplot(1, 2, col + 1)
        if M is None or np.size(M) == 0:
            ax.text(0.5, 0.5, f"{title}\n(not computed)",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=11, color="0.4")
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        im = ax.imshow(np.asarray(M, dtype=float), aspect="auto",
                       cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                       interpolation="nearest")
        ax.set_title(f"{title}  ({cA} x {cB})", fontsize=10)
        ax.set_xlabel(f"{cB} ROIs (n={nB})", fontsize=9)
        ax.set_ylabel(f"{cA} ROIs (n={nA})", fontsize=9)
        # Per-ROI tick labels only when the block is small enough to read.
        if nA <= 20:
            ax.set_yticks(range(nA))
            ax.set_yticklabels([str(int(r)) for r in roisA], fontsize=7)
        if nB <= 20:
            ax.set_xticks(range(nB))
            ax.set_xticklabels([str(int(r)) for r in roisB], fontsize=7,
                               rotation=90)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_png = pair_dir / f"{cA}x{cB}_corr_heatmaps.png"
    fig.savefig(out_png)
    return out_png


# Clusters smaller than this are left out of pair statistics: a 1-ROI
# cluster has no within-cluster pairs, and its cross-cluster "pairs" all
# reuse the same cell (pseudo-replication; UX audit finding 6).
MIN_XCORR_CLUSTER_SIZE = 2


def _xcorr_cluster_names(cluster_rois_s2p: dict) -> list:
    """Sorted cluster names with at least MIN_XCORR_CLUSTER_SIZE ROIs;
    logs the ones skipped."""
    names = sorted(cluster_rois_s2p)
    small = [n for n in names
             if len(cluster_rois_s2p[n]) < MIN_XCORR_CLUSTER_SIZE]
    if small:
        print(f"[xcorr] skipping cluster(s) with < {MIN_XCORR_CLUSTER_SIZE} "
              f"ROIs: " + ", ".join(f"{n} ({len(cluster_rois_s2p[n])})"
                                    for n in small))
    return [n for n in names if n not in small]


def _write_pair_summary_csv(path, roisA, roisB, best_lag, max_corr,
                            zero_lag_corr=None, p_value=None,
                            p_value_fdr=None, partial_corr=None,
                            extra_cols=None, same_cluster=False):
    """Write a CAxCB summary CSV from batched (nA, nB) result matrices.

    same_cluster: the matrices are one cluster against itself, so only
    the i < j pairs are written -- no self-pairs (r = 1, lag 0) and no
    mirrored duplicates (UX audit finding 6).

    p_value / p_value_fdr (optional): per-pair p-values from
    ``circular_shift_null_pvalues`` and the BH-FDR-corrected version.
    Written as ``p_value`` / ``p_value_fdr`` columns when supplied.

    partial_corr (optional): per-pair partial correlation, sliced from
    the population-wide partial-correlation matrix computed by
    ``compute_partial_correlation`` on the full keep-mask dF/F. Written
    as ``partial_corr_zero_lag`` when supplied.

    extra_cols: optional list of (header_name, scalar_or_array) pairs that
    are appended to every row (e.g. event metadata).
    """
    nA, nB = best_lag.shape
    roisA = np.asarray(roisA, dtype=np.int64)
    roisB = np.asarray(roisB, dtype=np.int64)
    roiA_rep = np.repeat(roisA, nB)
    roiB_tile = np.tile(roisB, nA)
    cols = [roiA_rep, roiB_tile,
            best_lag.reshape(-1), max_corr.reshape(-1)]
    header = ["roiA", "roiB", "best_lag_sec", "max_corr"]
    if zero_lag_corr is not None:
        cols.append(zero_lag_corr.reshape(-1))
        header.append("zero_lag_corr")
    if p_value is not None:
        cols.append(np.asarray(p_value).reshape(-1))
        header.append("p_value")
    if p_value_fdr is not None:
        cols.append(np.asarray(p_value_fdr).reshape(-1))
        header.append("p_value_fdr")
    if partial_corr is not None:
        cols.append(np.asarray(partial_corr).reshape(-1))
        header.append("partial_corr_zero_lag")
    if extra_cols is not None:
        for name, val in extra_cols:
            arr = np.broadcast_to(np.asarray(val), (nA * nB,))
            cols.append(np.asarray(arr))
            header.append(name)
    if same_cluster:
        keep = np.triu(np.ones((nA, nB), dtype=bool), k=1).reshape(-1)
        cols = [c[keep] for c in cols]

    fmts = ["%d", "%d", "%.6g", "%.6g"]
    if zero_lag_corr is not None:
        fmts.append("%.6g")
    if p_value is not None:
        fmts.append("%.6g")
    if p_value_fdr is not None:
        fmts.append("%.6g")
    if partial_corr is not None:
        fmts.append("%.6g")
    if extra_cols is not None:
        for name, val in extra_cols:
            fmts.append("%.6g" if np.issubdtype(
                np.asarray(val).dtype, np.floating) else "%d")

    out = np.column_stack(cols)
    np.savetxt(path, out, delimiter=",", header=",".join(header),
               comments="", fmt=fmts)


def _check_xcorr_inputs(plane0: Path, prefix: str, base_dir: Path) -> None:
    """Refuse cluster lists / dF/F made for another cell set or dF/F.
    Tab 6's own export folder carries a stamp; any other folder (e.g. hand-
    made clusters) is only checked against the dF/F it is sliced from."""
    from . import generation
    from .utils import is_filtered_prefix
    filtered = is_filtered_prefix(prefix)
    if Path(base_dir) == Path(plane0) / f"{prefix}cluster_results":
        generation.check_clusters(plane0, base_dir, filtered)
    elif filtered:
        generation.check_filtered(plane0)
    else:
        generation.dff_build_id(plane0)


XCORR_STAMP = "xcorr_generation.json"


def _xcorr_inputs_id(plane0: Path, prefix: str, base_dir: Path) -> str:
    """Identity of what a Tab 7 run is computed from: the cluster
    assignment (Suite2p ids per cluster), the dF/F it slices, and the lag
    sign convention (positive best_lag_sec = first cluster leads)."""
    import hashlib
    import json
    from . import generation
    from .utils import is_filtered_prefix
    plane0, base_dir = Path(plane0), Path(base_dir)
    clusters = _load_clusters_from_dir(
        base_dir, keep_mask=_load_keep_mask(plane0, prefix))
    data = (generation.check_filtered(plane0) if is_filtered_prefix(prefix)
            else generation.dff_build_id(plane0))
    payload = {"prefix": prefix, "data": data, "lag_sign": "first_leads",
               "clusters": {str(k): sorted(int(i) for i in np.ravel(v))
                            for k, v in clusters.items()}}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _windows_id(event_windows) -> str:
    import hashlib
    import json
    w = [[round(float(s), 6), round(float(e), 6)] for s, e in event_windows]
    return hashlib.sha1(json.dumps(w).encode()).hexdigest()


def generated_dirs(out_root: Path) -> Optional[set]:
    """Names of the subfolders the last completed run wrote into
    ``out_root`` (from its stamp), or None for outputs made before stamps
    listed them. Readers use only these, so other folders a user keeps
    there are never read as results."""
    from . import generation
    try:
        stamp = generation._read(Path(out_root) / XCORR_STAMP)
    except generation.StaleOutputError:
        return None
    if not stamp or stamp.get("pending") or "dirs" not in stamp:
        return None
    return set(stamp["dirs"])


def _begin_xcorr(out_root: Path) -> set:
    """Mark ``out_root`` pending, then remove the previous run's folders
    (those its stamp lists; for older runs, ``<pair>/<pair>_summary.csv``
    and ``eventNNNN_*``). Generated folders are replaced whole; any other
    folder is kept. The pending stamp keeps the previous listing, so a run
    interrupted here doesn't lose track of which folders are generated.
    Returns an empty set the runner fills with the folders it writes."""
    import re
    import shutil
    from . import generation
    out_root = Path(out_root)
    try:
        old = generation._read(out_root / XCORR_STAMP) or {}
    except generation.StaleOutputError:
        old = {}
    previous = set(old["dirs"]) if "dirs" in old else None
    generation._write(out_root / XCORR_STAMP,
                      {"pending": True,
                       **({"dirs": sorted(previous)} if previous is not None
                          else {})})
    for d in out_root.iterdir():
        if not d.is_dir():
            continue
        ours = (d.name in previous if previous is not None
                else (re.match(r"event\d{4}_", d.name)
                      or (d / f"{d.name}_summary.csv").exists()))
        if ours:
            shutil.rmtree(d)
    return set()


def _fresh_dir(d: Path) -> None:
    """A folder this run writes: start it empty (generated folders are
    replaced whole), so nothing an interrupted earlier run left inside it
    is read as this run's result."""
    import shutil
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()


def _stamp_xcorr(out_root: Path, inputs: str, event_windows=None,
                 written=()) -> None:
    """Commit the run: its inputs and the folders it wrote (``written``)."""
    from . import generation
    out_root = Path(out_root)
    d = {"inputs": inputs, "dirs": sorted(set(written))}
    if event_windows is not None:
        d["events"] = _windows_id(event_windows)
    generation._write(Path(out_root) / XCORR_STAMP, d)


def check_xcorr_output(plane0: Path, prefix: str, base_dir: Path,
                       out_root: Path, event_windows=None) -> bool:
    """True when ``out_root`` (a Tab 7 output folder) was computed from the
    current clusters in ``base_dir`` and the current dF/F (and, if given,
    these ``event_windows``). False when it predates these stamps and so
    can't be checked. Raises ``StaleOutputError`` when it was made from
    other inputs or the run never finished."""
    from . import generation
    stamp = generation._read(Path(out_root) / XCORR_STAMP)
    if stamp is None:
        return False
    if stamp.get("pending"):
        raise generation.StaleOutputError(
            f"{out_root}: the cross-correlation run did not finish; "
            f"re-run it.")
    if stamp.get("inputs") != _xcorr_inputs_id(plane0, prefix, base_dir):
        raise generation.StaleOutputError(
            f"{out_root}: computed from other clusters or dF/F than the "
            f"current ones; re-run the cross-correlation.")
    if (event_windows is not None
            and stamp.get("events") != _windows_id(event_windows)):
        raise generation.StaleOutputError(
            f"{out_root}: computed for other event windows than the "
            f"current ones; re-run the per-event cross-correlation.")
    return True


def run_cluster_xcorr_full_fast(
    plane0: Path,
    prefix: str,
    fps: float,
    cluster_folder: str,
    *,
    max_lag_seconds: float = 2.0,
    zero_lag: bool = True,
    use_gpu: bool = True,
    output_subdir: str = "cross_correlation_full",
    n_shuffles: int = 10000,
    shuffle_seed: int = 0,
    compute_partial: bool = False,
    progress_cb=None,
):
    """Run cluster x cluster cross-correlation on the FULL recording.

    Uses the batched matmul implementation (one matmul per lag, all ROI
    pairs in the cluster pair at once). Each cluster's z-scored trace
    matrix is built once and reused across cluster-pair combinations.

    When ``n_shuffles > 0`` (default 10,000) the per-pair circular-shift null is
    also computed and ``p_value`` / ``p_value_fdr`` columns are added to the
    summary CSV. See ``circular_shift_null_pvalues`` for the null semantics.
    The run time barely depends on ``n_shuffles``; the smallest possible p
    is ``1/(n_shuffles+1)``. Set to 0 to disable. The null distribution
    is the field-standard fix for the autocorrelation-inflated false-positive
    rate that parametric tests (Marcenko-Pastur) suffer on calcium imaging
    data -- see Cheng et al. eLife 2023 (doi:10.7554/eLife.81279).

    When ``compute_partial`` is True, the population-wide partial-correlation
    matrix is computed once across every ROI in the union of all clusters
    (conditioning on every other ROI), then sliced for each cluster pair and
    added to the summary CSV as ``partial_corr_zero_lag``. Partial correlation
    isolates direct pairwise structure from shared-driver inflation -- see
    Sutera et al. arXiv:1406.7865. Requires N_kept < 0.5 * T (otherwise the
    precision matrix is ill-conditioned); the call falls back to "skip and
    warn" when that condition fails.

    Output:
      plane0 / {prefix}cluster_results / {cluster_folder} / {output_subdir} /
        CAxCB / CAxCB_summary.csv
    """
    plane0 = Path(plane0)
    base_dir = plane0 / f"{prefix}cluster_results"
    if cluster_folder:
        base_dir = base_dir / cluster_folder

    # Load the cell-filter mask (if any) so we can (a) interpret legacy
    # cluster .npy files as filtered positions and (b) translate Suite2p
    # ROI indices back into filtered positions for slicing dF/F.
    _check_xcorr_inputs(plane0, prefix, base_dir)
    keep_mask = _load_keep_mask(plane0, prefix)
    clusters = _load_clusters_from_dir(base_dir, keep_mask=keep_mask)
    if len(clusters) < 1:
        raise ValueError(f"No cluster *_rois.npy files in {base_dir}")

    dff, n_frames, n_rois = _open_dff_memmap(plane0, prefix)

    # Suite2p ROI ids (for the CSV) and their memmap columns (for slicing),
    # range-checked against the memmap's column count.
    cluster_rois_s2p, cluster_cols = _cluster_columns(
        clusters, keep_mask, n_rois)

    out_root = base_dir / output_subdir
    out_root.mkdir(parents=True, exist_ok=True)
    inputs_id = _xcorr_inputs_id(plane0, prefix, base_dir)
    written = _begin_xcorr(out_root)

    gpu_ok = bool(use_gpu and cp is not None)

    cluster_names = _xcorr_cluster_names(cluster_rois_s2p)

    # Pre-build per-cluster (T, n_in_cluster) matrices and z-score once.
    cluster_X = {}
    cluster_Z = {}
    for name in cluster_names:
        filt_pos = cluster_cols[name]
        # Materialise dF/F for these ROI columns as float32 (avoid memmap
        # views going to GPU repeatedly).
        X = np.asarray(dff[:, filt_pos], dtype=np.float32, order="C")
        cluster_X[name] = X
        # Z-score on the target device.
        if gpu_ok:
            X_dev = cp.asarray(X)
            Z_dev = _zscore_cols_xp(X_dev, cp)
            cluster_Z[name] = Z_dev
        else:
            cluster_Z[name] = _zscore_cols_xp(X, np)

    # Optional one-shot partial-correlation precompute. Partial corr
    # conditions on every other ROI, so it has to be computed over the
    # full union of cluster ROIs (not pair-by-pair) -- otherwise we'd
    # be conditioning only on the two clusters' cells and missing the
    # rest of the population. Cost: O((N_union)^3) pseudo-inverse, done
    # once; the per-cluster-pair extraction is a (nA, nB) numpy slice.
    partial_full: "np.ndarray | None" = None
    partial_index: "dict[int, int]" = {}
    if compute_partial:
        # Union of every cluster's filtered positions (the index space
        # the dF/F memmap actually has columns for). Sort + unique gives
        # us a deterministic ordering for the slice maps below.
        all_filt_pos: list[int] = []
        for name in cluster_names:
            all_filt_pos.extend(int(p) for p in cluster_cols[name])
        union_pos = np.array(sorted(set(all_filt_pos)), dtype=np.int64)
        n_union = int(union_pos.size)
        # Conditioning requirement: N << T. The audit's cutoff is N <
        # 0.5*T; above that the precision matrix is essentially noise.
        if n_union >= 2 and n_union < 0.5 * int(n_frames):
            X_union = np.asarray(dff[:, union_pos], dtype=np.float32,
                                 order="C")
            Z_union = _zscore_cols_xp(X_union, np)
            partial_full = compute_partial_correlation(Z_union)
            partial_index = {int(p): int(i)
                             for i, p in enumerate(union_pos)}
            print(f"[xcorr] partial-correlation precomputed: "
                  f"N_union={n_union}, T={int(n_frames)} -> "
                  f"P shape {partial_full.shape}")
        else:
            print(f"[xcorr] partial-correlation skipped: "
                  f"N_union={n_union} not < 0.5*T={int(0.5 * n_frames)}; "
                  f"precision matrix would be ill-conditioned.")

    total_pairs_groups = sum(
        1 for i, _ in enumerate(cluster_names) for _ in cluster_names[i:]
    )
    done_groups = 0

    for iA, cA in enumerate(cluster_names):
        for cB in cluster_names[iA:]:
            # Use Suite2p indices for the CSV columns so they match
            # stat.npy / the ROIs sheet.
            roisA = cluster_rois_s2p[cA]
            roisB = cluster_rois_s2p[cB]
            pair_dir = out_root / f"{cA}x{cB}"
            _fresh_dir(pair_dir)
            written.add(pair_dir.name)
            summary_path = pair_dir / f"{cA}x{cB}_summary.csv"

            best_lag, max_c, z0 = batch_xcorr_clusters(
                cluster_X[cA], cluster_X[cB], fps,
                max_lag_seconds=max_lag_seconds,
                use_gpu=gpu_ok,
                ZA_pre=cluster_Z[cA], ZB_pre=cluster_Z[cB],
            )
            p_val = p_val_fdr = None
            if int(n_shuffles) > 0:
                # Distinct seed per cluster pair so the shuffles aren't
                # identical across pairs but still reproducible.
                pair_seed = int(shuffle_seed) + done_groups
                p_val, p_val_fdr = circular_shift_null_pvalues(
                    cluster_X[cA], cluster_X[cB], max_c,
                    fps, max_lag_seconds,
                    use_gpu=gpu_ok,
                    ZA_pre=cluster_Z[cA], ZB_pre=cluster_Z[cB],
                    n_shuffles=int(n_shuffles), seed=pair_seed,
                )
                if cA == cB:
                    # FDR over the distinct i < j pairs only -- self-pairs
                    # and mirrored duplicates aren't tests.
                    iu = np.triu_indices(len(roisA), k=1)
                    p_val_fdr = np.full_like(p_val, np.nan)
                    p_val_fdr[iu] = _bh_fdr(p_val[iu])

            # Slice the population-wide partial-correlation matrix down
            # to this cluster pair. Map Suite2p ROI ids -> filtered
            # positions -> indices within the union; ROIs not in the
            # keep mask get NaN so the CSV reader knows the value is
            # missing rather than zero.
            partial_block = None
            if partial_full is not None:
                fpA = cluster_cols[cA]
                fpB = cluster_cols[cB]
                idxA = np.array(
                    [partial_index.get(int(p), -1) for p in fpA],
                    dtype=np.int64)
                idxB = np.array(
                    [partial_index.get(int(p), -1) for p in fpB],
                    dtype=np.int64)
                block = np.full((idxA.size, idxB.size), np.nan,
                                dtype=np.float64)
                validA = idxA >= 0
                validB = idxB >= 0
                if validA.any() and validB.any():
                    block_valid = partial_full[
                        np.ix_(idxA[validA], idxB[validB])]
                    # Scatter back into the (nA, nB) layout.
                    rowmap = np.flatnonzero(validA)
                    colmap = np.flatnonzero(validB)
                    block[np.ix_(rowmap, colmap)] = block_valid
                partial_block = block

            # Write the zero-lag Pearson column whenever it is requested OR
            # whenever partial corr is on -- so the per-pair CSV always
            # carries the numbers behind the heatmap PNG below and the user
            # can recreate either matrix from the CSV alone.
            _write_pair_summary_csv(
                summary_path, roisA, roisB, best_lag, max_c,
                zero_lag_corr=z0 if (zero_lag or compute_partial) else None,
                p_value=p_val, p_value_fdr=p_val_fdr,
                partial_corr=partial_block, same_cluster=(cA == cB),
            )

            # When partial correlation is requested, also drop a side-by-side
            # Pearson | partial heatmap PNG next to the CSV so the matrix view
            # ships with the run (no separate GUI window needed).
            if compute_partial:
                try:
                    _save_corr_heatmaps(
                        pair_dir, cA, cB, roisA, roisB,
                        pearson_block=z0, partial_block=partial_block)
                except Exception as _hm_exc:
                    print(f"[xcorr] heatmap render failed for "
                          f"{cA}x{cB}: {_hm_exc}")

            done_groups += 1
            if progress_cb is not None:
                try:
                    progress_cb(done_groups, total_pairs_groups, f"{cA}x{cB}")
                except Exception:
                    pass

    # Free GPU memory if used. Drop references first so the pool free
    # actually reclaims those blocks rather than leaving them as live
    # allocations from CuPy's POV.
    if gpu_ok:
        cluster_X.clear()
        cluster_Z.clear()
        _release_gpu_pools()

    _stamp_xcorr(out_root, inputs_id, written=written)
    return out_root


def run_cluster_xcorr_per_event_fast(
    plane0: Path,
    prefix: str,
    fps: float,
    cluster_folder: str,
    event_windows,                # iterable of (start_s, end_s)
    *,
    max_lag_seconds: float = 2.0,
    zero_lag: bool = True,
    use_gpu: bool = True,
    output_subdir: str = "cross_correlation_per_event",
    min_event_frames: int = 8,
    progress_cb=None,
):
    """Run cluster x cluster cross-correlation per event window using the
    batched core. Each ROI trace is cropped to ``[start_frame, end_frame]``
    so the best-lag and zero-lag values are local to that event.

    No circular-shift null and no partial correlation are computed per
    event (windows are too short for either), so unlike
    ``run_cluster_xcorr_full_fast`` this runner takes no ``n_shuffles`` /
    ``shuffle_seed`` / ``compute_partial`` arguments.

    Output:
      plane0 / {prefix}cluster_results / {cluster_folder} / {output_subdir} /
        eventNNNN_<start>s_<end>s / CAxCB / CAxCB_summary.csv
    """
    plane0 = Path(plane0)
    base_dir = plane0 / f"{prefix}cluster_results"
    if cluster_folder:
        base_dir = base_dir / cluster_folder

    _check_xcorr_inputs(plane0, prefix, base_dir)
    keep_mask = _load_keep_mask(plane0, prefix)
    clusters = _load_clusters_from_dir(base_dir, keep_mask=keep_mask)
    if len(clusters) < 1:
        raise ValueError(f"No cluster *_rois.npy files in {base_dir}")

    dff, n_frames, n_rois = _open_dff_memmap(plane0, prefix)

    # Suite2p ROI ids (for the CSV) and their memmap columns (for slicing),
    # range-checked against the memmap's column count.
    cluster_rois_s2p, cluster_rois_filt = _cluster_columns(
        clusters, keep_mask, n_rois)

    event_windows = [(float(s), float(e)) for s, e in event_windows]
    if not event_windows:
        raise ValueError("event_windows is empty - run event detection first.")

    out_root = base_dir / output_subdir
    out_root.mkdir(parents=True, exist_ok=True)
    inputs_id = _xcorr_inputs_id(plane0, prefix, base_dir)
    written = _begin_xcorr(out_root)

    gpu_ok = bool(use_gpu and cp is not None)
    cluster_names = _xcorr_cluster_names(cluster_rois_s2p)

    total = len(event_windows)
    for ev_idx, (s_sec, e_sec) in enumerate(event_windows):
        f0 = max(0, int(round(s_sec * fps)))
        f1 = min(n_frames, int(round(e_sec * fps)))
        if f1 - f0 < min_event_frames:
            continue
        win_len_sec = (f1 - f0) / float(fps)
        eff_max_lag = min(max_lag_seconds, max(0.0, win_len_sec - 1.0 / fps))
        if eff_max_lag <= 0:
            continue

        ev_label = (
            f"event{ev_idx:04d}_"
            f"{s_sec:.2f}s_{e_sec:.2f}s".replace(".", "p")
        )
        ev_dir = out_root / ev_label
        _fresh_dir(ev_dir)
        written.add(ev_label)

        # Crop dF/F for all ROIs once per event and z-score per cluster.
        clip = np.asarray(dff[f0:f1, :], dtype=np.float32, order="C")

        # Pre-z-score each cluster's traces ONCE for this event.
        cluster_X_ev = {}
        cluster_Z_ev = {}
        for n in cluster_names:
            X = np.asarray(clip[:, cluster_rois_filt[n]],
                           dtype=np.float32, order="C")
            cluster_X_ev[n] = X
            if gpu_ok:
                X_dev = cp.asarray(X)
                cluster_Z_ev[n] = _zscore_cols_xp(X_dev, cp)
            else:
                cluster_Z_ev[n] = _zscore_cols_xp(X, np)

        for iA, cA in enumerate(cluster_names):
            for cB in cluster_names[iA:]:
                roisA = cluster_rois_s2p[cA]
                roisB = cluster_rois_s2p[cB]
                pair_dir = ev_dir / f"{cA}x{cB}"
                pair_dir.mkdir(exist_ok=True)
                summary_path = pair_dir / f"{cA}x{cB}_summary.csv"

                best_lag, max_c, z0 = batch_xcorr_clusters(
                    cluster_X_ev[cA], cluster_X_ev[cB], fps,
                    max_lag_seconds=eff_max_lag,
                    use_gpu=gpu_ok,
                    ZA_pre=cluster_Z_ev[cA], ZB_pre=cluster_Z_ev[cB],
                )
                _write_pair_summary_csv(
                    summary_path, roisA, roisB, best_lag, max_c,
                    zero_lag_corr=z0 if zero_lag else None,
                    extra_cols=[
                        ("event_start_sec", float(s_sec)),
                        ("event_end_sec", float(e_sec)),
                        ("n_frames", int(f1 - f0)),
                    ],
                    same_cluster=(cA == cB),
                )

        if gpu_ok:
            cluster_X_ev.clear()
            cluster_Z_ev.clear()

        if progress_cb is not None:
            try:
                progress_cb(ev_idx + 1, total, ev_label)
            except Exception:
                pass

    if gpu_ok:
        _release_gpu_pools()

    _stamp_xcorr(out_root, inputs_id, event_windows, written=written)
    return out_root


class XcorrAborted(BaseException):
    """Raised inside the offload child when the user requests an abort.

    A ``BaseException`` so the runners' ``except Exception`` guards around
    ``progress_cb`` let it through (as ``KeyboardInterrupt`` would)."""


def run_cluster_xcorr_offload(mode: str, plane0_str: str, *,
                              event_windows=None, abort_evt=None,
                              progress_q=None, **params) -> dict:
    """Picklable :mod:`calliope.core.offload` target for Tab 7.

    Runs the full or per-event cross-correlation in a child process so
    the GUI stays responsive (and so a GPU run's CuPy context is torn
    down with the process). ``mode`` is ``"full"`` or ``"per_event"``.

    Cooperative abort: ``abort_evt`` is a spawn ``Event`` (see
    :func:`calliope.core.offload.make_abort_event`). The wrapped
    ``progress_cb`` checks it between batches/events and raises
    :class:`XcorrAborted`, so the run stops cleanly *between* the
    incremental per-pair writes -- the same boundary the old in-thread
    ``RunAborted`` used. Returns a picklable dict the tab dispatches on:
    ``{"mode", "aborted", "out"}``.
    """
    from .offload import make_progress_cb
    base_cb = make_progress_cb(progress_q)

    def cb(done, total, label):
        if abort_evt is not None and abort_evt.is_set():
            raise XcorrAborted()
        if base_cb is not None:
            base_cb(done, total, label)

    plane0 = Path(plane0_str)
    try:
        if mode == "full":
            out = run_cluster_xcorr_full_fast(plane0, progress_cb=cb, **params)
        else:
            out = run_cluster_xcorr_per_event_fast(
                plane0, event_windows=event_windows, progress_cb=cb, **params)
        return {"mode": mode, "aborted": False, "out": str(out)}
    except XcorrAborted:
        return {"mode": mode, "aborted": True, "out": None}


# ---------------------------------------------------------------------------
# Headless orchestrator -- the entry point Tab 0's batch runner calls.
# ---------------------------------------------------------------------------
#
# The matmul-per-lag routines above are already callable headlessly --
# ``run_cluster_xcorr_full_fast`` / ``run_cluster_xcorr_per_event_fast``
# write per-pair summary CSVs. What was missing for batch use is a thin
# wrapper that drives both runs end-to-end (full + per-event when event
# windows are available), loads the resulting CSVs, and renders the
# same violin plots Tab 7 shows in the GUI.


def _save_violin_pair(pair_data, *, save_path: Path, title_suffix: str):
    """Render the same two-violin layout the Tab 7 GUI shows
    (zero-lag correlation + best lag) and save to ``save_path``.
    """
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from ..tabs.crosscorrelation.tab import (
        _get_metric_arrays, _plot_violin, _plot_lag_violin,
        _lag_pvalues_fdr,
    )

    corr_labels, corr_arrays = _get_metric_arrays(pair_data, "zero_lag_corr")
    lag_labels, lag_arrays = _get_metric_arrays(pair_data, "best_lag_sec")

    fig, (ax_corr, ax_lag) = plt.subplots(2, 1, figsize=(10, 8),
                                          tight_layout=True)
    if corr_arrays:
        _plot_violin(
            ax_corr, corr_labels, corr_arrays,
            "Zero-lag correlation",
            f"Per-pair zero-lag correlation  ({title_suffix})",
        )
    else:
        ax_corr.set_axis_off()
        ax_corr.text(0.5, 0.5, "No pair data", ha="center", va="center",
                     transform=ax_corr.transAxes)

    if lag_arrays:
        lag_p = _lag_pvalues_fdr(pair_data)        # BH-FDR over the run's tested pairs
        _plot_lag_violin(
            ax_lag, lag_labels, lag_arrays,
            "Lag at peak correlation (s)",
            f"Per-pair best-lag distribution  ({title_suffix})",
            pvals=[lag_p[lb][1] for lb in lag_labels],
        )
    else:
        ax_lag.set_axis_off()
        ax_lag.text(0.5, 0.5, "No pair data", ha="center", va="center",
                    transform=ax_lag.transAxes)

    save_path = Path(save_path)
    fig.savefig(save_path, dpi=150)
    fig.savefig(save_path.with_suffix(".svg"))
    plt.close(fig)


def _pick_representative_event_dir(per_event_root: Path) -> Optional[Path]:
    """Per-event cross-correlation CSVs nest one level deeper than the full
    run: ``cross_correlation_per_event/event0000_*/CxxCy/*_summary.csv``.
    ``_load_pair_data`` only globs immediate subdirs, so handing it the
    per-event ROOT finds no pair folders and the violin renders "No pair
    data". The batch figure shows ONE representative event -- the one with the
    most cluster-pair CSVs (tie-break: largest total CSV size, a cheap proxy
    for the most pair data). Returns None if no event subfolder carries pairs.
    """
    per_event_root = Path(per_event_root)
    ours = generated_dirs(per_event_root)
    best: Optional[Path] = None
    best_key = (-1, -1)
    for d in sorted(per_event_root.iterdir()):
        if not d.is_dir() or (ours is not None and d.name not in ours):
            continue
        csvs = list(d.glob("*/*_summary.csv"))
        if not csvs:
            continue
        key = (len(csvs), sum(c.stat().st_size for c in csvs))
        if key > best_key:
            best_key, best = key, d
    return best


def run_crosscorrelation(
    plane0: Path,
    params: dict,
    *,
    event_windows=None,
    figures_dir: Optional[Path] = None,
    progress_cb=None,
) -> dict:
    """Drive ``run_cluster_xcorr_full_fast`` and (optionally)
    ``run_cluster_xcorr_per_event_fast`` and save violin figures.

    Parameters
    ----------
    plane0 : Path
        Suite2p plane folder.
    params : dict
        ``prefix`` (default ``"r0p7_filtered_"``),
        ``cluster_folder`` (default ``""`` -- ROI files live directly
        under ``<prefix>cluster_results/``; pass a name to use an
        extra subfolder under there),
        ``fps`` (must be supplied; usually carried over from
        upstream stages),
        ``max_lag_seconds`` (default 2.0),
        ``zero_lag`` (default True),
        ``use_gpu`` (default True),
        ``n_shuffles`` (default 10,000 -- circular-shift null + BH-FDR
        for per-pair p-values; set 0 to disable; per-event path
        does not use this),
        ``shuffle_seed`` (default 0 -- base RNG seed for the shuffle
        null; cluster pair k uses ``shuffle_seed + k``, so results are
        reproducible run to run),
        ``compute_partial`` (default False -- population-wide
        partial-correlation matrix sliced into a
        ``partial_corr_zero_lag`` CSV column; skipped if
        N_kept >= 0.5 * T; per-event path does not use this).
    event_windows : iterable of (start_s, end_s) or None
        If supplied, also run the per-event xcorr.
    figures_dir : Path or None
        If set, save ``full.png`` and ``per_event.png`` violin plots.

    Returns
    -------
    dict
        ``{full_outdir, per_event_outdir}`` (paths or None).
    """
    plane0 = Path(plane0)
    prefix = str(params.get("prefix", "r0p7_filtered_"))
    cluster_folder = str(params.get("cluster_folder", ""))
    fps = float(params.get("fps", 0.0) or 0.0)
    if fps <= 0:
        raise ValueError(
            "run_crosscorrelation requires positive fps in params")
    max_lag = float(params.get("max_lag_seconds", 2.0))
    zero_lag = bool(params.get("zero_lag", True))
    use_gpu = bool(params.get("use_gpu", True))
    n_shuffles = max(0, int(params.get("n_shuffles", 10000)))
    shuffle_seed = int(params.get("shuffle_seed", 0))
    compute_partial = bool(params.get("compute_partial", False))

    full_subdir = "cross_correlation_full"
    run_cluster_xcorr_full_fast(
        plane0, prefix=prefix, fps=fps, cluster_folder=cluster_folder,
        max_lag_seconds=max_lag, zero_lag=zero_lag, use_gpu=use_gpu,
        output_subdir=full_subdir, n_shuffles=n_shuffles,
        shuffle_seed=shuffle_seed, compute_partial=compute_partial,
        progress_cb=progress_cb,
    )
    full_outdir = (plane0 / f"{prefix}cluster_results" / cluster_folder
                   / full_subdir)

    per_event_outdir: Optional[Path] = None
    if event_windows is not None and len(event_windows) > 0:
        per_event_subdir = "cross_correlation_per_event"
        run_cluster_xcorr_per_event_fast(
            plane0, prefix=prefix, fps=fps,
            cluster_folder=cluster_folder, event_windows=event_windows,
            max_lag_seconds=max_lag, zero_lag=zero_lag, use_gpu=use_gpu,
            output_subdir=per_event_subdir, progress_cb=progress_cb,
        )
        per_event_outdir = (plane0 / f"{prefix}cluster_results"
                            / cluster_folder / per_event_subdir)

    if figures_dir is not None:
        from ..tabs.crosscorrelation.tab import _load_pair_data
        figures_dir = Path(figures_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        if full_outdir.exists():
            pair_data = _load_pair_data(full_outdir)
            _save_violin_pair(
                pair_data, save_path=figures_dir / "full.png",
                title_suffix="full recording",
            )
        if per_event_outdir is not None and per_event_outdir.exists():
            event_dir = _pick_representative_event_dir(per_event_outdir)
            if event_dir is not None:
                pair_data = _load_pair_data(event_dir)
                _save_violin_pair(
                    pair_data, save_path=figures_dir / "per_event.png",
                    title_suffix=f"per event: {event_dir.name}",
                )

    return {
        "full_outdir": str(full_outdir) if full_outdir.exists() else None,
        "per_event_outdir": (str(per_event_outdir)
                             if per_event_outdir is not None
                             and per_event_outdir.exists() else None),
    }
