"""Suite2p 1.0 invocation helpers for CalLIOPE.

This is the home for suite2p *invocation* (``run_s2p`` / ``run_plane``)
and the flat-to-nested settings routing. ``sparse_plus_cellpose.py``
(Tab 3's worker) imports from here. Two other modules import suite2p
directly for narrower jobs: ``sparse_plus_cellpose`` (``roi_stats``,
``extract``, ``dcnv``, ``classification`` and ``BinaryFile`` for the
merged-ROI extraction it runs by hand) and ``calliope_settings``
(``suite2p.parameters`` defaults).

The pipeline has three layers:

1. **Settings construction** -- :func:`load_base_settings` builds a
   suite2p 1.0 ``(db, settings)`` pair from
   :func:`calliope.core.calliope_settings.build_base_settings` (the
   in-source defaults), then deep-merges any per-session
   ``settings_override`` from Tab 3's "Edit suite2p settings..."
   popout. Per-recording dynamics (``tau`` from Tab 3's GCaMP-variant
   picker, RAM-tuned ``batch_size`` / ``nbins``) are layered on top.

2. **Suite2p invocation** -- :func:`_invoke_run_s2p` and
   :func:`_invoke_run_plane` are the only call sites for
   ``suite2p.run_s2p`` and ``suite2p.run_plane``. Both install the
   ``logging.getLogger('suite2p')`` stream handler and the
   ``estimate_spatial_scale`` ndarray-return monkey-patch before
   dispatching.

3. **Pipeline orchestration** --
   :func:`_get_or_create_shared_registration` runs suite2p
   register-only once into ``_shared_reg/`` so subsequent detection
   passes can hardlink the registered ``data.bin``;
   :func:`run_one_pass` is the single-pass detector. The cellpose
   side is :func:`run_cellpose_pass`, which segments the mean image
   so we can union its ROIs with sparsery's set.

Settings routing helpers (``set_setting`` / ``get_setting`` /
``apply_settings_overrides`` / ``apply_db_overrides``) translate flat
legacy ops keys (the format suite2p 0.x used and the GUI tabs still
produce in PARAM_SPEC) to the nested 1.0 schema.

One monkey-patch is installed:
:func:`_patch_suite2p_estimate_spatial_scale` (coerce suite2p's broken
``mode(..., keepdims=True)`` ndarray return back to a Python int).
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import suite2p

from . import utils


# ============================================================================
# Suite2p 1.0 db / settings model
# ============================================================================
#
# Suite2p 1.0.0.1 (uploaded to PyPI 2026-02-11) made two breaking changes:
#
# 1. ``run_s2p`` no longer accepts ``ops=``; it takes a nested
#    ``settings=`` dict plus an enriched ``db=`` dict. Old flat keys
#    now live in different locations -- e.g. ``ops['nbinned']`` ->
#    ``settings['detection']['nbins']``, ``ops['high_pass']`` ->
#    ``settings['detection']['highpass_time']``, ``ops['batch_size']``
#    (a registration knob in the old flat dict) ->
#    ``settings['registration']['batch_size']``. ``roidetect`` /
#    ``spikedetect`` move into ``settings['run']['do_detection']`` /
#    ``settings['run']['do_deconvolution']``.
#
# 2. ``run_s2p`` switched from ``print()`` to Python ``logging``
#    (``logging.getLogger('suite2p')``), but only suite2p's own GUI/CLI
#    entry points install handlers. Programmatic callers must run
#    ``run_s2p.logger_setup`` themselves or registration progress goes
#    nowhere.
#
# CalLIOPE pipeline state now lives natively in the new nested form:
# the GUI tab and ``sparse_plus_cellpose`` build ``(db, settings)``
# pairs and pass them through ``run_one_pass`` /
# ``_get_or_create_shared_registration``. We no longer translate from
# a flat ops dict at the call boundary -- helper utilities below
# (``set_setting``, ``get_setting``, ``apply_settings_overrides``)
# manipulate the nested settings directly.

# Map of legacy flat-ops names to their new nested settings location.
# Used by ``apply_settings_overrides`` so callers can still pass
# user-friendly flat dicts (e.g. {'threshold_scaling': 0.85}) without
# remembering whether each key landed in ``detection`` or
# ``detection.sparsery_settings``.
_SETTINGS_PATHS: dict = {
    # top-level
    'tau':                      (),
    'fs':                       (),
    'diameter':                 (),
    'torch_device':             (),
    # run flags
    'do_registration':          ('run',),
    'multiplane_parallel':      ('run',),
    'do_detection':             ('run',),
    'do_deconvolution':         ('run',),
    # io
    'combined':                 ('io',),
    'save_mat':                 ('io',),
    'save_NWB':                 ('io',),
    'delete_bin':               ('io',),
    'move_bin':                 ('io',),
    'save_ops_orig':            ('io',),
    # registration
    'nimg_init':                ('registration',),
    'maxregshift':              ('registration',),
    'do_bidiphase':             ('registration',),
    'bidiphase':                ('registration',),
    'batch_size':               ('registration',),
    'nonrigid':                 ('registration',),
    'maxregshiftNR':            ('registration',),
    'block_size':               ('registration',),
    'smooth_sigma':             ('registration',),
    'smooth_sigma_time':        ('registration',),
    'spatial_taper':            ('registration',),
    'th_badframes':             ('registration',),
    'norm_frames':              ('registration',),
    'snr_thresh':               ('registration',),
    'subpixel':                 ('registration',),
    'two_step_registration':    ('registration',),
    'reg_tif':                  ('registration',),
    'reg_tif_chan2':            ('registration',),
    # detection
    'denoise':                  ('detection',),
    'threshold_scaling':        ('detection',),
    'max_overlap':              ('detection',),
    'soma_crop':                ('detection',),
    'algorithm':                ('detection',),
    'nbins':                    ('detection',),
    'highpass_time':            ('detection',),
    'chan2_threshold':          ('detection',),
    # detection.sparsery_settings
    'spatial_scale':            ('detection', 'sparsery_settings'),
    # detection.sourcery_settings
    'connected':                ('detection', 'sourcery_settings'),
    'max_iterations':           ('detection', 'sourcery_settings'),
    # detection.cellpose_settings
    'flow_threshold':           ('detection', 'cellpose_settings'),
    'cellprob_threshold':       ('detection', 'cellpose_settings'),
    'cellpose_model':           ('detection', 'cellpose_settings'),
    # classification
    'preclassify':              ('classification',),
    'classifier_path':          ('classification',),
    'use_builtin_classifier':   ('classification',),
    # extraction
    'neuropil_extract':         ('extraction',),
    'inner_neuropil_radius':    ('extraction',),
    'min_neuropil_pixels':      ('extraction',),
    'lam_percentile':           ('extraction',),
    'allow_overlap':            ('extraction',),
    'neuropil_coefficient':     ('extraction',),
    # dcnv preprocess
    'baseline':                 ('dcnv_preprocess',),
    'win_baseline':             ('dcnv_preprocess',),
    'sig_baseline':             ('dcnv_preprocess',),
    'prctile_baseline':         ('dcnv_preprocess',),
}

# Legacy flat-ops names whose suite2p 1.0 nested-settings counterpart
# uses a different key name. Callers can still pass the legacy name
# and ``apply_settings_overrides`` will translate it.
_LEGACY_KEY_ALIASES: dict = {
    'nbinned':          'nbins',
    'high_pass':        'highpass_time',
    'chan2_thres':      'chan2_threshold',
    'neucoeff':         'neuropil_coefficient',
    'pretrained_model': 'cellpose_model',
}

# Db-side keys (runtime registration outputs / paths). These never live
# in ``settings``; they belong on the ``db`` dict.
_DB_KEYS = frozenset({
    'data_path', 'look_one_level_down', 'input_format', 'keep_movie_raw',
    'nplanes', 'nrois', 'nchannels', 'swap_order', 'functional_chan',
    'lines', 'dy', 'dx', 'ignore_flyback', 'subfolders', 'file_list',
    'save_path0', 'fast_disk', 'save_folder', 'h5py_key', 'nwb_driver',
    'nwb_series', 'force_sktiff', 'bruker_bidirectional',
    'nframes', 'Ly', 'Lx', 'reg_file', 'reg_file_chan2',
    'raw_file', 'raw_file_chan2', 'save_path',
})


def _coerce_to_default_type(value, default):
    """Coerce ``value`` to ``type(default)`` when an upstream loader
    handed us a numpy float for what should be a bool/int.

    Suite2p 1.0 does arithmetic / ``range()`` on int settings and
    rejects floats. We only coerce numeric primitives; lists, strings,
    None, and unknown defaults pass through unchanged. Order matters:
    bool is a subclass of int, so check bool first.
    """
    if value is None or default is None:
        return value
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        try:
            return bool(value)
        except (TypeError, ValueError):
            return value
    if isinstance(default, int) and not isinstance(default, bool):
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        try:
            iv = int(value)
            return iv if float(iv) == float(value) else value
        except (TypeError, ValueError):
            return value
    return value


def set_setting(settings: dict, key: str, value) -> None:
    """Write ``value`` to its canonical nested location in ``settings``.

    ``key`` may be a current suite2p 1.0 name (looked up in
    ``_SETTINGS_PATHS``) or a legacy flat-ops name (looked up in
    ``_LEGACY_KEY_ALIASES`` and translated). Unknown keys are silently
    dropped, matching suite2p's own behaviour.
    """
    real_key = _LEGACY_KEY_ALIASES.get(key, key)
    path = _SETTINGS_PATHS.get(real_key)
    if path is None:
        return
    node = settings
    for p in path:
        if p not in node:
            node[p] = {}
        node = node[p]
    node[real_key] = _coerce_to_default_type(value, node.get(real_key))


def get_setting(settings: dict, key: str, default=None):
    """Read ``settings`` at the nested location for ``key``."""
    real_key = _LEGACY_KEY_ALIASES.get(key, key)
    path = _SETTINGS_PATHS.get(real_key)
    if path is None:
        return default
    node = settings
    for p in path:
        if p not in node:
            return default
        node = node[p]
    return node.get(real_key, default)


def apply_settings_overrides(settings: dict, overrides: dict) -> None:
    """Bulk-apply a flat ``{name: value}`` dict to a nested settings.

    Supports the legacy flag aliases (``roidetect`` ->
    ``run.do_detection``, ``sparse_mode`` /
    ``anatomical_only`` -> ``detection.algorithm``). Unknown names
    are dropped silently.
    """
    for k, v in overrides.items():
        if k == 'roidetect':
            settings.setdefault('run', {})['do_detection'] = bool(v)
        elif k == 'spikedetect':
            settings.setdefault('run', {})['do_deconvolution'] = bool(v)
        elif k == 'anatomical_only' and v:
            settings.setdefault('detection', {})['algorithm'] = 'cellpose'
        elif k == 'sparse_mode':
            settings.setdefault('detection', {})['algorithm'] = (
                'sparsery' if v else 'sourcery'
            )
        else:
            set_setting(settings, k, v)


def apply_db_overrides(db: dict, overrides: dict) -> None:
    """Copy any ``_DB_KEYS`` entries from ``overrides`` into ``db``."""
    for k, v in overrides.items():
        if k in _DB_KEYS:
            db[k] = v
    for k in ('subfolders', 'file_list', 'fast_disk', 'ignore_flyback'):
        if db.get(k) in ([], '', ()):
            db[k] = None


def _ensure_s2p_logger(save_path=None):
    """Route suite2p 1.0's ``logging.getLogger('suite2p')`` output to
    the current ``sys.stderr`` (so Tab 3 picks it up via its
    ``contextlib.redirect_stderr`` capture) and tee a ``run.log`` file
    next to the suite2p output, mirroring suite2p's own
    ``run_s2p.logger_setup``.

    Why we don't just call ``logger_setup`` once
    --------------------------------------------
    Suite2p's helper installs a ``StreamHandler()`` that captures
    ``sys.stderr`` at construction time. Tab 3 redirects ``sys.stderr``
    to a fresh ``QueueWriter`` per run, so a one-shot setup binds the
    handler to a stale stream and the second run's log goes nowhere.
    Instead we maintain our own handler tagged with ``_calliope`` and
    rebind ``handler.stream`` on every call.
    """
    import logging
    import sys
    import pathlib

    s2p = logging.getLogger('suite2p')
    s2p.setLevel(logging.INFO)
    # Don't double-print via the root logger if anything else attaches
    # to it.
    s2p.propagate = False

    stream_h = next(
        (h for h in s2p.handlers
         if getattr(h, '_calliope', None) == 'stream'),
        None,
    )
    if stream_h is None:
        stream_h = logging.StreamHandler(sys.stderr)
        stream_h._calliope = 'stream'
        stream_h.setLevel(logging.INFO)
        stream_h.setFormatter(logging.Formatter("[s2p] %(message)s"))
        s2p.addHandler(stream_h)
    else:
        # Tab 3 swaps sys.stderr per run via contextlib.redirect_stderr;
        # rebind so this run's writer receives the log.
        stream_h.stream = sys.stderr

    if save_path is None:
        return
    save_dir = pathlib.Path(save_path)
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    log_file = save_dir / 'run.log'
    existing = next(
        (h for h in s2p.handlers
         if getattr(h, '_calliope', None) == 'file'),
        None,
    )
    if (existing is not None
            and getattr(existing, '_calliope_path', None) == str(log_file)):
        return
    if existing is not None:
        s2p.removeHandler(existing)
        existing.close()
    try:
        log_file.unlink()
    except FileNotFoundError:
        pass
    file_h = logging.FileHandler(log_file, mode='w')
    file_h._calliope = 'file'
    file_h._calliope_path = str(log_file)
    file_h.setLevel(logging.INFO)
    file_h.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    )
    s2p.addHandler(file_h)


def _is_cuda_oom(exc: BaseException) -> bool:
    """True if ``exc`` is a CUDA out-of-memory error.

    torch raises this as ``torch.cuda.OutOfMemoryError`` (subclass of
    ``RuntimeError``) but older torch versions raise bare
    ``RuntimeError`` with ``"out of memory"`` in the message. Cover
    both shapes.
    """
    try:
        import torch
    except ImportError:
        return False
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError) and \
            "out of memory" in str(exc).lower():
        return True
    return False


def _clear_cuda_arena() -> None:
    """Best-effort release of every GPU resource torch is willing to
    let go of.

    Called both between OOM retries (so a halved-batch retry sees a
    clean memory map instead of the same fragmentation) and between
    successive recordings (so recording N+1 doesn't inherit
    recording N's residue -- cuFFT plan workspaces and suite2p
    module-level tensors are the prime suspects).

    Covers both PyTorch and CuPy because CalLIOPE uses both in
    different tabs (suite2p / cellfilter use torch; lowpass dF/F and
    cross-correlation use CuPy) and they hold *separate* device memory
    pools. Clearing one leaves the other pinned -- which is exactly
    why VRAM appears to "never get cleared" after a cross-correlation
    run when the user then triggers suite2p detection.

    Steps, in order:

    1. ``gc.collect()`` -- drop cyclic Python references that may be
       keeping GPU tensors alive past their last named use.
    2. ``torch.cuda.empty_cache()`` -- return the torch allocator's
       cached free blocks to the driver.
    3. ``torch.cuda.synchronize()`` -- wait for in-flight kernels so
       subsequent memory measurements (and the next run's allocations)
       see a stable state.
    4. ``cufft_plan_cache.clear()`` per device -- release cuFFT plan
       workspaces, which are *not* covered by ``empty_cache`` and which
       suite2p's nonrigid phasecorr builds up across calls.
    5. ``torch.cuda.ipc_collect()`` -- best-effort IPC cleanup.
    6. ``cupy.get_default_memory_pool().free_all_blocks()`` and
       ``get_default_pinned_memory_pool().free_all_blocks()`` -- return
       CuPy's device + pinned-host pools to the driver.

    All steps are individually guarded; this function never raises.
    """
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                cache = torch.backends.cuda.cufft_plan_cache
                # cufft_plan_cache is indexable per-device; iterate to clear
                # workspaces on every CUDA device the process has touched.
                for i in range(torch.cuda.device_count()):
                    try:
                        cache[i].clear()
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass
    try:
        # CuPy's pool is independent of torch's allocator -- clearing one
        # doesn't touch the other. Skip silently if CuPy isn't installed
        # or the device isn't reachable. CuPy is imported via _cuda_import
        # (the single place the optional GPU dependency is handled).
        from ._cuda_import import import_cupy
        _cp = import_cupy()
        try:
            _cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        try:
            _cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
    except Exception:
        pass


def _invoke_run_s2p(db: dict, settings: dict):
    """Dispatch to suite2p.run_s2p with logger setup and patches in place.

    Wraps the call in :class:`utils.PeakMemoryMonitor` and feeds the
    observed peak back to :class:`utils.AdaptiveBatchSizer` so the next
    recording's batch_size converges on the target RAM fraction.

    CUDA OOM safety net: if registration blows the GPU, halve
    ``settings['registration']['batch_size']``, clear the CUDA arena,
    and retry. First OOM uses a gentle //2 halve (marginal miss).
    Subsequent OOMs use //4 (we're badly mis-estimated, accelerate
    convergence rather than burn retries inching down).

    Pre- and post-call ``_clear_cuda_arena()`` ensures recording N+1
    doesn't inherit recording N's GPU residue (cuFFT plans, stale
    suite2p tensors). Without this, VRAM creeps up across a queue
    until the 5th recording or so OOMs even with a small batch_size.
    """
    _ensure_s2p_logger(db.get('save_path0'))
    _patch_suite2p_estimate_spatial_scale()
    sizer = utils.get_adaptive_sizer()
    used_bs = get_setting(settings, 'batch_size')
    max_oom_retries = 4

    # Reclaim whatever the prior run left pinned before we start
    # estimating against the current free-VRAM picture.
    _clear_cuda_arena()

    for attempt in range(max_oom_retries + 1):
        mon = utils.PeakMemoryMonitor()
        mon.__enter__()
        try:
            result = suite2p.run_s2p(db=db, settings=settings)
        except BaseException as exc:
            mon.__exit__(type(exc), exc, exc.__traceback__)
            if _is_cuda_oom(exc) and attempt < max_oom_retries:
                # First OOM: gentle halve. After that: quartering --
                # halving alone wasn't enough, so converge faster.
                divisor = 2 if attempt == 0 else 4
                new_bs = max(64, used_bs // divisor)
                print(f"[adaptive] CUDA OOM at batch_size={used_bs} "
                      f"(attempt {attempt + 1}/{max_oom_retries + 1}); "
                      f"cutting to {new_bs} (/{divisor}) and retrying")
                set_setting(settings, 'batch_size', new_bs)
                # Record the OOM as a "100% GPU peak" data point so
                # the closed loop knows this batch_size was too big
                # even though we recover via retry. Use the just-
                # cut value as the batch_size we'll actually run
                # at on the retry.
                sizer.update_from_peak(
                    cpu_peak=mon.cpu_peak_fraction,
                    gpu_peak=1.0,
                    batch_size=new_bs)
                used_bs = new_bs
                _clear_cuda_arena()
                continue
            # Non-OOM or out of retries: record what we saw and
            # bubble up.
            sizer.update_from_peak(
                cpu_peak=mon.cpu_peak_fraction,
                gpu_peak=mon.gpu_peak_fraction,
                batch_size=used_bs)
            print(f"[adaptive] suite2p run_s2p FAILED: "
                  f"cpu peak={mon.cpu_peak_fraction:.1%} "
                  f"gpu peak={mon.gpu_peak_fraction:.1%} "
                  f"batch_size_used={used_bs}"
                  + (f" (after {attempt} OOM retries)"
                     if attempt > 0 else ""))
            # Still clean up so the next recording in the queue
            # (if any) starts fresh.
            _clear_cuda_arena()
            raise
        # Success path.
        mon.__exit__(None, None, None)
        sizer.update_from_peak(
            cpu_peak=mon.cpu_peak_fraction,
            gpu_peak=mon.gpu_peak_fraction,
            batch_size=used_bs)
        print(f"[adaptive] suite2p run_s2p: "
              f"cpu peak={mon.cpu_peak_fraction:.1%} "
              f"gpu peak={mon.gpu_peak_fraction:.1%} "
              f"batch_size_used={used_bs}"
              + (f" (after {attempt} OOM retries)"
                 if attempt > 0 else ""))
        # Release this run's GPU residue before the next recording
        # in the queue starts. The closed-loop sizer's next-recording
        # estimate is more honest when peak measurements reflect
        # actual working set rather than accumulated leak.
        _clear_cuda_arena()
        return result


def _invoke_run_plane(db: dict, settings: dict):
    """Dispatch to suite2p.run_plane with logger setup and patches in place.

    Same peak-RAM monitor wrapping as :func:`_invoke_run_s2p` but the
    GPU peak does **not** get fed back to the adaptive sizer.
    ``run_plane`` skips registration (the only batch_size-sensitive GPU
    stage in suite2p), so its GPU footprint is essentially a fixed
    cost regardless of ``batch_size``. Recording the low detection-only
    peak as if it were a function of the registration ``batch_size``
    wipes out the high registration peak that ``_invoke_run_s2p`` just
    learned -- the closed loop then thinks GPU is barely used and
    happily scales ``batch_size`` up on the next recording. That's the
    bug behind the climbing-then-OOM pattern across queued recordings.

    CPU peak is still reported because detection's CPU work IS a
    meaningful signal for next-recording sizing.
    """
    _ensure_s2p_logger(db.get('save_path0'))
    _patch_suite2p_estimate_spatial_scale()
    sizer = utils.get_adaptive_sizer()
    used_bs = get_setting(settings, 'batch_size')
    _clear_cuda_arena()
    with utils.PeakMemoryMonitor() as mon:
        try:
            return suite2p.run_plane(db, settings)
        finally:
            # gpu_peak deliberately omitted -- see docstring.
            sizer.update_from_peak(
                cpu_peak=mon.cpu_peak_fraction,
                batch_size=used_bs)
            print(f"[adaptive] suite2p run_plane: "
                  f"cpu peak={mon.cpu_peak_fraction:.1%} "
                  f"gpu peak={mon.gpu_peak_fraction:.1%} "
                  f"(gpu peak not fed back: run_plane is "
                  f"batch_size-insensitive) "
                  f"batch_size_used={used_bs}")
            # Release this run's GPU residue before the next call
            # so VRAM doesn't creep up across queued recordings.
            _clear_cuda_arena()


# ============================================================================
# ROI hard cap (retired)
# ============================================================================
# CalLIOPE used to abort sparsery mid-pass by monkey-patching ``print`` in
# ``suite2p.detection.sparsedetect`` and watching for "<n> ROIs" progress
# lines. suite2p 1.0 reports progress through ``logging`` instead (and only
# every 500 ROIs), so that hook never saw a line and the cap was inert. The
# real bound on a sparsery pass is ``detection.sparsery_settings.max_ROIs``
# (10000 in ``calliope_settings``): sparsery loops ``range(max_ROIs)``.
# ``hard_cap`` is still accepted by :func:`run_one_pass` for API
# compatibility; :func:`hard_cap_note` explains what it does (nothing).


def hard_cap_note(hard_cap, settings: dict) -> Optional[str]:
    """Return a one-line note when a caller passes a ``hard_cap`` that
    would have been stricter than sparsery's own ``max_ROIs`` bound, or
    ``None`` when there is nothing to say.

    The cap is not enforced (see the section comment above); this keeps
    a user who lowered it from assuming it still aborts a noisy pass.
    """
    try:
        cap = int(hard_cap or 0)
    except (TypeError, ValueError):
        return None
    if cap <= 0:
        return None
    max_rois = (settings.get('detection', {})
                .get('sparsery_settings', {}).get('max_ROIs'))
    if max_rois is None or cap >= int(max_rois):
        return None
    return (f"[warn] hard_cap={cap} is not enforced with suite2p 1.0; "
            f"sparsery is bounded by sparsery_settings.max_ROIs={int(max_rois)} "
            f"(edit it in 'Edit suite2p settings...').")


# ----------------------------------------------------------------------------
# suite2p 1.0 estimate_spatial_scale shim
# ----------------------------------------------------------------------------
# In suite2p 1.0.0.1, ``sparsedetect.estimate_spatial_scale`` calls
# ``scipy.stats.mode(..., keepdims=True)``, which returns a 1-element ndarray
# instead of a scalar. That propagates into ``spatscale_pix = 3 * 2**scale``
# (now also an ndarray) and finally ``int(spatscale_pix * 1.5 // 2 * 2)``,
# which throws ``TypeError: only 0-dimensional arrays can be converted to
# Python scalars``. Triggered whenever ``settings.detection.sparsery_settings.
# spatial_scale == 0`` (auto-estimate).
#
# Wrap the upstream function so its return is coerced to a Python int. Idem-
# potent (only patches once). The wrapper keeps a reference to the original
# as ``_calliope_orig`` for debugging; nothing restores it.

def _patch_suite2p_estimate_spatial_scale() -> None:
    """Coerce ``estimate_spatial_scale`` return to a Python int.

    Necessary because suite2p 1.0.0.1 + scipy >= 1.11 returns a (1,)
    ndarray from ``mode(..., keepdims=True)`` and downstream code does
    ``int(spatscale_pix * 1.5 // 2 * 2)`` which fails on non-scalar arrays.
    """
    import suite2p.detection.sparsedetect as _sd
    if getattr(_sd.estimate_spatial_scale, '_calliope_patched', False):
        return
    _orig = _sd.estimate_spatial_scale

    def _wrapped(I):
        result = _orig(I)
        # Return shape may be a Python int, a 0-d ndarray, or a (1,) ndarray
        # depending on suite2p version + scipy version. ``np.asarray(...).
        # item()`` handles all three.
        try:
            return int(np.asarray(result).item())
        except (TypeError, ValueError):
            # Older suite2p that returned a tuple-of-(im, count) shouldn't
            # land here, but if it does, pass through unchanged.
            return result

    _wrapped._calliope_patched = True
    _wrapped._calliope_orig = _orig
    _sd.estimate_spatial_scale = _wrapped


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class Suite2pPipelineConfig:
    """Inputs for the suite2p invocation helpers in this module.

    Consumers:

    * ``load_base_settings`` reads paths, ``tau_override`` /
      ``fs_override``, the popout override dict, and the legacy
      ``path_to_ops`` back-compat file.
    * ``_get_or_create_shared_registration`` reads ``tiff_folder`` and
      ``save_folder``.
    * ``use_cache`` is not read by anything: :func:`run_one_pass` takes
      its own ``use_cache`` argument (the only caller passes False).
    """

    # ---- Required paths ----
    tiff_folder: str = ""                         # folder containing TIFFs
    save_folder: str = ""                         # where per-pass output lives
    # Optional legacy override .npy. Either a flat pre-1.0 ops dict or a
    # nested 1.0 settings dict; ``load_base_settings`` detects and merges
    # appropriately. Leave None to use the in-source CALLIOPE_BASE_SETTINGS.
    path_to_ops: Optional[str] = None

    # ---- Per-session settings overrides (from Tab 3 popout) ----
    # Nested suite2p 1.0 settings dict. Deep-merged on top of the in-source
    # defaults from ``calliope.core.calliope_settings.build_base_settings``
    # by ``load_base_settings``. Tab 3's "Edit suite2p settings..." popout
    # constructs this from the user's edits and stuffs it on the cfg.
    settings_override: Optional[dict] = None

    # ---- Per-recording tau (GCaMP-variant decay constant in seconds) ----
    # Tab 3's GCaMP-variant dropdown resolves to a scalar and passes it
    # in here. ``None`` falls back to whatever tau is already in the base
    # settings dict from ``calliope.core.calliope_settings``.
    tau_override: Optional[float] = None

    # ---- Per-recording fs (acquisition frame rate, Hz) ----
    # Tab 3's "FPS override" flows in here so suite2p's deconvolution / spike
    # timing run at the user's true rate. ``None`` (or <= 0) falls back to the
    # rig-specific ``fs`` in the base settings, and ``load_base_settings``
    # warns that the baked-in fallback is being used.
    fs_override: Optional[float] = None

    # ---- Caching ----
    # Currently unused (kept for API compatibility). Per-pass caching is
    # controlled by ``run_one_pass(use_cache=...)``, and
    # ``sparse_plus_cellpose.run`` passes False there, so every pass reruns.
    use_cache: bool = True

    # ---- Misc ----
    verbose: bool = True



# ============================================================================
# Ops loading / preparation
# ============================================================================

# Top-level keys that distinguish a suite2p 1.0 nested settings dict from a
# legacy flat-ops dict. If any of these appear at the top level *and* their
# value is itself a dict, the file is nested.
_NESTED_SETTINGS_TOP_KEYS = frozenset((
    'run', 'io', 'registration', 'detection',
    'classification', 'extraction', 'dcnv_preprocess',
))


def _looks_like_nested_settings(loaded: dict) -> bool:
    """Return True if ``loaded`` is a suite2p 1.0 nested settings dict.

    Heuristic: at least one of the canonical sub-system keys
    (``run``, ``detection``, ``registration``, ...) must be present
    *as a dict*. A legacy flat-ops file has these keys absent (or, in
    the rare case ``detection`` was a scalar, not a dict).
    """
    if not isinstance(loaded, dict):
        return False
    return any(
        isinstance(loaded.get(k), dict)
        for k in _NESTED_SETTINGS_TOP_KEYS
    )


def _deep_merge(dst: dict, src: dict) -> None:
    """In-place deep-merge ``src`` into ``dst``.

    Keys in ``src`` overwrite ``dst``. Nested dicts are merged
    recursively; leaves are replaced wholesale (no list-append etc.).
    """
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v


# Settings the sparsery + cellpose pipeline needs regardless of what the
# popout says: sparsery detection, no ROI overlap at extraction, and an
# auto spatial scale for the base settings (the sparsery pass overlays
# Tab 3's own ``spatial_scale``). Values are the nested settings leaves.
_PIPELINE_PINS: tuple = (
    (('detection', 'algorithm'), 'sparsery'),
    (('extraction', 'allow_overlap'), False),
    (('detection', 'sparsery_settings', 'spatial_scale'), 0),
)


def _apply_pipeline_pins(settings: dict) -> list:
    """Force the pipeline-required settings in place and return one
    warning line per value that a popout / legacy-file edit had set to
    something else (those edits are discarded, so say so).
    """
    msgs = []
    for path, value in _PIPELINE_PINS:
        node = settings
        for p in path[:-1]:
            node = node.setdefault(p, {})
        old = node.get(path[-1], value)
        if old != value:
            msgs.append(
                f"[settings] WARNING: {'.'.join(path)}={old!r} ignored; "
                f"the sparsery+cellpose pipeline requires {value!r}"
                + (" (set Tab 3's spatial_scale param instead)"
                   if path[-1] == 'spatial_scale' else ""))
        node[path[-1]] = value
    return msgs


def load_base_settings(config: Suite2pPipelineConfig):
    """Build a suite2p 1.0 ``(db, settings)`` pair tailored to the recording.

    Base settings come from :mod:`calliope.core.calliope_settings` (the
    in-source hardcoded dict that replaced the legacy
    ``updated_settings.npy``). When the user has tweaked the popout
    "Edit suite2p settings..." dialog in Tab 3, ``config.settings_override``
    carries those tweaks and gets deep-merged on top.

    For backward-compat, ``config.path_to_ops`` still works: if set, it's
    treated as a flat legacy ops dict (pre-1.0 suite2p) or an already-
    nested settings dict, and its values overlay the hardcoded base
    (before the popout edits, which win). No in-repo caller sets it; it
    is reachable only through the headless ``run_detection`` API. New
    code should prefer the in-source dict + popout edits.

    The pipeline then overlays per-recording dynamics:

    * **tau** : the GCaMP-variant decay constant. Taken from
      ``config.tau_override`` when set (Tab 3's GCaMP-variant picker
      supplies it); otherwise the base settings' default tau is kept.
    * **batch_size** : picked by ``utils.get_adaptive_sizer().pick()``
      -- frame-size aware initial estimate for the first recording in
      a queue, closed-loop scaling against the previous run's observed
      peak RAM thereafter. Target fraction defaults to
      ``utils.RAM_TARGET_FRACTION`` (0.80).
    * **algorithm / allow_overlap / spatial_scale** : pinned by
      :func:`_apply_pipeline_pins` (sparsery, no overlap, 0 = auto) on
      top of any popout edit, with a warning when an edit is discarded.
      The sparsery pass then applies Tab 3's ``spatial_scale``
      PARAM_SPEC value, so that (not the pin) is what detection uses.
      The broken ``estimate_spatial_scale`` ndarray bug is patched at
      ``_invoke_run_*`` dispatch time via
      :func:`_patch_suite2p_estimate_spatial_scale`.
    * **nbins** (legacy ``nbinned``) : capped via
      ``utils.change_nbinned_according_to_free_ram`` so the sparsery
      peak intermediate fits in RAM.

    Returns
    -------
    (db, settings) : tuple[dict, dict]
        Suite2p 1.0 nested config pair. ``db`` carries pipeline-input
        keys (``data_path`` etc.); ``settings`` carries everything
        else.
    """
    from . import calliope_settings as _cs

    # --- Step 0: seed from the in-source calliope base settings ---
    db = _cs.build_base_db()
    settings = _cs.build_base_settings()
    db['nchannels'] = 1
    db['nplanes'] = 1

    # batch_size the user set explicitly (legacy ops file or popout edit);
    # None means auto-pick it from RAM below.
    user_bs = None

    # --- Step 1: optional legacy override file (back-compat) ---
    # Applied BEFORE the popout edits so an explicit per-session edit
    # always wins over a saved file.
    if config.path_to_ops is not None and os.path.exists(config.path_to_ops):
        if config.verbose:
            print(f"Loading base ops from {config.path_to_ops}")
        loaded = np.load(config.path_to_ops, allow_pickle=True).item()
        # The on-disk file might be either:
        #   (a) a legacy flat ops dict (pre-1.0 suite2p, e.g.
        #       suite2p_2p_ops_240621.npy) -- treat as flat overrides
        #       and route each known key to its nested location;
        #   (b) an already-nested suite2p 1.0 settings dict (legacy
        #       updated_settings.npy) -- deep-merge directly.
        if _looks_like_nested_settings(loaded):
            _deep_merge(settings, loaded)
            user_bs = get_setting(loaded, 'batch_size')
        else:
            apply_db_overrides(db, loaded)
            apply_settings_overrides(settings, loaded)
            user_bs = loaded.get('batch_size')

    # --- Step 2: optional Tab 3 popout overrides (per-session edits) ---
    settings_override = getattr(config, 'settings_override', None)
    if settings_override:
        _deep_merge(settings, settings_override)
        user_bs = get_setting(settings_override, 'batch_size', user_bs)

    # --- Pipeline-required settings, applied unconditionally.
    # NOTE: preclassify is intentionally NOT forced here -- it is a
    # user-facing knob (Tab 3 PARAM_SPEC, default 0.0/off) and whatever
    # the user / popout / base settings supply is respected. preclassify
    # > 0 culls speckle ROIs in low-threshold passes, so users who see
    # speckle should raise it.
    for _msg in _apply_pipeline_pins(settings):
        if config.verbose:
            print(_msg)

    # --- Sample-specific tau ---
    # If the caller (Tab 3's GCaMP-variant picker) supplied a tau,
    # apply it; otherwise keep whatever tau the base settings carry.
    if config.tau_override is not None:
        settings['tau'] = float(config.tau_override)
        if config.verbose:
            print(f"Set tau={settings['tau']} from GCaMP-variant picker")

    # --- Sample-specific fs (acquisition frame rate, Hz) ---
    # Apply the user's FPS override so suite2p's deconvolution / spike timing
    # match the real acquisition rate. With no override, keep the base-settings
    # fs but warn that it is a rig-specific fallback -- silently running another
    # scope at this rate would mis-scale tau-to-decay and spike timing.
    if config.fs_override is not None and float(config.fs_override) > 0:
        settings['fs'] = float(config.fs_override)
        if config.verbose:
            print(f"Set fs={settings['fs']} Hz from the FPS override")
    elif config.verbose:
        print(f"[fps] WARNING: no frame rate provided; suite2p using the "
              f"default fs={settings.get('fs')} Hz -- verify this matches "
              f"your acquisition (set Tab 3's 'FPS override').")

    # --- Dynamic batch size (frame-size aware + closed-loop in batch mode) ---
    # First recording in a queue: frame-size-aware initial estimate.
    # Recordings 2..N: scaled by the previous run's observed peak RAM
    # so we converge on ``utils.RAM_TARGET_FRACTION``. Single-shot Tab 3
    # calls just get the initial estimate every time (no feedback loop
    # because there's no recording 2 to apply it to). A batch_size the user
    # set explicitly always wins.
    if user_bs:
        set_setting(settings, 'batch_size', int(user_bs))
        print(f"[batch_size] using user-set batch_size={int(user_bs)} "
              f"(auto-pick skipped)")
    else:
        set_setting(settings, 'batch_size',
                    utils.get_adaptive_sizer().pick(config.tiff_folder))

    # --- nbins (legacy nbinned) capped to RAM budget ---
    safe_nbinned = utils.change_nbinned_according_to_free_ram(config.tiff_folder)
    current_nbinned = get_setting(settings, 'nbins', 0) or 0
    if current_nbinned <= 0:
        if config.verbose:
            print(f"Setting nbins = {safe_nbinned} (auto, based on available RAM)")
        set_setting(settings, 'nbins', safe_nbinned)
    elif current_nbinned > safe_nbinned:
        if config.verbose:
            print(f"Lowering nbins {current_nbinned} -> {safe_nbinned} to fit available RAM")
        set_setting(settings, 'nbins', safe_nbinned)

    # --- Tiny-FOV guard: disable non-rigid registration when the frame
    # is smaller than the non-rigid block. Suite2p builds its block grid
    # as ceil(1.5 * L / block_size); when a frame dimension is smaller
    # than its block_size the grid degenerates to a single block, and
    # nonrigid.transform_data's F.interpolate of that 1x1 shift field
    # collapses to a 0-sized output -- crashing registration with
    # "Input and output sizes should be greater than 0" (e.g. a 60x80
    # demo movie against the default [128, 128] block). Non-rigid warping
    # is meaningless on a sub-block FOV anyway, so fall back to rigid-only.
    if get_setting(settings, 'nonrigid', False):
        frame_hw = utils._peek_tiff_frame_shape(config.tiff_folder)
        block_size = get_setting(settings, 'block_size') or [128, 128]
        if (frame_hw is not None and len(block_size) >= 2
                and (frame_hw[0] < block_size[0] or frame_hw[1] < block_size[1])):
            set_setting(settings, 'nonrigid', False)
            if config.verbose:
                print(f"[nonrigid] frame {frame_hw[0]}x{frame_hw[1]} is smaller "
                      f"than block_size {block_size[0]}x{block_size[1]}; "
                      f"disabling non-rigid registration (rigid-only)")

    if config.verbose:
        summary = (
            f"algorithm={settings['detection'].get('algorithm', '?')} "
            f"spatial_scale={get_setting(settings, 'spatial_scale')} "
            f"preclassify={get_setting(settings, 'preclassify')} "
            f"highpass_time={get_setting(settings, 'highpass_time')} "
            f"smooth_sigma={get_setting(settings, 'smooth_sigma')} "
            f"tau={settings.get('tau')} fs={settings.get('fs')} "
            f"nbins={get_setting(settings, 'nbins')} "
            f"batch_size={get_setting(settings, 'batch_size')}"
        )
        print(f"  effective settings: {summary}")

    return db, settings


# ============================================================================
# ROI pixel mask
# ============================================================================

def build_roi_pixel_mask(stat, Ly: int, Lx: int) -> np.ndarray:
    """Binary ``(Ly, Lx)`` mask of all pixels belonging to any ROI in
    ``stat``.

    Used as a deduplication tool by ``filter_non_overlapping_cellpose``
    in ``sparse_plus_cellpose``: any Cellpose ROI whose footprint
    overlaps too much with an existing Sparsery ROI is rejected.

    ``stat`` is Suite2p's per-ROI dict list; each entry exposes
    ``ypix`` / ``xpix`` arrays.
    """
    mask = np.zeros((Ly, Lx), dtype=bool)
    for s in stat:
        ypix = np.asarray(s['ypix'])
        xpix = np.asarray(s['xpix'])
        valid = (ypix >= 0) & (ypix < Ly) & (xpix >= 0) & (xpix < Lx)
        mask[ypix[valid], xpix[valid]] = True
    return mask



# ============================================================================
# Single Suite2p pass wrapper
# ============================================================================

# Per-pass cache. NOTE: currently disabled -- the only caller
# (``sparse_plus_cellpose.run``) passes ``run_one_pass(use_cache=False)``,
# so ``_load_cached_pass`` never runs in the shipped pipeline. Kept so a
# headless caller can opt in. (``sparse_mode`` has no ``_SETTINGS_PATHS``
# entry, so its comparison is always None == None.)
#
# Keys whose values determine whether a cached pass is reusable. RAM-varying
# keys like nbinned and batch_size are deliberately excluded — they don't
# materially change which ROIs get detected.
# NOTE: ``nchannels``/``nplanes`` are db-only keys (pinned to 1 by
# load_base_settings) -- they never live in ``settings``, so get_setting()
# returns None for them while the cached on-disk view carries 1, producing a
# permanent false mismatch that defeated the cache entirely. They are excluded
# here. ``high_pass`` only compares correctly because utils._FLAT_FROM_SETTINGS
# now exposes it in the cached view (see that table).
_CACHE_COMPARE_KEYS = (
    'threshold_scaling', 'max_iterations', 'spatial_scale', 'sparse_mode',
    'high_pass', 'smooth_sigma', 'preclassify', 'allow_overlap', 'tau',
    'max_overlap', 'fs',
)


def _load_cached_pass(save_dir: Path, expected_settings: dict,
                      verbose: bool = True):
    """If ``save_dir`` already contains a completed suite2p run whose
    cached settings match ``expected_settings`` on detection-relevant
    keys, return ``(stat, cached_view, plane0)``. Otherwise return
    None.

    ``cached_view`` is a flat dict synthesized from the on-disk
    db.npy / settings.npy / reg_outputs / detect_outputs (or the
    legacy ops.npy when present) -- the same shape that
    ``utils.load_plane_view`` returns, so callers can read familiar
    keys like ``Ly`` / ``meanImg`` from it.
    """
    plane0 = Path(save_dir) / 'suite2p' / 'plane0'
    stat_path = plane0 / 'stat.npy'
    if not stat_path.exists():
        return None

    cached_view = utils.load_plane_view(plane0)
    if not cached_view:
        if verbose:
            print(f"  > cache miss at {plane0}: no settings/ops on disk")
        return None

    mismatches = []
    for k in _CACHE_COMPARE_KEYS:
        exp = get_setting(expected_settings, k)
        if exp is None:
            exp = expected_settings.get(k)
        cached = cached_view.get(k)
        if exp != cached:
            mismatches.append((k, cached, exp))

    if mismatches:
        if verbose:
            diffs = ', '.join(f"{k}: cached={c!r} vs expected={e!r}"
                              for k, c, e in mismatches)
            print(f"  > cache miss at {Path(save_dir).name}: {diffs}")
        return None

    try:
        stat = list(np.load(stat_path, allow_pickle=True))
    except Exception as e:
        if verbose:
            print(f"  > cache miss at {plane0}: could not load stat.npy ({e})")
        return None

    if verbose:
        print(f"  > reusing cached pass {Path(save_dir).name} ({len(stat)} ROIs)")
    return stat, cached_view, plane0


def _link_or_copy(src: Path, dst: Path):
    """Hardlink src -> dst, falling back to a real copy if the OS
    refuses (cross-device, missing FS support, no permissions, etc.).

    Why hardlink: registered movie files (``data.bin``) are huge (8+
    GiB for a 10-min recording). Copying them per detection pass
    burns time and disk; a hardlink is one inode reference -- no
    extra bytes. ``shutil.copy2`` is the slow safety net.
    """
    if dst.exists():
        return
    try:
        os.link(str(src), str(dst))
    except (OSError, NotImplementedError):
        shutil.copy2(str(src), str(dst))


def _get_or_create_shared_registration(config: 'Suite2pPipelineConfig',
                                       db: dict, settings: dict) -> Path:
    """Ensure a single canonical registered binary exists at
    ``{save_folder}/_shared_reg/suite2p/plane0/`` and return that
    plane0 path.

    Why this exists
    ---------------
    Suite2p's motion correction (registration) is by far the most
    expensive step -- minutes per recording. ``sparse_plus_cellpose``
    runs *detection* more than once against the same registered movie
    (the sparsery pass, then the cellpose pass(es)), and a re-detect of
    the same recording can reuse it too (``keep_registration_cache``).
    Re-registering each time is wasteful, so this helper:

    1. Checks for an existing ``_shared_reg/suite2p/plane0/data.bin``.
    2. If present, returns its plane0 path immediately.
    3. Otherwise runs ``suite2p.run_s2p`` once with
       ``settings.run.do_detection=False`` (registration only, no
       detection) to produce the binary.

    Subsequent detection passes get the binary via ``_link_or_copy``
    -- one hardlink per pass folder, no copies.
    """
    from . import recording_input
    changed = recording_input.changed_since_import(config.tiff_folder)
    if changed:
        raise ValueError(
            f"{', '.join(changed)} changed since the import checked it, or "
            f"was not checked by it. Import the recording again in Tab 1 "
            f"before running detection.")
    save_root = Path(config.save_folder)
    shared_dir = save_root / '_shared_reg'
    shared_plane0 = shared_dir / 'suite2p' / 'plane0'

    # The legacy ops.npy is still written by suite2p when
    # settings.io.save_ops_orig=True (the default), so we still gate
    # on its presence as the "registration ran to completion" marker.
    # The import that was registered (its sidecar), so a cache made from an
    # earlier import into the same folder is never reused.
    from . import recording_input
    marker = shared_dir / 'calliope_input.json'
    try:
        # Also the size and modification time of every file read, so new
        # pixels at the same path (or in a 1.0.x folder) are noticed.
        stamp = [[str(p), *recording_input.stat_of(p)]
                 for p in recording_input.resolve(config.tiff_folder).files]
    except (OSError, ValueError):
        stamp = None                      # registration below reports it
    this_input = json.dumps({"sidecar": recording_input.read_sidecar(
        config.tiff_folder), "files": stamp}, sort_keys=True)
    if ((shared_plane0 / 'data.bin').exists()
            and (shared_plane0 / 'ops.npy').exists()
            and marker.is_file() and marker.read_text() == this_input):
        if config.verbose:
            print(f"  > reusing shared registration at {shared_plane0}")
        return shared_plane0

    # A previous attempt may have crashed mid-write, leaving a
    # ``plane0/`` with db.npy / settings.npy but no usable data.bin.
    # Suite2p 1.0's ``_find_existing_binaries`` would then match on the
    # partial folder and skip the binary-conversion step entirely,
    # silently reusing whatever stale settings.npy was on disk. Wipe
    # the directory so register-only starts clean.
    if shared_dir.exists():
        if config.verbose:
            print(f"  > clearing partial shared registration at {shared_dir}")
        shutil.rmtree(shared_dir, ignore_errors=True)

    if config.verbose:
        print(f"  > no shared registration yet; running suite2p register-only "
              f"into {shared_dir}")

    # Read exactly the recording's own files, in import order: the originals,
    # or the shifted TIFFs of a 1.0.x folder (see recording_input.resolve).
    source = recording_input.resolve(config.tiff_folder)
    if config.verbose:
        print('  > reading ' + ', '.join(str(p) for p in source.files))
    reg_db = dict(db)
    reg_db['data_path'] = [config.tiff_folder]
    reg_db.update(source.suite2p_db())
    reg_db['save_path0'] = str(shared_dir)
    reg_db['save_folder'] = 'suite2p'

    reg_settings = _deep_copy_settings(settings)
    reg_settings.setdefault('run', {})['do_detection'] = False

    _invoke_run_s2p(reg_db, reg_settings)

    if not (shared_plane0 / 'data.bin').exists():
        raise RuntimeError(
            f"shared registration completed but data.bin was not written to "
            f"{shared_plane0}. Check suite2p output for errors."
        )
    got = int(utils.load_plane_view(shared_plane0).get('nframes') or 0)
    if source.n_frames and got != source.n_frames:
        shutil.rmtree(shared_dir, ignore_errors=True)
        raise RuntimeError(
            f"suite2p read {got} frames but the import counted "
            f"{source.n_frames}. The file changed, or suite2p cannot read "
            f"this layout; import the recording again in Tab 1 with 'Copy "
            f"the original first' on.")
    marker.write_text(this_input)
    return shared_plane0


def _deep_copy_settings(settings: dict) -> dict:
    """Deep-copy a settings dict so mutating the copy never bleeds back
    into the original (including nested dicts AND list values like
    ``block_size`` -- the previous hand-rolled version shallow-copied
    non-dict values, leaving lists shared by reference).
    """
    return copy.deepcopy(settings)


def run_one_pass(tiff_folder: str, save_dir: Path,
                 db: dict, settings: dict,
                 verbose: bool = True, use_cache: bool = True,
                 shared_plane0: Optional[Path] = None,
                 hard_cap: int = 0):
    """Run Suite2p once with the given ``(db, settings)`` and return
    its detection output.

    Steps
    -----
    1. (Optional) compare ``settings`` with any cached settings.npy
       already in ``save_dir``; reuse the cached ``stat.npy`` if the
       detection-controlling keys all match.
    2. If a ``shared_plane0`` was passed (the shared-registration
       cache), hardlink its ``data.bin`` into ``save_dir`` and call
       ``suite2p.run_plane`` (which skips registration entirely).
    3. Otherwise dispatch to ``suite2p.run_s2p`` for the full
       TIFF -> binary -> registration -> detection -> extraction flow.

    ``hard_cap`` is accepted for API compatibility but not enforced (see
    :func:`hard_cap_note`); sparsery stops at
    ``detection.sparsery_settings.max_ROIs``.

    Returns
    -------
    stat : list[dict]
        The per-ROI detection output.
    view : dict
        A ``utils.load_plane_view``-shaped flat dict of the run's
        on-disk db / settings / reg / detect outputs (so callers can
        still read ``view['Ly']`` / ``view['meanImg']``).
    plane0 : Path
        ``<save_dir>/suite2p/plane0``.
    """
    db = dict(db)
    db['save_path0'] = str(save_dir)
    db['save_folder'] = 'suite2p'

    if use_cache:
        cached = _load_cached_pass(save_dir, settings, verbose=verbose)
        if cached is not None:
            return cached

    plane0 = Path(save_dir) / 'suite2p' / 'plane0'

    # --- Registration-reuse path ---------------------------------------
    if shared_plane0 is not None:
        plane0.mkdir(parents=True, exist_ok=True)
        # Hardlink the registered binary; data.bin is read-only downstream.
        _link_or_copy(Path(shared_plane0) / 'data.bin', plane0 / 'data.bin')

        # Pull the shared registration's runtime fields onto our db so
        # run_plane sees the right Ly/Lx/nframes/etc. We start from the
        # caller's db (has nchannels, nplanes, save_path0, ...), then
        # layer the cached registration outputs on top.
        shared_view = utils.load_plane_view(shared_plane0)
        plane_db = dict(db)
        for k in ('Ly', 'Lx', 'nframes', 'nchannels'):
            if k in shared_view:
                plane_db[k] = shared_view[k]
        # data_path needs to be a non-empty list -- run_plane indexes it
        # at [0] for the bad_frames.npy lookup. Prefer the value the
        # shared register-only run wrote to its db.npy; fall back to
        # the caller-supplied tiff_folder.
        shared_data_path = shared_view.get('data_path')
        if isinstance(shared_data_path, (list, tuple)) and shared_data_path:
            plane_db['data_path'] = list(shared_data_path)
        else:
            plane_db['data_path'] = [str(tiff_folder)]
        plane_db['save_path0'] = str(save_dir)
        plane_db['save_folder'] = 'suite2p'
        plane_db['save_path'] = str(plane0)
        plane_db['reg_file'] = str(plane0 / 'data.bin')
        # raw_file from the shared register-only run points at the
        # _shared_reg folder; we only hardlinked data.bin. Force
        # keep_movie_raw=False so suite2p's raw-file existence check
        # doesn't blow up on the missing path.
        plane_db.pop('raw_file', None)
        plane_db.pop('raw_file_chan2', None)
        plane_db['keep_movie_raw'] = False

        # Ensure we're actually doing detection on this plane.
        plane_settings = _deep_copy_settings(settings)
        plane_settings.setdefault('run', {})['do_registration'] = False
        plane_settings['run'].setdefault('do_detection', True)

        if verbose:
            print(f"  > running suite2p detection-only (shared registration): "
                  f"threshold_scaling={get_setting(plane_settings, 'threshold_scaling')}  "
                  f"spatial_scale={get_setting(plane_settings, 'spatial_scale')}  "
                  f"max_iterations={get_setting(plane_settings, 'max_iterations')}")

        _note = hard_cap_note(hard_cap, plane_settings)
        if verbose and _note:
            print(f"  > {_note}")
        try:
            _invoke_run_plane(plane_db, plane_settings)
        except ValueError as e:
            if 'no ROIs' in str(e) or 'ROIs were found' in str(e):
                if verbose:
                    print("  > suite2p found 0 ROIs for these params; "
                          "returning empty pass")
                try:
                    plane0.mkdir(parents=True, exist_ok=True)
                    np.save(plane0 / 'stat.npy',
                            np.array([], dtype=object), allow_pickle=True)
                except Exception:
                    pass
                return [], utils.load_plane_view(plane0), plane0
            raise

        stat = list(np.load(plane0 / 'stat.npy', allow_pickle=True))
        return stat, utils.load_plane_view(plane0), plane0

    # --- Full run_s2p path (registers + detects) -----------------------
    full_db = dict(db)
    full_db['data_path'] = [tiff_folder]
    from . import recording_input
    full_db.update(recording_input.resolve(tiff_folder).suite2p_db())

    if verbose:
        print(f"  > running suite2p: "
              f"threshold_scaling={get_setting(settings, 'threshold_scaling')}  "
              f"max_iterations={get_setting(settings, 'max_iterations')}")

    _note = hard_cap_note(hard_cap, settings)
    if verbose and _note:
        print(f"  > {_note}")
    try:
        _invoke_run_s2p(full_db, settings)
    except ValueError as e:
        if 'no ROIs' in str(e) or 'ROIs were found' in str(e):
            if verbose:
                print(f"  > suite2p found 0 ROIs for these params; "
                      f"returning empty pass")
            try:
                plane0.mkdir(parents=True, exist_ok=True)
                np.save(plane0 / 'stat.npy',
                        np.array([], dtype=object), allow_pickle=True)
            except Exception:
                pass
            return [], utils.load_plane_view(plane0), plane0
        raise

    stat = list(np.load(plane0 / 'stat.npy', allow_pickle=True))
    return stat, utils.load_plane_view(plane0), plane0


# ============================================================================
# Cellpose pass (segments the mean image; output unioned with sparsery)
# ============================================================================
# Cellpose is optional. If it's not installed, ``run_cellpose_pass`` raises
# at call time with a clear message. The sentinels are checked at import
# time so we can fail fast on a misconfigured environment.

try:
    from cellpose import models as _cp_models  # type: ignore
    _CELLPOSE_AVAILABLE = True
    _CELLPOSE_IMPORT_ERROR = None
except Exception as _e:                                              # pragma: no cover
    _cp_models = None
    _CELLPOSE_AVAILABLE = False
    _CELLPOSE_IMPORT_ERROR = repr(_e)


def cellpose_sam_available() -> bool:
    """True iff the installed cellpose version exposes the unified
    Cellpose-SAM model (cellpose >= 4.0).

    Used by callers that want to opt into the Tier 2 #13 second-pass
    detector seeded by the correlation image. Returns False on cellpose
    3.x (the SAM model wasn't published until 4.0) and on environments
    where cellpose isn't installed at all -- the caller is expected to
    skip the SAM pass with a clear log message in either case.

    Detection mechanism: cellpose 4.x removed the ``cellpose.models.
    Cellpose`` wrapper, keeping only ``CellposeModel``. ``hasattr``
    against ``_cp_models`` after the import-time sentinel block above
    is the canonical version probe used throughout this module.
    """
    if not _CELLPOSE_AVAILABLE or _cp_models is None:
        return False
    # 4.x removed the `Cellpose` convenience wrapper; only the bare
    # `CellposeModel` survives, and it defaults to the SAM checkpoint.
    return not hasattr(_cp_models, "Cellpose")


def _bfloat16_ok() -> bool:
    """Cellpose 4 runs in bfloat16 by default; GPUs below compute
    capability 8.0 (e.g. Maxwell/GTX 900, Pascal, Turing) lack native
    bfloat16, so Cellpose must fall back to float32 there. True when there
    is no CUDA device (CPU/MPS keep Cellpose's own default)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return True
        return torch.cuda.get_device_capability(0) >= (8, 0)
    except Exception:
        return True


def cellpose_default_model() -> str:
    """Name of the model ``CellposeModel()`` loads by default: ``cpsam``
    up to cellpose 4.1, ``cpsam_v2`` from 4.2. Read from the signature so
    the cache check follows whatever cellpose is installed."""
    try:
        d = inspect.signature(_cp_models.CellposeModel.__init__).parameters[
            "pretrained_model"].default
    except (AttributeError, KeyError, TypeError, ValueError):
        d = None
    return d if isinstance(d, str) and d else "cpsam"


def cellpose_version() -> Optional[str]:
    """Installed cellpose version, for the run record."""
    try:
        from importlib.metadata import version
        return version("cellpose")
    except Exception:
        return None


def cellpose_model_problem(cfg: dict) -> Optional[str]:
    """Why the Cellpose pass can't start straight away, or ``None``.

    Checked before Run (Tab 3) so a missing model is known up front
    instead of after registration + Sparsery (UX audit finding 9):
    a user-set model file that doesn't exist (cellpose would otherwise
    silently swap in cpsam), or the default cpsam model not downloaded
    yet (it will download ~1.2 GB from huggingface.co mid-run).
    """
    # Either pass loads the same model (the SAM-on-Vcorr pass inherits
    # cellpose_model_path), so check when either will run.
    if not (cfg.get("cellpose_enabled", True)
            or cfg.get("enable_sam_vcorr_pass", False)) \
            or not cellpose_sam_available():
        return None
    model_path = str(cfg.get("cellpose_model_path", "") or "").strip()
    if model_path:
        return (None if Path(model_path).is_file() else
                f"Cellpose model file not found: {model_path}")
    # Only check the file: cellpose's cache_*model_path helpers download.
    name = cellpose_default_model()
    if not (Path(_cp_models.MODEL_DIR) / name).is_file():
        return (f"The Cellpose model ({name}, ~1.2 GB) is not downloaded yet; "
                f"detection will fetch it once from huggingface.co into "
                f"{_cp_models.MODEL_DIR} and reuse it on later runs. If "
                f"this message comes back every run, the download is not "
                f"being saved: see 'Asked to download the Cellpose model "
                f"on every run' in docs/troubleshooting.md.")
    return None


def _cellpose_masks_to_stat(masks: np.ndarray) -> list[dict]:
    """Convert a cellpose integer label mask into suite2p-style stat dicts.

    Cellpose returns masks as shape (Ly, Lx) with 0=background and 1..N
    as per-cell labels. We emit one dict per label containing the keys
    ``build_roi_pixel_mask`` / extract / classify expect: ``ypix``,
    ``xpix``, ``lam``, ``med``, ``npix``, ``radius``.
    """
    stat: list[dict] = []
    if masks is None:
        return stat
    masks = np.asarray(masks)
    # Single grouping pass instead of one full-array ``np.where(masks == lbl)``
    # scan per label (which was O(N_labels * Ly * Lx) -- hundreds of full
    # megapixel scans on a dense cellpose segmentation). Collect every
    # foreground pixel once, then sort by label so each label's pixels form a
    # contiguous run.
    ys_all, xs_all = np.nonzero(masks)              # one O(Ly*Lx) scan
    if ys_all.size == 0:
        return stat
    labs = masks[ys_all, xs_all]
    order = np.argsort(labs, kind='stable')
    ys_all = ys_all[order]
    xs_all = xs_all[order]
    labs = labs[order]
    uniq, starts = np.unique(labs, return_index=True)
    ends = np.append(starts[1:], labs.size)
    for lbl, s, e in zip(uniq, starts, ends):
        if lbl <= 0:                               # skip background
            continue
        ys = ys_all[s:e]
        xs = xs_all[s:e]
        npix = int(ys.size)
        if npix == 0:
            continue
        stat.append({
            'ypix': ys.astype(np.int32),
            'xpix': xs.astype(np.int32),
            'lam':  np.ones(npix, dtype=np.float32) / float(npix),
            'med':  [float(np.median(ys)), float(np.median(xs))],
            'npix': npix,
            'radius': float(np.sqrt(npix / np.pi)),
        })
    return stat


# Cellpose 4's unified model works at a nominal 30 px cell diameter; used
# as the size reference when no diameter was requested or estimated.
CELLPOSE_NOMINAL_DIAMETER = 30.0


def drop_oversized_cellpose(stat: list, factor: float,
                            diameter=None, verbose: bool = True) -> list:
    """Drop Cellpose ROIs larger than ``factor`` x a typical cell's area.

    The typical area is the smaller of this pass's median ROI area and a
    disk of the Cellpose diameter (requested, else estimated, else
    :data:`CELLPOSE_NOMINAL_DIAMETER`). On flat or noisy regions Cellpose
    returns large blobs (1-9k px on a real recording where cells were
    ~80 px; ~3.5k px on pure noise); the relative cut adapts to each
    recording's cell size, so no per-recording threshold is needed.
    ``factor <= 0`` disables it.
    """
    if not factor or factor <= 0 or not stat:
        return stat
    area = np.array([len(s["ypix"]) for s in stat], dtype=float)
    d = float(diameter) if diameter else CELLPOSE_NOMINAL_DIAMETER
    cap = factor * min(float(np.median(area)), np.pi * (d / 2.0) ** 2)
    keep = area <= cap
    if verbose and not keep.all():
        print(f"  > cellpose size cap: dropped {int((~keep).sum())} ROIs "
              f"> {cap:.0f} px ({factor:g} x typical cell); largest "
              f"{int(area.max())} px")
    return [s for s, k in zip(stat, keep) if k]


def run_cellpose_pass(save_dir: Path, shared_plane0: Path, cfg: dict,
                      verbose: bool = True):
    """Run Cellpose on the mean image from the shared registration.

    Why we do this on the mean image, not the movie
    -----------------------------------------------
    Cellpose is a 2-D segmentation model -- it doesn't know about
    time. We feed it the recording's mean image (a steady spatial
    snapshot of the cells) and treat the resulting masks as
    candidate ROIs. This catches cells that Suite2p's Sparsery
    detector misses because they're real but didn't fire enough
    during the recording.

    Steps
    -----
    1. Load the shared registration's ``meanImg`` (or whichever
       ``cellpose_channel_input`` key the user picked -- e.g.
       ``meanImgE`` for the enhanced version).
    2. Rescale to ``[0, 1]`` based on the 1st / 99.9th percentiles
       so Cellpose's internal normalisation gets reasonable input
       regardless of the raw mean image's brightness scale.
    3. Run ``CellposeModel.eval``. Feature-detects the Cellpose
       major version and adjusts the call accordingly.
    4. Convert each integer mask label into a Suite2p-style
       ``stat`` dict (ypix / xpix / lam / med / npix) so downstream
       merging code can treat Cellpose ROIs identically to Sparsery
       ones.
    5. Save ``stat.npy`` + ``cellpose_masks.npy`` for audit.

    Returns ``(stat, ops_out, plane0)`` with the same shape/semantics
    as ``run_one_pass`` so downstream merge code works unchanged.

    The plane0 directory contains:
      - ops.npy             (copy of the shared registered ops)
      - stat.npy            (cellpose-derived suite2p-style stat list)
      - cellpose_masks.npy  (raw integer-label mask, for audit)
    """
    if not _CELLPOSE_AVAILABLE:
        raise RuntimeError(
            f"cellpose not importable: {_CELLPOSE_IMPORT_ERROR}")

    plane0 = Path(save_dir) / "suite2p" / "plane0"
    plane0.mkdir(parents=True, exist_ok=True)

    # Load the shared (post-registration) view to get meanImg + Ly/Lx.
    # In suite2p 1.0 these live in db.npy / settings.npy / reg_outputs.npy
    # which load_plane_view stitches into a flat lookup (with a fallback
    # to a legacy ops.npy on older runs).
    reg_ops = utils.load_plane_view(shared_plane0)
    img_key = cfg.get("cellpose_channel_input", "meanImg")
    img = None
    if img_key in reg_ops and reg_ops[img_key] is not None:
        img = np.asarray(reg_ops[img_key]).astype(np.float32)
    else:
        # Filesystem fallback: ``<shared_plane0>/<key>.npy``. This is how
        # the Cellpose-SAM second-pass plumbing surfaces the Vcorr image
        # we computed/copied next to the shared registration after the
        # Sparsery pass -- ``load_plane_view`` only finds Vcorr inside
        # ``detect_outputs.npy`` (which the registration-only cache
        # doesn't have), so this side-channel is what lets the second
        # pass pick it up. Same fallback applies to any other image key
        # a caller might want to persist by hand (e.g. ``Vcorr``,
        # ``max_proj_custom``).
        side_path = Path(shared_plane0) / f"{img_key}.npy"
        if side_path.exists():
            try:
                img = np.load(side_path).astype(np.float32)
                if verbose:
                    print(f"  > cellpose: loaded {img_key} from {side_path}")
            except Exception as e:
                if verbose:
                    print(f"  > cellpose: failed to load {side_path}: {e}; "
                          "falling back to meanImg")
                img = None
        if img is None:
            # Last resort: meanImg is always present after registration.
            img_key = "meanImg"
            img = np.asarray(reg_ops[img_key]).astype(np.float32)

    # Robust rescale to [0, 1] so Cellpose's internal normalization has
    # reasonable input regardless of raw mean-image dynamic range.
    lo = float(np.quantile(img, 0.01))
    hi = float(np.quantile(img, 0.999))
    if hi <= lo:
        hi = float(img.max()); lo = float(img.min())
    if hi > lo:
        img_norm = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    else:
        img_norm = np.zeros_like(img)

    model_type = cfg.get("cellpose_model_type", "cyto")
    diameter = cfg.get("cellpose_diameter", 0) or None   # 0 -> auto
    flow_threshold = float(cfg.get("cellpose_flow_threshold", 0.4))
    cellprob_threshold = float(cfg.get("cellpose_cellprob_threshold", 0.0))

    # Feature-detect cellpose API version.
    #   Cellpose <=3.x: ``models.Cellpose`` wrapper + ``CellposeModel``;
    #       eval accepts ``channels`` and returns
    #       (masks, flows, styles, diams).
    #   Cellpose 4.x : ``Cellpose`` wrapper removed; only ``CellposeModel``;
    #       eval no longer takes ``channels`` and returns
    #       (masks, flows, styles). Also ``model_type`` is gone -- one
    #       unified model.
    has_wrapper = hasattr(_cp_models, "Cellpose")
    api_version = "3x" if has_wrapper else "4x"

    if verbose:
        print(f"  > running cellpose ({api_version}): model={model_type}  "
              f"diameter={diameter}  flow={flow_threshold}  "
              f"cellprob={cellprob_threshold}  img={img_key} "
              f"{img.shape}")

    t0 = time.time()
    if has_wrapper:
        # Cellpose 3.x. Cellpose-SAM (model_type='cpsam') is 4.x-only;
        # bail out loudly here so the user knows their config can't be
        # honoured rather than silently falling back to cyto2.
        if str(model_type).lower() in ("cpsam", "sam"):
            raise RuntimeError(
                "Cellpose-SAM (model_type='cpsam') requires cellpose>=4.0. "
                "Installed version is 3.x; either upgrade cellpose or "
                "remove the SAM pass from the detection config.")
        model = _cp_models.Cellpose(model_type=model_type, gpu=True)
        eval_kwargs = dict(
            diameter=diameter,
            channels=[0, 0],
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
        )
    else:
        # Cellpose 4.x: the ``model_type`` axis no longer discriminates
        # between cyto/cyto2/nuclei -- there's only the unified cpsam
        # model. We still record the requested type in ops for audit,
        # which is how the downstream ``_source`` tag tells the
        # cyto2-on-meanImg pass apart from the sam-on-Vcorr pass even
        # though they share an underlying weight checkpoint.
        problem = cellpose_model_problem(cfg)
        if problem and "not found" in problem:
            raise RuntimeError(problem)
        model_path = str(cfg.get("cellpose_model_path", "") or "").strip()
        kw = {} if _bfloat16_ok() else {"use_bfloat16": False}
        try:
            model = (_cp_models.CellposeModel(gpu=True,
                                              pretrained_model=model_path, **kw)
                     if model_path else _cp_models.CellposeModel(gpu=True, **kw))
        except Exception as e:
            raise RuntimeError(
                f"Couldn't load the Cellpose model ({e}). On first use it "
                f"downloads (~1.2 GB) from huggingface.co into "
                f"{_cp_models.MODEL_DIR}. If this machine is offline or "
                f"behind a proxy/firewall, copy the "
                f"'{cellpose_default_model()}' model file there "
                f"or set 'Cellpose model file' in Tab 3's Advanced, or "
                f"untick 'Run Cellpose pass' (and 'Cellpose-SAM second "
                f"pass on Vcorr') to use Sparsery only.") from e
        eval_kwargs = dict(
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
        )

    eval_out = model.eval(img_norm, **eval_kwargs)
    # 3.x -> (masks, flows, styles, diams); 4.x -> (masks, flows, styles).
    masks = eval_out[0]
    diams = eval_out[3] if len(eval_out) >= 4 else None
    if verbose:
        print(f"  > cellpose done in {time.time() - t0:.1f}s  "
              f"(est. diameter={diams})")

    stat = _cellpose_masks_to_stat(np.asarray(masks))
    stat = drop_oversized_cellpose(
        stat, float(cfg.get("cellpose_max_area_factor", 4.0)),
        diameter or (float(diams) if diams is not None else None),
        verbose=verbose)

    # Persist outputs in a suite2p-like layout so the rest of the
    # pipeline + any downstream audit tools can find them.
    ops_out = dict(reg_ops)
    ops_out["Ly"] = int(img.shape[0])
    ops_out["Lx"] = int(img.shape[1])
    ops_out["cellpose_config"] = {
        "api_version": api_version,
        # What actually segmented: cpsam (cellpose 4.1) and cpsam_v2
        # (4.2+) are different weights.
        "cellpose_version": cellpose_version(),
        "model_name": Path(str(getattr(model, "pretrained_model", "")
                               or model_type)).name,
        "model_path": str(getattr(model, "pretrained_model", "") or ""),
        "model_type": model_type,
        "diameter_requested": cfg.get("cellpose_diameter", 0),
        "diameter_estimated": float(diams) if diams is not None else None,
        "flow_threshold": flow_threshold,
        "cellprob_threshold": cellprob_threshold,
        "channel_input": img_key,
    }
    np.save(plane0 / "ops.npy", ops_out, allow_pickle=True)
    np.save(plane0 / "stat.npy", np.array(stat, dtype=object),
            allow_pickle=True)
    np.save(plane0 / "cellpose_masks.npy", np.asarray(masks))

    return stat, ops_out, plane0
