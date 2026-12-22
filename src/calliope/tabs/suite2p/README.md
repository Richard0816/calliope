# Tab 3 — Suite2p Detection

**Goal.** Take the recording imported in Tab 1 and produce, per cell:
- a spatial footprint (which pixels belong to it, with weights),
- a fluorescence trace `F[t]` over time,
- a neuropil trace `Fneu[t]` (out-of-focus contamination),
- a relative-change-from-baseline trace `dF/F[t]`,
- a learned "is this really a cell?" classifier verdict.

This is the heaviest tab — it kicks off Suite2p, Cellpose, the dF/F computation (CPU or CuPy GPU), the cell-filter CNN inference, and finally rasterises everything onto the mean image for visual review.

---

## 1. Inputs

- `result.out_dir` from Tab 1. `core/recording_input.py::resolve` finds the file(s) to read from there: the original, its copy, or the `shifted_*.tif` of a 1.0.x run. If Suite2p reads a different number of frames than the import counted, the run stops.
- The in-source **base settings** dict from `calliope.core.calliope_settings` (suite2p registration / detection / extraction overrides on top of suite2p's defaults; the pixel scale is not here — it comes from Tab 3's Pixel-scale params and `core.scale.FOV_UM_REFERENCE`). The user's Advanced parameters and the "Edit suite2p settings..." popout override individual fields at runtime.
- A **cell-filter checkpoint** (`.pt`) for the trained `CellFilter` model. Ships bundled at `<calliope/data>/cellfilter_best.pt` and is loaded by default. Users can point the Browse... field at their own retrained checkpoint (a successful **Retrain cell filter** in the curation popout selects its new `best.pt` automatically); if the file is missing or unreadable, the third panel falls back to Suite2p's `iscell.npy`.
- **Frame rate (Hz)** and **µm/px** header fields (mirror `fps_override` / `um_per_pixel`). When a recording loads, they are filled from the metadata of the original file (`core/acquisition.py::recording_metadata`, found via the raw-paths sidecar, else any TIFF in the folder) and a source note is shown beside them. Sources: ImageJ `finterval` (s/frame) or `fps` (pixel size from the X-resolution tag when `unit` is microns); ScanImage `SI.hRoiManager.scanVolumeRate` (falling back to `scanFrameRate`) divided by `SI.hScan2D.logAverageFactor`; OME-TIFF `Pixels@TimeIncrement` / `PhysicalSizeX`; NWB `rate` (or timestamps) and the imaging plane's `grid_spacing`. Plain HDF5 has no standard place for either. A ScanImage pixel size is shown in Tab 1 as a suggestion only. A value you type (non-zero) always wins. On Run, `acquisition.fill_from_metadata` fills any remaining 0 and logs `[fps] … from <source>` / `[scale] … µm/px`; with no rate found anywhere (and not in a batch) a confirmation prompt asks whether to run with the 15.08 Hz fallback. Blank or non-positive entries are rejected. When an existing run is opened (Load existing panels, Open run folder), the fields show that run's own frame rate (`ops.npy` `fs`) and µm/px, labelled "from this run".
- The **per-recording GCaMP variant**, picked from the dropdown in the Tab 3 header. Resolves to the Suite2p deconvolution `tau` (seconds). Default is jGCaMP8m (`tau = 0.25 s`). A **custom τ (s)** entry field sits next to the dropdown: enter a positive number to override the variant τ (for an indicator not in the preset list, or a rig-calibrated value); leave it blank to use the dropdown. The actual τ used is recorded in `ops.npy` and surfaced in the export `manifest.json`.

---

## 2. Pipeline steps

The tab worker (`Suite2pTab._run_pipeline`) is roughly:

```python
final_plane0 = sparse_plus_cellpose.run(..., fps_override=...)  # ROI detection
self._stamp_run_meta(final_plane0, ...)        # meta.json: spatial_scale + GCaMP label
self._stamp_pix_to_um(final_plane0, params)    # calliope_calibration.npy from zoom or direct
_run_dff(final_plane0, baseline_mode, ...)     # dF/F + meta.json stamp
if ckpt_path:
    _run_cellfilter(final_plane0, ckpt_path)   # PyTorch keep/drop
_run_filtered_dff(final_plane0)                # slice dF/F to kept ROIs
```

`_stamp_pix_to_um`, `_run_dff` and `_run_cellfilter` are thin wrappers
over `core.detection_run.stamp_pix_to_um`, `compute_dff_memmaps` and
`predict_cell_filter`, the same functions the headless
`core.detection_run.run_detection(tiff_folder, save_folder, params, ...)`
calls, so the dF/F math, the `meta.json` dF/F provenance and the
cell-filter step have one implementation. The GUI worker itself
(`_run_pipeline`) is still a separate orchestration from `run_detection`:
Tab 0's batch tab applies each row's params to this tab and presses its
run button, so batched runs go through `_run_pipeline`, not
`run_detection`. `_run_filtered_dff` keeps a local copy of
`detection_run.compute_filtered_dff` (same mask resolver, same output)
because Promote also calls it on the GUI main thread, where importing the
detection stack would freeze the window.

### suite2p 1.0 adapter

Suite2p 1.0.0.1 (PyPI 2026-02-11) made two breaking changes the rest of
this tab is shielded from:

1. `run_s2p` no longer accepts the flat `ops=` kwarg; it takes a nested
   `db=` + `settings=` schema, with renames such as
   `ops['nbinned'] -> settings['detection']['nbins']`,
   `ops['high_pass'] -> settings['detection']['highpass_time']`, and
   `ops['roidetect'] -> settings['run']['do_detection']`.
2. Registration / detection progress moved from `print()` to
   `logging.getLogger('suite2p')`.

`core/suite2p_pipeline.py` carries the translation:
`apply_settings_overrides` / `set_setting` place flat keys at their
nested locations (`_LEGACY_KEY_ALIASES` renames the few whose 1.0 name
differs, e.g. `high_pass` → `highpass_time`, and `_DB_KEYS` routes
runtime/path keys to the `db` dict via `apply_db_overrides`),
`_coerce_to_default_type` converts legacy
float-stored bools (`two_step_registration`, `nonrigid`,
`do_bidiphase`, `look_one_level_down`, …) to real `bool`/`int` so
`range(1 + settings['two_step_registration'])` doesn't crash, and
`apply_db_overrides` rewrites `subfolders=[]` / `file_list=[]`
to `None` so the new `get_file_list` doesn't shortcut into "no files
found". `_ensure_s2p_logger` rebinds the suite2p logger's stream to
the current `sys.stderr` on each `_run_s2p` call so registration
progress reaches the GUI's `redirect_stderr` capture.

CalLIOPE keeps a flat ops dict as its internal lingua franca because
the on-disk base ops `.npy` is shaped that way and downstream tabs
read `ops['Ly']` / `ops['spatial_scale']` (and `pix_to_um` from `calliope_calibration.npy`)
straight from suite2p's own output. Translation only happens at the
`run_s2p` call boundary.

### CPU / GPU and memory defaults

Detection runs on whatever `torch` reports:
`device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`.
Both the Suite2p extraction wrapper and the hand-rolled deconvolution
(`dcnv.preprocess` in `sparse_plus_cellpose.merge_and_extract`) are passed
this resolved device, so a **CPU-only `torch` build runs the full
pipeline** — slower, but it completes. Suite2p's `dcnv.preprocess`
otherwise defaults to `device=torch.device('cuda')` and raises
`Torch not compiled with CUDA enabled` on a CPU build; CalLIOPE overrides
it explicitly.

The base settings (`core/calliope_settings.py`) also set
`run.do_regmetrics = False`. Suite2p's PC registration-quality metrics
load a single contiguous `nsamp × (Ly·Lx)` float32 array (≈5 GB on a
512×512 FOV with ≥5000 frames) and are a GUI-only QC diagnostic CalLIOPE
never reads — disabling them removes a large transient allocation (which
could fail on memory-/commit-constrained Windows boxes) without changing
registration or detection output. Re-enable via the "Edit suite2p
settings…" popout if you want the regDX/regPC numbers.

**Child process.** Tab 3's heavy pass (registration + Sparsery + Cellpose + extraction, `sparse_plus_cellpose.run`) runs in a spawned child process (`core/offload.py::call_in_child` → `sparse_plus_cellpose.run_offload`), not in the GUI's worker thread. Everything the run prints is streamed back line by line to the console. If the OS kills the child for running out of memory, the GUI survives and raises "Worker process exited unexpectedly (exit code …)" with the hint to lower `batch_size` (and `nbins`) in "Edit suite2p settings…". Live children are terminated at interpreter exit.

**Memory check before detection (since 2026-11-09).** After the shared registration and before the Sparsery pass, `check_detection_memory` estimates detection's peak memory. It applies Suite2p's own binning rule, `bin_size = max(1, nframes // nbins, round(tau · fs))`, and estimates `DETECTION_MEM_FIXED_BYTES` (2 GiB) + `DETECTION_MEM_FACTOR` (4.0) × the binned float32 movie. It compares the result with the memory that can still be committed (RAM + page file, from `GetPerformanceInfo` on Windows; free RAM + free swap elsewhere), not with free RAM. Above 80% it prints a warning when verbose. Above 100% it always prints a warning that the run may fail, naming the numbers and the options: close programs, enlarge the page file on an NTFS drive, or crop/split the recording. **It never stops the run, because the estimate is provisional (3 points, 1 movie).** It comes from the first 300, 1,000 and 2,000 frames of one 1024² in vivo movie (bin size 4, memory sampled every 0.5 s, 2026-11-22). The Sparsery pass added 2.7 GiB at 0.29 GiB binned, 4.9 GiB at 0.98 GiB and at least 8.87 GiB at 1.95 GiB (that run was stopped at 92% commit), so about 1.8 GiB + 3.2–4.0 × binned. Short spikes between samples can be missed. **Not modelled:** the later Cellpose and extraction steps, which peaked higher than Sparsery (10.1 GiB vs 7.7 GiB private at 1,000 frames), so a run that passes this check can still run out of memory after detection. Treat the warning as a rough guide. The check does not change `nbins` or any detection setting.

**`batch_size` budget.** Auto-pick (`utils.pick_batch_size`) sizes one suite2p working set against `_ram_budget_bytes(fraction, headroom_gib)` = `min(fraction × total − headroom_gib, fraction × available)` (default fraction 0.8, headroom 4 GiB), so RAM already in use by other programs or a previous recording counts. A `batch_size` the user set explicitly (legacy ops file, or "Edit suite2p settings…") always wins; the auto-pick is skipped and the console logs `[batch_size] using user-set batch_size=…`. Three harmless PyTorch UserWarnings (sparse-tensor beta notices, read-only memmap view) are filtered so they don't bury real warnings in the console.

### Step 1 — `sparse_plus_cellpose.run` (ROI detection)

A union of two complementary detectors. Sparsery is bright-and-bursty; Cellpose is a generalist segmenter that catches morphologically obvious cells which never fired enough during the recording for Sparsery to spot.

**Sparsery (Suite2p built-in detector).** Driven by the ops dict
(`threshold_scaling`, `high_pass`, `spatial_scale`, `preclassify`; the
`smooth_sigma`, `max_iterations` and `hard_cap` entries are currently inert, see
§5.1). `sparse_mode`
is fixed `True` (use Sparsery, not the legacy anatomical pipeline). All of these
are documented with defaults and tuning guidance in [§5.1](#51-sparsery-suite2p-built-in-detector).

**Cellpose pass.** Run on the **mean image** (input channel fixed at
`cellpose_channel_input='meanImg'`). Tunables — `cellpose_model_type`,
`cellpose_diameter`, `cellpose_flow_threshold`, `cellpose_cellprob_threshold` —
are documented in [§5.2](#52-cellpose-generalist-segmenter-primary-pass-on-meanimg).

**Optional Cellpose-SAM second pass on Vcorr.** When `enable_sam_vcorr_pass`
([§5.4](#54-cellpose-sam-tier-2--optional-second-pass-on-vcorr)) is checked, the runner additionally:

1. Reads (or stream-computes via `core/correlation_image.py::compute_vcorr`) the recording's correlation image `Vcorr` — per-pixel Pearson r with the 4-neighbour mean. Suite2p 1.0 produces this during detection (lives in `detect_outputs.npy`); the runner picks it up from the sparsery pass output and persists it next to the shared registration as `Vcorr.npy` so `run_cellpose_pass`'s filesystem fallback can find it.
2. Runs Cellpose-SAM (`model_type='cpsam'`, cellpose ≥ 4.0) on `Vcorr` with the user-tunable `sam_flow_threshold` / `sam_cellprob_threshold`.
3. Filters the result against every ROI already kept (Sparsery plus the primary Cellpose pass), so a cell both Cellpose passes find stays a single ROI. Before 2026-11-09 this pass was checked against Sparsery only, so such a cell could become two ROIs.
4. Tags every ROI in the final `stat.npy` with `_source ∈ {sparsery, cellpose_cyto2, cellpose_sam}` for provenance.

Silently skips with a console warning when cellpose 3.x is installed (SAM is 4.x-only). The SAM checkpoint is ~1 GB; cellpose downloads it on first invocation. Reference: Pachitariu et al., Cellpose-SAM bioRxiv 2025 ([doi:10.1101/2025.04.28.651001](https://doi.org/10.1101/2025.04.28.651001)).

**Merge.** The primary Cellpose pass is filtered against Sparsery: a Cellpose ROI is dropped if more than `max_overlap` ([§5.3](#53-merge-cellpose--sparsery-overlap-drop), default `0.3`) of its pixels are covered by a Sparsery ROI. The optional SAM pass is filtered the same way against Sparsery **plus the kept primary-pass ROIs** (`filter_extra_cellpose_passes`); when two ROIs overlap, the earlier one stays. The surviving ROIs from every pass are appended to Sparsery's output to form the final `stat.npy`, with the `_source` field preserving provenance.

**dF/F per Suite2p convention** is computed downstream (Step 2). Suite2p also produces:
- `F.npy` — `(N_total, T)` per-ROI raw fluorescence (sum over `xpix/ypix` weighted by `lam`).
- `Fneu.npy` — `(N_total, T)` neuropil traces.
- `stat.npy` — list of dicts; each carries `xpix`, `ypix`, `lam`, `med`, `radius`, etc.
- `ops.npy` — the running ops with mean/max-projection images appended.
- `iscell.npy` — Suite2p's built-in classifier output (binary + confidence).

The result lives at `<out_dir>/detection/final/suite2p/plane0/`. From here on we call this `plane0`.

### Step 2 — dF/F

The neuropil-corrected, baselined trace per ROI is:

```
F_corr[t]  = F[i, t] − r · Fneu[i, t]                      # neuropil correction
F0[t]      = baseline of F_corr (rolling pct OR first-N-min mean)
dF/F[t]    = (F_corr[t] − F0[t]) / F0[t]                   # relative change
```

Two **baseline modes** controlled by the radio buttons:

- **Rolling**: `F0[t]` is a rolling 10th-percentile over a `win_sec=45 s` window (`utils.robust_df_over_f_1d`). Sliding-window percentile (`scipy.ndimage.percentile_filter`) tracks slow brightness changes (photobleaching, slice swelling) without being skewed by transients.
- **First N minutes**: `F0` is a single scalar = the **mean** of the first `baseline_min · 60 · fps` frames (`utils.first_n_min_df_over_f_1d`). Best for short recordings where the baseline doesn't drift, and **required** for the GPU path. (The `perc` setting only affects the rolling mode; first-N mode always uses the mean.)

`r = 0.7` is the **neuropil correction coefficient** (Chen et al. 2013). Subtracting `0.7×Fneu` removes ~70% of out-of-focus contamination on average; the residual is what's actually from the soma.

The result is written as a `(T, N_total)` `float32` memmap, `plane0/r0p7_dff.memmap.float32`.

The `r0p7_` prefix encodes "neuropil coefficient r=0.7" and is hardcoded by older downstream tools (clustering, crosscorr, paper figures); changing it would require updating those.

`r0p7_dff` is read by the cell filter (`utils.s2p_open_dff_memmap`), the filtered dF/F slice and the curation popout. Detection computes no low-pass or derivative: Tab 4 writes the `r0p7_filtered_dff_lowpass` / `_dt` memmaps that event detection and later tabs use, from the filtered dF/F and at its own cutoff. Older versions also wrote unfiltered `r0p7_dff_lowpass.memmap.float32` / `r0p7_dff_dt.memmap.float32` here; nothing read them, and copies left in old `plane0` folders can be deleted.

The computation is `core.detection_run.compute_dff_memmaps`; Tab 3's `_run_dff` wraps it and logs the GPU/CPU choice. Before writing the memmap it stamps the `dff` and `extraction.neuropil_coef` sections of `meta.json` (Step 7).

#### CPU loop

```python
for each chunk of up to 256 ROIs:
    traces = F[chunk] − r·Fneu[chunk]
    for each ROI in the chunk:
        dff = first_n_min_df_over_f_1d(trace, ...)  or  robust_df_over_f_1d(trace, ...)
    write the chunk's dff columns in one slab
```

#### GPU path (`detection_run._maybe_run_dff_gpu`)

If `use_gpu_dff` is true **and** `baseline_mode == 'first_n'` **and** `analyze_output_gpu` imports successfully **and** CuPy is available:

```python
gpu.process_suite2p_traces_gpu(
    F, Fneu, fps=fps, r=r, baseline_sec=baseline_min*60,
    out_dir=plane0, prefix='r0p7_', roi_chunk=None_or_int,
)
```

Vectorises the per-ROI loop on GPU and writes the same `r0p7_dff` memmap. The rolling baseline is **not** supported on GPU because it requires a windowed percentile filter that doesn't have a clean CuPy implementation.

`gpu_roi_chunk` lets the user split into smaller VRAM chunks if a recording overflows.

**dF/F drift warning.** After the dF/F memmap is written, `detection_run._warn_dff_drift` takes the median over time of each ROI's dF/F in the last 10% of frames, then the median across ROIs; if its absolute value exceeds `DFF_DRIFT_WARN = 0.05` it logs a warning that the baseline isn't following slow drift (photobleaching?) and suggests the rolling-percentile baseline. Warning only; nothing is changed.

**No ROIs.** If the Sparsery + Cellpose merge yields 0 ROIs, `sparse_plus_cellpose` raises `NoRoisDetected` (a `RuntimeError` subclass). Tab 0 treats it as a `no_rois` status rather than a failure (see the batch README). The recording label above the panels reads `Recording: <folder name>` (suffixed "not detected yet" until detection or a reload).

### Step 3 — Cell-filter CNN (overview)

Suite2p's built-in `iscell.npy` classifier is noisy across recordings — it tends to keep blood vessels, dendritic clutter, and bright-pixel artefacts. The cell filter is an in-house, hand-trained replacement.

**What it is.** A small **two-branch convolutional neural network** (PyTorch, ~250k parameters) that scores each detected ROI from 0 (artefact) to 1 (real cell). It looks at two things per ROI:

- **Spatial branch** — a 32×32 pixel patch around the ROI's centroid, three channels: the **mean image**, the **max-projection image**, and a **binary mask** showing which pixels Suite2p assigned to this ROI. A 2D CNN compresses this to a 64-d embedding. Real cells look round, bright, and locally distinct; vessels are elongated, dendrites are stringy.
- **Temporal branch** — the ROI's z-scored dF/F trace. A 1D CNN compresses it to a 64-d embedding. Real cells have transient calcium events; artefacts look like flat noise or slow drift.

The two embeddings are concatenated (128-d) and passed through a small MLP head that outputs a single logit; `sigmoid` gives the cell probability.

**How it's trained.** A `roi_curation.csv` of hand-labelled ROIs (from this lab's recordings) provides positive/negative examples. The training loop uses BCE loss with a positive-class weight to handle class imbalance, splits validation by ROI, augments by random temporal cropping, and selects the best checkpoint by validation AUROC.

**How it's applied here.** The Tab 3 worker calls `core.detection_run.predict_cell_filter(plane0, ckpt_path, rec_id, size_outlier_z=...)`. It loads the checkpoint onto CUDA when available (CPU otherwise), runs `cellfilter.predict.predict_recording`, then frees the model and empties the CUDA cache so the next recording's suite2p run gets the VRAM back.

`predict_recording` walks every ROI in the recording and writes:
- `predicted_cell_prob.npy` — float, length `N_total`, the model's score in `[0, 1]`.
- `predicted_cell_mask.npy` — boolean, length `N_total`, `True` iff `prob >= 0.5`, then minus large-area outliers: a kept ROI whose robust z of `log(npix)` (median/MAD over the kept ROIs, one-sided) exceeds `size_outlier_z` (default `4.0`, `0` = off) is dropped as a sparsery blob artifact (`cellfilter.predict.size_outlier_mask`; the log line reports how many).

If the checkpoint is missing, the tab logs a warning and the third panel falls back to Suite2p's `iscell.npy[:, 0] > 0`.

→ See [`core/cellfilter/README.md`](../../core/cellfilter/README.md) for the full architecture, dataset construction, training procedure, and inference details.

**Keep rule ("Keep ROIs by" row in the header).** Which ROIs count as cells is chosen by a *keep rule*: **cell filter** (`prob >= threshold`, default `0.5`) or **Suite2p iscell** (Suite2p's own classifier picks; the size gate still applies). Both are also in Advanced (Cell filter group: `cellfilter_source`, `cellfilter_threshold`) and are batch-row params of the same names. **Apply to this recording** re-applies the rule to the loaded run without re-running the CNN (`detection_run.reapply_keep_rule` rewrites `predicted_cell_mask.npy` from the saved `predicted_cell_prob.npy`, or from `iscell.npy`) and regenerates the filtered dF/F for Tabs 4-8. It **replaces the current kept set, including ROIs promoted by hand** (a confirmation dialog says so), and the stages after Tab 3 need re-running. The readout beside the button reads `kept X/N (P%) · iscell M`; when the cell filter keeps fewer than half of Suite2p's iscell count the readout appends a hint (try a lower prob or the iscell rule) and the log notes it. Useful when the bundled filter rejects most cells on another lab's data.

### Step 4 — Filtered dF/F

`_run_filtered_dff(plane0)`: load `r0p7_dff.memmap.float32` of shape `(T, N_total)`, slice columns by the keep mask, write `r0p7_filtered_dff.memmap.float32` of shape `(T, N_kept)`. Done in 4096-frame chunks to bound memory.

Also writes `r0p7_cell_mask_bool.npy`, the exact mask the filtered memmap was sliced with. This file is **authoritative**, not a legacy copy: `core.utils.resolve_filtered_mask` trusts it first to size every `r0p7_filtered_*` reader (the WinError 8 fix), and clustering, event detection and cross-correlation read it directly. Do not delete it.

**Keep-mask drift.** Panel 3 paints the *live* mask (`resolve_live_mask`: `predicted_cell_mask.npy` → `iscell.npy`), i.e. what the filter would keep right now. Every downstream stage instead reads the filtered memmaps, which are frozen to the mask written here. Re-running the cell filter (new checkpoint, retrain) rewrites `predicted_cell_mask.npy` but *not* the memmaps, so the two counts diverge — this is why a reloaded run can show a different kept-ROI count on Tab 3 than in Tabs 4-8. `utils.pipeline_mask_count(plane0, n_total)` reports the frozen count (the `True` entries in `r0p7_cell_mask_bool.npy`, anchored to the filtered memmap's on-disk column count via `resolve_filtered_mask` when that memmap exists). When it disagrees, Panel 3's title appends `[!] downstream tabs use n = …`, **Load existing panels** logs a keep-mask drift line, and **Open run folder…** lists the mismatch under its load warnings. **Promote to filter mask** (§6) rewrites the filtered memmap; otherwise re-run this step (and the stages after it) to resync.

If the **Also write filtered dF/F as CSV** checkbox is on, `_write_filtered_dff_csv` mirrors the memmap into `r0p7_filtered_dff.csv` with one column per kept ROI, headed `roi_<i>` (the Suite2p index), in 4096-frame chunks. The frame index is preserved as the CSV index.

### Step 5 — Intermediate-binary cleanup

The shared helper `core.detection_run.prune_detection_intermediates(save_folder, *, progress_cb=None)` runs immediately after `_run_filtered_dff` and reclaims the ~26 GB/recording of intermediate suite2p binaries that the detection passes leave behind:

- drops `<save>/detection/sparsery_pass/` (detection-only pass binary + per-pass `F/Fneu/spks/stat` already folded into `final/`),
- drops `<save>/detection/cellpose_pass/` (defensive — same policy as the sparsery pass),
- drops `<save>/detection/_shared_reg/suite2p/plane0/data.bin` (registered-movie binary; regeneratable from the recording in ~5 min for a manual re-detect),
- drops `data_raw*.bin` / `*.tmp` / `*.lock` anywhere under `detection/`,
- **keeps** `_shared_reg/ops.npy` + the rest of the registration metadata for audit, and **keeps** everything under `final/`.

**Re-detect override.** Setting `keep_registration_cache = True` (Tab 3 Advanced → "Re-detect" group, the Tab 0 batch column of the same name, or the per-recording params dict) skips the `_shared_reg/.../data.bin` deletion. A subsequent re-detect of the same recording then reuses the registered movie (`_get_or_create_shared_registration` gates on `data.bin` + `ops.npy`, both present, and on `_shared_reg/calliope_input.json` matching the recording's current import sidecar plus the size, modification time, file identity and creation time of every file read, so after importing other files into the same folder, or after a file's pixels change, it registers again; a cache from before this check registers again once) and skips the ~5 min re-registration — the cheap path for iterating on detection params (e.g. forcing `spatial_scale` to break up blobby ROIs that the cell filter can't reject). Costs the ~13 GB on disk; default `False` keeps the space-saving behaviour. The chosen `spatial_scale` (0 = suite2p auto, or a forced 1–4) is stamped into `meta.json`'s `detection` block by `sparse_plus_cellpose.run` (plus `spatscale_pix`, the scale sparsery resolved, when suite2p recorded it), so both the Tab 3 worker and the headless `run_detection` path record it; the Tab 3 worker also re-stamps the requested value (`_stamp_run_meta`). A re-run is therefore reproducible.

The same helper is called from `core.detection_run.run_detection` so headless drivers (`batch_pipeline.run_recording`, any external agent that calls `run_detection` in a loop) get the cleanup unconditionally — not just GUI runs. This mirrors the batch tab's scratch prune (`tabs/batch/logic.py::prune_scratch_tree`) but runs at the tail of every detection. Without it, an agent that runs detection over many recordings will fill the save drive (12 recordings ≈ 312 GB; observed disk-full at recording 13 in the 2026-05-12 batch).

`gc.collect()` runs before the prune so any lingering suite2p `np.memmap` references are released and Windows lets `unlink`/`rmtree` succeed on the first pass. Errors on individual paths are caught and reported via `progress_cb` so a single file lock doesn't abort the whole cleanup.

### Step 6 — Post-detection archive

Immediately after the prune, `core.detection_run.archive_recording_post_detection(save_folder, ...)` collapses the recording folder to the smallest stable footprint:

1. **Compress raws into the recording folder.** Reads `_calliope_raw_paths.json` (written at preprocess time by Tab 1's `import_offload` and by `run_preprocess` on the batch / headless path) to locate the originals, then re-encodes each as Zstd-19 and writes it to `<rec>/<raw.name>.tif` at top level. The horizontal-differencing predictor (`predictor=2`) is attempted first for the best ratio on integer fluorescence; if `tifffile` rejects the dtype (it raises `cannot use PREDICTOR.HORIZONTAL` on float raws) **or** the byte-equality check fails, `compress_raw_tiff` falls back to `predictor=1` (no prefilter — Zstd is lossless either way) and only raises if *that* also fails, now with a diagnostic reporting the shape/dtype discrepancy. Byte-equality is verified by decompressing the temp file and comparing to the original array (in-RAM path) or page-by-page (streaming path) before an atomic rename swaps it into place — the source is never overwritten unless the round-trip matches exactly. If any `<rec>/<raw.name>` is already a different file (another original with that name), this is found before anything is compressed, and nothing is compressed or deleted, so an original is never replaced. An original that already sits in the recording folder under that name would be compressed in place; that is skipped when the file has ImageJ, OME or ScanImage metadata or more than one image series (`preprocessing.in_place_blocker`), because the compressed file keeps only the first series' pixels. The skip is logged, listed in the archive summary (`skipped_in_place`), in Tab 3's log and in the batch row's finalize line, and the file stays byte for byte as it was. ~50–60% size reduction is typical on int16/int32 fluorescence TIFFs.
2. **Delete copies.** Top-level `calliope_input_*` copies made by the import (except a copy Suite2p needs, listed in the sidecar's `required_copies`), and the `*shifted_*.tif` of a 1.0.x run, go away once compression has succeeded for every raw. An original is never deleted here, whatever its name. HDF5 and NWB originals are neither compressed nor deleted.
3. **Delete `<rec>/detection/final/suite2p/plane0/data.bin`.** This is the hardlink twin of the now-pruned `_shared_reg/data.bin`; both sides have to be unlinked to actually free the ~9 GB on disk. Nothing downstream (Tabs 4–8) reads it — only `merge_and_extract` opens it during extraction, after which F.npy / Fneu.npy / spks.npy carry forward.
4. **Optionally delete the user's external raw originals** (off by default; opt-in via `delete_external_raw_after_archive`).

A TIFF holding more than one image series is never compressed, wherever the compressed file would go, because `compress_raw_tiff` keeps only the first series. It is listed with the other skipped files. A file that changed since the import stamped it is not archived, and nothing is deleted. After a compression from a file that matched its stamp, the compressed file is stamped, so detection still accepts it.

If compression fails on any raw, the archive step aborts **before** any deletions so the recording stays in a re-runnable state.

**Batch only.** Only batch runs archive. An interactive Run from Tab 3 forces `archive_post_detection=False`: the original, any copy and `data.bin` are left in place (the status line reads "tidying up intermediates" instead of "archiving raw data"). The batch sets the key itself on every stage, so a value left behind by a batch cannot leak into a later interactive run.

**Runs in a child process (not the detection thread).** The prune + Zstd-19 compression is slow (minutes on multi-GB raws) and, run on the detection worker *thread*, froze the GUI ("Not Responding") at the end of every run. It now runs in a child process via `core.offload.run_offloaded` calling `core.detection_run.archive_offload` (safe to offload — unlike detection, this step uses no suite2p multiprocessing). The tab draws the panels as soon as detection finishes, then archives in the background with compression progress streamed to the console. **`set_plane0` — the signal Tab 0's batch runner waits on to advance — is published only when the archive completes** (`_on_archive_done`), preserving the previous ordering where a batch row finished only after archiving. Archive failure is logged and still publishes `plane0` (best-effort; it never blocks the pipeline).

Per-recording disk goes from ~11 GB (orphan `final/data.bin` + npy outputs, more with a copy) to ~6.5 GB (compressed raw + npy outputs).

**Param keys** (read from the same `params` dict that drives the rest of detection):

| Key | Default | Effect |
|---|---|---|
| `archive_post_detection` | `True` | Master switch for the archive step. |
| `compress_raw_post_detection` | `True` | Compress raws into the recording folder. |
| `delete_shifted_post_detection` | `True` | Remove top-level `calliope_input_*` copies and 1.0.x `*shifted_*.tif`. |
| `delete_final_data_bin_post_detection` | `True` | Remove `detection/final/.../data.bin`. |
| `delete_external_raw_after_archive` | `False` | Destructive opt-in: delete the original raw at its source path after a verified compressed copy lands. |
| `raw_compression_level` | `19` | Zstd compression level (1–22). |

**Re-detection.** Once archived, re-running detection reads the compressed raw in the recording folder directly, plus the usual ~5 min of registration + detection.

### Step 7 — `meta.json` provenance sidecar

Every processed recording writes `<plane0>/meta.json`, a single provenance file downstream tools read as the source of truth for how the recording was produced. It is filled across the detection/extraction and dF/F stages and groups its fields by stage:

- **registration** — `block_size`, `smooth_sigma`, `nonrigid`
- **detection** — `threshold_scaling`, `sparse_mode`, `spatial_scale`, `highpass_time` (the values the sparsery pass ran with, not the base settings), plus `spatscale_pix` when available (the schema also carries `cellpose_enabled`, `cellpose_model`, `cellpose_flow_threshold`, `enable_sam_vcorr_pass`, but these are reserved: no stage stamps them yet, so they stay `null`)
- **extraction** — `neuropil_coef`, `tau_seconds`, `gcamp_variant_label` (stamped from the Tab 3 GCaMP dropdown)
- **dff** — `baseline_mode`, `baseline_percentile`, `baseline_window_sec`, `baseline_min_sec` (the first-N baseline length in seconds, i.e. `baseline_min · 60`), `fps`
- **lowpass** — reserved and no longer stamped (`null` on new recordings; older `meta.json` files may still hold the cutoff of the unfiltered low-pass memmap detection used to write). Nothing reads it. Tab 4 records the filter event detection actually uses under `lowpass_filtered` (see the Tab 4 README)
- **spike_inference** — `backend` (always `"oasis"`, the only backend)
- **denoising** — reserved stub (`applied: false`, `model: null`); nothing writes it yet
- **qc** — the z-drift fields written by Step 8

Writes are atomic (temp file + replace). Reads are always safe: a missing file or missing key falls back to defaults, so an older recording without a sidecar still loads.

### Step 8 — Z-drift QC

After detection, a quick check flags axial (z) drift. It computes the first principal component (PC1) across all ROIs' dF/F — the dominant shared mode — and marks abrupt step changes in PC1 (robust MAD threshold) as candidate z-drift. It writes:

- `zdrift_qc.png` — the PC1 trace with flagged frames marked.
- `zdrift_pc1.csv` — columns `frame, time_s, pc1, is_step`, so the figure is fully recreatable from a plain CSV.

The result is also stamped into `meta.json`'s `qc` section (`zdrift_detected`, `zdrift_n_steps`, `zdrift_step_frames`, `zdrift_pc1_var_explained`). This is detection only — it flags frames for the user to judge and never drops them (dropping would require re-running registration). On by default; turn it off with `zdrift_qc` (Advanced → "QC", or the Tab 0 batch column). Turning it off skips the QC; existing `zdrift_*` files are not removed.

---

## 3. Outputs (in `plane0/`)

| File | Shape | Notes |
|---|---|---|
| `stat.npy` | `(N_total,)` object array of dicts | per-ROI footprint + statistics |
| `ops.npy` | dict | Suite2p ops + projection images |
| `F.npy` | `(N_total, T)` | raw per-ROI fluorescence |
| `Fneu.npy` | `(N_total, T)` | neuropil trace |
| `iscell.npy` | `(N_total, 2)` | Suite2p classifier (binary + confidence) |
| `r0p7_dff.memmap.float32` | `(T, N_total)` | dF/F (note: time-major) |
| `predicted_cell_mask.npy` | `(N_total,)` bool | cell-filter keep mask |
| `predicted_cell_prob.npy` | `(N_total,)` float | cell-filter confidence |
| `r0p7_filtered_dff.memmap.float32` | `(T, N_kept)` | dF/F restricted to kept ROIs |
| `r0p7_cell_mask_bool.npy` | `(N_total,)` bool | mask the filtered memmaps were sliced with; authoritative for every `r0p7_filtered_*` reader |
| `r0p7_filtered_dff.csv` | optional | per-frame CSV view of filtered dF/F |
| `calliope_calibration.npy` | scalar | µm per pixel (only when a Pixel-scale param is set) |
| `meta.json` | dict | provenance sidecar (registration / detection / extraction / dF/F / spike-inference / qc, plus Tab 4's `lowpass_filtered`); atomic write, safe read |
| `zdrift_qc.png` | figure | PC1 trace with flagged z-drift frames marked |
| `zdrift_pc1.csv` | `(T, 4)` | `frame, time_s, pc1, is_step` — recreates `zdrift_qc.png` |

A summary workbook (`calliope_summary.xlsx`) with a `Recording` sheet and an `ROIs` sheet is also written via `summary_writer.update_recording_meta` + `write_rois_sheet`. The GUI tab writes these from `_write_summary` (on demand / on export); the headless `core.detection_run.run_detection` writes the same two sheets at the tail of the run when `write_summary=True` (the default), so batch and external callers get the ROIs sheet too — previously it was GUI-only.

---

## 4. UI panels

1. **Suite2p console** — captures stdout/stderr from the worker (`QueueWriter` + `contextlib.redirect_stdout`).
2. **Detected ROIs (raw Suite2p output)** — overlays a `nipy_spectral` label image on a chosen background (`meanImgE` by default; user can switch to `meanImg`, `max_proj`, `Vcorr`, `refImg`, `meanImg_chan2`). **Click any ROI** to open the curation popout (see §6).
3. **After cell-filter** — same background; if `predicted_cell_prob.npy` is present, overlays a `viridis` heatmap of `prob ∈ [0.5, 1.0]` so you can see *how confident* the classifier is per ROI. Otherwise overlays the keep set in `nipy_spectral`. A **"ROI overlay"** switch in this panel's header toggles the overlay off to show the clean background image instead (`_roi_overlay_var`, default on); it re-renders from the panel cache (no recompute) and is honoured by the figure export.

**Background images in the final plane0.** `max_proj` and `Vcorr` are *detection*-pass artefacts: suite2p writes them to the **sparsery pass**'s `detect_outputs.npy`, but the **final** plane0's `ops.npy` is built by `merge_and_extract` from the *registration-only* shared view, which has neither. `merge_and_extract` now copies `max_proj`/`Vcorr`/`maxImg` from the sparsery pass into `final_ops` (`sparse_plus_cellpose.py`), so the final plane0 — what `load_plane_view`, the background dropdown, figure export, and run-reload all read — reliably carries them even though the sparsery pass is a pruned intermediate. (Previously the final plane0 never had a max projection, regardless of save preset.)

**Panel-3 ROI overlay toggle / background export.** The **"ROI overlay"** switch in panel 3's header (`_roi_overlay_var`, default on) controls both the live panel and the exported `kept_rois` figure: with it **off**, panel 3 and the exported `kept_rois.png` show the clean background image (no ROI overlay) — that's how you get the underlying background out of the GUI. The all-detected `all_rois` panel always keeps its overlay. Threaded into export as `_render_detection_panels(..., kept_overlay=...)`; batch runs default to overlay on. (This replaced the former *Figures* advanced param `save_background_images`, which wrote separate `bg_<key>.png` files.)

**Scale bar.** When the recording carries a pixel calibration (the Pixel-scale params produced a `pix_to_um` via `_stamp_pix_to_um`), both the live detection panels and the exported `all_rois`/`kept_rois` figures draw a white micrometre scale bar in the lower-right corner. The panels keep their axes off and pixel data coordinates, so the bar is sized in pixels (`length_um / pix_to_um`) and the ROI overlay needs no rescaling. The bar length is a round 1/2/5×10ⁿ number ≈ 20% of the field of view, picked by `core.figscale.nice_bar_length_um`; the shared drawer is `core.figscale.add_scale_bar` (matplotlib `AnchoredSizeBar`, no extra dependency). With no calibration the panels fall back to bare pixels and draw no bar. The `pix_to_um` used is also recorded in the export `manifest.json` so the bar length is reproducible.

---

## 5. Advanced settings

Two separate dialogs sit in the Tab 3 header:

- **Advanced...** opens the curated `Suite2pTab.PARAM_SPEC` form
  (`_on_advanced` → `open_advanced(self, ..., self.PARAM_SPEC, self._params)`).
  These are the knobs CalLIOPE actually owns — Sparsery / Cellpose / merge /
  dF/F / pixel-scale / GPU / QC / Re-detect. Documented in full below. Each field's
  value lands in `self._params` and re-runs nothing on close: it applies on the
  **next** "Run detection + cell filter".
- **Edit suite2p settings...** opens a second, deeper popout
  (`_on_edit_suite2p_settings`) that flattens the *entire*
  suite2p 1.0 nested settings tree and lets you override any leaf. This is the
  raw escape hatch — see [§5.7](#57-raw-suite2p-settings-escape-hatch).

The radio buttons (**baseline mode**; the rolling option's window and percentile are the `win_sec` / `perc` params in §5.5), the **GCaMP variant** dropdown, the
**custom τ (s)** field, and the two **filtered-dF/F CSV** / **archive**
checkboxes are not in `PARAM_SPEC`; they are separate Tk vars read in `_on_run`
and covered in §1–§2.

Defaults below are exactly those in `PARAM_SPEC`. Every key is the `name` field
(also the on-disk `params`/`meta.json` key).

### 5.1 Sparsery (Suite2p built-in detector)

These are passed through to the sparsery pass
(`sparse_plus_cellpose.run` → `run_one_pass`, defaults in
`sparse_plus_cellpose.SPARSERY_OPS`). Three of them currently have no effect
on detection: `smooth_sigma`, `max_iterations` and `hard_cap` (details in the
table); the run log prints a `note:` / `[warn]` line when that matters. Sparsery is the bright-and-bursty detector;
it finds anything that fired enough to stand out from a high-pass-filtered movie.

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `threshold_scaling` | `0.85` | Scales Suite2p's per-iteration detection threshold; an ROI's peak must clear `threshold_scaling × noise` to be accepted. | The master sensitivity dial. **Lower → more ROIs** (more permissive, more junk/dim cells); **raise → fewer, higher-confidence ROIs.** First thing to touch if you are over- or under-detecting. The cell-filter CNN cleans up false positives downstream, so erring low is usually safe. |
| `high_pass` | `100` (frames) | Frame-domain rolling-mean subtraction window applied before detection to flatten slow drift (photobleaching, swelling). | Leave at 100 for typical recordings. **Shorten** if slow baseline waves are masking events; **lengthen** for very short recordings where a 100-frame window eats real slow signal. Too small a window on a long recording is what blew up the temporal high-pass with an OOM in the 2026-06-09 sparsery crash — keep it sane. |
| `smooth_sigma` | `1.0` | **No effect.** In suite2p 1.0 `smooth_sigma` is a *registration* setting; the sparsery pass reuses the shared registration and skips registration, so this value is never applied. Registration uses `registration.smooth_sigma` (1.15 in `calliope_settings`). | To change registration smoothing, edit `registration.smooth_sigma` in **Edit suite2p settings…** (a new registration only runs when `_shared_reg/` has no `data.bin`). The log prints a `note:` when this field is changed from its default and differs from the registration value. |
| `max_iterations` | `1500` | **No effect with sparsery.** suite2p routes it to `sourcery_settings`; sparsery's peel-off loop is bounded by `detection.sparsery_settings.max_ROIs` (10000 in `calliope_settings`). | To bound sparsery's ROI count, edit `detection.sparsery_settings.max_ROIs` in **Edit suite2p settings…**. Changing it from the default prints a `note:` in the log. |
| `spatial_scale` | `0` (auto) | Suite2p's coarse-to-fine cell-size scale (0 = auto-estimate; 1–4 ≈ 6/12/24/48 px). | Leave at 0 unless auto-estimation is clearly wrong (e.g. detecting at the wrong size). Set 1–4 to pin the expected soma scale. |
| `preclassify` | `0.0` | Probability threshold for Suite2p's built-in pre-detection classifier; 0 disables it. | Keep at 0 — CalLIOPE does its own classification with the cell-filter CNN, so the built-in preclassifier is redundant and would silently drop ROIs before our filter ever sees them. |
| `hard_cap` | `60000` | **Not enforced.** The old mid-detection abort hooked `print` in suite2p's sparsery, but suite2p 1.0 logs progress through `logging`, so it never fired; the hook (and its `HARD_CAP_ABORTED.txt` marker) has been removed. The real bound is `detection.sparsery_settings.max_ROIs` (10000). | Edit `max_ROIs` in **Edit suite2p settings…** instead. Setting `hard_cap` below `max_ROIs` prints a `[warn]` line saying it is not enforced. |

### 5.2 Cellpose (generalist segmenter, primary pass on `meanImg`)

Run on the mean image after Sparsery to recover morphologically obvious cells
that never fired enough for Sparsery to catch (`run_cellpose_pass`, defaults in
`sparse_plus_cellpose.CELLPOSE_CFG`). The pass input channel is fixed at
`cellpose_channel_input='meanImg'` (not exposed in the form).

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `cellpose_enabled` ("Run Cellpose pass") | `True` | Off = Sparsery ROIs only; the Cellpose pass is skipped (`cp_stat = []`) and the console notes it. | Untick on an offline rig with no Cellpose model. |
| `cellpose_model_path` ("Cellpose model file") | `''` | Local model file passed as `pretrained_model`; blank = cellpose's cached default model (`cpsam`; `cpsam_v2` from cellpose 4.2), downloaded (~1.2 GB) from huggingface.co on first use. | Set when the machine can't reach huggingface.co. |
| `cellpose_max_area_factor` ("Max ROI size (x typical cell, 0=off)") | `4.0` | Cellpose-pass blob cap. Drops Cellpose ROIs larger than this factor times a typical cell area: the smaller of the pass's median ROI area and a disk of the Cellpose diameter (requested, else estimated, else a nominal 30 px when auto) (`suite2p_pipeline.drop_oversized_cellpose`; the console logs how many were dropped). `0` = off. | Cellpose returns large blobs on flat or noisy regions (1-9k px where real cells were ~80 px). The cap is relative, so it adapts to each recording's cell size. Lower = stricter. The size-outlier z gate (§5.2b) still applies after the cell filter. |
| `cellpose_model_type` | `cyto2` | Selects the Cellpose model (`cyto` / `cyto2` / `nuclei`). | `cyto2` is the right generalist cytoplasm model for somatic GCaMP. **Note:** on Cellpose 4.x the model axis is ignored (only the unified Cellpose-SAM model exists: `cpsam`, or `cpsam_v2` from cellpose 4.2), so this becomes an audit label rather than a live switch. Use `nuclei` only for nuclear-localised indicators. |
| `cellpose_diameter` | `0` (auto) | Expected cell diameter in pixels; 0 lets Cellpose auto-estimate per-image. | Leave at 0 unless auto-estimation drifts. **Set explicitly** (in px) if you know your soma size and Cellpose is over/under-segmenting — pinning the diameter is the single most effective Cellpose fix. |
| `cellpose_flow_threshold` | `0.8` | Max allowed flow-field error for a mask to be kept; higher = more permissive. | **Raise toward 1.0** to keep more (possibly malformed) masks; **lower** to reject ragged segmentations. 0.8 is already slightly permissive. |
| `cellpose_cellprob_threshold` | `-1.0` | Pixel cell-probability cutoff for inclusion in a mask; lower = more inclusive (default Cellpose is 0). | At −1.0 this is deliberately more inclusive than stock Cellpose, so dim cells get masks. **Raise toward 0 or above** if Cellpose is producing bloated/merged blobs; **lower** to grab even fainter cells (the merge step and CNN filter both backstop the extra junk). |

**Generation stamps** (`core/generation.py`). Every detection or rebuild of the full dF/F writes a new id to `r0p7_dff_build.json` before it overwrites anything, marked complete once the dF/F is written; every filtered dF/F write (detection, Promote, Retrain, Apply keep rule) stamps `r0p7_filtered_generation.json` with a hash of the frozen keep mask plus that id. Tab 4 stamps its low-pass / derivative memmaps with the generation it read and an id for that run (`r0p7_lowpass_generation.json`), Tab 5 its event sheets in `calliope_summary.xlsx` with that Tab 4 run (`r0p7_events_generation.json`), Tab 6 each exported cluster folder (`generation.json`). A stage marks its stamp *pending* while it overwrites data, so a crash in between is refused rather than misread. Tab 4 (compute, preview, figures), Tab 5 (run + heatmap export), Tab 6 (compute, export + reload), Tab 7 (cluster lists + event windows), **Open run folder…**, the batch zero-cell skip and NWB export check the stamps and refuse a mismatch, naming the tab to re-run; nothing is deleted. Runs made before stamps existed are accepted as before until a stamped rewrite changes their cell set or dF/F; a stamp file that can't be read is refused.

**Model preflight.** Before Run, `suite2p_pipeline.cellpose_model_problem(cfg)` checks the model (skipped when both `cellpose_enabled` and `enable_sam_vcorr_pass` are off; the SAM-on-Vcorr pass uses the same `cellpose_model_path`): a set `cellpose_model_path` that doesn't exist is a hard error (cellpose would otherwise silently swap in `cpsam`); an un-downloaded default model (`cpsam`, or `cpsam_v2` from cellpose 4.2) asks "Download it during this run?" (No cancels). A model-load failure mid-run raises a message explaining the offline/proxy options (copy a `cpsam` file into the model dir, set the model file, or untick the Cellpose pass).

### 5.2b Cell filter (keep rule and size gate)

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `cellfilter_source` ("Keep rule") | `cell filter` | `cell filter` keeps ROIs with CNN prob >= `cellfilter_threshold`; `suite2p iscell` keeps Suite2p's own picks. See the Keep rule paragraph after Step 3. Also a batch-row param. | Switch to `suite2p iscell` when the bundled filter does not suit your data. |
| `cellfilter_threshold` ("Keep if cell prob >=") | `0.5` | CNN probability cutoff, 0-1 (used by `cell filter` only). Also a batch-row param. | Lower it if the cell filter keeps far fewer ROIs than Suite2p's iscell. |
| `size_outlier_z` | `4.0` | After the CNN, drop kept ROIs whose robust z of `log(npix)` (median/MAD over kept ROIs) exceeds this. One-sided: only too-big ROIs. Skipped with < 10 kept ROIs. `0` disables. Also in Tab 0 under "2. Detection - Cell filter". | Catches huge sparsery blobs the CNN lets through. At 4.0 an ROI must be roughly 5-6x the median area (depends on spread) to be cut. **Lower (3)** = more aggressive; **0** = opt out. The root fix for blobs is still `spatial_scale` (§5.1); this is the backstop. |

### 5.3 Merge (Cellpose → Sparsery overlap drop)

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `max_overlap` | `0.3` | A Cellpose ROI is **dropped** if more than this fraction of *its* pixels are already covered by a Sparsery ROI (`sparse_plus_cellpose.merge`). | This is the de-duplication aggressiveness between the two detectors. **Lower (e.g. 0.1)** = drop Cellpose ROIs at the slightest Sparsery overlap (favour Sparsery, fewer duplicates); **raise (e.g. 0.5)** = keep Cellpose ROIs that substantially overlap a Sparsery cell (more ROIs, risk of near-duplicates). 0.3 keeps a Cellpose cell unless it's mostly the same footprint as one Sparsery already found. |

### 5.4 Cellpose-SAM (Tier 2) — optional second pass on `Vcorr`

Off by default. When enabled, after the Sparsery + cyto2 passes the runner runs
Cellpose-SAM (`model_type='cpsam'`, **requires cellpose ≥ 4.0**) on the
correlation image `Vcorr` to recover *silent* cells, then filters that pass
against Sparsery and the kept primary-pass ROIs and tags survivors `_source='cellpose_sam'`
(the SAM block in `sparse_plus_cellpose.run`). See §2 Step 1 for the full mechanism.

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `enable_sam_vcorr_pass` | `False` | Master switch for the SAM pass on `Vcorr`. | Turn on to recover cells that are morphologically real but were too quiet for Sparsery and too dim on the mean image for cyto2 — `Vcorr` highlights pixels that co-fluctuate, so even rare-firing cells show up. **Costs 1–2× detection time** and downloads a ~1 GB checkpoint on first use. **Silently no-ops on cellpose 3.x.** |
| `sam_flow_threshold` | `0.8` | Same as `cellpose_flow_threshold` but for the SAM pass. | Tune only if the SAM pass over/under-segments `Vcorr`; defaults inherit from the primary pass. |
| `sam_cellprob_threshold` | `-1.0` | Same as `cellpose_cellprob_threshold` but for the SAM pass. | Lower to grab fainter correlation blobs; raise if SAM is hallucinating cells out of correlated neuropil. |

### 5.5 dF/F (neuropil correction + baseline)

Consumed by `_run_dff` → `core.detection_run.compute_dff_memmaps`. The baseline-mode radio and the
first-N-minutes value are separate Tk vars (§2 Step 2); the knobs here are the
`PARAM_SPEC` portion.

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `fps_override` | `0.0` | Frame rate. **0 = read it from the TIFF metadata** (ImageJ / ScanImage / OME; see §1), and only if none is found use the 15.08 Hz fallback (with a warning and, outside batch, a confirmation prompt); a non-zero value sets fps for the dF/F math **and** is passed to `sparse_plus_cellpose.run(fps_override=...)`, so suite2p's `fs` (deconvolution timing) and `ops.npy['fs']`, which Tabs 4-8 read, use it too. | **Always set this to your true frame rate.** It scales every time-domain quantity downstream: the rolling-window length (`win_sec × fps`), the first-N-min frame count, and (via `ops.npy['fs']`) Tab 4's low-pass cutoff and SG derivative `delta=1/fps`. A wrong fps silently mis-scales every later tab. |
| `neuropil_coef` | `0.7` | The `r` in `F_corr = F − r·Fneu`; fraction of the neuropil trace subtracted (Chen et al. 2013). | 0.7 removes ~70% of out-of-focus contamination, the field standard. **Raise** if traces still show obvious neuropil bleed-through (shared slow waves across all cells); **lower** if subtraction is over-correcting bright cells into negative dF/F. Note the on-disk `r0p7_` filename prefix is hardcoded by downstream tools and does **not** change when you change `r` — only the math does. |
| `perc` | `10` | Baseline percentile of the sliding `percentile_filter` in **rolling** mode. **Ignored in first-N mode** — `first_n_min_df_over_f_1d` always uses the *mean* of the baseline window and accepts `perc` only for call-site symmetry. | The "what counts as baseline" knob for rolling mode. **Lower (e.g. 5)** chases the trough of the trace (good if cells are active most of the time and the 10th pct is still riding events); **raise** for very quiet cells where a low percentile sits in noise. Switch to first-N mode if you want a plain mean baseline instead. |
| `win_sec` | `45.0` | Rolling-mode only: width (s) of the sliding percentile window for `F0[t]` (`utils.robust_df_over_f_1d`). | **Ignored in first-N mode.** Window must be wider than your longest real event or it will track the event and flatten it. **Shorten** to follow faster baseline drift (bleaching, swelling); **lengthen** if long events are being eaten by the baseline. |

### 5.6 Pixel-scale (µm calibration) and GPU

Pixel-scale knobs are resolved by `core.scale.resolve_pix_to_um`
after detection (`core.detection_run.stamp_pix_to_um`, via `core.scale.resolve_pix_to_um`) and written to
`plane0/calliope_calibration.npy`, so Tabs 6 (spatial cluster map) and 8
(per-event order maps) and the detection scale bar render in µm with no
further input (`utils.load_pix_to_um`, which falls back to a legacy
`ops['pix_to_um']` when the calibration file is absent). **Priority:
`um_per_pixel` > `scope_zoom`; with both at 0 nothing is written, so any
pre-existing calibration (`calliope_calibration.npy`, or a legacy
`ops['pix_to_um']` in old folders) is kept.** Leave both at 0 to skip
calibration and render in raw pixels (no scale bar).

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `scope_zoom` | `0.0` (skip) | Microscope zoom factor. Computes `pix_to_um = (fov_um_reference / zoom) / Lx`. | Use this if you log the scope's zoom but not a direct µm/px. Needs `fov_um_reference` set correctly for your rig. Ignored if `um_per_pixel` is set. |
| `fov_um_reference` | `3080.90169` | FOV width (µm) at 1× zoom, used only by the `scope_zoom` path. | **Rig-specific — the default is the lab's two-photon scope.** If you use the zoom path on a different microscope you *must* set this to your own 1× FOV width, or every µm axis and scale bar will be wrong. No effect when using `um_per_pixel`. |
| `um_per_pixel` | `0.0` (skip) | Direct calibration in µm per pixel; **wins over `scope_zoom`**. | The cleanest option if you've measured it (e.g. from a calibration slide). Set this and you can ignore the zoom/FOV pair entirely. Must be > 0. |
| `use_gpu_dff` | `True` | Route the dF/F through the CuPy GPU path (`detection_run._maybe_run_dff_gpu`; Tab 3 logs why it fell back). | Leave on for speed. **Auto-falls back to CPU** if CuPy is missing, the import fails, or the baseline mode is `rolling` (GPU only implements the first-N-min mean baseline). Results are identical to CPU; this is purely a speed switch. |
| `gpu_roi_chunk` | `0` (all) | Split ROIs into chunks of this size on the GPU to bound VRAM (0 = process all ROIs at once). | Only touch if the GPU path OOMs on a large recording. **Set a positive chunk** (e.g. 500) to trade a little speed for a smaller peak VRAM footprint. No effect on the CPU path. |

### 5.6b QC and Re-detect

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `zdrift_qc` | `True` | Runs the post-detection z-drift QC (§2 Step 8). | Turn off to skip the PCA pass on very large recordings. Existing `zdrift_*` files are left in place. |
| `keep_registration_cache` | `False` | Keeps `_shared_reg/.../data.bin` after detection (§2 Step 5). | Turn on while iterating on detection params (e.g. a forced `spatial_scale`) so each re-detect skips the ~5 min re-registration. Costs ~13 GB of disk per recording. |

### 5.7 Raw suite2p settings (escape hatch)

The **Edit suite2p settings...** button (`_on_edit_suite2p_settings`) is *not*
part of `PARAM_SPEC`. It flattens the full
`calliope_settings.build_base_settings()` tree into a spec, shows **every leaf**
of suite2p 1.0's nested `settings` schema (not `db`: file lists, `nplanes`,
`nchannels` and the rest of the db half come from
`calliope_settings.build_base_db()` and are not editable here), and deep-merges your edits on
top of the in-source defaults for the session (`self._settings_override`, passed
to `spc.run(..., settings_override=...)`). It forwards **arbitrary suite2p settings**
— anything in that tree (registration block size, `nonrigid`, `nbins`,
`do_regmetrics`, etc.) you can set here.

Use it for the registration/extraction knobs CalLIOPE does not curate above:
e.g. re-enable the PC registration-quality metrics (`run.do_regmetrics`, off by
default to avoid a ~5 GB transient — see §2) or adjust non-rigid block size.
**Gotchas:** these are raw suite2p fields with no CalLIOPE validation, the
overrides are **session-only** (lost on app restart, not written to a row's
`params`), and they apply at the `run_s2p` boundary only — they do **not**
override the curated `PARAM_SPEC` knobs above, which are applied separately. An
empty dialog (no changes) resets to the in-source defaults.

---

## 6. Curation popout (click an ROI on panel 2)

Module: `tabs/suite2p/curation_popout.py`. The standalone equivalent is `src/calliope/scripts/roi_curation_app.py`. Single-instance per plane0 — clicking a different ROI swaps focus on the existing window.

Panels (the layout depends on which background images the recording carries):
- **Top row:** one panel per available background, in `CurationPopout._KNOWN_BACKGROUNDS` order — Mean, Mean (enhanced), Max projection, Correlation (`Vcorr`), Reg. ref (`refImg`), Mean ch2. Each shows the ROI's pixels scattered in red with a yellow locator box around its bbox. The max projection is padded back to full frame using `ops['yrange']` / `ops['xrange']`. The first panel's title carries the recording id. A final **ROI footprint** panel (axis-equal scatter for shape inspection) closes the row.
- **Bottom row:** the ΔF/F trace from `r0p7_dff.memmap.float32` (the full all-ROI memmap, not the filtered one, so cell-filter rejects are still inspectable).

Controls:
- **Cell (1)** / **Not a cell (0)** flip iscell.npy in place and upsert a row in `cellfilter.config.LABELS_CSV` (default the in-project `calliope/data/cellfilter_labels.csv`; columns `plane0_path, recording_ID, ROI_number, user_defined_cell, timestamp_iso`; one row per labelled ROI, so a re-flip replaces its row) so the next training run picks up the new labels. Tab 3's panels 2 + 3 repaint immediately to reflect the new keep set.
- **Retrain cell filter** stays disabled until the user has flipped at least one ROI's classification this session. On click it opens a Retrain dialog: **Fine-tune the selected checkpoint** (default) vs **Train from scratch**, an opt-in **Count the kept ROIs I didn't flip on labelled recordings as cells** (for when you only rejected the bad ones; anything you missed is learned as a cell), and an optional **re-apply folder** whose finished recordings are all re-predicted with the new model afterwards (Tab 3's keep rule, hand labels kept, filtered dF/F memmaps rewritten; a changed cell set gives the filtered dF/F a new generation stamp, so that recording's old Tab 4 / 5 / 6 outputs are refused until re-run, see **Generation stamps** below). On **Train** it spawns a worker thread that runs `cellfilter.train.main()` (up to ~40 epochs); the GUI stays responsive and the popout's flip buttons stay enabled (the trainer reads the CSV at start, so further mid-training flips land in the *next* round). Fine-tune **warm-starts** from the checkpoint currently selected in Tab 3's checkpoint field (by default the bundled `cellfilter_best.pt`) at `config.WARM_START_LR` (1e-4); from-scratch (forced when that field is empty or the file is missing) uses random init at `config.LR`. When training writes a new `best.pt` (to `cellfilter.config.CHECKPOINT_DIR`), Tab 3's checkpoint field is switched to it so later **Run detection** passes use the retrained model (Browse... switches back). The popout then re-predicts the current recording with Tab 3's live keep rule and `size_outlier_z` (so `0` = off is honoured), re-imposes its hand labels on the new mask, and fires the same `(-1, -1)` sentinel as Promote: Tab 3 reloads the keep mask and rewrites the filtered dF/F memmap to the new cell set (downstream results still need a re-run). If validation AUROC is never defined (validation split lacks a class) no `best.pt` is written; the popout warns and neither re-predicts nor switches the checkpoint. The trainer applies dihedral-group spatial augmentation (H/V flips + 90/180/270 rotation) and additive trace noise on the train split — tuneables live in `cellfilter/config.py::AUG_*`. Validation stays un-augmented so per-epoch val AUROC remains comparable across runs and against the bundled checkpoint.
- **Promote to filter mask** stays disabled until the user has flipped at least one ROI this session -- unless the filtered dF/F no longer matches the saved keep mask when the window opens (e.g. an earlier Promote's rewrite failed and was cancelled, or Panel 3 shows the [!] drift), in which case it starts enabled (hover tip says so) and a click with nothing flipped first asks to confirm, naming the old -> new kept-ROI count and that Tab 4/5/6/7 results will need re-running, then rewrites the filtered dF/F to the saved mask. If nothing has drifted it just says the filtered dF/F already matches. The standalone curation app never does this resync. On click it overlays the flipped indices onto `predicted_cell_mask.npy`, preserving CNN predictions for un-touched ROIs. Use this when you want manual flips to take effect downstream (Tab 5/6/7, cross-correlation) *without* the cost of a full retrain. If `predicted_cell_mask.npy` does not yet exist (cell-filter never ran on this recording), the file is created from `iscell.npy[:, 0]` with the flips applied.
  - **Memmap rewrite + refresh (important for reloaded runs).** Updating `predicted_cell_mask.npy` alone is *not* enough on a completed/reloaded run: the filtered dF/F memmap `r0p7_filtered_dff.memmap.float32` is column-sliced to the keep mask that was live when it was written, and readers anchor to `r0p7_cell_mask_bool.npy` (the WinError-8 fix in `core.utils.resolve_filtered_mask`), so a changed prediction mask is ignored until the memmap is rewritten. Promote therefore re-runs `_run_filtered_dff` — re-slicing from the full-ROI source `r0p7_dff.memmap.float32` so both removed *and* re-added cells take effect — then re-publishes the `plane0` channel so memmap-reading tabs (e.g. lowpass `n_kept`) refresh immediately. This is a no-op when the source/filtered memmaps don't exist yet (nothing downstream to refresh). **Windows lock:** downstream tabs hold open memmap handles on the filtered file (Tab 7's `_dff_cache`, Tab 6's `self._dff` — both opened by the reload flow's `_on_reload_inputs` / `_on_reload_clusters`), and an open mapping locks the file on Windows, so the `mode="w+"` truncate would fail with `PermissionError`. `_regenerate_after_promote` calls the new `AppState.release_memmaps()` channel *before* the rewrite — Tab 7 nulls `_dff_cache` (lazy reopen on next xcorr run) and Tab 6 nulls `self._dff` (repopulated on next Run/Reload) — then `gc.collect()`s to free transient mappings before truncating. If a residual lock remains, a Retry/Cancel dialog asks the user to close whatever still holds the file (e.g. a standalone Tab 6 window) and Retry; each retry drops the handles again and re-slices from the mask already on disk, so hand promotions survive ("Apply to this recording" would replace them). The dialog is modal, so to close an in-app popout first: Cancel, close it, then click **Promote to filter mask** again with nothing new flipped, which retries just the rewrite. Until the rewrite succeeds, Tabs 4-8 use the old cell set, or refuse the file if the failed write got partway (pending generation stamp). **Unchanged Promote:** when the filtered dF/F is already current and frozen to exactly the mask the rewrite would use (flips undone before Promote, or a second click with nothing pending), the rewrite is skipped entirely -- no memmap release, so Tab 6 keeps its in-memory linkage. A curation window left open after Tab 3 switched recordings never rewrites the recording Tab 3 now shows: its Promote warns instead (reopen that recording and Promote again). **Caveat:** already-computed downstream *results* (Tab 5 events, Tab 6/7 clusters, cross-correlation) are not recomputed — re-run those stages to reflect the new cell set.
- **Show 1 Hz lowpass** overlays a 1 Hz order-2 **zero-phase** Butterworth (`utils.lowpass_zero_phase_1d`) on the raw ΔF/F trace, so its peaks line up with the raw ones. It is a preview only; the pipeline's own low-pass (Tab 4) is causal. Toggle state persists across ROI switches — flip it on once and it stays on for the rest of the queue. Silently skipped on traces with non-finite samples (sosfilt is IIR and would propagate NaN).

Keybinds: `1` = cell, `0` = not a cell, `Esc` = close.

---

## 7. Re-implementation checklist

1. Wire up Suite2p (https://github.com/MouseLand/suite2p) and Cellpose (https://github.com/MouseLand/cellpose). The merge needs a per-ROI footprint set (each cell knows its `xpix`, `ypix`, `lam`).
2. Compute the union with the overlap drop: for each Cellpose ROI, if any Sparsery ROI shares >`max_overlap` of its pixels, discard the Cellpose ROI; otherwise append it to the final ROI list.
3. Implement both dF/F baselines:
   - **Rolling**: `scipy.ndimage.percentile_filter(F_corr, size=(45·fps)|1, percentile=10, mode='nearest')`, eps = `max(percentile(F0, 1), 0.1·scale, 1e-9)`, where `scale = max(|median(F_corr)|, std(F_corr))`.
   - **First-N-minute**: scalar `F0 = mean(F_corr[:N_baseline])` (not a percentile — `perc` is ignored here) where `N_baseline = round(baseline_min · 60 · fps)`; eps = `max(F0, 0.1·scale, 1e-9)` (same `scale`; the floor stops a baseline at or below zero from sending dF/F to ~1e12).
4. Train (or load) a small CNN that takes the dF/F + footprint of an ROI and outputs `P(real cell)`. Save mask and prob to `predicted_cell_mask.npy`, `predicted_cell_prob.npy`. Fall back to `iscell.npy[:,0] > 0` if no model.
5. Slice the dF/F memmap by the keep mask in chunks (≤ 4096 frames at a time) to write `r0p7_filtered_dff.memmap.float32`.
6. Honour the on-disk filename conventions exactly — every later tab and figure script reads `r0p7_filtered_dff.memmap.float32` and `predicted_cell_mask.npy` by name.


## UI affordances

Tab 3 inherits the global customtkinter dark theme from `pipeline_gui`.

- **Resizable console.** The "Suite2p console" (Panel 1, top) carries a draggable handle below it — drag down to grow the log without squeezing the detection panels beneath; the scrollable tab body absorbs the extra height.
- **Detection panels** (2: raw ROIs, 3: after cell-filter mask). Matplotlib figures keep their white facecolor; toolbars are dark-skinned.
- **Click an ROI** on the detected-ROIs panel to open the **CurationPopout** (`CurationPopout`) — resizable Toplevel that displays one panel per available background, a footprint panel and the ΔF/F trace and lets the user re-label cells / retrain the cell-filter.
- **Edit suite2p settings...** opens a second `AdvancedDialog`-style popout for arbitrary suite2p `settings` overrides; "Advanced..." opens the standard PARAM_SPEC form.
- **Export figures.** Re-renders the detection ROI-overlay panels (`all_rois.{png,svg}`, `kept_rois.{png,svg}`) into `<save_folder>/calliope_figures/detection/` and drops a `manifest.json` next to the per-stage figures dirs at `<save_folder>/calliope_figures/manifest.json`. Manifest fields: `rec_id`, `created_at_iso`, `calliope_git_sha`, `gcamp_variant`, `tau`, `fs`, `n_cells_kept`, `n_cells_total`, `cellfilter_ckpt_path`, `cellfilter_ckpt_sha256`, and the full Tab 3 `params` dict. The button is enabled the moment `_final_plane0` is set (i.e. after "Run detection + cell filter" or "Load existing panels") and refuses to run while the CurationPopout has un-promoted flips (`CurationPopout.has_pending_promotion()`) — otherwise the exported figures would reflect a stale keep mask. For the full per-stage figure set (lowpass + events + clusters + xcorr + spatial), drive the recording through Tab 0 with **Save figures during batch** on — it calls each tab's figure export after that tab's stage and writes the `calliope_figures/<stage>/` tree plus manifest.

- **Export NWB.** Writes a DANDI-style `.nwb` for the recording. Enabled once a run finishes or after "Load existing panels"; clicking it opens a save dialog. The file contains an ImagingPlane (frame rate, indicator, tau, neuropil coef, pixel size when known), a PlaneSegmentation with per-ROI sparse pixel masks (`pixel_mask` rows `(x, y, weight)`, the Suite2p `ypix`/`xpix`/`lam`; dense image masks ran out of memory on large recordings; files from v1.0.1 carried `image_mask` instead; to get a dense mask, allocate an `(Ly, Lx)` array of zeros and set `img[y, x] = weight` for each pixel-mask row -- pynwb 3.1's `pixel_to_image` sizes its output from the pixel list, not the frame) plus cell columns (`iscell` = suite2p accept label incl. curation, `iscell_prob` = suite2p classifier probability, `cellfilter_prob` = CalLIOPE cell-filter probability, `kept` = the keep mask downstream stages used, from `r0p7_cell_mask_bool.npy`, else `predicted_cell_mask.npy`; each only when its file is present) and an ROI source column, Fluorescence / Neuropil / DfOverF `RoiResponseSeries`, an OASIS deconvolved spike-estimate series, and — when present — population event windows read from `calliope_summary.xlsx`. Imaging metadata is read from `meta.json`. Subject demographics are placeholders: the button and the batch export never supply them; pass `subject_metadata=` to `core.nwb_export.export_recording_to_nwb` from a script for DANDI-bound files. NWB support is an optional dependency (`pip install 'calliope[nwb]'`, which pulls in pynwb + nwbinspector); if pynwb is not installed the button shows a message and does nothing.
