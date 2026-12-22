# CalLIOPE — Pipeline Walkthrough 

**CalLIOPE** = **Cal**cium **L**ive-imaging **O**utput **P**ipeline for **E**piletiform-recordings.

This document is a high-level tour of the GUI for someone who has taken intro neuroscience but is new to calcium imaging analysis. It explains, for each of the eight tabs, **what biological signal we're chasing, what the tab does to the data, and why a working neuroscientist would care about the result**. The deeper "how the math works" lives in the `README.md` inside each tab's folder.

---

## What's in the input file?

Every analysis starts from a multi-page TIFF: a stack of 2D images captured at ~15 frames/second by a two-photon microscope. Each pixel reports the brightness of a calcium-sensitive fluorescent protein (a **GCaMP** or similar GECI) in a small chunk of brain tissue. When neurons fire, intracellular Ca²⁺ rises, GCaMP brightens, and that pixel gets brighter. So **brightness over time at a neuron's location = a proxy for neural firing**.

The recordings here are from human/animal brain slices in conditions that drive **epileptiform** activity (synchronized seizure-like bursts). The whole pipeline is designed to answer questions like:

- Which cells fired, and when?
- Were they synchronised? In what spatial pattern?
- Did one population consistently lead another?
- Did seizure-like population events have a stereotyped propagation pattern?

---

## The pipeline at a glance

```
TIFF stack
   │
   ▼
[1] Import ─────── check the recording (TIFF, HDF5, NWB), build mean image and QC GIF
   │
   ▼
[2] QC Preview ── animated GIF + mean image with circles around the candidate cells
   │
   ▼
[3] Suite2p Detection ─── find ROIs (cell footprints), extract raw fluorescence,
                          compute dF/F (relative change in brightness),
                          apply a learned cell/non-cell classifier
   │
   ▼
[4] Low-pass filter ─── smooth each ROI's dF/F to suppress shot noise and
                        compute its first time-derivative (rate of brightening)
   │
   ▼
[5] Event detection ─── find when each cell fires (per-ROI onsets) and
                        find population-wide events (when many cells fire together)
   │
   ▼
[6] Clustering ─── group cells whose dF/F traces co-vary (similar activity = similar ensemble)
   │
   ▼
[7] Cross-correlation ─── for each pair of clusters, ask "does cluster A lead cluster B,
                          and by how much?" — both across the whole recording and within
                          each detected event
   │
   ▼
[8] Spatial propagation ── per event, paint a map of who fired earliest (cyan) → latest (red)
                           and click through events one at a time
```

Each stage writes its outputs to disk so later tabs can re-load without recomputing.

**Startup tab.** The app opens on the last tab picked in the sidebar (stored in `~/.calliope/last_tab`); on first launch it opens on Tab 1.

**Reopening a finished run.** The sidebar's **📂 Open run folder…** button reloads an entire recording in one click: pick the recording folder and Tabs 1-8 are rebuilt fresh (so no tab keeps drawings from the previous recording) and repopulate in dependency order (QC movie + mean → detection ROIs/traces → lowpass → events → clusters → cross-correlation), no recompute. The view lands on the first stage that loaded (QC, else detection). Next to it, **📥 Import Suite2p output…** builds a CalLIOPE run from an existing Suite2p result (pick a `Fall.mat`, or `ops.npy` inside a plane0 folder), computes dF/F and the cell filter, and opens it the same way. Each tab still has its own *Reload from folder…* button for loading a single stage in isolation; the sidebar button is the "open the whole run" shortcut. One stage is special — event detection's results are never written to disk, so they're recomputed from the lowpass memmaps using the **saved params from the run's `manifest.json`** (not the current GUI settings) so the reloaded events match the original run. If the manifest lacks event-detection params (e.g. a hand-run recording whose manifest was last overwritten by a later stage) or was produced by a different CalLIOPE version, the load summary says so. It also warns when the cell filter's current kept-ROI count (what Tab 3 paints) differs from the count frozen into the filtered memmaps (`r0p7_cell_mask_bool.npy`, what Tabs 4–8 read; `utils.pipeline_mask_count`), and Tab 3's *After filter* panel title flags the same mismatch with `[!] downstream tabs use n = …` — re-run Tab 3's *Filtered dF/F* to resync. Implemented in `core/run_loader.py` (folder inventory) + `PipelineApp._on_open_run`.

When reopening a run, the reader tabs (lowpass, clustering, cross-correlation) resolve the cell-filter keep mask by **anchoring to the on-disk column count of the filtered memmap** (`utils.resolve_filtered_mask`), not the live `predicted_cell_mask`/`iscell`. This is what lets a run reopen cleanly even if curation drifted the cell mask after the memmaps were written: a live-mask `N_kept` would request a wrong-shaped mapping and Windows would raise `[WinError 8] Not enough memory resources` (lowpass) or the clustering spatial map would fail its `len(stat) != N` guard with **"Spatial unavailable (stat / dF/F mismatch)"**. If the mask drifted past every saved candidate, the loader now raises a clear "re-run Tab 3/Tab 4" error instead of a cryptic WinError.

A separate **Tab 0 (Batch runner)** sits in front of all of this and chains the same per-stage code paths headlessly across many recordings — see the next section.

---

## Tab 0 — Batch runner

**What it does (operationally).** Tab 0 is a queue runner. You point it at a working directory, click *Scan*, and it auto-creates one row per recording file (TIFF, HDF5 or NWB) at the configured search depth (multiple files in the same folder each get their own row; use **Merge selected** afterwards if they're actually one multi-file recording). Each row holds an identifier (defaults to the TIFF's stem, with the parent folder appended on collision), a list of TIFFs, and a per-row parameter override dialog. Hit **Run all** and the runner drives the interactive Tabs 1, 3, 4, 5, 6, 7, 8 themselves, one stage at a time (`BatchTab._stage_<stage>` methods: preprocess → detection → lowpass → event_detection → clustering → crosscorrelation → spatial_propagation), applying each row's params to the live tab and waiting for that tab's "done" signal on the shared `AppState` bus before moving on. So a batch runs exactly the code the GUI runs. (`core.batch_pipeline.run_recording` is a separate headless chain over `core.preprocessing.run_preprocess` → `core.detection_run` → `core.lowpass_run` → `core.event_detection_run` → `core.clustering.run_clustering` → `core.crosscorrelation.run_crosscorrelation` → `core.spatial.render_spatial_event_figures`; the GUI batch does not call it.)

The per-row **Edit parameters** button opens a unified Advanced dialog with every PARAM_SPEC entry from Tabs 1 + 3 + 4 + 5 plus the clustering / xcorr knobs (84 in total), grouped in pipeline order: `1. Import - …` → `2. Detection - …` → `3. Low-pass - …` → `4. Events - …` → `5. Clustering` → `6. Cross-correlation` → `7. Pipeline-wide`. The top-level **Apply settings to selected** button opens the same dialog and writes its output into the params of the **checked** rows only — the same selection the **Merge selected** button reads. A **Select all** button next to it ticks (or unticks) every row's checkbox in one click, so applying settings to the whole queue is just Select all → Apply settings to selected. Per-row **Edit parameters** dialogs are only needed when one recording wants different settings.

**What lands on disk.** For each row, every figure each tab would normally show in the GUI is rendered headlessly to PNG under `<output>/<recording_id>/calliope_figures/<stage>/` (subfolders: `preprocess`, `detection`, `lowpass`, `event_detection`, `clustering`, `crosscorrelation`, `spatial_propagation`). The queue + per-row params snapshot to `<output>/calliope_batch.json` on every Run All so closing the GUI doesn't lose the work; a **Reload queue** button restores it. After every Run All, `<output>/batch_report.csv` summarises status / duration per stage per recording, with continue-on-error semantics so one bad recording doesn't stop the queue.

**Genuinely-noise recordings.** A recording that is just noise can finish detection with zero ROIs surviving the cell filter — `detection_run.compute_filtered_dff` then writes no `r0p7_filtered_dff.memmap.float32` and the lowpass stage has nothing to read. Both Tab 0 and the separate headless `core.batch_pipeline.run_recording` detect this right after detection (Tab 0: `_detection_has_no_rois`; headless: `batch_pipeline._no_rois_survive`), skip `lowpass`…`spatial_propagation`, and record the recording with status **`no_rois`** (downstream stages `skipped`). The detection folder + figures that were produced are still finalized to the output dir. Without this guard the GUI batch would stall indefinitely at the lowpass stage on the first noise recording.

**Recordings with no events.** The same stall class hits cross-correlation: when event detection finds zero population events, the xcorr tab's per-event run (`_on_run_per_event`) bails early without publishing `set_xcorr_ready`, so the GUI batch's two-step crosscorrelation counter would hang forever. `_stage_crosscorrelation` now checks `xc._event_windows` after the full-recording xcorr completes and, when empty, advances straight to stage-done — the full xcorr (which needs no events) still runs and its figures are kept. The headless `crosscorrelation.run_crosscorrelation` already guarded this (`if event_windows is not None and len(event_windows) > 0`), so only the GUI driver needed the fix.

**Single-ROI recordings (clustering).** Clustering needs ≥2 ROIs — hierarchical linkage is undefined for one trace (`pdist` on a single column raises *"the number of observations cannot be determined on an empty distance matrix"*). A 1-ROI recording clears detection/lowpass/events but would crash there. After event detection the driver checks `_kept_roi_count(plane0)` and, when `<2`, skips clustering + cross-correlation (marked `skipped`) and jumps straight to spatial propagation, so the row still finishes. `core.clustering.ward_linkage` (one implementation, re-exported to the GUI by `tabs/clustering/logic.py`) also raises a clear `ValueError`, and the headless runner applies the same skip.

**The systemic safety-net (any worker crash fails-and-continues).** Underlying all three cases above: the GUI batch driver triggers each stage's tab worker, then waits on a one-shot AppState "ready" signal. If a worker thread raises *before* publishing that signal — for *any* reason (low data, GPU OOM, a bad TIFF) — there is nothing to wait on and the queue would hang. Each analysis tab's `_on_error` now calls `gui_common.report_stage_error(self.state, msg)`, which publishes the failure on `AppState`'s stage-error channel (and suppresses the tab's blocking modal while `state.batch_active`). The driver subscribes to that channel and calls `_fail_stage` the moment a worker errors, sharing the one-shot guard with the ready path. So the proactive skips above keep the common low-data cases *clean*, while the safety-net guarantees the queue can never silently stall on an unexpected worker failure.

**RAM out-of-memory auto-retry.** Building on that safety-net: when `_fail_stage` sees a memory-allocation error (`_is_oom_error` — `MemoryError` / numpy *"Unable to allocate"* / CUDA-CuPy *"out of memory"*), it doesn't just fail the row — it **re-runs the whole recording from preprocess with progressively lower resource settings**, up to 2 attempts. The conservative profile (`_apply_resource_profile`, applied each stage in `_begin_stage` based on `row._oom_attempt`) turns the suite2p `batch_size` down via the adaptive sizer's `conservative_scale` (×0.5 then ×0.25), disables GPU for dF/F + xcorr, drops `nbins`, and coarsens the preprocess QC downsample (its one un-streamed buffer). The failed attempt's partial outputs are torn down race-free (mirror stopped, scratch + partial HDD rmtree'd) before the row is re-queued at the front, and the overrides are snapshotted/restored so they never leak into later normal rows. Disk-full is deliberately *not* retried (smaller batches can't free disk). Preprocess is itself largely OOM-safe (single-TIFF shift checks free RAM first and streams files that won't fit, else falls back on `MemoryError`; the grouped path is already streaming), so re-running from it is safe even though RAM OOM almost always originates in detection/suite2p.

**Optional fast-disk routing.** A **Scratch dir (SSD)** field next to the output folder accepts a path on a fast drive (NVMe / SSD). When set, every recording does its intermediate I/O on scratch. A daemon thread per row polls scratch every 2 s and copies new/changed files to HDD throughout the row's pipeline computation; at row end the mirror is signaled to stop, drains the last few writes, repoints `AppState.plane0` / `AppState.result` / tab-local caches to HDD, and `rmtree`s scratch.

Whether scratch and output share a physical drive (detected via `os.stat(...).st_dev` at Run All start) determines a single setting: **two-drive layout** runs the mirror unthrottled (SSD reads and HDD writes don't compete when they're on separate drives); **single-drive layout** throttles the mirror to ~10 MB/s (`SINGLE_DRIVE_FINALIZE_RATE_BYTES_PER_SEC`) so it can't starve the active stage's reads on the same physical drive. The mirror skips known intermediates (`data_raw.bin`, `sparsery_pass/`, `cellpose_pass/`, `*.tmp`) and defers files whose mtime is < 1 s old (in-flight writes). The finalize runs in a daemon thread so the next recording's preprocess can start on scratch (SSD writes) immediately while the previous row's bulk SSD→HDD copy drains in the background; `_batch_finish` waits for every in-flight copy to join before writing `batch_report.csv` so the report's plane0 paths always point at files that exist on HDD. Hardlinks between `_shared_reg/data.bin` and per-pass `data.bin` are preserved across the copy so the destination drive doesn't double-bill the registered movie. The slow output folder still receives the same outputs as before (including `_shared_reg/`, so a manual GUI re-run still skips re-registration); leave the field blank to write directly to the slow drive.

**What to save (output footprint).** A **What to save** group (preset + three checkboxes, just under **Save figures during batch**) controls which large artifacts each recording keeps. The ROI arrays (`F`/`Fneu`/`spks`/`stat`/`iscell`/`ops`) and the dF/F + low-pass memmaps are **always kept** — every tab needs them to render. The **Keep everything** preset (default) preserves today's behavior; **Bare minimum (Calliope-only)** drops the registered `data.bin` and any copies of the original (used only for re-running detection, not for rendering). The three checkboxes — **Keep suite2p registration (`data.bin`)** (default on), **Keep copies of the original** (default on), **Archive raw TIFF (compressed)** (default off) — can be fine-tuned individually after picking a preset. Dropping registration means detection can't be re-run without re-registering; dropping the copies means re-running detection needs the original files. The dropped artifacts are still produced during the run (detection consumes them) then pruned at row finalize from both scratch and the HDD output, with the mirror skipping them so they're never copied across. Toggles are session-only (not persisted), matching **Save figures**. See `tabs/batch/README.md` for the full artifact map.

**Why it matters.** Sitting in front of the GUI to drive 78 recordings through seven tabs each is unscalable. Tab 0 lets you set sensible defaults once, queue everything overnight, and come back to a folder of figures and a CSV report you can sanity-check the next morning.

→ See `tabs/batch/README.md` for the row state machine, the JSON-persistence schema, and the scratch / mirror finalize.

---

## Tab 1 — Import

**What it does (biology-first).** Tab 1 tells CalLIOPE where a recording is. It accepts TIFF, HDF5 and NWB, checks every frame, and leaves the original as it is: detection reads it directly, and no pixel value is changed (a 32-bit integer TIFF is read from a checked 16-bit copy, because Suite2p would halve it). Up to 1.0.x, recordings with negative values had an offset added, which could make their dF/F smaller; their dF/F can now differ, usually upwards. Run reuses an earlier import only if it was made from the same files in the same order and none of them has changed since; detection also stops, asking for a new import, if a file changed after it was checked. Copies, archiving and the batch mirror never replace an original, and a file with more than one image series is never compressed. The import also makes:

- A **mean image** — averaging every frame in time gives you the steady spatial picture of the slice. Cell bodies become visible because they're slightly brighter and rounder than neuropil.
- A **QC GIF** — a downsampled animated preview so you can eyeball whether the recording moved, drifted, or has obvious motion artefacts before investing in detection.

**Why it matters.** Two-photon recordings can be noisy. If your mean image looks blurry or your QC GIF shows the field of view sliding, no amount of downstream cleverness will save you — better to know now and either re-register or reshoot.

**Biological output of this stage.** None on its own. Tab 1 is a hygiene step.

→ See `tabs/preprocess/README.md` for the supported formats, the checks and the QC GIF.

---

## Tab 2 — QC Preview

**What it does.** Pure visualization. Plays the GIF from Tab 1 next to the mean image. **Play/Pause**, a **Speed** selector (1x–64x) and a **frame slider** make review fast: a few seconds after loading (one background pass over the GIF: ~5 s for a GIF made since 2026-12-08, which by default has at most 1,000 frames; ~30 s for an older 6,000-frame, 1 GB one) the slider jumps to any frame and 64x shows a whole recording in about 10 s. High speeds and the slider show averages of a few consecutive frames when the GIF is too long to hold every frame (the status line says how many, e.g. "8-frame averages"); 1x still plays every frame.

**Why it matters.** This is where you catch:

- **Z-drift** — if the whole field appears to brighten/dim or focus changes mid-recording, your "neuron" might be the same cell sliding through focus, not actual activity.
- **XY motion** — if cells visibly translate, ROIs assigned in frame 1 won't match the cells in frame N. Tab 1 doesn't motion-correct (Suite2p does that in Tab 3), but blatant motion is worth knowing.
- **Photobleaching** — overall intensity decay over the recording.
- **Bubbles, debris, dead patches** — biological/optical artefacts that should mask out regions.

**Biological output.** Confidence (or lack of it) in the recording. If this tab looks bad, fix the experiment, not the analysis.

→ See `tabs/qc/README.md` for the (very small) GIF-playback + mean-image rendering logic.

---

## Tab 3 — Suite2p Detection

**What it does.** This is the workhorse. It runs **Suite2p** (a popular calcium-imaging detection package; Pachitariu et al., Janelia) plus an in-house **Cellpose** pass and produces:

**Frame rate and pixel size.** Tab 3 shows *Frame rate (Hz)* and *µm/px* fields, filled from the recording's own TIFF metadata (ImageJ, ScanImage, OME) when it loads; type a value to override. Every time and duration downstream scales with the frame rate, so if none is found Run asks before assuming the 15.08 Hz fallback. Detection runs in a separate process, so running out of memory ends that run, not the whole app.

1. **ROIs** — for each detected cell body, a list of pixels (a *footprint*) plus a per-pixel weight (a *lambda* mask) saying "this pixel is 0.7-of-a-cell, this one is 1.0-of-a-cell." Two algorithms run:
   - **Sparsery** (the default Suite2p detector) — finds bright, sparse, time-varying spots.
   - **Cellpose** (cyto2) — a generalist deep-learning cell-segmentation model, run on the mean image as a "second opinion" to catch cells that didn't fire enough during the recording for Sparsery to find them. Cellpose ROIs that overlap >30% with Sparsery ROIs are dropped to avoid double-counting. The optional Cellpose-SAM pass on the correlation image (Vcorr) is filtered the same way against Sparsery and the kept mean-image Cellpose ROIs, so a cell both passes find stays one ROI.
   Cellpose can be switched off (Advanced: *Run Cellpose pass*, and *Cellpose-SAM second pass on Vcorr* if ticked) for Sparsery-only detection, and Run checks the Cellpose model first so a missing download is known up front.
2. **Raw traces F and Fneu** — per-ROI fluorescence over time, plus the surrounding "neuropil" trace which contains contamination from out-of-focus cells.
3. **dF/F** — `(F − r·Fneu − F₀) / F₀` per ROI. This is the **biologically meaningful** signal: relative change from baseline brightness. We subtract `0.7 × neuropil` to remove contamination (`r=0.7` is a community standard from Chen et al. 2013), then divide by a baseline `F₀` (either rolling 10th percentile or the mean of the first few minutes) so a 50% increase in fluorescence reads as `0.5` regardless of how bright the original cell was.
4. **Cell filter** — a small PyTorch CNN (`cellfilter/`) trained on hand-labelled ROIs that scores each ROI 0–1 as "this is a real cell" vs "this is an artefact / bright pixel / blood vessel." The user sees both panels: all detected ROIs, and only those that pass the classifier.

**Frame rate and pixel size.** The Frame rate (Hz) and µm/px fields fill from the TIFF metadata; when you open an existing run they show that run's own values, labelled "from this run".

**Keep rule.** A **Keep ROIs by** row under the header picks which ROIs count as cells: the **cell filter** (CNN prob >= a threshold, default 0.5) or **Suite2p iscell**. **Apply to this recording** re-applies the rule without re-running the CNN and regenerates the filtered dF/F (it replaces any hand-promoted ROIs, so re-run Tabs 4-8 afterwards). The readout `kept X/N (P%) · iscell M` hints when the cell filter keeps under half of Suite2p's count. The same settings are in Advanced and in batch rows (`cellfilter_source`, `cellfilter_threshold`).

**Indicator / deconvolution τ.** In the Tab 3 header you pick the **GCaMP variant** from a dropdown, which sets Suite2p's OASIS deconvolution time constant τ (default **jGCaMP8m, τ = 0.25 s**; the other six cited variants run 0.15–1.5 s). A **custom τ (s)** field beside the dropdown overrides the variant for an indicator not in the preset list or a rig-calibrated value — enter a positive number, or leave it blank to use the dropdown. The same override is available per-recording in Tab 0's batch params (`gcamp_tau_custom`, 0 = use the dropdown). The τ actually used is written into `ops.npy` and surfaced in the export `manifest.json`, so a custom value stays reproducible.

**Interactive curation.** Click any ROI on the "All detected ROIs" panel to open a popout with one inspection panel per background image the recording carries (mean, enhanced mean, max projection, correlation, registration reference, channel 2), an ROI-footprint panel and the ΔF/F trace, modeled on `roi_curation_app.py`. **Cell (1) / Not a cell (0)** flip `iscell.npy` in place and upsert one row per ROI in the curation CSV (`cellfilter.config.LABELS_CSV`, default the in-project `calliope/data/cellfilter_labels.csv`). A **Retrain cell filter** button stays disabled until the user has flipped at least one classification this session; clicking it opens a dialog to pick **fine-tune** (from Tab 3's selected checkpoint, bundled `cellfilter_best.pt` by default, lr 1e-4) or **from scratch**, opt in to counting the kept ROIs you didn't flip as cells, and optionally name a folder whose recordings are all re-predicted afterwards with Tab 3's keep rule (hand labels kept, filtered dF/F memmaps rewritten; where the cell set changes, the later tabs' results for that recording are marked out of date and must be re-run, starting with Tab 4). Training runs in a worker thread; on success Tab 3's checkpoint field switches to the new `best.pt`, the current recording is re-predicted with the live keep rule and `size_outlier_z` (its hand labels re-imposed), and — exactly as for Promote below — the filtered dF/F memmap is rewritten to the new cell set. A **Promote to filter mask** button (also gated on at least one flip) overlays this session's flips onto `predicted_cell_mask.npy` so downstream tabs (5/6/7, cross-correlation) honour the curator's labels *without* paying for a full retrain — CNN predictions for un-touched ROIs are preserved. Because the filtered dF/F memmap (`r0p7_filtered_dff.memmap.float32`) is column-sliced and anchored to `r0p7_cell_mask_bool.npy`, promote also rewrites that memmap (re-slicing from the full-ROI `r0p7_dff.memmap.float32`) (when the cell set changed, Tabs 4-6 then refuse their old results for this recording and ask to be re-run) and re-publishes the `plane0` channel, so memmap-reading tabs such as lowpass `n_kept` refresh immediately even on a reloaded completed run; already-computed results (events/clusters/xcorr) still need a re-run. Tab 3's panels 2 + 3 repaint immediately after every flip so the keep-set state stays in sync.

**Why it matters biologically.** ROIs are how the entire pipeline anthropomorphises pixels into cells. Get this wrong and:

- **Too many ROIs**: noise traces dominate clustering and event detection.
- **Too few ROIs**: real cells get excluded, lowering statistical power.
- **dF/F mis-baselined**: a slow drift gets read as a sustained event.

The cell-filter step gives you a reproducible "is this really a cell?" decision instead of relying on Suite2p's built-in `iscell.npy` (which is noisy across recordings). After the CNN, a hard **size gate** drops any kept ROI that is an extreme area outlier (robust z of log-area > 4) — real somata have a fairly tight size distribution, so a footprint many times the median is almost always a sparsery blob over neuropil or a bright sheet, not a cell. Opt out with `size_outlier_z = 0` in Tab 3 or Tab 0 settings. The Cellpose pass has its own blob cap: ROIs larger than `cellpose_max_area_factor` (default 4, 0 = off) times a typical cell (the smaller of the pass's median ROI area and a disk of the Cellpose diameter, 30 px nominal when auto) are dropped before merging.

**Biological output.** A clean per-cell trace of *relative firing-related fluorescence* over the whole recording, for every cell that the classifier thinks is real.

**Provenance sidecar.** Each recording writes a `<plane0>/meta.json` file that records exactly how it was produced — the registration, detection, extraction (including the GCaMP variant and τ), dF/F, low-pass, and spike-inference settings — as a single source of truth that downstream tools read. Writes are atomic and reads fall back to defaults, so older recordings without a sidecar still load.

**Z-drift QC.** After detection, CalLIOPE runs a quick check for axial (z) drift: it takes the first principal component across all ROIs' dF/F (the dominant shared mode) and flags abrupt step changes in it as candidate drift. It writes `zdrift_qc.png` (the trace with flagged frames marked) and `zdrift_pc1.csv` (so the figure is recreatable from a plain CSV), and records the verdict in `meta.json`. It is on by default; the `zdrift_qc` Advanced param turns it off. This only *flags* frames for you to judge — it never drops them, since dropping would require re-registering. This is the quantitative companion to the eyeball z-drift check on Tab 2.

**Intermediate cleanup.** After the final outputs (`F`, `Fneu`, dF/F memmaps, cell-filter outputs) are written, the shared helper `core.detection_run.prune_detection_intermediates` prunes the ~26 GB/recording of intermediate Suite2p binaries — `detection/sparsery_pass/`, `detection/cellpose_pass/`, and `detection/_shared_reg/suite2p/plane0/data.bin`. The `_shared_reg/ops.npy` registration metadata stays for audit. The cleanup fires from both Tab 3's GUI worker (which Tab 0's batch also drives) and the headless `run_detection` (used by `core.batch_pipeline.run_recording`), so direct-run agents and external drivers get it automatically. Without this prune, an agent that runs detection over many recordings will fill the save drive (~12 recordings ≈ 312 GB).

**Post-detection archive (batch only).** An interactive Run from Tab 3 leaves the original files and `data.bin` untouched; only batch runs archive. Immediately after the prune in a batch, `core.detection_run.archive_recording_post_detection` collapses the recording to its smallest stable footprint: it locates the raw TIFF source(s) via the `_calliope_raw_paths.json` sidecar Tab 1 wrote, re-encodes each as a Zstd-19 lossless TIFF at `<rec>/<raw.name>.tif` (top level), verifies byte-equality after decompression before atomic-renaming into place, then deletes copies made by the import (and the `shifted_*.tif` of a 1.0.x run) and the orphaned hardlink twin `detection/final/.../data.bin`. The encoder tries the horizontal-differencing predictor (`predictor=2`, ~2× better ratio on integer fluorescence) first and, if `tifffile` rejects the dtype (it raises for float raws) or the byte-equality check fails, transparently falls back to no predictor (`predictor=1`, still fully lossless under Zstd) before giving up — so a non-integer or otherwise awkward raw no longer aborts the whole archive. Per-recording disk drops from ~20 GB to ~6.5 GB (~50–60% size reduction on the raw). If you later need to re-detect, detection reads the compressed copy directly. HDF5 and NWB originals are left where they are and not compressed, and so is a TIFF original inside the recording folder that has ImageJ, OME or ScanImage metadata or more than one image series, since compressing it in place would lose them (the log and the batch row say so). Every step has an opt-out via `params` (`archive_post_detection`, `compress_raw_post_detection`, `delete_shifted_post_detection`, `delete_final_data_bin_post_detection`, `delete_external_raw_after_archive`, `raw_compression_level`); destructive deletion of the user's external raw at its source path is the only opt-in (off by default).

→ See `tabs/suite2p/README.md` for: Sparsery + Cellpose merge logic, neuropil-correction math, the two dF/F baseline modes (rolling vs first-N-minutes), the GPU dF/F path (CuPy), and how the cell-filter CNN is loaded and applied.

**Exporting figures.** Once detection finishes (or after "Load existing panels"), the **Export figures** button writes the detection ROI overlay panels (`all_rois.{png,svg}`, `kept_rois.{png,svg}`) to `<save_folder>/calliope_figures/detection/` along with a `manifest.json` at `<save_folder>/calliope_figures/manifest.json` capturing the calliope git SHA, the GCaMP variant, tau, fs, `pix_to_um`, cell counts, and the cellfilter checkpoint SHA-256. When a pixel scale is set (see the Pixel-scale params), the panels — live and exported — carry a white micrometre **scale bar** (the exported figures stay axis-off, microscopy-style); with no calibration they fall back to bare pixels. The export is blocked when the curation popout has un-promoted flips — promote first so the exported figures match what you're looking at. For the full per-stage figure set (detection + lowpass + events + clustering + crosscorrelation + spatial), run the recording through **Tab 0 — Batch runner** with **Save figures during batch** on; it calls each tab's figure export after that tab's stage and writes the `calliope_figures/<stage>/` tree plus manifest.

**Exporting to NWB.** An **Export NWB** button (enabled once a run finishes or after "Load existing panels") writes a DANDI-style `.nwb` for the recording: the imaging plane, per-ROI masks with their suite2p cell label and probability, the cell-filter probability, which ROIs were kept for analysis, and their source, the fluorescence / neuropil / dF/F traces, the deconvolved spike estimate, and — when present — the population event windows. Imaging metadata comes from the recording's `meta.json`. NWB is an optional install (`pip install 'calliope[nwb]'`); without it the button reports that and does nothing. Tab 0's batch params expose the same export as an **Export NWB file** toggle so a whole queue can be written to NWB unattended.

---

## Tab 4 — Low-pass filter

**What it does.** Lets you interactively pick a **low-pass cutoff** (in Hz) and watch three panels update:

1. The **FFT power spectrum** of the chosen trace (median across cells by default — robust to baseline-blowup ROIs; or mean, best cell, or a manual subset). The cutoff line is a vertical dashed marker.
2. The **raw** dF/F trace.
3. The **low-pass-filtered** dF/F trace at the chosen cutoff.

When you click *Compute*, it writes per-cell low-pass and derivative arrays to disk for Tab 5, and records the cutoff, filter order, derivative window and frame rate it used in the recording's `meta.json` (`lowpass_filtered`). Tab 5 reads that record, so its onset timing and onset-backtrack window match the filter you actually applied. Recordings low-passed before this record existed fall back to a 1 Hz cutoff; re-run *Compute* on them once to stamp it. *Compute* needs Tab 3's filtered dF/F; if only the unfiltered trace is on disk the panels still preview it, but *Compute* stays disabled and the status line says why.

**Why it matters biologically.** GCaMP has slow kinetics (rise ~50–200 ms, decay ~hundreds of ms to seconds), so calcium events look like smoothed bumps regardless of how briefly the underlying spikes fired. We want to:

- Suppress **shot noise** (frame-to-frame photon-counting jitter), which is high-frequency.
- Preserve the actual transient (which lives at frequencies up to maybe 5 Hz for fast GCaMPs).

If the cutoff is **too low**, you smear real events together and miss short bursts. **Too high**, and noise drives spurious "events" in Tab 5. The FFT panel is your tool for picking a cutoff at the elbow between signal and noise.

The first **derivative** of the low-pass trace (Savitzky-Golay smoothed) is what Tab 5 uses for onset detection — *we don't threshold on dF/F itself; we threshold on its rate of rise*, because that detects the moment a cell starts firing rather than the moment its calcium has decayed back to baseline.

**Biological output.** A cleaned per-cell trace and its derivative, ready for event detection.

→ See `tabs/lowpass/README.md` for the Butterworth filter (zero-phase by default, causal optional), the SG-derivative formula, and the on-disk memmap layout.

---

## Tab 5 — Event detection

**What it does.** Two levels of "what's happening?":

1. **Per-ROI onsets.** For each cell, it computes a robust z-score of the derivative (using median + MAD instead of mean + std, which is robust to outliers — see Stern et al. 2024) and runs **hysteresis thresholding** (Schmitt trigger): an onset is recorded when the cell's derivative-z crosses up through the *enter* threshold (default `3.5`, robust-z/MAD units); the cell then stays active — suppressing further onsets — until its derivative-z drops below the *exit* threshold (default `1.5`), at which point the detector re-arms. Only counting a new onset after the cell has fully de-activated stops a trace hovering near threshold from registering repeated spurious onsets. Onsets within `min_sep_s` (default `0.1 s`) of the previous accepted onset in the same ROI are merged.
2. **Population events.** Once you have onsets for every cell, you build a histogram across time (`bin_sec=0.05` → 50 ms bins), Gaussian-smooth it (`sigma=1.5 bins`), then `find_peaks` on the smoothed density to find moments where many cells fired in a narrow window. Around each peak, the algorithm walks outward until the density falls back to baseline + `k·noise`, then enforces a hard physiological cap (`max_event_duration_s`, default `1.3 s` — anything much longer in epileptiform recordings is probably two events fused). If two walked windows overlap, they get *watershed-split* at the local minimum between their peaks.

Events closer together than `merge_gap_s` (default 1 s) are merged into one, so a seizure reads as one long event. Each event is classed **local burst**, **population burst** (>= `population_fraction`, default 0.5, of ROIs active) or **seizure-like** (>= `seizure_min_duration_s`, default 5 s); the class is a column in the `EventWindows` sheet and colours the shading (with a legend). Within-event timing (what Tabs 7/8 and the monotonicity test use) is the onset itself when Tab 4 used the zero-phase filter, and the half-max crossing of 5 Hz zero-phase dF/F when it used the causal one (`timing_method = auto`). A manual ROI subset is named in the plot titles as a count plus a clipped id list, with the full list in the status line. The summary workbook (`calliope_summary.xlsx`) is written in a background process after Render, so the window stays responsive; workbook writes are file-locked.

The three panels show: (1) sorted-by-activity heatmap of the low-pass dF/F, (2) sorted event raster (one dot per onset), (3) the smoothed density with detected event windows shaded.

Each per-ROI onset is placed at the steepest point of its rise (zero-phase traces) or walked back to the foot of its rise (causal traces) before pooling (`onset_timing = auto`). With `onset_backtrack_s = 0` (auto) the look-back window is `max(tau, 0.8 / cutoff)`, using the cutoff Tab 4 recorded in `meta.json`. *Render* and *Export figures* both run in a background process, so the window stays responsive while they work.

A **Prominence distribution...** button opens a popout with the histogram of every candidate peak's prominence (re-runs `find_peaks` against the cached smoothed density with the prominence floor lifted to ~0). Drag the slider along the X axis to preview where `min_prominence` cuts the distribution — the bimodality between noise ripples (near zero) and real events (clearly higher) is usually obvious, and the slider lets the user drop the threshold into the valley between the two modes. Apply re-renders Tab 5 automatically.

The popout also overlays the **circular-shift null floor** — the p95/p99/p99.9 of candidate-peak prominences when each cell's onset train is independently time-shifted so any cross-cell coincidence is pure chance (`utils.circular_shift_null_prominences`, the same engine `auto_min_prominence` uses). A real population event must clear that floor, so it's a principled lower bound for `min_prominence`. **By default this null now sets the floor automatically** (`auto_min_prominence`, p99.9) — detection estimates the prominence floor per recording from that recording's own null rather than using one fixed number. The percentile counts chance *peaks*, and a 30 min recording has thousands, so p99 (the default before 1.1) let tens of chance events through when synchrony was removed; p99.9 lets through a few. It stays fully overridable: applying a value in this popout — or unticking `auto_min_prominence` in the Advanced dialog — switches back to the fixed `min_prominence`. (Supersedes the 2026-05-29 "reference only" decision, which rested on an n=3 audit later overturned at n=9.)

**Why it matters biologically.** This is the bridge from "calcium signals" to "events that a neurophysiologist would talk about." A **per-ROI onset** is the closest you get to a spike train without doing deconvolution. A **population event** is the calcium-imaging equivalent of an EEG ictal/interictal spike — the kind of thing you'd point to in a paper and say "the slice seized for 0.4 seconds, here are the cells that participated."

The defaults are tuned for **short epileptiform events** (up to about a second). If you're studying a slower phenomenon (e.g. spreading depolarization, tens of seconds), you'd loosen the duration cap and lengthen the rolling baseline window.

**Biological output.** (a) Per-cell spike-train-like onset times, (b) population event windows in seconds, (c) for every event × cell combination, did that cell participate?

→ See `tabs/event_detection/README.md` for the full mathematical specification of MAD-z, hysteresis, the onset refinement (`steepest_onsets` or `refine_onsets`, each with an off-by-default absolute-dF/F `min_rise_dff` gate), the density-based detector, and every parameter in `EventDetectionParams`.

---

## Tab 6 — Clustering

**What it does.** Z-scores each cell's dF/F trace, computes pairwise Euclidean distance (which on z-scored data is equivalent to `1 − Pearson r` up to a constant: `||x − y||² = 2T · (1 − r)` so pair-ranking is identical to correlation distance), and runs **hierarchical clustering with Ward linkage** — minimum within-cluster variance, produces compact balanced clusters. Output: a dendrogram + a spatial map where every cell is colored by its cluster. When a pixel scale is set, the spatial map's axes read in **µm** (with a scale bar) instead of pixels — matching the Tab 8 maps and the batch-exported `spatial_clusters` figure.

The user can:
- Slide a horizontal "cut" line up/down the dendrogram to control how fine or coarse the clustering is (the cut is an absolute Ward distance, not a `1 − r` value). Auto mode picks a cut giving 4–5 clusters of at least 3 cells each (lone outliers and pairs don't count toward the target); the status line lists the cell count per cluster. A Tab 0 batch row's `threshold` > 0 sets this cut (manual mode) for that recording's export; `0` keeps auto.
- Pick a categorical or continuous palette, or set per-cluster colors manually.
- **Click any ROI on the spatial map** to open a popout showing the heatmap + event raster restricted to that ROI's cluster (per-row min-max ΔF/F + a derivative-threshold event raster; Tab 5's published payload carries no precomputed raster today). The clicked ROI is highlighted with a yellow row marker.
- "Recluster" a selected branch (or branches) in a separate window — useful when one cluster is huge and looks heterogeneous.
- Export each cluster's ROI ids to `.npy` files for Tab 7. The export also saves the ordered Suite2p ids the linkage was built on (`linkage_roi_ids.npy`); Export, Copy and Reload refuse when the kept ROIs have changed since (e.g. a Tab 3 promotion swapped cells), and regenerating the filtered dF/F drops the in-memory linkage until you re-run.

**Why it matters biologically.** Cells in a slice are not independent. They form **functional ensembles**: groups whose firing patterns are tightly correlated, often because they share inputs or are synaptically coupled. Identifying these ensembles is half of what circuit neuroscience cares about.

In epileptiform tissue specifically, you often see:
- A **core cluster** of cells that participate in nearly every seizure-like event.
- **Satellite clusters** that only join during particular events.
- **Quiet clusters** that look correlated only because they share the same low-amplitude noise (these are the ones a manual recluster usually splits up).

The spatial map then asks the obvious follow-up: *do these functional clusters correspond to anatomical structure?* If cluster colors form contiguous patches, you're seeing local micro-circuits. If they're salt-and-pepper, you're seeing distributed networks.

**Biological output.** Per-cell cluster assignments + a per-cluster ROI list, ready to ask "does cluster A lead cluster B?"

→ See `tabs/clustering/README.md` for the z-scored Euclidean / Ward-linkage algorithm, the `auto_choose_threshold` heuristic, and the export format consumed by Tab 7.

---

## Tab 7 — Cross-correlation

**What it does.** For each pair of clusters (Cᵢ, Cⱼ), and for each pair of cells (one from Cᵢ, one from Cⱼ), it computes the **time-lagged Pearson correlation**: shift cell-A's trace by `k` frames, ask "how correlated is shifted-A with B?", repeat for `k ∈ [−L, +L]`, and report:

- `best_lag_sec`: the lag at which correlation is highest (in seconds; positive ⇒ A leads B by that many seconds). Runs made before 2026-11-09 stored the opposite sign; negate it when reading those CSVs.
- `max_corr`: the correlation value at that lag.
- `zero_lag_corr`: correlation at `lag = 0` (instantaneous co-firing).

Two modes:
- **Full recording** — uses the entire dF/F trace.
- **Per event** — re-runs cross-correlation cropped to each event window from Tab 5, so you can ask "during *this* seizure, who led whom?"

A **violin plot** window summarises the distribution of best lags and zero-lag correlations across all cell pairs in each cluster pair. Within a cluster only distinct cell pairs are kept, and clusters with a single cell are skipped. Cluster pairs whose mean lag is significantly non-zero (sign-flip permutation test across cells, one value per cell rather than per pair, Benjamini–Hochberg FDR-corrected across the run's between-cluster pairs, `q < 0.05`; within-cluster pairs have no lead/lag direction and are not tested) are coloured **blue (lead)** or **red (lag)**; ns pairs are **gray**.

Per-pair p-values (BH-corrected over distinct pairs within a cluster) from a **circular-shift null distribution** (default 10,000 shuffles; "shuffles" GUI field) are written into the summary CSV alongside `max_corr`, with a Benjamini-Hochberg-adjusted `p_value_fdr` column for thresholding across the N×N matrix. The null preserves each ROI's autocorrelation while jittering the inter-cluster alignment, which is the field-standard fix for the autocorrelation-inflated false-positive rate that parametric tests suffer on calcium imaging traces (Cheng et al. eLife 2023, [doi:10.7554/eLife.81279](https://doi.org/10.7554/eLife.81279)). Set the field to 0 to skip the null computation. The shuffles are seeded (cluster pair *k* uses seed `shuffle_seed + k`, default base 0), so re-runs reproduce the same p-values; per-event runs compute no null. Tab 7 maps each cluster's Suite2p ROI ids to dF/F columns with the keep mask frozen alongside the filtered memmap (`r0p7_cell_mask_bool.npy`, via `utils.resolve_filtered_mask`), not the live `predicted_cell_mask.npy`, so curation after Filtered dF/F cannot make it read the wrong cells' traces.

Pearson r is computed on filtered dF/F. **GCaMP rise + decay convolve every spike with a ~tens-to-hundreds-of-ms exponential**, so the visible CCG peak is blurred by the indicator's autocorrelation and correlation magnitudes are inflated relative to spike-time correlations (Yatsenko/Mishne, eLife 2021, [doi:10.7554/eLife.68046](https://doi.org/10.7554/eLife.68046)). The apparent lag resolution is indicator- not frame-rate-limited.

With the **+ partial corr** option on, each cluster pair also gets a side-by-side heatmap PNG (`CAxCB_corr_heatmaps.png`, zero-lag Pearson r next to partial correlation) saved beside that pair's summary CSV — the partial-correlation panel conditions out shared drivers, separating "A and B drive each other" from "A and B are both driven by some third cell." The zero-lag values are always written into the CSV in this mode, so both heatmaps can be rebuilt from the CSV alone.

**Why it matters biologically.** Synchronisation is necessary but not sufficient. *Direction* matters:

- Two cells firing together at lag = 0 may share an input.
- Cell A consistently leading cell B by 30 ms suggests A → B.
- A cluster that consistently leads other clusters during seizures is a **candidate initiation zone** — the place where ictal activity is born and from which it propagates. This is the kind of finding that maps directly onto clinical questions about which brain region to target with surgery or stimulation.

The pipeline's purpose, in the end, is to take a dish full of neurons firing chaotically on a microscope slide and turn it into a directed graph: *this region drives that region, in these events, with this latency.*

**Biological output.** Per cluster pair, distributions of lead/lag latency and synchrony strength — both globally and event-by-event.

→ See `tabs/crosscorrelation/README.md` for the batched matmul algorithm (one matrix multiply per lag covers every cell pair in a cluster pair), the GPU/CPU paths (CuPy), the sign-flip permutation test for significance, and the per-event windowing logic.

---

## Tab 8 — Spatial propagation

**What it does.** For each population event detected in Tab 5, shows three figures: a top pair of side-by-side activation-order maps and a full-width **directional monotonicity analysis** underneath. The **top-left** is the plain activation-order map: each cell is coloured by *when it fired within that event*, on a continuous cyan → blue → red scale (cyan = earliest, red = latest), with non-participating ROIs left grey — useful as a clean reference image. The **top-right** is the same map with white arrows overlaid that connect the centroid of the cells firing in each frame to the centroid for the next active frame, so you can read the temporal trajectory directly off the spatial layout. The **bottom panel** asks the harder question: "is there a *direction* of propagation, and how strong is it?" — sweep θ ∈ [0°, 360°), project each ROI's `(x_i, y_i)` onto `u(θ) = (cos θ, sin θ)` to get `s_i(θ)`, then compute Spearman's rank correlation `ρ(θ) = SpearmanCorr(s_i(θ), t_i)`. The angle that maximises ρ is the dominant propagation axis; its ρ value (0 = no direction, 1 = perfectly monotone along that axis) is the strength of the relationship. Significance comes from a permutation test that shuffles activation times across cells and re-runs the full θ sweep per shuffle (so the p-value corrects for the multiple-direction search baked into the max-over-θ statistic). Three subplots: ROI positions coloured by `t_i` with a θ* arrow scaled by `ρ_obs`, the `ρ(θ)` curve with the peak marked, and the permutation null histogram with `ρ_obs` overlaid + the empirical p-value. A spinner and Prev / Next buttons let you flip through events one at a time.

This tab is a **pure consumer of Tab 5**: it doesn't re-detect anything. Tab 5 publishes its event windows, active-mask, and per-ROI within-event times (half-max crossings by default, see Tab 5) via the shared `AppState`, and Tab 8 subscribes. Whatever knobs you tuned on Tab 5 (manual ROI subset, advanced parameters, etc.) are exactly what gets visualised — re-render Tab 5 and Tab 8 updates automatically.

**Why it matters biologically.** Tab 7 tells you "cluster A consistently leads cluster B by 47 ms". Tab 8 tells you what that *looks like* in space — the very thing that's missing from the violin plots. If event after event lights up cyan in the upper-left and progresses to red in the lower-right, you're seeing a stereotyped propagation wave: the kind of result that lets you point at a specific anatomical region as the seizure-initiation zone. Per-event maps also expose **heterogeneity**: maybe most events propagate left-to-right, but a few flip direction — that's a meaningful biological observation that gets averaged away in a single summary plot. The directional monotonicity test on the bottom panel makes that "direction or no direction?" question quantitative per event: a `ρ_obs ≈ 1` event has a sharp, reproducible propagation axis; a `ρ_obs ≈ 0` event is spatially synchronous or chaotic, and the high p-value tells you not to read tea-leaves into the centroid arrows above.

**Export figures** writes the order-map-with-arrows panel for every event as PNG + SVG (`event_001.png`, …) into `<save_folder>/calliope_figures/spatial_propagation/` and refreshes the export manifest; Tab 0's batch pipeline writes the same figures headlessly. Not implemented: a per-ROI timing CSV, per-ROI relative-lag violin plots, and scalar feature maps (event rate, peak ΔF/F, peak derivative-z) painted on the same canvas.

**Biological output.** A click-through atlas of "who fired first, who fired last" for every detected population event in the recording.

→ See `tabs/spatial_propagation/README.md` for the inputs, the order-rank → painted-image pipeline (two helpers in `core/spatial.py`), the single inline `Use Suite2p spks` toggle (this tab has no Advanced dialog of its own), and the Export-figures outputs.

---

## Putting it all together — a worked example

You record a 10-minute, 15 fps calcium movie of a brain slice in low-magnesium aCSF (a classic seizure-induction protocol). What does the pipeline tell you?

| Tab | What you learn |
|---|---|
| 1–2 | The recording is stable, no obvious drift, ~200 candidate cell-shaped objects in the field of view. |
| 3 | Suite2p + Cellpose find 312 ROIs; the cell filter accepts 187 as real cells. dF/F is computed; baseline is a rolling 10th-percentile over 45 s. |
| 4 | The FFT shows clear signal up to ~3 Hz and white noise above. You pick a 1 Hz cutoff. |
| 5 | 187 cells produce 4,200 onsets across the recording. The population-event detector finds 23 events, mean duration 0.32 s, well under the 1.3 s cap — consistent with brief interictal spikes. |
| 6 | Hierarchical clustering at the auto cut groups the cells into 4 clusters. The spatial map shows cluster C1 is a tight clump in the upper-left quadrant; C2 is a more diffuse ring; C3 and C4 are scattered. |
| 7 | Across all 23 events, C1 leads C2 by a mean of 47 ms (`p < 0.001`), and C2 leads C3 by 22 ms (`p < 0.01`). C4's lags are not significantly different from zero — it follows the population without driving it. |
| 8 | Clicking through the 23 per-event activation-order maps, the upper-left quadrant lights up cyan in 19/23 events with red trailing toward the lower-right — a stereotyped propagation pattern that visualises the C1 → C2 → C3 lead/lag found in Tab 7. |

**Biological story.** The slice has a focal seizure-initiation zone (C1, upper-left), which recruits a peri-focal ring (C2), which then drives a more distributed downstream cluster (C3), while a fourth cluster (C4) participates passively. **This is the kind of result that justifies a paper.**

---

## Advanced settings — quick reference

Most tabs hide their fine-tuning behind an **Advanced...** button (a modal form auto-built from that tab's `PARAM_SPEC`); a couple expose the knobs inline instead, and a few have none of their own. Edits are snapshotted on the **next** Run/Render — closing the dialog never re-runs anything. Defaults are tuned for the sub-second epileptiform regime; you rarely need to touch them. The table below is the map; each tab's `README.md` has a full **Advanced settings** section giving, per knob, *what it does* (the mechanism + default) and *what it means to you* (when and why to change it).

| Tab | Where the knobs live | What you can tune (and why you'd bother) |
|---|---|---|
| **0 — Batch** | `Edit params…` (per row) / `Apply settings to selected` — the *same* dialog, over a union of every stage's `PARAM_SPEC` | Override any stage knob per queued recording (stored as deltas). A few batch-only keys: `gcamp_variant`/`gcamp_tau_custom`, `dff_baseline_mode`, `cutoff_hz`, `export_nwb`. See each stage tab for the knob meanings. |
| **1 — Import** | Advanced... (8 knobs) | **Import** — `copy_input` (read from a copy in the output folder) and `h5_key` (which HDF5 / NWB dataset is the movie). **QC GIF** — `downsample_t`, `max_frames`, `max_size_px`, `playback_fps`, `clip_low/high`. Each GIF frame is the mean of a block of movie frames (at least `downsample_t`; bigger for long recordings so the GIF has at most `max_frames` = 1000 frames). GIFs from before 2026-12-08 kept every `downsample_t`-th frame, uncapped, so their frame counts differ. Tune preview readability; the GIF knobs affect *nothing* downstream (mean, dF/F). |
| **2 — QC Preview** | none | Read-only viewer. `Play/Pause`, `Speed`, the frame slider and `Reload from folder…` are presentation-only; the real knobs are on Tab 1. |
| **3 — Suite2p** | Advanced... (27-knob `PARAM_SPEC`) **+** `Edit suite2p settings…` (raw-settings escape hatch) | Detection sensitivity (`threshold_scaling` ↓ = more ROIs), Cellpose/Cellpose-SAM thresholds, ROI merge overlap, dF/F (`neuropil_coef`, baseline `perc`/`win_sec`, `fps_override`, which also sets suite2p's `fs`), pixel-scale, GPU, z-drift QC on/off, and `keep_registration_cache` for cheap re-detects. The escape hatch forwards arbitrary suite2p `settings` (registration block size, nonrigid, …) for a session. |
| **4 — Low-pass** | Advanced... (5 knobs) — cutoff itself is the live slider | `filter_order` (Butterworth roll-off vs lag), `sg_win_ms` (SG derivative window — the most impactful: wide = smoother/fused, narrow = crisp/noisy), `sg_poly`, and the slider bounds `cutoff_min/max`. |
| **5 — Event detection** | Advanced... (33-knob `PARAM_SPEC`, grouped) | The deepest dialog. Per-ROI hysteresis (`z_enter/z_exit/min_sep_s`) + onset refinement (`onset_timing/min_rise_dff/onset_backtrack_s`: steepest rise or rise foot, and an off-by-default absolute-dF/F rise floor), back-to-back merging and event classes (`merge_gap_s`, `seizure_min_duration_s`, `population_fraction`), within-event timing (`timing_method`, `timing_cutoff_hz`), onset-density binning/smoothing, peak-prominence (`auto_min_prominence` drives the floor from the per-recording circular-shift null p99.9), baseline/noise, event boundaries (`max_event_duration_s`, watershed split), and an off-by-default Gaussian-fit boundary. |
| **6 — Clustering** | inline (no dialog) | `prefix` (which dF/F memmap), `Manual threshold` + the `cut` slider (lower = more/smaller clusters; absolute Ward distance, recording-specific — judge by eye), `palette` (cosmetic), and `Recluster` threshold to sub-divide one ensemble. |
| **7 — Cross-correlation** | inline (no dialog) | `prefix`/`cluster_folder`, `fps`, `max_lag_seconds`, `zero_lag`, `use_gpu`, `n_shuffles` (circular-shift null vs autocorrelation-inflated p-values), `compute_partial` (separate direct coupling from common drive), plus single-pair preview controls. |
| **8 — Spatial propagation** | none of its own | Pure consumer of Tab 5 — re-render Tab 5 to change what's painted. One inline `Use Suite2p spks` toggle swaps hysteresis onsets for first-spike timing; monotonicity internals (`n_angles=360`, `n_shuffles=10000`) are hardcoded. |

---

## Where to look in the code

```
src/calliope/
├── pipeline_gui.py            ← top-level Tk app, builds the 9 tabs (0-8)
├── pipeline_gui_walkthrough.md  ← (this file)
├── core/                       ← pure-Python algorithms shared across tabs
│   ├── preprocessing.py        ← Tab 1: import / mean / QC GIF + run_preprocess
│   ├── recording_input.py      ← which files a recording is read from (TIFF, HDF5, NWB)
│   ├── sparse_plus_cellpose.py ← Suite2p + Cellpose merge
│   ├── suite2p_pipeline.py     ← suite2p 1.0 db/settings adapter, shared registration, sparsery + Cellpose passes
│   ├── utils.py                ← dF/F, lowpass, mad_z, event detection, fps lookup
│   ├── crosscorrelation.py     ← Tab 7: batched + single-pair xcorr + run_crosscorrelation
│   ├── clustering.py           ← Tab 6: palettes + auto-threshold + dendrogram + spatial paint + run_clustering
│   ├── spatial.py              ← Tab 8: cyan→red colormap + order-rank painting + render_spatial_event_figures
│   ├── scale.py                ← pix↔µm helpers (zoom-based + direct override)
│   ├── detection_run.py        ← headless Tab 3 pipeline (spc + dF/F + cellfilter + filtered_dff)
│   ├── lowpass_run.py          ← headless Tab 4 (compute + figures)
│   ├── event_detection_run.py  ← headless Tab 5 (compute + figures + summary write)
│   ├── batch_pipeline.py       ← headless run_recording orchestrator (scripting; Tab 0 does not use it)
│   └── cellfilter/             ← PyTorch CNN for the keep/drop classifier
└── tabs/
    ├── batch/                  ← Tab 0 (BatchTab + BatchRow + Tab 1-style TIFF picker)
    ├── preprocess/             ← Tab 1
    ├── qc/                     ← Tab 2
    ├── suite2p/                ← Tab 3
    ├── lowpass/                ← Tab 4
    ├── event_detection/        ← Tab 5
    ├── clustering/             ← Tab 6
    ├── crosscorrelation/       ← Tab 7
    └── spatial_propagation/    ← Tab 8
```

Each tab folder contains:
- `tab.py` — the Tk widgets, threading, plotting, and disk I/O.
- `logic.py` — a re-export shim that pulls computational functions from `core/`.
- `README.md` — the math + reproducibility notes for that tab (read these in order to recreate the pipeline from scratch).

Each interactive Tab in 1, 3-8 keeps its computation in `core/`: Tabs 4 and 5 call `core/lowpass_run.py` / `core/event_detection_run.py`; Tabs 1, 3, 6, 7 and 8 call `core/preprocessing.py`, `core/sparse_plus_cellpose.py` + `core/detection_run.py` (+ `utils.py`), `core/clustering.py`, `core/crosscorrelation.py` and `core/spatial.py`. Tab 0 drives the interactive tabs themselves, so a batch runs identical code. To run a single stage from a Python script without the GUI, use `preprocessing.run_preprocess`, `detection_run.run_detection`, `lowpass_run.run_lowpass`, `event_detection_run.run_event_detection`, `clustering.run_clustering`, `crosscorrelation.run_crosscorrelation` or `spatial.render_spatial_event_figures` (all in `core/`), chained end to end by `batch_pipeline.run_recording`. These headless orchestrators are not kept in lock-step with the GUI tabs' own orchestration.

**Responsiveness / process offload.** The heavy compute for Tabs 1, 4, 5, 6, 7 runs in a *child process* (`core/offload.py` — `run_offloaded` / `ProcessJob`), not a worker thread: the GUI is single-threaded Tk and CPU-bound Python loops on a thread hold the GIL and freeze the window ("Not Responding", including when minimised). Each tab's `*_offload` target is a module-level, picklable function that takes path strings + a param dict, re-opens memmaps by path inside the child, and returns a picklable payload; progress and the final result are re-posted onto the tab's existing `queue.Queue` from the main thread, so `drain_queue` handlers (and their `AppState` / batch `set_*` publishes) are unchanged. Cross-correlation (Tab 7) aborts cooperatively via a spawn `Event`. Tab 8's directional-monotonicity sweep is fully vectorised (the 10k-shuffle null is one matmul that releases the GIL), so it runs on a *thread* with a debounce instead — a process's spawn cost per event-nav click would be too slow. To amortise the ~3-4s child-process import cost (numpy/scipy/pandas/matplotlib on Windows spawn), `run_offloaded` routes work to a **reused warm worker** by default — a single long-lived child process, so a batch pays that import once for the whole session instead of per stage per recording. The warm worker runs one job at a time; a job submitted while it's busy falls back to a fresh per-run process, and the worker is respawned if a run crashes it (e.g. OOM kill). Cross-correlation opts out (`warm=False`) because its abort `Event` must be inherited at spawn.

---

## Suggested reading order

1. **This file**, end-to-end. Get the biology in your head.
2. `tabs/preprocess/README.md` and `tabs/suite2p/README.md` — the data flow from the recording to dF/F.
3. `tabs/lowpass/README.md` and `tabs/event_detection/README.md` — how raw fluorescence becomes spike-like events.
4. `tabs/clustering/README.md` and `tabs/crosscorrelation/README.md` — how events become circuit-level statements.
5. `tabs/spatial_propagation/README.md` — how those statements translate back into pictures of the slice.
6. `tabs/batch/README.md` — once you understand any single stage, this shows you how to run all of them across many recordings without touching the GUI.
7. `tabs/qc/README.md` — last (it's the smallest tab).

By the end, you should be able to re-implement any single stage of the pipeline from scratch given the math and parameter values in its README.
