# Tab 0 — Batch runner

Drives the full **Tabs 1 + 3-8** pipeline over a list of recordings without
the user having to click each tab one recording at a time.

---

## What the user sees

- **Resizable layout.** The recordings list and the run log each have their own draggable grip below them — drag down to grow either panel; the scrollable tab body absorbs the extra height. Default heights: recordings ~260 px, run log ~220 px.
- **Top bar.** Working dir + recursion **Depth** + **Scan**, output folder +
  **Reload queue**, optional **Scratch dir (SSD)** for fast intermediate I/O,
  **Apply settings to selected**, **Select all**, **+ Add row**,
  **Run all** / **Abort**.
  **Run all** first checks every row's Cellpose model
  (`BatchTab._confirm_cellpose_model`): a row whose "Cellpose model
  file" doesn't exist stops the batch before it starts, and a default
  model that isn't downloaded yet (~1.2 GB) is asked about once, since
  Tab 3 never prompts during a batch.
  **Apply settings to selected** opens the Advanced params dialog and
  overwrites the params of the **checked** rows only (same selection the
  **Merge selected** button uses); **Select all** ticks/unticks every
  row's checkbox in one click, so the old "apply to every row" behaviour
  is just Select all → Apply settings to selected.
  **Scan** walks the working dir up to **Depth** levels deep and adds **one
  row per TIFF file** (NOT one row per folder — multiple TIFFs in the same
  folder each get their own row). Identifier defaults to the file stem; if
  two TIFFs share a stem under different folders, the parent folder name
  gets suffixed (`<stem>__<parent>`) so the rows don't collide on
  `<output>/<ident>/`. If the TIFFs are actually a multi-file recording,
  select the relevant rows and click **Merge selected** afterwards.
  With the **Group multi-part files** checkbox ticked (default), Scan
  groups unambiguous multi-part names into one row (`logic.group_multipart_tiffs`):
  ScanImage `<acq>_NNNNN_NNNNN` (last index = file chunk of one acquisition)
  and `<name>_partNNN`, same folder, at least 2 parts, ordered by part index;
  the identifier is the shared base name. A single trailing index
  (`rec_00018`) is NOT grouped (usually a separate acquisition). Untick and
  re-scan for one row per file. The Scan log line reports rows, TIFFs and
  how many recordings were grouped.
- **Rows** — a scrollable list. Each row is one recording: identifier, the
  TIFF list, a Tab 1-style **Browse...** picker, an **Edit params...** button
  (per-row override), a status label, and an **x** button to remove.
- **Run log** — live console below the rows, fed by a `QueueWriter` (same
  pattern Tabs 1 / 3 use). Captures both `stdout` and `stderr` from the
  worker thread so suite2p's logger output, GUI prints, and stage progress
  callbacks all stream into the same panel.

The TIFF picker dialog mirrors Tab 1 exactly: working-dir entry + depth
spinner + Refresh button + multi-select Listbox. Files already on the row
are pre-selected. Confirm replaces the row's TIFF list; Cancel leaves it
untouched.

---

## How a row gets processed

The Run-all orchestrator iterates rows in queue order on the Tk main
thread. It does **not** call a headless backend: it drives the GUI tabs
themselves, one stage at a time. For each row:

1. Build the per-recording save folder at `<output>/<identifier>/` (or
   `<scratch>/<identifier>/` when a scratch dir is set) and resolve the
   file list (original paths from the row, no staging — Tab 1's
   `import_recording` accepts files from any folder and reads them in
   trailing-number order).
2. For each stage in
   `preprocess -> detection -> lowpass -> event_detection -> clustering
   -> crosscorrelation -> spatial_propagation`, `_begin_stage(stage)`:
   - pushes the row's effective params into every tab via
     `_apply_row_params_to_tabs` (see *How per-row editing works* below)
     and the "What to save" policy into Tab 3;
   - dispatches to `_stage_<stage>`, which switches the notebook to that
     tab, arms a one-shot listener on the AppState channel the tab
     publishes on completion (`set_result`, `set_plane0`,
     `set_lowpass_ready`, `set_event_results`, `set_clusters_ready`,
     `set_xcorr_ready`) plus the stage-error channel, and calls the
     tab's own run method (`_on_run` / `_on_compute` / `_on_render` /
     `_on_run_full` ...);
   - on the completion publish, `_on_stage_done` records the timing and
     advances; on an error, `_fail_stage` records it and ends the row.

   Detection runs through Tab 3's own `_on_run`, so the batch produces
   the same per-recording artifacts as an interactive run (the
   `<plane0>/meta.json` provenance sidecar, z-drift QC outputs, etc.).
3. Update the row's status label (`queued` → `running <stage>` → `ok` /
   `failed` / `aborted` / `no_rois`). Any stage failure ends that row
   (its remaining stages are not run); the queue continues with the next
   row.

`core.batch_pipeline.run_recording` is a separate, headless (no-GUI)
orchestrator kept as a scripting entry point. Tab 0 does not call it,
and it is not kept in lock-step with the GUI path.

#### Zero-ROI ("genuinely noise") recordings

A recording that is just noise can finish detection with **no ROIs
surviving the cell filter**. `detection_run.compute_filtered_dff` then
writes no `r0p7_filtered_dff.memmap.float32`, so the lowpass stage (and
everything downstream) has nothing to read — the lowpass tab would error
in `_on_compute` without publishing `set_lowpass_ready`, hanging the GUI
batch forever. Immediately after detection, `_on_stage_done` calls
`_detection_has_no_rois(plane0)` (`utils.no_rois_survive`: the kept
count stamped with the filtered dF/F when there is one -- a zero-cell
rewrite keeps the old memmap on disk, so its presence proves nothing --
else, for runs made before stamps, filtered memmap present → ROIs exist,
else count `predicted_cell_mask` / `iscell`).
If zero, `_skip_row_no_rois` marks `lowpass … spatial_propagation` as
**skipped**, sets the row status to **`no_rois`**, and finalizes the row
normally — so the detection folder + figures that *were* produced are
kept. The separate headless orchestrator
`core.batch_pipeline.run_recording` (not used by Tab 0) applies the same
guard (`_no_rois_survive`) and returns `status="no_rois"`.

The zero-ROI case can also arise earlier: when neither Sparsery nor Cellpose
finds any ROI, detection raises `NoRoisDetected` (merge produced 0 ROIs). The GUI
batch recognises it by class name in the error text (the error crosses a
process boundary as text), records the detection stage as `no_rois`, skips
lowpass onward and finishes the row as `no_rois` rather than `failed`; the headless
`batch_pipeline.run_recording` does the same (`status="no_rois"`, later stages
`skipped`, no traceback). The row's closing log line now includes the error
text when the row did not finish `ok`.

### Abort behavior

The Abort button sets `_abort_flag` (a `threading.Event`) and
relabels itself to "Aborting..." until the batch finishes. Abort
is **graceful by design** — it doesn't kill a stage mid-flight
(suite2p / GPU compute / cluster linkage can't be safely
interrupted without corrupting state). Instead the flag is
checked at every stage transition:

1. Current stage runs to completion (could be seconds or minutes
   depending on which stage was active).
2. `_begin_stage(next_stage)` sees `_abort_flag` set → marks the
   current row's status `"aborted"` → calls `_on_row_done` (skips
   the remaining stages for this row).
3. `_on_row_done` triggers `_finalize_via_mirror_async`, which
   sets the mirror's `stop_event`. The mirror does ONE final
   drain pass (with `stability_window_s=0.0` so files written
   right before stop still get caught), then exits.
4. `_batch_next_row` sees `_abort_flag` set → calls
   `_batch_finish` (skips the remaining queued rows).
5. `_batch_finish` polls `_batch_finalize_threads` until every
   in-flight mirror drain + repoint + rmtree completes, then
   writes the report and restores the buttons.

**Background agents are NOT abandoned** — they drain whatever's
left on scratch to HDD before exiting, so the HDD copy is
consistent. The trade-off is that abort isn't instant: total
abort time = `(remaining current-stage time) + (mirror drain) +
(any previous rows' finalize threads finishing)`. The current
row's status label flips to `"aborting (waiting for {stage} to
finish)"` so the user can see what's blocking.

Second click on the Abort button (already disabled, but if it
somehow fires) is idempotent — logs "abort already requested;
please wait" and short-circuits.

### Scratch keep-set (what survives the SSD→HDD copy)

`logic.is_scratch_mirror_skippable` keeps the continuous mirror from
copying known-redundant artefacts to HDD in the first place, and
`logic.prune_scratch_tree(scratch_rec, ...)` deletes them from scratch
in the row-end finalize worker (after the mirror drains, before the
final sweep and rmtree), so the output folder never receives artefacts
the GUI can't reach.

**Dropped:**

- `**/data_raw.bin` / `**/data_raw_chan2.bin` — suite2p's
  pre-registration movie cache (written when `keep_movie_raw=True`).
  Same size as the registered `data.bin` (~8 GB on a 10-minute
  recording) but fully superseded once registration completes.
- `<rec>/detection/<X>/` for every `X` other than `_shared_reg` and
  `final` (`SCRATCH_DETECTION_KEEP_DIRS`). Tab 3 runs
  `sparse_plus_cellpose.run` with `save_root = <rec>/detection`, so
  this covers the per-pass folders it writes there:
  - `detection/sparsery_pass/` — per-pass `F.npy`, `Fneu.npy`,
    `spks.npy`, `stat.npy`; `merge_and_extract` folds the stat list
    into `final/` and re-extracts traces from the registered binary.
    Nothing reads the per-pass arrays after merge — ~300-500 MB of
    pure clutter per recording.
  - `detection/cellpose_pass/` (and `detection/cellpose_sam_pass/`
    when the Tier-2 pass is on) — `stat.npy` + masks, likewise
    consumed by `merge_and_extract` and not read after.
- `<rec>/sparsery_pass/` / `<rec>/cellpose_pass/` directly under the
  recording folder (`SCRATCH_RECORDING_INTERMEDIATE_DIRS`) — a
  defensive rule for an older flat layout; the current pipeline never
  writes there, so it is a no-op today.
- `**/*.tmp`, `**/*.lock` — suite2p partial-write artefacts.

**Kept:**

- `<raw.name>.tif` — the Zstd-compressed raw written by Tab 3's
  post-detection archive step. Top-level. Source of truth for any
  future re-registration; readable transparently by
  `tifffile.imread`.
- `_calliope_raw_paths.json` — sidecar listing the original raw
  source paths. Tab 1 writes it; detection uses it to find the recording, and the
  archive step to find what to compress.
- `detection/_shared_reg/suite2p/plane0/` — registration metadata
  only (`ops.npy`, `db.npy`, `settings.npy`, `reg_outputs/`). The
  `data.bin` binary is pruned by `prune_detection_intermediates`
  and the hardlink twin under `final/` is dropped by the archive
  step.
- `detection/final/suite2p/plane0/` — all suite2p detection outputs
  (`F.npy`, `Fneu.npy`, `stat.npy`, `iscell.npy`, `spks.npy`,
  `ops.npy`, `db.npy`, `settings.npy`, `detect_outputs.npy`,
  `predicted_cell_prob.npy`, `predicted_cell_mask.npy`,
  `r0p7_dff*.memmap.float32`, `r0p7_filtered_*.memmap.float32`,
  `r0p7_cell_mask_bool.npy`, `calliope_calibration.npy`,
  `calliope_summary.xlsx`). Note: `data.bin` is **no longer kept**
  — the archive step drops it because nothing downstream reads it.
- `r0p7_filtered_cluster_results/` — `C*_rois.npy`, `linkage.npy`, `linkage_roi_ids.npy`,
  `threshold_used.npy`, `_indices_are_suite2p` marker.
- `calliope_figures/<stage>/` — every batch-report PNG.
- `qc.gif`, `mean.npy` — Tab 1 outputs at the recording root.

Copies made by the import (`calliope_input_*`) and the `shifted_*.tif`
files of a 1.0.x run are **not kept** after the archive step; a re-run
reads the compressed raw. An original is never deleted by this clean-up,
whatever its name, and neither is a copy Suite2p needs (`required_copies`).

The patterns + keep set live in `SCRATCH_PRUNE_FILE_PATTERNS`,
`SCRATCH_RECORDING_INTERMEDIATE_DIRS` and `SCRATCH_DETECTION_KEEP_DIRS`
in `tabs/batch/logic.py`. Add to them if
a future stage starts writing more redundant intermediates; nothing
in the keep set should ever need explicit listing because the
default is "preserve".

### What to save (user-selectable output footprint)

The **What to save** group in Tab 0 (preset + three checkboxes, just
under **Save figures during batch**) lets the user drop large artifacts
they don't need, on top of the always-on prune above. **Always kept**
(every tab needs them to render): the `plane0` ROI arrays
`F`/`Fneu`/`spks`/`stat`/`iscell`/`ops`, the `r0p7_*` dF/F + low-pass
memmaps, `calliope_summary.xlsx`, and figures. **Defaults preserve
today's behavior exactly** — an untouched run drops nothing extra.

| Control | Default | Effect when changed | Consequence |
|---------|---------|---------------------|-------------|
| Keep suite2p registration (`data.bin`) | on | off → drop the registered movie `data.bin` (both the `_shared_reg/` and `plane0/` hardlink twins) | detection can't be re-run without re-registering from the TIFF |
| Keep copies of the original | on | off → drop `calliope_input_*` (and `shifted_*.tif` from 1.0.x) | re-running detection needs the original files |
| Archive raw TIFF (compressed) | off | on → write the Zstd-compressed raw into the output folder | adds a compact archival copy of the raw. An original already in the output folder is not compressed in place if it has ImageJ, OME or ScanImage metadata or more than one image series; the row's finalize line lists it |
| Preset **Keep everything** | selected | sets all three to defaults | today's behavior |
| Preset **Bare minimum (Calliope-only)** | — | registration + copies both off, archive off | smallest folder that still renders every tab |

Mechanics & wiring:

- `data.bin` and any copies are still **produced** during the run
  (detection consumes them); they are pruned at row finalize, not skipped
  at write time.
- The keep-flags thread from the three `BooleanVar`s through
  `prune_scratch_tree(..., keep_registration=, keep_shifted=, final_rec=)`,
  `is_scratch_mirror_skippable(...)`, `synchronous_final_sweep(...)`, and
  `mirror_sync_pass(...)`. The mirror skips dropped artifacts so they're
  never copied to HDD; the finalize prune also removes any twin the mirror
  already copied to `final_rec` (hence the `final_rec` argument).
- `data.bin` is hardlinked between `_shared_reg/data.bin` and
  `plane0/data.bin` (same inode — obs 663). **Both** twins are unlinked,
  or the inode survives via the remaining link and no space is freed.
  Dropping `data.bin` never touches the ROI arrays.
- **Single owner per artifact across scratch / non-scratch mode.** Tab 3's
  own end-of-detection archive (`Suite2pTab._archive_recording`, reading the
  `*_post_detection` param keys) runs at the tail of *every* detection,
  including batch runs (the batch tab drives detection via `det._on_run`).
  Left at its all-True defaults it would ignore the keep toggles and, in
  scratch mode, double-compress against the finalize worker.
  `BatchTab._apply_save_policy_to_detection_tab` (called from `_begin_stage`
  on every run, not just rows with per-row overrides) reconciles this:
  - **scratch mode** → Tab 3 archive disabled
    (`archive_post_detection=False`); the finalize worker owns compression
    (gated on `compress_raw_var`) and `prune_scratch_tree` owns the
    copies / `data.bin` keep-or-drop (gated on the keep toggles).
  - **non-scratch mode** → there is no finalize worker or
    `prune_scratch_tree` (outputs land directly at the final dir), so Tab 3's
    archive *is* the single owner: `compress_raw_post_detection` ←
    `compress_raw_var`, `delete_shifted_post_detection` ← `not keep_shifted`,
    `delete_final_data_bin_post_detection` ← `not keep_registration`.
- The finalize worker's optional raw archive runs via
  `core.detection_run.archive_recording_post_detection(compress_raw=True,
  delete_shifted=False, delete_final_bin=False)` so that step owns *only*
  compression — the keep/drop of copies + `data.bin` belongs solely to
  `prune_scratch_tree`, avoiding double-handling.
- Toggles are session-only (not persisted), matching **Save figures**.

### Export NWB file (optional)

An **Export NWB file** parameter (Output group, default off) writes a DANDI-style `<recording_id>.nwb` for each recording. When set, the export runs at the end of the row's pipeline — after event detection, so population event windows are included — and is mirrored to the output drive with the rest of the outputs. The file carries the ImagingPlane, per-ROI PlaneSegmentation (with `iscell` probability and ROI source), Fluorescence / Neuropil / DfOverF series, the OASIS deconvolved spike estimate, and event windows; imaging metadata is read from each recording's `meta.json`. NWB support is an optional dependency (`pip install 'calliope[nwb]'`). The step is best-effort: a missing pynwb or a write error is logged and never stops the batch.

### Continuous mirror (both single-drive and two-drive scratch)

Neither the mirror nor the final sweep deletes or replaces a file that a recording's import sidecar names as an original (`logic.is_original`), even when scratch holds a different file at that path. The originals named by the final folder's sidecars are taken once when the row's mirror starts (`logic.protected_originals`, compared by file identity and by path, for each original and for its archived copy in the recording folder), so mirroring a new sidecar over an old one does not remove that protection.

The transfer architecture is now uniform across drive layouts:
a daemon thread spawned at row start (`_start_mirror_for_row`)
polls scratch every 2 s and copies new/changed files to HDD
throughout the row's pipeline computation. The only difference
between single-drive and two-drive setups is whether the
mirror's copy operations are bandwidth-throttled:

- **Two-drive** (`_two_drive_layout=True`, set when
  `os.stat(scratch).st_dev != os.stat(output).st_dev` at run
  start): mirror runs **unthrottled** always. SSD reads and
  HDD writes are on different drives, so the mirror's HDD
  writes don't compete with the active stage's SSD reads.
- **Single-drive** (scratch and output on the same physical
  drive): **stage-aware throttle**. The mirror runs at full
  speed during every stage EXCEPT preprocess; during preprocess
  it caps at `SINGLE_DRIVE_FINALIZE_RATE_BYTES_PER_SEC`
  (10 MB/s by default) via `logic.throttled_copy2`. Rationale:
  preprocess and the start of detection read the source files from the
  shared drive — everything else (lowpass / events
  / clustering / xcorr / spatial) operates on scratch files +
  GPU and doesn't pull big bandwidth off the output drive. So
  during those stages the disk is fair game for the mirror to
  saturate. Hardlinks (`os.link`) bypass the throttle since
  they're metadata only.

**Sequence:**

1. `_batch_next_row` resolves `rec_save` and calls
   `_start_mirror_for_row(ident, scratch_rec, final_rec,
   throttle_provider=...)`. The provider is `None` in
   two-drive mode (always unthrottled), or a closure in
   single-drive mode that returns
   `SINGLE_DRIVE_FINALIZE_RATE_BYTES_PER_SEC` when
   `self._current_stage == "preprocess"` and `None` otherwise.
   The mirror worker calls the provider at the start of every
   sync pass so the throttle setting adapts as the pipeline
   advances through stages. Thread-safe via the GIL: single-
   attribute reads are atomic, and up to one pass (~2 s) of
   staleness across a stage transition is tolerable.
2. The pipeline runs: Tab 1 writes the QC files to scratch,
   Tab 3 writes plane0 outputs to scratch, Tabs 4-8 write
   memmaps and figures. After each write the mirror's next
   poll picks up the new file and copies it to HDD.
3. Each mirror pass via `logic.mirror_sync_pass(scratch, final,
   seen, inode_to_dst, throttle_bytes_per_sec=...)`:
   - Walks `scratch`, dedups already-synced files via the
     `(size, mtime)` cache in `seen`.
   - Skips intermediates the row-end prune would have dropped:
     `data_raw*.bin`, `sparsery_pass/`, `cellpose_pass/`,
     `detection/<not-keep>/` (e.g. `detection/sparsery_pass/`),
     `*.tmp`, `*.lock` (see `logic.is_scratch_mirror_skippable`).
   - Defers files whose mtime is < 1 s old — likely mid-write
     (suite2p flushing `data.bin` incrementally). The next pass
     catches them once writes stabilise.
   - Uses `logic.copy_one_dedup` so `_shared_reg/data.bin` ↔
     `final/data.bin` arrive at HDD as a hardlinked pair.
     Throttle (when set) paces each non-hardlink copy via
     `logic.throttled_copy2`.
   - Returns True iff anything was copied; the worker sleeps
     0.2 s after a busy pass (drain bursts) and 2 s when idle.
4. `_on_row_done` calls `_finalize_via_mirror_async(ident,
   scratch_rec, final_rec)`. The finalize worker:
   a. Sets the mirror's `stop_event`. The mirror does ONE more
      pass with `stability_window_s=0.0` so files written
      milliseconds before stop still get caught.
   b. Waits on the mirror worker's `synced` event (30 min
      timeout). Usually completes in seconds in two-drive mode;
      may take a few minutes in throttled single-drive mode if
      a lot of data landed late in the pipeline.
   c. Runs `logic.prune_scratch_tree` (catches any
      `data_raw.bin` that landed late, applies the keep toggles).
   d. Runs `logic.synchronous_final_sweep` — a size-checked
      copy of anything the mirror missed, so every output is at
      HDD before scratch is deleted — and, when **Archive raw
      TIFF** is on, the compressed-raw archive.
   e. Marshals `_repoint_pipeline_after_copy` to the Tk main
      thread; blocks on a 30 s timeout.
   f. `shutil.rmtree(scratch_rec)` — scratch fully freed.
      First attempt runs after a `gc.collect()` to release any
      memmap handles in the just-finished pipeline worker.

      The `_repoint_pipeline_after_copy` step (e above) does two
      things that matter for the rmtree: (1) rewrite path-string
      attributes (each tab's `_plane0` / `_final_plane0`, plus the
      AppState `plane0` / `lowpass_plane0` / `event_results` /
      `result` paths)
      so future reloads land on HDD, and (2) invoke each tab's
      opt-in `_repoint_after_copy(scratch, final)` hook. The hook
      handles two responsibilities the attribute walker can't:
      rewriting path data stored inside dict-valued attributes,
      and **explicitly nulling any `np.memmap` whose backing file
      lives under `scratch`** so Windows releases the file handle
      before the bulk rmtree fires.

      Tabs that hold long-lived memmap state implement the hook:
      - **Tab 3 (suite2p)** — rewrites `_panel_cache["plane0"]`
        (the path its curation popout reads `iscell.npy` /
        `stat.npy` from), rewrites any open `CurationPopout`'s
        `_plane0`, and drops `CurationPopout._dff` (the trace-strip
        memmap opened from `r0p7_dff.memmap.float32`).
      - **Tab 6 (clustering)** — drops `self._dff` (the filtered
        dF/F memmap stashed in `_on_done`) and the open
        `ClusterPopout._dff`. `_set_plane0` doesn't reset
        `self._dff` so without this hook the scratch handle would
        leak across recordings.
      - **Tab 7 (cross-correlation)** — drops `_dff_cache` if its
        memmap points under scratch. Next preview reopens lazily
        against the HDD twin.

      Without these explicit drops, the LAST row of a batch + any
      open popout would keep the scratch dF/F memmap locked
      indefinitely (no next-row publish to fire `_set_plane0`, no
      orphan sweep until the next batch starts), and the janitor
      would spin every 30 s with no progress until app exit. New
      tab-level memmap caches need a corresponding `_repoint_after_copy`
      entry on their tab — the batch tab stays decoupled from
      tab internals.

      If rmtree still fails on the first try (e.g., antivirus is
      scanning, or a popout reopened the memmap between the drop
      and the rmtree), a second attempt fires after a 2 s wait +
      another `gc.collect`. Anything still locked is enqueued to
      the long-lived **scratch janitor** (a daemon thread started
      in `__init__`) which retries every 30 s until the handles
      release. The user is never asked to clean up manually.
5. Row status flips from `"<status> (transferring)"` to
   `"<status> (done)"` once the finalize worker finishes.

**Throttle trade-off** - at 10 MB/s the throttle only applies
during the preprocess stage; everything else runs at full
disk speed. Preprocess typically lasts 1-5 minutes on a
single-drive setup, during which the mirror copies at most
~30-150 MB before unthrottling. The rest of the row's
SSD->HDD work happens at saturated bandwidth. Tune
`SINGLE_DRIVE_FINALIZE_RATE_BYTES_PER_SEC` in
`tabs/batch/logic.py` if you want a different preprocess-time rate; the
non-preprocess passes ignore it.

**Trade-offs / failure modes:**

- Mirror copies are eventually consistent: a file written
  mid-row might be copied multiple times (once per poll
  interval where its mtime advanced) until writes stabilise.
  Worst case is wasted HDD bandwidth, not data loss.
- Mirror drain timeout (30 min): logs and proceeds; the
  synchronous final sweep still copies anything left before the
  rmtree.
- Repoint timeout (30 s): logs and proceeds with rmtree;
  user retries via Browse if they hit a stale AppState path.
- `_mirror_workers[ident]` carries the state until
  `_finalize_via_mirror_async` pops it; the worker thread is
  added to `_batch_finalize_threads` so `_batch_finish`'s wait
  phase joins it before writing the report.

### Scratch capacity pre-flight

Before popping each row, `_batch_next_row` calls
`_check_scratch_capacity(next_row)` (scratch-routing branch only)
to decide whether scratch has room for the row's peak footprint:

- **Budget:** `_row_scratch_budget(row)` sums the row's source
  TIFF sizes and multiplies by `_SCRATCH_BUDGET_MULTIPLIER = 3.2`.
  That covers the peak mid-detection footprint:
  a copy of the original, if made (~1.0×) + registered `_shared_reg/data.bin` (~1.0×)
  + `sparsery_pass/data.bin` (~1.0×) + final outputs (~0.2×). The
  per-row prune drops the two ~1.0× binaries after extraction, and
  the post-detection archive (Tab 3 step 6) then compresses the
  raw into the recording folder, deletes copies, and drops
  the orphaned `final/data.bin` — the residual stabilises around
  ~0.7× source-size per recording (~0.5× compressed raw + ~0.2×
  npy outputs). Budget is still sized to the peak, not the
  residual.
- **Margin:** `_SCRATCH_SAFETY_MARGIN_BYTES = 2 GB` so filesystem
  overhead and suite2p's transient working files don't push us
  over a tight budget.

Three verdicts:

- `"ok"` — free ≥ needed + margin. Pop the row and start
  preprocess.
- `"wait"` — free is below the threshold, but at least one
  finalize thread is alive or the janitor queue is non-empty.
  Re-arm via `self.after(_SCRATCH_PREFLIGHT_RETRY_MS,
  _batch_next_row)` (15 s) and check again. The GUI stays
  responsive; the row stays at the head of the queue. Log line
  throttled to once per minute so a slow finalize doesn't fill
  the console.
- `"fail"` — free is below the threshold AND nothing is in
  flight. No cleanup will ever free more space, so pop the row,
  call `_fail_row_no_space(row)` (records the failure in
  `_batch_results`, sets status to `"failed (no scratch space)"`,
  emits one error line), and advance to the next row. The
  failure shows up in the final `batch_report.csv` so the user
  can re-queue once they free space.

This is a heuristic, not a guarantee: rows we can't `stat`
contribute 0 to the budget, and `shutil.disk_usage` failures
fall through to `"ok"` (defer to runtime disk-full handling).
The pre-flight is a circuit-breaker for the common case where
a finalize hasn't drained yet; it doesn't replace the
`OSError(Errno 28)` propagation if something genuinely runs out.

### Row status and the janitor

Each row's status label runs through the following transitions during scratch-routed batches:

| State | Set by |
|---|---|
| `queued` | `_on_run_all` at queue start. |
| `running <stage>` | `_begin_stage(stage)` at each stage start. |
| `<status> (transferring)` | `_on_row_done`; row's HDD copy is still draining in the daemon mirror. |
| `<status> (cleanup pending)` | `_finalize_worker` when the row-end rmtree hit a lock and handed `scratch_rec` to the janitor. |
| `<status> (done)` | `_finalize_worker` on a clean rmtree, OR the janitor's `_mark_row_cleanup_done` callback after a successful retry. |
| `failed (no scratch space)` | `_fail_row_no_space` from the capacity pre-flight. |

The janitor binding lives in `_cleanup_row_map: dict[Path, (row, base_status)]`. When `_finalize_worker` enqueues a still-locked scratch_rec it also writes the binding; when the janitor's pass succeeds it pops the binding and schedules `_mark_row_cleanup_done(row, base_status)` on the Tk main thread via `_after_safe`. End-of-batch leftovers swept into the queue by `_batch_finish` have no row binding (they're not in `_rows` anymore) — the janitor still clears them, just without a row label to update.

### Deferred scratch cleanup (scratch janitor)

A daemon thread (`_scratch_janitor_loop`) is started in
`BatchTab.__init__` and lives for the lifetime of the tab. It
polls `_cleanup_queue` (a `list[Path]` guarded by
`_cleanup_queue_lock`) every `_CLEANUP_RETRY_INTERVAL_S` (30 s):

- `gc.collect()` before each `shutil.rmtree` attempt so any
  recently-released Python `np.memmap` references give up their
  Windows file handles before we retry.
- Entries that no longer exist (cleared since last pass) are
  removed from the queue.
- Successful rmtrees log `"scratch janitor: cleared <path>"`.
- Failures stay in the queue for the next pass.

Two enqueue paths:

1. **Row-end finalize fallback.** When `_finalize_via_mirror_async`'s
   two rmtree attempts both fail, the leftover `scratch_rec` is
   handed to the janitor. The row's finalize log line shows
   `[deferred: N files (X GB) still locked; janitor will retry
   every 30s]` instead of the old `WARN ... manual cleanup needed`
   message.
2. **Orphan sweep at batch start.** `_sweep_scratch_orphans` runs
   inside `_on_run_all` (scratch-routing branch only): it scans
   the user's scratch root and queues every subdirectory whose
   name isn't an active row identifier. Catches the case where a
   previous batch crashed, was force-quit, or hit a hard lock
   that never released before app exit. On fresh app startup all
   prior process handles are gone, so these orphans clear on the
   first janitor pass.

The janitor's existence means the user never sees a "manual
cleanup needed" message. The batch-finish "scratch not empty"
case now reports a one-liner stating the janitor will handle
the residuals and proceeds without any required action.

The pre-2026-05-11 architecture had two separate transfer
strategies (row-end semantic-priority finalize for single-drive
vs continuous mirror for two-drive). Unified to the mirror-only
design after the user pointed out that single-drive could use
the same mirror with throttle as the only difference. Code
deleted in the unification: `_finalize_to_disk`,
`_finalize_to_disk_async`, `_phase_copy_files`,
`_phase_delete_source_files`, `_is_background_path`,
`_copytree_dedup_hardlinks`, `_move_tree_dedup_hardlinks`
(all module-level helpers that supported the four-phase
finalize path).

### Same-drive contention warning (pre-run check)

Before the force-rerun confirmation in `_on_run_all`, the tab
runs `_check_drive_collisions(out)` to compare
`os.stat(path).st_dev` across the output folder, every queued
source TIFF, and the optional scratch dir. Same `st_dev` =
same partition = same physical drive (works on Windows + Linux;
exotic LVM / RAID setups may be missed, but the common
single-disk-per-mountpoint case is covered).

Two contention modes get called out:

- **Source + Output on same drive** — HDDs collapse to ~30–60
  MB/s during mixed read+write because the head seeks between
  the next row's preprocess read and the previous row's
  finalize write. 2–5× throughput drop.
- **Scratch + Output on same drive** — the SSD→HDD transfer
  becomes same-drive copying; the fast-disk savings disappear.

When either issue is detected, a modal dialog lists the
specific paths involved and offers proceed/cancel. Best-effort:
`stat` failures (unreachable mountpoint, etc.) are silently
ignored so the warning never blocks a legitimate run.

---

## Scratch dir (optional fast-disk routing)

Calcium-imaging pipelines are I/O-bound: the registered movie
(`detection/_shared_reg/suite2p/plane0/data.bin`, often 8+ GB) gets read
many times during detection, dF/F, and event extraction. When the
**Scratch dir (SSD)** field is set, the Batch tab redirects every
recording's working directory to that path during the run, then
bulk-copies the finished tree to the slow output folder and deletes the
scratch copy. The model is:

- Read each source file twice from the slow drive (import, then
  registration), or once with *Copy the original first*.
- Write the suite2p binary, all per-pass
  detection outputs, dF/F memmaps, and figures to scratch.
- While the row runs, the continuous mirror (see *Continuous mirror*
  above) copies finished files from scratch to the output folder.
- After the row finishes (success or failure), `_on_row_done` calls
  `_finalize_via_mirror_async(ident, scratch_rec, final_rec)`, which
  spawns a daemon thread that stops the mirror and waits for its final
  pass, prunes redundant artefacts, runs the synchronous final sweep,
  marshals `_repoint_pipeline_after_copy` to the Tk main thread (every
  in-memory plane0 reference under `scratch` is rewritten to its HDD
  twin — `AppState.plane0`, `AppState.lowpass_plane0`,
  `AppState.event_results["plane0"]`, the `AppState.result` paths, and
  every tab's `_plane0` / `_final_plane0` cache — by direct attribute
  writes, so no subscriber re-fires), and finally rmtrees scratch.
  Anything still locked goes to the scratch janitor. The full
  sequence is under *Continuous mirror* above.
- The orchestrator advances to the next row immediately after
  `_on_row_done` spawns the worker, so the SSD-bound preprocess
  of recording N+1 overlaps with the HDD-bound copy of recording
  N. `_batch_finalize_threads` tracks every in-flight worker;
  `_batch_finish` polls the list and waits for every thread to
  join before writing `batch_report.csv` so the report's `plane0`
  paths are guaranteed to exist on disk.
- The plane0 path in `_batch_results` is rewritten to its projected
  HDD location synchronously in `_on_row_done`, so the report sees
  the right path even though the file hasn't physically landed yet
  when the rewrite happens.

The user's slow output folder still ends up with the full set of
outputs, including `_shared_reg/` so a manual GUI re-run picks up the
cached registration.

If finalize fails (disk full, permission denied) the scratch tree is
left intact and a recovery hint is logged. Leave the field blank to
skip scratch entirely — the row state machine then writes directly to
the slow output folder, matching pre-scratch behavior.

---

## What lands on disk per row

```
<output>/<identifier>/
├── <raw.name>.tif                     ← Zstd-compressed raw (archive step)
├── _calliope_raw_paths.json           ← sidecar locating the originals
├── mean.npy, qc.gif                   ← Tab 1
├── detection/final/suite2p/plane0/    ← Tab 3 (F/Fneu/stat/ops/iscell + dF/F memmaps + cellfilter + meta.json + zdrift_qc.png/zdrift_pc1.csv; data.bin dropped)
├── detection/_shared_reg/suite2p/plane0/   ← registration metadata only (no data.bin)
├── <recording_id>.nwb                  ← optional (Export NWB file on)
├── calliope_summary.xlsx              ← Recording + ROIs (detection stage) + EventWindows/EventOnsets/RoiEventTimes/EventMonotonicity (event-detection stage) + Clusters (clustering stage) sheets. The `Recording` + `ROIs` sheets are written by `detection_run.run_detection(write_summary=True)`; before 2026-05-28 the batch detection stage wrote no sheets, so the workbook had no ROIs sheet and only got a Recording sheet if event detection ran.
├── calliope_figures/
│   ├── manifest.json                  ← rec_id, calliope_git_sha, gcamp_variant, tau, fs, pix_to_um, n_cells_{kept,total}, cellfilter_ckpt_sha256, full params dict
│   ├── preprocess/qc.gif              ← copy of Tab 1's QC GIF
│   ├── detection/{all_rois,kept_rois}.{png,svg}
│   ├── lowpass/{fft,raw_dff,lowpass_dff}.{png,svg}
│   ├── event_detection/{heatmap,raster,event_detection}.{png,svg}
│   ├── clustering/{dendrogram,spatial_clusters}.{png,svg}
│   ├── crosscorrelation/{full,per_event}.{png,svg}
│   └── spatial_propagation/event_001.{png,svg}, event_002.{png,svg}, ...
└── (cluster_results / cross_correlation_full subfolders as Tabs 6/7 produce)
```

Per-recording footprint: ~6.5 GB on a 10-min 512×512 @ 15 fps recording (~4.5 GB compressed raw + ~1.9 GB npy outputs). Down from ~20 GB in the pre-archive layout. `data.bin` (~9 GB, hardlinked) is dropped post-detection.

Across the whole batch:

```
<output>/
├── calliope_batch.json                ← queue snapshot (rows + per-row params + defaults)
└── batch_report.csv                   ← one row per recording, one column per stage
```

`batch_report.csv` columns: `recording_id, status, plane0, total_s, error,
<stage>_status, <stage>_duration_s` for each `stage` in
`(preprocess, detection, lowpass, event_detection, clustering,
crosscorrelation, spatial_propagation)`.
`error` is the row-level failure reason; when a stage fails it reads
`<stage>: <exception text>` (including the OOM "gave up after N
retries" suffix).

---

## Persistence

`calliope_batch.json` is written automatically on every Run All:

```json
{
  "default_params": { ... 74 keys ... },
  "scratch_dir": "C:/calliope_scratch",
  "rows": [
    {
      "identifier": "2025-01-15_00001",
      "tiffs": ["/data/experiment/00001.tif"],
      "params": { ... overrides only — usually empty ... }
    },
    ...
  ]
}
```

The **Reload queue** button restores the queue from the JSON in the current
output folder (so you can quit the GUI mid-run, restart, and pick up the
queue).

---

## Advanced settings (Edit params… / Apply settings to selected)

**The batch tab has almost no advanced settings of its own.** Its
`Edit params…` dialog (per row) and `Apply settings to selected`
dialog (defaults → checked rows) are the *same* `AdvancedDialog`
every stage tab uses — they just open it against a **union**
PARAM_SPEC, `BatchTab.PARAM_SPEC = build_batch_param_spec()`
(in `tabs/batch/logic.py`), that concatenates each stage tab's own
PARAM_SPEC. So most knobs in this dialog are documented in the
per-tab READMEs; only a handful of keys are genuinely batch-owned
(synthesized in `build_batch_param_spec` because they have no native
PARAM_SPEC entry on their tab).

### How per-row editing works (mechanism)

- A row's `Edit params…` button calls `BatchRow._on_edit_params`:
  it layers `row.params` on top of `BatchTab.default_params`, opens
  `open_advanced(..., self.tab.PARAM_SPEC, merged)`, and on OK stores
  the edited dict back as `row.params`. Rows added in the GUI start
  from a full copy of `default_params`; rows loaded from a CSV or JSON
  may carry only some keys (or none). The dict round-trips through
  `calliope_batch.json` as `"params": {…}`.
- `Apply settings to selected` calls `BatchTab._on_edit_defaults`:
  it opens the dialog against a copy of
  `default_params`, then writes the result into `default_params` and
  `merge_defaults(...)` onto every **checked** row. Use `Select all`
  first to hit every row.
- Edited values only take effect at run time because
  `_apply_row_params_to_tabs` dispatches the row's **effective**
  params to each tab's public `apply_batch_row(params, log=…)` seam
  right before that tab's run method fires. Effective params are the
  union-spec defaults, overlaid by `BatchTab.default_params`, overlaid
  by `row.params`, so a key a row doesn't set (a blank or partial CSV
  `params` cell) means "batch default" — it never inherits the
  previous row's value. The Tab 5 keys that sit outside every
  PARAM_SPEC (`manual_subset_enabled`, `manual_roi_spec`,
  `onset_source`) are pinned to Tab 5's widget defaults (off, empty,
  `derivative`) by `ROW_FIXED_DEFAULTS`, so a subset or `spks` onset
  source set on one row does not leak into the next. `default_params` is snapshotted when **Run
  all** starts, so every stage of every row in that run sees the same
  batch defaults. The NWB export and the OOM resource profile read the
  same effective params. The batch runner never pokes tab internals —
  a rename inside a tab surfaces as a loud error there, not a silent
  no-op here.
- Group labels are renamed with a numbered stage prefix
  (`1. Import - QC GIF`, `2. Detection - dF/F`,
  `3. Low-pass - Butterworth`, …) so the dialog reads top-to-bottom
  in pipeline order.

### Reused per-tab knobs (documented elsewhere)

These come straight from each stage tab's PARAM_SPEC; edit them here
exactly as you would on the tab itself. **For "what it does / what it
means to you" on each, see the linked tab README's Advanced settings
section** — they are not duplicated here.

| Dialog group prefix | Source PARAM_SPEC | Count | Per-tab reference |
|---|---|---|---|
| `1. Import` | `PreprocessTab.PARAM_SPEC` | 8 | [Tab 1 — Import](../preprocess/README.md) |
| `2. Detection -` | `Suite2pTab.PARAM_SPEC` | 27 (Sparsery / Cell filter / Cellpose / Merge / Cellpose-SAM / dF/F / Pixel scale / GPU / QC / Re-detect) | [Tab 3 — Suite2p detection](../suite2p/README.md) |
| `3. Low-pass -` | `LowpassTab.PARAM_SPEC` | 3 (Butterworth / SG derivative; the two slider-bound entries `cutoff_min` / `cutoff_max` are left out because only Tab 4's own dialog applies them) | [Tab 4 — Low-pass](../lowpass/README.md) |
| `4. Events -` | `EventDetectionTab.PARAM_SPEC` | 32 (per-ROI hysteresis + onset refinement / display / population density / peaks / baseline / boundaries / Gaussian fit) | [Tab 5 — Event detection](../event_detection/README.md) |

### Batch-owned settings (synthesized here)

The keys below exist **only** in the batch union spec (they have no
PARAM_SPEC entry on their source tab — they live as Tk vars, slider
values, or `run_*()` kwargs that the batch runner has no other way to
expose). Defaults are exactly as in `build_batch_param_spec`.

#### 2. Detection — dF/F (GCaMP τ)

These two surface Tab 3's GCaMP τ controls, which are Tk vars
(`gcamp_var` / `custom_tau_var`) on the suite2p tab, not PARAM_SPEC
entries. `Suite2pTab.apply_batch_row` writes them back onto those
vars at run time.

- **`gcamp_variant`** — *choice*, default = first entry of
  `Suite2pTab.GCAMP_OPTIONS`.
  - **What it does:** picks a calcium-decay time constant τ from the
    preset GECI table; that τ is handed to suite2p's OASIS
    deconvolution (the `tau` op) when spikes are estimated. The choice
    list is imported from `Suite2pTab.GCAMP_OPTIONS` so it stays in
    lockstep with the tab.
  - **What it means to you:** set it to the indicator you actually
    injected (e.g. GCaMP6f vs 6s vs jGCaMP8). A too-fast τ over-splits
    a slow transient into multiple inferred spikes; a too-slow τ
    smears fast events together. Only affects the deconvolved
    `spks.npy`; raw F / dF/F are unchanged.
- **`gcamp_tau_custom`** — *float*, default = `0.0`.
  - **What it does:** a positive value overrides the variant dropdown
    and is passed verbatim as suite2p's τ (seconds). `0` means "use
    the `gcamp_variant` τ".
  - **What it means to you:** use it for an indicator not in the
    preset list, or a rig-calibrated τ from your own decay fits.
    Interacts with `gcamp_variant`: a non-zero custom τ wins, so the
    dropdown is ignored while this is set. Leave at `0` unless you
    have a measured number.

#### 5. Clustering

No clustering tab contributes a PARAM_SPEC, so these three are
hand-built and flow into `core.clustering.run_clustering`.

- **`prefix`** — *str*, default = `"r0p7_filtered_"`.
  - **What it does:** selects which dF/F memmap clustering reads
    (`<prefix>dff.memmap.float32`). `r0p7_filtered_` uses the
    cell-filter–masked traces (kept ROIs only); `r0p7_` would use all
    ROIs.
  - **What it means to you:** leave it at the filtered default —
    that's the population the rest of the pipeline analyses. Change
    it only if you deliberately want to cluster the unfiltered ROI
    set (debugging the cell filter).
- **`threshold`** — *float*, default = `0.0` (= auto).
  - **What it does:** the Ward-linkage cut height. `0` (passed as
    `None`) routes to `auto_choose_threshold(Z, target_counts=(4,5))`
    (inside `run_clustering`), which picks the fraction-of-max-height
    cut that lands the cluster count near the target band; any
    positive value is used directly as the `fcluster` distance
    threshold.
  - **What it means to you:** keep `0` for the data-driven cut.
    Raising a manual threshold merges clusters (fewer, larger);
    lowering it splits them (more, smaller). Only override when the
    auto-cut consistently gives you a count you disagree with on your
    recordings.
- **`palette`** — *str*, default = `"tab10"`.
  - **What it does:** the matplotlib colormap name used to color
    clusters in the dendrogram / spatial-cluster figures.
  - **What it means to you:** cosmetic only. Switch to a
    higher-cardinality palette (e.g. `tab20`) if you routinely get
    more clusters than `tab10`'s 10 distinct colors.

#### 6. Cross-correlation

Hand-built; consumed by `core.crosscorrelation` (`batch_xcorr_clusters`).

- **`max_lag_seconds`** — *float*, default = `2.0`.
  - **What it does:** the lag search-window radius. Converted to
    frames as `L = floor(max_lag_seconds * fps)`
    (`batch_xcorr_clusters`); the best-lag scan runs over
    `[-L, +L]`.
  - **What it means to you:** raise it if you expect slow propagation
    across the FOV (larger lags will be found); lower it to restrict
    the search and speed it up. Too large wastes compute and can pick
    up spurious far-lag peaks.
- **`zero_lag`** — *bool*, default = `True`.
  - **What it does:** also computes the Pearson r at lag 0
    (`zero_lag_corr`) alongside the best-lag correlation.
  - **What it means to you:** leave on if you want synchrony at zero
    lag reported separately from the lag-shifted max. Turning it off
    skips that extra matrix (marginally faster, one fewer output).
- **`use_gpu`** — *bool*, default = `True`.
  - **What it does:** runs the correlation on CuPy when available
    (`use_gpu = bool(use_gpu and cp is not None)`,
    `batch_xcorr_clusters`); falls back to NumPy otherwise.
  - **What it means to you:** keep on for speed on a CUDA box; the
    code silently falls back to CPU if CuPy is missing, so it's safe
    to leave True. The OOM auto-retry path forces this off on the
    conservative pass.
- **`n_shuffles`** — *int*, default = `10000`.
  - **What it does:** number of circular-shift null draws per ROI
    pair; adds `p_value` / `p_value_fdr` columns to the summary CSVs.
    `0` skips the test. Ignored by per-event runs.
  - **What it means to you:** raising it barely changes the run time, but
    the smallest p is also limited to about the lag window divided by
    the recording length (≈ 0.002 for ±2 s in 28 min).
    Set 0 for a fast exploratory batch.
- **`compute_partial`** — *bool*, default = `False`.
  - **What it does:** computes the population partial-correlation
    matrix once and adds `partial_corr_zero_lag` plus a
    `CAxCB_corr_heatmaps.png` per cluster pair (full-recording run
    only; auto-skipped when `N_union >= 0.5*T`).
  - **What it means to you:** turn on to separate direct coupling
    from a shared driver; costs one precision-matrix solve plus a
    heatmap per pair.

#### 7. Pipeline-wide — dF/F baseline (suite2p detection)

Hand-built; passed to `core.detection_run` (`baseline_mode` /
`baseline_min` kwargs of `run_detection` / `compute_dff_memmaps`). Named
`dff_baseline_mode` / `dff_baseline_min` (not `baseline_mode`) so they
never collide with Tab 5's population-event `baseline_mode`.

- **`dff_baseline_mode`** — *choice* `["first_n", "rolling"]`,
  default = `"first_n"`.
  - **What it does:** chooses the F₀ for dF/F. `first_n` = mean of the
    first `dff_baseline_min` minutes per ROI; `rolling` = a 45 s
    window, 10th-percentile baseline. `first_n` is also the only mode
    the GPU dF/F fast path supports (`_maybe_run_dff_gpu` — `rolling`
    forces the per-ROI CPU path).
  - **What it means to you:** use `first_n` when the recording starts
    quiet (clean pre-stimulus epoch). Switch to `rolling` if there's no
    clean baseline window or slow drift over the recording — at the
    cost of dropping off the GPU path (slower).
- **`dff_baseline_min`** — *float*, default = `2.0` (minutes).
  - **What it does:** the length of the `first_n` baseline window
    (`baseline_sec = baseline_min * 60`, `_maybe_run_dff_gpu`).
    Ignored when `dff_baseline_mode == "rolling"`.
  - **What it means to you:** raise it to average over a longer quiet
    epoch (steadier F₀, but only valid if the recording really is
    quiet that long); lower it if activity starts early. Interacts
    with `dff_baseline_mode` — only meaningful under `first_n`.

#### 8. Output

- **`export_nwb`** — *bool*, default = `False`.
  - **What it does:** writes a DANDI-style `<rec>.nwb` at the end of
    each row (after event detection, so event windows are included)
    via `core.nwb_export`; the file is mirrored to the output drive
    with the rest of the outputs. Best-effort: a missing `pynwb` or a
    write error is logged and never stops the batch.
  - **What it means to you:** turn on if you need a standards-compliant
    archive for sharing/DANDI. Requires the optional extra
    (`pip install 'calliope[nwb]'`). Leave off otherwise — it's pure
    overhead. See **Export NWB file** above for the file contents.

#### Low-pass cutoff (slider-backed)

- **`cutoff_hz`** — *float*, default = `1.0` (Hz).
  - **What it does:** the Butterworth low-pass cutoff applied to every
    kept ROI when batch runs Tab 4. It's synthesized here because Tab 4
    binds the cutoff to a **slider**, not a PARAM_SPEC entry, so the
    batch dialog needs its own key.
  - **What it means to you:** lower it for heavier smoothing (kills
    high-frequency noise but can blur fast event edges); raise it to
    preserve sharper transients at the cost of more noise. Interacts
    with the Tab 4 slider-bounds knobs (in `3. Low-pass`) if you've
    moved the slider range.

### Inline "What to save" toggles (not in the dialog)

Separate from the Advanced dialog, the **What to save** group in the
tab body (three `BooleanVar` checkboxes + preset) tunes the output
footprint. These are session-only (not persisted) and documented in
full under [**What to save**](#what-to-save-user-selectable-output-footprint)
above: *Keep suite2p registration (`data.bin`)*, *Keep copies of
the original*, and *Archive raw TIFF (compressed)*, plus the
**Keep everything** / **Bare minimum** presets.

---

## Files

```
tabs/batch/
├── __init__.py    ← re-exports BatchTab
├── tab.py         ← BatchTab (queue + GUI-driving orchestrator), BatchRow
├── logic.py       ← scratch prune / mirror / copy helpers, build_batch_param_spec
└── README.md      ← (this file)
```

Tab 0 drives the GUI tabs, which call into the per-stage compute
modules in `core/`. `core/batch_pipeline.py` is a separate headless
orchestrator that Tab 0 does not use:

```
core/
├── batch_pipeline.py            ← run_recording (headless; not used by Tab 0)
├── preprocessing.py             ← Tab 1 (math + run_preprocess)
├── detection_run.py             ← Tab 3 pipeline
├── lowpass_run.py               ← Tab 4
├── event_detection_run.py       ← Tab 5
├── clustering.py                ← Tab 6 (math + run_clustering)
├── crosscorrelation.py          ← Tab 7 (math + run_crosscorrelation)
└── spatial.py                   ← Tab 8 (math + render_spatial_event_figures)
```

Note: stages whose math and headless wrapper were previously split
across paired `*_run.py` files have been consolidated. The remaining
`*_run.py` modules (`detection_run`, `lowpass_run`,
`event_detection_run`) keep that name because they have no separate
math counterpart — the algorithm lives in `core/utils.py` /
`core/sparse_plus_cellpose.py` / `core/suite2p_pipeline.py` and the
`*_run` file is just the headless wrapper.

---

## Reproducibility tips

- **Save the unified Advanced dialog before Run All.** The dialog returns
  immediately on OK and writes back into `BatchTab.default_params`. The
  next `_save_queue` (which fires inside `_on_run_all`) snapshots those
  defaults into `calliope_batch.json` alongside per-row overrides, so the
  JSON is the canonical record of what was actually run.
- **`batch_report.csv` is the audit log.** Re-run only the rows whose
  status is `failed` or `aborted`; the others have all their figures and
  per-tab outputs on disk already. Rows with status `no_rois` were
  genuinely noise (zero ROIs survived the cell filter) — their downstream
  stages are intentionally `skipped`, so there is nothing to re-run.
- **A stage worker that crashes fails-and-continues — it never stalls.**
  The driver triggers each stage's tab worker, then waits on a one-shot
  AppState "ready" signal. If the worker raises *before* publishing that
  signal, there is nothing to wait for, so the queue would hang forever.
  The fix: every analysis tab's `_on_error` calls
  `gui_common.report_stage_error(self.state, msg)`, which publishes the
  failure on the `AppState` stage-error channel (and, while a batch is
  active, suppresses the tab's blocking modal so it can't freeze the
  queue). `_arm_completion` (and the custom clustering / xcorr stages)
  subscribe to that channel and call `_fail_stage` the instant a worker
  errors — sharing the one-shot guard with the ready path so whichever
  arrives first wins. `state.batch_active` is set in `_on_run_all` and
  cleared in `_batch_finish`.
- **RAM out-of-memory => the recording is auto-retried conservatively.**
  If a stage worker dies with a memory-allocation error (`MemoryError`,
  numpy *"Unable to allocate…"*, CUDA/CuPy *"out of memory"*), the whole
  recording is **re-run from preprocess with progressively lower resource
  settings** before being marked failed — up to `_MAX_OOM_RETRIES` (2)
  attempts. `_fail_stage` classifies the error via `_is_oom_error` and, if
  retries remain, calls `_retry_row_conservative`: it tears down the
  failed attempt race-free (stops the scratch mirror, rmtrees the partial
  scratch + HDD output) in a daemon thread, then re-queues the same row at
  the front. `_apply_resource_profile` (called each stage in
  `_begin_stage`) then applies the conservative bundle for
  `row._oom_attempt > 0`: suite2p `batch_size` ×0.5 then ×0.25 via the
  adaptive sizer's `conservative_scale` (`utils.AdaptiveBatchSizer`), GPU
  off (dF/F + xcorr), `nbins=500`, and a coarser preprocess QC downsample
  (the one preprocess allocation not covered by its streaming fallback).
  The overrides are snapshotted/restored so they never leak into later
  normal rows: on a normal attempt the GPU dF/F, xcorr GPU and QC
  downsample knobs are re-asserted from the row's effective params
  (blank = batch default, like every other key). Disk-full errors are **not** retried (smaller batches can't
  free disk) — they fall through to a normal failure. RAM OOM is most
  likely in detection/suite2p; the import itself is OOM-safe
  (single-TIFF shift auto-falls-back to streaming; the grouped path is
  already streaming), so re-running from preprocess is safe.
- **A failed stage ends only its own row.** Any stage failure marks the
  row `failed` (the failing stage's error goes into the report's `error`
  column) and skips that row's remaining stages; the next row starts
  normally. Spatial-propagation figures silently skip when event
  detection produced no event windows.
- **<2 ROIs => clustering + xcorr are skipped, not crashed.** Clustering
  needs at least two ROIs (hierarchical linkage is undefined for a single
  trace — `pdist` on one column raises "empty distance matrix"). A
  recording with exactly one kept ROI clears detection / lowpass / events
  but can't cluster. After event detection, `_on_stage_done` checks
  `_kept_roi_count(plane0)` and, when `<2`, calls
  `_skip_clustering_xcorr_few_rois`: clustering + crosscorrelation are
  marked `skipped` and the row jumps to spatial propagation (which only
  needs events), so it still finishes with its event/spatial output.
  `core.clustering.ward_linkage` (re-exported as `tabs.clustering.logic.ward_linkage`)
  also raises a clear `ValueError` for this case, and the separate headless
  `batch_pipeline.run_recording` applies the same `_kept_roi_count` skip.
- **No events => per-event xcorr is skipped, not stalled.** When event
  detection finds zero population events, the xcorr tab's
  `_on_run_per_event` bails early without publishing `set_xcorr_ready`,
  which would otherwise hang the batch's two-step crosscorrelation
  completion counter. `_stage_crosscorrelation` checks
  `xc._event_windows` after the full-recording xcorr completes and, when
  empty, advances straight to stage-done. The full-recording xcorr (no
  events needed) still runs and its figures are kept. The headless
  `crosscorrelation.run_crosscorrelation` already guards the same case
  (`if event_windows is not None and len(event_windows) > 0`).
