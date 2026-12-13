# Tab 1 — Preprocess

**Goal.** Convert one or more raw multi-page TIFFs into:
- a uint16, non-negative TIFF (Suite2p's expected format),
- a `mean.npy` time-average,
- a `qc.gif` downsampled animated preview.

All outputs land under `<data_root>/<recording_name>/`.

History: an earlier `detect_blobs_on_mean` step wrote `blobs.npy` (LoG soma candidates) for Tab 2 to overlay on the mean image. Removed 2026-05-12 — nothing downstream consumed `blobs.npy`, and skipping the LoG pass saves a `skimage`/`scipy.ndimage` import cost on every preprocess.

---

## 1. Inputs

A list of raw TIFF stacks of shape `(T, Y, X)`:
- `T` = number of frames (~9000 for a 10-min recording at 15 fps).
- `Y, X` = the image dimensions (typically 512×512).
- `dtype` = signed or unsigned 16-bit integer; on some scopes the values can be **negative** because of dark-current correction.

If multiple TIFFs are selected, they are treated as **one continuous recording**: a single shift constant is computed across all of them so brightness is consistent across the join, and they are renamed with a zero-padded numeric prefix (`00_`, `01_`, … — padded to `max(2, digits)`, so `000_` only from 100 files up) so Suite2p's `natsort` reads them in order.

---

## 2. Pipeline steps

The driver function for a single TIFF is `preprocess_tiff` in `core/preprocessing.py`. For groups it's `preprocess_tiff_group`. Both run the same three logical steps; the group version replaces step 1 with a two-pass scan-then-write and accumulates the mean and QC frames inside that write pass.

> **Entry points.** `core/preprocessing.py:run_preprocess(src_tiffs, data_root, params, *, recording_name=None, figures_dir=None, progress_cb=None)` picks single vs grouped automatically and copies the QC GIF into `figures_dir` if provided; Tab 0's batch pipeline calls this. The interactive Tab 1 runs `core.preprocessing.preprocess_offload` in a child process (`core.offload.run_offloaded`, so the TIFF I/O can't freeze the GUI), which dispatches to `preprocess_tiff{,_group}`. Both entry points write the `_calliope_raw_paths.json` sidecar.

### Run vs Force rerun (Tab 1)

- **Status probe.** Selecting TIFFs or typing an identifier checks `<data_root>/<identifier>/` with `load_existing_preprocess(..., regenerate_shifted=False)`, so it never re-shifts anything on the GUI thread. Existing outputs enable **Force rerun**.
- **Run** with shifted TIFFs already on disk loads them and publishes the result without recomputing. If the folder was archived by Tab 3 (shifted TIFFs pruned, raw sidecar present and the raw still findable), Run regenerates the shifted TIFF(s) from the raw in a child process (`core.preprocessing.load_existing_offload`) before publishing, because Tab 3 needs them. Otherwise Run preprocesses the selected TIFFs.
- **Force rerun** asks for confirmation, then rewrites every output. For groups it passes `force=True` → `preprocess_tiff_group(..., overwrite=True)`, so existing `NN_shifted_*.tif` files are rewritten too. Without `overwrite` (a plain Run, or batch), the group path reuses an existing shifted file only when its page count matches its source; a shorter file left by a killed run is rewritten.

### Step 1 — Shift to non-negative uint16

For Suite2p, pixel values must fit in `uint16` (range `[0, 65535]`). Raw frames may have negative values, so we shift the entire stack by `−min(stack)` (which is `0` if the min is already non-negative).

**Single-file fast path** (`shift_tiff_to_uint16`):

```python
data = tifffile.imread(src).astype(np.int32)  # whole stack into RAM
data += abs(min(data))                        # make global min = 0
if data.max() > 65535:
    raise ValueError(...)                     # exceeds uint16 max (65535 is valid)
data = data.astype(np.uint16)
tifffile.imwrite(dst, data)
```

**Streaming fallback** (`_shift_tiff_streaming`) — triggered when the in-RAM read raises `MemoryError`, or up front when ~4× the file size won't fit in 80% of available RAM (`_check_fits_in_ram`; Windows otherwise spills a too-big read into the page file instead of raising, which stalled a 23 GB in vivo stack on a 34 GB machine). `compress_raw_tiff` runs the same check (~2.5×) before its in-RAM read. Two passes:

1. **Scan**: open `tifffile.TiffFile(src)`, iterate over `tf.pages`, track per-page `min` and `max`, accumulate global `gmin`, `gmax`. No frame held in RAM beyond the current one.
2. **Write**: open the source again and a `TiffWriter(dst, bigtiff=True)` (BigTIFF avoids the 4 GB single-file cap), shift each page by `−gmin`, cast to `uint16`, write.

**Group path** (`preprocess_tiff_group`): does Pass 1 across **every** input file before computing the shared shift constant, so the relative brightness across files is preserved. Pass 2 writes each shifted file independently.

**Why this ordering matters biologically.** Per-file shifts would introduce phantom intensity steps at file boundaries that look exactly like calcium events. The group path's single shared shift constant is the only way to keep the dF/F baseline coherent across stitched files.

---

### Step 2 — Mean image

Single file: `mean = movie.mean(axis=0)`, cast to `float32`, save as `mean.npy`.

Group: inside the pass-2 write loop, each shifted frame is added to a running `float64` 2D accumulator (and added to the current QC block, see Step 3); the sum is divided by the total frame count at the end. This avoids materialising the concatenated movie and avoids re-reading the shifted output.

---

### Step 3 — QC GIF

`make_qc_gif(movie, gif_path, downsample_t=4, max_size_px=512, playback_fps=15, clip_low=1, clip_high=99.5)`:

1. **Time downsample.** In the pipeline this happens before `make_qc_gif`, during the shift read loop, as **block means** (since 2026-12-08): each GIF frame is the mean of `block = max(downsample_t, ceil(T / max_frames))` consecutive movie frames (`qc_block_size`; `max_frames` default 1000, the last block may be short). `make_qc_gif` itself still keeps every `downsample_t`-th frame of whatever it is given, and the pipeline passes `downsample_t=1`.
2. **Intensity rescale.** Clip to `[percentile(1), percentile(99.5)]`, rescale to `[0, 255]`, cast to `uint8`. Robust percentiles, not min/max.
3. **Spatial downscale** (PIL bilinear) until the long edge ≤ `max_size_px`.
4. **GIF write** via `PIL.Image.save(append_images=...)` with `duration=1000/playback_fps` ms per frame, `loop=0`, `optimize=True`.

For groups, one block accumulator runs over the concatenated movie, so blocks continue straight across file boundaries; the block means go into one preallocated stack (no `np.stack` copy) and are encoded with `downsample_t=1`.

**Why block means and a cap (2026-12-08).** Every-Nth sampling can drop a brief artefact (a bubble, a jump) that falls between kept frames; a block mean averages it in instead, dimmed by the block size (a change far smaller than the block can round away). The cap keeps long recordings reviewable: 25,000 movie frames used to give a 6,250-frame, ~1 GB GIF; now 1,000 frames (blocks of 25). 1,000 frames at 512 px is ~250 MiB decoded, which fits Tab 2's scrub-cache budget (256 MiB, or a quarter of free RAM if that is less), so on most machines its slider shows every GIF frame; a bigger `max_frames`, or a machine short of RAM, gets block averages in the cache instead. Memory: the QC stack never has more frames than before (far fewer for long recordings: 3.1 GB → 0.5 GB for 25,000 frames of 512², peak at least 6.4 → 1.1 GB measured; the 6.4 GB run already used the preallocated stack, so the old path peaked higher), at the cost of a few frames of scratch (one `uint32` accumulator plus one temporary frame; per-block sums in the in-RAM path). A short recording below the cap at `downsample_t=1` therefore peaks a few frames higher than before. Batch OOM retries halve `max_frames` per level as well as raising `downsample_t`.

**Old vs new `qc.gif`.** GIFs written before 2026-12-08 hold every `downsample_t`-th frame with no cap (e.g. 6,250 frames for 25,000); newer ones hold block means, at most `max_frames` frames. Frame counts therefore differ between old and new runs of the same recording. Tab 2 plays both; re-run Tab 1 (Force rerun) to regenerate an old one.

---

## 3. Outputs (on disk)

```
<data_root>/<recording_name>/
├── shifted_<orig>.tif        ← single-file path
│   or 00_shifted_<orig>.tif, 01_shifted_<orig>.tif, ...   ← group path
├── mean.npy                  ← float32, shape (Y, X)
├── qc.gif
└── _calliope_raw_paths.json  ← raw source paths for the archive step
```

The `PreprocessResult` dataclass that gets passed to other tabs records:
- `out_dir`, `shifted_tiff`, `qc_gif`, `mean_image_path`
- `n_frames` (group total; `-1` when loaded from disk)
- `shape_yx`
- `raw_paths` — absolute paths to the original raw TIFF(s) used for this recording
- `shifted_paths` — every shifted TIFF written for this recording

`_calliope_raw_paths.json` is a small JSON sidecar holding the raw source paths, written by both Tab 1 (`preprocess_offload`) and the batch runner (`run_preprocess`). Tab 3's post-detection archive step reads it back to compress the originals into the recording folder once detection has succeeded — see Tab 3's README, section *Post-detection archive* — and `load_existing_preprocess` uses it to regenerate the shifted TIFFs of an archived recording.

---

## 4. Discovery helpers

- `list_tiffs(folder, max_depth=0)` — BFS over the working directory, returns sorted `Path`s of `.tif/.tiff`. Default `max_depth=0` only scans the top level; the GUI's spinbox lets the user dig N levels deep.
- `load_existing_preprocess(out_dir, *, regenerate_shifted=True, progress_cb=None)` — reads `shifted_*.tif`, `mean.npy`, `qc.gif` from disk; returns a `PreprocessResult` with `n_frames=-1` (unknown without reopening). Used by the "load existing" code paths in Tabs 1 and 2 and the run loader. **Archived-state recovery:** if the shifted TIFFs have been deleted by Tab 3's post-detection archive step but `_calliope_raw_paths.json` is present, the shifted is regenerated on demand from the (now-compressed) raw — single-file recordings re-run `shift_tiff_to_uint16`, multi-file groups re-run `preprocess_tiff_group` so the shared global shift constant is recovered. `regenerate_shifted=False` skips that (multi-GB, multi-minute) regeneration and returns a view-only result with empty `shifted_paths`; Tab 1's status probe and the run loader use it, and Tab 1's Run does the regeneration in a child process via `load_existing_offload`.

---

## 5. Advanced settings (Advanced... dialog)

The **Advanced...** button opens a modal `AdvancedDialog` auto-built from `PreprocessTab.PARAM_SPEC` (`tab.py:104`). Edits mutate `self._params` in place; they take effect on the **next** Run (the snapshot in `_start_run` is taken when you click Run, so re-opening Advanced mid-run is ignored — `tab.py:548`). The QC keys forwarded to `make_qc_gif` are derived from `PARAM_SPEC` (`PreprocessTab._qc_keys`), so a knob added there reaches the GIF without a second list to update.

**Scope: these five knobs only touch the `qc.gif`.** None of them affect the shifted TIFF, `mean.npy`, the dF/F baseline, or anything Suite2p / detection consumes downstream. The GIF is a *visual QC artifact* (played back on Tab 2) — tuning these changes only what you see, never the science. So getting them "wrong" costs you nothing but a less-readable preview.

### QC gif

`max_frames` and `downsample_t` set the QC block size (below); the other four are consumed by `make_qc_gif` (`core/preprocessing.py:610`), except that `downsample_t` is actually applied one step earlier — during the shift read loop (`shift_tiff_to_uint16(..., qc_downsample_t=...)`, `core/preprocessing.py:164`), so the heavy stack is never re-read just to sample frames. `make_qc_gif` is then called with `downsample_t=1` on the already-sampled frames (`core/preprocessing.py:758`, `:946`).

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `downsample_t` | `4` | Minimum QC block: each GIF frame is the mean of at least this many consecutive movie frames (`qc_block_size`, applied during the shift pass). Clamped to ≥1. A 2,000-frame movie ÷ 4 = 500 GIF frames. Before 2026-12-08: keep every Nth frame. | Higher = fewer, smoother (more averaged) frames; a brief event is averaged in rather than skipped, so it is dimmed more (a change far smaller than the block can round away). Lower (toward 1) = more frames, closer to the raw movie. |
| `max_frames` | `1000` | Cap on GIF frames: the block grows to `ceil(T / max_frames)` when that is bigger than `downsample_t`. `0` = no cap. 25,000 frames → blocks of 25 → 1,000 GIF frames. Added 2026-12-08. | Keeps long recordings quick to review (about a minute at 1x, ~1 s at 64x in Tab 2, slider shows every GIF frame when they fit its RAM budget). Raise it (or set 0) for finer time resolution in the preview at the cost of a bigger GIF and a slower first load in Tab 2. |
| `max_size_px` | `512` | Long-edge cap. If `max(im.size) > max_size_px`, each frame is bilinear-resized so its longest side equals the cap (`:660`). At/below the cap (512×512 raw) it's a no-op. | Higher = sharper preview, bigger file. Lower = coarser, smaller file — useful if you're scanning many recordings and only need to spot gross motion/drift/focus. Set it ≥ your raw frame size to keep full resolution. |
| `playback_fps` | `15` | Per-frame display duration: `duration_ms = max(1, round(1000 / playback_fps))` written into the GIF header (`:670`). 15 fps ⇒ ~67 ms/frame. Does **not** resample — it only sets playback speed. | Purely cosmetic playback speed. Raise to skim long recordings faster; lower to slow-motion through a region. Note it pairs with the block size: with blocks of 4 the GIF plays 4× wall-clock speed at 15 fps (blocks of 25 ⇒ 25×), since each GIF frame stands for a whole block. |
| `clip_low` | `1.0` | Lower percentile for the display window. `lo = np.percentile(sample, clip_low)` over a strided ≤200-frame subsample (`:641`–`:643`); pixels ≤ `lo` map to black. Keep in `0`–`100` and below `clip_high`. | Raise to crush more dark background to black (higher contrast, but you may clip dim cells); lower (toward 0) to preserve faint signal at the cost of a washed-out, noisy-looking floor. |
| `clip_high` | `99.5` | Upper percentile. `hi = np.percentile(sample, clip_high)`; pixels ≥ `hi` saturate to white (`:644`). Window `[lo, hi]` is rescaled to `[0, 255]` per frame. Keep in `0`–`100` and above `clip_low`. | Lower it (toward, say, 98) to brighten and reveal dim structure when bright outliers are washing out the frame; raise toward 100 to keep bright peaks from saturating. This is the main knob if the GIF looks all-black or all-white. Percentiles are robust to a few hot pixels — that's why they're used instead of min/max. |

> The dialog only type-casts your entries (`gui_common.AdvancedDialog._coerce`) — it does **not** validate ranges or ordering. A percentile outside `0`–`100` makes `np.percentile` raise and the run aborts; `clip_low ≥ clip_high` doesn't crash but yields a degenerate (uniform/garbage) GIF.

---

## 6. Re-implementation checklist

To reproduce Tab 1 from scratch you need:

1. `tifffile` to read multi-page TIFFs page-by-page (`TiffFile.pages`, `TiffWriter`, `bigtiff=True`).
2. `numpy` for the shift arithmetic and mean accumulation.
3. `Pillow` (`PIL.Image`) for GIF encoding.
4. The decision tree: in-RAM shift if the file fits (RAM pre-check), else / on `MemoryError` two-pass streaming.
5. The group invariant: one shared shift constant across all files, computed before any writes begin.
6. The output filename conventions (`shifted_<orig>.tif` or `NNN_shifted_<orig>.tif`) — Suite2p's `natsort` depends on the leading numeric prefix to read multi-file groups in order.


## UI affordances

Tab 1 inherits the global customtkinter dark theme from `pipeline_gui`.

- **Resizable panels (drag grips).** Panel 2 (TIFF files listbox) and Panel 5 (Log) each carry a draggable handle below them. Drag down to extend that panel — the scrollable tab body absorbs the extra height. Panels 1 (Working directory), 3 (Output root), and 4 (Run) stay at natural height.
- **Typed or pasted working dir.** Pressing Enter or leaving the working-directory entry adopts it like Browse (`_use_dir`): fills the TIFF list and the default output root; an unchanged path keeps the current selection. The default output root is `<parent>/data`, except when the TIFFs already sit under a folder named `data`, where it is that folder (no `data/data`).
- **Status and log.** After a run the log reports the frame rate read from the TIFF metadata (`Frame rate: X Hz (<source>); edit it in Tab 3 if wrong`) or warns that none was found. The status reads "Done - N frames." or "Loaded existing outputs." when reloading without a frame count.
- **Scroll on hover.** Spinning the wheel anywhere over the TIFF list scrolls the listbox; elsewhere on the tab it scrolls the tab body when content overflows.
- **No popouts.** TIFF picking is inline in the listbox; the Advanced parameters open in a modal `AdvancedDialog` (resizable; live PARAM_SPEC form).
