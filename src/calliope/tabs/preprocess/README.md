# Tab 1 — Import

**Goal.** Register one recording with CalLIOPE, whatever supported format it is in, without rewriting it. The import:
- checks that the file(s) can be read correctly by Suite2p, on every frame,
- records which original file(s) the recording is read from,
- writes a `mean.npy` time-average and a `qc.gif` animated preview,
- reports the frame rate, pixel size, channels and planes found in the file.

All outputs land under `<data_root>/<recording_name>/`. Detection (Tab 3) then reads the original directly, so **keep the original where it is** until detection has run, or tick *Copy the original first*.

---

## 1. Inputs

| Format | Extensions | Notes |
|---|---|---|
| TIFF | `.tif`, `.tiff` | Plain, ImageJ, ScanImage, OME and BigTIFF, compressed or not. One grey value per pixel. |
| HDF5 | `.h5`, `.hdf5` | One dataset shaped (frames, height, width). If the file has several, name one under Advanced > *HDF5 dataset*. Axis 0 is always read as time; the log warns when the last axis is the longest, which usually means (height, width, time). |
| NWB | `.nwb` | The movie stored inside the file, normally under `acquisition`. Movies kept in a separate linked file are not read. |

- One channel of one plane. If the file says it holds more, the log warns: every image would be treated as the next time point, so split the file first.
- Several files selected together are **one continuous recording**, read in trailing-number order. They must have the same format, frame size and pixel type. Every page of a TIFF must have the same size and pixel type as its first page.
- Values must be whole numbers that fit 16 bits: 0 to 65535 for `uint16`, −32768 to 32767 for everything else. Suite2p would otherwise cut them off or drop the decimals without a message, so the import stops and says so.

### Negative values and dF/F

Nothing is added to the pixel values. Up to 1.0.x, a recording with negative values had an offset added to make its minimum 0. The offset did not change the shape of any trace, but neuropil subtraction removed only part of it, so it could raise the baseline that dF/F divides by. **dF/F of a recording with negative values can therefore differ from 1.0.x, usually larger**; how much depends on the baseline and the denominator floor (step 8 of Tab 3). `uint16`, `int16` and 8-bit recordings without negative values reach Suite2p with the same pixels as before.

What Suite2p stores, by pixel type:

| Pixel type | Stored by Suite2p |
|---|---|
| `uint16` | halved (an odd value loses its last half step). Every trace is halved with its baseline, so dF/F does not change, apart from that rounding. |
| `int16`, 8-bit | unchanged |
| 32-bit integer TIFF | Suite2p would halve it, so the import reads it from a checked 16-bit copy instead (see Step 1): unchanged |
| float, other integers | unchanged, once checked to be whole numbers that fit `int16` |

---

## 2. Pipeline steps

The driver is `import_recording` in `core/preprocessing.py`; one file and several files take the same path. Files are read one frame at a time (HDF5 in blocks of 100), so memory use does not depend on the recording's length.

> **Entry points.** `core/preprocessing.py:run_preprocess(src_tiffs, data_root, params, *, recording_name=None, figures_dir=None, progress_cb=None)` runs the import and copies the QC GIF into `figures_dir` if provided; the headless batch pipeline calls this. The interactive Tab 1 runs `core.preprocessing.import_offload` in a child process (`core.offload.run_offloaded`, so the file I/O can't freeze the GUI). Both write the `_calliope_raw_paths.json` sidecar.

### Run vs Force rerun (Tab 1)

- **Status probe.** Selecting files or typing an identifier checks `<data_root>/<identifier>/`: are `qc.gif` and `mean.npy` there, were they made from the files selected now (same paths, same order, and the same HDF5 dataset: the one set under Advanced, or if that is empty the one a fresh import would pick, looked up once per selected file in a worker thread so the window never waits on a large HDF5 file; `recording_input.same_input`), and can those files still be found (`recording_input.resolve`)? It reads no movie. If so, **Force rerun** is enabled.
- **Run** with such outputs loads them and publishes the result without recomputing. Otherwise it imports the selected files; if the folder holds an import of other files, it asks first.
- **Force rerun** asks for confirmation, then rewrites every output.

### Step 1 — Check, and copy only if needed

Every frame goes through `recording_input.check_frame` (range and whole numbers) and the frames are counted. Tab 3 compares that count with what Suite2p read and stops if they differ.

A copy (`calliope_input_NN_<name>.tif`, one page per frame, same pixel values) is written into the recording folder in two cases:
- **Copy the original first** is on. Use it when the original is on a network or removable drive.
- **The TIFF keeps all its frames behind one page header**, which is how ImageJ saves stacks over 4 GB. Suite2p counts pages and would read only the first frame.
- **The TIFF holds 32-bit integers.** Suite2p halves them; the copy is `int16` (values checked to fit).

A copy replaces only a copy that this folder's earlier import made, recognised by the SHA-256 recorded in the sidecar (`copy_sha`). Any other file with that name stops the import, and every name is checked before anything is written. Copies are written as `.calliope_partial_*` and only take their real name once the whole import has succeeded, so a failed import leaves the earlier one as it was. A copy made because Suite2p cannot read the original as it is (`required_copies`) is never deleted by the archive or batch clean-up, and detection stops, asking for a new import, if it is missing.

The sidecar also records the size, modification time, file identity and creation time of every file the import read (`checked`, `recording_input.stat_of`), so a file swapped in under the same name is noticed even with the same size and time stamp. The originals are stamped before anything is read and compared after the last read, so a file changed during the import stops it. Copies are recorded by name, so the stamps stay valid when the batch mirror moves the folder (it stamps the moved copies again, `recording_input.restamp_copies`). Detection also stops if it would read a file the import never stamped, for example an original once its copy is gone.

**Known limits.**
- A file edited in place that keeps its size and time stamp is not noticed.
- Imports made by earlier development builds, without `checked` or `required_copies` in the sidecar, are not checked. Import them again to get the checks. 1.0.x folders are read as before.
- A re-import replaces the earlier copies one at a time just before writing the new sidecar. If a replacement fails part-way (for example, a copy is open in another program on Windows), the earlier import is lost: import again. Detection still refuses the mixed folder, because the old stamps no longer match.
- On Linux, which has no file creation time, the stamp uses the inode change time instead. That time also changes on chmod, rename or a new hard link, so an untouched file can read as changed there: import the recording again.
- A crash can leave `.calliope_partial_*` files. They are never read as input and are removed by the next import into that folder. If one of them has changed since, detection stops and asks for the recording to be imported again, and Tab 1 does not reuse that import.

### Step 2 — Mean image

Each frame is added to a running `float64` sum, divided by the frame count at the end, and saved as `float32` in `mean.npy`.

---

### Step 3 — QC GIF

`make_qc_gif(movie, gif_path, downsample_t=4, max_size_px=512, playback_fps=15, clip_low=1, clip_high=99.5)`:

1. **Time downsample.** In the pipeline this happens before `make_qc_gif`, while the movie is read, as **block means** (since 2026-12-08): each GIF frame is the mean of `block = max(downsample_t, ceil(T / max_frames))` consecutive movie frames (`qc_block_size`; `max_frames` default 1000, the last block may be short). `make_qc_gif` itself still keeps every `downsample_t`-th frame of whatever it is given, and the pipeline passes `downsample_t=1`.
2. **Intensity rescale.** Clip to `[percentile(1), percentile(99.5)]`, rescale to `[0, 255]`, cast to `uint8`. Robust percentiles, not min/max.
3. **Spatial downscale** (PIL bilinear) until the long edge ≤ `max_size_px`.
4. **GIF write** via `PIL.Image.save(append_images=...)` with `duration=1000/playback_fps` ms per frame, `loop=0`, `optimize=True`.

For several files, one block accumulator runs over the concatenated movie, so blocks continue straight across file boundaries; the block means go into one preallocated stack (no `np.stack` copy) and are encoded with `downsample_t=1`.

**Why block means and a cap (2026-12-08).** Every-Nth sampling can drop a brief artefact (a bubble, a jump) that falls between kept frames; a block mean averages it in instead, dimmed by the block size (a change far smaller than the block can round away). The cap keeps long recordings reviewable: 25,000 movie frames used to give a 6,250-frame, ~1 GB GIF; now 1,000 frames (blocks of 25). 1,000 frames at 512 px is ~250 MiB decoded, which fits Tab 2's scrub-cache budget (256 MiB, or a quarter of free RAM if that is less), so on most machines its slider shows every GIF frame; a bigger `max_frames`, or a machine short of RAM, gets block averages in the cache instead. Memory: the QC stack never has more frames than before (far fewer for long recordings: 3.1 GB → 0.5 GB for 25,000 frames of 512², peak at least 6.4 → 1.1 GB measured; the 6.4 GB run already used the preallocated stack, so the old path peaked higher), at the cost of a few frames of scratch (one `uint32` accumulator plus one temporary frame; per-block sums in the in-RAM path). A short recording below the cap at `downsample_t=1` therefore peaks a few frames higher than before. Batch OOM retries halve `max_frames` per level as well as raising `downsample_t`.

**Old vs new `qc.gif`.** GIFs written before 2026-12-08 hold every `downsample_t`-th frame with no cap (e.g. 6,250 frames for 25,000); newer ones hold block means, at most `max_frames` frames. Frame counts therefore differ between old and new runs of the same recording. Tab 2 plays both; re-run Tab 1 (Force rerun) to regenerate an old one.

---

## 3. Outputs (on disk)

```
<data_root>/<recording_name>/
├── mean.npy                  ← float32, shape (Y, X)
├── qc.gif
├── calliope_input_NN_*.tif   ← only when a copy was needed (Step 1)
└── _calliope_raw_paths.json  ← where the recording is read from
```

The `PreprocessResult` passed to other tabs records `out_dir`, `qc_gif`, `mean_image_path`, `n_frames` (`-1` when loaded from disk), `shape_yx` and `raw_paths` (absolute paths of the originals).

`_calliope_raw_paths.json` holds `raw_paths`, `format` (`tif` or `h5`), `h5_key`, `n_frames` and, if copies were made, `copies`. `recording_input.resolve(folder)` turns it into the files Suite2p reads: the copy if there is one, else the original, else the original's archived copy inside the folder. If none is found, Tab 3 names the missing file. Tab 3's archive step reads the same sidecar (see Tab 3's README, *Post-detection archive*).

**Folders from 1.0.x** hold `shifted_*.tif` files. They still open, and re-running detection reads those same files. If they were archived away, detection reads the original instead, without the old offset (see *Negative values and dF/F*).

---

## 4. Discovery helpers

- `list_recordings(folder, max_depth=0)` — searches the working directory and returns sorted `Path`s of supported files; HDF5 files without a movie are left out. Default `max_depth=0` only scans the top level; the GUI's spinbox goes N levels deep.
- `load_existing_preprocess(out_dir)` — finds `mean.npy` and `qc.gif` on disk and returns a `PreprocessResult` with `n_frames=-1`, or `None`. Used by Tabs 1 and 2 and the run loader. It does not need the original.

---

## 5. Advanced settings (Advanced... dialog)

The **Advanced...** button opens a modal `AdvancedDialog` auto-built from `PreprocessTab.PARAM_SPEC`. Edits mutate `self._params` in place; they take effect on the **next** Run (the snapshot in `_start_run` is taken when you click Run, so re-opening Advanced mid-run is ignored). The QC keys forwarded to `make_qc_gif` are derived from `PARAM_SPEC` (`PreprocessTab._qc_keys`), so a knob added there reaches the GIF without a second list to update.

**Scope: the QC gif knobs only touch the `qc.gif`.** None of them affect `mean.npy`, the dF/F baseline, or anything Suite2p / detection consumes downstream. The GIF is a *visual QC artifact* (played back on Tab 2) — tuning these changes only what you see, never the science. So getting them "wrong" costs you nothing but a less-readable preview.

### Import

| Setting (`key`) | Default | What it does |
|---|---|---|
| `copy_input` | off | Keep a plain copy in the output folder and read that instead of the original (Step 1). |
| `h5_key` | blank | Path of the movie inside an HDF5 / NWB file. Blank finds it when there is only one. |

### QC gif

`max_frames` and `downsample_t` set the QC block size (below); the other four are consumed by `make_qc_gif`. The blocks are averaged while the movie is read, so it is never re-read just to make the GIF, and `make_qc_gif` is then called with `downsample_t=1`.

| Setting (`key`) | Default | What it does | What it means to you |
|---|---|---|---|
| `downsample_t` | `4` | Minimum QC block: each GIF frame is the mean of at least this many consecutive movie frames (`qc_block_size`, applied while the movie is read). Clamped to ≥1. A 2,000-frame movie ÷ 4 = 500 GIF frames. Before 2026-12-08: keep every Nth frame. | Higher = fewer, smoother (more averaged) frames; a brief event is averaged in rather than skipped, so it is dimmed more (a change far smaller than the block can round away). Lower (toward 1) = more frames, closer to the raw movie. |
| `max_frames` | `1000` | Cap on GIF frames: the block grows to `ceil(T / max_frames)` when that is bigger than `downsample_t`. `0` = no cap. 25,000 frames → blocks of 25 → 1,000 GIF frames. Added 2026-12-08. | Keeps long recordings quick to review (about a minute at 1x, ~1 s at 64x in Tab 2, slider shows every GIF frame when they fit its RAM budget). Raise it (or set 0) for finer time resolution in the preview at the cost of a bigger GIF and a slower first load in Tab 2. |
| `max_size_px` | `512` | Long-edge cap. If `max(im.size) > max_size_px`, each frame is bilinear-resized so its longest side equals the cap. At/below the cap (512×512 raw) it's a no-op. | Higher = sharper preview, bigger file. Lower = coarser, smaller file — useful if you're scanning many recordings and only need to spot gross motion/drift/focus. Set it ≥ your raw frame size to keep full resolution. |
| `playback_fps` | `15` | Per-frame display duration: `duration_ms = max(1, round(1000 / playback_fps))` written into the GIF header. 15 fps ⇒ ~67 ms/frame. Does **not** resample — it only sets playback speed. | Purely cosmetic playback speed. Raise to skim long recordings faster; lower to slow-motion through a region. Note it pairs with the block size: with blocks of 4 the GIF plays 4× wall-clock speed at 15 fps (blocks of 25 ⇒ 25×), since each GIF frame stands for a whole block. |
| `clip_low` | `1.0` | Lower percentile for the display window. `lo = np.percentile(sample, clip_low)` over a strided ≤200-frame subsample; pixels ≤ `lo` map to black. Keep in `0`–`100` and below `clip_high`. | Raise to crush more dark background to black (higher contrast, but you may clip dim cells); lower (toward 0) to preserve faint signal at the cost of a washed-out, noisy-looking floor. |
| `clip_high` | `99.5` | Upper percentile. `hi = np.percentile(sample, clip_high)`; pixels ≥ `hi` saturate to white. Window `[lo, hi]` is rescaled to `[0, 255]` per frame. Keep in `0`–`100` and above `clip_low`. | Lower it (toward, say, 98) to brighten and reveal dim structure when bright outliers are washing out the frame; raise toward 100 to keep bright peaks from saturating. This is the main knob if the GIF looks all-black or all-white. Percentiles are robust to a few hot pixels — that's why they're used instead of min/max. |

> The dialog only type-casts your entries (`gui_common.AdvancedDialog._coerce`) — it does **not** validate ranges or ordering. A percentile outside `0`–`100` makes `np.percentile` raise and the run aborts; `clip_low ≥ clip_high` doesn't crash but yields a degenerate (uniform/garbage) GIF.

---

## 6. Re-implementation checklist

To reproduce Tab 1 from scratch you need:

1. `tifffile` to read TIFFs page by page, `h5py` for HDF5 and NWB.
2. `numpy` for the range check, the mean and the QC blocks.
3. `Pillow` (`PIL.Image`) for GIF encoding.
4. The rule that Suite2p must read every frame: one page per frame in TIFFs, else a copy.
5. The file list, in order, handed to Suite2p as `file_list` (it keeps that order).


## UI affordances

Tab 1 inherits the global customtkinter dark theme from `pipeline_gui`.

- **Resizable panels (drag grips).** Panel 2 (Recording files listbox) and Panel 5 (Log) each carry a draggable handle below them. Drag down to extend that panel — the scrollable tab body absorbs the extra height. Panels 1 (Working directory), 3 (Output root), and 4 (Run) stay at natural height.
- **Typed or pasted working dir.** Pressing Enter or leaving the working-directory entry adopts it like Browse (`_use_dir`): fills the file list and the default output root; an unchanged path keeps the current selection. The default output root is `<parent>/data`, except when the files already sit under a folder named `data`, where it is that folder (no `data/data`).
- **Status and log.** After a run the log reports the frame rate read from the file (`Frame rate: X Hz (<source>); edit it in Tab 3 if wrong`) or warns that none was found, then the pixel size, and warns about non-square pixels and extra channels or planes. A ScanImage pixel size is only suggested, never filled in, because it depends on an objective setting that is often wrong. The status reads "Done - N frames." or "Loaded existing outputs." when reloading without a frame count.
- **Scroll on hover.** Spinning the wheel anywhere over the file list scrolls the listbox; elsewhere on the tab it scrolls the tab body when content overflows.
- **No popouts.** File picking is inline in the listbox; the Advanced parameters open in a modal `AdvancedDialog` (resizable; live PARAM_SPEC form).
