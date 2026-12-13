# Tab 2 — QC Preview

**Goal.** Display the QC GIF and mean image produced by Tab 1 so the user can decide visually whether to proceed.

This is the smallest tab: no new computation, just two paired views and a frame-streaming playback loop.

---

## 1. Inputs

A `PreprocessResult` published by Tab 1 (or loaded from a folder). Specifically:
- `result.qc_gif` — path to `qc.gif`
- `result.mean_image_path` — path to `mean.npy`

A "Reload from folder…" button calls `load_existing_preprocess(path)` and re-publishes the result, letting you point Tab 2 at a previously processed recording without re-running Tab 1.

If the folder has been through Tab 3's post-detection archive — shifted TIFF gone, compressed raw at top level — the reload transparently regenerates the shifted from the raw before returning (driven by the `_calliope_raw_paths.json` sidecar). Expect a brief stall (~1 min for a 9 GB recording) while the reshift runs.

History: the right-hand panel used to overlay LoG soma-candidate circles on the mean image, fed by a `detect_blobs_on_mean` pass that wrote `blobs.npy`. The overlay was a holdover from before Tab 3's Sparsery + Cellpose detection came online; nothing downstream ever consumed `blobs.npy`. Removed 2026-05-12.

---

## 2. Pipeline steps

### Step 1 — GIF playback (one frame at a time)

The movie is **streamed** straight from an open `PIL.Image` handle: only a single decoded frame is ever held in memory, so playback costs the same whether the clip is 5 seconds or 5 minutes. Playback needs no multi-megabyte frame buffer to build, free, or rebuild (the scrub cache in Step 1b is separate, and capped) — the decision that made the old buffered design's "Animate" toggle silently fail (see History below).

`_load_gif(gif_path)`:

1. `_stop_playback()` (cancel any pending tick) and `_close_gif()` (release the previous handle).
2. If the path is missing, set status `"GIF missing."` and stop.
3. `self._gif_im = PIL.Image.open(gif_path)`, then `_show_frame(0)` to paint the first frame immediately (so something is visible even while paused).
4. Start the background fast-review pass (`_start_cache_build`, Step 1b).
5. If **Play** is on, `_start_playback()`; otherwise show `"Paused - frame 1/…"`.

`_show_frame(index)` seeks the open handle to `index`, builds one `ImageTk.PhotoImage`, and assigns it to the label (and to `self.gif_label.image`, required so Python doesn't garbage-collect the live image). Seeks only ever advance by **one** or wrap to **0**, which keeps Pillow's palette/disposal compositing correct. The total frame count (`self._gif_n_frames`) is learned lazily the first time playback runs off the end (`EOFError`) — no eager full-clip scan, so a long GIF never blocks the UI.

`_advance_gif()` advances `speed` frames (wrapping at the end) and re-arms via `self.after(FRAME_MS=66, ...)` (≈15 ticks/s). At 1x that is every frame at ≈15 fps, as before.

### Step 1b — Fast review: speed, scrubbing, preview cache (2026-12-08)

A long QC GIF is slow to review: a typical long one has 6,250 frames (1.09 GB), which takes **6.9 min** to watch at 15 fps, and a GIF can only be decoded front to back (a seek to the last frame takes ~19 s), so a slider cannot drive the open handle.

- **Preview cache.** On load a daemon thread makes one sequential pass with its own handle (`logic.build_preview_cache`) and keeps the frames as uint8 arrays under a cap of 256 MB (or a quarter of available RAM, if less). If every frame fits, every frame is kept; otherwise each kept frame is the **mean of a block of `stride` frames**, with the stride doubling (neighbour pairs merged in place) whenever the cap would be exceeded. Averaging rather than skipping means a one-frame artefact (a bubble, a jump) is averaged in and dimmed rather than skipped (a change far smaller than the block can round away). Each frame counts by its display time (the GIF's own centiseconds). The thread never touches Tk: it fills a dict that `_poll_cache` reads every 250 ms. While it runs the status line shows `preparing scrubber (N frames read)`.
- **Timing.** When Pillow writes a GIF it merges identical consecutive frames into one frame with the summed duration. The viewer therefore counts display ticks, not GIF frames: a frame lasting k times the shortest one is held for k ticks, and the slider, the frame counter and the speeds all count ticks. The tick count is approximate: GIF stores durations in hundredths of a second (67 ms is written as 60 ms, ten merged frames as 670 ms), and until the cache pass has seen every duration the shortest seen so far is one tick, so a merged run can be off by about one tick. Running off the end wraps only if the file ends with the GIF end marker (and, once the cache has counted them, holds that many frames); a truncated GIF stops with `GIF is truncated: ...`.
- **Speed** (`1x`–`64x`, a segmented button): ticks advanced per tick of the clock. 1x, and any speed below the stride, streams every real frame from the open handle; faster speeds play from the cache. Before the cache is ready, speed is frame skipping on the handle, capped at 8x (each skipped frame still has to be decoded).
- **Frame slider**: enabled once the cache is ready; dragging paints the cached frame instantly. After a scrub, full-frame playback (speed below the stride) needs the handle at the scrubbed frame, so `_reposition_stream` walks a fresh handle there in a thread while the scrubbed frame stays on screen (`seeking for full-frame playback…`). If the file can't be reopened, playback carries on from the cache (`file unavailable, showing N-frame averages`) and the next Play or tab show tries the file again; a frame that fails to decode there is an error.
- The status line always says what is shown: `frame i/N - 32x - showing 8-frame averages (speeds below 8x show full frames)`. One method, `_render_status`, writes it. An error (a frame that fails to decode, a truncated or missing file) stops playback, sets the button to Play and stays on the status line until the next recording is loaded (a later error does not replace it); a failed scrubber pass is shown as `scrubber unavailable: ...` after the frame text. A fast speed advances that many GIF frames per tick, so 64x shows every 64th frame: use the slider, or a slower speed, to look at a stretch frame by frame.
- A new recording frees the previous cache. The pass runs only while the tab is shown (a batch run never starts one). Hiding the tab cancels an unfinished pass (so the file lock is still dropped) and it restarts on show, and opening another run stops it too; a finished cache needs no file and is kept.

Measured on that 6,250-frame GIF (one desktop PC): cache pass ~37 s (stride 8, 782 cached frames, 196 MB); a slider jump ≈12–14 ms; whole recording at 64x in **9.5 s** (was 6.9 min). Existing `qc.gif` files work as they are.

**Lean GIFs (2026-12-08).** Tab 1 now writes each GIF frame as the mean of a block of movie frames, at most 1,000 frames per GIF by default (`max_frames`; 0 = no cap) (see the Tab 1 README, Step 3). Re-generated from the same 25,000-frame recording: 1,000 frames, 333 MB; the cache pass takes **~5 s** at stride 1, so the slider reaches every GIF frame and no speed shows averages, and 64x plays the whole recording in ~1 s (1x: 66 s). Older GIFs (every 4th frame, uncapped) still play as above.

### Step 2 — Playback scheduling + visibility hooks

All scheduling flows through two guarded helpers so two clocks can never run at once (the old double-scheduling race):

- **`_start_playback()`** — idempotent: cancels any pending tick before arming a new one.
- **`_stop_playback()`** — cancels the pending tick; safe to call repeatedly.

The levers:

- **Play/Pause button** (`_on_play_button` → `_on_animate_toggle`): Pause → `_stop_playback()`, the current frame stays on screen; Play → resume from the open handle or the cache (or reopen from `self._gif_path` if both were released). It is **never a silent no-op** — with nothing loaded it shows `"Can't play - no QC movie loaded…"`.
- **`on_tab_hidden()`**: `_stop_playback()` + `_close_gif()` (drops the OS file lock), cancels a reposition and an unfinished cache pass. The last frame stays visible.
- **`on_tab_shown()`**: if playing, resume from the cache or reopen from `self._gif_path`; if paused, leave the still in place (a cancelled cache pass restarts either way).

History: the original design eagerly decoded **every** frame into a `list[ImageTk.PhotoImage]` and the OFF toggle sliced that list to one frame + `gc.collect()`. Re-checking Animate then had to re-read the file from disk — which silently did nothing if the file had moved/been deleted or no recording was loaded, and froze the UI while re-decoding a long clip (and `ImageTk.PhotoImage` must be built on the Tk main thread, so off-thread decoding can't fix that). Replaced with frame-at-a-time streaming 2026-05-28; regression tests live in `tests/test_qc_gif_playback.py`.

### Step 3 — Mean image

`_draw_mean_image(result)`:

1. Load `mean = np.load(result.mean_image_path)`.
2. Display: `ax.imshow(mean, cmap='gray', vmax=quantile(mean, 0.995))`. The `vmax` percentile clamp prevents a few hot pixels from dominating the colour scale.

Title: `"Mean image"`.

---

## 3. Outputs

None — Tab 2 is read-only.

---

## 4. UI layout

Two side-by-side panels inside a `CTkFrame` content host (dark theme via customtkinter):
- **Left**: a Play/Pause button and a speed selector (1x–64x), a `ttk.Label` whose `image` attribute is the current frame, a frame slider, plus a status string (`"Playing - frame N/M - 4x"`, `"Paused - frame N/M …"`, or a clear error such as `"Can't play - no QC movie loaded…"`). The label stays `ttk.Label` because it hosts a Pillow `ImageTk.PhotoImage`, which `CTkLabel` cannot wrap.
- **Right**: a `matplotlib.Figure` with the mean image, wrapped in a `FigureCanvasTkAgg` and the standard `attach_fig_toolbar` (pan/zoom + Save Figure). Matplotlib figures keep their white facecolor — "dark frame, light plots" — while the toolbar itself is dark-skinned by `restyle_matplotlib_toolbar`.

The header shows `"Recording: <name>   (<Y> x <X>)"` once a result is available, and a **Reload from folder...** `CTkButton` opens a directory picker so the user can re-load an already-preprocessed recording from disk.

History: the tab was migrated to customtkinter dark mode in May 2026 along with the rest of the GUI; previously this section described a plain `ttk.Frame` + system-theme look.

---

## Advanced settings

**This tab has none.** Tab 2 is a read-only QC *viewer* — it renders artefacts Tab 1 already wrote (`qc.gif`, `mean.npy`) and publishes nothing downstream (see [§3 Outputs](#3-outputs)). There is no `PARAM_SPEC`, no "Advanced..." dialog, and no inline numeric control that changes a result. The only two widgets are presentation-only:

| Control | Default | What it does | What it means to you |
| --- | --- | --- | --- |
| **Play/Pause** button (`_gif_animate_var`) | playing | Toggles a `tk.BooleanVar` play/pause switch. Play calls `_start_playback()`, which arms the `self.after(self.FRAME_MS, ...)` frame clock (`FRAME_MS = 66`, ≈15 ticks/s); Pause calls `_stop_playback()` and freezes the current frame. It only starts/stops the Tk timer — it never alters any pixel. | Pause to inspect a single frame (motion artefact, a bright transient). No effect on any output. Resuming reopens the handle lazily if it was released on tab-hide. |
| **Speed** (`_speed`) | `1x` | GIF frames advanced per tick: 1x, 2x, 4x, 8x, 16x, 32x, 64x. 1x, and any speed below the cache stride, streams every real frame from the file; faster speeds play from the preview cache (block means when the stride is above 1, as the status line says). Before the cache is ready, at most 8x. | 64x shows a whole recording in about 10 s; drop to 1x to look at a stretch frame by frame. |
| **Frame slider** (`_on_scrub`) | disabled until the cache is ready | Jumps to any frame instantly from the preview cache. Playback continues from the new position; at slow speeds a background thread first re-seeks the file (`seeking for full-frame playback…`). | Scrub straight to a suspicious stretch (a bubble, a jump, a slow drift) instead of waiting for playback to reach it. |
| **Reload from folder...** button (`_reload_from_folder`) | — | Opens a directory picker, probes the folder with `load_existing_preprocess(path, regenerate_shifted=False)`, and re-publishes the returned `PreprocessResult` on `AppState`. Takes no parameter. | Use it to view an already-processed recording without re-running Tab 1. If the folder was archived by Tab 3 (shifted TIFF removed) and its raw is still available, the shifted movie is regenerated in a child process (`load_existing_offload`, ~1 min for a 9 GB recording) while the header shows progress; the GUI stays responsive and the result is published when it finishes. With no raw to regenerate from, the view-only result is published at once. |

**Two hardcoded display constants, not user-tunable.** The mean-image contrast window is `DISPLAY_CLIP_LOW_PCT = 1.0` / `DISPLAY_CLIP_HIGH_PCT = 99.5` (`core/utils.py`, applied in `_draw_mean_image` as `np.percentile(mean, [1, 99.5])` → `vmin` / `vmax`). This clips the grayscale so a few hot or dead pixels can't wash out the mean image. They are shared module constants — the same ones used by `core/detection_run.py` and `core/event_detection_run.py` for their figures and by Tab 3's panels (`_redraw_with_bg`) and curation popout — and are *not* surfaced as a setting on any tab. Changing them requires a code change in `core/utils.py`. If you need a different contrast for inspection, use the matplotlib toolbar (pan/zoom) on the right panel instead.

**Where the real knobs live.** Everything that actually shapes the artefacts you are eyeballing here is set upstream in **Tab 1 (Preprocess)** — registration, the QC-GIF frame sampling, and the mean-image computation. If the movie looks wrong or the mean is off, change parameters there and re-run, then re-view here.

---

## 5. Re-implementation checklist

1. A loop that streams a multi-frame GIF one frame at a time from an open `PIL.Image` handle (seek → one `PhotoImage` → `Tk.after`), holding only the current frame in memory.
2. A `BooleanVar`-driven play/pause that stops the clock (and a tab-hide hook that also closes the file handle) — never a silent no-op when resuming.
3. `matplotlib` + `FigureCanvasTkAgg` to draw the mean image.
4. The percentile-based `vmax` (default `0.995`) for the mean image display so that the few hottest pixels don't wash out the rest.
5. Reload-from-folder support via `load_existing_preprocess` (re-publishes the same `PreprocessResult` shape).

That's it. The biological work is all in Tab 1; Tab 2 is the eyeball.
