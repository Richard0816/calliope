"""calliope.tabs.qc.tab - Tab 2: QC preview.

What the user sees
------------------
Two side-by-side panels: an animated GIF of the shifted movie on the
left, and the per-pixel mean image on the right. Under the movie: a
Play/Pause button, a speed selector (1x-64x) and a frame slider for
scrubbing; a "Reload from folder..." button re-loads an
already-preprocessed recording from disk.

How this tab is driven
----------------------
Tab 1 publishes a ``PreprocessResult`` on the shared
``AppState`` whenever it finishes a preprocess run. Tab 2 subscribes
to that channel in ``__init__`` -- ``state.subscribe(self._on_result)``
registers ``_on_result`` as a callback that runs on the Tk main thread
(Tab 1's worker hands the result back through a queue drained by an
``after`` poll). ``_on_result`` opens the GIF and displays the mean
image.

Playback model
--------------
The movie is *streamed* one frame at a time straight from an open
``PIL.Image`` handle: each tick seeks to the next frame and builds a
single ``ImageTk.PhotoImage`` for it. Only one frame is ever in memory,
so playback costs the same whether the clip is 5 seconds or 5 minutes --
there is no multi-megabyte frame buffer to build, free, or rebuild.

That single decision removes a whole class of bugs the old buffered
design suffered from: pausing only stops the clock (it never frees a
buffer), resuming never re-reads the file, and there is no bulk decode
to freeze the UI. The ``on_tab_hidden`` hook closes the file handle to
drop the OS file lock; ``on_tab_shown`` reopens it lazily.

Fast review (speed + scrubbing)
-------------------------------
A long QC GIF (thousands of frames, ~1 GB) takes minutes to watch at
15 fps, and a GIF can only be decoded front to back, so a slider cannot
seek the open handle. On load a daemon thread therefore makes ONE
sequential pass with its own handle (``logic.build_preview_cache``) and
keeps the frames in RAM under a cap (256 MB or a quarter of free RAM):
every frame if it fits, else the mean of each block of ``stride`` frames
(averaged, not skipped, so a brief bubble is dimmed rather than lost).
Once that cache is ready the slider is enabled and any speed at or above
the stride plays from it. Slower speeds keep streaming every real frame
from the handle; after a scrub, a second thread walks a fresh handle to
the scrubbed frame first. Neither thread touches Tk: they fill a dict
that the Tk thread polls. An unfinished pass is cancelled on tab-hide
(so the file lock is still dropped); a finished cache needs no file.

Timing: Pillow merges identical consecutive GIF frames into one frame
with the summed duration, so the viewer counts display *ticks*, not GIF
frames: a frame lasting k times the shortest one is held for k ticks,
and the slider, frame counter and speeds are all in ticks. Running off
the end only wraps if the file really holds that many frames (and ends
with its end marker); a truncated GIF stops playback with an error.

Class layout
------------
``QcTab(ctk.CTkFrame)``
    The whole tab. Lifecycle:
        __init__               build widgets, subscribe to AppState.
        _on_result             callback: open the GIF + draw the mean.
        _load_gif              open the handle and arm/start playback.
        _advance_gif           one frame tick; re-arms via ``self.after``.
        _start_playback /      guarded scheduling -- only ever one clock.
        _stop_playback
        _on_animate_toggle     play/pause checkbox handler.
        _reload_from_folder    "Reload..." button handler.
        on_tab_hidden /        stop the clock + release / reopen the
        on_tab_shown           file handle as the user navigates tabs.
        _start_cache_build /   fast-review cache: background pass + poll.
        _poll_cache
        _on_speed / _on_scrub  speed selector and frame slider.
        _reposition_stream     background re-seek for full-frame playback
                               after a scrub.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import customtkinter as ctk

import matplotlib
# Tell matplotlib to use the Tk-Agg backend BEFORE pyplot is
# imported; needed so the figure canvas integrates cleanly into Tk.
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
# ``ImageTk.PhotoImage`` is Pillow's bridge into a Tk-displayable
# image. Each animation frame becomes one PhotoImage.
from PIL import Image, ImageTk, UnidentifiedImageError

from . import logic as preprocessing
from .logic import PreprocessResult

from ...gui_common import AppState, attach_fig_toolbar, drain_queue


class QcTab(ctk.CTkFrame):
    """QC preview: GIF playback on the left, mean image on the right."""

    # Inter-frame delay in milliseconds. 66 ms ≈ 15 fps.
    FRAME_MS = 66
    # Speeds offered: GIF frames advanced per tick.
    SPEEDS = (1, 2, 4, 8, 16, 32, 64)
    # Before the cache is ready, speed = frame skipping on the open handle,
    # and every skipped frame must still be decoded (~3 ms each): cap it.
    STREAM_MAX_SPEED = 8
    CACHE_POLL_MS = 250

    # Fast-review state. Class-level defaults so a partly built tab (the
    # playback tests build one with __new__) still has every attribute.
    _speed = 1
    _cache = None             # (frames, stride, n_frames) once built
    _cache_box = None         # dict the builder thread fills
    _cache_stop = None        # threading.Event that cancels the build
    _cache_thread = None
    _cache_poll_job = None
    _seek_box = None          # dict the reposition thread fills
    _stream_failed = False    # a re-seek failed: play cached frames only
    _showing_cache = False    # last painted frame came from the cache
    _play_btn = None
    _slider = None
    _visible = False          # between on_tab_shown and on_tab_hidden
    # Ticks: ``_gif_index`` is the display tick on screen. The open handle
    # is on GIF frame ``_gif_frame``, ``_gif_sub`` ticks into its
    # ``_gif_units`` ticks; ``_stream_at`` is the tick the handle shows.
    _gif_frame = 0
    _gif_sub = 0
    _gif_units = 1
    _gif_unit_ms = None       # shortest frame duration seen = one tick
    _gif_n_gif = None         # GIF frame count, once checked
    _stream_at = 0
    # Status line: ``_render_status`` is its only writer. An error (set via
    # ``_fail``) is sticky until the next ``_load_gif`` and stops playback.
    _error = None             # str while the viewer is in an error state
    _cache_error = None       # why the scrubber could not be built

    def __init__(self, master, state: AppState) -> None:
        super().__init__(master, fg_color="transparent")
        self.state = state
        # The movie is streamed straight from this open Pillow handle:
        # we hold exactly one decoded frame on screen at a time and seek
        # to the next one on each tick. Keeping memory flat at ~one frame
        # means pausing never has to free a buffer and resuming never has
        # to re-read the file. ``None`` when no GIF is open.
        self._gif_im: Optional[Image.Image] = None
        # The PhotoImage currently shown. Held as an attribute so Tk does
        # not garbage-collect the image out from under the label.
        self._gif_photo: Optional[ImageTk.PhotoImage] = None
        # Index of the frame currently on screen.
        self._gif_index = 0
        # Total frame count, learned lazily the first time playback wraps
        # past the end (0 = not known yet).
        self._gif_n_frames = 0
        # Handle returned by ``self.after(...)`` for the next frame tick.
        # Held so we can cancel a pending tick when the user pauses, hides
        # the tab, or loads a different recording. All scheduling goes
        # through _start_playback / _stop_playback so two clocks can never
        # run at once.
        self._gif_job: Optional[str] = None
        # Remember the GIF source so we can reopen it after the handle is
        # released on tab-hide, or after the user re-checks Animate.
        self._gif_path: Optional[Path] = None
        # User-driven play/pause switch. Default ON (playing).
        self._gif_animate_var = tk.BooleanVar(value=True)

        # "Reload from folder..." regenerates an archived recording's
        # shifted TIFF in a child process: re-shifting the raw can take a
        # minute and must not freeze the Tk thread.
        self._reload_job = None
        self._reload_q: "queue.Queue" = queue.Queue()

        # Build the widgets...
        self._build_ui()
        drain_queue(self, self._reload_q,
                    {"log": self._on_reload_log,
                     "done": self._on_reload_done,
                     "error": self._on_reload_error},
                    poll_ms=150)
        # ...and subscribe to the preprocess result channel. The
        # callback will fire when Tab 1 publishes its result, even
        # if that happens long before the user clicks over to this
        # tab.
        state.subscribe(self._on_result)

    # -- UI -----------------------------------------------------------------

    def _build_ui(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=10, pady=(10, 6))
        self.header_var = tk.StringVar(
            value="No preprocessing result yet. Run it in the first tab.")
        ctk.CTkLabel(header, textvariable=self.header_var,
                     font=ctk.CTkFont(size=12, slant="italic")).pack(side="left")
        ctk.CTkButton(header, text="Reload from folder...",
                      command=self._reload_from_folder).pack(side="right")

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        body.columnconfigure(0, weight=1, uniform="cols")
        body.columnconfigure(1, weight=1, uniform="cols")
        body.rowconfigure(0, weight=1)

        gif_frame = ctk.CTkFrame(body)
        gif_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ctk.CTkLabel(gif_frame, text="QC movie (GIF)",
                     font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=8, pady=(6, 0))
        # Play/pause row. Playback streams one frame at a time from an
        # open handle, so unchecking only stops the clock (the current
        # frame stays on screen) and rechecking resumes instantly --
        # neither touches the disk.
        toggle_row = ctk.CTkFrame(gif_frame, fg_color="transparent")
        toggle_row.pack(anchor="w", padx=6, pady=(4, 4))
        self._play_btn = ctk.CTkButton(toggle_row, text="Pause", width=70,
                                       command=self._on_play_button)
        self._play_btn.pack(side="left")
        self._sync_play_button()        # "Play" until something is loaded
        ctk.CTkLabel(toggle_row, text="Speed").pack(side="left", padx=(12, 4))
        speed = ctk.CTkSegmentedButton(
            toggle_row, values=[f"{v}x" for v in self.SPEEDS],
            command=self._on_speed)
        speed.set(f"{self._speed}x")
        speed.pack(side="left")
        # gif_label holds a Pillow ImageTk.PhotoImage -- keep ttk.Label.
        # CTkLabel only accepts CTkImage which can't wrap a Tk PhotoImage.
        self.gif_label = ttk.Label(gif_frame, anchor="center")
        self.gif_label.pack(fill="both", expand=True, padx=6)
        # Frame slider: enabled once the background cache pass finishes.
        self._slider = ctk.CTkSlider(gif_frame, from_=0, to=1,
                                     command=self._on_scrub, state="disabled")
        self._slider.set(0)
        self._slider.pack(fill="x", padx=6, pady=(4, 0))
        self.gif_status = tk.StringVar(value="")
        ctk.CTkLabel(gif_frame, textvariable=self.gif_status).pack(
            anchor="w", padx=6, pady=(4, 6))

        mean_frame = ctk.CTkFrame(body)
        mean_frame.grid(row=0, column=1, sticky="nsew")
        ctk.CTkLabel(mean_frame, text="Mean image",
                     font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=8, pady=(6, 0))

        self.fig = plt.Figure(figsize=(5, 5), tight_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_axis_off()
        self.ax.text(0.5, 0.5, "No data", ha="center", va="center",
                     transform=self.ax.transAxes)
        self.canvas = FigureCanvasTkAgg(self.fig, master=mean_frame)
        attach_fig_toolbar(self.canvas, mean_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True,
                                         padx=6, pady=(4, 6))

    # -- Reload helper ------------------------------------------------------

    def _reload_from_folder(self) -> None:
        path = filedialog.askdirectory(
            title="Select an already-preprocessed recording folder")
        if not path:
            return
        if self._reload_job is not None and self._reload_job.running():
            messagebox.showinfo("Busy", "Still reloading the previous "
                                "folder; wait for it to finish.")
            return
        # Cheap probe first: never regenerates on the Tk thread.
        result = preprocessing.load_existing_preprocess(
            path, regenerate_shifted=False)
        if result is None:
            messagebox.showwarning(
                "No outputs",
                f"Folder {path} doesn't contain the expected "
                "shifted tiff / qc.gif / mean.npy.")
            return
        if result.shifted_paths or not result.raw_paths:
            # Shifted TIFF present, or nothing to regenerate it from
            # (view-only result): publish straight away.
            self.state.set_result(result)
            return
        # Archived run: regenerate the shifted movie in a child process
        # so Tab 3 can re-detect from it, as before.
        from ...core import preprocessing as _core_pre
        from ...core.offload import run_offloaded
        self.header_var.set(f"Reloading {Path(path).name} "
                            "(regenerating the shifted movie)...")
        self._reload_job = run_offloaded(
            self, self._reload_q, _core_pre.load_existing_offload,
            args=(str(path),), progress_kind="log")

    def _on_reload_log(self, msg) -> None:
        self.header_var.set(str(msg))

    def _on_reload_done(self, result) -> None:
        self.state.set_result(result)

    def _on_reload_error(self, msg) -> None:
        self.header_var.set("Reload failed.")
        messagebox.showwarning("Reload failed", str(msg))

    # -- AppState listener --------------------------------------------------

    def _on_result(self, result: PreprocessResult) -> None:
        self.header_var.set(
            f"Recording: {result.out_dir.name}   "
            f"({result.shape_yx[0]} x {result.shape_yx[1]})")
        self._load_gif(result.qc_gif)
        self._draw_mean_image(result)

    # -- GIF playback -------------------------------------------------------

    def _load_gif(self, gif_path: Path) -> None:
        """Open ``gif_path`` and show its first frame, then start playback
        if Animate is on. Streams frames from the open handle -- nothing
        is bulk-decoded, so this returns immediately even for a long clip.
        """
        self._stop_playback()
        self._close_gif()
        self._cancel_seek()
        self._cancel_cache_build()
        self._cache = None              # free the previous recording's frames
        if self._slider is not None:
            self._slider.configure(state="disabled")
            self._slider.set(0)
        self._gif_index = 0
        self._gif_n_frames = 0
        self._gif_frame = self._gif_sub = self._stream_at = 0
        self._gif_units = 1
        self._gif_unit_ms = self._gif_n_gif = None
        self._gif_path = gif_path
        self._stream_failed = False
        self._error = self._cache_error = None   # a new load clears errors
        self._sync_play_button()

        if not gif_path.exists():
            self._fail("GIF missing.")
            return

        try:
            self._gif_im = Image.open(str(gif_path))
        except Exception as e:
            self._gif_im = None
            self._fail(f"GIF load error: {e}")
            return

        # Paint frame 0 up front so something is visible even while paused.
        if not self._show_frame(0):
            self._close_gif()           # _show_frame has reported why
            return

        # Only while the tab is on screen: a batch run never shows Tab 2,
        # and a hidden tab's pass would compete with the next stage.
        # on_tab_shown starts it otherwise.
        if self._visible:
            self._start_cache_build(gif_path)
        if self._gif_animate_var.get():
            self._start_playback()
        else:
            self._render_status()

    def _close_gif(self) -> None:
        """Release the open Pillow handle so the OS file lock is dropped.
        The last painted frame stays on screen via ``self._gif_photo``."""
        if self._gif_im is not None:
            try:
                self._gif_im.close()
            except Exception:
                pass
            self._gif_im = None

    def _show_frame(self, index: int, paint: bool = True) -> bool:
        """Seek the open handle to GIF frame ``index`` and paint it.

        Seeks only ever advance by one or wrap to 0, so Pillow composites
        palette/disposal frames correctly. Running off the end wraps to 0
        once ``_check_end`` has confirmed it is the real end. Returns
        ``False`` if the frame can't be read, after reporting why through
        ``_fail``. Sets ``_gif_frame`` and the ticks it lasts.
        """
        if self._gif_im is None:
            self._fail("GIF is not open.")
            return False
        try:
            self._gif_im.seek(index)
        except EOFError:
            if index == 0:
                self._fail("GIF has no frames.")
                return False
            if not self._check_end(index):
                return False
            index = 0
            try:
                self._gif_im.seek(0)
            except (EOFError, OSError) as e:
                self._fail(f"GIF decode error: {e}")
                return False
        except Exception as e:  # noqa: BLE001 - reported in the status line
            self._fail(f"GIF decode error: {e}")
            return False
        self._gif_frame, self._gif_sub = index, 0
        self._gif_units = self._units(index)
        return self._paint_handle() if paint else True

    def _paint_handle(self) -> bool:
        """Paint the open handle's current frame."""
        self._showing_cache = False
        try:
            frame = self._gif_im.copy()   # decodes; a truncated GIF fails here
        except Exception as e:  # noqa: BLE001 - reported in the status line
            self._fail(f"GIF decode error: {e}")
            return False
        return self._paint(frame)

    def _units(self, g: int) -> int:
        """Ticks GIF frame ``g`` lasts: the cache knows every duration; before
        it is ready, use the shortest duration seen so far as one tick."""
        c = self._cache
        if c is not None and g + 1 < len(c[3]):
            return int(c[3][g + 1] - c[3][g])
        d = self._gif_im.info.get("duration") or 0
        if d <= 0:
            return 1
        if self._gif_unit_ms is None or d < self._gif_unit_ms:
            self._gif_unit_ms = d
        return max(1, round(d / self._gif_unit_ms))

    def _check_end(self, index: int) -> bool:
        """Seeking GIF frame ``index`` hit EOF: the real end only if the file
        ends with its end marker and (once the cache has counted them) holds
        exactly ``index`` frames; a truncated file goes to ``_fail``. Reads
        one byte, so it never stalls the Tk thread."""
        if self._gif_n_gif is None:
            try:
                preprocessing.check_gif_end(self._gif_path)
            except preprocessing.GifTruncatedError as e:
                self._fail(f"GIF is truncated: {e}")
                return False
            except Exception as e:  # noqa: BLE001 - reported in the status line
                self._fail(f"GIF unreadable: {e}")
                return False
            self._gif_n_gif = index
        if self._gif_n_gif != index:
            self._fail(f"GIF is truncated: frame {index + 1} of "
                       f"{self._gif_n_gif} could not be read")
            return False
        return True

    def _step(self, paint: bool) -> bool:
        """Advance the open handle one tick: hold a merged frame for its
        ticks, else seek the next GIF frame (wrapping at the real end)."""
        if self._gif_sub + 1 < self._gif_units:
            self._gif_sub += 1
            self._gif_index += 1
        else:
            last = self._gif_index
            if not self._show_frame(self._gif_frame + 1, paint=False):
                return False
            if self._gif_frame == 0:            # wrapped: now we know the length
                self._gif_n_frames = last + 1
                self._gif_index = 0
            else:
                self._gif_index = last + 1
        self._stream_at = self._gif_index
        return self._paint_handle() if paint else True

    def _paint(self, frame: Image.Image) -> bool:
        """Put one PIL frame on the label."""
        try:
            photo = ImageTk.PhotoImage(frame)
        except Exception as e:  # noqa: BLE001 - reported in the status line
            self._fail(f"GIF render error: {e}")
            return False
        self._gif_photo = photo
        self.gif_label.configure(image=photo)
        # The .image assignment is required so Python doesn't garbage-
        # collect the PhotoImage while it's still on screen.
        self.gif_label.image = photo
        return True

    def _advance_gif(self) -> None:
        # One playback tick: advance ``self._speed`` frames, re-arm the clock.
        c = self._cache
        note = ""
        if c is not None and self._speed >= max(2, c[1]):
            # Fast: play from the cache (each cached frame = ``stride`` frames).
            # 1x always streams real frames from the file.
            self._gif_index = (self._gif_index + self._speed) % c[2]
            self._paint_cached()
        elif self._gif_im is not None and self._stream_at == self._gif_index:
            # Stream real frames from the open handle; skipped ticks are
            # decoded but not painted.
            step = self._speed if c is not None else min(self._speed, self.STREAM_MAX_SPEED)
            for _ in range(step - 1):
                if not self._step(paint=False):
                    break
            else:
                self._step(paint=True)
        elif c is not None and self._gif_path is not None and not self._stream_failed:
            # Slow speed after a scrub: the handle is elsewhere. Hold the
            # scrubbed frame while a thread walks a fresh handle there.
            if not self._reposition_stream():
                note = " - seeking for full-frame playback..."
        elif c is not None:
            # The file could not be re-read (moved or deleted): keep going
            # on the cached frames rather than waiting forever.
            self._gif_index = (self._gif_index + self._speed) % c[2]
            self._paint_cached()
        else:
            self._gif_job = None
            return
        if self._slider is not None and c is not None:
            self._slider.set(self._gif_index)
        if self._error is not None:
            return                      # _fail stopped the clock and said why
        self._gif_job = self.after(self.FRAME_MS, self._advance_gif)
        self._render_status(note)

    # -- Fast review: speed, scrubbing, background cache -------------------

    def _render_status(self, note: str = "") -> None:
        """The only writer of the status line: the error if there is one
        (sticky until the next load), else Playing/Paused and the frame."""
        if self._error is not None:
            text = self._error
            if self._cache is not None:            # the scrubber still works
                text += " - " + self._frame_text()
        else:
            state = "Playing - " if self._gif_job is not None else "Paused - "
            text = state + self._frame_text() + note
        self.gif_status.set(text)

    def _fail(self, msg: str) -> None:
        """Enter the error state: stop playback, show Play, keep ``msg``
        on the status line until the next ``_load_gif``. The first error
        is the cause, so a later one does not replace it."""
        if self._error is None:
            self._error = msg
        self._stop_playback()
        if self._gif_animate_var.get():
            self._gif_animate_var.set(False)
        self._sync_play_button()
        self._render_status()

    def _frame_text(self) -> str:
        """``frame i/N - 4x`` plus what the viewer is showing."""
        c = self._cache
        total = c[2] if c is not None else (self._gif_n_frames or "?")
        text = f"frame {self._gif_index + 1}/{total} - {self._speed}x"
        if c is None:
            box = self._cache_box
            if box is not None:
                text += f" - preparing scrubber ({box.get('n', 0)} frames read)"
                if self._speed > self.STREAM_MAX_SPEED:
                    text += f", up to {self.STREAM_MAX_SPEED}x until ready"
        elif self._stream_failed:
            text += f" - file unavailable, showing {c[1]}-frame averages"
        elif self._showing_cache and c[1] > 1:  # stride 1 = real frames
            text += (f" - showing {c[1]}-frame averages "
                     f"(speeds below {c[1]}x show full frames)")
        if c is None and self._cache_box is None and self._cache_error:
            text += f" - scrubber unavailable: {self._cache_error}"
        return text

    def _paint_cached(self) -> None:
        frames, stride, _, offsets = self._cache
        g = int(np.searchsorted(offsets, self._gif_index, side="right")) - 1
        self._showing_cache = True
        self._paint(Image.fromarray(frames[min(g // stride, len(frames) - 1)]))

    def _playing_shown(self) -> bool:
        # Animate on (playback, or autoplay on the next load) AND a movie loaded.
        return bool(self._gif_animate_var.get()) and self._gif_path is not None

    def _on_play_button(self) -> None:
        self._gif_animate_var.set(not self._playing_shown())
        self._on_animate_toggle()

    def _sync_play_button(self) -> None:
        if self._play_btn is not None:
            self._play_btn.configure(text="Pause" if self._playing_shown() else "Play")

    def _on_speed(self, value) -> None:
        self._speed = int(str(value).rstrip("x"))
        if self._gif_job is None and (self._gif_im is not None or self._cache is not None):
            self._render_status()

    def _on_scrub(self, value) -> None:
        """Slider moved: jump to that frame (from the cache, instantly)."""
        if self._cache is None:
            return
        self._gif_index = int(round(float(value))) % self._cache[2]
        self._paint_cached()
        self._render_status()

    def _start_cache_build(self, gif_path: Path) -> None:
        """One background pass over the GIF -> ``self._cache`` (see the
        module docstring). The thread only fills ``box``; ``_poll_cache``
        picks it up on the Tk thread."""
        self._cancel_cache_build()
        self._cache_error = None
        box: dict = {"n": 0}
        stop = threading.Event()

        def run() -> None:
            try:
                box["result"] = preprocessing.build_preview_cache(
                    gif_path, preprocessing.preview_budget_bytes(), stop,
                    lambda n: box.__setitem__("n", n))
            except preprocessing.GifTruncatedError as e:
                box["error"], box["truncated"] = str(e), True
            except Exception as e:  # noqa: BLE001 - reported in the status line
                box["error"] = str(e)

        thread = threading.Thread(target=run, name="qc-preview-cache", daemon=True)
        self._cache_box, self._cache_stop, self._cache_thread = box, stop, thread
        thread.start()
        self._cache_poll_job = self.after(self.CACHE_POLL_MS, self._poll_cache)

    def _poll_cache(self) -> None:
        self._cache_poll_job = None
        box = self._cache_box
        if box is None:
            return
        if "result" not in box and "error" not in box:
            if self._gif_job is None:
                self._render_status()       # progress; keeps an error
            self._cache_poll_job = self.after(self.CACHE_POLL_MS, self._poll_cache)
            return
        self._cache_box = self._cache_stop = self._cache_thread = None
        if "error" in box or box["result"] is None:
            self._cache_error = box.get("error", "cancelled")
            if box.get("truncated"):
                self._fail(f"GIF is truncated: {box['error']}")
            elif self._gif_job is None:
                self._render_status()
            return
        self._cache = box["result"]
        n, offsets = self._cache[2], self._cache[3]
        self._gif_n_gif = len(offsets) - 1
        if self._gif_im is not None and self._stream_at == self._gif_index:
            # Restate the stream position in the cache's ticks (the stream
            # only knew the durations it had seen so far).
            g = self._gif_frame
            self._gif_units = int(offsets[g + 1] - offsets[g])
            self._gif_sub = min(self._gif_sub, self._gif_units - 1)
            self._gif_index = self._stream_at = int(offsets[g]) + self._gif_sub
        else:
            self._gif_index %= n
        if self._slider is not None:
            self._slider.configure(from_=0, to=max(1, n - 1),
                                   number_of_steps=max(1, n - 1), state="normal")
            self._slider.set(self._gif_index)
        if self._gif_job is None:
            self._render_status()

    def _cancel_cache_build(self) -> None:
        if self._cache_stop is not None:
            self._cache_stop.set()
        if self._cache_thread is not None:
            self._cache_thread.join(timeout=1.0)   # it checks ``stop`` every frame
        if self._cache_poll_job is not None:
            self.after_cancel(self._cache_poll_job)
        self._cache_box = self._cache_stop = self._cache_thread = None
        self._cache_poll_job = None

    def _reposition_stream(self) -> bool:
        """Get an open handle at ``self._gif_index`` for full-frame playback.

        A GIF only seeks forward frame by frame, so after a scrub a thread
        opens a fresh handle and walks it to the target. Returns ``True``
        once the handle is in place (and paints that frame)."""
        target = self._gif_index
        offsets = self._cache[3]
        g = int(np.searchsorted(offsets, target, side="right")) - 1
        box = self._seek_box
        if box is not None and box["target"] == target:
            if "error" in box:
                self._seek_box = None
                if box.get("unavailable"):
                    # The file can't be opened (moved, locked, drive gone):
                    # play the cache until the next Play or tab show retries.
                    self._stream_failed = True
                else:
                    # The file is there but is not a readable GIF: an error.
                    self._fail(f"GIF decode error: {box['error']}")
                return False
            if "im" not in box:
                return False
            self._seek_box = None
            self._close_gif()
            self._gif_im = box["im"]
            self._gif_frame, self._gif_sub = g, target - int(offsets[g])
            self._gif_units = int(offsets[g + 1] - offsets[g])
            self._stream_at = target
            self._paint_handle()
            return True
        self._cancel_seek()
        # ``lock`` makes "hand the handle over" and "cancel" atomic, so a
        # walk that outlives a timed-out cancel closes its own handle.
        box = {"target": target, "stop": threading.Event(), "lock": threading.Lock()}
        path = self._gif_path

        def walk() -> None:
            im = None
            try:
                try:
                    im = Image.open(str(path))
                except OSError as e:
                    # A corrupt file (UnidentifiedImageError) is an error,
                    # not an unavailable one.
                    box["unavailable"] = not isinstance(e, UnidentifiedImageError)
                    raise
                for i in range(1, g + 1):
                    if box["stop"].is_set():
                        break
                    im.seek(i)
                else:
                    with box["lock"]:
                        if not box["stop"].is_set():
                            box["im"], im = im, None   # handed over
            except Exception as e:  # noqa: BLE001 - reported via the status line
                box["error"] = str(e)
            finally:
                if im is not None:
                    im.close()

        self._seek_box = box
        box["thread"] = threading.Thread(target=walk, name="qc-reposition", daemon=True)
        box["thread"].start()
        return False

    def _cancel_seek(self) -> None:
        box = self._seek_box
        self._seek_box = None
        if box is not None:
            with box["lock"]:
                box["stop"].set()
                im = box.pop("im", None)
            # It checks ``stop`` every frame (~3 ms), so this returns fast
            # and the file is closed before hide/load hands the file back.
            box["thread"].join(timeout=1.0)
            if im is not None:
                im.close()

    # -- Playback scheduling + toggle + tab visibility hooks ---------------

    def _start_playback(self) -> None:
        """Arm the frame clock. Idempotent -- cancels any pending tick
        first, so on_tab_shown + a toggle can never spawn two loops."""
        if self._error is not None or (self._gif_im is None and self._cache is None):
            return
        self._stop_playback()
        self._stream_failed = False         # retry the file if it was unavailable
        self._gif_job = self.after(self.FRAME_MS, self._advance_gif)
        self._render_status()

    def _stop_playback(self) -> None:
        """Cancel any pending frame tick. Safe to call repeatedly."""
        if self._gif_job is not None:
            self.after_cancel(self._gif_job)
            self._gif_job = None

    def _on_animate_toggle(self) -> None:
        """Play/pause switch driven by the ``Animate`` checkbox.

        ON  -> resume playback; reopen the file only if the handle was
               released (e.g. after the tab was hidden).
        OFF -> stop the clock; the current frame stays on screen.

        Never a silent no-op: every branch either plays or says why it
        can't.
        """
        self._sync_play_button()
        if self._gif_animate_var.get() and self._error is not None:
            # Sticky until the next load: Play stays off, the error stays.
            self._gif_animate_var.set(False)
            self._sync_play_button()
            self._render_status()
            return
        if self._gif_animate_var.get():
            if self._gif_im is not None or self._cache is not None:
                self._start_playback()
            elif self._gif_path is not None and self._gif_path.exists():
                self._load_gif(self._gif_path)
            else:
                self._fail("Can't play - no QC movie loaded. Run or reload "
                           "a recording first.")
        else:
            self._stop_playback()
            self._render_status()

    def on_tab_hidden(self) -> None:
        """Called by ``PipelineApp`` when the user switches off this tab.

        Stops the clock and releases the file handle (drops the OS lock).
        The last frame stays on screen; ``on_tab_shown`` reopens lazily.
        """
        self._visible = False
        self._stop_playback()
        self._close_gif()
        self._cancel_seek()
        # An unfinished cache pass holds the file open: cancel it (it
        # restarts on show). A finished cache needs no file, so keep it.
        self._cancel_cache_build()

    def on_tab_shown(self) -> None:
        """Called when the user switches back to this tab.

        Honours Play/Pause: if paused, leave the still in place (but resume
        a cancelled scrubber pass); if playing, resume from the cache or
        reopen the GIF from ``self._gif_path``.
        """
        self._visible = True
        have_file = self._gif_path is not None and self._gif_path.exists()
        if not self._gif_animate_var.get():
            if self._cache is None and self._cache_box is None and have_file:
                self._start_cache_build(self._gif_path)
            elif (self._cache is None and self._gif_im is None
                  and self._gif_path is not None and not have_file):
                self._fail("GIF missing.")     # nothing left to show it from
            return
        if self._gif_im is not None and self._cache is None and self._cache_box is None:
            self._start_cache_build(self._gif_path)
        if self._gif_im is not None or self._cache is not None:
            self._start_playback()
        elif have_file:
            self._load_gif(self._gif_path)
        elif self._gif_path is not None:
            self._fail("GIF missing.")

    def destroy(self) -> None:
        """Opening another run rebuilds the tabs without hiding this one
        first: stop the clock and the worker threads, release the GIF."""
        try:
            self.on_tab_hidden()
        except Exception:  # noqa: BLE001 - tearing down regardless
            pass
        super().destroy()

    # -- Mean image plot ----------------------------------------------------

    def _draw_mean_image(self, result: PreprocessResult) -> None:
        mean = np.load(str(result.mean_image_path))

        self.ax.clear()
        self.ax.set_axis_off()
        from ...core import utils as _u
        vmin, vmax = (float(v) for v in np.percentile(
            mean, [_u.DISPLAY_CLIP_LOW_PCT, _u.DISPLAY_CLIP_HIGH_PCT]))
        self.ax.imshow(mean, cmap="gray", vmin=vmin, vmax=vmax)
        self.ax.set_title("Mean image")
        self.canvas.draw_idle()
