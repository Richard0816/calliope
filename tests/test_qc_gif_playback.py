"""Regression tests for QcTab GIF playback (Tab 2).

These guard bugs in the old buffered design, where re-checking the "Animate" toggle could silently
do nothing:

  * pausing must not destroy state, so resuming never re-reads the file;
  * resuming with no recording loaded must surface a message, never a
    silent no-op;
  * a single-frame GIF must wrap cleanly instead of dead-ending;
  * hiding the tab releases the file handle and showing it reopens.

The tab streams one frame at a time from an open ``PIL.Image`` handle, so
we exercise the real ``QcTab`` methods against a lightweight stub whose Tk
surface (``after``/``after_cancel``/label/status) is faked. ``ImageTk``
still needs a live Tk root, so the whole module skips if Tk can't start
(e.g. a headless CI box with no display).
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk

import pytest
from PIL import Image

# A Tk root is required for ImageTk.PhotoImage; skip cleanly if unavailable.
try:
    _ROOT = tk.Tk()
    _ROOT.withdraw()
except tk.TclError:  # pragma: no cover - headless environment
    pytest.skip("Tk display unavailable", allow_module_level=True)

from calliope.tabs.qc.tab import QcTab


# --------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------

def _write_gif(path: Path, n_frames: int) -> Path:
    """Write an ``n_frames``-frame greyscale GIF to ``path``."""
    frames = [Image.new("L", (8, 8), color=(i * 30) % 256) for i in range(n_frames)]
    if n_frames == 1:
        frames[0].save(str(path))
    else:
        frames[0].save(str(path), save_all=True, append_images=frames[1:],
                       duration=66, loop=0)
    return path


class _FakeAfter:
    """Records after_cancel calls and hands out fake job ids without ever
    actually scheduling (so playback never recurses during a test)."""

    def __init__(self) -> None:
        self.cancelled: list[str] = []
        self._n = 0

    def after(self, _ms, _cb):
        self._n += 1
        return f"job{self._n}"

    def after_cancel(self, job):
        self.cancelled.append(job)


def _make_tab(animate: bool = True) -> tuple[QcTab, _FakeAfter]:
    """Build a QcTab with its real methods but a faked Tk surface."""
    obj = QcTab.__new__(QcTab)
    clock = _FakeAfter()
    obj.after = clock.after            # type: ignore[method-assign]
    obj.after_cancel = clock.after_cancel  # type: ignore[method-assign]
    obj._gif_im = None
    obj._gif_photo = None
    obj._gif_index = 0
    obj._gif_n_frames = 0
    obj._gif_job = None
    obj._gif_path = None
    obj._gif_animate_var = tk.BooleanVar(master=_ROOT, value=animate)
    obj.gif_status = tk.StringVar(master=_ROOT, value="")
    obj.gif_label = ttk.Label(_ROOT)
    obj._visible = True                # as if Tab 2 is on screen
    return obj, clock


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_load_multiframe_starts_playing(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 5)
    tab, clock = _make_tab(animate=True)

    tab._load_gif(gif)

    assert tab._gif_im is not None                  # handle held open
    assert tab._gif_job is not None                 # clock armed
    assert "Playing" in tab.gif_status.get()


def test_load_with_animate_off_shows_still_no_clock(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 5)
    tab, clock = _make_tab(animate=False)

    tab._load_gif(gif)

    assert tab._gif_im is not None
    assert tab._gif_job is None                      # paused: no clock
    assert "Paused" in tab.gif_status.get()


def test_pause_then_resume_does_not_reload_file(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 5)
    tab, clock = _make_tab(animate=True)
    tab._load_gif(gif)
    handle_before = tab._gif_im

    # Uncheck -> pause.
    tab._gif_animate_var.set(False)
    tab._on_animate_toggle()
    assert tab._gif_job is None
    assert "Paused" in tab.gif_status.get()
    assert tab._gif_im is handle_before             # NOT closed/reloaded

    # Re-check -> resume from the SAME open handle.
    tab._gif_animate_var.set(True)
    tab._on_animate_toggle()
    assert tab._gif_job is not None
    assert tab._gif_im is handle_before             # still the same handle


def test_resume_with_no_recording_is_never_silent():
    tab, clock = _make_tab(animate=False)            # nothing ever loaded
    tab._gif_animate_var.set(True)

    tab._on_animate_toggle()

    assert tab._gif_job is None
    assert "Can't play" in tab.gif_status.get()      # explains, never silent


def test_resume_after_file_deleted_is_never_silent(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 5)
    tab, clock = _make_tab(animate=True)
    tab._load_gif(gif)

    # Simulate leaving the tab (handle released) then the folder vanishing.
    tab.on_tab_hidden()
    assert tab._gif_im is None
    gif.unlink()

    tab._gif_animate_var.set(True)
    tab._on_animate_toggle()

    assert "Can't play" in tab.gif_status.get()


def test_missing_path_reports_missing(tmp_path):
    tab, clock = _make_tab(animate=True)

    tab._load_gif(tmp_path / "nope.gif")

    assert tab._gif_im is None
    assert "missing" in tab.gif_status.get().lower()


def test_single_frame_gif_wraps_without_crashing(tmp_path):
    gif = _write_gif(tmp_path / "one.gif", 1)
    tab, clock = _make_tab(animate=True)
    tab._load_gif(gif)

    # Advancing past the only frame must wrap to 0, not raise.
    tab._advance_gif()

    assert tab._gif_index == 0
    assert tab._gif_n_frames == 1
    assert tab._gif_job is not None


def test_advance_cycles_and_learns_frame_count(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 3)
    tab, clock = _make_tab(animate=True)
    tab._load_gif(gif)
    assert tab._gif_index == 0

    tab._advance_gif()
    assert tab._gif_index == 1
    tab._advance_gif()
    assert tab._gif_index == 2
    tab._advance_gif()                               # wraps 3 -> 0
    assert tab._gif_index == 0
    assert tab._gif_n_frames == 3


def test_start_playback_is_idempotent(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 5)
    tab, clock = _make_tab(animate=True)
    tab._load_gif(gif)
    existing = tab._gif_job

    # A second start must cancel the live clock before arming a new one,
    # so on_tab_shown + a toggle can never leave two loops running.
    tab._start_playback()

    assert existing in clock.cancelled
    assert tab._gif_job is not None
    assert tab._gif_job != existing


def test_hide_releases_handle_show_reopens(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 5)
    tab, clock = _make_tab(animate=True)
    tab._load_gif(gif)

    tab.on_tab_hidden()
    assert tab._gif_im is None                       # file lock dropped
    assert tab._gif_job is None
    assert tab._gif_path == gif                      # remembered for reopen

    tab.on_tab_shown()
    assert tab._gif_im is not None                   # reopened lazily
    assert tab._gif_job is not None


# --------------------------------------------------------------------------
# Fast review: preview cache, speed, scrubbing (2026-12-08)
# --------------------------------------------------------------------------

import threading
import time

import numpy as np

from calliope.tabs.qc.logic import build_preview_cache


def _write_artefact_gif(path: Path, n_frames: int, bright: int = 13) -> Path:
    """Dim frames (value = index, so Pillow cannot merge identical
    neighbours) with ONE bright frame: a 'bubble' lasting one frame."""
    frames = [Image.new("L", (8, 8), color=240 if i == bright else i) for i in range(n_frames)]
    frames[0].save(str(path), save_all=True, append_images=frames[1:], duration=66, loop=0)
    return path


def _built_tab(tmp_path, n_frames=40, budget=None):
    """A tab with a GIF loaded and its cache pass finished + polled in."""
    gif = _write_artefact_gif(tmp_path / "qc.gif", n_frames)
    tab, clock = _make_tab(animate=False)
    tab._load_gif(gif)
    if budget is not None:   # rebuild under a small cap to force a stride
        tab._cancel_cache_build()
        tab._cache = build_preview_cache(gif, budget)
    else:
        tab._cache_thread.join(5)
        tab._poll_cache()
    return tab, clock, gif


def test_cache_averages_blocks_under_budget_and_keeps_brief_artefact(tmp_path):
    gif = _write_artefact_gif(tmp_path / "a.gif", 40)
    budget = 64 * 10                                   # room for 10 8x8 frames
    frames, stride, n, _off = build_preview_cache(gif, budget)
    assert n == 40 and stride == 4 and len(frames) == 10
    assert len(frames) * frames[0].nbytes <= budget
    # each cached frame is its block's mean; the one-frame bright artefact
    # (frame 13, block 3 = frames 12..15) is dimmed, not dropped
    # (pairwise merges round to nearest, so within 1 of the exact mean)
    assert abs(int(frames[3].max()) - (12 + 240 + 14 + 15) / 4) <= 1
    assert abs(int(frames[2].max()) - (8 + 9 + 10 + 11) / 4) <= 1
    assert frames[3].max() > 4 * frames[2].max()


def test_cache_keeps_every_frame_when_it_fits(tmp_path):
    gif = _write_artefact_gif(tmp_path / "a.gif", 9)
    frames, stride, n, _off = build_preview_cache(gif, 10**6)
    assert (n, stride, len(frames)) == (9, 1, 9)
    assert [int(f.max()) for f in frames] == list(range(9))


def test_cache_stops_when_cancelled(tmp_path):
    gif = _write_artefact_gif(tmp_path / "a.gif", 20)
    stop = threading.Event()
    stop.set()
    assert build_preview_cache(gif, 10**6, stop) is None


def test_poll_installs_cache_and_reports_frame_count(tmp_path):
    tab, clock, gif = _built_tab(tmp_path)
    assert tab._cache is not None and tab._cache[2] == 40
    assert tab._cache_box is None and tab._cache_thread is None
    assert "frame 1/40" in tab.gif_status.get()


def test_speed_skips_frames_while_streaming(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 10)
    tab, clock = _make_tab(animate=True)
    tab._load_gif(gif)
    tab._on_speed("4x")
    tab._advance_gif()                         # no cache yet: stream + skip
    assert tab._gif_index == 4
    assert tab._gif_im.tell() == 4


def test_fast_speed_plays_from_cache_and_wraps(tmp_path):
    tab, clock, gif = _built_tab(tmp_path)
    tab._on_speed("32x")
    tab._advance_gif()
    assert tab._gif_index == 32 and tab._showing_cache
    tab._advance_gif()
    assert tab._gif_index == (64 % 40)


def test_scrub_jumps_instantly_and_shows_stride(tmp_path):
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)     # stride 4
    tab._on_scrub(13.2)
    assert tab._gif_index == 13 and tab._showing_cache
    status = tab.gif_status.get()
    assert "frame 14/40" in status and "4-frame averages" in status


def test_slow_speed_after_scrub_reseeks_in_background(tmp_path):
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)     # stride 4
    tab._on_scrub(21)
    tab._advance_gif()                         # 1x < stride: needs real frames
    assert "seeking" in tab.gif_status.get()
    deadline = time.time() + 5
    while "im" not in tab._seek_box and time.time() < deadline:
        time.sleep(0.01)
    tab._advance_gif()                         # handle landed at 21
    assert tab._gif_im.tell() == 21 and not tab._showing_cache
    tab._advance_gif()                         # then streams every frame
    assert tab._gif_index == 22 and tab._gif_im.tell() == 22


def test_cache_tail_block_maps_last_frames(tmp_path):
    gif = _write_artefact_gif(tmp_path / "a.gif", 11, bright=99)   # 0..10
    frames, stride, n, _off = build_preview_cache(gif, 64 * 3)           # room for 3
    assert (n, stride) == (11, 4)
    assert len(frames) == 3                                         # 0-3, 4-7, 8-10
    assert frames[10 // stride].max() == 9                          # mean(8,9,10)
    assert frames[0].max() == 2                                     # mean(0..3)=1.5 -> 2


def test_1x_streams_real_frames_even_with_full_cache(tmp_path):
    tab, clock, gif = _built_tab(tmp_path, n_frames=9)              # stride 1
    assert tab._cache[1] == 1
    tab._gif_animate_var.set(True)
    tab._advance_gif()
    assert tab._gif_index == 1 and not tab._showing_cache
    assert tab._gif_im.tell() == 1


def test_hide_joins_reposition_thread_and_closes_its_handle(tmp_path):
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)
    tab._on_scrub(30)
    tab._advance_gif()                                              # starts the walk
    box = tab._seek_box
    tab.on_tab_hidden()
    assert not box["thread"].is_alive()
    assert tab._seek_box is None and tab._gif_im is None
    gif.unlink()                                                    # nothing holds it


def test_reseek_failure_falls_back_to_cache_instead_of_waiting(tmp_path):
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)     # stride 4
    tab._close_gif()
    gif.unlink()                               # file gone after the cache pass
    tab._on_scrub(21)
    tab._advance_gif()                         # 1x: tries to re-seek
    tab._seek_box["thread"].join(5)
    tab._advance_gif()                         # sees the error
    tab._advance_gif()                         # then plays cached frames
    assert tab._stream_failed and tab._seek_box is None
    assert "file unavailable, showing 4-frame averages" in tab.gif_status.get()
    assert "show full frames" not in tab.gif_status.get()
    assert tab._gif_index == 22                 # 1x: one tick, not a stride


def test_cancel_wins_race_with_late_handover(tmp_path):
    """A walk finishing after a cancel must close its own handle."""
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)
    tab._on_scrub(30)
    release = threading.Event()
    real_open = Image.open

    def slow_open(*a, **k):
        release.wait(5)
        return real_open(*a, **k)

    import calliope.tabs.qc.tab as qctab
    qctab.Image.open = slow_open
    try:
        tab._advance_gif()                      # walk blocks inside open()
        box = tab._seek_box
        tab._cancel_seek()                      # join times out? keep it short
    finally:
        release.set()
        box["thread"].join(5)
        qctab.Image.open = real_open
    assert "im" not in box                      # nothing handed over
    tab._close_gif()                            # the tab's own playback handle
    gif.unlink()                                # and the walk holds nothing


def test_hide_cancels_unfinished_cache_pass(tmp_path):
    gif = _write_artefact_gif(tmp_path / "qc.gif", 40)
    tab, clock = _make_tab(animate=True)
    tab._load_gif(gif)
    tab.on_tab_hidden()
    assert tab._cache_box is None and tab._cache_thread is None
    assert tab._gif_im is None
    gif.unlink()                               # no handle left open on it


def test_finished_cache_plays_after_hide_without_the_file(tmp_path):
    tab, clock, gif = _built_tab(tmp_path)
    tab.on_tab_hidden()
    gif.unlink()
    tab._gif_animate_var.set(True)
    tab._on_speed("8x")
    tab._on_animate_toggle()
    assert tab._gif_job is not None
    tab._advance_gif()
    assert tab._gif_index == 8


def test_hidden_tab_defers_the_cache_pass_until_shown(tmp_path):
    # A batch run loads every recording into Tab 2 without showing it: no
    # background pass then; it starts when the tab is shown.
    gif = _write_artefact_gif(tmp_path / "qc.gif", 12)
    tab, _clock = _make_tab(animate=False)
    tab._visible = False
    tab._load_gif(gif)
    assert tab._cache_thread is None and tab._cache_box is None
    tab.on_tab_shown()
    assert tab._cache_thread is not None
    tab._cache_thread.join(5)
    tab._poll_cache()
    assert tab._cache is not None and tab._cache[2] == 12
    tab.on_tab_hidden()


def test_destroy_stops_workers_and_releases_the_gif(tmp_path, monkeypatch):
    # Opening another run destroys the tab without hiding it first.
    import customtkinter as ctk
    monkeypatch.setattr(ctk.CTkFrame, "destroy", lambda self: None)
    gif = _write_artefact_gif(tmp_path / "qc.gif", 40)
    tab, _clock = _make_tab(animate=True)
    tab._load_gif(gif)
    stop = tab._cache_stop
    tab.destroy()
    assert stop.is_set() and tab._cache_thread is None
    assert tab._gif_im is None and tab._gif_job is None
    gif.unlink()                       # nothing holds the file open


def test_frame_decode_error_is_reported_not_raised(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 5)
    tab, _clock = _make_tab(animate=False)
    tab._load_gif(gif)
    def boom():
        raise OSError("image file is truncated")
    tab._gif_im.copy = boom
    assert tab._show_frame(1) is False
    assert "GIF decode error: image file is truncated" in tab.gif_status.get()
    tab.on_tab_hidden()


def test_decode_error_during_playback_stays_on_screen(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 5)
    tab, _clock = _make_tab(animate=True)
    tab._load_gif(gif)
    def boom():
        raise OSError("image file is truncated")
    tab._gif_im.copy = boom
    tab._advance_gif()
    assert tab.gif_status.get() == "GIF decode error: image file is truncated"
    assert tab._gif_job is None                 # the clock stopped
    tab.on_tab_hidden()


def test_decode_error_on_first_frame_is_not_called_empty(tmp_path, monkeypatch):
    from PIL import GifImagePlugin
    gif = _write_gif(tmp_path / "qc.gif", 5)
    def boom(self):
        raise OSError("image file is truncated")
    monkeypatch.setattr(GifImagePlugin.GifImageFile, "copy", boom)
    tab, _clock = _make_tab(animate=True)
    tab._load_gif(gif)
    assert tab.gif_status.get() == "GIF decode error: image file is truncated"


# --- One status owner: an error is sticky until the next load -------------

class _Btn:
    def __init__(self):
        self.text = None

    def configure(self, **kw):
        self.text = kw.get("text", self.text)


def _truncate_after(tab, n_ok):
    """Make frame decodes fail after ``n_ok`` successful copies."""
    real = tab._gif_im.copy
    calls = {"n": 0}
    def copy():
        calls["n"] += 1
        if calls["n"] > n_ok:
            raise OSError("image file is truncated")
        return real()
    tab._gif_im.copy = copy


def test_cache_poll_keeps_a_decode_error(tmp_path):
    # Finding 1: a decode error before the first cache poll must survive the
    # poll, whether the pass is still running, finished, or failed.
    gif = _write_artefact_gif(tmp_path / "qc.gif", 40)
    tab, _clock = _make_tab(animate=True)
    tab._load_gif(gif)
    assert tab._cache_box is not None              # pass running
    _truncate_after(tab, 0)
    tab._advance_gif()
    err = "GIF decode error: image file is truncated"
    assert tab.gif_status.get() == err
    tab._poll_cache()                              # may still be running
    assert tab.gif_status.get().startswith(err)
    tab._cache_thread.join(5)
    tab._poll_cache()                              # finished: scrubber works
    assert tab._cache is not None
    assert tab.gif_status.get().startswith(err)
    assert "Paused" not in tab.gif_status.get()
    tab._cache = None                              # and a failed pass
    tab._cache_box = {"n": 3, "error": "disk gone"}
    tab._poll_cache()
    assert tab.gif_status.get() == err
    tab.on_tab_hidden()


def test_error_on_a_skipped_frame_stops_playback(tmp_path):
    # Finding 2: at 4x the three skipped frames are decoded unpainted; an
    # error there must stop playback, not be overwritten by "Playing".
    gif = _write_gif(tmp_path / "qc.gif", 12)
    tab, _clock = _make_tab(animate=True)
    tab._visible = False                           # no cache: streaming only
    tab._load_gif(gif)
    tab._speed = 4
    real_seek = tab._gif_im.seek
    failed = {"n": 0}
    def seek(i):
        if i == 2 and not failed["n"]:
            failed["n"] = 1
            raise OSError("broken frame 2")
        return real_seek(i)
    tab._gif_im.seek = seek
    tab._advance_gif()
    assert tab.gif_status.get() == "GIF decode error: broken frame 2"
    assert tab._gif_job is None
    tab._advance_gif()                             # a stray tick changes nothing
    assert tab.gif_status.get() == "GIF decode error: broken frame 2"
    assert tab._gif_job is None


def test_error_puts_play_pause_in_a_consistent_stopped_state(tmp_path):
    # Finding 3: after an error the button says Play, showing the tab again
    # does not restart playback, and pressing Play keeps the error.
    gif = _write_gif(tmp_path / "qc.gif", 6)
    tab, _clock = _make_tab(animate=True)
    tab._play_btn = _Btn()
    tab._visible = False
    tab._load_gif(gif)
    assert tab._play_btn.text == "Pause"
    _truncate_after(tab, 0)
    tab._advance_gif()
    assert tab._gif_animate_var.get() is False and tab._play_btn.text == "Play"
    tab.on_tab_hidden()
    tab.on_tab_shown()
    assert tab._gif_job is None
    tab._on_play_button()
    assert tab._gif_job is None and tab._play_btn.text == "Play"
    assert tab.gif_status.get() == "GIF decode error: image file is truncated"


def test_a_new_load_clears_the_previous_error(tmp_path, monkeypatch):
    # Finding 4: a GIF that fails at seek(0) reports its own reason, not the
    # previous recording's error; a good GIF then plays normally.
    tab, _clock = _make_tab(animate=True)
    tab._load_gif(tmp_path / "gone.gif")
    assert tab.gif_status.get() == "GIF missing."

    class _NoFrames:
        def seek(self, i):
            raise EOFError
        def close(self):
            pass
    bad = tmp_path / "bad.gif"
    bad.write_bytes(b"x")
    import calliope.tabs.qc.tab as qct
    real_open = qct.Image.open
    monkeypatch.setattr(qct.Image, "open", lambda p: _NoFrames())
    tab._load_gif(bad)
    assert tab.gif_status.get() == "GIF has no frames."
    monkeypatch.setattr(qct.Image, "open", real_open)

    tab._gif_animate_var.set(True)
    tab._load_gif(_write_gif(tmp_path / "qc.gif", 5))
    assert tab._error is None and tab._gif_job is not None
    assert tab.gif_status.get().startswith("Playing - frame 1/")
    tab.on_tab_hidden()


# --- 1.0.4 review round 4 --------------------------------------------------

def _write_merged_gif(path: Path) -> Path:
    """Values 0, 90, 90, 90, 30: Pillow merges the three identical frames
    into one GIF frame lasting 3 x 66 ms."""
    frames = [Image.new("L", (8, 8), color=v) for v in (0, 90, 90, 90, 30)]
    frames[0].save(str(path), save_all=True, append_images=frames[1:], duration=66, loop=0)
    return path


def test_merged_identical_frames_keep_their_time_in_the_cache(tmp_path):
    # Finding 1: a merged frame stands for its whole duration.
    gif = _write_merged_gif(tmp_path / "m.gif")
    with Image.open(gif) as im:
        assert im.n_frames == 3                       # Pillow merged them
    frames, stride, n, off = build_preview_cache(gif, 10**6)
    assert (n, stride, list(off)) == (5, 1, [0, 1, 4, 5])
    # averages are weighted by duration: (0*1 + 90*3) / 4 = 67.5 -> 68
    frames, stride, n, off = build_preview_cache(gif, 64)
    assert stride == 2 and frames[0].max() == 68


def test_merged_identical_frames_are_held_while_streaming(tmp_path):
    gif = _write_merged_gif(tmp_path / "m.gif")
    tab, _clock = _make_tab(animate=True)
    tab._visible = False                              # no cache: streaming only
    tab._load_gif(gif)
    seen = []
    for _ in range(5):
        tab._advance_gif()
        seen.append((tab._gif_index, tab._gif_im.tell()))
    assert seen == [(1, 1), (2, 1), (3, 1), (4, 2), (0, 0)]
    assert tab._gif_n_frames == 5 and tab._error is None


def test_slider_and_reseek_count_merged_frames_as_ticks(tmp_path):
    gif = _write_merged_gif(tmp_path / "m.gif")
    tab, _clock = _make_tab(animate=False)
    tab._load_gif(gif)
    tab._cache_thread.join(5)
    tab._poll_cache()
    assert tab._cache[2] == 5 and "frame 1/5" in tab.gif_status.get()
    tab._on_scrub(2)                                  # middle of the merged frame
    tab._advance_gif()                                # 1x: re-seek in background
    deadline = time.time() + 5
    while "im" not in tab._seek_box and time.time() < deadline:
        time.sleep(0.01)
    tab._advance_gif()                                # lands on GIF frame 1
    assert (tab._gif_index, tab._gif_im.tell()) == (2, 1)
    tab._advance_gif()
    assert (tab._gif_index, tab._gif_im.tell()) == (3, 1)   # still held
    tab._advance_gif()
    assert (tab._gif_index, tab._gif_im.tell()) == (4, 2)
    tab.on_tab_hidden()


def _cut_between_frames(gif: Path, keep: int) -> Path:
    """Truncate ``gif`` right after frame ``keep``'s data: Pillow then
    reads a clean ``keep``-frame GIF with no error of its own."""
    from io import BytesIO
    data = gif.read_bytes()
    for cut in range(len(data) - 1, 0, -1):
        try:
            with Image.open(BytesIO(data[:cut])) as im:
                if im.n_frames != keep:
                    continue
                for i in range(keep):
                    im.seek(i)
                    im.copy()
        except Exception:
            continue
        gif.write_bytes(data[:cut])
        return gif
    raise AssertionError("no clean cut found")


def test_truncated_gif_stops_with_an_error_instead_of_looping(tmp_path):
    # Finding 2: a cut between frames used to read as a normal end.
    gif = _cut_between_frames(_write_gif(tmp_path / "qc.gif", 4), 2)
    tab, _clock = _make_tab(animate=True)
    tab._visible = False
    tab._load_gif(gif)
    tab._advance_gif()                                # frame 2 of 2
    tab._advance_gif()                                # runs off the end
    assert tab.gif_status.get() == "GIF is truncated: the file has no end marker"
    assert tab._gif_job is None and tab._gif_n_frames == 0


def test_truncated_gif_fails_the_cache_pass_too(tmp_path):
    from calliope.tabs.qc.logic import GifTruncatedError
    gif = _cut_between_frames(_write_gif(tmp_path / "qc.gif", 4), 2)
    with pytest.raises(GifTruncatedError):
        build_preview_cache(gif, 10**6)
    tab, _clock = _make_tab(animate=False)
    tab._load_gif(gif)
    tab._cache_thread.join(5)
    tab._poll_cache()
    assert tab._cache is None
    assert tab.gif_status.get() == "GIF is truncated: the file has no end marker"


def test_end_of_file_short_of_the_frame_count_is_truncation(tmp_path):
    gif = _write_gif(tmp_path / "qc.gif", 2)
    tab, _clock = _make_tab(animate=True)
    tab._visible = False
    tab._load_gif(gif)
    tab._gif_n_gif = 4                         # as counted by a cache pass
    tab._advance_gif()
    tab._advance_gif()
    assert tab.gif_status.get() == "GIF is truncated: frame 3 of 4 could not be read"
    tab.on_tab_hidden()


def test_full_frames_come_back_when_the_file_returns(tmp_path):
    # Finding 3: a failed re-seek no longer pins 1x to averages.
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)     # stride 4
    tab._close_gif()
    away = gif.with_suffix(".away")
    gif.rename(away)                           # briefly unavailable
    tab._on_scrub(21)
    tab._advance_gif()
    tab._seek_box["thread"].join(5)
    tab._advance_gif()
    assert tab._stream_failed and tab._error is None
    away.rename(gif)
    tab._gif_animate_var.set(True)
    tab._on_animate_toggle()                   # Play retries the file
    assert not tab._stream_failed
    tab._advance_gif()
    deadline = time.time() + 5
    while "im" not in tab._seek_box and time.time() < deadline:
        time.sleep(0.01)
    tab._advance_gif()
    assert tab._gif_im is not None and not tab._showing_cache
    assert tab._gif_im.tell() == tab._gif_index
    tab.on_tab_hidden()


def test_a_decode_error_while_reseeking_is_an_error(tmp_path, monkeypatch):
    import calliope.tabs.qc.tab as qct
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)
    tab._close_gif()
    tab._gif_animate_var.set(True)
    tab._start_playback()
    real_open = qct.Image.open

    def bad_open(p):
        im = real_open(p)
        def seek(i):
            raise OSError("broken frame")
        im.seek = seek
        return im

    monkeypatch.setattr(qct.Image, "open", bad_open)
    tab._on_scrub(21)
    tab._advance_gif()
    tab._seek_box["thread"].join(5)
    tab._advance_gif()
    assert tab.gif_status.get().startswith("GIF decode error: broken frame")
    assert tab._gif_job is None and not tab._stream_failed


def test_a_later_failure_does_not_replace_the_first_error(tmp_path, monkeypatch):
    # Finding 4: the scrubber still works after an error; a render failure
    # there must not overwrite the original cause.
    import calliope.tabs.qc.tab as qct
    tab, clock, gif = _built_tab(tmp_path)
    tab._fail("GIF decode error: first")

    def bad_photo(_frame):
        raise RuntimeError("later")

    monkeypatch.setattr(qct.ImageTk, "PhotoImage", bad_photo)
    tab._on_scrub(5)
    assert tab.gif_status.get().startswith("GIF decode error: first")
    assert "later" not in tab.gif_status.get()
    tab.on_tab_hidden()


def test_showing_the_tab_after_the_gif_vanished_says_so(tmp_path):
    # Finding 5: no "Pause"/"Playing" with no clock behind it.
    gif = _write_artefact_gif(tmp_path / "qc.gif", 40)
    tab, _clock = _make_tab(animate=True)
    tab._play_btn = _Btn()
    tab._load_gif(gif)
    tab.on_tab_hidden()                        # cache pass cancelled, handle closed
    gif.unlink()
    tab.on_tab_shown()
    assert tab.gif_status.get() == "GIF missing."
    assert tab._gif_job is None and tab._play_btn.text == "Play"
    assert not tab._gif_animate_var.get()


# --- 1.0.4 review round 5 --------------------------------------------------

def test_cache_weights_by_the_gifs_own_durations(tmp_path):
    # Major 1: a long first frame must not flatten the weights.
    gif = tmp_path / "w.gif"
    black, white = Image.new("L", (8, 8), 0), Image.new("L", (8, 8), 255)
    black.save(str(gif), save_all=True, append_images=[white], duration=[240, 60], loop=0)
    frames, stride, n, off = build_preview_cache(gif, 64)          # one 2-frame block
    assert stride == 2 and int(frames[0].max()) == 51               # (0*24 + 255*6) / 30


def test_cache_pass_reads_the_file_once(tmp_path, monkeypatch):
    # Major 3: no uncancellable second scan after the decode pass.
    import calliope.tabs.qc.logic as qcl
    gif = _write_artefact_gif(tmp_path / "a.gif", 12)
    opened = []
    real_open = qcl.Image.open
    monkeypatch.setattr(qcl.Image, "open", lambda p, *a: opened.append(p) or real_open(p, *a))
    assert build_preview_cache(gif, 10**6)[2] == 12
    assert len(opened) == 1


def test_wrapping_does_not_rescan_the_file(tmp_path, monkeypatch):
    # Minor 7: the end check reads one byte; it never re-opens the GIF.
    import calliope.tabs.qc.tab as qct
    gif = _write_gif(tmp_path / "qc.gif", 3)
    tab, _clock = _make_tab(animate=True)
    tab._visible = False
    tab._load_gif(gif)
    def no_open(*a, **k):
        raise AssertionError("re-opened the GIF")
    monkeypatch.setattr(qct.Image, "open", no_open)
    for _ in range(3):
        tab._advance_gif()
    assert tab._gif_index == 0 and tab._gif_n_frames == 3 and tab._error is None
    tab.on_tab_hidden()


def test_fallback_playback_keeps_the_chosen_speed(tmp_path):
    # Minor 5: 1x on cached frames advances one tick, not a whole stride.
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)     # stride 4
    tab._stream_failed = True
    tab._close_gif()
    tab._advance_gif()
    assert tab._gif_index == 1


def test_a_corrupt_file_at_reseek_is_an_error(tmp_path):
    # Minor 6: a file replaced by garbage is not merely "unavailable".
    tab, clock, gif = _built_tab(tmp_path, budget=64 * 10)
    tab._close_gif()
    gif.write_bytes(b"not a gif at all")
    tab._on_scrub(21)
    tab._advance_gif()
    tab._seek_box["thread"].join(5)
    tab._advance_gif()
    assert tab.gif_status.get().startswith("GIF decode error:")
    assert not tab._stream_failed


def test_returning_paused_to_a_vanished_gif_says_so(tmp_path):
    # Minor 8: the paused branch of on_tab_shown.
    gif = _write_artefact_gif(tmp_path / "qc.gif", 40)
    tab, _clock = _make_tab(animate=False)
    tab._load_gif(gif)
    tab.on_tab_hidden()                        # unfinished cache pass cancelled
    gif.unlink()
    tab.on_tab_shown()
    assert tab.gif_status.get() == "GIF missing."


def test_play_button_says_play_until_something_is_loaded(tmp_path):
    # Minor 11: a fresh tab must not show Pause with nothing playing.
    tab, _clock = _make_tab(animate=True)
    tab._play_btn = _Btn()
    tab._sync_play_button()
    assert tab._play_btn.text == "Play"
    tab._on_play_button()                      # nothing loaded: explains
    assert "Can't play" in tab.gif_status.get() and tab._play_btn.text == "Play"
    tab._gif_animate_var.set(True)
    tab._load_gif(_write_gif(tmp_path / "qc.gif", 4))
    assert tab._play_btn.text == "Pause" and tab._gif_job is not None
    tab.on_tab_hidden()
