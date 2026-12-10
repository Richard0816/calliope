"""The QC-GIF frames go into one preallocated stack.

The streaming shift and grouped preprocess paths used to collect sampled QC
frames in a list and then ``np.stack`` it, which held two full copies at once
(about 7.9 GiB on E054 2025-10-28 00003+00004 at downsample_t=4). Frames now
go straight into one stack allocated at its final size (``_qc_put``).

* The GIF bytes match the old list + ``np.stack`` encode of the same frames
  exactly (group and streaming paths, including blocks that cross the file
  boundary). Since 2026-12-08 those frames are block MEANS (``_ref``), not
  every-Nth samples.
* Peak traced memory on the streaming path is about one QC stack, not two.
"""
from __future__ import annotations

import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import tifffile

from calliope.core import preprocessing as pp

QC = {"max_size_px": 16, "playback_fps": 5, "clip_low": 1.0, "clip_high": 99.0}


def _raw(path: Path, T: int, seed: int, Y: int = 8, X: int = 10) -> Path:
    rng = np.random.default_rng(seed)
    tifffile.imwrite(str(path),
                     rng.integers(-50, 500, size=(T, Y, X)).astype(np.int16))
    return path


def _ref(whole: np.ndarray, block: int) -> np.ndarray:
    """Independent reference: uint16 mean of each block of ``block``
    consecutive frames (the last may be short), rounded to nearest."""
    out = []
    for s in range(0, len(whole), block):
        c = whole[s:s + block].astype(np.float64)
        out.append(np.floor(c.mean(axis=0) + 0.5))
    return np.array(out).astype(np.uint16)


def _old_gif(frames, path: Path) -> bytes:
    """The pre-fix encode: ``np.stack`` a list of frames, then make_qc_gif."""
    pp.make_qc_gif(np.stack(list(frames), axis=0), path, downsample_t=1, **QC)
    return path.read_bytes()


def _capture_movies(monkeypatch):
    """Record every stack handed to make_qc_gif (still encoding it)."""
    seen, real = [], pp.make_qc_gif
    monkeypatch.setattr(pp, "make_qc_gif",
                        lambda movie, *a, **k: (seen.append(movie.copy()),
                                                real(movie, *a, **k)))
    return seen


@pytest.mark.parametrize("ds", [1, 3, 4, 20])
def test_group_gif_bytes_match_np_stack(tmp_path, monkeypatch, ds):
    # 7 + 6 frames: with ds=3 or 4 the global sample stride crosses the file
    # boundary, so the order across files is part of what's checked.
    srcs = [_raw(tmp_path / "rec_00001.tif", 7, 0),
            _raw(tmp_path / "rec_00002.tif", 6, 1)]
    movies = _capture_movies(monkeypatch)
    res = pp.preprocess_tiff_group(srcs, tmp_path / "data",
                                   qc_params=dict(QC, downsample_t=ds))
    whole = np.concatenate([tifffile.imread(str(p)) for p in res.shifted_paths])
    # The sampled array itself, not just the GIF (whose normalisation would
    # hide a constant offset).
    assert movies[0].dtype == np.uint16
    np.testing.assert_array_equal(movies[0], _ref(whole, ds))
    assert Path(res.qc_gif).read_bytes() == _old_gif(_ref(whole, ds),
                                                     tmp_path / "ref.gif")
    # Rerun reusing the shifted files (the scan-only branch): same bytes.
    res2 = pp.preprocess_tiff_group(srcs, tmp_path / "data",
                                    qc_params=dict(QC, downsample_t=ds))
    assert Path(res2.qc_gif).read_bytes() == (tmp_path / "ref.gif").read_bytes()
    np.testing.assert_array_equal(movies[1], _ref(whole, ds))


def test_group_input_shrunk_between_passes_has_no_unwritten_slots(
        tmp_path, monkeypatch):
    # The second input is also the first one's output path, so writing the
    # first output cuts it from 6 pages to 2 after pass 1 counted 8 in all.
    rec = tmp_path / "data" / "rec"
    rec.mkdir(parents=True)
    a = _raw(rec / "raw.tif", 2, 0)
    b = _raw(rec / "00_shifted_raw.tif", 6, 1)
    movies = _capture_movies(monkeypatch)
    res = pp.preprocess_tiff_group([a, b], tmp_path / "data",
                                   recording_name="rec",
                                   qc_params=dict(QC, downsample_t=1))
    whole = np.concatenate([tifffile.imread(str(p)) for p in res.shifted_paths])
    assert len(whole) == 4
    np.testing.assert_array_equal(movies[0], whole)


def test_qc_put_refuses_a_frame_past_the_counted_stack():
    qc = pp._qc_put(None, 0, np.zeros((8, 10), np.uint16), 1)
    with pytest.raises(ValueError, match="change between passes"):
        pp._qc_put(qc, 1, np.zeros((8, 10), np.uint16), 1)


def test_streaming_shift_gif_bytes_match_np_stack(tmp_path):
    src = _raw(tmp_path / "rec.tif", 11, 2)
    mean, qc, n = pp._shift_tiff_streaming(src, tmp_path / "out.tif",
                                           qc_downsample_t=3)
    shifted = tifffile.imread(str(tmp_path / "out.tif"))
    assert n == 11 and qc.dtype == np.uint16
    np.testing.assert_array_equal(qc, _ref(shifted, 3))
    pp.make_qc_gif(qc, tmp_path / "new.gif", downsample_t=1, **QC)
    assert (tmp_path / "new.gif").read_bytes() == _old_gif(
        _ref(shifted, 3), tmp_path / "ref.gif")


def test_empty_and_mismatched_frames():
    e = pp._qc_finish(None, 0, 1, (8, 10))
    assert e.shape == (0, 8, 10) and e.dtype == np.uint16
    qc = pp._qc_put(None, 0, np.zeros((8, 10), np.uint16), 2)
    with pytest.raises(ValueError):
        pp._qc_put(qc, 1, np.zeros((1, 10), np.uint16), 2)


@pytest.mark.skipif(tracemalloc.is_tracing(),
                    reason="needs its own tracemalloc session (-X tracemalloc)")
def test_streaming_peak_memory_is_one_qc_stack(tmp_path):
    # 300 frames of 128x128 at stride 1: the QC stack (9.8 MB) dominates
    # everything else the streaming shift holds (one frame, a float64 sum).
    T, Y, X = 300, 128, 128
    src = _raw(tmp_path / "big.tif", T, 3, Y, X)
    stack = T * Y * X * 2
    tracemalloc.start()
    _, qc, _ = pp._shift_tiff_streaming(src, tmp_path / "out.tif",
                                        qc_downsample_t=1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert qc.nbytes == stack
    # The old list + np.stack path peaks at about two stacks.
    assert peak < 1.3 * stack, f"peak {peak / stack:.2f}x the QC stack"


# --------------------------------------------------------------------------
# Lean QC GIF (2026-12-08): block means, capped frame count
# --------------------------------------------------------------------------

def test_block_size_caps_frames():
    assert pp.qc_block_size(25000, 4, 1000) == 25        # 1,000 frames
    assert pp.qc_block_size(2000, 4, 1000) == 4          # cap not reached
    assert pp.qc_block_size(25000, 4, 0) == 4            # 0 = no cap
    assert pp.qc_block_size(25001, 4, 1000) == 26        # ceil
    assert -(-25001 // 26) <= 1000


def test_in_ram_and_streaming_agree_and_cap(tmp_path):
    src = _raw(tmp_path / "rec.tif", 23, 5)
    r = pp.shift_tiff_to_uint16(src, tmp_path / "a.tif", qc_downsample_t=2,
                                qc_max_frames=5)          # block 5 -> 5 frames
    _, qc_s, _ = pp._shift_tiff_streaming(src, tmp_path / "b.tif",
                                          qc_downsample_t=2, qc_max_frames=5)
    shifted = tifffile.imread(str(tmp_path / "a.tif"))
    assert r.qc_frames.shape[0] == 5
    np.testing.assert_array_equal(r.qc_frames, _ref(shifted, 5))
    np.testing.assert_array_equal(qc_s, r.qc_frames)


def test_brief_artefact_survives_block_averaging(tmp_path):
    """A one-frame bright 'bubble' is dimmed by the block, not dropped
    (every-Nth sampling would miss it unless it fell on a kept frame)."""
    T, Y, X = 40, 8, 10
    movie = np.full((T, Y, X), 100, np.int16)
    movie[13] = 1100                                  # one frame, +1000
    src = tmp_path / "bubble.tif"
    tifffile.imwrite(str(src), movie)
    _, qc, _ = pp._shift_tiff_streaming(src, tmp_path / "o.tif",
                                        qc_downsample_t=8, qc_max_frames=0)
    assert qc.shape[0] == 5                           # blocks of 8
    assert qc[13 // 8].min() == 100 + 1000 // 8       # dimmed 8x, present
    assert all(qc[k].max() == 100 for k in range(5) if k != 13 // 8)
    assert np.all(movie[::8].max(axis=(1, 2)) == 100)  # old sampling: missed


def test_max_frames_reaches_the_gif_through_qc_params(tmp_path):
    srcs = [_raw(tmp_path / "rec_00001.tif", 30, 0),
            _raw(tmp_path / "rec_00002.tif", 27, 1)]
    res = pp.preprocess_tiff_group(srcs, tmp_path / "data",
                                   qc_params=dict(QC, downsample_t=1,
                                                  max_frames=10))
    from PIL import Image
    with Image.open(str(res.qc_gif)) as im:
        assert im.n_frames == 10                      # ceil(57 / 6)


def test_block_size_validates_cap():
    assert pp.qc_block_size(100, 4, "0") == 4         # headless string 0 = no cap
    assert pp.qc_block_size(100, 4, None) == 4
    with pytest.raises(ValueError, match="max_frames"):
        pp.qc_block_size(100, 4, -5)


def test_block_mean_at_uint32_limit_does_not_wrap():
    assert pp._qc_acc_dtype(65536) is np.uint32
    assert pp._qc_acc_dtype(65537) is np.uint64
    acc = pp._QcBlockMean(4, 2)
    for _ in range(4):
        acc.add(np.full((2, 2), 65535, np.uint16))
    assert acc.finish((2, 2)).min() == 65535
    # the uint32 bound itself: 65,536 frames of 65,535 plus rounding
    total = np.uint32(65535) * np.uint32(65536)
    assert int(total) + 32768 < 2**32


def test_in_ram_memoryerror_falls_back_to_streaming_outside_the_handler(tmp_path, monkeypatch):
    src = _raw(tmp_path / "raw.tif", 12, seed=3)
    def no_room(*_a, **_k):
        raise MemoryError("no room")
    monkeypatch.setattr(pp, "_qc_block_means", no_room)
    seen = {}
    real = pp._shift_tiff_streaming
    def streaming(*a, **k):
        import sys
        seen["in_handler"] = sys.exc_info()[0] is not None
        return real(*a, **k)
    monkeypatch.setattr(pp, "_shift_tiff_streaming", streaming)
    r = pp.shift_tiff_to_uint16(src, tmp_path / "out.tif", qc_downsample_t=4)
    assert seen == {"in_handler": False}
    assert r.n_frames == 12 and len(r.qc_frames) == 3


def test_late_memoryerror_frees_the_qc_stack_before_streaming(tmp_path, monkeypatch):
    # An OOM while writing the shifted TIFF (after the QC frames exist) must
    # not carry the in-RAM QC stack into the streaming fallback.
    import gc
    import weakref
    src = _raw(tmp_path / "raw.tif", 12, seed=4)
    refs = []
    real_means = pp._qc_block_means
    def means(*a, **k):
        out = real_means(*a, **k)
        refs.append(weakref.ref(out))
        return out
    monkeypatch.setattr(pp, "_qc_block_means", means)
    def no_room(*_a, **_k):
        raise MemoryError("no room to write")
    monkeypatch.setattr(pp.tifffile, "imwrite", no_room)
    real_stream = pp._shift_tiff_streaming
    alive = {}
    def streaming(*a, **k):
        gc.collect()
        alive["qc"] = refs[0]() is not None
        return real_stream(*a, **k)
    monkeypatch.setattr(pp, "_shift_tiff_streaming", streaming)
    r = pp.shift_tiff_to_uint16(src, tmp_path / "out.tif", qc_downsample_t=4)
    assert len(refs) == 1 and alive == {"qc": False}
    assert r.n_frames == 12 and len(r.qc_frames) == 3
