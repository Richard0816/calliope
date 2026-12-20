"""The QC-GIF frames go into one preallocated stack (``_qc_put``), not a list
plus ``np.stack``, which held two full copies at once (about 7.9 GiB on E054
2025-10-28 00003+00004 at downsample_t=4).

* The GIF bytes match the old list + ``np.stack`` encode of the same frames,
  including blocks that cross the file boundary. The frames are block MEANS
  (``_ref``), not every-Nth samples.
* Peak traced memory is about one QC stack, not two.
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
    """Independent reference: mean of each block of ``block``
    consecutive frames (the last may be short), rounded to nearest."""
    out = []
    for s in range(0, len(whole), block):
        c = whole[s:s + block].astype(np.float64)
        out.append(np.floor(c.mean(axis=0) + 0.5))
    return np.array(out).astype(whole.dtype)


def _import(srcs, tmp_path, **qc):
    return pp.import_recording(srcs, tmp_path / "data", "rec",
                               qc_params=dict(QC, **qc))


def _whole(srcs):
    return np.concatenate([tifffile.imread(str(p)) for p in srcs])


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
def test_gif_bytes_match_np_stack(tmp_path, monkeypatch, ds):
    # 7 + 6 frames: with ds=3 or 4 a block crosses the file boundary, so the
    # order across files is part of what's checked. Values go below zero.
    srcs = [_raw(tmp_path / "rec_00001.tif", 7, 0),
            _raw(tmp_path / "rec_00002.tif", 6, 1)]
    movies = _capture_movies(monkeypatch)
    res = _import(srcs, tmp_path, downsample_t=ds)
    ref = _ref(_whole(srcs), ds)
    assert movies[0].dtype == np.int16
    np.testing.assert_array_equal(movies[0], ref)
    assert Path(res.qc_gif).read_bytes() == _old_gif(ref, tmp_path / "ref.gif")


def test_file_that_shrinks_during_the_import_is_refused(tmp_path, monkeypatch):
    src = _raw(tmp_path / "rec.tif", 6, 0)
    real, calls = pp.ri.open_movie, []

    def shrinking(path, key=""):
        calls.append(path)
        if len(calls) == 2:                    # after the header pass
            _raw(src, 4, 0)
        return real(path, key)
    monkeypatch.setattr(pp.ri, "open_movie", shrinking)
    with pytest.raises(ValueError, match="Read 4 frames, expected 6"):
        _import([src], tmp_path)
    assert pp.load_existing_preprocess(tmp_path / "data" / "rec") is None


def test_qc_put_refuses_a_frame_past_the_counted_stack():
    qc = pp._qc_put(None, 0, np.zeros((8, 10), np.uint16), 1)
    with pytest.raises(ValueError, match="change between passes"):
        pp._qc_put(qc, 1, np.zeros((8, 10), np.uint16), 1)


def test_empty_and_mismatched_frames():
    e = pp._qc_finish(None, 0, 1, (8, 10))
    assert e.shape == (0, 8, 10) and e.dtype == np.uint16
    qc = pp._qc_put(None, 0, np.zeros((8, 10), np.uint16), 2)
    with pytest.raises(ValueError):
        pp._qc_put(qc, 1, np.zeros((1, 10), np.uint16), 2)


@pytest.mark.skipif(tracemalloc.is_tracing(),
                    reason="needs its own tracemalloc session (-X tracemalloc)")
def test_peak_memory_is_one_qc_stack(tmp_path, monkeypatch):
    # 300 frames of 128x128 at stride 1: the QC stack (9.8 MB) dominates
    # everything else the import holds (one frame, a float64 sum).
    T, Y, X = 300, 128, 128
    src = _raw(tmp_path / "big.tif", T, 3, Y, X)
    stack = T * Y * X * 2
    monkeypatch.setattr(pp, "make_qc_gif", lambda *a, **k: None)
    tracemalloc.start()
    _import([src], tmp_path, downsample_t=1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # The old list + np.stack path peaks at about two stacks.
    assert peak < 1.4 * stack, f"peak {peak / stack:.2f}x the QC stack"


# --------------------------------------------------------------------------
# Lean QC GIF (2026-12-08): block means, capped frame count
# --------------------------------------------------------------------------

def test_block_size_caps_frames():
    assert pp.qc_block_size(25000, 4, 1000) == 25        # 1,000 frames
    assert pp.qc_block_size(2000, 4, 1000) == 4          # cap not reached
    assert pp.qc_block_size(25000, 4, 0) == 4            # 0 = no cap
    assert pp.qc_block_size(25001, 4, 1000) == 26        # ceil
    assert -(-25001 // 26) <= 1000


def test_brief_artefact_survives_block_averaging(tmp_path, monkeypatch):
    """A one-frame bright 'bubble' is dimmed by the block, not dropped
    (every-Nth sampling would miss it unless it fell on a kept frame)."""
    T, Y, X = 40, 8, 10
    movie = np.full((T, Y, X), 100, np.int16)
    movie[13] = 1100                                  # one frame, +1000
    src = tmp_path / "bubble.tif"
    tifffile.imwrite(str(src), movie)
    movies = _capture_movies(monkeypatch)
    _import([src], tmp_path, downsample_t=8, max_frames=0)
    qc = movies[0]
    assert qc.shape[0] == 5                           # blocks of 8
    assert qc[13 // 8].min() == 100 + 1000 // 8       # dimmed 8x, present
    assert all(qc[k].max() == 100 for k in range(5) if k != 13 // 8)
    assert np.all(movie[::8].max(axis=(1, 2)) == 100)  # old sampling: missed


def test_max_frames_reaches_the_gif_through_qc_params(tmp_path):
    srcs = [_raw(tmp_path / "rec_00001.tif", 30, 0),
            _raw(tmp_path / "rec_00002.tif", 27, 1)]
    res = _import(srcs, tmp_path, downsample_t=1, max_frames=10)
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
