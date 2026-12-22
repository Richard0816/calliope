"""preprocessing.py - import a recording: QC GIF + mean image.

Tab 1 (and the batch runner) point CalLIOPE at the original recording, a
TIFF, HDF5 or NWB movie in one or more files. One pass over its frames
writes, under ``<data_root>/<recording_name>/``:

    qc.gif                      downsampled movie for Tab 2
    mean.npy                    per-pixel time average
    _calliope_raw_paths.json    where the original is and how to read it

The pixel values are not changed and no second movie is written: Suite2p
reads the original itself (:mod:`calliope.core.recording_input`). The two
exceptions are an optional plain copy (``copy_input``, for recordings on a
network drive) and TIFFs whose frames sit behind a single page header, which
Suite2p cannot read; both land in the recording folder as
``calliope_input_NN_<name>``.

The raw-TIFF compression used by the post-detection archive also lives here.
"""

# Type-hint forward-reference shim (see pipeline_gui.py).
from __future__ import annotations

# ``dataclass`` decorator -- see the comment on ``EventDetectionParams``
# in core/utils.py for the basics.
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
# ``Callable`` is the type-hint name for "anything you can call like a
# function" -- used below for the optional progress callback.
from typing import Callable, Optional, Sequence

import numpy as np
import psutil
# ``tifffile`` is the de-facto Python library for scientific TIFFs
# (multi-page, big, OME-XML, etc). ``imread`` returns an ndarray;
# ``TiffWriter`` lets us stream one page at a time.
import tifffile
# Pillow gives us GIF encoding via ``Image.save(..., save_all=True)``.
from PIL import Image

from . import recording_input as ri
# Re-exported: callers and tests use these names from here.
from .recording_input import RAW_PATHS_SIDECAR  # noqa: F401


def _check_fits_in_ram(path: Path, copies: float) -> None:
    """Raise ``MemoryError`` up front when ``copies`` x the file size won't
    fit in available RAM. On Windows an oversized in-RAM read does not raise
    MemoryError promptly -- it spills into the page file and stalls the
    machine -- so callers check first and take their streaming path."""
    need = Path(path).stat().st_size * copies
    avail = psutil.virtual_memory().available
    if need > 0.8 * avail:
        raise MemoryError(f"{Path(path).name}: in-RAM path needs ~{need / 1e9:.1f} GB, "
                          f"{avail / 1e9:.1f} GB available")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PreprocessResult:
    """What Tab 1 produced; published on ``AppState`` for the other tabs.

    out_dir        : recording folder root. Detection reads its input files
                     from here through ``recording_input.resolve``.
    qc_gif         : path to the QC animation.
    mean_image_path: path to ``mean.npy`` (per-pixel time average).
    n_frames       : number of frames in the movie, -1 when reloaded.
    shape_yx       : (height, width) in pixels.
    raw_paths      : the original file(s), absolute. Used by the
                     post-detection archive step.
    """
    out_dir: Path
    qc_gif: Path
    mean_image_path: Path
    n_frames: int
    shape_yx: tuple
    raw_paths: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# QC block means
# ---------------------------------------------------------------------------

# Cap on QC-GIF frames. Each GIF frame is the MEAN of a block of
# consecutive movie frames: at least ``downsample_t`` of them, and more for
# long recordings so the GIF never exceeds this many frames. 1,000 frames
# at 512x512 is ~256 MB decoded, so Tab 2's scrub cache holds every frame
# and the GIF plays through in about a minute at 15 fps. Averaging (not
# every-Nth sampling) keeps a brief artefact in the GIF: dimmed by the
# block size rather than dropped. 0 or None = no cap (block =
# ``downsample_t``). GIFs written before 2026-12-08 hold every
# ``downsample_t``-th frame instead, with no cap; Tab 2 plays both.
QC_MAX_FRAMES = 1000


def qc_block_size(n_frames: int, downsample_t: int = 4,
                  max_frames: Optional[int] = QC_MAX_FRAMES) -> int:
    """Movie frames averaged into each QC-GIF frame. ``max_frames`` 0 or
    None = no cap; a negative cap is refused rather than read as "no cap"."""
    block = max(1, int(downsample_t))
    cap = int(max_frames or 0)
    if cap < 0:
        raise ValueError(f"QC max_frames must be >= 0 (0 = no cap), got {max_frames!r}")
    if cap:
        block = max(block, -(-int(n_frames) // cap))
    return block


def _qc_acc_dtype(block: int, dtype=np.uint16):
    """uint32 holds a sum of up to 65,536 uint16 frames plus the rounding
    term (65,536 x 65,535 + 32,768 < 2**32), and is faster to add into;
    bigger blocks and signed movies use 64 bits."""
    if np.dtype(dtype).kind == "i":
        return np.int64
    return np.uint32 if block <= 65536 else np.uint64


class _QcBlockMean:
    """Mean of each block of ``block`` consecutive frames, rounded to
    nearest; the last block may be short. Feed frames one at a time. Holds
    one accumulator frame plus the preallocated QC stack (``_qc_put``)."""

    def __init__(self, n_total: int, block: int) -> None:
        self.block = max(1, int(block))
        self.n = -(-int(n_total) // self.block)
        self.qc: Optional[np.ndarray] = None
        self.acc: Optional[np.ndarray] = None
        self.k = 0        # frames in the current block
        self.seen = 0     # frames fed in total

    def add(self, frame: np.ndarray) -> None:
        if self.acc is None:
            self.acc = np.zeros(frame.shape, dtype=_qc_acc_dtype(self.block, frame.dtype))
            self.dtype = frame.dtype
        elif frame.shape != self.acc.shape:
            raise ValueError(f"QC frame {self.seen} has shape {frame.shape}, "
                             f"expected {self.acc.shape}")
        self.acc += frame
        self.k += 1
        self.seen += 1
        if self.k == self.block:
            self._flush()

    def _flush(self) -> None:
        # In place: the only temporary is the frame handed to _qc_put.
        self.acc += self.k // 2
        self.acc //= self.k
        self.qc = _qc_put(self.qc, (self.seen - 1) // self.block,
                          self.acc.astype(self.dtype), self.n)
        self.acc[...] = 0
        self.k = 0

    def finish(self, shape_yx) -> np.ndarray:
        if self.k:
            self._flush()
        return _qc_finish(self.qc, self.seen, self.block, shape_yx)


def _qc_put(qc: Optional[np.ndarray], k: int, frame: np.ndarray,
            n: int) -> np.ndarray:
    """Copy ``frame`` into slot ``k`` of the (n, Y, X) QC stack.

    The stack is allocated once, at the first frame, at its final size, and
    frames are written straight into it. Collecting a list and calling
    ``np.stack`` held two full copies at once (about 7.9 GiB on a 13 GB
    recording at downsample_t=4)."""
    if qc is None:
        qc = np.empty((n, *frame.shape), dtype=frame.dtype)
    if k >= qc.shape[0]:
        raise ValueError(f"QC frame {k} but the page-count scan sized the "
                         f"stack for {qc.shape[0]}; did an input TIFF change "
                         f"between passes?")
    if frame.shape != qc.shape[1:]:
        raise ValueError(f"QC frame {k} has shape {frame.shape}, "
                         f"expected {qc.shape[1:]}")
    qc[k] = frame
    return qc


def _qc_finish(qc: Optional[np.ndarray], frames_seen: int, step: int,
               shape_yx) -> np.ndarray:
    """The filled part of the QC stack: the ``ceil(frames_seen / step)``
    slots actually written, so no uninitialized slot can reach the GIF if a
    file came out shorter than its pass-1 page count. A (0, Y, X) array when
    no frame was sampled."""
    if qc is None:
        return np.empty((0, *shape_yx), dtype=np.uint16)
    return qc[:-(-frames_seen // step)]


# ---------------------------------------------------------------------------
# Raw TIFF compression (post-detection archive)
# ---------------------------------------------------------------------------

# Suffix used for the in-progress compressed TIFF before the atomic
# rename. Easy to spot + clean up if a run was killed mid-write.
_COMPRESS_TMP_SUFFIX = ".compressing"
_PARTIAL_PREFIX = ri.PARTIAL_PREFIX

def read_raw_paths_sidecar(out_dir: Path) -> list[Path]:
    """Return the recording's raw source paths, or an empty list if missing."""
    return [Path(p) for p in ri.read_sidecar(out_dir).get("raw_paths") or []]


def series_blocker(path) -> str:
    """"more than one image series" when :func:`compress_raw_tiff`, which
    keeps only the first series, would lose frames; else ""."""
    with tifffile.TiffFile(str(path)) as tf:
        return "more than one image series" if len(tf.series) > 1 else ""


def in_place_blocker(path) -> str:
    """Why a TIFF must not be compressed in place, or "" if it may.
    :func:`compress_raw_tiff` keeps only the first series' pixels: ImageJ,
    OME and ScanImage metadata, and any further series, would be lost."""
    if series_blocker(path):
        return series_blocker(path)
    with tifffile.TiffFile(str(path)) as tf:
        for kind in ("imagej", "ome", "scanimage"):
            if getattr(tf, f"is_{kind}"):
                return {"imagej": "ImageJ", "ome": "OME",
                        "scanimage": "ScanImage"}[kind] + " metadata"
    return ""


def compress_raw_tiff(
    src: Path,
    dst: Path,
    *,
    level: int = 19,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[int, int]:
    """Rewrite a raw TIFF as Zstd-compressed (lossless) at ``dst``.

    Verifies byte-equality of the decompressed payload against the
    original array before swapping into place. If ``src == dst`` the
    swap is in-place (write tmp, verify, ``os.replace``). If they
    differ, ``src`` is left untouched and the compressed copy lands
    at ``dst``.

    Returns ``(original_bytes, compressed_bytes)``.

    Raises on any verification failure -- ``dst`` is removed and
    ``src`` is never overwritten.

    Compression: ``tifffile.imwrite`` with ``compression=('zstd',
    level)`` and ``predictor=2`` (horizontal differencing). The
    predictor encodes pixel-to-pixel differences before zstd; for
    spatially correlated fluorescence pixels this roughly doubles the
    ratio over raw-bytes zstd.
    """
    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    src = Path(src).resolve()
    dst = Path(dst).resolve()
    if not src.exists():
        raise FileNotFoundError(src)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + _COMPRESS_TMP_SUFFIX)
    # Defensive cleanup of stale tmp from a prior killed run.
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass

    original_bytes = src.stat().st_size

    try:
        _log(f"[compress] reading {src.name} (in-RAM)")
        try:
            _check_fits_in_ram(src, copies=2.5)  # data + verify read-back
            data = tifffile.imread(str(src))
        except MemoryError:
            _log("[compress] MemoryError on in-RAM read; falling back to streaming")
            return _compress_raw_tiff_streaming(
                src, dst, level=level, progress_cb=progress_cb,
            )

        # Try predictor=2 (horizontal differencing -- ~2x better ratio on
        # spatially correlated integer fluorescence) first, then fall back
        # to predictor=1 (no prefilter). zstd is lossless either way; the
        # predictor is only a pre-filter. predictor=2 RAISES on float dtypes
        # (tifffile only defines HORIZONTAL for integers) and, very rarely,
        # can round-trip wrong -- in both cases predictor=1 still gives a
        # byte-exact lossless rewrite, so we recover instead of aborting the
        # whole archive. Only if predictor=1 ALSO fails do we raise, and then
        # with a diagnostic so a genuine structural mismatch is visible.
        last_detail = ""
        ok = False
        for predictor in (2, 1):
            _log(
                f"[compress] writing {dst.name} (zstd-{level}, "
                f"predictor={predictor}, shape={tuple(data.shape)}, "
                f"dtype={data.dtype})"
            )
            try:
                # BigTIFF unconditionally -- raws over 4 GB are common and
                # the overhead on small files is negligible.
                tifffile.imwrite(
                    str(tmp),
                    data,
                    compression="zstd",
                    compressionargs={"level": int(level)},
                    predictor=predictor,
                    bigtiff=True,
                )
            except ValueError as e:
                # e.g. "cannot use PREDICTOR.HORIZONTAL with dtype('<f4')".
                last_detail = f"predictor={predictor} imwrite: {e}"
                _log(f"[compress] {last_detail}; trying next predictor")
                if tmp.exists():
                    tmp.unlink()
                continue

            _log("[compress] verifying byte-equality after decompression")
            verify = tifffile.imread(str(tmp))
            if (verify.shape == data.shape
                    and verify.dtype == data.dtype
                    and np.array_equal(verify, data)):
                # Free the verification buffer before the rename so we don't
                # hold double the RAM during the swap.
                del verify
                ok = True
                break
            last_detail = (
                f"predictor={predictor}: decompressed "
                f"shape={verify.shape} dtype={verify.dtype} != original "
                f"shape={data.shape} dtype={data.dtype}"
            )
            _log(f"[compress] verify mismatch ({last_detail}); "
                 f"trying next predictor")
            del verify
            if tmp.exists():
                tmp.unlink()

        if not ok:
            raise RuntimeError(
                f"compress_raw_tiff: verification failed for {src} "
                f"(decompressed payload does not match original). "
                f"Last attempt: {last_detail}"
            )

        compressed_bytes = tmp.stat().st_size
        os.replace(str(tmp), str(dst))
        _log(
            f"[compress] done -> {dst.name}  "
            f"{original_bytes / 1e9:.2f} GB -> "
            f"{compressed_bytes / 1e9:.2f} GB "
            f"({compressed_bytes / max(1, original_bytes) * 100:.1f}%)"
        )
        return original_bytes, compressed_bytes

    except BaseException:
        # Make best-effort to leave the original raw untouched.
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _compress_raw_tiff_streaming(
    src: Path,
    dst: Path,
    *,
    level: int,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[int, int]:
    """Page-by-page compressed rewrite for raws too large to fit in RAM.

    Two passes:
        Pass 1 -- write each page through tifffile.TiffWriter with the
                  zstd codec + predictor.
        Pass 2 -- re-open both src and dst, byte-verify each page.
    """
    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    src = Path(src).resolve()
    dst = Path(dst).resolve()
    tmp = dst.with_suffix(dst.suffix + _COMPRESS_TMP_SUFFIX)
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass

    original_bytes = src.stat().st_size

    try:
        # predictor=2 (best ratio for integer raws) then predictor=1
        # (lossless fallback for float dtypes / rare round-trip mismatches);
        # see compress_raw_tiff for the rationale.
        last_detail = ""
        ok = False
        for predictor in (2, 1):
            _log(
                f"[compress] streaming write {src.name} -> {dst.name} "
                f"(predictor={predictor})"
            )
            try:
                with ri.open_movie(src) as movie, \
                        tifffile.TiffWriter(str(tmp), bigtiff=True) as tw:
                    n_pages = movie.n_frames
                    for i, frame in enumerate(movie.frames):
                        tw.write(
                            frame,
                            contiguous=False,
                            compression="zstd",
                            compressionargs={"level": int(level)},
                            predictor=predictor,
                        )
                        if (i + 1) % 2000 == 0:
                            _log(f"[compress]   write {i + 1}/{n_pages}")
            except ValueError as e:
                last_detail = f"predictor={predictor} write: {e}"
                _log(f"[compress] {last_detail}; trying next predictor")
                if tmp.exists():
                    tmp.unlink()
                continue

            _log(f"[compress] streaming verify (page-by-page, "
                 f"predictor={predictor})")
            mismatch = None
            with ri.open_movie(src) as m_src, ri.open_movie(tmp) as m_dst:
                if m_src.n_frames != m_dst.n_frames:
                    mismatch = (f"frame count {m_src.n_frames} != "
                                f"{m_dst.n_frames}")
                else:
                    for i, (a, b) in enumerate(
                            zip(m_src.frames, m_dst.frames)):
                        if not np.array_equal(a, b):
                            mismatch = f"page {i} differs"
                            break
                        if (i + 1) % 2000 == 0:
                            _log(f"[compress]   verify {i + 1}/"
                                 f"{m_src.n_frames}")
            if mismatch is None:
                ok = True
                break
            last_detail = f"predictor={predictor}: {mismatch}"
            _log(f"[compress] verify mismatch ({last_detail}); "
                 f"trying next predictor")
            if tmp.exists():
                tmp.unlink()

        if not ok:
            raise RuntimeError(
                f"compress_raw_tiff: streaming verification failed for "
                f"{src}. Last attempt: {last_detail}"
            )

        compressed_bytes = tmp.stat().st_size
        os.replace(str(tmp), str(dst))
        _log(
            f"[compress] streaming done -> {dst.name}  "
            f"{original_bytes / 1e9:.2f} GB -> "
            f"{compressed_bytes / 1e9:.2f} GB "
            f"({compressed_bytes / max(1, original_bytes) * 100:.1f}%)"
        )
        return original_bytes, compressed_bytes

    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


# ---------------------------------------------------------------------------
# QC gif
# ---------------------------------------------------------------------------

def make_qc_gif(
    movie: np.ndarray,
    gif_path: Path,
    downsample_t: int = 4,
    max_size_px: int = 512,
    playback_fps: int = 15,
    clip_low: float = 1.0,
    clip_high: float = 99.5,
) -> None:
    """Write a compact grayscale animated GIF for visual QC.

    This is what Tab 2 plays back so the user can eyeball the
    recording for motion / drift / focus issues. We need to:
        1. Drop most frames -- a 10-minute @ 15 fps movie is 9000
           frames, way too many for a smooth GIF. Keep every
           ``downsample_t``th frame instead. (The pipelines pass
           ``downsample_t=1``: they hand in block means already, see
           ``qc_block_size``.)
        2. Auto-window: pick percentile-based clip points so the
           GIF isn't wasted on bright outliers.
        3. Down-resolution if any side is over ``max_size_px``.
        4. Pillow ``Image.save(..., save_all=True, ...)`` writes a
           multi-frame GIF in one call.
    """
    if movie.ndim != 3:
        raise ValueError(f"Expected (T, Y, X) stack, got shape {movie.shape}")

    # ``movie[::N]`` is "every Nth element along the first axis" --
    # cheapest possible time-downsample.
    frames = movie[::max(1, int(downsample_t))]
    # Percentile clip points. Computing this on the full stack would
    # flatten/partition a multi-GiB array; a strided subsample of frames
    # gives an effectively identical window at a fraction of the memory.
    stride = max(1, frames.shape[0] // 200)
    sample = frames[::stride]
    lo = float(np.percentile(sample, clip_low))
    hi = float(np.percentile(sample, clip_high))
    span = max(hi - lo, 1e-6)

    # Convert each frame to a Pillow ``Image`` and resize if too big.
    # Normalise one frame at a time rather than materialising a single
    # float32 copy of the whole stack -- a 6000-frame 512x512 movie
    # would need ~6 GiB as float32 and blow past the offload worker's
    # RAM. Per-frame keeps the working set at ~1 MB.
    pil_frames = []
    for raw in frames:
        # Vectorised normalisation: rescale ``[lo, hi]`` -> ``[0, 1]``
        # then clip outliers, per frame.
        norm = np.clip((raw.astype(np.float32) - lo) / span, 0.0, 1.0)
        f = (norm * 255.0).astype(np.uint8)
        # mode="L" is single-channel grayscale.
        im = Image.fromarray(f, mode="L")
        if max(im.size) > max_size_px:
            scale = max_size_px / max(im.size)
            new_size = (max(1, int(im.size[0] * scale)),
                        max(1, int(im.size[1] * scale)))
            # Bilinear interpolation: smoother than nearest, faster
            # than bicubic; fine for QC-quality output.
            im = im.resize(new_size, Image.BILINEAR)
        pil_frames.append(im)

    # Frame duration in ms (e.g. 15 fps -> 67 ms).
    duration_ms = max(1, int(round(1000.0 / playback_fps)))
    # ``save_all=True`` + ``append_images=...`` is Pillow's multi-
    # frame-GIF API: pass the first frame as ``self`` and the rest
    # as ``append_images``. ``loop=0`` means "loop forever";
    # ``optimize=True`` shrinks the file with a frame-diff encoding.
    pil_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

def _copy_in(src: Path, dst: Path, h5_key: str, as_is: bool) -> None:
    """Copy ``src`` to ``dst``: byte for byte, or (``as_is=False``) frame by
    frame into a TIFF with one page per frame, as uint16 / int16
    (:func:`recording_input.check_frame`). A killed copy never leaves a
    file called ``dst``."""
    tmp = dst.with_name(dst.name + ".tmp")
    if as_is:
        shutil.copyfile(src, tmp)
    else:
        with ri.open_movie(src, h5_key) as m, \
                tifffile.TiffWriter(str(tmp), bigtiff=True) as tw:
            for fr in m.frames:
                tw.write(ri.check_frame(fr, src.name),
                         contiguous=True, photometric="minisblack")
    os.replace(tmp, dst)


def import_recording(
    src_files: Sequence[str | Path],
    data_root: str | Path,
    recording_name: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    qc_params: Optional[dict] = None,
    *,
    h5_key: str = "",
    copy_input: bool = False,
) -> PreprocessResult:
    """Import one recording: check it, write mean image + QC GIF, and record
    where its file(s) are.

    ``src_files`` are read in the order given as one continuous movie and
    must share format, frame size and pixel type. ``recording_name`` defaults
    to the ``+``-joined stems. ``qc_params`` holds the QC-GIF overrides (see
    ``_QC_KEYS``). ``h5_key`` picks the movie in an HDF5 / NWB file with more
    than one. ``copy_input`` keeps a plain copy in the recording folder for
    Suite2p to read.
    """
    def log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    srcs = [Path(p).resolve() for p in src_files]
    if not srcs:
        raise ValueError("No recording selected.")
    for s in srcs:
        if not s.is_file():
            raise FileNotFoundError(s)
    # Stamped before anything is read, compared after the last read: a file
    # swapped during the import is never recorded as checked.
    stamps = {s: ri.stat_of(s) for s in srcs}
    fmt = ri.format_of(srcs[0])
    if any(ri.format_of(s) != fmt for s in srcs):
        raise ValueError("The files of one recording must all have the same "
                         "format.")
    if fmt == "h5":
        h5_key = ri.find_h5_key(srcs[0], h5_key)
        log(f"[import] movie: {h5_key}")

    # ---- Headers: same size and type, total frames ----
    heads = []
    for s in srcs:
        with ri.open_movie(s, h5_key) as m:
            heads.append((m.n_frames, m.shape_yx,
                          m.dtype.newbyteorder("="), m.readable))
        log(f"[import] {s.name}: {m.n_frames} frames, "
            f"{m.shape_yx[0]}x{m.shape_yx[1]}, {m.dtype}")
        if fmt == "h5":
            warn = ri.h5_axis_warning((m.n_frames, *m.shape_yx), s)
            if warn:
                log(f"[import] {warn}")
    if len({h[1:3] for h in heads}) > 1:
        raise ValueError("The files of one recording must have the same frame "
                         "size and pixel type: " + "; ".join(
                             f"{s.name} {h[1][0]}x{h[1][1]} {h[2]}"
                             for s, h in zip(srcs, heads)))
    total = sum(h[0] for h in heads)

    name = recording_name or "+".join(s.stem for s in srcs)
    out_dir = Path(data_root).resolve() / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Copies (asked for, or needed because Suite2p can't read it) ----
    # Only a copy this folder's earlier import made (same SHA-256) may be
    # replaced. Every destination is checked before anything is written,
    # and copies are written under a temporary name and only take their
    # real name once the whole import has succeeded.
    old_sha = ri.read_sidecar(out_dir).get("copy_sha") or {}
    dsts = [None if h[3] and not copy_input
            else out_dir / f"{ri.COPY_PREFIX}{i:02d}_{s.name}"
            for i, (s, h) in enumerate(zip(srcs, heads))]
    for dst in dsts:
        if dst is not None and dst.exists() and (
                dst in srcs or old_sha.get(dst.name) != _sha256(dst)):
            raise FileExistsError(
                f"{dst} exists and was not made by an earlier import of this "
                f"recording, so it is not replaced. Move it, or import into "
                f"another output folder.")
    for old in out_dir.glob(f"{_PARTIAL_PREFIX}*"):     # left by a crash
        old.unlink(missing_ok=True)
    files, copies, copy_sha, staged = [], [], {}, []
    try:
        return _import_rest(srcs, heads, dsts, files, copies, copy_sha,
                            staged, out_dir, fmt, h5_key, total, qc_params,
                            log, stamps)
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _import_rest(srcs, heads, dsts, files, copies, copy_sha, staged,
                 out_dir, fmt, h5_key, total, qc_params, log, stamps):
    for s, h, dst in zip(srcs, heads, dsts):
        if dst is None:
            files.append(s)
            copies.append(None)
            continue
        log(f"[import] copying {s.name}" + (
            "" if h[3] else " (Suite2p cannot read it as it is: all frames "
            "share one page header, or the pixels are 32-bit integers, which "
            "it halves; the copy has one 16-bit page per frame)"))
        tmp = out_dir / f"{_PARTIAL_PREFIX}{dst.name}"
        staged.append((tmp, dst))
        _copy_in(s, tmp, h5_key, as_is=h[3])
        files.append(tmp)
        copies.append(dst.name)
        copy_sha[dst.name] = _sha256(tmp)
        stamps[tmp] = ri.stat_of(tmp)

    # ---- One pass: range check, mean, QC block means ----
    qc_kwargs = dict(qc_params or {})
    downsample_t = max(1, int(qc_kwargs.pop("downsample_t", 4)))
    block = qc_block_size(total, downsample_t,
                          qc_kwargs.pop("max_frames", QC_MAX_FRAMES))
    qc = _QcBlockMean(total, block)
    shape = heads[0][1]
    sum_arr = np.zeros(shape, dtype=np.float64)
    lo, hi = np.inf, -np.inf
    for f in files:
        log(f"[import] reading {f.name}")
        with ri.open_movie(f, h5_key) as m:
            for frame in m.frames:
                frame = ri.check_frame(frame, f.name)
                lo, hi = min(lo, int(frame.min())), max(hi, int(frame.max()))
                sum_arr += frame
                qc.add(frame)
                if qc.seen % 2000 == 0:
                    log(f"[import]   {qc.seen}/{total} frames")
    if qc.seen != total:
        raise ValueError(f"Read {qc.seen} frames, expected {total}; did the "
                         f"file change during the import?")
    moved = [p.name for p, st in stamps.items() if ri.stat_of(p) != st]
    if moved:
        raise ValueError(f"{', '.join(moved)} changed during the import; "
                         f"import the recording again.")
    log(f"[import] {total} frames, values {lo} to {hi} (not changed)")

    mean_path = out_dir / "mean.npy"
    np.save(str(mean_path), (sum_arr / total).astype(np.float32))
    movie = qc.finish(shape)
    gif_path = out_dir / "qc.gif"
    log(f"[import] writing QC gif ({len(movie)} frames, each the mean of "
        f"{block} movie frames)")
    make_qc_gif(movie, gif_path, downsample_t=1, **qc_kwargs)

    # Last, so a failed import never leaves a folder that claims to be one.
    for tmp, dst in staged:
        os.replace(tmp, dst)
    files = [dict((t, d) for t, d in staged).get(f, f) for f in files]
    staged.clear()
    checked = {ri.ckey(out_dir, s): stamps[s] for s in srcs}
    checked.update({ri.ckey(out_dir, d): ri.stat_of(d) for d in files
                    if Path(d).parent == out_dir.resolve()})
    extra = {"format": fmt, "n_frames": total, "checked": checked}
    if h5_key:
        extra["h5_key"] = h5_key
    if any(copies):
        extra["copies"] = copies
        extra["copy_sha"] = copy_sha
        extra["required_copies"] = [c for c, h in zip(copies, heads)
                                    if c and not h[3]]
    ri.write_sidecar(out_dir, srcs, **extra)
    log(f"Done. Output -> {out_dir}")
    return PreprocessResult(
        out_dir=out_dir, qc_gif=gif_path, mean_image_path=mean_path,
        n_frames=total, shape_yx=tuple(shape), raw_paths=srcs)


def import_offload(src_strs: list[str], data_root: str, *,
                   progress_q=None, **kwargs) -> PreprocessResult:
    """Picklable :mod:`calliope.core.offload` target for Tab 1: run
    :func:`import_recording` in a child process so it can't freeze the GUI."""
    from .offload import make_progress_cb
    return import_recording(src_strs, data_root,
                            progress_cb=make_progress_cb(progress_q), **kwargs)


# ---------------------------------------------------------------------------
# Discovery helpers used by the GUI
# ---------------------------------------------------------------------------

def list_recordings(folder: str | Path, max_depth: int = 0) -> list[Path]:
    """Recording files (TIFF, HDF5, NWB) inside ``folder``, sorted by path.

    ``max_depth=N`` also searches N levels of subfolders. HDF5 / NWB files
    without a movie (analysis results, CalLIOPE's own NWB export) are left
    out."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    max_depth = max(0, int(max_depth))

    from collections import deque
    queue: deque[tuple[Path, int]] = deque([(folder, 0)])
    found: list[Path] = []
    while queue:
        cur_dir, depth = queue.popleft()
        try:
            children = list(cur_dir.iterdir())
        except OSError:
            continue
        for p in children:
            ext = p.suffix.lower()
            if ext in ri.RECORDING_EXTS and p.is_file():
                if ext in ri.H5_EXTS:
                    try:
                        if not ri.h5_movies(p):
                            continue
                    except OSError:
                        continue
                found.append(p)
            elif p.is_dir() and depth < max_depth:
                queue.append((p, depth + 1))
    return sorted(found, key=lambda p: str(p).lower())


def load_existing_preprocess(out_dir: str | Path) -> Optional[PreprocessResult]:
    """The result of an earlier import in ``out_dir`` (also from 1.0.x), or
    None without both ``qc.gif`` and ``mean.npy``. Cheap: reads no movie, and
    does not check that the original can still be found, which only detection
    needs (``recording_input.resolve`` does)."""
    out_dir = Path(out_dir)
    gif, mean_path = out_dir / "qc.gif", out_dir / "mean.npy"
    if not (gif.exists() and mean_path.exists()):
        return None
    return PreprocessResult(
        out_dir=out_dir, qc_gif=gif, mean_image_path=mean_path, n_frames=-1,
        shape_yx=tuple(np.load(str(mean_path), mmap_mode="r").shape),
        raw_paths=read_raw_paths_sidecar(out_dir))


# ---------------------------------------------------------------------------
# Headless orchestrator -- the entry point Tab 0's batch runner calls.
# ---------------------------------------------------------------------------

_QC_KEYS = ("downsample_t", "max_frames", "max_size_px", "playback_fps",
            "clip_low", "clip_high")


def _split_preprocess_params(params: dict) -> dict:
    """Pull the QC-gif overrides out of the unified params dict,
    mirroring ``PreprocessTab._start_run``.
    """
    return {k: params[k] for k in _QC_KEYS if k in params}


def run_preprocess(
    src_tiffs: Sequence[str | Path],
    data_root: str | Path,
    params: dict,
    *,
    recording_name: Optional[str] = None,
    figures_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> PreprocessResult:
    """Headless Tab 1: :func:`import_recording` with the batch runner's
    unified ``params`` dict. ``figures_dir``, if set, gets a copy of
    ``qc.gif`` for the batch report."""
    result = import_recording(
        src_tiffs, data_root, recording_name=recording_name,
        progress_cb=progress_cb, qc_params=_split_preprocess_params(params),
        h5_key=str(params.get("h5_key") or ""),
        copy_input=bool(params.get("copy_input", False)))
    if figures_dir is not None:
        figures_dir = Path(figures_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(result.qc_gif, figures_dir / result.qc_gif.name)
        except Exception as e:
            if progress_cb is not None:
                progress_cb(f"[preprocess] qc gif copy failed: {e}")
    return result
