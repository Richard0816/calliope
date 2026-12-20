"""Which files a recording is read from, and how.

Tab 1 / the batch runner import a recording without rewriting it: the
``_calliope_raw_paths.json`` sidecar in the recording folder names the
original file(s), and Suite2p converts those straight to its own binary.
No offset is added and no shifted TIFF is written.

* TIFF is read by Suite2p's TIFF reader.
* HDF5 and NWB are both read by Suite2p's HDF5 reader (an NWB file *is*
  HDF5; Suite2p 1.0.0.1's own NWB reader cannot run).

Folders made by CalLIOPE 1.0.x hold ``*shifted_*.tif`` files instead.
:func:`resolve` still reads those, so an old run re-detects from the same
pixels as before.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import tifffile

TIFF_EXTS = {".tif", ".tiff"}
H5_EXTS = {".h5", ".hdf5", ".nwb"}
RECORDING_EXTS = TIFF_EXTS | H5_EXTS

RAW_PATHS_SIDECAR = "_calliope_raw_paths.json"
#: Prefix of a plain copy of an original, kept in the recording folder.
COPY_PREFIX = "calliope_input_"


def format_of(path) -> str:
    """Suite2p ``input_format`` for ``path``: ``"tif"`` or ``"h5"``."""
    ext = Path(path).suffix.lower()
    if ext in TIFF_EXTS:
        return "tif"
    if ext in H5_EXTS:
        return "h5"
    raise ValueError(f"{Path(path).name}: CalLIOPE reads TIFF, HDF5 and NWB "
                     f"({', '.join(sorted(RECORDING_EXTS))}).")


# ---------------------------------------------------------------------------
# HDF5 / NWB
# ---------------------------------------------------------------------------

def h5_movies(path) -> list[str]:
    """Names of the datasets in ``path`` that could be a movie: numeric and
    (frames, height, width) with more than one frame."""
    import h5py
    found = []

    def visit(name, obj):
        if (isinstance(obj, h5py.Dataset) and obj.ndim == 3
                and obj.dtype.kind in "iuf" and obj.shape[0] > 1
                and min(obj.shape[1:]) > 1):
            found.append(name)
    with h5py.File(str(path), "r") as f:
        f.visititems(visit)
    return found


def find_h5_key(path, wanted: str = "") -> str:
    """The movie dataset of an HDF5 / NWB file. ``wanted`` if given, else the
    only candidate (for NWB, the only one under ``acquisition``)."""
    movies = h5_movies(path)
    name = Path(path).name
    if wanted:
        if wanted.strip("/") in movies:
            return wanted.strip("/")
        raise ValueError(f"{name}: no movie named {wanted!r} (frames, height, "
                         f"width). Found: {', '.join(movies) or 'none'}.")
    if Path(path).suffix.lower() == ".nwb":
        movies = [m for m in movies if m.startswith("acquisition/")] or movies
    if len(movies) == 1:
        return movies[0]
    if not movies:
        raise ValueError(
            f"{name}: no movie found. CalLIOPE needs one dataset shaped "
            f"(frames, height, width); several planes or channels in one "
            f"dataset, and movies stored in a separate file, are not read.")
    raise ValueError(f"{name}: more than one movie ({', '.join(movies)}). "
                     f"Enter the one to use under Advanced > HDF5 dataset.")


# ---------------------------------------------------------------------------
# One file, frame by frame
# ---------------------------------------------------------------------------

@dataclass
class Movie:
    n_frames: int
    shape_yx: tuple
    dtype: np.dtype
    frames: Iterator[np.ndarray]
    #: False when Suite2p would not see every frame and needs a copy with
    #: one page per frame.
    readable: bool = True
    compressed: bool = False


@contextmanager
def open_movie(path, h5_key: str = ""):
    """Yield a :class:`Movie` over ``path``, never holding the whole file."""
    path = Path(path)
    if path.suffix.lower() in H5_EXTS:
        import h5py
        with h5py.File(str(path), "r") as f:
            d = f[find_h5_key(path, h5_key)]
            step = 100
            yield Movie(d.shape[0], tuple(d.shape[1:]), d.dtype,
                        (fr for i in range(0, d.shape[0], step)
                         for fr in d[i:i + step]))
        return
    with tifffile.TiffFile(str(path)) as tf:
        if not len(tf.pages):
            raise ValueError(f"{path.name}: no frames in this TIFF.")
        page = tf.pages[0]
        s = tf.series[0] if tf.series else None
        if (len(tf.pages) == 1 and s is not None and len(s.shape) == 3
                and s.shape[0] > 1 and s.shape[-1] > 4):
            # All frames behind one page header: how ImageJ saves stacks
            # over 4 GB. Suite2p counts pages, so it would read one frame.
            data = s.asarray(out="memmap")
            yield Movie(s.shape[0], tuple(s.shape[1:]), data.dtype,
                        (np.asarray(fr) for fr in data), readable=False)
            return
        if len(page.shape) != 2:
            raise ValueError(f"{path.name}: frames are {page.shape}, expected "
                             f"one grey value per pixel (height, width).")
        yield Movie(len(tf.pages), tuple(page.shape), np.dtype(page.dtype),
                    (p.asarray() for p in tf.pages),
                    compressed=int(page.compression) != 1)


def stored_dtype(dtype) -> np.dtype:
    """16-bit type that holds ``dtype``'s values: uint16 stays, the rest must
    fit int16 (see :func:`check_frame`)."""
    return np.dtype(np.uint16 if np.dtype(dtype) == np.uint16 else np.int16)


def check_frame(frame: np.ndarray, name: str) -> np.ndarray:
    """``frame`` as uint16 / int16, refusing values Suite2p would cut off.

    Suite2p stores int16 (it halves uint16 first). Values outside that range
    would wrap, and decimals would lose their fraction, without any message.
    """
    if frame.dtype.newbyteorder("=") in (np.dtype(np.uint16), np.dtype(np.int16),
                                         np.dtype(np.uint8), np.dtype(np.int8)):
        return frame.astype(stored_dtype(frame.dtype.newbyteorder("=")), copy=False)
    if not (np.isfinite(frame).all() and frame.min() >= -32768
            and frame.max() <= 32767 and (frame == np.rint(frame)).all()):
        raise ValueError(
            f"{name}: {frame.dtype} values that don't fit 16-bit whole numbers "
            f"(range {frame.min():g} to {frame.max():g}). Suite2p would cut "
            f"them off or drop the decimals. Save the movie as 16-bit and "
            f"import that.")
    return frame.astype(np.int16)


# ---------------------------------------------------------------------------
# The recording folder's input
# ---------------------------------------------------------------------------

@dataclass
class RecordingInput:
    files: list
    fmt: str = "tif"
    h5_key: str = ""
    #: Frames counted at import, 0 when unknown (folders from 1.0.x).
    n_frames: int = 0
    #: True when these are the shifted TIFFs of a 1.0.x run.
    shifted: bool = False

    def suite2p_db(self) -> dict:
        """The Suite2p ``db`` entries that make it read exactly these files,
        in this order."""
        db = {"file_list": [str(p) for p in self.files],
              "input_format": self.fmt}
        if self.fmt == "h5":
            db["h5py_key"] = self.h5_key
        else:
            # Suite2p picks its TIFF reader from the first file only, and the
            # faster one cannot open compressed files.
            db["force_sktiff"] = any(_compressed(p) for p in self.files)
        return db

    def frame_shape(self) -> Optional[tuple]:
        with open_movie(self.files[0], self.h5_key) as m:
            return m.shape_yx


def _compressed(path) -> bool:
    with tifffile.TiffFile(str(path)) as tf:
        return int(tf.pages[0].compression) != 1


def read_sidecar(folder) -> dict:
    try:
        d = json.loads((Path(folder) / RAW_PATHS_SIDECAR).read_text())
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def write_sidecar(folder, raw_paths, **extra) -> Path:
    """Record the recording's originals (absolute paths). An import also
    stores ``format``, ``h5_key``, ``n_frames`` and, when copies were made,
    ``copies`` (file names inside ``folder``)."""
    p = Path(folder) / RAW_PATHS_SIDECAR
    p.write_text(json.dumps(
        {"raw_paths": [str(Path(r).resolve()) for r in raw_paths], **extra},
        indent=2))
    return p


def is_shifted(path) -> bool:
    p = Path(path)
    return p.suffix.lower() in TIFF_EXTS and "shifted_" in p.name


def _tiffs(folder) -> list:
    from natsort import natsorted
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return natsorted((p for p in folder.iterdir()
                      if p.is_file() and p.suffix.lower() in TIFF_EXTS), key=str)


def resolve(folder) -> RecordingInput:
    """The files Suite2p should read for recording ``folder``.

    Raises ``FileNotFoundError`` naming any original that cannot be found at
    its path or (archived) inside ``folder``.
    """
    folder = Path(folder).resolve()
    side = read_sidecar(folder)
    imported = "format" in side
    if not imported:
        shifted = [p for p in _tiffs(folder) if is_shifted(p)]
        if shifted:
            return RecordingInput(shifted, shifted=True)
    raws = [Path(r) for r in side.get("raw_paths") or []]
    if not raws:
        tiffs = _tiffs(folder)
        if not tiffs:
            raise FileNotFoundError(f"No recording found in {folder}.")
        return RecordingInput(tiffs)
    copies = side.get("copies") or [None] * len(raws)
    files, missing = [], []
    for raw, copy in zip(raws, copies):
        for c in ([folder / copy] if copy else []) + [raw, folder / raw.name]:
            if c.is_file():
                files.append(c)
                break
        else:
            missing.append(str(raw))
    if missing:
        raise FileNotFoundError(
            "The original recording is needed to run detection and was not "
            "found: " + ", ".join(missing) + ". Reconnect its drive, or "
            "import the recording again in Tab 1.")
    fmt = side.get("format") or format_of(files[0])
    return RecordingInput(files, fmt, side.get("h5_key", ""),
                          int(side.get("n_frames") or 0))
