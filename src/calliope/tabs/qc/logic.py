"""Logic + calculations for the QC Preview tab.

Re-export shim
--------------
The QC tab itself is mostly a GIF viewer + a few overlay buttons; it
just needs the ``PreprocessResult`` type for type hints (each tab
subscribes to ``state.set_result`` and receives one of these) and
``load_existing_preprocess`` for the "Reload from folder" button.
The actual GIF / mean-image building lives in
``calliope.core.preprocessing``.

See the docstring on ``calliope.tabs.preprocess.logic`` for the full
explanation of the shim pattern.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageSequence

from ...core.preprocessing import PreprocessResult, load_existing_preprocess

__all__ = ["PreprocessResult", "load_existing_preprocess", "build_preview_cache",
           "preview_budget_bytes", "gif_frame_count", "frame_units",
           "GifTruncatedError"]


# -- Fast-review cache ---------------------------------------------------------


class GifTruncatedError(ValueError):
    """The GIF file stops before its last frame."""


def gif_frame_count(gif_path) -> int:
    """Frame count of a complete GIF; ``GifTruncatedError`` if it is cut short.

    Pillow reports a file cut between two frames as a clean end, so a
    missing end-of-file marker (``;``) counts as truncated too.
    """
    with open(str(gif_path), "rb") as f:
        f.seek(0, 2)
        if f.tell() == 0:
            raise GifTruncatedError("the file is empty")
        f.seek(-1, 2)
        if f.read(1) != b";":
            raise GifTruncatedError("the file has no end marker")
    try:
        with Image.open(str(gif_path)) as im:
            return im.n_frames
    except Exception as e:  # noqa: BLE001 - any parse failure = unreadable tail
        raise GifTruncatedError(str(e)) from e


def frame_units(durations) -> np.ndarray:
    """Display ticks each GIF frame stands for.

    Pillow merges identical consecutive frames into one frame with the
    summed duration, so a frame lasting ``k`` times the shortest duration
    stands for ``k`` frames. Missing/zero durations count as one.
    """
    positive = [d for d in durations if d > 0]
    base = min(positive) if positive else 1
    return np.array([max(1, round(d / base)) if d > 0 else 1 for d in durations],
                    dtype=np.int64)


def build_preview_cache(gif_path, budget_bytes: int, stop=None, progress=None):
    """One sequential pass over a QC GIF -> frames for instant scrubbing.

    Returns ``(frames, stride, n_ticks, offsets)``. ``frames`` is a list of
    uint8 arrays, each the duration-weighted MEAN (weights in multiples of
    the first frame's duration) of ``stride`` consecutive
    GIF frames (rounded to nearest), kept within ``budget_bytes`` (give or
    take the last frame). The stride starts at 1 and doubles (merging
    neighbour pairs in place) whenever the list would exceed the budget, so
    the frame count never has to be known up front. Averaging rather than
    skipping means a brief artefact (a bubble, a jump) is dimmed, never
    dropped.

    The viewer counts display ticks, not GIF frames (see ``frame_units``):
    GIF frame ``g`` covers ticks ``offsets[g]`` to ``offsets[g + 1] - 1``
    and lives in ``frames[g // stride]``; ``n_ticks == offsets[-1]``.
    Returns ``None`` if ``stop`` (a ``threading.Event``) is set mid-pass;
    raises ``GifTruncatedError`` if the file is cut short.
    """
    frames: list = []
    weights: list = []
    durations: list = []
    stride, acc, w, k, n, d0 = 1, None, 0, 0, 0, 0
    with Image.open(str(gif_path)) as im:
        for n, fr in enumerate(ImageSequence.Iterator(im), 1):
            if stop is not None and stop.is_set():
                return None
            d = int(fr.info.get("duration") or 0)
            durations.append(d)
            d0 = d0 or d
            wt = max(1, round(d / d0)) if d > 0 else 1   # usually 1: no multiply
            a = np.asarray(fr.convert("L"), dtype=np.uint32)
            if wt != 1:
                a *= wt
            acc = a if acc is None else acc + a
            w += wt
            k += 1
            if k < stride:
                continue
            frames.append(((acc + w // 2) // w).astype(np.uint8))
            weights.append(w)
            acc, w, k = None, 0, 0
            if len(frames) % 2 == 0 and len(frames) * frames[0].nbytes > budget_bytes:
                half = len(frames) // 2
                for i in range(half):       # in place: peak stays ~1x budget
                    w0, w1 = weights[2 * i], weights[2 * i + 1]
                    frames[i] = ((frames[2 * i].astype(np.uint64) * w0
                                  + frames[2 * i + 1].astype(np.uint64) * w1
                                  + (w0 + w1) // 2) // (w0 + w1)).astype(np.uint8)
                    weights[i] = w0 + w1
                del frames[half:], weights[half:]
                stride *= 2
            if progress is not None and n % 64 == 0:
                progress(n)
    if acc is not None:
        frames.append(((acc + w // 2) // w).astype(np.uint8))
    total = gif_frame_count(gif_path)
    if total != n:
        raise GifTruncatedError(f"frame {n + 1} of {total} could not be read")
    offsets = np.concatenate(([0], np.cumsum(frame_units(durations))))
    return frames, stride, int(offsets[-1]), offsets


def preview_budget_bytes(cap: int = 256 * 2**20) -> int:
    """The cache cap: ``cap``, or a quarter of available RAM if that is less."""
    try:
        import psutil
        return int(min(cap, psutil.virtual_memory().available // 4))
    except Exception:
        return cap
