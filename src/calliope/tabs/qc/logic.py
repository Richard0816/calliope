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
           "preview_budget_bytes"]


# -- Fast-review cache ---------------------------------------------------------


def build_preview_cache(gif_path, budget_bytes: int, stop=None, progress=None):
    """One sequential pass over a QC GIF -> frames for instant scrubbing.

    Returns ``(frames, stride, n_frames)``: ``frames`` is a list of uint8
    arrays, each the MEAN of ``stride`` consecutive GIF frames (rounded to
    nearest), kept within ``budget_bytes`` (give or take the last frame). The stride starts at 1 and doubles (merging neighbour
    pairs in place) whenever the list would exceed the budget, so the frame
    count never has to be known up front. Averaging rather than skipping
    means a brief artefact (a bubble, a jump) is dimmed, never dropped.
    GIF frame ``g`` lives in ``frames[g // stride]``. Returns ``None`` if
    ``stop`` (a ``threading.Event``) is set mid-pass.
    """
    frames: list = []
    stride, acc, k, n = 1, None, 0, 0
    with Image.open(str(gif_path)) as im:
        for n, fr in enumerate(ImageSequence.Iterator(im), 1):
            if stop is not None and stop.is_set():
                return None
            a = np.asarray(fr.convert("L"), dtype=np.uint32)
            acc = a if acc is None else acc + a
            k += 1
            if k < stride:
                continue
            frames.append(((acc + stride // 2) // stride).astype(np.uint8))
            acc, k = None, 0
            if len(frames) % 2 == 0 and len(frames) * frames[0].nbytes > budget_bytes:
                half = len(frames) // 2
                for i in range(half):       # in place: peak stays ~1x budget
                    frames[i] = ((frames[2 * i].astype(np.uint16) + frames[2 * i + 1] + 1) // 2).astype(np.uint8)
                del frames[half:]
                stride *= 2
            if progress is not None and n % 64 == 0:
                progress(n)
    if acc is not None:
        frames.append(((acc + k // 2) // k).astype(np.uint8))
    return frames, stride, n


def preview_budget_bytes(cap: int = 256 * 2**20) -> int:
    """The cache cap: ``cap``, or a quarter of available RAM if that is less."""
    try:
        import psutil
        return int(min(cap, psutil.virtual_memory().available // 4))
    except Exception:
        return cap
