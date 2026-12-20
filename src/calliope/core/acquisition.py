"""Frame rate, pixel size, channels and planes from the recording's own file.

Detection used to fall back silently to a rig-specific 15.08 Hz when the
user left Tab 3's FPS override at 0, so a 30 Hz recording ran with every
time and duration doubled (UX audit finding 3). The acquisition software
almost always records the real values, so read them from the original:

* ImageJ: ``finterval`` (s/frame) or ``fps``; pixel size from the
  X resolution tag when ``unit`` is microns.
* ScanImage: ``SI.hRoiManager.scanVolumeRate`` (falls back to
  ``scanFrameRate``), divided by ``SI.hScan2D.logAverageFactor``.
  Its pixel size (imaging field / pixels) is only ever a suggestion
  (``um_per_px_suggested``): it depends on an objective setting that is
  often wrong, so the user has to type it in.
* OME-TIFF: ``Pixels@TimeIncrement`` / ``Pixels@PhysicalSizeX``.
* NWB: the series' ``rate`` (or its timestamps) and its imaging plane's
  ``grid_spacing``. Plain HDF5 has no standard place for either.

:func:`fill_from_metadata` is the one entry point the detection paths
call; a value the user typed (non-zero) always wins.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

_MICRONS = {"micron", "microns", "um", "µm", "\\u00b5m", "μm"}


def _imagej(tf) -> dict:
    md = tf.imagej_metadata or {}
    out = {}
    fi = float(md.get("finterval", 0) or 0)
    fps = float(md.get("fps", 0) or 0)
    if fi > 0:
        out["fps"] = 1.0 / fi
    elif fps > 0:
        out["fps"] = fps
    if str(md.get("unit", "")).strip().lower() in _MICRONS:
        for key, name in (("um_per_px", "XResolution"),
                          ("um_per_px_y", "YResolution")):
            tag = tf.pages[0].tags.get(name)
            if tag is not None and tag.value[0] > 0:
                out[key] = tag.value[1] / tag.value[0]
    for key, name in (("n_channels", "channels"), ("n_planes", "slices")):
        if int(md.get(name, 1) or 1) > 1:
            out[key] = int(md[name])
    return out


def _scanimage(tf) -> dict:
    fd = (tf.scanimage_metadata or {}).get("FrameData", {}) or {}
    rate = float(fd.get("SI.hRoiManager.scanVolumeRate", 0) or 0) or \
        float(fd.get("SI.hRoiManager.scanFrameRate", 0) or 0)
    avg = float(fd.get("SI.hScan2D.logAverageFactor", 1) or 1)
    out = {"fps": rate / max(avg, 1.0)} if rate > 0 else {}
    saved = np.atleast_1d(fd.get("SI.hChannels.channelSave", 1)).size
    if saved > 1:
        out["n_channels"] = int(saved)
    if fd.get("SI.hStackManager.enable"):
        n = int(fd.get("SI.hStackManager.numSlices", 1) or 1)
        if n > 1:
            out["n_planes"] = n
    try:
        fov = np.asarray(fd["SI.hRoiManager.imagingFovUm"], float).reshape(-1, 2)
        w, h = np.ptp(fov, axis=0)
        ly, lx = tf.pages[0].shape
        if w > 0 and h > 0:
            out["um_per_px_suggested"] = (w / lx, h / ly)
    except (KeyError, TypeError, ValueError):
        pass
    return out


def _ome(tf) -> dict:
    xml = tf.ome_metadata or ""
    m = re.search(r"<Pixels\b[^>]*>", xml)
    if not m:
        return {}
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(0)))
    out = {}
    dt = float(attrs.get("TimeIncrement", 0) or 0)
    unit = attrs.get("TimeIncrementUnit", "s")
    dt *= {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6}.get(unit, 0.0)
    if dt > 0:
        out["fps"] = 1.0 / dt
    px = float(attrs.get("PhysicalSizeX", 0) or 0)
    if px > 0 and attrs.get("PhysicalSizeXUnit", "µm") in _MICRONS:
        out["um_per_px"] = px
        out["um_per_px_y"] = float(attrs.get("PhysicalSizeY", 0) or 0) or px
    for key, name in (("n_channels", "SizeC"), ("n_planes", "SizeZ")):
        if int(attrs.get(name, 1)) > 1:
            out[key] = int(attrs[name])
    return out


_TO_UM = {"meters": 1e6, "meter": 1e6, "m": 1e6, "millimeters": 1e3,
          "mm": 1e3, **{u: 1.0 for u in _MICRONS | {"micrometers"}}}


def _text(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def _nwb(path, h5_key: str = "") -> dict:
    import h5py
    from .recording_input import find_h5_key
    out = {}
    with h5py.File(str(path), "r") as f:
        series = f[find_h5_key(path, h5_key)].parent
        if "starting_time" in series:
            rate = float(series["starting_time"].attrs.get("rate", 0) or 0)
            if rate > 0:
                out["fps"] = rate
        elif "timestamps" in series:
            dt = float(np.median(np.diff(series["timestamps"][:1001])))
            if dt > 0:
                out["fps"] = 1.0 / dt
        grid = series.get("imaging_plane/grid_spacing")
        if grid is not None:
            g = np.atleast_1d(grid[()]).astype(float)
            g = g * _TO_UM.get(_text(grid.attrs.get("unit", "meters")).lower(), 0)
            if g[0] > 0:
                out["um_per_px"] = float(g[0])
                out["um_per_px_y"] = float(g[1]) if g.size > 1 else float(g[0])
    return out


def read_metadata(path, h5_key: str = "") -> dict:
    """Metadata of one recording file of any supported format; keys absent
    when not recorded. Never raises."""
    ext = Path(path).suffix.lower()
    if ext == ".nwb":
        try:
            found = _nwb(path, h5_key)
        except Exception:
            found = {}
        return ({**found, "source": f"NWB metadata of {Path(path).name}"}
                if found else {})
    return read_tiff_metadata(path) if ext in (".tif", ".tiff") else {}


def read_tiff_metadata(path) -> dict:
    """``{"fps", "um_per_px", "source"}`` from one TIFF; keys absent when
    not recorded. Never raises."""
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            for name, fn in (("ImageJ", _imagej), ("ScanImage", _scanimage),
                             ("OME", _ome)):
                try:
                    found = fn(tf)
                except Exception:
                    found = {}
                if found:
                    return {**found, "source": f"{name} metadata of "
                                               f"{Path(path).name}"}
    except Exception:
        pass
    return {}


def recording_metadata(folder) -> dict:
    """Metadata for the recording imported into ``folder``: from the original
    (listed in the sidecar, or its archived copy in the folder), else from any
    TIFF in the folder."""
    from .recording_input import read_sidecar
    folder = Path(folder)
    side = read_sidecar(folder)
    candidates = []
    for raw in map(Path, side.get("raw_paths") or []):
        candidates += [raw, folder / raw.name]
    candidates += sorted(folder.glob("*.tif*"))
    for c in candidates:
        if c.is_file():
            md = read_metadata(c, side.get("h5_key", ""))
            if md:
                return md
    return {}


def notes(md: dict) -> list[str]:
    """What the user should check in ``md``, one plain line each."""
    out = []
    if md.get("um_per_px"):
        x, y = md["um_per_px"], md.get("um_per_px_y") or md["um_per_px"]
        out.append(f"Pixel size: {x:g} x {y:g} \u00b5m ({md['source']}); edit "
                   f"it in Tab 3 if wrong.")
        if abs(x - y) > 0.01 * x:
            out.append("WARNING: pixels are not square. CalLIOPE uses the x "
                       "size for both directions, so distances along y are off.")
    elif md.get("um_per_px_suggested"):
        x, y = md["um_per_px_suggested"]
        out.append(f"Pixel size: not set. The file suggests {x:.4g} x {y:.4g} "
                   f"\u00b5m; check it against your own calibration and type it "
                   f"into Tab 3 to use it.")
    else:
        out.append("Pixel size: not in the file - enter it in Tab 3 for "
                   "distances in \u00b5m.")
    n_c, n_z = md.get("n_channels", 1), md.get("n_planes", 1)
    if n_c > 1 or n_z > 1:
        out.append(f"WARNING: the file lists {n_c} channel(s) and {n_z} "
                   f"plane(s). CalLIOPE reads one channel of one plane and "
                   f"would treat every image as the next time point. Split "
                   f"the file first.")
    return out


def fill_from_metadata(params: dict, tiff_folder, log=print) -> dict:
    """Return a copy of ``params`` with ``fps_override`` / ``um_per_pixel``
    filled from the file's metadata where the user left them at 0 (and no scope
    zoom is set for the pixel size). Logs what it used."""
    out = dict(params)
    md = recording_metadata(tiff_folder)
    if not float(out.get("fps_override", 0) or 0):
        if md.get("fps"):
            out["fps_override"] = round(float(md["fps"]), 4)
            log(f"[fps] {out['fps_override']:g} Hz from {md['source']}")
        else:
            from .calliope_settings import DEFAULT_FPS
            log(f"[fps] WARNING: no frame rate in the recording's metadata and none "
                f"set; using the {DEFAULT_FPS:g} Hz fallback. Times and "
                f"durations are wrong if your acquisition rate differs.")
    if (not float(out.get("um_per_pixel", 0) or 0)
            and not float(out.get("scope_zoom", 0) or 0)
            and md.get("um_per_px")):
        out["um_per_pixel"] = float(md["um_per_px"])
        log(f"[scale] {out['um_per_pixel']:g} µm/px from {md['source']}")
    return out
