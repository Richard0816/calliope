"""Tab 1 (import) wiring: sidecar, the existing-outputs probe, QC keys."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from calliope.core import preprocessing as pp

QC = {"downsample_t": 1, "max_size_px": 16, "playback_fps": 5,
      "clip_low": 1.0, "clip_high": 99.0}


def _raw(path: Path, T: int = 6) -> Path:
    data = np.random.default_rng(0).integers(-50, 500, (T, 8, 10)).astype(np.int16)
    tifffile.imwrite(str(path), data)
    return path


def test_import_offload_writes_sidecar(tmp_path):
    raw = _raw(tmp_path / "rec_00001.tif")
    res = pp.import_offload([str(raw)], str(tmp_path / "data"), qc_params=QC)
    side = json.loads((Path(res.out_dir) / pp.RAW_PATHS_SIDECAR).read_text())
    assert side == {"raw_paths": [str(raw.resolve())], "format": "tif",
                    "n_frames": 6,
                    "checked": {str(raw.resolve()): pp.ri.stat_of(raw)}}
    assert pp.read_raw_paths_sidecar(res.out_dir) == [raw.resolve()]


def test_tab1_probe_needs_outputs_and_the_original(tmp_path, monkeypatch):
    tab_mod = pytest.importorskip("calliope.tabs.preprocess.tab")
    raw = _raw(tmp_path / "rec_00001.tif")
    out_dir = pp.import_offload([str(raw)], str(tmp_path / "data"),
                                qc_params=QC).out_dir

    def boom(*_a, **_k):
        raise AssertionError("the probe runs on the Tk thread; no movie reads")
    monkeypatch.setattr(pp.ri, "open_movie", boom)
    (tmp_path / "other").mkdir()
    other = _raw(tmp_path / "other" / "rec_00001.tif")

    def tab(path, key=""):            # just what the probe reads from the tab
        from types import SimpleNamespace as NS
        return NS(dir_var=NS(get=lambda: str(path.parent)),
                  _selected_tiff_names=lambda: [path.name],
                  _params={"h5_key": key})
    probe = tab_mod.PreprocessTab._probe_existing
    assert probe(tab(raw), out_dir) is not None
    assert probe(tab(raw), tmp_path / "nowhere") is None
    # Same folder name, other file or other HDF5 dataset -> import again
    assert probe(tab(other), out_dir) is None
    assert probe(tab(raw, "movie"), out_dir) is None
    raw.unlink()                       # original gone -> Run imports afresh
    assert probe(tab(raw), out_dir) is None


def test_tab1_qc_keys_match_core():
    tab_mod = pytest.importorskip("calliope.tabs.preprocess.tab")
    assert set(tab_mod.PreprocessTab._qc_keys()) == set(pp._QC_KEYS)
    # Every "QC gif" knob is forwarded; a non-QC Tab 1 knob would not be.
    assert set(tab_mod.PreprocessTab._qc_keys()) == {
        s["name"] for s in tab_mod.PreprocessTab.PARAM_SPEC
        if s.get("group") == "QC gif"}


def test_tab1_probe_looks_up_the_hdf5_dataset_off_the_gui_thread(tmp_path, monkeypatch):
    import threading, time
    import h5py
    tab_mod = pytest.importorskip("calliope.tabs.preprocess.tab")
    src = tmp_path / "m.h5"
    with h5py.File(src, "w") as h:
        h["movie"] = np.zeros((6, 8, 8), np.uint16)
    out_dir = pp.import_offload([str(src)], str(tmp_path / "data"), qc_params=QC).out_dir
    real, calls = pp.ri.find_h5_key, []

    def watched(*a, **k):
        calls.append(threading.current_thread() is threading.main_thread())
        return real(*a, **k)
    monkeypatch.setattr(pp.ri, "find_h5_key", watched)
    from types import SimpleNamespace as NS
    fake = NS(dir_var=NS(get=lambda: str(tmp_path)), _selected_tiff_names=lambda: ["m.h5"],
              _params={"h5_key": ""})
    probe = tab_mod.PreprocessTab._probe_existing
    for _ in range(50):
        if probe(fake, out_dir) is not None:
            break
        time.sleep(0.05)
    assert probe(fake, out_dir) is not None
    assert calls and not any(calls)                          # never on this thread
    n = len(calls)
    probe(fake, out_dir)
    assert len(calls) == n                                   # once per selection
