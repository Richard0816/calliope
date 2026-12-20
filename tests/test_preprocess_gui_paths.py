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
                    "n_frames": 6}
    assert pp.read_raw_paths_sidecar(res.out_dir) == [raw.resolve()]


def test_tab1_probe_needs_outputs_and_the_original(tmp_path, monkeypatch):
    tab_mod = pytest.importorskip("calliope.tabs.preprocess.tab")
    raw = _raw(tmp_path / "rec_00001.tif")
    out_dir = pp.import_offload([str(raw)], str(tmp_path / "data"),
                                qc_params=QC).out_dir

    def boom(*_a, **_k):
        raise AssertionError("the probe runs on the Tk thread; no movie reads")
    monkeypatch.setattr(pp.ri, "open_movie", boom)
    probe = tab_mod.PreprocessTab._probe_existing
    assert probe(out_dir) is not None
    assert probe(tmp_path / "nowhere") is None
    raw.unlink()                       # original gone -> Run imports afresh
    assert probe(out_dir) is None


def test_tab1_qc_keys_match_core():
    tab_mod = pytest.importorskip("calliope.tabs.preprocess.tab")
    assert set(tab_mod.PreprocessTab._qc_keys()) == set(pp._QC_KEYS)
    # Every "QC gif" knob is forwarded; a non-QC Tab 1 knob would not be.
    assert set(tab_mod.PreprocessTab._qc_keys()) == {
        s["name"] for s in tab_mod.PreprocessTab.PARAM_SPEC
        if s.get("group") == "QC gif"}
