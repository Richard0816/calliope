"""Tab 1 imports a recording without rewriting it.

"What Suite2p reads" is checked with Suite2p's own converters on every frame,
from the ``db`` entries CalLIOPE gives it (``recording_input.resolve``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from calliope.core import preprocessing as pp
from calliope.core import recording_input as ri
from calliope.core import utils

QC = {"max_size_px": 16, "playback_fps": 5}
RNG = np.random.default_rng(0)
U16 = RNG.integers(0, 65536, (37, 24, 26), dtype=np.uint16)     # > 32767 too
I16 = (U16.astype(np.int32) - 32768).astype(np.int16)           # negatives


def tif(path, a, **k):
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), a, photometric="minisblack", **k)
    return path


def suite2p_reads(folder, tmp) -> np.ndarray:
    """Every frame Suite2p writes to its binary for recording ``folder``."""
    io = pytest.importorskip("suite2p.io")
    tmp = Path(tmp) / "conv"
    tmp.mkdir(exist_ok=True)
    db = {"data_path": [str(folder)], "batch_size": 10, "nplanes": 1,
          "nchannels": 1, "functional_chan": 1, "force_sktiff": False,
          "db_path": str(tmp / "db.npy"), "settings_path": str(tmp / "s.npy"),
          **ri.resolve(folder).suite2p_db()}
    db["file_list"], db["first_files"] = io.get_file_list(db)
    fn = io.tiff_to_binary if db["input_format"] == "tif" else io.h5py_to_binary
    with open(tmp / "b.bin", "wb") as f:
        out = fn([db], {"run": {"do_registration": True}}, [f], None)[0]
    return np.fromfile(tmp / "b.bin", np.int16).reshape(-1, out["Ly"], out["Lx"])


def imp(tmp, files, **k):
    return pp.import_recording(files, tmp / "data", "rec", qc_params=QC, **k)


# -- same input as before ---------------------------------------------------

def old_folder(tmp, *movies) -> Path:
    """A 1.0.x recording folder: offset added so min >= 0, uint16 TIFFs."""
    off = max(0, -min(int(m.min()) for m in movies))
    rec = tmp / "old"
    for i, m in enumerate(movies):
        tif(rec / f"{i:02d}_shifted_m{i}.tif", (m.astype(np.int32) + off).astype(np.uint16))
    (rec / ri.RAW_PATHS_SIDECAR).write_text(json.dumps({"raw_paths": ["gone.tif"]}))
    return rec


def test_every_frame_matches_the_old_import_without_offset(tmp_path):
    res = imp(tmp_path, [tif(tmp_path / "a.tif", U16)])
    new = suite2p_reads(res.out_dir, tmp_path)
    np.testing.assert_array_equal(new, suite2p_reads(old_folder(tmp_path, U16), tmp_path))
    np.testing.assert_array_equal(new, U16 // 2)
    assert new.max() > 32000                       # values above 32767 did not wrap
    np.testing.assert_allclose(np.load(res.mean_image_path), U16.mean(0), rtol=1e-6)
    assert not [p for p in res.out_dir.iterdir() if p.suffix == ".tif"]


def test_old_folder_still_reads_its_shifted_files(tmp_path):
    rec = old_folder(tmp_path, U16[:20], U16[20:])
    src = ri.resolve(rec)
    assert src.shifted and [p.name[:2] for p in src.files] == ["00", "01"]
    np.testing.assert_array_equal(suite2p_reads(rec, tmp_path), U16 // 2)
    # an archived raw next to them is not read as extra frames
    tif(rec / "m0.tif", U16[:20])
    assert len(suite2p_reads(rec, tmp_path)) == 37


def test_archived_old_folder_reads_the_original(tmp_path):
    rec = old_folder(tmp_path, U16)
    for p in rec.glob("*shifted_*"):
        p.unlink()
    tif(rec / "gone.tif", U16, compression="zstd")
    np.testing.assert_array_equal(suite2p_reads(rec, tmp_path), U16 // 2)


# -- negative values, halving and dF/F --------------------------------------

def _trace(baseline, seed=1):
    t = np.arange(3000)
    f = baseline + 400 * np.exp(-((t % 600) - 300.) ** 2 / 800)
    return f + np.random.default_rng(seed).normal(0, 30, t.size)


@pytest.mark.parametrize("baseline", [2000, 100, 20, 0, -50])
def test_halving_keeps_dff_also_near_zero_baseline(baseline):
    """Suite2p halves uint16 and drops the odd bit. A trace is the mean of an
    ROI's pixels; dF/F from halved pixels must match dF/F from full ones."""
    rng = np.random.default_rng(2)
    px = np.rint(_trace(baseline)[:, None] + rng.normal(0, 30, (3000, 60))).astype(np.int32)
    full, half = px.mean(1), (px // 2).mean(1)
    for fn in (lambda f: utils.first_n_min_df_over_f_1d(f, baseline_min=1, fps=15),
               lambda f: utils.robust_df_over_f_1d(f, win_sec=45, fps=15)):
        a, b = fn(full), fn(half)
        assert np.isfinite(b).all()
        # rounding moves F by 1 count at most, against the dF/F denominator
        scale = np.ptp(full) / np.ptp(a)
        assert np.abs(a - b).max() <= 2.0 / scale + 0.02 * np.abs(a).max()


def test_offset_changed_dff_and_no_longer_does():
    """The old offset sat in the denominator; without it dF/F is that of the
    recorded values, and it stays finite at a negative baseline."""
    f = _trace(200)
    ref = utils.first_n_min_df_over_f_1d(f, baseline_min=1, fps=15)
    with_offset = utils.first_n_min_df_over_f_1d(f + 1000, baseline_min=1, fps=15)
    assert with_offset.max() < 0.3 * ref.max()
    assert np.corrcoef(ref, with_offset)[0, 1] > 0.9999


def test_negative_values_reach_suite2p_unchanged(tmp_path):
    res = imp(tmp_path, [tif(tmp_path / "n.tif", I16)])
    np.testing.assert_array_equal(suite2p_reads(res.out_dir, tmp_path), I16)
    np.testing.assert_allclose(np.load(res.mean_image_path), I16.mean(0), rtol=1e-5, atol=1e-2)


# -- formats and layouts ----------------------------------------------------

@pytest.mark.parametrize("kw", [{}, {"compression": "zstd"}, {"imagej": True},
                                {"byteorder": ">"}, {"bigtiff": True}])
def test_tiff_kinds(tmp_path, kw):
    res = imp(tmp_path, [tif(tmp_path / "a.tif", U16, **kw)])
    np.testing.assert_array_equal(suite2p_reads(res.out_dir, tmp_path), U16 // 2)


def test_two_files_keep_their_order_also_when_mixed_compression(tmp_path):
    z = tif(tmp_path / "z_1.tif", U16[:20])
    a = tif(tmp_path / "a_2.tif", U16[20:], compression="zstd")
    res = imp(tmp_path, [z, a])
    assert res.n_frames == 37
    np.testing.assert_array_equal(suite2p_reads(res.out_dir, tmp_path), U16 // 2)


def one_header(path, a):
    with tifffile.TiffWriter(str(path), imagej=True) as t:
        t.write(a, truncate=True, photometric="minisblack")
    return path


def test_single_header_stack_gets_a_readable_copy(tmp_path):
    """Suite2p counts pages: it would read 1 of these 37 frames."""
    src = one_header(tmp_path / "big.tif", U16)
    before = src.read_bytes()
    res = imp(tmp_path, [src])
    assert (res.out_dir / "calliope_input_00_big.tif").is_file()
    np.testing.assert_array_equal(suite2p_reads(res.out_dir, tmp_path), U16 // 2)
    assert src.read_bytes() == before
    # the archive's streaming rewrite keeps every frame too
    pp._compress_raw_tiff_streaming(src, tmp_path / "c.tif", level=1)
    assert len(tifffile.TiffFile(tmp_path / "c.tif").pages) == 37


def test_copy_input(tmp_path):
    src = tif(tmp_path / "net" / "a.tif", U16)
    res = imp(tmp_path, [src], copy_input=True)
    assert ri.resolve(res.out_dir).files == [res.out_dir / "calliope_input_00_a.tif"]
    assert res.raw_paths == [src]
    # copy dropped later: back to the original
    (res.out_dir / "calliope_input_00_a.tif").unlink()
    assert ri.resolve(res.out_dir).files == [src]


def h5(path, **sets):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        for k, v in sets.items():
            f[k.replace("__", "/")] = v
    return path


def test_hdf5(tmp_path):
    res = imp(tmp_path, [h5(tmp_path / "a.h5", raw__movie=U16, dff=np.zeros((5, 9)))])
    assert ri.resolve(res.out_dir).h5_key == "raw/movie"
    np.testing.assert_array_equal(suite2p_reads(res.out_dir, tmp_path), U16 // 2)


def test_hdf5_movie_must_be_unambiguous(tmp_path):
    two = h5(tmp_path / "two.h5", a=U16, b=U16)
    with pytest.raises(ValueError, match="more than one movie"):
        imp(tmp_path, [two])
    assert ri.resolve(imp(tmp_path, [two], h5_key="/b").out_dir).h5_key == "b"
    with pytest.raises(ValueError, match="no movie named"):
        imp(tmp_path, [two], h5_key="c")
    none = h5(tmp_path / "none.h5", traces=np.zeros((5, 9)), planes=np.zeros((5, 2, 8, 8)))
    with pytest.raises(ValueError, match="no movie found"):
        imp(tmp_path, [none])
    assert pp.list_recordings(tmp_path) == [two]


def test_nwb(tmp_path):
    pynwb = pytest.importorskip("pynwb")
    import datetime
    from pynwb.ophys import OpticalChannel, TwoPhotonSeries
    from calliope.core import acquisition
    nwb = pynwb.NWBFile("x", "y", datetime.datetime.now(datetime.timezone.utc))
    plane = nwb.create_imaging_plane(
        name="p", optical_channel=OpticalChannel("c", "d", 520.), description="d",
        device=nwb.create_device("d"), excitation_lambda=920., indicator="G",
        location="l", imaging_rate=15., grid_spacing=[2.0, 2.5],
        grid_spacing_unit="micrometers")
    nwb.add_acquisition(TwoPhotonSeries(name="Movie", data=U16, imaging_plane=plane,
                                        rate=12.5, unit="n"))
    with pynwb.NWBHDF5IO(str(tmp_path / "a.nwb"), "w") as io:
        io.write(nwb)
    res = imp(tmp_path, [tmp_path / "a.nwb"])
    np.testing.assert_array_equal(suite2p_reads(res.out_dir, tmp_path), U16 // 2)
    md = acquisition.recording_metadata(res.out_dir)
    assert (md["fps"], md["um_per_px"], md["um_per_px_y"]) == (12.5, 2.0, 2.5)
    assert any("not square" in n for n in acquisition.notes(md))


# -- refusals ---------------------------------------------------------------

def test_values_that_do_not_fit_are_refused(tmp_path):
    ok = imp(tmp_path, [tif(tmp_path / "ok.tif", I16.astype(np.int32))])
    assert ok.n_frames == 37
    for name, a in (("big", U16.astype(np.int32)), ("dec", I16.astype(np.float32) + .5),
                    ("nan", np.full((3, 8, 8), np.nan, np.float32))):
        rec = tmp_path / "data" / name
        with pytest.raises(ValueError, match="16-bit"):
            pp.import_recording([tif(tmp_path / f"{name}.tif", a)], tmp_path / "data",
                                name, qc_params=QC)
        assert pp.load_existing_preprocess(rec) is None


def test_files_of_one_recording_must_match(tmp_path):
    a = tif(tmp_path / "a.tif", U16)
    for other in (tif(tmp_path / "b.tif", U16[:, :20]), tif(tmp_path / "c.tif", I16)):
        with pytest.raises(ValueError, match="same frame size and pixel type"):
            imp(tmp_path, [a, other])
    with pytest.raises(ValueError, match="same format"):
        imp(tmp_path, [a, tmp_path / "a.tif", h5(tmp_path / "a.h5", m=U16)])


def test_missing_original_is_named(tmp_path):
    src = tif(tmp_path / "a.tif", U16)
    res = imp(tmp_path, [src])
    src.unlink()
    with pytest.raises(FileNotFoundError, match="a.tif"):
        ri.resolve(res.out_dir)
    assert pp.load_existing_preprocess(res.out_dir) is not None    # viewing works


def test_detection_stops_when_suite2p_reads_another_frame_count(tmp_path, monkeypatch):
    sp = pytest.importorskip("calliope.core.suite2p_pipeline")
    res = imp(tmp_path, [tif(tmp_path / "a.tif", U16)])

    def fake(db, settings):
        assert db["file_list"] == [str(tmp_path / "a.tif")]
        p = Path(db["save_path0"]) / "suite2p" / "plane0"
        p.mkdir(parents=True)
        (p / "data.bin").write_bytes(b"x")
    monkeypatch.setattr(sp, "_invoke_run_s2p", fake)
    monkeypatch.setattr(sp.utils, "load_plane_view", lambda p: {"nframes": 1})
    cfg = sp.Suite2pPipelineConfig(tiff_folder=str(res.out_dir),
                                   save_folder=str(tmp_path / "det"), verbose=False)
    with pytest.raises(RuntimeError, match="read 1 frames but the import counted 37"):
        sp._get_or_create_shared_registration(cfg, {}, {})
    assert not (tmp_path / "det" / "_shared_reg").exists()


# -- clean-up never deletes an original -------------------------------------

def test_cleanup_keeps_originals_and_drops_copies(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    from calliope.tabs.batch.logic import prune_scratch_tree
    rec = tmp_path / "data" / "rec"
    src = tif(rec / "shifted_mine.tif", U16)        # an original with that name
    res = imp(tmp_path, [src], copy_input=True)
    copy = rec / "calliope_input_00_shifted_mine.tif"
    prune_scratch_tree(rec, keep_shifted=False)
    assert src.is_file() and not copy.exists()
    copy.write_bytes(b"x")
    archive_recording_post_detection(rec, raw_paths=res.raw_paths, level=1,
                                     delete_final_bin=False)
    assert src.is_file() and not copy.exists()
    np.testing.assert_array_equal(tifffile.imread(src), U16)


def test_archive_leaves_hdf5_original_and_still_cleans_up(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    src = h5(tmp_path / "a.h5", m=U16)
    res = imp(tmp_path, [src], copy_input=True)
    out = archive_recording_post_detection(res.out_dir, raw_paths=res.raw_paths,
                                           delete_external_raw=True)
    assert src.is_file() and out["compressed"] == 0
    assert not list(res.out_dir.glob("calliope_input_*"))


def test_archive_refuses_originals_with_the_same_name(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    a, b = (tif(tmp_path / d / "Image_001.tif", m) for d, m in
            (("a", U16[:20]), ("b", U16[20:])))
    res = imp(tmp_path, [a, b])
    np.testing.assert_array_equal(suite2p_reads(res.out_dir, tmp_path), U16 // 2)
    out = archive_recording_post_detection(res.out_dir, raw_paths=res.raw_paths,
                                           delete_external_raw=True)
    assert out["compressed"] == 0 and a.is_file() and b.is_file()


# -- review 14 --------------------------------------------------------------

def test_int32_tiff_reaches_suite2p_unhalved(tmp_path):
    # Suite2p halves int32 TIFFs, so the import reads them from a checked copy.
    res = imp(tmp_path, [tif(tmp_path / "a.tif", I16.astype(np.int32))])
    assert ri.read_sidecar(res.out_dir)["copies"]
    np.testing.assert_array_equal(suite2p_reads(res.out_dir, tmp_path), I16)


def test_every_tiff_page_must_match_the_first(tmp_path):
    for i, odd in enumerate((np.zeros((1, 26), np.uint16), np.zeros((24, 26), np.int16))):
        p = tmp_path / f"odd{i}.tif"
        with tifffile.TiffWriter(str(p)) as tw:
            tw.write(U16[0], photometric="minisblack")
            tw.write(odd, photometric="minisblack")
        with pytest.raises(ValueError, match="page 2"):
            imp(tmp_path, [p])


def test_hdf5_with_time_last_is_flagged(tmp_path):
    msgs = []
    pp.import_recording([h5(tmp_path / "t.h5", m=np.moveaxis(U16, 0, 2)[:20, :22])],
                        tmp_path / "data", "t", qc_params=QC, progress_cb=msgs.append)
    assert any("WARNING" in m and "last axis" in m for m in msgs)
    msgs.clear()
    pp.import_recording([h5(tmp_path / "ok.h5", m=U16)], tmp_path / "data", "ok",
                        qc_params=QC, progress_cb=msgs.append)
    assert not any("WARNING" in m for m in msgs)


def test_same_input(tmp_path):
    a, b = tif(tmp_path / "a.tif", U16[:20]), tif(tmp_path / "b.tif", U16[20:])
    res = imp(tmp_path, [a, b])
    assert ri.same_input(res.out_dir, [a, b])
    assert not ri.same_input(res.out_dir, [b, a])
    assert not ri.same_input(res.out_dir, [a])
    two = h5(tmp_path / "two.h5", x=U16, y=U16)
    res = imp(tmp_path, [two], h5_key="x")
    assert ri.same_input(res.out_dir, [two], "/x")
    assert not ri.same_input(res.out_dir, [two], "y")


def test_registration_cache_is_not_reused_after_another_import(tmp_path, monkeypatch):
    sp = pytest.importorskip("calliope.core.suite2p_pipeline")
    runs = []

    def fake(db, settings):
        runs.append(db["file_list"])
        p = Path(db["save_path0"]) / "suite2p" / "plane0"
        p.mkdir(parents=True)
        (p / "data.bin").write_bytes(b"x")
        np.save(p / "ops.npy", {})
    monkeypatch.setattr(sp, "_invoke_run_s2p", fake)
    monkeypatch.setattr(sp.utils, "load_plane_view", lambda p: {"nframes": 37})
    a, b = tif(tmp_path / "a.tif", U16), tif(tmp_path / "b.tif", U16[::-1])
    res = imp(tmp_path, [a])
    cfg = sp.Suite2pPipelineConfig(tiff_folder=str(res.out_dir),
                                   save_folder=str(tmp_path / "det"), verbose=False)
    for _ in range(2):
        sp._get_or_create_shared_registration(cfg, {}, {})
    assert runs == [[str(a)]]                       # second call reused it
    imp(tmp_path, [b])                              # same folder, same length
    sp._get_or_create_shared_registration(cfg, {}, {})
    assert runs == [[str(a)], [str(b)]]


def test_archive_never_replaces_another_file_with_the_same_name(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    src = tif(tmp_path / "ext" / "movie.tif", U16)
    res = imp(tmp_path, [src])
    other = tif(res.out_dir / "movie.tif", I16)                 # a different file
    before = other.read_bytes()
    out = archive_recording_post_detection(res.out_dir, raw_paths=res.raw_paths,
                                           delete_external_raw=True)
    assert out["compressed"] == 0 and src.is_file()
    assert other.read_bytes() == before


def test_copy_never_replaces_a_file_it_did_not_make(tmp_path):
    src = tif(tmp_path / "m.tif", U16)
    imp(tmp_path, [src], copy_input=True)
    imp(tmp_path, [src], copy_input=True)               # its own copy: replaced
    mine = tmp_path / "data" / "rec" / "calliope_input_00_m.tif"
    ri.write_sidecar(mine.parent, [src])                # forget that it made it
    before = mine.read_bytes()
    with pytest.raises(FileExistsError):
        imp(tmp_path, [src], copy_input=True)
    assert mine.read_bytes() == before


def test_batch_mirror_never_replaces_an_original(tmp_path):
    from calliope.tabs.batch.logic import mirror_sync_pass, synchronous_final_sweep
    scratch, final = tmp_path / "scratch", tmp_path / "final"
    orig = tif(final / "rec" / "m.tif", U16)
    ri.write_sidecar(final / "rec", [orig])
    tif(scratch / "rec" / "m.tif", U16[:3])                     # other size
    before = orig.read_bytes()
    mirror_sync_pass(scratch, final, {}, {}, stability_window_s=-1)
    synchronous_final_sweep(scratch, final, {})
    assert orig.read_bytes() == before


def _meta_tiffs(d):
    """The cases of work/meta_check.py: ImageJ, OME, ScanImage, two series."""
    d.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(d / "imagej.tif", U16, imagej=True, resolution=(1 / 2.4, 1 / 2.4),
                     metadata={"unit": "um", "finterval": 1 / 15, "axes": "TYX"})
    tifffile.imwrite(d / "ome.ome.tif", U16, ome=True,
                     metadata={"axes": "TYX", "PhysicalSizeX": 2.4})
    tifffile.imwrite(d / "si.tif", U16, software="SI.VERSION_MAJOR = 2020",
                     description="frameNumbers = 1\nSI.hRoiManager.scanZoomFactor = 2.5")
    with tifffile.TiffWriter(d / "two.tif") as tw:
        tw.write(U16, photometric="minisblack")
        tw.write(U16[0, :8, :8], photometric="minisblack")
    return sorted(d.iterdir())


def test_in_place_compression_skips_files_with_metadata_or_series(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    files = _meta_tiffs(tmp_path / "data" / "rec")
    assert all(pp.in_place_blocker(f) for f in files)
    plain = tif(tmp_path / "data" / "rec" / "plain.tif", U16)
    assert not pp.in_place_blocker(plain)
    for f in files + [plain]:              # each an original inside the folder
        before = f.read_bytes()
        out = archive_recording_post_detection(f.parent, raw_paths=[f], level=1)
        if f == plain:                         # no metadata: compressed in place
            assert out["compressed"] == 1 and not out["skipped_in_place"]
            np.testing.assert_array_equal(tifffile.imread(f), U16)
        else:
            assert out["compressed"] == 0 and f.read_bytes() == before
            assert out["skipped_in_place"] == [f"{f.name} ({pp.in_place_blocker(f)})"]


def test_compression_to_a_new_file_is_unchanged(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    src = _meta_tiffs(tmp_path / "ext")[0]                  # ImageJ, outside the folder
    before = src.read_bytes()
    res = imp(tmp_path, [src])
    out = archive_recording_post_detection(res.out_dir, raw_paths=res.raw_paths, level=1)
    assert out["compressed"] == 1 and src.read_bytes() == before
    np.testing.assert_array_equal(tifffile.imread(res.out_dir / src.name), U16)


# -- review 15 --------------------------------------------------------------

def test_cache_not_reused_after_the_same_path_gets_other_pixels(tmp_path, monkeypatch):
    sp = pytest.importorskip("calliope.core.suite2p_pipeline")
    runs = []

    def fake(db, settings):
        runs.append(1)
        p = Path(db["save_path0"]) / "suite2p" / "plane0"
        p.mkdir(parents=True)
        (p / "data.bin").write_bytes(b"x")
        np.save(p / "ops.npy", {})
    monkeypatch.setattr(sp, "_invoke_run_s2p", fake)
    monkeypatch.setattr(sp.utils, "load_plane_view", lambda p: {"nframes": 37})
    for folder in (None, "old"):                    # an import, and a 1.0.x folder
        runs.clear()
        if folder:
            rec = old_folder(tmp_path, U16)
            src = next(rec.glob("*shifted*"))
        else:
            src = tif(tmp_path / "a.tif", U16)
            rec = imp(tmp_path, [src]).out_dir
        cfg = sp.Suite2pPipelineConfig(tiff_folder=str(rec), verbose=False,
                                       save_folder=str(tmp_path / f"det{folder}"))
        sp._get_or_create_shared_registration(cfg, {}, {})
        tif(src, U16[::-1])                         # same path and length, new pixels
        if not folder:
            imp(tmp_path, [src])
        sp._get_or_create_shared_registration(cfg, {}, {})
        assert len(runs) == 2, folder


def test_copy_name_listed_in_an_old_sidecar_is_not_trusted(tmp_path):
    src = tif(tmp_path / "m.tif", U16)
    res = imp(tmp_path, [src], copy_input=True)
    mine = res.out_dir / "calliope_input_00_m.tif"
    tif(mine, I16)                                  # now someone else's file
    before = mine.read_bytes()
    with pytest.raises(FileExistsError):
        imp(tmp_path, [src], copy_input=True)
    assert mine.read_bytes() == before


def test_batch_mirror_keeps_originals_named_before_the_sidecar_changed(tmp_path):
    from calliope.tabs.batch.logic import (mirror_sync_pass, protected_originals,
                                           synchronous_final_sweep)
    scratch, final = tmp_path / "scratch", tmp_path / "final"
    orig = tif(final / "rec" / "m.tif", U16)
    ri.write_sidecar(final / "rec", [orig])                 # an earlier import
    tif(scratch / "rec" / "m.tif", U16[:3])
    ri.write_sidecar(scratch / "rec", [tmp_path / "elsewhere.tif"])   # the new one
    keep = protected_originals(final)
    before = orig.read_bytes()
    for _ in range(2):
        mirror_sync_pass(scratch, final, {}, {}, stability_window_s=-1, protected=keep)
    synchronous_final_sweep(scratch, final, {}, protected=keep)
    assert orig.read_bytes() == before


def test_archive_checks_every_destination_before_compressing(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    rec = tmp_path / "data" / "rec"
    a = tif(rec / "a.tif", U16)                             # in place, plain
    b = tif(tmp_path / "ext" / "b.tif", U16)
    tif(rec / "b.tif", I16)                                 # a different b.tif
    before = a.read_bytes()
    out = archive_recording_post_detection(rec, raw_paths=[a, b], level=1)
    assert out["compressed"] == 0 and a.read_bytes() == before


def test_blank_hdf5_key_reuses_only_what_a_fresh_import_would_pick(tmp_path):
    two = h5(tmp_path / "two.h5", x=U16, y=U16)
    res = imp(tmp_path, [two], h5_key="x")
    assert not ri.same_input(res.out_dir, [two])            # fresh: "more than one"
    one = h5(tmp_path / "one.h5", m=U16)
    res = imp(tmp_path, [one])
    assert ri.same_input(res.out_dir, [one])


# -- review 16 --------------------------------------------------------------

def test_files_changed_after_import_are_not_registered(tmp_path, monkeypatch):
    sp = pytest.importorskip("calliope.core.suite2p_pipeline")
    monkeypatch.setattr(sp, "_invoke_run_s2p", lambda db, s: pytest.fail("registered"))
    src = tif(tmp_path / "a.tif", U16)
    rec = imp(tmp_path, [src]).out_dir
    tif(src, U16[::-1])                                     # same length, new pixels
    assert not ri.same_input(rec, [src])
    cfg = sp.Suite2pPipelineConfig(tiff_folder=str(rec), verbose=False,
                                   save_folder=str(tmp_path / "det"))
    with pytest.raises(ValueError, match="changed since"):
        sp._get_or_create_shared_registration(cfg, {}, {})


def test_a_needed_copy_is_kept_and_never_replaced_by_the_original(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    src = tif(tmp_path / "a.tif", I16.astype(np.int32))     # Suite2p would halve it
    rec = imp(tmp_path, [src]).out_dir
    copy = rec / ri.read_sidecar(rec)["copies"][0]
    archive_recording_post_detection(rec, raw_paths=[src], level=1)
    assert copy.exists()
    np.testing.assert_array_equal(suite2p_reads(rec, tmp_path), I16)
    copy.unlink()
    with pytest.raises(FileNotFoundError, match="import"):
        ri.resolve(rec)


def test_archive_never_keeps_only_the_first_series(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    src = tmp_path / "ext" / "two.tif"
    src.parent.mkdir()
    with tifffile.TiffWriter(str(src)) as tw:              # two series, same shape
        tw.write(U16[:20], photometric="minisblack")
        tw.write(U16[20:], photometric="minisblack")
    assert len(tifffile.TiffFile(str(src)).series) == 2
    rec = imp(tmp_path, [src]).out_dir
    before = src.read_bytes()
    out = archive_recording_post_detection(rec, raw_paths=[src], level=1,
                                           delete_external_raw=True)
    assert out["compressed"] == 0 and out["skipped_in_place"]
    assert src.read_bytes() == before and not (rec / "two.tif").exists()


def test_a_failed_reimport_changes_no_copy(tmp_path):
    a, b = tif(tmp_path / "a.tif", U16), tif(tmp_path / "b.tif", U16[:5])
    rec = imp(tmp_path, [a, b], copy_input=True).out_dir
    first, second = (rec / n for n in ri.read_sidecar(rec)["copies"])
    before = first.read_bytes()
    second.write_bytes(b"someone else's")                   # blocks the reimport
    tif(a, U16[::-1])
    with pytest.raises(FileExistsError):
        imp(tmp_path, [a, b], copy_input=True)
    assert first.read_bytes() == before
    assert sorted(p.name for p in rec.iterdir() if "partial" in p.name) == []


def test_batch_mirror_keeps_an_archived_original(tmp_path):
    from calliope.tabs.batch.logic import mirror_sync_pass, protected_originals
    scratch, final = tmp_path / "scratch", tmp_path / "final"
    arch = tif(final / "rec" / "m.tif", U16)                # archived; original gone
    ri.write_sidecar(final / "rec", [tmp_path / "gone" / "m.tif"])
    tif(scratch / "rec" / "m.tif", U16[:3])
    ri.write_sidecar(scratch / "rec", [tmp_path / "elsewhere.tif"])
    keep = protected_originals(final)
    before = arch.read_bytes()
    for _ in range(2):
        mirror_sync_pass(scratch, final, {}, {}, stability_window_s=-1, protected=keep)
    assert arch.read_bytes() == before


def test_a_same_size_same_time_replacement_is_not_taken_for_a_copy(tmp_path):
    import os
    src = tif(tmp_path / "m.tif", U16)
    rec = imp(tmp_path, [src], copy_input=True).out_dir
    mine = rec / ri.read_sidecar(rec)["copies"][0]
    st = mine.stat()
    data = bytearray(mine.read_bytes()); data[-1] ^= 1      # someone else's file
    mine.write_bytes(bytes(data))
    os.utime(mine, ns=(st.st_atime_ns, st.st_mtime_ns))
    with pytest.raises(FileExistsError):
        imp(tmp_path, [src], copy_input=True)
    assert mine.read_bytes() == bytes(data)


# -- operator ruling a445aa69 -----------------------------------------------

def test_cache_not_reused_after_a_same_size_same_time_swap(tmp_path, monkeypatch):
    import os
    sp = pytest.importorskip("calliope.core.suite2p_pipeline")
    runs = []

    def fake(db, settings):
        runs.append(1)
        p = Path(db["save_path0"]) / "suite2p" / "plane0"
        p.mkdir(parents=True)
        (p / "data.bin").write_bytes(b"x")
        np.save(p / "ops.npy", {})
    monkeypatch.setattr(sp, "_invoke_run_s2p", fake)
    monkeypatch.setattr(sp.utils, "load_plane_view", lambda p: {"nframes": 37})
    rec = old_folder(tmp_path, U16)                          # no import record
    src = next(rec.glob("*shifted*"))
    cfg = sp.Suite2pPipelineConfig(tiff_folder=str(rec), verbose=False,
                                   save_folder=str(tmp_path / "det"))
    sp._get_or_create_shared_registration(cfg, {}, {})
    st = src.stat()
    new = tif(tmp_path / "new.tif", U16[::-1])               # same size
    os.utime(new, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(new, src)
    assert src.stat().st_size == st.st_size and src.stat().st_mtime_ns == st.st_mtime_ns
    sp._get_or_create_shared_registration(cfg, {}, {})
    assert len(runs) == 2


# -- review 17 (operator ruling cf386274) -------------------------------------

def _reg(sp, rec, tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "_invoke_run_s2p", lambda db, s: pytest.fail("registered"))
    cfg = sp.Suite2pPipelineConfig(tiff_folder=str(rec), verbose=False,
                                   save_folder=str(tmp_path / "det"))
    sp._get_or_create_shared_registration(cfg, {}, {})


def test_a_fallback_to_a_changed_original_is_refused(tmp_path, monkeypatch):
    sp = pytest.importorskip("calliope.core.suite2p_pipeline")
    src = tif(tmp_path / "a.tif", U16)
    rec = imp(tmp_path, [src], copy_input=True).out_dir
    (rec / ri.read_sidecar(rec)["copies"][0]).unlink()     # copy gone -> raw read
    tif(src, U16[::-1])                                     # and the raw changed
    with pytest.raises(ValueError, match="import"):
        _reg(sp, rec, tmp_path, monkeypatch)


def test_copies_moved_to_final_storage_are_still_checked(tmp_path, monkeypatch):
    import shutil
    sp = pytest.importorskip("calliope.core.suite2p_pipeline")
    src = tif(tmp_path / "a.tif", U16)
    scratch = pp.import_recording([src], tmp_path / "scratch", "rec", qc_params=QC,
                                  copy_input=True).out_dir
    final = tmp_path / "final" / "rec"
    shutil.copytree(scratch, final, copy_function=shutil.copy2)   # the mirror
    shutil.rmtree(scratch)
    ri.restamp_copies(final)                                # batch finalization
    assert ri.changed_since_import(final) == []
    copy = final / ri.read_sidecar(final)["copies"][0]
    copy.write_bytes(copy.read_bytes()[:-2] + b"\0\0")       # later change
    with pytest.raises(ValueError, match="import"):
        _reg(sp, final, tmp_path, monkeypatch)


def test_archive_does_not_approve_a_change_made_after_import(tmp_path):
    from calliope.core.detection_run import archive_recording_post_detection
    rec = tmp_path / "data" / "rec"
    src = tif(rec / "a.tif", U16)
    pp.import_recording([src], tmp_path / "data", "rec", qc_params=QC)
    tif(src, U16[::-1])
    out = archive_recording_post_detection(rec, raw_paths=[src], level=1)
    assert out["compressed"] == 0 and ri.changed_since_import(rec) == ["a.tif"]


def test_a_file_swapped_during_the_import_is_refused(tmp_path, monkeypatch):
    import os
    src = tif(tmp_path / "a.tif", U16)
    real = pp.qc_block_size

    def swap(*a, **k):          # after the stamp, before the read pass
        os.replace(tif(tmp_path / "b.tif", U16[::-1]), src)
        return real(*a, **k)
    monkeypatch.setattr(pp, "qc_block_size", swap)
    with pytest.raises(ValueError, match="changed during the import"):
        imp(tmp_path, [src])


def test_a_failed_hdf5_lookup_never_runs_on_the_gui_thread(tmp_path, monkeypatch):
    import threading, time
    tab_mod = pytest.importorskip("calliope.tabs.preprocess.tab")
    src = h5(tmp_path / "m.h5", movie=U16)
    rec = imp(tmp_path, [src]).out_dir
    on_main = []

    def bad(*a, **k):
        on_main.append(threading.current_thread() is threading.main_thread())
        raise ValueError("cannot pick")
    monkeypatch.setattr(ri, "find_h5_key", bad)
    from types import SimpleNamespace as NS
    fake = NS(dir_var=NS(get=lambda: str(tmp_path)), _selected_tiff_names=lambda: ["m.h5"],
              _params={"h5_key": ""})
    for _ in range(20):
        assert tab_mod.PreprocessTab._probe_existing(fake, rec) is None
        time.sleep(0.02)
    assert on_main and not any(on_main)


def test_a_partial_copy_left_by_a_crash_is_never_an_input(tmp_path):
    folder = tmp_path / "rec"
    tif(folder / "m.tif", U16)
    tif(folder / f"{pp._PARTIAL_PREFIX}00_m.tif", U16[:3])
    assert [p.name for p in ri.resolve(folder).files] == ["m.tif"]
