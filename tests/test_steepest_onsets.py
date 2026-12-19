"""Zero-phase low-pass + steepest-rise onset timing, and its fallback for
traces written by the older causal filter."""
import json

import numpy as np
import pytest

from calliope.core import event_detection_run as ed
from calliope.core import lowpass_run, utils

FPS = 15.07
T = int(120 * FPS)


def _transient(t0, rise, decay, amp=1.0):
    s = np.maximum(np.arange(T) / FPS - t0, 0.0)
    y = (1 - np.exp(-s / rise)) * np.exp(-s / decay)
    return amp * y / y.max()


def _onset(raw, zero_phase):
    f = utils.lowpass_zero_phase_1d if zero_phase else utils.lowpass_causal_1d
    lp = np.asarray(f(raw, FPS, 1.0)[0], float)
    dt = utils.sg_first_derivative_1d(lp, FPS, 333, 2)
    h = utils.hysteresis_onsets(utils.mad_z(dt)[0], 3.5, 1.5, FPS, 0.1)
    return (utils.steepest_onsets(h, dt, lp, FPS) if zero_phase
            else utils.refine_onsets(h, lp, FPS)) / FPS


def test_steepest_onsets_close_to_truth_for_different_kinetics():
    rng = np.random.default_rng(0)
    for rise, decay in ((0.05, 0.3), (0.2, 1.0)):
        raw = _transient(60.0, rise, decay) + rng.normal(0, 0.03, T)
        on = _onset(raw, True)
        assert np.abs(on - 60.0).min() < 0.15


def test_two_crossings_on_one_rise_give_one_onset():
    dt = np.zeros(60); dt[10:20] = [1, 2, 3, 4, 5, 4, 3, 2, 1, 1]
    lp = np.cumsum(dt)
    assert utils.steepest_onsets([11, 13], dt, lp, FPS).tolist() == [14]


def test_search_stops_at_the_end_of_the_rise():
    """A bigger, separate rise inside the window must not steal the onset."""
    dt = np.zeros(60); dt[10:14] = [1, 3, 2, 1]; dt[14] = -1; dt[16:19] = 9
    assert utils.steepest_onsets([10], dt, np.cumsum(dt), FPS).tolist() == [11]


def test_min_rise_gate_still_applies():
    dt = np.zeros(60); dt[10:14] = [1, 3, 2, 1]
    lp = np.cumsum(dt)
    assert utils.steepest_onsets([10], dt, lp, FPS, min_rise_dff=5).size == 1
    assert utils.steepest_onsets([10], dt, lp, FPS, min_rise_dff=50).size == 0


def test_falling_or_nan_slope_never_moves_to_another_rise():
    dt = np.zeros(60); dt[10] = -1; dt[14:18] = 5
    assert utils.steepest_onsets([10], dt, np.cumsum(dt), FPS).tolist() == [10]
    dt[20:23] = [1, 2, np.nan]; dt[23] = 9
    assert utils.steepest_onsets([20], dt, dt, FPS).tolist() == [21]


OLD = {"filter_order": 2, "sg_win_ms": 333, "sg_poly": 2, "cutoff_max": 7.0,
       "z_enter": 3.5, "z_exit": 1.5, "min_prominence": 0.0028,
       "time_cols_target": 1200}


def test_old_saved_settings_keep_old_behaviour():
    from calliope.core.run_loader import migrate_params as m
    old = dict(OLD)
    new = m(old)
    assert new["filter_type"] == "causal"
    assert new["auto_min_prominence_percentile"] == 99.0
    assert old == OLD
    for part in ({"cutoff_hz": 0.5}, {"filter_order": 3},
                 {"filter_order": 3, "sg_win_ms": 333, "sg_poly": 2},
                 {"min_prominence": 0.002}):        # hand-written rows
        assert m(part) == part
    current = {**OLD, "filter_type": "zero-phase", "onset_timing": "auto"}
    assert m(current) == current
    # What the app really saved before the new keys: a batch row, and Tab 5.
    from calliope.tabs.batch.tab import BatchTab
    from calliope.gui_common import spec_defaults
    row = spec_defaults(BatchTab.PARAM_SPEC)
    for k in ("filter_type", "onset_timing", "auto_min_prominence_percentile"):
        row.pop(k)
    new = m(row)
    assert new["filter_type"] == "causal"
    assert new["auto_min_prominence_percentile"] == 99.0
    assert m({**old, "auto_min_prominence_percentile": 95.0})[
        "auto_min_prominence_percentile"] == 95.0


def test_empty():
    assert utils.steepest_onsets([], np.zeros(5), np.zeros(5), FPS).size == 0


@pytest.mark.parametrize("kind,onset,timing", [
    ("iir_butter_zero_phase", "steepest rise", "first onset"),
    ("iir_butter_causal", "rise foot", "half-max"),
    (None, "rise foot", "half-max"),          # runs older than the stamp
])
def test_auto_timing_follows_the_filter_on_disk(tmp_path, kind, onset, timing):
    if kind:
        (tmp_path / "meta.json").write_text(
            json.dumps({"lowpass_filtered": {"filter_kind": kind}}))
    assert ed._resolve_timing(tmp_path, {}) == (onset, timing)
    assert ed._resolve_timing(
        tmp_path, {"onset_timing": "rise foot", "timing_method": "half-max"}
    ) == ("rise foot", "half-max")


def test_defaults_agree_between_library_and_gui():
    from calliope.gui_common import spec_defaults
    from calliope.tabs.event_detection.tab import EventDetectionTab
    from calliope.tabs.lowpass.tab import LowpassTab
    d = spec_defaults(EventDetectionTab.PARAM_SPEC)
    assert d["auto_min_prominence_percentile"] == 99.9
    assert utils.EventDetectionParams().auto_min_prominence_percentile == 99.9
    assert d["onset_timing"] == d["timing_method"] == "auto"
    assert spec_defaults(LowpassTab.PARAM_SPEC)["filter_type"] == "zero-phase"


def test_unknown_filter_type_is_refused(tmp_path):
    with pytest.raises(ValueError, match="filter_type"):
        lowpass_run.compute_lowpass_and_dt(
            tmp_path, fps=FPS, cutoff_hz=1.0, filter_type="sideways")


def _recording(tmp_path, n=12):
    """plane0 with one wave at 60 s: cell k starts 0.05*k s later."""
    p = tmp_path / "plane0"; p.mkdir()
    rng = np.random.default_rng(1)
    d = np.stack([_transient(60 + 0.05 * k, 0.05, 0.4) for k in range(n)], 1)
    d = (d + rng.normal(0, 0.02, d.shape)).astype(np.float32)
    np.save(p / "F.npy", d.T)
    np.save(p / "r0p7_cell_mask_bool.npy", np.ones(n, bool))
    np.save(p / "predicted_cell_mask.npy", np.ones(n, bool))
    np.save(p / "stat.npy", np.array(
        [{"med": [k, 2 * k]} for k in range(n)], object), allow_pickle=True)
    np.save(p / "ops.npy", {"Ly": 64, "Lx": 64, "fs": FPS}, allow_pickle=True)
    for name in ("r0p7_dff", "r0p7_filtered_dff"):
        mm = np.memmap(p / f"{name}.memmap.float32", np.float32, "w+",
                       shape=d.shape)
        mm[:] = d; mm.flush(); del mm
    return p


@pytest.mark.parametrize("kind,onset,timing", [
    ("zero-phase", "steepest rise", "first onset"),
    ("causal", "rise foot", "half-max")])
def test_tab4_filter_choice_reaches_tab5(tmp_path, kind, onset, timing):
    p = _recording(tmp_path)
    prm = {"cutoff_hz": 1.0, "fps_override": FPS, "filter_type": kind}
    figs = tmp_path / "figs"; figs.mkdir()
    lowpass_run.run_lowpass(p, prm, figures_dir=figs)
    out = ed.run_event_detection(p, prm, write_summary=False)
    assert (out["onset_timing"], out["timing_method"]) == (onset, timing)
    if kind == "zero-phase":
        ft = out["first_time"][:, np.argmax(out["A"].sum(0))]
        ok = np.isfinite(ft)            # edge cells may miss the window
        assert ok.sum() >= 10
        assert np.abs(ft - (60 + 0.05 * np.arange(12)))[ok].max() < 0.1
    else:
        (p / "r0p7_filtered_dff.memmap.float32").unlink()
        try:
            out = ed.run_event_detection(p, prm, write_summary=False)
        except FileNotFoundError:
            return                      # refused outright is fine too
        assert out["timing_method"] == "first onset"


def test_too_short_recording_is_refused(tmp_path):
    p = _recording(tmp_path)
    np.save(p / "F.npy", np.zeros((12, 5), np.float32))
    for f in p.glob("*.memmap.float32"):
        np.memmap(f, np.float32, "w+", shape=(5, 12)).flush()
    with pytest.raises(ValueError, match="5 frames"):
        lowpass_run.compute_lowpass_and_dt(p, fps=FPS, cutoff_hz=1.0)


def test_reloaded_old_queue_is_migrated(tmp_path):
    import types
    from calliope.tabs.batch import tab as bt
    old = dict(OLD)
    (tmp_path / bt.BATCH_JSON_NAME).write_text(json.dumps(
        {"default_params": old, "rows": [{"identifier": "a", "params": old}]}))
    log, rows = [], []
    s = types.SimpleNamespace(
        outdir_var=types.SimpleNamespace(get=lambda: str(tmp_path)),
        _clear_rows=lambda: None, _rows=rows, _log=log.append,
        add_row=lambda **k: rows.append(k))
    s._log_if_migrated = lambda x: bt.BatchTab._log_if_migrated(s, x)
    bt.BatchTab._on_reload_queue(s)
    for p in (s.default_params, rows[0]["params"]):
        assert p["filter_type"] == "causal"
        assert p["auto_min_prominence_percentile"] == 99.0
    assert "older version" in log[-1]
