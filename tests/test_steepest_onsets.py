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
