"""calliope.tabs.suite2p.tab - Tab 3: Suite2p detection.

What this tab does, end to end
------------------------------
The biggest workhorse tab in the GUI. Drives the entire detection +
trace-extraction pipeline:

    recording (from Tab 1)
        |
        v
    Sparsery + Cellpose ROI detection
        (calliope.core.sparse_plus_cellpose.run)
        |
        v
    Suite2p extract -> F.npy / Fneu.npy / spks.npy / iscell.npy / stat.npy
        |
        v
    dF/F computation with neuropil correction
        (calliope.core.detection_run.compute_dff_memmaps;
         writes r0p7_dff*.memmap.float32 + the meta.json dF/F stamp)
        |
        v
    Cell-filter CNN prediction
        (calliope.core.detection_run.predict_cell_filter)
        writes predicted_cell_prob.npy + predicted_cell_mask.npy
        |
        v
    Filtered dF/F memmap (r0p7_filtered_dff*.memmap.float32) for the
        ROIs that passed the keep mask.

When the worker finishes, the tab publishes the populated plane0
folder onto ``AppState.plane0`` so Tabs 4-8 can pick up the work
without re-running anything.

What the user sees
------------------
- A path picker for the cell-filter checkpoint (defaults to the
  bundled ``calliope/data/cellfilter_best.pt``) and a GCaMP-variant
  dropdown that resolves to the Suite2p deconvolution tau.
- An Advanced... dialog with every Sparsery, Cellpose, dF/F and
  classifier knob.
- A "Run detection" button that kicks off the worker thread.
- Three panels:
    * top: live console (stdout/stderr captured via ``QueueWriter``)
    * bottom-left:  raw detected ROIs over the chosen background image
    * bottom-right: ROIs that *passed* the cell-filter mask
- A "Load existing panels" button to load a previously-detected
  recording without re-running anything.

Threading
---------
Detection takes minutes. The button handler ``_on_run`` snapshots
form values and launches a worker thread, which routes its own
stdout/stderr (only that thread's) to a ``QueueWriter`` so library
prints land in the GUI log. The main
thread polls the queue every POLL_MS and updates the log + figures.

Writes r0p7_dff and r0p7_filtered_dff memmaps under <out_dir>/detection/
final/suite2p/plane0/.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path

import customtkinter as ctk
from tkinter import filedialog, messagebox
from typing import Optional

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from .logic import (
    PreprocessResult, build_label_image, build_score_image,
    candidate_plane0, count_leaves, load_keep_mask, plane0_has_outputs,
    render_background_panel, render_panel, render_score_panel, summary_writer,
)
from .curation_popout import CurationPopout

from ...core.cellfilter.config import SIZE_OUTLIER_Z
from ...core.scale import FOV_UM_REFERENCE
from ...core.utils import DEFAULT_FPS
from ...gui_common import (
    AppState, QueueWriter, attach_fig_toolbar, attach_resize_handle,
    drain_queue, open_advanced, redirect_thread_output, report_stage_error,
    spec_defaults,
    wrap_to_width,
)


# Bundled resource files: the pretrained cell-filter checkpoint ships
# inside calliope/data/. The detection worker also lazy-imports the heavyweight
# detection modules from calliope.core (sparse_plus_cellpose, utils,
# cellfilter) — see the worker bodies below.
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class Suite2pTab(ctk.CTkFrame):
    """Runs sparse_plus_cellpose -> dF/F -> cell filter on the imported
    recording and renders three panels: live console, raw detected ROIs,
    and ROIs surviving the cell-filter prediction mask.

    Class-attribute layout
    ----------------------
    ``DEFAULT_CKPT_PATH``
        Cell-filter checkpoint the form is pre-populated with on
        startup (bundled in ``calliope/data``); override via Browse....
        There is no ops file: base suite2p settings live in source
        (``calliope.core.calliope_settings``) and per-session edits go
        through "Edit suite2p settings...".

    ``KNOWN_BG_IMAGES``
        Background-image options shown in the dropdown above the
        spatial map (mean, max projection, correlation map, etc.).
        Each option is a (suite2p ops key, display label) pair.

    ``PARAM_SPEC``
        The full list of Sparsery / Cellpose / dF/F / classifier knobs
        the Advanced... dialog will expose.

    ``POLL_MS``
        Main-thread polling interval for draining the worker's log
        queue.
    """

    POLL_MS = 80

    # Base settings come from calliope.core.calliope_settings (in source);
    # per-session edits go through the "Edit suite2p settings..." popout.
    DEFAULT_CKPT_PATH = _DATA_DIR / "cellfilter_best.pt"

    # ---- GCaMP variant -> tau lookup table ----
    # The Suite2p deconvolution step needs a tau (calcium decay
    # constant in seconds) that matches the GECI variant in the
    # recording. Picking it wrong throws off the per-cell spike
    # estimate, so the user must pick the variant that matches their
    # injection. GCaMP6m is the default since it's the most common
    # variant in the lab's standing recordings.
    #
    # Tau values per published in-vivo measurements / spike-inference
    # optimisations. Source paper per row:
    #   GCaMP6f/m/s : Chen et al., Nature 2013
    #                 https://doi.org/10.1038/nature12354
    #                 (Suite2p-recommended bins used by Pachitariu 2018
    #                  https://doi.org/10.1523/JNEUROSCI.3339-17.2018)
    #   jGCaMP7f   : Dana et al., Nat Methods 2019
    #                 https://doi.org/10.1038/s41592-019-0435-6
    #   jGCaMP8f/m/s base : Zhang et al., Nature 2023
    #                 https://doi.org/10.1038/s41586-023-05828-9
    #   jGCaMP8 in-vivo OASIS tau optimum : Rupprecht et al., bioRxiv 2025
    #                 https://doi.org/10.1101/2025.03.03.641129
    #                 (replaces the older 0.137 s value, which matches
    #                  the cultured-neuron half-decay rather than the
    #                  in-vivo OASIS optimum)
    GCAMP_OPTIONS: list[tuple[str, float]] = [
        ("jGCaMP8m (tau = 0.25 s)", 0.25), # default; Zhang 2023 / Rupprecht 2025
        ("GCaMP6m  (tau = 1.0 s)", 1.0),   # Chen 2013
        ("GCaMP6f  (tau = 0.7 s)", 0.7),   # Chen 2013
        ("GCaMP6s  (tau = 1.5 s)", 1.5),   # Chen 2013 + Pachitariu 2018 slow bin
        ("jGCaMP7f (tau = 0.7 s)", 0.7),   # Dana 2019
        ("jGCaMP8f (tau = 0.15 s)", 0.15), # Zhang 2023 / Rupprecht 2025
        ("jGCaMP8s (tau = 0.5 s)", 0.5),   # Zhang 2023 / Rupprecht 2025 optimum
    ]

    @classmethod
    def _resolve_gcamp_tau(
        cls, label: str
    ) -> tuple[float, str, str]:
        """Resolve a (possibly stale) GCaMP label to a (tau, canonical_label,
        match_kind) tuple.

        Three-stage match:

        1. **exact** -- label string is in ``GCAMP_OPTIONS`` verbatim. Trivial
           case. Returns the matched tau and the original label.
        2. **variant** -- label contains an unambiguous GCaMP variant code
           (``6f`` / ``6m`` / ``6s`` / ``7f`` / ``8f`` / ``8m`` / ``8s``).
           Used when a saved batch CSV / preference carries an OBSOLETE label
           (e.g. the pre-2026-05-26 ``"GCaMP8m  (tau = 0.137 s)"`` with the
           cultured-neuron tau). Returns the current canonical label + tau so
           the user gets the corrected value, the GUI can snap the StringVar
           forward, and the lab can audit which recordings got which tau.
        3. **fallback** -- label parses to nothing recognisable. Returns the
           first dropdown option's tau (the lab's default jGCaMP8m at 0.25 s)
           so the run still proceeds, with the caller responsible for
           surfacing a loud warning.

        Why this isn't a one-line ``dict.get``: the label format has
        changed at least once (the 2026-05-26 tau update went from
        ``"GCaMP8m  (tau = 0.137 s)"`` to ``"jGCaMP8m (tau = 0.25 s)"`` --
        both leading "j" and tau value changed), so an exact-match lookup
        loses information whenever a saved selection round-trips through a
        CSV. Pulling the variant code out is what makes the migration
        idempotent.
        """
        import re
        text = str(label or "")
        # Stage 1: exact match.
        for cand_label, cand_tau in cls.GCAMP_OPTIONS:
            if cand_label == text:
                return float(cand_tau), cand_label, "exact"
        # Stage 2: variant-code match. The variant code is the two
        # characters immediately after "GCaMP" (or "jGCaMP") in canonical
        # labels like "GCaMP8m" / "jGCaMP8m". Anchoring on the GCaMP
        # prefix avoids false positives on stray "8m" / "6f" substrings
        # appearing in unrelated text (e.g. a date "2026-06-08m") and
        # also handles the leading "j" / casing variation across the old
        # and new label schemas.
        m = re.search(r"j?GCaMP\s*([678][fms])(?![A-Za-z0-9])",
                      text, flags=re.IGNORECASE)
        if m:
            code = m.group(1).lower()
            # Map the variant code back to a canonical (label, tau) pair
            # via the dropdown itself. Look at the trailing letter+digit
            # in each canonical label and pick the matching row.
            for cand_label, cand_tau in cls.GCAMP_OPTIONS:
                lm = re.search(r"([678][fms])\b",
                               cand_label, flags=re.IGNORECASE)
                if lm and lm.group(1).lower() == code:
                    return float(cand_tau), cand_label, "variant"
        # Stage 3: fallback.
        fb_label, fb_tau = cls.GCAMP_OPTIONS[0]
        return float(fb_tau), fb_label, "fallback"

    KNOWN_BG_IMAGES: list[tuple[str, str]] = [
        ("meanImg",       "Mean"),
        ("meanImgE",      "Mean (enhanced)"),
        ("max_proj",      "Max projection"),
        ("Vcorr",         "Correlation"),
        ("refImg",        "Reg. ref"),
        ("meanImg_chan2", "Mean ch2"),
    ]
    DEFAULT_BG_KEY = "meanImgE"

    PARAM_SPEC: list = [
        # Sparsery (suite2p detection)
        {"name": "threshold_scaling", "label": "threshold_scaling",
         "type": "float", "default": 0.85, "group": "Sparsery"},
        {"name": "high_pass", "label": "high_pass (frames)",
         "type": "int", "default": 100, "group": "Sparsery"},
        {"name": "smooth_sigma", "label": "smooth_sigma",
         "type": "float", "default": 1.0, "group": "Sparsery",
         "help": "no effect on the sparsery pass (registration setting; "
                 "edit registration.smooth_sigma via 'Edit suite2p "
                 "settings...'); a non-default value is noted in the log"},
        {"name": "max_iterations", "label": "max_iterations",
         "type": "int", "default": 1500, "group": "Sparsery",
         "help": "no effect on sparsery (sourcery-only; sparsery stops at "
                 "sparsery_settings.max_ROIs); a non-default value is "
                 "noted in the log"},
        {"name": "spatial_scale", "label": "spatial_scale (0=auto)",
         "type": "int", "default": 0, "group": "Sparsery"},
        {"name": "preclassify", "label": "preclassify",
         "type": "float", "default": 0.0, "group": "Sparsery"},
        {"name": "hard_cap", "label": "ROI hard cap",
         "type": "int", "default": 60000, "group": "Sparsery",
         "help": "not enforced with suite2p 1.0 (sparsery is bounded by "
                 "sparsery_settings.max_ROIs); kept for older runs"},
        # Cell filter: hard size gate after the CNN
        {"name": "size_outlier_z", "label": "Size-outlier z (0=off)",
         "type": "float", "default": SIZE_OUTLIER_Z, "group": "Cell filter",
         "help": "drop kept ROIs whose robust z of log(area) exceeds "
                 "this (sparsery blob artifacts); 0 disables"},
        {"name": "cellfilter_source", "label": "Keep rule",
         "type": "choice", "choices": ["cell filter", "suite2p iscell"],
         "default": "cell filter", "group": "Cell filter",
         "help": "'suite2p iscell' keeps Suite2p's own classifier picks "
                 "(e.g. when the bundled filter doesn't suit your data)"},
        {"name": "cellfilter_threshold", "label": "Keep if cell prob >=",
         "type": "float", "default": 0.5, "group": "Cell filter",
         "help": "cell-filter probability cutoff (used by 'cell filter')"},
        # Cellpose
        {"name": "cellpose_enabled", "label": "Run Cellpose pass",
         "type": "bool", "default": True, "group": "Cellpose",
         "help": "off = Sparsery ROIs only (e.g. no Cellpose model on an "
                 "offline rig)"},
        {"name": "cellpose_model_path", "label": "Cellpose model file",
         "type": "str", "default": "", "group": "Cellpose",
         "help": "local model file; blank = cellpose's default model "
                 "(cpsam, or cpsam_v2 from cellpose 4.2), downloaded "
                 "on first use from huggingface.co"},
        {"name": "cellpose_model_type", "label": "model_type",
         "type": "choice", "choices": ["cyto", "cyto2", "nuclei"],
         "default": "cyto2", "group": "Cellpose"},
        {"name": "cellpose_diameter", "label": "diameter (0=auto)",
         "type": "int", "default": 0, "group": "Cellpose"},
        {"name": "cellpose_max_area_factor",
         "label": "Max ROI size (x typical cell, 0=off)",
         "type": "float", "default": 4.0, "group": "Cellpose",
         "help": "drop Cellpose ROIs bigger than this many times a "
                 "typical Cellpose cell (blobs on flat/noisy regions)"},
        {"name": "cellpose_flow_threshold", "label": "flow_threshold",
         "type": "float", "default": 0.8, "group": "Cellpose"},
        {"name": "cellpose_cellprob_threshold", "label": "cellprob_threshold",
         "type": "float", "default": -1.0, "group": "Cellpose"},
        # Merge
        {"name": "max_overlap", "label": "Cellpose merge max overlap",
         "type": "float", "default": 0.3, "group": "Merge",
         "help": "drop cellpose ROIs > this fraction covered by sparsery"},
        # Cellpose-SAM second pass on the correlation image (Vcorr).
        # When enabled, runs Cellpose-SAM (cellpose >= 4.0) on Vcorr
        # after the primary Sparsery + cyto2 cellpose passes. ROIs from
        # this pass are filtered against Sparsery independently and
        # tagged ``_source='cellpose_sam'`` in ``stat.npy``. Adds 1-2x
        # detection time and silently skips if cellpose is 3.x.
        # Reference: Pachitariu et al. Cellpose-SAM bioRxiv 2025,
        # doi:10.1101/2025.04.28.651001.
        {"name": "enable_sam_vcorr_pass",
         "label": "Cellpose-SAM second pass on Vcorr",
         "type": "bool", "default": False, "group": "Cellpose-SAM (Tier 2)",
         "help": "recover silent cells via Cellpose-SAM on the "
                 "correlation image; needs cellpose >= 4.0"},
        {"name": "sam_flow_threshold",
         "label": "SAM flow_threshold", "type": "float", "default": 0.8,
         "group": "Cellpose-SAM (Tier 2)"},
        {"name": "sam_cellprob_threshold",
         "label": "SAM cellprob_threshold", "type": "float", "default": -1.0,
         "group": "Cellpose-SAM (Tier 2)"},
        # dF/F
        {"name": "fps_override", "label": "FPS override (0=auto)",
         "type": "float", "default": 0.0, "group": "dF/F",
         "help": "non-zero sets the frame rate for suite2p (fs, ops.npy) "
                 f"and dF/F; 0 uses the default ({DEFAULT_FPS:g} Hz)"},
        {"name": "neuropil_coef", "label": "Neuropil coefficient (r)",
         "type": "float", "default": 0.7, "group": "dF/F"},
        {"name": "perc", "label": "Baseline percentile",
         "type": "int", "default": 10, "group": "dF/F"},
        {"name": "win_sec", "label": "Rolling window (s)",
         "type": "float", "default": 45.0, "group": "dF/F",
         "help": "only used in 'rolling' baseline mode"},
        # Pixel <-> micrometre calibration (written to
        # <plane0>/calliope_calibration.npy after detection so Tabs 6 & 7
        # render spatial plots in µm).
        # Direct override wins over zoom; leave both at 0 to skip and
        # render in raw pixels.
        {"name": "scope_zoom", "label": "Scope zoom (0=skip)",
         "type": "float", "default": 0.0, "group": "Pixel scale",
         "help": "compute pix_to_um as (FOV_um / zoom) / Lx using the "
                 "reference FOV below"},
        {"name": "fov_um_reference", "label": "Reference FOV µm at 1x",
         "type": "float", "default": FOV_UM_REFERENCE, "group": "Pixel scale",
         "help": "FOV width in µm at 1x zoom for your rig; only used by the "
                 "scope-zoom path. Default is the lab's two-photon rig "
                 f"({FOV_UM_REFERENCE:.1f} µm)"},
        {"name": "um_per_pixel", "label": "µm per pixel direct (0=skip)",
         "type": "float", "default": 0.0, "group": "Pixel scale",
         "help": "explicit calibration; takes priority over scope_zoom"},
        # GPU dF/F via analyze_output_gpu (CuPy)
        {"name": "use_gpu_dff", "label": "Use GPU for dF/F",
         "type": "bool", "default": True, "group": "GPU",
         "help": "falls back to CPU if CuPy missing or baseline mode "
                 "is 'rolling' (GPU only supports first-N-min mean)"},
        {"name": "gpu_roi_chunk", "label": "GPU ROI chunk (0=all)",
         "type": "int", "default": 0, "group": "GPU",
         "help": "split ROIs into chunks if VRAM is tight"},
        # Post-detection z-drift QC (zdrift_pc1.csv + zdrift_qc.png +
        # meta.json stamp). Detection only -- no frames are dropped.
        {"name": "zdrift_qc", "label": "Run z-drift QC",
         "type": "bool", "default": True, "group": "QC",
         "help": "flag PC1 step changes in the dF/F after detection; "
                 "off skips the QC (existing zdrift files are kept)"},
        # Re-detect workflow: keep the shared registration so a re-run
        # with different detection params (e.g. a forced spatial_scale)
        # skips the ~5 min re-registration. Costs ~13 GB per recording.
        {"name": "keep_registration_cache",
         "label": "Keep registration cache (re-detect)",
         "type": "bool", "default": False, "group": "Re-detect",
         "help": "keep _shared_reg data.bin after detection so a re-detect "
                 "reuses the registered movie; uses ~13 GB of disk"},
    ]

    def __init__(self, master, state: AppState) -> None:
        super().__init__(master, fg_color="transparent")
        self.state = state
        self._log_queue: queue.Queue = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._final_plane0: Optional[Path] = None
        self._params: dict = spec_defaults(self.PARAM_SPEC)
        # Per-session suite2p settings override produced by the
        # "Edit suite2p settings..." popout. Empty dict means "use the
        # in-source defaults from calliope.core.calliope_settings". Gets
        # passed to spc.run via the settings_override kwarg.
        self._settings_override: dict = {}
        # Post-detection archive (prune + zstd raw compression) runs in a
        # child process (see core.offload) instead of the detection worker
        # thread, so the slow level-19 compression can't freeze the GUI.
        # ``_pending_archive`` carries the paths/params from the worker to
        # the main-thread launcher; ``set_plane0`` (the batch-advance
        # signal) is deferred until the archive finishes, preserving the
        # old ordering where the row completed only after archiving.
        self._archive_job = None
        self._pending_archive: Optional[dict] = None
        self._bg_var = tk.StringVar(value=self.DEFAULT_BG_KEY)
        # Panel 3 ("After filter") ROI-overlay toggle. ON (default) paints
        # the kept-ROI overlay over the background; OFF shows the clean
        # background image only. Controls both the live panel and the
        # exported "kept_rois" figure.
        self._roi_overlay_var = tk.BooleanVar(value=True)
        self._panel_cache: Optional[dict] = None

        self._build_ui()
        drain_queue(self, self._log_queue,
                    {"log": self._append_log,
                     "plane0": self._on_plane0_payload,
                     "done": lambda _p: self._on_done(),
                     "error": self._on_error,
                     "archive_done": self._on_archive_done,
                     "archive_error": self._on_archive_error,
                     "nwb_done": self._on_nwb_done,
                     "nwb_error": self._on_nwb_error},
                    poll_ms=self.POLL_MS)
        state.subscribe(self._on_preprocess_result)

    # -- UI -----------------------------------------------------------------

    def apply_batch_row(self, params: dict, log=None) -> None:
        """Apply a batch row's per-row overrides before ``_on_run`` fires.

        Public seam the Tab 0 batch runner calls instead of poking this
        tab's internals. PARAM_SPEC fields go through ``_params``; the
        dF/F baseline + GCaMP + custom-tau knobs are Tk vars read directly
        in ``_on_run``. ``log`` (optional) receives the GCaMP-migration
        notice so it surfaces in the batch log.
        """
        p = params or {}
        for entry in self.PARAM_SPEC:
            name = entry["name"]
            if name in p:
                self._params[name] = p[name]
        # Tab 3 dF/F baseline lives under dff_baseline_mode /
        # dff_baseline_min in the batch spec (renamed to avoid colliding
        # with Tab 5's PARAM_SPEC ``baseline_mode``).
        if "dff_baseline_mode" in p:
            self.baseline_var.set(str(p["dff_baseline_mode"]))
        if "dff_baseline_min" in p:
            self.baseline_min_var.set(str(p["dff_baseline_min"]))
        if "gcamp_variant" in p:
            # Round-trip through ``_resolve_gcamp_tau`` so labels saved
            # under the pre-2026-05-26 schema get snapped to the current
            # canonical label at load time, and the migration is visible
            # in the UI before the run starts.
            raw_label = str(p["gcamp_variant"])
            _, snapped_label, kind = self._resolve_gcamp_tau(raw_label)
            if kind != "exact" and log is not None:
                log(f"  [batch] migrated stale gcamp_variant "
                    f"{raw_label!r} -> {snapped_label!r}")
            self.gcamp_var.set(snapped_label)
        # Custom tau override: set unconditionally (even when the key is
        # absent) so a positive value from a previous row never carries
        # over to a recording that didn't ask for one.
        try:
            _ct = float(p.get("gcamp_tau_custom", 0.0))
        except (TypeError, ValueError):
            _ct = 0.0
        self.custom_tau_var.set(f"{_ct:g}" if _ct > 0 else "")
        # Row's frame rate / µm-per-px (0 = read from the file).
        self._acq_fields_from_params()

    def _build_ui(self) -> None:
        header = ctk.CTkFrame(self)
        header.pack(fill="x", padx=10, pady=(10, 6))
        ctk.CTkLabel(
            header,
            text="Suite2p detection (sparsery + cellpose) "
                 "-> dF/F -> cell filter",
            font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=8, pady=(6, 0))

        # No "Base ops" file picker here: base settings come from
        # calliope.core.calliope_settings.CALLIOPE_BASE_SETTINGS (in-source)
        # and per-session edits go through the "Edit suite2p settings..."
        # popout next to the Run button.

        row = ctk.CTkFrame(header, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(row, text="Cell filter:", width=90,
                     anchor="w").pack(side="left")
        self.ckpt_var = tk.StringVar(value=str(self.DEFAULT_CKPT_PATH))
        ctk.CTkEntry(row, textvariable=self.ckpt_var).pack(
            side="left", fill="x", expand=True, padx=(0, 4))
        ctk.CTkButton(row, text="Browse...", width=90,
                      command=self._browse_ckpt).pack(side="left")

        row = ctk.CTkFrame(header, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(row, text="dF/F baseline:", width=90,
                     anchor="w").pack(side="left")
        # Default = first-N-minutes mode at 2 minutes. The lab's
        # standard recordings have a clean baseline at the start, and
        # rolling has both higher CPU cost and worse behaviour on long
        # epileptiform sweeps where the rolling window can sit inside
        # an event.
        self.baseline_var = tk.StringVar(value="first_n")
        ctk.CTkRadioButton(
            row, text="First N minutes:",
            value="first_n", variable=self.baseline_var,
        ).pack(side="left", padx=(0, 4))
        self.baseline_min_var = tk.StringVar(value="2")
        ctk.CTkEntry(row, textvariable=self.baseline_min_var,
                     width=60).pack(side="left", padx=(0, 2))
        ctk.CTkLabel(row, text="min").pack(side="left", padx=(0, 12))
        ctk.CTkRadioButton(
            row, text="Rolling percentile",
            value="rolling", variable=self.baseline_var,
        ).pack(side="left")
        hint = ctk.CTkLabel(
            row, text="(Rolling window (s) and Baseline percentile in "
                      "Advanced...)",
            text_color="gray", anchor="w", justify="left")
        hint.pack(side="left", fill="x", expand=True, padx=(6, 0))
        wrap_to_width(hint)

        # ---- GCaMP variant picker (drives Suite2p's tau) ----
        row = ctk.CTkFrame(header, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(row, text="GCaMP variant:", width=110,
                     anchor="w").pack(side="left")
        self.gcamp_var = tk.StringVar(value=self.GCAMP_OPTIONS[0][0])
        gcamp_combo = ctk.CTkComboBox(
            row, variable=self.gcamp_var, state="readonly",
            values=[label for label, _tau in self.GCAMP_OPTIONS],
            width=240,
        )
        gcamp_combo.pack(side="left", padx=(0, 8))
        # Optional custom tau override: when non-empty, this scalar wins
        # over the dropdown variant (for indicators not in the preset list,
        # or a rig-calibrated tau). Leave blank to use the dropdown.
        ctk.CTkLabel(row, text="or custom τ (s):", anchor="w").pack(
            side="left", padx=(0, 4))
        self.custom_tau_var = tk.StringVar(value="")
        ctk.CTkEntry(
            row, textvariable=self.custom_tau_var, width=70,
            placeholder_text="blank",
        ).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(
            row,
            text=("Pick the GECI you injected; the chosen variant sets "
                  "the suite2p tau. A custom τ overrides the dropdown."),
            text_color="gray", font=ctk.CTkFont(size=11, slant="italic"),
        ).pack(side="left")

        # ---- Acquisition: frame rate + pixel size (UX audit finding 3) ----
        # Mirrors the fps_override / um_per_pixel params. Filled from the
        # recording's metadata when it loads unless the user typed a
        # value; blank = unknown (Run then asks before using the fallback).
        row = ctk.CTkFrame(header, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(row, text="Frame rate (Hz):", width=110,
                     anchor="w").pack(side="left")
        self.fps_var = tk.StringVar(value="")
        ctk.CTkEntry(row, textvariable=self.fps_var, width=80).pack(
            side="left", padx=(0, 12))
        ctk.CTkLabel(row, text="µm/px:", anchor="w").pack(
            side="left", padx=(0, 4))
        self.umpx_var = tk.StringVar(value="")
        ctk.CTkEntry(row, textvariable=self.umpx_var, width=80).pack(
            side="left", padx=(0, 8))
        self.acq_src_var = tk.StringVar(value="")
        ctk.CTkLabel(row, textvariable=self.acq_src_var, text_color="gray",
                     font=ctk.CTkFont(size=11, slant="italic")).pack(
            side="left")
        # True while the field values came from metadata (not typed), so
        # the next recording's metadata may replace them.
        self._acq_from_md = True
        for _v in (self.fps_var, self.umpx_var):
            _v.trace_add("write", lambda *_a: setattr(
                self, "_acq_from_md", False))

        # Keep rule (UX audit finding 8): the bundled filter can reject
        # most cells on another lab's data; let the user lower the cutoff
        # or fall back to Suite2p's iscell without curating/retraining.
        row = ctk.CTkFrame(header, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(row, text="Keep ROIs by:", width=110,
                     anchor="w").pack(side="left")
        self.keep_source_var = tk.StringVar(value="cell filter")
        ctk.CTkOptionMenu(row, variable=self.keep_source_var,
                          values=["cell filter", "suite2p iscell"],
                          width=130).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(row, text="prob >=").pack(side="left", padx=(0, 4))
        self.keep_thr_var = tk.StringVar(value="0.5")
        ctk.CTkEntry(row, textvariable=self.keep_thr_var, width=60).pack(
            side="left", padx=(0, 8))
        ctk.CTkButton(row, text="Apply to this recording", width=160,
                      command=self._on_apply_keep_rule).pack(
            side="left", padx=(0, 8))
        self.keep_info_var = tk.StringVar(value="")
        ctk.CTkLabel(row, textvariable=self.keep_info_var, text_color="gray",
                     font=ctk.CTkFont(size=11, slant="italic")).pack(
            side="left")

        row = ctk.CTkFrame(header, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=2)
        self.csv_dff_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            row,
            text="Also write filtered dF/F as CSV  "
                 "(column headers = Suite2p ROI ids)",
            variable=self.csv_dff_var,
        ).pack(side="left")

        row = ctk.CTkFrame(header, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=(4, 0))
        self.run_btn = ctk.CTkButton(
            row, text="Run detection + cell filter", width=220,
            command=self._on_run, state="disabled")
        self.run_btn.pack(side="left")
        self.load_btn = ctk.CTkButton(
            row, text="Load existing panels", width=170,
            command=self._on_load_existing, state="disabled")
        self.load_btn.pack(side="left", padx=(6, 0))
        self.summary_btn = ctk.CTkButton(
            row, text="Save summary", width=120,
            command=self._on_save_summary, state="disabled")
        self.summary_btn.pack(side="left", padx=(6, 0))
        self.export_btn = ctk.CTkButton(
            row, text="Export figures", width=130,
            command=self._on_export_figures, state="disabled")
        self.export_btn.pack(side="left", padx=(6, 0))
        self.nwb_btn = ctk.CTkButton(
            row, text="Export NWB", width=110,
            command=self._on_export_nwb, state="disabled")
        self.nwb_btn.pack(side="left", padx=(6, 0))
        ctk.CTkButton(row, text="Advanced...", width=110,
                      command=self._on_advanced).pack(side="left",
                                                      padx=(6, 0))
        ctk.CTkButton(row, text="Edit suite2p settings...", width=180,
                      command=self._on_edit_suite2p_settings).pack(
                          side="left", padx=(6, 0))
        self.progress = ctk.CTkProgressBar(row, mode="indeterminate",
                                           width=200)
        self.progress.pack(side="left", padx=12)
        self.status_var = tk.StringVar(value="Run preprocessing first.")
        ctk.CTkLabel(row, textvariable=self.status_var).pack(side="left")

        # Persistent header showing which recording the panels +
        # popout are currently pointing at. Updated by
        # ``_draw_panels`` whenever a plane0 finishes loading.
        rec_row = ctk.CTkFrame(header, fg_color="transparent")
        rec_row.pack(fill="x", padx=8, pady=(4, 6))
        self.recording_var = tk.StringVar(value="No recording loaded.")
        ctk.CTkLabel(rec_row, textvariable=self.recording_var,
                     font=ctk.CTkFont(size=12, slant="italic")).pack(
            side="left")

        # Log on top with a draggable grip below it -- dragging extends
        # the log down without changing the size of the detection
        # panels beneath. The surrounding scrollable tab body absorbs
        # the extra height. CTkFrame wrap so the height drag actually
        # sticks.
        log_wrap = ctk.CTkFrame(self, fg_color="transparent")
        log_wrap.pack(fill="x", padx=14, pady=(0, 0))
        log_frame = ctk.CTkFrame(log_wrap)
        log_frame.pack(fill="both", expand=True)
        ctk.CTkLabel(log_frame, text="1. Suite2p console",
                     font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=8, pady=(6, 0))
        self.log = ctk.CTkTextbox(
            log_frame, height=180, wrap="word", state="disabled",
            font=ctk.CTkFont(family="Consolas", size=11))
        self.log.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        attach_resize_handle(self, log_wrap, min_height=160)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        body.rowconfigure(0, weight=0)
        body.rowconfigure(1, weight=1)
        body.columnconfigure(0, weight=1, uniform="cols")
        body.columnconfigure(1, weight=1, uniform="cols")

        bg_row = ctk.CTkFrame(body)
        bg_row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        ctk.CTkLabel(bg_row, text="Background image (panels 2 & 3)",
                     font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=8, pady=(6, 0))
        self._bg_radio_holder = ctk.CTkFrame(bg_row, fg_color="transparent")
        self._bg_radio_holder.pack(side="left", fill="x", expand=True,
                                   padx=8, pady=(0, 6))
        ctk.CTkLabel(
            self._bg_radio_holder,
            text="Run detection (or load existing) to choose a background.",
        ).pack(side="left")

        det_frame = ctk.CTkFrame(body)
        det_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 3))
        ctk.CTkLabel(det_frame, text="2. Detected ROIs (raw suite2p output)",
                     font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=8, pady=(6, 0))
        self.det_fig = plt.Figure(figsize=(5, 5), tight_layout=True)
        self.det_ax = self.det_fig.add_subplot(111)
        self.det_ax.set_axis_off()
        self.det_ax.text(0.5, 0.5, "No detection yet", ha="center",
                         va="center", transform=self.det_ax.transAxes)
        self.det_canvas = FigureCanvasTkAgg(self.det_fig, master=det_frame)
        attach_fig_toolbar(self.det_canvas, det_frame)
        self.det_canvas.get_tk_widget().pack(fill="both", expand=True,
                                             padx=6, pady=(0, 6))
        # Click on the "All detected ROIs" panel to open the curation
        # popout. We resolve the clicked ROI via the cached label image
        # (built in ``_redraw_with_bg``) so the popout works on whichever
        # background image the user picked.
        self.det_canvas.mpl_connect("button_press_event",
                                    self._on_det_click)
        self._det_label_img: Optional[np.ndarray] = None
        self._curation_popout: Optional[CurationPopout] = None

        fil_frame = ctk.CTkFrame(body)
        fil_frame.grid(row=1, column=1, sticky="nsew", padx=(3, 0))
        fil_hdr = ctk.CTkFrame(fil_frame, fg_color="transparent")
        fil_hdr.pack(fill="x", padx=8, pady=(6, 0))
        ctk.CTkLabel(fil_hdr, text="3. After cell-filter prediction mask",
                     font=ctk.CTkFont(weight="bold")).pack(side="left",
                                                           anchor="w")
        # ON: paint the kept-ROI overlay; OFF: clean background only.
        # Re-renders from the panel cache (no recompute) and is honoured
        # by the figure export.
        ctk.CTkSwitch(fil_hdr, text="ROI overlay",
                      variable=self._roi_overlay_var,
                      command=self._redraw_with_bg).pack(side="right")
        self.fil_fig = plt.Figure(figsize=(5, 5), tight_layout=True)
        self.fil_ax = self.fil_fig.add_subplot(111)
        self.fil_ax.set_axis_off()
        self.fil_ax.text(0.5, 0.5, "No filter applied yet", ha="center",
                         va="center", transform=self.fil_ax.transAxes)
        self.fil_canvas = FigureCanvasTkAgg(self.fil_fig, master=fil_frame)
        attach_fig_toolbar(self.fil_canvas, fil_frame)
        self.fil_canvas.get_tk_widget().pack(fill="both", expand=True,
                                             padx=6, pady=(0, 6))
        # Click on the kept-ROI panel to curate the same way Panel 2 does.
        # The cached label image only contains kept ROIs, so background
        # pixels and rejected ROIs are silent no-ops.
        self.fil_canvas.mpl_connect("button_press_event",
                                    self._on_fil_click)
        self._fil_label_img: Optional[np.ndarray] = None

    # -- Handlers -----------------------------------------------------------

    def _browse_ckpt(self) -> None:
        path = filedialog.askopenfilename(
            title="Select cell-filter checkpoint",
            filetypes=[("PyTorch", "*.pt"), ("All files", "*.*")])
        if path:
            self.ckpt_var.set(path)

    def _set_acq_fields(self, fps, um_px, source: str) -> None:
        """Programmatic fill of the frame-rate / µm-per-px fields."""
        self.fps_var.set(f"{float(fps):g}" if fps else "")
        self.umpx_var.set(f"{float(um_px):g}" if um_px else "")
        self.acq_src_var.set(source)
        self._acq_from_md = True

    def _on_preprocess_result(self, result: PreprocessResult) -> None:
        if self._acq_from_md or not self.fps_var.get().strip():
            from ...core import acquisition
            md = acquisition.recording_metadata(result.out_dir)
            self._set_acq_fields(
                md.get("fps"), md.get("um_per_px"),
                f"from {md['source']}" if md.get("fps") else
                "frame rate not in the file - enter it")
        self.recording_var.set(
            f"Recording: {result.out_dir.name} (not detected yet)")
        self.run_btn.configure(state="normal")
        existing = candidate_plane0(result)
        if existing is not None and plane0_has_outputs(existing):
            self.load_btn.configure(state="normal")
            self.status_var.set(
                f"Ready: {result.out_dir.name}  "
                f"(existing detection at {existing} - 'Load existing' "
                f"will render without re-running)")
        else:
            self.load_btn.configure(state="disabled")
            self.status_var.set(
                f"Ready: {result.out_dir.name}  "
                f"({result.shape_yx[0]}x{result.shape_yx[1]})")

    def _on_load_existing(self) -> None:
        result = self.state.result
        if result is None:
            messagebox.showerror(
                "Missing input",
                "Run preprocessing first so I know which folder to load.")
            return
        plane0 = candidate_plane0(result)
        if not plane0_has_outputs(plane0):
            messagebox.showerror(
                "No data",
                f"Expected stat.npy / ops.npy at:\n{plane0}\n"
                f"Run detection first.")
            return
        self._append_log(
            f"--- Loading existing panels from {plane0} ---")
        self.status_var.set("Loading existing panels...")
        self._final_plane0 = plane0
        try:
            self._draw_panels(plane0)
            self.status_var.set(f"Loaded -> {plane0}")
        except Exception as e:
            self.status_var.set(f"Render failed: {e}")
            self._append_log(f"[GUI] render error: {e}\n"
                             f"{traceback.format_exc()}")
            return
        try:
            self.state.set_plane0(plane0)
        except Exception as e:
            self._append_log(f"[GUI] plane0 publish error: {e}")

    def _acq_fields_to_params(self) -> Optional[str]:
        """Copy the frame-rate / µm-per-px fields into ``_params`` (blank
        -> 0 = unset). Returns an error message for a bad entry."""
        for var, key, label in ((self.fps_var, "fps_override", "Frame rate"),
                                (self.umpx_var, "um_per_pixel", "µm/px")):
            raw = var.get().strip()
            try:
                val = float(raw) if raw else 0.0
                if val < 0:
                    raise ValueError
            except ValueError:
                return f"{label} must be a positive number (got {raw!r})."
            self._params[key] = val
        raw = self.keep_thr_var.get().strip()
        try:
            thr = float(raw)
            if not 0.0 <= thr <= 1.0:
                raise ValueError
        except ValueError:
            return f"Cell prob threshold must be between 0 and 1 (got {raw!r})."
        self._params["cellfilter_threshold"] = thr
        self._params["cellfilter_source"] = self.keep_source_var.get()
        return None

    def _acq_fields_from_params(self) -> None:
        """Show ``_params``' frame rate / µm-per-px in the fields; a set
        (non-zero) value counts as typed, so metadata won't replace it."""
        fps = float(self._params.get("fps_override", 0) or 0)
        um = float(self._params.get("um_per_pixel", 0) or 0)
        self._set_acq_fields(fps, um, "set by you" if fps or um else "")
        self._acq_from_md = not (fps or um)
        self.keep_thr_var.set(
            f"{float(self._params.get('cellfilter_threshold', 0.5)):g}")
        self.keep_source_var.set(
            self._params.get("cellfilter_source", "cell filter"))

    def _update_keep_info(self, plane0: Path, keep: np.ndarray) -> None:
        """'kept 46/138 (33%) · Suite2p iscell 113', with a warning when the
        cell filter keeps far fewer than Suite2p's own classifier."""
        kept, total = int(keep.sum()), int(keep.size)
        text = f"kept {kept}/{total} ({100 * kept / max(total, 1):.0f}%)"
        try:
            n_is = int((np.load(plane0 / "iscell.npy")[:, 0] > 0).sum())
        except Exception:
            n_is = None
        if n_is is not None:
            text += f" · iscell {n_is}"
            if kept < 0.5 * n_is:
                text += " - low: try a lower prob or 'suite2p iscell'"
                self._append_log(
                    f"[GUI] Cell filter kept {kept} ROIs, under half of "
                    f"Suite2p's iscell ({n_is}); try a lower prob or "
                    f"the 'suite2p iscell' keep rule.")
        self.keep_info_var.set(text + " ")  # Tk clips the last italic glyph

    def _on_apply_keep_rule(self) -> None:
        """Re-apply the keep rule to the loaded recording (no CNN re-run)
        and regenerate the filtered dF/F for Tabs 4-8."""
        c = self._panel_cache
        if c is None:
            messagebox.showinfo("No recording", "Run or load detection first.")
            return
        plane0 = Path(c["plane0"])
        err = self._acq_fields_to_params()
        if err:
            messagebox.showerror("Invalid setting", err)
            return
        if not messagebox.askyesno(
                "Apply keep rule",
                "This replaces the current kept-ROI set (including any "
                "ROIs you promoted by hand) and regenerates the filtered "
                "dF/F. Stages after Tab 3 need re-running. Continue?"):
            return
        from ...core import detection_run
        try:
            info = detection_run.reapply_keep_rule(
                plane0, size_outlier_z=float(self._params.get(
                    "size_outlier_z", SIZE_OUTLIER_Z)),
                **detection_run.keep_rule_kwargs(self._params))
        except Exception as e:
            messagebox.showerror("Keep rule failed", str(e))
            return
        self._append_log(f"[GUI] keep rule applied: kept {info['kept']}/"
                         f"{info['total']}")
        self._on_iscell_flipped(-1, -1)  # redraw + regenerate filtered dF/F
        c = self._panel_cache
        if c is not None:
            self._update_keep_info(plane0, c["keep"])

    def _on_advanced(self) -> None:
        self._acq_fields_to_params()  # a bad entry is reported on Run
        if open_advanced(self, "Suite2p Detection - Advanced parameters",
                         self.PARAM_SPEC, self._params):
            self._acq_fields_from_params()
            self._append_log(
                "[GUI] Advanced parameters updated. Re-run detection "
                "to apply.")

    def _on_edit_suite2p_settings(self) -> None:
        """Open the popout that edits the underlying suite2p 1.0 settings.

        Unlike the Advanced... dialog (which exposes the curated
        ``PARAM_SPEC`` subset Calliope cares about), this popout shows
        every leaf in the nested suite2p settings tree. Edits are
        merged on top of :func:`calliope_settings.build_base_settings`
        and persist for the session via ``self._settings_override``.
        """
        from ...core import calliope_settings as _cs
        base = _cs.build_base_settings()
        specs, flat = _cs.flatten_settings_to_specs(
            base, current=self._settings_override or None,
        )
        if not open_advanced(
                self, "Edit suite2p settings (deep merge on top of defaults)",
                specs, flat):
            return
        new_overrides = _cs.nest_flat_values(flat, base)
        if new_overrides == self._settings_override:
            self._append_log(
                "[GUI] suite2p settings: no changes from current overrides.")
            return
        self._settings_override = new_overrides
        if not new_overrides:
            self._append_log(
                "[GUI] suite2p settings reset to in-source defaults.")
        else:
            self._append_log(
                f"[GUI] suite2p settings updated "
                f"({count_leaves(new_overrides)} overrides). "
                "Re-run detection to apply.")

    def _on_run(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            messagebox.showinfo("Busy", "Detection is already running.")
            return
        if self._archive_job is not None and self._archive_job.running():
            messagebox.showinfo(
                "Busy", "Still archiving the previous run's raw data. "
                "Wait for it to finish before starting another detection.")
            return
        result = self.state.result
        if result is None:
            messagebox.showerror("Missing input", "Run preprocessing first.")
            return

        ckpt_path = self.ckpt_var.get().strip()
        ckpt_present = bool(ckpt_path) and Path(ckpt_path).exists()
        if not ckpt_present:
            self._append_log(
                f"[GUI] No cell-filter checkpoint at {ckpt_path}; "
                "the third panel will fall back to suite2p's iscell.")

        err = self._acq_fields_to_params()
        if err:
            messagebox.showerror("Invalid acquisition setting", err)
            return
        in_batch = getattr(getattr(self.winfo_toplevel(), "batch_tab", None),
                           "_batch_active", False)
        if not in_batch:
            # A one-off run keeps the original files and data.bin; only
            # batch archives (UX audit finding 15). The batch sets this
            # key itself on every stage, so a value it left behind must
            # not leak into an interactive run.
            self._params["archive_post_detection"] = False
        if not self._params.get("fps_override") and not in_batch:
            from ...core import acquisition
            from ...core.calliope_settings import DEFAULT_FPS
            if not acquisition.recording_metadata(
                    result.out_dir).get("fps") and not messagebox.askyesno(
                    "Frame rate unknown",
                    f"No frame rate was found in the recording and none "
                    f"is set.\n\nRun assuming {DEFAULT_FPS:g} Hz? Every event "
                    f"time and duration will be wrong if your acquisition "
                    f"rate differs.\n\nChoose No to enter it in 'Frame rate "
                    f"(Hz)' first."):
                return

        # Cellpose model preflight (UX audit finding 9): know about a
        # missing model now, not after registration + Sparsery.
        from ...core.suite2p_pipeline import cellpose_model_problem
        problem = cellpose_model_problem(
            {**spec_defaults(self.PARAM_SPEC), **self._params})
        if problem and "not found" in problem:
            # In a batch a modal would leave the queue waiting forever.
            if in_batch and report_stage_error(self.state, problem):
                return
            messagebox.showerror("Cellpose model", problem)
            return
        if problem and not in_batch and not messagebox.askyesno(
                "Cellpose model download",
                f"{problem}\n\nDownload it during this run? Choose No to "
                f"cancel; to run without it, untick 'Run Cellpose pass' "
                f"and 'Cellpose-SAM second pass on Vcorr' in Advanced "
                f"(Sparsery only)."):
            return

        baseline_mode = self.baseline_var.get()
        baseline_min = 2.0
        if baseline_mode == "first_n":
            try:
                baseline_min = float(self.baseline_min_var.get().strip())
                if baseline_min <= 0:
                    raise ValueError("must be > 0")
            except ValueError as e:
                messagebox.showerror(
                    "Invalid baseline",
                    f"First-N-minute baseline must be a positive number "
                    f"(got {self.baseline_min_var.get()!r}): {e}")
                return

        # Resolve the GCaMP picker into a tau scalar. Picker rows are
        # ``(label, tau)`` pairs; we look up the user-chosen label.
        gcamp_label = self.gcamp_var.get()
        tau_override, matched_label, match_kind = self._resolve_gcamp_tau(
            gcamp_label)
        # A non-blank custom tau wins over the dropdown variant. Validate
        # it as a positive float; bail loudly on garbage rather than
        # silently falling back to the variant tau.
        custom_tau_raw = self.custom_tau_var.get().strip()
        if custom_tau_raw:
            try:
                custom_tau = float(custom_tau_raw)
                if custom_tau <= 0:
                    raise ValueError("tau must be positive")
            except ValueError as e:
                messagebox.showerror(
                    "Invalid custom τ",
                    f"Custom τ must be a positive number of seconds "
                    f"(got {custom_tau_raw!r}): {e}. Clear the field to "
                    f"use the GCaMP dropdown instead.")
                return
            self._append_log(
                f"[GUI] Custom τ override: {custom_tau} s "
                f"(dropdown variant {gcamp_label!r} ignored)")
            tau_override = custom_tau
        elif match_kind == "exact":
            self._append_log(
                f"[GUI] GCaMP variant: {gcamp_label} -> tau={tau_override}")
        elif match_kind == "variant":
            # The label string is from a previous schema (e.g. an old batch
            # CSV with ``"GCaMP8m  (tau = 0.137 s)"`` from before the
            # 2026-05-26 tau update). Snap to the current canonical label,
            # log loudly so the user knows the saved selection was
            # migrated, and update the StringVar so the GUI reflects the
            # new label after this run.
            self._append_log(
                f"[GUI] GCaMP variant: {gcamp_label!r} not in current "
                f"dropdown; matched variant code -> using "
                f"{matched_label!r} (tau={tau_override}). Update your "
                f"saved batch CSV / preferences to use the new label.")
            try:
                self.gcamp_var.set(matched_label)
            except Exception:
                pass
        else:
            self._append_log(
                f"[GUI] GCaMP variant: {gcamp_label!r} unrecognised; "
                f"falling back to {self.GCAMP_OPTIONS[0][0]!r} "
                f"(tau={tau_override}). Pick a variant from the dropdown.")

        tiff_folder = result.out_dir
        save_folder = result.out_dir / "detection"
        rec_id = result.out_dir.name

        self.run_btn.configure(state="disabled")
        self.progress.start()
        self.status_var.set("Running...")
        self._append_log(
            f"--- Starting detection on {tiff_folder.name} "
            f"(save -> {save_folder}) ---")
        self._final_plane0 = None

        def worker():
            try:
                self._run_pipeline(
                    tiff_folder=tiff_folder,
                    save_folder=save_folder,
                    ckpt_path=(ckpt_path if ckpt_present else None),
                    rec_id=rec_id,
                    baseline_mode=baseline_mode,
                    baseline_min=baseline_min,
                    tau_override=tau_override,
                    raw_paths=getattr(result, "raw_paths", None),
                    gcamp_label=gcamp_label,
                )
                self._log_queue.put(("done", None))
            except Exception as e:
                self._log_queue.put(
                    ("error", f"{e}\n{traceback.format_exc()}"))

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()

    # -- Worker -------------------------------------------------------------

    def _run_pipeline(
        self,
        tiff_folder: Path,
        save_folder: Path,
        ckpt_path: Optional[str],
        rec_id: str,
        baseline_mode: str,
        baseline_min: float,
        tau_override: float = 1.0,
        raw_paths=None,
        gcamp_label: Optional[str] = None,
    ) -> None:
        writer = QueueWriter(self._log_queue)
        # PARAM_SPEC defaults fill any key missing from _params, so the
        # spec stays the single source of the GUI's defaults.
        params = {**spec_defaults(Suite2pTab.PARAM_SPEC), **self._params}
        # Frame rate / pixel size from the recording's metadata when left at 0
        # (UX audit finding 3); drives suite2p fs, dF/F, z-drift and scale.
        from ...core import acquisition
        params = acquisition.fill_from_metadata(
            params, tiff_folder,
            log=lambda m: self._log_queue.put(("log", m)))
        sparsery_ops = {
            "high_pass":         params["high_pass"],
            "preclassify":       params["preclassify"],
            "smooth_sigma":      params["smooth_sigma"],
            "sparse_mode":       True,
            "spatial_scale":     params["spatial_scale"],
            "threshold_scaling": params["threshold_scaling"],
            "max_iterations":    params["max_iterations"],
        }
        cellpose_cfg = {
            "cellpose_model_type":
                params.get("cellpose_model_type", "cyto2"),
            "cellpose_diameter":
                params.get("cellpose_diameter", 0),
            "cellpose_max_area_factor":
                float(params.get("cellpose_max_area_factor", 4.0)),
            "cellpose_flow_threshold":
                params.get("cellpose_flow_threshold", 0.8),
            "cellpose_cellprob_threshold":
                params.get("cellpose_cellprob_threshold", -1.0),
            "cellpose_channel_input": "meanImg",
            "cellpose_enabled": bool(params.get("cellpose_enabled", True)),
            "cellpose_model_path": str(params.get("cellpose_model_path", "")
                                       or ""),
        }
        hard_cap = int(params.get("hard_cap", 60000))
        max_overlap = float(params.get("max_overlap", 0.3))
        # FPS override -> suite2p ``fs`` (deconvolution timing and the
        # ``ops.npy['fs']`` every downstream tab reads). 0 means "no
        # override": suite2p keeps its base-settings fs.
        fps_override = float(params.get("fps_override", 0.0) or 0.0)

        # Tier 2 #13 Cellpose-SAM second pass on Vcorr. Off by default
        # because (a) it requires cellpose >= 4.0 which not every box
        # has and (b) the SAM checkpoint is ~1 GB. When the user checks
        # the box, build a config that mirrors the primary cellpose
        # settings but with model_type='cpsam' + channel_input='Vcorr'.
        # The runner persists/streams Vcorr next to the shared
        # registration so run_cellpose_pass can pick it up.
        enable_sam = bool(params.get("enable_sam_vcorr_pass", False))
        sam_cfg = None
        if enable_sam:
            sam_cfg = {
                "cellpose_model_type": "cpsam",
                "cellpose_channel_input": "Vcorr",
                "cellpose_diameter": params.get("cellpose_diameter", 0),
                "cellpose_max_area_factor":
                    float(params.get("cellpose_max_area_factor", 4.0)),
                "cellpose_flow_threshold": float(
                    params.get("sam_flow_threshold", 0.8)),
                "cellpose_cellprob_threshold": float(
                    params.get("sam_cellprob_threshold", -1.0)),
            }

        # This worker thread's prints only: contextlib.redirect_stdout would
        # swap sys.stdout for the whole process and swallow every other
        # thread's prints (batch status lines) for the length of the run.
        with redirect_thread_output(writer):
            print("[GUI] running sparse_plus_cellpose in a child process...")
            from ...core import sparse_plus_cellpose as spc
            from ...core.offload import call_in_child
            # Child process, not this thread: registration + detection can
            # exhaust RAM, and an OS out-of-memory kill must take down the
            # worker rather than the whole GUI (UX audit finding 1).
            final_plane0 = Path(call_in_child(spc.run_offload, dict(
                tiff_folder=str(tiff_folder),
                save_folder=str(save_folder),
                # path_to_ops omitted: in-source defaults from
                # calliope.core.calliope_settings are used. The popout's
                # settings_override layers on top.
                sparsery_ops=sparsery_ops,
                cellpose_cfg=cellpose_cfg,
                hard_cap=hard_cap,
                max_overlap=max_overlap,
                tau_override=tau_override,
                fps_override=(fps_override if fps_override > 0 else None),
                # Per-session overrides from the "Edit suite2p settings..."
                # popout. Empty dict means no overrides.
                settings_override=(self._settings_override
                                   or None),
                enable_sam_vcorr_pass=enable_sam,
                sam_vcorr_cfg=sam_cfg,
                verbose=True,
            ), on_progress=print, died_hint=(
                "Detection most likely ran out of memory. Lower batch_size "
                "(and nbins) in 'Edit suite2p settings...' and re-run.")))
            print(f"[GUI] suite2p plane0 -> {final_plane0}")
            self._log_queue.put(("plane0", final_plane0))

            # Stamp what the core extraction stage cannot know into
            # meta.json: the GUI's GCaMP variant label and the Sparsery
            # spatial_scale this run asked for (0 = suite2p auto), so a
            # re-detect with a forced scale is reproducible. Best-effort --
            # a metadata failure never sinks the run.
            self._stamp_run_meta(final_plane0, sparsery_ops, gcamp_label)

            self._stamp_pix_to_um(final_plane0, params)

            self._run_dff(final_plane0, baseline_mode, baseline_min,
                          params=params)

            if ckpt_path:
                print("[GUI] running cell-filter prediction...")
                from ...core.detection_run import keep_rule_kwargs
                self._run_cellfilter(
                    final_plane0, ckpt_path, rec_id,
                    size_outlier_z=float(params.get(
                        "size_outlier_z", SIZE_OUTLIER_Z)),
                    **keep_rule_kwargs(params))
                print("[GUI] predicted_cell_mask.npy written")

            self._run_filtered_dff(final_plane0)

            # Post-detection z-drift QC (detection only): writes
            # zdrift_pc1.csv + zdrift_qc.png and stamps meta.json.
            if bool(params.get("zdrift_qc", True)):
                try:
                    from ...core import utils, zdrift
                    _zfps = float(params.get("fps_override", 0.0) or 0.0)
                    if _zfps <= 0:
                        _zfps = float(
                            utils.get_fps_from_notes(str(final_plane0)))
                    zinfo = zdrift.detect_zdrift(final_plane0, fps=_zfps)
                    if zinfo.get("detected"):
                        print(f"[GUI] z-drift QC: {zinfo['n_steps']} "
                              f"step(s) flagged -> zdrift_qc.png")
                except Exception as _ze:
                    print(f"[GUI] z-drift QC failed: {_ze}")

            # Defer prune + raw-TIFF compression to a child process,
            # launched from the main thread in ``_on_done`` (the zstd
            # level-19 archive is slow and would freeze the GUI here).
            # Stash the context for that launcher.
            self._pending_archive = {
                "save_folder": str(save_folder),
                "params": params,
                "raw_paths": raw_paths,
                "plane0": str(final_plane0),
            }

    @staticmethod
    def _stamp_run_meta(plane0: Path, sparsery_ops: dict,
                        gcamp_label: Optional[str]) -> None:
        """Record GUI-side detection provenance in ``meta.json``.

        The core extraction stage stamps tau / neuropil coefficient /
        threshold_scaling itself; this adds the two values only the
        caller knows: the GCaMP variant *label* and the Sparsery
        ``spatial_scale`` the run requested (0 = suite2p auto, 1-4 =
        forced). Best-effort: a metadata failure never sinks the run.
        """
        sections: dict = {
            "detection": {
                "spatial_scale": int(sparsery_ops.get("spatial_scale", 0)
                                     or 0),
            },
        }
        if gcamp_label:
            sections["extraction"] = {"gcamp_variant_label": gcamp_label}
        try:
            from ...core import recording_meta
            recording_meta.update_meta(plane0, **sections)
        except Exception as _e:
            print(f"[GUI] could not stamp meta.json: {_e}")

    def _stamp_pix_to_um(self, plane0: Path, params: dict) -> None:
        """Write the resolved µm-per-pixel to
        ``plane0/calliope_calibration.npy``.

        Thin wrapper over :func:`calliope.core.detection_run.stamp_pix_to_um`
        (the one implementation the headless path also uses). Tabs 6 and 7
        read the value back through ``utils.load_pix_to_um`` to render
        spatial axes in µm. Direct µm/px wins over scope zoom; skipped when
        both are 0.
        """
        from ...core import detection_run
        zoom = params.get("scope_zoom", 0.0) or None
        um_px = params.get("um_per_pixel", 0.0) or None
        if zoom is None and um_px is None:
            return
        resolved = detection_run.stamp_pix_to_um(plane0, params)
        if resolved is None:
            print(f"[GUI] pix_to_um: could not resolve a calibration for "
                  f"{plane0} (missing plane outputs or invalid values); "
                  "skipping calibration stamp")
            return
        source = "direct µm/px" if um_px is not None else f"zoom {zoom}"
        print(f"[GUI] pix_to_um = {resolved:.4f} µm/px (source: {source})")

    def _run_dff(
        self, plane0: Path, baseline_mode: str, baseline_min: float,
        params: Optional[dict] = None,
    ) -> None:
        """dF/F for every Suite2p ROI.

        Delegates to :func:`calliope.core.detection_run.compute_dff_memmaps`
        so the GUI and headless paths share one implementation, including
        the ``meta.json`` ``dff`` / ``extraction`` provenance stamp that
        the NWB exporter reads. Writes::

            plane0/r0p7_dff.memmap.float32          (T, N)

        Tries the GPU path first when ``use_gpu_dff`` is on and the
        baseline mode is 'first_n'; otherwise (or on GPU failure) CPU.
        The core helper reports the reason for any CPU fallback through
        ``progress_cb``, so it lands in the GUI log.
        """
        from ...core import detection_run
        params = dict(self._params if params is None else params)
        fps_override = float(params.get("fps_override", 0.0) or 0.0)
        if fps_override > 0:
            print(f"[GUI] FPS override active: {fps_override:.4f} Hz")
        print(f"[GUI] dF/F: {baseline_mode} baseline"
              + (f" ({baseline_min:g} min)" if baseline_mode == "first_n"
                 else f" (win={float(params.get('win_sec', 45.0)):g}s)")
              + f", pct={int(params.get('perc', 10))}, "
              f"neuropil r={float(params.get('neuropil_coef', 0.7)):.2f}")
        t0 = time.time()
        info = detection_run.compute_dff_memmaps(
            plane0, params,
            baseline_mode=baseline_mode, baseline_min=baseline_min,
            progress_cb=lambda msg: print(f"[GUI] {msg}"),
        )
        print(f"[GUI] r0p7_dff memmap "
              f"written via {info.get('path', '?').upper()} "
              f"(fps={float(info.get('fps', 0.0)):g} Hz, "
              f"{time.time() - t0:.1f}s)")

    def _run_filtered_dff(self, plane0: Path) -> None:
        """Slice r0p7_dff.memmap.float32 down to ROIs that pass the
        cell-filter mask (or suite2p iscell as a fallback) and write
        r0p7_filtered_dff.memmap.float32 + the frozen
        r0p7_cell_mask_bool.npy (authoritative for every filtered reader)
        and their generation stamp, via
        ``detection_run.compute_filtered_dff``.
        """
        from ...core import detection_run
        F = np.load(plane0 / "F.npy", mmap_mode="r")
        N_total, T = F.shape
        out = detection_run.compute_filtered_dff(plane0)
        mask = np.load(plane0 / "r0p7_cell_mask_bool.npy")
        N_kept = int(mask.sum())
        if out is None:
            print("[GUI] filtered dF/F: 0 ROIs survive the mask; "
                  "skipping filtered memmap")
            return
        print(f"[GUI] r0p7_filtered_dff.memmap.float32 written "
              f"(T={T}, N_kept={N_kept}/{N_total})  "
              f"+ r0p7_cell_mask_bool.npy")

        if self.csv_dff_var.get():
            self._write_filtered_dff_csv(plane0, T=T, mask=mask)

    def _write_filtered_dff_csv(self, plane0: Path, *, T: int,
                                mask: np.ndarray) -> None:
        """Mirror r0p7_filtered_dff.memmap.float32 to a CSV with one column
        per kept ROI, headed by its Suite2p ROI index (``roi_<i>``)."""
        import pandas as pd

        filtered_path = plane0 / "r0p7_filtered_dff.memmap.float32"
        csv_path = plane0 / "r0p7_filtered_dff.csv"
        N_kept = int(mask.sum())
        s2p_ids = np.where(mask)[0].astype(int)
        headers = [f"roi_{int(i)}" for i in s2p_ids]

        filt = np.memmap(str(filtered_path), dtype="float32", mode="r",
                         shape=(T, N_kept))
        from ...core import utils
        chunk = max(1, min(T, utils.DFF_TIME_CHUNK))
        first = True
        for t0 in range(0, T, chunk):
            t1 = min(T, t0 + chunk)
            chunk_df = pd.DataFrame(
                np.asarray(filt[t0:t1, :]),
                columns=headers,
                index=np.arange(t0, t1),
            )
            chunk_df.index.name = "frame"
            chunk_df.to_csv(
                csv_path,
                mode="w" if first else "a",
                header=first,
                float_format="%.6g",
            )
            first = False
        del filt
        print(f"[GUI] {csv_path.name} written "
              f"({T} frames, {N_kept} ROIs, Suite2p ids in headers)")

    def _run_cellfilter(
        self, plane0: Path, ckpt_path: str, rec_id: str,
        size_outlier_z: float = SIZE_OUTLIER_Z, **keep_rule,
    ) -> None:
        """Score every ROI with the cell-filter CNN. Delegates to
        :func:`calliope.core.detection_run.predict_cell_filter` (shared
        with the headless path; it also frees the model's VRAM before
        the next recording's suite2p run)."""
        import torch
        from ...core import detection_run

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  device: {device}   ckpt: {ckpt_path}")
        detection_run.predict_cell_filter(
            plane0, ckpt_path, rec_id, size_outlier_z=size_outlier_z,
            **keep_rule)

    # -- Log queue + completion --------------------------------------------

    def _on_plane0_payload(self, payload) -> None:
        # Worker thread ships the final ``plane0`` path through the
        # queue; capture it for ``_on_done`` to consume.
        self._final_plane0 = Path(payload)

    def _append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _on_done(self) -> None:
        plane0 = self._final_plane0
        if plane0 is None:
            self.progress.stop()
            self.run_btn.configure(state="normal")
            self.status_var.set("Done (no plane0 returned).")
            return
        # Draw the panels now (fast) so results appear immediately, then
        # hand the slow prune + raw-compression archive to a child
        # process so it can't freeze the GUI. ``set_plane0`` (the batch
        # advance signal) is published only after the archive finishes
        # in ``_on_archive_done`` -- same ordering as when archiving ran
        # inline at the end of the worker.
        try:
            self._draw_panels(plane0)
        except Exception as e:
            self.status_var.set(f"Render failed: {e}")
            self._append_log(f"[GUI] render error: {e}\n"
                             f"{traceback.format_exc()}")

        ctx = self._pending_archive
        if ctx is None:
            # No archive context (shouldn't happen from a detection run);
            # finish immediately so the run never hangs.
            self._finish_detection(plane0)
            return

        if ctx["params"].get("archive_post_detection", True):
            self.status_var.set("Detection complete -- archiving raw data "
                                "(compressing) in the background...")
            self._append_log("[GUI] archiving raw data in a background "
                             "process (GUI stays responsive)...")
        else:
            self.status_var.set("Detection complete -- tidying up "
                                "intermediates...")
        from ...core.offload import run_offloaded
        from ...core import detection_run as _dr
        self._archive_job = run_offloaded(
            self, self._log_queue, _dr.archive_offload,
            args=(ctx["save_folder"], ctx["params"]),
            kwargs=dict(raw_paths=ctx["raw_paths"], plane0_str=ctx["plane0"]),
            done_kind="archive_done", error_kind="archive_error",
            progress_kind="log", poll_ms=self.POLL_MS)

    def _finish_detection(self, plane0: Path) -> None:
        """Stop the spinner, re-enable Run, and publish ``plane0`` (the
        batch-advance signal). Called once the archive completes (or is
        skipped / fails) so the row finishes only after archiving."""
        self._pending_archive = None
        self._archive_job = None
        self.progress.stop()
        self.run_btn.configure(state="normal")
        self.status_var.set(f"Done -> {plane0}")
        try:
            self.state.set_plane0(plane0)
        except Exception as e:
            self._append_log(f"[GUI] plane0 publish error: {e}")

    def _on_archive_done(self, payload) -> None:
        self._append_log("[GUI] archive complete.")
        for s in (payload or {}).get("skipped_in_place") or []:
            self._append_log(f"[GUI] not compressed (kept as it is): {s}")
        plane0 = self._final_plane0
        if plane0 is not None:
            self._finish_detection(plane0)

    def _on_archive_error(self, payload) -> None:
        # Archiving is best-effort -- a compression failure must NOT block
        # the pipeline (matches the old inline behaviour, which swallowed
        # archive errors). Log it and still publish plane0 so batch
        # advances and downstream stages run.
        first = str(payload).split("\n", 1)[0]
        self._append_log(f"[archive] step failed (continuing): {first}")
        plane0 = self._final_plane0
        if plane0 is not None:
            self.status_var.set(f"Done (archive failed) -> {plane0}")
            self._pending_archive = None
            self._archive_job = None
            try:
                self.state.set_plane0(plane0)
            except Exception as e:
                self._append_log(f"[GUI] plane0 publish error: {e}")
            self.progress.stop()
            self.run_btn.configure(state="normal")

    def _on_error(self, msg: str) -> None:
        self.progress.stop()
        self.run_btn.configure(state="normal")
        self.status_var.set("Error.")
        self._append_log(f"ERROR: {msg}")
        if report_stage_error(self.state, msg):
            return
        messagebox.showerror("Detection failed", msg.split("\n", 1)[0])

    # -- Panel rendering ----------------------------------------------------

    def _draw_panels(self, plane0: Path) -> None:
        # Load ops only to extract the handful of 2D background images we
        # actually display. Suite2p 1.0's reg_outputs.npy / detect_outputs.npy
        # carry the preview images we want (mean, max_proj, refImg, Vcorr,
        # ...). load_plane_view merges them into a flat dict; pull just the
        # ndarrays in KNOWN_BG_IMAGES (cast to float32 once, since that's
        # the dtype the renderer needs) and let the rest fall out of scope
        # at the end of this function.
        from ...core import utils as core_utils
        view = core_utils.load_plane_view(plane0)
        bg_images: dict[str, np.ndarray] = {}
        for key, _label in self.KNOWN_BG_IMAGES:
            img = view.get(key)
            if isinstance(img, np.ndarray) and img.ndim == 2:
                bg_images[key] = np.ascontiguousarray(img, dtype=np.float32)
        # Curation popout reads the full set of background images
        # plus yrange / xrange for the max-projection padder; cache
        # whichever fields the recording happens to carry so the
        # popout can paint one panel per available background and
        # the rest of the view dict can be released.
        _ops_view_keys = (
            tuple(k for k, _ in self.KNOWN_BG_IMAGES)
            + ("maxImg", "yrange", "xrange")
        )
        ops_view = {
            k: view.get(k) for k in _ops_view_keys
            if view.get(k) is not None
        }
        del view  # release every other field

        stat = np.load(plane0 / "stat.npy", allow_pickle=True)
        n_total = len(stat)

        keep = load_keep_mask(plane0, n_total)
        prob_path = plane0 / "predicted_cell_prob.npy"
        probs = (np.load(prob_path).astype(np.float32)
                 if prob_path.exists() else None)

        self._panel_cache = dict(
            plane0=plane0, bg_images=bg_images, stat=stat,
            n_total=n_total, keep=keep, probs=probs, ops_view=ops_view,
        )
        self._update_keep_info(plane0, keep)
        if self._acq_from_md or not self.fps_var.get().strip():
            # A loaded run: show the rate / pixel size it was run with
            # (blank fields read as "unknown" on the next Run).
            self._set_acq_fields(core_utils.ops_fs(plane0),
                                 core_utils.load_pix_to_um(plane0),
                                 "from this run")
        pipe_n = self._pipeline_kept_n(plane0, n_total)
        if pipe_n is not None and pipe_n != int(keep.sum()):
            self._append_log(
                f"[GUI] Keep-mask drift: the cell filter now keeps "
                f"{int(keep.sum())} ROIs, but the filtered dF/F that Tabs "
                f"4-8 read holds {pipe_n}. Re-run 'Filtered dF/F' (and the "
                f"stages after it) to resync.")

        from ...core.utils import infer_recording_id
        try:
            rec_id = infer_recording_id(plane0)
        except Exception:
            rec_id = plane0.parent.name
        self.recording_var.set(f"Recording: {rec_id}    plane0: {plane0}")

        self._populate_bg_radios(bg_images)
        self._redraw_with_bg()

        self.summary_btn.configure(state="normal")
        self.export_btn.configure(state="normal")
        self.nwb_btn.configure(state="normal")
        try:
            self._write_summary(plane0, stat, keep, probs)
        except Exception as e:
            self._append_log(f"[GUI] summary write failed: {e}")

    def _populate_bg_radios(self, bg_images: dict) -> None:
        for w in self._bg_radio_holder.winfo_children():
            w.destroy()

        available = [(key, label) for key, label in self.KNOWN_BG_IMAGES
                     if key in bg_images]

        if not available:
            ctk.CTkLabel(self._bg_radio_holder,
                         text="(no 2D images in ops.npy)").pack(side="left")
            return

        keys = {k for k, _ in available}
        if self._bg_var.get() not in keys:
            self._bg_var.set(self.DEFAULT_BG_KEY
                             if self.DEFAULT_BG_KEY in keys
                             else available[0][0])

        for key, label in available:
            ctk.CTkRadioButton(
                self._bg_radio_holder, text=label, value=key,
                variable=self._bg_var,
                command=self._on_bg_changed,
            ).pack(side="left", padx=(0, 10))

    def _on_bg_changed(self) -> None:
        if self._panel_cache is not None:
            self._redraw_with_bg()

    def _on_det_click(self, event) -> None:
        """Resolve the clicked ROI on the "All detected ROIs" panel
        and open / refocus the curation popout.

        Skips left-clicks while the matplotlib navigation toolbar is in
        a pan/zoom mode (so dragging a zoom rectangle doesn't open the
        popout) and ignores any click outside ``det_ax``.
        """
        self._handle_panel_click(
            event, self.det_ax, self.det_canvas, self._det_label_img,
            empty_status="No ROI at pixel ({x}, {y}); click on a "
                         "coloured ROI patch.",
        )

    def _on_fil_click(self, event) -> None:
        """Same as ``_on_det_click`` but for Panel 3 (kept ROIs only).

        The cached label image zeroes out rejected ROIs, so clicks on
        non-kept pixels fall through to the background-hint status
        message without opening the popout. The popout itself shows
        any ROI the user wants (kept or not) -- this just makes
        Panel 3 a more convenient entry point when the kept-mask is
        the view the user is already inspecting.
        """
        self._handle_panel_click(
            event, self.fil_ax, self.fil_canvas, self._fil_label_img,
            empty_status="No kept ROI at pixel ({x}, {y}); the "
                         "cell-filter rejected this region or the "
                         "click missed every kept ROI.",
        )

    def _handle_panel_click(self, event, ax, canvas, label_img,
                            *, empty_status: str) -> None:
        if event.inaxes is not ax:
            return
        if event.button != 1:
            return
        toolbar = getattr(canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            return
        if label_img is None or self._panel_cache is None:
            return
        if event.xdata is None or event.ydata is None:
            return
        Ly, Lx = label_img.shape
        x = int(round(event.xdata))
        y = int(round(event.ydata))
        if not (0 <= x < Lx and 0 <= y < Ly):
            return
        lbl = int(label_img[y, x])
        if lbl <= 0:
            self.status_var.set(empty_status.format(x=x, y=y))
            return
        roi_idx = lbl - 1
        c = self._panel_cache
        plane0 = c["plane0"]
        stat = c["stat"]
        ops_view = c.get("ops_view", {})
        # Single-instance popout per Tab 3: re-use the existing window
        # if it's still alive and pointing at the same plane0; build a
        # fresh one otherwise.
        popout = self._curation_popout
        if (popout is None or not popout.winfo_exists()
                or getattr(popout, "_plane0", None) != Path(plane0)):
            try:
                from ...core.detection_run import (
                    keep_rule_kwargs as _keep_rule_kwargs)
                # Read the window's recording when the callback fires, so
                # _repoint_after_copy (scratch -> final) carries over.
                owner: dict = {}
                popout = CurationPopout(
                    self.winfo_toplevel(), plane0, stat, ops_view,
                    on_iscell_changed=self._curation_callback(owner),
                    get_size_outlier_z=lambda: float(
                        self._params.get("size_outlier_z", SIZE_OUTLIER_Z)),
                    get_ckpt_path=lambda: self.ckpt_var.get(),
                    on_checkpoint_trained=self._on_cellfilter_retrained,
                    get_keep_rule=lambda: _keep_rule_kwargs(self._params),
                    retry_filtered_rewrite=True,
                )
            except Exception as e:
                messagebox.showerror("Curation popout failed", str(e))
                return
            owner["w"] = popout
            self._curation_popout = popout
        popout.show_roi(roi_idx)

    def _curation_callback(self, owner: dict):
        """Popout callback that reports the window's recording as of the
        call (``owner["w"]``, set once built), so a scratch -> final
        repoint carries over."""
        return lambda i, v: self._on_iscell_flipped(
            i, v, plane0=getattr(owner.get("w"), "_plane0", None))

    def _repoint_after_copy(self, scratch: Path, final: Path) -> None:
        """BatchTab calls this after a row's scratch->HDD copy so we
        rewrite the dict-stored plane0 path inside ``_panel_cache``
        from ``scratch`` to ``final``.

        Why this hook exists separately from BatchTab's attribute-
        walking repoint: ``_panel_cache`` is a dict whose ``"plane0"``
        entry is the Path the curation popout reads ``iscell.npy``
        and ``stat.npy`` from. BatchTab's loop rewrites named tab
        attributes (``_plane0``, ``_final_plane0``, ...) but can't
        reach inside dict values, so a stale scratch path used to
        survive the repoint. After the rmtree improvements made the
        scratch deletion actually succeed (instead of silently
        failing under ``ignore_errors=True``), opening the popout
        post-finalize produced ``iscell=?`` because the cached
        scratch path no longer existed.

        Also rewrites ``_plane0`` on any open ``CurationPopout`` so
        subsequent flips write ``iscell.npy`` at the HDD path. The
        popout's already-loaded ``_iscell`` / ``_probs`` arrays
        stayed in RAM and remain valid.
        """
        def _rewrite(cur):
            if cur is None:
                return None
            try:
                p = Path(cur)
                if p == scratch:
                    return final
                rel = p.relative_to(scratch)
                return final / rel
            except (TypeError, ValueError, OSError):
                return None

        cache = self._panel_cache
        if isinstance(cache, dict):
            new_p = _rewrite(cache.get("plane0"))
            if new_p is not None:
                cache["plane0"] = new_p

        popout = self._curation_popout
        if popout is not None:
            try:
                if popout.winfo_exists():
                    new_p = _rewrite(getattr(popout, "_plane0", None))
                    if new_p is not None:
                        popout._plane0 = new_p
                    # ``popout._dff`` is an ``np.memmap`` opened
                    # against scratch's ``r0p7_dff.memmap.float32``
                    # for the trace strip. The path rewrite above
                    # doesn't release the handle -- drop it so the
                    # bulk rmtree can succeed. ``show_roi`` doesn't
                    # reopen it, so this disables the trace strip on
                    # the open popout; that's the right trade-off
                    # for freeing scratch (user reopens the popout
                    # if they need the trace).
                    dff = getattr(popout, "_dff", None)
                    fname = getattr(dff, "filename", None)
                    if fname is not None:
                        try:
                            Path(fname).relative_to(scratch)
                        except (TypeError, ValueError, OSError):
                            pass
                        else:
                            popout._dff = None
                            popout._T = 0
            except Exception:
                pass

    def _on_cellfilter_retrained(self, ckpt_path: Path) -> None:
        """Curation-popout Retrain wrote a new ``best.pt``: select it so
        later "Run detection" passes use the retrained model rather
        than the bundled checkpoint. Browse... still switches back."""
        self.ckpt_var.set(str(ckpt_path))
        self._append_log(
            f"[GUI] cell-filter checkpoint set to retrained {ckpt_path}")

    def _on_iscell_flipped(self, roi_idx: int, new_value: int,
                           plane0: Optional[Path] = None) -> None:
        """Listener fired by the popout after a successful classification
        flip. Reload the keep mask from the freshly-written iscell.npy
        and repaint both panels so Tab 3 stays in sync with the new
        labels.

        The sentinel ``(-1, -1)`` means "Promote to filter mask" just
        rewrote ``predicted_cell_mask.npy``. In that case also regenerate
        the filtered dF/F memmap so downstream tabs (lowpass ``n_kept``,
        Tab 5/6/7, cross-correlation) reflect the curated cell set --
        see :meth:`_regenerate_after_promote`.
        """
        c = self._panel_cache
        if c is None:
            return
        if plane0 is not None and Path(plane0) != Path(c["plane0"]):
            # A curation window left open on a recording Tab 3 no longer
            # shows: never rewrite (or repaint) the current one for it.
            if roi_idx == -1 and new_value == -1:
                messagebox.showwarning(
                    "Filtered dF/F not updated",
                    f"This curation window belongs to {plane0}, which Tab 3 "
                    f"no longer shows. Its mask is saved; reopen that "
                    f"recording in Tab 3 and click 'Promote to filter "
                    f"mask' again to update its filtered dF/F.")
            return
        try:
            c["keep"] = load_keep_mask(c["plane0"], c["n_total"])
        except Exception:
            return
        self._redraw_with_bg()
        if roi_idx == -1 and new_value == -1:
            self._regenerate_after_promote(Path(c["plane0"]))

    def _regenerate_after_promote(self, plane0: Path) -> None:
        """Rewrite the filtered dF/F memmap after a "Promote to filter
        mask" so downstream tabs see the curated cell set.

        Promote only updates ``predicted_cell_mask.npy``. The memmap that
        downstream tabs actually read (``r0p7_filtered_dff.memmap.float32``)
        is column-sliced to the keep mask that was live when it was
        written and is hard-anchored to ``r0p7_cell_mask_bool.npy`` by
        :func:`calliope.core.utils.resolve_filtered_mask` (the WinError 8
        fix). So on a reloaded completed run the promotion is invisible
        until the memmap is rewritten.

        :meth:`_run_filtered_dff` re-slices from the full-ROI source
        ``r0p7_dff.memmap.float32`` using the now-current keep mask, so
        both removing and re-adding cells take effect. Republishing
        ``plane0`` then tells subscribers (lowpass etc.) to reload.

        **Windows file-lock handling.** On a reloaded run, downstream
        tabs hold open ``np.memmap`` handles on the filtered file --
        Tab 7's ``_dff_cache`` and Tab 6's ``self._dff`` (both opened by
        the reload flow's ``_on_reload_inputs`` / ``_on_reload_clusters``).
        On Windows an open mapping locks the file, so the ``mode="w+"``
        truncate inside ``_run_filtered_dff`` fails with
        ``PermissionError``. ``AppState.release_memmaps()`` tells those
        tabs to drop their cached handles first (they reopen lazily / on
        the next run); a ``gc.collect()`` then frees any transient
        mappings before we truncate.

        No-op when the source/filtered memmaps don't exist yet -- there
        is nothing downstream to refresh until a detection run has
        produced them. Note: already-computed downstream *results* (Tab 5
        events, Tab 6/7 clusters, cross-correlation) are NOT recomputed;
        they stay stale until those stages are re-run.
        """
        import gc

        from ...core.detection_run import has_filtered_outputs
        src = plane0 / "r0p7_dff.memmap.float32"
        # A zero-cell run keeps only its frozen mask: still regenerate.
        if not (src.exists() and has_filtered_outputs(plane0)):
            return
        # An unchanged Promote (flips undone, or a retry with nothing
        # pending) would rewrite identical data, and releasing the
        # memmaps would still discard Tab 6's in-memory linkage.
        if self._filtered_matches_keep(plane0):
            return
        # Drop downstream tabs' cached handles on the filtered memmap so
        # Windows releases the file lock before we truncate it below.
        # Retry re-slices from the mask already saved on disk, so hand
        # promotions survive (unlike "Apply to this recording", which
        # replaces the keep rule).
        while True:
            try:
                self.state.release_memmaps()
            except Exception:
                pass
            gc.collect()
            try:
                self._run_filtered_dff(plane0)
                break
            except Exception as e:
                if not messagebox.askretrycancel(
                        "Filtered dF/F not updated",
                        f"The promotion was saved, but the filtered dF/F "
                        f"memmap could not be regenerated:\n{e}\n\n"
                        f"Close other programs using it (e.g. a "
                        f"standalone Tab 6 window), then Retry. To close "
                        f"a popout in this window first, Cancel, close "
                        f"it, and click 'Promote to filter mask' again "
                        f"(curation window still open).\n\nUntil it is "
                        f"rewritten, Tabs 4-8 use the old cell set, or "
                        f"refuse the file if this write got partway."):
                    return
        # Re-fire the plane0 channel so memmap-reading tabs (lowpass
        # n_kept, etc.) reload from the rewritten memmap. set_plane0
        # re-publishes unconditionally, so the same path still refreshes.
        try:
            self.state.set_plane0(plane0)
        except Exception:
            pass
        # The rewrite resynced the frozen mask: drop Panel 3's [!] suffix.
        self._redraw_with_bg()

    @staticmethod
    def _filtered_matches_keep(plane0: Path) -> bool:
        """Rewriting the filtered dF/F would change nothing (see
        :func:`curation_popout.filtered_matches_keep`)."""
        from .curation_popout import filtered_matches_keep
        return filtered_matches_keep(plane0)

    @staticmethod
    def _pipeline_kept_n(plane0, n_total) -> Optional[int]:
        """Kept-ROI count frozen into the filtered memmaps (what Tabs
        4-8 use), or ``None`` when unknown. Never raises."""
        try:
            from ...core import utils as _utils
            return _utils.pipeline_mask_count(plane0, n_total)
        except Exception:
            return None

    def _redraw_with_bg(self) -> None:
        c = self._panel_cache
        if c is None:
            return
        bg_images = c["bg_images"]
        stat = c["stat"]
        n_total = c["n_total"]
        keep = c["keep"]
        probs = c["probs"]

        bg_key = self._bg_var.get()
        bg = bg_images.get(bg_key)
        bg_label = dict(self.KNOWN_BG_IMAGES).get(bg_key, bg_key)
        if bg is None:
            bg = bg_images.get("meanImgE", bg_images.get("meanImg"))
            bg_label = "Mean (fallback)"
        Ly, Lx = bg.shape

        # Pixel calibration for the µm scale bar (None when the recording
        # has no zoom / µm-per-pixel set -> panels fall back to bare pixels).
        pix_to_um = None
        if self._final_plane0 is not None:
            try:
                from ...core import utils as _utils
                pix_to_um = _utils.load_pix_to_um(self._final_plane0)
            except Exception:
                pix_to_um = None

        from ...core import utils
        vmax = float(np.quantile(bg, utils.DISPLAY_CLIP_HIGH_PCT / 100.0))
        vmin = float(np.quantile(bg, utils.DISPLAY_CLIP_LOW_PCT / 100.0))

        # build_label_image is a per-ROI Python loop (up to hard_cap=60000
        # ROIs); stat/Ly/Lx are fixed across bg-radio and ROI-overlay
        # redraws, so cache it on the panel-cache dict. Key on the bg shape
        # because the KNOWN_BG_IMAGES backgrounds could differ in (Ly, Lx).
        # The cache is naturally dropped when _draw_panels rebuilds
        # _panel_cache for a new plane0.
        label_all = c.get("label_all")
        if label_all is None or label_all.shape != (Ly, Lx):
            label_all = build_label_image(stat, Ly, Lx)
            c["label_all"] = label_all
        # Cache the label image so the click handler can map a
        # (x_data, y_data) cursor position to the Suite2p ROI index
        # that was clicked. The label image stores ``roi_idx + 1`` per
        # pixel, ``0`` for background.
        self._det_label_img = label_all
        # Panel-3 click cache: same label encoding (roi_idx + 1) but with
        # rejected ROIs zeroed out so a click on a non-kept pixel is a
        # silent no-op. Vectorised LUT over the label image -- O(H*W),
        # no per-ROI Python loop.
        lookup = np.concatenate([[False], keep.astype(bool)])
        self._fil_label_img = np.where(
            lookup[label_all], label_all, 0).astype(label_all.dtype)
        render_panel(
            self.det_ax, self.det_canvas, bg, label_all, vmin, vmax,
            f"All detected ROIs (n = {n_total})  [bg: {bg_label}]"
            f"  -- click an ROI to inspect / curate",
            pix_to_um=pix_to_um)

        kept_n = int(keep.sum())
        # Keep-mask drift: Panel 3 paints the live mask, downstream tabs
        # read the memmaps frozen to r0p7_cell_mask_bool.npy.
        pipe_n = self._pipeline_kept_n(c["plane0"], n_total)
        drift = (f"  [!] downstream tabs use n = {pipe_n}"
                 if pipe_n is not None and pipe_n != kept_n else "")
        if not self._roi_overlay_var.get():
            # Overlay off: show the clean background image only.
            self.fil_ax = render_background_panel(
                self.fil_ax, self.fil_canvas, bg, vmin, vmax,
                f"After filter (n = {kept_n} / {n_total}){drift}  "
                f"[bg: {bg_label}, no ROI overlay]",
                pix_to_um=pix_to_um)
        elif probs is not None and probs.shape[0] == n_total:
            score_img = build_score_image(stat, keep, probs, Ly, Lx)
            title = (f"After filter (n = {kept_n} / {n_total}){drift}  "
                     f"[bg: {bg_label}, coloured by predicted_cell_prob]")
            self.fil_ax = render_score_panel(
                self.fil_ax, self.fil_canvas, bg, score_img,
                vmin, vmax, title, pix_to_um=pix_to_um)
        else:
            kept_stat = [s for i, s in enumerate(stat) if keep[i]]
            label_kept = build_label_image(kept_stat, Ly, Lx)
            keep_src = "iscell.npy (suite2p classifier)"
            render_panel(
                self.fil_ax, self.fil_canvas, bg, label_kept,
                vmin, vmax,
                f"After filter (n = {kept_n} / {n_total}){drift}  "
                f"[bg: {bg_label}, {keep_src}]",
                pix_to_um=pix_to_um)

    # -- Summary export -----------------------------------------------------

    def _write_summary(self, plane0: Path, stat, keep, probs) -> Path:
        prob_path = plane0 / "predicted_cell_prob.npy"
        p_cell = (np.load(prob_path)
                  if prob_path.exists() else None)
        iscell_path = plane0 / "iscell.npy"
        iscell_arr = None
        if iscell_path.exists():
            ic = np.load(iscell_path)
            iscell_arr = (ic[:, 0] > 0) if ic.ndim == 2 else (ic > 0)
        try:
            from ...core import utils
            fps = float(utils.get_fps_from_notes(str(plane0)))
        except Exception:
            fps = None
        summary_writer.update_recording_meta(
            plane0, fps=fps, T=None, N=int(len(stat)))
        return summary_writer.write_rois_sheet(
            plane0, stat, p_cell=p_cell,
            predicted_mask=keep, iscell=iscell_arr)

    def _on_save_summary(self) -> None:
        plane0 = self._final_plane0
        if plane0 is None:
            messagebox.showinfo(
                "No data", "Run detection or 'Load existing panels' first.")
            return
        try:
            stat = np.load(plane0 / "stat.npy", allow_pickle=True)
            n_total = len(stat)
            keep = load_keep_mask(plane0, n_total)
            prob_path = plane0 / "predicted_cell_prob.npy"
            probs = (np.load(prob_path).astype(np.float32)
                     if prob_path.exists() else None)
            path = self._write_summary(plane0, stat, keep, probs)
            self.status_var.set(f"Summary -> {path}")
        except Exception as e:
            messagebox.showerror("Summary failed", str(e))

    def _has_pending_curation(self, plane0: Path) -> bool:
        """True when ROI labels have moved but the keep-mask hasn't
        been refreshed -- exporting now would render figures from a
        stale keep-mask.

        Two signals, OR'd:
        1. **In-memory:** an open CurationPopout has flipped ROIs in
           this session that haven't been promoted yet (popout still
           tracks them in ``self._flipped``).
        2. **On-disk:** ``iscell.npy`` mtime > ``predicted_cell_mask.npy``
           mtime. This catches the case where the user closed the popout
           before exporting -- the popout's ``_flipped`` set is gone but
           the iscell flips persisted to disk and the predicted-mask
           never got refreshed.

        Both files always have a fresh mtime ordering after a clean
        ``run_detection`` (predicted_cell_mask is written *after*
        suite2p's classifier writes iscell), so the disk check only
        fires when the user's flips happened later than the last
        promote / detection.
        """
        popout = self._curation_popout
        if (popout is not None and popout.winfo_exists()
                and popout.has_pending_promotion()):
            return True
        iscell = plane0 / "iscell.npy"
        mask = plane0 / "predicted_cell_mask.npy"
        if iscell.is_file() and mask.is_file():
            try:
                return iscell.stat().st_mtime > mask.stat().st_mtime
            except OSError:
                return False
        return False

    def _on_export_nwb(self) -> None:
        """Export the current recording to an NWB file.

        Reads the finished plane0 + meta.json and writes a DANDI-style
        ``.nwb`` via :mod:`calliope.core.nwb_export`. Runs on a worker
        thread because writing F / Fneu / dF/F can be slow for long
        recordings.
        """
        plane0 = self._final_plane0
        if plane0 is None:
            messagebox.showinfo(
                "No data", "Run detection or 'Load existing panels' first.")
            return
        from ...core import nwb_export
        if not nwb_export.nwb_available():
            messagebox.showwarning(
                "pynwb not installed",
                "NWB export needs the optional [nwb] extra:\n\n"
                "    pip install 'calliope[nwb]'\n\n"
                "(or: pip install pynwb)",
            )
            return
        default_name = f"{plane0.parents[3].name}.nwb" \
            if len(plane0.parents) >= 4 else "recording.nwb"
        out = filedialog.asksaveasfilename(
            title="Export to NWB",
            defaultextension=".nwb",
            initialfile=default_name,
            filetypes=[("NWB files", "*.nwb"), ("All files", "*.*")],
        )
        if not out:
            return

        self.nwb_btn.configure(state="disabled")
        self.status_var.set("Exporting NWB...")

        # The worker never touches Tk: it posts a plain result onto the
        # log queue and the main-thread handlers below update the UI.
        def worker():
            try:
                notes = []
                path = nwb_export.export_recording_to_nwb(plane0, Path(out),
                                                          notes=notes)
                self._log_queue.put(("nwb_done", (str(path), notes)))
            except Exception as e:  # noqa: BLE001
                self._log_queue.put(("nwb_error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_nwb_done(self, result) -> None:
        path, notes = result
        self.nwb_btn.configure(state="normal")
        if notes:
            self.status_var.set(f"NWB -> {path} (incomplete)")
            messagebox.showwarning(
                "NWB written with parts left out",
                f"{path}\n\n" + "\n".join(f"- {n}" for n in notes))
        else:
            self.status_var.set(f"NWB -> {path}")

    def _on_nwb_error(self, msg: str) -> None:
        self.status_var.set("NWB export failed")
        self.nwb_btn.configure(state="normal")
        messagebox.showerror("NWB export failed", msg)

    def _on_export_figures(self, quiet: bool = False) -> None:
        """Re-render the Tab 3 detection panels as PNG+SVG and drop a
        ``manifest.json`` next to them. Block the export when curation
        is uncommitted (either an open popout has un-promoted flips,
        or ``iscell.npy`` is newer than ``predicted_cell_mask.npy``
        on disk -- catches the case where the user closed the popout
        before clicking Export but the keep-mask never got refreshed).

        For the full per-stage figure set (lowpass / events / clusters
        / xcorr / spatial), run the recording through the batch tab --
        ``core/batch_pipeline.py`` writes figures for every stage as
        part of the normal pipeline.

        When ``quiet=True`` (called by the Tab 0 batch toggle), all
        messageboxes are suppressed and failures fall back to the
        status bar instead.
        """
        plane0 = self._final_plane0
        if plane0 is None:
            if not quiet:
                messagebox.showinfo(
                    "No data",
                    "Run detection or 'Load existing panels' first.")
            return

        if self._has_pending_curation(plane0):
            if not quiet:
                messagebox.showwarning(
                    "Uncommitted curation",
                    "iscell.npy has flips that haven't been promoted to "
                    "predicted_cell_mask.npy.\n\n"
                    "Open the curation popout (click an ROI on Panel 2 "
                    "or Panel 3) and click 'Promote to filter mask' "
                    "before exporting -- otherwise the figures will "
                    "reflect the stale keep-mask, not what you're "
                    "looking at.")
            else:
                self.status_var.set(
                    "Export skipped: uncommitted curation flips.")
            return

        # plane0 = <save_folder>/detection/final/suite2p/plane0; figures
        # land under calliope_figures/<stage>/ to match the batch layout.
        from ...core.utils import save_folder_for_plane0
        save_folder = save_folder_for_plane0(plane0)
        figures_root = save_folder / "calliope_figures"
        detection_dir = figures_root / "detection"
        try:
            from ...core.detection_run import _render_detection_panels
            from ...core.export_manifest import write_export_manifest
            from ...core.utils import safe_recording_id
            rec_id = safe_recording_id(plane0)
            written = _render_detection_panels(
                plane0, detection_dir,
                kept_overlay=bool(self._roi_overlay_var.get()))
            ckpt_path = self.ckpt_var.get().strip() or None
            manifest_path = write_export_manifest(
                figures_root,
                rec_id=rec_id, params=dict(self._params),
                plane0=plane0, ckpt_path=ckpt_path,
            )
            n_figs = len(written) * 2  # PNG + SVG per panel
            self.status_var.set(
                f"Exported {n_figs} files -> {figures_root}")
            if not quiet:
                messagebox.showinfo(
                    "Export complete",
                    f"Wrote {n_figs} figure files (PNG + SVG) to:\n"
                    f"  {detection_dir}\n\n"
                    f"Manifest:\n  {manifest_path}\n\n"
                    f"For the full per-stage figure set (lowpass, "
                    f"events, clustering, xcorr, spatial), drive the "
                    f"recording through Tab 0 (Batch).")
        except Exception as e:
            if not quiet:
                messagebox.showerror("Export failed", str(e))
            else:
                self.status_var.set(f"Export failed: {e}")

