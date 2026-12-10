# QC Preview: known issues for 1.0.5

Found by the 1.0.4 pre-release review. Both predate 1.0.4 (they come from the
streamed-playback design); 1.0.4 does not make them worse.

## 1. A hidden QC tab keeps the GIF open

`QcTab._load_gif` opens the GIF (a Pillow handle) on every preprocess result,
even while Tab 2 is not shown. 1.0.4 defers the background cache pass until
the tab is shown, but the handle itself is still opened. During a batch Tab 2
is never shown, so `on_tab_hidden` (which closes the handle) never runs; on
Windows the last recording's scratch `qc.gif` stays locked until the next
load, a show/hide of Tab 2, or exit, and scratch cleanup retries meanwhile.

Fix: when the tab is not visible, record `_gif_path` (and reset the per-GIF
state) without opening the file; `on_tab_shown` already reopens via
`_load_gif` when no handle is open. Test: a hidden load leaves no open handle
and the file can be deleted; showing the tab then plays it.

## 2. Batch finalization leaves Tab 2 on the scratch GIF path

After copying a recording's outputs, the batch tab repoints
`AppState.result.qc_gif` at the copy (`tabs/batch/tab.py`, finalization) but
does not tell the QC tab, whose `_gif_path` still names the scratch file. If
scratch cleanup deletes it, Tab 2 cannot play or scrub that recording (the
deferred cache pass has nothing to open) until the recording is reloaded.

Fix: publish the updated result through `AppState` so `QcTab._on_result`
reloads it, or have `on_tab_shown` re-read `state.result.qc_gif` when it
differs from `_gif_path`. Test: repoint the result to a copy, delete the
original, show the tab: it plays and the scrubber appears.
