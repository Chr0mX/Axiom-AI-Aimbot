# Data collection (save frames for your own datasets)

**Capture page → Data Collection tab.** While Axiom aims, it can save a copy of the raw captured frame to disk.
Nothing is uploaded; `user/` is git-ignored and everything stays on your PC.

## Where files go

    user/data_collection/<dd-mm-yy>/<name>_<HH-MM-SS>.png      (or .jpg)

- `<name>` is the **Name** you set (letters, digits, `-`, `_`). Empty = a random 6-character name, chosen each time you
  switch collection on, so one run's files share a prefix.
- Two images in the same second get `_2`, `_3`, ...
- The base folder is fixed. There is no setting to point it elsewhere.
- Files are written to a temporary name and renamed, so a crash never leaves a half image.
- **Open** (Collected Images group) opens the current folder on the machine running Axiom.

## What is saved

The un-annotated frame Axiom captured for detection: the detection region (the whole stream for a cropped UDP/NDI/UVC
source), BGR, no overlay drawn on it. It is the exact frame the detections of that moment came from.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| Collect Images | off | Master switch. **Never persisted**: always off after a restart. |
| Name | random | Prefix of every file name. |
| Capture Interval | 1000 ms | Minimum time between two saved images (100-60000). |
| Start Delay | 0 s | Wait after the aim key engages before the first image; restarts on every press. |
| Skip Unchanged Frames | on | Skip a frame that looks like the last *saved* one. |
| Change Threshold *(advanced)* | 2 % | How different a frame must be to count as changed (24x24 grayscale thumbnail, mean difference). |
| Minimum Confidence | 0 % (off) | Save only while the best detection reaches it; with it above 0 a frame with no detection is not saved. |
| Only While Aiming | on | Off also saves when detection runs without the aim key (needs *Keep Detecting* or idle detection; with both off, detection is paused and there is nothing to save). |
| Image Format | PNG | PNG is lossless, large and slower; JPG is small and fast. |
| JPG Quality *(advanced)* | 90 | 60-100. |
| Maximum Images *(advanced)* | 5000 | Stop after this many in one run; 0 = no limit. |
| Minimum Free Disk Space *(advanced)* | 2 GB | Stop when the drive has less free; 0 = off. |

Collection stops by itself (with a notice and a status line) at the image limit, when the disk is low, or after five
failed writes in a row.

## Behaviour notes

- Saving happens on a background thread. If the disk cannot keep up, frames are dropped instead of slowing the aim loop.
- The frame is only copied when every rule above has passed, so an idle collector costs almost nothing.
- The AI loop must be running (a model loaded). With no model there are no detections and nothing is saved.
- Not built: YOLO label files, Web Control controls, saving the full stream frame, an export/upload button.

Code: `src/core/data_collection.py` (policy, writer), hook in `core/ai_loop.py`, UI `gui/fluent_app/pages/capture_data_view.py`.
Tests: `tests/test_data_collection.py`.
