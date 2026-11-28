# AS-One / CS-GO Aimbot — Working Notes & Reminder

A practical cheat-sheet for **this repository**. The project is a fork/usage of
[AS-One](https://github.com/augmentedstartups/AS-One) — a modular Python wrapper
that lets you plug **any YOLO detector** into **any tracker** (ByteTrack,
DeepSort, NorFair) with a few lines of code. On top of it, `cs.py` is a custom
aimbot that captures the CS:GO window, detects players, and moves the mouse.

`main.py` is a generic detection/tracking demo. `asone/` is the library.

---

## 1. What is in this repository

```
CS-GO/
├── asone/                     # The library (core)
│   ├── asone.py               # ASOne — the high-level façade class
│   ├── demo_detector.py       # CLI: run detection on a video
│   ├── demo_tracker.py        # CLI: run detection + tracking on a video
│   ├── detectors/             # One sub-package per YOLO family
│   │   ├── detector.py        # Detector factory (int flag -> detector instance)
│   │   ├── yolov5/ yolov6/ yolov7/ yolor/ yolox/ yolov8/
│   │   └── utils/             # weights_path.py / cfg_path.py / exp_name.py
│   ├── trackers/              # One sub-package per tracker
│   │   ├── tracker.py         # Tracker factory (int flag -> tracker instance)
│   │   ├── byte_track/  deep_sort/  nor_fair/
│   ├── utils/                 # draw_boxes, get_names, conversions, download...
│   └── linux/ windows/        # Platform-specific install helpers + demo scripts
├── utils/                     # Legacy YOLOv5 training/eval utilities (not used at inference)
├── main.py                    # Generic "detect + track on a video" entry point
├── cs.py                      # The CS-GO aimbot (Linux/xdotool based)
├── requirements.txt           # Python dependencies
├── setup.py                   # pip-installable package definition
├── environment.yml            # (Old) conda environment
├── Dockerfile / docker-compose.yml
└── README.md
```

### Mental model (the important part)

```
      ASOne(detector=..., tracker=..., weights=..., use_cuda=...)
              │
              ├── Detector(flag)  ──► YOLOv{5,6,7,8}|YOLOR|YOLOX Detector
              │        └── .detect(image, **kwargs) -> (dets_ndarray, image_info)
              │              dets_ndarray columns = [x1, y1, x2, y2, conf, class_id]
              │
              └── Tracker(flag, detector) ──► ByteTrack | DeepSort | NorFair
                       └── .detect_and_track(image, config)
                              -> (bboxes_xyxy, ids, scores, class_ids)
```

- **Detectors** are decoupled from **trackers**. A tracker simply wraps a
  detector and calls `detector.detect()` first.
- **Everything is selected by integer flags** (e.g. `asone.YOLOV8N_PYTORCH`,
  `asone.BYTETRACK`). The flag tables live in `asone/__init__.py`.
- Detector output is always an `np.ndarray` whose **last two columns are
  confidence and class id**, so a tracker can slice `dets[:, :-1]` and
  `dets[:, -1]` generically.

---

## 2. Detector / Tracker flags (cheat-sheet)

All flags are exported from `asone/__init__.py`. Even number = PyTorch,
odd number = ONNX. General pattern:

| Family | PyTorch flag example      | ONNX flag                 |
|--------|---------------------------|---------------------------|
| YOLOv5 | `YOLOV5N_PYTORCH` = 4     | `YOLOV5N_ONNX` = 5        |
| YOLOv6 | `YOLOV6S_PYTORCH` = 24    | `YOLOV6S_ONNX` = 25       |
| YOLOv7 | `YOLOV7_PYTORCH` = 36     | `YOLOV7_ONNX` = 37        |
| YOLOR  | `YOLOR_CSP_PYTORCH` = 54  | `YOLOR_CSP_ONNX` = 55     |
| YOLOX  | `YOLOX_S_PYTORCH` = 66    | `YOLOX_S_ONNX` = 67       |
| YOLOv8 | `YOLOV8N_PYTORCH` = 72    | `YOLOV8N_ONNX` = 73       |

Trackers:

```
BYTETRACK = 0
DEEPSORT  = 1
NORFAIR   = 2
```

Full mapping for weights/cfg paths is in
`asone/detectors/utils/weights_path.py` and `asone/detectors/utils/cfg_path.py`.

---

## 3. Installation (modern, working recipe)

The original README instructions are outdated (old `cython-bbox`, torch cu113,
`ultralytics` 0.x). Use this instead — it is what actually runs today.

### 3.1 Create a virtual environment

```powershell
python -m venv .env
.\.env\Scripts\Activate.ps1        # Windows PowerShell
# source .env/bin/activate         # Linux / macOS
```

### 3.2 Install Python dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Notes / gotchas discovered while getting this to run:

- `requirements.txt` lists `torch` / `torchvision` without pins. Install the
  **official** CPU wheel first if you want CPU-only (`pip install torch torchvision`
  pulls a working CPU build automatically on Windows).
- **`onnxruntime`** is required even if you only use PyTorch weights, because the
  YOLOv5/v6/v7 detector modules `import onnxruntime` at module load:
  ```powershell
  python -m pip install onnxruntime
  ```
- **`cython_bbox` is optional now.** `asone/trackers/byte_track/tracker/matching.py`
  falls back to a pure-NumPy IoU if `cython_bbox` is missing. You do **not**
  need MSVC Build Tools just for that anymore.
- `ultralytics` must be **8.x or newer** (`pip install ultralytics`). The YOLOv8
  detector was patched to the 8.x API (see §7).

### 3.3 (Optional) install the package itself

```powershell
python -m pip install -e .
```

This is **not required** to run the code from the repo root — `import asone`
works because `asone/` sits in the current directory. Installing it just makes
`import asone` work from anywhere.

---

## 4. Quick start — the fast path

Run from the **repository root** so `import asone` resolves to the local package.

### 4.1 Detect on a single image

```python
from asone import ASOne
import asone
import cv2

detector = ASOne(detector=asone.YOLOV8N_PYTORCH, use_cuda=False)

img = cv2.imread("image.jpg")
dets, info = detector.detect(img, conf_thres=0.25, iou_thres=0.45)

# dets: np.ndarray of shape (N, 6) -> [x1, y1, x2, y2, conf, class_id]
if dets is not None and len(dets):
    print(dets.shape, info)      # info = {'width': W, 'height': H}
```

### 4.2 Detect + track on a video

```python
from asone import ASOne
import asone

dt = ASOne(detector=asone.YOLOV8N_PYTORCH, tracker=asone.BYTETRACK, use_cuda=False)

track_fn = dt.track_video(
    "data/sample_videos/test.mp4",
    output_dir="data/results",
    save_result=True,        # write annotated mp4
    display=True,            # cv2.imshow (needs GUI; set False on headless)
    draw_trails=False,       # draw motion trails behind each id
    filter_classes=["person"],
)

for bbox_details, frame_details in track_fn:
    bboxes_xyxy, ids, scores, class_ids = bbox_details
    frame, frame_num, fps = frame_details
    # ... your logic here ...
```

Other sources (same `track_fn` pattern):

```python
dt.track_webcam(cam_id=0, ...)
dt.track_stream("rtsp://...", ...)
```

### 4.3 CLI demos

```powershell
# detection only
python -m asone.demo_detector data/sample_videos/test.mp4 --cpu

# detection + tracking
python -m asone.demo_tracker data/sample_videos/test.mp4 --cpu --no_display

# generic demo (YOLOv7 + ByteTrack), the repo's "main" example
python main.py data/sample_videos/test.mp4 --cpu
```

---

## 5. Key API reference

### `ASOne(detector, tracker=-1, weights=None, use_cuda=True)`
- `detector` — integer flag (§2). Required.
- `tracker` — integer flag, or `-1` for **detection only**.
- `weights` — path to a `.pt` / `.onnx` (or custom trained weights). If omitted,
  the default weight for the flag is auto-downloaded.
- `use_cuda` — `True` for GPU, `False` for CPU.

Methods:
| Method | Returns | Purpose |
|--------|---------|---------|
| `.detect(source, **kw)` | `(dets_ndarray, image_info)` | one image (`path` or `ndarray`) |
| `.track_video(path, **kw)` | generator | yields `(bbox_details, frame_details)` |
| `.track_webcam(cam_id, **kw)` | generator | webcam stream |
| `.track_stream(url, **kw)` | generator | RTSP/HTTP stream |

`**kw` are merged into `asone.utils.default_cfg.config`:
```
conf_thres=0.25, iou_thres=0.45, max_det=1000, agnostic_nms=False,
input_shape=(640,640), filter_classes=None, class_names=None,
save_result=True, display=True, draw_trails=False, output_dir="results"
```
⚠️ Passing an **unknown** key to `track_*` prints valid keys and calls `exit()`.

Generator yields:
- `bbox_details = (bboxes_xyxy, ids, scores, class_ids)`
- `frame_details = (frame, frame_num, fps)`

### Detection array layout
`dets[:, 0:4]` = `[x1, y1, x2, y2]` (pixels, original image), `dets[:, 4]` = conf,
`dets[:, 5]` = class id. Tracker outputs use `ids` (stable per-object) and the
same `class_ids`.

### Drawing utility (`asone.utils.draw_boxes`)
```python
from asone.utils import draw_boxes
frame = draw_boxes(frame, bboxes_xyxy, class_ids=class_ids,
                   identities=ids, draw_trails=False,
                   class_names=None)   # None -> COCO names from asone.utils.get_names()
```

### Class names
COCO 80 names via `asone.utils.get_names()`. For custom models pass
`class_names=[...]` to `draw_boxes` and `filter_classes=[...]` to detection.

### Custom weights
Just pass the path — no conversion needed:
```python
dt = ASOne(detector=asone.YOLOV7_PYTORCH, weights="data/custom_weights/yolov7_custom.pt",
           use_cuda=False)
```

---

## 6. The CS-GO aimbot (`cs.py`)

**Purpose:** screen-capture the CS:GO window, detect enemies (CT/T teams),
track them, and move/click the mouse toward the nearest target.

**Platform:** written for **Linux** — it uses `xdotool` to find/focus the game
window and `mss` for fast screen grabs. It will not run on a bare Windows box
without replacing those pieces (see below).

### How it works
1. `getwindowgeometry()` — loops `xdotool search --name "Counter-Strike"` to
   get the window's `x, y, w, h`; focuses it if needed.
2. Each frame: `mss` grabs `{top:y-30, left:x, w, h}`, converted RGBA→RGB.
3. `dt_obj.detect(...)` runs YOLOv8m (custom CS:GO weights `best.pt`).
4. The class names are expected to be **`['c', 'ch', 't', 'th']`** (crouch/head
   variants of T and CT). `opt["enemy"]` chooses which team is the target.
5. For each detected box it centers on the screen, computes `diff_x/diff_y`,
   and `pyautogui.move(...)` + `pyautogui.click()` when the target is near the
   crosshair (`abs(diff) < 12`).

### Configuration block (top of `cs.py`)
```python
opt = {
    "weights": "best.pt",   # custom-trained CS:GO model
    "conf-thres": 0.6,
    "iou-thres": 0.45,
    "enemy": "CT"           # or "T"
}
names = ['c', 'ch', 't', 'th']
```

### Requirements to run it
```bash
# Linux only, in addition to the Python deps above
sudo apt install xdotool
pip install pyautogui mss
```
Then, with the game running in windowed mode:
```bash
python cs.py
```

### ⚠️ Important caveats
- **It is a cheat** for a live game — against VAC terms of service and bannable.
  Use only in offline/private/test environments. This note documents the code,
  not an endorsement.
- `best.pt` is a **custom-trained** model; the generic COCO weights will not
  detect CS:GO classes. You must supply your own weights (or train them).
- Headless/no-X11 machines can't use `xdotool`/`mss`/`pyautogui` mouse moves.
- The aimbot logic bugs to be aware of: class names must line up exactly with
  the model's class ids; `draw_ui_box` in `cs.py` is called with a 5-tuple/box
  mismatch in some paths — it draws but verify the box format
  (`x1,y1,x2,y2`) matches `draw_ui_box`'s expectation.

### Making it Windows-friendly (if you want to)
Replace screen capture and mouse control; detection/tracking stay identical:
- Capture: `mss` works on Windows too (no `xdotool`); pass the game window's
  `x, y, w, h` (find via `pygetwindow`).
- Mouse: `pyautogui` already works on Windows.
- So the only Linux-specific piece is `getwindowgeometry()` (xdotool) → swap for
  `pygetwindow.getWindowsWithTitle("Counter-Strike")[0]`.

---

## 7. Recent fixes applied to make it run on modern stacks

These changes were made so the code works with **NumPy 2.x** and
**ultralytics 8.x**. Keep them in mind before "restoring" old code/READMEs.

1. **`asone/detectors/yolov8/yolov8_detector.py`**
   - `attempt_load_one_weight` (removed upstream) → `load_checkpoint`.
   - `AutoBackend(model, device=...)` explicit device arg.
2. **`asone/detectors/yolov8/utils/yolov8_utils.py`**
   - `ultralytics.yolo.utils.ops` / `.data.augment` → `ultralytics.utils.nms`
     (`non_max_suppression`), `ultralytics.utils.ops` (`scale_boxes`),
     `ultralytics.data.augment` (`LetterBox`), with legacy fallback.
3. **`asone/trackers/byte_track/tracker/matching.py`**
   - Removed hard dependency on unmaintained `cython_bbox`; added a pure-NumPy
     `bbox_ious` fallback.
4. **NumPy 2.x**: replaced removed aliases (`np.float`→`float`, `np.int`→`int`,
   `np.bool`→`bool`, etc.) in 9 files (trackers + yolov5/yolor utils).

If you reinstall `cython_bbox`, the fallback is bypassed automatically.

---

## 8. Common problems & fixes

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ModuleNotFoundError: onnxruntime` | YOLOv5/v6/v7 modules import it | `pip install onnxruntime` |
| `ModuleNotFoundError: ultralytics` | not installed | `pip install ultralytics` |
| `ModuleNotFoundError: ultralytics.yolo` | old API expected | already patched (§7) |
| `AttributeError: np.float` | NumPy ≥ 1.24 | already patched (§7) |
| `gdown` "Cannot retrieve the public link" | old Google-Drive weight links are dead | download weights manually / from Ultralytics releases into the expected path (§9) |
| Weight path not found | detector checks a **relative** path | run from repo root, or place the `.pt` where the flag expects it |
| `"X" argument not found! valid args: [...]` then exit | typo in `track_*` kwargs | check `default_cfg.config` keys |
| Slow CPU inference | i3/CPU-only | use smaller model (`YOLOV8N`) or `use_cuda=True` |
| `cv2.error` on `imshow` | headless / no display | `display=False` |

---

## 9. Where weights live / how they are found

`Detector._select_detector` resolves weight paths in `weights_path.py`, e.g.
`YOLOV8N_PYTORCH` → `yolov8/weights/yolov8n.pt` (relative to CWD). If the file is
missing it calls `asone.utils.download_weights`, which uses **hardcoded Google
Drive IDs** (many are now dead).

Practical approach for YOLOv8 (works today):

```python
# fetch official weights to the expected location
from ultralytics.utils.downloads import attempt_download_asset
p = attempt_download_asset("yolov8n.pt")   # downloads to CWD
# move it to where the flag expects it (or pass an explicit weights= path)
```

Or simplest: **always pass `weights=` explicitly** with an absolute/known path:
```python
ASOne(detector=asone.YOLOV8N_PYTORCH, weights="C:/models/yolov8n.pt", use_cuda=False)
```

---

## 10. Adding a new detector or tracker (extension notes)

**New tracker:** implement a class with `__init__(self, detector, ...)` and
`detect_and_track(self, image, config) -> (bboxes_xyxy, ids, scores, class_ids)`,
then register it in `asone/trackers/tracker.py` (the `self.trackers` dict) and
in `asone/trackers/__init__.py`.

**New detector:** implement `__init__(self, weights, use_onnx, use_cuda)` and
`detect(image, **kwargs) -> (dets_ndarray[N,6], image_info)`; register in
`asone/detectors/detector.py` (`_select_detector`) and add flags +
`weights_path.py` entries in `asone/__init__.py`.

The `(bboxes, ids, scores, class_ids)` / `dets[:, :-1] + class_id` conventions
are what keep detectors and trackers interchangeable — keep them.

---

## 11. TL;DR

1. `python -m venv .env` → activate → `pip install -r requirements.txt` →
   `pip install onnxruntime ultralytics`.
2. Run everything **from the repo root**.
3. Detection: `ASOne(detector=asone.YOLOV8N_PYTORCH, use_cuda=False).detect(img)`.
4. Tracking: `ASOne(detector=..., tracker=asone.BYTETRACK)` →
   `for bbox_details, frame_details in dt.track_video(...)`.
5. dets layout = `[x1,y1,x2,y2,conf,class_id]`; draw with `asone.utils.draw_boxes`.
6. `cs.py` = Linux CS:GO aimbot needing `xdotool` + custom `best.pt` (not the
   COCO weights); cheat software — use only in offline/private test environments.
7. The repo already contains fixes for NumPy 2.x + ultralytics 8.x — don't
   revert them.
