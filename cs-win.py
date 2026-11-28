"""
cs-win.py — Windows port of cs.py (CS:GO / CS2 aimbot using AS-One).

What changed vs. the Linux `cs.py`
----------------------------------
* Window discovery:  `xdotool`  ->  `win32gui` (preferred) with `pygetwindow` fallback.
* Screen capture:    `mss`      (works on Windows as-is, now fed the window's
                                 client-area rectangle + DPI-aware coordinates).
* Mouse:            `pyautogui` (unchanged; works natively on Windows).
* Aim math:         the original mixed up the second box tuple element as a
                    *width/height* while it is really x2/y2. This version treats
                    boxes correctly as (x1, y1, x2, y2) so the crosshair math and
                    the drawing agree with each other.

Extras (safe on Windows, opt-in) — handled by an OS-level global hotkey listener
(`pynput`), so they work even while the game window has focus:
* F8  -> pause / resume the aimbot (handy to alt-tab out)
* F9  -> toggle the detection preview window
* F10 -> quit

Requirements (on top of the repo's normal deps):
    pip install pyautogui mss pywin32 pynput
    # optional window-locate fallback: pip install pygetwindow

Run (from the repository root, with the game windowed):
    python cs-win.py

YOU MUST supply your own custom-trained weights (default: best.pt).
The generic COCO weights will NOT detect CS:GO/CS2 classes.

NOTE: this is cheat software and is against Valve's terms of service for live
online play (VAC-bannable). Use it only in offline / private test environments.
"""

import os
import time

import numpy as np
import cv2
import pyautogui
import mss

from asone import ASOne
import asone
from asone.utils.draw import draw_ui_box

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

# Important: removes pyautogui's built-in pauses so aiming stays responsive.
pyautogui.FAILSAFE = True          # slam the mouse into a corner to abort
pyautogui.MINIMUM_DURATION = 0
pyautogui.MINIMUM_SLEEP = 0
pyautogui.PAUSE = 0


opt = {
    "weights": "best.pt",   # custom CS:GO/CS2 weights (PyTorch)
    "conf-thres": 0.6,      # confidence threshold
    "iou-thres": 0.45,      # NMS IoU threshold
    "enemy": "CT",          # which team to target: "CT" or "T"
    "use_cuda": None,       # None = auto-detect; True/False to force
}

# Classes the custom model must output, in this exact order.
names = ['c', 'ch', 't', 'th']

WINDOW_TITLE = "Counter-Strike"   # matches "Counter-Strike: ..." / "Counter-Strike 2"


# --------------------------------------------------------------------------- #
# DPI awareness (Windows) — without this, coordinates are wrong under scaling.
# --------------------------------------------------------------------------- #
def _enable_dpi_awareness():
    try:
        import ctypes
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass  # not fatal; coordinates may be off on scaled displays


# --------------------------------------------------------------------------- #
# Find the game window and return its screen client rectangle (x, y, w, h).
# --------------------------------------------------------------------------- #
def get_window_rect(title_substring=WINDOW_TITLE, poll_seconds=2):
    """Block until a window whose title contains `title_substring` exists.

    Returns the *client-area* rectangle in screen pixels as (x, y, w, h).
    """
    # Preferred: pywin32 (win32gui) — gives exact client rect.
    try:
        import win32gui
        while True:
            found = []

            def _enum(hwnd, _):
                if win32gui.IsWindowVisible(hwnd):
                    text = win32gui.GetWindowText(hwnd)
                    if title_substring.lower() in text.lower():
                        found.append(hwnd)
                return True

            win32gui.EnumWindows(_enum, None)
            if found:
                hwnd = found[0]
                # Bring the game window to the foreground so our capture/moves land.
                try:
                    win32gui.SetForegroundWindow(hwnd)
                except Exception:
                    pass  # Windows blocks this if we are not the foreground proc
                # client rect -> screen coordinates
                _, _, right, bottom = win32gui.GetClientRect(hwnd)
                left, top = win32gui.ClientToScreen(hwnd, (0, 0))
                width = right - left
                height = bottom - top
                if width > 0 and height > 0:
                    return left, top, width, height

            print(f"[cs-win] waiting for window containing {title_substring!r} ...")
            time.sleep(poll_seconds)
    except ImportError:
        pass  # fall through to pygetwindow

    # Fallback: pygetwindow
    try:
        import pygetwindow as gw
        while True:
            matches = [w for w in gw.getAllWindows()
                       if title_substring.lower() in (w.title or '').lower() and w.visible]
            if matches:
                win = matches[0]
                try:
                    win.activate()
                except Exception:
                    pass
                return win.left, win.top, win.width, win.height
            print(f"[cs-win] waiting for window containing {title_substring!r} ...")
            time.sleep(poll_seconds)
    except ImportError:
        raise SystemExit(
            "[cs-win] Need either `pywin32` or `pygetwindow` to locate the game "
            "window.\n         pip install pywin32   (recommended)   "
            "or   pip install pygetwindow"
        )


# --------------------------------------------------------------------------- #
# Runtime flags + a global, OS-level hotkey listener (works while game focused).
# --------------------------------------------------------------------------- #
class _State:
    def __init__(self):
        self.running = True       # aimbot on/off
        self.show_preview = True  # preview window on/off
        self.quit = False


def start_hotkey_listener(state: _State):
    """Start a daemon thread listening for F8 / F9 / F10 globally.

    Uses `pynput` if available. If it is missing we degrade gracefully:
    the aimbot still runs, just without global hotkeys (use the preview
    window + the mouse-corner failsafe to stop it).
    """
    try:
        from pynput import keyboard
    except ImportError:
        print("[cs-win] `pynput` not installed — global hotkeys disabled.\n"
              "         pip install pynput   to enable F8/F9/F10.")
        return None

    toggle_keys = {
        keyboard.Key.f8: 'running',
        keyboard.Key.f9: 'show_preview',
    }

    def on_press(key):
        if key == keyboard.Key.f10:
            state.quit = True
            return False  # stop listener
        attr = toggle_keys.get(key)
        if attr is not None:
            setattr(state, attr, not getattr(state, attr))
            print(f"[cs-win] {attr} = {getattr(state, attr)}")
        return True

    listener = keyboard.Listener(on_press=on_press)
    listener.daemon = True
    listener.start()
    return listener


def _resolve_use_cuda():
    """Use opt['use_cuda'] if set, otherwise auto-detect CUDA availability."""
    if opt.get("use_cuda") is not None:
        return bool(opt["use_cuda"])
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Build the detector once.
# --------------------------------------------------------------------------- #
def build_detector():
    if not os.path.exists(opt["weights"]):
        raise SystemExit(
            f"[cs-win] weights not found: {opt['weights']!r}\n"
            f"         Train/export your own CS:GO/CS2 model and point "
            f"opt['weights'] at it."
        )
    use_cuda = _resolve_use_cuda()
    print(f"[cs-win] use_cuda={use_cuda}")
    return ASOne(
        tracker=asone.BYTETRACK,
        detector=asone.YOLOV8M_PYTORCH,
        weights=opt["weights"],
        use_cuda=use_cuda,
    )


def main():
    _enable_dpi_awareness()

    dt_obj = build_detector()
    sct = mss.mss()

    x, y, w, h = get_window_rect()
    print(f"[cs-win] capturing window at x={x} y={y} w={w} h={h}")

    filter_classes = None  # e.g. ["c", "ch", "t", "th"] to hard-filter classes

    state = _State()
    start_hotkey_listener(state)
    print("[cs-win] running.  F8 pause/resume | F9 preview | F10 quit | "
          "(or slam mouse into a corner to abort via pyautogui failsafe)")

    while not state.quit:
        th_list = []
        t_list = []

        # ---- grab the window ------------------------------------------- #
        try:
            shot = sct.grab({"top": y, "left": x, "width": w, "height": h, "mon": 0})
        except Exception as exc:
            print(f"[cs-win] capture failed ({exc}); re-resolving window...")
            x, y, w, h = get_window_rect()
            continue

        img0 = np.array(shot)                       # BGRA
        img0 = cv2.cvtColor(img0, cv2.COLOR_BGRA2BGR)

        # ---- paused: just render the raw frame (if preview is on) ------ #
        if not state.running:
            if state.show_preview:
                cv2.imshow("cs-win", img0)
                cv2.waitKey(1)
            time.sleep(0.05)  # avoid a busy-spin while paused
            continue

        # ---- detect ----------------------------------------------------- #
        detected = dt_obj.detect(
            source=img0,
            conf_thres=opt["conf-thres"],
            iou_thres=opt["iou-thres"],
            filter_classes=filter_classes,
        )
        output_detected = detected[0]

        temp_detection = []

        for results in output_detected:
            if len(results) < 6:
                continue

            x1, y1, x2, y2, conf, cls = results[:6]
            label = names[int(cls)]

            # ---- draw -------------------------------------------------- #
            is_target_team = (
                (opt["enemy"] == "CT" and label in ("ch", "c")) or
                (opt["enemy"] == "T" and label in ("th", "t"))
            )
            box_color = (0, 0, 255) if is_target_team else (0, 255, 0)
            draw_ui_box([int(x1), int(y1), int(x2), int(y2)], img0,
                        label=f"{label} {conf:.2f}",
                        color=box_color, line_thickness=2)

            # ---- center for aiming ------------------------------------- #
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            temp_detection.append([label, cx, cy])

        # ---- build target lists (screen-center relative) ---------------- #
        for label_, cx, cy in temp_detection:
            diff_x = cx - int(w / 2)
            diff_y = cy - int(h / 2)
            if opt["enemy"] == "CT":
                if label_ == "ch":
                    th_list += [diff_x, diff_y]
                if label_ == "c":
                    t_list += [diff_x, diff_y]
            if opt["enemy"] == "T":
                if label_ == "th":
                    th_list += [diff_x, diff_y]
                if label_ == "t":
                    t_list += [diff_x, diff_y]

        # ---- aim at the nearest target ---------------------------------- #
        for target_list in (th_list, t_list):
            if not target_list:
                continue
            nearest_x = min(target_list[::2], key=abs)
            idx = target_list.index(nearest_x)
            pyautogui.move(int(target_list[idx]), int(target_list[idx + 1]))
            if abs(target_list[idx]) < 12:
                pyautogui.click()

        # ---- preview ----------------------------------------------------- #
        if state.show_preview:
            cv2.imshow("cs-win", img0)
            cv2.waitKey(1)

    cv2.destroyAllWindows()
    print("[cs-win] stopped.")


if __name__ == "__main__":
    main()
