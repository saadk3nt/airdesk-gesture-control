#!/usr/bin/env python3
"""
AIRDESK - touchless desktop assistant (webcam + hand gestures)
===============================================================
Control your PC with simple hand gestures when your hands are busy, dirty,
far from the keyboard, or limited. Everything runs on your own computer:
no video is recorded or sent anywhere.

MODES
  Meeting   mic / camera / raise hand for Zoom, Teams, Meet + auto-lock
  Study     Pomodoro, eye-break and posture reminders, study log
  Reading   scroll, zoom and turn pages without touching anything
  Presenter laser pointer, pen, highlighter on top of any app + slide control
  Access    air mouse with dwell-click + on-screen keyboard
  Viewer    explore 3D models (.stl / .obj) and data (.csv) with gestures

NEW IN 5.0: auto mode per app, Browser + Media modes, command palette (Ctrl+K,
  Ctrl+Alt+Space anywhere), app launcher, text snippets, clipboard history, quick
  notes, reminders, window snapping, voice typing, activity log + stats, practice
  trainer, welcome tour, compact widget, power saver, light check, backup/restore.

GLOBAL GESTURES
  ROCK sign (index + pinky) held 0.8 s opens the MODE SWITCHER.
  In the switcher: THUMBS UP = next, THUMBS DOWN = previous,
                   FIST (hold) = select, ROCK (hold) = cancel.
  Every mode maps gestures to actions through the Gesture Map (editable).

OOP STRUCTURE
  Settings, Paths ......... configuration
  Platform, Win32 ......... Windows helpers (ctypes, no extra packages)
  InputInjector ........... mouse / keyboard / typing
  Hand, GestureRecognizer . landmarks -> gesture label
  HandTracker (Thread) .... camera + MediaPipe hands + face presence
  GestureEngine ........... smoothing, hold events, swipes -> Frame
  Action (ABC) ............ KeyAction, RunAction, UrlAction, BuiltinAction
  GestureMap .............. profiles: gesture -> action (JSON, editable)
  OverlayLayer / OverlayHub  transparent click-through drawing on screen
  OnScreenKeyboard ........ click-by-dwell keyboard
  Theme, FlatButton, Toggle, Slider ... custom dark widgets
  MainWindow + pages ...... Dashboard, Gestures, Study, Settings
  PomodoroTimer, PostureMonitor, PresenceGuard, StudyLog
  ModelLoader (ABC) ....... StlLoader, ObjLoader, DemoModels
  PointCloudView, ChartView, ViewerWindow
  Mode (ABC) .............. MeetingMode, StudyMode, ReadingMode,
                            PresenterMode, AccessMode, ViewerMode
  AirDeskApp .............. ties everything together

Run:        python airdesk.py   (or double-click AirDesk.pyw)
Self-test:  python airdesk.py --selftest
"""
import os, sys, math, time, json, csv, struct, threading, traceback, subprocess
import webbrowser, datetime, statistics, ctypes, urllib.request, copy
from abc import ABC, abstractmethod
from collections import deque, Counter
from dataclasses import dataclass, field, asdict, fields

import numpy as np
import cv2
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog

try:
    from PIL import Image, ImageTk, ImageGrab, ImageDraw
except ImportError:
    print("Pillow is required:  pip install pillow")
    raise

TAU = 2 * math.pi


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


# =====================================================================
#                         PATHS AND SETTINGS
# =====================================================================
class Paths:
    FROZEN = bool(getattr(sys, "frozen", False))          # running as AirDesk.exe (PyInstaller)
    BASE = os.path.dirname(os.path.abspath(sys.executable if FROZEN else __file__))
    DATA = os.path.join(BASE, "airdesk_data")
    SETTINGS = os.path.join(BASE, "airdesk_settings.json")
    GESTURE_MAP = os.path.join(BASE, "airdesk_gestures.json")
    HAND_MODEL = os.path.join(BASE, "hand_landmarker.task")
    FACE_MODEL = os.path.join(BASE, "blaze_face_short_range.tflite")
    HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task")
    FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
    STUDY_LOG = os.path.join(DATA, "study_log.csv")
    ANNOTATIONS = os.path.join(DATA, "annotations")

    @staticmethod
    def ensure(path):
        os.makedirs(path, exist_ok=True)
        return path


@dataclass
class Settings:
    camera_index: int = 0
    meeting_app: str = "Zoom"             # Zoom / Teams / Meet
    auto_lock: bool = False               # lock PC when you walk away
    auto_lock_seconds: int = 60
    dwell_seconds: float = 1.0            # access mode: hold still to click (Dwell method)
    click_method: str = "Thumb"           # access mode: "Thumb", "Pinch" or "Dwell"
    pointer_speed: float = 1.0            # trackpad-style pointer speed
    scroll_speed: float = 1.0             # two-finger scrolling speed
    natural_scroll: bool = False          # content follows the fingers (phone / Mac style)
    theme: str = "Light"                  # "Light" or "Dark"
    version: int = 5
    auto_mode: bool = False               # switch mode by itself when you change apps
    clipboard_history: bool = True
    power_saver: bool = True              # slower checks while no hand is in view
    stretch_minutes: int = 45             # 0 = off
    primary_hand: str = "Auto"            # "Auto", "Right" or "Left"
    hotkeys: bool = True                  # Ctrl+Alt+G / Space / M work in every app
    compact_on_minimize: bool = True      # show the small floating widget when minimized
    onboarded: bool = False               # welcome tour seen
    camera_hd: bool = False               # 1280x720 capture (sharper, more CPU)
    paused: bool = False                  # gestures off and camera released
    show_preview: bool = True
    focus_minutes: int = 25
    short_break_minutes: int = 5
    long_break_minutes: int = 15
    eye_break_minutes: int = 20
    posture_alerts: bool = True
    hold_scale: float = 1.0               # multiply all gesture hold times
    feedback_bubble: bool = True          # gesture bubble next to the cursor
    calibrated: bool = False              # calibration wizard applied

    @classmethod
    def load(cls):
        s = cls()
        try:
            with open(Paths.SETTINGS) as f:
                data = json.load(f)
            names = {f_.name for f_ in fields(cls)}
            for k, v in data.items():
                if k in names:
                    setattr(s, k, v)
            if data.get("version", 0) < 4:           # older versions: switch to the new relaxed pointer
                s.click_method = "Thumb"
                s.version = 4
        except Exception:
            pass
        if s.click_method not in ("Thumb", "Pinch", "Dwell"):
            s.click_method = "Thumb"
        if s.primary_hand not in ("Auto", "Right", "Left"):
            s.primary_hand = "Auto"
        if s.theme not in ("Light", "Dark"):
            s.theme = "Light"
        return s

    def save(self):
        try:
            with open(Paths.SETTINGS, "w") as f:
                json.dump(asdict(self), f, indent=2)
        except Exception as e:
            print("Could not save settings:", e)


# =====================================================================
#                     PLATFORM (Windows helpers)
# =====================================================================
class Platform:
    WIN = sys.platform == "win32"
    user32 = ctypes.windll.user32 if WIN else None
    _ready = False

    @classmethod
    def init(cls):
        """Declare ctypes signatures once (needed for 64-bit window handles)."""
        if not cls.WIN or cls._ready:
            return
        from ctypes import wintypes
        u = cls.user32
        u.GetParent.argtypes = [wintypes.HWND]
        u.GetParent.restype = wintypes.HWND
        u.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        u.GetWindowLongW.restype = ctypes.c_long
        u.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        u.SetWindowLongW.restype = ctypes.c_long
        u.GetForegroundWindow.restype = wintypes.HWND
        u.SetForegroundWindow.argtypes = [wintypes.HWND]
        u.IsIconic.argtypes = [wintypes.HWND]
        u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        u.IsWindowVisible.argtypes = [wintypes.HWND]
        u.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        cls.ENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        u.EnumWindows.argtypes = [cls.ENUMPROC, wintypes.LPARAM]
        cls._ready = True

    @classmethod
    def set_dpi_aware(cls):
        """Make Tk and SetCursorPos use the same (real) pixel coordinates."""
        if not cls.WIN:
            return
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                cls.user32.SetProcessDPIAware()
            except Exception:
                pass

    @classmethod
    def screen_size(cls):
        if cls.WIN:
            return cls.user32.GetSystemMetrics(0), cls.user32.GetSystemMetrics(1)
        return 1920, 1080

    @classmethod
    def dark_titlebar(cls, widget, dark=True):
        """Windows 10/11: light or dark window title bar to match the app."""
        if not cls.WIN:
            return
        try:
            widget.update_idletasks()
            hwnd = cls.user32.GetParent(widget.winfo_id()) or widget.winfo_id()
            on = ctypes.c_int(1 if dark else 0)
            for attr in (20, 19):
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), attr, ctypes.byref(on),
                                                              ctypes.sizeof(on)) == 0:
                    break
        except Exception:
            pass

    @classmethod
    def cursor_pos(cls, fallback=(0, 0)):
        """Where the real mouse cursor is now."""
        if cls.WIN:
            try:
                from ctypes import wintypes
                pt = wintypes.POINT()
                if cls.user32.GetCursorPos(ctypes.byref(pt)):
                    return float(pt.x), float(pt.y)
            except Exception:
                pass
        return float(fallback[0]), float(fallback[1])

    @classmethod
    def virtual_screen(cls, fallback):
        """All monitors together: (left, top, width, height)."""
        if cls.WIN:
            try:
                g = cls.user32.GetSystemMetrics
                w, h = g(78), g(79)
                if w > 0 and h > 0:
                    return g(76), g(77), w, h
            except Exception:
                pass
        return 0, 0, fallback[0], fallback[1]

    @classmethod
    def foreground_info(cls):
        """(window title, program file name) of the app you are using."""
        if not cls.WIN:
            return "", ""
        try:
            from ctypes import wintypes
            cls.init()
            hwnd = cls.user32.GetForegroundWindow()
            if not hwnd:
                return "", ""
            n = cls.user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            cls.user32.GetWindowTextW(hwnd, buf, n + 1)
            pid = wintypes.DWORD()
            cls.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            exe = ""
            k32 = ctypes.windll.kernel32
            hp = k32.OpenProcess(0x1000, False, pid.value)
            if hp:
                size = wintypes.DWORD(260)
                pbuf = ctypes.create_unicode_buffer(260)
                if k32.QueryFullProcessImageNameW(hp, 0, pbuf, ctypes.byref(size)):
                    exe = os.path.basename(pbuf.value)
                k32.CloseHandle(hp)
            return buf.value, exe
        except Exception:
            return "", ""

    @classmethod
    def on_battery(cls):
        if not cls.WIN:
            return False
        try:
            class SPS(ctypes.Structure):
                _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("pct", ctypes.c_byte),
                            ("saver", ctypes.c_byte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
            st = SPS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
                return st.ac == 0
        except Exception:
            pass
        return False

    @classmethod
    def set_app_id(cls):
        """Own taskbar icon instead of the Python one."""
        if cls.WIN:
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AirDesk.TouchlessDesktop")
            except Exception:
                pass

    @classmethod
    def lock_pc(cls):
        if cls.WIN:
            cls.user32.LockWorkStation()

    @staticmethod
    def beep(freq=880, ms=180, count=1):
        def _run():
            try:
                import winsound
                for _ in range(count):
                    winsound.Beep(int(freq), int(ms))
                    time.sleep(0.05)
            except Exception:
                pass
        threading.Thread(target=_run, daemon=True).start()

    @classmethod
    def style_window(cls, widget, click_through=True, no_activate=True):
        """Layered tool window: not in taskbar, optionally click-through / no focus."""
        if not cls.WIN:
            return
        cls.init()
        try:
            u = cls.user32
            wid = widget.winfo_id()
            hwnd = u.GetParent(wid) or wid
            ex = u.GetWindowLongW(hwnd, -20)
            ex |= 0x00080000 | 0x00000080            # LAYERED | TOOLWINDOW
            if click_through:
                ex |= 0x00000020                     # TRANSPARENT
            if no_activate:
                ex |= 0x08000000                     # NOACTIVATE
            u.SetWindowLongW(hwnd, -20, ex)
        except Exception as e:
            print("style_window failed:", e)

    @classmethod
    def foreground(cls):
        return cls.user32.GetForegroundWindow() if cls.WIN else None

    @classmethod
    def find_window(cls, hints):
        """First visible top-level window whose title contains any hint."""
        if not cls.WIN:
            return None
        cls.init()
        hints = [h.lower() for h in hints]
        found = []

        def cb(hwnd, lparam):
            if cls.user32.IsWindowVisible(hwnd):
                n = cls.user32.GetWindowTextLengthW(hwnd)
                if n > 0:
                    buf = ctypes.create_unicode_buffer(n + 1)
                    cls.user32.GetWindowTextW(hwnd, buf, n + 1)
                    title = buf.value.lower()
                    if not title.startswith("airdesk") and any(h in title for h in hints):
                        found.append(hwnd)
                        return False
            return True

        cls.user32.EnumWindows(cls.ENUMPROC(cb), 0)
        return found[0] if found else None

    @classmethod
    def focus(cls, hwnd):
        if not cls.WIN or not hwnd:
            return
        try:
            cls.user32.keybd_event(0x12, 0, 0, 0)            # tap ALT: allows focus change
            cls.user32.keybd_event(0x12, 0, 2, 0)
            if cls.user32.IsIconic(hwnd):
                cls.user32.ShowWindow(hwnd, 9)
            cls.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


Platform.init()


# =====================================================================
#                          INPUT INJECTION
# =====================================================================
class InputInjector:
    """Mouse / keyboard control. Does nothing off Windows but records a log
    of what it would have done (used by the self-test)."""
    VK = {"ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B,
          "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B, "tab": 0x09,
          "space": 0x20, "backspace": 0x08, "delete": 0x2E, "del": 0x2E,
          "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
          "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "insert": 0x2D,
          "printscreen": 0x2C, "volup": 0xAF, "voldown": 0xAE, "mute": 0xAD,
          "playpause": 0xB3, "next": 0xB0, "prev": 0xB1, "plus": 0xBB, "minus": 0xBD,
          "period": 0xBE, "comma": 0xBC}
    for _i in range(1, 13):
        VK[f"f{_i}"] = 0x6F + _i
    EXTENDED = {0x25, 0x26, 0x27, 0x28, 0x21, 0x22, 0x23, 0x24, 0x2D, 0x2E, 0x5B}
    MODS = ("ctrl", "control", "alt", "shift", "win")

    def __init__(self):
        self.ok = Platform.WIN
        self.log = deque(maxlen=300)
        self.counts = Counter()
        self.u = Platform.user32

    @classmethod
    def vk_of(cls, name):
        n = name.strip().lower()
        if n in cls.VK:
            return cls.VK[n]
        if len(n) == 1 and (n.isalnum()):
            return ord(n.upper())
        raise ValueError(f"unknown key '{name}'")

    # ----- mouse -----
    def move(self, x, y):
        self.log.append(("move", int(x), int(y)))
        self.counts["move"] += 1
        if self.ok:
            self.u.SetCursorPos(int(x), int(y))

    def button(self, down, right=False):
        self.log.append(("button", bool(down), bool(right)))
        self.counts[("rbutton" if right else "button") + ("_down" if down else "_up")] += 1
        if self.ok:
            flag = (0x0008 if down else 0x0010) if right else (0x0002 if down else 0x0004)
            self.u.mouse_event(flag, 0, 0, 0, 0)

    def click(self, right=False, double=False):
        for _ in range(2 if double else 1):
            self.button(True, right)
            self.button(False, right)

    def wheel(self, delta):
        self.log.append(("wheel", int(delta)))
        self.counts["wheel"] += 1
        self.counts["wheel_sum"] += int(delta)
        if self.ok:
            self.u.mouse_event(0x0800, 0, 0, ctypes.c_ulong(int(delta) & 0xFFFFFFFF), 0)

    def ctrl_wheel(self, delta):
        """Zoom in most apps: hold Ctrl while scrolling."""
        self._key(0x11, True)
        self.wheel(delta)
        self._key(0x11, False)

    # ----- keyboard -----
    def _key(self, vk, down):
        if self.ok:
            flags = (0 if down else 2) | (1 if vk in self.EXTENDED else 0)
            self.u.keybd_event(vk, 0, flags, 0)

    def key_combo(self, combo):
        parts = [p for p in combo.lower().replace(" ", "").split("+") if p]
        if not parts:
            return
        vks = [self.vk_of(p) for p in parts]
        self.log.append(("combo", combo.lower()))
        for vk in vks:
            self._key(vk, True)
        for vk in reversed(vks):
            self._key(vk, False)

    _INPUT = None

    @classmethod
    def _input_types(cls):
        if cls._INPUT is None:
            from ctypes import wintypes

            class KEYBDINPUT(ctypes.Structure):
                _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                            ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

            class MOUSEINPUT(ctypes.Structure):
                _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                            ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

            class _U(ctypes.Union):
                _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]

            class INPUT(ctypes.Structure):
                _fields_ = [("type", wintypes.DWORD), ("u", _U)]
            cls._INPUT = (INPUT, KEYBDINPUT)
        return cls._INPUT

    def type_text(self, text):
        """Type any text (any language, emoji) into the active app."""
        self.log.append(("text", text))
        self.counts["text"] += 1
        self.counts["chars"] += len(text)
        if not self.ok:
            return
        INPUT, KBD = self._input_types()
        for ch in text:
            if ch == "\n":
                self._key(0x0D, True)
                self._key(0x0D, False)
                continue
            data = ch.encode("utf-16-le")
            for k in range(0, len(data), 2):
                code = data[k] | (data[k + 1] << 8)
                arr = (INPUT * 2)()
                for idx, flags in enumerate((0x0004, 0x0004 | 0x0002)):        # UNICODE, UNICODE|KEYUP
                    arr[idx].type = 1
                    arr[idx].u.ki = KBD(0, code, flags, 0, 0)
                self.u.SendInput(2, ctypes.byref(arr), ctypes.sizeof(INPUT))

    def type_char(self, ch):
        self.log.append(("char", ch))
        if not self.ok:
            return
        res = self.u.VkKeyScanW(ord(ch))
        if res == -1:
            return
        vk, shift = res & 0xFF, (res >> 8) & 1
        if shift:
            self._key(0x10, True)
        self._key(vk, True)
        self._key(vk, False)
        if shift:
            self._key(0x10, False)

    def tap(self, name):
        self.log.append(("tap", name))
        vk = self.vk_of(name)
        self._key(vk, True)
        self._key(vk, False)

    def with_focus(self, hints, fn, restore=True):
        """Briefly focus a window whose title matches `hints`, run fn(), restore focus."""
        hwnd = Platform.find_window(hints) if self.ok else None
        if hwnd is None:
            fn()
            return False
        prev = Platform.foreground()
        Platform.focus(hwnd)
        time.sleep(0.15)
        fn()
        time.sleep(0.10)
        if restore and prev:
            Platform.focus(prev)
        return True


# =====================================================================
#                      HANDS AND GESTURE RECOGNITION
# =====================================================================
@dataclass
class Hand:
    cx: float; cy: float          # palm center (0..1, mirrored image)
    fx: float; fy: float          # index fingertip
    px: float; py: float          # pinch point (middle of thumb tip and index tip)
    mx: float; my: float          # index knuckle (stable pointer while pinching)
    size: float                   # palm size (bigger = closer to camera)
    score: float
    label: str                    # FIST OPEN POINT PEACE THREE ROCK PINCH THUMBS_UP THUMBS_DOWN -
    pinch_ratio: float = 1.0
    flags: tuple = (False, False, False, False, False)   # thumb, index, middle, ring, pinky
    handed: str = ""
    pts: object = None            # the 21 landmarks (for drawing the preview)
    mid_ratio: float = 1.0        # thumb tip to middle tip / palm (right-click pinch)
    index_len: float = 2.0        # wrist to index tip / palm (small = finger curled)
    middle_len: float = 2.0       # wrist to middle tip / palm
    thumb_press: float = 2.0      # thumb tip to the side of the index / middle knuckles (small = pressed)
    sx: float = 0.5               # between the index and middle fingertips (two-finger scrolling)
    sy: float = 0.5


class GestureRecognizer:
    """Turns the 21 hand landmarks into a Hand with a gesture label.

    Fingers are 'extended' when their joints are nearly straight, which works
    for any hand orientation. Thumbs up/down use the thumb direction."""
    LABELS = ["FIST", "OPEN", "POINT", "PEACE", "THREE", "ROCK", "PINCH",
              "THUMBS_UP", "THUMBS_DOWN"]

    @staticmethod
    def _unit_dot(a, b):
        return float(a @ b / ((np.linalg.norm(a) + 1e-9) * (np.linalg.norm(b) + 1e-9)))

    def analyze(self, P, score=1.0, handed=""):
        P = np.asarray(P, float)

        def d(a, b):
            return float(np.linalg.norm(P[a] - P[b]))

        palm = d(0, 9) + 1e-6

        def straight(mcp, pip, tip):
            c = self._unit_dot(P[pip] - P[mcp], P[tip] - P[pip])
            return c > 0.55 and d(tip, 0) > d(pip, 0) * 1.05

        idx, mid = straight(5, 6, 8), straight(9, 10, 12)
        rng, pnk = straight(13, 14, 16), straight(17, 18, 20)
        thumb_ext = (self._unit_dot(P[3] - P[2], P[4] - P[3]) > 0.6 and d(4, 5) / palm > 0.45)
        v = P[4] - P[2]
        nv = np.linalg.norm(v) + 1e-9
        thumb_up = thumb_ext and v[1] < -0.6 * nv
        thumb_down = thumb_ext and v[1] > 0.6 * nv
        curled = not (idx or mid or rng or pnk)
        pinch_ratio = d(4, 8) / palm

        if curled and thumb_up:
            label = "THUMBS_UP"
        elif curled and thumb_down:
            label = "THUMBS_DOWN"
        elif pinch_ratio < 0.32:
            label = "PINCH"
        elif idx and pnk and not mid and not rng:
            label = "ROCK"
        elif idx and mid and rng and not pnk:
            label = "THREE"
        elif idx and mid and not rng and not pnk:
            label = "PEACE"
        elif idx and not (mid or rng or pnk):
            label = "POINT"
        elif idx and mid and rng and pnk:
            label = "OPEN"
        elif curled:
            label = "FIST"
        else:
            label = "-"

        c = P[[0, 5, 9, 13, 17]].mean(axis=0)
        return Hand(float(c[0]), float(c[1]), float(P[8][0]), float(P[8][1]),
                    float((P[4][0] + P[8][0]) / 2), float((P[4][1] + P[8][1]) / 2),
                    float(P[5][0]), float(P[5][1]), float(palm), float(score), label,
                    float(pinch_ratio), (bool(thumb_ext), bool(idx), bool(mid), bool(rng), bool(pnk)),
                    handed, P, float(d(4, 12) / palm), float(d(8, 0) / palm), float(d(12, 0) / palm),
                    float(min(d(4, 5), d(4, 6), d(4, 9), d(4, 10)) / palm),
                    float((P[8][0] + P[12][0]) / 2), float((P[8][1] + P[12][1]) / 2))


@dataclass
class VisionState:
    hands: list = field(default_factory=list)
    face: tuple = None            # (x, y, w, h) normalized, or None
    face_enabled: bool = False
    stamp: float = 0.0
    seq: int = 0
    preview: object = None        # small BGR image with the skeleton drawn
    face_active: bool = False     # face detection actually running right now


CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
               (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),
               (18,19),(19,20),(0,17)]


class ModelFetcher:
    """Downloads the small MediaPipe model files on first run."""
    @staticmethod
    def ensure(path, url, say=lambda s: None):
        if os.path.exists(path) and os.path.getsize(path) > 10_000:
            return True
        try:
            say(f"downloading {os.path.basename(path)} ...")
            tmp = path + ".part"
            with urllib.request.urlopen(url, timeout=40) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, path)
            return True
        except Exception as e:
            say(f"download failed: {e}")
            return False


class FrameGrabber(threading.Thread):
    """Reads the camera as fast as it delivers frames and keeps only the newest one.
    Detection therefore never works on an old, buffered frame (the main source of lag)."""
    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap = cap
        self.cond = threading.Condition()
        self.frame, self.stamp, self.seq = None, 0.0, 0
        self.running = True
        self.failures = 0
        self.dropped = 0

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.failures += 1
                time.sleep(0.01)
                continue
            self.failures = 0
            with self.cond:
                if self.frame is not None and self.seq > self._taken:
                    self.dropped += 1          # an older frame was never used: skip it
                self.frame, self.stamp = frame, time.perf_counter()
                self.seq += 1
                self.cond.notify_all()

    _taken = 0

    def latest(self, after_seq, timeout=0.5):
        """Newest frame newer than after_seq -> (frame, seq, stamp), or (None, after_seq, 0)."""
        with self.cond:
            if self.seq <= after_seq:
                self.cond.wait(timeout)
            if self.seq <= after_seq:
                return None, after_seq, 0.0
            self._taken = self.seq
            return self.frame, self.seq, self.stamp

    def stop(self):
        self.running = False


class HandTracker(threading.Thread):
    """Camera + MediaPipe hand landmarks (+ optional face presence) in a thread."""
    def __init__(self, settings):
        super().__init__(daemon=True)
        self.settings = settings
        self.recognizer = GestureRecognizer()
        self.lock = threading.Lock()
        self.running = True
        self.state = VisionState()
        self.status = "starting"
        self.backend = ""
        self._last_preview = None
        self.preview_wanted = True                  # set by the UI (only draw when it is visible)
        self.need_face = lambda: True               # set by the app (only detect faces when used)
        self.reopen = False                         # set when camera settings change
        self.idle = False                           # power saver active (no hand for a while)
        self.brightness = 128.0                     # average camera brightness (0-255)
        self.grabber = None
        self._closers = []

    # ----- public -----
    def snapshot(self):
        with self.lock:
            return self.state

    def stop(self):
        self.running = False

    # ----- thread -----
    def run(self):
        try:
            self._run()
        except Exception as e:
            traceback.print_exc()
            self.status = f"crashed: {e}"

    def _say(self, s):
        if s != self.status:
            print("[tracker]", s)
        self.status = s

    def _publish_idle(self, face_enabled):
        with self.lock:
            self.state = VisionState([], None, face_enabled, time.perf_counter(), self.state.seq + 1, None)

    def _try_camera(self, idx):
        """DirectShow first, then Media Foundation (never OpenCV's catch-all, which can hang)."""
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if Platform.WIN else [None]
        for be in backends:
            try:
                cap = cv2.VideoCapture(idx, be) if be is not None else cv2.VideoCapture(idx)
            except Exception:
                continue
            if cap.isOpened():
                return cap
            cap.release()
        return None

    def _open_camera(self):
        """The chosen camera first; if it is busy or missing, any other camera that works."""
        want = self.settings.camera_index
        cap = None
        for idx in [want] + [i for i in range(3) if i != want]:
            cap = self._try_camera(idx)
            if cap is not None:
                self.camera_used = idx
                if idx != want:
                    print(f"[tracker] camera {want + 1} not available, using camera {idx + 1}")
                    self.settings.camera_index = idx          # remember the camera that works
                    self.settings.save()
                break
        if cap is None:
            return None
        w, h = (1280, 720) if self.settings.camera_hd else (640, 480)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # faster than raw YUY2 on most webcams
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        import mediapipe as mp
        self.mp = mp
        if not ModelFetcher.ensure(Paths.HAND_MODEL, Paths.HAND_URL, self._say):
            self._say("hand model missing - download hand_landmarker.task manually")
            return
        detect_hands = self._build_hand_detector()
        if detect_hands is None:
            self._say("no usable MediaPipe hand API")
            return
        ModelFetcher.ensure(Paths.FACE_MODEL, Paths.FACE_URL, lambda s: None)
        detect_face = self._build_face_detector()

        face_ok = detect_face is not None
        t0, last_ts, n, face = time.time(), -1, 0, None
        while self.running:
            if self.settings.paused:                    # release the camera: its light goes off
                self._say("paused")
                self._publish_idle(face_ok)
                while self.running and self.settings.paused:
                    time.sleep(0.1)
                continue
            cap = self._open_camera()
            if cap is None:
                self._say("camera busy or not found - close apps that use it (Zoom, Teams, Camera app, "
                          "Android emulator) or check Windows camera privacy settings")
                self._publish_idle(face_ok)
                time.sleep(2.0)
                continue
            self.reopen = False
            grabber = FrameGrabber(cap)
            grabber.start()
            self.grabber = grabber
            self._say(f"camera OK (camera {getattr(self, 'camera_used', 0) + 1})")
            seen = 0
            while self.running and not self.settings.paused and not self.reopen:
                frame, seq, stamp = grabber.latest(seen)
                if frame is None:
                    if grabber.failures > 60:
                        self._say("camera returns no frames")
                    continue
                seen = seq
                n_all = getattr(self, "_n_all", 0) + 1
                self._n_all = n_all
                if n_all % 15 == 0:                     # light check twice a second
                    small = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA)
                    self.brightness = float(small.mean())
                now_t = time.perf_counter()
                if n_all % 300 == 1:                    # every ~10 s: on battery? then save power sooner
                    self._battery = Platform.on_battery()
                quiet = 10.0 if getattr(self, "_battery", False) else 30.0
                self.idle = bool(self.settings.power_saver and now_t - getattr(self, "_last_hand_t", now_t) > quiet)
                if self.idle and n_all % 3:             # power saver: check 1 frame in 3 until a hand shows up
                    continue
                frame = cv2.flip(frame, 1)
                H, W = frame.shape[:2]
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                ts = max(int((time.time() - t0) * 1000), last_ts + 1)
                last_ts = ts
                n += 1

                hands = []
                try:
                    for P, score, handed in detect_hands(rgb, ts):
                        hands.append(self.recognizer.analyze(P, score, handed))
                    if hands or not hasattr(self, "_last_hand_t"):
                        self._last_hand_t = time.perf_counter()
                except Exception as e:
                    traceback.print_exc()
                    self._say(f"detection error: {e}")
                    time.sleep(0.5)
                face_active = face_ok and self.need_face()
                if not face_active:
                    face = None
                elif n % 4 == 0:                        # ~7 face checks a second is plenty
                    try:
                        boxes = detect_face(rgb, ts, W, H)
                        face = max(boxes, key=lambda b: b[2] * b[3]) if boxes else None
                    except Exception:
                        face = None

                if self.preview_wanted and self.settings.show_preview:
                    if n % 2 == 0:                      # 15 fps preview is smooth enough
                        self._last_preview = self._draw_preview(frame, hands, face)
                    preview = self._last_preview
                else:
                    preview = self._last_preview = None
                with self.lock:
                    self.state = VisionState(hands, face, face_ok, stamp, self.state.seq + 1, preview,
                                             face_active)
            grabber.stop()
            grabber.join(timeout=1.0)
            cap.release()
            self.grabber = None
        for close in self._closers:                     # free MediaPipe cleanly (no errors at exit)
            try:
                close()
            except Exception:
                pass

    def _draw_preview(self, frame, hands, face):
        W, H = 400, 300
        img = cv2.resize(frame, (W, H))
        for h in hands:
            if h.pts is None:
                continue
            P = (np.asarray(h.pts) * np.array([W, H])).astype(int)
            for a, b in CONNECTIONS:
                cv2.line(img, tuple(P[a]), tuple(P[b]), (255, 132, 10), 3, cv2.LINE_AA)
            for x, y in P:
                cv2.circle(img, (int(x), int(y)), 3, (255, 255, 255), -1, cv2.LINE_AA)
            text = h.label.replace("_", " ")
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            x0, y0 = int(h.cx * W) - tw // 2, int(h.cy * H) - 70
            x0, y0 = max(4, min(W - tw - 8, x0)), max(th + 8, y0)
            cv2.rectangle(img, (x0 - 8, y0 - th - 8), (x0 + tw + 8, y0 + 8), (30, 28, 28), -1)
            cv2.putText(img, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if face is not None:
            x, y, w, h_ = face
            cv2.rectangle(img, (int(x * W), int(y * H)), (int((x + w) * W), int((y + h_) * H)),
                          (88, 209, 48), 1, cv2.LINE_AA)
        return img

    # ----- detectors -----
    def _build_hand_detector(self):
        mp = self.mp
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            opts = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=Paths.HAND_MODEL),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
            det = vision.HandLandmarker.create_from_options(opts)
            self._closers.append(det.close)

            def detect(rgb, ts):
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = det.detect_for_video(img, ts)
                out = []
                for i, lm in enumerate(res.hand_landmarks or []):
                    P = np.array([[p.x, p.y] for p in lm])
                    try:
                        cat = res.handedness[i][0]
                        out.append((P, cat.score, cat.category_name))
                    except Exception:
                        out.append((P, 1.0, ""))
                return out
            self.backend = "tasks"
            return detect
        except Exception as e:
            print("[tracker] tasks API unavailable:", e)
        try:
            hands = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=0,
                                             min_detection_confidence=0.5,
                                             min_tracking_confidence=0.5)

            def detect_legacy(rgb, ts):
                res = hands.process(rgb)
                out = []
                for i, h in enumerate(res.multi_hand_landmarks or []):
                    P = np.array([[p.x, p.y] for p in h.landmark])
                    out.append((P, 1.0, ""))
                return out
            self.backend = "legacy"
            return detect_legacy
        except Exception as e:
            print("[tracker] legacy API unavailable:", e)
        return None

    def _build_face_detector(self):
        mp = self.mp
        try:
            if os.path.exists(Paths.FACE_MODEL):
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision
                opts = vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=Paths.FACE_MODEL),
                    running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5)
                det = vision.FaceDetector.create_from_options(opts)
                self._closers.append(det.close)

                def detect(rgb, ts, W, H):
                    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = det.detect_for_video(img, ts)
                    boxes = []
                    for d in res.detections or []:
                        b = d.bounding_box
                        boxes.append((b.origin_x / W, b.origin_y / H, b.width / W, b.height / H))
                    return boxes
                return detect
        except Exception as e:
            print("[tracker] face detector unavailable:", e)
        try:
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if not cascade.empty():
                def detect_haar(rgb, ts, W, H):
                    gray = cv2.cvtColor(cv2.resize(rgb, (320, 240)), cv2.COLOR_RGB2GRAY)
                    found = cascade.detectMultiScale(gray, 1.2, 5, minSize=(40, 40))
                    return [(x / 320, y / 240, w / 320, h / 240) for x, y, w, h in found]
                return detect_haar
        except Exception:
            pass
        return None


class FakeTracker:
    """Stand-in for tests: set .state by hand."""
    def __init__(self):
        self.state = VisionState()
        self.status = "fake"
        self.backend = "fake"

    def snapshot(self):
        return self.state

    def push(self, hands=None, face=None, face_enabled=True):
        self.state = VisionState(list(hands or []), face, face_enabled,
                                 time.perf_counter(), self.state.seq + 1, None, face_enabled)

    def stop(self):
        pass


# =====================================================================
#                          GESTURE ENGINE
# =====================================================================
@dataclass
class Frame:
    """Everything a Mode needs for one tick."""
    dt: float
    now: float
    hands: list
    primary: object               # Hand or None
    label: str                    # smoothed label of the primary hand ("NONE" if no hand)
    events: list                  # gesture events fired this tick, e.g. "FIST", "SWIPE_LEFT"
    face: tuple
    face_enabled: bool
    screen: tuple
    hold: tuple = None            # (gesture, progress 0..1) while a hold is building


class GestureEngine:
    """Smooths labels, fires 'hold' events and detects swipes."""
    HOLD = {"FIST": 0.6, "OPEN": 0.8, "PEACE": 0.55, "THREE": 0.55, "POINT": 0.55,
            "ROCK": 0.6, "PINCH": 0.5, "THUMBS_UP": 0.45, "THUMBS_DOWN": 0.45}
    STILL = 0.07                  # max palm movement allowed during a hold
    SWIPE_DIST, SWIPE_WINDOW, SWIPE_COOLDOWN = 0.30, 0.5, 0.9
    SWIPE_MAX_CY = 0.80           # swipes only count with the hand raised (not when reaching for the mouse)
    BOTH_HOLD = 1.0               # both hands open, held still

    def __init__(self, settings):
        self.settings = settings
        self.recent = deque(maxlen=3)
        self.label = "NONE"
        self.cur = "NONE"
        self.since = 0.0
        self.fired = False
        self.anchor = (0.0, 0.0)
        self.hist = deque()
        self.swipe_cool = 0.0
        self.both_t = 0.0
        self.both_fired = False

    def hold_time(self, label):
        return self.HOLD.get(label, 99.0) * self.settings.hold_scale

    def update(self, vision, dt, now, screen):
        hands = vision.hands if vision else []
        primary = max(hands, key=lambda h: h.size) if hands else None
        pref = getattr(self.settings, "primary_hand", "Auto")
        if len(hands) > 1 and pref in ("Left", "Right"):
            mine = [h for h in hands if h.handed == pref]
            if mine:
                primary = max(mine, key=lambda h: h.size)
        events = []

        # --- label smoothing (majority of last 5 frames) ---
        if primary is None:
            self.recent.clear()
            self.label = "NONE"
        else:
            self.recent.append(primary.label)
            lab, cnt = Counter(self.recent).most_common(1)[0]
            if cnt >= 2 or self.label == "NONE":
                self.label = lab

        # --- hold events (must stay still) ---
        self.swipe_cool = max(0.0, self.swipe_cool - dt)
        two = len(hands) >= 2
        if primary is None:
            self.cur, self.fired = "NONE", False
            self.hist.clear()
        else:
            if self.label != self.cur:
                self.cur, self.since, self.fired = self.label, now, False
                self.anchor = (primary.cx, primary.cy)
            else:
                moved = math.hypot(primary.cx - self.anchor[0], primary.cy - self.anchor[1])
                if moved > self.STILL:
                    self.anchor, self.since = (primary.cx, primary.cy), now
                elif (not self.fired and not two and self.label in self.HOLD
                      and now - self.since >= self.hold_time(self.label)):
                    self.fired = True
                    events.append(self.label)

            # --- swipes (open or ambiguous hand moving fast) ---
            self.hist.append((now, primary.cx, primary.cy))
            while self.hist and now - self.hist[0][0] > self.SWIPE_WINDOW:
                self.hist.popleft()
            if self.label in ("OPEN", "-") and self.swipe_cool <= 0 and len(self.hist) >= 3:
                t0, x0, y0 = self.hist[0]
                dx, dy = primary.cx - x0, primary.cy - y0
                if y0 > self.SWIPE_MAX_CY:
                    pass                          # started low (reaching for the mouse): ignore
                elif abs(dx) > self.SWIPE_DIST and abs(dx) > 1.6 * abs(dy):
                    events.append("SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT")
                elif abs(dy) > self.SWIPE_DIST and abs(dy) > 1.6 * abs(dx):
                    events.append("SWIPE_DOWN" if dy > 0 else "SWIPE_UP")
                if events and events[-1].startswith("SWIPE"):
                    self.swipe_cool = self.SWIPE_COOLDOWN
                    self.hist.clear()
                    self.fired, self.since = True, now

        # --- two open hands held still = BOTH_OPEN (alternative to the ROCK sign) ---
        both = two and all(h.label == "OPEN" for h in hands[:2])
        self.both_t = self.both_t + dt if both else 0.0
        hold = None
        if both:
            need = self.BOTH_HOLD * self.settings.hold_scale
            if self.both_t >= need and not self.both_fired:
                self.both_fired = True
                events.append("BOTH_OPEN")
            elif not self.both_fired:
                hold = ("BOTH_OPEN", clamp(self.both_t / need))
        else:
            self.both_fired = False
            if primary is not None and not two and self.label in self.HOLD and not self.fired:
                p = clamp((now - self.since) / self.hold_time(self.label))
                if p > 0.12:
                    hold = (self.label, p)

        return Frame(dt, now, list(hands), primary, self.label, events,
                     vision.face if vision else None,
                     vision.face_enabled if vision else False, screen, hold)


# =====================================================================
#                        ACTIONS AND GESTURE MAP
# =====================================================================
class Action(ABC):
    """Something a gesture can trigger."""
    @abstractmethod
    def run(self, app):
        ...

    @abstractmethod
    def describe(self):
        ...


class NoAction(Action):
    def run(self, app):
        pass

    def describe(self):
        return "do nothing"


class KeyAction(Action):
    """Press a key combination, e.g. 'ctrl+shift+m'."""
    def __init__(self, combo):
        self.combo = combo
        for part in combo.lower().replace(" ", "").split("+"):
            InputInjector.vk_of(part)           # raises ValueError for unknown keys

    def run(self, app):
        app.inject.key_combo(self.combo)

    def describe(self):
        return f"press {self.combo}"


class RunAction(Action):
    """Start a program or open a file/folder."""
    def __init__(self, command):
        self.command = command

    def run(self, app):
        try:
            if Platform.WIN and os.path.exists(self.command):
                os.startfile(self.command)
            else:
                subprocess.Popen(self.command, shell=True)
            app.toast(f"Opening {self.command}")
        except Exception as e:
            app.toast(f"Could not run: {e}")

    def describe(self):
        return f"run {self.command}"


class UrlAction(Action):
    def __init__(self, url):
        self.url = url

    def run(self, app):
        webbrowser.open(self.url)
        app.toast("Opening link")

    def describe(self):
        return f"open {self.url}"


class TypeAction(Action):
    """Type a piece of text, e.g. 'type:Thank you!'."""
    def __init__(self, text):
        self.text = text.replace("\\n", "\n")

    def run(self, app):
        app.type_text(self.text)

    def describe(self):
        return f"type \"{self.text[:30]}\""


class SnippetAction(Action):
    """Type a saved snippet by name, e.g. 'snippet:Kind regards'."""
    def __init__(self, name):
        self.name = name.strip()

    def run(self, app):
        text = app.snippets.get(self.name)
        if text is None:
            app.toast(f"No snippet called {self.name}", 3, "#ff9f0a")
        else:
            app.type_text(text, self.name)

    def describe(self):
        return f"type snippet {self.name}"


class BuiltinAction(Action):
    """One of AirDeskApp's named actions (act:lock, act:mute_mic ...)."""
    def __init__(self, name):
        self.name = name.strip().lower()

    def run(self, app):
        app.run_builtin(self.name)

    def describe(self):
        return f"AirDesk: {self.name}"


class ActionFactory:
    """Parses 'key:ctrl+c', 'run:notepad', 'url:https://...', 'act:lock'."""
    @staticmethod
    def parse(text):
        text = (text or "").strip()
        if not text or text.lower() in ("none", "act:none"):
            return NoAction()
        kind, _, value = text.partition(":")
        kind = kind.lower()
        if kind == "key":
            return KeyAction(value)
        if kind == "run":
            return RunAction(value)
        if kind == "url":
            return UrlAction(value if "://" in value else "https://" + value)
        if kind == "act":
            return BuiltinAction(value)
        if kind == "type":
            return TypeAction(value)
        if kind == "snippet":
            return SnippetAction(value)
        if ":" not in text:
            return BuiltinAction(text)
        raise ValueError(f"unknown action '{text}'")


class GestureMap:
    """profile -> {gesture event -> action text}. Saved as JSON, editable in the app."""
    EVENTS = ["FIST", "OPEN", "POINT", "PEACE", "THREE", "ROCK", "PINCH", "THUMBS_UP",
              "THUMBS_DOWN", "BOTH_OPEN", "SWIPE_LEFT", "SWIPE_RIGHT", "SWIPE_UP", "SWIPE_DOWN"]
    DEFAULTS = {
        "global": {"ROCK": "act:mode_switcher", "BOTH_OPEN": "act:mode_switcher"},
        "meeting": {
            "FIST": "act:mute_mic", "PEACE": "act:toggle_video", "OPEN": "act:raise_hand",
            "THREE": "act:screenshot", "THUMBS_UP": "act:next_window",
            "THUMBS_DOWN": "act:prev_window", "SWIPE_LEFT": "act:desktop_next",
            "SWIPE_RIGHT": "act:desktop_prev"},
        "study": {
            "THUMBS_UP": "act:pomodoro_toggle", "THUMBS_DOWN": "act:pomodoro_skip",
            "FIST": "act:pomodoro_reset", "PEACE": "act:break_now", "OPEN": "act:dismiss_alert"},
        "reading": {
            "THUMBS_UP": "act:page_next", "THUMBS_DOWN": "act:page_prev",
            "SWIPE_LEFT": "act:page_next", "SWIPE_RIGHT": "act:page_prev",
            "SWIPE_UP": "act:page_down", "SWIPE_DOWN": "act:page_up"},
        "presenter": {
            "SWIPE_LEFT": "key:right", "SWIPE_RIGHT": "key:left", "OPEN": "act:clear_ink",
            "THUMBS_DOWN": "act:undo_ink", "THUMBS_UP": "act:save_annotation",
            "PINCH": "act:export_pdf"},
        "access": {
            "FIST": "act:toggle_keyboard", "THREE": "act:double_click",
            "THUMBS_UP": "act:scroll_up", "THUMBS_DOWN": "act:scroll_down"},
        "viewer": {
            "THUMBS_UP": "act:viewer_next", "THUMBS_DOWN": "act:viewer_prev",
            "THREE": "act:viewer_reset", "OPEN": "act:viewer_autorotate"},
        "browser": {
            "SWIPE_RIGHT": "act:browser_back", "SWIPE_LEFT": "act:browser_forward",
            "THUMBS_UP": "act:next_tab", "THUMBS_DOWN": "act:prev_tab", "OPEN": "act:new_tab",
            "PINCH": "act:close_tab", "FIST": "act:reload"},
        "media": {
            "FIST": "act:play_pause", "THUMBS_UP": "act:next_track", "THUMBS_DOWN": "act:prev_track",
            "OPEN": "act:mute_volume"},
    }

    VERSION = 2

    def __init__(self, path=None):
        self.path = path or Paths.GESTURE_MAP
        self.migrated = []
        self.data = copy.deepcopy(self.DEFAULTS)
        self._cache = {}
        self.load()

    @property
    def profiles(self):
        return list(self.data.keys())

    def load(self):
        try:
            with open(self.path) as f:
                saved = json.load(f)
            version = saved.pop("_version", 1)
            if version < 2:
                saved = self._migrate_v1(saved)
            for profile, mapping in saved.items():
                if isinstance(mapping, dict):
                    self.data.setdefault(profile, {}).update(mapping)
        except Exception:
            pass
        self._cache.clear()

    def _migrate_v1(self, saved):
        """Old defaults that now clash with gestures the modes use continuously."""
        pres = saved.get("presenter", {})
        if pres.get("THREE") == "act:export_pdf":          # 3 fingers is now the highlighter
            pres.pop("THREE")
            pres.setdefault("PINCH", "act:export_pdf")
            self.migrated.append("presenter: export PDF moved from THREE to PINCH")
        view = saved.get("viewer", {})
        if view.get("FIST") == "act:viewer_reset":         # fist is now zoom-in
            view.pop("FIST")
            view.setdefault("THREE", "act:viewer_reset")
            self.migrated.append("viewer: reset moved from FIST to THREE")
        return saved

    def save(self):
        try:
            with open(self.path, "w") as f:
                json.dump({"_version": self.VERSION, **self.data}, f, indent=2)
        except Exception as e:
            print("Could not save gesture map:", e)

    def reset(self):
        self.data = copy.deepcopy(self.DEFAULTS)
        self._cache.clear()

    def get_text(self, profile, event):
        return self.data.get(profile, {}).get(event, "")

    def set_text(self, profile, event, text):
        ActionFactory.parse(text)               # validate first (raises ValueError)
        if text.strip():
            self.data.setdefault(profile, {})[event] = text.strip()
        else:
            self.data.get(profile, {}).pop(event, None)
        self._cache.clear()

    def lookup(self, profile, event):
        """Action for an event: profile first, then the global profile."""
        for prof in (profile, "global"):
            text = self.data.get(prof, {}).get(event)
            if text:
                if text not in self._cache:
                    try:
                        self._cache[text] = ActionFactory.parse(text)
                    except ValueError:
                        self._cache[text] = NoAction()
                return self._cache[text]
        return None


MEETING_HOTKEYS = {
    "Zoom":  {"mute": "alt+a", "video": "alt+v", "hand": "alt+y", "title": ["zoom"]},
    "Teams": {"mute": "ctrl+shift+m", "video": "ctrl+shift+o", "hand": "ctrl+shift+k",
              "title": ["teams"]},
    "Meet":  {"mute": "ctrl+d", "video": "ctrl+e", "hand": "ctrl+alt+h",
              "title": ["meet \u2013", "meet -", "google meet"]},
}

BUILTIN_HELP = {
    "mode_switcher": "open the mode switcher", "lock": "lock the PC",
    "mute_mic": "toggle microphone in the meeting app", "toggle_video": "toggle camera",
    "raise_hand": "raise hand in the meeting app", "next_window": "Alt+Tab forward",
    "prev_window": "Alt+Shift+Tab", "desktop_next": "next virtual desktop",
    "desktop_prev": "previous virtual desktop", "screenshot": "Win+Shift+S snipping tool",
    "volume_up": "volume up", "volume_down": "volume down", "mute_volume": "mute sound",
    "play_pause": "play / pause media", "next_track": "next track", "prev_track": "previous track",
    "page_next": "next page (Right arrow)", "page_prev": "previous page (Left arrow)",
    "page_down": "Page Down", "page_up": "Page Up", "scroll_up": "scroll up",
    "scroll_down": "scroll down", "zoom_in": "Ctrl + wheel up", "zoom_out": "Ctrl + wheel down",
    "pomodoro_toggle": "start / pause timer", "pomodoro_skip": "skip to next phase",
    "pomodoro_reset": "reset timer", "break_now": "start a break now",
    "dismiss_alert": "dismiss reminders", "clear_ink": "clear drawings",
    "undo_ink": "undo last stroke", "save_annotation": "save annotated screenshot",
    "export_pdf": "export annotations as PDF", "right_click": "right click",
    "double_click": "double click", "toggle_keyboard": "show / hide on-screen keyboard",
    "viewer_next": "next model / column", "viewer_prev": "previous model / column",
    "viewer_reset": "reset view", "viewer_autorotate": "toggle auto-rotate",
    "snap_left": "snap the window to the left half", "snap_right": "snap the window to the right half",
    "maximize": "maximize the window", "minimize": "minimize the window",
    "show_desktop": "show the desktop", "task_view": "show all windows (Task View)",
    "close_window": "close the window (Alt+F4)", "dictate": "start voice typing (Win+H)",
    "magnifier": "open the magnifier", "magnifier_off": "close the magnifier",
    "emoji_panel": "open the emoji panel", "screenshot_save": "save a full screenshot",
    "browser_back": "go back", "browser_forward": "go forward", "new_tab": "open a new tab",
    "close_tab": "close the tab", "next_tab": "next tab", "prev_tab": "previous tab", "reload": "reload the page",
    "open_launcher": "open the app launcher", "open_palette": "open the command palette",
    "paste_previous": "paste the item you copied before the last one",
    "note_from_clipboard": "save the clipboard to quick notes", "compact_view": "show the compact widget",
    "none": "do nothing",
}


# =====================================================================
#                 TRANSPARENT OVERLAY (drawn on top of any app)
# =====================================================================
def round_poly(x0, y0, x1, y1, r):
    """Points for a rounded rectangle (use with create_polygon(..., smooth=True))."""
    r = max(1, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    return [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1,
            x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]


@dataclass
class Stroke:
    kind: str                 # "pen" or "highlight"
    color: str
    width: int
    points: list = field(default_factory=list)
    item: int = 0
    layer: object = None


class OverlayLayer:
    """A borderless, always-on-top, click-through, transparent window with a canvas."""
    TRANS = "#010203"

    def __init__(self, root, screen, alpha=1.0, name="overlay"):
        self.w, self.h = screen
        self.win = tk.Toplevel(root)
        self.win.title("AirDesk " + name)
        self.win.overrideredirect(True)
        self.win.geometry(f"{self.w}x{self.h}+0+0")
        for opt, val in (("-topmost", True), ("-transparentcolor", self.TRANS)):
            try:
                self.win.attributes(opt, val)
            except tk.TclError:
                pass
        if alpha < 1.0:
            try:
                self.win.attributes("-alpha", alpha)
            except tk.TclError:
                pass
        self.canvas = tk.Canvas(self.win, width=self.w, height=self.h, bg=self.TRANS,
                                highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.win.update_idletasks()
        Platform.style_window(self.win, click_through=True, no_activate=True)

    def show(self):
        self.win.deiconify()

    def hide(self):
        self.win.withdraw()

    def destroy(self):
        try:
            self.win.destroy()
        except tk.TclError:
            pass


class OverlayHub:
    """Everything AirDesk draws on screen: toasts, laser, ink, dwell ring, timer."""
    FONT = ("Segoe UI", 16, "bold")

    def __init__(self, root, screen):
        self.root, self.screen = root, screen
        self.ink = OverlayLayer(root, screen, 1.0, "ink")
        self.hl = None                                  # highlighter layer (created lazily)
        self.strokes, self.current = [], None
        self._laser = None
        self._dwell = None
        self._toast_job = None
        self._badge_text = None
        self._timer_text = None
        self.c = self.ink.canvas

    # ----- texts -----
    def toast(self, text, secs=2.2, color="#0a84ff"):
        c = self.c
        c.delete("toast")
        if self._toast_job:
            self.root.after_cancel(self._toast_job)
        tid = c.create_text(self.screen[0] // 2 + 16, self.screen[1] - 150, text=text,
                            fill="white", font=("Segoe UI", 15, "bold"), tags="toast")
        x0, y0, x1, y1 = c.bbox(tid)
        box = c.create_polygon(round_poly(x0 - 46, y0 - 14, x1 + 26, y1 + 14, 18), smooth=True,
                               fill="#1c1c1e", outline=color, width=2, tags="toast")
        c.create_oval(x0 - 30, (y0 + y1) / 2 - 6, x0 - 18, (y0 + y1) / 2 + 6, fill=color,
                      outline="", tags="toast")
        c.tag_lower(box, tid)
        self._toast_job = self.root.after(int(secs * 1000), lambda: c.delete("toast"))

    def badge(self, text):
        if text == self._badge_text:
            return
        self._badge_text = text
        self.c.delete("badge")
        if text:
            tid = self.c.create_text(self.screen[0] // 2, 24, text=text, fill="#0a84ff",
                                     font=("Segoe UI", 11, "bold"), tags="badge")
            x0, y0, x1, y1 = self.c.bbox(tid)
            r = self.c.create_polygon(round_poly(x0 - 16, y0 - 6, x1 + 16, y1 + 6, 14), smooth=True,
                                      fill="#1c1c1e", outline="#3a3a3c", width=1, tags="badge")
            self.c.tag_lower(r, tid)

    def timer(self, text, color="#0a84ff"):
        key = (text, color)
        if key == self._timer_text:
            return
        self._timer_text = key
        self.c.delete("timer")
        if text:
            tid = self.c.create_text(self.screen[0] - 34, 40, text=text, fill=color, anchor="e",
                                     font=("Consolas", 26, "bold"), tags="timer")
            x0, y0, x1, y1 = self.c.bbox(tid)
            r = self.c.create_polygon(round_poly(x0 - 16, y0 - 8, x1 + 16, y1 + 8, 16), smooth=True,
                                      fill="#1c1c1e", outline=color, width=2, tags="timer")
            self.c.tag_lower(r, tid)

    # ----- laser pointer -----
    def laser(self, x, y):
        c = self.c
        if x is None:
            if self._laser:
                for i in self._laser:
                    c.delete(i)
                self._laser = None
            return
        if self._laser is None:
            self._laser = [c.create_oval(0, 0, 0, 0, fill="#5a0000", outline="", tags="laser"),
                           c.create_oval(0, 0, 0, 0, fill="#ff2a2a", outline="", tags="laser"),
                           c.create_oval(0, 0, 0, 0, fill="white", outline="", tags="laser")]
        for item, r in zip(self._laser, (22, 12, 4)):
            c.coords(item, x - r, y - r, x + r, y + r)
        c.tag_raise("laser")

    # ----- hold progress (shows how long to keep a gesture still) -----
    def hold(self, label, progress=0.0):
        key = None if label is None else (label, int(progress * 24))
        if key == getattr(self, "_hold_key", None):
            return
        self._hold_key = key
        c = self.c
        c.delete("holdring")
        if label is None:
            return
        cx, cy, r = self.screen[0] // 2, 96, 24
        c.create_polygon(round_poly(cx - 110, cy - 38, cx + 110, cy + 54, 20), smooth=True,
                         fill="#1c1c1e", outline="#3a3a3c", tags="holdring")
        c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#3a3a3c", width=6, tags="holdring")
        c.create_arc(cx - r, cy - r, cx + r, cy + r, style="arc", outline="#30d158", width=6,
                     start=90, extent=-max(1.0, 359.0 * progress), tags="holdring")
        c.create_text(cx, cy + r + 14, text=label.replace("_", " ") + " - keep still", fill="#30d158",
                      font=("Segoe UI", 10, "bold"), tags="holdring")

    # ----- gesture feedback bubble (follows the cursor) -----
    def bubble(self, x, y, title, sub, progress, done=False):
        """Small dark bubble beside the cursor: ring that fills while you hold a gesture, the gesture
        name and what it will do. done=True shows a green tick for a moment."""
        if title is None:
            if getattr(self, "_bub_key", None) is not None and not getattr(self, "_bub_done", False):
                self._bub_key = None
                self.c.delete("bubble")
            return
        key = (title, sub, int(progress * 30), int(x) // 3, int(y) // 3, done)
        if key == getattr(self, "_bub_key", None):
            return
        if getattr(self, "_bub_done", False) and not done:
            return                                    # let the tick finish showing
        self._bub_key = key
        c = self.c
        c.delete("bubble")
        sw, sh = self.screen
        f1, f2 = ("Segoe UI", 11, "bold"), ("Segoe UI", 9)
        t1 = c.create_text(0, 0, text=title, font=f1, anchor="nw", tags="bubble")
        t2 = c.create_text(0, 0, text=sub, font=f2, anchor="nw", tags="bubble") if sub else None
        w1 = c.bbox(t1)[2] - c.bbox(t1)[0]
        w2 = (c.bbox(t2)[2] - c.bbox(t2)[0]) if t2 else 0
        W, H = max(w1, w2) + 70, 52 if sub else 42
        bx = x + 26 if x + 26 + W < sw else x - 26 - W
        by = y + 22 if y + 22 + H < sh else y - 22 - H
        accent = "#30d158"
        body = c.create_polygon(round_poly(bx, by, bx + W, by + H, H / 2), smooth=True, fill="#1c1c1e",
                                outline=accent if done else "#3a3a3c", width=2 if done else 1, tags="bubble")
        cx, cy, r = bx + 24, by + H / 2, 12
        if done:
            c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=accent, outline="", tags="bubble")
            c.create_line(cx - 5, cy, cx - 1, cy + 4, cx + 6, cy - 4, fill="#ffffff", width=3,
                          capstyle="round", joinstyle="round", tags="bubble")
        else:
            c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#3a3a3c", width=4, tags="bubble")
            if progress > 0.01:
                c.create_arc(cx - r, cy - r, cx + r, cy + r, style="arc", outline=accent, width=4, start=90,
                             extent=-max(1.0, 359.0 * progress), tags="bubble")
        c.itemconfigure(t1, fill="#ffffff")
        c.coords(t1, bx + 46, by + (8 if sub else 12))
        if t2:
            c.itemconfigure(t2, fill="#98989d" if not done else "#30d158")
            c.coords(t2, bx + 46, by + 28)
        c.tag_lower(body, t1)
        c.tag_raise("bubble")
        if done:
            self._bub_done = True
            if getattr(self, "_bub_job", None):
                self.root.after_cancel(self._bub_job)

            def clear():
                self._bub_done, self._bub_key, self._bub_job = False, None, None
                c.delete("bubble")
            self._bub_job = self.root.after(900, clear)

    # ----- dwell ring -----
    def dwell(self, x, y, progress):
        c = self.c
        if x is None:
            if self._dwell:
                c.delete(self._dwell)
                self._dwell = None
            return
        r = 26
        if self._dwell is None:
            self._dwell = c.create_arc(0, 0, 0, 0, style="arc", outline="#00e5ff", width=6,
                                       start=90, extent=0, tags="dwell")
        c.coords(self._dwell, x - r, y - r, x + r, y + r)
        c.itemconfigure(self._dwell, extent=-max(1.0, 359.0 * progress))
        c.tag_raise("dwell")

    # ----- ink -----
    def _layer_for(self, kind):
        if kind == "highlight":
            if self.hl is None:
                self.hl = OverlayLayer(self.root, self.screen, 0.40, "highlight")
            return self.hl
        return self.ink

    def begin_stroke(self, kind="pen", color="#ff3b3b", width=5):
        if kind == "highlight":
            color, width = "#ffe600", 26
        self.current = Stroke(kind, color, width, [], 0, self._layer_for(kind))

    def add_point(self, x, y):
        s = self.current
        if s is None:
            return
        if s.points and math.hypot(x - s.points[-1][0], y - s.points[-1][1]) < 2:
            return
        s.points.append((x, y))
        if len(s.points) == 1:
            return
        flat = [v for p in s.points for v in p]
        cv = s.layer.canvas
        if not s.item:
            s.item = cv.create_line(*flat, fill=s.color, width=s.width, capstyle="round",
                                    joinstyle="round", smooth=len(s.points) > 3, tags="stroke")
            self.strokes.append(s)
        else:
            cv.coords(s.item, *flat)
            cv.itemconfigure(s.item, smooth=len(s.points) > 3)

    def end_stroke(self):
        self.current = None

    def undo(self):
        self.current = None
        if self.strokes:
            s = self.strokes.pop()
            s.layer.canvas.delete(s.item)
            return True
        return False

    def clear_ink(self):
        self.current = None
        for s in self.strokes:
            s.layer.canvas.delete(s.item)
        self.strokes.clear()

    # ----- mode switcher panel -----
    def switcher(self, items, index, title="MODE SWITCHER",
                 hint="THUMBS UP / DOWN = move     FIST = select     ROCK or both hands = cancel"):
        c = self.c
        c.delete("switcher")
        if not items:
            return
        w, h = self.screen
        pw, row = 540, 52
        ph = 100 + row * len(items)
        x0, y0 = (w - pw) // 2, (h - ph) // 2
        c.create_polygon(round_poly(x0, y0, x0 + pw, y0 + ph, 24), smooth=True, fill="#1c1c1e",
                         outline="#0a84ff", width=2, tags="switcher")
        c.create_text(w // 2, y0 + 34, text=title, fill="#0a84ff",
                      font=("Segoe UI", 16, "bold"), tags="switcher")
        for i, text in enumerate(items):
            ry = y0 + 66 + i * row
            if i == index:
                c.create_polygon(round_poly(x0 + 20, ry, x0 + pw - 20, ry + row - 8, 14), smooth=True,
                                 fill="#0a84ff", tags="switcher")
            c.create_text(w // 2, ry + (row - 8) // 2, text=text,
                          fill="#ffffff" if i == index else "#f5f5f7",
                          font=("Segoe UI", 15, "bold"), tags="switcher")
        c.create_text(w // 2, y0 + ph - 20,
                      text=hint,
                      fill="#98989d", font=("Segoe UI", 10), tags="switcher")
        c.tag_raise("switcher")

    def hide_switcher(self):
        self.c.delete("switcher")

    def destroy(self):
        self.ink.destroy()
        if self.hl:
            self.hl.destroy()


# =====================================================================
#                         ON-SCREEN KEYBOARD
# =====================================================================
class OnScreenKeyboard:
    """Click-by-dwell keyboard. The window never takes focus, so the keys
    you press go to whatever app you were typing in."""
    ROWS = [list("1234567890") + ["BKSP"],
            list("QWERTYUIOP"),
            list("ASDFGHJKL") + ["ENTER"],
            ["SHIFT"] + list("ZXCVBNM") + [",", "."],
            ["ESC", "TAB", "SPACE", "<", ">", "?"]]
    WIDTH = {"BKSP": 2, "ENTER": 2, "SHIFT": 2, "SPACE": 6, "ESC": 2, "TAB": 2}
    UNIT, GAP, PAD = 58, 6, 12

    @classmethod
    def _kw(cls, key):
        n = cls.WIDTH.get(key, 1)
        return n * cls.UNIT + (n - 1) * cls.GAP

    def __init__(self, root, screen, injector):
        self.inject = injector
        self.screen = screen
        self.shift = False
        self.visible = False
        self.layout = []                                # (label, x0, y0, x1, y1)
        rows_w = [sum(self._kw(k) + self.GAP for k in row) for row in self.ROWS]
        self.w = int(max(rows_w) + 2 * self.PAD)
        self.h = int(len(self.ROWS) * (self.UNIT + self.GAP) + 2 * self.PAD)
        self.win = tk.Toplevel(root)
        self.win.title("AirDesk keyboard")
        self.win.overrideredirect(True)
        try:
            self.win.attributes("-topmost", True)
        except tk.TclError:
            pass
        x = (screen[0] - self.w) // 2
        y = screen[1] - self.h - 70
        self.win.geometry(f"{self.w}x{self.h}+{x}+{y}")
        self.canvas = tk.Canvas(self.win, width=self.w, height=self.h, bg="#1c1c1e",
                                highlightthickness=2, highlightbackground="#0a84ff")
        self.canvas.pack()
        self._build()
        self.canvas.bind("<Button-1>", self._on_click)
        self.win.update_idletasks()
        Platform.style_window(self.win, click_through=False, no_activate=True)
        self.win.withdraw()

    def _build(self):
        c = self.canvas
        c.delete("all")
        self.layout.clear()
        for r, row in enumerate(self.ROWS):
            total = sum(self._kw(k) + self.GAP for k in row) - self.GAP
            x = (self.w - total) / 2
            y = self.PAD + r * (self.UNIT + self.GAP)
            for key in row:
                wk = self._kw(key)
                self.layout.append((key, x, y, x + wk, y + self.UNIT))
                active = key == "SHIFT" and self.shift
                c.create_polygon(round_poly(x, y, x + wk, y + self.UNIT, 12), smooth=True,
                                 fill="#0a84ff" if active else "#2c2c2e", outline="#3a3a3c", width=1)
                label = key if len(key) > 1 or not key.isalpha() else (key if self.shift else key.lower())
                c.create_text(x + wk / 2, y + self.UNIT / 2, text=label,
                              fill="#ffffff" if active else "#f5f5f7", font=("Segoe UI", 15, "bold"))
                x += wk + self.GAP

    def show(self):
        self.visible = True
        self.win.deiconify()

    def hide(self):
        self.visible = False
        self.win.withdraw()

    def toggle(self):
        self.hide() if self.visible else self.show()

    def hit(self, sx, sy):
        """Which key is under screen point (sx, sy)? None if outside / hidden."""
        if not self.visible:
            return None
        lx, ly = sx - self.win.winfo_rootx(), sy - self.win.winfo_rooty()
        for key, x0, y0, x1, y1 in self.layout:
            if x0 <= lx <= x1 and y0 <= ly <= y1:
                return key
        return None

    def _on_click(self, e):
        for key, x0, y0, x1, y1 in self.layout:
            if x0 <= e.x <= x1 and y0 <= e.y <= y1:
                self.press(key)
                return

    def press(self, key):
        if key == "SHIFT":
            self.shift = not self.shift
            self._build()
        elif key == "BKSP":
            self.inject.tap("backspace")
        elif key == "ENTER":
            self.inject.tap("enter")
        elif key == "SPACE":
            self.inject.tap("space")
        elif key == "TAB":
            self.inject.tap("tab")
        elif key == "ESC":
            self.inject.tap("esc")
        elif key == "<":
            self.inject.tap("left")
        elif key == ">":
            self.inject.tap("right")
        elif len(key) == 1:
            ch = key.upper() if self.shift else key.lower()
            self.inject.type_char(ch)
            if self.shift:
                self.shift = False
                self._build()

    def destroy(self):
        try:
            self.win.destroy()
        except tk.TclError:
            pass


# =====================================================================
#              STUDY / WORK SERVICES (timer, posture, presence)
# =====================================================================
class PomodoroTimer:
    FOCUS, SHORT, LONG = "FOCUS", "SHORT BREAK", "LONG BREAK"

    def __init__(self, focus_min=25, short_min=5, long_min=15, cycles=4):
        self.durations = {self.FOCUS: focus_min * 60, self.SHORT: short_min * 60,
                          self.LONG: long_min * 60}
        self.cycles = cycles
        self.reset()

    def configure(self, focus_min, short_min, long_min):
        self.durations = {self.FOCUS: focus_min * 60, self.SHORT: short_min * 60,
                          self.LONG: long_min * 60}
        if not self.running:
            self.remaining = self.durations[self.phase]

    def reset(self):
        self.phase = self.FOCUS
        self.remaining = self.durations[self.FOCUS]
        self.running = False
        self.completed = 0

    def toggle(self):
        self.running = not self.running
        return self.running

    def _enter(self, phase):
        self.phase = phase
        self.remaining = self.durations[phase]

    def start_break(self):
        long_ = self.completed > 0 and self.completed % self.cycles == 0
        self._enter(self.LONG if long_ else self.SHORT)
        self.running = True

    def skip(self):
        return self._advance()

    def _advance(self):
        if self.phase == self.FOCUS:
            self.completed += 1
            self._enter(self.LONG if self.completed % self.cycles == 0 else self.SHORT)
            return "focus_done"
        self._enter(self.FOCUS)
        return "break_done"

    def update(self, dt):
        """Returns 'focus_done' / 'break_done' when a phase ends, else None."""
        if not self.running:
            return None
        self.remaining -= dt
        if self.remaining <= 0:
            return self._advance()
        return None

    @property
    def text(self):
        s = max(0, int(self.remaining + 0.99))
        return f"{s // 60:02d}:{s % 60:02d}"


class PostureMonitor:
    """Learns your normal face position, then warns if you slouch or lean in."""
    CALIBRATION_SECONDS = 8.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.samples, self.base = [], None
        self.calib_left = self.CALIBRATION_SECONDS
        self.bad = 0.0
        self.cool = 0.0

    def update(self, face, dt):
        """face = (x, y, w, h) normalized or None. Returns a warning string or None."""
        self.cool = max(0.0, self.cool - dt)
        if face is None:
            self.bad = max(0.0, self.bad - dt)
            return None
        x, y, w, h = face
        cy = y + h / 2
        if self.base is None:
            self.samples.append((cy, h))
            self.calib_left -= dt
            if self.calib_left <= 0 and len(self.samples) >= 5:
                self.base = (statistics.median(s[0] for s in self.samples),
                             statistics.median(s[1] for s in self.samples))
            return None
        b_cy, b_h = self.base
        problem = None
        if h > b_h * 1.25:
            problem = "You are too close to the screen - sit back a little"
        elif cy > b_cy + 0.10:
            problem = "Sit up straight - your head is dropping"
        self.bad = self.bad + dt if problem else max(0.0, self.bad - dt * 2)
        if problem and self.bad > 6.0 and self.cool <= 0:
            self.cool, self.bad = 120.0, 0.0
            return problem
        return None


class PresenceGuard:
    """Locks the PC after you have been gone (no face, no hand) for a while."""
    def __init__(self, seconds=60, warn=10):
        self.seconds, self.warn = seconds, warn
        self.absent = 0.0

    def update(self, present, dt, enabled):
        """Returns ('ok', 0) | ('warn', seconds_left) | ('lock', 0)."""
        if not enabled or present:
            self.absent = 0.0
            return "ok", 0
        self.absent += dt
        if self.absent >= self.seconds:
            self.absent = 0.0
            return "lock", 0
        if self.absent >= self.seconds - self.warn:
            return "warn", int(self.seconds - self.absent) + 1
        return "ok", 0


class StudyLog:
    HEADER = ["date", "start", "end", "focus_minutes", "face_presence_pct", "breaks_taken"]

    def __init__(self, path=None):
        self.path = path or Paths.STUDY_LOG

    def append(self, start, end, minutes, presence_pct, breaks):
        Paths.ensure(os.path.dirname(self.path))
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.HEADER)
            w.writerow([start.date().isoformat(), start.strftime("%H:%M"), end.strftime("%H:%M"),
                        round(minutes, 1), round(presence_pct, 1), breaks])

    def rows(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f))

    def summary(self, days=7):
        today = datetime.date.today()
        per_day = {}
        for r in self.rows():
            try:
                d = datetime.date.fromisoformat(r["date"])
                if (today - d).days < days:
                    per_day[d] = per_day.get(d, 0.0) + float(r["focus_minutes"])
            except Exception:
                continue
        lines = [f"{d.isoformat()}  {m:6.1f} min focused" for d, m in sorted(per_day.items())]
        total = sum(per_day.values())
        lines.append(f"Total last {days} days: {total:.0f} min ({total / 60:.1f} h)")
        return lines


class StudyService:
    """Runs the Pomodoro timer, eye-break and posture reminders. Works in the
    background, so the timer keeps going while you use other modes."""
    def __init__(self, app):
        self.app = app
        s = app.settings
        self.timer = PomodoroTimer(s.focus_minutes, s.short_break_minutes, s.long_break_minutes)
        self.posture = PostureMonitor()
        self.log = StudyLog()
        self.focus_active = 0.0               # seconds of focused work since last eye break
        self.session_start = None
        self.session_seen = self.session_total = 0.0
        self.breaks = 0
        self.alert_text = ""

    def start_pause(self):
        running = self.timer.toggle()
        if running and self.timer.phase == PomodoroTimer.FOCUS and self.session_start is None:
            self.session_start = datetime.datetime.now()
            self.session_seen = self.session_total = 0.0
        return running

    def _finish_session(self):
        if self.session_start is not None and self.session_total > 1:
            minutes = self.timer.durations[PomodoroTimer.FOCUS] / 60.0
            pct = 100.0 * self.session_seen / max(self.session_total, 1e-6)
            self.log.append(self.session_start, datetime.datetime.now(), minutes, pct, self.breaks)
        self.session_start = None

    def update(self, f, dt, active):
        s = self.app.settings
        present = (f.face is not None) if f.face_enabled else True
        ev = self.timer.update(dt)
        if self.timer.running and self.timer.phase == PomodoroTimer.FOCUS:
            self.session_total += dt
            if present:
                self.session_seen += dt
                self.focus_active += dt
        if ev == "focus_done":
            self._finish_session()
            self.app.toast("Focus session complete - take a break!", 5, "#30d158")
            Platform.beep(880, 200, 3)
            self.breaks += 1
        elif ev == "break_done":
            self.app.toast("Break over - back to focus", 4)
            Platform.beep(660, 250, 2)
            self.session_start = datetime.datetime.now()
            self.session_seen = self.session_total = 0.0
        if self.focus_active >= s.eye_break_minutes * 60:
            self.focus_active = 0.0
            self.app.toast("20-20-20: look at something 20 feet away for 20 seconds", 9, "#ffd60a")
            Platform.beep(520, 300, 2)
        if (active or self.timer.running) and s.posture_alerts and f.face_enabled:
            msg = self.posture.update(f.face, dt)
            if msg:
                self.app.toast(msg, 5, "#ff9f0a")
                Platform.beep(400, 300)

    def dismiss(self):
        self.focus_active = 0.0
        self.alert_text = ""
        self.app.hub.c.delete("toast")


# =====================================================================
#                 VIEWER ENGINE (3D models and data)
# =====================================================================
@dataclass
class Mesh:
    vertices: np.ndarray          # (N, 3)
    faces: np.ndarray             # (M, 3) int


class ModelLoader(ABC):
    """Reads a 3D file into a Mesh."""
    extensions = ()

    @abstractmethod
    def load(self, path):
        ...

    @staticmethod
    def for_path(path):
        ext = os.path.splitext(path)[1].lower()
        for cls in (StlLoader, ObjLoader):
            if ext in cls.extensions:
                return cls()
        return None


class StlLoader(ModelLoader):
    extensions = (".stl",)

    def load(self, path):
        data = open(path, "rb").read()
        if len(data) >= 84:
            n = struct.unpack("<I", data[80:84])[0]
            if 84 + 50 * n == len(data):                 # binary STL
                rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
                tri = np.frombuffer(data, rec, count=n, offset=84)["v"].astype(float)
                return self._from_triangles(tri)
        tris, cur = [], []
        for line in data.decode("utf-8", "ignore").splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == "vertex":
                cur.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(cur) == 3:
                    tris.append(cur)
                    cur = []
        if not tris:
            raise ValueError("no triangles found in STL")
        return self._from_triangles(np.array(tris, float))

    @staticmethod
    def _from_triangles(tri):
        verts = tri.reshape(-1, 3)
        faces = np.arange(len(verts)).reshape(-1, 3)
        return Mesh(verts, faces)


class ObjLoader(ModelLoader):
    extensions = (".obj",)

    def load(self, path):
        verts, faces = [], []
        with open(path, errors="ignore") as f:
            for line in f:
                p = line.split()
                if not p:
                    continue
                if p[0] == "v" and len(p) >= 4:
                    verts.append([float(p[1]), float(p[2]), float(p[3])])
                elif p[0] == "f" and len(p) >= 4:
                    idx = []
                    for tok in p[1:]:
                        i = int(tok.split("/")[0])
                        idx.append(i - 1 if i > 0 else len(verts) + i)
                    for k in range(1, len(idx) - 1):          # fan triangulation
                        faces.append([idx[0], idx[k], idx[k + 1]])
        if not verts or not faces:
            raise ValueError("no mesh found in OBJ")
        return Mesh(np.array(verts, float), np.array(faces, int))


class DemoModels:
    """Built-in procedural meshes so the viewer works without any file."""
    @staticmethod
    def _grid_mesh(P):
        nu, nv, _ = P.shape
        verts = P.reshape(-1, 3)
        faces = []
        for i in range(nu):
            for j in range(nv):
                a, b = i * nv + j, i * nv + (j + 1) % nv
                c, d = ((i + 1) % nu) * nv + j, ((i + 1) % nu) * nv + (j + 1) % nv
                faces += [[a, b, c], [b, d, c]]
        return Mesh(verts, np.array(faces))

    @classmethod
    def torus_knot(cls, p=2, q=3, nu=300, nv=18, r=0.28):
        t = np.linspace(0, TAU, nu, endpoint=False)
        C = np.stack([(2 + np.cos(q * t)) * np.cos(p * t), (2 + np.cos(q * t)) * np.sin(p * t),
                      np.sin(q * t)], 1)
        T = np.roll(C, -1, 0) - np.roll(C, 1, 0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = np.cross(T, [0.0, 0.0, 1.0])
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
        B = np.cross(T, N)
        v = np.linspace(0, TAU, nv, endpoint=False)
        P = (C[:, None, :] + r * (np.cos(v)[None, :, None] * N[:, None, :] +
                                  np.sin(v)[None, :, None] * B[:, None, :]))
        return cls._grid_mesh(P)

    @classmethod
    def torus(cls, R=1.6, r=0.6, nu=90, nv=36):
        u = np.linspace(0, TAU, nu, endpoint=False)[:, None]
        v = np.linspace(0, TAU, nv, endpoint=False)[None, :]
        P = np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u),
                      r * np.sin(v) + 0 * u], -1)
        return cls._grid_mesh(P)

    @classmethod
    def rippled_sphere(cls, nu=120, nv=60):
        u = np.linspace(0, TAU, nu, endpoint=False)[:, None]
        v = np.linspace(0.02, math.pi - 0.02, nv)[None, :]
        rad = 1.0 + 0.12 * np.sin(8 * u) * np.sin(6 * v)
        P = np.stack([rad * np.sin(v) * np.cos(u), rad * np.sin(v) * np.sin(u),
                      rad * np.cos(v) + 0 * u], -1)
        return cls._grid_mesh(P)

    @classmethod
    def all(cls):
        return [("Torus knot", cls.torus_knot()), ("Torus", cls.torus()),
                ("Rippled sphere", cls.rippled_sphere())]


class PointCloud:
    """Surface samples of a mesh, normalized to fit a unit sphere."""
    def __init__(self, name, mesh, n=40000, seed=1):
        self.name = name
        rng = np.random.default_rng(seed)
        V, F = mesh.vertices.astype(float), mesh.faces
        V = V - (V.max(0) + V.min(0)) / 2
        V /= (np.linalg.norm(V, axis=1).max() + 1e-9)
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cross = np.cross(B - A, C - A)
        area = np.linalg.norm(cross, axis=1)
        if area.sum() <= 0:
            raise ValueError("mesh has no surface area")
        tri = rng.choice(len(F), n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n)
        flip = r1 + r2 > 1
        r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
        self.pts = A[tri] + (B[tri] - A[tri]) * r1[:, None] + (C[tri] - A[tri]) * r2[:, None]
        nrm = cross[tri]
        self.normals = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)


class ViewerContent(ABC):
    """Something the viewer can show and control with gestures."""
    title = ""

    @abstractmethod
    def control(self, f, dt):
        ...

    @abstractmethod
    def render(self, w, h):
        ...

    def next_item(self): pass
    def prev_item(self): pass
    def reset(self): pass
    def toggle_auto(self): pass
    def drag(self, dx, dy): pass
    def zoom_step(self, d): pass


class ModelContent(ViewerContent):
    TINT = (255, 210, 60)                       # BGR hologram blue/cyan

    def __init__(self, extra=None):
        self.clouds = [PointCloud(n, m) for n, m in DemoModels.all()]
        if extra is not None:
            self.clouds.insert(0, extra)
        self.i = 0
        self.reset()

    def reset(self):
        self.yaw, self.pitch, self.zoom, self.auto = 0.5, 0.35, 1.0, True

    @property
    def title(self):
        return f"3D: {self.clouds[self.i].name} ({self.i + 1}/{len(self.clouds)})"

    def next_item(self): self.i = (self.i + 1) % len(self.clouds)
    def prev_item(self): self.i = (self.i - 1) % len(self.clouds)
    def toggle_auto(self): self.auto = not self.auto

    def control(self, f, dt):
        if self.auto:
            self.yaw += dt * 0.5

    def drag(self, dx, dy):
        self.auto = False
        self.yaw += dx * 7.0
        self.pitch = clamp(self.pitch + dy * 5.0, -1.4, 1.4)

    def zoom_step(self, d):
        self.zoom = clamp(self.zoom * math.exp(d), 0.4, 3.5)

    def render(self, w, h):
        pc = self.clouds[self.i]
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        R = Rx @ Ry
        p, n = pc.pts @ R.T, pc.normals @ R.T
        z = p[:, 2] + 3.2
        fl = 1.6 * min(w, h) * self.zoom
        x = (w / 2 + p[:, 0] * fl / z).astype(int)
        y = (h / 2 - p[:, 1] * fl / z).astype(int)
        ok = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        shade = np.clip(np.abs(n[:, 2]) * 0.65 + 0.35, 0.2, 1.0) * np.clip(1.6 - (z - 2.2) / 2.2, 0.35, 1.2)
        order = np.argsort(-z[ok])
        xs, ys, sh = x[ok][order], y[ok][order], shade[ok][order]
        img = np.zeros((h, w, 3), np.float32)
        col = (sh[:, None] * np.array(self.TINT, np.float32)[None, :])
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            img[ys + dy, xs + dx] = col
        small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.5), (w, h), interpolation=cv2.INTER_LINEAR)
        out = np.clip(img + glow * 1.4, 0, 255).astype(np.uint8)
        cv2.putText(out, self.title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 230, 120), 2)
        cv2.putText(out, "point + move = rotate | two fingers up / down = zoom | thumbs = next / previous",
                    (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        return out


class DataSet:
    def __init__(self, name, names, columns):
        self.name, self.names, self.columns = name, names, columns       # columns: list[np.ndarray]

    @classmethod
    def from_csv(cls, path):
        with open(path, newline="", errors="ignore") as f:
            rows = [r for r in csv.reader(f) if r]
        if not rows:
            raise ValueError("empty CSV")

        def is_num(s):
            try:
                float(s)
                return True
            except ValueError:
                return False

        header = rows[0] if not all(is_num(c) for c in rows[0]) else [f"col{i + 1}" for i in range(len(rows[0]))]
        body = rows[1:] if header is rows[0] else rows
        names, cols = [], []
        for j, name in enumerate(header):
            vals = []
            for r in body:
                if j < len(r) and is_num(r[j]):
                    vals.append(float(r[j]))
            if len(vals) >= max(3, 0.6 * len(body)):
                names.append(name.strip() or f"col{j + 1}")
                cols.append(np.array(vals))
        if not cols:
            raise ValueError("no numeric columns found")
        return cls(os.path.basename(path), names, cols)

    @classmethod
    def demo(cls):
        t = np.linspace(0, 40, 2000)
        rng = np.random.default_rng(3)
        return cls("demo data", ["sensor A", "sensor B", "temperature"],
                   [np.sin(t) + 0.1 * rng.normal(size=t.size),
                    np.cos(0.7 * t) * np.exp(-t / 40) + 0.05 * rng.normal(size=t.size),
                    20 + 3 * np.sin(t / 5) + 0.3 * rng.normal(size=t.size)])


class DataContent(ViewerContent):
    def __init__(self, dataset=None):
        self.data = dataset or DataSet.demo()
        self.col = 0
        self.reset()

    def reset(self):
        self.x0, self.span, self.auto = 0.0, 1.0, False

    @property
    def title(self):
        return f"DATA: {self.data.name} - {self.data.names[self.col]} ({self.col + 1}/{len(self.data.names)})"

    def next_item(self): self.col = (self.col + 1) % len(self.data.names)
    def prev_item(self): self.col = (self.col - 1) % len(self.data.names)

    def control(self, f, dt):
        pass

    def drag(self, dx, dy):
        self.x0 = clamp(self.x0 - dx * self.span * 2.5, 0.0, 1.0 - self.span)

    def zoom_step(self, d):
        c = self.x0 + self.span / 2
        self.span = clamp(self.span * math.exp(-d), 0.02, 1.0)
        self.x0 = clamp(c - self.span / 2, 0.0, 1.0 - self.span)

    def render(self, w, h):
        img = np.full((h, w, 3), (24, 16, 10), np.uint8)
        y = self.data.columns[self.col]
        n = len(y)
        a = int(self.x0 * n)
        b = max(a + 2, int((self.x0 + self.span) * n))
        seg = y[a:b]
        idx = np.linspace(0, len(seg) - 1, min(len(seg), w - 80)).astype(int)
        seg = seg[idx]
        lo, hi = float(seg.min()), float(seg.max())
        if hi - lo < 1e-9:
            hi = lo + 1
        L, T, Rr, Bm = 60, 50, w - 20, h - 50
        for g in range(6):
            yy = int(T + (Bm - T) * g / 5)
            cv2.line(img, (L, yy), (Rr, yy), (60, 50, 40), 1)
            cv2.putText(img, f"{hi - (hi - lo) * g / 5:.2f}", (4, yy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1)
        xs = np.linspace(L, Rr, len(seg))
        ys = Bm - (seg - lo) / (hi - lo) * (Bm - T)
        pts = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
        glow = np.zeros((h // 2, w // 2, 3), np.uint8)
        cv2.polylines(glow, [pts // 2], False, (255, 210, 60), 2, cv2.LINE_AA)
        glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 3), (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.polylines(img, [pts], False, (255, 230, 120), 2, cv2.LINE_AA)
        img = np.clip(img.astype(np.int32) + glow.astype(np.int32) * 2, 0, 255).astype(np.uint8)
        cv2.putText(img, self.title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 230, 120), 2)
        cv2.putText(img, f"rows {a}-{b} of {n}", (L, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.putText(img, "point + move = pan | two fingers up / down = zoom | thumbs = next / previous column",
                    (L + 220, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        return img


class ViewerWindow:
    """A normal window that shows the rendered image."""
    W, H = 880, 600

    def __init__(self, root, on_open, on_demo_model, on_demo_data):
        self.win = tk.Toplevel(root)
        self.win.title("AirDesk - Viewer")
        self.win.configure(bg="#1c1c1e")
        self.win.geometry(f"{self.W}x{self.H + 56}+120+80")
        Platform.dark_titlebar(self.win)
        bar = tk.Frame(self.win, bg="#2c2c2e")
        bar.pack(fill="x")
        for text, cmd, style, w in (("Open .stl / .obj / .csv", on_open, "primary", 190),
                                    ("Demo 3D", on_demo_model, "ghost", 100),
                                    ("Demo data", on_demo_data, "ghost", 100)):
            FlatButton(bar, text, cmd, style, width=w, height=34).pack(side="left", padx=8, pady=8)
        self.label = tk.Label(self.win, bg="black", bd=0)
        self.label.pack(fill="both", expand=True)
        self._photo = None
        self.win.protocol("WM_DELETE_WINDOW", self.hide)
        self.win.withdraw()

    @property
    def visible(self):
        return self.win.state() != "withdrawn"

    def show(self):
        self.win.deiconify()
        self.win.lift()

    def hide(self):
        self.win.withdraw()

    def set_image(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.label.configure(image=self._photo)


class ViewerManager:
    """Owns the viewer window and the content currently shown."""
    def __init__(self, app):
        self.app = app
        self._last_render = 0.0
        self._content = None                      # created on first use (faster start-up)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._img, self._img_seq, self._shown_seq = None, 0, 0
        self._busy = False
        self.renders = 0
        self.window = ViewerWindow(app.root, self.open_dialog,
                                   lambda: self.set_content(ModelContent()),
                                   lambda: self.set_content(DataContent()))
        threading.Thread(target=self._worker, daemon=True).start()

    @property
    def content(self):
        if self._content is None:
            self._content = ModelContent()
        return self._content

    @content.setter
    def content(self, value):
        self._content = value

    def _worker(self):
        """Renders frames off the UI thread so the app never stutters while the viewer is open."""
        while True:
            self._wake.wait()
            self._wake.clear()
            try:
                img = self.content.render(ViewerWindow.W, ViewerWindow.H)
                with self._lock:
                    self._img, self._img_seq = img, self._img_seq + 1
                self.renders += 1
            except Exception:
                traceback.print_exc()
            self._busy = False

    def pump(self):
        """Called often from the UI thread: request a new frame, show the finished one."""
        if not self.window.visible:
            return
        now = time.perf_counter()
        if not self._busy and now - self._last_render >= 1 / 30:
            self._last_render, self._busy = now, True
            self._wake.set()
        with self._lock:
            img, seq = self._img, self._img_seq
        if img is not None and seq != self._shown_seq:
            self._shown_seq = seq
            self.window.set_image(img)

    def set_content(self, content):
        self.content = content
        self.app.toast(content.title, 2.5)

    def open_dialog(self):
        path = filedialog.askopenfilename(
            title="Open a 3D model or a CSV file",
            filetypes=[("3D / data", "*.stl *.obj *.csv"), ("All files", "*.*")])
        if path:
            self.load_file(path)

    def load_file(self, path):
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".csv":
                self.set_content(DataContent(DataSet.from_csv(path)))
            else:
                loader = ModelLoader.for_path(path)
                if loader is None:
                    raise ValueError("unsupported file type (use .stl, .obj or .csv)")
                cloud = PointCloud(os.path.basename(path), loader.load(path))
                self.set_content(ModelContent(cloud))
            self.window.show()
            return True
        except Exception as e:
            self.app.toast(f"Could not open file: {e}", 4, "#ff453a")
            return False

    def update(self, f, dt, active):
        if active:
            self.content.control(f, dt)
        self.pump()


# =====================================================================
#                 POINTER ENGINE (used by Access mode)
# =====================================================================
class OneEuroFilter:
    """Adaptive smoothing: very steady when the hand is still, almost no lag when it
    moves fast (Casiez et al., 2012). Works on 2D points in screen units (0..1)."""
    def __init__(self, min_cutoff=1.8, beta=6.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return self.x
        dt = max(t - self.t, 1e-3)
        self.t = t
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * ((x - self.x) / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        return self.x


class CursorDriver(threading.Thread):
    """Moves the real cursor ~200 times a second toward the latest target, so it glides
    smoothly even though the camera only delivers ~30 frames a second. Sleeps when idle."""
    RATE = 200

    def __init__(self, inject):
        super().__init__(daemon=True)
        self.inject = inject
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.target = self.pos = None
        self.frozen_until = 0.0
        self.follow = 30.0                 # catch-up speed (per second)
        self.running = True
        self.active = False
        self._last_int = None

    def activate(self, on):
        self.active = bool(on)
        if not on:
            self.release()
        self.wake.set()

    def set_target(self, x, y):
        with self.lock:
            if time.perf_counter() >= self.frozen_until:
                self.target = (float(x), float(y))

    def freeze(self, secs):
        """Keep the cursor still for a moment so a click lands where you aimed."""
        with self.lock:
            self.frozen_until = time.perf_counter() + secs

    def release(self):
        with self.lock:
            self.target = self.pos = None

    def jump(self, x, y):
        """Put the cursor exactly here right now (just before a click)."""
        xi, yi = int(round(x)), int(round(y))
        with self.lock:
            self.pos = [float(x), float(y)]
            self.target = (float(x), float(y))
            self._last_int = (xi, yi)
        self.inject.move(xi, yi)

    def stop(self):
        self.running = False
        self.wake.set()

    def run(self):
        last = time.perf_counter()
        while self.running:
            if not self.active:
                self.wake.wait(0.5)
                self.wake.clear()
                last = time.perf_counter()
                continue
            time.sleep(1.0 / self.RATE)
            now = time.perf_counter()
            dt = min(now - last, 0.05)
            last = now
            with self.lock:
                tgt = self.target
                if tgt is None:
                    continue
                if self.pos is None:
                    self.pos = list(tgt)
                k = 1 - math.exp(-dt * self.follow)
                self.pos[0] += (tgt[0] - self.pos[0]) * k
                self.pos[1] += (tgt[1] - self.pos[1]) * k
                xi, yi = int(round(self.pos[0])), int(round(self.pos[1]))
            if (xi, yi) != self._last_int:
                self._last_int = (xi, yi)
                self.inject.move(xi, yi)


class PoseGate:
    """A pose counts as 'on' after 2 frames in a row and 'off' after 3 frames without it,
    so one misread camera frame never starts or stops anything."""
    def __init__(self, labels, on=2, off=3):
        self.labels = set(labels)
        self.on_n, self.off_n = on, off
        self.reset()

    def reset(self):
        self.hit = self.miss = 0
        self.active = False

    def update(self, label):
        """-> (active, just_started, just_stopped)"""
        if label in self.labels:
            self.hit, self.miss = self.hit + 1, 0
        else:
            self.hit, self.miss = 0, self.miss + 1
        started = stopped = False
        if not self.active and self.hit >= self.on_n:
            self.active = started = True
        elif self.active and self.miss >= self.off_n:
            self.active, stopped = False, True
        return self.active, started, stopped


class RelativePointer:
    """Trackpad-style pointer: small finger movements move the cursor, quick flicks send it
    further (pointer acceleration). It only moves while you point - curl the finger to
    'lift' it, like lifting a finger off a trackpad. Your arm can stay resting."""
    BASE = 2.6                 # screen widths per camera width at slow speed
    TREMOR = 0.0005            # smaller movements are ignored until they add up

    def __init__(self):
        self.filter = OneEuroFilter(min_cutoff=2.0, beta=4.0)
        self.prev = None
        self.pos = None

    def lift(self):
        self.prev = None
        self.filter.reset()

    def place(self, x, y):
        self.pos = [float(x), float(y)]

    def move(self, x, y, t, screen, speed=1.0, accel=True, bounds=None):
        sw, sh = screen
        bx, by, bw, bh = bounds or (0, 0, sw, sh)
        if self.pos is None:
            self.pos = [bx + bw / 2, by + bh / 2]
        fx, fy = (float(v) for v in self.filter((x, y), t))
        if self.prev is None:
            self.prev = (fx, fy, t)
            return self.pos
        px, py, pt = self.prev
        dx, dy = fx - px, (fy - py) * 0.75      # camera is 4:3 -> same finger distance in x and y
        dist = math.hypot(dx, dy)
        if dist < self.TREMOR:
            return self.pos
        v = dist / max(t - pt, 1e-3)
        self.prev = (fx, fy, t)
        gain = self.BASE * speed * (clamp(0.45 + 2.2 * v, 0.45, 3.0) if accel else 1.0)
        self.pos[0] = clamp(self.pos[0] + dx * gain * sw, bx, bx + bw - 1)
        self.pos[1] = clamp(self.pos[1] + dy * gain * sw, by, by + bh - 1)
        return self.pos


class FingerScroll:
    """Two-finger scrolling: move your fingers (not your arm) up or down. Faster finger
    movement scrolls further, and a quick flick keeps gliding for a moment."""
    GAIN = 3600

    def __init__(self, step=20):
        self.filter = OneEuroFilter(min_cutoff=2.5, beta=3.0)
        self.step = step
        self.prev = None
        self.acc = self.vel = 0.0

    def lift(self):
        self.prev = None
        self.filter.reset()

    def stop(self):
        self.lift()
        self.acc = self.vel = 0.0

    def move(self, y, t, dt, speed=1.0, natural=False):
        fy = float(self.filter((y, 0.0), t)[0])
        if self.prev is None:
            self.prev = fy
            return 0
        dy, self.prev = fy - self.prev, fy
        v = abs(dy) / max(dt, 1e-3)
        amt = -dy * self.GAIN * speed * clamp(0.6 + 3.0 * v, 0.6, 4.0)
        if natural:
            amt = -amt
        self.vel = 0.6 * self.vel + 0.4 * (amt / max(dt, 1e-3))
        return self._emit(amt)

    def coast(self, dt):
        """Momentum after the fingers leave the scroll pose."""
        if abs(self.vel) < 150:
            self.vel = 0.0
            return 0
        self.vel *= math.exp(-dt * 6.0)
        return self._emit(self.vel * dt)

    def _emit(self, amt):
        self.acc += amt
        out = int(self.acc / self.step) * self.step
        self.acc -= out
        return out


# =====================================================================
#                               MODES
# =====================================================================
class Mode(ABC):
    """One way of using your hands. Subclasses implement update()."""
    key = "home"
    title = "HOME"
    profile = "global"
    description = ""
    color = "#64748b"
    tagline = ""
    reserved = {}                 # gesture -> what this mode uses it for (never triggers an action)

    def __init__(self, app):
        self.app = app

    def enter(self):
        pass

    def exit(self):
        pass

    def dispatch(self, f):
        """Run the mapped action for every gesture event of this tick."""
        for ev in f.events:
            if ev == "BOTH_OPEN":                 # the escape hatch: works in every mode
                self.app.open_switcher()
            elif ev not in self.reserved:
                self.app.dispatch(self.profile, ev)

    @abstractmethod
    def update(self, f):
        """Handle one frame; return a short status string."""


class HomeMode(Mode):
    key, title, profile = "home", "HOME (paused)", "global"
    color = "#8e8e93"
    tagline = "Gestures switched off"
    description = "Nothing is controlled. Hold the ROCK sign to open the mode switcher."

    def update(self, f):
        self.dispatch(f)
        return "HOME - hold the ROCK sign (index + pinky) to choose a mode"


class MeetingMode(Mode):
    key, title, profile = "meeting", "MEETING", "meeting"
    color = "#007aff"
    tagline = "Mute, camera, raise hand"
    description = "FIST = mute mic | PEACE = camera | OPEN palm = raise hand | swipe = desktops"

    def enter(self):
        self.app.toast(f"Meeting mode ({self.app.settings.meeting_app}): FIST mute, PEACE camera, "
                       "OPEN palm raise hand", 5)

    def update(self, f):
        self.dispatch(f)
        return f"MEETING   sending shortcuts to {self.app.settings.meeting_app}"


class StudyMode(Mode):
    key, title, profile = "study", "STUDY", "study"
    color = "#34c759"
    tagline = "Focus timer and breaks"
    description = "THUMBS UP = start/pause timer | THUMBS DOWN = skip | FIST = reset | PEACE = break"

    def enter(self):
        self.app.toast("Study mode: THUMBS UP starts the Pomodoro timer", 5)

    def update(self, f):
        self.dispatch(f)
        t = self.app.study.timer
        return (f"STUDY   {t.phase.lower()} {t.text}, {'running' if t.running else 'paused'}  "
                f"({t.completed} done)")


class ReadingMode(Mode):
    key, title, profile = "reading", "READING", "reading"
    color = "#ff9500"
    tagline = "Scroll, zoom, turn pages"
    reserved = {"PEACE": "scrolling", "THREE": "zooming"}
    description = ("two fingers up / down = scroll | three fingers up / down = zoom | "
                   "thumbs up / down = next / previous page")

    def __init__(self, app):
        super().__init__(app)
        self.scroll = FingerScroll()
        self.zoom = FingerScroll(step=120)
        self.s_gate, self.z_gate = PoseGate(("PEACE",)), PoseGate(("THREE",))
        self.t = 0.0

    def enter(self):
        self.scroll.stop()
        self.zoom.stop()
        self.s_gate.reset()
        self.z_gate.reset()
        self.app.toast("Reading: two fingers up or down to scroll, three fingers to zoom, "
                       "thumbs to turn pages", 6)

    def update(self, f):
        self.dispatch(f)
        s, h, inj = self.app.settings, f.primary, self.app.inject
        self.t += f.dt
        raw = h.label if h is not None else "NONE"
        scrolling, s_start, _ = self.s_gate.update(raw)
        zooming, z_start, _ = self.z_gate.update(raw)
        if scrolling and h is not None:
            if s_start:
                self.scroll.lift()
            d = self.scroll.move(h.sy, self.t, f.dt, s.scroll_speed, s.natural_scroll)
            if d:
                inj.wheel(d)
            return "READING   scrolling - move two fingers up or down"
        self.scroll.lift()
        d = self.scroll.coast(f.dt)
        if d:
            inj.wheel(d)
        if zooming and h is not None:
            if z_start:
                self.zoom.lift()
            d = self.zoom.move(h.sy, self.t, f.dt, 0.6 * s.scroll_speed, False)
            if d:
                inj.ctrl_wheel(d)
            return "READING   zooming - move three fingers up or down"
        self.zoom.stop()
        return "READING   two fingers to scroll, three fingers to zoom"


class PresenterMode(Mode):
    key, title, profile = "presenter", "PRESENTER", "presenter"
    color = "#ff2d55"
    tagline = "Write and point on screen"
    reserved = {"POINT": "writing", "PEACE": "the laser pointer", "THREE": "the highlighter"}
    description = ("1 finger = write | 2 fingers = laser pointer (move without writing) | "
                   "3 fingers = highlighter | small finger movements reach the whole screen")

    def __init__(self, app):
        super().__init__(app)
        self.pointer = RelativePointer()
        self.gates = {"pen": PoseGate(("POINT",)), "laser": PoseGate(("PEACE",)),
                      "highlight": PoseGate(("THREE",))}
        self.label_to = {"POINT": "pen", "PEACE": "laser", "THREE": "highlight"}
        self.kind = None
        self.t = 0.0

    def enter(self):
        self.kind = None
        self.pointer.lift()
        for g in self.gates.values():
            g.reset()
        self.app.toast("Presenter: 2 fingers = laser to aim, 1 finger = write, 3 fingers = highlight. "
                       "Open hand (hold) clears, thumbs down undoes", 7)

    def exit(self):
        hub = self.app.hub
        hub.laser(None, None)
        hub.end_stroke()
        hub.clear_ink()

    def update(self, f):
        self.dispatch(f)
        hub, h = self.app.hub, f.primary
        self.t += f.dt
        raw = h.label if h is not None else "NONE"
        on = [name for name, g in self.gates.items() if g.update(raw)[0]]
        want = self.label_to.get(raw)
        active = want if want in on else (self.kind if self.kind in on else None)
        if active is None or h is None:
            self.pointer.lift()
            hub.laser(None, None)
            if self.kind in ("pen", "highlight"):
                hub.end_stroke()
            self.kind = None
            n = len(hub.strokes)
            return f"PRESENTER   ready - two fingers to aim, one finger to write  ({n} stroke{'s' if n != 1 else ''})"
        if active != self.kind:
            if self.kind in ("pen", "highlight"):
                hub.end_stroke()
            self.pointer.lift()
            if active in ("pen", "highlight"):
                hub.begin_stroke(active)
            self.kind = active
        laser = active == "laser"
        speed = self.app.settings.pointer_speed * (1.0 if laser else 1.4)
        x, y = self.pointer.move(h.fx, h.fy, self.t, self.app.screen, speed, accel=laser)
        if laser:
            hub.laser(x, y)
        else:
            hub.laser(None, None)
            hub.add_point(x, y)
        n = len(hub.strokes)
        what = {"pen": "writing", "laser": "laser pointer", "highlight": "highlighting"}[active]
        return f"PRESENTER   {what}  ({n} stroke{'s' if n != 1 else ''})"


class AccessMode(Mode):
    key, title, profile = "access", "ACCESS", "access"
    color = "#af52de"
    tagline = "Hands-free mouse"
    reserved = {"POINT": "moving the cursor (tap your thumb down to click)", "PEACE": "scrolling",
                "PINCH": "clicking (when Click by is set to Pinch)"}
    description = ("point = move the cursor, like a trackpad | tap your thumb down = click | "
                   "thumb down + move = drag | long press = right click | "
                   "two fingers up / down = scroll | fist (hold) = keyboard")
    PRESS = {"Thumb": (0.36, 0.50), "Pinch": (0.30, 0.42)}     # press below, release above
    DRAG_MOVE = {"Thumb": 0.02, "Pinch": 0.045}                # real fingertip movement that turns a press into a drag
    LONG_PRESS = 0.65
    MIN_FINGER = 1.15
    DWELL_RADIUS, DWELL_REARM = 22, 60

    def __init__(self, app):
        super().__init__(app)
        self.pointer = RelativePointer()
        self.scroll = FingerScroll()
        self.point_gate = PoseGate(("POINT", "PINCH"))
        self.scroll_gate = PoseGate(("PEACE",))
        self.t = 0.0
        self.state, self.armed = "idle", False
        self.press_t, self.press_pos, self.press_tip = 0.0, None, (0.0, 0.0)
        self.dwell_t, self.anchor, self.dwell_armed = 0.0, None, True

    def enter(self):
        self.pointer.lift()
        self.pointer.pos = None
        self.scroll.stop()
        self.point_gate.reset()
        self.scroll_gate.reset()
        self.state, self.armed = "idle", False
        self.app.cursor.activate(True)
        self.app.toast("Access: point to move the cursor, tap your thumb down to click, "
                       "two fingers up or down to scroll", 7)

    def exit(self):
        self._cancel()
        self.app.cursor.activate(False)
        self.app.hub.dwell(None, None, 0)

    def _cancel(self):
        if self.state == "dragging":
            self.app.inject.button(False)
        self.state = "idle"

    def update(self, f):
        self.dispatch(f)
        app, h, s = self.app, f.primary, self.app.settings
        self.t += f.dt
        raw = h.label if h is not None else "NONE"
        scrolling, s_start, _ = self.scroll_gate.update(raw)
        pointing, p_start, _ = self.point_gate.update(raw)

        # two fingers up = scroll by moving the fingers
        if scrolling and h is not None:
            self._cancel()
            if s_start:
                self.scroll.lift()
            d = self.scroll.move(h.sy, self.t, f.dt, s.scroll_speed, s.natural_scroll)
            if d:
                app.inject.wheel(d)
            self.pointer.lift()
            app.hub.dwell(None, None, 0)
            return "ACCESS   scrolling - move two fingers up or down"
        self.scroll.lift()
        d = self.scroll.coast(f.dt)
        if d:
            app.inject.wheel(d)

        if h is None or not pointing:
            self._cancel()
            self.pointer.lift()
            self.armed = False
            app.hub.dwell(None, None, 0)
            return "ACCESS - show your hand" if h is None else "ACCESS   resting - point to move the cursor"

        # pointing: trackpad-style movement
        sw, sh = app.screen
        if p_start or self.pointer.pos is None:
            self.pointer.lift()
            self.pointer.place(*Platform.cursor_pos(self.pointer.pos or (sw / 2, sh / 2)))
        is_point = raw in ("POINT", "PINCH")
        if is_point:
            pos = self.pointer.move(h.fx, h.fy, self.t, app.screen, s.pointer_speed, accel=True,
                                    bounds=app.desktop)
        else:                                       # pose briefly unclear: hold the cursor still
            pos = self.pointer.pos
        method = s.click_method
        if method == "Dwell":
            app.cursor.set_target(*pos)
            return self._dwell(pos[0], pos[1], f)

        press_at, release_at = self.PRESS.get(method, self.PRESS["Thumb"])
        val = h.thumb_press if method == "Thumb" else h.pinch_ratio
        if val > release_at:
            self.armed = True                       # thumb seen up: clicking is ready
        pressed = val < (release_at if self.state != "idle" else press_at)
        if method == "Pinch" and h.index_len < self.MIN_FINGER:
            pressed = False
        if self.state == "idle" and not is_point:
            pressed = False                         # a new press only starts from a pointing hand

        if self.state == "idle":
            if pressed and self.armed:
                self.state, self.press_t, self.press_pos = "pending", self.t, (pos[0], pos[1])
                self.press_tip = (h.fx, h.fy)
                app.cursor.jump(*self.press_pos)
                return "ACCESS   pressing..."
            app.cursor.set_target(*pos)
            if not self.armed:
                return ("ACCESS   lift your thumb once to enable clicking" if method == "Thumb"
                        else "ACCESS   open the pinch once to enable clicking")
            return "ACCESS   point to move"

        if self.state == "pending":
            # drag vs click is decided by the real fingertip, not the smoothed cursor
            moved = math.hypot(h.fx - self.press_tip[0], (h.fy - self.press_tip[1]) * 0.75)
            if not pressed:                         # quick tap = left click
                app.cursor.jump(*self.press_pos)
                app.inject.click()
                self._settle()
                self.state = "idle"
                return "ACCESS   click"
            if moved > self.DRAG_MOVE.get(method, 0.02):
                app.cursor.jump(*self.press_pos)
                app.inject.button(True)
                self.state = "dragging"
                app.cursor.set_target(*pos)
                return "ACCESS   dragging"
            if self.t - self.press_t >= self.LONG_PRESS:
                app.cursor.jump(*self.press_pos)
                app.inject.click(right=True)
                self._settle()
                self.state = "held"
                return "ACCESS   right click"
            return "ACCESS   pressing..."

        if self.state == "dragging":
            app.cursor.set_target(*pos)
            if not pressed:
                app.inject.button(False)
                self.state = "idle"
                return "ACCESS   dropped"
            return "ACCESS   dragging"

        # held after a right click: wait for the thumb to come up (cursor stays put)
        self._settle()
        if not pressed:
            self.state = "idle"
        return "ACCESS   right click"

    def _settle(self):
        """Keep the cursor exactly where the click landed (drop leftover smoothing drift)."""
        self.pointer.lift()
        self.pointer.place(*self.press_pos)

    def _dwell(self, px, py, f):
        app, s = self.app, self.app.settings
        if self.anchor is None:
            self.anchor = (px, py)
        moved = math.hypot(px - self.anchor[0], py - self.anchor[1])
        if not self.dwell_armed:
            if moved > self.DWELL_REARM:
                self.dwell_armed = True
                self.anchor, self.dwell_t = (px, py), 0.0
            app.hub.dwell(None, None, 0)
            return "ACCESS   move to click again"
        if moved > self.DWELL_RADIUS:
            self.anchor, self.dwell_t = (px, py), 0.0
            app.hub.dwell(None, None, 0)
            return "ACCESS   point to move"
        key = app.kbd.hit(px, py)
        need = max(0.5, s.dwell_seconds * 0.7) if key else s.dwell_seconds
        self.dwell_t += f.dt
        app.hub.dwell(px, py, clamp(self.dwell_t / need))
        if self.dwell_t >= need:
            app.cursor.jump(px, py)
            app.inject.click()
            self.dwell_armed, self.dwell_t = False, 0.0
            app.hub.dwell(None, None, 0)
            return "ACCESS   click"
        return f"ACCESS   hold still... {int(100 * clamp(self.dwell_t / need))}%"


class ViewerMode(Mode):
    key, title, profile = "viewer", "VIEWER", "viewer"
    color = "#30b0c7"
    tagline = "3D models and data"
    reserved = {"POINT": "rotating / panning", "PEACE": "zooming"}
    description = ("point + move your finger = rotate (or pan a chart) | two fingers up / down = zoom | "
                   "thumbs up / down = next / previous | open hand (hold) = auto-rotate")

    def __init__(self, app):
        super().__init__(app)
        self.rot_gate, self.zoom_gate = PoseGate(("POINT",)), PoseGate(("PEACE",))
        self.filter = OneEuroFilter(min_cutoff=2.0, beta=4.0)
        self.prev = None
        self.zoom = FingerScroll(step=1)
        self.t = 0.0

    def enter(self):
        self.app.viewer.window.show()
        self.app.toast("Viewer: point and move your finger to rotate, two fingers up or down to zoom", 6)

    def exit(self):
        self.app.viewer.window.hide()

    def update(self, f):
        self.dispatch(f)
        h = f.primary
        self.t += f.dt
        raw = h.label if h is not None else "NONE"
        rotating, r_start, _ = self.rot_gate.update(raw)
        zooming, z_start, _ = self.zoom_gate.update(raw)
        content = self.app.viewer.content
        if rotating and h is not None:
            p = self.filter((h.fx, h.fy), self.t)
            if self.prev is not None and not r_start:
                content.drag(float(p[0] - self.prev[0]), float(p[1] - self.prev[1]))
            self.prev = (float(p[0]), float(p[1]))
        else:
            self.prev = None
            self.filter.reset()
        if zooming and h is not None:
            if z_start:
                self.zoom.lift()
            d = self.zoom.move(h.sy, self.t, f.dt, 1.0, False)
            if d:
                content.zoom_step(d / 600.0)
        else:
            self.zoom.stop()
        return f"VIEWER   showing {content.title}"


class BrowserMode(Mode):
    key, title, profile = "browser", "BROWSER", "browser"
    color = "#5856d6"
    tagline = "Tabs, back and scrolling"
    reserved = {"PEACE": "scrolling"}
    description = ("two fingers up / down = scroll | swipe right / left = back / forward | "
                   "thumbs up / down = next / previous tab | open hand (hold) = new tab | "
                   "pinch (hold) = close tab | fist (hold) = reload")

    def __init__(self, app):
        super().__init__(app)
        self.scroll = FingerScroll()
        self.gate = PoseGate(("PEACE",))
        self.t = 0.0

    def enter(self):
        self.scroll.stop()
        self.gate.reset()
        self.app.toast("Browser: two fingers to scroll, swipe for back / forward, thumbs to change tabs", 6)

    def update(self, f):
        self.dispatch(f)
        s, h = self.app.settings, f.primary
        self.t += f.dt
        on, start, _ = self.gate.update(h.label if h is not None else "NONE")
        if on and h is not None:
            if start:
                self.scroll.lift()
            d = self.scroll.move(h.sy, self.t, f.dt, s.scroll_speed, s.natural_scroll)
            if d:
                self.app.inject.wheel(d)
            return "BROWSER   scrolling"
        self.scroll.lift()
        d = self.scroll.coast(f.dt)
        if d:
            self.app.inject.wheel(d)
        return "BROWSER   swipe for back / forward, thumbs for tabs"


class MediaMode(Mode):
    key, title, profile = "media", "MEDIA", "media"
    color = "#ff3b30"
    tagline = "Volume, play and tracks"
    reserved = {"PEACE": "changing the volume"}
    description = ("two fingers up / down = volume | fist (hold) = play / pause | "
                   "thumbs up / down = next / previous track | open hand (hold) = mute")
    STEP = 120                                   # finger movement per volume step

    def __init__(self, app):
        super().__init__(app)
        self.vol = FingerScroll(step=self.STEP)
        self.gate = PoseGate(("PEACE",))
        self.t = 0.0

    def enter(self):
        self.vol.stop()
        self.gate.reset()
        self.app.toast("Media: two fingers up / down for volume, fist to play / pause, thumbs for tracks", 6)

    def update(self, f):
        self.dispatch(f)
        h = f.primary
        self.t += f.dt
        on, start, _ = self.gate.update(h.label if h is not None else "NONE")
        if on and h is not None:
            if start:
                self.vol.lift()
            d = self.vol.move(h.sy, self.t, f.dt, 0.8 * self.app.settings.scroll_speed, False)
            for _ in range(abs(d) // self.STEP):
                self.app.inject.tap("volup" if d > 0 else "voldown")
            return "MEDIA   changing the volume"
        self.vol.stop()
        return "MEDIA   fist to play / pause, thumbs for tracks"


MODE_CLASSES = [HomeMode, MeetingMode, StudyMode, ReadingMode, PresenterMode, AccessMode, ViewerMode,
                BrowserMode, MediaMode]


# =====================================================================
#                      SCREENSHOTS WITH ANNOTATIONS
# =====================================================================
class AnnotationExporter:
    """Saves the screen with your drawings burned in; can bundle pages into a PDF."""
    def __init__(self):
        self.pages = []

    def capture(self, hub, root):
        layers = [hub.ink] + ([hub.hl] if hub.hl else [])
        for lay in layers:
            lay.hide()
        root.update()
        time.sleep(0.15)
        try:
            img = ImageGrab.grab().convert("RGBA")
        finally:
            for lay in layers:
                lay.show()
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        for s in hub.strokes:
            if len(s.points) >= 2:
                col = (255, 230, 0, 110) if s.kind == "highlight" else (255, 59, 59, 255)
                d.line(s.points, fill=col, width=s.width, joint="curve")
        img = Image.alpha_composite(img, over).convert("RGB")
        Paths.ensure(Paths.ANNOTATIONS)
        path = os.path.join(Paths.ANNOTATIONS, datetime.datetime.now().strftime("page_%Y%m%d_%H%M%S.png"))
        img.save(path)
        self.pages.append(path)
        return path

    def export_pdf(self):
        if not self.pages:
            return None
        imgs = [Image.open(p).convert("RGB") for p in self.pages]
        Paths.ensure(Paths.ANNOTATIONS)
        pdf = os.path.join(Paths.ANNOTATIONS, datetime.datetime.now().strftime("annotations_%Y%m%d_%H%M%S.pdf"))
        imgs[0].save(pdf, save_all=True, append_images=imgs[1:])
        return pdf


# =====================================================================
#                          THE APPLICATION
# =====================================================================
class AirDeskApp:
    TICK_MS = 8

    def __init__(self, tracker_factory=None):
        Platform.set_dpi_aware()
        self.settings = Settings.load()
        self.root = tk.Tk()
        self.screen = Platform.screen_size() if Platform.WIN else \
            (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        self.inject = InputInjector()
        self.cursor = CursorDriver(self.inject)
        self.cursor.start()
        self._posted = deque()
        self.gmap = GestureMap()
        self.engine = GestureEngine(self.settings)
        self.tracker = tracker_factory(self.settings) if tracker_factory else HandTracker(self.settings)
        self.hub = OverlayHub(self.root, self.screen)
        self.kbd = OnScreenKeyboard(self.root, self.screen, self.inject)
        self.study = StudyService(self)
        self.guard = PresenceGuard(self.settings.auto_lock_seconds)
        self.exporter = AnnotationExporter()
        self.viewer = ViewerManager(self)
        self.log = ActivityLog()
        self.snippets = SnippetStore()
        self.launcher = AppLauncher()
        self.automodes = AutoModes()
        self.clips = ClipboardHistory()
        self.notes = QuickNotes()
        self.reminders = Reminders()
        self.stretch = StretchReminder()
        self.commands = CommandIndex(self)
        self.picker_kind = "modes"
        self.desktop = Platform.virtual_screen(self.screen)
        self.last_external = None
        self._watch_t = 0.0
        self._warned_dark = False
        self.modes = {cls.key: cls(self) for cls in MODE_CLASSES}
        self.mode = self.modes["home"]
        self.switcher_open, self.switcher_idx = False, 0
        self.frame = None
        self.status = ""
        self._last = time.perf_counter()
        self._guard_state, self._guard_left = "ok", -1
        self._warned_lock = False
        self.fps = 0.0
        self._seq = -1
        self.builtins = self._make_builtins()
        self.ui = MainWindow(self)
        if self.gmap.migrated:
            self.gmap.save()
            self.root.after(1500, lambda: self.toast("Gesture map updated: " + "; ".join(self.gmap.migrated), 7))
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.tracker.need_face = self._need_face
        if hasattr(self.tracker, "start"):
            self.tracker.start()
        self.hotkeys = GlobalHotkeys(self)
        if self.settings.hotkeys and tracker_factory is None:
            self.hotkeys.start()
        self.root.bind_all("<Control-k>", lambda e: self.open_palette())
        self.root.bind_all("<Control-K>", lambda e: self.open_palette())
        self.root.bind("<Unmap>", self._on_unmap, add="+")
        self.root.bind("<Map>", self._on_map, add="+")
        if not self.settings.onboarded and tracker_factory is None:
            self.root.after(700, self.ui.show_welcome)
        self.running = True

    # ------------------------------------------------------------ services
    def toast(self, text, secs=2.2, color="#00e5ff"):
        self.hub.toast(text, secs, color)
        if hasattr(self, "log"):
            self.log.add("notice", text)

    def dispatch(self, profile, event):
        action = self.gmap.lookup(profile, event)
        if action is not None:
            try:
                if not isinstance(action, NoAction):
                    self.log.add("action", f"{event.replace('_', ' ').title()}: {describe_action(action)}")
                action.run(self)
            except Exception as e:
                traceback.print_exc()
                self.toast(f"Action failed: {e}", 3, "#ff453a")

    def run_builtin(self, name):
        fn = self.builtins.get(name)
        if fn is None:
            self.toast(f"Unknown action: {name}", 3, "#ff453a")
        else:
            fn()

    def set_mode(self, key):
        if key not in self.modes:
            return
        self.mode.exit()
        self.mode = self.modes[key]
        self.hub.laser(None, None)
        self.mode.enter()
        self.log.add("mode", f"{self.mode.title.split(' ')[0].title()} mode")
        if key == "home":
            self.toast("Home: nothing is controlled")

    def post(self, fn):
        """Run fn on the UI thread (safe to call from any thread)."""
        self._posted.append(fn)

    def meeting_hotkey(self, which, label):
        """Focus the meeting window and send its hotkey in the background (the UI never freezes)."""
        cfg = MEETING_HOTKEYS.get(self.settings.meeting_app, MEETING_HOTKEYS["Zoom"])

        def work():
            found = self.inject.with_focus(cfg["title"], lambda: self.inject.key_combo(cfg[which]))
            if Platform.WIN and not found:
                self.post(lambda: self.toast(label + "  (meeting window not found - sent to the active window)", 3))
        threading.Thread(target=work, daemon=True).start()
        self.toast(label)

    def type_text(self, text, name=None):
        """Type text into the app you were using (AirDesk steps out of the way first)."""
        label = name or text[:24]

        def work():
            if Platform.WIN and self.last_external and \
                    Platform.foreground_info()[0].lower().startswith("airdesk"):
                Platform.focus(self.last_external)        # AirDesk was in front: go back to your app
                time.sleep(0.15)
            self.inject.type_text(text)
        threading.Thread(target=work, daemon=True).start()
        self.log.add("action", f"Typed {label}")

    def show_window(self, page=None):
        self.ui.hide_widget()
        self.root.deiconify()
        self.root.lift()
        try:
            self.root.focus_force()
        except tk.TclError:
            pass
        if page:
            self.ui.show_page(page)

    def open_palette(self):
        self.ui.open_palette()

    def on_hotkey(self, what):
        if what == "toggle_gestures":
            self.set_paused(not self.settings.paused)
        elif what == "palette":
            self.open_palette()
        elif what == "switcher" and not self.settings.paused:
            self.open_switcher()

    def _on_unmap(self, e):
        if e.widget is self.root and self.settings.compact_on_minimize and self.running:
            self.root.after(100, lambda: self.root.state() == "iconic" and self.ui.show_widget())

    def _on_map(self, e):
        if e.widget is self.root:
            self.ui.hide_widget()

    def watch(self, dt):
        """Once a second: auto mode, clipboard history, reminders, stretch, light check."""
        self._watch_t += dt
        if self._watch_t < 1.0:
            return
        self._watch_t = 0.0
        s = self.settings
        title, exe = Platform.foreground_info()
        if title and not title.lower().startswith("airdesk"):
            self.last_external = Platform.foreground()
        if s.auto_mode and not s.paused and not self.switcher_open:
            key = self.automodes.check(title, exe)
            if key and key in self.modes and key != self.mode.key:
                self.set_mode(key)
                self.toast(f"Auto mode: {self.mode.title.split(' ')[0].title()} for {exe or title[:30]}", 2.5)
        if s.clipboard_history:
            try:
                txt = self.root.clipboard_get()
            except (tk.TclError, Exception):
                txt = None
            if txt and self.clips.offer(txt):
                self.log.add("clip", txt[:60].replace("\n", " "))
        for r in self.reminders.due():
            self.toast("Reminder: " + r["text"], 8, "#ff9f0a")
            Platform.beep(880, 200, 2)
        bright = getattr(self.tracker, "brightness", 128.0)
        if bright < 40 and not s.paused and not self._warned_dark:
            self._warned_dark = True
            self.toast("It's quite dark - more light makes tracking much more reliable", 6, "#ff9f0a")

    def set_hotkeys(self, on):
        self.settings.hotkeys = bool(on)
        self.settings.save()
        if on and not self.hotkeys.is_alive():
            self.hotkeys = GlobalHotkeys(self)
            self.hotkeys.start()
        elif not on:
            self.hotkeys.stop()
        self.toast("Keyboard shortcuts on" if on else "Keyboard shortcuts off", 2)

    def set_startup(self, on):
        if StartupManager.set(on):
            self.toast("AirDesk will start with Windows" if on else "AirDesk won't start with Windows", 2.5)
        else:
            self.toast("Start with Windows only works on Windows", 2.5)

    def export_backup(self):
        path = filedialog.asksaveasfilename(title="Save an AirDesk backup", defaultextension=".json",
                                            initialfile=f"airdesk_backup_{datetime.date.today()}.json",
                                            filetypes=[("AirDesk backup", "*.json")])
        if path:
            self.ui.save_notes()
            self.toast("Backup saved" if Backup.export(self, path) else "Could not save the backup", 2.5)

    def import_backup(self):
        path = filedialog.askopenfilename(title="Open an AirDesk backup", filetypes=[("AirDesk backup", "*.json")])
        if not path:
            return
        try:
            Backup.restore(self, path)
        except Exception as e:
            self.toast(f"Could not restore: {e}", 4, "#ff453a")
            return
        Theme.apply(self.settings.theme)
        self.apply_settings()
        self.ui.rebuild()
        self.toast("Backup restored", 2.5)

    def paste_previous(self):
        prev = self.clips.previous()
        if prev is None:
            self.toast("Copy two things first", 2.5)
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(prev)
        self.clips.last = prev
        self.inject.key_combo("ctrl+v")
        self.toast("Pasted the previous clipboard item")

    def _need_face(self):
        s = self.settings
        return bool(s.auto_lock or (s.posture_alerts and (self.study.timer.running or self.mode.key == "study")))

    def set_paused(self, paused):
        self.settings.paused = bool(paused)
        self.settings.save()
        if paused:
            self.mode.exit()
            self.hub.laser(None, None)
            self.hub.hold(None)
            self.switcher_open = False
            self.hub.hide_switcher()
            self.toast("Gestures paused - camera off", 2.5)
        else:
            self.mode.enter()
            self.toast("Gestures on", 1.5)

    def set_theme(self, name):
        self.settings.theme = name
        self.settings.save()
        Theme.apply(name)
        self.ui.rebuild()

    def reopen_camera(self):
        if hasattr(self.tracker, "reopen"):
            self.tracker.reopen = True

    # ------------------------------------------------------------ switcher
    def open_switcher(self):
        self.picker_kind = "modes"
        self.switcher_open = True
        self.switcher_idx = list(self.modes).index(self.mode.key)
        self._draw_switcher()

    def open_launcher(self):
        if not self.launcher.items:
            self.toast("Add apps on the Shortcuts page first", 3)
            return
        self.picker_kind = "apps"
        self.switcher_open = True
        self.switcher_idx = 0
        self._draw_switcher()

    def _picker_items(self):
        if self.picker_kind == "apps":
            return [a["name"] for a in self.launcher.items]
        return [m.title for m in self.modes.values()]

    def _draw_switcher(self):
        if self.picker_kind == "apps":
            self.hub.switcher(self._picker_items(), self.switcher_idx, "OPEN AN APP")
        else:
            self.hub.switcher(self._picker_items(), self.switcher_idx)

    def _handle_switcher(self, f):
        n = len(self._picker_items())
        for ev in f.events:
            if ev == "THUMBS_UP":
                self.switcher_idx = (self.switcher_idx + 1) % n
            elif ev == "THUMBS_DOWN":
                self.switcher_idx = (self.switcher_idx - 1) % n
            elif ev == "FIST":
                self.switcher_open = False
                self.hub.hide_switcher()
                if self.picker_kind == "apps":
                    self.launcher.launch(self.switcher_idx, self)
                else:
                    self.set_mode(list(self.modes)[self.switcher_idx])
                return
            elif ev in ("ROCK", "BOTH_OPEN"):
                self.switcher_open = False
                self.hub.hide_switcher()
                return
        self._draw_switcher()

    # ------------------------------------------------------------ builtins
    def _make_builtins(self):
        i = self.inject
        study = self.study

        def toggle_study():
            self.toast("Timer started" if study.start_pause() else "Timer paused")

        def skip_phase():
            study.timer.skip()
            self.toast(f"Now: {study.timer.phase}")

        def reset_timer():
            study.timer.reset()
            self.toast("Timer reset")

        def break_now():
            study.timer.start_break()
            self.toast(f"{study.timer.phase} started")

        def clear_ink():
            self.hub.clear_ink()
            self.toast("Cleared")

        def undo_ink():
            self.toast("Undone" if self.hub.undo() else "Nothing to undo")

        def save_annotation():
            try:
                path = self.exporter.capture(self.hub, self.root)
                self.toast("Saved " + os.path.basename(path))
            except Exception as e:
                self.toast(f"Screenshot failed: {e}", 4, "#ff453a")

        def export_pdf():
            pdf = self.exporter.export_pdf()
            self.toast("PDF saved: " + os.path.basename(pdf) if pdf else "Save a screenshot first (THUMBS UP)")

        def viewer_do(name):
            def run():
                getattr(self.viewer.content, name)()
                self.toast(self.viewer.content.title, 1.5)
            return run

        def save_screenshot():
            try:
                Paths.ensure(data_path("screenshots"))
                path = data_path(datetime.datetime.now().strftime("screenshots/screen_%Y%m%d_%H%M%S.png"))
                self.hub.ink.hide()
                self.root.update()
                ImageGrab.grab(all_screens=True).save(path)
                self.hub.ink.show()
                self.toast("Screenshot saved to airdesk_data/screenshots")
            except Exception as e:
                self.hub.ink.show()
                self.toast(f"Screenshot failed: {e}", 3, "#ff453a")

        def note_from_clipboard():
            try:
                txt = self.root.clipboard_get()
            except tk.TclError:
                txt = ""
            if txt.strip():
                self.notes.append(txt)
                self.toast("Saved to quick notes")
            else:
                self.toast("The clipboard has no text", 2.5)

        def lock():
            self.toast("Locking...", 1)
            self.root.after(400, Platform.lock_pc)

        return {
            "mode_switcher": self.open_switcher, "lock": lock,
            "mute_mic": lambda: self.meeting_hotkey("mute", "Mic toggled"),
            "toggle_video": lambda: self.meeting_hotkey("video", "Camera toggled"),
            "raise_hand": lambda: self.meeting_hotkey("hand", "Hand raised / lowered"),
            "next_window": lambda: i.key_combo("alt+tab"),
            "prev_window": lambda: i.key_combo("alt+shift+tab"),
            "desktop_next": lambda: i.key_combo("ctrl+win+right"),
            "desktop_prev": lambda: i.key_combo("ctrl+win+left"),
            "screenshot": lambda: i.key_combo("win+shift+s"),
            "volume_up": lambda: i.tap("volup"), "volume_down": lambda: i.tap("voldown"),
            "mute_volume": lambda: i.tap("mute"), "play_pause": lambda: i.tap("playpause"),
            "next_track": lambda: i.tap("next"), "prev_track": lambda: i.tap("prev"),
            "page_next": lambda: i.tap("right"), "page_prev": lambda: i.tap("left"),
            "page_down": lambda: i.tap("pagedown"), "page_up": lambda: i.tap("pageup"),
            "scroll_up": lambda: i.wheel(360), "scroll_down": lambda: i.wheel(-360),
            "zoom_in": lambda: i.ctrl_wheel(120), "zoom_out": lambda: i.ctrl_wheel(-120),
            "pomodoro_toggle": toggle_study, "pomodoro_skip": skip_phase,
            "pomodoro_reset": reset_timer, "break_now": break_now,
            "dismiss_alert": study.dismiss,
            "clear_ink": clear_ink, "undo_ink": undo_ink,
            "save_annotation": save_annotation, "export_pdf": export_pdf,
            "right_click": lambda: i.click(right=True), "double_click": lambda: i.click(double=True),
            "toggle_keyboard": self.kbd.toggle,
            "viewer_next": viewer_do("next_item"), "viewer_prev": viewer_do("prev_item"),
            "viewer_reset": viewer_do("reset"), "viewer_autorotate": viewer_do("toggle_auto"),
            "snap_left": lambda: i.key_combo("win+left"), "snap_right": lambda: i.key_combo("win+right"),
            "maximize": lambda: i.key_combo("win+up"), "minimize": lambda: i.key_combo("win+down"),
            "show_desktop": lambda: i.key_combo("win+d"), "task_view": lambda: i.key_combo("win+tab"),
            "close_window": lambda: i.key_combo("alt+f4"), "dictate": lambda: i.key_combo("win+h"),
            "magnifier": lambda: i.key_combo("win+plus"), "magnifier_off": lambda: i.key_combo("win+esc"),
            "emoji_panel": lambda: i.key_combo("win+period"), "screenshot_save": save_screenshot,
            "browser_back": lambda: i.key_combo("alt+left"), "browser_forward": lambda: i.key_combo("alt+right"),
            "new_tab": lambda: i.key_combo("ctrl+t"), "close_tab": lambda: i.key_combo("ctrl+w"),
            "next_tab": lambda: i.key_combo("ctrl+tab"), "prev_tab": lambda: i.key_combo("ctrl+shift+tab"),
            "reload": lambda: i.key_combo("f5"), "open_launcher": self.open_launcher,
            "open_palette": self.open_palette, "paste_previous": self.paste_previous,
            "note_from_clipboard": note_from_clipboard, "compact_view": lambda: self.ui.show_widget(),
            "none": lambda: None,
        }

    # ------------------------------------------------------------ windows
    def open_mapper(self):
        self.ui.show_page("gestures")

    def show_stats(self):
        self.ui.show_page("study")

    def show_help(self):
        self.ui.show_page("gestures")

    def set_setting(self, key, value):
        setattr(self.settings, key, value)
        self.apply_settings()

    def apply_settings(self):
        s = self.settings
        self.study.timer.configure(s.focus_minutes, s.short_break_minutes, s.long_break_minutes)
        self.guard.seconds = s.auto_lock_seconds
        s.save()

    # ------------------------------------------------------------ loop
    def _guard(self, f, dt):
        enabled = self.settings.auto_lock and f.face_enabled and not self.settings.paused
        if self.settings.auto_lock and not f.face_enabled and not self._warned_lock:
            self._warned_lock = True
            self.toast("Auto-lock needs face detection (not available) - disabled", 5, "#ff9f0a")
        present = bool(f.hands) or f.face is not None
        state, left = self.guard.update(present, dt, enabled)
        if state == "warn" and left != self._guard_left:
            self._guard_left = left
            self.toast(f"Locking PC in {left}s - show your face to cancel", 1.2, "#ff9f0a")
        elif state == "lock":
            self.toast("Locking PC (you walked away)", 1.5, "#ff453a")
            self.root.after(500, Platform.lock_pc)
        elif state == "ok":
            self._guard_left = -1

    def maybe_step(self):
        """Process a frame only when the camera produced a new one (or 0.25 s passed)."""
        v = self.tracker.snapshot()
        if v.seq != self._seq or time.perf_counter() - self._last > 0.25:
            self._seq = v.seq
            self.step()
            return True
        return False

    def tick(self):
        if not self.running:
            return
        while self._posted:
            try:
                self._posted.popleft()()
            except Exception:
                traceback.print_exc()
        self.maybe_step()
        self.viewer.pump()
        now = time.perf_counter()
        self.watch(now - getattr(self, "_tick_t", now))
        self._tick_t = now
        self.ui.refresh_widget()
        self.root.after(self.TICK_MS, self.tick)

    def step(self):
        """One update of everything (called ~60 times per second)."""
        now = time.perf_counter()
        dt = clamp(now - self._last, 0.001, 0.1)
        self._last = now
        self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt
        try:
            vision = self.tracker.snapshot()
            if self.settings.paused:                  # ignore any hand data while paused
                vision = VisionState(face_enabled=vision.face_enabled, seq=vision.seq)
            f = self.engine.update(vision, dt, now, self.screen)
            self.frame = f
            self._guard(f, dt)
            if f.hands:
                self.log.hand_seconds += dt
            if self.stretch.update(dt, bool(f.hands), self.settings.stretch_minutes):
                self.toast("Time for a short stretch: roll your shoulders and open and close your hands", 7, "#30d158")
            self.study.update(f, dt, active=self.mode.key == "study")
            if self.settings.paused:
                self.status = "Paused - turn gestures on in the sidebar"
            elif self.switcher_open:
                self._handle_switcher(f)
                self.status = "MODE SWITCHER"
            else:
                self.status = self.mode.update(f)
            t = self.study.timer
            if t.running:
                color = "#30d158" if t.phase == PomodoroTimer.FOCUS else "#ff9f0a"
                self.hub.timer(f"{t.text}", color)
            else:
                self.hub.timer("")
            show = None
            if f.hold:
                lab, prog = f.hold
                if (self.switcher_open or lab == "BOTH_OPEN" or
                        (lab not in self.mode.reserved and self.gmap.lookup(self.mode.profile, lab))):
                    show = (lab, prog)
            if getattr(self.settings, "feedback_bubble", True) and not self.settings.paused:
                self.hub.hold(None)
                self._feedback(f, show)
            else:
                self.hub.bubble(None, None, None, None, 0.0)
                self.hub.hold(*(show if show else (None, 0.0)))
            self.hub.badge(f"AirDesk  |  {self.mode.title}  |  {f.label}")
            self.viewer.update(f, dt, active=self.mode.key == "viewer" and not self.switcher_open)
            self.ui.refresh(vision, f, self.status)
        except Exception:
            traceback.print_exc()

    def _action_text(self, label):
        """What a gesture will do right now, in plain words (for the feedback bubble)."""
        if label == "BOTH_OPEN" or (label == "ROCK" and not self.gmap.lookup(self.mode.profile, label)):
            return "Open the mode switcher"
        if self.switcher_open:
            return {"THUMBS_UP": "Next mode", "THUMBS_DOWN": "Previous mode", "FIST": "Choose this mode"}.get(label, "")
        action = self.gmap.lookup(self.mode.profile, label)
        if action is None:
            return ""
        text = describe_action(action)
        return text[:1].upper() + text[1:]

    def _feedback(self, f, show):
        hub = self.hub
        x, y = Platform.cursor_pos((self.screen[0] // 2, self.screen[1] // 2))
        fired = [e for e in f.events if not e.startswith("SWIPE") and (
            e == "BOTH_OPEN" or self.switcher_open or
            (e not in self.mode.reserved and self.gmap.lookup(self.mode.profile, e)))]
        if fired:
            ev = fired[-1]
            hub.bubble(x, y, ev.replace("_", " ").title(), self._action_text(ev) or "Done", 1.0, done=True)
        elif show:
            lab, prog = show
            hub.bubble(x, y, lab.replace("_", " ").title(), self._action_text(lab), prog)
        else:
            hub.bubble(None, None, None, None, 0.0)

    def run(self):
        self.root.after(200, self.tick)
        self.root.mainloop()

    def quit(self):
        self.running = False
        try:
            self.hotkeys.stop()
            self.ui.save_notes()
            self.ui.hide_widget()
            self.cursor.stop()
            self.mode.exit()
            self.tracker.stop()
            if hasattr(self.tracker, "join") and self.tracker.is_alive():
                self.tracker.join(timeout=1.5)
            self.inject.button(False)
            self.tracker.stop()
            self.settings.save()
            self.hub.destroy()
            self.kbd.destroy()
            self.root.destroy()
        except Exception:
            pass


# =====================================================================
#          SERVICES  (automation, shortcuts, tools, insight)
# =====================================================================
def data_path(name):
    """A file inside airdesk_data (resolved at call time, so tests can redirect it)."""
    return os.path.join(Paths.DATA, name)


class JsonStore:
    """Tiny helper: load / atomically save JSON files in airdesk_data."""
    @staticmethod
    def load(path, default):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return copy.deepcopy(default)

    @staticmethod
    def save(path, data):
        try:
            Paths.ensure(os.path.dirname(path))
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
            return True
        except Exception as e:
            print("save failed:", path, e)
            return False


class ActivityLog:
    """Everything AirDesk did this session: actions, mode changes, notices (Activity page)."""
    def __init__(self, maxlen=400):
        self.items = deque(maxlen=maxlen)          # (datetime, kind, text)
        self.counts = Counter()
        self.hourly = Counter()
        self.started = time.time()
        self.hand_seconds = 0.0

    def add(self, kind, text):
        now = datetime.datetime.now()
        self.items.appendleft((now, kind, text))
        self.counts[kind] += 1
        if kind == "action":
            self.hourly[now.hour] += 1

    def recent(self, n=60, kinds=None):
        out = []
        for item in self.items:
            if kinds is None or item[1] in kinds:
                out.append(item)
                if len(out) >= n:
                    break
        return out

    def session_minutes(self):
        return (time.time() - self.started) / 60.0


class SnippetStore:
    """Reusable text you can type with a gesture, the palette, or the Shortcuts page."""
    DEFAULT = [{"name": "Thank you", "text": "Thank you!"},
               {"name": "Be right back", "text": "Be right back, one minute."},
               {"name": "Kind regards", "text": "Kind regards,\n"}]

    def __init__(self):
        self.path = data_path("snippets.json")
        self.items = JsonStore.load(self.path, self.DEFAULT)

    def save(self):
        return JsonStore.save(self.path, self.items)

    def add(self, name, text):
        name = name.strip() or text.strip()[:20] or "Snippet"
        self.items = [s for s in self.items if s["name"].lower() != name.lower()]
        self.items.append({"name": name, "text": text})
        self.save()
        return name

    def remove(self, name):
        self.items = [s for s in self.items if s["name"] != name]
        self.save()

    def get(self, name):
        for s in self.items:
            if s["name"].lower() == name.strip().lower():
                return s["text"]
        return None


class AppLauncher:
    """Favourite apps, folders and websites, opened from the launcher or palette."""
    DEFAULT = [{"name": "Notepad", "cmd": "notepad"}, {"name": "Calculator", "cmd": "calc"},
               {"name": "File Explorer", "cmd": "explorer"}, {"name": "Google", "cmd": "https://www.google.com"},
               {"name": "YouTube", "cmd": "https://www.youtube.com"}]

    def __init__(self):
        self.path = data_path("apps.json")
        self.items = JsonStore.load(self.path, self.DEFAULT)

    def save(self):
        return JsonStore.save(self.path, self.items)

    def add(self, name, cmd):
        name = name.strip() or os.path.basename(cmd.strip()) or "App"
        self.items = [a for a in self.items if a["name"].lower() != name.lower()]
        self.items.append({"name": name, "cmd": cmd.strip()})
        self.save()

    def remove(self, name):
        self.items = [a for a in self.items if a["name"] != name]
        self.save()

    @staticmethod
    def action_for(cmd):
        c = cmd.strip()
        if c.lower().startswith(("http://", "https://", "www.")):
            return UrlAction(c if "://" in c else "https://" + c)
        return RunAction(c)

    def launch(self, index, app):
        if 0 <= index < len(self.items):
            item = self.items[index]
            self.action_for(item["cmd"]).run(app)
            app.log.add("action", f"Opened {item['name']}")
            return True
        return False


class AutoModes:
    """Switches mode by itself when you change apps (PowerPoint -> Presenter, Zoom -> Meeting ...)."""
    DEFAULT_RULES = [
        {"match": "powerpoint | slide show | .pptx | keynote", "mode": "presenter"},
        {"match": "zoom | teams | google meet | meet - | webex | skype", "mode": "meeting"},
        {"match": "youtube | spotify | vlc | media player | netflix | music", "mode": "media"},
        {"match": ".pdf | acrobat | reader | kindle | word | docs", "mode": "reading"},
        {"match": "chrome | edge | firefox | brave | opera", "mode": "browser"},
    ]

    def __init__(self):
        self.path = data_path("auto_modes.json")
        self.rules = JsonStore.load(self.path, self.DEFAULT_RULES)
        self.last_key = None

    def save(self):
        return JsonStore.save(self.path, self.rules)

    def match(self, title, exe=""):
        hay = f"{title} {exe}".lower()
        for r in self.rules:
            terms = [t.strip().lower() for t in r.get("match", "").split("|") if t.strip()]
            if any(t in hay for t in terms):
                return r.get("mode")
        return None

    def check(self, title, exe):
        """Returns a mode key when the foreground app changed to one with a rule, else None."""
        if not title or title.lower().startswith("airdesk"):
            return None
        key = (exe.lower(), title)
        if key == self.last_key:
            return None
        self.last_key = key
        return self.match(title, exe)


class ClipboardHistory:
    """Keeps the last 30 things you copied (text only, stays on this PC, memory only)."""
    MAX_ITEMS, MAX_CHARS = 30, 5000

    def __init__(self):
        self.items = deque(maxlen=self.MAX_ITEMS)
        self.last = None

    def offer(self, text):
        if not isinstance(text, str):
            return False
        text = text[:self.MAX_CHARS]
        if not text.strip() or text == self.last:
            return False
        self.last = text
        if text in self.items:
            self.items.remove(text)
        self.items.appendleft(text)
        return True

    def previous(self):
        return self.items[1] if len(self.items) > 1 else None

    def clear(self):
        self.items.clear()


class QuickNotes:
    """One always-saved notepad (airdesk_data/notes.txt)."""
    def __init__(self):
        self.path = data_path("notes.txt")
        try:
            with open(self.path, encoding="utf-8") as f:
                self.text = f.read()
        except Exception:
            self.text = ""

    def save(self, text=None):
        if text is not None:
            self.text = text
        try:
            Paths.ensure(os.path.dirname(self.path))
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(self.text)
            return True
        except Exception as e:
            print("notes save failed:", e)
            return False

    def append(self, text):
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        self.text = (self.text.rstrip() + "\n\n" if self.text.strip() else "") + f"[{stamp}] {text.strip()}\n"
        self.save()


class Reminders:
    """'Remind me in 20 minutes to ...' with a pop-up and a sound."""
    def __init__(self):
        self.path = data_path("reminders.json")
        self.items = JsonStore.load(self.path, [])

    def save(self):
        return JsonStore.save(self.path, self.items)

    def add(self, minutes, text, now=None):
        now = time.time() if now is None else now
        item = {"at": now + max(0.1, float(minutes)) * 60, "text": text.strip() or "Reminder"}
        self.items.append(item)
        self.items.sort(key=lambda r: r["at"])
        self.save()
        return item

    def remove(self, index):
        if 0 <= index < len(self.items):
            self.items.pop(index)
            self.save()

    def due(self, now=None):
        now = time.time() if now is None else now
        fired = [r for r in self.items if r["at"] <= now]
        if fired:
            self.items = [r for r in self.items if r["at"] > now]
            self.save()
        return fired


class StretchReminder:
    """Every N minutes of hands-on use: a gentle 'stretch your hands and shoulders' nudge."""
    def __init__(self):
        self.active = 0.0

    def update(self, dt, hands_visible, minutes):
        if minutes <= 0:
            return False
        if hands_visible:
            self.active += dt
        if self.active >= minutes * 60:
            self.active = 0.0
            return True
        return False


class PracticeSession:
    """Gesture trainer: show the target pose and hold it; scores each try."""
    SEQUENCE = ["POINT", "PEACE", "THREE", "OPEN", "FIST", "THUMBS_UP", "THUMBS_DOWN", "ROCK", "PINCH"]
    HOLD = 0.45
    TIPS = {"POINT": "Index finger out, others curled.",
            "PEACE": "Index and middle fingers up, like a V.",
            "THREE": "Index, middle and ring fingers up.",
            "OPEN": "All fingers spread, palm to the camera.",
            "FIST": "Curl all fingers in, thumb across.",
            "THUMBS_UP": "Fist with the thumb pointing up.",
            "THUMBS_DOWN": "Fist with the thumb pointing down.",
            "ROCK": "Index finger and pinky up.",
            "PINCH": "Touch your thumb tip to your index tip."}

    def __init__(self):
        self.reset()

    def reset(self):
        self.i, self.held, self.elapsed = 0, 0.0, 0.0
        self.results = []                 # (gesture, seconds it took)
        self.done = False

    @property
    def target(self):
        return self.SEQUENCE[self.i] if not self.done else None

    def update(self, label, dt):
        """Returns 'success' when the target was held long enough, else None."""
        if self.done:
            return None
        self.elapsed += dt
        self.held = self.held + dt if label == self.target else 0.0
        if self.held >= self.HOLD:
            self.results.append((self.target, self.elapsed))
            self.i += 1
            self.held = self.elapsed = 0.0
            if self.i >= len(self.SEQUENCE):
                self.done = True
            return "success"
        return None

    def skip(self):
        if not self.done:
            self.results.append((self.target, None))
            self.i += 1
            self.held = self.elapsed = 0.0
            self.done = self.i >= len(self.SEQUENCE)

    @property
    def progress(self):
        return self.held / self.HOLD if not self.done else 1.0

    def score(self):
        ok = [t for _, t in self.results if t is not None]
        return len(ok), len(self.results), (sum(ok) / len(ok) if ok else 0.0)


class AccuracyTest:
    """'Test me': shows random gestures and measures how often and how fast AirDesk recognises them.
    A gesture counts when the recognised pose matches the target for CONFIRM seconds in a row."""
    POSES = PracticeSession.SEQUENCE
    CONFIRM = 0.3
    TIMEOUT = 6.0

    def __init__(self, n=10, seed=None):
        import random
        self.n = n
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        picks, last = [], None
        for _ in range(self.n):
            g = self.rng.choice([p for p in self.POSES if p != last])
            picks.append(g)
            last = g
        self.targets = picks
        self.trials = []                 # dicts: target, ok, secs, confused
        self.i = 0
        self.done = False
        self._next()

    def _next(self):
        self.t, self.held, self.first = 0.0, 0.0, None
        self.seen = Counter()

    @property
    def target(self):
        return None if self.done else self.targets[self.i]

    @property
    def time_left(self):
        return max(0.0, self.TIMEOUT - self.t)

    @property
    def progress(self):
        return clamp(self.held / self.CONFIRM)

    def update(self, label, dt):
        """Feed the recognised label each frame. Returns 'ok', 'miss' or None."""
        if self.done:
            return None
        self.t += dt
        if label == self.target:
            if self.held == 0.0:
                self.first = self.t - dt
            self.held += dt
            if self.held >= self.CONFIRM:
                return self._record(True, self.first)
        else:
            self.held = 0.0
            if label not in ("NONE", "-", None):
                self.seen[label] += dt
        if self.t >= self.TIMEOUT:
            return self._record(False, None)
        return None

    def skip(self):
        if not self.done:
            self._record(False, None)

    def _record(self, ok, secs):
        confused = self.seen.most_common(1)[0][0] if (not ok and self.seen) else None
        self.trials.append({"target": self.target, "ok": ok, "secs": secs, "confused": confused})
        self.i += 1
        self.done = self.i >= self.n
        self._next()
        return "ok" if ok else "miss"

    def summary(self):
        ok = [t for t in self.trials if t["ok"]]
        times = [t["secs"] for t in ok]
        per = {}
        for t in self.trials:
            a = per.setdefault(t["target"], [0, 0])
            a[0] += t["ok"]
            a[1] += 1
        mix = Counter((t["target"], t["confused"]) for t in self.trials if t["confused"])
        return {"correct": len(ok), "total": len(self.trials),
                "accuracy": 100.0 * len(ok) / len(self.trials) if self.trials else 0.0,
                "avg": sum(times) / len(times) if times else 0.0,
                "fastest": min(times) if times else 0.0, "slowest": max(times) if times else 0.0,
                "per": per, "mixups": mix.most_common(3)}

    def report(self):
        s = self.summary()
        name = lambda g: (g or "").replace("_", " ").title()
        lines = [f"AirDesk gesture accuracy test - {datetime.datetime.now():%d %b %Y %H:%M}",
                 f"Accuracy: {s['accuracy']:.0f}%  ({s['correct']} of {s['total']})",
                 f"Average recognition time: {s['avg']:.2f} s  (fastest {s['fastest']:.2f} s, "
                 f"slowest {s['slowest']:.2f} s)", ""]
        for k, t in enumerate(self.trials, 1):
            res = f"OK   {t['secs']:.2f} s" if t["ok"] else "MISSED" + (
                f" (looked like {name(t['confused'])})" if t["confused"] else "")
            lines.append(f"{k:2d}. {name(t['target']):<12} {res}")
        if s["mixups"]:
            lines += ["", "Most mixed up: " + ", ".join(f"{name(a)} -> {name(b)}" for (a, b), _ in s["mixups"])]
        return "\n".join(lines)


class AccuracyHistory:
    """Results of earlier accuracy tests (kept in airdesk_data/accuracy_tests.json)."""
    MAX = 30

    def __init__(self, path=None):
        self.path = path or data_path("accuracy_tests.json")
        self.items = JsonStore.load(self.path, [])

    def add(self, summary):
        self.items.append({"when": f"{datetime.datetime.now():%Y-%m-%d %H:%M}",
                           "accuracy": round(summary["accuracy"], 1), "avg": round(summary["avg"], 2),
                           "total": summary["total"]})
        self.items = self.items[-self.MAX:]
        JsonStore.save(self.path, self.items)


class Calibrator:
    """Calibration wizard logic: checks the light, how far your hand is, how far your finger
    comfortably moves and how steady your hand is, then suggests pointer speed and hold time."""
    STEPS = ["light", "distance", "range", "steady", "done"]
    DUR = {"light": 2.0, "distance": 2.5, "range": 5.0, "steady": 3.0}
    NEEDS_HAND = {"distance", "range", "steady"}

    def __init__(self):
        self.reset()

    def reset(self):
        self.step, self.t = 0, 0.0
        self.samples = {k: [] for k in self.DUR}
        self.results = {}

    @property
    def key(self):
        return self.STEPS[self.step]

    @property
    def progress(self):
        d = self.DUR.get(self.key)
        return 1.0 if d is None else clamp(self.t / d)

    def update(self, hands, brightness, dt):
        """Feed one camera frame. Returns the step that just finished, or None."""
        k = self.key
        if k == "done":
            return None
        h = max(hands, key=lambda x: x.size) if hands else None
        if k == "light":
            if brightness is not None:
                self.samples[k].append(float(brightness))
            self.t += dt
        elif h is not None:
            self.t += dt
            if k == "distance":
                self.samples[k].append(h.size)
            elif k == "range":
                self.samples[k].append((h.fx, h.fy))
            elif k == "steady":
                self.samples[k].append((h.cx, h.cy, h.size))
        if self.t >= self.DUR[k]:
            return self.finish_step()
        return None

    def finish_step(self):
        k = self.key
        if k == "done":
            return None
        getattr(self, "_calc_" + k)(self.samples[k])
        self.step += 1
        self.t = 0.0
        return k

    @staticmethod
    def _spread(vals):
        v = sorted(vals)
        if len(v) < 4:
            return 0.0
        return v[int(len(v) * 0.95) - 1] - v[int(len(v) * 0.05)]

    def _calc_light(self, s):
        if not s:
            self.results["light"] = (None, "No camera picture yet", "warn")
            return
        b = sum(s) / len(s)
        if b < 55:
            r = (b, "Too dark - turn on a light in front of you", "bad")
        elif b > 215:
            r = (b, "Very bright - a window behind you can hide your hand", "warn")
        else:
            r = (b, "Good lighting", "good")
        self.results["light"] = r

    def _calc_distance(self, s):
        if not s:
            self.results["distance"] = (None, "No hand seen - show your open hand", "bad")
            return
        size = sorted(s)[len(s) // 2]
        if size < 0.09:
            r = (size, "Hand is far away - move about 20 cm closer", "warn")
        elif size > 0.32:
            r = (size, "Hand is very close - move back a little", "warn")
        else:
            r = (size, "Good distance", "good")
        self.results["distance"] = r

    def _calc_range(self, s):
        if len(s) < 4:
            self.results["range"] = (None, "Not enough movement seen - default speed kept", "warn")
            return
        span = max(self._spread([p[0] for p in s]), self._spread([p[1] for p in s]) * 0.75)
        speed = round(clamp(1.0 / (2.6 * max(span, 0.05)), 0.6, 2.5), 1)
        self.results["range"] = (span, f"You move about {span * 100:.0f}% of the picture - "
                                       f"pointer speed {speed:.1f}x lets that cover the screen", "good")
        self.results["pointer_speed"] = speed

    def _calc_steady(self, s):
        if len(s) < 4:
            self.results["steady"] = (None, "No hand seen - default hold time kept", "warn")
            return
        mx = sum(p[0] for p in s) / len(s)
        my = sum(p[1] for p in s) / len(s)
        size = sum(p[2] for p in s) / len(s) or 0.15
        jitter = sum(math.hypot(p[0] - mx, p[1] - my) for p in s) / len(s) / size
        hold = round(clamp(0.9 + jitter * 4.0, 0.9, 1.4), 1)
        word = "Very steady" if jitter < 0.04 else "A little shaky" if jitter < 0.12 else "Shaky"
        self.results["steady"] = (jitter, f"{word} - hold time {hold:.1f}x", "good" if jitter < 0.12 else "warn")
        self.results["hold_scale"] = hold

    def apply(self, settings):
        changed = {}
        for k in ("pointer_speed", "hold_scale"):
            if k in self.results:
                setattr(settings, k, self.results[k])
                changed[k] = self.results[k]
        settings.calibrated = True
        return changed


class CommandIndex:
    """Everything you can do, searchable: modes, actions, apps, snippets, pages, tools."""
    @dataclass
    class Command:
        title: str
        subtitle: str
        kind: str
        run: object

    def __init__(self, app):
        self.app = app

    def all(self):
        app, C = self.app, CommandIndex.Command
        out = []
        for m in app.modes.values():
            out.append(C(f"{m.title.split(' ')[0].title()} mode", m.tagline, "Mode",
                         lambda k=m.key: app.set_mode(k)))
        for key, text, _ in MainWindow.PAGES:
            out.append(C(f"Open {text}", "Page", "Page", lambda k=key: app.show_window(k)))
        for i, a in enumerate(app.launcher.items):
            out.append(C(f"Open {a['name']}", a["cmd"], "App", lambda i=i: app.launcher.launch(i, app)))
        for s in app.snippets.items:
            out.append(C(f"Type \"{s['name']}\"", s["text"].replace("\n", " ")[:60], "Snippet",
                         lambda t=s["text"], n=s["name"]: app.type_text(t, n)))
        for name, help_text in BUILTIN_HELP.items():
            if name in ("none", "mode_switcher"):
                continue
            out.append(C(help_text[:1].upper() + help_text[1:], f"act:{name}", "Action",
                         lambda n=name: app.run_builtin(n)))
        out.append(C("Open mode switcher", "Pick a mode with gestures", "Action", app.open_switcher))
        out.append(C("Calibrate to my hand", "Tune pointer speed and hold time in 15 seconds", "Action",
                     lambda: (app.show_window("settings"), app.ui.open_calibration())))
        out.append(C("Start the accuracy test", "Ten random gestures, scored", "Action",
                     lambda: (app.show_window("test"), app.ui.pages["test"].start())))
        out.append(C("Pause gestures" if not app.settings.paused else "Turn gestures on",
                     "Camera on / off", "Action", lambda: app.set_paused(not app.settings.paused)))
        return out

    @staticmethod
    def score(cmd, query):
        q = query.lower().strip()
        if not q:
            return 1.0
        title, hay = cmd.title.lower(), f"{cmd.title} {cmd.subtitle} {cmd.kind}".lower()
        words = q.split()
        if not all(w in hay for w in words):
            return 0.0
        s = 1.0
        if title.startswith(q):
            s += 3
        elif any(t.startswith(words[0]) for t in title.split()):
            s += 2
        if all(w in title for w in words):
            s += 1
        return s - len(title) / 200.0

    def search(self, query, limit=40):
        scored = [(self.score(c, query), c) for c in self.all()]
        scored = [x for x in scored if x[0] > 0]
        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:limit]]


class GlobalHotkeys(threading.Thread):
    """System-wide shortcuts that work in any app (Windows):
       Ctrl+Alt+G gestures on/off, Ctrl+Alt+Space command palette, Ctrl+Alt+M mode switcher."""
    KEYS = {1: ("G", "toggle_gestures"), 2: ("SPACE", "palette"), 3: ("M", "switcher")}

    def __init__(self, app):
        super().__init__(daemon=True)
        self.app = app
        self.thread_id = None
        self.registered = []
        self.status = "off"

    def run(self):
        if not Platform.WIN:
            self.status = "only on Windows"
            return
        try:
            from ctypes import wintypes
            u, k32 = ctypes.windll.user32, ctypes.windll.kernel32
            self.thread_id = k32.GetCurrentThreadId()
            for hid, (key, _) in self.KEYS.items():
                vk = 0x20 if key == "SPACE" else ord(key)
                if u.RegisterHotKey(None, hid, 0x0001 | 0x0002 | 0x4000, vk):   # ALT | CTRL | NOREPEAT
                    self.registered.append(hid)
            self.status = f"{len(self.registered)} of {len(self.KEYS)} active"
            msg = wintypes.MSG()
            while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == 0x0312 and msg.wParam in self.KEYS:            # WM_HOTKEY
                    what = self.KEYS[msg.wParam][1]
                    self.app.post(lambda w=what: self.app.on_hotkey(w))
            for hid in self.registered:
                u.UnregisterHotKey(None, hid)
        except Exception as e:
            self.status = f"failed: {e}"

    def stop(self):
        if Platform.WIN and self.thread_id:
            try:
                ctypes.windll.user32.PostThreadMessageW(self.thread_id, 0x0012, 0, 0)       # WM_QUIT
            except Exception:
                pass


class StartupManager:
    """'Start AirDesk with Windows' (a per-user Run entry, no admin rights needed)."""
    KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
    NAME = "AirDesk"

    @staticmethod
    def command():
        exe = sys.executable or "pythonw.exe"
        folder, name = os.path.split(exe)
        if name.lower() == "python.exe":
            exe = os.path.join(folder, "pythonw.exe")
        if Paths.FROZEN:
            return f'"{sys.executable}"'
        return f'"{exe}" "{os.path.join(Paths.BASE, "AirDesk.pyw")}"'

    @classmethod
    def enabled(cls):
        if not Platform.WIN:
            return False
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, cls.KEY) as k:
                winreg.QueryValueEx(k, cls.NAME)
                return True
        except Exception:
            return False

    @classmethod
    def set(cls, on):
        if not Platform.WIN:
            return False
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, cls.KEY, 0, winreg.KEY_SET_VALUE) as k:
                if on:
                    winreg.SetValueEx(k, cls.NAME, 0, winreg.REG_SZ, cls.command())
                else:
                    try:
                        winreg.DeleteValue(k, cls.NAME)
                    except FileNotFoundError:
                        pass
            return True
        except Exception as e:
            print("startup setting failed:", e)
            return False


class Backup:
    """Export / import everything you set up (settings, gestures, snippets, apps, rules, notes)."""
    @staticmethod
    def export(app, path):
        data = {"airdesk_backup": 1, "settings": asdict(app.settings), "gestures": app.gmap.data,
                "snippets": app.snippets.items, "apps": app.launcher.items, "auto_modes": app.automodes.rules,
                "notes": app.notes.text}
        return JsonStore.save(path, data)

    @staticmethod
    def restore(app, path):
        data = JsonStore.load(path, None)
        if not isinstance(data, dict) or data.get("airdesk_backup") != 1:
            raise ValueError("this is not an AirDesk backup file")
        names = {f_.name for f_ in fields(Settings)}
        for k, v in data.get("settings", {}).items():
            if k in names and k != "paused":
                setattr(app.settings, k, v)
        app.settings.save()
        app.gmap.data = data.get("gestures", app.gmap.data)
        app.gmap._cache.clear()
        app.gmap.save()
        app.snippets.items = data.get("snippets", app.snippets.items)
        app.snippets.save()
        app.launcher.items = data.get("apps", app.launcher.items)
        app.launcher.save()
        app.automodes.rules = data.get("auto_modes", app.automodes.rules)
        app.automodes.save()
        app.notes.save(data.get("notes", app.notes.text))
        return True


# =====================================================================
#                 INTERFACE (Apple-style light / dark design)
# =====================================================================
class Theme:
    """Colours follow Apple's system palette. Theme.apply("Light" | "Dark")."""
    PALETTES = {
        "Light": dict(BG="#f5f5f7", SIDEBAR="#ebebf0", CARD="#ffffff", CARD_HI="#f2f2f7",
                      BORDER="#e3e3e8", SHADOW="#e4e4e9", TEXT="#1d1d1f", MUTED="#6e6e73",
                      FAINT="#aeaeb2", ACCENT="#0071e3", ACCENT_HOVER="#0077ed", GREEN="#34c759",
                      AMBER="#ff9500", RED="#ff3b30", FILL="#e8e8ed", FILL_HOVER="#dcdce1",
                      TRACK="#e3e3e8", KNOB_EDGE="#d1d1d6", PREVIEW_BG="#1c1c1e", SEL="#ffffff"),
        "Dark": dict(BG="#1c1c1e", SIDEBAR="#232326", CARD="#2c2c2e", CARD_HI="#3a3a3c",
                     BORDER="#38383a", SHADOW="#141416", TEXT="#f5f5f7", MUTED="#98989d",
                     FAINT="#636366", ACCENT="#0a84ff", ACCENT_HOVER="#409cff", GREEN="#30d158",
                     AMBER="#ff9f0a", RED="#ff453a", FILL="#3a3a3c", FILL_HOVER="#48484a",
                     TRACK="#48484a", KNOB_EDGE="#48484a", PREVIEW_BG="#000000", SEL="#636366"),
    }
    name = "Light"
    FONT = "Segoe UI"
    TITLE_FONT = "Segoe UI"
    DISPLAY = False             # True when the Oswald display font is available

    @classmethod
    def apply(cls, name):
        cls.name = name if name in cls.PALETTES else "Light"
        for k, v in cls.PALETTES[cls.name].items():
            setattr(cls, k, v)

    @classmethod
    def pick_fonts(cls, root):
        fams = set(tkfont.families(root))
        for f in ("Segoe UI Variable Text", "Segoe UI", "Helvetica Neue", "DejaVu Sans"):
            if f in fams:
                cls.FONT = f
                break
        Fonts.load()
        fams = set(tkfont.families(root))
        for f in (Fonts.FAMILY, "Segoe UI Variable Display", "Segoe UI Semibold", cls.FONT):
            if f in fams:
                cls.TITLE_FONT = f
                break
        cls.DISPLAY = cls.TITLE_FONT == Fonts.FAMILY

    @classmethod
    def font(cls, size=10, bold=False):
        return (cls.FONT, size, "bold" if bold else "normal")

    @classmethod
    def title(cls, size=26):
        """Display font (Oswald). It is condensed, so it is drawn a little larger than body text."""
        if cls.DISPLAY:
            return (cls.TITLE_FONT, int(round(size * 1.12)), "bold")
        return (cls.TITLE_FONT, size, "bold")

    @classmethod
    def display(cls, size=12, bold=False):
        if cls.DISPLAY:
            return (cls.TITLE_FONT, int(round(size * 1.12)), "bold" if bold else "normal")
        return (cls.TITLE_FONT, size, "bold" if bold else "normal")


Theme.apply("Light")


FONT_DATA = {   # Oswald (SIL Open Font License) - the condensed display font, zlib + base64
    "Regular": (
        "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"
        "HwAeBdx77q6yMSXojgM7Uuyl9wvPgabY3gxd981d3N9nCF9tLB0NMMrwWeDh6Q6LSFqmk85EzHVq4VGFzABrbOhtVcGl/W5tYoFBp3W5ndkSyK"
        "yQ7747Rs5Jwr2tovP3ekvJV2nXVNV/c1Z3VSXutQNXlDoqSDzcQ8zU6/l41NiWJGlpQ+qzxM8XGW+qdIfWYnbSkbOfey9vbLzxsp4/2+jmpBx8"
        "XGao/gn5lHc3tZy7zXsr5ixfRRbU2rPSZGn45lgBh7aw2WpoQsszlLiDfpH03I6W24JOBXt6eUlFzc0JuT0KNKL8q5rqNWpazt+Jm7KJ2dechD"
        "jnopR2nmznzp3JqFw8AveVZgn2glQzZRyONZWCw8izmZP9qjTC9y/6yjVqmq7bgupyhd1cNKcHFJSUq72h+4hJWA76sJtWKFgK9j68J7ql7duv"
        "V34vHAyYsDLIYh1Eo+l2P4pX1dhq1bj/4uIG4rPWlmcztz6AxyJdmPMwL3w0m9RMLgnMh+jEL3k3uml5BZb4QG2ih2QJ/9mo9Ovyb38PmlWcik"
        "Tj663c/x95Mf8fkl4pMrER+zZw3Gb3lpwac15wU0Fp1faEgvSu8aFJyiv2yLFD+TXCmtVGtk3Qo7NDW6iMXekSdkuoSS0q1I1L0YvdCCHfgXCN"
        "kYE8GMbCe0C+u9/EEvuOmm/v4/HjzY35/zZvGbB3bvuUB6sN5bhnS3hNNBKTn9Oq1OepQtXXpn2tKld+RcsGf3AaSQHmy1D7b5v3kaEpCy+PeT"
        "T+7YkROmSjF6LKeCsITHkIhV7tjxp+UH9uy68E0/ck0VvMzbHxldlND+ytRhZ9+wU/B+gT/QQByyQ+rXGukte0W4jt0rrsCbDrZzlMszn/SZBS"
        "XbaWLjq9vKaMms4xYpHA7R0VDDEMOSyFqNyMwn1gYiWwOeMZboy4uv2lLdsOfmNUsvGMihttrBElOegSrz8rwNmbbaxcVx6Wmq2O4yQYhLtpbk"
        "6Ki1Yay9+5xlXnNZ75qyjIoaiyYw2qLLi7UrE5Wulrwk6wHv+p+NXvjkebW1Ez/oqN8x5EtzmyyloqJoUVHptlXlyvhodfByjTXV2bysuGZy0F"
        "u17eDapk29fkN0fEx3cjKtVBQVvyeIDVsaMwrSwQ/Y3oIDfcuD1muOrF8FGB9m9L0Svt6AjwV4N7PZ2R4aPll1ftOWfS/Qk9NUlJKT4e72F3V5"
        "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"),
    "Bold": (
        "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"),
}


class Fonts:
    """Loads the bundled Oswald display font for AirDesk only (nothing is installed on the PC)."""
    FAMILY = "Oswald"
    loaded = False

    @classmethod
    def load(cls):
        if cls.loaded:
            return True
        if not Platform.WIN:
            return False                     # Linux / macOS: used only if Oswald is installed
        import base64, zlib
        try:
            folder = os.path.join(Paths.DATA, "fonts")
            os.makedirs(folder, exist_ok=True)
            for style, blob in FONT_DATA.items():
                path = os.path.join(folder, f"Oswald-{style}.ttf")
                data = zlib.decompress(base64.b64decode(blob))
                if not os.path.exists(path) or os.path.getsize(path) != len(data):
                    with open(path, "wb") as fh:
                        fh.write(data)
                ctypes.windll.gdi32.AddFontResourceExW(path, 0x10, 0)      # FR_PRIVATE
            cls.loaded = True
        except Exception:
            traceback.print_exc()
        return cls.loaded


def blend(c1, c2, t):
    """Mix two hex colours (t = 0 gives c1, t = 1 gives c2)."""
    a, b = hex_rgb(c1), hex_rgb(c2)
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return "#%02x%02x%02x" % tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


class Anim:
    """Small tween engine on Tk's event loop.
    Anim.run(widget, key, seconds, step(t), ease, done) calls step with an eased 0..1 value about
    60 times a second. Starting a tween with the same key cancels the old one, so nothing stutters."""
    enabled = True
    FRAME_MS = 15
    _jobs = {}

    @staticmethod
    def out_cubic(t):
        return 1 - (1 - t) ** 3

    @staticmethod
    def out_quint(t):
        return 1 - (1 - t) ** 5

    @staticmethod
    def in_out(t):
        return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2

    @staticmethod
    def out_back(t):
        c = 1.55
        return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2

    @classmethod
    def run(cls, widget, key, secs, step, ease=None, done=None, delay=0.0):
        cls.cancel(key)
        ease = ease or cls.out_cubic
        if not cls.enabled or secs <= 0:
            try:
                step(1.0)
                if done:
                    done()
            except tk.TclError:
                pass
            return
        t0 = time.perf_counter() + delay

        def tick():
            t = (time.perf_counter() - t0) / secs
            try:
                if t >= 0:
                    step(ease(min(1.0, t)))
                if t < 1.0:
                    cls._jobs[key] = (widget, widget.after(cls.FRAME_MS, tick))
                    return
            except tk.TclError:
                pass
            cls._jobs.pop(key, None)
            if done and t >= 1.0:
                try:
                    done()
                except tk.TclError:
                    pass

        if delay > 0:
            cls._jobs[key] = (widget, widget.after(int(delay * 1000), tick))
        else:
            tick()

    @classmethod
    def cancel(cls, key):
        job = cls._jobs.pop(key, None)
        if job:
            try:
                job[0].after_cancel(job[1])
            except (tk.TclError, ValueError):
                pass

    @classmethod
    def busy(cls, key):
        return key in cls._jobs


def hex_rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def make_label(parent, text="", size=10, bold=False, color=None, bg=None, **kw):
    return tk.Label(parent, text=text, font=Theme.font(size, bold), fg=color or Theme.TEXT,
                    bg=bg or parent.cget("bg"), bd=0, **kw)


class Card(tk.Canvas):
    """Rounded card with a soft shadow. Put widgets inside card.body."""
    def __init__(self, parent, pad=18, radius=16, color=None):
        super().__init__(parent, bg=parent.cget("bg"), highlightthickness=0, bd=0, height=40, width=40)
        self.pad, self.r = pad, radius
        self.color = color or Theme.CARD
        self.body = tk.Frame(self, bg=self.color)
        self._win = self.create_window(pad, pad, window=self.body, anchor="nw")
        self._size = (0, 0)
        self.bind("<Configure>", self._on_canvas)
        self.body.bind("<Configure>", self._on_body)

    def _on_body(self, e):
        h = self.body.winfo_reqheight() + 2 * self.pad + 3
        if int(float(self.cget("height"))) != h:
            self.configure(height=h)
        w = self.body.winfo_reqwidth() + 2 * self.pad
        if int(float(self.cget("width"))) < w:
            self.configure(width=w)
        self._draw()

    def _on_canvas(self, e):
        self.itemconfigure(self._win, width=max(10, e.width - 2 * self.pad))
        self._draw()

    def _draw(self):
        w, h = self.winfo_width(), int(float(self.cget("height")))
        if (w, h) == self._size or w < 20:
            return
        self._size = (w, h)
        self.delete("shape")
        self.create_polygon(round_poly(1, 3, w - 1, h - 1, self.r), smooth=True, fill=Theme.SHADOW,
                            outline="", tags="shape")
        self.create_polygon(round_poly(0, 0, w - 1, h - 3, self.r), smooth=True, fill=self.color,
                            outline=Theme.BORDER if Theme.name == "Light" else "", tags="shape")
        self.tag_lower("shape")


def shade(color, amount):
    """Darken (amount > 0) or lighten (amount < 0) a hex colour."""
    r, g, b = hex_rgb(color)
    if amount >= 0:
        r, g, b = (int(v * (1 - amount)) for v in (r, g, b))
    else:
        r, g, b = (int(v + (255 - v) * -amount) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


class FlatButton(tk.Canvas):
    """Capsule button: primary (blue), ghost (grey), danger (grey with red text), flat."""
    def __init__(self, parent, text, command=None, style="ghost", width=140, height=34,
                 size=10, accent=None, bg=None):
        super().__init__(parent, width=width, height=height, bg=bg or parent.cget("bg"),
                         highlightthickness=0, bd=0, cursor="hand2")
        self.text, self.command, self.style = text, command, style
        self.w, self.h, self.size, self.accent = width, height, size, accent
        self.active = self._hover = self._down = False
        self._h = 0.0                     # hover amount 0..1 (animated)
        self._p = 0.0                     # press amount 0..1 (animated)
        self.bind("<Enter>", lambda e: self._set(hover=True))
        self.bind("<Leave>", lambda e: self._set(hover=False, down=False))
        self.bind("<ButtonPress-1>", lambda e: self._set(down=True))
        self.bind("<ButtonRelease-1>", self._click)
        self.bind("<Configure>", self._on_resize)
        self._draw()

    def _on_resize(self, e):
        if e.width > 20 and e.width != self.w:
            self.w = e.width
            self._draw()

    def _set(self, hover=None, down=None):
        if hover is not None and hover != self._hover:
            self._hover = hover
            h0, h1 = self._h, 1.0 if hover else 0.0
            Anim.run(self, (id(self), "h"), 0.14 if hover else 0.22,
                     lambda t: (setattr(self, "_h", h0 + (h1 - h0) * t), self._draw()))
        if down is not None and down != self._down:
            self._down = down
            p0, p1 = self._p, 1.0 if down else 0.0
            Anim.run(self, (id(self), "p"), 0.08 if down else 0.28,
                     lambda t: (setattr(self, "_p", p0 + (p1 - p0) * t), self._draw()),
                     None if down else Anim.out_back)

    def _click(self, e):
        self._set(down=False)
        if 0 <= e.x <= self.w and 0 <= e.y <= self.h and self.command:
            self.command()

    def set_active(self, v):
        if v != self.active:
            self.active = v
            self._draw()

    def set_text(self, text):
        if text != self.text:
            self.text = text
            self._draw()

    def _colors(self):
        st = "primary" if self.active else self.style
        if st == "primary":
            fill, fg = (self.accent or Theme.ACCENT), "#ffffff"
        elif st == "danger":
            fill, fg = Theme.FILL, Theme.RED
        elif st == "flat":
            fill, fg = self.cget("bg"), Theme.ACCENT
        else:
            fill, fg = Theme.FILL, Theme.TEXT
        darker = Theme.name == "Light" or st == "primary"
        if st == "flat":
            hover = Theme.FILL
        else:
            hover = shade(fill, 0.07) if darker else shade(fill, -0.09)
        fill = blend(fill, hover, self._h)
        if self._p > 0:
            fill = blend(fill, shade(fill, 0.08) if darker else shade(fill, -0.1), min(1.0, self._p))
        return fill, fg

    def _draw(self):
        self.delete("all")
        fill, fg = self._colors()
        k = max(0.0, self._p) * 1.6                   # press: shrink a little, spring back
        self.create_polygon(round_poly(1 + k * 1.5, 1 + k, self.w - 1 - k * 1.5, self.h - 1 - k,
                                       (self.h - 2 * k) / 2), smooth=True, fill=fill, outline="")
        self.create_text(self.w / 2, self.h / 2, text=self.text, fill=fg, font=Theme.font(self.size, True))


class Toggle(tk.Canvas):
    """iOS-style switch with a short slide animation."""
    W, H = 46, 28

    def __init__(self, parent, value=False, command=None):
        super().__init__(parent, width=self.W, height=self.H, bg=parent.cget("bg"), highlightthickness=0,
                         bd=0, cursor="hand2")
        self.value, self.command = bool(value), command
        self._x = 1.0 if self.value else 0.0
        self.bind("<Button-1>", lambda e: self.set(not self.value, True))
        self._draw()

    def _draw(self, stretch=0.0):
        self.delete("all")
        x = max(0.0, min(1.0, self._x))
        self.create_polygon(round_poly(1, 1, self.W - 1, self.H - 1, (self.H - 2) / 2), smooth=True,
                            fill=blend(Theme.TRACK, Theme.GREEN, x), outline="")
        r = (self.H - 6) / 2
        cx = 3 + r + (self.W - 6 - 2 * r) * self._x
        cy = self.H / 2
        s = 4 * stretch                                     # the knob stretches while it moves
        self.create_polygon(round_poly(cx - r - s / 2, cy - r + 1, cx + r + s / 2, cy + r + 1, r), smooth=True,
                            fill=Theme.KNOB_EDGE, outline="")
        self.create_polygon(round_poly(cx - r - s / 2, cy - r, cx + r + s / 2, cy + r, r), smooth=True,
                            fill="#ffffff", outline="")

    def _animate(self, target):
        x0 = self._x

        def step(t):
            self._x = x0 + (target - x0) * t
            self._draw(math.sin(math.pi * min(1.0, t)) * abs(target - x0))
        Anim.run(self, (id(self), "x"), 0.3, step, Anim.out_back)

    def set(self, value, notify=False):
        self.value = bool(value)
        self._animate(1.0 if self.value else 0.0)
        if notify and self.command:
            self.command(self.value)


class Slider(tk.Canvas):
    def __init__(self, parent, lo, hi, value, step=1, width=250, command=None, fmt="{:g}"):
        super().__init__(parent, width=width, height=28, bg=parent.cget("bg"), highlightthickness=0,
                         bd=0, cursor="hand2")
        self.lo, self.hi, self.step, self.command, self.fmt = lo, hi, step, command, fmt
        self.w, self.track = width, width - 58
        self.value = clamp(value, lo, hi)
        self.bind("<Button-1>", self._drag)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", lambda e: self.command and self.command(self.value))
        self._draw()

    def _knob_x(self):
        return 11 + (self.value - self.lo) / (self.hi - self.lo) * (self.track - 22)

    def _draw(self):
        self.delete("all")
        x = self._knob_x()
        self.create_line(11, 14, self.track - 11, 14, fill=Theme.TRACK, width=4, capstyle="round")
        self.create_line(11, 14, x, 14, fill=Theme.ACCENT, width=4, capstyle="round")
        self.create_oval(x - 10, 5, x + 10, 25, fill=Theme.KNOB_EDGE, outline="")
        self.create_oval(x - 10, 4, x + 10, 24, fill="#ffffff", outline="")
        self.create_text(self.w - 2, 14, text=self.fmt.format(self.value), anchor="e",
                         fill=Theme.MUTED, font=Theme.font(10))

    def _drag(self, e):
        frac = clamp((e.x - 11) / (self.track - 22))
        v = self.lo + frac * (self.hi - self.lo)
        self.value = clamp(round(v / self.step) * self.step, self.lo, self.hi)
        self._draw()

    def set(self, value, notify=False):
        self.value = clamp(value, self.lo, self.hi)
        self._draw()
        if notify and self.command:
            self.command(self.value)


class Segmented(tk.Canvas):
    """Apple segmented control: grey track, white selected pill."""
    _font = None

    def __init__(self, parent, options, value, command=None, button_width=None):
        if Segmented._font is None:
            Segmented._font = tkfont.Font(family=Theme.FONT, size=9, weight="bold")
        self.options = list(options)
        self.seg_w = button_width or max(60, max(Segmented._font.measure(o) for o in self.options) + 26)
        self.w, self.h = self.seg_w * len(self.options) + 4, 30
        super().__init__(parent, width=self.w, height=self.h, bg=parent.cget("bg"), highlightthickness=0,
                         bd=0, cursor="hand2")
        self.command, self.value = command, value
        self._pos = float(self.options.index(value)) if value in self.options else 0.0
        self.bind("<Button-1>", self._click)
        self._draw()

    def _click(self, e):
        i = int(clamp((e.x - 2) // self.seg_w, 0, len(self.options) - 1))
        self.select(self.options[i], True)

    def _draw(self):
        self.delete("all")
        self.create_polygon(round_poly(0, 0, self.w, self.h, 9), smooth=True, fill=Theme.FILL, outline="")
        px = 2 + self._pos * self.seg_w
        for i, o in enumerate(self.options):
            x0 = 2 + i * self.seg_w
            if i > 0 and abs(self._pos - i) > 0.9 and abs(self._pos - (i - 1)) > 0.9:
                self.create_line(x0, 9, x0, self.h - 9, fill=Theme.FAINT)
        if self.value in self.options:
            self.create_polygon(round_poly(px, 3, px + self.seg_w, self.h - 2, 7), smooth=True,
                                fill=Theme.KNOB_EDGE, outline="")
            self.create_polygon(round_poly(px, 2, px + self.seg_w, self.h - 3, 7), smooth=True,
                                fill=Theme.SEL, outline="")
        for i, o in enumerate(self.options):
            x0 = 2 + i * self.seg_w
            self.create_text(x0 + self.seg_w / 2, self.h / 2, text=o, font=Theme.font(9, o == self.value),
                             fill=Theme.TEXT)

    def select(self, value, notify=False):
        self.value = value
        if value in self.options:
            p0, p1 = self._pos, float(self.options.index(value))

            def step(t):
                self._pos = p0 + (p1 - p0) * t
                self._draw()
            Anim.run(self, (id(self), "seg"), 0.26, step, Anim.out_quint)
        else:
            self._draw()
        if notify and self.command:
            self.command(value)


class Pill(tk.Canvas):
    """Status capsule: coloured dot + text."""
    _font = None

    def __init__(self, parent):
        super().__init__(parent, width=100, height=26, bg=parent.cget("bg"), highlightthickness=0, bd=0)
        if Pill._font is None:
            Pill._font = tkfont.Font(family=Theme.FONT, size=9)
        self._key = None

    def set(self, text, color):
        if (text, color) == self._key:
            return
        self._key = (text, color)
        w = Pill._font.measure(text) + 34
        self.configure(width=w)
        self.delete("all")
        self.create_polygon(round_poly(0, 0, w, 26, 13), smooth=True, fill=Theme.CARD,
                            outline=Theme.BORDER if Theme.name == "Light" else "")
        self.create_oval(11, 9, 19, 17, fill=color, outline="")
        self.create_text(25, 13, text=text, anchor="w", fill=Theme.TEXT, font=Theme.font(9))


class ProgressBar(tk.Canvas):
    def __init__(self, parent, width=220, height=6):
        super().__init__(parent, width=width, height=height, bg=parent.cget("bg"),
                         highlightthickness=0, bd=0)
        self.w, self.h, self._key = width, height, None
        self._shown, self._target, self._color = 0.0, 0.0, Theme.ACCENT
        self._paint(0.0, Theme.ACCENT)

    def set(self, p, color=None):
        color = color or Theme.ACCENT
        p = clamp(p)
        if abs(p - self._target) < 0.004 and color == self._color:
            return
        self._color = color
        jump = abs(p - self._shown)
        self._target = p
        if jump < 0.03 or p < self._shown - 0.3:           # tiny steps and resets: no tween
            Anim.cancel((id(self), "pb"))
            self._shown = p
            self._paint(p, color)
            return
        p0 = self._shown

        def step(t):
            self._shown = p0 + (p - p0) * t
            self._paint(self._shown, color)
        Anim.run(self, (id(self), "pb"), 0.45, step, Anim.out_cubic)

    def _paint(self, p, color):
        key = (int(clamp(p) * 200), color)
        if key == self._key:
            return
        self._key = key
        self.delete("all")
        self.create_polygon(round_poly(0, 0, self.w, self.h, self.h / 2), smooth=True, fill=Theme.TRACK, outline="")
        if p > 0.01:
            self.create_polygon(round_poly(0, 0, max(self.h, self.w * clamp(p)), self.h, self.h / 2),
                                smooth=True, fill=color, outline="")


class ScrollFrame(tk.Frame):
    def __init__(self, parent, bg=None):
        bg = bg or Theme.BG
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview, style="Slim.Vertical.TScrollbar")
        self.canvas.configure(yscrollcommand=self.sb.set)
        self.sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.bind_all("<MouseWheel>", self._wheel, add="+")

    def _wheel(self, e):
        try:
            x, y = self.winfo_pointerxy()
            w = self.winfo_toplevel().winfo_containing(x, y)
        except (tk.TclError, KeyError):
            return
        while w is not None:
            if w is self:
                self.canvas.yview_scroll(int(-e.delta / 120), "units")
                return
            w = getattr(w, "master", None)


# --------------------------------------------------------------------- icons
class HandIcons:
    """Hand-pose pictures drawn with the same hand model used by the tests."""
    POSES = {"OPEN": ((1, 1, 1, 1), "out"), "FIST": ((0, 0, 0, 0), "tuck"),
             "POINT": ((1, 0, 0, 0), "tuck"), "PEACE": ((1, 1, 0, 0), "tuck"),
             "THREE": ((1, 1, 1, 0), "tuck"), "ROCK": ((1, 0, 0, 1), "tuck"),
             "PINCH": ((1, 1, 1, 1), "pinch"), "THUMBS_UP": ((0, 0, 0, 0), "up"),
             "THUMBS_DOWN": ((0, 0, 0, 0), "down")}
    _cache = {}

    @classmethod
    def _hand(cls, d, fingers, thumb, cx, cy, scale, size, color):
        P = synth_landmarks(fingers, thumb, cx, cy, scale) * size
        for a, b in CONNECTIONS:
            d.line([tuple(P[a]), tuple(P[b])], fill=color, width=max(4, size // 22))
        r = max(4, size // 30)
        for x, y in P:
            d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    @staticmethod
    def _arrow(d, x0, y0, x1, y1, color, w):
        d.line([(x0, y0), (x1, y1)], fill=color, width=w)
        ang = math.atan2(y1 - y0, x1 - x0)
        h = w * 3
        d.polygon([(x1, y1), (x1 - h * math.cos(ang - 0.5), y1 - h * math.sin(ang - 0.5)),
                   (x1 - h * math.cos(ang + 0.5), y1 - h * math.sin(ang + 0.5))], fill=color)

    @classmethod
    def get(cls, name, size=56, color=None):
        color = color or hex_rgb(Theme.ACCENT) + (255,)
        key = (name, size, color, Theme.name)
        if key in cls._cache:
            return cls._cache[key]
        S = size * 3
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((0, 0, S - 1, S - 1), radius=S // 4, fill=hex_rgb(Theme.CARD_HI) + (255,))
        if name in cls.POSES:
            f, t = cls.POSES[name]
            cls._hand(d, f, t, 0.53, 0.57, 0.31, S, color)
        elif name == "BOTH_OPEN":
            cls._hand(d, (1, 1, 1, 1), "out", 0.27, 0.62, 0.17, S, color)
            cls._hand(d, (1, 1, 1, 1), "out", 0.73, 0.62, 0.17, S, color)
        elif name.startswith("SWIPE"):
            cls._hand(d, (1, 1, 1, 1), "out", 0.5, 0.58, 0.23, S, color)
            m, w = S * 0.12, max(6, S // 14)
            end = {"SWIPE_LEFT": (S - m, S * 0.9, m, S * 0.9), "SWIPE_RIGHT": (m, S * 0.9, S - m, S * 0.9),
                   "SWIPE_UP": (S * 0.9, S - m, S * 0.9, m), "SWIPE_DOWN": (S * 0.9, m, S * 0.9, S - m)}[name]
            cls._arrow(d, *end, hex_rgb(Theme.AMBER) + (255,), w)
        photo = ImageTk.PhotoImage(img.resize((size, size), Image.LANCZOS))
        cls._cache[key] = photo
        return photo


class Glyphs:
    """Small line icons (sidebar + mode tiles), drawn at 4x and shrunk for smooth edges."""
    _cache = {}

    @classmethod
    def get(cls, name, size=20, color="#000000", bg=None, radius=0.24):
        key = (name, size, color, bg)
        if key in cls._cache:
            return cls._cache[key]
        S = size * 4
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        if bg:
            d.rounded_rectangle((0, 0, S - 1, S - 1), radius=int(S * radius), fill=hex_rgb(bg) + (255,))
        c = hex_rgb(color) + (255,)
        lw = max(4, S // 12)
        m = S * (0.24 if bg else 0.12)
        a, b = m, S - m
        mid = S / 2
        if name == "dashboard":
            g = (b - a) * 0.12
            h = (b - a - g) / 2
            for i in range(2):
                for j in range(2):
                    x0, y0 = a + i * (h + g), a + j * (h + g)
                    d.rounded_rectangle((x0, y0, x0 + h, y0 + h), radius=int(h * 0.3), outline=c, width=lw)
        elif name == "gestures":
            img2 = Image.new("RGBA", (S, S), (0, 0, 0, 0))
            HandIcons._hand(ImageDraw.Draw(img2), (1, 1, 1, 1), "out", 0.54, 0.6 if not bg else 0.62,
                            0.36 if not bg else 0.27, S, c)
            img.alpha_composite(img2)
        elif name in ("study", "timer"):
            d.ellipse((a, a + S * 0.04, b, b + S * 0.04), outline=c, width=lw)
            d.line([(mid, mid + S * 0.04), (mid, a + S * 0.2)], fill=c, width=lw)
            d.line([(mid, mid + S * 0.04), (mid + S * 0.14, mid + S * 0.12)], fill=c, width=lw)
            d.line([(mid - S * 0.08, a - S * 0.04), (mid + S * 0.08, a - S * 0.04)], fill=c, width=lw)
        elif name == "settings":
            r1, r2 = (b - a) / 2, (b - a) * 0.36
            for k in range(8):
                ang = k * math.pi / 4
                x, y = mid + math.cos(ang) * r1 * 0.92, mid + math.sin(ang) * r1 * 0.92
                d.ellipse((x - lw * 1.1, y - lw * 1.1, x + lw * 1.1, y + lw * 1.1), fill=c)
            d.ellipse((mid - r1 * 0.8, mid - r1 * 0.8, mid + r1 * 0.8, mid + r1 * 0.8), outline=c, width=lw)
            d.ellipse((mid - r2 * 0.45, mid - r2 * 0.45, mid + r2 * 0.45, mid + r2 * 0.45), outline=c, width=lw)
        elif name == "home":
            w = (b - a) * 0.18
            d.rounded_rectangle((mid - w * 1.9, a, mid - w * 0.7, b), radius=int(w * 0.4), fill=c)
            d.rounded_rectangle((mid + w * 0.7, a, mid + w * 1.9, b), radius=int(w * 0.4), fill=c)
        elif name == "meeting":
            d.rounded_rectangle((a, a + S * 0.1, mid + S * 0.1, b - S * 0.1), radius=int(S * 0.08), fill=c)
            d.polygon([(mid + S * 0.14, mid), (b, a + S * 0.12), (b, b - S * 0.12)], fill=c)
        elif name == "reading":
            d.rounded_rectangle((a, a + S * 0.04, mid - S * 0.02, b - S * 0.04), radius=int(S * 0.05),
                                outline=c, width=lw)
            d.rounded_rectangle((mid + S * 0.02, a + S * 0.04, b, b - S * 0.04), radius=int(S * 0.05),
                                outline=c, width=lw)
        elif name == "presenter":
            pts = [(b - S * 0.04, a + S * 0.14), (a + S * 0.2, b - S * 0.02), (a, b), (a + S * 0.02, b - S * 0.2),
                   (b - S * 0.18, a)]
            d.polygon(pts, fill=c)
        elif name == "access":
            d.polygon([(a + S * 0.06, a), (a + S * 0.06, b - S * 0.06), (a + S * 0.22, b - S * 0.2),
                       (a + S * 0.34, b + S * 0.02), (a + S * 0.44, b - S * 0.04), (a + S * 0.32, b - S * 0.26),
                       (b - S * 0.06, b - S * 0.26)], fill=c)
        elif name == "viewer":
            r = (b - a) / 2
            hexa = [(mid + r * math.cos(math.pi / 6 + k * math.pi / 3), mid + r * math.sin(math.pi / 6 + k * math.pi / 3))
                    for k in range(6)]
            d.polygon(hexa, outline=c, width=lw)
            d.line([(mid, mid), hexa[1]], fill=c, width=lw)
            d.line([(mid, mid), hexa[3]], fill=c, width=lw)
            d.line([(mid, mid), hexa[5]], fill=c, width=lw)
        elif name == "browser":
            d.ellipse((a, a, b, b), outline=c, width=lw)
            d.ellipse((mid - (b - a) * 0.2, a, mid + (b - a) * 0.2, b), outline=c, width=lw)
            d.line([(a, mid), (b, mid)], fill=c, width=lw)
        elif name == "media":
            d.polygon([(a + S * 0.1, a), (b, mid), (a + S * 0.1, b)], fill=c)
        elif name == "activity":
            w3 = (b - a) / 5
            for k, hgt in enumerate((0.45, 0.75, 1.0)):
                x0 = a + k * w3 * 2
                d.rounded_rectangle((x0, b - (b - a) * hgt, x0 + w3, b), radius=int(w3 * 0.4), fill=c)
        elif name == "shortcuts":
            d.polygon([(mid + S * 0.1, a), (a + S * 0.1, mid + S * 0.06), (mid, mid + S * 0.06),
                       (mid - S * 0.1, b), (b - S * 0.1, mid - S * 0.06), (mid, mid - S * 0.06)], fill=c)
        elif name == "tools":
            d.rounded_rectangle((a + S * 0.06, a, b - S * 0.06, b), radius=int(S * 0.08), outline=c, width=lw)
            for k in range(3):
                y = a + (b - a) * (0.32 + 0.2 * k)
                d.line([(a + S * 0.18, y), (b - S * 0.18, y)], fill=c, width=lw)
        elif name == "learn":
            pts = []
            for k in range(10):
                rr = (b - a) / 2 * (1.0 if k % 2 == 0 else 0.45)
                ang = -math.pi / 2 + k * math.pi / 5
                pts.append((mid + rr * math.cos(ang), mid + S * 0.03 + rr * math.sin(ang)))
            d.polygon(pts, fill=c)
        elif name == "test":
            for k, rr in enumerate((0.5, 0.33, 0.16)):
                r0 = (b - a) * rr
                if k < 2:
                    d.ellipse((mid - r0, mid - r0, mid + r0, mid + r0), outline=c, width=lw)
                else:
                    d.ellipse((mid - r0, mid - r0, mid + r0, mid + r0), fill=c)
        elif name == "calibrate":
            for k, pos in enumerate((0.3, 0.7, 0.45)):
                y = a + (b - a) * (0.18 + 0.32 * k)
                d.line([(a, y), (b, y)], fill=c, width=lw)
                x = a + (b - a) * pos
                r0 = lw * 1.9
                d.ellipse((x - r0, y - r0, x + r0, y + r0), fill=c)
        elif name == "search":
            r0 = (b - a) * 0.34
            cx0, cy0 = a + r0 + lw / 2, a + r0 + lw / 2
            d.ellipse((cx0 - r0, cy0 - r0, cx0 + r0, cy0 + r0), outline=c, width=lw)
            d.line([(cx0 + r0 * 0.7, cy0 + r0 * 0.7), (b, b)], fill=c, width=int(lw * 1.3))
        photo = ImageTk.PhotoImage(img.resize((size, size), Image.LANCZOS))
        cls._cache[key] = photo
        return photo


def make_app_icon(size=64):
    S = size * 4
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    grad = Image.new("RGBA", (1, S))
    top, bot = hex_rgb("#4facfe"), hex_rgb("#0062e0")
    for y in range(S):
        t = y / (S - 1)
        grad.putpixel((0, y), tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3)) + (255,))
    grad = grad.resize((S, S))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, S - 1, S - 1), radius=int(S * 0.23), fill=255)
    img.paste(grad, (0, 0), mask)
    d = ImageDraw.Draw(img)
    HandIcons._hand(d, (1, 0, 0, 0), "out", 0.5, 0.58, 0.32, S, (255, 255, 255, 255))
    return ImageTk.PhotoImage(img.resize((size, size), Image.LANCZOS))


MODE_GLYPH = {"home": "home", "meeting": "meeting", "study": "study", "reading": "reading",
              "presenter": "presenter", "access": "access", "viewer": "viewer", "browser": "browser",
              "media": "media"}


class ModeTile(tk.Canvas):
    """App-style tile: coloured icon, name, one-line description, check when active."""
    _font = None

    def __init__(self, parent, mode_cls, command, height=60):
        super().__init__(parent, height=height, width=200, bg=parent.cget("bg"), highlightthickness=0,
                         bd=0, cursor="hand2")
        self.m, self.command, self.h, self.w = mode_cls, command, height, 200
        self.active = self._hover = False
        self._h = 0.0
        self.icon = Glyphs.get(MODE_GLYPH.get(mode_cls.key, "home"), 34, "#ffffff", mode_cls.color)
        self.bind("<Configure>", self._resize)
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: self._set_hover(False))
        self.bind("<ButtonRelease-1>", lambda e: self.command())
        self._draw()

    def _resize(self, e):
        if e.width > 20 and e.width != self.w:
            self.w = e.width
            self._draw()

    def _set_hover(self, v):
        self._hover = v
        h0, h1 = self._h, 1.0 if v else 0.0
        Anim.run(self, (id(self), "h"), 0.16 if v else 0.3,
                 lambda t: (setattr(self, "_h", h0 + (h1 - h0) * t), self._draw()))

    def set_active(self, v):
        if v != self.active:
            self.active = v
            if v:                                         # a little "pop" when a mode becomes active
                Anim.run(self, (id(self), "pop"), 0.42, lambda t: self._draw(t), Anim.out_back)
            else:
                self._draw()

    @classmethod
    def _fit(cls, text, width):
        if cls._font is None:
            cls._font = tkfont.Font(family=Theme.FONT, size=9)
        if cls._font.measure(text) <= width:
            return text
        while text and cls._font.measure(text + "...") > width:
            text = text[:-1]
        return text.rstrip() + "..."

    def _draw(self, pop=1.0):
        self.delete("all")
        m, w, h = self.m, self.w, self.h
        fill = blend(self.cget("bg"), Theme.CARD_HI, 1.0 if self.active else self._h)
        self.create_polygon(round_poly(1, 1, w - 1, h - 1, 14), smooth=True, fill=fill,
                            outline=Theme.ACCENT if self.active else "", width=2)
        self.create_image(10 + 3 * self._h * (not self.active), h / 2, image=self.icon, anchor="w")
        self.create_text(52, h / 2 - 9, text=m.title.split(" ")[0].title(), anchor="w", fill=Theme.TEXT,
                         font=Theme.display(11, True))
        self.create_text(52, h / 2 + 10, text=self._fit(m.tagline, w - (84 if self.active else 60)),
                         anchor="w", fill=Theme.MUTED, font=Theme.font(9))
        if self.active:
            cx, cy, r = w - 22, h / 2, 9 * max(0.05, pop)
            self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=Theme.ACCENT, outline="")
            self.create_line(cx - 4, cy, cx - 1, cy + 3, cx + 4, cy - 3, fill="#ffffff", width=2,
                             capstyle="round", joinstyle="round")


class PreviewView(tk.Canvas):
    """Camera preview with rounded corners and clear empty states."""
    W, H = 400, 300

    def __init__(self, parent):
        super().__init__(parent, width=self.W, height=self.H, bg=Theme.PREVIEW_BG, highlightthickness=0, bd=0)
        self.photo = ImageTk.PhotoImage(Image.new("RGB", (self.W, self.H), hex_rgb(Theme.PREVIEW_BG)))
        self.img = self.create_image(0, 0, image=self.photo, anchor="nw", state="hidden")
        cx, cy = self.W / 2, self.H / 2 - 22
        self.icon = [self.create_oval(cx - 22, cy - 22, cx + 22, cy + 22, outline="#0a84ff", width=3),
                     self.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, fill="#0a84ff", outline="")]
        self.title = self.create_text(cx, cy + 48, text="", fill="#f5f5f7", font=Theme.font(12, True))
        self.sub = self.create_text(cx, cy + 72, text="", fill="#98989d", font=Theme.font(9),
                                    width=self.W - 60, justify="center")
        r = 14
        bg = parent.cget("bg")
        for x, y, sx, sy in ((0, 0, 1, 1), (self.W, 0, -1, 1), (0, self.H, 1, -1), (self.W, self.H, -1, -1)):
            pts = [x, y]
            for i in range(9):
                a = math.pi / 2 * i / 8
                pts += [x + sx * (r - r * math.sin(a)), y + sy * (r - r * math.cos(a))]
            self.create_polygon(pts, fill=bg, outline="")
        self._mode = None

    def show_frame(self, rgb):
        if rgb.shape[1] != self.W or rgb.shape[0] != self.H:
            rgb = cv2.resize(rgb, (self.W, self.H))
        self.photo.paste(Image.fromarray(rgb))
        if self._mode != "frame":
            self._mode = "frame"
            self.itemconfigure(self.img, state="normal")
            for i in self.icon + [self.title, self.sub]:
                self.itemconfigure(i, state="hidden")

    def show_message(self, title, sub="", color="#0a84ff"):
        key = ("msg", title, sub, color)
        if self._mode == key:
            return
        self._mode = key
        self.itemconfigure(self.img, state="hidden")
        for i in self.icon + [self.title, self.sub]:
            self.itemconfigure(i, state="normal")
        self.itemconfigure(self.icon[0], outline=color)
        self.itemconfigure(self.icon[1], fill=color)
        self.itemconfigure(self.title, text=title)
        self.itemconfigure(self.sub, text=sub)


def describe_action(action):
    """Plain-English text for an action (dashboard and gestures page)."""
    if isinstance(action, BuiltinAction):
        return BUILTIN_HELP.get(action.name, action.describe())
    return action.describe()


def page_header(parent, title, subtitle=""):
    head = tk.Frame(parent, bg=Theme.BG)
    head.pack(fill="x", padx=32, pady=(26, 14))
    left = tk.Frame(head, bg=Theme.BG)
    left.pack(side="left")
    tk.Label(left, text=title, font=Theme.title(28), fg=Theme.TEXT, bg=Theme.BG, bd=0).pack(anchor="w")
    if subtitle:
        make_label(left, subtitle, 10, color=Theme.MUTED, bg=Theme.BG).pack(anchor="w", pady=(2, 0))
    return head


def section_label(parent, text):
    make_label(parent, text.upper(), 9, color=Theme.MUTED, bg=parent.cget("bg")).pack(anchor="w", padx=6, pady=(14, 6))


def separator(parent, indent=0):
    tk.Frame(parent, bg=Theme.BORDER, height=1).pack(fill="x", padx=(indent, 0))


# =====================================================================
#                               PAGES
# =====================================================================
class Page(tk.Frame):
    title = ""

    def __init__(self, parent, app):
        super().__init__(parent, bg=Theme.BG)
        self.app = app

    def on_show(self):
        pass

    def refresh(self, vision, f, status):
        pass


class DashboardPage(Page):
    title = "Dashboard"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        head = page_header(self, "Dashboard", "Control your computer with small, relaxed hand gestures")
        left = head.winfo_children()[0]
        self.hello, self.hello_sub = left.winfo_children()[0], left.winfo_children()[1]
        pills = tk.Frame(head, bg=Theme.BG)
        pills.pack(side="right", anchor="n", pady=8)
        self.p_cam, self.p_hand, self.p_face, self.p_fps = Pill(pills), Pill(pills), Pill(pills), Pill(pills)
        for p in (self.p_cam, self.p_hand, self.p_face, self.p_fps):
            p.pack(side="left", padx=3)

        body = tk.Frame(self, bg=Theme.BG)
        body.pack(fill="both", expand=True, padx=28, pady=(0, 24))
        body.columnconfigure(1, weight=1)
        left = tk.Frame(body, bg=Theme.BG)
        left.grid(row=0, column=0, sticky="n", padx=(0, 16))
        right = tk.Frame(body, bg=Theme.BG)
        right.grid(row=0, column=1, sticky="nwe")

        cam = Card(left, pad=14)
        cam.pack(fill="x")
        self.preview = PreviewView(cam.body)
        self.preview.pack()
        row = tk.Frame(cam.body, bg=Theme.CARD)
        row.pack(fill="x", pady=(14, 0))
        self._blank_icon = tk.PhotoImage(width=1, height=1)
        self.icon = tk.Label(row, bg=Theme.CARD, bd=0, image=self._blank_icon, width=52, height=52)
        self.icon.pack(side="left")
        col = tk.Frame(row, bg=Theme.CARD)
        col.pack(side="left", fill="x", expand=True, padx=12)
        self.g_name = tk.Label(col, text="No hand", font=Theme.title(15), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
        self.g_name.pack(anchor="w")
        self.g_hint = make_label(col, "Show your hand to the camera", 9, color=Theme.MUTED,
                                 wraplength=300, justify="left", anchor="w")
        self.g_hint.pack(anchor="w", fill="x")
        self.hold = ProgressBar(col, width=300)
        self.hold.pack(anchor="w", pady=(8, 0))

        qa = tk.Frame(left, bg=Theme.BG)
        qa.pack(fill="x", pady=(16, 0))
        for i, (text, cmd, style) in enumerate((("Search   Ctrl K", app.open_palette, "primary"),
                                                ("App Launcher", app.open_launcher, "ghost"),
                                                ("Compact View", lambda: (app.ui.show_widget(), app.root.iconify()),
                                                 "ghost"))):
            qa.columnconfigure(i, weight=1, uniform="qa")
            FlatButton(qa, text, cmd, style=style, width=120, height=36).grid(
                row=0, column=i, sticky="we", padx=(0 if i == 0 else 8, 0))
        make_label(left, "Tip: show both hands open and hold still to open the mode switcher from anywhere.",
                   9, color=Theme.MUTED, bg=Theme.BG, wraplength=420, justify="left").pack(anchor="w", pady=(12, 0))

        mode = Card(right, pad=20)
        mode.pack(fill="x")
        mb = mode.body
        top = tk.Frame(mb, bg=Theme.CARD)
        top.pack(fill="x")
        self.m_icon = tk.Label(top, bg=Theme.CARD, bd=0)
        self.m_icon.pack(side="left")
        tcol = tk.Frame(top, bg=Theme.CARD)
        tcol.pack(side="left", padx=12)
        make_label(tcol, "Current mode", 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
        self.m_title = tk.Label(tcol, text="Home", font=Theme.title(20), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
        self.m_title.pack(anchor="w")
        self.m_list = tk.Frame(mb, bg=Theme.CARD)
        self.m_list.pack(fill="x", pady=(12, 0))
        self.m_desc = self.m_list                       # kept for compatibility
        self.m_status = make_label(mb, "", 9, True, color=Theme.MUTED, bg=Theme.CARD, anchor="w", justify="left")
        self.m_status.pack(anchor="w", fill="x", pady=(10, 0))

        modes = Card(right, pad=12)
        modes.pack(fill="x", pady=(16, 0))
        mo = modes.body
        self.mode_btns = {}
        for i, cls in enumerate(MODE_CLASSES):
            b = ModeTile(mo, cls, lambda k=cls.key: self.app.set_mode(k))
            b.grid(row=i // 3, column=i % 3, padx=2, pady=3, sticky="we")
            self.mode_btns[cls.key] = b
        for col in range(3):
            mo.columnconfigure(col, weight=1, uniform="m")

        self._last = {}
        self._n = 0

    def _cfg(self, widget, key, **kw):
        val = tuple(sorted(kw.items()))
        if self._last.get(key) != val:
            self._last[key] = val
            widget.configure(**kw)

    @staticmethod
    def _friendly(status, m):
        """'ACCESS   scrolling - move ...' -> 'Scrolling - move ...'"""
        word = m.title.split(" ")[0]
        text = status.strip()
        if text.upper().startswith(word):
            text = text[len(word):].lstrip(" -")
        text = " ".join(text.split())
        return text[:1].upper() + text[1:] if text else ""

    def _set_mode_list(self, m):
        for w in self.m_list.winfo_children():
            w.destroy()
        parts = [p.strip() for p in m.description.split(" | ")]
        for k in range(2):
            self.m_list.columnconfigure(k, weight=1, uniform="ml")
        for i, part in enumerate(parts):
            r = tk.Frame(self.m_list, bg=Theme.CARD)
            r.grid(row=i // 2, column=i % 2, sticky="nw", pady=2, padx=(0, 8))
            dot = tk.Canvas(r, width=14, height=16, bg=Theme.CARD, highlightthickness=0)
            dot.create_oval(3, 5, 9, 11, fill=m.color, outline="")
            dot.pack(side="left", anchor="n")
            make_label(r, part, 9, bg=Theme.CARD, anchor="w", justify="left",
                       wraplength=210).pack(side="left", fill="x")

    def on_show(self):
        h = datetime.datetime.now().hour
        part = "morning" if 5 <= h < 12 else "afternoon" if h < 17 else "evening" if h < 22 else "night"
        name = (os.environ.get("USERNAME") or os.environ.get("USER") or "").strip()
        name = name.split(".")[0].split("_")[0].title() if name and name.lower() not in ("user", "admin", "root") else ""
        self.hello.configure(text=f"Good {part}, {name}" if name else f"Good {part}")
        self.hello_sub.configure(text=datetime.datetime.now().strftime("%A, %d %B")
                                 + "  ·  control your computer with small, relaxed hand gestures")

    def refresh(self, vision, f, status):
        app = self.app
        self._n += 1
        s = app.tracker.status
        bright = getattr(app.tracker, "brightness", 128.0)
        if app.settings.paused:
            self.p_cam.set("Paused", Theme.FAINT)
        elif (s.startswith("camera OK") or s == "fake") and bright < 40:
            self.p_cam.set("Low light", Theme.AMBER)
        elif s.startswith("camera OK") or s == "fake":
            self.p_cam.set("Camera on", Theme.GREEN)
        elif "starting" in s or "download" in s:
            self.p_cam.set("Starting", Theme.AMBER)
        else:
            self.p_cam.set("No camera", Theme.RED)
        n = len(f.hands)
        self.p_hand.set(f"{n} hand" + ("" if n == 1 else "s"), Theme.GREEN if n else Theme.FAINT)
        face_active = getattr(vision, "face_active", True) if vision is not None else False
        if not f.face_enabled:
            self.p_face.set("Face check off", Theme.FAINT)
        elif not face_active:
            self.p_face.set("Face check idle", Theme.FAINT)
        else:
            self.p_face.set("Face found" if f.face else "No face", Theme.GREEN if f.face else Theme.AMBER)
        if getattr(app.tracker, "idle", False) and not app.settings.paused:
            self.p_fps.set("Power saver", Theme.FAINT)
        else:
            self.p_fps.set(f"{app.fps:.0f} fps", Theme.GREEN if app.fps >= 20 else Theme.AMBER)

        label = f.label
        if label == "NONE":
            name = "No hand"
        elif label == "-":
            name = "Relaxed hand"
        else:
            name = label.replace("_", " ").title()
        self._cfg(self.g_name, "gname", text=name)
        m = app.mode
        h = f.primary
        if label == "NONE":
            hint = "Show your hand to the camera"
        elif h is not None and (h.cx < 0.08 or h.cx > 0.92 or h.cy < 0.08 or h.cy > 0.94):
            hint = "Move your hand a little toward the middle of the camera view"
        elif label in m.reserved:
            hint = "Used for " + m.reserved[label] + " in this mode"
        else:
            mapped = app.gmap.lookup(m.profile, label) if label != "-" else None
            if mapped is not None and not isinstance(mapped, NoAction):
                hint = "Hold still to " + describe_action(mapped)
            else:
                hint = "Nothing assigned to this gesture here"
        self._cfg(self.g_hint, "ghint", text=hint)
        self.hold.set(f.hold[1] if f.hold else 0.0, Theme.GREEN)
        if self._last.get("icon") != label:
            self._last["icon"] = label
            icon = HandIcons.get(label, 52) if label in HandIcons.POSES else self._blank_icon
            self.icon.configure(image=icon)
            self.icon.image = icon

        if self._last.get("mode") != m.key:
            self._last["mode"] = m.key
            self.m_title.configure(text=m.title.split(" ")[0].title())
            ic = Glyphs.get(MODE_GLYPH.get(m.key, "home"), 44, "#ffffff", m.color)
            self.m_icon.configure(image=ic)
            self.m_icon.image = ic
            self._set_mode_list(m)
        self._cfg(self.m_status, "ms", text=self._friendly(status, m))
        for key, b in self.mode_btns.items():
            b.set_active(key == m.key)

        pv = self.preview
        if app.settings.paused:
            pv.show_message("Gestures paused", "The camera is off. Switch gestures on in the sidebar.", "#8e8e93")
        elif not app.settings.show_preview:
            pv.show_message("Preview hidden", "Tracking still runs. Turn the preview on in Settings.", "#8e8e93")
        elif vision is not None and vision.preview is not None:
            if vision.seq != self._last.get("pseq"):
                self._last["pseq"] = vision.seq
                pv.show_frame(cv2.cvtColor(vision.preview, cv2.COLOR_BGR2RGB))
        elif s.startswith("camera OK") or s == "fake":
            pv.show_message("Waiting for the camera", "", "#0a84ff")
        elif "starting" in s or "download" in s or s == "paused":
            pv.show_message("Starting camera...", "This takes a second or two.", "#0a84ff")
        else:
            pv.show_message("Camera not available", s, "#ff453a")


class ActionSuggestions:
    LIST = (["act:" + n for n in BUILTIN_HELP] +
            ["key:ctrl+c", "key:ctrl+v", "key:ctrl+z", "key:alt+tab", "key:win+d",
             "run:notepad", "run:calc", "url:https://www.google.com", "none"])
    EXTRA = [("key:ctrl+c", "Copy  (Ctrl+C)"), ("key:ctrl+v", "Paste  (Ctrl+V)"), ("key:ctrl+z", "Undo  (Ctrl+Z)"),
             ("key:ctrl+s", "Save  (Ctrl+S)"), ("key:alt+tab", "Switch window  (Alt+Tab)"),
             ("key:win+d", "Show the desktop  (Win+D)"), ("run:notepad", "Open Notepad"),
             ("run:calc", "Open Calculator"), ("url:https://www.google.com", "Open Google")]
    _labels = None

    @classmethod
    def _build(cls):
        pairs = []
        for name, text in BUILTIN_HELP.items():
            if name != "none":
                pairs.append(("act:" + name, text[:1].upper() + text[1:]))
        pairs += cls.EXTRA + [("none", "Do nothing")]
        cls._labels, cls._codes, seen = {}, {}, set()
        for code, label in pairs:
            if label in seen:
                label = f"{label}  ({code.split(':', 1)[-1]})"
            seen.add(label)
            cls._labels[code] = label
            cls._codes[label.lower()] = code

    @classmethod
    def labels(cls):
        if cls._labels is None:
            cls._build()
        return list(cls._labels.values())

    @classmethod
    def label(cls, code):
        """Plain-English name for an action code (unknown or custom codes are shown as typed)."""
        if cls._labels is None:
            cls._build()
        c = (code or "").strip()
        key = c.lower()
        if key and ":" not in key and "act:" + key in cls._labels:
            key = "act:" + key
        return cls._labels.get(key, c)

    @classmethod
    def code(cls, text):
        """Action code for a plain-English name; anything typed by hand is kept as it is."""
        if cls._labels is None:
            cls._build()
        t = (text or "").strip()
        return cls._codes.get(t.lower(), t)


class GesturesPage(Page):
    title = "Gestures"
    GLOBAL_GUIDE = ("Global actions apply in every mode unless that mode sets its own. "
                    "Both hands open always opens the mode switcher.")

    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Gestures", "What each gesture does in each mode. Change any action, then save.")
        names = [p.title() for p in app.gmap.profiles]
        self.profile = "meeting" if "meeting" in app.gmap.profiles else app.gmap.profiles[0]
        bar = tk.Frame(self, bg=Theme.BG)
        bar.pack(fill="x", padx=32)
        self.seg = Segmented(bar, names, self.profile.title(), self._pick, button_width=92)
        self.seg.pack(side="left")
        self.guide = make_label(self, "", 10, color=Theme.MUTED, wraplength=860, justify="left", anchor="w")
        self.guide.pack(anchor="w", fill="x", padx=34, pady=(12, 6))
        self.scroll = ScrollFrame(self)
        self.scroll.pack(fill="both", expand=True, padx=(32, 16))
        foot = tk.Frame(self, bg=Theme.BG)
        foot.pack(fill="x", padx=32, pady=14)
        FlatButton(foot, "Save Changes", self.save, "primary", width=140).pack(side="left")
        FlatButton(foot, "Restore Defaults", self.reset, "ghost", width=160).pack(side="left", padx=10)
        self.msg = make_label(foot, "", 10, True, bg=Theme.BG)
        self.msg.pack(side="left", padx=10)
        self.vars, self.descs = {}, {}
        self._build()

    def _mode_for(self, profile):
        for m in self.app.modes.values():
            if m.profile == profile and m.key != "home":
                return m
        return None

    def _reserved(self):
        m = self._mode_for(self.profile)
        res = dict(m.reserved) if m else {}
        res["BOTH_OPEN"] = "opening the mode switcher (always)"
        return res

    def _pick(self, name):
        self.profile = name.lower()
        if self.seg.value != name:
            self.seg.select(name)
        self._build()

    def _hold_text(self, ev):
        if ev.startswith("SWIPE"):
            return "Quick movement with an open hand"
        if ev == "BOTH_OPEN":
            return f"Hold still {GestureEngine.BOTH_HOLD * self.app.settings.hold_scale:.1f} s"
        return f"Hold still {GestureEngine.HOLD.get(ev, 0.7) * self.app.settings.hold_scale:.1f} s"

    def _build(self):
        for w in self.scroll.body.winfo_children():
            w.destroy()
        self.vars.clear()
        self.descs.clear()
        m = self._mode_for(self.profile)
        self.guide.configure(text=((m.title.title() + ": " + m.description.replace(" | ", "  ·  "))
                              if m else self.GLOBAL_GUIDE) + "\nPick an action from the list, or type your own, "
                             "e.g.  key:ctrl+shift+t   run:notepad   url:youtube.com   type:Hello")
        reserved = self._reserved()
        card = Card(self.scroll.body, pad=6)
        card.pack(fill="x", padx=(0, 10), pady=(0, 10))
        for i, ev in enumerate(GestureMap.EVENTS):
            if i:
                separator(card.body, indent=72)
            row = tk.Frame(card.body, bg=Theme.CARD)
            row.pack(fill="x", padx=8, pady=6)
            tk.Label(row, image=HandIcons.get(ev, 48), bg=Theme.CARD, bd=0).pack(side="left", padx=(4, 14))
            info = tk.Frame(row, bg=Theme.CARD)
            info.pack(side="left")
            make_label(info, ev.replace("_", " ").title(), 11, True, bg=Theme.CARD).pack(anchor="w")
            make_label(info, "Works while you hold the pose" if ev in reserved else self._hold_text(ev), 9,
                       color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
            right = tk.Frame(row, bg=Theme.CARD)
            right.pack(side="right", fill="x", expand=True, padx=8)
            if ev in reserved:
                make_label(right, "Built in", 10, True, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="e")
                make_label(right, "Used for " + reserved[ev], 9, color=Theme.FAINT,
                           bg=Theme.CARD).pack(anchor="e", pady=(2, 0))
                continue
            var = tk.StringVar(value=ActionSuggestions.label(self.app.gmap.get_text(self.profile, ev)))
            cb = ttk.Combobox(right, textvariable=var, values=ActionSuggestions.labels(), width=38,
                              height=16, style="Apple.TCombobox")
            cb.pack(anchor="e")
            desc = make_label(right, "", 9, color=Theme.MUTED, bg=Theme.CARD)
            desc.pack(anchor="e", pady=(2, 0))
            self.vars[ev], self.descs[ev] = var, desc
            var.trace_add("write", lambda *a, e=ev: self._describe(e))
            self._describe(ev)

    def _describe(self, ev):
        shown = self.vars[ev].get().strip()
        text = ActionSuggestions.code(shown)
        d = self.descs[ev]
        try:
            action = ActionFactory.parse(text)
        except ValueError as e:
            d.configure(text=f"Invalid: {e}", fg=Theme.RED)
            return
        if not text:
            inherited = self.app.gmap.get_text("global", ev) if self.profile != "global" else ""
            d.configure(text=("Same as everywhere: " + ActionSuggestions.label(inherited)) if inherited
                        else "Not assigned", fg=Theme.FAINT)
            return
        if text != shown:                    # picked from the list: the name already says it all
            msg, color = "", Theme.MUTED
        else:
            msg, color = "Custom: " + describe_action(action), Theme.MUTED
        if ev == "ROCK" and self.profile != "global" and text.lower() not in ("act:mode_switcher", "mode_switcher"):
            msg = (msg + "  " if msg else "") + "(replaces the switcher here - both hands open still works)"
            color = Theme.AMBER
        d.configure(text=msg, fg=color)

    def save(self):
        gm = self.app.gmap
        try:
            for ev, var in self.vars.items():
                gm.set_text(self.profile, ev, ActionSuggestions.code(var.get()))
        except ValueError as e:
            self.msg.configure(text=f"Not saved: {e}", fg=Theme.RED)
            return False
        gm.save()
        self.msg.configure(text="Saved", fg=Theme.GREEN)
        return True

    def reset(self):
        self.app.gmap.reset()
        self.app.gmap.save()
        self._build()
        self.msg.configure(text="Defaults restored", fg=Theme.GREEN)

    def on_show(self):
        self.msg.configure(text="")
        self._build()


class StudyPage(Page):
    title = "Study"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Study", "Pomodoro focus timer with break and posture reminders")
        body = tk.Frame(self, bg=Theme.BG)
        body.pack(fill="both", expand=True, padx=32, pady=(0, 24))
        body.columnconfigure(1, weight=1)

        left = Card(body, pad=20)
        left.grid(row=0, column=0, sticky="n", padx=(0, 20))
        lb = left.body
        self.ring = tk.Canvas(lb, width=290, height=290, bg=Theme.CARD, highlightthickness=0)
        self.ring.pack()
        btns = tk.Frame(lb, bg=Theme.CARD)
        btns.pack(pady=(12, 0))
        self.b_toggle = FlatButton(btns, "Start", lambda: app.run_builtin("pomodoro_toggle"), "primary", width=86)
        self.b_toggle.pack(side="left", padx=3)
        for text, act in (("Skip", "pomodoro_skip"), ("Reset", "pomodoro_reset"), ("Break", "break_now")):
            FlatButton(btns, text, lambda a=act: app.run_builtin(a), "ghost", width=68).pack(side="left", padx=3)

        right = Card(body, pad=20)
        right.grid(row=0, column=1, sticky="nwe")
        rb = right.body
        make_label(rb, "Focus time", 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
        self.today = tk.Label(rb, text="0 min today", font=Theme.title(22), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
        self.today.pack(anchor="w")
        self.chart = tk.Canvas(rb, width=470, height=180, bg=Theme.CARD, highlightthickness=0)
        self.chart.pack(pady=(10, 6), anchor="w")
        self.recent = make_label(rb, "", 9, color=Theme.MUTED, bg=Theme.CARD, justify="left")
        self.recent.pack(anchor="w", pady=(0, 10))
        separator(rb)
        s = app.settings
        for text, lo, hi, val, key in (("Focus length", 5, 90, s.focus_minutes, "focus_minutes"),
                                       ("Short break", 1, 30, s.short_break_minutes, "short_break_minutes"),
                                       ("Long break", 5, 60, s.long_break_minutes, "long_break_minutes")):
            r = tk.Frame(rb, bg=Theme.CARD)
            r.pack(fill="x", pady=(10, 0))
            make_label(r, text, 10, bg=Theme.CARD, width=14, anchor="w").pack(side="left")
            Slider(r, lo, hi, val, 1, 270, lambda v, k=key: app.set_setting(k, int(v)), "{:g} min").pack(side="left")
        self._stats_t = 0.0
        self._ring_key = None

    def _stats(self):
        rows = self.app.study.log.rows()
        today = datetime.date.today()
        per = {today - datetime.timedelta(days=i): 0.0 for i in range(6, -1, -1)}
        for r in rows:
            try:
                d = datetime.date.fromisoformat(r["date"])
                if d in per:
                    per[d] += float(r["focus_minutes"])
            except Exception:
                pass
        c = self.chart
        c.delete("all")
        mx = max(max(per.values()), 30.0)
        for i, (d, m) in enumerate(per.items()):
            x0 = 14 + i * 64
            h = 120 * m / mx
            c.create_polygon(round_poly(x0, 24, x0 + 34, 146, 8), smooth=True, fill=Theme.CARD_HI, outline="")
            if m > 0:
                c.create_polygon(round_poly(x0, 146 - max(h, 10), x0 + 34, 146, 8), smooth=True,
                                 fill=Theme.ACCENT if d == today else Theme.FAINT, outline="")
                c.create_text(x0 + 17, 146 - h - 12, text=f"{m:.0f}", fill=Theme.TEXT, font=Theme.font(9, True))
            c.create_text(x0 + 17, 164, text=d.strftime("%a"), fill=Theme.MUTED, font=Theme.font(9))
        self.today.configure(text=f"{per[today]:.0f} min today")
        last = rows[-3:][::-1]
        self.recent.configure(text="\n".join(
            f"{r['date']}   {r['start']} - {r['end']}   {r['focus_minutes']} min   {r['face_presence_pct']}% at desk"
            for r in last) or "No sessions yet. Start the timer and finish a focus block.")

    def on_show(self):
        self._stats_t = 0.0
        self._ring_key = None

    def refresh(self, vision, f, status):
        t = self.app.study.timer
        key = (t.text, t.phase, t.completed, t.running)
        if key != self._ring_key:
            self._ring_key = key
            c = self.ring
            c.delete("all")
            col = Theme.GREEN if t.phase == PomodoroTimer.FOCUS else Theme.AMBER
            c.create_oval(25, 25, 265, 265, outline=Theme.TRACK, width=18)
            frac = t.remaining / max(t.durations[t.phase], 1)
            if frac < 0.999:
                ext = -359.9 * (1 - frac)
                c.create_arc(25, 25, 265, 265, style="arc", outline=col, width=18, start=90, extent=ext)
                for ang in (90, 90 + ext):                 # round caps
                    a = math.radians(ang)
                    x, y = 145 + 120 * math.cos(a), 145 - 120 * math.sin(a)
                    c.create_oval(x - 9, y - 9, x + 9, y + 9, fill=col, outline="")
            c.create_text(145, 132, text=t.text, fill=Theme.TEXT, font=(Theme.TITLE_FONT, 42, "bold"))
            c.create_text(145, 176, text=t.phase.title(), fill=col, font=Theme.font(12, True))
            c.create_text(145, 200, text=f"{t.completed} focus blocks done", fill=Theme.MUTED, font=Theme.font(9))
            self.b_toggle.set_text("Pause" if t.running else "Start")
        now = time.time()
        if now - self._stats_t > 5:
            self._stats_t = now
            self._stats()


class SettingsPage(Page):
    title = "Settings"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Settings", "Make AirDesk look and respond the way you like")
        sf = ScrollFrame(self)
        sf.pack(fill="both", expand=True, padx=(32, 16), pady=(0, 14))
        s = app.settings
        set_ = app.set_setting
        holder = tk.Frame(sf.body, bg=Theme.BG)
        holder.pack(fill="x", padx=(0, 12))

        def section(title):
            section_label(holder, title)
            card = Card(holder, pad=4)
            card.pack(fill="x")
            card.rows = 0
            return card

        def row(card, title, sub, widget_factory):
            if card.rows:
                separator(card.body, indent=16)
            card.rows += 1
            r = tk.Frame(card.body, bg=Theme.CARD)
            r.pack(fill="x", padx=16, pady=10)
            col = tk.Frame(r, bg=Theme.CARD)
            col.pack(side="left")
            make_label(col, title, 11, bg=Theme.CARD).pack(anchor="w")
            if sub:
                make_label(col, sub, 9, color=Theme.MUTED, bg=Theme.CARD, wraplength=430,
                           justify="left").pack(anchor="w")
            w = widget_factory(r)
            w.pack(side="right")
            return w

        c = section("Appearance")
        row(c, "Theme", "", lambda p: Segmented(p, ["Light", "Dark"], Theme.name,
                                                lambda v: app.post(lambda: app.set_theme(v)), 72))

        c = section("Mouse and scrolling")
        row(c, "Click by", "Thumb: point like a finger-gun and tap your thumb down.  Pinch: thumb to index.  "
                           "Dwell: hold still.",
            lambda p: Segmented(p, ["Thumb", "Pinch", "Dwell"], s.click_method,
                                lambda v: set_("click_method", v), 70))
        row(c, "Pointer speed", "How far the cursor moves for a small finger movement",
            lambda p: Slider(p, 0.5, 2.5, s.pointer_speed, 0.1, 260, lambda v: set_("pointer_speed", round(v, 2)), "{:.1f}x"))
        row(c, "Scroll speed", "Two fingers up or down",
            lambda p: Slider(p, 0.5, 2.5, s.scroll_speed, 0.1, 260, lambda v: set_("scroll_speed", round(v, 2)), "{:.1f}x"))
        row(c, "Natural scrolling", "Content follows your fingers, like a phone or Mac trackpad",
            lambda p: Toggle(p, s.natural_scroll, lambda v: set_("natural_scroll", v)))
        row(c, "Dwell click time", "Only used when clicking by dwell",
            lambda p: Slider(p, 0.5, 3.0, s.dwell_seconds, 0.1, 260, lambda v: set_("dwell_seconds", round(v, 1)), "{:.1f} s"))

        c = section("Gestures")
        row(c, "Calibrate to my hand", "15 seconds: checks your light and distance, then tunes pointer speed "
                                       "and hold time" + ("  (done)" if getattr(s, "calibrated", False) else ""),
            lambda p: FlatButton(p, "Calibrate", lambda: app.ui.open_calibration(), "primary", width=110, height=30))
        row(c, "Hold time", "Shorter reacts faster, longer avoids accidents",
            lambda p: Slider(p, 0.5, 1.6, s.hold_scale, 0.1, 260, lambda v: set_("hold_scale", round(v, 2)), "{:.1f}x"))
        row(c, "Gesture feedback near the cursor", "A small bubble shows the gesture AirDesk sees, what it will "
                                                   "do, and fills up while you hold it",
            lambda p: Toggle(p, getattr(s, "feedback_bubble", True), lambda v: set_("feedback_bubble", v)))

        c = section("Automation")
        row(c, "Switch modes automatically", "Picks the mode for the app you are using (rules on the Shortcuts page)",
            lambda p: Toggle(p, s.auto_mode, lambda v: set_("auto_mode", v)))
        row(c, "Keyboard shortcuts everywhere", "Ctrl+Alt+G on / off,  Ctrl+Alt+Space search,  Ctrl+Alt+M modes",
            lambda p: Toggle(p, s.hotkeys, lambda v: app.set_hotkeys(v)))
        row(c, "Start with Windows", "Open AirDesk quietly when you sign in",
            lambda p: Toggle(p, StartupManager.enabled(), lambda v: app.set_startup(v)))
        row(c, "Compact widget when minimized", "A small floating pill shows the mode and an on / off switch",
            lambda p: Toggle(p, s.compact_on_minimize, lambda v: set_("compact_on_minimize", v)))

        c = section("Comfort and battery")
        row(c, "Main hand", "Which hand controls AirDesk when both are in view",
            lambda p: Segmented(p, ["Auto", "Right", "Left"], s.primary_hand, lambda v: set_("primary_hand", v), 64))
        row(c, "Power saver", "Checks fewer frames while no hand is in view (sooner on battery)",
            lambda p: Toggle(p, s.power_saver, lambda v: set_("power_saver", v)))
        row(c, "Stretch reminder", "After this many minutes of hands-on use (0 = off)",
            lambda p: Slider(p, 0, 90, s.stretch_minutes, 5, 260, lambda v: set_("stretch_minutes", int(v)), "{:g} min"))
        row(c, "Clipboard history", "Remembers the last 30 texts you copied, in memory only",
            lambda p: Toggle(p, s.clipboard_history, lambda v: set_("clipboard_history", v)))

        c = section("Camera")
        row(c, "Camera", "Pick another camera if you have more than one",
            lambda p: Segmented(p, ["1", "2", "3"], str(s.camera_index + 1),
                                lambda v: (set_("camera_index", int(v) - 1), app.reopen_camera()), 44))
        row(c, "HD capture", "Sharper tracking from further away, uses more CPU",
            lambda p: Toggle(p, s.camera_hd, lambda v: (set_("camera_hd", v), app.reopen_camera())))
        row(c, "Show camera preview", "Turning it off saves a little CPU",
            lambda p: Toggle(p, s.show_preview, lambda v: set_("show_preview", v)))

        c = section("Meetings")
        row(c, "Meeting app", "Which shortcuts to send for mute, camera and raise hand",
            lambda p: Segmented(p, list(MEETING_HOTKEYS), s.meeting_app, lambda v: set_("meeting_app", v), 70))

        c = section("Privacy and wellbeing")
        row(c, "Lock PC when I walk away", "Uses face detection, with a 10 second warning first",
            lambda p: Toggle(p, s.auto_lock, lambda v: set_("auto_lock", v)))
        row(c, "Lock after", "", lambda p: Slider(p, 15, 600, s.auto_lock_seconds, 15, 260,
                                                  lambda v: set_("auto_lock_seconds", int(v)), "{:g} s"))
        row(c, "Posture reminders", "Warns if you slouch or lean too close to the screen",
            lambda p: Toggle(p, s.posture_alerts, lambda v: set_("posture_alerts", v)))
        row(c, "Eye break every", "The 20-20-20 rule while the focus timer runs",
            lambda p: Slider(p, 10, 60, s.eye_break_minutes, 5, 260, lambda v: set_("eye_break_minutes", int(v)), "{:g} min"))
        c = section("Backup and help")
        row(c, "Back up everything", "Settings, gestures, snippets, apps, rules and notes in one file",
            lambda p: FlatButton(p, "Export...", app.export_backup, "ghost", width=100, height=30))
        row(c, "Restore from a backup", "",
            lambda p: FlatButton(p, "Import...", app.import_backup, "ghost", width=100, height=30))
        row(c, "Welcome tour", "Show the introduction again",
            lambda p: FlatButton(p, "Show", lambda: app.ui.show_welcome(force=True), "ghost", width=100, height=30))
        tk.Frame(holder, bg=Theme.BG, height=16).pack()


def make_entry(parent, width=24, textvariable=None, placeholder=""):
    e = tk.Entry(parent, width=width, textvariable=textvariable, font=Theme.font(10), bg=Theme.CARD_HI,
                 fg=Theme.TEXT, insertbackground=Theme.TEXT, relief="flat", bd=6,
                 highlightthickness=1, highlightbackground=Theme.BORDER, highlightcolor=Theme.ACCENT)
    if placeholder:
        add_placeholder(e, placeholder)
    return e


def add_placeholder(widget, text):
    """Grey hint text inside an empty Entry or Text box; it hides as soon as you type."""
    hint = tk.Label(widget, text=text, font=Theme.font(10), fg=Theme.FAINT, bg=widget.cget("bg"), bd=0,
                    cursor="xterm")

    def empty():
        try:
            if isinstance(widget, tk.Text):
                return not widget.get("1.0", "end-1c")
            return not widget.get()
        except tk.TclError:
            return False

    def update(*a):
        try:
            if empty():
                if isinstance(widget, tk.Text):
                    hint.place(x=2, y=1)
                else:
                    hint.place(x=0, rely=0.5, anchor="w")
            else:
                hint.place_forget()
        except tk.TclError:
            pass
    hint.bind("<Button-1>", lambda e: widget.focus_set())
    for seq in ("<KeyRelease>", "<FocusOut>", "<FocusIn>", "<<Paste>>"):
        widget.bind(seq, lambda e: widget.after_idle(update), add="+")
    var = widget.cget("textvariable") if not isinstance(widget, tk.Text) else ""
    if var:
        widget.tk.call("trace", "add", "variable", var, "write",
                       widget.register(lambda *a: widget.after_idle(update)))
    widget.after_idle(update)
    widget._placeholder = hint
    return hint


def card_title(parent, text, sub=""):
    tk.Label(parent, text=text, font=Theme.display(14, True), fg=Theme.TEXT, bg=parent.cget("bg"),
             bd=0).pack(anchor="w")
    if sub:
        make_label(parent, sub, 9, color=Theme.MUTED, bg=parent.cget("bg"), wraplength=430,
                   justify="left").pack(anchor="w", pady=(2, 8))


def list_row(parent, title, sub="", buttons=(), dot=None, wrap=400):
    """One row of a list: optional colour dot, title + subtitle, small buttons on the right."""
    r = tk.Frame(parent, bg=Theme.CARD)
    r.pack(fill="x", pady=5)
    for text, cmd, style in reversed(list(buttons)):           # buttons first, so they never get squeezed
        FlatButton(r, text, cmd, style, width=max(60, 9 * len(text) + 24), height=28, size=9).pack(side="right", padx=3)
    if dot:
        c = tk.Canvas(r, width=14, height=14, bg=Theme.CARD, highlightthickness=0)
        c.create_oval(2, 2, 12, 12, fill=dot, outline="")
        c.pack(side="left", padx=(0, 8), anchor="n", pady=3)
    col = tk.Frame(r, bg=Theme.CARD)
    col.pack(side="left", fill="x", expand=True)
    make_label(col, title, 10, True, bg=Theme.CARD, anchor="w", justify="left", wraplength=wrap).pack(anchor="w")
    if sub:
        make_label(col, sub, 9, color=Theme.MUTED, bg=Theme.CARD, anchor="w", justify="left",
                   wraplength=wrap).pack(anchor="w")
    return r


def empty_state(parent, text):
    make_label(parent, text, 10, color=Theme.FAINT, bg=Theme.CARD).pack(anchor="w", pady=8)


# ---------------------------------------------------------------- Activity
class ActivityPage(Page):
    title = "Activity"
    KIND_COLOR = {"action": "#0a84ff", "mode": "#af52de", "notice": "#ff9f0a", "clip": "#30d158"}

    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Activity", "What AirDesk did for you this session. Nothing leaves this PC.")
        body = tk.Frame(self, bg=Theme.BG)
        body.pack(fill="both", expand=True, padx=32, pady=(0, 24))
        stats = tk.Frame(body, bg=Theme.BG)
        stats.pack(fill="x")
        self.stat = {}
        for i, (key, label) in enumerate((("clicks", "Clicks"), ("scrolls", "Scroll steps"),
                                          ("actions", "Gesture actions"), ("hands", "Hands-on time"),
                                          ("session", "Session"))):
            stats.columnconfigure(i, weight=1, uniform="s")
            c = Card(stats, pad=16)
            c.grid(row=0, column=i, sticky="we", padx=(0 if i == 0 else 12, 0))
            v = tk.Label(c.body, text="0", font=Theme.title(22), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
            v.pack(anchor="w")
            make_label(c.body, label, 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
            self.stat[key] = v
        cols = tk.Frame(body, bg=Theme.BG)
        cols.pack(fill="both", expand=True, pady=(16, 0))
        cols.columnconfigure(0, weight=1, uniform="act")
        cols.columnconfigure(1, weight=1, uniform="act")
        left = Card(cols, pad=18)
        left.grid(row=0, column=0, sticky="nwe", padx=(0, 16))
        card_title(left.body, "Recent activity")
        self.recent = tk.Frame(left.body, bg=Theme.CARD)
        self.recent.pack(fill="x")
        right = Card(cols, pad=18)
        right.grid(row=0, column=1, sticky="nwe")
        card_title(right.body, "Actions by hour")
        self.chart = tk.Canvas(right.body, width=330, height=110, bg=Theme.CARD, highlightthickness=0)
        self.chart.pack(anchor="w", pady=(4, 12))
        separator(right.body)
        tk.Frame(right.body, bg=Theme.CARD, height=10).pack()
        card_title(right.body, "Notifications")
        self.notes = tk.Frame(right.body, bg=Theme.CARD)
        self.notes.pack(fill="x")
        self._key = None
        self._t = 0.0

    def on_show(self):
        self._key = None
        self._t = 0.0
        self._shown = {}                  # numbers count up from zero each time the page opens

    def _count_to(self, key, value, unit):
        shown = getattr(self, "_shown", {})
        self._shown = shown
        v0 = shown.get(key, 0)
        if v0 == value and key in shown:
            return
        shown[key] = value
        lab = self.stat[key]
        Anim.run(lab, ("count", key), 0.7 if value - v0 > 1 else 0.0,
                 lambda t: lab.configure(text=f"{int(round(v0 + (value - v0) * t))}{unit}"), Anim.out_cubic)

    def refresh(self, vision, f, status):
        now = time.time()
        if now - self._t < 1.0:
            return
        self._t = now
        app, log, c = self.app, self.app.log, self.app.inject.counts
        values = {"clicks": (c["button_down"] + c["rbutton_down"], ""), "scrolls": (c["wheel"], ""),
                  "actions": (log.counts["action"], ""), "hands": (round(log.hand_seconds / 60), " min"),
                  "session": (round(log.session_minutes()), " min")}
        for k, (v, unit) in values.items():
            self._count_to(k, v, unit)
        key = (len(log.items), log.items[0][0] if log.items else None)
        if key == self._key:
            return
        self._key = key
        for w in self.recent.winfo_children():
            w.destroy()
        items = log.recent(12, ("action", "mode", "clip"))
        if not items:
            empty_state(self.recent, "Nothing yet. Pick a mode and use a gesture.")
        for t, kind, text in items:
            what = {"clip": "Copied"}.get(kind, kind.title())
            list_row(self.recent, text, f"{t:%H:%M:%S}  ·  {what}", dot=self.KIND_COLOR.get(kind), wrap=380)
        for w in self.notes.winfo_children():
            w.destroy()
        notes = log.recent(5, ("notice",))
        if not notes:
            empty_state(self.notes, "No notifications yet.")
        for t, kind, text in notes:
            list_row(self.notes, text, f"{t:%H:%M}", dot=self.KIND_COLOR["notice"], wrap=380)
        ch = self.chart
        ch.delete("all")
        mx = max([log.hourly[h] for h in range(24)] + [1])
        for h in range(24):
            x = 4 + h * 13.5
            v = log.hourly[h]
            ch.create_line(x + 5, 92, x + 5, 92 - 80 * v / mx if v else 90, fill=Theme.ACCENT if v else Theme.TRACK,
                           width=8, capstyle="round")
            if h % 6 == 0:
                ch.create_text(x + 5, 106, text=f"{h:02d}", fill=Theme.FAINT, font=Theme.font(8))


# ---------------------------------------------------------------- Shortcuts (apps, snippets, auto mode)
class ShortcutsPage(Page):
    title = "Shortcuts"
    TABS = ["Apps", "Snippets", "Auto mode"]

    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Shortcuts", "Favourite apps, reusable text, and automatic modes for the apps you use")
        bar = tk.Frame(self, bg=Theme.BG)
        bar.pack(fill="x", padx=32)
        self.tab = "Apps"
        self.seg = Segmented(bar, self.TABS, self.tab, self._pick, button_width=110)
        self.seg.pack(side="left")
        self.scroll = ScrollFrame(self)
        self.scroll.pack(fill="both", expand=True, padx=(32, 16), pady=(14, 16))
        self._build()

    def _pick(self, tab):
        self.tab = tab
        self._build()

    def on_show(self):
        self._build()

    def _build(self):
        for w in self.scroll.body.winfo_children():
            w.destroy()
        holder = tk.Frame(self.scroll.body, bg=Theme.BG)
        holder.pack(fill="x", padx=(0, 12))
        {"Apps": self._apps, "Snippets": self._snippets, "Auto mode": self._auto}[self.tab](holder)

    def _apps(self, holder):
        app = self.app
        card = Card(holder, pad=18)
        card.pack(fill="x")
        b = card.body
        card_title(b, "App launcher", "Open these with search (Ctrl+K), or give a gesture the action "
                                      "\u201cOpen the app launcher\u201d and pick with thumbs up / down and a fist.")
        if not app.launcher.items:
            empty_state(b, "No apps yet. Add one below.")
        for i, a in enumerate(app.launcher.items):
            if i:
                separator(b)
            list_row(b, a["name"], a["cmd"], (("Open", lambda i=i: app.launcher.launch(i, app), "ghost"),
                                              ("Remove", lambda n=a["name"]: (app.launcher.remove(n), self._build()),
                                               "danger")))
        add = Card(holder, pad=18)
        add.pack(fill="x", pady=(16, 0))
        card_title(add.body, "Add an app, file, folder or website")
        row = tk.Frame(add.body, bg=Theme.CARD)
        row.pack(fill="x", pady=(6, 0))
        name, cmd = tk.StringVar(), tk.StringVar()
        make_label(row, "Name", 9, color=Theme.MUTED, bg=Theme.CARD).grid(row=0, column=0, sticky="w")
        make_label(row, "Program, path or web address", 9, color=Theme.MUTED, bg=Theme.CARD).grid(row=0, column=1, sticky="w", padx=10)
        make_entry(row, 18, name, "e.g. Spotify").grid(row=1, column=0, sticky="w")
        make_entry(row, 40, cmd, "notepad,  C:\\Notes,  or  youtube.com").grid(row=1, column=1, sticky="we",
                                                                               padx=10)

        def browse():
            p = filedialog.askopenfilename(title="Choose a program or file")
            if p:
                cmd.set(p)
                if not name.get():
                    name.set(os.path.splitext(os.path.basename(p))[0])

        def add_it():
            if cmd.get().strip():
                app.launcher.add(name.get(), cmd.get())
                self._build()
        FlatButton(row, "Browse...", browse, "ghost", width=90, height=32).grid(row=1, column=2)
        FlatButton(row, "Add", add_it, "primary", width=70, height=32).grid(row=1, column=3, padx=(8, 0))

    def _snippets(self, holder):
        app = self.app
        card = Card(holder, pad=18)
        card.pack(fill="x")
        b = card.body
        card_title(b, "Text snippets", "Type saved text with one gesture: on the Gestures page set an action to "
                                       "snippet:<name>, or find it in the palette (Ctrl+K).")
        if not app.snippets.items:
            empty_state(b, "No snippets yet. Add one below.")
        for i, sn in enumerate(app.snippets.items):
            if i:
                separator(b)
            list_row(b, sn["name"], sn["text"].replace("\n", " ↵ ")[:90],
                     (("Type", lambda s=sn: app.type_text(s["text"], s["name"]), "ghost"),
                      ("Remove", lambda n=sn["name"]: (app.snippets.remove(n), self._build()), "danger")))
        add = Card(holder, pad=18)
        add.pack(fill="x", pady=(16, 0))
        card_title(add.body, "New snippet")
        name = tk.StringVar()
        make_label(add.body, "Name", 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
        make_entry(add.body, 30, name, "e.g. Email signature").pack(anchor="w", pady=(0, 8))
        make_label(add.body, "Text (any language and emoji work)", 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
        txt = tk.Text(add.body, height=4, font=Theme.font(10), bg=Theme.CARD_HI, fg=Theme.TEXT, relief="flat",
                      bd=6, insertbackground=Theme.TEXT, highlightthickness=1, highlightbackground=Theme.BORDER,
                      highlightcolor=Theme.ACCENT, wrap="word")
        txt.pack(fill="x")

        def add_it():
            t = txt.get("1.0", "end").rstrip("\n")
            if t.strip():
                app.snippets.add(name.get(), t)
                self._build()
        FlatButton(add.body, "Add Snippet", add_it, "primary", width=120, height=32).pack(anchor="w", pady=(10, 0))

    def _auto(self, holder):
        app = self.app
        card = Card(holder, pad=18)
        card.pack(fill="x")
        b = card.body
        top = tk.Frame(b, bg=Theme.CARD)
        top.pack(fill="x")
        col = tk.Frame(top, bg=Theme.CARD)
        col.pack(side="left")
        card_title(col, "Switch modes automatically",
                   "When you change apps, AirDesk picks the matching mode by itself, e.g. PowerPoint -> Presenter.")
        Toggle(top, app.settings.auto_mode, lambda v: app.set_setting("auto_mode", v)).pack(side="right")
        separator(b)
        tk.Frame(b, bg=Theme.CARD, height=6).pack()
        for i, r in enumerate(app.automodes.rules):
            m = app.modes.get(r.get("mode"))
            title = (m.title.split(" ")[0].title() if m else r.get("mode", "?")) + " mode"
            list_row(b, title, "when the app or window title contains: " + r.get("match", ""),
                     (("Remove", lambda i=i: (app.automodes.rules.pop(i), app.automodes.save(), self._build()), "danger"),),
                     dot=m.color if m else Theme.FAINT)
        add = Card(holder, pad=18)
        add.pack(fill="x", pady=(16, 0))
        card_title(add.body, "New rule", "Separate several words with | (for example: figma | canva).")
        row = tk.Frame(add.body, bg=Theme.CARD)
        row.pack(fill="x")
        match = tk.StringVar()
        names = [m.title.split(" ")[0].title() for m in app.modes.values() if m.key != "home"]
        keys = [m.key for m in app.modes.values() if m.key != "home"]
        mode = tk.StringVar(value=names[0])
        make_entry(row, 36, match, "Window title or app, e.g. Spotify").pack(side="left")
        ttk.Combobox(row, textvariable=mode, values=names, state="readonly", width=12,
                     style="Apple.TCombobox").pack(side="left", padx=10)

        def add_it():
            if match.get().strip():
                app.automodes.rules.insert(0, {"match": match.get().strip(), "mode": keys[names.index(mode.get())]})
                app.automodes.save()
                self._build()

        def defaults():
            app.automodes.rules = copy.deepcopy(AutoModes.DEFAULT_RULES)
            app.automodes.save()
            self._build()
        FlatButton(row, "Add Rule", add_it, "primary", width=100, height=32).pack(side="left")
        FlatButton(row, "Restore Defaults", defaults, "ghost", width=140, height=32).pack(side="left", padx=8)


# ---------------------------------------------------------------- Tools (notes, reminders, clipboard)
class ToolsPage(Page):
    title = "Tools"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Tools", "Quick notes, reminders and your clipboard history")
        body = tk.Frame(self, bg=Theme.BG)
        body.pack(fill="both", expand=True, padx=32, pady=(0, 24))
        body.columnconfigure(0, weight=1, uniform="tools")
        body.columnconfigure(1, weight=1, uniform="tools")
        notes = Card(body, pad=18)
        notes.grid(row=0, column=0, rowspan=2, sticky="nwe", padx=(0, 16))
        card_title(notes.body, "Quick notes", "Saved as you type. The gesture action \u201cSave the clipboard to quick notes\u201d "
                                              "adds whatever you copied.")
        self.notes_text = tk.Text(notes.body, height=20, font=Theme.font(10), bg=Theme.CARD_HI, fg=Theme.TEXT,
                                  relief="flat", bd=10, insertbackground=Theme.TEXT, wrap="word",
                                  highlightthickness=0)
        self.notes_text.pack(fill="both", expand=True)
        self.notes_text.insert("1.0", app.notes.text)
        add_placeholder(self.notes_text, "Type anything here: ideas, links, to-dos...")
        self.notes_text.bind("<KeyRelease>", lambda e: self._schedule_save())
        nb = tk.Frame(notes.body, bg=Theme.CARD)
        nb.pack(fill="x", pady=(10, 0))
        FlatButton(nb, "Copy All", self._copy_notes, "ghost", width=90, height=30).pack(side="left")
        self.saved = make_label(nb, "", 9, color=Theme.FAINT, bg=Theme.CARD)
        self.saved.pack(side="left", padx=10)
        self._save_job = None

        rem = Card(body, pad=18)
        rem.grid(row=0, column=1, sticky="nwe")
        card_title(rem.body, "Reminders")
        f = tk.Frame(rem.body, bg=Theme.CARD)
        f.pack(fill="x")
        self.rem_text = tk.StringVar()
        make_label(f, "What should I remind you about?", 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
        make_entry(f, 40, self.rem_text, "e.g. Submit the lab report").pack(fill="x", pady=(2, 8))
        g = tk.Frame(rem.body, bg=Theme.CARD)
        g.pack(fill="x")
        make_label(g, "In", 10, color=Theme.MUTED, bg=Theme.CARD).pack(side="left")
        self.rem_min = Segmented(g, ["5", "15", "30", "60"], "15", None, 42)
        self.rem_min.pack(side="left", padx=8)
        make_label(g, "minutes", 10, color=Theme.MUTED, bg=Theme.CARD).pack(side="left")
        FlatButton(g, "Add", self._add_reminder, "primary", width=70, height=30).pack(side="right")
        tk.Frame(rem.body, bg=Theme.CARD, height=8).pack()
        self.rem_list = tk.Frame(rem.body, bg=Theme.CARD)
        self.rem_list.pack(fill="x")

        clip = Card(body, pad=18)
        clip.grid(row=1, column=1, sticky="nwe", pady=(16, 0))
        top = tk.Frame(clip.body, bg=Theme.CARD)
        top.pack(fill="x")
        make_label(top, "Clipboard history", 13, True, bg=Theme.CARD).pack(side="left")
        FlatButton(top, "Clear", lambda: (app.clips.clear(), self._clips(True)), "ghost", width=64, height=28,
                   size=9).pack(side="right")
        make_label(clip.body, "Last things you copied (text only, kept in memory, never saved).", 9,
                   color=Theme.MUTED, bg=Theme.CARD, wraplength=440, justify="left").pack(anchor="w", pady=(2, 6))
        self.clip_list = tk.Frame(clip.body, bg=Theme.CARD)
        self.clip_list.pack(fill="x")
        self._clip_key = self._rem_key = None
        self._t = 0.0

    def _schedule_save(self):
        if self._save_job:
            self.after_cancel(self._save_job)
        self._save_job = self.after(800, self.save_notes)

    def save_notes(self):
        self._save_job = None
        try:
            self.app.notes.save(self.notes_text.get("1.0", "end-1c"))
            self.saved.configure(text=f"Saved {datetime.datetime.now():%H:%M}")
        except tk.TclError:
            pass

    def _copy_notes(self):
        self.app.root.clipboard_clear()
        self.app.root.clipboard_append(self.notes_text.get("1.0", "end-1c"))
        self.saved.configure(text="Copied")

    def _add_reminder(self):
        text = self.rem_text.get().strip() or "Reminder"
        item = self.app.reminders.add(int(self.rem_min.value), text)
        self.rem_text.set("")
        self.app.log.add("action", f"Reminder set: {item['text']}")
        self._rem_key = None
        self._reminders()

    def _reminders(self):
        rs = self.app.reminders.items
        now = time.time()
        key = tuple((r["text"], int((r["at"] - now) // 60)) for r in rs)
        if key == self._rem_key:
            return
        self._rem_key = key
        for w in self.rem_list.winfo_children():
            w.destroy()
        if not rs:
            empty_state(self.rem_list, "No reminders. Add one above.")
        for i, r in enumerate(rs):
            left = max(0, int((r["at"] - now) // 60))
            when = datetime.datetime.fromtimestamp(r["at"]).strftime("%H:%M")
            list_row(self.rem_list, r["text"], f"at {when}  ·  in {left} min",
                     (("Remove", lambda i=i: (self.app.reminders.remove(i), setattr(self, "_rem_key", None),
                                              self._reminders()), "danger"),), dot="#ff9f0a", wrap=330)

    def _clips(self, force=False):
        items = list(self.app.clips.items)[:6]
        key = tuple(items)
        if key == self._clip_key and not force:
            return
        self._clip_key = key
        for w in self.clip_list.winfo_children():
            w.destroy()
        if not items:
            empty_state(self.clip_list, "Copy some text and it shows up here." if self.app.settings.clipboard_history
                        else "Clipboard history is off (Settings).")
        for t in items:
            def copy_it(t=t):
                self.app.root.clipboard_clear()
                self.app.root.clipboard_append(t)
                self.app.clips.last = t
                self.app.toast("Copied - press Ctrl+V to paste", 2)
            list_row(self.clip_list, t.replace("\n", " ")[:70], f"{len(t)} characters", (("Copy", copy_it, "ghost"),),
                     wrap=330)

    def on_show(self):
        self._clip_key = self._rem_key = None
        self.notes_text.delete("1.0", "end")
        self.notes_text.insert("1.0", self.app.notes.text)

    def refresh(self, vision, f, status):
        now = time.time()
        if now - self._t < 1.0:
            return
        self._t = now
        self._reminders()
        self._clips()


# ---------------------------------------------------------------- Learn (practice trainer + cheat sheet)
class LearnPage(Page):
    title = "Learn"
    USES = {"POINT": "Move the cursor / write", "PEACE": "Scroll / laser pointer", "THREE": "Zoom / highlight",
            "OPEN": "Rest, or hold for an action", "FIST": "Hold to choose / play-pause", "THUMBS_UP": "Next",
            "THUMBS_DOWN": "Previous / undo", "ROCK": "Mode switcher", "PINCH": "Pinch click / close tab"}

    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Learn", "Practise the nine gestures. About a minute, and tracking gets easier.")
        body = tk.Frame(self, bg=Theme.BG)
        body.pack(fill="both", expand=True, padx=32, pady=(0, 24))
        body.columnconfigure(1, weight=1)
        self.session = PracticeSession()
        self.running = False
        left = Card(body, pad=22)
        left.grid(row=0, column=0, sticky="n", padx=(0, 16))
        lb = left.body
        make_label(lb, "Practice", 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
        self.big = tk.Label(lb, bg=Theme.CARD, bd=0)
        self.big.pack(pady=(10, 6))
        self.name = tk.Label(lb, text="Ready when you are", font=Theme.title(20), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
        self.name.pack()
        self.tip = make_label(lb, "Press Start, then show each gesture to the camera and hold it.", 10,
                              color=Theme.MUTED, bg=Theme.CARD, wraplength=300, justify="center")
        self.tip.pack(pady=(4, 12))
        self.bar = ProgressBar(lb, width=300, height=8)
        self.bar.pack()
        self.count = make_label(lb, "", 9, color=Theme.MUTED, bg=Theme.CARD)
        self.count.pack(pady=(8, 10))
        btns = tk.Frame(lb, bg=Theme.CARD)
        btns.pack()
        self.b_start = FlatButton(btns, "Start", self.start, "primary", width=96)
        self.b_start.pack(side="left", padx=4)
        FlatButton(btns, "Skip", self._skip, "ghost", width=80).pack(side="left", padx=4)
        right = Card(body, pad=18)
        right.grid(row=0, column=1, sticky="nwe")
        card_title(right.body, "Gesture cheat sheet", "What each pose usually does. Details per mode are on the "
                                                      "Gestures page.")
        grid = tk.Frame(right.body, bg=Theme.CARD)
        grid.pack(fill="x")
        for i, g in enumerate(PracticeSession.SEQUENCE):
            cell = tk.Frame(grid, bg=Theme.CARD)
            cell.grid(row=i // 3, column=i % 3, sticky="w", padx=(0, 8), pady=7)
            grid.columnconfigure(i % 3, weight=1, uniform="cheat")
            tk.Label(cell, image=HandIcons.get(g, 44), bg=Theme.CARD, bd=0).pack(side="left")
            col = tk.Frame(cell, bg=Theme.CARD)
            col.pack(side="left", padx=8)
            make_label(col, g.replace("_", " ").title(), 10, True, bg=Theme.CARD).pack(anchor="w")
            make_label(col, self.USES[g], 9, color=Theme.MUTED, bg=Theme.CARD, wraplength=118,
                       justify="left").pack(anchor="w")
        self._show()

    def start(self):
        self.session.reset()
        self.running = True
        self.b_start.set_text("Restart")
        self._show()

    def _skip(self):
        if self.running:
            self.session.skip()
            self._show()

    def _show(self):
        s = self.session
        if s.done:
            n_ok, n, avg = s.score()
            self.big.configure(image=Glyphs.get("learn", 120, "#ffffff", Theme.GREEN))
            self.name.configure(text=f"{n_ok} of {n} gestures")
            self.tip.configure(text=f"Average {avg:.1f} s per gesture. Great job - practise again anytime."
                               if n_ok else "Try again with more light and your hand facing the camera.")
            self.count.configure(text="")
            self.bar.set(1.0, Theme.GREEN)
            self.running = False
            return
        g = s.target
        self.big.configure(image=HandIcons.get(g, 120))
        self.name.configure(text=g.replace("_", " ").title())
        self.tip.configure(text=PracticeSession.TIPS[g] if self.running else
                           "Press Start, then show each gesture to the camera and hold it.")
        self.count.configure(text=f"Gesture {s.i + 1} of {len(PracticeSession.SEQUENCE)}" if self.running else "")

    def refresh(self, vision, f, status):
        if not self.running:
            return
        res = self.session.update(f.label, f.dt)
        self.bar.set(self.session.progress, Theme.GREEN)
        if res == "success":
            Platform.beep(1100, 90)
            self._show()


# ---------------------------------------------------------------- accuracy test
class TestPage(Page):
    """Ten random gestures; shows how many AirDesk recognised and how fast (great for a demo)."""
    title = "Accuracy Test"
    RING = 230

    def __init__(self, parent, app):
        super().__init__(parent, app)
        page_header(self, "Accuracy Test", "Ten random gestures. AirDesk measures how many it recognises "
                                           "and how fast - proof that it works.")
        body = tk.Frame(self, bg=Theme.BG)
        body.pack(fill="both", expand=True, padx=32, pady=(0, 24))
        body.columnconfigure(1, weight=1)
        self.test = AccuracyTest()
        self.history = AccuracyHistory()
        self.running = False
        self._flash = None

        left = Card(body, pad=22)
        left.grid(row=0, column=0, rowspan=2, sticky="n", padx=(0, 16))
        lb = left.body
        make_label(lb, "Live test", 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
        R = self.RING
        self.ring = tk.Canvas(lb, width=R, height=R, bg=Theme.CARD, highlightthickness=0)
        self.ring.pack(pady=(8, 4))
        self.name = tk.Label(lb, text="Ready?", font=Theme.title(22), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
        self.name.pack()
        self.tip = make_label(lb, "Press Start and show each gesture as fast as you can.", 10,
                              color=Theme.MUTED, bg=Theme.CARD, wraplength=290, justify="center")
        self.tip.pack(pady=(4, 10))
        self.bar = ProgressBar(lb, width=290, height=8)
        self.bar.pack()
        self.count = make_label(lb, "", 9, color=Theme.MUTED, bg=Theme.CARD)
        self.count.pack(pady=(8, 10))
        btns = tk.Frame(lb, bg=Theme.CARD)
        btns.pack()
        self.b_start = FlatButton(btns, "Start Test", self.start, "primary", width=120)
        self.b_start.pack(side="left", padx=4)
        FlatButton(btns, "Skip", self._skip, "ghost", width=80).pack(side="left", padx=4)

        res = Card(body, pad=20)
        res.grid(row=0, column=1, sticky="nwe")
        rb = res.body
        top = tk.Frame(rb, bg=Theme.CARD)
        top.pack(fill="x")
        card_title(top, "Results")
        tools = tk.Frame(top, bg=Theme.CARD)
        tools.place(relx=1.0, y=0, anchor="ne")
        FlatButton(tools, "Copy Report", self.copy_report, "ghost", width=110, height=28, size=9).pack(side="left", padx=3)
        FlatButton(tools, "Save Report", self.save_report, "ghost", width=110, height=28, size=9).pack(side="left")
        stats = tk.Frame(rb, bg=Theme.CARD)
        stats.pack(fill="x", pady=(8, 4))
        self.stat = {}
        for i, (k, label) in enumerate((("acc", "Accuracy"), ("avg", "Average time"), ("fast", "Fastest"),
                                        ("n", "Recognised"))):
            stats.columnconfigure(i, weight=1, uniform="ts")
            cell = tk.Frame(stats, bg=Theme.CARD)
            cell.grid(row=0, column=i, sticky="w")
            v = tk.Label(cell, text="-", font=Theme.title(26), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
            v.pack(anchor="w")
            make_label(cell, label, 9, color=Theme.MUTED, bg=Theme.CARD).pack(anchor="w")
            self.stat[k] = v
        self.chips = tk.Canvas(rb, height=64, bg=Theme.CARD, highlightthickness=0)
        self.chips.pack(fill="x", pady=(14, 4))
        self.chips.bind("<Configure>", lambda e: self._draw_chips())
        self.notes = make_label(rb, "Run the test to see which gestures AirDesk recognises best.", 9,
                                color=Theme.MUTED, bg=Theme.CARD, wraplength=560, justify="left")
        self.notes.pack(anchor="w", pady=(4, 0))

        hist = Card(body, pad=20)
        hist.grid(row=1, column=1, sticky="nwe", pady=(16, 0))
        card_title(hist.body, "Your progress", "Accuracy of your last tests. Better light and a relaxed hand help.")
        self.chart = tk.Canvas(hist.body, height=120, bg=Theme.CARD, highlightthickness=0)
        self.chart.pack(fill="x", pady=(4, 0))
        self.chart.bind("<Configure>", lambda e: self._draw_history())
        self._draw_ring()
        self._show_results()

    # ----- control
    def start(self):
        self.test.reset()
        self.running = True
        self.b_start.set_text("Restart")
        self._prompt()
        self._show_results()

    def _skip(self):
        if self.running:
            self.test.skip()
            self._after_trial("miss")

    def on_show(self):
        self._draw_history()

    def refresh(self, vision, f, status):
        if not self.running:
            return
        res = self.test.update(f.label, f.dt)
        self.bar.set(self.test.progress, Theme.GREEN)
        if res:
            self._after_trial(res)
        else:
            self._draw_ring()

    def _after_trial(self, res):
        Platform.beep(1100 if res == "ok" else 420, 80)
        self._flash = (Theme.GREEN if res == "ok" else Theme.RED, time.perf_counter())
        Anim.run(self.ring, "test-flash", 0.45, lambda t: self._draw_ring(t), Anim.out_cubic)
        self._show_results()
        if self.test.done:
            self.running = False
            self.history.add(self.test.summary())
            self._draw_history()
            s = self.test.summary()
            self.name.configure(text=f"{s['accuracy']:.0f}% accurate")
            self.tip.configure(text=f"{s['correct']} of {s['total']} gestures recognised, "
                                    f"{s['avg']:.2f} s on average.")
            self.count.configure(text="Test finished")
            self.bar.set(1.0, Theme.GREEN)
        else:
            self.app.root.after(350, self._prompt)

    def _prompt(self):
        if not self.running or self.test.done:
            return
        g = self.test.target
        self.name.configure(text=g.replace("_", " ").title())
        self.tip.configure(text=PracticeSession.TIPS[g])
        self.count.configure(text=f"Gesture {self.test.i + 1} of {self.test.n}")
        self.bar.set(0.0)
        Anim.run(self.name, "test-name", 0.3, lambda t: self.name.configure(fg=blend(Theme.CARD, Theme.TEXT, t)))
        self._draw_ring()

    # ----- drawing
    def _draw_ring(self, flash_t=None):
        c, R = self.ring, self.RING
        c.delete("all")
        pad = 12
        c.create_oval(pad, pad, R - pad, R - pad, outline=Theme.TRACK, width=10)
        if self.running and not self.test.done:
            frac = self.test.time_left / AccuracyTest.TIMEOUT
            col = Theme.ACCENT if frac > 0.33 else Theme.AMBER
            if frac > 0.002:
                c.create_arc(pad, pad, R - pad, R - pad, start=90, extent=-359.9 * frac, style="arc",
                             outline=col, width=10)
            img = HandIcons.get(self.test.target, 120)
            c.create_image(R / 2, R / 2 - 6, image=img)
            self._img = img
            c.create_text(R / 2, R - 46, text=f"{self.test.time_left:.1f} s", fill=Theme.MUTED,
                          font=Theme.font(10, True))
        else:
            img = Glyphs.get("test", 110, "#ffffff", Theme.ACCENT, radius=0.5)
            c.create_image(R / 2, R / 2, image=img)
            self._img = img
        if flash_t is not None and self._flash:
            col = self._flash[0]
            w = 14 * (1 - flash_t) + 2
            grow = 6 * flash_t
            c.create_oval(pad - grow, pad - grow, R - pad + grow, R - pad + grow,
                          outline=blend(col, Theme.CARD, flash_t), width=w)

    def _draw_chips(self):
        c = self.chips
        c.delete("all")
        n = self.test.n
        w = max(c.winfo_width(), 300)
        step = min(54, (w - 10) / n)
        for k in range(n):
            x = 6 + k * step + step / 2
            if k < len(self.test.trials):
                t = self.test.trials[k]
                col = Theme.GREEN if t["ok"] else Theme.RED
                c.create_oval(x - 17, 6, x + 17, 40, fill=blend(Theme.CARD, col, 0.16), outline=col, width=2)
                c.create_text(x, 23, text="✓" if t["ok"] else "✕", fill=col, font=Theme.font(12, True))
                c.create_text(x, 52, text=f"{t['secs']:.1f}s" if t["ok"] else "-", fill=Theme.MUTED,
                              font=Theme.font(8))
            else:
                cur = self.running and k == self.test.i
                c.create_oval(x - 17, 6, x + 17, 40, fill=Theme.CARD,
                              outline=Theme.ACCENT if cur else Theme.TRACK, width=2)
                c.create_text(x, 23, text=str(k + 1), fill=Theme.FAINT, font=Theme.font(9))

    def _show_results(self):
        s = self.test.summary()
        if not s["total"]:
            for k in self.stat:
                self.stat[k].configure(text="-")
        else:
            self.stat["acc"].configure(text=f"{s['accuracy']:.0f}%",
                                       fg=Theme.GREEN if s["accuracy"] >= 80 else Theme.AMBER if s["accuracy"] >= 50
                                       else Theme.RED)
            self.stat["avg"].configure(text=f"{s['avg']:.2f} s" if s["correct"] else "-")
            self.stat["fast"].configure(text=f"{s['fastest']:.2f} s" if s["correct"] else "-")
            self.stat["n"].configure(text=f"{s['correct']}/{s['total']}")
        self._draw_chips()
        name = lambda g: g.replace("_", " ").title()
        if s["mixups"]:
            self.notes.configure(text="Mixed up: " + ",  ".join(f"{name(a)} looked like {name(b)}"
                                                                 for (a, b), _ in s["mixups"])
                                 + ".  Tip: practise these on the Learn page.")
        elif s["total"] and s["correct"] == s["total"]:
            self.notes.configure(text="Every gesture recognised.")

    def _draw_history(self):
        c = self.chart
        c.delete("all")
        items = self.history.items[-12:]
        w = max(c.winfo_width(), 300)
        if not items:
            c.create_text(4, 50, text="No tests yet.", anchor="w", fill=Theme.FAINT, font=Theme.font(10))
            return
        bw = min(40, (w - 20) / 12 - 10)
        for k, it in enumerate(items):
            x = 10 + k * (bw + 10)
            hgt = 80 * it["accuracy"] / 100
            col = Theme.GREEN if it["accuracy"] >= 80 else Theme.AMBER if it["accuracy"] >= 50 else Theme.RED
            c.create_polygon(round_poly(x, 92 - 80, x + bw, 92, 6), smooth=True, fill=Theme.TRACK, outline="")
            if hgt > 2:
                c.create_polygon(round_poly(x, 92 - hgt, x + bw, 92, 6), smooth=True, fill=col, outline="")
            c.create_text(x + bw / 2, 104, text=f"{it['accuracy']:.0f}%", fill=Theme.MUTED, font=Theme.font(8))

    # ----- report
    def copy_report(self):
        if not self.test.trials:
            self.app.toast("Run the test first", 2, "#ff9f0a")
            return
        r = self.app.root
        r.clipboard_clear()
        r.clipboard_append(self.test.report())
        self.app.toast("Report copied - paste it into your project report", 2.5, "#30d158")

    def save_report(self):
        if not self.test.trials:
            self.app.toast("Run the test first", 2, "#ff9f0a")
            return None
        folder = data_path("reports")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"accuracy_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.test.report())
        self.app.toast("Saved to airdesk_data/reports", 2.5, "#30d158")
        if Platform.WIN:
            try:
                os.startfile(folder)
            except Exception:
                pass
        return path


# ---------------------------------------------------------------- calibration wizard
class CalibrationWizard:
    """About 15 seconds: checks light, distance, comfortable finger range and steadiness,
    then tunes pointer speed and hold time to you."""
    W, H = 600, 560
    TEXT = {"light": ("Checking your light", "Sit as you normally do, facing the camera."),
            "distance": ("Show your open hand", "Rest your elbow on the desk and hold your open hand up "
                                                "toward the camera."),
            "range": ("Point and move", "Point with your index finger and move it left, right, up and down "
                                        "as far as feels comfortable. Small is fine."),
            "steady": ("Hold still", "Hold your open hand still for a few seconds."),
            "done": ("All set", "Here is what AirDesk found. Apply to use these settings.")}
    ICON = {"light": "settings", "distance": "OPEN", "range": "POINT", "steady": "OPEN", "done": "learn"}

    def __init__(self, app):
        self.app = app
        self.cal = Calibrator()
        self.trail = []
        self.win = tk.Toplevel(app.root)
        self.win.title("AirDesk - Calibrate")
        self.win.configure(bg=Theme.CARD)
        self.win.resizable(False, False)
        r = app.root
        x = r.winfo_rootx() + max(0, (r.winfo_width() - self.W) // 2)
        y = r.winfo_rooty() + max(0, (r.winfo_height() - self.H) // 2)
        self.win.geometry(f"{self.W}x{self.H}+{max(0, x)}+{max(0, y)}")
        try:
            self.win.transient(r)
        except tk.TclError:
            pass
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.steps = tk.Canvas(self.win, width=self.W - 80, height=44, bg=Theme.CARD, highlightthickness=0)
        self.steps.pack(pady=(24, 4))
        self.icon = tk.Label(self.win, bg=Theme.CARD, bd=0)
        self.icon.pack(pady=(8, 6))
        self.title = tk.Label(self.win, font=Theme.title(22), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
        self.title.pack()
        self.body = make_label(self.win, "", 11, color=Theme.MUTED, bg=Theme.CARD, wraplength=460, justify="center")
        self.body.pack(pady=(8, 8))
        self.viz = tk.Canvas(self.win, width=360, height=130, bg=Theme.CARD, highlightthickness=0)
        self.viz.pack()
        self.live = make_label(self.win, "", 10, True, color=Theme.MUTED, bg=Theme.CARD)
        self.live.pack(pady=(6, 0))
        self.results = tk.Frame(self.win, bg=Theme.CARD)
        bar = tk.Frame(self.win, bg=Theme.CARD)
        bar.pack(side="bottom", pady=(0, 22))
        self.b_left = FlatButton(bar, "Skip Step", self.skip, "ghost", width=120)
        self.b_left.pack(side="left", padx=6)
        self.b_right = FlatButton(bar, "Cancel", self.close, "ghost", width=150)
        self.b_right.pack(side="left", padx=6)
        Platform.dark_titlebar(self.win, Theme.name == "Dark")
        self._last = time.perf_counter()
        self._shown_step = None
        self._show_step()
        self._tick()

    # ----- flow
    def _tick(self):
        try:
            if not self.win.winfo_exists():
                return
        except tk.TclError:
            return
        now = time.perf_counter()
        dt, self._last = min(0.1, now - self._last), now
        self.feed(dt)
        self.win.after(33, self._tick)

    def feed(self, dt, hands=None, brightness=None):
        """One update (the tick feeds the live camera; tests pass hands directly)."""
        if self.cal.key == "done":
            return
        app = self.app
        if hands is None:
            f = app.frame
            hands = list(f.hands) if (f is not None and not app.settings.paused) else []
        if brightness is None:
            brightness = getattr(app.tracker, "brightness", None)
            if brightness is None and hands:
                brightness = 128.0
        if app.settings.paused:
            self.live.configure(text="Gestures are off - turn them on (top right) to calibrate", fg=Theme.AMBER)
            return
        finished = self.cal.update(hands, brightness, dt)
        if self.cal.key == "range" and hands:
            h = max(hands, key=lambda x: x.size)
            self.trail.append((h.fx, h.fy))
            self.trail = self.trail[-160:]
        self._draw_viz(hands, brightness)
        if finished:
            Platform.beep(1000, 70)
            self._show_step()

    def skip(self):
        if self.cal.key != "done":
            self.cal.finish_step()
            self._show_step()

    def apply(self):
        changed = self.cal.apply(self.app.settings)
        for k, v in changed.items():
            self.app.set_setting(k, v)
        self.app.settings.save()
        self.app.ui.reload_page("settings")
        self.app.toast("Calibrated: pointer speed and hold time tuned to your hand", 3, "#30d158")
        self.app.log.add("notice", "Calibrated: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in changed.items()))
        self.close()
        return changed

    def redo(self):
        self.cal.reset()
        self.trail = []
        for w in self.results.winfo_children():
            w.destroy()
        self.results.pack_forget()
        self.viz.pack()
        self.live.pack(pady=(6, 0))
        self._show_step()

    def close(self):
        try:
            self.win.destroy()
        except tk.TclError:
            pass

    # ----- drawing
    def _draw_steps(self):
        c = self.steps
        c.delete("all")
        n = len(Calibrator.STEPS) - 1
        w = self.W - 80
        for k, name in enumerate(("Light", "Distance", "Range", "Steady")):
            x = (k + 0.5) * w / n
            done = k < self.cal.step
            cur = k == self.cal.step
            if k:
                c.create_line(x - w / n + 16, 12, x - 16, 12, fill=Theme.GREEN if done or cur else Theme.TRACK,
                              width=2)
            col = Theme.GREEN if done else Theme.ACCENT if cur else Theme.TRACK
            c.create_oval(x - 9, 3, x + 9, 21, fill=col if (done or cur) else Theme.CARD, outline=col, width=2)
            if done:
                c.create_line(x - 4, 12, x - 1, 15, x + 4, 9, fill="#ffffff", width=2, capstyle="round")
            c.create_text(x, 27, text=name, fill=Theme.TEXT if cur else Theme.MUTED, font=Theme.font(8, cur),
                          anchor="n")

    def _show_step(self):
        k = self.cal.key
        if k == self._shown_step:
            return
        self._shown_step = k
        self._draw_steps()
        title, text = self.TEXT[k]
        ic = self.ICON[k]
        img = HandIcons.get(ic, 72) if ic in HandIcons.POSES else Glyphs.get(
            "calibrate" if ic == "settings" else ic, 72, "#ffffff", Theme.GREEN if k == "done" else Theme.ACCENT,
            radius=0.23)
        self._img = img
        self.icon.configure(image=img)
        self.title.configure(text=title)
        self.body.configure(text=text)
        Anim.run(self.win, (id(self), "fade"), 0.35, lambda t: (
            self.title.configure(fg=blend(Theme.CARD, Theme.TEXT, t)),
            self.body.configure(fg=blend(Theme.CARD, Theme.MUTED, t))))
        if k == "done":
            self._show_results()

    def _show_results(self):
        self.viz.pack_forget()
        self.live.pack_forget()
        for w in self.results.winfo_children():
            w.destroy()
        self.results.pack(fill="x", padx=60, pady=(4, 0))
        colors = {"good": Theme.GREEN, "warn": Theme.AMBER, "bad": Theme.RED}
        names = {"light": "Light", "distance": "Distance", "range": "Movement", "steady": "Steadiness"}
        for key in ("light", "distance", "range", "steady"):
            val, text, level = self.cal.results.get(key, (None, "Skipped", "warn"))
            row = tk.Frame(self.results, bg=Theme.CARD)
            row.pack(fill="x", pady=4)
            dot = tk.Canvas(row, width=14, height=14, bg=Theme.CARD, highlightthickness=0)
            dot.create_oval(2, 2, 12, 12, fill=colors[level], outline="")
            dot.pack(side="left", anchor="n", pady=3)
            col = tk.Frame(row, bg=Theme.CARD)
            col.pack(side="left", padx=10, fill="x")
            make_label(col, names[key], 10, True, bg=Theme.CARD).pack(anchor="w")
            make_label(col, text, 9, color=Theme.MUTED, bg=Theme.CARD, wraplength=420, justify="left").pack(anchor="w")
        self.b_left.set_text("Redo")
        self.b_left.command = self.redo
        self.b_right.set_text("Apply")
        self.b_right.style = "primary"
        self.b_right.command = self.apply
        self.b_right._draw()

    def _draw_viz(self, hands, brightness):
        c, k = self.viz, self.cal.key
        c.delete("all")
        W, H = 360, 130
        h = max(hands, key=lambda x: x.size) if hands else None
        if k == "range":
            H = 0
        # step progress along the bottom
        p = self.cal.progress
        if H:
            c.create_polygon(round_poly(20, H - 10, W - 20, H - 4, 3), smooth=True, fill=Theme.TRACK, outline="")
        if p > 0.02 and H:
            c.create_polygon(round_poly(20, H - 10, 20 + (W - 40) * p, H - 4, 3), smooth=True,
                             fill=Theme.ACCENT, outline="")
        if k in ("light", "distance"):
            lo, hi, val = (55, 215, brightness) if k == "light" else (0.09, 0.32, h.size if h else None)
            vmax = 255 if k == "light" else 0.45
            x0, x1, y = 30, W - 30, 50
            c.create_polygon(round_poly(x0, y - 8, x1, y + 8, 8), smooth=True, fill=Theme.TRACK, outline="")
            gx0, gx1 = x0 + (x1 - x0) * lo / vmax, x0 + (x1 - x0) * hi / vmax
            c.create_polygon(round_poly(gx0, y - 8, gx1, y + 8, 8), smooth=True,
                             fill=blend(Theme.CARD, Theme.GREEN, 0.45), outline="")
            labels = ("dark", "good", "bright") if k == "light" else ("far", "good", "close")
            for txt, xx in zip(labels, (x0 + 18, (gx0 + gx1) / 2, x1 - 22)):
                c.create_text(xx, y + 24, text=txt, fill=Theme.FAINT, font=Theme.font(8))
            if val is not None:
                xv = x0 + (x1 - x0) * clamp(val / vmax)
                c.create_oval(xv - 11, y - 11, xv + 11, y + 11, fill="#ffffff", outline=Theme.ACCENT, width=3)
            self.live.configure(text=("Brightness %.0f" % val if k == "light" and val is not None else
                                      "Hand found - keep it there" if h else "Waiting for your hand..."),
                                fg=Theme.MUTED if (h or k == "light") else Theme.AMBER)
        elif k == "range":
            x0, y0, x1, y1 = W / 2 - 75, 2, W / 2 + 75, 114
            c.create_text(x1 + 8, y0 + 6, text="camera view", anchor="nw", fill=Theme.FAINT, font=Theme.font(8))
            c.create_rectangle(x0, y0, x1, y1, outline=Theme.TRACK, width=2)
            pts = [(x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy) for fx, fy in self.trail]
            if len(pts) > 1:
                c.create_line(*[v for p_ in pts for v in p_], fill=Theme.ACCENT, width=2, smooth=True)
            if pts:
                xs, ys = [p_[0] for p_ in pts], [p_[1] for p_ in pts]
                c.create_rectangle(min(xs), min(ys), max(xs), max(ys), outline=Theme.GREEN, dash=(3, 3))
                px, py = pts[-1]
                c.create_oval(px - 5, py - 5, px + 5, py + 5, fill=Theme.ACCENT, outline="")
            self.live.configure(text=f"Keep moving your fingertip around  ·  {int(p * 100)}%" if h
                                else "Point at the camera...",
                                fg=Theme.MUTED if h else Theme.AMBER)
        elif k == "steady":
            cx, cy = W / 2, 52
            c.create_oval(cx - 44, cy - 44, cx + 44, cy + 44, outline=Theme.TRACK, width=2)
            c.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill=Theme.FAINT, outline="")
            s = self.cal.samples["steady"][-40:]
            if s:
                mx = sum(q[0] for q in s) / len(s)
                my = sum(q[1] for q in s) / len(s)
                for q in s:
                    dx, dy = (q[0] - mx) / max(q[2], 0.05) * 160, (q[1] - my) / max(q[2], 0.05) * 160
                    c.create_oval(cx + dx - 2, cy + dy - 2, cx + dx + 2, cy + dy + 2, fill=Theme.ACCENT, outline="")
            self.live.configure(text="Nice and still..." if h else "Show your open hand...",
                                fg=Theme.MUTED if h else Theme.AMBER)


# ---------------------------------------------------------------- command palette
class CommandPalette:
    """Search everything AirDesk can do (Ctrl+K in the app, Ctrl+Alt+Space anywhere)."""
    W, H, ROWS = 640, 470, 9

    def __init__(self, app):
        self.app = app
        self.win = tk.Toplevel(app.root)
        self.win.title("AirDesk palette")
        self.win.overrideredirect(True)
        try:
            self.win.attributes("-topmost", True)
        except tk.TclError:
            pass
        self.win.configure(bg=Theme.BORDER)
        inner = tk.Frame(self.win, bg=Theme.CARD)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        top = tk.Frame(inner, bg=Theme.CARD)
        top.pack(fill="x", padx=18, pady=(16, 10))
        self._icon = Glyphs.get("search", 20, Theme.MUTED)
        tk.Label(top, image=self._icon, bg=Theme.CARD, bd=0).pack(side="left")
        self.query = tk.StringVar()
        self.entry = tk.Entry(top, textvariable=self.query, font=Theme.font(15), bg=Theme.CARD, fg=Theme.TEXT,
                              insertbackground=Theme.TEXT, relief="flat", bd=0, highlightthickness=0)
        self.entry.pack(side="left", fill="x", expand=True, padx=10)
        make_label(top, "esc", 9, color=Theme.FAINT, bg=Theme.CARD).pack(side="right")
        tk.Frame(inner, bg=Theme.BORDER, height=1).pack(fill="x")
        self.list = tk.Frame(inner, bg=Theme.CARD)
        self.list.pack(fill="both", expand=True, padx=8, pady=8)
        self.foot = make_label(inner, "↑ ↓ to move   ·   Enter to run   ·   type to search modes, "
                                      "actions, apps, snippets, pages", 8, color=Theme.FAINT, bg=Theme.CARD)
        self.foot.pack(pady=(0, 10))
        self.results, self.sel = [], 0
        self.query.trace_add("write", lambda *a: self._search())
        for seq, fn in (("<Escape>", lambda e: self.hide()), ("<Return>", lambda e: self.run_selected()),
                        ("<Down>", lambda e: self._move(1)), ("<Up>", lambda e: self._move(-1))):
            self.win.bind(seq, fn)
        self.win.withdraw()
        self.visible = False

    def show(self):
        r = self.app.root
        x = r.winfo_rootx() + max(0, (r.winfo_width() - self.W) // 2) if r.state() != "iconic" else \
            (self.app.screen[0] - self.W) // 2
        y = r.winfo_rooty() + 90 if r.state() != "iconic" else self.app.screen[1] // 5
        x, y = max(0, x), max(0, y)
        self.win.geometry(f"{self.W}x{self.H}+{x}+{y - 14}")
        self.query.set("")
        self._search()
        self.win.deiconify()
        self.win.lift()
        self.visible = True

        def step(t):
            self.win.geometry(f"+{x}+{int(y - 14 * (1 - t))}")
            try:
                self.win.attributes("-alpha", 0.2 + 0.8 * t)
            except tk.TclError:
                pass
        Anim.run(self.win, "palette", 0.22, step, Anim.out_cubic)
        try:
            self.win.focus_force()
            self.entry.focus_set()
        except tk.TclError:
            pass

    def hide(self):
        self.win.withdraw()
        self.visible = False

    def _search(self):
        self.results = self.app.commands.search(self.query.get(), self.ROWS)
        self.sel = 0
        self._draw()

    def _move(self, d):
        if self.results:
            self.sel = (self.sel + d) % len(self.results)
            self._draw()

    def _draw(self):
        for w in self.list.winfo_children():
            w.destroy()
        if not self.results:
            make_label(self.list, "No matches", 11, color=Theme.FAINT, bg=Theme.CARD).pack(pady=30)
            return
        for i, c in enumerate(self.results):
            on = i == self.sel
            bg = Theme.ACCENT if on else Theme.CARD
            row = tk.Frame(self.list, bg=bg, cursor="hand2")
            row.pack(fill="x", pady=1)
            t = tk.Label(row, text=c.title, font=Theme.font(11, on), fg="#ffffff" if on else Theme.TEXT, bg=bg,
                         anchor="w", padx=12, pady=7)
            t.pack(side="left")
            k = tk.Label(row, text=c.kind, font=Theme.font(9), fg="#e6f0ff" if on else Theme.FAINT, bg=bg, padx=12)
            k.pack(side="right")
            for w in (row, t, k):
                w.bind("<Button-1>", lambda e, i=i: (setattr(self, "sel", i), self.run_selected()))

    def run_selected(self):
        if not self.results:
            return
        cmd = self.results[self.sel]
        self.hide()
        try:
            cmd.run()
            self.app.log.add("action", f"Palette: {cmd.title}")
        except Exception as e:
            traceback.print_exc()
            self.app.toast(f"Could not run: {e}", 3, "#ff453a")


# ---------------------------------------------------------------- compact floating widget
class MiniWidget:
    """Small always-on-top pill: current mode, what your hand is doing, on/off, open AirDesk."""
    W, H = 330, 68
    KEY = "#010203"

    def __init__(self, app):
        self.app = app
        self.win = tk.Toplevel(app.root)
        self.win.title("AirDesk widget")
        self.win.overrideredirect(True)
        try:
            self.win.attributes("-topmost", True)
            if Platform.WIN:
                self.win.attributes("-transparentcolor", self.KEY)
        except tk.TclError:
            pass
        bg = self.KEY if Platform.WIN else Theme.CARD
        sw, sh = app.screen
        self.win.geometry(f"{self.W}x{self.H}+{sw - self.W - 24}+{sh - self.H - 70}")
        self.c = tk.Canvas(self.win, width=self.W, height=self.H, bg=bg, highlightthickness=0, bd=0)
        self.c.pack()
        self.c.create_polygon(round_poly(1, 1, self.W - 1, self.H - 1, 22), smooth=True, fill=Theme.CARD,
                              outline=Theme.BORDER)
        self.icon_item = self.c.create_image(16, self.H / 2, anchor="w")
        self.t1 = self.c.create_text(64, self.H / 2 - 10, anchor="w", fill=Theme.TEXT, font=Theme.font(11, True))
        self.t2 = self.c.create_text(64, self.H / 2 + 10, anchor="w", fill=Theme.MUTED, font=Theme.font(9))
        self.power = Toggle(self.c, not app.settings.paused, lambda v: app.set_paused(not v))
        self.power.configure(bg=Theme.CARD)
        self.c.create_window(self.W - 96, self.H / 2, window=self.power, anchor="w")
        self.expand = FlatButton(self.c, "↗", lambda: app.show_window("dashboard"), "ghost", width=32,
                                 height=32, size=11, bg=Theme.CARD)
        self.c.create_window(self.W - 44, self.H / 2, window=self.expand, anchor="w")
        self.c.bind("<ButtonPress-1>", self._grab)
        self.c.bind("<B1-Motion>", self._drag)
        self.c.bind("<Double-Button-1>", lambda e: app.show_window("dashboard"))
        self.visible = False
        self._key = None
        self.win.withdraw()

    def _grab(self, e):
        self._dx, self._dy = e.x, e.y

    def _drag(self, e):
        x = self.win.winfo_x() + e.x - self._dx
        y = self.win.winfo_y() + e.y - self._dy
        self.win.geometry(f"+{x}+{y}")

    def show(self):
        self.win.deiconify()
        self.win.lift()
        self.visible = True
        self.refresh(force=True)

    def hide(self):
        self.win.withdraw()
        self.visible = False

    def refresh(self, force=False):
        app = self.app
        m, f = app.mode, app.frame
        label = f.label if f is not None else "NONE"
        paused = app.settings.paused
        key = (m.key, label, paused)
        if key == self._key and not force:
            return
        self._key = key
        icon = Glyphs.get(MODE_GLYPH.get(m.key, "home"), 36, "#ffffff", Theme.FAINT if paused else m.color)
        self._icon = icon
        self.c.itemconfigure(self.icon_item, image=icon)
        self.c.itemconfigure(self.t1, text="Paused" if paused else m.title.split(" ")[0].title() + " mode")
        hand = "No hand" if label == "NONE" else ("Relaxed hand" if label == "-" else label.replace("_", " ").title())
        self.c.itemconfigure(self.t2, text="Gestures are off" if paused else hand)
        if self.power.value == paused:
            self.power.set(not paused)


# ---------------------------------------------------------------- welcome tour
class WelcomeTour:
    SLIDES = [
        ("app", "Welcome to AirDesk",
         "Control your computer with small, relaxed hand gestures. Everything runs on this PC - "
         "your camera video never leaves it."),
        ("gestures", "Set up your camera",
         "Sit 40 to 80 cm from the webcam with light on your hands. Your arm can rest on the desk: "
         "AirDesk only needs small finger movements."),
        ("access", "Move and click",
         "In Access mode, point like a finger-gun to move the cursor, tap your thumb down to click, "
         "and move two fingers up or down to scroll."),
        ("BOTH_OPEN", "Switch modes",
         "Show both hands open and hold still to open the mode switcher. Thumbs up or down to move, "
         "make a fist to choose. Or turn on Auto mode and AirDesk follows the app you use."),
        ("shortcuts", "Shortcuts that always work",
         "Ctrl+Alt+G  gestures on / off\nCtrl+Alt+Space  search everything\nCtrl+Alt+M  mode switcher\n"
         "Ctrl+K  search inside AirDesk"),
        ("calibrate", "Tune it to your hand",
         "Next, a 15 second calibration checks your light and distance and sets the pointer speed for "
         "your hand. Then practise on the Learn page and try the Accuracy Test."),
    ]

    def __init__(self, app):
        self.app = app
        self.i = 0
        self.win = tk.Toplevel(app.root)
        self.win.title("AirDesk - Welcome")
        self.win.configure(bg=Theme.CARD)
        self.win.resizable(False, False)
        w, h = 560, 470
        r = app.root
        x = r.winfo_rootx() + max(0, (r.winfo_width() - w) // 2)
        y = r.winfo_rooty() + max(0, (r.winfo_height() - h) // 2)
        self.win.geometry(f"{w}x{h}+{max(0, x)}+{max(0, y)}")
        try:
            self.win.transient(r)
        except tk.TclError:
            pass
        self.win.protocol("WM_DELETE_WINDOW", self.finish)
        self.icon = tk.Label(self.win, bg=Theme.CARD, bd=0)
        self.icon.pack(pady=(36, 14))
        self.title = tk.Label(self.win, font=Theme.title(22), fg=Theme.TEXT, bg=Theme.CARD, bd=0)
        self.title.pack()
        self.body = make_label(self.win, "", 11, color=Theme.MUTED, bg=Theme.CARD, wraplength=440, justify="center")
        self.body.pack(pady=(12, 0))
        self.dots = tk.Canvas(self.win, width=120, height=12, bg=Theme.CARD, highlightthickness=0)
        self.dots.pack(side="bottom", pady=(0, 18))
        bar = tk.Frame(self.win, bg=Theme.CARD)
        bar.pack(side="bottom", pady=(0, 14))
        self.b_back = FlatButton(bar, "Back", self.back, "ghost", width=100)
        self.b_back.pack(side="left", padx=6)
        self.b_next = FlatButton(bar, "Continue", self.next, "primary", width=150)
        self.b_next.pack(side="left", padx=6)
        Platform.dark_titlebar(self.win, Theme.name == "Dark")
        self._show()

    def _show(self):
        key, title, body = self.SLIDES[self.i]
        if key == "app":
            img = make_app_icon(84)
        elif key in HandIcons.POSES or key == "BOTH_OPEN":
            img = HandIcons.get(key, 84)
        else:
            img = Glyphs.get(key, 84, "#ffffff", Theme.ACCENT, radius=0.23)
        self._img = img
        self.icon.configure(image=img)
        self.title.configure(text=title)
        self.body.configure(text=body)
        last = self.i == len(self.SLIDES) - 1
        self.b_next.set_text("Calibrate Now" if last else "Continue")
        self.b_back.set_text("Back" if self.i else "Skip")
        # text fades in, the icon drops in, the page dot stretches across to its new place
        d0 = getattr(self, "_dot", float(self.i))
        tgt = float(self.i)

        def step(t):
            self.title.configure(fg=blend(Theme.CARD, Theme.TEXT, t))
            self.body.configure(fg=blend(Theme.CARD, Theme.MUTED, t))
            self.icon.pack_configure(pady=(int(24 + 12 * t), int(26 - 12 * t)))
            self._dot = d0 + (tgt - d0) * t
            self._draw_dots(abs(tgt - d0) * math.sin(math.pi * t))
        Anim.run(self.win, (id(self), "slide"), 0.4, step, Anim.out_cubic)

    def _draw_dots(self, stretch=0.0):
        self.dots.delete("all")
        n = len(self.SLIDES)
        x0 = 60 - n * 9
        for k in range(n):
            self.dots.create_oval(x0 + k * 18, 2, x0 + k * 18 + 8, 10, fill=Theme.TRACK, outline="")
        cx = x0 + self._dot * 18 + 4
        w = 4 + 9 * stretch
        self.dots.create_polygon(round_poly(cx - w, 2, cx + w, 10, 4), smooth=True, fill=Theme.ACCENT, outline="")

    def next(self):
        if self.i < len(self.SLIDES) - 1:
            self.i += 1
            self._show()
        else:
            self.finish()
            self.app.show_window("learn")
            self.app.ui.open_calibration()

    def back(self):
        if self.i == 0:
            self.finish()
        else:
            self.i -= 1
            self._show()

    def finish(self):
        self.app.settings.onboarded = True
        self.app.settings.save()
        try:
            self.win.destroy()
        except tk.TclError:
            pass


class SidebarItem(tk.Canvas):
    """Drawer row: icon + label. Hover fades in, the selected pill grows in, rows slide in on open."""
    W, H = 236, 40

    def __init__(self, parent, key, text, command):
        super().__init__(parent, width=self.W, height=self.H, bg=parent.cget("bg"), highlightthickness=0, bd=0,
                         cursor="hand2")
        self.key, self.text, self.command = key, text, command
        self.selected = self._hover = False
        self._h = self._s = 0.0            # hover / selected amounts (animated)
        self._off = 0.0                    # slide-in offset in pixels
        self._alpha = 1.0                  # text fade for the slide-in
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: self._set_hover(False))
        self.bind("<Button-1>", lambda e: self.command(self.key))
        self._draw()

    def _tween(self, name, attr, target, secs, ease=None):
        a0 = getattr(self, attr)

        def step(t):
            setattr(self, attr, a0 + (target - a0) * t)
            self._draw()
        Anim.run(self, (id(self), name), secs, step, ease)

    def _set_hover(self, v):
        self._hover = v
        self._tween("h", "_h", 1.0 if v else 0.0, 0.14 if v else 0.26)

    def set_selected(self, v, animate=True):
        if v != self.selected:
            self.selected = v
            if animate:
                self._tween("s", "_s", 1.0 if v else 0.0, 0.34 if v else 0.18, Anim.out_quint)
            else:
                self._s = 1.0 if v else 0.0
                self._draw()

    def reveal(self, delay):
        """Slide in from the left with a fade (used when the drawer opens)."""
        self._off, self._alpha = -18.0, 0.0
        self._draw()

        def step(t):
            self._off, self._alpha = -18.0 * (1 - t), t
            self._draw()
        Anim.run(self, (id(self), "rv"), 0.36, step, Anim.out_cubic, delay=delay)

    def _draw(self):
        self.delete("all")
        W, H, o = self.W, self.H, self._off
        bg = self.cget("bg")
        if self._h > 0.01 and self._s < 0.99:
            self.create_polygon(round_poly(2 + o, 2, W - 2 + o, H - 2, 10), smooth=True,
                                fill=blend(bg, Theme.FILL, self._h), outline="")
        if self._s > 0.01:
            s = self._s
            x1 = 2 + (W - 4) * (0.55 + 0.45 * s)
            self.create_polygon(round_poly(2 + o, 2, x1 + o, H - 2, 10), smooth=True,
                                fill=blend(bg, Theme.ACCENT, min(1.0, s * 1.4)), outline="")
        sel = self._s > 0.5
        fg = blend(bg, "#ffffff" if sel else Theme.TEXT, self._alpha)
        icon = Glyphs.get(self.key, 18, "#ffffff" if sel else Theme.ACCENT)
        self.create_image(16 + o + 2 * self._h * (not sel), H / 2, image=icon, anchor="w")
        self._icon = icon
        self.create_text(46 + o + 2 * self._h * (not sel), H / 2, text=self.text, anchor="w", fill=fg,
                         font=Theme.font(10, sel))


class MenuButton(tk.Canvas):
    """The three-line menu button. It morphs into an X while the drawer is open."""
    S = 40

    def __init__(self, parent, command):
        super().__init__(parent, width=self.S, height=self.S, bg=parent.cget("bg"), highlightthickness=0,
                         bd=0, cursor="hand2")
        self.command = command
        self.p = 0.0            # 0 = three lines, 1 = X
        self._h = 0.0
        self.bind("<Enter>", lambda e: self._hover(True))
        self.bind("<Leave>", lambda e: self._hover(False))
        self.bind("<Button-1>", lambda e: self.command())
        self._draw()

    def _hover(self, v):
        h0, h1 = self._h, 1.0 if v else 0.0
        Anim.run(self, (id(self), "h"), 0.15, lambda t: (setattr(self, "_h", h0 + (h1 - h0) * t), self._draw()))

    def set_open(self, v):
        p0, p1 = self.p, 1.0 if v else 0.0

        def step(t):
            self.p = p0 + (p1 - p0) * t
            self._draw()
        Anim.run(self, (id(self), "p"), 0.38, step, Anim.out_back if v else Anim.out_cubic)

    def _draw(self):
        self.delete("all")
        S, p = self.S, self.p
        if self._h > 0.01:
            self.create_oval(2, 2, S - 2, S - 2, fill=blend(self.cget("bg"), Theme.FILL, self._h), outline="")
        c, L = S / 2, 8.5
        lerp = lambda a, b: a + (b - a) * p
        col = Theme.TEXT
        # top line -> "\" , bottom line -> "/" , middle line shrinks away
        self.create_line(c - L, lerp(c - 6, c - 6.5), c + L, lerp(c - 6, c + 6.5),
                         fill=col, width=2.2, capstyle="round") if False else None
        x0, y0, x1, y1 = lerp(c - L, c - 6.5), lerp(c - 6, c - 6.5), lerp(c + L, c + 6.5), lerp(c - 6, c + 6.5)
        self.create_line(x0, y0, x1, y1, fill=col, width=2.2, capstyle="round")
        x0, y0, x1, y1 = lerp(c - L, c - 6.5), lerp(c + 6, c + 6.5), lerp(c + L, c + 6.5), lerp(c + 6, c - 6.5)
        self.create_line(x0, y0, x1, y1, fill=col, width=2.2, capstyle="round")
        if p < 0.98:
            half = L * (1 - p)
            self.create_line(c - half + 3 * p, c, c + half - 3 * p, c, fill=col, width=2.2, capstyle="round")


class MainWindow:
    PAGES = [("dashboard", "Dashboard", DashboardPage), ("activity", "Activity", ActivityPage),
             ("gestures", "Gestures", GesturesPage), ("shortcuts", "Shortcuts", ShortcutsPage),
             ("tools", "Tools", ToolsPage), ("study", "Study", StudyPage), ("learn", "Learn", LearnPage),
             ("test", "Accuracy Test", TestPage), ("settings", "Settings", SettingsPage)]
    GROUPS = [("", ["dashboard", "activity"]), ("Control", ["gestures", "shortcuts"]),
              ("Productivity", ["tools", "study"]), ("Practice", ["learn", "test"]), ("", ["settings"])]
    TOP = 60            # top bar height
    DRAWER = 268        # drawer width

    def __init__(self, app):
        self.app = app
        r = app.root
        Theme.apply(getattr(app.settings, "theme", "Light"))
        Theme.pick_fonts(r)
        r.title("AirDesk")
        r.geometry("1260x760+30+20")
        r.minsize(1080, 680)
        try:
            self._icon = make_app_icon()
            r.iconphoto(True, self._icon)
        except Exception:
            pass
        self.current = None
        self.palette = self.widget = self.welcome = None
        self.calibration = None
        self.drawer_open = False
        self._dx = 0.0          # drawer position 0 (hidden) .. 1 (open)
        self._build()
        r.bind_all("<Button-1>", self._click_anywhere, add="+")
        r.bind("<Escape>", lambda e: self.close_drawer(), add="+")
        r.bind("<Control-b>", self._ctrl_b, add="+")
        self._fade_in()

    # ----- building
    def _build(self):
        app, r = self.app, self.app.root
        r.configure(bg=Theme.BG)
        self._style()
        self.drawer_open, self._dx = False, 0.0

        # top bar
        self.bar = tk.Frame(r, bg=Theme.BG, height=self.TOP)
        self.bar.pack(side="top", fill="x")
        self.bar.pack_propagate(False)
        self._bar_line = tk.Frame(r, bg=Theme.BORDER, height=1)
        self._bar_line.pack(side="top", fill="x")
        bar = self.bar
        self.menu_btn = MenuButton(bar, self.toggle_drawer)
        self.menu_btn.pack(side="left", padx=(14, 6))
        self._logo = make_app_icon(28)
        tk.Label(bar, image=self._logo, bg=Theme.BG, bd=0).pack(side="left", padx=(2, 8))
        self.wordmark = tk.Label(bar, text="AIRDESK" if Theme.DISPLAY else "AirDesk", font=Theme.title(17),
                                 fg=Theme.TEXT, bg=Theme.BG, bd=0)
        self.wordmark.pack(side="left")
        self.crumb = tk.Label(bar, text="", font=Theme.display(13), fg=Theme.MUTED, bg=Theme.BG, bd=0)

        right = tk.Frame(bar, bg=Theme.BG)
        right.pack(side="right", padx=18)
        self.power = Toggle(right, not app.settings.paused, lambda v: app.set_paused(not v))
        self.power.pack(side="right")
        make_label(right, "Gestures", 10, True, bg=Theme.BG).pack(side="right", padx=(16, 8))
        chip = tk.Canvas(right, width=150, height=30, bg=Theme.BG, highlightthickness=0)
        chip.pack(side="right")
        self._chip_canvas = chip
        self.mode_dot = tk.Canvas(chip, width=10, height=10, bg=Theme.FILL, highlightthickness=0)
        self.mode_chip = make_label(chip, "Home", 9, True, color=Theme.TEXT, bg=Theme.FILL)

        self.search = tk.Canvas(bar, width=300, height=34, bg=Theme.BG, highlightthickness=0, cursor="hand2")
        self.search.pack(side="right", padx=(0, 16))
        self._search_icon = Glyphs.get("search", 14, Theme.MUTED)
        self._search_h = 0.0
        self.search.bind("<Enter>", lambda e: self._search_hover(True))
        self.search.bind("<Leave>", lambda e: self._search_hover(False))
        self.search.bind("<Button-1>", lambda e: self.open_palette())
        self._draw_search()

        # page area
        self.content = tk.Frame(r, bg=Theme.BG)
        self.content.pack(side="top", fill="both", expand=True)
        self.pages = {key: cls(self.content, app) for key, _, cls in self.PAGES}

        # drawer (floats over the pages)
        self.drawer = tk.Frame(r, bg=Theme.SIDEBAR, width=self.DRAWER)
        self.drawer.pack_propagate(False)
        self._shadow = tk.Canvas(r, width=18, highlightthickness=0, bd=0, bg=Theme.BG)
        self._build_drawer()

        page = self.current or "dashboard"
        self.current = None
        self.show_page(page, animate=False)
        self._last_chip = None
        self._chip_color = None
        r.after(60, lambda: Platform.dark_titlebar(r, Theme.name == "Dark"))

    def _build_drawer(self):
        side, app = self.drawer, self.app
        head = tk.Frame(side, bg=Theme.SIDEBAR)
        head.pack(fill="x", padx=22, pady=(22, 10))
        tk.Label(head, text="MENU" if Theme.DISPLAY else "Menu", font=Theme.title(13), fg=Theme.MUTED,
                 bg=Theme.SIDEBAR, bd=0).pack(side="left")
        make_label(head, "Ctrl B", 8, color=Theme.FAINT, bg=Theme.SIDEBAR).pack(side="right")
        self.nav = {}
        self._drawer_rows = []
        titles = {k: t for k, t, _ in self.PAGES}
        for group, keys in self.GROUPS:
            if group:
                lab = tk.Label(side, text=group.upper(), font=Theme.display(9, True), fg=Theme.FAINT,
                               bg=Theme.SIDEBAR, bd=0)
                lab.pack(anchor="w", padx=24, pady=(12, 3))
            for key in keys:
                item = SidebarItem(side, key, titles[key], self._nav_click)
                item.pack(padx=16, pady=1)
                self.nav[key] = item
                self._drawer_rows.append(item)
        bottom = tk.Frame(side, bg=Theme.SIDEBAR)
        bottom.pack(side="bottom", fill="x", padx=16, pady=18)
        FlatButton(bottom, "Quit AirDesk", app.quit, "danger", width=self.DRAWER - 32, height=34).pack()
        make_label(bottom, "Version 6.0  ·  Runs fully offline", 8, color=Theme.FAINT,
                   bg=Theme.SIDEBAR).pack(pady=(10, 0))

    def rebuild(self):
        """Switch theme: rebuild every page with the new colours (keeps the current page)."""
        self.save_notes()
        for w in (self.bar, self._bar_line, self.content, self.drawer, self._shadow):
            w.destroy()
        for attr in ("palette", "widget"):
            obj = getattr(self, attr)
            if obj is not None:
                obj.win.destroy()
                setattr(self, attr, None)
        self._build()

    # ----- top bar bits
    def _search_hover(self, v):
        h0, h1 = self._search_h, 1.0 if v else 0.0

        def step(t):
            self._search_h = h0 + (h1 - h0) * t
            self._draw_search()
        Anim.run(self.search, "search-h", 0.16, step)

    def _draw_search(self):
        c, h = self.search, self._search_h
        c.delete("all")
        c.create_polygon(round_poly(1, 1, 299, 33, 11), smooth=True,
                         fill=blend(Theme.FILL, Theme.FILL_HOVER, h), outline="")
        c.create_image(14 + 2 * h, 17, image=self._search_icon, anchor="w")
        c.create_text(36 + 2 * h, 17, text="Search or run a command", anchor="w", fill=Theme.MUTED,
                      font=Theme.font(10))
        c.create_polygon(round_poly(240, 8, 290, 26, 6), smooth=True, fill=Theme.CARD, outline="")
        c.create_text(265, 17, text="Ctrl K", fill=Theme.FAINT, font=Theme.font(8))

    def _draw_chip(self, text, color):
        c = self._chip_canvas
        f = tkfont.Font(family=Theme.FONT, size=9, weight="bold")
        w = f.measure(text) + 40
        c.configure(width=w)
        c.delete("all")
        c.create_polygon(round_poly(0, 2, w, 28, 13), smooth=True, fill=Theme.FILL, outline="")
        c.create_oval(13, 11, 21, 19, fill=color, outline="")
        c.create_text(28, 15, text=text, anchor="w", fill=Theme.TEXT, font=f)
        self.mode_chip.configure(text=text)
        self.mode_dot.delete("all")
        self.mode_dot.create_oval(1, 1, 9, 9, fill=color, outline="")

    def _chip_pulse(self, color):
        """Soft ring that grows out of the mode dot when the mode changes."""
        c = self._chip_canvas

        def step(t):
            c.delete("ring")
            r = 4 + 9 * t
            c.create_oval(17 - r, 15 - r, 17 + r, 15 + r, outline=blend(color, Theme.FILL, t), width=2, tags="ring")
        Anim.run(c, "chip-pulse", 0.6, step, Anim.out_cubic, done=lambda: c.delete("ring"))

    # ----- drawer
    def toggle_drawer(self):
        if self.drawer_open:
            self.close_drawer()
        else:
            self.open_drawer()

    def _place_drawer(self):
        W = self.DRAWER
        x = int(-W - 18 + (W + 18) * self._dx)
        top = self.TOP + 1
        self.drawer.place(x=x, y=top, width=W, relheight=1, height=-top)
        self._shadow.place(x=x + W, y=top, width=18, relheight=1, height=-top)

    def _draw_shadow(self):
        c = self._shadow
        c.delete("all")
        base = Theme.BG
        dark = shade(base, 0.16) if Theme.name == "Light" else shade(base, 0.5)
        for i in range(18):
            t = (i / 17) ** 0.6
            c.create_line(i, 0, i, 4000, fill=blend(dark, base, t))

    def open_drawer(self):
        if self.drawer_open:
            return
        self.drawer_open = True
        self.menu_btn.set_open(True)
        self._draw_shadow()
        self._place_drawer()
        self.drawer.lift()
        tk.Misc.lift(self._shadow)              # (Canvas.lift would raise a canvas item instead)
        for i, row in enumerate(self._drawer_rows):
            row.reveal(0.04 + i * 0.028)
        d0 = self._dx

        def step(t):
            self._dx = d0 + (1 - d0) * t
            self._place_drawer()
        Anim.run(self.drawer, "drawer", 0.34, step, Anim.out_quint)

    def close_drawer(self):
        if not self.drawer_open:
            return
        self.drawer_open = False
        self.menu_btn.set_open(False)
        d0 = self._dx

        def step(t):
            self._dx = d0 * (1 - t)
            self._place_drawer()

        def done():
            self.drawer.place_forget()
            self._shadow.place_forget()
        Anim.run(self.drawer, "drawer", 0.24, step, Anim.in_out, done)

    def _nav_click(self, key):
        self.show_page(key)
        self.app.root.after(90, self.close_drawer)       # let the selection animate first

    def _click_anywhere(self, e):
        """Clicking outside the open drawer closes it (like any app's side menu)."""
        if not self.drawer_open:
            return
        w = e.widget
        try:
            while w is not None:
                if w in (self.drawer, self.menu_btn):
                    return
                w = w.master
        except Exception:
            return
        self.close_drawer()

    def _ctrl_b(self, e):
        if isinstance(e.widget, (tk.Text, tk.Entry)):
            return None                    # Ctrl+B inside a text box keeps its normal meaning
        self.toggle_drawer()
        return "break"

    def _fade_in(self):
        r = self.app.root
        try:
            r.attributes("-alpha", 0.0)
        except tk.TclError:
            return

        def step(t):
            r.attributes("-alpha", 0.15 + 0.85 * t)
        Anim.run(r, "window-fade", 0.35, step, Anim.out_cubic, delay=0.05)

    def reload_page(self, key):
        """Rebuild one page (e.g. Settings after calibration changed its values)."""
        old = self.pages.get(key)
        if old is None:
            return
        cls = dict((k, c) for k, _, c in self.PAGES)[key]
        self.pages[key] = cls(self.content, self.app)
        if self.current == key:
            old.place_forget()
            self.pages[key].place(x=0, y=0, relwidth=1, relheight=1)
            self.pages[key].on_show()
        old.destroy()

    def open_calibration(self):
        self.close_drawer()
        try:
            if self.calibration is not None and self.calibration.win.winfo_exists():
                self.calibration.win.lift()
                return self.calibration
        except (tk.TclError, AttributeError):
            pass
        self.calibration = CalibrationWizard(self.app)
        return self.calibration

    # ----- extra windows
    def open_palette(self):
        self.close_drawer()
        if self.palette is None:
            self.palette = CommandPalette(self.app)
        self.palette.show()

    def show_widget(self):
        if self.widget is None:
            self.widget = MiniWidget(self.app)
        self.widget.show()

    def hide_widget(self):
        if self.widget is not None and self.widget.visible:
            self.widget.hide()

    def refresh_widget(self, force=False):
        if self.widget is not None and self.widget.visible:
            self.widget.refresh(force)

    def show_welcome(self, force=False):
        if self.app.settings.onboarded and not force:
            return
        try:
            if self.welcome is not None and self.welcome.win.winfo_exists():
                self.welcome.win.lift()
                return
        except tk.TclError:
            pass
        self.welcome = WelcomeTour(self.app)

    def save_notes(self):
        page = getattr(self, "pages", {}).get("tools")
        if page is not None:
            try:
                page.save_notes()
            except tk.TclError:
                pass

    def _style(self):
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure("Apple.TCombobox", fieldbackground=Theme.CARD_HI, background=Theme.CARD_HI,
                     foreground=Theme.TEXT, arrowcolor=Theme.MUTED, bordercolor=Theme.BORDER,
                     lightcolor=Theme.CARD_HI, darkcolor=Theme.CARD_HI, padding=6, relief="flat")
        st.map("Apple.TCombobox", fieldbackground=[("readonly", Theme.CARD_HI), ("focus", Theme.CARD_HI)],
               foreground=[("readonly", Theme.TEXT)], bordercolor=[("focus", Theme.ACCENT)])
        st.layout("Slim.Vertical.TScrollbar",
                  [("Vertical.Scrollbar.trough", {"children": [("Vertical.Scrollbar.thumb",
                                                                {"expand": "1", "sticky": "nswe"})],
                                                  "sticky": "ns"})])
        st.configure("Slim.Vertical.TScrollbar", troughcolor=Theme.BG, background=Theme.FILL_HOVER,
                     bordercolor=Theme.BG, lightcolor=Theme.FILL_HOVER, darkcolor=Theme.FILL_HOVER,
                     arrowsize=7, gripcount=0)
        r = self.app.root
        r.option_add("*TCombobox*Listbox.background", Theme.CARD)
        r.option_add("*TCombobox*Listbox.foreground", Theme.TEXT)
        r.option_add("*TCombobox*Listbox.selectBackground", Theme.ACCENT)
        r.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        r.option_add("*TCombobox*Listbox.font", Theme.font(10))

    def show_page(self, key, animate=True):
        if key not in self.pages:
            return
        if key == self.current:
            self.close_drawer()
            return
        old = self.current
        if old:
            if old == "tools":
                self.save_notes()
            self.pages[old].place_forget()
        self.current = key
        page = self.pages[key]
        order = [k for k, _, _ in self.PAGES]
        sign = 1 if old is None or order.index(key) >= order.index(old) else -1
        if animate and old is not None:
            # the new page glides in from the side it lives on
            def step(t):
                page.place(x=int(sign * 46 * (1 - t)), y=0, relwidth=1, relheight=1)
            Anim.run(self.content, "page", 0.42, step, Anim.out_quint)
        else:
            Anim.cancel("page")
            page.place(x=0, y=0, relwidth=1, relheight=1)
        page.on_show()
        for k, item in self.nav.items():
            item.set_selected(k == key, animate)
        title = dict((k, t) for k, t, _ in self.PAGES)[key]
        self.crumb.configure(text=title.upper() if Theme.DISPLAY else title)
        if animate and old is not None:
            fg0, fg1 = Theme.BG, Theme.MUTED
            Anim.run(self.crumb, "crumb", 0.4, lambda t: self.crumb.configure(fg=blend(fg0, fg1, t)))

    def refresh(self, vision, f, status):
        app = self.app
        visible = app.root.state() != "iconic"
        app.tracker.preview_wanted = visible and self.current == "dashboard"
        if visible:
            self.pages[self.current].refresh(vision, f, status)
        key = (app.mode.key, app.settings.paused)
        if key != self._last_chip:
            self._last_chip = key
            m = app.mode
            text = "Paused" if app.settings.paused else m.title.split(" ")[0].title() + " mode"
            color = Theme.FAINT if app.settings.paused else m.color
            first = getattr(self, "_chip_color", None) is None
            self._draw_chip(text, color)
            if not first and color != self._chip_color:
                self._chip_pulse(color)
            self._chip_color = color
            if self.power.value == app.settings.paused:
                self.power.set(not app.settings.paused)


# =====================================================================
#                      SELF-TEST (no camera needed)
# =====================================================================
def synth_landmarks(fingers=(1, 1, 1, 1), thumb="out", cx=0.5, cy=0.55, scale=0.18):
    """Build 21 landmarks of an upright hand for testing the recognizer."""
    L = np.zeros((21, 2))
    bases = {5: (-0.35, -0.95), 9: (0.0, -1.0), 13: (0.32, -0.95), 17: (0.62, -0.8)}
    lens = {5: (0.45, 0.28, 0.25), 9: (0.5, 0.3, 0.27), 13: (0.46, 0.28, 0.25), 17: (0.36, 0.2, 0.2)}
    for k, m in enumerate((5, 9, 13, 17)):
        x0, y0 = bases[m]
        l1, l2, l3 = lens[m]
        L[m] = (x0, y0)
        if fingers[k]:
            L[m + 1], L[m + 2], L[m + 3] = (x0, y0 - l1), (x0, y0 - l1 - l2), (x0, y0 - l1 - l2 - l3)
        else:
            L[m + 1] = (x0, y0 - l1 * 0.8)
            L[m + 2] = (x0, y0 - l1 * 0.8 + 0.25)
            L[m + 3] = (x0, y0 - l1 * 0.8 + 0.40)
    L[1] = (-0.35, -0.2)
    pts = {"out": [(-0.65, -0.45), (-0.95, -0.65), (-1.25, -0.85)],
           "up": [(-0.55, -0.45), (-0.6, -0.85), (-0.62, -1.45)],
           "down": [(-0.55, -0.35), (-0.6, 0.05), (-0.62, 0.55)],
           "tuck": [(-0.4, -0.4), (-0.25, -0.5), (-0.1, -0.35)],
           "press": [(-0.55, -0.45), (-0.58, -0.7), (-0.5, -0.85)]}
    L[2], L[3], L[4] = pts["out" if thumb in ("pinch", "midpinch") else thumb]
    if thumb == "midpinch":
        L[4] = L[12] + (0.05, 0.05)
    if thumb == "pinch":
        L[4] = L[8] + (0.05, 0.05)
    return L * scale + np.array([cx, cy + 0.5 * scale])


def _check(name, cond, detail=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


def selftest():
    import tempfile
    ok = True
    print("AirDesk self-test (logic, no window needed)")

    # 1) gesture recognition
    rec = GestureRecognizer()
    cases = [((1, 1, 1, 1), "out", "OPEN"), ((0, 0, 0, 0), "tuck", "FIST"),
             ((1, 0, 0, 0), "tuck", "POINT"), ((1, 1, 0, 0), "tuck", "PEACE"),
             ((1, 1, 1, 0), "tuck", "THREE"), ((1, 0, 0, 1), "tuck", "ROCK"),
             ((0, 0, 0, 0), "up", "THUMBS_UP"), ((0, 0, 0, 0), "down", "THUMBS_DOWN"),
             ((1, 1, 1, 1), "pinch", "PINCH"), ((0, 0, 0, 0), "out", "FIST")]
    for fingers, thumb, want in cases:
        got = rec.analyze(synth_landmarks(fingers, thumb)).label
        ok &= _check(f"gesture {want}", got == want, f"(got {got})")
    big = rec.analyze(synth_landmarks(scale=0.3)).label == "OPEN"
    sideways = rec.analyze(synth_landmarks(cx=0.2, cy=0.3, scale=0.1)).label == "OPEN"
    ok &= _check("size/position independent", big and sideways)

    # 2) engine: hold fires once, motion prevents it, swipes work
    st = Settings()
    eng = GestureEngine(st)
    fist = rec.analyze(synth_landmarks((0, 0, 0, 0), "tuck"))
    fired, t = [], 0.0
    for _ in range(80):
        t += 0.033
        fired += eng.update(VisionState([fist]), 0.033, t, (1920, 1080)).events
    ok &= _check("FIST hold fires exactly once", fired == ["FIST"], str(fired))
    eng = GestureEngine(st)
    fired, t = [], 0.0
    for i in range(80):
        t += 0.033
        h = rec.analyze(synth_landmarks((0, 0, 0, 0), "tuck", cx=0.3 + 0.004 * (i % 60)))
        fired += eng.update(VisionState([h]), 0.033, t, (1920, 1080)).events
    ok &= _check("moving fist does not fire", fired == [], str(fired))
    for want, dx, dy in (("SWIPE_RIGHT", 0.45, 0), ("SWIPE_LEFT", -0.45, 0),
                         ("SWIPE_UP", 0, -0.45), ("SWIPE_DOWN", 0, 0.45)):
        eng, t, fired = GestureEngine(st), 0.0, []
        for i in range(12):
            t += 0.03
            h = rec.analyze(synth_landmarks((1, 1, 1, 1), "out", cx=0.5 + dx * i / 11, cy=0.5 + dy * i / 11))
            fired += eng.update(VisionState([h]), 0.03, t, (1920, 1080)).events
        ok &= _check(want, fired[:1] == [want], str(fired))

    # swipes ignored when the hand is low (reaching for the mouse)
    eng, t, fired = GestureEngine(st), 0.0, []
    for i in range(12):
        t += 0.03
        h = rec.analyze(synth_landmarks((1, 1, 1, 1), "out", cx=0.5 + 0.45 * i / 11, cy=0.85))
        fired += eng.update(VisionState([h]), 0.03, t, (1920, 1080)).events
    ok &= _check("low-hand swipe ignored", fired == [], str(fired))

    # pointer engine: steadier when still, far less lag when moving (vs the old fixed smoothing)
    rng5 = np.random.default_rng(5)
    f1 = OneEuroFilter(min_cutoff=1.8, beta=6.0)
    out = [f1((0.5 + rng5.normal(0, 0.004), 0.5 + rng5.normal(0, 0.004)), i / 30) for i in range(120)]
    jitter = float(np.std(np.array(out[30:]), axis=0).mean())
    ok &= _check("pointer filter removes hand jitter", jitter < 0.6 * 0.004, f"(std {jitter:.4f} vs raw 0.0040)")

    def sweep(fn):
        lags = []
        for i in range(16):
            x = 0.2 + 0.04 * i                     # 1.2 screen widths per second
            y = fn(x, i / 30)
            if i >= 8:
                lags.append(x - y)
        return float(np.mean(lags))

    f2 = OneEuroFilter(min_cutoff=1.8, beta=6.0)
    new_lag = sweep(lambda x, t: float(f2((x, 0.5), t)[0]))
    old = {"v": None}

    def old_ema(x, t):
        old["v"] = x if old["v"] is None else old["v"] + (x - old["v"]) * (1 - math.exp(-12 / 30))
        return old["v"]
    old_lag = sweep(old_ema)
    ok &= _check("pointer lags far less than before", new_lag < 0.5 * old_lag,
                 f"(lag {new_lag:.3f} vs old {old_lag:.3f} of the screen)")

    # camera: a slow consumer always gets the newest frame (no buffered, stale frames)
    class FakeCap:
        def __init__(self):
            self.n = 0

        def read(self):
            time.sleep(0.005)
            self.n += 1
            return True, np.full((4, 4, 3), self.n % 255, np.uint8)
    g = FrameGrabber(FakeCap())
    g.start()
    time.sleep(0.1)
    _fr, seq1, _ = g.latest(0)
    time.sleep(0.12)
    fr2, seq2, _ = g.latest(seq1)
    g.stop()
    g.join(1)
    ok &= _check("camera: always uses the newest frame", fr2 is not None and seq2 - seq1 >= 5 and g.dropped >= 3,
                 f"(skipped {seq2 - seq1 - 1} stale frames)")

    # pinch measurements used by Access mode
    hp = rec.analyze(synth_landmarks((1, 1, 1, 1), "pinch"))
    hm = rec.analyze(synth_landmarks((1, 1, 1, 1), "midpinch"))
    hf = rec.analyze(synth_landmarks((0, 0, 0, 0), "tuck"))
    ok &= _check("pinch / right-pinch / fist measurements",
                 hp.pinch_ratio < 0.3 < hp.mid_ratio and hm.mid_ratio < 0.3 < hm.pinch_ratio
                 and hf.index_len < AccessMode.MIN_FINGER < hp.index_len)

    # finger-gun thumb tap (Access click): the fingertip does not move when the thumb presses
    hg = rec.analyze(synth_landmarks((1, 0, 0, 0), "out"))
    hd = rec.analyze(synth_landmarks((1, 0, 0, 0), "press"))
    ok &= _check("thumb up / thumb pressed measurements",
                 hg.thumb_press > AccessMode.PRESS["Thumb"][1] and hd.thumb_press < AccessMode.PRESS["Thumb"][0]
                 and hg.label == hd.label == "POINT" and abs(hg.fx - hd.fx) < 1e-9,
                 f"(up {hg.thumb_press:.2f}, pressed {hd.thumb_press:.2f})")

    # trackpad pointer: small finger movement, big cursor movement; tremor ignored
    rp = RelativePointer()
    rp.place(960, 540)
    for i in range(20):
        rp.move(0.5 + 0.0002 * ((-1) ** i), 0.5, i / 30, (1920, 1080))
    ok &= _check("pointer ignores tremor", abs(rp.pos[0] - 960) < 3, f"({rp.pos[0] - 960:.1f}px)")
    rp2 = RelativePointer()
    rp2.place(200, 540)
    for i in range(16):                                   # slow move, then the finger rests
        rp2.move(0.5 + 0.01 * min(i, 9), 0.5, i / 30, (1920, 1080))
    slow = rp2.pos[0] - 200
    rp3 = RelativePointer()
    rp3.place(200, 540)
    for i in range(10):                                   # same distance as a quick flick, then rest
        rp3.move(0.5 + 0.03 * min(i, 3), 0.5, i / 30, (1920, 1080))
    fast = rp3.pos[0] - 200
    ok &= _check("pointer acceleration (flick goes further)", fast > 1.5 * slow, f"(slow {slow:.0f}px, flick {fast:.0f}px)")

    # finger scroll: direction, momentum
    fs = FingerScroll()
    tot = sum(fs.move(0.6 - 0.006 * i, i / 30, 1 / 30) for i in range(15))
    glide = sum(fs.coast(1 / 30) for _ in range(30))
    ok &= _check("finger scroll up + glide after a flick", tot > 0 and glide > 0, f"(scrolled {tot}, glided {glide})")

    # ---- AirDesk 6: accuracy test + calibration logic
    import dataclasses as _dc
    at = AccuracyTest(n=6, seed=3)
    ok &= _check("accuracy test never repeats a gesture twice in a row",
                 all(a != b for a, b in zip(at.targets, at.targets[1:])) and len(at.targets) == 6)
    res = []
    for k in range(6):
        tgt = at.target
        if k == 2:
            for _ in range(130):               # wrong pose until time runs out
                r = at.update("FIST" if tgt != "FIST" else "OPEN", 0.05)
                if r:
                    res.append(r)
                    break
        else:
            for _ in range(5):
                at.update("NONE", 0.05)
            for _ in range(10):
                r = at.update(tgt, 0.05)
                if r:
                    res.append(r)
                    break
    sm = at.summary()
    ok &= _check("accuracy test scores hits, misses and times",
                 at.done and res.count("ok") == 5 and res.count("miss") == 1 and round(sm["accuracy"]) == 83
                 and 0.2 < sm["avg"] < 0.3 and at.trials[2]["confused"] in ("FIST", "OPEN"),
                 f"({res} {sm['accuracy']:.0f}% avg {sm['avg']:.2f})")
    ok &= _check("accuracy report text", "Accuracy: 83%" in at.report() and "MISSED" in at.report())

    def _h(size=0.18, fx=0.5, fy=0.5, cx=0.5, cy=0.55, label="OPEN"):
        base = rec.analyze(synth_landmarks())
        return _dc.replace(base, size=size, fx=fx, fy=fy, cx=cx, cy=cy, label=label)
    cal = Calibrator()
    while cal.key == "light":
        cal.update([], 130.0, 0.05)
    while cal.key == "distance":
        cal.update([_h(0.18)], 130.0, 0.05)
    k = 0
    while cal.key == "range":
        x = 0.5 + 0.1 * math.sin(k / 6)
        y = 0.5 + 0.08 * math.cos(k / 6)
        cal.update([_h(fx=x, fy=y, label="POINT")], 130.0, 0.05)
        k += 1
    while cal.key == "steady":
        cal.update([_h()], 130.0, 0.05)
    st6 = Settings()
    changed = cal.apply(st6)
    ok &= _check("calibration measures light, distance, range and steadiness",
                 cal.key == "done" and cal.results["light"][2] == "good" and cal.results["distance"][2] == "good"
                 and 1.8 <= changed["pointer_speed"] <= 2.5 and changed["hold_scale"] == 0.9 and st6.calibrated,
                 f"({changed})")
    cal2 = Calibrator()
    for _ in range(4):
        cal2.finish_step()
    ok &= _check("calibration can be skipped (keeps defaults)", cal2.key == "done" and cal2.apply(Settings()) == {}
                 and cal2.results["light"][2] == "warn")
    cal3 = Calibrator()
    while cal3.key == "light":
        cal3.update([], 30.0, 0.05)
    ok &= _check("calibration warns about a dark room", cal3.results["light"][2] == "bad")
    ok &= _check("data folder sits next to the program (also as AirDesk.exe)",
                 Paths.BASE == os.path.dirname(os.path.abspath(sys.executable if Paths.FROZEN else __file__)))

    # ---- AirDesk 5.0 services
    import tempfile as _tf
    import dataclasses as _dc
    _old_data = Paths.DATA
    Paths.DATA = _tf.mkdtemp()
    try:
        sn = SnippetStore()
        sn.add("Sig", "Best,\nSaad")
        ok &= _check("snippets saved and loaded", SnippetStore().get("sig") == "Best,\nSaad")
        ok &= _check("type: and snippet: actions", isinstance(ActionFactory.parse("type:Hi there"), TypeAction)
                     and isinstance(ActionFactory.parse("snippet:Sig"), SnippetAction)
                     and ActionFactory.parse("type:a\\nb").text == "a\nb")
        al = AppLauncher()
        al.add("Paint", "mspaint")
        ok &= _check("app launcher saved", any(a["name"] == "Paint" for a in AppLauncher().items)
                     and isinstance(AppLauncher.action_for("www.example.com"), UrlAction)
                     and isinstance(AppLauncher.action_for("notepad"), RunAction))
        am = AutoModes()
        cases = {("Q3 review.pptx - PowerPoint", "POWERPNT.EXE"): "presenter",
                 ("Zoom Meeting", "Zoom.exe"): "meeting",
                 ("Lo-fi beats - YouTube - Google Chrome", "chrome.exe"): "media",
                 ("paper.pdf - Adobe Acrobat", "Acrobat.exe"): "reading",
                 ("Google - Google Chrome", "chrome.exe"): "browser",
                 ("Untitled - Notepad", "notepad.exe"): None}
        got = {t: am.match(t, e) for (t, e) in cases}
        ok &= _check("auto mode rules pick the right mode", all(am.match(t, e) == m for (t, e), m in cases.items()),
                     str(got))
        ok &= _check("auto mode only reacts when you change apps",
                     am.check("Zoom Meeting", "Zoom.exe") == "meeting" and am.check("Zoom Meeting", "Zoom.exe") is None
                     and am.check("AirDesk", "python.exe") is None)
        ch = ClipboardHistory()
        for t in ("a", "b", "a", "  ", "c"):
            ch.offer(t)
        ok &= _check("clipboard history (newest first, no duplicates)",
                     list(ch.items) == ["c", "a", "b"] and ch.previous() == "a")
        qn = QuickNotes()
        qn.append("remember the milk")
        ok &= _check("quick notes saved", "remember the milk" in QuickNotes().text)
        rm = Reminders()
        now0 = time.time()
        rm.add(1, "stand up", now=now0)
        rm.add(5, "call", now=now0)
        fired = rm.due(now0 + 61)
        ok &= _check("reminders fire on time", [r["text"] for r in fired] == ["stand up"]
                     and len(Reminders().items) == 1)
        sr = StretchReminder()
        hits = [sr.update(1.0, True, 1) for _ in range(130)]
        ok &= _check("stretch reminder every N minutes of use", sum(hits) == 2)
        ps = PracticeSession()
        for _ in range(20):
            ps.update("POINT", 0.05)
        ok &= _check("practice trainer scores a held pose", ps.i == 1 and ps.results[0][0] == "POINT")
        ps.skip()
        ok &= _check("practice trainer skip", ps.target == "THREE" and ps.score()[1] == 2)
    finally:
        Paths.DATA = _old_data

    C = CommandIndex.Command
    cmds = [C("Meeting mode", "", "Mode", None), C("Open Settings", "Page", "Page", None),
            C("Snap the window to the left half", "act:snap_left", "Action", None)]
    ranked = sorted(cmds, key=lambda c: -CommandIndex.score(c, "snap"))
    ok &= _check("command search ranks matches", ranked[0].title.startswith("Snap")
                 and CommandIndex.score(cmds[0], "zzz") == 0 and CommandIndex.score(cmds[1], "sett") > 0)
    ok &= _check("start-with-Windows command", ("AirDesk.pyw" in StartupManager.command()) or
                 (Paths.FROZEN and sys.executable in StartupManager.command()))
    st2 = Settings()
    st2.primary_hand = "Left"
    eng2 = GestureEngine(st2)
    big_right = _dc.replace(rec.analyze(synth_landmarks(scale=0.3)), handed="Right")
    small_left = _dc.replace(rec.analyze(synth_landmarks((1, 0, 0, 0), "tuck", scale=0.15)), handed="Left")
    fr = eng2.update(VisionState([big_right, small_left]), 0.03, 1.0, (1920, 1080))
    ok &= _check("preferred hand is used when both hands are visible", fr.primary.handed == "Left")
    rpb = RelativePointer()
    rpb.place(-500, 300)
    for i in range(10):
        rpb.move(0.5 - 0.03 * i, 0.5, i / 30, (1920, 1080), bounds=(-1920, 0, 3840, 1080))
    ok &= _check("pointer reaches a second monitor", rpb.pos[0] < -600, f"(x = {rpb.pos[0]:.0f})")
    inj2 = InputInjector()
    inj2.type_text("héllo \U0001F44B")
    ok &= _check("typing any language and emoji", inj2.log[-1] == ("text", "héllo \U0001F44B")
                 and inj2.counts["chars"] == 7)

    # camera: if the chosen camera is busy, AirDesk finds another one that works
    class _FakeCap:
        def __init__(self, idx, *a):
            self.idx = idx
        def isOpened(self):
            return self.idx == 0
        def set(self, *a):
            return True
        def release(self):
            pass
    _real_vc = cv2.VideoCapture
    cv2.VideoCapture = _FakeCap
    try:
        st3 = Settings()
        st3.camera_index = 1
        st3.save = lambda: None
        trk = HandTracker(st3)
        cap = trk._open_camera()
        ok &= _check("camera falls back to one that works (and remembers it)",
                     cap is not None and trk.camera_used == 0 and st3.camera_index == 0)
    finally:
        cv2.VideoCapture = _real_vc

    # 3) actions + gesture map
    tmp = tempfile.mkdtemp()
    gm = GestureMap(os.path.join(tmp, "g.json"))
    ok &= _check("default lookup", isinstance(gm.lookup("meeting", "FIST"), BuiltinAction))
    ok &= _check("global fallback", gm.lookup("reading", "ROCK").describe() == "AirDesk: mode_switcher")
    gm.set_text("meeting", "FIST", "key:ctrl+shift+m")
    gm.save()
    gm2 = GestureMap(os.path.join(tmp, "g.json"))
    ok &= _check("custom mapping persists", isinstance(gm2.lookup("meeting", "FIST"), KeyAction))
    old = os.path.join(tmp, "old.json")
    json.dump({"presenter": {"THREE": "act:export_pdf"}, "viewer": {"FIST": "act:viewer_reset"},
               "meeting": {"ROCK": "run:calc"}}, open(old, "w"))
    gm3 = GestureMap(old)
    ok &= _check("old gesture map migrated",
                 gm3.get_text("presenter", "THREE") == "" and gm3.get_text("presenter", "PINCH") == "act:export_pdf"
                 and gm3.get_text("viewer", "THREE") == "act:viewer_reset" and len(gm3.migrated) == 2
                 and gm3.get_text("meeting", "ROCK") == "run:calc")
    gm3.save()
    ok &= _check("saved map has version", json.load(open(old)).get("_version") == 2 and "_version" not in gm3.profiles)
    try:
        gm.set_text("meeting", "FIST", "key:ctrl+banana")
        bad = False
    except ValueError:
        bad = True
    ok &= _check("invalid action rejected", bad)
    ok &= _check("action parser", all(isinstance(ActionFactory.parse(s), c) for s, c in [
        ("key:alt+tab", KeyAction), ("run:notepad", RunAction), ("url:example.com", UrlAction),
        ("act:lock", BuiltinAction), ("none", NoAction), ("lock", BuiltinAction)]))
    inj = InputInjector()
    inj.key_combo("ctrl+shift+m")
    inj.type_char("A")
    ok &= _check("injector log", inj.log[0] == ("combo", "ctrl+shift+m") and inj.log[1][0] == "char")

    # 4) services
    tm = PomodoroTimer(1, 1, 2, cycles=2)
    tm.toggle()
    evs = [tm.update(1.0) for _ in range(200)]
    ok &= _check("pomodoro phases", [e for e in evs if e][:3] == ["focus_done", "break_done", "focus_done"])
    ok &= _check("long break after 2 cycles", tm.completed >= 2)
    pm = PostureMonitor()
    for _ in range(100):
        pm.update((0.4, 0.3, 0.2, 0.3), 0.1)
    msgs = [pm.update((0.4, 0.45, 0.2, 0.3), 0.5) for _ in range(30)]
    ok &= _check("posture warning", any(msgs) and sum(1 for m in msgs if m) == 1)
    pg = PresenceGuard(30, 10)
    states = [pg.update(False, 1.0, True)[0] for _ in range(32)]
    ok &= _check("presence guard warn+lock", "warn" in states and "lock" in states)
    ok &= _check("presence guard cancels", PresenceGuard(30, 10).update(True, 1.0, True)[0] == "ok")
    log = StudyLog(os.path.join(tmp, "log.csv"))
    log.append(datetime.datetime.now(), datetime.datetime.now(), 25, 91.5, 1)
    ok &= _check("study log", "25" in log.summary()[-1] or "25" in log.summary()[0])

    # 5) viewer engine
    stl = os.path.join(tmp, "t.stl")
    with open(stl, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", 2))
        for tri in ([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (0, 1, 0), (0, 0, 1)]):
            f.write(struct.pack("<3f", 0, 0, 1) + b"".join(struct.pack("<3f", *v) for v in tri) + b"\0\0")
    obj = os.path.join(tmp, "t.obj")
    open(obj, "w").write("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n")
    asc = os.path.join(tmp, "a.stl")
    open(asc, "w").write("solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n"
                         "vertex 0 1 0\nendloop\nendfacet\nendsolid x\n")
    ok &= _check("binary STL", len(StlLoader().load(stl).faces) == 2)
    ok &= _check("ascii STL", len(StlLoader().load(asc).faces) == 1)
    ok &= _check("OBJ (quad -> 2 tris)", len(ObjLoader().load(obj).faces) == 2)
    ok &= _check("loader selection", isinstance(ModelLoader.for_path("x.STL"), StlLoader))
    mc = ModelContent()
    img = mc.render(400, 300)
    ok &= _check("3D render has content", img.shape == (300, 400, 3) and img.max() > 100)
    csvp = os.path.join(tmp, "d.csv")
    open(csvp, "w").write("time,temp,label\n0,20.1,a\n1,20.5,b\n2,21.0,c\n3,20.8,d\n4,21.3,e\n")
    ds = DataSet.from_csv(csvp)
    ok &= _check("CSV numeric columns", ds.names == ["time", "temp"], str(ds.names))
    dc = DataContent(ds)
    ok &= _check("chart render", dc.render(500, 300).max() > 100)
    ok &= _check("all builtin actions documented", len(BUILTIN_HELP) > 40)
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def guitest():
    """Opens the real windows with a fake camera and drives every mode."""
    import tempfile
    ok = True
    print("AirDesk GUI test (needs a display)")
    Paths.DATA = tempfile.mkdtemp()
    Paths.SETTINGS = os.path.join(Paths.DATA, "settings.json")
    Paths.GESTURE_MAP = os.path.join(Paths.DATA, "gestures.json")
    Paths.STUDY_LOG = os.path.join(Paths.DATA, "study_log.csv")
    Paths.ANNOTATIONS = os.path.join(Paths.DATA, "annotations")
    fake = FakeTracker()
    app = AirDeskApp(tracker_factory=lambda s: fake)
    rec = GestureRecognizer()
    hand = lambda fingers, thumb, **kw: rec.analyze(synth_landmarks(fingers, thumb, **kw))

    # every builtin referenced by the default map must exist
    missing = [n for n in BUILTIN_HELP if n not in app.builtins]
    ok &= _check("all documented actions implemented", not missing, str(missing))
    used = {a.partition(":")[2] for m in GestureMap.DEFAULTS.values() for a in m.values() if a.startswith("act:")}
    ok &= _check("all default map actions exist", used <= set(app.builtins), str(used - set(app.builtins)))

    def one(hands, face=(0.4, 0.3, 0.2, 0.3)):
        fake.push(hands, face)
        app._last = time.perf_counter() - 0.033
        app.step()
        app.root.update()

    def run(hands, seconds, face=(0.4, 0.3, 0.2, 0.3)):
        t_end = time.time() + seconds
        while time.time() < t_end:
            one(hands, face)
            time.sleep(0.015)
        one(hands, face)

    # rock sign opens switcher; thumbs up moves; fist selects
    app.set_mode("home")
    run([hand((1, 0, 0, 1), "tuck")], 1.2)
    ok &= _check("ROCK opens mode switcher", app.switcher_open)
    run([hand((0, 0, 0, 0), "up")], 0.9)
    ok &= _check("THUMBS UP moves selection", app.switcher_idx == 1, f"idx {app.switcher_idx}")
    run([], 0.2)
    run([hand((0, 0, 0, 0), "down")], 0.9)
    ok &= _check("THUMBS DOWN moves back", app.switcher_idx == 0, f"idx {app.switcher_idx}")
    app.switcher_idx = list(app.modes).index("meeting")
    app._draw_switcher()
    run([hand((0, 0, 0, 0), "tuck", cx=0.3)], 1.1)
    ok &= _check("FIST selects mode", app.mode.key == "meeting" and not app.switcher_open, app.mode.key)

    # meeting: fist hold sends hotkey
    run([], 0.3)
    app.inject.log.clear()
    run([hand((0, 0, 0, 0), "tuck")], 1.2)
    ok &= _check("meeting: FIST sends Zoom mute hotkey", ("combo", "alt+a") in app.inject.log, str(list(app.inject.log)[-4:]))
    app.inject.log.clear()
    app.settings.meeting_app = "Teams"
    run([], 0.3)
    run([hand((1, 1, 0, 0), "tuck")], 1.2)
    ok &= _check("meeting: PEACE sends Teams camera hotkey", ("combo", "ctrl+shift+o") in app.inject.log)

    # hold-progress ring + BOTH_OPEN
    run([], 0.3)
    run([hand((0, 0, 0, 0), "tuck")], 0.45)
    ok &= _check("hold progress shown next to the cursor", app.frame.hold is not None
                 and app.frame.hold[0] == "FIST" and getattr(app.hub, "_bub_key", None) is not None)
    run([], 0.3)
    app.set_mode("home")
    run([hand((1, 1, 1, 1), "out", cx=0.3), hand((1, 1, 1, 1), "out", cx=0.7)], 1.8)
    ok &= _check("BOTH hands open opens switcher", app.switcher_open)
    run([], 0.3)
    run([hand((1, 1, 1, 1), "out", cx=0.3), hand((1, 1, 1, 1), "out", cx=0.7)], 1.8)
    ok &= _check("BOTH hands open again cancels", not app.switcher_open)
    run([], 0.3)
    app.set_mode("meeting")

    # reading: fist drag scrolls, thumbs = page
    app.set_mode("reading")
    app.inject.log.clear()
    for i in range(20):
        one([hand((1, 1, 0, 0), "tuck", cy=0.6 - i * 0.004)], None)
    ok &= _check("reading: two fingers up / down scrolls", any(e[0] == "wheel" for e in app.inject.log))
    run([hand((1, 1, 1, 1), "out")], 0.2)
    app.inject.counts.clear()
    for i in range(20):
        one([hand((1, 1, 1, 0), "tuck", cy=0.6 - i * 0.006)], None)
    ok &= _check("reading: three fingers zoom (one hand)", app.inject.counts["wheel"] > 0)
    run([], 0.3)
    app.inject.log.clear()
    run([hand((0, 0, 0, 0), "up")], 1.0)
    ok &= _check("reading: THUMBS UP = next page", ("tap", "right") in app.inject.log)
    app.inject.log.clear()
    run([hand((0, 0, 0, 0), "down")], 1.0)
    ok &= _check("reading: THUMBS DOWN = previous page", ("tap", "left") in app.inject.log)

    # presenter: 1 finger writes, 2 fingers = laser, 3 fingers = highlighter
    app.set_mode("presenter")
    for i in range(12):
        one([hand((1, 1, 0, 0), "tuck", cx=0.4 + 0.01 * i, cy=0.5)], None)
    ok &= _check("presenter: 2 fingers show the laser", app.hub._laser is not None and len(app.hub.strokes) == 0)
    one([], None)
    one([], None)
    for i in range(25):
        one([hand((1, 0, 0, 0), "tuck", cx=0.3 + 0.015 * i, cy=0.5)], None)
    for i in range(10):
        one([], None)
    ok &= _check("presenter: 1 finger writes (pen stroke)", len(app.hub.strokes) == 1 and len(app.hub.strokes[0].points) > 5)
    for i in range(25):                               # highlighter moves back from the screen edge
        one([hand((1, 1, 1, 0), "tuck", cx=0.7 - 0.015 * i, cy=0.7)], None)
    for i in range(10):
        one([], None)
    ok &= _check("presenter: 3 fingers highlight (own layer)",
                 len(app.hub.strokes) == 2 and app.hub.strokes[1].kind == "highlight" and app.hub.hl is not None)
    run([], 0.3)
    run([hand((0, 0, 0, 0), "down")], 1.0)
    ok &= _check("presenter: THUMBS DOWN undoes", len(app.hub.strokes) == 1)
    run([], 0.3)
    run([hand((1, 1, 1, 1), "out")], 1.6)
    ok &= _check("presenter: OPEN hold clears", len(app.hub.strokes) == 0)

    # access: point to move (trackpad style), thumb tap = click, thumb + move = drag,
    # long press = right click, open hand = rest, two fingers up/down = scroll
    import dataclasses
    app.set_mode("access")
    app.settings.click_method = "Thumb"
    app.settings.pointer_speed = 1.0
    run([], 0.3)
    c = app.inject.counts
    sw = app.screen[0]
    c.clear()
    for _ in range(3):
        one([hand((1, 0, 0, 0), "out", cx=0.45)])
    x0 = app.modes["access"].pointer.pos[0]
    for i in range(30):                                   # the fingertip moves only 12% of the camera view
        one([hand((1, 0, 0, 0), "out", cx=0.45 + 0.004 * i)])
        time.sleep(0.01)
    time.sleep(0.15)
    travel = app.modes["access"].pointer.pos[0] - x0
    ok &= _check("access: a small finger movement crosses much of the screen", travel > 0.18 * sw,
                 f"(finger 12% of view -> cursor {100 * travel / sw:.0f}% of screen)")
    ok &= _check("access: cursor glides between camera frames", c["move"] > 45, f"({c['move']} cursor moves)")
    for _ in range(3):
        one([hand((1, 1, 1, 1), "out", cx=0.6)])
    time.sleep(0.3)
    c.clear()
    for i in range(15):
        one([hand((1, 1, 1, 1), "out", cx=0.3 + 0.02 * i)])
    time.sleep(0.15)
    ok &= _check("access: open hand rests (cursor stays put)", c["move"] == 0, str(dict(c)))

    c.clear()
    for th in ["out"] * 4 + ["press"] * 3 + ["out"] * 3:
        one([hand((1, 0, 0, 0), th)])
    ok &= _check("access: thumb tap = one left click",
                 c["button_down"] == 1 and c["button_up"] == 1 and c["rbutton_down"] == 0, str(dict(c)))

    run([hand((1, 1, 1, 1), "out")], 0.2)
    c.clear()
    for _ in range(6):
        one([hand((1, 0, 0, 0), "press")])
    for _ in range(3):
        one([hand((1, 0, 0, 0), "out")])
    ok &= _check("access: pointing with the thumb tucked never clicks", c["button_down"] == 0, str(dict(c)))

    c.clear()
    for i in range(12):
        one([hand((1, 0, 0, 0), "press", cx=0.5 + 0.012 * i)])
    for _ in range(3):
        one([hand((1, 0, 0, 0), "out", cx=0.64)])
    ok &= _check("access: thumb down + move = drag", c["button_down"] == 1 and c["button_up"] == 1
                 and c["rbutton_down"] == 0, str(dict(c)))

    c.clear()
    for _ in range(3):
        one([hand((1, 0, 0, 0), "out")])
    run([hand((1, 0, 0, 0), "press")], 0.9)
    for _ in range(3):
        one([hand((1, 0, 0, 0), "out")])
    ok &= _check("access: long press = right click", c["rbutton_down"] == 1 and c["button_down"] == 0, str(dict(c)))

    c.clear()
    fist = hand((0, 0, 0, 0), "tuck")
    for _ in range(6):
        one([dataclasses.replace(fist, pinch_ratio=0.2, thumb_press=0.1)])
    ok &= _check("access: closing a fist never clicks", c["button_down"] == 0 and c["rbutton_down"] == 0)

    run([hand((1, 1, 1, 1), "out")], 0.2)
    c.clear()
    for i in range(20):                                   # fingers move up a little (8% of the view)
        one([hand((1, 1, 0, 0), "tuck", cy=0.6 - 0.004 * i)])
    ok &= _check("access: two fingers up = scroll up", c["wheel"] > 0 and c["wheel_sum"] > 0, str(dict(c)))
    run([hand((1, 1, 1, 1), "out")], 0.4)
    app.settings.natural_scroll = True
    c.clear()
    for i in range(20):
        one([hand((1, 1, 0, 0), "tuck", cy=0.6 - 0.004 * i)])
    ok &= _check("access: natural scrolling flips the direction", c["wheel_sum"] < 0, str(dict(c)))
    app.settings.natural_scroll = False

    app.settings.click_method = "Pinch"
    run([hand((1, 1, 1, 1), "out")], 0.2)
    c.clear()
    base = hand((1, 0, 0, 0), "out", cx=0.5, cy=0.5)
    for r in (0.6, 0.5, 0.25, 0.35, 0.29, 0.37, 0.33, 0.6):      # pinch with an unsteady hand
        one([dataclasses.replace(base, pinch_ratio=r)])
    ok &= _check("access: unsteady pinch = exactly one click", c["button_down"] == 1 and c["button_up"] == 1,
                 str(dict(c)))

    app.settings.click_method = "Dwell"
    app.settings.dwell_seconds = 0.5
    run([hand((1, 1, 1, 1), "out")], 0.2)
    c.clear()
    run([hand((1, 0, 0, 0), "tuck", cx=0.5, cy=0.5)], 1.2)
    ok &= _check("access: dwell click still available", c["button_down"] >= 1)
    app.settings.click_method = "Thumb"
    app.kbd.show()
    app.root.update()
    ok &= _check("keyboard hit-test", app.kbd.hit(app.kbd.win.winfo_rootx() + 150, app.kbd.win.winfo_rooty() + 90) is not None)
    app.inject.log.clear()
    app.kbd.press("H")
    app.kbd.press("SHIFT")
    app.kbd.press("I")
    ok &= _check("keyboard types", [e for e in app.inject.log if e[0] == "char"] == [("char", "h"), ("char", "I")])
    app.kbd.hide()
    run([], 0.3)
    run([hand((0, 0, 0, 0), "tuck", cx=0.5, cy=0.5)], 1.2)
    ok &= _check("access: FIST toggles keyboard", app.kbd.visible)
    app.kbd.hide()

    # study: timer via gestures
    app.set_mode("study")
    run([], 0.3)
    run([hand((0, 0, 0, 0), "up")], 1.0)
    ok &= _check("study: THUMBS UP starts timer", app.study.timer.running)
    ok &= _check("study: overlay timer shown", app.hub._timer_text is not None and app.hub._timer_text[0] != "")

    # viewer
    app.set_mode("viewer")
    run([hand((1, 1, 1, 1), "out", cx=0.4)], 0.6, None)
    ok &= _check("viewer: window shows 3D", app.viewer.window.visible and app.viewer.window._photo is not None)
    yaw0 = app.viewer.content.yaw
    run([], 0.2)
    for i in range(15):
        one([hand((1, 0, 0, 0), "out", cx=0.4 + 0.01 * i)], None)
    ok &= _check("viewer: point + move rotates", app.viewer.content.yaw - yaw0 > 0.6,
                 f"(turned {app.viewer.content.yaw - yaw0:.2f} rad)")
    before = app.viewer.content.i
    run([], 0.3)
    run([hand((0, 0, 0, 0), "up")], 1.0)
    ok &= _check("viewer: THUMBS UP next model", app.viewer.content.i == (before + 1) % len(app.viewer.content.clouds))
    app.viewer.set_content(DataContent())
    run([hand((1, 1, 1, 1), "out", cx=0.4)], 0.3)
    ok &= _check("viewer: data chart shown", app.viewer.window._photo is not None)

    # auto-lock
    app.set_mode("home")
    app.settings.auto_lock = True
    app.guard.seconds = 3
    locked = []
    orig = Platform.lock_pc
    Platform.lock_pc = classmethod(lambda cls: locked.append(1))
    run([], 4.0, face=None)
    app.root.update()
    time.sleep(0.7)
    app.root.update()
    Platform.lock_pc = orig
    ok &= _check("auto-lock after absence", bool(locked))

    # new interface: every page renders, gesture editing, settings, reserved gestures, efficiency
    for page in ("gestures", "study", "settings", "dashboard"):
        app.ui.show_page(page)
        for _ in range(3):
            one([hand((0, 0, 0, 0), "tuck")], None)
    ok &= _check("all pages render", app.ui.current == "dashboard")
    dash = app.ui.pages["dashboard"]
    app.set_mode("meeting")
    for _ in range(4):
        one([hand((1, 1, 0, 0), "tuck")], None)
    ok &= _check("dashboard names the gesture", dash.g_name.cget("text") == "Peace", dash.g_name.cget("text"))
    ok &= _check("dashboard explains it in plain English", "toggle camera" in dash.g_hint.cget("text"),
                 dash.g_hint.cget("text"))
    app.set_mode("presenter")
    for _ in range(4):
        one([hand((1, 1, 0, 0), "tuck")], None)
    ok &= _check("dashboard shows reserved use", "laser" in dash.g_hint.cget("text"), dash.g_hint.cget("text"))
    run([], 0.3)

    app.open_mapper()
    app.root.update()
    gp = app.ui.pages["gestures"]
    ok &= _check("gestures page opens", app.ui.current == "gestures")
    ok &= _check("gesture rows built", len(gp.vars) == len(GestureMap.EVENTS) - 1)   # BOTH_OPEN reserved
    gp.vars["FIST"].set("key:ctrl+m")
    ok &= _check("editor saves a valid action", gp.save() and app.gmap.get_text(gp.profile, "FIST") == "key:ctrl+m")
    gp.vars["FIST"].set("key:ctrl+banana")
    ok &= _check("editor rejects an invalid action", gp.save() is False)
    gp.vars["FIST"].set("act:mute_mic")
    gp.vars["ROCK"].set("run:calc")
    app.root.update()
    ok &= _check("warns when ROCK replaces the switcher", "replaces the switcher" in gp.descs["ROCK"].cget("text"))
    gp.save()
    gp._pick("Presenter")
    app.root.update()
    ok &= _check("presenter drawing gestures shown as reserved",
                 not any(e in gp.vars for e in ("POINT", "PEACE", "THREE")) and "PINCH" in gp.vars)

    # escape hatch: even with ROCK remapped, both hands open still opens the switcher
    app.set_mode("meeting")
    app.inject.log.clear()
    run([], 0.3)
    run([hand((1, 1, 1, 1), "out", cx=0.3), hand((1, 1, 1, 1), "out", cx=0.7)], 1.8)
    ok &= _check("both hands open escapes even if ROCK is remapped", app.switcher_open)
    run([], 0.3)
    run([hand((1, 0, 0, 1), "tuck")], 1.2)
    ok &= _check("ROCK cancels the switcher", not app.switcher_open)
    run([], 0.3)

    # reserved gestures never fire mapped actions (3 fingers = highlighter, not PDF export)
    app.set_mode("presenter")
    app.gmap.data["presenter"]["THREE"] = "act:export_pdf"
    app.gmap._cache.clear()
    exported = []
    orig_export = app.exporter.export_pdf
    app.exporter.export_pdf = lambda: exported.append(1)
    run([], 0.3)
    run([hand((1, 1, 1, 0), "tuck", cx=0.5, cy=0.5)], 1.5)
    app.exporter.export_pdf = orig_export
    ok &= _check("reserved gesture does not trigger its old action", not exported)
    app.gmap.data["presenter"].pop("THREE", None)
    app.gmap._cache.clear()
    app.hub.clear_ink()
    run([], 0.3)

    app.set_setting("hold_scale", 1.5)
    ok &= _check("hold-time setting applies", abs(app.engine.hold_time("FIST") - GestureEngine.HOLD["FIST"] * 1.5) < 1e-6)
    app.set_setting("hold_scale", 1.0)
    ok &= _check("icons for every gesture", all(HandIcons.get(n) is not None for n in
                 list(HandIcons.POSES) + ["BOTH_OPEN", "SWIPE_LEFT", "SWIPE_RIGHT", "SWIPE_UP", "SWIPE_DOWN"]))
    app.ui.show_page("settings")
    app.ui.show_page("study")
    app.root.update()

    # ---- AirDesk 5.0 features (with real windows)
    ok &= _check("9 modes including Browser and Media", "browser" in app.modes and "media" in app.modes)
    app.set_mode("browser")
    run([], 0.3)
    app.inject.log.clear()
    for i in range(20):
        one([hand((1, 1, 0, 0), "tuck", cy=0.6 - 0.004 * i)])
    ok &= _check("browser: two fingers scroll", any(e[0] == "wheel" for e in app.inject.log))
    run([], 0.3)
    app.inject.log.clear()
    run([hand((0, 0, 0, 0), "up")], 1.0)
    ok &= _check("browser: thumbs up = next tab", ("combo", "ctrl+tab") in app.inject.log)
    run([], 0.3)
    app.inject.log.clear()
    run([hand((0, 0, 0, 0), "tuck")], 1.0)
    ok &= _check("browser: fist = reload", ("combo", "f5") in app.inject.log)
    app.set_mode("media")
    run([], 0.3)
    app.inject.log.clear()
    for i in range(20):
        one([hand((1, 1, 0, 0), "tuck", cy=0.6 - 0.006 * i)])
    ok &= _check("media: two fingers up = volume up", ("tap", "volup") in app.inject.log)
    run([], 0.3)
    app.inject.log.clear()
    run([hand((0, 0, 0, 0), "tuck")], 1.0)
    ok &= _check("media: fist = play / pause", ("tap", "playpause") in app.inject.log)
    ok &= _check("activity log records actions and mode changes",
                 any(k == "action" for _, k, _ in app.log.items) and any(k == "mode" for _, k, _ in app.log.items))

    app.set_mode("home")
    run([], 0.3)
    launched = []
    orig_launch = app.launcher.launch
    app.launcher.launch = lambda i, a: launched.append(i)
    app.open_launcher()
    ok &= _check("app launcher opens as a gesture picker", app.switcher_open and app.picker_kind == "apps")
    run([hand((0, 0, 0, 0), "up")], 0.8)
    run([], 0.2)
    run([hand((0, 0, 0, 0), "tuck")], 1.0)
    app.launcher.launch = orig_launch
    ok &= _check("launcher: thumbs up + fist opens the chosen app", launched == [1] and not app.switcher_open,
                 str(launched))
    run([], 0.3)

    app.gmap.data["global"]["THREE"] = "type:Hello world"
    app.gmap._cache.clear()
    app.inject.log.clear()
    run([hand((1, 1, 1, 0), "tuck")], 1.0)
    ok &= _check("a gesture can type text (snippets)", ("text", "Hello world") in app.inject.log)
    app.gmap.data["global"].pop("THREE", None)
    app.gmap._cache.clear()
    run([], 0.3)

    app.open_palette()
    app.root.update()
    pal = app.ui.palette
    ok &= _check("command palette opens", pal is not None and pal.visible)
    pal.query.set("snap left")
    app.root.update()
    ok &= _check("palette finds actions", bool(pal.results) and
                 pal.results[0].title.lower().startswith("snap the window to the left"),
                 pal.results[0].title if pal.results else "none")
    app.inject.log.clear()
    pal.run_selected()
    app.root.update()
    ok &= _check("palette runs the action and closes", ("combo", "win+left") in app.inject.log and not pal.visible)

    app.root.clipboard_clear()
    app.root.clipboard_append("copied text 1")
    app.watch(1.1)
    app.root.clipboard_clear()
    app.root.clipboard_append("copied text 2")
    app.watch(1.1)
    ok &= _check("clipboard history records copies", list(app.clips.items)[:2] == ["copied text 2", "copied text 1"])

    orig_fi = Platform.foreground_info
    Platform.foreground_info = classmethod(lambda cls: ("Deck.pptx - PowerPoint", "POWERPNT.EXE"))
    app.settings.auto_mode = True
    app.set_mode("home")
    app.watch(1.1)
    ok &= _check("auto mode: PowerPoint switches to Presenter", app.mode.key == "presenter")
    Platform.foreground_info = orig_fi
    app.settings.auto_mode = False
    app.set_mode("home")

    app.reminders.items.append({"at": time.time() - 1, "text": "test reminder"})
    app.watch(1.1)
    ok &= _check("reminders pop up", any("test reminder" in t for _, k, t in app.log.items if k == "notice"))

    for page in ("activity", "shortcuts", "tools", "learn"):
        app.ui.show_page(page)
        for _ in range(3):
            one([hand((1, 0, 0, 0), "tuck")], None)
    ok &= _check("new pages render", app.ui.current == "learn")
    lp = app.ui.pages["learn"]
    lp.start()
    run([hand((1, 0, 0, 0), "tuck")], 0.9)
    ok &= _check("practice trainer: holding the pose scores it", lp.session.i >= 1)
    app.ui.show_page("tools")
    tp = app.ui.pages["tools"]
    tp.notes_text.delete("1.0", "end")
    tp.notes_text.insert("1.0", "meeting at 5")
    app.ui.save_notes()
    ok &= _check("quick notes save from the Tools page", "meeting at 5" in QuickNotes().text)
    app.ui.show_page("dashboard")

    app.ui.show_widget()
    app.root.update()
    ok &= _check("compact floating widget shows", app.ui.widget is not None and app.ui.widget.visible)
    app.ui.refresh_widget(force=True)
    app.ui.hide_widget()

    app.settings.onboarded = False
    app.ui.show_welcome()
    app.root.update()
    wt = app.ui.welcome
    ok &= _check("welcome tour opens", wt is not None)
    for _ in range(8):
        if wt.win.winfo_exists():
            wt.next()
            app.root.update()
    ok &= _check("welcome tour finishes and is remembered", app.settings.onboarded)
    ok &= _check("welcome tour ends with calibration", app.ui.calibration is not None)
    app.ui.calibration.close()

    bk = os.path.join(Paths.DATA, "backup.json")
    app.snippets.add("Zeta", "zzz")
    ok &= _check("backup export", Backup.export(app, bk))
    app.snippets.remove("Zeta")
    Backup.restore(app, bk)
    ok &= _check("backup restore", app.snippets.get("Zeta") == "zzz")
    app.set_theme("Dark")
    app.root.update()
    for page in ("dashboard", "activity", "shortcuts", "tools", "learn", "settings"):
        app.ui.show_page(page)
        one([hand((1, 0, 0, 0), "tuck")], None)
    ok &= _check("dark theme rebuild keeps every page working", app.ui.current == "settings")
    app.set_theme("Light")
    app.ui.show_page("dashboard")

    # ---- menu drawer, display font, animations
    ui = app.ui
    ui.show_page("dashboard", animate=False)
    ok &= _check("side menu is hidden until the menu button is pressed",
                 not ui.drawer_open and ui.drawer.winfo_manager() == "")
    ui.menu_btn.command()
    t_end = time.time() + 0.6
    while time.time() < t_end:
        app.root.update()
        time.sleep(0.01)
    ok &= _check("menu button slides the side menu in", ui.drawer_open and (ui.drawer.winfo_manager() == "place")
                 and abs(ui._dx - 1.0) < 1e-6 and ui.drawer.winfo_x() == 0 and ui.menu_btn.p > 0.99,
                 f"({ui.drawer_open} {(ui.drawer.winfo_manager() == 'place')} {ui._dx:.2f} {ui.drawer.winfo_x()} {ui.menu_btn.p:.2f})")
    ui._nav_click("activity")
    t_end = time.time() + 0.8
    while time.time() < t_end:
        app.root.update()
        time.sleep(0.01)
    ok &= _check("choosing a page opens it and closes the menu", ui.current == "activity" and not ui.drawer_open
                 and ui.drawer.winfo_manager() == "" and ui.nav["activity"].selected and ui.menu_btn.p < 0.01)
    ok &= _check("page slides into place", ui.pages["activity"].winfo_x() == 0)
    ui.open_drawer()
    app.root.update()

    class _E:
        widget = ui.pages["activity"]
    ui._click_anywhere(_E())
    ok &= _check("clicking outside the menu closes it", not ui.drawer_open)
    ui.toggle_drawer()
    ui.close_drawer()
    ok &= _check("toggle twice leaves it closed", not ui.drawer_open)
    b = blend("#000000", "#ffffff", 0.5)
    seen = []
    Anim.enabled = False
    Anim.run(app.root, "t", 0.3, seen.append)
    Anim.enabled = True
    ok &= _check("colour blending and instant tweens", b == "#808080" and seen == [1.0])
    seg = Segmented(ui.pages["settings"], ["A", "B", "C"], "A")
    seg.select("C")
    t_end = time.time() + 0.4
    while time.time() < t_end:
        app.root.update()
        time.sleep(0.01)
    ok &= _check("segmented pill slides to the choice", abs(seg._pos - 2.0) < 1e-6)
    seg.destroy()
    ok &= _check("display font picked", Theme.TITLE_FONT in tkfont.families(app.root),
                 f"({Theme.TITLE_FONT})")


    # ---- AirDesk 6: accuracy test page, calibration wizard, feedback bubble
    import types as _types
    import dataclasses as _dc
    ui = app.ui
    ok &= _check("accuracy test is in the menu", "test" in ui.nav and "test" in ui.pages)
    ui.show_page("test")
    tp = ui.pages["test"]
    n_hist = len(tp.history.items)
    tp.start()
    for k in range(tp.test.n):
        tgt = tp.test.target
        for _ in range(8):
            tp.refresh(None, _types.SimpleNamespace(label=tgt if k != 4 else "NONE", dt=0.05), "")
        if k == 4:
            tp._skip()
        app.root.update()
    ok &= _check("accuracy test page runs a full test", not tp.running and tp.test.done
                 and tp.test.summary()["correct"] == tp.test.n - 1 and len(tp.history.items) == n_hist + 1
                 and tp.stat["acc"].cget("text") == "90%", f"({tp.stat['acc'].cget('text')})")
    rp = tp.save_report()
    ok &= _check("accuracy report saved", rp is not None and os.path.exists(rp)
                 and "Accuracy: 90%" in open(rp, encoding="utf-8").read())

    wiz = ui.open_calibration()
    ok &= _check("calibration wizard opens (only once)", wiz is ui.open_calibration() and wiz.cal.key == "light")
    base_h = hand((1, 1, 1, 1), "out")
    k = 0
    for _ in range(400):
        if wiz.cal.key == "done":
            break
        x = 0.5 + 0.12 * math.sin(k / 5)
        hh = _dc.replace(base_h, fx=x, fy=0.5 + 0.05 * math.cos(k / 5)) if wiz.cal.key == "range" else base_h
        wiz.feed(0.05, hands=[hh], brightness=120.0)
        k += 1
        if k % 10 == 0:
            app.root.update()
    app.root.update()
    ok &= _check("calibration walks through all steps", wiz.cal.key == "done"
                 and wiz.b_right.text == "Apply" and len(wiz.results.winfo_children()) == 4)
    old_settings_page = ui.pages["settings"]
    changed = wiz.apply()
    app.root.update()
    ok &= _check("calibration applies its settings", app.settings.calibrated
                 and app.settings.pointer_speed == changed.get("pointer_speed", app.settings.pointer_speed)
                 and ui.pages["settings"] is not old_settings_page and not wiz.win.winfo_exists(),
                 f"({changed})")

    hub = app.hub
    hub.bubble(500, 400, "Fist", "Toggle microphone", 0.5)
    ok &= _check("feedback bubble drawn next to the cursor", len(hub.c.find_withtag("bubble")) > 3)
    hub.bubble(500, 400, "Fist", "Toggle microphone", 1.0, done=True)
    hub.bubble(None, None, None, None, 0.0)
    ok &= _check("bubble keeps the tick visible briefly", len(hub.c.find_withtag("bubble")) > 3)
    t_end = time.time() + 1.1
    while time.time() < t_end:
        app.root.update()
        time.sleep(0.02)
    ok &= _check("bubble clears itself", len(hub.c.find_withtag("bubble")) == 0)
    app.set_mode("meeting")
    run([], 0.2)
    ok &= _check("bubble explains the gesture's action", "microphone" in app._action_text("FIST").lower(),
                 app._action_text("FIST"))

    # efficiency: only process when the camera produced a new frame
    calls = []
    orig_step = app.step
    app.step = lambda: (calls.append(1), orig_step())
    fake.push([hand((1, 1, 1, 1), "out")], None)
    app._last = time.perf_counter()
    n_true = sum(1 for _ in range(10) if app.maybe_step())
    app.step = orig_step
    ok &= _check("processes each camera frame exactly once", n_true == 1 and len(calls) == 1, f"{n_true}/{len(calls)}")

    if os.environ.get("AIRDESK_SHOT"):
        try:
            ImageGrab.grab(xdisplay=os.environ.get("DISPLAY")).save(os.environ["AIRDESK_SHOT"])
        except Exception as e:
            print("screenshot skipped:", e)
    app.quit()
    print("GUITEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# =====================================================================
#                                MAIN
# =====================================================================
def _setup_log():
    """Started with pythonw (no console)? Then write messages to airdesk_data/airdesk.log."""
    if sys.stdout is None or sys.stderr is None or "--log" in sys.argv:
        Paths.ensure(Paths.DATA)
        f = open(os.path.join(Paths.DATA, "airdesk.log"), "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = f
    print(f"--- AirDesk started {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ---")


def _single_instance():
    """Only one AirDesk at a time (two copies would fight over the camera)."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 47651))
        return sock
    except OSError:
        return None


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    if "--guitest" in sys.argv:
        sys.exit(guitest())
    _setup_log()
    _lock = _single_instance()
    if _lock is None:
        root = tk.Tk()
        root.withdraw()
        from tkinter import messagebox
        messagebox.showinfo("AirDesk", "AirDesk is already running.")
        sys.exit(0)
    Platform.set_app_id()
    try:
        AirDeskApp().run()
    except Exception:
        traceback.print_exc()
        raise
