"""
STARK HOLOGRAM PRO  -  gesture controlled morphing particle hologram
=====================================================================
Architecture (OOP)
  Config / Paths ............ constants and file locations
  GestureThresholds ......... calibrated fist/open limits (saved to JSON)
  Hand (dataclass) .......... one tracked hand (position + gesture flags)
  GestureRecognizer ......... landmarks -> Hand
  HandTracker (Thread) ...... webcam + MediaPipe, runs in background
  Shape (ABC) ............... base class of every particle object
    Saturn, ArcReactor, Earth, Dna, Atom, Galaxy, SolarSystem,
    BlackHole, NeuralNet, Text
  ShapeLibrary .............. owns all shapes, generates their particles
  Renderer .................. OpenGL: particles, trails, bloom, stars, strokes
  Overlay ................... text HUD drawn with pygame -> texture
  SoundEngine ............... gentle procedural pings (off by default, key M)
  VoiceControl (Thread) ..... offline voice commands (vosk, optional)
  Metrics / AccuracyTest / CalibrationWizard ... measurements for the report
  SessionRecorder / SessionPlayer ............ record and replay sessions
  ControlMode (ABC) ......... gesture modes beyond the hologram
    AirDrawMode, AirMouseMode, MediaMode, ClickerMode
  OsControl ................. Windows mouse / keyboard injection (ctypes)
  ScreenCapture, KioskMode, InfoPanel, SlideDeck, SwipeDetector
  HologramApp ............... ties everything together

Press F1 inside the app for the full help screen.
Run `python hologram_pro.py --selftest` to check your GPU pipeline.
"""
import os, sys, math, time, json, csv, queue, threading, traceback, glob, bisect
import datetime, statistics, ctypes
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from types import SimpleNamespace

import numpy as np
import pygame
import moderngl

try:
    import cv2
except ImportError:
    cv2 = None
try:
    import sounddevice as sd
except Exception:
    sd = None
try:
    import vosk
except Exception:
    vosk = None

TAU = 2 * math.pi


# =====================================================================
#                           CONFIG / PATHS
# =====================================================================
class Config:
    N_PARTICLES = 700_000        # per object; lower (300_000) for weak GPUs
    WIDTH, HEIGHT = 1280, 720
    SHOW_PREVIEW = True          # webcam preview window
    CAMERA_INDEX = 0             # try 1 if camera does not open
    MORPH_TIME = 2.2
    TRAIL_FADE = 0.72
    BLOOM_STRENGTH = 0.9
    ENABLE_SOUND = True
    START_MUTED = True           # sound starts OFF, press M to turn it on
    SOUND_VOLUME = 0.35          # gentle pings / whoosh only
    AMBIENT_HUM = False          # constant drone (annoying) - keep False
    MAX_STROKE_POINTS = 60000    # air-draw capacity
    ENABLE_VOICE = True
    LOD_STEPS = (1.0, 0.5, 0.25, 0.1)   # particle budget presets (key B)
    ORBIT_STRIDE = 20.0                  # encodes orbit id inside pos.w


class Paths:
    BASE = os.path.dirname(os.path.abspath(__file__))
    MODEL = os.path.join(BASE, "hand_landmarker.task")
    CALIBRATION = os.path.join(BASE, "calibration.json")
    SESSIONS = os.path.join(BASE, "sessions")
    SLIDES = os.path.join(BASE, "slides")
    LOGS = os.path.join(BASE, "logs")
    SHOTS = os.path.join(BASE, "screenshots")
    VIDEOS = os.path.join(BASE, "videos")
    ACCURACY = os.path.join(BASE, "accuracy_results.csv")

    @staticmethod
    def vosk_model():
        for name in sorted(os.listdir(Paths.BASE)):
            full = os.path.join(Paths.BASE, name)
            if name.startswith("vosk-model") and os.path.isdir(full):
                return full
        return None


PALETTES = [
    ("STARK",    [(0.00, 0.35, 1.00), (0.75, 0.97, 1.00), (1.00, 0.55, 0.10)]),
    ("IRON MAN", [(0.85, 0.04, 0.02), (1.00, 0.82, 0.30), (1.00, 1.00, 0.90)]),
    ("ICE",      [(0.20, 0.45, 1.00), (0.95, 0.97, 1.00), (0.40, 0.90, 1.00)]),
    ("PLASMA",   [(0.50, 0.10, 1.00), (1.00, 0.50, 0.90), (0.20, 1.00, 0.80)]),
    ("MATRIX",   [(0.00, 0.45, 0.10), (0.70, 1.00, 0.70), (0.10, 1.00, 0.50)]),
    ("SUNSET",   [(0.75, 0.10, 0.35), (1.00, 0.75, 0.35), (0.30, 0.90, 1.00)]),
]

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
               (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),
               (18,19),(19,20),(0,17)]


def clamp01(x):
    return max(0.0, min(1.0, x))


# =====================================================================
#                              MATH
# =====================================================================
class Mat:
    """Small static helper for 4x4 / 3x3 transforms (row-major numpy)."""
    @staticmethod
    def perspective(fov, aspect, near, far):
        f = 1 / np.tan(fov / 2)
        return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                         [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                         [0, 0, -1, 0]], dtype="f4")

    @staticmethod
    def rot_x(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]], "f4")

    @staticmethod
    def rot_y(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]], "f4")

    @staticmethod
    def rot_z(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]], "f4")

    @staticmethod
    def translate_z(z):
        m = np.eye(4, dtype="f4")
        m[2, 3] = z
        return m

    @staticmethod
    def to3(m4):
        return m4[:3, :3].copy()

    @staticmethod
    def gl_bytes(m):
        """numpy row-major matrix -> column-major bytes for GLSL."""
        return np.asarray(m, "f4").T.astype("f4").tobytes()


ORBIT_TILTS = [
    np.eye(3, dtype="f4"),
    Mat.to3(Mat.rot_y(np.radians(0))   @ Mat.rot_x(np.radians(65))),
    Mat.to3(Mat.rot_y(np.radians(60))  @ Mat.rot_x(np.radians(65))),
    Mat.to3(Mat.rot_y(np.radians(120)) @ Mat.rot_x(np.radians(65))),
    Mat.to3(Mat.rot_x(np.radians(90))),            # id 4: vertical ring (black hole halo)
    np.eye(3, dtype="f4"), np.eye(3, dtype="f4"), np.eye(3, dtype="f4"),
]


# =====================================================================
#                            GESTURES
# =====================================================================
class GestureThresholds:
    """Fist/open finger-spread ratios. Calibrated per user, saved to JSON."""
    def __init__(self):
        self.fist = 1.1
        self.open = 2.0
        self.load()

    def load(self):
        try:
            with open(Paths.CALIBRATION) as f:
                d = json.load(f)
            self.fist, self.open = float(d["fist"]), float(d["open"])
        except Exception:
            pass

    def save(self):
        with open(Paths.CALIBRATION, "w") as f:
            json.dump({"fist": self.fist, "open": self.open}, f)

    @property
    def calibrated(self):
        return os.path.exists(Paths.CALIBRATION)

    def openness(self, ratio):
        return float(np.clip((ratio - self.fist) / max(self.open - self.fist, 0.1), 0, 1))


@dataclass
class Hand:
    cx: float; cy: float            # palm center (0..1, mirrored image)
    fx: float; fy: float            # index fingertip
    openness: float; ratio: float; score: float
    pinch: bool; thumb_up: bool; peace: bool; point: bool
    mx: float = 0.0; my: float = 0.0   # index knuckle (stable pointer for air mouse)

    @property
    def label(self):
        if self.thumb_up: return "THUMBS UP"
        if self.peace:    return "PEACE"
        if self.point:    return "POINT"
        if self.pinch:    return "PINCH"
        if self.openness < 0.2: return "FIST"
        if self.openness > 0.8: return "OPEN"
        return "-"

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Hand(**d)


class GestureRecognizer:
    """Turns 21 MediaPipe landmarks into a Hand with gesture flags."""
    LABELS = ["FIST", "OPEN", "PINCH", "THUMBS UP", "PEACE", "POINT"]

    def __init__(self, thresholds):
        self.thr = thresholds

    @staticmethod
    def _d(P, a, b):
        return float(np.linalg.norm(P[a] - P[b]))

    def analyze(self, P, score=1.0):
        d = lambda a, b: self._d(P, a, b)
        palm = d(0, 9) + 1e-6
        ratio = float(np.mean([d(t, 0) for t in (8, 12, 16, 20)]) / palm)
        openness = self.thr.openness(ratio)
        pinch = d(4, 8) / palm < 0.35

        def ext(tip, pip):
            return d(tip, 0) > d(pip, 0) * 1.12

        idx, mid, rng_, pnk = ext(8, 6), ext(12, 10), ext(16, 14), ext(20, 18)
        thumb_ext = d(4, 17) > d(3, 17) * 1.1 and d(4, 5) / palm > 0.55
        thumb_up = thumb_ext and not (idx or mid or rng_ or pnk) and P[4][1] < P[5][1] - 0.35 * palm
        peace = idx and mid and not rng_ and not pnk
        point = idx and not mid and not rng_ and not pnk and not thumb_up
        c = P[[0, 5, 9, 13, 17]].mean(axis=0)
        return Hand(float(c[0]), float(c[1]), float(P[8][0]), float(P[8][1]),
                    openness, ratio, float(score),
                    bool(pinch), bool(thumb_up), bool(peace), bool(point),
                    float(P[5][0]), float(P[5][1]))


class HoldTrigger:
    """Fires once when a condition is held for `hold` seconds."""
    def __init__(self, hold=0.35, cooldown=1.2):
        self.hold, self.cooldown = hold, cooldown
        self.t = self.cool = 0.0
        self.latched = False

    def update(self, active, dt):
        self.cool = max(0.0, self.cool - dt)
        if active:
            self.t += dt
            if self.t >= self.hold and self.cool <= 0 and not self.latched:
                self.latched, self.cool = True, self.cooldown
                return True
        else:
            self.t, self.latched = 0.0, False
        return False


class SwipeDetector:
    """Detects fast horizontal hand swipes: returns +1 (next), -1 (prev), 0."""
    def __init__(self, window=0.45, dist=0.28, cooldown=0.9):
        self.window, self.dist, self.cooldown = window, dist, cooldown
        self.hist, self.cool = [], 0.0

    def update(self, cx, now, dt):
        self.cool = max(0.0, self.cool - dt)
        if cx is None:
            self.hist.clear()
            return 0
        self.hist.append((now, cx))
        self.hist = [(t, x) for t, x in self.hist if now - t <= self.window]
        if len(self.hist) >= 3 and self.cool <= 0:
            dx = cx - self.hist[0][1]
            if abs(dx) > self.dist:
                self.hist.clear()
                self.cool = self.cooldown
                return 1 if dx < 0 else -1
        return 0


@dataclass
class TrackerSnapshot:
    hands: list
    stamp: float
    seq: int


class HandTracker(threading.Thread):
    """Webcam + MediaPipe HandLandmarker in a background thread."""
    def __init__(self, recognizer):
        super().__init__(daemon=True)
        self.rec = recognizer
        self.lock = threading.Lock()
        self.running = True
        self.hands, self.stamp, self.seq = [], 0.0, 0
        self.frame = None
        self.status = "starting"

    def run(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            cap = cv2.VideoCapture(Config.CAMERA_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(Config.CAMERA_INDEX)
            if not cap.isOpened():
                self.status = "camera failed"
                print("ERROR: camera could not be opened. Close other apps using it "
                      "or set Config.CAMERA_INDEX = 1.")
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not os.path.exists(Paths.MODEL):
                self.status = "model missing"
                print("ERROR: model file not found at", Paths.MODEL)
                return
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=Paths.MODEL),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
            detector = vision.HandLandmarker.create_from_options(options)
            print("Hand tracker started OK")
            self.status = "ok"
            self._loop(mp, cap, detector)
        except Exception as e:
            self.status = "crashed"
            traceback.print_exc()
            print("HAND TRACKER CRASHED:", e)

    def _loop(self, mp, cap, detector):
        t_start, last_ts, bad = time.time(), -1, 0
        while self.running:
            ok, frame = cap.read()
            stamp = time.perf_counter()
            if not ok:
                bad += 1
                if bad == 30:
                    print("WARNING: camera returns no frames.")
                time.sleep(0.01)
                continue
            bad = 0
            frame = cv2.flip(frame, 1)
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int((time.time() - t_start) * 1000)
            ts = max(ts, last_ts + 1)
            last_ts = ts
            try:
                res = detector.detect_for_video(mp_img, ts)
            except Exception as e:
                traceback.print_exc()
                print("DETECT FAILED:", e)
                time.sleep(0.5)
                continue

            hands = []
            h, w = frame.shape[:2]
            for i, lm in enumerate(res.hand_landmarks or []):
                P = np.array([[p.x, p.y] for p in lm])
                score = 1.0
                try:
                    score = res.handedness[i][0].score
                except Exception:
                    pass
                hands.append(self.rec.analyze(P, score))
                if Config.SHOW_PREVIEW:
                    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
                    for a, b in CONNECTIONS:
                        cv2.line(frame, pts[a], pts[b], (255, 200, 0), 2)
                    for pt in pts:
                        cv2.circle(frame, pt, 4, (0, 255, 120), -1)

            small = None
            if Config.SHOW_PREVIEW:
                txt = "no hand" if not hands else " | ".join(
                    f"r{hh.ratio:.2f} {hh.label}" for hh in hands)
                cv2.putText(frame, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                small = cv2.resize(frame, (480, 360))
            with self.lock:
                self.hands, self.stamp, self.seq = hands, stamp, self.seq + 1
                if small is not None:
                    self.frame = small
        cap.release()

    def snapshot(self):
        with self.lock:
            return TrackerSnapshot(list(self.hands), self.stamp, self.seq)

    def get_frame(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.running = False


# =====================================================================
#                          PARTICLE SHAPES
# =====================================================================
def split_counts(n, fracs):
    counts = [int(n * f) for f in fracs[:-1]]
    counts.append(n - sum(counts))
    return counts


def part(xyz, w, tone, accent):
    """(pos[n,4] = xyz + spin speed, col[n,2] = tone + accent)."""
    n = len(xyz)
    pos = np.empty((n, 4), "f4"); pos[:, :3] = xyz; pos[:, 3] = w
    col = np.empty((n, 2), "f4"); col[:, 0] = tone; col[:, 1] = accent
    return pos, col


def unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def orbit_w(speed, orbit_id):
    return speed + Config.ORBIT_STRIDE * orbit_id


class Shape(ABC):
    """Base class: every object is made of N particles (pos + color)."""
    name = "SHAPE"
    tilt = np.eye(3, dtype="f4")
    dynamic = False                      # True -> can be rebuilt at runtime

    @abstractmethod
    def build(self, N, rng):
        """Return a list of part(...) tuples."""

    def generate(self, N, rng):
        parts = self.build(N, rng)
        pos = np.concatenate([p[0] for p in parts])
        col = np.concatenate([p[1] for p in parts])
        if len(pos) > N:
            pos, col = pos[:N], col[:N]
        elif len(pos) < N:
            extra = rng.integers(0, len(pos), N - len(pos))
            pos, col = np.concatenate([pos, pos[extra]]), np.concatenate([col, col[extra]])
        perm = rng.permutation(N)        # random pairing between shapes
        return np.ascontiguousarray(pos[perm]), np.ascontiguousarray(col[perm])


class SaturnShape(Shape):
    name = "SATURN"
    tilt = Mat.to3(Mat.rot_z(np.radians(27)))

    def build(self, N, rng):
        n_pl, n_rg = split_counts(N, [0.30, 0.70])
        v = unit(rng.normal(size=(n_pl, 3)))
        v *= rng.uniform(0.97, 1.0, size=(n_pl, 1))
        v[:, 1] *= 0.92
        band = 0.5 + 0.5 * np.sin(v[:, 1] * 16 + rng.normal(0, 0.25, n_pl))
        planet = part(v, 0.04, band, 0.0)
        r = rng.uniform(1.35, 2.6, size=n_rg * 2)
        r = r[~((r > 1.95) & (r < 2.05))][:n_rg]
        a = rng.uniform(0, TAU, n_rg)
        xyz = np.stack([r * np.cos(a), rng.normal(0, 0.008, n_rg), r * np.sin(a)], 1)
        tone = np.clip(0.5 + 0.5 * np.sin(r * 38) + rng.normal(0, 0.15, n_rg), 0, 1)
        acc = (rng.random(n_rg) < 0.025).astype("f4")
        return [planet, part(xyz, 0.6 / r ** 1.5, tone, acc)]


class ArcReactorShape(Shape):
    name = "ARC REACTOR"
    tilt = Mat.to3(Mat.rot_x(np.radians(72)))

    def build(self, N, rng):
        c = split_counts(N, [0.18, 0.06, 0.16, 0.24, 0.08, 0.10, 0.08, 0.10])
        parts = []
        n = c[0]; a = rng.uniform(0, TAU, n); ph = rng.uniform(0, TAU, n)
        rr = 2.35 + 0.09 * np.cos(ph)
        parts.append(part(np.stack([rr*np.cos(a), 0.09*np.sin(ph), rr*np.sin(a)], 1),
                          0.25, 0.6 + 0.3 * np.cos(ph), 0.0))
        n = c[1]; k = rng.integers(0, 120, n); a = k * TAU / 120; lng = (k % 5 == 0)
        r = np.where(lng, rng.uniform(2.5, 2.78, n), rng.uniform(2.5, 2.6, n))
        parts.append(part(np.stack([r*np.cos(a), rng.normal(0, 0.01, n), r*np.sin(a)], 1),
                          -0.25, 0.7, lng.astype("f4")))
        n = c[2]; k = rng.integers(0, 16, n)
        a = (k + rng.uniform(0.05, 0.75, n)) * TAU / 16; r = rng.uniform(1.9, 2.1, n)
        parts.append(part(np.stack([r*np.cos(a), rng.normal(0, 0.025, n), r*np.sin(a)], 1),
                          -0.55, 0.45 + 0.4 * (k % 2 == 0), 0.0))
        n = c[3]; k = rng.integers(0, 10, n)
        a = (k + rng.uniform(0.12, 0.72, n)) * TAU / 10; r = rng.uniform(1.0, 1.5, n)
        parts.append(part(np.stack([r*np.cos(a), rng.uniform(-0.1, 0.1, n), r*np.sin(a)], 1),
                          0.8, np.clip(1.0 - (r - 1.0) / 0.5 * 0.65, 0, 1), 0.0))
        n = c[4]; a = rng.uniform(0, TAU, n); r = rng.uniform(0.72, 0.84, n)
        parts.append(part(np.stack([r*np.cos(a), rng.normal(0, 0.012, n), r*np.sin(a)], 1),
                          -1.2, 1.0, 0.0))
        n = c[5]; u = rng.random(n); v = rng.random(n)
        f = u + v > 1; u[f] = 1 - u[f]; v[f] = 1 - v[f]
        ang = np.radians([90, 210, 330])
        T = np.stack([0.55 * np.cos(ang), 0.55 * np.sin(ang)], 1)
        P2 = T[0] + u[:, None] * (T[1] - T[0]) + v[:, None] * (T[2] - T[0])
        parts.append(part(np.stack([P2[:, 0], rng.normal(0, 0.02, n), P2[:, 1]], 1), 0.0, 1.0, 0.0))
        n = c[6]
        parts.append(part(rng.normal(0, 1, (n, 3)) * np.array([0.22, 0.12, 0.22]), 0.0, 1.0, 0.0))
        n = c[7]; k = rng.integers(0, 6, n)
        a = k * TAU / 6 + math.pi / 6 + rng.normal(0, 0.004, n); r = rng.uniform(1.5, 1.9, n)
        parts.append(part(np.stack([r*np.cos(a), rng.normal(0, 0.012, n), r*np.sin(a)], 1),
                          0.0, 0.6, 0.35))
        return parts


class EarthShape(Shape):
    name = "EARTH"
    tilt = Mat.to3(Mat.rot_z(np.radians(23.4)))
    GRID_H, GRID_W = 256, 512

    def _land_grid(self, rng):
        H, W = self.GRID_H, self.GRID_W
        lat = np.linspace(-math.pi / 2, math.pi / 2, H)[:, None]
        lon = np.linspace(-math.pi, math.pi, W)[None, :]
        G = np.stack([np.cos(lat) * np.cos(lon), np.sin(lat) + 0 * lon,
                      np.cos(lat) * np.sin(lon)], -1).reshape(-1, 3)
        K = 26
        C = unit(rng.normal(size=(K, 3)))
        rad = rng.uniform(0.12, 0.5, K)
        val = np.full(len(G), -1.0)
        for i in range(K):
            ang = np.arccos(np.clip(G @ C[i], -1, 1))
            val = np.maximum(val, 1 - ang / rad[i])
        noise = (0.12 * np.sin(7 * G[:, 0] + 3 * G[:, 1]) * np.cos(5 * G[:, 2] + 2 * G[:, 0])
                 + 0.08 * np.sin(13 * G[:, 1] + 5 * G[:, 2]))
        return ((val + noise) > 0.2).reshape(H, W)

    def build(self, N, rng):
        grid = self._land_grid(rng)
        H, W = self.GRID_H, self.GRID_W

        def is_land(v):
            la = np.arcsin(np.clip(v[:, 1], -1, 1)); lo = np.arctan2(v[:, 2], v[:, 0])
            i = np.round((la + math.pi / 2) / math.pi * (H - 1)).astype(int)
            j = np.round((lo + math.pi) / TAU * (W - 1)).astype(int)
            return grid[i, j]

        def sample_dirs(n, land_only=False, ocean_keep=0.18):
            out, got = [], 0
            while got < n:
                m = int((n - got) * 3) + 1000
                v = unit(rng.normal(size=(m, 3)))
                L = is_land(v)
                keep = L if land_only else (L | (rng.random(m) < ocean_keep))
                out.append(v[keep]); got += int(keep.sum())
            return np.concatenate(out)[:n]

        c = split_counts(N, [0.62, 0.05, 0.08, 0.14, 0.07, 0.04])
        parts = []
        v = sample_dirs(c[0]); L = is_land(v)
        tone = np.where(L, 0.65 + 0.3 * rng.random(len(v)), 0.15 + 0.15 * rng.random(len(v)))
        parts.append(part(v * (1.6 + rng.normal(0, 0.004, (len(v), 1))), 0.12, tone, 0.0))
        centers = sample_dirs(70, land_only=True)
        v = unit(centers[rng.integers(0, len(centers), c[1])] + rng.normal(0, 0.035, (c[1], 3)))
        parts.append(part(v * 1.605, 0.12, 1.0, 1.0))
        n = c[2]; typ = rng.random(n) < 0.5
        la = np.where(typ, rng.choice(np.radians(np.arange(-75, 76, 15)), n),
                      rng.uniform(-math.pi / 2, math.pi / 2, n))
        lo = np.where(typ, rng.uniform(-math.pi, math.pi, n),
                      rng.choice(np.radians(np.arange(0, 360, 15)), n))
        parts.append(part(1.64 * np.stack([np.cos(la)*np.cos(lo), np.sin(la), np.cos(la)*np.sin(lo)], 1),
                          0.12, 0.9, 0.0))
        n = c[3]; v = unit(rng.normal(size=(n, 3))); rr = 1.68 + 0.3 * rng.random((n, 1)) ** 2
        parts.append(part(v * rr, 0.05, 0.1 + 0.2 * rng.random(n), 0.0))
        n = c[4]; a = rng.uniform(0, TAU, n)
        r = np.where(np.arange(n) < n // 2, 2.0, 2.3) + rng.normal(0, 0.006, n)
        parts.append(part(np.stack([r*np.cos(a), rng.normal(0, 0.006, n), r*np.sin(a)], 1), 0.0, 0.5, 0.0))
        n = c[5]
        sat_r = np.array([2.3, 2.3, 2.3, 2.3, 2.0, 2.0])
        sat_w = np.array([0.45, 0.45, 0.45, 0.45, -0.7, -0.7])
        sat_a = rng.uniform(0, TAU, 6); k = rng.integers(0, 6, n)
        ctr = np.stack([sat_r[k]*np.cos(sat_a[k]), np.zeros(n), sat_r[k]*np.sin(sat_a[k])], 1)
        parts.append(part(ctr + rng.normal(0, 0.035, (n, 3)), sat_w[k], 1.0, 1.0))
        return parts


class DnaShape(Shape):
    name = "DNA HELIX"
    tilt = Mat.to3(Mat.rot_z(np.radians(18)))

    def build(self, N, rng):
        c = split_counts(N, [0.28, 0.28, 0.24, 0.08, 0.12])
        H, turns, R, W, M = 5.4, 3.0, 0.95, 0.5, 28
        k = TAU * turns / H
        parts = []

        def strand(n, phase, tone):
            y = rng.uniform(-H / 2, H / 2, n); th = y * k + phase
            xyz = np.stack([R*np.cos(th), y, R*np.sin(th)], 1) + rng.normal(0, 0.06, (n, 3))
            return part(xyz, W, tone, 0.0)

        def ends(kidx):
            y = -H / 2 + (kidx + 0.5) * H / M
            a = np.stack([R*np.cos(y*k), y, R*np.sin(y*k)], 1)
            b = np.stack([R*np.cos(y*k + math.pi), y, R*np.sin(y*k + math.pi)], 1)
            return a, b

        parts += [strand(c[0], 0.0, 0.95), strand(c[1], math.pi, 0.5)]
        n = c[2]; kidx = rng.integers(0, M, n); A, B = ends(kidx); t = rng.random(n)
        parts.append(part(A + (B - A) * t[:, None] + rng.normal(0, 0.012, (n, 3)),
                          W, 0.95 - 0.45 * t, (kidx % 4 == 0) * 0.8))
        n = c[3]; kidx = rng.integers(0, M, n); A, B = ends(kidx)
        ctr = np.where((rng.random(n) < 0.5)[:, None], A, B)
        parts.append(part(ctr + rng.normal(0, 0.07, (n, 3)), W, 1.0, (kidx % 2 == 0).astype("f4")))
        n = c[4]; r = 2.2 * np.sqrt(rng.random(n)); a = rng.uniform(0, TAU, n)
        xyz = np.stack([r*np.cos(a), rng.uniform(-H/2*1.05, H/2*1.05, n), r*np.sin(a)], 1)
        parts.append(part(xyz, 0.2, 0.15 + 0.2 * rng.random(n), 0.0))
        return parts


class AtomShape(Shape):
    name = "ATOM"
    tilt = Mat.to3(Mat.rot_x(np.radians(15)))

    def build(self, N, rng):
        c = split_counts(N, [0.15, 0.45, 0.15, 0.25])
        parts = []
        cent = unit(rng.normal(size=(16, 3))) * rng.uniform(0.05, 0.28, (16, 1))
        kidx = rng.integers(0, 16, c[0]); proton = (kidx % 2 == 0)
        parts.append(part(cent[kidx] + rng.normal(0, 0.09, (c[0], 3)), 0.3,
                          np.where(proton, 0.95, 0.55), proton * 0.9))
        for orbit, n in zip((1, 2, 3), split_counts(c[1], [1/3, 1/3, 1/3])):
            a = rng.uniform(0, TAU, n); r = 2.2 + rng.normal(0, 0.012, n)
            xyz = np.stack([r*np.cos(a), rng.normal(0, 0.012, n), r*np.sin(a)], 1)
            parts.append(part(xyz, orbit_w(0.0, orbit), 0.55, 0.0))
        n = c[2]; e = rng.integers(0, 6, n); orb = e % 3 + 1
        base = rng.uniform(0, TAU, 3)
        ang = base[orb - 1] + math.pi * (e // 3)
        speed = np.array([1.3, -1.1, 0.9])[orb - 1]
        ctr = 2.2 * np.stack([np.cos(ang), np.zeros(n), np.sin(ang)], 1)
        parts.append(part(ctr + rng.normal(0, 0.05, (n, 3)), speed + Config.ORBIT_STRIDE * orb, 1.0, 1.0))
        n = c[3]
        v = unit(rng.normal(size=(n, 3))) * (0.6 + 2.0 * rng.random((n, 1)) ** 0.5)
        parts.append(part(v, 0.15, 0.1 + 0.2 * rng.random(n), 0.0))
        return parts


class GalaxyShape(Shape):
    name = "GALAXY"
    tilt = Mat.to3(Mat.rot_x(np.radians(58)))

    def build(self, N, rng):
        c = split_counts(N, [0.18, 0.67, 0.15])
        parts = []
        xyz = rng.normal(0, 1, (c[0], 3)) * np.array([0.55, 0.28, 0.55])
        r = np.linalg.norm(xyz, axis=1)
        parts.append(part(xyz, 0.18, np.clip(1 - r / 1.4, 0, 1), 0.0))
        n = c[1]; arm = rng.integers(0, 2, n)
        r = 0.35 + 3.0 * rng.random(n) ** 0.8
        th = 2.6 * np.log(r / 0.3) + arm * math.pi + rng.normal(0, 1, n) * (0.12 + 0.1 * r / 3)
        xyz = np.stack([r * np.cos(th), rng.normal(0, 0.06, n), r * np.sin(th)], 1)
        tone = np.clip(1.1 - r / 3.0 + rng.normal(0, 0.1, n), 0, 1)
        parts.append(part(xyz, 0.12 + 0.05 / (r + 0.5), tone, (rng.random(n) < 0.04).astype("f4")))
        n = c[2]
        parts.append(part(rng.normal(0, 1, (n, 3)) * np.array([2.0, 0.5, 2.0]), 0.1,
                          0.1 + 0.15 * rng.random(n), 0.0))
        return parts


class SolarSystemShape(Shape):
    name = "SOLAR SYSTEM"
    tilt = Mat.to3(Mat.rot_x(np.radians(35)))
    RADII = np.array([0.7, 1.0, 1.3, 1.65, 2.1, 2.55, 3.0, 3.4])
    SIZES = np.array([0.045, 0.065, 0.07, 0.055, 0.16, 0.14, 0.1, 0.095])
    TONES = np.array([0.3, 0.8, 0.55, 0.45, 0.7, 0.9, 0.35, 0.6])
    ACCENTS = np.array([0.0, 0.0, 0.8, 0.6, 0.0, 0.0, 0.0, 0.0])

    def build(self, N, rng):
        c = split_counts(N, [0.12, 0.26, 0.36, 0.14, 0.12])
        R, S = self.RADII, self.SIZES
        K = len(R)
        parts = []
        parts.append(part(rng.normal(0, 0.3, (c[0], 3)), 0.0, 1.0, 0.6))
        n = c[1]; k = rng.integers(0, K, n); a = rng.uniform(0, TAU, n)
        parts.append(part(np.stack([R[k]*np.cos(a), rng.normal(0, 0.005, n), R[k]*np.sin(a)], 1), 0.0, 0.4, 0.0))
        n = c[2]; p = S ** 2 / np.sum(S ** 2)
        k = rng.choice(K, n, p=p); a0 = rng.uniform(0, TAU, K)
        ctr = np.stack([R[k]*np.cos(a0[k]), np.zeros(n), R[k]*np.sin(a0[k])], 1)
        parts.append(part(ctr + rng.normal(0, 1, (n, 3)) * S[k][:, None], 1.0 / R[k] ** 1.5,
                          self.TONES[k], self.ACCENTS[k]))
        n = c[3]; r = rng.uniform(1.82, 1.95, n); a = rng.uniform(0, TAU, n)   # asteroid belt
        parts.append(part(np.stack([r*np.cos(a), rng.normal(0, 0.03, n), r*np.sin(a)], 1),
                          1.0 / r ** 1.5, 0.3, 0.0))
        n = c[4]
        parts.append(part(rng.normal(0, 1, (n, 3)) * np.array([3.0, 0.4, 3.0]), 0.05,
                          0.1 + 0.1 * rng.random(n), 0.0))
        return parts


def clamp01_arr(a):
    return np.clip(a, 0, 1)


class TextShape(Shape):
    """Dynamic: particles form any typed text (change with key T)."""
    name = "TEXT"
    dynamic = True

    def __init__(self, text="HELLO"):
        self.text = text

    def set_text(self, text):
        self.text = text.strip() or "HELLO"

    def build(self, N, rng):
        lines = [l for l in self.text.upper().replace("|", "\n").split("\n") if l.strip()] or ["HELLO"]
        size = 180 if (len(lines) == 1 and len(self.text) <= 10) else 120
        font = pygame.font.SysFont("arial,dejavusans,consolas", size, bold=True)
        renders = [font.render(l, True, (255, 255, 255)) for l in lines]
        W = max(r.get_width() for r in renders) + 20
        H = sum(r.get_height() for r in renders) + 20
        surf = pygame.Surface((W, H)); surf.fill((0, 0, 0))
        y = 10
        for r in renders:
            surf.blit(r, ((W - r.get_width()) // 2, y)); y += r.get_height()
        arr = pygame.surfarray.array3d(surf)[:, :, 0]
        xs, ys = np.nonzero(arr > 110)
        if len(xs) == 0:
            xs, ys = np.array([W // 2]), np.array([H // 2])
        idx = rng.integers(0, len(xs), N)
        x = xs[idx] + rng.uniform(-.5, .5, N); y = ys[idx] + rng.uniform(-.5, .5, N)
        scale = min(6.4 / W, 3.2 / H)
        X, Y = (x - W / 2) * scale, -(y - H / 2) * scale
        xyz = np.stack([X, Y, rng.normal(0, 0.035, N)], 1)
        tone = np.clip(0.35 + 0.6 * clamp01_arr((X + 3.2) / 6.4) + rng.normal(0, 0.05, N), 0, 1)
        return [part(xyz, 0.0, tone, (rng.random(N) < 0.04).astype("f4"))]


class BlackHoleShape(Shape):
    """Accretion disk, photon ring, lensed halo (vertical ring) and twin jets."""
    name = "BLACK HOLE"
    tilt = Mat.to3(Mat.rot_z(np.radians(-10)) @ Mat.rot_x(np.radians(16)))

    def build(self, N, rng):
        c = split_counts(N, [0.58, 0.06, 0.12, 0.12, 0.12])
        parts = []
        # accretion disk: density ~ 1/r, inner edge hot and fast
        n = c[0]
        r = 0.95 * (3.5 / 0.95) ** rng.random(n)
        a = rng.uniform(0, TAU, n)
        y = rng.normal(0, 1, n) * (0.012 + 0.02 * r)
        tone = np.clip(1.15 - (r - 0.95) / 2.2 + rng.normal(0, 0.06, n), 0, 1)
        acc = ((r < 1.5) & (rng.random(n) < 0.5)).astype("f4")
        parts.append(part(np.stack([r * np.cos(a), y, r * np.sin(a)], 1), 1.3 / r ** 1.5, tone, acc))
        # photon ring at the edge of the shadow
        n = c[1]; a = rng.uniform(0, TAU, n); r = rng.normal(0.88, 0.012, n)
        parts.append(part(np.stack([r * np.cos(a), rng.normal(0, 0.01, n), r * np.sin(a)], 1), 2.2, 1.0, 0.3))
        # gravitationally lensed halo: ring perpendicular to the disk (orbit id 4)
        n = c[2]; a = rng.uniform(0, TAU, n); r = 1.2 + rng.normal(0, 0.02, n)
        parts.append(part(np.stack([r * np.cos(a), rng.normal(0, 0.015, n), r * np.sin(a)], 1),
                          orbit_w(0.9, 4), 0.85, 0.15))
        # twin jets
        n = c[3]
        side = rng.choice([-1.0, 1.0], n)
        h = 0.9 + 2.6 * rng.random(n) ** 1.3
        rad = np.abs(rng.normal(0, 1, n)) * (0.03 + 0.05 * h)
        ang = rng.uniform(0, TAU, n)
        parts.append(part(np.stack([rad * np.cos(ang), side * h, rad * np.sin(ang)], 1), 1.5,
                          np.clip(1 - h / 3.5, 0, 1) * 0.9 + 0.1, 0.0))
        # dust halo
        n = c[4]
        v = unit(rng.normal(size=(n, 3))) * (1.2 + 2.8 * rng.random((n, 1)) ** 0.7)
        v[:, 1] *= 0.35
        parts.append(part(v, 0.3, 0.1 + 0.2 * rng.random(n), 0.0))
        return parts


class NeuralNetShape(Shape):
    """A brain-shaped network: nodes on two hemispheres + cerebellum, linked by edges."""
    name = "NEURAL NET"
    tilt = Mat.to3(Mat.rot_x(np.radians(12)))

    def build(self, N, rng):
        K = 230
        grp = rng.choice(3, K, p=[0.4, 0.4, 0.2])
        centers = np.array([[-0.55, 0.1, 0.0], [0.55, 0.1, 0.0], [0.0, -0.95, -1.0]])
        radii = np.array([[1.45, 1.25, 1.75], [1.45, 1.25, 1.75], [0.85, 0.5, 0.7]])
        d = unit(rng.normal(size=(K, 3)))
        shell = np.where(rng.random(K) < 0.7, 1.0, rng.random(K) ** 0.5)
        nodes = centers[grp] + d * radii[grp] * shell[:, None]

        D = np.linalg.norm(nodes[:, None] - nodes[None], axis=2)
        np.fill_diagonal(D, 1e9)
        nn = np.argsort(D, axis=1)[:, :3]
        edges = {(min(i, int(j)), max(i, int(j))) for i in range(K) for j in nn[i]}
        E = np.array(sorted(edges))
        lengths = np.linalg.norm(nodes[E[:, 0]] - nodes[E[:, 1]], axis=1)

        n_e, n_n = int(N * 0.60), int(N * 0.28)
        n_d = N - n_e - n_n
        ei = rng.choice(len(E), n_e, p=lengths / lengths.sum())
        t = rng.random(n_e)
        A, B = nodes[E[ei, 0]], nodes[E[ei, 1]]
        edge_pts = part(A + (B - A) * t[:, None] + rng.normal(0, 0.012, (n_e, 3)), 0.15,
                        0.3 + 0.4 * rng.random(n_e), (rng.random(n_e) < 0.04).astype("f4"))
        wgt = rng.exponential(1.0, K) + 0.3
        k = rng.choice(K, n_n, p=wgt / wgt.sum())
        node_pts = part(nodes[k] + rng.normal(0, 0.055, (n_n, 3)), 0.15,
                        0.8 + 0.2 * rng.random(n_n), (rng.random(n_n) < 0.35).astype("f4"))
        dust = part(rng.normal(0, 1, (n_d, 3)) * np.array([1.6, 1.2, 1.7]), 0.15,
                    0.1 + 0.15 * rng.random(n_d), 0.0)
        return [edge_pts, node_pts, dust]


class ShapeLibrary:
    """Owns all Shape objects and generates their particle data."""
    def __init__(self, N):
        self.N = N
        self.rng = np.random.default_rng(7)
        self.shapes = [SaturnShape(), ArcReactorShape(), EarthShape(), DnaShape(),
                       AtomShape(), GalaxyShape(), SolarSystemShape(),
                       BlackHoleShape(), NeuralNetShape(), TextShape("HELLO")]

    def __len__(self):
        return len(self.shapes)

    @property
    def names(self):
        return [s.name for s in self.shapes]

    @property
    def tilts(self):
        return [s.tilt for s in self.shapes]

    def index_of(self, cls):
        for i, s in enumerate(self.shapes):
            if isinstance(s, cls):
                return i

    def generate_all(self):
        pos_list, col_list = [], []
        for s in self.shapes:
            print("  generating", s.name)
            p, c = s.generate(self.N, self.rng)
            pos_list.append(p); col_list.append(c)
        seed = self.rng.random(self.N).astype("f4")
        return pos_list, col_list, seed

    def regenerate(self, idx):
        return self.shapes[idx].generate(self.N, self.rng)


# =====================================================================
#                              SHADERS
# =====================================================================
POINT_VERT = """
#version 330
uniform mat4 mvp;
uniform mat3 tilt_a;
uniform mat3 tilt_b;
uniform mat3 otilt[8];
uniform float time;
uniform float morph;
uniform float scatter;
uniform float point_size;
uniform float aspect;
uniform vec2 finger;
uniform float f_force;
in vec4 in_pa;
in vec2 in_ca;
in vec4 in_pb;
in vec2 in_cb;
in float in_seed;
out vec2 v_col;

float hash(float n){ return fract(sin(n * 127.1) * 43758.5453); }

vec3 place(vec4 p, mat3 tilt){
    float oid = floor((p.w + 10.0) / 20.0);
    float spd = p.w - 20.0 * oid;
    float a = time * spd;
    float c = cos(a);
    float s = sin(a);
    vec3 q = vec3(p.x * c - p.z * s, p.y, p.x * s + p.z * c);
    q = otilt[int(oid)] * q;
    return tilt * q;
}

void main(){
    vec3 pa = place(in_pa, tilt_a);
    vec3 pb = place(in_pb, tilt_b);
    float t = clamp(morph * 1.7 - in_seed * 0.7, 0.0, 1.0);
    t = t * t * (3.0 - 2.0 * t);
    vec3 p = mix(pa, pb, t);
    vec3 d = vec3(hash(in_seed * 91.7), hash(in_seed * 13.3 + 1.0), hash(in_seed * 57.1 + 2.0)) - 0.5;
    p += d * sin(t * 3.14159265) * 3.5;
    if (scatter > 0.001) {
        p += d * 2.0 * scatter * (0.6 + 2.5 * in_seed);
        float s2 = sin(time * 2.0 + in_seed * 20.0) * 0.15 * scatter;
        p.x += s2;
        p.z -= s2;
    }
    vec4 clip = mvp * vec4(p, 1.0);
    if (f_force != 0.0 && clip.w > 0.01) {
        vec2 ndc = clip.xy / clip.w;
        vec2 dv = finger - ndc;
        float dl = length(dv * vec2(aspect, 1.0));
        float fall = exp(-dl * dl * 3.0);
        ndc += dv * (f_force * fall * (0.35 + 0.65 * hash(in_seed * 5.1)));
        clip.xy = ndc * clip.w;
    }
    gl_Position = clip;
    gl_PointSize = point_size;
    v_col = mix(in_ca, in_cb, t);
}
"""

POINT_FRAG = """
#version 330
uniform vec3 c_base;
uniform vec3 c_hi;
uniform vec3 c_acc;
uniform float alpha;
in vec2 v_col;
out vec4 frag;
void main(){
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    vec3 c = mix(c_base, c_hi, clamp(v_col.x, 0.0, 1.0));
    c = mix(c, c_acc, clamp(v_col.y, 0.0, 1.0));
    frag = vec4(c, alpha * (1.0 - r2 * 0.6));
}
"""

LINE_VERT = """
#version 330
in vec3 in_v;
uniform float aspect;
uniform float rot;
out float v_a;
void main(){
    float c = cos(rot);
    float s = sin(rot);
    vec2 p = vec2(in_v.x * c - in_v.y * s, in_v.x * s + in_v.y * c);
    gl_Position = vec4(p.x / aspect, p.y, 0.0, 1.0);
    v_a = in_v.z;
}
"""
LINE_FRAG = """
#version 330
in float v_a;
uniform vec3 color;
uniform float strength;
out vec4 frag;
void main(){ frag = vec4(color, v_a * strength); }
"""

QUAD_VERT = """
#version 330
in vec2 in_pos;
out vec2 uv;
void main(){ gl_Position = vec4(in_pos, 0.0, 1.0); uv = in_pos * 0.5 + 0.5; }
"""
QUAD_FRAG = """
#version 330
uniform sampler2D tex;
in vec2 uv;
out vec4 frag;
void main(){ frag = texture(tex, uv); }
"""
FADE_FRAG = """
#version 330
uniform sampler2D tex;
uniform float fade;
in vec2 uv;
out vec4 frag;
void main(){ frag = texture(tex, uv) * fade; }
"""
BLUR_FRAG = """
#version 330
uniform sampler2D tex;
uniform vec2 dir;
uniform float thresh;
in vec2 uv;
out vec4 frag;
const float w[5] = float[5](0.2270270270, 0.1945945946, 0.1216216216, 0.0540540541, 0.0162162162);
vec3 tap(vec2 p){ return max(texture(tex, p).rgb - vec3(thresh), vec3(0.0)); }
void main(){
    vec3 sum = tap(uv) * w[0];
    for (int i = 1; i < 5; i++) {
        vec2 o = dir * float(i);
        sum += tap(uv + o) * w[i];
        sum += tap(uv - o) * w[i];
    }
    frag = vec4(sum, 1.0);
}
"""
COMPOSITE_FRAG = """
#version 330
uniform sampler2D scene;
uniform sampler2D bloom;
uniform float bloom_k;
uniform vec3 bg;
in vec2 uv;
out vec4 frag;
void main(){
    vec3 c = texture(scene, uv).rgb + texture(bloom, uv).rgb * bloom_k;
    vec2 q = uv - 0.5;
    c *= 1.0 - dot(q, q) * 0.9;
    c = 1.0 - exp(-c * 1.4);
    frag = vec4(c + bg, 1.0);
}
"""
STROKE_VERT = """
#version 330
in vec3 in_s;
out float v_t;
void main(){
    gl_Position = vec4(in_s.xy, 0.0, 1.0);
    gl_PointSize = 7.0;
    v_t = in_s.z;
}
"""
STROKE_FRAG = """
#version 330
uniform vec3 c_base;
uniform vec3 c_hi;
uniform float alpha;
in float v_t;
out vec4 frag;
void main(){
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    frag = vec4(mix(c_base, c_hi, clamp(v_t, 0.0, 1.0)), alpha * (1.0 - r2));
}
"""
STAR_VERT = """
#version 330
in vec4 in_s;
uniform vec2 par;
uniform float time;
out float v_b;
void main(){
    gl_Position = vec4(in_s.xy + par * in_s.z, 0.0, 1.0);
    gl_PointSize = 1.0 + in_s.z * 1.5;
    v_b = 0.25 + 0.5 * in_s.z * (0.6 + 0.4 * sin(time * (1.0 + in_s.w * 3.0) + in_s.w * 40.0));
}
"""
STAR_FRAG = """
#version 330
in float v_b;
uniform vec3 color;
out vec4 frag;
void main(){
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    frag = vec4(color * v_b * 0.6 * (1.0 - r2 * 0.5), 1.0);
}
"""


# =====================================================================
#                          OVERLAY (text HUD)
# =====================================================================
class Overlay:
    """Draws HUD text with pygame onto a surface and uploads it as a texture."""
    def __init__(self, ctx, w, h):
        self.w, self.h = w, h
        self.surf = pygame.Surface((w, h), pygame.SRCALPHA)
        self.font = pygame.font.SysFont("consolas,dejavusansmono", 18)
        self.big = pygame.font.SysFont("consolas,dejavusansmono", 30, bold=True)
        self.huge = pygame.font.SysFont("consolas,dejavusansmono", 46, bold=True)
        self.tex = ctx.texture((w, h), 4)
        self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._to_bytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring

    def update(self, color, title, left, right, bottom, center, show_hud=True,
               panel=None, info=None):
        s = self.surf
        s.fill((0, 0, 0, 0))
        col = tuple(int(255 * clamp01(c)) for c in color)
        if show_hud:
            s.blit(self.font.render("// STARK HOLOGRAM INTERFACE", True, col), (30, 24))
            s.blit(self.big.render(title, True, col), (30, 48))
            for i, line in enumerate(left):
                s.blit(self.font.render(line, True, col), (30, 92 + 24 * i))
            for i, line in enumerate(right):
                r = self.font.render(line, True, col)
                s.blit(r, (self.w - r.get_width() - 30, 24 + 24 * i))
            for i, line in enumerate(info or []):
                r = self.font.render(line, True, col)
                s.blit(r, (self.w - r.get_width() - 30, 120 + 24 * i))
            for i, line in enumerate(reversed(bottom)):
                s.blit(self.font.render(line, True, col), (30, self.h - 40 - 24 * i))
        for i, (line, big) in enumerate(center):
            f = self.huge if big else self.big
            r = f.render(line, True, (255, 255, 255) if big else col)
            s.blit(r, ((self.w - r.get_width()) // 2, self.h // 2 - 120 + 60 * i))
        if panel:
            pw, ph = 900, 30 + 26 * len(panel)
            x0, y0 = (self.w - pw) // 2, (self.h - ph) // 2
            pygame.draw.rect(s, (0, 8, 20, 225), (x0, y0, pw, ph))
            pygame.draw.rect(s, col + (255,), (x0, y0, pw, ph), 2)
            for i, line in enumerate(panel):
                s.blit(self.font.render(line, True, col), (x0 + 20, y0 + 16 + 26 * i))
        self.tex.write(self._to_bytes(s, "RGBA", True))


# =====================================================================
class Renderer:
    """All OpenGL work: particles, trails, bloom, stars, HUD rings, slides."""
    def __init__(self, ctx, w, h, pos_list, col_list, seed):
        self.ctx, self.w, self.h = ctx, w, h
        self.aspect = w / h
        self.n = len(seed)
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)

        self.point_prog = ctx.program(vertex_shader=POINT_VERT, fragment_shader=POINT_FRAG)
        self.line_prog = ctx.program(vertex_shader=LINE_VERT, fragment_shader=LINE_FRAG)
        self.quad_prog = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=QUAD_FRAG)
        self.fade_prog = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=FADE_FRAG)
        self.blur_prog = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=BLUR_FRAG)
        self.comp_prog = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=COMPOSITE_FRAG)
        self.star_prog = ctx.program(vertex_shader=STAR_VERT, fragment_shader=STAR_FRAG)

        self.pos_bufs = [ctx.buffer(p.tobytes()) for p in pos_list]
        self.col_bufs = [ctx.buffer(c.tobytes()) for c in col_list]
        self.seed_buf = ctx.buffer(seed.tobytes())
        self._vaos = {}

        quad_buf = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.quad_vaos = {p: ctx.vertex_array(p, [(quad_buf, "2f", "in_pos")])
                          for p in (self.quad_prog, self.fade_prog, self.blur_prog, self.comp_prog)}

        # HUD rings
        self.hud_vaos, self.hud_counts = [], []
        for arr in self._build_hud_lines():
            self.hud_vaos.append(ctx.vertex_array(self.line_prog, [(ctx.buffer(arr.tobytes()), "3f", "in_v")]))
            self.hud_counts.append(len(arr) // 3)

        # stars
        rng = np.random.default_rng(3)
        stars = np.stack([rng.uniform(-1.1, 1.1, 2500), rng.uniform(-1.1, 1.1, 2500),
                          rng.uniform(0.2, 1.0, 2500), rng.random(2500)], 1).astype("f4")
        self.star_vao = ctx.vertex_array(self.star_prog, [(ctx.buffer(stars.tobytes()), "4f", "in_s")])

        # render targets
        self.tex = [ctx.texture((w, h), 4, dtype="f2") for _ in range(2)]
        for t in self.tex:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
        self.fbos = [ctx.framebuffer(color_attachments=[t]) for t in self.tex]
        for f in self.fbos:
            f.clear(0, 0, 0, 1)
        self.ping = 0
        self.wq, self.hq = max(w // 4, 8), max(h // 4, 8)
        self.blur_tex = [ctx.texture((self.wq, self.hq), 4, dtype="f2") for _ in range(2)]
        for t in self.blur_tex:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
        self.blur_fbo = [ctx.framebuffer(color_attachments=[t]) for t in self.blur_tex]

        # air-draw strokes
        self.stroke_prog = ctx.program(vertex_shader=STROKE_VERT, fragment_shader=STROKE_FRAG)
        self.stroke_buf = ctx.buffer(reserve=Config.MAX_STROKE_POINTS * 12)
        self.stroke_vao = ctx.vertex_array(self.stroke_prog, [(self.stroke_buf, "3f", "in_s")])

        self.slide_tex = ctx.texture((w, h), 4)
        self.slide_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.overlay = Overlay(ctx, w, h)

    # ----- helpers -----
    @staticmethod
    def _set(prog, name, value):
        try:
            prog[name].value = value
        except KeyError:
            pass

    @staticmethod
    def _write(prog, name, data):
        try:
            prog[name].write(data)
        except KeyError:
            pass

    def _build_hud_lines(self):
        A, B, S = [], [], []
        def seg(lst, x0, y0, x1, y1, a):
            lst.extend([x0, y0, a, x1, y1, a])
        n = 120
        for i in range(n):
            if i % 3 != 2:
                a0, a1 = TAU * i / n, TAU * (i + 1) / n
                seg(A, .82*math.cos(a0), .82*math.sin(a0), .82*math.cos(a1), .82*math.sin(a1), .55)
        for i in range(72):
            a0 = TAU * i / 72
            r1 = .85 + (.05 if i % 6 == 0 else .025)
            seg(A, .85*math.cos(a0), .85*math.sin(a0), r1*math.cos(a0), r1*math.sin(a0), .7)
        for arc in range(3):
            start = arc * TAU / 3
            for i in range(40):
                a0 = start + (70 / 180 * math.pi) * i / 40
                a1 = start + (70 / 180 * math.pi) * (i + 1) / 40
                seg(B, .74*math.cos(a0), .74*math.sin(a0), .74*math.cos(a1), .74*math.sin(a1), .8)
        for i in range(180):
            a0, a1 = TAU * i / 180, TAU * (i + 1) / 180
            seg(B, .68*math.cos(a0), .68*math.sin(a0), .68*math.cos(a1), .68*math.sin(a1), .25)
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * self.aspect * .96, sy * .94
                seg(S, cx, cy, cx - sx * .35, cy, .7)
                seg(S, cx, cy, cx, cy - sy * .16, .7)
        seg(S, -.03, 0, .03, 0, .6)
        seg(S, 0, -.03, 0, .03, .6)
        return [np.array(v, "f4") for v in (A, B, S)]

    def _vao(self, a, b):
        key = (a, b)
        if key not in self._vaos:
            self._vaos[key] = self.ctx.vertex_array(self.point_prog, [
                (self.pos_bufs[a], "4f", "in_pa"), (self.col_bufs[a], "2f", "in_ca"),
                (self.pos_bufs[b], "4f", "in_pb"), (self.col_bufs[b], "2f", "in_cb"),
                (self.seed_buf, "1f", "in_seed")])
        return self._vaos[key]

    def upload_shape(self, idx, pos, col):
        """Replace the particle data of a (dynamic) shape on the GPU."""
        self.pos_bufs[idx].write(pos.tobytes())
        self.col_bufs[idx].write(col.tobytes())

    def update_strokes(self, pts, n):
        if n > 0:
            self.stroke_buf.write(np.ascontiguousarray(pts[:n]).tobytes())

    def set_slide(self, surface):
        to_bytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        rgba = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        rgba.blit(surface, (0, 0))
        self.slide_tex.write(to_bytes(rgba, "RGBA", True))

    def _quad(self, prog):
        self.quad_vaos[prog].render(moderngl.TRIANGLE_STRIP)

    # ----- passes -----
    def _scene(self, fr):
        ctx = self.ctx
        dst = 1 - self.ping
        fbo = self.fbos[dst]
        fbo.use()
        ctx.disable(moderngl.BLEND)
        if fr.trails:
            self.tex[self.ping].use(0)
            self._set(self.fade_prog, "tex", 0)
            self._set(self.fade_prog, "fade", Config.TRAIL_FADE)
            self._quad(self.fade_prog)
            gain = 1.0 - Config.TRAIL_FADE
        else:
            fbo.clear(0, 0, 0, 1)
            gain = 1.0
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE

        lp = self.line_prog
        self._set(lp, "aspect", self.aspect)
        self._set(lp, "color", tuple(float(x) for x in fr.pal[1]))
        self._set(lp, "strength", 0.35 * gain)
        for vao, cnt, rot in zip(self.hud_vaos, self.hud_counts,
                                 (fr.time * 0.08, -fr.time * 0.12, 0.0)):
            self._set(lp, "rot", float(rot))
            vao.render(moderngl.LINES, vertices=cnt)

        p = self.point_prog
        self._write(p, "mvp", Mat.gl_bytes(fr.mvp))
        self._write(p, "tilt_a", Mat.gl_bytes(fr.tilt_a))
        self._write(p, "tilt_b", Mat.gl_bytes(fr.tilt_b))
        self._write(p, "otilt", b"".join(Mat.gl_bytes(m) for m in ORBIT_TILTS))
        self._set(p, "time", float(fr.time))
        self._set(p, "morph", float(fr.morph))
        self._set(p, "scatter", float(fr.scatter))
        self._set(p, "point_size", float(fr.point_size))
        self._set(p, "aspect", self.aspect)
        self._set(p, "finger", (float(fr.finger[0]), float(fr.finger[1])))
        self._set(p, "f_force", float(fr.f_force))
        self._set(p, "alpha", float(fr.alpha * gain * fr.dim))
        self._set(p, "c_base", tuple(float(x) for x in fr.pal[0]))
        self._set(p, "c_hi", tuple(float(x) for x in fr.pal[1]))
        self._set(p, "c_acc", tuple(float(x) for x in fr.pal[2]))
        count = max(1000, int(self.n * fr.lod))
        self._vao(fr.cur, fr.nxt).render(moderngl.POINTS, vertices=count)
        if fr.stroke_count > 0:
            sp = self.stroke_prog
            self._set(sp, "c_base", tuple(float(x) for x in fr.pal[0]))
            self._set(sp, "c_hi", tuple(float(x) for x in fr.pal[1]))
            self._set(sp, "alpha", 0.6 * gain)
            self.stroke_vao.render(moderngl.POINTS, vertices=fr.stroke_count)
        self.ping = dst
        return self.tex[dst]

    def _bloom(self, src):
        ctx = self.ctx
        ctx.disable(moderngl.BLEND)
        passes = [(src, self.blur_fbo[0], (4.0 / self.w, 0.0), 0.12),
                  (self.blur_tex[0], self.blur_fbo[1], (0.0, 1.0 / self.hq), 0.0),
                  (self.blur_tex[1], self.blur_fbo[0], (2.0 / self.wq, 0.0), 0.0),
                  (self.blur_tex[0], self.blur_fbo[1], (0.0, 2.0 / self.hq), 0.0)]
        for tex, fbo, d, th in passes:
            fbo.use()
            tex.use(0)
            self._set(self.blur_prog, "tex", 0)
            self._set(self.blur_prog, "dir", d)
            self._set(self.blur_prog, "thresh", th)
            self._quad(self.blur_prog)
        return self.blur_tex[1]

    def _composite(self, fr, scene, bloom, out):
        out.use()
        self.ctx.disable(moderngl.BLEND)
        scene.use(0)
        bloom.use(1)
        cp = self.comp_prog
        self._set(cp, "scene", 0)
        self._set(cp, "bloom", 1)
        self._set(cp, "bloom_k", Config.BLOOM_STRENGTH if fr.bloom else 0.0)
        self._set(cp, "bg", (0.0, 0.0, 0.012))
        self._quad(cp)

    def _stars(self, fr):
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        sp = self.star_prog
        self._set(sp, "par", (float(fr.yaw) * 0.02, float(fr.pitch) * 0.02))
        self._set(sp, "time", float(fr.time))
        hi = fr.pal[1]
        self._set(sp, "color", (0.5 + 0.5 * float(hi[0]), 0.5 + 0.5 * float(hi[1]), 0.5 + 0.5 * float(hi[2])))
        self.star_vao.render(moderngl.POINTS)

    def _draw_overlay(self):
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.overlay.tex.use(0)
        self._set(self.quad_prog, "tex", 0)
        self._quad(self.quad_prog)

    def render(self, fr, out):
        """fr: SimpleNamespace with all per-frame state (see FrameState)."""
        out.viewport = (0, 0, self.w, self.h)
        if fr.slide_mode:
            out.use()
            self.ctx.disable(moderngl.BLEND)
            out.clear(0, 0, 0, 1)
            self.slide_tex.use(0)
            self._set(self.quad_prog, "tex", 0)
            self._quad(self.quad_prog)
        else:
            scene = self._scene(fr)
            bloom = self._bloom(scene) if fr.bloom else self.blur_tex[1]
            if not fr.bloom:
                self.blur_fbo[1].clear(0, 0, 0, 1)
            self._composite(fr, scene, bloom, out)
            self._stars(fr)
        self._draw_overlay()


def default_frame(shape_count_tilts):
    """A neutral per-frame state, useful for tests."""
    return SimpleNamespace(
        cur=0, nxt=0, morph=0.0, mvp=np.eye(4, dtype="f4"),
        tilt_a=shape_count_tilts[0], tilt_b=shape_count_tilts[0], time=0.0, scatter=0.0,
        point_size=1.5, alpha=0.25, pal=np.array(PALETTES[0][1], "f4"),
        finger=(0.0, 0.0), f_force=0.0, lod=1.0, bloom=True, trails=True,
        yaw=0.0, pitch=0.0, slide_mode=False, dim=1.0, stroke_count=0)


# =====================================================================
#                              SOUND
# =====================================================================
class SoundEngine:
    """Gentle procedural audio: soft pings and a quiet whoosh. OFF by default (key M)."""
    SR = 44100

    def __init__(self, enabled=True):
        self.ok, self.muted = False, Config.START_MUTED
        self.volume = Config.SOUND_VOLUME
        self._phase = 0.0
        self._f_cur = self._f_tgt = 110.0
        self._a_cur = self._a_tgt = 0.0
        self._n_cur = self._n_tgt = 0.0
        self._ping_f, self._ping_t = 0.0, None
        if not enabled or sd is None:
            return
        try:
            self.stream = sd.OutputStream(samplerate=self.SR, channels=1, dtype="float32",
                                          blocksize=1024, callback=self._callback)
            self.stream.start()
            self.ok = True
        except Exception as e:
            print("Sound disabled:", e)

    def set_params(self, freq, amp, whoosh):
        self._f_tgt = freq
        self._a_tgt = amp if Config.AMBIENT_HUM else 0.0
        self._n_tgt = whoosh

    def ping(self, freq):
        self._ping_f, self._ping_t = freq * 0.5, 0     # lower, softer pitch

    def toggle_mute(self):
        self.muted = not self.muted

    def _callback(self, out, frames, t, status):
        n = frames
        sig = np.zeros(n)
        if self.muted:
            out[:, 0] = 0.0
            self._ping_t = None
            return
        if Config.AMBIENT_HUM:
            f = np.linspace(self._f_cur, self._f_tgt, n); self._f_cur = self._f_tgt
            phase = self._phase + np.cumsum(TAU * f / self.SR)
            self._phase = float(phase[-1]) % TAU
            a = np.linspace(self._a_cur, self._a_tgt, n); self._a_cur = self._a_tgt
            sig += np.sin(phase) * a
        w = np.linspace(self._n_cur, self._n_tgt, n); self._n_cur = self._n_tgt
        if self._n_tgt > 0.001 or self._n_cur > 0.001:
            noise = np.convolve(np.random.randn(n), np.ones(48) / 48, mode="same")
            sig += noise * w * 0.8
        if self._ping_t is not None:                   # soft sine with slow attack
            tt = (np.arange(n) + self._ping_t) / self.SR
            env = (1 - np.exp(-tt * 120.0)) * np.exp(-tt * 6.0)
            sig += 0.12 * np.sin(TAU * self._ping_f * tt) * env
            self._ping_t += n
            if self._ping_t / self.SR > 0.7:
                self._ping_t = None
        out[:, 0] = np.tanh(sig * self.volume * 2.0).astype("f4")

    def close(self):
        if self.ok:
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass


# =====================================================================
#                              VOICE
# =====================================================================
class VoiceControl(threading.Thread):
    """Offline voice commands with vosk (optional). Pushes commands to a queue."""
    VOICE_MAP = [
        ("zoom in", "zoom_in"), ("zoom out", "zoom_out"),
        ("solar", "shape:6"), ("saturn", "shape:0"), ("reactor", "shape:1"),
        ("earth", "shape:2"), ("helix", "shape:3"), ("atom", "shape:4"),
        ("galaxy", "shape:5"), ("black", "shape:7"), ("hole", "shape:7"),
        ("brain", "shape:8"), ("neural", "shape:8"), ("text", "shape:9"),
        ("next", "next"), ("previous", "prev"), ("back", "prev"),
        ("explode", "explode"), ("reform", "reform"),
        ("color", "palette"), ("colour", "palette"), ("palette", "palette"),
        ("slides", "slides"), ("presentation", "slides"),
        ("hologram", "mode:0"), ("draw", "mode:1"), ("mouse", "mode:2"),
        ("media", "mode:3"), ("clicker", "mode:4"),
        ("screenshot", "screenshot"), ("record", "video"), ("demo", "demo"),
        ("info", "info"), ("help", "help"),
        ("calibrate", "calibrate"), ("test", "test"), ("mute", "mute"), ("glow", "glow"),
    ]

    def __init__(self, commands):
        super().__init__(daemon=True)
        self.commands = commands
        self.running = True
        self.enabled = True
        self.status = "off"
        self.last_heard = ""

    def run(self):
        if vosk is None or sd is None:
            self.status = "off (pip install vosk)"
            return
        model_dir = Paths.vosk_model()
        if model_dir is None:
            self.status = "off (no vosk-model folder)"
            return
        try:
            vosk.SetLogLevel(-1)
            model = vosk.Model(model_dir)
            words = sorted({k for k, _ in self.VOICE_MAP}) + ["[unk]"]
            rec = vosk.KaldiRecognizer(model, 16000, json.dumps(words))
            audio_q = queue.Queue()

            def cb(indata, frames, t, status):
                audio_q.put(bytes(indata))

            with sd.RawInputStream(samplerate=16000, blocksize=4000, dtype="int16",
                                   channels=1, callback=cb):
                self.status = "listening"
                while self.running:
                    data = audio_q.get()
                    if rec.AcceptWaveform(data) and self.enabled:
                        text = json.loads(rec.Result()).get("text", "")
                        if text:
                            self.last_heard = text
                            cmd = self.parse(text)
                            if cmd:
                                self.commands.put(cmd)
        except Exception as e:
            self.status = "crashed"
            print("Voice control failed:", e)

    @classmethod
    def parse(cls, text):
        t = text.lower()
        for key, cmd in cls.VOICE_MAP:
            if key in t:
                return cmd
        return None

    def stop(self):
        self.running = False


# =====================================================================
#                 METRICS, ACCURACY TEST, CALIBRATION
# =====================================================================
class Metrics:
    """FPS / latency / confidence + optional CSV logging."""
    HEADER = ["t", "fps", "latency_ms", "hands", "gesture", "openness", "ratio",
              "confidence", "shape", "particles_pct"]

    def __init__(self):
        self.fps = self.latency_ms = self.confidence = 0.0
        self._file = self._writer = None
        self._t0 = time.time()
        self._n = 0

    def on_new_result(self, stamp):
        lat = (time.perf_counter() - stamp) * 1000.0
        self.latency_ms = lat if self.latency_ms == 0 else 0.9 * self.latency_ms + 0.1 * lat

    def update(self, fps, hands):
        self.fps = fps
        if hands:
            c = float(np.mean([h.score for h in hands]))
            self.confidence = c if self.confidence == 0 else 0.9 * self.confidence + 0.1 * c

    @property
    def logging(self):
        return self._file is not None

    def toggle_logging(self):
        if self.logging:
            self._file.close(); self._file = self._writer = None
            return None
        os.makedirs(Paths.LOGS, exist_ok=True)
        path = os.path.join(Paths.LOGS, datetime.datetime.now().strftime("metrics_%Y%m%d_%H%M%S.csv"))
        self._file = open(path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        self._t0, self._n = time.time(), 0
        return path

    def log(self, hands, shape_name, lod):
        if not self.logging:
            return
        h = hands[0] if hands else None
        self._writer.writerow([
            round(time.time() - self._t0, 3), round(self.fps, 1), round(self.latency_ms, 1),
            len(hands), h.label if h else "none", round(h.openness, 3) if h else "",
            round(h.ratio, 3) if h else "", round(h.score, 3) if h else "",
            shape_name, int(lod * 100)])
        self._n += 1
        if self._n % 60 == 0:
            self._file.flush()

    def close(self):
        if self.logging:
            self._file.close()


class AccuracyTest:
    """Guided test: show each gesture for a few seconds, measure accuracy."""
    PREP, DURATION = 2.0, 4.0

    def __init__(self):
        self.active = False
        self.result_lines = []

    def start(self):
        self.active = True
        self.idx, self.t = 0, 0.0
        self.stats = {g: [0, 0, 0] for g in GestureRecognizer.LABELS}   # frames, with_hand, correct
        self.result_lines = []

    @property
    def target(self):
        return GestureRecognizer.LABELS[self.idx]

    def update(self, dt, hands):
        """Returns (prompt_lines) while running, [] when idle."""
        if not self.active:
            return []
        self.t += dt
        if self.t > self.PREP:
            s = self.stats[self.target]
            s[0] += 1
            if hands:
                s[1] += 1
                if hands[0].label == self.target:
                    s[2] += 1
        remaining = self.PREP + self.DURATION - self.t
        if remaining <= 0:
            self.idx += 1
            self.t = 0.0
            if self.idx >= len(GestureRecognizer.LABELS):
                self._finish()
                return []
        phase = "GET READY" if self.t <= self.PREP else "HOLD"
        return [(f"ACCURACY TEST  {self.idx + 1}/{len(GestureRecognizer.LABELS)}", False),
                (self.target, True), (f"{phase}  {max(remaining, 0):.1f}s", False)]

    def _finish(self):
        self.active = False
        rows, tot_c, tot_h = [], 0, 0
        for g, (frames, with_hand, correct) in self.stats.items():
            acc = 100.0 * correct / with_hand if with_hand else 0.0
            det = 100.0 * with_hand / frames if frames else 0.0
            rows.append([g, frames, with_hand, correct, round(acc, 1), round(det, 1)])
            tot_c += correct; tot_h += with_hand
        overall = 100.0 * tot_c / tot_h if tot_h else 0.0
        with open(Paths.ACCURACY, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gesture", "frames", "frames_with_hand", "correct_frames",
                        "accuracy_pct", "detection_rate_pct"])
            w.writerows(rows)
            w.writerow(["OVERALL", "", tot_h, tot_c, round(overall, 1), ""])
        self.result_lines = [f"{r[0]:<10} acc {r[4]:5.1f}%  det {r[5]:5.1f}%" for r in rows]
        self.result_lines.append(f"OVERALL ACCURACY {overall:.1f}%  (saved accuracy_results.csv)")
        for line in self.result_lines:
            print(line)


class CalibrationWizard:
    """Measures the user's fist and open-hand finger ratios."""
    STEPS = [("MAKE A FIST", "fist"), ("OPEN YOUR HAND WIDE", "open")]
    PREP, TOTAL = 2.0, 4.0

    def __init__(self, thresholds):
        self.thr = thresholds
        self.active = False
        self.message = ""

    def start(self):
        self.active, self.step, self.t = True, 0, 0.0
        self.samples = {"fist": [], "open": []}
        self.message = ""

    def update(self, dt, hands):
        if not self.active:
            return []
        self.t += dt
        key = self.STEPS[self.step][1]
        if self.t > self.PREP and hands:
            self.samples[key].append(hands[0].ratio)
        if self.t >= self.TOTAL:
            self.step += 1
            self.t = 0.0
            if self.step >= len(self.STEPS):
                self._finish()
                return []
        return [("CALIBRATION", False), (self.STEPS[self.step][0], True),
                (f"{max(self.TOTAL - self.t, 0):.1f}s", False)]

    def _finish(self):
        self.active = False
        f, o = self.samples["fist"], self.samples["open"]
        if len(f) >= 10 and len(o) >= 10:
            fist = statistics.median(f) * 1.04
            open_ = max(statistics.median(o) * 0.94, fist + 0.35)
            self.thr.fist, self.thr.open = fist, open_
            self.thr.save()
            self.message = f"CALIBRATED  fist {fist:.2f}  open {open_:.2f}"
        else:
            self.message = "CALIBRATION FAILED - no hand seen"
        print(self.message)


# =====================================================================
#                      RECORD / REPLAY, SLIDES
# =====================================================================
class SessionRecorder:
    def __init__(self):
        self.active = False

    def start(self):
        self.active, self.t0, self.frames, self.events = True, time.time(), [], []

    def add_frame(self, hands):
        if self.active:
            self.frames.append([round(time.time() - self.t0, 3), [h.to_dict() for h in hands]])

    def add_event(self, name, val=None):
        if self.active:
            self.events.append([round(time.time() - self.t0, 3), name, val])

    def stop(self):
        self.active = False
        os.makedirs(Paths.SESSIONS, exist_ok=True)
        path = os.path.join(Paths.SESSIONS, datetime.datetime.now().strftime("session_%Y%m%d_%H%M%S.json"))
        with open(path, "w") as f:
            json.dump({"frames": self.frames, "events": self.events}, f)
        return path


class SessionPlayer:
    def __init__(self):
        self.active = False

    def start_latest(self):
        files = sorted(glob.glob(os.path.join(Paths.SESSIONS, "session_*.json")))
        if not files:
            return None
        with open(files[-1]) as f:
            data = json.load(f)
        self.frames, self.events = data["frames"], data["events"]
        if not self.frames:
            return None
        self.times = [fr[0] for fr in self.frames]
        self.duration = self.times[-1]
        self.active = True
        self._restart()
        return files[-1]

    def _restart(self):
        self.t0, self.ei = time.time(), 0

    def stop(self):
        self.active = False

    def poll(self):
        """Returns (hands, events_due). Loops when the session ends."""
        t = time.time() - self.t0
        if t > self.duration + 0.5:
            self._restart()
            t = 0.0
        i = max(0, bisect.bisect_right(self.times, t) - 1)
        hands = [Hand.from_dict(d) for d in self.frames[i][1]]
        due = []
        while self.ei < len(self.events) and self.events[self.ei][0] <= t:
            due.append(self.events[self.ei][1:])
            self.ei += 1
        return hands, due


class SlideDeck:
    """Slides from slides/*.png|jpg, or auto-generated project slides."""
    def __init__(self, w, h, title="STARK HOLOGRAM"):
        self.w, self.h, self.title = w, h, title
        self.index = 0
        self.surfaces = self._load() or self._generate()

    def __len__(self):
        return len(self.surfaces)

    @property
    def current(self):
        return self.surfaces[self.index]

    def move(self, step):
        self.index = (self.index + step) % len(self.surfaces)

    def _load(self):
        files = []
        for ext in ("png", "jpg", "jpeg"):
            files += glob.glob(os.path.join(Paths.SLIDES, f"*.{ext}"))
        surfs = []
        for path in sorted(files):
            try:
                img = pygame.image.load(path)
                s = min(self.w / img.get_width(), self.h / img.get_height())
                img = pygame.transform.smoothscale(img, (int(img.get_width() * s), int(img.get_height() * s)))
                canvas = pygame.Surface((self.w, self.h)); canvas.fill((0, 0, 0))
                canvas.blit(img, ((self.w - img.get_width()) // 2, (self.h - img.get_height()) // 2))
                surfs.append(canvas)
            except Exception as e:
                print("Slide skipped:", path, e)
        return surfs

    def _generate(self):
        big = pygame.font.SysFont("consolas,dejavusansmono", 54, bold=True)
        mid = pygame.font.SysFont("consolas,dejavusansmono", 30)
        slides = [
            (self.title, ["Gesture-controlled particle hologram",
                          "Touchless 3D interaction with Python, MediaPipe and OpenGL"]),
            ("HOW IT WORKS", ["Webcam  ->  MediaPipe hand landmarks",
                              "Landmarks  ->  gesture recognizer (fist, open, pinch, point...)",
                              "Gestures  ->  GPU particle renderer (700,000+ particles)",
                              "Bloom, trails and sound react to your hands"]),
            ("GESTURES", ["Fist / open hand  : zoom", "Two hands : scale and roll",
                          "Pinch : explode     Point : attract particles",
                          "Thumbs up : next object     Peace : color palette",
                          "Swipe : change slides"]),
            ("RESULTS", ["Press A in the app to run the accuracy test",
                         "Press L to log FPS, latency and confidence to CSV",
                         "Press B to benchmark FPS at 100% / 50% / 25% / 10% particles"]),
            ("THANK YOU", ["Questions?", "(try controlling it yourself!)"]),
        ]
        out = []
        for title, lines in slides:
            s = pygame.Surface((self.w, self.h)); s.fill((2, 4, 14))
            pygame.draw.rect(s, (0, 160, 255), (40, 40, self.w - 80, self.h - 80), 2)
            pygame.draw.line(s, (0, 160, 255), (80, 150), (self.w - 80, 150), 2)
            s.blit(big.render(title, True, (140, 230, 255)), (80, 70))
            for i, line in enumerate(lines):
                s.blit(mid.render(line, True, (210, 240, 255)), (100, 200 + 60 * i))
            out.append(s)
        return out


# =====================================================================
#       PRACTICAL FEATURES  (control modes, capture, kiosk, info)
# =====================================================================
class OsControl:
    """Windows mouse/keyboard injection through ctypes (no extra packages)."""
    VK = {"right": 0x27, "left": 0x25, "esc": 0x1B, "f5": 0x74,
          "vol_up": 0xAF, "vol_down": 0xAE, "mute": 0xAD,
          "play": 0xB3, "next": 0xB0, "prev": 0xB1}

    def __init__(self):
        self.ok = False
        self.sw = self.sh = 0
        if sys.platform == "win32":
            try:
                self.user32 = ctypes.windll.user32
                self.sw = self.user32.GetSystemMetrics(0)
                self.sh = self.user32.GetSystemMetrics(1)
                self.ok = True
            except Exception:
                pass

    def move(self, x, y):
        if self.ok:
            self.user32.SetCursorPos(int(x), int(y))

    def button(self, down):
        if self.ok:
            self.user32.mouse_event(0x0002 if down else 0x0004, 0, 0, 0, 0)

    def wheel(self, delta):
        if self.ok:
            self.user32.mouse_event(0x0800, 0, 0, ctypes.c_ulong(int(delta) & 0xFFFFFFFF), 0)

    def tap(self, name):
        if self.ok:
            vk = self.VK[name]
            self.user32.keybd_event(vk, 0, 0, 0)
            self.user32.keybd_event(vk, 0, 0x0002, 0)


class ControlMode(ABC):
    """A gesture-driven mode other than the hologram (polymorphic)."""
    name = "MODE"
    hint = ""
    needs_os = False

    @abstractmethod
    def update(self, hand, now, dt):
        """Process one frame. `hand` may be None. Returns a status string."""

    def on_exit(self):
        pass


class AirDrawMode(ControlMode):
    """Draw glowing strokes in the air with your index finger."""
    name = "AIR DRAW"
    hint = "point = draw | open palm 1 s = clear | thumbs-up 1.5 s = exit"
    MAX = Config.MAX_STROKE_POINTS

    def __init__(self):
        self.pts = np.zeros((self.MAX, 3), "f4")
        self.n = 0
        self.last = None
        self.dirty = False
        self.clear_trig = HoldTrigger(1.0, 0.5)

    def clear(self):
        self.n, self.last, self.dirty = 0, None, True

    def _add(self, x, y):
        if self.n >= self.MAX:                       # drop the oldest 10 %
            keep = self.MAX - self.MAX // 10
            self.pts[:keep] = self.pts[self.MAX - keep:]
            self.n = keep
        tone = 0.5 + 0.5 * math.sin(self.n * 0.0025)
        self.pts[self.n] = (x + np.random.normal(0, 0.0015), y + np.random.normal(0, 0.0015), tone)
        self.n += 1

    def update(self, hand, now, dt):
        drawing = hand is not None and hand.point
        if drawing:
            x, y = hand.fx * 2 - 1, 1 - hand.fy * 2
            if self.last is not None:
                dx, dy = x - self.last[0], y - self.last[1]
                steps = min(60, max(1, int(math.hypot(dx, dy) / 0.004)))
                for i in range(1, steps + 1):
                    self._add(self.last[0] + dx * i / steps, self.last[1] + dy * i / steps)
            else:
                self._add(x, y)
            self.last = (x, y)
            self.dirty = True
        else:
            self.last = None
        palm = hand is not None and hand.openness > 0.85 and not hand.pinch
        if self.clear_trig.update(palm, dt):
            self.clear()
        return f"AIR DRAW  {self.n:,} pts  " + ("DRAWING" if drawing else "point to draw")


class AirMouseMode(ControlMode):
    """Index finger moves the Windows cursor, pinch = click / drag, peace = scroll."""
    name = "AIR MOUSE"
    hint = "index = cursor | pinch = click/drag | peace + move = scroll | thumbs-up 1.5 s = exit"
    needs_os = True

    def __init__(self, osc):
        self.osc = osc
        self.pos = None
        self.down = False
        self.last_cy = None

    def update(self, hand, now, dt):
        if hand is None:
            self._release()
            self.last_cy = None
            return "AIR MOUSE - show your hand"
        if hand.peace:
            if self.last_cy is not None:
                self.osc.wheel(-(hand.cy - self.last_cy) * 5000)
            self.last_cy = hand.cy
            return "AIR MOUSE  SCROLL"
        self.last_cy = None
        u = clamp01((hand.mx - 0.18) / 0.64)
        v = clamp01((hand.my - 0.20) / 0.55)
        tx, ty = u * (self.osc.sw - 1), v * (self.osc.sh - 1)
        if self.pos is None:
            self.pos = [tx, ty]
        k = 1 - math.exp(-dt * 14)
        self.pos[0] += (tx - self.pos[0]) * k
        self.pos[1] += (ty - self.pos[1]) * k
        self.osc.move(*self.pos)
        if hand.pinch and not self.down:
            self.down = True
            self.osc.button(True)
        elif not hand.pinch and self.down:
            self._release()
        return "AIR MOUSE  " + ("CLICK / DRAG" if self.down else "move")

    def _release(self):
        if self.down:
            self.osc.button(False)
            self.down = False

    def on_exit(self):
        self._release()
        self.pos = None


class MediaMode(ControlMode):
    """Swipe = next/prev track, pinch + move up/down = volume, palm = play/pause."""
    name = "MEDIA"
    hint = "swipe = track | pinch + move up/down = volume | palm 1 s = play/pause | fist 1 s = mute"
    needs_os = True
    STEP = 0.025

    def __init__(self, osc):
        self.osc = osc
        self.swipe = SwipeDetector()
        self.play_trig = HoldTrigger(0.9, 1.5)
        self.mute_trig = HoldTrigger(0.9, 1.5)
        self.prev_cy, self.acc = None, 0.0
        self.msg, self.msg_t = "", 0.0

    def _say(self, text):
        self.msg, self.msg_t = text, 1.5

    def update(self, hand, now, dt):
        self.msg_t = max(0.0, self.msg_t - dt)
        if hand is None:
            self.swipe.update(None, now, dt)
            self.prev_cy, self.acc = None, 0.0
            return "MEDIA - show your hand"
        if hand.pinch:
            if self.prev_cy is not None:
                self.acc += self.prev_cy - hand.cy
                while self.acc > self.STEP:
                    self.osc.tap("vol_up"); self.acc -= self.STEP; self._say("VOLUME +")
                while self.acc < -self.STEP:
                    self.osc.tap("vol_down"); self.acc += self.STEP; self._say("VOLUME -")
            self.prev_cy = hand.cy
            self.swipe.update(None, now, dt)
        else:
            self.prev_cy, self.acc = None, 0.0
            sw = self.swipe.update(hand.cx, now, dt)
            if sw:
                self.osc.tap("next" if sw > 0 else "prev")
                self._say("NEXT TRACK" if sw > 0 else "PREVIOUS TRACK")
        palm = hand.openness > 0.85 and not (hand.pinch or hand.peace or hand.point or hand.thumb_up)
        if self.play_trig.update(palm, dt):
            self.osc.tap("play"); self._say("PLAY / PAUSE")
        if self.mute_trig.update(hand.label == "FIST", dt):
            self.osc.tap("mute"); self._say("MUTE")
        return "MEDIA  " + (self.msg if self.msg_t > 0 else hand.label)


class ClickerMode(ControlMode):
    """Presentation clicker for real PowerPoint / PDF slides (sends arrow keys)."""
    name = "CLICKER"
    hint = "swipe left = next slide, right = previous | peace 1 s = start show (F5) | fist 1 s = ESC"
    needs_os = True

    def __init__(self, osc):
        self.osc = osc
        self.swipe = SwipeDetector()
        self.start_trig = HoldTrigger(1.0, 2.0)
        self.esc_trig = HoldTrigger(1.0, 2.0)
        self.msg, self.msg_t = "", 0.0

    def update(self, hand, now, dt):
        self.msg_t = max(0.0, self.msg_t - dt)
        if hand is None:
            self.swipe.update(None, now, dt)
            return "CLICKER - show your hand"
        sw = self.swipe.update(hand.cx, now, dt)
        if sw:
            self.osc.tap("right" if sw > 0 else "left")
            self.msg, self.msg_t = ("NEXT SLIDE" if sw > 0 else "PREVIOUS SLIDE"), 1.5
        if self.start_trig.update(hand.peace, dt):
            self.osc.tap("f5"); self.msg, self.msg_t = "START SLIDESHOW", 1.5
        if self.esc_trig.update(hand.label == "FIST", dt):
            self.osc.tap("esc"); self.msg, self.msg_t = "ESCAPE", 1.5
        return "CLICKER  " + (self.msg if self.msg_t > 0 else "swipe to change slides")


class ScreenCapture:
    """Screenshots (PNG) and screen recording (MP4) of the hologram window."""
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.writer = None
        self.path = None
        self._last = 0.0

    @property
    def recording(self):
        return self.writer is not None

    def _grab(self, fbo):
        data = fbo.read(components=3, alignment=1)
        return np.frombuffer(data, np.uint8).reshape(self.h, self.w, 3)[::-1]   # flip to top-down RGB

    def screenshot(self, fbo):
        os.makedirs(Paths.SHOTS, exist_ok=True)
        path = os.path.join(Paths.SHOTS, datetime.datetime.now().strftime("shot_%Y%m%d_%H%M%S.png"))
        arr = np.ascontiguousarray(self._grab(fbo))
        pygame.image.save(pygame.image.frombuffer(arr.tobytes(), (self.w, self.h), "RGB"), path)
        return path

    def toggle_video(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            return None
        if cv2 is None:
            return ""
        os.makedirs(Paths.VIDEOS, exist_ok=True)
        self.path = os.path.join(Paths.VIDEOS, datetime.datetime.now().strftime("hologram_%Y%m%d_%H%M%S.mp4"))
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (self.w, self.h))
        self._last = 0.0
        return self.path

    def feed(self, fbo):
        if self.writer is None:
            return
        now = time.time()
        if now - self._last >= 1 / 30:
            self._last = now
            arr = np.ascontiguousarray(self._grab(fbo))
            self.writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


class KioskMode:
    """Auto-demo: when nobody is in front of the camera, cycle objects and colors."""
    IDLE, STEP = 8.0, 9.0

    def __init__(self):
        self.enabled = False
        self.idle = self.timer = 0.0
        self.count = 0

    def update(self, dt, has_hand):
        if not self.enabled:
            return None
        if has_hand:
            self.idle = self.timer = 0.0
            return None
        self.idle += dt
        if self.idle < self.IDLE:
            return None
        self.timer += dt
        if self.timer >= self.STEP:
            self.timer = 0.0
            self.count += 1
            return "palette" if self.count % 3 == 0 else "shape"
        return None


class InfoPanel:
    """Educational facts shown next to the current object (key I)."""
    FACTS = {
        "SATURN": ["Gas giant, 6th planet from the Sun",
                   "Equatorial radius ~58,200 km (9x Earth)",
                   "Rings are mostly water ice",
                   "270+ known moons (Titan is the largest)"],
        "ARC REACTOR": ["Fictional compact fusion power source",
                        "Real fusion confines ~100 million C plasma",
                        "Tokamaks use magnetic fields as the 'bottle'"],
        "EARTH": ["Radius 6,371 km, about 4.54 billion years old",
                  "~71% of the surface is covered by water",
                  "23.4 degree axial tilt causes the seasons"],
        "DNA HELIX": ["Two strands of nucleotides: A, T, G, C",
                      "Pairing rule: A-T and G-C",
                      "~3.2 billion base pairs in the human genome",
                      "One helix turn is ~10.5 base pairs (~3.4 nm)"],
        "ATOM": ["Nucleus = protons + neutrons",
                 "An atom is ~0.1 nm wide, the nucleus ~10,000x smaller",
                 "Real electrons are probability clouds, not orbits"],
        "GALAXY": ["Milky Way: 100-400 billion stars",
                   "~100,000 light-years across",
                   "Spiral arms are density waves",
                   "A supermassive black hole sits at the center"],
        "SOLAR SYSTEM": ["8 planets, ~4.6 billion years old",
                         "Sunlight takes ~8 min 20 s to reach Earth",
                         "The asteroid belt lies between Mars and Jupiter"],
        "BLACK HOLE": ["Event horizon: nothing can escape, not even light",
                       "The accretion disk glows at millions of degrees",
                       "First images: M87* (2019), Sagittarius A* (2022)"],
        "NEURAL NET": ["Human brain: ~86 billion neurons",
                       "~100 trillion synapses",
                       "Artificial neural networks are loosely inspired by it"],
        "TEXT": ["Press T and type any word",
                 "Use | for a new line (HELLO|WORLD)"],
    }

    def __init__(self):
        self.visible = False

    def lines(self, name):
        return self.FACTS.get(name, []) if self.visible else []


HELP_LINES = [
    "HOLOGRAM MODE",
    "  Fist / open hand = zoom        Two hands = scale + roll",
    "  Pinch = explode                Point = attract particles (X = repel)",
    "  Thumbs up = next object        Peace sign = next color",
    "TAB = switch mode: HOLOGRAM > AIR DRAW > AIR MOUSE > MEDIA > CLICKER",
    "  AIR DRAW  point = draw, open palm 1 s = clear",
    "  AIR MOUSE index = cursor, pinch = click/drag, peace + move = scroll",
    "  MEDIA     swipe = track, pinch + up/down = volume, palm = play/pause",
    "  CLICKER   swipe = slides (arrow keys), peace 1 s = F5, fist 1 s = ESC",
    "  In any mode except hologram: hold thumbs-up 1.5 s to go back",
    "OBJECTS: 1-9 and 0, arrows or SPACE.   P color   T type text   I info",
    "TOOLS: F12 photo   F9 video   D auto-demo   S slides   A accuracy test",
    "       C calibrate   B particle budget   G glow   R trails   L log CSV",
    "       F5 record session   F6 replay   M sound   V voice   H hide HUD",
    "Press F1 to close this help",
]


# =====================================================================
#                           THE APPLICATION
# =====================================================================
class HologramApp:
    def __init__(self):
        self.W, self.H = Config.WIDTH, Config.HEIGHT
        self.thr = GestureThresholds()
        self.recognizer = GestureRecognizer(self.thr)
        self.tracker = HandTracker(self.recognizer)
        self.tracker.start()
        self.commands = queue.Queue()
        self.voice = VoiceControl(self.commands)
        if Config.ENABLE_VOICE:
            self.voice.start()

        print("Generating particles (can take ~10-20 s)...")
        pygame.init()
        pygame.font.init()
        self.library = ShapeLibrary(Config.N_PARTICLES)
        pos_list, col_list, seed = self.library.generate_all()

        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)
        pygame.display.set_mode((self.W, self.H), pygame.OPENGL | pygame.DOUBLEBUF)
        pygame.display.set_caption("Stark Hologram Pro - gesture controlled")
        self.ctx = moderngl.create_context()
        self.renderer = Renderer(self.ctx, self.W, self.H, pos_list, col_list, seed)
        del pos_list, col_list

        self.sound = SoundEngine(Config.ENABLE_SOUND)
        self.metrics = Metrics()
        self.accuracy = AccuracyTest()
        self.calibration = CalibrationWizard(self.thr)
        self.recorder = SessionRecorder()
        self.player = SessionPlayer()
        self.deck = SlideDeck(self.W, self.H)
        self.swipe = SwipeDetector()
        self.thumb_trig, self.peace_trig = HoldTrigger(), HoldTrigger()
        self.exit_trig = HoldTrigger(1.5, 1.0)
        self.osc = OsControl()
        self.draw_mode = AirDrawMode()
        self.modes = [None, self.draw_mode, AirMouseMode(self.osc),
                      MediaMode(self.osc), ClickerMode(self.osc)]
        self.mode_i = 0
        self.capture = ScreenCapture(self.W, self.H)
        self.kiosk = KioskMode()
        self.info = InfoPanel()
        self.show_help = False
        self.text_idx = self.library.index_of(TextShape)

        # state
        self.cur = self.nxt = 0
        self.pending = None
        self.morph = 0.0
        self.pal_i = 0
        self.pal_cur = np.array(PALETTES[0][1], "f4")
        self.yaw = self.pitch = self.roll = 0.0
        self.t_yaw = self.t_pitch = 0.0
        self.dist, self.scat = 8.0, 0.0
        self.manual_dist = None
        self.explode_timer = 0.0
        self.f_force, self.finger = 0.0, (0.0, 0.0)
        self.attract = True
        self.lod_i = 0
        self.bloom, self.trails = True, True
        self.show_hud = True
        self.present_mode = False
        self.typing, self.type_buffer = False, ""
        self.toast, self.toast_t = "", 0.0
        self.status = ""
        self.overlay_timer = 0.0
        self.want_shot = False
        self._last_seq = -1
        self.proj = Mat.perspective(np.radians(50), self.W / self.H, 0.1, 100)
        self.clock = pygame.time.Clock()
        self.t0 = time.time()
        self.running = True
        self.notify("Press F1 for help" + ("  |  tip: press C to calibrate" if not self.thr.calibrated else ""), 6)

    # ------------------------------------------------------------ properties
    @property
    def mode(self):
        return self.modes[self.mode_i]

    # ------------------------------------------------------------ actions
    def notify(self, text, secs=3.0):
        self.toast, self.toast_t = text, secs

    def go_shape(self, idx, record=True):
        idx %= len(self.library)
        if self.nxt == self.cur and idx != self.cur:
            self.nxt, self.morph = idx, 0.0
            self.sound.ping(660)
        elif self.nxt != self.cur and idx != self.nxt:
            self.pending = idx
        if record:
            self.recorder.add_event("shape", idx)

    def step_shape(self, step, record=True):
        base = self.nxt if self.nxt != self.cur else self.cur
        self.go_shape(base + step, record)

    def set_palette(self, idx, record=True):
        self.pal_i = idx % len(PALETTES)
        self.sound.ping(880)
        if record:
            self.recorder.add_event("palette", self.pal_i)

    def start_explode(self, record=True):
        self.explode_timer = 1.8
        self.sound.ping(300)
        if record:
            self.recorder.add_event("explode")

    def set_mode(self, i):
        i %= len(self.modes)
        m = self.modes[i]
        if m is not None and m.needs_os and not self.osc.ok:
            self.notify(f"{m.name} needs Windows")
            return
        if self.mode is not None:
            self.mode.on_exit()
        self.mode_i = i
        if i != 0:
            self.present_mode = False
        self.notify("MODE: HOLOGRAM" if m is None else f"{m.name}: {m.hint}", 6)
        self.sound.ping(520)

    def cycle_mode(self):
        for step in range(1, len(self.modes) + 1):
            i = (self.mode_i + step) % len(self.modes)
            m = self.modes[i]
            if m is not None and m.needs_os and not self.osc.ok:
                continue
            self.set_mode(i)
            return

    def toggle_present(self, value=None, record=True):
        if self.mode_i != 0:
            self.set_mode(0)
        self.present_mode = (not self.present_mode) if value is None else bool(value)
        if self.present_mode:
            self.renderer.set_slide(self.deck.current)
        self.notify("PRESENTATION MODE: swipe left/right" if self.present_mode else "PRESENTATION OFF")
        if record:
            self.recorder.add_event("slides", int(self.present_mode))

    def apply_event(self, name, val):
        if name == "shape": self.go_shape(val, record=False)
        elif name == "palette": self.set_palette(val, record=False)
        elif name == "explode": self.start_explode(record=False)
        elif name == "slides": self.toggle_present(bool(val), record=False)

    def rebuild_text(self):
        pos, col = self.library.regenerate(self.text_idx)
        self.renderer.upload_shape(self.text_idx, pos, col)
        self.go_shape(self.text_idx)

    def cycle_lod(self):
        self.lod_i = (self.lod_i + 1) % len(Config.LOD_STEPS)
        lod = Config.LOD_STEPS[self.lod_i]
        self.notify(f"PARTICLE BUDGET {int(lod * 100)}%  ({int(self.renderer.n * lod):,} drawn)")

    def toggle_video(self):
        path = self.capture.toggle_video()
        if path is None:
            self.notify("VIDEO SAVED: " + os.path.basename(self.capture.path or ""))
        elif path == "":
            self.notify("VIDEO needs opencv (cv2)")
        else:
            self.notify("RECORDING VIDEO... press F9 to stop", 5)

    def handle_command(self, cmd):
        if cmd.startswith("shape:"): self.go_shape(int(cmd.split(":")[1]))
        elif cmd.startswith("mode:"): self.set_mode(int(cmd.split(":")[1]))
        elif cmd == "next": self.step_shape(1)
        elif cmd == "prev": self.step_shape(-1)
        elif cmd == "explode": self.start_explode()
        elif cmd == "reform": self.explode_timer = 0.0
        elif cmd == "palette": self.set_palette(self.pal_i + 1)
        elif cmd == "zoom_in": self.manual_dist = max(3.2, self.dist - 3.0)
        elif cmd == "zoom_out": self.manual_dist = min(11.5, self.dist + 3.0)
        elif cmd == "slides": self.toggle_present()
        elif cmd == "calibrate": self.calibration.start()
        elif cmd == "test": self.accuracy.start()
        elif cmd == "mute": self.toggle_sound()
        elif cmd == "glow": self.bloom = not self.bloom
        elif cmd == "screenshot": self.want_shot = True
        elif cmd == "video": self.toggle_video()
        elif cmd == "demo": self.toggle_kiosk()
        elif cmd == "info": self.info.visible = not self.info.visible
        elif cmd == "help": self.show_help = not self.show_help
        self.notify(f"VOICE: {self.voice.last_heard.upper()}", 2.0)

    def toggle_sound(self):
        self.sound.toggle_mute()
        self.notify("SOUND OFF" if self.sound.muted else "SOUND ON")

    def toggle_kiosk(self):
        self.kiosk.enabled = not self.kiosk.enabled
        self.kiosk.idle = self.kiosk.timer = 0.0
        self.notify("AUTO-DEMO ON (starts after 8 s without a hand)" if self.kiosk.enabled else "AUTO-DEMO OFF")

    # ------------------------------------------------------------ input
    def on_key(self, e):
        if self.typing:
            if e.key == pygame.K_RETURN:
                self.typing = False
                self.library.shapes[self.text_idx].set_text(self.type_buffer)
                self.rebuild_text()
                self.notify(f"TEXT: {self.type_buffer.upper()}")
            elif e.key == pygame.K_ESCAPE:
                self.typing = False
            elif e.key == pygame.K_BACKSPACE:
                self.type_buffer = self.type_buffer[:-1]
            elif e.unicode and e.unicode.isprintable() and len(self.type_buffer) < 24:
                self.type_buffer += e.unicode
            return
        k = e.key
        if k == pygame.K_ESCAPE: self.running = False
        elif k in (pygame.K_RIGHT, pygame.K_SPACE): self.step_shape(1)
        elif k == pygame.K_LEFT: self.step_shape(-1)
        elif pygame.K_1 <= k <= pygame.K_9: self.go_shape(k - pygame.K_1)
        elif k == pygame.K_0: self.go_shape(9)
        elif k == pygame.K_p: self.set_palette(self.pal_i + 1)
        elif k == pygame.K_TAB: self.cycle_mode()
        elif k == pygame.K_F1: self.show_help = not self.show_help
        elif k == pygame.K_i: self.info.visible = not self.info.visible
        elif k == pygame.K_d: self.toggle_kiosk()
        elif k == pygame.K_F12: self.want_shot = True
        elif k == pygame.K_F9: self.toggle_video()
        elif k == pygame.K_a: self.accuracy.start()
        elif k == pygame.K_c: self.calibration.start()
        elif k == pygame.K_s: self.toggle_present()
        elif k == pygame.K_t: self.typing, self.type_buffer = True, ""
        elif k == pygame.K_b: self.cycle_lod()
        elif k == pygame.K_g: self.bloom = not self.bloom
        elif k == pygame.K_r: self.trails = not self.trails
        elif k == pygame.K_m: self.toggle_sound()
        elif k == pygame.K_v:
            self.voice.enabled = not self.voice.enabled
            self.notify("VOICE ON" if self.voice.enabled else "VOICE OFF")
        elif k == pygame.K_h: self.show_hud = not self.show_hud
        elif k == pygame.K_x:
            self.attract = not self.attract
            self.notify("POINT = ATTRACT" if self.attract else "POINT = REPEL")
        elif k == pygame.K_l:
            path = self.metrics.toggle_logging()
            self.notify(f"LOGGING TO {os.path.basename(path)}" if path else "LOGGING STOPPED")
        elif k == pygame.K_F5:
            if self.recorder.active:
                self.notify("SAVED " + os.path.basename(self.recorder.stop()))
            else:
                self.player.stop()
                self.recorder.start()
                self.notify("RECORDING SESSION... press F5 to stop")
        elif k == pygame.K_F6:
            if self.player.active:
                self.player.stop(); self.notify("REPLAY STOPPED")
            else:
                path = self.player.start_latest()
                self.notify("REPLAYING " + os.path.basename(path) if path else "NO RECORDED SESSION")

    # ------------------------------------------------------------ update
    def _read_hands(self):
        if self.player.active:
            hands, due = self.player.poll()
            for ev in due:
                self.apply_event(ev[0], ev[1] if len(ev) > 1 else None)
            return hands
        snap = self.tracker.snapshot()
        if snap.seq != self._last_seq:
            self._last_seq = snap.seq
            if snap.stamp:
                self.metrics.on_new_result(snap.stamp)
        return snap.hands

    def update(self, dt):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.running = False
            elif e.type == pygame.KEYDOWN:
                self.on_key(e)
        while not self.commands.empty():
            self.handle_command(self.commands.get())

        hands = self._read_hands()
        self.recorder.add_frame(hands)
        self.metrics.update(self.clock.get_fps(), hands)
        self.toast_t = max(0.0, self.toast_t - dt)
        busy = self.accuracy.active or self.calibration.active
        replay = self.player.active
        mode = self.mode
        holo = mode is None

        center = []
        center += self.calibration.update(dt, hands)
        center += self.accuracy.update(dt, hands)
        if self.calibration.message and not self.calibration.active:
            self.notify(self.calibration.message, 5)
            self.calibration.message = ""
            self.sound.ping(1000)

        k = 1 - math.exp(-dt * 6)
        pinch_any = any(h.pinch for h in hands)
        point_hand = next((h for h in hands if h.point), None)
        target_dist = self.dist
        t_roll = 0.0
        self.status = "NO HAND - AUTO ROTATE"

        if not holo:
            self.t_yaw += dt * 0.25
            self.status = mode.update(hands[0] if hands else None, time.time(), dt)
            if self.exit_trig.update(any(h.thumb_up for h in hands), dt):
                self.set_mode(0)
        elif self.present_mode:
            sw = self.swipe.update(hands[0].cx if hands else None, time.time(), dt)
            if sw:
                self.deck.move(sw)
                self.renderer.set_slide(self.deck.current)
                self.sound.ping(760)
            self.status = f"SLIDE {self.deck.index + 1}/{len(self.deck)}  swipe hand left/right"
        else:
            if len(hands) >= 2:
                hs = sorted(hands[:2], key=lambda h: h.cx)
                mx, my = (hs[0].cx + hs[1].cx) / 2, (hs[0].cy + hs[1].cy) / 2
                dx, dy = (hs[1].cx - hs[0].cx) * 1.333, hs[1].cy - hs[0].cy
                spread = clamp01((math.hypot(dx, dy) - 0.15) / 0.6)
                target_dist = 11.0 - 7.8 * spread
                t_roll = -math.atan2(dy, dx)
                self.t_yaw, self.t_pitch = (mx - 0.5) * TAU, (my - 0.5) * 1.6
                self.status = f"TWO HANDS  SCALE {spread * 100:3.0f}%"
                self.manual_dist = None
            elif len(hands) == 1:
                h = hands[0]
                self.t_yaw, self.t_pitch = (h.cx - 0.5) * TAU, (h.cy - 0.5) * 1.6
                if not h.point:
                    target_dist = 3.4 + h.openness * 8.0
                self.status = f"ONE HAND  {h.label}  OPEN {h.openness * 100:3.0f}%"
                self.manual_dist = None
            else:
                self.t_yaw += dt * 0.25
                if self.manual_dist is not None:
                    target_dist = self.manual_dist
            if pinch_any:
                self.status += "  [EXPLODE]"

        if self.explode_timer > 0:
            self.explode_timer -= dt

        free = holo and not busy and not self.present_mode
        if free and not replay:
            if self.thumb_trig.update(any(h.thumb_up for h in hands), dt):
                self.step_shape(1)
            if self.peace_trig.update(any(h.peace for h in hands), dt):
                self.set_palette(self.pal_i + 1)
        if free:
            act = self.kiosk.update(dt, bool(hands))
            if act == "shape":
                self.step_shape(1, record=False)
            elif act == "palette":
                self.set_palette(self.pal_i + 1, record=False)

        self.yaw += (self.t_yaw - self.yaw) * k
        self.pitch += (self.t_pitch - self.pitch) * k
        self.roll += (t_roll - self.roll) * k
        self.dist += (target_dist - self.dist) * k
        explode = (pinch_any and free) or self.explode_timer > 0
        self.scat += ((1.6 if explode else 0.0) - self.scat) * (1 - math.exp(-dt * 4))

        # finger gravity
        if point_hand is not None and free:
            self.finger = (point_hand.fx * 2 - 1, 1 - point_hand.fy * 2)
            tgt = 0.9 if self.attract else -0.9
            self.status += "  [ATTRACT]" if self.attract else "  [REPEL]"
        else:
            tgt = 0.0
        self.f_force += (tgt - self.f_force) * (1 - math.exp(-dt * 8))
        if abs(self.f_force) < 0.01:
            self.f_force = 0.0

        # morph state machine
        if self.nxt == self.cur and self.pending is not None:
            if self.pending != self.cur:
                self.nxt, self.morph = self.pending, 0.0
            self.pending = None
        if self.nxt != self.cur:
            self.morph += dt / Config.MORPH_TIME
            if self.morph >= 1.0:
                self.cur, self.morph = self.nxt, 0.0

        self.pal_cur += (np.array(PALETTES[self.pal_i][1], "f4") - self.pal_cur) * (1 - math.exp(-dt * 4))

        zoom = 1 - clamp01((self.dist - 3.2) / 8.0)
        self.sound.set_params(70 + 160 * zoom, 0.0,
                              0.12 * math.sin(math.pi * self.morph) + 0.08 * clamp01(self.scat))

        self.metrics.log(hands, self.library.names[self.cur], Config.LOD_STEPS[self.lod_i])
        return center

    # ------------------------------------------------------------ draw
    def build_frame(self):
        model = Mat.rot_x(self.pitch) @ Mat.rot_y(self.yaw) @ Mat.rot_z(self.roll)
        mvp = self.proj @ Mat.translate_z(-self.dist) @ model
        tilts = self.library.tilts
        drawing = self.mode is self.draw_mode
        return SimpleNamespace(
            cur=self.cur, nxt=self.nxt, morph=self.morph, mvp=mvp,
            tilt_a=tilts[self.cur], tilt_b=tilts[self.nxt],
            time=time.time() - self.t0, scatter=self.scat,
            point_size=float(np.clip(5.5 / self.dist, 1.0, 3.0)),
            alpha=float(np.clip(0.34 - 0.018 * self.dist, 0.12, 0.30)),
            pal=self.pal_cur, finger=self.finger, f_force=self.f_force,
            lod=Config.LOD_STEPS[self.lod_i], bloom=self.bloom, trails=self.trails,
            yaw=self.yaw, pitch=self.pitch, slide_mode=self.present_mode,
            dim=1.0 if self.mode is None else 0.45,
            stroke_count=self.draw_mode.n if drawing else 0)

    def update_overlay(self, dt, center):
        self.overlay_timer -= dt
        if self.overlay_timer > 0:
            return
        self.overlay_timer = 0.1
        names = self.library.names
        title = names[self.cur] if self.nxt == self.cur else f"{names[self.cur]} > {names[self.nxt]}"
        if self.present_mode:
            title = "PRESENTATION"
        elif self.mode is not None:
            title = self.mode.name
        m, lod = self.metrics, Config.LOD_STEPS[self.lod_i]
        left = [self.status,
                f"FPS {m.fps:4.0f}   LATENCY {m.latency_ms:4.0f} ms   CONF {m.confidence * 100:3.0f}%",
                f"PARTICLES {int(self.renderer.n * lod):,} ({int(lod * 100)}%)   "
                f"GLOW {'ON' if self.bloom else 'OFF'}   TRAILS {'ON' if self.trails else 'OFF'}"]
        flags = []
        if self.recorder.active: flags.append("REC-SESSION")
        if self.capture.recording: flags.append("REC-VIDEO")
        if self.player.active: flags.append("REPLAY")
        if m.logging: flags.append("LOG")
        if self.kiosk.enabled: flags.append("AUTO-DEMO")
        if self.sound.muted: flags.append("SOUND OFF (M)")
        if flags:
            left.append("  ".join(flags))
        if self.mode is not None:
            left.append(self.mode.hint)
        right = [f"PALETTE {PALETTES[self.pal_i][0]}", f"TRACKER {self.tracker.status}",
                 f"VOICE {self.voice.status}"]
        bottom = ["F1 help | TAB mode | 1-0 object | P color | I info | F12 photo | F9 video | M sound"]
        if self.toast_t > 0:
            bottom.append(self.toast)
        if self.typing:
            bottom.append(f"TYPE TEXT: {self.type_buffer}_   (Enter = show, Esc = cancel)")
        if self.accuracy.result_lines and not self.accuracy.active:
            center = center + [(l, False) for l in self.accuracy.result_lines[-7:]]
        self.renderer.overlay.update(
            self.pal_cur[1], title, left, right, bottom, center, self.show_hud,
            panel=HELP_LINES if self.show_help else None,
            info=self.info.lines(names[self.nxt if self.nxt != self.cur else self.cur]))

    def run(self):
        center = []
        while self.running:
            dt = min(self.clock.tick(60) / 1000, 0.1)
            center = self.update(dt)
            self.update_overlay(dt, center)
            if self.draw_mode.dirty:
                self.renderer.update_strokes(self.draw_mode.pts, self.draw_mode.n)
                self.draw_mode.dirty = False
            self.ctx.screen.use()
            self.renderer.render(self.build_frame(), self.ctx.screen)
            if self.want_shot:
                self.want_shot = False
                self.notify("PHOTO SAVED: " + os.path.basename(self.capture.screenshot(self.ctx.screen)))
            self.capture.feed(self.ctx.screen)
            pygame.display.flip()
            if Config.SHOW_PREVIEW and cv2 is not None:
                f = self.tracker.get_frame()
                if f is not None:
                    try:
                        cv2.imshow("camera", f)
                        cv2.waitKey(1)
                    except Exception:
                        Config.SHOW_PREVIEW = False
        self.shutdown()

    def shutdown(self):
        if self.recorder.active:
            self.recorder.stop()
        if self.mode is not None:
            self.mode.on_exit()
        self.tracker.stop()
        self.voice.stop()
        self.sound.close()
        self.metrics.close()
        self.capture.close()
        pygame.quit()
        if cv2 is not None:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


# =====================================================================
#                              SELFTEST
# =====================================================================
def selftest():
    """Renders every shape offscreen and checks the output is not black."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init(); pygame.font.init()
    backend = "egl" if sys.platform.startswith("linux") else None
    ctx = (moderngl.create_standalone_context(backend=backend) if backend
           else moderngl.create_standalone_context())
    print("GL:", ctx.info["GL_RENDERER"], ctx.info["GL_VERSION"])
    W, H, N = 640, 360, 20000
    out_dir = os.environ.get("HOLO_SELFTEST_DIR")
    lib = ShapeLibrary(N)
    pos_list, col_list, seed = lib.generate_all()
    r = Renderer(ctx, W, H, pos_list, col_list, seed)
    out_tex = ctx.texture((W, H), 3)
    out = ctx.framebuffer(color_attachments=[out_tex])
    cap = ScreenCapture(W, H)
    proj = Mat.perspective(np.radians(50), W / H, 0.1, 100)
    tilts = lib.tilts
    ok = True

    def save(name):
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            arr = np.ascontiguousarray(cap._grab(out))
            pygame.image.save(pygame.image.frombuffer(arr.tobytes(), (W, H), "RGB"),
                              os.path.join(out_dir, name + ".png"))

    for i in range(len(lib)):
        for step in range(4):                       # a few frames so trails build up
            fr = default_frame(tilts)
            model = Mat.rot_y(0.4) @ Mat.rot_x(0.2)
            fr.mvp = proj @ Mat.translate_z(-8.0) @ model
            fr.cur = fr.nxt = i
            fr.tilt_a = fr.tilt_b = tilts[i]
            fr.time = 1.0 + step * 0.05
            r.overlay.update(fr.pal[1], lib.names[i], ["status"], ["right"], ["bottom"], [])
            r.render(fr, out)
        px = np.frombuffer(out.read(components=3), dtype=np.uint8)
        print(f"  {lib.names[i]:<13} mean brightness {px.mean():6.2f}")
        ok &= px.mean() > 1.0
        save(f"shape_{i}_{lib.names[i].replace(' ', '_')}")

    # morph + finger gravity + scatter
    fr = default_frame(tilts)
    fr.mvp = proj @ Mat.translate_z(-8.0)
    fr.cur, fr.nxt, fr.morph = 0, 4, 0.5
    fr.tilt_a, fr.tilt_b = tilts[0], tilts[4]
    fr.f_force, fr.finger, fr.scatter = 0.9, (0.1, 0.1), 1.0
    r.render(fr, out)
    print("  morph + finger + scatter pass OK")

    # air draw strokes
    draw = AirDrawMode()
    class FakeHand:  # minimal stand-in for Hand
        point = True; pinch = False; openness = 0.5; fx = 0.3; fy = 0.4
    draw.update(FakeHand, 0, 0.016)
    FakeHand.fx, FakeHand.fy = 0.7, 0.6
    draw.update(FakeHand, 0.1, 0.016)
    r.update_strokes(draw.pts, draw.n)
    fr = default_frame(tilts)
    fr.mvp = proj @ Mat.translate_z(-8.0)
    fr.stroke_count, fr.dim = draw.n, 0.45
    r.render(fr, out)
    print(f"  air draw OK ({draw.n} stroke points)")
    save("air_draw")

    # slides
    fr = default_frame(tilts)
    fr.slide_mode = True
    r.set_slide(SlideDeck(W, H).current)
    r.render(fr, out)
    print("  slides OK")

    # screenshot helper + dynamic text + OS modes (no-ops when not on Windows)
    shot = cap.screenshot(out)
    print("  screenshot OK:", os.path.basename(shot))
    os.remove(shot)
    t = lib.shapes[lib.index_of(TextShape)]
    t.set_text("HELLO|WORLD")
    p, c = lib.regenerate(lib.index_of(TextShape))
    r.upload_shape(lib.index_of(TextShape), p, c)
    print("  text rebuild OK:", p.shape)
    osc = OsControl()
    FakeHand.point = False
    for m in (AirMouseMode(osc), MediaMode(osc), ClickerMode(osc)):
        class H2:
            cx = cy = mx = my = 0.5; fx = fy = 0.5; openness = 0.9
            pinch = peace = point = thumb_up = False; label = "OPEN"
        m.update(None, 0, 0.016); m.update(H2, 0.1, 0.016)
    k = KioskMode(); k.enabled = True
    acts = [k.update(1.0, False) for _ in range(30)]
    ok &= "shape" in acts
    print("  control modes + kiosk OK, voice parse:", VoiceControl.parse("black hole"), VoiceControl.parse("next"))
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    HologramApp().run()
