"""
STARK HOLOGRAM - gesture controlled morphing particle objects
Saturn  ->  Arc Reactor  ->  Earth  ->  DNA Helix

Controls (hand tracking)
  One hand  : fist = zoom in / open = zoom out, hand position = rotate
  Two hands : distance apart = scale, tilt the line between hands = roll
  Pinch     : particles explode / swirl, release to reform
  Thumbs up : morph to the next object
  Peace sign: next color palette
  No hand   : slow auto rotation

Keyboard fallback: RIGHT/SPACE next, LEFT previous, 1-4 pick object,
                   P palette, ESC quit
"""
import os, math, time, threading, traceback
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import pygame
import moderngl

# ---------------- CONFIG ----------------
N_PARTICLES = 1_200_000     # per object. Lower to 500_000 for weak GPUs
WIDTH, HEIGHT = 1280, 720
SHOW_PREVIEW = True         # small webcam window with hand skeleton
CAMERA_INDEX = 0            # try 1 if the camera does not open
MORPH_TIME = 2.2            # seconds for a morph
FIST_RATIO = 1.1            # finger ratio when hand is a fist
OPEN_RATIO = 2.0            # finger ratio when hand is open
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")
# ----------------------------------------

TAU = 2 * math.pi

SHAPE_NAMES = ["SATURN", "ARC REACTOR", "EARTH", "DNA HELIX"]

# palette = (base, highlight, accent)
PALETTES = [
    ("STARK",    [(0.00, 0.35, 1.00), (0.75, 0.97, 1.00), (1.00, 0.55, 0.10)]),
    ("IRON MAN", [(0.85, 0.04, 0.02), (1.00, 0.82, 0.30), (1.00, 1.00, 0.90)]),
    ("ICE",      [(0.20, 0.45, 1.00), (0.95, 0.97, 1.00), (0.40, 0.90, 1.00)]),
    ("PLASMA",   [(0.50, 0.10, 1.00), (1.00, 0.50, 0.90), (0.20, 1.00, 0.80)]),
]

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
               (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),
               (18,19),(19,20),(0,17)]


# =====================================================
#                  HAND TRACKING
# =====================================================
def analyze_hand(P):
    """P: (21,2) normalized landmarks -> dict of gesture values."""
    d = lambda a, b: float(np.linalg.norm(P[a] - P[b]))
    palm = d(0, 9) + 1e-6

    ratio = np.mean([d(t, 0) for t in (8, 12, 16, 20)]) / palm
    openness = float(np.clip((ratio - FIST_RATIO) / (OPEN_RATIO - FIST_RATIO), 0, 1))
    pinch = d(4, 8) / palm < 0.35

    def ext(tip, pip):
        return d(tip, 0) > d(pip, 0) * 1.12

    idx, mid, rng_, pnk = ext(8, 6), ext(12, 10), ext(16, 14), ext(20, 18)
    thumb_ext = d(4, 17) > d(3, 17) * 1.1 and d(4, 5) / palm > 0.55
    thumb_up = (thumb_ext and not (idx or mid or rng_ or pnk)
                and P[4][1] < P[5][1] - 0.35 * palm)
    peace = idx and mid and (not rng_) and (not pnk)

    c = P[[0, 5, 9, 13, 17]].mean(axis=0)
    return dict(cx=float(c[0]), cy=float(c[1]), openness=openness, ratio=float(ratio),
                pinch=bool(pinch), thumb_up=bool(thumb_up), peace=bool(peace))


class HandTracker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.running = True
        self.hands = []
        self.frame = None

    def run(self):
        try:
            cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(CAMERA_INDEX)
            if not cap.isOpened():
                print("ERROR: camera could not be opened. Close other apps "
                      "using it, or change CAMERA_INDEX to 1.")
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            if not os.path.exists(MODEL_PATH):
                print("ERROR: model file not found at", MODEL_PATH)
                return

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            detector = vision.HandLandmarker.create_from_options(options)
            print("Hand tracker started OK")
            self._loop(cap, detector)
        except Exception as e:
            traceback.print_exc()
            print("HAND TRACKER CRASHED:", e)

    def _loop(self, cap, detector):
        t_start = time.time()
        last_ts = -1
        bad = 0
        while self.running:
            ok, frame = cap.read()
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
            if ts <= last_ts:
                ts = last_ts + 1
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
            for lm in (res.hand_landmarks or []):
                P = np.array([[p.x, p.y] for p in lm])
                hands.append(analyze_hand(P))
                if SHOW_PREVIEW:
                    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
                    for a, b in CONNECTIONS:
                        cv2.line(frame, pts[a], pts[b], (255, 200, 0), 2)
                    for pt in pts:
                        cv2.circle(frame, pt, 4, (0, 255, 120), -1)

            if SHOW_PREVIEW:
                txt = "no hand" if not hands else " | ".join(
                    f"r{hh['ratio']:.2f} o{hh['openness']:.2f}"
                    f"{' PINCH' if hh['pinch'] else ''}"
                    f"{' THUMB' if hh['thumb_up'] else ''}"
                    f"{' PEACE' if hh['peace'] else ''}" for hh in hands)
                cv2.putText(frame, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
                small = cv2.resize(frame, (480, 360))
            with self.lock:
                self.hands = hands
                if SHOW_PREVIEW:
                    self.frame = small
        cap.release()

    def get(self):
        with self.lock:
            return [dict(h) for h in self.hands]

    def get_frame(self):
        with self.lock:
            return self.frame


# =====================================================
#                 PARTICLE SHAPES
# =====================================================
def split_counts(n, fracs):
    counts = [int(n * f) for f in fracs[:-1]]
    counts.append(n - sum(counts))
    return counts


def part(xyz, w, tone, accent):
    """Returns (pos[n,4] = xyz + spin speed, col[n,2] = tone + accent)."""
    n = len(xyz)
    pos = np.empty((n, 4), "f4")
    pos[:, :3] = xyz
    pos[:, 3] = w
    col = np.empty((n, 2), "f4")
    col[:, 0] = tone
    col[:, 1] = accent
    return pos, col


def unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


# ---------- SATURN ----------
def shape_saturn(N, rng):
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
    rings = part(xyz, 0.6 / r ** 1.5, tone, acc)
    return [planet, rings]


# ---------- ARC REACTOR ----------
def shape_reactor(N, rng):
    c = split_counts(N, [0.18, 0.06, 0.16, 0.24, 0.08, 0.10, 0.08, 0.10])
    parts = []

    # 1 outer tube ring
    n = c[0]; a = rng.uniform(0, TAU, n); ph = rng.uniform(0, TAU, n)
    rr = 2.35 + 0.09 * np.cos(ph)
    xyz = np.stack([rr * np.cos(a), 0.09 * np.sin(ph), rr * np.sin(a)], 1)
    parts.append(part(xyz, 0.25, 0.6 + 0.3 * np.cos(ph), 0.0))

    # 2 tick marks (every 5th is long + accent colored)
    n = c[1]; k = rng.integers(0, 120, n); a = k * TAU / 120
    lng = (k % 5 == 0)
    r = np.where(lng, rng.uniform(2.5, 2.78, n), rng.uniform(2.5, 2.6, n))
    xyz = np.stack([r * np.cos(a), rng.normal(0, 0.01, n), r * np.sin(a)], 1)
    parts.append(part(xyz, -0.25, 0.7, lng.astype("f4")))

    # 3 segmented ring
    n = c[2]; k = rng.integers(0, 16, n)
    a = (k + rng.uniform(0.05, 0.75, n)) * TAU / 16
    r = rng.uniform(1.9, 2.1, n)
    xyz = np.stack([r * np.cos(a), rng.normal(0, 0.025, n), r * np.sin(a)], 1)
    parts.append(part(xyz, -0.55, 0.45 + 0.4 * (k % 2 == 0), 0.0))

    # 4 coil blocks
    n = c[3]; k = rng.integers(0, 10, n)
    a = (k + rng.uniform(0.12, 0.72, n)) * TAU / 10
    r = rng.uniform(1.0, 1.5, n)
    xyz = np.stack([r * np.cos(a), rng.uniform(-0.1, 0.1, n), r * np.sin(a)], 1)
    parts.append(part(xyz, 0.8, np.clip(1.0 - (r - 1.0) / 0.5 * 0.65, 0, 1), 0.0))

    # 5 inner thin ring
    n = c[4]; a = rng.uniform(0, TAU, n); r = rng.uniform(0.72, 0.84, n)
    xyz = np.stack([r * np.cos(a), rng.normal(0, 0.012, n), r * np.sin(a)], 1)
    parts.append(part(xyz, -1.2, 1.0, 0.0))

    # 6 core triangle
    n = c[5]; u = rng.random(n); v = rng.random(n)
    f = u + v > 1; u[f] = 1 - u[f]; v[f] = 1 - v[f]
    ang = np.radians([90, 210, 330])
    T = np.stack([0.55 * np.cos(ang), 0.55 * np.sin(ang)], 1)
    P2 = T[0] + u[:, None] * (T[1] - T[0]) + v[:, None] * (T[2] - T[0])
    xyz = np.stack([P2[:, 0], rng.normal(0, 0.02, n), P2[:, 1]], 1)
    parts.append(part(xyz, 0.0, 1.0, 0.0))

    # 7 core glow blob
    n = c[6]
    xyz = rng.normal(0, 1, (n, 3)) * np.array([0.22, 0.12, 0.22])
    parts.append(part(xyz, 0.0, 1.0, 0.0))

    # 8 spokes
    n = c[7]; k = rng.integers(0, 6, n)
    a = k * TAU / 6 + math.pi / 6 + rng.normal(0, 0.004, n)
    r = rng.uniform(1.5, 1.9, n)
    xyz = np.stack([r * np.cos(a), rng.normal(0, 0.012, n), r * np.sin(a)], 1)
    parts.append(part(xyz, 0.0, 0.6, 0.35))
    return parts


# ---------- EARTH ----------
def shape_earth(N, rng):
    H, W = 256, 512
    lat = np.linspace(-math.pi / 2, math.pi / 2, H)[:, None]
    lon = np.linspace(-math.pi, math.pi, W)[None, :]
    G = np.stack([np.cos(lat) * np.cos(lon),
                  np.sin(lat) + 0 * lon,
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
    land_grid = ((val + noise) > 0.2).reshape(H, W)

    def is_land(v):
        la = np.arcsin(np.clip(v[:, 1], -1, 1))
        lo = np.arctan2(v[:, 2], v[:, 0])
        i = np.round((la + math.pi / 2) / math.pi * (H - 1)).astype(int)
        j = np.round((lo + math.pi) / TAU * (W - 1)).astype(int)
        return land_grid[i, j]

    def sample_dirs(n, land_only=False, ocean_keep=0.18):
        out, got = [], 0
        while got < n:
            m = int((n - got) * 3) + 1000
            v = unit(rng.normal(size=(m, 3)))
            L = is_land(v)
            keep = L if land_only else (L | (rng.random(m) < ocean_keep))
            v = v[keep]
            out.append(v); got += len(v)
        return np.concatenate(out)[:n]

    c = split_counts(N, [0.62, 0.05, 0.08, 0.14, 0.07, 0.04])
    parts = []

    # surface
    v = sample_dirs(c[0])
    L = is_land(v)
    tone = np.where(L, 0.65 + 0.3 * rng.random(len(v)), 0.15 + 0.15 * rng.random(len(v)))
    parts.append(part(v * (1.6 + rng.normal(0, 0.004, (len(v), 1))), 0.12, tone, 0.0))

    # city lights (clustered)
    centers = sample_dirs(70, land_only=True)
    idx = rng.integers(0, len(centers), c[1])
    v = unit(centers[idx] + rng.normal(0, 0.035, (c[1], 3)))
    parts.append(part(v * 1.605, 0.12, 1.0, 1.0))

    # lat/lon grid
    n = c[2]; typ = rng.random(n) < 0.5
    lat_lines = np.radians(np.arange(-75, 76, 15))
    lon_lines = np.radians(np.arange(0, 360, 15))
    la = np.where(typ, rng.choice(lat_lines, n), rng.uniform(-math.pi / 2, math.pi / 2, n))
    lo = np.where(typ, rng.uniform(-math.pi, math.pi, n), rng.choice(lon_lines, n))
    xyz = 1.64 * np.stack([np.cos(la) * np.cos(lo), np.sin(la), np.cos(la) * np.sin(lo)], 1)
    parts.append(part(xyz, 0.12, 0.9, 0.0))

    # atmosphere shell
    n = c[3]
    v = unit(rng.normal(size=(n, 3)))
    rr = 1.68 + 0.3 * rng.random((n, 1)) ** 2
    parts.append(part(v * rr, 0.05, 0.1 + 0.2 * rng.random(n), 0.0))

    # orbit rings
    n = c[4]; n1 = n // 2
    a = rng.uniform(0, TAU, n)
    r = np.where(np.arange(n) < n1, 2.0, 2.3) + rng.normal(0, 0.006, n)
    xyz = np.stack([r * np.cos(a), rng.normal(0, 0.006, n), r * np.sin(a)], 1)
    parts.append(part(xyz, 0.0, 0.5, 0.0))

    # satellites
    n = c[5]
    sat_r = np.array([2.3, 2.3, 2.3, 2.3, 2.0, 2.0])
    sat_w = np.array([0.45, 0.45, 0.45, 0.45, -0.7, -0.7])
    sat_a = rng.uniform(0, TAU, 6)
    k = rng.integers(0, 6, n)
    ctr = np.stack([sat_r[k] * np.cos(sat_a[k]), np.zeros(n), sat_r[k] * np.sin(sat_a[k])], 1)
    xyz = ctr + rng.normal(0, 0.035, (n, 3))
    parts.append(part(xyz, sat_w[k], 1.0, 1.0))
    return parts


# ---------- DNA ----------
def shape_dna(N, rng):
    c = split_counts(N, [0.28, 0.28, 0.24, 0.08, 0.12])
    H, turns, R = 5.4, 3.0, 0.95
    k = TAU * turns / H
    W = 0.5
    parts = []

    def strand(n, phase, tone):
        y = rng.uniform(-H / 2, H / 2, n)
        th = y * k + phase
        xyz = np.stack([R * np.cos(th), y, R * np.sin(th)], 1) + rng.normal(0, 0.06, (n, 3))
        return part(xyz, W, tone, 0.0)

    parts.append(strand(c[0], 0.0, 0.95))
    parts.append(strand(c[1], math.pi, 0.5))

    M = 28
    def ends(kidx):
        y = -H / 2 + (kidx + 0.5) * H / M
        a = np.stack([R * np.cos(y * k), y, R * np.sin(y * k)], 1)
        b = np.stack([R * np.cos(y * k + math.pi), y, R * np.sin(y * k + math.pi)], 1)
        return a, b

    # rungs
    n = c[2]; kidx = rng.integers(0, M, n)
    A, B = ends(kidx)
    t = rng.random(n)
    xyz = A + (B - A) * t[:, None] + rng.normal(0, 0.012, (n, 3))
    parts.append(part(xyz, W, 0.95 - 0.45 * t, (kidx % 4 == 0) * 0.8))

    # nucleotide nodes
    n = c[3]; kidx = rng.integers(0, M, n)
    A, B = ends(kidx)
    side = rng.random(n) < 0.5
    ctr = np.where(side[:, None], A, B)
    xyz = ctr + rng.normal(0, 0.07, (n, 3))
    parts.append(part(xyz, W, 1.0, (kidx % 2 == 0).astype("f4")))

    # ambient dust
    n = c[4]
    r = 2.2 * np.sqrt(rng.random(n)); a = rng.uniform(0, TAU, n)
    xyz = np.stack([r * np.cos(a), rng.uniform(-H / 2 * 1.05, H / 2 * 1.05, n), r * np.sin(a)], 1)
    parts.append(part(xyz, 0.2, 0.15 + 0.2 * rng.random(n), 0.0))
    return parts


def generate_all(N):
    rng = np.random.default_rng(7)
    makers = [shape_saturn, shape_reactor, shape_earth, shape_dna]
    pos_list, col_list = [], []
    for name, fn in zip(SHAPE_NAMES, makers):
        print("  generating", name)
        parts = fn(N, rng)
        pos = np.concatenate([p[0] for p in parts])
        col = np.concatenate([p[1] for p in parts])
        assert len(pos) == N, (name, len(pos))
        perm = rng.permutation(N)       # random pairing between shapes
        pos_list.append(np.ascontiguousarray(pos[perm]))
        col_list.append(np.ascontiguousarray(col[perm]))
    seed = rng.random(N).astype("f4")
    return pos_list, col_list, seed


# =====================================================
#                     SHADERS
# =====================================================
VERT = """
#version 330
uniform mat4 mvp;
uniform mat3 tilt_a;
uniform mat3 tilt_b;
uniform float time;
uniform float morph;
uniform float scatter;
uniform float point_size;
in vec4 in_pa;
in vec2 in_ca;
in vec4 in_pb;
in vec2 in_cb;
in float in_seed;
out vec2 v_col;

float hash(float n){ return fract(sin(n * 127.1) * 43758.5453); }

vec3 place(vec4 p, mat3 tilt){
    float a = time * p.w;
    float c = cos(a);
    float s = sin(a);
    return tilt * vec3(p.x * c - p.z * s, p.y, p.x * s + p.z * c);
}

void main(){
    vec3 pa = place(in_pa, tilt_a);
    vec3 pb = place(in_pb, tilt_b);

    float t = clamp(morph * 1.7 - in_seed * 0.7, 0.0, 1.0);
    t = t * t * (3.0 - 2.0 * t);
    vec3 p = mix(pa, pb, t);

    vec3 d = vec3(hash(in_seed * 91.7), hash(in_seed * 13.3 + 1.0), hash(in_seed * 57.1 + 2.0)) - 0.5;
    p += d * sin(t * 3.14159265) * 3.5;          // burst while morphing

    if (scatter > 0.001) {                       // pinch -> explode + swirl
        p += d * 2.0 * scatter * (0.6 + 2.5 * in_seed);
        float s2 = sin(time * 2.0 + in_seed * 20.0) * 0.15 * scatter;
        p.x += s2;
        p.z -= s2;
    }
    gl_Position = mvp * vec4(p, 1.0);
    gl_PointSize = point_size;
    v_col = mix(in_ca, in_cb, t);
}
"""

FRAG = """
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


# =====================================================
#                       MATH
# =====================================================
def perspective(fov, aspect, near, far):
    f = 1 / np.tan(fov / 2)
    return np.array([[f / aspect, 0, 0, 0],
                     [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]], dtype="f4")

def rot_x(a): c, s = np.cos(a), np.sin(a); return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]], "f4")
def rot_y(a): c, s = np.cos(a), np.sin(a); return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]], "f4")
def rot_z(a): c, s = np.cos(a), np.sin(a); return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]], "f4")
def translate(z): m = np.eye(4, dtype="f4"); m[2, 3] = z; return m
def m3(m4): return m4[:3, :3].copy()

TILTS = [m3(rot_z(np.radians(27))),      # saturn
         m3(rot_x(np.radians(72))),      # reactor (faces the viewer)
         m3(rot_z(np.radians(23.4))),    # earth axial tilt
         m3(rot_z(np.radians(18)))]      # dna

def clamp01(x): return max(0.0, min(1.0, x))


def setu(prog, name, value):
    try:
        prog[name].value = value
    except KeyError:
        pass

def setm(prog, name, mat):
    try:
        prog[name].write(np.asarray(mat, "f4").T.astype("f4").tobytes())
    except KeyError:
        pass


# =====================================================
#                  HUD (rings + text)
# =====================================================
def build_hud_lines(aspect):
    A, B, S = [], [], []
    def seg(lst, x0, y0, x1, y1, a):
        lst.extend([x0, y0, a, x1, y1, a])

    n = 120
    for i in range(n):                                   # dashed outer circle
        if i % 3 != 2:
            a0, a1 = TAU * i / n, TAU * (i + 1) / n
            seg(A, .82*math.cos(a0), .82*math.sin(a0), .82*math.cos(a1), .82*math.sin(a1), .55)
    for i in range(72):                                  # tick marks
        a0 = TAU * i / 72
        r1 = .85 + (.05 if i % 6 == 0 else .025)
        seg(A, .85*math.cos(a0), .85*math.sin(a0), r1*math.cos(a0), r1*math.sin(a0), .7)

    for arc in range(3):                                 # three bright arcs
        start = arc * TAU / 3
        for i in range(40):
            a0 = start + (70 / 180 * math.pi) * i / 40
            a1 = start + (70 / 180 * math.pi) * (i + 1) / 40
            seg(B, .74*math.cos(a0), .74*math.sin(a0), .74*math.cos(a1), .74*math.sin(a1), .8)
    for i in range(180):                                 # faint inner circle
        a0, a1 = TAU * i / 180, TAU * (i + 1) / 180
        seg(B, .68*math.cos(a0), .68*math.sin(a0), .68*math.cos(a1), .68*math.sin(a1), .25)

    for sx in (-1, 1):                                   # corner brackets
        for sy in (-1, 1):
            cx, cy = sx * aspect * .96, sy * .94
            seg(S, cx, cy, cx - sx * .35, cy, .7)
            seg(S, cx, cy, cx, cy - sy * .16, .7)
    seg(S, -.03, 0, .03, 0, .6)                          # center cross
    seg(S, 0, -.03, 0, .03, .6)

    return [np.array(v, "f4") for v in (A, B, S)]


class Overlay:
    def __init__(self, ctx, w, h):
        self.w, self.h = w, h
        self.surf = pygame.Surface((w, h), pygame.SRCALPHA)
        self.font = pygame.font.SysFont("consolas", 18)
        self.big = pygame.font.SysFont("consolas", 30, bold=True)
        self.tex = ctx.texture((w, h), 4)
        self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.to_bytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring

    def update(self, color, name, status, fps, pal_name, legend):
        s = self.surf
        s.fill((0, 0, 0, 0))
        col = tuple(int(255 * clamp01(c)) for c in color)
        s.blit(self.font.render("// STARK HOLOGRAM INTERFACE", True, col), (30, 24))
        s.blit(self.big.render(name, True, col), (30, 48))
        s.blit(self.font.render(status, True, col), (30, 92))
        r = self.font.render(f"PALETTE {pal_name}   {fps:4.0f} FPS", True, col)
        s.blit(r, (self.w - r.get_width() - 30, 24))
        l = self.font.render(legend, True, col)
        s.blit(l, (30, self.h - 40))
        self.tex.write(self.to_bytes(s, "RGBA", True))


class Trigger:
    """Fires once when a gesture is held for `hold` seconds."""
    def __init__(self, hold=0.35, cooldown=1.2):
        self.hold, self.cooldown = hold, cooldown
        self.t = 0.0; self.cool = 0.0; self.latched = False

    def update(self, active, dt):
        self.cool = max(0.0, self.cool - dt)
        if active:
            self.t += dt
            if self.t >= self.hold and self.cool <= 0 and not self.latched:
                self.latched = True
                self.cool = self.cooldown
                return True
        else:
            self.t = 0.0
            self.latched = False
        return False


# =====================================================
#                       MAIN
# =====================================================
def main():
    tracker = HandTracker()
    tracker.start()

    print("Generating particles (a few seconds)...")
    pos_list, col_list, seed = generate_all(N_PARTICLES)

    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)
    pygame.display.set_mode((WIDTH, HEIGHT), pygame.OPENGL | pygame.DOUBLEBUF)
    pygame.display.set_caption("Stark Hologram - gesture controlled")

    ctx = moderngl.create_context()
    ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE

    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    pos_bufs = [ctx.buffer(p.tobytes()) for p in pos_list]
    col_bufs = [ctx.buffer(c.tobytes()) for c in col_list]
    seed_buf = ctx.buffer(seed.tobytes())
    del pos_list, col_list

    vaos = {}
    def get_vao(a, b):
        if (a, b) not in vaos:
            vaos[(a, b)] = ctx.vertex_array(prog, [
                (pos_bufs[a], "4f", "in_pa"), (col_bufs[a], "2f", "in_ca"),
                (pos_bufs[b], "4f", "in_pb"), (col_bufs[b], "2f", "in_cb"),
                (seed_buf, "1f", "in_seed")])
        return vaos[(a, b)]

    # HUD
    aspect = WIDTH / HEIGHT
    line_prog = ctx.program(vertex_shader=LINE_VERT, fragment_shader=LINE_FRAG)
    hud_vaos = [ctx.vertex_array(line_prog, [(ctx.buffer(arr.tobytes()), "3f", "in_v")])
                for arr in build_hud_lines(aspect)]
    hud_counts = [len(arr) // 3 for arr in build_hud_lines(aspect)]
    quad_prog = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=QUAD_FRAG)
    quad_vao = ctx.vertex_array(quad_prog, [(ctx.buffer(
        np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()), "2f", "in_pos")])
    overlay = Overlay(ctx, WIDTH, HEIGHT)
    overlay_timer = 0.0

    proj = perspective(np.radians(50), aspect, 0.1, 100)

    # state
    cur, nxt, pending, morph = 0, 0, None, 0.0
    pal_i = 0
    pal_cur = np.array(PALETTES[0][1], "f4")
    yaw = pitch = roll = 0.0
    t_yaw = t_pitch = t_roll = 0.0
    dist, scat = 8.0, 0.0
    status = "SEARCHING FOR HAND..."
    thumb_trig, peace_trig = Trigger(), Trigger()

    def request_shape(idx):
        nonlocal nxt, pending, morph
        idx %= len(SHAPE_NAMES)
        if nxt == cur and idx != cur:
            nxt, morph = idx, 0.0
        elif nxt != cur and idx != nxt:
            pending = idx

    clock, t0 = pygame.time.Clock(), time.time()
    running = True
    while running:
        dt = min(clock.tick(60) / 1000, 0.1)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key in (pygame.K_RIGHT, pygame.K_SPACE):
                    request_shape((nxt if nxt != cur else cur) + 1)
                elif e.key == pygame.K_LEFT:
                    request_shape((nxt if nxt != cur else cur) - 1)
                elif pygame.K_1 <= e.key <= pygame.K_4:
                    request_shape(e.key - pygame.K_1)
                elif e.key == pygame.K_p:
                    pal_i = (pal_i + 1) % len(PALETTES)

        # ---------- gestures ----------
        hands = tracker.get()
        k = 1 - math.exp(-dt * 6)
        pinch_any = any(h["pinch"] for h in hands)
        target_dist = dist
        t_roll = 0.0

        if len(hands) >= 2:
            hs = sorted(hands[:2], key=lambda h: h["cx"])
            mx = (hs[0]["cx"] + hs[1]["cx"]) / 2
            my = (hs[0]["cy"] + hs[1]["cy"]) / 2
            dx = (hs[1]["cx"] - hs[0]["cx"]) * 1.333
            dy = hs[1]["cy"] - hs[0]["cy"]
            d = math.hypot(dx, dy)
            target_dist = 11.0 - 7.8 * clamp01((d - 0.15) / 0.6)
            t_roll = -math.atan2(dy, dx)
            t_yaw, t_pitch = (mx - 0.5) * TAU, (my - 0.5) * 1.6
            status = f"TWO HANDS  SCALE {clamp01((d - 0.15) / 0.6) * 100:3.0f}%"
        elif len(hands) == 1:
            h = hands[0]
            t_yaw, t_pitch = (h["cx"] - 0.5) * TAU, (h["cy"] - 0.5) * 1.6
            target_dist = 3.4 + h["openness"] * 8.0
            status = f"ONE HAND  OPEN {h['openness'] * 100:3.0f}%"
        else:
            t_yaw += dt * 0.25
            status = "NO HAND - AUTO ROTATE"
        if pinch_any:
            status += "  [PINCH: EXPLODE]"

        if thumb_trig.update(any(h["thumb_up"] for h in hands), dt):
            request_shape((nxt if nxt != cur else cur) + 1)
        if peace_trig.update(any(h["peace"] for h in hands), dt):
            pal_i = (pal_i + 1) % len(PALETTES)

        yaw += (t_yaw - yaw) * k
        pitch += (t_pitch - pitch) * k
        roll += (t_roll - roll) * k
        dist += (target_dist - dist) * k
        scat += ((1.6 if pinch_any else 0.0) - scat) * (1 - math.exp(-dt * 4))

        # ---------- morph state ----------
        if nxt == cur and pending is not None:
            if pending != cur:
                nxt, morph = pending, 0.0
            pending = None
        if nxt != cur:
            morph += dt / MORPH_TIME
            if morph >= 1.0:
                cur, morph = nxt, 0.0

        pal_cur += (np.array(PALETTES[pal_i][1], "f4") - pal_cur) * (1 - math.exp(-dt * 4))

        # ---------- draw ----------
        model = rot_x(pitch) @ rot_y(yaw) @ rot_z(roll)
        mvp = proj @ translate(-dist) @ model
        tnow = time.time() - t0

        ctx.clear(0.0, 0.0, 0.015)

        # HUD rings
        line_prog["aspect"].value = aspect
        line_prog["color"].value = tuple(float(x) for x in pal_cur[1])
        line_prog["strength"].value = 0.35
        for vao_h, cnt, rot_h in zip(hud_vaos, hud_counts, (tnow * 0.08, -tnow * 0.12, 0.0)):
            line_prog["rot"].value = rot_h
            vao_h.render(moderngl.LINES, vertices=cnt)

        # particles
        setm(prog, "mvp", mvp)
        setm(prog, "tilt_a", TILTS[cur])
        setm(prog, "tilt_b", TILTS[nxt])
        setu(prog, "time", tnow)
        setu(prog, "morph", float(morph))
        setu(prog, "scatter", float(scat))
        setu(prog, "point_size", float(np.clip(5.5 / dist, 1.0, 3.0)))
        setu(prog, "alpha", float(np.clip(0.34 - 0.018 * dist, 0.12, 0.30)))
        setu(prog, "c_base", tuple(float(x) for x in pal_cur[0]))
        setu(prog, "c_hi", tuple(float(x) for x in pal_cur[1]))
        setu(prog, "c_acc", tuple(float(x) for x in pal_cur[2]))
        get_vao(cur, nxt).render(moderngl.POINTS)

        # text overlay
        overlay_timer -= dt
        if overlay_timer <= 0:
            overlay_timer = 0.1
            name = SHAPE_NAMES[nxt if nxt != cur else cur]
            if nxt != cur:
                name = f"{SHAPE_NAMES[cur]} > {SHAPE_NAMES[nxt]}"
            overlay.update(pal_cur[1], name, status, clock.get_fps(), PALETTES[pal_i][0],
                           "FIST/OPEN zoom | 2 HANDS scale+roll | PINCH explode | "
                           "THUMBS-UP next | PEACE color | KEYS: arrows 1-4 P")
        overlay.tex.use(0)
        quad_prog["tex"].value = 0
        quad_vao.render(moderngl.TRIANGLE_STRIP)

        pygame.display.flip()

        if SHOW_PREVIEW:
            f = tracker.get_frame()
            if f is not None:
                cv2.imshow("camera", f)
                cv2.waitKey(1)

    tracker.running = False
    pygame.quit()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
