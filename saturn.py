import os, threading, time, traceback
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import pygame
import moderngl

# ---------------- CONFIG ----------------
N_PLANET = 500_000
N_RING   = 1_500_000      # lower these if your GPU struggles
WIDTH, HEIGHT = 1280, 720
SHOW_PREVIEW = True       # small webcam window with hand skeleton
CAMERA_INDEX = 0          # try 1 if the camera does not open
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")
# Openness calibration: ratio <= FIST_RATIO -> fist, >= OPEN_RATIO -> open hand
FIST_RATIO = 1.1
OPEN_RATIO = 2.0
# ----------------------------------------

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
               (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),
               (18,19),(19,20),(0,17)]


# ============ HAND TRACKING THREAD ============
class HandTracker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.running = True
        self.present = False
        self.openness = 1.0   # 0 = fist, 1 = open
        self.x, self.y = 0.5, 0.5
        self.pinch = False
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
                num_hands=1,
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
        bad_reads = 0
        while self.running:
            ok, frame = cap.read()
            if not ok:
                bad_reads += 1
                if bad_reads == 30:
                    print("WARNING: camera returns no frames.")
                time.sleep(0.01)
                continue
            bad_reads = 0

            frame = cv2.flip(frame, 1)  # mirror so it feels natural
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = int((time.time() - t_start) * 1000)
            if ts <= last_ts:          # timestamps must strictly increase
                ts = last_ts + 1
            last_ts = ts

            try:
                res = detector.detect_for_video(mp_img, ts)
            except Exception as e:
                traceback.print_exc()
                print("DETECT FAILED:", e)
                time.sleep(0.5)
                continue

            status = "no hand"
            if res.hand_landmarks:
                lm = res.hand_landmarks[0]
                P = np.array([[p.x, p.y] for p in lm])
                palm_size = np.linalg.norm(P[0] - P[9]) + 1e-6

                tips = [8, 12, 16, 20]
                ratio = np.mean([np.linalg.norm(P[t] - P[0]) for t in tips]) / palm_size
                openness = float(np.clip((ratio - FIST_RATIO) / (OPEN_RATIO - FIST_RATIO), 0, 1))
                pinch = bool(np.linalg.norm(P[4] - P[8]) / palm_size < 0.35)
                center = P[[0, 5, 9, 13, 17]].mean(axis=0)

                with self.lock:
                    self.present = True
                    self.openness = openness
                    self.x, self.y = float(center[0]), float(center[1])
                    self.pinch = pinch

                status = f"ratio {ratio:.2f} open {openness:.2f} pinch {pinch}"

                if SHOW_PREVIEW:
                    h, w = frame.shape[:2]
                    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
                    for a, b in CONNECTIONS:
                        cv2.line(frame, pts[a], pts[b], (255, 200, 0), 2)
                    for pt in pts:
                        cv2.circle(frame, pt, 4, (0, 255, 120), -1)
            else:
                with self.lock:
                    self.present = False
                    self.pinch = False

            if SHOW_PREVIEW:
                cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
                small = cv2.resize(frame, (480, 360))
                with self.lock:
                    self.frame = small
        cap.release()

    def get(self):
        with self.lock:
            return self.present, self.openness, self.x, self.y, self.pinch

    def get_frame(self):
        with self.lock:
            return self.frame


# ============ PARTICLE GENERATION ============
def make_particles():
    rng = np.random.default_rng(1)
    blue  = np.array([0.20, 0.45, 1.00])
    white = np.array([0.95, 0.97, 1.00])

    # --- planet body (slightly flattened sphere with latitude bands) ---
    v = rng.normal(size=(N_PLANET, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v *= rng.uniform(0.97, 1.0, size=(N_PLANET, 1))
    v[:, 1] *= 0.92
    band = 0.5 + 0.5 * np.sin(v[:, 1] * 16 + rng.normal(0, 0.25, N_PLANET))
    pc = blue[None] * (1 - band[:, None]) + white[None] * band[:, None]
    planet = np.hstack([v, np.zeros((N_PLANET, 1))])  # w=0 -> not orbiting

    # --- rings (with a gap like the Cassini Division) ---
    r = rng.uniform(1.35, 2.6, size=N_RING * 2)
    r = r[~((r > 1.95) & (r < 2.05))][:N_RING]
    n_ring = len(r)
    a = rng.uniform(0, 2 * np.pi, size=n_ring)
    ring = np.stack([r * np.cos(a),
                     rng.normal(0, 0.008, n_ring),
                     r * np.sin(a),
                     np.ones(n_ring)], axis=1)
    t = np.clip(0.5 + 0.5 * np.sin(r * 38) + rng.normal(0, 0.15, n_ring), 0, 1)
    rc = blue[None] * (1 - t[:, None]) + white[None] * t[:, None]

    pos = np.vstack([planet, ring]).astype("f4")
    col = np.vstack([pc, rc]).astype("f4")
    seed = rng.random(len(pos)).astype("f4")
    return pos, col, seed


# ============ SHADERS ============
VERT = """
#version 330
uniform mat4 mvp;
uniform float time;
uniform float scatter;
uniform float point_size;
in vec4 in_pos;     // xyz + w (1 = ring particle)
in vec3 in_col;
in float in_seed;
out vec3 v_col;

float hash(float n){ return fract(sin(n * 127.1) * 43758.5453); }

void main(){
    vec3 p = in_pos.xyz;
    if (in_pos.w > 0.5) {                    // rings orbit (inner faster)
        float r = length(p.xz);
        float ang = atan(p.z, p.x) + time * 0.35 / pow(r, 1.5);
        p.xz = r * vec2(cos(ang), sin(ang));
    }
    if (scatter > 0.001) {                   // pinch -> swirl outward
        vec3 d = vec3(hash(in_seed), hash(in_seed + 1.7), hash(in_seed + 3.1)) - 0.5;
        p += normalize(d) * scatter * (0.4 + 2.0 * in_seed);
        float s = sin(time * 2.0 + in_seed * 20.0) * 0.15 * scatter;
        p.x += s; p.z -= s;
    }
    gl_Position = mvp * vec4(p, 1.0);
    gl_PointSize = point_size;
    v_col = in_col;
}
"""
FRAG = """
#version 330
in vec3 v_col;
out vec4 frag;
void main(){ frag = vec4(v_col, 0.28); }   // additive blend -> glowing look
"""


# ============ MATH ============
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


# ============ MAIN ============
def main():
    tracker = HandTracker()
    tracker.start()

    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)
    pygame.display.set_mode((WIDTH, HEIGHT), pygame.OPENGL | pygame.DOUBLEBUF)
    pygame.display.set_caption("Saturn - gesture controlled")

    ctx = moderngl.create_context()
    ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE

    prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    pos, col, seed = make_particles()
    vao = ctx.vertex_array(prog, [
        (ctx.buffer(pos.tobytes()),  "4f", "in_pos"),
        (ctx.buffer(col.tobytes()),  "3f", "in_col"),
        (ctx.buffer(seed.tobytes()), "1f", "in_seed"),
    ])
    proj = perspective(np.radians(50), WIDTH / HEIGHT, 0.1, 100)
    tilt = rot_z(np.radians(27))

    yaw = pitch = 0.0
    t_yaw = t_pitch = 0.0
    dist, scat = 8.0, 0.0
    clock, t0 = pygame.time.Clock(), time.time()

    running = True
    while running:
        dt = clock.tick(60) / 1000
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False

        present, openness, hx, hy, pinch = tracker.get()
        k = 1 - np.exp(-dt * 6)   # smoothing factor

        if present:
            t_yaw = (hx - 0.5) * 2 * np.pi
            t_pitch = (hy - 0.5) * 1.6
            target_dist = 3.4 + openness * 8.0   # fist = close/big, open = far/small
        else:
            t_yaw += dt * 0.25
            target_dist = dist

        yaw += (t_yaw - yaw) * k
        pitch += (t_pitch - pitch) * k
        dist += (target_dist - dist) * k
        scat += ((1.6 if pinch else 0.0) - scat) * (1 - np.exp(-dt * 4))

        model = rot_x(pitch) @ rot_y(yaw) @ tilt
        mvp = proj @ translate(-dist) @ model

        prog["mvp"].write(mvp.T.astype("f4").tobytes())
        prog["time"].value = time.time() - t0
        prog["scatter"].value = float(scat)
        prog["point_size"].value = 1.5

        ctx.clear(0.0, 0.0, 0.02)
        vao.render(moderngl.POINTS)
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
