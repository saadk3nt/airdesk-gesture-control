"""AirDesk camera check - finds out why the camera does not work.
Run:  python camera_check.py      (writes camera_report.txt next to this file)"""
import os, sys, time, threading, platform, subprocess

here = os.path.dirname(os.path.abspath(__file__))
lines = []


def say(s=""):
    print(s)
    lines.append(str(s))


say(f"Python {sys.version.split()[0]} on {platform.platform()}")
try:
    import cv2
    say(f"OpenCV {cv2.__version__}")
except Exception as e:
    say(f"OpenCV import FAILED: {e}")
    cv2 = None
try:
    import mediapipe as mp
    say(f"MediaPipe {mp.__version__}")
except Exception as e:
    say(f"MediaPipe import FAILED: {e}")

# ---- which program is using the webcam right now (Windows keeps a record) ----
say("\n== Apps using the camera right now ==")
try:
    import winreg
    base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base) as k:
        try:
            say(f"Camera access for apps: {winreg.QueryValueEx(k, 'Value')[0]}")
        except OSError:
            pass
    busy = []
    for sub in ("NonPackaged", ""):
        path = base + ("\\" + sub if sub else "")
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as k:
                if sub == "NonPackaged":
                    try:
                        say(f"Camera access for desktop apps: {winreg.QueryValueEx(k, 'Value')[0]}")
                    except OSError:
                        pass
                i = 0
                while True:
                    try:
                        name = winreg.EnumKey(k, i)
                    except OSError:
                        break
                    i += 1
                    try:
                        with winreg.OpenKey(k, name) as app:
                            start = winreg.QueryValueEx(app, "LastUsedTimeStart")[0]
                            stop = winreg.QueryValueEx(app, "LastUsedTimeStop")[0]
                            if start and stop == 0:
                                busy.append(name.replace("#", "\\"))
                    except OSError:
                        pass
        except OSError:
            pass
    if busy:
        for b in busy:
            say(f"  IN USE BY: {b}")
    else:
        say("  no app is holding the camera")
except Exception as e:
    say(f"  (could not read: {e})")

say("\n== Programs that often block the camera ==")
try:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, timeout=15).stdout.lower()
    found = []
    for name in ("python.exe", "pythonw.exe", "zoom", "teams", "windowscamera", "qemu-system", "emulator",
                 "obs64", "discord", "skype", "webex", "chrome.exe", "msedge.exe"):
        n = out.count(name)
        if n:
            found.append(f"{name} x{n}")
    say("  " + (", ".join(found) if found else "none found"))
except Exception as e:
    say(f"  (could not list: {e})")

# ---- try every camera with every Windows camera system ----
say("\n== Camera tests ==")


def try_open(idx, backend, mjpg):
    res = {}

    def work():
        t0 = time.time()
        cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
        res["opened"] = cap.isOpened()
        res["open_s"] = time.time() - t0
        if cap.isOpened():
            if mjpg:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            good, size, bright = 0, None, None
            t1 = time.time()
            for _ in range(15):
                ok, fr = cap.read()
                if ok and fr is not None:
                    good += 1
                    size = f"{fr.shape[1]}x{fr.shape[0]}"
                    bright = float(fr.mean())
            res["frames"] = good
            res["fps"] = good / max(time.time() - t1, 1e-3)
            res["size"], res["bright"] = size, bright
        cap.release()

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(12)
    if th.is_alive():
        return "HUNG (no answer after 12 s)"
    if not res.get("opened"):
        return f"cannot open ({res.get('open_s', 0):.1f} s)"
    if not res.get("frames"):
        return "opens but gives NO frames"
    b = res["bright"]
    note = "  <- picture is almost black (lens cover or privacy shutter?)" if b is not None and b < 8 else ""
    return f"OK  {res['frames']}/15 frames, {res['fps']:.0f} fps, {res['size']}, brightness {b:.0f}{note}"


if cv2 is not None:
    backends = [("DirectShow", getattr(cv2, "CAP_DSHOW", None)), ("Media Foundation", getattr(cv2, "CAP_MSMF", None)),
                ("Default", None)]
    for idx in range(3):
        for bname, be in backends:
            for mjpg in (False, True):
                r = try_open(idx, be, mjpg)
                say(f"  camera {idx + 1}  {bname:<16} {'MJPG' if mjpg else 'plain'}: {r}")
            if idx > 0 and "cannot open" in r:
                break

say("\n== AirDesk files ==")
for f in ("hand_landmarker.task", "blaze_face_short_range.tflite", "airdesk.py"):
    p = os.path.join(here, f)
    say(f"  {f}: {'found, %d KB' % (os.path.getsize(p) // 1024) if os.path.exists(p) else 'MISSING'}")

with open(os.path.join(here, "camera_report.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
say("\nSaved camera_report.txt - you can close this window.")
