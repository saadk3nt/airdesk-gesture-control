"""Runs AirDesk's real camera + hand-tracking code for 15 seconds and reports what happens.
Run:  python airdesk_check.py      (show your hand to the camera while it runs)"""
import io, os, sys, time, traceback, contextlib
from collections import Counter

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
sys.path.insert(0, here)
lines = []


def say(s=""):
    print(s)
    lines.append(str(s))


try:
    import airdesk as ad
    say("airdesk.py loaded")
    settings = ad.Settings.load()
    say(f"saved camera: {settings.camera_index + 1}   paused: {settings.paused}   HD: {settings.camera_hd}")
    settings.paused = False
    tr = ad.HandTracker(settings)
    tr.need_face = lambda: True
    tr.start()
    say("Show your hand to the camera now (open hand, point, peace sign)...")
    t0, last_status, labels, max_hands, last_seq = time.time(), None, Counter(), 0, 0
    first_frame = None
    frames = 0
    while time.time() - t0 < 15:
        st = tr.snapshot()
        if tr.status != last_status:
            last_status = tr.status
            say(f"  {time.time() - t0:5.1f}s  status: {tr.status}")
        if st.seq != last_seq and tr.status.startswith("camera OK"):     # real camera frames only
            frames += st.seq - last_seq if last_seq else 1
            last_seq = st.seq
            if first_frame is None:
                first_frame = time.time() - t0
            max_hands = max(max_hands, len(st.hands))
            for h in st.hands:
                labels[h.label] += 1
        time.sleep(0.03)
    tr.stop()
    tr.join(3)
    fps = frames / max(15 - (first_frame or 15), 0.1)
    say("")
    say(f"camera frames processed: {frames}  (~{fps:.0f} per second after start)")
    say(f"first frame after: {first_frame:.1f}s" if first_frame is not None else "NO frames at all")
    say(f"camera used: {getattr(tr, 'camera_used', 0) + 1}   brightness: {tr.brightness:.0f}   "
        f"power saver active at end: {tr.idle}")
    say(f"most hands seen at once: {max_hands}")
    say("gestures seen: " + (", ".join(f"{k} x{v}" for k, v in labels.most_common()) or "none"))
    if frames > 0 and max_hands > 0:
        say("\nRESULT: camera and hand tracking WORK.")
    elif frames > 0:
        say("\nRESULT: camera works, but no hand was detected (more light / hand 40-80 cm from the camera).")
    else:
        say("\nRESULT: AirDesk got no camera frames.")
except Exception:
    say("CRASH:\n" + traceback.format_exc())

with open(os.path.join(here, "airdesk_check_report.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("\nSaved airdesk_check_report.txt")
