# AirDesk: Touchless Gesture Control for Windows

Control your PC with hand gestures through a normal webcam. AirDesk tracks your hand in real time and turns gestures into desktop actions, with an on-screen hologram-style overlay. It grew out of a gesture-controlled Saturn particle hologram (`saturn.py`, `hologram.py`, `hologram_pro.py`).

## Features
- Real-time hand tracking with MediaPipe (`hand_landmarker.task`)
- Face detection (`blaze_face_short_range.tflite`)
- Custom gestures mapped to actions (`airdesk_gestures.json`)
- Adjustable settings (`airdesk_settings.json`)
- Air annotation / drawing over the screen
- Can be built into a standalone Windows `.exe`

## Tech
Python · OpenCV · MediaPipe · Tkinter · Pillow

## Run
```
pip install opencv-python mediapipe pillow numpy pyautogui
python airdesk.py
```
Use `camera_check.py` if your webcam isn't detected.

## Build a Windows app
Double-click `build_exe.bat`. It uses PyInstaller to create `dist/AirDesk/AirDesk.exe` and a desktop shortcut.

## Earlier experiments
| file | what it is |
|---|---|
| `saturn.py` | first version: Saturn particle system |
| `hologram.py` | gesture-controlled particle hologram |
| `hologram_pro.py` | upgraded hologram with more effects |

---
Made by Saad Anayat, Computer Engineering, COMSATS University Islamabad.
