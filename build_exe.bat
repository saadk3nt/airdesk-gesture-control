@echo off
rem ======================================================================
rem  AirDesk - build a real Windows app (AirDesk.exe) + desktop shortcut
rem  Double-click this file. Takes 2-5 minutes the first time.
rem ======================================================================
setlocal
cd /d "%~dp0"
title Building AirDesk.exe

echo.
echo  [1/4] Installing PyInstaller (one time)...
python -m pip install --upgrade pyinstaller >nul
if errorlevel 1 (
    echo  Could not install PyInstaller. Check your internet connection.
    pause
    exit /b 1
)

echo  [2/4] Building AirDesk.exe (this is the slow part)...
python -m PyInstaller --noconfirm --clean --windowed --name AirDesk --icon airdesk.ico ^
    --collect-all mediapipe --hidden-import tkinter.font --hidden-import PIL._tkinter_finder ^
    --hidden-import PIL.ImageTk airdesk.py
if errorlevel 1 (
    echo  Build failed - scroll up to see the error, or send it to Claude.
    pause
    exit /b 1
)

echo  [3/4] Copying the hand-tracking models and your settings...
copy /y hand_landmarker.task dist\AirDesk\ >nul
copy /y blaze_face_short_range.tflite dist\AirDesk\ >nul
if exist airdesk_settings.json copy /y airdesk_settings.json dist\AirDesk\ >nul
if exist airdesk_gestures.json copy /y airdesk_gestures.json dist\AirDesk\ >nul
if exist airdesk_data xcopy /e /i /y /q airdesk_data dist\AirDesk\airdesk_data >nul

echo  [4/4] Creating a desktop shortcut...
powershell -NoProfile -Command ^
  "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\AirDesk.lnk');" ^
  "$s.TargetPath='%~dp0dist\AirDesk\AirDesk.exe';$s.WorkingDirectory='%~dp0dist\AirDesk';" ^
  "$s.IconLocation='%~dp0dist\AirDesk\AirDesk.exe';$s.Description='AirDesk - touchless desktop';$s.Save()"

echo.
echo  Done!  AirDesk is on your desktop.
echo  The app itself is in:  %~dp0dist\AirDesk\AirDesk.exe
echo  (Keep the whole dist\AirDesk folder together - the .exe needs the files next to it.)
echo.
pause
