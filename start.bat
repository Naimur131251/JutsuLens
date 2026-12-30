@echo off
chcp 65001 >nul
cd /d "%~dp0"
title JutsuLens - Complete

echo JutsuLens - Complete Edition: All Spells
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Prothombar setup hocche - virtual environment banacchi...
    py -m venv .venv
    if errorlevel 1 (
        echo.
        echo ERROR: venv banano gelo na. Python install ache kina check koro.
        pause
        exit /b 1
    )
)

rem Library ache kina check - na thakle (ba age install fail hole) ekhn install hobe
".venv\Scripts\python.exe" -c "import mediapipe, cv2, vosk, sounddevice, pyvirtualcam" >nul 2>&1
if errorlevel 1 (
    echo Library install hocche - ektu somoy lagbe, internet lagbe...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo ERROR: Library install holo na.
        echo Tomar Python version dekhte terminal e lekho: py --version
        echo Screenshot ta Muse ke pathao, thik kore dibe.
        pause
        exit /b 1
    )
    echo Setup sesh!
    echo.
)

echo Camera khulche... webcam lagano rekho, OBS bondho rekho.
echo Bondho korte camera window te Q chapbe.
echo.
".venv\Scripts\python.exe" main.py
pause
