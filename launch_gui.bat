@echo off
REM Double-click entry point for the desktop app.
REM OWNER: Adham Sobhy (integration)
title UNSW-NB15 IDS - Desktop App
cd /d "%~dp0"
set LOKY_MAX_CPU_COUNT=4
REM Keep Python warnings visible for diagnosis.
python code\gui.py
if errorlevel 1 (
    echo.
    echo [!] Could not start the app.
    echo     Install dependencies with: pip install -r code\requirements.txt
    echo.
    pause
)
