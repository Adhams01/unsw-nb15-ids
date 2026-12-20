@echo off
REM ============================================================
REM  UNSW-NB15 intrusion detection - project launcher
REM  OWNER: Adham Sobhy (integration)
REM ============================================================
title UNSW-NB15 IDS - Team Masters
cd /d "%~dp0"
set LOKY_MAX_CPU_COUNT=4
REM Keep Python warnings visible so data or model problems are not hidden.

:menu
cls
echo ======================================================
echo    NETWORK INTRUSION DETECTION SYSTEM - TEAM MASTERS
echo    Dataset: UNSW-NB15 ^| Task: binary attack detection
echo ======================================================
echo.
echo    [1] Open the desktop app  (recommended)
echo        overview, run stages, live demo, charts, docs
echo.
echo    [2] Run FULL experiment  (console)
echo        5 models + voting + fusion + threshold tuning
echo        + multiclass. Trains on 175k, evaluates on 82k test
echo        output: results\ folder (metrics, charts, models)
echo.
echo    [3] Quick DEMO  (console)
echo        classify real flows with the trained committee
echo.
echo    [4] Error analysis
echo        misses / false alarms by attack family + vote bands
echo.
echo    [5] Report figures
echo        confusion matrix + PR curve for the 4-page report
echo.
echo    [6] Open results folder
echo.
echo    [7] Exit
echo.
echo ------------------------------------------------------
set /p choice="   Choose [1-7]: "

if "%choice%"=="1" goto gui
if "%choice%"=="2" goto full
if "%choice%"=="3" goto demo
if "%choice%"=="4" goto errors
if "%choice%"=="5" goto figs
if "%choice%"=="6" goto openres
if "%choice%"=="7" goto end
goto menu

:gui
python src\gui.py
if errorlevel 1 (
    echo.
    echo [!] The desktop app could not start. Check the Python dependencies.
    pause
)
goto menu

:full
echo.
echo [*] Running full experiment - this takes several minutes...
echo.
python src\pipeline.py
if errorlevel 1 (
    echo.
    echo [!] Python error - is Python installed and on PATH?
) else (
    echo.
    echo [OK] Done - check the results\ folder.
)
echo.
pause
goto menu

:demo
echo.
echo [*] Loading committee and classifying live flows...
echo.
python src\demo.py
if errorlevel 1 (
    echo.
    echo [!] Run the full experiment first ^(option 2^).
)
echo.
pause
goto menu

:errors
echo.
python src\errors.py
if errorlevel 1 (
    echo.
    echo [!] Error analysis failed - run the full experiment first ^(option 2^).
)
echo.
pause
goto menu

:figs
echo.
python src\make_report_figures.py
if errorlevel 1 (
    echo.
    echo [!] Report figures failed - run the full experiment first ^(option 2^).
)
echo.
pause
goto menu

:openres
if exist results (
    start "" "results"
) else (
    echo.
    echo [!] No results yet - run option 2 first.
    echo.
    pause
)
goto menu

:end
echo.
echo    Good luck with the viva - Team Masters.
echo.
exit /b 0
