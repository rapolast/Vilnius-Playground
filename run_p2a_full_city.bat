@echo off
setlocal enabledelayedexpansion

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"

set "PY=%REPO_DIR%\venv\Scripts\python.exe"
if not exist "!PY!" set "PY=%REPO_DIR%\..\venv\Scripts\python.exe"
if not exist "!PY!" (
    echo [ERROR] Python venv not found at "!PY!"
    pause
    exit /b 1
)

set "LOG_DIR=%REPO_DIR%\tmp\logs"
if not exist "!LOG_DIR!" mkdir "!LOG_DIR!"
set "LOG_FILE=!LOG_DIR!\p2a_full_city.log"

echo ======================================================================== > "!LOG_FILE!"
echo P2-A Full-City Landmark & High-Rise Mesh Repair + QC (%DATE% %TIME%) >> "!LOG_FILE!"
echo ======================================================================== >> "!LOG_FILE!"

echo [1/2] Running full-city mesh repair (--all)...
"!PY!" "%REPO_DIR%\scripts\repair_p2a_landmark_meshes.py" --all >> "!LOG_FILE!" 2>&1
if errorlevel 1 (
    echo [FAILED] repair_p2a_landmark_meshes.py --all failed. See "!LOG_FILE!"
    pause
    exit /b 1
)

echo [2/2] Running full-city hard-fail QC (--full-city)...
"!PY!" "%REPO_DIR%\scripts\qc_landmark_meshes.py" --full-city >> "!LOG_FILE!" 2>&1
if errorlevel 1 (
    echo [FAILED] qc_landmark_meshes.py --full-city failed. See "!LOG_FILE!"
    pause
    exit /b 1
)

echo.
echo [SUCCESS] P2-A Full-City Repair & QC passed! Log: "!LOG_FILE!"
pause
exit /b 0
