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
set "LOG_FILE=!LOG_DIR!\p1b_full_city.log"

echo ======================================================================== > "!LOG_FILE!"
echo P1-B Vilnius District PBR Surfaces + KET Markings Full-City QC (%DATE% %TIME%) >> "!LOG_FILE!"
echo ======================================================================== >> "!LOG_FILE!"

echo [1/3] Generating district PBR DDS textures, transition strips, and KET atlas...
"!PY!" "%REPO_DIR%\scripts\build_vilnius_surfaces_dds.py" >> "!LOG_FILE!" 2>&1
if errorlevel 1 (
    echo [FAILED] build_vilnius_surfaces_dds.py failed. See "!LOG_FILE!"
    pause
    exit /b 1
)

echo [2/3] Running P1-B full-city surface & KET marking QC (--full-city)...
"!PY!" "%REPO_DIR%\scripts\qc_vilnius_surfaces.py" --full-city >> "!LOG_FILE!" 2>&1
if errorlevel 1 (
    echo [FAILED] qc_vilnius_surfaces.py --full-city failed. See "!LOG_FILE!"
    pause
    exit /b 1
)

echo [3/3] Running P3-B road driveability & zero-overlap QC...
"!PY!" "%REPO_DIR%\scripts\qc_road_driveability.py" >> "!LOG_FILE!" 2>&1
if errorlevel 1 (
    echo [FAILED] qc_road_driveability.py failed. See "!LOG_FILE!"
    pause
    exit /b 1
)

echo.
echo [SUCCESS] P1-B Full-City Surfaces & KET Markings QC passed! Log: "!LOG_FILE!"
pause
exit /b 0
