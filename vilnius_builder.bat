@echo off
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\venv\Scripts\python.exe"
set "CLI=%ROOT%\scripts\vilnius_batch_pipeline.py"
set "WORKERS=2"

:menu
cls
echo ============================================================
echo   Vilnius LoD2 + Photomesh Builder (Workers: %WORKERS%)
echo ============================================================
echo.
echo   [1] Preview build plan (Dry Run)
echo   [2] Build Old Town + Snipiskes (fast starter, %WORKERS% workers)
echo   [3] Build Entire City (resumable - Ctrl+C anytime, %WORKERS% workers)
echo   [4] Retry failed chunks only (%WORKERS% workers)
echo   [5] Choose active zones for BeamNG (FPS / RAM control)
echo   [6] Re-bake a single chunk
echo   [7] Start Vilnius Server (run_vilnius.bat)
echo   [W] Set parallel workers (1=safe 16GB, 2=fast default, 3-4=max)
echo   [M] Choose building mode (Live / Static / Hybrid)
echo   [0] Exit
echo.
set "CHOICE="
set /p CHOICE="Pick an option (0-7, W, or M): "

if /i "%CHOICE%"=="1" goto dryrun
if /i "%CHOICE%"=="2" goto starter
if /i "%CHOICE%"=="3" goto allcity
if /i "%CHOICE%"=="4" goto retry
if /i "%CHOICE%"=="5" goto activate
if /i "%CHOICE%"=="6" goto single
if /i "%CHOICE%"=="7" goto server
if /i "%CHOICE%"=="W" goto setworkers
if /i "%CHOICE%"=="M" goto togglemode
if /i "%CHOICE%"=="0" exit /b 0
goto menu

:dryrun
echo.
"%PY%" "%CLI%" --dry-run
echo.
pause
goto menu

:starter
echo.
echo Building Old Town + Snipiskes (BC1_UNORM_SRGB, workers=%WORKERS%)...
echo Press Ctrl+C anytime to pause; re-run to resume.
echo.
"%PY%" "%CLI%" --zones old_town,snipiskes --workers %WORKERS%
echo.
pause
goto menu

:allcity
echo.
echo Building all discovered Vilnius zones (workers=%WORKERS%)...
echo Press Ctrl+C anytime to pause; re-run to resume.
echo.
"%PY%" "%CLI%" --zones all --workers %WORKERS%
echo.
pause
goto menu

:retry
echo.
"%PY%" "%CLI%" --retry-failed --workers %WORKERS%
echo.
pause
goto menu

:activate
echo.
echo Available zones: old_town, snipiskes, naujamiestis, uzupis_rasos,
echo   zverynas_zirmunai, aplinkkelis_west, aplinkkelis_north,
echo   aplinkkelis_east, aplinkkelis_south, all
echo.
set /p ZONES="Enter zones to load in BeamNG (default: old_town,snipiskes): "
if "%ZONES%"=="" set "ZONES=old_town,snipiskes"
"%PY%" "%CLI%" --activate-zones "%ZONES%"
echo.
pause
goto menu

:single
echo.
set /p CHUNK="Enter chunk coordinates (e.g. 2_-1): "
set /p CSIZE="Enter chunk size (250 for Old Town, 500 for outer city, default 250): "
if "%CSIZE%"=="" set "CSIZE=250"
if not "%CHUNK%"=="" "%PY%" "%CLI%" --chunk "%CHUNK%" --chunk-size %CSIZE% --force
echo.
pause
goto menu

:server
call "%ROOT%\run_vilnius.bat"
goto menu

:setworkers
echo.
set "NEW_W="
set /p NEW_W="Enter parallel Blender workers (1-4, current=%WORKERS%): "
if not "%NEW_W%"=="" set "WORKERS=%NEW_W%"
goto menu

:togglemode
echo.
echo Select building mode:
echo   [1] Live Stream   (streams everywhere, zero static chunks)
echo   [2] Static Baked  (loads active static zones only)
echo   [3] Hybrid        (Static active zones + Live Stream around them)
echo   [0] Cancel
echo.
set "MCHOICE="
set /p MCHOICE="Pick mode (0-3): "
if "%MCHOICE%"=="1" "%PY%" "%CLI%" --set-mode live
if "%MCHOICE%"=="2" "%PY%" "%CLI%" --set-mode static
if "%MCHOICE%"=="3" "%PY%" "%CLI%" --set-mode hybrid
echo.
pause
goto menu
