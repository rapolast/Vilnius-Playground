@echo off
setlocal enabledelayedexpansion
rem Pre-warm Vilnius highways or whole city into cache\blocks\ (blockcache) + external HV powerline cells.
rem Run with BeamNG.drive CLOSED for maximum speed and RAM headroom.

set "HERE=%~dp0"
if "%HERE:~-1%"=="\" set "HERE=%HERE:~0,-1%"
if exist "%HERE%\BeamNG.Earth\scripts\prewarm_vilnius_highways.py" (
  set "ROOT=%HERE%"
  set "REPO=%HERE%\BeamNG.Earth"
) else (
  set "REPO=%HERE%"
  for %%I in ("%HERE%\..") do set "ROOT=%%~fI"
)

set "PYTHON=%ROOT%\venv\Scripts\python.exe"
set "SCRIPT=%REPO%\scripts\prewarm_vilnius_highways.py"
set "LOG_DIR=%ROOT%\logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "LOG_FILE=%LOG_DIR%\prewarm_highways.log"

rem If CLI arguments were passed, skip the interactive menu and forward them directly.
if not "%~1"=="" (
  set "EXTRA_ARGS=%*"
  goto run_now
)

:menu
cls
echo ============================================================================
echo  Vilnius Blockcache + Powerline Pre-Warmer
echo  Log: %LOG_FILE%
echo ============================================================================
echo.
echo   [1] All 8 Major Highways ^& Ring Roads   (543 blocks, ~2 min)
echo   [2] West ^& Ring Roads                   (Vakarinis, Savanoriu/A1, Ukmerges/A2, A3/Oslo)
echo   [3] Central ^& North Arterials           (Gelezinio Vilko, Ozo, Moletu/A14, Nemencines)
echo   [4] Custom Corridor(s)                  (pick from all 8 by name)
echo   [5] Whole Urban Vilnius (16 x 16 km)    (256 m grid matching follow.lua, ~3969 blocks)
echo   [6] Whole Vilnius Metro (24 x 24 km)    (256 m grid matching follow.lua, ~8836 blocks)
echo   [7] External HV Powerline Cells Only    (vilnius_lod2 + 10 km, ~25 s)
echo   [8] Road Geotiles (vilnius_lod2 + 5 km) (anchor-independent roads/bld/signs)
echo   [9] Far-Field Tiles (farfin L-1..L2)    (anchor-local far shapes + textures)
echo   [A] Full Vilnius_lod2 + 5 km Pre-Bake   (powerlines + roads + farfin + 256m blocks)
echo   [Q] Quit
echo.
set "CHOICE="
set /p "CHOICE=Select option [1-9, A, Q]: "
if /i "!CHOICE!"=="Q" exit /b 0
if "!CHOICE!"=="1" (
  set "MODE_ARGS=--mode highways --corridors all"
  goto ask_anchor
)
if "!CHOICE!"=="2" (
  set "MODE_ARGS=--mode highways --corridors vakarinis_aplinkkelis,savanoriu_a1,ukmerges_a2,a3_tukstantmecio_oslo"
  goto ask_anchor
)
if "!CHOICE!"=="3" (
  set "MODE_ARGS=--mode highways --corridors gelezinio_vilko,ozo_kareiviu,moletu_a14,nemencines_antakalnio"
  goto ask_anchor
)
if "!CHOICE!"=="4" (
  echo.
  echo Available corridors:
  echo   vakarinis_aplinkkelis, gelezinio_vilko, ozo_kareiviu, ukmerges_a2,
  echo   savanoriu_a1, moletu_a14, a3_tukstantmecio_oslo, nemencines_antakalnio
  echo.
  set "CUST="
  set /p "CUST=Enter comma-separated corridor name(s): "
  if "!CUST!"=="" goto menu
  set "MODE_ARGS=--mode highways --corridors !CUST!"
  goto ask_anchor
)
if "!CHOICE!"=="5" (
  set "MODE_ARGS=--mode city --radius-km 8 --stride 2"
  goto ask_anchor
)
if "!CHOICE!"=="6" (
  set "MODE_ARGS=--mode city --radius-km 12 --stride 2"
  goto ask_anchor
)
if "!CHOICE!"=="7" (
  set "EXTRA_ARGS=--mode powerlines"
  goto run_now
)
if "!CHOICE!"=="8" (
  set "EXTRA_ARGS=--mode roads"
  goto run_now
)
if "!CHOICE!"=="9" (
  set "MODE_ARGS=--mode farfin --levels -1,0,1,2"
  goto ask_anchor
)
if /i "!CHOICE!"=="A" (
  set "MODE_ARGS=--mode all-lod2 --stride 2"
  goto ask_anchor
)
goto menu

:ask_anchor
echo.
echo Anchor note: BeamNG.Earth keeps one 0.01-deg anchor for a 15 km radius (30 km diameter).
echo   Default 54.69:25.28 (Central Vilnius) covers all Vilnius highways.
echo   You can enter another spawn anchor (e.g. 54.74:25.35) or multiple comma-separated anchors.
set "ANCHORS="
set /p "ANCHORS=Anchor(s) [Enter for 54.69:25.28]: "
if "!ANCHORS!"=="" set "ANCHORS=54.69:25.28"
set "EXTRA_ARGS=!MODE_ARGS! --anchors !ANCHORS!"

:run_now
echo.
echo Running: "%PYTHON%" -u "%SCRIPT%" !EXTRA_ARGS! --log-file "%LOG_FILE%"
echo.
"%PYTHON%" -u "%SCRIPT%" !EXTRA_ARGS! --log-file "%LOG_FILE%"
set "RC=%ERRORLEVEL%"

if not "!RC!"=="0" (
  echo.
  echo [ERROR] Pre-warmer exited with code !RC!. See %LOG_FILE%
  pause
  exit /b !RC!
)

echo.
echo [OK] Pre-warming finished cleanly. Log saved to %LOG_FILE%
pause
exit /b 0
