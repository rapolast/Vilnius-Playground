@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
rem The folder this .bat is in: the install folder (repo in BeamNG.Earth\ beside it) or the repo itself.
set "HERE=%~dp0"
if "%HERE:~-1%"=="\" set "HERE=%HERE:~0,-1%"
if exist "%HERE%\BeamNG.Earth\server\earthd.py" (
  set "ROOT=%HERE%"
  set "REPO=%HERE%\BeamNG.Earth"
) else (
  set "REPO=%HERE%"
  for %%I in ("%HERE%\..") do set "ROOT=%%~fI"
)
set "BNE_VILNIUS_ROOT=%ROOT%"
set "BNE_VILNIUS_RUN_BAT=%HERE%\run_vilnius.bat"
set "PYTHON=%ROOT%\venv\Scripts\python.exe"

cd /d "%ROOT%"

:menu
cls
echo ============================================================================
echo   Vilnius for BeamNG.Earth - All-in-One Project Manager
echo ============================================================================
echo   Workspace: %ROOT%
echo.
echo   [1] Start BeamNG.Earth Server (Vilnius Live 2-Tier Streamer, Lean RAM)
echo   [2] Download / Update Vilnius 3D Buildings (Pastatai_3D - No API Key)
echo   [3] Selective LiDAR 1m DTM Downloader (Geoportal.lt - No API Key)
echo   [4] Offline LoD2 + Photomesh Batch Builder (Headless Blender Cycles)
echo   [5] Pre-warm Central Vilnius Cache (Instant ~7ms In-Game Loads)
echo   [6] First-Time Python Setup (Create venv + Install Dependencies)
echo   [7] Check Status ^& Prerequisites
echo   [8] Data ^& API Setup Instructions
echo   [9] Download Vilnius Tree Inventory (species, height - No API Key)
echo   [C] Download Vilnius Streets, Bus Lanes ^& Billboards (city GIS - No API Key)
echo   [I] Index 2022 Photomesh for the Whole City (textures fetched as you drive)
echo   [T] Open Tunnel Mouths ^& Road Passages Through 3D Buildings (e.g. Seimas tunnel)
echo   [W] Pre-build the Whole City into the Game Cache (Saved Areas, resumable)
echo   [F] Vilnius Car Mix for Traffic (Regitra vehicle register - No API Key)
echo   [Q] Quit
echo.
set "CHOICE="
set /p "CHOICE=Select an option: "
if /i "%CHOICE%"=="1" goto start_server
if /i "%CHOICE%"=="2" goto ingest_pastatai
if /i "%CHOICE%"=="3" goto lidar_dl
if /i "%CHOICE%"=="4" goto offline_builder
if /i "%CHOICE%"=="5" goto prewarm_cache
if /i "%CHOICE%"=="6" goto py_setup
if /i "%CHOICE%"=="7" goto check_status
if /i "%CHOICE%"=="8" goto data_guide
if /i "%CHOICE%"=="9" goto city_trees
if /i "%CHOICE%"=="C" goto city_streets
if /i "%CHOICE%"=="I" goto city_photomesh
if /i "%CHOICE%"=="T" goto passages
if /i "%CHOICE%"=="W" goto city_areas
if /i "%CHOICE%"=="F" goto city_fleet
if /i "%CHOICE%"=="Q" goto :eof
goto menu

:start_server
call "%HERE%\run_vilnius.bat"
goto menu

:ingest_pastatai
echo.
echo Ingesting existing Vilnius LoD2/LoD3 buildings from opencity.idvilnius.lt...
"%PYTHON%" "%REPO%\scripts\ingest_vilnius_pastatai.py"
echo.
pause
goto menu

:lidar_dl
call "%HERE%\download_lidar.bat"
goto menu

:offline_builder
call "%HERE%\vilnius_builder.bat"
goto menu

:city_fleet
echo.
echo Downloading Regitra's open vehicle register (a few hundred MB, kept 30 days) and counting
echo the cars registered in Vilnius by make...
"%PYTHON%" "%REPO%\tools_vilnius_fleet.py"
echo.
echo Needs the game's traffic setting "Smart vehicle selections" on. Check the game log for
echo "Vilnius car mix pool" to see which models were picked.
pause
goto menu

:city_trees
echo.
echo Downloading the Vilnius municipal tree inventory (gis.vplanas.lt, Zalias Vilnius)...
"%PYTHON%" "%REPO%\tools_vilnius_trees.py"
echo.
echo Restart the server to see the trees. Vegetation tiles rebuild once.
pause
goto menu

:city_streets
echo.
echo Downloading Vilnius street surfaces, bus lanes and billboards (gis.vplanas.lt)...
"%PYTHON%" "%REPO%\tools_vilnius_citystreets.py"
echo.
echo Restart the server to use them. Road tiles rebuild once.
pause
goto menu

:city_photomesh
echo.
echo Indexing Vilnius_mesh_2022 for the whole city (node pages only, a few minutes)...
echo Geometry and textures are then downloaded on demand while you drive (cache capped by BNE_I3S_CACHE_GB, default 40).
"%PYTHON%" "%REPO%\tools_vilnius_i3s.py" index --city
echo.
echo Restart the server to use it.
pause
goto menu

:passages
echo.
echo Finding road tunnels and covered roads under the Vilnius 3D buildings (from the cached road data)...
echo Drive near a tunnel once first: only areas the server has loaded are known.
set "REBAKE="
set /p "REBAKE=Also re-bake the static baked chunks they run through (Blender, a few minutes each)? [y/N]: "
if /i "%REBAKE%"=="y" (
  "%PYTHON%" "%REPO%\scripts\vilnius_passages.py" scan --rebake
) else (
  "%PYTHON%" "%REPO%\scripts\vilnius_passages.py" scan
)
echo.
echo Restart the server: streamed buildings over tunnel mouths are rebuilt with an arch cut through them.
pause
goto menu

:city_areas
echo.
echo Whole-city pre-build: the server's own Saved Areas ("world" mode) queued over built-up Vilnius.
echo Roads, terrain, buildings and props are built into the cache in the background while the game runs,
echo one step at a time (no extra RAM), resumed after restarts, and kept (pinned) in the cache.
echo.
"%PYTHON%" "%REPO%\scripts\vilnius_city_areas.py" plan
echo.
echo   [H] Headless FAST: queue if needed, then build it all now with the game CLOSED (every core, resumable)
echo   [Q] Queue it (stop the server first)   [S] Show progress   [R] Remove it   [B] Back
set "WCH="
set /p "WCH=Choice: "
if /i "%WCH%"=="Q" "%PYTHON%" "%REPO%\scripts\vilnius_city_areas.py" queue
if /i "%WCH%"=="S" "%PYTHON%" "%REPO%\scripts\vilnius_city_areas.py" status
if /i "%WCH%"=="R" "%PYTHON%" "%REPO%\scripts\vilnius_city_areas.py" remove
if /i "%WCH%"=="H" goto city_areas_fast
echo.
pause
goto menu

:city_areas_fast
echo.
echo Headless FAST whole-city pre-cache. Close BeamNG first. Uses most CPU cores and RAM (32 GB: 10 builders, ~15-20 GB).
echo Press Ctrl+C ONCE to stop (never close the window with X). Run again to resume; built tiles are kept.
echo The server quits by itself when every area is complete. Needs internet.
echo.
"%PYTHON%" "%REPO%\scripts\vilnius_city_areas.py" queue --if-missing
set "VILNIUS_PRECACHE_FAST=1"
rem 32 GB PC (2026-12-12): 10 road builders (full speed); delete the line = its own rule
set "VILNIUS_PRECACHE_POOL=10"
set "BNGE_MAX_RAM_GB=24"
call "%ROOT%\run_vilnius.bat"
set "VILNIUS_PRECACHE_FAST="
set "VILNIUS_PRECACHE_POOL="
set "BNGE_MAX_RAM_GB="
goto menu

:prewarm_cache
echo.
echo Pre-warming Central Vilnius facade textures ^& binary .npz caches (zero Blender)...
"%PYTHON%" "%REPO%\scripts\prewarm_vilnius_stream.py"
echo.
pause
goto menu

:py_setup
echo.
if not exist "%PYTHON%" (
  echo Creating Python virtual environment in %ROOT%\venv ...
  python -m venv "%ROOT%\venv"
)
echo Installing Vilnius Python requirements...
"%PYTHON%" -m pip install --upgrade pip
"%PYTHON%" -m pip install -r "%REPO%\requirements-vilnius.txt"
echo.
echo Setup complete!
pause
goto menu

:check_status
echo.
echo === Prerequisites ^& Data Status ===
if exist "%PYTHON%" (echo   [OK]      Python venv        : %PYTHON%) else (echo   [MISSING] Python venv        : Run option [5])
if exist "%ROOT%\tools\texconv.exe" (echo   [OK]      DirectXTex texconv : %ROOT%\tools\texconv.exe) else (echo   [MISSING] DirectXTex texconv : Download from github.com/microsoft/DirectXTex/releases into tools\)
if exist "%ROOT%\data\lithuania\pastatai_3d\metadata.json" (echo   [OK]      Pastatai_3D cache  : data\lithuania\pastatai_3d) else (echo   [MISSING] Pastatai_3D cache  : Run option [2])
if exist "%ROOT%\data\lithuania\i3s_vilnius\manifest.json" (echo   [OK]      Vilnius_mesh_2022  : data\lithuania\i3s_vilnius\manifest.json) else (echo   [MISSING] Vilnius_mesh_2022  : Run tools_vilnius_i3s.py to build manifest.json)
if exist "%ROOT%\data\lithuania\raw\LiDAR_lapai_URL.csv" (echo   [OK]      LiDAR manifest CSV : data\lithuania\raw\LiDAR_lapai_URL.csv) else (echo   [MISSING] LiDAR manifest CSV : Download Lidar_DR_LT sheet index from geoportal.lt)
if exist "%ROOT%\data\lithuania\terrarium\.done_sheets.txt" (
  for /f %%C in ('find /c /v "" ^< "%ROOT%\data\lithuania\terrarium\.done_sheets.txt"') do echo   [OK]      LiDAR DTM sheets   : %%C merged in data\lithuania\terrarium
) else (
  echo   [MISSING] LiDAR DTM sheets   : Run option [3]
)
echo.
pause
goto menu

:data_guide
echo.
echo === Data ^& API Sources (NO API KEYS REQUIRED) ===
echo.
echo 1. Vilnius 3D Buildings (Pastatai_3D - Existing Only):
echo    Public ArcGIS I3S SceneServer:
echo    https://opencity.idvilnius.lt/server/rest/services/Hosted/Pastatai_3D/SceneServer/layers/0
echo    -^> Run option [2] in this menu.
echo.
echo 2. Vilnius 2022 Photomesh (Vilnius_mesh_2022):
echo    Public ArcGIS I3S SceneServer:
echo    https://opencity.idvilnius.lt/server/rest/services/3D/Vilnius_mesh_2022/SceneServer/layers/0
echo    -^> Fetched automatically on-demand as you drive!
echo.
echo 3. Lithuania 1m LiDAR DTM (Geoportal.lt Lidar_DR_LT):
echo    https://www.geoportal.lt/ (Download Lidar_DR_LT M1:10000 URL CSV for Vilnius)
echo    Save as: data\lithuania\raw\LiDAR_lapai_URL.csv
echo    -^> Then run option [3] to selectively download sheets.
echo.
echo 4. Microsoft DirectXTex (texconv.exe - BC1_UNORM_SRGB DDS encoder):
echo    https://github.com/microsoft/DirectXTex/releases
echo    Place texconv.exe in: tools\texconv.exe
echo.
echo 5. Optional: Blender 3.2.2 (only needed for option [4] offline Cycles baking).
echo.
pause
goto menu
