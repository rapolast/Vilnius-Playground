@echo off
setlocal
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
set "BNE_LOCAL_DEM_DIR=%ROOT%\data\lithuania\terrarium"
set "BNE_LOD2_DIR=%ROOT%\data\lithuania\lod2"
rem Real-time 2-tier Vilnius streamer: Pastatai_3D LoD2/LoD3 + pure-Python photomesh facade projection (<500 MB RAM, zero Blender)
set "BNE_VILNIUS_STREAM=1"
set "BNE_PASTATAI_DIR=%ROOT%\data\lithuania\pastatai_3d"
set "BNE_FACADE_I3S_DIR=%ROOT%\data\lithuania\i3s_vilnius"
set "BNE_TEXCONV_EXE=%ROOT%\tools\texconv.exe"
rem Mapped trees: OSM natural=tree plus the Vilnius municipal tree inventory (vilnius_manager.bat [9]) at their real spots
set "BNE_NATURAL_TREES=on"
set "BNE_CITY_TREES=%ROOT%\data\lithuania\trees\vilnius_trees.npz"
rem Tree cells for all of Vilnius built to disk ahead of play, only while the game is loaded and parked or the server idles
rem (~480 cells, ~0.5 GB, once; the trees then load without waiting for their cells). Comment out to turn off.
set "BNE_VEG_WARM_BOX=54.57,25.02,54.83,25.48"
rem Road passages through the 3D buildings (tunnel mouths under the Seimas etc.): vilnius_manager.bat [T] builds the file
set "BNE_VILNIUS_PASSAGES=%ROOT%\data\lithuania\passages\vilnius_passages.json"
rem City street surfaces and bus lanes (gis.vplanas.lt): vilnius_manager.bat [C] downloads the file
set "BNE_VILNIUS_CITY_ROADS=%ROOT%\data\lithuania\city\vilnius_city_roads.json"
rem Offline static chunk mode (set to 1 and run vilnius_builder.bat option [5] to switch back to static Blender bakes)
set "BNE_VILNIUS_LOD2_STATIC=0"
set "BNE_GEN_GROUND=off"
set "BNE_ROADSIGNS=on"
set "BNE_DIRSIGNS=on"
set "BNE_REGIONAL_POLES=europe"
set "BNE_RAIL_XING=1"
set "BNE_CATENARY=1"
rem Smoother wide roads for hotlaps (2026-12-08): height-profile smoothing of motorway, trunk and primary roads, m (BeamNG.Earth default 40; 80 = smoother but flatter hills)
set "BNE_GRADE_MAJOR=60"
set "BNGE_CACHE_DIR=%ROOT%\cache"
set "BNE_REVISIT_MB=20000"
rem Server memory tier: Auto (by this PC's RAM). "lean" is the 8 GB profile: 2 processes, one road-tile builder.
rem set "BNGE_BUDGET=lean"
set "BNGEARTH_RESTARTABLE=1"
rem Experiment (2026-12-09): the road processes are replaced by fresh ones every 40 jobs on a 16 GB PC, about one every
rem 15 s while driving, each starting with empty road caches. Remove "rem" to replace them every 200 jobs (more RAM).
rem set "BNGE_TASKS_PER_CHILD=200"
set "PYTHON=%ROOT%\venv\Scripts\python.exe"
rem (vilnius_earthd.py runs earthd.py with the local trees fix, server\slotaging.py; set "VILNIUS_TREES_FIX=off" for earthd.py as it is)
set "EARTHD=%REPO%\server\vilnius_earthd.py"
rem The game's user folder (mods, temp): beamNG.drive.mods\current beside the install folder
for %%I in ("%ROOT%\..") do set "USER_DIR=%%~fI\beamNG.drive.mods\current"
set "BNE_BEAMNG_USER_DIR=%USER_DIR%"
rem The game's own folder (BeamNG.drive beside the install folder): the server makes the ground's detail textures and
rem the game's packed terrain textures from the game's files (without it the ground drew as the bare aerial photo and
rem the game packed textures itself mid-drive, 2026-12-09)
for %%I in ("%ROOT%\..") do set "GAME_DIR=%%~fI\BeamNG.drive"
if exist "%GAME_DIR%\content\assets\materials\terrain.zip" set "BNGEARTH_GAME_DIR=%GAME_DIR%"

cd /d "%REPO%"

echo Starting BeamNG.Earth server (Vilnius 1m DEM + ORT10LT + LOD2 enabled)...
echo   Local DEM : %BNE_LOCAL_DEM_DIR%
echo   Local LOD2: %BNE_LOD2_DIR%
echo   Cache dir : %BNGE_CACHE_DIR%
echo   User dir  : %USER_DIR%
echo.

rem Vilnius street surfaces, bus lanes and surveyed widths: each file fetched once, the first start without it (offline:
rem skipped, tried next start; with both files there this does nothing)
if not exist "%ROOT%\data\lithuania\city\vilnius_grpk_widths.json" goto fetch_city
if not exist "%ROOT%\data\lithuania\city\vilnius_ads.json" goto fetch_city
if not exist "%BNE_VILNIUS_CITY_ROADS%" goto fetch_city
goto city_ready
:fetch_city
echo Fetching Vilnius street data from the city GIS and Geoportal, one time only...
"%PYTHON%" "%REPO%\tools_vilnius_citystreets.py" --if-missing --timeout 30 --retries 1 --out "%ROOT%\data\lithuania\city"
echo.
:city_ready
rem The Vilnius billboard models and their catalog into the game mod (does nothing once there)
"%PYTHON%" "%REPO%\scripts\vilnius_sync_ads.py" --mod "%USER_DIR%\mods\unpacked\beamng_earth"

:loop
rem (the server's log is also kept in logs\server_<date-time>.log, the newest 12)
"%PYTHON%" "%REPO%\scripts\vilnius_run_logged.py" "%ROOT%\logs" "%PYTHON%" "%EARTHD%" ^
  --user-dir "%USER_DIR%" ^
  --cache-dir "%BNGE_CACHE_DIR%" ^
  --cache-cap 50 ^
  --deshadow off ^
  --near-visual detail ^
  --airports on ^
  --sea on ^
  --trees on ^
  --buildings on ^
  --gas-stations on %*

if errorlevel 85 if not errorlevel 86 (
  echo.
  echo Restarting world server as requested...
  echo.
  goto loop
)

echo.
echo The server has stopped.
pause
