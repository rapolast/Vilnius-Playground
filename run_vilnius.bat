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
set "BNE_VILNIUS_LOD2_STATIC=1"
set "BNE_GEN_GROUND=off"
set "BNE_ROADSIGNS=on"
set "BNE_DIRSIGNS=on"
set "BNE_REGIONAL_POLES=europe"
set "BNE_RAIL_XING=1"
set "BNE_CATENARY=1"
rem Real weather on the roads (2026-12-09): snow, ice and grip from the real weather at the car (Open-Meteo, hourly),
rem rain's wet roads, and the trees' leaf cycle (bare in winter). Live only: no road tile is rebuilt. Put "rem " before
rem BNE_WINTER for dry summer grip on hotlaps (BNE_WINTER=off keeps only wet roads).
rem 2026-12-09: left to the game now. Set here they overrode the in-game BeamNG.Earth Experimental switches
rem (Winter, Wet roads, Leaf cycle are on by default there). Remove "rem " to force them on again.
rem set "BNE_WINTER=on"
rem set "BNE_WET_ROADS=on"
rem set "BNE_LEAF_CYCLE=on"
rem After a server code change, show the last finished roads at once and rebuild them behind (upstream experiment,
rem 2 at a time). Not part of any key. Put "rem " in front if roads ever look mismatched.
set "BNE_STALE_REVISIT=on"
rem Smoother wide roads for hotlaps (2026-12-08): height-profile smoothing of motorway, trunk and primary roads, m (BeamNG.Earth default 40; 80 = smoother but flatter hills)
set "BNE_GRADE_MAJOR=60"
rem round_courtyard_ground (2026-12-16): mapped speed bumps / humps / tables (OSM traffic_calming, the "drive" shards) in
rem the road profile; re-keys road tiles. Put "rem " in front to undo.
set "BNE_CALMING=on"
rem round34 (2026-12-09): bridge-end ski-ramp fixes (deck ends, gap, ground at the deck); re-keys road tiles,
rem so all roads rebuild once at the next start. Put "rem " before the three lines to undo.
set "BNE_FAST_DECK_ENDS=on"
set "BNE_FAST_GAP=on"
set "BNE_FAST_DECK_GROUND=on"
set "BNGE_CACHE_DIR=%ROOT%\cache"
set "BNE_REVISIT_MB=50000"
rem Built roads, road plans and tree cells kept from one start to the next (2026-12-09). Lithuania's Mapterhorn elevation
rem archive (6-36-20) is not in BeamNG.Earth's bindings, so each start picked a new random key and built everything again.
rem This fixes the key. Remove the line once upstream binds 6-36-20 (log: "an endpoint session") or if far hills show seams.
set "BNE_MT_ENDPOINT=sc5fdaf851fe797a4d22a0382"
rem Server memory tier: Auto (by this PC's RAM). "lean" is the 8 GB profile: 2 processes, one road-tile builder.
rem set "BNGE_BUDGET=lean"
set "BNGEARTH_RESTARTABLE=1"
rem Experiment (2026-12-09): the road processes are replaced by fresh ones every 40 jobs on a 16 GB PC, about one every
rem 15 s while driving, each starting with empty road caches. Remove "rem" to replace them every 200 jobs (more RAM).
rem (2026-12-09: turned on at 200, fewer cold road processes; put "rem " back if memory runs out)
rem (2026-12-12 round50_ram_opt: 200 let a road process grow to 1.6-2.5 GB; 60 keeps them near 1 GB. 200 = old value)
set "BNGE_TASKS_PER_CHILD=60"
rem No second replacement while replaced road processes still finish (server over its limit): off = as before
set "BNGE_ROTATE_OVERLAP=on"
rem Server RAM & core balance (32 GB desktop): 16 GB cap + 3 server cores (6 server threads CPUs 6-11;
rem change BNGE_SERVER_CORES to 4 for 8 server threads / 4 game threads on 6c/12t CPUs).
rem (not for manager [H]: the headless pre-build runs with the game closed and may use the whole PC)
if not defined VILNIUS_PRECACHE_FAST set "BNGE_MAX_RAM_GB=16"
if not defined VILNIUS_PRECACHE_FAST set "BNGE_SERVER_CORES=3"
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
rem Vilnius trolleybus streets for the overhead wires (city GTFS from stops.lt; one time only, a few seconds)
"%PYTHON%" "%REPO%\tools_vilnius_trolley.py" --if-missing --timeout 30 --out "%ROOT%\data\lithuania\city"
rem RAM fixes (round50): props/ads textures as DDS, texture-less entries for unbaked chunk materials (set BNGE_RAM_TEXTURES=off to skip)
if /i not "%BNGE_RAM_TEXTURES%"=="off" "%PYTHON%" "%REPO%\scripts\vilnius_ram_textures.py" --mod "%USER_DIR%\mods\unpacked\beamng_earth"
rem The Vilnius billboard models and their catalog into the game mod (does nothing once there)
"%PYTHON%" "%REPO%\scripts\vilnius_sync_ads.py" --mod "%USER_DIR%\mods\unpacked\beamng_earth"
rem The Vilnius street furniture kit: OSM points from the local Geofabrik extract (one time only), then the models + catalog into the game mod
"%PYTHON%" "%REPO%\tools_vilnius_street_points.py" --if-missing
"%PYTHON%" "%REPO%\scripts\vilnius_sync_props.py" --mod "%USER_DIR%\mods\unpacked\beamng_earth"
rem The Vilnius KET street sign models and their catalog into the game mod (does nothing once there)
"%PYTHON%" "%REPO%\scripts\vilnius_sync_signs.py" --mod "%USER_DIR%\mods\unpacked\beamng_earth"
rem Vilnius patches still in place after an upstream update? Also keeps the update-proof hooks in the game mod (round 32)
"%PYTHON%" "%REPO%\scripts\vilnius_mod_check.py" --mod "%USER_DIR%\mods\unpacked\beamng_earth"

rem --season off = summer trees and ground photos all year (Vilnius parity, round 47); auto = the real date
:loop
rem (the server's log is also kept in logs\server_<date-time>.log, the newest 12)
"%PYTHON%" "%REPO%\scripts\vilnius_run_logged.py" "%ROOT%\logs" "%PYTHON%" "%EARTHD%" ^
  --user-dir "%USER_DIR%" ^
  --cache-dir "%BNGE_CACHE_DIR%" ^
  --cache-cap 80 ^
  --deshadow off ^
  --near-visual detail ^
  --airports on ^
  --sea on ^
  --season off ^
  --trees on ^
  --buildings on ^
  --workers 3 ^
  --road-processes 3 ^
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
