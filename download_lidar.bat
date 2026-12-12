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
set "HELPER=%REPO%\scripts\select_lidar.py"
set "SCRIPT=%REPO%\tools_lt_lidar.py"

cd /d "%ROOT%"

:menu
cls
echo ============================================================================
echo   Vilnius Geoportal.lt LiDAR Selective Downloader (1m DTM - Terrarium WebP)
echo ============================================================================
echo.

"%PYTHON%" "%HELPER%" --list

echo.
echo Options:
echo   - Enter numbers separated by spaces (e.g. 1 3 5) or ranges (e.g. 1-4)
echo   - Or enter sheet IDs directly (e.g. 77/32 75/31)
echo   - Or type ALL to download all remaining sheets
echo   - Or type C to convert any already-downloaded local sheets in raw\
echo   - Or type Q to quit
echo.
set "PICK="
set /p "PICK=Your choice: "
if /i "%PICK%"=="" goto menu
if /i "%PICK%"=="Q" goto :eof

if /i "%PICK%"=="ALL" (
  echo.
  echo Downloading and converting ALL remaining LiDAR sheets...
  "%PYTHON%" "%SCRIPT%" --all
  echo.
  pause
  goto menu
)

if /i "%PICK%"=="C" (
  set "LOCAL_SHEETS="
  for /f "usebackq delims=" %%S in (`venv\Scripts\python.exe "%HELPER%" --resolve-local`) do set "LOCAL_SHEETS=%%S"
  echo.
  if "!LOCAL_SHEETS!"=="" (
    echo All already-downloaded local sheets in raw\ are already converted!
  ) else (
    echo Converting local unconverted sheets: !LOCAL_SHEETS!
    "%PYTHON%" "%SCRIPT%" --sheets !LOCAL_SHEETS!
  )
  echo.
  pause
  goto menu
)

set "SHEETS="
for /f "usebackq delims=" %%S in (`venv\Scripts\python.exe "%HELPER%" --resolve %PICK%`) do set "SHEETS=%%S"

if "%SHEETS%"=="" (
  echo.
  echo Invalid selection. Press any key to try again...
  pause >nul
  goto menu
)

echo.
echo Selected sheets: %SHEETS%
echo.
"%PYTHON%" "%SCRIPT%" --sheets %SHEETS%
echo.
pause
goto menu
