@echo off
setlocal
rem Vilnius launcher for BeamNG.Earth: starts scripts\vilnius_launcher.py (settings + server start).
rem   vilnius.bat            start the server with the saved settings
rem   vilnius.bat --check    can this PC reach the data download sites?
rem   vilnius.bat --show     every setting and what it does;  vilnius.bat --help  all options
rem Works from the repo folder or from the install folder above it. Needs none of the older .bat files.
set "VL_HERE=%~dp0"
if "%VL_HERE:~-1%"=="\" set "VL_HERE=%VL_HERE:~0,-1%"
if exist "%VL_HERE%\BeamNG.Earth\server\earthd.py" (
  set "VL_ROOT=%VL_HERE%"
  set "VL_REPO=%VL_HERE%\BeamNG.Earth"
) else (
  set "VL_REPO=%VL_HERE%"
  for %%I in ("%VL_HERE%\..") do set "VL_ROOT=%%~fI"
)
set "VL_PY=%VL_ROOT%\venv\Scripts\python.exe"
if exist "%VL_PY%" goto run
where py >nul 2>nul
if not errorlevel 1 (
  set "VL_PY=py"
  set "VL_PYARG=-3"
  goto run
)
where python >nul 2>nul
if not errorlevel 1 (
  set "VL_PY=python"
  goto run
)
echo Python was not found. Install Python 3.10 or newer from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH"), then double-click vilnius.bat again.
pause
exit /b 1
:run
"%VL_PY%" %VL_PYARG% "%VL_REPO%\scripts\vilnius_launcher.py" %*
set "VL_CODE=%errorlevel%"
if "%~1"=="" pause
if /i "%~1"=="--start" pause
if /i "%~1"=="--check" pause
exit /b %VL_CODE%
