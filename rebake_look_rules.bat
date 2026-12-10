@echo off
rem 2026-12-10 (round41, building looks): headless re-bake of every chunk with the per-building look rules
rem (scripts\vilnius_look_rules.py). Plain buildings (small simple houses, plain slabs, poorly photographed ones) leave
rem the photo chunks; the server draws them with generated windows, doors and roofs in the photo's own colour
rem (look_gen\*.json beside chunks_manifest.json). GAME CLOSED, hours (as the full bake). Ctrl+C once stops it;
rem a re-run starts over. Try one chunk first: rebake_look_rules.bat test 3_-2. To go back: run the same bake without --look-rules (the look_gen lists empty out).
set "ROOT=K:\SteamLibrary\steamapps\common\BeamNG.drive.earth"
set "PY=%ROOT%\venv\Scripts\python.exe"
set "CLI=%ROOT%\BeamNG.Earth\scripts\vilnius_batch_pipeline.py"
if /I "%~1"=="test" (
  "%PY%" "%CLI%" --upgrade-photomesh --upgrade-all --look-rules --chunk=%~2 --chunk-size=250 --force
) else (
  "%PY%" "%CLI%" --upgrade-photomesh --upgrade-all --look-rules --force
)
pause
