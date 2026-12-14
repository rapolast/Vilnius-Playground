---
name: vilnius-offline-bake-pipeline
description: >-
  Maintains the offline headless Blender Cycles raycast-bake and resumable batch
  orchestrator (scripts/vilnius_batch_pipeline.py, vilnius_builder.bat) for static
  Vilnius LoD2/LoD3 .dae chunks. Use when modifying ingestion, Cycles baking, OpenCV
  inpainting, BC1_UNORM_SRGB / BC7_UNORM_SRGB conversion, zone activation, or
  switching between static and live-stream modes.
---

# Vilnius Offline Batch Bake Pipeline

Builds static 250 m (Old Town) and 500 m (outer city) `.dae` + `.color.dds` chunks using isolated headless Blender 3.2.2 (`OPTIX`) subprocesses safe for 16 GB system RAM.

## Key Scripts
- Batch orchestrator & CLI: `scripts/vilnius_batch_pipeline.py` (user wrapper: `vilnius_builder.bat`)
- `Pastatai_3D` ingestion: `scripts/ingest_vilnius_pastatai.py`
- District & Soviet panel classifier: `scripts/vilnius_classifier.py`
- Trim sheet generator: `scripts/generate_vilnius_trim_sheets.py`
- Blender geometry + UV prep: `scripts/process_vilnius_lod2.py`
- Headless Cycles bake: `scripts/bake_vilnius_lod2_textures.py`
- OpenCV postprocess + `texconv`: `scripts/postprocess_baked_atlas.py`

## Non-Negotiable Rules
1. **Existing Buildings Only:** Only ingest `Hosted/Pastatai_3D` (`Esamos situacijos pastatai`). Reject `Vizija_3D`, proposals, permits, `osta_statusas == "22"`, and `statybos_metai > 2026`.
2. **Landmark & Corrupt Z Fixes:**
   - Fall back to mesh `z_max - z_min` when `f_8` (`geom_height`) is `0.0` (preserves Cathedral `bld_323667` and Bell Tower `bld_245314`).
   - Clamp corrupt `z = 0.0` base vertices (`z < 10.0` or `z < z_max - f8_h - 3.0`, fixing Tilto g. `bld_347389`).
3. **16 GB RAM Subprocess Isolation:** Always run each chunk in a fresh `subprocess.run()` (`vilnius_builder.bat` defaults to `WORKERS=2` with `[W]` selector for `1–4` workers) so Blender memory is reclaimed by the OS between chunks. Track progress in `data/lithuania/build_state.json`.
4. **Lightweight Texture & Bake Settings:**
   - Split wall (`1.5 m`) and roof (`3.0 m`) raycast passes, `max_ray_distance = 8.0 m`, `(0,0,0,0)` alpha miss-mask.
   - `cv2.INPAINT_TELEA` (radius 8, 3 px dilation) + LAB dark-outlier check, S-curve + contrast `1.18` + saturation `1.20`, `>25%` missed-ray vanilla PBR fallback.
   - **Default lightweight format:** `BC1_UNORM_SRGB` (`dxgiFormat = 72`, 4 bpp, `.color.dds`, no alpha needed) with adaptive `--atlas-size` (`2048` for 250 m Old Town and photomesh-covered 500 m chunks, `1024` for sparse outer chunks). Optional `--dds-format BC7_UNORM_SRGB` and `--atlas-size 4096` remain available.

## Common Commands & Mode Switching
- Dry-run coverage check: `venv\Scripts\python.exe scripts/vilnius_batch_pipeline.py --dry-run`
- Activate zones for static mode: `venv\Scripts\python.exe scripts/vilnius_batch_pipeline.py --activate-zones old_town,snipiskes`
- Switch building mode (`live`, `static`, `hybrid`): `venv\Scripts\python.exe scripts/vilnius_batch_pipeline.py --set-mode hybrid` (or `[M]` in `vilnius_builder.bat`). Note: `.bat` files must use Windows CRLF (`\r\n`) line endings so `cmd.exe` labels work.

## Binary `.cdae` Compilation & Single-Chunk Recompile
- **Batch `.dae → .cdae` compiler:** `scripts/compile_vilnius_lod2_cdae.py` (`--canary` or `--all --workers 6`) compiles active `chunks_manifest.json` + `skyline/skyline_manifest.json` `.dae` meshes to native BeamNG TSShape v31 `.cdae` via `server/cdae.py` (`cdae.encode`, auto `v_cdae = 1 - v_dae` and `CCW → CW` winding), verifies exact bbox/tri-count/winding/material/UV parity, clears stale `temp/` `.cdae` caches, and moves source `.dae`s non-destructively to `_archive_vilnius_lod2_dae\`.
- **Single-chunk recompile (`< 1 s`):** `venv\Scripts\python.exe tools/recompile_vilnius_chunk.py <chunk_name>` recompiles any `.dae` from `_archive_vilnius_lod2_dae\` (or `vilnius_lod2\`) back to `vilnius_lod2/<chunk_name>.cdae`, clears its `temp/` cache, and runs full parity checks.
- **No orphaned PNGs:** Keep `0` `.png` files in `vilnius_lod2/textures/baked/` (all baked atlases ship as mipmapped `.dds`).
