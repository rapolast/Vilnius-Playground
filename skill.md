---
name: vilnius-beamng-buildings
description: Project handover overview and architecture for the Vilnius BeamNG.Earth setup (real-time 2-tier Pastatai_3D + photomesh streamer, offline LoD2 batch builder, selective LiDAR downloader, road surface differentiation, VVT traffic, and 50 GB cache).
---

# Vilnius BeamNG.Earth — Project Handover Guide

## Specialized Maintenance Skills (Read First)
Detailed runbooks, invariants, and verification commands live in `.agents/skills/vilnius-*/` (paths relative to the repo root):
1. `.agents/skills/vilnius-realtime-streamer/SKILL.md` — Non-blocking 2-tier `Pastatai_3D` + pure-Python `Vilnius_mesh_2022` streamer (`pastataibld.py`, `buildings.py`, `bldfaces.lua`, `vilniuslod2.lua`, `run_vilnius.bat`).
2. `.agents/skills/vilnius-offline-bake-pipeline/SKILL.md` — 16 GB-RAM-safe headless Blender Cycles batch builder (`scripts/vilnius_batch_pipeline.py`, `vilnius_builder.bat`, `BC1_UNORM_SRGB`, adaptive `2048`/`1024` atlases).
3. `.agents/skills/vilnius-road-surfaces/SKILL.md` — Road surface differentiation (`roads.py`, `surface.py`: `italy_sidewalk_tiles` for Gedimino pr. smooth pavers, `italy_cobblestone` for Old Town cobbles, `bne_sidewalk_brick` for bricks, drawn even with `ROADS_IN_GROUND=1`).
4. `.agents/skills/vilnius-mod-sync-and-guardrails/SKILL.md` — Never run `install.py`, always sync Lua to both repo and unpacked mod, keep `data/lithuania/{raw,terrarium,terrarium_parts}` strictly read-only, `download_lidar.bat`, `50 GB` cache, and VVT `LTBUS*` traffic zones.

## Current Active Setup
- **GitHub Fork:** `rapolast/Vilnius-Playground` (branch: `vilnius-playground`, synced to upstream **BeamNG.Earth v1.11.3-beta**).
- **All-in-one menu:** `vilnius_manager.bat` (launch server, headless whole-city pre-cache `[W] -> [H]`, download LiDAR/trees/streets, or run offline builder).
- **Launch game server:** `run_vilnius.bat` (`BNE_VILNIUS_STREAM=1`, `BNE_VILNIUS_LOD2_STATIC=1`, `BNGE_MAX_RAM_GB=16`, `BNGE_SERVER_CORES=3`, `--workers 3`, `--road-processes 3`, `--cache-cap 50`, `BNE_REVISIT_MB=20000`, `--deshadow off`, `--sea on` required for Neris/Vilnia river carving).
- **Headless fast whole-city pre-cache (`[W] -> [H]`):** `server/vilniusprecache.py` (outside `revisit.source_closure`, zero cache invalidation) sets fast mode synchronously before `Areas._pass()`, keeps the warm 10-worker pool alive across all 38 bands, absorbs `dem.Unpinned` on Lithuania's unpinned Mapterhorn archive, and raises `BNGE_MAX_RAM_GB=24` while BeamNG is closed.
- **Building data & binary `.cdae` chunks:** `1,087` active `Pastatai_3D` LoD2 chunks + skyline cells pre-compiled to native TSShape v31 `.cdae` via `scripts/compile_vilnius_lod2_cdae.py` (source `.dae`s non-destructively archived in `_archive_vilnius_lod2_dae\`; `0` orphaned PNGs in `textures/baked/`). Recompile any single chunk in `< 1 s` via `tools/recompile_vilnius_chunk.py <chunk_name>`.
- **Hand-built landmarks (`8` in `vilnius_lod2/landmarks_manifest.json`):** `cup_building`, `cup_garage`, `cup_site`, `baltasis_tiltas`, `baltasis_park_skate`, `baltasis_park_courts`, `cathedral_belltower`, `gediminas_hilltop` — all encoded in **absolute Vilnius grid metres `(X, Y, Z)`** (zero `(cx, cy)` subtraction).
- **Offline diagnostics & QC:** `tools/debug_junction_plot.py`, `tools/verify_vilnius_junction.py` (`--preset vilnius_suite`, `--corridor neris`, `--mapillary`), `scripts/vilnius_mod_check.py --strict --dry-run`.
- **LiDAR 1 m DTM:** `data/lithuania/terrarium/` + `terrarium_parts/` (`8,447` tiles scanned by builder). Run `download_lidar.bat` to selectively fetch remaining sheets or press **`C`** to convert local `.zip`/`.laz` files in `raw/`.
