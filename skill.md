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
- **GitHub Fork:** `rapolast/Vilnius-Playground` (default branch: `vilnius-playground`).
- **All-in-one menu:** `vilnius_manager.bat` (launch server, pre-warm cache, download LiDAR, or run offline builder).
- **Launch game server:** `run_vilnius.bat` (`BNE_VILNIUS_STREAM=1`, `BNE_VILNIUS_LOD2_STATIC=0`, `--cache-cap 50`, `BNE_REVISIT_MB=20000`, `--deshadow off`).
- **Pre-warm Central Vilnius cache:** `scripts/prewarm_vilnius_stream.py` (`--workers 4`).
- **Building data:** `data/lithuania/pastatai_3d/` (7,920 existing LoD2/LoD3 buildings, zero `Vizija_3D`/under-construction, with lazy `.obj.npz` binary sidecars) + `data/lithuania/i3s_vilnius/manifest.json` (9,819 `Vilnius_mesh_2022` `L-1` nodes fetched on-demand).
- **Building modes (`vilnius_builder.bat` `[M]`):** Supports `live` (`BNE_VILNIUS_STREAM=1`, `BNE_VILNIUS_LOD2_STATIC=0`, `stream_mode: true`), `static` (`0`/`1`/`false`), and `hybrid` (`1`/`1`/`false` — static active zones + live stream around them, with `pastataibld.is_static_tile()` preventing OSM fallback z-fighting).
- **LiDAR 1 m DTM:** `data/lithuania/terrarium/` + `terrarium_parts/` (`8,447` tiles scanned by builder). Run `download_lidar.bat` to selectively fetch remaining sheets or press **`C`** to convert local `.zip`/`.laz` files in `raw/`.
