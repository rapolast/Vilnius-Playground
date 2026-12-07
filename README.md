# Vilnius Playground (BeamNG.Earth Fork)

This is a fork of **BeamNG.Earth** that adds Vilnius textures, 1m LiDAR terrain, specific Vilnius enhancements (Old Town cobblestones, Gedimino pr. smooth pavers, Baltasis tiltas footbridge, VVT bus/trolleybus traffic), streaming data from **Geoportal.lt** and **3d.vilnius.lt** (`opencity.idvilnius.lt`), and an ability to build.

---

## How to Install & Run (No AI Needed)

### 1. Prerequisites
- **BeamNG.drive** installed on your PC
- **Python 3.11+** ([python.org](https://www.python.org/downloads/)) — check *"Add Python to PATH"* during install
- **DirectXTex `texconv.exe`** — download from [github.com/microsoft/DirectXTex/releases](https://github.com/microsoft/DirectXTex/releases) and place `texconv.exe` in `tools/texconv.exe`
- *(Optional)* **Blender 3.2.2** — only needed if you want to run the offline static map builder (`[4]`)

### 2. Download This Repo
```bash
git clone -b vilnius-playground https://github.com/rapolast/Vilnius-Playground.git
```

### 3. First-Time Setup (Using `vilnius_manager.bat`)
Double-click **`vilnius_manager.bat`** and run these steps in order:
1. **`[5]` First-Time Python Setup** — creates the `venv` and installs all required Python packages.
2. **`[2]` Download Vilnius 3D Buildings** — fetches existing Vilnius LoD2/LoD3 buildings (`Pastatai_3D`, no API key required).
3. **`[3]` Selective LiDAR 1m DTM Downloader** *(optional, for 1m Vilnius elevation)*:
   - Download the `Lidar_DR_LT` M1:10000 sheet URL CSV for Vilnius from [geoportal.lt](https://www.geoportal.lt/) and save it as `data/lithuania/raw/LiDAR_lapai_URL.csv`.
   - Run `[3]` in `vilnius_manager.bat` and pick the Vilnius districts you want (or `ALL`).
4. **`[6]` Check Status & Prerequisites** — confirms everything is `[OK]`.

*(Note: Vilnius 2022 building facade textures stream automatically on-demand as you drive — no extra setup needed.)*

### 4. Play!
1. In **`vilnius_manager.bat`**, press **`[1]` Start BeamNG.Earth Server** (or run `run_vilnius.bat`).
2. Launch **BeamNG.drive**, load the **BeamNG.Earth** map, and spawn in Vilnius (e.g. `54.6858, 25.2877` Cathedral Square).
