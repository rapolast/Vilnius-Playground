# Canonical Agent Guardrails (Vilnius map project — Claude, Antigravity & Kilo Code)

## Safety, Single-Source-of-Truth Junction & GitHub Hygiene
- Inspect target files read-only and report findings before editing anything.
- **Single Source of Truth:** `live` (`K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth`) is an NTFS directory junction pointing directly to `repo` (`BeamNG.Earth/mod/beamng_earth/`). All edits in `repo` are live immediately — never create a second copy or sync script. Run `dep_check.py` after edits (JSON syntax, UI imports, Lua refs, material textures).
- **Junction Safety:** Never remove `live` with PowerShell `Remove-Item -Recurse`; to unlink, use `cmd /c rmdir "<LIVE>"`. Never click "Pack Mod" inside BeamNG UI on this mounted folder.
- **GitHub Hygiene:** Keep baked/binary assets (`.cdae`, `.dds`, `.dae`, `.ter`, `*.ter.depth.png`, `lt_signs/`, `lt_props/`, `lt_traffic_lights/`, `vilnius_lod2/textures/`, `_backup_*/`, `*.log`, `.venv/`, `__pycache__/`) untracked via `.gitignore`; verify `git status` before pushing.
- Do not delete source `.dae` meshes or original `.dds`/`.png` backups; archive originals to `_backup_before_claude_fixes\`.
- Do not edit `BeamNG.Earth/server/*.py` unless explicitly requested: changes bump `revisit.code_key()` and invalidate cached tiles.
- Treat `.cdae` as valid compiled shapes alongside `.dae` in all audits (do not flag `.cdae`-only entries as missing).

## Repo Layout (workspace root: `K:\SteamLibrary\steamapps\common\BeamNG.drive.earth`)
- All repo paths are under `BeamNG.Earth/`.
- Python backend & generators: `BeamNG.Earth/server/`, `BeamNG.Earth/tools/`
- Sync & QC scripts: `BeamNG.Earth/scripts/`
- Mod source (Lua, `.dae`, materials): `BeamNG.Earth/mod/beamng_earth/`
- LoD2 mesh archive: `BeamNG.Earth/_backup_before_claude_fixes/round54_p2a_mesh_gaps/vilnius_lod2/`
- Unpacked BeamNG mod target (`live`): `K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth`
- Project skills: `BeamNG.Earth/.agents/skills/` (and `BeamNG.Earth/.claude/skills/`)

## Context & Tool Discipline
- Use native `read`, `grep`, and `glob` tools; do not shell out to `grep`, `cat`, or `Get-ChildItem` via `bash`.
- `grep` first to locate symbols, then `read` bounded slices of `<= 150` lines per call; never dump whole Lua/Python files.
- No unfiltered recursive listings (`os.walk`, `Get-ChildItem -Recurse`) across the repo root; scope to explicit folders and cap shell stdout to `<= 50` lines.
- Bundle log triage and JSON inspection (`beamng.log`, `items.level.json`, prefab JSONs) into a single script call rather than separate shell/tool lookups per file.
- Do not spawn `new_task` subagents; execute all steps directly in the active session.

## Anti-Loop Rules (hard limits)
- **Max 4 tool calls per user turn.** If the answer is not found within 4 calls, stop immediately and report the exact `file:line` findings so far plus what is still unknown. Do not start a 5th call.
- Never try to reverse-engineer, decode or deserialize binary/custom formats (`.rss`, `.npz`, `.dae`, `.dds`, `.cdae`, cache blobs). Abort and say "hand off to Claude" with the file path.
- Internal reasoning (`<thought>`): **<= 3 terse bullets.** No self-debate, no re-checking a path or value already verified this session, no re-reading the same slice.
- Never emit a text-only status reply ("Let me check...", "I am analyzing..."): it ends the session loop. Every turn is either a tool call or the final answer.
- If the same tool call (same file, same pattern) would repeat, stop and answer with what you have.

## Editing Rules
- Use vectorized NumPy or indexed set/dict lookups in Python; avoid O(N^2) loops over vertices or tiles.
- Preserve CRLF line endings and existing `bne_lts_*` / `barn` lines when editing `trees.lua` or `main.materials.json`.
- After editing `.py` files, run `python -m py_compile` on every modified file before reporting completion.

## Local LLM Routing, Gemma MCP Limits & VRAM Lifecycle

| Path | Task Types | Rule |
| :--- | :--- | :--- |
| **Cloud Only** (`CLOUD_ONLY`) | LKS-94 / WGS84 / coordinate & matrix math, multi-file refactors (`>3` files), silent crashes with no stack trace, multi-module discovery | Handle directly on cloud model. **Do NOT load Gemma.** |
| **MCP Bridge** (`MCP_BRIDGE`) | Regex, `argparse`/dataclass/logging boilerplate, single-file read-only extraction (`analyze_file_with_gemma`), log triage (`beamng.log`, `prewarm_highways.log`, `road_builder.log`), flat list classification (`ask_local_gemma`) | Run `lms ps` / `lms load` if needed → call LM Studio MCP tool. |
| **Local QC SDK** (`LOCAL_SDK`) | Repeatable validation (`road_stats.json`, `signs_placed.json`, `info.json`, `items.level.json`) | Run via `orchestrator_ui.py` or `tools/qc_agent.py` with a deterministic gate (`json.loads` / `ast.parse`). Escalate to cloud only after 2 validation failures. |

### Local Gemma MCP Limits (`local-gemma` / `lm-studio-local`)
- **Never delegate to Gemma:**
  - Multi-module discovery (tracing code across files, "where is X used", architecture questions) — use `Grep` / `Glob` / bounded `Read`.
  - Writing standalone scripts, especially ones reading undocumented caches or binary formats (`.rss`, `.npz`, `.dae`, `.dds`).
  - Anything that edits files or whose answer you would act on without checking.
- **Tail & payload limits:** Use `tail_lines` for long logs (`beamng.log`, `prewarm_highways.log`). Keep `ask_local_gemma` payloads under ~20K tokens per call; split larger batch classifications into sequential chunks.
- **Sequential only:** Never issue parallel `local-gemma` tool calls in the same turn (LM Studio runs `Parallel = 1`).
- **Lead, not proof:** Gemma reads values well but miscounts — spot-check numbers with `Grep` or Python before acting. On `[local-gemma: empty reply` or `NOT FOUND`, fall back to `Grep` + bounded `Read`.

### VRAM Lifecycle (`lms` CLI — Single Host @ `http://127.0.0.1:1234/v1`)
- Never spawn duplicate LM Studio model instances (`:2`); always check `lms ps` before loading.
- Load on demand: `lms load gemma-4-26b-a4b-it --gpu max --context-length 65536 -y`
- **Eject before launching BeamNG.drive** (and before headless renders, ComfyUI, or `LiteRTAgentConfig`): `lms unload --all`
- Prefer `--idle-eject 300` (5 min) or explicit unload before BeamNG.drive rather than ejecting after every prompt.

### Telemetry (`POST /api/event` — Python only)
Do **not** emit PowerShell `Invoke-RestMethod` webhook calls from agent turns (saves tool-call slots; `orchestrator_ui.py` already captures local Gemma IO via `lms log stream`). From Python scripts (`qc_runner.py` / GUI launcher) only:
```python
from orchestrator_ui import report_event

report_event(
    source="qc_runner",
    path="LOCAL_SDK",       # KILO_CODE | MCP_BRIDGE | LOCAL_SDK | CLOUD_ONLY
    status="RUNNING",
    task="Validating road_stats.json for tile X12_Y04",
    reason="Deterministic JSON QC -> zero cloud cost",
    model="gemma-4-26b-a4b-it",
)
```
