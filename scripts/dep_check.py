import os, re, json, shutil, datetime

dst = r'K:\SteamLibrary\steamapps\common\beamNG.drive.mods\current\mods\unpacked\beamng_earth'
src = r'K:\SteamLibrary\steamapps\common\BeamNG.drive.earth\BeamNG.Earth\mod\beamng_earth'
bak = r'K:\SteamLibrary\steamapps\common\BeamNG.drive.earth\BeamNG.Earth\_backup_before_claude_fixes\sync_2026_12_20'
srv = r'K:\SteamLibrary\steamapps\common\BeamNG.drive.earth\BeamNG.Earth\server'

# 1. JSON validity on all non-NDJSON files in live
json_errs = []
for r, ds, fs in os.walk(dst):
    for fn in fs:
        if not fn.lower().endswith('.json'):
            continue
        p = os.path.join(r, fn)
        rel = os.path.relpath(p, dst)
        if fn == 'items.level.json':
            continue  # NDJSON
        try:
            with open(p, 'r', encoding='utf-8-sig') as f:
                json.load(f)
        except Exception as e:
            json_errs.append((rel, str(e)[:80]))
print(f'JSON_ERRORS: {len(json_errs)}')
for rel, e in json_errs[:10]:
    print('  JSON_ERR:', rel, '->', e)

# 2. JS/Vue relative imports
import_re = re.compile(r"""(?:import|export)\s+(?:[^'"()]*?\s+from\s+)?['"](\.[^'"]+)['"]|import\s*\(\s*['"](\.[^'"]+)['"]\s*\)""")
bad_imports = []
for r, ds, fs in os.walk(os.path.join(dst, 'ui')):
    for fn in fs:
        if not fn.endswith(('.js', '.vue', '.mjs')):
            continue
        p = os.path.join(r, fn)
        with open(p, 'r', encoding='utf-8', errors='replace') as f:
            txt = f.read()
        for m in import_re.finditer(txt):
            spec = m.group(1) or m.group(2)
            base = os.path.normpath(os.path.join(r, spec))
            ok = any(os.path.isfile(base + ext) for ext in ('', '.js', '.vue', '.json', '/index.js'))
            if not ok:
                bad_imports.append((os.path.relpath(p, dst), spec))
print(f'BAD_UI_IMPORTS: {len(bad_imports)}')
for rel, spec in bad_imports[:10]:
    print('  BAD_IMPORT:', rel, '->', spec)

# 3. Lua require / extensions.load / package.loaded targeting beamngEarth
lua_re = re.compile(r"""(?:require|extensions\.load|package\.loaded\[)\s*[\(\[]?\s*['"](beamngEarth[/.][^'"]+)['"]""")
bad_lua = set()
for r, ds, fs in os.walk(os.path.join(dst, 'lua')):
    for fn in fs:
        if not fn.endswith('.lua'):
            continue
        p = os.path.join(r, fn)
        with open(p, 'r', encoding='utf-8', errors='replace') as f:
            txt = f.read()
        for m in lua_re.finditer(txt):
            mod = m.group(1).replace('/', '.').replace('.', os.sep) + '.lua'
            if not os.path.isfile(os.path.join(dst, 'lua', 'ge', 'extensions', mod)):
                bad_lua.add((os.path.relpath(p, dst), m.group(1)))
print(f'BAD_LUA_REFS: {len(bad_lua)}')
for rel, ref in sorted(bad_lua)[:12]:
    print('  BAD_LUA:', rel, '->', ref)

# 4. Input actions diff vs backup
old_act = os.path.join(bak, r'lua\ge\extensions\core\input\actions\beamngEarth.json')
new_act = os.path.join(dst, r'lua\ge\extensions\core\input\actions\beamngEarth.json')
with open(old_act, encoding='utf-8-sig') as f:
    oa = json.load(f)
with open(new_act, encoding='utf-8-sig') as f:
    na = json.load(f)
print(f'INPUT_ACTIONS: old={len(oa)} new={len(na)} removed={sorted(set(oa)-set(na))} added={sorted(set(na)-set(oa))}')

# 5. Material texture refs
tex_re = re.compile(r'"(/levels/beamng_earth/[^"]+\.(?:dds|png|jpg|webp|tga))"', re.I)
missing_tex = []
for rel in [r'levels\beamng_earth\art\terrains\main.materials.json', r'levels\beamng_earth\art\shapes\beamngEarth\buildings.materials.json']:
    p = os.path.join(dst, rel)
    with open(p, 'r', encoding='utf-8', errors='replace') as f:
        txt = f.read()
    for m in sorted(set(tex_re.findall(txt))):
        cand = os.path.join(dst, m.lstrip('/').replace('/', os.sep))
        if not os.path.isfile(cand):
            missing_tex.append((os.path.basename(rel), m))
print(f'MISSING_MAT_TEXTURES: {len(missing_tex)}')
for bn, m in missing_tex[:12]:
    print('  MISS_TEX:', bn, '->', m)

# 6. Binary assets in repo vs live (skip when live is a junction/symlink to repo)
if os.path.normcase(os.path.realpath(dst)) == os.path.normcase(os.path.realpath(src)):
    print('BINARY_ASSETS: skipped (live junction resolves directly to repo)')
else:
    bin_miss = []
    bin_diff = []
    bin_exts = {'.cdae', '.dds', '.png', '.webp', '.jpg', '.jpeg', '.dae', '.ter'}
    for r, ds, fs in os.walk(src):
        for fn in fs:
            if os.path.splitext(fn)[1].lower() not in bin_exts:
                continue
            sp = os.path.join(r, fn)
            rel = os.path.relpath(sp, src)
            dp = os.path.join(dst, rel)
            if not os.path.isfile(dp):
                bin_miss.append(rel)
            elif os.path.getsize(sp) != os.path.getsize(dp):
                bin_diff.append((rel, os.path.getsize(sp), os.path.getsize(dp)))
    print(f'BINARY_ASSETS: missing_in_live={len(bin_miss)} size_diff={len(bin_diff)}')
    for x in bin_miss[:8]:
        print('  BIN_MISS:', x)
    for rel, ss, ds_ in bin_diff[:8]:
        print(f'  BIN_DIFF: {rel} repo={ss}B live={ds_}B')

# 7. Server .py timestamps & luac availability
srv_times = [(os.path.getmtime(os.path.join(srv, f)), f) for f in os.listdir(srv) if f.endswith('.py')]
srv_times.sort(reverse=True)
print('SERVER_PY_NEWEST:', [(datetime.datetime.fromtimestamp(t).strftime('%m-%d %H:%M'), f) for t, f in srv_times[:6]])
print('LUAC_AVAILABLE:', shutil.which('luac'), shutil.which('luajit'))

# 8. Check key exported functions in earthSettingsStore.js backup vs new
old_st = os.path.join(bak, r'ui\ui-vue\mods\beamngEarth\earthSettingsStore.js')
new_st = os.path.join(dst, r'ui\ui-vue\mods\beamngEarth\earthSettingsStore.js')
exp_re = re.compile(r'export\s+(?:async\s+)?(?:function|const|let|var|class)\s+(\w+)')
with open(old_st, encoding='utf-8', errors='replace') as f:
    oe = set(exp_re.findall(f.read()))
with open(new_st, encoding='utf-8', errors='replace') as f:
    ne = set(exp_re.findall(f.read()))
print(f'SETTINGS_STORE_EXPORTS: removed={sorted(oe-ne)} added={sorted(ne-oe)}')
