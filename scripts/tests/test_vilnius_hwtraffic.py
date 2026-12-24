import json, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vilnius_hwtraffic as vh


def mkzip(p, ver='0.14.1'):
    with zipfile.ZipFile(p, 'w') as z:
        z.writestr(vh.MAIN_LUA, '-- main')
        z.writestr(vh.CONFIG_LUA, f"local M = {{}}\nM.VERSION = '{ver}'\n")


def setup(tmp):
    u = tmp / 'current'
    (u / 'mods' / 'repo').mkdir(parents=True)
    (u / 'mods' / 'unpacked').mkdir()
    (u / 'settings').mkdir()
    (u / 'settings' / 'settings.json').write_text(json.dumps({'trafficAmount': 5}))
    (u / 'settings' / 'beamngEarth.json').write_text(json.dumps({'adaptiveTraffic': True, 'nightLights': 'normal'}))
    return u


def test_missing_then_install_and_apply(tmp_path, monkeypatch):
    u = setup(tmp_path)
    monkeypatch.setattr(vh, 'backup_dir', lambda: tmp_path / 'bk')
    assert vh.status(u)['state'] == 'missing'
    z = tmp_path / 'dl.zip'; mkzip(z)
    vh.install(z, u)
    s = vh.status(u)
    assert s['state'] == 'ok' and s['copies'][0]['version'] == '0.14.1' and not s['preset_ok']
    vh.apply_preset(u)
    s = vh.status(u)
    assert s['preset_ok'], s['preset_diff']
    cfg = json.loads((u / 'settings' / 'hwTraffic' / 'config.json').read_text())
    assert cfg['version'] == '0.14.1' and cfg['preset'] == 'Custom' and cfg['v']['physicsCap'] == 6
    es = json.loads((u / 'settings' / 'beamngEarth.json').read_text())
    assert es['adaptiveTraffic'] is False and es['nightLights'] == 'normal'      # other keys kept
    gs = json.loads((u / 'settings' / 'settings.json').read_text())
    assert gs == {'trafficAmount': 5, 'trafficSimpleVehicles': True}
    assert (tmp_path / 'bk').is_dir()


def test_duplicates_detected_and_removed_on_install(tmp_path, monkeypatch):
    u = setup(tmp_path)
    monkeypatch.setattr(vh, 'backup_dir', lambda: tmp_path / 'bk')
    mkzip(u / 'mods' / 'repo' / 'hwtraffic_old.zip', '0.13.0')
    d = u / 'mods' / 'unpacked' / 'hwTraffic' / 'lua' / 'ge' / 'extensions' / 'hwTraffic'
    d.mkdir(parents=True); (d / 'main.lua').write_text('--'); (d / 'config.lua').write_text("M.VERSION = '0.12.0'")
    s = vh.status(u)
    assert s['state'] == 'duplicate' and len(s['copies']) == 2
    z = tmp_path / 'dl.zip'; mkzip(z)
    vh.install(z, u)
    s = vh.status(u)
    assert s['state'] == 'ok' and len(s['copies']) == 1


def test_merge_keeps_player_keys_and_version_mismatch_flagged(tmp_path, monkeypatch):
    u = setup(tmp_path)
    monkeypatch.setattr(vh, 'backup_dir', lambda: tmp_path / 'bk')
    (u / 'settings' / 'hwTraffic').mkdir()
    (u / 'settings' / 'hwTraffic' / 'config.json').write_text(json.dumps(
        {'version': '0.14.1', 'modEnabled': False, 'v': {'nearRange_m': 250}, 't': {'debugMode': True}}))
    mkzip(u / 'mods' / 'hwTraffic.zip', '0.14.2')
    vh.apply_preset(u)
    cfg = json.loads((u / 'settings' / 'hwTraffic' / 'config.json').read_text())
    assert cfg['modEnabled'] is False and cfg['v']['nearRange_m'] == 250 and cfg['t']['debugMode'] is True
    assert cfg['version'] == '0.14.2'
    assert vh.status(u)['preset_ok']


def test_inactive_copy_not_counted(tmp_path):
    u = setup(tmp_path)
    mkzip(u / 'mods' / 'hwTraffic.zip'); mkzip(u / 'mods' / 'repo' / 'x.zip')
    (u / 'mods' / 'db.json').write_text(json.dumps({'mods': {'x': {'fullpath': '/mods/repo/x.zip', 'active': False}}}))
    assert vh.status(u)['state'] == 'ok'
