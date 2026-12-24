-- luajit mod/tests/test_vilnius_fog.lua
-- The Time & Weather menu's fog sliders with the weather Off and a fixed view distance (2026-12-23): the player's fog
-- stays as set instead of going back to the view distance's fog (or to the menu's maximum with a low fog height), and
-- vilniuslook.lua saves and restores it, never the fog the view distance wrote.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
local S = dofile(dir .. '/stubs.lua')
local check, near = T.check, T.near

local W, L
local env, GROUND = { fog = 4e-5, fogH = 1000 }, 162
local function hook(ch) if W then W.onEnvironmentChanged(ch) end end
local function nop() end
core_environment = {
  getFogDensity = function() return env.fog, {} end,
  setFogDensity = function(v) hook({ fogDensity = v }); env.fog = v end,
  getFogAtmosphereHeight = function() return env.fogH end,
  setFogAtmosphereHeight = function(v) env.fogH = v end,      -- (no hook, as in environment.lua)
  getCloudCover = function() return env.cover or 0.5 end, setCloudCover = nop,
  getWindSpeed = function() return 0 end, setWindSpeed = nop,
  getGravity = function() return -9.81 end, setGravity = nop,
}
-- the menu: setState fires one hook with its table, then applies the values without hooks
local function menu(st)
  hook(st)
  if st.fogDensity then env.fog = st.fogDensity / 1000 end
  if st.fogAtmosphereHeight then env.fogH = st.fogAtmosphereHeight end
end
local veh = {}
function veh:getPosition() return vec3(0, 0, GROUND) end
function veh:getID() return 1 end
function veh:queueLuaCommand() end
function getPlayerVehicle() return veh end
function castRayStatic(from) return from.z - GROUND end
function getAllVehicles() return {} end
function getObjectByID() return nil end
local camZ = GROUND + 10
core_camera = { getPositionXYZ = function() return 0, 0, camZ end, getPosition = function() return vec3(0, 0, camZ) end }
local mapOn = false
beamngEarth_map3d = { isActive = function() return mapOn end }
local settings = { viewDistanceMode = 'fixed', viewDistanceKm = 4, weatherMode = 'manual' }
beamngEarth_settings = { get = function(k) return settings[k] end, set = function(k, v) settings[k] = v end }
beamngEarth_sky = { setRealUtcOffset = nop, setCloudFollow = nop, setCloudAboveKm = nop }
getCurrentLevelIdentifier = function() return 'beamng_earth' end
S.newObject('TimeOfDay'):registerObject('tod')

local files = {}
FS = { fileExists = function(_, p) return files[p] ~= nil end }
readFile = function(p) return files[p] end
writeFile = function(p, s) files[p] = s; return true end
local docs = {}                              -- (JSON stands in as a key to the table)
jsonEncode = function(t) docs[#docs + 1] = t; return tostring(#docs) end
jsonDecode = function(s) return docs[tonumber(s)] end

W = require('beamngEarth/weather')
beamngEarth_weather = W
W.VIEW_FOG_DEPTH = 2
W.setMode('manual')
W.onClientStartMission()
local function run(s) for _ = 1, math.floor(s / 0.05 + 0.5) do W.onUpdate(0.05); if L then L.onUpdate(0.05) end end end
local FLOOR = 2 / 4000 * math.exp(GROUND / 1000)

run(1)
near(env.fog, FLOOR, 1e-6, 'nothing set: the fixed view distance has its fog (0.588 in the menu)')
hook({ cloudCover = 1, fogDensity = 0.04, fogAtmosphereHeight = 1000 }); run(1)
near(env.fog, FLOOR, 1e-6, 'the level\'s own start state is not the player\'s choice')

menu({ fogDensity = 0.1 }); run(10)
near(env.fog, 1e-4, 1e-12, 'fog density set in the first seconds stays')
run(20)
menu({ fogDensity = 0.05 }); run(10)
near(env.fog, 5e-5, 1e-12, 'fog density below the view distance\'s fog stays')
menu({ fogAtmosphereHeight = 15.5 }); run(10)
check(env.fogH == 15.5, 'fog height stays')
near(env.fog, 5e-5, 1e-12, 'a low fog height does not push the density to the maximum')

W.setFogChoice(nil); env.fogH = 1000; run(1)
near(env.fog, FLOOR, 1e-6, 'no choice: the view distance\'s fog again')
menu({ fogAtmosphereHeight = 15.5 }); run(10)
near(env.fog, FLOOR, 1e-6, 'only the height set: the density shown stays')

menu({ cloudCover = 2, fogDensity = env.fog * 1000, fogAtmosphereHeight = 15.5 }); run(1)
menu({ fogDensity = 0.2, fogAtmosphereHeight = 300 }); run(1)
mapOn, camZ = true, 50000; run(1)
check(env.fog == 0, '3D map high up: no fog')
near(W.fogChoice().density, 2e-4, 1e-12, '... and the player\'s density remembered')
mapOn, camZ = false, GROUND + 10; run(1)
near(env.fog, 2e-4, 1e-12, 'the map closed: the player\'s density back')

menu({ fogDensity = 40, fogAtmosphereHeight = 100 }); W.onAnyMissionChanged('started'); W.onAnyMissionChanged('stopped')
near(W.fogChoice() and env.fogH or 0, 100, 0, 'a mission\'s setup: the choice before it is kept')
W.setFogChoice(nil); env.fogH = 1000; run(1)
menu({ fogDensity = 40 }); W.onAnyMissionChanged('started')
check(W.fogChoice() == nil, 'a mission\'s fog is not the player\'s choice')
W.onAnyMissionChanged('stopped')

W.setMode('preset')
menu({ fogDensity = 3 })
check(W.fogChoice() == nil, 'a weather preset owns the fog')
W.setMode('manual')
settings.viewDistanceMode = 'horizon'; run(1); settings.viewDistanceMode = 'fixed'

-- vilniuslook.lua: what is saved and restored
L = require('beamngEarth/vilniuslook')
L.ENABLED = false
local F = L.ENV_STATE_FILE
files[F] = jsonEncode({ fogDensity = 0.05, cloudCover = 1.14 })       -- (the old file: the maximum, saved from the feedback)
env.fog = 4e-5; run(5)
local function doc() return jsonDecode(files[F]) end
near(env.fog, FLOOR, 1e-6, 'an old saved maximum is not restored')
menu({ fogAtmosphereHeight = 900 }); W.setFogChoice(nil); env.cover = 0.9; run(5)      -- (something to save)
check(doc().fogDensity == nil and doc().fog == nil, 'the view distance\'s own fog is never saved')
menu({ fogDensity = 0.3, fogAtmosphereHeight = 200 }); run(5)
check(type(doc().fog) == 'table', 'the player\'s fog is saved')
near(doc().fog and doc().fog.density or 0, 3e-4, 1e-12, 'saved density')
beamngEarth_weather = nil          -- (a shutdown that unloads weather.lua first)
L.onExtensionUnloaded()
near(doc().fog and doc().fog.density or 0, 3e-4, 1e-12, 'weather.lua gone first: the saved fog is not lost')
beamngEarth_weather = W
env.fog, env.fogH = 4e-5, 1000; W.setFogChoice(nil); W.onClientStartMission(); run(5)
near(env.fog, 3e-4, 1e-12, 'next start: density restored and kept')
check(env.fogH == 200, 'next start: height restored')

T.done('test_vilnius_fog')
