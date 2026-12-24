-- Vilnius hooks, update-proof (2026-12-09, round 32). Our Vilnius modules are started from a few lines inside
-- upstream files (roads.lua, core.lua, navgraph.lua). An upstream update replaces those files and the lines go with
-- them: 1.11.3 did that, and the baked city stopped loading without any error (round 28).
--
-- This extension (loaded by scripts/beamng_earth_vilnius/modScript.lua, a file upstream never ships) reads those three
-- files once, and for every Vilnius line it does NOT find there it does the same job itself: it wraps the exported
-- function (roads.onGeoTile / onTile / clear / reset, navgraph.regionalGroupParams) or uses its own game hooks
-- (onUpdate, onVehicleSpawned...). Where the lines are there, it does nothing at all (no double calls).
-- Each fallback in use is logged once: 'vilniushooks: fallback ...'. scripts/vilnius_mod_check.py checks the same
-- markers before each start and says which upstream file lost them.
local M = {}

local LOGTAG = 'beamngEarth'
local BASE = '/lua/ge/extensions/beamngEarth/'

-- (file, marker text, fallback id): the marker is a piece of the inline hook line
M.MARKERS = {
  { 'roads.lua', "vilniuslod2').ensureAnchor", 'anchor' },
  { 'roads.lua', "vilniuslod2').clear", 'clear' },
  { 'roads.lua', "bldfaces').register", 'faces' },
  { 'core.lua', "package.loaded['beamngEarth/vilniuslod2']", 'lod2update' },
  { 'core.lua', "vilniustraffic').update", 'traffic' },
  { 'core.lua', "vilniusbus').onVehicleSpawned", 'bus' },
  { 'navgraph.lua', "vilniustraffic').adjustGroupParams", 'carmix' },
  { 'core.lua', "vilniusholes').noteAnchor", 'holes' },
}

M.need = nil              -- { [fallback id] = true } for each marker not found (nil until checked)
local lastAnchor = nil
local roadsDone, navDone, holesDone = false, false, false
local checkT = 0

local function src(name)
  local ok, s = pcall(readFile, BASE .. name)
  return ok and type(s) == 'string' and s or nil
end

function M.check(reader)
  reader = reader or src
  local need, cache = {}, {}
  for _, m in ipairs(M.MARKERS) do
    local f = m[1]
    if cache[f] == nil then cache[f] = reader(f) or false end
    -- a file we can't read: assume its hooks are there (never double-call on a guess)
    if cache[f] and not string.find(cache[f], m[2], 1, true) then
      need[m[3]] = true
      log('W', LOGTAG, 'vilniushooks: fallback "' .. m[3] .. '" (' .. f .. ' has no ' .. m[2] .. ': an upstream update?)')
    end
  end
  M.need = need
  return need
end

local function inVilnius(a)
  if type(a) ~= 'table' then return false end
  local ok, r = pcall(function() return require('beamngEarth/vilniusbus').inVilnius(a.lat, a.lon) end)
  return ok and r or false
end

local function tileData(msg)
  if type(msg) ~= 'table' then return nil end
  if type(msg.data) == 'table' then return msg.data end
  if type(msg.path) ~= 'string' then return nil end
  local ok, d = pcall(function() return jsonDecode(readFile(msg.path) or '') end)
  return ok and type(d) == 'table' and d or nil
end

local function registerFaces(data)
  if type(data) ~= 'table' or type(data.bld_faces) ~= 'table' then return end
  pcall(function()
    local bf = require('beamngEarth/bldfaces')
    bf.ensureTrimMaterials()
    bf.register(data.bld_faces)
  end)
end

function M.patchRoads(roads)
  if type(roads) ~= 'table' or roads._vilniusHooked then return end
  roads._vilniusHooked = true
  local need = M.need or {}
  if need.anchor or need.faces then
    local orig = roads.onGeoTile
    roads.onGeoTile = function(msg, currentAnchor, a)
      if a then lastAnchor = a end
      if need.anchor and lastAnchor then
        pcall(function() require('beamngEarth/vilniuslod2').ensureAnchor(lastAnchor) end)
      end
      -- (the materials before the parts that use them: the shapes are spawned from a queue on later frames)
      if need.faces then registerFaces(tileData(msg)) end
      return orig(msg, currentAnchor, a)
    end
    local origTile = roads.onTile
    roads.onTile = function(msg, currentAnchor, a)
      if a then lastAnchor = a end
      -- (geotiles go on to roads.onGeoTile above; a plain tile's facade materials only from an inline message)
      if need.faces and type(msg) == 'table' and type(msg.data) == 'table' then
        local okK, isGeo = pcall(function() return require('beamngEarth/geotile').isKey(msg.key) end)
        if okK and not isGeo then registerFaces(msg.data) end
      end
      return origTile(msg, currentAnchor, a)
    end
  end
  if need.clear then
    for _, name in ipairs({ 'clear', 'reset' }) do
      local orig = roads[name]
      if type(orig) == 'function' then
        roads[name] = function(...)
          local r = orig(...)
          pcall(function() require('beamngEarth/vilniuslod2').clear() end)
          return r
        end
      end
    end
  end
end

function M.patchNavgraph(nav)
  if type(nav) ~= 'table' or nav._vilniusHooked then return end
  nav._vilniusHooked = true
  if not (M.need or {}).carmix or type(nav.regionalGroupParams) ~= 'function' then return end
  local orig = nav.regionalGroupParams
  nav.regionalGroupParams = function(cc, getSetting)
    local params, region = orig(cc, getSetting)
    if type(params) == 'table' and string.upper(tostring(cc or '')) == 'LT' then
      pcall(function() require('beamngEarth/vilniustraffic').adjustGroupParams(params) end)
    end
    return params, region
  end
end

function M.onExtensionLoaded()
  M.check()
end

function M.onUpdate(dtReal)
  local need = M.need
  if not need then return end
  -- (the upstream modules load later than this one, with the level: look for them twice a second until all are in)
  if not (roadsDone and navDone and holesDone) then
    checkT = checkT - (dtReal or 0)
    if checkT <= 0 then
      checkT = 0.5
      local r = package.loaded['beamngEarth/roads']
      if r and not roadsDone then M.patchRoads(r); roadsDone = true end
      local n = package.loaded['beamngEarth/navgraph']
      if n and not navDone then M.patchNavgraph(n); navDone = true end
      -- (terrain cut-outs under the CUP garage and tunnel, and the engine's own parts there: vilniusholes.lua)
      local t = package.loaded['beamngEarth/terrain']
      if t and r and not holesDone then
        holesDone = true
        local ok, err = pcall(function()
          local vh = require('beamngEarth/vilniusholes')
          vh.anchorFromRoads = need.holes
          vh.patchTerrain(t)
          vh.patchRoads(r)
          vh.patchFiles(package.loaded['beamngEarth/terrainfiles'], t)
        end)
        if not ok then log('W', LOGTAG, 'vilniusholes: ' .. tostring(err)) end
      end
    end
  end
  if need.lod2update then
    local vl = package.loaded['beamngEarth/vilniuslod2']
    if vl and vl.update then
      local ok, err = pcall(vl.update, dtReal)
      if not ok then log('W', LOGTAG, 'vilniuslod2 update: ' .. tostring(err)) end
    end
  end
  if need.traffic and lastAnchor then
    local ok, err = pcall(function()
      local nav = package.loaded['beamngEarth/navgraph']
      require('beamngEarth/vilniustraffic').update(dtReal, inVilnius(lastAnchor), nav and nav.ADAPTIVE)
    end)
    if not ok then log('W', LOGTAG, 'vilniustraffic update: ' .. tostring(err)) end
  end
end

function M.onVehicleSpawned(id)
  if (M.need or {}).bus and lastAnchor then
    pcall(function() require('beamngEarth/vilniusbus').onVehicleSpawned(id, lastAnchor) end)
  end
end

function M.onVehicleActiveChanged(id, active)
  if active then M.onVehicleSpawned(id) end
end

function M.onVehicleDestroyed(id)
  if (M.need or {}).bus then
    pcall(function() require('beamngEarth/vilniusbus').onVehicleDestroyed(id) end)
  end
end

function M.onClientEndMission()
  lastAnchor = nil
end

return M
