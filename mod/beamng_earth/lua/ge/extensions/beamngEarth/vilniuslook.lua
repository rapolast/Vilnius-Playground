-- Vilnius look (2026-12-11, round 47, Rapolas: "crisp, cooler northern European summer daylight"): inside Lithuania
-- the level's warm, hazy sky constants are cooled and the fixed-view-distance fog is thinned, so buildings 300-800 m
-- away keep their facade contrast. Everything is put back outside Lithuania and when the level ends.
--   ScatterSky: sunScale / ambientScale / colorize cooler (the level ships warm ones: sun 1.00 0.81 0.71), the
--     atmosphere's Mie scattering and extinction times MIE_K (less milky haze; weather.lua's storm tint multiplies on
--     top of whatever value is there, so it still works).
--   LevelInfo.fogColor a little less white.
--   Street materials (stock decals the roads use, MATERIAL_TINT): the bright beige West Coast asphalt darker and
--     cooler, the beige sidewalk concrete grey, the rusty gutter strip at the kerb grey (its orange seam). Their
--     baseColorFactor times the tint, as seasonlook.lua tints leaves; wetlook.lua's rain darkening multiplies on top.
--   weather.lua VIEW_FOG_DEPTH (the optical depth at the fixed view distance) 3 -> VIEW_FOG_DEPTH: with 10 km about
--     11 % fog at 800 m instead of 24 %.
-- A field someone else changed after us (the editor, another mod) is theirs: not written again, not restored.
-- No tile is rebuilt by any of this. beamngEarth_vilniuslook.ENABLED = false (console) turns it off at the next check.
local M = {}

M.ENABLED = true
M.CHECK_S = 2
M.LEVEL_ID = 'beamng_earth'
M.PERSIST_ENV = true
M.ENV_STATE_FILE = '/settings/vilnius_env_state.json'
M.BOX = { 53.85, 20.90, 56.45, 26.85 }   -- lat0, lon0, lat1, lon1: Lithuania
M.SKY = {
  sunScale = '1.000 0.955 0.905 1',
  ambientScale = '0.920 0.960 1.000 1',
  colorize = '0.200 0.360 0.660 1',
}
M.MIE_K = 0.6
M.MIE_FIELDS = { 'atmoMieScattering', 'atmoMieExtinction' }
M.FOG_COLOR = '0.700 0.790 0.920 1'
M.VIEW_FOG_DEPTH = 2.0
M.MATERIAL_TINT = {
  road_asphalt_2lane = { 0.70, 0.72, 0.77 },
  sidewalk_concrete = { 0.74, 0.76, 0.80 },
  gutter1 = { 0.60, 0.68, 0.78 },
  bne_eu_walk_light_asphalt = { 0.80, 0.82, 0.86 },
  bne_eu_walk_concrete = { 0.80, 0.82, 0.86 },
  bne_eu_asphalt_walk = { 0.85, 0.87, 0.90 },
}

local timer = M.CHECK_S
local active = false
local saved = {}          -- key -> { obj id, field, original, written }
local fogDepthOrig = nil
local envRestored = false
local lastEnvSig = nil
local lastFog = nil           -- the player's fog at the last capture (weather.lua may be unloaded before us)

local function findOne(cls)
  local names = scenetree.findClassObjects and scenetree.findClassObjects(cls)
  return names and names[1] and scenetree.findObject(names[1]) or nil
end

-- Pure: is (lat, lon) inside box?
function M.inBox(lat, lon, box)
  box = box or M.BOX
  lat, lon = tonumber(lat), tonumber(lon)
  return lat ~= nil and lon ~= nil and lat >= box[1] and lat <= box[3] and lon >= box[2] and lon <= box[4]
end

-- Pure: every number of a field string times k ('r g b' Point3F), nil when it holds none.
function M.scaled(s, k)
  local out = {}
  for v in tostring(s or ''):gmatch('[-%d%.eE]+') do out[#out + 1] = string.format('%.6g', tonumber(v) * k) end
  return #out > 0 and table.concat(out, ' ') or nil
end

local function same(a, b)
  local ta, tb = {}, {}
  for v in tostring(a or ''):gmatch('[-%d%.eE]+') do ta[#ta + 1] = tonumber(v) end
  for v in tostring(b or ''):gmatch('[-%d%.eE]+') do tb[#tb + 1] = tonumber(v) end
  if #ta == 0 or #ta ~= #tb then return tostring(a) == tostring(b) end
  for i = 1, #ta do if math.abs(ta[i] - tb[i]) > 1e-4 * math.max(1, math.abs(ta[i])) then return false end end
  return true
end

-- Pure: a colour field 'r g b a' (nil / empty: the engine's white) times tint {r, g, b}.
function M.tinted(s, tint)
  local c = {}
  for v in tostring(s or ''):gmatch('[-%d%.eE]+') do c[#c + 1] = tonumber(v) end
  if #c < 3 then c = { 1, 1, 1, 1 } end
  return string.format('%.4f %.4f %.4f %.4f', c[1] * tint[1], c[2] * tint[2], c[3] * tint[3], c[4] or 1)
end

local function write(o, key, field, value)
  local cur = o:getField(field, 0)
  local s = saved[key]
  if s and s.id == o:getID() then
    if same(cur, s.written) then return false end         -- ours already
    if not same(cur, s.original) then return false end    -- someone else's now
  else
    s = { id = o:getID(), field = field, original = (cur ~= nil and cur ~= '') and cur or '1 1 1 1' }
    saved[key] = s
  end
  o:setField(field, 0, value)
  s.written = o:getField(field, 0)
  return true
end

local function apply()
  local sky = findOne('ScatterSky')
  local changed = false
  if sky then
    for f, v in pairs(M.SKY) do changed = write(sky, 'sky.' .. f, f, v) or changed end
    for _, f in ipairs(M.MIE_FIELDS) do
      local s = saved['sky.' .. f]
      local base = (s and s.id == sky:getID()) and s.original or sky:getField(f, 0)
      local v = M.scaled(base, M.MIE_K)
      if v then changed = write(sky, 'sky.' .. f, f, v) or changed end
    end
    if changed and sky.postApply then sky:postApply() end
  end
  local li = findOne('LevelInfo')
  if li and write(li, 'li.fogColor', 'fogColor', M.FOG_COLOR) and li.postApply then li:postApply() end
  for name, tint in pairs(M.MATERIAL_TINT) do
    local m = scenetree.findObject(name)          -- (loaded with the first road that uses it: looked for every check)
    if m then
      local s = saved['mat.' .. name]
      local base = (s and s.id == m:getID()) and s.original or m:getField('baseColorFactor', 0)
      if write(m, 'mat.' .. name, 'baseColorFactor', M.tinted(base, tint)) then
        saved['mat.' .. name].material = true
        pcall(function() m:flush(); m:reload() end)
      end
    end
  end
  local w = rawget(_G, 'beamngEarth_weather')
  if w and w.VIEW_FOG_DEPTH and w.VIEW_FOG_DEPTH ~= M.VIEW_FOG_DEPTH then
    fogDepthOrig = fogDepthOrig or w.VIEW_FOG_DEPTH
    w.VIEW_FOG_DEPTH = M.VIEW_FOG_DEPTH
  end
end

function M.restore()
  for key, s in pairs(saved) do
    local o = scenetree.findObjectById and scenetree.findObjectById(s.id)
    if o and s.written and same(o:getField(s.field, 0), s.written) then
      o:setField(s.field, 0, s.original)
      if s.material then pcall(function() o:flush(); o:reload() end)
      elseif o.postApply then o:postApply() end
    end
    saved[key] = nil
  end
  local w = rawget(_G, 'beamngEarth_weather')
  if w and fogDepthOrig and w.VIEW_FOG_DEPTH == M.VIEW_FOG_DEPTH then w.VIEW_FOG_DEPTH = fogDepthOrig end
  fogDepthOrig = nil
  active = false
end

local function isManualWeather()
  local w = rawget(_G, 'beamngEarth_weather')
  if w and w.getMode then
    local ok, m = pcall(w.getMode)
    if ok and m ~= nil then return m == 'manual' end
  end
  local st = rawget(_G, 'beamngEarth_settings')
  if st and st.get then
    local ok, m = pcall(st.get, 'weatherMode')
    if ok and m ~= nil then return m == 'manual' end
  end
  return false
end

local function captureEnvState()
  local env = rawget(_G, 'core_environment')
  if not env then return nil end
  local st = {}
  if env.getTimeOfDay then
    local ok, t = pcall(env.getTimeOfDay)
    if ok and type(t) == 'table' then
      st.tod = {
        time = t.time, play = t.play, dayScale = t.dayScale,
        nightScale = t.nightScale, dayLength = t.dayLength,
        azimuthOverride = t.azimuthOverride,
      }
    end
  end
  if env.getCloudCover then
    local ok, v = pcall(env.getCloudCover)
    if ok and tonumber(v) then st.cloudCover = tonumber(v) end
  end
  -- only a fog the player set: the engine's may be the one weather.lua wrote for the fixed view distance, and saving
  -- that made it the player's at the next start (stuck at the maximum, 2026-12-23)
  local w = rawget(_G, 'beamngEarth_weather')
  if w and w.fogChoice then
    local ok, f = pcall(w.fogChoice)
    if ok then lastFog = f end
  end
  st.fog = lastFog
  if env.getWindSpeed then
    local ok, v = pcall(env.getWindSpeed)
    if ok and tonumber(v) then st.windSpeed = tonumber(v) end
  end
  if env.getWindDirection then
    local ok, v = pcall(env.getWindDirection)
    if ok and tonumber(v) then st.windDirection = tonumber(v) end
  end
  local precip = findOne('Precipitation')
  if precip then
    local ok, v = pcall(function() return tonumber(precip:getField('numDrops', 0)) end)
    if ok and v ~= nil then st.rainDrops = v end
  end
  return st
end

local function envSig(st)
  if type(st) ~= 'table' then return nil end
  local t = st.tod or {}
  local tStr = t.play and 'play' or string.format('%.4f', tonumber(t.time) or 0)
  local f = type(st.fog) == 'table' and st.fog or {}
  return string.format('%s|%s|%.3f|%.3f|%.1f|%.4f|%.4f|%.6f|%.1f|%.3f|%.3f|%d',
    tStr, tostring(t.play and true or false),
    tonumber(t.dayScale) or 0, tonumber(t.nightScale) or 0,
    tonumber(t.dayLength) or 0, tonumber(t.azimuthOverride) or 0,
    tonumber(st.cloudCover) or -1, tonumber(f.density) or -1, tonumber(f.height) or -1,
    tonumber(st.windSpeed) or -1, tonumber(st.windDirection) or -1,
    math.floor((tonumber(st.rainDrops) or -1) + 0.5))
end

local function saveEnvState(force)
  if not M.PERSIST_ENV or not envRestored or not isManualWeather() then return end
  local st = captureEnvState()
  if not st then return end
  local sig = envSig(st)
  if not force and sig == lastEnvSig then return end
  local ok, encoded = pcall(jsonEncode, st)
  if ok and type(encoded) == 'string' and writeFile then
    if writeFile(M.ENV_STATE_FILE, encoded) then
      lastEnvSig = sig
    end
  end
end

local function restoreEnvState()
  if not M.PERSIST_ENV or envRestored or not isManualWeather() then return end
  local env = rawget(_G, 'core_environment')
  if not env then return end
  envRestored = true
  if FS and FS.fileExists and FS:fileExists(M.ENV_STATE_FILE) and readFile then
    local ok, st = pcall(jsonDecode, readFile(M.ENV_STATE_FILE) or '')
    if ok and type(st) == 'table' then
      if type(st.tod) == 'table' and env.getTimeOfDay and env.setTimeOfDay then
        local okT, cur = pcall(env.getTimeOfDay)
        if okT and type(cur) == 'table' then
          for k, v in pairs(st.tod) do cur[k] = v end
          pcall(env.setTimeOfDay, cur)
        end
      end
      if st.cloudCover ~= nil and env.setCloudCover then pcall(env.setCloudCover, tonumber(st.cloudCover)) end
      -- (st.fogDensity of older files: not known to be the player's, not restored)
      local w = rawget(_G, 'beamngEarth_weather')
      if type(st.fog) == 'table' and w and w.setFogChoice then pcall(w.setFogChoice, st.fog.density, st.fog.height) end
      if st.windSpeed ~= nil and env.setWindSpeed then pcall(env.setWindSpeed, tonumber(st.windSpeed)) end
      if st.windDirection ~= nil and env.setWindDirection then pcall(env.setWindDirection, tonumber(st.windDirection)) end
      if st.rainDrops ~= nil then
        local precip = findOne('Precipitation')
        if precip then pcall(function() precip:setField('numDrops', 0, tostring(math.floor(tonumber(st.rainDrops) or 0))) end) end
      end
      log('I', 'vilniuslook', 'Restored saved time & weather from ' .. M.ENV_STATE_FILE)
    end
  end
  lastEnvSig = envSig(captureEnvState())
end

function M.check()
  local inLevel = getCurrentLevelIdentifier and getCurrentLevelIdentifier() == M.LEVEL_ID
  local tod = (inLevel and findOne('TimeOfDay')) or nil
  if inLevel and tod ~= nil then
    if not envRestored then restoreEnvState() else saveEnvState(false) end
  end
  local want = M.ENABLED and tod ~= nil and M.inBox(tod.latitude, tod.longitude)
  if want then
    apply()
    if not active then log('I', 'vilniuslook', 'Vilnius sky look on') end
    active = true
  elseif active then
    M.restore()
    log('I', 'vilniuslook', 'Vilnius sky look off')
  end
end

function M.onUpdate(dtReal)
  timer = timer + (dtReal or 0)
  if timer < M.CHECK_S then return end
  timer = 0
  local ok, err = pcall(M.check)
  if not ok then log('W', 'vilniuslook', tostring(err)) end
end

function M.onClientEndMission()
  pcall(saveEnvState, true)
  envRestored, lastEnvSig = false, nil
  pcall(M.restore)
end
function M.onExtensionUnloaded()
  pcall(saveEnvState, true)
  envRestored, lastEnvSig = false, nil
  pcall(M.restore)
end
function M.status() return { active = active, saved = saved, fogDepthOrig = fogDepthOrig } end

return M
