-- Static chunked Vilnius LoD2 building loader (vilnius_lod2/*.dae + main.materials.json).
-- A chunk's vertices are in vilnius_classifier's local metres: an equirectangular grid round (ORIGIN_LAT,
-- ORIGIN_LON), not the anchor's curved-earth ENU frame. Each chunk is placed by its own centre (placement): that
-- centre's ENU position in the anchor's world, the grid's east / north metres scaled to true ones there. Before
-- 2026-12-07 every chunk stood at the origin's ENU point as one flat block: buildings 8 km out stood ~14 m aside and
-- 10 m low, ~25 m / 20 m at the ring road. collisionType = 'None' (the OSM footprints collide).
-- Only the chunks near the camera are kept loaded, plus a corridor ahead of the player's vehicle that
-- grows with its speed (M.update, called from core.lua onUpdate). Before 2026-12 every active chunk of the
-- manifest (836 for the whole city) was spawned at once.
local M = {}

M.ORIGIN_LAT = 54.687157
M.ORIGIN_LON = 25.279652
M.BASE_VFS = '/levels/beamng_earth/art/shapes/vilnius_lod2'

-- Loading radii (m, distance from the camera to the chunk's square). The manifest can override them with
-- "load_radius_m", "ahead_s", "ahead_max_m" and "ahead_radius_m".
M.LOAD_RADIUS_M = 2000       -- always loaded around the camera (1200 before 2026-12-08: ~3x the chunks now)
M.UNLOAD_EXTRA_M = 300       -- hysteresis: a loaded chunk goes only this far past the radius
M.AHEAD_S = 10               -- look-ahead: where the vehicle will be in this many seconds ...
M.AHEAD_MAX_M = 1200         -- ... capped at this far ahead
M.AHEAD_MIN_M = 250          -- a slow / parked car still looks this far along its heading
M.AHEAD_RADIUS_M = 500       -- chunks within this of the look-ahead corridor are loaded too
M.CHECK_S = 0.25             -- how often the wanted set is recomputed
-- The far skyline (scripts/vilnius_skyline.py: tall buildings and buildings on high ground, one light shape per 500 m
-- cell): shown from the load radius out to SKY_FAR_M, only where no full chunk over that cell is loaded. The chunk
-- manifest can override with "skyline_min_m" (default: the load radius) and "skyline_far_m".
M.SKY_FAR_M = 6000
M.SKY_HYST_M = 300
M.MAX_SPAWNS_PER_CHECK = 3   -- spawn the nearest few per check so a fast car never hitches on a burst

local loadedMats = false
local chunks = nil           -- manifest chunks: { file, zone, x0, y0, x1, y1 } (local m from the origin)
local loaded = {}            -- chunk index -> object id
local sky = nil              -- skyline cells: { file, x0, y0, x1, y1, ov = { chunk indices over the cell } }
local skyLoaded = {}         -- skyline cell index -> object id
local anchor = nil
local origin = nil           -- { x, y, z }: the origin's ENU position in the anchor's world
local lastAnchorKey = nil
local streamMode = false
local sinceCheck = 0
local cfg = {}

-- Hand-built landmark models (scripts/vilnius_landmark_models.py, 2026-12-10: Baltasis tiltas): landmarks_manifest.json
-- beside the chunks lists .cdae shapes in the chunks' grid frame. Placed like a chunk, in every mode (static, hybrid,
-- stream), within the manifest's load_radius_m; 'collide' ones use their Colmesh objects (collisionType
-- 'Collision Mesh') and ask the roads' next collision rebuild for them.
M.LM_RADIUS_M = 1500
local lm = { list = nil, loaded = {} }

local function getGroup(zoneName)
  local g = scenetree.findObject('BNE_VilniusLoD2')
  if not g then
    g = createObject('SimGroup')
    g.canSave = false
    g:registerObject('BNE_VilniusLoD2')
    if MissionGroup then MissionGroup:addObject(g) end
  end
  if not zoneName or zoneName == '' then return g end
  local zKey = 'BNE_VilniusLoD2_' .. tostring(zoneName):gsub('[^%w_]', '_')
  local zg = scenetree.findObject(zKey)
  if not zg then
    zg = createObject('SimGroup')
    zg.canSave = false
    zg:registerObject(zKey)
    g:addObject(zg)
  end
  return zg
end

local function loadMaterialsOnce()
  if loadedMats then return end
  loadedMats = true
  local matPath = M.BASE_VFS .. '/main.materials.json'
  if FS:fileExists(matPath) then
    local ok, err = pcall(loadJsonMaterialsFile, matPath)
    if not ok then
      log('W', 'beamngEarth', 'vilniuslod2: failed to load main.materials.json: ' .. tostring(err))
    end
  end
end

local function num(v, d)
  v = tonumber(v)
  return v or d
end

local function readManifest()
  local manPath = M.BASE_VFS .. '/chunks_manifest.json'
  if not FS:fileExists(manPath) then return nil end
  local ok, man = pcall(jsonDecode, readFile(manPath) or '')
  if not ok or type(man) ~= 'table' or type(man.chunks) ~= 'table' then return nil end
  return man
end

local function loadManifest()
  local man = readManifest() or {}
  chunks = {}
  cfg = { radius = M.LOAD_RADIUS_M, aheadS = M.AHEAD_S, aheadMax = M.AHEAD_MAX_M, aheadR = M.AHEAD_RADIUS_M,
          skyMin = M.LOAD_RADIUS_M, skyFar = M.SKY_FAR_M }
  if type(man.chunks) ~= 'table' then return end
  streamMode = man.stream_mode and true or false
  cfg = {
    radius = num(man.load_radius_m, M.LOAD_RADIUS_M),
    aheadS = num(man.ahead_s, M.AHEAD_S),
    aheadMax = num(man.ahead_max_m, M.AHEAD_MAX_M),
    aheadR = num(man.ahead_radius_m, M.AHEAD_RADIUS_M),
  }
  cfg.skyMin = num(man.skyline_min_m, cfg.radius)
  cfg.skyFar = num(man.skyline_far_m, M.SKY_FAR_M)
  if streamMode then return end
  local defSize = num(man.chunk_size_m, 500)
  for _, ch in ipairs(man.chunks) do
    local o = ch.origin_m
    if type(o) == 'table' and o[1] and o[2] and ch.file then
      local sz = num(ch.chunk_size_m, defSize)
      local shapePath = M.BASE_VFS .. '/' .. tostring(ch.file)
      if FS:fileExists(shapePath) then
        chunks[#chunks + 1] = { file = shapePath, zone = ch.zone, x0 = o[1], y0 = o[2], x1 = o[1] + sz, y1 = o[2] + sz }
      end
    end
  end
end

local function loadSkyline()
  sky = {}
  local p = M.BASE_VFS .. '/skyline/skyline_manifest.json'
  if not FS:fileExists(p) then return end
  local ok, man = pcall(jsonDecode, readFile(p) or '')
  if not ok or type(man) ~= 'table' or type(man.cells) ~= 'table' then return end
  for _, c in ipairs(man.cells) do
    local o, sz = c.origin_m, num(c.size_m, 500)
    if type(o) == 'table' and o[1] and o[2] and c.file then
      local s = { file = M.BASE_VFS .. '/' .. tostring(c.file), x0 = o[1], y0 = o[2], x1 = o[1] + sz, y1 = o[2] + sz, ov = {} }
      for i, ch in ipairs(chunks or {}) do
        if ch.x1 > s.x0 and ch.x0 < s.x1 and ch.y1 > s.y0 and ch.y0 < s.y1 then s.ov[#s.ov + 1] = i end
      end
      if FS:fileExists(s.file) then sky[#sky + 1] = s end
    end
  end
end

-- m from (x, y) to the chunk's square (0 inside)
local function boxDist(c, x, y)
  local dx = math.max(c.x0 - x, x - c.x1, 0)
  local dy = math.max(c.y0 - y, y - c.y1, 0)
  return math.sqrt(dx * dx + dy * dy)
end

-- m from the chunk's square to the segment (ax, ay)-(bx, by), approximated by its centre's distance minus
-- half its diagonal (exact enough for picking 500 m chunks)
local function segDist(c, ax, ay, bx, by)
  local cx, cy = 0.5 * (c.x0 + c.x1), 0.5 * (c.y0 + c.y1)
  local vx, vy = bx - ax, by - ay
  local len2 = vx * vx + vy * vy
  local t = 0
  if len2 > 1e-6 then t = math.max(0, math.min(1, ((cx - ax) * vx + (cy - ay) * vy) / len2)) end
  local px, py = ax + t * vx - cx, ay + t * vy - cy
  local half = 0.5 * math.sqrt((c.x1 - c.x0) ^ 2 + (c.y1 - c.y0) ^ 2)
  return math.max(0, math.sqrt(px * px + py * py) - half)
end

-- The grid's inverse (vilnius_classifier.local_m_to_latlon)
local R_EARTH = 6378137.0
local function localToLatLon(x, y)
  local lat = M.ORIGIN_LAT + math.deg(y / R_EARTH)
  local lon = M.ORIGIN_LON + math.deg(x / (R_EARTH * math.cos(math.rad(M.ORIGIN_LAT))))
  return lat, lon
end

-- (position, sx, sy) of chunk c in the anchor's world: its centre's ENU point less its centre's grid metres scaled by
-- the true metres per grid metre there (east ~1.002: the grid's east uses the equator's radius). The frames' turn
-- and tilt between the chunk and the anchor near it (both within a few km) are < 0.02 deg: left out.
local function placement(c)
  local cx, cy = 0.5 * (c.x0 + c.x1), 0.5 * (c.y0 + c.y1)
  local lat, lon = localToLatLon(cx, cy)
  local L = 100.0
  local la2, lo2 = localToLatLon(cx + L, cy + L)
  local px, py, pz = anchor:geodeticToEnu(lat, lon, 0)
  local ex, ey = anchor:geodeticToEnu(lat, lo2, 0)
  local nx, ny = anchor:geodeticToEnu(la2, lon, 0)
  local sx = math.sqrt((ex - px) ^ 2 + (ey - py) ^ 2) / L
  local sy = math.sqrt((nx - px) ^ 2 + (ny - py) ^ 2) / L
  if not (sx > 0.98 and sx < 1.02) then sx = 1 end
  if not (sy > 0.98 and sy < 1.02) then sy = 1 end
  return vec3(px - sx * cx, py - sy * cy, pz), sx, sy
end

local function place(o, c)
  local pos, sx, sy = placement(c)
  pcall(function() o:setScale(vec3(sx, sy, 1)) end)
  o:setPosition(pos)
end

local function spawnChunk(i)
  local c = chunks[i]
  local o = createObject('TSStatic')
  o:setField('shapeName', 0, c.file)
  o:setField('collisionType', 0, 'None')
  o:setField('decalType', 0, 'None')
  o:setField('dynamic', 0, 'true')
  o.canSave = false
  local pos, sx, sy = placement(c)
  o:setField('scale', 0, string.format('%.6f %.6f 1', sx, sy))
  o:setPosition(pos)
  o:registerObject('')
  getGroup(c.zone):addObject(o)
  loaded[i] = o:getID()
end

local function spawnSky(i)
  local c = sky[i]
  local o = createObject('TSStatic')
  o:setField('shapeName', 0, c.file)
  o:setField('collisionType', 0, 'None')
  o:setField('decalType', 0, 'None')
  o:setField('dynamic', 0, 'true')
  o.canSave = false
  local pos, sx, sy = placement(c)
  o:setField('scale', 0, string.format('%.6f %.6f 1', sx, sy))
  o:setPosition(pos)
  o:registerObject('')
  getGroup('skyline'):addObject(o)
  skyLoaded[i] = o:getID()
end

local function despawnSky(i)
  local id = skyLoaded[i]
  skyLoaded[i] = nil
  local o = id and scenetree.findObjectById(id)
  if o then pcall(function() o:delete() end) end
end

-- The skyline cells to show: far enough, near enough, and no full chunk over them loaded.
local function updateSky(x, y)
  if not sky or #sky == 0 then return end
  local want = {}
  for i, s in ipairs(sky) do
    local covered = false
    for _, j in ipairs(s.ov) do
      if loaded[j] then covered = true break end
    end
    local d = boxDist(s, x, y)
    if skyLoaded[i] then
      if covered or d > cfg.skyFar + M.SKY_HYST_M or d < cfg.skyMin - M.SKY_HYST_M then despawnSky(i) end
    elseif not covered and d >= cfg.skyMin and d <= cfg.skyFar then
      want[#want + 1] = { i = i, d = d }
    end
  end
  table.sort(want, function(a, b) return a.d < b.d end)
  for k = 1, math.min(#want, M.MAX_SPAWNS_PER_CHECK) do spawnSky(want[k].i) end
end

local function loadLandmarks()
  lm.list = {}
  local p = M.BASE_VFS .. '/landmarks_manifest.json'
  if not FS:fileExists(p) then return end
  local ok, man = pcall(jsonDecode, readFile(p) or '')
  if not ok or type(man) ~= 'table' or type(man.landmarks) ~= 'table' then return end
  if man.materials then
    local mp = M.BASE_VFS .. '/' .. tostring(man.materials)
    if FS:fileExists(mp) then pcall(loadJsonMaterialsFile, mp) end
  end
  lm.radius = num(man.load_radius_m, M.LM_RADIUS_M)
  for _, e in ipairs(man.landmarks) do
    local o, sz = e.origin_m, num(e.size_m, 500)
    local f = e.file and (M.BASE_VFS .. '/' .. tostring(e.file)) or nil
    if type(o) == 'table' and o[1] and o[2] and f and FS:fileExists(f) then
      lm.list[#lm.list + 1] = { file = f, id = e.id, collide = e.collide and true or false,
                                x0 = o[1], y0 = o[2], x1 = o[1] + sz, y1 = o[2] + sz }
    end
  end
  if #lm.list > 0 then
    log('I', 'beamngEarth', string.format('vilniuslod2: %d landmark models, shown within %.0f m', #lm.list, lm.radius))
  end
end

local function spawnLandmark(i)
  local c = lm.list[i]
  local o = createObject('TSStatic')
  o:setField('shapeName', 0, c.file)
  o:setField('collisionType', 0, c.collide and 'Collision Mesh' or 'None')
  o:setField('decalType', 0, 'None')
  o.canSave = false
  local pos, sx, sy = placement(c)
  o:setField('scale', 0, string.format('%.6f %.6f 1', sx, sy))
  o:setPosition(pos)
  o:registerObject('')
  getGroup('landmarks'):addObject(o)
  lm.loaded[i] = o:getID()
  if c.collide then
    local r = package.loaded['beamngEarth/roads'] or rawget(_G, 'beamngEarth_roads')
    if r and r.markCollisionDirty then
      pcall(r.markCollisionDirty)
    else
      pcall(function() be:reloadCollision() end)
    end
  end
end

local function despawnLandmark(i)
  local id = lm.loaded[i]
  lm.loaded[i] = nil
  local o = id and scenetree.findObjectById(id)
  if o then pcall(function() o:delete() end) end
end

local function updateLandmarks(x, y, spike)
  if not lm.list then return end
  for i, c in ipairs(lm.list) do
    local d = boxDist(c, x, y)
    if lm.loaded[i] then
      if d > lm.radius + M.UNLOAD_EXTRA_M then despawnLandmark(i) end
    elseif d <= lm.radius and (not spike or d < (M.SPIKE_NEAR_M or lm.radius)) then
      spawnLandmark(i)
      return              -- (one spawn a check, as the chunks)
    end
  end
end

local function despawnChunk(i)
  local id = loaded[i]
  loaded[i] = nil
  local o = id and scenetree.findObjectById(id)
  if o then pcall(function() o:delete() end) end
end

-- The viewer (camera, else the player's vehicle) and the look-ahead point, in chunk-local m.
local function viewer()
  local p = nil
  local okC, cp = pcall(function() return core_camera.getPosition() end)
  if okC and cp then p = cp end
  local veh = getPlayerVehicle and getPlayerVehicle(0)
  if not p and veh then p = veh:getPosition() end
  if not p then return nil end
  local x, y = p.x - origin.x, p.y - origin.y
  local ax, ay = x, y
  if veh then
    local vp = veh:getPosition()
    local vx0, vy0 = vp.x - origin.x, vp.y - origin.y
    local v = veh.getVelocity and veh:getVelocity() or nil
    local dirx, diry, dist = 0, 0, 0
    if v then
      local sp = math.sqrt(v.x * v.x + v.y * v.y)
      if sp > 2 then dirx, diry, dist = v.x / sp, v.y / sp, sp * cfg.aheadS end
    end
    if dist == 0 then
      local okD, d = pcall(function() return veh:getDirectionVector() end)
      if okD and d then
        local l = math.sqrt(d.x * d.x + d.y * d.y)
        if l > 1e-3 then dirx, diry = d.x / l, d.y / l end
      end
    end
    dist = math.min(cfg.aheadMax, math.max(M.AHEAD_MIN_M, dist))
    ax, ay = vx0 + dirx * dist, vy0 + diry * dist
    return x, y, vx0, vy0, ax, ay
  end
  return x, y, x, y, x, y
end

function M.update(dt)
  if not origin or not chunks then return end
  sinceCheck = sinceCheck + (dt or 0)
  if sinceCheck < M.CHECK_S then return end
  sinceCheck = 0
  local x, y, vx, vy, ax, ay = viewer()
  if not x then return end
  updateLandmarks(x, y)
  if streamMode or #chunks == 0 then
    updateSky(x, y)
    return
  end
  local want = {}
  for i, c in ipairs(chunks) do
    local d = boxDist(c, x, y)
    local da = segDist(c, vx, vy, ax, ay)
    if d <= cfg.radius or da <= cfg.aheadR then
      if not loaded[i] then want[#want + 1] = { i = i, d = math.min(d, da) } end
    elseif loaded[i] and d > cfg.radius + M.UNLOAD_EXTRA_M and da > cfg.aheadR + M.UNLOAD_EXTRA_M then
      despawnChunk(i)
    end
  end
  table.sort(want, function(a, b) return a.d < b.d end)
  for k = 1, math.min(#want, M.MAX_SPAWNS_PER_CHECK) do spawnChunk(want[k].i) end
  updateSky(x, y)
end

function M.ensureAnchor(anchorObj)
  if not anchorObj then return end
  if math.abs((anchorObj.lat or 0) - M.ORIGIN_LAT) > 0.15 or math.abs((anchorObj.lon or 0) - M.ORIGIN_LON) > 0.25 then
    return
  end

  local ox, oy, oz = anchorObj:geodeticToEnu(M.ORIGIN_LAT, M.ORIGIN_LON, 0)
  local aKey = string.format('%.6f_%.6f', anchorObj.lat or 0, anchorObj.lon or 0)
  if chunks and lastAnchorKey == aKey then return end

  anchor = anchorObj
  origin = { x = ox, y = oy, z = oz }
  lastAnchorKey = aKey
  if chunks then
    -- a rebase: place what is loaded again; update() picks the rest from the new position
    for i, id in pairs(loaded) do
      local o = scenetree.findObjectById(id)
      if o and chunks[i] then place(o, chunks[i]) end
    end
    for i, id in pairs(skyLoaded) do
      local o = scenetree.findObjectById(id)
      if o and sky and sky[i] then place(o, sky[i]) end
    end
    for i, id in pairs(lm.loaded) do
      local o = scenetree.findObjectById(id)
      if o and lm.list and lm.list[i] then place(o, lm.list[i]) end
    end
    return
  end

  loadMaterialsOnce()
  loadManifest()
  loadSkyline()
  loadLandmarks()
  if #sky > 0 then
    log('I', 'beamngEarth', string.format('vilniuslod2: %d skyline cells, shown %.0f-%.0f m away', #sky, cfg.skyMin or 0, cfg.skyFar or 0))
  end
  if streamMode then
    log('I', 'beamngEarth', 'vilniuslod2: stream_mode active — skipping static chunks (Tier-1 trim materials loaded)')
  else
    log('I', 'beamngEarth', string.format('vilniuslod2: %d static chunks available, loading within %.0f m + %.0f s ahead',
      #chunks, cfg.radius or M.LOAD_RADIUS_M, cfg.aheadS or M.AHEAD_S))
  end
  sinceCheck = M.CHECK_S
  M.update(0)
end

function M.loadedCount()
  local n = 0
  for _ in pairs(loaded) do n = n + 1 end
  return n
end

function M.clear()
  for i in pairs(loaded) do despawnChunk(i) end
  loaded = {}
  for i in pairs(skyLoaded) do despawnSky(i) end
  skyLoaded = {}
  for i in pairs(lm.loaded) do despawnLandmark(i) end
  lm.loaded = {}
  lm.list = nil
  sky = nil
  chunks = nil
  anchor = nil
  origin = nil
  lastAnchorKey = nil
  streamMode = false
end

return M
