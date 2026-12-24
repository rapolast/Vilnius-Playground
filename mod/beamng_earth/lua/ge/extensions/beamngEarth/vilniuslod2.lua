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
M.LOAD_RADIUS_M = 1300       -- always loaded around the camera (1200 before 2026-12-08, 2000 until 2026-12-09: the
                             -- LOD research found ~64 chunks at 2000 m, ~30 at 1300 m; the skyline shows the tall ones beyond)
M.UNLOAD_EXTRA_M = 300       -- hysteresis: a loaded chunk goes only this far past the radius
M.AHEAD_S = 40               -- look-ahead: where the vehicle will be in this many seconds ...
M.AHEAD_MAX_M = 3400         -- ... capped at this far ahead (round80: ~38 s ahead at 200 mph / 89 m/s)
M.AHEAD_MIN_M = 250          -- a slow / parked car still looks this far along its heading
M.AHEAD_RADIUS_M = 500       -- chunks within this of the look-ahead corridor are loaded too
M.CHECK_S = 0.1              -- how often the wanted set is recomputed (one spawn per check: 0.25 s / 3 before)
-- Behind a moving car (over BEHIND_MIN_SPEED m/s) chunks are kept only within BEHIND_RADIUS_M (RAM on a 16 GB PC):
-- the full radius stays in front and to the sides. Manifest: "behind_radius_m" (0 = off).
M.BEHIND_RADIUS_M = 1200
M.BEHIND_MIN_SPEED = 8
M.BEHIND_COS = -0.35         -- "behind": the chunk's direction from the car makes > ~110 deg with its heading
-- The far-tile streaming budget (ms a frame, the governor's target, 1-4; the mod's default 2) set once when Vilnius
-- loads. Manifest: "far_budget_ms" (0 = leave the game's own).
M.FAR_BUDGET_MS = 3.0
-- perf_round1 (2026-12-18): a chunk spawn tells roads.lua (no non-critical collision rebuild in the next frames), and no
-- chunk spawns within RELOAD_SKIP_MS of a collision rebuild unless the nearest wanted one is close (nearThresh).
M.RELOAD_SKIP_MS = 30
local function roadsMod() return package.loaded['beamngEarth/roads'] or rawget(_G, 'beamngEarth_roads') end
M.SLOW_SPAWN_MS = 40         -- a chunk spawn slower than this is logged (the first SLOW_LOG_MAX)
M.SLOW_LOG_MAX = 20
-- The far skyline (scripts/vilnius_skyline.py: tall buildings and buildings on high ground, one light shape per 500 m
-- cell): shown from the load radius out to SKY_FAR_M, only where no full chunk over that cell is loaded. The chunk
-- manifest can override with "skyline_min_m" (default: the load radius) and "skyline_far_m".
M.SKY_FAR_M = 6000
M.SKY_HYST_M = 300
M.MAX_SPAWNS_PER_CHECK = 1   -- one TSStatic (shape + 2 atlases) a check: three in one frame were a 100+ ms spike
-- Frame-aware spawning (2026-12-09): no chunk is spawned in a frame that is already a spike (over SPIKE_FACTOR times the
-- smoothed frame time and over SPIKE_MIN_S), unless the nearest wanted chunk is within SPIKE_NEAR_M (needed now).
-- Manifest: "spike_factor" (0 = off). The skyline waits the same way.
M.SPIKE_FACTOR = 1.4
M.SPIKE_MIN_S = 0.025
M.SPAWN_MAX_DT_S = 0.025
M.SPIKE_COOLDOWN_S = 0.20
M.MAX_DT_SKIP_STREAK = 4
M.MAX_SPIKE_SKIP_STREAK = 6
M.NEAR_MAX_SPAWNS = 2
M.NEAR_CHECK_BUDGET_MS = 12
M.SPIKE_NEAR_M = 600
-- Speed-adaptive catch-up (round80/round81): above FAST_SPEED_MS (~126 km/h), check twice as often (0.05 s)
-- at 1 chunk per check (= 20 chunks/s without ever stacking two .cdae spawns in the same frame),
-- and keep spawning chunks within FAST_SPIKE_NEAR_M ahead even right after a terrain-block hitch.
M.FAST_SPEED_MS = 35
M.FAST_CHECK_S = 0.05
M.FAST_MAX_SPAWNS = 1
M.FAST_MAX_DT_S = 0.022
M.FAST_SPIKE_NEAR_M = 1200
M.SWAP_NEAR_M = 300          -- a chunk nearer than this does not wait for a ground block swap's quiet frames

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
local slowLogged = 0
local budgetSet = false
local avgDt = nil            -- smoothed frame time (s), for the frame-aware spawning
local lastSpeed = 0          -- last measured vehicle speed (m/s), for speed-adaptive catch-up
local spikeCooldown = 0      -- hold-off timer (s) after a slow spawn or spike frame
local dtSkipStreak = 0       -- consecutive dt > SPAWN_MAX_DT_S skips (prevents starvation at ~35 fps)
local spikeSkipStreak = 0    -- consecutive spike/cooldown skips beyond nearThresh (prevents starvation)
local justSpawned = false    -- true after spawnChunk() so its own frame time does not trip spikeCooldown
-- Hand-built landmark models (scripts/vilnius_landmark_models.py, 2026-12-10: Baltasis tiltas): landmarks_manifest.json
-- beside the chunks lists .cdae shapes in the chunks' grid frame. Placed like a chunk, in every mode (static, hybrid,
-- stream), within the manifest's load_radius_m; 'collide' ones use their Colmesh objects (collisionType
-- 'Collision Mesh') and ask the roads' next collision rebuild for them.
M.LM_RADIUS_M = 1500
local lm = { list = nil, loaded = {} }

-- Night windows (2026-12-16): each baked chunk's material carries <mat>_e.dds (scripts/vilnius_night_mask.py: lit
-- office strips, flats and stairwells, shopfronts, in the atlas's own UVs), dark by day (emissiveFactor 0 in
-- main.materials.json). The stock time of day (core_environment.getTimeOfDay().time, 0 = noon) is polled every
-- NIGHT_POLL_S: the glow ramps in from NIGHT_ON (~17:00) and out until NIGHT_OFF (~07:00), smoothstep over
-- NIGHT_RAMP, in NIGHT_STEPS steps; a loaded chunk's material is set (flush + reload) only when its step changes, at
-- most NIGHT_PER_UPDATE a frame, so a dusk costs a few dozen material reloads spread over the ramp. Both
-- emissiveFactor (the map carries the warm / cool colour) and emissiveIntensityNits follow the level. Only materials
-- whose emissiveMap is set are touched (a bare emissiveFactor would light the whole wall).
M.NIGHT_POLL_S = 2.0
M.NIGHT_ON = 0.21
M.NIGHT_OFF = 0.79
M.NIGHT_RAMP = 0.04          -- (of a day: ~58 min of dusk and of dawn)
M.NIGHT_NITS = 60            -- (nightlights.lua: the French houses' lit glass 60, the facade sheet's windows 200)
M.NIGHT_STEPS = 16
M.NIGHT_PER_UPDATE = 2
M.NIGHT_SHARED = 'vilnius_gf_openings'   -- the ground-floor strips' one sheet (scripts/vilnius_ground_floor.py)
-- The modelled shop rooms (scripts/vilnius_shop_rooms.py): their lamps are on by day as well, brighter then (the eye is
-- used to daylight), and come down to ROOM_NITS at night.
M.NIGHT_ROOMS = 'vilnius_gf_rooms'
M.ROOM_NITS = 90
M.ROOM_NITS_DAY = 400
local night = { since = 1e9, q = 0, applied = {}, hasMap = {}, errors = 0 }

-- Pure: the glow level (0 .. 1) at the stock time of day t (0 = noon, 0.5 = midnight).
function M.nightLevel(t)
  if type(t) ~= 'number' then return 0 end
  t = t % 1
  if t <= M.NIGHT_ON or t >= M.NIGHT_OFF then return 0 end
  local function ss(x)
    x = math.max(0, math.min(1, x))
    return x * x * (3 - 2 * x)
  end
  return math.min(ss((t - M.NIGHT_ON) / M.NIGHT_RAMP), ss((M.NIGHT_OFF - t) / M.NIGHT_RAMP))
end

local function nightTarget()
  local env = rawget(_G, 'core_environment')
  if type(env) ~= 'table' or type(env.getTimeOfDay) ~= 'function' then return 0 end
  local ok, tod = pcall(env.getTimeOfDay)
  if not ok or type(tod) ~= 'table' then return 0 end
  return math.floor(M.nightLevel(tod.time) * M.NIGHT_STEPS + 0.5) / M.NIGHT_STEPS
end

local function chunkMat(c)
  if c.mat == nil then
    local base = tostring(c.file):match('([^/]+)%.c?dae$') or ''
    c.mat = (base:gsub('^vilnius_chunk', 'vilnius_baked'))
  end
  return c.mat
end

-- Pure: glow factor and nits of a material at level q.
function M.nightGlow(name, q)
  if name == M.NIGHT_ROOMS then return 1, M.ROOM_NITS_DAY + (M.ROOM_NITS - M.ROOM_NITS_DAY) * q end
  return q, q > 0 and M.NIGHT_NITS * q or -1
end

-- The level q onto one material; false when it is not there (yet).
local function nightApply(name, q)
  local m = scenetree.findObject(name)
  if not m then return false end
  local ok = pcall(function()
    if night.hasMap[name] == nil then
      local em = m:getField('emissiveMap', 0)
      night.hasMap[name] = type(em) == 'string' and em ~= ''
    end
    if not night.hasMap[name] then return end
    local f, nits = M.nightGlow(name, q)
    m:setField('emissiveFactor', 0, string.format('%.3f %.3f %.3f', f, f, f))
    m:setField('emissiveIntensityNits', 0, tostring(nits))
    m:flush()
    m:reload()
  end)
  if not ok then night.errors = night.errors + 1 end
  return true
end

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

local function readVilniusSettings()
  local paths = { '/settings/vilnius_settings.json', M.BASE_VFS .. '/vilnius_settings.json' }
  for _, p in ipairs(paths) do
    if FS:fileExists(p) then
      local ok, raw = pcall(jsonDecode, readFile(p) or '')
      if ok and type(raw) == 'table' then
        return type(raw.settings) == 'table' and raw.settings or raw
      end
    end
  end
  return {}
end

local function listFileSet(dir)
  if not FS or not FS.findFiles then return nil end
  local ok, files = pcall(FS.findFiles, FS, dir, '*', 0, true, false)
  if not ok or type(files) ~= 'table' or #files == 0 then return nil end
  local set = {}
  for _, p in ipairs(files) do
    set[p] = true
    if p:sub(1, 1) ~= '/' then set['/' .. p] = true end
  end
  return set
end

local function loadManifest()
  local man = readManifest() or {}
  local vs = readVilniusSettings()
  chunks = {}
  cfg = { radius = M.LOAD_RADIUS_M, aheadS = M.AHEAD_S, aheadMax = M.AHEAD_MAX_M, aheadR = M.AHEAD_RADIUS_M,
          skyMin = M.LOAD_RADIUS_M, skyFar = M.SKY_FAR_M }
  if type(man.chunks) ~= 'table' then return end
  streamMode = man.stream_mode and true or false
  cfg = {
    radius = num(vs.load_radius_m or vs.view_distance_m, num(man.load_radius_m, M.LOAD_RADIUS_M)),
    aheadS = num(man.ahead_s, M.AHEAD_S),
    aheadMax = num(man.ahead_max_m, M.AHEAD_MAX_M),
    aheadR = num(man.ahead_radius_m, M.AHEAD_RADIUS_M),
  }
  cfg.behindR = num(vs.behind_radius_m, num(man.behind_radius_m, M.BEHIND_RADIUS_M))
  cfg.maxSpawns = math.max(1, math.floor(num(man.max_spawns_per_check, M.MAX_SPAWNS_PER_CHECK)))
  cfg.checkS = num(man.check_s, M.CHECK_S)
  cfg.farBudget = num(man.far_budget_ms, M.FAR_BUDGET_MS)
  cfg.spikeFactor = num(man.spike_factor, M.SPIKE_FACTOR)
  cfg.skyMin = num(vs.skyline_min_m, num(man.skyline_min_m, cfg.radius))
  cfg.skyFar = num(vs.skyline_far_m, num(man.skyline_far_m, M.SKY_FAR_M))
  if streamMode then return end
  local defSize = num(man.chunk_size_m, 500)
  local avail = listFileSet(M.BASE_VFS)
  for _, ch in ipairs(man.chunks) do
    local o = ch.origin_m
    if type(o) == 'table' and o[1] and o[2] and ch.file then
      local sz = num(ch.chunk_size_m, defSize)
      local shapePath = M.BASE_VFS .. '/' .. tostring(ch.file)
      if (avail and avail[shapePath]) or (not avail and FS:fileExists(shapePath)) then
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
  local grid = {}
  for i, ch in ipairs(chunks or {}) do
    local gx0, gx1 = math.floor(ch.x0 / 500), math.floor((ch.x1 - 1e-3) / 500)
    local gy0, gy1 = math.floor(ch.y0 / 500), math.floor((ch.y1 - 1e-3) / 500)
    for gx = gx0, gx1 do
      for gy = gy0, gy1 do
        local key = gx .. '_' .. gy
        local bucket = grid[key]
        if not bucket then bucket = {}; grid[key] = bucket end
        bucket[#bucket + 1] = i
      end
    end
  end
  local skyAvail = listFileSet(M.BASE_VFS .. '/skyline')
  for _, c in ipairs(man.cells) do
    local o, sz = c.origin_m, num(c.size_m, 500)
    if type(o) == 'table' and o[1] and o[2] and c.file then
      local s = { file = M.BASE_VFS .. '/' .. tostring(c.file), x0 = o[1], y0 = o[2], x1 = o[1] + sz, y1 = o[2] + sz, ov = {} }
      if (skyAvail and skyAvail[s.file]) or (not skyAvail and FS:fileExists(s.file)) then
        local seen = {}
        local gx0, gx1 = math.floor(s.x0 / 500), math.floor((s.x1 - 1e-3) / 500)
        local gy0, gy1 = math.floor(s.y0 / 500), math.floor((s.y1 - 1e-3) / 500)
        for gx = gx0, gx1 do
          for gy = gy0, gy1 do
            local bucket = grid[gx .. '_' .. gy]
            if bucket then
              for _, i in ipairs(bucket) do
                if not seen[i] then
                  seen[i] = true
                  local ch = chunks[i]
                  if ch.x1 > s.x0 and ch.x0 < s.x1 and ch.y1 > s.y0 and ch.y0 < s.y1 then
                    s.ov[#s.ov + 1] = i
                  end
                end
              end
            end
          end
        end
        sky[#sky + 1] = s
      end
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
  local t0 = os.clockhp and os.clockhp() or os.clock()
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
  justSpawned = true
  local ms = ((os.clockhp and os.clockhp() or os.clock()) - t0) * 1000
  local rm = roadsMod()
  if rm and rm.noteHeavySpawn then pcall(rm.noteHeavySpawn) end
  if ms > M.SLOW_SPAWN_MS then
    if slowLogged < M.SLOW_LOG_MAX then
      slowLogged = slowLogged + 1
      log('W', 'beamngEarth', string.format('vilniuslod2: slow chunk spawn %.0f ms (%s)', ms, tostring(c.file):match('[^/]+$') or '?'))
    end
  end
  return ms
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
local function updateSky(x, y, spike)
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
  if spike then return end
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
  local matSeen = {}
  for _, e in ipairs(man.landmarks) do
    -- (an entry's own materials file, e.g. the Neris quay's: loaded once)
    if e.materials and not matSeen[e.materials] then
      matSeen[e.materials] = true
      local mp = M.BASE_VFS .. '/' .. tostring(e.materials)
      if FS:fileExists(mp) then pcall(loadJsonMaterialsFile, mp) end
    end
    local o, sz = e.origin_m, num(e.size_m, 500)
    local f = e.file and (M.BASE_VFS .. '/' .. tostring(e.file)) or nil
    if type(o) == 'table' and o[1] and o[2] and f and FS:fileExists(f) then
      lm.list[#lm.list + 1] = { file = f, id = e.id, collide = e.collide and true or false,
                                radius = num(e.radius_m, lm.radius),
                                x0 = o[1], y0 = o[2], x1 = o[1] + sz, y1 = o[2] + sz }
    end
  end
  if #lm.list > 0 then
    log('I', 'beamngEarth', string.format('vilniuslod2: %d landmark models, shown within %.0f m', #lm.list, lm.radius))
  end
end

local function spawnLandmark(i)
  local c = lm.list[i]
  local t0 = os.clock()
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
      if pos and pos.x and pos.y then
        pcall(r.markCollisionDirty, pos.x, pos.y)
      else
        pcall(r.markCollisionDirty)
      end
    else
      pcall(function() be:reloadCollision() end)
    end
  end
  local ms = (os.clock() - t0) * 1000
  if ms > 20 then
    log('W', 'beamngEarth', string.format('vilniuslod2: slow landmark spawn %.1f ms (%s)', ms, tostring(c.file)))
  end
end

local function despawnLandmark(i)
  local id = lm.loaded[i]
  lm.loaded[i] = nil
  local o = id and scenetree.findObjectById(id)
  if o then
    local t0 = os.clock()
    pcall(function() o:delete() end)
    local ms = (os.clock() - t0) * 1000
    if ms > 20 then
      log('W', 'beamngEarth', string.format('vilniuslod2: slow landmark despawn %.1f ms (id=%s)', ms, tostring(id)))
    end
  end
end

local function updateLandmarks(x, y, spike)
  if not lm.list then return end
  for i, c in ipairs(lm.list) do
    local d = boxDist(c, x, y)
    if lm.loaded[i] then
      if d > c.radius + M.UNLOAD_EXTRA_M then despawnLandmark(i) end
    elseif d <= c.radius and (not spike or d < M.SPIKE_NEAR_M) then
      spawnLandmark(i)
      return              -- (one spawn a check, as the chunks)
    end
  end
end

-- Highway Streaming Mode (vilniushighway.lua) and the ground block swaps' quiet frames; nil: the module is not there.
local hwMod = nil
local function highwayMod()
  if hwMod == nil then
    local ok, m = pcall(require, 'beamngEarth/vilniushighway')
    hwMod = ok and type(m) == 'table' and m or false
  end
  return hwMod or nil
end
local function fastNow() return lastSpeed >= M.FAST_SPEED_MS or (hwMod and hwMod.active) or false end
M.JUMP_FACTOR = 4            -- chunks this many times the unload distance away (a teleport) all go at once
local gone = {}              -- chunks to delete: { i, how many times its unload distance it is away }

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
    local dirx, diry, dist, speed = 0, 0, 0, 0
    if v then
      local sp = math.sqrt(v.x * v.x + v.y * v.y)
      speed = sp
      if sp > 2 then dirx, diry, dist = v.x / sp, v.y / sp, sp * cfg.aheadS end
    end
    if dist == 0 then
      local okD, d = pcall(function() return veh:getDirectionVector() end)
      if okD and d then
        local l = math.sqrt(d.x * d.x + d.y * d.y)
        if l > 1e-3 then dirx, diry = d.x / l, d.y / l end
      end
    end
    local moving = dist >= M.BEHIND_MIN_SPEED * cfg.aheadS
    dist = math.min(cfg.aheadMax, math.max(M.AHEAD_MIN_M, dist))
    ax, ay = vx0 + dirx * dist, vy0 + diry * dist
    return x, y, vx0, vy0, ax, ay, moving and dirx or nil, moving and diry or nil, speed
  end
  return x, y, x, y, x, y, nil, nil, 0
end

-- Is chunk c behind a moving car at (vx, vy) heading (hx, hy), farther than the behind radius? (nil heading: no)
local function farBehind(c, vx, vy, hx, hy)
  if not hx or not cfg.behindR or cfg.behindR <= 0 then return false end
  local cx, cy = 0.5 * (c.x0 + c.x1) - vx, 0.5 * (c.y0 + c.y1) - vy
  local l = math.sqrt(cx * cx + cy * cy)
  if l < 1 then return false end
  return (cx * hx + cy * hy) / l < M.BEHIND_COS and boxDist(c, vx, vy) > cfg.behindR
end

-- Night windows: poll the time of day, then bring the loaded chunks' materials to its step a few a frame.
local function nightUpdate(fdt)
  night.since = night.since + fdt
  if night.since >= M.NIGHT_POLL_S then
    night.since = 0
    night.q = nightTarget()
  end
  local q, n = night.q, 0
  for i in pairs(loaded) do
    local name = chunks[i] and chunkMat(chunks[i]) or ''
    if name ~= '' and (night.applied[name] or 0) ~= q then   -- (unset: its materials.json's 0)
      nightApply(name, q)            -- (no such material: none will come, the materials load once)
      night.applied[name] = q
      n = n + 1
      if n >= M.NIGHT_PER_UPDATE then break end
    end
  end
  local shared = M.NIGHT_SHARED
  if n == 0 and next(lm.loaded) and (night.applied[shared] or 0) ~= q then
    nightApply(shared, q)
    night.applied[shared] = q
  elseif n == 0 and next(lm.loaded) and night.applied[M.NIGHT_ROOMS] ~= q and nightApply(M.NIGHT_ROOMS, q) then
    night.applied[M.NIGHT_ROOMS] = q
  end
end

function M.nightState()
  local lit, total = 0, 0
  for name, has in pairs(night.hasMap) do
    total = total + 1
    if has then lit = lit + 1 end
  end
  return { level = night.q, withMap = lit, checked = total, errors = night.errors }
end

local _want = {}
local _wantPool = {}
local function _wantCmp(a, b) return a.d < b.d end

function M.update(dt)
  if not origin or not chunks then return end
  local fdt = dt or 0
  nightUpdate(fdt)
  if spikeCooldown > 0 then spikeCooldown = math.max(0, spikeCooldown - fdt) end
  local spike = false
  if justSpawned then
    justSpawned = false
  elseif fdt > 0 then
    local f = cfg.spikeFactor == nil and M.SPIKE_FACTOR or cfg.spikeFactor
    spike = f > 0 and avgDt ~= nil and fdt > M.SPIKE_MIN_S and fdt > f * avgDt
    if spike then spikeCooldown = math.max(spikeCooldown, M.SPIKE_COOLDOWN_S) end
    avgDt = avgDt and (avgDt * 0.9 + math.min(fdt, 0.25) * 0.1) or fdt
  end
  local baseCheckS = cfg.checkS or M.CHECK_S
  local hw = highwayMod()
  local checkInterval = fastNow() and math.min(baseCheckS, M.FAST_CHECK_S) or baseCheckS
  sinceCheck = sinceCheck + fdt
  if sinceCheck < checkInterval then return end
  sinceCheck = 0
  local x, y, vx, vy, ax, ay, hx, hy, sp = viewer()
  if not x then return end
  lastSpeed = sp or 0
  updateLandmarks(x, y, spike)
  if streamMode or #chunks == 0 then
    updateSky(x, y, spike)
    return
  end
  local want = _want
  local nWant = 0
  for k = #gone, 1, -1 do gone[k] = nil end
  for i, c in ipairs(chunks) do
    local d = boxDist(c, x, y)
    local da = segDist(c, vx, vy, ax, ay)
    local behind = hx and farBehind(c, vx, vy, hx, hy)
    if (d <= cfg.radius or da <= cfg.aheadR) and not behind then
      -- (the corridor ahead first: a chunk on it ranks as if half as far; a chunk behind a moving car last)
      if not loaded[i] then
        local key = math.min(d, da <= cfg.aheadR and da * 0.5 or math.huge)
        if hx and d > 0 then
          local cx, cy = 0.5 * (c.x0 + c.x1) - vx, 0.5 * (c.y0 + c.y1) - vy
          if cx * hx + cy * hy < 0 then key = key * 1.5 end
        end
        nWant = nWant + 1
        local e = _wantPool[nWant]
        if e then e.i = i; e.d = key; e.rawDist = d else e = { i = i, d = key, rawDist = d }; _wantPool[nWant] = e end
        want[nWant] = e
      end
    elseif loaded[i] and ((d > cfg.radius + M.UNLOAD_EXTRA_M and da > cfg.aheadR + M.UNLOAD_EXTRA_M)
        or (behind and boxDist(c, vx, vy) > cfg.behindR + M.UNLOAD_EXTRA_M)) then
      -- (how far past its unload distance: the nearest of the rules it is out by)
      local over = d / (cfg.radius + M.UNLOAD_EXTRA_M)
      if behind then over = math.max(over, boxDist(c, vx, vy) / (cfg.behindR + M.UNLOAD_EXTRA_M)) end
      if over >= M.JUMP_FACTOR then despawnChunk(i) else gone[#gone + 1] = { i, over } end
    end
  end
  -- One chunk a check, the farthest first; in highway mode only past KEEP_FACTOR times the distance, and none in the
  -- frames round a ground block swap
  if #gone > 0 and not (hw and hw.afterSwap()) then
    local far = gone[1]
    for k = 2, #gone do if gone[k][2] > far[2] then far = gone[k] end end
    if not (hw and hw.active) or far[2] > hw.KEEP_FACTOR then despawnChunk(far[1]) end
  end
  for k = nWant + 1, #want do want[k] = nil end
  table.sort(want, _wantCmp)
  local nearThresh = fastNow() and M.FAST_SPIKE_NEAR_M or M.SPIKE_NEAR_M
  local dtHot = fdt > M.SPAWN_MAX_DT_S
  local skipForDt = dtHot and (fdt > 1.15 * (avgDt or 0.016) or dtSkipStreak < M.MAX_DT_SKIP_STREAK)
  if hw and hw.afterSwap() and #want > 0 and want[1].rawDist > M.SWAP_NEAR_M then
    updateSky(x, y, true)
    return
  end
  local gated = (spike or spikeCooldown > 0 or skipForDt) and #want > 0 and want[1].rawDist > nearThresh
  if gated and spikeSkipStreak < M.MAX_SPIKE_SKIP_STREAK then
    spikeSkipStreak = spikeSkipStreak + 1
    if skipForDt then dtSkipStreak = dtSkipStreak + 1 end
    updateSky(x, y, true)
    return
  end
  dtSkipStreak = 0
  spikeSkipStreak = 0
  if #want > 0 and want[1].rawDist > nearThresh then      -- (perf_round1: not in the frame of a collision rebuild)
    local rm = roadsMod()
    local okR, age = false, nil
    if rm and rm.msSinceReload then okR, age = pcall(rm.msSinceReload) end
    if okR and type(age) == 'number' and age < M.RELOAD_SKIP_MS then
      updateSky(x, y, true)
      return
    end
  end
  local maxSpawns = cfg.maxSpawns or M.MAX_SPAWNS_PER_CHECK
  if #want > 0 and want[1].rawDist <= nearThresh then
    maxSpawns = math.max(maxSpawns, M.NEAR_MAX_SPAWNS)
  elseif fastNow() and not spike and not dtHot and (not avgDt or avgDt <= M.FAST_MAX_DT_S) then
    maxSpawns = math.max(maxSpawns, M.FAST_MAX_SPAWNS)
  end
  local spentMs = 0
  for k = 1, math.min(#want, maxSpawns) do
    if k > 1 and (want[k].rawDist > nearThresh or spentMs >= M.NEAR_CHECK_BUDGET_MS) then break end
    spentMs = spentMs + (spawnChunk(want[k].i) or 0)
    if hw then hw.noteSpawn() end
  end
  updateSky(x, y, spike or spikeCooldown > 0 or dtHot)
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
  if not budgetSet and (cfg.farBudget or 0) > 0 then
    budgetSet = true
    local core = rawget(_G, 'beamngEarth_core')
    if core and core.setFarBudget then
      local ok, v = pcall(core.setFarBudget, cfg.farBudget)
      if ok then log('I', 'beamngEarth', string.format('vilniuslod2: streaming budget %.1f ms/frame', tonumber(v) or 0)) end
    end
  end
  sinceCheck = cfg.checkS or M.CHECK_S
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
  lastSpeed = 0
  spikeCooldown = 0
  dtSkipStreak = 0
  spikeSkipStreak = 0
  justSpawned = false
  streamMode = false
  night.applied = {}         -- (a new level loads the materials afresh: dark again)
  night.hasMap = {}
  night.since = 1e9
end

return M
