-- Offline streaming check of vilniuslod2.lua (round50_ram_opt, scripts/qc_memory_budget.py runs it with luajit / lua).
-- Loads the REAL vilniuslod2.lua with stubbed engine calls, feeds it the real manifests (data file written by the QC
-- script: chunks, skyline, landmarks as Lua tables), moves the camera along a path across the city and checks:
--   * no orphans: every TSStatic it creates is deleted again by the time the camera is far away / after M.clear();
--   * bounded: the number of chunk objects alive never exceeds max_chunks (the Old Town's 250 m chunks put ~70-80
--     inside the 1300 m radius + 300 m hysteresis; a leak grows past any bound), and nothing is left alive once the
--     camera has been 60 km away for a minute.
-- Usage: luajit qc_lod2_stream_sim.lua <vilniuslod2.lua> <data.lua> [max_chunks]
local lodPath, dataPath, maxChunks = arg[1], arg[2], tonumber(arg[3] or '120')
local data = dofile(dataPath)

local live, nextId, created, deleted = {}, 1000, 0, 0
local named = {}
function vec3(x, y, z) return { x = x or 0, y = y or 0, z = z or 0 } end
local function newObj(class)
  local o = { class = class, fields = {} }
  function o:setField(k, _, v) self.fields[k] = v end
  function o:setPosition(p) self.pos = p end
  function o:setScale(_) end
  function o:registerObject(name)
    nextId = nextId + 1; self.id = nextId
    if name and name ~= '' then named[name] = self end
    if self.class == 'TSStatic' then live[self.id] = self; created = created + 1 end
  end
  function o:getID() return self.id end
  function o:addObject(_) end
  function o:delete()
    if live[self.id] then live[self.id] = nil; deleted = deleted + 1 end
  end
  return o
end
function createObject(class) return newObj(class) end
scenetree = {
  findObjectById = function(id) return live[id] end,
  findObject = function(name) return named[name] end,
}
FS = { fileExists = function(_, p) return data.files[p] ~= nil end }
function readFile(p) return p end
function jsonDecode(p) return data.files[p] end
function loadJsonMaterialsFile(_) end
function log(_, _, _) end
local cam = vec3(0, 0, 0)
core_camera = { getPosition = function() return cam end }
getPlayerVehicle = nil
MissionGroup = nil

local M = dofile(lodPath)
M.SPIKE_FACTOR = 0
local R = 6378137.0
local lat0, lon0 = M.ORIGIN_LAT, M.ORIGIN_LON
local anchor = { lat = lat0, lon = lon0 }
function anchor:geodeticToEnu(lat, lon, h)
  return math.rad(lon - lon0) * R * math.cos(math.rad(lat0)), math.rad(lat - lat0) * R, h or 0
end
M.ensureAnchor(anchor)

local function chunkCount()
  local n, far = 0, 0
  for _, o in pairs(live) do
    local f = o.fields.shapeName or ''
    if f:find('/vilnius_chunk', 1, true) then n = n + 1 end
  end
  return n
end

-- the path: west -> east through the centre, then north -> south, 30 m/s, a check every 0.1 s
local maxSeen, steps = 0, 0
local function drive(x0, y0, x1, y1)
  local d = math.sqrt((x1 - x0) ^ 2 + (y1 - y0) ^ 2)
  local n = math.floor(d / 3)
  for k = 0, n do
    cam = vec3(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, 0)
    M.update(0.1)
    steps = steps + 1
    local c = chunkCount()
    if c > maxSeen then maxSeen = c end
  end
end
drive(-12000, 0, 12000, 0)
drive(0, 12000, 0, -12000)
-- park far away for a while: everything must go
cam = vec3(60000, 60000, 0)
for _ = 1, 600 do M.update(0.1) end
local afterFar = 0
for _ in pairs(live) do afterFar = afterFar + 1 end
-- back in the centre, then clear(): nothing may be left
cam = vec3(0, 0, 0)
for _ = 1, 400 do M.update(0.1) end
local inCentre = chunkCount()
M.clear()
local afterClear = 0
for _ in pairs(live) do afterClear = afterClear + 1 end
local ok = afterFar == 0 and afterClear == 0 and maxSeen <= maxChunks and inCentre > 0
print(string.format('lod2sim steps=%d created=%d deleted=%d max_chunks_alive=%d (limit %d) centre=%d alive_far=%d alive_after_clear=%d %s',
  steps, created, deleted, maxSeen, maxChunks, inCentre, afterFar, afterClear, ok and 'PASS' or 'FAIL'))
os.exit(ok and 0 or 1)
