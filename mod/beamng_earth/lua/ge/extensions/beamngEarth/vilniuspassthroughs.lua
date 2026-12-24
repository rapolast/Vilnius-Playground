-- Driveable passthroughs under Vilnius buildings (2026-12-22). The server's building collision ("bldcol") stood solid
-- across 500+ gate and courtyard arches (Ausros Vartai: a box filled its arch). scripts/vilnius_passthroughs.py cuts the
-- arches out of the cached road tiles' bldcol meshes and writes the cut copies (same vertex frame) plus
-- vilnius_passthroughs/passthroughs.json { tiles = { [tile key] = { [bldcol meshHash] = file } } }. This module puts
-- the cut copy in place of the server's shape when a road tile's bldcol has the meshHash the copy was made from; any
-- other tile (or a tile the server has since built differently) keeps the server's own collision. No server change.
-- Loaded by scripts/beamng_earth_vilnius/modScript.lua; wraps roads.onGeoTile (notes the meshHash) and roads.geoWalk
-- (the shape a part is made from). Off: M.ON = false. Stats: extensions.beamngEarth_vilniuspassthroughs.stats
local M = {}

M.ON = true
M.MANIFEST = '/levels/beamng_earth/art/shapes/vilnius_passthroughs/passthroughs.json'
M.stats = { swapped = 0, stale = 0 }

local LOGTAG = 'beamngEarth'
local spec = nil          -- the manifest (false: none / unreadable)
local hashes = {}         -- tile key -> its last message's bldcol meshHash
local warned = {}
local checkT = 0

local function load()
  if spec ~= nil then return spec end
  spec = false
  local ok, d = pcall(function() return jsonDecode(readFile(M.MANIFEST) or '') end)
  if ok and type(d) == 'table' and type(d.tiles) == 'table' then
    spec = d
    local n = 0
    for _ in pairs(d.tiles) do n = n + 1 end
    log('I', LOGTAG, string.format('vilniuspassthroughs: cut building collision for %d road tiles (%s)', n,
      tostring(d.made)))
  end
  return spec
end

-- A road tile's message: its bldcol meshHash noted (only for the tiles the manifest lists).
function M.noteTile(msg)
  if not M.ON or type(msg) ~= 'table' or type(msg.key) ~= 'string' or not load() then return end
  if not spec.tiles[msg.key] then return end
  local d = msg.data
  if type(d) ~= 'table' then
    local ok, dd = pcall(function() return jsonDecode(readFile(msg.path) or '') end)
    if not ok or type(dd) ~= 'table' then return end      -- (roads.lua reports it)
    msg.data = dd                                          -- (roads.lua takes it instead of reading the file again)
    d = dd
  end
  local b = d.bldcol
  hashes[msg.key] = type(b) == 'table' and b.meshHash or nil
end

-- The cut copy's shape for geotile t's part `what`, or nil (the server's own).
function M.shapeFor(t, what)
  if what ~= 'bldcol' or not M.ON or type(t) ~= 'table' or not load() then return nil end
  local key = t.gkey
  local e = key and spec.tiles[key]
  if type(e) ~= 'table' then return nil end
  local h = hashes[key]
  local f = h and e[h]
  if not f then
    M.stats.stale = M.stats.stale + 1
    if not warned[key] then
      warned[key] = true
      log('W', LOGTAG, 'vilniuspassthroughs: road tile ' .. tostring(key) .. ' has a new building collision ('
        .. tostring(h) .. '): its arches are solid again until scripts/vilnius_passthroughs.py runs again')
    end
    return nil
  end
  M.stats.swapped = M.stats.swapped + 1
  return (spec.dir or '/levels/beamng_earth/art/shapes/vilnius_passthroughs') .. '/' .. f
end

function M.patchRoads(roads)
  if type(roads) ~= 'table' or roads._vilniusPassthroughs then return end
  if type(roads.onGeoTile) ~= 'function' or type(roads.geoWalk) ~= 'function' then return end
  roads._vilniusPassthroughs = true
  local onGeoTile = roads.onGeoTile
  roads.onGeoTile = function(msg, currentAnchor, a)
    local ok, err = pcall(M.noteTile, msg)
    if not ok then log('W', LOGTAG, 'vilniuspassthroughs: ' .. tostring(err)) end
    return onGeoTile(msg, currentAnchor, a)
  end
  local geoWalk = roads.geoWalk
  roads.geoWalk = function(t, what)
    local w = geoWalk(t, what)
    if w and what == 'bldcol' then
      local ok, s = pcall(M.shapeFor, t, what)
      if ok and s then w.shape = s end
    end
    return w
  end
end

function M.onUpdate(dtReal)
  checkT = checkT - (dtReal or 0)
  if checkT > 0 then return end
  checkT = 0.5
  local r = package.loaded['beamngEarth/roads']
  if r and not r._vilniusPassthroughs then M.patchRoads(r) end   -- (a reloaded roads module: wrapped again)
end

function M.onClientEndMission()
  hashes, warned = {}, {}
end

function M._state() return { spec = spec, hashes = hashes } end                 -- (tests)
function M._reset() spec, hashes, warned = nil, {}, {} end                       -- (tests)

return M
