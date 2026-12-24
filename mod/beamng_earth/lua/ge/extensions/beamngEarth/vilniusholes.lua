-- Terrain cut-outs for the Vilnius landmarks (2026-12-22, CUP garage + tunnel).
--
-- The CUP garage stands in a hillside: the engine's ground runs through its lower floors and tunnel, and the road tile
-- there brings a solid box over the whole building. Both are cleared here, in the mod, so nothing on the server is
-- re-baked: levels/beamng_earth/art/shapes/vilnius_lod2/terrain_holes.json (scripts/vilnius_landmark_models.py) lists
--   holes: polygons [lat, lon] whose terrain squares become holes (layer 255, as the server's own edge holes),
--   paint: polygons whose squares take a material the block already lists,
--   fill: polygons whose holes are closed with a material (2026-12-23, Gelezinio Vilko tunnel: the server's own holes
--     over a tunnel roof; its heights are the ground's there). First fill, then paint, then holes,
--   tiles: { [road tile key] = { drop = parts, props = { {x, y}, ... } } }: parts our own models replace.
-- terrain.swap / reswap get a patched copy of the block's .ter (only for a block a polygon lies in: elsewhere a
-- distance test and nothing else). Whatever fails, the original file is used and the reason logged once.
-- Started by vilniushooks.lua; core.lua's commitAnchor tells the anchor (M.noteAnchor). Off: M.ON = false.
local M = {}

local LOGTAG = 'beamngEarth'
local JSON = '/levels/beamng_earth/art/shapes/vilnius_lod2/terrain_holes.json'
local HOLE = 255
local byte, char, sub, floor = string.byte, string.char, string.sub, math.floor

M.ON = true
M.PROP_M = 0.4            -- a street prop this near to a listed point is dropped
M.stats = { patched = 0, holes = 0, painted = 0, ms = 0, tiles = 0, props = 0, failed = 0 }

local spec = nil          -- terrain_holes.json (false: none)
local anchor = nil        -- geodesy anchor of the frame the next block is placed in
local polys = nil         -- the polygons in that frame
local copies = {}         -- { [patched copy] = true }: made and not removed yet
local installed = nil     -- the copy the terrain block has now
local warned = {}
local cuts = {}             -- copies made ahead (M.precut), oldest first: { key, path, out, co, done, holes, painted }

local function warn(key, text)
  if warned[key] then return end
  warned[key] = true
  log('W', LOGTAG, 'vilniusholes: ' .. text)
end

local function readBin(path)
  local f = io.open(path, 'rb')
  if not f then return nil end
  local d = f:read('*all')
  f:close()
  return d
end

local function writeBin(path, data)
  local f = io.open(path, 'wb')
  if not f then return false end
  local ok = f:write(data)
  f:close()
  return ok and true or false
end

local function load()
  if spec == nil then
    local ok, d = pcall(function() return jsonDecode(readFile(JSON) or '') end)
    spec = ok and type(d) == 'table' and d or false
    if not spec then warn('json', 'no terrain_holes.json, nothing is cut') end
  end
  return spec
end

-- The frame of the blocks to come (core.lua commitAnchor, before the block is loaded).
function M.noteAnchor(lat, lon)
  lat, lon = tonumber(lat), tonumber(lon)
  if not lat or not lon then return end
  if anchor and anchor.vhLat == lat and anchor.vhLon == lon then return end
  anchor = require('beamngEarth/geodesy').newAnchor(lat, lon)
  anchor.vhLat, anchor.vhLon = lat, lon
  polys = nil
end

local function polygons()
  if polys then return polys end
  local out = {}
  for _, kind in ipairs({ 'fill', 'paint', 'holes' }) do       -- (a hole wins)
    for _, p in ipairs(type(spec[kind]) == 'table' and spec[kind] or {}) do
      local q = { hole = kind == 'holes', fill = kind == 'fill', material = p.material, n = #p.poly, x = {}, y = {},
        x0 = math.huge, y0 = math.huge, x1 = -math.huge, y1 = -math.huge }
      for i, ll in ipairs(p.poly) do
        local x, y = anchor:geodeticToEnu(ll[1], ll[2], 0)
        q.x[i], q.y[i] = x, y
        q.x0, q.x1 = math.min(q.x0, x), math.max(q.x1, x)
        q.y0, q.y1 = math.min(q.y0, y), math.max(q.y1, y)
      end
      out[#out + 1] = q
    end
  end
  polys = out
  return out
end

-- The spans of x where the horizontal line at y is inside q: { x0, x1, x0, x1, ... }.
local function crossings(q, y)
  local xs, j = {}, q.n
  for i = 1, q.n do
    local ya, yb = q.y[j], q.y[i]
    if (ya > y) ~= (yb > y) then
      xs[#xs + 1] = q.x[j] + (y - ya) / (yb - ya) * (q.x[i] - q.x[j])
    end
    j = i
  end
  table.sort(xs)
  return xs
end

-- Pure: the squares q touches, row by row: cells[row] = { [col] = true }. A square (i, j) spans samples i..i+1, j..j+1
-- of the block at (x, y), sq m apart. Every square with any part of q in it counts: the area's rows (the span of its
-- lines at the row's two edges and at each corner of q inside the row), and the outline itself.
function M.squares(q, x, y, sq, n)
  local cells = {}
  local function mark(j, xa, xb)
    if j < 0 or j > n - 2 then return end
    local a, b = math.max(0, floor((xa - x) / sq)), math.min(n - 2, floor((xb - x) / sq))
    if a > b then return end
    local row = cells[j]
    if not row then row = {}; cells[j] = row end
    for i = a, b do row[i] = true end
  end
  local j0, j1 = math.max(0, floor((q.y0 - y) / sq)), math.min(n - 2, floor((q.y1 - y) / sq))
  for j = j0, j1 do
    for _, yy in ipairs({ y + j * sq, y + (j + 1) * sq }) do
      local xs = crossings(q, yy)
      for k = 1, #xs - 1, 2 do mark(j, xs[k], xs[k + 1]) end
    end
  end
  local p = q.n
  for i = 1, q.n do                                   -- the outline, cut at every row line it crosses
    local ax, ay, bx, by = q.x[p], q.y[p], q.x[i], q.y[i]
    if ay > by then ax, ay, bx, by = bx, by, ax, ay end
    for j = floor((ay - y) / sq), floor((by - y) / sq) do
      local t0, t1 = 0, 1
      if by > ay then
        t0 = math.max(0, (y + j * sq - ay) / (by - ay))
        t1 = math.min(1, (y + (j + 1) * sq - ay) / (by - ay))
      end
      if t0 <= t1 then
        local xa, xb = ax + (bx - ax) * t0, ax + (bx - ax) * t1
        mark(j, math.min(xa, xb), math.max(xa, xb))
      end
    end
    p = i
  end
  return cells
end

local function u32(s, p)
  local a, b, c, d = byte(s, p, p + 3)
  if not d then return nil end
  return a + b * 256 + c * 65536 + d * 16777216
end

-- Pure: the .ter bytes d of the block at (x, y) with the polygons applied, or nil, reason.
-- (.ter 9: u8 version, u32 size, size^2 u16 heights, size^2 u8 layers from the south-west, u32 count, names)
-- pause: called between pieces of the work (M.precut's slices), nil: all at once.
function M.patch(d, qs, x, y, sq, pause)
  if type(d) ~= 'string' or byte(d, 1) ~= 9 then return nil, 'not a version 9 .ter' end
  local n = u32(d, 2)
  if not n or n < 64 or n > 16384 then return nil, 'odd size ' .. tostring(n) end
  local base = 5 + 2 * n * n                           -- (bytes before the layer map)
  local p = base + n * n + 1
  local count = u32(d, p)
  if not count or count > 254 then return nil, 'no material list' end
  p = p + 4
  local index = {}
  for i = 0, count - 1 do
    local len = byte(d, p)
    if not len or p + len > #d then return nil, 'short material list' end
    index[sub(d, p + 1, p + len)] = i
    p = p + 1 + len
  end
  local rows, holes, painted = {}, 0, 0
  for _, q in ipairs(qs) do
    local v = q.hole and HOLE or index[q.material] or (q.fill and 0) or nil
    if v then
      if pause then pause() end
      for j, cols in pairs(M.squares(q, x, y, sq, n)) do
        if pause then pause() end
        local row = rows[j]
        if not row then
          row = {}
          local at = base + j * n
          for a = 1, n, 256 do
            local part = { byte(d, at + a, at + math.min(a + 255, n)) }
            for k = 1, #part do row[a + k - 1] = part[k] end
          end
          rows[j] = row
        end
        for i in pairs(cols) do
          local now = row[i + 1]
          if q.fill and now == HOLE or not q.fill and now ~= HOLE and now ~= v then
            row[i + 1] = v
            if q.hole then holes = holes + 1 else painted = painted + 1 end
          end
        end
      end
    end
  end
  if holes + painted == 0 then return nil, 'nothing' end
  local order = {}
  for j in pairs(rows) do order[#order + 1] = j end
  table.sort(order)
  local out, at = {}, 1
  for _, j in ipairs(order) do
    if pause then pause() end
    local s = base + j * n
    out[#out + 1] = sub(d, at, s)
    for a = 1, n, 256 do out[#out + 1] = char(unpack(rows[j], a, math.min(a + 255, n))) end
    at = s + n + 1
  end
  out[#out + 1] = sub(d, at)
  if pause then pause() end
  local r = table.concat(out)
  if #r ~= #d then return nil, 'size changed' end
  return r, nil, holes, painted
end

local function removeCopy(path)
  pcall(function() if FS:fileExists(path) then FS:removeFile(path) end end)
end

-- The copies of earlier blocks go, not the one the terrain has.
local function clean()
  for c in pairs(copies) do
    local ahead = false
    for _, e in ipairs(cuts) do if e.out == c then ahead = true end end
    if c ~= installed and not ahead then removeCopy(c); copies[c] = nil end
  end
end

-- The polygons in the block at (x, y), nil: none (or no block size).
local function inBlock(sq, x, y)
  local size = (tonumber(require('beamngEarth/terrain').SIZE) or 1024) * (sq or 0)
  if size <= 0 or not x or not y then return nil end
  local qs = {}
  for _, q in ipairs(polygons()) do
    if q.x1 > x and q.x0 < x + size and q.y1 > y and q.y0 < y + size then qs[#qs + 1] = q end
  end
  return #qs > 0 and qs or nil
end

-- Cut ahead (2026-12-23, the swap's hitch: 19-31 ms of it was this file's work): a block's message starts its copy,
-- made in slices of SLICE_MS a frame (core.lua: precut, precutStep); the swap takes it, or finishes it there and then
-- if it comes first. Its own name (_vp), so it is never the file the swap frame's own copies (_vh, _vi) are.
M.SLICE_MS = 1.5
M.CUTS_MAX = 2
M.PIECE = 262144
M.stats.ahead, M.stats.taken, M.stats.finished = 0, 0, 0

local function clock()
  local ok, sw = pcall(require, 'beamngEarth/stopwatch')
  return ok and type(sw) == 'table' and sw.new and sw.new() or function() return 0 end
end

local function cutKey(path, sq, x, y)
  return string.format('%s|%.3f|%.2f|%.2f|%.7f|%.7f', path, sq, x, y, anchor.vhLat, anchor.vhLon)
end

local function forget(i)
  local e = table.remove(cuts, i)
  if e and e.out and e.out ~= installed then removeCopy(e.out); copies[e.out] = nil end
end

local function cutWork(e, qs, sq, x, y)
  local pause = function() if not e.whole then coroutine.yield() end end
  local f = io.open(e.path, 'rb')
  if not f then error('cannot read ' .. e.path) end
  local parts = {}
  while true do
    local d = f:read(M.PIECE)
    if not d then break end
    parts[#parts + 1] = d
    pause()
  end
  f:close()
  local r, why, holes, painted = M.patch(table.concat(parts), qs, x, y, sq, pause)
  parts = nil
  if not r then
    if why ~= 'nothing' then error(why .. ': ' .. e.path) end
    e.done = true                                      -- (nothing to cut in it: the original serves)
    return
  end
  pause()
  local out = e.path:gsub('%.ter$', '') .. '_vp.ter'
  e.out, copies[out] = out, true
  local w = io.open(out, 'wb')
  if not w then error('cannot write ' .. out) end
  for at = 1, #r, M.PIECE do
    if not w:write(sub(r, at, at + M.PIECE - 1)) then w:close(); error('cannot write ' .. out) end
    pause()
  end
  w:close()
  if not FS:fileExists(out) then error('cannot write ' .. out) end
  e.done, e.holes, e.painted = true, holes, painted
end

-- One resume of e; false: it failed (the swap then cuts the block itself, as without this).
local function advance(e)
  local ok, err = coroutine.resume(e.co)
  if ok then return true end
  warn('precut', tostring(err))
  for i = #cuts, 1, -1 do if cuts[i] == e then forget(i) end end
  return false
end

function M.precut(path, sq, x, y)
  if not M.ON or type(path) ~= 'string' or not path:find('%.ter$') or not anchor or not load() then return end
  sq = tonumber(sq)
  local qs = inBlock(sq, x, y)
  if not qs or installed == path:gsub('%.ter$', '') .. '_vp.ter' then return end
  local key = cutKey(path, sq, x, y)
  for _, e in ipairs(cuts) do if e.key == key then return end end
  for i = #cuts, 1, -1 do if cuts[i].path == path then forget(i) end end    -- (the same file in another frame)
  while #cuts >= M.CUTS_MAX do forget(1) end
  local e = { key = key, path = path }
  e.co = coroutine.create(function() cutWork(e, qs, sq, x, y) end)
  cuts[#cuts + 1] = e
end

-- A frame's slice of the oldest cut under way.
function M.precutStep()
  for _, e in ipairs(cuts) do
    if not e.done then
      local sw = clock()
      repeat
        if not advance(e) then return end
      until e.done or sw() >= M.SLICE_MS
      if e.done then M.stats.ahead = M.stats.ahead + 1 end
      return
    end
  end
end

-- The copy made ahead for the swap of this block: its file, or false (nothing to cut), or nil (none).
local function takeCut(path, sq, x, y)
  local key = cutKey(path, sq, x, y)
  for i, e in ipairs(cuts) do
    if e.key == key then
      if not e.done then
        e.whole = true
        if not advance(e) or not e.done then return nil end
        M.stats.finished = M.stats.finished + 1
      end
      table.remove(cuts, i)
      if not e.out then return false end
      if not FS:fileExists(e.out) then copies[e.out] = nil; return nil end
      M.stats.taken = M.stats.taken + 1
      M.stats.holes, M.stats.painted = e.holes, e.painted
      return e.out
    end
  end
end

-- The file to give the terrain for the block at (x, y): a patched copy, or path itself.
function M.fileFor(path, sq, x, y)
  if not M.ON or type(path) ~= 'string' or not anchor or not load() then return path end
  sq = tonumber(sq)
  local terrain = require('beamngEarth/terrain')
  local qs = inBlock(sq, x, y)
  if not qs then return path end
  local sw = clock()
  local cut = takeCut(path, sq, x, y)
  if cut ~= nil then
    if cut then
      M.stats.patched, M.stats.ms = M.stats.patched + 1, sw()
      log('I', LOGTAG, string.format('vilniusholes: %d ground squares cut, %d repainted ahead of the swap (%.0f ms in it)',
        M.stats.holes, M.stats.painted, M.stats.ms))
    end
    return cut or path
  end
  local d = readBin(path)
  if not d then M.stats.failed = M.stats.failed + 1; warn('read', 'cannot read ' .. path); return path end
  local r, why, holes, painted = M.patch(d, qs, x, y, sq)
  if not r then
    if why ~= 'nothing' then M.stats.failed = M.stats.failed + 1; warn('patch', why .. ': ' .. path) end
    return path
  end
  -- (the engine skips a file name it already has: a block swapped onto itself takes the other name)
  local stem, tb = path:gsub('%.ter$', ''), terrain.get and terrain.get()
  local out = stem .. '_vh.ter'
  if tb and tb:getField('terrainFile', 0) == out then out = stem .. '_vi.ter' end
  if not writeBin(out, r) or not FS:fileExists(out) then
    M.stats.failed = M.stats.failed + 1
    warn('write', 'cannot write ' .. out)
    return path
  end
  copies[out] = true
  M.stats.patched, M.stats.holes, M.stats.painted = M.stats.patched + 1, holes, painted
  M.stats.ms = sw()
  log('I', LOGTAG, string.format('vilniusholes: %d ground squares cut, %d repainted in %.0f ms', holes, painted, M.stats.ms))
  return out
end

function M.patchTerrain(terrain)
  if type(terrain) ~= 'table' or terrain._vilniusHoles then return end
  terrain._vilniusHoles = true
  local place = nil                                    -- { sq, x, y } of the block in use
  local swap, reswap = terrain.swap, terrain.reswap
  terrain.swap = function(path, sq, maxH, x, y, ...)
    local ok, use = pcall(M.fileFor, path, sq, x, y)
    if not ok then warn('swap', tostring(use)); use = path end
    -- (the same block again, as at a photo change: upstream then imports it afresh, and the copy goes on top)
    local done = swap(use, sq, maxH, x, y, ...)
    if not done and use ~= path then done = swap(path, sq, maxH, x, y, ...); if done then use = path end end
    if done then
      installed = use ~= path and use or nil
      place = { sq, x, y }
      clean()
    end
    return done
  end
  if type(reswap) == 'function' then
    terrain.reswap = function(path)
      local use = path
      if place then
        local ok, r = pcall(M.fileFor, path, place[1], place[2], place[3])
        if ok then use = r else warn('reswap', tostring(r)) end
      end
      local done = reswap(use)
      if done then installed = use ~= path and use or nil; clean() end
      return done
    end
  end
end

-- terrainfiles.lua tells the server which block files are still in use by the block's file name: answered with the
-- server's own name, not our copy's.
function M.patchFiles(files, terrain)
  if type(files) ~= 'table' or files._vilniusHoles then return end
  files._vilniusHoles = true
  local plain = setmetatable({ get = function()
    local tb = terrain.get()
    if not tb then return tb end
    return { getField = function(_, field, i)
      local v = tb:getField(field, i)
      return field == 'terrainFile' and M.originalOf(v) or v
    end }
  end }, { __index = terrain })
  local function named(t) return installed and t == terrain and plain or t end
  local snapshot, release = files.snapshot, files.release
  if type(snapshot) == 'function' then
    files.snapshot = function(st, queue, sid, t) return snapshot(st, queue, sid, named(t)) end
  end
  if type(release) == 'function' then
    files.release = function(st, net, t) return release(st, net, named(t)) end
  end
end

-- The server's name of a patched copy (any other path as it is).
function M.originalOf(path)
  if type(path) ~= 'string' then return path end
  return (path:gsub('_wet_v[hip]%.ter$', '.ter'):gsub('_v[hip]%.ter$', '.ter'))
end

-- The parts of a road tile our models replace taken out of its message (before roads.lua makes them).
function M.trimTile(msg)
  if not M.ON or type(msg) ~= 'table' or not load() then return end
  local t = type(spec.tiles) == 'table' and spec.tiles[msg.key]
  if not t then return end
  if type(msg.data) ~= 'table' then
    local ok, d = pcall(function() return jsonDecode(readFile(msg.path) or '') end)
    if not ok or type(d) ~= 'table' then return end    -- (roads.lua reports it)
    msg.data = d
  end
  local d = msg.data
  for _, what in ipairs(t.drop or {}) do
    d[what] = nil                                      -- (roads.lua frees the part's shape slot itself)
    if type(d.colliders) == 'table' then d.colliders[what] = nil end
  end
  local items = type(d.props) == 'table' and d.props.items
  if type(items) == 'table' and t.props then
    local keep = {}
    for _, r in ipairs(items) do
      local hit = false
      for _, p in ipairs(t.props) do
        local dx, dy = (tonumber(r[2]) or 1e9) - p[1], (tonumber(r[3]) or 1e9) - p[2]
        if dx * dx + dy * dy < M.PROP_M * M.PROP_M then hit = true end
      end
      if hit then M.stats.props = M.stats.props + 1 else keep[#keep + 1] = r end
    end
    d.props.items = keep
  end
  M.stats.tiles = M.stats.tiles + 1
end

function M.patchRoads(roads)
  if type(roads) ~= 'table' or roads._vilniusHoles or type(roads.onGeoTile) ~= 'function' then return end
  roads._vilniusHoles = true
  local orig = roads.onGeoTile
  roads.onGeoTile = function(msg, currentAnchor, a)
    -- (core.lua without our line, after an upstream update: the road tiles tell the frame, for the blocks after)
    if M.anchorFromRoads and type(a) == 'table' then pcall(M.noteAnchor, a.lat, a.lon) end
    local ok, err = pcall(M.trimTile, msg)
    if not ok then warn('tile', tostring(err)) end
    return orig(msg, currentAnchor, a)
  end
end

function M._state() return { anchor = anchor, polys = polys, copies = copies, installed = installed } end   -- (tests)
function M._setSpec(s) spec, polys = s, nil end                                                             -- (tests)

return M
