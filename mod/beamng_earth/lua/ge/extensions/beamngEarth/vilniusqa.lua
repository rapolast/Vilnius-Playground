-- Vilnius QA snapshot (2026-12-10, round 39): one key press while driving saves everything useful for a bug
-- report into one folder in the BeamNG user folder:
--   vilnius_qa/<date>_<time>/screenshot.jpg      the view at the moment of the press
--   vilnius_qa/<date>_<time>/snapshot.json       place (lat/lon, heading, speed), car, camera, time of day,
--                                                weather, frame times (last ~10 s), loaded Vilnius chunks,
--                                                the world mod's own status
--   vilnius_qa/<date>_<time>/beamng_log_tail.txt the last 800 lines of beamng.log
--   vilnius_qa/index.jsonl                       one line per snapshot
-- Default key Ctrl+Shift+F9 (Options > Controls > Bindings > "Vilnius QA: save snapshot" to change it).
-- qa_pack.bat (install folder) then adds the server log around each snapshot and zips them to send.
local M = {}
M.DIR = 'vilnius_qa/'
M.LOG_LINES = 800

local im
local toast, toastUntil = nil, 0
local ring, ringN, RING = {}, 0, 900
local count = 0

local wallMs = require('beamngEarth/stopwatch').clock()
local function now() return wallMs() / 1000 end

local function safe(f, ...)
  if type(f) ~= 'function' then return nil end
  local ok, v = pcall(f, ...)
  if ok then return v end
  return 'error: ' .. tostring(v)
end

local function frameStats()
  local n = math.min(ringN, RING)
  if n == 0 then return nil end
  local t, sum, worst, over50 = {}, 0, 0, 0
  for i = 1, n do
    local v = ring[i]; t[i] = v; sum = sum + v
    if v > worst then worst = v end
    if v > 50 then over50 = over50 + 1 end
  end
  table.sort(t)
  local function pct(p) return t[math.max(1, math.min(n, math.floor(p * n + 0.5)))] end
  return { frames = n, avgMs = sum / n, fps = n / (sum / 1000), p50Ms = pct(0.5), p95Ms = pct(0.95),
    p99Ms = pct(0.99), worstMs = worst, over50ms = over50 }
end

local function tailOfLog(maxLines)
  local txt = readFile('beamng.log') or readFile('/beamng.log')
  if not txt then return 'beamng.log not readable' end
  local lines = {}
  for l in txt:gmatch('[^\n]*\n?') do
    if l ~= '' then lines[#lines + 1] = l end
  end
  local first = math.max(1, #lines - maxLines + 1)
  return table.concat(lines, '', first)
end

local function capture()
  local d = { time = os.date('%Y-%m-%d %H:%M:%S'), unix = os.time(), utcTime = os.date('!%Y-%m-%dT%H:%M:%SZ'),
    level = safe(getCurrentLevelIdentifier) }
  local core = rawget(_G, 'beamngEarth_core')
  if core and core.status then
    local ok, st = pcall(function() return loadstring('return ' .. core.status())() end)
    if ok and type(st) == 'table' then
      if st.player then d.lat, d.lon = st.player.lat, st.player.lon end
      d.anchorId = st.anchorId
      d.mod = st
    else
      d.mod = tostring(st)
    end
  end
  if d.lat then d.mapsLink = string.format('https://www.google.com/maps?q=%.6f,%.6f', d.lat, d.lon) end
  local veh = getPlayerVehicle and getPlayerVehicle(0)
  if veh then
    local p, v, f = veh:getPosition(), veh:getVelocity(), veh:getDirectionVector()
    d.vehicle = { model = safe(function() return veh:getJBeamFilename() end), pos = { p.x, p.y, p.z },
      speedKmh = v:length() * 3.6, headingDeg = math.deg(math.atan2(f.x, f.y)) % 360 }
  end
  if core_camera then
    local c = safe(core_camera.getPosition)
    if type(c) ~= 'string' and c then d.camera = { pos = { c.x, c.y, c.z } } end
  end
  if core_environment then
    d.timeOfDay = safe(core_environment.getTimeOfDay)
    d.weather = { fog = safe(core_environment.getFogDensity), rain = safe(core_environment.getPrecipitation),
      cloud = safe(core_environment.getCloudCover), wind = safe(function()
        local w = core_environment.getWindSpeed and core_environment.getWindSpeed(); return w end) }
  end
  d.frames = frameStats()
  local m = {}
  if Engine.Debug and Engine.Debug.getLastPerformanceMetrics then pcall(Engine.Debug.getLastPerformanceMetrics, m) end
  d.engineMetrics = m
  d.fpsLimit = safe(Engine.getCurrentFpsLimitReason)
  d.vram = Engine.Render and safe(Engine.Render.getVRAMUsage)
  local lod = package.loaded['beamngEarth/vilniuslod2']
  if lod and lod.loadedCount then d.vilniusChunksLoaded = safe(lod.loadedCount) end
  local rep = rawget(_G, 'beamngEarth_report')
  if rep and rep.collectHardware then d.hardware = safe(rep.collectHardware) end
  return d
end

local function setToast(s, secs) toast, toastUntil = s, now() + (secs or 4) end

function M.snapshot()
  count = count + 1
  local name = os.date('%Y%m%d_%H%M%S')
  local rel = M.DIR .. name .. '/'
  if FS:directoryExists(rel) then rel = M.DIR .. name .. '_' .. count .. '/' end
  FS:directoryCreate(rel, true)
  local shot = false
  if type(createScreenshot2) == 'function' then
    shot = pcall(createScreenshot2, { filename = rel .. 'screenshot', writeJPG = true, superSampling = 1 })
  end
  local ok, d = pcall(capture)
  if not ok then d = { error = tostring(d) } end
  d.screenshot = shot and 'screenshot.jpg' or false
  d.folder = rel
  local okJ, js = pcall(jsonEncodePretty or jsonEncode, d)
  if not okJ then okJ, js = pcall(jsonEncode, { time = d.time, lat = d.lat, lon = d.lon, error = tostring(js) }) end
  writeFile(rel .. 'snapshot.json', js)
  pcall(function() writeFile(rel .. 'beamng_log_tail.txt', tailOfLog(M.LOG_LINES)) end)
  local idx = M.DIR .. 'index.jsonl'
  local line = jsonEncode({ time = d.time, unix = d.unix, folder = rel, lat = d.lat, lon = d.lon,
    fps = d.frames and d.frames.fps })
  writeFile(idx, (readFile(idx) or '') .. line .. '\n')
  local full = (FS:getUserPath() .. rel):gsub('\\', '/')
  log('I', 'vilniusqa', 'QA snapshot saved: ' .. full)
  setToast('QA snapshot saved: ' .. full .. '\nRun qa_pack.bat to zip it for sending.', 6)
  return full
end

function M.onPreRender(dtReal)
  if not dtReal or dtReal <= 0 then return end
  ringN = ringN + 1
  ring[(ringN - 1) % RING + 1] = dtReal * 1000
end

function M.onUpdate()
  if not toast then return end
  if now() > toastUntil then toast = nil; return end
  im = im or rawget(_G, 'ui_imgui')
  if not im then return end
  im.SetNextWindowPos(im.ImVec2(20, 200), im.Cond_Always)
  if im.Begin('##vilniusQaToast', nil, im.WindowFlags_NoDecoration + im.WindowFlags_AlwaysAutoResize
      + im.WindowFlags_NoInputs) then
    im.TextUnformatted(toast)
  end
  im.End()
end

return M
