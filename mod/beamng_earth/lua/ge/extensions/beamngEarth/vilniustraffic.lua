-- Vilnius traffic: the city's car mix and driving style (2026-12-08).
--  * Car mix: the traffic pool's brand weights from Regitra's register (tools_vilnius_fleet.py writes
--    /vilnius_traffic/vilnius_fleet.json in the mod): navgraph.regionalGroupParams asks adjustGroupParams for Lithuania.
--    Needs the game's "smart selections" traffic setting on (navgraph's own regional pool needs it too).
--  * Driving style: traffic's base aggression AGGRESSION in Vilnius (stock 0.35); left alone while winter.lua has
--    lowered it for a slippery road (it is only raised from the stock value, and put back only if still ours).
--  * Time of day: the active traffic follows the clock (RUSH table: all of the player's cars at the morning and evening
--    peaks, fewer midday and at night), one car at a time; not while BeamNG.Earth's adaptive traffic is on, and a
--    change by the player (the radial menu, the game's UI) becomes the new full amount.
local M = {}

M.FLEET_PATH = '/vilnius_traffic/vilnius_fleet.json'
M.AGGRESSION = 0.42
M.STOCK_AGGRESSION = 0.35
M.CHECK_S = 5
-- { from hour, share of the player's traffic amount }
M.RUSH = { { 0, 0.35 }, { 5, 0.55 }, { 6.5, 1.0 }, { 9.5, 0.8 }, { 15.5, 1.0 }, { 19, 0.7 }, { 22, 0.5 } }

-- hwTraffic (DeRamp/beamng-earth-traffic, round_vilnius_traffic 2026-12-17): while that mod is on it holds the
-- game's active traffic amount itself (worldtraffic.lua: its physics budget, setActiveAmount + parking), so the
-- clock-based amount below stands down and the two never fight; car mix and driving style still apply.
function M.hwTrafficOwnsAmount()
  local cfg = package.loaded['hwTraffic/config']
  if type(cfg) ~= 'table' or cfg.modEnabled == false then return false end
  return type(rawget(_G, 'hwTraffic_main')) == 'table'
end

local fleet = nil
local since = M.CHECK_S
local ours = nil           -- the aggression we set (nil: not ours)
local amt = { base = nil, set = nil }

local function readFleet()
  if fleet ~= nil then return fleet or nil end
  fleet = false
  if not (FS and FS:fileExists(M.FLEET_PATH)) then return nil end
  local ok, doc = pcall(jsonDecode, readFile(M.FLEET_PATH) or '')
  if ok and type(doc) == 'table' and type(doc.brand_weights) == 'table' then fleet = doc end
  return fleet or nil
end

-- Pure: the group params with the Vilnius brand weights (params unchanged without a fleet file).
function M.adjustGroupParams(params, doc)
  doc = doc or readFleet()
  if type(params) ~= 'table' or type(params.filters) ~= 'table' or not doc then return params, false end
  local w = {}
  for b, v in pairs(doc.brand_weights) do
    if type(v) == 'number' then w[b] = v end
  end
  w.other = tonumber(doc.other_weight) or 0.1
  params.filters.Brand = w
  local tw = tonumber(doc.truck_weight)
  if tw and type(params.filters.Type) == 'table' and params.filters.Type.truck then params.filters.Type.truck = tw end
  return params, true
end

-- Pure: the share of the player's amount at clock hour h (1 without a clock).
function M.rushShare(h)
  if type(h) ~= 'number' then return 1 end
  local share = M.RUSH[1][2]
  for _, e in ipairs(M.RUSH) do
    if h >= e[1] then share = e[2] end
  end
  return share
end

local function hour()
  local env = rawget(_G, 'core_environment')
  if type(env) ~= 'table' or type(env.getTimeOfDay) ~= 'function' then return nil end
  local ok, tod = pcall(env.getTimeOfDay)
  if not ok or type(tod) ~= 'table' or type(tod.time) ~= 'number' then return nil end
  return (tod.time * 24 + 12) % 24
end

local function restore(gt)
  if ours and gt and gt.getTrafficVars then
    local ok, vars = pcall(gt.getTrafficVars)
    if ok and type(vars) == 'table' and math.abs((vars.baseAggression or 0) - ours) < 0.005 then
      pcall(gt.setTrafficVars, { baseAggression = M.STOCK_AGGRESSION })
    end
  end
  ours = nil
  if amt.set and amt.base and gt and gt.setActiveAmount then
    local ok, vars = pcall(gt.getTrafficVars)
    if ok and type(vars) == 'table' and tonumber(vars.activeAmount) == amt.set then pcall(gt.setActiveAmount, amt.base) end
  end
  amt = { base = nil, set = nil }
end

-- inVilnius: the anchor is in Vilnius (core.lua); adaptiveOn: BeamNG.Earth's adaptive traffic owns the amount.
function M.update(dt, inVilnius, adaptiveOn)
  since = since + (dt or 0)
  if since < M.CHECK_S then return end
  since = 0
  local gt = rawget(_G, 'gameplay_traffic')
  local on = gt and gt.getState and gt.getState() == 'on' and gt.getTrafficVars and gt.setTrafficVars
  if not (on and inVilnius) then
    if gt then restore(gt) end
    return
  end
  local ok, vars = pcall(gt.getTrafficVars)
  if not ok or type(vars) ~= 'table' then return end
  -- driving style
  local a = tonumber(vars.baseAggression)
  if a and not ours and math.abs(a - M.STOCK_AGGRESSION) < 0.005 then
    pcall(gt.setTrafficVars, { baseAggression = M.AGGRESSION })
    ours = M.AGGRESSION
  elseif ours and a and math.abs(a - ours) >= 0.005 then
    ours = nil                          -- (someone else's now: winter, the player)
  end
  -- time of day
  if adaptiveOn or M.hwTrafficOwnsAmount() or not gt.setActiveAmount then
    amt = { base = nil, set = nil }
    return
  end
  local cur = tonumber(vars.activeAmount)
  if not cur then return end
  if cur == math.huge and gt.getNumOfTraffic then cur = tonumber(gt.getNumOfTraffic()) or cur end
  if amt.base == nil or (amt.set ~= nil and cur ~= amt.set) then
    if cur == 0 then return end         -- (traffic toggled off by the player: left alone)
    amt.base = cur
  end
  local target = math.max(1, math.floor(amt.base * M.rushShare(hour()) + 0.5))
  local nextAmount = cur
  if cur < target then nextAmount = cur + 1 elseif cur > target then nextAmount = cur - 1 end
  if nextAmount ~= cur then
    if pcall(gt.setActiveAmount, nextAmount) then amt.set = nextAmount end
  elseif amt.set == nil then
    amt.set = cur
  end
end

function M.reset()
  local gt = rawget(_G, 'gameplay_traffic')
  restore(gt)
  fleet = nil
end

return M
