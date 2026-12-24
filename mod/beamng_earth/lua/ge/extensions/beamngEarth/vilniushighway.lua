-- Highway Streaming Mode (Vilnius, 2026-12-23; Rapolas: pop-in at 100+ km/h).
--
-- One state the streaming modules read: on from ON_MS, off again at OFF_MS (hysteresis), with the car's heading. Tested
-- in every one of them with package.loaded / a guarded require, so a missing or switched off module leaves each at its
-- own behaviour. While on:
--   trees.lua         tiles in the order of the way ahead (not a circle round the car), additions before removals,
--                     what is behind kept until the car slows down (KEEP_FACTOR times the usual drop distance at most),
--                     new tree tiles at TREE_RANK of their density, SKIP_CLASSES of street clutter not made
--   roads.lua         meshes made before old ones are deleted; road tiles the server dropped kept likewise
--   vilniuslod2.lua   its fast mode from ON_MS on, building chunks behind kept likewise, one deleted a check
-- Colliders are NOT kept longer (roads.lua BEHIND: a collision rebuild costs by the triangles loaded), and the car's
-- position is never moved: LEAD_S only shifts the point the order is measured from.
-- The ground block swap (core.lua, vilniusholes.lua), at any speed: DEFER_REFRESH (a block sent again waits for a
-- quiet frame), PRECUT (the landmark ground cut ahead of the swap), QUIET_FRAMES (no building chunk or navigation graph
-- work in the frames round a swap).
-- Off switches, from the console: extensions.beamngEarth_core is not needed, package.loaded['beamngEarth/vilniushighway'].ON
-- = false (highway mode), .DEFER_REFRESH / .PRECUT = false, .QUIET_FRAMES = 0 (the swap parts), each on its own.
local M = {}

M.ON = true
M.ON_MS = 25                -- m/s (90 km/h)
M.OFF_MS = 18               -- m/s (65 km/h)
M.LEAD_S = 2                -- s of driving the order's origin is ahead of the car
M.SIDE = 2                  -- a metre beside the path counts as this many along it
M.BEHIND_M = 2000           -- what is behind the car comes after everything within this
M.KEEP_FACTOR = 1.6         -- times a thing's usual drop distance: kept no farther than this
M.TREE_RANK = 0.5           -- share of a new tree tile's items made at speed (trees.lua's 'low' density)
M.SKIP_CLASSES = { ground = true, shrub = true, door = true, furniture = true }  -- (signs, signals, lamps, rails stay)
M.RETIRE_EVERY = 4          -- trees.lua: with additions waiting, removals past KEEP_FACTOR only every so many passes

M.DEFER_REFRESH = true
M.REFRESH_MAX_S = 1.0       -- ... for at most this long
M.PRECUT = true
M.QUIET_FRAMES = 2

M.active = false            -- highway mode is on now
M.serial = 0                -- +1 at each change of active
M.speed, M.hx, M.hy = 0, 0, 0
M.frame = 0
M.swapFrame, M.spawnFrame = -1e9, -1e9

-- Pure: the state at a speed, from the one before.
function M.nextActive(active, speed)
  if not speed or speed ~= speed then return false end
  if active then return speed > M.OFF_MS end
  return speed >= M.ON_MS and speed < 1e4
end

-- Once a frame (core.lua, after the player's position). player: { vx, vy, speed } or nil.
function M.update(player)
  M.frame = M.frame + 1
  local vx, vy = player and tonumber(player.vx) or 0, player and tonumber(player.vy) or 0
  local sp = math.sqrt(vx * vx + vy * vy)
  local now = M.ON and M.nextActive(M.active, sp) or false
  M.speed = sp
  if sp == sp and sp > 1 then M.hx, M.hy = vx / sp, vy / sp end
  if now ~= M.active then M.active, M.serial = now, M.serial + 1 end
  return now
end

-- Pure: how far along the way ahead a square of half-side half, (dx, dy) from the car, comes: its near edge's distance
-- from the lead point plus SIDE times its distance beside the path. Second result: is it behind the car?
function M.cost(dx, dy, half)
  half = half or 0
  local along = dx * M.hx + dy * M.hy
  local side = math.max(0, math.abs(dx * M.hy - dy * M.hx) - half) * M.SIDE
  if along < -half then return M.BEHIND_M - along - half + side, true end
  return math.max(0, math.abs(along - M.speed * M.LEAD_S) - half) + side, false
end

-- A ground block was swapped in / a building chunk was made in this frame.
function M.noteSwap() M.swapFrame = M.frame end
function M.noteSpawn() M.spawnFrame = M.frame end
-- Is this frame too near a swap for other heavy work?
function M.afterSwap() return M.QUIET_FRAMES > 0 and M.frame - M.swapFrame <= M.QUIET_FRAMES end
-- Was a chunk made since the last frame's update (the frame that would now take a swap as well)?
function M.justSpawned() return M.QUIET_FRAMES > 0 and M.frame - M.spawnFrame <= 1 end

return M
