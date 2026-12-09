-- Baked Vilnius I3S building facade & roof Materials (server facadebake.py; BNE_FACADE_I3S_DIR).
-- Modeled on dirsigns.lua: registers Materials before the tile's bld .cdae spawns so mapTo matches.
local M = {}

M.FIELDS = {
  { 'diffuseColor', '0.88 0.88 0.88 1' },
  { 'specular', '0.06 0.06 0.06 1' },
  { 'specularPower', '4' },
  { 'pixelSpecular', '1' },
  { 'useAnisotropic', '1' },
}
M.FALLBACK_COLOR = '0.78 0.76 0.72 1'
M.VILNIUS_TRIM_MATS = '/levels/beamng_earth/art/shapes/vilnius_lod2/main.materials.json'

local mats = {}
local loadedTrimMats = false
M.count = 0

function M.ensureTrimMaterials()
  if loadedTrimMats then return end
  loadedTrimMats = true
  if FS and FS:fileExists(M.VILNIUS_TRIM_MATS) then
    pcall(loadJsonMaterialsFile, M.VILNIUS_TRIM_MATS)
  end
end

function M.onExtensionLoaded()
  M.ensureTrimMaterials()
end

local function texOf(v)
  return type(v) == 'string' and v or (type(v) == 'table' and type(v.texture) == 'string' and v.texture or nil)
end

function M.valid(faces)
  if type(faces) ~= 'table' then return false end
  for k, v in pairs(faces) do
    if type(k) ~= 'string' or not texOf(v) then return false end
  end
  return true
end

-- Optional maps of an entry: { texture = colour, normal = tangent-space normal map, spec = specular map }
-- (pastataibld.py derives them from the photomesh atlas; standard v1.0 Material fields only).
M.SPEC_POWER_WITH_MAP = '24'   -- glass highlights tighter than the plain plaster's specularPower 4

local function setMaps(m, entry)
  if type(entry) ~= 'table' then return end
  if type(entry.normal) == 'string' and FS:fileExists(entry.normal) then
    m:setField('normalMap', 0, entry.normal)
  end
  if type(entry.spec) == 'string' and FS:fileExists(entry.spec) then
    m:setField('specularMap', 0, entry.spec)
    m:setField('specular', 0, '1 1 1 1')
    m:setField('specularPower', 0, M.SPEC_POWER_WITH_MAP)
  end
end

local function make(name, texture, entry)
  local ok = FS and FS:fileExists(texture)
  if not ok then log('W', 'beamngEarth', 'baked facade atlas missing: ' .. tostring(texture)) end
  local m = scenetree.findObject(name)
  if m then
    if ok then
      m:setField('colorMap', 0, texture)
      m:setField('diffuseColor', 0, M.FIELDS[1][2])
      setMaps(m, entry)
      pcall(function() m:flush() end)
      pcall(function() m:reload() end)
    end
    return
  end
  m = createObject('Material')
  m:setField('mapTo', 0, name)
  for _, f in ipairs(M.FIELDS) do m:setField(f[1], 0, f[2]) end
  if ok then
    m:setField('colorMap', 0, texture)
    setMaps(m, entry)
  else
    m:setField('diffuseColor', 0, M.FALLBACK_COLOR)
  end
  m.canSave = false
  m:registerObject(name)
  M.count = M.count + 1
end

local function sameMaps(got, entry)
  if type(entry) ~= 'table' then return got.normal == nil and got.spec == nil end
  return got.normal == entry.normal and got.spec == entry.spec
end

function M.register(faces)
  M.ensureTrimMaterials()
  if not M.valid(faces) then return 0 end
  local n = 0
  for name, entry in pairs(faces) do
    local texture = texOf(entry)
    local got = mats[name]
    local normal = type(entry) == 'table' and entry.normal or nil
    local spec = type(entry) == 'table' and entry.spec or nil
    if not got then
      mats[name] = { texture = texture, normal = normal, spec = spec }
      make(name, texture, entry)
      n = n + 1
    elseif got.texture ~= texture or not sameMaps(got, entry) then
      got.texture, got.normal, got.spec = texture, normal, spec
      make(name, texture, entry)
    end
  end
  return n
end

function M.reset()
  mats = {}
end

return M
