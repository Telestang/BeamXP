-- 2026-11-16: Coupled trailers repeat the towing vehicle's BeamXP rear plate without editing saved configs.
local M = {}
M.dependencies = {'core_vehicles', 'core_vehicle_manager', 'core_trailerRespawn', 'core_skiaTemplate'}
local plateDesign = require('core/licensePlateDesign')
local applied = {}
local dirty = true
local restoring = false
local rearFormats = {
  ['52-11'] = 'bhdc-rear-wide', ['30-15'] = 'bhdc-rear-2-1',
  ['bhdc-rear-wide'] = 'bhdc-rear-wide', ['bhdc-rear-2-1'] = 'bhdc-rear-2-1'
}

local function field(veh, name)
  return veh:getDynDataFieldbyName(name, 0)
end

local function designKey(path)
  return (path or ''):gsub('%.sktemplate%.json$', '.json'):gsub('^/', '')
end

local function sourcePlate(id)
  local veh = getObjectByID(id)
  local bundle = core_vehicle_manager.getVehicleData(id)
  if not veh or not bundle or not bundle.vdata then return end
  local path, text = field(veh, 'licenseDesign'), field(veh, 'licenseText')
  if not path or path == '' or text == nil then return end
  for _, part in pairs(bundle.vdata.activePartsData or {}) do
    if part.beamxpLoadTimePlates == 1 and part.licenseplate_path
      and designKey(part.licenseplate_path) == designKey(path) then
      return {id=id, path=path, text=text}
    end
  end
end

local function restore(id)
  applied[id] = nil
  local veh = getObjectByID(id)
  if veh then
    -- 2026-11-16: core/vehicles.lua::setPlateText restores the unchanged licenseDesign/Text/Formats fields.
    -- Pass even an empty registration explicitly; nil would ask makeVehicleLicenseText to generate one.
    restoring = true
    local ok, err = pcall(core_vehicles.setPlateText, field(veh, 'licenseText'), id)
    restoring = false
    if not ok then log('W', 'beamxpTrailerPlates', tostring(err)) end
  end
end

local function render(id, source)
  local veh = getObjectByID(id)
  if not veh or field(veh, 'licenseNoGen') or headless_mode
    or settings.getValue('SkipGenerateLicencePlate') then return false end
  local encodedFormats = field(veh, 'licenseFormats')
  if not encodedFormats or encodedFormats == '' then return false end
  local formats = jsonDecode(encodedFormats)
  if type(formats) ~= 'table' or next(formats) == nil then return false end
  local stamp = jsonEncode({source.id, source.path, source.text, encodedFormats})
  if applied[id] == stamp then return true end
  local design = plateDesign.loadDesign(source.path)
  if not design or type(design.format) ~= 'table' then return false end
  local rear = deepcopy(design)
  rear.format = {}
  for _, format in pairs(formats) do
    local block = design.format[rearFormats[format]]
    if not block or type(block.root) ~= 'table' then return false end
    rear.format[format] = deepcopy(block)
  end
  -- 2026-11-16: core/skiaTemplate.lua::renderToVehicle binds the supplied format to that vehicle's
  -- existing @licenseplate-* tags. Remapping the design keeps rear-only/custom meshes and PBR maps.
  for _, format in pairs(formats) do
    assert(core_skiaTemplate.renderToVehicle(veh, rear, format, source.text), 'Trailer plate render failed')
  end
  applied[id] = stamp
  return true
end

local function reconcile()
  local graph, kinds = {}, {}
  -- 2026-11-16: core/vehicles.lua::onCouplerAttached/Detached owns this live list, including node IDs.
  -- Read after event dispatch so callback order and duplicate couplers cannot fabricate a detach.
  for _, pair in ipairs(core_vehicles.attachedCouplers or {}) do
    local a, b = pair[1], pair[2]
    if a ~= b and getObjectByID(a) and getObjectByID(b) then
      graph[a], graph[b] = graph[a] or {}, graph[b] or {}
      graph[a][b], graph[b][a] = true, true
    end
  end
  for id in pairs(graph) do
    -- 2026-11-16: core/trailerRespawn.lua::getConfigType reads config Type with model fallback.
    local ok, kind = pcall(core_trailerRespawn.getConfigType, id)
    kinds[id] = ok and kind or 'Unknown'
  end
  local visited, desired = {}, {}
  for start in pairs(graph) do
    if not visited[start] and kinds[start] ~= 'Prop' then
      local pending, trailers, roots = {start}, {}, {}
      visited[start] = true
      while #pending > 0 do
        local id = table.remove(pending)
        if kinds[id] == 'Trailer' then trailers[#trailers+1] = id else roots[#roots+1] = id end
        for other in pairs(graph[id]) do
          if not visited[other] and kinds[other] ~= 'Prop' then
            visited[other] = true
            pending[#pending+1] = other
          end
        end
      end
      -- 2026-11-16: Multiple towing vehicles are ambiguous; do not pick one by event order.
      if #roots == 1 and kinds[roots[1]] ~= 'Unknown' then
        local source = sourcePlate(roots[1])
        if source then for _, id in ipairs(trailers) do desired[id] = source end end
      end
    end
  end
  for id in pairs(applied) do
    if not desired[id] then restore(id) end
  end
  for id, source in pairs(desired) do
    local ok, rendered = pcall(render, id, source)
    if not ok then
      log('W', 'beamxpTrailerPlates', tostring(rendered))
      restore(id)
    elseif not rendered and applied[id] then
      restore(id)
    end
  end
end

local function changed()
  dirty = true
end

local function vehicleChanged(id)
  if applied[id] then applied[id] = '' end
  dirty = true
end

function M.onLicensePlateChanged(text, id)
  if not restoring then vehicleChanged(id) end
end

function M.onUpdate()
  if not dirty then return end
  dirty = false
  reconcile()
end

function M.onExtensionUnloaded()
  for id in pairs(applied) do restore(id) end
end

function M.onClientEndMission()
  applied = {}
  dirty = true
end

M.onCouplerAttached = changed
M.onCouplerDetached = changed
M.onVehicleSpawned = vehicleChanged
M.onVehicleResetted = vehicleChanged
function M.onVehicleDestroyed(id)
  applied[id] = nil
  dirty = true
end
M.onDeserialized = M.onClientEndMission
return M
