-- 2026-10-31: Production load-time plates. Native mesh material bindings come from a packaged DAE-derived catalog.
local M = {}
local utils = require('jbeam/utils')
local catalog
local root = 'vehicles/common/licenseplates/beamxp_runtime/'
local function emit(message)
  log('I', 'beamxpPlateLoader', message)
end

local function rearFacing(item, dx, dy, dz)
  -- 2026-11-25: The catalogued meshes have their print on local -Y.
  -- meshs.lua/processFlexbodies applies scale, then Euler Z, X, Y. Rotate
  -- the print normal and compare it to the resolved vehicle forward axis.
  local x,y,z = math.rad(item.rx), math.rad(item.ry), math.rad(item.rz)
  local nx,ny,nz = math.sin(z), -math.cos(z)*math.cos(x), -math.cos(z)*math.sin(x)
  local forward = dx*(nx*math.cos(y)+nz*math.sin(y)) + dy*ny + dz*(nz*math.cos(y)-nx*math.sin(y))
  local scaleY = item.row.scale and item.row.scale.y or 1
  assert(scaleY ~= 0 and math.abs(forward) > math.sqrt(0.5), 'Ambiguous plate facing direction')
  if scaleY < 0 then forward = -forward end
  return forward < 0
end

local function prepare(data)
  local parts = data.activePartsData or {}
  -- 2026-10-31: Explicit design opt-in; no guessing from part names or registration text.
  local enabled = false
  for _, part in pairs(parts) do
    -- Existing conversions already own their rear mesh/material. Never override them again.
    if part.licenseplateFormat == 'bhdc-rear-wide'
      or part.licenseplateFormat == 'bhdc-rear-2-1' then return end
    if part.beamxpLoadTimePlates == 1 and part.licenseplate_path then enabled = true end
  end
  if not enabled then return end
  catalog = catalog or jsonReadFile(root .. 'mesh_catalog.json')
  assert(catalog, 'Mesh catalog missing')
  local refs = data.refNodes and data.refNodes[0]
  local ref = refs and data.nodes[refs.ref]
  local back = refs and data.nodes[refs.back]
  assert(ref and back, 'Missing vehicle reference nodes')
  local a, b = ref.pos, back.pos
  local dx, dy, dz = a.x-b.x, a.y-b.y, a.z-b.z
  local length = math.sqrt(dx*dx+dy*dy+dz*dz)
  assert(length > 0.01, 'Degenerate vehicle forward axis')
  local candidates = {}
  for index, row in pairs(data.flexbodies or {}) do
    local binding = catalog[row.mesh]
    -- 2026-11-25: meshs.lua/processFlexbodies only creates meshes with bound nodes.
    if binding and (not row._group_nodes or #row._group_nodes > 0) then
      assert(parts[row.partOrigin], 'Plate has no resolved owning part: ' .. row.mesh)
      local p, r = row.pos or {}, row.rot or {}
      -- 2026-10-31: Match meshs.lua::process's placement transform without mutating the original row.
      local x,y,z,rx,ry,rz = utils.getFlexbodyPosRotAfterNodeRotateOffsetMove(row,
        p.x or 0,p.y or 0,p.z or 0,r.x or 0,r.y or 0,r.z or 0)
      x,y,z = x or p.x or 0,y or p.y or 0,z or p.z or 0
      candidates[#candidates+1] = {index=index,row=row,binding=binding,
        rx=rx or r.x or 0,ry=ry or r.y or 0,rz=rz or r.z or 0,
        distance=((x-a.x)*dx+(y-a.y)*dy+(z-a.z)*dz)/length}
    end
  end
  if #candidates == 0 then return end
  if #candidates > 1 then
    for _, item in ipairs(candidates) do
      local p = item.row.pos
      assert(p and type(p.x)=='number' and type(p.y)=='number' and type(p.z)=='number',
        'Shared plate lacks explicit placement: ' .. item.row.mesh)
    end
  end
  table.sort(candidates, function(x,y) return x.distance < y.distance end)
  local first,last = candidates[1].distance,candidates[#candidates].distance
  local middle = last-first > 1 and (first+last)/2 or nil
  local sameEnd
  local changes, owners, ownerSides = {}, {}, {}
  local lines = {'BeamXP load-time plates / 2026-11-25',
    'Model: ' .. tostring(data.model)}
  for _, item in ipairs(candidates) do
    local rear
    if middle then
      rear = item.distance < middle
    else
      rear = rearFacing(item, dx/length, dy/length, dz/length)
      assert(sameEnd == nil or sameEnd == rear, 'Ambiguous front/rear separation')
      sameEnd = rear
    end
    local owner = item.row.partOrigin
    assert(ownerSides[owner] == nil or ownerSides[owner] == rear,
      'A single part owns both front and rear plates; unsupported')
    ownerSides[owner] = rear
    lines[#lines+1] = string.format('%s mesh=%s part=%s forward=%.3f',
      rear and 'rear' or 'front',item.row.mesh,owner,item.distance)
    if rear then
      local row = deepcopy(item.row)
      row.materialOverride = row.materialOverride or {}
      for _, override in ipairs(row.materialOverride) do
        assert(type(override)=='table' and override[1] ~= item.binding.material,
          'Existing plate material override requires explicit composition')
      end
      local target = 'beamxpPlateRear_' .. item.binding.format
      row.materialOverride[#row.materialOverride+1] = {item.binding.material,target}
      changes[item.index] = row
      local part = owners[owner] or deepcopy(parts[owner])
      local rearFormat = (item.binding.format == '52-11' and 'bhdc-rear-wide' or 'bhdc-rear-2-1')
      assert(not owners[owner] or part.licenseplateFormat == rearFormat,
        'One rear part uses multiple formats; unsupported')
      part.licenseplateFormat = rearFormat
      owners[owner] = part
      lines[#lines+1] = 'Override ' .. item.binding.material .. ' -> ' .. target .. ' format=' .. rearFormat
    end
  end
  if not next(changes) then return end
  -- 2026-10-31: Validate everything before committing; leave source part tables and other designs intact.
  local active = {}
  for key, part in pairs(parts) do active[key] = owners[key] or part end
  data.activePartsData = active
  for index,row in pairs(changes) do data.flexbodies[index] = row end
  lines[#lines+1] = 'PREPARED: native meshs.process will apply overrides; no runtime switches.'
  data.beamxpPlateLoaderReport = table.concat(lines,'\n')
  emit(data.beamxpPlateLoaderReport)
end

function M.onJbeamLoadingPhase2(progress,id,data)
  -- 2026-10-31: loader.lua calls phase 2 before serializing the bundle cache and before loadBundle.
  local ok,err = pcall(prepare,data)
  if not ok then
    local message = 'LOAD-TIME PLATE FAILED: ' .. tostring(err)
    emit(message)
  end
end

function M.onVehicleSpawned(id)
  -- 2026-10-31: Cached bundles already contain overrides, so report without reapplying anything.
  local bundle = core_vehicle_manager.getVehicleData(id)
  local report = bundle and bundle.vdata and bundle.vdata.beamxpPlateLoaderReport
  if report then emit(report) end
end

return M
