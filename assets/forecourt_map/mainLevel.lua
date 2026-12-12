-- 2026-12-11: Matched daylight captures of the yard and the preview at +1.5 EV.
-- core/celestial.lua::apply drives sunsky.elevation. Fade the correction out
-- towards sunset so the lanterns and headlights keep their nighttime exposure.
local daylightEV = 1.5
local appliedBias
local elapsed = 0

local function playerBias()
  return tonumber(settings.getValue("GraphicEVCompensation", 0)) or 0
end

local function restore()
  local exposure = scenetree.findObject("PostEffectLocalExposureObject")
  if exposure and appliedBias ~= nil and exposure.exposureBiasEV == appliedBias then
    exposure.exposureBiasEV = playerBias()
  end
  appliedBias = nil
end

local function update(dt)
  elapsed = elapsed + dt
  if elapsed < 0.25 then return end
  elapsed = 0

  local exposure = scenetree.findObject("PostEffectLocalExposureObject")
  local sky = scenetree.sunsky
  if not exposure or not sky or not exposure.autoExposure then
    if appliedBias ~= nil then restore() end
    return
  end

  -- 2026-12-11: core/settings/graphic.lua applies the player's EV setting to
  -- this runtime field. Leave a separately controlled exposure to its owner.
  local base = playerBias()
  local current = exposure.exposureBiasEV
  if current ~= appliedBias and math.abs(current - base) > 0.00001 then
    appliedBias = nil
    return
  end
  local daylight = clamp(sky.elevation / 20, 0, 1)
  local target = base + daylightEV * daylight
  if math.abs(current - target) > 0.00001 then
    exposure.exposureBiasEV = target
  end
  appliedBias = exposure.exposureBiasEV
end

return {
  onUpdate = update,
  onClientEndMission = restore,
  onExtensionUnloaded = restore,
  onSerialize = function() return {appliedBias = appliedBias} end,
  onDeserialized = function(data) appliedBias = data.appliedBias end,
}
