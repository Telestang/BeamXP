-- 2026-11-15: core/vehicleTriggers.lua::resolveTriggerActionPresentation invokes
-- this hook after translating action.title. Change presentation only: action
-- identifiers, commands, controller names and trigger links remain untouched.
local M = {}
local words = {left = 'right', right = 'left', Left = 'Right', Right = 'Left', LEFT = 'RIGHT', RIGHT = 'LEFT'}
local tokens = {L = 'R', R = 'L', FL = 'FR', FR = 'FL', RL = 'RR', RR = 'RL'}
for key, value in pairs(words) do tokens[key] = value end

local function onVehicleTriggerActionLabel(data)
  if not (data and data.trigger and data.trigger.beamxpMirrorLabel == true) then return end
  -- 2026-11-15: seatOccupants.lua owns dynamic entry/exit/permission labels.
  if data.actionName == 'enterSeat' then return end
  local source = data.action and data.action.title
  if type(source) ~= 'string' or type(data.title) ~= 'string' then return end
  if data.title ~= _tr(source) then return end
  local counterpart = source:gsub('[%w]+', tokens)
  if counterpart ~= source then
    local translated = _tr(counterpart)
    if translated ~= counterpart then
      data.title = translated
      return
    end
  end
  -- 2026-11-15: Literal mod labels need word boundaries; never replace Left
  -- inside another word, or swap one replacement back during the same pass.
  data.title = data.title:gsub('%f[%a]([%a]+)%f[%A]', words)
end

M.onVehicleTriggerActionLabel = onVehicleTriggerActionLabel
return M
