-- 2026-10-31: loader.lua phase 2 precedes mesh creation; part extensions load too late.
setExtensionUnloadMode('beamxpPlateLoader', 'manual')
extensions.load('beamxpPlateLoader')
