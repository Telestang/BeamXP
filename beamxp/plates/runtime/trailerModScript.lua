-- 2026-11-16: core/modmanager.lua::initDB scans /scripts/*/modScript.lua. A separate path lets
-- refreshed plate libraries load trailer support even when an older conversion shadows the plate loader.
setExtensionUnloadMode('beamxpTrailerPlates', 'manual')
extensions.load('beamxpTrailerPlates')
