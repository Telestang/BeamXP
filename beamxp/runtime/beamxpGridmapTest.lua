-- 2026-11-29: core/loadMapCmd.lua starts a stock level even if mods are
-- still mounting. Wait so the first player vehicle uses the installed config.
core_jobsystem.create(function(job)
  while not core_modmanager.isReady() do
    job.sleep(0.1)
  end
  freeroam_freeroam.startFreeroamByName('gridmap_v2')
end)
