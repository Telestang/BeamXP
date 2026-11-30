"""Parked telemetry for the existing preview's ignition-on inspection states."""

import json


def parked_frame(spec):
    # 2026-11-30: beamNavigator.lua/updateGFX supplies position and ignition;
    # ui/uinavi.lua/requestVehicleDashboardMap sends nodes to map.setData.
    # The viewer has no loaded level. Supply a fixed example junction to the
    # vehicle's own navigator, with the car stationary at the centre.
    roads = [[(-400, -120), (-85, -60), (0, 0), (135, 65), (420, 70)],
             [(-80, 300), (-50, 125), (0, 0), (50, -180), (100, -350)],
             [(-350, 100), (-200, 180), (-50, 125), (120, 170), (320, 150)],
             [(135, 65), (120, 170), (200, 330)]]
    nodes = {}
    for road in roads:
        prev = None
        for x, y in road:
            key = f'{x},{y}'
            item = nodes.setdefault(key, {'pos': [x, y, 0], 'radius': 4, 'links': {}})
            if prev:
                item['links'][prev] = {'drivability': 1}
            prev = key
    config = {'uiUnitLength': 'metric', 'uiUnitTemperature': 'c', 'uiUnitConsumptionRate': 'metric', **spec['config']}
    # 2026-11-30: genericGauges/initSecondStage calls setup(config) then
    # updateData({electrics,powertrain,customModules}); older controllers use
    # flat fields, and some custom controllers call update instead.
    return '''(async (config, nodes, running) => {
      const settle = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      await document.fonts.ready;
      await settle();
      if (window.map?.setData) {
        if (config.bootscreenImage) map.setBootscreenImage?.({url:config.bootscreenImage});
        map.setData({nodes, terrainTiles:[], time:"12:00"});
        map.updateData?.({x:0,y:0,rotation:0,speed:0,ignitionLevel:2,zoom:150});
      } else {
        const rpm = running ? 800 : 0;
        const electrics = {ignitionLevel:2, ignition:1, rpm, rpmTacho:rpm, maxrpm:7000, turboBoost:0,
          wheelspeed:0, airspeed:0, fuelVolume:0,
          gear:"P", gearIndex:0, fuel:0.75, odometer:0, trip:0, parkingbrake:1,
          watertemp:20, oiltemp:20, engineRunning:Number(running), running:Number(running), lights:0};
        const data = {...electrics, speed:0, time:"12:00", temperature:20,
          electrics, powertrain:{}, customModules:{
            environmentData:{time:"12:00",temperatureEnv:20},
            combustionEngineData:{fuelDisplay:0,averageFuelConsumption:0},
            electricMotorData:{electricPowerDisplay:0}, accelerationData:{}, tireData:{}}};
        window.setup?.(config);
        window.setUnits?.({unitType:config.unitType || config.uiUnitLength});
        const update = () => {
          if (typeof window.updateData === "function") window.updateData(data);
          else if (typeof window.update === "function") window.update(data);
        };
        update();
        // 2026-11-30: A generic racing dash accepts setup before its embedded
        // SVG is ready, but discards early telemetry. Send a settled sample.
        await new Promise(resolve => setTimeout(resolve, 1100));
        update();
      }
      // 2026-11-30: Let requestAnimationFrame-driven instrument sweeps settle;
      // the navigator's opacity transition runs on the compositor clock.
      await settle();
      for (const animation of document.getAnimations()) {
        if (Number.isFinite(animation.effect?.getComputedTiming().endTime)) animation.finish();
      }
      await settle();
    })(''' + ','.join(map(json.dumps, (config, nodes, bool(spec.get('running'))))) + ')'
