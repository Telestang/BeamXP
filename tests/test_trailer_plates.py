"""2026-11-16: Coupling lifecycle and rear artwork selection in the exported GE hook."""

import json
from pathlib import Path

import pytest

from beamxp.plates import generator

ASSETS = Path(generator.__file__).with_name('runtime')
FIXTURE = '''
function deepcopy(value)
  if type(value) ~= 'table' then return value end
  local result = {}; for k,v in pairs(value) do result[k] = deepcopy(v) end; return result
end
logs = {}; function log(level, tag, message) logs[#logs+1] = message end
vehicles = {}; bundles = {}; kinds = {}; rendered = {}; restored = {}
settings = {getValue=function() return skipGen end}
function getObjectByID(id) return vehicles[id] end
core_vehicle_manager = {getVehicleData=function(id) return bundles[id] end}
core_trailerRespawn = {getConfigType=function(id) return kinds[id] end}
core_vehicles = {attachedCouplers={}}
function core_vehicles.setPlateText(text, id)
  restored[#restored+1] = {id=id, text=text, fields=deepcopy(vehicles[id].fields)}
  extension.onLicensePlateChanged(vehicles[id].fields.licenseText, id)
end
core_skiaTemplate = {renderToVehicle=function(veh, design, format, text)
  rendered[#rendered+1] = {id=veh.id, design=deepcopy(design), format=format, text=text}
  return not failRender
end}
design = {type='licenseplate', format={
  ['52-11']={root={}, background='white'}, ['30-15']={root={}, background='white'},
  ['bhdc-rear-wide']={root={}, background='yellow', emboss=8, maps={'diffuse','normal'}},
  ['bhdc-rear-2-1']={root={}, background='blue', emboss=4, maps={'diffuse','normal'}}
}}
package.preload['core/licensePlateDesign'] = function() return {
  loadDesign=function() return design end
} end
function addVehicle(id, kind, formats, optIn)
  kinds[id] = kind
  local fields = {licenseText='REG '..id, licenseDesign=optIn and 'beamxp.json' or 'native.json',
    licenseFormats=jsonEncode(formats or {'52-11'})}
  vehicles[id] = {id=id, fields=fields,
    getDynDataFieldbyName=function(self, key) return self.fields[key] end}
  bundles[id] = {vdata={activePartsData={design={beamxpLoadTimePlates=optIn and 1 or nil,
    licenseplate_path=fields.licenseDesign}}}}
end
function attach(a,b,n1,n2)
  extension.onCouplerAttached(a,b,n1 or 1,n2 or 2)
  table.insert(core_vehicles.attachedCouplers,{a,b,n1 or 1,n2 or 2})
  extension.onUpdate()
end
function detach(index)
  local pair=table.remove(core_vehicles.attachedCouplers,index or 1)
  extension.onCouplerDetached(pair[1],pair[2],pair[3],pair[4])
  extension.onUpdate()
end
'''


def instance():
    lua = pytest.importorskip('lupa').LuaRuntime(unpack_returned_tuples=True)

    def python_value(value):
        if hasattr(value, 'items'):
            keys = list(value.keys())
            if keys and set(keys) == set(range(1, len(keys) + 1)):
                return [python_value(value[i]) for i in range(1, len(keys) + 1)]
            return {k: python_value(v) for k, v in value.items()}
        return value

    lua.globals().jsonEncode = lambda value: json.dumps(python_value(value), sort_keys=True)
    lua.globals().jsonDecode = lambda value: lua.table_from(json.loads(value), recursive=True)
    lua.execute(FIXTURE)
    lua.globals().extension = lua.execute((ASSETS / 'beamxpTrailerPlates.lua').read_text())
    lua.execute("addVehicle(1,'Truck',nil,true); addVehicle(2,'Trailer')")
    return lua


@pytest.fixture
def lua():
    return instance()


@pytest.mark.parametrize('reverse', [False, True])
def test_attach_uses_rear_artwork_and_tow_registration_without_editing_configs(lua, reverse):
    lua.execute('attach(2,1)' if reverse else 'attach(1,2)')
    lua.execute('''
      assert(#rendered==1 and rendered[1].id==2 and rendered[1].text=='REG 1')
      local rear=rendered[1].design.format['52-11']
      assert(rear.background=='yellow' and rear.emboss==8 and rear.maps[2]=='normal')
      assert(design.format['52-11'].background=='white')
      assert(vehicles[2].fields.licenseText=='REG 2' and vehicles[2].fields.licenseDesign=='native.json')
      extension.onUpdate(); assert(#rendered==1)
      detach(); assert(#restored==1 and restored[1].id==2)
      extension.onUpdate(); assert(#rendered==1 and #restored==1)
    ''')


@pytest.mark.parametrize('format,rear', [('30-15', 'blue'), ('bhdc-rear-wide', 'yellow'),
                                      ('bhdc-rear-2-1', 'blue')])
def test_square_and_existing_xp_formats(lua, format, rear):
    lua.globals().target_format = format
    lua.globals().expected = rear
    lua.execute('''
      vehicles[2].fields.licenseFormats=jsonEncode({target_format}); attach(1,2)
      assert(rendered[1].format==target_format)
      assert(rendered[1].design.format[target_format].background==expected)
    ''')


def test_duplicate_couplers_train_cycles_and_detach(lua):
    lua.execute('''
      addVehicle(3,'Trailer'); attach(2,3); assert(#rendered==0)
      attach(1,2); assert(#rendered==2)
      attach(1,2,3,4); attach(3,2,5,6); assert(#rendered==2)
      detach(2); assert(#restored==0)
      detach(2); assert(#restored==2)
    ''')


def test_changes_reset_detach_and_new_towing_vehicle(lua):
    lua.execute('''
      attach(1,2)
      vehicles[1].fields.licenseText='NEW 123'; extension.onLicensePlateChanged('NEW 123',1)
      extension.onUpdate(); assert(rendered[2].text=='NEW 123')
      vehicles[2].fields.licenseText='OWN EDIT'; extension.onLicensePlateChanged('OWN EDIT',2)
      extension.onUpdate(); assert(rendered[3].text=='NEW 123')
      extension.onVehicleResetted(2); extension.onUpdate(); assert(#rendered==4)
      extension.onVehicleResetted(2); detach(); assert(restored[1].fields.licenseText=='OWN EDIT')
      addVehicle(3,'Truck',nil,true); attach(2,3); assert(rendered[5].text=='REG 3')
      vehicles[3].fields.licenseDesign='native.json'
      extension.onLicensePlateChanged('REG 3',3); extension.onUpdate(); assert(#restored==2)
    ''')


@pytest.mark.parametrize('mutation', [
    "kinds[2]='Prop'", "kinds[2]='Car'", "kinds[2]=nil",
    "bundles[1].vdata.activePartsData.design.beamxpLoadTimePlates=nil",
    "vehicles[1].fields.licenseDesign='other.json'",
    "vehicles[2].fields.licenseFormats='[]'",
    "vehicles[2].fields.licenseFormats=nil",
    "vehicles[2].fields.licenseFormats=jsonEncode({'52-11','unsupported'})",
    "design.format['bhdc-rear-wide']=nil",
    "vehicles[2].fields.licenseNoGen=true", 'headless_mode=true', 'skipGen=true',
])
def test_ineligible_sources_targets_and_formats_remain_unchanged(lua, mutation):
    lua.execute(mutation)
    lua.execute('attach(1,2); assert(#rendered==0 and #restored==0)')


def test_multiple_towing_vehicles_do_not_pick_a_winner(lua):
    lua.execute('''
      attach(1,2); addVehicle(3,'Truck'); attach(3,2)
      assert(#rendered==1 and #restored==1)
      detach(2); assert(#rendered==2)
      addVehicle(4,'Prop'); attach(4,2); assert(#rendered==2 and #restored==1)
    ''')


def test_deletion_respawn_and_unload_restore_and_reapply(lua):
    lua.execute('''
      attach(1,2); extension.onVehicleSpawned(2); extension.onUpdate(); assert(#rendered==2)
      vehicles[1]=nil; extension.onVehicleDestroyed(1); extension.onUpdate(); assert(#restored==1)
      addVehicle(1,'Truck',nil,true); extension.onVehicleSpawned(1); extension.onUpdate()
      assert(#rendered==3)
      extension.onExtensionUnloaded(); assert(#restored==2)
      extension.onDeserialized(); extension.onUpdate(); assert(#rendered==4)
      extension.onClientEndMission(); vehicles={}; extension.onUpdate(); assert(#restored==2)
    ''')


def test_render_failure_restores_partial_work_without_repeated_retries(lua):
    lua.execute('''
      failRender=true; attach(1,2); assert(#logs==1 and #restored==1)
      extension.onUpdate(); assert(#logs==1 and #restored==1 and #rendered==1)
      failRender=false; extension.onVehicleSpawned(2); extension.onUpdate(); assert(#rendered==2)
    ''')


def test_native_template_path_alias_and_self_coupling(lua):
    lua.execute('''
      vehicles[1].fields.licenseDesign='/beamxp.sktemplate.json'
      attach(1,1); assert(#rendered==0)
      attach(1,2); assert(#rendered==1)
    ''')


def test_blank_original_registration_is_restored_without_generating_text(lua):
    lua.execute('''
      vehicles[2].fields.licenseText=''; attach(1,2); detach()
      assert(restored[1].text=='')
    ''')


def test_separate_bootstrap_loads_beside_legacy_plate_loader(lua):
    lua.execute('''
      modes={}; loaded={}
      function setExtensionUnloadMode(name,mode) modes[name]=mode end
      extensions={load=function(name) loaded[name]=true end}
    ''')
    lua.execute((ASSETS / 'modScript.lua').read_text())
    lua.execute("assert(loaded.beamxpPlateLoader and not loaded.beamxpTrailerPlates)")
    lua.execute((ASSETS / 'trailerModScript.lua').read_text())
    lua.execute("assert(loaded.beamxpTrailerPlates and modes.beamxpTrailerPlates=='manual')")
