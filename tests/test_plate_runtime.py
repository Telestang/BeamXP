"""Production archive wiring and optional Lua callback regression checks."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from beamxp.core.sjson import decode
from beamxp.plates import generator

try:
    from lupa import LuaRuntime
except ImportError:
    LuaRuntime = None

ASSETS = Path(generator.__file__).with_name('runtime')
FIXTURE = '''
function deepcopy(value)
  if type(value)~='table' then return value end
  local result={}; for k,v in pairs(value) do result[k]=deepcopy(v) end; return result
end
function log(level,tag,message) report=message end
function jsonReadFile() return catalog end
package.preload['jbeam/utils']=function() return {
  getFlexbodyPosRotAfterNodeRotateOffsetMove=function(row,x,y,z)
    if row.testOffset then return x,y+row.testOffset,z end
  end
} end
'''


def plate_data():
    return {
        'activePartsData': {
            'design': {'beamxpLoadTimePlates': 1, 'licenseplate_path': 'test/design.json'},
            'front': {'licenseplateFormat': '52-11'}, 'rear': {'licenseplateFormat': '52-11'},
        },
        'config': {'licenseName': 'KEEP 123'},
        'nodes': {0: {'pos': {'x': 0, 'y': 0, 'z': 0}}, 1: {'pos': {'x': 0, 'y': 1, 'z': 0}}},
        'refNodes': {0: {'ref': 0, 'back': 1}},
        'flexbodies': {
            0: {'mesh': 'licenseplate-52-11', 'pos': {'x': 0, 'y': -2, 'z': 0.5}, 'partOrigin': 'front'},
            1: {'mesh': 'licenseplate-52-11-r4', 'pos': {'x': 0, 'y': 2, 'z': 0.5}, 'partOrigin': 'rear',
                'materialOverride': [['unrelated', 'keep']]},
        },
    }


def instance(data):
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute(FIXTURE)
    lua.globals().catalog = lua.table_from(json.loads((ASSETS / 'mesh_catalog.json').read_text()), recursive=True)
    lua.globals().data = lua.table_from(data, recursive=True)
    lua.globals().extension = lua.execute((ASSETS / 'beamxpPlateLoader.lua').read_text())
    return lua


class PlateRuntimeArchiveTests(unittest.TestCase):
    def test_native_strength_reaches_both_formats_and_both_sides(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for strength, expected in ((0, 0), (1, 4), (2, 8), (9, 8), (-1, 0)):
                cfg = generator.default_plate_config()
                cfg['embossStrength'] = strength
                output = generator._emit_design(cfg, root, 'strength', {}, set_id='strength')
                legacy_path = root / output.design_json_rel
                native = json.loads(legacy_path.with_suffix('.sktemplate.json').read_text())
                self.assertNotIn('vars', native)
                self.assertEqual(set(native['format']), {'52-11', '30-15', 'bhdc-rear-wide', 'bhdc-rear-2-1'})
                for block in native['format'].values():
                    self.assertEqual(block['emboss'], expected)
                    self.assertIn('normal', block['maps'])
                self.assertTrue(legacy_path.is_file())

    def test_library_exports_runtime_and_legacy_formats_without_registration_rule(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / 'plates.zip'
            cfg = generator.default_plate_config()
            generator.export_plate_sets([{'id': 'test', 'name': 'Test', 'config': cfg}], target)
            with ZipFile(target) as archive:
                parts = decode(archive.read('vehicles/common/licenseplates/bhdc_plate_sets.jbeam').decode())
                part = parts[generator.library_plate_part_id('test')]
                self.assertEqual(part['beamxpLoadTimePlates'], 1)
                self.assertNotIn('licenseName', part)
                design = json.loads(archive.read(part['licenseplate_path']))
                self.assertNotIn('vars', design)
                self.assertNotIn('gen', design['data'])
                self.assertTrue({'bhdc-rear-wide', 'bhdc-rear-2-1'} <= design['data']['format'].keys())
                self.assertIn('scripts/beamxpPlateLoader/modScript.lua', archive.namelist())
                self.assertIn(generator._REAR_FALLBACK_PATH, archive.namelist())
                generator._write_plate_runtime(root / 'standalone')
                for asset in (root / 'standalone').rglob('*'):
                    if asset.is_file():
                        self.assertEqual(asset.read_bytes(), archive.read(asset.relative_to(root / 'standalone').as_posix()))


@unittest.skipIf(LuaRuntime is None, 'Install lupa to execute the game extension callbacks')
class PlateRuntimeLuaTests(unittest.TestCase):
    def test_preparation_is_isolated_idempotent_and_keeps_registration(self):
        lua = instance(plate_data())
        lua.execute('''
          oldPart=data.activePartsData.rear; oldRow=data.flexbodies[1]
          extension.onJbeamLoadingPhase2(nil,7,data)
          assert(data.activePartsData.rear.licenseplateFormat=='bhdc-rear-wide',report)
          assert(oldPart.licenseplateFormat=='52-11' and #oldRow.materialOverride==1)
          assert(data.flexbodies[1].materialOverride[1][2]=='keep')
          assert(data.flexbodies[1].materialOverride[2][2]=='beamxpPlateRear_52-11')
          assert(not data.flexbodies[0].materialOverride)
          assert(data.config.licenseName=='KEEP 123')
          extension.onJbeamLoadingPhase2(nil,7,data)
          assert(#data.flexbodies[1].materialOverride==2)
          core_vehicle_manager={getVehicleData=function() return {vdata=deepcopy(data)} end}
          extension.onVehicleSpawned(8); assert(report==data.beamxpPlateLoaderReport)
        ''')

    def test_existing_conversions_and_unmarked_designs_are_untouched(self):
        for rear_format in ('bhdc-rear-wide', 'bhdc-rear-2-1'):
            data = plate_data()
            data['activePartsData']['rear']['licenseplateFormat'] = rear_format
            lua = instance(data)
            lua.execute('''
              before=data.activePartsData; row=data.flexbodies[1]
              extension.onJbeamLoadingPhase2(nil,7,data)
              assert(data.activePartsData==before and data.flexbodies[1]==row and report==nil)
            ''')
        lua = instance(plate_data())
        lua.execute('''
          data.activePartsData.design.beamxpLoadTimePlates=nil
          extension.onJbeamLoadingPhase2(nil,7,data); assert(report==nil)
        ''')

    def test_ambiguous_layout_and_overrides_fail_atomically(self):
        for mutation in (
            'data.flexbodies[1].pos.y=-1.9',
            'data.flexbodies[1].pos=nil',
            "data.flexbodies[1].partOrigin='front'",
            "data.flexbodies[1].materialOverride={{'licenseplate-52-11','existing'}}",
            'data.flexbodies[1]=nil',
            'data.refNodes=nil',
        ):
            with self.subTest(mutation=mutation):
                lua = instance(plate_data())
                lua.execute(mutation)
                lua.execute('''
                  before=data.activePartsData; rows=data.flexbodies
                  extension.onJbeamLoadingPhase2(nil,7,data)
                  assert(report:find('FAILED'),report)
                  assert(data.activePartsData==before and data.flexbodies==rows)
                  assert(data.activePartsData.rear.licenseplateFormat=='52-11')
                  assert(data.config.licenseName=='KEEP 123')
                ''')

    def test_position_transform_and_mixed_formats(self):
        data = copy.deepcopy(plate_data())
        data['flexbodies'][1].update(mesh='licenseplate', testOffset=-6)
        data['activePartsData']['rear']['licenseplateFormat'] = '30-15'
        lua = instance(data)
        lua.execute('''
          extension.onJbeamLoadingPhase2(nil,7,data)
          assert(data.activePartsData.front.licenseplateFormat=='bhdc-rear-wide',report)
          assert(data.activePartsData.rear.licenseplateFormat=='30-15')
        ''')
        data['flexbodies'][1].pop('testOffset')
        lua = instance(data)
        lua.execute('''
          extension.onJbeamLoadingPhase2(nil,7,data)
          assert(data.activePartsData.rear.licenseplateFormat=='bhdc-rear-2-1',report)
          assert(data.flexbodies[1].materialOverride[2][2]=='beamxpPlateRear_30-15')
        ''')


if __name__ == '__main__':
    unittest.main()
