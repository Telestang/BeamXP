"""Fitted JBeam light props for the textured forecourt."""

import base64
import io
import math
import struct
import zipfile
from functools import lru_cache
from pathlib import Path

from PIL import Image

from beamxp.core import sjson
from beamxp.dipped_beams import apply_dipped_beam_aim, direct_dipped_beam_plan
from beamxp.jbeam_structures import _table_rows
from beamxp.lamp_placement import follow_lamp_meshes, lamp_pose_text
from beamxp.preview_vehicle_state import RENDER_STATES, resolved_state_values

COOKIE_SIZE = 192
# 2026-12-08: DXGI sRGB formats include the BC7_UNORM_SRGB used by the
# shared projector bulbs. Store linear RGB alongside legacy untagged cookies.
_SRGB_TO_LINEAR = [round(255 * (c / 3294.6 if c <= 10 else ((c / 255 + .055) / 1.055)**2.4)) for c in range(256)]


@lru_cache(maxsize=48)
def _cookie_layers(path, size, stamp, names):
    # 2026-12-08: Compiled .color.dds can satisfy a vehicle's .color.png
    # reference. Keep the cookie's RGB and top-down orientation for projection.
    result = {}
    with zipfile.ZipFile(path) as archive:
        members = {key.lower(): key for key in archive.namelist()}
        for name in names:
            candidates = (name, name[:-4] + '.dds') if name.endswith('.png') else (name,)
            member = next((members[key] for key in candidates if key in members), None)
            if not member or archive.getinfo(member).file_size > 32 * 1024**2:
                continue
            try:
                raw = archive.read(member)
                srgb = (len(raw) >= 148 and raw[:4] == b'DDS ' and raw[84:88] == b'DX10'
                        and struct.unpack_from('<I', raw, 128)[0] in (29, 72, 75, 78, 91, 93, 99))
                with Image.open(io.BytesIO(raw)) as image:
                    pixels = image.convert('RGB')
                    if srgb or image.format == 'PNG' and ('srgb' in image.info or '.color.' in member.lower()):
                        pixels = pixels.point(_SRGB_TO_LINEAR * 3)
                    pixels = pixels.resize((COOKIE_SIZE, COOKIE_SIZE), Image.Resampling.LANCZOS)
                result[name] = base64.b64encode(pixels.tobytes()).decode('ascii')
            except (OSError, ValueError, NotImplementedError):
                continue
    return result


def cookie_images(context, names, fitted_archives=()):
    from beamxp.core.files import beamng_game_common_zips, common_zip_candidates

    paths = (Path(context.source_zip), *fitted_archives, *common_zip_candidates(Path(context.source_zip)),
             *(p.parent.parent.parent / 'gameengine.zip' for p in beamng_game_common_zips()))
    found = {}
    for path in dict.fromkeys(paths):
        missing = tuple(sorted(names - found.keys()))
        if not missing:
            break
        try:
            stat = Path(path).stat()
            found.update(_cookie_layers(path, stat.st_size, stat.st_mtime_ns, missing))
        except (OSError, zipfile.BadZipFile):
            continue
    return found


def _rgb(value):
    if isinstance(value, dict):
        value = [value.get(key, 0) for key in 'rgb']
    elif isinstance(value, str):
        value = bytes.fromhex(value[1:]) if value.startswith('#') else value.replace(',', ' ').split()
    channels = list(map(float, value[:3]))
    if len(channels) != 3:
        raise ValueError('invalid light colour')
    return [min(1., max(0., c / 255.)) for c in channels]


def _emitter(core, header, row, nodes, signals):
    # 2026-12-08: meshs.lua/processProps sets the pose, cone, intensity and
    # cookie on the fitted prop. props.lua/updateGFX drives it from its func.
    kind = row.get('mesh')
    if kind not in ('SPOTLIGHT', 'POINTLIGHT') or row.get('disable'):
        return None
    if any(row.get(key) not in nodes for key in header[2:5]):
        return None
    channel = row.get('func')
    scaling = row.get('lightScaling')
    low, high = 0., 1.
    if isinstance(scaling, dict):
        low, high = float(scaling.get('brightnessMinInput', 0)), float(scaling.get('brightnessMaxInput', 1))
    levels = [max(0., min(1., (float(values.get(channel, 0) or 0) - low) / max(1e-6, high - low)))
              for values in signals]
    if not any(levels):
        return None
    pose = lamp_pose_text(header, row)
    position = core.prop_row_pivot_position(pose, nodes, nodes[row[header[2]]])
    rest, _ = core.prop_rest_rotation_override(pose, nodes)
    if position is None or rest is None:
        return None
    point = kind == 'POINTLIGHT'
    intensity = float(row.get('lightBrightness', 1))
    if not point and 'lightIntensityCd' in row:
        intensity = float(row['lightIntensityCd']) / 5000
    if point and 'lightIntensityLm' in row:
        intensity = float(row['lightIntensityLm']) / (5000 * 4 * math.pi)
    reach = float(row.get('lightRange', 10))
    if reach <= 0 or intensity <= 0:
        return None
    outer = min(179., max(1., float(row.get('lightOuterAngle', 45))))
    inner = min(outer, max(0., float(row.get('lightInnerAngle', 40))))
    cookie = str(row.get('cookieName') or '').replace('\\', '/').lstrip('/').lower()
    if cookie.startswith('$') or point:
        cookie = ''
    return {'position': position, 'axes': [list(axis) for axis in zip(*rest, strict=True)], 'point': point, 'range': reach,
            'colour': _rgb(row.get('lightColor') or (0, 0, 0)), 'brightness': intensity,
            'inner': inner, 'outer': outer, 'shadows': bool(row.get('lightCastShadows')),
            'cookie': cookie, 'levels': levels}


def fitted_projectors(core, context, selected, nodes, signals, mount_meshes, *, bake=None, excluded=(),
                      skip_roots=(), only_roots=(), relocated_hand=None, cancel_check=None):
    from beamxp.source_analysis_inputs import source_analysis_inputs

    rows_cache = source_analysis_inputs(context)
    instances = core.selected_part_instances(selected)
    aims = direct_dipped_beam_plan(core, context, selected, nodes, excluded, {}) if bake else {}
    by_id = {inst.get('instance_id'): inst['part_id'] for inst in instances}
    result = []
    for instance in instances:
        if cancel_check:
            cancel_check()
        path = instance.get('slot_path') or '/'
        if path.startswith(skip_roots) or (only_roots and not path.startswith(only_roots)):
            continue
        part = instance['part_id']
        body = core.part_body_for_context(context, part)
        if not body or not any(kind in body[0] for kind in core.transform_helpers.LIGHT_PROP_TYPES):
            continue
        array = core.part_named_array_for_context(context, part, 'props')
        if not array:
            continue
        variables = core.part_instance_variable_scope(selected, instance)
        inherited = core.part_instance_options(instance)
        parent_id = by_id.get(instance.get('parent_instance_id'))
        mounted_bulb = parent_id and '$electric' in variables and '$deformGroup' in variables
        if relocated_hand and '$lightPattern' in array:
            variables = {**variables, '$lightPattern': relocated_hand}
        if bake and part not in excluded:
            if '$lightPattern' in array and parent_id not in excluded:
                variables = {**variables, '$lightPattern': bake.target_hand}
            parent = core.part_body_for_context(context, parent_id) if mounted_bulb and parent_id not in excluded else None
            if parent:
                placements = core.swapped_light_slot_placements(context, parent[0], bake.object_modes, bake.structural_sources)
                placement = placements.get(variables['$electric'])
                if placement:
                    coordinates = (*placement['pos'], *placement['rot'])
                    variables = {**variables, **dict(zip(core.LIGHT_PLACEMENT_KEYS, coordinates, strict=True))}
            if '"flexbodies"' in body[0]:
                transforms = {mesh: (mode, core.signed_delta_for_target(bake.target_hand, bake.translate_magnitudes.get(mesh, 0.)))
                              for mesh in core.part_mesh_names_for_context(context, part)
                              if (mode := bake.object_modes.get(mesh)) in (core.MODE_MIRROR, core.MODE_MIRROR_POSITION, core.MODE_TRANSLATE)}
                if transforms:
                    array = follow_lamp_meshes(core, array, body[0], transforms, bake, nodes, inherited,
                                               core.part_instance_options(instance, 'flexbodies'), selected)
            if part in aims:
                array = apply_dipped_beam_aim(core, array, aims[part], nodes, inherited)
        try:
            table = rows_cache.get(core, 'preview_light_props', (array,), variables,
                                   lambda a=array, v=variables: sjson.decode(core.resolve_jbeam_row_strings(a, v)))
        except sjson.SJSONError:
            continue
        options = core.part_instance_options(instance, 'props')
        handed = {i for i, _, _, row in _table_rows(sjson.decode(array), options)
                  if '$lightPattern' in str(row.get('cookieName', ''))} if '$lightPattern' in array else set()
        first = len(result)
        for i, header, _, row in _table_rows(table, options):
            try:
                lamp = _emitter(core, header, row, nodes, signals)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
                continue
            if lamp:
                if relocated_hand:
                    x, y, z = lamp['position']
                    lamp['position'] = (-x, y, z)
                    lamp['axes'] = core.mirror_rotation_matrix_x(lamp['axes'])
                # 2026-12-08: The stock dipped bulb can share lowhighbeam with
                # tail and position lamps. Sidelights has no dipped-beam request.
                if i in handed and row.get('func') in ('lowhighbeam', 'lowhighbeam_filament'):
                    lamp['levels'][RENDER_STATES[1:].index('Sidelights')] = 0.
                result.append(lamp)
        if len(result) > first:
            mount_meshes.update(core.part_mesh_names_for_context(context, part))
            if mounted_bulb:
                mount_meshes.update(core.part_mesh_names_for_context(context, parent_id))
    return result


def projector_signals(custom):
    return [resolved_state_values(state, custom) for state in RENDER_STATES[1:]]
