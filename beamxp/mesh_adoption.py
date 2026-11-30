"""2026-11-18: Apply prepared facade adoption without rebuilding prop frames."""

import math
import re

import numpy as np

from beamxp.core.geometry import brg_rotation_matrix3, euler_yzx_from_matrix3


def preview_prop_matrix(matrix, node_matrix, adoption):
    """2026-11-18: Undo the local mirror, then carry the complete prop pose."""
    pivot = np.eye(4)
    pivot[:3, 3] = node_matrix[:3, 3]
    reflection = np.diag([-1., 1., 1., 1.])
    return (np.asarray(matrix).reshape(4, 4) @ pivot @ reflection
            @ np.asarray(adoption['prop_local_transform']) @ np.linalg.inv(pivot))


def rewrite_prop_row(core, row, adoption, options_index=None):
    # 2026-11-18: common/jbeam/sections/meshs.lua/processProps sets the pivot
    # after node transforms, but sets baseRotationGlobal directly. Preserve the
    # row's local animation, func, limits and node references unchanged.
    position = core.vector_from_row(row, 'baseTranslationGlobal')
    angles = core.vector_from_row(row, 'baseRotationGlobal')
    if position is None or angles is None:
        raise ValueError('Adopted Mirror prop has no resolved global rest pose')
    pose = np.eye(4)
    pose[:3, :3] = brg_rotation_matrix3(math.radians(v) for v in angles)
    pose[:3, 3] = core.pos_after_node_transforms(row, position)
    pose = pose @ np.asarray(adoption['prop_local_transform'])
    position = core.pos_before_node_transforms(row, tuple(pose[:3, 3]))
    angles = euler_yzx_from_matrix3(pose[:3, :3].T.tolist())
    row = core.replace_or_append_prop_translation_global(row, position, options_index)
    return core.replace_or_append_prop_rotation_global(row, angles, options_index)


def declared_prop_names(core, directory):
    """2026-11-18: Optional disabled props still ship as independent baked copies."""
    names = set()
    for path in sorted(directory.rglob('*.jbeam')):
        for body, _ in core.build_part_body_index({str(path): path.read_text(encoding='utf-8')}).values():
            array = core.transform_helpers.extract_named_array(body, 'props')
            if array:
                names.update(core.prop_row_mesh(row) for row in core.iter_active_top_level_rows(array))
    return names - {'', None, 'mesh'}


def patch_prop_rows(core, directory, adoptions):
    """2026-11-18: Each generated name retains one independently animated prop."""
    from beamxp import transform_helpers

    changed = set()
    for path in sorted(directory.rglob('*.jbeam')):
        text = path.read_text(encoding='utf-8')

        def rewrite(array):
            rows = core._section_node_transform_rows(array)
            edits = []
            header_size = None
            for start, end in core._active_top_level_spans(array, modifiers=False):
                row = rows.get(start, array[start:end])
                if header_size is None:
                    header_size = len(core.split_top_level_values(row))
                name = core.prop_row_mesh(row)
                if name in adoptions:
                    edits.append((start, end, rewrite_prop_row(core, row, adoptions[name], header_size)))
                    changed.add(name)
            for start, end, value in reversed(edits):
                array = array[:start] + value + array[end:]
            return array

        result = text
        masked = transform_helpers.mask_comments_preserve_offsets(text)
        for match in reversed(list(re.finditer(r'"props"\s*:[\s,]*\[', masked))):
            start = masked.rfind('[', match.start(), match.end())
            end = transform_helpers.find_matching(text, start, '[', ']')
            result = result[:start] + rewrite(text[start:end]) + result[end:]
        if result != text:
            path.write_text(result, encoding='utf-8')
    return changed


def unmirror_prop_geometry(core, tree, node_names):
    """2026-11-18: Restore local handedness; pivot/rest movement stays in JBeam."""
    from beamxp import transform_helpers

    root = tree.getroot()
    library = root.find('c:library_geometries', core.NS)
    geometries = {g.get('id'): g for g in library}
    used = {e.get('id') for e in root.iter() if e.get('id')}
    copied = {}
    for node in root.findall('.//c:node', core.NS):
        if node.get('id') not in node_names:
            continue
        for instance in node.findall('.//c:instance_geometry', core.NS):
            name = instance.get('url', '').lstrip('#')
            if name not in copied:
                geometry = transform_helpers.mirrored_geometry(geometries[name], name)
                ids = {}
                for element in geometry.iter():
                    old = element.get('id')
                    if old:
                        base = new = f'{old}__beamxp_adopted'
                        ordinal = 1
                        while new in used:
                            ordinal += 1
                            new = f'{base}_{ordinal}'
                        used.add(new)
                        ids[old] = new
                        element.set('id', new)
                for element in geometry.iter():
                    for attr, value in list(element.attrib.items()):
                        if value.startswith('#') and value[1:] in ids:
                            element.set(attr, '#' + ids[value[1:]])
                library.append(geometry)
                copied[name] = ids[name]
            instance.set('url', '#' + copied[name])
