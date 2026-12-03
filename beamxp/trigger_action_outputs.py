"""Publish generated mirror selectors against the mirror meshes fitted by BeamNG."""

from collections import ChainMap, Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from functools import cached_property

from beamxp.core import sjson
from beamxp.jbeam_copy_edit import edit_value
from beamxp.jbeam_structure_visuals import _set_field
from beamxp.jbeam_structures import _table_rows
from beamxp.trigger_action_features import rebind_mirror_action


def _mirror_rows(core, selected, index, identities, relocations):
    result = defaultdict(list)
    for item in core.selected_part_instances(selected):
        part = item['part_id']
        found = index.get(part)
        if not found or '"mirrors"' not in found[0]:
            continue
        array = core.transform_helpers.extract_named_array(found[0], 'mirrors')
        if not array:
            continue
        scope = core.part_instance_variable_scope(selected, item)
        if '$' in array:
            array = core.resolve_jbeam_row_strings(array, scope)
        # 2026-12-02: rewrite_mirror_rows preserves row order. Keep the ordinal
        # even when a fitted slot option disables another glass on this part.
        for ordinal, _, _, row in _table_rows(sjson.decode(array), core.part_instance_options(item)):
            if row.get('disable') or (isinstance(row.get('variables'), dict) and row['variables'].get('disable')):
                continue
            mesh = row.get('mesh')
            if isinstance(mesh, str) and mesh and '$' not in mesh:
                owner = identities[part][0] if part in identities else relocations.get(part, part)
                result[owner, ordinal].append(mesh)
    return result


class GeneratedPartIndex:
    """Index only the new clone bodies since the last mirror selector was bound."""

    def __init__(self, core, context, bodies):
        self.core, self.bodies = core, bodies
        self.index = ChainMap({}, context.part_body_index)
        self.cursor = 0

    def current(self):
        for i in range(self.cursor, len(self.bodies)):
            body = self.bodies[i]
            self.index[self.core.generation.clone_body_part_id(body)] = (body, 'generated.jbeam')
        self.cursor = len(self.bodies)
        return self.index


class FittedMirrorMeshes(Mapping):
    """Resolve the converted slot tree only when an action needs a mirror mesh."""

    def __init__(self, core, context, source, pc, clones, identities, relocations):
        self.core, self.context, self.source, self.pc = core, context, source, pc
        self.clones, self.identities, self.relocations = clones, identities, relocations

    @cached_property
    def bindings(self):
        core, context = self.core, self.context
        index = self.clones.current()
        selected = core.resolve_selected_parts(self.pc, context.jbeam_texts,
                                               vehicle_id=context.source_vehicle_id, part_body_index=index)
        old = _mirror_rows(core, self.source, context.part_body_index, {}, {})
        new = _mirror_rows(core, selected, index, self.identities, self.relocations)
        old_count = Counter(mesh for names in old.values() for mesh in names)
        new_count = Counter(mesh for names in new.values() for mesh in names)
        return {names[0]: new[key][0] for key, names in old.items()
                if len(names) == len(new.get(key, ())) == 1 and old_count[names[0]] == new_count[new[key][0]] == 1}

    def __getitem__(self, key):
        return self.bindings[key]

    def __iter__(self):
        return iter(self.bindings)

    def __len__(self):
        return len(self.bindings)


def write_definitions(directory, definitions):
    if definitions:
        output = directory / 'beamxp_controls'
        output.mkdir(exist_ok=True, parents=True)
        for name, action in definitions.items():
            # 2026-12-02: The remapper derives this private action name from the
            # complete bound action and owner. Identical actions across trims share a file.
            if not name.startswith('beamxp_control_') or not name.removeprefix('beamxp_control_').isalnum():
                raise ValueError(f'Invalid generated control action name {name!r}')
            path = output / f'{name}.interaction.json'
            data = sjson.encode_beamng_json({'fileversion': 2, 'actions': {name: action}}, indent=2)
            if path.exists():
                if path.read_text(encoding='utf-8') != data:
                    raise ValueError(f'Conflicting generated control actions for {name!r}')
            else:
                path.write_text(data, encoding='utf-8')


def rebind_definitions(directory, renames):
    changed, names = [], set()
    for path in sorted((directory / 'beamxp_controls').glob('beamxp_control_*.interaction.json')):
        document = sjson.decode(path.read_text(encoding='utf-8'))
        actions = document['actions']
        name = path.name.removesuffix('.interaction.json')
        if name not in actions:
            continue
        names.add(name)
        update = rebind_mirror_action(actions.get(name), renames)
        if update:
            actions[name] = update
            path.write_text(sjson.encode_beamng_json(document, indent=2), encoding='utf-8')
            changed.append(str(path))
    return changed, names


def rebind_events(array, renames, private_names):
    if 'beamxp_control_' not in array:
        return array, 0
    original = sjson.decode(array)
    table = deepcopy(original)
    count = 0
    for _, header, values, row in _table_rows(table):
        if row.get('id') not in private_names:
            continue
        update = rebind_mirror_action(row, renames)
        if update:
            for phase, value in update.items():
                if row.get(phase) != value:
                    _set_field(values, header, phase, value)
            count += 1
    return (edit_value(array, original, table), count) if count else (array, 0)


def rebind_glass(array, renames):
    # 2026-12-02: Generated mirrors rows can span multiple lines after their
    # aiming and UI columns change. Update the actual table cell in either layout.
    original = sjson.decode(array)
    table = deepcopy(original)
    count = 0
    for _, header, values, row in _table_rows(table):
        mesh = row.get('mesh')
        if isinstance(mesh, str) and mesh in renames and renames[mesh] != mesh:
            _set_field(values, header, 'mesh', renames[mesh])
            count += 1
    return (edit_value(array, original, table), count) if count else (array, 0)
