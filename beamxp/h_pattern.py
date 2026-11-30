"""2026-11-22: Preserve manual shift gates when their controls are reflected."""

import json
import math
from functools import lru_cache

import numpy as np

from beamxp.core import sjson


def controller_axes(documents, controllers=None):
    from beamxp.jbeam_structures import _table_rows

    if controllers is None:
        controllers = [row for doc in documents.values()
                       for _, _, _, row in _table_rows(doc.get('controller'))
                       if row.get('disable') is not True]
    bindings = {}
    for row in controllers:
        if row.get('fileName') != 'propAnimation/hPattern':
            continue
        # 2026-11-22: vehicle/controller.lua::init merges the named section
        # over the controller row. hPattern.lua::init then chooses these two
        # electrics names, independently of mesh names or gearbox gear count.
        name = row.get('name') or row['fileName']
        for axis in ('x', 'y'):
            key = 'electricsName' + axis.upper() + 'Axis'
            overrides = [doc[name][key] for doc in documents.values()
                         if isinstance(doc.get(name), dict) and key in doc[name]]
            values = overrides or [row.get(key, 'hPatternAxis' + axis.upper())]
            for value in values:
                if isinstance(value, str) and value and '$' not in value:
                    bindings.setdefault(value, set()).add(axis if all(v == value for v in values) else '?')
    return {name: next(iter(axes)) for name, axes in bindings.items() if len(axes) == 1 and '?' not in axes}


@lru_cache(maxsize=128)
def _document(part, source):
    return sjson.decode(source)[part]


def axes_for_selection(core, context, selected):
    from beamxp.jbeam_structures import _table_rows

    sources = []
    controllers = []
    for instance in core.selected_part_instances(selected):
        part = str(instance.get('part_id') or '')
        found = core.part_body_for_context(context, part)
        if not found:
            continue
        scope = core.part_instance_variable_scope(selected, instance)
        sources.append((part, found[0], scope))
        if '"controller"' not in found[0]:
            continue
        document = _document(part, found[0])
        for _, _, _, row in _table_rows(document.get('controller')):
            resolved = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(row), scope))
            if resolved.get('disable') is not True and resolved.get('fileName') == 'propAnimation/hPattern':
                controllers.append(resolved)
    if not controllers:
        return {}
    names = {row.get('name') or row['fileName'] for row in controllers}
    documents = {}
    # 2026-11-22: Only controller/config-bearing parts need decoding. Cache
    # immutable source parses across trims; do no geometry or texture work.
    for index, (part, source, scope) in enumerate(sources):
        if not any(json.dumps(name) in source for name in names):
            continue
        doc = _document(part, source)
        config = {name: doc[name] for name in names if isinstance(doc.get(name), dict)}
        documents[index] = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(config), scope))
    return controller_axes(documents, controllers)


def _negative(value):
    if type(value) in (int, float) and math.isfinite(value):
        return -value if value else value
    if isinstance(value, str) and value.startswith('$'):
        expression = value.removeprefix('$=')
        return '$=-(' + expression + ')'
    raise ValueError('Unresolved H-pattern animation coefficient')


def _linear_value(coefficients, values):
    terms, total = [], 0.
    for coefficient, value in zip(coefficients, values):
        if abs(coefficient) < 1e-12:
            continue
        if type(value) in (int, float) and math.isfinite(value):
            total += coefficient * value
        elif isinstance(value, str) and value.startswith('$'):
            terms.append(f'({coefficient:.15g})*({value.removeprefix("$=")})')
        else:
            raise ValueError('Unresolved H-pattern prop translation')
    if not terms:
        return total
    return '$=' + '+'.join([f'({total:.15g})', *terms])


def reflect_prop_animation(effective, rewritten, header, node_positions, axis):
    """Reflect q(-X,Y), including offsets/clamps and the prop's node basis."""
    from beamxp.jbeam_structure_motion import option_replacements
    from beamxp.jbeam_structure_visuals import _translation_basis

    updates = {}
    rotation = effective.get('rotation')
    translation = effective.get('translation')
    if not isinstance(rotation, dict) or not isinstance(translation, dict):
        raise TypeError('H-pattern prop requires resolved animation vectors')
    # 2026-11-22: meshs.lua::processProps defines intrinsic -X,-Z,-Y
    # animated Euler axes. Conjugating by local X reflection keeps X and
    # negates Y/Z, in that same order. props.lua::updateProp clamps AFTER
    # multiplying: negate the X input multiplier, not its offset or limits.
    updates['rotation'] = {**rotation, **{key: _negative(rotation[key]) for key in ('y', 'z') if key in rotation}}
    if axis == 'x':
        updates['multiplier'] = _negative(effective.get('multiplier', 1))
    if isinstance(effective.get('translationGlobal'), dict):
        global_translation = effective['translationGlobal']
        updates['translationGlobal'] = {**global_translation, 'x': _negative(global_translation.get('x', 0))}
        if effective.get('translationUseMeters') is True:
            # 2026-11-22: meshs.lua converts translationGlobal through the
            # raw node basis even when the prop uses normalized metre axes.
            raw = _translation_basis(effective, node_positions, False)
            used = _translation_basis(effective, node_positions, True)
            mapping = raw @ np.linalg.solve(used, np.diag([-1., 1., 1.]) @ used) @ np.linalg.inv(raw)
            vector = [global_translation.get(key, 0) for key in ('x', 'y', 'z')]
            updates['translationGlobal'] = {key: _linear_value(mapping[i], vector) for i, key in enumerate(('x', 'y', 'z'))}
    elif any(value != 0 for value in translation.values()):
        basis = _translation_basis(effective, node_positions, effective.get('translationUseMeters') is True)
        reflection = np.diag([-1., 1., 1.])
        mapping = np.linalg.solve(basis, reflection @ basis)
        vector = [translation.get(key, 0) for key in ('x', 'y', 'z')]
        updates['translation'] = {key: _linear_value(mapping[i], vector) for i, key in enumerate(('x', 'y', 'z'))}
    target = sjson.decode(rewritten)
    for index, value in option_replacements(header, target, updates).items():
        if index == len(target):
            target.append(value)
        else:
            target[index] = value
    return sjson.encode_beamng_json(target)
