"""2026-11-21: Publish a coherent conversion through native JBeam slot compatibility."""

from __future__ import annotations

import copy
import hashlib
import re
from collections import defaultdict, deque

from beamxp import transform_helpers
from beamxp.conversion_config_edits import SlotEdit, patch_config
from beamxp.core import sjson
from beamxp.jbeam_copy_edit import edit_part
from beamxp.jbeam_structures import _table_rows
from beamxp.mirror_controls import label_for_side
from beamxp.optional_fitments import normalize_source_pc


def dependency_type(vehicle, hand, part):
    token = hashlib.sha256(part.encode('utf-8')).hexdigest()[:16]
    model = hashlib.sha256(vehicle.encode('utf-8')).hexdigest()[:12]
    return f'beamxp_{model}_{hand.lower()}_{token}'


def _private_type(vehicle, hand, part, document):
    kind = dependency_type(vehicle, hand, part)
    types = document.get('slotType', [])
    types = [types] if isinstance(types, str) else types
    # 2026-11-21: licenseplatesSkins.lua/process recognizes semantic markers
    # inside slot types. Preserve these on the otherwise exclusive type.
    if any('licenseplate_design' in value for value in types):
        kind += '_licenseplate_design'
    elif any('_licenseplate' in value for value in types):
        kind += '_licenseplate'
    if any('skin_' in value or value == 'paint_design' for value in types):
        kind += '_skin_'
    return kind


def _decode(body):
    repaired, _notes = sjson.repair_invalid_numbers(body)
    return next(iter(sjson.decode('{' + repaired + '}').values()))


def _name(body):
    reader = sjson._Reader(body)
    return reader.read_key(reader.skip_space(0))[0]


def _enabled(row):
    return not (row.get('disable') is True or (isinstance(row.get('variables'), dict)
                                              and row['variables'].get('disable') is True))


def _slots(document):
    # 2026-11-21: io.lua/processSlotsDestructive upgrades v1 first, including
    # its options, and ignores slots2 when both sections exist.
    legacy = 'slots' in document
    table = document.get('slots' if legacy else 'slots2', [])
    if legacy and table and isinstance(table[0], list) and table[0][0] != 'type':
        table = [['type', 'default', 'description'], *table]
    rows = []
    for _index, _header, _values, effective in _table_rows(table):
        if not _enabled(effective):
            continue
        row = copy.deepcopy(effective)
        if legacy:
            row['name'] = row.get('name', row['type'])
            row['allowTypes'] = [row.pop('type')]
            row['denyTypes'] = []
        rows.append(row)
    return rows


def _edit_slots(document, changes):
    if not changes:
        return
    # 2026-11-21: Copy the authored table, including disabled rows, custom
    # columns and persistent modifiers. Only compatibility cells need edits.
    legacy = 'slots' in document
    table = document['slots' if legacy else 'slots2']
    if legacy:
        # 2026-11-21: Scoped slot names and multiple allowed dependency types
        # require slots2. Upgrade the schema without flattening row options.
        if table and isinstance(table[0], list) and table[0][0] != 'type':
            table.insert(0, ['type', 'default', 'description'])
        old_header = table[0]
        header = ['name', 'allowTypes', 'denyTypes',
                  *(key for key in old_header if key not in {'type', 'name', 'allowTypes', 'denyTypes'})]
        for index, _keys, values, row in list(_table_rows(table)):
            authored = dict(zip(old_header, values))
            table[index] = [row.get('name', row['type']), [row['type']], [],
                            *(authored.get(key) for key in header[3:]), *values[len(old_header):]]
        table[0] = header
        document.pop('slots')
        document['slots2'] = table
    header = table[0]
    active = [(index, effective) for index, _keys, _values, effective in _table_rows(table) if _enabled(effective)]
    for ordinal, fields in changes.items():
        index, effective = active[ordinal]
        row = table[index]
        # 2026-11-21: tableSchema.lua/processJbeamTableRow accepts at most one
        # trailing options cell. The diagnostic reader is more permissive.
        if len(row) > len(header) + 1:
            raise ValueError('Cannot edit a slot row with multiple trailing option cells.')
        for key, value in fields.items():
            if effective.get(key) == value:
                continue
            if key in header:
                column = header.index(key)
                while len(row) <= column:
                    row.append(None)
                row[column] = value
            else:
                while len(row) < len(header):
                    row.append(None)
                if len(row) == len(header) or not isinstance(row[-1], dict):
                    row.append({})
                row[-1][key] = value


def _content(document):
    result = {key: value for key, value in document.items()
              if key not in {'information', 'slots', 'slots2', 'slotType'}}
    # 2026-11-21: Repointed defaults alone are routing, but inherited transforms,
    # variables and other slot options are actual conversion changes.
    result['_slot_options'] = [{key: value for key, value in row.items()
                               if key not in {'name', 'default', 'allowTypes', 'denyTypes', 'description'}}
                              for row in _slots(document)]
    return result


class _Graph:
    def __init__(self, core, context, generated, aliases, check):
        self.core, self.context, self.check = core, context, check
        self.documents = dict(generated)
        self.aliases = aliases
        self.types = defaultdict(set)
        self.part_types = {}
        self.rows, self.edges, self.reverse = {}, {}, defaultdict(set)
        # 2026-11-21: Index declarations once; no mesh reads or optional-fitment
        # solves are needed to assemble a compatibility graph.
        for part, (body, _filename) in context.part_body_index.items():
            self.part_types[part] = tuple(transform_helpers.extract_part_slot_types(body))
        for part, document in generated.items():
            value = document.get('slotType', ())
            self.part_types[part] = (value,) if isinstance(value, str) else tuple(value)
        for part, types in self.part_types.items():
            for value in types:
                self.types[value].add(part)

    def document(self, part):
        if part not in self.documents:
            self.documents[part] = _decode(self.context.part_body_index[part][0])
        return self.documents[part]

    def fits(self, row):
        candidates = set().union(*(self.types[value] for value in row.get('allowTypes', ())))
        deny = set(row.get('denyTypes', ()))
        # 2026-11-21: io.lua/getCompatiblePartNamesForSlot applies denyTypes
        # to scalar and array types when listing actual picker alternatives.
        return {self.aliases.get(part, part) for part in candidates
                if deny.isdisjoint(self.part_types[part])}

    def walk(self, roots):
        pending = deque(sorted(roots))
        while pending:
            self.check()
            part = pending.popleft()
            if part in self.edges or part not in self.part_types:
                continue
            self.rows[part] = _slots(self.document(part))
            edges = []
            for row in self.rows[part]:
                children = self.fits(row)
                # 2026-11-21: fillSlots_rec loads the authored default without
                # calling partFitsSlot. Preserve that engine-supported route.
                default = self.aliases.get(row.get('default'), row.get('default'))
                if default in self.part_types:
                    children.add(default)
                edges.append(children)
                for child in sorted(children):
                    self.reverse[child].add(part)
                    if child not in self.edges:
                        pending.append(child)
            self.edges[part] = edges

    def ancestors(self, seeds):
        result, pending = set(seeds), list(seeds)
        while pending:
            for parent in self.reverse[pending.pop()]:
                if parent not in result:
                    result.add(parent)
                    pending.append(parent)
        return result

    def descendants(self, roots):
        result, pending = set(roots), list(roots)
        while pending:
            for children in self.edges.get(pending.pop(), ()):
                for child in children:
                    if child not in result:
                        result.add(child)
                        pending.append(child)
        return result


def _anchors(graph, roots, changed, affected):
    anchors = set()
    for root in sorted(roots):
        if root not in affected:
            continue
        if root in changed:
            anchors.add(root)
            continue
        frontier, seen, fallback = {root}, set(), None
        while frontier and not frontier & seen:
            seen.update(frontier)
            routes = [(row, children) for part in sorted(frontier)
                      for row, children in zip(graph.rows.get(part, ()), graph.edges.get(part, ()))
                      if children & affected]
            if not routes:
                break
            # 2026-11-21: There is no engine-defined interior flag. Use the
            # authored slot's UI description, only after proving it dominates
            # every change. Names never decide compatibility or placement.
            interior = all(re.search(r'\b(interior|dashboard)\b', str(row.get('description', '')), re.IGNORECASE)
                           for row, _children in routes)
            ids = {row['name'] for row, _children in routes}
            if len(ids) != 1 and not interior:
                break
            next_parts = set().union(*(children for _row, children in routes))
            fallback = fallback or next_parts
            if interior:
                fallback = next_parts
                break
            if next_parts & changed:
                break
            frontier = next_parts & affected
        anchors.update(fallback or {root})
    return anchors


def publish(core, context, bodies, identities, configs, *, authored_roots=None, check=lambda: None):
    """Return bodies, PCs and a small manifest without touching saved inputs.

    2026-11-21: loader.lua selects the whole tree before evaluating variables;
    A child cannot command siblings or ancestors. Keep existing mounts and
    use the common parent when changes extend outside the interior.
    """
    generated = {_name(body): _decode(body) for body in bodies}
    source_for = {part: source for part, (source, _hand) in identities.items() if part in generated}
    original_index = {**context.part_body_index,
                      **{_name(body): (body, 'beamxp_generated.jbeam') for body in bodies}}
    outputs = dict(generated)
    originals = {_name(body): body for body in bodies}
    bases = dict(originals)
    base_documents = dict(generated)
    rewritten_configs, manifest = {}, {}
    for hand in sorted({hand for _name, hand, _pc in configs}):
        check()
        group = [(name, pc) for name, target, pc in configs if target == hand]
        aliases = {source: part for part, (source, target) in identities.items()
                   if target == hand and part in generated}
        if not aliases:
            continue
        # 2026-11-21: Native handed subtrees remain authoritative. When a
        # generated change elsewhere needs a common conversion parent, route
        # its source interior to the already resolved authored counterpart.
        native = (authored_roots or {}).get(hand, {})
        aliases = {**native, **aliases}
        selected = {name: core.resolve_selected_parts(normalize_source_pc(pc), context.jbeam_texts,
                     vehicle_id=context.source_vehicle_id, part_body_index=original_index) for name, pc in group}
        roots = {aliases.get(tree['main_part'], tree['main_part']) for tree in selected.values()}
        hand_generated = {part: document for part, document in generated.items()
                          if part not in identities or identities[part][1] == hand}
        graph = _Graph(core, context, hand_generated, aliases, check)
        graph.walk(roots)
        changed = {part for source, part in aliases.items() if part in graph.edges
                   and _content(graph.document(part)) != _content(graph.document(source))}
        changed.update(part for part in hand_generated if part not in identities and part in graph.edges)
        if not changed:
            continue
        affected = graph.ancestors(changed)
        anchors = _anchors(graph, roots, changed, affected)
        inside = graph.descendants(anchors)
        routed = affected & inside
        # 2026-11-21: A changed slot must exclude its stock counterparts, yet
        # preserve every genuine alternative. Neutral alternatives in that
        # same slot get a compatibility-only copy; other slots stay shared.
        locked = {(part, i) for part in routed for i, children in enumerate(graph.edges.get(part, ()))
                  if children & routed}
        members = routed | anchors | set().union(*(graph.edges[part][i] for part, i in locked))
        targets = {part: part if part in generated else core.generated_part_name(part, hand) for part in members}
        private_types = {part: _private_type(context.source_vehicle_id, hand, source_for.get(part, part),
                                            graph.document(part)) for part in members}
        discarded = {part: source_for[part] for part in hand_generated if part in affected - inside
                     and part in source_for and part not in changed}
        uses = defaultdict(list)
        for parent, i in locked:
            row = graph.rows[parent][i]
            for child in graph.edges[parent][i]:
                uses[child].append((len(graph.edges[parent][i]), row.get('coreSlot') is True))
        for part in sorted(members):
            check()
            document = copy.deepcopy(graph.document(part))
            source = source_for.get(part, part)
            target = targets[part]
            if target in outputs and part not in generated:
                raise ValueError(f'Conversion family part name collision: {target}')
            bases[target] = originals[part] if part in originals else context.part_body_index[part][0]
            base_documents[target] = graph.document(part)
            info = document.setdefault('information', {})
            # 2026-11-21: io.lua/_parseFileIntoCache displays information.name.
            # A swapped assembly already carries its source's name; restoring
            # the destination's stock name would undo driver/passenger labels.
            name = info.get('name') or graph.document(source).get('information', {}).get('name')
            if isinstance(name, str) and name:
                if part in anchors:
                    info['name'] = core.append_hand_label(name, hand)
                else:
                    info['name'] = re.sub(r'\s*[\[(]?\b(?:LHD|RHD)\b[)\]]?', '', name).strip()
            info['beamxpConversion'] = {'sourcePart': source, 'hand': hand, 'anchor': part in anchors}
            if part in anchors:
                info['isAuxiliary'] = False
            if part not in anchors:
                channel = document.get('skinType')
                if '_skin_' in private_types[part] and (not isinstance(channel, str) or not channel):
                    kind = document['slotType']
                    document['skinType'] = kind if isinstance(kind, str) else 'paint_design'
                document['slotType'] = private_types[part]
                if uses[part] and all(count == 1 and mandatory for count, mandatory in uses[part]) \
                        and not graph.rows.get(part):
                    info['isAuxiliary'] = True
            elif uses[part]:
                # 2026-11-21: A reusable anchor can also occur below another
                # anchor. It must fit both its public slot and that dependency.
                kinds = document['slotType']
                kinds = [kinds] if isinstance(kinds, str) else list(kinds)
                document['slotType'] = [*kinds, private_types[part]]
            slot_changes = {}
            for i, original_row in enumerate(graph.rows.get(part, [])):
                if (part, i) not in locked:
                    continue
                row = copy.deepcopy(original_row)
                old_name = row['name']
                suffix = core.suffix_for_hand(hand)
                row['name'] = old_name if old_name.endswith(suffix) else old_name + suffix
                children = graph.edges[part][i]
                if 'seat_occupant' in row.get('allowTypes', ()):
                    # 2026-11-21: occupantSlots.lua/process also accepts an
                    # explicit enabled flag when a slot uses private types.
                    settings = document.get('occupantSystem')
                    document['occupantSystem'] = {**(settings if isinstance(settings, dict) else {}), 'enabled': True}
                row['allowTypes'] = sorted({private_types[child] for child in children})
                row['denyTypes'] = []
                sides = {graph.document(child).get('information', {}).get('beamxpMirrorSide') for child in children}
                if len(sides) == 1:
                    row['description'] = label_for_side(row.get('description'), next(iter(sides)))
                default = aliases.get(row.get('default'), row.get('default'))
                row['default'] = targets.get(default, default)
                slot_changes[i] = {key: row[key] for key in ('name', 'allowTypes', 'denyTypes', 'default', 'description')
                                   if row.get(key) != original_row.get(key)}
            _edit_slots(document, slot_changes)
            outputs[target] = document
        for part in discarded:
            outputs.pop(part, None)
        for name, pc in group:
            tree = selected[name]
            paths, edits = {}, []
            # 2026-11-29: slotSystem.lua/fillSlots_rec only visits loaded parts.
            # Older selections can include a missing default as a leaf.
            missing = tree.get('missing_parts', ())
            instances = [i for i in core.selected_part_instances(tree) if i['part_id'] not in missing]
            renames, instance_rows = {}, {}
            for instance in instances:
                part = instance['part_id']
                effective = aliases.get(part, part)
                target = discarded.get(effective, targets.get(effective, effective))
                old_rows = _slots(graph.document(part))
                new_rows = _slots(outputs[target] if target in outputs else graph.document(target))
                if len(old_rows) != len(new_rows):
                    raise ValueError(f'Conversion family changed slot count for {part}')
                renames[instance['instance_id']] = {
                    old['name']: new['name'] for old, new in zip(old_rows, new_rows)}
                instance_rows[instance['instance_id']] = list(zip(old_rows, new_rows))
            # 2026-11-21: Track paths only to edit existing answers and necessary
            # overrides; leave default-only and unrelated config entries alone.
            for instance in sorted(instances, key=lambda item: item['slot_path'].count('/')):
                part = instance['part_id']
                parent_id = instance.get('parent_instance_id')
                if parent_id is None:
                    paths[instance['instance_id']] = '/'
                else:
                    slot = renames[parent_id][instance['slot_id']]
                    paths[instance['instance_id']] = paths[parent_id] + slot + '/'
                current_path = paths[instance['instance_id']]
                for old_row, new_row in instance_rows[instance['instance_id']]:
                    old_slot, new_slot = old_row['name'], new_row['name']
                    original_path = instance['slot_path'] + old_slot + '/'
                    choice = tree.get('selected_by_path', {}).get(original_path, '')
                    chosen = aliases.get(choice, choice)
                    edits.append(SlotEdit(original_path, current_path + new_slot + '/', old_slot, new_slot,
                                          choice, discarded.get(chosen, targets.get(chosen, chosen)),
                                          old_row.get('default', ''), new_row.get('default', '')))
            root = aliases.get(tree['main_part'], tree['main_part'])
            rewritten_configs[name] = patch_config(pc, edits, tree['main_part'],
                                                   discarded.get(root, targets.get(root, root)))
        manifest[hand] = {'anchors': sorted(targets[part] for part in anchors),
                          'parts': {targets[part]: source_for.get(part, part) for part in sorted(members)},
                          'privateParts': sorted(targets[part] for part in members - anchors),
                          'sharedAncestors': discarded}
    return ([edit_part(bases[part], part, base_documents[part], document) if document != generated.get(part) else originals[part]
             for part, document in outputs.items()],
            rewritten_configs, manifest)
