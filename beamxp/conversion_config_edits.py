"""2026-11-21: Retarget copied config answers without materializing the whole tree."""

import copy
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class SlotEdit:
    old_path: str
    new_path: str
    old_name: str
    new_name: str
    before: str
    after: str
    old_default: str
    default: str

    @property
    def changed(self):
        return (self.old_path, self.before, self.old_default) != (self.new_path, self.after, self.default)


def _empty(value):
    return '' if value == 'none' else value


def _flat(original, routes):
    result = dict(original)
    by_name = defaultdict(list)
    for route in routes:
        by_name[route.new_name].append(route)
        if route.old_name not in original and route.old_path in original and route.changed:
            # 2026-11-21: fillSlots_rec gives flat slot answers priority over
            # paths. Preserve path style when that is how the caller answered.
            value = route.after if route.before != route.after else original[route.old_path]
            if route.old_path != route.new_path:
                result.pop(route.old_path, None)
            result[route.new_path] = value
    for name, group in by_name.items():
        if not any(route.changed for route in group):
            continue
        needs = [route for route in group
                 if _empty(result.get(name, result.get(route.new_path, route.default))) != route.after
                 or (route.old_name in original and route.old_name != name and name not in result)]
        if not needs:
            continue
        values = {route.after for route in group}
        if len(values) == 1 and (name in result or any(route.old_name in original for route in group)
                                or all(route.old_path not in original for route in group)):
            route = needs[0]
            authored = original.get(route.old_name, original.get(route.old_path, route.after))
            result[name] = authored if _empty(authored) == route.after else route.after
        else:
            # 2026-11-21: Repeated installations with different choices cannot
            # share a flat answer. Scope just that conflicting answer by path.
            result.pop(name, None)
            for route in group:
                if _empty(result.get(route.new_path, route.default)) != route.after:
                    result[route.new_path] = route.after
    return result


def _hierarchical(original, routes):
    by_parent = defaultdict(list)
    for route in routes:
        parent = route.old_path.rstrip('/').rsplit('/', 1)[0] + '/'
        by_parent[parent].append(route)

    def visit(node, old_path):
        result = dict(node)
        children = dict(result.get('children', {}))
        replacements = {}
        for route in by_parent[old_path]:
            original_child = node.get('children', {}).get(route.old_name, {})
            child = visit(original_child, route.old_path)
            if (('chosenPartName' in child and route.before != route.after)
                    or ('chosenPartName' not in child and route.after != route.default)):
                child['chosenPartName'] = route.after
            if route.old_path != route.new_path:
                if 'id' in child:
                    child['id'] = route.new_name
                if 'path' in child:
                    child['path'] = route.new_path
            if 'partPath' in child and route.changed:
                child['partPath'] = route.new_path + route.after
            if route.old_name in children:
                children.pop(route.old_name)
                replacements[route.new_name] = child
            elif child:
                replacements[route.new_name] = child
        children.update(replacements)
        if children or 'children' in result:
            result['children'] = children
        return result

    return visit(original, '/')


def patch_config(pc, routes, old_root, root):
    result = copy.deepcopy(pc)
    if 'parts' in pc or not isinstance(pc.get('partsTree'), dict):
        parts = _flat(result.get('parts', {}), routes)
        if parts or 'parts' in pc:
            result['parts'] = parts
    else:
        result['partsTree'] = _hierarchical(result['partsTree'], routes)
        if root != old_root and 'chosenPartName' in result['partsTree']:
            result['partsTree']['chosenPartName'] = root
    if root != old_root:
        result['mainPartName'] = root
    return result
