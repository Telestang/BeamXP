"""Keep a relocated part's private damage groups separate from its source side."""

from __future__ import annotations

import hashlib
import json
import re

from beamxp.core import sjson

_GROUP_FIELDS = {"breakGroup", "deformGroup", "$breakGroup", "$deformGroup"}
_TOKEN = re.compile(r'//[^\r\n]*|/\*[\s\S]*?\*/|"(?:[^"\\]|\\.)*"')


def _references(value, groups, other, group_value=False):
    if isinstance(value, str):
        (groups if group_value else other).add(value)
    elif isinstance(value, dict):
        other.update(value)
        for key, item in value.items():
            _references(item, groups, other, key in _GROUP_FIELDS)
    elif isinstance(value, list):
        if value and isinstance(value[0], list) and all(isinstance(key, str) for key in value[0]):
            header = value[0]
            other.update(header)
            for row in value[1:]:
                if isinstance(row, list):
                    for index, item in enumerate(row):
                        _references(item, groups, other, index < len(header) and header[index] in _GROUP_FIELDS)
                else:
                    _references(row, groups, other)
        else:
            for item in value:
                _references(item, groups, other, group_value)


def isolate_relocated_damage_groups(body, clone_id, other_bodies):
    """Namespace only literal groups whose references all move with this part."""
    groups, other = set(), set()
    try:
        _references(sjson.decode(body), groups, other)
        for other_body in other_bodies:
            _references(sjson.decode(other_body), other, other)
    except (ValueError, TypeError):
        # 2026-10-25: Without readable ownership evidence, retain the existing
        # relationships; the ordinary export validation handles invalid parts.
        return body
    # 2026-10-25: vehicle/beamstate.lua beamBroken/breakBreakGroup act on every
    # beam sharing the name, irrespective of part. vehicle/props.lua init also
    # registers props by those names. Keep every local consumer together, but
    # retain shared groups and opaque references rather than severing a link.
    private = {name for name in groups - other if name and "$" not in name
               and not any("$" in reference and name in reference for reference in other)}
    if not private:
        return body
    renamed = {name: "beamxp_relocated_damage_" + hashlib.sha256(
        (clone_id + "\0" + name).encode("utf-8")).hexdigest()[:24] for name in private}

    def replace(match):
        if not match.group().startswith('"'):
            return match.group()
        name = sjson.decode("[" + match.group() + "]")[0]
        return json.dumps(renamed[name]) if name in renamed else match.group()

    return _TOKEN.sub(replace, body)
