"""Verified node-field edits for a latch mounted across moving and fixed parts."""

from dataclasses import dataclass

PAIR_FIELDS = {'cid1', 'cid2', 'forceCid1', 'forceCid2'}
SOUND_FIELDS = ('soundNode:', 'soundNode:nodes')


@dataclass
class CouplerFrame:
    part: str
    section: str
    refs: set
    endpoints: set
    valid: bool
    editable: bool
    break_groups: set


def _node_value(value, array, mapping):
    if isinstance(value, list) and array and value:
        return [_node_value(item, False, mapping) for item in value]
    if not isinstance(value, str) or value not in mapping:
        raise ValueError("Latch has an unresolved or indirect node reference.")
    return mapping[value]


def latch_edits(part, section, config, moving, mapping):
    # 2026-12-02: ve_utils.lua/tableFromHeaderTable inherits option rows,
    # reads header cells, then merges trailing options. advancedCouplerControl.lua/init
    # consumes only these named endpoints and the linked sound node.
    table = config.get('couplerNodes')
    if not isinstance(table, list) or len(table) < 2 or not isinstance(table[0], list):
        raise ValueError("Latch node pairs have no editable authored definition.")
    header = table[0]
    if not all(isinstance(key, str) for key in header) or len(set(header)) != len(header):
        raise ValueError("Latch node pairs have an ambiguous header.")

    def options(raw):
        return {key: _node_value(value, key == 'cid2', mapping) if key in PAIR_FIELDS else value
                for key, value in raw.items()}

    edits = {}
    pair_edits = {}
    inherited = {}
    for i, row in enumerate(table[1:], 1):
        if isinstance(row, dict):
            inherited.update(row)
            updated = options(row)
        elif isinstance(row, list):
            extra = row[len(header):]
            if extra and (len(extra) != 1 or not isinstance(extra[0], dict)):
                raise ValueError("Latch node pair has unsupported options.")
            cells = dict(zip(header, row))
            pair = {**inherited, **cells, **(extra[0] if extra else {})}
            first, second = pair.get('cid1'), pair.get('cid2')
            _node_value(first, False, mapping)
            _node_value(second, True, mapping)
            alternatives = second if isinstance(second, list) else [second]
            if (first not in moving and not all(node in moving for node in alternatives)
                    or len(alternatives) > 1 and config.get('groupType') != 'manualCloseMultiPoint'):
                raise ValueError("Latch pairs do not share a supported moving frame.")
            updated = list(options(cells).values())
            if extra:
                updated.append(options(extra[0]))
        else:
            raise TypeError("Latch contains an invalid node pair.")
        if updated != row:
            pair_edits[i] = updated
    if pair_edits:
        edits[part, section, 'couplerNodes'] = pair_edits
    for key in SOUND_FIELDS:
        if key in config:
            sound = config[key]
            if not isinstance(sound, list):
                raise ValueError("Latch sound node is not an authored node list.")
            changed = {i: _node_value(node, False, mapping) for i, node in enumerate(sound)}
            if any(sound[i] != node for i, node in changed.items()):
                edits[part, section, key] = changed
    return edits


def rewrite_latches(part, body, sections):
    from beamxp.core import sjson

    # 2026-12-02: A controller's configured name is arbitrary. A metadata
    # object can contain the same key; only the named part-level section is live.
    spans = sjson.part_field_spans(body, part, sections)
    if sections.keys() - spans.keys():
        raise ValueError(f"Missing planned latch definition in {part}")
    for section in sorted(sections, key=lambda key: spans[key][0], reverse=True):
        start, end, config = spans[section]
        for key, replacements in sections[section].items():
            for index, value in replacements.items():
                config[key][index] = value
        body = body[:start] + sjson.encode_beamng_json(config, indent=2) + body[end:]
    return body
