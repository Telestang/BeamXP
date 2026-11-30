"""2026-11-21: Edit changed SJSON values while retaining authored text around them."""

from beamxp.core import sjson


def _entries(text, mapping):
    reader = sjson._Reader(text, repairs=[])
    cursor = reader.skip_space(0) + 1
    entries = []
    while True:
        cursor = reader.skip_space(cursor)
        if text[cursor] == ('}' if mapping else ']'):
            return entries, cursor
        start = cursor
        if mapping:
            key, cursor = reader.read_key(cursor)
            key_end = reader.read_string(start)[1] if text[start] == '"' else start + len(key)
            value_start = reader.skip_space(cursor)
        else:
            key, key_end, value_start = len(entries), cursor, cursor
        _value, cursor = reader.read_value(value_start)
        entries.append((key, start, key_end, value_start, cursor))


def _apply(text, edits):
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def edit_value(text, before, after, *, renames=None):
    """Copy unchanged values exactly; splice only changed fields or array cells."""
    if before == after:
        return text
    if isinstance(before, dict) and isinstance(after, dict):
        entries, close = _entries(text, True)
        renames = renames or {}
        last = {key: index for index, (key, *_rest) in enumerate(entries)}
        remaining, edits = dict(after), []
        for index, (key, start, key_end, value_start, end) in enumerate(entries):
            target = renames.get(key, key)
            # 2026-11-21: SJSON null fields are absent from the decoded map.
            # Their original spelling still belongs to the copied source.
            if key not in before and target not in after and key not in renames:
                continue
            if target not in after or (key in renames.values() and key not in renames):
                edits.append((start, end, ''))
            elif last[key] == index:
                replacement = remaining.pop(target)
                if target != key:
                    edits.append((start, key_end, sjson.encode_beamng_json(target)))
                if before.get(key) != replacement:
                    edits.append((value_start, end, edit_value(text[value_start:end], before.get(key), replacement)))
        if remaining:
            additions = ',\n'.join(sjson.encode_beamng_json(key) + ': ' + sjson.encode_beamng_json(value)
                                   for key, value in remaining.items())
            edits.append((close, close, '\n,' + additions + '\n'))
        return _apply(text, edits)
    if isinstance(before, list) and isinstance(after, list):
        entries, close = _entries(text, False)
        if len(before) == len(after):
            return _apply(text, [(start, end, edit_value(text[start:end], old, new))
                                for (_key, _lo, _key_end, start, end), old, new in zip(entries, before, after)
                                if old != new])
        prefix = 0
        while prefix < min(len(before), len(after)) and before[prefix] == after[prefix]:
            prefix += 1
        suffix = 0
        while suffix < min(len(before), len(after)) - prefix and before[-suffix - 1] == after[-suffix - 1]:
            suffix += 1
        replacement = ', '.join(sjson.encode_beamng_json(value) for value in after[prefix:len(after) - suffix])
        if prefix == len(before) - suffix:
            point = entries[prefix][3] if prefix < len(entries) else close
            replacement = replacement + ', ' if prefix < len(entries) else ', ' + replacement
            return _apply(text, [(point, point, replacement)])
        return _apply(text, [(entries[prefix][3], entries[len(before) - suffix - 1][4], replacement)])
    return sjson.encode_beamng_json(after)


def edit_part(body, name, original, document):
    reader = sjson._Reader(body, repairs=[])
    start = reader.skip_space(0)
    old_name, separator = reader.read_key(start)
    value_start = reader.skip_space(separator)
    _value, end = reader.read_value(value_start)
    renames = {'slots': 'slots2'} if 'slots' in original and 'slots' not in document and 'slots2' in document else None
    edits = [(value_start, end, edit_value(body[value_start:end], original, document, renames=renames))]
    if name != old_name:
        key_end = reader.read_string(start)[1] if body[start] == '"' else start + len(old_name)
        edits.append((start, key_end, sjson.encode_beamng_json(name)))
    return _apply(body, edits)
