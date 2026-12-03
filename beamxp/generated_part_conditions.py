"""2026-10-24: Preserve configuration-specific rows in one shared counterpart."""
from __future__ import annotations

import copy
import hashlib
import json

from beamxp.jbeam_structures import _table_rows


def _disabled_expression(value):
    if value is True:
        return "true"
    if isinstance(value, str) and value.startswith("$"):
        expression = value.removeprefix("$=")
        return f"(({expression}) == true)"
    return "false"


def _private_event_tables(versions):
    # 2026-12-02: A switch may acquire private events only in trims with a
    # fitted opposite switch. An empty branch has the same header and no rows.
    if all("events" in v for v in versions):
        return versions
    present = [v["events"] for v in versions if "events" in v]
    if not present:
        return versions
    for table in present:
        rows = list(_table_rows(table))
        if (not rows or len(rows) != len(table) - 1 or table[0] != present[0][0]
                or not all(str(row.get("id", "")).startswith("beamxp_control_") for *_, row in rows)):
            return versions
    return [v if "events" in v else {**v, "events": [present[0][0]]} for v in versions]


def _conditional_row(header, values, effective, gate, branch):
    # 2026-10-24: tableSchema.processJbeamTableRow merges persistent/inline
    # options before header cells, then drops disabled rows before CIDs/links.
    # Expand persistent options per row so branches cannot leak table state.
    if len(values) < len(header):
        raise ValueError("Conditional counterpart has an incomplete table row")
    row = copy.deepcopy(values[:len(header)])
    options = {key: copy.deepcopy(value) for key, value in effective.items() if key not in header}
    disabled = _disabled_expression(effective.get("disable"))
    expression = f"$=({gate} ~= {branch}) or {disabled}"
    options["disable"] = expression
    if options:
        row.append(options)
    return row


def conditional_counterpart(identity, documents, uses):
    """Return one table-schema body and the per-config hidden-variable values.

    2026-10-24: variables.lua/getAllVariables reads declared numeric variables
    from PC vars; cleanup removes hidden variables from the tuning UI. Actual
    physical differences remain explicit mutually exclusive rows, not aliases
    of an arbitrarily selected trim. Non-table differences remain an error.
    """
    versions = []
    signatures = {}
    choices = {}
    for name, document in documents.items():
        configs = uses.get(name, ())
        if not configs:
            raise ValueError("Conditional counterpart lacks selected-use provenance")
        signature = json.dumps(document, sort_keys=True)
        branch = signatures.setdefault(signature, len(versions))
        if branch == len(versions):
            versions.append(document)
        for config in configs:
            if config in choices and choices[config] != branch:
                raise ValueError("One configuration requires incompatible uses of a shared counterpart")
            choices[config] = branch
    versions = _private_event_tables(versions)
    first = versions[0]
    if any(document.keys() != first.keys() for document in versions):
        raise ValueError("Conditional counterpart sections differ")
    token = hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()[:16]
    gate = f"$beamxp_part_{token}"
    result = copy.deepcopy(first)
    for section, table in first.items():
        tables = [document[section] for document in versions]
        if all(value == table for value in tables[1:]):
            continue
        # 2026-10-24: Slots/variables participate before tableSchema filtering;
        # they cannot be specialized using a row disable condition.
        if section in {"slots", "slots2", "variables", "components", "options", "maxIDs"} or not all(
            isinstance(value, list) and value and isinstance(value[0], list)
            and value[0] == table[0] and all(isinstance(key, str) for key in value[0])
            and "disable" not in value[0] and "variables" not in value[0]
            and all(isinstance(row, (list, dict)) for row in value[1:])
            and not any(isinstance(row, dict) and "include" in row for row in value[1:])
            for value in tables
        ):
            raise ValueError(f"Conditional counterpart cannot specialize {section}")
        rows = [list(_table_rows(value)) for value in tables]
        endings = []
        for value in tables:
            options = {}
            for entry in value[1:]:
                if isinstance(entry, dict):
                    options.update(entry)
            endings.append(options)
        if any(options != endings[0] for options in endings[1:]):
            raise ValueError(f"Conditional counterpart has incompatible persistent {section} options")
        output = [copy.deepcopy(table[0])]
        # 2026-10-24: Keep identical rows once; where topology differs, preserve
        # each complete ordered branch. Beam and node ordering within it stays.
        aligned = all(len(value) == len(table) and all(
            isinstance(a, list) and isinstance(b, list) or isinstance(a, dict) and a == b
            for a, b in zip(table[1:], value[1:])
        ) for value in tables)
        if aligned:
            entries = [{entry[0]: entry for entry in value} for value in rows]
            for index, item in enumerate(table[1:], 1):
                if isinstance(item, dict) or all(value[index] == item for value in tables[1:]):
                    output.append(copy.deepcopy(item))
                else:
                    variants = [value[index] for value in entries]
                    for branch, (_, header, values, effective) in enumerate(variants):
                        if len(values) < len(header):
                            # 2026-10-25: tableSchema.lua/processJbeamTableRow
                            # accepts short rows, preserving omitted columns
                            # from persistent options. An inline gate would
                            # occupy a header cell, so scope a modifier around
                            # the unchanged row instead. Aligned branches have
                            # identical persistent modifiers; restore disable
                            # immediately so this gate cannot leak to later rows.
                            disabled = _disabled_expression(effective.get("disable"))
                            output.extend([
                                {"disable": f"$=({gate} ~= {branch}) or {disabled}"},
                                copy.deepcopy(values),
                                {"disable": copy.deepcopy(effective.get("disable", False))},
                            ])
                        else:
                            output.append(_conditional_row(header, values, effective, gate, branch))
        else:
            for branch, entries in enumerate(rows):
                for _, header, values, effective in entries:
                    output.append(_conditional_row(header, values, effective, gate, branch))
            # 2026-10-24: unifyParts concatenates tables from multiple parts.
            # Preserve the outgoing modifier state as well as each active row.
            if endings[0]:
                output.append(copy.deepcopy(endings[0]))
        result[section] = output
    variables = result.setdefault("variables", [["name", "type", "default", "min", "max"]])
    if not variables or not isinstance(variables[0], list):
        raise ValueError("Conditional counterpart has an unsupported variable declaration")
    fields = {"name": gate, "type": "range", "default": 0, "min": 0, "max": len(versions) - 1,
              "hidden": True}
    if not {"name", "type", "default", "min", "max"} <= set(variables[0]):
        raise ValueError("Conditional counterpart variable header lacks required fields")
    if any(effective.get("name") == gate for _, _, _, effective in _table_rows(variables)):
        raise ValueError("Conditional counterpart variable collides with an authored variable")
    row = [fields.get(key, "") for key in variables[0]]
    row.append({key: value for key, value in fields.items() if key not in variables[0]})
    variables.append(row)
    return result, {config: {gate: branch} for config, branch in choices.items()}
