"""2026-11-11: Share immutable source work within a vehicle analysis, in memory."""

import pickle
from collections import OrderedDict
from threading import RLock

from beamxp.core import sjson


class SourceAnalysisInputs:
    def __init__(self, max_bytes=64 * 1024**2, max_entries=2048):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.dependencies = OrderedDict()
        self.records = OrderedDict()
        self.size = 0
        self._lock = RLock()

    def __getstate__(self):
        with self._lock:
            return {"max_bytes": self.max_bytes, "max_entries": self.max_entries,
                    "dependencies": self.dependencies.copy(), "records": self.records.copy(), "size": self.size}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = RLock()

    def merge(self, other):
        # 2026-11-11: Discovery and active recommendations share only immutable,
        # content-keyed parses when their processes meet. Keep this session's
        # bounds and never adopt mutable fitted results or child object IDs.
        state = other.__getstate__()
        with self._lock:
            self.dependencies.update(state["dependencies"])
            while len(self.dependencies) > self.max_entries:
                self.dependencies.popitem(last=False)
            for key, encoded in state["records"].items():
                if key not in self.records and len(encoded) <= self.max_bytes:
                    self.records[key] = encoded
                    self.size += len(encoded)
            while self.size > self.max_bytes or len(self.records) > self.max_entries:
                self.size -= len(self.records.popitem(last=False)[1])

    def _names(self, core, sources):
        if sources in self.dependencies:
            self.dependencies.move_to_end(sources)
            return self.dependencies[sources]
        names = set()

        def expression_names(expression):
            # 2026-11-11: The evaluator splits top-level Lua concatenation
            # before reading variables: $seatID..'_torso' reads $seatID, not
            # the dotted token a regex over the unsplit expression would see.
            parts = core._split_top_level_lua_concat(expression)
            if len(parts) > 1:
                for part in parts:
                    expression_names(part)
            else:
                names.update(core._EXPR_VAR_RE.findall(expression))

        def visit(value):
            if isinstance(value, str) and value.lstrip().startswith("$"):
                # 2026-11-11: variables.lua/resolveJbeamVarString reads an exact
                # key, expression variables, or the implicit prefix/suffix.
                # Decode first so escaped dollar signs have the same inputs.
                text = value.strip()
                if text.startswith("$."):
                    names.update(("$prefix", "$suffix"))
                elif text.startswith("$="):
                    expression_names(text[2:].strip())
                else:
                    names.add(text)
            elif isinstance(value, dict):
                for key, item in value.items():
                    visit(key)
                    visit(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)

        try:
            for source in sources:
                visit(sjson.decode(source))
        except (ValueError, TypeError):
            # 2026-11-11: Unknown syntax keeps the full scope in the identity;
            # this layer never repairs a source or changes its reader's errors.
            names = None
        names = None if names is None else tuple(sorted(names))
        self.dependencies[sources] = names
        while len(self.dependencies) > self.max_entries:
            self.dependencies.popitem(last=False)
        return names

    def get(self, core, kind, sources, variables, build):
        with self._lock:
            return self._get(core, kind, sources, variables, build)

    def _get(self, core, kind, sources, variables, build):
        sources = tuple(sources)
        key = kind, sources, self._scope(core, sources, variables)
        if key in self.records:
            self.records.move_to_end(key)
            return pickle.loads(self.records[key])
        result = build()
        encoded = pickle.dumps(result, protocol=5)
        if len(encoded) <= self.max_bytes:
            self.records[key] = encoded
            self.size += len(encoded)
            while self.size > self.max_bytes or len(self.records) > self.max_entries:
                self.size -= len(self.records.popitem(last=False)[1])
        return result

    def variable_scope_key(self, core, sources, variables):
        """Fingerprint the values actually read by these source fragments."""
        with self._lock:
            return self._scope(core, tuple(sources), variables)

    def _scope(self, core, sources, variables):
        names = self._names(core, sources)
        needed = sorted(variables) if names is None else names
        # 2026-11-11: A resolved value can introduce another expression which
        # a later node/row reader evaluates. Keep the full scope for indirect
        # or structured values rather than assuming one substitution suffices.
        if any(isinstance(variables.get(name), (str, dict, list, tuple))
               and "$" in str(variables[name]) for name in needed):
            needed = sorted(variables)
        return pickle.dumps(tuple((name, name in variables, variables.get(name)) for name in needed), protocol=5)

    def groups(self, core, context, selected):
        groups = set()
        for instance in core.selected_part_instances(selected):
            part = str(instance.get("part_id") or "")
            arrays = {section: core.part_named_array_for_context(context, part, section)
                      for section in ("nodes", *core.part_resolution.WHEEL_SECTIONS)}
            if not any(arrays.values()):
                continue
            variables = core.part_instance_variable_scope(selected, instance)
            single = {**selected, "parts": {part}, "part_instances": [instance]}
            groups.update(self.get(core, "groups", tuple(array or "[]" for array in arrays.values()), variables,
                lambda single=single, arrays=arrays: core.node_groups_for_selection(single, lambda _part, field: arrays.get(field))))
        return groups

    def nodes(self, core, context, selected):
        nodes = {}
        for instance in core.selected_part_instances(selected):
            part = str(instance.get("part_id") or "")
            found = core.find_part_body(part, context.jbeam_texts, context.part_body_index)
            if found is None:
                continue
            variables = core.part_instance_variable_scope(selected, instance)
            options = core.part_instance_options(instance)
            single = {**selected, "parts": {part}, "part_instances": [instance]}
            nodes.update(self.get(core, "nodes", (found[0], *options), variables,
                lambda single=single: core.selected_node_positions_for_parts(single, context.jbeam_texts, context.part_body_index)))
        return nodes


def source_analysis_inputs(context):
    inputs = getattr(context, "_source_analysis_inputs", None)
    if inputs is None:
        inputs = context._source_analysis_inputs = SourceAnalysisInputs()
    return inputs
