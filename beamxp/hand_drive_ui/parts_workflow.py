from __future__ import annotations

from concurrent.futures import CancelledError

from beamxp.instance_transforms import row_settings, transform_key

from . import island_rows
from .config_persistence import configuration_locked
from .managed_occupants import CHARACTER_MESHES
from .shared import *
from .workflow_tasks import track_cache_task


class PartsWorkflowMixin:
    """Part inventory refresh, filtering, selection, viewer synchronisation, and variant interaction."""

    # Resolving one trim's mesh instances re-parses that trim's whole part
    # tree -- around a fifth of a second on the etk800, and the callers want
    # every trim. The worker's numbering pass already walks all of them, so
    # the results are kept here for the UI thread to read back instead of
    # repeating the walk: that is what took `_refresh_slots` to six seconds
    # for two Equivalent Parts labels.
    #
    # Both threads reach this, hence the lock. It is held around the dict and
    # not around the resolve, so a miss on the UI thread never waits on the
    # worker; the worst case is the same trim resolved twice.
    _mesh_instance_cache: dict[tuple, tuple[object, list]] = {}
    _mesh_instance_cache_lock = threading.Lock()
    # Two generations' worth of trims for a large vehicle, so an edit that
    # changes the pairings does not evict the trims still on screen.
    MESH_INSTANCE_CACHE_LIMIT = 128

    def _part_row_mesh_id(self, row_id: object) -> str:
        text = str(row_id).partition("|island|")[0]
        return getattr(self, "part_row_mesh_ids", {}).get(text, text.split("@@", 1)[0])

    def _part_row_side_ref(self, row_id: object) -> str:
        if child := getattr(self, "_island_rows", {}).get(row_id):
            return child[3]
        text = str(row_id)
        return getattr(self, "part_row_side_refs", {}).get(text, text)

    def _selected_part_mesh_ids(self) -> set[str]:
        if not hasattr(self, "part_tree"):
            return set()
        return {
            self._part_row_mesh_id(row_id)
            for row_id in self.part_tree.selection()
            if self.part_tree.exists(row_id)
        }

    def _selected_preview_ids(self) -> set[str]:
        if not hasattr(self, "part_tree"):
            return set()
        selected = {
            str(row_id)
            for row_id in self.part_tree.selection()
            if self.part_tree.exists(row_id)
        }
        if not selected:
            return set()
        selected_meshes = {
            self._part_row_mesh_id(row_id)
            for row_id in self.part_tree.selection()
            if self.part_tree.exists(row_id) and row_id not in getattr(self, "_island_rows", {})
        }
        selected_refs = {
            self._part_row_side_ref(row_id)
            for row_id in self.part_tree.selection()
            if self.part_tree.exists(row_id)
        }
        selected.update(ref for ref in selected_refs if ref)
        scene = getattr(self.viewer, "scene", None) if getattr(self, "viewer", None) is not None else None
        groups = getattr(scene, "groups", {}) if scene is not None else {}
        for iid, (parent, _key, name, ref) in getattr(self, "_island_rows", {}).items():
            if iid in selected or parent in selected:
                selected.add(ref if ref in groups else name)
        if isinstance(groups, dict):
            for mesh_id in selected_meshes:
                if (
                    mesh_id not in selected
                    and mesh_id in groups
                    and len(groups.get(mesh_id, ())) == 1
                ):
                    selected.add(mesh_id)
        pick_to_row = getattr(scene, "pick_to_row", {}) if scene is not None else {}
        if isinstance(pick_to_row, dict):
            for preview_mesh, row_mesh in pick_to_row.items():
                preview_mesh = str(preview_mesh)
                row_mesh = str(row_mesh)
                if row_mesh in selected or row_mesh in selected_meshes:
                    selected.add(preview_mesh)
        return selected

    def _part_row_label(
        self,
        row_id: str,
        mesh_id: str,
        label_universe: list[str],
    ) -> str:
        display = self._part_display_label(mesh_id, label_universe)
        row = getattr(self, "part_instance_rows", {}).get(row_id)
        if not row:
            return display
        if row.get("display_count_for_mesh", row.get("count_for_mesh", 1)) > 1:
            display = f"{display} #{row.get('display_ordinal_for_mesh', row.get('ordinal_for_mesh', 1))}"
        return display

    def _part_display_label_map(self, object_ids: list[str]) -> dict[str, str]:
        """Batch equivalent of _part_display_label for table rebuilds.

        Calling _part_display_label once per row scans the whole label universe
        each time. Large vehicles make that O(n^2) path visible on Tk's thread.
        """
        if self.context is None:
            return {object_id: object_id for object_id in object_ids}
        seen: set[str] = set()
        ordered_ids: list[str] = []
        for object_id in object_ids:
            object_id = str(object_id)
            if object_id and object_id not in seen:
                seen.add(object_id)
                ordered_ids.append(object_id)
        display_by_id = {object_id: self._part_display_name(object_id) for object_id in ordered_ids}
        ids_by_display: dict[str, list[str]] = {}
        for object_id, display in display_by_id.items():
            ids_by_display.setdefault(display, []).append(object_id)
        labels: dict[str, str] = {}
        for display, ids in ids_by_display.items():
            if len(ids) == 1:
                labels[ids[0]] = display
                continue
            sorted_ids = sorted(
                ids,
                key=lambda candidate: (
                    getattr(self.context.objects.get(candidate), "x", 0.0),
                    candidate,
                ),
            )
            for index, object_id in enumerate(sorted_ids, start=1):
                labels[object_id] = f"{display} #{index}"
        return labels

    def _part_row_label_from_cache(
        self,
        row: dict[str, object],
        display_labels: dict[str, str],
    ) -> str:
        mesh_id = str(row.get("mesh_id") or "")
        display = display_labels.get(mesh_id)
        if display is None:
            display = self._part_display_name(mesh_id)
        if row.get("display_count_for_mesh", row.get("count_for_mesh", 1)) > 1:
            display = f"{display} #{row.get('display_ordinal_for_mesh', row.get('ordinal_for_mesh', 1))}"
        return display

    @staticmethod
    def _mesh_instance_number_key(instance: object) -> str:
        slot_id = str(getattr(instance, "slot_id", "") or "")
        if slot_id:
            base = f"slot:{slot_id}"
        slot_path = str(getattr(instance, "slot_path", "") or "")
        if not slot_id and slot_path:
            base = f"path:{slot_path}"
        if not slot_id and not slot_path:
            base = str(getattr(instance, "instance_id", "") or "")
        ref = str(getattr(instance, "instance_id", "") or "")
        if ref.startswith(f"{instance.mesh_id}@@{slot_path}#"):
            base = ref
        position = getattr(instance, "position", None)
        if isinstance(position, tuple) and position:
            x = float(position[0])
            if x > 1e-4:
                return f"{base}|x:+"
            if x < -1e-4:
                return f"{base}|x:-"
            return f"{base}|x:0"
        return base

    def _mesh_instance_number_for_ref(self, ref: str) -> tuple[int, int] | None:
        """Which of a mesh's instances this ref is, and how many there are.

        This used to find out by walking every trim looking for the instance
        that owns the ref -- six seconds to label two Equivalent Parts rows.
        The numbering pass already visits every instance, so it records each
        ref's number keys on the way past and this is a pair of lookups.

        The keys are in trim order and the first one that has been given an
        ordinal wins, which is the trim the old walk would have stopped at.
        """
        if self.context is None:
            return None
        mesh_id = ref.split("@@", 1)[0]
        if not mesh_id:
            return None
        numbering = self._vehicle_mesh_instance_numbering().get(mesh_id, {})
        if not numbering:
            return None
        for number_key in self.mesh_instance_keys_cache.get(ref, ()):
            ordinal = numbering.get(number_key)
            if ordinal is not None:
                return ordinal, len(numbering)
        return None

    def _mesh_instance_label_for_ref(
        self,
        ref: str,
        label_universe: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        mesh_id = ref.split("@@", 1)[0]
        display = self._part_display_name(mesh_id)
        numbered = self._mesh_instance_number_for_ref(ref)
        if numbered is None:
            return self._part_display_label(mesh_id, label_universe)
        ordinal, count = numbered
        return f"{display} #{ordinal}" if count > 1 else display

    @staticmethod
    def _mesh_plan_fingerprint(conversion: object) -> str:
        """What a trim's resolved mesh instances actually depend on.

        Slot and side pairings rewrite which part fills which slot. The rest
        of the conversion -- transforms, offsets, plates -- never moves a part
        between slots, so leaving it out means editing a transform does not
        throw away a resolution that is still correct.
        """
        if not isinstance(conversion, dict):
            return ""
        try:
            return json.dumps(
                {
                    "slotPairs": core.normalized_slot_pairs(conversion.get("slotPairs")),
                    "sidePairs": core.normalized_side_pairs(conversion.get("sidePairs")),
                },
                sort_keys=True,
            )
        except Exception:
            return ""

    @classmethod
    def _mesh_transform_instances_for_config_data(
        cls,
        context: core.VehicleContext | None,
        conversion: dict[str, object],
        config_name: str,
    ) -> list[core.MeshTransformInstance]:
        if context is None:
            return []
        if not isinstance(conversion, dict):
            conversion = {}
        # The worker is handed a copy of the conversion, so the key is the
        # pairing content rather than the dict's identity -- that is what lets
        # the UI thread read back what the worker resolved.
        key = (id(context), cls._mesh_plan_fingerprint(conversion), config_name)
        with cls._mesh_instance_cache_lock:
            cached = cls._mesh_instance_cache.get(key)
        if cached is not None:
            return cached[1]
        instances = cls._resolve_mesh_transform_instances(context, conversion, config_name)
        with cls._mesh_instance_cache_lock:
            # The context is held alongside its instances, not for its own
            # sake but so its address cannot be handed to a later context
            # while entries keyed on it are still here.
            cls._mesh_instance_cache[key] = (context, instances)
            while len(cls._mesh_instance_cache) > cls.MESH_INSTANCE_CACHE_LIMIT:
                cls._mesh_instance_cache.pop(next(iter(cls._mesh_instance_cache)))
        return instances

    @classmethod
    def _clear_mesh_instance_cache(cls) -> None:
        """Let go of the outgoing vehicle when a new one is loaded.

        Entries pin the context they were resolved for, so without this the
        old vehicle's parsed jbeam would be held until the entries aged out.
        An in-flight worker from the outgoing vehicle may add one back after
        this; it is stale but not wrong, and it ages out.
        """
        with cls._mesh_instance_cache_lock:
            cls._mesh_instance_cache.clear()

    @staticmethod
    def _resolve_mesh_transform_instances(
        context: core.VehicleContext,
        conversion: dict[str, object],
        config_name: str,
    ) -> list[core.MeshTransformInstance]:
        plan = core.slot_pair_plans_for_variants(context, conversion, [config_name]).get(config_name)
        if plan is None:
            return core.selected_mesh_transform_instances_for_config(context, config_name)
        pc = core.load_pc(context.source_zip, context.variants[config_name].pc_path)
        core.apply_hand_authored_group(pc, plan)
        selected = core.resolve_selected_parts(
            pc,
            context.jbeam_texts,
            vehicle_id=context.source_vehicle_id,
            part_body_index=context.part_body_index,
        )
        return core.selected_mesh_transform_instances_for_selection(context, selected)

    def _mesh_transform_instances_for_config(self, config_name: str) -> list[core.MeshTransformInstance]:
        return self._mesh_transform_instances_for_config_data(
            self.context,
            getattr(self, "conversion", {}),
            config_name,
        )

    def _mesh_numbering_cache_key(self) -> tuple[object, str]:
        # The numbering is read off the same resolved instances, so it turns
        # stale on exactly the same edits.
        return (id(self.context), self._mesh_plan_fingerprint(getattr(self, "conversion", {})))

    def _vehicle_mesh_instance_numbering(self) -> dict[str, dict[str, int]]:
        if self.context is None:
            return {}
        cache_key = self._mesh_numbering_cache_key()
        if (
            getattr(self, "mesh_instance_numbering_key", None) == cache_key
            and isinstance(getattr(self, "mesh_instance_numbering_cache", None), dict)
        ):
            return self.mesh_instance_numbering_cache
        # 2026-11-07: Labels must never fall back to an all-trim resolver walk
        # on Tk. The table completion publishes numbering and refreshes labels.
        self._schedule_part_table_snapshot()
        return {}

    @classmethod
    def _vehicle_mesh_instance_numbering_data(
        cls,
        context: core.VehicleContext,
        conversion: dict[str, object],
    ) -> dict[str, dict[str, int]]:
        return cls._vehicle_mesh_instance_index_data(context, conversion)[0]

    @classmethod
    def _vehicle_mesh_instance_index_data(
        cls,
        context: core.VehicleContext,
        conversion: dict[str, object],
    ) -> tuple[dict[str, dict[str, int]], dict[str, list[str]]]:
        """One walk of every trim, producing both halves of the numbering.

        The numbering answers "which of this mesh's places is number two"; the
        second map answers "which place is this ref", in trim order. Working
        the second one out later meant walking every trim again, so it is
        gathered here where the instances are already in hand.
        """
        keys_by_mesh: dict[str, set[str]] = {}
        keys_by_ref: dict[str, list[str]] = {}
        for config_name in sorted(context.variants):
            try:
                instances = cls._mesh_transform_instances_for_config_data(context, conversion, config_name)
            except Exception:
                continue
            for instance in instances:
                mesh_id = str(instance.mesh_id)
                key = cls._mesh_instance_number_key(instance)
                if not mesh_id or not key:
                    continue
                ref = str(instance.instance_id)
                if ref:
                    seen = keys_by_ref.setdefault(ref, [])
                    if key not in seen:
                        seen.append(key)
                if instance.count_for_mesh > 1:
                    keys_by_mesh.setdefault(mesh_id, set()).add(key)
        numbering = {
            mesh_id: {
                key: index + 1
                for index, key in enumerate(sorted(keys, key=str.lower))
            }
            for mesh_id, keys in keys_by_mesh.items()
            if len(keys) > 1
        }
        return numbering, keys_by_ref

    @classmethod
    def _part_table_rows_data(
        cls,
        context: core.VehicleContext | None,
        conversion: dict[str, object],
        config: str | None,
        ids: list[str],
        vehicle_numbering: dict[str, dict[str, int]],
    ) -> list[dict[str, object]]:
        if context is None:
            return []
        rows: list[dict[str, object]] = []
        used: set[str] = set()
        row_id_counts: dict[str, int] = {}
        if config is not None and config in context.variants:
            try:
                instances = cls._mesh_transform_instances_for_config_data(context, conversion, config)
            except Exception:
                instances = []
            for instance in instances:
                mesh_id = instance.mesh_id
                if mesh_id not in ids or mesh_id not in context.objects:
                    continue
                used.add(mesh_id)
                number_key = cls._mesh_instance_number_key(instance)
                mesh_numbering = vehicle_numbering.get(mesh_id, {})
                if number_key in mesh_numbering:
                    display_ordinal = mesh_numbering[number_key]
                    display_count = len(mesh_numbering)
                else:
                    display_ordinal = instance.ordinal_for_mesh
                    display_count = instance.count_for_mesh
                base_row_id = f"{mesh_id}@@{display_ordinal}" if display_count > 1 else mesh_id
                row_occurrence = row_id_counts.get(base_row_id, 0) + 1
                row_id_counts[base_row_id] = row_occurrence
                row_id = base_row_id if row_occurrence == 1 else f"{base_row_id}@@row{row_occurrence}"
                rows.append({
                    "row_id": row_id,
                    "mesh_id": mesh_id,
                    "side_ref": instance.instance_id,
                    "part_id": instance.part_id,
                    "slot_id": instance.slot_id,
                    "slot_path": instance.slot_path,
                    "position": instance.position,
                    "count_for_mesh": instance.count_for_mesh,
                    "ordinal_for_mesh": instance.ordinal_for_mesh,
                    "display_count_for_mesh": display_count,
                    "display_ordinal_for_mesh": display_ordinal,
                    "numbered_mesh": bool(mesh_numbering),
                    "instance_number_key": number_key,
                    "transform_key": transform_key(mesh_id, instance.part_id, instance.slot_path,
                                                   instance.section, instance.row_index),
                })
        for mesh_id in ids:
            if mesh_id in used or mesh_id not in context.objects:
                continue
            rows.append({
                "row_id": mesh_id,
                "mesh_id": mesh_id,
                "side_ref": mesh_id,
                "part_id": "",
                "slot_id": "",
                "slot_path": "",
                "position": None,
                "count_for_mesh": 1,
                "ordinal_for_mesh": 1,
            })
        rows.sort(key=lambda row: (str(row["mesh_id"]).lower(), str(row["row_id"])))
        return rows

    def _part_table_rows(self, ids: list[str]) -> list[dict[str, object]]:
        if self.context is None:
            return []
        return self._part_table_rows_data(
            self.context,
            getattr(self, "conversion", {}),
            self._mesh_scene_config(),
            ids,
            self._cached_vehicle_mesh_instance_index(self.context, getattr(self, "conversion", {}))[0],
        )

    def _replace_source_child_overrides(
        self,
        rows: list[dict[str, object]],
        label_universe: list[str],
        display_labels: dict[str, str] | None = None,
    ) -> dict[str, dict[str, str]]:
        parts = self.conversion.get("parts", {})
        if not isinstance(parts, dict):
            return {}
        if display_labels is None:
            display_labels = self._part_display_label_map(label_universe)
        parents: list[dict[str, str]] = []
        for row in rows:
            row_id = str(row.get("row_id") or "")
            mesh_id = str(row.get("mesh_id") or "")
            slot_path = str(row.get("slot_path") or "")
            settings = row_settings(self.conversion, row, parts.get(mesh_id) or {})
            if (
                not row_id
                or not mesh_id
                or not slot_path
                or not isinstance(settings, dict)
                or settings.get("mode") != core.MODE_REPLACE_SOURCE
                or not settings.get("includeChildren")
            ):
                continue
            parents.append(
                {
                    "row_id": row_id,
                    "mesh_id": mesh_id,
                    "part_id": str(row.get("part_id") or ""),
                    "slot_path": slot_path,
                    "label": self._part_row_label_from_cache(row, display_labels),
                }
            )
        overrides: dict[str, dict[str, str]] = {}
        for row in rows:
            row_id = str(row.get("row_id") or "")
            slot_path = str(row.get("slot_path") or "")
            if not row_id or not slot_path:
                continue
            matches = [
                parent
                for parent in parents
                if parent["row_id"] != row_id
                and (
                    (
                        slot_path == parent["slot_path"]
                        and str(row.get("part_id") or "") == parent.get("part_id", "")
                    )
                    or (
                        slot_path != parent["slot_path"]
                        and slot_path.startswith(parent["slot_path"])
                    )
                )
            ]
            if not matches:
                continue
            parent = max(matches, key=lambda item: len(item["slot_path"]))
            override = dict(parent)
            override["kind"] = "child"
            overrides[row_id] = override
        scene = getattr(self.viewer, "scene", None) if getattr(self, "viewer", None) is not None else None
        pick_to_row = getattr(scene, "pick_to_row", {}) if scene is not None else {}
        if isinstance(pick_to_row, dict):
            by_mesh = {str(row.get("mesh_id") or ""): row for row in rows}
            parents_by_mesh = {parent["mesh_id"]: parent for parent in parents}
            pick_to_parent = getattr(scene, "pick_to_parent", {}) if scene is not None else {}
            for preview_mesh, row_mesh in pick_to_row.items():
                preview_mesh = str(preview_mesh)
                row_mesh = str(row_mesh)
                if "@@" in preview_mesh:
                    continue
                parent = overrides.get(row_mesh)
                if not parent and isinstance(pick_to_parent, dict):
                    parent = parents_by_mesh.get(str(pick_to_parent.get(preview_mesh) or ""))
                if not parent:
                    continue
                preview_labels = display_labels
                if preview_mesh not in preview_labels:
                    preview_labels = {
                        **display_labels,
                        **self._part_display_label_map([*label_universe, preview_mesh]),
                    }
                preview_label = preview_labels.get(preview_mesh)
                if preview_label is None:
                    preview_label = self._part_display_name(preview_mesh)
                if row_mesh != preview_mesh and row_mesh != parent["mesh_id"]:
                    replaced = dict(parent)
                    replaced["kind"] = "replaced"
                    replaced["preview_mesh"] = preview_mesh
                    replaced["source_label"] = f"{preview_label} via {parent['label']}"
                    overrides[row_mesh] = replaced
                if preview_mesh in by_mesh:
                    source = dict(parent)
                    source["kind"] = "source"
                    source["preview_mesh"] = preview_mesh
                    source["source_label"] = f"via {parent['label']}"
                    overrides[preview_mesh] = source
        return overrides

    def _part_child_override(self, row_id: object) -> dict[str, str] | None:
        override = getattr(self, "part_child_overrides", {}).get(str(row_id))
        return override if isinstance(override, dict) else None

    def _part_child_source_label(self, override: dict[str, str]) -> str:
        return str(override.get("source_label") or override.get("label") or "")

    def _part_override_mode_label(self, override: dict[str, str]) -> str:
        kind = str(override.get("kind") or "child")
        if kind == "source":
            return "Source"
        if kind == "replaced":
            return "Replaced"
        return "Child"

    def _part_override_children_label(self, override: dict[str, str]) -> str:
        return "Child" if str(override.get("kind") or "child") == "child" else "N/A"

    def _part_override_status_label(self, override: dict[str, str]) -> str:
        source = self._part_child_source_label(override)
        kind = str(override.get("kind") or "child")
        if kind == "source":
            return f"Source geometry shown {source}"
        if kind == "replaced":
            return f"Replaced by {source}"
        return f"Child transform inherited from {source}"

    def _part_children_label(self, object_id: str, settings: object) -> str:
        if not isinstance(settings, dict) or settings.get("mode") != core.MODE_REPLACE_SOURCE:
            return "N/A"
        return yn_label(settings.get("includeChildren"))

    def _part_table_snapshot_key(self) -> tuple[object, ...] | None:
        if self.context is None:
            return None
        return (
            id(self.context),
            self._mesh_scene_config(),
            tuple(self.resolved_part_ids),
            tuple(self._selected_variant_names()),
            self._mesh_numbering_cache_key()[1],
            island_rows.active_parents(getattr(self, "conversion", {})),
            inactive_preview_selected(self),
        )

    @classmethod
    def _build_part_table_snapshot_worker(
        cls,
        context: core.VehicleContext,
        conversion: dict[str, object],
        config: str | None,
        ids: tuple[str, ...],
        selected_variants: tuple[str, ...],
        inactive: bool = False,
        *, publish=None, check=lambda: None,
    ) -> dict[str, object]:
        with timed_worker("part table snapshot"):
            from beamxp import prop_origin_repair

            from .part_table_preparation import replacement_options

            automatic_repairs = prop_origin_repair.automatic_repairs(core, context)
            islands, errors = island_rows.inventories(context, conversion, check)
            if inactive:
                from beamxp.inactive_parts import inventory
                data = inventory(core, context)
                rows = cls._part_table_rows_data(context, conversion, None, list(data["meshes"]), {})
                for row in rows:
                    row["part_id"] = data["owners"][row["mesh_id"]][0]
                return {"rows": rows, "islands": islands, "island_errors": errors,
                        "label_universe": list(data["meshes"]), "inactive": True,
                        "automatic_repairs": automatic_repairs, "config_meshes": frozenset(),
                        "replacement_slots": {}, "replacement_candidates": {}}
            if publish is not None:
                # 2026-11-12: Current-trim instances can paint before numbering
                # visits every trim. The existing instance cache reuses this
                # resolution in the full pass; only display ordinals may change.
                publish({
                    "islands": islands,
                    "island_errors": errors,
                    "rows": cls._part_table_rows_data(context, conversion, config, list(ids), {}),
                    "label_universe": [mesh for mesh in ids if mesh in context.objects],
                    "automatic_repairs": automatic_repairs,
                    "config_meshes": frozenset(core.selected_mesh_roles(context, [config])[2]) if config else frozenset(),
                    "replacement_slots": {}, "replacement_candidates": {}, "preliminary": True,
                })
            vehicle_numbering, instance_keys = cls._cached_vehicle_mesh_instance_index(
                context,
                conversion,
            )
            table_rows = cls._part_table_rows_data(
                context,
                conversion,
                config,
                list(ids),
                vehicle_numbering,
            )
            # No column reports the flexbody/prop split any more, but resolving
            # it here still earns its keep: it fills the context's role cache off
            # the UI thread, and the recommendation and mesh-swap paths read that
            # cache on it.
            cls._cached_selected_mesh_roles(context, selected_variants)
            config_meshes = core.selected_mesh_roles(context, [config])[2] if config is not None else set()
            replacement_slots, replacement_candidates = replacement_options(context, config, table_rows)
            part_instances = {
                name: tuple(dict(instance) for instance in core.selected_part_instances(
                    core.selected_parts_for_config(context, name)))
                for name in selected_variants
            }
            return {
                "rows": table_rows,
                "islands": islands,
                "island_errors": errors,
                "label_universe": [object_id for object_id in ids if object_id in context.objects],
                "vehicle_numbering": vehicle_numbering,
                "vehicle_instance_keys": instance_keys,
                "config_meshes": frozenset(config_meshes),
                "automatic_repairs": automatic_repairs,
                "replacement_slots": replacement_slots,
                "replacement_candidates": replacement_candidates,
                "part_instances": part_instances,
            }

    def _current_part_table_snapshot(self):
        snapshot = getattr(self, "part_table_snapshot", None)
        if (isinstance(snapshot, dict)
                and getattr(self, "part_table_snapshot_key", None) == self._part_table_snapshot_key()):
            return snapshot
        return None

    def _preview_config_meshes(self):
        """2026-11-07: Read roles populated by workers; never resolve them on Tk."""
        if self.context is None:
            return None
        snapshot = self._current_part_table_snapshot()
        if snapshot is not None and "config_meshes" in snapshot:
            return snapshot["config_meshes"]
        config = self._mesh_scene_config()
        roles = getattr(self.context, "mesh_roles_cache", {}).get(config)
        if roles is not None:
            return roles[2]
        self._schedule_part_table_snapshot()
        return None

    @classmethod
    def _cached_vehicle_mesh_instance_index(
        cls,
        context: core.VehicleContext,
        conversion: dict[str, object],
    ) -> tuple[dict[str, dict[str, int]], dict[str, list[str]]]:
        """The instance numbering, worked out at most once per pairing set.

        Numbering walks every trim and resolves each one's part tree -- 3.6 s
        on the etk800 -- for a couple of hundred kilobytes of answer that the
        vehicle's own files determine. So it is kept beside the project: the
        first load of a vehicle pays for it and later ones read it back.
        """
        fingerprint = cls._mesh_plan_fingerprint(conversion)
        cached = core.load_cached_mesh_numbering(context, fingerprint)
        if cached is not None:
            return cached
        index = cls._vehicle_mesh_instance_index_data(context, conversion)
        core.save_cached_mesh_numbering(context, fingerprint, index)
        return index

    @classmethod
    def _cached_selected_mesh_roles(
        cls,
        context: core.VehicleContext,
        selected_variants: tuple[str, ...],
    ) -> tuple[set[str], set[str], set[str]]:
        """Which meshes are flexbodies and which are props, across the selection.

        Same story as the numbering, one trim at a time: the split is settled
        by the vehicle's files, so what previous sessions worked out is handed
        to the resolver's own per-trim cache and only the trims missing from it
        are walked. Whatever that leaves behind is written back, so selecting a
        trim the vehicle has not been asked about before costs its walk once.
        """
        known = core.load_cached_mesh_roles(context)
        for config_name, roles in known.items():
            context.mesh_roles_cache.setdefault(config_name, roles)
        result = core.selected_mesh_roles(context, list(selected_variants))
        if len(context.mesh_roles_cache) > len(known):
            core.save_cached_mesh_roles(context, dict(context.mesh_roles_cache))
        return result

    def _schedule_part_table_snapshot(self, *, reset_view: bool = False) -> None:
        if self.context is None:
            return
        key = self._part_table_snapshot_key()
        if key is None:
            return
        self.part_table_pending_reset = self.part_table_pending_reset or reset_view
        if (key == getattr(self, "part_table_snapshot_key", None)
                and isinstance(getattr(self, "part_table_snapshot", None), dict)):
            return
        if self.part_table_running:
            # 2026-11-07: Several UI readers can request the same missing
            # metadata. Queue another pass only when its inputs differ.
            if self.part_table_requested_key != key:
                self.part_table_pending = True
                self.part_table_requested_key = key
            return
        if self.part_table_requested_key == key:
            return
        self.part_table_requested_key = key
        self.part_table_seq += 1
        seq = self.part_table_seq
        context = self.context
        conversion_copy = json.loads(json.dumps(self.conversion, default=str))
        config = self._mesh_scene_config()
        ids = tuple(self.resolved_part_ids)
        selected = tuple(self._selected_variant_names())
        self.part_table_running = True
        self.status_var.set("Preparing part table...")
        publish = None
        if (getattr(self, "_vehicle_analysis_seq", None) == getattr(self, "vehicle_load_seq", -1)
                and self.part_table_snapshot is None):
            def publish(snapshot):
                self.worker_queue.put(("part_table_progress", (seq, context, key, snapshot)))

        def check():
            if (self.part_table_seq != seq or self.context is not context or self.part_table_requested_key != key
                    or getattr(self, "_closing", False) is True):
                raise CancelledError()

        future = self.part_table_builder.submit(
            self._build_part_table_snapshot_worker,
            context,
            conversion_copy,
            config,
            ids,
            selected,
            inactive_preview_selected(self),
            publish=publish, check=check,
        )
        track_cache_task(self, future)
        future.add_done_callback(
            lambda completed, current_seq=seq, current_context=context, current_key=key: self.worker_queue.put(
                ("part_table_success", (current_seq, current_context, current_key, completed))
            )
        )

    def _schedule_pending_part_table_snapshot(self) -> None:
        if not self.part_table_pending:
            return
        reset_view = self.part_table_pending_reset
        self.part_table_pending = False
        self.part_table_pending_reset = False
        self.part_table_requested_key = None
        self._schedule_part_table_snapshot(reset_view=reset_view)

    def _refresh_parts(self, *, reset_view: bool = False) -> None:
        with timed_ui("_refresh_parts"):
            if self.context is None:
                if (writer := getattr(self, "_part_rows_writer", None)) is not None:
                    writer.cancel()
                if hasattr(self, "part_tree"):
                    for item in self.part_tree.get_children():
                        self.part_tree.delete(item)
                self.current_part_ids = []
                self.part_row_mesh_ids = {}
                self._island_rows = {}
                self.part_row_side_refs = {}
                self.part_row_positions = {}
                self.part_instance_rows = {}
                self.part_row_labels = {}
                self.part_child_overrides = {}
                self.part_table_snapshot_key = None
                self.part_table_snapshot = None
                self._part_table_source_snapshot = None
                self._slot_table_source_snapshot = None
                self._refresh_slots()
                self._refresh_triggers()
                return
            # The detail line's position reads placed geometry, so make sure it
            # matches the trim on screen before the rows are built.
            self._refresh_box_preview()
            key = self._part_table_snapshot_key()
            snapshot = self.part_table_snapshot if self.part_table_snapshot_key == key else None
            if not isinstance(snapshot, dict):
                self._schedule_part_table_snapshot(reset_view=reset_view)
                return
            self._apply_part_table_snapshot(snapshot, reset_view=reset_view)

    def _apply_part_table_snapshot(
        self, snapshot: dict[str, object], *, reset_view: bool = False, refresh_related: bool = True,
        object_ids: set[str] | None = None,
    ) -> None:
        if self.context is None:
            return
        query = self.filter_var.get().strip().lower()
        context = self.context
        previous = getattr(self, "_part_table_source_snapshot", None)
        preliminary_rows = (self.part_instance_rows if isinstance(previous, dict)
                            and previous.get("preliminary") and snapshot is not previous else None)

        # 2026-11-08: Display defaults without adding hundreds of no-op recipe entries.
        parts = self.conversion.get("parts", {})
        if not isinstance(parts, dict):
            parts = {}
        if snapshot is not getattr(self, "_part_table_source_snapshot", None):
            self._island_rows = {}
            table_rows = [row for row in (snapshot.get("rows") or ())
                          if row.get("mesh_id") not in CHARACTER_MESHES]
            label_universe = list(snapshot.get("label_universe") or [])
            vehicle_numbering = snapshot.get("vehicle_numbering")
            instance_keys = snapshot.get("vehicle_instance_keys")
            if isinstance(vehicle_numbering, dict) and isinstance(instance_keys, dict):
                self.mesh_instance_numbering_key = self._mesh_numbering_cache_key()
                self.mesh_instance_numbering_cache = vehicle_numbering
                self.mesh_instance_keys_cache = instance_keys
            self.part_row_mesh_ids = {str(row["row_id"]): str(row["mesh_id"]) for row in table_rows}
            self.part_row_side_refs = {str(row["row_id"]): str(row["side_ref"]) for row in table_rows}
            self.part_instance_rows = {str(row["row_id"]): row for row in table_rows}
            display_labels = self._part_display_label_map(
                [str(object_id) for object_id in label_universe]
                + [str(row.get("mesh_id") or "") for row in table_rows if isinstance(row, dict)]
            )
            self.part_row_labels = {
                str(row["row_id"]): self._part_row_label_from_cache(row, display_labels)
                for row in table_rows
                if isinstance(row, dict)
            }
            self.part_row_positions = {
                str(row["row_id"]): (
                    row["position"],
                    str(row["mesh_id"]) in self.context.variant_dependent_meshes,
                )
                for row in table_rows
                if isinstance(row, dict) and row.get("position") is not None
            }
            self._part_table_source_snapshot = snapshot
            self._part_table_source_rows = table_rows
            self._part_table_display_labels = display_labels
            self._part_table_rows_by_mesh = {}
            for row in table_rows:
                self._part_table_rows_by_mesh.setdefault(str(row["mesh_id"]), []).append(row)
        else:
            table_rows = self._part_table_source_rows
            label_universe = list(snapshot.get("label_universe") or [])
            display_labels = self._part_table_display_labels
        active_ids = self._preview_active_ids()
        pair_signature = self._part_table_pair_signature()
        child_sources = tuple(pair for pair in pair_signature if pair[1] == core.MODE_REPLACE_SOURCE and pair[3])
        if child_sources or getattr(self, "part_child_overrides", None):
            self.part_child_overrides = self._replace_source_child_overrides(
                table_rows, label_universe, display_labels,
            )
        else:
            self.part_child_overrides = {}
        self._part_table_pair_state = pair_signature
        self._part_table_child_sources = child_sources
        self._part_table_active_ids = set(active_ids)
        self._part_table_query = query
        if object_ids is not None:
            table_rows = [row for mesh in object_ids for row in self._part_table_rows_by_mesh.get(mesh, ())]
        presentation = []
        manual_delta = self.manual_delta_enabled.get()
        analysing = getattr(self, "_vehicle_analysis_seq", None) == getattr(self, "vehicle_load_seq", -1)
        for row in table_rows:
            if not isinstance(row, dict):
                continue
            row_id = str(row["row_id"])
            object_id = str(row["mesh_id"])
            obj = self.context.objects.get(object_id)
            if obj is None:
                continue
            settings = parts[object_id] if object_id in parts else core.default_part_setting(object_id)
            if not isinstance(settings, dict):
                continue
            settings = row_settings(self.conversion, row, settings)
            mode = str(settings.get("mode", core.MODE_SKIP))
            display_name = display_labels.get(object_id)
            if display_name is None:
                display_name = self._part_display_name(object_id)
            display_label = self.part_row_labels.get(row_id, display_name)
            child_override = self._part_child_override(row_id)
            mode_display = self._part_override_mode_label(child_override) if child_override else mode_label(mode)
            if analysing and object_id not in self._vehicle_analysis_meshes:
                mode_display = "Analysing..."
            if child_override:
                source_display = self._part_child_source_label(child_override)
            elif mode in {core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE}:
                source = str(settings.get("mirrorSource") or "")
                source_display = (display_labels.get(source) or self._part_display_label(source)) if source else "Choose..."
            else:
                source_display = "N/A"
            children = []
            if mode == core.MODE_EDIT_ISLANDS and not child_override:
                if error := snapshot.get("island_errors", {}).get(object_id):
                    source_display = error
                island_rows.append_children(self, children, row, settings,
                    snapshot.get("islands", {}).get(object_id, ()), object_id in active_ids, manual_delta)
            if (
                query
                and query not in object_id.lower()
                and query not in display_name.lower()
                and query not in display_label.lower()
                and query not in mode_display.lower()
                and query not in source_display.lower()
                and query not in (
                    "texture fix"
                    if self._texture_correction_display(mode, settings, child_override) == "Y"
                    else ""
                )
                and query not in str(row.get("slot_path") or "").lower()
                and query not in str(row.get("part_id") or "").lower()
                and query not in mode
                and not any(query in label.lower() or query in values[3].lower()
                            or (values[4] == "Y" and query in "texture fix") for _, label, values in children)
            ):
                continue
            presentation.append((row_id, display_label, (
                    yn_label(settings.get("viewerVisible", True)),
                    yn_label(settings.get("viewerSolo")),
                    yn_label(object_id in active_ids),
                    mode_display,
                    self._texture_correction_display(mode, settings, child_override),
                    source_display,
                    self._part_override_children_label(child_override)
                    if child_override
                    else self._part_children_label(object_id, settings),
                    offset_display(
                        core.MODE_SKIP if child_override else mode,
                        settings.get("translateOffset"),
                        manual_delta=manual_delta,
                    ),
                    offset_display(core.MODE_SKIP if child_override else mode, settings.get("translateOffsetY"),
                                   manual_delta=False, axis="Y"),
                    offset_display(core.MODE_SKIP if child_override else mode, settings.get("translateOffsetZ"),
                                   manual_delta=False, axis="Z"),
                )))
            presentation.extend(children)
        from .table_updates import TreeRowsWriter

        writer = getattr(self, "_part_rows_writer", None)
        if writer is None:
            writer = self._part_rows_writer = TreeRowsWriter(self, self.part_tree, self._row_tags)

        def completed():
            self._fit_part_columns_once()
            if pending := getattr(self, "_pending_island_pick", None):
                self._pending_island_pick = None
                source_context, iid, accumulate = pending
                if source_context is self.context and self.part_tree.exists(iid):
                    self._on_preview_pick(iid, accumulate=accumulate)
            if refresh_related:
                self._refresh_viewer(reset=reset_view)

        # 2026-11-07: Keep unchanged rows and apply changed/removed rows within
        # short Tk callbacks. New edits supersede unfinished presentation work.
        def valid():
            return self.context is context and self._current_part_table_snapshot() is snapshot

        if object_ids is None:
            if preliminary_rows is not None:
                self._remap_part_table_selection(preliminary_rows, presentation)
            parents = {iid: self._island_rows[iid][0] for iid, _, _ in presentation
                       if iid in getattr(self, "_island_rows", {})}
            self.current_part_ids = writer.submit(presentation, valid=valid, completed=completed, parents=parents)
        else:
            writer.patch(presentation, valid=valid, completed=completed)
        if refresh_related:
            # 2026-11-08: Mesh modes, offsets and filtering do not change
            # equivalent-pair labels. Only new inventory/instance metadata
            # refreshes that table here; pair edits refresh it explicitly.
            if snapshot is not getattr(self, "_slot_table_source_snapshot", None):
                self._refresh_slots()
                self._slot_table_source_snapshot = snapshot
            self._refresh_triggers_if_needed()

    def _remap_part_table_selection(self, previous, presentation):
        # 2026-11-12: Vehicle-wide ordinals can rename an early row. Move the
        # live selection by source instance before the batched writer deletes
        # old IDs; never restore a captured selection after later user input.
        def identity(row):
            return tuple(row.get(key) for key in ("mesh_id", "side_ref", "instance_number_key", "ordinal_for_mesh"))

        visible = {iid: (index, text, values) for index, (iid, text, values) in enumerate(presentation)}
        by_instance = {identity(row): iid for iid, row in self.part_instance_rows.items() if iid in visible}

        def target(iid):
            if "|island|" in iid:
                parent, separator, key = iid.partition("|island|")
                mapped = target(parent)
                child = (mapped or "") + separator + key
                return child if child in visible else None
            return by_instance.get(identity(previous[iid])) if iid in previous else None

        selected = tuple(self.part_tree.selection())
        wanted = [mapped for iid in selected if (mapped := target(iid)) is not None]
        focus = target(self.part_tree.focus())
        for iid in dict.fromkeys([*wanted, *([focus] if focus else [])]):
            if not self.part_tree.exists(iid):
                index, text, values = visible[iid]
                parent = self._island_rows[iid][0] if iid in getattr(self, "_island_rows", {}) else ""
                if parent and not self.part_tree.exists(parent):
                    p_index, p_text, p_values = visible[parent]
                    self.part_tree.insert("", "end", iid=parent, text=p_text, values=p_values,
                                          tags=self._row_tags(p_index), open=True)
                self.part_tree.insert(parent, "end", iid=iid, text=text, values=values, tags=self._row_tags(index))
        if set(wanted) != set(selected):
            self.part_tree.selection_set(wanted)
        if focus:
            self.part_tree.focus(focus)

    def _part_table_pair_signature(self):
        # 2026-11-08: Pair changes can alter counterpart/child rows beyond the
        # edited mesh; ordinary modes and distances only affect their own rows.
        parts = self.conversion.get("parts", {})
        return tuple((mesh, settings.get("mode"), settings.get("mirrorSource"),
                      bool(settings.get("includeChildren")))
                     for mesh, settings in parts.items() if isinstance(settings, dict)
                     and settings.get("mode") in {core.MODE_REPLACE_SOURCE, core.MODE_MIRROR_STRUCTURAL})

    def _can_patch_part_table(self, snapshot):
        return (snapshot is not None and snapshot is getattr(self, "_part_table_source_snapshot", None)
                and not self.filter_var.get().strip() and not self._part_table_query
                and self._part_table_pair_signature() == self._part_table_pair_state
                and not self._part_table_child_sources and not self.part_child_overrides)

    def _refresh_part_transform_cells(self, object_ids) -> None:
        """2026-11-08: Format edited meshes only when table membership is unchanged."""
        snapshot = self._current_part_table_snapshot()
        if not self._can_patch_part_table(snapshot):
            self._refresh_parts()
            return
        changed = {self._part_row_mesh_id(mesh) for mesh in object_ids}
        changed.update(set(self._preview_active_ids()) ^ self._part_table_active_ids)
        self._apply_part_table_snapshot(snapshot, object_ids=changed)

    def _fit_part_columns_once(self) -> None:
        """Fit the Mesh Transforms columns to the vehicle that just loaded.

        The arming is spent here rather than on every rebuild: a mode edit, a
        filter keystroke and a preview refresh all rebuild these rows, and any
        of them snapping the columns back would undo a width the user had
        dragged. A rebuild with nothing in it -- a filter that matches no mesh
        while the vehicle is still loading -- leaves the arming for the
        refresh that does have rows to measure.
        """
        if not getattr(self, "part_columns_need_fit", False) or not self.current_part_ids:
            return
        self.part_columns_need_fit = False
        self._fit_tree_columns(self.part_tree)

    def _refresh_preview_dependent_part_cells(self) -> None:
        """2026-11-07: Update scene-dependent values through bounded row writes."""
        with timed_ui("_refresh_preview_dependent_part_cells"):
            if self.context is None or not hasattr(self, "part_tree"):
                return
            snapshot = self._current_part_table_snapshot()
            if snapshot is not None:
                if self._can_patch_part_table(snapshot):
                    changed = set(self._preview_active_ids()) ^ self._part_table_active_ids
                    if changed:
                        self._apply_part_table_snapshot(snapshot, refresh_related=False, object_ids=changed)
                    return
                self._apply_part_table_snapshot(snapshot, refresh_related=False)

    def _schedule_parts_refresh(self, *, reset_view: bool = False) -> None:
        self.part_refresh_pending_reset = self.part_refresh_pending_reset or reset_view
        if self.part_refresh_running:
            self.part_refresh_pending = True
            self.part_refresh_seq += 1
            return
        if self.part_refresh_after_id is not None:
            return
        self.part_refresh_after_id = self.after_idle(self._run_scheduled_parts_refresh)

    def _run_scheduled_parts_refresh(self) -> None:
        self.part_refresh_after_id = None
        reset_view = self.part_refresh_pending_reset
        self.part_refresh_pending = False
        self.part_refresh_pending_reset = False
        self._start_parts_refresh(reset_view=reset_view)

    def _start_parts_refresh(self, *, reset_view: bool = False) -> None:
        self.part_refresh_after_id = None
        if self.context is None:
            self.resolved_part_ids = []
            self._refresh_parts(reset_view=reset_view)
            return
        selected = tuple(self._selected_variant_names())
        self.part_refresh_seq += 1
        seq = self.part_refresh_seq
        if not selected:
            self.resolved_part_ids = []
            self._refresh_parts(reset_view=reset_view)
            self.status_var.set("No trims selected; 0 used part(s) displayed")
            return
        context = self.context
        self.status_var.set(f"Resolving used parts for {len(selected)} trim(s)...")
        self.part_refresh_running = True
        future = self.part_resolver.submit(self._resolve_part_ids_worker, context, selected)
        track_cache_task(self, future)
        future.add_done_callback(
            lambda completed, current_seq=seq, current_context=context, should_reset=reset_view, current_selected=selected: self.worker_queue.put(
                ("parts_success", (current_seq, current_context, should_reset, current_selected, completed))
            )
        )

    @staticmethod
    def _resolve_part_ids_worker(
        context: core.VehicleContext,
        selected: tuple[str, ...],
    ) -> list[str]:
        # 2026-11-07: Disk caches can block just like resolution; read, repair
        # and publish them on the same worker rather than in Tk callbacks.
        cached_ids = core.load_cached_part_ids(context, selected)
        if cached_ids is not None:
            resolved = [part_id for part_id in cached_ids if part_id in context.objects]
            if resolved:
                return resolved
            core.clear_parts_cache(context)
        _flex, _props, all_meshes = core.selected_mesh_roles(context, list(selected))
        resolved = sorted(mesh for mesh in all_meshes if mesh in context.objects)
        core.save_cached_part_ids(context, selected, resolved)
        return resolved

    def _selected_variant_names(self) -> list[str]:
        if self.context is None:
            return []
        variants = self.conversion.get("variants", {})
        if not isinstance(variants, dict):
            return []
        return [
            name
            for name, settings in variants.items()
            if name in self.context.variants
            and isinstance(settings, dict)
            and core.variant_build_mode(settings) != core.BUILD_OFF
        ]

    def _preview_base_part_ids(self) -> list[str]:
        if self.context is None:
            return []
        if inactive_preview_selected(self):
            snapshot = self.part_table_snapshot if self.part_table_snapshot_key == self._part_table_snapshot_key() else None
            if isinstance(snapshot, dict) and snapshot.get("inactive"):
                return [mesh for mesh in snapshot["label_universe"] if mesh not in CHARACTER_MESHES]
            scene = getattr(getattr(self, "viewer", None), "scene", None)
            payload = getattr(scene, "texture_payload", None)
            return ([mesh for mesh in payload.get("inactive_meshes", ()) if mesh not in CHARACTER_MESHES]
                    if isinstance(payload, dict) else [])
        seen: set[str] = set()
        out: list[str] = []
        for row_id in (self.resolved_part_ids or self.current_part_ids):
            object_id = self._part_row_mesh_id(row_id)
            if object_id in self.context.objects and object_id not in seen and object_id not in CHARACTER_MESHES:
                seen.add(object_id)
                out.append(object_id)
        # 2026-12-11: A physical plate choice can fit geometry absent from every
        # stock trim. Include it before applying the normal Visible/Solo settings.
        scene = getattr(getattr(self, "viewer", None), "scene", None)
        out.extend(sorted(set(getattr(scene, "fitted_plate_meshes", ())) - seen))
        return out

    def _resolved_visible_ids(self) -> set[str]:
        """The set of parts actually present in the active preview / final
        visible output for the current variant selection: Solo (if any part is
        soloed) or per-part Visible toggles, over the resolved used-part set.
        Table selection deliberately has no effect here -- Visible/Solo have the
        final say over what the preview and the converted output contain."""
        if self.context is None:
            return set()
        parts = self.conversion.get("parts", {})
        base_ids = self._preview_base_part_ids()
        solo_ids = {
            object_id
            for object_id in base_ids
            if isinstance(parts, dict)
            and isinstance(parts.get(object_id), dict)
            and parts[object_id].get("viewerSolo")
        }
        if solo_ids:
            return solo_ids
        return {
            object_id
            for object_id in base_ids
            if not isinstance(parts, dict)
            or not isinstance(parts.get(object_id), dict)
            or parts[object_id].get("viewerVisible", True)
        }

    def _refresh_viewer(self, *, reset: bool = False) -> None:
        with timed_ui("_refresh_viewer"):
            if self.viewer is None:
                return
            visible_ids = self._resolved_visible_ids()
            # Selected inactive parts are temporarily injected into the GPU scene
            # (scene.extra); show them while they stay selected. Intersecting with
            # the live selection hides a stale extra instantly after deselection,
            # before the scene rebuild that drops it has landed.
            scene = getattr(self.viewer, "scene", None)
            selected_meshes = self._selected_part_mesh_ids()
            pick_to_row = getattr(scene, "pick_to_row", {}) if scene is not None else {}
            if isinstance(pick_to_row, dict):
                for preview_mesh, row_mesh in pick_to_row.items():
                    if str(row_mesh) in visible_ids:
                        visible_ids.add(str(preview_mesh))
            extras = set(getattr(scene, "extra", ()) or ())
            visible_ids |= extras & selected_meshes
            visible_ids.difference_update(CHARACTER_MESHES)
            current_mesh_ids = {self._part_row_mesh_id(row_id) for row_id in self.current_part_ids}
            if not getattr(self, "_part_table_query", ""):
                current_mesh_ids.update(getattr(scene, "fitted_plate_meshes", ()))
            children = vars(self).get("_island_rows", {})
            groups = getattr(scene, "groups", {})
            island_solos = set()
            for iid, (parent, _key, name, ref) in children.items():
                mesh = self._part_row_mesh_id(parent)
                address = ref if ref in groups else name
                child = island_rows.child_settings(self, iid)
                if mesh in current_mesh_ids:
                    current_mesh_ids.add(address)
                if (mesh in visible_ids or (address in extras and mesh in selected_meshes)) and child.get("viewerVisible", True):
                    visible_ids.add(address)
                if child.get("viewerSolo") and address in groups:
                    island_solos.add(address)
            if island_solos:
                if any(self._get_part_setting(mesh, "viewerSolo", False) for mesh in visible_ids):
                    visible_ids.update(island_solos)
                else:
                    visible_ids = island_solos
            # 2026-10-25: mapped preview instances belong to their table row
            # for dimming as well as visibility and picking. A converted-only
            # wide mirror otherwise dims despite its controlling row being shown.
            if isinstance(pick_to_row, dict):
                current_mesh_ids.update(
                    str(preview_mesh) for preview_mesh, row_mesh in pick_to_row.items()
                    if str(row_mesh) in current_mesh_ids
                )
            # 2026-09-06: Missing rows only mean "filtered out" after the current
            # table has arrived. A scene can finish first during a vehicle load.
            table_ready = (
                isinstance(self.part_table_snapshot, dict)
                and self.part_table_snapshot_key == self._part_table_snapshot_key()
            )
            dimmed_ids = visible_ids - current_mesh_ids if table_ready else set()
            self.viewer.set_visible_ids(list(visible_ids), reset=reset)
            if hasattr(self.viewer, "set_dimmed_ids"):
                self.viewer.set_dimmed_ids(dimmed_ids)
            # Selection only drives the highlight outline (skipped for hidden parts
            # in the renderer); it never adds a part to the visible set above.
            selected_ids = self._selected_preview_ids() if self.viewer_supports_scene else selected_meshes
            # A selected trigger row halos its box, the same as a selected mesh
            # row halos its mesh -- the box is scene geometry with no part row,
            # so its id has to be added here rather than coming from the table.
            selected_ids = set(selected_ids) | self._selected_trigger_scene_ids()
            self.viewer.set_selected_ids(selected_ids)

    def _preview_active_ids(self) -> set[str]:
        """Object ids present on the trim currently shown in the moderngl
        preview -- i.e. the config chosen in the Config dropdown. This
        indicates which parts the converted trim actually uses; it is NOT
        affected by the viewer Visible/Solo toggles (those only filter what is
        drawn). Ground truth is the built scene's mesh groups (keyed by object
        id, already excluding inactive/geometry-less rows for this config)."""
        if inactive_preview_selected(self):
            return set()
        scene = getattr(self.viewer, "scene", None) if self.viewer is not None else None
        groups = getattr(scene, "groups", None)
        if groups:
            # Temporarily-shown inactive parts (scene.extra) are in the scene
            # but not part of the previewed trim; they are never Active.
            active = set(groups.keys()) - set(getattr(scene, "extra", ()) or ())
            active.update(row["island_parent"] for row in getattr(scene, "texture_payload", {}).get("instances", ())
                          if "island_parent" in row and row["mesh"] in active)
            return active
        # 2026-11-07: Without a GPU scene, use roles prepared by the table or
        # source worker. A cold lookup schedules work instead of blocking Tk.
        if self.context is None:
            return set()
        config = self._mesh_scene_config()
        if config is None:
            return set()
        all_meshes = self._preview_config_meshes() or ()
        return {mesh for mesh in all_meshes if mesh in self.context.objects}

    def _selected_extra_preview_ids(self) -> list[str]:
        """Inactive table meshes that should still be present in the GPU scene.

        Selection and Solo are both explicit user requests to look at a mesh.
        If the focused trim does not use that mesh, inject it as ``extra`` so
        the visibility filter cannot collapse the scene to an absent id.
        Active meshes are never in this list, so normal trim preview behaviour
        is unchanged.
        """
        if inactive_preview_selected(self):
            return []
        if self.context is None or not hasattr(self, "part_tree"):
            return []
        config = self._mesh_scene_config()
        if config is None:
            return []
        all_meshes = self._preview_config_meshes()
        if all_meshes is None:
            return []
        parts = self.conversion.get("parts", {})
        solo_ids = {
            object_id
            for object_id in self._preview_base_part_ids()
            if isinstance(parts, dict)
            and isinstance(parts.get(object_id), dict)
            and parts[object_id].get("viewerSolo")
        }
        solo_ids.update(self._part_row_mesh_id(parent)
                        for iid, (parent, _, _, _) in vars(self).get("_island_rows", {}).items()
                        if island_rows.child_settings(self, iid).get("viewerSolo"))
        return sorted(
            object_id
            for object_id in self._selected_part_mesh_ids() | solo_ids
            if object_id in self.context.objects and object_id not in all_meshes
        )

    def _refresh_active_cells(self) -> None:
        """Update the parts table Active (Y/N) column for every displayed row to
        reflect the trim currently shown in the moderngl preview."""
        if not hasattr(self, "part_tree") or self.part_tree is None:
            return
        self._refresh_preview_dependent_part_cells()

    def _refresh_delta_label(self) -> None:
        if hasattr(self, "steering_ref_var"):
            self._refresh_steering_ref_selection()
        if self.context is None:
            self.auto_delta_var.set("")
            return
        auto = core.auto_delta_magnitude(self.context, self.conversion)
        source_refs = core.auto_delta_source_refs(self.context, self.conversion)
        # 2026-11-14: The reference is displayed beside the magnitude.
        self.auto_delta_var.set(fmt_float(auto) if source_refs else f"{auto:g} (default)")

    def _update_detail(self) -> None:
        with timed_ui("_update_detail"):
            # 2026-11-07: Edits and selections can change the preview, including
            # optional selected meshes. Worker completions only refresh labels
            # through _refresh_detail, avoiding another conversion snapshot.
            if self.context is not None:
                self._schedule_mesh_scene()
            self._refresh_detail()

    def _refresh_detail(self) -> None:
        with timed_ui("_refresh_detail"):
            if self.context is None:
                self.detail_var.set("")
                return
            selected_parts = self.part_tree.selection()
            if selected_parts:
                row_id = selected_parts[0]
                if child := getattr(self, "_island_rows", {}).get(row_id):
                    mode = island_rows.child_settings(self, row_id).get("mode", core.MODE_SKIP)
                    self.detail_var.set(f"{self.part_tree.item(child[0], 'text')} / "
                                        f"{self.part_tree.item(row_id, 'text')} · {mode_label(mode)}")
                    return
                object_id = self._part_row_mesh_id(row_id)
                obj = self.context.objects.get(object_id)
                settings = self.conversion.get("parts", {}).get(object_id, {})
                settings = row_settings(self.conversion, getattr(self, "part_instance_rows", {}).get(row_id, {}), settings)
                if obj:
                    display_name = self._part_row_label(row_id, object_id, self.resolved_part_ids)
                    mode = str(settings.get("mode", core.MODE_SKIP)) if isinstance(settings, dict) else core.MODE_SKIP
                    child_override = self._part_child_override(row_id)
                    mode_display = self._part_override_mode_label(child_override) if child_override else mode_label(mode)
                    part_offset = (
                        offset_display(
                            mode,
                            settings.get("translateOffset") if isinstance(settings, dict) else None,
                            manual_delta=self.manual_delta_enabled.get(),
                        )
                        if mode in OFFSET_MODES and not child_override
                        else "N/A"
                    )
                    position, varies = self._table_position(row_id)
                    source = self._swap_source_label(object_id, settings) if isinstance(settings, dict) else ""
                    if child_override:
                        source = self._part_child_source_label(child_override)
                    texture_note = (
                        ", texture correction"
                        if isinstance(settings, dict)
                        and self._texture_correction_display(mode, settings, child_override) == "Y"
                        else ""
                    )
                    ref_note = ""
                    side_ref = self._part_row_side_ref(row_id)
                    if side_ref != object_id:
                        row = getattr(self, "part_instance_rows", {}).get(row_id) or {}
                        ref_note = f", fitted in {row.get('slot_path')}"
                    self.detail_var.set(
                        f"{display_name}: {mode_display}, "
                        f"full id {object_id}{ref_note}{texture_note}, source {source or 'N/A'}, x {fmt_float(position[0])}, offset {part_offset}, "
                        f"dae {obj.dae_path}{self._variant_position_note(object_id) if varies else ''}"
                    )
                    return
            # 2026-11-08: Build Settings already shows transform/variant totals.
            self.detail_var.set(f"{len(self.current_part_ids)} mesh(es) displayed")

    def _set_all_variants_selected(self, selected: bool) -> None:
        if self.context is None:
            return
        variants = self.conversion.setdefault("variants", {})
        for config_name in self.context.variants:
            settings = variants.setdefault(config_name, {})
            if isinstance(settings, dict):
                core.set_variant_build_mode(settings, core.BUILD_CONVERTED if selected else core.BUILD_OFF)
        self._refresh_variants()
        self._schedule_parts_refresh(reset_view=True)
        self._refresh_delta_label()
        self._update_detail()
        self.status_var.set(
            f"{'All trims selected' if selected else 'All trims cleared'}; updating used parts..."
        )

    def _toggle_variant_selected(self, config_name: str) -> None:
        variants = self.conversion.setdefault("variants", {})
        settings = variants.setdefault(config_name, {})
        if isinstance(settings, dict):
            mode = core.variant_build_mode(settings)
            core.set_variant_build_mode(
                settings,
                core.BUILD_OFF if mode != core.BUILD_OFF else core.BUILD_CONVERTED,
            )
        self._refresh_variants()
        self._schedule_parts_refresh(reset_view=True)
        self._refresh_delta_label()
        self._update_detail()
        state = BUILD_LABELS[core.variant_build_mode(settings)] if isinstance(settings, dict) else "N"
        self.status_var.set(f"{config_name} {state}; updating used parts...")

    def _variant_click(self, event: tk.Event) -> None:
        if configuration_locked(self):
            return None
        self._close_tree_combo_editor()
        if not self._tree_body_click(self.variant_tree, event):
            return None
        item = self.variant_tree.identify_row(event.y)
        column = self.variant_tree.identify_column(event.x)
        if not item or self.context is None:
            return
        name = self._tree_column_name(self.variant_tree, column)
        if name == "build":
            self._toggle_variant_selected(item)
            return "break"
        if name == "stock_hand":
            settings = self.conversion.get("variants", {}).get(item, {})
            if core.variant_build_mode(settings) not in {core.BUILD_CONVERTED, core.BUILD_BOTH}:
                return "break"
            labels, mapping = self._variant_stock_hand_choices(item, settings)
            self._edit_tree_combo(
                self.variant_tree,
                item,
                column,
                labels,
                self._variant_stock_hand_label(item, settings),
                lambda value: self._set_variant_setting(item, "sourceHandOverride", mapping[value]),
            )
            return "break"
        if name == "plate":
            labels, mapping = self._variant_plate_choices(item)
            current_label = self._variant_plate_label(item, self.conversion.get("variants", {}).get(item, {}))
            self._edit_tree_combo(
                self.variant_tree,
                item,
                column,
                labels,
                current_label,
                lambda value: self._set_variant_plate_choice(item, mapping[value]),
            )
            return "break"
        if name == "registration":
            self._edit_tree_entry(
                self.variant_tree, item, column,
                str(self._get_variant_setting(item, "registration", "") or ""),
                lambda value: self._set_variant_setting(item, "registration", value.strip()),
            )
            return "break"
        if name in {"front_plate", "rear_plate"}:
            side = "front" if name == "front_plate" else "rear"
            key = "frontPlate" if side == "front" else "rearPlate"
            choices = self._plate_part_choices_for_ui(item, side)
            if choices is None:
                self.status_var.set("Preparing plate options...")
                return "break"
            labels = [choice.label for choice in choices]
            values_by_label = {choice.label: choice.value for choice in choices}
            current_value = self._get_variant_setting(item, key, plate_generator.PLATE_PART_AUTO)
            current_label = self._plate_part_label_for_ui(
                item,
                side,
                current_value,
            )
            self._edit_tree_combo(
                self.variant_tree,
                item,
                column,
                labels,
                current_label,
                lambda value: self._set_variant_setting(item, key, values_by_label[value]),
            )
            return "break"
        if name is not None:
            # Clicking the descriptive cells keeps the old quick on/off action.
            self._toggle_variant_selected(item)
            return "break"
        return None

    def _variant_double_click(self, event: tk.Event) -> None:
        if configuration_locked(self):
            return "break"
        self._close_tree_combo_editor()
        if not self._tree_body_click(self.variant_tree, event):
            return None
        item = self.variant_tree.identify_row(event.y)
        column = self.variant_tree.identify_column(event.x)
        if not item:
            return
        name = self._tree_column_name(self.variant_tree, column)
        if name in {"plate", "registration"}:
            return self._variant_click(event)
        elif name == "stock_hand":
            settings = self.conversion.get("variants", {}).get(item, {})
            if core.variant_build_mode(settings) not in {core.BUILD_CONVERTED, core.BUILD_BOTH}:
                return "break"
            labels, mapping = self._variant_stock_hand_choices(item, settings)
            self._edit_tree_combo(
                self.variant_tree,
                item,
                column,
                labels,
                self._variant_stock_hand_label(item, settings),
                lambda value: self._set_variant_setting(item, "sourceHandOverride", mapping[value]),
            )
