from __future__ import annotations

from collections import Counter

from .file_tasks import save_settings
from .managed_occupants import CHARACTER_MESHES
from .prop_origin_preview import (
    preview_identity,
    repaired_entries,
    scene_entry,
)
from .shared import *
from .workflow_tasks import track_cache_task


def notify_available_drive_sides(app):
    hands = app.variant_detected_hands.values()
    if core.HAND_LHD not in hands or core.HAND_RHD not in hands:
        return
    seq = app._displayed_vehicle_load_seq
    if seq != app.vehicle_load_seq or seq == app._drive_side_notice_seq:
        return
    app._drive_side_notice_seq = seq

    def show_notice():
        if seq == app.vehicle_load_seq and not getattr(app, "_closing", False):
            messagebox.showinfo(
                "Both driving sides available",
                "This vehicle includes left-hand-drive and right-hand-drive configurations. "
                "You may already be able to select your preferred driving side in BeamNG’s "
                "Vehicle Configuration menu.\n\nYou can still convert the selected trim in BeamXP.",
                parent=app,
            )

    app.after_idle(show_notice)


def _config_labels(variants, *, preview=False):
    labels = {}
    for name, variant in variants.items():
        label = variant.display_name or name
        if preview and not variant.display_name:
            label = re.sub(r"_(?:rhd|lhd)$", "", name, flags=re.IGNORECASE)
        labels[name] = label

    # 2026-11-28: Count the whole vehicle so disabling a sibling cannot rename a trim.
    # An authored name may also match a newly qualified label.
    counts = Counter(labels.values())
    while len(counts) < len(labels) or (preview and INACTIVE_LABEL in counts):
        for name, label in labels.items():
            if counts[label] > 1:
                labels[name] = f"{label} [{name}]"
            elif preview and label == INACTIVE_LABEL:
                labels[name] = f"{label} (config)"
        counts = Counter(labels.values())
    return labels


class VariantWorkflowMixin:
    """Variant table state, output selection, hand detection, and box-preview positioning."""

    def _refresh_variants(self) -> None:
        if schedule := getattr(self, "_schedule_conversion_preparation", None):
            schedule()
        if self.context is None:
            return
        self._close_tree_combo_editor()
        context = self.context
        variants = self.conversion.setdefault("variants", {})
        labels = _config_labels(context.variants)
        rows = []
        for config_name in sorted(context.variants):
            settings = variants.setdefault(
                config_name,
                {
                    "selected": False,
                    "build": core.BUILD_OFF,
                    "sourceHandOverride": core.HAND_AUTO,
                    "frontPlate": plate_generator.PLATE_PART_AUTO,
                    "rearPlate": plate_generator.PLATE_PART_AUTO,
                },
            )
            if not isinstance(settings, dict):
                continue
            detected = self._detected_hand_for_ui(config_name)
            # 2026-10-31: Only legacy choices requesting a conversion remain selected.
            build_mode = (core.BUILD_CONVERTED
                          if core.variant_build_mode(settings) in {core.BUILD_CONVERTED, core.BUILD_BOTH}
                          else core.BUILD_OFF)
            core.set_variant_build_mode(settings, build_mode)
            stock_hand = (
                self._variant_stock_hand_label(config_name, settings, detected)
                if build_mode in {core.BUILD_CONVERTED, core.BUILD_BOTH}
                else "—"
            )
            rows.append((config_name, "", (
                    BUILD_LABELS[build_mode],
                    labels[config_name],
                    stock_hand,
                    self._variant_plate_label(config_name, settings),
                    str(settings.get("registration") or "").strip() or (
                        f"{self.conversion['defaultRegistration']} (default)" if self.conversion.get("defaultRegistration") else "Default"),
                    self._plate_part_label_for_ui(
                        config_name,
                        "front",
                        settings.get("frontPlate"),
                    ),
                    self._plate_part_label_for_ui(
                        config_name,
                        "rear",
                        settings.get("rearPlate"),
                    ),
                )))
        from .table_updates import TreeRowsWriter

        writer = getattr(self, "_variant_rows_writer", None)
        if writer is None:
            writer = self._variant_rows_writer = TreeRowsWriter(self, self.variant_tree, self._row_tags)
        # 2026-11-07: Plate metadata and handedness arrive independently. Keep
        # existing rows/selection and yield while applying only changed cells.
        writer.submit(rows, valid=lambda: self.context is context)
        self._refresh_plate_summary()
        self._refresh_preview_outputs()

    def _request_variant_plate_metadata(self):
        from .variant_metadata import prepare_plate_choices, signature
        from .workflow_tasks import submit

        context = self.context
        snapshot = {"variants": {name: dict(settings) for name, settings in
                                 self.conversion.get("variants", {}).items() if isinstance(settings, dict)}}
        key = id(context), signature(context, snapshot)
        submit(self, "variant_plates_done", key,
               lambda check: prepare_plate_choices(context, snapshot, check, publish=False))

    def _plate_part_choices_for_ui(self, config, side):
        choices = getattr(self.context, "_ui_plate_choices", {}).get((config, side))
        if choices is None:
            self._request_variant_plate_metadata()
            return ()
        return choices

    def _plate_part_label_for_ui(self, config, side, value):
        value = plate_generator.normalized_plate_part_choice(value)
        label = getattr(self.context, "_ui_plate_labels", {}).get((config, side, value))
        if label is None:
            self._request_variant_plate_metadata()
            return "Loading..."
        return label

    def _handle_variant_plates_done(self, payload):
        from .workflow_tasks import current

        request, future = payload
        if not current(self, "variant_plates_done", request) or request.key[0] != id(self.context):
            return
        try:
            choices, labels = future.result()
        except Exception as exc:
            self.status_var.set(f"Plate options could not be loaded: {exc}")
            return
        self.context._ui_plate_choices, self.context._ui_plate_labels = choices, labels
        self._refresh_variants()

    def _variant_plate_label(self, config_name: str, settings: dict[str, object]) -> str:
        binding = plate_generator.normalized_plate_binding(settings.get("plate"), variant=True)
        if binding["mode"] == plate_generator.PLATE_MODE_GENERAL:
            return self._vehicle_plate_label()
        return self._plate_binding_label(binding)

    def _refresh_plate_summary(self) -> None:
        if hasattr(self, "plate_summary_var"):
            self.plate_summary_var.set(plate_generator.plate_summary_label(
                self.conversion, records=getattr(self, "_plate_design_records", {})))

    def _detected_hand_for_ui(self, config_name: str) -> str:
        return self.variant_detected_hands.get(config_name, "..." if not self.variant_detection_complete else core.HAND_UNKNOWN)

    def _variant_stock_hand_label(
        self,
        config_name: str,
        settings: dict[str, object],
        detected: str | None = None,
    ) -> str:
        detected = detected if detected is not None else self._detected_hand_for_ui(config_name)
        override = str(settings.get("sourceHandOverride", core.HAND_AUTO))
        if override in {core.HAND_LHD, core.HAND_RHD, core.HAND_UNKNOWN} and override != detected:
            return override
        if detected == "...":
            return "Detecting..."
        return f"{detected} (default)"

    def _variant_stock_hand_choices(
        self,
        config_name: str,
        settings: dict[str, object],
    ) -> tuple[list[str], dict[str, str]]:
        detected = self._detected_hand_for_ui(config_name)
        default_label = "Detecting..." if detected == "..." else f"{detected} (default)"
        mapping = {default_label: core.HAND_AUTO}
        for hand in (core.HAND_LHD, core.HAND_RHD):
            if hand != detected:
                mapping[hand] = hand
        override = str(settings.get("sourceHandOverride", core.HAND_AUTO))
        if override == core.HAND_UNKNOWN and core.HAND_UNKNOWN not in mapping:
            mapping[core.HAND_UNKNOWN] = core.HAND_UNKNOWN
        return list(mapping), mapping

    def _variant_output_name_for_ui(
        self,
        config_name: str,
        settings: dict[str, object],
        detected: str | None = None,
    ) -> str:
        detected = detected if detected is not None else self._detected_hand_for_ui(config_name)
        mode = core.variant_build_mode(settings)
        if mode == core.BUILD_OFF:
            return "skip"
        override = str(settings.get("sourceHandOverride", core.HAND_AUTO))
        source = override if override != core.HAND_AUTO else detected
        outputs: list[str] = []
        if mode in {core.BUILD_CONVERTED, core.BUILD_BOTH}:
            if source == "...":
                outputs.append("detecting")
            else:
                target = core.target_hand_for(source, core.ACTION_OPPOSITE)
                outputs.append("skip" if target is None else core.variant_output_name(config_name, target))
        if mode in {core.BUILD_ORIGINAL, core.BUILD_BOTH}:
            outputs.append(core.original_plate_output_name(config_name))
        return ", ".join(outputs)

    def _output_config_sources_for_ui(self) -> tuple[dict[str, str], dict[str, str]]:
        if self.context is None:
            return {}, {}
        variants = self.conversion.get("variants", {})
        if not isinstance(variants, dict):
            return {}, {}
        choices: dict[str, str] = {}
        outputs: dict[str, str] = {}
        labels = _config_labels(self.context.variants, preview=True)

        for config_name, settings in variants.items():
            if config_name not in self.context.variants or not isinstance(settings, dict):
                continue
            detected = self._detected_hand_for_ui(config_name)
            mode = core.variant_build_mode(settings)
            if mode == core.BUILD_OFF:
                continue
            label = labels[config_name]
            output_name = ""
            if mode in {core.BUILD_CONVERTED, core.BUILD_BOTH}:
                override = str(settings.get("sourceHandOverride", core.HAND_AUTO))
                source = override if override != core.HAND_AUTO else detected
                target = core.target_hand_for(source, core.ACTION_OPPOSITE)
                if target is not None:
                    output_name = core.variant_output_name(config_name, target)
                elif source == "...":
                    # 2026-11-30: The source trim can be selected while its output hand is pending.
                    choices[label] = config_name
            if not output_name and mode in {core.BUILD_ORIGINAL, core.BUILD_BOTH}:
                output_name = core.original_plate_output_name(config_name)
            if output_name:
                choices[label] = config_name
                outputs[label] = output_name
        return choices, outputs

    def _has_optional_preview_parts(self) -> bool:
        from beamxp.inactive_parts import cached_inventory, inventory, inventory_key

        from .workflow_tasks import submit

        context = self.context
        if not context.variants:
            return False
        key = inventory_key(context)
        data = cached_inventory(context, key)
        if data is not None:
            return any(mesh not in CHARACTER_MESHES for mesh in data["meshes"])
        # 2026-11-25: A fresh project's recommendation worker already computes
        # the inventory and hands its context back at the end of analysis.
        if getattr(self, "_vehicle_analysis_seq", None) is None:
            submit(self, "optional_parts_done", (id(context), key), lambda check: inventory(core, context, check))
        return False

    def _handle_optional_parts_done(self, payload) -> None:
        from .workflow_tasks import current

        request, future = payload
        if not current(self, "optional_parts_done", request) or request.key[0] != id(self.context):
            return
        try:
            future.result()
        except Exception as exc:
            self.status_var.set(f"Optional parts could not be loaded: {exc}")
            return
        self._refresh_preview_outputs()
        if inactive_preview_selected(self):
            self._schedule_mesh_scene(immediate=True)
            self._refresh_parts()

    def _refresh_preview_outputs(self) -> None:
        if self.context is None or not hasattr(self, "preview_output_combo"):
            self.preview_output_to_config = {}
            self.preview_output_to_output = {}
            self.preview_output_hover = None
            self.preview_output_var.set("")
            if hasattr(self, "preview_output_combo"):
                self.preview_output_combo.configure(values=(), state="disabled")
            return
        current = self.preview_output_var.get()
        if current != INACTIVE_LABEL:
            self._explicit_inactive_context = None
        choices, outputs = self._output_config_sources_for_ui()
        # 2026-11-03: A browse view, not a generated configuration/output.
        values = sorted(choices)
        has_configs = bool(values)
        if self._has_optional_preview_parts():
            choices[INACTIVE_LABEL] = ""
            values.append(INACTIVE_LABEL)
        elif self.preview_output_hover == INACTIVE_LABEL:
            self.preview_output_hover = None
        self.preview_output_to_config = choices
        self.preview_output_to_output = outputs
        self.preview_output_combo.configure(values=values)
        # 2026-11-30: Respect a deliberate Optional selection when configs become available.
        automatic_inactive = (current == INACTIVE_LABEL and has_configs
                              and getattr(self, "_explicit_inactive_context", None) is not self.context)
        if current in choices and not automatic_inactive:
            selected = current
        else:
            selected = self._cached_preview_output(choices, outputs)
            if selected == INACTIVE_LABEL and has_configs:
                selected = ""
            tree_selection = self.variant_tree.selection()
            if tree_selection:
                config_name = tree_selection[0]
                settings = self.conversion.get("variants", {}).get(config_name, {})
                output = (
                    self._variant_output_name_for_ui(config_name, settings)
                    if isinstance(settings, dict)
                    else ""
                )
                if not selected:
                    actual_outputs = {item.strip() for item in output.split(",") if item.strip()}
                    selected = next(
                        (label for label, actual in outputs.items() if actual in actual_outputs),
                        "",
                    )
            if not selected and values:
                selected = values[0]
        self.preview_output_var.set(selected)
        if self.worker_running or not values:
            self.preview_output_combo.configure(state="disabled")
        else:
            self.preview_output_combo.configure(state="readonly")

    def _preview_output_cache_key(self) -> str | None:
        if self.context is None:
            return None
        source = str(self.context.source_zip.resolve(strict=False))
        return f"{source}|{self.context.vehicle_id}"

    def _cached_preview_output(
        self,
        choices: dict[str, str],
        outputs: dict[str, str],
    ) -> str:
        key = self._preview_output_cache_key()
        cache = self.settings.setdefault("previewOutputByVehicle", {})
        if not key or not isinstance(cache, dict):
            return ""
        entry = cache.get(key)
        if isinstance(entry, dict):
            if entry.get("view") == "inactive" and INACTIVE_LABEL in choices:
                return INACTIVE_LABEL
            output = str(entry.get("output") or "")
            if output in choices:
                return output
            for label, actual_output in outputs.items():
                if actual_output == output:
                    return label
            config = str(entry.get("config") or "")
            if config:
                for label, source_config in choices.items():
                    if source_config == config:
                        return label
        elif isinstance(entry, str):
            if entry in choices:
                return entry
            for label, actual_output in outputs.items():
                if actual_output == entry:
                    return label
        return ""

    def _remember_preview_output(self, label: str | None = None) -> None:
        key = self._preview_output_cache_key()
        if key is None:
            return
        display_label = (label if label is not None else self.preview_output_var.get()).strip()
        if display_label == INACTIVE_LABEL:
            cache = self.settings.setdefault("previewOutputByVehicle", {})
            if not isinstance(cache, dict):
                cache = self.settings["previewOutputByVehicle"] = {}
            cache[key] = {"view": "inactive"}
            save_settings(self)
            return
        config = self.preview_output_to_config.get(display_label)
        output = self.preview_output_to_output.get(display_label)
        if not config:
            return
        cache = self.settings.setdefault("previewOutputByVehicle", {})
        if not isinstance(cache, dict):
            cache = {}
            self.settings["previewOutputByVehicle"] = cache
        cache[key] = {"config": config}
        if output:
            cache[key]["output"] = output
        save_settings(self)

    def _preview_output_selected(self) -> None:
        self.preview_output_hover = None
        self._explicit_inactive_context = self.context if self.preview_output_var.get() == INACTIVE_LABEL else None
        self._remember_preview_output()
        self._schedule_mesh_scene(immediate=True)
        # The detail line's position and the box viewer both show the previewed
        # trim's positions, so they have to follow the Config dropdown.
        self._refresh_box_preview()
        self._invalidate_slot_usage()
        self._refresh_parts()

    def _selected_preview_output_name(self) -> str:
        label = (self.preview_output_hover or self.preview_output_var.get()).strip()
        return self.preview_output_to_output.get(label, "")

    def _wire_preview_output_popdown(self) -> None:
        """Hot-load trims while scrolling the Config dropdown. The ttk
        combobox popdown listbox is a plain Tcl widget with no Python wrapper;
        watch it via its <Map> event and poll the highlighted entry while it
        stays open."""
        combo = self.preview_output_combo
        try:
            popdown = str(combo.tk.call("ttk::combobox::PopdownWindow", combo))
            listbox = f"{popdown}.f.l"
            if not int(combo.tk.call("winfo", "exists", listbox)):
                return
            start = combo.register(self._start_preview_hover_watch)
            combo.tk.call("bind", listbox, "<Map>", f"+{start}")
        except tk.TclError:
            return
        self._preview_popdown_listbox = listbox

    def _start_preview_hover_watch(self) -> None:
        if self._preview_hover_after is not None:
            try:
                self.after_cancel(self._preview_hover_after)
            except Exception:
                pass
            self._preview_hover_after = None
        self._preview_hover_poll()

    def _preview_hover_poll(self) -> None:
        self._preview_hover_after = None
        combo = self.preview_output_combo
        listbox = self._preview_popdown_listbox
        mapped = False
        label = None
        if listbox is not None:
            try:
                mapped = bool(int(combo.tk.call("winfo", "ismapped", listbox)))
                if mapped:
                    selection = combo.tk.call(listbox, "curselection")
                    if selection:
                        index = selection[0] if isinstance(selection, (tuple, list)) else selection
                        label = str(combo.tk.call(listbox, "get", index))
            except tk.TclError:
                mapped = False
        if not mapped:
            self._end_preview_hover_watch()
            return
        if (
            label
            and label in self.preview_output_to_config
            and label != (self.preview_output_hover or self.preview_output_var.get())
        ):
            was_inactive = inactive_preview_selected(self)
            self.preview_output_hover = label
            self._schedule_mesh_scene(immediate=True)
            if was_inactive != inactive_preview_selected(self):
                self._refresh_parts()
        self._preview_hover_after = self.after(90, self._preview_hover_poll)

    def _end_preview_hover_watch(self) -> None:
        if self.preview_output_hover is None:
            return
        was_inactive = inactive_preview_selected(self)
        self.preview_output_hover = None
        # Confirming fires <<ComboboxSelected>> with the same trim already
        # loaded (snapshot-guarded no-op); after a cancel this restores the
        # preview of the actual selection.
        self._schedule_mesh_scene(immediate=True)
        if was_inactive != inactive_preview_selected(self):
            self._refresh_parts()

    def _variant_detection_signature(self) -> tuple[str, ...]:
        return core.variant_hand_detection_signature(self.conversion)

    def _invalidate_variant_detection(self) -> None:
        self.variant_detected_hands = {}
        self.variant_detection_complete = False
        self.mesh_scene_hash = None

    def _schedule_variant_detection(self) -> None:
        if self.context is None:
            return
        if self.variant_detection_complete:
            return
        if self.variant_detection_running:
            self.variant_detection_pending = True
            return
        self._start_variant_detection()

    def _start_variant_detection(self) -> None:
        if self.context is None:
            return
        self.variant_detection_running = True
        self.variant_detection_pending = False
        self.variant_detection_seq += 1
        seq = self.variant_detection_seq
        context = self.context
        signature = self._variant_detection_signature()
        conversion_copy = json.loads(json.dumps(self.conversion, default=str))
        future = self.variant_detector.submit(self._variant_detection_worker, context, conversion_copy)
        track_cache_task(self, future)
        future.add_done_callback(
            lambda completed, current_seq=seq, current_context=context, current_signature=signature: self.worker_queue.put(
                ("variant_hands_done", (current_seq, current_context, current_signature, completed))
            )
        )

    @staticmethod
    def _variant_detection_worker(
        context: core.VehicleContext,
        conversion: dict[str, object],
    ) -> dict[str, str]:
        return core.detect_hands_for_variants(context, conversion)

    def _handle_variant_hands_done(self, payload: object) -> None:
        seq, context, signature, completed = payload
        self.variant_detection_running = False
        should_apply = (
            seq == self.variant_detection_seq
            and context is self.context
            and signature == self._variant_detection_signature()
        )
        try:
            detected = completed.result()
        except Exception as exc:
            if should_apply:
                self.variant_detected_hands = {}
                self.variant_detection_complete = True
                self._refresh_variants()
                self.status_var.set(f"Trim handedness detection failed: {exc}")
                # 2026-09-14: Release the deferred preview on failure too;
                # the source-trim fallback remains usable without detection.
                self._schedule_mesh_scene(immediate=True)
            if self.variant_detection_pending:
                self._schedule_variant_detection()
            return
        if should_apply:
            self.variant_detected_hands = {
                config_name: hand
                for config_name, hand in detected.items()
                if hand in {core.HAND_LHD, core.HAND_RHD, core.HAND_UNKNOWN}
            }
            self.variant_detection_complete = True
            self.mesh_scene_hash = None
            self._refresh_variants()
            self._schedule_mesh_scene(immediate=True)
            notify_available_drive_sides(self)
        if self.variant_detection_pending:
            self._schedule_variant_detection()

    def _table_position(self, object_id: str) -> tuple[tuple[float, float, float], bool]:
        """Where the part's geometry actually sits, and whether that varies by trim.

        These are the drawn mesh's centre, not its DAE pivot. The pivot is
        meaningless for meshes authored in vehicle space with an identity node
        matrix -- a whole column of engine parts read 0,0,0 while rendering
        correctly. The box preview data is already the placed geometry for the
        trim on screen, so it is the same number the viewer draws."""
        if self.context is None:
            return ((0.0, 0.0, 0.0), False)
        mesh_id = self._part_row_mesh_id(object_id) if hasattr(self, "_part_row_mesh_id") else object_id
        # 2026-11-04: A repaired prop's displayed surface can differ from the
        # resolver's stored pivot. Keep this UI-only lookup on the live view.
        viewer = getattr(self, "viewer", None)
        scene = getattr(viewer, "scene", None)
        snapshot = getattr(self, "part_table_snapshot", None) or {}
        repairs = (getattr(scene, "origin_repaired_meshes", set())
                   | set(snapshot.get("automatic_repairs", {}))
                   | {mesh for mesh, settings in getattr(self, "conversion", {}).get("parts", {}).items()
                      if isinstance(settings, dict) and settings.get("propOriginRepair") is True})
        if mesh_id in repairs:
            if scene is not None:
                side_ref = self._part_row_side_ref(object_id) if hasattr(self, "_part_row_side_ref") else object_id
                names = next(([name] for name in (side_ref, object_id) if name in scene.groups), [])
                if not names:
                    names = [name for name, row in scene.pick_to_row.items() if row == object_id]
                if not names:
                    names = [mesh_id]
                entry = scene_entry(scene, names, stock=bool(viewer.show_stock))
            else:
                entry = self.box_preview_by_id.get(mesh_id)
            if entry and entry.get("center") is not None:
                return tuple(entry["center"]), mesh_id in self.context.variant_dependent_meshes
        row_positions = getattr(self, "part_row_positions", {})
        if object_id in row_positions:
            position, varies = row_positions[object_id]
            return (tuple(float(value) for value in position), bool(varies))
        if hasattr(self, "_part_row_mesh_id"):
            object_id = self._part_row_mesh_id(object_id)
        obj = self.context.objects.get(object_id)
        if obj is None:
            return ((0.0, 0.0, 0.0), False)
        varies = object_id in self.context.variant_dependent_meshes
        entry = self.box_preview_by_id.get(object_id) or self.context.preview_by_id.get(object_id)
        centre = (entry or {}).get("center")
        if centre is not None:
            return (tuple(float(value) for value in centre), varies)
        # No geometry (prop-only rows with no mesh in the DAE): fall back to
        # the resolved pivot rather than showing nothing.
        # 2026-11-07: The table/scene workers supply resolved positions. A
        # temporarily missing row must not invoke the resolver from selection.
        return ((obj.x, obj.y, obj.z), varies)

    def _refresh_box_preview(self, *, force: bool = False) -> None:
        """Re-point the placed-geometry data at the previewed trim.

        Feeds the fallback box viewer and the selected row's reported position
        (the GPU scene builds its own geometry per config). Updated in place because
        ModelPreview holds the dict by reference, and skipped when the trim has
        not changed since it costs a pass over every mesh."""
        if self.context is None:
            self.box_preview_by_id.clear()
            self._box_preview_config = None
            return
        config = self._mesh_scene_config()
        if self.viewer_supports_scene:
            # 2026-11-07: GPU scene completion owns placed bounds. Even the
            # origin identity can read source ZIPs, so no resolver runs here.
            if not self.box_preview_by_id:
                self.box_preview_by_id.update(self.context.preview_by_id)
            return
        from .workflow_tasks import submit

        conversion = json.loads(json.dumps(self.conversion, default=str))
        explicit = tuple(sorted(mesh for mesh, settings in conversion.get("parts", {}).items()
                                if isinstance(settings, dict) and settings.get("propOriginRepair") is True))
        key = id(self.context), config, explicit
        if not force and key == getattr(self, "_box_preview_request_key", None):
            return
        self._box_preview_request_key = key
        if not self.box_preview_by_id:
            self.box_preview_by_id.update(self.context.preview_by_id)
        submit(self, "box_preview_done", key, self._box_preview_worker, self.context, conversion, config)

    @staticmethod
    def _box_preview_worker(check, context, conversion, config):
        check()
        identity = preview_identity(core, context, conversion, config)
        entries = (core.preview_entries_for_config(context, config) if config in context.variants
                   else dict(context.preview_by_id))
        check()
        if config in context.variants:
            entries = repaired_entries(core, context, conversion, config, entries)
        return identity, entries

    def _handle_box_preview_done(self, payload):
        from .workflow_tasks import current

        request, future = payload
        if (not current(self, "box_preview_done", request) or request.key[0] != id(self.context)
                or request.key[1] != self._mesh_scene_config()):
            return
        try:
            identity, entries = future.result()
            self._box_preview_key = identity
        except Exception:
            entries = self.context.preview_by_id
        self._box_preview_config = request.key[1]
        self.box_preview_by_id.clear()
        self.box_preview_by_id.update(entries)
        self._refresh_viewer(reset=False)
        self._refresh_detail()

    def _origin_repaired_preview_entries(self, entries, config):
        return repaired_entries(core, self.context, self.conversion, config, entries)

    def _variant_position_note(self, object_id: str) -> str:
        """Where else this part's geometry sits, for the marked (*) rows.

        Geometry centres, matching the position the detail line reports --
        quoting pivots here would contradict it."""
        if self.context is None:
            return ""
        key = id(self.context), object_id
        cache = getattr(self, "_variant_position_notes", {})
        if key in cache:
            return cache[key]
        from .workflow_tasks import submit

        submit(self, "variant_position_done", key, self._variant_position_worker, self.context, object_id)
        return ""

    @staticmethod
    def _variant_position_worker(check, context, object_id):
        baked = (context.preview_by_id.get(object_id) or {}).get("center")
        obj = context.objects.get(object_id)
        if baked is None or obj is None:
            return ""
        representative = (obj.x, obj.y, obj.z)
        by_position: dict[tuple[float, ...], list[str]] = {}
        for config_name in sorted(context.variants):
            check()
            try:
                resolved = core.resolved_mesh_positions_for_config(context, config_name)
            except Exception:
                continue
            entry = resolved.get(object_id)
            if entry is None:
                continue
            # Same shift preview_entries_for_config applies, for one mesh:
            # building the whole per-config mapping here would copy every
            # mesh once per trim.
            key = tuple(
                round(float(baked[i]) + entry.position[i] - representative[i], 4)
                for i in range(3)
            )
            by_position.setdefault(key, []).append(config_name)
        if len(by_position) < 2:
            return ""
        shown = sorted(by_position.items(), key=lambda item: -len(item[1]))[:3]
        parts = [f"x {key[0]:.4f} y {key[1]:.4f} ({len(cfgs)} trims)" for key, cfgs in shown]
        more = "" if len(by_position) <= 3 else f", +{len(by_position) - 3} more"
        return f" | * varies by trim: {'; '.join(parts)}{more}"

    def _handle_variant_position_done(self, payload):
        from .workflow_tasks import current

        request, future = payload
        if not current(self, "variant_position_done", request) or request.key[0] != id(self.context):
            return
        try:
            note = future.result()
        except Exception:
            note = ""
        notes = getattr(self, "_variant_position_notes", None)
        if notes is None or any(key[0] != id(self.context) for key in notes):
            self._variant_position_notes = notes = {}
        notes[request.key] = note
        self._refresh_detail()
