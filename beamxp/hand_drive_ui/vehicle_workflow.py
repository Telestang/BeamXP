from __future__ import annotations

from .file_tasks import save_settings
from .recommendation_engine import build_mode_recommendations
from .shared import *


class VehicleWorkflowMixin:
    """Source selection, recent-model history, loading, viewer replacement, and global plate state."""

    def _open_zip_dialog(self) -> None:
        initial = existing_initial_dir(self.settings.get("lastVehicleZipFolder"), core.WORKSPACE_DIR)
        path = self._ask_open_filename(
            title="Open BeamNG vehicle zip",
            initialdir=initial,
            filetypes=(("Zip files", "*.zip"), ("All files", "*.*")),
        )
        if path:
            self._load_source_zip(Path(path))

    # ----- Model dropdown history -----------------------------------------

    def _recent_vehicle_entries(self) -> list[tuple[Path, str]]:
        """Persisted (zip, vehicle id) history, newest first, malformed rows
        dropped. Missing zips are kept so the history survives an unplugged
        drive; they are handled when actually selected."""
        recent = self.settings.get("recentVehicles")
        if not isinstance(recent, list):
            return []
        entries: list[tuple[Path, str]] = []
        for item in recent:
            if not isinstance(item, dict):
                continue
            zip_str = str(item.get("zip") or "")
            vehicle_id = str(item.get("vehicleId") or "")
            if zip_str and vehicle_id:
                entries.append((Path(zip_str), vehicle_id))
        return entries

    def _record_recent_vehicle(self, source_zip: Path, vehicle_id: str) -> None:
        zip_str = str(source_zip)
        recent = self.settings.get("recentVehicles")
        if not isinstance(recent, list):
            recent = []
        deduped = [
            item
            for item in recent
            if isinstance(item, dict)
            and not (str(item.get("zip")) == zip_str and str(item.get("vehicleId")) == vehicle_id)
        ]
        deduped.insert(0, {"zip": zip_str, "vehicleId": vehicle_id})
        self.settings["recentVehicles"] = deduped

    def _prune_recent_vehicle(self, source_zip: Path, vehicle_id: str) -> None:
        zip_str = str(source_zip)
        recent = self.settings.get("recentVehicles")
        if not isinstance(recent, list):
            return
        self.settings["recentVehicles"] = [
            item
            for item in recent
            if isinstance(item, dict)
            and not (str(item.get("zip")) == zip_str and str(item.get("vehicleId")) == vehicle_id)
        ]
        save_settings(self)

    def _model_history_label(self, vehicle_id: str, taken: dict[str, object]) -> str:
        """The dropdown label for a vehicle in the zip currently open by hand.

        Follows VehicleListing.label(): the display name the folder scan would
        have shown ("Lexus LC", not "lc500"), then a bracketed tag for where it
        came from, then a number if that much is already taken. [imported]
        stands beside [mod] as the third origin a row can have -- neither
        configured folder listed this one, the user opened it themselves.
        """
        name = self.vehicle_display_names.get(vehicle_id) or vehicle_id
        base = f"{name} [imported]"
        label = base
        suffix = 2
        while label in taken:
            label = f"{base} #{suffix}"
            suffix += 1
        return label

    def _load_source_zip(self, source_zip: Path, vehicle_id: str | None = None) -> None:
        from .workflow_tasks import cancel_vehicle_metadata, submit

        # 2026-11-07: Reading every catalog/info entry in a ZIP can block the
        # first paint of the loading indicator, especially on mod archives.
        self.vehicle_load_seq += 1
        cancel_vehicle_metadata(self)
        self._set_load_busy(True)
        self.status_var.set(f"Reading {source_zip.name}...")
        key = (self.vehicle_load_seq, source_zip, vehicle_id)
        submit(self, "vehicle_catalog_done", key, self._vehicle_catalog_worker, source_zip)

    @staticmethod
    def _vehicle_catalog_worker(check, source_zip):
        check()
        catalog = core.vehicle_catalog_entries_in_zip(source_zip)
        check()
        return catalog

    def _handle_vehicle_catalog_done(self, payload) -> None:
        from .workflow_tasks import current

        request, future = payload
        seq, source_zip, vehicle_id = request.key
        if not current(self, "vehicle_catalog_done", request) or seq != self.vehicle_load_seq:
            return
        try:
            catalog = future.result()
            vehicle_ids = [entry.vehicle_id for entry in catalog]
            if not vehicle_ids:
                # Reached both by a zip holding no vehicle content at all and
                # by one holding only shared parts, so the message names what
                # a convertible vehicle needs rather than what was missing.
                raise RuntimeError(
                    "No convertible vehicle was found in this zip.\n\n"
                    "BeamXP needs a vehicles/<model>/ folder holding a mesh and at "
                    "least one config (.pc) file. Shared parts such as "
                    "vehicles/common, and add-ons that only supply parts for "
                    "another vehicle, cannot be converted on their own."
                )
            self.source_zip = source_zip
            self.settings["lastVehicleZipFolder"] = str(source_zip.parent)
            save_settings(self)
            self.vehicle_ids = vehicle_ids
            self.vehicle_display_names = {
                entry.vehicle_id: entry.display_name for entry in catalog if entry.display_name
            }
            self.source_var.set(str(source_zip))
            selected_vehicle = vehicle_id if vehicle_id in vehicle_ids else vehicle_ids[0]
            self._rebuild_model_combo()
            self.vehicle_var.set(self._combo_label_for(source_zip, selected_vehicle))
            self.last_model_label = self.vehicle_var.get()
            self._show_model_preview(self.vehicle_var.get())
            self._load_selected_vehicle(vehicle_id=selected_vehicle)
        except Exception as exc:
            self._set_load_busy(False)
            self._show_error("Open zip failed", str(exc))
            self.status_var.set("Open zip failed")

    @staticmethod
    def _same_zip(left: Path, right: Path) -> bool:
        """Compare zip paths the way the filesystem does.

        The settings file and the folder scan can disagree on case and
        separators for the same file, and a mismatch silently strands the
        loaded vehicle outside its own dropdown entry.
        """
        return os.path.normcase(os.path.normpath(str(left))) == os.path.normcase(
            os.path.normpath(str(right))
        )

    def _combo_label_for(self, source_zip: Path, vehicle_id: str) -> str:
        """The dropdown label standing for (zip, vehicle), or the bare id."""
        for label, (zip_path, vid) in self.model_entries.items():
            if vid == vehicle_id and self._same_zip(zip_path, source_zip):
                return label
        return vehicle_id

    def _load_selected_vehicle(
        self, *, force_reload: bool = False, vehicle_id: str | None = None
    ) -> None:
        if self.source_zip is None:
            return
        if vehicle_id is None:
            # The combo shows display names ("ETK 800-Series"), so map back.
            label = self.vehicle_var.get()
            entry = self.model_entries.get(label)
            vehicle_id = entry[1] if entry else label
        if not vehicle_id:
            vehicle_id = self.vehicle_ids[0] if self.vehicle_ids else None
        if not vehicle_id:
            return
        self.vehicle_load_seq += 1
        from .workflow_tasks import cancel_vehicle_metadata
        cancel_vehicle_metadata(self)
        seq = self.vehicle_load_seq
        if force_reload:
            self.status_var.set(f"Re-scanning vehicles/{vehicle_id} (ignoring cache)...")
        else:
            self.status_var.set(f"Loading vehicles/{vehicle_id}...")
        self._set_load_busy(True)
        worker = threading.Thread(
            target=self._vehicle_load_worker,
            args=(self.source_zip, vehicle_id, force_reload, seq, self._mods_folder()),
            daemon=True,
        )
        worker.start()

    def _vehicle_load_worker(
        self,
        source_zip: Path,
        vehicle_id: str,
        force_reload: bool,
        seq: int,
        mods_folder: Path | None = None,
    ) -> None:
        try:
            context = core.load_vehicle_context(source_zip, vehicle_id, use_cache=not force_reload)
            plate_generator.prepare_native_plate_designs(context, mods_folder)
            if force_reload:
                core.clear_parts_cache(context)
                core.clear_variant_hands_cache(context)
                core.clear_part_table_caches(context)
            conversion, loaded = core.load_or_create_conversion(context)
            plate_generator.migrate_custom_plate_sets(conversion, vehicle_id)
            # 2026-11-07: Source/config metadata belongs to loading, not the
            # Tk completion handler or each subsequent table refresh.
            context._ui_cached_variant_hands = core.load_cached_variant_hands(context, conversion) or {}
            from .variant_metadata import prepare_plate_choices
            prepare_plate_choices(context, conversion)
            recommendations = []
            if not loaded:
                # 2026-09-09: Prepare fresh projects across every trim; saved
                # projects retain their build choices and edited transforms.
                for settings in conversion["variants"].values():
                    core.set_variant_build_mode(settings, core.BUILD_CONVERTED)
                config_names = tuple(conversion["variants"])
                object_ids = self._resolve_part_ids_worker(context, config_names)
                boxes = self._collect_trigger_boxes(context, config_names)
                recommendations = build_mode_recommendations(
                    context,
                    object_ids,
                    config_names,
                    boxes,
                )
            self.worker_queue.put(
                ("vehicle_load_success", (seq, source_zip, vehicle_id, context, conversion, loaded, recommendations))
            )
        except Exception as exc:
            self.worker_queue.put(("vehicle_load_error", (seq, exc)))

    # Every control that acts on the vehicle currently on screen. None of them
    # can mean anything before one is loaded, so they grey out together rather
    # than each answering an empty window its own way -- which is how the same
    # click came to raise a popup on one button and do nothing at all on the
    # next. Add a new vehicle-scoped button here and it inherits the rule.
    VEHICLE_BUTTONS = (
        "refresh_button",
        "recommend_button",
        "convert_all_button",
        "clear_builds_button",
        "save_config_button",
        "import_config_button",
        "new_side_pair_button",
        "remove_side_pair_button",
        "clear_slot_pairs_button",
        "reset_trigger_button",
        "clear_triggers_button",
        "toggle_triggers_button",
        "show_all_parts_button",
        "hide_all_parts_button",
        "active_only_parts_button",
        "clear_solo_parts_button",
        "install_button",
        "blender_button",
        "fix_jbeam_structures_check",
        "structure_tolerance_spin",
    )

    def _vehicle_controls_enabled(self) -> bool:
        """Whether a vehicle is loaded and not mid-load or mid-build."""
        return self.context is not None and not self.model_load_busy and not self.worker_running

    def _refresh_vehicle_control_state(self) -> None:
        """Restate every vehicle-scoped control from the current context."""
        state = "normal" if self._vehicle_controls_enabled() else "disabled"
        for name in self.VEHICLE_BUTTONS:
            button = getattr(self, name, None)
            if button is not None:
                button.configure(state=state)
        self._refresh_plate_control_state()

    def _refresh_plate_control_state(self) -> None:
        """2026-09-17: Choosing a default design requires a loaded, idle vehicle."""
        if not hasattr(self, "plate_choice_combo"):
            return  # _set_busy can run before the layout is built
        enabled = self._vehicle_controls_enabled()
        self.plate_choice_combo.configure(state="readonly" if enabled else "disabled")

    def _set_load_busy(self, busy: bool) -> None:
        self.open_button.configure(state="disabled" if busy else "normal")
        self.model_load_busy = busy
        self._update_model_combo_state()
        # A vehicle load drives the same progress bar a build does, so it goes
        # through _set_busy, which restates the buttons on its way out.
        self._set_busy(busy)

    def _handle_vehicle_load_success(self, payload: object) -> None:
        seq, source_zip, vehicle_id, context, conversion, loaded, recommendations = payload
        if seq != self.vehicle_load_seq:
            return
        self._reset_vehicle_ui_state()
        self.context = context
        self.conversion = conversion
        if recommendations:
            self._apply_recommendations(recommendations)
        self.preview_output_var.set("")
        cached_hands = getattr(context, "_ui_cached_variant_hands", {})
        self.variant_detected_hands = cached_hands
        self.variant_detection_complete = all(name in cached_hands for name in context.variants)
        self.variant_detection_pending = False
        self.settings["lastVehicleZipPath"] = str(source_zip)
        self.settings["lastVehicleId"] = vehicle_id
        self._record_recent_vehicle(source_zip, vehicle_id)
        save_settings(self)
        self._rebuild_model_combo()
        self.vehicle_var.set(self._combo_label_for(source_zip, vehicle_id))
        self.last_model_label = self.vehicle_var.get()
        self._show_model_preview(self.vehicle_var.get())
        self._set_load_busy(False)
        self._sync_delta_to_ui()
        self._sync_plate_to_ui()
        self._sync_texture_quality_to_ui()
        self.rear_window_sticker_var.set(self.conversion.get("rearWindowSticker") is True)
        self._sync_fix_jbeam_structures_to_ui()
        self._replace_viewer()
        self._refresh_all(reset_view=True)
        if not self.variant_detection_complete:
            self._schedule_variant_detection()
        self._schedule_mesh_scene(immediate=True)
        loaded_text = "loaded exact project config" if loaded else "new project config"
        self.project_var.set(f"Project: {context.project_dir} ({loaded_text})")
        from_cache = " (from cache)" if getattr(context, "loaded_from_cache", False) else ""
        self.status_var.set(
            f"Loaded {context.vehicle_id}{from_cache}: {len(context.variants)} variant(s), "
            f"{len(context.objects)} DAE object(s)"
            + (f"; applied {len(recommendations)} recommendation(s)" if not loaded else "")
        )

    def _reset_vehicle_ui_state(self) -> None:
        # 2026-09-06: Clear rows and their lookup maps together before the new
        # context can reach selection handlers or preview filters. The new part
        # table arrives asynchronously; until then no old vehicle rows are valid.
        self._close_tree_combo_editor()
        self._cancel_structural_prompt()
        for name in ("part_refresh_after_id", "mesh_scene_after", "_preview_hover_after"):
            after_id = getattr(self, name)
            if after_id is not None:
                self.after_cancel(after_id)
                setattr(self, name, None)
        self.preview_output_hover = None
        self.preview_output_to_config = {}
        self.preview_output_to_output = {}
        for tree in (self.variant_tree, self.part_tree, self.slot_tree, self.trigger_tree):
            children = tree.get_children()
            if children:
                tree.delete(*children)
            tree.focus("")
        self.resolved_part_ids = []
        self.current_part_ids = []
        self.part_row_mesh_ids = {}
        self.part_row_side_refs = {}
        self.part_row_positions = {}
        self.part_instance_rows = {}
        self.part_row_labels = {}
        self.part_child_overrides = {}
        self.current_slot_ids = []
        self.side_pair_rows_by_iid = {}
        self.side_pair_pick_target = None
        self.trigger_rows_by_iid = {}
        self._invalidate_slot_usage()
        self._invalidate_trigger_cache()
        self.box_preview_by_id.clear()
        self._box_preview_config = None
        self.part_columns_need_fit = True
        self.mesh_instance_numbering_key = None
        self.mesh_instance_numbering_cache = {}
        self.mesh_instance_keys_cache = {}
        self._clear_mesh_instance_cache()
        self.part_table_snapshot_key = None
        self.part_table_snapshot = None
        self.part_table_requested_key = None
        # 2026-09-06: Invalidate results, but retain running flags until their
        # callbacks drain so each scheduler still owns at most one worker.
        self.part_refresh_seq += 1
        self.part_table_seq += 1
        self.mesh_scene_seq += 1
        self.mesh_scene_hash = None
        self.mesh_scene_reset_pending = True

    def _handle_vehicle_load_error(self, payload: object) -> None:
        seq, exc = payload
        if seq != self.vehicle_load_seq:
            return
        self._set_load_busy(False)
        if self.context is None:
            # The zip path went up the moment it was picked, so a failed load
            # would otherwise leave the window naming a vehicle it does not
            # have while every control sits greyed out.
            self.source_var.set(NO_VEHICLE_LOADED)
        self._show_error("Load vehicle failed", str(exc))
        self.status_var.set("Load vehicle failed")

    def _replace_viewer(self) -> None:
        if self.viewer is not None and self.viewer_supports_scene:
            try:
                self.viewer.destroy()  # releases the GL context
            except Exception:
                pass
        for child in self.viewer_holder.winfo_children():
            child.destroy()
        self.viewer = None
        self.viewer_supports_scene = False
        if self.context is None:
            return
        if mesh_preview is not None:
            try:
                self.viewer = mesh_preview.MeshPreview(self.viewer_holder)
                self.viewer_supports_scene = True
                self.viewer.on_pick = self._on_preview_pick
                self.viewer.on_deselect = self._clear_all_selection
                self.viewer.set_message("building preview...")
            except Exception as exc:
                print(f"[preview] GPU mesh preview unavailable ({exc}); using box preview")
                self.viewer = None
        if self.viewer is None:
            # The box viewer reads this dict live, so it is refreshed in place
            # whenever the previewed trim changes (see _refresh_box_preview).
            self._refresh_box_preview()
            self.viewer = ModelPreview(self.viewer_holder, self.box_preview_by_id)
        self.viewer.grid(row=0, column=0, sticky="nsew")
        # A fresh viewer starts with the boxes drawn, so carry the toggle over:
        # loading another vehicle must not put back what was hidden.
        self._apply_trigger_visibility()

    def _sync_delta_to_ui(self) -> None:
        delta = self.conversion.get("delta", {})
        if not isinstance(delta, dict):
            delta = {}
            self.conversion["delta"] = delta
        self.manual_delta_enabled.set(bool(delta.get("manual")))
        magnitude = delta.get("magnitude")
        self.manual_delta_var.set("" if magnitude in (None, "") else fmt_float(abs(float(magnitude))))
        self._manual_delta_toggled(refresh=False)

    def _sync_texture_quality_to_ui(self) -> None:
        self.conversion["textureQuality"] = core.texture_quality_setting(self.conversion)
        self._refresh_texture_quality_choices()

    def _refresh_texture_quality_choices(self) -> None:
        if not hasattr(self, "texture_quality_combo"):
            return
        self.texture_quality_to_tier = {
            core.TEXTURE_QUALITY_LABELS[tier]: tier
            for tier in core.BC7_QUALITY_TIERS
        }
        labels = list(self.texture_quality_to_tier)
        self.texture_quality_combo.configure(values=labels)
        current = core.texture_quality_setting(self.conversion)
        self.texture_quality_var.set(core.TEXTURE_QUALITY_LABELS[current])

    def _texture_quality_changed(self) -> None:
        tier = self.texture_quality_to_tier.get(
            self.texture_quality_var.get(), core.DEFAULT_BC7_QUALITY
        )
        self.conversion["textureQuality"] = tier
        self._schedule_conversion_preparation()
        self._refresh_texture_quality_choices()
        self.status_var.set(
            f"Texture quality: {core.TEXTURE_QUALITY_LABELS[tier]}"
        )

    def _rear_window_sticker_changed(self) -> None:
        self.conversion["rearWindowSticker"] = self.rear_window_sticker_var.get()
        self._schedule_conversion_preparation()
        self.status_var.set("Rear-window sticker enabled for converted exports" if self.rear_window_sticker_var.get()
                            else "Rear-window sticker disabled")

    def _sync_fix_jbeam_structures_to_ui(self) -> None:
        self._sync_exhaust_to_ui()
        self.fix_jbeam_structures_var.set(self.conversion.get("fixJbeamStructures") is True)
        tolerance = core.normalized_symmetry_tolerance_mm(self.conversion.get("structureSymmetryToleranceMm"))
        self.structure_tolerance_var.set(f"{tolerance:g}")

    def _structure_tolerance_changed(self) -> None:
        try:
            value = float(self.structure_tolerance_var.get().strip() or 0)
        except ValueError:
            value = None
        tolerance = core.normalized_symmetry_tolerance_mm(value) if value is not None else (
            core.normalized_symmetry_tolerance_mm(self.conversion.get("structureSymmetryToleranceMm"))
        )
        self.structure_tolerance_var.set(f"{tolerance:g}")
        if tolerance == self.conversion.get("structureSymmetryToleranceMm"):
            return
        self.conversion["structureSymmetryToleranceMm"] = tolerance
        self._schedule_conversion_preparation()
        self.status_var.set(
            f"Symmetry tolerance {tolerance:g} mm: nodes this close to a mirror image count as existing support"
            if tolerance else "Symmetry tolerance 0 mm: existing support needs exact mirror images"
        )

    def _fix_jbeam_structures_changed(self) -> None:
        enabled = self.fix_jbeam_structures_var.get()
        self.conversion["fixJbeamStructures"] = enabled
        self._schedule_conversion_preparation()
        self.status_var.set(
            "Experimental JBeam fixes enabled for compatible structures"
            if enabled else "Experimental JBeam fixes disabled"
        )

    def _sync_plate_to_ui(self) -> None:
        # 2026-11-07: Load/import workers migrate legacy designs before they
        # publish the conversion. This method only updates displayed values.
        self.conversion["plate"] = plate_generator.normalized_plate_binding(self.conversion.get("plate"))
        self._refresh_plate_choices()
        self._refresh_plate_summary()

    def _refresh_plate_choices(self) -> None:
        if not hasattr(self, "plate_choice_combo"):
            return
        self.plate_choice_to_id = self._plate_design_choices()
        self.plate_choice_combo.configure(values=list(self.plate_choice_to_id))
        self.plate_choice_var.set(self._plate_binding_label(plate_generator.normalized_plate_binding(self.conversion.get("plate"))))
        self._refresh_plate_control_state()

    def _main_plate_choice_changed(self) -> None:
        choice = self.plate_choice_to_id.get(self.plate_choice_var.get())
        if choice is None:
            return
        if choice[0] == "new":
            self._new_plate_set()
            return
        self.conversion["plate"] = self._binding_for_plate_choice(choice)
        self._refresh_plate_summary()
        self._refresh_plate_choices()
        self._refresh_variants()
        self._update_detail()
        self.status_var.set(f"Licence plates: {self.plate_choice_var.get()}")

    def _vehicle_plate_label(self) -> str:
        binding = plate_generator.normalized_plate_binding(self.conversion.get("plate"))
        return f"Vehicle default ({self._plate_binding_label(binding)})"

    def _refresh_all(self, *, reset_view: bool = False) -> None:
        self._refresh_variants()
        self._schedule_parts_refresh(reset_view=reset_view)
        self._refresh_delta_label()
        self._update_detail()
