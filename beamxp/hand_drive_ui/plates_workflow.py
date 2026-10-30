from __future__ import annotations

from tkinter import simpledialog

from .shared import *


class PlatesWorkflowMixin:
    """Shared design selection, trim registrations and library integration."""

    def _plate_design_choices(self) -> dict[str, tuple[str, str, str]]:
        mapping = {"Original design": (plate_generator.PLATE_MODE_OFF, "", "")}
        records = plate_generator.plate_set_records()
        library_parts = {plate_generator.library_plate_part_id(str(record["id"])) for record in records}
        for record in records:
            label = f"BeamXP: {record['name']}"
            if label in mapping:
                label = f"{label} ({record['id']})"
            mapping[label] = (plate_generator.PLATE_MODE_SET, str(record["id"]), "")
        for part_id, name in plate_generator.native_plate_designs(self.context).items():
            if part_id in library_parts:
                continue
            label = name if name not in mapping else f"{name} ({part_id})"
            mapping[label] = (plate_generator.PLATE_MODE_NATIVE, part_id, "")
        mapping["New +"] = ("new", "", "")
        return mapping

    def _plate_binding_label(self, binding: dict[str, object]) -> str:
        mode = binding["mode"]
        identity = str(binding.get("partId" if mode == plate_generator.PLATE_MODE_NATIVE else "setId") or "")
        for label, (choice_mode, choice_id, _) in self._plate_design_choices().items():
            if choice_mode == mode and (mode == plate_generator.PLATE_MODE_OFF or choice_id == identity):
                return label
        return f"Missing design: {identity}"

    def _variant_plate_choices(self, config_name: str) -> tuple[list[str], dict[str, tuple[str, str, str]]]:
        mapping = {self._vehicle_plate_label(): (plate_generator.PLATE_MODE_GENERAL, "", "")}
        mapping.update(self._plate_design_choices())
        return list(mapping), mapping

    def _binding_for_plate_choice(self, choice: tuple[str, str, str]) -> dict[str, object]:
        mode, identity, _ = choice
        binding = plate_generator.normalized_plate_binding({"mode": mode}, variant=True)
        if mode == plate_generator.PLATE_MODE_SET:
            record = plate_generator.plate_set_by_id(identity)
            binding["setId"] = identity
            if record is not None:
                binding["config"] = plate_generator.normalized_plate_config(record.get("config"))
        elif mode == plate_generator.PLATE_MODE_NATIVE:
            binding["partId"] = identity
        return binding

    def _set_variant_build_label(self, config_name: str, label: str) -> None:
        mode = next((key for key, value in BUILD_LABELS.items() if value == label), core.BUILD_OFF)
        variants = self.conversion.setdefault("variants", {})
        settings = variants.setdefault(config_name, {})
        if isinstance(settings, dict):
            core.set_variant_build_mode(settings, mode)
        self._refresh_variants()
        self._schedule_parts_refresh(reset_view=True)
        self._refresh_delta_label()
        self._update_detail()

    def _set_variant_plate_choice(self, config_name: str, choice: tuple[str, str, str]) -> None:
        if choice[0] == "new":
            self._new_plate_set(config_name)
            return
        settings = self.conversion.setdefault("variants", {}).setdefault(config_name, {})
        if isinstance(settings, dict):
            settings["plate"] = self._binding_for_plate_choice(choice)
        self._refresh_variants()
        self._update_detail()

    def _new_plate_set(self, variant_name: str | None = None) -> None:
        name = simpledialog.askstring("New plate design", "Name:", parent=self)
        if not name or not name.strip():
            self._refresh_plate_choices()
            return
        set_id = plate_generator.unique_plate_set_id(name)
        plate_generator.save_plate_set({"id": set_id, "name": name.strip(), "config": plate_generator.default_plate_config()})
        choice = (plate_generator.PLATE_MODE_SET, set_id, "")
        if variant_name is None:
            self.conversion["plate"] = self._binding_for_plate_choice(choice)
        else:
            self._set_variant_plate_choice(variant_name, choice)
        self._plate_settings_applied()
        self._open_plate_editor(None, set_id=set_id)

    def _open_plate_library(self) -> None:
        if self.plate_library_modal is not None and self.plate_library_modal.winfo_exists():
            self.plate_library_modal.lift()
            return
        self.plate_library_modal = PlateLibraryDialog(self)

    def _open_plate_editor(self, variant_name: str | None, *, set_id: str | None = None) -> None:
        if self.plate_editor_modal is not None and self.plate_editor_modal.winfo_exists():
            self.plate_editor_modal.lift()
            return
        if set_id is None:
            binding = (
                plate_generator.effective_plate_binding(self.conversion, variant_name)
                if variant_name is not None
                else plate_generator.normalized_plate_binding(self.conversion.get("plate"))
            )
            if binding["mode"] != plate_generator.PLATE_MODE_SET:
                return
            set_id = str(binding.get("setId") or "")
        if plate_generator.plate_set_by_id(set_id) is None:
            self._show_error("Missing plate design", f"Plate design '{set_id}' was deleted. Its saved snapshot remains available for export.")
            return
        self.plate_editor_modal = PlateEditorDialog(self, set_id=set_id)

    def _plate_settings_applied(self) -> None:
        # 2026-10-28: Library edits retain the same set ID in conversion, but
        # change the rendered plate. Force resolution of the live library value.
        self.mesh_scene_hash = None
        self._plate_preview_revision = getattr(self, "_plate_preview_revision", 0) + 1
        self._sync_plate_to_ui()
        self._refresh_variants()
        if self.plate_library_modal is not None and self.plate_library_modal.winfo_exists():
            self.plate_library_modal.refresh()
        self._update_detail()
        self.status_var.set(f"Licence plate settings updated ({plate_generator.plate_summary_label(self.conversion)})")
