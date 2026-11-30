"""2026-11-10: Choose the steering reference from Build Settings."""

from tkinter import ttk

from beamxp import hand_drive_core as core

from .config_persistence import configuration_locked


class SteeringWorkflowMixin:
    def _build_steering_ref_controls(self, parent):
        ttk.Label(parent, text="Steering reference").grid(row=0, column=0, sticky="w")
        ttk.Label(parent, textvariable=self.steering_ref_var, width=16).grid(
            row=0, column=1, sticky="ew", padx=(6, 0))
        self.steering_ref_change_button = ttk.Button(
            parent, text="Change", width=7, command=self._start_steering_ref_pick, state="disabled")
        self.steering_ref_change_button.grid(row=0, column=2, sticky="e", padx=(6, 0))

    def _refresh_steering_ref_selection(self):
        if getattr(self, "_steering_ref_picking", False):
            self.steering_ref_var.set("Click a mesh in the preview or table. Esc to cancel.")
            return
        refs = core.selected_steering_refs(self.conversion) if self.context is not None else []
        self.steering_ref_var.set(
            ", ".join(self._part_display_label(mesh) for mesh in refs) if refs else "No mesh selected")

    def _finish_steering_ref_pick(self):
        self._steering_ref_picking = False
        if binding := getattr(self, "_steering_ref_escape_binding", None):
            self.unbind("<Escape>", binding)
            self._steering_ref_escape_binding = None
        self.steering_ref_change_button.configure(text="Change")

    def _start_steering_ref_pick(self):
        if configuration_locked(self):
            return
        if getattr(self, "_steering_ref_picking", False):
            self._cancel_steering_ref_pick()
            return
        if not self._vehicle_controls_enabled():
            return
        if getattr(self, "_exhaust_picking", False):
            self._cancel_exhaust_pick()
        self._close_tree_combo_editor()
        self._clear_side_pair_pick_target()
        self._steering_ref_picking = True
        self._steering_ref_escape_binding = self.bind("<Escape>", self._cancel_steering_ref_pick, add="+")
        self.steering_ref_change_button.configure(text="Cancel")
        self._refresh_steering_ref_selection()
        self.status_var.set("Steering reference: click a mesh in the preview or table. Esc to cancel.")
        self.part_tree.focus_set()

    def _cancel_steering_ref_pick(self, event=None):
        if not getattr(self, "_steering_ref_picking", False):
            return None
        self._finish_steering_ref_pick()
        self._refresh_steering_ref_selection()
        self.status_var.set("Steering reference selection cancelled")
        return "break"

    def _pick_steering_ref_mesh(self, mesh):
        if configuration_locked(self):
            return False
        if not getattr(self, "_steering_ref_picking", False):
            return False
        # 2026-11-10: Inventory validates table picks even before the preview
        # loads. Empty space and trigger boxes cannot replace a reference.
        obj = self.context.objects.get(mesh) if self.context is not None else None
        if obj is None or not obj.dae_path:
            self.status_var.set("Choose a mesh in the preview or table. Esc to cancel.")
            return True
        self._finish_steering_ref_pick()
        self._set_single_steering_ref(mesh)
        return True
