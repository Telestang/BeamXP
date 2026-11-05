"""2026-11-01: Pick the exhaust from its table row or visible preview mesh."""
from tkinter import ttk

from beamxp.exhaust.settings import normalized, reference


class ExhaustWorkflowMixin:
    def _build_exhaust_controls(self, parent):
        frame = ttk.Frame(parent)
        frame.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        frame.columnconfigure(1, weight=1)
        ttk.Checkbutton(frame, text="Reroute exhaust (experimental)",
                        variable=self.exhaust_enabled_var, command=self._exhaust_changed).grid(row=0, column=0)
        ttk.Label(frame, textvariable=self.exhaust_mesh_var).grid(row=0, column=1, sticky="w", padx=(8, 8))
        self.exhaust_change_button = ttk.Button(frame, text="Change", command=self._start_exhaust_pick, state="disabled")
        self.exhaust_change_button.grid(row=0, column=2, sticky="e")
        ttk.Label(parent, textvariable=self.exhaust_status_var, wraplength=650).grid(
            row=9, column=0, columnspan=3, sticky="w")
        self._exhaust_picking = False
        self._exhaust_escape_binding = None

    def _finish_exhaust_pick(self):
        self._exhaust_picking = False
        if binding := getattr(self, '_exhaust_escape_binding', None):
            self.unbind('<Escape>', binding)
            self._exhaust_escape_binding = None

    def _refresh_exhaust_selection(self):
        setting = normalized(self.conversion.get('exhaustReroute'))
        mesh = setting['mesh']
        self.exhaust_mesh_var.set(self._part_display_label(mesh) if mesh else 'No mesh selected')
        self.exhaust_change_button.configure(state='normal' if setting['enabled'] and mesh else 'disabled')

    def _sync_exhaust_to_ui(self):
        self._finish_exhaust_pick()
        setting = normalized(self.conversion.get('exhaustReroute'))
        self.exhaust_enabled_var.set(setting['enabled'])
        self._refresh_exhaust_selection()
        self.exhaust_status_var.set('')

    def _exhaust_scene_ready(self, scene):
        self._refresh_exhaust_selection()
        if not getattr(self, '_exhaust_picking', False):
            self.exhaust_status_var.set(getattr(scene, 'texture_payload', {}).get('exhaust_status', ''))

    def _start_exhaust_pick(self):
        if self.context is None:
            self.exhaust_enabled_var.set(False)
            self.exhaust_status_var.set('Open a vehicle first')
            return
        self._finish_exhaust_pick()
        self._close_tree_combo_editor()
        self._clear_side_pair_pick_target()
        self._exhaust_picking = True
        self._exhaust_escape_binding = self.bind('<Escape>', self._cancel_exhaust_pick, add='+')
        self.exhaust_status_var.set('Click the exhaust mesh in the table or preview. Esc to cancel.')
        self.exhaust_change_button.configure(state='disabled')
        self.part_tree.focus_set()

    def _cancel_exhaust_pick(self, event=None):
        if not getattr(self, '_exhaust_picking', False):
            return None
        self._finish_exhaust_pick()
        self.exhaust_enabled_var.set(normalized(self.conversion.get('exhaustReroute'))['enabled'])
        self._refresh_exhaust_selection()
        self.exhaust_status_var.set('Exhaust selection cancelled')
        return 'break'

    def _pick_exhaust_mesh(self, mesh):
        if not getattr(self, '_exhaust_picking', False):
            return False
        # 2026-11-01: Table rows include meshes from other trims and remain
        # selectable while a preview is loading. Validate against inventory;
        # the shared exhaust planner reports inactive/unsupported selections.
        obj = self.context.objects.get(mesh)
        if obj is None or not obj.dae_path:
            self.exhaust_status_var.set('Choose an exhaust mesh in the table or preview. Esc to cancel.')
            return True
        self._finish_exhaust_pick()
        self.conversion['exhaustReroute'] = {'enabled': True, **reference(self.context, mesh)}
        self.exhaust_enabled_var.set(True)
        self._refresh_exhaust_selection()
        self.exhaust_status_var.set('Preparing exhaust preview…')
        self._schedule_mesh_scene(immediate=True)
        return True

    def _exhaust_changed(self):
        if self.exhaust_enabled_var.get():
            self._start_exhaust_pick()
            return
        self._finish_exhaust_pick()
        setting = normalized(self.conversion.get('exhaustReroute'))
        setting['enabled'] = False
        self.conversion['exhaustReroute'] = setting
        self._refresh_exhaust_selection()
        self.exhaust_status_var.set('')
        self._schedule_mesh_scene(immediate=True)
