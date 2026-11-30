"""2026-11-01: Pick the exhaust from its table row or visible preview mesh."""
import tkinter as tk
from tkinter import ttk

from beamxp.exhaust.settings import entries, normalized, reference

from .config_persistence import configuration_locked


class ExhaustWorkflowMixin:
    def _build_exhaust_controls(self, parent):
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=5, sticky="ew", padx=(12, 0))
        frame.columnconfigure(1, weight=1)
        self.exhaust_enabled_check = ttk.Checkbutton(frame, text="Reroute pipes",
                        variable=self.exhaust_enabled_var, command=self._exhaust_changed)
        self.exhaust_enabled_check.grid(row=0, column=0)
        self.exhaust_change_button = ttk.Button(
            frame, textvariable=self.exhaust_mesh_var, width=14,
            command=self._edit_pipe_list, state="disabled")
        self.exhaust_change_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self._exhaust_picking = False
        self._exhaust_escape_binding = None

    def _finish_exhaust_pick(self):
        self._exhaust_picking = False
        if binding := getattr(self, '_exhaust_escape_binding', None):
            self.unbind('<Escape>', binding)
            self._exhaust_escape_binding = None

    def _refresh_exhaust_selection(self):
        setting = normalized(self.conversion.get('exhaustReroute'))
        count = len(entries(setting))
        self.exhaust_mesh_var.set(f'{count} pipe(s)…' if count else 'Select pipes…')
        enabled = self.context is not None and not configuration_locked(self)
        self.exhaust_change_button.configure(state='normal' if enabled else 'disabled')

    def _sync_exhaust_to_ui(self):
        self._finish_exhaust_pick()
        dialog = getattr(self, '_pipe_list_dialog', None)
        if dialog is not None:
            dialog.destroy()
            self._pipe_list_dialog = None
        setting = normalized(self.conversion.get('exhaustReroute'))
        self.exhaust_enabled_var.set(setting['enabled'])
        self._refresh_exhaust_selection()
        self.exhaust_status_var.set('')

    def _exhaust_scene_ready(self, scene):
        self._refresh_exhaust_selection()
        if not getattr(self, '_exhaust_picking', False):
            self.exhaust_status_var.set(getattr(scene, 'texture_payload', {}).get('exhaust_status', ''))

    def _start_exhaust_pick(self):
        if configuration_locked(self):
            return
        if self.context is None:
            self.exhaust_enabled_var.set(False)
            self.exhaust_status_var.set('Open a vehicle first')
            return
        self._finish_exhaust_pick()
        self._close_tree_combo_editor()
        if getattr(self, '_steering_ref_picking', False):
            self._cancel_steering_ref_pick()
        self._clear_side_pair_pick_target()
        self._exhaust_picking = True
        self._exhaust_escape_binding = self.bind('<Escape>', self._cancel_exhaust_pick, add='+')
        self.exhaust_status_var.set('Click a pipe mesh in the table or preview to add it. Esc to cancel.')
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
        if configuration_locked(self):
            return False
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
        pipes = entries(self.conversion.get('exhaustReroute'))
        if not any(item['mesh'] == mesh for item in pipes):
            pipes.append(reference(self.context, mesh))
        self.conversion['exhaustReroute'] = {'enabled': True, 'pipes': pipes}
        self.exhaust_enabled_var.set(True)
        self._refresh_exhaust_selection()
        self.exhaust_status_var.set('Preparing pipe geometry and JBeam…')
        self._schedule_mesh_scene(immediate=True)
        return True

    def _exhaust_changed(self):
        if configuration_locked(self):
            return
        setting = normalized(self.conversion.get('exhaustReroute'))
        if self.exhaust_enabled_var.get() and not entries(setting):
            self._start_exhaust_pick()
            return
        self._finish_exhaust_pick()
        setting['enabled'] = bool(self.exhaust_enabled_var.get())
        self.conversion['exhaustReroute'] = setting
        self._refresh_exhaust_selection()
        self.exhaust_status_var.set('')
        self._schedule_mesh_scene(immediate=True)

    def _edit_pipe_list(self):
        if configuration_locked(self) or self.context is None:
            return
        current = getattr(self, '_pipe_list_dialog', None)
        if current is not None and current.winfo_exists():
            current.lift()
            return
        dialog = tk.Toplevel(self)
        self._pipe_list_dialog = dialog
        dialog.title('Pipe rerouting')
        dialog.transient(self)
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(1, weight=1)
        ttk.Label(dialog, text='Select the pipes to reroute. Attachments and connected transforms determine their ends.',
                  wraplength=480).grid(row=0, column=0, padx=12, pady=12, sticky='w')
        listing = tk.Listbox(dialog, width=65, height=8, selectmode='extended', exportselection=False)
        listing.grid(row=1, column=0, sticky='nsew', padx=12)
        pipes = entries(self.conversion.get('exhaustReroute'))
        for item in pipes:
            listing.insert('end', self._part_display_label(item['mesh']))
        buttons = ttk.Frame(dialog)
        buttons.grid(row=2, column=0, padx=12, pady=12, sticky='ew')

        def close():
            self._pipe_list_dialog = None
            dialog.destroy()

        def add():
            close()
            self._start_exhaust_pick()

        def remove():
            if configuration_locked(self):
                return
            for index in reversed(listing.curselection()):
                pipes.pop(index)
                listing.delete(index)
            setting = normalized(self.conversion.get('exhaustReroute'))
            self.conversion['exhaustReroute'] = {'enabled': setting['enabled'] and bool(pipes), 'pipes': list(pipes)}
            self.exhaust_enabled_var.set(self.conversion['exhaustReroute']['enabled'])
            self._refresh_exhaust_selection()
            self._schedule_mesh_scene(immediate=True)

        ttk.Button(buttons, text='Add from table / preview', command=add).pack(side='left')
        ttk.Button(buttons, text='Remove selected', command=remove).pack(side='left', padx=6)
        ttk.Button(buttons, text='Close', command=close).pack(side='right')
        dialog.protocol('WM_DELETE_WINDOW', close)
        dialog.grab_set()
