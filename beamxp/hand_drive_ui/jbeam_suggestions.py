"""2026-11-15: Review and apply a checked next step without blocking Tk."""

import copy
import tkinter as tk
from concurrent.futures import CancelledError
from tkinter import ttk
from types import SimpleNamespace

from beamxp.conversion_preparation import snapshot_key
from beamxp.jbeam_suggestions import apply_changes

from .config_persistence import configuration_locked
from .shared import inactive_preview_selected, mode_label
from .workflow_tasks import Request, current


class JbeamSuggestionsMixin:
    def _jbeam_suggestions_key(self):
        return id(self.context), snapshot_key(self.context, self.conversion)[1], self._mesh_scene_config()

    def _close_jbeam_suggestions(self):
        request = getattr(self, '_workflow_requests', {}).pop('jbeam_suggestions_done', None)
        if request is not None:
            request.cancelled.set()
            if request.future is not None:
                request.future.cancel()
        state = getattr(self, '_jbeam_suggestions', None)
        self._jbeam_suggestions = None
        if state is not None:
            state.progress.stop()
            state.dialog.destroy()

    def _open_jbeam_suggestions(self):
        if self.context is None or configuration_locked(self) or self.worker_running:
            return
        if inactive_preview_selected(self) or self._mesh_scene_config() is None:
            self.status_var.set('Choose a fitted configuration to suggest JBeam fixes.')
            return
        state = getattr(self, '_jbeam_suggestions', None)
        if state is not None:
            state.dialog.lift()
            return
        self._commit_config_inputs()
        dialog = tk.Toplevel(self)
        dialog.title('Suggested JBeam fixes')
        dialog.transient(self)
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(2, weight=1)
        config = self._mesh_scene_config()
        label = self.preview_output_var.get() or config
        ttk.Label(dialog, text=f'{label}\nMirror and Move suggestions for immediate blockers. Apply, then recheck diagnostics.',
                  wraplength=680).grid(row=0, column=0, sticky='w', padx=12, pady=(12, 6))
        status = tk.StringVar(dialog, 'Waiting for JBeam analysis…')
        ttk.Label(dialog, textvariable=status, wraplength=680).grid(row=1, column=0, sticky='ew', padx=12, pady=6)
        table_frame = ttk.Frame(dialog)
        table_frame.grid(row=2, column=0, sticky='nsew', padx=12)
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        tree = ttk.Treeview(table_frame, columns=('current', 'proposed', 'delta'), height=7, selectmode='none')
        tree.heading('#0', text='Mesh')
        tree.column('#0', width=360)
        for column, heading in [('current', 'Current'), ('proposed', 'Suggested'), ('delta', 'ΔX (m)')]:
            tree.heading(column, text=heading)
            tree.column(column, width=105, stretch=False)
        tree.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(table_frame, orient='vertical', command=tree.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        tree.configure(yscrollcommand=scroll.set)
        ttk.Label(dialog, text='Checked on this configuration. Mesh settings also apply to other configurations using them.',
                  wraplength=680).grid(row=3, column=0, sticky='w', padx=12, pady=8)
        buttons = ttk.Frame(dialog)
        buttons.grid(row=4, column=0, sticky='ew', padx=12, pady=(0, 12))
        progress = ttk.Progressbar(buttons, mode='indeterminate', length=160)
        progress.pack(side='left')
        progress.start()
        ttk.Button(buttons, text='Cancel', command=self._close_jbeam_suggestions).pack(side='right')
        apply_button = ttk.Button(buttons, text='Apply changes', command=self._apply_jbeam_suggestions, state='disabled')
        apply_button.pack(side='right', padx=6)
        request = Request(self._jbeam_suggestions_key())
        self._jbeam_suggestions = SimpleNamespace(dialog=dialog, status=status, tree=tree, progress=progress,
                                                 apply=apply_button, request=request, result=None)
        if not hasattr(self, '_workflow_requests'):
            self._workflow_requests = {}
        self._workflow_requests['jbeam_suggestions_done'] = request
        dialog.protocol('WM_DELETE_WINDOW', self._close_jbeam_suggestions)
        dialog.bind('<Escape>', lambda _event: self._close_jbeam_suggestions())
        self._place_modal_on_app_monitor(dialog)
        dialog.grab_set()
        from beamxp.preview_process import service
        request.future = service(self).submit(
            self.context, {'kind': 'suggestions', 'conversion': copy.deepcopy(self.conversion), 'config': config},
            request.cancelled,
            on_progress=lambda message: self.worker_queue.put(('jbeam_suggestions_progress', (request, message))))
        request.future.add_done_callback(lambda future: self.worker_queue.put(('jbeam_suggestions_done', (request, future))))

    def _current_jbeam_suggestions(self, request):
        state = getattr(self, '_jbeam_suggestions', None)
        return (state if state is not None and state.request is request
                and current(self, 'jbeam_suggestions_done', request)
                and not getattr(self, '_closing', False) and request.key == self._jbeam_suggestions_key() else None)

    def _handle_jbeam_suggestions_progress(self, payload):
        request, message = payload
        if state := self._current_jbeam_suggestions(request):
            state.status.set(message)

    def _handle_jbeam_suggestions_done(self, payload):
        request, future = payload
        state = self._current_jbeam_suggestions(request)
        if state is None:
            stale = getattr(self, '_jbeam_suggestions', None)
            if stale is not None and stale.request is request:
                stale.progress.stop()
                stale.apply.configure(state='disabled')
                stale.status.set('The configuration changed. Close this window and request fresh suggestions.')
            return
        state.progress.stop()
        state.progress.pack_forget()
        try:
            result = future.result()
        except CancelledError:
            state.status.set('Analysis cancelled.')
            return
        except Exception as error:
            state.status.set(f'Could not check suggested transforms: {error}')
            return
        state.result = result
        message = result['message']
        if result.get('changes'):
            affected = result['affected']
            subject = (self._part_display_name(affected[0]) if len(affected) == 1
                       else f'{len(affected)} meshes')
            message = f'Addresses a blocker affecting {subject}.\n{len(result["remaining"])} visual-only mesh(es) remain after these changes.'
            if result.get('introduced'):
                message += f' This includes {len(result["introduced"])} newly reported mesh(es).'
            if result.get('partial'):
                message += ' The next blocker will still need attention.'
            for change in result['changes']:
                delta = change['translateOffset']
                state.tree.insert('', 'end', text=self._part_display_name(change['mesh']), values=(
                    mode_label(change['before']), mode_label(change['mode']), 'None' if delta is None else f'{delta:.6g}'))
            state.apply.configure(state='normal')
        state.status.set(message)

    def _apply_jbeam_suggestions(self):
        state = getattr(self, '_jbeam_suggestions', None)
        if state is None or not state.result or not state.result.get('changes') or configuration_locked(self):
            return
        if self._current_jbeam_suggestions(state.request) is None:
            state.apply.configure(state='disabled')
            state.status.set('The configuration changed. Close this window and request fresh suggestions.')
            return
        changes = state.result['changes']
        self.conversion = apply_changes(self.conversion, changes)
        self._close_jbeam_suggestions()
        self._refresh_part_transform_cells([change['mesh'] for change in changes])
        self._schedule_mesh_scene(immediate=True)
        self._schedule_config_autosave()
        self.status_var.set(f'Applied {len(changes)} suggested transform(s); updating diagnostics…')
