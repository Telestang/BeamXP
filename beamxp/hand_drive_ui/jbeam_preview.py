"""2026-11-14: Refresh diagnostic JBeam independently of mesh and texture work."""

import json
from concurrent.futures import CancelledError

from beamxp import hand_drive_core as core
from beamxp.plates.settings import layout_snapshot

from .workflow_tasks import Request, current


class JbeamPreviewMixin:
    def _cancel_jbeam_preview(self):
        request = getattr(self, '_workflow_requests', {}).pop('jbeam_preview_done', None)
        if request is not None:
            request.cancelled.set()
            request.future.cancel()

    def _invalidate_jbeam_preview(self):
        viewer = getattr(self, 'viewer', None)
        if viewer is None or not getattr(viewer, 'show_structures', False):
            return
        snapshot = layout_snapshot(self._mesh_scene_snapshot())
        request = getattr(self, '_workflow_requests', {}).get('jbeam_preview_done')
        if request is not None and not request.cancelled.is_set() and request.key == (id(self.context), snapshot):
            return
        if getattr(viewer, '_structure_snapshot', None) != snapshot:
            self._cancel_jbeam_preview()
            viewer.set_structure_preview(None, 'Updating JBeam proposals…', state='working')

    def _schedule_jbeam_preview(self):
        if getattr(self, '_closing', False):
            return
        viewer = getattr(self, 'viewer', None)
        if viewer is None or not getattr(viewer, 'show_structures', False):
            self._cancel_jbeam_preview()
            return
        if self.context is None or not self.variant_detection_complete or getattr(self, 'model_load_busy', False):
            viewer.set_structure_preview(None, 'Waiting for vehicle analysis before preparing JBeam…', state='working')
            return
        snapshot = layout_snapshot(self._mesh_scene_snapshot())
        if getattr(viewer, '_structure_snapshot', None) == snapshot and viewer.renderer.structures.model is not None:
            return
        from .shared import inactive_preview_selected
        if inactive_preview_selected(self):
            viewer.set_structure_preview(None, 'Choose a fitted configuration to inspect its JBeam.')
            return
        if self.mesh_scene_running or layout_snapshot(self.mesh_scene_hash) != snapshot:
            viewer.set_structure_preview(None, 'Updating JBeam proposals…', state='working')
            return
        config = self._mesh_scene_config()
        conversion = json.loads(json.dumps(self.conversion, default=str))
        settings = conversion.setdefault('variants', {}).setdefault(config, {})
        core.set_variant_build_mode(settings, core.BUILD_CONVERTED)
        key = (id(self.context), snapshot)
        previous = getattr(self, '_workflow_requests', {}).get('jbeam_preview_done')
        if (previous is not None and previous.key == key and not previous.cancelled.is_set()
                and not previous.future.done()):
            return
        viewer.set_structure_preview(None, 'Updating JBeam proposals…', state='working')
        self._cancel_jbeam_preview()
        from beamxp.preview_process import service, structure_request
        if not hasattr(self, '_workflow_requests'):
            self._workflow_requests = {}
        request = self._workflow_requests['jbeam_preview_done'] = Request(key)
        request.future = service(self).submit(self.context, structure_request(conversion, config, viewer.scene), request.cancelled)
        request.future.add_done_callback(lambda future: self.worker_queue.put(('jbeam_preview_done', (request, future))))

    def _handle_jbeam_preview_done(self, payload):
        request, future = payload
        viewer = getattr(self, 'viewer', None)
        if (not current(self, 'jbeam_preview_done', request) or viewer is None
                or not getattr(viewer, 'show_structures', False)
                or request.key != (id(self.context), layout_snapshot(self._mesh_scene_snapshot()))):
            return
        try:
            model = future.result()
        except CancelledError:
            return
        except Exception as error:
            viewer.set_structure_preview(None, f'JBeam preview failed: {error}', state='failed')
            return
        viewer._structure_snapshot = request.key[1]
        viewer.set_structure_preview(model)
