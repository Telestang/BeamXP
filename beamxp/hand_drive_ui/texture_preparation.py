"""2026-10-26: Warm textures after scene upload, independently of Tk rendering."""

from beamxp.corrected_preview import prepare_textured_scene
from beamxp.preview_texture_edits import pending_meshes, pending_recipe_meshes
from beamxp.texture_preparation import LatestTexturePreparation


def correction_status(result, *, checking_jbeam=False):
    status = result.get('correction_status', 'Preparing textures')
    if checking_jbeam:
        status += ' · Checking JBeam'
    if result.get('warnings'):
        status += ' · Some game-driven effects unavailable'
    return status


def _source_identity(scene):
    identity = getattr(scene, 'texture_work_identity', None)
    return getattr(scene, 'source_material_identity', None) or (identity[0] if identity else None)


def _racing_matches(scene, result):
    return (getattr(scene, 'source_material_pending', None) is not None
            and getattr(scene, 'preview_snapshot', None) == result['snapshot']
            and getattr(scene, 'texture_sources', ()) == result['texture_sources']
            and _source_identity(scene) == result['source_material_identity'])


class TexturePreparationMixin:
    def _begin_preview_update(self, snapshot):
        if self.worker_running:
            return
        identity = (id(self.context), snapshot)
        previous = getattr(self, "_preview_update_key", None)
        if previous == identity:
            return
        self._preview_racing_materials = None
        same_context = previous is not None and previous[0] == identity[0]
        if not same_context:
            self._preview_source_materials = None
        self._suspended_texture_preparation = None
        viewer = getattr(self, 'viewer', None)
        scene = getattr(viewer, 'scene', None)
        self._previous_texture_geometry = getattr(scene, 'texture_geometry_edit_key', None) if same_context else None
        self._preview_source_pose_meshes = (getattr(scene, 'pose_source_texture_meshes', frozenset())
                                            if same_context and getattr(scene, 'preview_snapshot', None) == snapshot else frozenset())
        if same_context and (grey := getattr(viewer, 'set_texture_correction_pending', None)):
            pending = getattr(self, '_preview_pending_meshes', ())
            if getattr(viewer, '_texture_uploading', False) is True:
                # 2026-11-15: CPU completion can precede the last GPU chunk.
                # Keep that edit hidden when another edit starts mid-upload.
                uploading = viewer.renderer.textures.pending_meshes
                pending = None if pending is None or uploading is None else frozenset(pending) | uploading
            self._preview_pending_meshes = pending_recipe_meshes(previous[1], snapshot, pending,
                glyph_free=getattr(getattr(viewer, 'scene', None), 'texture_glyph_free_meshes', ()))
            # 2026-11-19: Resident pose edits retain matching UVs and maps.
            # Dependent jobs can mark their own meshes when resolved; the
            # immediate placement needs no grey placeholder.
            source_meshes = self._preview_source_pose_meshes
            if source_meshes and getattr(viewer, '_texture_materials', ()):
                if self._preview_pending_meshes is None:
                    self._preview_pending_meshes = frozenset(row['mesh'] for row in scene.texture_payload['instances'])
                self._preview_pending_meshes -= source_meshes
            if (getattr(scene, 'preview_snapshot', None) == snapshot
                    and self._preview_pending_meshes is not None):
                self._preview_pending_meshes -= (set(getattr(scene, 'immediate_pose_meshes', ()))
                                                - set(getattr(scene, 'pose_raw_meshes', ())) - set(pending or ()))
            if self._preview_pending_meshes != pending:
                grey(self._preview_pending_meshes)
        # 2026-11-08: Detach stale presentation immediately, but wait for the
        # resolved scene's texture inputs before cancelling useful work. A
        # placement edit can finish the same corrections and reuse them.
        self._texture_preparation_key = None
        self.texture_preparation_result = None
        self._preview_update_key = identity
        self._preview_geometry_pending = True
        self._set_texture_activity(True)
        if (viewer := getattr(self, "viewer", None)) is not None and hasattr(viewer, "set_texture_pending"):
            viewer.on_texture_activity = self._set_texture_activity
            viewer.set_texture_pending(previous is None or bool(getattr(self, '_preview_pending_meshes', None))
                                       or getattr(self, '_preview_pending_meshes', None) is None)

    def _show_texture_transition(self, scene, *, partial=False):
        viewer = self.viewer
        ready = getattr(scene, 'prepared_texture_result', None)
        if ready is None:
            # 2026-11-19: First-paint geometry has source UVs; old corrected
            # maps from another config must not be drawn over those vertices.
            self._preview_pending_meshes = None if getattr(scene, 'source_preview', False) else pending_meshes(
                getattr(viewer, 'scene', None), scene, getattr(self, '_preview_pending_meshes', ()))
            if self._preview_pending_meshes is not None:
                self._preview_pending_meshes -= (getattr(self, '_preview_source_pose_meshes', frozenset())
                                                 - set(getattr(scene, 'corrected_geometry_meshes', ())))
            scene.pending_texture_meshes = self._preview_pending_meshes
            if grey := getattr(viewer, 'set_texture_correction_pending', None):
                grey(self._preview_pending_meshes)
        viewer.show_scene(scene, reset_view=False, apply_filters=False, apply_materials=False)
        if ready is not None and partial:
            # 2026-11-15: A cached visual update can precede slower physical
            # checks. Rebind now instead of leaving its new buffers untextured.
            self._preview_pending_meshes = frozenset()
            viewer.set_texture_materials(ready['render_materials'])
        elif ready is None and (materials := getattr(scene, 'retained_texture_materials', None)) is not None:
            # 2026-11-15: These maps still match the retained UV/mesh pieces.
            # Rebind after upload_scene replaces the draw buffers, keeping GPU
            # residency and the selective grey mask until final uploads finish.
            viewer.set_texture_materials(materials, pending=True)
        elif ready is None and getattr(scene, 'source_material_pending', None) is not None:
            self._bind_source_preview(scene)

    def _bind_source_preview(self, scene, originals=None):
        identity = _source_identity(scene)
        source = getattr(self, '_preview_source_materials', None)
        racing = getattr(self, '_preview_racing_materials', None)
        if originals is None and source and source[0] == identity:
            originals = source[1]
        if racing and not _racing_matches(scene, racing):
            racing = None
        if originals is None and racing is None:
            return
        if originals is None:
            materials = racing['render_materials']
            pending = getattr(scene, 'pending_texture_meshes', None)
            if pending is not None and racing.get('resident_materials'):
                materials = (*materials, *racing['resident_materials'])
            else:
                pending = scene.source_material_pending | {scene.alias_to_mesh.get(s.mesh, s.mesh) for s in scene.surfaces}
        else:
            materials = originals
            pending = scene.source_material_pending - getattr(self, '_preview_source_pose_meshes', frozenset())
            if racing:
                corrected = (m for m in racing['render_materials'] if 'uncorrected_key' in m)
                materials = (*corrected, *originals)
        if racing:
            pending = pending - racing['racing_meshes']
        self._preview_pending_meshes = scene.pending_texture_meshes = frozenset(pending)
        self.viewer.set_texture_correction_pending(scene.pending_texture_meshes)
        self.viewer.set_texture_materials(materials, pending=True)

    def _schedule_texture_preparation(self, scene):
        sources = getattr(scene, "texture_sources", ())
        if not sources or self.context is None:
            self._cancel_texture_preparation()
            return
        if self.worker_running:
            return
        identity = (id(self.context), sources, id(scene))
        current = getattr(self, "_texture_preparation_key", None)
        if current is not None and current[:3] == identity:
            return
        ready = getattr(scene, "prepared_texture_result", None)
        if ready is None and getattr(self, "_texture_preparer", None) is None:
            self._texture_preparer = LatestTexturePreparation(
                lambda key, result, error: self.worker_queue.put(
                    ("texture_preparation_done", (key, result, error))),
                prepare=prepare_textured_scene,
                # 2026-11-15: Only edited meshes wait; retain completed materials
                # on their neighbours rather than publishing partial results.
                progressive=False,
                racing_preview=True,
                correction_progress=True,
            )
        # 2026-10-26: A queued completion from a cancelled request must not
        # replace a newer attempt, even when both resolve the same sources.
        self._texture_preparation_generation = getattr(self, "_texture_preparation_generation", 0) + 1
        key = (*identity, self._texture_preparation_generation)
        self._texture_preparation_key = key
        self.texture_preparation_result = None
        source_materials = getattr(scene, 'source_material_identity', None)
        self._preview_geometry_pending = source_materials is not None
        viewer = getattr(self, "viewer", None)
        if viewer is not None and hasattr(viewer, "set_texture_pending"):
            viewer.on_texture_activity = self._set_texture_activity
            viewer.set_texture_pending(True)
        else:
            self._set_texture_activity(True)
        if ready is not None:
            # 2026-10-27: Geometry edits already reused textures on the scene
            # worker. Complete this generation without starting texture work.
            # 2026-11-19: Consume the worker handoff once. A foreground pause
            # retains the UI result; actual invalidation still rechecks validity.
            del scene.prepared_texture_result
            self._handle_texture_preparation_done((key, ready, None))
        elif source_materials is None and getattr(scene, 'texture_payload', {}).get('texture_correction_pending'):
            # 2026-11-18: Incomplete physical inputs are not a texture job.
            # Keep resident maps until the complete geometry revision arrives.
            return
        elif (source_materials is not None and (source := getattr(self, '_preview_source_materials', None))
              and source[0] == source_materials):
            # 2026-11-24: A source-only handoff during an edit already bound
            # these materials in _show_texture_transition. Leave corrections running.
            return
        else:
            if viewer is not None:
                if grey := getattr(viewer, "set_texture_correction_pending", None):
                    grey(getattr(scene, 'pending_texture_meshes', None))
                status = {}
                geometry = getattr(scene, 'texture_geometry_edit_key', None)
                if geometry is not None and geometry == getattr(self, '_previous_texture_geometry', None):
                    status['correction_status'] = 'Checking mesh geometry'
                if getattr(scene, 'plate_edit', None):
                    viewer.set_correction_status("Updating licence plates")
                else:
                    viewer.set_correction_status("Loading source textures" if source_materials is not None else
                                                 correction_status(status, checking_jbeam=getattr(scene, 'texture_layout_preview', False)))
            reuse = getattr(scene, "texture_work_identity", None)
            self._texture_preparer.submit(
                key, self.context, scene, reuse_key=reuse,
                source_key=source_materials if source_materials is not None else (reuse[0] if reuse else None),
            )

    def _cancel_texture_preparation(self, *, cancel_work=True):
        if cancel_work:
            self._pending_plate_edit = self._plate_edit_key = None
            self._suspended_texture_preparation = None
            self._preview_source_materials = None
            self._preview_racing_materials = None
        elif getattr(self, '_suspended_texture_preparation', None) is None:
            preview = getattr(self, '_preview_update_key', None)
            scene = getattr(getattr(self, 'viewer', None), 'scene', None)
            if (scene is not None and isinstance(preview, tuple) and len(preview) == 2
                    and preview[0] == id(self.context)):
                # 2026-11-19: Foreground builds suspend presentation, not its
                # validity. Keep one exact view so completion need not rediscover
                # finished textures or resubmit an identical running request.
                self._suspended_texture_preparation = {
                    'context': self.context, 'scene': scene, 'snapshot': preview[1], 'completion': None,
                    'state': {name: getattr(self, name, None) for name in (
                        '_preview_update_key', '_preview_geometry_pending', '_preview_pending_meshes',
                        '_texture_preparation_key', 'texture_preparation_result')},
                }
        self._preview_update_key = None
        self._preview_geometry_pending = False
        self._preview_pending_meshes = frozenset()
        # 2026-11-07: Build detaches presentation but lets identical shared
        # correction jobs finish, so the exporter can join their cache lock.
        if cancel_work and getattr(self, "_texture_preparer", None) is not None:
            self._texture_preparer.cancel()
        self._texture_preparation_key = None
        self.texture_preparation_result = None
        viewer = getattr(self, "viewer", None)
        if viewer is not None and hasattr(viewer, "set_texture_pending"):
            viewer.set_texture_pending(False)
        self._set_texture_activity(False)

    def _resume_texture_preparation(self):
        suspended = getattr(self, '_suspended_texture_preparation', None)
        self._suspended_texture_preparation = None
        if (suspended is None or suspended['context'] is not self.context
                or suspended['scene'] is not getattr(getattr(self, 'viewer', None), 'scene', None)
                or suspended['snapshot'] != self._mesh_scene_snapshot()):
            return
        for name, value in suspended['state'].items():
            setattr(self, name, value)
        if suspended['completion'] is not None:
            self._handle_texture_preparation_done(suspended['completion'])
        elif self._texture_preparation_key is not None and self.texture_preparation_result is None:
            # 2026-11-19: The original callback still owns this request. Resume
            # its indicator without decoding, correcting or uploading again.
            self.viewer.set_texture_pending(True)
            self._set_texture_activity(True)

    def _set_texture_activity(self, active):
        # 2026-11-08: Background previews never map or animate the foreground
        # loading bar: its grid row changes the preview's available height.
        self._texture_progress_running = bool(
            not getattr(self, "worker_running", False)
            and (active or getattr(self, "_preview_geometry_pending", False)))

    def _handle_texture_preparation_done(self, payload):
        key, result, error = payload
        suspended = getattr(self, '_suspended_texture_preparation', None)
        if (suspended is not None and suspended['context'] is self.context
                and key == suspended['state']['_texture_preparation_key']):
            if not result or not (result.get('progress_only') or result.get('pending')):
                # 2026-11-19: Shared work may finish during export. Keep its
                # result for the same view instead of dropping and rerunning it.
                suspended['completion'] = payload
            return
        if key[0] != id(self.context):
            return
        viewer = getattr(self, "viewer", None)
        if result and 'racing_meshes' in result:
            scene = getattr(viewer, 'scene', None)
            update = getattr(self, '_preview_update_key', None)
            if (not update or update[1] != result['snapshot'] or not _racing_matches(scene, result)
                    or not getattr(self, '_texture_preparation_key', None) or getattr(self, 'texture_preparation_result', None)
                    or self.worker_running):
                return
            previous = getattr(self, '_preview_racing_materials', None)
            if previous and _racing_matches(scene, previous) and result['racing_meshes'] <= previous['racing_meshes']:
                return
            # 2026-11-24: A selective edit may already show the rest of the
            # vehicle. Keep its valid resident bindings behind the reviewed ones.
            resident = ()
            if getattr(scene, 'pending_texture_meshes', None) is not None:
                resident = (previous.get('resident_materials', ()) if previous and _racing_matches(scene, previous)
                            else getattr(viewer, '_texture_materials', ()))
            self._preview_racing_materials = {**result, 'resident_materials': resident}
            self._bind_source_preview(scene)
            return
        if key != getattr(self, "_texture_preparation_key", None):
            # 2026-11-24: The edit can land between source decoding and the
            # next layout submission. Its authored surfaces can adopt those maps.
            scene = getattr(viewer, 'scene', None)
            update = getattr(self, '_preview_update_key', None)
            if (not update or getattr(scene, 'preview_snapshot', None) != update[1] or error or not result
                    or 'source_material_pending' not in result or getattr(scene, 'source_material_pending', None) is None
                    or getattr(scene, 'corrected_geometry_meshes', ()) or getattr(self, 'texture_preparation_result', None)
                    or getattr(self, 'worker_running', False) or result['source_material_identity'] != _source_identity(scene)):
                return
            result = {**result, 'source_material_pending': scene.source_material_pending}
        # 2026-12-01: Progress from the current job only updates text. Partial
        # material results must not disturb resident GPU maps or the grey mask.
        if result and (result.get("progress_only") or result.get("pending")):
            if result.get('progress_only') and (event := result.get('correction_progress')) and viewer is not None:
                from beamxp.build_progress import progress_detail, work_counts

                message = progress_detail(event, *work_counts(event))
                jobs = result.get('correction_jobs', 1)
                if jobs > 1:
                    message = f"Mesh file {result['correction_job'] + 1}/{jobs} · {message}"
                viewer.set_correction_status(message)
            return
        if result and 'source_material_pending' in result:
            self._preview_pending_meshes = result['source_material_pending'] - getattr(self, '_preview_source_pose_meshes', frozenset())
            if not result.get('errors'):
                self._preview_source_materials = result['source_material_identity'], result['render_materials']
            if viewer is not None:
                scene = getattr(viewer, 'scene', None)
                racing = getattr(self, '_preview_racing_materials', None)
                if racing and _racing_matches(scene, racing):
                    self._bind_source_preview(scene, result['render_materials'])
                else:
                    viewer.set_texture_correction_pending(self._preview_pending_meshes)
                    viewer.set_texture_materials(result['render_materials'], pending=True)
                viewer.set_correction_status("Source textures shown · Preparing corrections")
            return
        completed = (result or {}).get('scene')
        current = getattr(viewer, 'scene', None)
        if result and result.get('plate_edit'):
            if current is None or self._preview_update_key != (id(self.context), completed.preview_snapshot):
                return
            # 2026-11-25: Only material descriptors changed. Keep the scene
            # object, camera and uploaded vertex/index buffers on the renderer.
            for name in ('texture_payload', 'preview_snapshot', 'texture_work_identity', 'texture_geometry_edit_key'):
                setattr(current, name, getattr(completed, name, None))
            result = {**result, 'scene': current}
            completed = current
        if (completed is not None and getattr(current, 'immediate_pose_complete', False)
                and getattr(completed, 'preview_snapshot', None) != current.preview_snapshot):
            # 2026-11-19: A trigger edit can finish while unchanged texture
            # work runs. Rebase that edit onto its completed geometry instead
            # of restoring the old boxes or restarting pixel preparation.
            from beamxp import hand_drive_core as core
            from beamxp.preview_pose import transform_scene

            updated = transform_scene(core, self.context, completed, current.preview_snapshot)
            if updated is None:
                # 2026-11-19: A newly corrected Follow host needs its resolver.
                self.mesh_scene_hash = None
                self._schedule_mesh_scene(immediate=True)
                return
            updated.texture_payload.pop('physical_preparation_pending', None)
            result = {**result, 'scene': updated}
        if viewer is not None and hasattr(viewer, "set_correction_status"):
            viewer.set_correction_status("Correction failed: " + error if error else
                                         correction_status(result or {}, checking_jbeam=(
                                             getattr(self, '_texture_layout_seq', None) is not None
                                             and self._texture_layout_seq == self.mesh_scene_seq
                                             and self.mesh_scene_running)))
        # 2026-11-08: The viewer keeps pending grey presentation through GPU
        # uploads; stale completions cannot replace the current scene.
        self.texture_preparation_result = result
        if result and not error:
            self._preview_racing_materials = None
            self._preview_pending_meshes = frozenset()
            if not result.get('errors') and result.get('render_materials'):
                # 2026-11-24: A warm corrected layout can beat its source-only
                # handoff. Keep its source descriptors for a later raw pose.
                source = _source_identity(result.get('scene') or current)
                if isinstance(source, tuple):
                    self._preview_source_materials = source, tuple(
                        m for m in result['render_materials'] if 'uncorrected_key' not in m)
        if result and result.get("scene") is not None and viewer is not None and not result.get('plate_edit'):
            viewer.show_scene(result["scene"], reset_view=False, apply_filters=False, apply_materials=False)
            self._refresh_preview_dependent_part_cells()
            self._refresh_viewer(reset=False)
        if (result and (viewer := getattr(self, "viewer", None)) is not None
                and (apply_materials := getattr(viewer, "set_texture_materials", None))):
            apply_materials(result.get("render_materials", ()), pending=result.get("pending", False))
        if error:
            import sys

            print(f"[BeamXP textures] preparation failed: {error}", file=sys.stderr)
            if key == getattr(self, '_plate_edit_key', None):
                self.mesh_scene_hash = getattr(current, 'preview_snapshot', None)
            self._texture_preparation_key = None
            if viewer is not None and hasattr(viewer, "set_texture_pending"):
                viewer.set_texture_pending(False)
            self._set_texture_activity(False)
        elif result and result["errors"]:
            import sys

            print(f"[BeamXP textures] {len(result['errors'])} texture(s) could not be prepared: "
                  + "; ".join(result["errors"][:3]), file=sys.stderr)
        if getattr(self, '_pending_plate_edit', None) and not self.mesh_scene_running:
            self._schedule_mesh_scene(immediate=True)
