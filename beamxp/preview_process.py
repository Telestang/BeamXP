"""2026-11-15: Keep focused geometry/JBeam work out of Tk's interpreter."""

import copy
import uuid
import weakref
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace

from beamxp.preparation_process import ProcessPreparation


def pack_scene(scene, token):
    base = getattr(scene, 'incremental_base', lambda: None)()
    base_token = getattr(base, '_preview_process_token', None)
    scene._preview_process_token = token
    result = copy.copy(scene)
    # 2026-11-15: Weak references name objects in this interpreter. Carry an
    # incarnation-qualified token instead, so cancelled/restarted workers can
    # never supply incremental GPU updates against an unrelated parent scene.
    for name in ('_assembly_cache', 'incremental_base'):
        result.__dict__.pop(name, None)
    return result, base_token


def unpack_scene(result, previous, context_id):
    scene, base_token = result
    if previous is not None and base_token == getattr(previous, '_preview_process_token', None) and base_token is not None:
        scene.incremental_base = weakref.ref(previous)
        from beamxp.preview_scene_cache import ARRAY_FIELDS
        for name in ARRAY_FIELDS:
            if name not in scene.incremental_ranges:
                setattr(scene, name, getattr(previous, name))
        scene.triangles = previous.triangles
    else:
        scene.__dict__.pop('incremental_ranges', None)
        scene.__dict__.pop('incremental_meshes', None)
    if getattr(scene, 'preview_identity', None) is not None:
        scene.preview_identity = (context_id, *scene.preview_identity[1:])
    return scene


def prepare_preview(context, request, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise CancelledError()

    check()
    if request['kind'] == 'suggestions':
        from beamxp import hand_drive_core as core
        from beamxp.jbeam_suggestions import recommend
        return recommend(core, context, request['conversion'], request['config'], check, progress)
    if request['kind'] == 'structure':
        from beamxp import hand_drive_core as core
        from beamxp.jbeam_preview import prepare
        model = prepare(core, context, request['conversion'], request['config'], check, scene=request['scene'])
        if model is not None:
            model.drawing()
            model.drawing(original=True)
        check()
        return model
    from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
    from beamxp.preview_scene_cache import SceneAssemblyCache
    from beamxp.preview_source_cache import adopt_placements, capture_placements
    adopt_placements(context, request.get('source_placements'))
    if not hasattr(context, '_focused_scene_assembler'):
        context._focused_scene_assembler = SceneAssemblyCache()
        context._focused_scene_incarnation = uuid.uuid4().hex
        context._focused_scene_sequence = 0

    def packed(scene):
        check()
        context._focused_scene_sequence += 1
        result = pack_scene(scene, (context._focused_scene_incarnation, context._focused_scene_sequence))
        # 2026-11-15: The UI owns a transported copy, so keep the child's
        # previous scene alive until its successor has been tokenized.
        context._focused_previous_scene = scene
        return result

    previous = request.get('previous')
    if request.get('visual_only'):
        options = {'provisional': previous[1]} if previous is not None else {'source_only': True}
        scene = BuildAndPreviewMixin._mesh_scene_worker(
            context, request['conversion'], request['config'], request['extra_meshes'], request['trigger_actions'],
            None, cancelled, request['inactive'], context._focused_scene_assembler, **options,
        )
        scene._source_placements = capture_placements(context)
        return packed(scene)
    def build(**options):
        return BuildAndPreviewMixin._mesh_scene_worker(
            context, request['conversion'], request['config'], request['extra_meshes'], request['trigger_actions'],
            progress, cancelled, request['inactive'], context._focused_scene_assembler, **options)

    if request.get('publish_texture_layout'):
        from beamxp import hand_drive_core as core
        from beamxp.preview_refinement import prepare_scene

        published = None

        def publish(scene):
            nonlocal published
            published = scene
            progress(('texture_layout', packed(scene)))

        scene = prepare_scene(core, context, request['conversion'], request['config'], build, publish, check,
                              inactive=request['inactive'])
        if published is not None and scene is published:
            # 2026-11-24: Confirmation needs no second transfer of vertex buffers.
            return ('validated_layout', scene._preview_process_token,
                    {k: v for k, v in scene.texture_payload.items() if k.startswith('exhaust_')})
    else:
        scene = build()
    return packed(scene)


class PreviewProcess:
    """2026-11-15: One background owner serializes requests and process teardown."""

    def __init__(self, prepare=prepare_preview):
        self._process = ProcessPreparation(prepare)
        self._completion_process = ProcessPreparation(prepare)
        self._diagnostic_process = ProcessPreparation(prepare)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='beamxp-preview-process')
        self._diagnostics = ThreadPoolExecutor(max_workers=1, thread_name_prefix='beamxp-preview-jbeam')
        self._requests = {}
        self._lock = Lock()
        self._closing = False
        self.closed = Event()
        self._previous = None
        self._visual_previous = None
        self._complete_previous = None
        self._baseline = None
        self._source_placements = None

    def submit(self, context, request, cancelled, *, on_preview=None, on_progress=None, trigger_actions_ready=None):
        with self._lock:
            if self._closing:
                raise RuntimeError('Preview preparation is closing')

            diagnostic = request['kind'] in {'structure', 'suggestions'}

            def work():
                if cancelled.is_set():
                    raise CancelledError()
                if diagnostic:
                    return self._diagnostic_process(context, request, cancelled, on_progress or (lambda _: None))
                from beamxp.preview_edit import eligible
                baseline = self._baseline
                previous = baseline[1:] if baseline is not None and baseline[0] is context else None
                quick = (request['kind'] == 'scene' and on_preview is not None
                         and not request.get('pose_visible'))
                if quick:
                    # 2026-11-15: Keep the warm visual worker out of cancellable
                    # physical checks. Killing a stale plan must not throw away
                    # the source geometry needed by the user's next edit.
                    reuse = previous if trigger_actions_ready is None and eligible(previous, request) else None
                    result = self._process(context, {**request, 'previous': reuse, 'visual_only': True},
                                           cancelled, lambda _: None)
                    if cancelled.is_set():
                        raise CancelledError()
                    scene = unpack_scene(result, self._visual_previous, id(context))
                    self._source_placements = context, scene.__dict__.pop('_source_placements', None)
                    self._previous = self._visual_previous = scene
                    on_preview(scene)
                complete = quick or request.get('pose_visible')
                process = self._completion_process if complete else self._process
                completion = request
                if trigger_actions_ready is not None:
                    # 2026-11-24: Only completion needs the trigger table. A
                    # config switch or shutdown can cancel even if Tk is gone.
                    if on_progress is not None and not trigger_actions_ready.done():
                        on_progress('Resolving trigger placements')
                    while not trigger_actions_ready.done():
                        if cancelled.wait(.05):
                            raise CancelledError()
                    completion = {**completion, 'trigger_actions': trigger_actions_ready.result()}
                if (request['kind'] == 'scene' and self._source_placements is not None
                        and self._source_placements[0] is context):
                    completion = {**completion, 'source_placements': self._source_placements[1]}
                layout = None

                def progress(event):
                    nonlocal layout
                    if cancelled.is_set():
                        return
                    if isinstance(event, tuple) and event[0] == 'texture_layout':
                        layout = unpack_scene(event[1], self._complete_previous, id(context))
                        layout.texture_layout_preview = True
                        on_preview(layout)
                    elif on_progress is not None:
                        on_progress(event)

                if request['kind'] == 'scene' and on_preview is not None:
                    completion = {**completion, 'publish_texture_layout': True}
                    if on_progress is not None:
                        on_progress('Resolving mesh and texture dependencies for the selected build configurations')
                result = process(context, completion, cancelled, progress)
                if cancelled.is_set():
                    raise CancelledError()
                if request['kind'] == 'scene':
                    if result[0] == 'validated_layout':
                        if layout is None or layout._preview_process_token != result[1]:
                            raise RuntimeError('Missing texture preview layout')
                        layout.validated_exhaust = result[2]
                        result = layout
                    else:
                        previous_scene = layout if layout is not None else (
                            self._complete_previous if complete else self._visual_previous)
                        result = unpack_scene(result, previous_scene, id(context))
                    if complete:
                        self._complete_previous = result
                    else:
                        self._visual_previous = result
                    self._previous = result
                    baseline_request = request if trigger_actions_ready is None else {
                        **request, 'trigger_actions': completion['trigger_actions']}
                    self._baseline = context, baseline_request, result.texture_payload
                return result

            future = (self._diagnostics if diagnostic else self._executor).submit(work)
            self._requests[future] = cancelled

        def finished(completed):
            with self._lock:
                self._requests.pop(completed, None)
        future.add_done_callback(finished)
        return future

    def close(self):
        # 2026-11-15: Tk only signals cancellation. Joining/terminating child
        # processes happens on their owning thread, including vehicle switches.
        with self._lock:
            if self._closing:
                return
            self._closing = True
            pending = list(self._requests.items())
        for future, cancelled in pending:
            cancelled.set()
            future.cancel()

        diagnostic_cleanup = self._diagnostics.submit(self._diagnostic_process.close)
        self._diagnostics.shutdown(wait=False)

        def finish():
            try:
                try:
                    self._process.close()
                finally:
                    self._completion_process.close()
            finally:
                diagnostic_cleanup.result()
                self._previous = None
                self._visual_previous = self._complete_previous = None
                self._baseline = None
                self._source_placements = None
                self.closed.set()
        self._executor.submit(finish)
        self._executor.shutdown(wait=False)


def service(app):
    worker = getattr(app, '_focused_preview_process', None)
    if worker is None:
        app._focused_preview_process = worker = PreviewProcess()
    return worker


def close(app):
    worker = getattr(app, '_focused_preview_process', None)
    if worker is not None:
        app._focused_preview_process = None
        worker.close()
        closing = [p for p in getattr(app, '_closing_preview_processes', ()) if not p.closed.is_set()]
        app._closing_preview_processes = [*closing, worker]


def closed(app):
    return all(worker.closed.is_set() for worker in getattr(app, '_closing_preview_processes', ()))


def structure_request(conversion, config, scene):
    # 2026-11-15: Diagnostic scoping needs placed surfaces, not textures, GL
    # resources or weak references to a parent's geometry assembly cache.
    scope = SimpleNamespace(**{name: getattr(scene, name)
                              for name in ('groups', 'triangles', 'verts_stock', 'verts_converted')})
    return {'kind': 'structure', 'conversion': conversion, 'config': config, 'scene': scope}
