"""2026-11-14: Lightweight GL drawing and hover inspection of JBeam proposals."""

import numpy as np


class StructureRenderer:
    def __init__(self, renderer):
        self.renderer = renderer
        self.model = None
        self.key = None
        self.buffers = []
        self.vaos = []
        self.drawing = None
        self.screen = None

    def release(self):
        for resource in [*self.vaos, *self.buffers]:
            resource.release()
        self.vaos, self.buffers = [], []
        self.key = None
        self.screen = None

    def set_model(self, model):
        if self.model is not model:
            self.release()
            self.model = model
            self.drawing = None

    def draw(self, mvp, width, height, selection, original, visible=None, show_proposals=False):
        if self.model is None:
            return
        key = frozenset(selection), original, None if visible is None else frozenset(visible), show_proposals
        renderer, ctx = self.renderer, self.renderer.ctx
        gl = renderer._moderngl
        if key != self.key:
            self.release()
            self.drawing = self.model.drawing(selection, original, visible, show_proposals=show_proposals)
            flags = np.asarray([bool(reason) for reason in self.drawing['point_reasons']], dtype=bool)
            self.draw_arrays = (self.drawing['lines'], self.drawing['points'][~flags], self.drawing['points'][flags])
            for values in self.draw_arrays:
                buffer = ctx.buffer(values.tobytes()) if values.size else ctx.buffer(reserve=24)
                self.buffers.append(buffer)
                self.vaos.append(ctx.vertex_array(renderer.line_prog, [(buffer, '3f 3f', 'in_pos', 'in_rgb')]))
            self.key = key
        renderer.line_prog['mvp'].write(mvp.T.copy().tobytes())
        ctx.disable(gl.DEPTH_TEST)
        line_width, point_size = ctx.line_width, ctx.point_size
        try:
            ctx.line_width = 1.0
            ctx.point_size = 2.5
            self.vaos[0].render(mode=gl.LINES, vertices=len(self.draw_arrays[0]))
            self.vaos[1].render(mode=gl.POINTS, vertices=len(self.draw_arrays[1]))
            ctx.point_size = 6.0
            self.vaos[2].render(mode=gl.POINTS, vertices=len(self.draw_arrays[2]))
        finally:
            ctx.line_width, ctx.point_size = line_width, point_size
            ctx.enable(gl.DEPTH_TEST)
        points = self.drawing['points'][:, :3]
        clip = np.column_stack((points, np.ones(len(points)))) @ mvp.T
        valid = clip[:, 3] > 1e-7
        coords = np.full((len(points), 2), np.inf)
        coords[valid] = clip[valid, :2] / clip[valid, 3, None]
        coords[valid, 0] = (coords[valid, 0] + 1) * width / 2
        coords[valid, 1] = (1 - coords[valid, 1]) * height / 2
        self.screen = coords

    def hover(self, x, y):
        if self.screen is None or not len(self.screen):
            return None
        distances = np.linalg.norm(self.screen - (x, y), axis=1)
        close = np.flatnonzero(distances < 9)
        if not len(close):
            return None
        # 2026-11-14: Prefer a flagged node when coincident nodes overlap.
        index = min(close, key=lambda i: (not self.drawing['point_reasons'][i], distances[i]))
        name = self.drawing['names'][index]
        return f"{name}: {self.drawing['point_details'][index]}"
