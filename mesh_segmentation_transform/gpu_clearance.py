"""2026-11-13: FP32 nearest-triangle clearance on an optional OpenGL 4.3 device."""
import logging
import time

import numpy as np

SOURCE = r'''#version 430
layout(local_size_x=128) in;
layout(std430,binding=0) readonly buffer Points { vec4 points[]; };
layout(std430,binding=1) readonly buffer Triangles { vec4 corners[]; };
struct Hit { float distance; uint index; };
layout(std430,binding=2) writeonly buffer Results { Hit hits[]; };
uniform uint point_count;
uniform uint triangle_count;
uniform float bounds_band;
float square_distance(vec3 p, vec3 a, vec3 b, vec3 c) {
    vec3 ab=b-a, ac=c-a, ap=p-a, bp=p-b, cp=p-c;
    float d1=dot(ap,ab), d2=dot(ap,ac), d3=dot(bp,ab), d4=dot(bp,ac);
    float d5=dot(cp,ab), d6=dot(cp,ac);
    float va=d3*d6-d5*d4, vb=d5*d2-d1*d6, vc=d1*d4-d3*d2;
    float denom=va+vb+vc;
    if (denom==0.0) denom=1e-30;
    float v=clamp(vb/denom,0.0,1.0), w=clamp(vc/denom,0.0,1.0);
    if (d1<=0.0 && d2<=0.0) {v=0.0;w=0.0;}
    if (d3>=0.0 && d4<=d3) {v=1.0;w=0.0;}
    if (d6>=0.0 && d5<=d6) {v=0.0;w=1.0;}
    float span=d1-d3;
    if (span==0.0) span=1e-30;
    if (vc<=0.0 && d1>=0.0 && d3<=0.0) {v=clamp(d1/span,0.0,1.0);w=0.0;}
    span=d2-d6;
    if (span==0.0) span=1e-30;
    if (vb<=0.0 && d2>=0.0 && d6<=0.0) {v=0.0;w=clamp(d2/span,0.0,1.0);}
    span=(d4-d3)+(d5-d6);
    if (span==0.0) span=1e-30;
    if (va<=0.0 && d4-d3>=0.0 && d5-d6>=0.0) {
        float t=clamp((d4-d3)/span,0.0,1.0);v=1.0-t;w=t;
    }
    vec3 delta=p-(a+v*ab+w*ac);
    return dot(delta,delta);
}
void main() {
    uint i=gl_GlobalInvocationID.x;
    if (i>=point_count) return;
    vec3 p=points[i].xyz;
    float best=uintBitsToFloat(0x7f800000u);
    uint index=0u;
    for (uint t=0u;t<triangle_count;t++) {
        vec3 a=corners[t*3u].xyz, b=corners[t*3u+1u].xyz, c=corners[t*3u+2u].xyz;
        if (bounds_band>=0.0 && (any(lessThan(p,min(a,min(b,c))-bounds_band)) || any(greaterThan(p,max(a,max(b,c))+bounds_band)))) continue;
        float d=square_distance(p,a,b,c);
        if (d<best) {best=d;index=t;}
    }
    hits[i].distance=sqrt(best);
    hits[i].index=index;
}
'''


class GpuClearance:
    def __init__(self):
        import moderngl
        started = time.perf_counter()
        self.context = self.shader = None
        self.buffers = {}
        self.calls = self.points = 0
        self.seconds = 0.0
        try:
            self.context = moderngl.create_standalone_context(require=430)
            self.shader = self.context.compute_shader(SOURCE)
            self.renderer = self.context.info['GL_RENDERER']
        except BaseException:
            self.close()
            raise
        self.setup_seconds = time.perf_counter() - started

    def buffer(self, key, size):
        existing = self.buffers.get(key)
        if existing is None or existing.size < size:
            if existing is not None:
                del self.buffers[key]
                existing.release()
            existing = self.context.buffer(reserve=max(size, 256))
            self.buffers[key] = existing
        return existing

    def distances(self, points, triangles, nearest, band=None):
        started = time.perf_counter()
        count = len(points)
        if not count:
            return np.empty(0)
        if not len(triangles):
            nearest.fill(0)
            return np.full(count, np.inf)
        # 2026-11-13: Rebase before converting to FP32, as in the tested gpu2
        # kernel. Sampling, final sign checks and transforms remain on the CPU.
        origin = triangles[0, 0]
        corners = np.zeros((len(triangles) * 3, 4), np.float32)
        corners[:, :3] = (triangles - origin).reshape(-1, 3)
        tri_buffer = self.buffer('triangles', corners.nbytes)
        tri_buffer.write(corners.tobytes())
        tri_buffer.bind_to_storage_buffer(1)
        self.shader['triangle_count'].value = len(triangles)
        self.shader['bounds_band'].value = (-1.0 if band is None else band + max(
            1e-6, float(np.max(np.abs(corners))) * 8 * np.finfo(np.float32).eps))
        step = min(262144, max(256, 4_000_000 // len(triangles)))
        result = np.empty(count)
        for start in range(0, count, step):
            block = points[start:start + step]
            packed = np.zeros((len(block), 4), np.float32)
            packed[:, :3] = block - origin
            source = self.buffer('points', packed.nbytes)
            target = self.buffer('output', len(block) * 8)
            source.write(packed.tobytes())
            source.bind_to_storage_buffer(0)
            target.bind_to_storage_buffer(2)
            self.shader['point_count'].value = len(block)
            self.shader.run((len(block) + 127) // 128)
            self.context.memory_barrier()
            data = np.frombuffer(target.read(size=len(block) * 8),
                                 dtype=[('distance', 'f4'), ('index', 'u4')])
            result[start:start + len(block)] = data['distance']
            nearest[start:start + len(block)] = data['index']
        if np.isnan(result).any() or (band is None and not np.isfinite(result).all()):
            raise ValueError('Non-finite GPU distance')
        if (nearest < 0).any() or (nearest >= len(triangles)).any() or (result < 0).any():
            raise ValueError('Invalid GPU clearance result')
        self.calls += 1
        self.points += count
        self.seconds += time.perf_counter() - started
        return result

    def close(self):
        resources = [*self.buffers.values(), self.shader, self.context]
        self.buffers.clear()
        self.shader = self.context = None
        # 2026-11-13: A driver error must not skip release of the other objects,
        # mask a sweep error, or prevent the CPU fallback from completing.
        for resource in resources:
            if resource is not None:
                try:
                    resource.release()
                except Exception:
                    logging.getLogger(__name__).debug("GPU clearance release failed", exc_info=True)
