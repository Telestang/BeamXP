"""2026-09-10: Small CPU geometry queries for transform recommendations."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from xml.etree.ElementTree import Element, ParseError, SubElement
from zipfile import BadZipFile

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from beamxp import transform_helpers
from beamxp.core.surfaces import surface_distance
from beamxp.recommendation_progress import cancel_check

from .recommendation_archives import (
    archive_stamp,
    retry_shape_error,
    source_archive_session,
)
from .shared import core

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def _dae_inputs(context, source, path, stamp, read):
    # 2026-11-11: Analysis only reads these elements. Exporters still receive
    # fresh mutable parse_dae trees. Keep a bounded set for successive queries
    # of different meshes in the same archive, including appearance upgrades.
    key = source, path, stamp
    cache = getattr(context, "_recommendation_dae_inputs", None)
    if cache is None:
        cache = context._recommendation_dae_inputs = OrderedDict()
    if key not in cache:
        root = read(source, path, stamp).getroot()
        cache[key] = (core.dae_unit_scale(root),
                      {g.get("id"): g for g in root.findall("c:library_geometries/c:geometry", NS)},
                      {alias: node for node in root.findall(".//c:node", NS) for alias in core.dae_node_aliases(node)}, {})
    cache.move_to_end(key)
    while len(cache) > 4:
        cache.popitem(last=False)
    return cache[key]


def geometry_for_ids(context, ids, *, appearance=False):
    """2026-11-11: Decode requested geometry through a bounded source index."""
    # 2026-11-05: Equipped optional parts can have inherited rotation/scale and
    # prop rest poses. Their source provider supplies actual world surfaces;
    # centre-aligning a generic DAE cloud cannot reproduce those placements.
    provider = getattr(context, "_recommendation_geometry_provider", None)
    if provider is not None:
        return provider(ids, appearance=appearance)
    cache = getattr(context, "_recommendation_geometry", None)
    if cache is None:
        cache = {}
        context._recommendation_geometry = cache
    ids = tuple(ids)
    keys, _, files = core.dae_source_index(context)
    revisions = getattr(context, "_recommendation_geometry_revisions", None)
    if revisions is None:
        revisions = context._recommendation_geometry_revisions = {}
    stamps = {}
    groups = defaultdict(list)
    for mesh in sorted(set(ids)):
        key = keys.get(mesh)
        if key is None or not key[1]:
            continue
        source, _path = files[key]
        if source not in stamps:
            stamps[source] = archive_stamp(source)
        preview = context.preview_by_id.get(mesh) or {}
        center = preview.get("center")
        revision = key, stamps[source], tuple(center) if center is not None else None
        if revisions.get(mesh) == revision:
            # 2026-12-01: An absent item with a completed revision is a proven
            # miss in this shape. Optional equipment can name non-renderable nodes.
            if mesh not in cache or not appearance or "appearance" in cache[mesh]:
                continue
        elif mesh in revisions:
            cache.pop(mesh, None)
            del revisions[mesh]
        elif mesh in cache and (not appearance or "appearance" in cache[mesh]):
            continue
        groups[(key, stamps[source])].append((mesh, revision))
    if groups:
        with source_archive_session(context) as read:
            _populate_geometry(context, groups, files, cache, revisions, appearance, read)
    return {mesh: cache[mesh] for mesh in ids if mesh in cache}


def _populate_geometry(context, groups, files, cache, revisions, appearance, read):
    # 2026-11-11: One grouped query reuses archive directories while the
    # existing bounded DAE index keeps parsed data for subsequent queries.
    check = cancel_check(context)
    for (key, stamp), meshes in groups.items():
        check()
        source, path = files[key]
        try:
            unit, geoms, nodes, arrays = _dae_inputs(context, source, path, stamp, read)
        except (OSError, ValueError, KeyError, ParseError, BadZipFile) as exc:
            if not retry_shape_error(exc, source, path):
                revisions.update(meshes)
            continue
        for mesh, revision in meshes:
            check()
            item = _placed_item(nodes.get(mesh), revision[2], unit, geoms, arrays, cache.get(mesh), appearance)
            if item is not None:
                cache[mesh] = item
            revisions[mesh] = revision


def _placed_item(node, center, unit, geoms, arrays, item, appearance):
    # 2026-09-10: Child node transforms require a composed scene
    # hierarchy. Leave these unknown rather than flattening children
    # through their parent's matrix and claiming false symmetry.
    if node is None or center is None or node.find(".//c:node/c:instance_geometry", NS) is not None:
        return None
    matrix_elem = node.find("c:matrix", NS)
    if matrix_elem is None or not matrix_elem.text:
        return None
    matrix = np.asarray(transform_helpers.parse_matrix(matrix_elem.text), dtype=float)
    geometry_ids = [instance.get("url", "").lstrip("#") for instance in node.findall(".//c:instance_geometry", NS)]
    geometry_ids = [gid for gid in geometry_ids if gid in geoms]

    def placed(values):
        return (values @ matrix[:3, :3].T + matrix[:3, 3]) * unit

    if item is None or "_placement_shift" not in item:
        clouds, surfaces = [], []
        for gid in geometry_ids:
            source = arrays.setdefault(gid, {})
            if "points" not in source:
                source["points"] = np.asarray(core.geometry_position_points(geoms[gid]), dtype=float).reshape((-1, 3))
                source["triangles"] = transform_helpers.geometry_surface_triangles(_position_geometry(geoms[gid]))
            clouds.append(placed(source["points"]))
            surfaces.append(placed(source["triangles"]))
        if not any(len(cloud) for cloud in clouds):
            return None
        points = np.concatenate(clouds)
        shift = np.asarray(center) - (points.min(axis=0) + points.max(axis=0)) * .5
        item = {"points": points + shift, "triangles": np.concatenate(surfaces) + shift, "_placement_shift": shift}
    if appearance:
        faces = []
        for gid in geometry_ids:
            source = arrays.setdefault(gid, {})
            if "faces" not in source:
                source["faces"] = _appearance_faces(geoms[gid])
            if source["faces"] is None:
                faces = None
                break
            faces.extend((placed(xyz) + item["_placement_shift"], uv, mat) for xyz, uv, mat in source["faces"])
        item["appearance"] = faces
    return item


def _position_geometry(geometry):
    """2026-09-10: Avoid decoding normal/UV sources for position-only queries."""
    mesh = geometry.find("c:mesh", NS)
    if mesh is None:
        return geometry
    source_ids = {inp.get("source", "").lstrip("#") for inp in mesh.findall(".//c:input", NS)
                  if inp.get("semantic") == "POSITION"}
    result = Element(geometry.tag, geometry.attrib)
    target = SubElement(result, mesh.tag)
    for child in mesh:
        if child.tag != f"{{{NS['c']}}}source" or child.get("id") in source_ids:
            target.append(child)
    return result


def _appearance_faces(geometry):
    """Conservative position/UV/material evidence; unsupported primitives remain unknown."""
    mesh = geometry.find("c:mesh", NS)
    if mesh is None or mesh.find("c:polylist", NS) is not None or mesh.find("c:polygons", NS) is not None:
        return None
    sources = {s.get("id"): s for s in mesh.findall("c:source", NS)}
    positions = {v.get("id"): next((i.get("source", "").lstrip("#")
                 for i in v.findall("c:input", NS) if i.get("semantic") == "POSITION"), "")
                 for v in mesh.findall("c:vertices", NS)}
    faces = []
    position_arrays = {}
    uv_arrays = {}
    for primitive in mesh.findall("c:triangles", NS):
        inputs = primitive.findall("c:input", NS)
        if not inputs:
            return None
        stride = max(int(i.get("offset", "0")) for i in inputs) + 1
        pos = next((i for i in inputs if i.get("semantic") in {"VERTEX", "POSITION"}), None)
        tex = [i for i in inputs if i.get("semantic") == "TEXCOORD"]
        if pos is None or not tex:
            return None
        source_id = pos.get("source", "").lstrip("#")
        source_id = positions.get(source_id, source_id)
        if source_id not in sources:
            return None
        if source_id not in position_arrays:
            position_arrays[source_id] = transform_helpers.source_xyz_array(sources[source_id])
        xyz = position_arrays[source_id]
        channels = []
        for inp in sorted(tex, key=lambda i: int(i.get("set", "0"))):
            uv_id = inp.get("source", "").lstrip("#")
            source = sources.get(uv_id)
            if source is None:
                return None
            # 2026-09-10: The Lexus has 105 material primitives referring to
            # the same atlas source. Decode it once per geometry, not per face
            # material; repeated decoding dominated its first scan.
            if uv_id not in uv_arrays:
                values, uv_stride, offset, s_slot, t_slot = transform_helpers._source_texcoord_values(source)
                if uv_stride < 1 or max(s_slot, t_slot) >= uv_stride:
                    return None
                count = (len(values) - offset) // uv_stride
                values = np.asarray(values, dtype=float)[offset:offset + count * uv_stride].reshape((-1, uv_stride))
                uv_arrays[uv_id] = values[:, [s_slot, t_slot]]
            channels.append((int(inp.get("offset", "0")), uv_arrays[uv_id]))
        for p in primitive.findall("c:p", NS):
            indices = np.fromstring(p.text or "", dtype=np.int64, sep=" ")
            if len(indices) % (stride * 3):
                return None
            indices = indices.reshape((-1, 3, stride))
            try:
                coords = xyz[indices[:, :, int(pos.get("offset", "0"))]]
                uv = np.concatenate([values[indices[:, :, offset]] for offset, values in channels], axis=2)
            except IndexError:
                return None
            faces.append((coords, uv, primitive.get("material", "")))
    return faces or None


def appearance_symmetric(faces, center_x):
    """Prove reflection preserves every triangle's UV maps and material assignment."""
    if not faces:
        return False
    from collections import Counter

    def signature(xyz, uv, material, reflect):
        xyz = xyz.copy()
        xyz[:, :, 0] -= center_x
        if reflect:
            xyz[:, :, 0] *= -1
        # 2026-09-10: 0.1 mm position and 1e-6 UV precision tolerate export
        # noise without interpreting different atlas regions as equivalent.
        values = np.concatenate((np.rint(xyz * 10000), np.rint(uv * 1000000)), axis=2).astype(np.int64)
        if reflect:
            values = values[:, [0, 2, 1]]
        order = np.lexsort(tuple(values[:, :, i] for i in reversed(range(values.shape[2]))), axis=1)
        # 2026-09-10: Canonicalize cyclic order, preserving face orientation.
        # Reflection reverses winding; sorting all three vertices would also
        # accept a surface whose opposite side was authored inside-out.
        order = (order[:, :1] + np.arange(3)) % 3
        values = np.take_along_axis(values, order[:, :, None], axis=1)
        return ((material, row.tobytes()) for row in values)
    return Counter(key for face in faces for key in signature(*face, False)) == Counter(
        key for face in faces for key in signature(*face, True))


def _area(polygon):
    if len(polygon) < 3:
        return 0.0
    p = np.asarray(polygon)
    return abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))) * 0.5


def _clip(polygon, equations):
    for equation in equations:
        if not len(polygon):
            break
        output = []
        previous = polygon[-1]
        before = float(previous @ equation[:2] + equation[2])
        for current in polygon:
            after = float(current @ equation[:2] + equation[2])
            if (after <= 1e-10) != (before <= 1e-10):
                output.append(previous + (current - previous) * before / (before - after))
            if after <= 1e-10:
                output.append(current)
            previous, before = current, after
        polygon = np.asarray(output)
    return polygon


def projected_symmetry(points, center_x=0.0):
    """Return the poorer XY/XZ reflected hull IoU, or None without evidence."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        return None
    scores = []
    for axes in ((0, 1), (0, 2)):
        projected = points[:, axes].copy()
        projected[:, 0] -= center_x
        try:
            hull = ConvexHull(projected)
            reflected = projected[hull.vertices].copy()
            reflected[:, 0] *= -1
            other = ConvexHull(reflected)
        except QhullError:
            continue
        intersection = _area(_clip(projected[hull.vertices], other.equations))
        union = hull.volume + other.volume - intersection
        if union > 1e-12:
            scores.append(min(1.0, intersection / union))
    return min(scores) if scores else None


def small_component_symmetric(points, center_x=0.0):
    """2026-09-10: Positive shape evidence for an individual cabin component."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        return False
    if not np.isfinite(points).all() or np.max(np.ptp(points, axis=0)) > .4:
        return False
    points = np.unique(points, axis=0)
    reflected = points.copy()
    reflected[:, 0] = 2 * center_x - reflected[:, 0]
    # 2026-09-10: Nearest-vertex distance is an upper bound on surface
    # distance. A small result is sufficient evidence; a large result leaves
    # the prior recommendation intact because tessellation can cause it.
    distances = cKDTree(points).query(reflected)[0]
    return float(np.quantile(distances, .99)) <= .003



def surface_symmetric(triangles, center_x=0.0, tolerance=.0001):
    """2026-09-12: Test reflected vertices, edge midpoints and face centres.

    Filled-surface distances tolerate different triangulation on either side;
    interior samples catch bracing/holes that a convex hull cannot see.
    Every sample must match within 0.1 mm, with no percentile outlier allowance.
    """
    triangles = np.asarray(triangles, dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
        return None
    if not np.isfinite(triangles).all():
        return None
    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
    centers = triangles.mean(axis=1)
    samples = np.unique(np.concatenate((vertices, centers,
        ((triangles + np.roll(triangles, 1, axis=1)) * .5).reshape(-1, 3))), axis=0)
    reflected = samples.copy()
    reflected[:, 0] = 2 * center_x - reflected[:, 0]
    # 2026-09-12: All original samples lie on filled faces. Matching one is
    # sufficient and avoids repeating exact queries for mirrored tessellation.
    distances = cKDTree(samples).query(reflected)[0]
    unresolved = reflected[distances > tolerance]
    if not len(unresolved):
        return True
    tree = cKDTree(centers)
    radii = np.max(np.linalg.norm(triangles - centers[:, None], axis=2), axis=1)
    radius = float(radii.max()) + tolerance
    for point in unresolved:
        # 2026-09-12: A triangle's bounding sphere contains its entire filled
        # face. This shortlist cannot discard a surface within the tolerance.
        candidates = np.asarray(tree.query_ball_point(point, radius), dtype=int)
        if not len(candidates):
            return False
        candidates = candidates[np.linalg.norm(centers[candidates] - point, axis=1) <= radii[candidates] + tolerance]
        if surface_distance(point, triangles[candidates]) > tolerance:
            return False
    return True


def cached_surface_symmetry(item, center_x):
    """2026-09-12: Reuse shape verdicts for both centreline and local-axis checks."""
    verdicts = item.setdefault("surface_symmetry", {})
    if center_x not in verdicts:
        verdicts[center_x] = surface_symmetric(item.get("triangles", ()), center_x)
    return verdicts[center_x]
