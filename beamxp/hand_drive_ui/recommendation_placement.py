"""2026-11-05: Source attachment and clearance constraints for recommendations."""
from __future__ import annotations

import copy
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from beamxp import prop_origin_repair
from beamxp.recommendation_progress import cancel_check

from .recommendation_common import (
    SHIFTER_SLOT_TOKENS,
    mesh_center,
    prop_func_role,
    slot_family,
    slot_role,
)
from .recommendation_controls import PEDAL_FUNCS
from .recommendation_geometry import geometry_for_ids, surface_symmetric
from .shared import core


def source_context(context):
    """Use the same recognized source-origin repairs as Original-layout preview."""
    if getattr(context, "_recommendation_fitment_source", False):
        return context
    repairs = prop_origin_repair.automatic_repairs(core, context)
    if not repairs:
        return context
    shifts = prop_origin_repair.preview_shifts(core, context, repairs)
    key = (id(context.objects), id(context.preview_by_id), id(context.part_body_index),
           tuple(sorted(shifts.items())))
    cached = getattr(context, "_recommendation_placed_context", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    placed = copy.copy(context)
    placed.preview_by_id = dict(context.preview_by_id)
    for mesh, shift in shifts.items():
        original = context.preview_by_id.get(mesh)
        if original is None:
            continue
        entry = dict(original)
        vector = np.asarray(shift)
        if entry.get("center") is not None:
            entry["center"] = (np.asarray(entry["center"]) + vector).tolist()
        if entry.get("bounds") is not None:
            entry["bounds"] = (np.asarray(entry["bounds"]) + vector).tolist()
        if entry.get("sample_points") is not None:
            entry["sample_points"] = (np.asarray(entry["sample_points"]) + vector).tolist()
        placed.preview_by_id[mesh] = entry
    # 2026-11-05: Geometry caches align source surfaces to the preview bounds;
    # a repaired source must not reuse a cloud aligned to its broken origin.
    for name in list(vars(placed)):
        if name.startswith("_recommendation_"):
            delattr(placed, name)
    context._recommendation_placed_context = key, placed
    return placed


def surface_samples(item, count=48):
    """Area-stratified filled-face samples plus authored boundary vertices."""
    cache = item.setdefault("recommendation_samples", {})
    if count in cache:
        return cache[count]
    triangles = np.asarray(item["triangles"], dtype=float).reshape((-1, 3, 3))
    if not len(triangles):
        return np.empty((0, 3)), np.empty((0, 3)), 0.0
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1) * .5
    positive = np.flatnonzero(areas > 1e-14)
    if not len(positive):
        return np.empty((0, 3)), np.empty((0, 3)), 0.0
    cumulative = np.cumsum(areas[positive])
    selected = positive[np.searchsorted(cumulative, (np.arange(count) + .5) * cumulative[-1] / count)]
    samples = triangles[selected].mean(axis=1)
    # 2026-11-05: Weld by position, not UV seams. An inset's filled surface is
    # inside its host's opening; its perimeter, not its centre, attaches there.
    vertices, indices = np.unique(np.round(triangles.reshape((-1, 3)), 7), axis=0, return_inverse=True)
    indices = indices.reshape((-1, 3))
    edges = np.sort(np.concatenate([indices[:, [0, 1]], indices[:, [1, 2]], indices[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = vertices[np.unique(edges[counts == 1])]
    if len(boundary) > count:
        boundary = boundary[np.linspace(0, len(boundary)-1, count, dtype=int)]
    result = samples, boundary, float(areas.sum())
    cache[count] = result
    return result


def _mounting_loops(item):
    """2026-11-05: Closed, substantial boundary loops distinguish a rim from a recess."""
    if "mounting_loops" in item:
        return item["mounting_loops"]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    triangles = np.asarray(item["triangles"])
    vertices, indices = np.unique(np.round(triangles.reshape((-1, 3)), 7), axis=0, return_inverse=True)
    indices = indices.reshape((-1, 3))
    edges = np.sort(np.concatenate([indices[:, [0, 1]], indices[:, [1, 2]], indices[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    edges = edges[counts == 1]
    loops = []
    if len(edges):
        graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices), len(vertices)))
        _, labels = connected_components(graph, directed=False)
        degree = np.bincount(edges.ravel(), minlength=len(vertices))
        extent = np.ptp(vertices, axis=0)
        for label in np.unique(labels[edges.ravel()]):
            ids = np.flatnonzero(labels == label)
            points = vertices[ids]
            if len(ids) < 3 or np.any(degree[ids] != 2):
                continue
            if np.count_nonzero((extent > .001) & (np.ptp(points, axis=0) >= extent * .65)) < 2:
                continue
            if len(points) > 64:
                points = points[np.linspace(0, len(points) - 1, 64, dtype=int)]
            loops.append(points)
    item["mounting_loops"] = loops
    return loops


class _SurfaceQuery:
    """2026-11-05: Exact filled-face distances with conservative sphere bounds."""

    def __init__(self, triangles):
        self.triangles = np.asarray(triangles, dtype=float).reshape((-1, 3, 3))
        self.centres = self.triangles.mean(axis=1)
        self.tree = cKDTree(self.centres)
        self.radii = np.linalg.norm(self.triangles - self.centres[:, None], axis=2).max(axis=1)
        self.radius = float(self.radii.max()) if len(self.radii) else 0.0
        self.low, self.high = self.triangles.min(axis=1), self.triangles.max(axis=1)

    def distance(self, point):
        return float(self.distances(np.asarray(point).reshape((1, 3)))[0])

    @staticmethod
    def _pair_distance_squared(points, triangles):
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        ab, ac = b - a, c - a
        normal = np.cross(ab, ac)
        normal2 = np.einsum("ij,ij->i", normal, normal)
        signed = np.einsum("ij,ij->i", points - a, normal)
        projection = points - normal * np.divide(signed, normal2, out=np.zeros_like(signed), where=normal2 > 1e-24)[:, None]
        inside = normal2 > 1e-24
        distance2 = np.full(len(points), np.inf)
        for first, second in ((a, b), (b, c), (c, a)):
            edge = second - first
            inside &= np.einsum("ij,ij->i", np.cross(edge, projection - first), normal) >= -1e-10 * normal2
            length2 = np.einsum("ij,ij->i", edge, edge)
            along = np.einsum("ij,ij->i", points - first, edge)
            t = np.clip(np.divide(along, length2, out=np.zeros_like(along), where=length2 > 1e-24), 0, 1)
            residual = points - first - edge * t[:, None]
            distance2 = np.minimum(distance2, np.einsum("ij,ij->i", residual, residual))
        distance2[inside] = signed[inside] ** 2 / normal2[inside]
        return distance2

    def distances(self, points):
        points = np.asarray(points, dtype=float).reshape((-1, 3))
        result = np.full(len(points), np.inf)
        if not len(self.triangles):
            return result
        # 2026-11-05: Centroids lie on filled triangles, so their distance is an
        # upper bound. Sphere and AABB bounds cannot exclude a closer surface.
        # Bound both the point batches and exact point/face arithmetic arrays.
        pair_limit = 65536
        batch_size = min(32, max(1, pair_limit // len(self.triangles)))
        for first in range(0, len(points), batch_size):
            batch = points[first:first + batch_size]
            upper = self.tree.query(batch)[0]
            candidates = self.tree.query_ball_point(batch, self.radius + upper + 1e-10)
            counts = np.asarray([len(ids) for ids in candidates])
            if not counts.sum():
                continue
            triangle_ids = np.concatenate(candidates).astype(np.intp, copy=False)
            point_ids = np.repeat(np.arange(len(batch)), counts)
            best = np.full(len(batch), np.inf)
            for start in range(0, len(point_ids), pair_limit):
                ids = triangle_ids[start:start + pair_limit]
                owners = point_ids[start:start + pair_limit]
                at = batch[owners]
                gaps = np.maximum(np.maximum(self.low[ids] - at, at - self.high[ids]), 0)
                keep = np.linalg.norm(gaps, axis=1) <= upper[owners] + 1e-10
                ids, owners, at = ids[keep], owners[keep], at[keep]
                if len(ids):
                    distances2 = self._pair_distance_squared(at, self.triangles[ids])
                    np.minimum.at(best, owners, distances2)
            result[first:first + len(batch)] = np.sqrt(best)
        return result


def distance_profile(points, triangles, query=None):
    if not len(points):
        return float("inf"), float("inf")
    query = _SurfaceQuery(triangles) if query is None else query
    values = query.distances(points)
    return float(np.median(values)), float(np.quantile(values, .9))


def _mesh_rows(recommendations):
    result = {}
    for row in recommendations:
        if row.get("kind") not in {"single", "pair", "equivalent"}:
            continue
        for key in ("object_id", "source_id"):
            if row.get(key):
                result[str(row[key])] = row
    return result


def _related(declarations, child, host):
    """Every child declaration needs a compatible host in its config scope."""
    children, hosts = declarations.get(child, ()), declarations.get(host, ())
    if not children or not hosts:
        return False
    for c in children:
        if c.repeated_owner:
            return False
        covered = set()
        for h in hosts:
            if h.repeated_owner:
                continue
            groups = bool(set(c.groups) & set(h.groups))
            frame = bool(c.frame and set(c.frame) <= set(h.nodes))
            # 2026-11-05: A fascia and its inset may bind different groups in
            # the same authored part. Local surface evidence still has to prove
            # their attachment; group equality is not a placement requirement.
            if groups or frame or c.part == h.part:
                covered.update(h.configs)
                if not c.configs and not h.configs:
                    covered.add("")
        if not (set(c.configs) or {""}) <= covered:
            return False
    return True


def _single(mesh, mode, reason, *, source="", offset=None, seed=None):
    row = {"kind": "single", "object_id": mesh, "source_id": source,
           "mode": mode, "reason": reason, "confidence": "med",
           "equivalent": False, "pair_kind": "", "evidence": "source attachment",
           "keep_reflection": mode == core.MODE_MIRROR}
    if offset is not None:
        row["offset"] = offset
    if seed:
        row["seed_id"] = seed
    return row


def seed_control_panels(context, available, recommendations, assembly, *, target_ids=None):
    """A dedicated input-action panel follows its directly declared fascia host."""
    rows = _mesh_rows(recommendations)
    available = set(available)
    if target_ids is not None:
        available &= target_ids
    offers = defaultdict(lambda: defaultdict(set))
    for panel in assembly.control_panels:
        for config in panel.configs:
            hosts = set()
            for parent in assembly.parents_by_config.get((config, panel.part), ()):
                for host in assembly.meshes_by_part.get(parent, ()):
                    if host not in rows or rows[host]["mode"] != core.MODE_MIRROR:
                        continue
                    if any(d.part == parent and config in d.configs and set(d.groups) & set(panel.groups)
                           for d in assembly.declarations_by_mesh.get(host, ())):
                        hosts.add(host)
            # 2026-11-05: A shared dashboard group is not a parent. Every
            # fitted occurrence must have a reflecting fascia in its actual
            # slot parent; a reflecting trim cannot lend evidence to another.
            for mesh in panel.meshes & available:
                if hosts:
                    offers[mesh][config].update(hosts)
    for mesh, scopes in sorted(offers.items()):
        if mesh in rows or frozenset(scopes) != assembly.configs(mesh):
            continue
        hosts = set().union(*scopes.values())
        poses = {tuple(rows[host].get(field) or 0.0 for field in ("offset", "offsetY", "offsetZ"))
                 for host in hosts}
        if len(poses) != 1:
            continue
        vector = next(iter(poses))
        if not all(isinstance(value, (int, float)) and np.isfinite(value) for value in vector):
            continue
        row = _single(mesh, core.MODE_MIRROR, "driver input-action panel follows its parent fascia", seed=min(hosts))
        # 2026-11-05: Both the reflected mode and its correction vector belong
        # to the host pose. Conflicting trim-specific corrections are reviewed.
        for field, value in zip(("offset", "offsetY", "offsetZ"), vector):
            if any(rows[host].get(field) is not None for host in hosts):
                row[field] = value
        row["evidence"] = "trigger input actions and parent slot"
        row["marks"] = "driver control panel markings"
        recommendations.append(row)
        rows[mesh] = row


def refine_attachments(context, available, recommendations, assembly, center_x=0.0, evidence=None, *, target_ids=None):
    """Propagate only uniquely supported, local passive surfaces and insets."""
    declarations = assembly.declarations_by_mesh
    rows = _mesh_rows(recommendations)
    geometry = {}
    matches = defaultdict(list)
    profiles = {}
    queries = {}

    def shape(mesh):
        if mesh not in geometry:
            geometry.update(geometry_for_ids(context, [mesh]))
        return geometry.get(mesh)

    def samples(mesh, boundary=0):
        if boundary < 2:
            return surface_samples(shape(mesh))[int(boundary)]
        return _mounting_loops(shape(mesh))[boundary - 2]

    def profile(mesh, host, boundary=False):
        key = mesh, host, boundary
        if key not in profiles:
            points = samples(mesh, boundary)
            if host not in queries:
                queries[host] = _SurfaceQuery(shape(host)["triangles"])
            profiles[key] = distance_profile(points, shape(host)["triangles"], queries[host])
        return profiles[key]

    hosts = [m for m, row in rows.items() if row["mode"] in {core.MODE_MIRROR, core.MODE_MIRROR_STRUCTURAL, core.MODE_TRANSLATE}
             and any(d.section == "flexbodies" for d in declarations.get(m, ()))]
    candidate_hosts = defaultdict(list)
    for mesh in available:
        if target_ids is not None and mesh not in target_ids:
            continue
        decls = declarations.get(mesh, ())
        if not decls or mesh in context.variant_dependent_meshes or any(d.unresolved or d.placed for d in decls):
            continue
        own = rows.get(mesh)
        if own and own.get("kind") != "single":
            continue
        # 2026-11-05: Functional props have independent animation/placement
        # (meshs.lua/processProps); a pedal or gauge cannot inherit a fascia pose.
        if any(prop_func_role(frozenset({d.func})) for d in decls if d.func):
            continue
        # 2026-11-05: A fascia can surround an independent gauge or selector.
        # Its dedicated slot role outranks proximity to the surrounding opening.
        if evidence is not None and (slot_role(evidence.slots(mesh), context.vehicle_id) == "driver"
                or any(slot_family(s, context.vehicle_id) in SHIFTER_SLOT_TOKENS for s in evidence.slots(mesh))):
            continue
        # 2026-11-05: Owning the entire bounded support marks a mechanism.
        # A broad dashboard group can also include some nodes from the trim
        # part; that partial ownership does not make every inset a mechanism.
        if any(d.nodes and d.owned_nodes == d.nodes for d in decls if d.section == "flexbodies"):
            continue
        for host in hosts:
            if mesh == host or host in context.variant_dependent_meshes or any(d.unresolved or d.placed for d in declarations.get(host, ())) or not _related(declarations, mesh, host):
                continue
            gp = context.preview_by_id.get(mesh, {}).get("bounds")
            hp = context.preview_by_id.get(host, {}).get("bounds")
            if gp is None or hp is None:
                continue
            gp, hp = np.asarray(gp), np.asarray(hp)
            if not (np.all(gp[0] >= hp[0] - .02) and np.all(gp[1] <= hp[1] + .02)):
                continue
            candidate_hosts[mesh].append(host)
    # 2026-11-05: Decode each DAE once for the bounded candidate set, rather
    # than reparsing its XML separately for every candidate/host comparison.
    ids = set(candidate_hosts) | {h for hs in candidate_hosts.values() for h in hs}
    geometry.update(geometry_for_ids(context, ids))
    check = cancel_check(context)
    for mesh, possible_hosts in candidate_hosts.items():
        check()
        for host in possible_hosts:
            g, h = shape(mesh), shape(host)
            if g is None or h is None:
                continue
            _, boundary, area = surface_samples(g)
            host_area = surface_samples(h)[2]
            if not host_area or not 0 < area <= .35 * host_area:
                continue
            median, tail = profile(mesh, host)
            inset = 0
            if not (median <= .003 and tail <= .008) and len(boundary) >= 3:
                profiles_at_rim = [(profile(mesh, host, index), index)
                                   for index in range(1, len(_mounting_loops(g)) + 2)]
                (median, tail), inset = min(profiles_at_rim, key=lambda value: value[0])
            if median <= .003 and tail <= .008:
                matches[mesh].append((median, tail, host, inset))

    chosen = {}
    for options in matches.values():
        options.sort()

    def root_for(host, seen=frozenset()):
        if host in seen:
            return None
        options = matches.get(host)
        if not options:
            # 2026-11-05: An accepted fitted attachment already records its
            # proved parent. Preserve that root when only a new inset is queried.
            seed = rows.get(host, {}).get("seed_id") if target_ids is not None else None
            if seed in rows:
                return root_for(seed, seen | {host})
            return host
        roots = {root_for(option[2], seen | {host}) for option in options if option[0] < options[0][0] + .005}
        return next(iter(roots)) if len(roots) == 1 else None

    competitors = {}
    for mesh in matches:
        bounds = np.asarray(context.preview_by_id[mesh]["bounds"])
        competitors[mesh] = []
        for other in available:
            if other == mesh or other in context.variant_dependent_meshes or not _related(declarations, mesh, other):
                continue
            other_bounds = context.preview_by_id.get(other, {}).get("bounds")
            if other_bounds is None:
                continue
            low, high = np.asarray(other_bounds)
            if np.all(bounds[0] >= low - .02) and np.all(bounds[1] <= high + .02):
                competitors[mesh].append(other)
    geometry.update(geometry_for_ids(context, {m for peers in competitors.values() for m in peers}))
    for mesh, options in matches.items():
        best = options[0]
        # 2026-11-05: Nested surfaces may have several equally close hosts.
        # Accept only when every such path ends at the same independent host.
        root = root_for(mesh)
        if root is None:
            continue
        # 2026-11-05: Unchanged surfaces also compete for ownership. In
        # particular, inner/outer glazing must not inherit the door-card pose
        # merely because that card is the only transformed candidate nearby.
        ambiguous = False
        for other in competitors[mesh]:
            if other == best[2] or root_for(other) == root or shape(other) is None:
                continue
            if surface_samples(shape(other))[2] < surface_samples(shape(mesh))[2]:
                continue
            if profile(mesh, other, best[3])[0] < best[0] + .005:
                ambiguous = True
                break
        if ambiguous:
            continue
        parent = rows[root]
        if parent["mode"] == core.MODE_MIRROR:
            # 2026-11-05: Reflecting a broad shell does not require reflecting
            # every object attached to an unchanged local mounting surface.
            # Keep a light/glass/handle still when that surface stays put.
            points = samples(mesh, best[3]).copy()
            points[:, 0] = 2 * center_x - points[:, 0]
            reflected = distance_profile(points, shape(best[2])["triangles"], queries[best[2]])
            if reflected[0] <= .003 and reflected[1] <= .008:
                continue
        chosen[mesh] = best[0], best[1], root, best[3]

    # 2026-11-05: An opposite host is necessary but not sufficient for a swap.
    # Require a reciprocal reflected surface match with identical material IDs.
    counterparts = {}
    pair_symmetry = getattr(context, "_recommendation_passive_pair_symmetry", {})
    for mesh, (_, _, host, _) in chosen.items():
        row = rows[host]
        if row["mode"] != core.MODE_MIRROR_STRUCTURAL:
            continue
        other_host = row.get("source_id") if row["object_id"] == host else row["object_id"]
        peers = []
        for other, (_, _, other_parent, _) in chosen.items():
            if other == mesh or other_parent != other_host:
                continue
            materials = set(context.preview_by_id.get(mesh, {}).get("materials", ()))
            if not materials or materials != set(context.preview_by_id.get(other, {}).get("materials", ())):
                continue
            points = surface_samples(shape(mesh))[0].copy()
            points[:, 0] = 2 * center_x - points[:, 0]
            median, tail = distance_profile(points, shape(other)["triangles"])
            if median <= .01 and tail <= .03:
                # 2026-11-05: A passive swap needs an actual geometric change.
                # Matching windows already occupy their final surfaces; an
                # asymmetrically shaped trim strip may need to follow its host.
                # Existing functional/pair appearance checks are unchanged.
                key = tuple(sorted((mesh, other))), center_x
                if key not in pair_symmetry:
                    triangles = np.concatenate([shape(mesh)["triangles"], shape(other)["triangles"]])
                    pair_symmetry[key] = surface_symmetric(triangles, center_x)
                if pair_symmetry[key] is True:
                    continue
                peers.append((tail, other))
        if len(peers) == 1:
            counterparts[mesh] = peers[0][1]
    context._recommendation_passive_pair_symmetry = pair_symmetry
    replaced = set()
    appended = []
    for mesh, (_, _, host, inset) in sorted(chosen.items()):
        if mesh in replaced:
            continue
        parent = rows[host]
        mode = parent["mode"]
        if mode == core.MODE_MIRROR_STRUCTURAL:
            other = counterparts.get(mesh)
            if other is None or counterparts.get(other) != mesh:
                continue
            child = _single(mesh, mode, "paired attachment follows its opposite host surfaces", source=other, seed=host)
            child["kind"] = "pair"
            appended.append(child)
            replaced.update({mesh, other})
        else:
            old = rows.get(mesh)
            if old and old["mode"] == mode and old.get("offset") == parent.get("offset"):
                continue
            reason = "inset perimeter follows its host opening" if inset else "attached surface follows its host assembly"
            child = _single(mesh, mode, reason, offset=parent.get("offset"), seed=host)
            for axis in ("offsetY", "offsetZ"):
                if axis in parent:
                    child[axis] = parent[axis]
            appended.append(child)
            replaced.add(mesh)
    recommendations[:] = [r for r in recommendations if r.get("object_id") not in replaced] + appended


def _inside_fraction(points, triangles):
    """Measure containment in closed components; open surfaces prove no volume."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles, dtype=float)
    if not len(points) or not len(triangles):
        return 0.0
    # 2026-11-05: Imported surfaces repeat vertices across materials and UV seams.
    # Weld at sub-micrometre precision, then require exactly two faces per edge
    # in each connected component. A closed detail survives unrelated open trim.
    _, vertex_ids = np.unique(np.round(triangles.reshape((-1, 3)), 7), axis=0, return_inverse=True)
    faces = vertex_ids.reshape((-1, 3))
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, edge_ids, edge_counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    owners = np.tile(np.arange(len(faces)), 3)
    order = np.argsort(edge_ids, kind="stable")
    starts = np.r_[0, np.cumsum(edge_counts)[:-1]]
    linked = np.repeat(owners[order[starts]], edge_counts)
    adjacency = coo_matrix((np.ones(len(owners), dtype=np.uint8), (owners[order], linked)),
                           shape=(len(faces), len(faces)))
    _, components = connected_components(adjacency, directed=False)
    bad_faces = owners[(edge_counts[edge_ids] != 2) | (edges[:, 0] == edges[:, 1])]
    open_components = np.unique(components[bad_faces])
    closed_components = np.setdiff1d(np.unique(components), open_components)
    inside = np.zeros(len(points), dtype=bool)
    for component in closed_components:
        surface = triangles[components == component]
        low, high = surface.min(axis=(0, 1)), surface.max(axis=(0, 1))
        candidates = np.flatnonzero(~inside & np.all(points > low, axis=1) & np.all(points < high, axis=1))
        a = surface[:, 0]
        edge1, edge2 = surface[:, 1] - a, surface[:, 2] - a
        for index in candidates:
            point = points[index]
            votes = 0
            for axis in range(3):
                direction = np.eye(3)[axis]
                h = np.cross(direction, edge2)
                determinant = np.einsum("ij,ij->i", edge1, h)
                mask = np.abs(determinant) > 1e-12
                inverse = np.divide(1., determinant, out=np.zeros_like(determinant), where=mask)
                s = point - a
                u = inverse * np.einsum("ij,ij->i", s, h)
                q = np.cross(s, edge1)
                v = inverse * q[:, axis]
                t = inverse * np.einsum("ij,ij->i", edge2, q)
                hits = np.unique(np.round(t[mask & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)], 6))
                if np.count_nonzero(hits > 1e-5) % 2 and np.count_nonzero(hits < -1e-5) % 2:
                    votes += 1
            inside[index] = votes >= 2
    return float(np.mean(inside))


def preserve_pedal_clearance(context, recommendations, evidence, delta, side, configs_by_mesh=None, center_x=0.0, *, target_ids=None):
    """Reject a pedal-centre move when it enters a separately moved column."""
    rows = _mesh_rows(recommendations)
    pedals = [m for m, r in rows.items() if r["mode"] == core.MODE_TRANSLATE
              and evidence.funcs(m) & PEDAL_FUNCS and (target_ids is None or m in target_ids)]
    if not pedals or delta <= 0:
        return
    frames = {frame for mesh in rows if "steering" in evidence.funcs(mesh)
              for frame in evidence.prop_frames.get(mesh, ())}
    # 2026-11-05: Prefer actual moving steering mounts/parts over cabin-wide
    # collision queries: the latter would classify the pedal's own support as a wall.
    steering_parts = {part for m in rows if "steering" in evidence.funcs(m)
                      for part in evidence.part_ids.get(m, ())}
    hosts = [m for m, r in rows.items() if r["mode"] in {core.MODE_TRANSLATE, core.MODE_MIRROR} and m not in pedals
             and (set(evidence.part_ids.get(m, ())) & steering_parts
                  or set(evidence.prop_frames.get(m, ())) & frames
                  or not evidence.funcs(m))]
    geometry = geometry_for_ids(context, pedals + hosts)
    blocked = set()
    for pedal in pedals:
        row = rows[pedal]
        offset = row.get("offset")
        if offset is None or abs(offset - delta) < .02 or pedal not in geometry:
            continue
        points = surface_samples(geometry[pedal], 24)[0]
        for host in hosts:
            if host not in geometry:
                continue
            if configs_by_mesh is not None and not (configs_by_mesh.get(pedal, set()) & configs_by_mesh.get(host, set())):
                continue
            triangles = geometry[host]["triangles"]
            if not len(triangles):
                continue
            host_offset = rows[host].get("offset", delta)
            candidate = points.copy()
            if rows[host]["mode"] == core.MODE_TRANSLATE:
                candidate[:, 0] += side * (host_offset - offset)
            else:
                candidate[:, 0] = 2 * center_x - (candidate[:, 0] - side * offset) - side * rows[host].get("offset", 0)
            if not np.all(candidate.max(0) >= triangles.min(axis=(0, 1))) or not np.all(candidate.min(0) <= triangles.max(axis=(0, 1))):
                continue
            before = _inside_fraction(points, triangles)
            after = _inside_fraction(candidate, triangles)
            if after > max(.15, before + .15):
                blocked.add(pedal)
                break
    if not blocked:
        return
    # 2026-11-05: All coexisting pedals and their same-offset companions move
    # coherently; changing the brake alone would disconnect its linkage.
    for bad in blocked:
        origin = mesh_center(context, bad)
        old_offset = rows[bad].get("offset")
        for mesh, row in rows.items():
            if target_ids is not None and mesh not in target_ids:
                continue
            if row["mode"] != core.MODE_TRANSLATE or row.get("offset") != old_offset:
                continue
            at = mesh_center(context, mesh)
            if origin is None or at is None or abs(origin[1]-at[1]) > .4 or abs(origin[2]-at[2]) > .4:
                continue
            if configs_by_mesh is not None and not (configs_by_mesh.get(bad, set()) & configs_by_mesh.get(mesh, set())):
                continue
            row["offset"] = delta
            row["reason"] = "pedal assembly preserves source clearance to the moving steering column"
            row["evidence"] = "source geometry clearance"
