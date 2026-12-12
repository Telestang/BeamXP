"""2026-11-08: Reuse immutable instance geometry across preview transform edits."""

import pickle
import weakref
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

import numpy as np

from beamxp import mesh_preview

ARRAY_FIELDS = (
    "verts_converted", "verts_stock", "color_ids", "uvs", "uvs1",
    "normals_converted", "normals_stock",
)
ADDRESS_FIELDS = (
    "groups", "base_groups", "alias_to_mesh", "pick_to_row", "pick_to_parent",
    "pick_names", "trigger_names", "detached", "fitted_plate_meshes",
)


@dataclass
class _Chunk:
    scene: object
    geometry: object
    size: int
    alias_default: str | None
    alias_assigned: str | None


def _same_layout(before, after):
    if before is after:
        return True
    if any(getattr(before, name) != getattr(after, name) for name in ADDRESS_FIELDS):
        return False
    if not np.array_equal(before.triangles, after.triangles):
        return False
    return all((getattr(before, name) is None and getattr(after, name) is None)
               or (getattr(before, name) is not None and getattr(after, name) is not None
                   and getattr(before, name).shape == getattr(after, name).shape
                   and getattr(before, name).dtype == getattr(after, name).dtype)
               for name in ARRAY_FIELDS)


def _ranges(spans):
    merged = []
    for start, end in spans:
        if start == end:
            continue
        if merged and merged[-1][1] == start:
            merged[-1] = merged[-1][0], end
        else:
            merged.append((start, end))
    return tuple(merged)


class SceneAssemblyCache:
    """2026-11-08: One UI source owns a bounded cache; published scenes never mutate."""

    def __init__(self, max_bytes=256 * 1024**2, max_entries=2048):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self._chunks = OrderedDict()
        self._grouped = OrderedDict()
        self._bytes = 0
        self._previous = None
        self._previous_chunks = ()
        self._lock = RLock()

    def grouped_geometry(self, geometry, nodes, names):
        key = id(geometry), tuple(nodes), tuple(sorted(names))
        with self._lock:
            stored = self._grouped.get(key)
            if stored is not None:
                self._grouped.move_to_end(key)
                return stored[1]
            entries, bindings = [], []
            for node in nodes:
                entries.extend(geometry.nodes[node])
                bindings.extend(geometry.node_bindings[node])
            grouped = replace(geometry, nodes={name: entries for name in names},
                              node_bindings={name: bindings for name in names},
                              node_matrices={name: np.eye(4) for name in names})
            # 2026-11-08: Retaining the source object also prevents recycled
            # object IDs from aliasing a newly loaded DAE after invalidation.
            self._grouped[key] = geometry, grouped
            while len(self._grouped) > 256:
                self._grouped.popitem(last=False)
            return grouped

    def _chunk(self, key, payload, geometry=None, *, alias_default=None, alias_assigned=None, **options):
        stored = self._chunks.get(key)
        if stored is not None:
            self._chunks.move_to_end(key)
            return stored, True
        scene = mesh_preview.build_scene(payload, _fragment=True, **options)
        size = sum(value.nbytes for name in (*ARRAY_FIELDS, "triangles")
                   if (value := getattr(scene, name)) is not None)
        stored = _Chunk(scene, geometry, size, alias_default, alias_assigned)
        self._chunks[key] = stored
        self._bytes += size
        while self._chunks and (self._bytes > self.max_bytes or len(self._chunks) > self.max_entries):
            self._bytes -= self._chunks.popitem(last=False)[1].size
        return stored, False

    def build(self, payload, cache_dir=None):
        # 2026-11-08: Geometry and correction workers may overlap. Serialize
        # cache publication, never mutate a scene that Tk may still display.
        with self._lock:
            return self._build(payload, cache_dir)

    def _build(self, payload, cache_dir):
        files = payload.get("dae_files", [])
        geometries = []
        for entry in files:
            try:
                geometry = entry.get("geometry")
                if geometry is None and entry.get("path"):
                    geometry = mesh_preview.load_dae_geometry(Path(str(entry["path"])), cache_dir)
            except Exception:
                geometry = None
            geometries.append(geometry)
        instances = payload.get("instances", [])
        counts = Counter(name for instance in instances if (name := str(instance.get("mesh"))))
        ordinals = Counter()
        chunks, reused = [], 0
        for instance in instances:
            mesh = str(instance.get("mesh"))
            index = instance.get("dae")
            valid = isinstance(index, int) and 0 <= index < len(files)
            geometry = geometries[index] if valid else None
            source = files[index] if valid else {}
            entry = {**source, "path": None, "geometry": geometry}
            local = {**instance, "dae": 0}
            key = ("mesh", id(geometry), str(source.get("zip") or ""), str(source.get("dae_path") or ""),
                   counts[mesh], ordinals[mesh], pickle.dumps(local, protocol=5))
            alias = mesh_preview.preview_instance_name(
                mesh, str(instance.get("instance_ref") or ""), counts[mesh], ordinals[mesh] + 1,
            )
            chunk, hit = self._chunk(key, {"dae_files": [entry], "instances": [local]}, geometry,
                                     alias_default=mesh, alias_assigned=alias,
                                     _mesh_counts={mesh: counts[mesh]}, _mesh_ordinals={mesh: ordinals[mesh]})
            chunks.append(chunk)
            reused += hit
            # 2026-11-08: Missing nodes never consume an ordinal in build_scene;
            # far-away resolved nodes do, even when all triangles are dropped.
            if geometry is not None and any(geometry.nodes.get(str(name)) or geometry.nodes.get(str(name).strip("_ "))
                                            for name in instance.get("node_names") or [instance.get("node") or ""]):
                ordinals[mesh] += 1
        seen_triggers = set().union(*(chunk.scene.groups for chunk in chunks)) if chunks else set()
        for box in payload.get("trigger_boxes", []) or []:
            name = mesh_preview.trigger_scene_name(box.get("id"), box.get("at"))
            if name in seen_triggers:
                continue
            chunk, hit = self._chunk(("trigger", pickle.dumps(box, protocol=5)), {"trigger_boxes": [box]})
            chunks.append(chunk)
            reused += hit
            seen_triggers.update(chunk.scene.groups)
        scene = self._assemble(payload, chunks)
        scene.assembly_stats = {"instances": len(chunks), "reused": reused, "built": len(chunks) - reused,
                                "topology_changed": not hasattr(scene, "incremental_base")}
        scene._assembly_cache = weakref.ref(self)
        self._previous, self._previous_chunks = scene, tuple(chunks)
        return scene

    def _assemble(self, payload, chunks):
        previous = self._previous
        compatible = (previous is not None and len(chunks) == len(self._previous_chunks)
                      and all(_same_layout(old.scene, new.scene) for old, new in zip(self._previous_chunks, chunks)))
        groups, modes, aliases, picks, parents = {}, {}, {}, {}, {}
        skipped, names, triggers, surfaces = [], [], [], []
        plate_winding = {}
        fitted_plate_meshes = set()
        base_groups, extra, detached = set(), set(), set()
        vertices = triangles = 0
        ranges = {name: [] for name in ARRAY_FIELDS}
        arrays = {name: getattr(previous, name) if compatible else [] for name in ARRAY_FIELDS}
        changed_meshes = set()
        triangle_chunks = []
        for index, chunk in enumerate(chunks):
            part = chunk.scene
            count = len(part.verts_converted)
            old = self._previous_chunks[index].scene if compatible else None
            for name in ARRAY_FIELDS:
                value = getattr(part, name)
                if compatible:
                    if part is old or np.array_equal(getattr(old, name), value):
                        continue
                    if not ranges[name]:
                        arrays[name] = arrays[name].copy()
                    arrays[name][vertices:vertices + count] = value
                    ranges[name].append((vertices, vertices + count))
                    changed_meshes.update(part.groups)
                elif value is not None:
                    arrays[name].append(value)
            if not compatible and len(part.triangles):
                triangle_chunks.append(part.triangles + vertices)
            for name, spans in part.groups.items():
                groups.setdefault(name, []).extend((t0 + triangles, t1 + triangles, v0 + vertices, v1 + vertices)
                                                    for t0, t1, v0, v1 in spans)
            for name, mode in part.modes.items():
                modes.setdefault(name, mode)
            # 2026-11-08: A later base-name default cannot erase an earlier
            # explicit instance alias (notably relocated counterpart rows).
            if chunk.alias_default in part.alias_to_mesh:
                aliases.setdefault(chunk.alias_default, chunk.alias_default)
            aliases.update((name, target) for name, target in part.alias_to_mesh.items()
                           if name != chunk.alias_default or name == chunk.alias_assigned)
            picks.update(part.pick_to_row)
            parents.update(part.pick_to_parent)
            skipped.extend(part.skipped)
            names.extend(part.pick_names)
            triggers.extend(part.trigger_names)
            surfaces.extend(replace(surface, first=surface.first + triangles, end=surface.end + triangles)
                            for surface in part.surfaces)
            plate_winding.update((first + triangles, winding) for first, winding in part.plate_winding.items())
            fitted_plate_meshes.update(part.fitted_plate_meshes)
            base_groups.update(part.base_groups)
            extra.update(part.extra)
            detached.update(part.detached)
            vertices += count
            triangles += len(part.triangles)
        if not compatible:
            for name in ARRAY_FIELDS:
                values = arrays[name]
                width = 2 if name in {"uvs", "uvs1"} else 3
                arrays[name] = (np.concatenate(values) if values else
                                np.zeros((0,) if name == "color_ids" else (0, width), np.float32))
        if not triangles:
            return mesh_preview.build_scene(payload)
        base_groups = {name for instance in payload.get("instances", []) if (name := str(instance.get("mesh")))} & set(groups)
        extra &= base_groups
        scene = mesh_preview.SceneData(
            **arrays, triangles=previous.triangles if compatible else
            np.concatenate(triangle_chunks) if triangle_chunks else np.zeros((0, 3), np.int32),
            groups=groups, modes=modes, label=str(payload.get("output_name") or payload.get("config_name") or ""),
            skipped=skipped, extra=extra, base_groups=base_groups, alias_to_mesh=aliases,
            pick_to_row=picks, pick_to_parent=parents, pick_names=names, trigger_names=triggers,
            detached=detached, surfaces=tuple(surfaces), plate_winding=plate_winding,
            fitted_plate_meshes=fitted_plate_meshes,
        )
        if compatible and all(getattr(previous, name) == getattr(scene, name) for name in ADDRESS_FIELDS):
            scene.incremental_base = weakref.ref(previous)
            scene.incremental_ranges = {name: _ranges(spans) for name, spans in ranges.items() if spans}
            scene.incremental_meshes = changed_meshes
        return scene
