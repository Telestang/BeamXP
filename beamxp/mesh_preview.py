"""GPU mesh preview for the hand-drive tool.

Renders a full config with every flexbody/prop at its FINAL converted
transform (the same engine-verified matrices the Blender preview uses, via
core.full_vehicle_preview_payload) inside the tkinter GUI. Rendering happens
offscreen through moderngl (OpenGL 3.3) and is blitted into a tk canvas as an
image, so no tk/OpenGL widget glue is needed. Falls back cleanly: the GUI
keeps the old bounding-box viewer when numpy/moderngl are unavailable or GL
context creation fails.

Split in three layers so the heavy parts are testable without tk:
  - DAE triangle extraction with an on-disk cache (numpy)
  - scene assembly from a preview payload (numpy arrays, worker-thread safe)
  - GLRenderer (moderngl, main-thread only) + MeshPreview tk widget
"""
from __future__ import annotations

import math
import os
import pickle
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.dae_scene import node_local_matrix as _node_local_matrix
from beamxp.preview_antialias import (
    ACCUMULATE_FRAGMENT,
    ACCUMULATE_VERTEX,
    SUBPIXEL_OFFSETS,
    frame_target,
)
from beamxp.preview_daylight import SHADOW_SHADER, WORLD_SUN
from beamxp.preview_layers import bind_layers, gpu_keys
from beamxp.preview_lighting import (
    LAYER_SHADER,
    LIGHTING_SHADER,
    RESERVED_TEXTURE_UNITS,
    layer_shader,
)
from beamxp.preview_materials import normalise
from beamxp.preview_projection_lighting import VEHICLE_LAMP_UNIT
from beamxp.preview_surfaces import (
    Surface,
    geometry_attributes,
    transform_normals,
    vertex_normals,
)
from beamxp.preview_weather import DAYLIGHT, LAMP_WEATHER, OVERCAST

GEOMETRY_CACHE_VERSION = 5  # 2026-10-28: Retain authored normals and hard edges.

UI_STALL_LOG_MS = float(os.environ.get("BEAMXP_UI_STALL_LOG_MS", "100"))


@contextmanager
def _timed_ui(label: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if elapsed_ms >= UI_STALL_LOG_MS:
            print(f"[BeamXP ui] {label} took {elapsed_ms:.1f} ms", file=sys.stderr)

MODE_COLORS = {
    "skip": (0.62, 0.64, 0.67),
    "translate": (0.36, 0.62, 0.92),
    "follow": (0.36, 0.82, 0.65),
    "mirrorPosition": (0.25, 0.78, 0.82),
    "mirror": (0.95, 0.60, 0.25),
    "mirrorStructural": (0.85, 0.45, 0.75),
    "replaceSource": (0.46, 0.75, 0.58),
    "equivalent": (0.54, 0.84, 0.40),
    "exhaustReroute": (0.64, 0.34, 0.90),
    "output": (0.95, 0.60, 0.25),
}
# A trigger nothing is moving. Deliberately NOT the meshes' grey: a box
# left behind is the failure this table exists to catch, and it has to be
# distinguishable from a mesh that is merely set to Skip.
TRIGGER_UNMOVED_COLOR = (0.90, 0.22, 0.22)
# Boxes are hollow volumes drawn around real geometry, so they are painted
# see-through -- otherwise a dashboard switch box hides the switch.
TRIGGER_OPACITY = 0.5
SELECTED_COLOR = (1.0, 0.85, 0.20)
OUTLINE_COLOR = (0.05, 0.95, 1.0)
PREVIEW_BACKGROUND = (0.075, 0.08, 0.09)
DIMMED_OPACITY = 0.25
# A left click may wobble a couple of pixels; anything past this (in canvas
# pixels) is treated as an orbit drag, not a pick.
PICK_MOVE_THRESHOLD = 4
# Geometry whose placement lands further than this from the origin is a
# hide-it-far-away modding hack; it is dropped so one hidden mesh cannot
# destroy the auto-framed camera. Keep in sync with PREVIEW_FAR_LIMIT in
# beamxp.hand_drive_core (mesh_preview stays import-independent of core).
FAR_LIMIT = 100.0
# BeamNG vehicle axes commonly place +X to the left and -Y to the front.
# The old 2.4 rad default looked from +X/+Y, so mirror that around +X.
DEFAULT_YAW = math.pi - 2.4
DEFAULT_PITCH = 0.45
FORECOURT_PITCH = 0.17


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _floats(text: str) -> np.ndarray:
    parts = text.split() if text else []
    return np.array(parts, dtype=np.float64) if parts else np.zeros(0)


def _ints(text: str) -> np.ndarray:
    parts = text.split() if text else []
    return np.array(parts, dtype=np.int64) if parts else np.zeros(0, dtype=np.int64)


def _dae_unit_scale(root: ET.Element) -> float:
    """The COLLADA asset's <unit meter="..."> factor (metres per unit).

    Some stock geometry is authored in centimetres (bolide_80s_tires.dae has
    <unit meter="0.01">); the node transforms carry no scale in that case, so
    the vertex coordinates are 100x too large unless this factor is applied.
    DAEs authored in metres report meter="1" (a no-op)."""
    for elem in root.iter():
        if _local(elem.tag) == "unit":
            try:
                value = float(elem.get("meter"))
            except (TypeError, ValueError):
                return 1.0
            return value if value > 0 else 1.0
        if _local(elem.tag) == "library_geometries":
            break  # <unit> lives in <asset> near the top; stop once past it
    return 1.0


def _geometry_arrays(geom: ET.Element) -> tuple[np.ndarray, np.ndarray] | None:
    """(positions Nx3 float32, triangles Mx3 int32) for one <geometry>."""
    sources: dict[str, np.ndarray] = {}
    vertices_pos: dict[str, str] = {}
    for elem in geom.iter():
        tag = _local(elem.tag)
        if tag == "source":
            for arr in elem:
                if _local(arr.tag) == "float_array":
                    sources[elem.get("id") or ""] = _floats(arr.text)
        elif tag == "vertices":
            for inp in elem:
                if _local(inp.tag) == "input" and inp.get("semantic") == "POSITION":
                    vertices_pos[elem.get("id") or ""] = (inp.get("source") or "").lstrip("#")

    tri_lists: list[np.ndarray] = []
    positions: np.ndarray | None = None
    base = 0
    all_positions: list[np.ndarray] = []
    for prim in geom.iter():
        tag = _local(prim.tag)
        if tag not in ("triangles", "polylist", "polygons"):
            continue
        pos_source = None
        pos_offset = 0
        max_offset = 0
        for inp in prim:
            if _local(inp.tag) != "input":
                continue
            offset = int(inp.get("offset") or 0)
            max_offset = max(max_offset, offset)
            if inp.get("semantic") == "VERTEX":
                pos_offset = offset
                pos_source = vertices_pos.get((inp.get("source") or "").lstrip("#"))
            elif inp.get("semantic") == "POSITION" and pos_source is None:
                pos_offset = offset
                pos_source = (inp.get("source") or "").lstrip("#")
        if pos_source is None or pos_source not in sources:
            continue
        verts = sources[pos_source].reshape(-1, 3)
        stride = max_offset + 1
        p_texts = [child.text or "" for child in prim if _local(child.tag) == "p"]
        if not p_texts:
            continue
        idx = _ints(" ".join(p_texts))
        if idx.size == 0:
            continue
        idx = idx.reshape(-1, stride)[:, pos_offset]
        if tag == "triangles":
            tris = idx.reshape(-1, 3)
        else:
            vcount_el = next((c for c in prim if _local(c.tag) == "vcount"), None)
            if vcount_el is None:
                tris = idx.reshape(-1, 3)
            else:
                vcounts = _ints(vcount_el.text)
                tris_list = []
                cursor = 0
                for count in vcounts:
                    count = int(count)
                    if count >= 3:
                        poly = idx[cursor : cursor + count]
                        for k in range(1, count - 1):
                            tris_list.append((poly[0], poly[k], poly[k + 1]))
                    cursor += count
                if not tris_list:
                    continue
                tris = np.array(tris_list, dtype=np.int64)
        all_positions.append(verts)
        tri_lists.append(tris + base)
        base += len(verts)
    if not tri_lists:
        return None
    positions = np.vstack(all_positions).astype(np.float32)
    triangles = np.vstack(tri_lists).astype(np.int32)
    return positions, triangles


@dataclass
class DaeGeometry:
    """Triangle geometry of one DAE, addressable by node name."""

    geoms: dict[str, tuple[np.ndarray, np.ndarray]]
    # node alias -> list of (world matrix 4x4, geometry id) covering the
    # node's whole subtree (child nodes included, matrices composed)
    nodes: dict[str, list[tuple[np.ndarray, str]]]
    # node alias -> the node's OWN composed world matrix (needed to derotate
    # prop geometry: the engine drops the node ROTATION for props)
    node_matrices: dict[str, np.ndarray]
    uvs: dict = field(default_factory=dict)
    symbols: dict = field(default_factory=dict)
    node_bindings: dict = field(default_factory=dict)
    normals: dict = field(default_factory=dict)


def derotated_matrix(matrix: np.ndarray) -> np.ndarray:
    """Translation + per-axis scale of a node matrix, rotation removed.

    This is how the engine sees a PROP mesh's node transform: the node
    rotation is discarded (props get their rotation from baseRotationGlobal
    every frame), the translation is the pivot, and scale is kept
    (steeringwheels.DAE nodes carry 0.01 uniform scale)."""
    out = np.eye(4)
    scales = np.linalg.norm(matrix[:3, :3], axis=0)
    out[0, 0], out[1, 1], out[2, 2] = scales
    out[:3, 3] = matrix[:3, 3]
    return out


def parse_dae_geometry(path: Path) -> DaeGeometry:
    tree = ET.parse(path)
    return geometry_from_root(tree.getroot())


def geometry_from_root(root: ET.Element) -> DaeGeometry:
    """2026-11-18: Share composed, metre-scaled geometry with trigger attachment."""
    geoms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    uvs, symbols, normals = {}, {}, {}
    for geom in root.iter():
        if _local(geom.tag) == "geometry":
            arrays = geometry_attributes(geom)
            if arrays is not None:
                gid = geom.get("id") or ""
                geoms[gid], uvs[gid], symbols[gid] = arrays[:2], arrays[2], arrays[3]
                normals[gid] = arrays[4]

    nodes: dict[str, list[tuple[np.ndarray, str]]] = {}
    node_matrices: dict[str, np.ndarray] = {}
    node_bindings = {}
    material_names = {e.get("id"): e.get("name") or e.get("id", "")
                      for e in root.iter() if _local(e.tag) == "material"}

    def walk(node: ET.Element, parent_matrix: np.ndarray):
        world = parent_matrix @ _node_local_matrix(node)
        collected: list[tuple[np.ndarray, str]] = []
        bindings = []
        for child in node:
            tag = _local(child.tag)
            if tag == "instance_geometry":
                gid = (child.get("url") or "").lstrip("#")
                if gid in geoms:
                    collected.append((world, gid))
                    materials = {}
                    for entry in child.iter():
                        if _local(entry.tag) == "instance_material":
                            target = entry.get("target", "").lstrip("#")
                            uv_set = next((int(e.get("input_set", "0")) for e in entry
                                           if _local(e.tag) == "bind_vertex_input" and e.get("input_semantic") == "TEXCOORD"), 0)
                            materials[entry.get("symbol", "")] = (material_names.get(target, target), uv_set)
                    bindings.append(materials)
            elif tag == "node":
                child_entries, child_bindings = walk(child, world)
                collected.extend(child_entries)
                bindings.extend(child_bindings)
        for alias in {node.get("id") or "", node.get("name") or ""}:
            alias = alias.strip()
            if not alias:
                continue
            for candidate in (alias, alias.strip("_ ")):
                if candidate and candidate not in nodes:
                    nodes[candidate] = collected
                    node_matrices[candidate] = world
                    node_bindings[candidate] = bindings
        return collected, bindings

    unit = _dae_unit_scale(root)
    root_matrix = np.diag([unit, unit, unit, 1.0])  # cm->m for cm-authored DAEs
    for elem in root.iter():
        if _local(elem.tag) == "visual_scene":
            for child in elem:
                if _local(child.tag) == "node":
                    walk(child, root_matrix)
            break
    return DaeGeometry(geoms=geoms, nodes=nodes, node_matrices=node_matrices, normals=normals,
                       uvs=uvs, symbols=symbols, node_bindings=node_bindings)


_geometry_memory_cache: dict[tuple, DaeGeometry] = {}


def _read_cached_geometry(pickle_path, stamp):
    try:
        with pickle_path.open("rb") as handle:
            payload = pickle.load(handle)
            if payload["stamp"] == stamp:
                return payload["data"]
            # 2026-12-01: Older preview pickles recorded path, modification
            # time and size. Its last metadata change must predate the pickle.
            if payload["stamp"] == stamp[:4] and stamp[4] <= os.fstat(handle.fileno()).st_mtime_ns:
                return payload["data"]
    except Exception:
        # 2026-12-01: An unreadable or incompatible pickle is a cache miss.
        pass
    return None


def _publish_geometry(pickle_path, stamp, data):
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=pickle_path.parent, prefix=".bx-",
                                         suffix=".pending", delete=False) as handle:
            pending = Path(handle.name)
            pickle.dump({"stamp": stamp, "data": data}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(pending, pickle_path)
    except Exception:
        # 2026-12-01: The parsed mesh remains usable if caching is unavailable.
        pass
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def load_dae_geometry(path: Path, cache_dir: Path | None = None, *, retain=True) -> DaeGeometry:
    path = Path(path)
    try:
        stat = path.stat()
        stamp = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, GEOMETRY_CACHE_VERSION,
                 stat.st_ctime_ns, stat.st_ino)
    except OSError:
        stamp = None
    key = (str(path.resolve()), stamp)
    cached = _geometry_memory_cache.get(key)
    if cached is not None:
        return cached
    # 2026-10-26: Replacing a source should not retain its superseded geometry.
    for previous in list(_geometry_memory_cache):
        if previous[0] == key[0]:
            _geometry_memory_cache.pop(previous, None)

    data = None
    if cache_dir is not None and stamp is not None:
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)[:60]
        pickle_path = cache_dir / f"{stem}_{stat.st_size}.meshpkl"
        data = _read_cached_geometry(pickle_path, stamp)
        if data is None:
            # 2026-12-01: Source preview, trigger fitting and export can overlap.
            # Recheck after acquiring a cold shape so only one process parses it.
            with ExitStack() as stack:
                try:
                    stack.enter_context(preparation_lock(cache_dir / ".locks", pickle_path.stem))
                except OSError:
                    pass
                else:
                    data = _read_cached_geometry(pickle_path, stamp)
                    if data is None:
                        data = parse_dae_geometry(path)
                        _publish_geometry(pickle_path, stamp, data)
    if data is None:
        data = parse_dae_geometry(path)
    if retain:
        _geometry_memory_cache[key] = data
    return data


@dataclass
class SceneData:
    """Assembled world-space geometry for one config, ready for GL upload."""

    verts_converted: np.ndarray  # (N,3) float32
    verts_stock: np.ndarray  # (N,3) float32
    triangles: np.ndarray  # (M,3) int32
    color_ids: np.ndarray  # (N,) float32 palette index
    # addressable name -> list of (tri_start, tri_end, vert_start, vert_end).
    # Base mesh names address all rendered placements of that mesh. Duplicate
    # placement aliases use stable payload refs to address one table selection.
    groups: dict[str, list[tuple[int, int, int, int]]]
    modes: dict[str, str]
    label: str = ""
    skipped: list[str] = field(default_factory=list)
    # Meshes injected on top of the config's own part set (selected-but-
    # inactive parts shown temporarily); excluded from "active" bookkeeping.
    extra: set[str] = field(default_factory=set)
    base_groups: set[str] = field(default_factory=set)
    alias_to_mesh: dict[str, str] = field(default_factory=dict)
    pick_to_row: dict[str, str] = field(default_factory=dict)
    pick_to_parent: dict[str, str] = field(default_factory=dict)
    pick_names: list[str] = field(default_factory=list)
    # Group names of the drawn trigger boxes, so the app can tell a box
    # apart from a mesh when one is clicked.
    trigger_names: list[str] = field(default_factory=list)
    # 2026-10-25: instance groups kept out of their mesh's group (relocated
    # Equivalent Parts clones); drawn whenever that mesh is, never selected
    # with it.
    detached: set[str] = field(default_factory=set)
    # 2026-10-26: Immutable source references for preparation after scene upload.
    texture_sources: tuple = ()
    uvs: np.ndarray | None = None
    uvs1: np.ndarray | None = None
    surfaces: tuple[Surface, ...] = ()
    texture_payload: dict = field(default_factory=dict)
    texture_uv_scope: dict = field(default_factory=dict)
    normals_converted: np.ndarray | None = None
    normals_stock: np.ndarray | None = None
    # 2026-11-25: First triangle of each fitted plate surface -> whether its
    # converted and stock transforms reverse the COLLADA winding, respectively.
    plate_winding: dict[int, tuple[bool, bool]] = field(default_factory=dict)
    fitted_plate_meshes: set[str] = field(default_factory=set)

    def set_plate_winding_from_stock(self, name, mirrored):
        winding = self.plate_winding.copy()
        for first, end, _, _ in self.groups.get(name, ()):
            for start, (_, stock) in self.plate_winding.items():
                if first <= start < end:
                    winding[start] = (stock ^ mirrored, stock)
        self.plate_winding = winding

    @property
    def triangle_count(self) -> int:
        return len(self.triangles)


TRIGGER_SCENE_PREFIX = "trig"


def trigger_scene_name(trigger_id: object, at: object) -> str:
    """The scene/group name for one trigger box.

    Deliberately the same string the Triggers table uses for its row id, so a
    picked box maps straight back to its row with no extra bookkeeping.
    """
    values = tuple(at) if isinstance(at, (list, tuple)) else (0.0, 0.0, 0.0)
    return "|".join([TRIGGER_SCENE_PREFIX, str(trigger_id), *(str(v) for v in values)])


MODE_PALETTE_ORDER = [
    "skip",
    "translate",
    "mirrorPosition",
    "mirror",
    "mirrorStructural",
    "replaceSource",
    "equivalent",
    "output",
    "exhaustReroute",
]

# A trigger box is coloured by the transform it will receive, using the same
# palette the meshes use -- except when nothing is moving it, which gets its
# own red rather than borrowing the meshes' grey.
MODE_PALETTE_INDEX = {mode: index for index, mode in enumerate(MODE_PALETTE_ORDER)}
TRIGGER_UNMOVED_INDEX = len(MODE_PALETTE_ORDER)
SELECTED_INDEX = TRIGGER_UNMOVED_INDEX + 1


def trigger_palette_index(action: object) -> int:
    """Palette slot for a trigger box, from the transform it will receive.

    "skip", or no answer at all, both mean the box stays where it was -- the
    thing worth seeing at a glance -- so both go red rather than borrowing
    the grey a skipped MESH wears.
    """
    name = str(action or "")
    if name in ("", "skip"):
        return TRIGGER_UNMOVED_INDEX
    return MODE_PALETTE_INDEX.get(name, TRIGGER_UNMOVED_INDEX)


def preview_instance_name(mesh_name, instance_ref, count, ordinal):
    """2026-11-08: Full and fragment assembly share the same picking identity."""
    return instance_ref if instance_ref and count > 1 else f"{mesh_name}@@{ordinal}" if count > 1 else mesh_name


def build_scene(payload: dict, cache_dir: Path | None = None, *, _mesh_counts=None, _mesh_ordinals=None,
                _fragment=False) -> SceneData:
    """Assemble a SceneData from a full-vehicle preview payload.

    Pure numpy - safe to run on a worker thread; GL upload happens later on
    the tk main thread."""
    dae_files = payload.get("dae_files", [])
    geometries: list[DaeGeometry | None] = []
    for entry in dae_files:
        path = entry.get("path")
        try:
            geometries.append(entry.get("geometry") or (load_dae_geometry(Path(str(path)), cache_dir) if path else None))
        except Exception:
            geometries.append(None)

    verts_conv: list[np.ndarray] = []
    verts_stock: list[np.ndarray] = []
    tris: list[np.ndarray] = []
    color_ids: list[np.ndarray] = []
    uv_chunks, uv1_chunks, surfaces = [], [], []
    plate_winding = {}
    fitted_plate_meshes = set()
    normals_conv, normals_stock = [], []
    groups: dict[str, list[tuple[int, int, int, int]]] = {}
    modes: dict[str, str] = {}
    skipped: list[str] = []
    extra: set[str] = set()
    # 2026-11-08: Fragment assembly supplies the full scene's instance counts
    # and preceding ordinal, preserving exactly the same picking identities.
    mesh_counts: dict[str, int] = dict(_mesh_counts or {})
    if _mesh_counts is None:
        for inst in payload.get("instances", []):
            mesh_name = str(inst.get("mesh"))
            if mesh_name:
                mesh_counts[mesh_name] = mesh_counts.get(mesh_name, 0) + 1
    mesh_ordinals: dict[str, int] = dict(_mesh_ordinals or {})
    pick_names: list[str] = []
    detached: set[str] = set()
    alias_to_mesh: dict[str, str] = {}
    pick_to_row: dict[str, str] = {}
    pick_to_parent: dict[str, str] = {}
    vert_base = 0
    tri_base = 0

    for inst in payload.get("instances", []):
        dae_index = inst.get("dae")
        geometry = geometries[dae_index] if isinstance(dae_index, int) and 0 <= dae_index < len(geometries) else None
        if geometry is None:
            skipped.append(str(inst.get("mesh")))
            continue
        node_entries = None
        node_own_matrix = None
        node_bindings = []
        source_node = ""
        for candidate in inst.get("node_names") or [inst.get("node") or ""]:
            candidate = str(candidate)
            for name in (candidate, candidate.strip("_ ")):
                node_entries = geometry.nodes.get(name)
                if node_entries:
                    node_own_matrix = geometry.node_matrices.get(name)
                    node_bindings = geometry.node_bindings.get(name, [])
                    source_node = name
                    break
            if node_entries:
                break
        if not node_entries:
            skipped.append(str(inst.get("mesh")))
            continue
        if node_own_matrix is not None:
            if inst.get("kind") == "prop":
                # props render from node-LOCAL geometry: the engine discards the
                # node's rotation (baseRotationGlobal supplies it instead), keeps
                # translation (pivot) and scale; re-root the subtree accordingly
                rebase = derotated_matrix(node_own_matrix) @ np.linalg.inv(node_own_matrix)
            elif inst.get("keep_node_translation", True):
                # 2026-11-30: Indexed flexbody row matrices already map from
                # the authored scene frame through BeamNG's rigid bind pose.
                rebase = np.eye(4)
            else:
                # Matrix-less legacy entries retain the translation fallback.
                rebase = np.eye(4)
                rebase[:3, 3] = -node_own_matrix[:3, 3]
            node_entries = [(rebase @ mat, gid) for mat, gid in node_entries]
        matrix_conv = np.asarray(inst["matrix"], dtype=np.float64).reshape(4, 4)
        stock_flat = inst.get("stock_matrix") or inst["matrix"]
        matrix_stock = np.asarray(stock_flat, dtype=np.float64).reshape(4, 4)
        mode = str(inst.get("mode") or "skip")
        mesh_name = str(inst.get("mesh"))
        ordinal = mesh_ordinals.get(mesh_name, 0) + 1
        mesh_ordinals[mesh_name] = ordinal
        instance_ref = str(inst.get("instance_ref") or "")
        instance_name = preview_instance_name(mesh_name, instance_ref, mesh_counts.get(mesh_name, 0), ordinal)
        # 2026-10-25: a relocated clone can share its source mesh with another
        # placement. Keep it out of that mesh's group; a supplied row_mesh
        # identifies the Swap Mesh row controlling this placement instead.
        relocated = bool(inst.get("relocated"))
        if not relocated:
            modes.setdefault(mesh_name, mode)
        modes.setdefault(instance_name, mode)
        alias_to_mesh.setdefault(mesh_name, mesh_name)
        alias_to_mesh[instance_name] = mesh_name
        row_mesh = str(inst.get("row_mesh") or "")
        if row_mesh:
            # 2026-10-25: a relocation can share its source mesh with another
            # part while answering to the opposite Swap Mesh row. Its mapping
            # must not redirect the other part's base mesh selection.
            if not relocated:
                pick_to_row[mesh_name] = row_mesh
            pick_to_row[instance_name] = row_mesh
            if relocated:
                alias_to_mesh[instance_name] = row_mesh
        row_parent_mesh = str(inst.get("row_parent_mesh") or "")
        if row_parent_mesh:
            pick_to_parent[mesh_name] = row_parent_mesh
            pick_to_parent[instance_name] = row_parent_mesh
        if inst.get("extra"):
            extra.add(mesh_name)
        try:
            palette_index = MODE_PALETTE_ORDER.index(str(inst.get("preview_mode") or mode))
        except ValueError:
            palette_index = 0

        inst_vert_start = vert_base
        inst_tri_start = tri_base
        draw_entries = []
        plate_entry_windings = []
        mirror_position_stock_points = []
        for entry_index, (node_matrix, gid) in enumerate(node_entries):
            verts, triangles = geometry.geoms[gid]
            full_conv = matrix_conv @ node_matrix
            full_stock = matrix_stock @ node_matrix
            if (
                np.linalg.norm(full_conv[:3, 3]) > FAR_LIMIT
                or np.linalg.norm(full_stock[:3, 3]) > FAR_LIMIT
            ):
                continue
            verts64 = verts.astype(np.float64)
            stock = verts64 @ full_stock[:3, :3].T + full_stock[:3, 3]
            if mode == "mirrorPosition":
                mirror_position_stock_points.append(stock)
                conv = stock
            else:
                conv = verts64 @ full_conv[:3, :3].T + full_conv[:3, 3]
            entry_bindings = node_bindings[entry_index] if entry_index < len(node_bindings) else {}
            normals = getattr(geometry, "normals", {}).get(gid)
            if normals is None:
                normals = vertex_normals(verts, triangles)
            draw_matrix = full_stock if mode == "mirrorPosition" else full_conv
            nc = transform_normals(normals, draw_matrix)
            ns = transform_normals(normals, full_stock)
            if inst.get("plate_side"):
                stock_reversed = bool(np.linalg.det(full_stock[:3, :3]) < 0)
                converted_reversed = bool(np.linalg.det(draw_matrix[:3, :3]) < 0)
                plate_entry_windings.append((converted_reversed, stock_reversed))
            draw_entries.append((conv, stock, triangles, gid, entry_bindings, nc, ns))
        if mode == "mirrorPosition" and mirror_position_stock_points:
            stock_points = np.vstack(mirror_position_stock_points)
            center_x = float((stock_points[:, 0].min() + stock_points[:, 0].max()) * 0.5)
            delta = np.array([-2.0 * center_x, 0.0, 0.0], dtype=np.float64)
            draw_entries = [(conv + delta, stock, triangles, gid, bindings, nc, ns) for conv, stock, triangles, gid, bindings, nc, ns in draw_entries]
        # 2026-10-25: an instance only one view has (an Equivalent Parts part
        # the stock tree lacks, or the stock part a relocation replaces)
        # collapses to a point in the other: zero-area triangles draw nothing.
        view = str(inst.get("view") or "")
        if view in ("converted", "stock"):
            draw_entries = [
                (conv, np.repeat(conv[:1], len(conv), axis=0), triangles, gid, bindings, nc, ns) if view == "converted"
                else (np.repeat(stock[:1], len(stock), axis=0), stock, triangles, gid, bindings, nc, ns)
                for conv, stock, triangles, gid, bindings, nc, ns in draw_entries
            ]
        for index, (conv, stock, triangles, gid, bindings, nc, ns) in enumerate(draw_entries):
            uv = np.zeros((len(conv), 2), dtype=np.float32)
            uv1 = geometry.uvs.get(gid, {}).get(1, np.zeros_like(uv))
            for first, end, symbol in geometry.symbols.get(gid, ()):
                if plate_entry_windings:
                    plate_winding[tri_base + first] = plate_entry_windings[index]
                material, uv_set = bindings.get(symbol, (symbol, 0))
                material = next((target for original, target in inst.get("material_overrides", {}).items()
                                 if normalise(original) == normalise(material)), material)
                authored_uvs = geometry.uvs.get(gid, {}).get(uv_set)
                if authored_uvs is not None:
                    indices = np.unique(triangles[first:end])
                    uv[indices] = authored_uvs[indices]
                source = dae_files[dae_index]
                surfaces.append(Surface(str(source.get("zip") or ""), str(source.get("dae_path") or ""),
                                        str(inst.get("material_source_node") or source_node), symbol, material, tri_base + first, tri_base + end, instance_name,
                                        inst.get("plate_side", "")))
            uv_chunks.append(uv)
            uv1_chunks.append(uv1)
            normals_conv.append(nc)
            normals_stock.append(ns)
            verts_conv.append(conv.astype(np.float32))
            verts_stock.append(stock.astype(np.float32))
            tris.append(triangles.astype(np.int32) + vert_base)
            color_ids.append(np.full(len(conv), float(palette_index), dtype=np.float32))
            vert_base += len(conv)
            tri_base += len(triangles)
        if tri_base == inst_tri_start:
            # every node entry was dropped (hidden far away) - no group span
            skipped.append(mesh_name)
            continue
        span = (inst_tri_start, tri_base, inst_vert_start, vert_base)
        if inst.get("plate_side") and not inst.get("extra"):
            fitted_plate_meshes.add(row_mesh or mesh_name)
        if not relocated:
            groups.setdefault(mesh_name, []).append(span)
        elif row_mesh:
            groups.setdefault(row_mesh, []).append(span)
        else:
            detached.add(instance_name)
        # 2026-10-25: A lone relocation keeps the base mesh's pick identity,
        # but still needs a span when no controlling Swap Mesh row exists.
        if instance_name != mesh_name or (relocated and not row_mesh):
            groups.setdefault(instance_name, []).append(span)
        pick_names.append(instance_name)

    # Trigger boxes are drawn from their node frame rather than loaded from a
    # DAE, because a trigger has no mesh -- it is three node references and an
    # offset. They join the same buffers as everything else, so selection and
    # picking come for free; the colour is the transform the box will receive,
    # which is what makes a wrong answer visible in the viewport.
    trigger_names: list[str] = []
    for box in payload.get("trigger_boxes", []) or []:
        # Each trigger carries its own surface: a box is eight corners, a
        # sphere a small tessellated ball. Drawing every one as a cube
        # overstated the spheres by their corners, which on a 15 mm dashboard
        # switch is most of what you can see.
        vertices = box.get("vertices") or []
        face_list = box.get("faces") or []
        if len(vertices) < 3 or not face_list:
            continue
        row_id = trigger_scene_name(box.get("id"), box.get("at"))
        if row_id in groups:
            continue
        stock_vertices = box.get("vertices_stock") or vertices
        if len(stock_vertices) != len(vertices):
            stock_vertices = vertices
        points = np.asarray(vertices, dtype=np.float32)
        stock_points = np.asarray(stock_vertices, dtype=np.float32)
        faces = np.asarray(face_list, dtype=np.int32) + vert_base
        # The action is what will actually happen to the box; mode is the
        # user's answer, which older payloads carry on its own.
        palette_index = trigger_palette_index(
            box.get("action") if box.get("action") is not None else box.get("mode")
        )
        # Converted and original placements, the same pair every mesh carries,
        # so the Original layout toggle moves the boxes with the geometry.
        verts_conv.append(points)
        verts_stock.append(stock_points)
        uv_chunks.append(np.zeros((len(points), 2), dtype=np.float32))
        uv1_chunks.append(np.zeros((len(points), 2), dtype=np.float32))
        normals_conv.append(vertex_normals(points, np.asarray(face_list, dtype=np.int32)))
        normals_stock.append(vertex_normals(stock_points, np.asarray(face_list, dtype=np.int32)))
        tris.append(faces)
        color_ids.append(np.full(len(points), float(palette_index), dtype=np.float32))
        span = (tri_base, tri_base + len(faces), vert_base, vert_base + len(points))
        groups.setdefault(row_id, []).append(span)
        modes[row_id] = str(box.get("mode") or "")
        pick_names.append(row_id)
        trigger_names.append(row_id)
        vert_base += len(points)
        tri_base += len(faces)

    base_groups = set(mesh_counts) & set(groups)
    if not _fragment:
        extra &= base_groups
    if not tris:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        empty = SceneData(empty3, empty3, np.zeros((0, 3), dtype=np.int32), np.zeros(0, dtype=np.float32), {}, {})
        if _fragment:
            # 2026-11-08: A dropped instance still contributes diagnostics and
            # identities when other instances make the complete scene nonempty.
            empty.modes, empty.skipped = modes, skipped
            empty.alias_to_mesh, empty.pick_to_row, empty.pick_to_parent = alias_to_mesh, pick_to_row, pick_to_parent
            empty.extra = extra
        return empty

    return SceneData(
        verts_converted=np.vstack(verts_conv),
        verts_stock=np.vstack(verts_stock),
        triangles=np.vstack(tris),
        color_ids=np.concatenate(color_ids),
        groups=groups,
        modes=modes,
        label=str(payload.get("output_name") or payload.get("config_name") or ""),
        skipped=skipped,
        extra=extra,
        base_groups=base_groups,
        alias_to_mesh=alias_to_mesh,
        pick_to_row=pick_to_row,
        pick_to_parent=pick_to_parent,
        pick_names=pick_names,
        trigger_names=trigger_names,
        detached=detached,
        uvs=np.vstack(uv_chunks),
        uvs1=np.vstack(uv1_chunks),
        surfaces=tuple(surfaces),
        plate_winding=plate_winding,
        fitted_plate_meshes=fitted_plate_meshes,
        normals_converted=np.vstack(normals_conv),
        normals_stock=np.vstack(normals_stock),
    )


VERTEX_SHADER = """
#version 330
uniform mat4 mvp;
uniform mat4 view;
uniform mat4 shadow_matrix;
in vec3 in_pos;
in vec3 in_normal;
in float in_color;
in float in_selected;
in float in_dimmed;
in vec2 in_uv;
in vec2 in_uv1;
out vec3 v_viewpos;
out vec3 world_position;
out vec3 shadow_coord;
out vec3 v_normal;
out float v_color;
out float v_selected;
out float v_dimmed;
out vec2 v_uv;
out vec2 v_uv1;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    shadow_coord = (shadow_matrix * vec4(in_pos, 1.0)).xyz * .5 + .5;
    v_viewpos = (view * vec4(in_pos, 1.0)).xyz;
    world_position = in_pos;
    v_normal = mat3(view) * in_normal;
    v_color = in_color;
    v_selected = in_selected;
    v_dimmed = in_dimmed;
    v_uv = in_uv;
    v_uv1 = in_uv1;
}
"""

_FRAGMENT_TEMPLATE = """
#version 330
uniform vec3 palette[PALETTE_SIZE];
uniform vec3 background;
uniform float dimmed_opacity;
uniform float alpha_scale;
uniform bool diagnostic_transparency;
uniform float transparency_distance;
uniform sampler2D albedo;
uniform bool use_texture;
uniform bool pending_texture;
uniform float alpha_cutoff;
in vec3 v_viewpos;
in vec3 v_normal;
in float v_color;
in float v_selected;
in float v_dimmed;
in vec2 v_uv;
in vec2 v_uv1;
layout(location = 0) out vec4 frag;
layout(location = 1) out float optical_depth;
// LAYER_FUNCTIONS
// LIGHTING_FUNCTIONS
void main() {
    vec3 normal = normalize(cross(dFdx(v_viewpos), dFdy(v_viewpos)));
    // 2026-11-15: Smooth the diagnostic shell without changing normal shading.
    if (diagnostic_transparency) normal = unit_vector(v_normal, normal);
    float diffuse = abs(normal.z);                       // headlight
    float rim = pow(1.0 - abs(normal.z), 2.0) * 0.10;
    int index = clamp(int(v_color + 0.5), 0, PALETTE_LAST);
    float selected = clamp(v_selected, 0.0, 1.0);
    float dimmed = clamp(v_dimmed, 0.0, 1.0) * (1.0 - selected);
    // Selection does not repaint the object: it keeps its mode colour and
    // is marked by the outline pass instead, so "what is this part set to"
    // stays readable while it is selected.
    vec4 texel = use_texture ? material_texel() : vec4(pending_texture ? vec3(0.52) : palette[index], 1.0);
    if (use_texture && texel.a < alpha_cutoff) discard;
    vec3 base = texel.rgb;
    vec3 color = base * (0.38 + 0.62 * diffuse) + rim;
    if (use_texture && layer_count > 0) {
        vec3 smooth_normal = unit_vector(v_normal, normal);
        if (dot(smooth_normal, -v_viewpos) < 0.0) smooth_normal = -smooth_normal;
        color = material_lighting(base, smooth_normal);
    } else if (forecourt_daylight && (!pending_texture || weather != 0)) {
        vec3 n = unit_vector(v_normal, normal);
        if (dot(n, -v_viewpos) < 0.) n = -n;
        vec3 irradiance = sky_power * daylight_fill(n) + direct_power * .43 * max(dot(n, sun_view), 0.)
                          / dot(sun_view, up_view) * direct_visibility();
        if (street_count > 0) irradiance += street_fill(n);
        if (lamp_count > baked_lamp_count) irradiance += projected_diffuse(transpose(mat3(view)) * n);
        color = use_texture ? base * irradiance : base * pow(irradiance, vec3(1./2.2));
    }
    if (use_texture) {
        color = mix(1.055 * pow(max(color, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055,
                    color * 12.92, lessThanEqual(color, vec3(0.0031308)));
    }
    // Dimmed (out-of-filter) parts recede toward the background but stay solid.
    color = mix(background, color, mix(1.0, dimmed_opacity, dimmed));
    float alpha = clamp(alpha_scale * texel.a, 0.0, 1.0);
    optical_depth = 0.0;
    if (diagnostic_transparency) {
        // 2026-11-15: Positive, camera-relative weights favour the near shell
        // without depending on vehicle size or triangle submission order.
        float depth = max(-v_viewpos.z / transparency_distance, 0.01);
        float weight = clamp(1.0 / pow(depth, 4.0), 0.01, 32.0);
        frag = vec4(color * alpha, alpha) * weight;
        optical_depth = -log(max(1.0 - alpha, 0.00001));
    } else {
        frag = vec4(color, alpha_scale * texel.a);
    }
}
"""

# 2026-11-01: Keep shader bounds aligned with the transform palette as new
# preview-only colours are added; the last entry is the selection colour.
_FRAGMENT_TEMPLATE = _FRAGMENT_TEMPLATE.replace("PALETTE_SIZE", str(SELECTED_INDEX + 1)).replace(
    "PALETTE_LAST", str(TRIGGER_UNMOVED_INDEX))

LINE_VERTEX_SHADER = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec3 in_rgb;
out vec3 v_rgb;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_rgb = in_rgb;
}
"""

LINE_FRAGMENT_SHADER = """
#version 330
in vec3 v_rgb;
out vec4 frag;
void main() { frag = vec4(v_rgb, 1.0); }
"""

# Selection outline: the selected triangles' edges, drawn after the geometry
# with depth testing off so the wireframe reads through whatever is in front
# of it. It marks the selection on its own -- the surface keeps its mode
# colour, so "what is this part set to" stays readable while it is selected.
OUTLINE_VERTEX_SHADER = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); }
"""

# Object-ID picking: each visible mesh gets a unique integer id (1..N, 0 =
# background) encoded into the 8-bit RGB channels of an offscreen buffer. The
# clicked pixel is read back and decoded to recover the mesh.
PICK_VERTEX_SHADER = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in float in_id;
in vec2 in_uv;
in vec2 in_uv1;
flat out float v_id;
out vec2 v_uv;
out vec2 v_uv1;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_id = in_id;
    v_uv = in_uv;
    v_uv1 = in_uv1;
}
"""

_PICK_FRAGMENT_TEMPLATE = """
#version 330
flat in float v_id;
in vec2 v_uv;
in vec2 v_uv1;
uniform sampler2D albedo;
uniform bool use_texture;
uniform float alpha_cutoff;
out vec4 frag;
// LAYER_FUNCTIONS
void main() {
    if (use_texture && material_texel().a < alpha_cutoff) discard;
    int id = int(v_id + 0.5);
    frag = vec4(
        float(id & 0xFF) / 255.0,
        float((id >> 8) & 0xFF) / 255.0,
        float((id >> 16) & 0xFF) / 255.0,
        1.0
    );
}
"""

# 2026-10-27: Share UV-aware material opacity with the picking pass.
_FRAGMENT_TEMPLATE = _FRAGMENT_TEMPLATE.replace("// LIGHTING_FUNCTIONS", SHADOW_SHADER + LIGHTING_SHADER)
FRAGMENT_SHADER = _FRAGMENT_TEMPLATE.replace("// LAYER_FUNCTIONS", LAYER_SHADER)
PICK_FRAGMENT_SHADER = _PICK_FRAGMENT_TEMPLATE.replace("// LAYER_FUNCTIONS", LAYER_SHADER)

OUTLINE_FRAGMENT_SHADER = """
#version 330
uniform vec3 color;
out vec4 frag;
void main() { frag = vec4(color, 1.0); }
"""


def visible_group_names(
    scene: SceneData,
    mesh_names,
    triggers_visible: bool = True,
) -> set[str]:
    """Which scene groups belong in the index buffer.

    Trigger boxes are added regardless of the mesh filter. That filter is
    driven by the parts table, which has no row for a trigger, so filtering
    boxes through it leaves every one of them unindexed -- drawn nowhere, and
    invisible however far you zoom in.
    """
    names = set(mesh_names or ())
    # 2026-10-25: a detached instance (a relocated clone) is in no row's group,
    # so it is shown whenever the mesh it renders is.
    names.update(name for name in scene.detached if scene.alias_to_mesh.get(name) in names)
    if triggers_visible:
        names.update(scene.trigger_names)
    return names


def _perspective(fov_deg: float, aspect: float, znear: float, zfar: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    out = np.zeros((4, 4), dtype=np.float64)
    out[0, 0] = f / max(aspect, 1e-6)
    out[1, 1] = f
    out[2, 2] = (zfar + znear) / (znear - zfar)
    out[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    out[3, 2] = -1.0
    return out


class GLRenderer:
    """Offscreen moderngl renderer; must be used from a single thread."""

    def __init__(self) -> None:
        import moderngl

        self._moderngl = moderngl
        self.ctx = moderngl.create_standalone_context()
        self.material_samplers = min(80, self.ctx.info["GL_MAX_TEXTURE_IMAGE_UNITS"] - RESERVED_TEXTURE_UNITS)
        layers = layer_shader(self.material_samplers)
        self._aa_program = self.ctx.program(vertex_shader=ACCUMULATE_VERTEX, fragment_shader=ACCUMULATE_FRAGMENT)
        self._aa_vao = self.ctx.vertex_array(self._aa_program, [])
        self.prog = self.ctx.program(
            vertex_shader=VERTEX_SHADER,
            fragment_shader=_FRAGMENT_TEMPLATE.replace("// LAYER_FUNCTIONS", layers),
        )
        self.line_prog = self.ctx.program(vertex_shader=LINE_VERTEX_SHADER, fragment_shader=LINE_FRAGMENT_SHADER)
        self.outline_prog = self.ctx.program(
            vertex_shader=OUTLINE_VERTEX_SHADER,
            fragment_shader=OUTLINE_FRAGMENT_SHADER,
        )
        self.pick_prog = self.ctx.program(
            vertex_shader=PICK_VERTEX_SHADER,
            fragment_shader=_PICK_FRAGMENT_TEMPLATE.replace("// LAYER_FUNCTIONS", layers),
        )
        from beamxp.preview_texture_renderer import TextureRenderer

        self.textures = TextureRenderer(self)
        self.dealership = None
        self.bloom = None
        from beamxp.preview_structures import StructureRenderer
        self.structures = StructureRenderer(self)
        from beamxp.preview_transparency import DiagnosticTransparency
        self.transparency = DiagnosticTransparency(self)
        bind_layers(self.prog, None, {})
        self.prog["lamp_cookies"].value = VEHICLE_LAMP_UNIT + 1
        bind_layers(self.pick_prog, None, {})
        self._vbo_uv = None
        self._vbo_uv1 = None
        self._vbo_normal_conv = self._vbo_normal_stock = None
        palette = (
            [MODE_COLORS[m] for m in MODE_PALETTE_ORDER]
            + [TRIGGER_UNMOVED_COLOR, SELECTED_COLOR]
        )
        self.prog["palette"].write(np.asarray(palette, dtype=np.float32).tobytes())
        self.prog["background"].write(np.asarray(PREVIEW_BACKGROUND, dtype=np.float32).tobytes())
        self.prog["dimmed_opacity"].value = DIMMED_OPACITY
        self.prog["alpha_scale"].value = 1.0
        self.outline_prog["color"].write(np.asarray(OUTLINE_COLOR, dtype=np.float32).tobytes())
        self.size = (0, 0)
        self.samples = 4
        self._frame_resources = ExitStack()
        self._fbo_ms = None
        self._fbo = None
        self._display_fbo = None
        self.scene: SceneData | None = None
        self._vbo_conv = None
        self._vbo_stock = None
        self._vbo_color = None
        self._vbo_selected = None
        self._vbo_dimmed = None
        self._ibo = None
        self._ibo_outline = None
        self._ibo_trigger = None
        self._vbo_pickid = None
        self._vao_conv = None
        self._vao_stock = None
        self._vao_outline_conv = None
        self._vao_trigger_conv = None
        self._vao_trigger_stock = None
        self._vao_outline_stock = None
        self._vao_pick_conv = None
        self._vao_pick_stock = None
        self._vao_pick_trigger_conv = None
        self._vao_pick_trigger_stock = None
        self._vao_trigger_outline_conv = None
        self._vao_trigger_outline_stock = None
        self._ibo_trigger_outline = None
        self._trigger_outline_index_count = 0
        self._pick_names: list[str] = []
        self._pick_fbo = None
        self._pick_size = (0, 0)
        self._index_count = 0
        self._outline_index_count = 0
        self._trigger_index_count = 0
        self._selected_names: set[str] = set()
        self._dimmed_names: set[str] = set()
        self._selection_scene = self._dimmed_scene = None
        self._visible_names: set[str] | None = None
        # Trigger boxes ignore the parts filter; this is their own switch.
        self._triggers_visible = True
        self._grid_vao = None
        self._grid_count = 0
        self._build_grid()

    def _build_grid(self) -> None:
        lines: list[tuple[float, float, float, float, float, float]] = []
        colors: list[tuple[float, float, float]] = []
        extent = 4
        base = (0.235, 0.25, 0.27)
        for i in range(-extent, extent + 1):
            shade = (0.30, 0.32, 0.35) if i == 0 else base
            lines.append((i, -extent, 0.0, i, extent, 0.0))
            colors.extend([shade, shade])
            lines.append((-extent, i, 0.0, extent, i, 0.0))
            colors.extend([shade, shade])
        axes = [
            ((0, 0, 0), (0.8, 0, 0), (0.85, 0.35, 0.35)),
            ((0, 0, 0), (0, 0.8, 0), (0.35, 0.75, 0.45)),
            ((0, 0, 0), (0, 0, 0.8), (0.40, 0.60, 0.85)),
        ]
        verts: list[float] = []
        rgb: list[float] = []
        for x1, y1, z1, x2, y2, z2 in lines:
            verts.extend((x1, y1, z1, x2, y2, z2))
        for color in colors:
            rgb.extend(color)
        for start, end, color in axes:
            verts.extend(start)
            verts.extend(end)
            rgb.extend(color)
            rgb.extend(color)
        data = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
        rgb_arr = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
        vbo = self.ctx.buffer(np.hstack([data, rgb_arr]).astype(np.float32).tobytes())
        self._grid_vao = self.ctx.vertex_array(self.line_prog, [(vbo, "3f 3f", "in_pos", "in_rgb")])
        self._grid_count = len(data)

    def upload_scene(self, scene: SceneData) -> None:
        with _timed_ui("GLRenderer.upload_scene"):
            if self._update_scene_buffers(scene):
                return
            self._visibility_scene = None
            self.textures.clear_scene()
            for attr in (
                "_vbo_conv",
                "_vbo_stock",
                "_vbo_color",
                "_vbo_selected",
                "_vbo_dimmed",
                "_vbo_pickid",
                "_vbo_uv",
                "_vbo_uv1",
                "_vbo_normal_conv", "_vbo_normal_stock",
                "_ibo",
                "_ibo_outline",
                "_ibo_trigger",
                # 2026-11-07: Trigger outlines also belong to the replaced
                # scene; retaining them leaked GL resources on every rebuild.
                "_ibo_trigger_outline",
                "_vao_conv",
                "_vao_stock",
                "_vao_outline_conv",
                "_vao_trigger_conv",
                "_vao_trigger_stock",
                "_vao_outline_stock",
                "_vao_pick_conv",
                "_vao_pick_stock",
                "_vao_pick_trigger_conv",
                "_vao_pick_trigger_stock",
                "_vao_trigger_outline_conv",
                "_vao_trigger_outline_stock",
            ):
                buf = getattr(self, attr)
                if buf is not None:
                    buf.release()
                    setattr(self, attr, None)
            self.scene = scene
            self._pick_names = []
            if scene.triangle_count == 0:
                self._vao_conv = self._vao_stock = None
                self._index_count = 0
                return
            self._vbo_conv = self.ctx.buffer(scene.verts_converted.tobytes())
            self._vbo_stock = self.ctx.buffer(scene.verts_stock.tobytes())
            self._vbo_color = self.ctx.buffer(scene.color_ids.tobytes())
            uv = scene.uvs if scene.uvs is not None else np.zeros((len(scene.color_ids), 2), np.float32)
            self._vbo_uv = self.ctx.buffer(uv.tobytes())
            uv1 = scene.uvs1 if scene.uvs1 is not None else np.zeros_like(uv)
            self._vbo_uv1 = self.ctx.buffer(uv1.tobytes())
            nc = scene.normals_converted if scene.normals_converted is not None else vertex_normals(scene.verts_converted, scene.triangles)
            ns = scene.normals_stock if scene.normals_stock is not None else vertex_normals(scene.verts_stock, scene.triangles)
            self._vbo_normal_conv = self.ctx.buffer(nc.astype(np.float32).tobytes())
            self._vbo_normal_stock = self.ctx.buffer(ns.astype(np.float32).tobytes())
            self._vbo_selected = self.ctx.buffer(np.zeros(len(scene.color_ids), dtype=np.float32).tobytes())
            self._vbo_dimmed = self.ctx.buffer(np.zeros(len(scene.color_ids), dtype=np.float32).tobytes())
            self._ibo = self.ctx.buffer(scene.triangles.tobytes())
            self._ibo_outline = self.ctx.buffer(reserve=4)
            self._ibo_trigger = self.ctx.buffer(reserve=4)
            layout = [
                (self._vbo_conv, "3f", "in_pos"),
                (self._vbo_normal_conv, "3f", "in_normal"),
                (self._vbo_color, "1f", "in_color"),
                (self._vbo_selected, "1f", "in_selected"),
                (self._vbo_dimmed, "1f", "in_dimmed"),
                (self._vbo_uv, "2f", "in_uv"),
                (self._vbo_uv1, "2f", "in_uv1"),
            ]
            self._vao_conv = self.ctx.vertex_array(self.prog, layout, index_buffer=self._ibo)
            layout_stock = [
                (self._vbo_stock, "3f", "in_pos"),
                (self._vbo_normal_stock, "3f", "in_normal"),
                (self._vbo_color, "1f", "in_color"),
                (self._vbo_selected, "1f", "in_selected"),
                (self._vbo_dimmed, "1f", "in_dimmed"),
                (self._vbo_uv, "2f", "in_uv"),
                (self._vbo_uv1, "2f", "in_uv1"),
            ]
            self._vao_stock = self.ctx.vertex_array(self.prog, layout_stock, index_buffer=self._ibo)
            self.textures.create_scene(scene, layout, layout_stock)
            # Same vertices, same program: only the index buffer differs, so
            # the trigger boxes can be drawn as their own pass.
            self._vao_trigger_conv = self.ctx.vertex_array(
                self.prog, layout, index_buffer=self._ibo_trigger
            )
            self._vao_trigger_stock = self.ctx.vertex_array(
                self.prog, layout_stock, index_buffer=self._ibo_trigger
            )
            self._vao_outline_conv = self.ctx.vertex_array(
                self.outline_prog,
                [(self._vbo_conv, "3f", "in_pos")],
                index_buffer=self._ibo_outline,
            )
            self._vao_outline_stock = self.ctx.vertex_array(
                self.outline_prog,
                [(self._vbo_stock, "3f", "in_pos")],
                index_buffer=self._ibo_outline,
            )
            # Per-vertex pick id: one rendered placement -> id k+1, so duplicate
            # mesh placements can be picked as mesh@@1 / mesh@@2 table rows.
            self._pick_names = list(scene.pick_names or scene.base_groups or scene.groups.keys())
            pick_ids = np.zeros(len(scene.color_ids), dtype=np.float32)
            for index, name in enumerate(self._pick_names):
                for _t0, _t1, v0, v1 in scene.groups.get(name, ()):
                    pick_ids[v0:v1] = float(index + 1)
            self._vbo_pickid = self.ctx.buffer(pick_ids.tobytes())
            self._vao_pick_conv = self.ctx.vertex_array(
                self.pick_prog,
                [(self._vbo_conv, "3f", "in_pos"), (self._vbo_pickid, "1f", "in_id"), (self._vbo_uv, "2f", "in_uv"), (self._vbo_uv1, "2f", "in_uv1")],
                index_buffer=self._ibo,
            )
            self._vao_pick_stock = self.ctx.vertex_array(
                self.pick_prog,
                [(self._vbo_stock, "3f", "in_pos"), (self._vbo_pickid, "1f", "in_id"), (self._vbo_uv, "2f", "in_uv"), (self._vbo_uv1, "2f", "in_uv1")],
                index_buffer=self._ibo,
            )
            # Trigger boxes live in their own index buffer for the translucent
            # pass, so picking needs its own VAOs over that buffer too --
            # otherwise the boxes are drawn but not clickable.
            self._vao_pick_trigger_conv = self.ctx.vertex_array(
                self.pick_prog,
                [(self._vbo_conv, "3f", "in_pos"), (self._vbo_pickid, "1f", "in_id"), (self._vbo_uv, "2f", "in_uv"), (self._vbo_uv1, "2f", "in_uv1")],
                index_buffer=self._ibo_trigger,
            )
            self._vao_pick_trigger_stock = self.ctx.vertex_array(
                self.pick_prog,
                [(self._vbo_stock, "3f", "in_pos"), (self._vbo_pickid, "1f", "in_id"), (self._vbo_uv, "2f", "in_uv"), (self._vbo_uv1, "2f", "in_uv1")],
                index_buffer=self._ibo_trigger,
            )
            self._ibo_trigger_outline = self.ctx.buffer(reserve=4)
            self._vao_trigger_outline_conv = self.ctx.vertex_array(
                self.outline_prog,
                [(self._vbo_conv, "3f", "in_pos")],
                index_buffer=self._ibo_trigger_outline,
            )
            self._vao_trigger_outline_stock = self.ctx.vertex_array(
                self.outline_prog,
                [(self._vbo_stock, "3f", "in_pos")],
                index_buffer=self._ibo_trigger_outline,
            )
            self._index_count = scene.triangle_count * 3
            self._outline_index_count = 0
            self._trigger_outline_index_count = 0
            self._selected_names = set()
            self._dimmed_names = set()
            self._selection_scene = self._dimmed_scene = scene
            self._visible_names = None
            self.textures.create_pick_scene()

    def set_selection(self, mesh_names: set[str]) -> None:
        if self.scene is None or self._vbo_selected is None:
            return
        names = set(mesh_names)
        if self._selection_scene is self.scene and names == self._selected_names:
            return
        self._write_flag_changes(self._vbo_selected, self._selected_names, names)
        self._selected_names, self._selection_scene = names, self.scene
        self._rebuild_outline_indices()

    def set_dimmed(self, mesh_names: set[str]) -> None:
        if self.scene is None or self._vbo_dimmed is None:
            return
        names = set(mesh_names)
        if self._dimmed_scene is self.scene and names == self._dimmed_names:
            return
        self._write_flag_changes(self._vbo_dimmed, self._dimmed_names, names)
        self._dimmed_names, self._dimmed_scene = names, self.scene

    @staticmethod
    def _coalesced_ranges(ranges, limit=64):
        merged = []
        for start, end in sorted(ranges):
            if start >= end:
                continue
            if merged and start <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(end, merged[-1][1])
            else:
                merged.append((start, end))
        # 2026-11-08: Sparse differences must not produce thousands of tiny
        # GL calls. Adjacent batches may include unchanged rows at this bound.
        if len(merged) > limit:
            step = (len(merged) + limit - 1) // limit
            merged = [(merged[index][0], merged[min(index + step, len(merged)) - 1][1])
                      for index in range(0, len(merged), step)]
        return tuple(merged)

    @classmethod
    def _different_ranges(cls, before, after):
        if before is after:
            return ()
        changed = before != after
        if changed.ndim > 1:
            changed = np.any(changed, axis=tuple(range(1, changed.ndim)))
        indices = np.flatnonzero(changed)
        if not len(indices):
            return ()
        gaps = np.flatnonzero(np.diff(indices) > 1)
        return cls._coalesced_ranges(zip(indices[np.r_[0, gaps + 1]], indices[np.r_[gaps, len(indices) - 1]] + 1))

    def _write_flag_changes(self, buffer, before, after):
        ranges = self._coalesced_ranges((v0, v1) for name in before ^ after
                                       for _, _, v0, v1 in self.scene.groups.get(name, ()))
        # 2026-11-08: Mesh/instance aliases can overlap. Recreate each touched
        # span from the remaining selection, so clearing an alias keeps its twin.
        selected = [(v0, v1) for name in after for _, _, v0, v1 in self.scene.groups.get(name, ())]
        for start, end in ranges:
            flags = np.zeros(end - start, dtype=np.float32)
            for v0, v1 in selected:
                lo, hi = max(start, v0), min(end, v1)
                if lo < hi:
                    flags[lo - start:hi - start] = 1.
            buffer.write(flags.tobytes(), offset=start * flags.dtype.itemsize)

    def _name_visible(self, name: str) -> bool:
        if self.scene is None:
            return True
        # Asked before the "no filter yet" shortcut: the boxes have their own
        # switch, so a hidden one must not pick up an outline just because the
        # mesh filter has not been set.
        if name in self.scene.trigger_names:
            return self._triggers_visible
        if self._visible_names is None:
            return True
        mesh = self.scene.alias_to_mesh.get(name, name)
        row = self.scene.pick_to_row.get(name, "")
        return name in self._visible_names or mesh in self._visible_names or row in self._visible_names

    def set_triggers_visible(self, visible: bool) -> None:
        self._triggers_visible = bool(visible)
        self.set_visible(self._visible_names)

    def set_visible(self, mesh_names: set[str] | None) -> None:
        """None -> everything visible; otherwise rebuild the index buffer.

        Trigger boxes are exempt from the mesh filter. It is driven by the
        parts table, which has no row for a trigger, so filtering them by it
        would leave every box permanently unindexed and therefore invisible.
        """
        with _timed_ui("GLRenderer.set_visible"):
            if self.scene is None or self._ibo is None:
                return
            names = set(mesh_names) if mesh_names is not None else None
            if (getattr(self, "_visibility_scene", None) is self.scene and self._visible_names == names
                    and getattr(self, "_visibility_triggers", None) == self._triggers_visible):
                return
            self._visibility_scene, self._visibility_triggers = self.scene, self._triggers_visible
            self._visible_names = names
            triggers = set(self.scene.trigger_names)
            if mesh_names is None:
                mesh_visible = set(self.scene.groups) - triggers
            else:
                mesh_visible = visible_group_names(self.scene, mesh_names, False)

            def gather(names) -> np.ndarray:
                spans = [
                    self.scene.triangles[t0:t1]
                    for name in names
                    for (t0, t1, _v0, _v1) in self.scene.groups.get(name, ())
                ]
                return np.vstack(spans) if spans else np.zeros((0, 3), dtype=np.int32)

            triangles = gather(mesh_visible - triggers)
            trigger_triangles = (
                gather(triggers) if self._triggers_visible
                else np.zeros((0, 3), dtype=np.int32)
            )
            trigger_lines = np.zeros((0,), dtype=np.int32)
            if trigger_triangles.size:
                trigger_lines = trigger_triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1).astype(np.int32)
            for buffer, data, attr in (
                (self._ibo, triangles, "_index_count"),
                (self._ibo_trigger, trigger_triangles, "_trigger_index_count"),
                (self._ibo_trigger_outline, trigger_lines, "_trigger_outline_index_count"),
            ):
                buffer.orphan(max(data.nbytes, 4))
                if data.nbytes:
                    buffer.write(data.tobytes())
                setattr(self, attr, data.size)
            self._rebuild_outline_indices()
            self.textures.set_visible(mesh_visible - triggers)

    def _update_scene_buffers(self, scene):
        # 2026-11-08: Stable-address geometry updates write changed row ranges.
        # Worker hints apply only to their exact displayed base; a stale worker
        # falls back to comparing the current scene before writing any bytes.
        previous = self.scene
        if previous is None or previous is scene or not scene.triangle_count:
            return False
        fields = (("verts_converted", "_vbo_conv"), ("verts_stock", "_vbo_stock"),
                  ("color_ids", "_vbo_color"), ("uvs", "_vbo_uv"), ("uvs1", "_vbo_uv1"),
                  ("normals_converted", "_vbo_normal_conv"), ("normals_stock", "_vbo_normal_stock"))
        for name, buffer in fields:
            before, after = getattr(previous, name), getattr(scene, name)
            if (before is None or after is None or before.shape != after.shape or before.dtype != after.dtype
                    or getattr(self, buffer) is None):
                return False
        hints = getattr(scene, "incremental_ranges", None)
        from weakref import ReferenceType
        base = getattr(scene, "incremental_base", None)
        if isinstance(base, ReferenceType):
            base = base()
        trusted = (base is previous and isinstance(hints, dict)
                   and set(hints) <= {name for name, _ in fields})
        ranges = {}
        if trusted:
            try:
                for name, entries in hints.items():
                    entries = tuple(entries)
                    count = len(getattr(scene, name))
                    if any(not isinstance(value, (int, np.integer)) for row in entries for value in row):
                        raise ValueError("invalid vertex range")
                    if any(not 0 <= start <= end <= count for start, end in entries):
                        raise ValueError("invalid vertex range")
                    ranges[name] = self._coalesced_ranges(entries)
                meshes = set(scene.incremental_meshes)
            except (AttributeError, TypeError, ValueError):
                trusted = False
        if not trusted:
            if any(getattr(previous, name) != getattr(scene, name) for name in (
                    "groups", "base_groups", "alias_to_mesh", "pick_to_row", "pick_to_parent",
                    "pick_names", "trigger_names", "detached")):
                return False
            if not np.array_equal(previous.triangles, scene.triangles):
                return False
            ranges = {name: self._different_ranges(getattr(previous, name), getattr(scene, name))
                      for name, _ in fields}
            # 2026-11-30: Display handedness can change when corrected UVs or
            # normals arrive on a surface whose vertices stayed in place.
            moved = self._coalesced_ranges(span for name, _ in fields if name != "color_ids" for span in ranges[name])
            meshes = {name for name, spans in scene.groups.items()
                      if any(v0 < end and start < v1 for _, _, v0, v1 in spans for start, end in moved)}
        for name, buffer in fields:
            values = getattr(scene, name)
            stride = values.dtype.itemsize * int(np.prod(values.shape[1:]))
            for start, end in ranges.get(name, ()):
                getattr(self, buffer).write(values[start:end].tobytes(), offset=int(start * stride))
        if getattr(self, "_visibility_scene", None) is previous:
            self._visibility_scene = scene
        if self._selection_scene is previous:
            self._selection_scene = scene
        if self._dimmed_scene is previous:
            self._dimmed_scene = scene
        self.textures.reposition(scene, meshes)
        self.scene = scene
        return True

    def _rebuild_outline_indices(self) -> None:
        if self.scene is None or self._ibo_outline is None:
            return
        edge_chunks: list[np.ndarray] = []
        for name in self._selected_names:
            if not self._name_visible(name):
                continue
            for t0, t1, _v0, _v1 in self.scene.groups.get(name, ()):
                tris = self.scene.triangles[t0:t1]
                if not len(tris):
                    continue
                edge_chunks.append(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1))
        indices = np.concatenate(edge_chunks).astype(np.int32) if edge_chunks else np.zeros(0, dtype=np.int32)
        self._ibo_outline.orphan(max(indices.nbytes, 4))
        if indices.nbytes:
            self._ibo_outline.write(indices.tobytes())
        self._outline_index_count = len(indices)

    def _ensure_fbo(self, width: int, height: int, *, hdr: bool) -> None:
        # 2026-12-09: The lamp shader can return values above display white.
        # Preserve them through glass and the MSAA resolve for the bloom pass.
        dtype = "f2" if hdr else "f1"
        if ((width, height) == self.size and self._fbo is not None
                and self._fbo.color_attachments[0].dtype == dtype):
            return
        if self._fbo is not None:
            # 2026-12-08: ModernGL restores the current binding while creating
            # a framebuffer. Unbind the old size before its GL name is freed.
            self.ctx.detect_framebuffer(0).use()
        self.transparency.release()
        self._frame_resources.close()
        self.size = (0, 0)
        size = (width, height)
        self._fbo_ms = None
        with ExitStack() as resources:
            for samples in (4, 2):
                if samples > min(self.samples, self.ctx.max_samples):
                    continue
                try:
                    self._fbo_ms = frame_target(self.ctx, resources, size, samples=samples, dtype=dtype)
                    break
                except self._moderngl.Error:
                    continue
            self._fbo = frame_target(self.ctx, resources, size, texture=True, depth=self._fbo_ms is None, dtype=dtype)
            self._display_fbo = None
            self._frame_resources = resources.pop_all()
        self.size = size

    def _compute_view_proj(self, width, height, target, yaw, pitch, distance, subpixel=(0., 0.)):
        """Use the centred camera for picking and offset it for refinement samples."""
        cos_pitch = math.cos(pitch)
        eye = np.array(
            [
                target[0] + distance * cos_pitch * math.sin(yaw),
                target[1] - distance * cos_pitch * math.cos(yaw),
                target[2] + distance * math.sin(pitch),
            ]
        )
        forward = np.asarray(target, dtype=np.float64) - eye
        forward /= np.linalg.norm(forward) or 1.0
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, up)
        norm = np.linalg.norm(right)
        if norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        else:
            right /= norm
        true_up = np.cross(right, forward)
        view = np.eye(4)
        view[0, :3] = right
        view[1, :3] = true_up
        view[2, :3] = -forward
        view[:3, 3] = -view[:3, :3] @ eye
        proj = _perspective(45.0, width / height, max(distance * 0.01, 0.01), max(distance * 40.0, 50.0))
        proj[0, 2] -= 2. * subpixel[0] / width
        proj[1, 2] -= 2. * subpixel[1] / height
        mvp = (proj @ view).astype(np.float32)
        return view, proj, mvp

    def _view_dealership(self, show_textures, show_dealership):
        if not (show_textures and show_dealership and self.scene is not None and self.scene.triangle_count):
            return None
        if self.dealership is None:
            from beamxp.preview_dealership import DealershipRenderer, load_forecourt
            self.dealership = DealershipRenderer(self.ctx, load_forecourt())
        return self.dealership

    def render(
        self,
        width: int,
        height: int,
        *,
        target: tuple[float, float, float],
        yaw: float,
        pitch: float,
        distance: float,
        show_stock: bool = False,
        show_textures: bool = False,
        show_dealership: bool = True,
        show_structures: bool = False,
        show_proposals: bool = False,
        background: tuple[float, float, float] = PREVIEW_BACKGROUND,
        refinement_sample: int = 0,
        clean: bool = False,
    ):
        """Return the centred frame at 0. Samples 1–4 refine that same view in order."""
        from PIL import Image

        width = max(16, int(width))
        height = max(16, int(height))
        structures = show_structures and self.structures.model is not None
        bloom_enabled = show_textures and self.scene is not None and (clean or not structures)
        self._ensure_fbo(width, height, hdr=bloom_enabled)
        if refinement_sample == 1:
            if self._display_fbo is None:
                self._display_fbo = frame_target(self.ctx, self._frame_resources, self.size, depth=False)
            self.ctx.copy_framebuffer(self._display_fbo, self._fbo)

        offset = SUBPIXEL_OFFSETS[refinement_sample - 1] if refinement_sample else (0., 0.)
        view, projection, mvp = self._compute_view_proj(width, height, target, yaw, pitch, distance, offset)

        fbo = self._fbo_ms or self._fbo
        fbo.use()
        self.ctx.viewport = (0, 0, width, height)
        self.prog["dimmed_opacity"].value = 1.0 if clean else DIMMED_OPACITY
        self.prog["background"].write(np.asarray(background, dtype=np.float32).tobytes())
        self.ctx.enable(self._moderngl.DEPTH_TEST)
        self.ctx.disable(self._moderngl.CULL_FACE)
        # Standard src-alpha over-blending so the half see-through trigger pass
        # blends over what is already in the buffer instead of replacing it.
        self.ctx.enable(self._moderngl.BLEND)
        self.ctx.blend_func = (self._moderngl.SRC_ALPHA, self._moderngl.ONE_MINUS_SRC_ALPHA)

        fbo.depth_mask = True
        dealership = self._view_dealership(show_textures, show_dealership)
        lighting = LAMP_WEATHER.get(self.textures.state, DAYLIGHT) if dealership is not None else DAYLIGHT
        shadows = None
        if dealership is not None:
            if self._index_count and lighting is not OVERCAST:
                shadows = dealership.vehicle_shadows(self, show_stock, fbo)
            dealership.draw(self.scene, mvp, self._index_count / (3 * self.scene.triangle_count),
                            shadows=shadows, lighting=lighting, state=self.textures.state, original=show_stock, renderer=self)
            dealership.draw_sky(lighting, view, projection)
        else:
            self.ctx.clear(*background, 1.0)
            self.line_prog["mvp"].write(mvp.T.copy().tobytes())
            if self._grid_vao is not None and not clean:
                self._grid_vao.render(mode=self._moderngl.LINES)

        vao = self._vao_stock if show_stock else self._vao_conv
        self.prog["use_texture"].value = False
        self.prog["alpha_scale"].value = 1.0
        if vao is not None and self._index_count:
            if dealership is not None:
                if shadows is not None:
                    shadows.bind(self.prog)
                self.prog["forecourt_daylight"].value = True
                lighting.bind(self.prog)
                dealership.projections.bind(self.prog, VEHICLE_LAMP_UNIT)
                dealership.projections.bind_street(self.prog, view)
                self.prog["sun_view"].value = tuple(view[:3, :3] @ WORLD_SUN)
                self.prog["up_view"].value = tuple(view[:3, 2])
            else:
                self.prog["forecourt_daylight"].value = False
            self.prog["mvp"].write(mvp.T.copy().tobytes())
            self.prog["view"].write(view.astype(np.float32).T.copy().tobytes())
            if structures and not clean:
                with self.transparency.surfaces(fbo, distance) as translucent_fbo:
                    if show_textures:
                        self.textures.render(show_stock, view, translucent_fbo, diagnostic=True)
                    else:
                        vao.render(mode=self._moderngl.TRIANGLES, vertices=self._index_count)
            elif show_textures:
                self.textures.render(show_stock, view, fbo)
            else:
                vao.render(mode=self._moderngl.TRIANGLES, vertices=self._index_count)
        self.prog["use_texture"].value = False
        self.prog["alpha_scale"].value = 1.0

        self.prog["forecourt_daylight"].value = False
        # Trigger boxes last and half see-through, with depth writes off. Last
        # so they blend over the geometry they surround rather than depending
        # on buffer order; writes off so two overlapping boxes cannot reject
        # each other, and so a box never hides a mesh behind it.
        trigger_vao = self._vao_trigger_stock if show_stock else self._vao_trigger_conv
        triggers = not clean and trigger_vao is not None and self._trigger_index_count
        lines = not clean and (self._trigger_outline_index_count or self._outline_index_count or structures)
        if bloom_enabled:
            from beamxp.preview_bloom import PreviewBloom

            if self.bloom is None:
                self.bloom = PreviewBloom(self.ctx)
            if self._fbo_ms is not None:
                self.ctx.copy_framebuffer(self._fbo, fbo)
            # 2026-12-09: Overlays need the original multisample depth. An
            # ordinary photo can finish on the resolved colour target directly.
            if not (triggers or lines):
                fbo = self._fbo
            self.bloom.draw(self._fbo, fbo, self._frame_resources, lighting)
        if triggers:
            if self.prog.get("mvp", None) is not None:
                self.prog["mvp"].write(mvp.T.copy().tobytes())
                self.prog["view"].write(view.astype(np.float32).T.copy().tobytes())
            self.prog["alpha_scale"].value = TRIGGER_OPACITY
            fbo.depth_mask = False
            trigger_vao.render(mode=self._moderngl.TRIANGLES, vertices=self._trigger_index_count)
            fbo.depth_mask = True
            self.prog["alpha_scale"].value = 1.0
        if lines:
            # 2026-12-06: Inspection lines show through the vehicle, while a
            # foreground roof or wall occludes them exactly like the bodywork.
            if dealership is None:
                self.ctx.disable(self._moderngl.DEPTH_TEST)
            elif self._index_count and not structures:
                # 2026-12-06: Diagnostic surfaces and triggers leave yard depth intact.
                fbo.color_mask = (False, False, False, False)
                try:
                    fbo.clear(depth=1.)
                    dealership.draw(self.scene, mvp, occlusion_only=True)
                finally:
                    fbo.color_mask = (True, True, True, True)
                    fbo.use()
            fbo.depth_mask = False
            line_width = self.ctx.line_width
            try:
                self._draw_inspection_lines(mvp, show_stock, structures, width, height, show_proposals,
                                            update_hover=not refinement_sample)
            finally:
                self.ctx.line_width = line_width
                fbo.depth_mask = True
                self.ctx.enable(self._moderngl.DEPTH_TEST)
        if fbo is self._fbo_ms:
            self.ctx.copy_framebuffer(self._fbo, self._fbo_ms)
        result = self._fbo
        if refinement_sample:
            result = self._display_fbo
            result.use()
            self._fbo.color_attachments[0].use(0)
            self._aa_program["weight"].value = 1. / (refinement_sample + 1)
            self._aa_vao.render(vertices=3)
            if refinement_sample < len(SUBPIXEL_OFFSETS):
                return None
        data = result.read(components=3)
        return Image.frombytes("RGB", (width, height), data, "raw", "RGB", 0, -1)

    def _draw_inspection_lines(self, mvp, show_stock, structures, width, height, show_proposals, *, update_hover):
        trigger = self._vao_trigger_outline_stock if show_stock else self._vao_trigger_outline_conv
        selected = self._vao_outline_stock if show_stock else self._vao_outline_conv
        for vao, count, line_width, color in (
            (trigger, self._trigger_outline_index_count, 1.5, (1., 0., 0.)),
            (selected, self._outline_index_count, 2.5, OUTLINE_COLOR),
        ):
            if vao is None or not count:
                continue
            try:
                self.ctx.line_width = line_width
            except Exception:
                pass
            self.outline_prog["color"].write(np.asarray(color, dtype=np.float32).tobytes())
            self.outline_prog["mvp"].write(mvp.T.copy().tobytes())
            vao.render(mode=self._moderngl.LINES, vertices=count)
        if structures:
            aliases = self.scene.alias_to_mesh if self.scene is not None else {}
            selection = {aliases.get(name, name) for name in self._selected_names}
            visible = ({aliases.get(name, name) for name in visible_group_names(self.scene, self._visible_names, False)}
                       if self.scene is not None and self._visible_names is not None else None)
            self.structures.draw(mvp, width, height, selection, show_stock, visible, show_proposals, update_hover)

    def _ensure_pick_fbo(self, width: int, height: int) -> None:
        if self._pick_fbo is not None and self._pick_size == (width, height):
            return
        if self._pick_fbo is not None:
            self._pick_fbo.release()
        # Single-sample: ids must never be blended/averaged across parts.
        self._pick_fbo = self.ctx.framebuffer(
            color_attachments=[self.ctx.renderbuffer((width, height))],
            depth_attachment=self.ctx.depth_renderbuffer((width, height)),
        )
        self._pick_size = (width, height)

    def pick(
        self,
        x: int,
        y: int,
        *,
        width: int,
        height: int,
        target: tuple[float, float, float],
        yaw: float,
        pitch: float,
        distance: float,
        show_stock: bool = False,
        show_textures: bool = False,
        show_dealership: bool = True,
    ) -> str | None:
        """Return the mesh name under canvas pixel (x, y), or None for empty
        space. Only currently VISIBLE geometry is drawn into the pick buffer
        (the pick VAOs share the visible index buffers), so hidden/soloed-out
        parts are never selectable. Meshes and trigger boxes are separate
        buffers and both are drawn. x, y use tk canvas coords (top-left)."""
        width = max(16, int(width))
        height = max(16, int(height))
        if not (0 <= x < width and 0 <= y < height):
            return None
        vao = self._vao_pick_stock if show_stock else self._vao_pick_conv
        trigger_vao = (
            self._vao_pick_trigger_stock if show_stock else self._vao_pick_trigger_conv
        )
        drawable = (vao is not None and self._index_count) or (
            trigger_vao is not None and self._trigger_index_count
        )
        if not drawable or not self._pick_names:
            return None

        _view, _proj, mvp = self._compute_view_proj(width, height, target, yaw, pitch, distance)
        self._ensure_pick_fbo(width, height)
        self._pick_fbo.use()
        self.ctx.viewport = (0, 0, width, height)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)  # id 0 == background
        self.ctx.enable(self._moderngl.DEPTH_TEST)
        self.ctx.disable(self._moderngl.CULL_FACE)
        self.ctx.disable(self._moderngl.BLEND)
        self._pick_fbo.depth_mask = True
        dealership = self._view_dealership(show_textures, show_dealership)
        if dealership is not None:
            dealership.draw(self.scene, mvp, occlusion_only=True)
        self.pick_prog["mvp"].write(mvp.T.copy().tobytes())
        self.pick_prog["use_texture"].value = False
        if vao is not None and self._index_count:
            if show_textures:
                self.textures.render(show_stock, _view, self._pick_fbo, picking=True)
            else:
                vao.render(mode=self._moderngl.TRIANGLES, vertices=self._index_count)
        # Solid for picking even though it is drawn see-through: a box you can
        # see in front of a mesh is a box you expect to be able to click.
        if trigger_vao is not None and self._trigger_index_count:
            trigger_vao.render(
                mode=self._moderngl.TRIANGLES, vertices=self._trigger_index_count
            )

        # tk canvas y is top-down; the GL framebuffer is bottom-up.
        flipped_y = height - 1 - y
        raw = self._pick_fbo.read(viewport=(x, flipped_y, 1, 1), components=3, alignment=1)
        pick_id = raw[0] | (raw[1] << 8) | (raw[2] << 16)
        if pick_id <= 0 or pick_id > len(self._pick_names):
            return None
        name = self._pick_names[pick_id - 1]
        if self.scene is not None:
            return self.scene.pick_to_row.get(name, name)
        return name


def create_renderer() -> GLRenderer:
    """Raise on any GL/driver problem so callers can fall back."""
    return GLRenderer()


class MeshPreview:
    """tk widget: GPU-rendered final-transform preview of one config.

    Exposes the same set_visible_ids/set_selected_ids API the old
    bounding-box viewer had (ids are mesh names), plus show_scene()."""

    def __init__(self, parent, *, diagnostics=None) -> None:
        import tkinter as tk
        from tkinter import ttk

        self._tk = tk
        self.frame = tk.Frame(parent, borderwidth=0, highlightthickness=0)
        self.renderer = create_renderer()  # raises -> caller falls back
        self.scene: SceneData | None = None
        self.visible_ids: set[str] | None = None
        self.selected_ids: set[str] = set()
        self.dimmed_ids: set[str] = set()
        self.show_stock = False
        self.show_textures = False
        self.show_structures = False
        self.show_proposals = False
        self.on_structure_toggle = None
        self._structure_snapshot = None
        self._texture_upload_generation = 0
        self._texture_materials = ()
        self._correction_status = "Preparing textures"
        self._texture_pending = False
        self._texture_uploading = False
        self.on_texture_activity = None
        self.on_texture_progress = None
        self.triggers_visible = True
        self.status_text = "no config previewed yet"
        self._scene_seen_before = False
        self._reset_camera = None
        self._forecourt_future = None
        self._forecourt_upload = None
        self._forecourt_timer = None

        self.target = (0.0, 0.0, 0.6)
        self.yaw = DEFAULT_YAW
        self.pitch = DEFAULT_PITCH
        self.distance = 7.0
        self._drag_start: tuple[int, int] | None = None
        self._drag_mode = "rotate"
        self._press_pos: tuple[int, int] | None = None
        self._press_moved = False
        self._press_time = 0.0
        self._render_pending = False
        self._render_timer = None
        self._photo = None
        # Set by the host app: called with the picked mesh name (an object_id)
        # on a stationary left click, or None when empty space is clicked.
        self.on_pick = None
        self.on_deselect = None

        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(self.frame)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        fullscreen_button = ttk.Button(toolbar, text="Fullscreen", command=lambda: self.presentation.toggle())
        fullscreen_button.pack(side="left")
        self.status_var = tk.StringVar(value=self.status_text)
        ttk.Label(toolbar, textvariable=self.status_var, foreground="#888888").pack(side="left", padx=(10, 0))
        ttk.Button(toolbar, text="Reset", command=self.reset_view, width=8).pack(side="right")
        ttk.Button(toolbar, text="Focus", command=self.focus_selected, width=8).pack(side="right", padx=(0, 6))
        self.stock_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            toolbar,
            text="Original layout",
            variable=self.stock_var,
            command=self._toggle_stock,
        ).pack(side="right", padx=(0, 10))
        self.structure_var = tk.BooleanVar(value=False)
        # 2026-11-15: Reserve the status width so pending/failed feedback is
        # visible beside the toggle without resizing the preview or diagnostics.
        self.structure_label_var = tk.StringVar(value='JBeam / Nodes')
        ttk.Checkbutton(toolbar, textvariable=self.structure_label_var, width=24, variable=self.structure_var,
                        command=self._toggle_structures).pack(side="right", padx=(0, 10))
        from beamxp.preview_vehicle_state import RENDER_STATES
        self.render_state_var = tk.StringVar(value="Untextured")
        self.render_mode = ttk.Combobox(toolbar, textvariable=self.render_state_var,
                                        values=RENDER_STATES, state="readonly", width=14)
        self.render_mode.pack(side="right", padx=(0, 10))
        self.render_mode.bind("<<ComboboxSelected>>", self._set_render_state)

        self.canvas = tk.Canvas(self.frame, width=420, height=420, background="#131519", highlightthickness=1)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.texture_status_var = tk.StringVar(value="")
        self._image_item = self.canvas.create_image(0, 0, anchor="nw")
        self.structure_status_var = tk.StringVar(value='')
        self.trigger_status_var = tk.StringVar(value='')
        self.fitment_status_var = tk.StringVar(value='')
        if diagnostics is None:
            from beamxp.preview_diagnostics import PreviewDiagnostics

            diagnostics = PreviewDiagnostics(self.frame)
            diagnostics.grid(row=2, column=0, sticky="ew")
        self.diagnostics = diagnostics
        self.proposals_var = tk.BooleanVar(value=False)
        self.proposals_check = ttk.Checkbutton(diagnostics.actions, text="Show proposals",
                                               variable=self.proposals_var, command=self._toggle_proposals)
        diagnostics.actions.rowconfigure(1, minsize=self.proposals_check.winfo_reqheight())
        diagnostics.attach("textures", self.texture_status_var)
        diagnostics.attach("structures", self.structure_status_var, enabled=lambda: self.show_structures)
        diagnostics.attach('triggers', self.trigger_status_var)
        diagnostics.attach('fitments', self.fitment_status_var)
        self._message_item = self.canvas.create_text(
            12, 12, anchor="nw", fill="#9aa3ab", text="", font=("Segoe UI", 9)
        )
        self.canvas.bind("<Configure>", lambda _e: self.request_render())
        self.canvas.bind('<Motion>', self._structure_hover)
        self.canvas.bind('<Leave>', lambda _event: self._structure_legend())
        self.canvas.bind("<ButtonPress-1>", lambda e: self._start_drag(e, "rotate"))
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)
        self.canvas.bind("<ButtonPress-2>", lambda e: self._start_drag(e, "pan"))
        self.canvas.bind("<B2-Motion>", self._drag)
        self.canvas.bind("<ButtonPress-3>", lambda e: self._start_drag(e, "pan"))
        self.canvas.bind("<B3-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_right_release)
        self.canvas.bind("<MouseWheel>", self._mouse_wheel)
        if self.canvas.tk.call("tk", "windowingsystem") == "win32":
            # 2026-10-27: Tk's win/tkWinPointer.c/TkWinGetModifierState maps
            # VK_XBUTTON1/2 to Button4/5; X11 uses those numbers for the wheel.
            self.canvas.bind("<Button-4>", lambda _e: self._move_camera(-1))
            self.canvas.bind("<Button-5>", lambda _e: self._move_camera(1))
        else:
            self.canvas.bind("<Button-4>", lambda _e: self._zoom(1 / 1.15))
            self.canvas.bind("<Button-5>", lambda _e: self._zoom(1.15))

        from beamxp.preview_window import PreviewPresentation
        self.presentation = PreviewPresentation(self, toolbar, fullscreen_button)

    # --- tk plumbing -----------------------------------------------------
    def grid(self, **kwargs) -> None:
        self.frame.grid(**kwargs)

    def destroy(self) -> None:
        self.presentation.close()
        if self._render_timer is not None:
            self.frame.after_cancel(self._render_timer)
        self._texture_upload_generation += 1
        self.diagnostics.detach("textures")
        self.diagnostics.detach("structures")
        self.diagnostics.detach('triggers')
        self.diagnostics.detach('fitments')
        self.proposals_check.destroy()
        if getattr(self, "_texture_upload_preparer", None) is not None:
            self._texture_upload_preparer.close()
        if self._forecourt_timer is not None:
            self.frame.after_cancel(self._forecourt_timer)
        if self._forecourt_future is not None:
            self._forecourt_future.cancel()
        try:
            if self._forecourt_upload is not None:
                self._forecourt_upload.release()
            if self.renderer.dealership is not None:
                self.renderer.dealership.release()
            self.renderer.textures.cancel_uploads()
            self.renderer.structures.release()
            self.renderer.transparency.release()
            if self.renderer.bloom is not None:
                self.renderer.bloom.release()
            self.renderer._frame_resources.close()
            self.renderer._aa_vao.release()
            self.renderer._aa_program.release()
            self.renderer.ctx.release()
        except Exception:
            pass
        self.frame.destroy()

    def set_message(self, text: str) -> None:
        self.status_var.set(text)
        self.canvas.itemconfigure(self._message_item, text=text if self.scene is None else "")

    # --- scene management -------------------------------------------------
    def update_scene_pose(self, scene) -> bool:
        # 2026-11-19: A resident pose edit keeps materials, uploads, camera and
        # indices alive. Only the changed vertex/normal/colour ranges are sent.
        if not self.renderer._update_scene_buffers(scene):
            return False
        self.scene = scene
        # 2026-11-24: Moving a stock piece out of a corrected layout can also
        # change its material. Rebind only if it actually used a corrected map.
        source_meshes = frozenset(getattr(scene, 'pose_source_texture_meshes', ())).intersection(
            getattr(scene, 'immediate_pose_meshes', ()))
        if (source_meshes and getattr(self, '_texture_materials', ()) and
                any('uncorrected_key' in material and (material['key'] != material['uncorrected_key']
                    or material.get('layers') is not material.get('uncorrected_layers'))
                    and scene.alias_to_mesh.get(surface.mesh, surface.mesh) in source_meshes
                    for surface, material in self.renderer.textures.matches)):
            self.set_texture_materials(self._texture_materials, pending=True)
        self.request_render()
        return True

    def show_scene(
        self,
        scene: SceneData,
        *,
        reset_view: bool = False,
        apply_filters: bool = True,
        apply_materials: bool = True,
    ) -> None:
        with _timed_ui("MeshPreview.show_scene"):
            self._texture_upload_generation += 1
            self.scene = scene
            if hasattr(self, 'fitment_status_var'):
                missing = (getattr(scene, 'texture_payload', None) or {}).get('inactive_unpositioned', {})
                by_reason = {}
                for mesh, reason in sorted(missing.items()):
                    by_reason.setdefault(reason, []).append(mesh)
                self.fitment_status_var.set('\n'.join(f"{', '.join(meshes)} — {reason}" for reason, meshes in by_reason.items()))
            if hasattr(self, 'trigger_status_var'):
                payload = getattr(scene, 'texture_payload', None) or {}
                unresolved = [str(box['id']) for box in payload.get('trigger_boxes', []) if box.get('follow_unresolved')]
                self.trigger_status_var.set('Follow attachment unresolved (kept in place): ' + ', '.join(unresolved) if unresolved else '')
            # 2026-11-07: A worker-prepared edit already has its final materials;
            # binding the old set first can evict maps that are still needed.
            ready = getattr(scene, "prepared_texture_result", None)
            if ready is not None:
                self._texture_materials = ready["render_materials"]
            self.renderer.upload_scene(scene)
            # 2026-11-07: A completion carrying its own material result binds
            # once after scene/visibility updates, with the final pending state.
            if apply_materials:
                self.set_texture_materials(self._texture_materials, pending=self._texture_pending)
            if apply_filters:
                self.renderer.set_visible(self.visible_ids)
                self.renderer.set_selection(self.selected_ids)
                self.renderer.set_dimmed(self.dimmed_ids)
            parts = len(scene.base_groups or scene.groups)
            self.status_var.set(
                f"{scene.label}: {parts} mesh(es), {scene.triangle_count:,} tris"
                + (f", {len(scene.skipped)} without geometry" if scene.skipped else "")
            )
            self.canvas.itemconfigure(self._message_item, text="")
            if reset_view or not self._scene_seen_before:
                self.reset_view()
            else:
                self.request_render()

    def set_visible_ids(self, object_ids, *, reset: bool = False) -> None:
        self.visible_ids = set(object_ids) if object_ids is not None else None
        if self.scene is not None:
            self.renderer.set_visible(self.visible_ids)
        if getattr(self, 'show_structures', False):
            self._structure_legend()
        if reset:
            self.reset_view()
        else:
            self.request_render()

    def set_selected_ids(self, object_ids) -> None:
        self.selected_ids = set(object_ids)
        if self.scene is not None:
            self.renderer.set_selection(self.selected_ids)
            self.request_render()
        if getattr(self, 'show_structures', False):
            self._structure_legend()

    def set_dimmed_ids(self, object_ids) -> None:
        self.dimmed_ids = set(object_ids)
        if self.scene is not None:
            self.renderer.set_dimmed(self.dimmed_ids)
            self.request_render()

    def set_triggers_visible(self, visible: bool) -> None:
        """Draw the trigger boxes, or leave them out of the index buffers.

        The renderer keeps the flag, so it outlives a scene rebuild: a box
        hidden before a new config was previewed stays hidden after it.
        """
        self.triggers_visible = bool(visible)
        self.renderer.set_triggers_visible(self.triggers_visible)
        self.request_render()

    def _toggle_stock(self) -> None:
        self.show_stock = bool(self.stock_var.get())
        if self.show_structures:
            self._structure_legend()
        self.request_render()

    def _toggle_structures(self):
        self.show_structures = bool(self.structure_var.get())
        if self.show_structures:
            self.proposals_check.grid(row=1, column=0, sticky='w')
            if self.renderer.structures.model is not None:
                self._structure_legend()
        else:
            self.structure_label_var.set('JBeam / Nodes')
            self.proposals_check.grid_remove()
            self.proposals_var.set(False)
            self.show_proposals = False
        self.diagnostics.refresh()
        if self.on_structure_toggle:
            self.on_structure_toggle()
        self.request_render()

    def _toggle_proposals(self):
        self.show_proposals = bool(self.proposals_var.get())
        self._structure_legend()
        self.request_render()

    def set_structure_preview(self, model, message='', *, state='ready'):
        if label := getattr(self, 'structure_label_var', None):
            label.set({'working': 'JBeam / Nodes (working)', 'failed': 'JBeam / Nodes (failed)'}.get(state, 'JBeam / Nodes'))
        self.renderer.structures.set_model(model)
        self._structure_message = message
        self._structure_legend_key = None
        self._structure_legend()
        self.request_render()

    def _structure_legend(self):
        model = self.renderer.structures.model
        message = getattr(self, '_structure_message', '')
        if model is not None:
            from beamxp.jbeam_preview_status import coverage_text
            aliases = self.scene.alias_to_mesh if self.scene is not None else {}
            selected = frozenset(aliases.get(name, name) for name in self.selected_ids)
            # 2026-11-17: A relocated mesh can answer to the opposite table
            # row. Use that row's binding result only when it has no own result.
            rows = getattr(self.scene, 'pick_to_row', {})
            selected = frozenset(rows.get(name, name) if name not in (model.outcomes or {}) else name for name in selected)
            visible = (frozenset(aliases.get(name, name) for name in visible_group_names(self.scene, self.visible_ids, False))
                       if self.scene is not None and self.visible_ids is not None else None)
            key = id(model), selected, visible, self.show_stock, self.show_proposals
            if getattr(self, '_structure_legend_key', None) != key:
                self._structure_legend_text = coverage_text(model, selected, visible, original=self.show_stock,
                                                            show_proposals=self.show_proposals)
                self._structure_legend_key = key
            message = self._structure_legend_text
        self.structure_status_var.set(message)

    def _structure_hover(self, event):
        if self.show_structures:
            message = self.renderer.structures.hover(event.x, event.y)
            if message:
                self.structure_status_var.set(message)
            else:
                self._structure_legend()

    def _set_render_state(self, _event=None) -> None:
        self._texture_upload_generation += 1
        state = self.render_state_var.get()
        was_textured = self.show_textures
        self.show_textures = state != "Untextured"
        if was_textured != self.show_textures and self._reset_camera == (self.target, self.yaw, self.pitch, self.distance):
            self.pitch = FORECOURT_PITCH if self.show_textures else DEFAULT_PITCH
            self._reset_camera = (self.target, self.yaw, self.pitch, self.distance)
        self.renderer.textures.state = state if self.show_textures else "Ignition off"
        self.texture_status_var.set(self._correction_status if self.show_textures else "")
        if self.show_textures:
            self._prepare_forecourt()
            self.set_texture_materials(self._texture_materials, pending=self._texture_pending)
        else:
            if getattr(self, "_texture_upload_preparer", None) is not None:
                self._texture_upload_preparer.cancel()
            self.renderer.textures.cancel_uploads()
            self._texture_uploading = False
            self._notify_texture_activity()
        self.request_render()

    def _prepare_forecourt(self):
        from concurrent.futures import ThreadPoolExecutor

        from beamxp.preview_dealership import DealershipRenderer, load_forecourt

        if self.renderer.dealership is not None or self._forecourt_timer is not None:
            return
        if self._forecourt_future is None:
            worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-forecourt")
            self._forecourt_future = worker.submit(load_forecourt)
            worker.shutdown(wait=False)

        def finish():
            self._forecourt_timer = None
            if not self.show_textures:
                return
            if not self._forecourt_future.done():
                self._forecourt_timer = self.frame.after(16, finish)
                return
            try:
                if self._forecourt_upload is None:
                    self._forecourt_upload = DealershipRenderer(self.renderer.ctx, self._forecourt_future.result(),
                                                                 incremental=True)
                if not self._forecourt_upload.upload_until(time.perf_counter() + .005):
                    self._forecourt_timer = self.frame.after(1, finish)
                    return
                self.renderer.dealership, self._forecourt_upload = self._forecourt_upload, None
            except Exception as exc:
                if self._forecourt_upload is not None:
                    self._forecourt_upload.release()
                    self._forecourt_upload = None
                self.set_message(f"Dealership scene unavailable: {exc}")
            self.request_render()

        finish()

    def set_texture_materials(self, materials, *, pending=False) -> None:
        self._texture_materials = materials
        self._texture_pending = pending
        if not self.show_textures:
            if not pending:
                self.set_texture_correction_pending(())
            if not pending and self.on_texture_progress is not None:
                self.on_texture_progress(1.)
            self._notify_texture_activity()
            return
        self._texture_uploading = True
        self._notify_texture_activity()
        self._texture_upload_generation += 1
        generation = self._texture_upload_generation
        if getattr(self, "_texture_upload_preparer", None) is not None:
            self._texture_upload_preparer.cancel()
        self.renderer.textures.cancel_uploads()
        keys = self.renderer.textures.set_materials(materials)
        if not pending and self.on_texture_progress is not None:
            self.on_texture_progress(0.)

        def finished(*, success=True):
            # 2026-11-08: Keep the grey presentation until every final map is
            # resident. Partial preparation/upload must not reveal a mixture.
            # 2026-11-15: An edit may start while these maps upload. Its mask
            # belongs to the newer request, even before that scene arrives.
            if not pending and success and not self._texture_pending:
                self.set_texture_correction_pending(())
            if not pending and self.on_texture_progress is not None:
                self.on_texture_progress(1.)
            self._texture_uploading = False
            self._notify_texture_activity()
            available = sum(all(key in self.renderer.textures.resident
                                for stock in (False, True) for key in gpu_keys(material, stock))
                            for _surface, material in self.renderer.textures.matches)
            total = len(self.scene.surfaces) if self.scene else 0
            reduced = self.renderer.textures.reduced_maps
            quality = f" · Downscaled maps: {reduced} (preview texture budget)" if reduced else ""
            missing = f" ({total - available} unavailable)" if not pending and available < total else ""
            self.texture_status_var.set(
                f"Textures: {available}/{total} surfaces{missing}{quality} · {self._correction_status}")
            self.request_render()

        if not keys:
            finished()
            return
        if getattr(self, "_texture_upload_preparer", None) is None:
            self._texture_upload_preparer = self.renderer.textures.create_upload_preparer()
        self._texture_upload_preparer.submit(generation, [self.renderer.textures.upload_request(key) for key in keys])
        completed = set()
        failed = set()
        dirty, last_refresh = False, time.perf_counter()

        def upload_next():
            nonlocal dirty, last_refresh
            if generation != self._texture_upload_generation or not self.show_textures:
                return
            # 2026-11-07: Disk reads and resizing happen on the worker. Keep
            # this GL-only transfer slice short; rebuild batches at most ten
            # times per second instead of rescanning the vehicle for each map.
            deadline = time.perf_counter() + .008
            done = False
            while time.perf_counter() < deadline:
                item = self._texture_upload_preparer.pop()
                if item is None:
                    break
                item_generation, kind, value = item
                if item_generation != generation:
                    continue
                if kind == "done":
                    done = True
                    break
                if kind == "error":
                    key, error = value
                    self.renderer.textures.cancel_uploads(key)
                    print(f"[BeamXP textures] upload failed: {error}", file=sys.stderr)
                    completed.add(key)
                    failed.add(key)
                    continue
                key = value.request.key
                if key in failed:
                    continue
                try:
                    dirty = self.renderer.textures.upload_chunk(value) or dirty
                except Exception as exc:
                    self.renderer.textures.cancel_uploads(key)
                    print(f"[BeamXP textures] upload failed: {exc}", file=sys.stderr)
                    completed.add(key)
                    failed.add(key)
                if value.final:
                    completed.add(key)
            done = done or len(completed) == len(keys)
            # 2026-11-08: Whole-scene grey hides every intermediate upload.
            # Rebuild its batches once at completion; selective/unmasked views
            # can still reveal newly resident maps during a longer upload.
            if dirty and (done or (self.renderer.textures.pending_meshes is not None
                                   and time.perf_counter() - last_refresh >= .1)):
                self.renderer.textures.rebuild()
                self.request_render()
                dirty, last_refresh = False, time.perf_counter()
            if done:
                self._texture_upload_preparer.cancel()
                finished(success=not failed)
            else:
                if not pending and self.on_texture_progress is not None:
                    self.on_texture_progress(len(completed) / len(keys))
                self.frame.after(8, upload_next)

        self.frame.after(8, upload_next)

    def set_texture_pending(self, pending):
        self._texture_pending = pending
        self._notify_texture_activity()

    def set_texture_correction_pending(self, mesh_ids):
        """2026-11-08: Grey pending meshes without discarding cached GPU maps."""
        if self.renderer.textures.set_pending_meshes(mesh_ids):
            self.request_render()

    def _notify_texture_activity(self):
        if self.on_texture_activity is not None:
            self.on_texture_activity(self._texture_pending or self._texture_uploading)

    def set_correction_status(self, message):
        self._correction_status = message
        if self.show_textures:
            self.texture_status_var.set(message)

    # --- camera -----------------------------------------------------------
    def _scene_bounds(self, mesh_names=None):
        if self.scene is None or not len(self.scene.verts_converted):
            return None
        verts = self.scene.verts_stock if self.show_stock else self.scene.verts_converted
        if mesh_names:
            spans = [
                verts[v0:v1]
                for name in mesh_names
                for (_t0, _t1, v0, v1) in self.scene.groups.get(name, ())
            ]
            if not spans:
                return None
            verts = np.vstack(spans)
        if not len(verts):
            return None
        return verts.min(axis=0), verts.max(axis=0)

    def reset_view(self) -> None:
        bounds = self._scene_bounds(self.visible_ids)
        if bounds is not None:
            lo, hi = bounds
            self.target = tuple((lo + hi) / 2.0)
            self.distance = max(float(np.linalg.norm(hi - lo)), 0.5)
        self.yaw = DEFAULT_YAW
        self.pitch = FORECOURT_PITCH if self.show_textures else DEFAULT_PITCH
        self._reset_camera = (self.target, self.yaw, self.pitch, self.distance)
        self._scene_seen_before = True
        self.request_render()

    def focus_selected(self) -> None:
        names = self.selected_ids or self.visible_ids
        bounds = self._scene_bounds(names)
        if bounds is None:
            return
        lo, hi = bounds
        self.target = tuple((lo + hi) / 2.0)
        self.distance = max(float(np.linalg.norm(hi - lo)) * 1.4, 0.4)
        self.request_render()

    def _start_drag(self, event, mode: str) -> None:
        self._drag_start = (event.x, event.y)
        self._press_pos = (event.x, event.y)
        self._press_moved = False
        self._press_time = time.monotonic()
        self._drag_mode = mode

    def _drag(self, event) -> None:
        if self._drag_start is None:
            return
        if self._press_pos is not None and (
            abs(event.x - self._press_pos[0]) > PICK_MOVE_THRESHOLD
            or abs(event.y - self._press_pos[1]) > PICK_MOVE_THRESHOLD
        ):
            self._press_moved = True  # an orbit/pan gesture, not a click
        dx = event.x - self._drag_start[0]
        dy = event.y - self._drag_start[1]
        self._drag_start = (event.x, event.y)
        if self._drag_mode == "pan":
            scale = self.distance * 0.0018
            yaw_sin, yaw_cos = math.sin(self.yaw), math.cos(self.yaw)
            right = (yaw_cos, yaw_sin, 0.0)
            pitch_sin, pitch_cos = math.sin(self.pitch), math.cos(self.pitch)
            up = (-yaw_sin * pitch_sin, yaw_cos * pitch_sin, pitch_cos)
            self.target = (
                self.target[0] - (right[0] * dx - up[0] * dy) * scale,
                self.target[1] - (right[1] * dx - up[1] * dy) * scale,
                self.target[2] + up[2] * dy * scale,
            )
        else:
            self.yaw += dx * 0.008
            self.pitch = max(-1.45, min(1.45, self.pitch + dy * 0.008))
        self.request_render()

    def _on_left_release(self, event) -> None:
        press = self._press_pos
        moved = self._press_moved
        self._drag_start = None
        self._press_pos = None
        self._press_moved = False
        # Only pick on a stationary click; drags were orbit gestures.
        if press is None or moved:
            return
        if (
            abs(event.x - press[0]) > PICK_MOVE_THRESHOLD
            or abs(event.y - press[1]) > PICK_MOVE_THRESHOLD
        ):
            return
        # Ctrl/Shift held means "add this to what I have", the same as in the
        # tables. Tk reports the modifiers as bits on the release event.
        self._do_pick(event.x, event.y, bool(int(getattr(event, "state", 0) or 0) & 0x0005))

    def _on_right_release(self, event) -> None:
        press, moved = self._press_pos, self._press_moved
        self._drag_start = self._press_pos = None
        self._press_moved = False
        # 2026-10-27: A brief stationary right click clears both selections;
        # holding or panning retains them, even if the pointer returns to start.
        if (press is not None and not moved and time.monotonic() - self._press_time <= .35
                and abs(event.x - press[0]) <= PICK_MOVE_THRESHOLD
                and abs(event.y - press[1]) <= PICK_MOVE_THRESHOLD
                and self.on_deselect is not None):
            self.on_deselect()

    def _do_pick(self, x: int, y: int, accumulate: bool = False) -> None:
        if self.on_pick is None or self.scene is None:
            return
        try:
            mesh = self.renderer.pick(
                x,
                y,
                width=self.canvas.winfo_width(),
                height=self.canvas.winfo_height(),
                target=self.target,
                yaw=self.yaw,
                pitch=self.pitch,
                distance=self.distance,
                show_stock=self.show_stock,
                show_textures=self.show_textures,
                show_dealership=self.renderer.dealership is not None,
            )
        except Exception as exc:  # keep the GUI alive on driver hiccups
            self.set_message(f"pick failed: {exc}")
            return
        self.on_pick(mesh, accumulate)
        if getattr(self, "presentation", None) and self.presentation.fullscreen:
            self.canvas.focus_set()

    def _mouse_wheel(self, event) -> None:
        self._zoom(1 / 1.15 if event.delta > 0 else 1.15)

    def _zoom(self, factor: float) -> None:
        self.distance = max(0.15, min(120.0, self.distance * factor))
        self.request_render()

    def _move_camera(self, direction: float) -> None:
        # 2026-10-27: Translate eye and orbit target together along the view
        # direction, retaining the orbit distance so the camera can pass inside.
        step = direction * max(.02, self.distance * .15)
        forward = (-math.cos(self.pitch) * math.sin(self.yaw),
                   math.cos(self.pitch) * math.cos(self.yaw), -math.sin(self.pitch))
        self.target = tuple(value + step * axis for value, axis in zip(self.target, forward))
        self.request_render()

    # --- rendering ---------------------------------------------------------
    def render_view(self, width, height, *, clean=False, refinement_sample=0):
        return self.renderer.render(
            width, height, target=self.target, yaw=self.yaw, pitch=self.pitch, distance=self.distance,
            show_stock=self.show_stock, show_textures=self.show_textures,
            show_dealership=self.renderer.dealership is not None, show_structures=self.show_structures,
            show_proposals=self.show_proposals, refinement_sample=refinement_sample, clean=clean,
        )

    def request_render(self) -> None:
        if presentation := getattr(self, "presentation", None):
            presentation.finish_capture()
        if self._render_pending:
            return
        if self._render_timer is not None:
            self.frame.after_cancel(self._render_timer)
        self._render_pending = True
        self._render_timer = self.frame.after_idle(self._render_now)

    def _render_now(self, refinement_sample=0) -> None:
        self._render_pending = False
        self._render_timer = None
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width < 16 or height < 16:
            return
        if refinement_sample and (self.renderer.size != (width, height) or self._texture_uploading):
            refinement_sample = 0
        started = time.perf_counter()
        try:
            image = self.render_view(width, height, refinement_sample=refinement_sample)
        except Exception as exc:  # keep the GUI alive on driver hiccups
            self.set_message(f"render failed: {exc}")
            return
        if image is not None:
            from PIL import ImageTk

            self._photo = ImageTk.PhotoImage(image)
            self.canvas.itemconfigure(self._image_item, image=self._photo)
            self.canvas.tag_raise(self._message_item)
        # 2026-12-08: Let input and texture updates interrupt between samples.
        # Only the immediate frame and the finished average cross back to Tk.
        if self.scene is not None and not self._texture_uploading and refinement_sample < len(SUBPIXEL_OFFSETS):
            if not refinement_sample:
                self._refinement_interval_ms = max(20, math.ceil((time.perf_counter() - started) * 1000))
            delay = self._refinement_interval_ms if refinement_sample else max(120, self._refinement_interval_ms)
            self._render_timer = self.frame.after(delay, self._render_now, refinement_sample + 1)
