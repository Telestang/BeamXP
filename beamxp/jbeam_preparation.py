"""2026-11-07: Prepare physical JBeam once for live revisions and final export."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pickle
import shutil
import tempfile
import zipfile
from pathlib import Path

from beamxp.core import sjson
from beamxp.jbeam_structure_tolerance import StructureTolerance

# 2026-11-15: Validate static global lights per instance and scalar latch modifiers.
# 2026-11-15: Re-evaluate assemblies blocked only by mirrored reference corners.
VERSION = 26  # 2026-12-12: Recheck tolerant mounts and include tolerance guidance.
_UNSET = object()


@dataclasses.dataclass
class PreparedStructure:
    key: str
    plan: object
    bodies: dict[str, str]
    sources: dict[str, str]
    directory: Path

    def rewrite(self, part, source):
        if self.sources.get(part) != source:
            raise ValueError(f"Prepared JBeam source changed for {part}")
        return self.bodies.get(part, source)


def _canonical(value, dictionaries=None):
    # 2026-11-18: Preserve complete component-table evidence without repeatedly
    # normalizing the same shared table for every selected part's variable scope.
    if dictionaries is None:
        dictionaries = {}
    if dataclasses.is_dataclass(value):
        return _canonical(dataclasses.asdict(value), dictionaries)
    if isinstance(value, dict):
        cached = dictionaries.get(id(value))
        if cached is not None:
            return cached[1]
        encoded = ["dict", sorted((_canonical(key, dictionaries), _canonical(item, dictionaries))
                                  for key, item in value.items())]
        dictionaries[id(value)] = value, encoded
        return encoded
    if isinstance(value, (set, frozenset)):
        return ["set", sorted(_canonical(item, dictionaries) for item in value)]
    if isinstance(value, (tuple, list)):
        return ["sequence", [_canonical(item, dictionaries) for item in value]]
    if isinstance(value, Path):
        return ["path", str(value)]
    if isinstance(value, float):
        return ["float", value.hex()]
    return [type(value).__name__, value]


def _stamp(path):
    path = Path(path)
    try:
        stat = path.stat()
        with zipfile.ZipFile(path) as archive:
            members = tuple(sorted((entry.filename, entry.CRC, entry.file_size, entry.compress_size)
                                   for entry in archive.infolist()))
        return str(path.resolve()), stat.st_size, stat.st_mtime_ns, members
    except (zipfile.BadZipFile, zipfile.LargeZipFile):
        return str(path.resolve()), stat.st_size, stat.st_mtime_ns, "invalid-archive"
    except OSError:
        return str(path), None


def _key(core, context, config, selected, modes, magnitudes, hand, excluded, tolerance, swaps, *, seat_candidates=()):
    parts = sorted({str(instance.get("part_id") or "") for instance in core.selected_part_instances(selected)}
                   | {str(part) for part in selected.get("parts", ())})
    sources = {part: found[0] for part in parts if (found := core.part_body_for_context(context, part)) is not None}
    meshes = {mesh for part in parts for mesh in core.part_mesh_names_for_context(context, part)}
    from beamxp.source_structure_cache import source_visual_rows_for_selection
    positions = core.selected_node_positions_for_config(context, config)
    rows, _ = source_visual_rows_for_selection(core, context, selected, positions)
    meshes.update(row.effective["mesh"] for row in rows
                  if row.section in {"flexbodies", "props"} and isinstance(row.effective.get("mesh"), str))
    relevant_modes = {mesh: mode for mesh, mode in modes.items() if mesh in meshes}
    # 2026-11-07: Unrelated optional-mesh edits cannot change this trim's graph.
    # Include geometry and ZIP member CRCs because support/controller evidence
    # depends on source data outside the selected JBeam text.
    objects = {mesh: context.objects[mesh] for mesh in meshes if mesh in context.objects}
    archives = {context.source_zip, *(obj.dae_source_zip or context.source_zip for obj in objects.values())}
    value = (VERSION, set(seat_candidates), context.vehicle_id, context.vehicle_path, config, selected, sources,
             positions, relevant_modes,
             {mesh: magnitudes.get(mesh, 0.0) for mesh in relevant_modes}, hand, set(excluded), tolerance,
             {mesh: source for mesh, source in (swaps or {}).items() if mesh in meshes}, objects,
             {mesh: context.mesh_pivots.get(mesh) for mesh in meshes},
             set(context.jbeam_positioned_flexbodies) & meshes,
             {mesh: core.source_object_position(context, mesh, config)
              for mesh, mode in relevant_modes.items() if mode == core.MODE_MIRROR_POSITION},
             sorted(_stamp(archive) for archive in archives))
    encoded = json.dumps(_canonical(value), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest(), sources


def _atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".preparing-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _prune_completed(context, protected, *, limit=256):
    # 2026-11-07: Keep the complete current revision, plus recent completed
    # revisions for undo/rebuild. Only app-owned hash directories are eligible.
    root = (Path(context.project_dir) / "prepared" / "jbeam").resolve()
    if not root.is_dir():
        return
    candidates = []
    for directory in root.iterdir():
        if (len(directory.name) != 64 or any(char not in "0123456789abcdef" for char in directory.name)
                or directory.is_symlink() or directory.resolve().parent != root):
            continue
        try:
            if (directory / "structure.jbeam").is_file():
                candidates.append(((directory / "structure.pickle").stat().st_mtime_ns, directory))
        except OSError:
            continue
    excess = max(0, len(candidates) - max(limit, len(protected)))
    for _, directory in sorted(candidates):
        if not excess:
            break
        if directory.name in protected:
            continue
        # 2026-11-07: Recheck the resolved target before recursive removal on
        # Windows; never follow an external junction or delete another folder.
        if directory.is_symlink() or directory.resolve().parent != root:
            continue
        try:
            shutil.rmtree(directory)
        except OSError:
            continue
        excess -= 1


def prepare_structure_plan(core, context, config, selected, modes, magnitudes, hand,
                           excluded_parts=(), symmetry_tolerance=0.0, swap_sources=None,
                           *, cancel_check=None, seat_candidates=(), capture_attempts=False):
    """Return isolated completed edits; publish only a fully prepared result."""
    from beamxp.jbeam_structures import plan_jbeam_structures

    check = cancel_check or (lambda: None)
    check()
    key, sources = _key(core, context, config, selected, modes, magnitudes, hand,
                        excluded_parts, symmetry_tolerance, swap_sources, seat_candidates=seat_candidates)
    directory = Path(context.project_dir) / "prepared" / "jbeam" / key
    memory = getattr(context, "_prepared_jbeam_structures", {})
    serialized = memory.get(key)
    if serialized is None:
        try:
            serialized = (directory / "structure.pickle").read_bytes()
        except OSError:
            pass
    if serialized is not None:
        try:
            stored_key, plan, bodies, stored_sources = pickle.loads(serialized)
            if (stored_key == key and stored_sources == sources
                    and (not capture_attempts or hasattr(plan, 'fallback_attempts'))):
                check()
                from beamxp.jbeam_visual_support import (
                    refresh as refresh_visual_support,
                )

                if refresh_visual_support(core, context, config, selected, modes, magnitudes, hand, excluded_parts, plan):
                    serialized = pickle.dumps((key, plan, bodies, sources), protocol=5)
                    _atomic_write(directory / 'structure.pickle', serialized)
                    memory[key] = serialized
                    context._prepared_jbeam_structures = memory
                # 2026-11-09: Another worker's revision can evict an artifact
                # still held in this worker's private cache. Batch replies name
                # disk artifacts, so restore the completed files before reuse.
                if not all((directory / name).is_file() for name in ("structure.jbeam", "structure.pickle")):
                    document = {part: sjson.decode(body)[part] for part, body in bodies.items()}
                    prepared_text = sjson.encode_beamng_json(document, indent=2)
                    check()
                    _atomic_write(directory / "structure.jbeam", prepared_text.encode("utf-8"))
                    _atomic_write(directory / "structure.pickle", serialized)
                try:
                    os.utime(directory / "structure.pickle", None)
                except OSError:
                    pass
                return PreparedStructure(key, plan, bodies, sources, directory)
        except (EOFError, pickle.UnpicklingError, TypeError, ValueError, AttributeError):
            pass
    if capture_attempts:
        from beamxp.jbeam_structure_diagnostics import collect

        # 2026-11-14: Fallback selection, diagnostics and export consume this
        # same completed plan, so retain its evidence without planning twice.
        with collect(check) as attempts:
            plan = plan_jbeam_structures(core, context, config, selected, modes, magnitudes, hand,
                                        excluded_parts, symmetry_tolerance, swap_sources, seat_candidates=seat_candidates)
        plan.fallback_attempts = attempts
    else:
        plan = plan_jbeam_structures(core, context, config, selected, modes, magnitudes, hand,
                                    excluded_parts, symmetry_tolerance, swap_sources, seat_candidates=seat_candidates)
    check()
    if isinstance(symmetry_tolerance, StructureTolerance):
        plan.tolerance_inputs = {"modes": modes, "magnitudes": magnitudes, "hand": hand,
                                 "excluded_parts": excluded_parts, "symmetry_tolerance": symmetry_tolerance,
                                 "swap_sources": swap_sources, "seat_candidates": seat_candidates}
    bodies = {part: plan.rewrite(part, sources[part]) for part in sorted(plan.required_parts) if part in sources}
    serialized = pickle.dumps((key, plan, bodies, sources), protocol=5)
    # 2026-11-07: These private JBeam files contain the physical edits already
    # completed for export. Cloning, generated names and visual bakes follow
    # only when Build finalizes the same revision; source archives stay intact.
    document = {part: sjson.decode(body)[part] for part, body in bodies.items()}
    prepared_text = sjson.encode_beamng_json(document, indent=2)
    check()
    current_key, _ = _key(core, context, config, selected, modes, magnitudes, hand,
                           excluded_parts, symmetry_tolerance, swap_sources, seat_candidates=seat_candidates)
    if current_key != key:
        raise RuntimeError("Vehicle source changed during JBeam preparation; reload the vehicle")
    _atomic_write(directory / "structure.jbeam", prepared_text.encode("utf-8"))
    _atomic_write(directory / "structure.pickle", serialized)
    memory[key] = serialized
    while len(memory) > 64:
        memory.pop(next(iter(memory)))
    context._prepared_jbeam_structures = memory
    return PreparedStructure(key, plan, bodies, sources, directory)


def prepare_config_structure(core, context, conversion, config, *, inputs, selected=None,
                             authored_parts=None, exhaust_plan=_UNSET, seat_bodies=None,
                             cancel_check=None, planner=None):
    """Use export's exclusions and exact resolved modes for one selected trim."""
    if not core.jbeam_fixes_enabled(conversion):
        return None
    from beamxp.instance_transforms import project
    source_context = context
    context, conversion = project(core, context, conversion, cancel_check or (lambda: None))
    if context is not source_context:
        selected = None
    from beamxp.exhaust.service import prepare as prepare_exhaust
    from beamxp.seat_swaps import plan as plan_seat_swaps

    selected = selected if selected is not None else core.selected_parts_for_config(context, config)
    if authored_parts is None and exhaust_plan is _UNSET and seat_bodies is None:
        from beamxp.prepared_support import prepare_support

        authored_parts, exhaust_plan, seat_bodies = prepare_support(
            core, context, conversion, config, inputs=inputs, selected=selected,
            check=cancel_check or (lambda: None),
        )
    if authored_parts is None:
        authored_parts = core.authored_group_source_parts(inputs.slot_pair_plans.get(config))
    if exhaust_plan is _UNSET:
        exhaust_plan = prepare_exhaust(core, context, conversion, config, strict=True,
                                       check=cancel_check or (lambda: None))
    exhaust_parts = exhaust_plan.structure.required_parts if exhaust_plan else set()
    if exhaust_parts & authored_parts:
        raise ValueError("Exhaust rerouting overlaps a part handled by Equivalent Parts")
    if getattr(exhaust_plan, 'prepared_structure', None) is not None:
        from beamxp.jbeam_visual_support import refresh as refresh_visual_support

        prepared = exhaust_plan.prepared_structure
        refresh_visual_support(core, context, config, selected, inputs.object_modes, inputs.translate_magnitudes,
                               inputs.variant_targets[config], getattr(prepared.plan, 'pipe_excluded_parts', set()), prepared.plan)
        return prepared
    hand = inputs.variant_targets[config]
    if seat_bodies is None:
        seat_bodies = plan_seat_swaps(core, context, config, selected, inputs.object_modes,
                                     inputs.structural_sources, hand, authored_parts | exhaust_parts)
    excluded = set(authored_parts) | exhaust_parts | seat_bodies.keys()
    managed = set(excluded)
    parts = {str(instance.get("part_id") or "") for instance in core.selected_part_instances(selected)}
    parts.update(str(part) for part in selected.get("parts", ()))
    for part in parts:
        found = core.part_body_for_context(context, part)
        if found is None or core.generated_clone_excluded(part, found[0], inputs.node_mirror_map):
            excluded.add(part)
    from beamxp.jbeam_structure_seats import eligible_parts, managed_slot_parts
    managed.update(managed_slot_parts(core, selected, (inputs.slot_pair_plans.get(config),)))
    seat_candidates = eligible_parts(core, context, selected, excluded, managed)
    return (planner or prepare_structure_plan)(
        core, context, config, selected, inputs.object_modes, inputs.translate_magnitudes, hand, excluded,
        StructureTolerance(core.normalized_symmetry_tolerance_percent(conversion.get("structureSymmetryTolerancePercent"))),
        {mesh: source for mesh, source in inputs.structural_sources.items()
         if inputs.object_modes.get(mesh) == core.MODE_MIRROR_STRUCTURAL}, cancel_check=cancel_check,
        seat_candidates=seat_candidates,
    )


def prepare_jbeam_revision(core, context, conversion, *, inputs=None, cancel_check=None, progress=None,
                           workers=None, retain_results=True):
    """Prepare all converted outputs without touching installed/build output."""
    if not core.jbeam_fixes_enabled(conversion):
        return {}
    from beamxp.build_preparation import prepare_build_inputs
    from beamxp.instance_transforms import project
    from beamxp.jbeam_workers import JbeamWorkers, worker_count
    context, conversion = project(core, context, conversion, cancel_check or (lambda: None))
    inputs = inputs or prepare_build_inputs(core, context, conversion)
    check = cancel_check or (lambda: None)
    configs = sorted(inputs.variant_targets)
    count = min(len(configs), workers or worker_count(len(configs)))

    def completed(config, current, total):
        if progress:
            progress({"phase": "prepare_jbeam", "current": current, "total": total, "workers": count,
                      "message": f"Preparing JBeam: {current}/{total} configurations complete"
                                 + (f" — {config}" if config else "")})

    check()
    completed(None, 0, len(configs))
    remote = getattr(context, "_prepare_jbeam_batch", None)
    if count > 1:
        if remote is not None:
            references = remote(conversion, inputs, configs, count)
        else:
            import multiprocessing

            from beamxp.preparation_process import _source_snapshot

            # 2026-11-09: App preparation delegates to siblings owned by its
            # parent. Other daemon callers cannot create children; stay serial.
            if multiprocessing.current_process().daemon:
                count = 1
            else:
                pool = JbeamWorkers(pickle.dumps(_source_snapshot(context), protocol=5))
                try:
                    references = pool.run(conversion, inputs, configs, check=check,
                                          completed=completed, workers=count)
                finally:
                    pool.close()
        if count > 1:
            check()
            results = {}
            if retain_results:
                for config, (key, directory) in references.items():
                    check()
                    stored_key, plan, bodies, sources = pickle.loads((directory / "structure.pickle").read_bytes())
                    if stored_key != key:
                        raise ValueError(f"Prepared JBeam artifact changed: {config}")
                    results[config] = PreparedStructure(key, plan, bodies, sources, directory)
            _prune_completed(context, {key for key, _directory in references.values()})
            return results
    results = {}
    for config in configs:
        check()
        results[config] = prepare_config_structure(core, context, conversion, config, inputs=inputs,
                                                  cancel_check=check)
        completed(config, len(results), len(configs))
    check()
    _prune_completed(context, {result.key for result in results.values()})
    return results if retain_results else {}
