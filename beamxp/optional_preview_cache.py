"""Project-local records for the Optional browser."""

import hashlib
import json
import zipfile
from pathlib import Path

from beamxp.core.beam_json import read_archive_pc
from beamxp.core.cache import context_fingerprint_hash
from beamxp.core.work_cache import WorkCache

INVENTORY_VERSION = 3
FITMENT_VERSION = 5  # 2026-11-29: Cached slot selections separate missing defaults from fitted parts.
PLACEMENT_VERSION = 2  # 2026-12-02: Optional display layers carry their fitted screen relationship.


def record_key(*values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), default=str).encode()).hexdigest()


def project_cache(context):
    project = getattr(context, "project_dir", None)
    if isinstance(project, Path) and context.source_zip.is_file():
        return WorkCache(project / "prepared" / "optional_preview", max_bytes=32 * 1024**2)


def source_key(core, context, check):
    # 2026-11-25: Include other selector models' PCs in this namespace. Their
    # equipped parts determine which branches belong exclusively to another model.
    paths = set(core.direct_vehicle_files(context.source_zip, context.source_vehicle_id, ".pc"))
    configs = sorted((name, v.pc_path) for name, v in context.variants.items())
    paths.update(path for _, path in configs)
    pcs = []
    with zipfile.ZipFile(context.source_zip) as archive:
        for path in sorted(paths):
            check()
            if path not in context.pc_cache:
                context.pc_cache[path] = read_archive_pc(archive, path)
            pcs.append((path, context.pc_cache[path]))
    digest = hashlib.sha256()
    for value in (context_fingerprint_hash(context.source_zip), context.vehicle_id,
                  context.vehicle_path, configs, pcs,
                  [(mesh, vars(obj)) for mesh, obj in sorted(context.objects.items())],
                  sorted(context.mesh_pivots.items()), sorted(context.mesh_authored_centers.items()),
                  sorted(context.jbeam_positioned_flexbodies)):
        digest.update(record_key(value).encode())
    # 2026-11-25: Preserve part lookup order and hash the source text without
    # constructing a second escaped JSON copy of the whole JBeam index.
    for entries in (context.jbeam_texts, context.part_body_index):
        for key, value in entries.items():
            check()
            for field in (key, *(value if isinstance(value, tuple) else (value,))):
                data = field.encode()
                digest.update(len(data).to_bytes(8, "little"))
                digest.update(data)
        digest.update(b"\xff")
    return digest.hexdigest()


class OptionalPlacements:
    def __init__(self, core, context, meshes, cache, source, check):
        self.core = core
        self.context = context
        self.meshes = meshes
        self.cache = cache if source is not None else None
        self.source = source
        self.check = check
        self.unresolved = {}

    def witnesses(self):
        from beamxp.optional_fitments import optional_fitments
        fitments = optional_fitments(self.core, self.context, self.meshes, representative=True,
                                    cancel_check=self.check, disk_source=self.source)
        self.unresolved = fitments.unresolved
        return fitments.witnesses

    def load(self, scope):
        if self.cache is None:
            return
        self.key = record_key("placements", FITMENT_VERSION, PLACEMENT_VERSION, self.source, self.meshes, scope)
        record = self.cache.load(self.key)
        if record is not None:
            self.check()
            self.unresolved = record["unresolved"]
        return record

    def save(self, rows, skipped, rotations):
        if self.cache is not None:
            self.check()
            self.cache.store(self.key, {"rows": rows, "skipped": skipped, "rotations": rotations,
                                        "unresolved": self.unresolved})
