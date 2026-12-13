"""2026-10-26: Persistent original-face evidence shared by texture consumers.

Version this recipe when detection, domain construction or donation rules change.
Only complete material groups are saved; correction plans remain live decisions.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np

from beamxp.core.xml_cache import xml_cache_digest

# 2026-11-01: XML identity normalization preserves standard app entries without
# changing detection/domain rules, so their version remains valid.
# 2026-11-18: Preserve per-mesh opacity fallback alongside ordinary evidence;
# invalidate prepared pixels and preview bundles that used atlas-wide suppression.
CACHE_VERSION = 13  # 2026-12-13: Require colour strokes to coincide with relief on the receiving normal.
DEFAULT_MAX_BYTES = 512 * 1024 * 1024


def _digest(value):
    """2026-10-26: Stable structural identity without pickling Python objects."""
    def encode(item):
        if isinstance(item, np.ndarray):
            data = np.ascontiguousarray(item)
            return ["array", data.dtype.str, data.shape,
                    hashlib.sha256(data.view(np.uint8)).hexdigest()]
        if isinstance(item, np.generic):
            return item.item()
        if is_dataclass(item):
            return {f.name: encode(getattr(item, f.name)) for f in fields(item)}
        if isinstance(item, dict):
            return [[encode(k), encode(v)] for k, v in sorted(item.items(), key=lambda kv: str(kv[0]))]
        if isinstance(item, (tuple, list)):
            return [encode(v) for v in item]
        if isinstance(item, (set, frozenset)):
            return sorted(encode(v) for v in item)
        return item

    return hashlib.sha256(json.dumps(encode(value), sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


class EvidenceRecipe:
    """2026-10-26: Hash immutable inputs once per preparation, across its groups."""

    def __init__(self, context):
        from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

        self.context = context
        self.files = {}
        self.domains = {}
        loaded = context["loaded"]
        # 2026-10-26: Use the parsed tree, including in-memory edits; extraction
        # paths and timestamps change between builds without changing geometry.
        source_digest = context.get("source_digest")
        dae = source_digest() if source_digest is not None else xml_cache_digest(loaded.tree.getroot())
        # 2026-11-08: Steering references affect the upstream surgery sweep,
        # not detection/correction with supplied DomainMasks. Original-face
        # evidence force-mirrors its topology; final pixel work hashes the
        # resulting masks, axes, UV/XYZ and evidence instead. Keep references
        # in sweep_record and preparation_key, where they still affect geometry.
        ignored = {"texture_job_workers", "write_preview_png", "write_debug_overlays",
                   "enable_glyph_evidence_cache", "enable_decoded_texture_cache", "enable_correction_work_cache",
                   "steering_columns", "mesh_part_owners", "mesh_owner_slots"}
        config = {f.name: getattr(context["config"], f.name)
                  for f in fields(context["config"]) if f.name not in ignored}
        # 2026-10-29: Encoder choices cannot affect glyphs. Canonical values
        # preserve existing default-quality records while sharing other tiers.
        config["bc7_profile"] = rhd.DEFAULT_RHD_CONFIG.bc7_profile
        config["reuse_unchanged_dds_blocks"] = True
        self.base = _digest((CACHE_VERSION, dae, loaded.unit_scale, config,
                             context["mser_config"], context["relief_mser_config"],
                             rhd.DEFAULT_GLYPH_LAB_CONFIG))

    def member_digest(self, member):
        from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

        if member not in self.files:
            path = rhd.extract_archive_member(self.context["archive"], member)
            with path.open("rb") as stream:
                self.files[member] = hashlib.file_digest(stream, "sha256").hexdigest()
        return self.files[member]

    def key(self, tasks, *, source_domains=None):
        from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

        archive, loaded = self.context["archive"], self.context["loaded"]
        layers = []
        for index, task in enumerate(tasks):
            candidates = [
                (part, binding) for part, binding in rhd.scoped_parts_using_material(
                    archive, loaded, task.member, list(task.part_scope))
                if rhd._normalise_material_alias(binding.dae_material) == task.material
                and (binding.materials_member, binding.material_key) == task.material_layer_scope
            ]
            if not candidates:
                raise ValueError(f"no cacheable bindings for {task.member}")
            normals = rhd.normal_maps_for_layer_bindings(archive, candidates, task.member)
            opacity = rhd.authoritative_visibility_masks_for_layer_bindings(archive, candidates, task.member)
            members = sorted({task.member, *(m.member for m in normals), *(m.member for m in opacity)})
            scope = {(b.materials_member, b.material_key) for _, b in candidates}
            records = [r for r in archive.materials if (r.materials_member, r.key) in scope]
            masks = task.masks
            if source_domains is not None:
                # 2026-12-01: Original-face detection force-mirrors every part.
                # The source XML, units, config, symbols and bindings are already
                # pinned. Include the exact raster size and ordered part records.
                domain = ("original-face-mask-v1", *source_domains[index])
            elif id(masks) not in self.domains:
                # 2026-10-26: Derived island/plan caches mutate during detection;
                # only the authored inputs belong in a persistent identity.
                self.domains[id(masks)] = _digest((
                    masks.mirror, masks.rigid, masks.conflict_coverage,
                    masks.axis_map, masks.mirrored_uv, masks.mirrored_xyz,
                    masks.island_triangle_groups,
                ))
            if source_domains is None:
                domain = self.domains[id(masks)]
            layers.append((task.member, task.material, task.material_layer_scope,
                           task.part_scope, task.symbols, task.detection_size, task.detect,
                           domain, candidates, records, normals, opacity,
                           [(member, self.member_digest(member)) for member in members]))
        return _digest((self.base, layers))


class GlyphEvidenceCache:
    """2026-10-26: Atomic, bounded NPZ records; corrupt entries behave as misses."""

    def __init__(self, directory: Path, *, max_bytes=DEFAULT_MAX_BYTES):
        self.directory = Path(directory)
        self.max_bytes = max_bytes

    def path(self, key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid evidence cache key")
        return self.directory / f"{key}.npz"

    def load(self, key):
        from mesh_segmentation_transform.mirror_texture_for_rhd import (
            SharedLayerRegionEvidence,
        )

        path = self.path(key)
        try:
            with np.load(path, allow_pickle=False) as archive:
                document = json.loads(archive["manifest"].tobytes())
                if document["version"] != CACHE_VERSION or document["key"] != key:
                    return None
                result = []
                for entry in document["layers"]:
                    regions = tuple(tuple(r) for r in entry["regions"])
                    masks = tuple(None if name is None else archive[name].copy() for name in entry["masks"])
                    if len(masks) != len(regions) or any(
                        mask is not None and (mask.dtype != np.bool_ or mask.shape != (r[3], r[2]))
                        for r, mask in zip(regions, masks)
                    ):
                        return None
                    rotations = tuple(None if r is None else tuple(tuple(p) for p in r)
                                      for r in entry["rotations"])
                    if len(rotations) != len(regions):
                        return None
                    source = entry["source"]
                    source_key = (source[0], source[1], tuple(source[2]), *source[3:])
                    result.append((source_key, SharedLayerRegionEvidence(
                        tuple(entry["size"]), regions, rotations, masks,
                        None if entry["targets"] is None else tuple(entry["targets"]),
                        tuple(entry["opacity_sources"]), entry["opacity_fallback"],
                        independent_opacity=entry["independent_opacity"],
                        from_colour=entry["from_colour"],
                    )))
            try:
                path.touch()
            except OSError:
                pass
            return result
        except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile):
            return None

    def save(self, key, values):
        arrays, layers = {}, []
        for layer_index, (source, evidence) in enumerate(values):
            if not getattr(evidence, "cacheable", True):
                return False
            masks = []
            for index, region in enumerate(evidence.regions):
                mask = evidence.masks[index] if index < len(evidence.masks) else None
                name = None if mask is None else f"mask_{layer_index}_{index}"
                if name is not None:
                    if mask.shape != (region[3], region[2]):
                        return False
                    arrays[name] = np.asarray(mask, dtype=bool)
                masks.append(name)
            layers.append({"source": source, "size": evidence.size, "regions": evidence.regions,
                           "rotations": evidence.rotations, "masks": masks, "targets": evidence.target_stage_keys,
                           "opacity_sources": evidence.opacity_sources, "opacity_fallback": evidence.opacity_fallback,
                           "independent_opacity": evidence.independent_opacity, "from_colour": evidence.from_colour})
        arrays["manifest"] = np.frombuffer(json.dumps({
            "version": CACHE_VERSION, "key": key, "layers": layers,
        }, separators=(",", ":")).encode(), dtype=np.uint8)
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, **arrays)
            if temporary.stat().st_size > self.max_bytes:
                return False
            os.replace(temporary, self.path(key))
            self.prune()
            return True
        except OSError:
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def prune(self):
        entries = []
        for path in self.directory.glob("*.npz"):
            try:
                stat = path.stat()
                entries.append((stat.st_mtime_ns, path, stat.st_size))
            except OSError:
                continue
        total = sum(size for _, _, size in entries)
        for _, path, size in sorted(entries):
            if total <= self.max_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total -= size
            except OSError:
                continue


def cache_for_context(context, log):
    """2026-10-26: Separate from VehicleContext and disposable build workspaces."""
    if not context["config"].enable_glyph_evidence_cache:
        return None, None
    try:
        from beamxp.core.constants import USER_DATA_DIR

        return GlyphEvidenceCache(USER_DATA_DIR / "cache" / "glyph_evidence"), EvidenceRecipe(context)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        log(f"  glyph evidence cache unavailable; detecting normally: {exc}")
        return None, None
