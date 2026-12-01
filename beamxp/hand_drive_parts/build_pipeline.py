"""Implementation slice extracted from ``beamng_hand_drive_core``.

Original source lines 5810-6096. Import the public orchestration module
``beamng_hand_drive_core`` rather than this implementation module directly.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from beamxp import transform_helpers
from beamxp.build_progress import STAGE_COUNT, stage_label, work_counts
from beamxp.core.constants import (
    ACTION_OPPOSITE,
    ACTION_SKIP,
    ACTION_TO_LHD,
    ACTION_TO_RHD,
    APP_DIR,
    APP_SETTINGS_PATH,
    BUILD_BOTH,
    BUILD_CHOICES,
    BUILD_CONVERTED,
    BUILD_OFF,
    BUILD_ORIGINAL,
    HAND_AUTO,
    HAND_CHOICES,
    HAND_LHD,
    HAND_RHD,
    HAND_UNKNOWN,
    MODE_CHOICES,
    MODE_MIRROR,
    MODE_MIRROR_STRUCTURAL,
    MODE_MIRROR_POSITION,
    MODE_REPLACE_SOURCE,
    MODE_SKIP,
    MODE_TRANSLATE,
    NS,
    NUMBER_RE,
    PART_TEXTURE_CORRECTION_KEY,
    PREVIEW_FAR_LIMIT,
    PROJECTS_DIR,
    SOURCE_ROOT_DIR,
    STEERING_NAME_EXCLUDES,
    THIS_DIR,
    TOOL_VERSION,
    USER_DATA_DIR,
    WORKSPACE_DIR,
    default_beamng_mods_dir,
    default_user_data_dir,
)
from beamxp.core.files import (
    beamng_game_common_zips,
    clean_dir,
    common_zip_candidates,
    direct_vehicle_files,
    dts_workspace_name,
    fs_path,
    list_vehicle_files,
    load_jbeam_texts,
    make_zip,
    project_dir_for,
    read_json_file,
    safe_id,
    safe_project_segment,
    vehicle_catalog_entry_for_id,
    vehicle_ids_in_zip,
    vehicle_prefix,
    write_bytes_file,
    write_text_file,
    write_xml_tree,
    zip_member_path,
)
from beamxp.core.beam_json import parse_beamng_json
from beamxp.core.sjson import encode_beamng_json
from beamxp.core.models import (
    BakedMeshSpec,
    BuildResult,
    MeshPlacement,
    ResolvedMeshPosition,
    SharedBakeContext,
    SlotDef,
    VariantInfo,
    VehicleContext,
)
from beamxp.plates import generator as plate_generator

MOD_AUTHOR = "Telestang - BeamXP"
MOD_VERSION = "0.2.1"


def package_stem_for_context(context: VehicleContext) -> str:
    """The one identity a conversion has: this vehicle, out of this zip.

    One zip routinely holds several vehicles -- vivace.zip carries the vivace,
    the ardente and the tograc -- and the tool converts one of them at a time.
    Named the way ``project_dir_for`` names the project it came from: the zip,
    plus the vehicle when they differ.
    """
    source_segment = safe_project_segment(context.source_zip.stem)
    vehicle_segment = safe_project_segment(context.vehicle_id)
    if source_segment.lower() == vehicle_segment.lower():
        return vehicle_segment
    return f"{source_segment}_{vehicle_segment}"


def package_name_for_context(context: VehicleContext) -> str:
    """The output mod's filename.

    Carries the vehicle so converting the next vehicle out of the same zip does
    not overwrite this one in the mods folder.
    """
    return f"{package_stem_for_context(context)}_XP_conversion.zip"


def mod_id_for_context(context: VehicleContext) -> str:
    """The mod's Unique ID, derived from what it is rather than assigned.

    The mod manager reads its manifest from ``mod_info/<id>/info.json`` and
    matches that folder against ``[0-9a-zA-Z]*``
    (``core/modmanager.lua``), so the id is alphanumeric and, like a repo
    tagid, upper case. There is no registry to draw a number from, so it is a
    digest of the conversion's own identity: the same vehicle out of the same
    zip always rebuilds to the same id, two vehicles out of one zip never
    share one, and the XP prefix keeps it clear of a real repo tagid.
    """
    digest = hashlib.blake2b(
        package_stem_for_context(context).lower().encode("utf-8"), digest_size=4
    ).hexdigest()
    return f"XP{digest.upper()}"


def showcase_preview_for_build(
    context: VehicleContext,
    output_vehicle_dir: Path | None,
    generated_configs: Iterable[str],
    config_sources: dict[str, str] | None,
) -> Path | None:
    """The generated preview standing in for the whole build.

    The selector's tile image for this vehicle is already resolved the way the
    engine resolves it (``_tile_preview_member``); when that image is a config's
    own, the build's counterpart of that config is the same car, converted. A
    tile that shows the model image instead -- or a default that this build did
    not convert -- falls back to the first output by name, so the choice stays
    fixed for a given build rather than depending on dict order.
    """
    if output_vehicle_dir is None:
        return None
    outputs = sorted(str(name) for name in generated_configs if name)
    if not outputs:
        return None

    preferred: list[str] = []
    entry = vehicle_catalog_entry_for_id(context.source_zip, context.vehicle_id)
    tile_config = Path(entry.preview_member).stem if entry and entry.preview_member else ""
    if tile_config:
        sources = config_sources or {}
        preferred = [name for name in outputs if sources.get(name, name) == tile_config]

    for output_config in (*preferred, *outputs):
        for suffix in (".jpg", ".png", ".jpeg"):
            candidate = output_vehicle_dir / f"{output_config}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def mod_description_bbcode(
    context: VehicleContext,
    generated_configs: Iterable[str],
    image_path: str = "",
) -> str:
    """The mod's description page, as BBCode.

    ``repository-details.html`` binds the pane to ``modData.message``, which
    ``repository.js`` runs through ``Utils.parseBBCode``. The parser turns
    newlines into breaks and ``[img]`` into an ``<img>`` with that src verbatim
    (``ui-vue/src/services/content/bbcode_main.js``), so the build's own preview
    goes in the page by its in-game path. ``[url]`` is deliberately absent: the
    parser emits a Vue component for it that the Angular page cannot mount.
    """
    outputs = sorted(str(name) for name in generated_configs if name)
    lines: list[str] = []
    if image_path:
        lines.extend([f"[img]{image_path}[/img]", ""])
    lines.extend(
        [
            f"[b]{context.vehicle_id}[/b], hand-drive converted by BeamXP.",
            "",
            "This mod adds converted configurations alongside the vehicle they "
            "came from. Mirrored geometry, relocated interior parts, handed "
            "lighting and license plates are generated from the source vehicle, "
            "so the original stays installed and untouched.",
            "",
            f"[b]Requires:[/b] {context.source_zip.name} -- the configurations "
            "here reference its parts and meshes, and will not load without it.",
            "",
            f"[b]Configurations added ({len(outputs)}):[/b]",
            "[list]",
        ]
    )
    lines.extend(f"[*]{name}" for name in outputs)
    lines.extend(
        [
            "[/list]",
            "[i]Generated automatically. Conversion problems belong to the tool, "
            "not to the author of the source vehicle.[/i]",
        ]
    )
    return "\n".join(lines)


def write_mod_info(
    root: Path,
    context: VehicleContext,
    output_vehicle_dir: Path | None = None,
    generated_configs: Iterable[str] = (),
    config_sources: dict[str, str] | None = None,
) -> None:
    """Write the manifest the mod manager shows for this build.

    A mod the repository has never heard of is served to the UI by
    ``core_repository.requestModOffline``, which hands this file over as
    ``modData`` untouched -- so every field the mod pages bind has to be in it,
    spelled the way a repository entry spells it.

    Three of those spellings are not obvious:

    * the description page (``repository-details.html``) binds ``message``, not
      ``text``; ``text`` feeds only the older fallback panel, so both are set;
    * ``requestModOffline`` fills ``filesize`` from the file on disk, but only
      for a manifest that has a ``message`` -- so the size comes free, and
      guessing at it here would only get in the way;
    * ``last_update`` is multiplied by 1000 before the date filter sees it
      (``repository.js``), so it is epoch seconds. Anything else renders null.

    ``icon`` is set for the mod manager's own panel, which resolves it against
    this folder. The repository page cannot use it -- it rebuilds the icon as a
    beamng.com URL from ``path`` regardless -- which is why the description
    carries the preview itself.
    """
    mod_id = mod_id_for_context(context)
    mod_info = root / "mod_info" / mod_id
    mod_info.mkdir(parents=True, exist_ok=True)
    generated_configs = sorted(str(name) for name in generated_configs if name)
    source_name = conversion_source_name(context)
    title = f"{context.vehicle_id} BeamXP Conversion"
    tag_line = (
        f"Hand-drive conversion of {context.vehicle_id}, generated from "
        f"{context.source_zip.name}."
    )

    preview = showcase_preview_for_build(
        context, output_vehicle_dir, generated_configs, config_sources
    )
    thumbnail = f"preview{preview.suffix.lower()}" if preview is not None else ""
    if preview is not None:
        _atomic_copy_file(preview, mod_info / thumbnail)
    image_path = f"/mod_info/{mod_id}/{thumbnail}" if thumbnail else ""
    description = mod_description_bbcode(context, generated_configs, image_path)

    info: dict[str, object] = {
        "tagid": mod_id,
        "username": MOD_AUTHOR,
        "prefix_title": "BeamXP",
        "title": title,
        "tag_line": tag_line,
        "version_string": MOD_VERSION,
        "current_version_id": MOD_VERSION,
        "last_update": int(datetime.now(UTC).timestamp()),
        "category_title": "Configurations",
        # The panel hides its forum link for thread 1; this mod has no thread.
        "discussion_thread_id": 1,
        "filename": package_name_for_context(context),
        "path": f"{mod_id}/",
        "message": description,
        "text": description,
        # Kept from the pre-manifest layout: harmless to the mod manager, and
        # still the fields a human reads in the file itself.
        "name": title,
        "version": MOD_VERSION,
        "authors": MOD_AUTHOR,
        "description": description,
        "source": source_name,
    }
    if thumbnail:
        info["icon"] = thumbnail
        info["attachments"] = [
            {"filename": thumbnail, "thumb_filename": thumbnail, "title": title}
        ]

    write_text_file(mod_info / "info.json", encode_beamng_json(info, indent=2), encoding="utf-8")


def selected_variant_targets(
    context: VehicleContext,
    conversion: dict[str, object],
) -> tuple[dict[str, str], dict[str, str]]:
    targets, skipped, _source_hands = _selected_variant_targets_and_source_hands(context, conversion)
    return targets, skipped


def selected_variant_targets_and_source_hands(context, conversion):
    """2026-11-07: Expose export's full target resolution to background preparation."""
    return _selected_variant_targets_and_source_hands(context, conversion)


def _selected_variant_targets_and_source_hands(
    context: VehicleContext,
    conversion: dict[str, object],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    targets: dict[str, str] = {}
    skipped: dict[str, str] = {}
    source_hands: dict[str, str] = {}
    variants = conversion.get("variants", {})
    if not isinstance(variants, dict):
        return targets, skipped, source_hands
    for config_name, settings in variants.items():
        if config_name not in context.variants or not isinstance(settings, dict):
            continue
        if variant_build_mode(settings) not in {BUILD_CONVERTED, BUILD_BOTH}:
            continue
        source_hand = effective_source_hand(context, conversion, config_name)
        source_hands[config_name] = source_hand
        target = target_hand_for(source_hand, ACTION_OPPOSITE)
        if target is None:
            skipped[config_name] = f"No opposite target for source hand {source_hand}"
        else:
            targets[config_name] = target
    return targets, skipped, source_hands


def selected_output_plans(
    context: VehicleContext,
    conversion: dict[str, object],
    *,
    variant_targets: dict[str, str] | None = None,
    target_skipped: dict[str, str] | None = None,
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Expand each trim row into zero, one, or two generated configs."""
    targets = variant_targets
    skipped = dict(target_skipped or {})
    if targets is None:
        targets, skipped = selected_variant_targets(context, conversion)
    plans: list[dict[str, object]] = []
    variants = conversion.get("variants", {})
    if not isinstance(variants, dict):
        return plans, skipped
    for config_name, settings in sorted(variants.items()):
        if config_name not in context.variants or not isinstance(settings, dict):
            continue
        mode = variant_build_mode(settings)
        if mode in {BUILD_CONVERTED, BUILD_BOTH} and config_name in targets:
            target = targets[config_name]
            plans.append({
                "source": config_name,
                "kind": BUILD_CONVERTED,
                "targetHand": target,
                "output": variant_output_name(config_name, target),
            })
        if mode in {BUILD_ORIGINAL, BUILD_BOTH}:
            plans.append({
                "source": config_name,
                "kind": BUILD_ORIGINAL,
                "targetHand": None,
                "output": original_plate_output_name(config_name),
            })
    return plans, skipped


def split_authored_hand_drive_targets(
    context: VehicleContext,
    conversion: dict[str, object],
    variant_targets: dict[str, str],
    source_hands: dict[str, str] | None = None,
    *,
    check=lambda: None,
) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    """Resolve authored LHD/RHD swaps, keeping every variant in the build.

    An authored swap covers its own subtree only. The rest of the trim -- seats,
    pedals, mirrors, anything hung off the body rather than the dashboard --
    still needs the generated mirroring pass, so the two run together on the
    same variant instead of one displacing the other.
    """
    from beamxp import hand_drive_core as core
    from beamxp.build_preparation import prepared_authored_groups
    return dict(variant_targets), prepared_authored_groups(core, context, conversion, variant_targets, source_hands, check)


def generated_mesh_scope(
    context: VehicleContext,
    selected_configs: Iterable[str],
    authored_groups: dict[str, dict[str, object]],
    slot_pair_plans: dict[str, dict[str, object]] | None = None,
) -> set[str]:
    """Meshes the generated pass may transform.

    Per trim, everything the trim uses minus the parts an authored swap or a
    slot pair already resolves -- those land as stock opposite-side parts, and
    mirroring their meshes on top would undo the swap.
    """
    slot_pair_plans = slot_pair_plans or {}
    scope: set[str] = set()
    for config_name in selected_configs:
        covered = authored_group_meshes(context, authored_groups.get(config_name))
        covered |= authored_group_meshes(context, slot_pair_plans.get(config_name))
        scope.update(used_meshes_for_config(context, config_name) - covered)
        # 2026-11-04: A fitted dashboard can declare controls disabled by every
        # supplied config. Explicit edits from Inactive must reach those rows.
        for part_id in selected_parts_for_config(context, config_name)["parts"]:
            scope.update(part_mesh_names_for_context(context, str(part_id)) - covered)
    return scope


def relocation_meshes(
    context: VehicleContext,
    slot_pair_plans: dict[str, dict[str, object]],
) -> set[str]:
    """Meshes belonging to parts that must be rebuilt on the other side.

    A relocated part has no stock counterpart to inherit geometry from, so its
    meshes always need a mirrored bake regardless of the mode the user left on
    them -- the part is crossing the car either way.
    """
    meshes: set[str] = set()
    for plan in slot_pair_plans.values():
        for relocation in slot_pair_plan_relocations(plan):
            found = part_body_for_context(context, str(relocation.get("partId") or ""))
            if found is not None:
                meshes.update(part_mesh_names_for_context(context, str(relocation.get("partId") or "")))
    return {mesh for mesh in meshes if mesh in context.objects}


def _atomic_copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(target)


def _atomic_move_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    source.replace(temporary)
    temporary.replace(target)


def _same_copied_file(source: Path, target: Path) -> bool:
    try:
        source_stat = source.stat()
        target_stat = target.stat()
    except OSError:
        return False
    return (
        source_stat.st_size == target_stat.st_size
        and source_stat.st_mtime_ns == target_stat.st_mtime_ns
    )


def _copy_file_if_changed(source: Path, target: Path) -> bool:
    if _same_copied_file(source, target):
        return False
    _atomic_copy_file(source, target)
    return True


def _texture_correction_output_stem(source_zip: Path, dae_path: str) -> str:
    if dae_path.lower().endswith(".dts"):
        return dts_workspace_name(source_zip, dae_path)
    normalised_dae_path = dae_path.replace("\\", "/")
    stem = f"{source_zip.stem}_{Path(normalised_dae_path).stem}"
    return safe_project_segment(stem) or "texture_correction"


def _matching_loaded_dae_parts(
    loaded: object, mesh_ids: Iterable[str], dependency_ids: Iterable[str],
) -> tuple[list[object], list[str], dict[str, list[object]]]:
    wanted = {str(mesh_id) for mesh_id in mesh_ids}
    matched: list[object] = []
    matched_ids: set[str] = set()
    dependencies = {mesh_id: [] for mesh_id in dependency_ids}
    for part in getattr(loaded, "parts", ()) or ():
        aliases = {
            str(getattr(part, "key", "") or ""),
            str(getattr(part, "node_id", "") or ""),
            str(getattr(part, "node_name", "") or ""),
        }
        aliases.discard("")
        hits = aliases & wanted
        if hits:
            matched.append(part)
            matched_ids.update(hits)
        # 2026-12-01: Walk the scene once even when every other mesh must be
        # checked for shared atlases. Preserve scene order within each alias.
        for alias in aliases:
            if alias in dependencies:
                dependencies[alias].append(part)
    return matched, sorted(wanted - matched_ids), dependencies


def texture_correction_asset_archives(context: VehicleContext) -> list[Path]:
    """Ordered BeamNG virtual-asset search path for texture correction.

    A marked mesh's DAE can bind materials/textures shipped by the vehicle, a
    sibling stock archive, or any stock game vehicle archive. The source archive
    stays first so mods override stock assets when paths collide.
    """
    paths: list[Path] = []
    seen: set[str] = set()

    def add(candidate: Path) -> None:
        try:
            resolved = str(candidate.resolve(strict=False)).lower()
        except OSError:
            return
        if resolved in seen:
            return
        seen.add(resolved)
        if candidate.is_file():
            paths.append(candidate)

    generated_package = package_name_for_context(context).lower()

    add(context.source_zip)
    if context.source_zip.parent.is_dir():
        for candidate in sorted(context.source_zip.parent.glob("*.zip"), key=lambda item: item.name.lower()):
            # Generated conversion assets must not become inputs to the next
            # build, or corrected files recursively turn into *_rhd_rhd jobs.
            if candidate.name.lower() == generated_package:
                continue
            add(candidate)
    for common_zip in beamng_game_common_zips():
        parent = common_zip.parent
        if parent.is_dir():
            for candidate in sorted(parent.glob("*.zip"), key=lambda item: item.name.lower()):
                add(candidate)
        else:
            add(common_zip)
    return paths


def unreadable_texture_notice(
    failures: list[dict[str, str]],
    corrected: int,
    label: str,
    limit: int = 3,
) -> str | None:
    """Say that textures could not be read, or raise if none could be.

    A texture the exporter deliberately passes over is a finding; one it could
    not read at all is a fault, and until now both only reached the log.
    Andronisk's V60 lost all 26 of its textures to MAX_PATH and still produced
    a build that reported success, wearing every glyph the wrong way round.

    Correcting some and failing others stays non-fatal -- a mod may reference a
    texture it does not ship -- but correcting none of them is not a conversion
    worth shipping, so that raises.
    """
    if not failures:
        return None
    summary = "; ".join(
        f"{PurePosixPath(str(failure.get('texture') or '')).name}: "
        f"{failure.get('reason')}"
        for failure in failures[:limit]
    )
    if len(failures) > limit:
        summary += f"; and {len(failures) - limit} more"
    if corrected <= 0:
        raise RuntimeError(
            f"Texture correction read none of the {len(failures)} texture(s) "
            f"it was asked to correct for {label}: {summary}"
        )
    return (
        f"Texture correction could not read {len(failures)} texture(s): {summary}"
    )


def _short_digest(value: str, length: int = 8) -> str:
    return hashlib.blake2b(value.lower().encode("utf-8"), digest_size=8).hexdigest()[:length]


def texture_correction_workspace_root(context: VehicleContext, artifact_root: Path | None = None) -> Path:
    """Where the exporter unpacks the textures it is about to read.

    Deliberately not under the project directory. Every texture is opened by
    its extracted path, and Windows still refuses one longer than 260
    characters, so the budget has to cover the project name, this workspace,
    the archive name and whatever nesting the mod chose. Andronisk's V60 spends
    113 characters on
    ``vehicles/v60_andronisk/texture/v60_andronisk_int_texture/wood/...`` alone,
    which under the project directory came to 265-295 and failed to extract
    every one of its 26 textures -- the conversion then shipped with nothing
    corrected at all.

    A short temp root plus a digest of the archive path keeps the fixed part to
    about 45 characters, leaves the mod its full share, and still gives each
    archive its own directory.
    """
    # 2026-11-07: Background preparation and Build can overlap while a cancelled
    # worker exits. Their separate destinations must also own separate source
    # extractions; one must never replace another worker's open maps.
    # 2026-11-09: Extraction validates source CRC/size and the extracted file's
    # stamp before reuse, so unchanged sources survive successive exports.
    identity = str(context.project_dir)
    if artifact_root is not None:
        identity += "\0" + str(artifact_root.resolve())
    root = Path(tempfile.gettempdir()) / "bxw" / _short_digest(identity)
    return root


def export_texture_correction_artifacts(
    context: VehicleContext,
    artifact_root: Path,
    mesh_ids: Iterable[str],
    progress: Callable[[str], None] | None = None,
    progress_events: Callable[[dict[str, object]], None] | None = None,
    shared_atlas_dependency_targets: dict[str, set[str]] | None = None,
    force_mirrored_dependency_ids: set[str] | None = None,
    whole_mesh_mirror_ids: set[str] | None = None,
    texture_member_scope_by_source: dict[tuple[Path, str], set[str]] | None = None,
    bc7_quality: str | None = None,
    uv_flipped_materials: Mapping[str, frozenset[str]] | None = None,
    steering_columns: tuple = (),
    prepare_only: bool = False,
    check: Callable[[], None] = lambda: None,
    prepared_export=None,
    asset_archives=None,
    extraction_root: Path | None = None,
    preview_skins=None,
    part_owners_by_source=None,
) -> dict[str, object]:
    """Run the standalone atlas-correction exporter for marked meshes.

    ``artifact_root`` is a working directory, not part of the shipped mod. The
    exporter emits a full audit trail per job -- the corrected DDS, the PNG it
    was encoded from, debug and preview renders, the plan JSON, a per-mesh DAE
    and a Blender script -- and only the DDS is a game asset. Those are copied
    into the vehicle folder by _prepare_texture_correction_materials, so the
    rest has no business in the package: on the Ardente it was 1.01 GB of a
    1.20 GB zip, 842 MB of that in PNGs nothing loads.

    2026-11-07: ``prepare_only`` completes the same geometry/pixel work without
    encoding game textures. Preview, background preparation and Build consume
    the shared prepared result; each caller keeps its own output directory.
    """
    from concurrent.futures import CancelledError
    from beamxp.texture_workers import parallel_preparation_available

    selected = sorted({str(mesh_id) for mesh_id in mesh_ids if str(mesh_id) in context.objects})
    report: dict[str, object] = {
        "enabled": bool(selected),
        "requestedMeshes": selected,
        "jobs": [],
        "missing": [],
        "failures": [],
        # Textures the exporter could not read at all, as opposed to ones it
        # read and found nothing to correct on.
        "textureFailures": [],
    }
    if not selected:
        return report
    if progress is not None:
        progress(f"Preparing texture correction for {len(selected)} mesh(es)...")

    try:
        from mesh_segmentation_transform.mirror_texture_for_rhd import (
            DEFAULT_CONFIG as DEFAULT_MSER_CONFIG,
            DEFAULT_RELIEF_DETECTION_CONFIG,
            DEFAULT_RHD_CONFIG,
            texture_bindings_for_parts,
        )
        from mesh_segmentation_transform.prepared_correction import export_prepared_parts
        from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
            extract_archive_member,
            load_dae,
            scan_vehicle_archive,
        )
    except Exception as exc:  # pragma: no cover - depends on optional packages in packaged builds
        raise RuntimeError(
            "Texture correction was requested, but the standalone texture tooling "
            f"could not be loaded: {type(exc).__name__}: {exc}"
        ) from exc
    texture_config = replace(
        DEFAULT_RHD_CONFIG,
        steering_columns=steering_columns,
        detect_on_normal_map=True,
        write_debug_overlays=False,
        # Correct several atlases at once. The exporter defaults to serial
        # because a pool puts the work beyond reach of anything that patched
        # build_rhd_texture, which the tuning harness and much of the suite do;
        # a build patches nothing, so it opts in and lets the count be chosen.
        # 2026-11-10: Preparation requests an app-owned pool. Other daemon
        # consumers stay serial because Python forbids daemon grandchildren.
        texture_job_workers=0 if parallel_preparation_available() else 1,
        # 2026-11-14: Conversion builds pass Basic; direct tooling may choose a profile.
        bc7_profile=bc7_quality or DEFAULT_RHD_CONFIG.bc7_profile,
        # Nothing in a build reads the inspection PNG: materials are wired from
        # the DDS, and only a Blender preview ever opens the other copy.
        # Scintilla wrote 3.39 GB of them, against 0.74 GB of shipped DDS.
        write_preview_png=False,
    )

    by_source: dict[tuple[Path, str], list[str]] = {}
    for mesh_id in selected:
        obj = context.objects.get(mesh_id)
        if obj is None or not obj.dae_path:
            continue
        source_zip = obj.dae_source_zip or context.source_zip
        by_source.setdefault((source_zip, obj.dae_path), []).append(mesh_id)
    dependency_targets = shared_atlas_dependency_targets or {}
    if part_owners_by_source is None:
        part_owners_by_source = texture_correction_owners_by_source(
            context, {(str(path), member) for path, member in by_source}, check)
    forced_dependency_ids = force_mirrored_dependency_ids or set()
    # Whole-mesh mirrors force the sweep the same way a structural pair does,
    # but unlike one they have no reason to be deferred into their own export:
    # nothing about them can erase another mesh's mirrored domain, because a
    # forced part contributes mirrored triangles and never rigid ones.
    whole_mesh_mirror_ids = whole_mesh_mirror_ids or set()
    scoped_members_by_source = texture_member_scope_by_source or {}
    dependencies_by_source: dict[tuple[Path, str], list[str]] = {}
    for mesh_id in dependency_targets:
        if mesh_id in selected:
            continue
        obj = context.objects.get(mesh_id)
        if obj is None or not obj.dae_path:
            continue
        source_zip = obj.dae_source_zip or context.source_zip
        dependencies_by_source.setdefault((source_zip, obj.dae_path), []).append(mesh_id)
    auto_included_targets: dict[str, set[str]] = {}
    deferred_forced_meshes: set[str] = set()
    deferred_forced_scope: dict[tuple[Path, str], set[str]] = {}

    output_dir = artifact_root
    # 2026-11-18: Preview owns a disposable extraction root and consumes this
    # exact export plan through prepared_export's geometry/pixel collector.
    workspace_root = extraction_root or texture_correction_workspace_root(context, artifact_root)
    workspace_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_cache: dict[Path, object] = {}

    for (source_zip, dae_member), source_meshes in sorted(by_source.items(), key=lambda item: (str(item[0][0]).lower(), item[0][1].lower())):
        check()
        try:
            archive = archive_cache.get(source_zip)
            if archive is None:
                archive_workspace = workspace_root / _short_digest(str(source_zip))
                source_assets = [
                    candidate
                    for candidate in (texture_correction_asset_archives(context) if asset_archives is None else asset_archives)
                    if candidate != source_zip
                ]
                archive = scan_vehicle_archive(
                    source_zip,
                    archive_workspace,
                    asset_archives=source_assets,
                    cancel_check=check,
                )
                archive_cache[source_zip] = archive
            loaded = load_dae(extract_archive_member(
                archive, dae_member, private_shape=extraction_root is not None, cancel_check=check
            ))
        except CancelledError:
            raise
        except Exception as exc:
            report["failures"].append(
                {
                    "sourceZip": str(source_zip),
                    "dae": dae_member,
                    "meshes": sorted(source_meshes),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            if progress is not None:
                progress(f"Texture correction failed loading {Path(dae_member).name}")
            continue

        # Keep meshes from one DAE in one export so shared atlases are corrected
        # once with the full selected UV scope.
        wanted_meshes = sorted(source_meshes)
        job_dir = output_dir / _texture_correction_output_stem(source_zip, dae_member)
        clean_dir(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        log_lines: list[str] = []

        def log(line: object = "") -> None:
            log_lines.append(str(line))

        parts, missing, dependencies = _matching_loaded_dae_parts(
            loaded, wanted_meshes, dependencies_by_source.get((source_zip, dae_member), ())
        )
        if missing:
            report["missing"].append(
                {
                    "sourceZip": str(source_zip),
                    "dae": dae_member,
                    "meshes": missing,
                }
            )
        if not parts:
            continue
        if preview_skins is not None:
            from mesh_segmentation_transform.preview_skin_materials import fitted_skin_archive
            neighbours = [part for group in dependencies.values() for part in group]
            archive = fitted_skin_archive(archive, loaded, [*parts, *neighbours], preview_skins)
        texture_parts = list(parts)
        texture_part_keys = {part.key for part in texture_parts}
        forced_texture_part_keys: set[str] = set()
        selected_texture_members = set(
            texture_bindings_for_parts(archive, loaded, parts)
        )
        requested_member_scope = scoped_members_by_source.get((source_zip, dae_member))
        if requested_member_scope is not None:
            selected_texture_members.intersection_update(requested_member_scope)
        for dependency_mesh, dependency_parts in sorted(dependencies.items()):
            check()
            if not dependency_parts:
                continue
            dependency_members = set(
                texture_bindings_for_parts(archive, loaded, dependency_parts)
            )
            shared_members = selected_texture_members.intersection(dependency_members)
            if not shared_members:
                continue
            if dependency_mesh in forced_dependency_ids:
                for dependency_part in dependency_parts:
                    if dependency_part.key not in texture_part_keys:
                        texture_parts.append(dependency_part)
                        texture_part_keys.add(dependency_part.key)
                    forced_texture_part_keys.add(dependency_part.key)
                deferred_forced_meshes.add(dependency_mesh)
                deferred_forced_scope.setdefault((source_zip, dae_member), set()).update(
                    shared_members
                )
                auto_included_targets.setdefault(dependency_mesh, set()).update(
                    dependency_targets.get(dependency_mesh, ())
                )
                continue
            parts.extend(dependency_parts)
            wanted_meshes.append(dependency_mesh)
            auto_included_targets.setdefault(dependency_mesh, set()).update(
                dependency_targets.get(dependency_mesh, ())
            )
        wanted_meshes = sorted(set(wanted_meshes))
        # ``texture_parts`` is what the correction actually scopes jobs to, so
        # that is where a whole-mesh mirror has to be named to reach the sweep.
        scoped_part_keys = {part.key for part in texture_parts}
        forced_part_keys = (
            set(wanted_meshes).intersection(forced_dependency_ids)
            | (scoped_part_keys & whole_mesh_mirror_ids)
            | forced_texture_part_keys
        )
        matched_meshes = [mesh for mesh in wanted_meshes if mesh not in set(missing)]
        if progress is not None:
            progress(
                "Texture correction: "
                f"{len(parts)} mesh(es) from {Path(dae_member).name}..."
            )

        fitment = part_owners_by_source.get((str(source_zip), dae_member), {})
        declarations = fitment.get("part_owners", {})
        slot_by_owner = fitment.get("owner_slots", {})
        # 2026-12-01: Qualify DAE keys using every JBeam name for the node.
        # Keeping the whole shape's declarations also permits warm geometry-only edits.
        owners_by_key = []
        slots_by_key = []
        if declarations:
            for part in loaded.parts:
                owners = {owner for alias in (part.key, part.node_id, part.node_name)
                          for owner in declarations.get(alias, ())}
                if owners:
                    owners_by_key.append((part.key, tuple(sorted(owners))))
                    slots = {slot_by_owner.get(owner) for owner in owners}
                    if len(slots) == 1 and None not in slots:
                        slots_by_key.append((part.key, slots.pop()))
        try:
            preview = (prepared_export or export_prepared_parts)(
                archive,
                loaded,
                parts,
                job_dir,
                replace(texture_config, mesh_part_owners=tuple(owners_by_key),
                        mesh_owner_slots=tuple(slots_by_key),
                        adoptable_prop_meshes=tuple(sorted(whole_mesh_mirror_ids - forced_dependency_ids))),
                DEFAULT_MSER_CONFIG,
                bake=False,
                relief_mser_config=DEFAULT_RELIEF_DETECTION_CONFIG,
                log=log,
                texture_member_scope=selected_texture_members,
                force_mirrored_part_keys=forced_part_keys,
                texture_part_scope=texture_parts,
                uv_flipped_materials=uv_flipped_materials,
                progress=progress_events,
                prepare_only=prepare_only,
                check=check,
            )
            (job_dir / "texture_correction.log").write_text(
                "\n".join(log_lines) + ("\n" if log_lines else ""),
                encoding="utf-8",
            )
            texture_failures = [
                {
                    "sourceZip": str(source_zip),
                    "dae": dae_member,
                    "texture": str(failure.get("texture") or ""),
                    "reason": str(failure.get("reason") or ""),
                }
                for failure in getattr(preview, "texture_failures", ()) or ()
            ]
            # A part with no correctable atlas is skipped by the exporter
            # rather than failing its whole DAE, so the meshes it stands for
            # are reported as failures on their own.
            skipped_aliases: set[str] = set()
            for entry in getattr(preview, "failed_parts", ()) or ():
                source_part = entry.get("source_part") if isinstance(entry, dict) else None
                if not isinstance(source_part, dict):
                    continue
                aliases = {
                    str(source_part.get(key) or "")
                    for key in ("key", "node_id", "node_name")
                } - {""}
                skipped_aliases.update(aliases)
                report["failures"].append(
                    {
                        "sourceZip": str(source_zip),
                        "dae": dae_member,
                        "meshes": sorted(mesh for mesh in matched_meshes if mesh in aliases),
                        "error": str(entry.get("error") or "unknown error"),
                    }
                )
            corrected_meshes = [
                mesh for mesh in matched_meshes if mesh not in skipped_aliases
            ]
            report["jobs"].append(
                {
                    "sourceZip": str(source_zip),
                    "dae": dae_member,
                    "meshes": corrected_meshes,
                    "selectedParts": [
                        {
                            "key": str(getattr(part, "key", "") or ""),
                            "nodeId": str(getattr(part, "node_id", "") or ""),
                            "nodeName": str(getattr(part, "node_name", "") or ""),
                        }
                        for part in parts
                    ],
                    "textureScopeParts": [
                        {
                            "key": str(getattr(part, "key", "") or ""),
                            "nodeId": str(getattr(part, "node_id", "") or ""),
                            "nodeName": str(getattr(part, "node_name", "") or ""),
                        }
                        for part in texture_parts
                    ],
                    "outputDirectory": str(job_dir),
                    "reportPath": str(preview.report_path) if preview.report_path is not None else None,
                    "daePaths": [str(path) for path in preview.dae_paths],
                    "textureCount": len(preview.textures),
                    "textureFailures": texture_failures,
                    "forceMirroredMeshes": sorted(forced_part_keys),
                    "seconds": round(float(preview.seconds), 6),
                }
            )
            if texture_failures:
                report["textureFailures"].extend(texture_failures)
                notice = unreadable_texture_notice(
                    texture_failures, len(preview.textures), Path(dae_member).name
                )
                if notice and progress is not None:
                    progress(notice)
            if progress is not None:
                skipped = len(getattr(preview, "failed_parts", ()) or ())
                progress(
                    f"Texture correction finished {len(corrected_meshes)} mesh(es) "
                    f"in {float(preview.seconds):.1f}s"
                    + (f", skipped {skipped}" if skipped else "")
                    + (
                        f", {len(texture_failures)} texture(s) unreadable"
                        if texture_failures
                        else ""
                    )
                )
        except CancelledError:
            raise
        except Exception as exc:
            if log_lines:
                (job_dir / "texture_correction.log").write_text(
                    "\n".join(log_lines) + "\n",
                    encoding="utf-8",
                )
            report["failures"].append(
                {
                    "sourceZip": str(source_zip),
                    "dae": dae_member,
                    "meshes": matched_meshes,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            if progress is not None:
                progress(
                    f"Texture correction failed for {Path(dae_member).name}"
                )

    if report["failures"] and not report["jobs"]:
        first = report["failures"][0]
        raise RuntimeError(
            "Texture correction failed for marked mesh(es): "
            f"{', '.join(first.get('meshes', []))}: {first.get('error')}"
        )
    if deferred_forced_meshes:
        forced_report = export_texture_correction_artifacts(
            context,
            artifact_root / "structural_mirror",
            deferred_forced_meshes,
            progress=progress,
            progress_events=progress_events,
            force_mirrored_dependency_ids=deferred_forced_meshes,
            whole_mesh_mirror_ids=whole_mesh_mirror_ids,
            texture_member_scope_by_source=deferred_forced_scope,
            bc7_quality=bc7_quality,
            uv_flipped_materials=uv_flipped_materials,
            steering_columns=steering_columns,
            prepare_only=prepare_only,
            check=check,
            prepared_export=prepared_export,
            asset_archives=asset_archives,
            extraction_root=extraction_root,
            preview_skins=preview_skins,
            part_owners_by_source=part_owners_by_source,
        )
        for key in ("jobs", "missing", "failures"):
            values = forced_report.get(key, [])
            if isinstance(values, list):
                report[key].extend(values)
    report["autoIncludedTargets"] = {
        source: sorted(targets)
        for source, targets in sorted(auto_included_targets.items())
    }
    summary_path = output_dir / "texture_correction.report.json"
    report["reportPath"] = str(summary_path)
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


COLLADA_NS = "http://www.collada.org/2005/11/COLLADASchema"
ET.register_namespace("", COLLADA_NS)


def _collada_q(tag: str) -> str:
    return f"{{{COLLADA_NS}}}{tag}"


def _identity_matrix4() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _parse_collada_matrix(node: ET.Element) -> list[list[float]]:
    matrix = node.find("c:matrix", NS)
    if matrix is None or not matrix.text:
        return _identity_matrix4()
    try:
        values = [float(value) for value in matrix.text.split()]
    except ValueError:
        return _identity_matrix4()
    if len(values) != 16:
        return _identity_matrix4()
    return [values[0:4], values[4:8], values[8:12], values[12:16]]


def _matrix_multiply4(
    left: list[list[float]],
    right: list[list[float]],
) -> list[list[float]]:
    return [
        [sum(left[row][index] * right[index][col] for index in range(4)) for col in range(4)]
        for row in range(4)
    ]


def _collada_parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    parents: dict[ET.Element, ET.Element] = {}
    for parent in root.iter():
        for child in list(parent):
            parents[child] = parent
    return parents


def _collada_world_matrix(
    node: ET.Element,
    parents: dict[ET.Element, ET.Element],
) -> list[list[float]]:
    chain: list[ET.Element] = []
    current: ET.Element | None = node
    while current is not None:
        if current.tag == _collada_q("node"):
            chain.append(current)
        current = parents.get(current)
    matrix = _identity_matrix4()
    for item in reversed(chain):
        matrix = _matrix_multiply4(matrix, _parse_collada_matrix(item))
    return matrix


def _transform_point4(matrix: list[list[float]], point: list[float]) -> list[float]:
    x, y, z = point
    return [
        matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z + matrix[0][3],
        matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z + matrix[1][3],
        matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z + matrix[2][3],
    ]


def _transform_direction4(matrix: list[list[float]], direction: list[float]) -> list[float]:
    x, y, z = direction
    transformed = [
        matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z,
        matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z,
        matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z,
    ]
    length = math.sqrt(sum(value * value for value in transformed))
    if length > 0.0:
        return [value / length for value in transformed]
    return transformed


def _format_collada_floats(values: list[float]) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def _bake_geometry_transform(geometry: ET.Element, matrix: list[list[float]]) -> None:
    import numpy as np

    # 2026-09-20: stitching can bake a rigid piece into its source node's frame.
    # Follow COLLADA's attribute bindings when removing that frame during grouping;
    # source IDs are arbitrary and need not end in -positions or -normals.
    semantics = {
        item.get("source", "").lstrip("#"): item.get("semantic")
        for item in geometry.findall(".//c:input", NS)
        if item.get("semantic") in {"POSITION", "NORMAL", "TANGENT", "BINORMAL", "TEXTANGENT", "TEXBINORMAL"}
    }
    normal_matrix = None
    for source in geometry.findall(".//c:source", NS):
        source_id = source.get("id", "").lower()
        semantic = semantics.get(source.get("id", ""))
        if semantic is None:
            semantic = "POSITION" if source_id.endswith("-positions") else "NORMAL" if source_id.endswith("-normals") else None
        if semantic is None:
            continue
        array = source.find("c:float_array", NS)
        if array is None or not array.text:
            continue
        try:
            values = [float(value) for value in array.text.split()]
        except ValueError:
            continue
        baked = values.copy()
        accessor = source.find("c:technique_common/c:accessor", NS)
        stride = int(accessor.get("stride", "3")) if accessor is not None else 3
        offset = int(accessor.get("offset", "0")) if accessor is not None else 0
        count = int(accessor.get("count", str((len(values) - offset) // stride))) if accessor is not None else len(values) // stride
        if stride < 3:
            continue
        direction_matrix = matrix
        if semantic == "NORMAL":
            if normal_matrix is None:
                normal_matrix = np.linalg.inv(np.asarray(matrix)[:3, :3]).T.tolist()
            direction_matrix = normal_matrix
        for index in range(offset, min(len(values) - 2, offset + count * stride), stride):
            value = values[index:index + 3]
            baked[index:index + 3] = (_transform_point4(matrix, value) if semantic == "POSITION"
                                       else _transform_direction4(direction_matrix, value))
        array.text = _format_collada_floats(baked)


def _normalise_material_alias(value: str) -> str:
    value = value.strip().lstrip("#").lower()
    for suffix in ("-material", "_material"):
        value = value.removesuffix(suffix)
    return value


def _material_source_for_beamng(job_dir: Path, relative_path: str) -> Path:
    source = job_dir / relative_path
    name = source.name
    candidates: list[Path] = []
    if name.lower().endswith(".preview.png"):
        candidates.append(source.with_name(name[: -len(".preview.png")] + ".dds"))
        candidates.append(source.with_name(name[: -len(".preview.png")] + ".png"))
    if source.suffix.lower() == ".png":
        candidates.append(source.with_suffix(".dds"))
    candidates.append(source)
    for candidate in candidates:
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() == ".dds" and not _beamng_dds_size_supported(candidate):
            png = candidate.with_suffix(".png")
            if png.is_file():
                return png
            continue
        return candidate
    return source


def _beamng_dds_size_supported(path: Path) -> bool:
    """Reject compressed NPOT DDS files that BeamNG's texture loader rejects."""
    try:
        header = path.read_bytes()[:20]
    except OSError:
        return True
    if len(header) < 20 or header[:4] != b"DDS ":
        return True
    height = int.from_bytes(header[12:16], "little")
    width = int.from_bytes(header[16:20], "little")
    return (
        width > 0
        and height > 0
        and width & (width - 1) == 0
        and height & (height - 1) == 0
    )


def _material_skin_suffix_start(name: str) -> int:
    """Where BeamNG's skin-variant suffix begins in a material name, or -1.

    A skin is authored as ``<material>.<slotType>.<skinName>`` --
    ``scintilla_interior.skin_interior.luxe`` beside ``scintilla_interior`` --
    and a skin part is nothing but that pair of names:

        "scintilla_skin_interior_luxe": {
            "slotType" : "skin_interior",
            "skinName" : "luxe"
        }

    The engine rebinds by composing them onto whatever material the mesh
    actually binds, so the suffix has to survive on the end of any name we give
    that material or the rebinding has nothing to find.
    """
    for index in range(len(name)):
        if not name.startswith(".skin", index):
            continue
        after = index + len(".skin")
        if after == len(name) or name[after] in "._":
            return index
    return -1


def _split_material_skin_suffix(name: str) -> tuple[str, str]:
    """A material name as (base, skin suffix); the suffix is "" when plain."""
    index = _material_skin_suffix_start(name)
    if index <= 0:
        return name, ""
    return name[:index], name[index:]


def _texture_correction_material_name(alias: str, used: set[str]) -> str:
    """Allocate a corrected base material's name.

    A skin is *not* named here: it has to be named for the material it skins,
    so the correction suffix goes on the base and the skin suffix stays last,
    ``scintilla_interior_beamxp_tc.skin_interior.luxe``. Suffixing the whole
    alias instead gave ``scintilla_interior.skin_interior.luxe_beamxp_tc`` --
    a material no config could ever ask for, since the mesh binds
    ``scintilla_interior_beamxp_tc`` and the engine looks for that name plus
    the skin's slot and name. The prune pass then removed it as unreachable,
    quite correctly, and every mirrored mesh fell back to the base textures:
    ten of the scintilla's sixteen trims wore the wrong interior.

    Which base a skin belongs to is a question of scope rather than of naming,
    so the caller pairs them off with :func:`_matching_base_forks`.
    """
    base_alias = _split_material_skin_suffix(_normalise_material_alias(alias))[0]
    base = safe_id(f"{base_alias}_beamxp_tc") or "beamxp_texture_corrected"
    candidate = base
    counter = 2
    while candidate.lower() in used:
        candidate = f"{base}_{counter}"
        counter += 1
    used.add(candidate.lower())
    return candidate


def _matching_base_forks(
    forks: Iterable[tuple[tuple[str, ...], str]],
    part_keys: tuple[str, ...],
) -> list[str]:
    """The corrected bases a material scoped to ``part_keys`` should follow.

    Where a base was corrected once per mesh, a name derived from it has to be
    minted once per mesh too -- one copy cannot serve bases it is not named
    after. Naming it after whichever base happened to be minted last is how
    three of the scintilla's four corrected interiors ended up with no skins
    at all, and the fourth with all of them.
    """
    forks = list(forks)
    if not forks:
        return []
    if not part_keys:
        return list(dict.fromkeys(name for _scope, name in forks))
    scoped = [
        name
        for scope, name in forks
        if not scope or set(scope) & set(part_keys)
    ]
    return list(dict.fromkeys(scoped))


def _entry_source_material_for_alias(
    entry: dict[str, object],
    alias: str,
) -> dict[str, object] | None:
    target = _normalise_material_alias(alias)
    for item in entry.get("sourceMaterials", []) or []:
        if not isinstance(item, dict):
            continue
        material = item.get("material")
        if not isinstance(material, dict):
            continue
        names = [item.get("key"), *(item.get("aliases") or [])]
        if any(
            isinstance(name, str) and _normalise_material_alias(name) == target
            for name in names
        ):
            return copy.deepcopy(material)
    return None


def _vehicle_virtual_path(output_root: Path, path: Path) -> str:
    try:
        rel = path.relative_to(output_root)
    except ValueError:
        rel = path
    return "/" + rel.as_posix()


def _texture_reference_keys(value: str) -> tuple[str, ...]:
    value = value.replace("\\", "/").strip()
    if not value or value.startswith("@"):
        return ()
    path = value.lstrip("/")
    name = PurePosixPath(path).name.lower()
    stem = PurePosixPath(name).with_suffix("").as_posix().lower()
    keys = [path.lower(), name]
    if stem:
        keys.append(stem)
    return tuple(dict.fromkeys(keys))


def _register_texture_output(
    mapping: dict[str, str],
    source_reference: str,
    virtual_path: str,
) -> None:
    for key in _texture_reference_keys(source_reference):
        mapping.setdefault(key, virtual_path)


def _corrected_texture_file_name(
    target_dir: Path,
    material_name: str,
    source_name: str,
) -> str:
    """Name a corrected texture without spending the whole path budget on it.

    Both halves are named for the same atlas, so the obvious join says it
    twice. Andronisk's V60 minted a 106-character
    ``v60_andronisk_int_stitch_beamxp_tc.skin_interior.amber_int_v60_andronisk
    _int_stitch_amber_BC.color_rhd.dds`` which, staged under a project folder
    already 153 characters deep, came to exactly the 260 Windows refuses.

    The name is only trimmed when it will not fit, so a vehicle whose paths
    already fit keeps the names it has always written. When it is trimmed, both
    halves keep their distinguishing end and a digest of the full name keeps
    two corrections of one atlas apart.
    """
    name = f"{safe_id(material_name)}_{source_name}"
    room = 255 - len(str(target_dir)) - 1
    if len(name) <= room:
        return name

    suffix = PurePosixPath(source_name).suffix
    stem = source_name[: len(source_name) - len(suffix)]
    digest = _short_digest(name)
    budget = max(room - len(suffix) - len(digest) - 2, 8)
    material_room = budget // 2
    return (
        f"{safe_id(material_name)[:material_room]}"
        f"_{stem[-(budget - material_room):]}_{digest}{suffix}"
    )


def _shared_corrected_texture(
    source: Path,
    target_dir: Path,
    output_root: Path,
    material_name: str,
    shared: dict[tuple[str, str], str],
    stage_key: str = "",
) -> str:
    """Copy one corrected texture in, reusing any copy already staged of it.

    A corrected image was copied once per material that named it, and several
    materials routinely name one image: a switch base's off and on states are
    the same corrected file, and every skin of a trim carries its base's normal
    and roughness unchanged. Andronisk's V60 shipped 504.7 MB of corrected DDS
    holding 219.3 MB of distinct images -- one fabric atlas copied five times,
    once per skin, and its normal five times beside it. Keying on the
    exporter's own output file collapses exactly those.

    Two corrected images can also be identical without sharing an output file,
    because their *sources* were: etk800 ships ``etk800_interior_nm.normal``
    and ``etk800_interior_white_nm.normal``, the same bytes in the stock
    archive, since those skins differ only in colour. Over the eleven built
    vehicles 553 MB of 4.93 GB is a byte-for-byte repeat of something already
    staged, 316 MB of it on scintilla.

    Content alone is the wrong key for those -- it would leave a normal map
    reading a file named for a colour one -- so the content key is scoped to
    the stage that will read it. Stage, not the file-name suffix: BeamNG spells
    roughness, metallic, AO and opacity alike as ``.data``, and keying on that
    let scintilla's ``dash_leather_o.data`` opacity map answer a request for
    its ``dash_r.data`` roughness. A caller with no stage in hand keys on the
    output file, exactly as before.
    """
    if stage_key:
        try:
            payload = source.read_bytes()
        except OSError:
            payload = None
        if payload is not None:
            key = (str(target_dir), f"{stage_key}\0{hashlib.sha1(payload).hexdigest()}")
            existing = shared.get(key)
            if existing is not None:
                return existing
            destination = target_dir / _corrected_texture_file_name(
                target_dir, material_name, source.name
            )
            destination.write_bytes(payload)
            shutil.copystat(source, destination)
            virtual_path = _vehicle_virtual_path(output_root, destination)
            shared[key] = virtual_path
            return virtual_path

    key = (str(target_dir), str(source))
    existing = shared.get(key)
    if existing is not None:
        return existing
    destination = target_dir / _corrected_texture_file_name(
        target_dir, material_name, source.name
    )
    shutil.copy2(source, destination)
    virtual_path = _vehicle_virtual_path(output_root, destination)
    shared[key] = virtual_path
    return virtual_path


def _entry_corrected_texture_outputs(
    job_dir: Path,
    target_dir: Path,
    output_root: Path,
    material_name: str,
    entry: dict[str, object],
    shared_textures: dict[tuple[str, str], str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    target_dir.mkdir(parents=True, exist_ok=True)
    by_source: dict[str, str] = {}
    by_stage: dict[str, str] = {}
    shared = {} if shared_textures is None else shared_textures
    output_maps = entry.get("outputMaps")
    if isinstance(output_maps, list):
        for item in output_maps:
            if not isinstance(item, dict):
                continue
            member = item.get("member")
            stage_key = item.get("stageKey")
            relative = item.get("dds") or item.get("png") or item.get("preview")
            if not isinstance(member, str) or not isinstance(relative, str):
                continue
            source = _material_source_for_beamng(job_dir, relative)
            if not source.is_file():
                continue
            virtual_path = _shared_corrected_texture(
                source,
                target_dir,
                output_root,
                material_name,
                shared,
                stage_key if isinstance(stage_key, str) else "",
            )
            _register_texture_output(by_source, member, virtual_path)
            if isinstance(stage_key, str):
                by_stage.setdefault(stage_key, virtual_path)

    maps = entry.get("maps", {})
    if isinstance(maps, dict):
        for stage_key, relative in maps.items():
            if not isinstance(stage_key, str) or not isinstance(relative, str):
                continue
            source = _material_source_for_beamng(job_dir, relative)
            if not source.is_file():
                continue
            virtual_path = _shared_corrected_texture(
                source, target_dir, output_root, material_name, shared, stage_key
            )
            by_stage.setdefault(stage_key, virtual_path)
            _register_texture_output(by_source, relative, virtual_path)
    return by_source, by_stage


def _stage_texture_reference(stage: dict[str, object]) -> str:
    for key in ("baseColorMap", "colorMap", "diffuseMap"):
        value = stage.get(key)
        if isinstance(value, str) and value.strip() and not value.lstrip().startswith("@"):
            return value
    return ""


def _source_material_score(
    material: dict[str, object],
    base_member: str,
) -> int:
    stages = material.get("Stages")
    if not isinstance(stages, list):
        return 0
    wanted = set(_texture_reference_keys(base_member))
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        if any(key in wanted for key in _texture_reference_keys(_stage_texture_reference(stage))):
            return 2
    return 1


def _select_source_material(entry: dict[str, object]) -> dict[str, object] | None:
    materials = entry.get("sourceMaterials")
    if not isinstance(materials, list):
        return None
    output_maps = entry.get("outputMaps")
    base_member = ""
    if isinstance(output_maps, list):
        for item in output_maps:
            if isinstance(item, dict) and item.get("stageKey") == "baseColorMap":
                member = item.get("member")
                if isinstance(member, str):
                    base_member = member
                    break
    best: tuple[int, dict[str, object]] | None = None
    for item in materials:
        if not isinstance(item, dict):
            continue
        material = item.get("material")
        if not isinstance(material, dict):
            continue
        score = _source_material_score(material, base_member) if base_member else 1
        if best is None or score > best[0]:
            best = (score, material)
    return copy.deepcopy(best[1]) if best is not None else None


def _duplicate_safe_material_alias(value: str) -> str:
    alias = _normalise_material_alias(value)
    duplicate = re.match(r"^(?P<base>.+?)(?:[._]\d{3})$", alias)
    return duplicate.group("base") if duplicate is not None else alias


def _switch_base_aliases_for_source_aliases(
    source_aliases: Iterable[str],
    all_source_exact_keys: set[str],
) -> set[str]:
    bases: set[str] = set()
    for alias in source_aliases:
        key = _duplicate_safe_material_alias(alias)
        suffix = "_off"
        if key.endswith(suffix) and len(key) > len(suffix):
            bases.add(key[: -len(suffix)])
    return bases


def _entry_material_variants(
    entry: dict[str, object],
    aliases: list[str],
) -> list[tuple[list[str], dict[str, object] | None]]:
    source_materials = entry.get("sourceMaterials")
    if not isinstance(source_materials, list):
        return [(aliases, _select_source_material(entry))]

    variants: list[tuple[list[str], dict[str, object] | None]] = []
    seen_sources: set[tuple[str, ...]] = set()
    all_source_exact_keys = {
        _duplicate_safe_material_alias(alias)
        for item in source_materials
        if isinstance(item, dict)
        for alias in (
            item.get("aliases", [])
            if isinstance(item.get("aliases"), list)
            else [item.get("key")]
        )
        if isinstance(alias, str) and _duplicate_safe_material_alias(alias)
    }
    for item in source_materials:
        if not isinstance(item, dict):
            continue
        material = item.get("material")
        if not isinstance(material, dict):
            continue
        report_aliases = [
            str(alias)
            for alias in item.get("aliases", [])
            if isinstance(alias, str) and alias.strip()
        ]
        if not report_aliases:
            key = item.get("key")
            if isinstance(key, str) and key.strip():
                report_aliases = [key]
        source_exact_keys = {
            _duplicate_safe_material_alias(alias)
            for alias in report_aliases
            if _duplicate_safe_material_alias(alias)
        }
        switch_base_aliases = _switch_base_aliases_for_source_aliases(
            report_aliases,
            all_source_exact_keys,
        )
        if not source_exact_keys:
            continue
        source_signature = tuple(sorted(source_exact_keys))
        if source_signature in seen_sources:
            continue
        seen_sources.add(source_signature)

        variant_aliases: list[str] = []
        for alias in (*report_aliases, *aliases):
            alias_key = _duplicate_safe_material_alias(alias)
            if (
                alias_key in source_exact_keys
                or alias_key in switch_base_aliases
            ) and alias not in variant_aliases:
                variant_aliases.append(alias)
        variants.append((variant_aliases or report_aliases, copy.deepcopy(material)))

    return variants or [(aliases, _select_source_material(entry))]


def _retarget_material_document(
    material: dict[str, object],
    material_name: str,
    by_source: dict[str, str],
    _by_stage: dict[str, str],
) -> dict[str, object]:
    material["name"] = material_name
    material["mapTo"] = material_name
    stages = material.get("Stages")
    if not isinstance(stages, list):
        stages = [{}]
        material["Stages"] = stages
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        for key, value in list(stage.items()):
            if not isinstance(value, str):
                continue
            replacement = next(
                (by_source[source_key] for source_key in _texture_reference_keys(value) if source_key in by_source),
                None,
            )
            if replacement is not None:
                stage[key] = replacement
    return material


def _fallback_texture_correction_material(
    material_name: str,
    copied_maps: dict[str, str],
) -> dict[str, object]:
    stage: dict[str, object] = {}
    for key in (
        "baseColorMap",
        "normalMap",
        "roughnessMap",
        "metallicMap",
        "ambientOcclusionMap",
        "opacityMap",
    ):
        if key in copied_maps:
            stage[key] = copied_maps[key]
    if "metallicMap" in stage:
        stage.setdefault("metallicFactor", 1)
    return {
        "name": material_name,
        "mapTo": material_name,
        "class": "Material",
        "Stages": [stage],
        "doubleSided": True,
        "dynamicCubemap": True,
        "materialTag0": "beamng",
        "materialTag1": "vehicle",
        "translucentBlendOp": "None",
        "version": 1.5,
    }


_DAE_MATERIAL_SYMBOL_RE = re.compile(r'<instance_material[^>]*\bsymbol="([^"]+)"')
_DAE_MATERIAL_ID_RE = re.compile(r'<material[^>]*\bid="([^"]+)"')


def _glowmap_material_references(text: str) -> set[str]:
    references: set[str] = set()

    def collect(glow_text: str) -> tuple[str, int]:
        for key, _start, _end, value_text in _top_level_jbeam_object_entries(glow_text):
            if key:
                references.add(key)
            for match in _GLOW_MATERIAL_STATE_RE.finditer(value_text):
                material = _decode_jbeam_string(f'"{match.group("material")}"')
                if material:
                    references.add(material.lstrip("@"))
        return glow_text, 0

    _replace_all_jbeam_object_regions(text, "glowMap", collect)
    return {_normalise_material_alias(reference) for reference in references}


def _materials_bound_by_generated_meshes(output_vehicle_dir: Path) -> set[str]:
    """Every material name the generated assets can reach."""
    bound: set[str] = set()
    for path in output_vehicle_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".dae":
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            bound.update(_DAE_MATERIAL_SYMBOL_RE.findall(text))
            for value in _DAE_MATERIAL_ID_RE.findall(text):
                bound.add(value)
                if value.endswith("-material"):
                    bound.add(value[: -len("-material")])
        elif path.suffix.lower() == ".jbeam":
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            bound.update(_glowmap_material_references(text))
    return bound


def prune_unused_texture_correction_assets(
    output_root: Path,
    output_vehicle_dir: Path,
) -> dict[str, object]:
    """Drop corrected materials and textures no generated mesh ended up binding.

    The exporter corrects every material alias it finds in a source DAE, but
    only the aliases the generated meshes turn out to use get bound into them,
    and which those are is not known until integration has run. Whatever is
    left over is a full texture set nothing can ever sample: on the Ardente the
    racing interior's alcantar and alumin variants are corrected and never
    bound, which is 69.9 MB of DDS in a 189.6 MB package.

    A skin variant is reachable without ever being bound: no mesh names
    ``..._beamxp_tc.skin_interior.luxe``, the engine composes it at runtime from
    the material the mesh does bind and the skin part the config selected. So a
    skin is kept exactly when the base it skins is kept, and dropped with it.

    Runs on the finished output rather than predicting up front, so it cannot
    be wrong about what is in use, and only ever removes files inside the
    generated vehicle folder.
    """
    bound = _materials_bound_by_generated_meshes(output_vehicle_dir)

    def reachable(name: str) -> bool:
        return name in bound or _split_material_skin_suffix(name)[0] in bound
    removed_materials: list[str] = []
    removed_files: list[str] = []
    freed = 0
    for material_file in sorted(output_vehicle_dir.rglob("beamxp_texture_correction.materials.json")):
        try:
            document = json.loads(material_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(document, dict):
            continue
        keep = {name: body for name, body in document.items() if reachable(name)}
        drop = {name: body for name, body in document.items() if not reachable(name)}
        if not drop:
            continue

        def texture_paths(entry: object) -> set[str]:
            return set(re.findall(r'"([^"]*\.(?:dds|png|jpg|jpeg))"', encode_beamng_json(entry)))

        still_used = set().union(*(texture_paths(b) for b in keep.values())) if keep else set()
        for name, body in drop.items():
            removed_materials.append(name)
            for reference in texture_paths(body) - still_used:
                candidate = output_root / reference.lstrip("/")
                # never reach outside the folder this build generated
                if not candidate.is_file() or output_vehicle_dir not in candidate.parents:
                    continue
                freed += candidate.stat().st_size
                removed_files.append(reference)
                candidate.unlink()
        if keep:
            write_text_file(material_file, encode_beamng_json(keep, indent=2), encoding="utf-8")
        else:
            material_file.unlink()
    return {
        "removedMaterials": sorted(removed_materials),
        "removedTextures": sorted(removed_files),
        "bytesFreed": freed,
    }


@dataclass
class SwitchBaseFork:
    """One mesh's private name for a material the glowMap switches.

    A glowMap base is not a material anyone authored -- ``lc500_intemissive``
    appears only as a DAE symbol and a glowMap key, and ``materials.lua``
    stubs it at load (``if not scenetree.findObject(orgMat) then ...``). What
    it really is, is the handle by which a mesh and a glowMap entry find each
    other: ``getMeshesContainingMaterial(orgMat)``.

    Correcting per mesh gives one mesh's copy of a texture, but the handle
    stayed shared, so a single glowMap entry had to answer for every mesh
    carrying it and the last correction minted won. Minting a handle per mesh
    is what gives the entry somewhere per-mesh to attach to.
    """

    alias: str
    name: str
    part_keys: tuple[str, ...] = ()
    states: dict[str, str] = field(default_factory=dict)


class TextureCorrectionMaterials(dict[str, str]):
    """Alias -> corrected material, with the per-mesh overrides one atlas needs.

    Reads as the flat union it has always been, so reporting and the glowMap
    pass see every corrected material.  ``for_part`` narrows it to one source
    mesh, which matters only where a texture was corrected more than once: the
    LC500's two interiors both fill ``lc500_interior`` with ``coreSlot:true``
    and both paint ``lc500_screens``, but they disagree about every texel of
    screen.dds, so each needs its own answer under the same alias.  Retargeting
    both meshes off the flat map hands the second whichever correction was
    minted first, which is the wrong atlas rather than merely an uncorrected
    one.

    A mesh no scoped entry names keeps only the unscoped aliases -- it was not
    part of that texture's correction, so it stays on the shipped texture.
    """

    def __init__(
        self,
        shared: Mapping[str, str] | None = None,
        by_part: Mapping[str, Mapping[str, str]] | None = None,
        switch_forks: Iterable[SwitchBaseFork] = (),
    ) -> None:
        self.shared: dict[str, str] = dict(shared or {})
        self.by_part: dict[str, dict[str, str]] = {
            str(key): dict(value) for key, value in (by_part or {}).items()
        }
        self.switch_forks: list[SwitchBaseFork] = list(switch_forks)
        super().__init__(self.shared)
        for scoped in self.by_part.values():
            for alias, material in scoped.items():
                self.setdefault(alias, material)

    def for_part(self, part_key: str) -> dict[str, str]:
        if not self.by_part:
            return dict(self)
        return {**self.shared, **self.by_part.get(part_key, {})}

    def switch_bases_for_part(self, part_key: str) -> dict[str, str]:
        """The base aliases this mesh should bind instead of the shared name.

        A fork with no part keys speaks for every mesh, exactly as an unscoped
        correction does; a scoped one binds only the meshes it names, so a
        mesh nothing corrected keeps the original handle and the stock states.
        """
        bases: dict[str, str] = {}
        for fork in self.switch_forks:
            if fork.part_keys and part_key not in fork.part_keys:
                continue
            if fork.alias in bases and not fork.part_keys:
                # A fork that names this mesh outranks one speaking for every
                # mesh: it exists precisely because this mesh differed.
                continue
            bases[fork.alias] = fork.name
        return bases


def _prepare_texture_correction_materials(
    job_dir: Path,
    target_dir: Path,
    output_root: Path,
) -> TextureCorrectionMaterials:
    manifest = job_dir / "rhd_materials.json"
    if not manifest.is_file():
        return TextureCorrectionMaterials()
    document = json.loads(manifest.read_text(encoding="utf-8"))
    entries = document.get("materials", []) if isinstance(document, dict) else []
    material_file = target_dir / "beamxp_texture_correction.materials.json"
    existing: dict[str, object] = {}
    if material_file.is_file():
        try:
            loaded = json.loads(material_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    shared: dict[str, str] = {}
    by_part: dict[str, dict[str, str]] = {}
    used_names = {str(key).lower() for key in existing}
    # base alias -> every corrected base minted for it, as (part scope, name).
    # Correcting per mesh mints several bases under one alias, so a base is
    # identified by the meshes it was corrected for and not by its alias alone;
    # anything named after a base has to pick the one its own mesh binds.
    base_forks: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    for key in existing:
        base_alias, skin_suffix = _split_material_skin_suffix(str(key).lower())
        if not skin_suffix and base_alias.endswith("_beamxp_tc"):
            base_forks.setdefault(base_alias[: -len("_beamxp_tc")], []).append(((), str(key)))

    pending: list[tuple[list[str], dict[str, object] | None, dict[str, object]]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        aliases = [str(alias) for alias in entry.get("aliases", []) if str(alias).strip()]
        maps = entry.get("maps", {})
        if not aliases or not isinstance(maps, dict):
            continue
        for variant_aliases, source_material in _entry_material_variants(entry, aliases):
            if variant_aliases:
                pending.append((variant_aliases, source_material, entry))

    def entry_part_keys(entry: dict[str, object]) -> tuple[str, ...]:
        # ``partKeys`` is present only where the exporter corrected one texture
        # more than once, and names the meshes this copy was corrected for.
        return tuple(
            sorted(
                str(key)
                for key in (entry.get("partKeys") or [])
                if isinstance(key, str) and key.strip()
            )
        )

    def is_skin(item: tuple[list[str], dict[str, object] | None, dict[str, object]]) -> bool:
        return bool(_split_material_skin_suffix(_normalise_material_alias(item[0][0]))[1])

    # Skins and glowMap bases are both named for a base, so every base has to
    # be minted first -- a manifest lists them in whatever order the exporter
    # found them.
    skins = [item for item in pending if is_skin(item)]
    # (base alias, part scope) -> the base's own document, if the vehicle
    # authored one, and the texture maps to retarget it through.
    switch_sources: dict[
        tuple[str, tuple[str, ...]],
        tuple[dict[str, object] | None, dict[str, str], dict[str, str]],
    ] = {}
    # A glowMap state is scoped by its base as well as its mesh.  Several bases
    # can deliberately reuse one state material on one mesh while sampling
    # different UV islands from it (the EV3's P/R/N/D glyphs do exactly that).
    # ``by_part[part][state]`` cannot distinguish those corrections, so retain
    # the base dimension until each SwitchBaseFork is assembled.
    switch_shared_states: dict[str, dict[str, str]] = {}
    switch_states_by_part: dict[str, dict[str, dict[str, str]]] = {}
    # Copied content -> the one path every material naming it shares. Spans
    # states and skins, because that is where the copies repeat.
    shared_textures: dict[tuple[str, str], str] = {}

    for variant_aliases, source_material, entry in pending:
        if is_skin((variant_aliases, source_material, entry)):
            continue
        material_name = _texture_correction_material_name(variant_aliases[0], used_names)
        part_keys = entry_part_keys(entry)
        for alias in variant_aliases:
            normalised = _normalise_material_alias(alias)
            if part_keys:
                for part_key in part_keys:
                    by_part.setdefault(part_key, {}).setdefault(normalised, material_name)
            else:
                shared.setdefault(normalised, material_name)
        switch_bases = {
            _normalise_material_alias(base_alias)
            for base_alias in (entry.get("switchBaseAliases", []) or [])
            if isinstance(base_alias, str) and base_alias.strip()
        }
        for base_alias in switch_bases:
            if part_keys:
                for part_key in part_keys:
                    routed_states = (
                        switch_states_by_part.setdefault(base_alias, {}).setdefault(
                            part_key, {}
                        )
                    )
                    for alias in variant_aliases:
                        routed_states.setdefault(
                            _normalise_material_alias(alias), material_name
                        )
            else:
                routed_states = switch_shared_states.setdefault(base_alias, {})
                for alias in variant_aliases:
                    routed_states.setdefault(
                        _normalise_material_alias(alias), material_name
                    )
        base_forks.setdefault(
            _split_material_skin_suffix(_normalise_material_alias(variant_aliases[0]))[0],
            [],
        ).append((part_keys, material_name))

        by_source, by_stage = _entry_corrected_texture_outputs(
            job_dir,
            target_dir,
            output_root,
            material_name,
            entry,
            shared_textures,
        )
        if source_material is not None:
            existing[material_name] = _retarget_material_document(
                source_material,
                material_name,
                by_source,
                by_stage,
            )
        else:
            existing[material_name] = _fallback_texture_correction_material(
                material_name,
                by_stage,
            )

        for base_alias in switch_bases:
            switch_sources.setdefault(
                (base_alias, part_keys),
                (_entry_source_material_for_alias(entry, base_alias), by_source, by_stage),
            )

    switch_forks: list[SwitchBaseFork] = []
    for base_alias, part_keys in sorted(switch_sources):
        fork_name = _texture_correction_material_name(base_alias, used_names)
        # The states are the corrections exported for this base on this mesh.
        # One glowMap entry can switch to several materials, while several
        # entries on that mesh can reuse those material names over different UV
        # islands.  Keeping both axes makes each entry choose its own copy.
        states = dict(switch_shared_states.get(base_alias, {}))
        for part_key in part_keys:
            states.update(
                switch_states_by_part.get(base_alias, {}).get(part_key, {})
            )
        switch_forks.append(SwitchBaseFork(base_alias, fork_name, part_keys, states))
        base_forks.setdefault(base_alias, []).append((part_keys, fork_name))

        # The fork name is what the DAE binds for this mesh, so it has to name
        # a material as well as a glowMap key. Minting the name without the
        # document left Andronisk's door panel bound to
        # v60_andronisk_int_buttons_beamxp_tc_3, which nothing defined: no base
        # texture, and a trigger resolving to nothing, so its switches lit as
        # bare emissive blocks with the glyphs missing.
        fork_source, fork_by_source, fork_by_stage = switch_sources[
            (base_alias, part_keys)
        ]
        if fork_source is not None:
            existing[fork_name] = _retarget_material_document(
                fork_source, fork_name, fork_by_source, fork_by_stage
            )
        else:
            existing[fork_name] = _fallback_texture_correction_material(
                fork_name, fork_by_stage
            )
        # A glowMap base is usually a bare handle the engine stubs, but where
        # the vehicle did author one, the mesh has to keep finding a document
        # under the name it now binds.
        source_material, by_source, by_stage = switch_sources[(base_alias, part_keys)]
        if source_material is not None:
            existing[fork_name] = _retarget_material_document(
                copy.deepcopy(source_material),
                fork_name,
                by_source,
                by_stage,
            )

    for variant_aliases, source_material, entry in skins:
        base_alias, skin_suffix = _split_material_skin_suffix(
            _normalise_material_alias(variant_aliases[0])
        )
        skin_suffix = safe_id(skin_suffix)
        part_keys = entry_part_keys(entry)
        targets = _matching_base_forks(base_forks.get(base_alias, ()), part_keys)
        if not targets:
            # Nothing corrected this skin's base, so its meshes still bind the
            # shipped one and the engine composes the shipped skin. A copy
            # named after a base no mesh binds could only be pruned.
            continue
        by_source, by_stage = _entry_corrected_texture_outputs(
            job_dir,
            target_dir,
            output_root,
            f"{targets[0]}{skin_suffix}",
            entry,
            shared_textures,
        )
        for fork_name in targets:
            material_name = f"{fork_name}{skin_suffix}"
            if material_name.lower() in used_names:
                continue
            used_names.add(material_name.lower())
            for alias in variant_aliases:
                normalised = _normalise_material_alias(alias)
                if part_keys:
                    for part_key in part_keys:
                        by_part.setdefault(part_key, {}).setdefault(normalised, material_name)
                else:
                    shared.setdefault(normalised, material_name)
            if source_material is not None:
                existing[material_name] = _retarget_material_document(
                    copy.deepcopy(source_material),
                    material_name,
                    by_source,
                    by_stage,
                )
            else:
                existing[material_name] = _fallback_texture_correction_material(
                    material_name,
                    by_stage,
                )

    materials = TextureCorrectionMaterials(shared, by_part, switch_forks)
    if materials or switch_forks:
        material_file.write_text(encode_beamng_json(existing, indent=2) + "\n", encoding="utf-8")
    return materials


def _texture_correction_switch_base_aliases(job_dir: Path) -> set[str]:
    manifest = job_dir / "rhd_materials.json"
    if not manifest.is_file():
        return set()
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return set()
    entries = document.get("materials", []) if isinstance(document, dict) else []
    aliases: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for alias in entry.get("switchBaseAliases", []):
            if isinstance(alias, str) and alias.strip():
                aliases.add(_normalise_material_alias(alias))
    return aliases


def _retarget_collada_materials(root: ET.Element, alias_to_material: dict[str, str]) -> None:
    if not alias_to_material:
        return
    for primitive in root.findall(".//*[@material]", NS):
        material = primitive.get("material") or ""
        replacement = alias_to_material.get(_normalise_material_alias(material))
        if replacement:
            primitive.set("material", replacement)
    for binding in root.findall(".//c:instance_material", NS):
        aliases = [
            binding.get("symbol") or "",
            (binding.get("target") or "").lstrip("#"),
        ]
        replacement = next(
            (
                alias_to_material[_normalise_material_alias(alias)]
                for alias in aliases
                if _normalise_material_alias(alias) in alias_to_material
            ),
            None,
        )
        if replacement:
            binding.set("symbol", replacement)
            binding.set("target", f"#{replacement}-material")


def _collada_child(root: ET.Element, name: str) -> ET.Element | None:
    return root.find(f"./c:{name}", NS)


def _ensure_collada_library(root: ET.Element, name: str) -> ET.Element:
    existing = _collada_child(root, name)
    if existing is not None:
        return existing
    library = ET.Element(_collada_q(name))
    children = list(root)
    insert_at = next(
        (
            index
            for index, child in enumerate(children)
            if child.tag in {
                _collada_q("library_effects"),
                _collada_q("library_materials"),
                _collada_q("library_geometries"),
                _collada_q("library_visual_scenes"),
            }
        ),
        len(children),
    )
    root.insert(insert_at, library)
    return library


def _collada_material_aliases(material: ET.Element) -> set[str]:
    aliases = {
        material.get("id") or "",
        material.get("name") or "",
    }
    return {_normalise_material_alias(alias) for alias in aliases if alias}


def _clone_collada_library_entry(
    source_root: ET.Element,
    target_root: ET.Element,
    library_name: str,
    entry_id: str,
) -> None:
    target_library = _ensure_collada_library(target_root, library_name)
    if any(child.get("id") == entry_id for child in list(target_library)):
        return
    source_library = _collada_child(source_root, library_name)
    if source_library is None:
        return
    for source_entry in list(source_library):
        if source_entry.get("id") == entry_id:
            target_library.append(copy.deepcopy(source_entry))
            return


def _ensure_retargeted_collada_materials(
    target_root: ET.Element,
    source_root: ET.Element,
    alias_to_material: dict[str, str],
) -> None:
    if not alias_to_material:
        return
    target_materials = _ensure_collada_library(target_root, "library_materials")
    existing_ids = {
        material.get("id") or ""
        for material in target_materials.findall("c:material", NS)
    }
    source_materials = source_root.findall("./c:library_materials/c:material", NS)
    for source_material in source_materials:
        replacement = next(
            (
                alias_to_material[alias]
                for alias in _collada_material_aliases(source_material)
                if alias in alias_to_material
            ),
            None,
        )
        if not replacement:
            continue
        material_id = f"{replacement}-material"
        if material_id in existing_ids:
            continue
        material = copy.deepcopy(source_material)
        material.set("id", material_id)
        material.set("name", replacement)
        target_materials.append(material)
        existing_ids.add(material_id)

        instance_effect = material.find("c:instance_effect", NS)
        effect_url = instance_effect.get("url", "") if instance_effect is not None else ""
        if effect_url.startswith("#"):
            _clone_collada_library_entry(
                source_root,
                target_root,
                "library_effects",
                effect_url.lstrip("#"),
            )


def _collada_source_layout(source: ET.Element) -> tuple[object, ...] | None:
    accessor = source.find("c:technique_common/c:accessor", NS)
    array = source.find("c:float_array", NS)
    if accessor is None or array is None:
        return None
    return (
        accessor.get("stride") or "1",
        tuple(
            (param.get("name") or "", param.get("type") or "")
            for param in accessor.findall("c:param", NS)
        ),
    )


def _collada_vertex_wiring(
    mesh: ET.Element,
) -> tuple[ET.Element, list[tuple[str, str, ET.Element]]] | None:
    """The mesh's single ``<vertices>`` element and the sources it wires.

    ``None`` when the mesh is not shaped the way a merge needs: a COLLADA mesh
    carries exactly one ``<vertices>``, and every input of it has to resolve to
    a float source this file also defines.
    """
    vertices = mesh.findall("c:vertices", NS)
    if len(vertices) != 1:
        return None
    sources = {
        source.get("id"): source
        for source in mesh.findall("c:source", NS)
        if source.get("id")
    }
    wired: list[tuple[str, str, ET.Element]] = []
    for input_element in vertices[0].findall("c:input", NS):
        semantic = input_element.get("semantic") or ""
        source_id = (input_element.get("source") or "").lstrip("#")
        source = sources.get(source_id)
        if not semantic or source is None or _collada_source_layout(source) is None:
            return None
        wired.append((semantic, source_id, source))
    if not wired:
        return None
    return vertices[0], wired


def _collada_merge_signature(geometry: ET.Element) -> tuple[object, ...] | None:
    """What two geometries must agree on before they can share one mesh."""
    mesh = geometry.find("c:mesh", NS)
    if mesh is None:
        return None
    wiring = _collada_vertex_wiring(mesh)
    if wiring is None:
        return None
    for child in mesh:
        name = child.tag.split("}")[-1]
        if name not in {"source", "vertices", "triangles", "extra"}:
            # polylist, tristrips and friends index differently; leave them be.
            return None
    return tuple(
        (semantic, _collada_source_layout(source))
        for semantic, _source_id, source in wiring[1]
    )


def _collada_vertex_count(wired: list[tuple[str, str, ET.Element]]) -> int | None:
    """How many vertices the wired sources address, or ``None`` if they differ."""
    counts = set()
    for _semantic, _source_id, source in wired:
        accessor = source.find("c:technique_common/c:accessor", NS)
        if accessor is None:
            return None
        try:
            counts.add(int(accessor.get("count") or 0))
        except ValueError:
            return None
    if len(counts) != 1:
        return None
    return counts.pop()


def _merge_collada_geometries(
    geometries: list[ET.Element],
    new_id: str,
) -> ET.Element | None:
    """One geometry carrying every given geometry's triangles.

    The pieces keep their own materials -- a COLLADA mesh may hold a
    ``<triangles>`` group per material, which is how the stock exports carry a
    multi-material panel -- so nothing about what they paint with changes. Only
    the vertex pool has to be shared, because a mesh has one ``<vertices>``
    element, so the wired sources are concatenated and each piece's VERTEX
    indices are shifted past the pieces already in.
    """
    wirings: list[tuple[ET.Element, ET.Element, list[tuple[str, str, ET.Element]]]] = []
    signature = _collada_merge_signature(geometries[0])
    if signature is None:
        return None
    for geometry in geometries:
        if _collada_merge_signature(geometry) != signature:
            return None
        mesh = geometry.find("c:mesh", NS)
        wiring = _collada_vertex_wiring(mesh) if mesh is not None else None
        if mesh is None or wiring is None:
            return None
        wirings.append((mesh, wiring[0], wiring[1]))

    merged = ET.Element(_collada_q("geometry"), {"id": new_id, "name": new_id})
    # A COLLADA mesh wants every source before its <vertices>, and its
    # primitives after both, so the parts are collected and appended in that
    # order rather than as they are built.
    merged_mesh = ET.Element(_collada_q("mesh"))

    merged_sources: list[ET.Element] = []
    for index, (semantic, _source_id, first_source) in enumerate(wirings[0][2]):
        merged_source = copy.deepcopy(first_source)
        source_id = f"{new_id}-{semantic.lower()}-{index}"
        array = merged_source.find("c:float_array", NS)
        accessor = merged_source.find("c:technique_common/c:accessor", NS)
        if array is None or accessor is None:
            return None
        values: list[str] = []
        elements = 0
        for _mesh, _vertices, wired in wirings:
            piece_source = wired[index][2]
            piece_array = piece_source.find("c:float_array", NS)
            piece_accessor = piece_source.find("c:technique_common/c:accessor", NS)
            if piece_array is None or piece_accessor is None:
                return None
            values.extend((piece_array.text or "").split())
            try:
                elements += int(piece_accessor.get("count") or 0)
            except ValueError:
                return None
        merged_source.set("id", source_id)
        array.set("id", f"{source_id}-array")
        array.set("count", str(len(values)))
        array.text = " ".join(values)
        accessor.set("source", f"#{source_id}-array")
        accessor.set("count", str(elements))
        merged_sources.append(merged_source)

    merged_vertices_id = f"{new_id}-vertices"
    merged_vertices = ET.Element(_collada_q("vertices"), {"id": merged_vertices_id})
    for (semantic, _source_id, _source), merged_source in zip(wirings[0][2], merged_sources):
        ET.SubElement(
            merged_vertices,
            _collada_q("input"),
            {"semantic": semantic, "source": f"#{merged_source.get('id')}"},
        )

    vertex_base = 0
    piece_sources: list[ET.Element] = []
    pending_triangles: list[ET.Element] = []
    for mesh, vertices, wired in wirings:
        wired_sources = {
            source_id: merged_sources[index].get("id") or ""
            for index, (_semantic, source_id, _source) in enumerate(wired)
        }
        vertices_id = vertices.get("id") or ""
        for source in mesh.findall("c:source", NS):
            if source.get("id") not in wired_sources:
                piece_sources.append(copy.deepcopy(source))
        for triangles in mesh.findall("c:triangles", NS):
            rebound = copy.deepcopy(triangles)
            shifted_offsets: set[int] = set()
            kept_offsets: set[int] = set()
            stride = 1
            for input_element in rebound.findall("c:input", NS):
                try:
                    offset = int(input_element.get("offset") or 0)
                except ValueError:
                    return None
                stride = max(stride, offset + 1)
                source_id = (input_element.get("source") or "").lstrip("#")
                if input_element.get("semantic") == "VERTEX" and source_id == vertices_id:
                    input_element.set("source", f"#{merged_vertices_id}")
                    shifted_offsets.add(offset)
                elif source_id in wired_sources:
                    input_element.set("source", f"#{wired_sources[source_id]}")
                    shifted_offsets.add(offset)
                else:
                    kept_offsets.add(offset)
            if shifted_offsets & kept_offsets:
                # One index column feeding both a concatenated source and an
                # untouched one cannot be shifted for one without corrupting
                # the other.
                return None
            if vertex_base and shifted_offsets:
                p = rebound.find("c:p", NS)
                if p is None:
                    return None
                try:
                    indices = [int(value) for value in (p.text or "").split()]
                except ValueError:
                    return None
                for offset in shifted_offsets:
                    for position in range(offset, len(indices), stride):
                        indices[position] += vertex_base
                p.text = " ".join(str(value) for value in indices)
            pending_triangles.append(rebound)
        count = _collada_vertex_count(wired)
        if count is None:
            return None
        vertex_base += count
    for source in (*merged_sources, *piece_sources):
        merged_mesh.append(source)
    merged_mesh.append(merged_vertices)
    for triangles in pending_triangles:
        merged_mesh.append(triangles)
    merged.append(merged_mesh)
    for child in geometries[0]:
        if child.tag != _collada_q("mesh"):
            merged.append(copy.deepcopy(child))
    # 2026-09-21: concatenating POSITION pools only groups the pieces. Approved
    # seam anchors must share indices for the exported mesh to be connected.
    from mesh_segmentation_transform.stitch_collada import weld_stitched_geometry

    weld_stitched_geometry(merged, geometries, COLLADA_NS)
    return merged


def _merged_bind_material(instances: list[ET.Element]) -> ET.Element | None:
    """One binding table covering every symbol the merged pieces paint with."""
    merged: ET.Element | None = None
    technique: ET.Element | None = None
    bound: set[str] = set()
    for instance in instances:
        bind = instance.find("c:bind_material", NS)
        if bind is None:
            continue
        if merged is None:
            merged = copy.deepcopy(bind)
            technique = merged.find("c:technique_common", NS)
            bound = {
                str(entry.get("symbol") or "")
                for entry in merged.findall("c:technique_common/c:instance_material", NS)
            }
            continue
        if technique is None:
            continue
        for entry in bind.findall("c:technique_common/c:instance_material", NS):
            symbol = str(entry.get("symbol") or "")
            if symbol in bound:
                continue
            bound.add(symbol)
            technique.append(copy.deepcopy(entry))
    return merged


def _unique_collada_id(base: str, used_ids: set[str]) -> str:
    candidate = base
    index = 1
    while candidate in used_ids:
        index += 1
        candidate = f"{base}_{index:03d}"
    used_ids.add(candidate)
    return candidate


def baked_flexbody_copy_placements(
    baked_shared_specs: Iterable[BakedMeshSpec],
    translate_magnitudes: dict[str, float],
) -> dict[str, dict[str, list[list[float]]]]:
    """Where each mirrored flexbody copy sits relative to the mesh's own copy.

    Grouped correction pieces are laid out where the plain mirrored copy draws
    -- node ``S*M*S`` over ``S*g``, so ``S*M*g`` -- and a baked copy draws
    ``baked_dae_matrix(M, spec)`` over the same ``S*g``. Their ratio leaves M
    out entirely: ``P^-1*T(d)*S*P*S`` when the row's placement is baked, the
    identity when the row carries it, which is ``baked_dae_matrix`` at M = I.

    Keyed by the plain copy's DAE id, ``safe_id`` of its generated name: a
    texture job names ``mixer_body_S_controls_R_gas+`` by that id too.
    """
    placements: dict[str, dict[str, list[list[float]]]] = {}
    for spec in baked_shared_specs:
        if spec.is_prop or spec.mode != MODE_MIRROR:
            continue
        plain = safe_id(generated_mesh_name(spec.configured_mesh, spec.target_hand))
        placements.setdefault(plain, {})[spec.output_mesh] = (
            baked_dae_matrix(_identity_matrix4(), spec, translate_magnitudes)
        )
    return placements


def _group_texture_correction_dae(
    target_dae: Path,
    source_dae: Path,
    node_ids: set[str],
    alias_to_material: dict[str, str],
    grouped_node_names: list[str],
    copies: dict[str, list[list[float]]] | None = None,
    *,
    target_tree: ET.ElementTree | None = None,
) -> tuple[list[str], dict[str, set[str]]]:
    """Put the sweep's pieces back into the mesh they were cut out of.

    The correction cuts a mesh into a mirrored carrier plus one rigidly moved
    piece per symmetric region, each its own COLLADA node. Shipping them that
    way meant a flexbody row naming the mesh had to become one row per piece,
    and a row is not always a plain row: the ETK K-Series comments out
    ``etkc_dash_race_lower`` in its stripped interior, and expanding that row
    left the ``//`` on the first piece only, so the drift trim wore five
    segments of a console it does not fit.

    Grouping them back into one node under the name the mesh already had keeps
    the mesh count the conversion ships equal to the one it started from, so
    every row that named it -- live, commented, a ``mirrors`` row, a prop --
    keeps naming exactly one mesh and needs no rewriting at all.

    Returns the node names written and, per piece, the materials it paints
    with; the caller still has to tell a mirrored piece's materials from a
    rigid one's, which the merged mesh no longer says on its own.

    ``copies`` maps a per-row baked copy to its placement relative to the
    grouped mesh (see ``baked_flexbody_copy_placements``). 2026-10-24: a
    flexbody row on a shared (vehicles/common) mesh draws its baked copy, not
    the plain ``_xp_rhd`` node -- which is not even written until this groups
    it -- so the Percheron mixer's control panel shipped uncorrected. A copy
    present in this DAE gets the same pieces under its own name and matrix.
    """
    if not node_ids or not grouped_node_names:
        return [], {}
    write_target = target_tree is None
    if target_tree is None:
        target_tree = ET.parse(target_dae)
    target_root = target_tree.getroot()
    target_geometries = target_root.find(".//c:library_geometries", NS)
    target_scene = target_root.find(".//c:library_visual_scenes/c:visual_scene", NS)
    if target_geometries is None or target_scene is None:
        raise RuntimeError(f"{target_dae} is missing library_geometries or visual_scene")
    present = {node.get("id") for node in target_root.findall(".//c:node", NS)}
    copy_matrices = {
        name: matrix for name, matrix in (copies or {}).items()
        if name in present and name not in grouped_node_names
    }

    source_tree = ET.parse(source_dae)
    source_root = source_tree.getroot()
    # 2026-11-19: Corrected pieces and the destination DAE may use different
    # asset units. Copy placements are vehicle-space matrices in metres.
    from beamxp.core.dae import dae_unit_scale

    target_unit = dae_unit_scale(target_root)
    ratio = dae_unit_scale(source_root) / target_unit
    copy_matrices = {name: [[value / target_unit if col == 3 and row < 3 else value
                             for col, value in enumerate(values)]
                            for row, values in enumerate(matrix)]
                     for name, matrix in copy_matrices.items()}
    _retarget_collada_materials(source_root, alias_to_material)
    parents = _collada_parent_map(source_root)
    source_geometries = {
        geometry.get("id"): geometry
        for geometry in source_root.findall(".//c:geometry", NS)
        if geometry.get("id")
    }

    pieces: list[tuple[str, ET.Element, ET.Element]] = []
    piece_materials: dict[str, set[str]] = {}
    taken_geometry_ids: set[str] = set()
    for source_node in source_root.findall(".//c:node", NS):
        node_id = source_node.get("id") or ""
        if node_id not in node_ids:
            continue
        node_matrix = _collada_world_matrix(source_node, parents)
        if ratio != 1:
            node_matrix = [[value * ratio if row < 3 else value for value in values]
                           for row, values in enumerate(node_matrix)]
        symbols: set[str] = set()
        for instance in source_node.findall(".//c:instance_geometry", NS):
            geometry_id = (instance.get("url") or "").lstrip("#")
            source_geometry = source_geometries.get(geometry_id)
            if not geometry_id or source_geometry is None or geometry_id in taken_geometry_ids:
                continue
            taken_geometry_ids.add(geometry_id)
            geometry = copy.deepcopy(source_geometry)
            _bake_geometry_transform(geometry, node_matrix)
            pieces.append((node_id, geometry, instance))
            symbols |= {
                _normalise_material_alias(symbol)
                for primitive in geometry.iter()
                if (symbol := primitive.get("material"))
            }
        if symbols:
            piece_materials[node_id] = symbols
    if not pieces:
        return [], {}
    # 2026-11-09: An empty operation must not leave material edits in a shared
    # destination tree. Retargeting above leaves the source library unchanged.
    _ensure_retargeted_collada_materials(target_root, source_root, alias_to_material)

    # Pieces cut from one mesh share a vertex layout, so in practice they all
    # land in one group; a part built from several source geometries keeps one
    # group per layout rather than forcing an unmergeable pool.
    groups: list[list[tuple[str, ET.Element, ET.Element]]] = []
    signatures: list[object] = []
    for piece in pieces:
        signature = _collada_merge_signature(piece[1])
        if signature is not None and signature in signatures:
            groups[signatures.index(signature)].append(piece)
            continue
        signatures.append(signature if signature is not None else object())
        groups.append([piece])

    used_ids = {
        str(element.get("id"))
        for element in target_root.iter()
        if element.get("id")
    }
    grouped: list[tuple[ET.Element, list[ET.Element]]] = []
    for group in groups:
        if len(group) == 1:
            # 2026-09-21: an instance can carry both sides of an approved join.
            from mesh_segmentation_transform.stitch_collada import weld_stitched_geometry

            weld_stitched_geometry(group[0][1], [group[0][1]], COLLADA_NS)
            grouped.append((group[0][1], [group[0][2]]))
            continue
        merged = _merge_collada_geometries(
            [geometry for _node_id, geometry, _instance in group],
            _unique_collada_id(f"{grouped_node_names[0]}__beamxp_grouped", used_ids),
        )
        if merged is None:
            grouped.extend((geometry, [instance]) for _node_id, geometry, instance in group)
            continue
        grouped.append((merged, [instance for _node_id, _geometry, instance in group]))

    grouped_names = list(dict.fromkeys([*grouped_node_names, *copy_matrices]))
    replaced_ids = set(grouped_names)
    for child in list(target_scene):
        if child.get("id") in replaced_ids or child.get("name") in replaced_ids:
            target_scene.remove(child)
    grouped_geometry_ids = {str(geometry.get("id")) for geometry, _instances in grouped}
    for child in list(target_geometries):
        if child.get("id") in grouped_geometry_ids:
            target_geometries.remove(child)
    for geometry, _instances in grouped:
        target_geometries.append(geometry)

    for name in grouped_names:
        node = ET.Element(_collada_q("node"), {"id": name, "name": name, "type": "NODE"})
        matrix = ET.SubElement(node, _collada_q("matrix"))
        matrix.text = _format_collada_floats(
            [value for row in copy_matrices.get(name, _identity_matrix4()) for value in row]
        )
        for geometry, instances in grouped:
            instance = ET.SubElement(
                node,
                _collada_q("instance_geometry"),
                {"url": f"#{geometry.get('id')}", "name": name},
            )
            bind = _merged_bind_material(instances)
            if bind is not None:
                instance.append(bind)
        target_scene.append(node)

    # The whole-mesh copies these replace carried their geometry with them, and
    # geometry is where the bytes are.
    still_used = {
        (instance.get("url") or "").lstrip("#")
        for instance in target_scene.findall(".//c:instance_geometry", NS)
    }
    for child in list(target_geometries):
        if child.get("id") not in still_used:
            target_geometries.remove(child)

    if write_target:
        write_xml_tree(target_tree, target_dae)
    return grouped_names, piece_materials


def _node_material_symbols(dae_path: Path, node_ids: set[str]) -> dict[str, set[str]]:
    """The materials each named node's geometry actually paints with.

    Read off the geometry's own primitives, never the node's
    ``instance_material`` table: a split keeps the whole mesh's binding table on
    every piece, so asking the node says each piece paints with everything and
    tells the pieces apart not at all. The primitives are what the piece really
    carries.
    """
    if not node_ids:
        return {}
    try:
        root = ET.parse(dae_path).getroot()
    except (OSError, ET.ParseError):
        return {}
    geometry_materials: dict[str, set[str]] = {}
    for geometry in root.findall(".//c:geometry", NS):
        geometry_id = geometry.get("id")
        if not geometry_id:
            continue
        geometry_materials[geometry_id] = {
            _normalise_material_alias(symbol)
            for primitive in geometry.iter()
            if (symbol := primitive.get("material"))
        }
    found: dict[str, set[str]] = {}
    for node in root.findall(".//c:node", NS):
        node_id = node.get("id") or ""
        if node_id not in node_ids:
            continue
        symbols: set[str] = set()
        for instance in node.findall(".//c:instance_geometry", NS):
            symbols |= geometry_materials.get((instance.get("url") or "").lstrip("#"), set())
        found[node_id] = symbols
    return found


def _retarget_runtime_screen_nodes(
    dae_path: Path,
    node_ids: set[str],
    alias_to_material: dict[str, str],
) -> list[str]:
    """Give selected screen nodes private COLLADA material bindings.

    A glowMap is assembled from every selected JBeam part.  A child part may
    therefore restore the donor's glow entry after the generated screen owner
    was patched.  Retargeting the converted node's trigger material makes that
    donor entry irrelevant, while the conversion can carry a private trigger
    with the same state machine.

    Geometry can be instanced by more than one node.  In that case mutate a
    private geometry copy for the selected nodes instead of changing an
    unconverted consumer as a side effect.
    """
    if not node_ids or not alias_to_material:
        return []
    try:
        tree = ET.parse(dae_path)
    except (OSError, ET.ParseError):
        return []
    root = tree.getroot()
    renames = {
        _normalise_material_alias(source): str(target)
        for source, target in alias_to_material.items()
        if _normalise_material_alias(source) and str(target).strip()
    }
    if not renames:
        return []

    source_root = copy.deepcopy(root)
    geometry_library = root.find(".//c:library_geometries", NS)
    if geometry_library is None:
        return []
    geometries = {
        geometry.get("id"): geometry
        for geometry in geometry_library.findall("c:geometry", NS)
        if geometry.get("id")
    }
    parent = _collada_parent_map(root)

    def owning_node(instance: ET.Element) -> ET.Element | None:
        current = parent.get(instance)
        while current is not None and current.tag != _collada_q("node"):
            current = parent.get(current)
        return current

    instances_by_geometry: dict[str, list[tuple[ET.Element, str]]] = {}
    for instance in root.findall(".//c:instance_geometry", NS):
        geometry_id = (instance.get("url") or "").lstrip("#")
        owner = owning_node(instance)
        if not geometry_id or owner is None:
            continue
        owner_id = owner.get("id") or owner.get("name") or ""
        instances_by_geometry.setdefault(geometry_id, []).append((instance, owner_id))

    selected_instances: dict[str, list[ET.Element]] = {}
    for geometry_id, instances in instances_by_geometry.items():
        selected = [instance for instance, owner_id in instances if owner_id in node_ids]
        if selected:
            selected_instances[geometry_id] = selected

    used_geometry_ids = set(geometries)
    retargeted_nodes: set[str] = set()
    changed = False
    for geometry_id, instances in selected_instances.items():
        source_geometry = geometries.get(geometry_id)
        if source_geometry is None:
            continue
        painted_aliases = {
            _normalise_material_alias(material)
            for primitive in source_geometry.iter()
            if (material := primitive.get("material"))
        }
        relevant = painted_aliases.intersection(renames)
        if not relevant:
            continue

        all_instances = instances_by_geometry.get(geometry_id, [])
        shared_with_unselected = any(owner_id not in node_ids for _, owner_id in all_instances)
        geometry = source_geometry
        if shared_with_unselected:
            base_id = f"{geometry_id}__beamxp_runtime"
            clone_id = base_id
            counter = 2
            while clone_id in used_geometry_ids:
                clone_id = f"{base_id}_{counter}"
                counter += 1
            geometry = copy.deepcopy(source_geometry)
            geometry.set("id", clone_id)
            if geometry.get("name"):
                geometry.set("name", f"{geometry.get('name')} BeamXP runtime")
            geometry_library.append(geometry)
            used_geometry_ids.add(clone_id)
            for instance in instances:
                instance.set("url", f"#{clone_id}")

        _retarget_collada_materials(geometry, renames)
        for instance in instances:
            _retarget_collada_materials(instance, renames)
            owner = owning_node(instance)
            if owner is not None:
                retargeted_nodes.add(owner.get("id") or owner.get("name") or "")
        changed = True

    if not changed:
        return []
    _ensure_retargeted_collada_materials(root, source_root, renames)
    write_xml_tree(tree, dae_path)
    return sorted(node_id for node_id in retargeted_nodes if node_id)


def _rigid_only_material_aliases(
    piece_materials: dict[str, set[str]],
) -> set[str]:
    """Materials this split carries only on pieces it did not mirror.

    A perimeter-symmetric candidate is moved to the other side by a rotation or
    a translation, never a reflection, so its texture still reads the right way
    round and a corrected one would read backwards on it.  The LC500's gauge
    cluster is such a piece: its screen material is a glowMap switch, and
    pointing that switch's off state at the corrected atlas -- correct for the
    mirrored quad behind it, which binds the same state material directly --
    handed the cluster a pre-reversed image it had no reversal to cancel.
    """
    mirrored: set[str] = set()
    rigid: set[str] = set()
    for piece, symbols in piece_materials.items():
        if "__beamxp_rigid_" in piece:
            rigid |= symbols
        else:
            mirrored |= symbols
    return rigid - mirrored


_DAE_PRIMITIVE_MATERIAL_RE = re.compile(
    r'<(?:triangles|polylist|polygons|trifans|tristrips)\b[^>]*\bmaterial="([^"]+)"'
)
_DAE_INSTANCE_MATERIAL_TAG_RE = re.compile(r"<instance_material\b[^>]*>")
_DAE_MATERIAL_TAG_RE = re.compile(r"<material\b[^>]*>")
_XML_ATTRIBUTE_RE = re.compile(r'\b(id|name|symbol|target)="([^"]*)"')


def _dae_bound_material_aliases(dae_path: Path) -> set[str] | None:
    """Every material a corrected mesh's export draws, as a glowMap key names it.

    2026-10-23: ``materials.lua`` switches a glowMap row on every mesh that
    ``getMeshesContainingMaterial(orgMat)`` returns for its key, so a row only
    concerns the corrected meshes if one of them draws that key. Read from the
    per-mesh export, which still carries the source names -- the ``_beamxp_tc``
    retarget happens later, in the generated DAE. Only materials with geometry
    count: the Percheron's ``percheron_dash_storage`` binds all twenty cluster
    lamps in its ``bind_material`` yet draws nothing but its interior.
    ``None`` when the file cannot be read, so the caller knows the set is
    incomplete rather than empty.
    """
    try:
        text = dae_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    bound = set(_DAE_PRIMITIVE_MATERIAL_RE.findall(text))
    targets: set[str] = set()
    for tag in _DAE_INSTANCE_MATERIAL_TAG_RE.findall(text):
        attributes = dict(_XML_ATTRIBUTE_RE.findall(tag))
        if attributes.get("symbol") in bound and attributes.get("target"):
            targets.add(attributes["target"].lstrip("#"))
    bound |= targets
    for tag in _DAE_MATERIAL_TAG_RE.findall(text):
        attributes = dict(_XML_ATTRIBUTE_RE.findall(tag))
        if attributes.get("id") in targets and attributes.get("name"):
            bound.add(attributes["name"])
    return {
        alias
        for value in bound
        for alias in (_normalise_material_alias(value), _duplicate_safe_material_alias(value))
        if alias
    }


def _retarget_texture_correction_generated_nodes(
    target_dae: Path,
    source_dae: Path,
    node_ids: set[str],
    alias_to_material: dict[str, str],
    *,
    target_tree: ET.ElementTree | None = None,
) -> list[str]:
    if not node_ids or not alias_to_material:
        return []
    write_target = target_tree is None
    if target_tree is None:
        target_tree = ET.parse(target_dae)
    target_root = target_tree.getroot()
    source_root = ET.parse(source_dae).getroot()
    selected_nodes = [node for node in target_root.findall(".//c:node", NS)
                      if node.get("id") in node_ids]
    # 2026-11-09: Unmatched requests used to discard their private tree;
    # shared trees must likewise retain no material-library changes.
    if not selected_nodes:
        return []
    _ensure_retargeted_collada_materials(target_root, source_root, alias_to_material)

    geometries = {
        geometry.get("id"): geometry
        for geometry in target_root.findall(".//c:geometry", NS)
        if geometry.get("id")
    }
    retargeted: list[str] = []
    for node in selected_nodes:
        node_id = node.get("id") or ""
        _retarget_collada_materials(node, alias_to_material)
        for instance in node.findall(".//c:instance_geometry", NS):
            geometry_id = (instance.get("url") or "").lstrip("#")
            geometry = geometries.get(geometry_id)
            if geometry is not None:
                _retarget_collada_materials(geometry, alias_to_material)
        retargeted.append(node_id)

    if retargeted and write_target:
        write_xml_tree(target_tree, target_dae)
    return retargeted


def _rename_texture_correction_flexbody_array(
    array_text: str,
    renames: dict[str, str],
) -> tuple[str, int]:
    """Point a corrected mesh's flexbody rows at the copy carrying it.

    One row in, one row out, and only its mesh token changes: everything else
    the row says -- its node groups, its ``nonFlexMaterials``, its placement,
    and whether it is commented out at all -- is left exactly where it was.
    """
    spans: list[tuple[int, int, str]] = []
    idx = 1 if array_text.startswith("[") else 0
    while idx < len(array_text):
        if array_text[idx] == "[":
            end = transform_helpers.find_matching(array_text, idx, "[", "]")
            spans.append((idx, end, array_text[idx:end]))
            idx = end
            continue
        idx += 1
    if not spans:
        return array_text, 0

    out: list[str] = []
    cursor = 0
    changed = 0
    for start, end, row in spans:
        out.append(array_text[cursor:start])
        renamed = renames.get(flexbody_row_mesh(row) or "")
        if renamed:
            out.append(
                re.sub(
                    r'(\[\s*)"((?:[^"\\]|\\.)*)"',
                    lambda match: f'{match.group(1)}"{renamed}"',
                    row,
                    count=1,
                )
            )
            changed += 1
        else:
            out.append(row)
        cursor = end
    out.append(array_text[cursor:])
    return "".join(out), changed


_GLOW_MATERIAL_STATE_RE = re.compile(
    r'("(?P<state>off|on|on_intense)"\s*:\s*)"@?(?P<material>(?:[^"\\]|\\.)*)"',
)


def _normalise_jbeam_material_alias(value: str) -> str:
    return _normalise_material_alias(value.lstrip("@"))


def _decode_jbeam_string(token: str) -> str:
    try:
        loaded = json.loads(token)
    except ValueError:
        return token.strip('"')
    return str(loaded)


def _top_level_jbeam_object_entries(
    object_text: str,
) -> list[tuple[str, int, int, str]]:
    """Return top-level ``"key": value`` spans from a JBeam object body."""
    masked = transform_helpers.mask_comments_preserve_offsets(object_text)
    brace = masked.find("{")
    if brace < 0:
        return []
    try:
        close = transform_helpers.find_matching(masked, brace, "{", "}") - 1
    except ValueError:
        return []

    entries: list[tuple[str, int, int, str]] = []
    idx = brace + 1
    while idx < close:
        while idx < close and masked[idx] in " \t\r\n,":
            idx += 1
        if idx >= close:
            break
        if masked[idx] != '"':
            idx += 1
            continue
        key_start = idx
        idx += 1
        escape = False
        while idx < close:
            ch = masked[idx]
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                idx += 1
                break
            idx += 1
        key_token = object_text[key_start:idx]
        key = _decode_jbeam_string(key_token)
        while idx < close and masked[idx] in " \t\r\n":
            idx += 1
        if idx >= close or masked[idx] != ":":
            continue
        idx += 1
        while idx < close and masked[idx] in " \t\r\n,":
            idx += 1
        value_start = idx
        if idx >= close:
            break
        try:
            if masked[idx] == "{":
                value_end = transform_helpers.find_matching(masked, idx, "{", "}")
            elif masked[idx] == "[":
                value_end = transform_helpers.find_matching(masked, idx, "[", "]")
            elif masked[idx] == '"':
                idx += 1
                escape = False
                while idx < close:
                    ch = masked[idx]
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        idx += 1
                        break
                    idx += 1
                value_end = idx
            else:
                while idx < close and masked[idx] not in ",\r\n}":
                    idx += 1
                value_end = idx
        except ValueError:
            break
        entries.append((key, key_start, value_end, object_text[value_start:value_end]))
        idx = value_end
    return entries


def _replace_glow_material_states(
    value_text: str,
    base_key: str,
    corrected_base: str,
    alias_to_material: dict[str, str],
) -> str:
    base_alias = _normalise_jbeam_material_alias(base_key)

    def replace(match: re.Match[str]) -> str:
        material = _decode_jbeam_string(f'"{match.group("material")}"')
        material_alias = _normalise_jbeam_material_alias(material)
        replacement = alias_to_material.get(material_alias)
        if replacement is None and corrected_base and material_alias == base_alias:
            replacement = corrected_base
        if replacement is None:
            return match.group(0)
        return f'{match.group(1)}"{replacement}"'

    return _GLOW_MATERIAL_STATE_RE.sub(replace, value_text)


def _retarget_unmapped_glowmap_state_entries(
    glow_text: str,
    entries: list[tuple[str, int, int, str]],
    alias_to_material: dict[str, str],
    switch_base_aliases: set[str],
    forked_bases: set[str] | None = None,
    rigid_only_aliases: set[str] | None = None,
    corrected_mesh_aliases: set[str] | None = None,
) -> tuple[str, int]:
    if not alias_to_material:
        return glow_text, 0
    forked_bases = forked_bases or set()
    rigid_only_aliases = rigid_only_aliases or set()
    out: list[str] = []
    cursor = 0
    changed = 0
    for key, _start, end, value_text in entries:
        key_alias = _normalise_jbeam_material_alias(key)
        if key_alias in rigid_only_aliases:
            # This switch's meshes were rotated or translated into place, not
            # reflected, so the stock states are the ones that read correctly.
            continue
        if corrected_mesh_aliases is not None and key_alias not in corrected_mesh_aliases:
            # 2026-10-23: no corrected mesh binds this key, so the row only
            # switches meshes nothing reflected. The Percheron's cluster lamps
            # (``AWD``, ``abs``...) switch to the decal atlas the CB radio's
            # correction rewrote, and the radio's island flip carried its USB
            # plug over the cluster's "A".
            continue
        if key_alias in forked_bases:
            # This base now has an entry per mesh, so the original is left
            # speaking for the meshes nothing corrected -- with the stock
            # states, which are the right ones for an uncorrected mesh.
            continue
        if key_alias in alias_to_material and key_alias not in switch_base_aliases:
            continue
        value_start = end - len(value_text)
        updated_value = _replace_glow_material_states(
            value_text,
            key,
            "",
            alias_to_material,
        )
        if updated_value == value_text:
            continue
        out.append(glow_text[cursor:value_start])
        out.append(updated_value)
        cursor = end
        changed += 1
    if not out:
        return glow_text, 0
    out.append(glow_text[cursor:])
    return "".join(out), changed


def _append_texture_correction_glowmap_entries(
    glow_text: str,
    material_alias_sets: Iterable[dict[str, str]],
    switch_base_aliases: set[str] | None = None,
    switch_forks: Iterable[SwitchBaseFork] = (),
    rigid_only_aliases: set[str] | None = None,
    corrected_mesh_aliases: set[str] | None = None,
) -> tuple[str, int]:
    entries = _top_level_jbeam_object_entries(glow_text)
    if not entries:
        return glow_text, 0
    switch_base_aliases = switch_base_aliases or set()
    rigid_only_aliases = rigid_only_aliases or set()
    switch_forks = list(switch_forks)
    forked_bases = {fork.alias for fork in switch_forks}
    combined_alias_to_material: dict[str, str] = {}
    for alias_to_material in material_alias_sets:
        for alias, material in alias_to_material.items():
            combined_alias_to_material.setdefault(alias, material)
    if not combined_alias_to_material:
        return glow_text, 0
    updated_glow_text, retargeted_entries = _retarget_unmapped_glowmap_state_entries(
        glow_text,
        entries,
        combined_alias_to_material,
        switch_base_aliases,
        forked_bases,
        rigid_only_aliases,
        corrected_mesh_aliases,
    )
    existing_keys = {_normalise_jbeam_material_alias(key) for key, *_ in entries}
    additions: list[str] = []
    for alias_to_material in material_alias_sets:
        if not alias_to_material:
            continue
        for key, _start, _end, value_text in entries:
            if _normalise_jbeam_material_alias(key) in switch_base_aliases:
                continue
            if _normalise_jbeam_material_alias(key) in rigid_only_aliases:
                continue
            corrected_base = alias_to_material.get(_normalise_jbeam_material_alias(key))
            if not corrected_base:
                continue
            corrected_alias = _normalise_jbeam_material_alias(corrected_base)
            if corrected_alias in existing_keys:
                continue
            corrected_value = _replace_glow_material_states(
                value_text,
                key,
                corrected_base,
                combined_alias_to_material,
            )
            additions.append(f'{encode_beamng_json(corrected_base)}:{corrected_value},')
            existing_keys.add(corrected_alias)

    # One entry per mesh that had this base corrected. The engine resolves a
    # glowMap key through ``getMeshesContainingMaterial``, which has no
    # per-mesh axis of its own -- the per-mesh names minted for the DAE are
    # what supply one.
    for fork in switch_forks:
        fork_alias = _normalise_jbeam_material_alias(fork.name)
        if fork_alias in existing_keys:
            continue
        for key, _start, _end, value_text in entries:
            if _normalise_jbeam_material_alias(key) != fork.alias:
                continue
            fork_value = _replace_glow_material_states(
                value_text,
                key,
                fork.name,
                fork.states,
            )
            additions.append(f'{encode_beamng_json(fork.name)}:{fork_value},')
            existing_keys.add(fork_alias)
            break

    if not additions:
        return updated_glow_text, retargeted_entries

    last_entry_start = entries[-1][1]
    line_start = glow_text.rfind("\n", 0, last_entry_start)
    indent = ""
    if line_start >= 0:
        indent = re.match(r"[ \t]*", glow_text[line_start + 1 : last_entry_start]).group(0)
    insertion = "".join(f"\n{indent}{entry}" for entry in additions)
    close = updated_glow_text.rfind("}")
    if close < 0:
        return updated_glow_text, retargeted_entries
    return (
        updated_glow_text[:close] + insertion + updated_glow_text[close:],
        retargeted_entries + len(additions),
    )


def _replace_all_jbeam_object_regions(text: str, key: str, transform) -> str:
    pattern = re.compile(rf'"{re.escape(key)}"\s*:[\s,]*\{{')
    out: list[str] = []
    cursor = 0
    search_at = 0
    masked = transform_helpers.mask_comments_preserve_offsets(text)
    while True:
        match = pattern.search(masked, search_at)
        if match is None:
            break
        brace = masked.rfind("{", match.start(), match.end())
        try:
            end = transform_helpers.find_matching(masked, brace, "{", "}")
        except Exception:
            search_at = match.end()
            continue
        old = text[match.start() : end]
        new, _changed = transform(old)
        out.append(text[cursor : match.start()])
        out.append(new)
        cursor = end
        search_at = end
    if not out:
        return text
    out.append(text[cursor:])
    return "".join(out)


def _switch_fork_source_glowmap_entries(
    source_jbeam_texts: Iterable[str],
    switch_forks: Iterable[SwitchBaseFork],
) -> dict[str, str]:
    """Each per-mesh base's entry, read off the source vehicle's glowMap."""
    switch_forks = list(switch_forks)
    if not switch_forks:
        return {}
    entries: dict[str, str] = {}

    def collect(glow_text: str) -> tuple[str, int]:
        for key, _start, _end, value_text in _top_level_jbeam_object_entries(glow_text):
            key_alias = _normalise_jbeam_material_alias(key)
            for fork in switch_forks:
                if fork.alias != key_alias or fork.name in entries:
                    continue
                entries[fork.name] = _replace_glow_material_states(
                    value_text,
                    key,
                    fork.name,
                    fork.states,
                )
        return glow_text, 0

    for source_text in source_jbeam_texts:
        _replace_all_jbeam_object_regions(source_text, "glowMap", collect)
    return entries


def _corrected_source_glowmap_entries(
    source_jbeam_texts: Iterable[str],
    material_alias_sets: Iterable[dict[str, str]],
    switch_base_aliases: set[str],
    forked_bases: set[str] | None = None,
    rigid_only_aliases: set[str] | None = None,
    corrected_mesh_aliases: set[str] | None = None,
) -> dict[str, str]:
    combined: dict[str, str] = {}
    for alias_to_material in material_alias_sets:
        for alias, material in alias_to_material.items():
            combined.setdefault(_normalise_jbeam_material_alias(alias), material)
    if not combined:
        return {}
    forked_bases = forked_bases or set()
    rigid_only_aliases = rigid_only_aliases or set()

    corrected: dict[str, str] = {}

    def collect(glow_text: str) -> tuple[str, int]:
        for key, _start, _end, value_text in _top_level_jbeam_object_entries(glow_text):
            key_alias = _normalise_jbeam_material_alias(key)
            if key_alias in rigid_only_aliases:
                # Its meshes were never reflected; the stock states are right.
                continue
            if key_alias in forked_bases:
                # Carried per mesh instead; under the shared key this would be
                # one mesh's states answering for every mesh.
                continue
            renamed = key_alias in combined and key_alias not in switch_base_aliases
            if (
                not renamed
                and corrected_mesh_aliases is not None
                and key_alias not in corrected_mesh_aliases
            ):
                # 2026-10-23: kept under the stock key, this row would override
                # the stock one for meshes nothing corrected -- every part
                # carrying a corrected mesh receives it, and glowMap is merged
                # vehicle-wide. A renamed key only reaches corrected meshes.
                continue
            updated_value = _replace_glow_material_states(
                value_text,
                key,
                "",
                combined,
            )
            if updated_value == value_text and key_alias not in combined:
                continue
            output_key = key
            if key_alias in combined and key_alias not in switch_base_aliases:
                output_key = combined[key_alias]
                updated_value = _replace_glow_material_states(
                    value_text,
                    key,
                    output_key,
                    combined,
                )
            corrected.setdefault(output_key, updated_value)
        return glow_text, 0

    for source_text in source_jbeam_texts:
        _replace_all_jbeam_object_regions(source_text, "glowMap", collect)
    return corrected


def _upsert_glowmap_entries(
    glow_text: str,
    entries: dict[str, str],
) -> str:
    existing = _top_level_jbeam_object_entries(glow_text)
    out: list[str] = []
    cursor = 0
    consumed: set[str] = set()
    for key, key_start, end, value_text in existing:
        replacement = entries.get(key)
        if replacement is None:
            continue
        out.append(glow_text[cursor:key_start])
        out.append(f"{encode_beamng_json(key)}:{replacement}")
        cursor = end
        consumed.add(key)
    if out:
        out.append(glow_text[cursor:])
        glow_text = "".join(out)

    missing = [(key, value) for key, value in entries.items() if key not in consumed]
    if not missing:
        return glow_text
    close = glow_text.rfind("}")
    if close < 0:
        return glow_text
    prefix = glow_text[:close].rstrip()
    separator = "" if prefix.endswith(("{", ",")) else ","
    additions = "".join(
        f"\n      {encode_beamng_json(key)}:{value}," for key, value in missing
    )
    return prefix + separator + additions + "\n    " + glow_text[close:]


def _jbeam_part_carrying_mesh(text: str, mesh_name: str) -> str | None:
    """The part whose ``flexbodies`` or ``props`` bind ``mesh_name``.

    ``glowMap`` is merged across every installed part, so a mesh's entry only
    has to ride the part the mesh itself does -- but that part is not named
    for its mesh. Andronisk's ``v60_andronisk_doorpanel_FL`` rides in
    ``v60_andronisk_door_FL``, so looking the mesh name up as a part name found
    nothing and wrote no entry at all: the door panel stayed bound to a forked
    switch base with no states behind it, and its window switches lit as bare
    white blocks with the glyphs missing. Only the dash was spared, and only
    because a part happens to share its mesh's name.
    """
    token = encode_beamng_json(mesh_name)
    for part_name, _key_start, _end, value_text in _top_level_jbeam_object_entries(text):
        carried = False

        def scan(array_text: str) -> tuple[str, int]:
            nonlocal carried
            carried = carried or token in array_text
            return array_text, 0

        for section in ("flexbodies", "props"):
            _replace_all_jbeam_array_regions(value_text, section, scan)
        if carried:
            return part_name
    return None


def _upsert_part_glowmap(
    text: str,
    part_name: str,
    entries: dict[str, str],
) -> tuple[str, bool]:
    if not entries:
        return text, False
    masked = transform_helpers.mask_comments_preserve_offsets(text)
    match = re.search(rf'"{re.escape(part_name)}"\s*:[\s,]*\{{', masked)
    if match is None:
        return text, False
    brace = masked.rfind("{", match.start(), match.end())
    try:
        end = transform_helpers.find_matching(masked, brace, "{", "}")
    except ValueError:
        return text, False
    part_body = text[brace:end]
    updated = _replace_all_jbeam_object_regions(
        part_body,
        "glowMap",
        lambda glow: (_upsert_glowmap_entries(glow, entries), len(entries)),
    )
    if updated == part_body:
        close = part_body.rfind("}")
        if close < 0:
            return text, False
        prefix = part_body[:close].rstrip()
        separator = "" if prefix.endswith(("{", ",")) else ","
        rows = "".join(
            f"\n      {encode_beamng_json(key)}:{value}," for key, value in entries.items()
        )
        updated = (
            prefix
            + separator
            + "\n    \"glowMap\":{"
            + rows
            + "\n    },\n  "
            + part_body[close:]
        )
    return text[:brace] + updated + text[end:], updated != part_body


def _patch_texture_correction_jbeams(
    output_vehicle_dir: Path,
    grouped_meshes: Iterable[str] = (),
    material_alias_sets: Iterable[dict[str, str]] = (),
    switch_base_aliases: Iterable[str] = (),
    source_jbeam_texts: Iterable[str] = (),
    switch_forks: Iterable[SwitchBaseFork] = (),
    generated_mesh_sources: dict[str, str] | None = None,
    rigid_only_aliases: Iterable[str] | None = None,
    row_renames: dict[str, str] | None = None,
    corrected_mesh_aliases: Iterable[str] | None = None,
) -> dict[str, object]:
    """Give the corrected meshes' parts the glowMap the correction implies.

    A corrected mesh usually keeps the name it already had -- its pieces are
    grouped back into one node under that name -- and then no row is touched.
    ``row_renames`` covers the exception: a mesh a prop also binds keeps its
    whole-mesh copy for the prop, so its flexbody and ``mirrors`` rows are
    moved onto the corrected copy beside it. One name for one name, so a
    commented row stays a commented row.

    ``corrected_mesh_aliases`` is every material the corrected meshes bind.
    A row keyed on anything else keeps its stock states; ``None`` (not known)
    retargets as before.
    """
    patched_files: list[str] = []
    renamed_rows = 0
    grouped_meshes = set(grouped_meshes)
    row_renames = row_renames or {}
    material_alias_sets = tuple(material_alias_sets)
    switch_base_aliases = set(switch_base_aliases)
    switch_forks = list(switch_forks)
    generated_mesh_sources = generated_mesh_sources or {}
    rigid_only_aliases = set(rigid_only_aliases or ())
    source_jbeam_texts = tuple(source_jbeam_texts)
    if corrected_mesh_aliases is not None:
        corrected_mesh_aliases = {
            _normalise_jbeam_material_alias(alias) for alias in corrected_mesh_aliases
        }
    forked_bases = {fork.alias for fork in switch_forks}
    corrected_source_glow_entries = _corrected_source_glowmap_entries(
        source_jbeam_texts,
        material_alias_sets,
        switch_base_aliases,
        forked_bases,
        rigid_only_aliases,
        corrected_mesh_aliases,
    )
    fork_source_glow_entries = _switch_fork_source_glowmap_entries(
        source_jbeam_texts,
        switch_forks,
    )

    def mesh_glow_entries(mesh_name: str, corrected: bool) -> dict[str, str]:
        entries = dict(corrected_source_glow_entries) if corrected else {}
        source_mesh = generated_mesh_sources.get(mesh_name, "")
        for fork in switch_forks:
            value = fork_source_glow_entries.get(fork.name)
            if value is None:
                continue
            if fork.part_keys and source_mesh not in fork.part_keys:
                continue
            entries[fork.name] = value
        return entries
    if not grouped_meshes and not material_alias_sets:
        return {"files": patched_files, "renamedRows": renamed_rows}
    for path in sorted(output_vehicle_dir.rglob("*.jbeam")):
        original = path.read_text(encoding="utf-8")
        updated = original
        if row_renames:

            def rename_flexbodies(array_text: str) -> tuple[str, int]:
                nonlocal renamed_rows
                new_text, changed = _rename_texture_correction_flexbody_array(
                    array_text, row_renames
                )
                renamed_rows += changed
                return new_text, changed

            updated = _replace_all_jbeam_array_regions(
                updated, "flexbodies", rename_flexbodies
            )
            # The glass followed its mesh onto the corrected copy, and
            # addMirror binds by mesh name, so the row that reflects it has to
            # follow too or the reflection is simply dead.
            updated = _replace_all_jbeam_array_regions(
                updated,
                "mirrors",
                lambda array_text: (
                    rewrite_mirror_rows(array_text, row_renames, {}),
                    0,
                ),
            )
        if material_alias_sets:
            updated = _replace_all_jbeam_object_regions(
                updated,
                "glowMap",
                lambda text: _append_texture_correction_glowmap_entries(
                    text,
                    material_alias_sets,
                    switch_base_aliases,
                    switch_forks,
                    rigid_only_aliases,
                    corrected_mesh_aliases,
                ),
            )
        if corrected_source_glow_entries or fork_source_glow_entries:
            # Every part carrying a corrected mesh, whether the correction was
            # grouped back into it or retargeted where it stood.
            by_part: dict[str, dict[str, str]] = {}
            for mesh_name in dict.fromkeys((*grouped_meshes, *generated_mesh_sources)):
                entries = mesh_glow_entries(mesh_name, mesh_name in grouped_meshes)
                if not entries:
                    continue
                owner = _jbeam_part_carrying_mesh(original, mesh_name) or mesh_name
                by_part.setdefault(owner, {}).update(entries)
            for owner, entries in by_part.items():
                updated, _changed = _upsert_part_glowmap(
                    updated,
                    owner,
                    entries,
                )
        if updated == original:
            continue
        path.write_text(updated, encoding="utf-8")
        patched_files.append(str(path))
    return {"files": patched_files, "renamedRows": renamed_rows}


def _replace_all_jbeam_array_regions(text: str, key: str, transform) -> str:
    pattern = re.compile(rf'"{re.escape(key)}"\s*:[\s,]*\[')
    out: list[str] = []
    cursor = 0
    search_at = 0
    while True:
        match = pattern.search(text, search_at)
        if match is None:
            break
        bracket = text.rfind("[", match.start(), match.end())
        try:
            end = transform_helpers.find_matching(text, bracket, "[", "]")
        except Exception:
            search_at = match.end()
            continue
        old = text[bracket:end]
        new, _changed = transform(old)
        out.append(text[cursor:bracket])
        out.append(new)
        cursor = end
        search_at = end
    if not out:
        return text
    out.append(text[cursor:])
    return "".join(out)


_BEAM_NAVIGATOR_ROW_RE = re.compile(r'\[\s*"beamNavigator"\s*,\s*\{')
_JBEAM_STRING_FIELD_RE = r'("{field}"\s*:\s*)"(?:[^"\\]|\\.)*"'
_GENERATED_HAND_PART_RE = re.compile(r'(?:^|_)xp_(?:lhd|rhd)(?:_|$)', re.IGNORECASE)


def _runtime_alias(value: object) -> str:
    return str(value or "").strip().lstrip("@").lower()


def _replace_jbeam_string_field(object_text: str, field: str, value: str) -> str:
    pattern = re.compile(_JBEAM_STRING_FIELD_RE.format(field=re.escape(field)))
    replacement = lambda match: match.group(1) + encode_beamng_json(value)
    updated, changed = pattern.subn(replacement, object_text, count=1)
    if changed:
        return updated
    close = object_text.rfind("}")
    if close < 0:
        return object_text
    prefix = object_text[:close].rstrip()
    separator = "" if prefix.endswith(("{", ",")) else ","
    return prefix + separator + f" {encode_beamng_json(field)}:{encode_beamng_json(value)}" + object_text[close:]


def _source_beam_navigator_objects(context: VehicleContext) -> dict[str, str]:
    controllers: dict[str, str] = {}
    for text in context.jbeam_texts.values():
        masked = transform_helpers.mask_comments_preserve_offsets(text)
        for match in _BEAM_NAVIGATOR_ROW_RE.finditer(masked):
            brace = masked.rfind("{", match.start(), match.end())
            try:
                end = transform_helpers.find_matching(masked, brace, "{", "}")
            except ValueError:
                continue
            object_text = text[brace:end]
            material_match = re.search(
                _JBEAM_STRING_FIELD_RE.format(field="screenMaterialName"),
                object_text,
            )
            if material_match is None:
                continue
            try:
                screen_material = json.loads(material_match.group(0).split(":", 1)[1])
            except Exception:
                continue
            alias = _runtime_alias(screen_material)
            if alias:
                controllers.setdefault(alias, object_text)
    return controllers


def _source_glow_entries_for_runtime_alias(
    context: VehicleContext,
    runtime_alias: str,
) -> dict[str, str]:
    entries: dict[str, str] = {}

    def collect(glow_text: str) -> tuple[str, int]:
        for key, _start, _end, value_text in _top_level_jbeam_object_entries(glow_text):
            references = {
                _runtime_alias(match.group(1))
                for match in re.finditer(r':\s*"(@?(?:[^"\\]|\\.)*)"', value_text)
            }
            if runtime_alias in references:
                entries.setdefault(key, value_text)
        return glow_text, 0

    for source_text in context.jbeam_texts.values():
        _replace_all_jbeam_object_regions(source_text, "glowMap", collect)
    return entries


def _replace_runtime_alias_in_glow_entry(
    value_text: str,
    source_alias: str,
    target_alias: str,
) -> str:
    def replace(match: re.Match[str]) -> str:
        value = match.group(1)
        if _runtime_alias(value) != source_alias:
            return match.group(0)
        return match.group(0)[: match.group(0).find('"')] + encode_beamng_json(target_alias)

    return re.sub(r':\s*"(@?(?:[^"\\]|\\.)*)"', replace, value_text)


_CONTROLLER_LUA_MEMBER_RE = re.compile(r"(?:^|/)lua/controller/(.+)\.lua$", re.IGNORECASE)


def _source_controller_lua(context: VehicleContext) -> dict[str, tuple[str, str]]:
    """Controller file name -> (archive member, source text) for the mod's Lua.

    ``lua/vehicle/controller.lua`` loads a jbeam controller row through
    ``require("controller/" .. fileName)``, so a vehicle's own
    ``lua/controller`` directory is the name space its controllers live in and
    the row's ``fileName`` is the path within it.
    """
    try:
        archive = zipfile.ZipFile(context.source_zip, "r")
    except Exception:
        return {}
    controllers: dict[str, tuple[str, str]] = {}
    with archive:
        for member in archive.namelist():
            match = _CONTROLLER_LUA_MEMBER_RE.search(member)
            if match is None:
                continue
            try:
                text = archive.read(member).decode("utf-8", errors="replace")
            except Exception:
                continue
            controllers.setdefault(match.group(1), (member, text))
    return controllers


def _lua_owned_runtime_aliases(
    context: VehicleContext,
    runtime_aliases: Iterable[str],
) -> dict[str, str]:
    """Runtime texture alias -> the controller file name that hard-codes it.

    ``htmlTexture.create`` ends in ``obj:createWebView(tag, ...)`` and that tag
    is a single global key: the first vehicle to ask for it owns it, and a
    second vehicle asking for the same tag gets nothing.  That is why a
    conversion spawned beside its donor leaves one of the two live screens
    black, whichever spawned second.  A tag the controller's own Lua names
    cannot be moved from jbeam the way ``screenMaterialName`` can, so the
    conversion has to carry its own copy of that controller.
    """
    wanted = {alias for alias in runtime_aliases if alias}
    if not wanted:
        return {}
    owners: dict[str, str] = {}
    for file_name, (_member, text) in _source_controller_lua(context).items():
        for match in re.finditer(r'"@([^"\\]+)"', text):
            alias = _runtime_alias(match.group(1))
            if alias in wanted:
                owners.setdefault(alias, file_name)
    return owners


def _retag_controller_lua(text: str, source_alias: str, target_alias: str) -> str:
    """Point one controller's hard-coded runtime tag at the conversion's own."""
    pattern = re.compile(r'"@(' + re.escape(source_alias) + r')"', re.IGNORECASE)
    return pattern.sub('"@' + target_alias + '"', text)


_LOCAL_PAGE_RE = re.compile(r'"local://local/([^"]+\.html)"', re.IGNORECASE)


def _mirror_page_style(origin: float) -> str:
    """Reflect the rendered page about ``origin`` of its own width.

    Reflecting the page is the fallback for a live screen whose final UV island
    was rebuilt by the texture-correction sweep.  Apply the transform to the
    rendered body, not the root ``html`` element: BeamNG's webview texture
    capture does not include a root-element compositor transform even though a
    desktop Chromium screenshot does.  The axis has to be the middle of the
    window the quad actually samples, not the middle of the page -- the
    LC500's cluster reads u 0.275..0.785, so reflecting about the page centre
    slides the dial 12% of the quad's width behind the binnacle.
    """
    return (
        '<style id="beamxp-mirror">'
        f"body{{transform:scaleX(-1);transform-origin:{origin * 100:.4f}% 50%;}}"
        "</style>"
    )


def _mirrored_screen_page(page: str, origin: float = 0.5) -> str:
    """Return the page rendered left-to-right reversed about ``origin``."""
    if 'id="beamxp-mirror"' in page:
        return page
    style = _mirror_page_style(origin)
    match = re.search(r"</head\s*>", page, re.IGNORECASE)
    if match is not None:
        return page[: match.start()] + style + "\n" + page[match.start():]
    return style + "\n" + page


def _sampled_u_centre(context: VehicleContext, symbols: set[str]) -> float | None:
    """Middle of the horizontal texture window ``symbols`` sample, or None.

    A screen quad rarely reads the whole page: the LC500's cluster takes the
    middle half of it. The reflection has to turn that window about its own
    centre so the same pixels stay on the quad, exactly as the UV flip path
    reflects s within its own bounds rather than within 0..1.
    """
    if not symbols:
        return None
    from beamxp.core.shape_source import parse_member

    wanted = {symbol.lower() for symbol in symbols}
    wanted |= {f"{symbol}-material" for symbol in wanted}
    lowest = highest = None
    try:
        archive = zipfile.ZipFile(context.source_zip, "r")
    except Exception:
        return None
    with archive:
        for dae_path in context.dae_paths:
            try:
                root = parse_member(archive, dae_path).getroot()
            except Exception:
                continue
            for mesh in root.iter(f"{{{NS['c']}}}mesh"):
                sources = {
                    source.get("id"): source
                    for source in mesh.findall("c:source", NS)
                }
                for primitive in mesh:
                    if primitive.tag.rpartition("}")[2] not in {"triangles", "polylist"}:
                        continue
                    if (primitive.get("material") or "").lower() not in wanted:
                        continue
                    inputs = primitive.findall("c:input", NS)
                    if not inputs:
                        continue
                    stride = max(int(n.get("offset", "0")) for n in inputs) + 1
                    texcoord = None
                    for node in inputs:
                        if node.get("semantic") != "TEXCOORD":
                            continue
                        if texcoord is None or int(node.get("set", "0")) < int(
                            texcoord.get("set", "0")
                        ):
                            texcoord = node
                    index_node = primitive.find("c:p", NS)
                    if texcoord is None or index_node is None:
                        continue
                    source = sources.get(texcoord.get("source", "")[1:])
                    if source is None:
                        continue
                    array = source.find("c:float_array", NS)
                    accessor = source.find("c:technique_common/c:accessor", NS)
                    if array is None or array.text is None:
                        continue
                    values = [float(v) for v in array.text.split()]
                    uv_stride = int(accessor.get("stride", "2")) if accessor is not None else 2
                    offset = int(texcoord.get("offset", "0"))
                    indices = [int(v) for v in (index_node.text or "").split()]
                    for start in range(offset, len(indices), stride):
                        u = values[indices[start] * uv_stride]
                        lowest = u if lowest is None else min(lowest, u)
                        highest = u if highest is None else max(highest, u)
            if lowest is not None:
                break
    if lowest is None or highest is None:
        return None
    return (lowest + highest) / 2.0


def _mirrored_controller_pages(
    context: VehicleContext,
    controller_text: str,
    suffix: str,
    origin: float = 0.5,
) -> tuple[str, dict[str, str]]:
    """Give a controller its own mirrored copy of each page it renders.

    The copy keeps the donor's directory so its relative fonts and images still
    resolve, and only the file name carries the conversion's id.
    """
    vehicle_root = str(context.vehicle_path).strip("/").lower()
    pages: dict[str, str] = {}
    updated = controller_text
    try:
        archive = zipfile.ZipFile(context.source_zip, "r")
    except Exception:
        return controller_text, {}
    with archive:
        members = {name.lower(): name for name in archive.namelist()}
        for match in _LOCAL_PAGE_RE.finditer(controller_text):
            reference = match.group(1)
            member = members.get(reference.lower())
            if member is None:
                continue
            relative = reference.lower().removeprefix(vehicle_root).strip("/")
            if not relative or relative == reference.lower():
                # Outside this vehicle's folder: not ours to copy or reflect.
                continue
            try:
                page = archive.read(member).decode("utf-8", errors="replace")
            except Exception:
                continue
            head, _, name = relative.rpartition("/")
            stem, _, extension = name.rpartition(".")
            target_name = f"{stem}_beamxp_{suffix}.{extension}"
            target_relative = f"{head}/{target_name}" if head else target_name
            pages[target_relative] = _mirrored_screen_page(page, origin)
            head_reference, _, _ = reference.rpartition("/")
            updated = updated.replace(
                match.group(0),
                '"local://local/'
                + (f"{head_reference}/{target_name}" if head_reference else target_name)
                + '"',
            )
    return updated, pages


def _source_materials_referencing_runtime_alias(
    context: VehicleContext,
    runtime_alias: str,
) -> tuple[str, ...]:
    """Material keys whose stages draw from one runtime texture."""
    try:
        archive = zipfile.ZipFile(context.source_zip, "r")
    except Exception:
        return ()
    keys: list[str] = []
    with archive:
        for member in archive.namelist():
            if not member.lower().endswith(".materials.json"):
                continue
            try:
                document = parse_beamng_json(
                    archive.read(member).decode("utf-8-sig", errors="replace"),
                    label=member,
                )
            except Exception:
                continue
            if not isinstance(document, dict):
                continue
            for key, material in document.items():
                if not isinstance(material, dict):
                    continue
                for stage in material.get("Stages", []):
                    if not isinstance(stage, dict):
                        continue
                    if any(
                        isinstance(value, str) and _runtime_alias(value) == runtime_alias
                        for value in stage.values()
                        if isinstance(value, str) and value.strip().startswith("@")
                    ):
                        alias = _runtime_alias(key)
                        if alias and alias not in keys:
                            keys.append(alias)
                        break
    return tuple(keys)


def _rename_controller_file(part_body: str, source: str, target: str) -> str:
    """Point a part's controller row at the conversion's copy of that file."""
    controller = transform_helpers.extract_named_array(part_body, "controller")
    if not controller:
        return part_body
    pattern = re.compile(r'(\[\s*)"' + re.escape(source) + r'"(?=\s*[,\]])')
    updated, changed = pattern.subn(
        lambda match: match.group(1) + encode_beamng_json(target), controller
    )
    if not changed:
        return part_body
    return part_body.replace(controller, updated, 1)


def _rebind_part_glow_materials(
    part_body: str,
    renames: dict[str, str],
) -> tuple[str, set[str]]:
    """Point a part's own glow rows at the conversion's copies of a material.

    Returns the rewritten part and which trigger keys were touched, so the
    caller only has to fall back to the donor's row for a trigger this part
    does not carry.
    """
    glow = transform_helpers.extract_keyed_object(part_body, "glowMap")
    if not glow or not renames:
        return part_body, set()
    touched: set[str] = set()
    updated_entries: dict[str, str] = {}
    for key, _start, _end, value_text in _top_level_jbeam_object_entries(glow):
        rewritten = value_text
        for source, target in renames.items():
            rewritten = _replace_runtime_alias_in_glow_entry(rewritten, source, target)
        if rewritten != value_text:
            updated_entries[key] = rewritten
            touched.add(key)
    if not updated_entries:
        return part_body, set()
    return (
        part_body.replace(glow, _upsert_glowmap_entries(glow, updated_entries), 1),
        touched,
    )


def _patch_controller_owned_screen_parts(
    text: str,
    specs: list[dict[str, object]],
) -> tuple[str, int]:
    """Rewrite generated parts that load a controller owning a runtime tag."""
    key_pattern = re.compile(r'"((?:[^"\\]|\\.)*)"\s*:[\s,]*\{')
    masked = transform_helpers.mask_comments_preserve_offsets(text)
    out: list[str] = []
    cursor = 0
    changed = 0
    for match in key_pattern.finditer(masked):
        if match.start() < cursor:
            continue
        brace = masked.find("{", match.start(), match.end())
        try:
            end = transform_helpers.find_matching(masked, brace, "{", "}")
        except ValueError:
            continue
        part_id = match.group(1)
        part_body = text[match.start():end]
        if (
            '"slotType"' not in part_body
            or _GENERATED_HAND_PART_RE.search(part_id) is None
        ):
            continue
        updated = part_body
        for spec in specs:
            renamed = _rename_controller_file(
                updated,
                str(spec["sourceController"]),
                str(spec["targetController"]),
            )
            if renamed == updated:
                continue
            # Rewriting the part's own rows rather than replacing them with the
            # donor's keeps whatever texture correction has already done to the
            # other states of the same trigger.
            updated, rebound = _rebind_part_glow_materials(
                renamed, dict(spec["materialRenames"])
            )
            missing = {
                key: value
                for key, value in dict(spec["glowEntries"]).items()
                if key not in rebound
            }
            updated = _upsert_part_glow_entries(updated, missing)
        if updated == part_body:
            continue
        out.append(text[cursor:match.start()])
        out.append(updated)
        cursor = end
        changed += 1
    if not out:
        return text, 0
    out.append(text[cursor:])
    return "".join(out), changed


def _clone_runtime_material_definition(
    context: VehicleContext,
    source_alias: str,
    target_alias: str,
    runtime_aliases: dict[str, str] | None = None,
) -> dict[str, object] | None:
    try:
        archive = zipfile.ZipFile(context.source_zip, "r")
    except Exception:
        return None
    with archive:
        for member in archive.namelist():
            if not member.lower().endswith(".materials.json"):
                continue
            try:
                document = parse_beamng_json(
                    archive.read(member).decode("utf-8-sig", errors="replace"),
                    label=member,
                )
            except Exception:
                continue
            for key, material in document.items():
                if not isinstance(material, dict):
                    continue
                aliases = {
                    _runtime_alias(key),
                    _runtime_alias(material.get("name")),
                    _runtime_alias(material.get("mapTo")),
                }
                if source_alias not in aliases:
                    continue
                rewrites = runtime_aliases or {source_alias: target_alias}
                cloned = copy.deepcopy(material)
                cloned["name"] = target_alias
                cloned["mapTo"] = target_alias
                for stage in cloned.get("Stages", []):
                    if not isinstance(stage, dict):
                        continue
                    for stage_key, stage_value in tuple(stage.items()):
                        if not (
                            isinstance(stage_value, str)
                            and stage_value.strip().startswith("@")
                        ):
                            continue
                        replacement = rewrites.get(_runtime_alias(stage_value))
                        if replacement:
                            stage[stage_key] = "@" + replacement
                return cloned
    return None


def _append_controller_row(part_body: str, row: str, runtime_alias: str) -> str:
    controller = transform_helpers.extract_named_array(part_body, "controller")
    if controller:
        if runtime_alias.lower() in controller.lower():
            return part_body
        close = controller.rfind("]")
        if close < 0:
            return part_body
        prefix = controller[:close].rstrip()
        separator = "" if prefix.endswith(("[", ",")) else ","
        updated = prefix + separator + "\n      " + row + ",\n    " + controller[close:]
        return part_body.replace(controller, updated, 1)

    close = part_body.rfind("}")
    if close < 0:
        return part_body
    prefix = part_body[:close].rstrip()
    separator = "" if prefix.endswith(("{", ",")) else ","
    addition = (
        separator
        + '\n    "controller": [\n      ["fileName"],\n      '
        + row
        + ",\n    ],\n  "
    )
    return prefix + addition + part_body[close:]


def _replace_or_append_beam_navigator_row(
    part_body: str,
    row: str,
    source_alias: str,
    target_alias: str,
) -> str:
    """Move one generated part's navigator from its donor tag to our tag.

    BeamNG keys loaded controllers by their configured ``name`` and initializes
    every distinct row (``lua/vehicle/controller.lua``).  Appending a renamed
    navigator beside the donor therefore leaves two live HTML textures updating
    forever.  The conversion-specific part needs the same navigator settings,
    but under one conversion-owned runtime identity, so replace that exact row.
    """
    controller = transform_helpers.extract_named_array(part_body, "controller")
    if not controller:
        return _append_controller_row(part_body, row, target_alias)

    masked = transform_helpers.mask_comments_preserve_offsets(controller)
    matching_rows: list[tuple[int, int, str]] = []
    for match in _BEAM_NAVIGATOR_ROW_RE.finditer(masked):
        bracket = masked.find("[", match.start(), match.end())
        try:
            end = transform_helpers.find_matching(masked, bracket, "[", "]")
        except ValueError:
            continue
        existing_row = controller[bracket:end]
        material_match = re.search(
            _JBEAM_STRING_FIELD_RE.format(field="screenMaterialName"),
            existing_row,
        )
        if material_match is None:
            continue
        try:
            material = json.loads(material_match.group(0).split(":", 1)[1])
        except Exception:
            continue
        material_alias = _runtime_alias(material)
        if material_alias in {source_alias, target_alias}:
            matching_rows.append((bracket, end, material_alias))

    if not matching_rows:
        return _append_controller_row(part_body, row, target_alias)

    # Retain exactly one controller on repeated runs too.  Prefer an existing
    # target row when repairing an output made by an older BeamXP version;
    # otherwise the donor row is the position replaced in a clean build.
    anchor = next(
        (item for item in matching_rows if item[2] == target_alias),
        matching_rows[0],
    )
    updated_controller = controller
    for start, end, _material_alias in reversed(matching_rows):
        if start == anchor[0]:
            updated_controller = (
                updated_controller[:start] + row + updated_controller[end:]
            )
            continue
        current_masked = transform_helpers.mask_comments_preserve_offsets(
            updated_controller
        )
        right = end
        while right < len(current_masked) and current_masked[right].isspace():
            right += 1
        if right < len(current_masked) and current_masked[right] == ",":
            updated_controller = (
                updated_controller[:start] + updated_controller[right + 1 :]
            )
            continue
        left = start - 1
        while left >= 0 and current_masked[left].isspace():
            left -= 1
        if left >= 0 and current_masked[left] == ",":
            updated_controller = updated_controller[:left] + updated_controller[end:]
        else:
            updated_controller = updated_controller[:start] + updated_controller[end:]
    return part_body.replace(controller, updated_controller, 1)


def _upsert_part_glow_entries(part_body: str, entries: dict[str, str]) -> str:
    if not entries:
        return part_body
    glow = transform_helpers.extract_keyed_object(part_body, "glowMap")
    if glow:
        updated = _upsert_glowmap_entries(glow, entries)
        return part_body.replace(glow, updated, 1)
    close = part_body.rfind("}")
    if close < 0:
        return part_body
    prefix = part_body[:close].rstrip()
    separator = "" if prefix.endswith(("{", ",")) else ","
    rows = "".join(f"\n      {encode_beamng_json(key)}:{value}," for key, value in entries.items())
    return prefix + separator + '\n    "glowMap":{' + rows + "\n    },\n  " + part_body[close:]


def _patch_runtime_screen_parts(
    text: str,
    specs: list[dict[str, object]],
) -> tuple[str, int]:
    """Rebind screen owners and synchronize their generated glowMap forks.

    A flexbody's mesh name and its owning JBeam part id are independent.  In
    particular, a dedicated screen mesh commonly lives in a generated interior
    part, and texture correction can replace that mesh with one or more split
    nodes.  The mesh row is therefore the ownership evidence; requiring the
    part id to equal the mesh silently leaves the donor's runtime tag in place.

    Glow maps have broader scope: all selected parts merge into one table, so a
    duplicate private fork row on any generated part must name the same live
    target even though only the screen's owning part receives the controller.
    """
    key_pattern = re.compile(r'"((?:[^"\\]|\\.)*)"\s*:[\s,]*\{')
    masked = transform_helpers.mask_comments_preserve_offsets(text)
    out: list[str] = []
    cursor = 0
    changed = 0
    for match in key_pattern.finditer(masked):
        if match.start() < cursor:
            continue
        brace = masked.find("{", match.start(), match.end())
        try:
            end = transform_helpers.find_matching(masked, brace, "{", "}")
        except ValueError:
            continue
        part_id = match.group(1)
        part_body = text[match.start():end]
        if (
            '"slotType"' not in part_body
            or _GENERATED_HAND_PART_RE.search(part_id) is None
        ):
            continue
        updated = part_body
        for spec in specs:
            target_meshes = {
                str(mesh)
                for mesh in spec.get("targetMeshes", ())
                if str(mesh).strip()
            }
            owns_target_mesh = any(
                encode_beamng_json(mesh) in part_body for mesh in target_meshes
            )
            source_alias = _runtime_alias(spec["sourceAlias"])
            target_alias = _runtime_alias(spec["targetAlias"])
            source_glow_entries = {
                _runtime_alias(key): str(value)
                for key, value in dict(spec["glowEntries"]).items()
                if _runtime_alias(key)
            }
            part_glow = transform_helpers.extract_keyed_object(updated, "glowMap")
            current_glow_entries = {
                _runtime_alias(key): (key, value)
                for key, _start, _end, value in (
                    _top_level_jbeam_object_entries(part_glow or "{}")
                )
                if _runtime_alias(key)
            }
            fork_updates: dict[str, str] = {}
            forked_source_entries: set[str] = set()
            for raw_fork in spec.get("switchForks", ()):
                if not isinstance(raw_fork, Mapping):
                    continue
                fork_alias = _runtime_alias(raw_fork.get("alias"))
                fork_material = _runtime_alias(raw_fork.get("material"))
                if not fork_alias or not fork_material:
                    continue
                current = current_glow_entries.get(fork_material)
                bound_by_dae = bool(raw_fork.get("boundByDae"))
                # A JBeam's installed parts merge into one vehicle.glowMap.
                # Every generated duplicate of a live, DAE-bound fork must
                # therefore agree, or part merge order can restore a stale
                # self-reference.  Only the mesh owner may synthesize a row;
                # other generated parts are consistency updates, not owners.
                if not owns_target_mesh and not bound_by_dae:
                    continue
                if current is None and not (owns_target_mesh and bound_by_dae):
                    continue
                value = (
                    current[1]
                    if current is not None
                    else source_glow_entries.get(fork_alias)
                )
                if value is None:
                    continue
                raw_states = raw_fork.get("states")
                states = (
                    {
                        _runtime_alias(source): str(material)
                        for source, material in raw_states.items()
                        if _runtime_alias(source) and str(material).strip()
                    }
                    if isinstance(raw_states, Mapping)
                    else {}
                )
                # Start from the already-corrected fork row when it exists.
                # If integration supplied no row, reconstruct exactly that row
                # from the donor and the fork's state map.  In both cases the
                # static off/on materials stay corrected before the one live
                # state is moved to the conversion-owned webview.
                value = _replace_glow_material_states(
                    value,
                    fork_alias,
                    fork_material,
                    states,
                )
                live_renames = {source_alias: target_alias}
                corrected_live = states.get(source_alias)
                if corrected_live:
                    live_renames[_runtime_alias(corrected_live)] = target_alias
                if source_alias == fork_alias:
                    # Texture correction replaces a state equal to its base
                    # with the private fork name.  The EV3 authors its live
                    # navigator state exactly that way.
                    live_renames[fork_material] = target_alias
                for source, target in live_renames.items():
                    value = _replace_runtime_alias_in_glow_entry(
                        value, source, target
                    )
                if not any(
                    _runtime_alias(match.group("material")) == target_alias
                    for match in _GLOW_MATERIAL_STATE_RE.finditer(value)
                ):
                    continue
                fork_updates[
                    current[0] if current is not None else str(raw_fork.get("material"))
                ] = value
                forked_source_entries.add(fork_alias)
            if fork_updates:
                updated = _upsert_part_glow_entries(updated, fork_updates)
            if not owns_target_mesh:
                continue

            # A selected child slot can contribute the same donor glowMap key
            # after this generated parent is merged.  The converted DAE binds
            # a private trigger in that case, so preserve this part's already
            # corrected static states under the private key as well.  A stale
            # child row then continues to control only the donor material.
            trigger_renames = {
                _runtime_alias(source): str(target)
                for source, target in dict(spec.get("triggerRenames", {})).items()
                if _runtime_alias(source) and str(target).strip()
            }
            material_renames = {
                _runtime_alias(source): str(target)
                for source, target in dict(spec.get("materialRenames", {})).items()
                if _runtime_alias(source) and str(target).strip()
            }
            if trigger_renames:
                current_glow = transform_helpers.extract_keyed_object(updated, "glowMap")
                current_entries = {
                    _runtime_alias(key): value
                    for key, _start, _end, value in (
                        _top_level_jbeam_object_entries(current_glow or "{}")
                    )
                    if _runtime_alias(key)
                }
                fallback_entries = {
                    _runtime_alias(key): str(value)
                    for key, value in dict(spec.get("directGlowEntries", {})).items()
                    if _runtime_alias(key)
                }
                private_entries: dict[str, str] = {}
                for source_trigger, target_trigger in trigger_renames.items():
                    value = current_entries.get(source_trigger)
                    if value is None:
                        value = fallback_entries.get(_runtime_alias(target_trigger))
                    if value is None:
                        continue
                    value = _replace_glow_material_states(
                        value,
                        source_trigger,
                        target_trigger,
                        material_renames,
                    )
                    private_entries[target_trigger] = value
                if private_entries:
                    updated = _upsert_part_glow_entries(updated, private_entries)

            updated = _replace_or_append_beam_navigator_row(
                updated,
                str(spec["controllerRow"]),
                source_alias,
                target_alias,
            )
            # In place first: this runs after texture correction has rewritten
            # the other states of the same trigger, and replacing the row with
            # the donor's would hand those states back to the donor.
            updated, rebound = _rebind_part_glow_materials(
                updated,
                material_renames
                or {str(spec["sourceAlias"]): str(spec["targetAlias"])},
            )
            satisfied_entries = {
                _runtime_alias(trigger) for trigger in rebound
            } | forked_source_entries | set(trigger_renames)
            updated = _upsert_part_glow_entries(
                updated,
                {
                    key: value
                    for key, value in dict(spec["glowEntries"]).items()
                    if _runtime_alias(key) not in satisfied_entries
                },
            )
        if updated == part_body:
            continue
        out.append(text[cursor:match.start()])
        out.append(updated)
        cursor = end
        changed += 1
    if not out:
        return text, 0
    out.append(text[cursor:])
    return "".join(out), changed


def isolate_converted_runtime_screens(
    context: VehicleContext,
    output_vehicle_dir: Path,
    source_meshes: Iterable[str],
    target_hands: Iterable[str],
    reflected_geometry: bool = True,
    generated_switch_forks: Iterable[Mapping[str, object]] = (),
    rigid_only_materials: Iterable[str] = (),
    generated_mesh_renames: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Give switched HTML screens a conversion-owned webview/material key.

    Two stock configs can safely share their authored runtime identity. A
    converted mesh has different UV consumers and corrected overlay materials,
    so it must not recreate the stock vehicle's live texture under that key.
    """
    nav_scope = nav_screen_mesh_scope(context)
    uv_flipped_sources = set(source_meshes)
    selected_sources = uv_flipped_sources.intersection(nav_scope)
    hands = set(target_hands)
    renames = generated_mesh_renames or {}
    switch_forks = tuple(
        fork for fork in generated_switch_forks if isinstance(fork, Mapping)
    )

    def generated_targets_for(source_ids: Iterable[str]) -> set[str]:
        """Generated mesh names carrying exactly ``source_ids``.

        Runtime isolation runs after texture-correction integration, and a
        corrected mesh usually comes out of it under the name it went in
        with. One a prop also binds does not: its correction is carried by a
        copy beside it, which is the one holding the screen.
        """
        targets = {
            generated_mesh_name(source_mesh, hand)
            for source_mesh in source_ids
            for hand in hands
        }
        return targets | {
            str(renames[mesh]) for mesh in targets if renames.get(mesh)
        }

    controllers = _source_beam_navigator_objects(context)
    suffix = mod_id_for_context(context).lower()
    material_definitions: dict[str, object] = {}
    specs: list[dict[str, object]] = []
    planned_collada_retargets: list[tuple[Path, set[str], dict[str, str]]] = []
    for source_alias, controller_object in controllers.items():
        runtime_material_keys = _source_materials_referencing_runtime_alias(
            context, source_alias
        )
        # A glow state usually names a material, not the @webview sampled by
        # that material.  Follow every material drawing from the navigator tag
        # so a row whose only live state is a sibling (for example a dim screen)
        # is still discovered and isolated.
        source_entries: dict[str, str] = {}
        for material_key in (source_alias, *runtime_material_keys):
            for key, value in _source_glow_entries_for_runtime_alias(
                context, material_key
            ).items():
                source_entries.setdefault(key, value)
        navigator_materials = {
            _runtime_alias(alias)
            for alias in (source_alias, *runtime_material_keys, *source_entries)
            if _runtime_alias(alias)
        }
        owned_sources = {
            source_mesh
            for source_mesh in selected_sources
            if navigator_materials.intersection(
                _runtime_alias(alias)
                for alias in nav_scope.get(source_mesh, ())
            )
        }
        target_meshes = generated_targets_for(owned_sources)
        if not target_meshes:
            continue
        owned_nav_materials = {
            _runtime_alias(alias)
            for source_mesh in owned_sources
            for alias in nav_scope.get(source_mesh, ())
            if _runtime_alias(alias)
        }
        source_entries = {
            key: value
            for key, value in source_entries.items()
            if _runtime_alias(key) in owned_nav_materials
        }
        bound_materials_by_dae: dict[Path, set[str]] = {}
        bound_materials: set[str] = set()
        for dae_path in output_vehicle_dir.rglob("*.dae"):
            dae_materials: set[str] = set()
            for materials in _node_material_symbols(dae_path, target_meshes).values():
                dae_materials.update(materials)
            if dae_materials:
                bound_materials_by_dae[dae_path] = dae_materials
                bound_materials.update(dae_materials)
        source_glow_aliases = {
            _runtime_alias(alias) for alias in source_entries if _runtime_alias(alias)
        }
        relevant_forks: list[dict[str, object]] = []
        for fork in switch_forks:
            fork_alias = _runtime_alias(fork.get("alias"))
            fork_material = _runtime_alias(fork.get("material"))
            if fork_alias not in source_glow_aliases or not fork_material:
                continue
            raw_part_keys = fork.get("partKeys") or ()
            if isinstance(raw_part_keys, str):
                raw_part_keys = (raw_part_keys,)
            elif not isinstance(raw_part_keys, Iterable):
                raw_part_keys = ()
            part_keys = {
                str(key).strip() for key in raw_part_keys if str(key).strip()
            }
            if part_keys and part_keys.isdisjoint(owned_sources):
                continue
            bound_by_dae = fork_material in bound_materials
            if bound_materials and not bound_by_dae:
                continue
            raw_states = fork.get("states")
            relevant_forks.append(
                {
                    "alias": fork_alias,
                    "material": str(fork.get("material")),
                    "states": dict(raw_states) if isinstance(raw_states, Mapping) else {},
                    "boundByDae": bound_by_dae,
                }
            )
        target_alias = f"{source_alias}_beamxp_{suffix}"

        # A navigator tag is not necessarily used by only one material.  The
        # Ardente, for example, has bright and dim screen materials that both
        # sample the same @ardente_gps_screen webview.  Moving the controller
        # but cloning only the bright material leaves the dim state sampling a
        # render target nobody creates.
        material_renames: dict[str, str] = {}
        for material_key in runtime_material_keys:
            target_material = (
                target_alias
                if material_key == source_alias
                else f"{material_key}_beamxp_{suffix}"
            )
            cloned = _clone_runtime_material_definition(
                context,
                material_key,
                target_material,
                {source_alias: target_alias},
            )
            if cloned is None:
                continue
            material_definitions[target_material] = cloned
            material_renames[material_key] = target_material
        if not material_renames:
            continue

        # A source child slot can merge a stale glowMap row after the generated
        # parent.  For trigger materials painted by the converted screen mesh,
        # isolate the COLLADA binding and give the generated part a private
        # trigger key.  The child may still restore its donor key, but that key
        # no longer addresses the converted geometry.
        direct_sources = set(source_glow_aliases)
        if source_alias in bound_materials:
            direct_sources.add(source_alias)
        trigger_renames: dict[str, str] = {}
        for trigger_alias in sorted(direct_sources.intersection(bound_materials)):
            target_trigger = material_renames.get(trigger_alias)
            if target_trigger is None:
                target_trigger = f"{trigger_alias}_beamxp_{suffix}"
                cloned = _clone_runtime_material_definition(
                    context,
                    trigger_alias,
                    target_trigger,
                    {source_alias: target_alias},
                )
                if cloned is None:
                    continue
                material_definitions[target_trigger] = cloned
                material_renames[trigger_alias] = target_trigger
            trigger_renames[trigger_alias] = target_trigger

        if not source_entries and not trigger_renames:
            continue
        controller = _replace_jbeam_string_field(
            controller_object, "screenMaterialName", "@" + target_alias
        )
        controller = _replace_jbeam_string_field(
            controller, "name", "beamxp_" + target_alias
        )
        glow_entries: dict[str, str] = {}
        direct_glow_entries: dict[str, str] = {}
        for key, value in source_entries.items():
            rewritten = value
            for source_material, target_material in material_renames.items():
                rewritten = _replace_runtime_alias_in_glow_entry(
                    rewritten, source_material, target_material
                )
            glow_entries[key] = rewritten
            target_trigger = trigger_renames.get(_runtime_alias(key))
            if target_trigger:
                direct_glow_entries[target_trigger] = rewritten

        for dae_path, dae_materials in bound_materials_by_dae.items():
            dae_renames = {
                source: target
                for source, target in trigger_renames.items()
                if source in dae_materials
            }
            if dae_renames:
                planned_collada_retargets.append(
                    (dae_path, set(target_meshes), dae_renames)
                )
        specs.append(
            {
                "sourceAlias": source_alias,
                "targetAlias": target_alias,
                "controllerRow": '["beamNavigator", ' + controller + "]",
                "glowEntries": glow_entries,
                "targetMeshes": sorted(target_meshes),
                "switchForks": relevant_forks,
                "materialRenames": material_renames,
                "triggerRenames": trigger_renames,
                "directGlowEntries": direct_glow_entries,
            }
        )

    # Isolating the tag is needed whatever the conversion does to the geometry.
    # Page orientation, however, belongs to each controller's own screen.  The
    # geometry exporter reflects only the aliases in this exact per-mesh scope
    # (``generation.generate_daes`` passes it as ``flip_materials``).  Use the
    # same set here: another display material merely sharing the mesh is not
    # evidence that this controller's own UV island moved.  A scoped mirrored
    # island gets one UV flip and must not also reflect its HTML; an unscoped
    # controller keeps the HTML fallback.
    display_scope = display_texture_flip_scope(context)
    uv_owned_materials = {
        _runtime_alias(alias)
        for source_mesh in uv_flipped_sources.intersection(display_scope)
        for alias in display_scope.get(source_mesh, ())
        if _runtime_alias(alias)
    }
    # A UV flip is not the only way a screen can end up already the right way
    # round.  A perimeter-symmetric piece is moved across by a rotation, never
    # a reflection, so its screen never reversed and a reflected page would be
    # the only reversal it ever got.  The LC500's cluster is exactly that on
    # both interiors, which is why it read backwards on every trim.
    rigid_only_materials = {
        _runtime_alias(alias)
        for alias in rigid_only_materials
        if _runtime_alias(alias)
    }
    controller_specs, controller_materials, controller_lua, controller_pages = (
        _controller_owned_screen_specs(
            context,
            controllers,
            suffix,
            reflect_pages=reflected_geometry,
            uv_owned_materials=uv_owned_materials,
            rigid_only_materials=rigid_only_materials,
        )
    )
    material_definitions.update(controller_materials)

    patched_files: list[str] = []
    for path in sorted(output_vehicle_dir.rglob("*.jbeam")):
        original = path.read_text(encoding="utf-8")
        updated = original
        if specs:
            updated, _changed = _patch_runtime_screen_parts(
                updated, specs
            )
        if controller_specs:
            updated, _changed = _patch_controller_owned_screen_parts(
                updated, controller_specs
            )
        if updated == original:
            continue
        path.write_text(updated, encoding="utf-8")
        patched_files.append(str(path))
    if not patched_files:
        return {
            "enabled": False,
            "materials": [],
            "jbeamFiles": [],
            "colladaRetargets": [],
        }

    collada_retargets: list[dict[str, object]] = []
    for dae_path, node_ids, renames in planned_collada_retargets:
        nodes = _retarget_runtime_screen_nodes(dae_path, node_ids, renames)
        if not nodes:
            continue
        collada_retargets.append(
            {
                "daeFile": str(dae_path),
                "nodes": nodes,
                "materials": dict(sorted(renames.items())),
            }
        )

    written_lua: list[str] = []
    for file_name, text in controller_lua.items():
        path = output_vehicle_dir / "lua" / "controller" / f"{file_name}.lua"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written_lua.append(str(path))

    written_pages: list[str] = []
    for relative, text in controller_pages.items():
        path = output_vehicle_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written_pages.append(str(path))

    material_path = output_vehicle_dir / "beamxp_runtime_screens.materials.json"
    material_path.write_text(
        encode_beamng_json(material_definitions, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "enabled": True,
        "materials": sorted(material_definitions),
        "jbeamFiles": patched_files,
        "colladaRetargets": collada_retargets,
        "controllerFiles": sorted(written_lua),
        "screenPages": sorted(written_pages),
    }


def _controller_owned_screen_specs(
    context: VehicleContext,
    navigator_controllers: dict[str, str],
    suffix: str,
    reflect_pages: bool = False,
    uv_owned_materials: Iterable[str] = (),
    rigid_only_materials: Iterable[str] = (),
) -> tuple[list[dict[str, object]], dict[str, object], dict[str, str], dict[str, str]]:
    """Plan the isolation of runtime tags a mod's own controller hard-codes.

    The navigator path can move its tag because ``screenMaterialName`` is a
    jbeam field.  A controller that names its tag in Lua cannot, so the
    conversion ships a copy of that controller under its own file name, points
    the copy at its own tag, and re-binds every material that drew from the
    original.
    """
    aliases = _runtime_aliases_in_source_materials(context)
    owners = _lua_owned_runtime_aliases(
        context,
        (alias for alias in aliases if alias not in navigator_controllers),
    )
    if not owners:
        return [], {}, {}, {}

    lua_sources = _source_controller_lua(context)
    specs: list[dict[str, object]] = []
    materials: dict[str, object] = {}
    lua_files: dict[str, str] = {}
    page_files: dict[str, str] = {}
    geometry_owned = {
        _runtime_alias(alias) for alias in uv_owned_materials if _runtime_alias(alias)
    }
    never_reflected = {
        _runtime_alias(alias) for alias in rigid_only_materials if _runtime_alias(alias)
    }
    for source_alias, source_controller in sorted(owners.items()):
        entry = lua_sources.get(source_controller)
        if entry is None:
            continue
        target_alias = f"{source_alias}_beamxp_{suffix}"
        head, _, stem = source_controller.rpartition("/")
        target_controller = f"{head}/{stem}_beamxp_{suffix}" if head else f"{stem}_beamxp_{suffix}"

        renames: dict[str, str] = {}
        for material_key in _source_materials_referencing_runtime_alias(
            context, source_alias
        ):
            target_material = f"{material_key}_beamxp_{suffix}"
            cloned = _clone_runtime_material_definition(
                context,
                material_key,
                target_material,
                {source_alias: target_alias},
            )
            if cloned is None:
                continue
            materials[target_material] = cloned
            renames[material_key] = target_material
        if not renames:
            continue

        glow_entries: dict[str, str] = {}
        for material_key, target_material in renames.items():
            for key, value in _source_glow_entries_for_runtime_alias(
                context, material_key
            ).items():
                glow_entries[key] = _replace_runtime_alias_in_glow_entry(
                    glow_entries.get(key, value), material_key, target_material
                )

        controller_text = _retag_controller_lua(entry[1], source_alias, target_alias)
        controller_materials = {
            _runtime_alias(alias)
            for alias in (source_alias, *renames, *glow_entries)
            if _runtime_alias(alias)
        }
        if (
            reflect_pages
            and controller_materials.isdisjoint(geometry_owned)
            and controller_materials.isdisjoint(never_reflected)
        ):
            # The glow trigger keys are the symbols the DAE binds, which is what
            # tells us how much of the page this screen actually shows.
            origin = _sampled_u_centre(context, set(glow_entries))
            controller_text, pages = _mirrored_controller_pages(
                context,
                controller_text,
                suffix,
                0.5 if origin is None else origin,
            )
            page_files.update(pages)
        lua_files[target_controller] = controller_text
        specs.append(
            {
                "sourceAlias": source_alias,
                "targetAlias": target_alias,
                "sourceController": source_controller,
                "targetController": target_controller,
                "materialRenames": renames,
                "glowEntries": glow_entries,
            }
        )
    return specs, materials, lua_files, page_files


def _runtime_aliases_in_source_materials(context: VehicleContext) -> tuple[str, ...]:
    """Every ``@`` runtime texture the donor's materials draw from."""
    try:
        archive = zipfile.ZipFile(context.source_zip, "r")
    except Exception:
        return ()
    aliases: list[str] = []
    with archive:
        for member in archive.namelist():
            if not member.lower().endswith(".materials.json"):
                continue
            try:
                document = parse_beamng_json(
                    archive.read(member).decode("utf-8-sig", errors="replace"),
                    label=member,
                )
            except Exception:
                continue
            if not isinstance(document, dict):
                continue
            for material in document.values():
                if not isinstance(material, dict):
                    continue
                for stage in material.get("Stages", []):
                    if not isinstance(stage, dict):
                        continue
                    for value in stage.values():
                        if not (
                            isinstance(value, str) and value.strip().startswith("@")
                        ):
                            continue
                        alias = _runtime_alias(value)
                        if alias and alias not in aliases:
                            aliases.append(alias)
    return tuple(aliases)


def baked_mesh_copies_by_target(
    baked_shared_specs: Iterable[BakedMeshSpec],
) -> dict[tuple[str, str], list[str]]:
    """Per-row baked copies, keyed by the mesh and hand they were minted for.

    ``baked_mesh_output_name`` appends the config, owning part and row index to
    the generated name, so one configured mesh can hold several copies and none
    of them answers to ``generated_mesh_name``.
    """
    copies: dict[tuple[str, str], list[str]] = {}
    for spec in baked_shared_specs:
        copies.setdefault((spec.configured_mesh, spec.target_hand), []).append(
            spec.output_mesh
        )
    return copies


def integrate_texture_correction_artifacts(
    context: VehicleContext,
    output_root: Path,
    output_vehicle_dir: Path,
    texture_correction_report: dict[str, object],
    target_hands: Iterable[str],
    *,
    texture_correction_targets: dict[str, set[str]] | None = None,
    structural_sources: dict[str, str] | None = None,
    prop_meshes: set[str] | None = None,
    flexbody_meshes: set[str] | None = None,
    baked_mesh_copies: dict[tuple[str, str], list[str]] | None = None,
    baked_flexbody_copies: dict[str, dict[str, list[list[float]]]] | None = None,
) -> dict[str, object]:
    jobs = texture_correction_report.get("jobs", [])
    if not isinstance(jobs, list) or not jobs:
        return {"enabled": False, "daePatches": [], "jbeamPatch": {"files": [], "replacedRows": 0}}

    dae_patches: list[dict[str, object]] = []
    grouped_meshes: set[str] = set()
    row_renames: dict[str, str] = {}
    glow_material_alias_sets: list[dict[str, str]] = []
    glow_switch_base_aliases: set[str] = set()
    glow_switch_forks: list[SwitchBaseFork] = []
    corrected_piece_materials: dict[str, set[str]] = {}
    # Every material a corrected mesh binds; None once any export is unreadable,
    # since an incomplete set would leave a corrected mesh's switch stock.
    corrected_mesh_aliases: set[str] | None = set()
    generated_mesh_sources: dict[str, str] = {}
    material_sources: dict[str, str] = {}
    hands = sorted(set(target_hands))
    texture_correction_targets = texture_correction_targets or {}
    structural_sources = structural_sources or {}
    prop_meshes = prop_meshes or set()
    flexbody_meshes = flexbody_meshes or set()
    baked_mesh_copies = baked_mesh_copies or {}
    baked_flexbody_copies = baked_flexbody_copies or {}
    # 2026-11-09: Preserve job/mesh order while accumulating each destination's
    # edits. Trees live only for this integration; readers after it see the
    # finished files, and a no-op never causes a write.
    target_trees: dict[Path, ET.ElementTree] = {}
    changed_daes: set[Path] = set()
    adopted_props: dict[str, dict] = {}
    adopted_prop_daes: dict[Path, set[str]] = {}
    adopted_names: set[str] = set()
    output_prop_names: set[str] | None = None
    follow_corrections = {}

    def target_tree(path: Path) -> ET.ElementTree:
        if path not in target_trees:
            target_trees[path] = ET.parse(path)
        return target_trees[path]

    for job in jobs:
        if not isinstance(job, dict):
            continue
        dae_member = str(job.get("dae") or "")
        output_directory = Path(str(job.get("outputDirectory") or ""))
        report_path = Path(str(job.get("reportPath") or ""))
        if not dae_member or not output_directory.is_dir() or not report_path.is_file():
            continue
        target_dae = generated_dae_output_path(output_root, output_vehicle_dir, context, dae_member)
        if not target_dae.is_file():
            dae_patches.append({"dae": dae_member, "target": str(target_dae), "error": "generated DAE not found"})
            continue
        alias_to_material = _prepare_texture_correction_materials(
            output_directory,
            target_dae.parent,
            output_root,
        )
        switch_base_aliases = _texture_correction_switch_base_aliases(output_directory)
        glow_switch_base_aliases.update(switch_base_aliases)
        glow_switch_forks.extend(alias_to_material.switch_forks)
        if alias_to_material:
            glow_material_alias_sets.append(dict(alias_to_material))
            for aliases in (alias_to_material.shared, *alias_to_material.by_part.values()):
                for alias, material in aliases.items():
                    material_sources.setdefault(material.lower(), _normalise_material_alias(alias))
        detail = json.loads(report_path.read_text(encoding="utf-8"))
        # 2026-11-19: Correction reports identify COLLADA nodes by id/key,
        # while JBeam and the configured recipe can use the node's name.
        # Resolve both through this DAE's source objects before choosing the
        # generated targets, including their per-row baked copies.
        targets_by_alias: dict[str, set[str]] = {}
        source_names_by_alias: dict[str, set[str]] = {}
        for configured, targets in texture_correction_targets.items():
            obj = getattr(context, "objects", {}).get(configured)
            if (obj is not None and obj.dae_path == dae_member
                    and (not job.get("sourceZip")
                         or Path(job["sourceZip"]) == (obj.dae_source_zip or context.source_zip))):
                aliases = {configured, obj.id, obj.name}
                for alias in aliases:
                    targets_by_alias.setdefault(alias, set()).update(targets)
                    source_names_by_alias.setdefault(alias, set()).update(aliases)
            else:
                targets_by_alias.setdefault(configured, set()).update(targets)
        for dae_export in detail.get("dae_exports", []):
            if not isinstance(dae_export, dict):
                continue
            source_part = dae_export.get("source_part")
            if not isinstance(source_part, dict):
                continue
            source_mesh = str(source_part.get("key") or source_part.get("node_id") or "")
            source_aliases = {str(source_part[key]) for key in ("key", "node_id", "node_name")
                              if source_part.get(key)}
            source_aliases.update(set().union(*(source_names_by_alias.get(alias, set())
                                               for alias in source_aliases)))
            # Where one texture needed correcting twice, the alias means a
            # different corrected material per mesh; ask for this mesh's.
            part_alias_to_material = alias_to_material.for_part(source_mesh)
            state_alias_to_material = {
                alias: material
                for alias, material in part_alias_to_material.items()
                if alias not in switch_base_aliases
            }
            collada_alias_to_material = dict(state_alias_to_material)
            # A switch base must not be retargeted to one of its own states --
            # that would bind the lit texture and lose the switch. It is
            # retargeted to this mesh's own base instead, which is what gives
            # ``getMeshesContainingMaterial`` a per-mesh answer.
            collada_alias_to_material.update(
                alias_to_material.switch_bases_for_part(source_mesh)
            )
            rows = dae_export.get("generated_flexbody_rows", [])
            split_nodes = [
                str(row.get("node_id") or "")
                for row in rows
                if isinstance(row, dict) and row.get("node_id")
            ]
            source_dae = Path(str(dae_export.get("dae_path") or ""))
            # 2026-11-18: Follow consumes the same accepted pieces as geometry.
            from beamxp.trigger_follow import correction_regions

            follow_corrections[source_mesh] = {
                'path': source_dae,
                'regions': correction_regions(dae_export.get('export_info', {})),
                'mesh_adoption': dae_export.get('mesh_adoption'),
            }
            for alias in sorted(source_aliases):
                follow_corrections[alias] = follow_corrections[source_mesh]
            if corrected_mesh_aliases is not None:
                bound = _dae_bound_material_aliases(source_dae)
                corrected_mesh_aliases = (
                    None if bound is None else corrected_mesh_aliases | bound
                )
            target_meshes = sorted(set().union(*(targets_by_alias.get(alias, set()) for alias in source_aliases))
                                   or {source_mesh})
            # 2026-11-18: A qualified separate facade carries the whole prop's
            # frame. Its local geometry is restored after material retargeting.
            adoption = dae_export.get('mesh_adoption')
            adopted_target_meshes = set()
            if adoption:
                from beamxp import hand_drive_core as core
                from beamxp.mesh_adoption import declared_prop_names

                if output_prop_names is None:
                    output_prop_names = declared_prop_names(core, output_vehicle_dir)
                for target_mesh in target_meshes:
                    if structural_sources.get(target_mesh) in source_aliases:
                        continue
                    names = {name for hand in hands for name in (
                        generated_mesh_name(target_mesh, hand),
                        *baked_mesh_copies.get((target_mesh, hand), ()),
                    )}
                    names &= output_prop_names
                    if not names:
                        continue
                    adopted_target_meshes.add(target_mesh)
                    adopted_props.update({name: adoption for name in names})
                    adopted_prop_daes.setdefault(target_dae, set()).update(names)
            structural_target_meshes = [
                target_mesh
                for target_mesh in target_meshes
                if structural_sources.get(target_mesh) in source_aliases
            ]
            # A prop row names one mesh and the engine spawns it from the node
            # it finds under that name (``vehicleObj:addProp``,
            # lua/common/jbeam/sections/meshs.lua), placing it from that node's
            # own frame. Grouping rebuilds the node, baking the sweep's
            # transforms into identity-placed geometry, which moves that frame
            # under a prop that was counting on it. So a prop keeps its
            # whole-mesh copy -- usually a per-row baked one -- and takes the
            # correction through that copy's materials instead, the same way a
            # structural mirror does.
            prop_target_meshes = [
                target_mesh
                for target_mesh in target_meshes
                if target_mesh not in structural_target_meshes
                and target_mesh in (prop_meshes | adopted_target_meshes)
                and target_mesh not in flexbody_meshes
            ]
            row_target_meshes = [
                target_mesh
                for target_mesh in target_meshes
                if target_mesh not in structural_target_meshes
                and target_mesh not in prop_target_meshes
            ]
            # A mesh bound both ways needs both: the whole-mesh copy stays put
            # under the name the prop spawns, and the grouped correction is
            # added beside it under a name of its own for the flexbody row to
            # follow. The Ardente's ``grp_shifter_knob_a`` is the case.
            grouped_node_names: list[str] = []
            job_renames: dict[str, str] = {}
            # A flexbody row on a shared mesh names its own baked copy, so the
            # pieces go there too; prop copies stay whole (see above).
            copy_placements: dict[str, list[list[float]]] = {}
            for target_mesh in row_target_meshes:
                for hand in hands:
                    generated = generated_mesh_name(target_mesh, hand)
                    if target_mesh in prop_meshes:
                        node_name = f"{generated}__beamxp_corrected"
                        job_renames[generated] = node_name
                    else:
                        node_name = generated
                    grouped_node_names.append(node_name)
                    copy_placements.update(baked_flexbody_copies.get(safe_id(generated), {}))
            grouped: list[str] = []
            if grouped_node_names and split_nodes:
                grouped, piece_materials = _group_texture_correction_dae(
                    target_dae,
                    source_dae,
                    set(split_nodes),
                    collada_alias_to_material,
                    grouped_node_names,
                    copy_placements,
                    target_tree=target_tree(target_dae),
                )
                if grouped:
                    changed_daes.add(target_dae)
                    # Pooled across every job before anything is decided from
                    # them: a material is only unreflected when no piece
                    # anywhere mirrored it, and the LC500 binds its cluster on
                    # both the base interior and the facelift.
                    for piece, symbols in piece_materials.items():
                        corrected_piece_materials.setdefault(
                            f"{target_dae}:{piece}", set()
                        ).update(symbols)
                    row_renames.update(job_renames)
                    # Keyed on the generated name throughout: the glow pass
                    # reads the part that carries a mesh off the JBeam as it
                    # arrived, which is before any row was renamed.
                    for target_mesh in row_target_meshes:
                        for hand in hands:
                            generated = generated_mesh_name(target_mesh, hand)
                            grouped_meshes.add(generated)
                            generated_mesh_sources[generated] = source_mesh
                    for copy_name in copy_placements.keys() & set(grouped):
                        grouped_meshes.add(copy_name)
                        generated_mesh_sources[copy_name] = source_mesh
            retargeted: list[str] = []
            retarget_target_meshes = structural_target_meshes + prop_target_meshes
            if retarget_target_meshes:
                # A prop's row usually names a per-row baked copy rather than
                # the shared ``_xp_rhd`` one -- a mirrored prop is baked
                # unconditionally, because its node triad is left-handed and
                # baseRotationGlobal cannot express a reflection -- so the
                # copies have to be retargeted by the names they were minted
                # with, not by the name they were minted from.
                retarget_nodes = {
                    name
                    for target_mesh in retarget_target_meshes
                    for hand in hands
                    for name in (
                        generated_mesh_name(target_mesh, hand),
                        *baked_mesh_copies.get((target_mesh, hand), ()),
                    )
                }
                if retarget_nodes and collada_alias_to_material:
                    retargeted = _retarget_texture_correction_generated_nodes(
                        target_dae,
                        source_dae,
                        retarget_nodes,
                        collada_alias_to_material,
                        target_tree=target_tree(target_dae),
                    )
                if retargeted:
                    changed_daes.add(target_dae)
                # A mesh retargeted in place is bound to this mesh's own base
                # just as a split one is, so its part needs the same glowMap
                # entry. The LC500's doors come through here.
                for name in retarget_nodes:
                    generated_mesh_sources[name] = source_mesh
            dae_patches.append(
                {
                    "sourceMesh": source_mesh,
                    "sourceDae": str(source_dae),
                    "targetDae": str(target_dae),
                    "groupedNodes": grouped,
                    "retargetedNodes": retargeted,
                    "propTargetMeshes": prop_target_meshes,
                    "materialAliases": sorted(part_alias_to_material),
                    "colladaMaterialAliases": sorted(collada_alias_to_material),
                    "switchBaseAliases": sorted(switch_base_aliases),
                }
            )

    if follow_corrections:
        from beamxp import hand_drive_core as core
        from beamxp.trigger_follow import patch_export

        patch_export(core, output_vehicle_dir, follow_corrections)
    if adopted_props:
        from beamxp import hand_drive_core as core
        from beamxp.mesh_adoption import patch_prop_rows, unmirror_prop_geometry

        adopted_names = patch_prop_rows(core, output_vehicle_dir, adopted_props)
        for path, names in adopted_prop_daes.items():
            if names & adopted_names:
                unmirror_prop_geometry(core, target_tree(path), names & adopted_names)
                changed_daes.add(path)
    for path, tree in target_trees.items():
        if path in changed_daes:
            write_xml_tree(tree, path)
    target_trees.clear()

    # A switch whose meshes all landed in rigid pieces must keep its stock
    # states; nothing reflected them, so a corrected texture would read
    # backwards.  Never let one job's rigid piece speak for another job's
    # mirrored one, though: a material corrected anywhere is corrected.
    rigid_only_piece_aliases = _rigid_only_material_aliases(corrected_piece_materials)
    glow_rigid_only_aliases = rigid_only_piece_aliases - {
        _normalise_jbeam_material_alias(alias)
        for alias_set in glow_material_alias_sets
        for alias in alias_set
    }
    jbeam_patch = _patch_texture_correction_jbeams(
        output_vehicle_dir,
        grouped_meshes,
        glow_material_alias_sets,
        glow_switch_base_aliases,
        context.jbeam_texts.values(),
        glow_switch_forks,
        generated_mesh_sources,
        glow_rigid_only_aliases,
        row_renames,
        corrected_mesh_aliases,
    )
    return {
        "enabled": True,
        "daePatches": dae_patches,
        "jbeamPatch": jbeam_patch,
        "groupedMeshes": sorted(grouped_meshes),
        "renamedMeshes": dict(row_renames),
        "adoptedProps": sorted(adopted_names),
        "materialSources": material_sources,
        "rigidOnlyMaterials": sorted(glow_rigid_only_aliases),
        # Before that subtraction: a page on a piece nothing reflected is
        # already the right way round however the material was corrected
        # elsewhere, which is a different question from which glow state to
        # bind.
        "rigidOnlyPieceMaterials": sorted(rigid_only_piece_aliases),
        "switchBaseForks": [
            {
                "alias": fork.alias,
                "material": fork.name,
                "partKeys": list(fork.part_keys),
                "states": dict(fork.states),
            }
            for fork in glow_switch_forks
        ],
    }


def deduplicate_generated_flexbodies(
    context: VehicleContext,
    output_vehicle_dir: Path,
    object_modes: dict[str, str],
    target_hands: Iterable[str],
    material_sources: dict[str, str],
) -> list[dict[str, object]]:
    """2026-09-08: isolate overlapping authored faces within one fitted part."""
    from beamxp.core.collada_overlap import (
        duplicate_uv_keys, filter_duplicate_faces, mesh_faces,
    )

    sources = {
        generated_mesh_name(mesh, hand): mesh
        for mesh, mode in object_modes.items() if mode == MODE_MIRROR and mesh in context.objects
        for hand in target_hands
    }
    if not sources:
        return []
    trees = {}
    nodes = {}
    for path in sorted(output_vehicle_dir.glob("*")):
        if path.suffix.lower() != ".dae":
            continue
        tree = ET.parse(path)
        trees[path] = tree
        for node in tree.getroot().findall(".//c:node", NS):
            if node.get("name") in sources:
                nodes[node.get("name")] = (path, node)
    source_trees = {}
    source_faces = {}

    def authored_faces(mesh):
        if mesh not in source_faces:
            obj = context.objects[sources[mesh]]
            key = (obj.dae_source_zip or context.source_zip, obj.dae_path)
            if key not in source_trees:
                source_trees[key] = parse_dae(*key).getroot()
            root = source_trees[key]
            node = find_dae_node(root, obj.id)
            source_faces[mesh] = mesh_faces(root, node) if node is not None else []
        return source_faces[mesh]

    patches = []
    changed_trees = set()
    for path in sorted(output_vehicle_dir.rglob("*.jbeam")):
        text = path.read_text(encoding="utf-8")
        original_text = text
        for part, (body, _filename) in build_part_body_index({str(path): text}).items():
            document = parse_beamng_json(body, label=part)[part]
            rows = document.get("flexbodies", [])
            if not rows or not isinstance(rows[0], list):
                continue
            counts = {}
            for row in rows[1:]:
                if isinstance(row, list) and row:
                    counts[row[0]] = counts.get(row[0], 0) + 1
            state = {}
            occupied = {}
            renames = {}
            for row in rows[1:]:
                if isinstance(row, dict):
                    state.update(row)
                    continue
                if not isinstance(row, list) or not row or row[0] not in nodes:
                    continue
                mesh = row[0]
                if counts[mesh] != 1:
                    continue
                options = dict(state)
                for index, value in enumerate(row[1:], 1):
                    if isinstance(value, dict):
                        options.update(value)
                    elif index < len(rows[0]):
                        options[rows[0][index]] = value
                # 2026-09-08: meshs.lua/processFlexbodies creates each row and
                # applies its groups/placement separately. Only rows with the
                # same complete binding can share an authored surface.
                binding = json.dumps(options, sort_keys=True)
                seen = occupied.setdefault(binding, [])
                faces = authored_faces(mesh)
                duplicates = duplicate_uv_keys(faces, seen)
                seen.extend(faces)
                if not duplicates:
                    continue
                dae_path, node = nodes[mesh]
                root = trees[dae_path].getroot()
                library = root.find("c:library_geometries", NS)
                geometries = {g.get("id"): g for g in library}
                new_name = safe_id(f"{mesh}__unique_{part}")
                new_node = copy.deepcopy(node)
                new_node.set("id", new_name)
                new_node.set("name", new_name)
                copies = []
                for index, instance in enumerate(new_node.findall("c:instance_geometry", NS)):
                    source = geometries[instance.get("url", "").lstrip("#")]
                    geometry = copy.deepcopy(source)
                    ids = {
                        element.get("id"): f"{new_name}_{index}_{number}"
                        for number, element in enumerate(geometry.iter()) if element.get("id")
                    }
                    for element in geometry.iter():
                        for key, value in list(element.attrib.items()):
                            if key == "id" and value in ids:
                                element.set(key, ids[value])
                            elif value.startswith("#") and value[1:] in ids:
                                element.set(key, "#" + ids[value[1:]])
                    library.append(geometry)
                    copies.append(geometry)
                    instance.set("url", f"#{geometry.get('id')}")
                    instance.set("name", new_name)
                removed = filter_duplicate_faces(root, new_node, duplicates, material_sources)
                if not removed:
                    for geometry in copies:
                        library.remove(geometry)
                    continue
                if removed == len(mesh_faces(root, node)):
                    # 2026-09-08: a wholly redundant row requires removal;
                    # preserve it here instead of emitting an empty mesh.
                    for geometry in copies:
                        library.remove(geometry)
                    continue
                # 2026-09-08: zero-count primitives need not reach the importer.
                for geometry in copies:
                    mesh_element = geometry.find("c:mesh", NS)
                    for primitive in list(mesh_element):
                        if primitive.tag == _collada_q("triangles") and primitive.get("count") == "0":
                            mesh_element.remove(primitive)
                root.find("c:library_visual_scenes/c:visual_scene", NS).append(new_node)
                renames[mesh] = new_name
                changed_trees.add(dae_path)
                patches.append({"part": part, "mesh": mesh, "replacement": new_name, "removedFaces": removed})
            if renames:
                changed = _replace_all_jbeam_array_regions(
                    body, "flexbodies",
                    lambda array, names=renames: _rename_texture_correction_flexbody_array(array, names),
                )
                text = text.replace(body, changed, 1)
        if text != original_text:
            path.write_text(text, encoding="utf-8")
    for path in changed_trees:
        write_xml_tree(trees[path], path)
    return patches


def build_batch(
    context: VehicleContext,
    conversion: dict[str, object],
    *,
    write_zip: bool = True,
    install: bool = False,
    mods_folder: Path | None = None,
    progress: Callable[[str], None] | None = None,
    progress_events: Callable[[dict[str, object]], None] | None = None,
    jbeam_prepared: bool = False,
    prepared_build: dict | None = None,
    save_project_config: bool = True,
    cancel_check=None,
    commit_install=None,
) -> BuildResult:
    from beamxp.build_cancellation import cancelled_outputs

    with cancelled_outputs(context.project_dir) as owned:
        return _build_batch(
            context, conversion, write_zip=write_zip, install=install, mods_folder=mods_folder,
            progress=progress, progress_events=progress_events, jbeam_prepared=jbeam_prepared,
            prepared_build=prepared_build, save_project_config=save_project_config,
            cancel_check=cancel_check, commit_install=commit_install, owned=owned,
        )


def _build_batch(context, conversion, *, write_zip, install, mods_folder, progress, progress_events,
                 jbeam_prepared, prepared_build, save_project_config, cancel_check, commit_install, owned):
    committing = False

    def check():
        if not committing and cancel_check is not None:
            cancel_check()

    def emit_stage(
        stage: int,
        phase: str,
        message: str,
        *,
        current: int | None = None,
        total: int | None = None,
        **details: object,
    ) -> None:
        """Publish one stable build stage to text and structured listeners."""
        check()
        if progress is not None:
            progress(stage_label(stage, message))
        if progress_events is not None:
            event: dict[str, object] = {
                "event": "update",
                "stage": stage,
                "stage_total": STAGE_COUNT,
                "phase": phase,
                "message": message,
            }
            if current is not None:
                event["current"] = current
            if total is not None:
                event["total"] = total
            event.update(details)
            progress_events(event)

    def forward_texture_progress(event: dict[str, object]) -> None:
        """Place the exporter's finer-grained events inside build stage five."""
        check()
        if progress_events is None:
            return
        forwarded = {**event, "stage": 5, "stage_total": STAGE_COUNT}
        current, total = work_counts(event)
        if current is not None and total is not None:
            forwarded.update(current=current, total=total)
        progress_events(forwarded)

    from beamxp import hand_drive_core as core
    from beamxp.instance_transforms import project
    source_context, source_conversion = context, conversion
    context, conversion = project(core, context, conversion, check)
    emit_stage(1, "build_plan", "Preparing build plan...", current=0, total=1)
    variant_targets, skipped, _source_hands = _selected_variant_targets_and_source_hands(
        context, conversion
    )
    output_plans, skipped = selected_output_plans(
        context,
        conversion,
        variant_targets=variant_targets,
        target_skipped=skipped,
    )
    if not output_plans:
        raise RuntimeError("No trim outputs are selected")
    from beamxp import hand_drive_core as core
    from beamxp.prepared_build import load_inputs, prepare_inputs

    prepared_inputs = load_inputs(context, conversion, prepared_build)
    if prepared_inputs is None:
        prepared_inputs, _token = prepare_inputs(core, context, conversion, check)
        if prepared_build is not None:
            jbeam_prepared = False
    if prepared_inputs.variant_targets != variant_targets:
        raise RuntimeError("Vehicle selection changed during build preparation")
    generated_variant_targets = prepared_inputs.generated_variant_targets
    authored_groups = prepared_inputs.authored_groups
    slot_pair_plans = prepared_inputs.slot_pair_plans
    original_configs = [
        str(plan["source"])
        for plan in output_plans
        if plan["kind"] == BUILD_ORIGINAL
    ]
    no_op_originals = [
        config_name
        for config_name in original_configs
        if not plate_generator.variant_has_plate_changes(conversion, config_name, context)
    ]
    if no_op_originals:
        raise RuntimeError(
            "Plates Only output has no plate changes for: "
            + ", ".join(no_op_originals[:8])
            + ("..." if len(no_op_originals) > 8 else "")
            + ". Choose a plate design, enter a registration, or change a physical plate."
        )

    # 2026-11-09: The adopted exact-source plan supplies the same scope used
    # by background correction. Cache misses resolve and persist it once.
    object_modes = prepared_inputs.object_modes
    structural_sources = prepared_inputs.structural_sources
    node_mirror_map = prepared_inputs.node_mirror_map
    translated_prop_meshes = prepared_inputs.translated_prop_meshes
    mirrored_prop_meshes = prepared_inputs.mirrored_prop_meshes
    structural_prop_meshes = prepared_inputs.structural_prop_meshes
    translated_flexbody_meshes = prepared_inputs.translated_flexbody_meshes
    translate_magnitudes = prepared_inputs.translate_magnitudes
    texture_flip_ids = prepared_inputs.texture_flip_ids
    texture_correction_ids = prepared_inputs.texture_correction_ids
    texture_correction_targets = prepared_inputs.texture_correction_targets
    texture_correction_source_ids = prepared_inputs.texture_correction_source_ids
    shared_atlas_dependency_targets = prepared_inputs.shared_atlas_dependency_targets
    force_mirrored_dependency_ids = prepared_inputs.force_mirrored_dependency_ids
    whole_mesh_mirror_ids = prepared_inputs.whole_mesh_mirror_ids
    flexbody_meshes = prepared_inputs.flexbody_meshes
    prop_meshes = prepared_inputs.prop_meshes
    origin_repairs = prepared_inputs.origin_repairs

    transform_dae_sources = {
        (
            (source.dae_source_zip or context.source_zip),
            source.dae_path,
        )
        for mesh in object_modes
        if (source := context.objects.get(structural_sources.get(mesh, mesh)))
        is not None and source.dae_path
    }
    emit_stage(
        1,
        "build_plan",
        f"Plan ready: {len(output_plans)} config output(s), "
        f"{len(object_modes)} mesh transform(s) across "
        f"{len(transform_dae_sources)} source DAE(s), "
        f"{len(texture_correction_source_ids)} texture scope(s) queued",
        current=1,
        total=1,
        config_outputs=len(output_plans),
        mesh_transforms=len(object_modes),
        source_daes=len(transform_dae_sources),
        texture_scopes=len(texture_correction_source_ids),
    )

    output_root = context.project_dir / "unpacked_output"
    build_dir = context.project_dir / "build"
    emit_stage(2, "prepare_output", "Preparing build output...", current=0, total=1)
    clean_dir(output_root)
    owned.append(output_root)
    build_dir.mkdir(parents=True, exist_ok=True)
    output_vehicle_dir = output_root / context.vehicle_path
    emit_stage(2, "prepare_output", "Build output prepared", current=1, total=1)

    baked_shared_specs: list[BakedMeshSpec] = []
    generated_configs: list[str] = []
    generated_daes: list[Path] = []
    texture_correction_report: dict[str, object] = {
        "enabled": False,
        "requestedMeshes": sorted(texture_correction_ids),
        "jobs": [],
        "missing": [],
        "failures": [],
    }
    runtime_screen_patch: dict[str, object] = {
        "enabled": False,
        "materials": [],
        "jbeamFiles": [],
        "colladaRetargets": [],
    }
    exhaust_generated_daes = []
    if variant_targets:
        from beamxp.prepared_generation import load_generation, materialize_generation, prepare_generation

        finished_generation = load_generation(context, conversion, prepared_inputs)
        if finished_generation is None and jbeam_fixes_enabled(conversion) and not jbeam_prepared:
            from beamxp.jbeam_preparation import prepare_jbeam_revision

            # 2026-11-09: An exact finished generation already contains the
            # validated physical edits. Cold headless builds still prepare
            # those edits using the app's parallel workers before generation.
            prepare_jbeam_revision(
                core, context, conversion, inputs=prepared_inputs, retain_results=False,
                cancel_check=check,
                progress=lambda event: emit_stage(3, "prepare_jbeam", event["message"],
                                                   current=event["current"], total=event["total"]),
            )
        emit_stage(
            3,
            "write_generated_configs",
            f"Writing generated JBeam and config files for {len(variant_targets)} variant(s)...",
            current=0,
            total=len(variant_targets),
        )
        if finished_generation is None:
            finished_generation = prepare_generation(
                core, context, conversion, prepared_inputs,
                check=check,
                progress=lambda event: emit_stage(3, "write_generated_configs", event["message"],
                                                   current=event["current"], total=event["total"]),
            )
        generated_configs.extend(materialize_generation(
            finished_generation, output_vehicle_dir, baked_shared_specs, exhaust_generated_daes,
        ))
        from beamxp.trigger_labels import write_runtime as write_trigger_label_runtime
        write_trigger_label_runtime(output_root, output_vehicle_dir)
        emit_stage(
            3,
            "write_generated_configs",
            "Generated JBeam and config files written",
            current=len(variant_targets),
            total=len(variant_targets),
        )
    else:
        emit_stage(3, "write_generated_configs", "Generated JBeam/config work skipped", current=1, total=1)
    if generated_variant_targets and object_modes:
        dae_total = max(len(transform_dae_sources), 1)
        emit_stage(
            4,
            "generate_daes",
            f"Generating transformed vehicle meshes across {len(transform_dae_sources)} DAE(s)...",
            current=0,
            total=dae_total,
        )
        generated_daes = generate_daes(
            context,
            output_root,
            output_vehicle_dir,
            object_modes,
            structural_sources,
            set(generated_variant_targets.values()),
            translate_magnitudes,
            translated_prop_meshes,
            translated_flexbody_meshes,
            context.jbeam_positioned_flexbodies,
            baked_shared_specs,
            texture_flip_ids,
            origin_repairs=origin_repairs,
            progress=lambda current, total, dae: emit_stage(
                4,
                "generate_daes",
                f"Generating transformed DAE {current + 1}/{total}: {Path(dae).name}",
                current=current,
                total=total,
                dae=dae,
            ),
        )
        emit_stage(4, "generate_daes", "Transformed vehicle meshes generated", current=dae_total, total=dae_total)
    else:
        emit_stage(4, "generate_daes", "Transformed DAE work skipped", current=1, total=1)
    generated_daes.extend(path for path in exhaust_generated_daes if path not in generated_daes)
    if generated_variant_targets and texture_correction_ids:
        emit_stage(
            5,
            "texture_correction",
            f"Preparing texture correction for {len(texture_correction_ids)} mesh(es)...",
            texture_scopes=len(texture_correction_source_ids),
        )
        from beamxp import hand_drive_core as core
        from beamxp.steering_columns import references_for_configs
        artifact_root = build_dir / "texture_correction"
        if not artifact_root.exists():
            owned.append(artifact_root)
        texture_correction_report = export_texture_correction_artifacts(
            context,
            artifact_root,
            texture_correction_source_ids,
            progress=lambda message: emit_stage(5, "texture_correction", message),
            progress_events=forward_texture_progress,
            shared_atlas_dependency_targets=shared_atlas_dependency_targets,
            force_mirrored_dependency_ids=force_mirrored_dependency_ids,
            whole_mesh_mirror_ids=whole_mesh_mirror_ids,
            bc7_quality=texture_quality_setting(conversion),
            # A mesh whose display island the geometry pass already mirrors
            # must not have that material's atlas mirrored under it as well.
            uv_flipped_materials=display_texture_flip_scope(context),
            steering_columns=references_for_configs(core, context, conversion, generated_variant_targets),
            check=check,
        )
        auto_included = texture_correction_report.get("autoIncludedTargets", {})
        if isinstance(auto_included, dict):
            for source_mesh, targets in auto_included.items():
                if not isinstance(targets, list):
                    continue
                texture_correction_targets.setdefault(str(source_mesh), set()).update(
                    str(target) for target in targets
                )
        emit_stage(5, "texture_correction", "Texture correction complete", current=1, total=1)
        texture_jobs = texture_correction_report.get("jobs", [])
        job_count = len(texture_jobs) if isinstance(texture_jobs, list) else 0
        emit_stage(
            6,
            "integrate_texture_correction",
            f"Integrating {job_count} texture-correction export(s)...",
            current=0,
            total=1,
        )
        texture_correction_report["integration"] = integrate_texture_correction_artifacts(
            context,
            output_root,
            output_vehicle_dir,
            texture_correction_report,
            set(generated_variant_targets.values()),
            texture_correction_targets=texture_correction_targets,
            structural_sources=structural_sources,
            prop_meshes=prop_meshes,
            flexbody_meshes=flexbody_meshes,
            baked_mesh_copies=baked_mesh_copies_by_target(baked_shared_specs),
            baked_flexbody_copies=baked_flexbody_copy_placements(
                baked_shared_specs, translate_magnitudes
            ),
        )
        texture_correction_report["pruned"] = prune_unused_texture_correction_assets(
            output_root, output_vehicle_dir
        )
        emit_stage(6, "integrate_texture_correction", "Texture-corrected artifacts integrated", current=1, total=1)
        report_path = texture_correction_report.get("reportPath")
        if isinstance(report_path, str) and report_path:
            Path(report_path).write_text(
                json.dumps(texture_correction_report, indent=2) + "\n",
                encoding="utf-8",
            )
    else:
        emit_stage(5, "texture_correction", "Texture correction skipped; no reflected texture meshes", current=1, total=1)
        emit_stage(6, "integrate_texture_correction", "Texture-artifact integration skipped", current=1, total=1)
    if generated_variant_targets and object_modes:
        # After correction, not before: correction rebuilds a switched trigger's
        # row from the donor's jbeam, so a runtime rebind applied first is
        # handed straight back to the donor's material.
        integration = texture_correction_report.get("integration")
        generated_switch_forks = (
            integration.get("switchBaseForks", [])
            if isinstance(integration, dict)
            else []
        )
        runtime_screen_patch = isolate_converted_runtime_screens(
            context,
            output_vehicle_dir,
            texture_flip_ids,
            set(generated_variant_targets.values()),
            reflected_geometry=any(
                mode in {MODE_MIRROR, MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}
                for mode in object_modes.values()
            ),
            generated_switch_forks=(
                generated_switch_forks
                if isinstance(generated_switch_forks, list)
                else []
            ),
            rigid_only_materials=(
                integration.get("rigidOnlyPieceMaterials", [])
                if isinstance(integration, dict)
                else []
            ),
            generated_mesh_renames=(
                integration.get("renamedMeshes", {})
                if isinstance(integration, dict)
                else {}
            ),
        )
    texture_correction_report["runtimeScreens"] = runtime_screen_patch
    texture_correction_report["duplicateSurfaces"] = deduplicate_generated_flexbodies(
        context, output_vehicle_dir, object_modes, set(generated_variant_targets.values()),
        texture_correction_report.get("integration", {}).get("materialSources", {}),
    )
    emit_stage(
        7,
        "write_original_configs",
        f"Writing {len(original_configs)} original-layout config output(s)...",
        current=0,
        total=2,
    )
    generated_configs.extend(write_original_plate_configs(
        source_context,
        output_vehicle_dir,
        source_conversion,
        original_configs,
    ))
    generated_configs.sort()
    write_mod_info(
        output_root,
        context,
        output_vehicle_dir,
        generated_configs,
        output_config_sources(context, conversion),
    )
    emit_stage(7, "write_original_configs", "Original-layout configs written", current=1, total=2)
    # Licence plates are generated as a separate pass over the written output
    # so plate logic stays fully decoupled from the handedness transforms.
    try:
        emit_stage(
            7,
            "apply_plates",
            f"Applying licence plate settings to {len(output_plans)} config output(s)...",
            current=1,
            total=2,
        )
        plate_summary = plate_generator.apply_to_build(
            context,
            conversion,
            output_root,
            output_vehicle_dir,
            output_plans,
        )
    except plate_generator.PlateError as exc:
        raise RuntimeError(str(exc)) from exc
    emit_stage(7, "apply_plates", "Licence plate settings applied", current=2, total=2)
    from beamxp.rear_window_sticker import apply_to_build as apply_stickers

    sticker_summary = apply_stickers(context, conversion, output_vehicle_dir, output_plans)
    if sticker_summary["enabled"]:
        emit_stage(7, "rear_window_sticker",
                   f"Rear-window stickers: {len(sticker_summary['placed'])} placed, "
                   f"{len(sticker_summary['skipped'])} skipped")
        for item in sticker_summary["skipped"]:
            emit_stage(7, "rear_window_sticker", f"Sticker skipped for {item['config']}: {item['reason']}")
        generated_daes.extend(sorted(output_vehicle_dir.glob("beamxp_*_imported_by_*.dae")))
    embedded_dir = output_root / "handedness_conversion"
    embedded_dir.mkdir(parents=True, exist_ok=True)
    delta = conversion.setdefault("delta", {})
    if isinstance(delta, dict):
        delta["steeringRefs"] = selected_steering_refs(conversion)
    # 2026-11-21: Keep the full build snapshot locally for the report UI.
    # Packaging publishes only the portable recipe, without analysis traces.
    embedded = {
        key: copy.deepcopy(value)
        for key, value in conversion.items()
        if key not in {"parts", "variants", "plate"}
    }
    embedded["configFormat"] = CONVERSION_FORMAT
    embedded["source"] = source_summary(context)
    embedded["parts"] = sparse_part_settings(source_context, source_conversion)
    embedded["variants"] = sparse_variant_settings(context, conversion)
    embedded["plates"] = plate_document(conversion)
    embedded["builtAt"] = datetime.now(UTC).isoformat(timespec="seconds")
    embedded["build"] = {
        "generatedConfigs": generated_configs,
        "outputs": output_plans,
        "targetHands": variant_targets,
        "generatedTargetHands": generated_variant_targets,
        "authoredHandDriveGroups": authored_groups,
        "slotPairPlans": slot_pair_plans,
        "deltaMagnitude": delta_magnitude(context, conversion),
        "translateMagnitudes": translate_magnitudes,
        "mirroredPropMeshes": sorted(mirrored_prop_meshes),
        "textureFlipMeshes": sorted(texture_flip_ids),
        "textureCorrectionMeshes": sorted(texture_correction_ids),
        "textureCorrection": texture_correction_report,
        "structuralMirrorSources": structural_sources,
        "structuralPropMeshes": sorted(structural_prop_meshes),
        "bakedSharedMeshCount": len(baked_shared_specs),
        "propOriginRepairs": {mesh: list(pivot) for mesh, pivot in origin_repairs.items()},
        "cameraNodeMirrorCount": len(node_mirror_map),
        "plates": plate_summary,
        "rearWindowSticker": sticker_summary,
    }
    embedded = map_asset_paths(
        embedded,
        lambda value: shareable_path(value, context.project_dir),
    )
    write_text_file(embedded_dir / "conversion.json", json.dumps(embedded, indent=2), encoding="utf-8")

    package_zip = None
    installed_zip = None
    installed_plates_zip = None
    if write_zip:
        package_steps = 2 if install else 1
        emit_stage(8, "package", "Packaging XP conversion zip...", current=0, total=package_steps)
        package_name = package_name_for_context(context)
        package_zip = build_dir / package_name
        if install:
            package_zip = build_dir / f"{package_name}.installing"
        package_sources = dict.fromkeys([
            *common_zip_candidates(context.source_zip),
            *(obj.dae_source_zip for obj in context.objects.values() if obj.dae_source_zip),
        ])
        make_zip(output_root, package_zip, cancel_check=check, asset_archives=package_sources)
        if install:
            owned.append(package_zip)
        emit_stage(8, "package", "XP conversion zip packaged", current=1, total=package_steps)
    if install:
        if package_zip is None:
            raise RuntimeError("Install requires zip build")
        if mods_folder is None:
            raise RuntimeError("Install requested without a mods folder")
        mods_folder.mkdir(parents=True, exist_ok=True)
        # Refresh the universal plates mod alongside the vehicle so every
        # library design stays selectable on any vehicle, not just the sets
        # bound to this build. A broken library set must not fail the build.
        try:
            plates_mod = plate_generator.export_all_plate_sets()
        except plate_generator.PlateError as exc:
            plate_summary.setdefault("warnings", []).append(f"plates library mod not refreshed: {exc}")
            plates_mod = None
        check()
        emit_stage(8, "install", "Installing XP conversion zip...", current=1, total=2)
        # 2026-11-14: Finish cancellable preparation before the first installed
        # file changes. Once publication starts, report its actual outcome.
        if commit_install is not None:
            commit_install()
        check()
        committing = True
        installed_zip = mods_folder / package_name_for_context(context)
        _atomic_move_file(package_zip, installed_zip)
        package_zip = installed_zip
        if plates_mod is not None:
            plates_zip = Path(plates_mod["zip"])
            installed_plates_zip = mods_folder / plates_zip.name
            if _copy_file_if_changed(plates_zip, installed_plates_zip):
                plate_summary["libraryModInstalled"] = True
            else:
                plate_summary["libraryModInstalled"] = False
            plate_summary["libraryModDesigns"] = plates_mod["designs"]
        emit_stage(8, "install", "XP conversion installed", current=2, total=2)
    elif not write_zip:
        emit_stage(8, "package", "Packaging skipped for this build", current=1, total=1)

    structure_concerns: dict[str, object] = {}
    structure_report = output_vehicle_dir / "jbeam" / "structure_fixes.report.json"
    if jbeam_fixes_enabled(conversion) and structure_report.is_file():
        from beamxp.jbeam_structure_report import write_structure_concerns

        structure_concerns = write_structure_concerns(
            structure_report,
            context.project_dir,
            vehicle=context.vehicle_id,
            tolerance_percent=normalized_symmetry_tolerance_percent(conversion.get("structureSymmetryTolerancePercent")),
        )
    # 2026-11-14: The UI autosaves its live recipe through one ordered queue.
    # A completed build must not overwrite newer edits with its launch snapshot.
    # Headless callers retain the existing save-on-build behaviour by default.
    if save_project_config:
        save_conversion(source_context, source_conversion)
    emit_stage(8, "complete", "Build complete.", current=1, total=1)
    return BuildResult(
        unpacked_dir=output_root,
        package_zip=package_zip,
        installed_zip=installed_zip,
        generated_configs=generated_configs,
        generated_daes=generated_daes,
        skipped_variants=skipped,
        plate_summary=plate_summary,
        installed_plates_zip=installed_plates_zip,
        texture_correction=texture_correction_report,
        structure_concerns=structure_concerns,
    )

__all__ = ['generated_mesh_scope', 'relocation_meshes', 'MOD_AUTHOR', 'MOD_VERSION', 'package_stem_for_context', 'package_name_for_context', 'mod_id_for_context', 'showcase_preview_for_build', 'mod_description_bbcode', 'write_mod_info', 'selected_variant_targets_and_source_hands', 'selected_variant_targets', 'selected_output_plans', 'split_authored_hand_drive_targets', 'texture_correction_asset_archives', 'export_texture_correction_artifacts', 'prune_unused_texture_correction_assets', 'baked_mesh_copies_by_target', 'baked_flexbody_copy_placements', 'integrate_texture_correction_artifacts', 'build_batch']
