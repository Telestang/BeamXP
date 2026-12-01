"""2026-12-01: Reuse completed source recommendations across project opens."""
from pathlib import Path

from beamxp.core.cache import CONTEXT_CACHE_VERSION
from beamxp.core.files import common_zip_candidates
from beamxp.core.shape_source import RECOVERY_VERSION
from beamxp.optional_preview_cache import record_key

from .recommendation_archives import archive_stamp


def recommendation_source_key(context):
    project = getattr(context, "project_dir", None)
    source = getattr(context, "source_zip", None)
    if (not isinstance(project, Path) or not isinstance(source, Path) or not source.is_file()
            or getattr(context, "_recommendation_fitment_source", False)):
        return None
    # 2026-12-01: The loaded context is derived from the vehicle and shared
    # archives. Include separately referenced mesh archives and the selector's
    # full variant inventory because optional discovery considers every trim.
    paths = set(common_zip_candidates(source))
    paths.update(Path(other) for obj in context.objects.values() if (other := getattr(obj, "dae_source_zip", None)))
    stamps = [archive_stamp(path.resolve()) for path in sorted(paths)]
    if any(stamp[1] is None for stamp in stamps):
        return None
    return record_key(CONTEXT_CACHE_VERSION, RECOVERY_VERSION, context.vehicle_id, context.vehicle_path,
                      sorted((name, variant.pc_path) for name, variant in context.variants.items()), stamps)
