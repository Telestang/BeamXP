"""2026-11-12: Export private DAE jobs concurrently, publish in caller order."""

import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import Lock

from beamxp.core.cache_management import texture_worker_directory
from beamxp.texture_workers import texture_executor
from mesh_segmentation_transform.preview_image_cache import preview_image_cache

_SOURCE = None


def _initialise(snapshot, images):
    global _SOURCE
    with Path(snapshot).open("rb") as stream:
        loaded, sweeps = pickle.load(stream)
    _SOURCE = loaded, sweeps, images


def _export(index, part, path, colours, aliases):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    loaded, sweeps, images = _SOURCE
    started = time.perf_counter()
    with preview_image_cache(images):
        info = rhd.export_transformed_part_dae(loaded, sweeps[part.key], path,
                                               blender_base_colours=colours or None,
                                               runtime_display_uv_flip_materials=aliases)
    return info, time.perf_counter() - started


def _rebase(value, old, new):
    if isinstance(value, str):
        return value.replace(str(old), str(new)).replace(old.as_posix(), new.as_posix())
    if isinstance(value, Path):
        return Path(_rebase(str(value), old, new))
    if isinstance(value, dict):
        return {key: _rebase(item, old, new) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_rebase(item, old, new) for item in value)
    return value


def export_daes(archive, loaded, parts, config, sweeps, output, colours, aliases, log, progress, *, scoped_colours=None):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    workers = rhd.texture_correction_worker_count(config, len(parts))
    jobs, results, used, completed = [], {}, set(), set()
    lock = Lock()

    def report(index, future=None, *, error=None):
        if future is not None and (future.cancelled() or future.exception() is not None):
            return
        with lock:
            if index in completed:
                return
            completed.add(index)
            message = (f"Skipped {parts[index].label}: {error}" if error is not None else
                       f"Exported transformed DAE for {len(completed)}/{len(parts)} parts")
            rhd.emit_progress(progress, "end", "export_part_dae", message,
                              current=len(completed), total=len(parts), part_index=len(completed),
                              part_total=len(parts), failed=error is not None)

    rhd.emit_progress(progress, "begin", "export_part_dae", "Exporting transformed DAEs",
                      current=0, total=len(parts), part_index=0, part_total=len(parts))
    for index, part in enumerate(parts):
        sweeps[part.key] = rhd.sweep_part(loaded, part, config, sweeps)
        target = rhd._unique_output_path(output, part.node_name or part.label, "_rhd.dae", used)
        try:
            selected = {**colours, **scoped_colours.get(part.key, {})} if scoped_colours else colours
            images = rhd._part_preview_base_colours(archive, loaded, part, selected)
        except Exception as exc:
            results[index] = target, None, exc, 0.
            report(index, error=exc)
        else:
            jobs.append((index, part, target, images))

    with texture_worker_directory() as temporary:
        root = Path(temporary)
        retries = []
        if workers > 1 and jobs:
            snapshot = root / "source.pickle"
            with snapshot.open("wb") as stream:
                pickle.dump((loaded, dict(sweeps)), stream, protocol=5)
            with texture_executor(ProcessPoolExecutor, temporary_directory=temporary,
                                  max_workers=workers, initializer=_initialise,
                                  initargs=(snapshot, root / "images")) as pool:
                futures = []
                for index, part, target, images in jobs:
                    local = root / str(index) / target.name
                    future = pool.submit(_export, index, part, local, images, aliases)
                    future.add_done_callback(partial(report, index))
                    futures.append((index, part, target, images, local, future))
                for index, part, target, images, local, future in futures:
                    try:
                        info, seconds = future.result()
                    except Exception as exc:
                        log(f"  ! DAE worker failed for {part.label}: {exc}; retrying in process")
                        retries.append((index, part, target, images))
                        continue
                    results[index] = local, info, None, seconds
        else:
            retries = jobs
        with preview_image_cache(root / "images"):
            for index, part, target, images in retries:
                if workers > 1:
                    target = root / str(index) / target.name
                started = time.perf_counter()
                try:
                    info = rhd.export_transformed_part_dae(loaded, sweeps[part.key], target,
                                                           blender_base_colours=images or None,
                                                           runtime_display_uv_flip_materials=aliases)
                except Exception as exc:
                    results[index] = target, None, exc, time.perf_counter() - started
                else:
                    results[index] = target, info, None, time.perf_counter() - started
                report(index, error=results[index][2])
        if workers > 1:
            published = {}
            for index, part, target, _images in jobs:
                local, info, error, seconds = results[index]
                if error is None:
                    # 2026-11-12: Publish successes and retries in caller order,
                    # including serial last-writer rules for shared basenames.
                    for source in sorted(local.parent.iterdir()):
                        digest = sha256(source.read_bytes()).digest()
                        if published.get(source.name) != digest:
                            shutil.copy2(source, output / source.name)
                            published[source.name] = digest
                    info = _rebase(info, local.parent, output)
                results[index] = target, info, error, seconds
    return results
