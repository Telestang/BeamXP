"""2026-11-09: Finished generation artifacts shared by preparation and Build."""

import hashlib
import os
import pickle
import shutil
import tempfile
from pathlib import Path

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.models import BakedMeshSpec
from beamxp.jbeam_preparation import _atomic_write
from beamxp.plates.settings import without_plate_artwork
from beamxp.prepared_build import identity, revision_key

# 2026-11-09: Bump when generation, sharing or its report/output formats change.
# 2026-11-15: Rebuild cached JBeam with valid carried-seat slot option cells.
# 2026-11-15: Explicit trigger transforms also apply to existing left/right pairs.
# 2026-11-15: Reflected trigger rows opt into handed display labels.
# 2026-11-17: Republish reports with final visual-support evidence.
# 2026-11-18: Persist Follow attachments for final mesh corrections.
# 2026-11-28: Resolve absent saved trigger hosts against the fitted trim.
VERSION = 25  # 2026-11-29: Follow fitted node-frame surfaces intersecting the interaction volume.
_CONFIG_MAPS = {"variant_targets", "generated_variant_targets", "authored_groups", "slot_pair_plans"}


def _versions():
    from beamxp import jbeam_preparation, prepared_support

    return VERSION, jbeam_preparation.VERSION, prepared_support.VERSION


def generation_key(context, conversion, inputs):
    return identity((_versions(),
                     revision_key(context, conversion), vars(inputs)))


def _read(directory, key):
    path = directory / f"{key}.pickle"
    try:
        data = path.read_bytes()
        if hashlib.sha256(data[32:]).digest() != data[:32]:
            return None
        saved_key, record = pickle.loads(data[32:])
        if saved_key == key and isinstance(record, dict):
            os.utime(path, None)
            return record
    except (OSError, ValueError, TypeError, AttributeError, EOFError, pickle.UnpicklingError):
        pass
    return None


def _write(directory, key, record):
    data = pickle.dumps((key, record), protocol=5)
    _atomic_write(directory / f"{key}.pickle", hashlib.sha256(data).digest() + data)


def _prune(directory, keep, limit, budget):
    entries = []
    for path in directory.glob("*.pickle"):
        if len(path.stem) != 64 or any(c not in "0123456789abcdef" for c in path.stem):
            continue
        try:
            stat = path.stat()
            entries.append((stat.st_mtime_ns, path, stat.st_size))
        except OSError:
            pass
    total, count = sum(row[2] for row in entries), len(entries)
    for _date, path, size in sorted(entries):
        if count <= limit and total <= budget:
            break
        if path.stem == keep:
            continue
        try:
            path.unlink()
            total -= size
            count -= 1
        except OSError:
            pass


def _files(directory):
    return {path.relative_to(directory).as_posix(): path.read_bytes()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def _paths(files, output):
    if not isinstance(files, dict):
        raise TypeError("Invalid generated-file manifest")
    paths = []
    for relative, data in files.items():
        if not isinstance(relative, str) or not isinstance(data, bytes) or Path(relative).is_absolute():
            raise ValueError("Invalid generated-file entry")
        path = output / relative
        path.resolve().relative_to(output.resolve())
        if path == output:
            raise ValueError("Invalid generated-file path")
        paths.append((path, data))
    return paths


def _restore_files(files, output, check):
    paths = _paths(files, output)
    for path, data in paths:
        check()
        _atomic_write(path, data)


def _state_snapshot(state, output):
    result = dict(state)
    result["exhaust_generated_daes"] = [path.relative_to(output).as_posix()
                                         for path in state["exhaust_generated_daes"]]
    return result


class ConfigurationCheckpoints:
    """2026-11-09: Preserve prefix dependencies of cross-config shared parts."""

    def __init__(self, context, conversion, inputs, output, check, validate, progress):
        self.directory = context.project_dir / "prepared" / "generated_configs"
        self.output, self.check, self.validate, self.progress = output, check, validate, progress
        self.variants = without_plate_artwork(conversion).get("variants", {})
        self.inputs = inputs
        common = {key: value for key, value in vars(inputs).items() if key not in _CONFIG_MAPS}
        self.common_key = identity((_versions(), revision_key(context, {**conversion, "variants": {}}), common))
        self.reused = self.computed = 0

    def configurations(self, targets, state):
        parent = identity(_state_snapshot(state, self.output))
        total = len(targets)
        for index, (config, hand) in enumerate(sorted(targets.items())):
            self.check()
            self._progress(index, total, config)
            key = identity((self.common_key, parent, config, hand,
                            self.variants.get(config),
                            {name: getattr(self.inputs, name).get(config) for name in sorted(_CONFIG_MAPS)}))
            # 2026-11-09: The caller holds the project workspace lock across
            # generation; no lock is suspended inside this generator's yield.
            record = _read(self.directory, key)
            if record is not None:
                try:
                    saved = record["state"]
                    if saved.keys() != state.keys():
                        raise ValueError("Incomplete configuration checkpoint")
                    for name, value in state.items():
                        if not isinstance(saved[name], type(value)):
                            raise TypeError("Invalid configuration checkpoint")
                    _paths(record["files"], self.output)
                    for relative in saved["exhaust_generated_daes"]:
                        if relative not in record["files"]:
                            raise ValueError("Missing generated exhaust geometry")
                except (KeyError, TypeError, ValueError, AttributeError):
                    record = None
            if record is not None:
                _restore_files(record["files"], self.output, self.check)
                saved = {**record["state"], "exhaust_generated_daes":
                         [self.output / name for name in record["state"]["exhaust_generated_daes"]]}
                for name, value in state.items():
                    if isinstance(value, list):
                        value[:] = saved[name]
                    else:
                        value.clear()
                        value.update(saved[name])
                self.reused += 1
            else:
                # 2026-11-09: An exception/cancellation in the caller exits
                # the generator at yield, without publishing a checkpoint.
                yield config, hand
                self.check()
                self.validate()
                _write(self.directory, key, {"state": _state_snapshot(state, self.output),
                                              "files": _files(self.output)})
                self.computed += 1
            parent = key
            self._progress(index + 1, total, config)
            _prune(self.directory, key, 256, 512 * 1024**2)

    def _progress(self, current, total, config):
        if self.progress:
            self.progress({"phase": "prepare_generated", "current": current, "total": total,
                           "message": f"Preparing generated configurations {current}/{total}: {config}"})


def _completed(record, output):
    try:
        if not isinstance(record["key"], str) or len(record["key"]) != 64:
            return False
        _paths(record["files"], output)
        if not isinstance(record["configs"], list) or not all(isinstance(name, str) for name in record["configs"]):
            return False
        if (not isinstance(record["baked_specs"], list)
                or not all(isinstance(spec, BakedMeshSpec) for spec in record["baked_specs"])
                or not isinstance(record["exhaust"], list)):
            return False
        return (all(name in record["files"] for name in record["exhaust"])
                and all(f"{name}.pc" in record["files"] and f"info_{name}.json" in record["files"]
                        for name in record["configs"]))
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def load_generation(context, conversion, inputs):
    key = generation_key(context, conversion, inputs)
    record = _read(context.project_dir / "prepared" / "generation", key)
    return record if record is not None and _completed(record, context.project_dir / "unpacked_output") else None


def prepare_generation(core, context, conversion, inputs, *, check=lambda: None, progress=None):
    from beamxp.instance_transforms import project
    context, conversion = project(core, context, conversion, check)
    check()
    key = generation_key(context, conversion, inputs)
    directory = context.project_dir / "prepared" / "generation"

    def validate():
        check()
        if generation_key(context, conversion, inputs) != key:
            raise RuntimeError("Vehicle inputs changed during generated-output preparation")

    with preparation_lock(directory, key, check):
        record = _read(directory, key)
        if record is not None and _completed(record, context.project_dir / "unpacked_output"):
            check()
            return record
        # 2026-11-09: One short, project-owned workspace avoids Windows path
        # limits and is reclaimed after cancellation or a killed predecessor.
        root = (Path(tempfile.gettempdir()) / "bxg").resolve()
        output = root / identity(str(context.project_dir.resolve()))[:20]

        def clear_workspace():
            if output.is_symlink() or output.resolve().parent != root:
                raise ValueError("Invalid generation workspace")
            if output.exists():
                shutil.rmtree(output)

        with preparation_lock(directory, "workspace", check):
            clear_workspace()
            output.mkdir(parents=True)
            try:
                checkpoints = ConfigurationCheckpoints(context, conversion, inputs, output, check, validate, progress)
                baked, exhaust = [], []
                configs = core.write_generated_jbeam_and_configs(
                    context, output, conversion, inputs.object_modes, inputs.structural_sources,
                    inputs.node_mirror_map, inputs.variant_targets, inputs.translate_magnitudes,
                    inputs.translated_prop_meshes, inputs.translated_flexbody_meshes, inputs.mirrored_prop_meshes,
                    inputs.mirror_position_prop_meshes, inputs.mirror_position_flexbody_meshes,
                    inputs.structural_prop_meshes, baked, inputs.authored_groups, inputs.slot_pair_plans,
                    exhaust_generated_daes=exhaust, generation_cache=checkpoints, check=check)
                validate()
                record = {"key": key, "configs": configs, "baked_specs": baked,
                          "exhaust": [path.relative_to(output).as_posix() for path in exhaust],
                          "files": _files(output),
                          "checkpoints": {"reused": checkpoints.reused, "computed": checkpoints.computed}}
                if not _completed(record, output):
                    raise ValueError("Generated-output preparation is incomplete")
                _write(directory, key, record)
            finally:
                clear_workspace()
    _prune(directory, key, 16, 256 * 1024**2)
    return record


def materialize_generation(record, output, baked, exhaust, *, check=lambda: None):
    if not _completed(record, output):
        raise ValueError("Incomplete generated-output preparation")
    _restore_files(record["files"], output, check)
    # 2026-11-09: Sharing prunes this list during generation. Build receives
    # exactly that finalized list, never aliases to the retained cache record.
    baked.extend(pickle.loads(pickle.dumps(record["baked_specs"], protocol=5)))
    exhaust.extend(output / name for name in record["exhaust"])
    return list(record["configs"])
