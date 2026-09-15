"""2026-09-14: Profile real load callbacks/workers in an isolated, hidden Tk app.

Includes tables, handedness detection and mesh-scene preparation/upload. Hidden
windows do not measure visible frame presentation. cProfile adds overhead; use
without --profile for wall-clock measurements. No export/install is performed.
"""
from __future__ import annotations

import argparse
import cProfile
import functools
import inspect
import json
import os
import pstats
import sys
import threading
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("vehicle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # 2026-09-14: Every run starts a fresh project outside the user's AppData.
    os.environ["BEAMXP_DATA_DIR"] = str(output / "app-data")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from beamxp.hand_drive_ui import vehicle_workflow
    from beamxp.hand_drive_ui.app import HandDriveToolApp
    from beamxp.hand_drive_ui.shared import core

    spans, errors = [], []
    local = threading.local()
    started = time.perf_counter()

    def instrument(function, label):
        @functools.wraps(function)
        def wrapped(*a, **kw):
            begin = time.perf_counter()
            outer = not getattr(local, "depth", 0)
            local.depth = getattr(local, "depth", 0) + 1
            profile = cProfile.Profile() if args.profile and outer else None
            if profile:
                profile.enable()
            try:
                return function(*a, **kw)
            finally:
                if profile:
                    profile.disable()
                local.depth -= 1
                span = {"label": label, "start": begin-started, "seconds": time.perf_counter()-begin,
                            "thread": threading.current_thread().name, "depth": local.depth}
                spans.append(span)
                if label == "_start_mesh_scene" and a[0].mesh_scene_hash:
                    span["scene_snapshot"] = json.loads(a[0].mesh_scene_hash)
                if profile:
                    filename = f"{len(spans):03d}-{label}.prof"
                    profile.dump_stats(str(output / filename))
                    stats = pstats.Stats(profile)
                    span["profile"] = filename
                    span["top_cumulative"] = [{"file": k[0], "line": k[1], "function": k[2],
                        "calls": v[1], "own_seconds": v[2], "cumulative_seconds": v[3]}
                        for k, v in sorted(stats.stats.items(), key=lambda kv: kv[1][3], reverse=True)[:60]]
                print(f"{span['start']:.2f}s {label}: {span['seconds']:.3f}s", flush=True)
        return wrapped

    methods = (
        "_load_source_zip", "_vehicle_load_worker", "_handle_vehicle_load_success",
        "_resolve_part_ids_worker", "_collect_trigger_boxes", "_apply_recommendations",
        "_replace_viewer", "_refresh_all", "_refresh_variants", "_refresh_parts",
        "_refresh_slots", "_refresh_triggers", "_refresh_viewer",
        "_build_part_table_snapshot_worker", "_handle_part_table_success",
        "_handle_parts_success", "_variant_detection_worker", "_handle_variant_hands_done",
        "_start_mesh_scene", "_mesh_scene_worker", "_handle_mesh_scene_done",
        "_prepare_trigger_data", "_handle_trigger_data_done",
    )
    for name in methods:
        descriptor = inspect.getattr_static(HandDriveToolApp, name)
        if isinstance(descriptor, (staticmethod, classmethod)):
            wrapped = type(descriptor)(instrument(descriptor.__func__, name))
        else:
            wrapped = instrument(descriptor, name)
        setattr(HandDriveToolApp, name, wrapped)
    for name in ("load_vehicle_context", "load_or_create_conversion", "full_vehicle_preview_payload"):
        setattr(core, name, instrument(getattr(core, name), name))
    vehicle_workflow.build_mode_recommendations = instrument(
        vehicle_workflow.build_mode_recommendations, "build_mode_recommendations")

    # 2026-09-14: Inventory/startup prompts are outside vehicle loading. Keep
    # actual widget creation and completion handlers, but never show a window.
    HandDriveToolApp._maximize_on_start = lambda self: None
    HandDriveToolApp._start_inventory_scan = lambda self: None
    HandDriveToolApp._maybe_prompt_for_folders = lambda self: None
    HandDriveToolApp._show_error = lambda self, *a, **kw: errors.append(str(a))
    app = HandDriveToolApp()
    app.withdraw()
    app.report_callback_exception = lambda *a: errors.append(str(a))
    started = time.perf_counter()
    app._load_source_zip(args.source.resolve(), args.vehicle)
    flags = ("model_load_busy", "part_refresh_running", "part_refresh_pending",
             "part_table_running", "part_table_pending", "variant_detection_running",
             "variant_detection_pending", "mesh_scene_running", "mesh_scene_pending", "trigger_data_running")
    quiet_since = None
    try:
        while time.perf_counter() - started < args.timeout:
            app.update()
            if errors:
                raise RuntimeError(errors)
            busy = any(getattr(app, name, False) for name in flags)
            scheduled = any(getattr(app, name, None) for name in ("part_refresh_after_id", "mesh_scene_after"))
            ready = app.context is not None and not busy and not scheduled and app.worker_queue.empty()
            if ready:
                quiet_since = quiet_since or time.perf_counter()
                if time.perf_counter() - quiet_since > 2:
                    break
            else:
                quiet_since = None
            time.sleep(.01)
        else:
            raise TimeoutError({name: getattr(app, name, None) for name in flags})
    finally:
        report = {"vehicle": args.vehicle, "source": str(args.source), "profiled": args.profile,
                      "ready_seconds": None if quiet_since is None else quiet_since-started,
                      "elapsed_seconds": time.perf_counter()-started, "errors": errors,
                      "gpu_preview": app.viewer_supports_scene, "scene_prepared": bool(app.mesh_scene_hash),
                      "status": app.status_var.get(), "spans": spans}
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        app._on_close()
    print(json.dumps({k: v for k, v in report.items() if k != "spans"}), flush=True)


if __name__ == "__main__":
    main()
