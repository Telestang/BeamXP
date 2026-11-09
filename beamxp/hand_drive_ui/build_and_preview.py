from __future__ import annotations

import time

from .shared import *

# Steps across the determinate bar. Finer than the bar is ever wide, so the
# eight build stages and the work inside them all land on distinct pixels.
PROGRESS_RESOLUTION = 1000

# How long each step of the indeterminate sweep lasts. ttk's own default is
# 50 ms; this build used 12 ms, which reads as agitation rather than work.
PROGRESS_SWEEP_INTERVAL_MS = 50

# The determinate bar walks toward the figure it was given rather than
# snapping to it, closing this share of the remaining distance every tick.
# Work does not arrive evenly: texture correction runs a process pool, and on
# a recorded lc500 build twenty-five of its twenty-eight groups reported
# completion in the same instant, which without this is the bar crossing a
# tenth of its width between one frame and the next. A tick under about a
# fifth makes that a glide of roughly half a second, and small steps still
# land inside two or three ticks.
PROGRESS_EASE_INTERVAL_MS = 40
PROGRESS_EASE_SHARE = 0.18

# Below this, stop easing and land: the last fraction of a percent is not
# worth another twenty ticks, and it lets the loop stop rather than idle.
PROGRESS_EASE_EPSILON = 0.001

# 2026-10-22: let a successful build visibly reach the right edge before hiding.
PROGRESS_COMPLETE_HOLD_MS = 400


class BuildAndPreviewMixin:
    """Settings persistence, build launch, Blender preview, mesh-scene generation, and worker polling."""

    def _browse_mods_folder(self) -> None:
        initial = existing_initial_dir(
            self.settings.get("lastModsFolder") or self.mods_folder_var.get(),
            core.WORKSPACE_DIR,
        )
        path = self._ask_directory(title="Select BeamNG mods folder", initialdir=initial)
        if path:
            self.mods_folder_var.set(path)
            self.settings["lastModsFolder"] = path
            self._save_app_settings_from_ui()

    def _browse_blender(self) -> None:
        initial = existing_initial_dir(
            self.settings.get("lastBlenderFolder") or self.blender_var.get(),
            Path(r"C:\Program Files"),
        )
        path = self._ask_open_filename(
            title="Select blender.exe",
            initialdir=initial,
            filetypes=(("Executable", "*.exe"), ("All files", "*.*")),
        )
        if path:
            self.blender_var.set(path)
            self.settings["lastBlenderFolder"] = str(Path(path).parent)
            self._save_app_settings_from_ui()

    def _save_app_settings_from_ui(self) -> None:
        mods_folder = self.mods_folder_var.get().strip()
        blender_exe = self.blender_var.get().strip()
        self.settings["modsFolder"] = mods_folder
        self.settings["blenderExecutable"] = blender_exe
        if mods_folder:
            self.settings["lastModsFolder"] = mods_folder
        if blender_exe:
            self.settings["lastBlenderFolder"] = str(Path(blender_exe).parent)
        self._persist_app_settings()

    def _persist_app_settings(self):
        from .file_tasks import save_settings

        return save_settings(self)

    def _save_config(self) -> None:
        if self.context is None:
            return
        try:
            self._commit_delta_from_ui()
            from .file_tasks import submit

            context = self.context
            conversion = json.loads(json.dumps(self.conversion, default=str))
            submit(self, core.save_conversion, context, conversion, kind="config_saved", metadata=context)
            self._save_app_settings_from_ui()
            self.status_var.set("Saving config...")
        except Exception as exc:
            self._show_error("Save failed", str(exc))

    def _import_config_dialog(self) -> None:
        if self.context is None:
            return
        path = self._ask_open_filename(
            title="Import conversion config",
            initialdir=str(core.PROJECTS_DIR),
            filetypes=(("JSON files", "*.json"), ("All files", "*.*")),
        )
        if not path:
            return
        context = self.context
        snapshot = json.dumps(self.conversion, sort_keys=True, default=str)
        self._set_busy(True)
        self.status_var.set("Importing config...")
        self._submit_config_import(context, snapshot, snapshot, Path(path))

    def _submit_config_import(self, context, snapshot, baseline, path, imported=None):
        from .workflow_tasks import submit

        key = (id(context), getattr(self, "vehicle_load_seq", 0), time.monotonic_ns(), snapshot)
        submit(self, "config_import_done", key, self._import_config_worker,
               context, snapshot, baseline, path, imported)

    @staticmethod
    def _import_config_worker(check, context, snapshot, baseline, path, imported=None):
        check()
        if imported is None:
            imported = json.loads(path.read_text(encoding="utf-8"))
        conversion = json.loads(snapshot)
        result, counts = core.import_matching_conversion(context, json.loads(snapshot), imported)
        if snapshot != baseline:
            # 2026-11-07: Import may overlap table edits. Replay only changes
            # made since its initial snapshot, so newer user edits win even
            # when the imported document changes the same setting.
            original = json.loads(baseline)
            result = BuildAndPreviewMixin._replay_import_edits(result, original, conversion)
            old_refs = {mesh for mesh, settings in original.get("parts", {}).items()
                        if isinstance(settings, dict) and settings.get("steeringRef")}
            current_refs = {mesh for mesh, settings in conversion.get("parts", {}).items()
                            if isinstance(settings, dict) and settings.get("steeringRef")}
            if current_refs != old_refs:
                # 2026-11-07: Choosing a steering reference is one selection,
                # so a different imported reference must be cleared as well.
                for mesh, settings in result.get("parts", {}).items():
                    if isinstance(settings, dict):
                        settings["steeringRef"] = mesh in current_refs
        check()
        plate_generator.migrate_custom_plate_sets(result, getattr(context, "vehicle_id", "Imported"))
        check()
        return context, baseline, path, imported, (result, counts)

    @staticmethod
    def _replay_import_edits(merged, original, current):
        result = dict(merged)
        for key in original.keys() - current.keys():
            result.pop(key, None)
        for key, value in current.items():
            if key not in original or value != original[key]:
                if (isinstance(value, dict) and isinstance(original.get(key), dict)
                        and isinstance(result.get(key), dict)):
                    result[key] = BuildAndPreviewMixin._replay_import_edits(result[key], original[key], value)
                else:
                    result[key] = value
        return result

    def _handle_config_import_done(self, payload):
        from .workflow_tasks import current

        request, future = payload
        if (not current(self, "config_import_done", request)
                or request.key[:2] != (id(self.context), getattr(self, "vehicle_load_seq", 0))):
            return
        try:
            context, baseline, path, imported, (conversion, counts) = future.result()
            if context is not self.context:
                return
            snapshot = json.dumps(self.conversion, sort_keys=True, default=str)
            if snapshot != request.key[3]:
                self._submit_config_import(context, snapshot, baseline, path, imported)
                return
            self._set_busy(False)
            self.conversion = conversion
            self._sync_delta_to_ui()
            self._sync_plate_to_ui()
            self._sync_fix_jbeam_structures_to_ui()
            self._invalidate_variant_detection()
            self._refresh_all(reset_view=True)
            self._schedule_variant_detection()
            self.status_var.set(
                "Imported matched settings: "
                f"{counts['variantImported']} variant(s), {counts['partImported']} part(s); "
                f"dropped {counts['variantSkipped']} variant(s), {counts['partSkipped']} part(s)"
            )
        except Exception as exc:
            self._set_busy(False)
            # 2026-11-07: Import cancels preview/preparation on entry; a bad
            # file must resume those jobs for the unchanged current settings.
            self._schedule_mesh_scene(immediate=True)
            self._show_error("Import failed", str(exc))

    def _handle_file_task_done(self, kind, payload):
        context, future = payload
        try:
            path = future.result()
        except Exception as exc:
            self._show_error("Save failed", str(exc))
        else:
            if kind == "config_saved" and context is self.context:
                self.status_var.set(f"Saved config: {path}")

    def _set_busy(self, busy: bool, *, determinate: bool = False, complete: bool = False,
                  preserve_preparation: bool = False) -> None:
        if (busy and not preserve_preparation
                and (cancel := getattr(self, "_cancel_conversion_preparation", None))):
            cancel()
        if busy and (cancel := getattr(self, "_cancel_texture_preparation", None)):
            if preserve_preparation:
                cancel(cancel_work=False)
            else:
                cancel()
        self.worker_running = busy
        # Build + Install and Blender Preview are vehicle-scoped like the rest,
        # so finishing a build must not re-enable them over an empty window.
        self._refresh_vehicle_control_state()
        if hasattr(self, "busy_progress"):
            if busy:
                self._reset_progress()
                self.busy_progress.grid()
                if determinate:
                    self._advance_progress(0.0)
                else:
                    self._sweep_progress()
            else:
                self._cancel_progress_ease()
                self._cancel_progress_hide()
                self.busy_progress.stop()
                self._progress_sweeping = False
                if complete:
                    # 2026-10-22: the queue may deliver the final stage and
                    # success together, before an easing frame can be drawn.
                    self._progress_fraction = self._progress_target = 1.0
                    self.busy_progress.configure(
                        mode="determinate", maximum=PROGRESS_RESOLUTION,
                        value=PROGRESS_RESOLUTION,
                    )
                    self._progress_hide_after = self.after(
                        PROGRESS_COMPLETE_HOLD_MS, self._hide_progress,
                    )
                else:
                    self.busy_progress.grid_remove()
        if hasattr(self, "preview_output_combo"):
            if busy or not self.preview_output_to_config:
                self.preview_output_combo.configure(state="disabled")
            else:
                self.preview_output_combo.configure(state="readonly")

    # ------------------------------------------------------------------
    # The busy progress bar
    #
    # Two ways to drive it. A build reports stages, so it runs determinate off
    # one fraction covering the whole run; a vehicle load or a Blender preview
    # has nothing to count, so it sweeps.
    # ------------------------------------------------------------------

    def _reset_progress(self) -> None:
        self._cancel_progress_ease()
        self._cancel_progress_hide()
        self.busy_progress.stop()
        self.busy_progress.configure(mode="determinate", maximum=PROGRESS_RESOLUTION, value=0)
        self._progress_fraction = 0.0
        self._progress_target = 0.0
        self._progress_sweeping = False
        self._progress_determinate = False

    def _cancel_progress_hide(self) -> None:
        handle = getattr(self, "_progress_hide_after", None)
        if handle is not None:
            self.after_cancel(handle)
        self._progress_hide_after = None

    def _hide_progress(self) -> None:
        self._progress_hide_after = None
        # 2026-11-08: Only foreground work owns this bar. Silent preview work
        # must not keep a completed vehicle-load/build indicator visible.
        if self.worker_running:
            return
        self.busy_progress.grid_remove()

    def _cancel_progress_ease(self) -> None:
        handle = getattr(self, "_progress_ease_after", None)
        if handle is not None:
            try:
                self.after_cancel(handle)
            except Exception:
                pass
        self._progress_ease_after = None

    def _sweep_progress(self) -> None:
        """Show the indeterminate sweep, starting it at most once.

        Both halves matter. ``start`` restarts the animation from the
        beginning, and ``value=0`` drags the block back to the left edge, so
        calling either on every progress message -- which is what used to
        happen for a stage that reported no counts -- made the block twitch
        rather than travel. And the old 12 ms step was four times ttk's own
        default: fast enough to read as agitation rather than activity.
        """
        bar = getattr(self, "busy_progress", None)
        # 2026-10-22: a status-only event during a build must keep the fill;
        # indeterminate animation is only for operations with no progress total.
        if (bar is None or getattr(self, "_progress_sweeping", False)
                or getattr(self, "_progress_determinate", False)):
            return
        self._cancel_progress_ease()
        bar.configure(mode="indeterminate", maximum=PROGRESS_RESOLUTION, value=0)
        bar.start(PROGRESS_SWEEP_INTERVAL_MS)
        self._progress_sweeping = True

    def _advance_progress(self, fraction: float) -> None:
        """Move the determinate bar to ``fraction`` of the whole run.

        Never backwards. A build's eight stages each used to set the bar's
        maximum to their own step count and its value to their own position,
        so the bar filled and snapped back to empty eight times over; and
        inside the texture stage two sub-phases counting different things
        drove it in turn, which moved it back and forth several times a
        second. Clamping to the highest fraction seen makes every one of
        those a pause instead of a rewind.
        """
        bar = getattr(self, "busy_progress", None)
        if bar is None:
            return
        fraction = max(0.0, min(1.0, fraction))
        fraction = max(fraction, getattr(self, "_progress_target", 0.0))
        self._progress_determinate = True
        if getattr(self, "_progress_sweeping", False):
            bar.stop()
            self._progress_sweeping = False
            bar.configure(mode="determinate", maximum=PROGRESS_RESOLUTION, value=0)
        self._progress_target = fraction
        if getattr(self, "_progress_ease_after", None) is None:
            self._ease_progress()

    def _ease_progress(self) -> None:
        """One step of the walk toward the target, rescheduling until it lands."""
        self._progress_ease_after = None
        bar = getattr(self, "busy_progress", None)
        if bar is None or getattr(self, "_progress_sweeping", False):
            return
        current = getattr(self, "_progress_fraction", 0.0)
        target = getattr(self, "_progress_target", 0.0)
        remaining = target - current
        if abs(remaining) <= PROGRESS_EASE_EPSILON:
            current = target
        else:
            current += remaining * PROGRESS_EASE_SHARE
        self._progress_fraction = current
        bar.configure(
            mode="determinate",
            maximum=PROGRESS_RESOLUTION,
            value=round(current * PROGRESS_RESOLUTION),
        )
        if current != target:
            self._progress_ease_after = self.after(
                PROGRESS_EASE_INTERVAL_MS, self._ease_progress
            )

    def _prompt_for_install_location(self) -> bool:
        """Ask where an install with no mods folder configured should land.

        The build itself is ready to run, so this asks for a save location
        rather than refusing: whatever folder is chosen becomes the mods
        folder from here on, which is where every later install goes too.
        """
        if not messagebox.askokcancel(
            "Choose a save location",
            "No BeamNG mods folder is set, so there is nowhere to install to.\n\n"
            "Choose a folder to save the built mod into. BeamXP will use it as "
            "the mods folder from now on, and you can change it later with the "
            "Mods button at the top of the window.",
            parent=self,
        ):
            return False
        initial = existing_initial_dir(
            self.settings.get("lastModsFolder") or self.mods_folder_var.get(),
            core.WORKSPACE_DIR,
        )
        path = self._ask_directory(
            title="Select a folder to save installed mods into",
            initialdir=initial,
            mustexist=True,
        )
        if not path:
            return False
        self.mods_folder_var.set(path)
        self.settings["lastModsFolder"] = path
        self._save_app_settings_from_ui()
        self._refresh_folder_buttons()
        self._start_inventory_scan()
        return True

    def _start_build(self, *, install: bool) -> None:
        if self.context is None:
            self._show_error("No source", "Open a vehicle zip first.")
            return
        if (
            install
            and not self._folder_is_usable(self._mods_folder())
            and not self._prompt_for_install_location()
        ):
            self.status_var.set("Install cancelled: no save location chosen")
            return
        self._commit_delta_from_ui()
        self._save_app_settings_from_ui()
        # 2026-11-07: Capture Tk values and the exact revision before launching.
        # Build never reads mutable UI state or Tk variables from its worker.
        context = self.context
        conversion = json.loads(json.dumps(self.conversion, default=str))
        mods_folder = Path(self.mods_folder_var.get()) if install else None
        prepare = getattr(self, "_adopt_conversion_preparation", None)
        preparation = prepare(context, conversion) if prepare is not None else None
        from .foreground_jobs import begin

        job = begin(self, context)
        self._set_busy(True, determinate=True, preserve_preparation=True)
        self.status_var.set("Completing prepared corrections...")
        worker = threading.Thread(target=self._build_worker,
                                  args=(context, conversion, install, mods_folder, preparation, job), daemon=True)
        worker.start()

    def _build_worker(self, context, conversion, install, mods_folder, preparation, job) -> None:
        try:
            if preparation is not None:
                preparation.result()
            result = core.build_batch(
                context,
                conversion,
                write_zip=True,
                install=install,
                mods_folder=mods_folder,
                progress=lambda message: job.publish(self.worker_queue, "status", message),
                progress_events=lambda event: job.publish(self.worker_queue, "build_progress", event),
            )
            job.publish(self.worker_queue, "build_success", result)
        except Exception as exc:
            job.publish(self.worker_queue, "error", exc)

    def _start_blender_preview(self) -> None:
        if self.context is None:
            self._show_error("No source", "Open a vehicle zip first.")
            return
        blender = self._resolve_blender()
        if blender is None:
            self._show_error("Blender not found", "Set the Blender executable path first.")
            return
        config_label = self.preview_output_var.get().strip()
        output_name = self.preview_output_to_output.get(config_label)
        if not output_name or config_label not in self.preview_output_to_config:
            self._show_error(
                "No config",
                "Select a buildable config in the Config dropdown.",
            )
            return
        self._commit_delta_from_ui()
        self._save_app_settings_from_ui()
        context = self.context
        conversion = json.loads(json.dumps(self.conversion, default=str))
        prepare = getattr(self, "_adopt_conversion_preparation", None)
        preparation = prepare(context, conversion) if prepare is not None else None
        from .foreground_jobs import begin

        job = begin(self, context)
        self._set_busy(True, preserve_preparation=True)
        self.status_var.set(f"Preparing Blender preview for {config_label}...")
        worker = threading.Thread(
            target=self._blender_preview_worker,
            args=(context, conversion, blender, output_name, preparation, job),
            daemon=True,
        )
        worker.start()

    def _resolve_blender(self) -> Path | None:
        configured = self.blender_var.get().strip()
        if configured and Path(configured).exists():
            return Path(configured)
        for candidate in BLENDER_CANDIDATES:
            if candidate.exists():
                self.blender_var.set(str(candidate))
                return candidate
        return None

    def _mesh_scene_config(self) -> str | None:
        # The dropdown's highlighted-but-unconfirmed entry wins while the
        # list is open, so trims hot-load as you scroll through them.
        label = (self.preview_output_hover or self.preview_output_var.get()).strip()
        config = self.preview_output_to_config.get(label)
        if config:
            return config
        selected = self._selected_variant_names()
        if selected:
            return selected[0]
        if self.context is not None and self.context.variants:
            return next(iter(self.context.variants))
        return None

    def _mesh_scene_snapshot(self) -> str | None:
        """Fingerprint of everything the 3D scene depends on. Viewer-only
        flags (visibility/solo) are excluded - those only filter the index
        buffer and never need a rebuild."""
        with timed_ui("_mesh_scene_snapshot"):
            config = self._mesh_scene_config()
            if config is None:
                return None
            conversion = json.loads(json.dumps(self.conversion, default=str))
            parts = conversion.get("parts")
            if isinstance(parts, dict):
                for mesh, settings in tuple(parts.items()):
                    if isinstance(settings, dict):
                        settings.pop("viewerVisible", None)
                        settings.pop("viewerSolo", None)
                        # 2026-11-08: Display-only/default settings have the
                        # same geometry as an absent entry. Table population
                        # must not invalidate an already-running scene.
                        if not settings:
                            del parts[mesh]
            return json.dumps(
                {
                    "config": config,
                    "output": self._selected_preview_output_name(),
                    "inactive": inactive_preview_selected(self),
                    "conversion": conversion,
                    "plate_revision": getattr(self, "_plate_preview_revision", 0),
                    # Selected-but-inactive parts are injected into the scene, so
                    # the scene must rebuild when that set changes (and only then;
                    # selection moves between active parts leave it empty/equal).
                    "extra": self._selected_extra_preview_ids(),
                },
                sort_keys=True,
            )

    def _schedule_mesh_scene(self, *, immediate: bool = False) -> None:
        if schedule := getattr(self, "_schedule_conversion_preparation", None):
            schedule()
        if self.context is None or not self.viewer_supports_scene:
            return
        # 2026-09-14: Handedness completion populates the output selector and
        # can choose a different trim. Build only after that selection settles.
        if not self.variant_detection_complete:
            return
        snapshot = self._mesh_scene_snapshot()
        if snapshot is None:
            return
        if snapshot == self.mesh_scene_hash:
            if self.mesh_scene_running and (begin := getattr(self, "_begin_preview_update", None)):
                begin(snapshot)
            elif (not getattr(self, "worker_running", False)
                  and getattr(self, "_texture_preparation_key", None) is None
                  and (scene := getattr(self.viewer, "scene", None)) is not None
                  and (schedule := getattr(self, "_schedule_texture_preparation", None))):
                # 2026-10-27: Foreground builds cancel preview texture work.
                # An unchanged geometry snapshot must still resume that work.
                schedule(scene)
            return
        if begin := getattr(self, "_begin_preview_update", None):
            begin(snapshot)
        if not self._ensure_trigger_data():
            return
        if self.mesh_scene_running:
            if cancelled := getattr(self, "_mesh_scene_cancel", None):
                cancelled.set()
            self.mesh_scene_pending = True
            return
        if self.mesh_scene_after is not None:
            return
        if immediate:
            self._start_mesh_scene()
        else:
            self.mesh_scene_after = self.after_idle(self._start_mesh_scene)

    def _start_mesh_scene(self) -> None:
        self.mesh_scene_after = None
        if self.context is None or not self.viewer_supports_scene or self.viewer is None:
            return
        # 2026-09-14: An idle callback may outlive a detection invalidation.
        if not self.variant_detection_complete:
            return
        if not self._ensure_trigger_data():
            return
        snapshot = self._mesh_scene_snapshot()
        config = self._mesh_scene_config()
        if snapshot is None or config is None:
            return
        if snapshot == self.mesh_scene_hash:
            return
        self.mesh_scene_hash = snapshot
        if begin := getattr(self, "_begin_preview_update", None):
            begin(snapshot)
        self.mesh_scene_seq += 1
        seq = self.mesh_scene_seq
        context = self.context
        conversion_copy = json.loads(json.dumps(self.conversion, default=str))
        # The in-app preview represents one source trim, independently of how
        # many build outputs were requested. Always prepare both transformed
        # and original-layout vertex buffers; the viewer checkbox switches
        # between them while the resolved replacement plates remain the same.
        settings = conversion_copy.get("variants", {}).get(config, {})
        if isinstance(settings, dict):
            core.set_variant_build_mode(settings, core.BUILD_CONVERTED)
        inactive = inactive_preview_selected(self)
        action = "updating" if getattr(self.viewer, "scene", None) is not None else "building"
        self.viewer.set_message(f"{action} preview: {'Inactive' if inactive else config}...")
        self.mesh_scene_running = True
        extra_meshes = tuple(self._selected_extra_preview_ids())
        # 2026-09-15: The readiness gate above guarantees attribution was
        # prepared by the worker; this only overlays current manual choices.
        trigger_actions = self._trigger_actions()
        from threading import Event
        self._mesh_scene_cancel = Event()
        if getattr(self, "_scene_assembler_context", None) is not context:
            from beamxp.preview_scene_cache import SceneAssemblyCache

            self._scene_assembler = SceneAssemblyCache()
            self._scene_assembler_context = context
        future = self.part_resolver.submit(
            self._mesh_scene_worker,
            context,
            conversion_copy,
            config,
            extra_meshes,
            trigger_actions,
            None,
            self._mesh_scene_cancel,
            inactive,
            self._scene_assembler,
        )
        future.add_done_callback(
            lambda completed, current_seq=seq, current_snapshot=snapshot: self.worker_queue.put(
                ("mesh_scene_done", (current_seq, current_snapshot, completed))
            )
        )

    @staticmethod
    def _mesh_scene_worker(
        context: core.VehicleContext,
        conversion: dict[str, object],
        config_name: str,
        extra_meshes: tuple[str, ...] = (),
        trigger_actions: dict[tuple, str] | None = None,
        progress=None,
        cancelled=None,
        inactive: bool = False,
        assembler=None,
    ):
        def check():
            if cancelled is not None and cancelled.is_set():
                from concurrent.futures import CancelledError
                raise CancelledError()
        check()
        if progress:
            progress(.02)
        if inactive:
            from beamxp.inactive_parts import preview_payload
            payload = preview_payload(core, context, conversion, config_name, context.project_dir / "blender_preview", check)
        else:
            payload = core.full_vehicle_preview_payload(
                context,
                conversion,
                config_name,
                context.project_dir / "blender_preview",
                extra_meshes=extra_meshes,
                trigger_actions=trigger_actions,
                cancel_check=check,
            )
        check()
        cache_dir = context.project_dir / "blender_preview" / "dae_cache" / "mesh_cache"
        if progress:
            progress(.10)
        from beamxp.preview_reuse import build_preview_scene
        from beamxp.texture_preparation import sources_from_payload

        modes = {str(instance["mesh"]): str(instance.get("mode") or "skip")
                 for instance in payload.get("instances", []) if instance.get("view") != "stock"}
        corrections = core.active_texture_correction_mesh_ids(conversion, object_modes=modes)
        scene = build_preview_scene(
            context, payload, sources_from_payload(payload, corrections), core.display_texture_flip_scope(context),
            assembler=assembler, cache_dir=cache_dir,
        )
        check()
        # 2026-10-27: Config selection used to resolve every box synchronously
        # on Tk before it could paint the progress bar. Reuse this worker.
        scene.preview_config_name = config_name
        try:
            scene.preview_entries = core.preview_entries_for_config(context, config_name)
        except Exception:
            scene.preview_entries = dict(context.preview_by_id)
        from .prop_origin_preview import repaired_entries, repaired_meshes
        scene.preview_entries = repaired_entries(
            core, context, conversion, config_name, scene.preview_entries, scene=scene,
        )
        from .prop_origin_preview import preview_identity
        scene.preview_identity = preview_identity(core, context, conversion, config_name)
        scene.origin_repaired_meshes = repaired_meshes(core, context, conversion)
        if progress:
            progress(.15)
        return scene

    def _handle_mesh_scene_done(self, payload: object) -> None:
        with timed_ui("_handle_mesh_scene_done"):
            seq, completed_snapshot, completed = payload
            self.mesh_scene_running = False
            should_apply = (
                seq == self.mesh_scene_seq
                and completed_snapshot == self._mesh_scene_snapshot()
                and self.viewer is not None
                and self.viewer_supports_scene
            )
            try:
                scene = completed.result()
            except Exception as exc:
                if should_apply and self.viewer is not None:
                    self.viewer.set_message(f"preview failed: {exc}")
                self._discard_mesh_scene_build()
                return
            if not should_apply:
                self._discard_mesh_scene_build()
                return
            assert self.viewer is not None
            reset_view = self.mesh_scene_reset_pending
            if hasattr(scene, "preview_entries"):
                self.box_preview_by_id.clear()
                self.box_preview_by_id.update(scene.preview_entries)
                self._box_preview_config = scene.preview_config_name
                self._box_preview_key = getattr(scene, "preview_identity", None)
            ready = getattr(scene, "prepared_texture_result", None)
            if ready is None and (grey := getattr(self.viewer, "set_texture_correction_pending", None)):
                grey(None)
            # 2026-11-08: An uncached scene stays grey; binding old materials
            # here only uploads maps that the final correction may replace.
            self.viewer.show_scene(scene, reset_view=False, apply_filters=False,
                                   apply_materials=False)
            # 2026-11-04: Changing layout switches vertex buffers immediately;
            # the selected repaired prop's detail position must follow it.
            stock_var = getattr(self.viewer, "stock_var", None)
            origin_meshes = getattr(scene, "origin_repaired_meshes", set())
            if origin_meshes and stock_var is not None and not getattr(self.viewer, "_origin_detail_trace", None):
                self.viewer._origin_detail_trace = stock_var.trace_add(
                    "write", lambda *_args: self.after_idle(self._refresh_detail),
                )
            self._exhaust_scene_ready(scene)
            self.mesh_scene_reset_pending = False
            # Replacement-source children can render as meshes that belong to the
            # replacement part rather than the original child row. Once the GPU
            # scene has its pick-to-row map, update only the preview-dependent
            # cells. A full parts-table rebuild here blocks Tk for large cars.
            self._refresh_preview_dependent_part_cells()
            self._refresh_viewer(reset=reset_view)
            if origin_meshes:
                self._refresh_detail()
            if schedule := getattr(self, "_schedule_texture_preparation", None):
                schedule(scene)
            self._schedule_pending_mesh_scene()

    def _discard_mesh_scene_build(self) -> None:
        """Forget a build that never reached the screen, and try again.

        ``mesh_scene_hash`` is written when a build is *dispatched*, so that a
        second edit arriving while the first is resolving does not queue an
        identical rebuild. When the result is then dropped -- the window moved
        on while the worker ran, or the build raised -- that hash is left
        claiming the screen shows a state it never showed, and every later
        request for that same state is skipped as a no-op.

        Nothing recovers from that on its own: the pending flag is only set by
        a request that arrived while a build was running, and the snapshot
        covers the part selection as well as the conversion, so it can move
        away and back without one. An Equivalent Parts row set at the wrong
        moment therefore stayed out of the preview until the app was
        restarted and the hash started empty again.
        """
        self.mesh_scene_hash = None
        self.mesh_scene_pending = False
        if self.viewer is not None and self.viewer_supports_scene:
            self._schedule_mesh_scene(immediate=True)

    def _schedule_pending_mesh_scene(self) -> None:
        if not self.mesh_scene_pending:
            return
        self.mesh_scene_pending = False
        self._schedule_mesh_scene(immediate=True)

    @staticmethod
    def _preview_needs_generated_output(
        context: core.VehicleContext,
        conversion: dict[str, object],
        config_name: str,
        output_name: str,
    ) -> bool:
        if output_name == core.original_plate_output_name(config_name):
            return True
        object_modes = core.active_part_modes(conversion)
        if not object_modes:
            return False
        _flex, _props, all_meshes = core.selected_mesh_roles(context, [config_name])
        return any(mesh in all_meshes for mesh in object_modes)

    def _blender_preview_worker(self, context, conversion, blender, output_name, preparation, job) -> None:
        try:
            run_dir = context.project_dir / "blender_preview" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
            run_dir.mkdir(parents=True, exist_ok=True)
            output_sources = core.output_config_sources(context, conversion)
            config_name = output_sources.get(output_name)
            if config_name is None:
                raise RuntimeError(f"Unknown generated config {output_name!r}")
            if self._preview_needs_generated_output(context, conversion, config_name, output_name):
                if preparation is not None:
                    preparation.result()
                result = core.build_batch(
                    context,
                    conversion,
                    write_zip=False,
                    install=False,
                    mods_folder=None,
                )
                if output_name not in result.generated_configs:
                    raise RuntimeError(f"Output {output_name!r} was not generated by the current settings")
                payload = core.output_vehicle_preview_payload(
                    context,
                    conversion,
                    output_name,
                    result.unpacked_dir,
                    result.generated_daes,
                    run_dir,
                )
            else:
                payload = core.full_vehicle_preview_payload(
                    context,
                    conversion,
                    config_name,
                    run_dir,
                )
                payload["output_name"] = output_name
                payload["show_unchanged"] = True
            payload_path = run_dir / "blender_preview_payload.json"
            payload_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
            subprocess.Popen(
                [
                    str(blender),
                    "--python",
                    str(BLENDER_PREVIEW_SCRIPT),
                    "--",
                    str(payload_path),
                ],
                cwd=str(THIS_DIR),
            )
            job.publish(self.worker_queue, "preview_success", payload_path)
        except Exception as exc:
            job.publish(self.worker_queue, "error", exc)

    def _poll_worker_queue(self) -> None:
        # 2026-11-07: Worker progress can arrive faster than Tk can paint it.
        # Yield between bounded batches so input and redraws still run.
        handled = False
        deadline = time.perf_counter() + .012
        count = 0
        while count < 64 and time.perf_counter() < deadline:
            try:
                kind, payload = self.worker_queue.get_nowait()
            except queue.Empty:
                break
            handled = True
            count += 1
            self._handle_worker_message(kind, payload)
        delay = 1 if not self.worker_queue.empty() else 40 if handled else 80
        self.after(delay, self._poll_worker_queue)
