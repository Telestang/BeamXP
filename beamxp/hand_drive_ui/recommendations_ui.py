from __future__ import annotations

from concurrent.futures import CancelledError, wait

from beamxp.recommendation_progress import recommendation_run
from beamxp.translation_offsets import finite_offset

from .managed_occupants import is_managed_recommendation
from .recommendation_engine import build_mode_recommendations
from .shared import *

# What each recommendation row is proposing to change. Kept out of the
# Transform column because "Mirror" reads the same whether it is a mesh mode
# or the trigger box sitting on that mesh.
RECOMMENDATION_KIND_LABELS = {
    "pair": "Swap Mesh",
    "equivalent": "Equivalent Parts",
    "seat_slot": "Single seat",
    "seat_review": "Single seat",
    "single": "Mesh transform",
    "texture": "Texture Fix",
    "steering": "Steering ref",
    "trigger": "Trigger box",
}


class RecommendationsUIMixin:
    """The recommendation review/apply workflow."""

    def _part_option_label(
        self,
        object_id: str,
        object_ids: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        display = self._part_display_label(object_id, object_ids)
        if display == object_id:
            return object_id
        return f"{display} ({object_id})"

    def _part_option_label_map(self, object_ids):
        # 2026-11-07: A complete candidate/recommendation list needs one label
        # pass, not one complete-universe scan for every row.
        return {mesh: display if display == mesh else f"{display} ({mesh})"
                for mesh, display in self._part_display_label_map(list(object_ids)).items()}

    def _name_pair_candidate(self, object_id: str, candidates: list[str]) -> str | None:
        lower_to_id = {candidate.lower(): candidate for candidate in candidates}
        pairs = (
            ("_FL", "_FR"),
            ("_FR", "_FL"),
            ("_RL", "_RR"),
            ("_RR", "_RL"),
            ("_left", "_right"),
            ("_right", "_left"),
            ("_lhd", "_rhd"),
            ("_rhd", "_lhd"),
            ("_driver", "_passenger"),
            ("_passenger", "_driver"),
            ("_L", "_R"),
            ("_R", "_L"),
            ("-L", "-R"),
            ("-R", "-L"),
            (".L", ".R"),
            (".R", ".L"),
        )
        lowered = object_id.lower()
        for old, new in pairs:
            old_lower = old.lower()
            if old_lower not in lowered:
                continue
            candidate_lower = lowered.replace(old_lower, new.lower(), 1)
            if candidate_lower in lower_to_id:
                return lower_to_id[candidate_lower]
        return None

    def _geometry_pair_candidate(self, object_id: str, candidates: list[str]) -> str | None:
        if self.context is None or object_id not in self.context.objects:
            return None
        obj = self.context.objects[object_id]
        best: tuple[float, str] | None = None
        for candidate in candidates:
            if candidate == object_id:
                continue
            other = self.context.objects.get(candidate)
            if other is None:
                continue
            if abs(obj.x) > 0.02 and abs(other.x) > 0.02 and obj.x * other.x > 0:
                continue
            score = (
                abs(obj.x + other.x) * 4.0
                + abs(obj.y - other.y)
                + abs(obj.z - other.z)
                + (0.0 if obj.dae_path == other.dae_path else 0.5)
            )
            if best is None or score < best[0]:
                best = (score, candidate)
        return best[1] if best is not None else None

    def _structural_candidate_ids(self, object_id: str) -> list[str]:
        if self.context is None:
            return []
        candidates: list[str] = []
        seen: set[str] = set()
        for candidate in self.resolved_part_ids or self.current_part_ids:
            candidate = self._part_row_mesh_id(candidate)
            if candidate == object_id or candidate in seen:
                continue
            obj = self.context.objects.get(candidate)
            if obj is None or not obj.dae_path:
                continue
            candidates.append(candidate)
            seen.add(candidate)
        candidates.sort(key=lambda item: self._part_display_name(item).lower())
        return candidates

    def _suggest_structural_source(self, object_id: str, candidates: list[str]) -> str | None:
        return self._name_pair_candidate(object_id, candidates) or self._geometry_pair_candidate(
            object_id,
            candidates,
        )

    def _choose_structural_source(self, object_id: str) -> str | None:
        if self.context is None:
            return None
        candidates = self._structural_candidate_ids(object_id)
        existing = str(self._get_part_setting(object_id, "mirrorSource", "") or "")
        if existing and existing in self.context.objects and existing != object_id and existing not in candidates:
            candidates.append(existing)
        suggested = self._suggest_structural_source(object_id, candidates)
        if suggested and suggested not in candidates:
            candidates.append(suggested)
        if not candidates:
            self._show_error("Swap Mesh", "No other used mesh is available to mirror from.")
            return None

        label_universe = [object_id, *candidates]
        labels = self._part_option_label_map(label_universe)
        value_by_label = {labels[candidate]: candidate for candidate in candidates}
        return self._choose_counterpart_modal(
            title="Swap Mesh",
            subject_heading="Mesh",
            subject_text=labels[object_id],
            choice_heading="Mirror From",
            value_by_label=value_by_label,
            suggested=suggested or "",
            initial=existing,
            subject_value=object_id,
            empty_choice_message="Select a source mesh to mirror from.",
            self_choice_message="A mesh cannot swap from itself.",
        )

    def _open_recommendations_modal(self) -> None:
        if self.context is None:
            self._show_error("No source", "Open a vehicle zip first.")
            return
        object_ids = list(self.resolved_part_ids or self.current_part_ids)
        if not object_ids:
            self._show_error(
                "No parts",
                "Select one or more variants and wait for the used-parts list to finish loading.",
            )
            return

        if self.recommendation_modal is not None and self.recommendation_modal.winfo_exists():
            self.recommendation_modal.lift()
            return

        self.recommendation_seq += 1
        seq = self.recommendation_seq
        self.recommendation_rows = {}

        modal = tk.Toplevel(self)
        self.recommendation_modal = modal
        modal.title("Recommended Mesh Transforms")
        modal.transient(self)
        modal.geometry("1150x560")
        modal.minsize(820, 420)
        modal.columnconfigure(0, weight=1)
        modal.rowconfigure(2, weight=1)

        top = ttk.Frame(modal, padding=(10, 10, 10, 4))
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(3, weight=1)
        select_all_button = ttk.Button(top, text="Select All", command=lambda: self._set_all_recommendations(True))
        clear_all_button = ttk.Button(top, text="Clear All", command=lambda: self._set_all_recommendations(False))
        self.apply_recommendations_button = ttk.Button(
            top,
            text="Apply Selected",
            command=self._apply_selected_recommendations,
            state="disabled",
        )
        select_all_button.grid(row=0, column=0, sticky="w")
        clear_all_button.grid(row=0, column=1, sticky="w", padx=(6, 0))
        self.apply_recommendations_button.grid(row=0, column=2, sticky="w", padx=(12, 0))
        ttk.Button(top, text="Close", command=self._close_recommendations_modal).grid(row=0, column=4, sticky="e")

        self.recommendation_status_var = tk.StringVar(value="Finding recommendations...")
        ttk.Label(modal, textvariable=self.recommendation_status_var, padding=(10, 0, 10, 4)).grid(
            row=1,
            column=0,
            sticky="ew",
        )

        frame = ttk.Frame(modal, padding=(10, 0, 10, 10))
        frame.grid(row=2, column=0, sticky="nsew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        columns = (
            "apply", "kind", "mode", "part", "source", "equivalent",
            "offset", "current", "reason",
        )
        tree = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse")
        self.recommendation_tree = tree
        headings = {
            "apply": "Selected",
            "kind": "Setting",
            "mode": "Transform",
            "part": "Mesh",
            "source": "Swap Source",
            "equivalent": "Equivalent Parts",
            "offset": "ΔX",
            "current": "Current",
            "reason": "Reason",
        }
        widths = {
            "apply": 54,
            "kind": 96,
            "mode": 122,
            "part": 260,
            "source": 210,
            "equivalent": 110,
            "offset": 68,
            "current": 170,
            "reason": 250,
        }
        for column in columns:
            tree.heading(
                column,
                text=headings[column],
                anchor="w",
            )
            tree.column(
                column,
                width=widths[column],
                minwidth=50,
                stretch=column in {"part", "reason"},
                anchor="center" if column in {"apply", "equivalent", "offset"} else "w",
            )
        self._register_tree_headings(tree, headings)
        yscroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        xscroll = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        self._configure_tree_rows(tree)
        tree.bind("<Button-1>", self._recommendation_click)

        select_all_button.configure(state="disabled")
        clear_all_button.configure(state="disabled")
        self.recommendation_select_all_button = select_all_button
        self.recommendation_clear_all_button = clear_all_button

        modal.protocol("WM_DELETE_WINDOW", self._close_recommendations_modal)
        modal.bind("<Escape>", lambda _event: self._close_recommendations_modal())
        self._place_modal_on_app_monitor(modal)

        config_names = tuple(self._selected_variant_names())
        scope = (id(self.context), config_names)
        cached = self._trigger_box_cache
        boxes = cached[1] if cached is not None and cached[0] == scope else None
        if boxes is None:
            self._ensure_trigger_data()
        pending = getattr(self, "_trigger_data_future", None)
        trigger_scan = pending[1] if boxes is None and pending is not None and pending[0] == scope else None
        self._start_recommendation_scan(seq, self.context, object_ids, config_names, boxes, trigger_scan)
        modal.grab_set()
        modal.focus_set()

    def _start_recommendation_scan(self, *args):
        # 2026-12-01: A reopened review waits for its cancelled predecessor to
        # release shared geometry and fitment workers before starting another.
        pool = getattr(self, "_recommendation_executor", None)
        if pool is None:
            pool = self._recommendation_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recommendations")
        jobs = [job for job in getattr(self, "_recommendation_jobs", ()) if not job.done()]
        jobs.append(pool.submit(self._recommendations_worker, *args))
        self._recommendation_jobs = jobs

    def _close_recommendations_modal(self):
        self.recommendation_seq += 1
        for job in getattr(self, "_recommendation_jobs", ()):
            job.cancel()
        if writer := getattr(self, "_recommendation_rows_writer", None):
            writer.cancel()
        tree = self.recommendation_tree
        self._tree_sort.pop(tree, None)
        self._tree_heading_text.pop(tree, None)
        if self.recommendation_modal is not None and self.recommendation_modal.winfo_exists():
            self.recommendation_modal.destroy()
        self.recommendation_modal = None
        self.recommendation_tree = None
        self.recommendation_rows = {}

    def _recommendations_worker(
        self,
        seq: int,
        context: core.VehicleContext,
        object_ids: list[str],
        config_names: tuple[str, ...] = (),
        trigger_boxes: list[dict[str, object]] | None = None,
        trigger_scan=None,
    ) -> None:
        def check():
            if (seq != self.recommendation_seq or context is not self.context
                    or getattr(self, "_closing", False) or getattr(self, "model_load_busy", False)):
                raise CancelledError()

        def progress(message):
            check()
            self.worker_queue.put(("recommendations_progress", (seq, message)))

        try:
            with recommendation_run(check, progress):
                check()
                if trigger_boxes is None:
                    progress("Resolving fitted trigger boxes...")
                    if trigger_scan is not None:
                        while not trigger_scan.done():
                            check()
                            wait((trigger_scan,), timeout=.1)
                        trigger_boxes = trigger_scan.result()[0]
                    else:
                        trigger_boxes = self._collect_trigger_boxes(context, config_names)
                progress("Checking fitted meshes and transforms...")
                recommendations = build_mode_recommendations(context, object_ids, config_names, trigger_boxes)
                check()
            self.worker_queue.put(("recommendations_success", (seq, context, recommendations)))
        except CancelledError:
            return
        except Exception as exc:
            self.worker_queue.put(("recommendations_error", (seq, exc)))

    def _handle_recommendations_success(self, payload: object) -> None:
        seq, context, recommendations = payload
        if seq != self.recommendation_seq or context is not self.context:
            return
        modal = self.recommendation_modal
        tree = self.recommendation_tree
        if modal is None or tree is None or not modal.winfo_exists():
            return
        # 2026-11-14: Automatic application still uses the full result; managed
        # occupants are not choices in the user-facing recommendation dialog.
        recommendations = [row for row in recommendations if not is_managed_recommendation(row)]
        self.recommendation_rows = {}
        self._recommendation_row_values = {}
        label_universe = sorted({
            str(recommendation.get(key) or "")
            for recommendation in recommendations
            for key in ("object_id", "source_id")
            if recommendation.get(key)
        })
        labels = self._part_option_label_map(label_universe)
        trigger_modes = core.trigger_mode_map(self.conversion)
        for index, recommendation in enumerate(recommendations):
            row_id = f"rec_{index}"
            object_id = recommendation["object_id"]
            source_id = recommendation.get("source_id", "")
            kind = str(recommendation.get("kind") or "single")
            current = self._recommendation_current_label(recommendation, trigger_modes=trigger_modes)
            offset = recommendation.get("offset")
            offset_label = "" if offset is None else f"{float(offset):+.3f}"
            if (recommendation.get("wheel_station_auto") and recommendation["mode"] == core.MODE_TRANSLATE
                    and offset is None and self._get_part_setting(object_id, "mode", None) == core.MODE_TRANSLATE):
                stored = finite_offset(self._get_part_setting(object_id, "translateOffset", None))
                if stored < 0:
                    # 2026-11-30: Only an accepted dialog row may reset a saved
                    # wheel offset. Automatic application also uses the source rows.
                    recommendation = dict(recommendation, reset_move_x=True, reason=(
                        "The saved offset moves the fitted wheel outward. Auto follows the steering displacement."))
                    current = f"{current} ({stored:+.3f})"
                    offset_label = "Auto"
            self.recommendation_rows[row_id] = recommendation
            # A row the evidence could only half answer is offered rather than
            # applied: Select All still takes it, but Apply Selected on a fresh
            # modal does not.
            selected = ("—" if kind == "seat_review" else
                        "N" if recommendation.get("confidence") == "low" or recommendation.get("reset_move_x") else "Y")
            label = (
                str(object_id)
                if kind == "trigger"
                else labels[object_id]
            )
            self._recommendation_row_values[row_id] = (
                    selected,
                    RECOMMENDATION_KIND_LABELS.get(kind, "Transform"),
                    {"authored": "Fit opposite seat", "shared": "Move common seat",
                     "generate": "Generate opposite seat", "review": "Review"}.get(
                         recommendation.get("action"), mode_label(recommendation["mode"])),
                    label,
                    labels[source_id] if source_id else "",
                    "Y" if recommendation.get("equivalent") else "N",
                    offset_label,
                    current,
                    recommendation.get("reason", ""),
                )
        count = len(recommendations)
        optional = getattr(context, "_recommendation_optional_summary", {})
        scope = f"{len(self.resolved_part_ids or self.current_part_ids)} used part(s)"
        if optional.get("requested"):
            scope += f" and {optional['requested']} optional part(s)"
        review = set(optional.get("unresolved", {})) | set(optional.get("conflicts", {}))
        review_text = f" {len(review)} optional part(s) need manual review." if review else ""
        self.recommendation_status_var.set(
            f"{count} recommendation(s) found across {scope}.{review_text}"
        )
        self._refresh_recommendation_rows()

    def _refresh_recommendation_rows(self):
        from .table_updates import TreeRowsWriter

        tree, modal = self.recommendation_tree, self.recommendation_modal
        if tree is None or modal is None or not modal.winfo_exists():
            return
        context, seq = self.context, self.recommendation_seq
        writer = getattr(self, "_recommendation_rows_writer", None)
        if writer is None or writer.tree is not tree:
            if writer is not None:
                writer.cancel()
            writer = self._recommendation_rows_writer = TreeRowsWriter(self, tree, self._row_tags)

        def completed():
            state = "normal" if self.recommendation_rows else "disabled"
            self.recommendation_select_all_button.configure(state=state)
            self.recommendation_clear_all_button.configure(state=state)
            self.apply_recommendations_button.configure(state=state)

        writer.submit(((iid, "", values) for iid, values in self._recommendation_row_values.items()),
                      valid=lambda: self.context is context and self.recommendation_seq == seq
                      and self.recommendation_tree is tree and modal.winfo_exists(), completed=completed)

    def _handle_recommendations_error(self, payload: object) -> None:
        seq, exc = payload
        if seq != self.recommendation_seq:
            return
        if self.recommendation_modal is not None and self.recommendation_modal.winfo_exists():
            self.recommendation_status_var.set("Recommendation scan failed.")
        self._show_error("Recommendations failed", str(exc))

    def _recommendation_current_label(self, recommendation: dict[str, object], *, trigger_modes=None) -> str:
        """What this setting is on now, so a row that changes nothing shows it."""
        object_id = str(recommendation["object_id"])
        kind = str(recommendation.get("kind") or "single")
        if kind in {"seat_slot", "seat_review"}:
            if kind == "seat_review":
                return "Review"
            return "Set" if any(p["kind"] == kind and p["left"] == recommendation["seat_ref"]
                                and p["right"] == "slot:" + recommendation["source_id"]
                                for p in core.normalized_side_pairs(self.conversion.get("sidePairs"))) else "Not set"
        if kind == "trigger":
            key = recommendation.get("trigger_key")
            chosen = core.trigger_mode_map(self.conversion) if trigger_modes is None else trigger_modes
            current = chosen.get(tuple(key)) if isinstance(key, (tuple, list)) else None
            return mode_label(current) if current else "(prediction)"
        if kind == "texture":
            on = bool(self._get_part_setting(object_id, core.PART_TEXTURE_CORRECTION_KEY, False))
            return "On" if on else "Off"
        if kind == "steering":
            on = bool(self._get_part_setting(object_id, "steeringRef", False))
            return "Set" if on else "Not set"
        mode = str(self._get_part_setting(object_id, "mode", core.MODE_SKIP))
        source_id = str(recommendation.get("source_id") or "")
        if not source_id:
            return mode_label(mode)
        source_mode = str(self._get_part_setting(source_id, "mode", core.MODE_SKIP))
        return f"{mode_label(mode)} / {mode_label(source_mode)}"

    def _recommendation_click(self, event: tk.Event) -> str | None:
        tree = self.recommendation_tree
        if tree is None:
            return None
        if not self._tree_body_click(tree, event):
            return None
        item = tree.identify_row(event.y)
        column = tree.identify_column(event.x)
        if not item or self._tree_column_name(tree, column) != "apply":
            return None
        values = self._recommendation_row_values[item]
        if values[0] == "—":
            return "break"
        current = str(values[0])
        value = "N" if current == "Y" else "Y"
        self._recommendation_row_values[item] = (value, *values[1:])
        writer = self._recommendation_rows_writer
        if writer.pending:
            self._refresh_recommendation_rows()
        else:
            writer.invalidate((item,))
            tree.set(item, "apply", value)
        return "break"

    def _set_all_recommendations(self, selected: bool) -> None:
        tree = self.recommendation_tree
        if tree is None:
            return
        value = "Y" if selected else "N"
        for item, values in self._recommendation_row_values.items():
            if values[0] != "—":
                self._recommendation_row_values[item] = (value, *values[1:])
        self._refresh_recommendation_rows()

    def _apply_selected_recommendations(self) -> None:
        if self.context is None or self.recommendation_tree is None:
            return
        order = list(self.recommendation_tree.get_children())
        present = set(order)
        order.extend(item for item in self._recommendation_row_values if item not in present)
        selected_rows = [self.recommendation_rows[item] for item in order
                         if self._recommendation_row_values.get(item, ("N",))[0] == "Y"]
        if not selected_rows:
            self._show_error("No recommendations selected", "Select at least one recommendation to apply.")
            return

        summary = self._apply_recommendations(selected_rows)

        self._refresh_parts()
        self._refresh_slots()
        self._refresh_triggers()
        self._refresh_delta_label()
        self._refresh_variants()
        self._schedule_variant_detection()
        self._update_detail()
        self._close_recommendations_modal()
        self.status_var.set(summary)

    def _apply_recommendations(self, selected_rows: list[dict[str, object]]) -> str:
        """2026-09-09: Apply the same settings for manual review and new vehicle loads."""
        applied = 0
        equivalences = 0
        textures = 0
        triggers = 0
        steering = 0
        refused_origins = 0
        # 2026-11-07: Recommendation/table workers already recognize repaired
        # origins. Applying choices must not parse source geometry on Tk.
        cached_origins = getattr(getattr(self, "context", None), "_prop_origin_automatic_repairs", None)
        automatic_origins = cached_origins[1] if cached_origins is not None else {}
        # 2026-09-09: Texture rows follow their transforms so a mesh changed
        # to Mirror in this pass is editable when its texture row is reached.
        # 2026-11-05: The modal can be sorted independently of the algorithm's
        # order. Trigger inheritance must read the final applied host settings.
        ordered_rows = [row for row in selected_rows if row.get("kind") not in {"texture", "trigger", "seat_review"}]
        ordered_rows.extend(row for row in selected_rows if row.get("kind") == "texture")
        ordered_rows.extend(row for row in selected_rows if row.get("kind") == "trigger")
        for recommendation in ordered_rows:
            mode = recommendation["mode"]
            object_id = recommendation["object_id"]
            source_id = recommendation.get("source_id", "")
            kind = str(recommendation.get("kind") or "single")

            if kind == "seat_slot":
                core.set_side_pair(self.conversion, recommendation["seat_ref"], "slot:" + source_id, kind=kind)
                equivalences += 1
                continue
            if kind == "trigger":
                key = recommendation.get("trigger_key")
                if isinstance(key, (tuple, list)) and len(key) == 2:
                    offsets = {axis: recommendation.get("offset" if axis == "X" else "offset" + axis)
                               for axis in ("X", "Y", "Z")}
                    host = recommendation.get("host_id")
                    if mode in core.TRIGGER_OFFSET_MODES and host:
                        host_mode = self._get_part_setting(str(host), "mode", None)
                        compatible = host_mode == mode or host_mode not in core.MODE_CHOICES
                        if compatible:
                            # 2026-11-05: Mesh recommendations preserve unspecified
                            # manual offsets. A following trigger inherits that
                            # retained vector, including a Mirror's XYZ correction.
                            for axis in ("X", "Y", "Z"):
                                if offsets[axis] is None:
                                    field = "translateOffset" if axis == "X" else "translateOffset" + axis
                                    offsets[axis] = self._get_part_setting(str(host), field, None)
                    if mode == core.MODE_TRANSLATE and offsets["X"] == 0 and not any(offsets[axis] for axis in ("Y", "Z")):
                        mode = core.MODE_SKIP
                    core.set_trigger_mode(self.conversion, str(key[0]), key[1], mode,
                                          host=str(host) if mode == core.MODE_FOLLOW and host else None)
                    if mode in core.TRIGGER_OFFSET_MODES:
                        # 2026-11-05: Write extras first: an explicit X=0 is
                        # meaningful when Y/Z moves, and survives normalization
                        # only after those axes establish the nonzero vector.
                        for axis in ("Y", "Z", "X"):
                            core.set_trigger_offset(self.conversion, str(key[0]), key[1], offsets[axis], axis)
                    triggers += 1
                continue
            if kind == "texture":
                # Only ever proposed for a reflecting mode, but the mesh may
                # have been left on Skip because its own row was cleared, and
                # the parts table refuses Texture Fix there for good reason.
                if self._texture_correction_editable(object_id):
                    self._part_settings(object_id)[core.PART_TEXTURE_CORRECTION_KEY] = True
                    textures += 1
                continue
            if kind == "steering":
                self._set_single_steering_ref_value(object_id)
                steering += 1
                continue

            # 2026-11-04: Recommendations must preserve an explicit origin
            # repair; pairing it with another mesh is not a supported bake.
            if mode not in {core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR} and any(
                self._get_part_setting(mesh, "propOriginRepair", False) or mesh in automatic_origins
                for mesh in (object_id, source_id) if mesh
            ):
                refused_origins += 1
                continue

            if recommendation.get("equivalent") and source_id:
                core.set_side_pair(
                    self.conversion,
                    object_id,
                    source_id,
                    kind=str(recommendation.get("pair_kind") or "part"),
                )
                equivalences += 1
            if mode == core.MODE_MIRROR_STRUCTURAL and source_id:
                self._apply_structural_pair(object_id, source_id)
                applied += 2
            else:
                # A seat's mesh stays untransformed: the equivalent parts row
                # is what moves it across, so Skip also clears any structural
                # pair a previous pass left on the two meshes.
                self._apply_single_part_mode(object_id, mode)
                applied += 1
            if mode in {core.MODE_TRANSLATE, core.MODE_MIRROR}:
                if recommendation.get("reset_move_x"):
                    self._part_settings(object_id)["translateOffset"] = None
                for axis in ("X", "Y", "Z"):
                    offset = recommendation.get("offset" if axis == "X" else "offset" + axis)
                    if offset is not None:
                        field = "translateOffset" if axis == "X" else "translateOffset" + axis
                        self._part_settings(object_id)[field] = float(offset)

        parts_summary = [f"{applied} part setting(s)"]
        if equivalences:
            parts_summary.append(f"{equivalences} equivalent parts row(s)")
        if textures:
            parts_summary.append(f"{textures} texture fix(es)")
        if triggers:
            parts_summary.append(f"{triggers} trigger box(es)")
        if steering:
            parts_summary.append("the steering reference")
        summary = (
            f"Applied {len(ordered_rows) - refused_origins} recommendation(s) to "
            + ", ".join(parts_summary)
        )
        if refused_origins:
            summary += (
                f"; skipped {refused_origins} recommendation(s): "
                "the requested transform is unavailable for these meshes"
            )
        return summary

    def _apply_single_part_mode(self, object_id: str, mode: str) -> None:
        if self._prop_origin_repair_blocks_mode(object_id, mode):
            return
        settings = self._part_settings(object_id)
        if settings.get("mode") == core.MODE_MIRROR_STRUCTURAL:
            self._clear_structural_pair(object_id)
            settings = self._part_settings(object_id)
        settings["mode"] = mode
        settings["mirrorSource"] = None

    def _apply_structural_pair(self, object_id: str, source_id: str) -> None:
        if self._prop_origin_repair_blocks_pair(object_id, source_id):
            return
        self._clear_structural_pair(object_id)
        self._clear_structural_pair(source_id)
        settings = self._part_settings(object_id)
        source_settings = self._part_settings(source_id)
        settings["mode"] = core.MODE_MIRROR_STRUCTURAL
        settings["mirrorSource"] = source_id
        source_settings["mode"] = core.MODE_MIRROR_STRUCTURAL
        source_settings["mirrorSource"] = object_id
