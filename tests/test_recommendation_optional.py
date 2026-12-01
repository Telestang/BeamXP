"""2026-11-05: Optional transforms cannot borrow a raw or conflicting pose."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import recommendation_optional as optional
from beamxp.optional_fitments import FitmentInventory, FitmentWitness


def row(mesh, mode="mirror", source="", **extra):
    return {"kind": "pair" if source else "single", "object_id": mesh, "mode": mode,
            "source_id": source, "confidence": "med", "equivalent": bool(source), **extra}


def test_conflicting_equipped_positions_are_not_averaged():
    votes = {"lever": [("first", row("lever", "translate", offset=.4)),
                       ("second", row("lever", "translate", offset=.8))]}
    rows, conflicts = optional._merge_votes([], {"lever"}, votes, {}, set())
    assert not rows and "lever" in conflicts


def test_optional_pose_must_also_agree_with_a_fitted_skip():
    votes = {"lever": [("first", row("lever")), ("second", None)]}
    rows, conflicts = optional._merge_votes([], {"lever"}, votes, {}, set())
    assert not rows and "lever" in conflicts


def test_optional_pair_cannot_overwrite_an_active_source_assignment():
    active = [row("left", "mirrorStructural", "right")]
    votes = {"alternative": [("first", row("left", "mirrorStructural", "alternative"))]}
    rows, conflicts = optional._merge_votes(active, {"alternative"}, votes, {}, set())
    assert not rows and "alternative" in conflicts
    assert active[0]["source_id"] == "right"


def test_optional_pair_requires_reciprocal_consensus():
    paired = row("left", "mirrorStructural", "right")
    votes = {"left": [("one", paired)], "right": [("one", paired), ("two", None)]}
    rows, conflicts = optional._merge_votes([], {"left", "right"}, votes, {}, set())
    assert not rows and set(conflicts) == {"left", "right"}


def test_optional_pair_is_emitted_once_with_its_texture_rows():
    paired = row("left", "mirrorStructural", "right")
    votes = {mesh: [("one", paired)] for mesh in ("left", "right")}
    textures = {mesh: [row(mesh, kind="texture")] for mesh in votes}
    rows, conflicts = optional._merge_votes([], set(votes), votes, textures, set())
    assert not conflicts
    assert [r["kind"] for r in rows] == ["pair", "texture", "texture"]


def test_incomplete_or_unplaceable_mesh_never_uses_generic_preview():
    votes = {"lever": [("one", row("lever"))]}
    rows, conflicts = optional._merge_votes([], {"lever"}, votes, {}, {"lever"})
    assert not rows and not conflicts


def test_weaker_fitment_confidence_is_preserved():
    votes = {"lever": [("one", row("lever", confidence="high")),
                       ("two", row("lever", confidence="low"))]}
    rows, _ = optional._merge_votes([], {"lever"}, votes, {}, set())
    assert rows[0]["confidence"] == "low"


def test_global_host_mismatch_invalidates_dependent_chain():
    parent, child = row("panel"), row("button")
    requirements = {"panel": {"dash": {optional._signature(row("dash"), "dash")}},
                    "button": {"panel": {optional._signature(parent, "panel")}}}
    conflicts = {}
    result = optional._accepted_dependencies([row("dash", "skip")], [parent, child], requirements, conflicts)
    assert not result and set(conflicts) == {"panel", "button"}


def test_missing_reference_does_not_turn_an_unknown_move_into_zero():
    result, conflicts = optional._merge_votes([], {"lever"}, {"lever": [("one", row("lever", "translate"))]}, {}, set())
    assert not result and "lever" in conflicts


def test_entrypoint_expands_optional_scope_and_passes_only_resolved_meshes():
    context = SimpleNamespace(variants={"base": object()}, objects={}, part_body_index={})
    witness = FitmentWitness("fitted", "base", {}, {}, frozenset({"lever", "unplaced"}), {})
    private = SimpleNamespace()
    resolved = SimpleNamespace(context=private, config_name="fitted", meshes=frozenset({"dash", "lever"}),
                               boxes=(), unresolved={"unplaced": "missing source frame"})
    calls = []
    published = []
    context._recommendation_active_ready = lambda rows: published.append(list(rows))

    def recommend(ctx, ids, names, boxes, **options):
        calls.append((ctx, ids, names))
        if ctx is private:
            assert published == [[row("dash")]]
            assert options["target_ids"] == {"lever"}
            assert options["seed_rows"] == [row("dash")]
            assert options["trigger_keys"] == set()
        return [row("dash")] if ctx is context else [row("lever")]

    with patch.object(optional.inactive_parts, "inventory", return_value={
            "meshes": ("lever", "unplaced"), "unavailable": ("unused_button",)}), \
         patch.object(optional, "optional_fitments", return_value=FitmentInventory((witness,))), \
         patch.object(optional, "fitment_context", return_value=resolved):
        result = optional.include_optional_recommendations(
            core, context, ["dash", "unplaced", "unused_button"], ("base",), [], recommend)
    assert [r["object_id"] for r in result] == ["dash", "lever"]
    assert published == [[row("dash")]]
    assert calls == [(context, ["dash"], ("base",)), (private, ["dash", "lever"], ("fitted",))]
    assert context._recommendation_optional_summary["unresolved"] == {"unplaced": "missing source frame"}


def test_ambiguous_mounts_do_not_repeat_full_geometry_analysis():
    from beamxp.hand_drive_ui import recommendation_workers

    context = SimpleNamespace(variants={"base": object()}, objects={}, part_body_index={})
    witness = FitmentWitness("fitted", "base", {}, {}, frozenset({"cargo"}), {})
    inventory = FitmentInventory((witness,), {"cargo": "Multiple distinct compatible mounting paths."})
    with patch.object(optional.inactive_parts, "inventory", return_value={"meshes": ("cargo",)}), \
         patch.object(optional, "optional_fitments", return_value=inventory), \
         patch.object(optional, "fitment_context") as placement, \
         patch.object(recommendation_workers, "fitted_results", wraps=recommendation_workers.fitted_results) as worker:
        rows = optional.include_optional_recommendations(core, context, ["dash"], ("base",), [], lambda *_: [])
    placement.assert_not_called()
    assert worker.call_args.args[2] == []
    assert rows == []
    assert "cargo" in context._recommendation_optional_summary["unresolved"]
    assert context._recommendation_optional_summary["fitments"] == [
        {"id": "fitted", "base_config": "base", "targets": ["cargo"], "positioned": [], "overrides": {}}]


def test_private_fitted_context_does_not_expand_optional_inventory_again():
    context = SimpleNamespace(variants={"base": object()}, _recommendation_fitment_source=True)
    expected = [row("lever")]
    with patch.object(optional.inactive_parts, "inventory", side_effect=AssertionError("recursive fitment expansion")):
        result = optional.include_optional_recommendations(core, context, ["lever"], ("base",), [], lambda *_: expected)
    assert result is expected


def test_new_optional_trigger_follows_consistent_host_and_never_replaces_active_key():
    context = SimpleNamespace(variants={"base": object()}, objects={}, part_body_index={})
    witness = FitmentWitness("fitted", "base", {}, {}, frozenset({"lever"}), {})
    keys = [("old", (0, 0, 0)), ("new", (1, 0, 0))]
    private = SimpleNamespace()
    resolved = SimpleNamespace(context=private, config_name="fitted", meshes=frozenset({"lever"}),
                               boxes=tuple({"key": key} for key in keys), unresolved={})

    def recommend(ctx, *_, **_options):
        if ctx is context:
            return []
        return [row("lever"), *(row(key[0], kind="trigger", trigger_key=key, host_id="lever") for key in keys)]

    with patch.object(optional.inactive_parts, "inventory", return_value={"meshes": ("lever",)}), \
         patch.object(optional, "optional_fitments", return_value=FitmentInventory((witness,))), \
         patch.object(optional, "fitment_context", return_value=resolved):
        result = optional.include_optional_recommendations(core, context, ["dash"], ("base",), [{"key": keys[0]}], recommend)
    assert [r["object_id"] for r in result] == ["lever", "new"]


@pytest.mark.parametrize("unknown_delta", [False, True])
def test_optional_trigger_rejects_changed_global_host_or_unknown_delta(unknown_delta):
    context = SimpleNamespace(variants={"base": object()}, objects={}, part_body_index={})
    witness = FitmentWitness("fitted", "base", {}, {}, frozenset({"lever"}), {})
    private = SimpleNamespace()
    key = ("new", (1, 0, 0))
    resolved = SimpleNamespace(context=private, config_name="fitted", meshes=frozenset({"dash", "lever"}),
                               boxes=({"key": key},), unresolved={})

    def recommend(ctx, *_, **_options):
        if ctx is context:
            return [row("dash", "skip")]
        trigger = row("new", "translate" if unknown_delta else "mirror", kind="trigger", trigger_key=key,
                      host_id=None if unknown_delta else "dash")
        return [row("dash"), row("lever"), trigger]

    with patch.object(optional.inactive_parts, "inventory", return_value={"meshes": ("lever",)}), \
         patch.object(optional, "optional_fitments", return_value=FitmentInventory((witness,))), \
         patch.object(optional, "fitment_context", return_value=resolved):
        result = optional.include_optional_recommendations(core, context, ["dash"], ("base",), [], recommend)
    assert not any(r["kind"] == "trigger" for r in result)
    assert context._recommendation_optional_summary["trigger_conflicts"] == [key]
