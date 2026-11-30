"""2026-11-09: Finished outputs and dependent config checkpoints survive reuse."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import deepcopy
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp import prepared_generation as cache
from beamxp.core.models import BakedMeshSpec


def example(tmp_path):
    context = SimpleNamespace(project_dir=tmp_path, source_zip=tmp_path / "source.zip", objects={})
    context.source_zip.write_bytes(b"source")
    conversion = {"parts": {"mesh": {"mode": "mirror"}}, "variants": {"a": {}, "b": {}}}
    inputs = SimpleNamespace(**{name: {} for name in (
        "object_modes", "structural_sources", "node_mirror_map", "translate_magnitudes",
        "translated_prop_meshes", "translated_flexbody_meshes", "mirrored_prop_meshes",
        "mirror_position_prop_meshes", "mirror_position_flexbody_meshes", "structural_prop_meshes",
        "authored_groups", "slot_pair_plans")},
        variant_targets={"a": "rhd", "b": "rhd"}, generated_variant_targets={"a": "rhd", "b": "rhd"})
    calls = []

    def generate(context, output, conversion, *_args, exhaust_generated_daes, generation_cache, check):
        baked = _args[-3]
        state = {"parts": {}, "configs": [], "seen": set(), "baked": baked,
                 "exhaust_generated_daes": exhaust_generated_daes}
        for name, hand in generation_cache.configurations(inputs.variant_targets, state):
            calls.append(name)
            state["parts"][name] = str(conversion["variants"].get(name))
            state["configs"].append(name)
            state["seen"].add(name)
            baked.append(BakedMeshSpec(name, name, name + "_baked", hand, "mirror", [[1.]], True))
            path = output / (name + ".dae")
            path.write_bytes(name.encode())
            exhaust_generated_daes.append(path)
        check()
        for name in state["configs"]:
            (output / (name + ".pc")).write_text(state["parts"][name])
            (output / ("info_" + name + ".json")).write_text("{}")
        (output / "parts.jbeam").write_text(str(sorted(state["seen"])))
        return state["configs"]

    core = SimpleNamespace(write_generated_jbeam_and_configs=Mock(side_effect=generate))
    return context, conversion, inputs, core, calls


def test_completed_bundle_reuses_and_materializes_isolated_outputs(tmp_path):
    context, conversion, inputs, core, calls = example(tmp_path)
    events = []
    record = cache.prepare_generation(core, context, conversion, inputs, progress=events.append)
    assert calls == ["a", "b"]
    assert events[-1]["current"] == events[-1]["total"] == 2
    core.write_generated_jbeam_and_configs.side_effect = AssertionError("must reuse")
    conversion["parts"]["mesh"]["viewerVisible"] = False
    conversion["variants"]["a"].update(registration="NEW 42", plate={"mode": "off"})
    conversion["defaultRegistration"] = "VEHICLE"
    warm = cache.prepare_generation(core, context, conversion, inputs)
    assert warm == record == cache.load_generation(context, conversion, inputs)
    baked, exhaust = [], []
    output = tmp_path / "build"
    assert cache.materialize_generation(warm, output, baked, exhaust) == ["a", "b"]
    assert exhaust == [output / "a.dae", output / "b.dae"]
    assert all(path.exists() for path in exhaust)
    baked[0].placement_matrix[0][0] = 999
    (output / "a.pc").write_text("build mutates this")
    assert warm["baked_specs"][0].placement_matrix == [[1.]]
    assert cache.load_generation(context, conversion, inputs)["files"]["a.pc"] == b"{}"


def test_background_preparation_skips_physics_and_generation_for_finished_bundle(tmp_path, monkeypatch):
    from beamxp import hand_drive_core as production_core
    from beamxp.conversion_preparation import prepare_conversion

    context, conversion, inputs, core, _ = example(tmp_path)
    conversion["fixJbeamStructures"] = True
    inputs.texture_correction_source_ids = set()
    record = cache.prepare_generation(core, context, conversion, inputs)
    monkeypatch.setattr("beamxp.prepared_build.prepare_inputs", Mock(return_value=(inputs, {"key": "inputs"})))
    forbidden = Mock(side_effect=AssertionError("finished work repeated"))
    monkeypatch.setattr("beamxp.jbeam_preparation.prepare_jbeam_revision", forbidden)
    monkeypatch.setattr(production_core, "write_generated_jbeam_and_configs", forbidden)
    result = prepare_conversion(context, conversion, Event(), lambda _: None)
    assert result["buildPreparation"]["generationKey"] == record["key"]
    forbidden.assert_not_called()


@pytest.mark.parametrize("change", ["source", "mode", "offset", "trigger", "targets", "plan", "version"])
def test_relevant_changes_invalidate_finished_generation(tmp_path, monkeypatch, change):
    context, conversion, inputs, core, _ = example(tmp_path)
    cache.prepare_generation(core, context, conversion, inputs)
    if change == "source":
        context.source_zip.write_bytes(b"new source")
    elif change == "mode":
        conversion["parts"]["mesh"]["mode"] = "skip"
    elif change == "offset":
        inputs.translate_magnitudes["mesh"] = (0, .01, .02)
    elif change == "trigger":
        conversion["triggers"] = {"button": "mirror"}
    elif change == "targets":
        inputs.variant_targets.pop("b")
    elif change == "plan":
        inputs.slot_pair_plans["b"] = {"left": "right"}
    else:
        monkeypatch.setattr(cache, "VERSION", cache.VERSION + 1)
    assert cache.load_generation(context, conversion, inputs) is None


@pytest.mark.parametrize("changed, expected", [("b", ["b"]), ("a", ["a", "b"])])
def test_config_checkpoints_preserve_shared_prefix_dependencies(tmp_path, changed, expected):
    context, conversion, inputs, core, calls = example(tmp_path)
    cache.prepare_generation(core, context, conversion, inputs)
    calls.clear()
    conversion["variants"][changed]["setting"] = "changed"
    result = cache.prepare_generation(core, context, conversion, inputs)
    assert calls == expected
    assert result["configs"] == ["a", "b"]
    assert len(result["baked_specs"]) == len(result["exhaust"]) == 2
    assert result["files"][changed + ".pc"] == b"{'setting': 'changed'}"


def test_corrupt_final_bundle_recovers_from_checkpoints(tmp_path):
    context, conversion, inputs, core, calls = example(tmp_path)
    first = cache.prepare_generation(core, context, conversion, inputs)
    (tmp_path / "prepared/generation" / (first["key"] + ".pickle")).write_bytes(b"partial")
    calls.clear()
    second = cache.prepare_generation(core, context, conversion, inputs)
    assert calls == []
    assert second["checkpoints"] == {"reused": 2, "computed": 0}
    assert second["files"] == first["files"]
    assert second["baked_specs"] == first["baked_specs"]


def test_cancelled_config_does_not_publish_and_completed_prefix_survives(tmp_path):
    context, conversion, inputs, core, calls = example(tmp_path)

    def check():
        if calls == ["a", "b"]:
            raise CancelledError()

    with pytest.raises(CancelledError):
        cache.prepare_generation(core, context, conversion, inputs, check=check)
    assert cache.load_generation(context, conversion, inputs) is None
    calls.clear()
    record = cache.prepare_generation(core, context, conversion, inputs)
    assert calls == ["b"]
    assert record["checkpoints"] == {"reused": 1, "computed": 1}


def test_source_changed_while_generating_is_not_published(tmp_path):
    context, conversion, inputs, core, calls = example(tmp_path)

    def check():
        if calls:
            context.source_zip.write_bytes(b"changed")

    with pytest.raises(RuntimeError, match="inputs changed"):
        cache.prepare_generation(core, context, conversion, inputs, check=check)
    assert not list((tmp_path / "prepared").rglob("*.pickle"))


def test_concurrent_preparations_join_one_generation(tmp_path):
    context, conversion, inputs, core, calls = example(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(cache.prepare_generation, core, context, conversion, inputs) for _ in range(2)]
        first, second = [future.result(timeout=20) for future in futures]
    assert first == second
    assert calls == ["a", "b"]
    assert core.write_generated_jbeam_and_configs.call_count == 1


def test_finalization_failure_retains_checkpoints_and_releases_workspace(tmp_path):
    context, conversion, inputs, core, calls = example(tmp_path)
    generate = core.write_generated_jbeam_and_configs.side_effect

    def fail(*args, **kwargs):
        generate(*args, **kwargs)
        raise RuntimeError("failed finalization")

    core.write_generated_jbeam_and_configs.side_effect = fail
    with pytest.raises(RuntimeError, match="failed finalization") as retained_error:
        cache.prepare_generation(core, context, conversion, inputs)
    assert cache.load_generation(context, conversion, inputs) is None
    calls.clear()
    core.write_generated_jbeam_and_configs.side_effect = generate
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(cache.prepare_generation, core, context, conversion, inputs).result(timeout=20)
    assert retained_error.value is not None
    assert calls == []
    assert result["checkpoints"] == {"reused": 2, "computed": 0}


def test_removed_config_does_not_leave_its_files_or_sharing_state(tmp_path):
    context, conversion, inputs, core, calls = example(tmp_path)
    cache.prepare_generation(core, context, conversion, inputs)
    inputs.variant_targets.pop("b")
    inputs.generated_variant_targets.pop("b")
    calls.clear()
    result = cache.prepare_generation(core, context, conversion, inputs)
    assert calls == []
    assert result["configs"] == ["a"]
    assert result["exhaust"] == ["a.dae"]
    assert [spec.configured_mesh for spec in result["baked_specs"]] == ["a"]
    assert "b.pc" not in result["files"] and "b.dae" not in result["files"]
    assert result["files"]["parts.jbeam"] == b"['a']"


def test_pruning_bounds_cache_and_preserves_current_and_unrelated_files(tmp_path):
    current = "0" * 64
    for index in range(4):
        (tmp_path / f"{index:064x}.pickle").write_bytes(b"12345")
    unrelated = tmp_path / "notes.pickle"
    unrelated.write_bytes(b"keep")
    cache._prune(tmp_path, current, limit=2, budget=5)
    assert (tmp_path / (current + ".pickle")).exists()
    assert unrelated.read_bytes() == b"keep"
    assert len(list(tmp_path.glob("*.pickle"))) == 2


@pytest.mark.parametrize("change", ["escape", "missing_config", "missing_exhaust", "bad_spec"])
def test_invalid_bundle_cannot_be_materialized(tmp_path, change):
    context, conversion, inputs, core, _ = example(tmp_path)
    record = deepcopy(cache.prepare_generation(core, context, conversion, inputs))
    if change == "escape":
        record["files"]["../outside"] = b"bad"
    elif change == "missing_config":
        record["files"].pop("info_a.json")
    elif change == "missing_exhaust":
        record["exhaust"].append("missing.dae")
    else:
        record["baked_specs"].append("bad")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Incomplete"):
        cache.materialize_generation(record, output, [], [])
    assert not output.exists()
