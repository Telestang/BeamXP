from collections import Counter
from types import SimpleNamespace

import pytest

from beamxp.jbeam_structure_panels import DamagePanels, complete_panels


def row(section, index, *refs, **options):
    return SimpleNamespace(part="shell", section=section, key=("shell", section, index),
                           refs=refs, effective=options, raw=options)


@pytest.mark.parametrize("occupied", ["plain", "other_sensor", "named_mechanism"])
def test_stationary_glass_sensor_exchanges_complete_springs_and_opens_collision_skin(occupied):
    nodes = {name: SimpleNamespace(position=(x, y, z), part="shell") for name, x, y, z in (
        ("a", 1, 0, 0), ("b", 1, 1, 0), ("c", 1, 0, 1),
        ("x", -1, 0, 0), ("y", -1, 1, 0), ("z", -1, 0, 1))}
    mounts = dict(zip("abcxyz", "xyzabc"))
    sensor = row("beams", 1, "a", "b", deformGroup=["glassL", "both"], deformationTriggerRatio=.03)
    opposite = row("beams", 2, "x", "y", **{
        "plain": {}, "other_sensor": {"deformGroup": "radiator"}, "named_mechanism": {"name": "cylinder"},
    }[occupied])
    face = row("triangles", 1, "a", "b", "c")
    brace = row("beams", 3, "b", "c")
    panels = DamagePanels([sensor], [face, brace], {}, {"glassL": "glassR"})
    physical, mapping = [], {}
    edits = complete_panels(panels, [sensor, opposite, face, brace], physical, nodes, {}, (-1, 0), mapping,
                            {}, lambda n, *_: mounts[n], set(), Counter(shell=1))
    if occupied == "plain":
        assert edits == {sensor.key: {"deformGroup": ["glassR", "both"]}}
        assert {r.key for r in physical} == {sensor.key, opposite.key, face.key, brace.key}
        assert [mapping[n] for n in opposite.refs] == ["a", "b"]
        assert [mapping[n] for n in face.refs] == ["x", "y", "z"]
    else:
        assert edits is None
        assert physical == [] and mapping == {}
