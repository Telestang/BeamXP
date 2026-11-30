"""2026-11-14: Explain failed mount searches without broadening node evidence."""

from types import SimpleNamespace

import pytest

from beamxp.jbeam_structure_attachments import attachment_mapping
from beamxp.jbeam_structure_diagnostics import collect


def node(x, *, part='frame', weight=10):
    return SimpleNamespace(position=(x, 0., 0.), part=part, groups={'mount'}, effective={'nodeWeight': weight})


def rejected(extra=(), *, transform=(-1., 0.), source_x=1.):
    nodes = {'moving': node(1., part='mechanism'), 'anchor': node(source_x), **dict(extra)}
    row = SimpleNamespace(part='mechanism', section='beams', refs=('moving', 'anchor'),
                          key=('mechanism', 'beams', 1), index=1, effective={})
    with collect():
        mapping, reason, evidence = attachment_mapping(nodes, [row], {'moving'}, transform)
    assert mapping is None and not evidence
    # 2026-11-14: Counterpart candidates are explanatory, never extra red nodes.
    assert set(reason.nodes) == {'moving', 'anchor'}
    assert reason.rows == (row.key,)
    return str(reason)


def test_missing_counterpart_identifies_nearest_original_node_and_distance_limit():
    reason = rejected(source_x=-.199)
    assert 'anchor (frame)' in reason
    assert 'no compatible node within 200.0 mm' in reason
    assert 'anchor (original attachment)' in reason
    assert '398.0 mm' in reason
    assert 'ambiguous' not in reason


def test_incompatible_nearby_node_is_not_reported_as_a_matching_candidate():
    reason = rejected({'different_weight': node(-1., weight=50)}.items())
    assert 'different_weight' not in reason
    assert '2000.0 mm' in reason


@pytest.mark.parametrize('transform', [(-1., 0.), (1., -2.2)])
def test_coincident_candidates_are_distinguished_from_a_missing_counterpart(transform):
    reason = rejected({'b': node(-1.), 'a': node(-1.)}.items(), transform=transform)
    assert 'ambiguous destination' in reason
    assert '2 equivalent nodes within 1.0 mm: a, b' in reason
    assert 'no compatible node' not in reason


def test_candidate_list_is_bounded_but_reports_the_full_count():
    reason = rejected({f'candidate{n}': node(-1.) for n in range(8)}.items())
    assert '8 equivalent nodes' in reason
    assert 'candidate0, candidate1, candidate2 (+5 more)' in reason


def test_nearest_candidate_tie_reports_distances_and_required_margin():
    reason = rejected({'closer': node(-.95), 'runner_up': node(-.94)}.items())
    assert 'ambiguous nearest candidates' in reason
    assert 'closer (50.0 mm)' in reason and 'runner_up (60.0 mm)' in reason
    assert '10.0 mm' in reason and 'at least 20.0 mm' in reason


def test_reciprocal_failure_names_the_wrong_reverse_match():
    reason = rejected({'target': node(-.95), 'other_anchor': node(.95)}.items())
    assert 'target is not a reciprocal match' in reason
    assert 'reverse match is other_anchor, not anchor' in reason


def test_reciprocal_failure_explains_an_ambiguous_reverse_search():
    reason = rejected({'target': node(-.95), 'other_anchor': node(1.01)}.items())
    assert 'target is not a reciprocal match' in reason
    assert 'reverse search failed' in reason
    assert 'ambiguous nearest candidates' in reason
    assert 'anchor (50.0 mm)' in reason and 'other_anchor (60.0 mm)' in reason


def test_same_side_move_explains_why_approximate_opposite_mounts_are_not_used():
    reason = rejected(transform=(1., .1))
    assert 'no equivalent node within 1.0 mm of the translated destination' in reason
    assert 'does not cross the vehicle centreline' in reason
    assert 'ambiguous' not in reason


def test_approximate_mount_reports_connectivity_as_a_separate_failure():
    reason = rejected({'target': node(-.95)}.items())
    assert 'anchor (frame)' in reason and 'target' in reason
    assert '0 matching fixed connections; at least 2 are required' in reason


def test_build_and_diagnostic_callers_receive_identical_explanation():
    nodes = {'moving': node(1., part='mechanism'), 'anchor': node(-.199)}
    row = SimpleNamespace(part='mechanism', section='beams', refs=('moving', 'anchor'),
                          key=('mechanism', 'beams', 1), index=1, effective={})
    _, ordinary, _ = attachment_mapping(nodes, [row], {'moving'}, (-1., 0.))
    assert type(ordinary) is str
    assert ordinary == rejected(source_x=-.199)
