"""2026-10-30: Every position index must agree on active SJSON node syntax."""
import pytest

from beamxp import hand_drive_core as core
from beamxp.core import mesh_resolution


@pytest.mark.parametrize("row,expected", [
    ('["t3l", 0.36, 2.448 0.9592]', (0.36, 2.448, 0.9592)),
    ('["srrl2r", -0.5058 0.631,1.514]', (-0.5058, 0.631, 1.514)),
    ('["n" /* ID */ 1e-2 -2.5 +3]', (0.01, -2.5, 3.0)),
])
def test_all_indexes_accept_engine_sjson_rows(row, expected):
    array = '[ ["id", "posX", "posY", "posZ"], ' + row + ' ]'
    resolved = list(core.iter_node_rows(array))
    shared = list(mesh_resolution.iter_node_rows(array))
    assert len(resolved) == len(shared) == 1
    assert resolved[0][1] == shared[0][1] == expected
    assert core.extract_node_positions_from_array(array) == {resolved[0][0]: expected}


def test_indexes_ignore_commented_nodes_and_decode_ids():
    array = r'''[
    // ["phantom", 9,9,9]
    ["a\"b", 1,2,3], /* ["hidden", 5,5,5] */ ["next" 4 5 6]
    ]'''
    expected = {'a"b': (1, 2, 3), 'next': (4, 5, 6)}
    assert core.extract_node_positions_from_array(array) == expected
    assert {n: p for n, p, _ in core.iter_node_rows(array)} == expected


@pytest.mark.parametrize("row", ['["n",true,2,3]', '["n",1,2,"3"]', '["n",1,2,3e999]', '["n",1,2,3junk]'])
def test_unresolved_or_invalid_coordinates_are_not_partial_numbers(row):
    assert list(core.iter_node_rows('[' + row + ']')) == []
    assert core.extract_node_positions_from_array('[' + row + ']') == {}


def test_variable_resolution_still_precedes_node_decoding():
    result = list(core.iter_node_rows('[["n", "$x", 2, 3]]', {'$x': 1.5}))
    assert result[0][1] == (1.5, 2, 3)
