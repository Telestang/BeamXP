"""2026-11-15: Catch discarded slot branches before generating a broken mod."""

import json
from types import SimpleNamespace

import pytest

from beamxp.jbeam_slot_schema import validate_slot_tables


@pytest.mark.parametrize('section, header, row', [
    ('slots', ['type', 'default', 'description'], ['seat', 'seat', 'Seat']),
    ('slots2', ['name', 'allowTypes', 'denyTypes', 'default', 'description'], ['seat', ['seat'], [], 'seat', 'Seat']),
])
def test_game_rejects_extra_options_cell_even_if_both_are_dictionaries(section, header, row):
    def text(values):
        return json.dumps({'parent': {section: [header, {'variables': {'$shared': 1}}, values]}})
    validate_slot_tables(text(row))
    validate_slot_tables(text([*row, {'variables': {'$isDriver': 'RHD'}}]))
    with pytest.raises(ValueError, match=rf'parent.{section} row 2 \(seat\).*discard this slot'):
        validate_slot_tables(text([*row, {'variables': {}}, {'variables': {'$isDriver': 'RHD'}}]))


def test_dictionary_header_cell_is_not_an_extra_options_column():
    validate_slot_tables(json.dumps({'parent': {'slots2': [
        ['name', 'allowTypes', 'denyTypes', 'default', 'description', 'variables'],
        ['seat', ['seat'], [], 'seat', 'Seat', {'$isDriver': 'RHD'}, {'coreSlot': True}],
    ]}}))


@pytest.mark.parametrize('prefix', [[], [{'variables': {'$shared': 1}}]])
def test_headerless_legacy_slots_validate_every_row_with_the_native_header(prefix):
    screen = ['digidash_screen_logic', 'digidash_screen_logic_bng', 'Screen', {'coreSlot': True}]
    validate_slot_tables(json.dumps({'gauge': {'slots': [*prefix, screen]}}))
    with pytest.raises(ValueError, match=r'gauge\.slots row .*\(digidash_screen_logic\).*at most 4'):
        validate_slot_tables(json.dumps({'gauge': {'slots': [*prefix, [*screen, {}]]}}))
    with pytest.raises(ValueError, match='invalid table header'):
        validate_slot_tables(json.dumps({'gauge': {'slots2': [*prefix, screen]}}))


def test_native_replay_rejects_the_slots_that_the_old_reader_accepted(tmp_path):
    from scripts.check_jbeam_structures import reload_generated

    (tmp_path / 'generated.jbeam').write_text(json.dumps({'parent': {'slots2': [
        ['name', 'allowTypes', 'denyTypes', 'default', 'description'],
        ['seat', ['seat'], [], 'seat', 'Seat', {'variables': {}}, {'variables': {'$isDriver': 'RHD'}}],
    ]}}))
    with pytest.raises(ValueError, match='discard this slot'):
        reload_generated(None, SimpleNamespace(jbeam_texts={}), tmp_path, 'config')
