"""2026-11-15: Pending textures follow actual edits, including rapid changes."""

import copy
import json
from types import SimpleNamespace

from beamxp.preview_texture_edits import pending_meshes, pending_recipe_meshes


def scene():
    return SimpleNamespace(texture_payload={
        'dae_files': [{'zip': 'car.zip', 'dae_path': 'car.dae'}],
        'instances': [{'mesh': name, 'dae': 0, 'node': name, 'mode': 'mirror', 'matrix': [1, 2, 3]}
                      for name in ('dash', 'switch', 'door')],
        'texture_correction_meshes': ['dash'], 'appearance': {'skin': 'plain'},
    })


def test_transform_and_texture_edits_accumulate_without_greying_neighbours():
    first = scene()
    second = copy.deepcopy(first)
    second.texture_payload['instances'][1]['mode'] = 'skip'
    pending = pending_meshes(first, second)
    assert pending == {'switch'}
    third = copy.deepcopy(second)
    third.texture_payload['texture_correction_meshes'].append('door')
    assert pending_meshes(second, third, pending) == {'switch', 'door'}
    assert pending_meshes(third, third, ()) == set()
    assert pending_meshes(first, second, None) is None


def test_source_indices_are_not_edits_but_changed_sources_are():
    first = scene()
    second = copy.deepcopy(first)
    second.texture_payload['dae_files'].insert(0, {'zip': 'other.zip', 'dae_path': 'car.dae'})
    for instance in second.texture_payload['instances']:
        instance['dae'] += 1
    assert pending_meshes(first, second) == set()
    second.texture_payload['instances'][1]['dae'] = 0
    assert pending_meshes(first, second) == {'switch'}


def test_cold_scene_and_changed_appearance_wait_for_all_textures():
    first = scene()
    assert pending_meshes(None, first) is None
    second = copy.deepcopy(first)
    second.texture_payload['appearance']['skin'] = 'new'
    assert pending_meshes(first, second) is None


def test_recipe_mask_is_immediate_and_accumulates_until_completion():
    def snapshot(parts, config='standard'):
        return json.dumps({'config': config, 'conversion': {'parts': parts, 'triggers': {}}})
    first = snapshot({'switch': {'mode': 'mirror'}, 'dash': {'mode': 'mirror'}})
    second = snapshot({'switch': {'mode': 'skip'}, 'dash': {'mode': 'mirror'}})
    third = snapshot({'switch': {'mode': 'skip'}, 'dash': {'mode': 'mirror', 'textureFix': True}})
    assert pending_recipe_meshes(first, second) == {'switch'}
    assert pending_recipe_meshes(second, third, {'switch'}) == {'switch', 'dash'}
    assert pending_recipe_meshes(first, snapshot({}, 'jato')) is None
