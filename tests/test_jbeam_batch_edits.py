"""2026-11-09: Batched section edits preserve serial text and callback semantics."""

from unittest.mock import Mock, patch

import pytest

from beamxp import transform_helpers as th


def sequential(text, transforms):
    for key, transform in transforms:
        text = th.replace_array_region(text, key, transform)
    return text


def test_disjoint_and_repeated_edits_preserve_order_comments_and_unedited_bytes():
    source = '''{"part": {\r
    // "props": ["retired"]\r
    "nodes": [["id"], ["n1", {"note":"a ] and // in a string"}]],\r
    "props":, [ /* keep */ ["func", "mesh"] ],\r
    "slots": [["type"], ["seat", "default"]] /* tail */\r
}}'''

    def edits(calls):
        def change(key, old, new):
            def apply(text):
                calls.append((key, text))
                return text.replace(old, new)
            return key, apply
        return [change("props", "mesh", "longer_mesh"), change("nodes", "n1", "n2"),
                change("props", "longer_mesh", "final_mesh"), change("missing", "x", "y"),
                change("slots", "default", "converted")]

    expected_calls, actual_calls = [], []
    expected = sequential(source, edits(expected_calls))
    with patch.object(th, "mask_comments_preserve_offsets", wraps=th.mask_comments_preserve_offsets) as mask:
        actual = th.replace_array_regions(source, edits(actual_calls))
    assert actual == expected
    assert actual_calls == expected_calls
    assert [call.args[0] for call in mask.call_args_list].count(source) == 1
    assert '// "props": ["retired"]\r\n' in actual
    assert "/* keep */" in actual and "/* tail */\r\n" in actual


@pytest.mark.parametrize("source,operations", [
    ('{"a":[{"b":[1]}],"b":[2]}', [("a", "1", "3"), ("b", "3", "4")]),
    ('{"a":[1],"b":[2]}', [("a", "[1]", '[{"b":[3]}]'), ("b", "3", "4")]),
    ('{"a":[1]}', [("a", "[1]", '[{"b":[3]}]'), ("b", "3", "4")]),
    ('{"a":[1],"a":[2]}', [("a", "[1]", "null"), ("a", "2", "3")]),
    ('{"a":[1],"b":[2]}', [("a", "[1]", "[1] /*"), ("b", "2", "3")]),
    ('{"a":[1],"b":[2]}', [("a", "[1]", '["oops'), ("b", "2", "3")]),
    ('{"a":[1],"b":[2]}', [("b", "[2]", '[{"a":[3]}]'), ("a", "1", "4")]),
    ('{"a":[1],"b":[2]}', [("a", "[1]", '[/* "b":[9] */ 3]'), ("b", "2", "4")]),
    ('{"a":[1],"b":[2]}', [("a", "[1]", '["escaped \\" quote and ]"]'), ("b", "2", "3")]),
])
def test_structural_edits_and_nested_scopes_fall_back_without_repeating_callbacks(source, operations):
    def execute(function):
        calls = []

        def callback(index, old, new):
            def change(text):
                calls.append((index, text))
                return text.replace(old, new)
            return change

        transforms = [(key, callback(index, old, new)) for index, (key, old, new) in enumerate(operations)]
        try:
            result = function(source, transforms)
        except ValueError as exc:
            result = str(exc)
        return result, calls

    assert execute(th.replace_array_regions) == execute(sequential)


def test_later_malformed_array_raises_after_prior_callbacks():
    source = '{"a":[1],"b":[2'
    calls = []
    with pytest.raises(ValueError, match="Unclosed"):
        th.replace_array_regions(source, [("a", lambda text: calls.append(text) or text), ("b", str)])
    assert calls == ["[1]"]


def test_unchanged_and_missing_sections_do_not_run_unrelated_callbacks():
    source = '{"a":[1]} // "b": [2]'
    callback = Mock(side_effect=AssertionError("commented/missing section"))
    assert th.replace_array_regions(source, [("b", callback), ("c", callback)]) == source
    assert th.replace_array_regions(source, []) is source
    assert th.replace_array_regions(source, [("a", str), ("a", str)]) is source


def test_callback_exception_is_not_retried():
    callback = Mock(side_effect=ValueError("callback failed"))
    with pytest.raises(ValueError, match="callback failed"):
        th.replace_array_regions('{"a":[1],"b":[2]}', [("a", callback), ("b", str)])
    callback.assert_called_once_with("[1]")
