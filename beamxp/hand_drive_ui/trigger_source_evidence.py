"""2026-11-11: Reuse source trigger evidence for identical resolved frames."""

from functools import lru_cache

from .shared import core


@lru_cache(maxsize=4096)
def _trigger_sections(body):
    # 2026-11-11: The placement reader consumes only these sections. Ignore
    # unrelated source edits in its key, preserving section and row order.
    return "{" + ",".join(f'"{section}":{array}' for section in core.TRIGGER_SECTIONS
                           if (array := core.transform_helpers.extract_named_array(body, section))) + "}"


@lru_cache(maxsize=4096)
def _trigger_metadata(body):
    rows = tuple(core.iter_trigger_rows(body))
    twinned = frozenset(core.twinned_trigger_ids(entry[0] for entry in rows))
    refs = tuple((entry[0], entry[4][0] if entry[4] else "") for entry in rows)
    nodes = tuple(sorted({node for entry in rows for node in entry[4]}))
    return twinned, refs, nodes


@lru_cache(maxsize=4096)
def _trigger_placements(body, positions):
    # 2026-11-11: events.lua/processTriggers places resolved rows using their
    # ref-node frames. Reuse the existing reader with exactly those nodes,
    # including absent references; no rounding or group-centroid substitute.
    return tuple(core.authored_trigger_placements(body, dict(positions)).items())


def trigger_source_evidence(body, positions):
    body = _trigger_sections(body)
    twinned, refs, nodes = _trigger_metadata(body)
    if not refs:
        return twinned, refs, ()
    frame = tuple((node, tuple(positions[node])) for node in nodes if node in positions)
    return twinned, refs, _trigger_placements(body, frame)
