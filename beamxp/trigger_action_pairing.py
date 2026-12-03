"""Match complete input bindings of fitted controls whose lateral order reverses."""
import math
import re
from collections import defaultdict
from itertools import product
from typing import NamedTuple

from beamxp.trigger_action_features import (
    action_signature,
    mirror_horizontal_signature,
    native_mirror_target,
)


class Control(NamedTuple):
    owner: str
    section: str
    trigger: str
    label: str
    inputs: dict


_WORDS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+|[A-Z]+")
_SIDES = {word: opposite for a, b in (("left", "right"), ("l", "r"), ("fl", "fr"), ("rl", "rr"),
                                       ("lh", "rh"), ("lhs", "rhs"))
          for word, opposite in ((a, b), (b, a))}
_LITERAL = r"""(?:'[^'\\\n]*'|"[^"\\\n]*"|[-+]?\d+(?:\.\d+)?|true|false|nil|VALUE)"""
_CALL = re.compile(rf"\s*[A-Za-z_]\w*(?:\s*[.:]\s*[A-Za-z_]\w*)*\s*\(\s*"
                   rf"(?:{_LITERAL}(?:\s*,\s*{_LITERAL})*)?\s*\)\s*;?\s*")


def _opposite_name(name):
    def swap(match):
        word = match[0]
        other = _SIDES.get(word.lower())
        if other is None:
            return word
        return other.upper() if word.isupper() else other.capitalize() if word.istitle() else other

    return _WORDS.sub(swap, name)


def _exchanged(a, b):
    return isinstance(a, str) and isinstance(b, str) and a != b and _opposite_name(a) == b


def _direction_names(left, right, first, second, a, b):
    # 2026-12-02: For custom scripts the physical pair and the author's own
    # action/trigger designations corroborate the actual handler difference.
    # The scripts are compared as data. Only their existing links are exchanged.
    if (not a or not b or a.get("ctx", "vlua") != b.get("ctx", "vlua")
            or not _exchanged(first.target, second.target)
            or not (_exchanged(left.trigger, right.trigger) or _exchanged(left.label, right.label)
                    or _exchanged(a.get("title"), b.get("title")))):
        return False
    names = (first.target, left.trigger, left.label, a.get("title", ""))
    # 2026-12-02: L/R alone can mean low and reverse. Opaque actions need a
    # second source of meaning beyond the physical drawing and a single letter.
    return any(w.lower() in _SIDES and len(w) > 1 for s in names if isinstance(s, str) for w in _WORDS.findall(s))


def _authored_pair(left, right, first, second, a, b, targets):
    if not _direction_names(left, right, first, second, a, b):
        return False
    phases = {key for action in (a, b) for key in action if key.startswith("on") and action[key]}
    if not phases or not phases <= {"onUp", "onDown", "onChange"}:
        return False
    if (all(isinstance(action.get(k), str) and _CALL.fullmatch(action[k]) for action in (a, b) for k in phases)
            and all(a[k] == b[k] or _exchanged(a[k], b[k]) for k in phases) and any(a[k] != b[k] for k in phases)):
        return True
    # 2026-12-02: A shared selector can have opaque numeric device indexes. An authored
    # bilateral designation anchors their meaning; a numeric index alone cannot.
    lhs, rhs = action_signature(a), action_signature(b)
    if not lhs or not rhs or lhs[0] != rhs[0] or lhs[0] not in targets.shared or len(lhs[1]) != len(rhs[1]):
        return False
    if (all(x[:3] == y[:3] and x[4] == y[4] and (x[3] == y[3] or _exchanged(x[3], y[3]))
            for x, y in zip(lhs[1], rhs[1])) and lhs != rhs):
        return True
    differences = set()
    for x, y in zip(lhs[1], rhs[1]):
        if x[:-1] != y[:-1] or len(x[-1]) != len(y[-1]):
            return False
        diff = [(i, v, w) for i, (v, w) in enumerate(zip(x[-1], y[-1])) if v != w]
        if len(diff) > 1 or any(v[0] != w[0] for _, v, w in diff):
            return False
        differences.update((v, w) for _, v, w in diff)
    return len(differences) == 1


def _compatible(index, left, right, *, on_panel):
    if left.inputs.keys() != right.inputs.keys():
        return False
    changed = False
    for key, a in left.inputs.items():
        b = right.inputs[key]
        if a.routing != b.routing:
            return False
        if a.target == b.target:
            continue
        sa, sb = index.signature(a), index.signature(b)
        if not (sa is not None and sb == (sa[1], sa[0], sa[2])):
            # 2026-12-02: A control pad can adjust one of two fitted devices.
            # Same-device left/right operations still need the author's direction evidence.
            if (sa is None) != (sb is None) or (sa is not None and sa[0] != sb[0]):
                return False
            first, second = index.action(a), index.action(b)
            if not on_panel:
                return False
            if native_mirror_target(first) or native_mirror_target(second):
                yaw = mirror_horizontal_signature(first, index.targets)
                if (yaw is None or mirror_horizontal_signature(second, index.targets) != (yaw[1], yaw[0], yaw[2])
                        or not _direction_names(left, right, a, b, first, second)):
                    return False
            elif (left.owner in index.latch_parts or right.owner in index.latch_parts
                  or not _authored_pair(left, right, a, b, first, second, index.targets)):
                return False
        changed = True
    return changed


def _lateral(pose):
    p, m = pose.get("anchor_world"), pose.get("transform")
    if not (isinstance(p, (list, tuple)) and len(p) == 3 and isinstance(m, (list, tuple)) and len(m) == 4
            and isinstance(m[0], (list, tuple)) and len(m[0]) == 4
            and all(isinstance(x, (float, int)) and math.isfinite(x) for x in (*p, *m[0]))):
        return None
    return p[0], sum(a * b for a, b in zip(m[0], (*p, 1)))


def _reversed(first, second):
    a, b = _lateral(first), _lateral(second)
    return (a is not None and b is not None and abs(a[0] - b[0]) > 1e-6
            and abs(a[1] - b[1]) > 1e-6 and (a[0] > b[0]) != (a[1] > b[1]))


def _candidate_pairs(index, poses):
    # 2026-12-02: Many unrelated controls can share a dash or a three-node
    # frame. Index each input by its bilateral operation before comparing poses.
    groups = defaultdict(lambda: defaultdict(list))
    for key, pose in poses.items():
        if key not in index.controls or not pose.get("host"):
            continue
        locations = [("host", pose["host"])]
        source, target = pose.get("source_frame"), pose.get("target_frame")
        if source and target and all(isinstance(n, str) and n for n in (*source, *target)):
            locations.append(("frame", tuple(source), tuple(target)))
        for channel, link in index.controls[key].inputs.items():
            signature = index.signature(link)
            opposite = _opposite_name(link.target)
            candidates = [signature] if signature else []
            if opposite != link.target:
                candidates.append((link.target, opposite, "authored"))
            for endpoint, peer, operation in candidates:
                for location in locations:
                    group = location, key[1], channel, link.routing, frozenset((endpoint, peer)), operation
                    groups[group][endpoint].append(key)
    seen = set()
    for endpoints in groups.values():
        if len(endpoints) == 2:
            for a, b in product(*endpoints.values()):
                pair = frozenset((a, b))
                if pair not in seen:
                    seen.add(pair)
                    yield a, b


def match_controls(index, poses):
    """Plan both ends together; an ambiguous half must never change its peer."""
    choices = {}
    for a, b in _candidate_pairs(index, poses):
        if not _compatible(index, index.controls[a], index.controls[b], on_panel=True):
            continue
        # 2026-12-02: Shared artwork is stronger evidence than separate
        # buttons attached to the same authored JBeam frame.
        rank = int(poses[a]["host"] == poses[b]["host"])
        reversed_order = _reversed(poses[a], poses[b])
        for key, peer in ((a, b), (b, a)):
            level = choices[key][0] if key in choices else -1
            if rank > level:
                choices[key] = rank, set()
            if rank >= level:
                choices[key][1].add(peer if reversed_order else None)
    partners = {}
    for key, (_, peers) in choices.items():
        if len(peers) == 1:
            peer = next(iter(peers))
            if peer is not None and choices[peer][1] == {key}:
                partners[key] = index.controls[peer]
    # 2026-12-02: A single passenger switch may move onto the other door.
    # Its receiving part supplies the authored opposite action even when the
    # driver's complete multi-button bank has its own internal pairing.
    for key, pose in poses.items():
        receiver = pose.get("swap_receiver_part")
        if key in choices or key not in index.controls or not pose.get("swap_receiver") or receiver in (None, key[0]):
            continue
        candidates = [c for c in index.by_owner.get((receiver, key[1]), ())
                      if _compatible(index, index.controls[key], c, on_panel=False)]
        if len(candidates) == 1:
            partners[key] = candidates[0]
    return partners
