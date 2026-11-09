"""2026-11-06: Read-only proofs for stationary supports at reflected positions."""

from __future__ import annotations

import math
from collections import defaultdict

from beamxp.jbeam_structure_attachments import _point, _signature


class StationaryCounterparts:
    """Index source supports without moving nodes or changing their properties."""

    def __init__(self, nodes, rows, excluded_parts=(), transform=(-1.0, 0.0)):
        from scipy.spatial import cKDTree

        self.nodes = nodes
        self.rows = rows
        self.excluded_parts = frozenset(excluded_parts)
        self.transform = tuple(transform)
        self.names = tuple(sorted(name for name, node in nodes.items()
                                  if all(math.isfinite(value) for value in node.position)))
        self.tree = cKDTree([nodes[name].position for name in self.names]) if self.names else None
        self.neighbours = defaultdict(set)
        for row in rows:
            if row.section == "beams" and len(row.refs) == 2:
                left, right = row.refs
                self.neighbours[left].add(right)
                self.neighbours[right].add(left)
        self._proofs = {}
        self._owners = {}

    def _mount_proof(self, source, target, transform):
        left, right = self.nodes[source], self.nodes[target]
        error = math.dist(_point(transform, left.position), right.position)
        if (left.part != right.part or left.part in self.excluded_parts
                or _signature(left)[1:] != _signature(right)[1:]
                or not math.isfinite(error) or error > 1e-7):
            return None
        pairs = {}
        for neighbour in sorted(self.neighbours[source]):
            if neighbour not in self.nodes:
                continue
            before = self.nodes[neighbour]
            matches = [name for name in sorted(self.neighbours[target]) if name in self.nodes
                       and before.part == self.nodes[name].part
                       and _signature(before) == _signature(self.nodes[name])
                       and math.dist(_point(transform, before.position), self.nodes[name].position) <= 1e-7]
            if len(matches) == 1:
                pairs[neighbour] = matches[0]
        if len(pairs) < 3 or len(set(pairs.values())) != len(pairs):
            return None
        # 2026-11-06: This is recover_assemblies.mount_equivalent's existing
        # stationary-mount proof. stage2.lua/processNodes sends mass separately
        # from beam endpoint references; neither mount's properties are swapped.
        return {"kind": "stationary-mount", "source": source, "target": target,
                "neighbourPairs": pairs, "sourceWeight": left.effective.get("nodeWeight"),
                "targetWeight": right.effective.get("nodeWeight")}

    def mount_equivalent(self, source, target, transform=None):
        if source not in self.nodes or target not in self.nodes:
            return False
        return self._mount_proof(source, target, tuple(transform or self.transform)) is not None

    def proof(self, source, target):
        """Return typed source evidence, or None when this match is unproved."""
        key = source, target
        if key in self._proofs:
            return self._proofs[key]
        result = None
        left, right = self.nodes.get(source), self.nodes.get(target)
        if (left is not None and right is not None
                and left.part not in self.excluded_parts and right.part not in self.excluded_parts
                and math.dist(_point(self.transform, left.position), right.position) <= 1e-7):
            if left.part == right.part:
                if _signature(left) == _signature(right):
                    result = {"kind": "same-owner", "source": source, "target": target}
                else:
                    result = self._mount_proof(source, target, self.transform)
            elif _signature(left) == _signature(right):
                owner_key = left.part, right.part
                if owner_key not in self._owners:
                    from beamxp.jbeam_structures import _equivalent_owners
                    # 2026-11-06: Retain the planner's complete opposite-owner
                    # node/beam proof; coincident mounts alone are insufficient.
                    self._owners[owner_key] = _equivalent_owners(
                        self.nodes, self.rows, *owner_key, self.transform)
                if self._owners[owner_key]:
                    result = {"kind": "equivalent-owner", "source": source, "target": target,
                              "sourcePart": left.part, "targetPart": right.part}
        self._proofs[key] = result
        return result

    def opposite(self, source, occupied=()):
        """Return one proven stationary destination, retaining same-owner priority."""
        if source not in self.nodes or self.tree is None:
            return None
        occupied = set(occupied)
        position = _point(self.transform, self.nodes[source].position)
        if not all(math.isfinite(value) for value in position):
            return None
        candidates = sorted(self.names[index] for index in self.tree.query_ball_point(position, 1e-7)
                            if self.names[index] not in occupied)
        matches = [name for name in candidates if self.nodes[name].part == self.nodes[source].part
                   and self.proof(source, name) is not None]
        if not matches:
            matches = [name for name in candidates if self.nodes[name].part != self.nodes[source].part
                       and self.proof(source, name) is not None]
        return matches[0] if len(matches) == 1 else None
