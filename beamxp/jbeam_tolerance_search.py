"""2026-12-12: Find the first higher percentage at which the physical planner accepts a mesh."""

import json
import math
from contextvars import ContextVar

_trial = ContextVar("jbeam_tolerance_trial", default=None)


class ToleranceTrial:
    def __init__(self, percent, cache):
        self.percent = percent
        self.next_tick = 10001
        self.cache = cache

    def boundary(self, percent):
        if math.isfinite(percent) and percent <= 100:
            # 2026-12-12: Test the boundary itself for inclusive comparisons.
            # Strict comparisons can change on the following hundredth.
            tick = max(round(self.percent * 100) + 1, math.ceil(percent * 100 - 1e-9))
            self.next_tick = min(self.next_tick, tick)


def current_trial():
    return _trial.get()


def within(error, allowance, floor=0.):
    """Compare against a percentage-scaled allowance and an optional fixed numerical floor.

    2026-12-12: Register the next setting that could change this decision. The
    report rechecks the entire planner there, including tolerance-independent constraints.
    """
    if error <= max(floor, allowance):
        return True
    trial = _trial.get()
    if trial is not None and allowance > 0:
        trial.boundary(trial.percent * error / allowance)
    return False


def minimum_settings(percent, unresolved, evaluate, check):
    """Replay at decision boundaries because widening can also make a pairing ambiguous."""
    remaining = set(unresolved)
    result = {}
    cache = {}
    tick = math.floor(percent * 100) + 1
    if tick / 100 <= percent:
        tick += 1
    while remaining and tick <= 10000:
        check()
        trial = ToleranceTrial(tick / 100, cache)
        token = _trial.set(trial)
        try:
            accepted = evaluate(trial.percent)
        finally:
            _trial.reset(token)
        for mesh in remaining.intersection(accepted):
            result[mesh] = trial.percent
        remaining.difference_update(accepted)
        tick = trial.next_tick
    return result


def report_minimums(core, context, config, selected, prepared, check):
    from beamxp.jbeam_preparation import _atomic_write
    from beamxp.jbeam_structure_assessment import visual_only_meshes
    from beamxp.jbeam_structure_diagnostics import collect
    from beamxp.jbeam_structure_tolerance import StructureTolerance
    from beamxp.jbeam_structures import plan_jbeam_structures

    plan = prepared.plan
    inputs = getattr(plan, 'tolerance_inputs', None)
    if not inputs or plan.graph_errors:
        return {}
    remaining = visual_only_meshes(plan) - plan.visual_support.keys()
    if not remaining:
        return {}
    path = prepared.directory / 'minimum_tolerances.json'
    try:
        cached = json.loads(path.read_bytes())
        if cached['key'] == prepared.key and cached['meshes'] == sorted(remaining):
            return cached['minimums']
    except (OSError, ValueError, TypeError, KeyError):
        pass

    def accepted(setting):
        with collect(check):
            alternative = plan_jbeam_structures(core, context, config, selected,
                                                **{**inputs, 'symmetry_tolerance': StructureTolerance(setting)})
        return {mesh for d in alternative.decisions if d['status'] in {'existing', 'rebound', 'fixed'}
                for mesh in d['meshes']}

    result = minimum_settings(inputs['symmetry_tolerance'].percent, remaining, accepted, check)
    check()
    payload = {"key": prepared.key, "meshes": sorted(remaining), "minimums": result}
    _atomic_write(path, json.dumps(payload).encode())
    return result
