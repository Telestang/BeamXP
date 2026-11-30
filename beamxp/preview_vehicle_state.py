"""2026-10-28: Static inspection presets for declared JBeam material switches."""

import ast
import re

RENDER_STATES = ("Untextured", "Ignition off", "Ignition on", "Sidelights", "Headlights", "High beam")


def selected_custom_values(context, selection):
    from beamxp import hand_drive_core as core
    from beamxp.preview_plates import part_data

    groups = ([], [])
    for part in core.selected_parts_in_merge_order(selection):
        found = core.part_body_for_context(context, part)
        if not found:
            continue
        data = part_data(part, found[0])
        for target, section in zip(groups, (data.get("electrics", {}), data.get("components", {}).get("electrics", {}))):
            header = None
            for row in section.get("customValues", ()):
                if isinstance(row, list) and row and row[0] == "electricsName":
                    header = row
                elif isinstance(row, list) and header:
                    target.append(dict(zip(header, row)))
                elif isinstance(row, dict):
                    target.append(row)
    # 2026-10-28: electrics.lua/init merges regular and component electrics,
    # then keeps the first declared custom value of each name.
    result = {}
    for row in [*groups[0], *groups[1]]:
        if row.get("electricsName"):
            result.setdefault(row["electricsName"], row)
    return list(result.values())


def evaluate_expression(expression, values):
    from beamxp import hand_drive_core as core

    expression = expression.replace("~=", "!=").replace("^", "**")
    expression = re.sub(r"\bmath\.(\w+)\b", r"\1", expression)
    expression = re.sub(r"\b(true|false|nil)\b", lambda m: {"true": "True", "false": "False", "nil": "None"}[m[0]], expression)
    names = dict(values)

    def electrics(match):
        key = "_electric_" + match[1]
        names[key] = values.get(match[1])
        return key

    expression = re.sub(r"\belectrics\.([a-zA-Z_]\w*)", electrics, expression)

    class Cases(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "case":
                args = [core._safe_jbeam_ast_eval(arg, names) for arg in node.args]
                if len(args) < 2:
                    raise ValueError("case needs a selector and at least one result")
                # 2026-10-28: electricsCustomValueParser.lua/case indexes the
                # variadic values from one, using the last as its fallback.
                index = int(args[0])
                value = args[index] if 0 < index < len(args) else args[-1]
                return ast.copy_location(ast.Constant(value=value), node)
            return node

    tree = Cases().visit(ast.parse(expression, mode="eval"))
    return core._safe_jbeam_ast_eval(tree, names)


def resolved_state_values(state, custom_values):
    values = state_values(state)
    for row in custom_values:
        values[row["electricsName"]] = row.get("electricsDefault", 0)
    # 2026-10-28: Inspect settled custom expressions; temporal smoothers reach
    # the same target. Bounded passes handle dependency order, not animations.
    for _pass in range(min(len(custom_values) + 1, 16)):
        previous = dict(values)
        unsupported = []
        for row in custom_values:
            expression = row.get("electricsFunction")
            if not expression:
                continue
            try:
                values[row["electricsName"]] = evaluate_expression(expression, values)
            except (ValueError, TypeError, SyntaxError, ArithmeticError):
                unsupported.append(row["electricsName"])
        if values == previous:
            break
    values["__unsupported__"] = unsupported
    return values


def selected_glow_maps(context, selection):
    from beamxp import hand_drive_core as core
    from beamxp.preview_plates import part_data

    result = {}
    # 2026-10-28: slotSystem.lua/unifyParts merges children into their parent.
    # Read only the resolved slot tree, never inactive alternatives in the zip.
    for part in core.selected_parts_in_merge_order(selection):
        found = core.part_body_for_context(context, part)
        if not found:
            continue
        data = part_data(part, found[0])
        for name, definition in data.get("glowMap", {}).items():
            if isinstance(definition, dict):
                key = name.lower()
                result[key] = {**result.get(key, {}), **definition}
    return result


def state_values(state):
    # 2026-10-28: electrics.lua/updateGFX: lightsState 0/1/2 is off/low/high;
    # ignitionLevel 2 means ignition on.
    # Sidelights is an inspection preset: parking/position-lamp requests with
    # both beam requests zero (the stock controller has no separate detent).
    ignition = int(state not in ("Ignition off", "Untextured"))
    lights = 2 if state == "High beam" else int(state == "Headlights")
    side = int(state in ("Sidelights", "Headlights", "High beam"))
    return {"ignitionLevel": ignition * 2, "ignition": ignition, "electrics": ignition,
            "engineRunning": ignition, "running": ignition, "rpm": 800 * ignition, "wheelspeed": 0, "airspeed": 0,
            "lights": lights, "lights_state": lights, "lowbeam": int(lights == 1), "highbeam": int(lights == 2),
            "lowhighbeam": side, "parking": int(state == "Sidelights"), "parkinglights": side,
            "lowhighbeam_signal_L": side, "lowhighbeam_signal_R": side,
            "highbeam_wigwag_L": int(lights == 2), "highbeam_wigwag_R": int(lights == 2),
            "brake": 0, "brakelights": 0, "reverse": 0, "signal_L": 0, "signal_R": 0, "hazard": 0,
            "signal_left_input": 0, "signal_right_input": 0, "lightbar": 0, "fog": 0, "horn": 0,
            "nop": 0, "parkingbrake": 1, "parkingbrakelight": 1, "battery": ignition, "electricalLoadCoef": 1}


def switch_value(definition, state, resolved=None):
    """2026-10-28: vehicle/material.lua/funcChanged thresholds; safe expression subset."""
    values = dict(resolved) if resolved is not None else state_values(state)
    simple = definition.get("simpleFunction")
    warning = None
    dependencies = {simple} if isinstance(simple, str) else set(simple) if isinstance(simple, dict) else set(definition.get("advancedFunction", {}).get("triggers", ()))
    unresolved = dependencies.intersection(values.get("__unsupported__", ()))
    if unresolved:
        warning = "custom expressions held at their defaults: " + ", ".join(sorted(unresolved))
    try:
        if isinstance(simple, str):
            if simple not in values:
                warning = f"controller value {simple} held at zero"
                values[simple] = 0
            amount = values[simple]
        elif isinstance(simple, dict):
            unknown = set(simple) - values.keys()
            if unknown:
                warning = "controller values held at zero: " + ", ".join(sorted(unknown))
                values.update(dict.fromkeys(unknown, 0))
            amount = sum(values[key] * float(factor) for key, factor in simple.items())
        else:
            advanced = definition.get("advancedFunction", {})
            unknown = set(advanced.get("triggers", ())) - values.keys()
            if unknown:
                warning = "controller values held at zero: " + ", ".join(sorted(unknown))
                values.update(dict.fromkeys(unknown, 0))
            amount = evaluate_expression(str(advanced.get("cmd", "0")), values)
        amount = float(amount)
    except (ValueError, TypeError, SyntaxError, ZeroDivisionError) as exc:
        amount, warning = 0, str(exc)
    return amount, warning


def switch_target(definition, state, resolved=None):
    amount, warning = switch_value(definition, state, resolved)
    field = "on_intense" if amount > .5 and definition.get("on_intense") else "on" if amount > .0001 else "off"
    return definition.get(field) or definition.get("off"), warning


def emission_scale(definition, state, resolved=None):
    amount, _warning = switch_value(definition, state, resolved)
    field = "on_intense_max" if amount > .5 and definition.get("on_intense") else "on_max"
    maximum = definition.get("materialEmissiveScaling", {}).get(field)
    return max(0., min(1., amount / float(maximum))) if maximum else 1.
