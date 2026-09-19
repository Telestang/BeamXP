"""Read literal TorqueScript Material declarations without executing scripts."""

from __future__ import annotations

import copy
import re

_STRING = r'"(?:[^"\\]|\\.)*"'
_NAME = rf'(?:{_STRING}|[A-Za-z_][\w.]*)'
_COMMENTS = re.compile(rf'({_STRING})|//[^\r\n]*|/\*.*?\*/', re.DOTALL)
_MATERIAL = re.compile(
    rf'\b(?:singleton|new)\s+Material\s*\(\s*(?P<name>{_NAME})'
    rf'(?:\s*:\s*(?P<parent>{_NAME}))?\s*\)\s*\{{'
    rf'(?P<body>(?:{_STRING}|[^"{{}}])*)\}}\s*;',
    re.IGNORECASE,
)
_DECLARATION = re.compile(
    rf'{_STRING}|(?P<header>\b(?:singleton|new)\s+Material\s*\()', re.IGNORECASE,
)
_ASSIGNMENT = re.compile(
    rf'\s*(?P<field>[A-Za-z_]\w*)(?:\s*\[\s*(?P<stage>\d+)\s*\])?'
    rf'\s*=\s*(?P<value>{_STRING}|true|false|[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*;',
    re.IGNORECASE,
)


def _string(token: str) -> str:
    if not token.startswith('"'):
        return token
    return re.sub(r'\\(["\\nrt])', lambda m: {
        '"': '"', '\\': '\\', 'n': '\n', 'r': '\r', 't': '\t',
    }[m[1]], token[1:-1])


def _value(token: str) -> object:
    if token.startswith('"'):
        return _string(token)
    if token.lower() in {"true", "false"}:
        return token.lower() == "true"
    return float(token) if any(c in token.lower() for c in ".e") else int(token)


def parse_material_script(text: str) -> dict[str, dict[str, object]]:
    """Normalise static material fields into the exporter's Stages structure.

    2026-09-18: ge/main.lua/loadDirRec executes *materials.cs before JSON.
    editor/materialEditor.lua/getOrSetLayerData accesses the indexed legacy
    fields (diffuseMap, diffuseColor, specularPower, etc.) directly. Preserve
    those names and values when emitting a version-1 material; do not promote
    it to PBR. Expressions are rejected instead of guessed or executed.
    """
    text = _COMMENTS.sub(lambda m: m[1] or " ", text)
    materials: dict[str, dict[str, object]] = {}
    for token in _DECLARATION.finditer(text):
        if not token["header"]:
            continue
        declaration = _MATERIAL.match(text, token.start())
        if declaration is None:
            raise ValueError(f"Unsupported Material declaration near {text[token.start():token.start() + 80]}")
        name = _string(declaration["name"])
        parent = _string(declaration["parent"]) if declaration["parent"] else ""
        if parent and parent not in materials:
            raise ValueError(f"Material {name}: unresolved parent {parent}")
        material = copy.deepcopy(materials[parent]) if parent else {
            "class": "Material", "version": 1.0, "Stages": [],
        }
        material["name"] = name
        stages = material["Stages"]
        body = declaration["body"]
        offset = 0
        while body[offset:].strip():
            assignment = _ASSIGNMENT.match(body, offset)
            if assignment is None:
                raise ValueError(f"Material {name}: unsupported field near {body[offset:].strip()[:80]}")
            field = assignment["field"]
            value = _value(assignment["value"])
            stage = assignment["stage"]
            if stage is None:
                material[field] = value
            else:
                index = int(stage)
                if index > 3:
                    raise ValueError(f"Material {name}: unsupported stage {index}")
                while len(stages) <= index:
                    stages.append({})
                stages[index][field] = value
            offset = assignment.end()
        materials[name] = material
    return materials
