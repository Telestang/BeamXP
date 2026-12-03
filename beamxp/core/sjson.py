"""SJSON reader, ported from BeamNG's own reference parser.

BeamNG does not parse jbeam/.pc as JSON. ``lua/common/json.lua`` binds to
LuaJIT's decoder for **SJSON** (Autodesk's Simplified JSON,
https://github.com/Autodesk/sjson) and ``lua/common/jbeam/io.lua`` feeds jbeam
straight into it with no preprocessing. ``lua/common/ljson.lua`` is BeamNG's
readable Lua implementation of the same grammar; this module is a port of it.

The rule that matters most, from ljson's ``skipWhiteSpace``::

    while (c ~= nil and c <= 32) or c == 44 do -- matches space tab newline or comma

Commas are **whitespace**, everywhere. They are not "tolerated" or "optional
between elements" -- they carry no meaning at all, so ``{"a":1 "b":2}``,
``{"a":1,,,,"b":2}``, ``{"a":1,}`` and ``{"a",:1}`` are one and the same
document. Every stock-content quirk that used to need its own repair pass here
(missing commas, doubled commas, trailing commas, ``"part":, {``, ``"key",:""``)
falls out of that single rule.

The rest of the grammar:

* keys may be quoted or bare ``[A-Za-z0-9_]+``
* the key/value separator may be ``:`` or ``=``
* the root braces are optional -- a bare key/value sequence is an object
* ``//`` line and ``/* */`` block comments
* numbers may carry a leading ``+``, leading zeros (``00``), and may be
  ``Infinity``, ``-Infinity`` or MSVC's ``1#INF00``
* the escape table is small: ``\\t \\n \\f \\r \\b \\" \\\\``, plus ``\\9`` for
  tab and ``\\0`` for carriage return. An unrecognised escape keeps its
  backslash literally
* ``null`` is Lua ``nil``, so the key is simply absent from the object

Two deliberate deviations from ljson, both documented at their implementation:
``\\uXXXX`` is decoded (content authored by strict-JSON tooling escapes
non-ASCII that way), and nested ``/*`` is not treated as an error. Note that
this leniency is one-way: see :func:`encode_beamng_json` for why nothing we
write may use that escape.
"""

from __future__ import annotations

import json

# Escapes exactly as ljson's `escapes` table keys them. Note the oddities: a
# backslash before a literal newline yields a newline, \9 is a tab and \0 is a
# carriage return. There is no \u here -- see _read_string.
_ESCAPES = {
    "t": "\t",
    "n": "\n",
    "f": "\f",
    "r": "\r",
    "b": "\b",
    '"': '"',
    "\\": "\\",
    "\n": "\n",
    "9": "\t",
    "0": "\r",
}

_BARE_KEY_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)
_DIGITS = frozenset("0123456789")
_HEX = frozenset("0123456789abcdefABCDEF")


class SJSONError(ValueError):
    """Raised when input cannot be read even under SJSON's rules."""


class _Reader:
    __slots__ = ("s", "n", "repairs")

    def __init__(self, text: str, repairs: list[tuple[int, int, str]] | None = None) -> None:
        self.s = text
        self.n = len(text)
        # When this is a list, a malformed *number* is recorded here and read as
        # 0 instead of raising -- see :func:`repair_invalid_numbers`.
        self.repairs = repairs

    def fail(self, message: str, index: int) -> None:
        index = max(0, min(index, self.n))
        line = self.s.count("\n", 0, index) + 1
        line_start = self.s.rfind("\n", 0, index) + 1
        column = index - line_start + 1
        raise SJSONError(f"{message}: line {line} column {column} (char {index})")

    def skip_space(self, i: int) -> int:
        """Whitespace, comments and commas -- ljson treats all three alike."""
        s = self.s
        n = self.n
        while i < n:
            ch = s[i]
            if ch <= " " or ch == ",":
                i += 1
            elif ch == "/":
                i = self._skip_comment(i)
            else:
                break
        return i

    def _skip_comment(self, i: int) -> int:
        s = self.s
        n = self.n
        nxt = s[i + 1] if i + 1 < n else ""
        if nxt == "/":
            end = s.find("\n", i + 2)
            return n if end < 0 else end + 1
        if nxt == "*":
            # ljson raises on a '/*' nested inside a block comment; accepting it
            # only ever reads more content, never less, so it stays lenient.
            end = s.find("*/", i + 2)
            return n if end < 0 else end + 2
        self.fail("Invalid comment", i)
        return i

    def read_string(self, i: int) -> tuple[str, int]:
        s = self.s
        n = self.n
        start = i
        i += 1
        # Fast path: no escapes, which is almost every string in practice.
        end = s.find('"', i)
        if end < 0:
            self.fail("String not having an end-quote", start)
        if s.find("\\", i, end) < 0:
            return s[i:end], end + 1

        out: list[str] = []
        while i < n:
            ch = s[i]
            if ch == '"':
                return "".join(out), i + 1
            if ch != "\\":
                out.append(ch)
                i += 1
                continue
            nxt = s[i + 1] if i + 1 < n else ""
            # Deviation from ljson: it has no \u, so BeamNG reads "é"
            # literally. We decode it, because content authored by strict-JSON
            # tooling escapes non-ASCII that way, and decoding is a superset of
            # what the engine accepts. Reading it is safe; writing it is not.
            if nxt == "u" and len(s) >= i + 6 and all(c in _HEX for c in s[i + 2 : i + 6]):
                out.append(chr(int(s[i + 2 : i + 6], 16)))
                i += 6
                continue
            mapped = _ESCAPES.get(nxt)
            if mapped is None:
                # ljson keeps the backslash and carries on from the next char.
                out.append("\\")
                i += 1
            else:
                out.append(mapped)
                i += 2
        self.fail("String not having an end-quote", start)
        return "", i

    def read_number(self, i: int) -> tuple[float | int, int]:
        s = self.s
        n = self.n
        start = i
        negative = False
        if i < n and s[i] in "+-":
            negative = s[i] == "-"
            i += 1
        if s.startswith("Infinity", i):
            return (float("-inf") if negative else float("inf")), i + 8
        # MSVC's infinity spelling, which ljson's readNumber accepts explicitly.
        if s.startswith("1#INF00", i):
            return (float("-inf") if negative else float("inf")), i + 7
        digits_start = i
        while i < n and s[i] in _DIGITS:  # leading zeros are fine: 00 -> 0
            i += 1
        is_float = False
        if i < n and s[i] == ".":
            is_float = True
            i += 1
            while i < n and s[i] in _DIGITS:
                i += 1
        if i < n and s[i] in "eE":
            is_float = True
            i += 1
            if i < n and s[i] in "+-":
                i += 1
            while i < n and s[i] in _DIGITS:
                i += 1
        if i == digits_start:
            # A sign with no digits behind it, e.g. `"y":-,`. i is always at
            # least start + 1 here (read_value only dispatches to a number on a
            # digit or a sign, and a digit would have advanced digits_start), so
            # repairing consumes input and the walk cannot stall.
            return self._bad_number(start, i, s[start : start + 12])
        text = s[start:i]
        try:
            return (float(text) if is_float else int(text)), i
        except ValueError:
            return self._bad_number(start, i, text)

    def _bad_number(self, start: int, i: int, text: str) -> tuple[int, int]:
        if self.repairs is None:
            self.fail(f"Invalid number {text!r}", start)
        self.repairs.append((start, i, self.s[start:i]))
        return 0, i

    def read_key(self, i: int) -> tuple[str, int]:
        s = self.s
        n = self.n
        if i < n and s[i] == '"':
            key, i = self.read_string(i)
        else:
            start = i
            while i < n and s[i] in _BARE_KEY_CHARS:
                i += 1
            if i == start:
                self.fail("Expected dictionary key", i)
            key = s[start:i]
        i = self.skip_space(i)
        if i >= n or s[i] not in ":=":
            self.fail("Expected dictionary separator ':' or '='", i)
        return key, i + 1

    def read_value(self, i: int) -> tuple[object, int]:
        s = self.s
        if i >= self.n:
            self.fail("Unexpected end of input", i)
        ch = s[i]
        if ch == "{":
            return self.read_object(i)
        if ch == "[":
            return self.read_array(i)
        if ch == '"':
            return self.read_string(i)
        if ch == "t" and s.startswith("true", i):
            return True, i + 4
        if ch == "f" and s.startswith("false", i):
            return False, i + 5
        if ch == "n" and s.startswith("null", i):
            return None, i + 4
        if ch == "I" and s.startswith("Infinity", i):
            return float("inf"), i + 8
        if ch in _DIGITS or ch in "+-":
            return self.read_number(i)
        self.fail(f"Invalid input {ch!r}", i)
        return None, i

    def read_object(self, i: int) -> tuple[dict[str, object], int]:
        out: dict[str, object] = {}
        start = i
        i = self.skip_space(i + 1)
        while i < self.n and self.s[i] != "}":
            key, i = self.read_key(i)
            i = self.skip_space(i)
            value, i = self.read_value(i)
            # null is nil in Lua, which means the key is absent rather than
            # present-and-null. Callers doing pc.get("parts", {}) depend on it.
            if value is None:
                out.pop(key, None)
            else:
                out[key] = value
            i = self.skip_space(i)
        if i >= self.n:
            self.fail("Unclosed object", start)
        return out, i + 1

    def read_array(self, i: int) -> tuple[list[object], int]:
        out: list[object] = []
        start = i
        i = self.skip_space(i + 1)
        while i < self.n and self.s[i] != "]":
            value, i = self.read_value(i)
            # Kept, unlike in objects: jbeam rows are positional, so dropping a
            # null would silently shift every later column in the row.
            out.append(value)
            i = self.skip_space(i)
        if i >= self.n:
            self.fail("Unclosed array", start)
        return out, i + 1


def decode(text: str) -> object:
    """Decode SJSON text to Python values, as BeamNG's parser would read it."""
    return _decode_with(text, None)


def part_field_spans(text: str, part: str, fields) -> dict:
    """Return the requested live fields of one indexed JBeam part, with source offsets."""
    reader = _Reader(text)
    i = reader.skip_space(int(text.startswith("\ufeff")))
    if text[i:i+1] == "{":
        i = reader.skip_space(i + 1)
    name, i = reader.read_key(i)
    i = reader.skip_space(i)
    if name != part or text[i:i+1] != "{":
        reader.fail(f"Expected JBeam part {part!r}", i)
    result = {}
    i = reader.skip_space(i + 1)
    while i < reader.n and text[i] != "}":
        key, i = reader.read_key(i)
        start = reader.skip_space(i)
        value, i = reader.read_value(start)
        if key in fields:
            if value is None:
                result.pop(key, None)
            else:
                result[key] = (start, i, value)
        i = reader.skip_space(i)
    if i == reader.n:
        reader.fail("Unclosed part object", i)
    return result


def _decode_with(text: str, repairs: list[tuple[int, int, str]] | None) -> object:
    reader = _Reader(text.lstrip("﻿"), repairs)
    i = reader.skip_space(0)
    if i >= reader.n:
        return {}
    if reader.s[i] in "{[":
        value, i = reader.read_value(i)
        i = reader.skip_space(i)
        if i < reader.n:
            # Trailing content after the root value: ljson stops here, but a
            # second root object means the file is not what the caller expects.
            reader.fail("Unexpected trailing content", i)
        return value
    # The root braces are optional: a bare key/value sequence is an object.
    out: dict[str, object] = {}
    while i < reader.n:
        key, i = reader.read_key(i)
        i = reader.skip_space(i)
        value, i = reader.read_value(i)
        if value is None:
            out.pop(key, None)
        else:
            out[key] = value
        i = reader.skip_space(i)
    return out


def repair_invalid_numbers(text: str) -> tuple[str, list[str]]:
    """Rewrite malformed numbers as ``0`` so the engine can read the document.

    A mod can ship a number that is not one -- the Audi R8's needle prop carries
    ``{"x":91.5253, "y":-, "z":0}``. BeamNG's ``_parseFileIntoCache``
    (``lua/common/jbeam/io.lua``) ``pcall``s the decode and returns ``nil`` for
    the *whole file* on any error, so one stray ``-`` deletes every part the
    file declares. We clone parts as text, so the typo rides into our generated
    jbeam -- where the blast radius is worse, because every generated part
    shares one file.

    ``0`` rather than ``null``: null is Lua ``nil``, and nil is not inert here.
    ``lua/common/jbeam/sections/meshs.lua`` guards ``if prop.baseRotation then``
    and then calls ``math.rad(prop.baseRotation.y)`` on the raw table, so a
    missing component raises inside ``pushToPhysics`` and takes out the rest of
    the prop loop for the vehicle. That would trade a parse error for a worse
    spawn-time one. ``0`` also keeps a jbeam row's arity, which matters because
    rows are positional.

    Only malformed numbers are repaired. Any other syntax error stops the walk;
    whatever was fixed before it is still applied, and the caller gets the
    partially repaired text rather than an exception -- this never makes output
    less loadable than leaving it alone.

    Returns the repaired text and one human-readable note per repair.
    """
    prefix = len(text) - len(text.lstrip("﻿"))
    body = text[prefix:]
    repairs: list[tuple[int, int, str]] = []
    try:
        _decode_with(body, repairs)
    except SJSONError:
        pass  # documented above: keep the repairs made before the other error
    if not repairs:
        return text, []
    notes: list[str] = []
    out = body
    for start, end, token in reversed(repairs):
        out = out[:start] + "0" + out[end:]
    for start, _end, token in repairs:
        line = body.count("\n", 0, start) + 1
        column = start - (body.rfind("\n", 0, start) + 1) + 1
        notes.append(f"line {line} column {column}: {token!r} -> 0")
    return text[:prefix] + out, notes


def encode_beamng_json(data: object, *, indent: int | None = None) -> str:
    """Serialise a document the way the reader above will read it back.

    The escape table has no ``\\uXXXX`` (see ``_ESCAPES``), so an escaped
    non-ASCII character does not survive the round trip through the engine.
    Python's default ``ensure_ascii=True`` writes ``"Velocit\\u00e0"``, the
    decoder drops the backslash it does not recognise, and the vehicle selector
    shows *Velocitu00e0*. The game's own content carries the character as raw
    UTF-8 and so must anything we write for the game.

    Use this for every file the engine parses -- ``.pc``, ``info_*.json``,
    ``*.materials.json``, jbeam -- and for any string encoded to be spliced
    into, or matched against, text the engine will read.
    """
    return json.dumps(data, indent=indent, ensure_ascii=False)


__all__ = [
    "SJSONError",
    "decode",
    "encode_beamng_json",
    "part_field_spans",
    "repair_invalid_numbers",
]
