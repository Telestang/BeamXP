"""2026-11-21: Keep workstation data out of published mods, not local reports."""
from __future__ import annotations

import json
import re
import zipfile
from html import unescape
from pathlib import Path, PurePosixPath
from urllib.parse import unquote
from xml.sax.saxutils import escape

PACKAGING_VERSION = 1
CONVERSION_RECORD = "handedness_conversion/conversion.json"
PRIVATE_REPORTS = frozenset({
    "exhaust_reroute.report.json", "conversion_family.report.json",
    "structure_fixes.report.json", "texture_correction.report.json",
})
TEXT_SUFFIXES = frozenset({
    ".json", ".jbeam", ".dae", ".pc", ".lua", ".html", ".htm",
    ".js", ".css", ".cs", ".txt", ".md", ".xml", ".svg", ".sjson",
    ".yaml", ".yml", ".ini", ".cfg", ".csv",
})
# 2026-11-21: Game VFS paths (/vehicles/...), URLs and local:// UI resources
# are portable. Drive paths, UNC shares and workstation home/temp roots aren't.
LOCAL_PATH = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|file:(?:/+|\\+)"
    r"|(?<![:/])//[^/\s\"'<>]+/[^/\s\"'<>]+"
    r"|\\{2,}[^\\\s\"'<>]+\\+[^\\\s\"'<>]+"
    r"|/(?:Users|home|root|Volumes|mnt|media|opt|tmp|private|var|run/user)/",
    re.IGNORECASE,
)
PATH_SEPARATOR = re.compile(r"[:\\/]")
IMAGE_SOURCE = re.compile(r"(<(?:\w+:)?init_from(?:\s[^>]*)?>)([^<]*)(</(?:\w+:)?init_from>)")
ASSET = re.compile(r"<(?:\w+:)?asset\b[^>]*>.*?</(?:\w+:)?asset>", re.DOTALL)
PRIVATE_AUTHOR = re.compile(
    r"<(?:\w+:)?(?:author|source_data)\b[^>]*>.*?</(?:\w+:)?(?:author|source_data)>", re.DOTALL,
)
XML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
STRINGS_AND_COMMENTS = re.compile(
    r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|//[^\r\n]*|/\*.*?\*/''',
    re.DOTALL,
)
COMMENT_FORMATS = frozenset({".json", ".jbeam", ".pc", ".sjson", ".js", ".css", ".cs"})


def contains_local_path(text: str) -> bool:
    text = unescape(unquote(text))
    # 2026-11-21: DAE float arrays dominate these files. Skip their numbers in
    # the regex engine instead of trying every path alternative at every vertex.
    for separator in PATH_SEPARATOR.finditer(text):
        start = separator.start()
        if separator[0] == ":":
            if start >= 4 and text[start - 4:start].casefold() == "file" and LOCAL_PATH.match(text, start - 4):
                return True
            start = max(0, start - 1)
        if LOCAL_PATH.match(text, start):
            return True
    return False


class ModPrivacyError(ValueError):
    pass


class ModPrivacy:
    def __init__(self, root: Path, asset_archives=(), cancel_check=None):
        self.root = root
        self.archives = iter(dict.fromkeys(asset_archives))
        self.assets: dict[str, str] = {}
        self.cancel_check = cancel_check

    @staticmethod
    def include(name: str) -> bool:
        return PurePosixPath(name).name.casefold() not in PRIVATE_REPORTS

    def _resolve_image(self, path: str, member: str) -> str:
        normalized = unquote(path).replace("\\", "/")
        start = normalized.lower().find("/vehicles/")
        if start < 0:
            raise ModPrivacyError(f"Cannot publish {member}: a local DAE image has no game asset path.")
        target = normalized[start + 1:]
        if ".." in PurePosixPath(target).parts:
            raise ModPrivacyError(f"Cannot publish {member}: invalid DAE image asset path.")
        candidates = [target]
        if PurePosixPath(target).suffix.lower() in {".png", ".jpg", ".jpeg", ".tga"}:
            candidates.append(str(PurePosixPath(target).with_suffix(".dds")))
        for candidate in candidates:
            if (self.root / candidate).is_file():
                return "/" + candidate
        # 2026-11-21: Open archive directories only if a local image reference
        # needs repairing, once per package; never extract or decode textures.
        while True:
            for candidate in candidates:
                if candidate.casefold() in self.assets:
                    return "/" + self.assets[candidate.casefold()]
            archive = next(self.archives, None)
            if archive is None:
                raise ModPrivacyError(f"Cannot publish {member}: DAE image asset {target} was not found.")
            if self.cancel_check is not None:
                self.cancel_check()
            with zipfile.ZipFile(archive) as source:
                for name in source.namelist():
                    portable = name.replace("\\", "/")
                    self.assets.setdefault(portable.casefold(), portable)

    def prepare(self, member: str, data: bytes) -> bytes:
        if PurePosixPath(member).suffix.lower() not in TEXT_SUFFIXES:
            return data
        # 2026-11-21: Generated text is UTF-8. Accept UTF-16 source XML too so
        # embedded NULs cannot hide workstation paths from the publication check.
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        try:
            text = data.decode(encoding)
        except UnicodeError as exc:
            raise ModPrivacyError(f"Cannot check {member} for private paths: unsupported text encoding.") from exc
        original = text
        if member == CONVERSION_RECORD:
            document = json.loads(text)
            # 2026-11-21: The recipe/marker remains shareable; build traces and
            # analysis belong to the unpacked copy used by the local report UI.
            document.pop("build", None)
            document.pop("builtAt", None)

            def portable(value):
                if isinstance(value, dict):
                    return {portable(key): portable(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [portable(item) for item in value]
                if isinstance(value, str) and contains_local_path(value):
                    return "<local path omitted>"
                return value

            text = json.dumps(portable(document), indent=2, ensure_ascii=False)
        elif member.lower().endswith(".dae"):
            text = ASSET.sub(lambda match: PRIVATE_AUTHOR.sub("", match[0]), text)
            text = XML_COMMENT.sub(lambda match: "" if contains_local_path(match[0]) else match[0], text)

            def image(match):
                path = unescape(match[2]).strip()
                if not contains_local_path(path):
                    return match[0]
                return match[1] + escape(self._resolve_image(path, member)) + match[3]

            text = IMAGE_SOURCE.sub(image, text)
        validation = text
        if PurePosixPath(member).suffix.lower() in COMMENT_FORMATS and contains_local_path(text):
            edits = []

            def comment(match):
                value = match[0]
                if not value.startswith(("//", "/*")):
                    return value
                body = value[2:-2] if value.startswith("/*") else value[2:]
                if contains_local_path(body):
                    edits.append((match.start(), match.end()))
                return " "

            # 2026-11-21: //limiter/damping is a JBeam comment, not a network
            # share. Inspect comment bodies separately, preserving public notes.
            validation = STRINGS_AND_COMMENTS.sub(comment, text)
            for start, end in reversed(edits):
                text = text[:start] + ("/* local path omitted */" if text[start:start + 2] == "/*"
                                       else "// local path omitted") + text[end:]
        if contains_local_path(validation):
            # 2026-11-21: Do not silently rewrite runtime JBeam/material/Lua
            # semantics. Fail before atomic publication; the previous ZIP stays.
            raise ModPrivacyError(f"Cannot publish {member}: a private local path remains. See the local unpacked output.")
        if text == original:
            return data
        if encoding == "utf-16":
            return text.encode(encoding)
        return (b"\xef\xbb\xbf" if data.startswith(b"\xef\xbb\xbf") else b"") + text.encode("utf-8")
