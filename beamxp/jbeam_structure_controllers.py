"""2026-10-30: Audited custom controller dependencies, verified against source."""
import hashlib
import zipfile
from pathlib import Path

# 2026-10-30: LC500's controller init reads moveSoundNode_nodes solely for
# updateGestureOut/updateGestureBack playSFXOnceCT calls. Gestures depend on
# electrics, not node positions. A modified/overridden implementation is opaque.
SOUND_ONLY_CONTROLLERS = {
    "propAnimation/monostableShifter": (
        "1ad5bceb8df61530b4034e559a864c72fbb7e9154738b3e74cb7cc48a60d1397",
        frozenset({"moveSoundNode:", "moveSoundNode:nodes"}),
    ),
}


def verified_sound_fields(context, rows):
    names = {r.effective.get("fileName") for r in rows if r.section == "controller"} & SOUND_ONLY_CONTROLLERS.keys()
    if not names:
        return {}
    try:
        archive = Path(context.source_zip)
        stamp = archive.stat()
        key = str(archive), stamp.st_mtime_ns, stamp.st_size, tuple(sorted(names))
        cached = getattr(context, "_structure_controller_sources", None)
        if cached and cached[0] == key:
            return cached[1]
        result = {}
        with zipfile.ZipFile(archive) as source:
            for name in sorted(names):
                vehicle_path = str(context.vehicle_path).replace(chr(92), '/').rstrip('/')
                member = f"{vehicle_path}/lua/controller/{name}.lua"
                if sum(info.filename == member for info in source.infolist()) != 1:
                    continue
                text = source.read(member).decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
                digest, fields = SOUND_ONLY_CONTROLLERS[name]
                if hashlib.sha256(text.encode()).hexdigest() == digest:
                    result[name] = fields
        context._structure_controller_sources = key, result
        return result
    except (OSError, ValueError, UnicodeError, zipfile.BadZipFile):
        return {}
