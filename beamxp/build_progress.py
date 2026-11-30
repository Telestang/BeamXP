"""Stage labels and work counts for build progress callbacks."""

STAGE_COUNT = 8


def stage_label(stage, message, stage_total=STAGE_COUNT):
    return f"Stage {stage}/{stage_total} — {message}" if stage > 0 and stage_total > 0 else message


def work_counts(event):
    phase = event.get("phase")
    current, total = event.get("current"), event.get("total")
    try:
        if phase == "build_domain_masks" and int(event.get("texture_total") or 0) > 0:
            total = event["texture_total"]
            index = int(event.get("texture_index") or 0)
            current = index if event.get("event") == "end" else max(index - 1, 0)
        elif phase == "correct_textures" and int(event.get("texture_groups") or 0) > 0:
            current, total = event.get("completed_groups") or 0, event["texture_groups"]
        return int(current) if current is not None else None, int(total) if total is not None else None
    except (TypeError, ValueError):
        return None, None


def progress_detail(event, current, total):
    message = str(event.get("message") or "Working...")
    if current is None or not total:
        return message
    phase = event.get("phase")
    if phase == "prepare_surgery_masks":
        return f"Glyph detection masks — {current}/{total} domains"
    if phase == "build_domain_masks":
        return f"UV masks — {current}/{total} atlas files"
    workers = event.get("workers")
    staffing = f" ({workers} worker{'s' if workers != 1 else ''})" if workers else ""
    if phase == "detect_surgery_glyphs":
        return f"Glyph detection — {current}/{total} material groups checked{staffing}"
    if phase == "correct_textures":
        remaining = event.get("remaining_corrections")
        detail = f", {remaining} map corrections remaining" if remaining is not None else ""
        return f"Texture correction — {current}/{total} groups complete{detail}{staffing}"
    return message
