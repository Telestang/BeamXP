"""Compare matched export jobs and retain small image witnesses for changed marks."""

import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from beamxp.core.texture_image import open_texture_image


def changed_boxes(before, after):
    boxes = set()
    for field in ("island_flips", "in_place_flips"):
        left, right = before.get(field, ()), after.get(field, ())
        for step in chain((s for s in left if s not in right), (s for s in right if s not in left)):
            boxes.add(tuple(step[k] for k in ("x", "y", "w", "h")))
    return sorted(boxes)


def image_witness(images, region, output, normal, alpha_only):
    x, y, w, h = region
    width, height = images[0].size
    area = (max(0, x - 5), max(0, y - 5), min(width, x + w + 5), min(height, y + h + 5))
    panels = []
    for image in images:
        crop = image.crop(area)
        if alpha_only:
            crop = crop.convert("RGBA").getchannel("A").convert("RGB")
        elif normal:
            xy = np.asarray(crop.convert("RGB"), dtype=np.float32)
            light = np.clip(150 + (xy[:, :, 0] - 128) * 1.7 + (xy[:, :, 1] - 128) * 1.3, 0, 255)
            crop = Image.fromarray(light.astype(np.uint8)).convert("RGB")
        else:
            crop = crop.convert("RGB")
        scale = min(3, 260 / max(crop.size))
        size = tuple(max(1, round(v * scale)) for v in crop.size)
        panels.append(crop.resize(size, Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS))
    w, h = panels[0].size
    col = max(w, 95)
    sheet = Image.new("RGB", (col * 3, h + 20), "#e9e9e9")
    draw = ImageDraw.Draw(sheet)
    for i, (panel, label) in enumerate(zip(panels, ("Source UV", "Release UV", "Candidate UV"))):
        draw.text((i * col + 2, 2), label, fill="black")
        sheet.paste(panel, (i * col, 20))
    name = hashlib.sha256(sheet.tobytes()).hexdigest()[:20] + ".png"
    if not (output / name).exists():
        sheet.save(output / name)
    return name


def pixel_delta(old, new, output):
    before = Path(old["file"] or old["source"])
    after = Path(new["file"] or new["source"])
    with (
        open_texture_image(before) as a,
        open_texture_image(after) as b,
        open_texture_image(Path(new["source"])) as original,
    ):
        if a.size != b.size or b.size != original.size:
            return {"size_change": [a.size, b.size, original.size]}
        left = np.asarray(a.convert("RGBA"))
        right = np.asarray(b.convert("RGBA"))
        changed = np.zeros(left.shape[:2], dtype=bool)
        channel_maxima = []
        for channel in range(4):
            a_channel, b_channel = left[:, :, channel], right[:, :, channel]
            changed |= a_channel != b_channel
            channel_maxima.append(
                int((np.maximum(a_channel, b_channel) - np.minimum(a_channel, b_channel)).max())
            )
        pixels = int(changed.sum())
        boxes = changed_boxes(old["plan"], new["plan"])
        missing = changed.copy()
        small = []
        for x, y, w, h in boxes:
            if changed[y : y + h, x : x + w].any():
                small.append((x, y, w, h))
            missing[max(0, y - 4) : y + h + 4, max(0, x - 4) : x + w + 4] = False
        if missing.any():
            # 2026-12-13: A stencil can change with identical planning boxes.
            # Group nearby differing codec blocks for an inspectable crop.
            height, width = missing.shape
            tiled = (
                np.pad(missing, ((0, -height % 8), (0, -width % 8)))
                .reshape((height + 7) // 8, 8, (width + 7) // 8, 8)
                .any(axis=(1, 3))
            )
            labels, _ = ndimage.label(ndimage.binary_dilation(tiled), structure=np.ones((3, 3)))
            for sy, sx in ndimage.find_objects(labels):
                small.append(
                    (
                        8 * sx.start,
                        8 * sy.start,
                        min(width, 8 * sx.stop) - 8 * sx.start,
                        min(height, 8 * sy.stop) - 8 * sy.start,
                    )
                )
        regions = []
        for region in dict.fromkeys(small):
            crop = image_witness(
                (original, a, b),
                region,
                output,
                new["plan"].get("layer_kind") == "normal",
                not any(channel_maxima[:3]) and bool(channel_maxima[3]),
            )
            regions.append({"bounds": region, "image": crop})
        return {"changed_pixels": pixels, "max_rgba_delta": channel_maxima, "regions": regions}


def compare(output):
    before, after = (json.loads((output / f"{phase}.json").read_bytes()) for phase in ("before", "after"))
    old, new = before["rows"], after["rows"]
    witnesses = output / "crops"
    witnesses.mkdir(exist_ok=True)
    changes = []
    for key in sorted(old.keys() & new.keys()):
        a, b = old[key], new[key]
        fields = sorted(
            k for k in a["plan"].keys() | b["plan"].keys() if a["plan"].get(k) != b["plan"].get(k)
        )
        changed_dds = a["sha"] != b["sha"]
        if fields or changed_dds:
            changes.append(
                dict(
                    identity=json.loads(key),
                    plan_fields=fields,
                    dds_changed=changed_dds,
                    **(pixel_delta(a, b, witnesses) if changed_dds else {}),
                )
            )
    mesh_changes = sorted(
        k
        for k in before["meshes"].keys() | after["meshes"].keys()
        if before["meshes"].get(k) != after["meshes"].get(k)
    )
    summary = {
        "plans": len(new),
        "meshes": len(after["meshes"]),
        "written": sum(bool(v["sha"]) for v in new.values()),
        "missing": sorted(old.keys() - new.keys()),
        "added": sorted(new.keys() - old.keys()),
        "before_failures": before["failures"],
        "after_failures": after["failures"],
        "changed_meshes": mesh_changes,
        "changes": changes,
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"{len(new)} plans; {len(changes)} differences; {len(mesh_changes)} different meshes; "
        f"{len(after['failures'])} candidate failures",
        flush=True,
    )
    if (
        not new
        or not old
        or changes
        or mesh_changes
        or summary["missing"]
        or summary["added"]
        or after["failures"]
        or before["failures"]
    ):
        raise SystemExit(1)
