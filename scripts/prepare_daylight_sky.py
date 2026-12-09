"""Prepare the daylight sky hemisphere from Poly Haven's linear Radiance panorama."""

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beamxp.preview_daylight import WORLD_SUN


def prepare(source, destination):
    width, height = map(int, subprocess.check_output(
        ["magick", "identify", "-ping", "-format", "%w %h", str(source)], text=True).split())
    if width != 2 * height or height % 2:
        raise ValueError("Expected a 2:1 equirectangular HDR panorama")
    rows = height // 2
    raw = subprocess.check_output(["magick", str(source), "-crop", f"{width}x{rows}+0+0", "+repage",
                                   "-define", "quantum:format=floating-point", "-endian", "LSB", "-depth", "32", "rgb:-"])
    rgb = np.frombuffer(raw, dtype="<f4").reshape(rows, width, 3)
    luminance = rgb @ np.array([.2126, .7152, .0722], np.float32)
    y, x = np.nonzero(luminance > .5 * luminance.max())
    sun_elevation = (1 - (y.mean() + .5) / rows) * math.pi / 2
    azimuth = math.atan2(WORLD_SUN[1], WORLD_SUN[0])
    roll = round((.5 + azimuth / math.tau) * width - (x.mean() + .5))

    # 2026-12-08: Stretch elevation between the horizon and zenith so the
    # photographed solar disc lines up with the direction used by the yard bake.
    elevation = (1 - (np.arange(rows) + .5) / rows) * math.pi / 2
    slope_ratio = math.tan(sun_elevation) / math.tan(math.asin(WORLD_SUN[2]))
    source_elevation = np.arctan2(np.sin(elevation) * slope_ratio, np.cos(elevation))
    sample = np.clip((1 - source_elevation * 2 / math.pi) * rows - .5, 0, rows - 1)
    lo = sample.astype(int)
    weight = (sample - lo).astype(np.float32)[:, None, None]
    linear = (rgb[lo] * (1 - weight) + rgb[np.minimum(lo + 1, rows - 1)] * weight) * 1.5
    mapped = np.clip((linear * (2.51 * linear + .03)) / (linear * (2.43 * linear + .59) + .14), 0, 1)
    srgb = np.where(mapped <= .0031308, 12.92 * mapped, 1.055 * mapped ** (1 / 2.4) - .055)
    pixels = np.roll(np.uint8(srgb * 255 + .5), roll, axis=1)
    Image.fromarray(pixels).save(destination, quality=92, subsampling=0, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
