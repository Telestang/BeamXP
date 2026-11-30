"""Reviewed reflections for BeamNG's shared racing interior, in native DDS texels."""

from __future__ import annotations

import hashlib
import math
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image
from scipy import ndimage

from beamxp.core.racing_texture_sources import (
    COLOUR,
    DIRECTORY,
    GAUGES,
    GLOW,
    INTERIOR,
    METAL,
    ROUGH,
    STOCK_SHA256,
)

INTERIOR_REFS = (INTERIOR + "_alcantar" + COLOUR, INTERIOR + "_alcantar" + METAL)
GAUGE_REF = GAUGES + "_imperial" + COLOUR
RECIPE_VERSION = 1


def recipe_inputs(name):
    if name.startswith(GAUGES):
        return tuple(n for n in STOCK_SHA256 if n.startswith(GAUGES))
    finish = name.rsplit("_", 1)[0]
    return tuple(dict.fromkeys([*INTERIOR_REFS, *(n for n in STOCK_SHA256 if n.rsplit("_", 1)[0] == finish)]))


@lru_cache(maxsize=96)
def _digest(path, stamp):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Reflection:
    name: str
    box: tuple[int, int, int, int]
    axis: int
    mask: np.ndarray
    layers: tuple[str, ...]


def _region(name, box, axis, mask, layers):
    return Reflection(name, box, axis, mask & np.flip(mask, axis=axis), layers)


def _disc(name, cx, cy, radius, axis, layers):
    left, top = math.floor(cx - radius), math.floor(cy - radius)
    right, bottom = math.ceil(cx + radius) + 1, math.ceil(cy + radius) + 1
    yy, xx = np.ogrid[top:bottom, left:right]
    return _region(name, (left, top, right, bottom), axis, (xx-cx)**2 + (yy-cy)**2 <= radius**2, layers)


def _plate(name, box, axis, colour, predicate, layers):
    left, top, right, bottom = box
    labels, _ = ndimage.label(predicate(colour[top:bottom, left:right, :3].astype(float)))
    mask = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
    for row in mask:
        hits = np.flatnonzero(row)
        if len(hits):
            row[hits[0]:hits[-1]+1] = True
    return _region(name, box, axis, mask, layers)


def _interior(colour, metal):
    base, relief, labels = (COLOUR,), (COLOUR, ROUGH), (COLOUR, METAL, ROUGH)
    yield _disc("pressure gauge", 657.5, 218.5, 34, 0, base)
    yield _plate("engine start", (744, 46, 818, 120), 0, colour,
                 lambda rgb: (rgb[:, :, 0] > 72) & (rgb[:, :, 0] > 2*rgb[:, :, 1]), relief)
    words = ("IGNITION", "PUMP", "FAN", "FUEL", "L/LOCK", "CUTOUT", "OPENER", "ACCES",
             "ARM", "PURGE", "HTR", "LIGHTS")
    for i, word in enumerate(words):
        left = (777, 868, 959, 1049)[i % 4] - 43
        top = (497, 532, 568)[i // 4] - 14
        yy, xx = np.nonzero(metal[top:top+30, left:left+87])
        x0, x1 = left + int(xx.min()) - 4, left + int(xx.max()) + 5
        y0, y1 = top + int(yy.min()) - 4, top + int(yy.max()) + 5
        ink = ndimage.maximum_filter(metal[y0:y1, x0:x1] > 0, size=9, mode="constant")
        yield _region(word, (x0, y0, x1, y1), 1, ink | ink[:, ::-1], labels)
    yield _plate("PRND21", (1311, 536, 1364, 825), 1, colour, lambda rgb: rgb.mean(2) > 72, base)
    yield _plate("PRN1234", (1379, 857, 1432, 1147), 1, colour, lambda rgb: rgb.mean(2) > 90, base)
    yield _region("relay diagram", (1636, 1076, 1692, 1132), 1, np.ones((56, 56), bool), base)
    yield _disc("brake bias", 2457.5, 332.5, 46.5, 1, base)
    yield _plate("ignition selector", (3979, 1411, 3999, 1752), 0, colour, lambda rgb: rgb.max(2) > 4, relief)


def _gauges(colour):
    faces = (("tachometer", 265.5, 266, 263), ("volts", 660.5, 148, 146.6),
             ("water", 872.5, 354.5, 146.6), ("boost", 610.5, 485.5, 146.5),
             ("fuel", 150, 674.5, 146.6), ("oil", 421, 843, 146.5), ("speed", 809.5, 782.5, 210.2))
    yy, xx = np.ogrid[:1024, :1024]
    nearest = np.argmin([np.hypot(xx-x, yy-y) - r for _, x, y, r in faces], axis=0)
    for i, (name, x, y, radius) in enumerate(faces):
        disc = _disc(name, x, y, radius+1, 1, (COLOUR, GLOW))
        left, top, right, bottom = disc.box
        yy, xx = np.ogrid[top:bottom, left:right]
        footprint = (np.hypot(xx-x, yy-y) < radius-3) | (colour[top:bottom, left:right, :3].mean(2) > 205)
        mask = disc.mask & footprint & (nearest[top:bottom, left:right] == i)
        yield _region(name, disc.box, 1, mask, disc.layers)


class RacingRecipes:
    def __init__(self, resolve, log):
        self.resolve = resolve
        self.log = log
        self.paths = {}
        self.templates = {}

    def matches(self, name):
        if name not in STOCK_SHA256:
            return False
        for dependency in recipe_inputs(name):
            if dependency not in self.paths:
                try:
                    path = self.resolve(DIRECTORY + dependency)
                    stat = path.stat()
                    stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    matched = _digest(path, stamp) == STOCK_SHA256[dependency]
                except (OSError, KeyError, zipfile.BadZipFile):
                    matched = False
                self.paths[dependency] = path if matched else None
                if not matched:
                    self.log(f"Racing texture recipe skipped: {dependency} differs from the reviewed stock input or is missing")
            if self.paths[dependency] is None:
                return False
        return True

    def _pixels(self, name, *, rgba=False):
        source = self.paths[name].read_bytes()
        if hashlib.sha256(source).hexdigest() != STOCK_SHA256[name]:
            raise ValueError(f"Racing texture changed during preparation: {name}")
        with Image.open(BytesIO(source)) as image:
            return np.array(image.convert("RGBA") if rgba else image)

    def regions(self, name):
        gauges = name.startswith(GAUGES)
        if gauges not in self.templates:
            regions = (_gauges(self._pixels(GAUGE_REF)) if gauges
                       else _interior(*(self._pixels(key) for key in INTERIOR_REFS)))
            self.templates[gauges] = tuple(regions)
        return tuple(region for region in self.templates[gauges] if name.endswith(region.layers))

    def render(self, name):
        if not self.matches(name):
            raise ValueError(f"Racing recipe inputs do not match for {name}")
        rgba = self._pixels(name, rgba=True)
        changed = np.zeros(rgba.shape[:2], bool)
        for region in self.regions(name):
            left, top, right, bottom = region.box
            patch = rgba[top:bottom, left:right]
            reflected = np.flip(patch, axis=region.axis)[region.mask]
            changed[top:bottom, left:right][region.mask] = np.any(patch[region.mask] != reflected, axis=1)
            patch[region.mask] = reflected
        return rgba, changed
