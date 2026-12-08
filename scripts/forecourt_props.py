"""Offline planting and small workshop props, in garage-local metres."""

from functools import lru_cache
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter

# 2026-12-07: Trunk positions, mature crown height in the scene and heading.
# The first two sit in the grass pocket behind the warehouse. The other three
# follow the verge between the hedge and the far edge of the carriageway.
TREES = (
    ("oak", -10.25, 10.1, 7.25, 113),
    ("pine_dense", -4.3, 9.0, 5.75, 26),
    ("pine_tall", 26.65, -25.6, 6.65, 158),
    ("aliso", 27.2, -9.4, 6.8, 94),
    ("hill", 27.45, 7.65, 6.5, 308),
)
TREE_TEXTURES = {species+"_"+part: species+"_"+part+extension for species, *_ in TREES
                 for part, extension in (("bark", ".jpg"), ("leaves", ".png"))}
TYRE_STACK = (.85, -.64)
LITTER = (
    # 2026-12-07: Paper catches on the car-park side of the boundary wall.
    ("receipt", 13.48, -20.65, 35),
    ("carton", 13.43, -20.96, 7),
    ("newsprint", 13.51, -21.23, 162),
    ("foil", 13.56, -21.21, -35),
    ("scrap", 13.57, -21.38, 24),
    ("packet", 13.38, -21.47, -11),
    ("wad", 13.43, -21.42, 74),
    ("scrap", 13.48, -21.66, 117),
    ("paper", 13.18, -22.40, -29),
    # 2026-12-07: A short run along the asphalt side of the kerb.
    ("packet", 16.32, -26.30, -19),
    ("receipt", 16.36, -26.37, 12),
    ("foil", 16.24, -26.68, -3),
    ("scrap", 16.24, -26.73, 10),
    ("can", 16.24, -26.80, -16),
    ("wad", 16.31, -26.77, -31),
    ("paper", 16.28, -26.91, 28),
    ("scrap", 16.16, -27.54, -8),
    # 2026-12-07: Most of the packaging sits to one side of the bin.
    ("cup", 14.85, -13.49, 81),
    ("green_packet", 14.73, -13.45, 22),
    ("foil", 14.69, -13.31, 59),
    ("receipt", 14.83, -13.26, 114),
    ("scrap", 14.72, -13.17, 34),
    ("scrap", 14.64, -14.12, 4),
    ("paper", 14.94, -14.48, 8),
    ("bag", 14.82, -14.47, 72),
    ("wad", 15.01, -14.44, 9),
    ("can", 15.04, -14.52, 64),
    ("scrap", 14.91, -14.60, -38),
    ("receipt", 14.89, -15.19, -31),
    # 2026-12-07: The vacant unit has the largest accumulation. The litter thins
    # out along the frontage and leaves the centre of the forecourt open.
    ("carton", -3.16, -18.56, -63),
    ("newsprint", -3.00, -18.71, 128),
    ("green_packet", -3.17, -18.83, -47),
    ("foil", -3.05, -18.69, 105),
    ("scrap", -3.30, -18.58, 51),
    ("receipt", -3.22, -18.39, -17),
    ("cup", -3.25, -18.29, 14),
    ("bag", -3.35, -18.44, -48),
    ("wad", -3.17, -18.45, -20),
    ("wad", -3.10, -18.80, 94),
    ("paper", -3.17, -18.16, 67),
    ("scrap", -3.39, -18.26, -8),
    ("packet", -2.93, -19.05, 27),
    ("scrap", -2.89, -19.30, -13),
    ("receipt", -2.60, -19.72, 11),
    # 2026-12-07: Packaging lodges against the lower branches of the hedge.
    ("green_packet", 28.54, -21.42, -34),
    ("foil", 28.49, -21.30, 56),
    ("wad", 28.58, -21.35, 75),
    ("newsprint", 28.60, -21.15, 17),
    ("scrap", 28.51, -21.05, 65),
    ("paper", 28.64, -20.86, 112),
    ("receipt", 28.42, -20.46, 154),
    # 2026-12-07: A few pieces behind the tyres, clear of the reception door.
    ("packet", 1.43, -.29, 30),
    ("receipt", 1.22, -.25, 81),
    ("foil", 1.14, -.34, -41),
    ("scrap", .96, -.20, 25),
    ("paper", .75, -.18, -31),
    ("paper", 1.72, -7.65, 83),
    ("receipt", -3.85, -17.55, -23),
    ("can", 25.05, -4.70, 65),
    ("paper", 28.87, -21.10, -53),
)


def turn(points, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return points @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])


def surface_sampler(triangles, *, outside=None):
    """Sample the top triangle at x, y, with an optional value outside the mesh."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b-a, c-a
    det = ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]
    keep = abs(det) > 1e-10
    a, ab, ac, det = a[keep], ab[keep], ac[keep], det[keep]

    def height(x, y):
        dx, dy = x-a[:, 0], y-a[:, 1]
        u = (dx*ac[:, 1] - dy*ac[:, 0]) / det
        v = (ab[:, 0]*dy - ab[:, 1]*dx) / det
        hit = (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1.000001)
        if not hit.any():
            if outside is not None:
                return outside
            raise ValueError(f"No forecourt surface under prop at ({x}, {y})")
        return (a[hit, 2]+u[hit]*ab[hit, 2]+v[hit]*ac[hit, 2]).max()
    return height


def plant_trees(folder, height):
    for species, x, y, size, angle in TREES:
        root = np.array([x, y, height(x, y)-.02])
        with np.load(folder / (species+".npz"), allow_pickle=False) as mesh:
            for material in ("bark", "leaves"):
                vertices, faces = mesh[material], mesh[material+"_faces"]
                xyz = turn(vertices[:, :3]*size, angle) + root
                yield species+"_"+material, xyz[faces], vertices[:, 3:][faces], species


# 2026-12-07: Tyres wrap around long strips. The small props use square tiles
# so distant mip levels retain the paper print and packaging colours.
SWATCHES = {"tread": (0, 0, 768, 128), "side": (0, 128, 768, 46), "inside": (0, 174, 768, 13)}
for _i, _name in enumerate(("paper", "receipt", "packet", "can", "green_packet", "newsprint",
                            "foil", "carton", "cup", "bag")):
    SWATCHES[_name] = (_i % 6 * 128, 192 + _i // 6 * 128, 128, 128)
ATLAS_HEIGHT = 448


@lru_cache(maxsize=1)
def workshop_prop_pixels():
    rng = np.random.default_rng(40407)
    atlas = np.full((ATLAS_HEIGHT, 768, 3), 116, np.uint8)
    for name, (left, bottom, width, height) in SWATCHES.items():
        y, x = np.mgrid[:height, :width]
        v, u = (y+.5)/height, (x+.5)/width
        colours = {"tread": (55, 54, 52), "side": (43, 43, 42), "inside": (25, 25, 24),
                   "paper": (175, 154, 120), "receipt": (200, 198, 181),
                   "packet": (116, 65, 44), "can": (147, 153, 148),
                   "green_packet": (58, 98, 90), "newsprint": (183, 180, 161), "foil": (163, 163, 155),
                   "carton": (157, 124, 85), "cup": (182, 177, 154), "bag": (151, 125, 92)}
        value = np.broadcast_to(colours[name], (*x.shape, 3)).astype(float)
        dust = rng.normal(0, 1, x.shape)
        value += (2.4*dust + 22*gaussian_filter(dust, (1.4, 5.), mode="wrap"))[..., None]
        if name == "tread":
            ribs = np.min(abs(v[..., None] - [.18, .39, .61, .82]), axis=2)
            pitch = (u*52 + .66*abs(v-.5) + .22*np.floor(v*5)) % 1.
            slots = (pitch < .16) & ((v < .39) | (v > .61))
            value -= (23*(ribs < .021) + 13*slots + 7*(pitch > .95))[..., None]
        elif name == "side":
            bead = 7*np.cos(24*v)*np.exp(-((v-.55)/.38)**2) - 12*(v-.4)**2
            value += bead[..., None]
        elif name == "receipt":
            print_rows = (y % 9 < 3) & (v > .18) & (v < .85) & (u > .12) & (u < .71+.14*np.cos(y//9))
            barcode = (v > .06) & (v < .14) & (u > .17) & (u < .78) & ((x*13 % 23) < 13)
            value -= (60 * print_rows + 85 * barcode)[..., None]
        elif name in ("packet", "green_packet", "can"):
            stripe = (.49 + .16*np.cos(6.28*u) - v)
            value += (38*(abs(stripe) < .085) - 17*((abs(stripe) < .14) & (stripe < -.085)))[..., None]
            if name != "can":
                ends = (v < .12) | (v > .89)
                value[ends] = 142 + (17*np.cos(120*u[ends])+dust[ends])[:, None]
        elif name == "newsprint":
            column = (u * 3.2) % 1.
            print_area = (u > .05) & (u < .95) & (column > .10) & (column < .89)
            words = (x + 3*(y//5)) % 17 > 2
            value -= (97 * (print_area & words & (v > .12) & (v < .72) & (y % 5 < 2))
                      + 91 * ((v > .78) & (v < .88) & (u > .05) & (u < .75)))[..., None]
        elif name == "foil":
            value += (20*np.cos(29*u + 7*v) + 9*np.sin(17*v - 44*u))[..., None]
        elif name == "carton":
            creases = np.minimum(abs(u-.18), abs(u-.80))
            value -= (24*np.exp(-creases*160) + 7*np.cos(330*u))[..., None]
        elif name == "bag":
            value -= (17 * np.exp(-22*abs(v-.26-.12*np.sin(8*u)))
                      + 32*((v > .91) | (v < .06)))[..., None]
        elif name == "cup":
            sleeve = (v > .25) & (v < .74)
            value[sleeve] *= [.64, .45, .31]
            value -= (14 * sleeve * np.cos(360*u))[..., None]
        atlas[bottom:bottom+height, left:left+width] = np.uint8(value.clip(0, 255))
    return atlas


def swatch_uv(name, u, v):
    left, bottom, width, height = SWATCHES[name]
    u, v = np.broadcast_arrays(u, v)
    return np.stack(((left+1.+u*(width-2))/768., (bottom+1.5+v*(height-3))/ATLAS_HEIGHT), axis=-1)


def ring_mesh(rings, materials):
    """Join perimeter rings with a separate UV seam for each material."""
    u = np.linspace(0., 1., len(rings[0]))
    quads = np.array([0, 1, 2, 0, 2, 3])
    points, coords = [], []
    for bottom, top, (material, lo, hi) in zip(rings[:-1], rings[1:], materials, strict=True):
        a, b = swatch_uv(material, u, lo), swatch_uv(material, u, hi)
        points.append(np.stack((bottom[:-1], bottom[1:], top[1:], top[:-1]), axis=1)[:, quads])
        coords.append(np.stack((a[:-1], a[1:], b[1:], b[:-1]), axis=1)[:, quads])
    triangles = np.concatenate(points).reshape(-1, 3, 3)
    valid = np.any(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)
    return triangles[valid], np.concatenate(coords).reshape(-1, 3, 2)[valid]


def revolved(profile, sides, materials):
    angles = np.linspace(0., 2*np.pi, sides+1)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    rings = [np.column_stack((r*circle, np.full_like(angles, z))) for r, z in profile]
    return ring_mesh(rings, materials)


def tyre_stack(height):
    x, y = TYRE_STACK
    z = height(x, y) - .002
    # 2026-12-07: A hollow passenger-car casing, 62 cm across, with a rolled
    # shoulder and a recessed bead. The inner rubber is visible from above.
    profile = [(.204, .008), (.258, .002), (.291, .010), (.307, .029), (.311, .049),
               (.311, .156), (.306, .176), (.291, .194), (.255, .202), (.207, .195),
               (.196, .184), (.196, .170), (.215, .156), (.234, .109), (.215, .042),
               (.196, .027), (.196, .016), (.204, .008)]
    materials = [("side", .0, .7), ("side", .7, 1.), ("tread", 0., .08), ("tread", .08, .18),
                 ("tread", .18, .82), ("tread", .82, .92), ("tread", .92, 1.),
                 ("side", 1., .55), ("side", .55, .12), ("side", .12, .0)] + [("inside", 0., 1.)]*7
    points, uv = revolved(profile, 56, materials)
    for dx, dy, scale, thick, angle in [(0., 0., 1.02, 1., 4), (.017, -.012, .98, .93, 51),
                                        (-.018, -.021, 1., 1., 114)]:
        yield turn(points*[scale, scale, thick], angle) + [x+dx, y+dy, z], uv
        z += .196*thick


def folded_litter(kind, rng):
    width, length = {"receipt": (.075, .16), "packet": (.122, .174), "green_packet": (.11, .16),
                     "paper": (.16, .18), "newsprint": (.20, .29), "scrap": (.044, .084), "foil": (.083, .097)}[kind]
    u, v = np.meshgrid([0., .42, 1.], [0., .57, 1.])
    width, length = rng.uniform(.78, 1.16, 2) * (width, length)
    x = (u-.5 + rng.uniform(-.10, .10, u.shape))*width
    y = (v-.5 + rng.uniform(-.055, .055, v.shape))*length
    z = rng.uniform(0., .008, x.shape)
    if kind in ("scrap", "foil"):
        x[0] *= .24
        y[2, 0] -= .21*length
    if kind in ("packet", "green_packet", "foil"):
        z[1, 1] += rng.uniform(.018, .040)
    else:
        z[:, 1] += rng.uniform(.006, .024)
    z[rng.choice([0, 2]), rng.choice([0, 2])] += .016
    grid = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    faces = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 4], [4, 2, 5],
                      [3, 4, 6], [4, 7, 6], [4, 5, 8], [4, 8, 7]])
    material = "receipt" if kind == "scrap" else kind
    return grid[faces], swatch_uv(material, u, v).reshape(-1, 2)[faces]


def flattened_carton(rng):
    # 2026-12-07: Four creased flaps around one panel, with the corners
    # cut away. One end still stands up where the carton was flattened.
    u, v = np.meshgrid([0., .17, .80, 1.], [0., .24, .75, 1.])
    x = (u-.5)*rng.uniform(.27, .34)
    y = (v-.5)*rng.uniform(.21, .26)
    x[[0, -1], :] *= .82
    y[:, [0, -1]] *= .85
    z = np.zeros_like(x)
    z[0, :] = rng.uniform(.026, .046)
    z[-1, :] = .008
    z[:, 0] += .011
    corners = np.array([[1, 2, 6, 5], [4, 5, 9, 8], [5, 6, 10, 9],
                        [6, 7, 11, 10], [9, 10, 14, 13]])
    faces = corners[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return np.stack((x, y, z), axis=-1).reshape(-1, 3)[faces], swatch_uv("carton", u, v).reshape(-1, 2)[faces]


def tipped_cup():
    profile = [(0., .0), (.029, .0), (.043, .100), (.045, .102), (.045, .105),
               (.042, .105), (.040, .100), (.027, .004), (0., .004)]
    materials = [("paper", .1, .2), ("cup", 0., 1.)] + [("cup", .90, .98)]*4 + [("cup", .08, .15)]*2
    points, uv = revolved(profile, 16, materials)
    roll = np.radians(82.)
    points[..., 1:] = points[..., 1:] @ [[np.cos(roll), np.sin(roll)], [-np.sin(roll), np.cos(roll)]]
    return points, uv


def crumpled_litter(kind, rng):
    outline = np.array([[-1., -.8], [0., -1.], [1., -.85], [.86, 0.],
                        [.92, .9], [.1, 1.], [-1., .87], [-.78, .05]])
    if kind == "bag":
        width, depth, height = .21, .13, .15
        scales = [(1., .78), (.95, 1.2), (.86, .43), (.79, .32)]
        levels = [0., .5, 1., .82]
        material = "bag"
    else:
        width, depth, height = .073, .065, .047
        scales = [(.48, .5), (1., 1.), (.75, .70), (.23, .27)]
        levels = [0., .45, .85, 1.]
        material = "receipt"
    rings = []
    for n, (scale, z) in enumerate(zip(scales, levels)):
        xy = (outline * scale + rng.uniform(-.13, .13, outline.shape)) * [width/2, depth/2]
        xy[:, 0] += .14*width*z
        elevations = np.zeros(len(xy)) if n == 0 else height * (z + rng.uniform(-.13, .13, len(xy)))
        ring = np.column_stack((xy, elevations))
        rings.append(np.vstack((ring, ring[0])))
    # 2026-12-07: The sunken top of the paper bag is visible through its pinched mouth.
    centre = rings[-1][:-1].mean(axis=0)
    centre[2] = height * (.38 if kind == "bag" else .92)
    rings.append(np.broadcast_to(centre, rings[-1].shape))
    rings.insert(0, np.zeros_like(rings[0]))
    bands = [.02, .04, .50, .94, .98, .92]
    return ring_mesh(rings, [(material, lo, hi) for lo, hi in pairwise(bands)])


def yard_litter(height):
    rng = np.random.default_rng(7307)
    sheets = []
    for kind, x, y, angle in LITTER:
        if kind == "can":
            profile = [(0., 0.), (.026, .0), (.031, .005), (.031, .071),
                       (.026, .079), (.027, .082), (.024, .082), (.023, .079), (0., .079)]
            points, uv = revolved(profile, 16, [("can", 0., 1.)]*(len(profile)-1))
            points = points[..., [0, 2, 1]].copy()
            points[..., 1] *= -1
            points[..., 2] = points[..., 2]*.64 + .020
        elif kind == "cup":
            points, uv = tipped_cup()
        elif kind == "carton":
            points, uv = flattened_carton(rng)
        elif kind in ("bag", "wad"):
            points, uv = crumpled_litter(kind, rng)
        else:
            points, uv = folded_litter(kind, rng)
        points[..., 2] += .001 - points[..., 2].min()
        ground = height(x, y)
        placed = turn(points, angle) + [x, y, ground]
        slope = (np.array([height(x+.02, y), height(x, y+.02)]) - ground)/.02
        placed[..., 2] += (placed[..., :2] - [x, y]) @ slope
        # 2026-12-07: Set overlapping scraps on the folded sheet below them.
        # Only the few items with overlapping footprints need a surface lookup.
        corners, indices = np.unique(placed.reshape(-1, 3), axis=0, return_inverse=True)
        lo, hi = corners[:, :2].min(axis=0), corners[:, :2].max(axis=0)
        lift = np.zeros(len(corners))
        for sheet_lo, sheet_hi, top in sheets:
            if np.all(hi >= sheet_lo) and np.all(lo <= sheet_hi):
                lift = np.maximum(lift, [top(px, py) + .001 - pz for px, py, pz in corners])
        if kind in ("scrap", "receipt", "foil", "newsprint", "paper"):
            placed[..., 2] += lift[indices].reshape(placed.shape[:2])
        else:
            placed[..., 2] += lift.max()
        if kind in ("carton", "newsprint", "paper"):
            sheets.append((lo, hi, surface_sampler(placed, outside=-np.inf)))
        yield placed, uv
