"""Bake metre-scaled deposits and fading onto the dealership's exterior surfaces."""

import hashlib
from collections import defaultdict
from pathlib import PurePosixPath

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates

TEXELS_PER_METRE = 32
GUTTER = 10


def upper_edge(faces, columns):
    """Find the upper silhouette at each texel column, including sloping gables."""
    edge = np.full(columns.size, -np.inf)
    for a, b in zip(faces.reshape(-1, 2), np.roll(faces, -1, axis=1).reshape(-1, 2)):
        if a[0] > b[0]:
            a, b = b, a
        if b[0] - a[0] < 1e-6:
            continue
        start, end = np.searchsorted(columns, [a[0], b[0]])
        segment = slice(start, end)
        line = a[1] + (b[1]-a[1]) * (columns[segment]-a[0]) / (b[0]-a[0])
        edge[segment] = np.maximum(edge[segment], line)
    valid = np.isfinite(edge)
    if valid.any():
        return np.interp(columns, columns[valid], edge[valid])
    return np.full_like(columns, faces[..., 1].max())


def metre_noise(seed):
    rng = np.random.default_rng(seed)
    lattice = rng.random((256, 256), dtype=np.float32)

    def noise(x, y):
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x-ix, y-iy
        fx, fy = fx*fx*(3.-2.*fx), fy*fy*(3.-2.*fy)
        a = lattice[iy % 256, ix % 256] * (1.-fx) + lattice[iy % 256, (ix+1) % 256] * fx
        b = lattice[(iy+1) % 256, ix % 256] * (1.-fx) + lattice[(iy+1) % 256, (ix+1) % 256] * fx
        return a * (1.-fy) + b * fy
    return noise


def weather_pixels(key, faces, origin, size, height, normal, offset, ledges):
    building, kind, bearing = key
    seed = int.from_bytes(hashlib.sha256(f"{building}/{bearing}".encode()).digest()[:8], "little")
    noise = metre_noise(seed)
    u = (np.arange(size[0], dtype="f4") + origin[0] + .5) / TEXELS_PER_METRE
    v = (np.arange(size[1], dtype="f4")[:, None] + origin[1] + .5) / TEXELS_PER_METRE

    # 2026-12-07: Broad exposure changes cross many albedo tiles. A little
    # intermediate-scale variation and grain break up the edges of each deposit.
    broad = noise((.84*u+.54*v)/4.9, (.84*v-.54*u)/4.9)
    warp = noise(u/1.8, v/1.3)
    cloud = .43*broad + .35*noise((u+.48*warp)/1.4+19., v/1.7) + .22*noise(u/.46, v/.53+27.)
    grain = .62*noise(u/.18, v/.16) + .38*noise(u/.069+8., v/.079)
    damp = np.clip((cloud-.35)*2.6 + (grain-.5)*.32, 0., 1.)
    chalk = np.clip((.59-cloud)*2.2 + (grain-.5)*.22, 0., 1.)
    depth = np.maximum(0., upper_edge(faces, u) - v)
    # 2026-12-07: Narrow rivulets start in irregular catchments. Their reach
    # depends on flow at the upper edge; their paths wander only a few centimetres.
    drift = .042*(noise(u/.82, v/.70)-.5)
    catchment = noise(u/.65, 33.37)
    rivulet = np.clip((noise((u+drift)/.14, 84.12)-.46)*2.6, 0., 1.)
    reach = .18+2.3*catchment**2
    tail = np.clip(1.-depth/reach, 0., 1.)
    for left, right, z in ledges:
        section = slice(*np.searchsorted(u, [left, right]))
        below = z-v
        drip = np.where(below >= 0., np.maximum(0., 1.-below/(.58*reach[section])), 0.)
        tail[:, section] = np.maximum(tail[:, section], .70*drip)
    runs = rivulet * catchment * tail * (.75+.45*grain)
    if kind in ("roof", "flat", "cap"):
        flow = noise((u+drift)/.33, v/3.1)
        settle = np.exp(-depth/(.22+.42*catchment))
        grime = .26*damp + .19*settle*damp
        fade = .28*chalk
        if kind == "roof":
            # 2026-12-07: Laps follow the ridge-to-eave fall. Individual sheets
            # chalk by different amounts, with intermittent deposits at their seams.
            sheet = u/1.03
            exposure = noise(np.floor(sheet), 172.)
            seam = np.exp(-np.minimum(sheet%1., 1.-sheet%1.)/.036)
            grime += .24*flow*damp + .10*rivulet*flow + .38*seam*flow*(.45+.55*grain)
            fade += .16*exposure*(.20+.80*chalk)
        growth = np.clip((damp-.42)*1.9 + (grain-.5)*.44, 0., 1.) * (.12+.36*settle)
    else:
        splash_height = .12+.40*noise(u/.92, 65.1)+.20*damp
        tangent = np.array([-normal[1], normal[0]])
        ground = height(u[:, None]*tangent + offset*normal)
        foot = np.exp(-np.maximum(0., v-ground)/splash_height)
        grime = .28*damp + .46*foot*(.45+.55*damp) + .67*runs
        growth = np.clip((damp-.16)*1.5+(grain-.5)*.65, 0., 1.) * foot * .84
        fade = chalk * (.34+.15*(1.-foot))
        if kind == "brick":
            # 2026-12-07: Patchy mineral bloom follows the drying front above damp masonry.
            salt = np.exp(-((v-ground-splash_height)/(.14+.14*damp))**2)
            fade += .46*salt*np.clip((damp-.34)*2.+(grain-.5)*1.4, 0., 1.)

    age = {"factory2": 1., "factory6": .61, "factory7": .64, "js_auto_repairs": .47}.get(building, .70)
    if kind == "sign":
        age = .27
    masks = np.stack(np.broadcast_arrays(grime, growth, fade), axis=-1)
    return np.rint(np.clip(masks * age, 0., 1.) * 255).astype("uint8")


def wall_contact_distance(faces, height, origin, shape, ppm):
    """Measure distance on the ground to the brickwork and cladding at its base."""
    contact = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(contact)
    for triangles in faces:
        ground = height(triangles[..., :2].reshape(-1, 2)).reshape(-1, 3)
        # 2026-12-07: A low horizontal section follows piers, steps and both
        # faces of the boundary wall without projecting eaves onto the car park.
        above = triangles[..., 2] - ground - .30
        for tri, z in zip(triangles, above):
            cuts = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                if (z[i] > 0.) != (z[j] > 0.):
                    cuts.append(tri[i, :2] + z[i]/(z[i]-z[j]) * (tri[j, :2]-tri[i, :2]))
            if len(cuts) == 2:
                xy = np.floor((np.asarray(cuts)-origin)*ppm).astype(int)
                draw.line(list(map(tuple, xy)), fill=255)
    if contact.getbbox() is None:
        return np.full(shape, 100., dtype="f4")
    return distance_transform_edt(np.asarray(contact) == 0).astype("f4") / ppm


def edge_weight(distance, width):
    t = np.clip(1. - distance / width, 0., 1.)
    return t*t*(3.-2.*t)


def asphalt_deposits(paved, walls, foot_back, kerb, verge, stations, kerb_pitch, origin, ppm):
    """Site-wide damp, soil and silt coverage on the paved side of actual edges."""
    h, w = paved.shape
    x = origin[0] + (np.arange(w, dtype="f4")+.5)/ppm
    y = origin[1] + (np.arange(h, dtype="f4")[:, None]+.5)/ppm
    def offset_from(edge):
        run = np.interp(y[:, 0], edge[:, 1], edge[:, 0])
        return (x-run[:, None])/np.hypot(1., np.gradient(run, 1./ppm))[:, None]

    noise = metre_noise(9702)
    pocket = .60*noise(x/.84, y/1.7) + .40*noise((x+.45*y)/.39, y/.49)
    grit = .60*noise(x/.12, y/.14) + .40*noise(x/.054, y/.067)
    pocket = np.clip((pocket-.30)*2.4, 0., 1.)
    spread = .14+.61*pocket**1.5+.16*(grit-.5)
    near, far = offset_from(kerb), -offset_from(verge)
    street = (near >= -1./ppm) & (far >= -1./ppm)
    # 2026-12-07: The closed union of the drive and yard carries the rounded
    # grass corners. Neither parking stripes nor the scene crop are obstructions.
    if paved.any() and not paved.all():
        grass_distance = np.maximum(0., distance_transform_edt(paved)-.5)/ppm
        grass = edge_weight(grass_distance, spread) * paved
    else:
        grass = np.zeros_like(walls)
    soil = np.where(street, edge_weight(far, spread*1.16), grass)
    trapped = np.where(street, edge_weight(near, spread*.85),
                       np.maximum(edge_weight(walls, spread), .60*edge_weight(abs(offset_from(foot_back)), spread*.67)))
    # 2026-12-07: Sediment washed through some kerb joints fans out onto the
    # carriageway. Its stations match the actual blocks, including around bends.
    gutter_distance = np.maximum(0., near)
    along = np.interp(y, kerb[:, 1], stations) + .10*gutter_distance
    joint = np.rint(along / kerb_pitch)
    flow = noise(joint, 147.)
    fan = (edge_weight(abs(along-joint*kerb_pitch), .045+.22*np.minimum(gutter_distance, .60))
           * edge_weight(gutter_distance, .14+.50*flow) * flow**2 * street)
    damp = np.maximum(trapped*(.45+.39*pocket), soil*.41) * (.62+.46*grit)
    earth = soil*(.44+.50*pocket) + trapped*(.11+.23*pocket)
    silt = (np.maximum(trapped, soil*.57)*(.14+.60*pocket) + .62*fan) * np.clip((grit-.31)*2.8, 0., 1.)
    return np.rint(255*np.stack((damp, earth, silt), axis=-1).clip(0., 1.)).astype("uint8")


def paving_deposits(stations, kerb_back, foot_back, foot_width, kerb_width, kerb_height,
                    flag_size, kerb_pitch, walls, origin, ppm):
    # 2026-12-07: One chart follows the flags, over the kerb and down its
    # vertical face. The finer cross-section keeps the lip and gutter distinct.
    density = np.array([40., 96.])
    depth = kerb_width+kerb_height
    start = np.floor([stations.min()*density[0], -depth*density[1]]) - GUTTER
    size = (np.ceil([stations.max()*density[0], foot_width*density[1]])+GUTTER-start).astype(int)
    s = (np.arange(size[0], dtype="f4")+.5+start[0])/density[0]
    v = (np.arange(size[1], dtype="f4")[:, None]+.5+start[1])/density[1]
    cross = (foot_back-kerb_back)/foot_width
    across = np.maximum(v, -kerb_width)
    xy = [np.interp(s, stations, kerb_back[:, i]) + across*np.interp(s, stations, cross[:, i]) for i in (0, 1)]
    wall = map_coordinates(walls, ((xy[1]-origin[1])*ppm-.5, (xy[0]-origin[0])*ppm-.5),
                           order=1, mode="nearest")
    noise = metre_noise(7319)
    patch = .51*noise(s/2.65, v/.95) + .31*noise((s+.33*v)/.78, v/.49) + .18*noise(s/.25, v/.22)
    grit = .62*noise(s/.11, v/.10) + .38*noise(s/.057, v/.049)
    catches = np.clip((patch-.25)*1.8+(grit-.5)*.58, 0., 1.)
    back = edge_weight(wall, .25+.41*patch)
    def seam(a, pitch):
        return abs((a+.5*pitch) % pitch-.5*pitch)

    course = np.floor(np.maximum(v, 0.)/flag_size[1])
    stretcher = s - (course % 2)*.5*flag_size[0]
    flags = noise(np.floor(stretcher/flag_size[0]), course+81.)
    joint = np.minimum(seam(stretcher, flag_size[0]), seam(v, flag_size[1]))
    joint = edge_weight(joint, .014+.034*patch)
    lodged = np.clip((noise(s/.37, v/.28)-.37)*2.15 + .50*(grit-.5), 0., 1.)
    foot = edge_weight(abs(v), .13+.16*patch)
    dirt = .21*patch + .12*flags + .36*back + catches*(.36*joint*lodged+.16*foot)
    growth = catches*(.42*back+.35*joint*lodged)*(.43+.57*grit)
    fade = (.15+.21*(1.-patch))*(1.-flags)*(.55+.45*grit)

    stone = noise(np.floor(s/kerb_pitch), 127.)
    gap = edge_weight(seam(s, kerb_pitch), .030+.055*patch)
    toe = edge_weight(np.maximum(v+depth, 0.), .082+.092*patch)
    lip = edge_weight(abs(v+kerb_width), .031)
    kerb_dirt = .11+.19*stone + catches*(.36*gap+.44*toe+.12*foot)
    kerb_growth = catches*(.28*toe+.21*gap)*(.4+.6*grit)
    scrape = np.clip((noise(s/.24, 34.)-.57)*3.4, 0., 1.) * lip
    kerb_fade = (.16*(1.-stone)+.42*scrape)*(.50+.50*grit)
    masks = np.stack([np.where(v >= 0., a, b) for a, b in
                      ((dirt, kerb_dirt), (growth, kerb_growth), (fade, kerb_fade))], axis=-1)
    return np.rint(255*masks.clip(0., 1.)).astype("uint8"), start, density


def pack_weather_charts(shapes):
    """Fit long pavement strips and short elevation charts onto shared shelves."""
    area = sum(h*w for h, w in shapes)
    widest = max(w for _, w in shapes)
    first = int(np.ceil(max(widest, .85*np.sqrt(area))/64))*64
    last = max(first, int(np.ceil(1.2*np.sqrt(area)/64))*64)
    best = None
    for width in range(first, last+1, 64):
        rows = []
        positions = []
        height = 0
        for h, w in shapes:
            for row in rows:
                if row[0]+w <= width:
                    break
            else:
                row = [0, height]
                rows.append(row)
                height += h
            positions.append(tuple(row))
            row[0] += w
        if best is None or width*height < best[0]:
            best = width*height, (height, width), positions
    return best[1:]


class WeatheringAtlas:
    def __init__(self):
        self.charts = defaultdict(list)
        self.directions = {}
        self.ledges = defaultdict(list)
        self.surfaces = set()

    def add(self, surface, points, normals, output_uv, *, eligible=True, sign=False, coping=False,
            masonry=False, flashing=False):
        # 2026-12-07: Tangents run along each elevation or roof ridge. On pitched
        # roofs the second coordinate runs downhill, including across rooflights.
        bearing = np.rint(np.arctan2(normals[:, 1], normals[:, 0]) * (36/np.pi)).astype(int) % 72
        flat = abs(normals[:, 2]) > .998
        bearing[flat] = 0
        kinds = np.where(flat, "flat", np.where(abs(normals[:, 2]) > .6, "roof", "wall"))
        if masonry:
            kinds = np.where(kinds == "wall", "brick", kinds)
        if sign:
            kinds[:] = "sign"
        if coping:
            kinds[kinds != "wall"] = "cap"
        indices = np.flatnonzero(np.broadcast_to(eligible, len(points)) & (np.linalg.norm(normals, axis=1) > .9))
        if not len(indices):
            return
        self.surfaces.add(surface)
        building = PurePosixPath(surface).stem
        for kind, angle in sorted(set(zip(kinds[indices], bearing[indices]))):
            select = indices[(kinds[indices] == kind) & (bearing[indices] == angle)]
            key = building, kind, angle
            if key not in self.directions:
                direction = normals[select[0], :2]
                self.directions[key] = np.array([1., 0.]) if flat[select[0]] else direction/np.linalg.norm(direction)
            direction = self.directions[key]
            along = np.array([-direction[1], direction[0]])
            p = points[select]
            cross = p[..., :2] @ direction
            vertical = p[..., 2] if kind in ("wall", "sign", "brick") else cross
            coords = np.stack((p[..., :2] @ along, vertical), axis=-1)
            self.charts[key].append((coords, cross.mean(), output_uv, select))
            if flashing and kind == "wall":
                # 2026-12-07: Collect actual lower lips of horizontal flashings.
                # Their projected spans are the drip sources on the panels below.
                for corners in coords:
                    a, b, c = corners[np.argsort(corners[:, 1])]
                    if abs(a[1]-b[1]) < .005 and abs(a[0]-b[0]) > .12 and .008 < c[1]-b[1] < .45:
                        self.ledges[key].append((min(a[0], b[0]), max(a[0], b[0]), a[1]))

    def bake(self, height, ground_charts=()):
        charts = list(ground_charts)
        for key, parts in self.charts.items():
            faces = np.concatenate([entry[0] for entry in parts])
            lower = np.floor(faces.min(axis=(0, 1))*TEXELS_PER_METRE).astype(int)-GUTTER
            size = np.ceil(faces.max(axis=(0, 1))*TEXELS_PER_METRE).astype(int)+GUTTER-lower
            offset = np.median([part[1] for part in parts])
            pixels = weather_pixels(key, faces, lower, size, height, self.directions[key],
                                    offset, self.ledges.get(key, ()))
            spans = [(coords*TEXELS_PER_METRE-lower, output, select) for coords, _, output, select in parts]
            charts.append((pixels, spans))
        # 2026-12-07: Pack the tallest elevations first and include uncut
        # weather around their bounds so mipmaps filter over the silhouette.
        charts.sort(key=lambda c: -c[0].shape[0])
        shape, positions = pack_weather_charts([p.shape[:2] for p, _ in charts])
        atlas = np.zeros((*shape, 3), dtype="uint8")
        for (pixels, spans), (x, y) in zip(charts, positions):
            h, w = pixels.shape[:2]
            atlas[y:y+h, x:x+w] = pixels
            for coords, output, select in spans:
                output[select] = (coords+(x,y)) / atlas.shape[1::-1]
        return atlas
