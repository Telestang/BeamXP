"""2026-10-26: UV seams, material layers and actual GL texture/pick rendering."""

import numpy as np
import pytest

from beamxp import mesh_preview as preview
from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.preview_materials import compose_material
from beamxp.preview_surfaces import Surface


def test_collada_uv_seams_polygons_and_instance_materials(tmp_path):
    path = tmp_path / "seams.dae"
    path.write_text('''<COLLADA><asset><unit meter="0.01"/></asset><library_geometries>
    <geometry id="g"><mesh>
    <source id="p"><float_array>0 0 0 9 100 0 0 9 100 100 0 9 0 100 0 9</float_array>
    <technique_common><accessor count="4" stride="4"/></technique_common></source>
    <source id="uv"><float_array>0 0 1 0 1 1 0 1 0.25 0.25</float_array>
    <technique_common><accessor count="5" stride="2"/></technique_common></source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
    <polygons material="paint"><input semantic="VERTEX" source="#v" offset="0"/>
    <input semantic="TEXCOORD" source="#uv" offset="1" set="0"/><p>0 0 1 1 2 2 3 3</p></polygons>
    <triangles material="decal"><input semantic="VERTEX" source="#v" offset="0"/>
    <input semantic="TEXCOORD" source="#uv" offset="1" set="0"/><p>0 4 2 2 3 3</p></triangles>
    </mesh></geometry></library_geometries><library_materials>
    <material id="a" name="body"/><material id="b" name="letters"/></library_materials>
    <library_visual_scenes><visual_scene><node id="panel"><instance_geometry url="#g">
    <bind_material><technique_common><instance_material symbol="paint" target="#a"/>
    <instance_material symbol="decal" target="#b"/></technique_common></bind_material>
    </instance_geometry></node></visual_scene></library_visual_scenes></COLLADA>''')
    geometry = preview.parse_dae_geometry(path)
    positions, triangles = geometry.geoms["g"]
    assert triangles.shape == (3, 3)
    origins = np.flatnonzero((positions == 0).all(axis=1))
    assert len(origins) == 2
    np.testing.assert_array_equal(geometry.uvs["g"][0][origins], [[0, 0], [.25, .25]])
    identity = np.eye(4).reshape(-1).tolist()
    scene = preview.build_scene({"dae_files": [{"path": str(path), "zip": "car.zip", "dae_path": "car.dae"}],
                                 "instances": [{"dae": 0, "node": "panel", "mesh": "door", "matrix": identity}]})
    assert scene.verts_stock[:, 0].max() == 1
    assert [surface.material for surface in scene.surfaces] == ["body", "letters"]
    assert [(surface.first, surface.end) for surface in scene.surfaces] == [(0, 2), (2, 3)]


def test_geometry_memory_cache_not_stale_after_source_replacement(tmp_path, monkeypatch):
    path = tmp_path / "source.dae"
    path.write_text("one")
    first, second = object(), object()
    results = iter((first, second))
    monkeypatch.setattr(preview, "parse_dae_geometry", lambda _: next(results))
    assert preview.load_dae_geometry(path) is first
    path.write_text("changed")
    assert preview.load_dae_geometry(path) is second


def test_material_layers_factors_and_alpha_channel():
    maps = {"base": np.full((2, 2, 4), (200, 0, 0, 255), np.uint8),
            "overlay": np.full((2, 2, 4), (0, 200, 0, 255), np.uint8),
            "opacity": np.full((2, 2, 4), (255, 0, 0, 255), np.uint8)}
    material = {"alphaTest": True, "alphaRef": 64, "Stages": [
        {"baseColorMap": "base", "baseColorFactor": [.5, 1, 1, 1], "opacityMap": "opacity"},
        {"baseColorMap": "overlay", "opacityMap": "opacity", "opacityFactor": .5},
    ]}
    pixels, cutoff, translucent = compose_material(material, maps.get)
    np.testing.assert_array_equal(pixels[0, 0], [50, 100, 0, 255])
    assert cutoff == 64 / 255 and not translucent
    assert (maps["base"][:, :, 0] == 200).all()


def test_pbr_solid_colour_matches_native_bake_and_keeps_opacity_mask():
    mask = np.full((16, 32, 4), (255, 0, 0, 255), np.uint8)
    mask[:, :8, 0] = 0
    pixels, _cutoff, _translucent = compose_material(
        {"version": 1.5, "alphaTest": True,
         "Stages": [{"baseColorFactor": [.25, .5, .75, .1], "opacityMap": "mask"}]},
        {"mask": mask}.get)
    assert pixels.shape == mask.shape
    np.testing.assert_allclose(pixels[0, 10, :3], [61, 128, 193], atol=1)
    assert not pixels[:, :8, 3].any()
    assert (pixels[:, 8:, 3] == 255).all()


def test_renderer_retains_solid_materials_and_uses_declared_glow_off(tmp_path, monkeypatch):
    import json
    import zipfile
    from types import SimpleNamespace

    from beamxp.preview_materials import prepare_materials
    from beamxp.texture_preparation import TextureSource
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    source = tmp_path / "car.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
        archive.writestr("vehicles/car/main.materials.json", json.dumps({
            "a": {"mapTo": "bright", "version": 1.5, "Stages": [{"baseColorFactor": [1, 0, 0, 1]}]},
            "b": {"mapTo": "dark", "version": 1.5, "Stages": [{"baseColorFactor": [0, 1, 0, 1]}]},
        }))
    default = assets.scan_vehicle_archive(source, tmp_path / "default")
    archive = assets.scan_vehicle_archive(source, tmp_path / "render", include_surface_materials=True)
    assert archive.materials == default.materials == ()
    assert len(archive.surface_materials) == 2
    archive.material_switch_states = {"lamp": (assets.ArchiveMaterialSwitchState("off", "dark"),
                                                assets.ArchiveMaterialSwitchState("on", "bright"))}
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *_: (("lamp",),))
    cache = DecodedTextureCache(tmp_path / "cache")
    result = prepare_materials(archive, object(), [SimpleNamespace(key="panel", node_id="panel", node_name="panel")],
                               TextureSource(str(source), "car.dae", ("panel",)), cache, lambda: None)
    np.testing.assert_allclose(cache.cached_pixels(result[0]["key"])[0, 0], [0, 255, 0, 255], atol=1)


@pytest.fixture
def textured_renderer(tmp_path, monkeypatch):
    from beamxp import preview_texture_renderer

    cache = DecodedTextureCache(tmp_path / "pixels")
    monkeypatch.setattr(preview_texture_renderer, "decoded_texture_cache", lambda: cache)
    renderer = preview.create_renderer()
    # 2026-10-26: A front-facing quad at z=1, safely above the floor grid.
    vertices = np.array([[-.5, 0, .5], [.5, 0, .5], [.5, 0, 1.5], [-.5, 0, 1.5]], np.float32)
    converted = vertices.copy()
    converted[:, 0] *= -1
    scene = preview.SceneData(converted, vertices, np.array([[0, 1, 2], [0, 2, 3]], np.int32),
                              np.zeros(4, np.float32), {"panel": [(0, 2, 0, 4)]}, {"panel": "mirror"},
                              uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
                              surfaces=(Surface("car.zip", "car.dae", "panel", "paint", "paint", 0, 2, "panel"),))
    renderer.upload_scene(scene)
    renderer.set_visible(None)

    def upload(pixels):
        key = cache.store_pixels(pixels)
        renderer.textures.set_materials([{"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["panel"],
                                         "material": "paint", "key": key, "cutoff": .5, "translucent": False}])
        assert renderer.textures.upload(key)
        renderer.textures.rebuild()

    yield renderer, upload
    renderer.ctx.release()


CAMERA = {"target": (0, 0, 1), "yaw": 0, "pitch": 0, "distance": 2}


def test_clipping_forecourt_interpolates_crossing_roofs_and_vertical_walls():
    from scripts.prepare_dealership_scene import (
        CORNER_RADIUS,
        GROUND_MAX,
        GROUND_MIN,
        clip_to_yard,
    )

    faces = np.array([[[-200., -200., 4.], [200., -200., 4.], [0., 200., 4.]],
                      [[-60., 0., 0.], [60., 0., 0.], [0., 0., 12.]],
                      [[80., 0., 0.], [81., 0., 0.], [80., 1., 0.]]])
    def uv(points):
        return np.stack((points[..., 0] / 5, (points[..., 1] + points[..., 2]) / 7), axis=-1)

    points, texcoords = clip_to_yard(faces, uv(faces))
    assert (points[..., :2] >= GROUND_MIN).all() and (points[..., :2] <= GROUND_MAX).all()
    np.testing.assert_allclose(texcoords, uv(points), atol=1e-12)
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    roof = (points[..., 2] == 4.).all(axis=1)
    assert np.all(normals[roof, 2] > 0) and np.all(normals[~roof, 1] < 0)
    rounded_area = np.prod(GROUND_MAX - GROUND_MIN) - (4 - np.pi) * CORNER_RADIUS**2
    assert normals[roof, 2].sum() / 2 == pytest.approx(rounded_area, abs=.4)
    assert (~roof).any()


def test_warehouse_vent_cap_and_soffit_face_outward():
    from scripts.prepare_dealership_scene import building_materials

    verts = np.array([[0., 0., 1.], [1., 0., 1.], [0., .2, 1.],
                      [0., 0., 2.], [1., 0., 2.], [0., .2, 2.]])
    points = verts[[[0, 1, 4], [0, 4, 3], [3, 4, 5], [0, 1, 2]]]
    uv = np.arange(24).reshape(4, 3, 2)
    for surface in (("factory6", "wall_18_1"), ("factory7", "wall_18_1.001")):
        (material, faces, coords), = building_materials(surface, points, uv)
        assert material == "flashing"
        np.testing.assert_array_equal(faces[:3], points[:3])
        np.testing.assert_array_equal(coords[:3], uv[:3])
        np.testing.assert_array_equal(faces[3], points[3, ::-1])
        np.testing.assert_array_equal(coords[3], uv[3, ::-1])


def test_weathering_crosses_material_seams_and_varies_between_repeated_tiles():
    from scripts.forecourt_weathering import WeatheringAtlas

    def wall(start, end):
        corners = np.array([[start, 0., 0.], [end, 0., 0.], [end, 0., 3.], [start, 0., 3.]])
        return corners[[[0, 1, 2], [0, 2, 3]]]

    charts = WeatheringAtlas()
    normals = np.array([[0., -1., 0.], [0., -1., 0.]])
    uv = np.zeros((3, 2, 3, 2))
    charts.add("factory2.dae", wall(0, 2.2), normals, uv[0])
    charts.add("factory2.dae", wall(2.2, 4.4), normals, uv[1])
    charts.add("js_auto_repairs.dae", wall(0, 2.2), normals, uv[2])
    atlas = charts.bake(lambda xy: np.zeros(len(xy)))
    np.testing.assert_allclose(uv[0, 0, 1], uv[1, 0, 0])
    np.testing.assert_allclose(uv[0, 0, 2], uv[1, 1, 2])

    def sample_face(corners):
        lo = corners.min(axis=(0, 1))*atlas.shape[1::-1]
        hi = corners.max(axis=(0, 1))*atlas.shape[1::-1]
        x, y = np.linspace(lo+.5, hi-.5, 64).astype(int).T
        return atlas[y[:, None], x].astype(float)

    first, next_tile, maintained = map(sample_face, uv)
    assert np.abs(first-next_tile).mean() > 4
    assert first.mean() > 1.3*maintained.mean()
    assert first[:6, :, 1].mean() > first[35:55, :, 1].mean()


def test_asphalt_deposits_follow_contacts_and_leave_travel_lanes_clear():
    from scripts.forecourt_weathering import asphalt_deposits, wall_contact_distance

    ppm = 24
    origin = np.zeros(2)
    paved = np.ones((6*ppm, 16*ppm), bool)
    paved[2*ppm:4*ppm, 4*ppm:5*ppm] = False
    wall = np.array([[2., 1., 0.], [2., 5., 0.], [2., 5., 2.], [2., 1., 2.]])
    faces = wall[[[0, 1, 2], [0, 2, 3]]]
    distances = wall_contact_distance([faces, faces+[1., 0., 2.]], lambda xy: np.zeros(len(xy)), origin, paved.shape, ppm)
    assert distances[3*ppm, 2*ppm] == 0.
    assert distances[3*ppm, 3*ppm] >= .95
    edge = np.array([[6., 0.], [6., 6.]])
    wear = asphalt_deposits(paved, distances, edge, edge+[1., 0.], edge+[8., 0.],
                            [0., 6.], .918, origin, ppm)
    for x in (2.03, 3.96, 5.98, 7.03, 13.97):
        assert wear[2*ppm:4*ppm, int(x*ppm)].mean() > 15
    assert not wear[:, 8*ppm:13*ppm].any()
    assert not wear[:, :ppm].any()


def test_paving_wear_varies_per_stone_and_collects_at_the_kerb_toe():
    from scripts.forecourt_weathering import paving_deposits

    stations = np.array([0., 18.])
    back = np.array([[3., 0.], [3., 18.]])
    wall = np.full((18*24, 6*24), 5., np.float32)
    image, start, density = paving_deposits(stations, back, back-[2.6, 0.], 2.6, .15, .125,
                                          (.90, .60), .918, wall, np.zeros(2), 24)
    def band(v):
        return image[int(v*density[1]-start[1]), int(-start[0]):int(18*density[0]-start[0])]
    assert band(-.27)[:, 0].mean() > band(-.10)[:, 0].mean()+12
    assert band(.601)[:, 0].mean() > band(.30)[:, 0].mean()+6
    assert not np.array_equal(band(.30)[:108], band(.30)[108:216])


def test_forecourt_floor_cuts_crossing_faces_and_discards_buried_faces():
    from scripts.prepare_dealership_scene import clip_to_yard, yard_clip_planes

    wall = np.array([[0., 0., -1.], [2., 0., -1.], [2., 0., 3.], [0., 0., 3.]])
    faces = np.array([wall[[0, 1, 2]], wall[[0, 2, 3]], wall[[0, 1, 2]] - [0, 1, 5]])
    floor_z = .5
    points, uv = clip_to_yard(faces, faces[..., [0, 2]] / 4, yard_clip_planes(floor_z))
    assert points[..., 2].min() == floor_z
    assert (points[..., 1] == 0).all()
    np.testing.assert_allclose(uv, points[..., [0, 2]] / 4)
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    assert (normals[:, 1] < 0).all()
    assert -normals[:, 1].sum() / 2 == pytest.approx(2 * (3 - floor_z))


def test_forecourt_road_crown_and_shared_kerb_and_verge_edges():
    from scripts.prepare_dealership_scene import street_surfaces

    controls = np.array([[24., -94.], [18., -53.], [22., 40.], [-9., 83.]])
    def terrain(xy):
        return .02 * xy[:, 0] + .008 * xy[:, 1]

    sections = street_surfaces(controls, terrain)
    road, uv = sections["road"]
    def column(u):
        mask = uv[..., 0] == u
        stations = np.column_stack((uv[..., 1][mask], road[mask]))
        return np.unique(stations, axis=0)[:, 1:]

    near, crown, far = (column(u) for u in (0., .5, 1.))
    np.testing.assert_allclose(crown[:, :2], (near[:, :2] + far[:, :2]) / 2)
    np.testing.assert_allclose(near[:, 2], far[:, 2])
    for edge in (near, far):
        run = np.linalg.norm(edge[:, :2] - crown[:, :2], axis=1)
        np.testing.assert_allclose(run, 3.5)
        np.testing.assert_allclose((crown[:, 2] - edge[:, 2]) / run, .025)

    def check_vertices(surface, expected):
        actual = set(map(tuple, sections[surface][0].reshape(-1, 3).round(8)))
        assert all(tuple(point) in actual for point in expected.round(8))

    check_vertices("kerb", near)
    check_vertices("kerb", near + [0, 0, .125])

    def strip_edge(surface, v):
        points, uvs = sections[surface]
        mask = np.isclose(uvs[..., 1], v)
        stations = np.unique(np.column_stack((uvs[..., 0][mask], points[mask])), axis=0)
        return stations[:, 0], stations[:, 1:]

    # 2026-12-06: Distances follow the curved kerb. Both exposed faces share each joint.
    stone_u, kerb_back = strip_edge("kerb", 0.)
    distance = np.linalg.norm(np.diff(kerb_back, axis=0), axis=1)
    np.testing.assert_allclose(np.diff(stone_u) * 3 * (.914 + .004), distance)
    for v, z in ((.15 / .275, .125), (1., 0.)):
        u, points = strip_edge("kerb", v)
        np.testing.assert_allclose(u, stone_u)
        np.testing.assert_allclose(points, near + [0, 0, z])

    flag_u, first_course = strip_edge("footway", 0.)
    _, last_course = strip_edge("footway", 2.6 / (6 * .600))
    np.testing.assert_allclose(first_course, kerb_back)
    np.testing.assert_allclose(np.diff(flag_u) * 3 * .900, distance)
    np.testing.assert_allclose(np.linalg.norm((last_course - first_course)[:, :2], axis=1), 2.6)

    check_vertices("verge", far)
    verge_top = far.copy()
    verge_top[:, :2] += .25 * (far[:, :2] - crown[:, :2]) / 3.5
    verge_top[:, 2] += .10
    check_vertices("verge", verge_top)


def test_forecourt_centre_line_has_distinct_wear_on_each_dash(tmp_path, monkeypatch):
    from PIL import Image

    from scripts import prepare_dealership_scene as bake

    # 2026-12-06: Flat asphalt isolates differences in the paint from the underlying scan.
    Image.new("L", (32, 32), 100).save(tmp_path / bake.STREET_WEAR_MAP)
    monkeypatch.setattr(bake, "FORECOURT_MATERIALS", tmp_path)
    rgb = bake.marked_asphalt(21.)
    np.testing.assert_array_equal(rgb, bake.marked_asphalt(21.))
    ppm = round(rgb.shape[1] / (2 * bake.LANE_WIDTH))
    middle = rgb.shape[1] // 2
    dashes = []
    for station in (6.30, 12.30, 18.30):
        centre = round(station * ppm)
        dash = rgb[centre - 2 * ppm:centre + 2 * ppm, middle - 2:middle + 2, 0]
        assert np.median(dash) > 190
        assert np.percentile(dash, 5) < np.median(dash) - 10
        assert np.all(rgb[centre - round(2.5 * ppm), middle] == [92, 91, 90])
        assert all(np.mean(np.abs(dash.astype(float) - other)) > 4 for other in dashes)
        dashes.append(dash)


def test_forecourt_bay_wear_is_repeatable_and_distinct_between_dividers():
    from scripts.prepare_dealership_scene import (
        GROUND_MIN,
        YARD_PIXELS_PER_METRE,
        paint_bay_dividers,
    )

    ppm = YARD_PIXELS_PER_METRE
    xy = GROUND_MIN + np.array([[5., 0.], [5., 12.]])
    road = {"textureLength": 3., "persistentId": "test row"}

    def bake_row():
        mask = np.zeros((12 * ppm, 10 * ppm), np.uint8)
        paint_bay_dividers(mask, road, xy, np.array([0., 12.]), np.array([6., 6.]))
        return mask

    mask = bake_row()
    np.testing.assert_array_equal(mask, bake_row())
    bays = np.split(mask, 4)
    for i, bay in enumerate(bays):
        assert not bay[:2 * ppm].any()
        assert not bay[:, :2 * ppm].any() and not bay[:, 8 * ppm:].any()
        paint = bay[round(.97 * 3 * ppm), 2 * ppm:8 * ppm]
        assert np.median(paint) > 190
        for other in bays[:i]:
            other_paint = other[round(.97 * 3 * ppm), 2 * ppm:8 * ppm]
            assert np.mean(np.abs(paint.astype(float) - other_paint)) > 4


def test_forecourt_entrance_covers_bends_and_meets_the_car_park():
    from scripts.prepare_dealership_scene import (
        ENTRANCE_ID,
        GROUND_MAX,
        GROUND_MIN,
        road_mask,
        shape_entrance_verges,
    )

    drive = {"class": "DecalRoad", "material": "road_asphalt_2lane", "persistentId": ENTRANCE_ID,
             "nodes": [(-11, -8, 0, 4), (-4, -8, 0, 4), (-4, 2, 0, 4)]}
    lot = dict(drive, persistentId="yard", nodes=[(-12, 0, 0, 8), (5, 0, 0, 8)])
    def sample(rows, x, y):
        scale = np.array(rows.shape[1::-1]) / (GROUND_MAX - GROUND_MIN)
        col, row = (([x, y] - GROUND_MIN) * scale).astype(int)
        return rows[row, col]

    joined, lift = road_mask([drive, lot], np.asarray)
    yard_only, _ = road_mask([lot], np.asarray)
    assert sample(joined, -3, -9)[0] == 255
    assert sample(joined, -2.2, -9.8)[0] == 0
    assert sample(joined, -12, -8)[0] == 0
    np.testing.assert_array_equal(sample(joined, -4, 0), sample(yard_only, -4, 0))
    assert sample(joined, -1.5, -4.5)[0] == 255
    assert lift.max() == pytest.approx(.10)
    assert not lift[joined[..., 0] == 255].any()
    # 2026-12-06: A two-metre floor cell beside the inside return contains the
    # grass lip. Refinement must leave a single continuous, front-facing floor.
    corners = np.array([[-2., -6., 0.], [0., -6., 0.], [0., -4., 0.], [-2., -4., 0.]])
    surface = shape_entrance_verges(corners[[[0, 1, 2], [0, 2, 3]]], lift)
    normals = np.cross(surface[:, 1] - surface[:, 0], surface[:, 2] - surface[:, 0])
    assert normals[:, 2].min() > 0 and normals[:, 2].sum() / 2 == pytest.approx(4.)
    assert surface[..., 2].max() == pytest.approx(.10)
    assert np.any(normals[:, :2] != 0)
    edges = np.concatenate([surface[:, [i, (i+1) % 3]] for i in range(3)])
    vertices, ids = np.unique(edges.reshape(-1, 3), axis=0, return_inverse=True)
    unique_edges, counts = np.unique(np.sort(ids.reshape(-1, 2), axis=1), axis=0, return_counts=True)
    boundary = vertices[unique_edges[counts == 1], :2]
    assert (counts <= 2).all()
    on_min = (boundary == corners[0, :2]).all(axis=1)
    on_max = (boundary == corners[2, :2]).all(axis=1)
    assert (on_min | on_max).any(axis=1).all()
    ungraded, _ = road_mask([dict(drive, persistentId="yard")], np.asarray)
    assert sample(joined, -8, -8)[2] < sample(ungraded, -8, -8)[2]


def test_rooflight_cut_preserves_roof_area_and_sheet_alignment():
    from scripts.prepare_dealership_scene import atlas_regions, finish_uv

    corners = np.array([[0., 0., 1.], [4., 0., 1.], [4., 2., 2.], [0., 2., 2.]])
    triangles = corners[[0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
    uv = triangles[..., :2] / [4, 2]
    batches = atlas_regions(triangles, uv, [("rooflight", (.25, .25, .75, .75))], "unit_roof")
    area = {}
    for material, points, coords in batches:
        np.testing.assert_allclose(coords, points[..., :2] / [4, 2], atol=1e-12)
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        assert np.all(normals[:, 2] > 0)
        area[material] = normals[:, 2].sum() / 2
        expected = np.stack((points[..., 0], (2 * points[..., 1] + points[..., 2]) / np.sqrt(5)), axis=-1)
        np.testing.assert_allclose(finish_uv(points, material), expected / 2, atol=1e-12)
    assert area == pytest.approx({"rooflight": 2., "unit_roof": 6.})


def test_reception_frames_meet_the_glass_across_both_openings():
    from PIL import Image, ImageDraw

    from scripts.prepare_dealership_scene import reception_joinery

    faces = np.concatenate([p for p, _, _ in reception_joinery()])
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    exterior = faces[normals[:, 1] < -1e-9]
    assert exterior[..., 1].max() < .08
    # 2026-12-06: Dropping the donor casement's node transform opens a 15 mm
    # strip between its glass and rails. Check the silhouette at 2 mm per pixel.
    for left, right, bottom, top in ((.392, 1.699, .848, 1.845), (2.073, 3.139, -.135, 1.845)):
        mask = Image.new("1", (round((right - left) * 500), round((top - bottom) * 500)))
        draw = ImageDraw.Draw(mask)
        for triangle in exterior:
            coords = np.rint((triangle[:, [0, 2]] - [left, bottom]) * 500).astype(int)
            draw.polygon(list(map(tuple, coords)), fill=1)
        assert np.asarray(mask)[1:-1, 1:-1].all()


def test_bundled_dealership_trees_stand_on_grass_in_the_two_planting_areas():
    import io
    import json

    from PIL import Image

    from scripts.forecourt_props import TREES, surface_sampler
    from scripts.prepare_dealership_scene import FORECOURT_MATERIALS, GROUND_MIN

    scene_path = FORECOURT_MATERIALS.parent / "perryngton_forecourt.npz"
    inventory = json.loads(scene_path.with_suffix(".textures.json").read_bytes())["textures"]
    with np.load(scene_path) as scene:
        batches = json.loads(scene["batches"].item())
        bounds = scene["bounds_xy"]
        meshes = np.split(scene["vertices"], np.cumsum([n for _, n, _ in batches])[:-1])
        chunks = {inventory[name]["material"]: chunk for (name, _, _), chunk in zip(batches, meshes)}
        mask = np.array(Image.open(io.BytesIO(scene["road_mask"].tobytes())))
    offset = GROUND_MIN - bounds[0]
    terrain = chunks["forecourt"][:, :3].reshape(-1, 3, 3)
    height = surface_sampler(terrain)
    road = chunks["road"]
    edge = road[road[:, 3] == 1.]
    edge = edge[edge[:, 1].argsort()]
    hedge = chunks["roadside_hedge"]
    roadside = 0
    assert len(TREES) == 5
    for species, x, y, *_ in TREES:
        xy = np.array([x, y]) - offset
        col, row = ((xy-bounds[0]) / (bounds[1]-bounds[0]) * mask.shape[1::-1]).astype(int)
        assert mask[row, col, 0] == 0
        trunk = chunks[species+"_bark"]
        base = trunk[np.linalg.norm(trunk[:, :2]-xy, axis=1) < .6]
        assert abs(base[:, 2].min() - height(*xy)) < .04
        if xy[0] > np.interp(xy[1], edge[:, 1], edge[:, 0]):
            roadside += 1
            assert xy[0] < hedge[abs(hedge[:, 1]-xy[1]) < 1., 0].min()
        else:
            assert x < 0 and y > 5
    assert roadside == 3


def test_forecourt_bake_projects_soft_shadows_through_cutouts(monkeypatch):
    import io

    from PIL import Image
    from scipy.ndimage import map_coordinates

    from scripts import forecourt_lighting as lighting

    monkeypatch.setattr(lighting, "SHADOW_SIZE", 512)

    def quad(left, bottom, right, top, z):
        corners = np.array([(left, bottom, z), (right, bottom, z), (right, top, z), (left, top, z)])
        return corners[[0, 1, 2, 0, 2, 3]]

    vertices = np.zeros((18, 8), np.float32)
    vertices[:, :3] = np.vstack((quad(-6, -6, 6, 6, 0), quad(-.7, -.7, .7, .7, 2),
                                 quad(-.7, 1.8, .7, 3.2, 2)))
    images = {}
    for key, pixel in (("solid", (255, 255, 255)), ("hole", (255, 255, 255, 0))):
        data = io.BytesIO()
        Image.new("RGBA" if key == "hole" else "RGB", (1, 1), pixel).save(data, "PNG")
        images[key] = data.getvalue()
    atlas = lighting.bake_lighting(vertices, [("solid", 12, 0), ("hole", 6, 0)], images)
    indices = -vertices[:3, 5].astype(int) - 1
    texels = np.column_stack(np.unravel_index(indices, atlas.shape[:2]))

    def floor_light(x, y, channel=0):
        # 2026-12-07: All probes lie inside the first of the two floor triangles.
        weights = np.array([(6-x)/12, (x-y)/12, (y+6)/12])
        assert weights.min() >= 0
        return map_coordinates(atlas[..., channel], (weights @ texels)[:, None], order=1)[0]

    # 2026-12-07: At 2 m the reference sun casts 2.5 m towards the road
    # and 1.6 m along it. The feather straddles the far roof edge.
    shade, edge, sun = [int(floor_light(x, -1.58)) for x in (2.50, 3.20, 3.85)]
    assert 140 < shade < edge - 10 and edge + 10 < sun
    assert floor_light(2.50, .92) > shade + 30
    # 2026-12-08: The direct shadow disappears in the sky-only channel.
    assert abs(int(floor_light(2.50, -1.58, 1)) - int(floor_light(3.85, -1.58, 1))) < 8


def test_streetlight_filter_stays_local_on_a_narrow_wall_triangle():
    from scipy.ndimage import map_coordinates

    from scripts.forecourt_lighting import ATLAS_WIDTH, lighting_receivers

    vertices = np.zeros((3, 8), np.float32)
    vertices[:, :2] = [(0., 0.), (8., 0.), (0., .105)]
    *_, street = lighting_receivers(vertices, np.array([False]), street=True)
    chart = street[:, 0].reshape(-1, ATLAS_WIDTH)
    pixels = np.column_stack(np.unravel_index(-vertices[:, 5].astype(int)-1, chart.shape))
    weights = np.array([.05, .75, .20])
    sample = map_coordinates(chart, (weights @ pixels)[:, None], order=1)[0]
    assert abs(sample - weights @ vertices[:, 0]) < .001


def test_baked_street_diffuser_casts_a_penumbra(monkeypatch):
    import io

    from PIL import Image
    from scipy.ndimage import map_coordinates

    from scripts import forecourt_lighting as lighting

    monkeypatch.setattr(lighting, "SHADOW_SIZE", 512)
    monkeypatch.setattr(lighting, "light_directions", lambda: ())
    vertices = np.zeros((18, 8), np.float32)
    for i, (half, z) in enumerate(((5., 0.), (.28, 1.5), (.20, 3.))):
        square = np.array([(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)])
        order = [0, 2, 1, 0, 3, 2] if i == 2 else [0, 1, 2, 0, 2, 3]
        vertices[i*6:i*6+6, :3] = square[order]
    vertices[-6:, 4] = .9
    data = io.BytesIO()
    Image.new("RGB", (1, 1), "white").save(data, "PNG")
    batches = [("solid", 12, 0), ("solid", 6, lighting.STREET_LAMP_SURFACE)]
    atlas = lighting.bake_lighting(vertices, batches, {"solid": data.getvalue()})
    indices = -vertices[:3, 5].astype(int) - 1
    texels = np.column_stack(np.unravel_index(indices, atlas.shape[:2]))
    # 2026-12-08: At twice the blocker distance, a point lamp ends its
    # shadow at x=.56. This .4 m diffuser feathers it from .36 to .76.
    x = np.array([.25, .46, .56, .66, .9])
    weights = np.column_stack(((5.-x)/10., x/10., np.full(len(x), .5)))
    levels = map_coordinates(atlas[..., 2], (weights @ texels).T, order=1).astype(int)
    assert levels[0] == 0 and levels[-1] > 150
    assert (np.diff(levels) > 4).all()
    assert not atlas[..., 3].any()


def test_foliage_keeps_partial_coverage_from_both_sides(textured_renderer):
    import moderngl

    from beamxp.preview_dealership import (
        COURTYARD_SURFACE,
        FOLIAGE_SURFACE,
        INWARD,
        DealershipRenderer,
    )

    renderer, _ = textured_renderer
    vertices = np.zeros((6, 8), np.float32)
    vertices[:, :2] = [(-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)]
    vertices[:, 5] = 1.
    white = np.full((1, 1, 3), 255, np.uint8)
    leaf = np.array([[[20, 40, 10, 64]]], np.uint8)
    batches = [(COURTYARD_SURFACE, 0, white), (FOLIAGE_SURFACE, 6, leaf)]
    yard = DealershipRenderer(renderer.ctx, (vertices, batches, white, white, white, white[..., 0], np.zeros(40),
                                              np.array([[-10, -10], [10, 10]]), 2.))
    fbo = renderer.ctx.simple_framebuffer((100, 100))
    try:
        yard.park(renderer.scene)
        axes = np.array([[INWARD[1], -INWARD[0]], INWARD])
        mvp = np.eye(4, dtype="f4")
        mvp[:2, :2] = axes
        mvp[:2, 3] = -(axes @ yard.origin[:2] + [0., yard.setback])
        mvp[2, :] = 0
        fbo.use()
        renderer.ctx.enable(moderngl.DEPTH_TEST)
        for _ in range(2):
            coverage = []
            for depth_only in (False, True):
                fbo.clear(depth=1.)
                yard.draw(renderer.scene, mvp, occlusion_only=depth_only)
                data = fbo.read(attachment=-1, components=1, dtype="f4")
                coverage.append(np.frombuffer(data, np.float32).reshape(100, 100)[10:-10, 10:-10] < 1.)
            assert .22 < coverage[0].mean() < .28
            np.testing.assert_array_equal(*coverage)
            mvp[0] *= -1.
    finally:
        fbo.release()
        yard.release()


def test_baked_forecourt_bounds_and_perimeter_depth(textured_renderer):
    from beamxp.preview_dealership import (
        COURTYARD_SURFACE,
        INWARD,
        STREET_SURFACE,
        load_forecourt,
    )

    renderer, _ = textured_renderer
    vertices, batches, _, mask, _, _, _, bounds, radius = load_forecourt()
    assert len(vertices) == sum(count for _, count, _ in batches)
    chunks = np.split(vertices, np.cumsum([count for _, count, _ in batches])[:-1])
    floor, = [chunk for chunk, (mode, _, _) in zip(chunks, batches) if mode == COURTYARD_SURFACE]
    street, = [chunk for chunk, (mode, _, _) in zip(chunks, batches) if mode == STREET_SURFACE]
    # 2026-12-06: The road's wear atlas spans its entire visible length once.
    assert 0 <= street[:, 4].min() < street[:, 4].max() <= 1
    # 2026-12-06: Sample the baked earth channel from the asphalt edge into the grass.
    edge = np.unique(street[street[:, 3] == 1., :2], axis=0)
    edge = edge[(edge[:, 1] > bounds[0, 1] + 1.) & (edge[:, 1] < bounds[1, 1] - 1.)]
    sample_xy = edge[:, None, :] + [[.02, 0.], [.10, 0.], [.30, 0.]]
    col, row = ((sample_xy - bounds[0]) / (bounds[1] - bounds[0]) * mask.shape[1::-1]).astype(int).T
    contact, slope, turf = mask[row, col, 3]
    assert np.all(contact > 190) and np.all((slope > 90) & (slope < 165)) and np.all(turf == 0)
    assert vertices[:, 2].min() == floor[:, 2].min()
    assert (vertices[:, :2] >= bounds[0]).all() and (vertices[:, :2] <= bounds[1]).all()
    np.testing.assert_allclose(bounds[1] - bounds[0], (50., 50.))
    margin = np.minimum(vertices[:, :2] - bounds[0], bounds[1] - vertices[:, :2])
    assert radius == 6.
    assert np.linalg.norm(np.maximum(radius - margin, 0), axis=1).max() <= radius + 1e-5
    renderer.render(160, 160, **CAMERA, show_textures=True)
    yard = renderer.dealership
    # 2026-12-06: Look straight down at the 50 m yard with a 5 m sky margin,
    # giving five pixels per metre to probe coverage across all four edges.
    axes = np.array([[INWARD[1], -INWARD[0]], INWARD])
    centre = bounds.mean(axis=0) + [0, yard.setback] + axes @ yard.origin[:2]
    mvp = np.eye(4, dtype="f4")
    mvp[:2, :2] = axes / 30
    mvp[:2, 3] = -centre / 30
    mvp[2, 2] = -.01
    fbo = renderer.ctx.simple_framebuffer((300, 300))
    try:
        fbo.use()
        for occlusion_only in (False, True):
            fbo.clear(depth=1.)
            yard.draw(renderer.scene, mvp, occlusion_only=occlusion_only)
            depth = np.frombuffer(fbo.read(attachment=-1, components=1, dtype="f4"), np.float32).reshape(300, 300)
            coverage = depth < 1.
            for side in (coverage, coverage[::-1], coverage.T, coverage.T[::-1]):
                strips = side[:, 70:230].mean(axis=1)
                assert strips[:25].max() == 0
                assert 0 < strips[27] < strips[32] < strips[37] <= 1
                assert strips[40:60].min() == 1
            corner_size = int(radius * 5)
            offsets = radius - (np.arange(corner_size) + .5) / 5
            arc_depth = radius - np.hypot(offsets[:, None], offsets)
            for oriented in (coverage, coverage[::-1], coverage[:, ::-1], coverage[::-1, ::-1]):
                corner = oriented[25:25 + corner_size, 25:25 + corner_size]
                assert not corner[arc_depth < -.1].any()
                assert .35 < corner[(arc_depth > .8) & (arc_depth < 1.2)].mean() < .65
                assert corner[arc_depth > 3.1].all()
    finally:
        fbo.release()


def test_dealership_floor_and_walls_allow_inspection(textured_renderer):
    from beamxp.preview_dealership import SKY

    renderer, _ = textured_renderer
    renderer.set_visible(set())
    grid = np.asarray(renderer.render(200, 200, **CAMERA))
    assert renderer.dealership is None

    def centre(pitch, yaw=0, distance=4):
        image = renderer.render(200, 200, target=(0, 0, 1), pitch=pitch, yaw=yaw,
                                distance=distance, show_textures=True)
        return np.asarray(image)[100, 100]

    sky = np.array(SKY) * 255
    above = renderer.render(200, 200, target=(0, 0, 75), pitch=-1.2, yaw=0, distance=4, show_textures=True)
    np.testing.assert_allclose(centre(-1.2), np.asarray(above)[100, 100], atol=1)
    assert not np.allclose(centre(1.2), sky, atol=8)
    for yaw in (-1., preview.DEFAULT_YAW, 2.4, 3.9):
        assert not np.allclose(centre(0, yaw), sky, atol=8)
    # 2026-12-06: The 12 m orbit enters the nearest warehouse. Its inner
    # wall must expose the same yard surface seen along this ray at 4 m.
    np.testing.assert_allclose(centre(0, 5.15, 12), centre(0, 5.15, 4), atol=8)
    assert not np.allclose(centre(0, preview.DEFAULT_YAW + np.pi, 24), sky, atol=8)
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) is None
    np.testing.assert_array_equal(renderer.render(200, 200, **CAMERA), grid)


@pytest.mark.parametrize("stock", [False, True])
def test_dealership_roof_hides_vehicle_and_outlines_and_blocks_picking(textured_renderer, stock):
    from types import SimpleNamespace

    renderer, upload = textured_renderer
    upload(np.full((16, 16, 4), [255, 0, 0, 255], np.uint8))
    outside = {**CAMERA, "yaw": preview.DEFAULT_YAW + np.pi, "pitch": .27, "distance": 28.,
               "show_stock": stock, "show_textures": True}
    renderer.set_visible(set())
    yard = np.asarray(renderer.render(200, 200, **outside))
    renderer.set_visible(None)
    renderer.set_selection({"panel"})
    point = np.array([[0, 0, 1, 1, 0, 0]], np.float32)
    renderer.structures.set_model(SimpleNamespace(drawing=lambda *a, **kw: {
        "lines": point[:0], "points": point, "point_reasons": ["selected"],
    }))
    for diagnostics in (False, True):
        roof = np.asarray(renderer.render(200, 200, **outside, show_structures=diagnostics))
        np.testing.assert_allclose(roof[80:120, 80:120], yard[80:120, 80:120], atol=1)
    assert renderer.pick(100, 100, width=200, height=200, **outside) is None
    assert renderer.pick(100, 100, width=200, height=200, **outside, show_dealership=False) == "panel"
    below = {**outside, "pitch": -.9, "distance": 3.}
    assert renderer.pick(100, 100, width=200, height=200, **below) == "panel"

    renderer.set_selection(set())
    over_edge = {**outside, "pitch": .84, "distance": 24.}
    def red_panel(show_dealership):
        image = np.asarray(renderer.render(320, 320, **over_edge, show_dealership=show_dealership)).astype(int)
        return (image[..., 0] - image[..., 1] > 125) & (image[..., 2] < 70)
    panel = red_panel(False)
    seen = np.count_nonzero(panel & red_panel(True))
    assert .15 * panel.sum() < seen < .85 * panel.sum()


def test_dealership_reuses_assets_and_parks_each_config(textured_renderer):
    from dataclasses import replace

    renderer, _ = textured_renderer
    renderer.render(200, 200, **CAMERA, show_textures=True)
    dealership = renderer.dealership
    resources = tuple(dealership.resources)
    origin = dealership.origin.copy()
    offset = np.array([1., 2., 3.], dtype=np.float32)
    scene = renderer.scene
    for stock_vertices, stock_offset in ((scene.verts_stock, 0), (scene.verts_stock + offset, offset)):
        renderer.upload_scene(replace(scene, verts_converted=scene.verts_converted + offset,
                                      verts_stock=stock_vertices))
        renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True)
        assert renderer.dealership is dealership and tuple(dealership.resources) == resources
        np.testing.assert_allclose(dealership.origin, origin + stock_offset)


def test_gpu_texture_orientation_mirroring_visibility_and_selection(textured_renderer):
    renderer, upload = textured_renderer
    pixels = np.full((32, 32, 4), (0, 0, 255, 255), np.uint8)
    pixels[:16, :16] = [255, 0, 0, 255]
    pixels[:16, 16:] = [0, 255, 0, 255]
    upload(pixels)
    stock = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True)).astype(int)
    converted = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert stock[75, 75, 0] > stock[75, 75, 1] + 150
    assert stock[75, 125, 1] > stock[75, 125, 0] + 150
    assert stock[125, 75, 2] > stock[125, 75, 0] + 150
    np.testing.assert_allclose(converted[75, 75], stock[75, 125], atol=2)
    renderer.set_selection({"panel"})
    selected = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert (np.abs(selected - converted).sum(axis=2) > 30).sum() > 100
    renderer.set_visible(set())
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) is None


def test_gpu_alpha_holes_are_transparent_to_render_and_pick(textured_renderer):
    renderer, upload = textured_renderer
    pixels = np.full((32, 32, 4), (255, 0, 0, 255), np.uint8)
    pixels[8:24, 8:24, 3] = 0
    upload(pixels)
    renderer.set_visible(set())
    backdrop = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    renderer.set_visible(None)
    image = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    np.testing.assert_array_equal(image[100, 100], backdrop[100, 100])
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) is None
    assert renderer.pick(60, 100, width=200, height=200, **CAMERA, show_textures=True) == "panel"


@pytest.mark.parametrize("show_dealership,minimum", [(False, 220), (True, 160)])
def test_plate_artwork_and_backing_render_and_pick_from_their_authored_sides(textured_renderer, show_dealership, minimum):
    from beamxp.preview_scene_cache import SceneAssemblyCache
    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, _ = textured_renderer
    quad = renderer.scene.verts_stock
    triangles = renderer.scene.triangles
    front_uv = renderer.scene.uvs.copy()
    front_uv[:, 0] = .5 + .5 * front_uv[:, 0]
    geometry = preview.DaeGeometry(
        geoms={"g": (np.vstack((quad, quad)), np.vstack((triangles[:, ::-1], triangles + 4)))},
        nodes={"node": [(np.eye(4), "g")]}, node_matrices={"node": np.eye(4)},
        uvs={"g": {0: np.vstack((np.tile([.125, .5], (4, 1)), front_uv)).astype(np.float32)}},
        symbols={"g": [(0, 4, "paint")]})
    matrix = np.eye(4).ravel().tolist()
    panel = {"mesh": "panel", "node": "node", "dae": 0, "matrix": matrix}
    plate = {**panel, "mesh": "plate", "plate_side": "rear", "mode": "mirror", "stock_matrix": matrix,
             "matrix": np.diag([-1, 1, 1, 1]).ravel().tolist()}
    scene = SceneAssemblyCache().build({
        "instances": [panel, plate], "dae_files": [{"geometry": geometry, "zip": "car.zip", "dae_path": "car.dae"}]})
    assert scene.plate_winding == {4: (True, False)}
    renderer.upload_scene(scene)
    renderer.set_visible({"plate"})
    pixels = np.full((64, 64, 4), (255, 0, 0, 255), np.uint8)
    pixels[:, :16] = (0, 0, 255, 255)
    pixels[:, 45:52, 3] = 0
    key = decoded_texture_cache().store_pixels(pixels)
    material = {"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["node"], "material": "paint",
                "key": key, "plate_side": "rear", "cutoff": .5, "translucent": False,
                "recipe": {"material": {"doubleSided": "0"}}}
    for needed in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(needed)
    renderer.textures.rebuild()
    for stock in (True, False):
        front = {**CAMERA, "show_textures": True, "show_stock": stock, "show_dealership": show_dealership}
        back = {**front, "yaw": np.pi}
        image = np.asarray(renderer.render(200, 200, **front))
        assert image[100, 70, 0] > minimum and image[100, 70, 2] < 20
        assert renderer.pick(100, 100, width=200, height=200, **front) is None
        image = np.asarray(renderer.render(200, 200, **back))
        assert image[100, 100, 2] > minimum and image[100, 100, 0] < 20
        assert renderer.pick(100, 100, width=200, height=200, **back) == "plate"

    # 2026-11-25: A double-sided stock material exposes the backing through
    # the hole in its print, including when both views reuse the same pixels.
    assert not renderer.textures.set_materials([{**material, "stock_recipe": {"material": {"doubleSided": True}}}])
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True, show_stock=True) == "plate"
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) is None


def test_pending_correction_is_grey_without_rebinding_or_releasing_maps(textured_renderer, monkeypatch):
    from unittest.mock import Mock

    renderer, upload = textured_renderer
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    original = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    resident, buffers = dict(renderer.textures.resident), renderer.textures.ibo.read()
    rebuild = Mock(wraps=renderer.textures.rebuild)
    monkeypatch.setattr(renderer.textures, "rebuild", rebuild)
    renderer.textures.set_pending_meshes(None)
    grey = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    assert np.ptp(grey[100, 100, :3]) <= 1
    assert grey[100, 100, 0] > 100
    assert original[100, 100, 0] > original[100, 100, 1] + 150
    assert renderer.pick(100, 100, width=200, height=200, **CAMERA, show_textures=True) == "panel"
    renderer.textures.set_pending_meshes(())
    np.testing.assert_array_equal(original, np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)))
    assert renderer.textures.resident == resident
    assert renderer.textures.ibo.read() == buffers
    rebuild.assert_not_called()


def test_pending_mesh_does_not_grey_other_meshes_sharing_its_texture(textured_renderer):
    from dataclasses import replace

    renderer, upload = textured_renderer
    scene = replace(renderer.scene,
                    groups={"panel": [(0, 1, 0, 4)], "other": [(1, 2, 0, 4)]},
                    surfaces=(Surface("car.zip", "car.dae", "panel", "paint", "paint", 0, 1, "panel"),
                              Surface("car.zip", "car.dae", "panel", "paint", "paint", 1, 2, "other")))
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    resident = dict(renderer.textures.resident)
    renderer.textures.set_pending_meshes({"panel"})
    image = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True))
    assert np.ptp(image[125, 125, :3]) <= 1
    assert image[75, 75, 0] > image[75, 75, 1] + 150
    assert renderer.textures.resident == resident
    renderer.textures.set_pending_meshes(None)
    renderer.textures.set_pending_meshes(())
    assert renderer.textures.pending_count == 0
    assert renderer.textures.resident == resident


def test_corrected_pixels_switch_live_and_original_and_skip_keep_source(textured_renderer):
    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, upload = textured_renderer
    pixels = np.full((16, 16, 4), (255, 0, 0, 255), np.uint8)
    upload(pixels)
    original = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True))
    source = renderer.textures.materials[0]
    corrected_key = decoded_texture_cache().store_pixels(np.full_like(pixels, (0, 255, 0, 255)))
    material = {**source, "key": corrected_key, "stock_key": source["key"], "uncorrected_key": source["key"]}
    for key in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(key)
    renderer.textures.rebuild()
    corrected = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    assert corrected[100, 100, 1] > corrected[100, 100, 0] + 150
    np.testing.assert_array_equal(original, np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True)))
    renderer.textures.scene.modes["panel"] = "skip"
    renderer.textures.set_materials([material])
    skipped = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True))
    assert skipped[100, 100, 0] > skipped[100, 100, 1] + 150


def test_unchecked_shared_panel_draws_resident_source_on_immediate_skip(textured_renderer):
    from dataclasses import replace
    from types import SimpleNamespace

    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, upload = textured_renderer
    scene = renderer.scene
    scene.uvs1 = scene.uvs.copy()
    scene.normals_converted = scene.normals_stock = np.tile(np.float32([0, -1, 0]), (len(scene.verts_stock), 1))
    renderer.upload_scene(scene)
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    scene.texture_payload = {'texture_correction_meshes': []}
    scene.corrected_geometry_meshes = {'panel'}
    source = renderer.textures.materials[0]
    green = decoded_texture_cache().store_pixels(np.full((16, 16, 4), (0, 255, 0, 255), np.uint8))
    materials = [{**source, 'key': green, 'stock_key': source['key'], 'uncorrected_key': source['key']}]
    for key in renderer.textures.set_materials(materials):
        assert renderer.textures.upload(key)
    renderer.textures.rebuild()
    mirrored = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert mirrored[100, 100, 1] > mirrored[100, 100, 0] + 150

    def bind(maps, *, pending):
        assert pending and not renderer.textures.set_materials(maps)

    viewer = SimpleNamespace(scene=scene, renderer=renderer, _texture_materials=materials,
                             set_texture_materials=bind, request_render=lambda: None)
    edited = replace(scene, modes={'panel': 'skip'}, verts_converted=scene.verts_stock.copy())
    edited.immediate_pose_meshes = edited.pose_source_texture_meshes = frozenset({'panel'})
    assert preview.MeshPreview.update_scene_pose(viewer, edited)
    skipped = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert skipped[100, 100, 0] > skipped[100, 100, 1] + 150


@pytest.mark.parametrize('instance_name', ['other', 'other#1'])
def test_unchecked_mirror_keeps_source_when_sharing_corrected_atlas(textured_renderer, instance_name):
    from dataclasses import replace

    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, upload = textured_renderer
    scene = replace(renderer.scene,
                    verts_converted=renderer.scene.verts_stock.copy(),
                    groups={'panel': [(0, 1, 0, 4)], instance_name: [(1, 2, 0, 4)]},
                    modes={'panel': 'mirror', instance_name: 'mirror'},
                    alias_to_mesh={instance_name: 'other'},
                    texture_payload={'texture_correction_meshes': ['other']},
                    surfaces=(Surface('car.zip', 'car.dae', 'panel', 'paint', 'paint', 0, 1, 'panel'),
                              Surface('car.zip', 'car.dae', 'panel', 'paint', 'paint', 1, 2, instance_name)))
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    upload(np.full((16, 16, 4), (255, 0, 0, 255), np.uint8))
    source = renderer.textures.materials[0]
    key = decoded_texture_cache().store_pixels(np.full((16, 16, 4), (0, 255, 0, 255), np.uint8))
    material = {**source, 'key': key, 'stock_key': source['key'], 'uncorrected_key': source['key']}
    for needed in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(needed)
    renderer.textures.rebuild()
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=True, show_textures=True)).astype(int)
    assert picture[125, 125, 0] > picture[125, 125, 1] + 150
    assert picture[75, 75, 0] > picture[75, 75, 1] + 150
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert picture[125, 125, 0] > picture[125, 125, 1] + 150
    assert picture[75, 75, 1] > picture[75, 75, 0] + 150
    scene.texture_payload['texture_correction_meshes'] = []
    renderer.textures.set_materials([material])
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert picture[75, 75, 0] > picture[75, 75, 1] + 150
    # 2026-11-15: Exported atlas-dependent pieces still use matching maps.
    scene.corrected_geometry_meshes = ['other']
    for needed in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(needed)
    renderer.textures.rebuild()
    picture = np.asarray(renderer.render(200, 200, **CAMERA, show_textures=True)).astype(int)
    assert picture[75, 75, 1] > picture[75, 75, 0] + 150


@pytest.mark.parametrize("show_dealership,contrast", [(False, 150), (True, 130)])
def test_livery_uses_uv1_while_opacity_and_picking_use_uv0(textured_renderer, show_dealership, contrast):
    from beamxp.preview_layers import layer_plan
    from beamxp.preview_texture_renderer import decoded_texture_cache

    renderer, _ = textured_renderer
    scene = renderer.scene
    scene.uvs1 = scene.uvs.copy()
    scene.uvs1[:, 0] = 1 - scene.uvs1[:, 0]
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    cache = decoded_texture_cache()
    pixels = np.full((32, 32, 4), (255, 0, 0, 255), np.uint8)
    pixels[:, 16:] = [0, 255, 0, 255]
    mask = np.full_like(pixels, 255)
    mask[8:24, 8:24, 0] = 0
    key, mask_key = cache.store_pixels(pixels), cache.store_pixels(mask)
    plan = layer_plan({"material": {"version": 1.5, "alphaTest": True, "Stages": [
        {"baseColorMap": "base", "diffuseMapUseUV": 1, "opacityMap": "mask"}]},
        "maps": {"base": {"key": key}, "mask": {"key": mask_key}}})
    material = {"source_zip": "car.zip", "dae_member": "car.dae", "nodes": ["panel"], "material": "paint",
                "key": key, "layers": plan, "stock_layers": plan, "cutoff": .5, "translucent": False}
    for needed in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(needed)
    renderer.textures.rebuild()
    view = {**CAMERA, "show_textures": True, "show_stock": True, "show_dealership": show_dealership}
    picture = np.asarray(renderer.render(200, 200, **view))
    assert int(picture[60, 60, 1]) > int(picture[60, 60, 0]) + contrast
    assert int(picture[60, 140, 0]) > int(picture[60, 140, 1]) + contrast
    assert renderer.pick(100, 100, width=200, height=200, **view) is None
    assert renderer.pick(60, 60, width=200, height=200, **view) == "panel"


def test_gpu_budget_reduces_resolution_without_dropping_either_view(textured_renderer, monkeypatch):
    from beamxp import preview_texture_renderer

    renderer, upload = textured_renderer
    original = np.full((32, 32, 4), (255, 0, 0, 255), np.uint8)
    upload(original)
    material = renderer.textures.materials[0]
    corrected_key = preview_texture_renderer.decoded_texture_cache().store_pixels(np.full_like(original, (0, 255, 0, 255)))
    monkeypatch.setattr(preview_texture_renderer, "GPU_BYTES", 3000)
    material = {**material, "key": corrected_key, "stock_key": material["key"], "size": (32, 32)}
    for key in renderer.textures.set_materials([material]):
        assert renderer.textures.upload(key)
    renderer.textures.rebuild()
    assert renderer.textures.bytes <= 3000
    assert {texture.size for texture, _ in renderer.textures.resident.values()} == {(16, 16)}
    for stock, channel in ((True, 0), (False, 1)):
        picture = np.asarray(renderer.render(200, 200, **CAMERA, show_stock=stock, show_textures=True))
        assert picture[100, 100, channel] > 150
