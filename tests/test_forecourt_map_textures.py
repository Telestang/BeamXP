import io
import zipfile
from pathlib import PurePosixPath

import pytest
from PIL import Image

from mesh_segmentation_transform.mirror_texture_for_rhd import dds_surface_layout
from scripts.build_forecourt_map import write_texture


@pytest.mark.parametrize(("opacity", "suffix", "codec"), [(False, "color", "bc7_srgb"), (True, "data", "bc4")])
def test_forecourt_material_texture_preserves_midtones(opacity, suffix, codec):
    pixels = Image.new("L" if opacity else "RGB", (23, 1), 128 if opacity else (128, 128, 128))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        reference = write_texture(archive, "midgrey", pixels, opacity=opacity)
    assert reference.endswith(f".{suffix}.png")
    member = PurePosixPath(reference.lstrip("/")).with_suffix(".dds").as_posix()
    with zipfile.ZipFile(buffer) as archive:
        data = archive.read(member)
    layout = dds_surface_layout(data)
    assert layout.codec == codec
    assert (layout.width, layout.height) == (32, 16)
    assert layout.levels[-1][:2] == (1, 1)
    with Image.open(io.BytesIO(data)) as decoded:
        assert abs(decoded.convert("L").getpixel((0, 0)) - 128) <= 1
