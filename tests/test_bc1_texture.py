"""2026-10-24: BC1 sRGB decoding, same-format writing and transparency."""

import struct

import numpy as np
import pytest
from PIL import Image

from beamxp.core.texture_image import open_texture_image
from mesh_segmentation_transform import mirror_texture_for_rhd as mt


@pytest.mark.parametrize("codec,dxgi", [("bc1", 71), ("bc1_srgb", 72)])
@pytest.mark.parametrize("size", [(1, 1), (2, 4), (9, 5), (64, 32)])
def test_real_bc1_roundtrip_preserves_format_size_and_complete_mips(tmp_path, codec, dxgi, size):
    width, height = size
    pixels = np.full((height, width, 4), (255, 0, 0, 255), dtype=np.uint8)
    path = tmp_path / 'image.dds'
    mt.write_dds(path, pixels, codec)
    original = path.read_bytes()
    assert struct.unpack_from('<I', original, 128)[0] == dxgi
    assert mt.source_dds_codec(path) == codec
    layout = mt.dds_surface_layout(original)
    assert layout is not None
    assert layout.block_bytes == 8 and layout.levels[-1][:2] == (1, 1)
    with open_texture_image(path) as image:
        assert image.size == size
        np.testing.assert_array_equal(np.asarray(image), pixels)
    assert path.read_bytes() == original
    for w, h, offset, length in layout.levels:
        # 2026-10-24: Decode every mip independently, including sub-block
        # tails, to detect wrong native buffer sizes or uninitialised bytes.
        header = bytearray(original[:148])
        struct.pack_into('<2I', header, 12, h, w)
        struct.pack_into('<I', header, 28, 1)
        mip = tmp_path / 'mip.dds'
        mip.write_bytes(header + original[offset:offset + length])
        with open_texture_image(mip) as image:
            np.testing.assert_array_equal(np.asarray(image), np.full((h, w, 4), (255, 0, 0, 255), np.uint8))
    mt.write_dds(path, pixels, codec)
    assert path.read_bytes() == original


def test_decode_known_three_colour_block_preserves_transparency_and_encoded_values(tmp_path):
    path = tmp_path / 'alpha.dds'
    mt.write_dds(path, np.zeros((4, 4, 4), np.uint8), 'bc1_srgb')
    header = bytearray(path.read_bytes()[:148])
    struct.pack_into('<I', header, 28, 1)
    # 2026-10-24: Ascending blue/red endpoints, with 0/1/midpoint/transparent
    # repeated across each row. Expected RGB565 endpoint expansion is exact.
    path.write_bytes(header + struct.pack('<HHI', 31, 63488, 0xe4e4e4e4))
    before = path.read_bytes()
    with open_texture_image(path) as image:
        expected = np.tile(np.array([[0, 0, 255, 255], [255, 0, 0, 255],
                                     [127, 0, 127, 255], [0, 0, 0, 0]], np.uint8), (4, 1, 1))
        np.testing.assert_array_equal(np.asarray(image), expected)
        assert image.info['gamma'] == pytest.approx(1 / 2.2)
    assert path.read_bytes() == before


def test_encoder_keeps_one_bit_alpha_at_each_mip(tmp_path):
    pixels = np.full((16, 16, 4), (0, 255, 0, 255), np.uint8)
    pixels[:8, :8, 3] = 0
    pixels[8:, 8:, 3] = 0
    pixels[2, 12, 3] = 0
    path = tmp_path / 'alpha.dds'
    mt.write_dds(path, pixels, 'bc1_srgb')
    data = path.read_bytes()
    layout = mt.dds_surface_layout(data)
    for level, (w, h, offset, length) in zip(mt.mip_chain(pixels), layout.levels):
        header = bytearray(data[:148])
        struct.pack_into('<2I', header, 12, h, w)
        struct.pack_into('<I', header, 28, 1)
        mip = tmp_path / 'mip.dds'
        mip.write_bytes(header + data[offset:offset + length])
        with open_texture_image(mip) as image:
            decoded = np.asarray(image)
        np.testing.assert_array_equal(decoded[:, :, 3] == 255, level[:, :, 3] >= 128)
        assert np.all(decoded[decoded[:, :, 3] == 255, :3] == [0, 255, 0])


def test_bc1_partial_correction_preserves_srgb_and_untouched_blocks(tmp_path):
    pixels = np.full((64, 64, 4), (255, 0, 0, 255), np.uint8)
    source = tmp_path / 'source.dds'
    output = tmp_path / 'corrected.dds'
    mt.write_dds(source, pixels, 'bc1_srgb')
    corrected = pixels.copy()
    corrected[8:16, 8:16] = (0, 255, 0, 255)
    changed = np.any(corrected != pixels, axis=2)
    info = mt.write_dds(output, corrected, mt.source_dds_codec(source), source=source, changed=changed)
    assert info['codec'] == 'bc1_srgb' and info['reusedBlocks'] > 0
    before, after = source.read_bytes(), output.read_bytes()
    layout = mt.dds_surface_layout(before)
    w, h, offset, length = layout.levels[0]
    kept = np.ones(length // 8, bool)
    kept[mt.changed_block_indices(changed, w, h)] = False
    np.testing.assert_array_equal(np.frombuffer(before[offset:offset+length], np.uint8).reshape(-1, 8)[kept],
                                  np.frombuffer(after[offset:offset+length], np.uint8).reshape(-1, 8)[kept])
    with open_texture_image(output) as image:
        np.testing.assert_array_equal(np.asarray(image), corrected)
    mt.write_dds(output, pixels, 'bc1_srgb', source=source, changed=np.zeros_like(changed))
    assert output.read_bytes() == before


def test_other_images_still_use_pillow_and_unrelated_unsupported_dds_still_fails(tmp_path):
    png = tmp_path / 'ordinary.png'
    Image.new('RGB', (2, 2), 'red').save(png)
    with open_texture_image(png) as image:
        assert image.getpixel((0, 0)) == (255, 0, 0)
    path = tmp_path / 'unsupported.dds'
    mt.write_dds(path, np.zeros((4, 4, 4), np.uint8), 'bc1')
    data = bytearray(path.read_bytes())
    struct.pack_into('<I', data, 128, 1000)
    path.write_bytes(data)
    with pytest.raises(NotImplementedError):
        open_texture_image(path)
