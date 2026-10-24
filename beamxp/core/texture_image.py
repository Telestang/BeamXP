"""2026-10-24: Pillow texture loading with BC1 sRGB DDS compatibility."""

import io
import struct
from pathlib import Path

from PIL import Image


def open_texture_image(path: Path | str) -> Image.Image:
    try:
        return Image.open(path)
    except NotImplementedError:
        data = bytearray(Path(path).read_bytes())
        if (len(data) < 148 or data[:4] != b"DDS " or data[84:88] != b"DX10"
                or struct.unpack_from("<I", data, 128)[0] != 72):
            raise
        # 2026-10-24: Pillow's DdsImageFile._open accepts BC1_UNORM (71),
        # but not BC1_UNORM_SRGB (72). Both use identical BC1 blocks; decoding
        # returns stored colour values, without a transfer-function conversion.
        # Adapt only the in-memory decoder header; retain the source on disk
        # so source_dds_codec and compressed-block reuse still see format 72.
        struct.pack_into("<I", data, 128, 71)
        with io.BytesIO(data) as stream:
            image = Image.open(stream)
            image.load()
        image.info["gamma"] = 1 / 2.2
        return image
