"""Content identities for the reviewed BeamNG racing-interior DDS sources."""

import hashlib
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DIRECTORY = "vehicles/common/racinginterior/"
INTERIOR = "generic_racing_interior"
GAUGES = "grp_gauges"
COLOUR = "_b.color.dds"
METAL = "_m.data.dds"
ROUGH = "_r.data.dds"
GLOW = "_glow.color.dds"

# 2026-11-24: SHA-256 of each complete, decompressed ZIP member, including DDS mipmaps.
STOCK_SHA256 = {
    "generic_racing_interior_alcantar_ao.data.dds": "4de2da434f9cc9c8cf84d356be047fafffeaec08b138bb91e3dd69be049f3cf9",
    "generic_racing_interior_alcantar_b.color.dds": "ccba05d62275c7c38d53e49302f835e3354cd2a31e4393af4b4fd554bbeea990",
    "generic_racing_interior_alcantar_m.data.dds": "70e9886900d2c95adc2e49fa16ce79f6cd4b49414afd6bf4fb85266acb5c8278",
    "generic_racing_interior_alcantar_nm.normal.dds": "79f32ab1e37aed77329d2d79a5c200a57de94247624bc94390bbd25a17020f00",
    "generic_racing_interior_alcantar_r.data.dds": "0c20f2d766ef901e3481f52daf4d1941c5551a15f73301b7238e5ffa53170793",
    "generic_racing_interior_alumin_ao.data.dds": "511089bb2f492d098368debc0102bb7d998105355be59e3f1e0ab89c9c14a810",
    "generic_racing_interior_alumin_b.color.dds": "42b6e2208dc77575476e68bcd14e534a77b3b820115ad20c9349ad90aa6c2ebe",
    "generic_racing_interior_alumin_m.data.dds": "27bb2093dcf42ce3bb82d4d1c36264da7c61231becfe01c9889cef258faf2f0f",
    "generic_racing_interior_alumin_nm.normal.dds": "9cfb4022b1278b6c0fa7648096bfae4ebb4fe268b6ef835fdfcfed3ac88426e0",
    "generic_racing_interior_alumin_r.data.dds": "8b29808cdd0201ed9a55b58b462800fbe9abbf1510977a8d62da1c06190688df",
    "generic_racing_interior_ao.data.dds": "4eaa1494ff1142b65754755c202d528966784511b309c05d9aca0eb157c354d2",
    "generic_racing_interior_b.color.dds": "0a63891ab82fa42b17cd5e46c3076474590082f7c1a73cdf274d9b2d21d8eac8",
    "generic_racing_interior_m.data.dds": "6d3d2e92b3157fa140e00ffd097301a30c13a73fdba1ab74a7add68837ad0773",
    "generic_racing_interior_nm.normal.dds": "63ebfbc6a48f708dace74d9340ff5b2b2bc089682e09e5f986d2ee32aa1d1f31",
    "generic_racing_interior_r.data.dds": "51b5e93b92aa0ea3aeae35b83e889c18dfbeaef57f2be0edb4d3a78a4e385dbe",
    "grp_gauges_b.color.dds": "0c58994f435bdcb7fc110370f99ad8d35b1f65b64d0a9db721d19e97656e9e4c",
    "grp_gauges_glow.color.dds": "3a1a94df59e4e26bf87ee7f7ef5468a2ad034ee7478f2553552109dcdd3732d7",
    "grp_gauges_imperial_b.color.dds": "3a5c3bb103037a81c5045927814ed03875aafc113c8bba59e6cf42f76675251d",
    "grp_gauges_imperial_glow.color.dds": "ad04bce7c2634f4bda6b45b06af52a552cdd18c52a32d04ab87246a7cfffd737",
    "grp_gauges_imperial_m.data.dds": "7ac55d6aeb124847a88f1b32ea1385d1b1f477fec304c1a0da58f23dc6a3b3bd",
    "grp_gauges_imperial_r.data.dds": "056822ca02ebea82b65aeb18cb2313da9de727951ac79bd9c7629cb0e4f5d02b",
    "grp_gauges_nm.normal.dds": "5152c532e71c13fbef6fd061e6428b71a017c192731883b5743edda276a1fbf0",
}

def stock_name(member):
    name = member.rsplit("/", 1)[-1].lower()
    if name in STOCK_SHA256:
        return name
    return None


@dataclass
class _ArchiveSnapshot:
    digests: dict[str, str] | None = None


@lru_cache(maxsize=24)
def _snapshot(path, stamp):
    return _ArchiveSnapshot()


def racing_checksums(path, *, source=None, refresh=False):
    path = Path(path).resolve()
    stat = path.stat()
    snapshot = _snapshot(path, (stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size))
    # 2026-11-24: A cache decision reads the actual DDS bytes even when an
    # update preserves dates, size and CRC. Its extraction calls share that scan.
    if source is not None:
        snapshot.digests = _read_checksums(source)
    elif refresh or snapshot.digests is None:
        with zipfile.ZipFile(path) as archive:
            snapshot.digests = _read_checksums(archive)
    return snapshot.digests


def _read_checksums(source):
    digests = {}
    for entry in source.infolist():
        if stock_name(entry.filename):
            try:
                with source.open(entry) as stream:
                    digests[entry.filename] = hashlib.file_digest(stream, "sha256").hexdigest()
            except (OSError, zipfile.BadZipFile):
                digests[entry.filename] = "unreadable"
    return digests
