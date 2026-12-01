# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path


ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from beamxp.plates.bundled_fonts import bundled_font_datas

# 2026-12-01: Permission to ship UKNumberPlate.ttf covers packaged Windows apps.
font_datas = bundled_font_datas() if sys.platform == "win32" else []
if sys.platform == "win32" and not font_datas:
    print("beamxp/plates/fonts/UKNumberPlate.ttf is absent. This build will use system and user-supplied fonts.")

a = Analysis(
    [str(ROOT / "beamxp" / "hand_drive_tool.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        # 2026-10-31: Native-load plate assets are copied into generated mods at export time.
        (str(ROOT / "beamxp" / "plates" / "runtime"), "beamxp/plates/runtime"),
        (str(ROOT / "beamxp" / "runtime"), "beamxp/runtime"),
        (str(ROOT / "beamxp" / "blender_preview_backend.py"), "."),
        (str(ROOT / "assets" / "BeamXP_icon.ico"), "assets"),
        # Composited onto generated config previews; xp_sticker_path() looks
        # for it in sys._MEIPASS in frozen builds.
        (str(ROOT / "assets" / "xp_sticker.png"), "assets"),
        (str(ROOT / "assets" / "beamxp_imported_by_sticker.png"), "assets"),
        (str(ROOT / "assets" / "beamxp_imported_by_sticker.svg"), "assets"),
        (str(ROOT / "THIRD_PARTY_NOTICES.txt"), "."),
    ] + font_datas,
    hiddenimports=[
        # 2026-12-01: Pillow's native ImageTk bridge imports this module when
        # the preview first copies a rendered frame into a Tk photo.
        "PIL._tkinter_finder",
        # Texture Fix is reached through a function-level import wrapped in a
        # try/except (build_pipeline.texture_correction_report), and
        # ispc_texcomp through another one inside the DDS writer. A module the
        # graph failed to follow would not break the build -- it would ship an
        # exe whose Texture Fix raises the moment anyone ticks the column. Name
        # them so that cannot happen quietly.
        "mesh_segmentation_transform.mirror_texture_for_rhd",
        "mesh_segmentation_transform.beamxp_transform_sym_mesh_POC",
        "mesh_segmentation_transform.racing_texture_export",
        "mesh_segmentation_transform.racing_texture_recipes",
        "beamxp.core.racing_texture_sources",
        # 2026-11-13: Optional FP32 clearance compute, loaded lazily by a sweep.
        "mesh_segmentation_transform.gpu_clearance",
        "ispc_texcomp",
        # 2026-09-07: optional integer compute backend used by glyph_lab.
        "glyph_lab.mask_compute",
        "glyph_lab.normal_compute",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BeamXP",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "BeamXP_icon.ico") if sys.platform == "win32" else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="BeamXP",
)
