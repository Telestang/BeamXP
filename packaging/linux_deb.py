"""Build the Debian installer from a frozen x86-64 Linux BeamXP directory."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image


def build_deb(app_dir, work_dir, version, destination):
    if subprocess.check_output(["dpkg", "--print-architecture"], text=True).strip() != "amd64":
        raise ValueError("The Linux installer requires an amd64 build.")
    deb_version = version.replace("-", "~", 1)
    subprocess.run(["dpkg", "--validate-version", deb_version], check=True)
    libc_version = os.confstr("CS_GNU_LIBC_VERSION").split()[1]

    with tempfile.TemporaryDirectory(prefix="deb-", dir=work_dir) as staging:
        root = Path(staging)
        payload = root / "opt/beamxp"
        shutil.copytree(app_dir, payload, symlinks=True)

        commands = root / "usr/bin"
        commands.mkdir(parents=True)
        (commands / "beamxp").symlink_to("../../opt/beamxp/BeamXP")

        documentation = root / "usr/share/doc/beamxp"
        documentation.mkdir(parents=True)
        shutil.copyfile(payload / "LICENSE", documentation / "copyright")

        applications = root / "usr/share/applications"
        applications.mkdir(parents=True)
        (applications / "beamxp.desktop").write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=BeamXP\n"
            "Comment=Convert and preview BeamNG.drive vehicles\n"
            "Exec=beamxp\n"
            "Icon=beamxp\n"
            "Terminal=false\n"
            "Categories=Game;\n",
            encoding="utf-8",
        )
        with Image.open(payload / "_internal/assets/BeamXP_icon.ico") as icon:
            for size in sorted(icon.ico.sizes()):
                folder = root / f"usr/share/icons/hicolor/{size[0]}x{size[1]}/apps"
                folder.mkdir(parents=True)
                icon.ico.getimage(size).save(folder / "beamxp.png")

        size_kib = subprocess.check_output(["du", "-sk", root], text=True).split()[0]
        control_dir = root / "DEBIAN"
        control_dir.mkdir(mode=0o755)
        (control_dir / "control").write_text(
            f"Package: beamxp\nVersion: {deb_version}\nArchitecture: amd64\n"
            "Section: games\nPriority: optional\n"
            "Maintainer: Telestang <203837926+Telestang@users.noreply.github.com>\n"
            f"Installed-Size: {size_kib}\n"
            f"Depends: libc6 (>= {libc_version}), libgl1, libx11-6, libxcb1, libice6, libsm6, libfontconfig1\n"
            "Recommends: fonts-dejavu-core\n"
            "Homepage: https://github.com/Telestang/BeamXP\n"
            "Description: Hand-drive conversion and preview tool for BeamNG.drive vehicles\n",
            encoding="utf-8",
        )
        # 2026-12-01: mkdtemp creates mode 0700. The Debian archive root is installed on /.
        root.chmod(0o755)
        subprocess.run(["dpkg-deb", "--root-owner-group", "-Zxz", "-z3", "--build", root, destination], check=True)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("Usage: linux_deb.py APP_DIR WORK_DIR VERSION OUTPUT_DEB")
    app, work, version, output = sys.argv[1:]
    build_deb(Path(app), Path(work), version, Path(output))
