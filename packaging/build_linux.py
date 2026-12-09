"""Build the x86-64 Linux portable archive and Debian package with PyInstaller."""

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_in_scratch import scratch_workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="release version, e.g. 0.4.0.6 or 0.4.0-alpha")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){2,3}(?:-[a-z0-9]+(?:[.-][a-z0-9]+)*)?", args.version):
        parser.error("expected a release version such as 0.4.0.6 or 0.4.0-alpha")
    if sys.platform != "linux" or platform.machine() != "x86_64":
        parser.error("run this build on x86-64 Linux (including WSL2)")
    for program in ("dpkg", "dpkg-deb", "du", "objcopy", "objdump", "tar"):
        if not shutil.which(program):
            parser.error(f"{program} is required to build the Linux packages")
    try:
        import tkinter  # noqa: F401
    except ImportError:
        parser.error("the build Python needs Tkinter; on Ubuntu install python3-tk or use a Python with Tk")

    # 2026-12-01: The installer payload is root-owned and must be readable by desktop users.
    os.umask(0o022)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    archive_name = f"BeamXP-{args.version}-linux-x86_64.tar.gz"
    deb_name = f"beamxp_{args.version.replace('-', '~', 1)}_amd64.deb"

    with scratch_workspace(tempfile.gettempdir(), peak_gb=5) as work:
        temp = work / "tmp"
        temp.mkdir()
        env = dict(os.environ, TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp),
                   PYINSTALLER_CONFIG_DIR=str(work / "pyinstaller-cache"),
                   PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1",
                   PYTHONDONTWRITEBYTECODE="1", BEAMXP_DATA_DIR=str(work / "app-data"))

        def run(*command, **extra_env):
            subprocess.run(command, cwd=work, env=env | extra_env, check=True)

        python = work / "venv/bin/python"
        run(sys.executable, "-m", "venv", python.parents[1])
        run(python, "-m", "pip", "install", "-r", ROOT / "requirements.txt", "pyinstaller>=6.22,<7")
        # 2026-12-01: ldd on uv's _tkinter.so needs the base interpreter's lib directory.
        # Limit this search path to analysis so the launch check exercises the frozen libraries.
        library_dirs = [str(Path(sys.base_prefix) / "lib")]
        if env.get("LD_LIBRARY_PATH"):
            library_dirs.append(env["LD_LIBRARY_PATH"])
        run(python, "-m", "PyInstaller", "--distpath", work / "dist", "--workpath", work / "build",
            ROOT / "packaging/BeamXP.spec", LD_LIBRARY_PATH=os.pathsep.join(library_dirs))

        app = work / "dist/BeamXP"
        run(app / "BeamXP", "--help")
        for name in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.txt"):
            shutil.copyfile(ROOT / name, app / name)
        examples = app / "examples/conversion_configs"
        examples.mkdir(parents=True)
        for config in (ROOT / "examples/conversion_configs").glob("*.json"):
            shutil.copyfile(config, examples / config.name)
        # 2026-12-01: Keep each published artifact intact if a build is interrupted.
        with tempfile.TemporaryDirectory(dir=out, prefix=".beamxp-linux-") as staging:
            stage = Path(staging)
            run("tar", "--owner=0", "--group=0", "-czf", stage / archive_name,
                "-C", app.parent, app.name)
            run(python, ROOT / "packaging/linux_deb.py", app, work, args.version, stage / deb_name)
            for name in (archive_name, deb_name):
                (stage / name).replace(out / name)
                print(out / name, flush=True)


if __name__ == "__main__":
    main()
