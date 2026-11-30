"""2026-11-13: Run a disposable job with a space reserve and automatic cleanup."""

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


@contextmanager
def scratch_workspace(parent, *, peak_gb, reserve_gb=10):
    if not all(math.isfinite(value) and value > 0 for value in (peak_gb, reserve_gb)):
        raise ValueError("Peak and reserve must be positive GB values")
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    required = int((peak_gb + reserve_gb) * 1e9)
    free = shutil.disk_usage(parent).free
    if free < required:
        raise OSError(f"Scratch needs {required / 1e9:.1f} GB including reserve; {free / 1e9:.1f} GB free")
    workspace = Path(tempfile.mkdtemp(prefix="beamxp-run-", dir=parent))
    try:
        (workspace / ".beamxp-scratch.json").write_text(json.dumps({
            "pid": os.getpid(), "created_utc": datetime.now(timezone.utc).isoformat(),
            "estimated_peak_bytes": int(peak_gb * 1e9), "reserve_bytes": int(reserve_gb * 1e9),
        }), encoding="utf-8")
        yield workspace
    finally:
        if workspace.exists() or workspace.is_symlink():
            # 2026-11-13: Only this invocation's new direct child is removable.
            # Python 3.11 rmtree does not traverse directory symlinks/junctions.
            if workspace.resolve() != workspace or workspace.parent != parent:
                raise OSError(f"Scratch path changed; inspect before cleanup: {workspace}")
            shutil.rmtree(workspace)


def _stop(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def run(command, *, parent, peak_gb, reserve_gb=10):
    with scratch_workspace(parent, peak_gb=peak_gb, reserve_gb=reserve_gb) as workspace:
        temporary = workspace / "temp"
        temporary.mkdir()
        env = dict(os.environ, BEAMXP_SCRATCH_DIR=str(workspace),
                   BEAMXP_BENCH_WORK=str(workspace / "runs"),
                   BEAMXP_DATA_DIR=str(workspace / "data"),
                   TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary))
        print(f"Disposable workspace: {workspace}", flush=True)
        process = subprocess.Popen(command, env=env, start_new_session=os.name != "nt")
        try:
            while True:
                try:
                    return process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    if shutil.disk_usage(workspace).free < int(reserve_gb * 1e9):
                        raise OSError("Scratch free space fell below the reserved amount; stopping this job")
        except BaseException:
            _stop(process)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--peak-gb", type=float, required=True)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A command is required after --")
    try:
        return run(command, parent=args.parent, peak_gb=args.peak_gb, reserve_gb=args.reserve_gb)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
