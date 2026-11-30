"""2026-11-13: Disposable jobs clean up without touching neighbouring files."""

import json
import sys
from collections import namedtuple

import pytest

from scripts import run_in_scratch as scratch


@pytest.mark.parametrize("exit_code", [0, 7])
def test_real_child_cleans_cache_and_temp_on_success_or_failure(tmp_path, exit_code):
    parent = tmp_path / "scratch"
    parent.mkdir()
    neighbour = parent / "keep.txt"
    neighbour.write_text("existing")
    report = tmp_path / "report.json"
    command = [sys.executable, "-c", """
import json, os, pathlib, sys
paths = [pathlib.Path(os.environ[key]) for key in
         ('BEAMXP_SCRATCH_DIR','BEAMXP_BENCH_WORK','BEAMXP_DATA_DIR','TEMP','TMP','TMPDIR')]
for path in paths:
    path.mkdir(parents=True, exist_ok=True)
    (path / 'generated.bin').write_bytes(b'x' * 1024)
pathlib.Path(sys.argv[1]).write_text(json.dumps([str(p) for p in paths]))
sys.exit(int(sys.argv[2]))
""", str(report), str(exit_code)]
    assert scratch.run(command, parent=parent, peak_gb=.001, reserve_gb=.001) == exit_code
    assert report.is_file() and neighbour.read_text() == "existing"
    assert list(parent.iterdir()) == [neighbour]
    assert all(str(parent) in path for path in json.loads(report.read_text()))


@pytest.mark.parametrize("error", [RuntimeError("failed"), KeyboardInterrupt()])
def test_context_cleans_up_when_interrupted(tmp_path, error):
    with (pytest.raises(type(error)),
          scratch.scratch_workspace(tmp_path, peak_gb=.001, reserve_gb=.001) as workspace):
        (workspace / "large.bin").write_bytes(b'x' * 1024)
        raise error
    assert not list(tmp_path.iterdir())


def test_launch_failure_cleans_workspace(tmp_path):
    with pytest.raises(OSError):
        scratch.run([str(tmp_path / "missing-executable")], parent=tmp_path, peak_gb=.001, reserve_gb=.001)
    assert not list(tmp_path.iterdir())


def test_preflight_refuses_before_allocating_a_workspace(tmp_path, monkeypatch):
    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(scratch.shutil, "disk_usage", lambda _: usage(100, 99, 1))
    with (pytest.raises(OSError, match="including reserve"),
          scratch.scratch_workspace(tmp_path, peak_gb=1, reserve_gb=1)):
        pytest.fail("must not start")
    assert not list(tmp_path.iterdir())


def test_running_job_stops_and_cleans_when_reserve_is_crossed(tmp_path, monkeypatch):
    usage = namedtuple("Usage", "total used free")
    calls = iter([usage(10**10, 0, 10**10), usage(10**10, 10**10, 0)])
    monkeypatch.setattr(scratch.shutil, "disk_usage", lambda _: next(calls))
    with pytest.raises(OSError, match="below the reserved"):
        scratch.run([sys.executable, "-c", "import time; time.sleep(60)"],
                    parent=tmp_path, peak_gb=.001, reserve_gb=.001)
    assert not list(tmp_path.iterdir())
