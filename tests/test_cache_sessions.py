import multiprocessing
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from beamxp.core.cache_sessions import CacheSession, CacheSessionBusy


def _open_window(directory, connection):
    session = CacheSession(directory)
    session.start()
    connection.send("ready")
    connection.recv()
    session.close()


class CacheSessionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.profile = Path(temp.name) / "profile"
        self.window = CacheSession(self.profile)
        self.window.start()
        self.addCleanup(self.window.close)

    def test_other_window_may_join_until_maintenance_begins(self):
        other = CacheSession(self.profile)
        self.addCleanup(other.close)
        other.start()
        with self.assertRaises(CacheSessionBusy), self.window.maintenance():
            self.fail("Two active windows must prevent cleanup")
        other.close()
        with self.window.maintenance():
            with self.assertRaises(CacheSessionBusy):
                other.start()
            independent = CacheSession(self.profile.parent / "different-profile")
            try:
                independent.start()
                with independent.maintenance():
                    pass
            finally:
                independent.close()
        other.start()

    def test_failed_cleanup_releases_gate_without_ending_session(self):
        with self.assertRaises(ValueError), self.window.maintenance():
            raise ValueError("interrupted")
        with self.window.maintenance():
            pass
        self.window.close()
        with self.assertRaises(CacheSessionBusy), self.window.maintenance():
            self.fail("Inactive session cannot start cleanup")

    def test_unsupported_slot_lock_aborts_startup(self):
        @contextmanager
        def refuse_new_slot(directory, key, *, blocking):
            yield key == "gate"

        window = CacheSession(self.profile.parent / "another-drive")
        with patch("beamxp.core.cache_sessions.preparation_lock", refuse_new_slot), self.assertRaises(OSError):
            window.start()

    def test_crashed_process_releases_its_session(self):
        spawn = multiprocessing.get_context("spawn")
        parent, child = spawn.Pipe()
        self.addCleanup(parent.close)
        process = spawn.Process(target=_open_window, args=(self.profile, child))
        process.start()
        child.close()
        try:
            self.assertTrue(parent.poll(10), "The second process failed to open its session")
            self.assertEqual(parent.recv(), "ready")
            with self.assertRaises(CacheSessionBusy), self.window.maintenance():
                self.fail("A window in another process is using this cache")
        finally:
            process.terminate()
            process.join(10)
        self.assertFalse(process.is_alive())
        process.close()
        with self.window.maintenance():
            pass


if __name__ == "__main__":
    unittest.main()
