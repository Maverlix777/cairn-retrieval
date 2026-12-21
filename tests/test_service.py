import asyncio
import os
import socket
import tempfile
import threading
import unittest
from pathlib import Path

from cairn import service
from tests.common import demo_pipeline


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory(prefix="cairn-")
        os.chmod(cls.dir.name, 0o700)
        cls.sock = Path(cls.dir.name) / "reader.sock"
        cls.loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run():
            asyncio.set_event_loop(cls.loop)
            evt = asyncio.Event()
            cls.task = cls.loop.create_task(service.serve(demo_pipeline(), cls.sock, evt))

            async def wait():
                await evt.wait()
                ready.set()
            cls.loop.create_task(wait())
            try:
                cls.loop.run_forever()
            finally:
                cls.loop.close()

        cls.thread = threading.Thread(target=run, daemon=True)
        cls.thread.start()
        assert ready.wait(30), "service did not start"

    @classmethod
    def tearDownClass(cls):
        async def finish():
            cls.task.cancel()
            try:
                await cls.task
            except asyncio.CancelledError:
                pass

        asyncio.run_coroutine_threadsafe(finish(), cls.loop).result(10)
        cls.loop.call_soon_threadsafe(cls.loop.stop)
        cls.thread.join(5)
        cls.dir.cleanup()

    def raw(self, payload: bytes) -> bytes:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(10)
            s.connect(str(self.sock))
            s.sendall(payload)
            return s.recv(65536)

    def test_socket_is_private(self):
        self.assertEqual(self.sock.stat().st_mode & 0o777, 0o600)

    def test_search_roundtrip(self):
        res = service.query(self.sock, "When do drivers receive their routes in the app?", "agent", timeout=15)
        self.assertEqual(res["status"], "FOUND")
        self.assertTrue(res["items"][0]["ref"].startswith("route-planner-overview.md"))

    def test_bad_input_returns_error_type_only(self):
        for payload in (b"not json\n", b'{"q": 5, "audience": "agent"}\n', b'{"q": "x", "audience": "root"}\n',
                        b'{"op": "shell"}\n', b"[]\n"):
            out = self.raw(payload)
            self.assertIn(b"SEARCH_ERROR", out, payload)
            self.assertNotIn(b"Traceback", out)

    def test_oversized_line_and_missing_newline_rejected(self):
        self.assertIn(b"SEARCH_ERROR", self.raw(b'{"q": "' + b"a" * 20000 + b'"}\n'))
        self.assertIn(b"SEARCH_ERROR", self.raw(b'{"q": "no newline", "audience": "agent"}'))

    def test_status(self):
        self.assertEqual(self.raw(b'{"op": "status"}\n').count(b"READY"), 1)

    def test_expired_deadline(self):
        self.assertIn(b"TimeoutError", self.raw(b'{"q": "x y", "audience": "agent", "deadline": 0}\n'))


class BindTests(unittest.TestCase):
    def test_refuses_group_accessible_directory_and_existing_socket(self):
        with tempfile.TemporaryDirectory(prefix="cairn-") as d:
            path = Path(d) / "s.sock"
            os.chmod(d, 0o755)
            with self.assertRaises(PermissionError):
                service.bind(path)
            os.chmod(d, 0o700)
            first = service.bind(path)
            try:
                with self.assertRaises(OSError):
                    service.bind(path)      # never replaces an existing socket
            finally:
                first.close()


if __name__ == "__main__":
    unittest.main()
