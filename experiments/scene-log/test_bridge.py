"""Exercise the real loopback transport without loading CUDA."""
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmark/lab"))
from bridge import handler


class Bridge(unittest.TestCase):
    def test_upload_boundary_and_cleanup(self):
        seen = []
        origin = "https://example.test"

        def scan(path):
            seen.append(path)
            if path.read_bytes() != b"video":
                raise ValueError("decode failed")
            return {"ok": True}

        with HTTPServer(("127.0.0.1", 0), handler(origin, "temporary", scan)) as server:
            Thread(target=server.serve_forever, daemon=True).start()

            def send(code, method="POST", body=b"video", **patch):
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                headers = {"Authorization": "Bearer temporary", "Origin": origin,
                           "Content-Type": "application/octet-stream"}
                conn.request(method, "/scan", body, {**headers, **patch})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, code)
                if code in (200, 204):
                    self.assertEqual(resp.getheader("Access-Control-Allow-Origin"), origin)
                conn.close()

            try:
                send(204, "OPTIONS")
                send(204, "GET", b"")
                send(401, "GET", b"", Authorization="Bearer wrong")
                send(403, Origin="https://other.test")
                send(403, Host="example.test")
                send(401, Authorization="Bearer wrong")
                send(415, **{"Content-Type": "text/plain"})
                send(413, **{"Content-Length": "999999999"})
                self.assertFalse(seen)
                send(200)
                send(422, body=b"bad")
                self.assertEqual(len(seen), 2)
                self.assertTrue(all(not p.parent.exists() for p in seen))
            finally:
                server.shutdown()
