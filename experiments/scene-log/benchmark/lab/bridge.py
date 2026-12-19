"""Serve one authenticated browser at a time over loopback or a private SSH tunnel."""
import argparse
import hmac
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
from urllib.parse import urlparse

from infer import load_models, run

MAX_BYTES = 512 * 1024 * 1024


def handler(origin, token, analyze):
    class Upload(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(60)

        def allowed(self):
            return (
                self.path == "/scan"
                and self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"
                and self.headers.get("Origin") == origin
            )

        def respond(self, status, data=None):
            raw = json.dumps(data, allow_nan=False).encode() if data else b""
            self.send_response(status)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Allow-Methods", "GET, POST")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            if not self.allowed():
                return self.send_error(403)
            self.respond(204)

        def authenticated(self):
            if not self.allowed():
                self.send_error(403)
                return False
            auth = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(auth, f"Bearer {token}".encode()):
                self.respond(401)
                return False
            return True

        def do_GET(self):
            if self.authenticated():
                self.respond(204)

        def do_POST(self):
            if not self.authenticated():
                return
            if self.headers.get("Content-Type") != "application/octet-stream":
                return self.respond(415)
            try:
                left = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.respond(400)
            if not 0 < left <= MAX_BYTES or self.headers.get("Transfer-Encoding"):
                return self.respond(413)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "input.mp4"
                with path.open("wb") as f:
                    while left:
                        chunk = self.rfile.read(min(left, 1048576))
                        if not chunk:
                            return self.respond(400)
                        f.write(chunk)
                        left -= len(chunk)
                try:
                    result = analyze(path)
                except Exception as exc:
                    self.log_error("Analysis failed: %s", type(exc).__name__)
                    result = None
            self.respond(422 if result is None else 200, result)

    return Upload


def scanner(folder, full=False, capture=None, holders=False):
    extra = []
    if holders:
        if not full or not (folder/"holding-head.npz").is_file() or not (folder/"dinov2").is_dir():
            raise ValueError("Holder review requires --full, holding-head.npz and dinov2/")
        extra = ["--holder-head", str(folder/"holding-head.npz"), "--dinov2", str(folder/"dinov2")]
    loaded = load_models(folder, capture)

    def analyze(path):
        result = run(path, folder, loaded=loaded)
        if full:
            report = path.with_suffix(".json")
            subprocess.run([
                sys.executable, str(Path(__file__).resolve().parents[1] / "pair_review.py"),
                str(path), str(report), "--dense", "--deep-review", "--batch-size", "4",
                "--pose", str(folder / "m.onnx"), "--yolo", str(folder / "yolo.onnx"),
                "--qwen", str(folder / "qwen"), *extra,
            ], check=True, timeout=1800)
            from pair_heads import annotate
            result["pairs"] = json.loads(report.read_text())
            annotate(path, result["pairs"], folder, loaded[2])
            from interaction_score import attach
            attach(path, result["pairs"], loaded[2]["kin"], folder)
        return result

    return analyze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("origin")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--holders", action="store_true")
    args = parser.parse_args()
    u = urlparse(args.origin)
    if not u.hostname or u.scheme != "https" or args.origin != "https://" + u.netloc:
        parser.error("Use the exact HTTPS dashboard origin without a trailing slash")
    key = secrets.token_urlsafe(32)
    with HTTPServer(("127.0.0.1", 8765), handler(args.origin, key, scanner(args.weights, args.full, holders=args.holders))) as server:
        print("Temporary dashboard key:", key, flush=True)
        server.serve_forever()
