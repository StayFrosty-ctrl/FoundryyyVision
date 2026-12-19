"""Verify the HTTP path and capture intermediate projections for private browser inference."""
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
import argparse
import json
import secrets
import numpy as np
from bridge import handler, scanner
from corpus import digest


def check(video, weights, output, full, export):
    key = secrets.token_urlsafe(32)
    origin = "https://localhost"
    headers = {"Origin": origin, "Content-Type": "application/octet-stream"}
    captures = {}

    def capture(rank):
        captures[rank] = []
        return lambda x: captures[rank].append(x.cpu().numpy())

    analyze = scanner(weights, full, capture if export else None)
    with HTTPServer(("127.0.0.1", 0), handler(origin, key, analyze)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            for mode, code in (("OPTIONS", 204), ("POST", 401), ("POST", 200)):
                if code == 200:
                    headers["Authorization"] = "Bearer " + key
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=1800)
                conn.request(mode, "/scan", video.read_bytes() if code == 200 else b"", headers)
                resp = conn.getresponse()
                body = resp.read()
                if resp.status != code:
                    raise RuntimeError(f"Expected HTTP {code}, got {resp.status}")
                conn.close()
        finally:
            server.shutdown()
    result = json.loads(body)
    assert result["video_sha256"] == digest(video)
    if full:
        assert result["pairs"]["video_sha256"] == result["video_sha256"]
    output.write_bytes(body)
    for rank, parts in captures.items():
        count = 3 if rank in (3, 7) else 1
        data = np.concatenate([np.stack(parts[i:i+count], 1) for i in range(0, len(parts), count)])
        assert data.shape == (result["windows"], count, 128, 8)
        data.astype("<f4").tofile(output.parent / f"projection-{rank}.bin")
    print(video.name, result["windows"], result["scan_seconds"], result["alerts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--export", action="store_true")
    check(**vars(p.parse_args()))
