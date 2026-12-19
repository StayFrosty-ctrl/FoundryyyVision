"""Re-crop each UT and campus proposal with five temporal and spatial scales."""

import sys
import time
import json
import cv2
from pathlib import Path

from close import PROMPT
from reviewer import Reviewer


def run(rank):
    reader = Reviewer()
    from paired_frames import crops

    rows = json.loads(Path("contact-windows.json").read_text())
    for n, (span, zoom) in enumerate([(1.5, 0.70), (3, 1.0), (2, 0.85), (4, 1.35), (1.0, 0.60)]):
        for name in dict.fromkeys(v["video"] for v in reversed(rows)):
            ids = [i for i, v in enumerate(rows) if v["video"] == name and i % 8 == rank]
            if not ids:
                continue
            cap = cv2.VideoCapture("campus.mp4" if name == "campus" else name + ".avi")
            try:
                clips = crops(cap, [rows[i] for i in ids], span, zoom)
            finally:
                cap.release()
            for i, clip in zip(ids, clips, strict=True):
                dest = Path(f"angle-{n}-{i:04d}.json")
                if dest.exists():
                    continue
                t = time.monotonic()
                text = reader.ask(clip.copy(), PROMPT, span)
                record = dict(
                    index=i, text=text, verified=False, seconds=round(time.monotonic() - t, 3)
                )
                tmp = dest.with_suffix(".part")
                tmp.write_text(json.dumps(record))
                tmp.replace(dest)
                print(dest, record["seconds"], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
