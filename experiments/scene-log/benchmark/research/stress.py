"""Lower resolution and compression stress test using original source timestamps."""

import subprocess
from pathlib import Path

sources = [Path("web/sample.mp4"), *sorted(Path("full").glob("*.avi"))]
for source in sources:
    dest = Path("degraded") / (source.stem + ".mp4")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        continue
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "scale=320:-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-crf",
            "30",
            str(dest),
        ],
        check=True,
    )
    print(dest, flush=True)
