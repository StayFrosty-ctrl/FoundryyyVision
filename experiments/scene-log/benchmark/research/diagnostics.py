"""Produce diagnostic variants of the campus clip for end-to-end testing."""

import subprocess
from pathlib import Path

if __name__ == "__main__":
    folder = Path("diagnostics")
    folder.mkdir()
    for name, effect in {
        "frozen": "trim=start=4:end=4.1,setpts=PTS-STARTPTS,loop=loop=60:size=1:start=0,setpts=N/10/TB,fps=10",
        "mirror": "hflip",
        "faster": "setpts=PTS/1.5,fps=15",
        "slower": "setpts=PTS/0.75,fps=15",
        "control": "null",
        "shift": "trim=start=1.5,setpts=PTS-STARTPTS",
    }.items():
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-threads",
                "2",
                "-i",
                "web/sample.mp4",
                "-vf",
                effect,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-threads",
                "2",
                str(folder / (name + ".mp4")),
            ],
            check=True,
        )
