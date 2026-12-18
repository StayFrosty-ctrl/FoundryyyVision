"""Run both profiles on identical, anonymized files. Labels are joined after both exit."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def inputs():
    for folder in ("diagnostics", "normal", "ut/data/set2"):
        for path in sorted(Path(folder).glob("*.mp4")):
            with path.open("rb") as stream:
                yield path, hashlib.file_digest(stream, "sha256").hexdigest()


def collect(root, manifest):
    result = {}
    for path, sha in manifest:
        row = json.loads((root / (sha + ".json")).read_text())
        if row["video_sha256"] != sha:
            raise ValueError("wrong video")
        result[str(path)] = {
            k: row[k] for k in ("duration", "video_sha256", "candidates", "gestures")
        }
        result[str(path)]["samples"] = len(row["tracks"])
        result[str(path)]["empty"] = sum(not boxes for _, boxes in row["tracks"])
    return result


if __name__ == "__main__":
    files = list(inputs())
    if len({sha for _, sha in files}) != 86:
        raise ValueError("Expected 86 distinct recordings/variants")
    folder = Path("blind")
    folder.mkdir()
    for path, sha in files:
        os.link(path, folder / (sha + ".mp4"))
    campus = Path("web/sample.mp4")
    with campus.open("rb") as stream:
        sample = hashlib.file_digest(stream, "sha256").hexdigest()
    os.link(campus, folder / (sample + ".mp4"))
    for output, pose, extra in [
        ("standard", "t.onnx", []),
        ("dense", "m.onnx", ["--dense", "--deep-review"]),
    ]:
        subprocess.run(
            [
                sys.executable,
                "benchmark/bulk.py",
                str(folder),
                output,
                "--pose",
                pose,
                "--yolo",
                "yolo.onnx",
                "--qwen",
                "qwen",
                "--batch-size",
                "4",
                *extra,
            ],
            check=True,
        )
        Path(output + "-campus.json").write_bytes((Path(output) / (sample + ".json")).read_bytes())
    report = {name: collect(Path(name), files) for name in ["standard", "dense"]}
    Path("replay.json").write_text(json.dumps(report))
