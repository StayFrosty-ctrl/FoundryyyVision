"""Export a complete audit log from the hash-bound bulk reports (no media or labels)."""

import argparse
import hashlib
import json
from pathlib import Path


def review(source, folder, consistent):
    videos = [source / f"seq{i}.avi" for i in range(1, 21)]
    videos.append(source / "sample.mp4")
    seen = set()
    for video in videos:
        with video.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest in seen:
            raise ValueError("Repeated video")
        seen.add(digest)
        report = json.loads((folder / (digest + ".json")).read_text())
        if report["schema"] != "pair-review-v1" or report["video_sha256"] != digest:
            raise ValueError("Incorrect report")
        for event in report["candidates"]:
            answer = event["answer"]
            if consistent and answer == "handshake":
                if len(event["checks"]) != 3:
                    raise ValueError("Missing views")
                if event["checks"].count("A") < 2:
                    answer = "unclear"
            print(json.dumps(dict(video=video.stem, **event, answers=[answer])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--consistent", action="store_true")
    args = parser.parse_args()
    review(args.source, args.folder, args.consistent)
