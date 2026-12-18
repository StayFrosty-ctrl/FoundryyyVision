"""Audit how the minimum frame diversity check affects previously proposed windows."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
from paired_frames import has_temporal_evidence, load_crop


def audit(folder, reports):
    seen = set()
    counts = Counter()
    for video in sorted(Path(folder).glob("*")):
        with video.open("rb") as stream:
            name = hashlib.file_digest(stream, "sha256").hexdigest()
        if name in seen:
            continue
        seen.add(name)
        data = json.loads((Path(reports) / (name + ".json")).read_text())
        cap = cv2.VideoCapture(str(video))
        for r in data["candidates"]:
            clip = load_crop(cap, r)
            counts["examined"] += 1
            if not has_temporal_evidence(clip):
                counts["rejected"] += 1
            if r["answer"] != "handshake":
                continue
            counts["primary"] += 1
            if has_temporal_evidence(clip):
                counts["accepted"] += 1
            if has_temporal_evidence(clip[[8] * 16]) or has_temporal_evidence(clip[[0, 8] * 8]):
                counts["control_failed"] += 1
            for seconds, zoom in [(4, 1.25), (2, 0.8)]:
                if not has_temporal_evidence(load_crop(cap, r, seconds, zoom)):
                    counts["rejected_check"] += 1
        cap.release()
    print(folder, counts, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for folder, reports in zip(sys.argv[1::2], sys.argv[2::2], strict=True):
        audit(folder, reports)
