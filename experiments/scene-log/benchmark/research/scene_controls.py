"""Candidate rate and false-confidence stress on unlabeled multi-person recordings."""

import itertools
import json
import math
from pathlib import Path
import cv2
from scene_review import review, reviewers, load, digest


def proposals(frames):
    picks = []
    for i, items in enumerate(frames):
        people = [
            ((x + u) / 2, (y + v) / 2, v - y)
            for label, x, y, u, v, s in items
            if label == "person" and s >= 0.55
        ]
        for (a, b, h), (x, y, w) in itertools.combinations(people, 2):
            scale = max(h, w)
            if (
                min(h, w) < 0.65 * scale
                or abs(b - y) > 0.38 * scale
                or not 0.08 * scale < abs(a - x) < 0.65 * scale
            ):
                continue
            p = dict(t=i / 5, x=(a + x) / 2, y=(b + y) / 2, scale=scale)
            if not any(
                p["t"] - q["t"] < 2 and math.hypot(p["x"] - q["x"], p["y"] - q["y"]) < scale * 0.7
                for q in picks
            ):
                picks.append(p)
    return picks


if __name__ == "__main__":
    cv2.setNumThreads(1)
    enc = load("kin")
    heads = reviewers(Path("."))
    with open("control-proposals.jsonl", "w") as out:
        for line in Path("controls.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["sha"] != digest(r["name"]):
                raise ValueError("Clip changed")
            events = proposals(r["frames"])
            cap = cv2.VideoCapture(r["name"])
            try:
                review(cap, events, enc, heads)
            finally:
                cap.release()
            print(json.dumps(dict(sha=r["sha"], events=events)), file=out, flush=True)
