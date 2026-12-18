"""Find pair windows without access to the annotation files."""

import json
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np


def propose(data, playback=None, *, cadence=0.25, dense=False, linked=None):
    w, h = data["width"], data["height"]
    frames = []
    for t, people in data["frames"]:
        boxes = [
            dict(x=x / w, y=y / h, x2=(x + a) / w, y2=(y + b) / h, score=s, label="person", pose=p)
            for x, y, a, b, s, p in people
        ]
        frames.append(
            dict(
                t=t,
                boxes=[b for b in boxes if b["score"] >= 0.45],
                support=[b for b in boxes if b["score"] < 0.45],
            )
        )
    code = "console.log(JSON.stringify(require('./web/byte')(JSON.parse(require('fs').readFileSync(0)),Number(process.argv[1]))))"
    tracks = json.loads(
        subprocess.run(
            ["node", "-e", code, str(cadence)],
            input=json.dumps(frames),
            text=True,
            capture_output=True,
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        ).stdout
    )
    if linked is not None:
        linked.extend(tracks)
    if playback is not None:
        for frame in tracks:
            playback.append(
                [
                    frame["t"],
                    [
                        [
                            b["trackId"],
                            *[
                                round(min(1, max(0, b[k])), 5)
                                for k in ("x", "y", "x2", "y2", "score")
                            ],
                        ]
                        for b in frame["boxes"]
                        if dense or not b["weak"]
                    ],
                ]
            )
    rows = []
    for f in tracks:
        for left, right in combinations([b for b in f["boxes"] if b["pose"]], 2):

            def center(b):
                return np.array([(b["x"] + b["x2"]) * w / 2, (b["y"] + b["y2"]) * h / 2])

            a, b = center(left), center(right)
            heights = [(p["y2"] - p["y"]) * h for p in [left, right]]
            size = min(heights)
            gap = np.abs(a - b) / size
            if not (0 <= a[0] <= w and 0 <= b[0] <= w and 0 <= a[1] <= h and 0 <= b[1] <= h):
                continue
            if size < 32 or max(heights) > 1.65 * size or gap[1] > 0.45 or not 0.13 < gap[0] < 1.12:
                continue
            x, y = (a + b) / 2
            p, q = np.array(left["pose"]), np.array(right["pose"])
            wrists = [
                (np.linalg.norm(u[:2] - v[:2]) / size, u, v)
                for u in p[9:11]
                for v in q[9:11]
                if u[2] > 0.23 and v[2] > 0.23
            ]
            near = min([d for d, u, v in wrists] + [1.0])
            reach = max(
                [min(abs(u[0] - a[0]), abs(v[0] - b[0])) / size for d, u, v in wrists if d < 0.21]
                + [0.0]
            )
            score = min(0.35, reach) * 2 - near - abs(gap[0] - 0.58) * 0.45 - gap[1] * 0.5
            rows.append(
                dict(
                    t=f["t"],
                    x=x / w,
                    y=y / h,
                    scale=min(1.0, max(heights) / h),
                    pair=sorted([left["trackId"], right["trackId"]]),
                    gap=float(near),
                    score=float(score),
                )
            )
    if dense:
        return rows
    chosen = []
    for r in sorted(rows, key=lambda row: -row["score"]):
        if r["score"] < -0.55:
            break
        if any(
            abs(r["t"] - e["t"]) < 2.5
            and (
                e["pair"] == r["pair"]
                or np.hypot((e["x"] - r["x"]) * w / h, e["y"] - r["y"]) < 0.55 * r["scale"]
            )
            for e in chosen
        ):
            continue
        chosen.append(r)
    return sorted(chosen, key=lambda r: r["t"])
