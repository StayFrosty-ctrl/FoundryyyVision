"""Geometry-only review proposals, no clip names or reviewed annotations."""

from collections import defaultdict
import numpy as np

if __package__:
    from .proposals import propose
else:
    from proposals import propose


def arm_cues(tracks, w, h):
    groups = defaultdict(list)
    positions = defaultdict(list)
    for f in tracks:
        for b in f["boxes"]:
            positions[b["trackId"]].append(
                (f["t"], (b["x"] + b["x2"]) * w / 2, (b["y"] + b["y2"]) * h / 2)
            )
            if b["weak"] or not b.get("pose"):
                continue
            p = np.asarray(b["pose"])
            if min(p[[5, 6, 9, 10], 2]) < 0.25:
                continue
            shoulder = p[5:7, :2].mean(axis=0)
            scale = b["y2"] - b["y"]
            if scale * h < 32:
                continue
            hands = (p[9:11, :2] - shoulder) / (scale * h)
            left, right = sorted(hands, key=lambda row: row[0])
            spread = float(right[0] - left[0])
            opened = (
                left[0] < -0.12
                and right[0] > 0.12
                and spread > 0.32
                and min(left[1], right[1]) < 0.23
            )
            groups[b["trackId"]].append(
                (f["t"], spread, opened, shoulder[0] / w, shoulder[1] / h, scale)
            )
    events = []
    for person, rows in groups.items():
        bursts = []
        for r in rows:
            if not r[2]:
                continue
            if not bursts or r[0] - bursts[-1][-1][0] > 0.26:
                bursts.append([])
            bursts[-1].append(r)
        for burst in bursts:
            if len(burst) < 2:
                continue
            t, width, _, x, y, s = max(burst, key=lambda r: r[1])
            before = [r[1] for r in rows if 0.12 <= t - r[0] <= 0.9]
            after = [r[1] for r in rows if 0.12 <= r[0] - t <= 0.9]
            if not before or not after or width - max(min(before), min(after)) < 0.09:
                continue
            # A walking arm swing can look like a gesture. Keep it in the audit log.
            centers = [(u, v) for at, u, v in positions[person] if abs(at - t) <= 0.41]
            drift = float(np.linalg.norm(np.ptp(centers, axis=0)) / (s * h))
            salient = len(centers) >= 4 and drift <= 0.35
            if (
                events
                and events[-1]["salient"] == salient
                and events[-1]["trackId"] == person
                and t - events[-1]["end"] < 0.8
            ):
                events[-1]["end"] = burst[-1][0]
                events[-1]["peaks"].append(t)
                continue
            events.append(
                dict(
                    kind="armsOpen",
                    t=t,
                    start=burst[0][0],
                    end=burst[-1][0],
                    peaks=[t],
                    x=x,
                    y=y,
                    scale=s,
                    drift=drift,
                    salient=salient,
                    trackId=person,
                    verified=False,
                )
            )
    return sorted(events, key=lambda e: e["t"])


def dense_review(data):
    playback, tracks = [], []
    rows = propose(data, playback, cadence=data["cadence"], dense=True, linked=tracks)
    # Suppress repeats per pair only. Keep a second peak after separation.
    chosen = []
    for row in sorted(rows, key=lambda r: -r["score"]):
        if row["gap"] > 0.25 or row["score"] < -0.55:
            continue
        if any(e["pair"] == row["pair"] and abs(e["t"] - row["t"]) < 1.25 for e in chosen):
            continue
        chosen.append(row)
    return (
        sorted(chosen, key=lambda r: r["t"]),
        playback,
        arm_cues(tracks, data["width"], data["height"]),
    )
