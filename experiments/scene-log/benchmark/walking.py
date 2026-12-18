"""Estimate walking versus little displacement on fixed-camera person tracks."""

import json
from pathlib import Path
import numpy as np


def features(rows, aspect):
    # Rows are 5 Hz samples over two seconds, with no extrapolation across long gaps.
    valid = [(i, b) for i, b in enumerate(rows) if b is not None]
    if (
        len(rows) != 11
        or len(valid) < 9
        or rows[5] is None
        or any(b - a > 2 for (a, _), (b, _) in zip(valid, valid[1:]))
    ):
        return None
    times, boxes = zip(*valid)
    x, y, u, v = np.asarray(boxes).T
    height = v - y
    size = np.median(height)
    if size <= 0:
        return None
    centers = np.stack([(x + u) * aspect / 2, (y + v) / 2], 1) / size
    drift = np.linalg.norm(centers[-1] - centers[0]) * 10 / (times[-1] - times[0])
    span = np.linalg.norm(np.ptp(centers, axis=0))
    speed = np.linalg.norm(np.diff(centers, axis=0), axis=1) / np.diff(times)
    feet = np.stack([centers[:, 0], v / size], 1)
    reach = np.linalg.norm(feet[:3].mean(0) - feet[-3:].mean(0))
    width = (u - x) * aspect / size
    return np.array(
        [drift, span, speed.mean(), np.median(speed), reach, np.std(height) / size, np.std(width)]
    )


def predict(model, x):
    z = np.clip((np.log1p(x) - model["center"]) / model["scale"], -4, 4)
    return z @ model["weight"] + model["intercept"]


def infer(tracks, aspect, model):
    # Only accept the cadence the model was evaluated on.
    if len(tracks) < 11:
        return []
    if any(abs(b[0] - a[0] - 0.2) > 0.05 for a, b in zip(tracks, tracks[1:])):
        raise ValueError("Expected 5 Hz tracks")
    frames = [{b[0]: b[1:5] for b in boxes} for _, boxes in tracks]
    output = []
    for i in range(5, len(frames) - 5, 5):
        for person in frames[i]:
            x = features([row.get(person) for row in frames[i - 5 : i + 6]], aspect)
            if x is None:
                continue
            score = float(predict(model, x))
            output.append(
                dict(
                    trackId=person,
                    t=tracks[i][0],
                    kind="walking" if score >= 0 else "little displacement",
                    margin=abs(score),
                    verified=False,
                )
            )
    return output


def annotate(report, aspect, model):
    # At 10 Hz, retain the original IDs for the UI while sampling every other observation.
    # This does not imply the 5 Hz tracking metrics also apply to a 10 Hz association pass.
    step = report.get("cadence")
    if report.get("schema") != "pair-review-v1" or step not in (0.1, 0.2):
        raise ValueError("Expected 5 or 10 Hz pair report")
    if not np.isfinite(aspect) or not 0.1 <= aspect <= 10:
        raise ValueError("Invalid aspect ratio")
    for k in ["center", "weight", "scale"]:
        if np.shape(model[k]) != (7,) or not np.isfinite(model[k]).all():
            raise ValueError("Invalid parameters")
    if min(model["scale"]) <= 0 or not np.isfinite(model["intercept"]):
        raise ValueError("Bad scale or bias")
    samples = report["tracks"][:: 2 if step == 0.1 else 1]
    states = infer(samples, aspect, model)
    frames = {t: {b[0]: b[1:5] for b in boxes} for t, boxes in samples}
    for s in states:
        s["box"] = frames[s["t"]][s["trackId"]]
    return dict(report, walking_estimates=states)


if __name__ == "__main__":
    import argparse, hashlib, cv2

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("video", "report", "weights", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    data = json.loads(args.report.read_text())
    with args.video.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != data["video_sha256"]:
            parser.error("Report belongs to a different video")
    cap = cv2.VideoCapture(str(args.video))
    try:
        if not cap.isOpened():
            parser.error("Cannot open input video")
        aspect = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    finally:
        cap.release()
    model = args.weights.read_bytes()
    output = annotate(data, aspect, json.loads(model))
    output["walking_head_sha256"] = hashlib.sha256(model).hexdigest()
    with args.output.open("x") as f:
        json.dump(output, f, allow_nan=False)
