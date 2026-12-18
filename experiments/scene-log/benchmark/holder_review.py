"""Optional holder inference over synchronized detections. Requires the private research head."""

import json
import subprocess
from pathlib import Path

import cv2
from handoffs import transfers
from holder_model import inputs, once

CATEGORIES = {
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    29: "frisbee",
    32: "sports ball",
    34: "baseball bat",
    35: "baseball glove",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    63: "laptop",
    65: "remote",
    67: "cell phone",
    73: "book",
    77: "teddy bear",
}


def holders(path, observations, detector, model):
    w, h = observations["width"], observations["height"]
    fps = observations["fps"]
    frames = []
    cap = cv2.VideoCapture(str(path))
    i = 0
    try:
        for t, people in observations["frames"]:
            target = round(t * fps)
            while i <= target:
                if not cap.grab():
                    raise ValueError("Truncated recording")
                i += 1
            boxes = [
                dict(
                    x=x / w,
                    x2=(x + bw) / w,
                    y=y / h,
                    y2=(y + bh) / h,
                    score=s,
                    pose=p,
                    label="person",
                )
                for x, y, bw, bh, s, p in people
            ]
            if any(b["pose"] for b in boxes):
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError("Decode failed")
                _, objects = once(detector, image, 0.18)
                for (x, u, y, v), cls, s in objects:
                    if cls in CATEGORIES and v - y >= 6 and u - x >= 6:
                        boxes.append(
                            dict(
                                x=x / w, x2=u / w, y=y / h, y2=v / h, label=CATEGORIES[cls], score=s
                            )
                        )
            frames.append(
                dict(
                    t=t,
                    boxes=[b for b in boxes if b["score"] >= 0.45],
                    support=[b for b in boxes if b["score"] < 0.45],
                )
            )
    finally:
        cap.release()
    cmd = "console.log(JSON.stringify(require('./web/byte')(JSON.parse(require('fs').readFileSync(0)),Number(process.argv[1]))))"
    linked = json.loads(
        subprocess.run(
            ["node", "-e", cmd, str(observations.get("cadence", 0.25))],
            text=True,
            check=True,
            capture_output=True,
            cwd=Path(__file__).resolve().parents[1],
            input=json.dumps(frames),
        ).stdout
    )
    cap = cv2.VideoCapture(str(path))
    i = 0
    output = []

    def bounds(b):
        return [
            max(0, round(b["x"] * w)),
            min(w, round(b["x2"] * w)),
            max(0, round(b["y"] * h)),
            min(h, round(b["y2"] * h)),
        ]

    try:
        for f in linked:
            items = []
            output.append(dict(t=f["t"], items=items))
            objects = [b for b in f["boxes"] if b["label"] != "person" and not b["weak"]]
            if not objects:
                continue
            target = round(f["t"] * fps)
            while i <= target:
                if not cap.grab():
                    raise ValueError("Incomplete second pass")
                i += 1
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError("Missing object frame")
            for obj in objects:
                a, b, c, d = bounds(obj)
                pairs = []
                for person in f["boxes"]:
                    if not person.get("pose"):
                        continue
                    height = max(1, (person["y2"] - person["y"]) * h)
                    distances = [
                        ((max(0, a - x, x - b) ** 2 + max(0, c - y, y - d) ** 2) ** 0.5) / height
                        for x, y, s in person["pose"][9:11]
                        if s > 0.3
                    ]
                    if not distances or min(distances) > 0.2:
                        continue
                    crop = inputs(image, bounds(person), [a, b, c, d])
                    if crop:
                        pairs.append((person["trackId"], min(distances), crop))
                if pairs:
                    scores = model.score([row[2] for row in pairs])
                    items.append(
                        dict(
                            label=obj["label"],
                            object_id=obj["trackId"],
                            x=(a + b) / (2 * w),
                            y=(c + d) / (2 * h),
                            scale=(d - c) / h,
                            scores=[
                                dict(person=k, distance=r, value=float(score))
                                for (k, r, _), score in zip(pairs, scores, strict=True)
                            ],
                        )
                    )
    finally:
        cap.release()
    return output, transfers(output)
