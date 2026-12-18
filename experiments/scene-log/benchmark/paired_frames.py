"""Read only necessary frames once per batch of spatially overlapping proposals."""

from collections import defaultdict

import cv2
import numpy as np


def crops(cap, events, span=3.0, zoom=1.0):
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    length = min(count, round(span * fps))
    if not events or length < 2:
        raise ValueError("Expected at least two decodable source frames")
    schedule = defaultdict(list)
    for i, event in enumerate(events):
        start = min(max(0, round(event["t"] * fps - length / 2)), count - length)
        side = round(event["scale"] * h * zoom)
        x, y = round(event["x"] * w), round(event["y"] * h)
        bounds = (
            slice(max(0, y - round(side * 0.68)), y + round(side * 0.68)),
            slice(max(0, x - side), x + side),
        )
        for j, n in enumerate(np.linspace(start, start + length - 1, 16).round().astype(int)):
            schedule[n].append((i, j, bounds))
    result = np.empty((len(events), 16, 224, 336, 3), dtype=np.uint8)
    index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    for target in sorted(schedule):
        if target < index or target - index > fps * 3:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(target)):
                raise ValueError("Video seek failed")
            index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if target < index:
            raise ValueError("Seek skipped a requested frame")
        while index <= target:
            if not cap.grab():
                raise ValueError("Truncated video")
            index += 1
        ok, frame = cap.retrieve()
        if not ok:
            raise ValueError("Frame unavailable")
        for i, j, bounds in schedule[target]:
            result[i, j] = cv2.resize(frame[bounds], (336, 224))[:, :, ::-1]
    return result


def load_crop(cap, event, span=3.0, zoom=1.0):
    return crops(cap, [event], span, zoom)[0]


def has_temporal_evidence(clip):
    """Reject freeze frames and short loops before interpreting an action.

    Four distinct views are a minimum quality check. Camera motion, a bystander,
    or a scene change can also pass it. This never establishes contact.
    """
    distinct = []
    for frame in clip:
        gray = cv2.cvtColor(
            cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY
        )
        if all(np.count_nonzero(cv2.absdiff(gray, old) > 12) >= 30 for old in distinct):
            distinct.append(gray)
            if len(distinct) >= 4:
                return True
    return False
