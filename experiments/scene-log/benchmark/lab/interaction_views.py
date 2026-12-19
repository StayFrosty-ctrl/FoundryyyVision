"""Time-aligned local, pair and context views from a single chronological decode."""
from pathlib import Path
import cv2
import numpy as np

VIEWS = ("pair", "upper", "context")


def clips(video, events, *, standalone=False, size=144):
    """Output RGB [windows, 3, 16, size, size]. No labels or frame annotations."""
    if not events:
        return np.empty((0, 3, 16, size, size, 3), np.uint8)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        w, h, fps, count = (cap.get(k) for k in (3, 4, 5, 7))
        if standalone:
            # Container frame counts in Oxford can overstate the decodable length.
            count = 0
            while cap.grab():
                count += 1
            cap.release()
            cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if not 1 <= fps <= 120 or count < 4 or min(w, h) < 12:
            raise ValueError("Unsupported constant-rate video")
        schedule = {}
        out = np.empty((len(events), 3, 16, size, size, 3), np.uint8)
        for i, e in enumerate(events):
            if standalone:
                x, y, scale, at = w / 2, h / 2, h * .69, count / 2
            else:
                x, y, scale, at = e["x"] * w, e["y"] * h, e["scale"] * h, e["t"] * fps
            if not (0 <= x <= w and 0 <= y <= h and scale >= 6 and 0 <= at <= count + 1):
                raise ValueError("Invalid proposal")
            for k, (span, dx, dy, up) in enumerate((
                (3, 1, .68, 0), (1.6, .71, .40, .09), (4, 1.45, .95, 0)
            )):
                length = min(count, fps * span) if not standalone else count * (.62 if k == 1 else 1)
                start = np.clip(at - length / 2, 0, count - length)
                rect = (slice(max(0, int(y - (dy + up) * scale)), int(y + (dy - up) * scale)),
                        slice(max(0, int(x - dx * scale)), int(x + dx * scale)))
                for j, n in enumerate(np.rint(start + np.linspace(0, length - 1, 16)).astype(int)):
                    schedule.setdefault(n, []).append((i, k, j, rect))
        index = 0
        for target in sorted(schedule):
            if target - index > 5 * fps:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(target)):
                    raise ValueError("Could not seek")
                index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if index > target:
                raise ValueError("Inaccurate seek")
            while index <= target:
                if not cap.grab():
                    raise ValueError(f"Truncated video {Path(video).name}")
                index += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("Frame unavailable")
            for i, k, j, rect in schedule[target]:
                out[i, k, j] = cv2.resize(frame[rect], (size, size))[:, :, ::-1]
        return out
    finally:
        cap.release()


def motion(views):
    """Spatial and temporal motion descriptors. Subtract global translation per frame."""
    results = []
    for clip in views:
        gray = [cv2.cvtColor(cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_RGB2GRAY) for f in clip]
        flow = []
        for a, b in zip(gray, gray[1:]):
            delta = cv2.calcOpticalFlowFarneback(a, b, None, .5, 2, 11, 2, 5, 1.1, 0)
            delta -= np.median(delta.reshape(-1, 2), axis=0)
            z = np.concatenate((delta, np.abs(delta)), axis=2)
            flow.append(cv2.resize(z.clip(-6, 6), (4, 4), interpolation=cv2.INTER_AREA))
        # Keep the order of approach, contact and separation.
        results.append(np.mean(np.reshape(flow, (3, 5, -1)), axis=1))
    return np.asarray(results, dtype=np.float32)
