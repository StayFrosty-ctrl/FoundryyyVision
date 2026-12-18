"""Run a sparse YOLO and RTMPose-t scan, independent of activity labels."""

import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import onnxruntime as ort
from temporal.arms import DIGEST as DIGEST, pose


def net(path, expected):
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Incorrect weights")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        path, opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider unavailable")
    return session


DIGESTS = {
    "YOLO11n": "1d49fd53d95a9793ddb9712095e08bb74f9511d8be216d21bf89bc3f9643a365",
    "YOLO26x": "73970a0227222a6e454b7b12f8453bd228183ebc688a62699e7ba57b3e105c42",
}


def detect26(model, image, threshold=0.15):
    h, w = image.shape[:2]
    rgb = cv2.resize(image, (640, 640))[:, :, ::-1].transpose(2, 0, 1)[None].astype("float32") / 255
    logits, boxes = model.run(["logits", "pred_boxes"], {"pixel_values": rgb})
    probs = 1 / (1 + np.exp(-np.clip(logits[0], -50, 50)))
    categories = probs.argmax(1)
    scores = probs.max(1)
    result = [[], []]
    for i in np.flatnonzero(scores >= threshold):
        u, v, b, d = boxes[0, i]
        rect = (
            max(0, round((u - b / 2) * w)),
            min(w, round((u + b / 2) * w)),
            max(0, round((v - d / 2) * h)),
            min(h, round((v + d / 2) * h)),
        )
        if rect[0] < rect[1] and rect[2] < rect[3]:
            result[int(categories[i] != 0)].append((rect, int(categories[i]), float(scores[i])))
    return result


# Preserve detector evidence separately from tracked people and action labels.
COCO = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|"
    "stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|"
    "backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|"
    "baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|"
    "bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|"
    "potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|"
    "oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush"
).split("|")


def detect(detector, frame, tags=None):
    h, w = frame.shape[:2]

    def tag(cls, x, y, u, v, score):
        bounds = [round(max(0, min(1, float(z))), 5) for z in (x / w, y / h, u / w, v / h)]
        if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
            tags.append([COCO[cls], *bounds, round(float(score), 5)])

    if detector.get_inputs()[0].name == "pixel_values":
        people, objects = detect26(detector, frame)
        if tags is not None:
            for (x, u, y, v), cls, s in people + objects:
                tag(cls, x, y, u, v, s)
        return [[x, y, u - x, v - y, s] for (x, u, y, v), _, s in people[:16]]
    ratio = 640 / max(w, h)
    u, v = round(w * ratio), round(h * ratio)
    x, y = (640 - u) // 2, (640 - v) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[y : y + v, x : x + u] = cv2.resize(frame, (u, v))
    tensor = (
        np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    )
    raw = detector.run(None, {"images": tensor})[0][0].T
    if tags is not None:
        scores = raw[:, 4:].max(1)
        classes = raw[:, 4:].argmax(1)
        for cls in np.unique(classes[scores >= 0.15]):
            ids = np.flatnonzero((scores >= 0.15) & (classes == cls))
            rect = raw[ids, :4].copy()
            rect[:, :2] -= rect[:, 2:] / 2 + [x, y]
            rect /= ratio
            for i in cv2.dnn.NMSBoxes(rect.tolist(), scores[ids].tolist(), 0.149, 0.5):
                a, b, c, d = rect[i]
                tag(cls, a, b, a + c, b + d, scores[ids[i]])
    raw = raw[(raw[:, 4] >= 0.15) & (raw[:, 4:].argmax(1) == 0)]
    boxes = raw[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2 + [x, y]
    boxes /= ratio
    kept = cv2.dnn.NMSBoxes(boxes.tolist(), raw[:, 4].tolist(), 0.149, 0.5)
    return [[*boxes[i].tolist(), float(raw[i, 4])] for i in kept[:16]]


MEDIUM = "5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c"


def scan(path, detector, estimator, hz=4, *, support_pose=False):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if support_pose:
        hz = min(hz, fps)
    if not fps >= max(4, hz) or count < 1:
        cap.release()
        raise ValueError("Expected fixed-rate video at 4 fps or higher")
    n = 0
    times = [0.0, 0.0]
    output = []
    detections = []
    start = time.monotonic()
    while cap.grab():
        if n == round(len(output) * fps / hz):
            ok, frame = cap.retrieve()
            if not ok:
                cap.release()
                raise ValueError("Frame decode failed")
            h, w = frame.shape[:2]
            a = time.monotonic()
            tags = []
            boxes = detect(detector, frame, tags if support_pose else None)
            if support_pose:
                detections.append([n / fps, tags])
            b = time.monotonic()
            people = []
            for x, y, bw, bh, score in boxes:
                points = None
                if score >= 0.45 or support_pose:
                    points = (
                        pose(estimator, frame, (x + bw / 2, y + bh / 2, bw, bh)).round(4).tolist()
                    )
                people.append([x, y, bw, bh, score, points])
            output.append([n / fps, people])
            times[0] += b - a
            times[1] += time.monotonic() - b
        n += 1
    cap.release()
    if not n or not output or n < count - 1:
        raise ValueError("Unable to decode video")
    return dict(
        dense=support_pose,
        detections=detections,
        cadence=1 / hz,
        width=w,
        height=h,
        fps=fps,
        duration=n / fps,
        frames=output,
        seconds=time.monotonic() - start,
        detector=times[0],
        pose=times[1],
    )
