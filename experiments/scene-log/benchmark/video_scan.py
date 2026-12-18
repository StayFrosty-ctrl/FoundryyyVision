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


def detect(detector, frame):
    if detector.get_inputs()[0].name == "pixel_values":
        return [[x, y, u - x, v - y, s] for (x, u, y, v), _, s in detect26(detector, frame)[0][:16]]
    h, w = frame.shape[:2]
    ratio = 640 / max(w, h)
    u, v = round(w * ratio), round(h * ratio)
    x, y = (640 - u) // 2, (640 - v) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[y : y + v, x : x + u] = cv2.resize(frame, (u, v))
    tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    raw = detector.run(None, {"images": tensor})[0][0].T
    raw = raw[(raw[:, 4] >= 0.15) & (raw[:, 4:].argmax(1) == 0)]
    boxes = raw[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2 + [x, y]
    boxes /= ratio
    kept = cv2.dnn.NMSBoxes(boxes.tolist(), raw[:, 4].tolist(), 0.149, 0.5)
    return [[*boxes[i].tolist(), float(raw[i, 4])] for i in kept[:16]]


def scan(path, detector, estimator, hz=4):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps >= hz or count < 1:
        cap.release()
        raise ValueError("Expected fixed-rate video at 4 fps or higher")
    n = 0
    times = [0.0, 0.0]
    output = []
    start = time.monotonic()
    while cap.grab():
        if n == round(len(output) * fps / hz):
            ok, frame = cap.retrieve()
            if not ok:
                cap.release()
                raise ValueError("Frame decode failed")
            h, w = frame.shape[:2]
            a = time.monotonic()
            boxes = detect(detector, frame)
            b = time.monotonic()
            people = []
            for x, y, bw, bh, score in boxes:
                points = None
                if score >= 0.45:
                    points = pose(estimator, frame, (x + bw / 2, y + bh / 2, bw, bh)).round(4).tolist()
                people.append([x, y, bw, bh, score, points])
            output.append([n / fps, people])
            times[0] += b - a
            times[1] += time.monotonic() - b
        n += 1
    cap.release()
    if not n or not output or n < count - 1:
        raise ValueError("Unable to decode video")
    return dict(
        width=w,
        height=h,
        fps=fps,
        duration=n / fps,
        frames=output,
        seconds=time.monotonic() - start,
        detector=times[0],
        pose=times[1],
    )
