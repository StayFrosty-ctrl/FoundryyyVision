"""Scan CAVIAR at 5 Hz without reading labels. Cache raw person boxes for tracker replay."""

from pathlib import Path
import argparse, sys, json, hashlib
import cv2
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_scan import detect, DIGESTS


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scan(path, model):
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.get(5) != 25 or cap.get(3) != 384 or cap.get(4) != 288:
            raise ValueError("Expected 384x288, 25 fps")
        frames = []
        n = 0
        while cap.grab():
            if n % 5 == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Decode failed")
                frames.append([n, detect(model, frame)])
            n += 1
        if not n:
            raise ValueError("No frames")
        return dict(sha=digest(path), n=n, frames=frames)
    finally:
        cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    if digest(args.weights) != DIGESTS["YOLO11n"]:
        raise ValueError("Bad weights")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    model = ort.InferenceSession(str(args.weights), opts, providers=["CPUExecutionProvider"])
    cv2.setNumThreads(1)
    for path in sorted(args.data.glob("*.mpg")):
        out = path.with_suffix(".boxes")
        if out.exists():
            continue
        row = scan(path, model)
        out.write_text(json.dumps(row))
        print(path.name, row["n"], flush=True)
