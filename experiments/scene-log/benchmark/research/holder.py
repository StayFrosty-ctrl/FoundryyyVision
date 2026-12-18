"""Test holder scoring with detector proposals instead of annotated crops."""

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from holder_model import Holder, inputs, once
from holding import example
from tiled import augment
from trainhold import measure
from video_scan import DIGESTS, net


def iou(a, b):
    area = lambda p: (p[1] - p[0]) * (p[3] - p[2])
    shared = max(0, min(a[1], b[1]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[2], b[2]))
    return shared / max(1, area(a) + area(b) - shared)


def match(box, options):
    candidates = [(iou(box, r), r) for r, _, _ in options]
    score, best = max(candidates, default=(0, None))
    return best if score >= 0.5 else None


def test(detector, model_file, threshold, tiled):
    cv2.setNumThreads(1)
    model = Holder("dinov2", "holding-head.npz")
    yolo = net(model_file, DIGESTS[detector])
    rows = []
    seen = set()
    for file in sorted(glob.glob("hoi/data/test*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
            items = []
            for row in batch.to_pylist():
                ex = example(row)
                if not ex:
                    continue
                sample, cat, y, key = ex
                if key in seen:
                    continue
                seen.add(key)
                result = dict(category=cat, y=y, actual=None)
                rows.append(result)
                image = cv2.imdecode(
                    np.frombuffer(row["image"]["bytes"], dtype=np.uint8),
                    cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
                )
                infer = lambda im: once(yolo, im, threshold)
                people, objects = augment(image, infer, infer(image)) if tiled else infer(image)
                human, obj = sample[3:5]
                h = match(human, people)
                o = match(obj, objects)
                if h and o:
                    observed = inputs(image, h, o)
                    if observed:
                        items.append((observed, result))
            if items:
                for s, (_, r) in zip(model.score([t[0] for t in items]), items):
                    r["actual"] = float(s)
        print(file, len(rows), flush=True)
    covered = np.array([e["actual"] is not None for e in rows])
    truth = np.array([e["y"] for e in rows])
    chosen = np.array([(e["actual"] or 0) >= 0.5 for e in rows])
    print("Matched boxes", measure(chosen[covered], truth[covered]))
    print("Recovered positives", int((truth & chosen).sum()), int(truth.sum()))
    Path(f"{detector}-{threshold}-{tiled}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_file")
    parser.add_argument("--detector", choices=list(DIGESTS), default="YOLO11n")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--tiled", action="store_true")
    args = parser.parse_args()
    test(args.detector, args.model_file, args.threshold, args.tiled)
