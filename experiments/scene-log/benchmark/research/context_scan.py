"""Measure operator workload on a fixed list of untrimmed surveillance inputs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import json
import cv2
import torch
from video_scan import detect, net, DIGESTS
from interaction_features import digest


def get(path):
    out = Path(path).name
    try:
        if not Path(out).exists():
            with urlopen(
                "https://huggingface.co/datasets/mteb/ucf-crime/resolve/8d783bb55269300114f9773a3c068b48a4940e4a/"
                + path,
                timeout=80,
            ) as src:
                b = src.read(150000001)
            if len(b) > 150000000:
                raise ValueError("File too large")
            Path(out).write_bytes(b)
        return out
    except (ValueError, OSError) as e:
        print(out, str(e)[:50], flush=True)
        return None


def main():
    cv2.setNumThreads(1)
    torch.cuda.init()
    detector = net("yolo.onnx", DIGESTS["YOLO11n"])
    controls = json.loads(Path("camera-control.json").read_text())
    with ThreadPoolExecutor(4) as pool, open("controls.jsonl", "w") as out:
        seen = set()
        for path in pool.map(get, controls):
            if not path:
                continue
            sha = digest(path)
            if sha in seen:
                continue
            seen.add(sha)
            cap = cv2.VideoCapture(path)
            fps = cap.get(5)
            rows = []
            try:
                for i in range(round(fps * 20)):
                    if not cap.grab():
                        break
                    if i != round(len(rows) * fps / 5):
                        continue
                    ok, img = cap.retrieve()
                    if not ok:
                        break
                    tags = []
                    detect(detector, img, tags)
                    rows.append([r for r in tags if r[-1] >= 0.45])
            finally:
                cap.release()
            if len(rows) >= 15:
                print(path, len(rows), flush=True)
                print(json.dumps(dict(name=path, sha=sha, frames=rows)), file=out, flush=True)


if __name__ == "__main__":
    main()
