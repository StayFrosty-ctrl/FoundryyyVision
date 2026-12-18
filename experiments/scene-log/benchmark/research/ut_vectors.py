"""Research-only GPU probe on UT-Interaction. Run from the folder containing ut/data and vmae."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import VideoMAEModel

torch.manual_seed(42)
torch.set_num_threads(3)
cv2.setNumThreads(1)
base = Path("ut/data")
rows = [
    (directory / r["file_name"], r["class_id"], r["sequence"])
    for directory in (base / "set1", base / "set2")
    for r in map(json.loads, (directory / "metadata.jsonl").read_text().splitlines())
]
assert len(rows) == 120 and all(p.is_file() for p, _, _ in rows)


def frames(path):
    cap = cv2.VideoCapture(str(path))
    images = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        images.append(cv2.resize(frame, (224, 224))[:, :, ::-1])
    cap.release()
    return np.stack(images)


@torch.inference_mode()
def extract():
    net = (
        VideoMAEModel.from_pretrained("vmae", use_safetensors=True, local_files_only=True)
        .eval()
        .half()
        .cuda()
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
    start = time.monotonic()
    vectors = []
    for i, (path, _, _) in enumerate(rows):
        images = frames(path)
        views = []
        for lo, hi in [(0, 1), (0.15, 0.85), (0, 0.8), (0.2, 1)]:
            ids = np.rint(np.linspace(lo, hi, 16) * (len(images) - 1)).astype(int)
            views.extend([images[ids], images[ids, :, ::-1]])
        clips = (torch.from_numpy(np.stack(views)).cuda() / 255 - mean) / std
        hidden = net(clips.permute(0, 1, 4, 2, 3).half()).last_hidden_state.float()
        tokens = hidden.reshape(8, 8, 14, 14, -1)
        pooled = tokens.mean((2, 3))
        vectors.append(
            torch.cat(
                [
                    pooled.mean(1),
                    pooled.std(1),
                    pooled[:, 4:].mean(1) - pooled[:, :4].mean(1),
                    tokens[:, :, 4:10, 4:10].mean((1, 2, 3)),
                ],
                dim=1,
            )
            .cpu()
            .numpy()
        )
        if (i + 1) % 20 == 0:
            print("encoded", i + 1, round(time.monotonic() - start, 2), flush=True)
    np.save("vectors.npy", np.stack(vectors))


if __name__ == "__main__":
    extract()
