"""Research only. Extract candidate person-object pairs from the HICO-DET mirror.
Labels refer to hold/carry annotations. They cannot establish a handoff.
"""

import hashlib
import time
from ast import literal_eval
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel
from holder_model import inputs

PORTABLE = set(
    "backpack handbag suitcase umbrella bottle cup bowl fork knife spoon banana apple sandwich orange broccoli carrot hot_dog pizza donut cake frisbee kite baseball_bat baseball_glove skateboard tennis_racket sports_ball surfboard wine_glass book cell_phone laptop remote mouse keyboard toothbrush scissors teddy_bear hair_drier vase".split()
)
HOLD = {"hold", "carry"}




def example(row):
    positive = literal_eval(row["positive_captions"])
    objects = {k for k, v in positive if k in PORTABLE}
    if len(objects) != 1:
        return
    category = objects.pop()
    held = any(k == category and v in HOLD for k, v in positive)
    if not held:
        negatives = literal_eval(row["negative_captions"])
        ambiguous = literal_eval(row["ambiguous_captions"])
        if any(k == category and v in HOLD for k, v in ambiguous):
            return
        if not any(k == category and v in HOLD for k, v in negatives):
            return
    mapping = dict(zip(literal_eval(row["positive_objects"]), positive, strict=True))
    pairs = []
    for o in literal_eval(row["objects"]):
        match = mapping.get(o["id"] - 1)
        if match is None or match[0] != category or (held and match[1] not in HOLD) or o["invis"]:
            continue
        a, b = o["bbox_human"], o["bbox_object"]
        if not isinstance(a, list) or not isinstance(b, list) or len(a) != 4 or len(b) != 4:
            continue
        if not all(isinstance(v, int) for v in a + b):
            continue
        pairs.append((a, b))
    if not pairs:
        return
    raw = row["image"]["bytes"]
    image = cv2.imdecode(
        np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        return
    size = literal_eval(row["size"])
    if tuple(size[:2]) != image.shape[1::-1]:
        return
    a, b = pairs[0]
    data = inputs(image, a, b)
    if data:
        return data, category, held, hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def extract():
    cv2.setNumThreads(1)
    model = (
        AutoModel.from_pretrained("dinov2", local_files_only=True, use_safetensors=True)
        .half()
        .cuda()
        .eval()
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
    start = time.monotonic()
    for f in sorted(Path("hoi/data").glob("*.parquet")):
        dest = Path(f.stem + ".npz")
        if dest.exists():
            continue
        pending = []
        results = []

        def flush():
            if not pending:
                return
            images = np.stack([img for r in pending for img in r[0][:2]])[:, :, :, ::-1].copy()
            tensor = (torch.from_numpy(images).to("cuda") / 255 - mean) / std
            tokens = model(tensor.permute(0, 3, 1, 2).half()).last_hidden_state.float()
            features = torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], 1).reshape(len(pending), -1)
            for emb, (data, cat, y, uid) in zip(features.cpu().numpy(), pending):
                results.append((emb, data[2], cat, int(y), uid))
            pending.clear()

        for batch in pq.ParquetFile(f).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                entry = example(row)
                if entry:
                    pending.append(entry)
            if len(pending) >= 32:
                flush()
        flush()
        x, g, c, y, uid = map(np.array, zip(*results))
        np.savez(dest, x=x, g=g, c=c, y=y, uid=uid)
        print(f, len(y), sum(y), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    extract()
