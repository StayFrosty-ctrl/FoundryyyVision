"""Locked checkpoint stress tests. Transform all three views before extracting features."""
import json
from pathlib import Path
import cv2
import numpy as np
from interaction_encode import visual
from interaction_data import samples
from interaction_fit import metrics
from interaction_features import load
from interaction_score import predict
import torch


def stress():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    encoder = load("kin")
    data = np.load("motion-data.npz")
    model = np.load("multiview.npz")
    valid = (data["f"] == -1) & (data["y"] >= 0)
    results = {}
    for kind in ("lowlight", "mirror", "occluded"):
        indices, pending, labels, rejected = [], [], [], 0

        def flush():
            nonlocal rejected
            if not pending:
                return
            v = np.stack(pending)
            if kind == "mirror":
                v = v[:, :, :, :, ::-1].copy()
            if kind == "lowlight":
                v = (v * .45).astype(np.uint8)
            if kind == "occluded":
                v[:, :, :, :, 60:84] = 90
            rows = [{} for _ in v]
            predict(rows, v, model, visual(encoder, v))
            from interaction_fit import LABELS
            for r in rows:
                a = r["interaction"]
                rejected += int(not a["motion"])
                labels.append(LABELS.index(a["label"]) if a["motion"] else 8)
            pending.clear()

        for ids, clips in samples():
            for i, v in zip(ids, clips, strict=True):
                if valid[i]:
                    indices.append(i)
                    pending.append(v)
                if len(pending) == 16:
                    flush()
        flush()
        assert sorted(indices) == np.flatnonzero(valid).tolist()
        result = metrics(data["y"][indices], np.asarray(labels), data["domain"][indices])
        results[kind] = dict(metrics=result, motion_rejections=rejected)
        Path("stress.json").write_text(json.dumps(results))
        print(kind, [v["correct"] for v in result.values()], flush=True)


if __name__ == "__main__":
    stress()
