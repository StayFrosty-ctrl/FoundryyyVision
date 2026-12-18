"""Check a frozen feedback model against the original on a separate set of recordings."""

from scene_feedback import controls
from scene_review import reviewers
from interaction_features import load
from scene_train import margin, LABELS
import torch
import cv2
import json
from pathlib import Path

if __name__ == "__main__":
    cv2.setNumThreads(1)
    rows, x = controls(Path("final"), load("kin"))
    nets, cfg = reviewers(Path("feedback"))
    with torch.inference_mode():
        z = (
            torch.stack(
                [m(((x[:, : cfg["channels"]] - a[0]) / b[0])).softmax(-1) for m, a, b in nets]
            )
            .mean(0)
            .cpu()
            .numpy()
        )
    for r, k, g in zip(rows, z.argmax(1), margin(z), strict=True):
        r["new"] = dict(label=LABELS[k], review=bool(k != 8 and g >= cfg["cut"]), margin=float(g))
    Path("followup.json").write_text(json.dumps(rows, allow_nan=False))
