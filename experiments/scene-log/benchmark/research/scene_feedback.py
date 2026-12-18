"""Train an experimental revision on visually reviewed weak negatives from 4 recordings."""

import json
from pathlib import Path
import cv2
import numpy as np
import torch
from paired_frames import crops
from scene_temporal import tokens, fit
from scene_train import VIEWS, manifest, score, margin, LABELS
from interaction_features import load, digest

# Five-frame contact sheets did not substantiate the original predictions.
# These are weak training labels. Never use them as scored ground truth.
REVIEWED = {"783", "881", "890", "891"}


def controls(folder, encoder, training=False):
    inputs = [json.loads(s) for s in (folder / "controls.jsonl").read_text().splitlines()]
    events = [json.loads(s) for s in (folder / "control-proposals.jsonl").read_text().splitlines()]
    rows = []
    features = []
    for r, b in zip(inputs, events, strict=True):
        source = r["name"].split("_")[2]
        if training and source not in REVIEWED:
            continue
        path = folder / r["name"]
        if digest(path) != b["sha"] or b["sha"] != r["sha"]:
            raise ValueError("Clip mismatch")
        picks = [
            e
            for e in b["events"]
            if "temporal_action" in e and (not training or e["temporal_action"]["review"])
        ]
        cap = cv2.VideoCapture(str(path.resolve()))
        try:
            for j in range(0, len(picks), 6):
                part = picks[j : j + 6]
                clips = crops(cap, part)
                x = np.stack([[cv2.resize(f, (256, 256)) for f in clip] for clip in clips])
                features.extend(tokens(encoder, x))
                rows.extend(dict(name=source, t=e["t"], old=e["temporal_action"]) for e in part)
        finally:
            cap.release()
    return rows, torch.as_tensor(np.stack(features), device="cuda")


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    y, f, d = manifest()
    dev = f >= 0
    test = (f == -1) & (y >= 0)
    data = torch.as_tensor(np.stack([np.load("token-" + k + ".npy") for k in VIEWS]), device="cuda")
    cfg = json.loads(Path("temporal-results.json").read_text())["best"]
    encoder = load("kin")
    rows, weak = controls(Path("repeat"), encoder, True)
    if {r["name"] for r in rows} != REVIEWED:
        raise ValueError("Missing reviewed recordings")
    train = torch.cat([data[:3, dev], weak[None].repeat(3, 1, 1, 1)], dim=1)
    print("weak labels", len(rows), "train shape", train.shape, flush=True)
    pred = []
    for seed in (75, 928):
        for epoch, fn in fit(
            train,
            np.r_[y[dev], np.full(len(rows), 8)],
            cfg["channels"],
            cfg["balance"],
            seed,
            cfg["epochs"],
            f"feedback-{seed}.safetensors",
        ):
            if epoch == cfg["epochs"]:
                pred.append(fn(data))
    z = np.mean(pred, 0)
    r = dict(weak=len(rows), best=cfg, views={}, predictions={})
    for i, name in enumerate(VIEWS):
        p = z[i, test].argmax(1)
        r["predictions"][name] = p.tolist()
        r["views"][name] = score(y[test], d[test], p)
    r["campus"] = [
        dict(label=LABELS[k], margin=float(g), review=bool(g >= cfg["cut"] and k != 8))
        for k, g in zip(z[0, f == -2].argmax(1), margin(z[0, f == -2]))
    ]
    Path("feedback-results.json").write_text(json.dumps(r, allow_nan=False))
    print("locked", flush=True)


if __name__ == "__main__":
    main()
