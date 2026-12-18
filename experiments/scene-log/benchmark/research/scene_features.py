"""Build blind interaction tensors from frozen proposals and Oxford clips."""

import json
import zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
from paired_frames import crops, has_temporal_evidence
from interaction_features import digest, load, sample, encode
from research_inputs import tv

ARCHIVES = [
    "172965ce7208704165448c6d8890d9853e9fee96ffc7e06036bb0ea1b6c29b2f",
    "8c79287321b2aaa0d0a348e9994fd3a9442fafce1f1ac1c8b28a7deef545e07e",
]
CAMPUS = "fdaae4b4057cdc95e6ac29206217a1ca758db588ce9dfd1dc768e665421c8818"


def view(x, name):
    if name == "clean":
        return x
    small = name in ("small", "partial", "challenge")
    if small:
        n = 56 if name != "challenge" else 43
        x = np.stack(
            [
                [
                    cv2.resize(cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA), (256, 256))
                    for f in clip
                ]
                for clip in x
            ]
        )
    else:
        x = x.copy()
    if name in ("partial", "challenge", "screen"):
        # Fixed-width obstruction crosses the pair, without access to labels.
        # Challenge changes its direction and size and is never used for selection.
        for t in range(16):
            start = 38 + 10 * t if name != "challenge" else 205 - 11 * t
            x[:, t, :, start : start + (30 if name != "challenge" else 42)] = 104
    return x


def prepare():
    rows = json.loads(Path("contact-windows.json").read_text())
    if digest("campus.mp4") != CAMPUS:
        raise ValueError("Wrong sample")
    for i, h in enumerate(ARCHIVES):
        file = f"{i + 1}.zip"
        if digest(file) != h:
            raise ValueError(file)
        with zipfile.ZipFile(file) as z:
            for k in range(1 + i * 10, 11 + i * 10):
                f = f"seq{k}.avi"
                Path(f).write_bytes(z.read(f))
    tv(Path("."))
    files = sorted(Path("tv").glob("*.avi"))
    if len(set(map(digest, files))) != 300:
        raise ValueError("Duplicate clips")
    data = np.lib.format.open_memmap(
        "scenes.npy", mode="w+", shape=(len(rows) + len(files), 16, 256, 256, 3), dtype=np.uint8
    )
    for name in dict.fromkeys(r["video"] for r in rows):
        cap = cv2.VideoCapture("campus.mp4" if name == "campus" else name + ".avi")
        idx = [i for i, r in enumerate(rows) if r["video"] == name]
        try:
            clips = crops(cap, [rows[i] for i in idx])
        finally:
            cap.release()
        for i, clip in zip(idx, clips, strict=True):
            if not has_temporal_evidence(clip):
                raise ValueError(f"Frozen proposal {i}")
            data[i] = np.stack([cv2.resize(f, (256, 256)) for f in clip])
    for i, p in enumerate(files, len(rows)):
        data[i] = sample(p)
    data.flush()
    Path("tv-order.json").write_text(json.dumps([p.stem for p in files]))


def descriptors(model, x):
    v = encode(model, "kin", np.concatenate([x, x[:, :, :, ::-1]]))
    return (v[: len(x)] + v[len(x) :]) / 2


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    prepare()
    data = np.load("scenes.npy", mmap_mode="r")
    model = load("kin")
    for name in ("clean", "small", "partial", "screen", "challenge"):
        out = []
        for i in range(0, len(data), 6):
            out.extend(descriptors(model, view(data[i : i + 6].copy(), name)))
        np.save(name + ".npy", np.stack(out))
        print(name, len(out), flush=True)
