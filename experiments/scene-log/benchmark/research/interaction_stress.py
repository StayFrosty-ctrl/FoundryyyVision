"""Two deterministic stress views, with variants of each clip kept in its original fold."""

import numpy as np
import torch
import cv2
from interaction_features import load, encode


def degraded(batch):
    return np.stack(
        [
            [
                cv2.resize(cv2.resize(f, (72, 72), interpolation=cv2.INTER_AREA), (256, 256))
                for f in clip
            ]
            for clip in batch
        ]
    )


def tighter(batch):
    # Vary context in time and space. No crop uses an action annotation.
    ids = np.rint(np.linspace(2, 13, 16)).astype(int)
    return np.stack(
        [[cv2.resize(f[24:-24, 24:-24], (256, 256)) for f in clip[ids]] for clip in batch]
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    data = np.load("frames.npy", mmap_mode="r")
    model = load("kin")
    for op in [degraded, tighter]:
        out = []
        for i in range(0, len(data), 6):
            a = op(data[i : i + 6])
            x = encode(model, "kin", np.concatenate([a, a[:, :, :, ::-1]]))
            out.extend((x[: len(a)] + x[len(a) :]) / 2)
        np.save(op.__name__ + ".npy", np.stack(out))
        print(op.__name__, len(out), flush=True)
