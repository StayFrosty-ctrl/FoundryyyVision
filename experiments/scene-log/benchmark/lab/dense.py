"""Scan entire recordings on a fixed grid. No event proposals, tags or annotations are inputs."""

from grid import windows
from pathlib import Path
import cv2
import torch
import sys
import numpy as np
from encode import embed
from interaction_features import load


def scan(name):
    cap = cv2.VideoCapture(name + ".mp4" if name == "campus" else name + ".avi")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, b = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(b, (320, 224))[:, :, ::-1])
    cap.release()
    frames = np.stack(frames)
    times = np.arange(0.25, len(frames) / fps, 0.5)
    return frames, times, fps


def run(rank, kind):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = load(kind)
    j = kind == "jepa"
    for name in (["campus"] + [f"seq{i}" for i in range(1, 21)])[rank::8]:
        b, t, f = scan(name)
        reps = []
        for dur in (1.0, 2.0, 3.5):
            vec = []
            batch = []
            for k, a in enumerate(windows(b, t, f, dur)):
                batch.append(a)
                if len(batch) == (3 if j else 6) or k == len(t) - 1:
                    v = embed(net, np.concatenate(batch), "clean", jepa=j)
                    vec.append(v.half().cpu().numpy())
                    batch = []
            reps.append(np.concatenate(vec).reshape(len(t), 4, *v.shape[1:]))
        file = Path(f"dense-{kind}-{name}.npz")
        with open(str(file) + ".part", "wb") as out:
            np.savez(out, x=np.stack(reps), t=t)
        Path(str(file) + ".part").replace(file)
        print(kind, name, len(t), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
