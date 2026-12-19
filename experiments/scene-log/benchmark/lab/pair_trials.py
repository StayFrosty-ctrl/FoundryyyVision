"""Test transfer from external clips, with held-out recordings excluded from tuning."""

import sys
import time
import json
import os
from pathlib import Path
import numpy as np
import torch
from models import inputs, split, train, atomic
from scene_train import manifest, LABELS, objective, score, margin

VIEWS = ["clean", "small", "obstruct"]
SOURCE = {
    "shake_hands": "handshake",
    "hug": "hug",
    "kick": "kick",
    "punch": "punch",
    "push": "push",
    "kiss": "kiss",
}


def joint(name, v):
    if not os.getenv("JOINT"):
        return inputs(name, v)
    os.environ["FEATURES"] = "features"
    a = inputs(name, v)
    os.environ["FEATURES"] = "jfeatures"
    b = inputs(name, v)
    return torch.cat([a[:, :768], b[:, :1024], a[:, 768:], b[:, 1024:]], 1)


def aux(seed):
    data = torch.stack([joint("hmdb", v) for v in VIEWS])
    _, classes, y, m = split("hmdb")
    selected = []
    labels = []
    for key, name in SOURCE.items():
        indices = torch.where(m["train"] & (y == classes.index(key)))[0]
        # No more than 24 external clips per training class.
        torch.manual_seed(seed)
        indices = indices[torch.randperm(len(indices))[:24]]
        selected.extend(indices.tolist())
        labels.extend([LABELS.index(name)] * len(indices))
    return data[:, selected], torch.tensor(labels, device="cuda")


def setup(mode):
    data = torch.stack([joint("pairs", v) for v in VIEWS])
    y, f, d = manifest()
    labels = torch.tensor(y, device="cuda")
    return data, y, f, d, labels, aux(148) if mode else None


def configure(rank):
    return dict(
        channels=(
            1792 if os.getenv("JOINT") else 1024 if os.getenv("FEATURES") == "jfeatures" else 768
        )
        * (1 + rank % 2),
        width=96,
        attention=bool(rank % 4 >= 2),
        balance=0.35 if rank % 2 == 0 else 0,
        seed=475 + rank,
        batch=96,
        lr=0.001,
    )


def augment(data, y, add):
    if add is None:
        return data, y
    return torch.cat((data, add[0]), 1), torch.cat((y, add[1]))


def worker(rank):
    cfg = configure(rank)
    transfer = rank >= 4
    data, y, f, d, labels, add = setup(transfer)
    dev = f >= 0
    out = {e: np.zeros((3, len(y), 9)) for e in [6, 12, 24]}
    start = time.monotonic()
    for k in range(5):
        mask = dev & (f != k)
        x, t = augment(data[:, mask], labels[mask], add)
        for epoch, fn, _ in train(x, t, 9, cfg, None):
            for i in range(3):
                out[epoch][i, f == k] = fn(data[i, f == k]).cpu().numpy()
        print(rank, k, flush=True)
    trials = [
        dict(
            epoch=e,
            quality=objective(y[dev], d[dev], a[:, dev]),
            cut=float(np.quantile(margin(np.concatenate(a[:, dev])), 0.2)),
        )
        for e, a in out.items()
    ]
    best = max(trials, key=lambda t: t["quality"])
    atomic(
        f"p{rank}.json",
        dict(
            cfg=cfg,
            transfer=transfer,
            best=best,
            trials=trials,
            seconds=round(time.monotonic() - start, 2),
        ),
    )
    print("finished", rank, best, flush=True)


def final(ranks):
    runs = [json.loads(Path(f"p{k}.json").read_text()) for k in ranks]
    winner = max(runs, key=lambda t: t["best"]["quality"])
    atomic("pair-locked.json", winner)
    data, y, f, d, labels, add = setup(winner["transfer"])
    dev = f >= 0
    valid = (f == -1) & (y >= 0)
    x, t = augment(data[:, dev], labels[dev], add)
    cfg = winner["cfg"]
    e = winner["best"]["epoch"]
    scores = []
    for seed in [cfg["seed"], 2419]:
        for epoch, fn, save in train(
            x, t, 9, dict(cfg, seed=seed), f"pair-{seed}.safetensors", (e,)
        ):
            save()
            scores.append(np.stack([fn(v).cpu().numpy() for v in data]))
    z = np.mean(scores, axis=0)
    result = dict(
        winner=winner, trials=runs, truth=y[valid].tolist(), domain=d[valid].tolist(), views={}
    )
    for idx, v in enumerate(VIEWS):
        p = z[idx, valid].argmax(1)
        result["views"][v] = dict(pred=p.tolist(), metrics=score(y[valid], d[valid], p))
    zz = z[0, f == -2]
    result["campus"] = [
        dict(label=LABELS[i], margin=float(g), review=bool(g >= winner["best"]["cut"] and i != 8))
        for i, g in zip(zz.argmax(1), margin(zz))
    ]
    atomic("pair-result.json", result)
    print("done", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if sys.argv[1] == "test":
        final(range(8))
    else:
        worker(int(sys.argv[1]))
