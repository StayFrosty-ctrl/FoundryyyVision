"""Open-set ranking. Hold out each action, select ranker only on cross-fitted training folds."""

import json
from pathlib import Path
from scene_train import manifest, train, classify, flatten, LABELS
import numpy as np


def signals(x, y, a):
    m = train(x, y, 3, 0.3, 0)
    z = flatten(x, m["mean"], 3)
    q = flatten(a, m["mean"], 3)
    p = classify(m, a)[:, np.unique(y)]
    similarities = q @ z.T
    pos = y != 8
    ordered = np.sort(p, axis=1)
    other = similarities[:, ~pos].max(1)
    typical = similarities[:, pos].max(1)
    return np.stack(
        [
            -np.partition(similarities, -5, axis=1)[:, -5],
            -ordered[:, -1],
            ordered[:, -2] - ordered[:, -1],
            -other,
            typical - other,
            -p[:, -1],
            p[:, :-1].sum(1),
            p[:, :-1].max(1) - p[:, -1],
            -other - ordered[:, -1],
            -other + ordered[:, -2] - ordered[:, -1],
        ],
        axis=1,
    )


def cv(x, y, f, d):
    tally = np.zeros(10)
    for k in range(6):
        scores = np.zeros((len(y), 10))
        for fold in range(5):
            fit = (f != fold) & (y != k)
            scores[f == fold] = signals(x[fit], y[fit], x[f == fold])
        valid = d == "ut"
        idx = np.argsort(-scores[valid], axis=0)[: int(valid.sum() * 0.15)]
        tally += (y[valid][idx] == k).mean(0)
    return tally / 6


def run():
    y, f, d = manifest()
    x = np.load("clean.npy").astype(float)
    dev = f >= 0
    valid = (f == -1) & (y >= 0) & (d == "ut")
    trials = cv(x[dev], y[dev], f[dev], d[dev])
    best = int(trials.argmax())
    rows = []
    for k in range(6):
        mask = dev & (y != k)
        s = signals(x[mask], y[mask], x[valid])
        order = np.argsort(-s, axis=0)[: int(valid.sum() * 0.15)]
        held = y[valid] == k
        rows.append(
            dict(
                label=LABELS[k],
                examples=int(held.sum()),
                baseline=int(held[order[:, 0]].sum()),
                found=int(held[order[:, best]].sum()),
                reviewed=len(order),
                total=int(valid.sum()),
            )
        )
    Path("discovery.json").write_text(json.dumps(dict(dev=trials.tolist(), best=best, rows=rows)))


if __name__ == "__main__":
    run()
