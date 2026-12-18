"""Compare temporal representations by leaving each development recording out.
Set 2 is read for final scoring only after selecting on set 1.
"""

import json

import numpy as np
from ut_vectors import rows

vectors = np.load("vectors.npy").astype(np.float64)
y = np.array([r[1] for r in rows])
seq = np.array([r[2] for r in rows])
dev = seq <= 10
test = ~dev
assert not set(seq[dev]) & set(seq[test])


def predict(config, train, evaluate, save=False):
    channels, views, reg = config
    x = np.concatenate([vectors[:, :views, 768 * c : 768 * (c + 1)] for c in channels], axis=2)
    x = x.mean(axis=1)
    mean = x[train].mean(0)
    x -= mean
    x /= np.maximum(1.0e-12, np.linalg.norm(x, axis=1, keepdims=True))
    k = x[train] @ x[train].T
    w = x[train].T @ np.linalg.solve(k + reg * np.eye(len(k)), np.eye(6)[y[train]])
    if save:
        np.savez("research_head.npz", mean=mean, weights=w, channels=channels, views=views)
    return (x[evaluate] @ w).argmax(1)


def summary(pred, truth):
    matrix = np.zeros((6, 6), int)
    np.add.at(matrix, (truth, pred), 1)
    f1 = 2 * np.diag(matrix) / np.maximum(1, matrix.sum(0) + matrix.sum(1))
    return dict(
        correct=int(np.trace(matrix)),
        count=len(truth),
        macro_f1=round(float(f1.mean()), 4),
        handshake_f1=round(float(f1[0]), 4),
        confusion=matrix.tolist(),
    )


experiments = []
for channels in [[0], [0, 1], [1], [0, 1, 2], [1, 2], [0, 1, 2, 3], [1, 3]]:
    for views in [1, 2, 4, 8]:
        for reg in [0.01, 0.1, 1.0, 10.0]:
            cfg = channels, views, reg
            pred = np.full(len(y), -1)
            for held in sorted(set(seq[dev])):
                evaluate = seq == held
                pred[evaluate] = predict(cfg, dev & ~evaluate, evaluate)
            experiments.append(dict(config=cfg, **summary(pred[dev], y[dev])))
best = max(experiments, key=lambda e: e["macro_f1"])
result = dict(trials=len(experiments), initial=experiments[0], selected=best)
for name in ["initial", "selected"]:
    cfg = result[name]["config"]
    result[name + "_test"] = summary(predict(cfg, dev, test, name == "selected"), y[test])
print(json.dumps(result))
