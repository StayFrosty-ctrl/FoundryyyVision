"""Rank pair windows by motion features and Qwen. Evaluate with one match per annotated event."""

import json
from pathlib import Path

import numpy as np

labels = {}
for f in Path("ut/data").glob("set*/metadata.jsonl"):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r["action"] == "shake_hands":
            labels["seq" + str(r["sequence"])] = r


def matches(e):
    if e["video"] not in labels:
        return False
    r = labels[e["video"]]
    x, y, a, b = r["source_bbox"]
    return (
        r["source_start_frame"] <= e["t"] * r["fps"] <= r["source_end_frame"]
        and x <= e["x"] * 720 <= a
        and y <= e["y"] * 480 <= b
    )


rows = json.loads(Path("pair_rows.json").read_text())
answers = {}
for name in ("qwen.crops", "normaljudge.log"):
    if not Path(name).exists():
        continue
    for line in Path(name).read_text().splitlines():
        if line.startswith('{"video"'):
            e = json.loads(line)
            answers[e["video"], e["t"], e["x"]] = e["answers"][0]
q = np.array([answers[r["video"], r["t"], r["x"]] == "handshake" for r in rows])
y = np.array([matches(r) for r in rows])
group = np.array([int(r["video"][3:]) if r["video"].startswith("seq") else -1 for r in rows])
dev = (group >= 1) & (group <= 10)
test = group > 10
vec = np.load("pair_vectors.npy").astype(np.float64).mean(1)


def rank(config, fit, save=False):
    channels, reg = config
    x = vec[:, channels].reshape(len(rows), -1)
    mu = x[fit].mean(0)
    x = x - mu
    x /= np.maximum(1e-10, np.linalg.norm(x, axis=1, keepdims=True))
    sample = x[fit]
    target = y[fit].astype(float)
    weight = np.where(target > 0, 0.5 / target.mean(), 0.5 / (1 - target.mean()))
    kernel = sample @ sample.T
    alpha = np.linalg.solve(kernel + np.diag(reg / weight), target - 0.5)
    w = sample.T @ alpha
    if save:
        np.savez("pair_head.npz", mean=mu, weights=w, channels=channels)
    return 0.5 + x @ w


def score(mask, selected):
    seen = set(group[mask & selected & y])
    total = int((selected & mask).sum())
    return dict(found=len(seen), flags=total, f1=round(2 * len(seen) / (10 + total), 4))


if __name__ == "__main__":
    trials = []
    for channels in [[0], [1], [2], [3], [0, 1], [1, 2], [0, 1, 2, 3]]:
        for reg in [0.03, 0.3, 3.0]:
            out = np.zeros(len(rows))
            for n in range(1, 11):
                out[group == n] = rank((channels, reg), dev & (group != n))[group == n]
            for cutoff in [0.25, 0.35, 0.45, 0.55]:
                for mode in ["solo", "agreement"]:
                    choice = (out >= cutoff) & (q if mode == "agreement" else True)
                    trials.append(dict(config=[channels, reg, cutoff, mode], **score(dev, choice)))
    best = max(trials, key=lambda t: (t["f1"], t["found"]))
    channels, reg, threshold, mode = best["config"]
    out = rank((channels, reg), dev, True)
    choice = (out >= threshold) & (q if mode == "agreement" else True)
    result = dict(
        trials=len(trials),
        development=best,
        baseline_dev=score(dev, q),
        baseline_test=score(test, q),
        evaluation=score(test, choice),
        campus=[r["t"] for i, r in enumerate(rows) if choice[i] and r["video"] == "sample"],
        extra=[
            (r["video"], r["t"]) for i, r in enumerate(rows) if choice[i] and r["video"].isnumeric()
        ],
    )
    print(json.dumps(result))
    Path("fusion.json").write_text(json.dumps(result))
