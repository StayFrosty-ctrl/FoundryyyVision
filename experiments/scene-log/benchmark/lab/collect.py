"""Summarize only fully written answers. Keep unverified captions separate."""

from pathlib import Path
import numpy as np
import json
import glob
import collections
from scene_train import LABELS, score, manifest
from interaction_probe import metrics, UT


def read(f):
    return json.loads(Path(f).read_text())


def label(f):
    s = read(f)["text"].strip().lower().strip(".")
    return LABELS.index(s) if s in LABELS else 8


def collect():
    y, f, d = manifest()
    test = (f == -1) & (y >= 0)
    rows = read("contact-windows.json")
    a = np.array([label(f"close-{i:04d}.json") for i in range(len(y))])
    views = dict(square=a)
    angles = []
    for k in range(5):
        if len(glob.glob(f"angle-{k}-*.json")) != len(rows):
            continue
        b = np.array([label(f"angle-{k}-{i:04d}.json") for i in range(len(rows))])
        angles.append(b)
        views[f"crop{k}"] = b
    if len(angles) >= 3:
        votes = np.stack(angles)
        views["majority"] = np.array(
            [
                i if n > len(angles) // 2 else 8
                for i, n in (collections.Counter(v).most_common(1)[0] for v in votes.T)
            ]
        )
    q = dict(
        labels=list(LABELS),
        campus_times=[v["t"] for v in rows if v["video"] == "campus"],
        views={},
        zero={},
    )
    for name, b in views.items():
        mask = test[: len(b)]
        pred = b[mask]
        metric = (
            score(y[: len(b)][mask], d[: len(b)][mask], pred)
            if len(b) == len(y)
            else dict(ut=metrics(y[: len(b)][mask], pred, UT))
        )
        q["views"][name] = dict(
            pred=pred.tolist(), metrics=metric, campus=b[f[: len(b)] == -2].tolist()
        )
    for name in ["hmdb", "ucf"]:
        samples = read(name + ".json")
        labels = sorted(set(r["label"] for r in samples))
        pairs = []
        for p in sorted(glob.glob("zero-" + name + "-*.json")):
            obj = read(p)
            i = obj["index"]
            actual = samples[i]
            assert actual["split"] == "test"
            answer = obj["text"].strip().strip(".")
            pairs.append(
                (i, labels.index(actual["label"]), labels.index(answer) if answer in labels else -1)
            )
        q["zero"][name] = dict(
            n=len(pairs),
            correct=sum(i == j for _, i, j in pairs),
            invalid=sum(j < 0 for _, _, j in pairs),
            pairs=pairs,
        )
    Path("qwen-result.json").write_text(json.dumps(q))
    caps = [read(f) for f in sorted(glob.glob("caption-*.json"))]
    Path("witness-result.json").write_text(json.dumps(caps))
    print(
        len(caps),
        len(angles),
        [
            (name, s["metrics"]["ut"]["correct"], s["campus"][18:20])
            for name, s in q["views"].items()
        ],
        [(k, r["n"], r["correct"]) for k, r in q["zero"].items()],
    )


if __name__ == "__main__":
    collect()
