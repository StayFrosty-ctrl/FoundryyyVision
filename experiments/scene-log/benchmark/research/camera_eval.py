"""Group by site. Train only on lobby observations. Evaluate both mall views separately."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proposals import propose
from walking import features, predict
from camera_scan import digest


def labels(path):
    frames = {}
    for f in ET.parse(path).getroot().findall("frame"):
        row = {}
        for obj in f.findall("objectlist/object"):
            x, y, w, h = [float(obj.find("box").get(k)) for k in ("xc", "yc", "w", "h")]
            if h < 24 or w < 6:
                continue
            state = obj.findtext("hypothesislist/hypothesis/movement")
            if state not in ("walking", "inactive"):
                continue
            row[int(obj.get("id"))] = (
                (x - w / 2, y - h / 2, x + w / 2, y + h / 2),
                state == "walking",
            )
        frames[int(f.get("number"))] = row
    return frames


def overlap(a, b):
    x, y, u, v = a
    p, q, r, s = b
    area = max(0, min(u, r) - max(x, p)) * max(0, min(v, s) - max(y, q))
    return area / ((u - x) * (v - y) + (r - p) * (s - q) - area)


def match(truth, boxes):
    # One prediction per annotated person and vice versa.
    options = sorted(
        (
            (overlap(b[0], np.asarray(box) * [384, 288, 384, 288]), i, j)
            for i, b in truth.items()
            for j, box in boxes.items()
        ),
        reverse=True,
    )
    links = {}
    for iou, i, j in options:
        if iou < 0.5:
            break
        if i not in links and j not in links.values():
            links[i] = j
    return links


def tracks(data):
    frames = [(i / 25, [b + [None] for b in boxes]) for i, boxes in data["frames"]]
    playback = []
    propose(dict(frames=frames, width=384, height=288), playback, cadence=0.2, dense=True)
    return [{b[0]: b[1:5] for b in boxes} for _, boxes in playback]


def examples(path):
    data = json.loads(path.read_text())
    if data["sha"] != digest(path.with_suffix(".mpg")):
        raise ValueError("Different source")
    boxes = tracks(data)
    gt = labels(path.with_suffix(".xml"))
    if abs(max(gt) + 1 - data["n"]) > 5:
        raise ValueError(f"Misaligned frames {path}")
    truth = [gt.get(i, {}) for i, _ in data["frames"]]
    linked = [match(row, b) for row, b in zip(truth, boxes, strict=True)]
    totals = Counter(people=sum(map(len, truth)), matched=sum(map(len, linked)), frames=len(truth))
    for a, b in zip(linked, linked[1:]):
        for j in a.keys() & b.keys():
            totals["adjacent"] += 1
            totals["switches"] += int(a[j] != b[j])
    output = []
    annotated = []
    for i in range(5, len(boxes) - 5, 5):
        for j, (_, y) in truth[i].items():
            idx = range(i - 5, i + 6)
            if sum(j in truth[k] and truth[k][j][1] == y for k in idx) < 9:
                continue
            totals["eligible"] += 1
            gt_track = [
                np.array(truth[k][j][0]) / [384, 288, 384, 288] if j in truth[k] else None
                for k in idx
            ]
            full = features(gt_track, 4 / 3)
            if full is not None:
                annotated.append((full, int(y)))
            t = linked[i].get(j)
            if t is None:
                continue
            x = features([boxes[k].get(t) for k in idx], 4 / 3)
            if x is None:
                continue
            output.append((x, int(y)))
    return totals, output, annotated


def fit(x, y, reg):
    if set(y) != {0, 1}:
        raise ValueError("Need walking and inactive examples")
    center = np.log1p(x).mean(0)
    scale = np.maximum(np.log1p(x).std(0), 1e-5)
    z = np.column_stack([np.clip((np.log1p(x) - center) / scale, -4, 4), np.ones(len(x))])
    w = np.zeros(z.shape[1])
    penalty = np.diag([reg] * (z.shape[1] - 1) + [0])
    weights = len(y) / (2 * np.bincount(y)[y])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        g = z.T @ (weights * (p - y)) + penalty @ w
        h = z.T @ ((weights * p * (1 - p))[:, None] * z) + penalty
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return dict(
        center=center.tolist(), scale=scale.tolist(), weight=w[:-1].tolist(), intercept=float(w[-1])
    )


def metrics(y, p):
    cm = np.zeros((2, 2), int)
    np.add.at(cm, (y, p.astype(int)), 1)
    f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
    return dict(
        n=len(y), correct=int(cm.trace()), macro_f1=round(float(f1.mean()), 4), matrix=cm.tolist()
    )


def dataset(items):
    return tuple(map(np.asarray, zip(*(example for _, _, rows in items for example in rows))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    files = sorted(args.folder.glob("*.boxes"))
    groups = {"lobby": [], "corridor": [], "front": []}
    annotated_groups = {k: [] for k in groups}
    for p in files:
        name = p.stem
        group = (
            "front" if name.endswith("front") else "corridor" if name.endswith("cor") else "lobby"
        )
        counts, observed, annotated = examples(p)
        groups[group].append((name, counts, observed))
        annotated_groups[group].append((name, counts, annotated))
    if [len(rows) for rows in groups.values()] != [15, 8, 8]:
        raise ValueError("Incomplete camera split")
    dev = annotated_groups["lobby"]
    trials = []
    for reg in (0.1, 1, 10, 100):
        truth = []
        outputs = []
        for i, (_, _, rows) in enumerate(dev):
            if not rows:
                continue
            model = fit(*dataset(dev[:i] + dev[i + 1 :]), reg)
            for x, y in rows:
                truth.append(y)
                outputs.append(predict(model, x) >= 0)
        trials.append(dict(reg=reg, **metrics(np.asarray(truth), np.asarray(outputs))))
    reg = max(trials, key=lambda r: r["macro_f1"])["reg"]
    model = fit(*dataset(dev), reg)
    report = dict(trials=trials, reg=reg, cameras={})
    for group, items in groups.items():
        x, y = dataset(items)
        ax, ay = dataset(annotated_groups[group])
        total = sum((c for _, c, _ in items), Counter())
        # A simple geometric comparator: net displacement >= 0.5 person heights in 2 s.
        per_file = []
        for name, c, rows in items:
            if not rows:
                per_file.append(dict(file=name, counts=c))
                continue
            fx, fy = map(np.array, zip(*rows))
            per_file.append(
                dict(
                    file=name,
                    counts=c,
                    baseline=metrics(fy, fx[:, 0] >= 0.5),
                    candidate=metrics(fy, predict(model, fx) >= 0),
                )
            )
        report["cameras"][group] = dict(
            counts=total,
            annotated=dict(
                baseline=metrics(ay, ax[:, 0] >= 0.5),
                candidate=metrics(ay, predict(model, ax) >= 0),
            ),
            baseline=metrics(y, x[:, 0] >= 0.5),
            candidate=metrics(y, predict(model, x) >= 0),
            clips=per_file,
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "walking.json").write_text(json.dumps(model, allow_nan=False))
    (args.out / "camera.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
