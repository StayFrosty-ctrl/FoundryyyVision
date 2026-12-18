"""Second experiment. Calibrate on prior mall recordings. Test on disjoint recording pairs."""

from camera_eval import examples, dataset, fit, metrics, predict, digest
from pathlib import Path
from collections import Counter
import argparse, json, numpy as np

NEW = (
    "OneLeaveShop2",
    "OneLeaveShopReenter2",
    "OneShopOneWait1",
    "OneShopOneWait2",
    "OneStopMoveEnter1",
    "OneStopMoveNoEnter1",
)


def split(paths):
    result = {}
    for path in paths:
        if path.stem.endswith("cor"):
            source = "cor"
        elif path.stem.endswith("front"):
            source = "front"
        else:
            continue
        recording = path.stem.removesuffix(source)
        result.setdefault(recording, {})[source] = path
    if any(set(row) != {"cor", "front"} for row in result.values()):
        raise ValueError("Incomplete recording pair")
    return result


def train(trainset):
    # Same-camera calibration from observed detections. Downweight the class imbalance.
    # Choose regularization with both views of each recording removed together.
    trials = []
    for reg in (0.1, 1, 10, 100):
        y = []
        p = []
        for name in trainset:
            x, t = dataset([row for k, rows in trainset.items() if k != name for row in rows])
            if len(set(t)) < 2:
                continue
            m = fit(x, t, reg)
            for _, _, rows in trainset[name]:
                for f, label in rows:
                    y.append(label)
                    p.append(predict(m, f) >= 0)
        trials.append(dict(reg=reg, **metrics(np.asarray(y), np.asarray(p))))
    reg = max(trials, key=lambda r: r["macro_f1"])["reg"]
    return fit(*dataset([r for rows in trainset.values() for r in rows]), reg), trials


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("fresh", type=Path)
    args = p.parse_args()
    dev = split(sorted(args.source.glob("*.boxes")))
    test = split(sorted(args.fresh.glob("*.boxes")))
    if len(dev) != 8 or set(test) != set(NEW) or set(dev) & set(test):
        raise ValueError("Bad split")
    hashes = [
        digest(path.with_suffix(".mpg"))
        for rec in [dev, test]
        for pair in rec.values()
        for path in pair.values()
    ]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicated footage")

    def read(path):
        counts, items, _ = examples(path)
        return (path.stem, counts, items)

    model, trials = train({k: [read(p) for p in v.values()] for k, v in dev.items()})
    original = json.loads((args.source / "walking.json").read_text())
    report = dict(trials=trials)
    for view in ("cor", "front"):
        items = [read(row[view]) for row in test.values()]
        x, y = dataset(items)
        report[view] = dict(
            counts=sum((c for _, c, _ in items), Counter()),
            baseline=metrics(y, x[:, 0] >= 0.5),
            before=metrics(y, predict(original, x) >= 0),
            after=metrics(y, predict(model, x) >= 0),
            clips=[
                dict(
                    name=name,
                    eligible=c["eligible"],
                    scored=len(rows),
                    correct=sum(int((predict(model, x) >= 0) == t) for x, t in rows),
                )
                for name, c, rows in items
            ],
        )
    (args.source / "calibrated.json").write_text(json.dumps(model, allow_nan=False))
    (args.source / "adaptation.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
