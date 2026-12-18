"""Fit a nine-way video probe with a training-only reject threshold. Private weights."""

import hashlib
import json
from pathlib import Path
import numpy as np

LABELS = ("handshake", "hug", "kick", "point", "punch", "push", "high five", "kiss", "other")
TV = {"handShake": 0, "hug": 1, "highFive": 6, "kiss": 7, "negative": 8}
UT = (0, 1, 2, 3, 4, 5)


def proposal_hash(sample):
    windows = [[r[k] for k in ("t", "x", "y", "scale")] for r in sample["candidates"]]
    data = json.dumps([sample["video_sha256"], windows], separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def manifest(order):
    meta = {}
    for folder in Path("ut/data").glob("set*"):
        for line in (folder / "metadata.jsonl").read_text().splitlines():
            row = json.loads(line)
            meta[str(folder / row["file_name"])] = row
    rows = []
    if len(order) != 420 or len({r["sha"] for r in order}) != 420:
        raise ValueError("Check clip hashes")
    for r in order:
        p = r["path"]
        if p in meta:
            row = meta[p]
            s = row["sequence"]
            rows.append((row["class_id"], s <= 10, (s - 1) % 5, False))
        else:
            k, i = Path(p).stem.split("_")
            i = int(i)
            rows.append((TV[k], i <= (60 if k == "negative" else 30), (i - 1) % 5, True))
    y, dev, fold, tv = map(np.array, zip(*rows))
    if (sum(dev), sum(dev & tv), sum(~dev & tv)) != (240, 180, 120):
        raise ValueError("Incorrect partition")
    return y, dev, fold, tv


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def transform(x, mean):
    return normalize(x - mean).reshape(len(x), -1) / np.sqrt(x.shape[1])


def fit(x, y, reg):
    mean = x.mean(axis=0)
    z = transform(x, mean)
    # A separate one-hot linear score per class. Center the targets for the intercept.
    target = np.eye(len(LABELS))[y]
    bias = target.mean(0)
    w = z.T @ np.linalg.solve(z @ z.T + reg * np.eye(len(x)), target - bias)
    return dict(mean=mean, weights=w, bias=bias)


def predict(model, x):
    return transform(x, model["mean"]) @ model["weights"] + model["bias"]


def metrics(y, pred, labels):
    cm = np.zeros((9, 9), int)
    np.add.at(cm, (y, pred), 1)
    f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
    return dict(
        n=int(len(y)),
        correct=int(cm.trace()),
        macro_f1=round(float(f1[list(labels)].mean()), 5),
        handshake_tp=int(cm[0, 0]),
        handshake_fp=int(cm[1:, 0].sum()),
        handshake_fn=int(cm[0, 1:].sum()),
        matrix=cm.tolist(),
    )


def margin(scores):
    top = np.sort(scores, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def evaluate(y, tv, scores, cutoff):
    pred = scores.argmax(1)
    keep = margin(scores) >= cutoff
    result = {}
    for name, mask, labels in [("ut", ~tv, UT), ("tv", tv, tuple(TV.values()))]:
        result[name] = metrics(y[mask], pred[mask], labels)
        selected = mask & keep
        result[name]["accepted"] = int(sum(selected))
        result[name]["accepted_correct"] = int(sum((pred == y) & selected))
    return result


def choose(features, y, tv, fold):
    best = None
    trials = []
    for name, x in features.items():
        for blocks in (1, 3):
            for reg in (0.03, 0.3, 3):
                z = x[:, :blocks]
                scores = np.zeros((len(y), len(LABELS)))
                for held in range(5):
                    train = fold != held
                    scores[~train] = predict(fit(z[train], y[train], reg), z[~train])
                # Reserve the most ambiguous fifth for manual review. Margins are not probabilities.
                cutoff = float(np.quantile(margin(scores), 0.2))
                report = evaluate(y, tv, scores, cutoff)
                quality = sum(r["macro_f1"] for r in report.values()) / 2
                trial = dict(
                    encoder=name,
                    blocks=blocks,
                    reg=reg,
                    cutoff=cutoff,
                    quality=quality,
                    tv_f1=report["tv"]["macro_f1"],
                    ut_f1=report["ut"]["macro_f1"],
                )
                trials.append(trial)
                if best is None or quality > best["quality"]:
                    best = trial
    return best, trials


def main():
    order = json.loads(Path("order.json").read_text())
    y, dev, fold, tv = manifest(order)
    features = {name: np.load(name + ".npy").astype(np.float64) for name in ("vmae", "kin", "jepa")}
    features["kin+jepa"] = np.concatenate([normalize(features[k]) for k in ("kin", "jepa")], axis=2)
    features["all"] = np.concatenate(
        [normalize(features[k]) for k in ("kin", "jepa", "vmae")], axis=2
    )
    winner, trials = choose(
        {n: x[: len(dev)][dev] for n, x in features.items()}, y[dev], tv[dev], fold[dev]
    )
    print("selected", winner, flush=True)
    result = dict(labels=LABELS, selected=winner, trials=trials)
    # Freeze the choice before opening the holdout. Compare against a nine-class baseline.
    for name, cfg in [("baseline", trials[1]), ("candidate", winner)]:
        data = features[cfg["encoder"]][:, : cfg["blocks"]]
        x = data[: len(dev)]
        model = fit(x[dev], y[dev], cfg["reg"])
        scores = predict(model, x[~dev])
        result[name] = evaluate(y[~dev], tv[~dev], scores, cfg["cutoff"])
        result[name]["predictions"] = scores.argmax(1).tolist()
        result[name]["accepted"] = (margin(scores) >= cfg["cutoff"]).tolist()
        windows = predict(model, data[len(dev) :])
        result[name]["campus"] = [
            dict(choice=LABELS[int(p)], review=bool(m < cfg["cutoff"]))
            for p, m in zip(windows.argmax(1), margin(windows), strict=True)
        ]
        if name == "candidate":
            np.savez(
                "interaction.npz",
                **model,
                encoder=cfg["encoder"],
                blocks=cfg["blocks"],
                cutoff=cfg["cutoff"],
            )
    result["test"] = [
        dict(sha=r["sha"], truth=int(y[i]), domain="tv" if tv[i] else "ut")
        for i, r in enumerate(order)
        if not dev[i]
    ]
    result["proposal_sha256"] = proposal_hash(json.loads(Path("campus.json").read_text()))
    result["head_sha256"] = hashlib.sha256(Path("interaction.npz").read_bytes()).hexdigest()
    Path("probe.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
