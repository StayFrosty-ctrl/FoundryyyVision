"""Grouped multi-action training. No campus or evaluation feature used for fitting."""

from pathlib import Path
import json
import hashlib
import numpy as np
from interaction_probe import LABELS, TV, metrics, predict, margin

VIEWS = ("clean", "small", "partial", "screen", "challenge")


def manifest():
    import xlrd

    if (
        hashlib.sha256(Path("ut.xls").read_bytes()).hexdigest()
        != "d773ea06ae414defb57e514385aae35b448e9d263799f5daafc35ec01395eae7"
    ):
        raise ValueError("Workbook changed")
    truth = {}
    for sheet in xlrd.open_workbook("ut.xls").sheets():
        for i in range(2, sheet.nrows):
            name, k, t, u, x, y, a, b, _ = sheet.row_values(i)[-9:]
            if k in range(6):
                truth.setdefault(name, []).append(
                    (int(k), t / 30, u / 30, x / 720, y / 480, a / 720, b / 480)
                )
    labels = []
    fold = []
    domains = []
    proposals = json.loads(Path("contact-windows.json").read_text())
    for r in proposals:
        name = r["video"]
        if name == "campus":
            labels.append(-1)
            fold.append(-2)
            domains.append("campus")
            continue
        seq = int(name[3:])
        hits = {
            k
            for k, t, u, x, y, a, b in truth[name]
            if t <= r["t"] <= u and x <= r["x"] <= a and y <= r["y"] <= b
        }
        labels.append(-1 if len(hits) > 1 else next(iter(hits), 8))
        fold.append((seq - 1) % 5 if seq <= 10 else -1)
        domains.append("ut")
    for stem in json.loads(Path("tv-order.json").read_text()):
        k, n = stem.split("_")
        labels.append(TV[k])
        fold.append((int(n) - 1) % 5 if int(n) <= (60 if k == "negative" else 30) else -1)
        domains.append("tv")
    y, f, d = map(np.array, (labels, fold, domains))
    if len(y) != 544 or (f >= 0).sum() != 289 or np.any(y[f >= 0] < 0):
        raise ValueError("Invalid partition")
    return y, f, d


def flatten(x, mean, blocks):
    z = x[:, :blocks] - mean
    return (z / np.maximum(1e-8, np.linalg.norm(z, axis=-1, keepdims=True))).reshape(
        len(z), -1
    ) / np.sqrt(blocks)


def train(x, y, blocks, reg, balance):
    mean = x[:, :blocks].mean(0)
    z = flatten(x, mean, blocks)
    weights = (len(y) / (9 * np.maximum(1, np.bincount(y)[y]))) ** balance
    target = np.eye(9)[y]
    bias = np.average(target, axis=0, weights=weights)
    w = z.T @ np.linalg.solve(z @ z.T + np.diag(reg / weights), target - bias)
    return dict(mean=mean, weights=w, bias=bias, blocks=blocks)


def classify(m, x):
    return flatten(x, m["mean"], int(m["blocks"])) @ m["weights"] + m["bias"]


def score(y, d, p):
    return {
        k: metrics(y[d == k], p[d == k], lbl)
        for k, lbl in [("ut", [0, 1, 2, 3, 4, 5, 8]), ("tv", list(TV.values()))]
    }


def objective(y, d, logits):
    values = []
    for z in logits:
        values.extend(m["macro_f1"] for m in score(y, d, z.argmax(1)).values())
    return float(np.mean(values))


def select(data, y, f, d):
    trials = []
    for n in [1, 2, 3]:
        for blocks in [1, 3]:
            for reg in [0.03, 0.3]:
                for balance in [0, 1]:
                    cfg = dict(blocks=blocks, reg=reg, balance=balance)
                    out = np.zeros((3, len(y), 9))
                    for k in range(5):
                        mask = f != k
                        model = train(np.concatenate(data[:n, mask]), np.tile(y[mask], n), **cfg)
                        for i in range(3):
                            out[i, ~mask] = classify(model, data[i, ~mask])
                    trials.append(
                        dict(
                            views=n,
                            **cfg,
                            quality=objective(y, d, out),
                            clean=objective(y, d, out[:1]),
                            cut=float(np.quantile(margin(np.concatenate(out)), 0.2)),
                        )
                    )
        print("completed round", n, max(t["quality"] for t in trials), flush=True)
    best = max(trials, key=lambda t: t["quality"])
    n = best["views"]
    model = train(
        np.concatenate(data[:n]), np.tile(y, n), best["blocks"], best["reg"], best["balance"]
    )
    return trials, best, model


def novelty(ref, x):
    # Distance to the fifth nearest training example after centering and normalization.
    mean = ref.mean(0)
    z = flatten(x, mean, 3)
    return np.partition(1 - z @ flatten(ref, mean, 3).T, 4, axis=1)[:, 4]


def withheld(dev, y, x, test):
    rows = []
    for k in range(6):
        ref = dev[y != k]
        s = novelty(ref, x)
        budget = max(1, int(len(s) * 0.15))
        held = test == k
        picks = s.argsort()[::-1][:budget]
        rows.append(
            dict(
                label=LABELS[k],
                examples=int(held.sum()),
                found=int(held[picks].sum()),
                reviewed=budget,
                total=len(test),
            )
        )
    return rows


def main():
    y, f, d = manifest()
    dev = f >= 0
    data = np.stack([np.load(k + ".npy").astype(float) for k in VIEWS])
    if data.shape != (5, len(y), 3, 768) or not np.isfinite(data).all():
        raise ValueError("Missing input")
    trials, best, m = select(data[:3, dev], y[dev], f[dev], d[dev])
    np.savez("scene.npz", **m, cut=best["cut"])
    Path("selection.json").write_text(json.dumps(dict(trials=trials, best=best)))
    print("locked", best, flush=True)
    with np.load("interaction.npz", allow_pickle=False) as pack:
        old = dict(pack)
    valid = (f == -1) & (y >= 0)
    ut = valid & (d == "ut")
    r = dict(
        best=best,
        trials=trials,
        labels=LABELS,
        ambiguous=int(sum((f == -1) & (y < 0))),
        views={},
        predictions={},
        test_truth=y[valid].tolist(),
        domain=d[valid].tolist(),
        withheld=withheld(data[0, dev], y[dev], data[0, ut], y[ut]),
    )
    for name, x in zip(VIEWS, data, strict=True):
        r["views"][name] = {}
        r["predictions"][name] = {}
        for key, logits in [("previous", predict(old, x[valid])), ("new", classify(m, x[valid]))]:
            p = logits.argmax(1)
            r["views"][name][key] = score(y[valid], d[valid], p)
            r["predictions"][name][key] = p.tolist()
    campus = classify(m, data[0, f == -2])
    r["campus"] = [
        dict(label=LABELS[i], margin=float(g), review=bool(g >= best["cut"] and i != 8))
        for i, g in zip(campus.argmax(1), margin(campus))
    ]
    Path("scene-results.json").write_text(json.dumps(r, allow_nan=False))


if __name__ == "__main__":
    main()
