"""Measure robustness and test an augmentation change. Select on development folds only."""

import json
from pathlib import Path
import numpy as np
from interaction_probe import manifest, fit, predict, margin, evaluate, LABELS


def score(x, y, fold, reg, augmented):
    out = np.empty((len(y), 9))
    for i in range(5):
        train = fold != i
        z = x[:, train] if augmented else x[:1, train]
        m = fit(np.concatenate(z), np.tile(y[train], len(z)), reg)
        out[~train] = predict(m, x[0, ~train])
    return out


def run():
    y, dev, fold, tv = manifest(json.loads(Path("order.json").read_text()))
    cfg = json.loads(Path("probe.json").read_text())["selected"]
    if (cfg["encoder"], cfg["blocks"]) != ("kin", 3):
        raise ValueError("Expected three-block Kinetics probe")
    matrix = np.stack([np.load(n + ".npy").astype(float) for n in ("kin", "degraded", "tighter")])
    clips = matrix[:, : len(y)]
    report = {}
    for name, augmented in [("reference", False), ("augmented", True)]:
        oof = score(clips[:, dev], y[dev], fold[dev], cfg["reg"], augmented)
        cutoff = float(np.quantile(margin(oof), 0.2))
        d = evaluate(y[dev], tv[dev], oof, cutoff)
        report[name] = dict(cutoff=cutoff, dev={s: r["macro_f1"] for s, r in d.items()})
    report["selected"] = max(report, key=lambda k: sum(report[k]["dev"].values()))
    for name, augmented in [("reference", False), ("augmented", True)]:
        xx = clips[:, dev] if augmented else clips[:1, dev]
        model = fit(np.concatenate(xx), np.tile(y[dev], len(xx)), cfg["reg"])
        cutoff = report[name]["cutoff"]
        for i, key in enumerate(("original", "degraded", "tighter")):
            scores = predict(model, clips[i, ~dev])
            data = evaluate(y[~dev], tv[~dev], scores, cutoff)
            for entry in data.values():
                del entry["matrix"]
            report[name][key] = data
        windows = predict(model, matrix[0, len(y) :])
        report[name]["campus"] = [
            dict(choice=LABELS[int(p)], review=bool(m < cutoff))
            for p, m in zip(windows.argmax(1), margin(windows), strict=True)
        ]
        if augmented:
            np.savez("augmented.npz", **model, encoder="kin", blocks=3, cutoff=cutoff)
    Path("ablation.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
