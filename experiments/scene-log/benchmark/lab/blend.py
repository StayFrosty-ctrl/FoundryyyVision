"""Second, exploratory localization pass. Fit and select on recordings 1–10 only."""

from suppression import peaks
from timeline import load, match, truth, train, atomic
from pathlib import Path
import json
import sys
import torch
import numpy as np


def fit(rank):
    cfg = json.loads(Path(f"dev-{rank}.json").read_text())
    epoch = cfg["best"]["epoch"]
    params = cfg["config"]
    x, y, g, t = load(params, range(21))
    z = np.zeros((len(g), 7))
    for fold in range(6):
        check = ((g == 0) | (g > 10)) if fold == 5 else (g % 5 == fold) & (g <= 10) & (g > 0)
        dev = (~check) & (g > 0) & (g <= 10) & (y.cpu().numpy() >= 0)
        for _, fn, save in train(
            x[:, dev], y[dev], 7, params, f"blend-{rank}.safetensors", [epoch]
        ):
            z[check] = torch.stack([fn(b[check]) for b in x]).mean(0).cpu().numpy()
            if fold == 5:
                save()
    np.savez(f"blend-{rank}.npz", z=z, g=g, t=t)


def evaluate():
    gt = truth()
    a = [np.load(f"blend-{i}.npz") for i in range(8)]
    g, t = a[0]["g"], a[0]["t"]
    z = np.stack([b["z"] for b in a])

    def test(idx, models, cut, spacing, independent):
        p = peaks(z[models].mean(0)[idx], g[idx], t[idx], cut, spacing, independent)
        typed, activity = [match(p, gt, np.unique(g[idx]), flag) for flag in (True, False)]
        return dict(typed=typed, activity=activity, quality=(typed["f1"] + activity["f1"]) / 2), p

    trials = []
    for models in [list(range(8)), list(range(4)), list(range(4, 8)), [1, 3, 5, 7]]:
        for cut in [0.18, 0.22, 0.26, 0.3, 0.34, 0.38, 0.42, 0.46, 0.5, 0.55, 0.6, 0.65, 0.7]:
            for spacing in [2, 3, 4, 5]:
                for sep in [True, False]:
                    cfg = dict(models=models, cut=cut, spacing=spacing, independent=sep)
                    scores, _ = test((g > 0) & (g <= 10), **cfg)
                    trials.append(dict(config=cfg, **scores))
    best = max(trials, key=lambda r: r["quality"])
    atomic("blend-locked.json", best)
    cfg = best["config"]
    metrics, p = test(g > 10, **cfg)
    campus = peaks(
        z[cfg["models"]].mean(0)[g == 0],
        g[g == 0],
        t[g == 0],
        cfg["cut"],
        cfg["spacing"],
        cfg["independent"],
    )
    atomic(
        "blend-result.json",
        dict(winner=best, count=len(trials), test=metrics, alerts=p, campus=campus),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if sys.argv[1] == "test":
        evaluate()
    else:
        fit(int(sys.argv[1]))
