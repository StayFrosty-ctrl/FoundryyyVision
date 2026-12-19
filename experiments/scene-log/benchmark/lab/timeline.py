"""Video-level folds for dense temporal localization, including background and repeat alerts."""

from matching import match
from pathlib import Path
import sys
import json
import xlrd
import torch
import numpy as np
from models import atomic, train
from scene_train import LABELS
from corpus import digest


def truth():
    if digest("ut.xls") != "d773ea06ae414defb57e514385aae35b448e9d263799f5daafc35ec01395eae7":
        raise ValueError("wrong labels")
    events = {}
    for sheet in xlrd.open_workbook("ut.xls").sheets():
        for i in range(2, sheet.nrows):
            name, k, t, u, *_ = sheet.row_values(i)[-9:]
            if k in range(6):
                events.setdefault(int(name[3:]), []).append((int(k), t / 30, u / 30))
    return events


def read(kind, k):
    name = "seq" + str(k) if k else "campus"
    f = Path(f"dense-{kind}-{name}.npz")
    if not f.exists():
        raise FileNotFoundError("Missing input. Run the preceding wave first.")
    with np.load(f) as d:
        return d["x"], d["t"]


def load(cfg, ids):
    xs = []
    ys = []
    groups = []
    times = []
    events = truth()
    for k in ids:
        a, t = read(cfg["encoder"], k)
        if cfg["tile"]:
            a = np.concatenate([a[:, :, 0], a[:, :, 1:, : a.shape[-2] // 2].max(2)], 2)
        else:
            a = a[:, :, 0]
        if cfg["duration"] != 3:
            a = a[cfg["duration"] : cfg["duration"] + 1]
        xs.append(a)
        times.extend(t)
        groups.extend([k] * len(t))
        for v in t:
            hits = [i for i, start, end in events.get(k, []) if start <= v <= end]
            ys.append(hits[0] if len(hits) == 1 else -1 if hits else 6)
    return (
        torch.tensor(np.concatenate(xs, 1), device="cuda").float(),
        torch.tensor(ys, device="cuda"),
        np.array(groups),
        np.array(times),
    )


def proposals(p, g, t, threshold):
    found = []
    for k in np.unique(g):
        picked = []
        for j in np.argsort(-p[:, :6].max(1)):
            if g[j] != k:
                continue
            i = int(p[j, :6].argmax())
            if p[j, i] < threshold:
                break
            if any(abs(t[j] - u) < 3 for u in picked):
                continue
            picked.append(t[j])
            found.append([int(k), i, float(t[j]), round(float(p[j, i]), 5)])
    return found


def run(rank, final=False):
    if final:
        runs = [json.load(open(f"dev-{r}.json")) for r in range(8)]
        winner = max(runs, key=lambda r: r["best"]["quality"])
        atomic("dense-locked.json", winner)
        cfg = winner["config"]
    else:
        cfg = dict(
            encoder="kin" if rank < 4 else "jepa",
            tile=rank % 2 == 1,
            duration=3 if rank % 4 >= 2 else 1,
            width=128,
            attention=True,
            batch=128,
            lr=0.001,
            balance=0.6,
            seed=927 + rank,
        )
    x, y, g, t = load(cfg, range(21) if final else range(1, 11))
    cfg["channels"] = x.shape[2]
    gt = truth()
    epochs = [winner["best"]["epoch"]] if final else [4, 8, 12, 20]
    outputs = {e: np.zeros((len(t), 7)) for e in epochs}
    for fold in range(1 if final else 5):
        test = ((g > 10) | (g == 0)) if final else (g % 5 == fold)
        dev = (~test) & (y.cpu().numpy() >= 0)
        for e, fn, save in train(x[:, dev], y[dev], 7, cfg, "dense.safetensors", epochs):
            outputs[e][test] = torch.stack([fn(v[test]) for v in x]).mean(0).cpu().numpy()
            if final:
                save()
        print("fold", fold, flush=True)
    trials = []
    for epoch, p in outputs.items():
        for th in (
            [winner["best"]["threshold"]] if final else [0.18, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
        ):
            idx = g > 10 if final else g > 0
            pred = proposals(p[idx], g[idx], t[idx], th)
            typed, any_event = [match(pred, gt, np.unique(g[idx]), flag) for flag in (True, False)]
            trials.append(
                dict(
                    epoch=epoch,
                    threshold=th,
                    typed=typed,
                    activity=any_event,
                    quality=(typed["f1"] + any_event["f1"]) / 2,
                )
            )
    if final:
        result = dict(
            labels=list(LABELS[:6]),
            winner=winner,
            runs=runs,
            test=trials[0],
            alerts=pred,
            campus=proposals(p[g == 0], g[g == 0], t[g == 0], th),
            truth={k: v for k, v in gt.items() if k > 10},
        )
        atomic("dense-result.json", result)
    else:
        atomic(
            f"dev-{rank}.json",
            dict(config=cfg, trials=trials, best=max(trials, key=lambda q: q["quality"])),
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if sys.argv[1] == "test":
        run(0, True)
    else:
        run(int(sys.argv[1]))
