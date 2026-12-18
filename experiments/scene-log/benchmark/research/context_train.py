"""Fit group change and route models on CAVIAR. Share JS features with the dashboard."""

import itertools
import json
import sys
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from camera_eval import match, tracks
from camera_scan import digest

ROOT = Path(__file__).resolve().parents[2]


def windows(frames):
    src = """const ctx=require('./web/context');const frames=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(Array.from(ctx.windows(frames),p=>[p.t,p.pair||[p.id],p.features])))"""
    return json.loads(
        subprocess.run(
            ["node", "-e", src],
            cwd=ROOT,
            input=json.dumps(frames),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )


def read(path, automatic=False):
    frames = []
    groups = {}
    links = {}
    if automatic:
        data = json.loads(path.with_suffix(".boxes").read_text())
        if data["sha"] != digest(path.with_suffix(".mpg")):
            raise ValueError("Detector cache mismatch")
        obs = tracks(data)
    root = ET.parse(path).getroot()
    fi = {int(f.get("number")): f for f in root.findall("frame")}
    for i in range(0, max(fi) - 4, 1):
        # Nearest 5 Hz observation to each half-second.
        n = round(i * 2.5)
        if n * 5 > max(fi) or automatic and n >= len(obs):
            break
        f = fi.get(n * 5)
        truth = {}
        g = set()
        if f is not None:
            for obj in f.findall("objectlist/object"):
                x, y, w, h = (float(obj.find("box").get(k)) for k in ("xc", "yc", "w", "h"))
                if (
                    h < 20
                    or w < 5
                    or obj.findtext("hypothesislist/hypothesis/role") == "leaving object"
                ):
                    continue
                truth[int(obj.get("id"))] = ((x - w / 2, y - h / 2, x + w / 2, y + h / 2), True)
            for group in f.findall("grouplist/group"):
                state = group.findtext("hypothesislist/hypothesis/situation")
                if state in ("joining", "split up", "interacting"):
                    ids = sorted(int(v) for v in group.findtext("members").split(",") if v.strip())
                    g.update(itertools.combinations(ids, 2))
        groups[i / 2] = g
        if automatic:
            boxes = obs[n]
            links[i / 2] = {b: a for a, b in match(truth, boxes).items()}
        else:
            boxes = {
                k: (np.asarray(v[0]) / [384, 288, 384, 288]).tolist() for k, v in truth.items()
            }
            links[i / 2] = {k: k for k in boxes}
        frames.append(
            dict(
                t=i / 2,
                boxes=[
                    dict(trackId=k, label="person", x=x, y=y, x2=a, y2=b)
                    for k, (x, y, a, b) in boxes.items()
                ],
            )
        )
    singles = []
    pairs = []
    hit = set()
    for t, ids, z in windows(frames):
        if len(ids) == 1:
            singles.append(z)
            continue
        linked = tuple(sorted(links[t].get(i, -1) for i in ids))
        y = linked in groups[t]
        if y:
            hit.add((t, linked))
        pairs.append((z, int(y)))
    return dict(
        name=path.stem,
        singles=singles,
        pairs=pairs,
        eligible=sum(map(len, groups.values())),
        covered=len(hit),
    )


def standard(x):
    return dict(mean=x.mean(0), scale=np.maximum(0.05, x.std(0)))


def scale(x, m):
    return np.clip((x - m["mean"]) / m["scale"], -5, 5)


def group(x, y, reg):
    m = standard(x)
    z = np.column_stack([scale(x, m), np.ones(len(x))])
    w = np.zeros(z.shape[1])
    weight = len(y) / (2 * np.bincount(y)[y])
    penalty = reg * np.eye(len(w))
    penalty[-1, -1] = 0
    for _ in range(24):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        step = np.linalg.solve(
            z.T @ ((weight * p * (1 - p))[:, None] * z) + penalty,
            z.T @ (weight * (p - y)) + penalty @ w,
        )
        w -= step
        if np.max(abs(step)) < 1e-7:
            break
    return dict(**m, w=w[:-1], bias=w[-1])


def score(x, m):
    return scale(x, m) @ m["w"] + m["bias"]


def metrics(y, v):
    tp = int((y & v).sum())
    fp = int(v.sum()) - tp
    fn = int(y.sum()) - tp
    return dict(n=len(y), tp=tp, fp=fp, fn=fn, f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4))


def path_model(x):
    m = standard(x)
    z = scale(x, m)
    centers = z[np.random.default_rng(482).choice(len(x), 20, replace=False)].copy()
    for _ in range(30):
        ds = ((z[:, None] - centers) ** 2).sum(-1)
        ids = ds.argmin(1)
        for k in range(len(centers)):
            if (ids == k).any():
                centers[k] = z[ids == k].mean(0)
    ds = ((z[:, None] - centers) ** 2).sum(-1).min(1)
    return dict(**m, centers=centers, cut=float(np.quantile(ds, 0.99)))


def pack(rows):
    x, y = zip(*(p for row in rows for p in row["pairs"]))
    return np.array(x), np.array(y)


def trees(x, y, leaf):
    return ExtraTreesClassifier(
        n_estimators=100, min_samples_leaf=leaf, class_weight="balanced", random_state=112
    ).fit(x, y)


def train(rows):
    x, y = pack(rows)
    names = [r["name"].removesuffix("front").removesuffix("cor") for r in rows for _ in r["pairs"]]
    groups = np.array([sorted(set(names)).index(n) % 4 for n in names])
    trials = []
    for reg in (0.1, 1, 10, 100):
        pred = np.zeros(len(x))
        for k in range(4):
            m = group(x[groups != k], y[groups != k], reg)
            pred[groups == k] = score(x[groups == k], m)
        for cut in (0, 0.5, 1, 1.5, 2, 2.5):
            trials.append(dict(reg=reg, cut=cut, **metrics(y, pred > cut)))
    for leaf in (3, 12, 36):
        pred = np.zeros(len(x))
        for k in range(4):
            fit = groups != k
            pred[~fit] = trees(x[fit], y[fit], leaf).predict_proba(x[~fit])[:, 1]
        for cut in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
            trials.append(dict(leaf=leaf, cut=cut, **metrics(y, pred > cut)))
    best = max(trials, key=lambda r: r["f1"])
    model = dict(path=path_model(np.array([p for row in rows for p in row["singles"]])))
    model["group"] = (
        dict(**group(x, y, best["reg"]), cut=best["cut"])
        if "reg" in best
        else dict(estimator=trees(x, y, best["leaf"]), cut=best["cut"])
    )
    return model, best, trials


def evaluate(rows, m):
    x, y = pack(rows)
    g = m["group"]
    pred = (g["estimator"].predict_proba(x)[:, 1] if "estimator" in g else score(x, g)) > g["cut"]
    return dict(
        group=metrics(y, pred),
        eligible=sum(r["eligible"] for r in rows),
        covered=sum(r["covered"] for r in rows),
        distance=metrics(y, x[:, 3] < 0.55),
        clips=len(rows),
    )


def main(folder):
    files = json.loads(Path(__file__).with_name("camera-inputs.json").read_text())
    for f in files:
        if f["file"].endswith(".xml") and digest(folder / f["file"]) != f["sha256"]:
            raise ValueError("XML input changed")
    dev = sorted(folder.glob("*.xml"))
    test = sorted((folder / "fresh").glob("*.xml"))
    if (len(dev), len(test)) != (31, 12):
        raise ValueError("Bad split")
    rows = [read(p) for p in dev]
    model, best, trials = train(rows)
    (folder / "context.json").write_text(
        json.dumps(dict(path=model["path"]), default=lambda v: v.tolist(), allow_nan=False)
    )
    r = dict(
        best=best,
        trials=trials,
        paths=sum(len(i["singles"]) for i in rows),
        paired=sum(len(i["pairs"]) for i in rows),
    )
    print(best, flush=True)
    for key, automatic in [("annotated", False), ("tracked", True)]:
        r[key] = evaluate([read(p, automatic) for p in test], model)
        print(key, r[key], flush=True)
    (folder / "context-results.json").write_text(json.dumps(r, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
