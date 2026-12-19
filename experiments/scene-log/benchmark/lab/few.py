"""Simulate adding an unfamiliar behavior from a small set of example videos."""

import os
import sys
import torch
from torch.nn.functional import normalize
from models import inputs, split, key, atomic


def run(k):
    j = k % 2
    if j:
        os.environ["FEATURES"] = "jfeatures"
    name = "ucf" if k >= 4 else "hmdb"
    rows, classes, y, m = split(name)
    data = inputs(name, "clean")
    x = key(data) if k % 4 >= 2 else data[:, : data.shape[1] // 2].mean(-1)
    center = x[m["train"]].mean(0)
    x = normalize(x - center)
    train = [torch.where((y == i) & m["train"])[0] for i in range(len(classes))]
    val = x[m["val"]]
    test = x[m["test"]]
    n = len(classes)
    res = dict(
        encoder="jepa" if j else "kin",
        dataset=name,
        temporal=k % 4 >= 2,
        classes=n,
        total=len(test),
        trials=[],
    )
    for shots in [1, 3, 5, 10]:
        if min(map(len, train)) < shots:
            continue
        for seed in range(25):
            torch.manual_seed(seed + 3240)
            ids = torch.stack([a[torch.randperm(len(a))[:shots]] for a in train])
            centers = normalize(x[ids].mean(1))

            # Withhold each query class in turn to simulate a missing category.
            def scores(a, t):
                sims = a @ centers.T
                p, ids = sims.max(1)
                nearest_other = sims.scatter(1, t[:, None], -2.0).amax(1)
                return p, ids, nearest_other

            confidence, _, other = scores(val, y[m["val"]])
            candidates = torch.linspace(0, 1, 101, device="cuda")[:, None]
            balanced = (
                (confidence >= candidates).float().mean(1) + (other < candidates).float().mean(1)
            ) * 0.5
            threshold = candidates[balanced.argmax(), 0]
            p, ids, unknown = scores(test, y[m["test"]])
            res["trials"].append(
                dict(
                    shots=shots,
                    seed=seed + 3240,
                    threshold=float(threshold),
                    correct=int((ids == y[m["test"]]).sum()),
                    retained=int((p >= threshold).sum()),
                    rejected_unknown=int((unknown < threshold).sum()),
                )
            )
    atomic(f"few-{k}.json", res)


if __name__ == "__main__":
    run(int(sys.argv[1]))
