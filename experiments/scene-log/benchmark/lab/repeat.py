"""Seed sensitivity at the original preselected operating point."""

import sys
import torch
import json
from timeline import load, truth, match, proposals, train, atomic


def run(rank):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    w = json.load(open("dense-locked.json"))
    cfg = w["config"]
    x, y, g, t = load(cfg, range(1, 21))
    mask = (g <= 10) & (y.cpu().numpy() >= 0)
    gt = truth()
    results = []
    for i in range(6):
        seed = 4281 + rank + 8 * i
        for e, fn, _ in train(
            x[:, mask], y[mask], 7, dict(cfg, seed=seed), None, [w["best"]["epoch"]]
        ):
            p = torch.stack([fn(a[g > 10]) for a in x]).mean(0).cpu().numpy()
            pred = proposals(p, g[g > 10], t[g > 10], w["best"]["threshold"])
            results.append(
                dict(
                    seed=seed,
                    typed=match(pred, gt, range(11, 21), True),
                    activity=match(pred, gt, range(11, 21), False),
                )
            )
            atomic(f"seed-{rank}.json", results)


if __name__ == "__main__":
    run(int(sys.argv[1]))
