"""Train a person-object holding classifier with explicit negative captions.
This is a research evaluation with annotated boxes, not a transfer classifier.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)


def data():
    parts = []
    seen = set()
    # Keep collisions in test, exclude all copies from training.
    for group in ["test", "train"]:
        files = sorted(Path(".").glob(group + "-*.npz"))
        if len(files) != (4 if group == "test" else 13):
            raise ValueError("Incomplete feature cache")
        for path in files:
            d = np.load(path, allow_pickle=False)
            keys = d["uid"]
            keep = []
            for i, key in enumerate(keys):
                if key not in seen:
                    keep.append(i)
                    seen.add(key)
            x = np.column_stack([d["x"][keep], d["g"][keep]])
            split = np.array(
                [0 if group == "test" else (1 if int(keys[i][:8], 16) % 5 == 0 else 2) for i in keep]
            )
            parts.append((x, d["y"][keep], split, d["c"][keep]))
    return [np.concatenate(items) for items in zip(*parts)]


def measure(pred, truth):
    tp = int((pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    return dict(
        n=len(truth),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        precision=round(tp / max(1, tp + fp), 4),
        recall=round(tp / max(1, tp + fn), 4),
        balanced=round(0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)), 4),
        f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
    )


def fit(x, y, split, config, final=False):
    torch.manual_seed(713)
    kind, width, epochs = config
    train = split > 0 if final else split == 2
    test = split == 0 if final else split == 1
    channels = {
        "geometry": np.arange(1536, 1543),
        "person": np.arange(768),
        "detail": np.arange(768, 1536),
        "both": np.arange(1536),
        "all": np.arange(1543),
    }[kind]
    x = torch.tensor(x[:, channels], device="cuda", dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32, device="cuda")
    mu = x[train].mean(0)
    std = x[train].std(0).clamp_min(0.001)
    features = ((x - mu) / std).clamp(-6, 6)
    first = nn.Linear(len(channels), width or 1)
    network = (
        nn.Sequential(first, nn.GELU(), nn.Dropout(0.35), nn.Linear(width, 1))
        if width
        else nn.Sequential(first)
    )
    network.cuda()
    indices = torch.tensor(np.flatnonzero(train), device="cuda")
    fraction = y[train].mean()
    opt = torch.optim.AdamW(network.parameters(), lr=0.001 if width else 0.003, weight_decay=0.04)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - fraction) / fraction)
    for epoch in range(epochs):
        network.train()
        for idx in indices[torch.randperm(len(indices), device="cuda")].split(256):
            loss = loss_fn(network(features[idx]).flatten(), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    network.eval()
    with torch.inference_mode():
        scores = network(features[test]).flatten().sigmoid().cpu().numpy()
    if final:
        arrays = dict(channels=channels, mu=mu.cpu().numpy(), std=std.cpu().numpy())
        arrays.update({k: v.cpu().numpy() for k, v in network.state_dict().items()})
        np.savez("holding-head.npz", **arrays)
    return scores


if __name__ == "__main__":
    x, y, split, c = data()
    trials = []
    dev = y[split == 1].astype(bool)
    for kind in ["geometry", "person", "detail", "both", "all"]:
        for width in [0, 128, 384]:
            for epochs in [5, 12, 25]:
                config = (kind, width, epochs)
                scores = fit(x, y, split, config)
                trial = dict(config=config, **measure(scores >= 0.5, dev))
                trials.append(trial)
                print(config, trial["balanced"], flush=True)
    best = max(trials, key=lambda t: t["balanced"])
    result = fit(x, y, split, best["config"], True)
    truth = y[split == 0].astype(bool)
    test = measure(result >= 0.5, truth)
    categories = c[split == 0]
    breakdown = {
        str(k): measure(result[categories == k] >= 0.5, truth[categories == k])
        for k in np.unique(categories)
    }
    output = dict(
        sizes=np.bincount(split).tolist(), trials=trials, best=best, test=test, by_category=breakdown
    )
    print("Winner", best, "test", test, flush=True)
    Path("holding-results.json").write_text(json.dumps(output))
