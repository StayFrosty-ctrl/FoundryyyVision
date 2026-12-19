"""Run independent validation experiments on each worker, with a single locked test pass."""

import sys
import json
import time
from pathlib import Path
import torch
from models import inputs, split, train, stats, lookup, atomic


def trial(name, rank, round_no):
    start = time.monotonic()
    views = ["clean", "small", "obstruct", "crop"][: round_no + 1]
    data = torch.stack([inputs(name, v) for v in views])
    rows, classes, y, m = split(name)
    dev, val = m["train"], m["val"]
    cfg = dict(
        channels=data.shape[2] // (2 - rank % 2),
        width=96 if rank < 4 else 128,
        attention=bool((rank // 2) % 2),
        balance=0.5 if rank >= 4 else 0,
        lr=0.0015 if rank < 4 else 0.001,
        seed=813 + rank,
        batch=192,
        views=views,
    )
    tag = f"{name}-{round_no}-{rank}"
    n = len(classes)
    trials = []
    best = -1
    for epoch, fn, save in train(data[:, dev], y[dev], n, cfg, tag + ".safetensors"):
        scores = [stats(y[val], fn(v[val]), n) for v in data[: min(len(views), 3)]]
        # Compare on the same validation views across configurations.
        if len(scores) < 3:
            for v in ["clean", "small", "obstruct"][len(scores) :]:
                scores.append(stats(y[val], fn(inputs(name, v)[val]), n))
        quality = sum(s["macro"] for s in scores) / 3
        trials.append(dict(epoch=epoch, scores=scores, quality=quality))
        if quality > best:
            best = quality
            save()
    r = dict(cfg=cfg, tag=tag, trials=trials, best=best, seconds=round(time.monotonic() - start, 2))
    atomic(tag + ".json", r)
    print(tag, round(best, 4), r["seconds"], flush=True)


def evaluate(name, rounds, workers):
    from safetensors.torch import load_file
    from models import Pool

    runs = [
        json.loads(Path(f"{name}-{i}-{k}.json").read_text()) for i in rounds for k in range(workers)
    ]
    winner = max(runs, key=lambda t: t["best"])
    atomic(name + "-locked.json", winner)
    cfg = winner["cfg"]
    rows, classes, y, m = split(name)
    labels = y[m["test"]]
    n = len(classes)
    checkpoint = winner["tag"] + ".safetensors"
    state = load_file(checkpoint, device="cuda:0")
    mean = state.pop("mean")[0]
    std = state.pop("std")[0]
    net = Pool(cfg["channels"], n, cfg["width"], cfg["attention"]).cuda().eval()
    net.load_state_dict(state)
    with torch.no_grad():

        def predict(a):
            return torch.cat(
                [net((b[:, : cfg["channels"]] - mean) / std).softmax(-1) for b in a.split(384)]
            )

        clean = inputs(name, "clean")
        validation = predict(clean[m["val"]])
        # Confidence is calibrated using development videos only.
        threshold = float(torch.quantile(validation.amax(1), 0.25))
        result = dict(
            classes=classes,
            winner=winner["tag"],
            runs=runs,
            threshold=threshold,
            counts={k: int(v.sum()) for k, v in m.items()},
            truth=labels.tolist(),
            views={},
            retrieval=lookup(clean[m["train"]], y[m["train"]], clean[m["test"]], labels),
        )
        for v in ["clean", "small", "obstruct", "blur", "reverse", "crop"]:
            x = clean if v == "clean" else inputs(name, v)
            probs = predict(x[m["test"]])
            selected = probs.amax(1) >= threshold
            result["views"][v] = dict(
                **stats(labels, probs, n),
                pred=probs.argmax(1).tolist(),
                accepted=int(selected.sum()),
                accepted_correct=int(((probs.argmax(1) == labels) & selected).sum()),
            )
            atomic(name + "-result.json", result)
            print(v, result["views"][v]["correct"], flush=True)
    print("tested", name, winner["tag"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    name, rank, rounds = sys.argv[1:4]
    rounds = list(map(int, rounds.split(",")))
    if rank == "test":
        evaluate(name, rounds, int(sys.argv[4]))
    else:
        for n in rounds:
            trial(name, int(rank), n)
