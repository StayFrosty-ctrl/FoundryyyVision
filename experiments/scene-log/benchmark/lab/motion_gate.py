"""Check whether an action prediction persists on a photograph. Fit a separate motion gate."""

import sys
import json
import os
from pathlib import Path
import torch
from safetensors.torch import load_file
from models import inputs, split, train, Pool, atomic


def run(name, rank):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    j = rank >= 4
    dest = ("alt-" if j else "") + name
    if j:
        os.environ["FEATURES"] = "jfeatures"
    _, _, _, m = split(name)
    dev, val = m["train"], m["val"]
    views = ["clean", "still", "stabilizedStill"]
    data = torch.stack([inputs(name, v) for v in views])
    c = data.shape[2] // (2 - rank % 2)
    config = dict(
        channels=c,
        width=64,
        attention=bool(rank % 4 >= 2),
        seed=763 + rank,
        batch=256,
        balance=0.5,
        lr=0.0015,
    )
    a = data[:, dev].flatten(0, 1)
    t = torch.arange(3, device="cuda").repeat_interleave(int(dev.sum())).eq(0).long()
    tag = f"gate-{dest}-{rank}"
    best = -1
    trials = []
    for epoch, fn, save in train(a[None], t, 2, config, tag + ".safetensors", (3, 6, 10)):
        scores = torch.stack([fn(v[val])[:, 1] for v in data])
        for cut in [0.1, 0.25, 0.5, 0.75, 0.9]:
            hit = (scores >= cut).float().mean(1)
            quality = float((hit[0] + 1 - hit[1:].mean()) / 2)
            trials.append(dict(epoch=epoch, cut=cut, quality=quality))
            if quality > best:
                best = quality
                save()
    atomic(
        tag + ".json",
        dict(cfg=config, trials=trials, best=max(trials, key=lambda q: q["quality"]), tag=tag),
    )


def predict(file, cfg, n, projection=None):
    state = load_file(file, device="cuda:0")
    mean = state.pop("mean")[0]
    std = state.pop("std")[0]
    net = Pool(cfg["channels"], n, cfg["width"], cfg["attention"]).cuda().eval()
    net.load_state_dict(state)
    if projection is not None:
        net.trunk[3].register_forward_hook(lambda module, inputs, output: projection(output))
    return lambda a: torch.cat(
        [net((b[:, : cfg["channels"]] - mean) / std).softmax(-1) for b in a.split(256)]
    )


@torch.no_grad()
def test_gate(name, j):

    dest = ("alt-" if j else "") + name
    if j:
        os.environ["FEATURES"] = "jfeatures"
    path = Path("alt" if j else ".")
    winner = json.loads((path / (name + "-locked.json")).read_text())
    _, classes, y, m = split(name)
    test = m["test"]
    runs = []
    for i in range(4 * j, 4 * j + 4):
        f = Path(f"gate-{dest}-{i}.json")
        if not f.exists():
            raise FileNotFoundError("Missing input. Run the preceding wave first.")
        runs.append(json.loads(f.read_text()))
    gate = max(runs, key=lambda q: q["best"]["quality"])
    atomic("gate-" + dest + "-locked.json", gate)
    action = predict(str(path / (winner["tag"] + ".safetensors")), winner["cfg"], len(classes))
    check = predict(gate["tag"] + ".safetensors", gate["cfg"], 2)
    result = dict(runs=runs, winner=gate, views={})
    for v in [
        "clean",
        "still",
        "stabilizedStill",
        "small",
        "obstruct",
        "blur",
        "drops",
        "dark",
        "pan",
        "flash",
    ]:
        x = inputs(name, v)[test]
        accept = check(x)[:, 1] >= gate["best"]["cut"]
        correct = action(x).argmax(1) == y[test]
        result["views"][v] = dict(
            total=len(x),
            matches_source=int(correct.sum()),
            accepted=int(accept.sum()),
            accepted_matching=int((correct & accept).sum()),
        )
        atomic("gate-" + dest + "-result.json", result)
        print(dest, v, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3:
        test_gate(sys.argv[1], int(sys.argv[2]))
    else:
        run(sys.argv[1], int(sys.argv[2]))
