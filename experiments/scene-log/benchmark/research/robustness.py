"""Grouped VideoMAE experiment. Only set 1 participates in selection."""

import json
from pathlib import Path
import numpy as np
import torch
import train_clips as tc
from safetensors.torch import save_file

original = tc.batch
mode = "clean"
augment = False


def resized(x, side):
    def resize(t, size):
        return torch.nn.functional.interpolate(
            t, size=(size, size), mode="bilinear", align_corners=False, antialias=True
        )

    return resize(resize(x.flatten(0, 1), side), 224).reshape_as(x)


def batch(ids, train=False, flip=False):
    x = original(ids, train, flip)
    if train and augment:
        if tc.rng.random() < 0.7:
            x = resized(x, int(tc.rng.choice([64, 96, 128, 160])))
        if tc.rng.random() < 0.5:
            x = x[:, torch.arange(16).clamp(1, 14)]
    if not train and mode == "small":
        x = resized(x, 80)
    return x


tc.batch = batch
targets = tc.labels.cpu().numpy()
dev = tc.sequences <= 10
test = ~dev


@torch.inference_mode()
def evaluate(network, ids):
    global mode
    mode = "small"
    predictions = []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i in range(0, len(ids), 6):
            subset = ids[i : i + 6]
            scores = sum(network(batch(subset, flip=f)).float() for f in [False, True])
            predictions.extend(scores.argmax(1).tolist())
    mode = "clean"
    return predictions


def run(cfg, final=False):
    global augment
    augment = cfg[-1]
    output = np.full(len(targets), -1)
    small = output.copy()
    for fold in range(1 if final else 5):
        val = test if final else dev & ((tc.sequences - 1) % 5 == fold)
        train = dev & ~val
        assert not set(tc.sequences[train]) & set(tc.sequences[val])
        ids = np.flatnonzero(val)
        output[ids], net = tc.fit(
            cfg[:4], np.flatnonzero(train), ids, 2600 if final else 2526 + fold
        )
        small[ids] = evaluate(net, ids)
        if final:
            save_file(
                {
                    n: p.detach().cpu().contiguous()
                    for n, p in net.named_parameters()
                    if p.requires_grad
                },
                "candidate.safetensors" if augment else "baseline.safetensors",
            )
        del net
    mask = test if final else dev
    result = dict(
        config=cfg,
        clean=tc.score(output[mask], targets[mask]),
        small=tc.score(small[mask], targets[mask]),
    )
    if final:
        result["examples"] = [
            dict(
                sequence=int(tc.sequences[i]),
                truth=int(targets[i]),
                prediction=int(output[i]),
                small=int(small[i]),
            )
            for i in np.flatnonzero(test)
        ]
    print(
        "TEST" if final else "DEV",
        cfg,
        result["clean"]["correct"],
        result["small"]["correct"],
        flush=True,
    )
    return result


if __name__ == "__main__":
    configs = [
        (2, "motion", 5e-5, 10, False),
        (2, "motion", 5e-5, 10, True),
        (2, "motion", 3e-5, 15, True),
        (3, "motion", 2e-5, 12, True),
    ]
    report = {"dev": []}

    def record():
        Path("comparison.json").write_text(json.dumps(report))

    for config in configs:
        report["dev"].append(run(config))
        record()
    winner = max(report["dev"][1:], key=lambda r: r["clean"]["f1"] + r["small"]["f1"])
    for name, cfg in [("baseline", configs[0]), ("candidate", winner["config"])]:
        report[name] = run(cfg, True)
        record()
