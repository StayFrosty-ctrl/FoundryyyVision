"""A second temporal training run with low-light noise. Freeze weights before a new stress view."""

from pathlib import Path
import json
import cv2
import torch
import numpy as np
from scene_temporal import tokens, fit
from scene_train import VIEWS, manifest, objective, score, margin, LABELS
from interaction_features import load


def augment(a, rng, test=False):
    out = np.empty_like(a)
    for i, clip in enumerate(a):
        n = 48 if test else int(rng.integers(32, 80))
        for t, f in enumerate(clip):
            img = cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA)
            if test:
                img = cv2.GaussianBlur(img, (3, 3), 0.85)
                img[:, n // 3 : n // 3 + 6] = 60
            else:
                img = np.clip(img * 0.65 + rng.normal(0, 6, img.shape), 0, 255).astype("uint8")
                a0 = int((t * 2 + i * 5) % n)
                img[n // 4 : n * 3 // 4, a0 : a0 + n // 4] = 100
            out[i, t] = cv2.resize(img, (256, 256))
    return out


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    y, f, d = manifest()
    dev = f >= 0
    valid = (f == -1) & (y >= 0)
    data = torch.as_tensor(np.stack([np.load("token-" + k + ".npy") for k in VIEWS]), device="cuda")
    encoder = load("kin")
    raw = np.load("scenes.npy", mmap_mode="r")

    def extra(mask, test):
        ids = np.where(mask)[0]
        rng = np.random.default_rng(277)
        return torch.as_tensor(
            np.concatenate(
                [
                    tokens(encoder, augment(raw[ids[i : i + 6]], rng, test))
                    for i in range(0, len(ids), 6)
                ]
            ),
            device="cuda",
        )

    more = extra(dev, False)
    train = torch.cat([data[:3, dev], more[None]], 0)
    print("augmented training", train.shape, flush=True)
    baseline = json.loads(Path("temporal-selection.json").read_text())["best"]
    epochs = baseline["epochs"]
    channels = baseline["channels"]
    balance = baseline["balance"]
    out = {e: np.zeros((3, len(y), 9)) for e in (6, 12, 24)}
    for k in range(5):
        mask = f[dev] != k
        for seed in (75, 928):
            for epoch, fn in fit(train[:, mask], y[dev][mask], channels, balance, seed):
                out[epoch][:, f == k] += fn(data[:3, f == k]) / 2
    trials = [
        dict(
            epochs=n,
            quality=objective(y[dev], d[dev], z[:, dev]),
            cut=float(np.quantile(margin(np.concatenate(z[:, dev])), 0.2)),
        )
        for n, z in out.items()
    ]
    best = max(trials, key=lambda t: t["quality"])
    print("locked", best, flush=True)
    result = dict(trials=trials, best=best, views={}, predictions={})
    newtest = extra(valid, True)
    for name, ds, n in (("reference", train[:3], epochs), ("augmented", train, best["epochs"])):
        scores = []
        stress = []
        for seed in (75, 928):
            for e, fn in fit(
                ds,
                y[dev],
                channels,
                balance,
                seed,
                n,
                f"robust-{seed}.safetensors" if name == "augmented" else None,
            ):
                if e == n:
                    scores.append(fn(data))
                    stress.append(fn(newtest[None])[0])
        z = np.mean(scores, 0)
        for key, p in zip((*VIEWS, "blur"), [*z[:, valid], np.mean(stress, 0)], strict=True):
            pred = p.argmax(1)
            result["views"].setdefault(key, {})[name] = score(y[valid], d[valid], pred)
            result["predictions"].setdefault(key, {})[name] = pred.tolist()
        pred = z[0, f == -2]
        result[name] = [
            dict(label=LABELS[i], margin=float(g)) for i, g in zip(pred.argmax(1), margin(pred))
        ]
    Path("robust-results.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
