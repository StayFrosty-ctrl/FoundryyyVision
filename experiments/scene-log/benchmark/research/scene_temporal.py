"""Train short-range temporal convolutions on frozen global and center video tokens."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scene_features import view, load
from scene_train import VIEWS, manifest, objective, score, margin, LABELS


@torch.inference_mode()
def tokens(model, batch):
    n = len(batch)
    x = (
        torch.as_tensor(
            np.concatenate([batch, batch[:, :, :, ::-1]]), device="cuda", dtype=torch.float
        ).permute(0, 1, 4, 2, 3)
        / 255
    )
    x = nn.functional.interpolate(
        x.flatten(0, 1), size=224, mode="bilinear", align_corners=False
    ).reshape(2 * n, 16, 3, 224, 224)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, None, :, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model(x).last_hidden_state.float().reshape(2 * n, 8, 14, 14, 768)
    h = torch.cat((z.mean((2, 3)), z[:, :, 4:10, 4:10].mean((2, 3))), -1)
    return ((h[:n] + h[n:]) / 2).transpose(1, 2).cpu().numpy()


def cache():
    import cv2

    cv2.setNumThreads(1)
    model = load("kin")
    data = np.load("scenes.npy", mmap_mode="r")
    for name in VIEWS:
        out = []
        for i in range(0, len(data), 6):
            out.extend(tokens(model, view(data[i : i + 6].copy(), name)))
        np.save("token-" + name + ".npy", np.stack(out))
        print("tokens", name, len(out), flush=True)


class Net(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Dropout1d(0.25),
            nn.Conv1d(c, 96, 1),
            nn.GroupNorm(6, 96),
            nn.GELU(),
            nn.Conv1d(96, 96, 3, padding=1),
            nn.GroupNorm(6, 96),
            nn.GELU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(288, 9))

    def forward(self, x):
        h = self.layers(x)
        return self.head(
            torch.cat([h.mean(-1), h.amax(-1), h[:, :, 4:].mean(-1) - h[:, :, :4].mean(-1)], 1)
        )


def fit(data, y, channels, balance, seed, epochs=24, save=None):
    torch.manual_seed(seed)
    model = Net(channels).cuda()
    z = data[:, :, :channels]
    center = z.mean((0, 1, 3), keepdim=True)
    spread = z.std((0, 1, 3), keepdim=True).clamp_min(0.01)
    z = ((z - center) / spread).flatten(0, 1)
    target = torch.tensor(np.tile(y, len(data)), device="cuda")
    weight = (
        len(y) / torch.bincount(target, minlength=9).clamp_min(1).float() * len(data)
    ) ** balance
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.03)
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(z), device="cuda").split(64):
            loss = nn.functional.cross_entropy(
                model(z[idx]), target[idx], weight=weight, label_smoothing=0.03
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in (6, 12, 24):
            model.eval()
            if save and epoch == epochs:
                from safetensors.torch import save_file

                save_file(dict(**model.state_dict(), center=center, spread=spread), save)
            with torch.no_grad():
                yield (
                    epoch,
                    lambda a: (
                        model(((a[:, :, :channels] - center) / spread).flatten(0, 1))
                        .reshape(len(a), a.size(1), 9)
                        .softmax(-1)
                        .cpu()
                        .numpy()
                    ),
                )


def train():
    y, f, d = manifest()
    dev = f >= 0
    data = torch.as_tensor(np.stack([np.load("token-" + k + ".npy") for k in VIEWS]), device="cuda")
    trials = []
    for c in (768, 1536):
        for balance in (0, 0.65):
            out = {n: np.zeros((3, len(f), 9)) for n in (6, 12, 24)}
            for k in range(5):
                train = dev & (f != k)
                for seed in (75, 928):
                    for epoch, fn in fit(data[:3, train], y[train], c, balance, seed):
                        out[epoch][:, f == k] += fn(data[:3, f == k]) / 2
            for n, logits in out.items():
                q = objective(y[dev], d[dev], logits[:, dev])
                trials.append(
                    dict(
                        channels=c,
                        balance=balance,
                        epochs=n,
                        quality=q,
                        cut=float(np.quantile(margin(np.concatenate(logits[:, dev])), 0.2)),
                    )
                )
            print("cross validation", trials[-3:], flush=True)
    best = max(trials, key=lambda r: r["quality"])
    Path("temporal-selection.json").write_text(json.dumps(dict(best=best, trials=trials)))
    logits = []
    for seed in (75, 928):
        for n, fn in fit(
            data[:3, dev],
            y[dev],
            best["channels"],
            best["balance"],
            seed,
            best["epochs"],
            f"temporal-{seed}.safetensors",
        ):
            if n == best["epochs"]:
                logits.append(fn(data))
    pred = np.mean(logits, 0)
    valid = (f == -1) & (y >= 0)
    result = dict(best=best, trials=trials, views={}, predictions={})
    for i, name in enumerate(VIEWS):
        p = pred[i, valid].argmax(1)
        result["views"][name] = score(y[valid], d[valid], p)
        result["predictions"][name] = p.tolist()
    z = pred[0, f == -2]
    result["campus"] = [
        dict(label=LABELS[i], margin=float(g), review=bool(g >= best["cut"] and i != 8))
        for i, g in zip(z.argmax(1), margin(z))
    ]
    Path("temporal-results.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    cache()
    train()
