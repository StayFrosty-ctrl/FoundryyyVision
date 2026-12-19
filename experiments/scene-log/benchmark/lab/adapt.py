"""Train low-rank residuals in the attention query and value projections of VideoMAE."""

import sys
import time
import copy
import json
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrize import register_parametrization
from safetensors.torch import save_file
from models import Pool, atomic
from interaction_features import load
from scene_train import manifest, objective, score, margin, LABELS


class Delta(nn.Module):
    def __init__(self, dim, r):
        super().__init__()
        self.a = nn.Parameter(torch.randn(r, dim) * 0.02)
        self.b = nn.Parameter(torch.zeros(dim, r))

    def forward(self, w):
        return w + (self.b @ self.a) * (16 / self.a.size(0))


class Adapt(nn.Module):
    def __init__(self, tail, rank, attention):
        super().__init__()
        self.tail = copy.deepcopy(tail).requires_grad_(False)
        for layer in self.tail:
            a = layer.attention.attention
            for item in (a.query, a.value):
                register_parametrization(item, "weight", Delta(768, rank).to(item.weight.device))
        self.pool = Pool(1536, 9, 96, attention)

    def forward(self, x):
        for layer in self.tail:
            x = layer(x)
        h = x.reshape(len(x), 8, 14, 14, 768)
        vec = torch.cat((h.mean((2, 3)), h[:, :, 4:10, 4:10].mean((2, 3))), -1)
        return self.pool(F.layer_norm(vec, (1536,)).transpose(1, 2))


@torch.no_grad()
def frozen(net, b, view):
    x = (
        torch.as_tensor(b, device="cuda", dtype=torch.float32).permute(0, 1, 4, 2, 3).flatten(0, 1)
        / 255
    )
    if view:
        x = F.interpolate(x, size=56, mode="area")
        if view == 2:
            for j in range(16):
                x[j::16, :, :, 6 + 2 * j : 14 + 2 * j] = 0.4
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(x.reshape(len(b), 16, 3, 224, 224)).last_hidden_state.bfloat16()


def fit(tail, z, y, cfg, mask, epochs):
    torch.manual_seed(808 + cfg["rank"] + cfg["depth"])
    net = Adapt(tail, cfg["rank"], cfg["att"]).cuda()
    adapter = [p for p in net.tail.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=adapter, lr=0.0006), dict(params=net.pool.parameters(), lr=0.0012)],
        weight_decay=0.02,
    )
    idx = torch.tensor(np.where(mask)[0], device="cuda")
    for epoch in range(1, max(epochs) + 1):
        net.train()
        for batch in idx[torch.randperm(len(idx), device="cuda")].split(24):
            views = torch.randint(0, cfg["views"], (len(batch),), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(z[views, batch]), y[batch], label_smoothing=0.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        if epoch in epochs:
            net.eval()

            @torch.no_grad()
            def classify(idx):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return np.stack(
                        [
                            torch.cat(
                                [
                                    net(v[b]).float().softmax(-1)
                                    for b in np.array_split(
                                        idx, max(1, int(np.ceil(len(idx) / 32)))
                                    )
                                ]
                            )
                            .cpu()
                            .numpy()
                            for v in z
                        ]
                    )

            yield epoch, net, classify


def run(rank, final=False):
    torch.set_num_threads(2)
    y, f, d = manifest()
    dev = f >= 0
    cfg = dict(
        rank=4 if rank % 2 == 0 else 16,
        depth=1 if rank < 4 else 2,
        att=bool(rank % 4 >= 2),
        views=3,
    )
    encoder = load("kin")
    if encoder.layernorm is not None:
        raise ValueError("Unexpected final normalization")
    depth = cfg["depth"]
    tail = encoder.encoder.layer[-depth:]
    encoder.encoder.layer = encoder.encoder.layer[:-depth]
    frames = np.load("scenes.npy", mmap_mode="r")
    z = torch.stack(
        [
            torch.cat([frozen(encoder, frames[i : i + 24].copy(), v) for i in range(0, len(y), 24)])
            for v in range(3)
        ]
    )
    del encoder
    print("prefix", cfg, z.shape, flush=True)
    labels = torch.as_tensor(y, device="cuda")
    if final:
        winner = json.loads(Path("adapter-locked.json").read_text())
        if cfg != winner["cfg"]:
            raise ValueError("Wrong model")
        for epoch, net, fn in fit(tail, z, labels, cfg, dev, [winner["best"]["epoch"]]):
            save_file(
                {k: v.detach().cpu() for k, v in net.named_parameters() if v.requires_grad},
                "adapter.safetensors",
            )
            probs = fn(np.arange(len(y)))
            mask = (f == -1) & (y >= 0)
            result = dict(winner=winner, domain=d[mask].tolist(), truth=y[mask].tolist(), views={})
            for i, k in enumerate(["clean", "small", "obstruct"]):
                p = probs[i, mask].argmax(1)
                result["views"][k] = dict(pred=p.tolist(), metrics=score(y[mask], d[mask], p))
            c = probs[0, f == -2]
            result["campus"] = [
                dict(
                    label=LABELS[i],
                    margin=float(g),
                    review=bool(g >= winner["best"]["cut"] and i != 8),
                )
                for i, g in zip(c.argmax(1), margin(c))
            ]
            atomic("adapter-result.json", result)
        return
    preds = {e: np.zeros((3, len(y), 9)) for e in (4, 8, 12)}
    for k in range(5):
        for epoch, net, fn in fit(tail, z, labels, cfg, dev & (f != k), preds.keys()):
            preds[epoch][:, f == k] = fn(np.where(f == k)[0])
        print("fold", k, time.time(), flush=True)
    trials = [
        dict(
            epoch=e,
            quality=objective(y[dev], d[dev], v[:, dev]),
            cut=float(np.quantile(margin(np.concatenate(v[:, dev])), 0.2)),
        )
        for e, v in preds.items()
    ]
    atomic(
        f"adapter-{rank}.json",
        dict(id=rank, cfg=cfg, best=max(trials, key=lambda t: t["quality"]), trials=trials),
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        runs = [json.loads(Path(f"adapter-{i}.json").read_text()) for i in range(8)]
        w = max(runs, key=lambda t: t["best"]["quality"])
        atomic("adapter-locked.json", w)
        run(w["id"], True)
    else:
        run(int(sys.argv[1]))
