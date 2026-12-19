"""Small temporal heads and nearest-example search over frozen video features."""

import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file


def inputs(name, view):
    path = Path(name + ".json")
    if not path.exists():
        raise FileNotFoundError("Missing input. Run the preceding wave first.")
    files = sorted(Path(name).glob("*.npy"))
    if not files:
        raise ValueError("No shards")
    parts = []
    for file in files:
        p = Path(os.getenv("FEATURES", "features"), name, view, file.name)
        if not p.exists():
            raise FileNotFoundError("Missing input. Run the preceding wave first.")
        parts.append(np.load(p))
    return torch.as_tensor(np.concatenate(parts), device="cuda").float()


def split(name):
    rows = json.loads(Path(name + ".json").read_text())
    labels = sorted(set(r["label"] for r in rows))
    y = torch.tensor([labels.index(r["label"]) for r in rows], device="cuda")
    partitions = {
        s: torch.tensor([r["split"] == s and not r.get("skip") for r in rows], device="cuda")
        for s in ("train", "val", "test")
    }
    for m in partitions.values():
        if len(y[m].unique()) != len(labels):
            raise ValueError("Missing class")
    return rows, labels, y, partitions


class Pool(nn.Module):
    def __init__(self, c, n, width=96, dynamic=False):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Dropout1d(0.22),
            nn.Conv1d(c, width, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.attention = nn.Conv1d(width, 1, 1) if dynamic else None
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(3 * width, n))

    def forward(self, x):
        v = self.trunk(x)
        global_view = (
            v.mean(-1) if self.attention is None else (v * self.attention(v).softmax(-1)).sum(-1)
        )
        return self.out(
            torch.cat([global_view, v.amax(-1), v[:, :, 4:].mean(-1) - v[:, :, :4].mean(-1)], 1)
        )


def stats(y, probs, n):
    p = probs.argmax(1)
    cm = torch.bincount(y * n + p, minlength=n * n).view(n, n).float()
    f = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp(min=1)
    return dict(
        total=len(y),
        correct=int(cm.trace()),
        macro=round(float(f.mean()), 6),
        top5=int((probs.topk(min(n, 5), dim=1).indices == y[:, None]).any(1).sum()),
    )


def train(z, y, n, cfg, checkpoint, epochs=(6, 12, 24)):
    torch.manual_seed(cfg["seed"])
    c = cfg["channels"]
    net = Pool(c, n, cfg["width"], cfg["attention"]).cuda()
    raw = z[:, :, :c]
    mean = raw.mean((0, 1, 3), keepdim=True)
    std = raw.std((0, 1, 3), keepdim=True).clamp_min(0.01)
    x = ((raw - mean) / std).flatten(0, 1)
    t = y.repeat(len(raw))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.02)
    weight = (len(t) / torch.bincount(t, minlength=n).clamp_min(1).float() / n) ** cfg["balance"]
    for epoch in range(1, max(epochs) + 1):
        net.train()
        for idx in torch.randperm(len(x), device="cuda").split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x[idx]), t[idx], weight=weight, label_smoothing=0.04)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
        if epoch in epochs:
            net.eval()

            @torch.no_grad()
            def classify(a):
                return torch.cat(
                    [net((b[:, :c] - mean[0]) / std[0]).softmax(-1) for b in a.split(512)]
                )

            def save():
                save_file(
                    {
                        k: v.detach().cpu().contiguous()
                        for k, v in dict(**net.state_dict(), mean=mean, std=std).items()
                    },
                    checkpoint,
                )

            yield epoch, classify, save


def key(x):
    x = x[:, : x.shape[1] // 2]
    return torch.cat([x.mean(-1), x.std(-1), x[:, :, 4:].mean(-1) - x[:, :, :4].mean(-1)], 1)


def lookup(gallery, gy, queries, qy):
    x = key(gallery)
    center = x.mean(0)
    ids = (F.normalize(key(queries) - center) @ F.normalize(x - center).T).topk(5, dim=1).indices
    hits = gy[ids] == qy[:, None]
    return dict(queries=len(qy), first=int(hits[:, 0].sum()), five=int(hits.any(1).sum()))


def atomic(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False))
    tmp.replace(path)
