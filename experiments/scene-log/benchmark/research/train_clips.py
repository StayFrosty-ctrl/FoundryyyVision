"""Research only. Train a VideoMAE action head and optionally unfreeze the final encoder blocks.
Start from the pinned model and licensed UT data. Keep learned weights private.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from transformers import VideoMAEModel
from ut_vectors import frames, rows

torch.set_num_threads(3)
cv2.setNumThreads(1)
torch.set_float32_matmul_precision("high")
labels = torch.tensor([r[1] for r in rows], device="cuda")
sequences = np.array([r[2] for r in rows])
cache = {}
rng = np.random.default_rng(2526)
mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
started = time.monotonic()


def sample(index, train, flip=False):
    if index not in cache:
        src = frames(rows[index][0])
        cache[index] = src[np.rint(np.linspace(0, len(src) - 1, 40)).astype(int)]
    x = cache[index]
    if train:
        ids = np.rint(np.linspace(rng.integers(0, 8), rng.integers(31, 40), 16)).astype(int)
        flip = bool(rng.integers(0, 2))
    else:
        ids = np.rint(np.linspace(0, 39, 16)).astype(int)
    return x[ids, :, ::-1] if flip else x[ids]


def batch(indices, train=False, flip=False):
    raw = np.stack([sample(int(i), train, flip) for i in indices])
    x = torch.from_numpy(raw).to("cuda", dtype=torch.float32) / 255
    if train:
        size = (len(indices), 1, 1, 1, 3)
        x = (
            x * (0.72 + 0.56 * torch.rand(size, device="cuda"))
            + 0.14 * torch.rand(size, device="cuda")
            - 0.07
        ).clamp(0, 1)
        for i in range(len(indices)):
            border = int(rng.integers(0, 22))
            if border:
                x[i, :, :border] = mean
                x[i, :, -border:] = mean
    return ((x - mean) / std).permute(0, 1, 4, 2, 3)


class ActionModel(nn.Module):
    def __init__(self, depth, representation):
        super().__init__()
        self.encoder = VideoMAEModel.from_pretrained(
            "vmae", use_safetensors=True, local_files_only=True
        )
        self.encoder.requires_grad_(False)
        if depth:
            for block in self.encoder.encoder.layer[-depth:]:
                block.requires_grad_(True)
        self.representation = representation
        n = 768 * (3 if representation == "motion" else 1)
        self.head = nn.Sequential(nn.LayerNorm(n), nn.Dropout(0.3), nn.Linear(n, 6))

    def forward(self, x):
        h = self.encoder(x).last_hidden_state.float().reshape(len(x), 8, 196, 768).mean(2)
        if self.representation == "motion":
            values = [h.mean(1), h.std(1), h[:, 4:].mean(1) - h[:, :4].mean(1)]
        else:
            values = [h.std(1)]
        return self.head(torch.cat([nn.functional.layer_norm(v, (768,)) for v in values], dim=1))


def score(pred, truth):
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (truth, pred), 1)
    f1 = 2 * np.diag(cm) / np.maximum(1, cm.sum(1) + cm.sum(0))
    return dict(
        correct=int(cm.trace()),
        n=len(pred),
        f1=round(float(f1.mean()), 4),
        handshake=round(float(f1[0]), 4),
        matrix=cm.tolist(),
    )


def fit(config, training, evaluation, seed):
    global rng
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    depth, representation, lr, epochs = config
    model = ActionModel(depth, representation).cuda()
    optimizer = torch.optim.AdamW(
        [
            dict(params=[p for p in model.encoder.parameters() if p.requires_grad], lr=lr),
            dict(params=model.head.parameters(), lr=0.0008),
        ],
        weight_decay=0.04,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(training)
        loss_sum = 0
        for start in range(0, len(order), 6):
            ids = order[start : start + 6]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(batch(ids, True))
                loss = nn.functional.cross_entropy(output, labels[ids], label_smoothing=0.08)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(ids)
        schedule.step()
        print("epoch", seed, epoch + 1, "loss", round(loss_sum / len(order), 4), flush=True)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        result = []
        for start in range(0, len(evaluation), 6):
            ids = evaluation[start : start + 6]
            scores = sum(model(batch(ids, flip=flip)).float() for flip in [False, True])
            result.extend(scores.argmax(1).tolist())
    return np.array(result), model


if __name__ == "__main__":
    trials = []
    targets = labels.cpu().numpy()
    for cfg in [
        (0, "motion", 0, 10),
        (1, "motion", 0.00002, 10),
        (2, "motion", 0.00005, 10),
        (2, "std", 0.00003, 10),
    ]:
        out = np.full(len(rows), -1)
        for fold in range(5):
            held = (sequences <= 10) & ((sequences - 1) % 5 == fold)
            training = np.flatnonzero((sequences <= 10) & ~held)
            evaluation = np.flatnonzero(held)
            out[evaluation], m = fit(cfg, training, evaluation, 2526 + fold)
            del m
        metrics = score(out[sequences <= 10], targets[sequences <= 10])
        trials.append(dict(config=cfg, **metrics))
        print("DEV", cfg, metrics, "seconds", time.monotonic() - started, flush=True)
    chosen = max(trials, key=lambda t: t["f1"])
    test = np.flatnonzero(sequences > 10)
    predictions, network = fit(chosen["config"], np.flatnonzero(sequences <= 10), test, 2600)
    final = score(predictions, targets[test])
    report = dict(
        trials=trials,
        chosen=chosen["config"],
        test=final,
        elapsed=time.monotonic() - started,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    Path("finetune.json").write_text(json.dumps(report))
    from safetensors.torch import save_file

    save_file(
        {
            name: p.detach().cpu().contiguous()
            for name, p in network.named_parameters()
            if p.requires_grad
        },
        "ut-research.safetensors",
    )
    print("TEST", report["test"], report["elapsed"], flush=True)
