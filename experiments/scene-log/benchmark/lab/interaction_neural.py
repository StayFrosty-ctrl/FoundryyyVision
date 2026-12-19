"""Train a small nonlinear fusion model. Never optimize on campus predictions or test rows."""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from interaction_fit import metrics, project


def optimize(z, y, seed, width, epochs):
    torch.manual_seed(seed)
    x = torch.as_tensor(z, device="cuda")
    truth = torch.as_tensor(y, device="cuda", dtype=torch.long)
    net = nn.Sequential(nn.Dropout(.3), nn.Linear(x.shape[1], width), nn.GELU(),
                        nn.Dropout(.25), nn.Linear(width, 9)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.005, weight_decay=.03)
    loss = nn.CrossEntropyLoss(label_smoothing=.05)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        value = loss(net(x * 12), truth)
        value.backward()
        opt.step()
    return net.eval()


def main():
    torch.set_num_threads(2)
    data = np.load("motion-data.npz")
    x = np.load("visual.npy")[:, :, 0]
    y, f, d = (data[k] for k in ("y", "f", "domain"))
    dev = np.flatnonzero(f >= 0)
    test = np.flatnonzero((f == -1) & (y >= 0))
    trials = []
    for width in (32, 64):
        for epochs in (25, 55, 90):
            pred = np.zeros((len(dev), 9))
            for k in range(5):
                a, b = f[dev] != k, f[dev] == k
                center = x[dev[a]].mean(0)
                z = project(x[dev].transpose(1, 0, 2), center)
                for seed in (112, 991):
                    net = optimize(z[a], y[dev[a]], seed, width, epochs)
                    with torch.no_grad():
                        pred[b] += net(torch.as_tensor(z[b], device="cuda") * 12).cpu().numpy()/2
            s = metrics(y[dev], pred.argmax(1), d[dev])
            margin = np.diff(np.sort(pred)[:, -2:], axis=1)
            trials.append(dict(width=width, epochs=epochs, score=float(np.mean([v["f1"] for v in s.values()])),
                               cut=float(np.quantile(margin, .2))))
            print(trials[-1], flush=True)
    cfg = max(trials, key=lambda r:r["score"])
    Path("neural-locked.json").write_text(json.dumps(cfg))
    center = x[dev].mean(0)
    sample = np.load("sample-visual.npy")[:, :, 0]
    z = project(np.concatenate((x, sample)).transpose(1, 0, 2), center)
    weights = dict(center=center)
    results = []
    for seed in (112, 991):
        net = optimize(z[dev], y[dev], seed, cfg["width"], cfg["epochs"])
        for key, w in net.state_dict().items():
            weights[str(seed)+"-"+key] = w.detach().cpu().numpy()
        with torch.no_grad():
            results.append(net(torch.as_tensor(z, device="cuda") * 12).cpu().numpy())
    scores = np.mean(results, axis=0)
    pred = scores[test].argmax(1)
    np.savez_compressed("neural.npz", **weights)
    Path("neural.json").write_text(json.dumps(dict(selected=cfg, trials=trials, fits=60,
        candidate=metrics(y[test], pred, d[test]), candidate_pred=pred.tolist(),
        sample=scores[len(x):].tolist())))
    print("finished")


if __name__ == "__main__":
    main()
