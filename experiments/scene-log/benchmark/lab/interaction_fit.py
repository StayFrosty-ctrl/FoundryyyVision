"""Train multi-view action classifiers. Select by grouped out-of-fold F1, then test once."""
import json
from pathlib import Path
import numpy as np

LABELS = ("handshake", "hug", "kick", "point", "punch", "push", "high five", "kiss", "other")
SETS = {"ut": (0, 1, 2, 3, 4, 5, 8), "tv": (0, 1, 6, 7, 8)}


def metrics(y, pred, domains):
    result = {}
    for site, ids in SETS.items():
        subset = domains == site
        a, b = y[subset], pred[subset]
        matrix = np.zeros((9, 9), dtype=int)
        np.add.at(matrix, (a, b), 1)
        f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))
        result[site] = dict(total=len(a), correct=int(matrix.trace()), f1=float(f1[list(ids)].mean()),
                            false_alerts=int(((b != 8) & (a == 8)).sum()),
                            missed_actions=int(((b == 8) & (a != 8)).sum()), matrix=matrix.tolist())
    return result


def design(flow, spatial, mask):
    blocks = []
    for view in mask["views"]:
        if mask["flow"]:
            a = flow[:, view].reshape(len(flow), -1)
            blocks.append(np.sign(a) * np.sqrt(np.abs(a)))
        if mask["visual"]:
            z = spatial[:, view]
            blocks.append(z[:, 0])
            if mask["change"]:
                blocks.append(z[:, 1])
    return blocks


def project(blocks, mean):
    scaled = []
    for x, center in zip(blocks, mean, strict=True):
        z = x - center
        scaled.append(z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6))
    return np.concatenate(scaled, 1) / np.float32(np.sqrt(len(scaled)))


def configs(visual):
    for views in ([0], [1], [0, 1, 2]):
        for flow, change in ([(True, False)] if not visual else
                             [(False, False), (False, True), (True, False), (True, True)]):
            yield dict(views=views, flow=flow, change=change, visual=visual)


def train(flow, spatial, y, folds, domains, output):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = np.flatnonzero(folds >= 0)
    test = np.flatnonzero((folds == -1) & (y >= 0))
    if len(dev) != 289 or len(test) != 228 or np.any(y[dev] < 0):
        raise ValueError("Invalid partition")
    ys = torch.as_tensor(y[dev], device=device, dtype=torch.long)
    choices = [(lam, balance) for lam in (.03, .2, 1., 4.) for balance in (0., .65)]
    records = []
    for mask in configs(spatial is not None):
        # Never send evaluation observations to the optimizer.
        blocks = design(flow[dev], spatial[dev] if spatial is not None else None, mask)
        xs = [torch.as_tensor(b, dtype=torch.float32, device=device) for b in blocks]
        scores = torch.zeros(len(choices), len(dev), 9, device=device)
        for k in range(5):
            train_ids = torch.as_tensor(folds[dev] != k, device=device)
            columns = [F.normalize(x - x[train_ids].mean(0), dim=1, eps=1e-6) for x in xs]
            z = torch.cat(columns, 1) / len(xs)**.5
            x, target = z[train_ids], ys[train_ids]
            gram, query = x @ x.T, z[~train_ids] @ x.T
            one = F.one_hot(target, 9).float()
            base = len(x) / (9 * target.bincount(minlength=9)[target].float())
            for index, (lam, balance) in enumerate(choices):
                weight = base ** balance
                bias = (one * weight[:, None]).sum(0) / weight.sum()
                coef = torch.linalg.solve(gram + torch.diag(lam / weight), one - bias)
                scores[index, ~train_ids] = query @ coef + bias
        for logits, (lam, balance) in zip(scores.cpu().numpy(), choices):
            stats = metrics(y[dev], logits.argmax(1), domains[dev])
            quality = np.mean([v["f1"] for v in stats.values()])
            margin = np.sort(logits, axis=1)
            cut = float(np.quantile(margin[:, -1] - margin[:, -2], .2))
            records.append(dict(mask=mask, lam=lam, balance=balance, score=float(quality), cut=cut))
    best = max(records, key=lambda r: r["score"])
    baseline = max([r for r in records if r["mask"]["views"] == [0] and
                    not r["mask"]["change"] and (spatial is None or not r["mask"]["flow"])],
                   key=lambda r: r["score"])
    info = dict(device=device, configs=records, selected=best, baseline=baseline,
                fits=len(records)*5, train=len(dev), test=len(test))
    Path(output+"-locked.json").write_text(json.dumps(info))
    for name, cfg in (("reference", baseline), ("candidate", best)):
        blocks = design(flow, spatial, cfg["mask"])
        means = [x[dev].mean(0) for x in blocks]
        z = project(blocks, means)
        x = torch.as_tensor(z[dev], device=device)
        one = F.one_hot(ys, 9).float()
        weight = (len(dev) / (9 * ys.bincount(minlength=9)[ys].float())) ** cfg["balance"]
        bias = (one * weight[:, None]).sum(0) / weight.sum()
        w = x.T @ torch.linalg.solve(x @ x.T + torch.diag(cfg["lam"] / weight), one - bias)
        weights, bias = w.cpu().numpy(), bias.cpu().numpy()
        logits = z[test] @ weights + bias
        pred = logits.argmax(1)
        info[name] = metrics(y[test], pred, domains[test])
        info[name+"_pred"] = pred.tolist()
        if name == "candidate":
            np.savez_compressed(output+".npz", weights=weights, bias=bias, config=json.dumps(cfg),
                                center=np.concatenate(means))
    info.update(truth=y[test].tolist(), domains=domains[test].tolist())
    Path(output+".json").write_text(json.dumps(info, allow_nan=False))
    print(output, device, best, [v["correct"] for v in info["candidate"].values()], flush=True)


if __name__ == "__main__":
    import sys
    a = np.load("motion-data.npz")
    use_video = "--video" in sys.argv
    train(a["x"], np.load("visual.npy") if use_video else None,
          a["y"], a["f"], a["domain"], "multiview" if use_video else "flow")
