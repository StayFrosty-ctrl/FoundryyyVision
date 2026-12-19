"""Inference on automatically proposed pairs. A candidate never confirms an event."""
from pathlib import Path
import hashlib
import json
import numpy as np
from interaction_fit import LABELS, design, project
from interaction_views import clips, motion
from paired_frames import has_temporal_evidence


def read_model(path, expected_sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("Interaction checkpoint mismatch")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def apply(model, flow, spatial):
    cfg = json.loads(str(model["config"]))
    columns = design(flow, spatial, cfg["mask"])
    edges = np.cumsum([c.shape[1] for c in columns])
    centers = np.split(model["center"], edges[:-1])
    z = project(columns, centers)
    scores = z @ model["weights"] + model["bias"]
    if not np.isfinite(scores).all() or scores.shape != (len(flow), len(LABELS)):
        raise ValueError("Invalid action scores")
    return scores, cfg["cut"]


def predict(rows, views, model, spatial=None):
    if not rows:
        return
    mask = json.loads(str(model["config"]))["mask"]
    flow = np.stack([motion(x) for x in views]) if mask["flow"] else np.zeros((len(rows), 0))
    scores, cutoff = apply(model, flow, spatial)
    for row, clip, votes in zip(rows, views, scores, strict=True):
        valid = has_temporal_evidence(clip[0]) and has_temporal_evidence(clip[1])
        order = votes.argsort()
        best, alt = order[-1], order[-2]
        gap = float(votes[best] - votes[alt])
        row["interaction"] = dict(label=LABELS[best] if valid else "unknown",
                                  alternate=LABELS[alt] if valid else "unknown",
                                  margin=gap, threshold=cutoff, motion=valid, verified=False,
                                  review=bool(valid and best != 8 and gap >= cutoff))


def attach(path, report, encoder, folder):
    config = Path(__file__).with_name("interaction_release.json")
    if not config.exists():
        return
    info = json.loads(config.read_text())
    if not all((folder / (k + ".npz")).is_file() for k in info["weights"]):
        report["interaction_status"] = "comparison checkpoints unavailable"
        return
    models = {k: read_model(folder / (k+".npz"), sha) for k, sha in info["weights"].items()}
    rows = report["candidates"]
    from interaction_encode import visual
    for i in range(0, len(rows), 32):
        batch = rows[i:i+32]
        views = clips(path, batch)
        compare(batch, views, visual(encoder, views), models, info["cut"])
    report["interaction_status"] = info["mode"]


def neural_logits(model, spatial):
    from math import erf
    x = project(spatial[:, :, 0].transpose(1, 0, 2), model["center"]) * 12
    scores = []
    for seed in ("112-", "991-"):
        z = x @ model[seed+"1.weight"].T + model[seed+"1.bias"]
        z = .5 * z * (1 + np.vectorize(erf)(z / np.sqrt(2)))
        scores.append(z @ model[seed+"4.weight"].T + model[seed+"4.bias"])
    return np.mean(scores, axis=0)


def compare(rows, v, spatial, models, cutoff):
    predict(rows, v, models["multiview"], spatial)
    for r, scores in zip(rows, neural_logits(models["neural"], spatial), strict=True):
        valid = r["interaction"]["motion"]
        order = scores.argsort()
        best = order[-1]
        margin = float(scores[best] - scores[order[-2]])
        r["neural"] = dict(label=LABELS[best] if valid else "unknown", motion=valid,
                           margin=margin, threshold=cutoff, verified=False,
                           review=bool(valid and best != 8 and margin >= cutoff))
