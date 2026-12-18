"""Apply trained temporal heads to automatic GPU proposals. Never replace primary output."""

from pathlib import Path
import json
import sys
import numpy as np
from safetensors.torch import load_file
import cv2
import torch
from paired_frames import crops, has_temporal_evidence
from interaction_features import digest, load
from scene_temporal import Net, tokens
from interaction_probe import LABELS, margin


def reviewers(folder):
    cfg = json.loads((folder / "temporal-results.json").read_text())["best"]
    if cfg["channels"] not in (768, 1536) or not 0 <= cfg["cut"] <= 1:
        raise ValueError("Invalid model")
    models = []
    for seed in (75, 928):
        net = Net(cfg["channels"]).cuda().eval()
        state = load_file(str(folder / f"temporal-{seed}.safetensors"), device="cuda:0")
        center = state.pop("center")
        spread = state.pop("spread")
        net.load_state_dict(state)
        models.append((net, center, spread))
    return models, cfg


@torch.inference_mode()
def review(cap, events, encoder, heads):
    models, cfg = heads
    for j in range(0, len(events), 6):
        batch = events[j : j + 6]
        clips = crops(cap, batch)
        raw = np.stack([[cv2.resize(f, (256, 256)) for f in clip] for clip in clips])
        z = torch.as_tensor(tokens(encoder, raw), device="cuda")[:, : cfg["channels"]]
        prediction = (
            torch.stack(
                [
                    net((z - center.squeeze(0)) / spread.squeeze(0)).softmax(-1)
                    for net, center, spread in models
                ]
            )
            .mean(0)
            .cpu()
            .numpy()
        )
        for e, clip, p, g in zip(batch, clips, prediction, margin(prediction), strict=True):
            if not has_temporal_evidence(clip):
                continue
            k = int(p.argmax())
            e["temporal_action"] = dict(
                label=LABELS[k],
                margin=float(g),
                review=bool(g >= cfg["cut"] and k != 8),
                verified=False,
            )


def run(path, report, encoder, heads):
    if report["schema"] != "pair-review-v1" or digest(path) != report["video_sha256"]:
        raise ValueError("Wrong report")
    cap = cv2.VideoCapture(str(path.resolve()))
    try:
        review(cap, report["candidates"], encoder, heads)
    finally:
        cap.release()
    if report["video_sha256"] != digest(path):
        raise ValueError("Changed video")
    return report


if __name__ == "__main__":
    video, report, weights, kin, out = map(Path, sys.argv[1:])
    result = run(video, json.loads(report.read_text()), load("kin", kin), reviewers(weights))
    result["temporal_sha256"] = [
        digest(weights / f"temporal-{seed}.safetensors") for seed in (75, 928)
    ]
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False)
