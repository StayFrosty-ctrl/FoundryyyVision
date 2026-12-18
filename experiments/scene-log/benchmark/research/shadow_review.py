"""Add research evidence to a hash-matched pair report without changing any decision."""

import argparse, json
from pathlib import Path
import numpy as np
import cv2
from interaction_features import load, encode, digest
from interaction_probe import LABELS, predict, margin
from paired_frames import crops, has_temporal_evidence
import torch


def evidence(scores, cutoff, event):
    label = LABELS[int(scores.argmax())]
    gap = float(margin(scores[None])[0])
    if gap < cutoff or label == "other":
        decision = "abstain"
    elif event.get("review_contact") or event["answer"] != label:
        decision = "disagree"
    else:
        decision = "agree"
    return dict(status=decision, margin=gap, verified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "report", "encoder", "head", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    data = json.loads(args.report.read_text())
    if data["schema"] != "pair-review-v1" or data["video_sha256"] != digest(args.video):
        p.error("Report and original video must match")
    with np.load(args.head, allow_pickle=False) as pack:
        params = dict(pack)
    if (
        str(params["encoder"]) != "kin"
        or int(params["blocks"]) != 3
        or params["weights"].shape != (2304, len(LABELS))
    ):
        p.error("Expected Kinetics three-block probe")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load("kin", args.encoder, device)
    cap = cv2.VideoCapture(str(args.video.resolve()))
    try:
        events = [e for e in data["candidates"] if e["answer"] != "insufficient_motion"]
        for i in range(0, len(events), 3):
            part = events[i : i + 3]
            clips = crops(cap, part)
            raw = np.stack([[cv2.resize(f, (256, 256)) for f in clip] for clip in clips])
            feat = encode(model, "kin", np.concatenate([raw, raw[:, :, :, ::-1]]))
            scores = predict(params, (feat[: len(raw)].astype(float) + feat[len(raw) :]) / 2)
            for e, clip, s in zip(part, clips, scores, strict=True):
                if has_temporal_evidence(clip):
                    e["shadow"] = evidence(s, float(params["cutoff"]), e)
    finally:
        cap.release()
    if digest(args.video) != data["video_sha256"]:
        raise ValueError("Input changed")
    data["shadow_head_sha256"] = digest(args.head)
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    main()
