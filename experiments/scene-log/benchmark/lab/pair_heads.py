"""Score fresh automatic pair proposals using the frozen lab configurations."""
from pathlib import Path
import json
import argparse
import cv2
import torch
import numpy as np
from paired_frames import crops, has_temporal_evidence
from encode import embed
from motion_gate import predict
from corpus import digest
from report import RESULTS, read

LABELS = ("handshake", "hug", "kick", "point", "punch", "push", "high five", "kiss", "other")
PREFIXES = {"pair": "", "alt-pair": "alt-", "joint": "joint/"}


@torch.inference_mode()
def annotate(video, report, folder, encoders):
    if report["video_sha256"] != digest(video):
        raise ValueError("Wrong pairs")
    manifest = dict(reversed(s.split()) for s in (RESULTS / "manifest.sha256").read_text().splitlines())
    heads = {}
    for name, prefix in PREFIXES.items():
        run = read(name + "-result")["winner"]
        cfg = run["cfg"]
        functions = []
        for seed in (cfg["seed"], 2419):
            path = prefix + f"pair-{seed}.safetensors"
            if digest(folder / path) != manifest[path]:
                raise ValueError("Wrong pair checkpoint")
            functions.append(predict(str(folder / path), cfg, 9))
        heads[name] = functions, run["best"]["cut"]
    rows = report["candidates"]
    cap = cv2.VideoCapture(str(video.resolve()))
    try:
        for first in range(0, len(rows), 8):
            group = rows[first:first + 8]
            clips = crops(cap, group)
            x = np.stack([[cv2.resize(frame, (256, 256)) for frame in clip] for clip in clips])
            data = {}
            for key, kind in (("pair", "kin"), ("alt-pair", "jepa")):
                a, b = [embed(encoders[kind], x, "clean", flip, kind == "jepa") for flip in (False, True)]
                data[key] = ((a + b) / 2).half().float()
            a, b = data.values()
            data["joint"] = torch.cat([a[:, :768], b[:, :1024], a[:, 768:], b[:, 1024:]], 1)
            for name, (functions, cut) in heads.items():
                probs = torch.stack([fn(data[name]) for fn in functions]).mean(0).cpu().numpy()
                for event, clip, p in zip(group, clips, probs, strict=True):
                    if not has_temporal_evidence(clip):
                        continue
                    label = LABELS[p.argmax()]
                    margin = float(np.diff(np.sort(p)[-2:])[0])
                    result = dict(label=label, margin=margin, verified=False,
                                  review=label != "other" and margin >= cut)
                    event.setdefault("pair_heads", {})[name] = result
                    if name == "joint":
                        event["temporal_action"] = result
    finally:
        cap.release()
    if report["video_sha256"] != digest(video):
        raise ValueError("File changed")


if __name__ == "__main__":
    from infer import load_models
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "report", "weights", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    data = json.loads(args.report.read_text())
    annotate(args.video, data["pairs"], args.weights, load_models(args.weights)[2])
    with args.output.open("x") as out:
        json.dump(data, out, allow_nan=False)
