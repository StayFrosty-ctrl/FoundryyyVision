"""Apply the saved temporal ensemble to a local constant-rate video in overlapping chunks."""

from pathlib import Path
import argparse
import time
import json
import numpy as np
from corpus import digest
from report import read, RESULTS


def chunks(video):
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 1 <= fps <= 120:
            raise ValueError("Expected 1–120 fps constant-rate footage")
        # Keep 2 s of context on both sides and use absolute times for frame rounding.
        start = base = 0
        buf = []
        done = False
        while not done:
            while base + len(buf) < (start + 10) * fps:
                ok, frame = cap.read()
                if not ok:
                    done = True
                    break
                buf.append(cv2.resize(frame, (320, 224))[:, :, ::-1])
            duration = (base + len(buf)) / fps
            times = np.arange(start + 0.25, duration if done else start + 8, 0.5)
            if len(times):
                yield np.stack(buf), times, fps, base, duration
            start += 8
            cut = max(0, int((start - 2) * fps) - base)
            buf = buf[cut:]
            base += cut
    finally:
        cap.release()


def load_models(folder, capture=None):
    import torch
    from interaction_features import load
    from motion_gate import predict

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    meta = read("dense-result")
    cfg = read("blend-result")["winner"]["config"]
    expected = {
        s: h
        for h, s in (
            line.split() for line in (RESULTS / "manifest.sha256").read_text().splitlines()
        )
    }
    encoders = {}
    heads = []
    for rank in cfg["models"]:
        params = meta["runs"][rank]["config"]
        kind = params["encoder"]
        if kind not in encoders:
            encoders[kind] = load(kind, folder / kind)
        name = f"blend-{rank}.safetensors"
        if digest(folder / name) != expected[name]:
            raise ValueError("Wrong checkpoint")
        hook = capture(rank) if capture else None
        heads.append((params, predict(str(folder / name), params, 7, hook)))
    return meta["labels"], cfg, encoders, heads


def run(video, folder, *, loaded=None):
    import torch
    from grid import windows
    from encode import embed
    from suppression import peaks

    labels, cfg, encoders, heads = loaded or load_models(folder)
    started = time.perf_counter()
    sha = digest(video)
    torch.cuda.reset_peak_memory_stats()
    times = []
    scores = []
    with torch.inference_mode():
        for frames, t, fps, base, duration in chunks(video):
            data = {}
            for kind, net in encoders.items():
                reps = []
                for span in (1.0, 2.0, 3.5):
                    tiles = list(windows(frames, t, fps, span, base))
                    batches = [
                        embed(net, np.concatenate(tiles[i : i + 3]), "clean", jepa=kind == "jepa")
                        .half()
                        .float()
                        for i in range(0, len(t), 3)
                    ]
                    x = torch.cat(batches).reshape(len(t), 4, -1, 8)
                    reps.append(torch.cat([x[:, 0], x[:, 1:, : x.shape[2] // 2].amax(1)], 1))
                data[kind] = reps
            outputs = []
            for model, fn in heads:
                reps = data[model["encoder"]]
                k = model["duration"]
                outputs.append(
                    torch.stack([fn(a) for a in (reps if k == 3 else [reps[k]])]).mean(0)
                )
            scores.append(torch.stack(outputs).double().mean(0).cpu().numpy())
            times.extend(t)
    if not times:
        raise ValueError("No video windows")
    if digest(video) != sha:
        raise ValueError("File changed")
    probabilities = np.concatenate(scores)
    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid model output")
    found = peaks(
        probabilities,
        np.ones(len(times)),
        np.array(times),
        cfg["cut"],
        cfg["spacing"],
        cfg["independent"],
    )
    return dict(
        schema="temporal-scan-v1",
        video_sha256=sha,
        duration=duration,
        windows=len(times),
        labels=labels + ["background"],
        config=cfg,
        probabilities=probabilities.tolist(),
        gpu=torch.cuda.get_device_name(),
        scan_seconds=round(time.perf_counter() - started, 3),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        alerts=[
            dict(label=labels[i], t=t, score=p, verified=False)
            for _, i, t, p in sorted(found, key=lambda a: a[2])
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.video, args.weights)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
