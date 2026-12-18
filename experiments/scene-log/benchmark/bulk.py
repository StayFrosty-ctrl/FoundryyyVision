"""Warm-worker multi-file evaluation. Writes only hash-named review reports and timings."""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import torch
from pair_review import analyze, fingerprint
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from video_scan import DIGEST, MEDIUM, DIGESTS, net, scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dense",
        action="store_true",
        help="Use medium pose at up to 10 Hz, including tracked support detections",
    )
    parser.add_argument(
        "--deep-review", action="store_true", help="Cross-check negative windows too"
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--detector", choices=list(DIGESTS), default="YOLO11n")
    parser.add_argument("--pose", required=True, type=Path)
    parser.add_argument("--yolo", required=True, type=Path)
    parser.add_argument("--qwen", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument("--holder-head", type=Path)
    parser.add_argument("--dinov2", type=Path)
    args = parser.parse_args()
    if bool(args.holder_head) != bool(args.dinov2):
        parser.error("Both --holder-head and --dinov2 are needed")
    files = sorted(
        p
        for p in args.directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    )
    if not files:
        parser.error("No supported videos")
    args.output.mkdir(mode=0o700, exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    cv2.setNumThreads(1)
    start = time.monotonic()
    torch.cuda.init()
    detector = net(str(args.yolo), DIGESTS[args.detector])
    pose = net(str(args.pose), MEDIUM if args.dense else DIGEST)
    if args.holder_head:
        from holder_model import Holder
        from holder_review import holders

        head = Holder(args.dinov2, args.holder_head)
    processor = AutoProcessor.from_pretrained(args.qwen, local_files_only=True)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            args.qwen, local_files_only=True, use_safetensors=True, dtype=torch.float16
        )
        .to("cuda")
        .eval()
    )
    startup = time.monotonic() - start
    print("ready", startup, flush=True)
    records = []
    for i, path in enumerate(files):
        begin = time.monotonic()
        sha = fingerprint(path)
        dest = args.output / (sha + ".json")
        if dest.exists():
            print("Duplicate in folder", i, flush=True)
            continue
        observations = scan(
            path.resolve(), detector, pose, hz=10 if args.dense else 4, support_pose=args.dense
        )
        detected = time.monotonic()
        transfers = []
        if args.holder_head:
            _, transfers = holders(path.resolve(), observations, detector, head)
        held = time.monotonic()
        candidates, tracks = analyze(
            path, observations, processor, model, args.batch_size, args.deep_review
        )
        if fingerprint(path) != sha:
            raise ValueError("Video changed during scan")
        report = dict(
            schema="pair-review-v1",
            detections=observations["detections"],
            video_sha256=sha,
            duration=observations["duration"],
            model="Qwen3-VL",
            detector=args.detector,
            pose="RTMPose-m" if args.dense else "RTMPose-t",
            cadence=observations["cadence"],
            gestures=observations.get("gestures", []),
            tracks=tracks,
            transfers=transfers,
            candidates=candidates,
        )
        dest.write_text(json.dumps(report, allow_nan=False))
        metadata = dict(
            i=i,
            video_sha256=sha,
            duration=report["duration"],
            windows=len(candidates),
            additional=sum(bool(c.get("review_contact")) for c in candidates),
            flags=sum(c["answer"] == "handshake" for c in candidates),
            consistent=sum(c.get("checks", []).count("A") >= 2 for c in candidates),
            transfer_reviews=len(transfers),
            scan=detected - begin,
            holding=held - detected,
            judge_and_write=time.monotonic() - held,
        )
        print(json.dumps(metadata), flush=True)
        records.append(metadata)
    result = dict(
        files=records,
        startup=startup,
        wall=time.monotonic() - start,
        peak_torch=torch.cuda.max_memory_allocated(),
    )
    (args.output / "timings.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
