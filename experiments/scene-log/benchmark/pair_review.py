"""Generate a hash-bound review file using a local YOLO detector, RTMPose-t and Qwen3-VL.
Run from experiments/scene-log with local trusted model files and Node 20+.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import torch
from paired_frames import crops, has_temporal_evidence
from proposals import propose
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from video_scan import DIGEST, MEDIUM, DIGESTS, net, scan


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


PRIMARY = (
    "What is the primary interaction of the central pair? Reply with exactly one word "
    "from handshake, hug, kick, point, punch, push, passing, standing, unknown."
)

CROSS_CHECK = "Choose the most visible event between the two central people. A: they extend hands toward each other, briefly clasp hands and release in greeting. B: people remain seated or stationary without a visible new greeting. C: people walk past or stand near one another. D: other contact, object handling, unclear or obstructed. Reply only A, B, C or D."


def classify(processor, model, clips, question=PRIMARY, span=3):
    message = [
        {
            "role": "user",
            "content": [{"type": "video", "video": "clip"}, {"type": "text", "text": question}],
        }
    ]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[prompt] * len(clips),
        videos=list(clips),
        do_sample_frames=False,
        video_metadata=[
            dict(fps=16 / span, frames_indices=list(range(16)), total_num_frames=16, duration=span)
            for _ in clips
        ],
        return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        tokens = model.generate(
            **inputs, max_new_tokens=8 if question == PRIMARY else 4, do_sample=False
        )
    return [
        text.strip().lower()
        for text in processor.batch_decode(
            tokens[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
    ]


def analyze(path, observations, processor, model, batch_size, deep_review=False):
    playback = []
    if observations.get("dense"):
        from gestures import dense_review

        candidates, playback, observations["gestures"] = dense_review(observations)
    else:
        candidates = propose(observations, playback)
    if len(observations["frames"]) < 2:
        for event in candidates:
            event.update(answer="insufficient_motion", verified=False)
        return candidates, playback
    cap = cv2.VideoCapture(str(path.resolve()))
    try:
        for start in range(0, len(candidates), batch_size):
            group = candidates[start : start + batch_size]
            clips = crops(cap, group)
            valid = [has_temporal_evidence(clip) for clip in clips]
            for event, ok in zip(group, valid, strict=True):
                if not ok:
                    event.update(answer="insufficient_motion", verified=False)
            if not any(valid):
                continue
            active = [e for e, ok in zip(group, valid, strict=True) if ok]
            answers = classify(processor, model, clips[valid])
            for event, answer in zip(active, answers, strict=True):
                event.update(answer=answer, verified=False)
                if answer == "handshake":
                    # Different crops of one event are correlated, never treat this as a probability.
                    event["checks"] = []
                    for seconds, zoom in [(3, 1), (4, 1.25), (2, 0.8)]:
                        view = crops(cap, [event], seconds, zoom)
                        vote = (
                            classify(processor, model, view, CROSS_CHECK, seconds)[0].upper()
                            if has_temporal_evidence(view[0])
                            else "?"
                        )
                        event["checks"].append(vote if vote in ("A", "B", "C", "D") else "?")
            if deep_review:
                negatives = [e for e in active if e["answer"] != "handshake"]
                if not negatives:
                    continue
                for event in negatives:
                    event["secondary"] = []
                for seconds, zoom in [(3, 1), (4, 1.25), (2, 0.8)]:
                    views = crops(cap, negatives, seconds, zoom)
                    votes = classify(processor, model, views, CROSS_CHECK, seconds)
                    for event, view, vote in zip(negatives, views, votes, strict=True):
                        event["secondary"].append(
                            vote.upper() if has_temporal_evidence(view) else "?"
                        )
                for event in negatives:
                    if event["secondary"] == ["A"] * 3:
                        event["review_contact"] = True
    finally:
        cap.release()
    return candidates, playback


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
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--detector", choices=list(DIGESTS), default="YOLO11n")
    parser.add_argument("--pose", required=True, type=Path)
    parser.add_argument("--yolo", required=True, type=Path)
    parser.add_argument("--qwen", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8], default=1)
    parser.add_argument("--holder-head", type=Path, help="Optional locally trained holding head")
    parser.add_argument("--dinov2", type=Path, help="Local frozen encoder for holder inference")
    args = parser.parse_args()
    if bool(args.holder_head) != bool(args.dinov2):
        parser.error("Holder review requires both --holder-head and --dinov2")
    if args.output.exists() or not args.video.is_file():
        parser.error("Use an existing video and a new report path")
    os.environ["HF_HUB_OFFLINE"] = "1"
    cv2.setNumThreads(1)
    torch.cuda.init()
    started = time.monotonic()
    digest = fingerprint(args.video)
    detector = net(str(args.yolo), DIGESTS[args.detector])
    pose = net(str(args.pose), MEDIUM if args.dense else DIGEST)
    data = scan(
        args.video.resolve(), detector, pose, hz=10 if args.dense else 4, support_pose=args.dense
    )
    transfers = []
    if args.holder_head:
        from holder_model import Holder
        from holder_review import holders

        _, transfers = holders(
            args.video.resolve(), data, detector, Holder(args.dinov2, args.holder_head)
        )
    del detector, pose
    scanned = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.qwen, local_files_only=True)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            args.qwen, local_files_only=True, use_safetensors=True, dtype=torch.float16
        )
        .to("cuda")
        .eval()
    )
    candidates, playback = analyze(
        args.video, data, processor, model, args.batch_size, args.deep_review
    )
    if digest != fingerprint(args.video):
        raise ValueError("Video changed during analysis")
    report = dict(
        schema="pair-review-v1",
        detections=data["detections"],
        video_sha256=digest,
        duration=data["duration"],
        model="Qwen3-VL",
        detector=args.detector,
        pose="RTMPose-m" if args.dense else "RTMPose-t",
        cadence=data["cadence"],
        gestures=data.get("gestures", []),
        scan_seconds=scanned - started,
        elapsed_seconds=time.monotonic() - started,
        candidates=candidates,
        tracks=playback,
        transfers=transfers,
    )
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print(
        "Analyzed",
        len(candidates),
        "pair windows in",
        round(report["elapsed_seconds"], 2),
        "seconds",
    )


if __name__ == "__main__":
    main()
