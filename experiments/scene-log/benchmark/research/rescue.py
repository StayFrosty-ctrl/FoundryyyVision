"""Diagnostic only. Estimate the cost in extra flags when checking first-pass negatives."""

import json
import sys
from pathlib import Path

import cv2
import torch
from pair_review import CROSS_CHECK, classify, fingerprint
from paired_frames import crops, has_temporal_evidence
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

processor = AutoProcessor.from_pretrained(sys.argv[1], local_files_only=True)
model = (
    Qwen3VLForConditionalGeneration.from_pretrained(
        sys.argv[1], local_files_only=True, use_safetensors=True, dtype=torch.float16
    )
    .to("cuda")
    .eval()
)
for path in sorted(Path("diagnostics").glob("*.mp4")):
    cap = cv2.VideoCapture(str(path))
    events = json.loads(Path("challenges", fingerprint(path) + ".json").read_text())["candidates"]
    events = [e for e in events if e["answer"] not in ("insufficient_motion", "handshake")]
    for i in range(0, len(events), 4):
        batch = events[i : i + 4]
        for e in batch:
            e["views"] = []
        for span, zoom in [(3, 1), (4, 1.25), (2, 0.8)]:
            clips = crops(cap, batch, span, zoom)
            for e, clip, a in zip(
                batch, clips, classify(processor, model, clips, CROSS_CHECK, span), strict=True
            ):
                e["views"].append(a if has_temporal_evidence(clip) else "?")
        for e in batch:
            print(json.dumps(dict(video=path.name, **e)), flush=True)
    cap.release()
