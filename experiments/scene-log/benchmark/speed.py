"""Measure warm decode and batched generation separately, compare classifications to serial."""

import json
import time
from pathlib import Path

import cv2
import torch
from pair_review import classify
from paired_frames import crops
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

processor = AutoProcessor.from_pretrained("qwen", local_files_only=True)
model = (
    Qwen3VLForConditionalGeneration.from_pretrained(
        "qwen", local_files_only=True, use_safetensors=True, dtype=torch.float16
    )
    .to("cuda")
    .eval()
)
cv2.setNumThreads(1)
paths = [Path("web/sample.mp4"), *sorted(Path("full").glob("*.avi"))]
for size in [1, 4, 8]:
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    output = []
    seconds = 0
    for path in paths:
        events = json.loads(Path(path.stem + ".pairs").read_text())
        cap = cv2.VideoCapture(str(path))
        for offset in range(0, len(events), size):
            group = events[offset : offset + size]
            a = time.monotonic()
            images = crops(cap, group)
            seconds += time.monotonic() - a
            answers = classify(processor, model, images)
            for r, answer in zip(group, answers, strict=True):
                output.append(dict(video=path.stem, **r, answers=[answer]))
        cap.release()
        print(size, path, len(output), flush=True)
    result = dict(
        size=size,
        seconds=time.monotonic() - start,
        decode=seconds,
        peak=torch.cuda.max_memory_allocated(),
    )
    print(json.dumps(result), flush=True)
    Path("batch" + str(size) + ".crops").write_text("".join(json.dumps(e) + "\n" for e in output))
