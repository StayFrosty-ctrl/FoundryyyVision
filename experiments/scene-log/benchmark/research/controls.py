"""Counterfactual checks for false greetings on static frames of candidate clips."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from pair_review import CROSS_CHECK, classify, fingerprint
from paired_frames import load_crop
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def controls(directory, reports):
    seen = set()
    for video in sorted(Path(directory).glob("*")):
        name = fingerprint(video)
        if name in seen:
            continue
        seen.add(name)
        report = json.loads((Path(reports) / (name + ".json")).read_text())
        assert report["video_sha256"] == name
        cap = cv2.VideoCapture(str(video))
        for r in report["candidates"]:
            if r["answer"] != "handshake":
                continue
            clip = load_crop(cap, r)
            still = np.repeat(clip[8:9], 16, axis=0)
            variants = [clip, still, clip[::-1].copy(), clip[[0, 8] * 8]]
            answers = classify(processor, model, variants)
            checks = classify(processor, model, variants, CROSS_CHECK)
            print(
                json.dumps(dict(video=video.name, t=r["t"], answers=answers, checks=checks)), flush=True
            )
        cap.release()


if __name__ == "__main__":
    processor = AutoProcessor.from_pretrained(sys.argv[1], local_files_only=True)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            sys.argv[1], local_files_only=True, use_safetensors=True, dtype=torch.float16
        )
        .to("cuda")
        .eval()
    )
    for folder, reports in zip(sys.argv[2::2], sys.argv[3::2], strict=True):
        controls(folder, reports)
