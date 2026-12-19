"""Classify the same square clips seen by the trained models."""

from reviewer import Reviewer
import sys
import time
import json
import numpy as np
from pathlib import Path

PROMPT = """Study the central participants across the whole clip. Look for a brief visible action even if movement continues. Choose one label for their clearest interaction. Use only the following labels: handshake, hug, kick, point, punch, push, high five, kiss, other. Use other for walking, proximity, unclear contact, or no matching interaction. Do not infer intent. Reply with only the label."""


def run(rank):
    reader = Reviewer()
    clips = np.load("scenes.npy", mmap_mode="r")
    for i in range(rank, len(clips), 8):
        dest = Path(f"close-{i:04d}.json")
        if dest.exists():
            continue
        t = time.monotonic()
        text = reader.ask(clips[i].copy(), PROMPT)
        record = dict(index=i, text=text, verified=False, seconds=round(time.monotonic() - t, 3))
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(record))
        tmp.replace(dest)
        print(dest, record["seconds"], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
