"""Compare against direct classification with the full vocabulary."""

import sys
import time
import json
import numpy as np
from pathlib import Path

from reviewer import Reviewer


def run(rank):
    reader = Reviewer()
    for dataset in ("hmdb", "ucf"):
        rows = json.loads(Path(dataset + ".json").read_text())
        classes = sorted(set(r["label"] for r in rows))
        prompt_text = (
            "Name the dominant visible action. Pick exactly one label from this list and output only its exact spelling. "
            + ", ".join(classes)
        )
        import random

        ids = [i for i, r in enumerate(rows) if r["split"] == "test"]
        random.Random(403).shuffle(ids)
        for i in ids[rank::8]:
            clips = np.load(f"{dataset}/{i // 96 * 96:05d}.npy", mmap_mode="r")
            dest = Path(f"zero-{dataset}-{i:05d}.json")
            if dest.exists():
                continue
            t = time.monotonic()
            text = reader.ask(clips[i % 96].copy(), prompt_text)
            record = dict(
                index=i, text=text, verified=False, seconds=round(time.monotonic() - t, 3)
            )
            tmp = dest.with_suffix(".part")
            tmp.write_text(json.dumps(record))
            tmp.replace(dest)
            print(dest, record["seconds"], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
