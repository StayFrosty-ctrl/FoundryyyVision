"""Read only failed decodes to EOF and recover samples using the observed frame count."""

import cv2
import json
from pathlib import Path
import numpy as np

cv2.setNumThreads(1)


def recover(p):
    cap = cv2.VideoCapture(str(p), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    a = []
    try:
        while len(a) < 5000:
            ok, f = cap.read()
            if not ok:
                break
            a.append(cv2.resize(f, (192, 192))[:, :, ::-1])
    finally:
        cap.release()
    if len(a) < 4 or len(a) == 5000:
        raise ValueError(p)
    return np.stack([a[i] for i in np.rint(np.linspace(0, len(a) - 1, 16)).astype(int)])


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    rows = json.loads(root.with_suffix(".json").read_text())
    for batch in sorted(root.glob("*.npy")):
        a = np.load(batch, mmap_mode="r+")
        failed = []
        for j in range(len(a)):
            idx = int(batch.stem) + j
            if rows[idx].get("skip") or not a[j].any():
                a[j] = recover(root / f"{idx}.avi")
                rows[idx].pop("skip", None)
                rows[idx]["recovered"] = True
                failed.append(idx)
        if failed:
            a.flush()
            for base in ("features", "jfeatures"):
                for v in (Path(base) / root).glob("*"):
                    (v / batch.name).unlink(missing_ok=True)
                    (v / batch.with_suffix(".lock").name).unlink(missing_ok=True)
    root.with_suffix(".json").write_text(json.dumps(rows))
    print("recovered", sum(r.get("recovered", False) for r in rows), flush=True)
