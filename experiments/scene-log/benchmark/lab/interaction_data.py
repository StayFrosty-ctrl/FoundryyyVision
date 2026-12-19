"""Prepare verified research videos and grouped folds outside the checkout."""
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
from corpus import digest, FILES
from interaction_views import clips, motion


def prepare():
    from research_inputs import tv
    for name in ("1.zip", "2.zip", "tv.tgz"):
        if digest(name) != FILES[name][1]:
            raise ValueError(name)
    tv(Path("."))
    for i in (1, 2):
        with ZipFile(f"{i}.zip") as archive:
            for k in range(i * 10 - 9, i * 10 + 1):
                file = f"seq{k}.avi"
                Path(file).write_bytes(archive.read(file))
    files = sorted(Path("tv").glob("*.avi"))
    paths = files + [Path(f"seq{k}.avi") for k in range(1, 21)]
    if len({digest(file) for file in paths}) != 320:
        raise ValueError("Repeated footage")
    Path("tv-order.json").write_text(json.dumps([file.stem for file in files]))


def samples():
    rows = json.loads(Path("contact-windows.json").read_text())
    for name in dict.fromkeys(r["video"] for r in rows):
        if name == "campus":
            continue
        ids = [i for i, r in enumerate(rows) if r["video"] == name]
        yield ids, clips(name + ".avi", [rows[i] for i in ids])
    for i, name in enumerate(json.loads(Path("tv-order.json").read_text()), len(rows)):
        yield [i], clips(Path("tv", name + ".avi"), [{}], standalone=True)


if __name__ == "__main__":
    from scene_train import manifest
    prepare()
    y, f, domain = manifest()
    # Remove all campus and ambiguous rows before any fitting.
    a = np.zeros((len(f), 3, 3, 64), np.float32)
    for ids, views in samples():
        for i, x in zip(ids, views, strict=True):
            a[i] = motion(x)
        if ids[0] % 25 == 0:
            print(ids[0], flush=True)
    np.savez_compressed("motion-data.npz", x=a, y=y, f=f, domain=domain)
