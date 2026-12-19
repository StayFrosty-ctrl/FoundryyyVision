"""Package experimental classifiers and frozen sample features in the private player."""
from pathlib import Path
import argparse
import json
import numpy as np
from interaction_fit import LABELS
from interaction_score import compare, read_model, neural_logits
from interaction_views import clips
from corpus import digest


def pack(folder, web):
    dest = web / "ensemble"
    manifest = dest / "sample.json"
    meta = json.loads(manifest.read_text())
    rows = meta["pairs"]["candidates"]
    windows = json.loads((folder / "windows.json").read_text())
    report = json.loads((folder / "neural.json").read_text())
    if (digest(web / "sample.mp4") != windows["sha"] or windows["sha"] != meta["video_sha256"]
            or windows["rows"] != [{k:r[k] for k in ("t","x","y","scale")} for r in rows]):
        raise ValueError("Wrong recording or pair order")
    released = json.loads(Path(__file__).with_name("interaction_release.json").read_text())
    models = {k: read_model(folder/(k+".npz"), sha) for k, sha in released["weights"].items()}
    spatial = np.load(folder/"sample-visual.npy")
    views = clips(web/"sample.mp4", rows)
    if not np.allclose(report["sample"], neural_logits(models["neural"], spatial), atol=1e-4):
        raise ValueError("Inconsistent GPU model")
    compare(rows, views, spatial, models, released["cut"])
    a, b = models["multiview"], models["neural"]
    assert json.loads(str(a["config"]))["mask"] == dict(views=[0,1,2],visual=True,flow=False,change=False)
    assert np.allclose(a["center"], b["center"].ravel())
    weights = [b["center"], a["weights"].T, a["bias"]]
    for seed in ("112-", "991-"):
        weights += [b[seed+key] for key in ("1.weight","1.bias","4.weight","4.bias")]
    target = dest / "interaction.bin"
    with target.open("wb") as f:
        for arr in [*weights, spatial[:, :, 0]]:
            arr.astype("<f4").tofile(f)
    meta["comparison"] = dict(sha=digest(target), labels=LABELS, cut=released["cut"],
                              ridge=json.loads(str(a["config"]))["cut"],
                              motion=[r["interaction"]["motion"] for r in rows])
    for r in rows:
        del r["interaction"], r["neural"]
    manifest.write_text(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("web", type=Path)
    pack(**vars(p.parse_args()))
