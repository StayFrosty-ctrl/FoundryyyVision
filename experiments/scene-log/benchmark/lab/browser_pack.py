"""Package only the post-projection temporal layers and sample activations for private use."""
import argparse
import json
from pathlib import Path
from corpus import digest
from report import RESULTS, read


def build(folder, report, destination):
    data = json.loads(report.read_text())
    cfg = read("blend-result")["winner"]["config"]
    if data["config"] != cfg or cfg["models"] != [1, 3, 5, 7] or cfg["independent"]:
        raise ValueError("Unsupported ensemble")
    expected = dict(reversed(s.split()) for s in (RESULTS / "manifest.sha256").read_text().splitlines())
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw = bytearray()
    for rank in cfg["models"]:
        path = folder / f"blend-{rank}.safetensors"
        if digest(path) != expected[path.name]:
            raise ValueError("Wrong checkpoint")
        with path.open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            buf = f.read()
        for layer in ("trunk.4", "trunk.5", "attention", "out.1"):
            for param in ("weight", "bias"):
                row = header[layer + "." + param]
                if row["dtype"] != "F32":
                    raise ValueError("Wrong dtype")
                i, j = row["data_offsets"]
                raw.extend(buf[i:j])
        x = (report.parent / f"projection-{rank}.bin").read_bytes()
        if len(x) != data["windows"] * 4096 * (3 if rank in (3, 7) else 1):
            raise ValueError("Wrong projection length")
        raw.extend(x)
    target = destination / "sample.bin"
    target.write_bytes(raw)
    fields = ("schema", "video_sha256", "windows", "duration", "config", "labels")
    meta = {k: data[k] for k in fields}
    meta["sha256"] = digest(target)
    if "pairs" in data:
        meta["pairs"] = data["pairs"]
    (destination / "sample.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "report", "destination"):
        p.add_argument(arg, type=Path)
    build(**vars(p.parse_args()))
