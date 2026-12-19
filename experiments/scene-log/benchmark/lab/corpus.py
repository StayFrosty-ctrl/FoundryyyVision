"""Fixed public data revisions and source-grouped development partitions."""

import hashlib
import re
import zipfile
from collections import Counter
from pathlib import Path

HF = "https://huggingface.co/"
FILES = {
    "hmdb.zip": (
        HF
        + "datasets/innat/HMDB51/resolve/abba17dd83623b62e62229f5b5185f6d98acc2b1/hmdb51_org.zip",
        "4f988a3de7166ce7d9037fc74c4b41c71bbe4e21b2ee5993d5f7071020ce4fce",
    ),
    "ucf.zip": (
        HF
        + "datasets/quchenyuan/UCF101-ZIP/resolve/04d4e5ca1dc93606cb58752b0c08331e598743a4/UCF-101.zip",
        "eb77e54dfafd9c77e7b086f5e5ef7738cabd16a701b3f5c301a1f6c81fc4756e",
    ),
    "splits.zip": (
        HF
        + "datasets/quchenyuan/UCF101-ZIP/resolve/04d4e5ca1dc93606cb58752b0c08331e598743a4/UCF101TrainTestSplits-RecognitionTask.zip",
        "5c0d1a53b8ed364a2ac830a73f405e51bece7d98ce1254fd19ed4a36b224bd27",
    ),
    "kin/config.json": (
        HF
        + "MCG-NJU/videomae-base-finetuned-kinetics/resolve/488eb9a0565f257b32866000305c8178965eb9f6/config.json",
        "6d3c7afb3d1430fa478757425cc9be2fcc50a17bfbf58921e8a9e65bb3b5c568",
    ),
    "kin/model.safetensors": (
        HF
        + "MCG-NJU/videomae-base-finetuned-kinetics/resolve/488eb9a0565f257b32866000305c8178965eb9f6/model.safetensors",
        "065cfde56f97671da4d196e1a3a6d3cf9304dcad92eb671e3632a6c6cdd04f73",
    ),
    "tv.tgz": (
        "https://www.robots.ox.ac.uk/~alonso/data/tv_human_interactions_videos.tar.gz",
        "307481596e8e8346a1a9332e89343fead19f664c038f3c196a2cb576b34d97dd",
    ),
    "1.zip": (
        "https://cvrc.ece.utexas.edu/SDHA2010/videos/competition_1/ut-interaction_set1.zip",
        "172965ce7208704165448c6d8890d9853e9fee96ffc7e06036bb0ea1b6c29b2f",
    ),
    "2.zip": (
        "https://cvrc.ece.utexas.edu/SDHA2010/videos/competition_1/ut-interaction_set2.zip",
        "8c79287321b2aaa0d0a348e9994fd3a9442fafce1f1ac1c8b28a7deef545e07e",
    ),
}


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fold(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) % 10


def index(name, archive, splits="splits.zip"):
    if name == "ucf":
        with zipfile.ZipFile(splits) as f:
            test = {
                l.decode().split()[0]
                for l in f.read("ucfTrainTestlist/testlist01.txt").splitlines()
            }
    rows = []
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            key = entry.filename
            if not key.endswith(".avi"):
                continue
            if entry.file_size > 10_000_000:
                raise ValueError(key)
            label = key.split("/")[-2]
            if name == "ucf":
                group = re.sub(r"_c[0-9]+[.]avi$", "", key)
                split = (
                    "test"
                    if key.removeprefix("UCF-101/") in test
                    else "val"
                    if fold(group) < 2
                    else "train"
                )
            else:
                stem = Path(key).stem
                group = stem.rsplit("_" + label + "_", 1)[0].lower().strip("_")
                group = re.sub("_[0-9]+$", "", group)
                split = "test" if fold(group) < 2 else "val" if fold(group) < 4 else "train"
            rows.append(
                dict(
                    key=key,
                    label=label,
                    group=group,
                    split=split,
                    signature=(entry.CRC, entry.file_size),
                )
            )
    # Remove every copy of byte-identical candidates, including conflicting labels.
    totals = Counter(r["signature"] for r in rows)
    rows = [r for r in rows if totals[r["signature"]] == 1]
    if name == "ucf":
        labels = {r["label"] for r in rows}
        val = set()
        for k in labels:
            groups = {r["group"] for r in rows if r["label"] == k and r["split"] != "test"}
            val.update(sorted(groups, key=lambda g: hashlib.sha256(g.encode()).digest())[:3])
        for r in rows:
            if r["split"] != "test":
                r["split"] = "val" if r["group"] in val else "train"
    parts = {}
    for r in rows:
        if parts.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError("Source split leakage")
    return sorted(rows, key=lambda r: r["key"])
