"""Prepare public research inputs in a new private workspace. Run after reviewing dataset terms."""

import argparse, hashlib, json, re, tarfile
from pathlib import Path
from urllib.request import urlopen


def fetch(url, path, sha):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with (
            urlopen(url, timeout=120) as stream,
            path.with_suffix(path.suffix + ".part").open("xb") as out,
        ):
            while block := stream.read(1 << 20):
                out.write(block)
        tmp = Path(out.name)
    else:
        tmp = path
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected digest for {path}")
    if tmp != path:
        tmp.rename(path)


def tv(root):
    path = root / "tv.tgz"
    fetch(
        "https://www.robots.ox.ac.uk/~alonso/data/tv_human_interactions_videos.tar.gz",
        path,
        "307481596e8e8346a1a9332e89343fead19f664c038f3c196a2cb576b34d97dd",
    )
    dest = root / "tv"
    dest.mkdir(exist_ok=True)
    with tarfile.open(path) as archive:
        for member in archive:
            if member.isfile() and re.fullmatch(
                r"tv_human_interactions_videos/\w+\.avi", member.name
            ):
                (dest / Path(member.name).name).write_bytes(archive.extractfile(member).read())
    if len(list(dest.glob("*.avi"))) != 300:
        raise ValueError("Incomplete Oxford clips")


def cameras(root):
    manifest = json.loads(Path(__file__).with_name("camera-inputs.json").read_text())
    for row in manifest:
        path = root / row["file"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid output path")
        fetch("https://homepages.inf.ed.ac.uk/rbf/" + row["source"], path, row["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["tv", "cameras"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (tv if args.dataset == "tv" else cameras)(args.directory)
