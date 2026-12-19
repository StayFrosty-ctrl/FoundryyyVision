from pathlib import Path
import subprocess
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from corpus import digest

model = json.loads(Path("qwen.json").read_text())


def fetch(f):
    h = model["files"][f]
    p = Path("qwen", f)
    p.parent.mkdir(exist_ok=True)
    url = "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/" + model["revision"] + "/" + f
    subprocess.run(
        ["curl", "-fsSL", "--max-time", "180", "--retry", "2", "-o", str(p), url], check=True
    )
    actual = (
        digest(p)
        if len(h) == 64
        else hashlib.sha1(
            b"blob " + str(p.stat().st_size).encode() + bytes([0]) + p.read_bytes()
        ).hexdigest()
    )
    if h != actual:
        raise ValueError(f)
    print(f, flush=True)


if __name__ == "__main__":
    Path("qready").unlink(missing_ok=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, model["files"]))
    Path("qready").touch()
