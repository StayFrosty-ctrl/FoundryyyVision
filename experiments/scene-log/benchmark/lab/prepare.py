"""Prepare verified inputs and sharded 16-frame buffers for GPU workers."""

from corpus import FILES, digest, index
import subprocess
import time
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def fetch(name):
    url, sha = FILES[name]
    p = Path(name)
    p.parent.mkdir(exist_ok=True)
    if p.exists() and digest(p) == sha:
        return
    tmp = Path(name + ".download")
    for i in range(4):
        code = subprocess.call(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "12",
                "--max-time",
                "240",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ]
        )
        if code == 0:
            if digest(tmp) == sha:
                tmp.replace(p)
                print("verified", name, flush=True)
                return
            tmp.unlink()
        elif code in (33, 36):
            tmp.unlink(missing_ok=True)
        time.sleep(2)
    raise ValueError(name)


def decode(item):
    import numpy as np
    import cv2

    i, path = item
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 4 <= count <= 5000:
            raise ValueError("length")
        ids = np.rint(np.linspace(0, count - 2, 16)).astype(int)
        frames = []
        for n in range(count):
            if not cap.grab():
                break
            if n != ids[len(frames)]:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            rgb = cv2.resize(img, (192, 192))[:, :, ::-1]
            while len(frames) < 16 and n == ids[len(frames)]:
                frames.append(rgb)
            if len(frames) == 16:
                break
        if len(frames) != 16:
            raise ValueError("truncated")
        return np.stack(frames)
    except Exception as e:
        print("skip", path, i, str(e)[:100], flush=True)
        return None
    finally:
        cap.release()


def shard(name):
    import numpy as np
    import cv2

    cv2.setNumThreads(1)
    if name == "ucf":
        fetch("splits.zip")
    file = name + ".zip"
    rows = index(name, file)
    folder = Path(name)
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(file) as z, ThreadPoolExecutor(max_workers=16) as pool:
        for i in range(0, len(rows), 96):
            dest = folder / f"{i:05}.npy"
            if dest.exists():
                if not (folder / f"{i}.avi").exists():
                    raise ValueError("Stale shard")
                continue
            batch = rows[i : i + 96]

            def extract(j):
                path = folder / f"{i + j}.avi"
                path.write_bytes(z.read(batch[j]["key"]))
                return decode((i + j, path))

            buf = np.zeros((len(batch), 16, 192, 192, 3), np.uint8)
            for j, a in enumerate(pool.map(extract, range(len(batch)))):
                if a is None:
                    batch[j]["skip"] = True
                else:
                    buf[j] = a
            with open(str(dest) + ".part", "wb") as out:
                np.save(out, buf)
            Path(str(dest) + ".part").replace(dest)
            if i % 960 == 0:
                print("decode", name, i, flush=True)
    Path(name + ".json").write_text(json.dumps(rows))
    print("decoded", name, len(rows), flush=True)


def pairs():
    from scene_features import prepare
    import numpy as np
    import cv2

    cv2.setNumThreads(1)
    prepare()
    a = np.load("scenes.npy", mmap_mode="r")
    folder = Path("pairs")
    folder.mkdir(exist_ok=True)
    for i in range(0, len(a), 96):
        dest = folder / f"{i:05}.npy"
        with open(str(dest) + ".part", "wb") as out:
            np.save(out, a[i : i + 96])
        Path(str(dest) + ".part").replace(dest)
    Path("pairs.json").write_text("[]")
    print("decoded pairs", flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        shard(sys.argv[1]) if sys.argv[1] != "pairs" else pairs()
    else:
        with ThreadPoolExecutor(10) as pool:
            tasks = {k: pool.submit(fetch, k) for k in FILES}
            for task in tasks.values():
                task.result()
            workers = []
            for name, keys in [
                ("hmdb", ["hmdb.zip"]),
                ("ucf", ["ucf.zip", "splits.zip"]),
                ("pairs", ["1.zip", "2.zip", "tv.tgz"]),
            ]:

                def start(n, keys):
                    for k in keys:
                        tasks[k].result()
                    if n == "pairs":
                        if not Path("campus.mp4").is_file():
                            raise FileNotFoundError("campus.mp4")
                    subprocess.run([sys.executable, "-u", __file__, n], check=True)

                workers.append(pool.submit(start, name, keys))
            for f in workers:
                f.result()
