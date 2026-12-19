"""One worker per device. Claim independent shards and publish only complete features."""

import sys
import time
import traceback
from pathlib import Path
import torch
import numpy as np
from interaction_features import load


@torch.inference_mode()
def embed(net, b, view, flip=False, jepa=False):
    x = torch.as_tensor(b, device="cuda", dtype=torch.float32).permute(0, 1, 4, 2, 3) / 255
    if view == "still":
        x = x[:, 8:9].expand(-1, 16, -1, -1, -1)
    if view == "drops":
        x = x[:, [0, 0, 0, 3, 4, 4, 4, 4, 8, 8, 9, 11, 11, 11, 11, 15]]
    if view == "dark":
        x = (x**1.55) * 0.46 + 0.025
    if view == "pan":
        x = torch.stack([x[:, i, :, :, i * 2 : i * 2 + x.shape[-1] - 32] for i in range(16)], dim=1)
    if view == "stabilizedStill":
        x = torch.stack([x[:, 8, :, :, i * 2 : i * 2 + x.shape[-1] - 32] for i in range(16)], dim=1)
    if view == "flash":
        x = x * 0.60
        x[:, 5:11] += 0.38
    if flip:
        x = x.flip(-1)
    x = x.flatten(0, 1)
    if view == "small":
        x = torch.nn.functional.interpolate(x, size=56, mode="area")
    if view == "obstruct":
        x = torch.nn.functional.interpolate(x, size=48, mode="area")
        for i in range(16):
            x[i::16, :, :, 35 - 2 * i : 43 - 2 * i] = 0.40
    if view == "blur":
        x = torch.nn.functional.interpolate(x, size=40, mode="area")
        x = torch.nn.functional.avg_pool2d(x, 3, stride=1, padding=1)
        x = x * 0.6 + 0.05
    if view == "crop":
        x = x[:, :, 18:-18, 18:-18]
    if view == "reverse":
        x = x.reshape(len(b), 16, *x.shape[1:]).flip(1).flatten(0, 1)
    x = torch.nn.functional.interpolate(
        x, size=256 if jepa else 224, mode="bilinear", align_corners=False
    )
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if jepa:
            h = (
                net.get_vision_features(x.reshape(len(b), 16, 3, 256, 256))
                .float()
                .reshape(len(b), 8, 16, 16, 1024)
            )
            return torch.cat([h.mean((2, 3)), h[:, :, 4:12, 4:12].mean((2, 3))], -1).transpose(1, 2)
        h = (
            net(x.reshape(len(b), 16, 3, 224, 224))
            .last_hidden_state.float()
            .reshape(len(b), 8, 14, 14, 768)
        )
    return torch.cat([h.mean((2, 3)), h[:, :, 4:10, 4:10].mean((2, 3))], -1).transpose(1, 2)


JEPA = "jepa" in sys.argv


def encode(net, path, view):
    a = np.load(path, mmap_mode="r")
    reps = []
    step = 12 if JEPA else 24
    for i in range(0, len(a), step):
        b = a[i : i + step].copy()
        v = embed(net, b, view, jepa=JEPA)
        if path.parent.name == "pairs":
            v = (v + embed(net, b, view, True, JEPA)) / 2
        reps.append(v.half().cpu().numpy())
    return np.concatenate(reps)


def jobs():
    for view in (
        ("still", "stabilizedStill", "drops", "dark", "pan", "flash")
        if "stress" in sys.argv
        else ("clean", "small", "obstruct", "crop", "blur", "reverse")
    ):
        for name in ("pairs", "hmdb", "ucf"):
            dest = Path("jfeatures" if JEPA else "features", name, view)
            dest.mkdir(parents=True, exist_ok=True)
            for p in sorted(Path(name).glob("*.npy")):
                q = dest / p.name
                lock = q.with_suffix(".lock")
                if q.exists() or lock.exists():
                    continue
                try:
                    lock.touch(exist_ok=False)
                except FileExistsError:
                    continue
                if not q.exists():
                    yield p, view, q


if __name__ == "__main__":
    torch.set_num_threads(2)
    net = load("jepa" if JEPA else "kin")
    print("ready", torch.cuda.get_device_name(), flush=True)
    while not Path("end-jepa" if JEPA else "end-encode").exists():
        for p, view, out in jobs():
            t = time.monotonic()
            try:
                v = encode(net, p, view)
                if not np.isfinite(v).all():
                    raise ValueError("Nonfinite features")
                with open(str(out) + ".part", "wb") as f:
                    np.save(f, v)
                Path(str(out) + ".part").replace(out)
                print(p, view, len(v), round(time.monotonic() - t, 2), flush=True)
            except Exception:
                traceback.print_exc()
                torch.cuda.empty_cache()
                if "once" in sys.argv:
                    raise
            finally:
                out.with_suffix(".lock").unlink(missing_ok=True)
            if Path("end-jepa" if JEPA else "end-encode").exists():
                break
        if "once" in sys.argv:
            break
        time.sleep(1)
