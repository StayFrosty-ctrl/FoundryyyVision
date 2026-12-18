"""Frozen video features. Input clips and automatically proposed crops only."""

import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from transformers import VideoMAEModel, VJEPA2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_frames import crops

WEIGHTS = {
    "vmae": "bc053ca2840a038b1068269a4eec06ca569689e9a1ed9376a5b2b8a111be5290",
    "kin": "065cfde56f97671da4d196e1a3a6d3cf9304dcad92eb671e3632a6c6cdd04f73",
    "jepa": "25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(img, (256, 256))[:, :, ::-1])
    finally:
        cap.release()
    if len(frames) < 4:
        raise ValueError(path)
    return np.stack([frames[i] for i in np.rint(np.linspace(0, len(frames) - 1, 16)).astype(int)])


def prepare():
    files = sorted(Path("ut/data").glob("set*/*.mp4")) + sorted(Path("tv").glob("*.avi"))
    if len(files) != 420 or len({digest(p) for p in files}) != len(files):
        raise ValueError("Missing or repeated clips")
    report = json.loads(Path("campus.json").read_text())
    if digest("input.mp4") != report["video_sha256"]:
        raise ValueError("Wrong campus input")
    cap = cv2.VideoCapture("input.mp4")
    try:
        windows = crops(cap, report["candidates"])
    finally:
        cap.release()
    data = np.lib.format.open_memmap(
        "frames.npy", mode="w+", shape=(len(files) + len(windows), 16, 256, 256, 3), dtype="uint8"
    )
    for i, path in enumerate(files):
        data[i] = sample(path)
    for i, window in enumerate(windows):
        data[len(files) + i] = np.stack([cv2.resize(frame, (256, 256)) for frame in window])
    data.flush()
    Path("order.json").write_text(json.dumps([dict(path=str(p), sha=digest(p)) for p in files]))
    print("decoded", data.shape, flush=True)


def load(name, folder=None, device="cuda"):
    folder = folder or name
    if digest(Path(folder) / "model.safetensors") != WEIGHTS[name]:
        raise ValueError("Weight mismatch")
    cls = VJEPA2Model if name == "jepa" else VideoMAEModel
    return (
        cls.from_pretrained(folder, local_files_only=True, use_safetensors=True).to(device).eval()
    )


@torch.inference_mode()
def encode(model, name, batch):
    device = next(model.parameters()).device
    x = torch.as_tensor(batch, device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3) / 255
    if name != "jepa":
        x = torch.nn.functional.interpolate(
            x.flatten(0, 1), size=224, mode="bilinear", align_corners=False
        ).reshape(len(batch), 16, 3, 224, 224)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, None, :, None, None]
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        h = model.get_vision_features(x) if name == "jepa" else model(x).last_hidden_state
    h = h.float().reshape(len(batch), 8, -1, h.shape[-1]).mean(2)
    return torch.stack([h.mean(1), h.std(1), h[:, 4:].mean(1) - h[:, :4].mean(1)], 1).cpu().numpy()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if "prepare" in sys.argv:
        prepare()
    data = np.load("frames.npy", mmap_mode="r")
    for name in sys.argv[1:]:
        if name == "prepare":
            continue
        model = load(name)
        out = []
        for i in range(0, len(data), 4):
            a = data[i : i + 4].copy()
            x = encode(model, name, np.concatenate([a, a[:, :, :, ::-1]]))
            out.extend((x[: len(a)] + x[len(a) :]) / 2)
            if i % 100 == 0:
                print(name, i, flush=True)
        np.save(name + ".npy", np.stack(out))
        del model
        torch.cuda.empty_cache()
