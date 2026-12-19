"""VideoMAE features for the three aligned views. Process the blind sample after fitting."""
from pathlib import Path
import json
import numpy as np
import torch
from interaction_views import clips
from encode import embed


@torch.inference_mode()
def visual(net, views):
    batch = views.reshape(-1, *views.shape[2:])
    if not len(batch):
        return np.empty((0, 3, 2, 768), np.float32)
    features = []
    for i in range(0, len(batch), 16):
        z = embed(net, batch[i:i+16], "clean")[:, :768]
        features.append(torch.stack((z.mean(2), z[:, :, 4:].mean(2) - z[:, :, :4].mean(2)), 1))
    return torch.cat(features).float().cpu().numpy().reshape(len(views), 3, 2, 768)


def extract(net):
    from interaction_data import prepare, samples
    import cv2
    cv2.setNumThreads(1)
    prepare()
    x = np.zeros((544, 3, 2, 768), dtype=np.float32)
    ids, items = [], []
    for rows, v in samples():
        ids.extend(rows)
        items.append(v)
        if len(ids) >= 16:
            x[ids] = visual(net, np.concatenate(items))
            print("encoded", ids[-1], flush=True)
            ids, items = [], []
    if ids:
        x[ids] = visual(net, np.concatenate(items))
    np.save("visual.npy", x)


if __name__ == "__main__":
    from interaction_features import load
    from interaction_fit import train
    from corpus import digest
    import time
    torch.set_num_threads(2)
    encoder = load("kin")
    extract(encoder)
    while not Path("motion.ready").exists():
        time.sleep(1)
    data = np.load("motion-data.npz")
    train(data["x"], np.load("visual.npy"), data["y"], data["f"], data["domain"], "multiview")
    while not Path("video.ready").exists():
        time.sleep(1)
    meta = json.loads(Path("windows.json").read_text())
    if digest("sample.mp4") != meta["sha"]:
        raise ValueError("Wrong sample")
    v = clips("sample.mp4", meta["rows"])
    np.save("sample-visual.npy", visual(encoder, v))
    print("done", flush=True)
