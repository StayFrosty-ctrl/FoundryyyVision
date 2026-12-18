"""Test holder scoring with detector proposals instead of annotated crops."""

import cv2
import numpy as np
import torch
from transformers import AutoModel


class Holder:
    def __init__(self, encoder, head):
        self.net = (
            AutoModel.from_pretrained(encoder, local_files_only=True, use_safetensors=True)
            .half()
            .cuda()
            .eval()
        )
        pars = np.load(head, allow_pickle=False)
        self.p = {k: torch.from_numpy(pars[k]).cuda() for k in pars.files}
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda")

    @torch.inference_mode()
    def score(self, items):
        images = np.stack([img for item in items for img in item[:2]])[:, :, :, ::-1].copy()
        tensor = (torch.from_numpy(images).to("cuda") / 255 - self.mean) / self.std
        tokens = self.net(tensor.permute(0, 3, 1, 2).half()).last_hidden_state.float()
        features = torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], 1).reshape(len(items), -1)
        geo = torch.tensor([item[2] for item in items], dtype=torch.float32, device="cuda")
        p = self.p
        x = torch.cat([features, geo], 1)[:, p["channels"]]
        x = ((x - p["mu"]) / p["std"]).clamp(-6, 6)
        x = torch.nn.functional.linear(x, p["0.weight"], p["0.bias"])
        if "3.weight" in p:
            x = torch.nn.functional.linear(torch.nn.functional.gelu(x), p["3.weight"], p["3.bias"])
        return torch.sigmoid(x).flatten().cpu().numpy()


def once(model, image, threshold):
    if model.get_inputs()[0].name == "pixel_values":
        from video_scan import detect26

        return detect26(model, image, threshold)
    h, w = image.shape[:2]
    ratio = 640 / max(w, h)
    u, v = round(w * ratio), round(h * ratio)
    x, y = (640 - u) // 2, (640 - v) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[y : y + v, x : x + u] = cv2.resize(image, (u, v))
    tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    raw = model.run(None, {"images": tensor})[0][0].T
    raw = raw[raw[:, 4:].max(1) >= threshold]
    groups = []
    for k in [0, 1]:
        subset = raw[(raw[:, 4:].argmax(1) != 0) == bool(k)]
        boxes = subset[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2 + [x, y]
        boxes /= ratio
        kept = cv2.dnn.NMSBoxes(boxes.tolist(), subset[:, 4:].max(1).tolist(), threshold - 0.001, 0.5)
        out = []
        for i in kept:
            a, b, r, s = boxes[i]
            box = (max(0, round(a)), min(w, round(a + r)), max(0, round(b)), min(h, round(b + s)))
            out.append((box, int(subset[i, 4:].argmax()), float(subset[i, 4:].max())))
        groups.append(out)
    return groups


def inputs(image, human, item):
    h, w = image.shape[:2]
    a, b, c, d = human
    x, u, y, v = item
    if min(b - a, d - c, u - x, v - y) < 3 or min(a, c, x, y) < 0 or max(b, u) > w or max(d, v) > h:
        return
    rx, ry = min(a, x), min(c, y)
    rw, rh = max(b, u) - rx, max(d, v) - ry
    crop = image[ry : ry + rh, rx : rx + rw]
    first = cv2.resize(crop, (224, 224))
    half = max(20, int(max(u - x, v - y) * 0.9), int((d - c) * 0.20))
    cx, cy = (x + u) // 2, (y + v) // 2
    detail = image[max(0, cy - half) : cy + half, max(0, cx - half) : cx + half]
    second = cv2.resize(detail, (224, 224))
    norm = max(d - c, b - a)
    geometry = [
        (cx - a) / norm,
        (cy - c) / norm,
        (u - x) / norm,
        (v - y) / norm,
        (b - a) / norm,
        (d - c) / norm,
        max(0, min(b, u) - max(a, x)) * max(0, min(d, v) - max(c, y)) / ((u - x) * (v - y)),
    ]
    return first, second, geometry, human, item
