"""Extract unlabeled pair features for a second-stage review ranker."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from paired_frames import load_crop
from transformers import VideoMAEModel


@torch.inference_mode()
def features():
    cv2.setNumThreads(1)
    model = (
        VideoMAEModel.from_pretrained("vmae", use_safetensors=True, local_files_only=True)
        .eval()
        .half()
        .cuda()
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
    rows, vectors = [], []
    for path in [
        Path("web/sample.mp4"),
        *sorted(Path("full").glob("*.avi")),
        *sorted(Path("normal").glob("*.mp4")),
    ]:
        events = json.loads(Path(path.stem + ".pairs").read_text())
        if not events:
            continue
        cap = cv2.VideoCapture(str(path))
        for r in events:
            clips = []
            for span in [2.0, 3.5]:
                raw = load_crop(cap, r, span)
                x = np.stack([cv2.resize(a, (224, 224)) for a in raw])
                clips.extend([x, x[:, :, ::-1]])
            batch = (torch.from_numpy(np.stack(clips)).cuda() / 255 - mean) / std
            hidden = (
                model(batch.permute(0, 1, 4, 2, 3).half())
                .last_hidden_state.float()
                .reshape(4, 8, 14, 14, -1)
            )
            pooled = hidden.mean((2, 3))
            descriptor = torch.stack(
                [
                    pooled.mean(1),
                    pooled.std(1),
                    pooled[:, 4:].mean(1) - pooled[:, :4].mean(1),
                    hidden[:, :, 4:10, 4:10].mean((1, 2, 3)),
                ],
                1,
            )
            vectors.append(descriptor.cpu().numpy())
            rows.append(dict(video=path.stem, **r))
        cap.release()
        print(path, len(rows), flush=True)
    np.save("pair_vectors.npy", np.stack(vectors))
    Path("pair_rows.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    features()
