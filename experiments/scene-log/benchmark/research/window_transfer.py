"""Check the two VideoMAE heads on every automatically proposed window.
The forced six-way scores are diagnostic only. Never publish them as incidents.
"""

import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from train_clips import ActionModel, mean, std

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_frames import crops, has_temporal_evidence
from pair_review import fingerprint


@torch.inference_mode()
def test(video, report):
    if report["video_sha256"] != fingerprint(video):
        raise ValueError("Wrong clip")
    cap = cv2.VideoCapture(str(video.resolve()))
    try:
        clips = crops(cap, report["candidates"])
    finally:
        cap.release()
    trials = json.loads(Path("comparison.json").read_text())
    result = []
    for i, clip in enumerate(clips):
        if has_temporal_evidence(clip):
            event = report["candidates"][i]
            result.append(
                dict(index=i, t=event["t"], pair=event["pair"], x=event["x"], y=event["y"])
            )
    if not result:
        return result
    resized = np.stack(
        [[cv2.resize(frame, (224, 224)) for frame in clips[r["index"]]] for r in result]
    )
    data = ((torch.tensor(resized, device="cuda").float() / 255 - mean) / std).permute(
        0, 1, 4, 2, 3
    )
    for name in ("baseline", "candidate"):
        network = ActionModel(*trials[name]["config"][:2])
        state = load_file(name + ".safetensors")
        if set(state) != {k for k, p in network.named_parameters() if p.requires_grad}:
            raise ValueError("Unexpected checkpoint")
        network.load_state_dict(state, strict=False)
        network.cuda().eval()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for i in range(0, len(data), 6):
                x = data[i : i + 6]
                votes = (network(x).float() + network(x.flip(-1)).float()) / 2
                for row, scores in zip(result[i : i + 6], votes, strict=True):
                    row[name] = int(scores.argmax())
        del network
    return result


if __name__ == "__main__":
    video, report, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(test(video, json.loads(report.read_text()))))
