import json
import time
from pathlib import Path

import cv2
from holder_model import Holder
from holder_review import holders
from video_scan import net

cv2.setNumThreads(1)
model = Holder("dinov2", "holding-head.npz")
yolo = net("yolo.onnx", "1d49fd53d95a9793ddb9712095e08bb74f9511d8be216d21bf89bc3f9643a365")
start = time.monotonic()
for group, obs in [
    ("web", "observations"),
    ("normal", "observations_normal"),
    ("extended", "observations_extended"),
    ("full", "observations"),
]:
    for path in sorted(Path(group).glob("*.avi" if group == "full" else "*.mp4")):
        if group == "web" and path.stem != "sample":
            continue
        observations = json.loads((Path(obs) / (path.stem + ".json")).read_text())
        output, events = holders(path, observations, yolo, model)
        items = [item for r in output for item in r["items"]]
        print(
            json.dumps(
                dict(
                    group=group,
                    name=path.stem,
                    count=len(items),
                    possible=len([i for i in items if max(s["value"] for s in i["scores"]) >= 0.8]),
                    events=events,
                    seconds=time.monotonic() - start,
                )
            ),
            flush=True,
        )
