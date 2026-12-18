"""Challenge first-stage positives with a longer context clip and open alternatives."""

import json
from pathlib import Path

import cv2
from compare import ask
from paired_frames import load_crop

prompt = (
    "Inspect the central pair, including what each person does before and after their nearest contact. "
    "Choose one label: greeting (clearly clasp and release while greeting), exchange (an item visibly changes hands), "
    "passing (keep walking, incidental touch or brief high five), other (different activity), unclear (contact obscured). "
    "Do not assume a handshake from closeness. Return only the label."
)
for log, folder in [
    ("qwen.crops", "full"),
    ("normaljudge.log", "normal"),
    ("extendedjudge.log", "extended"),
]:
    if not Path(log).exists():
        continue
    for line in Path(log).read_text().splitlines():
        if not line.startswith('{"video"'):
            continue
        event = json.loads(line)
        if event["answers"][0] != "handshake":
            continue
        key = event["video"]
        path = (
            Path("web/sample.mp4")
            if key == "sample"
            else Path(folder) / (key + (".avi" if folder == "full" else ".mp4"))
        )
        cap = cv2.VideoCapture(str(path))
        images = load_crop(cap, event, span=4.0, zoom=1.15)
        cap.release()
        answer = ask(images, 4, prompt, 8).strip().lower()
        print(json.dumps(dict(**event, folder=folder, verification=answer)), flush=True)
