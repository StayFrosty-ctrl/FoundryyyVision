"""Run the same frozen judge on automatically proposed pair windows."""

import json
from pathlib import Path

import cv2
from compare import ask
from paired_frames import load_crop

questions = [
    "What is the primary interaction of the central pair? Reply with exactly one word from handshake, hug, kick, point, punch, push, passing, standing, unknown.",
    "Watch the two central people. Is there clear evidence of hands meeting in a brief greeting, with arms extending toward each other then releasing? Answer yes, no or unclear. Mere passing, hitting or pushing is not a greeting.",
]
for path in [Path("web/sample.mp4"), *sorted(Path("full").glob("*.avi"))]:
    cap = cv2.VideoCapture(str(path))
    for r in json.loads(Path(path.stem + ".pairs").read_text()):
        clip = load_crop(cap, r)
        answers = [ask(clip, 16 / 3, q, 8).strip().lower() for q in questions]
        print(json.dumps(dict(video=path.stem, **r, answers=answers)), flush=True)
    cap.release()
