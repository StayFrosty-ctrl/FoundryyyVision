"""Matched short-video trials. Isolated actions are an easier task than finding them."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

if (
    "Qwen3_5ForConditionalGeneration"
    in json.loads((Path(sys.argv[1]) / "config.json").read_text())["architectures"]
):
    from transformers import Qwen3_5ForConditionalGeneration as Judge

    dtype = torch.bfloat16
else:
    from transformers import Qwen3VLForConditionalGeneration as Judge

    dtype = torch.float16
from ut_vectors import frames, rows

model = sys.argv[1]
start = time.monotonic()
processor = AutoProcessor.from_pretrained(model, local_files_only=True)
net = (
    Judge.from_pretrained(model, local_files_only=True, use_safetensors=True, dtype=dtype)
    .to("cuda")
    .eval()
)
print("ready", time.monotonic() - start, flush=True)


@torch.inference_mode()
def ask(images, fps, question, limit):
    msg = [
        {
            "role": "user",
            "content": [{"type": "video", "video": "clip"}, {"type": "text", "text": question}],
        }
    ]
    prompt = processor.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    data = processor(
        text=[prompt],
        videos=[images],
        do_sample_frames=False,
        video_metadata=[
            dict(
                fps=fps,
                frames_indices=list(range(len(images))),
                total_num_frames=len(images),
                duration=len(images) / fps,
            )
        ],
        return_tensors="pt",
    ).to("cuda")
    tokens = net.generate(**data, max_new_tokens=limit, do_sample=False)
    return processor.batch_decode(tokens[:, data.input_ids.shape[1] :], skip_special_tokens=True)[0]


def campus():
    import cv2

    for offset, rate in [(4.25, 4), (2, 4), (2, 8), (3, 12)]:
        cap = cv2.VideoCapture("web/sample.mp4")
        buf = []
        for t in np.arange(offset, offset + (2 if rate == 12 else 4), 1 / rate):
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * t)
            ok, frame = cap.read()
            assert ok
            buf.append(frame[:, :, ::-1])
        cap.release()
        text = ask(
            np.stack(buf),
            rate,
            "Describe visible human interactions and changes of direction concisely. State uncertainty. Do not infer intent.",
            110,
        )
        print("campus", offset, rate, text, flush=True)


if __name__ == "__main__":
    campus()
    labels = ["handshake", "hug", "kick", "point", "punch", "push"]
    for i, (path, y, seq) in enumerate(rows):
        x = frames(path)
        ids = np.rint(np.linspace(0, len(x) - 1, 16)).astype(int)
        start = time.monotonic()
        answer = ask(
            x[ids],
            16 * 30 / len(x),
            "Which interaction is visible? Reply with exactly one word from handshake, hug, kick, point, punch, push, unknown.",
            8,
        )
        print(
            json.dumps(
                dict(i=i, seq=seq, truth=labels[y], answer=answer, seconds=time.monotonic() - start)
            ),
            flush=True,
        )
    print("peak", torch.cuda.max_memory_allocated(), flush=True)
