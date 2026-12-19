"""Shared inference for the four Qwen comparisons. All clips are 16 frames."""

import cv2
import os
import torch
from pathlib import Path


class Reviewer:
    def __init__(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        if not Path("qready").exists():
            raise RuntimeError("Run download.py first")
        self.proc = AutoProcessor.from_pretrained("qwen", local_files_only=True)
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                "qwen", local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
            )
            .to("cuda")
            .eval()
        )

    @torch.inference_mode()
    def ask(self, clip, question, span=4, tokens=8):
        if len(clip) != 16:
            raise ValueError("Expected 16 frames")
        messages = [
            dict(
                role="user",
                content=[dict(type="video", video="clip.mp4"), dict(type="text", text=question)],
            )
        ]
        prompt = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(
            text=[prompt],
            videos=[clip],
            do_sample_frames=False,
            video_metadata=[
                dict(
                    fps=16 / span,
                    frames_indices=list(range(16)),
                    total_num_frames=16,
                    duration=span,
                )
            ],
            return_tensors="pt",
        ).to("cuda")
        out = self.model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        return self.proc.batch_decode(
            out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )[0]
