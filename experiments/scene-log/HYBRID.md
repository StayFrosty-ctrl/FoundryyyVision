# Local analysis and optional rented GPU review

Use the browser on a laptop first. Download optional ONNX weights through the links on web/models.html. Use Chrome with GPU acceleration enabled. Check the reported backend. A browser may fall back to CPU. Choose a model, apply it, scan, review and export. The JSON contains sensitive scene metadata. It stays outside the encrypted store until imported.

## Local setup

Run from experiments/scene-log on Python 3.11 or 3.12 with Node 20+ and ffmpeg available. The ledger has no network listener. Keep the legacy app.py service bound to loopback. Use an encrypted disk and a private user account. Generate a key once, keep it in Keychain or another password manager and restore that same value in SCENE_KEY for later sessions. A different key creates an independent invisible namespace. Losing the original key loses access.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ledger.txt
umask 077
openssl rand -hex 32
# Save the printed value securely. In macOS zsh, paste when prompted.
read -s 'SCENE_KEY?Ledger key: '
export SCENE_KEY
python ledger.py web/sample.mp4 --ingest ~/Downloads/scene-activity.json --list
python ledger.py web/sample.mp4 --scan
```

Use the same file you exported. The sample command assumes an export from the sample. The batch scanner can also run without a browser export. It uses CPU NanoDet for people at 2 Hz, sparse ByteTrack and motion proposals. Use fixed-frame-rate seekable video. Each 30-second interval includes two seconds of context on each side where available. Rerun the same command after interruption to resume. The transaction writes only events centered in the interval and its checkpoint. Track IDs are local to a chunk. Inspect boundary events for duplicates or misses. Variable frame rate, scene cuts and camera motion can produce misleading movement.

The default private directory is ~/.scene-log. Event bodies use AES-256-GCM, random nonces and keyed lookup hashes. Expiration times and row sizes are visible. Records expire after 30 days and are purged on the next ledger startup. Reimport can renew retention. Original videos, exports, weight files, GPU clips, backups and terminal output need separate retention rules. No automatic remote sync occurs.

## Visual search

Download tokenizer.json, onnx/vision_model_quantized.onnx and onnx/text_model_quantized.onnx from [Xenova CLIP B/32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) into a single folder named clip. SHA-256 checks run before loading.

```sh
python ledger.py web/sample.mp4 --scan --clip clip --query 'man in red jacket'
python ledger.py web/sample.mp4 --clip clip --query 'two people standing together'
```

The index represents one center crop every two seconds. Cosine similarity ranks possible moments within one recording. Edges and short events may be missed. Search results do not establish who a person is.

## Optional GPU job

```sh
python ledger.py web/sample.mp4 --prepare private-clips
```

Review every generated MP4 before sharing. Choose only the clips you approve. Images may still reveal faces, addresses and personal activity. Preparing clips runs locally. It neither provisions a machine nor uploads data. Rented compute makes selected content visible to the operator of the remote environment. Keep sensitive clips local. Set a spend cap and shutdown timer if available. Do not expose Jupyter, databases or inference ports. Use SSH key authentication, verify the host fingerprint, use encrypted storage and transfer via SSH. Never send the ledger key.

On a trusted Linux CUDA worker with compatible PyTorch and torchvision installed, stage only judge.py, selected clips and a reviewed local safetensors snapshot of Qwen/Qwen3-VL-4B-Instruct. An RTX 3090 or 4090 with 24 GB is a reasonable first test. Use an isolated environment. The following inference path still needs a real GPU smoke test.

```sh
pip install 'transformers>=4.57.1,<5' opencv-python-headless
python judge.py private-clips /models/Qwen3-VL-4B-Instruct > results.jsonl
```

The worker decodes ordered frames from each silent clip and uses the video input of Qwen3-VL. It runs sequentially, offline, without custom model code. Copy results back securely. Delete temporary footage and results and terminate the instance and disposable storage. Check remaining billable volumes. Locally run

```sh
python ledger.py web/sample.mp4 --results results.jsonl --list
```

Only previously prepared clip digests are accepted. Digest matching links results to clips but cannot establish truth or authenticate the remote operator. Suggestions remain unverified.

## Review-driven pose ranking

With RTMPose enabled, accept or dismiss wrist candidates and import exports. Each correction becomes a case. Only wrist candidates with the three-bin pose features train this ranker. Manual misses remain available for separate regression testing. Create a private JSON manifest with one row per recording and keep each camera in one split.

```json
[{"video_sha256":"<training video SHA-256>","camera":"front","split":"train"},
 {"video_sha256":"<evaluation video SHA-256>","camera":"rear","split":"test"}]
```

```sh
python temporal/promote.py manifest.json priority.json
```

A balanced ridge model ranks wrist candidates using gaps, reach and shoulder geometry. It requires five accepted and five dismissed candidates in training and on each evaluation camera. It replaces priority.json only when F1 improves on every evaluation camera over the current weights or recorded rule. Load the output under Models & tracking. This measures candidate ranking only. Use fresh, independently annotated cameras for final validation, including missed actions that produced no candidates. Repeated selection on a fixed test set biases results.

For optional scheduling, configure a local job with a Keychain entry named SceneLedger under your macOS account. Use absolute paths and a private directory for the manifest and weights. A weekly crontab example follows. No schedule is installed by default.

```cron
15 3 * * 0 cd /absolute/path/to/scene-log && SCENE_KEY="$(/usr/bin/security find-generic-password -a "$USER" -s SceneLedger -w)" .venv/bin/python temporal/promote.py manifest.json priority.json
```
