# Scene log

For the interactive demo, serve [web](web/README.md) and open the player. For the optional CUDA pipeline see the [GPU setup, training and evaluation report](benchmark/GPU.md). The private dashboard accepts hash-matched JSON reports. The instructions below cover the separate Ollama service.

Local single-user experiment. Install Python 3.11 or 3.12, FFmpeg on PATH and Ollama. Start Ollama locally with cloud features disabled. From this directory run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fast.py
ollama pull qwen2.5vl:7b
python app.py
```

On Windows activate with `.venv\Scripts\activate`. Open http://127.0.0.1:8770. Use only trusted files. Add one recording at a time with its camera name and start in the browser's local timezone. Supply distinct start times per camera. Scan progress is in Recording index. Allow local disk space for a temporary file the size of the upload plus the retained evidence. The app deletes that copy after scanning. Keep your originals.

## Scene explorer

The home page shows a searchable timeline with four sampled frames per candidate. Toggle Detections to inspect the boxes and object scores on the selected frame. A score is a detector output, not a calibrated event probability. Boxes are saved for scans performed with NanoDet installed. Older databases can be opened but their old images do not acquire detections retroactively.

Use Review & train to edit events, inspect the raw model response and download a JSON report. The report contains epoch timestamps, file offsets, review status and evidence IDs. Local event times rely on your supplied recording start. An explicit "past two days" in a question overrides the date selector.

In a managed preview, uploads, snapshots, event labels and inference run in the cloud workspace. The default installation remains loopback-only. For local-only footage, use the local URL above.

## Review

- Object hints describe presence, not actions. Select a window to see four snapshots and offsets into the original. Suggested events can be wrong. Check the source before confirming. Dismiss duplicates across neighboring windows and overlapping recordings. Filtered and dismissed windows remain accessible under All windows.
- Search uses keywords and a small synonym list, e.g. "Did the garbage bin move?" and "car backed out". Use the time filter and Confirmed view for reviewed results. Event counts merge nearby same-camera windows with matching action, object, direction, review status and asset or color. Check Count separately on a later event when two actions occur within one second. Use the same manually assigned asset ID for the same object across windows. A departure followed by an arrival is a possible return only. Confirmed return pairs require a shared reviewed asset ID. Location comparisons use the first and last recorded location labels in the selected time range and can be wrong when descriptions differ. These heuristics do not establish persistent physical identity. Dates use the start of the window. A zero count cannot prove nothing happened.
- Review events allows editing, adding and removing labels. Original predictions remain in SQLite. Confirm useful windows and dismiss unwanted ones. Review preferences fits a ridge regression ranker from object flags, brightness, contrast and change statistics. At least five labels per class are required to exercise the feature, not to establish accuracy. Retrain explicitly after new reviews. Priority sorts pending windows and Disable removes the ranking weights. Nothing fine-tunes the vision model automatically.
- Local data including sensitive snapshots lives in data/scene.db, unencrypted. Stop app.py before backing up or removing this database. The index is local to this folder and browser API binds only to loopback. Do not expose the service to a network.

## Pipeline and limitations

FFmpeg decodes sequentially and outputs two scaled samples per second. OpenCV estimates a dominant transform when broad motion occurs and compares aligned frames. Large residual changes reset the baseline. Two motion hits trigger a candidate, with a short quiet period and roughly 16-second cap. Persistent activity can produce many windows. Fast actions, slow changes, occlusion, hard cuts and strong camera motion may be missed or misclassified. This is not full handheld tracking. Memory for frame sampling is bounded. The browser currently loads all index metadata, so multi-day heavy activity needs pagination and load testing.

Optional python fast.py fetches checksum-verified [NanoDet from OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet). Skip it to use only one learned vision model. Missing weights disable early object hints. NanoDet tags selected classes, excluding bins. A separate worker sends one grid per candidate to local Ollama. Stop and restart with SCENE_MODEL set to another installed local vision model supporting JSON schema to label new windows. Failed model requests can be retried. Interrupted video scans require reimport under a different camera label. Queued windows resume on restart.

Run `python check.py` or `python check.py /path/to/video.mp4` for synthetic checks and optional fast-pass timing excluding upload and language inference. For a real evaluation, label independent recordings including quiet periods, moving cameras and repeated events. Hold out complete cameras or days. Measure missed events, false alerts per hour, count error, direction accuracy and end-to-end delay. Review samples of skipped footage independently. Training only on selected windows cannot teach the system what it missed.


## Checks

Run `node test-history.cjs` for event merging, time ranges, handoffs, direction and asset matching on constructed records. Run `python check.py` for motion and classifier tests. Neither test establishes accuracy on field recordings.

## Browser edition and research

The [browser edition](web/README.md) includes local video selection, on-device detection, time-specific questions, whole-video summaries, a layered timeline and highlight replay. It runs separately from this Python service. The [early warning study](benchmark/README.md) records the limits of a simple pre-event baseline.

### Trained motion review

See [the temporal pilot](temporal/README.md) for browser inference, training from reviews, external evaluation, local Qwen verification and MMAction2 clip export.
