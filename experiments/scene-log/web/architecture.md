# FoundryyyVision — Scene Log architecture

## 1. What exists today

Scene Log is a video review system that turns a recording into moments a person can inspect, label and query. The strongest current workflow is reviewing a known camera view, identifying where motion or interaction deserves attention, then replaying the evidence. A reviewer can correct a result without silently changing the model.

The implementation lives in experiments/scene-log on the feature/local-video-notebook branch of StayFrosty-ctrl/FoundryyyVision. The repository also contains a separate sports platform. Its advertised camera streaming, identity, sports calibration, FastAPI and tracking components do not describe the deployed Scene Log player.

The browser and batch scanner can now feed a common encrypted ledger by explicit import. The older service still has a separate database.

1. The private hosted site serves static files. Its root opens the video player. The read-only sample archive lives at archive.html. The live.html page analyzes selected video files inside the browser. It can show object boxes, review movements, create time-and-position marks, answer supported questions and export JSON.
2. The local Python service indexes multiple recordings, stores evidence in SQLite and sends selected images to a local vision-language model through Ollama. It has its own dashboard and review UI.
3. The offline tools train and test movement and pair classifiers, extract pose evidence, and run optional visual experiments. An operator moves data between these tools and the player using files. A browser export does not automatically update the service database or start training.

The hosted app does not require a paid model API. The browser's answers come from local measurements, templates and review notes. The hosted site does not have an always-on GPU or an Ollama server behind its question box.

## 2. End-to-end data flow

Browser path

    Local file or bundled sample
      → HTML video decoder and canvas
      → NanoDet or YOLO11n in a Web Worker via ONNX Runtime Web
      → Person boxes, other object boxes and lower-score support boxes
      → Time samples, short tracks, movement rules and temporal CNN
      → Review candidates, selected highlights and templated answers
      → Reviewer decisions, marked coordinates and local JSON export

Optional interaction path

    Original video + browser JSON with sampled person boxes
      → RTMPose-t on nearby people
      → Wrist and shoulder measurements
      → Broad arm review or tracked-pair ranking
      → Local JSON report loaded into the player
      → Replay and human confirmation

Local recording index

    Recording + camera label + recording start time
      → Temporary local file
      → FFmpeg samples and OpenCV change detection
      → Four-frame evidence sheets and optional NanoDet tags
      → SQLite work queue
      → Local Ollama vision model and validated event records
      → Search, correction, event counting and optional review ranking

The three paths have different timing, data retention and failure modes. There is no shared event bus, distributed job scheduler or automatic synchronization between them.

## 3. Browser playback and inference

Files: web/live.html, live.js, studio.js, studio.css, detect.js, layers.js.

The player uses the browser's video decoder. Selecting a file creates a local blob URL. Switching videos revokes the previous URL and clears the previous samples, decisions and pose report. The app has no video upload request in this flow. Playback analysis is best-effort. A busy worker, browser throttling, hardware speed, seeking and video codec affect the effective scan rate.

A full scan seeks to half-second intervals starting at 0.25 seconds. It waits for a decoded frame and detector response before moving ahead, then restores the prior playhead. The scan can be stopped. A separate generation counter discards stale responses after seeks or resets. A scan timeout can leave partial coverage. A sample count or coverage percentage measures how much of the planned time grid was sampled, never how many real events were recognized.

The player letterboxes frames to 416 pixels for NanoDet or 640 for YOLO11n. A worker uses ONNX Runtime Web 1.22, tries WebGPU and falls back to SIMD WebAssembly. Multiple CPU threads require browser cross-origin isolation. A compatibility worker retains the older NanoDet runtime. Optional local model files are hash checked. See models.html for exact sources and licensing.

Grounding DINO tiny searches a paused frame for an English phrase such as white paper. Its candidate boxes appear under Objects. This separate search uses CPU and can require gigabytes of RAM. It does not continuously track the prompted object.

The selected classes include person, bicycle, car, motorcycle, bus, truck, dog, backpack, handbag and suitcase. The standard display threshold is 0.45. Dogs use a higher cutoff of 0.72. Person proposals down to 0.22 can support gap recovery. A class score measures a detector match. It does not measure whether an action occurred. Garbage bins and sheets of paper are outside this detector's configured class list.

The detector runs separately from the page UI, but frame preparation, small-object analysis, trajectory reconstruction, summaries and presentation still use browser resources. The video player handles files, not an RTSP camera fleet. The model does not listen to audio.

## 4. Coordinates, tracks and the temporal motion model

Files: web/association.js, temporal.js, recovery.js, motion-weights.js, summary.js.

A sample has a media time t in seconds, a list of boxes, optional support boxes, a cut flag and small-item observations. Each box uses normalized left, top, right and bottom coordinates. The origin is the upper left of the decoded picture. These are image coordinates, without a calibrated ground plane. A small pixel distance can correspond to people at different physical depths.

Sparse ByteTrack is the default. Independent Kalman filters predict center, aspect ratio and height. Hungarian assignment matches high-score boxes first, then lets weaker detections sustain recent tracks. Weak detections cannot start tracks. A displacement check supplements overlap for low frame rates. It is an adaptation of ByteTrack. Tracked displacement provides movement evidence. Pixel differences still help identify cuts.

The optional original tracker links person detections using size change, relative displacement and a constant-velocity prediction whose penalty is capped to accommodate turns. Candidate associations are sorted by cost and assigned one-to-one. It can bridge one missing half-second observation. It starts fresh across cuts or substantial timing gaps. IDs are temporary within one scan. The tracker does not establish a person's identity across cameras or visits.

The motion model is a small temporal convolutional network, or TCN. A centered window spans five regular observations at 2 Hz. It needs about one second of future evidence. At each observation it uses relative horizontal and vertical position in person-height units and the distances to the two nearest comparable people. Neighbor distances are capped. It receives no absolute timestamp, file name, human caption, face identity or raw pixels.

Two width-three convolutions, a 32-channel ReLU hidden layer and three sigmoid outputs use 707 learned parameters. The outputs rank possible reversals, approaches and close passes or separations. Per-class thresholds, neighbor checks and overlap suppression turn outputs into candidates. A high score is not calibrated confidence that two people touched.

Combined mode merges geometry rules, tracked model results and selected recovery proposals. The review source control also exposes rules alone, the initial model, the feedback-trained model and tracked inference. Lower-score support detections are used selectively. Simply accepting every weak box previously inflated the number of alerts.

A separate reversal check looks for the same track on both sides of a pivot, compares displacement legs up to two seconds away and checks that they point back toward the same side of the pivot. Weak or incomplete evidence stays available for review. A change in apparent person size is flagged separately because posture and camera zoom can mimic movement in depth.

## 5. Small objects and watch areas

Files: web/details.js, activity.js, live.js.

Small items use a higher-resolution canvas capped at 960 pixels on its longest side. The heuristic looks for connected bright regions near person boxes, checks geometry and local contrast, and joins repeated narrow or broad shapes across nearby samples. It can detect a bright patch without knowing what material it is. Clothing, reflections and signs can be false matches. Dark items, occlusion and limited resolution can eliminate the signal entirely.

A user can mark any visible object with a name, even when the detector lacks that class. Such a mark is a reviewer observation. It does not add a new object class or automatically track the item through later frames.

A watch area is a normalized rectangle. The rule checks the bottom center of matching person or vehicle boxes and groups repeated presence into intervals. The duration threshold is configurable. Different people can contribute to one interval. A zone flag is evidence of presence in the image area, not an identity-aware dwell timer.

## 6. Pose and physical interaction analysis

Files: temporal/arms.py, gesture.py, pairs.py, pair_benchmark.py, pair_audit.py and benchmark/people.py.

Browser pose inference runs on up to twelve person crops per sample. The review queue includes wrist proximity. An object near one person’s wrists twice, then both, then the other person twice can flag a possible transfer. This geometric check cannot verify holding or exchange. A dedicated hand-object contact model is still needed. Optional trained pose ranking uses 18 temporal features. The trajectory TCN remains available for path events.

RTMPose-t is a frozen, checksum-checked ONNX model. The local script crops around nearby person boxes, estimates 17 COCO body keypoints and projects them back to the original picture. Wrist confidence, arm extension toward the other person, vertical position and wrist separation provide the first level of evidence.

The broad arms.py workflow samples around 8 Hz. It retains unilateral reaches, groups repeated wrist proximity and prioritizes pairs that appear stable. It is useful for catching short possible interactions, but spatial merging can mix different individuals in a crowd.

The first gesture experiment, gesture.py, learned a balanced ridge classifier from up to 24 frames in a centered pair crop. It worked well on presegmented examples but performed poorly on the campus video. A fixed crop could include a different person as people crossed. The dashboard does not treat that score as a verified handshake.

The newer pairs.py path uses the existing JavaScript association routine through Node.js. It preserves ordered pairs of local track IDs. It samples pose around 5 Hz, or around 8 Hz when the input frame rate is below 15. It evaluates nearby people and reuses each person's pose within a frame.

For each repeated wrist match, a window extends about 0.81 seconds in either direction. Ten inputs describe wrist match frequency, elapsed match span, observation span, center drift, median shoulder spacing, spacing range, spacing variation, vertical shoulder offset, fraction of samples within a spacing band and fraction of unilateral reach observations. A balanced ridge fit learns ten coefficients plus an intercept. The score can fall outside zero to one. Its 0.5 decision cutoff is a ranking rule.

Priority requires limited drift for scored windows. A short, stable track with repeated evidence can enter through a separate fallback. Nearby duplicates are suppressed within two seconds. A secondary cue checks sustained bilateral arm extension with sufficient wrist confidence and low drift. The cue is recorded as a mutual reach. It does not verify a handoff.

The broad and tracked reports are alternatives in the import UI. Loading a new arm report replaces the previous list. Report validation checks clip name, duration and event fields, but does not cryptographically bind the report to video content. Keep the matching original recording and export together.

## 7. Dashboard, highlighting and evidence

The separate archive at archive.html shows a 79.5-second OpenCV sample history with five reviewed windows, evidence sheets and search. Its object chips can isolate a class in a snapshot. The interactive player bundles the first 20 seconds with cached detections and pose evidence. The hosted root opens the player.

The filmstrip and event list follow media time. A selected point appears only while paused on that moment. During playback the player shows short-lived outlines for matching person tracks. Imported pairs use the report's track IDs. The sample uses separate 10 Hz tracks, so it associates nearby people by position. Manual object marks do not invent a track. The continuous Tracks control starts off. The player interpolates nearby observations with the same ID and avoids extending a box across a long gap or known cut. Browser video-frame callbacks drive overlays where available.

The interactive view groups the player, moments, question box and expandable summary. Advanced sections preserve the scan, watch area, model source, arm report import, missed-event log, event queue and JSON export. The moments list is a selection of evidence. Detailed queues contain additional proposals.

Selecting a moment seeks to its timestamp and highlights an image region when coordinates are available. A manual mark pauses playback. Choose Object or Handshake, optionally name the object, and tap the target in the frame. The player stores the time and normalized point. A rectangle around a point is an inspection aid, not a segmentation mask. The mark is local to that moment. A user can remove it. Time-only notes lack a precise region.

The campus handshake at 4.1 seconds is a reviewed annotation. The offline GPU runner independently proposed the same interaction at 4.0 seconds. Its video input contains neither the review nor the time of interest. The pair was observed together for approximately 0.4 seconds, with two nearby wrist observations spanning 0.1 seconds. The candidate at 7.9 seconds is a possible interaction. An exchange remains unverified. The two white-item notes are reviewed descriptions. Cached example thumbnails and notes are specific to the sample and are excluded from new uploads and motion-model features.

Browser export includes the video SHA-256, clip name, duration, watch settings, summary, findings, movement candidates, arm observations, person samples, reviewer decisions and nearby observation windows. It does not embed the original video. Export before reset, changing files or reloading. There is no general session restore from the exported JSON.

## 8. Summaries and questions

Files: web/summary.js, chapters.js, live.js, history.js and the sample archive.

The browser generates English from structured measurements and notes. It can report the peak sustained person count, broad movement directions, pauses, watch intervals, vehicle labels, view changes and selected interaction times. The peak is simultaneous detections rather than a unique-person count. Two people crossing can split or merge tracks.

Questions are routed by recognizable wording. A request for a summary can start a full scan when coverage is incomplete. Timestamp questions look for a nearby sampled frame. Movement questions use the selected review source. Hand-contact and transfer questions distinguish reviewed notes from candidate evidence. The Show evidence action jumps to a relevant time when available. Unsupported phrasing can fall back to a general summary.

The archive has sample-specific reviewed answers. The Python service has a separate historical search path based on structured records, date ranges and synonyms. Neither the browser's question box nor its read-only archive sends an arbitrary conversation to a remote language model.

## 9. Legacy local indexing service and Qwen

Files: app.py, engine.py, fast.py, learn.py, dashboard.html, index.html and history.js in the scene-log directory.

The default local service listens on 127.0.0.1:8770. Ingestion accepts one scan at a time and requires the clip name, camera name and recording start. The camera and start combination is unique. The browser supplies the recording time, so incorrect clock or timezone information shifts historical results. The service checks for space for the temporary file plus a 256 MiB margin.

FFmpeg decodes sequentially at two frames per second into padded 448 × 252 RGB images. OpenCV compares 224 × 126 grayscale views. The change detector compensates for broad brightness changes and, where appropriate, estimates a partial affine transform from sparse optical flow and RANSAC. It compares aligned frames when enough reliable points survive. This helps with some camera motion. Parallax, cuts, low texture, rapid movement and handheld footage can still break the assumptions.

The scanner retains a short history, opens a window on motion and requires at least two motion hits. Four quiet samples or about 16 seconds of activity close the window. Cuts reset the working history. Four evenly spaced evidence frames are assembled into one 896 × 504 JPEG with recorded offsets. This reduces model calls and can omit a brief action between frames.

Optional local NanoDet inference supplies tags and boxes for the four views. The scanner writes each candidate to SQLite as Queued. A background worker selects the next queued window, marks it Analyzing and sends one JPEG grid to Ollama at 127.0.0.1:11434/api/generate. The default model is qwen2.5vl:7b, configurable through SCENE_MODEL for the server. The request specifies a JSON schema, temperature zero, a 400-token prediction limit and a 600-second timeout. The calling code disables redirects and proxy use for that request.

The model proposes up to four events. Supported objects include bin, car, truck, person, package, bicycle, door and other. Actions include moved, arrived, departed, walked, exchange, opened, closed and other. Direction is forward, reverse or unknown. Additional fields include color, from, to and detail. The parser validates the response structure. A valid response can still be factually wrong.

A nonempty result becomes Suggested. Empty results become Filtered. Failures become Model error and can be requeued. A recording may be Indexed while labeling is still pending. Startup requeues interrupted inference and marks interrupted video scans separately. The temporary video copy is normally deleted after scanning. Retain originals for later replay.

The separate temporal/review.py tool can send four crops around selected motion proposals to local Qwen. It returns unverified suggestions. VideoMAE experiments and action-clip export are research tools. SAM, OC-SORT, V-JEPA, an ST-GCN and a fine-tuned Qwen model are not running in the deployed dashboard.

## 10. Local storage and HTTP interface

SQLite file: data/scene.db. The clips table contains name, camera, recording start, scan state and progress. The windows table stores clip references, four offsets, JPEG evidence, boxes, tags, features, model name, original events, revised events and state. The priority table stores review-ranking coefficients and sample count.

Local routes

- GET / serves the local dashboard. GET /review serves the review interface.
- GET /index returns recording and window metadata, review ranks and model configuration.
- GET /image/{id} returns a JPEG evidence sheet. GET /boxes/{id} returns its detections.
- POST /scan accepts the recording body and query parameters name, camera and start.
- POST /review accepts a confirmed or dismissed revision, or a retry of a failed window.
- POST /train fits review priority. POST /disable clears the priority model.

The local service checks Host and checks Origin for writes. This is a single-user service without a production authentication layer. Keep it on loopback. The SQLite evidence is unencrypted. File permissions, disk encryption, backups and deletion are the operator's responsibility. Exported names, times, coordinates and notes may be sensitive. The hosted static site and a cloud-hosted Python service have different privacy boundaries. Running the Python service in the cloud moves ingestion and evidence storage to that machine.

Historical search groups nearby compatible records using camera, action, object, direction, time and asset or color hints. A reviewed asset ID is needed to support stronger return claims. A departure followed by an arrival alone cannot establish that the same vehicle returned. A query such as “Did the bin move seven times in two days?” depends on complete recording coverage, correct timestamps, adequate labels and deduplication. A zero count means no matching record was found.

## 11. What learns from feedback

The motion TCN was trained with NumPy and Adam using seed 7531, 27,000 simulated trajectories and 4,500 synthetic validation paths. The reviewed checkpoint added four positive and eight rejected campus examples with noisy mirrored augmentation. These represent 12 original real examples. Augmented variants do not increase independent scene diversity.

The export-to-training path extracts spatially localized movement reviews. It skips unrelated labels, missing coordinates and ambiguous associations. The training script produces model JSON. A packaging step updates browser weights and a separate deployment publishes them. A mark by itself does not retrain the model.

The tracked-pair ridge classifier uses pose windows and handshake annotations. Its training script saves weights locally. The browser consumes the resulting evidence report. It does not train the classifier or run RTMPose in the page.

The service review-priority ranker in learn.py uses brightness, contrast, changes and tag indicators. It requires at least five confirmed and five dismissed windows. It predicts which queued evidence may deserve attention. It cannot recover events the upstream scanner skipped. Training that ranker changes no Qwen, NanoDet, pose or motion weights.

No automatic online learning is enabled. Keep model versions, settings, labels and evaluation recordings separate. A new correction should become a regression case, followed by an explicit training run and evaluation on untouched cameras.

## 12. Evaluation record and interpretation

The motion pilot recovered four of five selected external probes after selective recovery. Another set of later windows recovered two of three. These are sparse targets with incomplete negative labels. They do not measure precision or general accuracy. In the campus recording, 7 of 17 neural reversal proposals had supporting path geometry. This measures corroboration, not the number of true turns.

The isolated interaction study used 120 segmented UT-Interaction examples. Set 1 was used for development and Set 2 for testing. The selected cropped model found 9 of 10 handshakes and generated one false alert across 50 other examples, yielding 90% F1. Reducing resolution to 96 pixels high produced 85.7% F1. On the crowded campus clip, fixed crops missed the known handshake and produced four unsupported alerts. That failure motivated tracked-pair analysis.

The full-recording experiment processed the 20 original UT sequences, totaling 1,379.1 seconds. It reused source scenes from the segmented study. The second set was excluded from fitting the new pair model. Event matching required both a labeled time interval and a location inside the annotated rectangle.

Standard evaluation list, Set 2

- Repeated wrist proximity matched 9 of 10 targets, with 12 unmatched alerts. F1 was 58.1%.
- Tracked review priority matched 9 of 10 targets, with 6 unmatched alerts. Precision was 60%, recall was 90% and F1 was 72%.

Additional audit of the same predictions

- The original annotation workbook also lists six handshakes under additional actions. They account for all six unmatched priority alerts. Using all 16 handshake labels and one-to-one matching, the baseline matched 15 with six unmatched, giving 81.1% F1. Priority matched 15 with no unmatched alerts, giving 96.8% F1.
- The remaining miss was sequence 13. Both people were tracked, but the estimated wrists stayed outside the proximity cutoff. A subsequent mutual-reach heuristic added a replay cue at 61.33 seconds. This was developed after inspecting that miss and is excluded from the independent model score.
- Twenty additional short normal-activity excerpts produced no priority alerts. Many had no eligible pair and lacked exhaustive gesture ground truth. This is a limited check.

These are different scoring protocols on familiar material. F1 is the harmonic mean of precision and recall. It is not an overall percentage of everything understood. There is no validated general 70% accuracy claim, unique-person accuracy, intent prediction, reliable object-transfer rate or summary-quality score.

Data credit: M. S. Ryoo and J. K. Aggarwal, UT-Interaction Dataset, ICPR SDHA 2010. Campus recording: OpenCV vtest.avi. Check original rights and licensing before redistributing any research material. The benchmark videos and fitted pair weights are outside the hosted bundle.

## 13. Operating and verifying the system

Run these commands from experiments/scene-log in a clean checkout. Use Python 3.11 or 3.12, Node.js 22 or newer and FFmpeg. The browser can be used without the Python indexing service.

Browser-only local server

    cd web
    python -m http.server 8780 --bind 127.0.0.1

Open http://127.0.0.1:8780/live.html. Use Open video, then Scan & detection layers, then Scan full video. Review the highlights and export the log before leaving.

Optional local indexing service

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python fast.py
    ollama pull qwen2.5vl:7b
    python app.py

Install and start local Ollama separately. Keep its cloud features disabled for local-only use. The fast.py step downloads and verifies optional NanoDet weights. Open http://127.0.0.1:8770. The local Python dashboard is a separate application.

Optional pose report, with the original clip and a matching browser export

    python -m pip install onnxruntime==1.22.1
    python temporal/arms.py video.mp4 export.json end2end.onnx > arms.json
    python temporal/pairs.py video.mp4 export.json end2end.onnx --weights pair.json > pairs.json

Use either report under Interaction review & objects. The tracked command additionally requires a fitted pair.json. See temporal/README.md for the RTMPose archive source, checksums, dataset layout, training, benchmark replication and the workbook audit using xlrd. The model files are not bundled with this document.

Regression commands

    node web/studio-test.cjs
    node web/summary-test.cjs
    node temporal/test.cjs
    node test-history.cjs
    python temporal/test_pairs.py
    python temporal/test_review.py

The studio test simulates player and DOM operations. It does not verify a physical mobile device, real display layout, codec behavior or sustained browser inference speed.

## 14. Engineering priorities

1. Freeze a new evaluation set organized by camera and recording day. Independently annotate quiet periods, missed moments, occlusions, simultaneous interactions, carried items, returns and camera movement. Keep near-duplicate clips out of training.
2. Measure each stage separately. Record detection coverage, track fragmentation, event precision and recall, duplicate rate, false alerts per hour, time-to-first-result, processing time per video minute, peak memory and summary omissions. Report class-specific results with uncertainty.
3. Build a unified event record with recording hash, clip time, wall time, frame references, track IDs, model and rule versions, evidence type, human decision and revision history. Preserve originals and make replay reproducible.
4. Improve long-video handling with bounded queues, resumable processing, overlap around chunk boundaries, persistent progress and time-indexed retrieval. Verify each optimization against missed short gestures.
5. For handoffs, require visual evidence of an item before, during and after contact. Measure who appears to hold it on each side of the event. Keep greetings, proximity, occluded exchanges and verified transfers separate.
6. For a future home-network deployment, add authenticated access, encrypted transport, storage limits, retention rules and tested restoration before exposing the local service beyond loopback.

The practical review question is whether an observer can follow a summary sentence back to the supporting time and picture, see the evidence source, correct an error and verify that a future model performs better on different recordings.

## 15. Tracker evaluation

On the campus clip, YOLO11n plus the new tracker recovered three of four motion probes versus one with the original association. NanoDet recovered three with either. On 20 cached surveillance clips the new tracker recovered four of five probes with 43 flags. Original selective recovery matched four with 32 flags. These sparse labels do not measure overall precision. No Mac GPU speedup has been established.

## Local analysis and optional rented GPU review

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


## GPU interaction analysis and evidence

The optional offline runner is benchmark/pair_review.py. For multiple videos use benchmark/bulk.py. Both load local model files. The dashboard does not send files to the GPU. Model selection, setup, source revisions and audit commands are in benchmark/GPU.md in the repository.

The default detector is YOLO11n at 640 pixels and four samples per second. RTMPose-t estimates wrists on stronger detections. The sparse ByteTrack implementation links observations. The pipeline scores similarly sized pairs by proximity, reach and wrist separation. It suppresses overlapping proposals and gathers 16 frames around each candidate. Repeated still frames and short loops can fool a video model. A minimum of four visually distinct thumbnails is required. Background movement can pass this test.

Qwen3-VL 4B classifies the central pair in each clip. Possible handshakes receive another question on three crops spanning two, three and four seconds. The player labels proposals with fewer than two supporting views as unclear contact. These correlated votes help order the review queue. They do not establish contact. By default, an initial miss does not trigger this second pass. With --deep-review the same three checks also run on negative windows that have enough visual change. If all three suggest a greeting, the dashboard shows unclear contact and keeps the original disagreement in the report. This costs additional GPU time and can add false alerts.

The pair-review-v1 report includes the source SHA-256, recording duration, detector and model family, timestamped person tracks and unconfirmed proposals. Open the identical file in the dashboard and import its report under Analysis tools. The local encrypted ledger also accepts these reports. Model inference and manual decisions remain separate.

The optional holding classifier combines DINOv2 features from the person and object, a detail crop and geometry. An object track must show one holder, shared proximity and a different holder on multiple samples to generate a possible transfer. Classification of a single still image cannot establish a transfer.

On 20 staged UT-Interaction recordings, the GPU workflow matched 28 annotated handshakes with 31 flags using one-to-one time and region matching. Reducing the width to 320 pixels and compressing the clips left 24 matches. This is a development benchmark. It cannot establish performance across unseen cameras. On ordinary surveillance footage the judge sometimes confused people seated together with a greeting. Review the source before treating any candidate as fact.

A separately fine-tuned VideoMAE experiment classified 49 of 60 isolated clips from the second UT set correctly. The new holding head reached 92.9% F1 on 4,104 annotated person-object regions. Automated localization loses many of these examples. Neither model was promoted to automatic event confirmation. The dashboard requires manual decisions and Qwen weights remain unchanged.
