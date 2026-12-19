# GPU interaction review on a single RTX 4090

This is an offline review workflow. The dashboard runs locally in the browser and can read the resulting JSON. The optional [private bridge](lab/README.md#private-dashboard-inference) can send a video to a connected GPU on explicit request. The older Ollama service, browser detector and batch GPU job have different capabilities.

## Run one recording

Use a private working copy of experiments/scene-log on a CUDA host. Keep model files and derived reports outside the public web directory. Use only footage and models you have permission to process. Check dataset and Ultralytics licensing before redistribution or commercial deployment. This research run used public examples only.

The measured environment was Python 3.11.13, PyTorch 2.8.0 with CUDA 12.8, Node 22.14 and FFmpeg. Install matching PyTorch and torchvision first, then the dependencies below. The web/models.html page links to the pinned detector and pose files. Use the YOLO11n ONNX file and extract end2end.onnx from the RTMPose-t archive. The runner checks their SHA-256 hashes and requires ONNX Runtime CUDA. The optional YOLO26x export uses a different tensor layout.

```sh
umask 077
python -m pip install transformers==4.57.6 numpy==2.2.6 opencv-python-headless==4.12.0.88 onnxruntime-gpu==1.22.0 safetensors==0.8.0
hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --include '*.json' '*.safetensors' '*.txt' '*.jinja' --local-dir qwen
python benchmark/pair_review.py web/sample.mp4 campus.json --pose pose.onnx --yolo yolo.onnx --qwen qwen --batch-size 4
python benchmark/bulk.py /private/videos /private/new-reports --pose pose.onnx --yolo yolo.onnx --qwen qwen
```

Use a new output path. The batch command loads the models once, hashes each input, skips identical files and records per-file timings. Fixed-rate content of at least 4 fps is required. Transcode variable-rate phone recordings before analysis and use that exact same file in the dashboard. Hashing checks file identity, not report authorship. Use only trusted reports.

Select **Open video**, then **Analysis tools → Import GPU analysis**. The video SHA-256 and duration must match. The browser checks timestamps and box coordinates. Reports over 32 MB are rejected. For a long archive, prepare shorter overlapping extracts and retain their source offsets. Independent extracts do not preserve track IDs or merge counts across chunk boundaries. For the encrypted local ledger, import the report using the same command as a browser export in HYBRID.md.

## What each stage does

1. Decode at 4 samples per second. YOLO11n supplies people and low-score support detections. RTMPose-t estimates keypoints on stronger boxes. Node runs the same sparse ByteTrack adaptation used by the browser. Track IDs only apply to that recording.
2. Propose similarly sized nearby pairs using their relative positions, wrist distance and reach. Suppress overlapping proposals. No annotation file is read. The scan can miss tiny people, crossed tracks, invisible wrists, or events shorter than a sample interval.
3. Decode 16 ordered frames around each proposed event, normally spanning three seconds. Use a pair-centered 336 × 224 crop. Require four distinct grayscale thumbnails before interpreting motion. This rejects frozen inputs and simple loops. Activity in the background can still pass the check.
4. Ask Qwen3-VL for one interaction label. For a possible handshake, repeat with an alternative question on three views spanning three, four and two seconds. At least two votes retain the possible handshake. Remaining flags appear as unclear contact. The views are correlated and the vote count is not a probability. The report retains every candidate for analysis. The player surfaces handshakes and possible changes of holder. Other Qwen categories are experimental and excluded from incident claims.
5. Optional holding research uses a frozen DINOv2-small encoder, a trained classifier and wrist proximity. Add both `--holder-head holding-head.npz --dinov2 dinov2`. A possible change requires the same tracked object, two samples with a single holder, shared proximity and two samples with a different holder. Losing the item breaks that evidence. No real handoff detection rate has been established.

## Measured results

| Judge | Six-class clips correct | Handshakes found in continuous footage | Total flags |
| --- | ---: | ---: | ---: |
| Qwen3-VL 4B | 102/120 | 28/28 | 31 |
| Qwen3-VL 8B | 103/120 | 28/28 | 33 |
| Qwen3.5 4B | 101/120 | 28/28 | 35 |
| Qwen3.5 9B | 101/120 | 28/28 | 45 |

These are separate tasks on the same staged UT-Interaction source material. The first supplies pretrimmed clips. The second scans 20 full sequences without the action timestamps. Each flag can match one annotation only and must fall inside the annotated time interval and image rectangle. The full workbook includes extra actions omitted by the trimmed metadata. The 4B result is 90.3% precision, 100% recall and 94.9% F1 on this specific handshake test. We examined these sequences during development. They cannot establish general accuracy on new sites. The 8B model gained only one trimmed clip, used about 19.75 GB of peak PyTorch memory versus 10.86 GB and produced more unmatched flags. Keep 4B as the default.

The original full-frame sample summaries missed the greeting. With candidate-centered video the 20-second campus sample produced 13 windows and a single handshake proposal at 4.0 seconds. A human note places it at 4.1 seconds. The clip was used for development. In the final multi-view run the campus and 20 staged recordings took 167.3 seconds for 1,399.1 seconds of footage with another GPU job running. The workbook score stayed at 28 matches from 31 flags. This is offline throughput and excludes downloads and provisioning.

**Failure tests**. On 320-pixel-wide CRF 30 versions, the small detector recovered 24/28 staged handshakes, overlapping tiles 25/28, and YOLO26x 26/28. All three missed the campus greeting. The larger detector proposed the right area around 3.8 seconds but the primary judge missed it. On originals YOLO26x found all 28 with 32 flags and also flagged a second, uncertain campus interaction. Default multi-view checks of positives cannot rescue an initial negative.

We replayed each primary positive as a repeated central frame. The primary classifier still returned handshake for 31/32 original staged and campus windows and 4/10 extra surveillance windows. The frame-diversity guard then rejected all 42 frozen copies and 42 two-frame loops while retaining all 428 original windows checked. Four different frames do not prove that two hands meet. Keep a person in the review loop.

**Ordinary footage**. We processed the first 15 seconds where available on 100 Testing_Normal recordings from the mteb/ucf-crime mirror, then 88 additional intervals from the same sources extending to 60 seconds. This yielded 359 candidate windows and five primary flags. A final batch of 50 file inputs contained 49 distinct video hashes. The first run with optional holding inference processed 2,201 seconds in 161.8 seconds and raised ten flags from 192 windows. Eight came from one crowded scene, including repeated views at a counter. The second question across three crops retained only one of those eight at higher priority. These videos lack exhaustive greeting and handoff annotations. Normal activity can include greetings. These counts measure workload, not false positive rates.

**Final speed check**. We repeated the 49 unique inputs on the otherwise idle 4090 with the small detector, optional holding path, motion check and multi-view review. The 2,201 seconds of already-local footage took 99.85 seconds including 3.13 seconds of startup. This is about 22× playback speed for this batch. The median file took 1.17 seconds, 95th percentile 6.35 seconds and slowest 12.01 seconds excluding shared startup. Of 49 recordings, 39 triggered no pair window, so crowded scenes can be substantially slower. Three of the ten initial flags had support from two or more views, seven were unclear and there were zero transfer proposals. The same ten and three counts occurred with concurrent GPU work in 180.6 seconds. Browser import validation passed on 217 reports across five runs, including repeat runs on the same files.

**End-to-end perturbations**. Run benchmark/research/diagnostics.py and then the bulk command on diagnostics with an output folder called challenges. The original source triggered at 4.0 seconds. Mirroring preserved the greeting at 4.2 seconds and added a second uncertain flag at 7.5. Faster and slower versions triggered at 2.73 and 5.27 respectively. A frozen frame produced six proposals, all rejected before classification. Even a simple CRF 17 re-encode lost the greeting, as did trimming 1.5 seconds from the beginning. These are correlated tests of the same video. The primary model is sensitive to encoding and proposal alignment.

Use `--deep-review` with either runner to check motion-qualified negatives too. We ran this variant on all six diagnostics in 32.23 seconds. Three unanimous secondary votes recovered review windows at 4.0 seconds on the re-encode and 2.5 seconds on the trimmed clip, and also proposed an extra review at 17.2 seconds on the mirrored clip. The initial label remains in the report. Only unclear contact is shown for these disagreements. This setting was developed on these same examples and remains opt-in. No timing or accuracy claim for the default workflow includes it.

**Training**. We compared 112 VideoMAE probe settings using sequence-grouped development folds. The selected probe scored 47/60 on UT set 2. Tuning the final two blocks gave 49/60 including 9/10 isolated handshakes. The experimental fusion rule lost the campus greeting and is disabled. Qwen weights remained frozen.

For the holding classifier we used a filtered HICO-DET subset with one portable category and explicit hold/carry positives or negatives. Exact image hashes are disjoint. We compared 45 settings on 12,619 training and 3,316 validation images and refit on their union. On 4,104 test images with annotated regions we saw 2,553 true positives, 1,161 true negatives, 168 false positives and 222 false negatives (92.9% F1). This test gives the model the boxes.

| Detector proposal experiment | Annotated positives recovered out of 2,775 |
| --- | ---: |
| YOLO11n at 0.25 | 1,111 |
| YOLO11n with tiles at 0.10 | 1,606 |
| YOLO26x at 0.10 | 1,939 |
| YOLO26x with tiles at 0.10 | 1,969 |

The detector experiments require intersection over union of at least 0.5 for both boxes. They use ground truth to select the closest boxes, allow class-agnostic object matches and then require the holding head to score at least 0.5. The video workflow adds stricter tracking, class and wrist gates. Its recall may be much lower. No transfer was verified. The research weights remain private.

## Reproduce the audits

Run in an isolated working directory with the same web, temporal and benchmark directories. Set `PYTHONPATH=.:benchmark:benchmark/research`. Install xlrd for the original UT workbook and pyarrow 21.0.0 for HICO-DET. For the continuous audit place seq1.avi through seq20.avi and the unmodified web/sample.mp4 in original/. Use the UT-Interaction 110912 workbook. The scorer checks its hash. Use the actual number of windows for other detector variants.

```sh
export PYTHONPATH=.:benchmark:benchmark/research
python benchmark/bulk.py original verified --pose pose.onnx --yolo yolo.onnx --qwen qwen
python benchmark/research/report_log.py original verified --consistent > check.crops
python benchmark/interaction_audit.py ut.xls check.crops --expected 236
python benchmark/research/controls.py qwen original verified
python benchmark/research/diversity.py original verified
```

For model experiments, place the trimmed dronefreak/UT-Interaction mirror at ut/data with set1 and set2 metadata, the zhimeng/hico_det Parquets in hoi/data, and model snapshots in vmae and dinov2. Respect each source's usage terms. Use a fresh working directory for each dataset revision to avoid stale feature caches.

```sh
python benchmark/research/compare.py qwen
python benchmark/research/ut_vectors.py
python benchmark/research/probe.py
python benchmark/research/train_clips.py
python benchmark/research/holding.py
python benchmark/research/trainhold.py
python benchmark/research/holder.py yolo.onnx
python benchmark/research/holder.py yolo.onnx --threshold .10 --tiled
python benchmark/research/holder.py x.onnx --detector YOLO26x --threshold .10
```

The other research scripts are exploratory. speed.py, crop_judge.py and encode_pairs.py consume per-video JSON proposal arrays named by stem with a .pairs extension. Use the candidates field of each matching report. fusion.py uses incomplete trimmed annotations and is unsuitable for final reporting.

| Additional source | Revision |
| --- | --- |
| Qwen/Qwen3-VL-8B-Instruct | 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b |
| Qwen/Qwen3.5-4B | 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a |
| Qwen/Qwen3.5-9B | c202236235762e1c871ad0ccb60c8ee5ba337b9a |
| onnx-community/yolo26x-ONNX, onnx/model.onnx | 032eec52a570b81e5f9d66485b9322bd9b7f4053 |
| MCG-NJU/videomae-base | dc740ceda42fce44faed2ea03c6d447db72f6af9 |
| facebook/dinov2-small | ed25f3a31f01632728cabb09d1542f84ab7b0056 |
| dronefreak/UT-Interaction | 27d384a3d5a37cb4a79d1e6dab47d892d2a6abd6 |
| zhimeng/hico_det | 4d65d61c99931737c2b7a9636c7e3501eab69850 |

Qwen3.5 used a separate Transformers 5.5.4 environment with bfloat16 and thinking disabled. No downloaded repository code, pickle weights or model credentials are needed for inference.

## Dense review and evaluation

Use the [evaluation report](../web/evals.html) to compare the action model separately from the detector, tracker and Qwen pipeline. In the live player choose **Hide sample notes** or load `live.html#machine` to omit the curated campus notes. The sample uses cached predictions from a previous GPU run. A new local upload needs a matching JSON report or a connected private bridge for these GPU features. Review decisions remain in the session until exported. Raw evidence lists unconfirmed labels, including contradictions and weak scores. Some classes may be wrong even on consecutive frames.

For the dense profile, extract end2end.onnx from [RTMPose-m](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip) as m.onnx. Keep RTMPose-t as t.onnx. Use the same Qwen3-VL-4B and YOLO11n as above.

```sh
python benchmark/pair_review.py video.mp4 analysis.json --dense --deep-review --pose m.onnx --yolo yolo.onnx --qwen qwen --batch-size 4
```

Dense mode samples up to 10 Hz. It records post-suppression detections for the detector's 80 categories at scores of 0.15 and above. These are frame observations, not unique objects. Up to 16 people per sample enter pose and tracking. Lower-score boxes can support an existing track. An unexpectedly tall box enclosing two predictions is withheld from dense association to avoid learning a merged trajectory. A missing box stays missing. Weak boxes are dashed. Track IDs are temporary within each clip. The pose rule looks for both wrists spreading and returning relative to the shoulders. Low-drift movements get playback cues. No gesture implies intent.

Deep review uses three additional Qwen views even on negative primary labels. Three handshake votes against another primary label trigger contact review. A small wrist gap can surface that disagreement as a possible handshake. The raw primary label remains available. Overlapping alerts with shared tracks can be grouped in the player. Distinct actions can be grouped incorrectly. The benchmark retains ungrouped windows. No all-clear follows from an empty report.

## Reproduce training and validation

The action experiment fine-tunes the last two or three VideoMAE encoder blocks plus a six-class head. It never updates YOLO, RTMPose or Qwen. The research checkpoint is separate from the production pipeline. Do not commit or distribute dataset footage or trained weights.

Start in a fresh private working copy. Use the above environment with torch 2.8.0, torchvision 0.23.0 and a local FFmpeg executable. Place UT-Interaction (`dronefreak/UT-Interaction`, revision `27d384a3d5a37cb4a79d1e6dab47d892d2a6abd6`) in ut/data/set1 and ut/data/set2 with metadata.jsonl. Use `MCG-NJU/videomae-base` revision `dc740ceda42fce44faed2ea03c6d447db72f6af9` in vmae. Check model.safetensors SHA-256 against `bc053ca2840a038b1068269a4eec06ca569689e9a1ed9376a5b2b8a111be5290`. Use the [20 normal clips](MOTION.md) from mteb/ucf-crime revision `8d783bb55269300114f9773a3c068b48a4940e4a`, trimmed to the first 15 seconds with FFmpeg, no audio, libx264 veryfast CRF 17. Store as normal/003.mp4 etc. Use an isolated filesystem supporting hard links.

```sh
python benchmark/research/robustness.py
python benchmark/research/diagnostics.py
python benchmark/research/replay.py
python benchmark/research/window_transfer.py web/sample.mp4 dense-campus.json windows.json
python benchmark/supervisor.py comparison.json --campus standard-campus.json dense-campus.json --replay replay.json --transfer windows.json > scores.json
python benchmark/scorecard.py scores.json > evals.html
```

Repeat the supervisor command with `--gate` to get a nonzero exit on a hold or a pipeline regression. All supplied input pairs must match. Set 1 chooses one challenger by the sum of original and reduced-resolution macro F1 across five recording-level folds. The reduced-resolution stress test resizes to 80 pixels and back. Final training uses all of set 1 and one seed per model. Set 2 is excluded from that training and selection. It has been examined before, so it is a regression set. The grouped bootstrap describes this small sample only. Promotion requires no class recall losses, no reduced aggregate accuracy or macro F1, no loss of handshake precision, and a positive lower confidence bound on clean improvement. Passing qualifies a model for further independent testing only.

The replay gate covers supported handshake precision and recall, ordinary alert load, frozen frames, lost positive controls and named campus probes. It does not validate every object or find omissions shared by the reviewer and model. For a new camera, collect independently timestamped labels, including empty intervals, before looking at any outputs. Keep ambiguous cases separate. Score per-event matches, ID changes, missed spans and false alerts per camera-hour before releasing changes. Never train on the final test cameras.

### Current run

The scorecard uses [paired scores](results/paired-scores.json) and the [development and test predictions](results/video-mae-trials.json). Run `python benchmark/scorecard.py benchmark/results/paired-scores.json > web/evals.html` to rebuild it. The four development trials used 48/60, 47/60, 48/60 and 48/60 correct on clean clips. Trial 3 won among challengers on the combined development criterion. The new checkpoint was held back. Both heads made incorrect forced choices on the two reviewed campus handshakes. The results are for separate systems. The GPU event scanner does not run the VideoMAE head.

On the same 86 replays, standard per-file processing summed to 131.4s versus 334.9s for dense and deep review, for 616.5s of source. Timings exclude startup and include some GPU contention with training. An interrupted standard batch resumed after rebuilding the frozen control. The corrected frozen input was 61 frames. Both profiles produced zero supported alerts there. The final dense campus clip took another 20.1s on the warm worker. In the ordinary set, both profiles flagged a handshake near 3s in store clip 024. A visual spot check showed people walking near the checkout. The clasp remains unverified. Dense review added 12 arm cues across the ordinary set. Dense mode carries a higher review burden and is optional.
