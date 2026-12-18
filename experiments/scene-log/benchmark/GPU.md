# GPU interaction review on a single RTX 4090

This is an offline review workflow. The dashboard runs locally in the browser and can read the resulting JSON. It never submits a video to a rented GPU. The older Ollama service, browser detector and batch GPU job have different capabilities.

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
