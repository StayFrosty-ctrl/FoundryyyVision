# Video model lab

This experiment asks two separate questions. Can a model classify an already selected clip? Can it find the same action in a whole recording without a proposed time or bounding box? The second test includes quiet periods, simultaneous interactions and repeat alerts.

## Recorded run

Eight H100 GPUs ran the experiments on public research footage. The RunPod balance fell by $9.6070 including delayed charges. Two previous runs totaled $0.3283. The measured series total was $9.9354 against a $10 ceiling. No per-stage bill was available. GPU stages overlapped, so dividing this total into separate invoice amounts per experiment would be misleading.

| Experiment | What changed | Held-out result |
|---|---|---|
| Dense scan | Seven-class temporal head, full frame and overlapping tiles | 48 correctly named events in 79 alerts |
| Second scan | Four heads, two encoders, temporal smoothing, duplicate suppression | 56 correctly named events in 65 alerts |
| Clip training | 32 configurations × three checkpoints per encoder and dataset | VideoMAE 1,030/1,357 HMDB and 3,650/3,769 UCF |
| Alternative encoder | V-JEPA 2 with the same search protocol | 946/1,357 and 3,450/3,769 |
| Language model | Qwen3-VL 8B, fixed vocabulary, no updates to its weights | 855/1,357 and 3,038/3,769 |
| Motion check | Separate trained binary classifier for moving video versus repeated or panned photographs | VideoMAE version rejected 10,252/10,252 synthetic controls and incorrectly rejected seven real clips |
| Interaction adaptation | Low-rank updates to VideoMAE query and value weights, with a temporal classifier | 89/108 UT and 98/120 Oxford, compared with 94/108 and 90/120 for the frozen encoder head |

The browser player continues to run local tracking. The lab shows recorded outputs. Neither Qwen nor YOLO was retrained. The small temporal heads learned from video tokens. The adapter changed effective weights in the last two VideoMAE blocks. The five-crop vote is an experiment with correlated views. Its incorrect label at 17.3 seconds is a regression case, not evidence of a push. Campus bookmarks are human review labels. The independent caption pass watched 701 overlapping windows over 21 videos using no proposals. The separate contact test used the frozen location and time proposals in ../research/contact-windows.json.

### Measurement boundaries

- Dense timing uses UT sequences 1–10 for fit and five-fold selection. Sequences 11–20 contain 86 annotated intervals. A prediction can match one interval if its center falls inside. Typed evaluation also requires an exact class match. This does not measure spatial accuracy. The first scan located 50 events and the second located 58. The latter yielded 89.2% precision, 67.4% recall and 76.8% F1 ignoring label. Exact action F1 was 74.2%. We designed the second pass after inspecting first-pass results. Treat that comparison as exploratory. The first pass averaged 49.0% typed F1 across 48 additional training seeds. No seed replication claim is made for the four-head ensemble.
- Both dense passes missed the campus interactions. UT is staged. Object ownership, displacement, path changes and arbitrary new activities do not acquire the six-class scan's scores. The scan covers handshake, hug, kick, point, punch, push and a background class. Full-scene captions are open-ended and unverified. No event score estimates intent.
- The nine-way interaction test uses a separate unit of evaluation. Of 223 proposed UT windows, 109 were used for training and 108 for testing. Six ambiguous test windows were excluded. Oxford used 180 training and 120 test clips. TV splits use numbered clips. They do not establish disjoint shows or locations. The additional 21 campus proposals never enter training.
- UCF101 uses official split 1 test membership and three development groups per class for validation. HMDB51 uses a custom filename-group split. The archive filter discarded 40 UCF and 10 HMDB entries with duplicate size/CRC signatures. Archive checksums and a source-group check run before training. These checks cannot rule out all visual duplicates or overlap with a pretrained encoder's original data. The 20,036 clips include both training and evaluation. The test partitions total 5,126. Augmented views are correlated and are never counted as new recordings.
- Some UCF containers ended early. We recovered 222 rows by decoding to the actual end and invalidated their cached features. The consolidated runner prepares and checks all shards before training. The initial run overlapped preprocessing and model fitting, and the decoder endpoint was adjusted during preparation. A replay can differ slightly. The six-view tests cover clean, reduced resolution, moving obstruction, blur plus dimming, reverse and center crop. Reverse playback can change the meaning of an action. Its score measures persistence of the source label. Qwen receives uniformly sampled frames with normalized timing on the square and broad clip tests.
- The nearest-neighbor test uses frozen video features. The browser's **Find similar motion** uses local paths over three seconds and does not identify people across recordings. The few-example trials resample 1, 3, 5 or 10 training clips per class across 25 seeds. Removing a query class from the gallery simulates a missing category. These trials do not establish novel-event recall in live footage.

## Run an offline scan

Use a CUDA machine with PyTorch, torchvision, transformers 4.57.6, safetensors, numpy 2.2.6, opencv-python-headless 4.12.0.88 and xlrd. Extract the private checkpoint bundle into a folder named by WEIGHTS. Run from experiments/scene-log in the checkout. The bundle omits the original encoders and the video files. Use the pinned snapshots below. Check upstream model and dataset terms before redistribution or commercial use.

```bash
export PYTHONPATH="$PWD/benchmark/lab:$PWD/benchmark/research:$PWD/benchmark"
: "${WEIGHTS:?Set WEIGHTS to the extracted private checkpoint directory}"
(cd "$WEIGHTS" && sha256sum -c manifest.sha256)
hf download MCG-NJU/videomae-base-finetuned-kinetics --revision 488eb9a0565f257b32866000305c8178965eb9f6 --include config.json model.safetensors --local-dir "$WEIGHTS/kin"
hf download facebook/vjepa2-vitl-fpc64-256 --revision b3c1679b7c34d3255ef3547f27c7b226aefab26f --include config.json model.safetensors --local-dir "$WEIGHTS/jepa"
python benchmark/lab/infer.py web/sample.mp4 "$WEIGHTS" scan.json
```

Use **Import GPU analysis** in the player with the matching original video open. The file hash prevents importing a report against different footage. The offline path assumes constant frame rate and processes eight seconds at a time with two seconds of context on each side. The model estimates times only. It cannot place a tracking box. The player shows an unverified cue and can preserve an independent tracking report. See the [end-to-end GPU replay](VALIDATION.md) for checks and misses.

## Private dashboard inference

The sample player runs the post-projection portions of four learned heads on stored GPU activations. It loads cached pair evidence separately. The private pack contains learned weights and video-derived data. Keep it out of public repositories and hosting. The dashboard also supports explicit uploads to a local worker. No standing GPU is included.

For a complete pass use the environment and encoders above, Node 20+, onnxruntime-gpu 1.22.0 and the [pinned dense review dependencies](../GPU.md). Place YOLO11n in `$WEIGHTS/yolo.onnx`, RTMPose-m in `$WEIGHTS/m.onnx` and Qwen3-VL 4B in `$WEIGHTS/qwen`. Keep all six pair checkpoints in the original bundle layout. Run these commands from experiments/scene-log in a private checkout.

```bash
export PYTHONPATH="$PWD/benchmark/lab:$PWD/benchmark/research:$PWD/benchmark"
umask 077
mkdir -p ../private-check
python benchmark/lab/check_gpu.py web/sample.mp4 "$WEIGHTS" ../private-check/scan.json --full --export
python benchmark/lab/browser_pack.py "$WEIGHTS" ../private-check/scan.json web/ensemble
node web/ensemble-test.cjs ../private-check/scan.json
node web/bridge-test.cjs ../private-check/scan.json
```

The bridge test uses port 8765 and runs a local replay with the captured response. For new footage start the worker with the exact HTTPS origin of the dashboard, without a path or trailing slash.

```bash
python benchmark/lab/bridge.py "$WEIGHTS" "$DASHBOARD_ORIGIN" --full
```

Omit `--full` for the four-head scan only. On a remote worker, use authenticated SSH local forwarding of 127.0.0.1:8765 to the same loopback address on the GPU host. Never expose that HTTP port publicly. Use the temporary key in **Action scan → Run on a connected GPU**. The explicit send action uploads the original file. The worker processes one request at a time and removes temporary files on normal completion and handled failures. Use disposable encrypted storage and trusted inputs. A machine crash can leave temporary files behind. Stop the worker and terminate paid hardware when finished. If the browser blocks a local connection, use **Import GPU analysis** with the matching JSON.

## Reproduce or audit

Run `python benchmark/lab/report.py` to rebuild web/lab-data.json from the exported results, then run `python -m unittest test_lab`, `node web/lab-test.cjs` and `node web/studio-test.cjs`. The Python tests compare predicted labels to truth, recalculate event matching and compare every sample window across all three scales with and without chunking.

For fresh training, provision your own eight-GPU environment and enforce a provider-side shutdown. The scripts do not rent or stop hardware. Allow 130 GB or more of scratch space. Use the dependencies above plus curl and a fresh private directory outside Git. Set the absolute PYTHONPATH above. Copy the lab Python and shell files, benchmark/research/contact-windows.json, web/sample.mp4 as campus.mp4, the UT 110912 workbook as ut.xls and the pinned V-JEPA 2 snapshot as jepa/ into it. The workbook hash is checked by timeline.py. Run `bash run.sh` there. It downloads pinned archives and model files and runs the previously overlapping waves sequentially for easier auditing. This can cost more than the measured run. Run only with an independent budget limit. The new sequential driver has passed syntax checks, not a second paid replay.

The checkpoint manifest under ../results/lab records the exported winners. In the private bundle, alt- denotes V-JEPA 2, joint/ contains the concatenated-feature pair models, adapter contains learned residuals and the pooling head only, and blend-1/3/5/7 are the dense ensemble used by infer.py. Fresh experiments should write a new manifest alongside their own results. Do not substitute a new checkpoint into an old report.

See [interaction model training, tracking replay and review corrections](INTERACTIONS.md) for the next experiment.
