# Interaction and movement experiments

See [scene review and repeated training](SCENES.md) for the later multi-action evaluations.
The [earlier scorecard](../../web/research.html) compares clip classification and walking estimates separately. Both are research features. The GPU scanner still uses YOLO11n, a ByteTrack adaptation, RTMPose and Qwen. None of these weights changed. The new action head cannot erase their alerts. A three-way status on each supported input window records whether the head agreed, disagreed or abstained. A low score margin or the catch-all class gives an abstention. Even agreement is unverified. For the campus replay, the research head abstained on all 21 crops.

## Data and scope

* UT-Interaction has six classes and 20 source recordings. The first 10 recordings supplied 60 training clips. The last 10 supplied 60 test clips. They had been inspected previously. See [GPU.md](../GPU.md) for the pinned UT revision, dependencies, hashes and source setup.
* [TV Human Interactions](https://www.robots.ox.ac.uk/~alonso/tv_human_interactions.html), Alonso Patron-Perez et al., is for research only. The first 30 numbered clips per positive class and 60 negatives were used for training. The remaining 20 per positive class and 40 negatives were used for testing. This is a custom clip split. The same actors, shows or sets may appear on both sides. The labels come from the published categories. No annotation determined the frame sampling. A negative means none of the Oxford target interactions. It cannot establish that nothing at all happened.
* [CAVIAR](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/), EC project IST 2001 37540. The videos are fixed-camera research sequences, some staged. We used published XML tracks and movement labels, without re-identification. The initial site comparison trains on lobby annotations and holds out both mall views. A second, separate comparison uses those mall clips to train a camera-specific model and evaluates it on six further scenes from the same two cameras. Opposite views of one scene are never split between training and testing.
* Treat all data and weights as research-only unless you separately obtain suitable rights. No dataset videos or learned weights are part of this commit. Only use original trusted reports and trusted model files. Use a clean, private working directory. The experiment files contain derived measurements.

## Training the action model

Use Python 3.11, torch 2.8.0 with CUDA, torchvision 0.23.0, transformers 4.57.6, NumPy, safetensors and opencv-python-headless 4.12.0.88. Use a private working copy of experiments/scene-log. Before starting, place the UT data and metadata in ut/data/set1 and ut/data/set2. Use the original campus video as input.mp4 and its dense machine proposals as campus.json. The input report needs only the video hash and the time, x, y and scale of each candidate in order. The feature extractor never reads the answers.

```sh
umask 077
python benchmark/research/research_inputs.py tv .
hf download MCG-NJU/videomae-base --revision dc740ceda42fce44faed2ea03c6d447db72f6af9 --include config.json model.safetensors --local-dir vmae
hf download MCG-NJU/videomae-base-finetuned-kinetics --revision 488eb9a0565f257b32866000305c8178965eb9f6 --include config.json model.safetensors --local-dir kin
hf download facebook/vjepa2-vitl-fpc64-256 --revision b3c1679b7c34d3255ef3547f27c7b226aefab26f --include config.json model.safetensors --local-dir jepa
python benchmark/research/interaction_features.py prepare vmae kin jepa
OPENBLAS_NUM_THREADS=2 python benchmark/research/interaction_probe.py
python benchmark/research/interaction_stress.py
OPENBLAS_NUM_THREADS=2 python benchmark/research/interaction_compare.py
```

Each clip supplies 16 ordered frames and a horizontal flip. The frozen encoders produce time-averaged, standard deviation and late-minus-early representations. We tried five encoder combinations, two feature sets and three regularization strengths. The classifier is a ridge regression head trained on one-hot labels. Selection uses the mean of UT and Oxford macro F1 in five training-only folds. A score gap cutoff reserves roughly one fifth of the out-of-fold examples for review. It does not estimate probability. Kinetics VideoMAE won this comparison. The offline replay requires that encoder and the three feature blocks.

The original nine-class experiment was followed by a second training run with resized and more tightly framed versions of the same training clips. All variants stay in their original folds. Although the latter improved its development score, original-resolution Oxford accuracy fell. The earlier UT-only comparison was a separate six-class model. We verified the test clip order against its metadata before counting changed predictions. The two setups differ in label space, representation and data. This comparison cannot isolate the benefit of one change.

To score a new report, use the same video that produced it. The offline replay defaults to CUDA with CPU fallback. It emits a separate file. Open it via **Import GPU analysis**, then filter **Raw evidence** for “probe”. The CPU replay of 21 sample windows took several minutes. This extra step is not enabled during playback.

```sh
python benchmark/research/shadow_review.py input.mp4 full-report.json kin interaction.npz shadow.json
```

## Walking experiments

Install ONNX Runtime and Node 22. Use the pinned YOLO11n ONNX file from GPU.md. The input manifest includes SHA-256 hashes for the MPEG files and XML labels. The scan decodes sequentially at 5 Hz because MPEG frame-count metadata is unreliable. A detector cache is specific to the pinned model. Start with a fresh folder for each detector experiment.

```sh
python benchmark/research/research_inputs.py cameras cameras
python benchmark/research/camera_scan.py cameras yolo.onnx
python benchmark/research/camera_scan.py cameras/fresh yolo.onnx
python benchmark/research/camera_eval.py cameras .
cp walking.json cameras/
python benchmark/research/camera_adapt.py cameras cameras/fresh
cp cameras/adaptation.json .
```

We compare logistic regression with a rule using 0.5 person heights of travel in two seconds. The classifier uses displacement, range, speed, foot position and box size variation. The initial training used 262 annotated lobby windows because requiring detector tracks left only five usable windows, all walking. The second training uses observed mall tracks with grouped cross-validation by scene. Only “walking” and “inactive” are evaluated. Small boxes below 24 px tall or 6 px wide are excluded. A two-second window needs at least 9 of 11 same-label samples. Predictions use an actual track matched at the center with box IoU of at least 0.5 and require at least 9 track samples with no long internal gap. Overlapping windows are correlated. The match rate measures coverage on eligible annotations, not overall precision. A continuous ID can still drift, and camera motion can mimic movement.

Optionally run `python benchmark/walking.py input.mp4 shadow.json cameras/calibrated.json evidence.json` on a stationary camera. It reads 5 Hz tracks or subsamples 10 Hz tracks without reassigning IDs. The benchmark measures 5 Hz association, so results need not transfer to subsampled 10 Hz association. The optional estimates are available under Raw evidence and remain separate from the narrative.

## Validate

From experiments/scene-log, reproduce the report from committed predictions.

```sh
python benchmark/research/validation.py benchmark/results/research > scores.json
python benchmark/research/release_report.py scores.json > research.html
python benchmark/research/validation.py benchmark/results/research --gate
```

The last command intentionally exits nonzero for these results. It flags confident handshake misses, stress regressions, declines on camera comparisons and failed campus probes. The campus check uses the versioned sample windows and replay evidence. A fingerprint binds the predictions to the sample video, ordered crop coordinates and action checkpoint. The 17.3 second proposal has conflicting evidence. The primary view returned push, three additional views voted handshake, and the probe abstained. Freeze these inputs when comparing runs. The provisional minimum for each calibrated view is above 70% for both macro F1 and tracking coverage. The front view failed coverage and the corridor failed macro F1. The HTML is a snapshot of this specific experiment. A pass would still require independent camera labels and runtime validation before deployment.
