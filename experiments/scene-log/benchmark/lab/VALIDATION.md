# Campus video GPU validation

The dashboard sample is a 20-second, 10 fps recording. Its SHA-256 is `fdaae4b4057cdc95e6ac29206217a1ca758db588ce9dfd1dc768e665421c8818`. The test used the saved models and their existing thresholds. No hand-selected times, track IDs, or human bookmarks were passed to inference. This is a known regression clip. It cannot measure accuracy on unseen cameras.

## What ran

A single NVIDIA RTX A5000 ran three passes from the original MP4. The first two ran the four temporal classifiers plus YOLO11n, RTMPose-m, the JavaScript tracker and Qwen3-VL 4B with deep review. The third also ran six saved pair classifiers, two seeds each for VideoMAE, V-JEPA 2 and their concatenated features. Whole-frame probabilities and the 21 primary pair labels repeated exactly. The third pass took 28.896 seconds for the full-frame scan and 50.08 seconds inside the pair reviewer, excluding additional costs such as initial startup and the six pair classifiers. The complete pipeline is slower than real time on this GPU.

The whole-frame scan used 40 centers, 0.5 seconds apart, at three durations. After smoothing, the highest action score was approximately 0.197 for hug at 16.25 seconds. Nothing reached the frozen 0.38 threshold. There were no whole-frame alerts. Lowering the threshold enough to admit that peak would have included an unsupported hug.

The player evaluates the remaining learned layers of each whole-frame classifier in a Web Worker using saved GPU projections for this exact sample. A Node replay of the worker math matched the GPU within 0.000025 over all 280 scores and emitted the same alerts. The pair predictions, poses and dense tracks in the sample are recorded GPU results. Existing browser movement logic also uses cached half-second detector and wrist observations. The exported GPU scan contains the window probabilities, detections, tracks, gestures and model votes. The browser's local object-shape and route results are separate.

## Timeline and attribution

| Time | Evidence | Limitation |
|---|---|---|
| 1.25–6.75 s | The browser's repeated white-region detector found a broad shape carried by the pedestrian in red and navy. | Shape only. It cannot identify paper or read it. |
| 2.7–4.2 s | Qwen labeled three overlapping windows as handshake and grouped them into one cue at 4.0 s. All three alternate views at 4.0 favored a handshake. A wrist cue appeared at 4.1. | The VideoMAE pair classifier voted handshake at 3.6 s for IDs 0 and 1. The 4.0 s proposal was IDs 1 and 2. The early vote is not an independently correct pair match. |
| 3.25–3.75 s | A narrow bright item is visible beside the pair. The shape heuristic also raised a candidate. | Its appearance is consistent with rolled paper. Material and roll state are unverified. |
| 6.25–7.0 s | Browser movement rules flagged an approach. The pose detector found repeated arm spreading at 6.5 and 7.0 s on track 2. | The joint pair model suggested a handshake at 6.3 s. Qwen labeled the window standing. I could not confirm an additional handshake there. |
| 7.7–10.1 s | Direction reversal at 7.7 s and possible double-back at 7.75 s. The passerby turns on the left and crosses in front of the pair. Wrist proximity at 7.9 s coincides with a narrow white item near the hands. Another arm spread appears at 10.1 s. | The system does not establish a complete circuit, the intended recipient of a gesture, a change of holder or a separate exchange. |
| 12.7–14.8 s | Context logic marked an unusual path at 12.7 and a brief close pass at 13.2. The browser timeline marked a pass at 13.25 and an approach at 14.75. | The path and pass may describe ordinary crossing traffic. |
| 16.0–17.3 s | Qwen returned push at 16.0 and 17.3. The 17.2 proposal was background IDs 3 and 6. At 17.3 the relevant IDs were 2 and 11 to the right of the sign. All three alternate views there favored handshake, so the system surfaced a disputed contact. | The footage supports a brief greeting. The primary label was wrong. All three trained pair model families abstained there. No shove is established. |
| 16.4–19.7 s | Additional low-priority arm motion at 16.4, 17.5 and 17.6 s, with later peaks at 18.3, 19.0 and 19.7. | Walking arm swing can trigger these. They are not confirmed gestures. |

Across 200 dense samples, the tracker assigned 14 temporary IDs. Internal gaps reached 0.5 seconds of missing observations. These IDs cannot establish a unique person count. The low-threshold raw detector also emitted bird, dog and skis labels without persuasive visual support. Five repeated white-shape intervals passed the heuristic. Some overlap or are unrelated to the two objects. No dedicated holding model was enabled. No conclusions about intent follow from these observations.

## Controls and scope

The same full-frame ensemble found all six labeled intervals on UT-Interaction sequence 11. Exact class and time matched once each, with no extra alerts. The predictions were punch at 5.75 s, kick at 11.75, push at 15.25, handshake at 20.75, point at 23.75 and hug at 28.75. A 20-second copy of the first campus frame repeated at 10 fps produced zero alerts. Sequence 11 is staged and has already appeared in the test suite. These are pipeline controls. Neither result supplies a general accuracy figure.

The test used the loopback HTTP upload on the GPU. The browser handler was tested separately against the loopback server with a captured GPU response, including auth, video hash and playback behavior. The pre-upload GET key check and cleanup-before-reply change were verified locally after terminating the GPU. The managed browser preview relay was unavailable. A direct connection from the published page to a remote worker was not tested. Browser permissions and hosting restrictions may affect loopback access.

The measured RunPod balance change was $0.039305125, bringing the prior $9.935376562 series to about $9.975. This uses account balance snapshots. Per-pod billing records were still pending. The pod was deleted and the remaining pod list was empty.
