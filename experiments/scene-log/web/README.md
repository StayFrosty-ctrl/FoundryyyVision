# Browser edition

Serve this folder as static files over HTTPS or use `python -m http.server 8780 --bind 127.0.0.1` here and visit http://127.0.0.1:8780. Open Live tags, select a supported video, then choose Scan full video or ask "Tell me what happened". Files and session results are held by the browser. Export before refreshing. Run `node summary-test.cjs` to check the timeline logic.

The dashboard has a reviewed 79.5 second OpenCV sample. The player includes the first 20 seconds with cached results for fast startup. Actual playback updates detections. Browser results use NanoDet, short path matching and fixed English templates. No identity matching, general chat model, reliable contact recognition or prediction of intent. Fast camera movement invalidates pause estimates. A full scan attempts two samples per second, which can miss brief actions. Long clips can be slow and memory intensive. Keep the tab visible. A stale result from a previous seek is discarded.

Sources include [OpenCV vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi), [OpenCV Zoo NanoDet](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) and Microsoft ONNX Runtime Web 1.17.3. License files accompany the model and runtime. Verify bundled artifacts with `sha256sum -c SHA256SUMS`. Review data usage terms before redistribution. No code, external feeds, credentials or assets from God's Eye View are used.

## Interaction review

The sample handshake was verified by frame review around 3.6–4.6s. The sample-specific note and slowed crop apply only to the included sample. For new recordings, nearby person boxes of similar vertical position across three or more samples spanning at least one second create review candidates. Their locations are image coordinates, not physical distances. Perspective, crowding, occlusion and camera motion can produce false candidates. Select a candidate to replay its neighborhood at half speed. Mark handshake only after seeing contact. Session decisions change the summary and export. The review panel lists up to 24 candidates. A new clip clears all decisions.

The regression test checks that recorded NanoDet detections alone surface a candidate near the verified handshake and that the automatic output does not claim contact. This tests a known failure case, not general accuracy. The clip was used during development, so independent clips are still needed.

Small objects are screened separately using connected bright regions, geometric shape and local contrast in a higher resolution frame. The method checks only regions near a person detection and can miss small, dark, occluded and low-contrast items. It can also flag clothing or signs. This does not identify paper reliably. The sample's material descriptions are reviewed notes. Reproduce the shape check using FFmpeg and Node from this directory.

```sh
ffmpeg -loglevel error -i sample.mp4 -vf fps=2 -pix_fmt rgba -f rawvideo - | node detail-test.cjs
```
