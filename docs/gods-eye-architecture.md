# What FoundryyyVision can learn from God’s Eye View

**Recommendation.** Keep the existing video pipeline. Borrow the design of time-aware evidence review and build it independently. The external project organizes observations from many sources on a globe. Its display brackets, feed interpolation and story chapters do not validate a model for predicting theft, interpreting intent or recognizing a handshake.

This is a static reading of selected files in [revision 47c73bb](https://github.com/bilawalsidhu/gods-eye-view/tree/47c73bb9cac372f92a3ffd71149a36dd190d74e7). No external code was executed or installed for this review. It does not certify the repository, dependencies, datasets or services.

## Architecture and transfer

| What the source does | What to apply to video |
| --- | --- |
| [The Vue and Pinia UI](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/README.md#L534-L555) coordinates layers on a Cesium globe. [The mobile shell](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/src/ui/mobileShell.js#L1-L46) opens one panel at a time and accounts for the keyboard. | Keep the video visible above a single mobile panel. Switch among Brief, Evidence and Rules without losing the selected moment or changing the underlying data. |
| [A source contract](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/src/sources/live/contract.js#L185-L220) advertises coverage and sample spacing. [Playback](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/src/time/snapshotTimeline.js#L189-L270) aborts superseded requests and checks sequence numbers. | Anchor results to media time. Reject delayed model responses after a seek or file change. Track coverage separately from the playback cursor. A gap is unknown activity. |
| [The query engine](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/src/data/analystEngine.js#L1-L33) separates queries from display. [Answers](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/src/data/analystEngine.js#L1384-L1444) expose missing fields, truncation and partial results. | Generate the brief, answers, counts and export from one filtered evidence set. Include camera, media time, detector version, sampled intervals and review status. Report unknown direction separately. |
| [Stories](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/src/stories/controller.js#L691-L723) bind moments to chapter timestamps. [The catalog](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/src/stories/catalog.js#L1-L18) records source context. | Every consequential sentence should open its evidence. Make a possible stop seek to the start of the interval and show earlier and later samples. Distinguish a model suggestion from a reviewed statement. |
| [Rendering cadence](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/src/renderPace.js#L125-L153) depends on screen motion. | Schedule drawing independently of inference. Keep only one live inference in flight, expire stale boxes, and show video FPS and analyzed samples per second separately. Never count interpolated positions as observations. |

## Checks before relying on the interface

1. Scrub forward, switch videos, then deliver an old detector answer. It must not draw boxes, affect counts or alter the new summary.
2. Replay an already analyzed segment. Its evidence must not become a second event. Keep a cut or a substantial gap from joining two unrelated tracks.
3. Ask for a two-day count with one camera offline for six hours. Report the observed count and the missing coverage together. Time coverage alone cannot establish recall.
4. A watch-area rule may fire because different people occupied it consecutively. Use “person detected in zone” until continuity is established. Keep detector confidence, review status and held-out benchmark rates distinct.
5. Verify video visibility, seek controls and the question field on a narrow phone with the keyboard open.

## Boundaries

The [license](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/LICENSE) permits reuse of code with its notices. [Data and media terms](https://github.com/bilawalsidhu/gods-eye-view/blob/47c73bb9cac372f92a3ffd71149a36dd190d74e7/DATA_SOURCES.md#L1-L9) are separate. None of these recommendations requires a copied module, an external CCTV source, public camera metadata, a paid map or voice provider, or transmitting private video to an upstream service.
