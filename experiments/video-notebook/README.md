# FoundryyyVision with local Ollama

Install Python 3.10+ and Ollama. Start the Ollama desktop app or run `ollama serve` in another terminal. From this folder run

```sh
ollama pull qwen2.5vl:7b
python3 serve.py
```

On Windows use `py serve.py`. Open http://127.0.0.1:8765 on the same machine. Choose a 12–30 second clip, click **Analyze with Qwen**, then enter a question and click **Ask Qwen**. Use **Search tags** for exact timestamp lookups or attached text. Refresh after installing the model. Stop the server with Ctrl+C.

Each full three-second interval becomes a single JPEG grid of four ordered snapshots. Only those grids go to local Ollama during analysis. Brief actions may be missed. No audio processing. Qwen answers from at most 24 timeline entries near playback and your question. Review the timestamps against the footage. Treat all tags and answers as estimates. The app does not infer hidden text. Exported JSON includes model observations, so keep exports private.

For the simulated Ollama integration test, use the fixture and prerequisites below, leave port 11434 free, start serve.py and run `node integration.cjs`.

# Motion notebook

Open index.html in a modern desktop browser with local file access. No server, account, GPU or network needed. Examples disappear on reload. Use only recordings you have permission to analyze.

1. Record 12 seconds each of holding a phone still, typing dummy text and scrolling. Keep the camera steady, with hands filling most of the view. Record a second clip in a different order for evaluation.
2. Select the first video. Pause at each activity and click its label twice or more. Each click samples three seconds and moves the playhead forward. Avoid transitions.
3. Select the second clip in the same tab. Scan it and compare each interval against your notes. Count uncertain intervals separately. Try a different lighting condition before relying on the results.
4. Export JSON for your own software. Each entry has start_s (inclusive), end_s (exclusive) and activity. No live integration is configured.

This experimental nearest-neighbor classifier compares the amount and variability of whole-frame motion with two examples per label closest to the sample. Ambiguous and distant matches use heuristic rejection thresholds. Similar movements can look identical. Camera shake, lighting changes or background motion may dominate. It cannot verify phone presence, identify keys or infer message content.

## Reproduce the browser smoke test

With FFmpeg, Node, Playwright and Chromium available, run on Linux in a disposable test environment. Set CHROME if Chromium is outside /usr/bin. This tests the workflow with identical synthetic content under two names, so it measures no real-world accuracy.

```sh
ffmpeg -f lavfi -i color=black:s=160x120:r=20:d=6 -f lavfi -i testsrc2=s=160x120:r=20:d=6 -filter_complex '[0:v][1:v]concat=n=2:v=1:a=0' -c:v libvpx -g 10 /tmp/train.webm
cp /tmp/train.webm /tmp/check.webm
node smoke.cjs
```

## Ask about a clip

Without examples, Scan returns low, moderate or high motion using fixed thresholds. For activity guesses, teach the classifier first. Choose timestamps in the timeline to review. Search tags matches English keywords and timestamps against the current scan. It does not call an LLM or your home server.

- "What happened at 00:09?" looks up the interval containing second nine.
- "When was I typing?" lists matching intervals after calibration.
- "What did I type at 4s?" retrieves only text you explicitly pasted under Attach text. For example, paste `0-6 Meet at noon`. Times are in seconds, end exclusive. Changing clips clears notes. Nothing captures keyboard input from other apps.
