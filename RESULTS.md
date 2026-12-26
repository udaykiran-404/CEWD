# CEWD Experiment Results

This file is the compact, version-controlled record of completed evaluations.
Full implementation details are in
[`CEWD_Motion_Detection_Methods_Report.pdf`](CEWD_Motion_Detection_Methods_Report.pdf).
The recordings, generated videos, and per-frame benchmark CSVs remain local and
are intentionally not committed.

## Test setup

- Source recording: `CSC_ch4_20260903140001_20260903141058.mp4`
- Video: 1920x1080, 24.97 FPS, 16,300 frames (about 10m53s)
- GPU combined benchmark: NVIDIA GeForce RTX 2050, CUDA-enabled PyTorch,
  FP16 inference, YOLO image size 416
- Results are specific to this recording, room, camera view, model weights,
  settings, and implementation revision. They are not cross-camera guarantees.

## Method 1 - fixed ROI frame differencing

**Implementation:** `method1.py` on branch
`experiment/method-1-frame-differencing`; the deployed-style motion module is
`motion/fan_motion.py` on `main`.

- Uses fixed fan strips/boxes and one static reference patch. YOLO is used to
  define ROIs, not on every motion-analysis frame.
- Grayscale + 5x5 Gaussian blur; changed pixel threshold 15; frame gaps 1, 2,
  and 5; 2-second window, 1-second hop; 3 persistent windows for state change.
- Saved `eval_v2` thresholds selected the `diff` feature for all four fans.
- Evaluation: 197 calibration windows and 180 held-out windows per fan.
- Reported held-out diff AUC: **1.000 for each of four fans**.
- Reported held-out state accuracy: **1.000 for each of four fans**; room
  held-out accuracy **1.000**; unknown fraction **0** in this evaluation.

**Interpretation / caveat:** strong results on the labeled clips in this fixed
view. The held-out windows are from the same recording setup, not an independent
camera/site test. The coordinates and thresholds can become invalid after
camera movement, significant lighting changes, or a new view. No full-video
Method 1 FPS benchmark was recorded in this experiment log.

## Method 2 - sparse optical flow

**Implementation:** `opticalflowTest.py` and
`speedtest/cewd_video_test.py` on branch
`experiment/method-2-sparse-optical-flow`.

- YOLO detects fan boxes per frame in the combined prototype; the same inference
  also returns person and `light_on` detections.
- Shi-Tomasi points are tracked with Lucas-Kanade optical flow.
- Background point tracks and a RANSAC partial-affine estimate approximate
  camera motion; fan-point displacement is scored relative to that estimate.
- Motion score is the fraction of tracked fan points with residual movement at
  least 1 pixel per source frame. This score alone is not an ON/OFF decision or
  an electricity measurement.

### Coast-down segment

- Segment: about 250-375 seconds; 3,121 frames.
- Ground-truth coast-down interval around 275-355 seconds was excluded from the
  binary ON/OFF AUC comparison.
- Six detection indices with enough labeled scores had AUC values around
  **0.995-1.000**; three indices did not have enough examples for AUC.

**Interpretation / caveat:** promising separation on this selected recording;
not proof of exact fan stop-time, stable fan identity, or generalization. Fan
indices are detection ordering rather than persistent physical IDs. Coast-down
is real rotation after power-off and must be treated separately.

## Component speed tests

500-frame tests began near 250 seconds. They were run sequentially on the same
machine but use different processing loops; compare as diagnostic component
measurements, not as an exact controlled pipeline comparison.

| Test | Result |
| --- | --- |
| YOLO-only, GPU, 416 image size | 490 timed frames after 10 warmup frames; 8.70s total inference; 17.75ms mean inference/frame; 56.33 inference FPS; 17.73s complete loop |
| Optical-flow-only baseline | 499 measurements; 411.92ms mean flow compute/frame; 2.43 flow measurements/s |
| Combined short test | 500 frames; 85.66s wall time; 5.84 overall FPS; mean YOLO 33.71ms and flow 100.55ms |

The flow-only baseline finds points repeatedly per region. The combined
prototype carries feature tracks forward, replenishes periodically, and tracks
the background and fan point groups in one LK call; its flow section is
therefore substantially more efficient than that baseline.

## Combined full-video benchmark

- Frames processed: **16,300**
- Wall time: **1,305.94 seconds** (about **21m46s**)
- Overall offline throughput: **12.48 FPS**, below the source video rate of
  24.97 FPS, so this configuration does not keep up with every source frame in
  real time.
- Mean / median / p95 YOLO inference: **21.39 / 19.33 / 25.59 ms**
- Mean / median / p95 optical flow: **37.54 / 12.27 / 145.30 ms**
- Mean / median / p95 combined frame section: **61.82 / 34.69 / 168.41 ms**

Large variation between the short and full combined runs is expected from
different content, point/detection counts, outlier frames, and video writing.
The p95 optical-flow cost is much higher than its median, so average FPS alone
does not describe worst-case live latency.

## Current conclusion and follow-up

1. For a fixed, secured camera, Method 1 is the simpler and lower-compute
   starting point, with very strong results on the current labeled evaluation.
2. Method 2 is useful to study modest camera shake, but needs performance work,
   confidence/UNKNOWN handling, stable fan identity, and independent validation.
3. Before deployment, evaluate independent recordings with ON, OFF, coast-down,
   camera vibration, lighting variation, occlusion, and changed viewpoints.
   Record false ON/OFF rates, time-to-detect, UNKNOWN coverage, and throughput.
4. Do not equate visible fan motion with electrical power. The energy-waste
   decision must combine fan state with occupancy, light state, timing, and
   coast-down behavior.

## Local output locations (not tracked)

- `fan_out/eval_v2/metrics.json` - Method 1 score/state metrics
- `fan_out/opticalflow_coastdown_gpu/flow_scores.csv` and `summary.json` -
  Method 2 coast-down analysis
- `speedtest/results/cewd_video_test_full/cewd_summary.json` - combined full
  video timings
- `speedtest/results/cewd_video_test_full/cewd_frame_metrics.csv` and
  `cewd_annotated.mp4` - large per-frame output and video
