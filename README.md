# CEWD - Classroom Energy Waste Detection

CEWD is a computer-vision prototype that combines occupancy, light, and fan
signals to flag possible energy waste in a monitored room. The tracked `main`
branch contains the current dashboard/worker application, its decision logic,
the production fan-motion pipeline, compact configuration and threshold files,
and the model checkpoint referenced by the application.

## What is in this repository

- `motion/worker.py` - reads a video or camera source, evaluates people/light
  detections and fan state, updates the decision engine, and writes dashboard
  records and alert media.
- `motion/fan_motion.py` - production-style fan detection by fixed-ROI frame
  differencing.
- `motion/decision.py` - pure state/alert logic.
- `motion/store.py` and `motion/dashboard.py` - SQLite persistence and
  Streamlit dashboard.
- `motion/config.yaml`, `motion/data/rois.json`,
  `motion/data/thresholds.json` - deployment configuration for the current
  example view.
- `motion/models/best.pt` - trained model used by the app configuration.
- `RESULTS.md` - concise record of completed method experiments and measured
  results.
- `CEWD_Motion_Detection_Methods_Report.pdf` - detailed technical comparison.

Motion experiments are kept on separate branches:

| Branch | Contents |
| --- | --- |
| `experiment/method-1-frame-differencing` | Standalone Method 1 evaluation and its saved metrics/configuration |
| `experiment/method-2-sparse-optical-flow` | Sparse optical-flow experiments and combined prototype |
| `experiment/component-speed-tests` | Independent YOLO-only and optical-flow-only benchmarks |

Large datasets, source videos, extracted frames, local databases, generated
annotated videos, and benchmark CSV output are intentionally excluded from Git.
Download/copy the required media locally and pass its path to the command.

## Environment

Use Python 3.10+ and install the application dependencies:

```powershell
python -m pip install -r requirements.txt
```

For NVIDIA acceleration, install a CUDA-enabled PyTorch/torchvision build
compatible with the machine's driver, then verify:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The application config expects commands to be run from the `motion` directory.
The model and paths in `motion/config.yaml` are relative to that directory.

## Claude-enhanced worker and dashboard

The `time-table-interg/` folder contains the timetable-aware, notification-enabled worker
and dashboard used for the extended CEWD workflow. It reuses the production
motion modules from `motion/`, but keeps timetable, notification, alert-policy,
and dashboard code with the Claude variant.

Create a local `time-table-interg/.env` from `time-table-interg/.env.example` and provide a Gmail
app password plus recipient values. The real `.env` file is intentionally
ignored by Git. The worker and dashboard load it automatically with
`python-dotenv`.

From `time-table-interg/`:

```powershell
Copy-Item .env.example .env
notepad .env
..\Scripts\python.exe worker.py --config config.yaml --video "D:\path\to\recording.mp4"
```

In another terminal:

```powershell
Set-Location D:\CEWD\project\time-table-interg
$env:CEWD_CONFIG = "config.yaml"
..\Scripts\python.exe -m streamlit run dashboard.py
```

Do not commit `.env`, local databases, timetable spreadsheets, videos,
reference images, or generated output. Revoke Gmail app passwords that may
have been exposed; use new app passwords for local deployment.

## Run the application with a recorded video

From the repository root:

```powershell
Set-Location motion
python worker.py --video "D:\path\to\recording.mp4" --speed 1 --reset-db
```

In another terminal, from `motion`:

```powershell
python -m streamlit run dashboard.py
```

The dashboard refreshes its live view up to 10 times per second, while the
worker publishes each processed frame at reduced resolution to keep disk I/O
manageable. `--speed 1` paces recorded-video playback; actual display FPS is
limited by the worker's processing throughput.

For a live CCTV stream, configure a source supported by OpenCV and validate
camera access, throughput, alert timings, and ROI alignment before deployment.
The current example thresholds and coordinates are specific to the saved
camera view; they are not universal defaults.

## Camera view profiles

Each configured camera profile binds its own fan ROIs, calibrated thresholds,
and optional reference image. Select the matching profile explicitly when
starting the worker:

```powershell
python worker.py --video "D:\path\to\recording.mp4" --camera-profile classroom-current
```

The worker checks the ROI calibration resolution and verifies that every fan
has thresholds. If stabilization is enabled, it periodically tracks background
features outside the fan regions and compensates only small translations,
rotations, and zoom changes. A lost alignment or change outside the configured
limits suspends fan scoring and alert decisions; an open alert is closed with
`camera_view_untrusted`. The dashboard displays the untrusted-view warning.
Recovery resets all temporal motion and decision history before scoring resumes.
With stabilization disabled, the dashboard warns that small camera shifts are
not being compensated. A profile may optionally define `overlay_masks` as
normalized `[x1, y1, x2, y2]` rectangles to exclude changing on-screen timestamps
or logos from feature tracking.

For a different camera position, make a **new profile**; do not copy the
existing profile's ROIs or thresholds. From `motion`, use labeled footage from
that camera position to create and evaluate fresh calibration:

```powershell
python fan_motion.py rois --video "D:\path\to\new-view.mp4" --model models/best.pt --draw-strips --select-ref --out data/new-view/rois.json
python fan_motion.py evaluate --video "D:\path\to\new-view-labeled.mp4" --rois data/new-view/rois.json --gt "D:\path\to\new-view-labels.json" --out data/new-view/eval
python view_tracker.py --video "D:\path\to\new-view.mp4" --time 5 --out data/new-view/reference.jpg
```

Check `data/new-view/rois_preview.jpg`, the evaluation metrics, and the
reference image before using the profile. Add an entry under
`camera.profiles` in `motion/config.yaml` with `rois`,
`thresholds: data/new-view/eval/thresholds.json`, `reference`, and
`stabilization.enabled: true`. Update `camera.active_profile` or pass
`--camera-profile new-view`. Keep the reference image and recordings local;
reference images under `motion/data` are ignored by Git. Thresholds should be
calibrated from that view's own labeled ON/OFF intervals.

## Tests

From the repository root:

```powershell
python motion/test_decision.py
python motion/test_camera_profiles.py
python motion/test_view_tracker.py
python motion/test_store.py
```

The decision tests do not require a video or model inference.

## Branch and change discipline

- `main` is the reviewable app baseline; keep experiments off this branch.
- Use the experiment branches above for isolated method or benchmarking work.
- Keep bulky recordings, datasets, generated output, and local state out of
  commits. Record useful final numbers and caveats in `RESULTS.md`.
- Use focused commits with descriptive messages; merge into `main` only after
  tests, validation, and review.
