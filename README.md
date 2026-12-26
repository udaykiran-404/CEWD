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

## Run the application with a recorded video

From the repository root:

```powershell
Set-Location motion
python worker.py --video "D:\path\to\recording.mp4" --speed 0 --reset-db
```

In another terminal, from `motion`:

```powershell
python -m streamlit run dashboard.py
```

For a live CCTV stream, configure a source supported by OpenCV and validate
camera access, throughput, alert timings, and ROI alignment before deployment.
The current example thresholds and coordinates are specific to the saved
camera view; they are not universal defaults.

## Tests

From the repository root:

```powershell
python motion/test_decision.py
```

The decision tests do not require a video or model inference.

## Branch and change discipline

- `main` is the reviewable app baseline; keep experiments off this branch.
- Use the experiment branches above for isolated method or benchmarking work.
- Keep bulky recordings, datasets, generated output, and local state out of
  commits. Record useful final numbers and caveats in `RESULTS.md`.
- Use focused commits with descriptive messages; merge into `main` only after
  tests, validation, and review.
