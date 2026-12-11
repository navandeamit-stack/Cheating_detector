# AI Proctor - Cheating Detection System

A real-time exam-proctoring monitor built with **Python, OpenCV and MediaPipe**.
It watches your webcam, flags suspicious behavior, and plays a **beep** alarm,
all inside a neon sci-fi dashboard.

## Features

- **Detects 5 violations**
  - No face in frame
  - Multiple people in frame
  - Head turned left / right
  - Head up / down (looking at a phone or notes)
  - Eyes looking sideways (iris tracking)
- **Smart alarm:** a violation must last 1.5 s before it fires, so quick glances are ignored
- **Auto calibration:** learns your normal "looking at screen" pose at startup
- **Beep alert** (pygame tone, with Windows and terminal-bell fallbacks)
- **Evidence:** saves a snapshot to `evidence/` and logs each alert to `cheating_log.csv`
- **Dashboard UI:** live camera with face-mesh overlay, status badge, risk gauge,
  head/gaze telemetry sliders, risk timeline graph and incident log

## Requirements

- Python 3.11 (the legacy MediaPipe `solutions` API is required)
- A webcam

## Installation

```bash
python3.11 -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python cheating_detector.py
```

Sit in front of the camera and look at your screen normally for about 2 seconds
while it calibrates.

## Controls

| Key | Action |
|-----|--------|
| `C` | Recalibrate |
| `R` | Reset alerts, risk score and incident log |
| `[` / `]` | Make the window smaller / bigger |
| `Q` or `ESC` | Quit |

## Settings

Edit the constants at the top of `cheating_detector.py`:

| Setting | Meaning |
|---------|---------|
| `CAMERA_INDEX` | Which webcam to use (try 1 if 0 fails) |
| `DISPLAY_SCALE` | Starting window size |
| `HOLD_SECONDS` | How long a violation must last before the alarm |
| `BEEP_COOLDOWN` | Minimum seconds between beeps |
| `YAW_LIMIT`, `PITCH_LIMIT`, `GAZE_LIMIT` | Sensitivity (lower = stricter) |
| `SAVE_EVIDENCE` | Save snapshots on alerts (`True` / `False`) |

## Output files

- `cheating_log.csv` - timestamp and type of every alert
- `evidence/` - JPEG snapshot taken at each alert

## How it works

MediaPipe Face Mesh gives 478 face landmarks (including the irises). The program
compares the nose position against the face edges to estimate head yaw and pitch,
and the iris position inside each eye to estimate gaze. These values are compared
with your calibrated baseline. When one goes past its limit for longer than
`HOLD_SECONDS`, the alarm fires.

## Limitations

- It only sees where your head and eyes point. It cannot see phones, notes or screens.
- Strong glasses glare or poor lighting can reduce eye-tracking accuracy.
- Results are a rule-based estimate, so treat alerts as flags for review, not proof.

## Troubleshooting

- **`module 'mediapipe' has no attribute 'solutions'`**: install the pinned version
  with `pip install mediapipe==0.10.11`.
- **Camera not opening:** change `CAMERA_INDEX`, or close other apps using the webcam.
- **No beep:** install pygame (`pip install pygame`). On Windows it falls back to `winsound`.
- **Too many false alarms:** raise the `*_LIMIT` values or `HOLD_SECONDS`.

## Ethics

Only use this with the consent of the people being monitored.
