# Rockfall Riot: HCI AR Game

A desktop AR rhythm game where a webcam replaces the controller: an index finger cuts falling rocks, a fist catches the creatures that run out, and an open palm triggers Fever. The gesture classifier reaches 99.38% hold-out accuracy (98.14% ± 1.47% in 5-fold cross-validation) on 807 hand-pose samples.

Team project with Bryson Hung. My part is listed under [What I wrote](#what-i-wrote-vs-what-was-provided).

**System pipeline (whole project):** each box is one stage, colored by whose commits built it.

![Pipeline: webcam, MediaPipe hand landmarks, Random Forest gesture classifier and smoothing feed the game loop; a music file goes through a TCN beat tracker and a rhythm spawner into the same loop; the loop drives scoring, rendering, leaderboard and play analytics](docs/pipeline.svg)

## Problem

A rhythm game with bare-hand input has to turn noisy per-frame hand landmarks into stable game actions, and it has to place obstacles on the beat of any song the player picks.

## Approach

- Hand input comes from MediaPipe Hands, which gives 21 landmarks per frame. The game makes them wrist-relative and scale-normalized (42 values), and a Random Forest classifies them into three gestures. A 9-frame majority vote with a 60% switch rule keeps the mode from flickering. If MediaPipe is unavailable, an OpenCV color tracker takes over.
- For music, a pretrained TCN beat tracker with DBN decoding returns beat times and strengths, with madmom and librosa as fallbacks. The rhythm spawner turns beats into falling rocks.
- The game itself is a pygame state machine that runs the screens below, plus scoring (combo, timing judgement, Fever multiplier) and a local leaderboard.

**Game flow (`game/app.py`):** the hand check and the two-step tutorial must pass before play starts.

![Game flow: Start, Hand check, Tutorial (cut a rock, catch a runner), Playing with a Paused side state, Gallery if any runners were caught, Results](docs/game_flow.svg)

## Results

**Gesture classifier (`data/gesture_data.csv`):** samples per class, and the hold-out confusion matrix (one Sword frame predicted as Fist).

![Left: 367 Sword, 396 Fist, 44 Stop samples. Right: hold-out confusion matrix with 73, 79 and 9 correct and one Sword sample predicted as Fist](docs/gesture_results.png)

| Gesture classifier (Random Forest, 100 trees) | Value |
|---|---|
| Hold-out accuracy, stratified 80/20 split (n = 162) | 99.38% |
| 5-fold stratified cross-validation | 98.14% ± 1.47% |
| F1 (Sword / Fist / Stop) | 0.9932 / 0.9937 / 1.0000 |

| Perception latency per frame | Mean |
|---|---|
| Camera capture | 19.62 ms |
| Hand tracking and inference | 13.69 ms |
| End-to-end (median 31.98 ms, p95 45.23 ms) | 33.30 ms (about 30 FPS) |

Classifier numbers: `python scripts/evaluate_model.py`. Latency numbers: `scripts/benchmark_fps.py`, as reported in `scripts/build_report_v2.py`, measured headless with no hand in view on the MediaPipe Tasks backend. `docs/make_gesture_figure.py` draws the figure.

## How to run

```bash
python3 -m pip install -r requirements.txt && python3 scripts/setup_tcn.py && python3 main.py
```

The game needs a webcam. For camera and MediaPipe issues, see [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## What I wrote vs what was provided

This was a two-person project. The split below comes from the git history.

| Who | Work |
|---|---|
| Me (Meredith Huang), first version | pygame game loop and state machine (`game/app.py`), webcam capture and built-in camera selection on macOS (`game/camera.py`), MediaPipe hand tracking with rule-based finger gestures and the OpenCV color-tracker fallback (`game/gestures.py`), rocks and runners (`game/entities.py`), rhythm spawner and the first librosa beat/onset analysis (`game/rhythm.py`), scoring with combo, timing judgements and Fever (`game/scoring.py`), leaderboard, UI, audio, and the unit tests in `tests/` |
| Me, later | hand check, tutorial and play flow with the cut and catch steps, countdown before the music starts, rock speed and runner spawn tuning, dwell-to-select start menu, gameplay constants moved into `game/config.py`, project rename |
| Bryson Hung | Random Forest gesture classifier (data collection, training, evaluation, `assets/models/gesture_classifier.pkl`), its integration and the gesture smoothing, TCN/madmom/librosa beat-tracking backends, beat pulse mechanics, play analytics radar chart, FPS benchmark, presentation charts and report script |
| Third party | MediaPipe Hands model (Google); pretrained beat-tracking TCN checkpoints and utilities in `assets/tcn/` from ben-hayes/beat-tracking-tcn |

## Repository layout

| Folder | Contents |
|---|---|
| `game/` | the game: loop, camera, gestures, rhythm, scoring, UI |
| `scripts/` | data collection, model training and evaluation, FPS benchmark, TCN setup |
| `data/` | gesture dataset and evaluation charts |
| `tests/` | unit tests for gestures, rhythm, scoring, entities, leaderboard, camera selection |
| `docs/` | diagrams, figure script, troubleshooting |

## Course info

Machine learning group project (Group 4), Department of Electrical and Computer Engineering, National Yang Ming Chiao Tung University, spring 2026.
