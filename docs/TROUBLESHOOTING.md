# Troubleshooting

Run all commands from the repo root.

## Camera (macOS)

**Symptom:** OpenCV reports the camera as denied and the game stays on the hand check.\
**Cause:** the terminal or IDE that launched Python has no camera permission.\
**Fix:** enable it in System Settings > Privacy & Security > Camera (the entry may be Python, Terminal, VS Code or Cursor).

**Symptom:** the camera is still denied after enabling the permission.\
**Cause:** a stale macOS permission record.\
**Fix:** run `tccutil reset Camera`, then `python3 game/scripts/check_camera.py` and approve the new prompt.

**Symptom:** the game opens the wrong camera (iPhone Continuity Camera or a virtual camera).\
**Cause:** the app prefers the built-in camera but macOS can report it at another index.\
**Fix:** list indices with `python3 game/scripts/check_camera.py`, test one with `python3 game/scripts/check_camera.py 1`, then start with `ARFN_CAMERA_INDEX=1 python3 main.py`.

**Symptom:** the game pauses and asks for the hand check again during play.\
**Cause:** the hand left the on-screen detection box or was not detected for too long.\
**Fix:** keep the hand inside the yellow box in the lower-right camera preview and improve lighting.

## Hand tracking

**Symptom:** hand tracking falls back to the OpenCV color tracker on Python 3.13.\
**Cause:** newer `mediapipe` builds expose only the `mp.tasks` API, which needs the Hand Landmarker model file.\
**Fix:** download it to `assets/models/hand_landmarker.task` (`curl -L -o assets/models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`) or point `HAND_LANDMARKER_MODEL` at an existing copy.

## Crashes and logs

**Symptom:** the window closes without a message.\
**Cause:** an uncaught exception in the game loop.\
**Fix:** read `data/crash.log`; the MediaPipe/TFLite `GL version`, `XNNPACK delegate` and `landmark_projection_calculator` lines in it are warnings, not the cause.

**Symptom:** you need the native MediaPipe or macOS log lines for debugging.\
**Cause:** `main.py` hides native stderr by default.\
**Fix:** run `ARFN_SHOW_NATIVE_LOGS=1 python3 main.py`.

## Music

**Symptom:** rocks spawn on a fixed pattern instead of the song's beats.\
**Cause:** the TCN beat tracker and its fallbacks (madmom, librosa) are missing or failed on the file.\
**Fix:** run `python3 scripts/setup_tcn.py` once after installing requirements.
