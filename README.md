# Gesture and drowsiness detection

Two things a camera can notice: how many fingers you are holding up, and whether you are falling asleep.

## Drowsiness

```mermaid
flowchart LR
  Camera["Camera"] --> Face["Find the face"]
  Face --> Points["Place 68 points<br/>dlib"]
  Points --> Eyes["Measure how open<br/>the eyes are"]
  Eyes -- open --> Camera
  Eyes -- closed --> Count["Count the frames"]
  Count -- 48 in a row --> Warn["Warning on screen"]
```

For each eye, the code divides its height by its width. The ratio drops when the eye closes. If it stays under 0.3 for 48 frames in a row, a warning appears. A blink is too short to trigger it.

## Gestures

There are two versions, so the simple one can be compared with the learned one.

```mermaid
flowchart LR
  Hand["Hand in the box"] --> A["Outline the hand"]
  A --> B["Count the gaps<br/>between fingers"]
  B --> N["1 to 5"]
  Photo["Hand photo"] --> CNN["Trained network<br/>four convolution layers"]
  CNN --> M["None, or 1 to 5"]
```

The first uses only geometry in OpenCV and runs live. The second is a network trained on photos of hands.

## Files

| File | What it does |
| --- | --- |
| `main.py` | Drowsiness warning from a camera |
| `HandGestureRecognitionOpenCV.py` | Live finger counting with no training |
| `TrainingHandGesture.py` | Trains the gesture network and saves `model.h5` |
| `test.py` | Runs the trained network on a folder of photos |

## Run it

```bash
pip install opencv-python dlib imutils scipy numpy tensorflow keras
python main.py                            # press q to stop
python HandGestureRecognitionOpenCV.py    # press Esc to stop
```

- `main.py` needs dlib's `shape_predictor_68_face_landmarks.dat` in this folder. It opens camera 2; change `VideoCapture(2)` to `0` for a built-in camera.
- The gesture dataset is not included. Set its folder at the top of `TrainingHandGesture.py` and in `test.py`.
