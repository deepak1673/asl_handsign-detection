# ASL Hand Sign Detection & Computer Automation

A real-time single-hand ASL gesture recognition and computer automation system using computer vision, deep learning, FastAPI, and PyAutoGUI.

The system detects one hand through a webcam, extracts 21 hand landmarks, converts them into a 42-dimensional feature vector, classifies the gesture using a trained TensorFlow/Keras model, and maps recognized gestures to computer-control actions using PyAutoGUI.

## Features

- Real-time webcam-based hand detection
- Single-hand gesture recognition
- 21-point hand landmark extraction using cvzone
- 42-dimensional `(x, y)` feature representation
- Custom gesture dataset collection
- TensorFlow/Keras gesture classification
- Real-time prediction
- FastAPI-based model inference API
- Gesture-to-action mapping
- PyAutoGUI-based keyboard and mouse automation
- Extendable to additional gestures

## System Architecture

```text
                    Webcam
                       |
                       v
                   OpenCV
                       |
                       v
              cvzone Hand Detector
                       |
                       v
                 Single Hand
                       |
                       v
               21 Hand Landmarks
                       |
                       v
                42 Features
               (x0...x20,y0...y20)
                       |
                       v
             TensorFlow / Keras
                       |
                       v
                ASL Prediction
                       |
                       v
               Gesture Mapping
                       |
                       v
                   PyAutoGUI
                       |
              +--------+--------+
              |                 |
              v                 v
          Keyboard           Mouse
          Actions            Actions
```

## Project Overview

The project uses computer vision to recognize predefined hand gestures from a webcam.

Instead of processing the complete image directly, the system extracts the coordinates of the 21 landmarks of a single detected hand.

Each landmark provides:

```text
x coordinate
y coordinate
```

Therefore:

```text
21 landmarks × 2 coordinates = 42 features
```

These features are passed to the trained TensorFlow/Keras model.

```text
Webcam Frame
     ↓
Hand Detection
     ↓
21 Landmarks
     ↓
42-Dimensional Feature Vector
     ↓
ML Model
     ↓
Gesture Prediction
     ↓
PyAutoGUI Action
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| OpenCV | Webcam and image processing |
| cvzone | Hand detection and landmarks |
| NumPy | Numerical processing |
| CSV | Dataset storage |
| TensorFlow | Deep learning |
| Keras | Model loading/inference |
| FastAPI | REST API |
| Pydantic | API request validation |
| Uvicorn | API server |
| PyAutoGUI | Keyboard/mouse automation |

## Hand Detection

The project currently uses one hand at a time.

The hand detector identifies:

```text
1 hand
↓
21 landmarks
↓
42 numerical features
```

The system is designed for single-hand static gesture recognition rather than two-hand or continuous sign-language sentence recognition.

## Hand Landmark Representation

A detected hand contains 21 landmarks.

Each landmark provides:

```text
x
y
```

The feature vector is:

```text
[x0, x1, ..., x20, y0, y1, ..., y20]
```

Total:

```text
21 × 2 = 42 features
```

The collected data is stored in CSV files.

Example:

```text
x0,x1,x2,...,x20,y0,y1,y2,...,y20
```

## Project Structure

```text
asl_handsign-detection/
│
├── Data/
│   ├── A.csv
│   ├── B.csv
│   ├── C.csv
│   ├── 4.csv
│   └── R.csv
│
├── Model/
│   ├── asl_model_cnn.keras
│   ├── mo.keras
│   └── labels.txt
│
├── asl_moddel_cnn.keras
├── combined_data.csv
├── datacollection.py
├── maiin.py
└── README.md
```

## Current Supported Gestures

The current dataset/model contains:

```text
A
B
C
4
R
```

The system can be extended by collecting additional gesture samples and retraining the model.

## Dataset Collection

The data collection process is implemented using:

```text
datacollection.py
```

Workflow:

```text
Webcam
   ↓
Detect Single Hand
   ↓
Extract 21 Landmarks
   ↓
Extract x/y Coordinates
   ↓
Create 42 Features
   ↓
Save to CSV
```

The class can be selected in the data collection script.

Example:

```python
class_name = 'A'
```

Samples are captured from the webcam and saved into the corresponding CSV file.

## Running Data Collection

Install:

```bash
pip install opencv-python cvzone numpy
```

Run:

```bash
python datacollection.py
```

Then:

1. Show the required hand gesture.
2. Keep one hand inside the camera view.
3. Press `s` to save a sample.
4. Continue collecting samples.
5. Press `ESC` to exit.

Samples are stored under:

```text
Data/
```

## Machine Learning Model

The project uses a trained TensorFlow/Keras model for gesture classification.

Pipeline:

```text
42-Dimensional Landmark Vector
              ↓
       TensorFlow/Keras
              ↓
       Class Probabilities
              ↓
       Predicted Gesture
```

Example:

```text
Input:
42 landmark features

Output:

A → 0.91
B → 0.04
C → 0.02
4 → 0.01
R → 0.02
```

Predicted class:

```text
A
```

## Real-Time Recognition

The real-time pipeline is:

```text
Webcam
   ↓
OpenCV Frame
   ↓
cvzone Hand Detector
   ↓
Single Hand
   ↓
21 Landmarks
   ↓
42 Features
   ↓
Keras Model
   ↓
Prediction
   ↓
Gesture
```

## PyAutoGUI Automation

A major extension of the project is the use of PyAutoGUI.

Instead of stopping at gesture classification:

```text
Gesture
   ↓
Prediction
```

the system maps the recognized gesture to a computer action:

```text
Gesture
   ↓
Prediction
   ↓
Action Mapping
   ↓
PyAutoGUI
   ↓
Computer Action
```

Example:

```text
Recognized Gesture
        ↓
        A
        ↓
   PyAutoGUI
        ↓
Keyboard / Mouse Action
```

This turns the project from a simple gesture classifier into a gesture-controlled computer interaction system.

## Gesture-to-Action Concept

Possible mappings:

```text
Gesture A → Keyboard action
Gesture B → Mouse action
Gesture C → Application control
Gesture R → Custom automation
Gesture 4 → Custom automation
```

Possible use cases:

```text
Media control
Presentation control
Volume control
Mouse interaction
Keyboard shortcuts
Application navigation
Accessibility interfaces
```

## Complete Automation Pipeline

```text
                  WEBCAM
                     |
                     v
              OpenCV Capture
                     |
                     v
             Hand Detection
                     |
                     v
              Single Hand
                     |
                     v
             21 Landmarks
                     |
                     v
              42 Features
                     |
                     v
          TensorFlow/Keras
                     |
                     v
            Gesture Class
                     |
                     v
           Action Mapping
                     |
                     v
                PyAutoGUI
                     |
          +----------+----------+
          |                     |
          v                     v
       Keyboard               Mouse
        Action                Action
```

## FastAPI Inference API

The project also contains a FastAPI-based inference layer.

The API implementation is:

```text
maiin.py
```

Endpoint:

```text
POST /predict
```

The API receives landmark data and passes it to the trained model.

## API Architecture

```text
Client
  |
  | POST /predict
  v
FastAPI
  |
  v
Pydantic Validation
  |
  v
NumPy Processing
  |
  v
TensorFlow/Keras
  |
  v
Prediction
  |
  v
JSON Response
```

## API Request

Example:

```json
{
  "landmarks": [
    120,
    210,
    135,
    190,
    150,
    175
  ]
}
```

The example is shortened for demonstration. A real request must contain the complete feature vector expected by the model.

## API Response

Example:

```json
{
  "prediction": "A",
  "confidences": [
    0.91,
    0.04,
    0.02,
    0.01,
    0.02
  ]
}
```

## Running FastAPI

Install:

```bash
pip install fastapi uvicorn pydantic numpy tensorflow
```

Start:

```bash
uvicorn maiin:app --reload
```

API:

```text
http://127.0.0.1:8000
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

## Model Path

Before running the API, make sure the model path inside `maiin.py` points to the actual model file.

For example:

```python
model = tf.keras.models.load_model("Model/asl_model_cnn.keras")
```

The repository contains multiple Keras model artifacts, so the model used for inference should be explicitly selected.

## Label Ordering

The model's output order must match the label mapping.

For example:

```python
labels = ["A", "B", "C", "4", "R"]
```

The ordering must be consistent with the labels used during model training.

Always verify:

```text
Model output index
        =
Label index
```

before deploying the model.

## Installation

Clone:

```bash
git clone https://github.com/deepak1673/asl_handsign-detection.git
cd asl_handsign-detection
```

Create a virtual environment.

Windows:

```bash
python -m venv venv
venv\Scriptsctivate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install opencv-python cvzone numpy tensorflow fastapi uvicorn pydantic pyautogui
```

## requirements.txt

Recommended:

```text
opencv-python
cvzone
numpy
tensorflow
fastapi
uvicorn
pydantic
pyautogui
```

Install:

```bash
pip install -r requirements.txt
```

## End-to-End Execution

```text
1. Start webcam
        ↓
2. Detect one hand
        ↓
3. Extract landmarks
        ↓
4. Convert to 42 features
        ↓
5. Send features to model
        ↓
6. Predict gesture
        ↓
7. Map gesture to action
        ↓
8. Execute PyAutoGUI action
```

Example:

```text
Hand Gesture
     ↓
     A
     ↓
Model predicts "A"
     ↓
Action Mapping
     ↓
PyAutoGUI
     ↓
Keyboard/Mouse event
```

## Use Cases

### Computer Control

```text
Gesture → Keyboard shortcut
Gesture → Mouse action
Gesture → Application control
```

### Media Control

```text
Gesture → Play/Pause
Gesture → Next
Gesture → Previous
Gesture → Volume
```

### Presentation Control

```text
Gesture → Next slide
Gesture → Previous slide
Gesture → Start presentation
```

### Accessibility

Gesture-based interaction can provide an alternative input mechanism for computer systems.

## Current Limitations

The current project focuses on static, single-hand gesture recognition.

Limitations:

- Only one hand is detected.
- Only a limited number of gestures/classes are currently supported.
- It recognizes predefined gestures rather than complete ASL sentences.
- Dynamic gestures are not currently modeled as temporal sequences.
- The current feature representation uses x/y landmark coordinates.
- The training pipeline is not fully included in the repository.
- Model label ordering should be kept consistent with training.
- FastAPI is currently intended for local inference/development.
- PyAutoGUI actions should be carefully mapped to avoid unintended computer interactions.

## Future Improvements

### More Gestures

Expand the dataset to:

```text
A-Z
0-9
```

Collect samples from:

```text
different users
different lighting
different backgrounds
different hand orientations
different camera distances
```

### Landmark Normalization

Normalize landmarks relative to the wrist:

```text
Raw coordinates
      ↓
Wrist-relative coordinates
      ↓
Scale normalization
      ↓
Model
```

This can make the model less dependent on camera position and hand size.

### Confidence Threshold

Instead of always accepting the highest probability:

```text
Prediction confidence
        ↓
confidence < threshold?
        |
       YES
        ↓
     Unknown
```

This can reduce incorrect actions.

### Dynamic Gesture Recognition

For movement-based gestures:

```text
Video Frames
      ↓
Landmarks per Frame
      ↓
Time Sequence
      ↓
LSTM / GRU / Transformer
      ↓
Gesture / Word
```

### Gesture Sentence Formation

Extend the system from:

```text
Gesture → Action
```

to:

```text
Gesture
   ↓
Recognized Character
   ↓
Text Buffer
   ↓
Word
   ↓
Sentence
```

### Better Computer Automation

Create a configurable mapping:

```text
gesture_config.json
```

Example:

```json
{
  "A": "play_pause",
  "B": "next",
  "C": "previous",
  "4": "volume_up",
  "R": "volume_down"
}
```

Then:

```text
Gesture
   ↓
Config
   ↓
Action
   ↓
PyAutoGUI
```

### Web Interface

A future version can include:

```text
Webcam
   ↓
Real-time recognition
   ↓
Detected gesture
   ↓
Confidence
   ↓
Action
```

using Streamlit or React.

## Model Evaluation

For a complete ML evaluation, add:

```text
Accuracy
Precision
Recall
F1 Score
Confusion Matrix
Per-class Accuracy
```

Example:

```text
             Predicted
          A   B   C   4   R

Actual A
Actual B
Actual C
Actual 4
Actual R
```

This helps identify commonly confused gestures.

## Safety Considerations for PyAutoGUI

Because PyAutoGUI can control the user's computer, gesture-to-action mappings should be designed carefully.

Recommended:

```text
Low confidence
     ↓
No action
```

and:

```text
Unknown gesture
     ↓
No action
```

For important actions:

```text
Gesture
   ↓
Confirmation
   ↓
PyAutoGUI action
```

This reduces accidental keyboard/mouse operations.

## Learning Outcomes

This project demonstrates practical experience with:

- Computer vision
- Hand landmark detection
- Feature engineering
- Dataset collection
- Supervised classification
- TensorFlow/Keras
- Real-time inference
- OpenCV
- cvzone
- FastAPI
- REST APIs
- Pydantic
- PyAutoGUI
- Human-computer interaction
- Gesture-based automation

## Resume Description

### ASL Hand Sign Detection & Computer Automation

Developed a real-time single-hand ASL gesture recognition system using OpenCV and cvzone for 21-point hand landmark extraction, TensorFlow/Keras for gesture classification, and PyAutoGUI for gesture-driven keyboard and mouse automation.

### Alternative

Built a computer vision pipeline that converts single-hand landmarks into 42-dimensional feature vectors for real-time gesture classification, exposing model inference through FastAPI and integrating PyAutoGUI for automated computer interaction.

## Project Highlights

```text
Single-Hand Detection
        +
21 Hand Landmarks
        +
42-D Feature Engineering
        +
TensorFlow/Keras
        +
FastAPI
        +
PyAutoGUI
        =
Gesture-Controlled Computer System
```

## Author

Deepak Javaji

GitHub:

https://github.com/deepak1673

## Repository

https://github.com/deepak1673/asl_handsign-detection

## License

No license is currently included in the repository.

Add an appropriate open-source license before distributing the project publicly.
