# Eye Gaze Keyboard

A real-time eye gaze estimation system that uses a webcam to track eye movements and allows users to type on an on-screen keyboard using eye gaze and blinks.

## Features

- Eye tracking using webcam
- On-screen virtual keyboard
- Highlights keys based on eye gaze direction
- Registers key selections via long blinks (1 second)
- Real-time visual feedback

## Requirements

- Python 3.8 or higher
- Webcam

## Installation

1. Clone this repository:
```
git clone https://github.com/yourusername/eye_gaze_keyboard.git
cd eye_gaze_keyboard
```

2. Install required packages:
```
pip install -r requirements.txt
```

3. Download the shape predictor model file:
   - Download `shape_predictor_68_face_landmarks.dat` from [dlib-models](https://github.com/davisking/dlib-models)
   - Place it in the project root directory

## Usage

Run the main script:
```
python main.py
```

### Instructions
- Look at keys to highlight them
- Perform a long blink (1 second) to select the highlighted key
- Press 'c' to clear typed text
- Press 'q' to quit

## Project Structure

```
eye_gaze_keyboard/
│
├── shape_predictor_68_face_landmarks.dat  # Facial landmark model (download separately)
├── keyboard_layout.py                     # Code for rendering on-screen keyboard
├── gaze_tracking.py                       # Code for gaze estimation and blink detection
├── main.py                                # Main program that integrates everything
├── utils.py                               # Helper functions
├── requirements.txt                       # Required packages
└── README.md                              # This file
```

## How It Works

1. **Face Detection**: Uses dlib's frontal face detector to locate the face in the webcam frame
2. **Landmark Detection**: Identifies 68 facial landmarks, focusing on eye regions
3. **Eye Tracking**: Uses the Eye Aspect Ratio (EAR) to detect blinks and eye movements
4. **Gaze Estimation**: Analyzes eye regions to determine gaze direction
5. **Key Mapping**: Maps gaze direction to keys on the virtual keyboard
6. **Blink Detection**: Long blinks (>1 second) register as key selections

## Limitations and Improvements

- Accuracy depends on lighting conditions and webcam quality
- User-specific calibration could improve accuracy
- Advanced eye tracking algorithms could enhance precision
- Additional features like word prediction could be added

## License

This project is licensed under the MIT License - see the LICENSE file for details. 