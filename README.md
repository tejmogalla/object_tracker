
# Object Tracking with YOLOv8 + MediaPipe Pose

This project performs real-time object detection and pose tracking using:

- YOLOv8 (Ultralytics) for object detection
- MediaPipe Pose for human skeleton tracking
- OpenCV for video processing

The processed video is saved with bounding boxes and pose landmarks.

## Installation

```bash
git clone https://github.com/yourusername/object-tracker-yolo-mediapipe.git
cd object-tracker-yolo-mediapipe
pip install -r requirements.txt
```

## Usage

Place your video as:

input.mp4

Run:

```bash
python object_tracker.py
```

Output will be:

output.mp4

## Tech Stack

- Python
- OpenCV
- MediaPipe
- Ultralytics YOLOv8
