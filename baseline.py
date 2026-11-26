from ultralytics import YOLO
from pathlib import Path

# Select the sample video
video_path = Path("samples/video1.mp4")

if not video_path.exists():
    raise FileNotFoundError(f"Video not found: {video_path}")

# Load a lightweight pretrained YOLO model
model = YOLO("yolo11n.pt")

# Detect and track people in the video
model.track(
    source=str(video_path),
    tracker="bytetrack.yaml",
    classes=[0],
    show=True,
    persist=True,
    conf=0.3,
    verbose=False
)