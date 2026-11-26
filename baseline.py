from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np
from collections import defaultdict


track_history = defaultdict(list)
LINE_START = (700, 850)
LINE_END = (1200, 850)

# Select the sample video
video_path = Path("samples/video2.mp4")

if not video_path.exists():
    raise FileNotFoundError(f"Video not found: {video_path}")

# Load a lightweight pretrained YOLO model
model = YOLO("yolo11n.pt")

# Detect and track people in the video
# Detect, track, and visualize people
results = model.track(
    source=str(video_path),
    tracker="bytetrack.yaml",
    classes=[0],
    persist=True,
    conf=0.5,
    stream=True,
    verbose=False
)

for result in results:

    # Draw YOLO bounding boxes
    frame = result.plot()

    # Draw the virtual entrance line
    cv2.line(frame, LINE_START, LINE_END, (0, 255, 255), 2)

    # Check whether tracking IDs are available
    if result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):

            # Extract bounding box coordinates
            x1, y1, x2, y2 = map(int, box)

            # Calculate bottom-center point
            center_x = (x1 + x2) // 2
            center_y = y2

            point = (center_x, center_y)

            # Store the person's trajectory
            track_history[track_id].append(point)

            # Keep only the last 30 points
            if len(track_history[track_id]) > 30:
                track_history[track_id].pop(0)

            # Draw trajectory
            points = track_history[track_id]

            if len(points) > 1:
                cv2.polylines(
                    frame,
                    [np.array(points)],
                    isClosed=False,
                    color=(0, 255, 0),
                    thickness=2
                )

            # Draw bottom-center point
            cv2.circle(frame, point, 5, (0, 0, 255), -1)

    # Resize frame for display
    display_frame = cv2.resize(frame, (960, 540))

    # Display the frame
    cv2.imshow("Foot Traffic Tracking", display_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()