
# Foot-Traffic & Line-Crossing Counter

## Overview
A Computer Vision module designed to detect and track people entering and exiting a retail store using video footage.

## Objective
- Detect people in retail entrance videos.
- Track detected people across frames using tracking IDs.
- Count customer entry and exit events using a virtual line.
- Calculate estimated store occupancy.

## Technologies
- Python
- Ultralytics YOLO
- ByteTrack
- OpenCV
- Supervision

## Project Status

- **Day 1:** Project setup, dependencies installed, and sample videos collected.
- **Day 2:** Implemented YOLO-based person detection and tracking using ByteTrack with persistent tracking IDs.
- **Day 3:** Implemented virtual entrance line visualization, bottom-center position tracking, and movement trajectories for tracked people.