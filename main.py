import cv2
import pandas as pd
from ultralytics import YOLO
from tracker import *
import cvzone
import numpy as np
import os

# Load YOLOv8 model
model = YOLO('yolov8s.pt')

# Open video
cap = cv2.VideoCapture('busfinal.mp4')

# Load COCO class list
file_path = os.path.join(os.path.dirname(__file__), "coco.txt")
with open(file_path, "r") as my_file:
    data = my_file.read()
class_list = data.split("\n")

# Tracker and Counter
tracker = Tracker()
person_counter = 0
counted_ids = set()

# Define bus entrance line (adjust coords to your video)
line_y = 350   # horizontal line across video (adjust for bus door)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1020, 500))

    # Detect objects
    results = model.predict(frame, verbose=False)
    detections = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        c = class_list[cls]

        if c == "person":
            detections.append([x1, y1, x2, y2])

    # Update tracker
    tracked_objects = tracker.update(detections)

    for obj_id, rect in tracked_objects.items():
        x1, y1, x2, y2 = rect
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # center point

        # Draw bounding box + ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cvzone.putTextRect(frame, f'ID {obj_id}', (x1, y1), 1, 1)

        # Draw center point
        cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

        # Count if crossing line
        if cy < line_y + 10 and cy > line_y - 10:  # within line threshold
            if obj_id not in counted_ids:
                person_counter += 1
                counted_ids.add(obj_id)

    # Draw counting line
    cv2.line(frame, (0, line_y), (1020, line_y), (0, 255, 255), 2)

    # Show counter
    cvzone.putTextRect(frame, f'Count: {person_counter}', (50, 50), 2, 2, colorR=(0, 0, 0))

    cv2.imshow("Bus Passenger Counter", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
