import cv2
import numpy as np
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Load image
frame = cv2.imread("traffic.jpeg")
frame = cv2.resize(frame, (800, 600))

results = model(frame)[0]

h, w, _ = frame.shape

# -------- COUNT FUNCTION --------
def count(region):
    x1, y1, x2, y2 = region
    c = 0
    for box in results.boxes:
        cls = int(box.cls[0])
        if cls in [2,3,5,7]:  # vehicles
            xA,yA,xB,yB = map(int, box.xyxy[0])
            cx, cy = (xA+xB)//2, (yA+yB)//2
            if x1 < cx < x2 and y1 < cy < y2:
                c += 1
    return c

# Regions
top = count((0,0,w,h//2))
bottom = count((0,h//2,w,h))
left = count((0,0,w//2,h))
right = count((w//2,0,w,h))

counts = {"TOP":top, "BOTTOM":bottom, "LEFT":left, "RIGHT":right}

# Decide green signal (simple max)
green = max(counts, key=counts.get)

# -------- ADD ONLY DIRECTION LABELS --------
cv2.putText(frame, "TOP", (w//2 - 40, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

cv2.putText(frame, "BOTTOM", (w//2 - 60, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

cv2.putText(frame, "LEFT", (10, h//2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

cv2.putText(frame, "RIGHT", (w - 100, h//2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

# -------- DASHBOARD --------
dashboard = np.zeros((600, 400, 3), dtype=np.uint8)

cv2.putText(dashboard, "SMART TRAFFIC AI",
            (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 3)

cv2.putText(dashboard, f"TOP: {top}", (30,120), 0, 0.8, (0,255,0), 2)
cv2.putText(dashboard, f"BOTTOM: {bottom}", (30,170), 0, 0.8, (255,0,0), 2)
cv2.putText(dashboard, f"LEFT: {left}", (30,220), 0, 0.8, (0,0,255), 2)
cv2.putText(dashboard, f"RIGHT: {right}", (30,270), 0, 0.8, (255,255,0), 2)

cv2.putText(dashboard, "GREEN SIGNAL",
            (30,350), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

cv2.putText(dashboard, green,
            (30,400), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

# -------- COMBINE --------
combined = np.hstack((frame, dashboard))

cv2.imshow("AI Smart Traffic System (Image)", combined)

cv2.waitKey(0)
cv2.destroyAllWindows()