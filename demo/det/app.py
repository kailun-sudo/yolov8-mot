import cv2
import time
from ultralytics import YOLO

# 加载模型
model = YOLO("best.pt")

# 摄像头，0 表示默认摄像头
cap = cv2.VideoCapture(0)

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break

    # 用 Apple MPS 推理
    results = model(
        frame,
        conf=0.4,
        imgsz=640,
        device="mps",
        verbose=False
    )

    annotated = results[0].plot(
        #labels=False, 
        conf=False)

    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(
        annotated,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLO Realtime Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()