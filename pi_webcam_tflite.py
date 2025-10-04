# pi_webcam_tflite.py
from ultralytics import YOLO
import cv2, time, sys, argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model",  type=str, default="models/best_int8.tflite")
parser.add_argument("--imgsz",  type=int, default=320)   # 256/320 faster on Pi
parser.add_argument("--conf",   type=float, default=0.5)
parser.add_argument("--source", type=int, default=0)     # webcam index
parser.add_argument("--width",  type=int, default=1280)  # capture size
parser.add_argument("--height", type=int, default=720)
args = parser.parse_args()

model = YOLO(args.model)
cap = cv2.VideoCapture(args.source)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

prev, frames, fps = time.time(), 0, 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        print("Camera read failed"); break

    results = model.predict(source=frame, imgsz=args.imgsz, conf=args.conf, verbose=False)
    annotated = results[0].plot()

    frames += 1
    now = time.time()
    if now - prev >= 1.0:
        fps = frames / (now - prev)
        prev, frames = now, 0
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("YOLOv8n TFLite – Mask Detection", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
sys.exit(0)
