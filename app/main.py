import os
import cv2
import base64
import logging
import numpy as np
import tempfile

from fastapi import FastAPI, WebSocket, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect
from ultralytics import YOLO

# -------------------------------------
# GLOBAL LOGGER
# -------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("cheating-detector")

LOG_HISTORY = []  # memory log for UI


# -------------------------------------
# FASTAPI INIT + STATIC FRONTEND
# -------------------------------------
app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


# -------------------------------------
# LOAD YOLO MODEL
# -------------------------------------
MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)


# -------------------------------------
# UTIL HELPERS
# -------------------------------------
def annotate(img, results):
    detections = []
    annotated = img.copy()
    names = model.names

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = names.get(cls_id, "Unknown")

            detections.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 3),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2
            })

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,0,255), 2)
            cv2.putText(annotated, f"{cls_name} {conf:.2f}",
                        (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255,255,255), 2)

    return annotated, detections


def to_base64(img):
    _, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf).decode()


# -------------------------------------
# REALTIME STREAM (ONE PORT)
# -------------------------------------
@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    await ws.accept()
    logger.info("Client connected to WS")

    try:
        while True:
            frame_bytes = await ws.receive_bytes()
            frame_np = np.frombuffer(frame_bytes, dtype=np.uint8)
            frame = cv2.imdecode(frame_np, cv2.IMREAD_COLOR)

            results = model(frame)
            annotated, detections = annotate(frame, results)

            # Add to logs
            for d in detections:
                LOG_HISTORY.append(d)
                logger.info(f"Detection: {d}")

            await ws.send_json({
                "frame": to_base64(annotated),
                "detections": detections
            })

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")


# -------------------------------------
# VIDEO UPLOAD INFERENCE
# -------------------------------------
@app.post("/detect-video")
async def detect_video(file: UploadFile = File(...)):
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp.write(await file.read())
    temp.close()

    cap = cv2.VideoCapture(temp.name)
    all_dets = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        _, dets = annotate(frame, results)
        all_dets.extend(dets)

    cap.release()
    os.remove(temp.name)

    return JSONResponse({"total_detections": len(all_dets), "detections": all_dets})


# -------------------------------------
# VIEW LOG HISTORY
# -------------------------------------
@app.get("/logs")
def get_logs():
    return LOG_HISTORY
