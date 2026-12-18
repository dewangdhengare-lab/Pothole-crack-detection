import base64
from io import BytesIO
import gc
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from app.backend.privacy import blur_faces_and_plates
from app.backend.reports_store import ReportStore

FRONTEND_DIR = ROOT / "app" / "frontend"
DATA_DIR = ROOT / "app" / "backend" / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "reports.db"

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
CLASS_NAMES = {0: "pothole", 1: "crack"}
CLASS_COLORS = {0: (0, 120, 255), 1: (0, 220, 120)}  # BGR
SEVERITY_RANK = {"minor": 1, "moderate": 2, "severe": 3}


def resolve_model_path() -> Path | None:
    env_path = os.environ.get("MODEL_PATH")
    candidates = [
        Path(env_path) if env_path else None,
        ROOT / "models" / "best.pt",
        ROOT / "runs" / "segment" / "road_damage_v2_yolov8s_seg" / "weights" / "best.pt",
        ROOT / "runs" / "segment" / "road_damage_yolov8s_seg" / "weights" / "best.pt",
    ]
    for c in candidates:
        if c and c.is_file():
            return c
    return None


def classify_severity(mask_area_ratio: float) -> str:
    if mask_area_ratio >= 0.05:
        return "severe"
    if mask_area_ratio >= 0.015:
        return "moderate"
    return "minor"


def decode_image(contents: bytes) -> tuple[np.ndarray, str, int, int]:
    try:
        img = Image.open(BytesIO(contents))
        img_format = img.format
        if img_format not in ALLOWED_FORMATS:
            raise HTTPException(status_code=415, detail="Unsupported image format.")
        rgb = img.convert("RGB")
        w, h = rgb.size
        bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        return bgr, img_format, w, h
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid or corrupted image.")


def run_segmentation(model: Any, bgr: np.ndarray, conf: float = 0.25, draw: bool = False) -> tuple[list[dict], np.ndarray | None, float]:
    h, w = bgr.shape[:2]
    img_area = float(max(w * h, 1))
    t0 = time.perf_counter()
    results = model.predict(source=bgr, imgsz=640, conf=conf, verbose=False, retina_masks=True)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    detections: list[dict[str, Any]] = []
    annotated = bgr.copy() if draw else None
    overlay = bgr.copy() if draw else None

    if results and len(results) > 0:
        res = results[0]
        boxes = res.boxes
        masks = res.masks
        if boxes is not None and len(boxes) > 0:
            for idx in range(len(boxes)):
                cls_id = int(boxes.cls[idx].item())
                score = float(boxes.conf[idx].item())
                x1, y1, x2, y2 = [round(float(v), 1) for v in boxes.xyxy[idx].tolist()]
                label = CLASS_NAMES.get(cls_id, str(cls_id))

                polygon_norm: list[list[float]] = []
                mask_area = 0.0
                if masks is not None and idx < len(masks.xy):
                    pts = masks.xy[idx]
                    if len(pts) >= 3:
                        pts_int = pts.astype(np.int32)
                        mask_area = float(cv2.contourArea(pts_int))
                        polygon_norm = [[round(float(px / max(w, 1)), 4), round(float(py / max(h, 1)), 4)] for px, py in pts[::max(1, len(pts) // 40)]]
                        if draw and overlay is not None and annotated is not None:
                            color = CLASS_COLORS.get(cls_id, (255, 255, 0))
                            cv2.fillPoly(overlay, [pts_int], color)
                            cv2.polylines(annotated, [pts_int], True, color, 2)

                if mask_area <= 0.0:
                    mask_area = max((x2 - x1) * (y2 - y1) * 0.65, 1.0)

                area_ratio = mask_area / img_area
                severity = classify_severity(area_ratio)

                if draw and annotated is not None:
                    color = CLASS_COLORS.get(cls_id, (255, 255, 0))
                    cv2.putText(
                        annotated,
                        f"{label} {score:.2f} ({severity})",
                        (int(x1), max(int(y1) - 8, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                detections.append(
                    {
                        "class_id": cls_id,
                        "label": label,
                        "confidence": round(score, 4),
                        "severity": severity,
                        "mask_area_ratio": round(area_ratio, 5),
                        "bbox": [x1, y1, x2, y2],
                        "polygon": polygon_norm,
                    }
                )

    if draw and annotated is not None and overlay is not None:
        annotated = cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0)

    return detections, annotated, infer_ms


class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, payload: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


app = FastAPI(title="Road Damage Detection API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = ReportStore(db_path=DB_PATH, upload_dir=UPLOADS_DIR)
ws_manager = ConnectionManager()
MODEL_PATH = resolve_model_path()
_MODEL: Any = None
_MODEL_LOCK = threading.Lock()


def get_model() -> Any:
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if MODEL_PATH is None:
        return None
    with _MODEL_LOCK:
        if _MODEL is None:
            import torch
            torch.set_num_threads(1)
            from ultralytics import YOLO
            _MODEL = YOLO(str(MODEL_PATH))
            gc.collect()
    return _MODEL


@app.on_event("startup")
def _warm_model_in_background():
    if MODEL_PATH is not None:
        threading.Thread(target=get_model, daemon=True).start()

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def root():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    return {"message": "Road Damage Detection API is running", "model_loaded": _MODEL is not None}


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": _MODEL is not None,
        "model_ready": MODEL_PATH is not None,
        "model_path": str(MODEL_PATH) if MODEL_PATH else None,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    conf: float = Form(default=0.25),
    return_image: bool = Form(default=False),
):
    model = get_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Segmentation model weights not loaded.")

    contents = await file.read(MAX_FILE_SIZE + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB size limit.")

    bgr, img_format, w, h = decode_image(contents)
    detections, annotated, infer_ms = run_segmentation(model, bgr, conf=conf, draw=return_image)

    response: dict[str, Any] = {
        "filename": file.filename,
        "format": img_format,
        "width": w,
        "height": h,
        "latitude": latitude,
        "longitude": longitude,
        "inference_ms": round(infer_ms, 2),
        "detections": detections,
    }

    if return_image and annotated is not None:
        annotated, blurred_regions = blur_faces_and_plates(annotated)
        response["privacy_blurred_regions"] = blurred_regions
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            response["annotated_image_base64"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    return response


@app.post("/reports")
async def create_report(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    conf: float = Form(default=0.25),
):
    model = get_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Segmentation model weights not loaded.")

    contents = await file.read(MAX_FILE_SIZE + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file.")

    bgr, _, _, _ = decode_image(contents)
    detections, annotated, infer_ms = run_segmentation(model, bgr, conf=conf, draw=True)
    if not detections:
        return {"created": False, "suppressed": False, "reason": "No defects detected", "detections": []}

    top = max(detections, key=lambda d: (SEVERITY_RANK.get(d["severity"], 0), d["confidence"]))
    annotated, blurred_regions = blur_faces_and_plates(annotated)
    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode annotated image.")

    result = store.add_report(
        defect_type=top["label"],
        severity=top["severity"],
        confidence=top["confidence"],
        latitude=latitude,
        longitude=longitude,
        image_bytes=buf.tobytes(),
    )

    if result["suppressed"]:
        return {"created": False, "suppressed": True, "reason": result["reason"], "detections": detections}

    await ws_manager.broadcast({"type": "new_report", "report": result["report"]})
    return {
        "created": True,
        "suppressed": False,
        "report": result["report"],
        "inference_ms": round(infer_ms, 2),
        "detections": detections,
    }


@app.get("/reports")
def list_reports():
    return {"reports": store.list_reports()}


@app.delete("/reports")
def clear_reports():
    store.clear_reports()
    return {"cleared": True}


@app.websocket("/ws/reports")
async def reports_websocket(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
