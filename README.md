# Real-Time Pothole & Road Crack Detection

End-to-end instance segmentation system that detects **potholes** (`class 0`) and **road cracks** (`class 1`) from a live phone camera, assigns severity (`minor` / `moderate` / `severe`), attaches GPS coordinates, suppresses duplicate reports, and displays live pins on a web map dashboard.

- **Live Deployed URL:** _Pending public deployment (Hugging Face Spaces / Render)_
- **Demo Video (3–5 min):** _Pending real-road walk recording_

---

## 1. Datasets & Combination Rationale

| Dataset | Source | License | Images |
|---|---|---|---:|
| **Potholes Detection Segmentation (v1)** | [Roboflow Universe](https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation) | CC BY 4.0 | 780 |
| **CRACK500** | [fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection) | Research / Academic (MIT-style repo) | 2,146 |

- **Why combined:** Neither dataset contains both classes. Combining them produces **2,926** labeled images (`0 = pothole`, `1 = crack`).
- **Zero-leakage 70 / 20 / 10 split:** Grouped by source stem/timestamp before splitting so Roboflow augmented copies and CRACK500 image crops never leak across splits:
  - **Train:** 2,053 (70.2%) — 547 pothole, 1,506 crack
  - **Validation:** 590 (20.2%) — 158 pothole, 432 crack
  - **Test (held-out):** 283 (9.7%) — 75 pothole, 208 crack

---

## 2. Model & Held-Out Test Results

- **Model:** `YOLOv8s-seg` (COCO pretrained, 50 epochs, `imgsz=640`, `batch=4`)
- **Augmentations:** Horizontal flip (`fliplr=0.5`), mosaic (`mosaic=1.0`), HSV brightness/contrast (`hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`), scale (`scale=0.5`), and custom on-GPU **directional motion blur** (`p=0.25`) for walking camera stability.
- **GPU Inference Speed (RTX 3050 6GB):** ~12.2 ms/image (**~82 FPS**).

| Class | Test Images | Instances | **Mask mAP@50** | **Mask mAP@50-95** |
|---|---:|---:|---:|---:|
| **All** | 283 | 746 | **0.531 (53.1%)** | **0.260 (26.0%)** |
| **Pothole** | 75 | 170 | **0.740 (74.0%)** | **0.397 (39.7%)** |
| **Crack** | 208 | 576 | **0.322 (32.2%)** | **0.124 (12.4%)** |

See [training_report.md](training_report.md) for full details, and `artifacts/` for `results.png`, `confusion_matrix.png`, and `val_predictions.jpg`.

---

## 3. Application Architecture

- **Live Phone Camera (`/`)**: Streams rear camera frames to `POST /predict`, draws segmentation masks + labels + severity on an HTML5 canvas overlay, and tracks GPS via browser Geolocation.
- **Severity Estimation**: Computed from mask-to-image area ratio (`< 1.5%` = `minor`, `1.5%–5%` = `moderate`, `>= 5%` = `severe`).
- **Duplicate-Report Suppression (`POST /reports`)**: Suppresses repeat detections of the same defect type within **15 meters** and **60 seconds** (or **8 s** cooldown if GPS is unavailable).
- **Live Map Dashboard**: Leaflet map updated in real time over WebSocket (`/ws/reports`) without page refresh; clicking a pin shows the annotated photo, type, severity, timestamp, and GPS coordinates.
- **Still Image Upload**: Upload any road image to inspect masks, labels, confidence, and severity.

---

## 4. Setup & Run Locally

```powershell
# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 2. Install dependencies (if setting up fresh)
pip install -r requirements.txt

# 3. Start FastAPI backend + Web Dashboard
uvicorn app.backend.main:app --host 0.0.0.0 --port 8081
```

Open `http://127.0.0.1:8081` in your browser (or `http://<your-LAN-IP>:8081` on your phone—note that mobile browsers require HTTPS for camera/GPS access over non-localhost URLs, so use the deployed public HTTPS link for phone testing).

### Docker / Cloud Deployment

```bash
docker build -t road-damage-app .
docker run -p 7860:7860 road-damage-app
```

---

## 5. Real-Road Test (500 m Walk)

_Pending field test after public deployment:_
- **Distance walked:** >= 500 m
- **Total defects passed:** _TBD_
- **Found:** _TBD_
- **Missed:** _TBD_
- **Wrong alerts:** _TBD_
