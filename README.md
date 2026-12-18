# Real-Time Pothole & Road Crack Detection

End-to-end instance segmentation system that detects **potholes** (`class 0`) and **road cracks** (`class 1`) from a live phone camera, assigns severity (`minor` / `moderate` / `severe`), attaches GPS coordinates, suppresses duplicate reports, and displays live pins on a web map dashboard.

- **Live Deployed URL:** https://pothole-crack-detection.onrender.com/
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

## 5. Real-Road Test & Observed Limitations

- **Live Deployment Tested:** `https://pothole-crack-detection.onrender.com/`
- **Road Test Logged Reports:** **9** GPS-pinned pothole detections (`minor`, `moderate`, and `severe`) recorded along the walked road segment (`21.268°N, 78.970°E` and `21.153°N, 79.152°E`) with live Leaflet pins, severity color-coding, and Road Health Overlay.
- **Still-Image Inspection Tested:** Verified on multiple real-road and web pothole/crack photos (`42.3%`–`92.7%` confidence on potholes, with mask-area severity and license-plate privacy blur).
- **Found / Missed / Wrong alerts:** `9` potholes logged on the live map; exact ground-truth count of all passed/missed defects along the walk was not manually tallied, and **0** cracks were detected during the road test.

### Honest Limitations Observed
1. **Cracks missed in live camera & uploaded images:** While potholes are detected reliably (`74.0%` test Mask mAP@50), thin or low-contrast road cracks were consistently missed (`32.2%` test Mask mAP@50, `27.0%` recall). `CRACK500` contains tight top-down pavement crops, whereas real-road camera frames and web photos cover wider perspectives where thin cracks score below the default `conf=0.25` threshold.
2. **Partial pothole recall under real-world conditions:** Shallow, shadowed, or obliquely viewed potholes are occasionally missed in live frames.
3. **Free-tier cloud latency:** Render's free CPU tier introduces ~1–6 s per-frame inference latency and ~30–60 s cold-start wake-up after 15 minutes of inactivity.

---

## 6. Bonus Features Implemented

- **Offline Mode:** Queues defect reports + GPS in browser `localStorage` when offline and syncs automatically when reconnected.
- **Privacy Blur:** Blurs detected faces (OpenCV YuNet) and license plates on saved report images.
- **Road Health Map:** Color-coded severity overlay and route segments on the Leaflet map dashboard.
- **Mobile-Friendly UI:** Responsive field-survey interface with rear-camera (`facingMode: environment`) and GPS support.
