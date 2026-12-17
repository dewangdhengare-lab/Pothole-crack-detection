# Training Report — Real-Time Pothole & Road Crack Segmentation

## 1. Datasets Used & Combination Rationale

To detect both **potholes** (`class 0`) and **road cracks** (`class 1`) with pixel-level segmentation masks, two complementary public datasets were combined:

| Dataset | Source | License | Contribution |
|---|---|---|---|
| **Potholes Detection Segmentation (v1)** | [Roboflow Universe](https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation) | CC BY 4.0 | 780 pothole images with YOLO polygon masks |
| **CRACK500** | [fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection) | Research / Academic (MIT-style repo) | 2,146 road crack images (`traincrop`, `valdata`, `testdata`) with binary masks |

### Why & How They Were Combined
- Neither dataset alone covers both defect types. Combining them yields **2,926** labeled road-damage images across `pothole` and `crack`.
- Binary CRACK500 masks were converted to YOLO segmentation polygons using OpenCV (`cv2.RETR_EXTERNAL`, `cv2.approxPolyDP`) with **contour-order-preserving deduplication** (removing only consecutive duplicate points and repeated closing points).
- **Zero-leakage 70 / 20 / 10 split (split before processing):** Images were grouped by source stem/timestamp (so augmented Roboflow copies and CRACK500 crops from the same road photo never cross splits) and stratified into:
  - **Train:** 2,053 images (70.2%) — 547 pothole, 1,506 crack
  - **Validation:** 590 images (20.2%) — 158 pothole, 432 crack
  - **Test (held-out):** 283 images (9.7%) — 75 pothole, 208 crack

---

## 2. Model, Environment & Training Configuration

- **Architecture:** `yolov8s-seg.pt` (COCO pretrained weights, fine-tuned for 2 classes; not trained from scratch)
- **Where trained:** Local GPU — **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (PyTorch `2.11.0+cu128`, CUDA `12.8`, Ultralytics `8.4.240`)
- **Hyperparameters:** `epochs=50`, `imgsz=640`, `batch=4`, `amp=True`, `optimizer=auto`, `patience=15`, `seed=42`, `retina_masks=True`
- **Stopping reason:** Completed all **50 epochs** in **1h 03m 17s** without early stopping (`patience=15` did not trigger as validation metrics continued stabilizing through epoch 50).

### Augmentations Used & Why
| Augmentation | Setting | Purpose |
|---|---|---|
| Horizontal Flip | `fliplr=0.5` | Road defects are orientation-invariant left/right |
| Mosaic | `mosaic=1.0` (closed last 10 epochs) | Multi-scale context and mixed pothole/crack scenes |
| Brightness / Contrast / Color | `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4` | Varying daylight, shadows, and asphalt tones |
| Scale | `scale=0.5` | Varying camera-to-road distances while walking |
| **Motion Blur** | Custom on-GPU 7×7 directional kernels (`p=0.25`, 0°/45°/90°/135°) | Simulates handheld phone movement during walking |

---

## 3. Held-Out Test Set Results (283 Images, 746 Instances)

Evaluated on `data/processed/road_damage_v2/data.yaml` (`split=test`) using `models/best.pt`:

| Class | Images | Instances | Box mAP@50 | Box mAP@50-95 | **Mask mAP@50** | **Mask mAP@50-95** |
|---|---:|---:|---:|---:|---:|---:|
| **All (Combined)** | 283 | 746 | 0.542 | 0.331 | **0.531 (53.1%)** | **0.260 (26.0%)** |
| **Pothole** | 75 | 170 | 0.714 | 0.437 | **0.740 (74.0%)** | **0.397 (39.7%)** |
| **Crack** | 208 | 576 | 0.369 | 0.225 | **0.322 (32.2%)** | **0.124 (12.4%)** |

### Per-Class Analysis
- **Pothole (`74.0%` Mask mAP@50):** Exceeds the 65% strong-result threshold because potholes form compact, high-contrast 2D regions with clear boundaries.
- **Crack (`32.2%` Mask mAP@50):** Cracks are thin (often 1–5 pixels wide) and fragmented across asphalt texture, so even small boundary offsets sharply reduce mask IoU—especially under `mAP@50-95`. Fixing the polygon vertex-ordering bug raised crack Mask mAP@50 from `1.58%` (baseline) to `32.2%`, bringing combined Mask mAP@50 to **`53.1%`** (above the `50%` target).

---

## 4. Inference Speed (FPS)

- **GPU (`RTX 3050 6GB`, `imgsz=640`, test batch):** `1.2 ms` preprocess + `9.9 ms` inference + `1.1 ms` postprocess = **`12.2 ms/image` (~82 FPS)**.
- **Live Web App (HTTP frame streaming):** Target **≥ 5 FPS** over local/LAN connection; actual end-to-end FPS depends on network/CPU when deployed on cloud CPU tiers.

---

## 5. Artifacts

- Weights: `models/best.pt`
- Loss & mAP curves: `artifacts/results.png`
- Validation confusion matrix: `artifacts/confusion_matrix.png`
- Test predictions with masks: `artifacts/val_predictions.jpg`
