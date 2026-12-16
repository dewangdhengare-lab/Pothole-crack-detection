
# Real-Time Pothole and Crack Detection

## Project Overview

A machine learning project to detect and segment potholes and road cracks using computer vision. The planned system will support live camera input, GPS tagging, severity estimation, and a web-based reporting dashboard.

## Development Status

- [x] Development environment configured
- [x] Pothole dataset collected
- [x] Crack500 dataset collected
- [x] Combined datasets into YOLO segmentation format
- [x] Created two-class dataset configuration
- [x] Started YOLOv8s-seg training
- [ ] Model evaluation
- [ ] FastAPI backend
- [ ] Live camera integration
- [ ] GPS and severity estimation
- [ ] Web dashboard
- [ ] Real-road testing

## Datasets

### Potholes Detection Segmentation
- Source: Roboflow Universe
- URL: https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation/dataset/1
- License: CC BY 4.0
- Annotation: Polygon segmentation

### Crack500
- Source: Crack500 pavement crack dataset
- Repository: https://github.com/fyangneil/pavement-crack-detection
- Annotation: Binary crack masks
- Preprocessing: Converted binary masks into YOLO segmentation polygons.

## Dataset Configuration

| Class ID | Class Name |
|---|---|
| 0 | pothole |
| 1 | crack |

### Current Dataset Counts

| Split | Images |
|---|---:|
| Training | 2,440 |
| Validation | 206 |
| Testing | 280 |
| Total | 2,926 |

The current split is used for baseline training. The final experiment will address the assignment's required 70/20/10 split.

## Model Configuration

- Architecture: YOLOv8s-seg
- Task: Instance segmentation
- Pretrained weights: COCO
- Image size: 640
- Batch size: 2
- Planned epochs: 50
- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU

## Project Structure

```text
pothole-crack-detection/
├── data/
├── training/
├── models/
├── app/
│   ├── backend/
│   └── frontend/
├── notebooks/
├── reports/
├── artifacts/
├── requirements.txt
├── README.md
└── .gitignore
```

## Evaluation

- Mask mAP@50
- Mask mAP@50-95
- Per-class performance for potholes and cracks

## Planned Application

1. Capture road images through a live phone camera.
2. Run segmentation using the trained model.
3. Estimate damage severity.
4. Attach GPS coordinates.
5. Send detections to a backend API.
6. Display reports on a live map dashboard.

## Development Environment

- Python 3.11
- PyTorch 2.11.0+cu128
- Ultralytics 8.4.240
- CUDA 12.8
- NVIDIA GeForce RTX 3050 6GB Laptop GPU

## Disclaimer

This project is under active development. Model performance and application features will be documented after implementation and testing.

## Backend API

The project uses FastAPI to provide an HTTP API for road damage image processing.

### Start the backend

Activate the project virtual environment, then run:

```powershell
uvicorn app.backend.main:app --host 127.0.0.1 --port 8081
```

### API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Backend health and model status |
| POST | `/predict` | Upload and validate an image |

### Interactive API documentation

Open the following URL in your browser:

`http://127.0.0.1:8081/docs`

### Image upload requirements

- Supported formats: JPEG, PNG and WEBP.
- Maximum file size: 10 MB.
- The current `/predict` endpoint validates uploaded images.
- YOLO segmentation inference will be integrated after model training.

**Development status:** Image upload and validation tested successfully with HTTP 200.
