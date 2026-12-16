from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "processed" / "road_damage" / "data.yaml"

def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("=" * 60)
    print("ROAD DAMAGE SEGMENTATION TRAINING")
    print("=" * 60)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Dataset:", DATA_YAML)
    print("Model: YOLOv8s-seg")
    print("Epochs: 50")
    print("Image size: 640")
    print("Batch size: 2")
    print("=" * 60)

    model = YOLO("yolov8s-seg.pt")

    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=2,
        device=0,
        workers=2,
        pretrained=True,
        optimizer="auto",
        amp=True,
        patience=15,
        save=True,
        plots=True,
        cache=False,
        seed=42,
        project=str(ROOT / "runs" / "segment"),
        name="road_damage_yolov8s_seg",
        exist_ok=True
    )

    print("\nTRAINING FINISHED.")
    print("Training results:", ROOT / "runs" / "segment" / "road_damage_yolov8s_seg")

if __name__ == "__main__":
    main()
