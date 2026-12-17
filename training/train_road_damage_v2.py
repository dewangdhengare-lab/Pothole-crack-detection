import os
from pathlib import Path
import random

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent.parent / ".ultralytics"))

import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "processed" / "road_damage_v2" / "data.yaml"


def _motion_blur_kernels(device, dtype):
    """Precompute 4 directional 7x7 motion-blur kernels (0, 45, 90, 135 deg)."""
    k = 7
    kernels = []
    # Horizontal
    k_h = torch.zeros((k, k), device=device, dtype=dtype)
    k_h[k // 2, :] = 1.0 / k
    kernels.append(k_h)
    # Vertical
    k_v = torch.zeros((k, k), device=device, dtype=dtype)
    k_v[:, k // 2] = 1.0 / k
    kernels.append(k_v)
    # Diagonal 45
    k_d1 = torch.eye(k, device=device, dtype=dtype) / k
    kernels.append(k_d1)
    # Anti-diagonal 135
    k_d2 = torch.flip(k_d1, dims=[1])
    kernels.append(k_d2)
    return kernels


class MotionBlurSegmentationTrainer(SegmentationTrainer):
    """YOLOv8 SegmentationTrainer with on-GPU directional motion blur augmentation."""

    def __init__(self, *args, motion_blur_prob=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.motion_blur_prob = motion_blur_prob
        self._mb_kernels = None

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if self.model.training and self.motion_blur_prob > 0:
            imgs = batch["img"]
            if self._mb_kernels is None or self._mb_kernels[0].device != imgs.device or self._mb_kernels[0].dtype != imgs.dtype:
                self._mb_kernels = _motion_blur_kernels(imgs.device, imgs.dtype)

            b = imgs.shape[0]
            for i in range(b):
                if random.random() < self.motion_blur_prob:
                    kern = random.choice(self._mb_kernels)
                    weight = kern.view(1, 1, 7, 7).repeat(imgs.shape[1], 1, 1, 1)
                    blurred = F.conv2d(imgs[i : i + 1], weight, padding=3, groups=imgs.shape[1])
                    imgs[i] = blurred[0]
        return batch


def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("=" * 60)
    print("ROAD DAMAGE V2 SEGMENTATION TRAINING (70/20/10 + MOTION BLUR)")
    print("=" * 60)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Dataset:", DATA_YAML)
    print("Model: yolov8s-seg.pt (COCO pretrained)")
    print("Epochs: 50 | imgsz: 640 | batch: 4 | motion_blur_prob: 0.25")
    print("=" * 60)

    model = YOLO(str(ROOT / "yolov8s-seg.pt"))
    model.train(
        trainer=MotionBlurSegmentationTrainer,
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=4,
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
        fliplr=0.5,
        mosaic=1.0,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project=str(ROOT / "runs" / "segment"),
        name="road_damage_v2_yolov8s_seg",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
