from collections import defaultdict
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
POTHOLE_ROOT = ROOT / "data" / "raw" / "potholes"
CRACK_ROOT = ROOT / "data" / "raw" / "crack500"
OUTPUT_ROOT = ROOT / "data" / "processed" / "road_damage_v2"
PREVIEW_PATH = ROOT / "reports" / "crack_v2_preview.png"

SPLITS = ("train", "val", "test")
SPLIT_RATIOS = (0.70, 0.20, 0.10)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42


def collect_pothole_groups():
    groups = defaultdict(list)
    for src_split in ("train", "valid", "test"):
        img_dir = POTHOLE_ROOT / src_split / "images"
        lbl_dir = POTHOLE_ROOT / src_split / "labels"
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                raise FileNotFoundError(f"Missing pothole label: {lbl_path}")
            group_id = img_path.name.split(".rf.")[0]
            groups[group_id].append((img_path, lbl_path))
    return groups


def collect_crack_groups():
    groups = defaultdict(list)
    sources = [
        (CRACK_ROOT / "traincrop" / "traincrop", False),
        (CRACK_ROOT / "valdata" / "valdata", True),
        (CRACK_ROOT / "testdata" / "testdata", True),
    ]
    for folder, uses_mask_suffix in sources:
        for img_path in sorted(folder.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            mask_path = (
                img_path.with_name(img_path.stem + "_mask.png")
                if uses_mask_suffix
                else img_path.with_suffix(".png")
            )
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing crack mask: {mask_path}")
            parts = img_path.stem.split("_")
            group_id = "_".join(parts[:2]) if len(parts) >= 2 else img_path.stem
            groups[group_id].append((img_path, mask_path))
    return groups


def split_groups_70_20_10(groups, seed=SEED):
    rng = random.Random(seed)
    items = list(groups.items())
    rng.shuffle(items)

    total_images = sum(len(v) for _, v in items)
    target_train = round(total_images * SPLIT_RATIOS[0])
    target_val = round(total_images * SPLIT_RATIOS[1])

    assigned = {"train": [], "val": [], "test": []}
    counts = {"train": 0, "val": 0, "test": 0}
    split_groups = {"train": set(), "val": set(), "test": set()}

    for gid, records in items:
        if counts["train"] < target_train:
            bucket = "train"
        elif counts["val"] < target_val:
            bucket = "val"
        else:
            bucket = "test"
        assigned[bucket].extend(records)
        counts[bucket] += len(records)
        split_groups[bucket].add(gid)

    assert not (split_groups["train"] & split_groups["val"]), "Train/Val group overlap!"
    assert not (split_groups["train"] & split_groups["test"]), "Train/Test group overlap!"
    assert not (split_groups["val"] & split_groups["test"]), "Val/Test group overlap!"
    return assigned


def mask_to_yolo_polygons(mask):
    height, width = mask.shape
    if height == 0 or width == 0:
        raise ValueError("Crack mask has invalid dimensions.")

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    lines = []
    for contour in contours:
        if cv2.contourArea(contour) < 4:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue

        polygon = cv2.approxPolyDP(contour, epsilon=0.002 * perimeter, closed=True)
        points = polygon.reshape(-1, 2)
        if len(points) < 3:
            points = contour.reshape(-1, 2)

        # Remove consecutive duplicate points without altering contour order.
        points = points.astype(np.int32)
        if len(points) > 1:
            keep = np.ones(len(points), dtype=bool)
            keep[1:] = np.any(points[1:] != points[:-1], axis=1)
            points = points[keep]
        if len(points) > 1 and np.array_equal(points[0], points[-1]):
            points = points[:-1]

        if len(points) < 3:
            continue

        normalized = []
        for x, y in points:
            x_norm = np.clip(x / max(width - 1, 1), 0.0, 1.0)
            y_norm = np.clip(y / max(height - 1, 1), 0.0, 1.0)
            normalized.extend([f"{x_norm:.6f}", f"{y_norm:.6f}"])

        if len(normalized) >= 6:
            lines.append("1 " + " ".join(normalized))

    return lines


def write_pothole_split(split, records):
    out_img_dir = OUTPUT_ROOT / "images" / split
    out_lbl_dir = OUTPUT_ROOT / "labels" / split
    for idx, (img_path, lbl_path) in enumerate(records):
        stem = f"pothole_{idx:05d}_{img_path.stem}"
        dst_img = out_img_dir / f"{stem}{img_path.suffix.lower()}"
        dst_lbl = out_lbl_dir / f"{stem}.txt"

        new_lines = []
        for line_no, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            vals = line.split()
            if len(vals) < 7 or len(vals) % 2 == 0:
                raise ValueError(f"Invalid YOLO label {lbl_path}:{line_no}")
            new_lines.append("0 " + " ".join(vals[1:]))

        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text("\n".join(new_lines), encoding="utf-8")


def write_crack_split(split, records):
    out_img_dir = OUTPUT_ROOT / "images" / split
    out_lbl_dir = OUTPUT_ROOT / "labels" / split
    preview_sample = None

    for idx, (img_path, mask_path) in enumerate(records):
        stem = f"crack_{idx:05d}_{img_path.stem}"
        dst_img = out_img_dir / f"{stem}.jpg"
        dst_lbl = out_lbl_dir / f"{stem}.txt"

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Could not read crack mask: {mask_path}")

        with Image.open(img_path) as src:
            rgb = src.convert("RGB")
            if rgb.size != (mask.shape[1], mask.shape[0]):
                raise ValueError(f"Size mismatch {img_path} {rgb.size} vs {mask.shape}")
            rgb.save(dst_img, format="JPEG", quality=95)

        lines = mask_to_yolo_polygons(mask)
        dst_lbl.write_text("\n".join(lines), encoding="utf-8")

        if preview_sample is None and lines:
            preview_sample = (dst_img, lines)

    return preview_sample


def save_preview(preview_sample):
    if not preview_sample:
        return
    img_path, lines = preview_sample
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    overlay = img.copy()
    for line in lines:
        coords = [float(v) for v in line.split()[1:]]
        pts = np.array(
            [[int(round(coords[i] * (w - 1))), int(round(coords[i + 1] * (h - 1)))] for i in range(0, len(coords), 2)],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [pts], (0, 255, 0))
        cv2.polylines(img, [pts], True, (0, 200, 0), 2)
    blended = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PREVIEW_PATH), blended)


def main():
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Output directory already exists: {OUTPUT_ROOT}")

    for split in SPLITS:
        (OUTPUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    pothole_splits = split_groups_70_20_10(collect_pothole_groups())
    crack_splits = split_groups_70_20_10(collect_crack_groups())

    preview = None
    total_all = 0
    summary = []
    for split in SPLITS:
        write_pothole_split(split, pothole_splits[split])
        sample = write_crack_split(split, crack_splits[split])
        if preview is None and sample is not None:
            preview = sample
        p_cnt = len(pothole_splits[split])
        c_cnt = len(crack_splits[split])
        tot = p_cnt + c_cnt
        total_all += tot
        summary.append((split, p_cnt, c_cnt, tot))

    save_preview(preview)

    yaml_path = OUTPUT_ROOT / "data.yaml"
    yaml_path.write_text(
        f"path: {OUTPUT_ROOT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnc: 2\nnames:\n  0: pothole\n  1: crack\n",
        encoding="utf-8",
    )

    print("=" * 60)
    print("DATASET V2 (70/20/10, ZERO LEAKAGE, ORDERED POLYGONS)")
    print("=" * 60)
    for split, p_cnt, c_cnt, tot in summary:
        pct = 100.0 * tot / total_all
        print(f"{split.upper():5} | Pothole: {p_cnt:4} | Crack: {c_cnt:4} | Total: {tot:4} ({pct:.1f}%)")
    print("=" * 60)


if __name__ == "__main__":
    main()
