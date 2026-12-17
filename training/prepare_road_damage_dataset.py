
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageOps


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

POTHOLE_ROOT = ROOT / "data" / "raw" / "potholes"
CRACK_ROOT = ROOT / "data" / "raw" / "crack500"

OUTPUT_ROOT = ROOT / "data" / "processed" / "road_damage"

SPLITS = ("train", "val", "test")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# 2. DIRECTORY AND SOURCE CHECKS
# ============================================================

def check_source_directories():
    required = [
        POTHOLE_ROOT / "train" / "images",
        POTHOLE_ROOT / "train" / "labels",
        POTHOLE_ROOT / "valid" / "images",
        POTHOLE_ROOT / "valid" / "labels",
        POTHOLE_ROOT / "test" / "images",
        POTHOLE_ROOT / "test" / "labels",
        CRACK_ROOT / "traincrop" / "traincrop",
        CRACK_ROOT / "valdata" / "valdata",
        CRACK_ROOT / "testdata" / "testdata",
    ]

    for folder in required:
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Required source directory not found: {folder}"
            )

    print("All source directories verified.")


def check_output_directories():
    for split in SPLITS:
        for category in ("images", "labels"):
            folder = OUTPUT_ROOT / category / split
            folder.mkdir(parents=True, exist_ok=True)

    print("Output directories checked.")
    print("Existing files will be preserved.")


def find_images(folder, extensions=IMAGE_EXTENSIONS):
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )


def get_output_split(split):
    return (
        OUTPUT_ROOT / "images" / split,
        OUTPUT_ROOT / "labels" / split,
    )


# ============================================================
# 3. PROCESS POTHOLE DATASET
# ============================================================

def process_potholes(source_split, output_split):
    image_dir = POTHOLE_ROOT / source_split / "images"
    label_dir = POTHOLE_ROOT / source_split / "labels"

    output_images, output_labels = get_output_split(output_split)

    images = find_images(image_dir)

    if not images:
        raise RuntimeError(
            f"No pothole images found in {image_dir}"
        )

    processed = 0
    skipped = 0

    for image_path in images:
        source_label = label_dir / f"{image_path.stem}.txt"

        if not source_label.exists():
            raise FileNotFoundError(
                f"Missing pothole label: {source_label}"
            )

        new_name = f"pothole_{image_path.stem}{image_path.suffix.lower()}"

        destination_image = output_images / new_name
        destination_label = (
            output_labels / f"pothole_{image_path.stem}.txt"
        )

        # Skip a complete pair already created by an earlier run.
        if destination_image.exists() and destination_label.exists():
            skipped += 1
            continue

        # Never silently overwrite an incomplete pair.
        if destination_image.exists() or destination_label.exists():
            raise FileExistsError(
                f"Incomplete existing pothole pair: {image_path.stem}"
            )

        # Validate and preserve original segmentation polygons.
        new_lines = []

        for line_number, line in enumerate(
            source_label.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue

            values = line.split()

            # One class ID plus at least three x,y coordinate pairs.
            if len(values) < 7 or len(values) % 2 == 0:
                raise ValueError(
                    f"Invalid YOLO segmentation label: "
                    f"{source_label}, line {line_number}"
                )

            if values[0] != "0":
                raise ValueError(
                    f"Unexpected pothole class ID in {source_label}: "
                    f"{values[0]}"
                )

            # Unified class 0 = pothole.
            new_lines.append("0 " + " ".join(values[1:]))

        shutil.copy2(image_path, destination_image)

        destination_label.write_text(
            "\n".join(new_lines),
            encoding="utf-8",
        )

        processed += 1

    print(
        f"Potholes ({output_split}): "
        f"{processed} processed, {skipped} skipped"
    )


# ============================================================
# 4. CONVERT CRACK MASKS TO YOLO SEGMENTATION POLYGONS
# ============================================================

def mask_to_yolo_polygons(mask):
    height, width = mask.shape

    if height == 0 or width == 0:
        raise ValueError("Crack mask has invalid dimensions.")

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    lines = []

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)

        if perimeter <= 0:
            continue

        polygon = cv2.approxPolyDP(
            contour,
            epsilon=0.002 * perimeter,
            closed=True,
        )

        points = polygon.reshape(-1, 2)

        if len(points) < 3:
            points = contour.reshape(-1, 2)

        # Remove consecutive duplicate points without changing contour order.
        points = points.astype(np.int32)

        if len(points) > 1:
            keep = np.ones(len(points), dtype=bool)
            keep[1:] = np.any(points[1:] != points[:-1], axis=1)
            points = points[keep]

        # Remove a repeated closing point if present.
        if len(points) > 1 and np.array_equal(points[0], points[-1]):
            points = points[:-1]

        normalized = []

        for x, y in points:
            x_norm = x / max(width - 1, 1)
            y_norm = y / max(height - 1, 1)

            normalized.extend([
                f"{np.clip(x_norm, 0, 1):.6f}",
                f"{np.clip(y_norm, 0, 1):.6f}",
            ])

        if len(normalized) >= 6:
            # Unified class 1 = crack.
            lines.append("1 " + " ".join(normalized))

    return lines


# ============================================================
# 5. PROCESS CRACK DATASET
# ============================================================

def process_cracks(split):
    if split == "train":
        image_dir = CRACK_ROOT / "traincrop" / "traincrop"
    elif split == "val":
        image_dir = CRACK_ROOT / "valdata" / "valdata"
    elif split == "test":
        image_dir = CRACK_ROOT / "testdata" / "testdata"
    else:
        raise ValueError(f"Unknown split: {split}")

    output_images, output_labels = get_output_split(split)

    # IMPORTANT:
    # Crack source folders also contain PNG masks.
    # Read only JPEG images, never treat masks as input images.
    images = find_images(
        image_dir,
        extensions={".jpg", ".jpeg"},
    )

    if not images:
        raise RuntimeError(
            f"No crack JPEG images found in {image_dir}"
        )

    processed = 0
    skipped = 0
    total_polygons = 0
    empty_masks = 0

    for image_path in images:

        # Training masks use the same basename.
        if split == "train":
            mask_path = image_path.with_suffix(".png")
        else:
            mask_path = image_path.with_name(
                image_path.stem + "_mask.png"
            )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing crack mask: {mask_path}"
            )

        new_name = f"crack_{image_path.stem}.jpg"

        destination_image = output_images / new_name
        destination_label = (
            output_labels / f"crack_{image_path.stem}.txt"
        )

        # Resume safely when both files already exist.
        if destination_image.exists() and destination_label.exists():
            skipped += 1
            continue

        if destination_image.exists() or destination_label.exists():
            raise FileExistsError(
                f"Incomplete existing crack pair: {image_path.stem}"
            )

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:
            raise RuntimeError(
                f"Could not read crack mask: {mask_path}"
            )

        # Correct EXIF orientation of the original JPEG.
        # Preserve original pixel orientation.
# Crack masks match the stored JPEG pixel dimensions.
        with Image.open(image_path) as source_image:
            original_image = source_image.convert("RGB")

            expected_size = (
                mask.shape[1],
                mask.shape[0],
            )

            if original_image.size != expected_size:
                raise ValueError(
                    "Image-mask dimensions do not match:\n"
                    f"Image: {image_path}\n"
                    f"Image size: {original_image.size}\n"
                    f"Mask: {mask_path}\n"
                    f"Mask size: {expected_size}"
                )

            # Save without EXIF metadata so orientation is not applied twice.
            original_image.save(
                destination_image,
                format="JPEG",
                quality=95,
            )

        lines = mask_to_yolo_polygons(mask)

        if not lines:
            empty_masks += 1

        destination_label.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        processed += 1
        total_polygons += len(lines)

    print(
        f"Cracks ({split}): "
        f"{processed} processed, {skipped} skipped, "
        f"{total_polygons} polygons generated, "
        f"{empty_masks} empty masks"
    )


# ============================================================
# 6. CREATE YOLO DATASET YAML
# ============================================================

def create_data_yaml():
    yaml_content = """path: .
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: pothole
  1: crack
"""

    yaml_path = OUTPUT_ROOT / "data.yaml"

    yaml_path.write_text(
        yaml_content,
        encoding="utf-8",
    )

    print(f"Dataset YAML created: {yaml_path}")


# ============================================================
# 7. FINAL DATASET SUMMARY
# ============================================================

def print_dataset_summary():
    print("\n" + "=" * 60)
    print("FINAL DATASET SUMMARY")
    print("=" * 60)

    for split in SPLITS:
        image_dir, label_dir = get_output_split(split)

        image_count = len(find_images(image_dir))
        label_count = len(list(label_dir.glob("*.txt")))

        print(
            f"{split.upper():5} | "
            f"Images: {image_count:5} | "
            f"Labels: {label_count:5}"
        )

        if image_count != label_count:
            raise RuntimeError(
                f"Image-label count mismatch in {split}!"
            )

    print("=" * 60)


# ============================================================
# 8. MAIN
# ============================================================

def main():
    print("=" * 60)
    print("ROAD DAMAGE DATASET PREPROCESSING")
    print("=" * 60)

    check_source_directories()
    check_output_directories()

    split_mapping = {
        "train": "train",
        "val": "valid",
        "test": "test",
    }

    for split in SPLITS:
        print(f"\nPROCESSING {split.upper()} SPLIT")
        print("-" * 60)

        process_potholes(
            source_split=split_mapping[split],
            output_split=split,
        )

        process_cracks(split)

    create_data_yaml()
    print_dataset_summary()

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
