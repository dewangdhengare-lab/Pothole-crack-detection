
from pathlib import Path
from PIL import Image

folders = {
    "Train": {
        "path": Path(
            "data/raw/pavement crack datasets-20210103T153625Z-001/"
            "traincrop/traincrop"
        ),
        "mask_suffix": ".png",
    },
    "Validation": {
        "path": Path(
            "data/raw/pavement crack datasets-20210103T153625Z-001/"
            "valdata/valdata"
        ),
        "mask_suffix": "_mask.png",
    },
    "Test": {
        "path": Path(
            "data/raw/pavement crack datasets-20210103T153625Z-001/"
            "testdata/testdata"
        ),
        "mask_suffix": "_mask.png",
    },
}

for name, info in folders.items():
    folder = info["path"]
    suffix = info["mask_suffix"]

    images = sorted(folder.glob("*.jpg"))

    orientation_counts = {}
    missing_masks = 0
    dimension_mismatches = 0

    print(f"\n--- {name} dataset ---")
    print("Images found:", len(images))

    for image_path in images:
        mask_path = folder / f"{image_path.stem}{suffix}"

        if not mask_path.exists():
            missing_masks += 1
            continue

        with Image.open(image_path) as img:
            orientation = img.getexif().get(274, 1)
            image_size = img.size

        with Image.open(mask_path) as mask:
            mask_size = mask.size

        orientation_counts[orientation] = (
            orientation_counts.get(orientation, 0) + 1
        )

        # Compare stored dimensions.
        if image_size != mask_size:
            dimension_mismatches += 1

    print("EXIF orientation counts:", orientation_counts)
    print("Missing masks:", missing_masks)
    print("Stored dimension mismatches:", dimension_mismatches)
    print("Matched image-mask pairs:", len(images) - missing_masks)

print("\nInspection complete.")
