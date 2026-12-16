
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Inspect one validation image and its corresponding mask
base = Path(
    "data/raw/pavement crack datasets-20210103T153625Z-001/"
    "valdata/valdata"
)

images = sorted(base.glob("*.jpg"))

if not images:
    raise FileNotFoundError(f"No JPG images found in {base}")

image_path = images[0]
mask_path = base / f"{image_path.stem}_mask.png"

if not mask_path.exists():
    raise FileNotFoundError(f"Mask not found: {mask_path}")

# Load image and mask
image = cv2.imread(str(image_path))
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if image is None or mask is None:
    raise RuntimeError("Could not read the image or mask.")

# Correct the JPEG's EXIF orientation (orientation 6)
image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Inspect mask properties
print("Image:", image_path.name)
print("Mask:", mask_path.name)
print("Image dimensions:", image.shape[:2])
print("Mask dimensions:", mask.shape)
print("Mask minimum:", mask.min())
print("Mask maximum:", mask.max())
print("Unique mask pixel values:", np.unique(mask)[:30])
print("Number of unique values:", len(np.unique(mask)))

if image.shape[:2] != mask.shape:
    print("WARNING: Image and mask dimensions do not match.")

# Create a red overlay for visualization
binary_mask = mask > 0

overlay = image_rgb.copy()
overlay[binary_mask] = (
    0.6 * overlay[binary_mask] + 0.4 * np.array([255, 0, 0])
).astype(np.uint8)

# Display and save comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image_rgb)
axes[0].set_title("Original Road Image")

axes[1].imshow(mask, cmap="gray")
axes[1].set_title("Ground Truth Mask")

axes[2].imshow(overlay)
axes[2].set_title("Crack Mask Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

output = Path("reports/crack_mask_preview.png")
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=150, bbox_inches="tight")
plt.show()

print(f"\nPreview saved to: {output}")
