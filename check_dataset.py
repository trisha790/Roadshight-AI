import os
from pathlib import Path

BASE_DIR = Path(__file__).parent

splits = ["train", "valid", "test"]
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total_images = 0
total_boxes = 0
errors = []

for split in splits:
    image_dir = BASE_DIR / split / "images"
    label_dir = BASE_DIR / split / "labels"

    images = {
        p.stem for p in image_dir.iterdir()
        if p.suffix.lower() in image_extensions
    }

    labels = {p.stem for p in label_dir.glob("*.txt")}

    missing_labels = images - labels
    missing_images = labels - images

    total_images += len(images)

    for name in missing_labels:
        errors.append(f"{split}: Missing label for {name}")

    for name in missing_images:
        errors.append(f"{split}: Missing image for label {name}")

    for label_file in label_dir.glob("*.txt"):
        for line_number, line in enumerate(
            label_file.read_text().splitlines(), start=1
        ):
            if not line.strip():
                continue

            try:
                values = [float(x) for x in line.split()]

                if len(values) != 5:
                    raise ValueError("Expected 5 values")

                class_id, x, y, w, h = values

                if class_id != 0:
                    raise ValueError("Unexpected class ID")

                if not all(0 <= v <= 1 for v in [x, y, w, h]):
                    raise ValueError("Coordinates must be between 0 and 1")

                if w <= 0 or h <= 0:
                    raise ValueError("Width and height must be positive")

                total_boxes += 1

            except ValueError as e:
                errors.append(
                    f"{label_file.name}, line {line_number}: {e}"
                )

    print(f"{split.upper()}: {len(images)} images, {len(labels)} labels")

print("\nTotal images:", total_images)
print("Total bounding boxes:", total_boxes)

if errors:
    print("\nProblems found:")
    for error in errors[:20]:
        print("-", error)
    print("Total problems:", len(errors))
else:
    print("\nAll image-label pairs and annotations look valid!")