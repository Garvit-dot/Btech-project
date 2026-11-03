import json
import random
import shutil
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "bitewing"
IMAGE_DIR = RAW_DIR / "images"
ANNOTATION_FILE = (
    RAW_DIR / "annotations" / "bitewing_annotations.json.json"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "bitewing_dataset"

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def main():
    print("=" * 65)
    print("BITEWING DATASET PREPARATION")
    print("=" * 65)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Images not found: {IMAGE_DIR}")

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotations not found: {ANNOTATION_FILE}"
        )

    with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco["images"]
    annotations = coco["annotations"]
    categories = sorted(coco["categories"], key=lambda x: x["id"])

    # Map original COCO category IDs to contiguous zero-based IDs.
    original_to_new = {
        category["id"]: index
        for index, category in enumerate(categories)
    }

    class_names = [
        category["name"]
        for category in categories
    ]

    print(f"\nImages in JSON: {len(images)}")
    print(f"Annotations: {len(annotations)}")
    print(f"Classes: {class_names}")

    # Confirm every source image exists.
    for image in images:
        image_path = IMAGE_DIR / Path(image["file_name"]).name

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing image referenced by JSON: {image_path}"
            )

    # Split at image level, never at annotation level.
    shuffled_images = images.copy()
    random.Random(RANDOM_SEED).shuffle(shuffled_images)

    split_index = int(len(shuffled_images) * TRAIN_RATIO)
    train_images = shuffled_images[:split_index]
    val_images = shuffled_images[split_index:]

    print(f"\nTrain images: {len(train_images)}")
    print(f"Validation images: {len(val_images)}")

    image_to_split = {}
    for image in train_images:
        image_to_split[image["id"]] = "train"
    for image in val_images:
        image_to_split[image["id"]] = "val"

    annotations_by_image = defaultdict(list)
    for annotation in annotations:
        annotations_by_image[annotation["image_id"]].append(
            annotation
        )

    # Prepare output directories.
    for split in ("train", "val"):
        (OUTPUT_DIR / "images" / split).mkdir(
            parents=True, exist_ok=True
        )
        (OUTPUT_DIR / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )
        (OUTPUT_DIR / "annotations").mkdir(
            parents=True, exist_ok=True
        )

    # Prevent stale files from an earlier run from being included.
    for split in ("train", "val"):
        for folder in (
            OUTPUT_DIR / "images" / split,
            OUTPUT_DIR / "labels" / split,
        ):
            for path in folder.iterdir():
                if path.is_file():
                    path.unlink()

    coco_outputs = {
        "train": [],
        "val": []
    }

    yolo_counts = {
        "train": Counter(),
        "val": Counter()
    }

    for image in images:
        split = image_to_split[image["id"]]

        filename = Path(image["file_name"]).name
        source_path = IMAGE_DIR / filename

        destination_image = (
            OUTPUT_DIR / "images" / split / filename
        )
        shutil.copy2(source_path, destination_image)

        width = image["width"]
        height = image["height"]

        yolo_lines = []

        for ann in annotations_by_image[image["id"]]:
            x, y, box_width, box_height = ann["bbox"]

            if (
                box_width <= 0
                or box_height <= 0
                or x < 0
                or y < 0
                or x + box_width > width + 1e-3
                or y + box_height > height + 1e-3
            ):
                raise ValueError(
                    f"Invalid box in image {filename}: {ann['bbox']}"
                )

            class_id = original_to_new[ann["category_id"]]

            # COCO xywh -> YOLO normalized center-x, center-y, w, h
            center_x = (x + box_width / 2) / width
            center_y = (y + box_height / 2) / height
            normalized_width = box_width / width
            normalized_height = box_height / height

            yolo_lines.append(
                f"{class_id} "
                f"{center_x:.8f} "
                f"{center_y:.8f} "
                f"{normalized_width:.8f} "
                f"{normalized_height:.8f}"
            )

            yolo_counts[split][class_id] += 1

        label_path = (
            OUTPUT_DIR / "labels" / split
            / f"{Path(filename).stem}.txt"
        )

        label_path.write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
            encoding="utf-8"
        )

        # Keep COCO structure for MMDetection-based models.
        coco_image = dict(image)
        coco_image["file_name"] = filename
        coco_outputs[split].append(coco_image)

    # Build split-specific COCO files, retaining original category IDs.
    for split, split_images in (
        ("train", train_images),
        ("val", val_images)
    ):
        split_image_ids = {
            image["id"] for image in split_images
        }

        split_annotations = [
            dict(ann)
            for ann in annotations
            if ann["image_id"] in split_image_ids
        ]

        output_coco = {
            "info": coco.get("info", {}),
            "licenses": coco.get("licenses", []),
            "images": coco_outputs[split],
            "annotations": split_annotations,
            "categories": categories
        }

        json_path = (
            OUTPUT_DIR / "annotations"
            / f"instances_{split}.json"
        )

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output_coco, f, indent=2)

        print(
            f"{split.capitalize()} COCO annotations: "
            f"{len(split_annotations)}"
        )

    # YOLO dataset configuration.
    yaml_lines = [
        f"path: {OUTPUT_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(class_names)}",
        "names:"
    ]

    for index, name in enumerate(class_names):
        yaml_lines.append(f"  {index}: {name}")

    yaml_path = OUTPUT_DIR / "dataset.yaml"
    yaml_path.write_text(
        "\n".join(yaml_lines) + "\n",
        encoding="utf-8"
    )

    # Save category ID mapping and split metadata.
    metadata = {
        "source_images": len(images),
        "source_annotations": len(annotations),
        "train_images": len(train_images),
        "val_images": len(val_images),
        "num_classes": len(class_names),
        "class_names": class_names,
        "original_to_yolo_class_id": {
            str(original_id): new_id
            for original_id, new_id in original_to_new.items()
        },
        "random_seed": RANDOM_SEED,
        "train_ratio": TRAIN_RATIO
    }

    with open(
        OUTPUT_DIR / "dataset_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2)

    print("\nYOLO annotations by class:")
    for class_id, name in enumerate(class_names):
        print(
            f"  {class_id}: {name}: "
            f"train={yolo_counts['train'][class_id]}, "
            f"val={yolo_counts['val'][class_id]}"
        )

    print("\nPreparation complete.")
    print(f"Dataset directory: {OUTPUT_DIR}")
    print(f"YOLO config: {yaml_path}")
    print("Original images and annotations were not modified.")


if __name__ == "__main__":
    main()