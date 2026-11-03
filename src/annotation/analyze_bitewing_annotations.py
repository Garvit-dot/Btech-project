import json
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

JSON_PATH = (
    PROJECT_ROOT
    / "data/raw/bitewing/annotations/bitewing_annotations.json.json"
)


def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]
    categories = {
        c["id"]: c["name"]
        for c in data["categories"]
    }

    image_by_id = {
        image["id"]: image
        for image in images
    }

    class_counts = Counter()
    image_counts = Counter()
    boxes_by_image = defaultdict(list)
    outside_boxes = []
    invalid_boxes = []

    print("=" * 65)
    print("BITEWING ANNOTATION ANALYSIS")
    print("=" * 65)

    print(f"\nImages: {len(images)}")
    print(f"Annotations: {len(annotations)}")
    print(f"Classes: {len(categories)}")

    print("\nCategory distribution:")

    for ann in annotations:
        class_id = ann["category_id"]
        image_id = ann["image_id"]
        bbox = ann.get("bbox")

        class_counts[class_id] += 1
        image_counts[image_id] += 1

        if isinstance(bbox, list) and len(bbox) == 4:
            x, y, w, h = bbox
            image = image_by_id.get(image_id)

            if image:
                image_w = image["width"]
                image_h = image["height"]

                if (
                    x < 0 or y < 0 or w <= 0 or h <= 0
                    or x + w > image_w
                    or y + h > image_h
                ):
                    outside_boxes.append(
                        (ann["id"], image_id, bbox)
                    )

                if w <= 0 or h <= 0:
                    invalid_boxes.append(ann["id"])

            boxes_by_image[image_id].append(
                (ann, bbox)
            )

    for class_id, name in categories.items():
        print(
            f"  {name:5s}: "
            f"{class_counts[class_id]:5d} annotations"
        )

    counts = [
        image_counts.get(image["id"], 0)
        for image in images
    ]

    print("\nObjects per image:")
    print(f"  Minimum: {min(counts) if counts else 0}")
    print(f"  Maximum: {max(counts) if counts else 0}")
    print(
        f"  Average: "
        f"{sum(counts) / len(counts):.2f}"
        if counts else "  Average: 0"
    )
    print(
        f"  Images with no annotations: "
        f"{sum(n == 0 for n in counts)}"
    )

    print("\nBounding-box checks:")
    print(f"  Outside image boundaries: {len(outside_boxes)}")
    print(f"  Invalid-size boxes: {len(invalid_boxes)}")

    if outside_boxes:
        print("  First 10 boundary issues:")
        for item in outside_boxes[:10]:
            print("   ", item)

    # Inspect metadata keys without dumping the entire JSON.
    print("\nAnnotation metadata fields:")
    if annotations:
        print(" ", list(annotations[0].keys()))
        print(
            "  Attributes example:",
            annotations[0].get("attributes", {})
        )

    print("\nImage metadata fields:")
    if images:
        print(" ", list(images[0].keys()))

    print("\nAnalysis complete. No files were modified.")


if __name__ == "__main__":
    main()
