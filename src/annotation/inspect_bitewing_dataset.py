import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "bitewing" / "images"
ANNOTATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "bitewing"
    / "annotations"
    / "bitewing_annotations.json.json"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    print("=" * 65)
    print("BITEWING DATASET INSPECTION")
    print("=" * 65)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}"
        )

    images = [
        p for p in IMAGE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(f"\nImage directory: {IMAGE_DIR}")
    print(f"Annotation file: {ANNOTATION_FILE}")
    print(f"Total image files: {len(images)}")

    print("\nImage extensions:")
    print(dict(Counter(p.suffix.lower() for p in images)))

    with ANNOTATION_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print("\nJSON top-level type:", type(data).__name__)

    if isinstance(data, dict):
        print("JSON top-level keys:", list(data.keys()))

        # COCO-style annotation file
        if all(k in data for k in ("images", "annotations", "categories")):
            json_images = data["images"]
            annotations = data["annotations"]
            categories = data["categories"]

            print("\nDetected COCO-style structure")
            print("Images listed in JSON:", len(json_images))
            print("Annotations:", len(annotations))
            print("Categories:", len(categories))

            print("\nCategories:")
            for category in categories:
                print(
                    f"  ID={category.get('id')}, "
                    f"name={category.get('name')}"
                )

            image_ids = {img.get("id") for img in json_images}
            annotation_image_ids = {
                ann.get("image_id") for ann in annotations
            }

            missing_ids = annotation_image_ids - image_ids
            print("\nAnnotation image IDs absent from images list:",
                  len(missing_ids))

            print("\nFirst 3 image records:")
            for item in json_images[:3]:
                print(item)

            print("\nFirst 3 annotation records:")
            for item in annotations[:3]:
                print(item)

            filenames = {
                Path(img.get("file_name", "")).name
                for img in json_images
            }
            actual_filenames = {p.name for p in images}

            missing_files = sorted(filenames - actual_filenames)
            unlisted_files = sorted(actual_filenames - filenames)

            print("\nJSON image filenames missing on disk:",
                  len(missing_files))
            for name in missing_files[:10]:
                print("  MISSING:", name)

            print("\nDisk images absent from JSON:", len(unlisted_files))
            for name in unlisted_files[:10]:
                print("  UNLISTED:", name)

            bbox_formats = Counter()
            invalid_bbox_count = 0

            for ann in annotations:
                bbox = ann.get("bbox")
                bbox_formats[len(bbox) if isinstance(bbox, list) else None] += 1

                if (
                    not isinstance(bbox, list)
                    or len(bbox) != 4
                    or not all(isinstance(v, (int, float)) for v in bbox)
                    or bbox[2] <= 0
                    or bbox[3] <= 0
                ):
                    invalid_bbox_count += 1

            print("\nBounding-box list lengths:", dict(bbox_formats))
            print("Invalid/missing COCO [x, y, width, height] boxes:",
                  invalid_bbox_count)

        else:
            print("\nJSON does not have the standard COCO keys.")
            print("We need to inspect its actual schema before conversion.")

    elif isinstance(data, list):
        print("JSON is a list containing", len(data), "items.")
        print("First 3 records:")
        for item in data[:3]:
            print(item)

    else:
        print("Unexpected JSON structure; inspect the file format manually.")

    print("\nInspection complete. No files were modified.")


if __name__ == "__main__":
    main()