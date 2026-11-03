
import json
import shutil
import tempfile
from pathlib import Path

ANNOTATIONS_DIR = Path("data/bitewing_dataset/annotations")
SPLITS = ("train", "val")


def repair_annotation_ids(split):
    path = ANNOTATIONS_DIR / f"instances_{split}.json"

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    annotations = data.get("annotations", [])
    images = data.get("images", [])
    categories = data.get("categories", [])

    # Check that image and category IDs referenced by annotations exist.
    image_ids = {image["id"] for image in images}
    category_ids = {category["id"] for category in categories}

    for ann in annotations:
        if ann.get("image_id") not in image_ids:
            raise ValueError(
                f"{path}: annotation references missing image "
                f"{ann.get('image_id')}"
            )
        if ann.get("category_id") not in category_ids:
            raise ValueError(
                f"{path}: annotation references missing category "
                f"{ann.get('category_id')}"
            )

    old_ids = [ann.get("id") for ann in annotations]
    duplicate_count = len(old_ids) - len(set(old_ids))

    # Back up the original file before changing anything.
    backup = path.with_suffix(path.suffix + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)

    # Give every annotation a unique ID without changing its box,
    # image, category, segmentation, or other annotation attributes.
    for new_id, ann in enumerate(annotations, start=1):
        ann["id"] = new_id

    # Write to a temporary file first, then replace the original.
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=ANNOTATIONS_DIR,
        suffix=".tmp",
        delete=False
    ) as tmp:
        json.dump(data, tmp, indent=2)
        tmp_path = Path(tmp.name)

    tmp_path.replace(path)

    # Verify the saved file.
    with path.open("r", encoding="utf-8") as f:
        check = json.load(f)

    ids = [ann["id"] for ann in check["annotations"]]
    assert len(ids) == len(set(ids)), "Duplicate annotation IDs remain!"

    print(f"\n{path}")
    print(f"Images: {len(check['images'])}")
    print(f"Annotations: {len(ids)}")
    print(f"Duplicate IDs repaired: {duplicate_count}")
    print(f"Unique IDs verified: {len(ids) == len(set(ids))}")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    for split in SPLITS:
        repair_annotation_ids(split)

    print("\nBoth COCO annotation files have been repaired.")
