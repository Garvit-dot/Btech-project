import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches


PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = PROJECT_ROOT / "data/raw/bitewing/images"

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "data/raw/bitewing/annotations/bitewing_annotations.json.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs/bitewing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_IMAGES = 9
RANDOM_SEED = 42


def main():
    with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]

    categories = {
        category["id"]: category["name"]
        for category in data["categories"]
    }

    annotations_by_image = {}
    for ann in annotations:
        annotations_by_image.setdefault(
            ann["image_id"], []
        ).append(ann)

    random.seed(RANDOM_SEED)
    selected = random.sample(
        images, min(NUM_IMAGES, len(images))
    )

    columns = 3
    rows = (len(selected) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows, columns,
        figsize=(18, 6 * rows)
    )
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, image_info in zip(axes, selected):
        image_path = IMAGE_DIR / image_info["file_name"]

        image = cv2.imread(str(image_path))
        if image is None:
            ax.set_title(f"Could not read {image_info['file_name']}")
            ax.axis("off")
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(image)

        image_annotations = annotations_by_image.get(
            image_info["id"], []
        )

        for ann in image_annotations:
            x, y, width, height = ann["bbox"]
            class_name = categories.get(
                ann["category_id"],
                str(ann["category_id"])
            )

            rectangle = patches.Rectangle(
                (x, y),
                width,
                height,
                linewidth=1.3,
                edgecolor="lime",
                facecolor="none"
            )
            ax.add_patch(rectangle)

            ax.text(
                x,
                max(0, y - 3),
                class_name,
                color="yellow",
                fontsize=7,
                bbox=dict(
                    facecolor="black",
                    alpha=0.65,
                    pad=1
                )
            )

        ax.set_title(
            f"{image_info['file_name']} "
            f"| {len(image_annotations)} boxes"
        )
        ax.axis("off")

    for ax in axes[len(selected):]:
        ax.axis("off")

    fig.suptitle(
        "Bitewing Dataset — Annotation Verification",
        fontsize=16
    )
    fig.tight_layout()

    output_path = OUTPUT_DIR / "bitewing_annotation_samples.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved visualisation to:\n{output_path}")


if __name__ == "__main__":
    main()
