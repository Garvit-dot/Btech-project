
from pathlib import Path
from mmdet.apis import DetInferencer

config = "configs/rtmdet/rtmdet_tiny_bitewing.py"
checkpoint = (
    "runs/mmrotate/rtmdet_tiny_bitewing/"
    "best_coco_bbox_mAP_epoch_15.pth"
)

image_dir = Path("data/bitewing_dataset/images/val")
output_dir = Path("runs/mmrotate/bitewing_predictions")

if not Path(checkpoint).exists():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

if not image_dir.exists():
    raise FileNotFoundError(f"Validation images not found: {image_dir}")

inferencer = DetInferencer(
    model=config,
    weights=checkpoint,
    device="cuda:0"
)

images = sorted(
    p for p in image_dir.iterdir()
    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
)

if not images:
    raise RuntimeError(f"No images found in {image_dir}")

output_dir.mkdir(parents=True, exist_ok=True)

for image_path in images:
    result = inferencer(
        str(image_path),
        pred_score_thr=0.15,
        return_vis=True
    )

    visualizations = result.get("visualization", [])
    if visualizations and visualizations[0] is not None:
        import cv2
        destination = output_dir / image_path.name
        cv2.imwrite(
            str(destination),
            cv2.cvtColor(visualizations[0], cv2.COLOR_RGB2BGR)
        )
        print("Saved:", destination)

print(f"\nDone. Check predictions in: {output_dir}")
