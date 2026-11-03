from pathlib import Path

from mmrotate.datasets import DOTADataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_IMAGE_DIR = PROJECT_ROOT / "data" / "mmrotate_dota" / "train" / "images"
TRAIN_ANN_DIR = PROJECT_ROOT / "data" / "mmrotate_dota" / "train" / "annfiles"

VAL_IMAGE_DIR = PROJECT_ROOT / "data" / "mmrotate_dota" / "val" / "images"
VAL_ANN_DIR = PROJECT_ROOT / "data" / "mmrotate_dota" / "val" / "annfiles"


CLASS_NAMES = (
    "GP",
    "boneloss",
    "caries",
    "crown",
    "dental_stone",
    "erupting_tooth",
    "filled",
    "healing_socket",
    "missing",
    "opturation",
    "periapical_lesion",
    "pulp_stone",
    "rootcanal",
    "working_length_rct",
)


def main():

    print("=" * 70)
    print("MMROTATE DATASET LOADING TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # TRAIN DATASET
    # --------------------------------------------------------

    train_dataset = DOTADataset(
        ann_file=str(TRAIN_ANN_DIR),
        data_prefix=dict(img_path=str(TRAIN_IMAGE_DIR)),
        metainfo=dict(classes=CLASS_NAMES),
        pipeline=[],
        test_mode=False,
    )

    print("\nTRAIN DATASET")
    print("-" * 70)
    print("Number of images:", len(train_dataset))

    # --------------------------------------------------------
    # VALIDATION DATASET
    # --------------------------------------------------------

    val_dataset = DOTADataset(
        ann_file=str(VAL_ANN_DIR),
        data_prefix=dict(img_path=str(VAL_IMAGE_DIR)),
        metainfo=dict(classes=CLASS_NAMES),
        pipeline=[],
        test_mode=True,
    )

    print("\nVALIDATION DATASET")
    print("-" * 70)
    print("Number of images:", len(val_dataset))

    # --------------------------------------------------------
    # Inspect one training sample
    # --------------------------------------------------------

    print("\nSAMPLE INSPECTION")
    print("-" * 70)

    sample = train_dataset[0]

    print("Sample type:", type(sample))

    if isinstance(sample, dict):

        print("Available keys:")
        for key in sample.keys():
            print("  -", key)

    print("\nDataset loading completed successfully.")

    print("=" * 70)


if __name__ == "__main__":
    main()