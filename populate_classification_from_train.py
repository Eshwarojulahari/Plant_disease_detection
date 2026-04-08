"""
One-time script: copy images from disease_dataset/train/images into
classification/train class folders so training can run.
Uses a random split (no real labels); replace with properly labeled data for production.
"""
import random
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "disease_dataset" / "train" / "images"
CLASS_FOLDERS = ["Early_Blight", "Healthy", "Leaf_Spot_Disease"]
TRAIN_DIR = PROJECT_ROOT / "disease_dataset" / "classification" / "train"


def main():
    if not SRC.is_dir():
        print(f"Source not found: {SRC}")
        return
    images = list(SRC.glob("*.jpg")) + list(SRC.glob("*.jpeg")) + list(SRC.glob("*.png"))
    if not images:
        print(f"No images in {SRC}")
        return
    random.seed(42)
    random.shuffle(images)
    n = len(images)
    # Split roughly 1/3 each
    splits = [
        images[0 : n // 3],
        images[n // 3 : 2 * n // 3],
        images[2 * n // 3 :],
    ]
    for folder_name, imgs in zip(CLASS_FOLDERS, splits):
        dest_dir = TRAIN_DIR / folder_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(imgs):
            shutil.copy2(p, dest_dir / f"{p.stem}{p.suffix}")
        print(f"  {folder_name}: {len(imgs)} images")
    print(f"Done. {n} images split into {TRAIN_DIR}")


if __name__ == "__main__":
    main()
