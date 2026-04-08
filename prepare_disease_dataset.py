"""
Create the folder structure required for training the MobileNetV2 disease classifier.
Run this once, then add images into each class folder:
  - disease_dataset/classification/train/Early_Blight/
  - disease_dataset/classification/train/Healthy/
  - disease_dataset/classification/train/Leaf_Spot_Disease/
Folder names must use underscores; order is alphabetical for model indices.
Does not modify disease_dataset/train/ (YOLO images/labels).
"""
from pathlib import Path

# Must match train_disease_model.CLASS_FOLDERS
CLASS_FOLDERS = ["Early_Blight", "Healthy", "Leaf_Spot_Disease"]

PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_DIR = PROJECT_ROOT / "disease_dataset" / "classification" / "train"
MODELS_DIR = PROJECT_ROOT / "models"


def main():
    train_dir = TRAIN_DIR
    train_dir.mkdir(parents=True, exist_ok=True)

    for name in CLASS_FOLDERS:
        (train_dir / name).mkdir(exist_ok=True)
        readme = train_dir / name / "README.txt"
        if not readme.exists():
            readme.write_text(
                f"Add .jpg or .png images of '{name.replace('_', ' ')}' leaves here.\n",
                encoding="utf-8",
            )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Created folder structure for disease classification:")
    for name in CLASS_FOLDERS:
        print(f"  {train_dir / name}")
    print("\nNext steps:")
    print("  1. Add images to each class folder (e.g. from your YOLO crops or a labeled dataset).")
    print("  2. Run: python train_disease_model.py")
    print("  3. Then run the app or pipeline with the saved model.")


if __name__ == "__main__":
    main()
