"""
Train MobileNetV2 for plant disease classification.
Uses the same class names as disease_classifier.py for consistency.
Expects disease_dataset/classification/train/ with one subfolder per class:
  - Early_Blight
  - Healthy
  - Leaf_Spot_Disease
Run prepare_disease_dataset.py first to create the folder structure, then add images.
Saves to models/disease_model.keras and models/classes.json.
"""
import json
import sys
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Single source of truth: must match folder names (underscores) and display order (alphabetical)
CLASS_FOLDERS = ["Early_Blight", "Healthy", "Leaf_Spot_Disease"]
CLASS_NAMES = ["Early Blight", "Healthy", "Leaf Spot Disease"]

PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_DIR = PROJECT_ROOT / "disease_dataset" / "classification" / "train"
MODELS_DIR = PROJECT_ROOT / "models"
IMG_SIZE = (224, 224)
BATCH = 16
EPOCHS = 10
VALIDATION_SPLIT = 0.2


def main():
    models_dir = MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    train_dir = TRAIN_DIR
    if not train_dir.is_dir():
        print(f"Error: Training directory not found: {train_dir}")
        print("Run prepare_disease_dataset.py first, then add images to each class folder.")
        sys.exit(1)

    # Check that expected class subfolders exist and have images
    missing = []
    empty = []
    for folder_name in CLASS_FOLDERS:
        class_path = train_dir / folder_name
        if not class_path.is_dir():
            missing.append(folder_name)
            continue
        images = list(class_path.glob("*.jpg")) + list(class_path.glob("*.jpeg")) + list(class_path.glob("*.png"))
        if not images:
            empty.append(folder_name)

    if missing:
        print(f"Error: Missing class folders in {train_dir}: {', '.join(missing)}")
        print("Run prepare_disease_dataset.py to create the folder structure.")
        sys.exit(1)
    if empty:
        print(f"Error: No images found in: {', '.join(empty)}")
        print("Add .jpg/.jpeg/.png images to each class subfolder and run again.")
        sys.exit(1)

    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=VALIDATION_SPLIT,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
    )

    train_gen = datagen.flow_from_directory(
        str(train_dir),
        target_size=IMG_SIZE,
        batch_size=BATCH,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_gen = datagen.flow_from_directory(
        str(train_dir),
        target_size=IMG_SIZE,
        batch_size=BATCH,
        class_mode="categorical",
        subset="validation",
        shuffle=True,
        seed=42,
    )

    num_classes = train_gen.num_classes
    if num_classes != len(CLASS_NAMES):
        print(f"Error: Found {num_classes} classes in dataset but expected {len(CLASS_NAMES)}.")
        print(f"Folder names must be exactly: {CLASS_FOLDERS}")
        sys.exit(1)

    # Build MobileNetV2 model (use ImageNet weights if download works; else train from scratch)
    try:
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
        print("Using ImageNet-pretrained MobileNetV2.")
    except Exception as e:
        print(f"Could not download ImageNet weights ({e}). Training from scratch.")
        base = MobileNetV2(weights=None, include_top=False, input_shape=(224, 224, 3))
    base.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    output = Dense(num_classes, activation="softmax")(x)

    model = Model(base.input, output)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    model_path = models_dir / "disease_model.keras"
    model.save(model_path)
    print(f"Saved model to {model_path}")

    classes_path = models_dir / "classes.json"
    with open(classes_path, "w") as f:
        json.dump(CLASS_NAMES, f, indent=2)
    print(f"Saved class names to {classes_path}")
    print("Done. Use the model in the app or pipeline.")


if __name__ == "__main__":
    main()
