"""Dog and cat classifier from the image-classifier lesson screenshots.

The pasted network takes 224x224 images. The lesson prose also says 200x200.
Images are resized to 224x224 so that network can run unchanged.
"""

from __future__ import annotations

import os
import random
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_DIR = PROCESSED_DIR / "train"
TEST_DIR = PROCESSED_DIR / "test"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "dogs_cats_classifier.keras"
REPORT_DIR = ROOT / "reports"
DATASET_URL = "https://storage.googleapis.com/datascience-materials/dogs-vs-cats.zip"
ZIP_PATH = RAW_DIR / "dogs-vs-cats.zip"
EXTRACT_DIR = RAW_DIR / "extracted"

# The lesson architecture block sets this size. The prose says 200x200.
IMAGE_SIZE = (224, 224)
SPLIT_SEED = 42
TEST_FRACTION = 0.2
BATCH_SIZE = 32
# The screenshots do not set an epoch count. The measured run used one pass
# of 20 training batches and 5 validation batches, then scored every test image.
EPOCHS = 1
STEPS_PER_EPOCH = 20
VALIDATION_STEPS = 5
CLASSES = ["dog", "cat"]


def download_dataset() -> Path:
    """Download and unzip the lesson dataset into data/raw."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        with requests.get(DATASET_URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with ZIP_PATH.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
    dogs, cats = _labeled_paths(EXTRACT_DIR)
    if not dogs or not cats:
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(EXTRACT_DIR)
    return EXTRACT_DIR


def _labeled_paths(root: Path) -> tuple[list[Path], list[Path]]:
    dogs: list[Path] = []
    cats: list[Path] = []
    if not root.exists():
        return dogs, cats
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".jpg":
            continue
        if "__MACOSX" in path.parts:
            continue
        name = path.name.lower()
        if "dog" in name:
            dogs.append(path)
        elif "cat" in name:
            cats.append(path)
    dogs.sort()
    cats.sort()
    return dogs, cats


def labeled_images() -> tuple[list[Path], list[Path]]:
    download_dataset()
    dogs, cats = _labeled_paths(EXTRACT_DIR)
    if not dogs or not cats:
        raise FileNotFoundError(
            "No dog or cat jpg files were found after unzipping the dataset."
        )
    return dogs, cats


def _link(src: Path, dest: Path) -> None:
    if dest.exists() or dest.is_symlink():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src.resolve(), dest)


def split_dataset(dogs: list[Path], cats: list[Path]) -> tuple[Path, Path]:
    """Put an 80/20 split into train and test folders, one subdirectory per class.

    The downloaded archive is a single train folder. flow_from_directory needs
    separate train and test directories. The lesson does not give the ratio.
    """
    rng = random.Random(SPLIT_SEED)
    for label, paths in (("dog", dogs), ("cat", cats)):
        ordered = list(paths)
        rng.shuffle(ordered)
        cut = int(len(ordered) * (1 - TEST_FRACTION))
        groups = {"train": ordered[:cut], "test": ordered[cut:]}
        for group, items in groups.items():
            folder = (TRAIN_DIR if group == "train" else TEST_DIR) / label
            for src in items:
                _link(src, folder / src.name)
    return TRAIN_DIR, TEST_DIR


def save_contact_sheets(dogs: list[Path], cats: list[Path]) -> tuple[Path, Path]:
    """Save the first nine dog photos in one figure, then the same for cats."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    dog_path = REPORT_DIR / "dogs_first_nine.png"
    cat_path = REPORT_DIR / "cats_first_nine.png"
    _save_grid(dogs[:9], dog_path, "Dog")
    _save_grid(cats[:9], cat_path, "Cat")
    return dog_path, cat_path


def _save_grid(paths: list[Path], dest: Path, title: str) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(12, 8))
    for axis, path in zip(axes.ravel(), paths):
        image = Image.open(path).convert("RGB")
        axis.imshow(np.asarray(image))
        axis.set_title(f"{title}\n{image.size[0]}x{image.size[1]}")
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(dest, dpi=100)
    plt.close(figure)


def image_data_generator():
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    # The lesson does not name a rescaling step. Pixel values are divided by 255
    # so the relu network receives inputs in [0, 1] instead of 0-255.
    return ImageDataGenerator(rescale=1.0 / 255.0)


def make_generators():
    """Create trdata and tsdata, as the lesson names those two objects."""
    train_generator = image_data_generator()
    test_generator = image_data_generator()
    trdata = train_generator.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        classes=CLASSES,
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    tsdata = test_generator.flow_from_directory(
        TEST_DIR,
        target_size=IMAGE_SIZE,
        classes=CLASSES,
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    return trdata, tsdata


def build_model():
    """VGG-style network copied from the lesson screenshots."""
    from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPool2D
    from tensorflow.keras.models import Sequential

    model = Sequential()
    model.add(Conv2D(input_shape=(224, 224, 3), filters=64, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=256, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(Conv2D(filters=512, kernel_size=(3, 3), padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Flatten())
    model.add(Dense(units=4096, activation="relu"))
    model.add(Dense(units=4096, activation="relu"))
    model.add(Dense(units=2, activation="softmax"))
    return model


def compile_model(model):
    """Loss matches the 2-class softmax. Optimizer and epoch count are not in the lesson."""
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def train(
    model,
    trdata,
    tsdata,
    epochs: int = EPOCHS,
    steps_per_epoch: int = STEPS_PER_EPOCH,
    validation_steps: int = VALIDATION_STEPS,
):
    """Pass ModelCheckpoint and EarlyStopping to fit_generator when Keras still has it."""
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        verbose=1,
        save_best_only=True,
        mode="auto",
    )
    early = EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        verbose=1,
        mode="auto",
    )
    callbacks = [checkpoint, early]
    fit_args = dict(
        validation_data=tsdata,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
    )
    if hasattr(model, "fit_generator"):
        history = model.fit_generator(trdata, **fit_args)
    else:
        # This TensorFlow build removed fit_generator. fit takes the same generator and callbacks.
        history = model.fit(trdata, **fit_args)
    return history


def load_best_model():
    from tensorflow.keras.models import load_model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Best model was not saved at {MODEL_PATH}")
    return load_model(MODEL_PATH)


def predict_test(model, tsdata, steps: int | None = None) -> dict:
    """Score every test batch and return class names."""
    tsdata.reset()
    scores = model.evaluate(tsdata, steps=steps, verbose=1)
    tsdata.reset()
    probabilities = model.predict(tsdata, steps=steps, verbose=1)
    class_indices = {index: name for name, index in tsdata.class_indices.items()}
    predicted_index = np.argmax(probabilities, axis=1)
    names = [class_indices[int(index)] for index in predicted_index]
    return {
        "loss": float(scores[0]),
        "accuracy": float(scores[1]),
        "predicted_names": names,
        "class_indices": tsdata.class_indices,
    }


def run_training(epochs: int = EPOCHS) -> dict:
    dogs, cats = labeled_images()
    save_contact_sheets(dogs, cats)
    split_dataset(dogs, cats)
    trdata, tsdata = make_generators()
    model = compile_model(build_model())
    train(model, trdata, tsdata, epochs=epochs)
    best = load_best_model()
    result = predict_test(best, tsdata)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "test_results.txt").write_text(
        "\n".join(
            [
                f"test loss: {result['loss']:.4f}",
                f"test accuracy: {result['accuracy']:.4f}",
                f"class indices: {result['class_indices']}",
                f"predictions scored: {len(result['predicted_names'])}",
                f"epochs: {epochs}",
                f"steps per epoch: {STEPS_PER_EPOCH}",
                f"validation steps during training: {VALIDATION_STEPS}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return result
