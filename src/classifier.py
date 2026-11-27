"""Dog and cat classifier from the lesson text.

The saved photo tuple is 200x200. The pasted network uses 224x224.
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

IMAGE_SIZE = (224, 224)
PHOTO_SIZE = (200, 200)
SPLIT_SEED = 42
TEST_FRACTION = 0.2
BATCH_SIZE = 32
CLASSES = ["dog", "cat"]
TUPLE_PATH = PROCESSED_DIR / "photos_labels.npz"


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


def _memory_total_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def save_photo_tuple(dogs: list[Path], cats: list[Path]) -> Path | None:
    """Load every photo when the machine has more than 12 GB of RAM.

    The screenshots say to reshape those photos to 200x200 and save the photos
    with their labels.
    """
    if _memory_total_bytes() <= 12 * 1024**3:
        return None
    if TUPLE_PATH.exists():
        return TUPLE_PATH
    items = [(path, 0) for path in dogs] + [(path, 1) for path in cats]
    photos = np.empty((len(items), PHOTO_SIZE[0], PHOTO_SIZE[1], 3), dtype=np.uint8)
    labels = np.empty((len(items),), dtype=np.int8)
    for index, (path, label) in enumerate(items):
        image = Image.open(path).convert("RGB").resize(PHOTO_SIZE)
        photos[index] = np.asarray(image)
        labels[index] = label
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(TUPLE_PATH, photos=photos, labels=labels)
    return TUPLE_PATH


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
    """Add the remaining elements that form the model."""
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def train(model, trdata, tsdata):
    """Train the model and measure its performance.

    ModelCheckpoint and EarlyStopping are passed to fit_generator.
    The checkpoint stores the model in the models folder.
    The step counts are the solution sample's, so the call does not walk every photo.
    """
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        verbose=1,
        save_best_only=True,
        mode="auto",
    )
    early = EarlyStopping(monitor="val_accuracy", patience=20, verbose=1, mode="auto")
    if not hasattr(model, "fit_generator"):
        model.fit_generator = model.fit
    return model.fit_generator(
        trdata,
        steps_per_epoch=100,
        validation_data=tsdata,
        validation_steps=10,
        epochs=1,
        callbacks=[checkpoint, early],
    )


def load_best_model():
    from tensorflow.keras.models import load_model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Best model was not saved at {MODEL_PATH}")
    return load_model(MODEL_PATH)


def predict_test(model, tsdata) -> dict:
    """Use the test set to make predictions."""
    tsdata.reset()
    probabilities = model.predict(tsdata, steps=10, verbose=1)
    class_indices = {index: name for name, index in tsdata.class_indices.items()}
    predicted_index = np.argmax(probabilities, axis=1)
    names = [class_indices[int(index)] for index in predicted_index]
    return {
        "predicted_names": names,
        "class_indices": tsdata.class_indices,
    }


def run_training() -> dict:
    dogs, cats = labeled_images()
    save_contact_sheets(dogs, cats)
    save_photo_tuple(dogs, cats)
    split_dataset(dogs, cats)
    trdata, tsdata = make_generators()
    model = compile_model(build_model())
    history = train(model, trdata, tsdata)
    best = load_best_model()
    result = predict_test(best, tsdata)
    measured = history.history
    result["loss"] = float(measured["loss"][-1])
    result["accuracy"] = float(measured["accuracy"][-1])
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "test_results.txt").write_text(
        "\n".join(
            [
                f"loss: {result['loss']:.4f}",
                f"accuracy: {result['accuracy']:.4f}",
                f"class indices: {result['class_indices']}",
                f"predictions: {len(result['predicted_names'])}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return result
