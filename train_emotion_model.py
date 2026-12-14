from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow.keras import layers


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

SOURCE_DATASET = Path("archive")
PREPARED_DATASET = Path("prepared_emotions")

TRAIN_SOURCE = SOURCE_DATASET / "train"
TEST_SOURCE = SOURCE_DATASET / "test"

TRAIN_DIRECTORY = PREPARED_DATASET / "train"
TEST_DIRECTORY = PREPARED_DATASET / "test"

SELECTED_CLASSES = [
    "angry",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

IMAGE_SIZE = (96, 96)
BATCH_SIZE = 32
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 5
SEED = 123

MODEL_FILE = "emotion_model.keras"
TFLITE_FILE = "emotion_model.tflite"
LABEL_FILE = "emotion_labels.json"


# ---------------------------------------------------------
# COPY ONLY THE FIVE CLASSES WE WANT
# ---------------------------------------------------------

def prepare_dataset() -> None:
    """
    Copies the selected emotion folders into a clean dataset directory.
    Existing prepared data is removed first.
    """

    if not TRAIN_SOURCE.exists():
        raise FileNotFoundError(
            f"Training folder not found: {TRAIN_SOURCE.resolve()}"
        )

    if not TEST_SOURCE.exists():
        raise FileNotFoundError(
            f"Test folder not found: {TEST_SOURCE.resolve()}"
        )

    if PREPARED_DATASET.exists():
        shutil.rmtree(PREPARED_DATASET)

    for split_name, source_root, destination_root in [
        ("train", TRAIN_SOURCE, TRAIN_DIRECTORY),
        ("test", TEST_SOURCE, TEST_DIRECTORY),
    ]:
        destination_root.mkdir(parents=True, exist_ok=True)

        for class_name in SELECTED_CLASSES:
            source_folder = source_root / class_name
            destination_folder = destination_root / class_name

            if not source_folder.exists():
                raise FileNotFoundError(
                    f"Missing class folder: {source_folder.resolve()}"
                )

            shutil.copytree(source_folder, destination_folder)

            image_count = len(list(destination_folder.glob("*")))
            print(
                f"Copied {image_count} {class_name} images "
                f"into the {split_name} dataset."
            )


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def load_datasets():
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIRECTORY,
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )

    test_dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_DIRECTORY,
        labels="inferred",
        label_mode="int",
        color_mode="rgb",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    class_names = train_dataset.class_names

    print("\nClass order used by TensorFlow:")
    for index, class_name in enumerate(class_names):
        print(f"{index}: {class_name}")

    with open(LABEL_FILE, "w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)

    autotune = tf.data.AUTOTUNE

    train_dataset = train_dataset.prefetch(buffer_size=autotune)
    test_dataset = test_dataset.prefetch(buffer_size=autotune)

    return train_dataset, test_dataset, class_names


# ---------------------------------------------------------
# BUILD MODEL
# ---------------------------------------------------------

def build_model(number_of_classes: int):
    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
        alpha=0.35,
    )

    base_model.trainable = False

    inputs = tf.keras.Input(
        shape=(*IMAGE_SIZE, 3),
        name="input",
    )

    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    x = base_model(
        x,
        training=False,
    )

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)

    outputs = layers.Dense(
        number_of_classes,
        activation="softmax",
        name="probabilities",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="emotion_classifier",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model, base_model


# ---------------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------------

def train_model(
    model,
    base_model,
    train_dataset,
    test_dataset,
):
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_FILE,
            monitor="val_accuracy",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.000001,
        ),
    ]

    print("\nStarting initial training...")

    initial_history = model.fit(
        train_dataset,
        validation_data=test_dataset,
        epochs=INITIAL_EPOCHS,
        callbacks=callbacks,
    )

    print("\nStarting fine-tuning...")

    base_model.trainable = True

    # Keep most of MobileNet frozen.
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.00001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    completed_epochs = len(
        initial_history.history["loss"]
    )

    fine_tune_history = model.fit(
        train_dataset,
        validation_data=test_dataset,
        initial_epoch=completed_epochs,
        epochs=completed_epochs + FINE_TUNE_EPOCHS,
        callbacks=callbacks,
    )

    return initial_history, fine_tune_history


# ---------------------------------------------------------
# EVALUATE MODEL
# ---------------------------------------------------------

def evaluate_model(
    model,
    test_dataset,
    class_names,
) -> None:
    loss, accuracy = model.evaluate(
        test_dataset,
        verbose=1,
    )

    print(f"\nTest loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")

    true_labels = []
    predicted_labels = []

    for images, labels in test_dataset:
        predictions = model.predict(
            images,
            verbose=0,
        )

        predicted_classes = np.argmax(
            predictions,
            axis=1,
        )

        true_labels.extend(labels.numpy())
        predicted_labels.extend(predicted_classes)

    print("\nClassification report:")
    print(
        classification_report(
            true_labels,
            predicted_labels,
            target_names=class_names,
            digits=4,
        )
    )

    ConfusionMatrixDisplay.from_predictions(
        true_labels,
        predicted_labels,
        display_labels=class_names,
        xticks_rotation=45,
        cmap="Blues",
    )

    plt.title("Emotion Classification Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        "confusion_matrix.png",
        dpi=200,
    )
    plt.show()


# ---------------------------------------------------------
# CONVERT TO TENSORFLOW LITE
# ---------------------------------------------------------

def convert_to_tflite(model) -> None:
    """
    Converts the trained model to a regular float32 TFLite model.

    We intentionally do not enable quantization because Lens Studio
    rejected per-axis quantization in the fully connected layer.
    """

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Keep TensorFlow Lite built-in operations only.
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    # Keep model weights, inputs and outputs as float32.
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32

    tflite_model = converter.convert()

    with open(TFLITE_FILE, "wb") as file:
        file.write(tflite_model)

    model_size_mb = (
        Path(TFLITE_FILE).stat().st_size
        / 1024
        / 1024
    )

    print(
        f"\nCreated {TFLITE_FILE} "
        f"({model_size_mb:.2f} MB)"
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main() -> None:
    print("TensorFlow version:", tf.__version__)

    prepare_dataset()

    train_dataset, test_dataset, class_names = (
        load_datasets()
    )

    model, base_model = build_model(
        number_of_classes=len(class_names)
    )

    model.summary()

    train_model(
        model=model,
        base_model=base_model,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
    )

    best_model = tf.keras.models.load_model(
        MODEL_FILE
    )

    evaluate_model(
        model=best_model,
        test_dataset=test_dataset,
        class_names=class_names,
    )

    convert_to_tflite(best_model)

    print("\nTraining complete.")
    print(f"Keras model: {MODEL_FILE}")
    print(f"Lens Studio model: {TFLITE_FILE}")
    print(f"Class labels: {LABEL_FILE}")


if __name__ == "__main__":
    main()