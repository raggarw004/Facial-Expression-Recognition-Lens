from pathlib import Path

import tensorflow as tf


KERAS_MODEL_FILE = "emotion_model.keras"
TFLITE_MODEL_FILE = "emotion_model_float32.tflite"


def main() -> None:
    model_path = Path(KERAS_MODEL_FILE)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Could not find {model_path.resolve()}"
        )

    print("Loading trained model...")
    model = tf.keras.models.load_model(model_path)

    print("Converting to non-quantized float32 TFLite...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32

    tflite_model = converter.convert()

    output_path = Path(TFLITE_MODEL_FILE)
    output_path.write_bytes(tflite_model)

    size_mb = output_path.stat().st_size / 1024 / 1024

    print(f"Created: {output_path.resolve()}")
    print(f"Size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()