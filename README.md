# Facial Expression Recognition Lens

A lightweight computer vision project that classifies facial images into five expression categories using transfer learning with MobileNetV2. The pipeline covers dataset preparation, model training, fine-tuning, evaluation, and TensorFlow Lite export for intended integration with Snapchat Lens Studio.

## Features

- Five expression classes: angry, happy, neutral, sad, and surprise.
- ImageNet-pretrained MobileNetV2 backbone with a reduced width multiplier of 0.35.
- Data augmentation and two-stage transfer learning.
- Automated dataset preparation, model checkpointing, and evaluation.
- Non-quantized float32 TensorFlow Lite export designed to address Lens Studio's per-axis quantization incompatibility.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Training and conversion scripts |
| TensorFlow / Keras | Deep learning and transfer learning |
| MobileNetV2 | Lightweight feature extraction |
| TensorFlow Lite | Model export for deployment |
| NumPy | Prediction processing |
| scikit-learn | Classification metrics and confusion matrix |
| Matplotlib | Evaluation visualization |
| Snapchat Lens Studio | Intended AR integration target |

## Model Architecture

```mermaid
flowchart TD
    A[96 × 96 RGB facial image] --> B[Data augmentation during training]
    B --> C[MobileNetV2 preprocessing]
    C --> D[MobileNetV2 backbone - ImageNet weights]
    D --> E[Global average pooling]
    E --> F[Dropout - 25%]
    F --> G[Dense softmax - 5 classes]
    G --> H[Expression probabilities]
```

The backbone is initially frozen to train the classification head. During fine-tuning, the last 20 backbone layers are unfrozen while the preceding layers remain frozen. MobileNetV2 preprocessing is included inside the model, so input images should contain RGB pixel values on the 0–255 scale before inference.

## Training Configuration

| Parameter | Value |
| --- | --- |
| Input size | 96 × 96 × 3 |
| Batch size | 32 |
| Initial training | Up to 15 epochs |
| Fine-tuning | Up to 5 additional epochs |
| Initial learning rate | 0.001 |
| Fine-tuning learning rate | 0.00001 |
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Dropout | 0.25 |
| Random seed (dataset shuffle) | 123 |

Training augmentation includes horizontal flipping, rotation, zoom, and contrast adjustment. Early stopping monitors validation accuracy, model checkpointing saves the best model based on validation accuracy, and learning-rate reduction monitors validation loss.

## Model Performance

Results calculated from the included confusion matrix:

| Metric | Result |
| --- | ---: |
| Evaluated images | 6,043 |
| Correct predictions | 3,345 |
| Overall accuracy | 55.35% |
| Macro F1-score | 0.540 |
| Number of classes | 5 |

### Per-class performance

| Expression | Precision | Recall | F1-score | Images |
| --- | ---: | ---: | ---: | ---: |
| Angry | 46.38% | 39.46% | 0.426 | 958 |
| Happy | 58.71% | 74.46% | 0.657 | 1,774 |
| Neutral | 46.34% | 49.23% | 0.477 | 1,233 |
| Sad | 53.98% | 35.36% | 0.427 | 1,247 |
| Surprise | 70.27% | 71.96% | 0.711 | 831 |

### Confusion Matrix

![Emotion classification confusion matrix](confusion_matrix.png)

Happy achieved the highest recall, while surprise achieved the highest F1-score. Sad and angry expressions were more challenging, and several classes were frequently misclassified as happy or neutral.

**Evaluation limitation:** The training script uses the same `test` split for validation, checkpoint selection, and final evaluation. These results therefore describe performance on that reused split, not an independent held-out test set. A separate validation and test split would provide a stronger estimate of generalization. The reported metrics are for the supplied confusion matrix, not a separately benchmarked TensorFlow Lite model.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/raggarw004/Facial-Expression-Recognition-Lens.git
cd Facial-Expression-Recognition-Lens
```

### 2. Create a virtual environment and install dependencies

On macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install tensorflow numpy matplotlib scikit-learn
```

Dependency versions were not supplied; use a Python version supported by your TensorFlow installation. Initial training also requires access to ImageNet-pretrained weights if they are not already cached locally.

### 3. Prepare the dataset

Place labeled facial-expression images in the following directory structure. The original dataset is not included in the repository, and its source/license should be verified before use.

```text
archive/
├── train/
│   ├── angry/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

Additional expression folders can be present; the training script copies only the five selected classes. It automatically recreates `prepared_emotions/`, resizes images to 96 × 96 RGB, and loads them in batches. Any existing `prepared_emotions/` directory will be replaced.

### 4. Train and evaluate the model

```bash
python train_emotion_model.py
```

The script trains and fine-tunes the model, loads the saved checkpoint, prints classification metrics, saves the confusion matrix and class labels, and exports the TensorFlow Lite model. Close the confusion matrix plot window if execution pauses there before conversion.

### 5. Export an existing trained model

If `emotion_model.keras` is already available, conversion can be run without retraining or downloading the dataset:

```bash
python convert_model.py
```

This generates `emotion_model_float32.tflite` using TensorFlow Lite built-in operations and float32 inputs and outputs, with quantization disabled.

## Lens Studio Integration

The exported model is intended for an AR lens that reacts to facial expressions. The original conversion code notes that Lens Studio rejected per-axis quantization in the fully connected layer, so the export pipeline uses a non-quantized float32 model instead.

| Model interface | Specification |
| --- | --- |
| Input | Float32 RGB facial image, 96 × 96 × 3 (plus batch dimension) |
| Input pixel range | 0–255; preprocessing is built into the model |
| Output | Five softmax probabilities per image |
| Label mapping | `emotion_labels.json` |

| Output index | Expression |
| --- | --- |
| 0 | Angry |
| 1 | Happy |
| 2 | Neutral |
| 3 | Sad |
| 4 | Surprise |

For an AR implementation, a face crop would be resized to the model's expected input shape, passed through the model, and mapped to an expression using the highest-probability output. That prediction could then drive an AR effect. The supplied files cover the ML pipeline and export; a Lens Studio project, device benchmarks, and live integration tests were not supplied.

## Repository Structure

```text
Facial-Expression-Recognition-Lens/
├── train_emotion_model.py       # Dataset preparation, training and evaluation
├── convert_model.py            # Standalone float32 TFLite conversion
├── emotion_labels.json         # Output class mapping
├── emotion_model.keras         # Saved Keras model
├── emotion_model.tflite        # Export from training script
├── emotion_model_float32.tflite # Export from conversion script
├── confusion_matrix.png        # Evaluation visualization
├── .gitignore                 # Excludes local datasets and environment
└── README.md
```

## Future Improvements

- Separate validation and test data to measure generalization independently.
- Address class imbalance and improve recognition of angry, sad, and neutral expressions.
- Test face cropping, varying lighting, and camera angles on real-world inputs.
- Benchmark model size, inference latency, and prediction accuracy on target devices.
- Validate Lens Studio integration and explore temporal smoothing for more stable AR effects.

This project classifies visible facial expressions; its predictions should not be interpreted as reliable measurements of a person's internal emotional state.

## Author

**Ritvik Aggarwal** — [GitHub](https://github.com/raggarw004)
