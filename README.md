# Facial Expression Recognition Lens

A deep learning project using MobileNetV2 to classify five facial expressions: angry, happy, neutral, sad, and surprise. The model is exported to TensorFlow Lite for use in Snapchat Lens Studio.

## Results

55.35% accuracy across 6,043 images from the split also used for validation.

![Confusion Matrix](confusion_matrix.png)

## Usage

```bash
pip install tensorflow numpy matplotlib scikit-learn
python train_emotion_model.py
python convert_model.py
```

Training requires labeled images in `archive/train/` and `archive/test/`.
