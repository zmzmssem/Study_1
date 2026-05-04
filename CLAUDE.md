# Handwritten Digit Recognition

A desktop application that recognizes handwritten digits (0–9) drawn on a canvas using a trained MLP neural network.

## Overview

- Trains on the MNIST dataset (60,000 samples + 3× augmentation = 238,000 total)
- Uses scikit-learn's `MLPClassifier` with a 512→256→128 hidden layer architecture
- Provides a tkinter GUI for drawing digits and viewing real-time predictions
- Displays a live 28×28 preview showing exactly what the model receives

## Project Structure

```
digit_recognition.py   # Main application (model training + GUI)
digit_model_v2.pkl     # Saved trained model (auto-generated on first run)
digit_scaler_v2.pkl    # Saved StandardScaler (auto-generated on first run)
```

## Requirements

```
numpy
pillow
scikit-learn
scipy
```

Install with:

```bash
pip install numpy pillow scikit-learn scipy
```

Python 3.10+ required.

## Usage

```bash
python digit_recognition.py
```

- First run downloads MNIST and trains the model (~5–10 min). Subsequent runs load the saved model instantly.
- Draw a digit on the white canvas with the mouse.
- Prediction appears automatically when you lift the mouse button.
- The 28×28 preview panel on the right shows the preprocessed input the model sees.

## Model Performance

| Metric | Value |
|--------|-------|
| Test accuracy | **98.47%** |
| Hidden layers | 512 → 256 → 128 |
| Activation | ReLU |
| Solver | Adam |
| Training samples | 238,000 (with augmentation) |

## Key Implementation Details

**Preprocessing** mirrors MNIST's original pipeline:
1. Invert canvas (white digit on black background)
2. Crop to tight bounding box
3. Scale into a 20×20 box preserving aspect ratio
4. Center by center of mass into a 28×28 canvas (matches MNIST format)

**Data augmentation** applied during training to improve robustness to drawing variations:
- Random rotation (±18°)
- Random shift (±3 px)
- Random zoom (0.85×–1.15×)
