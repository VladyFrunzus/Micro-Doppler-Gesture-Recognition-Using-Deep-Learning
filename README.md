# Radar-Based Hand Gesture Recognition

Machine learning for person-independent hand gesture recognition from radar micro-Doppler spectrograms, comparing a classical HOG + SVC pipeline with a lightweight multi-scale temporal convolutional neural network (CNN).

The final CNN achieves **88.8% test accuracy** with only **60,580 trainable parameters**, and **87.92% mean accuracy on unseen subjects** under leave-one-subject-out cross-validation.

## Overview

Radar micro-Doppler signatures capture motion patterns in the time–Doppler domain. This project investigates how signal preprocessing and temporal feature learning affect the classification of four hand gestures: **click, pinch, swipe and wave**.

Two approaches are evaluated:

- **Classical machine learning:** Histogram of Oriented Gradients (HOG) features and a Support Vector Classifier (SVC) with an RBF kernel.
- **Deep learning:** a compact CNN with a 2D convolutional backbone and parallel multi-scale temporal convolutions.

## Dataset and preprocessing

The development dataset contains 960 spectrograms from six subjects, with 40 recordings per gesture per subject. Final evaluation uses a separate 643-sample DopNet test set.

The shared preprocessing pipeline clips signal amplitudes to [−120, 0] dB, scales them to [0, 1], pads or crops the temporal dimension to 326 samples, and resizes the Doppler dimension from 800 to 224 bins. Padding and cropping preserve gesture duration information rather than uniformly stretching the time axis.

The CNN additionally uses temporal median subtraction and per-spectrogram z-score normalization to reduce background and amplitude variation across recording sessions.

## Multi-scale temporal CNN

The architecture preserves the temporal ordering of learned features instead of applying global spatial pooling immediately after the convolutional backbone.

```mermaid
flowchart TD
    A[Input: 224 × 326 × 1] --> B[Resize: 112 × 163 × 1]
    B --> C[Three Conv2D + MaxPool blocks: 16, 32, 64 filters]
    C --> D[Doppler-axis averaging: 20 × 64]
    D --> E[Conv1D: k = 3]
    D --> F[Conv1D: k = 5]
    D --> G[Conv1D: k = 7]
    E --> H[Concatenate: 20 × 96]
    F --> H
    G --> H
    H --> I[Temporal max pooling + global average pooling]
    I --> J[Dense: 64 + dropout]
    J --> K[Softmax: 4 gesture classes]
```

Each temporal branch contains 32 filters, enabling feature extraction over different time scales. The model is trained using Adam, sparse categorical cross-entropy, early stopping and adaptive learning-rate reduction.

## Results

Models are evaluated using six-fold leave-one-subject-out (LOSO) cross-validation. Each fold holds out all recordings from one individual, preventing that individual's samples from appearing in the training data. The separate test set is not used for model selection.

| Model | LOSO accuracy | LOSO standard deviation | Test accuracy |
| --- | ---: | ---: | ---: |
| HOG + SVC | 66.8% | 9.6% | 77.6% |
| Multi-scale temporal CNN | **87.92%** | **6.48%** | **88.8%** |

The CNN improves subject-independent validation accuracy by **21.1 percentage points** and separate test accuracy by **11.2 percentage points** compared with the classical baseline.

## Ablation study

Controlled experiments were used to identify which changes improved generalization most effectively.

| Model / modification | Mean LOSO accuracy |
| --- | ---: |
| Initial compact CNN | 46.67% |
| CNN v3 baseline | 51.87% |
| Temporal median subtraction | 68.44% |
| Per-spectrogram z-score normalization | 69.79% |
| Median subtraction + z-score normalization | 75.73% |
| Temporal CNN | 85.21% |
| Dilated temporal convolution | 86.67% |
| **Multi-scale temporal CNN** | **87.92%** |

The main finding is that reducing recording-specific variation and explicitly preserving temporal information are more effective than conventional hyperparameter tuning for this task.

## Limitations

The development dataset contains only six subjects, so evaluation on a larger and more diverse population is needed. The main remaining classification errors occur between click and pinch gestures. Hardware deployment, quantization and inference latency were not evaluated in this project.

## Authors

Developed as part of the WICOS course at TU Delft (2026) by:

- Vladimir Frunză
- Alexander Rindestig Månsson
