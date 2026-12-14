# Image Food Recognition via Deep Learning Model Architectures

A deep learning benchmark and inference repository for multi-class food image classification trained on the **Food-101** dataset. This project systematically builds, evaluates, and compares diverse open-source computer vision architectures—ranging from lightweight mobile CNNs to attention-based hybrids—to analyze trade-offs between validation accuracy, model size, and real-world generalization.


## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/andyek05/Image-Food-Recognition-via-Deep-Learning-Model-Architectures
cd Image-Food-Recognition-via-Deep-Learning-Model-Architectures
```

### 2. Install Dependencies
```bash
pip install tensorflow numpy pillow scikit-learn
```

### 3. Run Inference on a Sample Image
For running with **MobileNetV2** (Our Preferred Choice for Offline Mobile Application):
```bash
python3 src/predict.py samples/my-special-order-pizza.jpg --model mobilenetv2
```

For running with **CoAtNet** (Our Preferred Choice for Cloud/Server API Application):
```bash
python3 src/predict.py samples/my-special-order-pizza.jpg --model coatnet
```

For running with **EfficientNetB0**:
```bash
python3 src/predict.py samples/my-special-order-pizza.jpg --model efficientnetb0
```

For running with **ResNet50**:
```bash
python3 src/predict.py samples/my-special-order-pizza.jpg --model resnet50
```

## Model Benchmark Comparison

All models were trained and evaluated on the **Food-101** test split (101 food categories, 25,250 test images) at `224 × 224` resolution.

| Architecture | Family | Top-1 Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Model Size | Latency | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2** | Lightweight Mobile | **74.93%** | **75.83%** | **75.02%** | **74.99%** | 22.9 MB | 207.08 ms | Completed |
| **EfficientNetB0** | NAS-Optimized CNN | 73.26% | 73.81% | 73.34% | 73.30% | 39.1 MB | 493.32 ms | Completed |
| **ResNet50** | Classic Residual CNN | 68.26% | 69.45% | 68.43% | 68.29% | 212.1 MB | 354.72 ms | Completed |
| **CoAtNet** | Attention-based Hybrid | 80.25% | 80.44% | 80.20% | 80.14% | 102.2MB | 35.06 ms | Completed |

---

## Key Engineering Observation and Conclusion on Best Model for Mobile Application

From the overall result of the Benchmark Comparison, we can see that **MobileNetV2** produces the **best accuracy result with the limited parameter it has**, thus **less resource required** to run the model for predictions. So, in conclusion, when it comes to Offline Mobile Application, MobileNetV2 holds the best model while adapting well with the benchmark constraint.

Although MobileNetV2 was concluded as the best model for Offline Mobile Application, **CoAtNet** is the **best model in terms of Accuracy** as it produces the highest and constant accuracy.

While both **MobileNetV2 and CoAtNet** is the **best model** for its own respective application **in terms of accuracy and adaptability**, but things cant be said the same for ResNet50. With the constraint of the benchmark, **ResNet50** performs the **worse with the parameter and resources required to run the model for predictions along with the low accuracy** it predicts during validation.

---

## Architecture Benchmark Roadmap

This repository tracks architectures across four distinct design paradigms:

### 1. Lightweight & Mobile Architectures
*Minimizing parameters and maximizing inference speed for mobile food-tracking apps and edge devices.*
- [x] **MobileNetV2**
- [ ] **ShuffleNetV2**

### 2. Classical Residual & Dense CNNs
*Battle-tested baselines relying on deep residual skip connections and dense feature reuse.*
- [x] **ResNet50 / ResNet101**
- [ ] **DenseNet**

### 3. Advanced Convolutional & NAS-Optimized Models
*Optimizing convolutional efficiency via depthwise separable convolutions and Neural Architecture Search (NAS).*
- [x] **EfficientNetB0**
- [ ] **EfficientNetV2**
- [ ] **Xception**

### 4. Attention-Based & Hybrid Architectures
*Combining convolutions with self-attention mechanisms to capture global context and isolate food items from plate or table clutter.*
- [ ] **CoAtNet**

---

## Repository Structure

```text
├── configs/
│   └── class_mapping.json          # Class index-to-food label mapping (101 classes)
├── data/
│   └── meta/                       # Train/test split metadata files
├── logs/                           # Training Logs for viewing epoch & other details during training
│   ├── EfficientNetB0_training_Food-Classification_Logs.txt
│   ├── Food_Classification_via_MobileNetV2.ipynb
│   └── Training_Resnet50_Logs.txt
├── models/
│   ├── food_model_efficientnetb0.keras
│   └── food_model_mobilenetv2.keras
├── samples/                        # External real-world sample images for inference testing
├── src/
│   ├── train_efficientnetb0.py     # Training pipeline for EfficientNetB0
│   ├── train_mobilenet.py          # Training pipeline for MobileNetV2
│   └── predict.py                  # Inference script for single-image prediction
├── .gitignore
├── LICENSE
└── README.md
```

## Dataset Setup

The raw Food-101 image directory (`~5 GB`) is excluded via `.gitignore`. To retrain models from scratch:

1. Download the [Food-101 Dataset](https://www.kaggle.com/datasets/dansbecker/food-101).
2. Extract the `images/` folder into `data/images/`.
3. Run any training script inside `src/`:
   ```bash
   python src/train_efficientnetb0.py
   ```

---

## License & Acknowledgments

- **Code & Pre-trained Weights:** Licensed under the [MIT License](LICENSE).
- **Dataset:** Bossard, Lukas, Matthieu Guillaumin, and Luc Van Gool. *"Food-101 – Mining Discriminative Components with Random Forests."* ECCV 2014.