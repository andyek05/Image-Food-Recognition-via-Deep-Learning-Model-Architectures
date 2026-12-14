import os
import sys
import json
import time
import argparse
import numpy as np
from PIL import Image

# Suppress verbose TensorFlow C++ logs before importing TF
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import torch
import torch.nn as nn
from torchvision import transforms
import timm

# Prevent TensorFlow from hogging 100% of GPU VRAM so PyTorch can also run cleanly
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

CLASS_MAP_PATH = "configs/class_mapping.json"
IMG_SIZE = 224

MODEL_REGISTRY = {
    "mobilenetv2": {
        "name": "MobileNetV2",
        "category": "1. Lightweight / Mobile",
        "framework": "Keras",
        "path": "models/food_model_mobilenetv2.keras",
    },
    "resnet50": {
        "name": "ResNet50",
        "category": "2. Classical Residual CNN",
        "framework": "Keras",
        "path": "models/food_model_resnet50.keras",
    },
    "efficientnetb0": {
        "name": "EfficientNetB0",
        "category": "3. NAS-Optimized CNN",
        "framework": "Keras",
        "path": "models/food_model_efficientnetb0.keras",
    },
    "coatnet0": {
        "name": "CoAtNet-0",
        "category": "4. Attention / Hybrid",
        "framework": "PyTorch (timm)",
        "path": "models/food_model_coatnet0.pth",
    },
}


class FoodCoAtNet0(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = timm.create_model(
            "coatnet_0_rw_224.sw_in1k",
            pretrained=False,
            num_classes=0,
        )
        in_features = self.backbone.num_features
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


def load_class_mapping(path: str) -> dict[int, str]:
    with open(path, "r") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def preprocess_keras(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def preprocess_torch(image_path: str, device: torch.device) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0).to(device)


def benchmark_keras(meta: dict, image_path: str, warmup: int = 3, runs: int = 10) -> dict:
    model = tf.keras.models.load_model(meta["path"])
    total_params = model.count_params()
    size_mb = os.path.getsize(meta["path"]) / (1024 * 1024)
    x = preprocess_keras(image_path)

    # Warmup passes (exclude graph/cuDNN initialization overhead)
    for _ in range(warmup):
        _ = model(x, training=False)

    latencies = []
    probs = None
    for _ in range(runs):
        t0 = time.perf_counter()
        preds = model(x, training=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        probs = preds.numpy()[0]

    # Free memory before next model loads
    tf.keras.backend.clear_session()
    del model

    return {
        "params": total_params,
        "size_mb": size_mb,
        "latency_ms": float(np.mean(latencies)),
        "probs": probs,
    }


def benchmark_torch(meta: dict, image_path: str, num_classes: int, warmup: int = 3, runs: int = 10) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(meta["path"], map_location=device, weights_only=True)

    model = FoodCoAtNet0(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    size_mb = os.path.getsize(meta["path"]) / (1024 * 1024)
    x = preprocess_torch(image_path, device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        latencies = []
        probs = None
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": total_params,
        "size_mb": size_mb,
        "latency_ms": float(np.mean(latencies)),
        "probs": probs,
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-Architecture Food-101 Inference & Benchmark CLI")
    parser.add_argument("image", help="Path to input food image")
    parser.add_argument(
        "--model",
        default="all",
        choices=["all", *MODEL_REGISTRY.keys()],
        help="Model architecture to run (default: all)",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to display (default: 3)")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"❌ Error: Image not found at '{args.image}'")
        sys.exit(1)

    if not os.path.exists(CLASS_MAP_PATH):
        print(f"❌ Error: Class mapping not found at '{CLASS_MAP_PATH}'")
        sys.exit(1)

    idx_to_class = load_class_mapping(CLASS_MAP_PATH)
    num_classes = len(idx_to_class)
    selected_keys = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    print(f"\n🔍 Running Inference Benchmark on: {args.image}")
    print("=" * 98)

    results = []
    for key in selected_keys:
        meta = MODEL_REGISTRY[key]
        if not os.path.exists(meta["path"]):
            print(f"⚠️  Skipping {meta['name']}: checkpoint not found at '{meta['path']}'")
            continue

        print(f"⏳ Evaluating {meta['name']} ({meta['framework']})...", flush=True)
        if meta["framework"] == "Keras":
            stats = benchmark_keras(meta, args.image)
        else:
            stats = benchmark_torch(meta, args.image, num_classes=num_classes)

        probs = stats["probs"]
        top_indices = np.argsort(probs)[::-1][: args.top_k]
        top_preds = [(idx_to_class[int(i)], float(probs[i]) * 100.0) for i in top_indices]

        results.append({
            "meta": meta,
            "params": stats["params"],
            "size_mb": stats["size_mb"],
            "latency_ms": stats["latency_ms"],
            "top_preds": top_preds,
        })

    if not results:
        print("❌ No trained model checkpoints were found.")
        sys.exit(1)

    # 1. Summary Benchmark Table
    print("\n📊 MODEL ARCHITECTURE & INFERENCE BENCHMARK")
    print("-" * 98)
    header = (
        f"{'Architecture':<16} | {'Framework':<14} | {'Params':>11} | "
        f"{'Size':>8} | {'Latency':>10} | {'Top-1 Prediction (Conf.)':<26}"
    )
    print(header)
    print("-" * 98)

    for r in results:
        top1_label, top1_conf = r["top_preds"][0]
        pred_str = f"{top1_label} ({top1_conf:.1f}%)"
        print(
            f"{r['meta']['name']:<16} | {r['meta']['framework']:<14} | "
            f"{r['params']:>11,} | {r['size_mb']:>6.1f}MB | "
            f"{r['latency_ms']:>7.2f} ms | {pred_str:<26}"
        )
    print("-" * 98)

    # 2. Detailed Top-K Breakdown per Model
    print(f"\n🍽️  DETAILED TOP-{args.top_k} PREDICTIONS PER MODEL")
    for r in results:
        print(f"\n[{r['meta']['name']} — {r['meta']['category']}]")
        for rank, (label, conf) in enumerate(r["top_preds"], 1):
            bar = "█" * int(conf / 5)
            print(f"  {rank}. {label:<22} {conf:6.2f}%  {bar}")
    print()


if __name__ == "__main__":
    main()