# ASL Detection on LicheeRV Nano (Edge AI Smart Glasses)

Real-time, **fully offline** American Sign Language (ASL) recognition deployed on a **LicheeRV Nano (Sophgo CV181x / SG2002 RISC-V + 1 TOPS NPU)** mounted on wearable sunglasses, with wireless **BLE** streaming via **ESP32-S3 XIAO** to a companion Android app for two-way communication.

> Undergraduate Capstone Project — **Yuan Ze University (VICE Lab)**, Mar. 2025 – May 2026  
> **My Role:** ML model training, feature engineering, TPU-MLIR BF16 conversion, and C runtime deployment on LicheeRV Nano.  
> **Teammates:** Raihan (Android app) · Raj (hardware & physical assembly).

---

## System Architecture

```text
GC4653 4MP MIPI Camera (1280×720 @ 30 FPS, sunglasses mount)
    │
    ▼
LicheeRV Nano (CV181x / SG2002 · RISC-V C906 @ 1 GHz · 1 TOPS INT8 NPU · 256 MB RAM)
    ├─ Stage 1: YOLOv8n Hand Detection        (769 KB INT8)   — 13.07 ms/frame
    ├─ Stage 2: Hand Keypoint Extraction      (1.17 MB INT8)  —  5.11 ms/frame
    └─ Stage 3: Conv1D 57-Class Classifier    (160 KB BF16)   —  0.28 ms/inference
    │
    ▼  UART serial ("Hello (98.4%)")
ESP32-S3 XIAO (BLE Bridge)
    │
    ▼  Bluetooth Low Energy
Companion Android App (live text translation + 3 suggested replies + 57-sign guide)
```

---

## Key Measured Performance (On-Device)

| Metric | Value |
|---|---:|
| Hand Detection (`YOLOv8n` INT8) | `13.07 ms / frame` |
| Hand Keypoint Extraction (INT8) | `5.11 ms / frame` |
| ASL Classifier (`Conv1D` BF16, `1×30×108 → 1×57`) | `0.28 ms / inference` |
| End-to-End Pipeline Latency | `33.16 ms / frame` |
| Throughput | **`30.2 FPS`** (~3.0 sliding-window predictions/sec) |
| Total Model Storage (3 stages) | **`~2.09 MB`** |
| Power Draw (USB-C) | `1.5–2.5 W` |

---

## Model & Feature Engineering (57 Classes)

- **Vocabulary (57 classes):**
  - 20 conversational words: `Hello`, `My`, `Name`, `Nice`, `Meet`, `You`, `Help`, `GoodMorning`, `What`, `How`, `Fine`, `Eat`, `Burger`, `Where`, `From`, `India`, `Indonesia`, `Yes`, `No`, `Bad`
  - Numbers: `0`–`10` (11 classes)
  - Letters: `a`–`z` (26 classes)
- **Sliding window:** `30` frames × `108` features/frame (`[right_xy(42) | left_xy(42) | right_extra(12) | left_extra(12)]`)
  - `84` wrist-relative, scale-normalized 2D hand landmarks (21 keypoints × 2 coords × 2 hands)
  - `20` inter-keypoint distance features (10 pairs per hand: thumb-to-fingertips, adjacent fingertips, wrist-to-palm)
  - `4` palm orientation features (2D palm normal cross product + tilt angle per hand)
- **Architecture:** `Conv1D(64, k=3)` → `BatchNorm` → `MaxPool1D(2)` → `Conv1D(128, k=3)` → `BatchNorm` → `GlobalAvgPool1D` → `Dense` (`128` in deployed `asl_conv1d_xy_bf16.cvimodel` checkpoint; `64` in the reference Colab notebook) → `BatchNorm` → `Dropout(0.3)` → `Dense(57, Softmax)`
- **Data augmentation:** Coordinate jitter, ±15° rotation, 0.92–1.08× scaling, translation shift, random mirror flip, and random frame drop.

### Offline Test Evaluation (`n = 850` samples, 57 classes)

| Metric | Score |
|---|---:|
| **Accuracy** | **`0.95` (95%)** |
| **Macro Avg F1** | **`0.94`** |
| **Weighted Avg F1** | **`0.95`** |

Full per-class report: [`docs/classification_report.txt`](docs/classification_report.txt) · Layer/tensor dump: [`docs/asl_conv1d_xy_bf16_tensor_info.txt`](docs/asl_conv1d_xy_bf16_tensor_info.txt).

![57-Class ASL Confusion Matrix](docs/confusion_matrix.png)

> **Known Engineering Notes:**
> - Static-shape confusions occur on visually similar hand shapes (e.g., `o` vs `0`, `w` vs `6`, `m` vs `n`), and MediaPipe-vs-CVI keypoint distribution shift can reduce live accuracy relative to offline MediaPipe evaluation.
> - [`src/sample_asl_xyz.c`](src/sample_asl_xyz.c) documents a follow-up **150-feature 3D `(x, y, z)`** prototype exploring a MediaPipe-compatible `hand_landmarks.cvimodel` backbone on SG2002 to close that gap.

---

## Conversion & Build Pipeline

### 1. ONNX → TPU-MLIR → CV181x BF16 `.cvimodel`

```bash
model_transform.py \
  --model_name asl_conv1d_xy \
  --model_def models/asl_model_xy.onnx \
  --input_shapes "[[1,30,108]]" \
  --model_type onnx \
  --mlir asl_conv1d_xy.mlir

model_deploy.py \
  --mlir asl_conv1d_xy.mlir \
  --quantize BF16 \
  --chip cv181x \
  --model asl_conv1d_xy_bf16.cvimodel
```

### 2. Cross-Compile C Runtime (`sophgo/tpuc_dev` + `duo-tdl-examples`)

```bash
cd /workspace/duo-tdl-examples
source envsetup.sh   # Select Duo256M -> RISCV64
cp /path/to/src/sample_asl.c /path/to/src/Makefile sample_asl/
cd sample_asl && make clean && make
```

### 3. Run on LicheeRV Nano

```bash
export LD_LIBRARY_PATH='/mnt/system/lib:/mnt/system/usr/lib:/mnt/system/usr/lib/3rd'
./sample_asl \
  /root/models/yolov8n_det_hand_mv3_384_640_INT8_cv181x.cvimodel \
  /root/models/keypoint_hand_128_128_INT8_cv181x.cvimodel \
  /root/models/asl_conv1d_xy_bf16.cvimodel
```

*(Upstream third-party hand-detection and hand-keypoint `.cvimodel` files from the LicheeRV Nano / Sophgo TDL SDK are not redistributed in this repository.)*

---

## Repository Structure

```text
ASL-Detection-on-LicheeRVNano/
├── src/
│   ├── sample_asl.c                      # Deployed 57-class, 108-feature C inference runtime
│   ├── sample_asl_xyz.c                  # Experimental 150-feature 3D (xyz) runtime variant
│   └── Makefile                          # CV181X RISC-V cross-compilation Makefile
├── notebooks/
│   └── ASL_Conv1D_57Class.ipynb          # Colab training & ONNX export notebook
├── models/
│   ├── asl_model_xy.onnx                 # 57-class Conv1D classifier (ONNX, 288 KB)
│   └── asl_conv1d_xy_bf16.cvimodel       # Compiled CV181x NPU model (BF16, 160 KB)
└── docs/
    ├── classification_report.txt         # Per-class precision/recall/F1 (n=850)
    ├── confusion_matrix.png              # 57-class confusion matrix
    └── asl_conv1d_xy_bf16_tensor_info.txt# TPU-MLIR BF16 layer & tensor metadata
```

## Hardware

- **Compute:** Sipeed LicheeRV Nano (`SG2002` / `CV181x`, RISC-V 1 GHz, 1 TOPS NPU, 256 MB DDR3)
- **Camera:** GC4653 4MP MIPI (`1280×720 @ 30 FPS`)
- **Wireless Bridge:** Seeed Studio XIAO ESP32-S3 (UART → BLE)
- **Enclosure:** Custom 3D-printed PLA mount fitted onto a wide-frame sunglasses chassis
