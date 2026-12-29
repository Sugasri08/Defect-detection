# Edge-Optimized PCB Defect Detection

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![YOLO26](https://img.shields.io/badge/Model-YOLO26n-00FFFF)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)
![Cost](https://img.shields.io/badge/Hosting-%240%20Free%20Tier-success)

An end-to-end computer vision pipeline that detects **6 types of printed circuit board (PCB) manufacturing defects** in real time on **standard CPU hardware**—decoupled completely from PyTorch and Ultralytics at inference time.

🔗 **Live Demo:** `https://<your-app-url>.streamlit.app` *(replace after deploying to Streamlit Cloud)*

---

## Highlights
- **High Accuracy:** Achieves **98.5% mAP@50**, **97.7% Precision**, and **97.7% Recall** across 1,066 validation images using a compact **2.39M-parameter** `YOLO26n` model (`5.4 GFLOPs`).
- **Framework-Free Inference:** Runs strictly on **ONNX Runtime + OpenCV + NumPy** (`requirements.txt` omits PyTorch/Ultralytics to keep deployment lightweight).
- **Quantization Benchmarking:** Compares FP32 ONNX against dynamically quantized INT8 ONNX on CPU, documenting a **71.5% file size reduction** alongside real runtime latency trade-offs.
- **Interactive Telemetry UI:** Streamlit web app featuring adjustable confidence thresholds, bounding-box inspection logs, and live per-image CPU latency/FPS readouts.

---

## Architecture

```text
[1] Training (Kaggle T4 x2 GPU)      [2] Optimization (ONNX)          [3] Deployment (Streamlit Cloud)
 Augmented PCB Defect Dataset   ──►   Export YOLO26n → FP32 ONNX ──►   Pure ONNX Runtime + OpenCV
  (10,668 images | 6 classes)          & Dynamic INT8 Quantization      Zero PyTorch Dependency
```

---

## Dataset & Defect Classes
Trained on the **Augmented PCB Defect Dataset** ([Kaggle: `norbertelter/pcb-defect-dataset`](https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset)) containing **10,668 images** annotated in YOLO format across 6 defect categories:

| Class ID | Defect Name | Description |
| :---: | :--- | :--- |
| `0` | `mouse_bite` | Jagged notches along the edge of a copper trace |
| `1` | `spur` | Small unwanted copper protrusions extending from a trace |
| `2` | `missing_hole` | Un-drilled or omitted mounting/via holes |
| `3` | `short` | Unintended copper bridge connecting two separate traces |
| `4` | `open_circuit` | Break or gap interrupting a copper trace |
| `5` | `spurious_copper` | Isolated leftover copper specks or patches on the board |

---

## Model Validation Metrics
Evaluated on **1,066 validation images** (802 defect images, 264 background images, 1,595 total instances) using `YOLO26n` (`640×640`, 20 epochs, `batch=32`, early stopping `patience=10`):

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | **1,066** | **1,595** | **0.977** | **0.977** | **0.985** | **0.545** |
| `mouse_bite` | 140 | 280 | 0.982 | 0.976 | 0.992 | 0.563 |
| `spur` | 130 | 262 | 0.966 | 0.975 | 0.979 | 0.512 |
| `missing_hole` | 118 | 229 | 0.993 | 0.996 | 0.990 | 0.597 |
| `short` | 158 | 327 | 0.974 | 0.966 | 0.972 | 0.543 |
| `open_circuit` | 135 | 259 | 0.980 | 0.967 | 0.989 | 0.498 |
| `spurious_copper` | 121 | 238 | 0.967 | 0.979 | 0.989 | 0.556 |

*Model complexity: 121 fused layers | 2,390,950 parameters | 5.4 GFLOPs*

---

## CPU Inference Benchmark
Measured locally using `src/benchmark.py` (100 timed runs, 10 warmup runs, `640×640` input, `CPUExecutionProvider`):

| Model Format | File Size | Avg Latency | Throughput | Notes |
| :--- | :---: | :---: | :---: | :--- |
| PyTorch (`best.pt`) | 5.20 MB | — | — | Training checkpoint (requires PyTorch) |
| **ONNX FP32 (`best.onnx`)** | 9.31 MB | **66.58 ms** | **15.0 FPS** | Simplified graph (405 → 368 nodes, opset 18); **default in app** |
| ONNX INT8 (`best_int8.onnx`) | **2.65 MB** | 133.60 ms | 7.5 FPS | **71.5% smaller** vs. FP32 ONNX via dynamic `QUInt8` quantization |

### Key Engineering Finding: The Dynamic INT8 Trade-Off
While dynamic INT8 quantization cut the ONNX model size by **71.5%** (`9.31 MB` → `2.65 MB`), CPU latency increased from `66.58 ms` to `133.60 ms`. Dynamic quantization converts weights ahead of time but inserts runtime quantize/dequantize operators around convolution activations. On standard x86 CPUs without dedicated INT8 acceleration (or static calibration / OpenVINO), that overhead outweighs the math savings.

Consequently, **`best.onnx` (FP32)** is configured as the default for low-latency CPU inference, while **`best_int8.onnx`** remains selectable in the Streamlit sidebar for storage-constrained edge environments.

---

## Repository Structure

```text
edge-defect-detection/
├── models/
│   ├── best.pt             # Trained YOLO26n PyTorch weights
│   ├── best.onnx           # Simplified FP32 ONNX model (15.0 FPS CPU)
│   └── best_int8.onnx      # Dynamically quantized INT8 ONNX model (2.65 MB)
├── src/
│   ├── benchmark.py        # Measures file size, latency (ms), and FPS on CPU
│   └── inference.py        # Framework-free OpenCV + ONNX Runtime detector class
├── app.py                  # Streamlit web application
├── requirements.txt        # Minimal runtime dependencies (no PyTorch)
└── README.md
```

---

## Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/edge-defect-detection.git
   cd edge-defect-detection
   ```

2. **Install minimal runtime dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

4. **Reproduce the CPU benchmark**
   ```bash
   python src/benchmark.py
   ```

5. *(Optional)* **Re-run dynamic INT8 quantization**
   ```bash
   pip install onnx
   python -c "from onnxruntime.quantization import quantize_dynamic, QuantType; quantize_dynamic('models/best.onnx', 'models/best_int8.onnx', weight_type=QuantType.QUInt8)"
   ```

---

## Deployment
Hosted for free on **Streamlit Community Cloud**:
1. Push this repository to a public GitHub repo.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select the repository, branch (`main`), and entrypoint file (`app.py`), then click **Deploy**.

---

## Future Improvements
- Add **static INT8 quantization** with a PCB calibration dataset and benchmark **OpenVINO** (`OpenVINOExecutionProvider`) to reduce INT8 latency on Intel CPUs.
- Include sample PCB test images directly in the UI for one-click recruiter testing.
- Add automated GitHub Actions CI checks for inference smoke tests.