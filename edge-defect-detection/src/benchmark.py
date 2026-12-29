import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

def benchmark_onnx(model_path: str, runs: int = 100, warmup: int = 10):
    path = Path(model_path)
    if not path.exists():
        print(f"Skipping {model_path} (not found)")
        return

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape

    # Fallback if dynamic batch/shape is present
    batch = 1
    channels = 3
    height = 640 if isinstance(input_shape[2], str) else input_shape[2]
    width = 640 if isinstance(input_shape[3], str) else input_shape[3]
    dummy_input = np.random.rand(batch, channels, height, width).astype(np.float32)

    # Warmup
    for _ in range(warmup):
        session.run(None, {input_name: dummy_input})

    # Timed runs
    start = time.perf_counter()
    for _ in range(runs):
        session.run(None, {input_name: dummy_input})
    total_ms = (time.perf_counter() - start) * 1000

    avg_ms = total_ms / runs
    fps = 1000.0 / avg_ms
    size_mb = path.stat().st_size / (1024 * 1024)

    print(f"{path.name:<20} | Size: {size_mb:>6.2f} MB | Avg Latency: {avg_ms:>6.2f} ms | FPS: {fps:>6.1f}")

if __name__ == "__main__":
    print("Benchmarking CPU inference (100 runs each)...")
    print("-" * 72)
    benchmark_onnx("models/best.onnx")
    benchmark_onnx("models/best_int8.onnx")