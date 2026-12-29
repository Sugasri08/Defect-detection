from pathlib import Path
from ultralytics import YOLO
from onnxruntime.quantization import quantize_dynamic, QuantType

def export_and_quantize(weights_path: str = "models/best.pt"):
    pt_path = Path(weights_path)
    if not pt_path.exists():
        raise FileNotFoundError(f"Model not found at {pt_path}. Download best.pt from Kaggle first.")

    print(f"1. Exporting {pt_path} to ONNX (FP32)...")
    model = YOLO(str(pt_path))
    # end2end=True is default/supported for native NMS-free inference on YOLO26
    onnx_file = model.export(format="onnx", imgsz=640, simplify=True, opset=17)
    onnx_path = Path(onnx_file)

    print(f"2. Applying INT8 dynamic quantization...")
    int8_path = pt_path.parent / "best_int8.onnx"
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8
    )

    # Print size comparison
    pt_mb = pt_path.stat().st_size / (1024 * 1024)
    fp32_mb = onnx_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)

    print("\n--- Export Complete ---")
    print(f"PyTorch (.pt):      {pt_mb:.2f} MB")
    print(f"ONNX (FP32):        {fp32_mb:.2f} MB ({onnx_path})")
    print(f"ONNX (INT8 Quant):  {int8_mb:.2f} MB ({int8_path})")
    print(f"Size reduction:     {((pt_mb - int8_mb) / pt_mb) * 100:.1f}%")

if __name__ == "__main__":
    export_and_quantize()