from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from src.inference import PCBDefectDetector

st.set_page_config(
    page_title="PCB Defect Detection (ONNX CPU)",
    page_icon="🔍",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_OPTIONS = {
    "FP32 ONNX — 9.31 MB (Default, 15.0 FPS CPU)": str(BASE_DIR / "models" / "best.onnx"),
    "INT8 ONNX — 2.65 MB (Compact, 7.5 FPS CPU)": str(BASE_DIR / "models" / "best_int8.onnx"),
}

@st.cache_resource
def load_detector(model_path: str) -> PCBDefectDetector:
    return PCBDefectDetector(model_path=model_path)


st.title("🔍 Edge-Optimized PCB Defect Detection")
st.caption(
    "YOLO26n fine-tuned on 10,668 PCB images (98.5% mAP@50) • Running strictly on **ONNX Runtime + OpenCV** (zero PyTorch at inference)"
)

with st.sidebar:
    st.header("Model & Detection Settings")
    selected_label = st.selectbox(
        "Select ONNX Model", options=list(MODEL_OPTIONS.keys()), index=0
    )
    model_path = MODEL_OPTIONS[selected_label]

    conf_threshold = st.slider(
        "Confidence Threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05
    )
    iou_threshold = st.slider(
        "NMS IoU Threshold", min_value=0.10, max_value=0.90, value=0.45, step=0.05
    )

    st.divider()
    st.markdown("**Detectable Defect Classes**")
    st.markdown(
        "- `mouse_bite`\n- `spur`\n- `missing_hole`\n"
        "- `short`\n- `open_circuit`\n- `spurious_copper`"
    )

if not Path(model_path).exists():
    st.error(f"Model file not found at `{model_path}`. Place it in the `models/` folder.")
    st.stop()

detector = load_detector(model_path)

uploaded_file = st.file_uploader(
    "Upload a PCB image (JPG, JPEG, PNG, BMP)",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded_file is None:
    st.info("Upload a PCB image above to run real-time CPU defect inspection.")
else:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.error("Could not decode the uploaded image. Please try another file.")
        st.stop()

    annotated_bgr, detections, latency_ms = detector.predict(
        image_bgr, conf_threshold=conf_threshold, iou_threshold=iou_threshold
    )
    fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
    model_size_mb = Path(model_path).stat().st_size / (1024 * 1024)

    # Telemetry row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Defects Found", len(detections))
    m2.metric("CPU Latency", f"{latency_ms:.1f} ms")
    m3.metric("Throughput", f"{fps:.1f} FPS")
    m4.metric("Model Size", f"{model_size_mb:.2f} MB")

    # Side-by-side images
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original PCB")
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        st.subheader("Detected Defects")
        st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    # Detection table
    st.subheader("Inspection Log")
    if detections:
        st.dataframe(detections, use_container_width=True, hide_index=True)
    else:
        st.success("No defects detected above the selected confidence threshold.")