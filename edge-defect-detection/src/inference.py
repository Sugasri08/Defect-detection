import time
import cv2
import numpy as np
import onnxruntime as ort

CLASS_NAMES = [
    "mouse_bite",
    "spur",
    "missing_hole",
    "short",
    "open_circuit",
    "spurious_copper",
]

# Distinct BGR colors for each defect class
CLASS_COLORS = [
    (0, 215, 255),   # mouse_bite (amber)
    (255, 144, 30),  # spur (dodger blue)
    (0, 0, 255),     # missing_hole (red)
    (255, 0, 255),   # short (magenta)
    (0, 255, 0),     # open_circuit (green)
    (0, 128, 255),   # spurious_copper (orange)
]


class PCBDefectDetector:
    def __init__(self, model_path: str, imgsz: int = 640):
        self.imgsz = imgsz
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

        # 1-frame warmup to avoid cold-start latency spikes on the first upload
        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})

    def _letterbox(self, image: np.ndarray):
        h, w = image.shape[:2]
        scale = min(self.imgsz / h, self.imgsz / w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        pad_x = (self.imgsz - new_w) // 2
        pad_y = (self.imgsz - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
        return blob, scale, pad_x, pad_y

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        orig_h, orig_w = image_bgr.shape[:2]
        blob, scale, pad_x, pad_y = self._letterbox(image_bgr)

        start = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: blob})
        latency_ms = (time.perf_counter() - start) * 1000

        # Output shape: (1, 4 + num_classes, 8400) -> transpose to (8400, 10)
        preds = np.squeeze(outputs[0]).T
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= conf_threshold
        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes_xywh) == 0:
            return image_bgr.copy(), [], latency_ms

        # Convert center xywh -> top-left xywh in original image coordinates
        x = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2 - pad_x) / scale
        y = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2 - pad_y) / scale
        w = boxes_xywh[:, 2] / scale
        h = boxes_xywh[:, 3] / scale

        boxes_nms = np.column_stack([x, y, w, h]).tolist()
        indices = cv2.dnn.NMSBoxes(
            boxes_nms, confidences.tolist(), conf_threshold, iou_threshold
        )

        annotated = image_bgr.copy()
        detections = []

        if len(indices) > 0:
            for idx in np.array(indices).flatten():
                x1 = max(0, int(round(x[idx])))
                y1 = max(0, int(round(y[idx])))
                x2 = min(orig_w, int(round(x[idx] + w[idx])))
                y2 = min(orig_h, int(round(y[idx] + h[idx])))
                cls_id = int(class_ids[idx])
                conf = float(confidences[idx])
                name = CLASS_NAMES[cls_id]
                color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"{name} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1
                )
                label_y = max(y1 - 6, th + 4)
                cv2.rectangle(
                    annotated,
                    (x1, label_y - th - 4),
                    (x1 + tw + 6, label_y + 2),
                    color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 3, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

                detections.append(
                    {
                        "Defect": name,
                        "Confidence": round(conf, 3),
                        "Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
                    }
                )

        return annotated, detections, latency_ms