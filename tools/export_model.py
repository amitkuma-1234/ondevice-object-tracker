"""Export the detector used in the browser: YOLOv8n (PyTorch) -> ONNX, 320x320 input.

    pip install ultralytics onnx
    python tools/export_model.py            # writes models/yolov8n.onnx

320 px instead of the usual 640 px makes inference ~4x cheaper, which is what lets a
phone GPU (WebGPU) or CPU (WASM SIMD) run detection + tracking in real time.
Output: (1, 84, 2100) = 4 box values + 80 class scores for 2100 anchor points
(strides 8/16/32 on a 320 px image). NMS is done in JavaScript (js/yolo.js)."""
import os
import shutil

from ultralytics import YOLO

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "models")
os.makedirs(out_dir, exist_ok=True)

model = YOLO("yolov8n.pt")  # downloaded automatically, COCO-pretrained
path = model.export(format="onnx", imgsz=320, opset=12, simplify=True, dynamic=False)
shutil.copy(path, os.path.join(out_dir, "yolov8n.onnx"))
print("saved", os.path.join(out_dir, "yolov8n.onnx"))
