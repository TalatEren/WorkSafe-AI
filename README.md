
# WorkSafe AI

AI-powered construction safety detection application.

## Model Configuration

- Model: YOLO11n
- Dataset: Construction-PPE
- Total Images: 1000
- Training Images: 800
- Validation Images: 100
- Test Images: 100
- Classes: 12
- Epochs: 10
- Image Size: 640
- Batch Size: 16
- GPU: Tesla T4

## Test Results

- Precision: 82.51%
- Recall: 65.69%
- F1-score: 73.14%
- mAP50: 73.07%
- mAP50-95: 51.05%
- GPU Inference Time: 8.22 ms

## Installation

1. pip install -r requirements.txt
2. streamlit run app.py

## References

Dataset (CC BY 4.0):
https://docs.ultralytics.com/datasets/detect/construction-ppe/

Ultralytics:
https://github.com/ultralytics/ultralytics

Software and Model Licensing:
https://www.ultralytics.com/license

Educational research prototype.
