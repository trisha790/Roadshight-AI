from ultralytics import YOLO
import torch
import os

# Check Apple Silicon GPU
if torch.backends.mps.is_available():
    device = "mps"
    print("Apple M4 GPU detected!")
else:
    device = "cpu"
    print("MPS not available. Using CPU.")

# Load pretrained YOLO11 Nano model
model = YOLO("yolo11n.pt")

# Start training
results = model.train(
    data="data.yaml",
    epochs=20,
    imgsz=640,
    batch=4,
    device=device,
    workers=2,
    patience=5,
    project="runs",
    name="roadsight_training",
    plots=True
)

print("\nTraining completed!")
print("Best model saved at:")
print("runs/detect/roadsight_training/weights/best.pt")