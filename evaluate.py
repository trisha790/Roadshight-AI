from ultralytics import YOLO

# Load the trained pothole detection model
model = YOLO("runs/detect/runs/roadsight_training/weights/best.pt")

# Evaluate on the test dataset
metrics = model.val(
    data="data.yaml",
    split="test",
    imgsz=640
)

# Display evaluation results
print("\n========== ROAD SIGHT AI ==========")
print("MODEL EVALUATION RESULTS")
print("==================================")

print("Precision:", round(metrics.box.mp, 4))
print("Recall:", round(metrics.box.mr, 4))
print("mAP50:", round(metrics.box.map50, 4))
print("mAP50-95:", round(metrics.box.map, 4))

print("==================================")