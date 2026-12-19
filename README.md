# RoadSight AI – Intelligent Road Damage Detection System

## Overview
RoadSight AI is a computer vision-based road inspection system designed to detect potholes in road images and videos using deep learning.

The project uses a trained YOLO11 model to identify potholes and OpenCV for image processing and visual analysis. It also provides an interactive Streamlit dashboard for viewing detection results and inspection statistics.

## Features
- Pothole detection using YOLO11
- Image-based road inspection
- Batch image inspection
- Video-based inspection
- OpenCV image preprocessing and contour analysis
- Visual severity estimation
- Pothole heatmap visualization
- Inspection history and analytics
- Downloadable inspection reports

## Technology Stack
- Python
- YOLO11 (Ultralytics)
- PyTorch
- OpenCV
- Streamlit
- NumPy
- Pandas
- Matplotlib / Plotly
- ReportLab

## Dataset
The model was trained using a Roboflow-exported pothole detection dataset.

- Training images: 3,345
- Validation images: 397
- Testing images: 198
- Total images: 3,940
- Classes: 1
- Detection class: Pothole
- Total annotated bounding boxes: 10,111

The dataset contains images and corresponding YOLO-format annotations.

## Model
The project uses a custom-trained YOLO11 model. The trained weights are saved as `best.pt`.

## How to Run

1. Clone this repository:

   ```bash
   git clone YOUR_REPOSITORY_URL
   ```

2. Navigate to the project folder:

   ```bash
   cd "Roadsight AI"
   ```

3. Create and activate a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run the application:

   ```bash
   streamlit run app.py
   ```

## Important Note
The current model is trained to detect potholes only. Visual severity is an image-based estimate and should not be treated as a professional road engineering assessment.

## Project Objective
To demonstrate how deep learning and computer vision can support automated road inspection and help identify visible pothole damage.
